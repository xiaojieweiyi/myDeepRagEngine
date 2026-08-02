// Package strategy — 此文件实现 Advanced RAG 策略（Stage 2 完整方案）。
// Advanced 策略集成了查询引擎、混合检索、重排序、上下文压缩、引用生成、幻觉检测，
// 是一个功能完备的 RAG 流水线。
package strategy

import (
	"context"
	"fmt"
	"strings"

	openai "github.com/sashabaranov/go-openai"

	"github.com/deeprag/engine/pkg/generator"
	"github.com/deeprag/engine/pkg/log"
	"github.com/deeprag/engine/pkg/query"
	"github.com/deeprag/engine/pkg/reranker"
	"github.com/deeprag/engine/pkg/retriever"
	"github.com/deeprag/engine/pkg/store"
)

// AdvancedStrategy 高级策略：
// QueryEngine → HybridRetriever → Reranker → Compressor → CitationGenerator → HallucinationDetector。
type AdvancedStrategy struct {
	queryEngine   *query.QueryEngine
	retriever     retriever.Retriever
	reranker      reranker.Reranker
	compressor    *generator.ContextCompressor
	citationGen   *generator.CitationGenerator
	hallDetector  *generator.HallucinationDetector
	llmClient     *openai.Client
	llmModel      string
	enableCitation      bool
	enableHallucination bool
}

// AdvancedStrategyConfig 高级策略配置。
type AdvancedStrategyConfig struct {
	EnableCitation      bool
	EnableHallucination bool
	Model               string
}

// NewAdvancedStrategy 创建高级策略。
func NewAdvancedStrategy(
	qe *query.QueryEngine,
	ret retriever.Retriever,
	rr reranker.Reranker,
	comp *generator.ContextCompressor,
	citGen *generator.CitationGenerator,
	hallDet *generator.HallucinationDetector,
	client *openai.Client,
	cfg AdvancedStrategyConfig,
) *AdvancedStrategy {
	return &AdvancedStrategy{
		queryEngine:         qe,
		retriever:           ret,
		reranker:            rr,
		compressor:          comp,
		citationGen:         citGen,
		hallDetector:        hallDet,
		llmClient:           client,
		llmModel:            cfg.Model,
		enableCitation:      cfg.EnableCitation,
		enableHallucination: cfg.EnableHallucination,
	}
}

// GetName 返回策略名称。
func (s *AdvancedStrategy) GetName() string {
	return "Advanced RAG"
}

// Execute 执行高级 RAG 策略。
func (s *AdvancedStrategy) Execute(queryText, collection string) (*generator.GenerationResult, error) {
	log.Header("Advanced RAG")
	log.Info(fmt.Sprintf("原始查询: %s", queryText))

	// Step 1: 查询处理（意图分类、重写、HyDE、多查询）
	processed, err := s.queryEngine.Process(queryText)
	if err != nil {
		return nil, fmt.Errorf("查询处理失败: %w", err)
	}

	// 闲聊意图直接回答
	if processed.Intent == query.IntentChitchat {
		return s.handleChitchat(queryText)
	}

	// Step 2: 检索（支持多查询扩展）
	var allCandidates []*store.SearchResult
	retrievalQueries := s.buildRetrievalQueries(processed)

	for _, rq := range retrievalQueries {
		log.Step(fmt.Sprintf("检索: %s", rq))
		retResult, err := s.retriever.Retrieve(rq, collection)
		if err != nil {
			log.Warn(fmt.Sprintf("检索查询 '%s' 失败: %v", rq, err))
			continue
		}
		allCandidates = append(allCandidates, retResult.Results...)
	}

	// 去重：多个查询变体可能返回相同的文档片段，按 ChunkID 去重并保留高分
	allCandidates = deduplicateResults(allCandidates)
	log.Info(fmt.Sprintf("合并去重后 %d 条候选", len(allCandidates)))

	if len(allCandidates) == 0 {
		return &generator.GenerationResult{
			Answer:             "抱歉，没有找到相关的信息来回答您的问题。",
			CitedChunks:        []string{},
			HallucinationScore: -1,
			RetrievedChunks:    nil,
		}, nil
	}

	// Step 3: 重排序（使用 BGE 交叉编码器等模型对候选文档重新打分）
	// 重排序失败时优雅降级，使用原始排序结果
	log.Step("重排序中...")
	reranked, err := s.reranker.Rerank(queryText, allCandidates, 10)
	if err != nil {
		log.Warn(fmt.Sprintf("重排序失败，使用原始排序: %v", err))
		reranked = allCandidates
	}
	log.Info(fmt.Sprintf("重排序后 %d 条结果", len(reranked)))

	// Step 4: 上下文压缩（按分数阈值过滤 + 限制总字符数，避免超出 LLM 上下文窗口）
	compressed := s.compressor.Compress(reranked)
	log.Info(fmt.Sprintf("压缩后 %d 条上下文", len(compressed)))

	// Step 5: 生成回答
	var answer string
	var citedChunks []string

	if s.enableCitation && s.citationGen != nil {
		citationResult, err := s.citationGen.GenerateWithCitations(queryText, compressed)
		if err != nil {
			log.Warn(fmt.Sprintf("引用生成失败: %v", err))
			answer = s.generateSimpleAnswer(queryText, compressed)
			citedChunks = []string{}
		} else {
			answer = citationResult.Answer
			for _, cit := range citationResult.Citations {
				citedChunks = append(citedChunks, cit.Content)
			}
		}
	} else {
		answer = s.generateSimpleAnswer(queryText, compressed)
		citedChunks = []string{}
	}

	// Step 6: 幻觉检测（将回答拆分为独立声明，逐个验证是否与上下文一致）
	// hallScore 为 -1 表示未启用幻觉检测
	hallScore := float32(-1)
	if s.enableHallucination && s.hallDetector != nil {
		hallResult, err := s.hallDetector.Detect(answer, compressed)
		if err != nil {
			log.Warn(fmt.Sprintf("幻觉检测失败: %v", err))
		} else {
			hallScore = float32(hallResult.HallucinationRate)
			log.Info(fmt.Sprintf("幻觉率: %.1f%% (%d/%d 声明已验证)",
				hallResult.HallucinationRate*100,
				hallResult.VerifiedClaims,
				hallResult.TotalClaims))
		}
	}

	log.Info(fmt.Sprintf("回答长度: %d 字符", len(answer)))

	return &generator.GenerationResult{
		Answer:             answer,
		CitedChunks:        citedChunks,
		HallucinationScore: hallScore,
		RetrievedChunks:    compressed,
	}, nil
}

// handleChitchat 处理闲聊查询。
func (s *AdvancedStrategy) handleChitchat(queryText string) (*generator.GenerationResult, error) {
	log.Step("闲聊模式，直接回答...")

	resp, err := s.llmClient.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{
		Model: s.llmModel,
		Messages: []openai.ChatCompletionMessage{
			{
				Role:    openai.ChatMessageRoleSystem,
				Content: "你是一个友好的 AI 助手。请简洁地回答用户的问题。",
			},
			{
				Role:    openai.ChatMessageRoleUser,
				Content: queryText,
			},
		},
		Temperature: 0.7,
		MaxTokens:   500,
	})
	if err != nil {
		return nil, fmt.Errorf("闲聊回答失败: %w", err)
	}

	answer := ""
	if len(resp.Choices) > 0 {
		answer = resp.Choices[0].Message.Content
	}

	return &generator.GenerationResult{
		Answer:             answer,
		CitedChunks:        []string{},
		HallucinationScore: -1,
		RetrievedChunks:    nil,
	}, nil
}

// buildRetrievalQueries 构建用于检索的查询列表。
func (s *AdvancedStrategy) buildRetrievalQueries(pq *query.ProcessedQuery) []string {
	var queries []string

	// 主要查询：重写后的查询（如果有的话）
	mainQuery := pq.Rewritten
	if mainQuery == "" {
		mainQuery = pq.Original
	}
	queries = append(queries, mainQuery)

	// HyDE 假设性答案作为检索查询
	if pq.HyDEAnswer != "" {
		queries = append(queries, pq.HyDEAnswer)
	}

	// 子查询
	for _, sq := range pq.SubQueries {
		queries = append(queries, sq)
	}

	// 多查询变体（限制最多 2 个变体，在召回率和 API 成本之间取平衡）
	variantLimit := 2
	for i, v := range pq.Variants {
		if i >= variantLimit {
			break
		}
		queries = append(queries, v)
	}

	return queries
}

// generateSimpleAnswer 简单生成回答（无引用标记）。
func (s *AdvancedStrategy) generateSimpleAnswer(queryText string, docs []*store.SearchResult) string {
	var contextBuilder strings.Builder
	contextBuilder.WriteString("【检索上下文】\n")
	for i, doc := range docs {
		contextBuilder.WriteString(fmt.Sprintf("[%d] %s\n\n", i+1, doc.Content))
	}

	prompt := contextBuilder.String() + "\n【用户问题】\n" + queryText

	resp, err := s.llmClient.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{
		Model: s.llmModel,
		Messages: []openai.ChatCompletionMessage{
			{
				Role:    openai.ChatMessageRoleSystem,
				Content: "你是一个专业的知识库问答助手。请根据提供的检索上下文来回答用户的问题。仅基于上下文内容回答，不要编造信息。",
			},
			{
				Role:    openai.ChatMessageRoleUser,
				Content: prompt,
			},
		},
		Temperature: 0.3,
		MaxTokens:   1500,
	})
	if err != nil {
		return fmt.Sprintf("生成回答失败: %v", err)
	}

	if len(resp.Choices) == 0 {
		return "无法生成回答"
	}
	return resp.Choices[0].Message.Content
}

// deduplicateResults 按 ChunkID 去重。
// 多查询变体检索时，同一个文档片段可能被多次召回，保留分数最高的版本。
func deduplicateResults(results []*store.SearchResult) []*store.SearchResult {
	seen := make(map[string]*store.SearchResult)
	for _, r := range results {
		id := r.ChunkID
		if id == "" {
			id = r.Content
		}
		if existing, ok := seen[id]; ok {
			if r.Score > existing.Score {
				seen[id] = r
			}
		} else {
			seen[id] = r
		}
	}

	deduped := make([]*store.SearchResult, 0, len(seen))
	for _, r := range seen {
		deduped = append(deduped, r)
	}
	return deduped
}
