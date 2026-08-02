// Package strategy — 此文件实现 Self-RAG 策略。
// Self-RAG 的核心思想是让 LLM "自我反思"：判断是否需要检索、评估检索质量，
// 检索结果不相关时自动重试（查询改写或 HyDE），实现自适应的检索增强。
// 论文参考：Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection
package strategy

import (
	"context"
	"fmt"
	"strings"

	"github.com/deeprag/engine/pkg/generator"
	"github.com/deeprag/engine/pkg/log"
	"github.com/deeprag/engine/pkg/query"
	"github.com/deeprag/engine/pkg/retriever"
	"github.com/sashabaranov/go-openai"
)

// SelfRAGStrategy Self-RAG 策略：通过 LLM 自我判断决定是否需要检索、
// 检索结果是否相关，不相关时自动重试（改写/HyDE）。
type SelfRAGStrategy struct {
	client     *openai.Client
	model      string
	retriever  *retriever.HybridRetriever
	gen        *generator.SimpleGenerator
	queryEngine *query.QueryEngine
	collection string
	maxRetries int
}

// NewSelfRAGStrategy 创建 Self-RAG 策略实例。
func NewSelfRAGStrategy(
	client *openai.Client,
	model string,
	ret *retriever.HybridRetriever,
	gen *generator.SimpleGenerator,
	qe *query.QueryEngine,
	collection string,
) *SelfRAGStrategy {
	return &SelfRAGStrategy{
		client:      client,
		model:       model,
		retriever:   ret,
		gen:         gen,
		queryEngine: qe,
		collection:  collection,
		maxRetries:  2, // 默认最多重试 2 次：第 1 次用改写查询，第 2 次用 HyDE
	}
}

// GetName 返回策略名称。
func (s *SelfRAGStrategy) GetName() string {
	return "self_rag"
}

// Execute 执行 Self-RAG 流程：
// 1. shouldRetrieve — LLM 判断是否需要检索
// 2. retrieve — 执行检索
// 3. isRelevant — LLM 评估检索质量
// 4. 不相关时重试（改写/HyDE）
// 5. generate — 生成最终回答
func (s *SelfRAGStrategy) Execute(queryText, collection string) (*generator.GenerationResult, error) {
	if collection == "" {
		collection = s.collection
	}

	// Step 1: 判断是否需要检索
	needRetrieve, err := s.shouldRetrieve(queryText)
	if err != nil {
		log.Warn(fmt.Sprintf("[SelfRAG] 判断是否检索失败: %v，默认执行检索", err))
		needRetrieve = true
	}

	if !needRetrieve {
		log.Step("[SelfRAG] LLM 判断无需检索，直接生成回答")
		emptyResult := &retriever.RetrievalResult{Query: queryText}
		return s.gen.Generate(queryText, emptyResult)
	}

	log.Step("[SelfRAG] 需要检索，开始执行检索...")

	// Step 2: 执行检索
	result, err := s.retriever.Retrieve(queryText, collection)
	if err != nil {
		return nil, fmt.Errorf("SelfRAG 检索失败: %w", err)
	}

	// Step 3: 评估检索结果相关性
	relevant, err := s.isRelevant(queryText, result)
	if err != nil {
		log.Warn(fmt.Sprintf("[SelfRAG] 评估相关性失败: %v，信任检索结果", err))
		relevant = true
	}

	if relevant {
		log.Step("[SelfRAG] 检索结果相关，直接生成回答")
		return s.gen.Generate(queryText, result)
	}

	// Step 4: 检索结果不相关，尝试通过改写查询和 HyDE 重新检索
	// 重试策略：第 1 次用改写查询，第 2 次用 HyDE 假设性答案
	log.Step(fmt.Sprintf("[SelfRAG] 检索结果不相关，尝试重试（最多 %d 次）...", s.maxRetries))

	for attempt := 1; attempt <= s.maxRetries; attempt++ {
		log.Step(fmt.Sprintf("[SelfRAG] 重试第 %d 次", attempt))

		// 尝试改写查询
		rewritten, err := s.rewriteQuery(queryText)
		if err != nil {
			log.Warn(fmt.Sprintf("[SelfRAG] 改写查询失败: %v", err))
			rewritten = queryText
		}

		// 尝试 HyDE 生成
		hydeQuery, err := s.generateHyDE(queryText)
		if err != nil {
			log.Warn(fmt.Sprintf("[SelfRAG] HyDE 生成失败: %v", err))
		}

		// 用改写后的查询重新检索
		var retryQuery string
		if hydeQuery != "" && attempt == 2 {
			retryQuery = hydeQuery
			log.Step("[SelfRAG] 使用 HyDE 查询重试")
		} else {
			retryQuery = rewritten
			log.Step("[SelfRAG] 使用改写查询重试")
		}

		retryResult, err := s.retriever.Retrieve(retryQuery, collection)
		if err != nil {
			log.Warn(fmt.Sprintf("[SelfRAG] 重试检索失败: %v", err))
			continue
		}

		retryRelevant, err := s.isRelevant(queryText, retryResult)
		if err != nil {
			log.Warn(fmt.Sprintf("[SelfRAG] 重试评估失败: %v", err))
			retryRelevant = true
		}

		if retryRelevant {
			log.Step("[SelfRAG] 重试检索结果相关，生成回答")
			return s.gen.Generate(queryText, retryResult)
		}

		result = retryResult
	}

	// 所有重试都不相关，仍用最后一次检索的结果生成（比返回错误更好）
	log.Step("[SelfRAG] 重试用尽，使用现有结果生成回答")
	return s.gen.Generate(queryText, result)
}

// shouldRetrieve 通过 LLM 判断查询是否需要检索外部知识。
func (s *SelfRAGStrategy) shouldRetrieve(queryText string) (bool, error) {
	prompt := fmt.Sprintf(`判断以下问题是否需要检索外部知识库来回答。
只需要回答 "YES" 或 "NO"。
- 如果问题涉及具体事实、数据、专业知识，回答 YES
- 如果问题是一般常识、闲聊、无需特定知识，回答 NO

问题: %s`, queryText)

	resp, err := s.client.CreateChatCompletion(context.Background(),
		openai.ChatCompletionRequest{
			Model:    s.model,
			Messages: []openai.ChatCompletionMessage{{Role: "user", Content: prompt}},
		},
	)
	if err != nil {
		return true, fmt.Errorf("shouldRetrieve LLM 调用失败: %w", err)
	}

	answer := strings.TrimSpace(strings.ToUpper(resp.Choices[0].Message.Content))
	return answer == "YES" || strings.Contains(answer, "YES"), nil
}

// isRelevant 通过 LLM 评估检索结果是否与查询相关。
func (s *SelfRAGStrategy) isRelevant(queryText string, result *retriever.RetrievalResult) (bool, error) {
	if result == nil || len(result.Results) == 0 {
		return false, nil
	}

	// 取前 3 个检索结果用于评估
	var sb strings.Builder
	limit := 3
	if len(result.Results) < limit {
		limit = len(result.Results)
	}
	for i := 0; i < limit; i++ {
		sb.WriteString(fmt.Sprintf("文档片段 %d: %s\n", i+1, result.Results[i].Content))
	}

	prompt := fmt.Sprintf(`评估以下检索到的文档片段是否能够回答用户的问题。
只需要回答 "RELEVANT" 或 "IRRELEVANT"。

用户问题: %s

检索到的文档片段:
%s`, queryText, sb.String())

	resp, err := s.client.CreateChatCompletion(context.Background(),
		openai.ChatCompletionRequest{
			Model:    s.model,
			Messages: []openai.ChatCompletionMessage{{Role: "user", Content: prompt}},
		},
	)
	if err != nil {
		return true, fmt.Errorf("isRelevant LLM 调用失败: %w", err)
	}

	answer := strings.TrimSpace(strings.ToUpper(resp.Choices[0].Message.Content))
	return strings.Contains(answer, "RELEVANT") && !strings.Contains(answer, "IRRELEVANT"), nil
}

// rewriteQuery 通过 LLM 改写查询以提高检索质量。
func (s *SelfRAGStrategy) rewriteQuery(queryText string) (string, error) {
	prompt := fmt.Sprintf(`请改写以下问题，使其更适合用于知识库检索。
保留原意，但使用更明确、更具搜索价值的关键词。
只输出改写后的问题，不要任何解释。

原问题: %s`, queryText)

	resp, err := s.client.CreateChatCompletion(context.Background(),
		openai.ChatCompletionRequest{
			Model:    s.model,
			Messages: []openai.ChatCompletionMessage{{Role: "user", Content: prompt}},
		},
	)
	if err != nil {
		return queryText, fmt.Errorf("rewriteQuery LLM 调用失败: %w", err)
	}

	rewritten := strings.TrimSpace(resp.Choices[0].Message.Content)
	if rewritten == "" {
		return queryText, nil
	}
	return rewritten, nil
}

// generateHyDE 生成假设性文档以提升检索效果。
func (s *SelfRAGStrategy) generateHyDE(queryText string) (string, error) {
	prompt := fmt.Sprintf(`请针对以下问题，写一段可能包含答案的文档片段。
这段文字将被用作检索查询，以找到真正包含答案的文档。
只输出文档内容，不要任何前缀或解释。

问题: %s`, queryText)

	resp, err := s.client.CreateChatCompletion(context.Background(),
		openai.ChatCompletionRequest{
			Model:    s.model,
			Messages: []openai.ChatCompletionMessage{{Role: "user", Content: prompt}},
		},
	)
	if err != nil {
		return "", fmt.Errorf("generateHyDE LLM 调用失败: %w", err)
	}

	return strings.TrimSpace(resp.Choices[0].Message.Content), nil
}
