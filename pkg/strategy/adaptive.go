// Package strategy — 此文件实现 Adaptive RAG 策略。
// Adaptive RAG 根据查询复杂度自动选择最优处理路径：
// - SIMPLE（简单）：直接稠密检索 → 生成
// - MEDIUM（中等）：查询引擎优化 → 混合检索 → 生成
// - COMPLEX（复杂）：分解为子查询 → 并行 Self-RAG → LLM 综合回答
// 通过 LLM 评估查询复杂度，实现成本和质量的动态平衡。
package strategy

import (
	"context"
	"fmt"
	"strings"
	"sync"

	"github.com/deeprag/engine/pkg/generator"
	"github.com/deeprag/engine/pkg/log"
	"github.com/deeprag/engine/pkg/query"
	"github.com/deeprag/engine/pkg/retriever"
	"github.com/deeprag/engine/pkg/store"
	"github.com/sashabaranov/go-openai"
)

// Complexity 查询复杂度等级，用于决定 RAG 处理路径。
type Complexity int

const (
	Simple   Complexity = iota // 简单：直接检索 + 生成
	Medium                     // 中等：查询引擎 + 混合检索 + 生成
	Complex                    // 复杂：分解查询 + 并行 Self-RAG + 综合
)

func (c Complexity) String() string {
	switch c {
	case Simple:
		return "SIMPLE"
	case Medium:
		return "MEDIUM"
	case Complex:
		return "COMPLEX"
	default:
		return "UNKNOWN"
	}
}

// AdaptiveRAGStrategy 自适应 RAG 策略：根据查询复杂度自动选择最优路径。
// SIMPLE: dense retrieve -> generate
// MEDIUM: query engine -> hybrid retrieve -> generate
// COMPLEX: decompose query -> parallel Self-RAG -> synthesize
type AdaptiveRAGStrategy struct {
	client      *openai.Client
	model       string
	retriever   *retriever.HybridRetriever
	gen         *generator.SimpleGenerator
	queryEngine *query.QueryEngine
	selfRAG     *SelfRAGStrategy
	collection  string
}

// NewAdaptiveRAGStrategy 创建自适应 RAG 策略实例。
func NewAdaptiveRAGStrategy(
	client *openai.Client,
	model string,
	ret *retriever.HybridRetriever,
	gen *generator.SimpleGenerator,
	qe *query.QueryEngine,
	selfRAG *SelfRAGStrategy,
	collection string,
) *AdaptiveRAGStrategy {
	return &AdaptiveRAGStrategy{
		client:      client,
		model:       model,
		retriever:   ret,
		gen:         gen,
		queryEngine: qe,
		selfRAG:     selfRAG,
		collection:  collection,
	}
}

// GetName 返回策略名称。
func (a *AdaptiveRAGStrategy) GetName() string {
	return "adaptive"
}

// Execute 执行自适应 RAG 流程：
// 1. assessComplexity — LLM 评估查询复杂度
// 2. 根据复杂度选择路径
func (a *AdaptiveRAGStrategy) Execute(queryText, collection string) (*generator.GenerationResult, error) {
	if collection == "" {
		collection = a.collection
	}

	// Step 1: 评估查询复杂度
	complexity, err := a.assessComplexity(queryText)
	if err != nil {
		log.Warn(fmt.Sprintf("[Adaptive] 复杂度评估失败: %v，默认 MEDIUM", err))
		complexity = Medium
	}

	log.Step(fmt.Sprintf("[Adaptive] 查询复杂度: %s", complexity))

	// Step 2: 根据复杂度选择路径
	switch complexity {
	case Simple:
		return a.executeSimple(queryText, collection)
	case Medium:
		return a.executeMedium(queryText, collection)
	case Complex:
		return a.executeComplex(queryText, collection)
	default:
		return a.executeMedium(queryText, collection)
	}
}

// executeSimple 简单路径：dense retrieve -> generate
func (a *AdaptiveRAGStrategy) executeSimple(queryText, collection string) (*generator.GenerationResult, error) {
	log.Step("[Adaptive/Simple] 执行检索...")
	result, err := a.retriever.Retrieve(queryText, collection)
	if err != nil {
		return nil, fmt.Errorf("简单路径检索失败: %w", err)
	}

	log.Step("[Adaptive/Simple] 生成回答")
	return a.gen.Generate(queryText, result)
}

// executeMedium 中等路径：query engine -> hybrid retrieve -> generate
func (a *AdaptiveRAGStrategy) executeMedium(queryText, collection string) (*generator.GenerationResult, error) {
	// 查询引擎优化
	enhancedQuery := queryText
	if a.queryEngine != nil {
		processed, err := a.queryEngine.Process(queryText)
		if err != nil {
			log.Warn(fmt.Sprintf("[Adaptive/Medium] 查询处理失败: %v", err))
		} else {
			// 优先使用重写后的查询
			if processed.Rewritten != "" {
				enhancedQuery = processed.Rewritten
			}
			log.Step(fmt.Sprintf("[Adaptive/Medium] 查询已优化: %s", enhancedQuery))
		}
	}

	// 混合检索
	log.Step("[Adaptive/Medium] 执行混合检索...")
	result, err := a.retriever.Retrieve(enhancedQuery, collection)
	if err != nil {
		return nil, fmt.Errorf("中等路径检索失败: %w", err)
	}

	log.Step("[Adaptive/Medium] 生成回答")
	return a.gen.Generate(queryText, result)
}

// subResult 子查询结果容器。
type subResult struct {
	queryText string
	result    *generator.GenerationResult
	err       error
}

// executeComplex 复杂路径：分解查询 -> 并行 Self-RAG -> 综合
func (a *AdaptiveRAGStrategy) executeComplex(queryText, collection string) (*generator.GenerationResult, error) {
	// 分解查询
	subQueries, err := a.decomposeQuery(queryText)
	if err != nil {
		log.Warn(fmt.Sprintf("[Adaptive/Complex] 查询分解失败: %v，回退到中等路径", err))
		return a.executeMedium(queryText, collection)
	}

	if len(subQueries) == 0 {
		return a.executeMedium(queryText, collection)
	}

	log.Step(fmt.Sprintf("[Adaptive/Complex] 分解为 %d 个子查询，并行执行 Self-RAG", len(subQueries)))

	// 并行执行 Self-RAG：为每个子查询启动独立 goroutine
	// 使用带缓冲 channel 收集结果，WaitGroup 确保所有 goroutine 完成后再关闭 channel
	ch := make(chan subResult, len(subQueries))
	var wg sync.WaitGroup

	for _, sq := range subQueries {
		wg.Add(1)
		// 将 sq 作为参数传入，避免闭包捕获循环变量问题
		go func(q string) {
			defer wg.Done()
			r, err := a.selfRAG.Execute(q, collection)
			ch <- subResult{queryText: q, result: r, err: err}
		}(sq)
	}

	wg.Wait()
	close(ch)

	// 收集结果
	var subResults []subResult
	for sr := range ch {
		subResults = append(subResults, sr)
	}

	// 综合所有子结果
	log.Step("[Adaptive/Complex] 综合子查询结果...")
	return a.synthesize(queryText, subResults)
}

// assessComplexity 通过 LLM 评估查询的复杂度等级。
func (a *AdaptiveRAGStrategy) assessComplexity(queryText string) (Complexity, error) {
	prompt := fmt.Sprintf(`评估以下问题的复杂度等级。只需要回答一个词：SIMPLE、MEDIUM 或 COMPLEX。

判断标准:
- SIMPLE: 简单事实性问题，单一关键词即可检索到答案
- MEDIUM: 需要多步推理或组合多个关键词才能检索到答案
- COMPLEX: 需要分解为多个独立子问题，综合多个来源才能完整回答

问题: %s`, queryText)

	resp, err := a.client.CreateChatCompletion(context.Background(),
		openai.ChatCompletionRequest{
			Model:    a.model,
			Messages: []openai.ChatCompletionMessage{{Role: "user", Content: prompt}},
		},
	)
	if err != nil {
		return Medium, fmt.Errorf("assessComplexity LLM 调用失败: %w", err)
	}

	answer := strings.TrimSpace(strings.ToUpper(resp.Choices[0].Message.Content))
	switch {
	case strings.Contains(answer, "SIMPLE"):
		return Simple, nil
	case strings.Contains(answer, "COMPLEX"):
		return Complex, nil
	default:
		return Medium, nil
	}
}

// decomposeQuery 通过 LLM 将复杂查询分解为多个子查询。
func (a *AdaptiveRAGStrategy) decomposeQuery(queryText string) ([]string, error) {
	prompt := fmt.Sprintf(`将以下复杂问题分解为多个独立的子问题，每个子问题可以独立检索和回答。
每行输出一个子问题，不要编号，不要任何额外说明。

问题: %s`, queryText)

	resp, err := a.client.CreateChatCompletion(context.Background(),
		openai.ChatCompletionRequest{
			Model:    a.model,
			Messages: []openai.ChatCompletionMessage{{Role: "user", Content: prompt}},
		},
	)
	if err != nil {
		return nil, fmt.Errorf("decomposeQuery LLM 调用失败: %w", err)
	}

	content := strings.TrimSpace(resp.Choices[0].Message.Content)
	if content == "" {
		return nil, fmt.Errorf("decomposeQuery 返回空结果")
	}

	// 按行分割，过滤空行
	var subQueries []string
	for _, line := range strings.Split(content, "\n") {
		line = strings.TrimSpace(line)
			// 移除可能的编号前缀（如 "1. "），LLM 不一定严格遵守格式要求
		if len(line) > 3 && line[0] >= '0' && line[0] <= '9' && (line[1] == '.' || line[1] == ')') {
			line = strings.TrimSpace(line[2:])
		}
		if line != "" {
			subQueries = append(subQueries, line)
		}
	}

	return subQueries, nil
}

// synthesize 将多个子查询的结果综合为最终回答。
func (a *AdaptiveRAGStrategy) synthesize(originalQuery string, subResults []subResult) (*generator.GenerationResult, error) {
	// 收集所有子答案和引用块（子查询可能检索到相同的文档片段，需去重）
	var subAnswers []string
	var allRetrievedChunks []*store.SearchResult
	seenChunkIDs := make(map[string]bool)

	for _, sr := range subResults {
		if sr.err != nil {
			log.Warn(fmt.Sprintf("[Adaptive/Complex] 子查询 '%s' 失败: %v", sr.queryText, sr.err))
			continue
		}
		if sr.result == nil {
			continue
		}

		subAnswers = append(subAnswers, fmt.Sprintf("子问题: %s\n回答: %s", sr.queryText, sr.result.Answer))

		for _, chunk := range sr.result.RetrievedChunks {
			if !seenChunkIDs[chunk.ChunkID] {
				seenChunkIDs[chunk.ChunkID] = true
				allRetrievedChunks = append(allRetrievedChunks, chunk)
			}
		}
	}

	if len(subAnswers) == 0 {
		return nil, fmt.Errorf("所有子查询均失败，无法综合回答")
	}

	// 通过 LLM 综合答案
	synthesisPrompt := fmt.Sprintf(`基于以下子问题的回答，综合生成一个完整、连贯的回答来回应原始问题。
不要简单拼接，要进行有机整合，消除冗余，保持逻辑清晰。

原始问题: %s

子问题及回答:
%s`, originalQuery, strings.Join(subAnswers, "\n\n"))

	resp, err := a.client.CreateChatCompletion(context.Background(),
		openai.ChatCompletionRequest{
			Model:    a.model,
			Messages: []openai.ChatCompletionMessage{{Role: "user", Content: synthesisPrompt}},
		},
	)
	if err != nil {
		return nil, fmt.Errorf("综合生成失败: %w", err)
	}

	finalAnswer := strings.TrimSpace(resp.Choices[0].Message.Content)

	return &generator.GenerationResult{
		Answer:             finalAnswer,
		CitedChunks:        []string{},
		HallucinationScore: -1,
		RetrievedChunks:    allRetrievedChunks,
	}, nil
}
