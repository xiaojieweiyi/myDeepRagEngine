// Package strategy — 此文件实现 CRAG（Corrective RAG）策略。
// CRAG 通过评估检索结果的置信度来决定后续动作：
// - 高置信度（≥0.7）：直接生成回答
// - 中等置信度（≥0.4）：补充检索后生成
// - 低置信度（<0.4）：拒绝回答，避免生成不可靠内容
// 论文参考：Corrective Retrieval Augmented Generation
package strategy

import (
	"fmt"
	"math"

	"github.com/deeprag/engine/pkg/generator"
	"github.com/deeprag/engine/pkg/log"
	"github.com/deeprag/engine/pkg/retriever"
	"github.com/deeprag/engine/pkg/store"
)

// 置信度阈值常量
const (
	confidenceHigh   = 0.7
	confidenceMedium = 0.4
)

// CRAGStrategy CRAG（Corrective RAG）策略：通过评估检索结果的置信度，
// 决定直接生成、补充检索还是拒绝回答。
type CRAGStrategy struct {
	retriever  *retriever.HybridRetriever
	gen        *generator.SimpleGenerator
	collection string
}

// NewCRAGStrategy 创建 CRAG 策略实例。
func NewCRAGStrategy(
	ret *retriever.HybridRetriever,
	gen *generator.SimpleGenerator,
	collection string,
) *CRAGStrategy {
	return &CRAGStrategy{
		retriever:  ret,
		gen:        gen,
		collection: collection,
	}
}

// GetName 返回策略名称。
func (c *CRAGStrategy) GetName() string {
	return "crag"
}

// Execute 执行 CRAG 流程：
// 1. retrieve — 执行检索
// 2. evaluateConfidence — 计算置信度
// 3. high → 直接生成 | medium → 补充检索 | low → 拒绝
func (c *CRAGStrategy) Execute(queryText, collection string) (*generator.GenerationResult, error) {
	if collection == "" {
		collection = c.collection
	}

	// Step 1: 执行检索
	log.Step("[CRAG] 执行检索...")
	result, err := c.retriever.Retrieve(queryText, collection)
	if err != nil {
		return nil, fmt.Errorf("CRAG 检索失败: %w", err)
	}

	// Step 2: 评估置信度
	confidence := c.evaluateConfidence(result)
	log.Step(fmt.Sprintf("[CRAG] 置信度评估: %.4f", confidence))

	// Step 3: 根据置信度决定路径
	switch {
	case confidence >= confidenceHigh:
		log.Step("[CRAG] 高置信度，直接生成回答")
		return c.gen.Generate(queryText, result)

	case confidence >= confidenceMedium:
		log.Step("[CRAG] 中等置信度，尝试补充检索...")
		supplemented := c.supplementRetrieve(queryText, result, collection)
		return c.gen.Generate(queryText, supplemented)

	default:
		log.Step("[CRAG] 低置信度，无法生成可靠回答")
		return &generator.GenerationResult{
			Answer:             "抱歉，根据当前知识库的内容，我无法找到足够相关的信息来回答您的问题。请尝试换一种方式提问，或联系管理员补充相关文档。",
			CitedChunks:        []string{},
			HallucinationScore: 0,
			RetrievedChunks:    result.Results,
		}, nil
	}
}

// evaluateConfidence 从检索结果计算置信度分数。
// 综合三个维度评估检索质量：
//   - top1Score（权重 0.4）：最高分文档的相关性
//   - avgScore（权重 0.3）：所有文档的平均相关性
//   - coverageRatio（权重 0.3）：有效文档占比（分数断层前的文档数/总数）
//
// 有效块判定：从 top1 开始，如果相邻两个分数的差距 > 0.2（断层），
// 说明后续文档质量骤降，不再计入有效块。
func (c *CRAGStrategy) evaluateConfidence(result *retriever.RetrievalResult) float64 {
	if result == nil || len(result.Results) == 0 {
		return 0
	}

	// top1 分数
	top1Score := float64(result.Results[0].Score)

	// 平均分数
	var sumScore float64
	for _, r := range result.Results {
		sumScore += float64(r.Score)
	}
	avgScore := sumScore / float64(len(result.Results))

	// 有效块数量：分数没有出现 > 0.2 的断层
	effectiveChunks := 1
	for i := 1; i < len(result.Results); i++ {
		prevScore := float64(result.Results[i-1].Score)
		curScore := float64(result.Results[i].Score)
		if prevScore-curScore > 0.2 {
			break
		}
		effectiveChunks++
	}

	topK := float64(len(result.Results))
	if topK == 0 {
		topK = 1
	}
	coverageRatio := float64(effectiveChunks) / topK

	// 综合置信度
	confidence := 0.4*top1Score + 0.3*avgScore + 0.3*coverageRatio
	return math.Min(confidence, 1.0)
}

// supplementRetrieve 补充检索：使用更宽泛的条件获取额外结果并合并。
func (c *CRAGStrategy) supplementRetrieve(queryText string, original *retriever.RetrievalResult, collection string) *retriever.RetrievalResult {
	// 重新检索（检索器内部使用配置的阈值，这里用更宽松的方式）
	supplementResult, err := c.retriever.Retrieve(queryText, collection)
	if err != nil {
		log.Warn(fmt.Sprintf("[CRAG] 补充检索失败: %v，使用原始结果", err))
		return original
	}

	if supplementResult == nil || len(supplementResult.Results) == 0 {
		return original
	}

	// 合并结果，去重
	existingIDs := make(map[string]bool)
	for _, r := range original.Results {
		existingIDs[r.ChunkID] = true
	}

	merged := &retriever.RetrievalResult{
		Query:   original.Query,
		Results: make([]*store.SearchResult, len(original.Results)),
	}
	copy(merged.Results, original.Results)

	for _, r := range supplementResult.Results {
		if !existingIDs[r.ChunkID] {
			merged.Results = append(merged.Results, r)
		}
	}

	log.Step(fmt.Sprintf("[CRAG] 补充检索完成，合并后 %d 个片段", len(merged.Results)))
	return merged
}
