// Package retriever — 此文件实现混合检索器（Hybrid Retriever）。
// 混合检索结合稠密检索（语义匹配）和稀疏检索（关键词匹配），
// 使用 RRF（Reciprocal Rank Fusion）算法融合两路结果，取长补短。
// 稠密检索擅长语义理解但可能遗漏精确关键词匹配；
// 稀疏检索擅长关键词匹配但缺乏语义理解。
package retriever

import (
	"fmt"
	"math"
	"sort"
	"strings"

	"github.com/deeprag/engine/pkg/embedding"
	"github.com/deeprag/engine/pkg/log"
	"github.com/deeprag/engine/pkg/store"
)

// HybridRetriever 混合检索器，结合稠密检索和稀疏检索（简化 BM25）。
// 使用 RRF (Reciprocal Rank Fusion) 融合两路结果。
type HybridRetriever struct {
	embeddingService *embedding.EmbeddingService
	vectorStore      store.VectorStore
	topK             int
	finalTopK        int
	scoreThreshold   float32
	denseWeight      float64
	sparseWeight     float64
	dynamicWeight    bool
	rrfK             int
}

// HybridRetrieverConfig 混合检索器配置。
type HybridRetrieverConfig struct {
	TopK           int
	FinalTopK      int
	ScoreThreshold float32
	DenseWeight    float64
	SparseWeight   float64
	DynamicWeight  bool
	RRFK           int
}

// NewHybridRetriever 创建混合检索器。
func NewHybridRetriever(
	embeddingService *embedding.EmbeddingService,
	vectorStore store.VectorStore,
	cfg HybridRetrieverConfig,
) *HybridRetriever {
	return &HybridRetriever{
		embeddingService: embeddingService,
		vectorStore:      vectorStore,
		topK:             cfg.TopK,
		finalTopK:        cfg.FinalTopK,
		scoreThreshold:   cfg.ScoreThreshold,
		denseWeight:      cfg.DenseWeight,
		sparseWeight:     cfg.SparseWeight,
		dynamicWeight:    cfg.DynamicWeight,
		rrfK:             cfg.RRFK,
	}
}

// Retrieve 实现 Retriever 接口。
func (hr *HybridRetriever) Retrieve(queryText, collection string) (*RetrievalResult, error) {
	log.Step("混合检索中...")

	// 计算动态权重（根据查询长度调整）
	denseW, sparseW := hr.denseWeight, hr.sparseWeight
	if hr.dynamicWeight {
		denseW, sparseW = hr.computeDynamicWeights(queryText)
		log.Info(fmt.Sprintf("动态权重 - 稠密: %.2f, 稀疏: %.2f", denseW, sparseW))
	}

	// 稠密检索路径
	log.Info("执行稠密检索...")
	queryVector, err := hr.embeddingService.Embed(queryText)
	if err != nil {
		return nil, fmt.Errorf("查询 embedding 失败: %w", err)
	}

	denseResults, err := hr.vectorStore.SearchDense(collection, queryVector, hr.topK, hr.scoreThreshold)
	if err != nil {
		return nil, fmt.Errorf("稠密检索失败: %w", err)
	}
	log.Info(fmt.Sprintf("稠密检索返回 %d 条结果", len(denseResults)))

	// 稀疏检索路径：在稠密检索结果上进行关键词匹配（简化 BM25）
	// 注意：这里复用了稠密检索的候选集，而非从全量文档中搜索，是一种性能优化
	log.Info("执行稀疏检索...")
	sparseResults := hr.sparseSearch(queryText, denseResults)
	log.Info(fmt.Sprintf("稀疏检索返回 %d 条结果", len(sparseResults)))

	// RRF 融合
	log.Info("RRF 融合中...")
	merged := hr.rrfFusion(denseResults, sparseResults, denseW, sparseW)

	// 截取 finalTopK
	if len(merged) > hr.finalTopK {
		merged = merged[:hr.finalTopK]
	}

	log.Info(fmt.Sprintf("最终返回 %d 条结果", len(merged)))

	return &RetrievalResult{
		Results:        merged,
		Query:          queryText,
		TotalRetrieved: len(merged),
	}, nil
}

// computeDynamicWeights 根据查询长度动态调整稠密/稀疏权重。
// 设计思路：短查询（<10字）语义信息不足，偏向稠密检索以获取语义理解；
// 长查询（>30字）包含更多关键词，偏向稀疏检索以利用精确匹配。
func (hr *HybridRetriever) computeDynamicWeights(query string) (float64, float64) {
	queryLen := len([]rune(query))

	// 短查询（<10字）：稠密权重高
	// 长查询（>30字）：稀疏权重高
	ratio := math.Min(float64(queryLen)/30.0, 1.0)
	denseW := 0.7 - 0.3*ratio // 0.7 → 0.4
	sparseW := 0.3 + 0.3*ratio // 0.3 → 0.6

	return denseW, sparseW
}

// sparseSearch 在稠密检索结果上进行关键词匹配（简化 BM25）。
func (hr *HybridRetriever) sparseSearch(query string, candidates []*store.SearchResult) []*store.SearchResult {
	queryTerms := hr.tokenize(query)
	if len(queryTerms) == 0 {
		return candidates
	}

	var results []*store.SearchResult
	for _, candidate := range candidates {
		contentTerms := hr.tokenize(candidate.Content)
		score := hr.computeSparseScore(queryTerms, contentTerms, len(contentTerms))
		if score > 0 {
			result := &store.SearchResult{
				Content:  candidate.Content,
				Score:    score,
				Metadata: candidate.Metadata,
				ChunkID:  candidate.ChunkID,
			}
			results = append(results, result)
		}
	}

	// 按分数排序
	sort.Slice(results, func(i, j int) bool {
		return results[i].Score > results[j].Score
	})

	return results
}

// computeSparseScore 计算简化的 BM25 分数。
// BM25 公式：score = Σ tf * (k1+1) / (tf + k1*(1-b+b*docLen/avgDocLen))
// 其中 tf=词频, k1=词频饱和参数(1.2), b=文档长度归一化参数(0.75)
// 这里省略了 IDF（逆文档频率），因为是在固定候选集上打分而非全量文档。
func (hr *HybridRetriever) computeSparseScore(queryTerms, docTerms []string, docLen int) float32 {
	// 统计文档中每个词的频率
	termFreq := make(map[string]int)
	for _, term := range docTerms {
		termFreq[term]++
	}

	var score float32
	k1 := float32(1.2)
	b := float32(0.75)
	avgDocLen := float32(500) // 假设平均文档长度

	for _, qTerm := range queryTerms {
		freq := termFreq[qTerm]
		if freq == 0 {
			continue
		}
		// 简化 BM25: tf * (k1 + 1) / (tf + k1 * (1 - b + b * docLen/avgDocLen))
		tf := float32(freq)
		numerator := tf * (k1 + 1)
		denominator := tf + k1*(1-b+b*float32(docLen)/avgDocLen)
		score += numerator / denominator
	}

	return score
}

// tokenize 简单分词：按空格和标点切分，转小写。
func (hr *HybridRetriever) tokenize(text string) []string {
	text = strings.ToLower(text)
	// 替换常见标点为空格
	replacer := strings.NewReplacer(
		",", " ", "。", " ", "、", " ", "，", " ",
		"！", " ", "？", " ", ":", " ", "；", " ",
		"(", " ", ")", " ", "（", " ", "）", " ",
		"\n", " ", "\t", " ",
	)
	text = replacer.Replace(text)

	var tokens []string
	for _, t := range strings.Split(text, " ") {
		t = strings.TrimSpace(t)
		if t != "" {
			tokens = append(tokens, t)
		}
	}
	return tokens
}

// rrfFusion 使用 RRF（Reciprocal Rank Fusion）融合稠密和稀疏检索结果。
// RRF 公式：score(d) = Σ weight / (k + rank(d))
// 其中 k=平滑常数（默认60），rank=文档在各自排序列表中的排名（从1开始）
// RRF 的优势：不需要分数归一化，直接基于排名融合，对极端分数不敏感。
func (hr *HybridRetriever) rrfFusion(
	denseResults, sparseResults []*store.SearchResult,
	denseWeight, sparseWeight float64,
) []*store.SearchResult {
	// 收集所有文档 ID
	scores := make(map[string]float64)
	docMap := make(map[string]*store.SearchResult)

	// 稠密检索排名：按排名位置计算 RRF 分数
	for rank, result := range denseResults {
		id := result.ChunkID
		if id == "" {
			id = result.Content // fallback：无 ChunkID 时用内容作标识
		}
		// RRF 核心公式：weight / (k + rank + 1)，rank+1 因为 rank 从 0 开始
		scores[id] += denseWeight / float64(hr.rrfK+rank+1)
		if _, exists := docMap[id]; !exists {
			docMap[id] = result
		}
	}

	// 稀疏检索排名：同样按 RRF 公式累加分数
	for rank, result := range sparseResults {
		id := result.ChunkID
		if id == "" {
			id = result.Content // fallback
		}
		scores[id] += sparseWeight / float64(hr.rrfK+rank+1)
		if _, exists := docMap[id]; !exists {
			docMap[id] = result
		}
	}

	// 构建融合结果：将 RRF 分数写入 Score 字段
	var merged []*store.SearchResult
	for id, score := range scores {
		result := docMap[id]
		// 创建新的 SearchResult 以避免修改原始数据（防御性拷贝）
		// float64 → float32 转换：RRF 分数精度损失可忽略
		merged = append(merged, &store.SearchResult{
			ChunkID:  result.ChunkID,
			Content:  result.Content,
			Score:    float32(score),
			Metadata: result.Metadata,
		})
	}

	// 按 RRF 分数排序
	sort.Slice(merged, func(i, j int) bool {
		return merged[i].Score > merged[j].Score
	})

	return merged
}
