// Package retriever — 此文件实现稠密检索器（Dense Retriever）。
// 稠密检索将查询文本通过 Embedding 模型转为向量，在向量数据库中做最近邻搜索（COSINE 相似度），
// 是最基础的语义检索方式。
package retriever

import (
	"fmt"

	"github.com/deeprag/engine/pkg/config"
	"github.com/deeprag/engine/pkg/embedding"
	"github.com/deeprag/engine/pkg/log"
	"github.com/deeprag/engine/pkg/store"
)

// DenseRetriever 稠密检索器实现
// 流程：将查询文本转换为向量 -> 在向量数据库中进行相似度搜索 -> 返回检索结果
type DenseRetriever struct {
	embeddingService *embedding.EmbeddingService
	vectorStore      store.VectorStore
	topK             int
	scoreThreshold   float32
}

// NewDenseRetriever 创建稠密检索器
func NewDenseRetriever(
	embeddingService *embedding.EmbeddingService,
	vectorStore store.VectorStore,
	cfg config.RetrieverConfig,
) *DenseRetriever {
	return &DenseRetriever{
		embeddingService: embeddingService,
		vectorStore:      vectorStore,
		topK:             cfg.TopK,
		scoreThreshold:   cfg.ScoreThreshold,
	}
}

// Retrieve 执行稠密检索：查询文本 -> 向量化 -> 相似度搜索
func (r *DenseRetriever) Retrieve(queryText, collection string) (*RetrievalResult, error) {
	log.Step(fmt.Sprintf("开始检索: %s", queryText))

	// 将查询文本向量化
	queryVector, err := r.embeddingService.Embed(queryText)
	if err != nil {
		return nil, fmt.Errorf("查询向量化失败: %w", err)
	}
	log.Step(fmt.Sprintf("查询向量生成完成 (维度=%d)", len(queryVector)))

	// 执行向量相似度搜索
	results, err := r.vectorStore.SearchDense(collection, queryVector, r.topK, r.scoreThreshold)
	if err != nil {
		return nil, fmt.Errorf("向量搜索失败: %w", err)
	}
	log.Step(fmt.Sprintf("检索到 %d 条相关结果", len(results)))

	return &RetrievalResult{
		Query:          queryText,
		Results:        results,
		TotalRetrieved: len(results),
	}, nil
}

// 确保接口实现（编译期检查）
var _ Retriever = (*DenseRetriever)(nil)
