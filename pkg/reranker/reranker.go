// Package reranker 定义重排序器接口及其实现。
// 重排序是在初步检索后，使用更精确的模型（如交叉编码器）对候选文档重新打分，
// 提升最终返回结果的相关性排序。
package reranker

import "github.com/deeprag/engine/pkg/store"

// Reranker 重排序接口。
type Reranker interface {
	// Rerank 对候选文档进行重排序。
	// 返回 topK 个最相关的文档，按相关性降序排列。
	Rerank(query string, candidates []*store.SearchResult, topK int) ([]*store.SearchResult, error)
}
