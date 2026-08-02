// Package retriever 定义检索器接口及其实现，负责从向量数据库中检索相关文档。
// 提供两种实现：DenseRetriever（纯向量检索）和 HybridRetriever（稠密+稀疏混合检索）。
package retriever

import "github.com/deeprag/engine/pkg/store"

// RetrievalResult 检索结果
type RetrievalResult struct {
	Query          string                // 原始查询文本
	Results        []*store.SearchResult // 检索到的文本块列表
	TotalRetrieved int                   // 检索到的总条数
}

// Retriever 检索器接口
type Retriever interface {
	Retrieve(queryText, collection string) (*RetrievalResult, error)
}
