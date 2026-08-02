// Package store 定义向量存储的数据类型和接口。
// VectorStore 接口抽象了向量数据库的基本操作（创建集合、插入、搜索、删除），
// MilvusVectorStore 是其具体实现。
package store

// ChunkEmbedding 文本块嵌入数据，用于写入向量数据库
type ChunkEmbedding struct {
	ChunkID   string                 // 分块 ID
	Content   string                 // 原始文本内容
	Embedding []float32              // 向量表示
	Metadata  map[string]interface{} // 元数据
}

// SearchResult 向量检索结果
type SearchResult struct {
	ChunkID  string                 // 分块 ID
	Content  string                 // 文本内容
	Score    float32                // 相似度分数
	Metadata map[string]interface{} // 元数据
}

// VectorStore 向量存储接口，定义向量数据库的基本操作
type VectorStore interface {
	// CreateCollection 创建集合
	CreateCollection(name string, dimension int) error

	// Upsert 插入或更新向量数据
	Upsert(collection string, data []*ChunkEmbedding) error

	// SearchDense 向量相似度搜索
	SearchDense(collection string, queryVector []float32, topK int, threshold float32) ([]*SearchResult, error)

	// DeleteBySource 根据来源文件删除向量数据
	DeleteBySource(collection, source string) error

	// DropCollection 删除集合
	DropCollection(name string) error

	// ListCollections 列出所有集合
	ListCollections() ([]string, error)
}
