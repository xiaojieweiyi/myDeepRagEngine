// Package chunker 定义文本分块器接口及其多种实现。
// 分块（Chunking）是 RAG 管线中的关键步骤：将长文档切分为适当大小的片段，
// 以便向量化后能精确匹配用户查询。不同场景需要不同的分块策略。
package chunker

import "github.com/deeprag/engine/pkg/parser"

// Chunk 文本分块结果
type Chunk struct {
	ID       string                 // 分块唯一标识（MD5 前12位）
	Content  string                 // 分块文本内容
	Metadata map[string]interface{} // 元数据
}

// Chunker 文本分块器接口
type Chunker interface {
	Chunk(result *parser.ParseResult) []*Chunk
}

// MetadataFrom 从 ParseResult 的 Metadata 构建 Chunk 元数据 Map
func MetadataFrom(meta parser.Metadata) map[string]interface{} {
	sections := ""
	if len(meta.Sections) > 0 {
		sections = meta.Sections[0]
		for i := 1; i < len(meta.Sections); i++ {
			sections += "|" + meta.Sections[i]
		}
	}
	return map[string]interface{}{
		"title":    meta.Title,
		"source":   meta.Source,
		"sections": sections,
	}
}
