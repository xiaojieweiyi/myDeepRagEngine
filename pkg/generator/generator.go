// Package generator 定义生成器相关的数据类型。
// GenerationResult 是所有策略统一返回的结果结构，包含回答、引用、幻觉分数和检索到的文档。
package generator

import "github.com/deeprag/engine/pkg/store"

// GenerationResult LLM 生成的回答结果
type GenerationResult struct {
	Answer             string                // LLM 生成的回答
	CitedChunks        []string              // 引用的文本块（Stage 1 暂不使用，为空列表）
	HallucinationScore float32               // 幻觉检测分数（Stage 1 暂不使用，固定为 -1）
	RetrievedChunks    []*store.SearchResult // 检索到的相关文本块
}
