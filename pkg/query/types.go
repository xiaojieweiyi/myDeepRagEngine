// Package query 定义查询处理相关的类型和常量。
// 查询引擎通过意图分类、重写、HyDE、多查询扩展和分解等手段，
// 将用户原始查询优化为更适合检索的形式。
package query

// Intent 表示用户查询的意图类型。
type Intent string

const (
	// IntentFactual 事实型查询，如"什么是向量数据库"
	IntentFactual Intent = "FACTUAL"

	// IntentProcedural 过程型查询，如"如何部署 Milvus"
	IntentProcedural Intent = "PROCEDURAL"

	// IntentComparison 比较型查询，如"Milvus 和 Pinecone 的区别"
	IntentComparison Intent = "COMPARISON"

	// IntentChitchat 闲聊型查询，不需要检索
	IntentChitchat Intent = "CHITCHAT"
)

// ProcessedQuery 经过查询引擎处理后的结果。
type ProcessedQuery struct {
	// Original 原始查询
	Original string

	// Intent 识别出的意图
	Intent Intent

	// Rewritten 重写后的查询（优化检索效果）
	Rewritten string

	// HyDEAnswer 假设性答案（用于 HyDE 检索）
	HyDEAnswer string

	// Variants 多查询变体
	Variants []string

	// SubQueries 子查询（用于复杂查询分解）
	SubQueries []string
}
