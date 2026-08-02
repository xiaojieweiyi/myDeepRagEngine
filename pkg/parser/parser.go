// Package parser 定义文档解析器的接口和通用数据类型。
// 解析器负责将不同格式的文件（Markdown、PDF 等）转换为统一的 ParseResult 结构。
package parser

// Metadata 文档元数据
type Metadata struct {
	Title    string   // 文档标题
	Source   string   // 源文件路径
	Sections []string // 一级标题列表
}

// ParseResult 文档解析结果
type ParseResult struct {
	Content  string   // 文档全文内容
	Metadata Metadata // 元数据
}

// Parser 文档解析器接口
type Parser interface {
	Parse(filePath string) (*ParseResult, error)
}
