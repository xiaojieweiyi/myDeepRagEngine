// Package parser — 此文件实现解析器路由。
// 根据文件扩展名自动选择对应的解析器（路由模式），上层代码无需关心文件格式。
package parser

import (
	"fmt"
	"path/filepath"
	"strings"
)

// ParserRouter 根据文件扩展名路由到对应的解析器
type ParserRouter struct {
	markdownParser *MarkdownParser
	pdfParser      *PdfParser
}

// NewParserRouter 创建解析器路由
func NewParserRouter() *ParserRouter {
	return &ParserRouter{
		markdownParser: NewMarkdownParser(),
		pdfParser:      NewPdfParser(),
	}
}

// Parse 根据文件扩展名自动选择解析器进行解析
func (r *ParserRouter) Parse(filePath string) (*ParseResult, error) {
	ext := getExtension(filePath)
	switch strings.ToLower(ext) {
	case "md", "markdown":
		return r.markdownParser.Parse(filePath)
	case "pdf":
		return r.pdfParser.Parse(filePath)
	default:
		return nil, fmt.Errorf("不支持的文件格式: %s", ext)
	}
}

// Supports 检查文件格式是否受支持
func (r *ParserRouter) Supports(filePath string) bool {
	ext := strings.ToLower(getExtension(filePath))
	return ext == "md" || ext == "markdown" || ext == "pdf"
}

// getExtension 提取文件扩展名（不含点号）
func getExtension(filePath string) string {
	name := filepath.Base(filePath)
	dot := strings.LastIndex(name, ".")
	if dot < 0 {
		return ""
	}
	return name[dot+1:]
}
