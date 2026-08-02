// Package parser — 此文件实现 PDF 文档解析器。
// 使用 ledongthuc/pdf 库逐页提取 PDF 文本内容。
// 注意：PDF 解析质量取决于 PDF 文件本身是否包含可提取的文本层（扫描件无法提取）。
package parser

import (
	"fmt"
	"path/filepath"
	"strings"

	"github.com/ledongthuc/pdf"
)

// PdfParser PDF 文档解析器
type PdfParser struct{}

// NewPdfParser 创建 PDF 解析器
func NewPdfParser() *PdfParser {
	return &PdfParser{}
}

// Parse 解析 PDF 文件，逐页提取文本内容
func (p *PdfParser) Parse(filePath string) (*ParseResult, error) {
	// 打开 PDF 文件
	f, reader, err := pdf.Open(filePath)
	if err != nil {
		return nil, fmt.Errorf("打开 PDF 文件失败: %w", err)
	}
	defer f.Close()

	// 获取总页数
	numPages := reader.NumPage()

	var textBuilder strings.Builder

	// 逐页提取文本
	for pageNum := 1; pageNum <= numPages; pageNum++ {
		page := reader.Page(pageNum)
		if page.V.IsNull() {
			continue
		}

		content, err := page.GetPlainText(nil)
		if err != nil {
			// 单页提取失败不中断，跳过
			continue
		}

		textBuilder.WriteString(content)
		if pageNum < numPages {
			textBuilder.WriteString("\n")
		}
	}

	title := filepath.Base(filePath)

	return &ParseResult{
		Content: textBuilder.String(),
		Metadata: Metadata{
			Title:    title,
			Source:   filePath,
			Sections: []string{},
		},
	}, nil
}
