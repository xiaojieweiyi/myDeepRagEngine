// Package parser — 此文件实现 Markdown 文档解析器。
// 提取 Markdown 文件中的文本内容和标题结构（一级标题列表），供后续分块器使用。
package parser

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// MarkdownParser Markdown 文档解析器
type MarkdownParser struct{}

// NewMarkdownParser 创建 Markdown 解析器
func NewMarkdownParser() *MarkdownParser {
	return &MarkdownParser{}
}

// Parse 解析 Markdown 文件，提取内容和标题元数据
func (p *MarkdownParser) Parse(filePath string) (*ParseResult, error) {
	data, err := os.ReadFile(filePath)
	if err != nil {
		return nil, fmt.Errorf("读取 Markdown 文件失败: %w", err)
	}

	content := string(data)

	// 提取一级标题作为 sections
	var sections []string
	for _, line := range strings.Split(content, "\n") {
		trimmed := strings.TrimSpace(line)
		if strings.HasPrefix(trimmed, "# ") {
			sections = append(sections, strings.TrimSpace(trimmed[2:]))
		}
	}

	// 标题：取第一个一级标题，没有则用文件名
	title := filepath.Base(filePath)
	if len(sections) > 0 {
		title = sections[0]
	}

	return &ParseResult{
		Content: content,
		Metadata: Metadata{
			Title:    title,
			Source:   filePath,
			Sections: sections,
		},
	}, nil
}
