// Package chunker — 此文件实现按文档结构分块器。
// 利用 Markdown 标题层级（#、##、###）识别文档结构，按章节切分。
// 优势是保留文档的逻辑结构，每个分块对应一个完整的章节。
// 当章节超过 maxSize 时，自动退化为固定切分。
package chunker

import (
	"crypto/md5"
	"fmt"
	"path/filepath"
	"strings"

	"github.com/deeprag/engine/pkg/parser"
)

// StructureChunker 按文档结构（章节）切分。
// 使用 ParseResult.Metadata.Sections 来识别文档结构。
type StructureChunker struct {
	maxSize int
	overlap int
}

// NewStructureChunker 创建结构切分器。
func NewStructureChunker(maxSize, overlap int) *StructureChunker {
	return &StructureChunker{
		maxSize: maxSize,
		overlap: overlap,
	}
}

// Section 表示文档的一个章节。
type Section struct {
	Title   string
	Content string
	Level   int
}

// Chunk 实现 Chunker 接口。
func (sc *StructureChunker) Chunk(result *parser.ParseResult) []*Chunk {
	text := result.Content
	baseMeta := MetadataFrom(result.Metadata)
	var chunks []*Chunk

	sections := sc.extractSections(result, text)

	for i, section := range sections {
		sectionText := section.Content
		if section.Title != "" {
			sectionText = section.Title + "\n" + sectionText
		}

		textRunes := len([]rune(sectionText))

		if textRunes > sc.maxSize {
			// 章节过大，委托给固定切分
			pieces := sc.fixedSplit(sectionText)
			for j, piece := range pieces {
				meta := make(map[string]interface{})
				for k, v := range baseMeta {
					meta[k] = v
				}
				meta["sectionTitle"] = section.Title
				meta["sectionLevel"] = section.Level
				meta["index"] = j

				chunk := &Chunk{
					ID:       sc.generateID(result.Metadata.Source, i, j),
					Content:  piece,
					Metadata: meta,
				}
				chunks = append(chunks, chunk)
			}
		} else {
			meta := make(map[string]interface{})
			for k, v := range baseMeta {
				meta[k] = v
			}
			meta["sectionTitle"] = section.Title
			meta["sectionLevel"] = section.Level
			meta["index"] = i

			chunk := &Chunk{
				ID:       sc.generateID(result.Metadata.Source, i, 0),
				Content:  sectionText,
				Metadata: meta,
			}
			chunks = append(chunks, chunk)
		}
	}
	return chunks
}

// extractSections 从 ParseResult 中提取章节信息。
// 优先级：Metadata.Sections > Markdown 标题 > 整篇文档作为单个 section
func (sc *StructureChunker) extractSections(result *parser.ParseResult, content string) []Section {
	// 优先从 Metadata.Sections 提取 Markdown 标题结构
	if len(result.Metadata.Sections) > 0 {
		sections := sc.extractBySections(content, result.Metadata.Sections)
		if len(sections) > 0 {
			return sections
		}
	}

	// 尝试从内容中提取 Markdown 标题
	sections := sc.extractMarkdownSections(content)
	if len(sections) > 0 {
		return sections
	}

	// 如果仍然为空，将整个内容作为单个 section
	return []Section{
		{
			Title:   "",
			Content: content,
			Level:   0,
		},
	}
}

// extractBySections 根据已知 section 标题拆分内容。
func (sc *StructureChunker) extractBySections(content string, sectionTitles []string) []Section {
	var sections []Section

	// 找到每个标题在内容中的位置
	type headingPos struct {
		title string
		index int
	}
	var positions []headingPos

	for _, title := range sectionTitles {
		// 尝试多种标题格式
		patterns := []string{
			"# " + title + "\n",
			"## " + title + "\n",
			"### " + title + "\n",
			title + "\n",
		}
		for _, pattern := range patterns {
			idx := strings.Index(content, pattern)
			if idx >= 0 {
				positions = append(positions, headingPos{title: title, index: idx})
				break
			}
		}
	}

	// 按位置排序
	for i := 0; i < len(positions); i++ {
		start := positions[i].index
		var end int
		if i+1 < len(positions) {
			end = positions[i+1].index
		} else {
			end = len(content)
		}

		sectionContent := strings.TrimSpace(content[start:end])
		// 去掉标题行本身
		lines := strings.SplitN(sectionContent, "\n", 2)
		body := ""
		if len(lines) > 1 {
			body = strings.TrimSpace(lines[1])
		}

		sections = append(sections, Section{
			Title:   positions[i].title,
			Content: body,
			Level:   1,
		})
	}

	return sections
}

// extractMarkdownSections 从 Markdown 内容中提取标题结构。
func (sc *StructureChunker) extractMarkdownSections(content string) []Section {
	var sections []Section
	lines := strings.Split(content, "\n")

	var currentTitle string
	var currentLevel int
	var currentContent strings.Builder

	flushSection := func() {
		text := strings.TrimSpace(currentContent.String())
		if text != "" || currentTitle != "" {
			sections = append(sections, Section{
				Title:   currentTitle,
				Content: text,
				Level:   currentLevel,
			})
		}
		currentContent.Reset()
	}

	for _, line := range lines {
		trimmed := strings.TrimSpace(line)

		// 检测 Markdown 标题
		if strings.HasPrefix(trimmed, "#") {
			// 保存上一个 section
			flushSection()

			// 计算标题级别
			level := 0
			for _, ch := range trimmed {
				if ch == '#' {
					level++
				} else {
					break
				}
			}
			currentTitle = strings.TrimSpace(trimmed[level:])
			currentLevel = level
		} else {
			currentContent.WriteString(line)
			currentContent.WriteString("\n")
		}
	}

	// 保存最后一个 section
	flushSection()

	return sections
}

// fixedSplit 按固定大小切分。
func (sc *StructureChunker) fixedSplit(text string) []string {
	runes := []rune(text)
	var result []string

	i := 0
	for i < len(runes) {
		end := i + sc.maxSize
		if end > len(runes) {
			end = len(runes)
		}
		result = append(result, string(runes[i:end]))
		if end == len(runes) {
			break
		}
		i = end - sc.overlap
		if i <= 0 {
			i = end
		}
	}
	return result
}

// generateID 基于源文件名和索引生成 MD5 前12位作为分块 ID。
func (sc *StructureChunker) generateID(source string, sectionIdx, pieceIdx int) string {
	fileName := filepath.Base(source)
	raw := fmt.Sprintf("%s_section%d_piece%d_structure", fileName, sectionIdx, pieceIdx)
	hash := md5.Sum([]byte(raw))
	return fmt.Sprintf("%x", hash)[:12]
}

// 确保接口实现
var _ Chunker = (*StructureChunker)(nil)
