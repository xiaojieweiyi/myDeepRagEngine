// Package chunker — 此文件实现递归分块器。
// 按分隔符优先级递归切分文本：先尝试双换行（段落），再尝试单换行（行），
// 再尝试句号等标点，最后强制按字符切分。
// 优势是尽量保留语义完整的段落和句子。
package chunker

import (
	"crypto/md5"
	"fmt"
	"path/filepath"
	"strings"

	"github.com/deeprag/engine/pkg/parser"
)

// RecursiveChunker 按分隔符优先级递归切分文本。
// 默认分隔符优先级: ["\n\n", "\n", "。", "！", "？", " ", ""]
type RecursiveChunker struct {
	maxSize    int
	overlap    int
	separators []string
}

// NewRecursiveChunker 创建递归切分器。
func NewRecursiveChunker(maxSize, overlap int) *RecursiveChunker {
	return &RecursiveChunker{
		maxSize: maxSize,
		overlap: overlap,
		separators: []string{
			"\n\n", "\n", "。", "！", "？", " ", "",
		},
	}
}

// NewRecursiveChunkerWithSeparators 使用自定义分隔符创建递归切分器。
func NewRecursiveChunkerWithSeparators(maxSize, overlap int, separators []string) *RecursiveChunker {
	return &RecursiveChunker{
		maxSize:    maxSize,
		overlap:    overlap,
		separators: separators,
	}
}

// Chunk 实现 Chunker 接口。
func (rc *RecursiveChunker) Chunk(result *parser.ParseResult) []*Chunk {
	text := result.Content
	baseMeta := MetadataFrom(result.Metadata)

	pieces := rc.splitText(text, 0)
	var chunks []*Chunk

	for i, piece := range pieces {
		chunk := &Chunk{
			ID:       rc.generateID(result.Metadata.Source, i),
			Content:  piece,
			Metadata: baseMeta,
		}
		chunks = append(chunks, chunk)
	}
	return chunks
}

// splitText 递归切分文本：按当前级别的分隔符切分，
// 单个片段仍超限时递归到下一级更细粒度的分隔符。
func (rc *RecursiveChunker) splitText(text string, level int) []string {
	text = strings.TrimSpace(text)
	if text == "" {
		return nil
	}

	// 如果文本已经在 maxSize 以内，直接返回
	if len([]rune(text)) <= rc.maxSize {
		return []string{text}
	}

	// 所有分隔符都已尝试，强制按字符切分
	if level >= len(rc.separators) {
		return rc.fixedSplit(text)
	}

	sep := rc.separators[level]
	var subPieces []string

	if sep == "" {
		// 空分隔符 → 按字符强制切分
		return rc.fixedSplit(text)
	}

	// 按当前分隔符切分
	parts := strings.Split(text, sep)
	var current strings.Builder
	var result []string

	for _, part := range parts {
		partRunes := len([]rune(part))
		currentRunes := len([]rune(current.String()))

		if current.Len() > 0 && currentRunes+partRunes+1 > rc.maxSize {
			// 当前累积已满，保存
			result = append(result, current.String())
			// 处理 overlap
			current.Reset()
			if rc.overlap > 0 {
				overlapText := rc.getOverlapTail(result[len(result)-1])
				current.WriteString(overlapText)
			}
		}

		if partRunes > rc.maxSize {
			// 单个片段仍过大，递归到下一级分隔符
			if current.Len() > 0 {
				result = append(result, current.String())
				current.Reset()
			}
			subPieces = rc.splitText(part, level+1)
			result = append(result, subPieces...)
		} else {
			if current.Len() > 0 {
				current.WriteString(sep)
			}
			current.WriteString(part)
		}
	}

	if current.Len() > 0 {
		result = append(result, current.String())
	}

	return result
}

// fixedSplit 按固定字符数切分（带 overlap）。
func (rc *RecursiveChunker) fixedSplit(text string) []string {
	runes := []rune(text)
	var result []string

	i := 0
	for i < len(runes) {
		end := i + rc.maxSize
		if end > len(runes) {
			end = len(runes)
		}
		result = append(result, string(runes[i:end]))
		if end == len(runes) {
			break
		}
		i = end - rc.overlap
		if i <= 0 {
			i = end
		}
	}
	return result
}

// getOverlapTail 获取文本尾部用于 overlap 的部分。
func (rc *RecursiveChunker) getOverlapTail(text string) string {
	runes := []rune(text)
	if len(runes) <= rc.overlap {
		return text
	}
	return string(runes[len(runes)-rc.overlap:])
}

// generateID 基于源文件名和索引生成 MD5 前12位作为分块 ID。
func (rc *RecursiveChunker) generateID(source string, index int) string {
	fileName := filepath.Base(source)
	raw := fmt.Sprintf("%s_%d_recursive", fileName, index)
	hash := md5.Sum([]byte(raw))
	return fmt.Sprintf("%x", hash)[:12]
}

// 确保接口实现
var _ Chunker = (*RecursiveChunker)(nil)
