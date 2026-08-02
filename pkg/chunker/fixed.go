// Package chunker — 此文件实现固定大小分块器。
// 按固定字符数切分文本，支持句子边界感知（避免在句中截断）和重叠（overlap）。
// 适用于文档结构不规则的场景，是最简单通用的分块方式。
package chunker

import (
	"crypto/md5"
	"fmt"
	"path/filepath"

	"github.com/deeprag/engine/pkg/parser"
)

// FixedSizeChunker 固定大小分块器，支持句子边界感知和重叠
type FixedSizeChunker struct {
	maxSize int // 每个分块的最大字符数
	overlap int // 相邻分块的重叠字符数
}

// NewFixedSizeChunker 创建固定大小分块器
func NewFixedSizeChunker(maxSize, overlap int) *FixedSizeChunker {
	return &FixedSizeChunker{
		maxSize: maxSize,
		overlap: overlap,
	}
}

// Chunk 将解析结果按固定大小切分为多个文本块
// 尊重句子边界：在 maxSize 附近寻找最近的句号或换行进行切分
func (c *FixedSizeChunker) Chunk(result *parser.ParseResult) []*Chunk {
	text := result.Content
	baseMeta := MetadataFrom(result.Metadata)
	var chunks []*Chunk

	// 使用 rune 切片处理多字节字符（如中文），避免按字节截断导致乱码
	runes := []rune(text)
	textLen := len(runes)

	start := 0
	index := 0

	for start < textLen {
		end := start + c.maxSize
		if end > textLen {
			end = textLen
		}

		// 尊重句子边界：向前找最近的句号/换行
		if end < textLen {
			splitPoint := findSplitPoint(runes, start, end)
			if splitPoint > start {
				end = splitPoint + 1 // 包含分隔符
			}
		}

		// 提取分块文本（去除首尾空白）
		chunkRunes := runes[start:end]
		chunkText := trimRunes(chunkRunes)
		if len(chunkText) > 0 {
			id := generateID(result.Metadata.Source, index)
			chunks = append(chunks, &Chunk{
				ID:       id,
				Content:  string(chunkText),
				Metadata: baseMeta,
			})
		}

		// 移动起始位置（考虑重叠）
		// 重叠设计：相邻分块共享 overlap 个字符，避免关键信息被截断在边界处
		nextStart := end - c.overlap
		// 防止无限循环：确保每次至少前进 maxSize - overlap 个字符
		minAdvance := c.maxSize - c.overlap
		if minAdvance < 1 {
			minAdvance = 1
		}
		if nextStart < start+minAdvance {
			nextStart = start + minAdvance
		}
		if nextStart <= start {
			nextStart = end
		}
		start = nextStart
		index++
	}

	return chunks
}

// findSplitPoint 在 [start, end) 范围内从后往前找最近的句子分隔位置
func findSplitPoint(runes []rune, start, end int) int {
	lastPeriod := -1
	lastNewline := -1

	for i := end - 1; i > start; i-- {
		r := runes[i]
		if r == '。' || r == '．' || r == '.' {
			lastPeriod = i
			break
		}
		if r == '\n' {
			lastNewline = i
			break
		}
	}

	splitPoint := lastPeriod
	if lastNewline > splitPoint {
		splitPoint = lastNewline
	}
	return splitPoint
}

// trimRunes 去除 rune 切片首尾的空白字符
func trimRunes(runes []rune) []rune {
	start := 0
	for start < len(runes) && isSpace(runes[start]) {
		start++
	}
	end := len(runes)
	for end > start && isSpace(runes[end-1]) {
		end--
	}
	return runes[start:end]
}

func isSpace(r rune) bool {
	return r == ' ' || r == '\t' || r == '\n' || r == '\r'
}

// generateID 基于源文件名和索引生成 MD5 前12位作为分块 ID。
// 使用哈希确保 ID 的唯一性和确定性（同一输入总是生成同一 ID）。
func generateID(source string, index int) string {
	fileName := filepath.Base(source)
	raw := fmt.Sprintf("%s_%d", fileName, index)
	hash := md5.Sum([]byte(raw))
	return fmt.Sprintf("%x", hash)[:12]
}

// 确保接口实现（编译期检查）
var _ Chunker = (*FixedSizeChunker)(nil)
