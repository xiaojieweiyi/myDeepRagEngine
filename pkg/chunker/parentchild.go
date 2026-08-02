package chunker

import (
	"crypto/md5"
	"fmt"
	"path/filepath"
	"strings"

	"github.com/deeprag/engine/pkg/parser"
)

// ParentChildChunker 两级切分：父 chunk（大）和子 chunk（小）。
// 父 chunk 用于上下文增强，子 chunk 用于精确检索。
type ParentChildChunker struct {
	maxSize       int
	overlap       int
	childSize     int
	childOverlap  int
}

// NewParentChildChunker 创建父子切分器。
func NewParentChildChunker(maxSize, overlap, childSize, childOverlap int) *ParentChildChunker {
	return &ParentChildChunker{
		maxSize:      maxSize,
		overlap:      overlap,
		childSize:    childSize,
		childOverlap: childOverlap,
	}
}

// Chunk 实现 Chunker 接口，返回父 chunk 和子 chunk。
func (pc *ParentChildChunker) Chunk(result *parser.ParseResult) []*Chunk {
	text := result.Content
	baseMeta := MetadataFrom(result.Metadata)
	var chunks []*Chunk

	parentPieces := pc.fixedSplit(text, pc.maxSize, pc.overlap)

	for pIdx, parentText := range parentPieces {
		parentID := pc.generateID(result.Metadata.Source, "parent", pIdx)

		// 添加父 chunk
		parentMeta := make(map[string]interface{})
		for k, v := range baseMeta {
			parentMeta[k] = v
		}
		parentMeta["isParent"] = true
		parentMeta["index"] = pIdx

		parentChunk := &Chunk{
			ID:       parentID,
			Content:  parentText,
			Metadata: parentMeta,
		}
		chunks = append(chunks, parentChunk)

		// 将父 chunk 切分为子 chunk
		childPieces := pc.fixedSplit(parentText, pc.childSize, pc.childOverlap)
		for cIdx, childText := range childPieces {
			childID := pc.generateID(result.Metadata.Source, "child", pIdx*100+cIdx)

			childMeta := make(map[string]interface{})
			for k, v := range baseMeta {
				childMeta[k] = v
			}
			childMeta["isParent"] = false
			childMeta["parentId"] = parentID
			childMeta["index"] = cIdx
			childMeta["parentIdx"] = pIdx

			childChunk := &Chunk{
				ID:       childID,
				Content:  childText,
				Metadata: childMeta,
			}
			chunks = append(chunks, childChunk)
		}
	}
	return chunks
}

// fixedSplit 按固定大小切分文本。
func (pc *ParentChildChunker) fixedSplit(text string, maxSize, overlap int) []string {
	text = strings.TrimSpace(text)
	if text == "" {
		return nil
	}

	runes := []rune(text)
	if len(runes) <= maxSize {
		return []string{text}
	}

	var result []string
	i := 0
	for i < len(runes) {
		end := i + maxSize
		if end > len(runes) {
			end = len(runes)
		}
		result = append(result, string(runes[i:end]))
		if end == len(runes) {
			break
		}
		i = end - overlap
		if i <= 0 {
			i = end
		}
	}
	return result
}

// generateID 基于源文件名和索引生成 MD5 前12位作为分块 ID。
func (pc *ParentChildChunker) generateID(source, prefix string, index int) string {
	fileName := filepath.Base(source)
	raw := fmt.Sprintf("%s_%s_%d_parentchild", fileName, prefix, index)
	hash := md5.Sum([]byte(raw))
	return fmt.Sprintf("%x", hash)[:12]
}

// 确保接口实现
var _ Chunker = (*ParentChildChunker)(nil)
