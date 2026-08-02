// Package chunker — 此文件实现语义分块器。
// 核心思路：将文本分为句子 → 计算相邻句子的 Embedding 余弦相似度 →
// 在相似度低于阈值处切分（语义断点）。
// 优势是分块边界恰好落在语义转折处，每个分块的内容更连贯。
package chunker

import (
	"crypto/md5"
	"fmt"
	"math"
	"path/filepath"
	"strings"

	"github.com/deeprag/engine/pkg/embedding"
	"github.com/deeprag/engine/pkg/parser"
)

// SemanticChunker 基于语义相似度切分文本。
// 将文本分为句子 → 计算相邻句子的余弦相似度 → 在相似度低于阈值处切分。
type SemanticChunker struct {
	embeddingService *embedding.EmbeddingService
	threshold        float64
	maxSize          int
	overlap          int
}

// NewSemanticChunker 创建语义切分器。
func NewSemanticChunker(embeddingService *embedding.EmbeddingService, threshold float64, maxSize, overlap int) *SemanticChunker {
	return &SemanticChunker{
		embeddingService: embeddingService,
		threshold:        threshold,
		maxSize:          maxSize,
		overlap:          overlap,
	}
}

// Chunk 实现 Chunker 接口。
func (sc *SemanticChunker) Chunk(result *parser.ParseResult) []*Chunk {
	text := result.Content
	baseMeta := MetadataFrom(result.Metadata)

	pieces := sc.semanticSplit(text)
	var chunks []*Chunk

	for i, piece := range pieces {
		chunk := &Chunk{
			ID:       sc.generateID(result.Metadata.Source, i),
			Content:  piece,
			Metadata: baseMeta,
		}
		chunks = append(chunks, chunk)
	}
	return chunks
}

// semanticSplit 执行语义切分。
func (sc *SemanticChunker) semanticSplit(text string) []string {
	sentences := sc.splitIntoSentences(text)
	if len(sentences) <= 1 {
		return []string{text}
	}

	// 为每个句子计算 embedding
	embeddings := make([][]float32, len(sentences))
	for i, sent := range sentences {
		vec, err := sc.embeddingService.Embed(sent)
		if err != nil {
			// embedding 失败时退回固定切分
			return sc.fixedSplit(text)
		}
		embeddings[i] = vec
	}

	// 计算相邻句子的余弦相似度
	similarities := make([]float64, len(sentences)-1)
	for i := 0; i < len(sentences)-1; i++ {
		similarities[i] = cosineSimilarity(embeddings[i], embeddings[i+1])
	}

	// 在相似度低于阈值处切分
	var groups [][]string
	currentGroup := []string{sentences[0]}

	for i := 1; i < len(sentences); i++ {
		if similarities[i-1] < sc.threshold {
			groups = append(groups, currentGroup)
			currentGroup = []string{sentences[i]}
		} else {
			currentGroup = append(currentGroup, sentences[i])
		}
	}
	if len(currentGroup) > 0 {
		groups = append(groups, currentGroup)
	}

	// 后处理：合并过小的片段（<100字符），切分过大的片段（>maxSize）。
	// 原因：语义切分可能产生极小或极大的片段，需要二次整理。
	var result []string
	var buffer strings.Builder

	for _, group := range groups {
		groupText := strings.Join(group, "")
		textRunes := len([]rune(groupText))

		if textRunes < 100 && buffer.Len() > 0 {
			// 过小：拼接到 buffer
			buffer.WriteString(groupText)
			if len([]rune(buffer.String())) >= 100 {
				result = append(result, buffer.String())
				buffer.Reset()
			}
		} else if textRunes > sc.maxSize {
			// 过大：先保存 buffer，再固定切分
			if buffer.Len() > 0 {
				result = append(result, buffer.String())
				buffer.Reset()
			}
			result = append(result, sc.fixedSplit(groupText)...)
		} else {
			if buffer.Len() > 0 {
				result = append(result, buffer.String())
				buffer.Reset()
			}
			result = append(result, groupText)
		}
	}
	if buffer.Len() > 0 {
		result = append(result, buffer.String())
	}

	return result
}

// splitIntoSentences 将文本切分为句子。
func (sc *SemanticChunker) splitIntoSentences(text string) []string {
	// 中文和英文常见句子分隔符
	separators := []rune{'。', '！', '？', '.', '!', '?'}
	newline := '\n'

	var result []string
	current := ""
	runes := []rune(text)

	for i, r := range runes {
		current += string(r)
		isSeparator := false
		for _, sep := range separators {
			if r == sep {
				isSeparator = true
				break
			}
		}
		// 换行也作为分隔
		if r == newline && i > 0 && runes[i-1] == newline {
			isSeparator = true
		}
		if isSeparator && len([]rune(strings.TrimSpace(current))) > 0 {
			result = append(result, strings.TrimSpace(current))
			current = ""
		}
	}

	if len([]rune(strings.TrimSpace(current))) > 0 {
		result = append(result, strings.TrimSpace(current))
	}

	return result
}

// fixedSplit 按固定大小切分。
func (sc *SemanticChunker) fixedSplit(text string) []string {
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

// cosineSimilarity 计算两个向量的余弦相似度。
// 公式：cos(θ) = (A·B) / (|A| × |B|)
// 结果范围 [-1, 1]，值越大表示越相似。
// 注意：输入为 float32 切片，但计算时转为 float64 以避免精度损失。
func cosineSimilarity(a, b []float32) float64 {
	if len(a) != len(b) {
		return 0
	}
	var dotProduct, normA, normB float64
	for i := range a {
		dotProduct += float64(a[i]) * float64(b[i])
		normA += float64(a[i]) * float64(a[i])
		normB += float64(b[i]) * float64(b[i])
	}
	if normA == 0 || normB == 0 {
		return 0
	}
	return dotProduct / (math.Sqrt(normA) * math.Sqrt(normB))
}

// generateID 基于源文件名和索引生成 MD5 前12位作为分块 ID。
func (sc *SemanticChunker) generateID(source string, index int) string {
	fileName := filepath.Base(source)
	raw := fmt.Sprintf("%s_%d_semantic", fileName, index)
	hash := md5.Sum([]byte(raw))
	return fmt.Sprintf("%x", hash)[:12]
}

// 确保接口实现
var _ Chunker = (*SemanticChunker)(nil)
