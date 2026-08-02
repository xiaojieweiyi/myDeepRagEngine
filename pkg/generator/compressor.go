// Package generator — 此文件实现上下文压缩器。
// 上下文压缩是 RAG 管线中控制 LLM 输入大小的关键组件：
// 按分数阈值过滤低质量文档，按总字符数限制截取，避免超出 LLM 上下文窗口。
package generator

import (
	"fmt"
	"sort"

	"github.com/deeprag/engine/pkg/log"
	"github.com/deeprag/engine/pkg/store"
)

// ContextCompressor 上下文压缩器。
// 按分数阈值过滤，并限制总上下文字符数。
type ContextCompressor struct {
	scoreThreshold float32
	maxContextChars int
}

// ContextCompressorConfig 上下文压缩器配置。
type ContextCompressorConfig struct {
	ScoreThreshold  float32
	MaxContextChars int
}

// NewContextCompressor 创建上下文压缩器。
// maxChars 默认 12000（约 3000 tokens），可通过配置覆盖。
func NewContextCompressor(cfg ContextCompressorConfig) *ContextCompressor {
	maxChars := 12000 // 默认约 3000 tokens（中文约 4 字符/token）
	if cfg.MaxContextChars > 0 {
		maxChars = cfg.MaxContextChars
	}
	return &ContextCompressor{
		scoreThreshold:  cfg.ScoreThreshold,
		maxContextChars: maxChars,
	}
}

// Compress 压缩候选文档，返回过滤后的结果。
func (cc *ContextCompressor) Compress(candidates []*store.SearchResult) []*store.SearchResult {
	if len(candidates) == 0 {
		return candidates
	}

	log.Step(fmt.Sprintf("压缩上下文: %d 条候选文档，阈值=%.2f", len(candidates), cc.scoreThreshold))

	// Step 1: 检测分数范围 — 如果最高分远低于阈值，说明是 RRF 分数，跳过分数过滤
	useScoreFilter := true
	maxScore := float32(0)
	for _, c := range candidates {
		if c.Score > maxScore {
			maxScore = c.Score
		}
	}
	if cc.scoreThreshold > 0 && maxScore < cc.scoreThreshold {
		log.Info(fmt.Sprintf("最高分 %.4f 远低于阈值 %.2f (RRF 分数)，跳过分数过滤", maxScore, cc.scoreThreshold))
		useScoreFilter = false
	}

	// Step 2: 按分数过滤
	var filtered []*store.SearchResult
	for _, c := range candidates {
		if useScoreFilter && c.Score < cc.scoreThreshold {
			continue
		}
		filtered = append(filtered, c)
	}

	// 按分数降序排序
	sort.Slice(filtered, func(i, j int) bool {
		return filtered[i].Score > filtered[j].Score
	})

	// Step 2: 按总字符数限制截取
	var result []*store.SearchResult
	totalChars := 0

	for _, c := range filtered {
		contentLen := len([]rune(c.Content))
		if totalChars+contentLen > cc.maxContextChars {
			// 如果加上当前文档会超限，尝试截断内容
			remaining := cc.maxContextChars - totalChars
			if remaining > 100 { // 至少保留 100 字符
				truncated := &store.SearchResult{
					ChunkID:  c.ChunkID,
					Content:  string([]rune(c.Content)[:remaining]) + "...",
					Score:    c.Score,
					Metadata: c.Metadata,
				}
				result = append(result, truncated)
			}
			break
		}
		result = append(result, c)
		totalChars += contentLen
	}

	log.Info(fmt.Sprintf("压缩完成: %d → %d 条文档，总字符数: %d", len(candidates), len(result), totalChars))

	return result
}
