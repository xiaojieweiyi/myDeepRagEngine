// Package reranker — 此文件实现基于 LLM 的重排序器。
// Ollama 当前版本尚不支持 /api/rerank 端点，
// 因此使用 /api/chat 端点让 LLM 对候选文档打相关性分数，实现重排序。
// 这种方法本质上是用通用 LLM 模拟交叉编码器（Cross-Encoder）的行为。
package reranker

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/deeprag/engine/pkg/log"
	"github.com/deeprag/engine/pkg/store"
)

// LLMReranker 使用 LLM（通过 Ollama /api/chat）进行重排序。
type LLMReranker struct {
	baseURL    string
	model      string
	httpClient *http.Client
}

// LLMRerankerConfig LLM 重排序器配置。
type LLMRerankerConfig struct {
	BaseURL string
	Model   string
	Timeout int // 秒
}

// chatRequest Ollama chat API 请求体。
type chatRequest struct {
	Model    string        `json:"model"`
	Messages []chatMessage `json:"messages"`
	Stream   bool          `json:"stream"`
}

type chatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// chatResponse Ollama chat API 响应体。
type chatResponse struct {
	Message struct {
		Content string `json:"content"`
	} `json:"message"`
}

// NewLLMReranker 创建 LLM 重排序器。
func NewLLMReranker(cfg LLMRerankerConfig) *LLMReranker {
	timeout := 30
	if cfg.Timeout > 0 {
		timeout = cfg.Timeout
	}
	return &LLMReranker{
		baseURL: cfg.BaseURL,
		model:   cfg.Model,
		httpClient: &http.Client{
			Timeout: time.Duration(timeout) * time.Second,
		},
	}
}

// Rerank 实现 Reranker 接口。
// 将所有候选文档一次性发送给 LLM，让其打分后重排序。
func (lr *LLMReranker) Rerank(query string, candidates []*store.SearchResult, topK int) ([]*store.SearchResult, error) {
	if len(candidates) == 0 {
		return candidates, nil
	}

	log.Step(fmt.Sprintf("LLM 重排序 %d 条候选文档 (模型: %s)...", len(candidates), lr.model))

	// 构建评分 prompt
	var docBuilder strings.Builder
	for i, c := range candidates {
		content := c.Content
		if len([]rune(content)) > 300 {
			content = string([]rune(content)[:300]) + "..."
		}
		docBuilder.WriteString(fmt.Sprintf("[%d] %s\n", i+1, content))
	}

	prompt := fmt.Sprintf(
		"你是一个文档相关性评分专家。请评估以下每个文档与查询的相关性。\n\n"+
			"查询: %s\n\n"+
			"文档:\n%s\n"+
			"请对每个文档给出 0.0 到 1.0 之间的相关性分数（0=完全不相关，1=完全匹配）。\n"+
			"只输出 JSON 数组，不要输出其他内容。格式: [0.9, 0.3, 0.7, ...]",
		query, docBuilder.String(),
	)

	// 构建请求
	reqBody := chatRequest{
		Model: lr.model,
		Messages: []chatMessage{
			{Role: "user", Content: prompt},
		},
		Stream: false,
	}

	jsonBody, err := json.Marshal(reqBody)
	if err != nil {
		return nil, fmt.Errorf("序列化请求失败: %w", err)
	}

	url := fmt.Sprintf("%s/api/chat", lr.baseURL)
	req, err := http.NewRequest("POST", url, bytes.NewReader(jsonBody))
	if err != nil {
		return nil, fmt.Errorf("创建请求失败: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")

	// 发送请求
	resp, err := lr.httpClient.Do(req)
	if err != nil {
		log.Warn(fmt.Sprintf("LLM 重排序请求失败，降级为原始排序: %v", err))
		return lr.gracefulDegradation(candidates, topK), nil
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		log.Warn(fmt.Sprintf("LLM 重排序 API 返回错误 (%d): %s，降级为原始排序", resp.StatusCode, string(body)))
		return lr.gracefulDegradation(candidates, topK), nil
	}

	// 解析响应
	var chatResp chatResponse
	if err := json.NewDecoder(resp.Body).Decode(&chatResp); err != nil {
		log.Warn(fmt.Sprintf("解析 LLM 响应失败: %v，降级为原始排序", err))
		return lr.gracefulDegradation(candidates, topK), nil
	}

	// 从 LLM 输出中提取分数
	scores := parseScores(chatResp.Message.Content, len(candidates))
	if scores == nil {
		log.Warn("无法解析 LLM 评分结果，降级为原始排序")
		return lr.gracefulDegradation(candidates, topK), nil
	}

	// 构建重排序后的结果
	type scoredCandidate struct {
		candidate *store.SearchResult
		score     float64
	}

	var scored []scoredCandidate
	for i, c := range candidates {
		s := 0.5
		if i < len(scores) {
			s = scores[i]
		}
		scored = append(scored, scoredCandidate{candidate: c, score: s})
	}

	// 按分数降序排列
	sort.Slice(scored, func(i, j int) bool {
		return scored[i].score > scored[j].score
	})

	// 截取 topK
	if topK > len(scored) {
		topK = len(scored)
	}

	result := make([]*store.SearchResult, topK)
	for i := 0; i < topK; i++ {
		result[i] = &store.SearchResult{
			ChunkID:  scored[i].candidate.ChunkID,
			Content:  scored[i].candidate.Content,
			Score:    float32(scored[i].score),
			Metadata: scored[i].candidate.Metadata,
		}
	}

	log.Info(fmt.Sprintf("LLM 重排序完成，返回 %d 条结果", len(result)))
	return result, nil
}

// parseScores 从 LLM 输出中解析分数数组。
// 容错处理：支持 markdown 代码块、多余文本、不完整数组等格式。
func parseScores(content string, expectedLen int) []float64 {
	content = strings.TrimSpace(content)

	// 去除 markdown 代码块包装
	re := regexp.MustCompile("(?s)```(?:json)?\\s*\n?(.*?)\n?```")
	if matches := re.FindStringSubmatch(content); len(matches) > 1 {
		content = strings.TrimSpace(matches[1])
	}

	// 提取 JSON 数组
	start := strings.Index(content, "[")
	end := strings.LastIndex(content, "]")
	if start < 0 || end < 0 || end <= start {
		return nil
	}

	jsonArray := content[start : end+1]

	var scores []float64
	if err := json.Unmarshal([]byte(jsonArray), &scores); err != nil {
		// 逐个提取数字
		re2 := regexp.MustCompile(`(\d+\.?\d*)`)
		matches := re2.FindAllString(jsonArray, -1)
		for _, m := range matches {
			if s, err := strconv.ParseFloat(m, 64); err == nil {
				scores = append(scores, s)
			}
		}
	}

	if len(scores) == 0 {
		return nil
	}

	if len(scores) != expectedLen {
		log.Dim(fmt.Sprintf("LLM 返回 %d 个分数，期望 %d 个", len(scores), expectedLen))
		for len(scores) < expectedLen {
			scores = append(scores, 0.5)
		}
		if len(scores) > expectedLen {
			scores = scores[:expectedLen]
		}
	}

	return scores
}

// gracefulDegradation 优雅降级：返回原始排序的 topK 结果。
func (lr *LLMReranker) gracefulDegradation(candidates []*store.SearchResult, topK int) []*store.SearchResult {
	if topK > len(candidates) {
		topK = len(candidates)
	}
	return candidates[:topK]
}

// 确保接口实现（编译期检查）
var _ Reranker = (*LLMReranker)(nil)
