// Package reranker — 此文件实现基于 BGE 重排序模型的重排序器。
// BGE-reranker 是交叉编码器（Cross-Encoder），同时编码 query 和 document，
// 比双编码器（Bi-Encoder，即 Embedding 检索）更精确但更慢。
// 通过 Ollama 的 /api/rerank 端点调用模型。
package reranker

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"sort"
	"time"

	"github.com/deeprag/engine/pkg/log"
	"github.com/deeprag/engine/pkg/store"
)

// BGEReranker 使用 BGE 重排序模型（通过 Ollama API）进行重排序。
type BGEReranker struct {
	baseURL    string
	model      string
	httpClient *http.Client
}

// BGERerankerConfig BGE 重排序器配置。
type BGERerankerConfig struct {
	BaseURL string
	Model   string
	Timeout int // 秒
}

// rerankRequest Ollama rerank API 请求体。
type rerankRequest struct {
	Model     string   `json:"model"`
	Query     string   `json:"query"`
	Documents []string `json:"documents"`
}

// rerankResponse Ollama rerank API 响应体。
type rerankResponse struct {
	Results []rerankResult `json:"results"`
}

// rerankResult 单个重排序结果。
type rerankResult struct {
	Index          int     `json:"index"`
	RelevanceScore float64 `json:"relevance_score"`
}

// NewBGEReranker 创建 BGE 重排序器。
func NewBGEReranker(cfg BGERerankerConfig) *BGEReranker {
	timeout := 30
	if cfg.Timeout > 0 {
		timeout = cfg.Timeout
	}
	return &BGEReranker{
		baseURL: cfg.BaseURL,
		model:   cfg.Model,
		httpClient: &http.Client{
			Timeout: time.Duration(timeout) * time.Second,
		},
	}
}

// Rerank 实现 Reranker 接口。
func (b *BGEReranker) Rerank(query string, candidates []*store.SearchResult, topK int) ([]*store.SearchResult, error) {
	if len(candidates) == 0 {
		return candidates, nil
	}

	log.Step(fmt.Sprintf("BGE 重排序 %d 条候选文档...", len(candidates)))

	// 准备文档列表
	docs := make([]string, len(candidates))
	for i, c := range candidates {
		docs[i] = c.Content
	}

	// 构建请求
	reqBody := rerankRequest{
		Model:     b.model,
		Query:     query,
		Documents: docs,
	}

	jsonBody, err := json.Marshal(reqBody)
	if err != nil {
		return nil, fmt.Errorf("序列化请求失败: %w", err)
	}

	url := fmt.Sprintf("%s/api/rerank", b.baseURL)
	req, err := http.NewRequest("POST", url, bytes.NewReader(jsonBody))
	if err != nil {
		return nil, fmt.Errorf("创建请求失败: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")

	// 发送请求
	resp, err := b.httpClient.Do(req)
	if err != nil {
		log.Warn(fmt.Sprintf("BGE 重排序请求失败，降级为原始排序: %v", err))
		// 优雅降级：重排序模型不可用时，返回原始排序的 topK 结果
	// 这是一个重要的设计决策：宁可使用粗略排序，也不要因为重排序失败而阻断整个流程
		return b.gracefulDegradation(candidates, topK), nil
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		log.Warn(fmt.Sprintf("BGE 重排序 API 返回错误 (%d): %s，降级为原始排序", resp.StatusCode, string(body)))
		return b.gracefulDegradation(candidates, topK), nil
	}

	// 解析响应
	var rerankResp rerankResponse
	if err := json.NewDecoder(resp.Body).Decode(&rerankResp); err != nil {
		log.Warn(fmt.Sprintf("解析 BGE 响应失败: %v，降级为原始排序", err))
		return b.gracefulDegradation(candidates, topK), nil
	}

	// 构建重排序后的结果
	type scoredCandidate struct {
		candidate *store.SearchResult
		score     float64
	}

	var scored []scoredCandidate
	for _, r := range rerankResp.Results {
		if r.Index >= 0 && r.Index < len(candidates) {
			scored = append(scored, scoredCandidate{
				candidate: candidates[r.Index],
				score:     r.RelevanceScore,
			})
		}
	}

	// 按重排序分数降序排列
	sort.Slice(scored, func(i, j int) bool {
		return scored[i].score > scored[j].score
	})

	// 截取 topK
	if topK > len(scored) {
		topK = len(scored)
	}

	result := make([]*store.SearchResult, topK)
	for i := 0; i < topK; i++ {
		// 更新分数为重排序分数
		result[i] = &store.SearchResult{
			ChunkID:  scored[i].candidate.ChunkID,
			Content:  scored[i].candidate.Content,
			Score:    float32(scored[i].score),
			Metadata: scored[i].candidate.Metadata,
		}
	}

	log.Info(fmt.Sprintf("BGE 重排序完成，返回 %d 条结果", len(result)))
	return result, nil
}

// gracefulDegradation 优雅降级：返回原始排序的 topK 结果。
func (b *BGEReranker) gracefulDegradation(candidates []*store.SearchResult, topK int) []*store.SearchResult {
	if topK > len(candidates) {
		topK = len(candidates)
	}
	return candidates[:topK]
}
