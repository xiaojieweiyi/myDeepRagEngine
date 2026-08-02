// Package embedding 实现基于 Ollama API 的文本向量化（Embedding）服务。
// 将文本转换为高维浮点向量，用于语义相似度计算和向量检索。
// 向量化是 RAG 管线中的桥梁：将自然语言转换为数学空间中的点，使相似语义的文本距离更近。
package embedding

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"time"

	"github.com/deeprag/engine/pkg/config"
	"github.com/deeprag/engine/pkg/log"
)

// EmbeddingService 基于 Ollama API 的文本向量化服务
type EmbeddingService struct {
	baseUrl    string
	model      string
	httpClient *http.Client
}

// NewEmbeddingService 创建 Embedding 服务
func NewEmbeddingService(cfg config.EmbeddingConfig) *EmbeddingService {
	return &EmbeddingService{
		baseUrl: cfg.BaseUrl,
		model:   cfg.Model,
		httpClient: &http.Client{
			Timeout: time.Duration(cfg.Timeout) * time.Second,
		},
	}
}

// embedRequest Ollama embed API 请求体
type embedRequest struct {
	Model string   `json:"model"`
	Input []string `json:"input"`
}

// embedResponse Ollama embed API 响应体
type embedResponse struct {
	Model      string      `json:"model"`
	Embeddings [][]float32 `json:"embeddings"`
}

// Embed 将单条文本转换为向量
func (s *EmbeddingService) Embed(text string) ([]float32, error) {
	results, err := s.EmbedBatch([]string{text})
	if err != nil {
		return nil, err
	}
	if len(results) == 0 {
		return nil, fmt.Errorf("Embedding 返回空结果")
	}
	return results[0], nil
}

// EmbedBatch 批量将文本转换为向量
func (s *EmbeddingService) EmbedBatch(texts []string) ([][]float32, error) {
	// 构建请求体
	reqBody := embedRequest{
		Model: s.model,
		Input: texts,
	}

	jsonData, err := json.Marshal(reqBody)
	if err != nil {
		return nil, fmt.Errorf("序列化请求失败: %w", err)
	}

	// 发送 HTTP POST 请求到 Ollama
	url := s.baseUrl + "/api/embed"
	req, err := http.NewRequest("POST", url, bytes.NewReader(jsonData))
	if err != nil {
		return nil, fmt.Errorf("创建请求失败: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := s.httpClient.Do(req)
	if err != nil {
		return nil, fmt.Errorf("Embedding 请求失败: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("Embedding 请求失败 (状态码=%d): %s", resp.StatusCode, string(body))
	}

	// 解析响应
	var embedResp embedResponse
	if err := json.NewDecoder(resp.Body).Decode(&embedResp); err != nil {
		return nil, fmt.Errorf("解析 Embedding 响应失败: %w", err)
	}

	log.Step(fmt.Sprintf("向量化完成 (维度=%d, 数量=%d)", len(embedResp.Embeddings[0]), len(embedResp.Embeddings)))

	return embedResp.Embeddings, nil
}
