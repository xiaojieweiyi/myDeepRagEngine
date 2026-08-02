// Package query — 此文件实现 HyDE（Hypothetical Document Embedding）查询生成器。
// HyDE 的核心思想：让 LLM 生成一个假设性答案，用其 embedding 代替原始查询进行检索。
// 因为答案的语义空间比查询更接近真实文档，所以能提升检索的召回率。
package query

import (
	"context"
	"fmt"
	"strings"

	openai "github.com/sashabaranov/go-openai"
)

// HyDEGenerator 生成假设性答案（Hypothetical Document Embedding）。
// 通过 LLM 生成一个假设性答案，用其 embedding 代替原始查询进行检索，
// 从而缩小查询与文档之间的语义鸿沟。
type HyDEGenerator struct {
	client *openai.Client
	model  string
}

// NewHyDEGenerator 创建 HyDE 生成器。
func NewHyDEGenerator(client *openai.Client, model string) *HyDEGenerator {
	if model == "" {
		model = "qwen2.5"
	}
	return &HyDEGenerator{client: client, model: model}
}

// Generate 为查询生成假设性答案。
func (h *HyDEGenerator) Generate(query string) (string, error) {
	prompt := fmt.Sprintf(`请针对以下问题，写一段详细的回答。即使你不确定答案，也请根据你的知识给出一个合理的回答。

问题：%s

请直接给出回答，不需要说明这是假设性的。`, query)

	resp, err := h.client.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{
		Model: h.model,
		Messages: []openai.ChatCompletionMessage{
			{
				Role:    openai.ChatMessageRoleSystem,
				Content: "你是一个知识渊博的助手。请对用户的问题给出详细、准确的回答。",
			},
			{
				Role:    openai.ChatMessageRoleUser,
				Content: prompt,
			},
		},
		Temperature: 0.7,
		MaxTokens:   500,
	})
	if err != nil {
		return "", fmt.Errorf("HyDE 生成失败: %w", err)
	}

	if len(resp.Choices) == 0 {
		return "", fmt.Errorf("HyDE 生成返回空结果")
	}

	answer := strings.TrimSpace(resp.Choices[0].Message.Content)
	return answer, nil
}
