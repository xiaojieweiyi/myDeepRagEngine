// Package query — 此文件实现查询重写器。
// 将用户的口语化查询重写为更精确、更适合信息检索的形式。
// 例如："怎么用" → "如何使用 X 的 Y 功能"。
package query

import (
	"context"
	"fmt"
	"strings"

	openai "github.com/sashabaranov/go-openai"
)

// Rewriter 使用 LLM 重写查询以提升检索效果。
type Rewriter struct {
	client *openai.Client
	model  string
}

// NewRewriter 创建查询重写器。
func NewRewriter(client *openai.Client, model string) *Rewriter {
	if model == "" {
		model = "qwen2.5"
	}
	return &Rewriter{client: client, model: model}
}

// Rewrite 重写查询，使其更适合检索。
func (r *Rewriter) Rewrite(query string) (string, error) {
	prompt := fmt.Sprintf(`你是一个查询重写专家。请将以下用户查询重写为更适合信息检索的形式。

要求：
1. 补充缺失的上下文信息
2. 消除歧义
3. 保留原始查询的核心含义
4. 使用更精确的关键词
5. 只返回重写后的查询，不要解释

原始查询：%s`, query)

	resp, err := r.client.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{
		Model: r.model,
		Messages: []openai.ChatCompletionMessage{
			{
				Role:    openai.ChatMessageRoleSystem,
				Content: "你是一个查询优化专家，擅长将自然语言查询转化为更适合信息检索的形式。",
			},
			{
				Role:    openai.ChatMessageRoleUser,
				Content: prompt,
			},
		},
		Temperature: 0.3,
		MaxTokens:   200,
	})
	if err != nil {
		return query, fmt.Errorf("查询重写失败: %w", err)
	}

	if len(resp.Choices) == 0 {
		return query, fmt.Errorf("查询重写返回空结果")
	}

	rewritten := strings.TrimSpace(resp.Choices[0].Message.Content)
	if rewritten == "" {
		return query, nil
	}
	return rewritten, nil
}
