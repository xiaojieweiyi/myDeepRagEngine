// Package query — 此文件实现查询分解器。
// 将复杂查询（如"比较 A 和 B"）分解为多个独立子查询，
// 每个子查询可以单独检索和回答，最后综合结果。
package query

import (
	"context"
	"fmt"
	"strings"

	openai "github.com/sashabaranov/go-openai"
)

// Decomposer 将复杂查询分解为多个子查询。
type Decomposer struct {
	client *openai.Client
	model  string
}

// NewDecomposer 创建查询分解器。
func NewDecomposer(client *openai.Client, model string) *Decomposer {
	if model == "" {
		model = "qwen2.5"
	}
	return &Decomposer{client: client, model: model}
}

// Decompose 将复杂查询分解为多个简单子查询。
func (d *Decomposer) Decompose(query string) ([]string, error) {
	prompt := fmt.Sprintf(`请将以下复杂查询分解为多个简单的子查询。

要求：
1. 每个子查询应该是独立的、可以单独回答的问题
2. 子查询合在一起应该能覆盖原始查询的所有方面
3. 每行一个子查询，不要编号或其他格式
4. 如果查询已经很简单，就直接返回原始查询

原始查询：%s`, query)

	resp, err := d.client.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{
		Model: d.model,
		Messages: []openai.ChatCompletionMessage{
			{
				Role:    openai.ChatMessageRoleSystem,
				Content: "你是一个查询分解专家，擅长将复杂的信息需求拆解为可独立检索的简单问题。",
			},
			{
				Role:    openai.ChatMessageRoleUser,
				Content: prompt,
			},
		},
		Temperature: 0.3,
		MaxTokens:   300,
	})
	if err != nil {
		return nil, fmt.Errorf("查询分解失败: %w", err)
	}

	if len(resp.Choices) == 0 {
		return []string{query}, nil
	}

	content := strings.TrimSpace(resp.Choices[0].Message.Content)
	if content == "" {
		return []string{query}, nil
	}

	// 按行分割子查询
	lines := strings.Split(content, "\n")
	var subQueries []string
	for _, line := range lines {
		line = strings.TrimSpace(line)
		// 去掉可能的编号前缀
		line = strings.TrimPrefix(line, "1. ")
		line = strings.TrimPrefix(line, "2. ")
		line = strings.TrimPrefix(line, "3. ")
		line = strings.TrimPrefix(line, "4. ")
		line = strings.TrimPrefix(line, "5. ")
		line = strings.TrimPrefix(line, "- ")
		line = strings.TrimPrefix(line, "* ")
		line = strings.TrimSpace(line)
		if line != "" {
			subQueries = append(subQueries, line)
		}
	}

	if len(subQueries) == 0 {
		return []string{query}, nil
	}
	return subQueries, nil
}
