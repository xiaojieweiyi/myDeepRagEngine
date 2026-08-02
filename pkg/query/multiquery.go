// Package query — 此文件实现多查询生成器。
// 从不同角度生成多个查询变体，扩大检索覆盖面。
// 适用于用户查询措辞与文档措辞不一致的场景。
package query

import (
	"context"
	"fmt"
	"strings"

	openai "github.com/sashabaranov/go-openai"
)

// MultiQueryGenerator 生成查询的多个变体，用于扩大检索覆盖面。
type MultiQueryGenerator struct {
	client *openai.Client
	model  string
}

// NewMultiQueryGenerator 创建多查询生成器。
func NewMultiQueryGenerator(client *openai.Client, model string) *MultiQueryGenerator {
	if model == "" {
		model = "qwen2.5"
	}
	return &MultiQueryGenerator{client: client, model: model}
}

// Generate 生成查询的多个变体（通常 3 个）。
func (m *MultiQueryGenerator) Generate(query string) ([]string, error) {
	prompt := fmt.Sprintf(`你是 AI 助手。请为以下查询生成 3 个不同表述的变体查询。

这些变体将用于信息检索，以获得更全面的结果。

要求：
1. 每个变体保持原始查询的核心含义
2. 使用不同的措辞和关键词
3. 从不同角度表达相同的信息需求
4. 每行一个变体，不要编号或其他格式

原始查询：%s`, query)

	resp, err := m.client.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{
		Model: m.model,
		Messages: []openai.ChatCompletionMessage{
			{
				Role:    openai.ChatMessageRoleSystem,
				Content: "你是一个查询扩展专家，擅长从不同角度重新表达信息需求。",
			},
			{
				Role:    openai.ChatMessageRoleUser,
				Content: prompt,
			},
		},
		Temperature: 0.7,
		MaxTokens:   300,
	})
	if err != nil {
		return nil, fmt.Errorf("多查询生成失败: %w", err)
	}

	if len(resp.Choices) == 0 {
		return nil, fmt.Errorf("多查询生成返回空结果")
	}

	content := strings.TrimSpace(resp.Choices[0].Message.Content)
	if content == "" {
		return []string{query}, nil
	}

	// 按行分割变体
	lines := strings.Split(content, "\n")
	var variants []string
	for _, line := range lines {
		line = strings.TrimSpace(line)
		// 去掉可能的编号前缀（LLM 可能自动编号，需要清理）
		line = strings.TrimPrefix(line, "1. ")
		line = strings.TrimPrefix(line, "2. ")
		line = strings.TrimPrefix(line, "3. ")
		line = strings.TrimPrefix(line, "- ")
		line = strings.TrimPrefix(line, "* ")
		line = strings.TrimSpace(line)
		if line != "" {
			variants = append(variants, line)
		}
	}

	if len(variants) == 0 {
		return []string{query}, nil
	}
	return variants, nil
}
