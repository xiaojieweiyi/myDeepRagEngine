// Package query — 此文件实现意图分类器。
// 使用 LLM 将用户查询分为四类意图：FACTUAL（事实型）、PROCEDURAL（过程型）、
// COMPARISON（比较型）、CHITCHAT（闲聊）。
// 意图分类决定了后续的查询优化策略（如比较型查询走分解路径）。
package query

import (
	"context"
	"fmt"
	"strings"

	openai "github.com/sashabaranov/go-openai"
)

// IntentClassifier 使用 LLM 分类查询意图。
type IntentClassifier struct {
	client *openai.Client
}

// NewIntentClassifier 创建意图分类器。
func NewIntentClassifier(client *openai.Client) *IntentClassifier {
	return &IntentClassifier{client: client}
}

// Classify 对查询进行意图分类。
func (ic *IntentClassifier) Classify(query string) (Intent, error) {
	prompt := fmt.Sprintf(`你是一个查询意图分类器。请分析以下用户查询，判断其意图类型。

用户查询：%s

意图类型说明：
- FACTUAL：事实型查询，询问某个事实、定义或概念
- PROCEDURAL：过程型查询，询问如何做某事、步骤或流程
- COMPARISON：比较型查询，对比两个或多个事物的异同
- CHITCHAT：闲聊或无关查询，不需要检索知识库

请只返回意图类型的英文名称（FACTUAL/PROCEDURAL/COMPARISON/CHITCHAT），不要返回其他内容。`, query)

	resp, err := ic.client.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{
		Model: "qwen2.5",
		Messages: []openai.ChatCompletionMessage{
			{
				Role:    openai.ChatMessageRoleSystem,
				Content: "你是一个精确的查询意图分类器。只返回意图类型名称，不要解释。",
			},
			{
				Role:    openai.ChatMessageRoleUser,
				Content: prompt,
			},
		},
		Temperature: 0,
		MaxTokens:   20,
	})
	if err != nil {
		return IntentFactual, fmt.Errorf("意图分类失败: %w", err)
	}

	if len(resp.Choices) == 0 {
		return IntentFactual, fmt.Errorf("意图分类返回空结果")
	}

	intentStr := strings.TrimSpace(resp.Choices[0].Message.Content)
	intentStr = strings.ToUpper(intentStr)

	switch intentStr {
	case "FACTUAL":
		return IntentFactual, nil
	case "PROCEDURAL":
		return IntentProcedural, nil
	case "COMPARISON":
		return IntentComparison, nil
	case "CHITCHAT":
		return IntentChitchat, nil
	default:
		// 无法识别时默认为 FACTUAL
		return IntentFactual, nil
	}
}
