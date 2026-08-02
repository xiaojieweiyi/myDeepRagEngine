// Package generator — 此文件实现简单回答生成器。
// SimpleGenerator 将检索到的文档片段作为上下文，与用户查询一起组装成 Prompt，
// 通过 OpenAI 兼容接口调用 LLM 生成最终回答。
package generator

import (
	"context"
	"fmt"

	"github.com/sashabaranov/go-openai"

	"github.com/deeprag/engine/pkg/config"
	"github.com/deeprag/engine/pkg/log"
	"github.com/deeprag/engine/pkg/retriever"
)

// SimpleGenerator 基于大语言模型的简单回答生成器
// 使用 OpenAI 兼容接口调用 LLM，将检索到的上下文与用户查询组装成 Prompt，生成最终回答
type SimpleGenerator struct {
	client *openai.Client
	model  string
}

// NewSimpleGenerator 创建简单生成器。
// 使用 OpenAI 兼容接口（BaseUrl 可指向 Ollama/vLLM 等本地推理服务）。
func NewSimpleGenerator(cfg config.LlmConfig) *SimpleGenerator {
	// 配置 OpenAI 客户端，支持自定义 BaseURL 以对接本地模型服务
	ocfg := openai.DefaultConfig(cfg.ApiKey)
	ocfg.BaseURL = cfg.BaseUrl

	client := openai.NewClientWithConfig(ocfg)

	log.Info(fmt.Sprintf("LLM 生成器初始化完成 (模型=%s)", cfg.Model))

	return &SimpleGenerator{
		client: client,
		model:  cfg.Model,
	}
}

// systemPrompt 系统提示词
const systemPrompt = `你是一个专业的知识库问答助手。请根据提供的检索上下文来回答用户的问题。
要求：
1. 仅基于给定的上下文内容回答，不要编造信息
2. 如果上下文中没有相关信息，请明确告知用户
3. 回答要简洁准确，条理清晰
4. 适当引用上下文中的关键信息`

// Generate 根据查询和检索结果生成回答
func (g *SimpleGenerator) Generate(query string, retrievalResult *retriever.RetrievalResult) (*GenerationResult, error) {
	log.Step("开始生成回答...")

	// 组装上下文文本
	var contextStr string
	if len(retrievalResult.Results) > 0 {
		contextStr = "【检索上下文】\n"
		for i, chunk := range retrievalResult.Results {
			contextStr += fmt.Sprintf("[%d] %s\n\n", i+1, chunk.Content)
		}
	} else {
		contextStr = "【未检索到相关上下文】\n"
	}

	// 构建完整 Prompt
	userPrompt := contextStr + "\n【用户问题】\n" + query

	// 调用 LLM 生成回答
	answer, err := g.callLLM(userPrompt)
	if err != nil {
		log.Error(fmt.Sprintf("LLM 调用失败: %v", err))
		answer = fmt.Sprintf("抱歉，生成回答时出现错误: %v", err)
	}

	log.Step(fmt.Sprintf("回答生成完成 (长度=%d)", len(answer)))

	// Stage 1 不使用引用和幻觉检测：citedChunks 为空，hallucinationScore 为 -1
	return &GenerationResult{
		Answer:             answer,
		CitedChunks:        []string{},
		HallucinationScore: -1,
		RetrievedChunks:    retrievalResult.Results,
	}, nil
}

// callLLM 调用 OpenAI 兼容 API 生成回答
func (g *SimpleGenerator) callLLM(userPrompt string) (string, error) {
	resp, err := g.client.CreateChatCompletion(
		context.Background(),
		openai.ChatCompletionRequest{
			Model: g.model,
			Messages: []openai.ChatCompletionMessage{
				{
					Role:    openai.ChatMessageRoleSystem,
					Content: systemPrompt,
				},
				{
					Role:    openai.ChatMessageRoleUser,
					Content: userPrompt,
				},
			},
		},
	)
	if err != nil {
		return "", err
	}

	if len(resp.Choices) == 0 {
		return "", fmt.Errorf("LLM 返回空结果")
	}

	return resp.Choices[0].Message.Content, nil
}
