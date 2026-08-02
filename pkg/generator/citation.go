// Package generator — 此文件实现带引用标记的生成器。
// 在生成的回答中插入 [1], [2] 等引用标记，指向来源文档片段，
// 让用户能够追溯信息的来源，增强回答的可信度。
package generator

import (
	"context"
	"fmt"
	"regexp"
	"strings"

	openai "github.com/sashabaranov/go-openai"

	"github.com/deeprag/engine/pkg/log"
	"github.com/deeprag/engine/pkg/store"
)

// CitationGenerator 带引用标记的生成器。
// 在生成的回答中插入 [1], [2] 等引用标记，指向来源文档。
type CitationGenerator struct {
	client *openai.Client
	model  string
}

// NewCitationGenerator 创建引用生成器。
func NewCitationGenerator(client *openai.Client, model string) *CitationGenerator {
	if model == "" {
		model = "qwen2.5"
	}
	return &CitationGenerator{client: client, model: model}
}

// CitationResult 带引用的生成结果。
type CitationResult struct {
	Answer         string
	Citations      []Citation
	SourceCount    int
	ConfidenceScore float32
}

// Citation 单个引用信息。
type Citation struct {
	Index   int
	Content string
	ID      string
}

// GenerateWithCitations 生成带引用标记的回答。
func (cg *CitationGenerator) GenerateWithCitations(query string, documents []*store.SearchResult) (*CitationResult, error) {
	if len(documents) == 0 {
		return &CitationResult{
			Answer:      "抱歉，没有找到相关的参考资料来回答您的问题。",
			Citations:   nil,
			SourceCount: 0,
		}, nil
	}

	log.Step("生成带引用的回答...")

	// 构建带编号的上下文
	var contextBuilder strings.Builder
	contextBuilder.WriteString("参考资料：\n\n")
	for i, doc := range documents {
		contextBuilder.WriteString(fmt.Sprintf("[%d] %s\n\n", i+1, doc.Content))
	}

	prompt := fmt.Sprintf(`基于以下参考资料回答用户的问题。

要求：
1. 在回答中使用 [1], [2] 等标记引用对应的参考资料
2. 引用标记应紧跟在被引用的信息之后
3. 如果参考资料不足以完整回答问题，请说明
4. 不要编造参考资料中没有的信息

%s

用户问题：%s`, contextBuilder.String(), query)

	resp, err := cg.client.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{
		Model: cg.model,
		Messages: []openai.ChatCompletionMessage{
			{
				Role:    openai.ChatMessageRoleSystem,
				Content: "你是一个严谨的知识助手。回答问题时必须标注信息来源，使用 [数字] 格式的引用标记。",
			},
			{
				Role:    openai.ChatMessageRoleUser,
				Content: prompt,
			},
		},
		Temperature: 0.3,
		MaxTokens:   1500,
	})
	if err != nil {
		return nil, fmt.Errorf("引用生成失败: %w", err)
	}

	if len(resp.Choices) == 0 {
		return nil, fmt.Errorf("引用生成返回空结果")
	}

	answer := resp.Choices[0].Message.Content

	// 提取引用标记
	citations := cg.extractCitations(answer, documents)

	log.Info(fmt.Sprintf("生成回答（%d 字符，%d 个引用）", len(answer), len(citations)))

	return &CitationResult{
		Answer:      answer,
		Citations:   citations,
		SourceCount: len(documents),
	}, nil
}

// extractCitations 从回答中提取引用标记。
func (cg *CitationGenerator) extractCitations(answer string, documents []*store.SearchResult) []Citation {
	// 匹配 [1], [2], [1,2] 等引用标记
	re := regexp.MustCompile(`\[(\d+(?:[,\s]+\d+)*)\]`)
	matches := re.FindAllStringSubmatch(answer, -1)

	// 记录已使用的引用编号（去重）
	seen := make(map[int]bool)
	var citations []Citation

	for _, match := range matches {
		// 解析引用编号（可能是 [1,2] 格式）
		nums := regexp.MustCompile(`\d+`).FindAllString(match[1], -1)
		for _, numStr := range nums {
			idx := 0
			fmt.Sscanf(numStr, "%d", &idx)
			if idx >= 1 && idx <= len(documents) && !seen[idx] {
				seen[idx] = true
				doc := documents[idx-1]
				citations = append(citations, Citation{
					Index:   idx,
					Content: doc.Content,
					ID:      doc.ChunkID,
				})
			}
		}
	}

	return citations
}
