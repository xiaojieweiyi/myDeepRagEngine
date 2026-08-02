// Package generator — 此文件实现幻觉检测器。
// 幻觉（Hallucination）是指 LLM 生成了检索上下文中不存在的信息。
// 检测流程：将回答拆分为独立声明 → 逐个验证是否与参考上下文一致 → 计算幻觉率。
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

// HallucinationDetector 幻觉检测器。
// 将回答拆分为独立的声明，逐个验证是否与参考上下文一致。
type HallucinationDetector struct {
	client *openai.Client
	model  string
}

// NewHallucinationDetector 创建幻觉检测器。
func NewHallucinationDetector(client *openai.Client, model string) *HallucinationDetector {
	if model == "" {
		model = "qwen2.5"
	}
	return &HallucinationDetector{client: client, model: model}
}

// HallucinationResult 幻觉检测结果。
type HallucinationResult struct {
	TotalClaims       int
	VerifiedClaims    int
	UnverifiedClaims  int
	HallucinationRate float64
	Claims            []ClaimResult
}

// ClaimResult 单个声明的验证结果。
type ClaimResult struct {
	Claim     string
	Verified  bool
	Reason    string
}

// Detect 检测回答中的幻觉内容。
func (hd *HallucinationDetector) Detect(answer string, documents []*store.SearchResult) (*HallucinationResult, error) {
	if len(documents) == 0 {
		return &HallucinationResult{
			TotalClaims:       0,
			HallucinationRate: 1.0, // 无参考文档，视为全部可疑
		}, nil
	}

	log.Step("检测幻觉中...")

	// Step 1: 拆分回答为独立声明
	claims, err := hd.splitIntoClaims(answer)
	if err != nil {
		return nil, fmt.Errorf("拆分声明失败: %w", err)
	}

	if len(claims) == 0 {
		return &HallucinationResult{
			TotalClaims:       0,
			HallucinationRate: 0,
		}, nil
	}

	log.Info(fmt.Sprintf("拆分为 %d 个独立声明", len(claims)))

	// Step 2: 构建上下文
	var contextBuilder strings.Builder
	for _, doc := range documents {
		contextBuilder.WriteString(doc.Content)
		contextBuilder.WriteString("\n\n")
	}
	context := contextBuilder.String()

	// Step 3: 逐个验证声明
	var claimResults []ClaimResult
	verifiedCount := 0

	for _, claim := range claims {
		verified, reason, err := hd.verifyClaim(claim, context)
		if err != nil {
			log.Warn(fmt.Sprintf("验证声明失败: %v", err))
			claimResults = append(claimResults, ClaimResult{
				Claim:    claim,
				Verified: false,
				Reason:   fmt.Sprintf("验证失败: %v", err),
			})
			continue
		}
		claimResults = append(claimResults, ClaimResult{
			Claim:    claim,
			Verified: verified,
			Reason:   reason,
		})
		if verified {
			verifiedCount++
		}
	}

	// Step 4: 计算幻觉率 = 未验证的声明数 / 总声明数
	hallucinationRate := float64(0)
	if len(claims) > 0 {
		hallucinationRate = float64(len(claims)-verifiedCount) / float64(len(claims))
	}

	log.Info(fmt.Sprintf("幻觉检测完成: %d/%d 声明已验证，幻觉率 %.1f%%",
		verifiedCount, len(claims), hallucinationRate*100))

	return &HallucinationResult{
		TotalClaims:       len(claims),
		VerifiedClaims:    verifiedCount,
		UnverifiedClaims:  len(claims) - verifiedCount,
		HallucinationRate: hallucinationRate,
		Claims:            claimResults,
	}, nil
}

// splitIntoClaims 使用 LLM 将回答拆分为独立声明。
func (hd *HallucinationDetector) splitIntoClaims(answer string) ([]string, error) {
	prompt := fmt.Sprintf(`请将以下回答拆分为独立的、可验证的事实声明。

要求：
1. 每行一个声明
2. 声明应该是简单的事实陈述，不包含推理或推测
3. 去掉引用标记（如 [1], [2] 等）
4. 只返回声明列表，不要编号或解释

回答：
%s`, answer)

	resp, err := hd.client.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{
		Model: hd.model,
		Messages: []openai.ChatCompletionMessage{
			{
				Role:    openai.ChatMessageRoleSystem,
				Content: "你是一个事实分析专家，擅长将复杂文本拆解为独立的可验证声明。",
			},
			{
				Role:    openai.ChatMessageRoleUser,
				Content: prompt,
			},
		},
		Temperature: 0,
		MaxTokens:   1000,
	})
	if err != nil {
		return nil, err
	}

	if len(resp.Choices) == 0 {
		return nil, fmt.Errorf("拆分声明返回空结果")
	}

	content := strings.TrimSpace(resp.Choices[0].Message.Content)
	if content == "" {
		return nil, nil
	}

	// 清理并分割
	re := regexp.MustCompile(`\[\d+\]`)
	content = re.ReplaceAllString(content, "")

	var claims []string
	for _, line := range strings.Split(content, "\n") {
		line = strings.TrimSpace(line)
		// 去掉编号前缀
		line = regexp.MustCompile(`^\d+[\.\)、]\s*`).ReplaceAllString(line, "")
		line = strings.TrimPrefix(line, "- ")
		line = strings.TrimPrefix(line, "* ")
		line = strings.TrimSpace(line)
		if line != "" && len([]rune(line)) > 3 { // 忽略过短的声明（<4字符，通常是噪声）
			claims = append(claims, line)
		}
	}

	return claims, nil
}

// verifyClaim 使用 LLM 验证单个声明是否与上下文一致。
func (hd *HallucinationDetector) verifyClaim(claim, refContext string) (bool, string, error) {
	prompt := fmt.Sprintf(`请验证以下声明是否与给定的参考资料一致。

声明：%s

参考资料：
%s

请按以下格式回答：
判断：一致/不一致
原因：简要说明原因`, claim, refContext)

	resp, err := hd.client.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{
		Model: hd.model,
		Messages: []openai.ChatCompletionMessage{
			{
				Role:    openai.ChatMessageRoleSystem,
				Content: "你是一个严格的事实核查员。根据参考资料判断声明是否一致。",
			},
			{
				Role:    openai.ChatMessageRoleUser,
				Content: prompt,
			},
		},
		Temperature: 0,
		MaxTokens:   200,
	})
	if err != nil {
		return false, "", err
	}

	if len(resp.Choices) == 0 {
		return false, "无响应", nil
	}

	content := resp.Choices[0].Message.Content
	verified := strings.Contains(content, "一致") && !strings.Contains(content, "不一致")

	// 提取原因
	reason := "未知"
	if parts := strings.SplitN(content, "原因：", 2); len(parts) == 2 {
		reason = strings.TrimSpace(parts[1])
	}

	return verified, reason, nil
}
