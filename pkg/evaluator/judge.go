// Package evaluator — 此文件实现 RAG 系统评测器。
// 评测流程：加载评估数据集 → 逐条调用 RAG 管线 → 程序化计算 HitRate/MRR →
// LLM-as-Judge 评估 Faithfulness/Relevancy → 汇总生成评测报告。
package evaluator

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"regexp"
	"strings"

	"github.com/sashabaranov/go-openai"

	"github.com/deeprag/engine/pkg/config"
	"github.com/deeprag/engine/pkg/generator"
	"github.com/deeprag/engine/pkg/log"
)

// Evaluator RAG 系统评测器
//
// 加载评估数据集，逐条调用 RAG 管线进行评测：
// 1. 通过管线函数获取生成结果
// 2. 程序化计算命中率 (HitRate) 和 MRR
// 3. 使用 LLM-as-Judge 评估忠实度和相关性
// 4. 汇总生成评测报告
type Evaluator struct {
	judgeClient *openai.Client
	judgeModel  string
	datasetPath string
}

// NewEvaluator 创建评测器
func NewEvaluator(llmConfig config.LlmConfig, datasetPath string) *Evaluator {
	ocfg := openai.DefaultConfig(llmConfig.ApiKey)
	ocfg.BaseURL = llmConfig.BaseUrl

	log.Info(fmt.Sprintf("评测器初始化完成 (数据集=%s)", datasetPath))

	return &Evaluator{
		judgeClient: openai.NewClientWithConfig(ocfg),
		judgeModel:  llmConfig.Model,
		datasetPath: datasetPath,
	}
}

// judgePromptTemplate LLM-as-Judge 评估提示词模板
const judgePromptTemplate = `请评估以下RAG系统的回答质量。

问题：%s
参考答案：%s
检索上下文：%s
系统回答：%s

请分别评分(1-5分)：
1. 忠实度(Faithfulness)：回答是否忠实于检索上下文，未编造信息
2. 相关性(AnswerRelevancy)：回答是否准确回应了问题

只输出JSON：{"faithfulness":分数,"relevancy":分数}`

// jsonScorePattern 用于从 Judge 回答中提取 JSON 评分
var jsonScorePattern = regexp.MustCompile(
	`\{\s*"faithfulness"\s*:\s*(\d+(?:\.\d+)?)\s*,\s*"relevancy"\s*:\s*(\d+(?:\.\d+)?)\s*\}`,
)

// PipelineFunc 管线函数类型：接受 (collection, query)，返回 GenerationResult。
// 通过函数注入而非直接依赖 RAGPipeline，实现了解耦——评测器不关心具体实现。
type PipelineFunc func(collection, query string) (*generator.GenerationResult, error)

// Evaluate 执行评测
func (e *Evaluator) Evaluate(strategyName string, pipelineFn PipelineFunc) (*EvaluationReport, error) {
	log.Header("开始评测")

	// 加载评估数据集
	evalItems, err := e.LoadDataset()
	if err != nil {
		return nil, fmt.Errorf("加载评测数据集失败: %w", err)
	}
	log.Step(fmt.Sprintf("加载评估数据集: %d 条", len(evalItems)))

	var details []*EvalDetail
	hitCount := 0
	mrrSum := 0.0
	faithfulnessSum := 0.0
	relevancySum := 0.0

	for i, item := range evalItems {
		log.Step(fmt.Sprintf("评测进度: %d/%d [ID=%s]", i+1, len(evalItems), item.ID))

		// 调用管线获取生成结果
		result, err := pipelineFn(item.CollectionName, item.Question)
		if err != nil {
			log.Error(fmt.Sprintf("评测失败 [ID=%s]: %v", item.ID, err))
			details = append(details, &EvalDetail{
				ID:   item.ID,
				Hit:  false,
				Rank: -1,
			})
			continue
		}

		// 程序化检测命中率和排名
		hit := false
		rank := -1

		if result.RetrievedChunks != nil {
			for j, sr := range result.RetrievedChunks {
						// 检查来源文档是否匹配（Metadata["source"] 包含评测数据的 SourceDoc）
				if sr.Metadata != nil {
					if source, ok := sr.Metadata["source"]; ok {
						sourceStr := fmt.Sprintf("%v", source)
						if strings.Contains(sourceStr, item.SourceDoc) {
							hit = true
							rank = j + 1
							break
						}
					}
				}
			}
		}

		if hit {
			hitCount++
			mrrSum += 1.0 / float64(rank)
		}

		// LLM-as-Judge 评估忠实度和相关性
		faithfulness, relevancy := e.judgeAnswer(item, result)
		faithfulnessSum += float64(faithfulness)
		relevancySum += float64(relevancy)

		details = append(details, &EvalDetail{
			ID:           item.ID,
			Hit:          hit,
			Rank:         rank,
			Faithfulness: faithfulness,
			Relevancy:    relevancy,
		})
	}

	// 汇总指标：计算各项指标的平均值
	total := len(evalItems)
	metrics := map[string]float64{
		"faithfulness":    faithfulnessSum / float64(total),
		"answerRelevancy": relevancySum / float64(total),
		"hitRate":         float64(hitCount) / float64(total),
		"mrr":             mrrSum / float64(total),
	}

	report := &EvaluationReport{
		StrategyName:   strategyName,
		TotalQuestions: total,
		Metrics:        metrics,
		Details:        details,
	}

	report.PrintReport()
	return report, nil
}

// judgeAnswer 使用 LLM-as-Judge 评估单条回答质量。
// 原理：让 LLM 根据参考答案和检索上下文对回答打分（1-5 分），再归一化到 0-1。
// 返回 (faithfulness, relevancy)，范围 0.0-1.0。
func (e *Evaluator) judgeAnswer(item *EvalItem, result *generator.GenerationResult) (float32, float32) {
	// 组装检索上下文
	var refContext string
	if len(result.RetrievedChunks) > 0 {
		var sb strings.Builder
		for _, chunk := range result.RetrievedChunks {
			sb.WriteString(chunk.Content)
			sb.WriteString("\n")
		}
		refContext = strings.TrimSpace(sb.String())
	} else {
		refContext = "（无检索结果）"
	}

	prompt := fmt.Sprintf(judgePromptTemplate,
		item.Question,
		item.GroundTruth,
		refContext,
		result.Answer,
	)

	// 调用 Judge 模型
	resp, err := e.judgeClient.CreateChatCompletion(
		context.Background(),
		openai.ChatCompletionRequest{
			Model: e.judgeModel,
			Messages: []openai.ChatCompletionMessage{
				{
					Role:    openai.ChatMessageRoleUser,
					Content: prompt,
				},
			},
		},
	)
	if err != nil {
		log.Error(fmt.Sprintf("Judge 评估异常: %v", err))
		return 0.0, 0.0
	}

	if len(resp.Choices) == 0 {
		log.Warn("Judge 返回空结果")
		return 0.0, 0.0
	}

	judgeResponse := resp.Choices[0].Message.Content

	// 解析 JSON 格式的评分
	matches := jsonScorePattern.FindStringSubmatch(judgeResponse)
	if len(matches) >= 3 {
		var faithfulness, relevancy float64
		fmt.Sscanf(matches[1], "%f", &faithfulness)
		fmt.Sscanf(matches[2], "%f", &relevancy)
		// 归一化到 0-1（原始分数为 1-5，除以 5 得到 0.2-1.0）
		return float32(faithfulness / 5.0), float32(relevancy / 5.0)
	}

	log.Warn(fmt.Sprintf("无法解析 Judge 评分: %s", judgeResponse))
	return 0.0, 0.0
}

// LoadDataset 加载评估数据集 JSON 文件
func (e *Evaluator) LoadDataset() ([]*EvalItem, error) {
	data, err := os.ReadFile(e.datasetPath)
	if err != nil {
		return nil, fmt.Errorf("读取数据集文件失败: %w", err)
	}

	var items []*EvalItem
	if err := json.Unmarshal(data, &items); err != nil {
		return nil, fmt.Errorf("解析数据集 JSON 失败: %w", err)
	}

	return items, nil
}

// PrintReport 打印格式化的评测报告到控制台
func (r *EvaluationReport) PrintReport() {
	log.Header(fmt.Sprintf("评测报告: %s", r.StrategyName))

	fmt.Printf("  总问题数: %d\n", r.TotalQuestions)
	log.Blank()

	fmt.Println("  ┌──────────────────────────┬──────────┐")
	fmt.Println("  │ 指标                     │ 分数     │")
	fmt.Println("  ├──────────────────────────┼──────────┤")
	fmt.Printf("  │ 忠实度 (Faithfulness)    │ %.4f   │\n", r.Metrics["faithfulness"])
	fmt.Printf("  │ 相关性 (AnswerRelevancy) │ %.4f   │\n", r.Metrics["answerRelevancy"])
	fmt.Printf("  │ 命中率 (HitRate)         │ %.4f   │\n", r.Metrics["hitRate"])
	fmt.Printf("  │ MRR                      │ %.4f   │\n", r.Metrics["mrr"])
	fmt.Println("  └──────────────────────────┴──────────┘")
	log.Blank()

	// 打印逐条详情
	log.Step("逐条评测详情:")
	for _, detail := range r.Details {
		hitMark := "✗"
		if detail.Hit {
			hitMark = "✓"
		}
		hitStr := "否"
		if detail.Hit {
			hitStr = "是"
		}
		fmt.Printf("    [%s] ID=%s  命中=%s  排名=%d  忠实度=%.2f  相关性=%.2f\n",
			hitMark, detail.ID, hitStr, detail.Rank, detail.Faithfulness, detail.Relevancy)
	}
	log.Blank()
}
