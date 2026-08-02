// Package query — 此文件实现查询处理引擎。
// QueryEngine 编排多个查询优化组件（意图分类→重写→HyDE/分解→多查询），
// 是流水线模式（Pipeline Pattern）的典型应用。
package query

import (
	"fmt"

	openai "github.com/sashabaranov/go-openai"

	"github.com/deeprag/engine/pkg/log"
)

// QueryEngine 查询处理引擎，编排意图分类、重写、HyDE、多查询和分解。
type QueryEngine struct {
	classifier *IntentClassifier
	rewriter   *Rewriter
	hyde       *HyDEGenerator
	multi      *MultiQueryGenerator
	decomposer *Decomposer

	enableRewrite      bool
	enableHyDE         bool
	enableMultiQuery   bool
	enableDecomposition bool
}

// QueryEngineConfig 查询引擎配置。
type QueryEngineConfig struct {
	EnableRewrite      bool
	EnableHyDE         bool
	EnableMultiQuery   bool
	EnableDecomposition bool
	Model              string
}

// NewQueryEngine 创建查询引擎。
func NewQueryEngine(client *openai.Client, cfg QueryEngineConfig) *QueryEngine {
	return &QueryEngine{
		classifier:         NewIntentClassifier(client),
		rewriter:           NewRewriter(client, cfg.Model),
		hyde:               NewHyDEGenerator(client, cfg.Model),
		multi:              NewMultiQueryGenerator(client, cfg.Model),
		decomposer:         NewDecomposer(client, cfg.Model),
		enableRewrite:      cfg.EnableRewrite,
		enableHyDE:         cfg.EnableHyDE,
		enableMultiQuery:   cfg.EnableMultiQuery,
		enableDecomposition: cfg.EnableDecomposition,
	}
}

// Process 处理查询：分类 → 重写 → HyDE/分解 → 多查询。
func (qe *QueryEngine) Process(query string) (*ProcessedQuery, error) {
	result := &ProcessedQuery{
		Original: query,
	}

	// Step 1: 意图分类
	log.Step("意图分类中...")
	intent, err := qe.classifier.Classify(query)
	if err != nil {
		log.Warn(fmt.Sprintf("意图分类失败: %v，使用默认 FACTUAL", err))
		intent = IntentFactual
	}
	result.Intent = intent
	log.Info(fmt.Sprintf("意图: %s", intent))

	// 闲聊直接返回
	if intent == IntentChitchat {
		log.Info("闲聊查询，跳过检索处理")
		return result, nil
	}

	// Step 2: 查询重写
	currentQuery := query
	if qe.enableRewrite {
		log.Step("重写查询中...")
		rewritten, err := qe.rewriter.Rewrite(query)
		if err != nil {
			log.Warn(fmt.Sprintf("查询重写失败: %v", err))
		} else {
			result.Rewritten = rewritten
			currentQuery = rewritten
			log.Info(fmt.Sprintf("重写结果: %s", rewritten))
		}
	}

	// Step 3: 根据意图选择 HyDE 或查询分解
	// 比较型查询需要拆分为多个子查询分别检索；其他类型用 HyDE 假设性答案检索
	if intent == IntentComparison && qe.enableDecomposition {
		log.Step("分解复杂查询中...")
		subQueries, err := qe.decomposer.Decompose(currentQuery)
		if err != nil {
			log.Warn(fmt.Sprintf("查询分解失败: %v", err))
		} else {
			result.SubQueries = subQueries
			log.Info(fmt.Sprintf("分解为 %d 个子查询", len(subQueries)))
		}
	} else if qe.enableHyDE {
		log.Step("生成假设性答案(HyDE)中...")
		hydeAnswer, err := qe.hyde.Generate(currentQuery)
		if err != nil {
			log.Warn(fmt.Sprintf("HyDE 生成失败: %v", err))
		} else {
			result.HyDEAnswer = hydeAnswer
			log.Info(fmt.Sprintf("HyDE 答案长度: %d 字符", len(hydeAnswer)))
		}
	}

	// Step 4: 多查询扩展
	if qe.enableMultiQuery {
		log.Step("生成查询变体中...")
		variants, err := qe.multi.Generate(currentQuery)
		if err != nil {
			log.Warn(fmt.Sprintf("多查询生成失败: %v", err))
		} else {
			result.Variants = variants
			log.Info(fmt.Sprintf("生成 %d 个查询变体", len(variants)))
		}
	}

	return result, nil
}
