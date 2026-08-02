// Package strategy — 此文件实现 Naive RAG 策略（Stage 1 基准方案）。
// Naive 策略是最简单的 RAG 流程：稠密检索 → 直接生成，作为后续高级策略的对比基准。
package strategy

import (
	"fmt"

	"github.com/deeprag/engine/pkg/generator"
	"github.com/deeprag/engine/pkg/log"
	"github.com/deeprag/engine/pkg/retriever"
)

// NaiveStrategy 简单策略：稠密检索 → 生成回答。
// 这是 Stage 1 的基本 RAG 流程，作为对比基准。
type NaiveStrategy struct {
	retriever retriever.Retriever
	generator *generator.SimpleGenerator
}

// NewNaiveStrategy 创建简单策略。
func NewNaiveStrategy(
	ret retriever.Retriever,
	gen *generator.SimpleGenerator,
) *NaiveStrategy {
	return &NaiveStrategy{
		retriever: ret,
		generator: gen,
	}
}

// GetName 返回策略名称。
func (s *NaiveStrategy) GetName() string {
	return "Naive RAG"
}

// Execute 执行简单 RAG 策略。
func (s *NaiveStrategy) Execute(query, collection string) (*generator.GenerationResult, error) {
	log.Header("Naive RAG")
	log.Info(fmt.Sprintf("查询: %s", query))

	// Step 1: 检索
	log.Step("执行稠密检索...")
	retrievalResult, err := s.retriever.Retrieve(query, collection)
	if err != nil {
		return nil, fmt.Errorf("检索失败: %w", err)
	}
	log.Info(fmt.Sprintf("检索到 %d 条结果", retrievalResult.TotalRetrieved))

	// Step 2: 生成回答
	log.Step("生成回答...")
	result, err := s.generator.Generate(query, retrievalResult)
	if err != nil {
		return nil, fmt.Errorf("生成失败: %w", err)
	}

	return result, nil
}
