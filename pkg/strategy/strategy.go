// Package strategy 实现策略模式（Strategy Pattern），为不同 RAG 架构提供统一接口。
// 每种策略封装了不同的检索-生成流程：Naive、Advanced、Self-RAG、CRAG、Adaptive。
// 通过 RAGStrategy 接口，上层代码无需关心具体策略实现，可灵活切换。
package strategy

import "github.com/deeprag/engine/pkg/generator"

// RAGStrategy RAG 检索增强生成策略接口。
type RAGStrategy interface {
	// GetName 返回策略名称
	GetName() string
	// Execute 执行策略，返回生成结果
	Execute(query, collection string) (*generator.GenerationResult, error)
}
