// Package reranker — 此文件实现空操作重排序器（NoOp Reranker）。
// 这是空对象模式（Null Object Pattern）的应用：
// 不需要重排序时使用 NoOpReranker，避免上层代码写 nil 判断。
package reranker

import "github.com/deeprag/engine/pkg/store"

// NoOpReranker 空实现，直接返回原始候选列表。
// 用于不需要重排序的场景或作为默认实现。
type NoOpReranker struct{}

// NewNoOpReranker 创建空操作重排序器。
func NewNoOpReranker() *NoOpReranker {
	return &NoOpReranker{}
}

// Rerank 实现 Reranker 接口，直接返回候选列表（截取 topK）。
func (n *NoOpReranker) Rerank(query string, candidates []*store.SearchResult, topK int) ([]*store.SearchResult, error) {
	if topK >= len(candidates) {
		return candidates, nil
	}
	return candidates[:topK], nil
}
