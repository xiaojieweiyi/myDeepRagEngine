// Package evaluator 定义 RAG 系统评测相关的数据结构。
// 评测维度包括：
// - HitRate：检索是否命中正确来源文档
// - MRR（Mean Reciprocal Rank）：命中文档的排名倒数的均值
// - Faithfulness：回答是否忠实于检索上下文（LLM-as-Judge）
// - AnswerRelevancy：回答是否准确回应了问题（LLM-as-Judge）
package evaluator

// EvalItem 评测数据条目，对应评估集中的单个测试项
type EvalItem struct {
	ID             string `json:"id"`
	Question       string `json:"question"`
	GroundTruth    string `json:"groundTruth"`
	SourceDoc      string `json:"sourceDoc"`
	SourceChunk    string `json:"sourceChunk"`
	Type           string `json:"type"`           // FACTUAL / PROCEDURAL / COMPARISON
	CollectionName string `json:"collectionName"`
}

// EvalDetail 单条评测详情，记录每个测试问题的评测结果
type EvalDetail struct {
	ID           string  // 测试项 ID
	Hit          bool    // 是否命中正确来源
	Rank         int     // 命中排名（未命中时为 -1）
	Faithfulness float32 // 忠实度分数（0-1）
	Relevancy    float32 // 相关性分数（0-1）
}

// EvaluationReport 评测报告
type EvaluationReport struct {
	StrategyName   string             // 策略名称
	TotalQuestions int                // 总问题数
	Metrics        map[string]float64 // 指标汇总：faithfulness, answerRelevancy, hitRate, mrr
	Details        []*EvalDetail      // 详细评测结果
}
