package strategy

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/deeprag/engine/pkg/generator"
	"github.com/deeprag/engine/pkg/log"
	"github.com/deeprag/engine/pkg/query"
	"github.com/deeprag/engine/pkg/retriever"
	"github.com/deeprag/engine/pkg/store"
	"github.com/sashabaranov/go-openai"
)

// agentAction Agent 可执行的动作类型。
type agentAction string

const (
	actionGenerate          agentAction = "GENERATE"
	actionRetrieve          agentAction = "RETRIEVE"
	actionRewriteAndRetrieve agentAction = "REWRITE_AND_RETRIEVE"
)

// agentDecision Agent 每轮的决策结果。
type agentDecision struct {
	Action   agentAction `json:"action"`
	NewQuery string      `json:"new_query,omitempty"`
}

// AgenticRAGStrategy Agentic RAG 策略（Stage 4）
// 将 RAG 嵌入 Agent 循环，LLM 自主决定每一步的动作：
// - 是否需要再检索一次？用什么关键词？
// - 当前信息是否足够回答？
// - 信息够了就生成最终答案
type AgenticRAGStrategy struct {
	client        *openai.Client
	model         string
	retriever     *retriever.HybridRetriever
	gen           *generator.SimpleGenerator
	queryEngine   *query.QueryEngine
	vectorStore   store.VectorStore
	collectionPrefix string
	collection    string
	maxIterations int
}

// NewAgenticRAGStrategy 创建 Agentic RAG 策略实例。
func NewAgenticRAGStrategy(
	client *openai.Client,
	model string,
	ret *retriever.HybridRetriever,
	gen *generator.SimpleGenerator,
	qe *query.QueryEngine,
	vs store.VectorStore,
	collectionPrefix string,
	collection string,
	maxIterations int,
) *AgenticRAGStrategy {
	if maxIterations <= 0 {
		maxIterations = 5
	}
	return &AgenticRAGStrategy{
		client:          client,
		model:           model,
		retriever:       ret,
		gen:             gen,
		queryEngine:     qe,
		vectorStore:     vs,
		collectionPrefix: collectionPrefix,
		collection:      collection,
		maxIterations:   maxIterations,
	}
}

// GetName 返回策略名称。
func (a *AgenticRAGStrategy) GetName() string {
	return "agentic"
}

// Execute 执行 Agentic RAG 流程：初始检索 → Agent 循环决策 → 生成答案。
func (a *AgenticRAGStrategy) Execute(queryText, collection string) (*generator.GenerationResult, error) {
	if collection == "" {
		collection = a.collection
	}

	log.Header("Agentic RAG 策略执行")
	log.Step(fmt.Sprintf("原始问题: %s", queryText))

	// 累积上下文
	var allChunks []*store.SearchResult
	usedQueries := map[string]bool{strings.ToLower(strings.TrimSpace(queryText)): true}

	// 初始检索：搜索所有集合
	initialChunks, err := a.retrieveAllCollections(queryText)
	if err != nil {
		return nil, fmt.Errorf("初始检索失败: %w", err)
	}
	allChunks = append(allChunks, initialChunks...)
	log.Step(fmt.Sprintf("第 1 轮检索完成，已收集 %d 个文本块", len(allChunks)))

	// Agent 循环
	for i := 1; i <= a.maxIterations; i++ {
		decision, err := a.decide(queryText, allChunks, i)
		if err != nil {
			log.Warn(fmt.Sprintf("[Agentic] 第 %d 轮决策失败: %v，默认生成答案", i, err))
			return a.generateAnswer(queryText, allChunks)
		}

		log.Step(fmt.Sprintf("第 %d 轮 Agent 决策: %s", i, decision.Action))

		switch decision.Action {
		case actionGenerate:
			log.Step("信息充分，生成最终答案")
			return a.generateAnswer(queryText, allChunks)

		case actionRetrieve:
			retrieveQuery := decision.NewQuery
			if retrieveQuery == "" {
				retrieveQuery = a.tryRewrite(queryText)
			}
			if retrieveQuery != "" && !usedQueries[strings.ToLower(strings.TrimSpace(retrieveQuery))] {
				usedQueries[strings.ToLower(strings.TrimSpace(retrieveQuery))] = true
				newChunks, err := a.retrieveAllCollections(retrieveQuery)
				if err != nil {
					log.Warn(fmt.Sprintf("[Agentic] 检索失败: %v", err))
					continue
				}
				allChunks = a.addNewChunks(allChunks, newChunks)
				log.Step(fmt.Sprintf("检索到 %d 个新文本块，累计 %d 个", len(newChunks), len(allChunks)))
			} else {
				log.Dim("query 已使用过或为空，跳过本轮检索")
			}

		case actionRewriteAndRetrieve:
			rewritten := a.tryRewrite(queryText)
			if rewritten != "" && !usedQueries[strings.ToLower(strings.TrimSpace(rewritten))] {
				usedQueries[strings.ToLower(strings.TrimSpace(rewritten))] = true
				newChunks, err := a.retrieveAllCollections(rewritten)
				if err != nil {
					log.Warn(fmt.Sprintf("[Agentic] 改写后检索失败: %v", err))
					continue
				}
				allChunks = a.addNewChunks(allChunks, newChunks)
				log.Step(fmt.Sprintf("改写后检索到 %d 个新文本块", len(newChunks)))
			}
		}
	}

	log.Step(fmt.Sprintf("达到最大迭代次数 (%d)，生成最终答案", a.maxIterations))
	return a.generateAnswer(queryText, allChunks)
}

// decide 让 LLM 判断当前上下文是否足够，以及下一步动作。
func (a *AgenticRAGStrategy) decide(originalQuery string, chunks []*store.SearchResult, iteration int) (*agentDecision, error) {
	var summaries []string
	limit := 10
	if len(chunks) < limit {
		limit = len(chunks)
	}
	for i := 0; i < limit; i++ {
		content := chunks[i].Content
		if len(content) > 200 {
			content = content[:200] + "..."
		}
		summaries = append(summaries, content)
	}
	contextSummary := strings.Join(summaries, "\n---\n")

	prompt := fmt.Sprintf(`你是一个智能检索助手。根据原始问题和当前已收集的信息，决定下一步动作。

原始问题：%s
当前迭代轮次：%d

已收集的信息摘要：
%s

请从以下动作中选择一个：
- GENERATE: 当前信息已经足够回答原始问题
- RETRIEVE: 需要更多检索，请在 new_query 中提供新的检索关键词或问题
- REWRITE_AND_RETRIEVE: 需要改写原始问题后重新检索

请用以下 JSON 格式回复（不要包含其他内容）：
{"action": "GENERATE"} 或
{"action": "RETRIEVE", "new_query": "新的检索问题"}
{"action": "REWRITE_AND_RETRIEVE"}`, originalQuery, iteration, contextSummary)

	resp, err := a.client.CreateChatCompletion(context.Background(),
		openai.ChatCompletionRequest{
			Model:    a.model,
			Messages: []openai.ChatCompletionMessage{{Role: "user", Content: prompt}},
		},
	)
	if err != nil {
		return nil, fmt.Errorf("Agent 决策 LLM 调用失败: %w", err)
	}

	content := strings.TrimSpace(resp.Choices[0].Message.Content)

	// 提取 JSON
	start := strings.Index(content, "{")
	end := strings.LastIndex(content, "}")
	if start < 0 || end <= start {
		return &agentDecision{Action: actionGenerate}, nil
	}

	var decision agentDecision
	if err := json.Unmarshal([]byte(content[start:end+1]), &decision); err != nil {
		return &agentDecision{Action: actionGenerate}, nil
	}

	// 校验 action
	switch strings.ToUpper(string(decision.Action)) {
	case "RETRIEVE":
		decision.Action = actionRetrieve
	case "REWRITE_AND_RETRIEVE":
		decision.Action = actionRewriteAndRetrieve
	default:
		decision.Action = actionGenerate
	}

	return &decision, nil
}

// tryRewrite 尝试通过 QueryEngine 改写 query。
func (a *AgenticRAGStrategy) tryRewrite(queryText string) string {
	if a.queryEngine == nil {
		return ""
	}
	processed, err := a.queryEngine.Process(queryText)
	if err != nil {
		log.Warn(fmt.Sprintf("[Agentic] Query 改写失败: %v", err))
		return ""
	}
	if processed.Rewritten != "" {
		return processed.Rewritten
	}
	if processed.HyDEAnswer != "" {
		return processed.HyDEAnswer
	}
	return ""
}

// addNewChunks 去重添加新文本块。
func (a *AgenticRAGStrategy) addNewChunks(all []*store.SearchResult, new []*store.SearchResult) []*store.SearchResult {
	existing := make(map[string]bool)
	for _, c := range all {
		existing[strings.TrimSpace(c.Content)] = true
	}
	for _, c := range new {
		if !existing[strings.TrimSpace(c.Content)] {
			all = append(all, c)
			existing[strings.TrimSpace(c.Content)] = true
		}
	}
	return all
}

// retrieveAllCollections 搜索所有集合，合并去重结果。
func (a *AgenticRAGStrategy) retrieveAllCollections(queryText string) ([]*store.SearchResult, error) {
	if a.vectorStore == nil {
		// 降级：搜单个集合
		r, err := a.retriever.Retrieve(queryText, a.collection)
		if err != nil {
			return nil, err
		}
		return r.Results, nil
	}

	cols, err := a.vectorStore.ListCollections()
	if err != nil {
		return nil, err
	}

	var allResults []*store.SearchResult
	seen := make(map[string]bool)

	for _, col := range cols {
		shortName := col
		if a.collectionPrefix != "" && strings.HasPrefix(col, a.collectionPrefix) {
			shortName = col[len(a.collectionPrefix):]
		}
		r, err := a.retriever.Retrieve(queryText, shortName)
		if err != nil {
			continue
		}
		for _, s := range r.Results {
			key := strings.TrimSpace(s.Content)
			if !seen[key] {
				seen[key] = true
				allResults = append(allResults, s)
			}
		}
	}

	return allResults, nil
}
// generateAnswer 用累积的上下文生成最终答案。
func (a *AgenticRAGStrategy) generateAnswer(queryText string, allChunks []*store.SearchResult) (*generator.GenerationResult, error) {
	result := &retriever.RetrievalResult{
		Query:          queryText,
		Results:        allChunks,
		TotalRetrieved: len(allChunks),
	}
	return a.gen.Generate(queryText, result)
}
