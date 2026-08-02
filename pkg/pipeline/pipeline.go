// Package pipeline 提供 RAG（检索增强生成）的核心管线编排。
// 管线将文档处理和查询回答串联为一条流水线：
// 索引阶段：Parse(解析) → Chunk(分块) → Embed(向量化) → Store(写入 Milvus)
// 查询阶段：Retrieve(检索) → Generate(生成回答)
package pipeline

import (
	"fmt"
	"path/filepath"
	"strings"
	"unicode"

	"github.com/deeprag/engine/pkg/chunker"
	"github.com/deeprag/engine/pkg/embedding"
	"github.com/deeprag/engine/pkg/generator"
	"github.com/deeprag/engine/pkg/log"
	"github.com/deeprag/engine/pkg/parser"
	"github.com/deeprag/engine/pkg/retriever"
	"github.com/deeprag/engine/pkg/store"
)

// RAGPipeline RAG 管线编排器
//
// 提供两个核心功能：
// 1. IndexDocument：解析文档 -> 分块 -> 向量化 -> 存入 Milvus
// 2. Query：检索 -> 生成回答
type RAGPipeline struct {
	parserRouter     *parser.ParserRouter
	chunker          chunker.Chunker
	embeddingService *embedding.EmbeddingService
	vectorStore      store.VectorStore
	retriever        retriever.Retriever
	generator        *generator.SimpleGenerator
}

// NewRAGPipeline 创建 RAG 管线
func NewRAGPipeline(
	parserRouter *parser.ParserRouter,
	chnk chunker.Chunker,
	embeddingService *embedding.EmbeddingService,
	vectorStore store.VectorStore,
	retriever retriever.Retriever,
	generator *generator.SimpleGenerator,
) *RAGPipeline {
	log.Info("RAG 管线组装完成")
	return &RAGPipeline{
		parserRouter:     parserRouter,
		chunker:          chnk,
		embeddingService: embeddingService,
		vectorStore:      vectorStore,
		retriever:        retriever,
		generator:        generator,
	}
}

// IndexDocument 索引文档到向量数据库
// 完整流程：解析 -> 分块 -> 批量向量化 -> 写入 Milvus
func (p *RAGPipeline) IndexDocument(filePath string) error {
	log.Header("开始索引文档")

	// 第一步：解析文档
	log.Step(fmt.Sprintf("解析文档: %s", filePath))
	parseResult, err := p.parserRouter.Parse(filePath)
	if err != nil {
		return fmt.Errorf("解析文档失败: %w", err)
	}
	log.Step(fmt.Sprintf("解析完成 (长度=%d, 标题=%s)", len(parseResult.Content), parseResult.Metadata.Title))

	// 第二步：文本分块
	log.Step("开始文本分块...")
	chunks := p.chunker.Chunk(parseResult)
	log.Step(fmt.Sprintf("分块完成 (数量=%d)", len(chunks)))

	// 第三步：批量向量化
	log.Step("开始批量向量化...")
	texts := make([]string, len(chunks))
	for i, c := range chunks {
		texts[i] = c.Content
	}
	embeddings, err := p.embeddingService.EmbedBatch(texts)
	if err != nil {
		return fmt.Errorf("向量化失败: %w", err)
	}
	if len(embeddings) > 0 {
		log.Step(fmt.Sprintf("向量化完成 (维度=%d)", len(embeddings[0])))
	}

	// 第四步：组装 ChunkEmbedding 并写入 Milvus
	chunkEmbeddings := make([]*store.ChunkEmbedding, len(chunks))
	for i, chunk := range chunks {
		chunkEmbeddings[i] = &store.ChunkEmbedding{
			ChunkID:   chunk.ID,
			Content:   chunk.Content,
			Embedding: embeddings[i],
			Metadata:  chunk.Metadata,
		}
	}

	// 生成集合名称（文件名 → 合法 Milvus 集合名）并创建集合
	collectionName := p.ToCollectionName(filePath)
	// 从实际 embedding 结果推断向量维度，用于创建集合时指定 Schema
	dimension := 0
	if len(embeddings) > 0 {
		dimension = len(embeddings[0])
	}
	if err := p.vectorStore.CreateCollection(collectionName, dimension); err != nil {
		return fmt.Errorf("创建集合失败: %w", err)
	}

	// 写入向量数据
	log.Step("写入向量数据库...")
	if err := p.vectorStore.Upsert(collectionName, chunkEmbeddings); err != nil {
		return fmt.Errorf("写入向量数据失败: %w", err)
	}

	log.Info(fmt.Sprintf("文档索引完成: %s -> %s", filePath, collectionName))
	return nil
}

// Query 执行 RAG 查询
// 流程：检索相关文档 -> LLM 生成回答
func (p *RAGPipeline) Query(collection, queryText string) (*generator.GenerationResult, error) {
	log.Step(fmt.Sprintf("开始查询: %s", queryText))

	// 检索
	retrievalResult, err := p.retriever.Retrieve(queryText, collection)
	if err != nil {
		return nil, fmt.Errorf("检索失败: %w", err)
	}

	// 生成回答
	result, err := p.generator.Generate(queryText, retrievalResult)
	if err != nil {
		return nil, fmt.Errorf("生成回答失败: %w", err)
	}

	log.Step("查询完成")
	return result, nil
}

// ToCollectionName 将文件名转换为合法的 Milvus 集合名称。
// Milvus 集合名限制：仅允许 [a-zA-Z0-9_]，不能以数字开头。
// 转换规则：去掉扩展名 → 替换非法字符为下划线 → 数字开头加前缀 → 全小写。
func (p *RAGPipeline) ToCollectionName(source string) string {
	fileName := filepath.Base(source)

	// 去掉文件扩展名
	dotIdx := -1
	for i := len(fileName) - 1; i >= 0; i-- {
		if fileName[i] == '.' {
			dotIdx = i
			break
		}
	}
	if dotIdx > 0 {
		fileName = fileName[:dotIdx]
	}

	// 替换非字母数字字符为下划线
	var nameBuilder []rune
	for _, r := range fileName {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			nameBuilder = append(nameBuilder, r)
		} else {
			nameBuilder = append(nameBuilder, '_')
		}
	}
	name := string(nameBuilder)

	// 确保不以数字开头（Milvus 要求）
	if len(name) > 0 && unicode.IsDigit(rune(name[0])) {
		name = "col_" + name
	}

	return strings.ToLower(name)
}
