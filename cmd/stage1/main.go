package main

import (
	"bufio"
	"fmt"
	"os"
	"strings"

	"github.com/deeprag/engine/pkg/chunker"
	"github.com/deeprag/engine/pkg/config"
	"github.com/deeprag/engine/pkg/embedding"
	"github.com/deeprag/engine/pkg/evaluator"
	"github.com/deeprag/engine/pkg/generator"
	"github.com/deeprag/engine/pkg/log"
	"github.com/deeprag/engine/pkg/parser"
	"github.com/deeprag/engine/pkg/pipeline"
	"github.com/deeprag/engine/pkg/retriever"
	"github.com/deeprag/engine/pkg/store"
)

var banner = `

            ╔══════════════════════════════════════════════╗
            ║         DeepRAG Engine - Stage 1             ║
            ║       企业级智能知识检索引擎 v1.0             ║
            ╚══════════════════════════════════════════════╝
            `

var helpText = `

            可用命令:
              index <path>    索引文档到向量数据库
              query <text>    执行 RAG 查询
              evaluate        运行评估集评测
              status          显示当前状态
              collections     列出所有集合
              use <集合名>    切换当前集合
              help            显示帮助信息
              quit            退出程序
            `

func main() {
	fmt.Println(banner)

	// 加载配置
	configPath := "config/stage1.yml"
	log.Info(fmt.Sprintf("加载配置: %s", configPath))
	cfg, err := config.Load(configPath)
	if err != nil {
		log.Error(fmt.Sprintf("加载配置失败: %v", err))
		os.Exit(1)
	}
	log.Step("配置加载完成")

	// 创建核心组件
	embeddingService := embedding.NewEmbeddingService(cfg.Embedding)
	vectorStore := store.NewMilvusVectorStore(cfg.VectorStore)
	parserRouter := parser.NewParserRouter()
	fixedChunker := chunker.NewFixedSizeChunker(
		cfg.Chunker.MaxSize,
		cfg.Chunker.Overlap,
	)
	denseRetriever := retriever.NewDenseRetriever(
		embeddingService,
		vectorStore,
		cfg.Retriever,
	)
	simpleGenerator := generator.NewSimpleGenerator(cfg.Llm)

	// 组装 RAG 管线
	ragPipeline := pipeline.NewRAGPipeline(
		parserRouter,
		fixedChunker,
		embeddingService,
		vectorStore,
		denseRetriever,
		simpleGenerator,
	)

	// 创建评测器（复用 LLM 配置）
	evaluatorInstance := evaluator.NewEvaluator(cfg.Llm, cfg.Evaluation.DatasetPath)


	// CLI 交互循环
	scanner := bufio.NewScanner(os.Stdin)
	lastCollection := ""

	// 启动时加载已有集合，避免每次重启都要重新索引
	tryLoadExistingCollections(vectorStore, cfg.VectorStore.CollectionPrefix, &lastCollection)

	log.Info("系统就绪，输入 help 查看可用命令")
	log.Blank()

	for {
		fmt.Print("deeprag> ")
		if !scanner.Scan() {
			break
		}
		input := strings.TrimSpace(scanner.Text())
		if input == "" {
			continue
		}

		// 解析命令（最多分割为 3 部分）
		parts := strings.SplitN(input, " ", 3)
		command := strings.ToLower(parts[0])

		func() {
			defer func() {
				if r := recover(); r != nil {
					log.Error(fmt.Sprintf("执行失败: %v", r))
				}
			}()

			switch command {
			case "index":
				handleIndex(parts, ragPipeline, &lastCollection)

			case "query":
				handleQuery(parts, ragPipeline, vectorStore, denseRetriever, cfg, lastCollection)

			case "evaluate":
				handleEvaluate(evaluatorInstance, ragPipeline)

			case "status":
				handleStatus(cfg, vectorStore, lastCollection)

			case "collections":
				handleCollections(vectorStore)

			case "use":
				handleUse(parts, vectorStore, cfg.VectorStore.CollectionPrefix, &lastCollection)

			case "help":
				fmt.Println(helpText)

			case "quit", "exit":
				log.Info("再见！")
				os.Exit(0)

			default:
				log.Warn(fmt.Sprintf("未知命令: %s，输入 help 查看帮助", command))
			}
		}()

		log.Blank()
	}
}

// tryLoadExistingCollections 启动时检测已有集合，设置默认集合
func tryLoadExistingCollections(vs store.VectorStore, prefix string, lastCollection *string) {
	existing, err := vs.ListCollections()
	if err != nil {
		log.Warn(fmt.Sprintf("无法加载已有集合: %v", err))
		return
	}
	if len(existing) > 0 {
		fullName := existing[0]
		shortName := fullName
		if strings.HasPrefix(fullName, prefix) {
			shortName = fullName[len(prefix):]
		}
		*lastCollection = shortName
		log.Step(fmt.Sprintf("已有 %d 个集合，默认使用: %s", len(existing), shortName))
		log.Dim("用 use <集合名> 切换，用 collections 查看全部")
	}
}

// handleIndex 处理 index 命令
func handleIndex(parts []string, ragPipeline *pipeline.RAGPipeline, lastCollection *string) {
	if len(parts) < 2 {
		log.Warn("用法: index <文件路径>")
		return
	}
	filePath := parts[1]

	// 检查文件是否存在
	if _, err := os.Stat(filePath); os.IsNotExist(err) {
		log.Error(fmt.Sprintf("文件不存在: %s", filePath))
		return
	}

	if err := ragPipeline.IndexDocument(filePath); err != nil {
		log.Error(fmt.Sprintf("索引文档失败: %v", err))
		return
	}

	*lastCollection = ragPipeline.ToCollectionName(filePath)
	log.Info(fmt.Sprintf("当前集合: %s", *lastCollection))
}

// handleQuery 处理 query 命令 — 搜索所有集合，取检索分数最高的结果
func handleQuery(
	parts []string,
	ragPipeline *pipeline.RAGPipeline,
	vectorStore store.VectorStore,
	denseRetriever *retriever.DenseRetriever,
	cfg *config.DeepRagConfig,
	lastCollection string,
) {
	if len(parts) < 2 {
		log.Warn("用法: query <查询文本>")
		return
	}

	// 拼接查询文本（支持空格）
	queryText := parts[1]
	if len(parts) >= 3 {
		queryText = parts[1] + " " + parts[2]
	}

	// 始终搜索所有集合，取检索分数最高的结果
	var bestResult *generator.GenerationResult
	allCols, err := vectorStore.ListCollections()
	if err != nil {
		log.Error(fmt.Sprintf("获取集合列表失败: %v", err))
		return
	}
	if len(allCols) == 0 {
		log.Warn("没有任何集合，请先索引文档")
		return
	}

	prefix := cfg.VectorStore.CollectionPrefix
	bestCollection := ""
	bestQuickScore := float32(-1)

	for _, col := range allCols {
		shortName := col
		if strings.HasPrefix(col, prefix) {
			shortName = col[len(prefix):]
		}
		quickResult, err := denseRetriever.Retrieve(queryText, shortName)
		if err != nil {
			log.Dim(fmt.Sprintf("集合 %s 快速检索失败，跳过", col))
			continue
		}
		var avg float32
		if len(quickResult.Results) > 0 {
			sum := float32(0)
			for _, s := range quickResult.Results {
				sum += s.Score
			}
			avg = sum / float32(len(quickResult.Results))
		}
		if avg > bestQuickScore {
			bestQuickScore = avg
			bestCollection = shortName
		}
	}

	if bestCollection == "" {
		log.Warn("没有找到匹配的集合")
		return
	}
	log.Dim(fmt.Sprintf("最佳集合: %s (快速检索均分: %.3f)", bestCollection, bestQuickScore))

	// 在最佳集合上跑完整查询
	bestResult, err = ragPipeline.Query(bestCollection, queryText)
	if err != nil {
		log.Error(fmt.Sprintf("查询失败: %v", err))
		return
	}

	log.Blank()
	log.Header("RAG 回答")
	fmt.Println(bestResult.Answer)
	log.Blank()
	log.Dim(fmt.Sprintf("检索到 %d 条相关片段", len(bestResult.RetrievedChunks)))
}

// handleEvaluate 处理 evaluate 命令
func handleEvaluate(ev *evaluator.Evaluator, ragPipeline *pipeline.RAGPipeline) {
	log.Info("开始运行评估集...")
	_, err := ev.Evaluate("Stage1-DenseRetrieval", func(collection, query string) (*generator.GenerationResult, error) {
		return ragPipeline.Query(collection, query)
	})
	if err != nil {
		log.Error(fmt.Sprintf("评测失败: %v", err))
		return
	}
	log.Info("评测完成")
}

// handleStatus 处理 status 命令
func handleStatus(cfg *config.DeepRagConfig, vectorStore store.VectorStore, lastCollection string) {
	log.Header("系统状态")

	collectionDisplay := "(无)"
	if lastCollection != "" {
		collectionDisplay = lastCollection
	}
	log.Step(fmt.Sprintf("当前集合: %s", collectionDisplay))
	log.Step(fmt.Sprintf("Embedding 模型: %s", cfg.Embedding.Model))
	log.Step(fmt.Sprintf("LLM 模型: %s", cfg.Llm.Model))
	log.Step(fmt.Sprintf("分块策略: %s (maxSize=%d, overlap=%d)",
		cfg.Chunker.Strategy, cfg.Chunker.MaxSize, cfg.Chunker.Overlap))
	log.Step(fmt.Sprintf("检索参数: topK=%d, threshold=%.2f",
		cfg.Retriever.TopK, cfg.Retriever.ScoreThreshold))

	collections, err := vectorStore.ListCollections()
	if err != nil {
		log.Warn(fmt.Sprintf("无法获取集合列表: %v", err))
	} else {
		log.Step(fmt.Sprintf("已有集合: %v", collections))
	}
}

// handleCollections 处理 collections 命令
func handleCollections(vectorStore store.VectorStore) {
	collections, err := vectorStore.ListCollections()
	if err != nil {
		log.Error(fmt.Sprintf("获取集合列表失败: %v", err))
		return
	}

	log.Step(fmt.Sprintf("集合列表 (%d):", len(collections)))
	for _, c := range collections {
		log.Dim(fmt.Sprintf("  - %s", c))
	}
}

// handleUse 处理 use 命令 — 切换当前集合
func handleUse(parts []string, vectorStore store.VectorStore, prefix string, lastCollection *string) {
	if len(parts) < 2 {
		log.Warn("用法: use <集合名>")
		if *lastCollection != "" {
			log.Info(fmt.Sprintf("当前集合: %s", *lastCollection))
		}
		return
	}

	target := parts[1]
	fullName := target
	if !strings.HasPrefix(target, prefix) {
		fullName = prefix + target
	}

	cols, err := vectorStore.ListCollections()
	if err != nil {
		log.Error(fmt.Sprintf("查询集合失败: %v", err))
		return
	}

	found := false
	for _, c := range cols {
		if c == fullName {
			found = true
			break
		}
	}

	if found {
		*lastCollection = target
		log.Step(fmt.Sprintf("切换到集合: %s", target))
	} else {
		log.Warn(fmt.Sprintf("集合不存在: %s", fullName))
		log.Dim(fmt.Sprintf("可用集合: %v", cols))
	}
}
