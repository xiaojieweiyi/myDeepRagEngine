package main

import (
	"bufio"
	"fmt"
	"os"
	"strings"
	"time"

	openai "github.com/sashabaranov/go-openai"

	"github.com/deeprag/engine/pkg/chunker"
	"github.com/deeprag/engine/pkg/config"
	"github.com/deeprag/engine/pkg/embedding"
	"github.com/deeprag/engine/pkg/evaluator"
	"github.com/deeprag/engine/pkg/generator"
	"github.com/deeprag/engine/pkg/log"
	"github.com/deeprag/engine/pkg/parser"
	"github.com/deeprag/engine/pkg/pipeline"
	"github.com/deeprag/engine/pkg/query"
	"github.com/deeprag/engine/pkg/reranker"
	"github.com/deeprag/engine/pkg/retriever"
	"github.com/deeprag/engine/pkg/store"
	"github.com/deeprag/engine/pkg/strategy"
)

var banner = `

            ╔══════════════════════════════════════════════╗
            ║         DeepRAG Engine - Stage 2             ║
            ║       企业级智能知识检索引擎 v2.0             ║
            ║         全链路深度优化版                      ║
            ╚══════════════════════════════════════════════╝
            `

var helpText = `

            可用命令:
              index <path>         索引文档到向量数据库
              query <text>         执行 RAG 查询
              query naive <text>   使用 Stage 1 朴素策略查询
              query adv <text>     使用 Stage 2 高级策略查询
              eval                 运行评估集评测
              compare              对比 Naive vs Advanced 评测
              chunk <策略>         切换分块策略
              status               显示当前状态
              collections          列出所有集合
              use <集合名>         切换当前集合
              help                 显示帮助信息
              quit                 退出程序
            `


func main() {
	fmt.Println(banner)

	// 加载配置
	configPath := "config/stage2.yml"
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

	// 根据配置创建分块器
	textChunker := createChunker(cfg, embeddingService)

	// 创建稠密检索器（Naive 策略使用）
	denseRetriever := retriever.NewDenseRetriever(
		embeddingService,
		vectorStore,
		config.RetrieverConfig{
			TopK:           cfg.Retriever.TopK,
			ScoreThreshold: cfg.Retriever.ScoreThreshold,
		},
	)

	// 创建混合检索器（Advanced 策略使用）
	var mainRetriever retriever.Retriever = denseRetriever
	if cfg.Retriever.Strategy == "hybrid" {
		mainRetriever = retriever.NewHybridRetriever(
			embeddingService,
			vectorStore,
			retriever.HybridRetrieverConfig{
				TopK:           cfg.Retriever.TopK,
				FinalTopK:      cfg.Retriever.FinalTopK,
				ScoreThreshold: cfg.Retriever.ScoreThreshold,
				DenseWeight:    cfg.Retriever.DenseWeight,
				SparseWeight:   cfg.Retriever.SparseWeight,
				DynamicWeight:  cfg.Retriever.DynamicWeight,
				RRFK:           cfg.Retriever.RRFK,
			},
		)
		log.Info("使用混合检索器 (Hybrid)")
	} else {
		log.Info("使用稠密检索器 (Dense)")
	}

	// 创建简单生成器
	simpleGenerator := generator.NewSimpleGenerator(cfg.Llm)

	// 创建 OpenAI 客户端（用于 QueryEngine、CitationGenerator、HallucinationDetector）
	openaiConfig := openai.DefaultConfig(cfg.Llm.ApiKey)
	openaiConfig.BaseURL = cfg.Llm.BaseUrl
	openaiClient := openai.NewClientWithConfig(openaiConfig)

	// 创建 QueryEngine
	var queryEngine *query.QueryEngine
	if cfg.QueryEngine.Enabled {
		queryEngine = query.NewQueryEngine(openaiClient, query.QueryEngineConfig{
			EnableRewrite:       cfg.QueryEngine.EnableRewrite,
			EnableHyDE:          cfg.QueryEngine.EnableHyDE,
			EnableMultiQuery:    cfg.QueryEngine.EnableMultiQuery,
			EnableDecomposition: cfg.QueryEngine.EnableDecomposition,
			Model:               cfg.Llm.Model,
		})
		log.Info("查询引擎已启用")
	}

	// 创建 Reranker
	var mainReranker reranker.Reranker
	if cfg.Reranker.Enabled {
		switch cfg.Reranker.Strategy {
		case "bge":
			mainReranker = reranker.NewBGEReranker(reranker.BGERerankerConfig{
				BaseURL: cfg.Reranker.BaseUrl,
				Model:   cfg.Reranker.Model,
				Timeout: cfg.Reranker.Timeout,
			})
			log.Info(fmt.Sprintf("重排序器已启用 (BGE, 模型: %s)", cfg.Reranker.Model))
		case "llm":
			fallthrough
		default:
			mainReranker = reranker.NewLLMReranker(reranker.LLMRerankerConfig{
				BaseURL: cfg.Reranker.BaseUrl,
				Model:   cfg.Reranker.Model,
				Timeout: cfg.Reranker.Timeout,
			})
			log.Info(fmt.Sprintf("重排序器已启用 (LLM, 模型: %s)", cfg.Reranker.Model))
		}
	} else {
		mainReranker = reranker.NewNoOpReranker()
		log.Info("重排序器未启用，使用 NoOp")
	}

	// 创建上下文压缩器
	compressor := generator.NewContextCompressor(generator.ContextCompressorConfig{
		ScoreThreshold:  cfg.Generator.ContextCompressionThreshold,
		MaxContextChars: cfg.Generator.MaxContextTokens * 4, // 粗略估算: 1 token ≈ 4 字符
	})

	// 创建引用生成器
	var citationGen *generator.CitationGenerator
	if cfg.Generator.EnableCitation {
		citationGen = generator.NewCitationGenerator(openaiClient, cfg.Llm.Model)
		log.Info("引用生成已启用")
	}

	// 创建幻觉检测器
	var hallDetector *generator.HallucinationDetector
	if cfg.Generator.EnableHallucinationDetection {
		hallDetector = generator.NewHallucinationDetector(openaiClient, cfg.Llm.Model)
		log.Info("幻觉检测已启用")
	}

	// 组装 Naive 策略
	naiveStrategy := strategy.NewNaiveStrategy(denseRetriever, simpleGenerator)

	// 组装 Advanced 策略
	advancedStrategy := strategy.NewAdvancedStrategy(
		queryEngine,
		mainRetriever,
		mainReranker,
		compressor,
		citationGen,
		hallDetector,
		openaiClient,
		strategy.AdvancedStrategyConfig{
			EnableCitation:      cfg.Generator.EnableCitation,
			EnableHallucination: cfg.Generator.EnableHallucinationDetection,
			Model:               cfg.Llm.Model,
		},
	)

	// 组装 RAG 管线（用于 index 命令）
	ragPipeline := pipeline.NewRAGPipeline(
		parserRouter,
		textChunker,
		embeddingService,
		vectorStore,
		mainRetriever,
		simpleGenerator,
	)

	// 创建评测器
	evaluatorInstance := evaluator.NewEvaluator(cfg.Llm, cfg.Evaluation.DatasetPath)


	// 启动时加载已有集合，避免每次重启都要重新索引
	lastCollection := ""
	tryLoadExistingCollections(vectorStore, cfg.VectorStore.CollectionPrefix, &lastCollection)

	log.Info("系统就绪，输入 help 查看可用命令")
	log.Blank()

	// CLI 交互循环
	scanner := bufio.NewScanner(os.Stdin)

	for {
		fmt.Print("deeprag-s2> ")
		if !scanner.Scan() {
			break
		}
		input := strings.TrimSpace(scanner.Text())
		if input == "" {
			continue
		}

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
				handleQuery(parts, naiveStrategy, advancedStrategy, vectorStore, cfg)

			case "eval":
				handleEval(evaluatorInstance, advancedStrategy)

			case "compare":
				handleCompare(evaluatorInstance, naiveStrategy, advancedStrategy)

			case "chunk":
				handleChunk(parts)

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

// createChunker 根据配置创建分块器
func createChunker(cfg *config.DeepRagConfig, embeddingService *embedding.EmbeddingService) chunker.Chunker {
	switch cfg.Chunker.Strategy {
	case "recursive":
		return chunker.NewRecursiveChunker(cfg.Chunker.MaxSize, cfg.Chunker.Overlap)
	case "semantic":
		return chunker.NewSemanticChunker(embeddingService, 0.5, cfg.Chunker.MaxSize, cfg.Chunker.Overlap)
	case "parent_child":
		return chunker.NewParentChildChunker(
			cfg.Chunker.MaxSize, cfg.Chunker.Overlap,
			cfg.Chunker.ChildSize, cfg.Chunker.ChildOverlap,
		)
	case "structure":
		return chunker.NewStructureChunker(cfg.Chunker.MaxSize, cfg.Chunker.Overlap)
	default:
		return chunker.NewFixedSizeChunker(cfg.Chunker.MaxSize, cfg.Chunker.Overlap)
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
	naive *strategy.NaiveStrategy,
	advanced *strategy.AdvancedStrategy,
	vectorStore store.VectorStore,
	cfg *config.DeepRagConfig,
) {
	var queryText string
	var chosenStrategy strategy.RAGStrategy

	// 解析策略选择: query [naive|adv] <text>
	if len(parts) >= 3 && (parts[1] == "naive" || parts[1] == "adv") {
		queryText = parts[2]
		if parts[1] == "naive" {
			chosenStrategy = naive
		} else {
			chosenStrategy = advanced
		}
	} else if len(parts) >= 2 {
		queryText = parts[1]
		if len(parts) >= 3 {
			queryText = parts[1] + " " + parts[2]
		}
		chosenStrategy = advanced // 默认使用高级策略
	} else {
		log.Warn("用法: query [naive|adv] <查询文本>")
		return
	}

	log.Info(fmt.Sprintf("策略: %s", chosenStrategy.GetName()))

	// 始终搜索所有集合，取检索分数最高的结果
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
	var bestResult *generator.GenerationResult
	bestScore := -1.0

	for _, col := range allCols {
		shortName := col
		if strings.HasPrefix(col, prefix) {
			shortName = col[len(prefix):]
		}
		log.Dim(fmt.Sprintf("搜索集合: %s", shortName))

		start := time.Now()
		r, err := chosenStrategy.Execute(queryText, shortName)
		if err != nil {
			log.Dim(fmt.Sprintf("集合 %s 搜索失败，跳过 (%v)", col, err))
			continue
		}
		elapsed := time.Since(start)

		var avg float64
		if len(r.RetrievedChunks) > 0 {
			sum := float64(0)
			for _, s := range r.RetrievedChunks {
				sum += float64(s.Score)
			}
			avg = sum / float64(len(r.RetrievedChunks))
		}

		log.Dim(fmt.Sprintf("  集合 %s: 均分=%.3f, 耗时=%v, 片段=%d", shortName, avg, elapsed, len(r.RetrievedChunks)))

		if avg > bestScore {
			bestScore = avg
			bestResult = r
		}
	}

	if bestResult != nil {
		log.Blank()
		log.Header("回答")
		fmt.Println(bestResult.Answer)
		if bestResult.HallucinationScore >= 0 {
			log.Dim(fmt.Sprintf("幻觉分数: %.2f", bestResult.HallucinationScore))
		}
		log.Blank()
	}
}

// handleEval 处理 eval 命令
func handleEval(ev *evaluator.Evaluator, adv *strategy.AdvancedStrategy) {
	log.Info("开始运行评估集 (Advanced RAG)...")
	_, err := ev.Evaluate("Stage2-AdvancedRAG", func(collection, queryText string) (*generator.GenerationResult, error) {
		return adv.Execute(queryText, collection)
	})
	if err != nil {
		log.Error(fmt.Sprintf("评测失败: %v", err))
		return
	}
	log.Info("评测完成")
}

// handleCompare 处理 compare 命令 — 对比两种策略的完整评测
func handleCompare(ev *evaluator.Evaluator, naive *strategy.NaiveStrategy, advanced *strategy.AdvancedStrategy) {
	log.Header("对比评测: Naive vs Advanced")

	log.Step("=== Naive RAG ===")
	_, err := ev.Evaluate(naive.GetName(), func(collection, queryText string) (*generator.GenerationResult, error) {
		return naive.Execute(queryText, collection)
	})
	if err != nil {
		log.Error(fmt.Sprintf("Naive 评测失败: %v", err))
		return
	}

	log.Blank()
	log.Step("=== Advanced RAG ===")
	_, err = ev.Evaluate(advanced.GetName(), func(collection, queryText string) (*generator.GenerationResult, error) {
		return advanced.Execute(queryText, collection)
	})
	if err != nil {
		log.Error(fmt.Sprintf("Advanced 评测失败: %v", err))
		return
	}
}

// handleChunk 处理 chunk 命令（占位）
func handleChunk(parts []string) {
	if len(parts) < 2 {
		log.Warn("可用策略: fixed_size, recursive, semantic, parent_child, structure")
		return
	}
	log.Info("切换分块策略需要在配置文件中修改 chunker.strategy 并重启")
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
	log.Step(fmt.Sprintf("检索策略: %s (topK=%d, finalTopK=%d, threshold=%.2f)",
		cfg.Retriever.Strategy, cfg.Retriever.TopK, cfg.Retriever.FinalTopK, cfg.Retriever.ScoreThreshold))
	log.Step(fmt.Sprintf("查询引擎: enabled=%v, rewrite=%v, HyDE=%v, multiQuery=%v, decomposition=%v",
		cfg.QueryEngine.Enabled, cfg.QueryEngine.EnableRewrite,
		cfg.QueryEngine.EnableHyDE, cfg.QueryEngine.EnableMultiQuery,
		cfg.QueryEngine.EnableDecomposition))
	log.Step(fmt.Sprintf("重排序器: enabled=%v, model=%s",
		cfg.Reranker.Enabled, cfg.Reranker.Model))
	log.Step(fmt.Sprintf("引用生成: %v, 幻觉检测: %v",
		cfg.Generator.EnableCitation, cfg.Generator.EnableHallucinationDetection))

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
