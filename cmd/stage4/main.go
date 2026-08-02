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
            ║         DeepRAG Engine - Stage 4             ║
            ║       Agentic RAG + 多轮动态检索              ║
            ╚══════════════════════════════════════════════╝
            `

var helpText = `

            可用命令:
              index <path>                  索引文档
              query <text>                  使用当前策略查询
              query naive|advanced|self_rag|crag|adaptive|agentic <text>
                                            使用指定策略查询
              strategy <name>               切换默认策略
              eval                          运行评测
              compare                       对比 adaptive vs agentic
              status                        显示状态
              collections                   列出所有集合
              help                          帮助
              quit                          退出
            `

func main() {
	fmt.Println(banner)

	// 加载配置
	configPath := "config/stage4.yml"
	log.Info(fmt.Sprintf("加载配置: %s", configPath))
	cfg, err := config.Load(configPath)
	if err != nil {
		log.Error(fmt.Sprintf("加载配置失败: %v", err))
		os.Exit(1)
	}
	log.Step("配置加载完成")

	// 核心组件
	embeddingService := embedding.NewEmbeddingService(cfg.Embedding)
	vectorStore := store.NewMilvusVectorStore(cfg.VectorStore)

	oaiCfg := openai.DefaultConfig(cfg.Llm.ApiKey)
	oaiCfg.BaseURL = cfg.Llm.BaseUrl
	llmClient := openai.NewClientWithConfig(oaiCfg)

	// 检索器
	denseRetriever := retriever.NewDenseRetriever(embeddingService, vectorStore, cfg.Retriever)
	hybridRetriever := retriever.NewHybridRetriever(embeddingService, vectorStore, retriever.HybridRetrieverConfig{
		TopK:           cfg.Retriever.TopK,
		FinalTopK:      cfg.Retriever.FinalTopK,
		ScoreThreshold: cfg.Retriever.ScoreThreshold,
		DenseWeight:    cfg.Retriever.DenseWeight,
		SparseWeight:   cfg.Retriever.SparseWeight,
		DynamicWeight:  cfg.Retriever.DynamicWeight,
		RRFK:           cfg.Retriever.RRFK,
	})

	// 生成器
	simpleGenerator := generator.NewSimpleGenerator(cfg.Llm)
	citationGenerator := generator.NewCitationGenerator(llmClient, cfg.Llm.Model)

	// Query Engine
	var queryEngine *query.QueryEngine
	if cfg.QueryEngine.Enabled {
		queryEngine = query.NewQueryEngine(llmClient, query.QueryEngineConfig{
			EnableRewrite:      cfg.QueryEngine.EnableRewrite,
			EnableHyDE:         cfg.QueryEngine.EnableHyDE,
			EnableMultiQuery:   cfg.QueryEngine.EnableMultiQuery,
			EnableDecomposition: cfg.QueryEngine.EnableDecomposition,
			Model:              cfg.Llm.Model,
		})
	}

	// Reranker
	var mainReranker reranker.Reranker
	if cfg.Reranker.Enabled {
		switch cfg.Reranker.Strategy {
		case "bge":
			mainReranker = reranker.NewBGEReranker(reranker.BGERerankerConfig{
				BaseURL: cfg.Reranker.BaseUrl,
				Model:   cfg.Reranker.Model,
				Timeout: cfg.Reranker.Timeout,
			})
		case "llm":
			fallthrough
		default:
			mainReranker = reranker.NewLLMReranker(reranker.LLMRerankerConfig{
				BaseURL: cfg.Reranker.BaseUrl,
				Model:   cfg.Reranker.Model,
				Timeout: cfg.Reranker.Timeout,
			})
		}
	} else {
		mainReranker = reranker.NewNoOpReranker()
	}

	// 上下文压缩器
	compressor := generator.NewContextCompressor(generator.ContextCompressorConfig{
		ScoreThreshold:  cfg.Generator.ContextCompressionThreshold,
		MaxContextChars: cfg.Generator.MaxContextTokens * 4,
	})

	// 幻觉检测器
	var hallDetector *generator.HallucinationDetector
	if cfg.Generator.EnableHallucinationDetection {
		hallDetector = generator.NewHallucinationDetector(llmClient, cfg.Llm.Model)
	}

	// 集合名（动态更新）
	collection := "default"

	// 注册所有策略
	strategies := make(map[string]strategy.RAGStrategy)

	strategies["naive"] = strategy.NewNaiveStrategy(denseRetriever, simpleGenerator)

	strategies["advanced"] = strategy.NewAdvancedStrategy(
		queryEngine, hybridRetriever, mainReranker, compressor,
		citationGenerator, hallDetector, llmClient,
		strategy.AdvancedStrategyConfig{
			EnableCitation:      cfg.Generator.EnableCitation,
			EnableHallucination: cfg.Generator.EnableHallucinationDetection,
			Model:               cfg.Llm.Model,
		},
	)

	selfRAG := strategy.NewSelfRAGStrategy(
		llmClient, cfg.Llm.Model,
		hybridRetriever, simpleGenerator, queryEngine,
		collection,
	)
	strategies["self_rag"] = selfRAG

	strategies["crag"] = strategy.NewCRAGStrategy(hybridRetriever, simpleGenerator, collection)

	strategies["adaptive"] = strategy.NewAdaptiveRAGStrategy(
		llmClient, cfg.Llm.Model,
		hybridRetriever, simpleGenerator, queryEngine,
		selfRAG, collection,
	)

	maxIterations := 5
	if cfg.Strategy.Agentic.MaxIterations > 0 {
		maxIterations = cfg.Strategy.Agentic.MaxIterations
	}
	strategies["agentic"] = strategy.NewAgenticRAGStrategy(
		llmClient, cfg.Llm.Model,
		hybridRetriever, simpleGenerator, queryEngine,
		vectorStore, cfg.VectorStore.CollectionPrefix,
		collection, maxIterations,
	)


	currentStrategy := "agentic"

	log.Info(fmt.Sprintf("已注册 %d 个策略: naive, advanced, self_rag, crag, adaptive, agentic", len(strategies)))
	log.Info(fmt.Sprintf("当前策略: %s", currentStrategy))

	// 启动时加载已有集合
	existing, err := vectorStore.ListCollections()
	if err != nil {
		log.Warn(fmt.Sprintf("无法加载已有集合: %v", err))
	} else if len(existing) > 0 {
		prefix := cfg.VectorStore.CollectionPrefix
		fullName := existing[0]
		shortName := fullName
		if strings.HasPrefix(fullName, prefix) {
			shortName = fullName[len(prefix):]
		}
		collection = shortName
		log.Step(fmt.Sprintf("已有 %d 个集合，默认使用: %s", len(existing), shortName))
		log.Dim("用 collections 查看全部")
	}

	// Pipeline & Evaluator
	ragPipeline := pipeline.NewRAGPipeline(
		parser.NewParserRouter(),
		chunker.NewParentChildChunker(
			cfg.Chunker.MaxSize, cfg.Chunker.Overlap,
			cfg.Chunker.ChildSize, cfg.Chunker.ChildOverlap,
		),
		embeddingService, vectorStore, hybridRetriever, simpleGenerator,
	)
	evaluatorInstance := evaluator.NewEvaluator(cfg.Llm, cfg.Evaluation.DatasetPath)

	log.Info("系统就绪，输入 help 查看可用命令")
	log.Blank()

	// CLI 交互循环
	scanner := bufio.NewScanner(os.Stdin)

	for {
		fmt.Printf("deeprag-s4> ")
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
				collection = ragPipeline.ToCollectionName(filePath)
				log.Info(fmt.Sprintf("集合: %s", collection))

			case "query":
				if len(parts) < 2 {
					log.Warn("用法: query [策略名] <查询文本>")
					return
				}

				chosenStrategy := strategies[currentStrategy]
				var queryText string

				if len(parts) >= 3 {
					if _, ok := strategies[parts[1]]; ok {
						chosenStrategy = strategies[parts[1]]
						queryText = parts[2]
					} else {
						queryText = parts[1] + " " + parts[2]
					}
				} else {
					queryText = parts[1]
				}

				log.Info(fmt.Sprintf("策略: %s", chosenStrategy.GetName()))

				// 先用 dense 检索快速定位最佳集合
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
					var top1 float32
					if len(quickResult.Results) > 0 {
						top1 = quickResult.Results[0].Score
					}
					if top1 > bestQuickScore {
						bestQuickScore = top1
						bestCollection = shortName
					}
				}

				if bestCollection == "" {
					log.Warn("没有找到匹配的集合")
					return
				}
				log.Dim(fmt.Sprintf("最佳集合: %s (快速检索top1: %.3f)", bestCollection, bestQuickScore))

				start := time.Now()
				result, err := chosenStrategy.Execute(queryText, bestCollection)
				if err != nil {
					log.Error(fmt.Sprintf("查询失败: %v", err))
					return
				}
				elapsed := time.Since(start)

				log.Blank()
				log.Header("回答")
				fmt.Println()
				fmt.Println(result.Answer)
				fmt.Println()
				if result.HallucinationScore >= 0 {
					log.Dim(fmt.Sprintf("幻觉分数: %.2f", result.HallucinationScore))
				}
				log.Dim(fmt.Sprintf("耗时: %s, 检索块数: %d", elapsed.Round(time.Millisecond), len(result.RetrievedChunks)))

			case "strategy":
				if len(parts) < 2 {
					log.Info(fmt.Sprintf("可用策略: %s", strategyKeys(strategies)))
					return
				}
				if _, ok := strategies[parts[1]]; ok {
					currentStrategy = parts[1]
					log.Info(fmt.Sprintf("切换到: %s", strategies[currentStrategy].GetName()))
				} else {
					log.Warn(fmt.Sprintf("未知策略: %s", parts[1]))
				}

			case "eval":
				log.Info(fmt.Sprintf("策略: %s", strategies[currentStrategy].GetName()))
				strat := strategies[currentStrategy]
				_, err := evaluatorInstance.Evaluate(strat.GetName(), func(col, q string) (*generator.GenerationResult, error) {
					return strat.Execute(q, col)
				})
				if err != nil {
					log.Error(fmt.Sprintf("评测失败: %v", err))
					return
				}
				log.Info("评测完成")

			case "compare":
				log.Header("策略对比评测（adaptive vs agentic）")
				type compareEntry struct {
					Name         string
					HitRate      float64
					Faithfulness float64
					Relevancy    float64
					MRR          float64
				}
				var entries []compareEntry
				for i, name := range []string{"adaptive", "agentic"} {
					strat, ok := strategies[name]
					if !ok {
						continue
					}
					log.Step(fmt.Sprintf("【%d/2】评测策略: %s", i+1, strat.GetName()))
					report, err := evaluatorInstance.Evaluate(strat.GetName(), func(col, q string) (*generator.GenerationResult, error) {
						return strat.Execute(q, col)
					})
					if err != nil {
						log.Error(fmt.Sprintf("策略 %s 评测失败: %v", name, err))
						continue
					}
					entries = append(entries, compareEntry{
						Name:         name,
						HitRate:      report.Metrics["hitRate"],
						Faithfulness: report.Metrics["faithfulness"],
						Relevancy:    report.Metrics["answerRelevancy"],
						MRR:          report.Metrics["mrr"],
					})
					log.Blank()
				}
				log.Header("策略对比汇总")
				fmt.Println()
				fmt.Printf("%-12s %-10s %-14s %-12s %-10s\n", "策略", "HitRate", "Faithfulness", "Relevancy", "MRR")
				fmt.Println("---------------------------------------------------------")
				for _, e := range entries {
					fmt.Printf("%-12s %-10.2f %-14.2f %-12.2f %-10.2f\n", e.Name, e.HitRate, e.Faithfulness, e.Relevancy, e.MRR)
				}
				fmt.Println()
				log.Header("对比评测完成")

			case "status":
				log.Header("系统状态")
				log.Step(fmt.Sprintf("当前策略: %s", strategies[currentStrategy].GetName()))
				log.Step(fmt.Sprintf("可用策略: %s", strategyKeys(strategies)))
				log.Step(fmt.Sprintf("LLM 模型: %s", cfg.Llm.Model))
				log.Step(fmt.Sprintf("当前集合: %s", collection))
				cols, err := vectorStore.ListCollections()
				if err != nil {
					log.Warn(fmt.Sprintf("无法获取集合列表: %v", err))
				} else {
					log.Step(fmt.Sprintf("集合: %v", cols))
				}

			case "collections":
				cols, err := vectorStore.ListCollections()
				if err != nil {
					log.Error(fmt.Sprintf("获取集合列表失败: %v", err))
					return
				}
				log.Step(fmt.Sprintf("集合列表 (%d):", len(cols)))
				for _, c := range cols {
					log.Dim(fmt.Sprintf("  - %s", c))
				}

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

func strategyKeys(m map[string]strategy.RAGStrategy) string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	return strings.Join(keys, ", ")
}
