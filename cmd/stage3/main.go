package main

import (
	"bufio"
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/deeprag/engine/pkg/chunker"
	"github.com/deeprag/engine/pkg/config"
	"github.com/deeprag/engine/pkg/embedding"
	"github.com/deeprag/engine/pkg/generator"
	"github.com/deeprag/engine/pkg/evaluator"
	"github.com/deeprag/engine/pkg/log"
	"github.com/deeprag/engine/pkg/parser"
	"github.com/deeprag/engine/pkg/pipeline"
	"github.com/deeprag/engine/pkg/query"
	"github.com/deeprag/engine/pkg/reranker"
	"github.com/deeprag/engine/pkg/retriever"
	"github.com/deeprag/engine/pkg/store"
	"github.com/deeprag/engine/pkg/strategy"

	openai "github.com/sashabaranov/go-openai"
)

// application Stage 3 应用，持有所有组件实例。
type application struct {
	cfg             *config.DeepRagConfig
	vectorStore     *store.MilvusVectorStore
	embedService    *embedding.EmbeddingService
	llmClient       *openai.Client
	queryEngine     *query.QueryEngine
	ragPipeline     *pipeline.RAGPipeline
	evaluator       *evaluator.Evaluator
		denseRetriever  *retriever.DenseRetriever
	strategies      map[string]strategy.RAGStrategy
	currentStrategy string
	collection      string
}


func main() {
	log.Header("DeepRAG Engine - Stage 3")

	// 加载配置
	cfg, err := config.Load("config/stage3.yml")
	if err != nil {
		log.Error(fmt.Sprintf("加载配置失败: %v", err))
		os.Exit(1)
	}

	app := &application{
		cfg:             cfg,
		collection:      "default",
		currentStrategy: cfg.Strategy.Default,
	}

	// 初始化组件
	if err := app.initComponents(); err != nil {
		log.Error(fmt.Sprintf("初始化组件失败: %v", err))
		os.Exit(1)
	}

	// 启动交互式 CLI
	app.runCLI()
}

// initComponents 初始化所有组件。
func (app *application) initComponents() error {
	cfg := app.cfg

	// Embedding 服务
	app.embedService = embedding.NewEmbeddingService(cfg.Embedding)

	// 向量存储
	app.vectorStore = store.NewMilvusVectorStore(cfg.VectorStore)

	// LLM 客户端
	oaiCfg := openai.DefaultConfig(cfg.Llm.ApiKey)
	oaiCfg.BaseURL = cfg.Llm.BaseUrl
	app.llmClient = openai.NewClientWithConfig(oaiCfg)

	// 查询引擎
	app.queryEngine = query.NewQueryEngine(app.llmClient, query.QueryEngineConfig{
		EnableRewrite:      cfg.QueryEngine.EnableRewrite,
		EnableHyDE:         cfg.QueryEngine.EnableHyDE,
		EnableMultiQuery:   cfg.QueryEngine.EnableMultiQuery,
		EnableDecomposition: cfg.QueryEngine.EnableDecomposition,
		Model:              cfg.Llm.Model,
	})

	// 生成器
	simpleGen := generator.NewSimpleGenerator(cfg.Llm)

	// 稠密检索器
	app.denseRetriever = retriever.NewDenseRetriever(app.embedService, app.vectorStore, cfg.Retriever)

	// 混合检索器
	hybridRet := retriever.NewHybridRetriever(app.embedService, app.vectorStore, retriever.HybridRetrieverConfig{
		TopK:           cfg.Retriever.TopK,
		FinalTopK:      cfg.Retriever.FinalTopK,
		ScoreThreshold: cfg.Retriever.ScoreThreshold,
		DenseWeight:    cfg.Retriever.DenseWeight,
		SparseWeight:   cfg.Retriever.SparseWeight,
		DynamicWeight:  cfg.Retriever.DynamicWeight,
		RRFK:           cfg.Retriever.RRFK,
	})

	// 重排序器
	var rr reranker.Reranker
	if cfg.Reranker.Enabled {
		rr = reranker.NewBGEReranker(reranker.BGERerankerConfig{
			BaseURL: cfg.Reranker.BaseUrl,
			Model:   cfg.Reranker.Model,
			Timeout: cfg.Reranker.Timeout,
		})
	} else {
		rr = reranker.NewNoOpReranker()
	}

	// 引用生成器
	citationGen := generator.NewCitationGenerator(app.llmClient, cfg.Llm.Model)

	// 幻觉检测器
	hallDetector := generator.NewHallucinationDetector(app.llmClient, cfg.Llm.Model)

	// 上下文压缩器
	compressor := generator.NewContextCompressor(generator.ContextCompressorConfig{
		ScoreThreshold:  cfg.Generator.ContextCompressionThreshold,
		MaxContextChars: cfg.Generator.MaxContextTokens * 4, // 粗略估计
	})

	// 注册所有策略
	app.strategies = make(map[string]strategy.RAGStrategy)

	// Naive
	app.strategies["naive"] = strategy.NewNaiveStrategy(app.denseRetriever, simpleGen)

	// Advanced
	app.strategies["advanced"] = strategy.NewAdvancedStrategy(
		app.queryEngine, hybridRet, rr, compressor,
		citationGen, hallDetector, app.llmClient,
		strategy.AdvancedStrategyConfig{
			EnableCitation:      cfg.Generator.EnableCitation,
			EnableHallucination: cfg.Generator.EnableHallucinationDetection,
			Model:               cfg.Llm.Model,
		},
	)

	// Self-RAG
	selfRAG := strategy.NewSelfRAGStrategy(
		app.llmClient, cfg.Llm.Model,
		hybridRet, simpleGen, app.queryEngine,
		app.collection,
	)
	app.strategies["self_rag"] = selfRAG

	// CRAG
	app.strategies["crag"] = strategy.NewCRAGStrategy(hybridRet, simpleGen, app.collection)

	// Adaptive
	app.strategies["adaptive"] = strategy.NewAdaptiveRAGStrategy(
		app.llmClient, cfg.Llm.Model,
		hybridRet, simpleGen, app.queryEngine,
		selfRAG, app.collection,
	)

	log.Info(fmt.Sprintf("已注册 %d 个策略: naive, advanced, self_rag, crag, adaptive", len(app.strategies)))
	log.Info(fmt.Sprintf("当前策略: %s", app.currentStrategy))

	// 组装 RAG 管线（用于文档索引）
	parserRouter := parser.NewParserRouter()
	textChunker := chunker.NewParentChildChunker(
		cfg.Chunker.MaxSize, cfg.Chunker.Overlap,
		cfg.Chunker.ChildSize, cfg.Chunker.ChildOverlap,
	)
	app.ragPipeline = pipeline.NewRAGPipeline(
		parserRouter,
		textChunker,
		app.embedService,
		app.vectorStore,
		hybridRet,
		simpleGen,
	)


		// 评测器
		app.evaluator = evaluator.NewEvaluator(cfg.Llm, cfg.Evaluation.DatasetPath)


	return nil
}

// runCLI 运行交互式命令行界面。
func (app *application) runCLI() {
	reader := bufio.NewReader(os.Stdin)

	fmt.Println()
	fmt.Println("可用命令:")
	fmt.Println("  index <file_path>              - 索引文档到向量数据库")
	fmt.Println("  query [strategy] <text>        - 执行查询（可选指定策略）")
	fmt.Println("  strategy <name>                - 切换当前策略")
		fmt.Println("  collections                    - 列出所有集合")
		fmt.Println("  use <集合名>                   - 切换当前集合")
	fmt.Println("  eval                           - 运行评测")
	fmt.Println("  compare                        - 对比所有策略")
	fmt.Println("  status                         - 查看状态")
	fmt.Println("  help                           - 显示帮助")
	fmt.Println("  quit                           - 退出")
	fmt.Println()

	for {
		fmt.Printf("deeprag-s3 [%s] > ", app.currentStrategy)
		line, err := reader.ReadString('\n')
		if err != nil {
			break
		}

		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}

		parts := strings.Fields(line)
		cmd := parts[0]

		switch cmd {
		case "quit", "exit":
			log.Info("再见！")
			return

		case "help":
			app.showHelp()

		case "status":
			app.showStatus()

		case "strategy":
			if len(parts) < 2 {
				log.Warn("用法: strategy <name>")
				log.Dim("可用策略: naive, advanced, self_rag, crag, adaptive")
				continue
			}
			app.switchStrategy(parts[1])

		case "index":
			if len(parts) < 2 {
				log.Warn("用法: index <file_path>")
				continue
			}
			app.indexDocument(parts[1])

		case "query":
			if len(parts) < 2 {
				log.Warn("用法: query [strategy] <text>")
				continue
			}
			app.handleQuery(parts[1:])

		case "eval":
			app.runEvaluation()

		case "compare":
			app.runCompare()

		case "collections":
			app.showCollections()

		case "use":
			if len(parts) < 2 {
				log.Warn("用法: use <集合名>")
				log.Info(fmt.Sprintf("当前集合: %s", app.collection))
				continue
			}
			app.switchCollection(parts[1])

		default:
			log.Warn(fmt.Sprintf("未知命令: %s，输入 help 查看帮助", cmd))
		}
	}
}

// showHelp 显示帮助信息。
func (app *application) showHelp() {
	fmt.Println()
	fmt.Println("DeepRAG Engine Stage 3 - 命令列表:")
	fmt.Println("----------------------------------")
	fmt.Println("  index <file>        索引文档到向量数据库")
	fmt.Println("  query <text>        使用当前策略查询")
	fmt.Println("  query <strategy> <text>  使用指定策略查询")
	fmt.Println("  strategy <name>     切换策略 (naive/advanced/self_rag/crag/adaptive)")
	fmt.Println("  eval                运行评测数据集")
	fmt.Println("  compare             所有策略对比评测")
	fmt.Println("  status              显示引擎状态")
	fmt.Println("  help                显示本帮助")
	fmt.Println("  quit                退出程序")
	fmt.Println()
}

// showStatus 显示引擎状态。
func (app *application) showStatus() {
	fmt.Println()
	log.Info(fmt.Sprintf("当前策略: %s", app.currentStrategy))
	log.Info(fmt.Sprintf("LLM 模型: %s", app.cfg.Llm.Model))
	log.Info(fmt.Sprintf("向量存储: %s:%d", app.cfg.VectorStore.Host, app.cfg.VectorStore.Port))
	log.Info(fmt.Sprintf("Embedding: %s", app.cfg.Embedding.Model))
	log.Info(fmt.Sprintf("集合前缀: %s", app.cfg.VectorStore.CollectionPrefix))

	collections, err := app.vectorStore.ListCollections()
	if err != nil {
		log.Warn(fmt.Sprintf("获取集合列表失败: %v", err))
	} else {
		log.Info(fmt.Sprintf("集合数量: %d", len(collections)))
		for _, c := range collections {
			log.Dim(fmt.Sprintf("  - %s", c))
		}
	}
	fmt.Println()
}

// switchStrategy 切换当前策略。
func (app *application) switchStrategy(name string) {
	if _, ok := app.strategies[name]; !ok {
		log.Warn(fmt.Sprintf("未知策略: %s", name))
		log.Dim("可用策略: naive, advanced, self_rag, crag, adaptive")
		return
	}
	app.currentStrategy = name
	log.Info(fmt.Sprintf("策略已切换为: %s", name))
}

// handleQuery 处理查询命令。
func (app *application) handleQuery(args []string) {
	// 检查第一个参数是否是策略名
	strategyName := ""
	queryText := ""

	if len(args) >= 2 {
		if _, ok := app.strategies[args[0]]; ok {
			strategyName = args[0]
			queryText = strings.Join(args[1:], " ")
		} else {
			queryText = strings.Join(args, " ")
		}
	} else {
		queryText = args[0]
	}

	if strategyName == "" {
		strategyName = app.currentStrategy
	}

	strat := app.strategies[strategyName]
	if strat == nil {
		log.Error(fmt.Sprintf("策略 '%s' 不存在", strategyName))
		return
	}

	log.Header(fmt.Sprintf("策略: %s", strategyName))
	start := time.Now()


		// 自动选择最佳集合
		bestCollection, ferr := app.findBestCollection(queryText)
		if ferr != nil {
			log.Error(fmt.Sprintf("获取集合列表失败: %v", ferr))
			return
		}
		if bestCollection == "" {
			log.Warn("没有任何集合，请先索引文档")
			return
		}

		result, err := strat.Execute(queryText, bestCollection)
	if err != nil {
		log.Error(fmt.Sprintf("查询失败: %v", err))
		return
	}

	elapsed := time.Since(start)
	log.Blank()
	log.Info(fmt.Sprintf("回答 (耗时 %s):", elapsed.Round(time.Millisecond)))
	fmt.Println()
	fmt.Println(result.Answer)
	fmt.Println()

	if len(result.CitedChunks) > 0 {
		log.Info(fmt.Sprintf("引用块数: %d", len(result.CitedChunks)))
	}
	if result.HallucinationScore >= 0 {
		log.Info(fmt.Sprintf("幻觉分数: %.2f", result.HallucinationScore))
	}
	if len(result.RetrievedChunks) > 0 {
		log.Info(fmt.Sprintf("检索块数: %d", len(result.RetrievedChunks)))
	}
}



// findBestCollection 用 dense 快速检索所有集合，返回平均分最高的集合名。
func (app *application) findBestCollection(queryText string) (string, error) {
	allCols, err := app.vectorStore.ListCollections()
	if err != nil {
		return "", err
	}
	if len(allCols) == 0 {
		return "", nil
	}

	prefix := app.cfg.VectorStore.CollectionPrefix
	bestCollection := ""
	bestScore := float32(-1)

	for _, col := range allCols {
		shortName := col
		if strings.HasPrefix(col, prefix) {
			shortName = col[len(prefix):]
		}
		quickResult, err := app.denseRetriever.Retrieve(queryText, shortName)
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
		if avg > bestScore {
			bestScore = avg
			bestCollection = shortName
		}
	}

	if bestCollection != "" {
		log.Dim(fmt.Sprintf("最佳集合: %s (快速检索均分: %.3f)", bestCollection, bestScore))
	}
	return bestCollection, nil
}
// showCollections 列出所有集合。
func (app *application) showCollections() {
	collections, err := app.vectorStore.ListCollections()
	if err != nil {
		log.Error(fmt.Sprintf("获取集合列表失败: %v", err))
		return
	}
	log.Step(fmt.Sprintf("集合列表 (%d):", len(collections)))
	for _, c := range collections {
		log.Dim(fmt.Sprintf("  - %s", c))
	}
}

// switchCollection 切换当前集合。
func (app *application) switchCollection(target string) {
	prefix := app.cfg.VectorStore.CollectionPrefix
	fullName := target
	if !strings.HasPrefix(target, prefix) {
		fullName = prefix + target
	}
	cols, err := app.vectorStore.ListCollections()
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
		app.collection = target
		log.Step(fmt.Sprintf("切换到集合: %s", target))
	} else {
		log.Warn(fmt.Sprintf("集合不存在: %s", fullName))
		log.Dim(fmt.Sprintf("可用集合: %v", cols))
	}
}
// indexDocument 索引文档。
func (app *application) indexDocument(filePath string) {
	if _, err := os.Stat(filePath); os.IsNotExist(err) {
		log.Error(fmt.Sprintf("文件不存在: %s", filePath))
		return
	}

	log.Info(fmt.Sprintf("索引文档: %s", filePath))
	if err := app.ragPipeline.IndexDocument(filePath); err != nil {
		log.Error(fmt.Sprintf("索引文档失败: %v", err))
		return
	}
	app.collection = app.ragPipeline.ToCollectionName(filePath)
	log.Info(fmt.Sprintf("当前集合: %s", app.collection))
}

// runEvaluation 运行评测。
func (app *application) runEvaluation() {
	strat := app.strategies[app.currentStrategy]
	log.Info(fmt.Sprintf("运行评测 (策略: %s)...", strat.GetName()))
	_, err := app.evaluator.Evaluate(strat.GetName(), func(col, q string) (*generator.GenerationResult, error) {
		return strat.Execute(q, col)
	})
	if err != nil {
		log.Error(fmt.Sprintf("评测失败: %v", err))
		return
	}
	log.Info("评测完成")
}

// runCompare 对比所有策略。
func (app *application) runCompare() {
	strategyNames := []string{"naive", "advanced", "self_rag", "crag", "adaptive"}

	log.Header("策略对比评测")

	type compareEntry struct {
		Name string
		HitRate        float64
		Faithfulness   float64
		Relevancy      float64
	}

	var entries []compareEntry

	for _, name := range strategyNames {
		strat, ok := app.strategies[name]
		if !ok {
			continue
		}
		log.Step(fmt.Sprintf("=== %s ===", name))
		report, err := app.evaluator.Evaluate(strat.GetName(), func(col, q string) (*generator.GenerationResult, error) {
			return strat.Execute(q, col)
		})
		if err != nil {
			log.Error(fmt.Sprintf("策略 %s 评测失败: %v", name, err))
			continue
		}
		log.Blank()

		entries = append(entries, compareEntry{
			Name:         name,
			HitRate:      report.Metrics["hitRate"],
			Faithfulness: report.Metrics["faithfulness"],
			Relevancy:    report.Metrics["answerRelevancy"],
		})
	}

	// 汇总对比表
	log.Header("策略对比汇总")
	fmt.Println()
	fmt.Printf("%-12s %-12s %-14s %-14s\n", "策略", "HitRate", "Faithfulness", "Relevancy")
	fmt.Println("-------------------------------------------------------")
	for _, e := range entries {
		fmt.Printf("%-12s %-12.2f %-14.2f %-14.2f\n", e.Name, e.HitRate, e.Faithfulness, e.Relevancy)
	}
	fmt.Println()
	log.Header("对比评测完成")
}

func truncateStr(s string, maxLen int) string {
	runes := []rune(s)
	if len(runes) <= maxLen {
		return s
	}
	return string(runes[:maxLen]) + "..."
}
