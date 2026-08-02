// Package config 管理 DeepRAG 引擎的全局配置。
// 支持从 YAML 文件加载配置，并提供 ApplyDefaults 为未设置的项填充默认值。
// 配置结构体按组件划分：Llm、Embedding、VectorStore、Chunker、Retriever 等。
package config

import (
	"fmt"
	"os"

	"gopkg.in/yaml.v3"
)

// DeepRagConfig DeepRAG 引擎全局配置
type DeepRagConfig struct {
	Llm         LlmConfig         `yaml:"llm"`
	Embedding   EmbeddingConfig   `yaml:"embedding"`
	VectorStore VectorStoreConfig `yaml:"vectorStore"`
	Chunker     ChunkerConfig     `yaml:"chunker"`
	Retriever   RetrieverConfig   `yaml:"retriever"`
	QueryEngine QueryEngineConfig `yaml:"queryEngine"`
	Reranker    RerankerConfig    `yaml:"reranker"`
	Generator   GeneratorConfig   `yaml:"generator"`
	Strategy    StrategyConfig    `yaml:"strategy"`
	Evaluation  EvaluationConfig  `yaml:"evaluation"`
}

// LlmConfig 大语言模型配置（OpenAI 兼容接口）
type LlmConfig struct {
	BaseUrl string `yaml:"baseUrl"`
	ApiKey  string `yaml:"apiKey"`
	Model   string `yaml:"model"`
	Timeout int    `yaml:"timeout"` // 秒
}

// EmbeddingConfig Embedding 模型配置（Ollama）
type EmbeddingConfig struct {
	BaseUrl   string `yaml:"baseUrl"`
	Model     string `yaml:"model"`
	Dimension int    `yaml:"dimension"`
	Timeout   int    `yaml:"timeout"` // 秒
}

// VectorStoreConfig 向量数据库配置
type VectorStoreConfig struct {
	Host            string `yaml:"host"`
	Port            int    `yaml:"port"`
	CollectionPrefix string `yaml:"collectionPrefix"`
}

// ChunkerConfig 文本分块配置
type ChunkerConfig struct {
	Strategy     string `yaml:"strategy"` // fixed_size, recursive, semantic, parent_child, structure
	MaxSize      int    `yaml:"maxSize"`
	Overlap      int    `yaml:"overlap"`
	ChildSize    int    `yaml:"childSize"`
	ChildOverlap int    `yaml:"childOverlap"`
}

// RetrieverConfig 检索器配置
type RetrieverConfig struct {
	Strategy       string  `yaml:"strategy"` // dense, hybrid
	TopK           int     `yaml:"topK"`
	FinalTopK      int     `yaml:"finalTopK"`
	ScoreThreshold float32 `yaml:"scoreThreshold"`
	DenseWeight    float64 `yaml:"denseWeight"`
	SparseWeight   float64 `yaml:"sparseWeight"`
	DynamicWeight  bool    `yaml:"dynamicWeight"`
	RRFK           int     `yaml:"rrfK"`
}

// QueryEngineConfig 查询引擎配置
type QueryEngineConfig struct {
	Enabled            bool `yaml:"enabled"`
	EnableRewrite      bool `yaml:"enableRewrite"`
	EnableHyDE         bool `yaml:"enableHyDE"`
	EnableMultiQuery   bool `yaml:"enableMultiQuery"`
	EnableDecomposition bool `yaml:"enableDecomposition"`
}

// RerankerConfig 重排序器配置
type RerankerConfig struct {
	Enabled  bool   `yaml:"enabled"`
	Strategy string `yaml:"strategy"` // bge: 使用 BGE 交叉编码器（需 Ollama /api/rerank）, llm: 使用 LLM 打分
	BaseUrl  string `yaml:"baseUrl"`
	Model    string `yaml:"model"`
	Timeout  int    `yaml:"timeout"`
}

// GeneratorConfig 生成器配置
type GeneratorConfig struct {
	EnableCitation               bool    `yaml:"enableCitation"`
	EnableHallucinationDetection bool    `yaml:"enableHallucinationDetection"`
	ContextCompressionThreshold  float32 `yaml:"contextCompressionThreshold"`
	MaxContextTokens             int     `yaml:"maxContextTokens"`
}

// StrategyConfig 策略配置
type StrategyConfig struct {
	Default  string          `yaml:"default"`
	SelfRAG  SelfRAGConfig   `yaml:"selfRAG"`
	CRAG     CRAGConfig      `yaml:"crag"`
	Adaptive AdaptiveConfig  `yaml:"adaptive"`
	Agentic  AgenticConfig   `yaml:"agentic"`
}

// SelfRAGConfig Self-RAG 策略配置
type SelfRAGConfig struct {
	MaxRetries int `yaml:"maxRetries"`
}

// CRAGConfig CRAG 策略配置
type CRAGConfig struct {
	HighThreshold   float64 `yaml:"highThreshold"`
	MediumThreshold float64 `yaml:"mediumThreshold"`
}

// AdaptiveConfig 自适应策略配置
type AdaptiveConfig struct {
	DefaultComplexity string `yaml:"defaultComplexity"`
}

// AgenticConfig Agentic RAG 策略配置
type AgenticConfig struct {
	MaxIterations int `yaml:"maxIterations"`
}

// EvaluationConfig 评测配置
type EvaluationConfig struct {
	DatasetPath string `yaml:"datasetPath"`
	ReportPath  string `yaml:"reportPath"`
}

// ApplyDefaults 为未设置的配置项填充默认值
func (c *DeepRagConfig) ApplyDefaults() {
	if c.Llm.BaseUrl == "" {
		c.Llm.BaseUrl = "http://localhost:11434/v1"
	}
	if c.Llm.Model == "" {
		c.Llm.Model = "qwen2.5"
	}
	if c.Llm.Timeout == 0 {
		c.Llm.Timeout = 60
	}

	if c.Embedding.BaseUrl == "" {
		c.Embedding.BaseUrl = "http://localhost:11434"
	}
	if c.Embedding.Model == "" {
		c.Embedding.Model = "nomic-embed-text"
	}
	if c.Embedding.Dimension == 0 {
		c.Embedding.Dimension = 768
	}
	if c.Embedding.Timeout == 0 {
		c.Embedding.Timeout = 30
	}

	if c.VectorStore.Host == "" {
		c.VectorStore.Host = "localhost"
	}
	if c.VectorStore.Port == 0 {
		c.VectorStore.Port = 19530
	}
	if c.VectorStore.CollectionPrefix == "" {
		c.VectorStore.CollectionPrefix = "deeprag_"
	}

	if c.Chunker.Strategy == "" {
		c.Chunker.Strategy = "fixed_size"
	}
	if c.Chunker.MaxSize == 0 {
		c.Chunker.MaxSize = 500
	}
	if c.Chunker.Overlap == 0 {
		c.Chunker.Overlap = 50
	}
	if c.Chunker.ChildSize == 0 {
		c.Chunker.ChildSize = 128
	}
	if c.Chunker.ChildOverlap == 0 {
		c.Chunker.ChildOverlap = 30
	}

	if c.Retriever.TopK == 0 {
		c.Retriever.TopK = 5
	}
	if c.Retriever.FinalTopK == 0 {
		c.Retriever.FinalTopK = 5
	}
	if c.Retriever.ScoreThreshold == 0 {
		c.Retriever.ScoreThreshold = 0.5
	}
	if c.Retriever.Strategy == "" {
		c.Retriever.Strategy = "dense"
	}
	if c.Retriever.DenseWeight == 0 && c.Retriever.SparseWeight == 0 {
		c.Retriever.DenseWeight = 0.5
		c.Retriever.SparseWeight = 0.5
	}
	if c.Retriever.RRFK == 0 {
		c.Retriever.RRFK = 60
	}

	if c.Reranker.Strategy == "" {
		c.Reranker.Strategy = "llm"
	}
	if c.Reranker.BaseUrl == "" {
		c.Reranker.BaseUrl = "http://localhost:11434"
	}
	if c.Reranker.Model == "" {
		c.Reranker.Model = "qwen2.5"
	}
	if c.Reranker.Timeout == 0 {
		c.Reranker.Timeout = 60
	}

	if c.Generator.ContextCompressionThreshold == 0 {
		c.Generator.ContextCompressionThreshold = 0.3
	}
	if c.Generator.MaxContextTokens == 0 {
		c.Generator.MaxContextTokens = 3000
	}

	if c.Evaluation.DatasetPath == "" {
		c.Evaluation.DatasetPath = "evaluation/eval_set.json"
	}
	if c.Evaluation.ReportPath == "" {
		c.Evaluation.ReportPath = "evaluation/reports"
	}

	// Stage 3 默认值
	if c.Strategy.Default == "" {
		c.Strategy.Default = "adaptive"
	}
	if c.Strategy.SelfRAG.MaxRetries == 0 {
		c.Strategy.SelfRAG.MaxRetries = 2
	}
	if c.Strategy.CRAG.HighThreshold == 0 {
		c.Strategy.CRAG.HighThreshold = 0.7
	}
	if c.Strategy.CRAG.MediumThreshold == 0 {
		c.Strategy.CRAG.MediumThreshold = 0.4
	}
	}


// Load 从 YAML 文件加载配置
func Load(path string) (*DeepRagConfig, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("读取配置文件失败: %w", err)
	}

	var cfg DeepRagConfig
	if err := yaml.Unmarshal(data, &cfg); err != nil {
		return nil, fmt.Errorf("解析配置文件失败: %w", err)
	}

	// 填充默认值
	cfg.ApplyDefaults()

	return &cfg, nil
}
