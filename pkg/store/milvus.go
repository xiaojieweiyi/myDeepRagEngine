// Package store — 此文件实现基于 Milvus Go SDK (v2) 的向量存储。
// 通过 gRPC 协议连接 Milvus，兼容 v2.3.x 及以上版本。
// 使用 COSINE 余弦相似度作为度量方式。
package store

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"time"

	"github.com/milvus-io/milvus-sdk-go/v2/client"
	"github.com/milvus-io/milvus-sdk-go/v2/entity"

	"github.com/deeprag/engine/pkg/config"
	"github.com/deeprag/engine/pkg/log"
)

// MilvusVectorStore 基于 Milvus Go SDK 的向量存储实现。
//
// 集合 Schema（对齐 Java 版本）:
//   - chunk_id  (VarChar, 主键, 最大128, 手动指定)
//   - content   (VarChar, 最大65535)
//   - embedding (FloatVector, 维度由参数指定)
//   - metadata  (JSON)
//
// 索引：AUTOINDEX + COSINE 度量
type MilvusVectorStore struct {
	milvusClient     client.Client
	collectionPrefix string
}

// NewMilvusVectorStore 创建 Milvus 向量存储实例
func NewMilvusVectorStore(cfg config.VectorStoreConfig) *MilvusVectorStore {
	addr := fmt.Sprintf("%s:%d", cfg.Host, cfg.Port)

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	c, err := client.NewClient(ctx, client.Config{
		Address: addr,
	})
	if err != nil {
		log.Error(fmt.Sprintf("连接 Milvus 失败: %v", err))
		return &MilvusVectorStore{collectionPrefix: cfg.CollectionPrefix}
	}

	// 验证连接
	if _, err := c.ListCollections(ctx); err != nil {
		log.Warn(fmt.Sprintf("Milvus 连接验证失败: %v", err))
	}

	log.Info(fmt.Sprintf("Milvus 向量存储已连接: %s", addr))

	return &MilvusVectorStore{
		milvusClient:     c,
		collectionPrefix: cfg.CollectionPrefix,
	}
}

// CreateCollection 创建 Milvus 集合（已存在则跳过）
func (s *MilvusVectorStore) CreateCollection(name string, dimension int) error {
	if s.milvusClient == nil {
		return fmt.Errorf("Milvus 客户端未初始化")
	}

	fullName := s.collectionPrefix + name
	ctx := context.Background()

	// 检查集合是否已存在
	exists, err := s.milvusClient.HasCollection(ctx, fullName)
	if err != nil {
		return fmt.Errorf("检查集合存在性失败: %w", err)
	}
	if exists {
		log.Step(fmt.Sprintf("集合已存在，跳过创建: %s", fullName))
		// 确保已加载到内存（Milvus v2.3.x 要求加载后才能搜索）
		s.milvusClient.LoadCollection(ctx, fullName, false)
		return nil
	}

	// 构建 Schema（对齐 Java 版本：chunk_id 主键、content、embedding、metadata）
	schema := entity.NewSchema().WithName(fullName).WithAutoID(false).
		WithField(entity.NewField().
			WithName("chunk_id").
			WithDataType(entity.FieldTypeVarChar).
			WithMaxLength(128).
			WithIsPrimaryKey(true).
			WithIsAutoID(false)).
		WithField(entity.NewField().
			WithName("content").
			WithDataType(entity.FieldTypeVarChar).
			WithMaxLength(65535)).
		WithField(entity.NewField().
			WithName("embedding").
			WithDataType(entity.FieldTypeFloatVector).
			WithDim(int64(dimension))).
		WithField(entity.NewField().
			WithName("metadata").
			WithDataType(entity.FieldTypeJSON))

	// 创建集合
	if err := s.milvusClient.CreateCollection(ctx, schema, 1); err != nil {
		return fmt.Errorf("创建集合失败: %w", err)
	}

	// 创建索引：AUTOINDEX + COSINE
	idx := entity.NewGenericIndex("embedding_idx", entity.AUTOINDEX, map[string]string{
		"metric_type": string(entity.COSINE),
	})
	if err := s.milvusClient.CreateIndex(ctx, fullName, "embedding", idx, false); err != nil {
		return fmt.Errorf("创建索引失败: %w", err)
	}

	// 加载集合到内存
	if err := s.milvusClient.LoadCollection(ctx, fullName, false); err != nil {
		return fmt.Errorf("加载集合失败: %w", err)
	}

	log.Info(fmt.Sprintf("集合创建成功: %s (维度=%d)", fullName, dimension))
	return nil
}

// Upsert 插入向量数据
func (s *MilvusVectorStore) Upsert(collection string, data []*ChunkEmbedding) error {
	if len(data) == 0 {
		log.Warn("upsert 数据为空，跳过")
		return nil
	}
	if s.milvusClient == nil {
		return fmt.Errorf("Milvus 客户端未初始化")
	}

	fullName := s.collectionPrefix + collection
	ctx := context.Background()

	// 构建列数据
	chunkIDs := make([]string, len(data))
	contents := make([]string, len(data))
	embeddings := make([][]float32, len(data))
	metadatas := make([][]byte, len(data))

	for i, ce := range data {
		chunkIDs[i] = ce.ChunkID
		contents[i] = ce.Content
		embeddings[i] = ce.Embedding
		if ce.Metadata != nil {
			metadatas[i], _ = json.Marshal(ce.Metadata)
		} else {
			metadatas[i], _ = json.Marshal(map[string]interface{}{})
		}
	}

	// 获取 dimension
	dimension := 0
	if len(embeddings) > 0 {
		dimension = len(embeddings[0])
	}

	_, err := s.milvusClient.Insert(ctx, fullName, "",
		entity.NewColumnVarChar("chunk_id", chunkIDs),
		entity.NewColumnVarChar("content", contents),
		entity.NewColumnFloatVector("embedding", dimension, embeddings),
		entity.NewColumnJSONBytes("metadata", metadatas),
	)
	if err != nil {
		return fmt.Errorf("upsert 失败: %w", err)
	}

	log.Step(fmt.Sprintf("Upsert 完成: %s (数量=%d)", fullName, len(data)))
	return nil
}

// SearchDense 执行向量相似度搜索
func (s *MilvusVectorStore) SearchDense(collection string, queryVector []float32, topK int, threshold float32) ([]*SearchResult, error) {
	if s.milvusClient == nil {
		return nil, fmt.Errorf("Milvus 客户端未初始化")
	}

	fullName := s.collectionPrefix + collection
	ctx := context.Background()

	// 搜索参数
	sp, _ := entity.NewIndexAUTOINDEXSearchParam(10)

	results, err := s.milvusClient.Search(ctx, fullName, []string{}, "",
		[]string{"chunk_id", "content", "metadata"},
		[]entity.Vector{entity.FloatVector(queryVector)},
		"embedding", entity.COSINE, topK, sp)
	if err != nil {
		return nil, fmt.Errorf("向量搜索失败: %w", err)
	}

	if len(results) == 0 {
		return nil, nil
	}

	// 获取列引用
	result := results[0]

	var chunkIDCol *entity.ColumnVarChar
	if col := findColumn(result.Fields, "chunk_id"); col != nil {
		if vc, ok := col.(*entity.ColumnVarChar); ok {
			chunkIDCol = vc
		}
	}

	var contentCol *entity.ColumnVarChar
	if col := findColumn(result.Fields, "content"); col != nil {
		if vc, ok := col.(*entity.ColumnVarChar); ok {
			contentCol = vc
		}
	}

	var metaCol *entity.ColumnJSONBytes
	if col := findColumn(result.Fields, "metadata"); col != nil {
		if mc, ok := col.(*entity.ColumnJSONBytes); ok {
			metaCol = mc
		}
	}

	var searchResults []*SearchResult
	for i := 0; i < result.ResultCount; i++ {
		score := float32(0)
		if i < len(result.Scores) {
			score = float32(result.Scores[i])
		}
		if score < threshold {
			continue
		}

		chunkID := ""
		if chunkIDCol != nil {
			if values := chunkIDCol.Data(); i < len(values) {
				chunkID = values[i]
			}
		}

		content := ""
		if contentCol != nil {
			if values := contentCol.Data(); i < len(values) {
				content = values[i]
			}
		}

		metadata := make(map[string]interface{})
		if metaCol != nil {
			if values := metaCol.Data(); i < len(values) {
				json.Unmarshal(values[i], &metadata)
			}
		}

		searchResults = append(searchResults, &SearchResult{
			ChunkID:  chunkID,
			Content:  content,
			Score:    score,
			Metadata: metadata,
		})
	}

	log.Step(fmt.Sprintf("向量检索完成: %s (返回=%d, topK=%d)", fullName, len(searchResults), topK))
	return searchResults, nil
}

// DeleteBySource 根据来源文件删除向量数据
func (s *MilvusVectorStore) DeleteBySource(collection, source string) error {
	if s.milvusClient == nil {
		return fmt.Errorf("Milvus 客户端未初始化")
	}

	fullName := s.collectionPrefix + collection
	ctx := context.Background()

	expr := fmt.Sprintf(`metadata["source"] == "%s"`, source)
	if err := s.milvusClient.Delete(ctx, fullName, "", expr); err != nil {
		return fmt.Errorf("按来源删除失败: %w", err)
	}

	log.Step(fmt.Sprintf("按来源删除完成: %s (source=%s)", fullName, source))
	return nil
}

// DropCollection 删除集合
func (s *MilvusVectorStore) DropCollection(name string) error {
	if s.milvusClient == nil {
		return fmt.Errorf("Milvus 客户端未初始化")
	}

	fullName := s.collectionPrefix + name
	ctx := context.Background()

	if err := s.milvusClient.DropCollection(ctx, fullName); err != nil {
		return fmt.Errorf("删除集合失败: %w", err)
	}

	log.Info(fmt.Sprintf("集合已删除: %s", fullName))
	return nil
}

// ListCollections 列出所有集合（过滤出带前缀的集合）
func (s *MilvusVectorStore) ListCollections() ([]string, error) {
	if s.milvusClient == nil {
		return nil, fmt.Errorf("Milvus 客户端未初始化")
	}

	ctx := context.Background()
	collections, err := s.milvusClient.ListCollections(ctx)
	if err != nil {
		return nil, fmt.Errorf("获取集合列表失败: %w", err)
	}

	var result []string
	for _, c := range collections {
		if strings.HasPrefix(c.Name, s.collectionPrefix) {
			result = append(result, c.Name)
		}
	}

	return result, nil
}

// findColumn 从 ResultSet 中按名称查找列
func findColumn(fields []entity.Column, name string) entity.Column {
	for _, col := range fields {
		if col.Name() == name {
			return col
		}
	}
	return nil
}

// 确保接口实现（编译期检查）
var _ VectorStore = (*MilvusVectorStore)(nil)
