"""
Embedding 封装层
在 LLMClient 的 embed() 基础上，增加：
  1. 缓存机制：同一个文本不重复调用 API
  2. 分批处理：大量文本自动拆成小批次
  3. 进度显示：处理大量菜谱时能看到进度
"""

import json
from typing import List, Dict, Optional
from pathlib import Path
from src.utils.logger import logger
from src.llm.client import LLMClient


class EmbeddingService:
    """
    Embedding 服务

    为什么要这层封装？直接调用 LLMClient.embed() 不行吗？

    问题1：1000个菜谱分块，每个都调一次 API，太慢
          → 用 embed_batch() 批量处理，但 API 有单次最大条数限制
          → 这个类自动拆成小批次（比如每批20条）

    问题2：初始化时向量化了一遍，重启后又得重新向量化
          → 向量存在 ChromaDB 里，启动时不需要重新向量化
          → 但如果有新菜谱加入，需要增量向量化
          → 用缓存避免重复向量化已处理过的文本

    问题3：用户问"红烧肉怎么做"，要把问题转成向量去检索
          → 这个类封装了单条文本的向量化，用起来更方便
    """

    def __init__(self, llm_client: LLMClient):
        self._client = llm_client
        self.dimension = llm_client.embedding_config.dimension
        self._cache: Dict[str, List[float]] = {}

        # 磁盘缓存路径
        self._cache_file = Path(__file__).resolve().parent.parent.parent / "data" / "embedding_cache.json"
        self._load_cache()

        logger.info(f"Embedding 服务初始化完成 (维度={self.dimension}, 缓存={len(self._cache)} 条)")

    # ================================================================
    # 单条文本向量化（带缓存）
    # ================================================================

    def embed_text(self, text: str) -> List[float]:
        """
        把单条文本转成向量，带缓存

        流程：
        1. 先查缓存，如果已经向量化过，直接返回
        2. 缓存没有，调 API 向量化，然后存入缓存
        3. 返回向量

        参数:
            text: 要向量化的文本

        返回:
            2560 维的向量

        示例:
            service = EmbeddingService(client)
            vec = service.embed_text("红烧肉焯水步骤")
            print(len(vec))  # → 2560
        """
        # 第一步：检查缓存
        if text in self._cache:
            logger.debug(f"向量缓存命中: {text[:30]}...")
            return self._cache[text]

        # 第二步：缓存未命中，调用 API
        vector = self._client.embed(text)

        # 第三步：存入缓存
        self._cache[text] = vector

        return vector

    # ================================================================
    # 批量文本向量化（分批处理）
    # ================================================================

    def embed_texts(
        self,
        texts: List[str],
        batch_size: int = 20,
        show_progress: bool = True,
    ) -> List[List[float]]:
        """
        批量向量化多条文本，自动分批处理

        为什么需要分批？
        火山引擎 Embedding API 对单次请求的文本数量有上限
        比如一次最多传 20 条，我们有 500 条就得分 25 批

        参数:
            texts: 要向量化的文本列表
            batch_size: 每批处理的文本数量（默认20条）
            show_progress: 是否显示进度日志

        返回:
            向量列表的列表，顺序和输入一致

        示例:
            service = EmbeddingService(client)
            texts = ["红烧肉", "宫保鸡丁", "麻婆豆腐", ...]  # 100条
            vectors = service.embed_texts(texts, batch_size=20)
            print(len(vectors))     # → 100
            print(len(vectors[0]))  # → 2560
        """
        total = len(texts)
        all_vectors = [None] * total
        cache_hits = 0

        # 第一步：从缓存中捞取已向量化的文本
        uncached_indices = []
        uncached_texts = []
        for idx, text in enumerate(texts):
            if text in self._cache:
                all_vectors[idx] = self._cache[text]
                cache_hits += 1
            else:
                uncached_indices.append(idx)
                uncached_texts.append(text)

        if not uncached_texts:
            logger.info(f"全部命中缓存: {total} 条文本")
            return all_vectors

        # 第二步：只对未缓存的文本调 API
        for i in range(0, len(uncached_texts), batch_size):
            batch = uncached_texts[i:i + batch_size]

            if show_progress:
                logger.info(
                    f"向量化进度: {min(i + batch_size, len(uncached_texts))}/{len(uncached_texts)} "
                    f"(跳过 {cache_hits} 条缓存)"
                )

            vectors = self._client.embed_batch(batch)

            for text, vec in zip(batch, vectors):
                self._cache[text] = vec

            for j, vec in enumerate(vectors):
                all_vectors[uncached_indices[i + j]] = vec

            self._save_cache()

        logger.info(f"批量向量化完成: {total} 条, API调用 {len(uncached_texts)} 条, 缓存命中 {cache_hits} 条")
        return all_vectors

    # ================================================================
    # 缓存管理
    # ================================================================

    def _save_cache(self):
        """保存缓存到磁盘"""
        try:
            self._cache_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self._cache_file, "w", encoding="utf-8") as f:
                json.dump(self._cache, f, ensure_ascii=False)
        except Exception as e:
            logger.warning(f"保存缓存失败: {e}")

    def _load_cache(self):
        """从磁盘加载缓存"""
        try:
            if self._cache_file.exists():
                with open(self._cache_file, "r", encoding="utf-8") as f:
                    self._cache = json.load(f)
                logger.info(f"从磁盘加载缓存: {len(self._cache)} 条")
        except Exception as e:
            logger.warning(f"加载缓存失败: {e}")
            self._cache = {}

    def clear_cache(self):
        """清空向量缓存"""
        count = len(self._cache)
        self._cache.clear()
        self._save_cache()
        logger.info(f"向量缓存已清空 ({count} 条)")

    def get_cache_size(self) -> int:
        """获取缓存中的条目数"""
        return len(self._cache)