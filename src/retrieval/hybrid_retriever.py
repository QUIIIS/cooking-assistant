# ================================================================
# 文件名: hybrid_retriever.py
# 功能: 混合检索器，融合向量检索（语义相似）和 BM25 检索（关键词匹配），
#       使用 RRF（Reciprocal Rank Fusion）算法合并排序，取长补短。
# ================================================================

"""
混合检索器

融合向量检索和 BM25 关键词检索，通过 RRF 算法合并排序结果。
为什么需要混合检索？
  - 向量检索：擅长语义匹配。"怎么做好吃" → 能匹配到"烹饪技巧"相关
  - BM25 检索：擅长精确匹配。"鸡蛋 番茄" → 精确命中含这两个词的文档
  - 混合检索 = 两者互补，召回率更高
"""

from typing import List, Dict, Optional, Any
from src.utils.logger import logger
from src.database.vector_store import VectorStore
from src.database.embeddings import EmbeddingService
from src.retrieval.keyword_search import BM25Retriever
from src.database.inverted_index import InvertedIndex


class HybridRetriever:
    """
    混合检索器

    检索流程：
      用户Query → 同时走三条路 →
        a) 向量检索（语义匹配）
        b) BM25 检索（关键词匹配）
        c) 倒排索引检索（食材精确匹配）
      → RRF 合并排序 → 返回 Top-K
    """

    def __init__(
        self,
        vector_store: VectorStore,
        embedding_service: EmbeddingService,
        bm25_retriever: BM25Retriever,
        inverted_index: Optional[InvertedIndex] = None,
    ):
        self.vector_store = vector_store
        self.embedding_service = embedding_service
        self.bm25 = bm25_retriever
        self.inverted_index = inverted_index

        # 权重配置
        self.vector_weight = 0.4
        self.bm25_weight = 0.35
        self.inverted_weight = 0.25

        # RRF 参数
        self.rrf_k = 60  # RRF 平滑常数

    # ================================================================
    # 主检索接口
    # ================================================================

    def search(
        self,
        query: str,
        top_k: int = 10,
        ingredients: Optional[List[str]] = None,
        metadata_filter: Optional[Dict[str, Any]] = None,
        use_inverted: bool = True,
        candidate_multiplier: int = 3,
    ) -> List[Dict]:
        """
        混合检索

        Args:
            query: 用户查询
            top_k: 最终返回数量
            ingredients: 用户指定的食材列表（用于倒排索引检索）
            metadata_filter: 元数据过滤，如 {"category": "肉类"}
            use_inverted: 是否启用倒排索引检索
            candidate_multiplier: 候选池倍数（每路检索 top_k * multiplier）

        Returns:
            排序后的检索结果列表
        """
        if not query or not query.strip():
            return []

        candidate_count = top_k * candidate_multiplier

        # 第一步：多路召回
        vector_results = self._vector_search(query, candidate_count, metadata_filter)
        bm25_results = self._bm25_search(query, candidate_count)
        inverted_results = []
        if use_inverted and self.inverted_index and ingredients:
            inverted_results = self._inverted_search(query, candidate_count, ingredients)

        logger.debug(
            f"多路召回: 向量={len(vector_results)}, "
            f"BM25={len(bm25_results)}, "
            f"倒排={len(inverted_results)}"
        )

        # 第二步：RRF 融合排序
        merged = self._rrf_merge(
            vector_results,
            bm25_results,
            inverted_results,
            top_k,
        )

        # 第三步：去重（按 recipe_id 去重，保留最高分）
        deduped = self._deduplicate(merged, top_k)

        return deduped

    # ================================================================
    # 多路召回
    # ================================================================

    def _vector_search(self, query: str, top_k: int,
                       metadata_filter: Optional[Dict] = None) -> List[Dict]:
        """向量检索召回"""
        try:
            query_vector = self.embedding_service.embed_text(query)
            results = self.vector_store.search(
                query_vector=query_vector,
                top_k=top_k,
                metadata_filter=metadata_filter,
            )
            for r in results:
                r["retrieval_method"] = "vector"
            return results
        except Exception as e:
            logger.error(f"向量检索失败: {e}")
            return []

    def _bm25_search(self, query: str, top_k: int) -> List[Dict]:
        """BM25 检索召回"""
        try:
            return self.bm25.search(query, top_k=top_k)
        except Exception as e:
            logger.error(f"BM25 检索失败: {e}")
            return []

    def _inverted_search(self, query: str, top_k: int,
                         ingredients: List[str]) -> List[Dict]:
        """倒排索引检索召回"""
        try:
            results = self.inverted_index.search(
                ingredients=ingredients,
                mode="intersection",
                top_k=top_k,
            )
            # 转换为统一格式
            formatted = []
            for r in results:
                formatted.append({
                    "id": r["id"],
                    "text": r["name"],
                    "score": r["match_rate"],
                    "metadata": {
                        "recipe_name": r["name"],
                        "matched_ingredients": r["matched_ingredients"],
                    },
                    "retrieval_method": "inverted",
                })
            return formatted
        except Exception as e:
            logger.error(f"倒排检索失败: {e}")
            return []

    # ================================================================
    # RRF 融合算法
    # ================================================================

    def _rrf_merge(
        self,
        vector_results: List[Dict],
        bm25_results: List[Dict],
        inverted_results: List[Dict],
        top_k: int,
    ) -> List[Dict]:
        """
        Reciprocal Rank Fusion 融合

        公式：RRF_score(d) = Σ 1 / (k + rank_i(d))
        其中 rank_i(d) 是文档 d 在第 i 个排序列表中的排名

        为什么用 RRF 而不是简单的加权求和？
        因为三路检索的分数范围不同（余弦相似度 0-1，BM25 无上限，match_rate 0-1）
        RRF 只关心排名，不关心分数绝对值，所以可以公平融合
        """
        # 用字典累积每个文档的 RRF 分数
        doc_scores: Dict[str, Dict] = {}  # chunk_id → {score, doc_info}

        # 向量检索结果（权重 0.4）
        for rank, doc in enumerate(vector_results):
            doc_id = doc.get("id", "")
            rrf = self.vector_weight / (self.rrf_k + rank + 1)
            if doc_id not in doc_scores:
                doc_scores[doc_id] = {"score": 0.0, "doc": doc, "sources": []}
            doc_scores[doc_id]["score"] += rrf
            doc_scores[doc_id]["sources"].append("vector")

        # BM25 检索结果（权重 0.35）
        for rank, doc in enumerate(bm25_results):
            doc_id = doc.get("id", "")
            rrf = self.bm25_weight / (self.rrf_k + rank + 1)
            if doc_id not in doc_scores:
                doc_scores[doc_id] = {"score": 0.0, "doc": doc, "sources": []}
            doc_scores[doc_id]["score"] += rrf
            doc_scores[doc_id]["sources"].append("bm25")

        # 倒排索引结果（权重 0.25）
        for rank, doc in enumerate(inverted_results):
            doc_id = doc.get("id", "")
            rrf = self.inverted_weight / (self.rrf_k + rank + 1)
            if doc_id not in doc_scores:
                doc_scores[doc_id] = {"score": 0.0, "doc": doc, "sources": []}
            doc_scores[doc_id]["score"] += rrf
            doc_scores[doc_id]["sources"].append("inverted")

        # 按 RRF 分数排序
        sorted_items = sorted(doc_scores.items(), key=lambda x: x[1]["score"], reverse=True)

        # 组装结果
        results = []
        for doc_id, info in sorted_items[:top_k * 2]:
            doc = info["doc"]
            doc["rrf_score"] = round(info["score"], 6)
            doc["matched_by"] = list(set(info["sources"]))
            results.append(doc)

        return results

    # ================================================================
    # 去重
    # ================================================================

    def _deduplicate(self, results: List[Dict], top_k: int) -> List[Dict]:
        """
        按 recipe_id 去重，保留每个菜谱中分数最高的分块

        为什么需要去重？
        一个菜谱会被拆成多个分块（overview、step1、step2...），
        检索时可能命中同一个菜谱的多个分块，去重保证结果多样性。
        """
        seen_recipes = {}
        deduped = []

        for doc in results:
            metadata = doc.get("metadata", {})
            recipe_id = metadata.get("recipe_id", "")

            if not recipe_id:
                # 没有 recipe_id，直接保留
                deduped.append(doc)
                continue

            if recipe_id not in seen_recipes:
                seen_recipes[recipe_id] = doc
                deduped.append(doc)
            else:
                # 保留分数更高的
                if doc.get("rrf_score", 0) > seen_recipes[recipe_id].get("rrf_score", 0):
                    idx = next((i for i, d in enumerate(deduped)
                                if d.get("metadata", {}).get("recipe_id") == recipe_id), None)
                    if idx is not None:
                        deduped[idx] = doc
                        seen_recipes[recipe_id] = doc

        return deduped[:top_k]

    # ================================================================
    # 带食材增强的检索
    # ================================================================

    def search_with_ingredients(
        self,
        query: str,
        ingredients: List[str],
        top_k: int = 10,
        metadata_filter: Optional[Dict] = None,
    ) -> List[Dict]:
        """
        带食材增强的混合检索

        Args:
            query: 用户查询（如 "我能做什么菜"）
            ingredients: 食材列表（如 ["鸡蛋", "番茄"]）
            top_k: 返回数量
            metadata_filter: 元数据过滤
        """
        return self.search(
            query=query,
            top_k=top_k,
            ingredients=ingredients,
            metadata_filter=metadata_filter,
            use_inverted=True,
        )

    # ================================================================
    # 配置接口
    # ================================================================

    def set_weights(self, vector: float, bm25: float, inverted: float) -> None:
        """设置三路检索权重（总和应为 1.0）"""
        total = vector + bm25 + inverted
        self.vector_weight = vector / total
        self.bm25_weight = bm25 / total
        self.inverted_weight = inverted / total
        logger.info(f"检索权重更新: vector={self.vector_weight:.2f}, "
                    f"bm25={self.bm25_weight:.2f}, inverted={self.inverted_weight:.2f}")