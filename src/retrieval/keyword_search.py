"""
BM25 关键词检索器

实现 BM25 算法，对菜谱文本进行关键词匹配检索。
与向量检索互补：向量检索擅长语义相似，BM25 擅长精确关键词匹配。

BM25 公式：
  score(D, Q) = Σ IDF(qi) * (f(qi,D) * (k1+1)) / (f(qi,D) + k1*(1-b+b*|D|/avgdl))
"""

import re
import math
import jieba
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
from src.utils.logger import logger


class BM25Retriever:
    """BM25 关键词检索器"""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self._documents: List[Dict] = []          # 原始文档列表
        self._doc_texts: List[str] = []           # 文档文本
        self._tokenized_docs: List[List[str]] = [] # 分词后的文档
        self._doc_freq: Dict[str, int] = defaultdict(int)  # 词→出现文档数
        self._avgdl: float = 0.0                  # 平均文档长度
        self._idf_cache: Dict[str, float] = {}    # IDF 缓存
        self._built = False

    # ================================================================
    # 构建索引
    # ================================================================

    def build(self, documents: List[Dict]) -> None:
        """
        构建 BM25 索引

        Args:
            documents: 文档列表，每个包含 id, text 等字段
        """
        if not documents:
            logger.warning("BM25 build: 文档列表为空")
            return

        self._documents = documents
        self._doc_texts = [doc.get("text", "") for doc in documents]
        self._tokenized_docs = []
        self._doc_freq.clear()
        self._idf_cache.clear()

        total_length = 0
        for text in self._doc_texts:
            tokens = self._tokenize(text)
            self._tokenized_docs.append(tokens)
            total_length += len(tokens)

            # 统计文档频率（每个词在每个文档中只计一次）
            unique_tokens = set(tokens)
            for token in unique_tokens:
                self._doc_freq[token] += 1

        self._avgdl = total_length / max(len(self._tokenized_docs), 1)
        self._built = True

        logger.info(
            f"BM25 索引构建完成: {len(self._documents)} 文档, "
            f"词汇量={len(self._doc_freq)}, avgdl={self._avgdl:.1f}"
        )

    def _tokenize(self, text: str) -> List[str]:
        """
        中文分词

        使用 jieba 分词，同时保留：
        - 中文词汇（jieba 切分）
        - 英文单词（正则提取）
        - 数字（保留）
        """
        if not text:
            return []

        tokens = []
        # jieba 精确模式分词
        words = jieba.lcut(text)
        for word in words:
            word = word.strip()
            if not word:
                continue
            # 过滤纯标点
            if re.match(r'^[^\w\u4e00-\u9fff]+$', word):
                continue
            tokens.append(word.lower())

        return tokens

    # ================================================================
    # 检索
    # ================================================================

    def search(self, query: str, top_k: int = 10) -> List[Dict]:
        """
        BM25 检索

        Args:
            query: 查询文本
            top_k: 返回数量

        Returns:
            [{"id": ..., "text": ..., "score": ..., "metadata": ...}, ...]
        """
        if not self._built:
            logger.warning("BM25 search: 索引未构建")
            return []

        if not query or not query.strip():
            return []

        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        # 计算每个文档的 BM25 分数
        scores = []
        N = len(self._tokenized_docs)

        for doc_idx, doc_tokens in enumerate(self._tokenized_docs):
            if not doc_tokens:
                continue

            score = self._bm25_score(query_tokens, doc_tokens, doc_idx, N)
            if score > 0:
                scores.append((doc_idx, score))

        # 按分数降序排列
        scores.sort(key=lambda x: x[1], reverse=True)
        top_scores = scores[:top_k]

        # 组装结果
        results = []
        for doc_idx, score in top_scores:
            doc = self._documents[doc_idx]
            results.append({
                "id": doc.get("id", ""),
                "text": doc.get("text", ""),
                "score": round(score, 4),
                "metadata": doc.get("metadata", {}),
                "retrieval_method": "bm25",
            })

        logger.debug(f"BM25 检索: query='{query[:30]}...', 结果数={len(results)}")
        return results

    def _bm25_score(self, query_tokens: List[str], doc_tokens: List[str],
                    doc_idx: int, N: int) -> float:
        """计算单个文档的 BM25 分数"""
        score = 0.0
        doc_len = len(doc_tokens)
        if doc_len == 0:
            return 0.0

        # 统计文档内词频
        tf = defaultdict(int)
        for token in doc_tokens:
            tf[token] += 1

        for token in query_tokens:
            if token not in tf:
                continue

            # IDF
            idf = self._get_idf(token, N)

            # BM25 核心公式
            numerator = tf[token] * (self.k1 + 1)
            denominator = tf[token] + self.k1 * (1 - self.b + self.b * doc_len / self._avgdl)
            score += idf * numerator / denominator

        return score

    def _get_idf(self, token: str, N: int) -> float:
        """计算 IDF（带缓存）"""
        if token in self._idf_cache:
            return self._idf_cache[token]

        df = self._doc_freq.get(token, 0)
        if df == 0:
            idf = 0.0
        else:
            idf = math.log((N - df + 0.5) / (df + 0.5) + 1.0)

        self._idf_cache[token] = idf
        return idf

    # ================================================================
    # 批量检索（带食材增强）
    # ================================================================

    def search_with_ingredients(
        self,
        query: str,
        ingredients: List[str],
        top_k: int = 10,
    ) -> List[Dict]:
        """
        带食材增强的 BM25 检索

        将用户指定的食材关键词加入查询，提升食材匹配权重。

        Args:
            query: 用户原始查询
            ingredients: 食材列表
            top_k: 返回数量
        """
        if not ingredients:
            return self.search(query, top_k)

        # 将食材追加到查询中（重复2次提高权重）
        enhanced_query = f"{query} {' '.join(ingredients)} {' '.join(ingredients)}"
        return self.search(enhanced_query, top_k)