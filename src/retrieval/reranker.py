# ================================================================
# 文件名: reranker.py
# 功能: 重排序器，对混合检索返回的候选结果进行二次精排。使用 LLM
#       Cross-Encoding 或规则打分，提升最终返回结果的相关性。
# ================================================================

"""
重排序器

对混合检索返回的候选结果进行二次精排，解决 RRF 融合后可能出现的
"排名靠前但不相关"问题。支持两种策略：
  1. 规则重排：基于匹配路数、食材匹配度、类型优先级打分
  2. LLM 重排：调用 LLM 对候选文档进行相关性打分（可选）
"""

from typing import List, Dict, Optional, Any
from src.utils.logger import logger


class Reranker:
    """重排序器"""

    def __init__(self, llm_client=None):
        self.llm_client = llm_client

    # ================================================================
    # 主重排接口
    # ================================================================

    def rerank(
        self,
        query: str,
        candidates: List[Dict],
        top_k: int = 5,
        use_llm: bool = False,
        user_preferences: Optional[Dict] = None,
    ) -> List[Dict]:
        """
        对候选结果进行重排序

        Args:
            query: 用户原始查询
            candidates: 混合检索返回的候选结果
            top_k: 最终返回数量
            use_llm: 是否使用 LLM 进行重排（较慢但更准）
            user_preferences: 用户偏好，如 {"category": "肉类", "max_difficulty": 3}

        Returns:
            重排后的结果列表
        """
        if not candidates:
            return []

        if use_llm and self.llm_client:
            results = self._llm_rerank(query, candidates, top_k)
        else:
            results = self._rule_rerank(query, candidates, user_preferences)

        return results[:top_k]

    # ================================================================
    # 规则重排
    # ================================================================

    def _rule_rerank(
        self,
        query: str,
        candidates: List[Dict],
        user_preferences: Optional[Dict] = None,
    ) -> List[Dict]:
        """
        基于规则的重排序

        打分维度：
          - 匹配路数：被越多路检索命中，分数越高（+30）
          - 食材匹配度：倒排索引的 match_rate（+20）
          - 类型优先级：steps > ingredients > tips（+15）
          - 原始 RRF 分数：保留 RRF 权重（+25）
          - 用户偏好：匹配用户偏好加分（+10）
        """
        scored = []
        for doc in candidates:
            total_score = 0.0

            # 1. 多路命中加分（30分）
            matched_by = doc.get("matched_by", [])
            total_score += len(matched_by) * 10.0

            # 2. 食材匹配度加分（20分）
            metadata = doc.get("metadata", {})
            match_rate = metadata.get("match_rate", 0)
            if isinstance(match_rate, (int, float)):
                total_score += match_rate * 20.0

            # 3. 类型优先级加分（15分）
            chunk_type = metadata.get("type", "")
            type_priority = {
                "overview": 15,
                "steps": 12,
                "step": 12,
                "ingredients": 10,
                "tips": 8,
                "tools": 6,
                "health": 4,
            }
            total_score += type_priority.get(chunk_type, 5)

            # 4. RRF 原始分数（25分）
            rrf_score = doc.get("rrf_score", 0)
            total_score += rrf_score * 1000.0  # 放大 RRF 分数

            # 5. 用户偏好匹配（10分）
            if user_preferences:
                cat_pref = user_preferences.get("category", "")
                doc_cat = metadata.get("category", "")
                if cat_pref and doc_cat and cat_pref in doc_cat:
                    total_score += 10.0

                max_diff = user_preferences.get("max_difficulty")
                doc_diff = metadata.get("difficulty")
                if max_diff is not None and doc_diff is not None:
                    if doc_diff <= max_diff:
                        total_score += 5.0

            doc["rerank_score"] = round(total_score, 4)
            scored.append(doc)

        # 按总分降序
        scored.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)
        return scored

    # ================================================================
    # LLM 重排
    # ================================================================

    def _llm_rerank(
        self,
        query: str,
        candidates: List[Dict],
        top_k: int,
    ) -> List[Dict]:
        """
        使用 LLM 进行相关性打分重排

        LLM 重排更准确，但需要 API 调用，速度较慢。
        建议在候选数量不多（<20）时使用。
        """
        if not self.llm_client:
            logger.warning("LLM 重排: 未配置 LLM 客户端，降级为规则重排")
            return self._rule_rerank(query, candidates)

        # 构建重排提示
        prompt = self._build_rerank_prompt(query, candidates)
        messages = [{"role": "user", "content": prompt}]

        try:
            response = self.llm_client.chat(messages, temperature=0.0, max_tokens=500)
            scores = self._parse_rerank_response(response, len(candidates))
        except Exception as e:
            logger.error(f"LLM 重排失败: {e}，降级为规则重排")
            return self._rule_rerank(query, candidates)

        # 应用 LLM 分数
        for i, doc in enumerate(candidates):
            doc["rerank_score"] = scores[i] if i < len(scores) else 0.0
            doc["rerank_method"] = "llm"

        candidates.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)
        return candidates[:top_k]

    def _build_rerank_prompt(self, query: str, candidates: List[Dict]) -> str:
        """构建 LLM 重排提示"""
        lines = [
            "你是一个菜谱检索重排序助手。请对以下候选菜谱文档进行相关性打分。",
            f"用户查询：{query}",
            "",
            "候选文档：",
        ]

        for i, doc in enumerate(candidates):
            text = doc.get("text", "")[:200]
            recipe_name = doc.get("metadata", {}).get("recipe_name", "")
            doc_type = doc.get("metadata", {}).get("type", "")
            lines.append(f"[{i}] {recipe_name}({doc_type}): {text}")

        lines.append("")
        lines.append("请对每个候选文档按 0-10 打分（10=最相关），只输出数字列表，如: 8,6,3,9,5")
        return "\n".join(lines)

    def _parse_rerank_response(self, response: str, count: int) -> List[float]:
        """解析 LLM 返回的分数列表"""
        import re
        numbers = re.findall(r'\d+(?:\.\d+)?', response)
        scores = [float(n) for n in numbers[:count]]
        # 补全不足的分数
        while len(scores) < count:
            scores.append(0.0)
        return scores