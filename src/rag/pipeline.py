# ================================================================
# 文件名: pipeline.py
# 功能: RAG 核心管线，串联检索→重排→上下文构建→Prompt→LLM生成→回答
#       是整个系统的"大脑"，所有查询请求都经过这里处理。
# ================================================================

"""
RAG 核心管线

完整流程：
  用户Query → 意图识别 → 多路检索 → 重排序 → 构建上下文
           → 填充Prompt模板 → LLM生成 → 后处理 → 返回回答
"""

import time
import re
from pathlib import Path
from typing import List, Dict, Optional, Any, Tuple
from src.utils.logger import logger
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import Reranker
from src.llm.client import LLMClient


class RAGPipeline:
    """RAG 核心管线"""

    def __init__(
        self,
        hybrid_retriever: HybridRetriever,
        llm_client: LLMClient,
        reranker: Optional[Reranker] = None,
        system_prompt_path: str = "config/prompts/system_prompt.txt",
        cooking_prompt_path: str = "config/prompts/cooking_prompt.txt",
    ):
        self.retriever = hybrid_retriever
        self.llm_client = llm_client
        self.reranker = reranker or Reranker(llm_client)

        self.system_prompt = self._load_prompt(system_prompt_path)
        self.cooking_template = self._load_prompt(cooking_prompt_path)

        self.max_context_length = 3000
        self.default_top_k = 5

    # ================================================================
    # 主查询接口
    # ================================================================

    def query(
        self,
        user_query: str,
        ingredients: Optional[List[str]] = None,
        top_k: int = 3,
        use_llm_rerank: bool = False,
        user_preferences: Optional[Dict] = None,
        conversation_history: Optional[List[Dict]] = None,
        user_id: str = "default",
    ) -> Dict:
        """
        执行完整 RAG 查询

        Args:
            user_query: 用户查询文本
            ingredients: 用户指定的食材列表
            top_k: 检索返回数量
            use_llm_rerank: 是否使用 LLM 重排
            user_preferences: 用户偏好
            conversation_history: 对话历史

        Returns:
            {
                "answer": "LLM生成的回答",
                "sources": [检索到的菜谱],
                "retrieval_count": 检索到的文档数,
                "intent": "识别的意图",
                "elapsed_seconds": 耗时
            }
        """
        start_time = time.time()

        # 第一步：意图识别
        intent = self._detect_intent(user_query)
        cache_context = self._check_cache(user_query, user_id=user_id)

        if cache_context:
            # 缓存命中，跳过检索，LLM照常跑
            logger.info(f"缓存命中，跳过检索: {user_query[:30]}...")
            candidates = []
            context = cache_context
        else:
            # 缓存未命中，正常检索
            candidates = self.retriever.search(
                query=user_query,
                top_k=top_k * 3,
                ingredients=ingredients,
                use_inverted=True,
            )

            # 第三步：重排
            if candidates:
                candidates = self.reranker.rerank(
                    query=user_query,
                    candidates=candidates,
                    top_k=top_k,
                    use_llm=use_llm_rerank,
                    user_preferences=user_preferences,
                )

            # 第四步：构建上下文
            context = self._build_context(candidates, user_query, ingredients)

        # 第五步：构建 Prompt
        messages = self._build_messages(
            user_query=user_query,
            context=context,
            intent=intent,
            conversation_history=conversation_history,
            ingredients=ingredients,
        )

        # 第六步：LLM 生成
        try:
            answer = self.llm_client.chat(
                messages=messages,
                temperature=0.5,
                max_tokens=1500,
            )
        except Exception as e:
            logger.error(f"LLM 生成失败: {e}")
            answer = f"抱歉，生成回答时出现了问题：{str(e)}，请稍后再试。"

        # 第七步：后处理
        answer = self._post_process(answer)
        if not cache_context and answer and len(answer) > 50:
            self._save_cache(user_query, context, user_id=user_id)

        elapsed = round(time.time() - start_time, 2)

        logger.info(
            f"RAG查询完成: intent={intent}, "
            f"检索={len(candidates)}条, 耗时={elapsed}s"
        )

        return {
            "answer": answer,
            "sources": self._format_sources(candidates),
            "retrieval_count": len(candidates),
            "intent": intent,
            "elapsed_seconds": elapsed,
        }

    # ================================================================
    # 多模态查询（带图片）
    # ================================================================

    def query_with_image(
        self,
        user_query: str,
        image_base64: str,
        ingredients: Optional[List[str]] = None,
        top_k: int = 3,
        conversation_history: Optional[List[Dict]] = None,
        user_id: str = "default",
    ) -> Dict:
        """
        多模态查询：先调用视觉模型识别图片，再用识别结果 + 用户问题做 RAG

        流程：
          图片 → vision_base64() 识别 → 得到图片描述
          → 组合[图片描述 + 用户问题] → 正常 RAG 检索+生成

        Args:
            user_query: 用户问题文本（可能为空，纯图片时给默认问题）
            image_base64: 前端传来的 base64 图片
            ingredients: 用户指定食材
            top_k: 检索数量
            conversation_history: 对话历史

        Returns:
            同 query() 格式
        """
        start_time = time.time()

        # 1. 调用视觉模型识别图片
        try:
            vision_prompt = (
                "请详细描述这张图片中的内容。如果是食材，请列出所有看到的食材名称；"
                "如果是菜品，请描述菜名、颜色、摆盘、主要食材；"
                "如果是烹饪过程，请描述当前步骤和状态。"
            )
            image_desc = self.llm_client.vision_base64(
                image_base64=image_base64,
                prompt=vision_prompt,
                temperature=0.3,
                max_tokens=800,
            )
            logger.info(f"图片识别结果: {image_desc[:200]}...")
        except Exception as e:
            logger.error(f"图片识别失败: {e}")
            image_desc = "图片识别失败，将仅根据文字回答。"

        # 2. 组合查询文本：图片描述 + 用户问题
        combined_query = user_query
        if image_desc and image_desc != "图片识别失败，将仅根据文字回答。":
            if user_query:
                combined_query = f"用户上传了一张图片，图片内容：{image_desc}\n\n用户问题：{user_query}"
            else:
                combined_query = f"用户上传了一张图片，图片内容：{image_desc}\n\n请根据图片中的食材或菜品，推荐合适的菜谱做法。"

        # 3. 意图识别（基于组合后的查询）
        intent = self._detect_intent(combined_query)

        # 4. 检索
        candidates = self.retriever.search(
            query=combined_query,
            top_k=top_k * 3,
            ingredients=ingredients,
            use_inverted=True,
        )

        # 5. 重排
        if candidates:
            candidates = self.reranker.rerank(
                query=combined_query,
                candidates=candidates,
                top_k=top_k,
                use_llm=False,
            )

        # 6. 构建上下文
        context = self._build_context(candidates, combined_query, ingredients)

        # 7. 构建 Prompt（图片描述作为额外参考）
        messages = self._build_messages(
            user_query=combined_query,
            context=context,
            intent=intent,
            conversation_history=conversation_history,
            ingredients=ingredients,
        )

        # 8. LLM 生成
        try:
            answer = self.llm_client.chat(
                messages=messages,
                temperature=0.5,
                max_tokens=1500,
            )
        except Exception as e:
            logger.error(f"LLM 生成失败: {e}")
            answer = f"抱歉，生成回答时出现了问题：{str(e)}，请稍后再试。"

        answer = self._post_process(answer)
        if answer and len(answer) > 50:
            self._save_cache(user_query, context, user_id=user_id)
        elapsed = round(time.time() - start_time, 2)

        logger.info(
            f"多模态RAG查询完成: intent={intent}, "
            f"检索={len(candidates)}条, 耗时={elapsed}s"
        )

        return {
            "answer": answer,
            "sources": self._format_sources(candidates),
            "retrieval_count": len(candidates),
            "intent": intent,
            "elapsed_seconds": elapsed,
        }

    # ================================================================
    # 意图识别
    # ================================================================

    def _detect_intent(self, query: str) -> str:
        """
        识别用户查询意图

        意图类型：
          - recipe_search: 查找菜谱（"怎么做红烧肉"）
          - ingredient_query: 食材查询（"我有鸡蛋番茄能做什么"）
          - cooking_tips: 烹饪技巧（"怎么让肉更嫩"）
          - nutrition_health: 营养健康（"减肥吃什么"）
          - substitution: 食材替代（"没有料酒用什么代替"）
          - general_chat: 闲聊（"你好"）
        """
        query_lower = query.lower().strip()

        # 关键词匹配
        recipe_keywords = ["怎么做", "做法", "菜谱", "如何做", "步骤", "烹饪方法",
                           "的制作", "怎么烧", "怎么炒", "怎么煮", "怎么炖"]
        ingredient_keywords = ["我有", "家里有", "剩下", "能做什么", "可以做什么",
                               "有什么", "做什么菜", "这些食材"]
        tips_keywords = ["技巧", "怎么让", "如何让", "窍门", "秘诀", "关键", "注意",
                         "更嫩", "更好吃", "不粘锅", "去腥"]
        health_keywords = ["减肥", "健康", "低卡", "低脂", "素食", "营养", "热量",
                           "卡路里", "高血压", "糖尿病", "过敏"]
        sub_keywords = ["代替", "替代", "没有", "换成", "替换", "不用"]

        for kw in ingredient_keywords:
            if kw in query_lower:
                return "ingredient_query"
        for kw in recipe_keywords:
            if kw in query_lower:
                return "recipe_search"
        for kw in tips_keywords:
            if kw in query_lower:
                return "cooking_tips"
        for kw in health_keywords:
            if kw in query_lower:
                return "nutrition_health"
        for kw in sub_keywords:
            if kw in query_lower:
                return "substitution"

        return "general_chat"

    # ================================================================
    # 上下文构建
    # ================================================================

    def _build_context(
        self,
        candidates: List[Dict],
        query: str,
        ingredients: Optional[List[str]] = None,
    ) -> str:
        """
        将检索结果构建为 LLM 可理解的上下文文本

        格式：
          【菜谱1】宫保鸡丁
          菜系：川菜 | 难度：★★★★ | 时间：30分钟
          食材：手枪腿、大葱、干辣椒...
          步骤：1. ... 2. ... 3. ...

          【菜谱2】...

        Args:
            candidates: 检索结果列表
            query: 用户查询
            ingredients: 食材列表

        Returns:
            格式化的上下文文本
        """
        if not candidates:
            return "未找到相关菜谱信息。"

        # 按 recipe_id 分组
        grouped = self._group_by_recipe(candidates)

        context_parts = []
        total_length = 0

        for recipe_id, chunks in grouped.items():
            if total_length > self.max_context_length:
                break

            recipe_info = self._build_recipe_context(chunks, ingredients)
            context_parts.append(recipe_info)
            total_length += len(recipe_info)

        context = "\n\n---\n\n".join(context_parts)

        if ingredients:
            context = f"用户可用食材：{'、'.join(ingredients)}\n\n{context}"

        return context

    def _group_by_recipe(self, candidates: List[Dict]) -> Dict[str, List[Dict]]:
        """按 recipe_id 分组检索结果"""
        grouped: Dict[str, List[Dict]] = {}
        for doc in candidates:
            recipe_id = doc.get("metadata", {}).get("recipe_id", doc.get("id", ""))
            if recipe_id not in grouped:
                grouped[recipe_id] = []
            grouped[recipe_id].append(doc)
        return grouped

    def _build_recipe_context(
        self,
        chunks: List[Dict],
        ingredients: Optional[List[str]] = None,
    ) -> str:
        """构建单个菜谱的上下文文本"""
        # 按类型组织
        overview = ""
        ingredients_text = ""
        steps = []
        tips = []

        for chunk in chunks:
            chunk_type = chunk.get("metadata", {}).get("type", "")
            text = chunk.get("text", "")

            if chunk_type in ("overview",):
                overview = text
            elif chunk_type == "ingredients":
                ingredients_text = text
            elif chunk_type in ("step", "steps"):
                steps.append(text)
            elif chunk_type == "tips":
                tips.append(text)

        # 组装
        parts = []
        if overview:
            parts.append(f"【{chunks[0].get('metadata', {}).get('recipe_name', '')}】")
            parts.append(overview)
        if ingredients_text:
            parts.append(ingredients_text)
        if steps:
            parts.append("制作步骤：")
            parts.extend(steps[:5])  # 最多5个步骤
        if tips:
            parts.append("小贴士：")
            parts.extend(tips[:3])

        return "\n".join(parts)

    # ================================================================
    # Prompt 构建
    # ================================================================

    def _build_messages(
        self,
        user_query: str,
        context: str,
        intent: str,
        conversation_history: Optional[List[Dict]] = None,
        ingredients: Optional[List[str]] = None,
    ) -> List[Dict]:
        """构建完整的消息列表"""
        messages = []

        # 系统提示
        messages.append({"role": "system", "content": self.system_prompt})

        # 对话历史
        if conversation_history:
            messages.extend(conversation_history[-4:])  # 保留最近2轮

        # 用户消息（填充模板）
        user_message = self._build_user_message(user_query, context, intent, ingredients, conversation_history)
        messages.append({"role": "user", "content": user_message})

        return messages

    def _build_user_message(
        self,
        query: str,
        context: str,
        intent: str,
        ingredients: Optional[List[str]] = None,
        conversation_history: Optional[List[Dict]] = None,
    ) -> str:
        """构建用户消息"""
        # 使用模板
        template = self.cooking_template

        if template:
            conv_history_str = ""
            if conversation_history:
                for i, msg in enumerate(conversation_history[-4:]):
                    role = "用户" if msg.get("role") == "user" else "助手"
                    conv_history_str += f"{role}: {msg.get('content', '')}\n"
            if not conv_history_str:
                conv_history_str = "（暂无对话历史）"
            message = template.format(
                user_question=query,
                retrieved_context=context,
                conversation_history=conv_history_str,
            )
        else:
            # 模板不存在时，使用默认格式
            message = f"""请根据以下菜谱信息回答用户的问题。

参考菜谱信息：
{context}

用户问题：{query}

请提供详细、准确、有帮助的回答。如果信息不足，可以给出通用建议。"""

        return message

    # ================================================================
    # 后处理
    # ================================================================

    def _post_process(self, answer: str) -> str:
        """后处理 LLM 回答"""
        if not answer:
            return "抱歉，暂时无法回答您的问题。"

        # 去掉首尾空白
        answer = answer.strip()

        # 去掉可能的 "Answer:" 前缀
        if answer.startswith("Answer:") or answer.startswith("回答："):
            answer = answer.split(":", 1)[1].strip()
            answer = answer.split("：", 1)[1].strip()

        # 截断 B站链接之后的多余内容
        answer = self._truncate_after_last_bilibili_link(answer)

        return answer

    def _truncate_after_last_bilibili_link(self, text: str) -> str:
        pattern = r'📺\s*在B站查看[^\n]*\s*→\s*https?://search\.bilibili\.com[^\n]*'
        matches = list(re.finditer(pattern, text))
        if not matches:
            return text
        last_match = matches[-1]
        end_pos = last_match.end()
        return text[:end_pos].rstrip()

    # ================================================================
    # 来源格式化
    # ================================================================

    def _format_sources(self, candidates: List[Dict]) -> List[Dict]:
        """格式化检索来源信息"""
        grouped = self._group_by_recipe(candidates)
        sources = []

        for recipe_id, chunks in grouped.items():
            if not chunks:
                continue
            meta = chunks[0].get("metadata", {})
            sources.append({
                "recipe_id": recipe_id,
                "recipe_name": meta.get("recipe_name", ""),
                "category": meta.get("category", ""),
                "difficulty": meta.get("difficulty", ""),
                "matched_by": list(set(
                    s for c in chunks for s in c.get("matched_by", [])
                )),
                "score": max(c.get("rerank_score", c.get("rrf_score", 0))
                             for c in chunks),
            })

        sources.sort(key=lambda x: x["score"], reverse=True)
        return sources

    # ================================================================
    # 辅助
    # ================================================================

    def _load_prompt(self, path: str) -> str:
        """加载 Prompt 模板文件"""
        try:
            file_path = Path(path)
            if file_path.exists():
                with open(file_path, "r", encoding="utf-8") as f:
                    return f.read().strip()
            logger.warning(f"Prompt 文件不存在: {path}")
            return ""
        except Exception as e:
            logger.error(f"加载 Prompt 失败: {e}")
            return ""

    def reload_prompts(self) -> None:
        """重新加载 Prompt 模板（热更新）"""
        self.system_prompt = self._load_prompt("config/prompts/system_prompt.txt")
        self.cooking_template = self._load_prompt("config/prompts/cooking_prompt.txt")
        logger.info("Prompt 模板已重新加载")
    def _check_cache(self, query: str, user_id: str = "default") -> Optional[str]:
        """
        检查查询缓存，如果命中则返回缓存的上下文摘要

        流程：
        1. 计算查询的embedding
        2. 从数据库加载所有缓存条目
        3. 计算余弦相似度
        4. 如果最高相似度 > 0.85，返回缓存上下文
        """
        import math
        import json
        from src.database.app_db import AppDB

        try:
            # 1. 计算查询embedding
            query_emb = self.retriever.embedding_service.embed_text(query)

            # 2. 获取所有缓存
            app_db = getattr(self, '_app_db', None)
            if not app_db:
                return None

            all_entries = self._load_all_cache(app_db, user_id=user_id)
            if not all_entries:
                return None

            # 3. 找最高相似度
            best_sim = 0
            best_context = None
            best_id = None

            for entry in all_entries:
                cached_emb = json.loads(entry["query_embedding"])
                sim = self._cosine_similarity(query_emb, cached_emb)
                if sim > best_sim:
                    best_sim = sim
                    best_context = entry["context_summary"]
                    best_id = entry["id"]

            # 4. 阈值判断
            if best_sim > 0.85 and best_context:
                # 更新使用次数
                self._update_cache_usage(app_db, best_id)
                return best_context

            return None

        except Exception as e:
            logger.debug(f"缓存查询异常（不影响主流程）: {e}")
            return None

    def _load_all_cache(self, app_db, user_id: str = "default") -> List[Dict]:
        """加载指定用户的缓存条目"""
        try:
            with app_db._get_conn() as conn:
                rows = conn.execute(
                    "SELECT id, query_embedding, context_summary FROM context_cache WHERE user_id = ?",
                    (user_id,),
                ).fetchall()
            return [{"id": r["id"], "query_embedding": r["query_embedding"], "context_summary": r["context_summary"]} for r in rows]
        except Exception:
            return []

    def _update_cache_usage(self, app_db, cache_id: str):
        """更新缓存使用次数"""
        import time
        try:
            now = int(time.time() * 1000)
            with app_db._get_conn() as conn:
                conn.execute(
                    "UPDATE context_cache SET used_count = used_count + 1, last_used = ? WHERE id = ?",
                    (now, cache_id),
                )
        except Exception:
            pass

    @staticmethod
    def _cosine_similarity(a: List[float], b: List[float]) -> float:
        """计算余弦相似度"""
        import math
        if len(a) != len(b):
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(x * x for x in b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def set_app_db(self, app_db):
        """设置应用数据库引用（用于缓存）"""
        self._app_db = app_db
    def _save_cache(self, query: str, context: str, user_id: str = "default"):
        """保存查询缓存（存储检索上下文，命中时跳过检索）"""
        try:
            app_db = getattr(self, '_app_db', None)
            if not app_db:
                return
            query_emb = self.retriever.embedding_service.embed_text(query)
            app_db.insert_cache_entry(
                query_text=query,
                query_embedding=query_emb,
                context_summary=context,
                user_id=user_id,
            )
            logger.debug(f"缓存已保存: {query[:30]}...")
        except Exception as e:
            logger.debug(f"缓存保存失败（不影响主流程）: {e}")