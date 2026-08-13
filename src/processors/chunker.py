"""
菜谱文本分块器

将结构化菜谱数据拆分为适合向量化的文本块。
每个块包含 type、text、metadata，用于后续嵌入和检索。

分块策略：
  - 简介块：菜名 + 菜系 + 简介，作为概览
  - 食材块：食材清单
  - 步骤块：每个步骤独立成块（细粒度检索）
  - 贴士块：小贴士合集
"""

import hashlib
from typing import List, Dict, Optional


class Chunker:
    """文本分块器"""

    def __init__(self, max_chunk_length: int = 512):
        self.max_chunk_length = max_chunk_length

    # ================================================================
    # 主分块函数
    # ================================================================

    def chunk_recipe(self, recipe: Dict) -> List[Dict]:
        """
        将单个菜谱拆分为多个文本块

        返回格式:
          [{
            "chunk_id": "recipe_a1b2c3d4_overview",
            "text": "菜名：宫保鸡丁\n菜系：川菜\n简介：...",
            "type": "overview",
            "recipe_id": "recipe_a1b2c3d4",
            "recipe_name": "宫保鸡丁",
            "metadata": {"category": "肉类", "difficulty": 4}
          }, ...]
        """
        if not recipe:
            return []

        recipe_id = recipe.get("id", "")
        recipe_name = recipe.get("name", "")
        base_meta = {
            "category": recipe.get("category", ""),
            "cuisine": recipe.get("cuisine", ""),
            "difficulty": recipe.get("difficulty", 2),
        }

        chunks = []

        # 简介块：菜名+菜系+简介
        overview_text = self._build_overview(recipe)
        if overview_text:
            chunks.append(self._make_chunk(recipe_id, recipe_name, "overview",
                                           overview_text, base_meta))

        # 食材块
        ingredients_text = self._build_ingredients_text(recipe)
        if ingredients_text:
            chunks.append(self._make_chunk(recipe_id, recipe_name, "ingredients",
                                           ingredients_text, base_meta))

        # 工具块
        tools_text = self._build_tools_text(recipe)
        if tools_text:
            chunks.append(self._make_chunk(recipe_id, recipe_name, "tools",
                                           tools_text, base_meta))

        # 步骤块：每个步骤独立分块
        steps = recipe.get("steps", [])
        for i, step in enumerate(steps):
            if not step.strip():
                continue
            step_text = f"【{recipe_name}】步骤{i + 1}：{step}"
            chunks.append(self._make_chunk(
                recipe_id, recipe_name, "step",
                self._truncate(step_text),
                {**base_meta, "step_index": i + 1, "total_steps": len(steps)}
            ))

        # 贴士块
        tips = recipe.get("tips", [])
        if tips:
            tips_text = f"【{recipe_name}】小贴士：\n" + "\n".join(
                f"- {t}" for t in tips if t.strip()
            )
            chunks.append(self._make_chunk(recipe_id, recipe_name, "tips",
                                           self._truncate(tips_text), base_meta))

        # 健康信息块
        health = recipe.get("health_info", "")
        if health and health.strip():
            chunks.append(self._make_chunk(recipe_id, recipe_name, "health",
                                           f"【{recipe_name}】健康建议：{health}",
                                           base_meta))

        return chunks

    # ================================================================
    # 各类型文本构建
    # ================================================================

    def _build_overview(self, recipe: Dict) -> str:
        """构建菜谱概览文本"""
        parts = [f"菜名：{recipe.get('name', '')}"]
        cuisine = recipe.get("cuisine", "")
        if cuisine:
            parts.append(f"菜系：{cuisine}")
        category = recipe.get("category", "")
        if category:
            parts.append(f"分类：{category}")
        difficulty = recipe.get("difficulty_text", "")
        if difficulty:
            parts.append(f"难度：{difficulty}")
        cook_time = recipe.get("cook_time", "")
        if cook_time:
            parts.append(f"烹饪时间：{cook_time}")
        calories = recipe.get("calories")
        if calories:
            parts.append(f"卡路里：{calories}大卡")
        return "\n".join(parts)

    def _build_ingredients_text(self, recipe: Dict) -> str:
        """构建食材清单文本"""
        ingredients = recipe.get("ingredients_raw", []) or recipe.get("ingredients", [])
        if not ingredients:
            return ""
        return f"【{recipe.get('name', '')}】食材清单：\n" + "\n".join(
            f"- {ing}" for ing in ingredients
        )

    def _build_tools_text(self, recipe: Dict) -> str:
        """构建工具清单文本"""
        tools = recipe.get("tools", [])
        if not tools:
            return ""
        return f"【{recipe.get('name', '')}】所需工具：\n" + "\n".join(
            f"- {t}" for t in tools
        )

    def _make_chunk(self, recipe_id: str, recipe_name: str, chunk_type: str,
                    text: str, metadata: Dict) -> Dict:
        """生成标准分块"""
        chunk_id = hashlib.md5(f"{recipe_id}_{chunk_type}_{text}".encode()).hexdigest()[:12]
        return {
            "chunk_id": chunk_id,
            "text": text,
            "type": chunk_type,
            "recipe_id": recipe_id,
            "recipe_name": recipe_name,
            "metadata": metadata,
        }

    def _truncate(self, text: str) -> str:
        """截断过长文本"""
        if len(text) <= self.max_chunk_length:
            return text
        return text[:self.max_chunk_length - 3] + "..."

    # ================================================================
    # 批量处理
    # ================================================================

    def chunk_all(self, recipes: List[Dict]) -> List[Dict]:
        """批量分块所有菜谱"""
        all_chunks = []
        for recipe in recipes:
            chunks = self.chunk_recipe(recipe)
            all_chunks.extend(chunks)
        return all_chunks

    def get_texts_only(self, chunks: List[Dict]) -> List[str]:
        """从分块列表中提取纯文本"""
        return [c["text"] for c in chunks]

    def get_metadatas_only(self, chunks: List[Dict]) -> List[Dict]:
        """从分块列表中提取元数据"""
        return [{
            "chunk_id": c["chunk_id"],
            "type": c["type"],
            "recipe_id": c["recipe_id"],
            "recipe_name": c["recipe_name"],
            **c["metadata"],
        } for c in chunks]