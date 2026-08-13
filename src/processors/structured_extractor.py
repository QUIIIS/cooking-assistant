"""
结构化字段抽取器

把 MarkdownParser 和 MetadataExtractor 的输出合并，
生成一份完整的结构化菜谱主数据，存入 JSON 文件。

这个 JSON 就是你的"主数据"，后续：
  - 向量化时，从主数据中取"步骤+关键点"拼接
  - 倒排索引时，从主数据中取"食材列表"
  - 前端展示时，直接用主数据的字段
"""

import json
import re
import hashlib
from pathlib import Path
from typing import List, Dict, Optional, Any
from src.utils.logger import logger
from src.processors.markdown_parser import MarkdownParser
from src.processors.metadata_extractor import MetadataExtractor


class StructuredExtractor:
    """
    结构化字段抽取器

    使用示例：
        extractor = StructuredExtractor()
        parser = MarkdownParser()
        meta_extractor = MetadataExtractor()

        parsed = parser.parse(md_content)
        metadata = meta_extractor.extract(parsed, file_name, parent_dir)
        recipe = extractor.extract(parsed, metadata, file_name)
        → 完整的结构化菜谱字典
    """

    def __init__(self):
        """初始化"""
        self._parser = MarkdownParser()
        self._meta_extractor = MetadataExtractor()
        self._recipe_counter = 0

    # ================================================================
    # 主提取函数
    # ================================================================

    def extract(
        self,
        parsed: Dict,
        metadata: Dict,
        file_name: str = "",
    ) -> Dict:
        """
        从解析结果和元数据中提取结构化菜谱数据

        参数:
            parsed: MarkdownParser.parse() 的返回结果
            metadata: MetadataExtractor.extract() 的返回结果
            file_name: 源文件名

        返回:
            完整的结构化菜谱字典：
            {
              "id": "recipe_abc123",
              "name": "宫保鸡丁",
              "category": "肉类",
              "cuisine": "川菜",
              "difficulty": 4,
              "calories": 1790,
              "cook_time": "1.5小时",
              "ingredients": ["手枪腿", "大葱", "干辣椒", ...],
              "tools": ["炒锅", "菜刀", "砧板", ...],
              "steps": ["步骤1...", "步骤2...", ...],
              "tips": ["辣椒依据个人口味...", ...],
              "health_info": "...",
              "images": ["./宫保鸡丁.jpg"],
              "source_file": "宫保鸡丁.md",
              "chunks": [
                {"type": "ingredients", "text": "..."},
                {"type": "steps", "text": "..."},
                {"type": "tips", "text": "..."},
              ]
            }
        """
        if not parsed or not metadata:
            logger.warning("extract: parsed 或 metadata 为空")
            return {}

        # 提取 sections
        sections = parsed.get("sections", [])

        # 第一步：提取食材列表
        ingredients = self._extract_ingredients(sections)

        # 第二步：提取工具列表
        tools = self._extract_tools(sections)

        # 第三步：提取步骤列表
        steps = self._extract_steps(sections)

        # 第四步：提取小贴士
        tips = self._extract_tips(sections)

        # 第五步：提取健康信息
        health_info = self._extract_health_info(sections)

        # 第六步：生成唯一 ID
        dish_name = metadata.get("dish_name", parsed.get("title", ""))
        recipe_id = self._generate_id(dish_name, file_name)

        # 第七步：构建分块列表（给向量化用）
        chunks = self._build_chunks(sections, parsed.get("body_text", ""))

        # 第八步：组装完整结果
        recipe = {
            "id": recipe_id,
            "name": dish_name,
            "category": metadata.get("category", ""),
            "cuisine": metadata.get("cuisine", ""),
            "difficulty": metadata.get("difficulty", 2),
            "difficulty_text": metadata.get("difficulty_text", ""),
            "calories": self._parse_calories(metadata.get("calories", "")),
            "cook_time": metadata.get("cook_time", ""),
            "season": metadata.get("season", ""),
            "servings": metadata.get("servings", ""),
            "ingredients": ingredients,
            "ingredients_raw": self._extract_ingredients_raw(sections),
            "tools": tools,
            "steps": steps,
            "tips": tips,
            "health_info": health_info,
            "images": parsed.get("images", []),
            "source_file": file_name,
            "is_vegetarian": metadata.get("is_vegetarian", False),
            "has_meat": metadata.get("has_meat", False),
            "has_seafood": metadata.get("has_seafood", False),
            "chunks": chunks,
        }

        logger.debug(
            f"结构化提取完成: {dish_name}, "
            f"食材={len(ingredients)}, 步骤={len(steps)}, "
            f"分块={len(chunks)}"
        )
        return recipe

    # ================================================================
    # 食材提取
    # ================================================================

    def _extract_ingredients(self, sections: List[Dict]) -> List[str]:
        """
        从食材章节中提取食材列表（归一化后的名称）

        处理逻辑：
        1. 找到 type="ingredients" 的章节
        2. 按行分割内容
        3. 每行提取食材名称（去掉数量和单位）
        4. 去重

        示例输入:
          ## 必备原料和工具
          - 手枪腿（或者鸡胸脯肉）
          - 生抽酱油 = 10g
          - 白糖 = 2g

        示例输出:
          ["手枪腿", "鸡胸脯肉", "生抽酱油", "白糖"]

        参数:
            sections: 章节列表

        返回:
            食材名称列表
        """
        ingredients = []

        for section in sections:
            if section.get("type") != "ingredients":
                continue

            content = section.get("content", "")
            if not content:
                continue

            # 按行分割
            lines = content.split("\n")

            for line in lines:
                stripped = line.strip()

                # 跳过空行、标题行、子标题
                if not stripped or stripped.startswith("#"):
                    continue

                # 去掉列表符号（- 、* 、1. 等）
                cleaned = self._strip_list_prefix(stripped)

                # 处理 "食材 = 数量" 格式（HowToCook 特有）
                if "=" in cleaned:
                    cleaned = cleaned.split("=")[0].strip()

                # 处理 "（或者XXX）" 括号内的替代食材
                # 只匹配明确标记为替代的括号内容，避免烹饪备注被误提取
                alternatives = re.findall(r'[（(](?:或者|或|可选|建议|推荐)(.+?)[）)]', cleaned)
                for alt in alternatives:
                    alt_clean = self._clean_ingredient_name(alt)
                    if alt_clean and alt_clean not in ingredients:
                        ingredients.append(alt_clean)

                # 移除所有括号内容，避免括号内逗号被误判为食材分隔符
                # 如 "通脊肉 300g（去筋膜，逆纹切）" 中的逗号不应触发分割
                cleaned = re.sub(r'[（(][^）)]*[）)]', '', cleaned)

                # 处理逗号分隔的多个食材
                if '，' in cleaned or ',' in cleaned:
                    sub_items = re.split(r'[，,]', cleaned)
                    for sub in sub_items:
                        sub_name = self._clean_ingredient_name(sub)
                        if sub_name and sub_name not in ingredients:
                            ingredients.append(sub_name)
                    continue

                # 提取主食材名称
                name = self._clean_ingredient_name(cleaned)
                if name and name not in ingredients:
                    ingredients.append(name)

        return ingredients

    def _extract_ingredients_raw(self, sections: List[Dict]) -> List[str]:
        """
        提取食材原始文本（含数量，用于展示）

        与 _extract_ingredients 的区别：
          这个保留原始写法，如 "五花肉 500g"
          那个只保留名称，如 "五花肉"

        返回:
            原始食材文本列表
        """
        raw = []

        for section in sections:
            if section.get("type") != "ingredients":
                continue

            content = section.get("content", "")
            if not content:
                continue

            lines = content.split("\n")
            for line in lines:
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue

                cleaned = self._strip_list_prefix(stripped)
                if cleaned and cleaned not in raw:
                    raw.append(cleaned)

        return raw

    def _clean_ingredient_name(self, text: str) -> str:
        """
        清理食材名称：去数量、去单位、去括号、去emoji

        示例:
          "手枪腿 1支"        → "手枪腿"
          "生抽酱油 = 10g"    → "生抽酱油"
          "🥚 蛋黄 1颗"       → "蛋黄"
          "五花肉（约500g）"  → "五花肉"

        参数:
            text: 原始食材文本

        返回:
            清理后的食材名称
        """
        if not text:
            return ""

        # 去 emoji
        text = re.sub(r'[\U0001F000-\U0001FFFF]', '', text)
        text = re.sub(r'[\U00002702-\U000027B0]', '', text)
        text = re.sub(r'[\U0001F300-\U0001F64F]', '', text)
        text = re.sub(r'[\U0001F680-\U0001F6FF]', '', text)
        text = re.sub(r'[\u2600-\u26FF]', '', text)
        text = re.sub(r'[\u2700-\u27BF]', '', text)

        # 去括号及内容
        text = re.sub(r'[（(][^）)]*[）)]', '', text)

        # 去数字
        text = re.sub(r'\d+', '', text)

        # 去单位
        units = [
            '克', 'g', '毫升', 'ml', '勺', '汤勺', '小勺', '大勺', '茶匙',
            '个', '颗', '根', '块', '片', '只', '条', '把', '碗', '支',
            '杯', '适量', '少许', '若干', '一些', 'kg', 'KG', 'G', 'ML',
            '磅', 'lb', 'oz', 'L', 'l',
        ]
        for unit in units:
            text = text.replace(unit, '')

        # 去标点和多余空格
        text = re.sub(r"""[，。、；：！？""''【】《》\s]+""", '', text)

        # 去等号
        text = text.replace('=', '')

        return text.strip()

    # ================================================================
    # 工具提取
    # ================================================================

    def _extract_tools(self, sections: List[Dict]) -> List[str]:
        """
        从厨具章节中提取工具列表

        示例输入:
          ## 厨具与设备
          🍳 不锈钢锅或小奶锅
          🥣 不锈钢盆
          🥄 蛋抽

        示例输出:
          ["不锈钢锅", "小奶锅", "不锈钢盆", "蛋抽"]

        参数:
            sections: 章节列表

        返回:
            工具名称列表
        """
        tools = []

        for section in sections:
            if section.get("type") != "tools":
                continue

            content = section.get("content", "")
            if not content:
                continue

            lines = content.split("\n")
            for line in lines:
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue

                cleaned = self._strip_list_prefix(stripped)
                # 去emoji
                cleaned = re.sub(r'[\U0001F000-\U0001FFFF]', '', cleaned)
                cleaned = re.sub(r'[\u2600-\u26FF]', '', cleaned)
                cleaned = cleaned.strip()

                if cleaned and cleaned not in tools:
                    tools.append(cleaned)

        return tools

    # ================================================================
    # 步骤提取
    # ================================================================

    def _extract_steps(self, sections: List[Dict]) -> List[str]:
        """
        从步骤章节中提取步骤列表

        处理逻辑：
        1. 找到 type="steps" 的章节
        2. 识别编号列表（1. 2. 3.）或 `###` 子标题
        3. 每个步骤作为独立元素

        对于宫保鸡丁这种有"简易版本"和"进阶版本"的：
          会在分块阶段处理，这里只提取所有步骤

        参数:
            sections: 章节列表

        返回:
            步骤文本列表
        """
        steps = []

        for section in sections:
            if section.get("type") != "steps":
                continue

            content = section.get("content", "")
            if not content:
                continue

            # 按编号分割步骤
            # 匹配 "1. " "2. " 等编号格式
            step_pattern = re.split(r'\n(?=\d+\.\s)', content)

            for part in step_pattern:
                cleaned = part.strip()
                if not cleaned:
                    continue

                # 去掉编号前缀（数字 + . + 空格）
                cleaned = re.sub(r'^\d+\.\s*', '', cleaned)

                if cleaned and cleaned not in steps:
                    steps.append(cleaned)

        return steps

    # ================================================================
    # 小贴士提取
    # ================================================================

    def _extract_tips(self, sections: List[Dict]) -> List[str]:
        """
        从小贴士章节中提取提示列表

        参数:
            sections: 章节列表

        返回:
            小贴士文本列表
        """
        tips = []

        for section in sections:
            if section.get("type") != "tips":
                continue

            content = section.get("content", "")
            if not content:
                continue

            # 按行或列表项分割
            lines = content.split("\n")
            for line in lines:
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue

                cleaned = self._strip_list_prefix(stripped)
                if cleaned and cleaned not in tips:
                    tips.append(cleaned)

        return tips

    # ================================================================
    # 健康信息提取
    # ================================================================

    def _extract_health_info(self, sections: List[Dict]) -> str:
        """
        从健康章节中提取健康建议

        参数:
            sections: 章节列表

        返回:
            健康建议文本
        """
        for section in sections:
            if section.get("type") == "health":
                return section.get("content", "")
        return ""

    # ================================================================
    # 分块构建
    # ================================================================

    def _build_chunks(self, sections: List[Dict], body_text: str) -> List[Dict]:
        """
        构建用于向量化的分块列表

        每个分块包括：
          type: 分块类型（ingredients/steps/tips/body）
          text: 分块文本

        为什么这样分块？
        用户问"需要什么食材" → 命中 ingredients 分块
        用户问"怎么做" → 命中 steps 分块
        用户问"有什么技巧" → 命中 tips 分块

        参数:
            sections: 章节列表
            body_text: 菜谱简介

        返回:
            分块列表
        """
        chunks = []

        # 分块1：菜谱简介
        if body_text and body_text.strip():
            chunks.append({
                "type": "body",
                "text": body_text.strip(),
            })

        # 分块2：食材
        for section in sections:
            if section.get("type") == "ingredients" and section.get("content"):
                chunks.append({
                    "type": "ingredients",
                    "text": f"食材清单：{section['content']}",
                })

        # 分块3：工具
        for section in sections:
            if section.get("type") == "tools" and section.get("content"):
                chunks.append({
                    "type": "tools",
                    "text": f"所需工具：{section['content']}",
                })

        # 分块4：步骤（每个步骤一个分块，带关键点）
        for section in sections:
            if section.get("type") != "steps":
                continue

            content = section.get("content", "")
            if not content:
                continue

            # 按编号分割
            step_parts = re.split(r'\n(?=\d+\.\s)', content)
            for i, part in enumerate(step_parts):
                cleaned = part.strip()
                if not cleaned:
                    continue

                # 去掉编号前缀
                cleaned = re.sub(r'^\d+\.\s*', '', cleaned)

                if cleaned:
                    chunks.append({
                        "type": "steps",
                        "text": f"步骤{i + 1}：{cleaned}",
                    })

        # 分块5：小贴士
        for section in sections:
            if section.get("type") == "tips" and section.get("content"):
                chunks.append({
                    "type": "tips",
                    "text": f"小贴士：{section['content']}",
                })

        # 分块6：健康信息
        for section in sections:
            if section.get("type") == "health" and section.get("content"):
                chunks.append({
                    "type": "health",
                    "text": f"健康建议：{section['content']}",
                })

        return chunks

    # ================================================================
    # 辅助函数
    # ================================================================

    def _strip_list_prefix(self, line: str) -> str:
        """
        去掉列表符号前缀

        示例:
          "- 手枪腿"  → "手枪腿"
          "* 鸡蛋"    → "鸡蛋"
          "1. 切丁"   → "切丁"
          "- 大葱"    → "大葱"

        参数:
            line: 原始行

        返回:
            去掉前缀后的文本
        """
        # 去掉 Markdown 列表符号
        line = re.sub(r'^[-*+]\s+', '', line)
        # 去掉编号
        line = re.sub(r'^\d+[.、．]\s*', '', line)
        return line.strip()

    def _generate_id(self, dish_name: str, file_name: str) -> str:
        """
        生成唯一菜谱ID

        使用 SHA256 哈希，保证同一道菜总是生成相同的 ID
        这样即使多次运行，ID 也不会变

        参数:
            dish_name: 菜名
            file_name: 文件名

        返回:
            唯一ID，如 "recipe_a1b2c3d4"
        """
        # 用菜名和文件名生成哈希
        source = f"{dish_name}_{file_name}"
        hash_hex = hashlib.sha256(source.encode("utf-8")).hexdigest()
        # 取前8位，加上 "recipe_" 前缀
        return f"recipe_{hash_hex[:8]}"

    def _parse_calories(self, calories_str: str) -> Optional[int]:
        """
        解析卡路里字符串为数字

        示例:
          "1790 大卡" → 1790
          "815 大卡"  → 815
          ""          → None

        参数:
            calories_str: 卡路里字符串

        返回:
            卡路里数值，解析失败返回 None
        """
        if not calories_str:
            return None

        # 提取数字部分
        match = re.search(r'(\d+)', str(calories_str))
        if match:
            return int(match.group(1))
        return None

    # ================================================================
    # 批量处理
    # ================================================================

    def process_file(
        self,
        md_content: str,
        file_name: str = "",
        parent_dir: str = "",
    ) -> Dict:
        """
        处理单个 Markdown 文件，一站式完成解析+元数据+结构化

        参数:
            md_content: Markdown 文件内容
            file_name: 文件名
            parent_dir: 父文件夹名

        返回:
            完整结构化菜谱字典
        """
        # 第一步：解析 Markdown
        parsed = self._parser.parse(md_content)

        if not parsed or not parsed.get("title"):
            logger.warning(f"process_file: 解析失败: {file_name}")
            return {}

        # 第二步：提取元数据
        metadata = self._meta_extractor.extract(
            parsed=parsed,
            file_name=file_name,
            parent_dir=parent_dir,
        )

        # 第三步：结构化提取
        recipe = self.extract(
            parsed=parsed,
            metadata=metadata,
            file_name=file_name,
        )

        return recipe

    def process_batch(
        self,
        md_files: List[Dict],
    ) -> List[Dict]:
        """
        批量处理 Markdown 文件

        参数:
            md_files: load_all_recipes() 的返回结果列表
                      每个元素包含 file_path, file_name, content, parent_dir

        返回:
            结构化菜谱字典列表
        """
        recipes = []
        success = 0
        fail = 0

        for md_file in md_files:
            recipe = self.process_file(
                md_content=md_file["content"],
                file_name=md_file["file_name"],
                parent_dir=md_file["parent_dir"],
            )

            if recipe:
                recipes.append(recipe)
                success += 1
            else:
                fail += 1

        logger.info(f"批量处理完成: 成功={success}, 失败={fail}")
        return recipes

    def save_to_json(self, recipes: List[Dict], output_path: str) -> None:
        """
        保存结构化菜谱数据到 JSON 文件

        参数:
            recipes: 结构化菜谱列表
            output_path: 输出路径，如 "data/processed/recipes_structured.json"
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # 保存时去掉 chunks（向量化时再生成，减少文件体积）
        save_data = []
        for recipe in recipes:
            recipe_copy = {k: v for k, v in recipe.items() if k != "chunks"}
            save_data.append(recipe_copy)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(save_data, f, ensure_ascii=False, indent=2)

        logger.info(
            f"结构化数据已保存: {output_path} ({len(recipes)} 道菜谱)"
        )

    def load_from_json(self, input_path: str) -> List[Dict]:
        """
        从 JSON 文件加载结构化菜谱数据

        参数:
            input_path: JSON 文件路径

        返回:
            结构化菜谱列表
        """
        input_path = Path(input_path)

        if not input_path.exists():
            logger.warning(f"load_from_json: 文件不存在: {input_path}")
            return []

        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        logger.info(f"结构化数据加载成功: {input_path} ({len(data)} 道菜谱)")
        return data