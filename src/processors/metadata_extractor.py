"""
元数据提取器

从 Markdown 解析结果中提取结构化元数据：
  菜系、难度、卡路里、时间、时令、分类等

支持两种格式：
  格式A（HowToCook）：
    预估烹饪难度：★★★★
    预估卡路里：1790 大卡

  格式B（masterchef）：
    所属菜系：其他
    烹饪难度：⭐⭐⭐⭐
    时令推荐：四季餐食
"""

import re
from typing import Dict, Optional, List
from src.utils.logger import logger


class MetadataExtractor:
    """
    元数据提取器

    使用示例：
        extractor = MetadataExtractor()
        parsed = parser.parse(md_content)  # 先解析 MD
        metadata = extractor.extract(
            parsed=parsed,
            file_name="宫保鸡丁.md",
            parent_dir="meat_dish",
        )
        print(metadata["difficulty"])  # → 4
        print(metadata["category"])   # → "肉类"
    """

    # ================================================================
    # 分类映射表
    # 把文件夹名映射到中文分类名
    # ================================================================

    # 文件夹名 → 中文分类
    CATEGORY_MAP = {
        "meat_dish": "肉类",
        "meat": "肉类",
        "肉类": "肉类",
        "aquatic": "水产",
        "seafood": "水产",
        "水产": "水产",
        "海鲜": "水产",
        "vegetable_dish": "蔬菜",
        "vegetable": "蔬菜",
        "蔬菜": "蔬菜",
        "vegetarian": "素食",
        "素食": "素食",
        "soup": "汤羹",
        "汤类": "汤羹",
        "汤羹": "汤羹",
        "staple": "主食",
        "主食": "主食",
        "rice": "主食",
        "noodle": "面食",
        "面食": "面食",
        "snack": "小吃",
        "小吃": "小吃",
        "dessert": "甜品",
        "甜品": "甜品",
        "drink": "饮品",
        "饮品": "饮品",
        "sauce": "酱料",
        "酱料": "酱料",
        "breakfast": "早餐",
        "早餐": "早餐",
        "cold_dish": "凉菜",
        "凉菜": "凉菜",
        "半成品加工": "半成品",
        "recipe": "其他",
        "dishes": "其他",
    }

    # ================================================================
    # 主提取函数
    # ================================================================

    def extract(
        self,
        parsed: Dict,
        file_name: str = "",
        parent_dir: str = "",
    ) -> Dict:
        """
        提取所有元数据

        综合多个来源：
        1. metadata_lines（MD 文件中的 key:value 行）
        2. file_name（文件名）
        3. parent_dir（所在文件夹名）
        4. body_text（菜谱简介）

        参数:
            parsed: MarkdownParser.parse() 的返回结果
            file_name: 文件名，如 "宫保鸡丁.md"
            parent_dir: 父文件夹名，如 "meat_dish"

        返回:
            元数据字典：
            {
              "dish_name": "宫保鸡丁",
              "category": "肉类",
              "cuisine": "川菜",
              "difficulty": 4,
              "difficulty_text": "★★★★",
              "calories": 1790,
              "prep_time": "20分钟",
              "cook_time": "30分钟",
              "season": "四季",
              "servings": "2-3人",
              "is_vegetarian": false,
              "has_meat": true,
              "has_seafood": false,
            }
        """
        if not parsed:
            logger.warning("extract: parsed 为空")
            return {}

        # 提取 metadata_lines
        metadata_lines = parsed.get("metadata_lines", [])
        body_text = parsed.get("body_text", "")

        # 第一步：从 metadata_lines 中提取结构化字段
        metadata = self._parse_metadata_lines(metadata_lines)

        # 第二步：从文件名提取菜名（如果 metadata 中没有）
        if not metadata.get("dish_name"):
            metadata["dish_name"] = self._extract_dish_name_from_filename(file_name)

        # 如果 parsed 中有 title，优先使用
        if parsed.get("title") and not metadata.get("dish_name"):
            metadata["dish_name"] = parsed["title"]

        # 第三步：从文件夹名提取分类
        category = self._extract_category(parent_dir)
        if category:
            metadata["category"] = category

        # 第四步：从正文中提取补充信息
        body_info = self._extract_from_body(body_text)
        for key, value in body_info.items():
            if key not in metadata or not metadata[key]:
                metadata[key] = value

        # 第五步：归一化难度值
        if "difficulty" in metadata and isinstance(metadata["difficulty"], str):
            metadata["difficulty"] = self._normalize_difficulty(metadata["difficulty"])

        if "difficulty_text" in metadata:
            metadata["difficulty"] = self._count_stars(metadata["difficulty_text"])

        # 第六步：推断饮食属性
        metadata["is_vegetarian"] = self._is_vegetarian(metadata, parsed)
        metadata["has_meat"] = self._has_meat(metadata, parsed)
        metadata["has_seafood"] = self._has_seafood(metadata, parsed)

        logger.debug(
            f"元数据提取完成: 菜名={metadata.get('dish_name')}, "
            f"分类={metadata.get('category')}, "
            f"难度={metadata.get('difficulty')}"
        )
        return metadata

    # ================================================================
    # 解析 metadata_lines
    # ================================================================

    def _parse_metadata_lines(self, lines: List[str]) -> Dict:
        """
        解析元数据行，提取 key:value 结构

        支持两种分隔符：
          中文冒号：所属菜系：其他
          英文冒号：category: meat

        识别的字段：
          菜系/所属菜系    → cuisine
          难度/烹饪难度    → difficulty_text
          卡路里/热量      → calories
          时间/制作时间    → cook_time
          时令/季节        → season
          人数/份量        → servings

        参数:
            lines: 元数据行列表

        返回:
            元数据字典
        """
        metadata = {}

        # 字段映射：元数据行关键词 → 输出字段名
        field_mapping = {
            "菜系": "cuisine",
            "所属菜系": "cuisine",
            "cuisine": "cuisine",
            "难度": "difficulty_text",
            "烹饪难度": "difficulty_text",
            "difficulty": "difficulty_text",
            "卡路里": "calories",
            "热量": "calories",
            "calories": "calories",
            "时间": "cook_time",
            "制作时间": "cook_time",
            "烹饪时间": "cook_time",
            "cook_time": "cook_time",
            "时令": "season",
            "季节": "season",
            "season": "season",
            "人数": "servings",
            "份量": "servings",
            "份数": "servings",
            "servings": "servings",
        }

        for line in lines:
            # 用 "：" 或 ":" 分割
            if "：" in line:
                parts = line.split("：", 1)
            elif ":" in line:
                parts = line.split(":", 1)
            else:
                continue

            if len(parts) != 2:
                continue

            key = parts[0].strip()
            value = parts[1].strip()

            if not key or not value:
                continue

            # 查找字段映射
            mapped_key = None
            for keyword, field_name in field_mapping.items():
                if keyword in key:
                    mapped_key = field_name
                    break

            if mapped_key:
                metadata[mapped_key] = value

        return metadata

    # ================================================================
    # 文件名提取
    # ================================================================

    def _extract_dish_name_from_filename(self, file_name: str) -> str:
        """
        从文件名提取菜名

        示例:
          "宫保鸡丁.md"       → "宫保鸡丁"
          "1_丝滑荷兰酱.md"   → "丝滑荷兰酱"
          "红烧肉.md"         → "红烧肉"

        参数:
            file_name: 文件名

        返回:
            菜名
        """
        if not file_name:
            return ""

        # 去掉扩展名
        name = file_name.rsplit(".", 1)[0]

        # 去掉开头的数字编号
        name = re.sub(r'^\d+[._\-\s]+', '', name)

        return name.strip()

    # ================================================================
    # 文件夹名提取分类
    # ================================================================

    def _extract_category(self, parent_dir: str) -> str:
        """
        从文件夹名提取分类

        示例:
          "meat_dish" → "肉类"
          "aquatic"   → "水产"
          "recipe"    → "其他"

        参数:
            parent_dir: 文件夹名

        返回:
            中文分类名，如果无法识别返回空字符串
        """
        if not parent_dir:
            return ""

        # 精确匹配
        if parent_dir in self.CATEGORY_MAP:
            return self.CATEGORY_MAP[parent_dir]

        # 模糊匹配
        parent_lower = parent_dir.lower()
        for key, value in self.CATEGORY_MAP.items():
            if key in parent_lower or parent_lower in key:
                return value

        return "其他"

    # ================================================================
    # 正文提取
    # ================================================================

    def _extract_from_body(self, body_text: str) -> Dict:
        """
        从菜谱简介正文中提取补充信息

        正文中可能包含：
          "从备料到出锅大约需要 1.5 小时"
          "富含优质蛋白"
          "适合2-3人食用"

        参数:
            body_text: 菜谱简介正文

        返回:
            提取到的元数据字典
        """
        info = {}

        if not body_text:
            return info

        # 提取时间信息
        time_patterns = [
            r'(\d+\.?\d*)\s*小时',
            r'(\d+)\s*分钟',
            r'约需\s*(\d+\.?\d*)\s*小时',
            r'(\d+)\s*min',
            r'(\d+)\s*hour',
        ]
        for pattern in time_patterns:
            match = re.search(pattern, body_text)
            if match:
                info["cook_time"] = match.group(0)
                break

        # 提取人数信息
        serving_patterns = [
            r'(\d+-\d+)\s*人',
            r'(\d+)\s*人份',
            r'(\d+)\s*人食用',
        ]
        for pattern in serving_patterns:
            match = re.search(pattern, body_text)
            if match:
                info["servings"] = match.group(0)
                break

        return info

    # ================================================================
    # 难度归一化
    # ================================================================

    def _normalize_difficulty(self, difficulty_str: str) -> int:
        """
        把难度文字转为数字

        示例:
          "★★★★" → 4
          "⭐⭐⭐⭐" → 4
          "简单" → 1
          "中等" → 2
          "困难" → 3
          "⭐⭐" → 2

        参数:
            difficulty_str: 难度字符串

        返回:
            难度等级 1-5
        """
        # 先数星星
        stars = self._count_stars(difficulty_str)
        if stars > 0:
            return stars

        # 文字匹配
        difficulty_lower = difficulty_str.lower().strip()
        text_map = {
            "简单": 1, "容易": 1, "easy": 1,
            "中等": 2, "一般": 2, "medium": 2, "普通": 2,
            "较难": 3, "困难": 3, "hard": 3,
            "很难": 4, "极难": 4, "very hard": 4,
            "大师": 5, "专业": 5, "expert": 5,
        }

        for text, level in text_map.items():
            if text in difficulty_lower:
                return level

        # 默认返回中等难度
        return 2

    def _count_stars(self, text: str) -> int:
        """
        数字符串中的星星数量

        支持两种星星符号：
          ★ (黑色实心星) - HowToCook 使用
          ⭐ (黄色星星)   - masterchef 使用

        参数:
            text: 包含星星的字符串

        返回:
            星星数量，如果没有星星返回 0
        """
        count = 0
        for char in text:
            if char in "★⭐":
                count += 1
        return count

    # ================================================================
    # 饮食属性推断
    # ================================================================

    def _is_vegetarian(self, metadata: Dict, parsed: Dict) -> bool:
        """
        判断是否是素食

        判断依据：
        1. 分类是"素食"或"蔬菜"
        2. 食材中没有肉、鱼、虾等

        参数:
            metadata: 已提取的元数据
            parsed: 解析结果

        返回:
            True 如果是素食
        """
        category = metadata.get("category", "")
        if category in ["素食", "蔬菜"]:
            return True

        # 以后可以进一步检查食材列表
        return False

    def _has_meat(self, metadata: Dict, parsed: Dict) -> bool:
        """
        判断是否含肉类

        判断依据：分类是"肉类"
        """
        category = metadata.get("category", "")
        return category == "肉类"

    def _has_seafood(self, metadata: Dict, parsed: Dict) -> bool:
        """
        判断是否含水产

        判断依据：分类是"水产"
        """
        category = metadata.get("category", "")
        return category == "水产"

    # ================================================================
    # 批量提取
    # ================================================================

    def extract_batch(
        self,
        parsed_list: List[Dict],
        file_names: Optional[List[str]] = None,
        parent_dirs: Optional[List[str]] = None,
    ) -> List[Dict]:
        """
        批量提取元数据

        参数:
            parsed_list: MarkdownParser.parse() 的结果列表
            file_names: 文件名列表（与 parsed_list 一一对应）
            parent_dirs: 文件夹名列表

        返回:
            元数据字典列表
        """
        results = []

        for i, parsed in enumerate(parsed_list):
            file_name = file_names[i] if file_names and i < len(file_names) else ""
            parent_dir = parent_dirs[i] if parent_dirs and i < len(parent_dirs) else ""

            metadata = self.extract(
                parsed=parsed,
                file_name=file_name,
                parent_dir=parent_dir,
            )
            results.append(metadata)

        logger.info(f"批量提取完成: {len(results)} 个菜谱")
        return results