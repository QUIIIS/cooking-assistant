"""
食材倒排索引模块

什么是倒排索引？
  正排：菜谱 → 食材列表
        红烧肉 → [五花肉, 冰糖, 生抽...]
  倒排：食材 → 菜谱列表
        五花肉 → [红烧肉, 回锅肉, 粉蒸肉...]

为什么需要倒排索引？
  用户问："我有鸡蛋、番茄、土豆，能做什么？"
  向量检索可能不精确，因为"鸡蛋番茄土豆"不是一个菜名
  但倒排索引可以精确找到所有包含这些食材的菜

数据结构：
  {
    "鸡蛋": {
      "recipes": ["番茄炒蛋", "蛋炒饭", "鸡蛋羹"],
      "recipe_ids": ["recipe_01", "recipe_15", "recipe_23"]
    },
    "番茄": {
      "recipes": ["番茄炒蛋", "番茄牛腩", "番茄蛋汤"],
      "recipe_ids": ["recipe_01", "recipe_42", "recipe_08"]
    }
  }
  查交集：鸡蛋 ∩ 番茄 → ["番茄炒蛋"]
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Set, Optional
from src.utils.logger import logger


# ================================================================
# 食材类别扩展映射
# 用户搜大类（如"猪肉"），自动扩展为所有具体品种（五花肉、里脊等）
# 仅包含索引中实际存在的食材键，不存在的键会在查询时自动跳过
# ================================================================
INGREDIENT_EXPANSIONS: Dict[str, List[str]] = {
    "猪肉": [
        "猪肉", "五花肉", "瘦肉", "里脊肉", "猪里脊", "猪里脊肉",
        "猪瘦肉", "猪通脊肉", "通脊肉", "猪后腿肉", "猪前肩肉",
        "猪肉末", "猪肉馅", "肉馅", "肉末", "猪五花肉", "猪颈肉",
        "猪腿肉", "猪外脊肉", "猪前尖肉", "猪肉丸", "猪里脊肉丝",
        "排骨", "猪肋排", "猪精小排", "猪脊骨", "猪棒骨",
        "腊肉", "培根", "火腿", "午餐肉", "猪肘子", "猪蹄",
        "猪肥膘", "猪肘", "红烧肉",
        "五花肉末", "瘦肉末",
    ],
    "鸡肉": [
        "鸡肉", "鸡胸肉", "鸡腿肉", "鸡翅", "鸡腿", "鸡胸", "鸡里脊",
        "鸡翅根", "鸡翅中", "鸡爪", "鸡心", "鸡胗", "鸡肝", "鸡块",
        "鸡", "整鸡", "三黄鸡", "土鸡", "乌鸡", "鸡架",
    ],
    "牛肉": [
        "牛肉", "牛腩", "牛腱", "牛里脊", "牛腱子", "牛腿肉",
        "牛柳", "牛尾", "牛筋", "牛肚", "牛百叶", "肥牛",
        "牛腱子肉", "牛肋条",
    ],
    "羊肉": [
        "羊肉", "羊腿肉", "羊排", "羊里脊", "羊蝎子", "羊腩",
    ],
    "鱼": [
        "鱼", "草鱼", "鲈鱼", "鲤鱼", "鲫鱼", "带鱼", "黑鱼", "鳊鱼",
        "鲢鱼", "鳙鱼", "罗非鱼", "黄鱼", "鲳鱼", "鳕鱼", "三文鱼",
        "巴沙鱼", "龙利鱼", "桂鱼", "鲶鱼", "武昌鱼", "鳜鱼",
        "黄花鱼", "多宝鱼", "鲷鱼", "石斑鱼", "鳝鱼", "泥鳅",
    ],
    "虾": [
        "虾", "虾仁", "大虾", "基围虾", "明虾", "对虾", "小龙虾",
        "虾皮", "虾米", "河虾", "海虾", "阿根廷红虾",
    ],
    "鸡蛋": [
        "鸡蛋", "蛋", "蛋黄", "蛋清", "蛋白", "鹌鹑蛋", "鸭蛋",
    ],
    "蘑菇": [
        "蘑菇", "香菇", "金针菇", "杏鲍菇", "平菇", "口蘑",
        "茶树菇", "蟹味菇", "白玉菇", "海鲜菇", "松茸", "木耳",
        "银耳", "猴头菇", "鸡腿菇",
    ],
    "豆腐": [
        "豆腐", "嫩豆腐", "老豆腐", "北豆腐", "南豆腐", "内酯豆腐",
        "豆腐干", "豆腐皮", "冻豆腐", "卤水豆腐", "豆花",
    ],
    "辣椒": [
        "辣椒", "青椒", "红椒", "螺丝椒", "小米椒", "干辣椒",
        "尖椒", "甜椒", "彩椒", "二荆条", "朝天椒", "杭椒",
        "线椒", "泡椒", "剁椒", "青红椒",
    ],
    "面": [
        "面", "面条", "挂面", "手擀面", "拉面", "方便面", "切面",
        "意面", "意大利面", "乌冬面", "荞麦面", "米粉", "河粉",
    ],
    "白菜": [
        "白菜", "大白菜", "娃娃菜", "小白菜", "圆白菜", "卷心菜",
        "包菜", "洋白菜",
    ],
    "土豆": [
        "土豆", "马铃薯", "洋芋",
    ],
    "番茄": [
        "番茄", "西红柿",
    ],
}


class InvertedIndex:
    """
    食材倒排索引

    使用示例：
        index = InvertedIndex()
        index.build(recipes_data)     # 从结构化数据构建索引
        results = index.search(["鸡蛋", "番茄"])  # 查找同时有鸡蛋和番茄的菜
        index.save("data/processed/inverted_index.json")  # 持久化
    """

    # ================================================================
    # 初始化
    # ================================================================

    def __init__(self):
        """
        初始化倒排索引

        核心数据结构 _index 的格式：
        {
          "鸡蛋": {
            "recipes": ["番茄炒蛋", "蛋炒饭"],
            "recipe_ids": ["recipe_01", "recipe_15"],
            "count": 2
          },
          ...
        }
        """
        # _index: 食材 → 菜谱列表
        self._index: Dict[str, Dict[str, List]] = {}

        # _recipe_count: 总菜谱数
        self._recipe_count: int = 0
        self._recipe_ingredients: Dict[str, List[str]] = {}

        logger.info("倒排索引初始化完成（空索引）")

    # ================================================================
    # 构建索引
    # ================================================================

    def build(self, recipes: List[Dict]) -> None:
        """
        从结构化菜谱数据构建倒排索引

        输入格式（来自 structured_extractor.py 的输出）：
        [
          {
            "id": "recipe_01",
            "name": "番茄炒蛋",
            "ingredients": ["鸡蛋", "番茄", "盐", "糖", "葱"],
            "category": "家常菜",
            ...
          },
          ...
        ]

        构建过程：
        1. 遍历每个菜谱
        2. 提取食材列表
        3. 对每个食材，把菜谱名加到它的列表中
        4. 食材名称归一化（去数量、去括号）

        参数:
            recipes: 结构化菜谱数据列表
        """
        if not recipes:
            logger.warning("build: 菜谱数据为空，跳过索引构建")
            return

        self._recipe_count = len(recipes)
        self._recipe_ingredients = {}
        self._index = {}

        for recipe in recipes:
            recipe_id = recipe.get("id", "")
            recipe_name = recipe.get("name", "")

            if not recipe_id or not recipe_name:
                logger.warning(f"build: 跳过无效菜谱数据: {recipe}")
                continue

            # 提取食材列表
            ingredients = recipe.get("ingredients", [])

            if not ingredients:
                logger.warning(f"build: 菜谱 '{recipe_name}' 没有食材信息")
                continue

            # 对每个食材，加到倒排索引中
            for ingredient in ingredients:
                # 归一化食材名称
                normalized = self._normalize_ingredient(ingredient)
                if not normalized:
                    continue

                # 初始化该食材的条目
                if normalized not in self._index:
                    self._index[normalized] = {
                        "recipes": [],
                        "recipe_ids": [],
                    }

                # 添加菜谱（去重）
                if recipe_name not in self._index[normalized]["recipes"]:
                    self._index[normalized]["recipes"].append(recipe_name)
                    self._index[normalized]["recipe_ids"].append(recipe_id)
                    self._recipe_ingredients[recipe_id] = [
                        self._normalize_ingredient(ing) for ing in ingredients
                        if self._normalize_ingredient(ing)
                    ]

        logger.info(
            f"倒排索引构建完成: "
            f"{len(self._index)} 种食材, "
            f"{self._recipe_count} 道菜谱"
        )

    # ================================================================
    # 食材名称归一化
    # ================================================================

    def _normalize_ingredient(self, ingredient: str) -> str:
        """
        归一化食材名称

        为什么要归一化？
        原始数据中食材写法不统一：
          "鸡蛋 2个"     → "鸡蛋"
          "五花肉 500g"  → "五花肉"
          "生抽（酱油）"  → "生抽"
          "🥚 蛋黄 1颗"  → "蛋黄"

        参数:
            ingredient: 原始食材字符串

        返回:
            归一化后的食材名称

        示例:
            _normalize_ingredient("五花肉 500g") → "五花肉"
            _normalize_ingredient("🥚 蛋黄 1颗") → "蛋黄"
        """
        if not ingredient or not ingredient.strip():
            return ""

        text = ingredient.strip()

        # 第一步：去掉 emoji 表情符号
        # 你的 masterchef 数据里有很多 emoji，如 🥚 🧈 🍋
        text = re.sub(r'[\U0001F000-\U0001FFFF]', '', text)
        text = re.sub(r'[\U00002702-\U000027B0]', '', text)
        text = re.sub(r'[\U0001F300-\U0001F64F]', '', text)
        text = re.sub(r'[\U0001F680-\U0001F6FF]', '', text)
        text = re.sub(r'[\u2600-\u26FF]', '', text)
        text = re.sub(r'[\u2700-\u27BF]', '', text)

        # 第二步：去掉括号内的内容（如 "生抽（酱油）" → "生抽"）
        text = re.sub(r'[（(][^）)]*[）)]', '', text)

        # 第三步：去掉数字和单位（如 "2个"、"500g"、"1颗"）
        text = re.sub(r'\d+', '', text)

        # 第四步：去掉常见量词和单位
        units = ['克', 'g', '毫升', 'ml', '勺', '汤勺', '小勺', '大勺',
                 '个', '颗', '根', '块', '片', '只', '条', '把', '碗',
                 '杯', '适量', '少许', '若干', '一些', 'kg', 'KG', 'G',
                 'ML', 'L', 'l', 'oz', 'lb', '磅']
        for unit in units:
            text = text.replace(unit, '')

        # 第五步：去掉多余空格和标点
        text = re.sub(r"""[，。、；：！？""''【】《》\s]+""", '', text)

        # 第六步：去掉首尾空白
        text = text.strip()

        return text if text else ""

    # ================================================================
    # 搜索
    # ================================================================

    def search(
        self,
        ingredients: List[str],
        mode: str = "intersection",
        top_k: int = 20,
    ) -> List[Dict]:
        """
        根据食材搜索菜谱

        参数:
            ingredients: 用户拥有的食材列表，如 ["鸡蛋", "番茄", "土豆"]
            mode: 搜索模式
                "intersection" = 交集模式：找同时包含所有食材的菜
                "union" = 并集模式：找包含任意一个食材的菜
            top_k: 最多返回多少结果

        返回:
            菜谱列表，按匹配食材数降序排列：
            [
              {
                "name": "番茄炒蛋",
                "id": "recipe_01",
                "matched_ingredients": ["鸡蛋", "番茄"],  # 命中了几个
                "total_ingredients": 5,                    # 这道菜总共有几个食材
                "match_rate": 0.4                          # 匹配率 = 命中/总数
              },
              ...
            ]

        示例:
            results = index.search(["鸡蛋", "番茄"], mode="intersection")
            → [{"name": "番茄炒蛋", "matched_ingredients": ["鸡蛋", "番茄"], ...}]
        """
        if not self._index:
            logger.warning("search: 倒排索引为空，请先调用 build()")
            return []

        if not ingredients:
            logger.warning("search: 食材列表为空")
            return []

        # 第一步：归一化用户输入的食材
        normalized = []
        for ing in ingredients:
            norm = self._normalize_ingredient(ing)
            if norm and norm in self._index:
                normalized.append(norm)

        if not normalized:
            logger.info(f"search: 没有找到匹配的食材: {ingredients}")
            return []

        # 保存原始查询（用于匹配率计算）
        query_ingredients = list(normalized)

        # 第一步半：扩展食材类别（猪肉→五花肉、里脊、排骨等）
        expanded = []
        for ing in normalized:
            expanded.append(ing)
            if ing in INGREDIENT_EXPANSIONS:
                for sub_ing in INGREDIENT_EXPANSIONS[ing]:
                    if sub_ing in self._index and sub_ing not in expanded:
                        expanded.append(sub_ing)
        if len(expanded) > len(normalized):
            logger.info(f"食材扩展: {normalized} → {len(expanded)} 个子类")

        # 第二步：按原始查询分组，每组内做并集（子类是"或"关系），组间按模式做交/并集
        # 例：搜"猪肉, 青椒" → (猪肉∪五花肉∪瘦肉∪...) ∩ (青椒)
        group_sets = []
        for q_ing in query_ingredients:
            group = set()
            if q_ing in self._index:
                group.update(self._index[q_ing]["recipe_ids"])
            if q_ing in INGREDIENT_EXPANSIONS:
                for sub_ing in INGREDIENT_EXPANSIONS[q_ing]:
                    if sub_ing in self._index:
                        group.update(self._index[sub_ing]["recipe_ids"])
            if group:
                group_sets.append(group)

        if not group_sets:
            logger.info(f"search: 食材扩展后无匹配: {ingredients}")
            return []

        # 第三步：根据模式计算最终菜谱集合
        if mode == "intersection":
            final_ids = group_sets[0]
            for s in group_sets[1:]:
                final_ids = final_ids & s
        else:
            final_ids = set()
            for s in group_sets:
                final_ids = final_ids | s

        if not final_ids:
            logger.info(f"search: 交集为空，没有菜同时包含 {normalized}")
            return []

        # 第四步：计算每个菜谱的匹配详情
        results = []
        for recipe_id in final_ids:
            # 找出这个菜谱命中了哪些食材（基于扩展列表）
            matched = []
            for ing in expanded:
                if recipe_id in self._index[ing]["recipe_ids"]:
                    matched.append(ing)

            # 获取菜名（从扩展列表中找）
            recipe_name = ""
            for ing in expanded:
                if recipe_id in self._index[ing]["recipe_ids"]:
                    idx = self._index[ing]["recipe_ids"].index(recipe_id)
                    recipe_name = self._index[ing]["recipes"][idx]
                    break

            # 匹配率：基于原始查询，判断每个原始食材是否被覆盖
            # 例：用户搜"猪肉"，菜谱用"五花肉"→ 匹配率 1.0
            query_matched_count = 0
            for q_ing in query_ingredients:
                if q_ing in INGREDIENT_EXPANSIONS:
                    subs = set(INGREDIENT_EXPANSIONS[q_ing])
                    if subs & set(matched):
                        query_matched_count += 1
                elif q_ing in matched:
                    query_matched_count += 1
            match_rate = query_matched_count / len(query_ingredients) if query_ingredients else 0

            all_ings = self._recipe_ingredients.get(recipe_id, [])
            extra_ings = [ing for ing in all_ings if ing not in matched]
            results.append({
                "name": recipe_name,
                "id": recipe_id,
                "matched_ingredients": matched,
                "extra_ingredients": extra_ings,
                "all_ingredients": all_ings,
                "match_rate": round(match_rate, 2),
            })

        # 第五步：按匹配率降序 + 菜名升序（保证每次结果稳定一致）
        results.sort(key=lambda x: (-x["match_rate"], x["name"]))

        # 限制返回数量
        results = results[:top_k]

        logger.info(
            f"倒排索引搜索: 食材={normalized}"
            f"{' (扩展'+str(len(expanded))+'个子类)' if len(expanded) > len(normalized) else ''}"
            f", 模式={mode}, 结果数={len(results)}"
        )
        return results

    # ================================================================
    # 查询辅助
    # ================================================================

    def get_ingredients_list(self) -> List[str]:
        """
        获取索引中所有食材名称

        用途：前端展示"有哪些食材可以选"
        """
        return sorted(self._index.keys())

    def get_recipes_for_ingredient(self, ingredient: str) -> List[str]:
        """
        查询某个食材能做什么菜

        参数:
            ingredient: 食材名称

        返回:
            包含该食材的菜谱名列表

        示例:
            index.get_recipes_for_ingredient("鸡蛋")
            → ["番茄炒蛋", "蛋炒饭", "鸡蛋羹", "蒸水蛋", ...]
        """
        normalized = self._normalize_ingredient(ingredient)
        if normalized in self._index:
            return self._index[normalized]["recipes"]
        return []

    def get_index_stats(self) -> Dict:
        """
        获取索引统计信息
        """
        return {
            "total_ingredients": len(self._index),
            "total_recipes": self._recipe_count,
            "avg_recipes_per_ingredient": round(
                self._recipe_count / max(len(self._index), 1), 1
            ),
        }

    # ================================================================
    # 持久化
    # ================================================================

    def save(self, file_path: str) -> None:
        """
        保存倒排索引到 JSON 文件

        为什么要持久化？
        倒排索引构建需要遍历所有菜谱，耗时较长
        保存到 JSON 后，下次启动直接加载，几秒钟就恢复

        参数:
            file_path: 保存路径，如 "data/processed/inverted_index.json"
        """
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "recipe_count": self._recipe_count,
            "index": self._index,
            "recipe_ingredients": self._recipe_ingredients,
        }

        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        logger.info(f"倒排索引已保存: {file_path} ({len(self._index)} 种食材)")

    def load(self, file_path: str) -> bool:
        """
        从 JSON 文件加载倒排索引

        参数:
            file_path: JSON 文件路径

        返回:
            True 加载成功，False 文件不存在或格式错误
        """
        file_path = Path(file_path)

        if not file_path.exists():
            logger.warning(f"load: 文件不存在: {file_path}")
            return False

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            self._recipe_count = data.get("recipe_count", 0)
            self._index = data.get("index", {})
            self._recipe_ingredients = data.get("recipe_ingredients", {})

            logger.info(
                f"倒排索引加载成功: {file_path} "
                f"({len(self._index)} 种食材, {self._recipe_count} 道菜谱)"
            )
            return True

        except Exception as e:
            logger.error(f"load: 加载失败: {e}")
            return False