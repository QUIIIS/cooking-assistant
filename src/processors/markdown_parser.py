"""
Markdown 菜谱解析器

把 Markdown 格式的菜谱文件解析成结构化数据

支持两种格式：
  格式A（HowToCook 项目）：
    # 宫保鸡丁的做法
    ## 必备原料和工具
    ## 计算
    ## 操作
    ### 简易版本
    ### 进阶版本
    ## 附加内容

  格式B（masterchef 项目）：
    # 丝滑荷兰酱
    所属菜系：其他
    烹饪难度：⭐⭐⭐⭐
    ## 食材与调味品
    ## 厨具与设备
    ## 制作步骤
    ## 健康建议

解析结果：
  {
    "title": "宫保鸡丁",
    "sections": [
      {"heading": "必备原料和工具", "level": 2, "content": "...", "type": "ingredients"},
      {"heading": "操作", "level": 2, "content": "...", "type": "steps"},
      ...
    ],
    "body_text": "这道川味名菜...",
    "images": ["./宫保鸡丁.jpg"],
  }
"""

import re
from typing import List, Dict, Optional, Tuple
from src.utils.logger import logger


class MarkdownParser:
    """
    Markdown 菜谱解析器

    使用示例：
        parser = MarkdownParser()
        result = parser.parse(md_content)
        print(result["title"])       # "宫保鸡丁"
        print(len(result["sections"]))  # 4
    """

    # ================================================================
    # 章节类型映射表
    # 把各种可能的标题文字映射到统一类型
    # ================================================================

    # 食材相关章节的标题关键词
    INGREDIENT_KEYWORDS = [
        "食材", "原料", "必备原料", "调味品", "调味", "用料",
        "材料", "配料", "准备",
    ]

    # 厨具相关章节的标题关键词
    TOOL_KEYWORDS = [
        "厨具", "工具", "设备", "器具", "锅具", "餐具",
    ]

    # 步骤相关章节的标题关键词
    STEP_KEYWORDS = [
        "步骤", "操作", "做法", "制作", "方法", "过程",
        "烹饪", "流程",
    ]

    # 小贴士相关章节的标题关键词
    TIP_KEYWORDS = [
        "小贴士", "提示", "技巧", "注意", "关键点", "要点",
        "秘诀", "窍门", "附加内容", "附加", "备注",
    ]

    # 健康相关章节的标题关键词
    HEALTH_KEYWORDS = [
        "健康", "营养", "卡路里", "热量", "建议", "禁忌",
    ]

    # 用量相关章节的标题关键词
    QUANTITY_KEYWORDS = [
        "计算", "用量", "份量", "分量", "比例",
    ]

    # ================================================================
    # 主解析函数
    # ================================================================

    def parse(self, md_content: str) -> Dict:
        """
        解析 Markdown 菜谱内容

        完整流程：
        1. 提取 `#` 标题 → 菜名
        2. 提取图片引用 → 图片列表
        3. 按 `##` 拆分 → 章节列表
        4. 识别每个章节的类型 → 食材/步骤/小贴士...
        5. 提取元数据行（菜系、难度等）

        参数:
            md_content: Markdown 文件内容字符串

        返回:
            结构化字典：
            {
              "title": "宫保鸡丁",
              "title_raw": "宫保鸡丁的做法",
              "sections": [
                {
                  "heading": "必备原料和工具",
                  "level": 2,
                  "content": "- 手枪腿...",
                  "type": "ingredients"
                },
                ...
              ],
              "body_text": "这道川味名菜...",
              "images": ["./宫保鸡丁.jpg"],
              "metadata_lines": ["所属菜系：其他", "烹饪难度：⭐⭐⭐⭐"],
            }
        """
        if not md_content or not md_content.strip():
            logger.warning("parse: 内容为空")
            return self._empty_result()

        # 第一步：按行分割
        lines = md_content.split("\n")

        # 第二步：提取一级标题（菜名）
        title, title_raw = self._extract_title(lines)

        # 第三步：提取图片引用
        images = self._extract_images(md_content)

        # 第四步：提取元数据行（`#` 标题和 `##` 标题之间的 key-value 行）
        metadata_lines = self._extract_metadata_lines(lines)

        # 第五步：按 `##` 标题拆分成章节
        sections = self._split_sections(lines)

        # 第六步：识别每个章节的类型
        for section in sections:
            section["type"] = self._classify_section(section["heading"])

        # 第七步：提取正文（第一个 `##` 之前的内容，不含标题行）
        body_text = self._extract_body_text(lines)

        result = {
            "title": title,
            "title_raw": title_raw,
            "sections": sections,
            "body_text": body_text,
            "images": images,
            "metadata_lines": metadata_lines,
        }

        logger.debug(
            f"解析完成: 菜名={title}, "
            f"章节数={len(sections)}, "
            f"图片数={len(images)}"
        )
        return result

    # ================================================================
    # 标题提取
    # ================================================================

    def _extract_title(self, lines: List[str]) -> Tuple[str, str]:
        """
        从 Markdown 中提取一级标题作为菜名

        处理各种标题格式：
          "# 宫保鸡丁的做法" → title="宫保鸡丁", raw="宫保鸡丁的做法"
          "# 丝滑荷兰酱"     → title="丝滑荷兰酱", raw="丝滑荷兰酱"
          "# 红烧肉"         → title="红烧肉", raw="红烧肉"

        标题清理规则：
          - 去掉 "的做法"、"的制作方法" 等后缀
          - 去掉开头的数字编号（如 "1_丝滑荷兰酱" → "丝滑荷兰酱"）

        参数:
            lines: 文件内容按行分割的列表

        返回:
            (干净的菜名, 原始标题文本)
        """
        for line in lines:
            stripped = line.strip()

            # 匹配 `# 标题` 格式（注意：不是 `##`，那是二级标题）
            if stripped.startswith("# ") and not stripped.startswith("## "):
                raw_title = stripped[2:].strip()
                clean_title = self._clean_title(raw_title)
                return clean_title, raw_title

        # 如果没找到 `#` 标题，返回空
        logger.warning("_extract_title: 未找到一级标题")
        return "", ""

    def _clean_title(self, title: str) -> str:
        """
        清理菜名

        去掉无关后缀和前缀，提取纯菜名

        示例:
          "宫保鸡丁的做法"       → "宫保鸡丁"
          "1_丝滑荷兰酱"         → "丝滑荷兰酱"
          "红烧肉的制作方法"     → "红烧肉"
          "番茄炒蛋（2人份）"    → "番茄炒蛋"
        """
        # 去掉开头的数字编号和下划线
        title = re.sub(r'^\d+[._\-\s]+', '', title)

        # 去掉括号内的内容
        title = re.sub(r'[（(][^）)]*[）)]', '', title)

        # 去掉常见后缀
        suffixes = [
            "的做法", "的制作方法", "的家常做法", "的详细做法",
            "怎么做", "如何做", "的制作", "做法",
        ]
        for suffix in suffixes:
            if title.endswith(suffix):
                title = title[:-len(suffix)]
                break

        return title.strip()

    # ================================================================
    # 图片提取
    # ================================================================

    def _extract_images(self, md_content: str) -> List[str]:
        """
        提取 Markdown 中的图片引用

        Markdown 图片语法：![alt text](path/to/image.jpg)

        示例:
          输入: "![宫保鸡丁](./宫保鸡丁.jpg)"
          输出: ["./宫保鸡丁.jpg"]

        参数:
            md_content: 完整的 Markdown 内容

        返回:
            图片路径列表
        """
        # 正则匹配 ![任意文字](路径)
        pattern = r'!$$.*?$$$(.*?)$'
        images = re.findall(pattern, md_content)
        return images

    # ================================================================
    # 元数据行提取
    # ================================================================

    def _extract_metadata_lines(self, lines: List[str]) -> List[str]:
        """
        提取元数据行

        什么是元数据行？
        在 `#` 标题和 `##` 第一个二级标题之间，
        以 key:value 格式写的行，如：
          所属菜系：其他
          烹饪难度：⭐⭐⭐⭐
          预估烹饪难度：★★★★
          预估卡路里：1790 大卡

        参数:
            lines: 按行分割的内容

        返回:
            元数据行列表
        """
        metadata_lines = []
        found_h1 = False
        found_h2 = False

        for line in lines:
            stripped = line.strip()

            # 跳过空行
            if not stripped:
                continue

            # 标记：找到了一级标题
            if stripped.startswith("# ") and not stripped.startswith("## "):
                found_h1 = True
                continue

            # 标记：找到了二级标题，停止收集
            if stripped.startswith("## "):
                found_h2 = True
                break

            # 在 h1 和 h2 之间的行，收集作为元数据
            if found_h1 and not found_h2:
                # 判断是否是 key:value 格式
                # 包含 "：" 或 ":" 且不是 Markdown 语法
                if ("：" in stripped or ":" in stripped) and not stripped.startswith("!"):
                    metadata_lines.append(stripped)

        return metadata_lines

    # ================================================================
    # 章节拆分
    # ================================================================

    def _split_sections(self, lines: List[str]) -> List[Dict]:
        """
        按 `##` 二级标题拆分成章节

        拆分逻辑：
        1. 扫描每一行
        2. 遇到 `##` 标题 → 开始新章节
        3. 遇到下一个 `##` 标题 → 结束当前章节，开始下一个
        4. 标题之间的内容属于当前章节

        示例输入:
          ## 必备原料和工具
          - 手枪腿
          - 大葱
          ## 操作
          1. 切丁
          2. 腌制

        示例输出:
          [
            {"heading": "必备原料和工具", "level": 2, "content": "- 手枪腿\n- 大葱\n"},
            {"heading": "操作", "level": 2, "content": "1. 切丁\n2. 腌制\n"},
          ]

        参数:
            lines: 按行分割的内容

        返回:
            章节列表
        """
        sections = []
        current_heading = ""
        current_level = 0
        current_content_lines = []

        for line in lines:
            stripped = line.strip()

            # 检测是否是标题行（## 或 ### 开头）
            heading_match = re.match(r'^(#{2})\s+(.+)', stripped)

            emoji_match = re.match(
                r'^(?:#{3}\s+)?[\U0001F300-\U0001FAFF\u2600-\u27BF\u2700-\u27BF\u2300-\u23FF\u2B00-\u2BFF]'
                r'(?:\uFE0F)?\s*\*{0,2}(.+?)\*{0,2}\s*$',
                stripped
            )

            if heading_match:
                if current_heading and current_content_lines:
                    sections.append({
                        "heading": current_heading,
                        "level": current_level,
                        "content": "\n".join(current_content_lines).strip(),
                    })

                hashes = heading_match.group(1)
                current_level = len(hashes)
                current_heading = heading_match.group(2).strip()
                current_content_lines = []

            elif emoji_match:
                emoji_heading = emoji_match.group(1).strip()
                heading_keywords = [
                    '食材', '调味品', '调味', '调料', '佐料', '配料',
                    '厨具', '工具', '设备', '器皿', '用具',
                    '制作步骤', '步骤', '做法', '烹饪方法', '烹饪步骤',
                    '健康建议', '小贴士', '提示', '备注', '注意事项',
                ]
                is_real_heading = any(
                    emoji_heading == kw or kw in emoji_heading
                    for kw in heading_keywords
                )
                if is_real_heading:
                    if current_heading and current_content_lines:
                        sections.append({
                            "heading": current_heading,
                            "level": current_level,
                            "content": "\n".join(current_content_lines).strip(),
                        })
                    current_heading = emoji_heading
                    current_level = 3
                    current_content_lines = []
                else:
                    current_content_lines.append(line)

            else:
                # 不是标题行，追加到当前章节的内容中
                if current_heading:
                    current_content_lines.append(line)

        # 保存最后一个章节
        if current_heading and current_content_lines:
            sections.append({
                "heading": current_heading,
                "level": current_level,
                "content": "\n".join(current_content_lines).strip(),
            })

        return sections

    # ================================================================
    # 章节类型识别
    # ================================================================

    def _classify_section(self, heading: str) -> str:
        """
        根据标题文字识别章节类型

        类型列表：
          "ingredients"  → 食材清单
          "tools"        → 厨具设备
          "steps"        → 制作步骤
          "tips"         → 小贴士/技巧
          "health"       → 健康建议
          "quantity"     → 用量计算
          "other"        → 其他

        参数:
            heading: 章节标题，如 "必备原料和工具"

        返回:
            章节类型字符串

        示例:
            _classify_section("必备原料和工具") → "ingredients"
            _classify_section("制作步骤")       → "steps"
            _classify_section("操作")           → "steps"
        """
        heading_lower = heading.lower()

        # 按优先级检查：步骤 > 食材 > 厨具 > 用量 > 小贴士 > 健康
        # 优先级顺序很重要，因为有些标题可能同时匹配多个关键词

        if self._match_keywords(heading_lower, self.STEP_KEYWORDS):
            return "steps"

        if self._match_keywords(heading_lower, self.INGREDIENT_KEYWORDS):
            return "ingredients"

        if self._match_keywords(heading_lower, self.TOOL_KEYWORDS):
            return "tools"

        if self._match_keywords(heading_lower, self.QUANTITY_KEYWORDS):
            return "quantity"

        if self._match_keywords(heading_lower, self.TIP_KEYWORDS):
            return "tips"

        if self._match_keywords(heading_lower, self.HEALTH_KEYWORDS):
            return "health"

        return "other"

    def _match_keywords(self, text: str, keywords: List[str]) -> bool:
        """
        检查文本是否包含任意关键词

        参数:
            text: 要检查的文本（已转小写）
            keywords: 关键词列表

        返回:
            True 如果包含任意关键词
        """
        for keyword in keywords:
            if keyword in text:
                return True
        return False

    # ================================================================
    # 正文提取
    # ================================================================

    def _extract_body_text(self, lines: List[str]) -> str:
        """
        提取正文（`#` 标题之后，第一个 `##` 标题之前的内容）

        这段内容通常是菜谱的简介描述，如：
          "这道川味名菜以糊辣荔枝味见长..."

        参数:
            lines: 按行分割的内容

        返回:
            正文文本
        """
        body_lines = []
        found_h1 = False

        for line in lines:
            stripped = line.strip()

            # 遇到二级标题，正文结束
            if stripped.startswith("## "):
                break

            # 一级标题后开始收集
            if found_h1:
                # 跳过空行和元数据行（包含 "：" 的行）
                if not stripped:
                    continue
                # 跳过图片引用
                if stripped.startswith("!["):
                    continue
                body_lines.append(stripped)

            # 标记一级标题已找到
            if stripped.startswith("# ") and not stripped.startswith("## "):
                found_h1 = True
                continue

        return "\n".join(body_lines).strip()

    # ================================================================
    # 辅助函数
    # ================================================================

    def _empty_result(self) -> Dict:
        """返回空的解析结果"""
        return {
            "title": "",
            "title_raw": "",
            "sections": [],
            "body_text": "",
            "images": [],
            "metadata_lines": [],
        }

    def get_sections_by_type(self, parsed: Dict, section_type: str) -> List[Dict]:
        """
        从解析结果中提取指定类型的章节

        用途：快速获取"只有食材"或"只有步骤"的内容

        参数:
            parsed: parse() 的返回结果
            section_type: 章节类型，如 "ingredients"、"steps"

        返回:
            匹配的章节列表

        示例:
            result = parser.parse(md_content)
            ingredients = parser.get_sections_by_type(result, "ingredients")
            for sec in ingredients:
                print(sec["content"])
        """
        return [
            section for section in parsed.get("sections", [])
            if section.get("type") == section_type
        ]

    def get_section_by_heading(self, parsed: Dict, heading: str) -> Optional[Dict]:
        """
        从解析结果中按标题精确查找章节

        参数:
            parsed: parse() 的返回结果
            heading: 标题文字，如 "操作"

        返回:
            匹配的章节，如果没找到返回 None
        """
        for section in parsed.get("sections", []):
            if section.get("heading") == heading:
                return section
        return None