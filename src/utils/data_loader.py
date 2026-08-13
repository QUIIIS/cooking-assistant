"""
数据加载工具模块
负责遍历文件夹、读取文件、批量加载数据
"""

from pathlib import Path
from typing import List, Optional
from src.utils.logger import logger


def get_project_root() -> Path:
    """
    获取项目根目录的绝对路径

    为什么需要这个函数？
    项目可能在不同电脑上运行，硬编码路径会出问题
    比如：
      你的电脑：C:/Users/张梓良/cooking-assistant
      服务器：  /home/app/cooking-assistant
    这个函数自动找到根目录，不依赖具体路径

    工作原理：
      当前文件在 src/utils/data_loader.py
      往上两层就是项目根目录
      Path(__file__) = .../cooking-assistant/src/utils/data_loader.py
      .parent = .../cooking-assistant/src/utils
      .parent.parent = .../cooking-assistant  ← 根目录

    返回:
        项目根目录的 Path 对象
    """
    # __file__ 是当前文件的绝对路径
    # .parent 是所在目录，两次 .parent 回到项目根目录
    return Path(__file__).parent.parent.parent


def find_markdown_files(
    directory: str,
    recursive: bool = True,
) -> List[Path]:
    """
    扫描指定目录下所有 .md 文件

    你的数据来源：
      HowToCook-master: dishes/meat_dish/宫保鸡丁/宫保鸡丁.md
      masterchef-skill: recipe/1_丝滑荷兰酱.md

    这个函数会递归找到所有 .md 文件，不管目录结构多深

    参数:
        directory: 要扫描的目录路径（可以是相对路径或绝对路径）
        recursive: 是否递归扫描子目录（默认True，扫描所有子文件夹）

    返回:
        .md 文件的 Path 对象列表，按文件名排序

    示例:
        files = find_markdown_files("./data/markdown/原始数据")
        for f in files:
            print(f.name)  # 宫保鸡丁.md, 丝滑荷兰酱.md, ...
    """
    # 第一步：把字符串路径转为 Path 对象
    dir_path = Path(directory)

    # 第二步：检查目录是否存在
    if not dir_path.exists():
        logger.error(f"目录不存在: {directory}")
        return []

    # 第三步：递归查找所有 .md 文件
    # **/*.md 的含义：
    #   **  = 匹配任意层级的子目录
    #   *.md = 匹配所有 .md 扩展名的文件
    if recursive:
        files = list(dir_path.glob("**/*.md"))
    else:
        files = list(dir_path.glob("*.md"))

    # 第四步：过滤掉隐藏文件和临时文件
    # 有些编辑器会生成临时文件，比如：
    #   .~宫保鸡丁.md  (Vim临时文件)
    #   ~$宫保鸡丁.md  (Word临时文件)
    # 这些要排除，不然解析时会报错
    files = [
        f for f in files
        if not f.name.startswith(".") and not f.name.startswith("~")
    ]

    # 第五步：按文件名排序，方便查看进度
    files.sort(key=lambda x: x.name)

    logger.info(f"在 {directory} 中找到 {len(files)} 个 Markdown 文件")
    return files


def read_markdown_file(file_path: Path) -> Optional[str]:
    """
    读取单个 Markdown 文件的内容

    你的文件是 UTF-8 编码的。之前你用 type 命令读取时出现乱码，
    就是因为 Windows 默认用 GBK 编码读取，而文件是 UTF-8 编码。
    这个函数用 UTF-8 读取，彻底解决乱码问题。

    参数:
        file_path: Markdown 文件的 Path 对象

    返回:
        文件内容字符串，如果读取失败返回 None

    示例:
        content = read_markdown_file(Path("宫保鸡丁.md"))
        if content:
            print(content[:50])  # 显示前50个字符
    """
    try:
        # 用 UTF-8 编码读取文件，中文不会乱码
        content = file_path.read_text(encoding="utf-8")

        # 跳过空文件（只有空白字符的文件）
        if not content.strip():
            logger.warning(f"文件为空，跳过: {file_path.name}")
            return None

        logger.debug(f"成功读取: {file_path.name} ({len(content)} 字符)")
        return content

    except UnicodeDecodeError:
        # 情况1：UTF-8 读不了，说明文件可能是其他编码
        # 尝试 GBK（Windows 中文环境有时用这个编码）
        logger.warning(f"UTF-8 读取失败，尝试 GBK 编码: {file_path.name}")
        try:
            content = file_path.read_text(encoding="gbk")
            logger.info(f"GBK 编码读取成功: {file_path.name}")
            return content
        except Exception as e:
            logger.error(f"GBK 也读取失败: {file_path.name}, 错误: {e}")
            return None

    except FileNotFoundError:
        # 情况2：文件不存在（可能被删除了）
        logger.error(f"文件不存在: {file_path}")
        return None

    except PermissionError:
        # 情况3：没有读取权限
        logger.error(f"没有权限读取文件: {file_path}")
        return None

    except Exception as e:
        # 情况4：其他未知错误
        logger.error(f"读取文件失败: {file_path.name}, 错误类型: {type(e).__name__}, 详细信息: {e}")
        return None


def load_all_recipes(directory: str) -> List[dict]:
    """
    批量加载目录下所有菜谱文件

    这是给外部调用的主函数，一次性完成：
    1. 扫描目录 → 找到所有 .md 文件
    2. 逐个读取 → 获得文件内容
    3. 打包返回 → 每个文件的内容和路径信息

    参数:
        directory: 菜谱 Markdown 文件所在的目录

    返回:
        列表，每个元素是一个字典：
        [
            {
                "file_path": "C:/.../宫保鸡丁.md",
                "file_name": "宫保鸡丁.md",
                "content": "# 宫保鸡丁的做法\n\n这道川味名菜...",
                "parent_dir": "meat_dish"  (从文件夹名拿到的分类)
            },
            ...
        ]

    示例:
        recipes = load_all_recipes("./data/markdown/原始数据")
        print(f"加载了 {len(recipes)} 个菜谱")
        for recipe in recipes:
            print(f"- {recipe['file_name']} ({recipe['parent_dir']})")
    """
    # 第一步：找到所有 .md 文件
    md_files = find_markdown_files(directory)

    if not md_files:
        logger.warning(f"在 {directory} 中没有找到任何 Markdown 文件")
        return []

    # 第二步：逐个读取文件内容
    recipes = []
    success_count = 0
    fail_count = 0

    for file_path in md_files:
        content = read_markdown_file(file_path)

        if content is not None:
            # 读取成功，打包信息
            recipe_info = {
                "file_path": str(file_path),           # 文件完整路径
                "file_name": file_path.name,           # 文件名（如：宫保鸡丁.md）
                "content": content,                    # 文件内容
                "parent_dir": file_path.parent.name,   # 所在文件夹名（如：meat_dish）
            }
            recipes.append(recipe_info)
            success_count += 1
        else:
            fail_count += 1

    logger.info(f"加载完成: 成功 {success_count} 个, 失败 {fail_count} 个")
    return recipes