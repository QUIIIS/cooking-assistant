# ================================================================
# 文件名: ingest_data.py
# 功能: 数据导入脚本，将 Markdown 菜谱文件批量解析→结构化→分块→
#       向量化→存入向量库和倒排索引，是整个系统的数据初始化入口。
# ================================================================

"""
数据导入脚本

使用方式: python scripts/ingest_data.py --data_dir "dir1" "dir2" "dir3"

流程:
  MD文件 → MarkdownParser → MetadataExtractor → StructuredExtractor
  → Chunker → EmbeddingService → VectorStore + InvertedIndex + BM25
"""

import sys
import json
import argparse
from pathlib import Path
from typing import List, Dict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.logger import logger, setup_logger
from src.utils.data_loader import load_all_recipes
from src.processors.markdown_parser import MarkdownParser
from src.processors.metadata_extractor import MetadataExtractor
from src.processors.structured_extractor import StructuredExtractor
from src.processors.chunker import Chunker
from src.llm.client import LLMClient
from src.database.embeddings import EmbeddingService
from src.database.vector_store import VectorStore
from src.database.inverted_index import InvertedIndex
from src.retrieval.keyword_search import BM25Retriever


class DataIngestionPipeline:
    """数据导入管线"""

    def __init__(self):
        self.parser = MarkdownParser()
        self.meta_extractor = MetadataExtractor()
        self.structured_extractor = StructuredExtractor()
        self.chunker = Chunker(max_chunk_length=512)
        self.llm_client = LLMClient()
        self.embedding_service = EmbeddingService(self.llm_client)
        self.vector_store = VectorStore()
        self.inverted_index = InvertedIndex()
        self.bm25_retriever = BM25Retriever()

    # ================================================================
    # 主流程
    # ================================================================

    def run(self, data_dirs: List[str], output_dir: str = "data/processed",
            batch_size: int = 20, skip_existing: bool = False) -> Dict:
        """
        执行完整数据导入

        Args:
            data_dirs: Markdown 菜谱数据目录列表（支持多个目录）
            output_dir: 结构化数据输出目录
            batch_size: 向量化批次大小
            skip_existing: 是否跳过已有向量

        Returns:
            统计信息字典
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        stats = {"total_files": 0, "parsed": 0, "structured": 0,
                 "chunked": 0, "vectorized": 0, "indexed": 0}

        # 第一步：从所有目录加载 MD 文件
        logger.info("=" * 60)
        logger.info("第一步：加载 Markdown 文件...")
        all_md_files = []
        for data_dir in data_dirs:
            data_path = Path(data_dir)
            if not data_path.exists():
                logger.warning(f"数据目录不存在，跳过: {data_dir}")
                continue
            md_files = load_all_recipes(str(data_path))
            logger.info(f"  {data_dir}: {len(md_files)} 个文件")
            all_md_files.extend(md_files)

        stats["total_files"] = len(all_md_files)
        logger.info(f"共找到 {len(all_md_files)} 个 Markdown 文件")

        if not all_md_files:
            return stats

        # 第二步：解析 + 结构化 + 分块
        logger.info("=" * 60)
        logger.info("第二步：解析并结构化...")
        recipes, all_chunks = self._parse_and_structure(all_md_files)
        stats["parsed"] = len(all_md_files)
        stats["structured"] = len(recipes)
        stats["chunked"] = len(all_chunks)
        logger.info(f"结构化菜谱: {len(recipes)}, 分块: {len(all_chunks)}")

        # 第三步：保存结构化数据
        logger.info("=" * 60)
        logger.info("第三步：保存结构化数据...")
        self._save_structured(recipes, all_chunks, output_path)

        # 第四步：向量化
        logger.info("=" * 60)
        logger.info("第四步：向量化...")
        if skip_existing and self.vector_store.count() > 0:
            logger.info(f"跳过向量化，已有 {self.vector_store.count()} 条记录")
        else:
            self._vectorize_chunks(all_chunks, batch_size)
            stats["vectorized"] = len(all_chunks)

        # 第五步：构建倒排索引
        logger.info("=" * 60)
        logger.info("第五步：构建倒排索引...")
        self.inverted_index.build(recipes)
        self.inverted_index.save(str(output_path / "inverted_index.json"))
        stats["indexed"] = self.inverted_index.get_index_stats().get("total_ingredients", 0)

        # 第六步：构建 BM25 索引
        logger.info("=" * 60)
        logger.info("第六步：构建 BM25 索引...")
        self.bm25_retriever.build(all_chunks)
        logger.info(f"BM25 索引: {len(all_chunks)} 文档")

        logger.info("=" * 60)
        logger.info(f"✅ 数据导入完成！统计: {stats}")
        return stats

    # ================================================================
    # 解析和结构化
    # ================================================================

    def _parse_and_structure(self, md_files: List[Dict]) -> tuple:
        """解析所有 MD 文件并生成结构化数据和分块"""
        recipes = []
        all_chunks = []

        for i, md_file in enumerate(md_files):
            content = md_file.get("content", "")
            file_name = md_file.get("file_name", "")
            parent_dir = md_file.get("parent_dir", "")

            if not content:
                continue

            # 解析 MD
            parsed = self.parser.parse(content)
            if not parsed or not parsed.get("title"):
                logger.warning(f"解析失败: {file_name}")
                continue

            # 提取元数据
            metadata = self.meta_extractor.extract(parsed, file_name, parent_dir)

            # 结构化
            recipe = self.structured_extractor.extract(parsed, metadata, file_name)
            if not recipe:
                continue

            recipes.append(recipe)

            # 分块
            chunks = self.chunker.chunk_recipe(recipe)
            all_chunks.extend(chunks)

            if (i + 1) % 50 == 0:
                logger.info(f"进度: {i + 1}/{len(md_files)}")

        return recipes, all_chunks

    # ================================================================
    # 保存结构化数据
    # ================================================================

    def _save_structured(self, recipes: List[Dict], chunks: List[Dict],
                         output_path: Path) -> None:
        """保存结构化数据和分块到 JSON"""
        # 保存菜谱（不含 chunks）
        recipes_save = []
        for r in recipes:
            r_copy = {k: v for k, v in r.items() if k != "chunks"}
            recipes_save.append(r_copy)

        recipes_path = output_path / "recipes_structured.json"
        with open(recipes_path, "w", encoding="utf-8") as f:
            json.dump(recipes_save, f, ensure_ascii=False, indent=2)
        logger.info(f"结构化数据已保存: {recipes_path}")

        # 保存分块
        chunks_path = output_path / "chunks.json"
        with open(chunks_path, "w", encoding="utf-8") as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)
        logger.info(f"分块数据已保存: {chunks_path}")

    # ================================================================
    # 向量化
    # ================================================================

    def _vectorize_chunks(self, chunks: List[Dict], batch_size: int) -> None:
        """批量向量化分块并存入向量库"""
        if not chunks:
            return

        # 检查是否已有数据
        existing_count = self.vector_store.count()
        if existing_count > 0:
            logger.info(f"向量库已有 {existing_count} 条记录，将增量添加")

        # 按 chunk_id 去重（不同数据集可能有相同菜谱）
        seen_ids = set()
        deduped = []
        dup_count = 0
        for c in chunks:
            cid = c["chunk_id"]
            if cid not in seen_ids:
                seen_ids.add(cid)
                deduped.append(c)
            else:
                dup_count += 1
        if dup_count > 0:
            logger.info(f"去重: {dup_count} 个重复分块已跳过")
            chunks = deduped

        texts = [c["text"] for c in chunks]
        metadatas = [{
            "chunk_id": c["chunk_id"],
            "type": c["type"],
            "recipe_id": c["recipe_id"],
            "recipe_name": c["recipe_name"],
            **c.get("metadata", {}),
        } for c in chunks]
        ids = [c["chunk_id"] for c in chunks]

        total = len(texts)
        for i in range(0, total, batch_size):
            batch_texts = texts[i:i + batch_size]
            batch_metadatas = metadatas[i:i + batch_size]
            batch_ids = ids[i:i + batch_size]

            logger.info(f"向量化: {min(i + batch_size, total)}/{total}")

            vectors = self.embedding_service.embed_texts(
                batch_texts, batch_size=batch_size, show_progress=False
            )

            self.vector_store.add_documents(
                texts=batch_texts,
                vectors=vectors,
                metadatas=batch_metadatas,
                ids=batch_ids,
            )

        logger.info(f"向量化完成: {total} 条记录已入库")


def main():
    parser = argparse.ArgumentParser(description="菜谱数据导入工具")
    parser.add_argument("--data_dir", type=str, nargs="+", required=True,
                        help="Markdown 菜谱数据目录（支持多个）")
    parser.add_argument("--output_dir", type=str, default="data/processed",
                        help="输出目录")
    parser.add_argument("--batch_size", type=int, default=20,
                        help="向量化批次大小")
    parser.add_argument("--skip_existing", action="store_true",
                        help="如果向量库已有数据则跳过向量化")

    args = parser.parse_args()

    setup_logger()
    pipeline = DataIngestionPipeline()
    stats = pipeline.run(
        data_dirs=args.data_dir,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        skip_existing=args.skip_existing,
    )

    print("\n" + "=" * 60)
    print("导入统计:")
    print(f"  MD文件: {stats.get('total_files', 0)}")
    print(f"  结构化菜谱: {stats.get('structured', 0)}")
    print(f"  分块: {stats.get('chunked', 0)}")
    print(f"  向量化: {stats.get('vectorized', 0)}")
    print(f"  索引食材: {stats.get('indexed', 0)}")
    print("=" * 60)


if __name__ == "__main__":
    main()