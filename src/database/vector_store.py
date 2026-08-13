"""
向量数据库模块
基于 ChromaDB 存储和检索菜谱向量

ChromaDB 是什么？
  一个轻量级的向量数据库，用于存储文本的向量表示
  可以理解为"专门存向量的数据库"，支持相似度搜索

工作原理：
  存入：菜谱文本 → Embedding API → 向量 → ChromaDB
  检索：用户问题 → Embedding API → 向量 → ChromaDB 找最相似

为什么不用 FAISS？
  FAISS 是 Facebook 的向量检索库，更快但更底层
  ChromaDB 自带持久化、元数据过滤、易用性更好
  对于菜谱数量（几百到几千条），ChromaDB 完全够用
"""

import chromadb
from pathlib import Path
from typing import List, Dict, Optional, Any
from chromadb.config import Settings as ChromaSettings
from src.utils.logger import logger


class VectorStore:
    """
    ChromaDB 向量存储

    使用示例：
        store = VectorStore(persist_dir="./data/chroma_db")
        store.add_documents(texts=["红烧肉做法..."], vectors=[...], metadatas=[...])
        results = store.search(query_vector=[...], top_k=5)
    """

    # ================================================================
    # 初始化
    # ================================================================

    def __init__(
        self,
        persist_dir: str = "./data/chroma_db",
        collection_name: str = "cooking_recipes",
    ):
        """
        初始化向量存储

        参数:
            persist_dir: ChromaDB 数据持久化目录
                        数据存在这里，重启后不会丢失
            collection_name: 集合名称（相当于数据库的"表"）
                            "cooking_recipes" = 菜谱集合
        """
        # 第一步：确保存储目录存在
        persist_path = Path(persist_dir)
        persist_path.mkdir(parents=True, exist_ok=True)

        # 第二步：创建 ChromaDB 客户端
        # PersistentClient = 持久化模式，数据存磁盘
        # 还有 ephemeral 模式（内存模式，重启丢失），不推荐
        self._client = chromadb.PersistentClient(
            path=str(persist_path),
            settings=ChromaSettings(
                # 匿名模式：不需要登录认证
                anonymized_telemetry=False,
                # 允许重置数据库（开发阶段用）
                allow_reset=True,
            ),
        )

        self._collection_name = collection_name
        self._collection = None

        # 第三步：获取或创建集合
        self._init_collection()

        logger.info(
            f"向量存储初始化完成: 目录={persist_dir}, "
            f"集合={collection_name}, "
            f"文档数={self.count()}"
        )

    def _init_collection(self):
        """
        获取或创建 ChromaDB 集合

        集合（Collection）是什么？
          相当于关系数据库的"表"
          一个集合里存一类文档的向量
          我们只有一个集合："cooking_recipes"
        """
        try:
            # 尝试获取已有的集合
            self._collection = self._client.get_collection(
                name=self._collection_name
            )
            logger.info(f"使用已有集合: {self._collection_name}")

        except Exception:
            # 集合不存在，创建新的
            # metadata 的 hnsw:space 指定相似度算法
            # cosine = 余弦相似度，适合文本语义比较
            self._collection = self._client.create_collection(
                name=self._collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info(f"创建新集合: {self._collection_name}")

    # ================================================================
    # 添加文档
    # ================================================================

    def add_documents(
        self,
        texts: List[str],
        vectors: List[List[float]],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        ids: Optional[List[str]] = None,
    ) -> List[str]:
        """
        批量添加文档到向量库

        这是初始化向量库的核心函数，把菜谱分块存入 ChromaDB

        参数:
            texts: 文本列表，如 ["五花肉焯水...", "炒糖色步骤..."]
            vectors: 对应的向量列表，每个向量 2560 维
            metadatas: 元数据列表，如 [
                {"dish_name": "红烧肉", "section": "操作", "category": "肉类"},
                ...
            ]
            ids: 文档ID列表，如果不传则自动生成

        返回:
            添加的文档ID列表

        示例:
            store = VectorStore()
            ids = store.add_documents(
                texts=["红烧肉焯水...", "炒糖色..."],
                vectors=[[0.1, 0.2, ...], [0.3, 0.4, ...]],
                metadatas=[
                    {"dish": "红烧肉", "section": "步骤1"},
                    {"dish": "红烧肉", "section": "步骤2"},
                ],
            )
        """
        # 参数校验
        if not texts:
            logger.warning("add_documents: 文本列表为空，跳过")
            return []

        if len(texts) != len(vectors):
            raise ValueError(
                f"文本数量({len(texts)})和向量数量({len(vectors)})不匹配"
            )

        # 自动生成 ID（如果没传）
        if ids is None:
            # 用集合中已有文档数作为起始编号
            existing_count = self.count()
            ids = [f"recipe_{existing_count + i}" for i in range(len(texts))]

        # 如果没传元数据，生成空元数据
        if metadatas is None:
            metadatas = [{} for _ in range(len(texts))]

        # 添加文档到 ChromaDB
        try:
            self._collection.upsert(
                documents=texts,       # 文本内容
                embeddings=vectors,    # 向量（2560维）
                metadatas=metadatas,   # 元数据（菜名、分类等）
                ids=ids,               # 文档ID
            )
            logger.info(f"成功添加 {len(texts)} 个文档到向量库")
            return ids

        except Exception as e:
            logger.error(f"添加文档失败: {e}")
            raise

    def add_single_document(
        self,
        text: str,
        vector: List[float],
        metadata: Optional[Dict[str, Any]] = None,
        doc_id: Optional[str] = None,
    ) -> str:
        """
        添加单个文档（增量添加）

        用途：用户新增了一个菜谱，单独加进去
        本质是调用 add_documents，只是参数不同

        参数:
            text: 文本内容
            vector: 对应的向量
            metadata: 元数据
            doc_id: 文档ID

        返回:
            文档ID
        """
        if doc_id is None:
            doc_id = f"recipe_{self.count()}"

        ids = self.add_documents(
            texts=[text],
            vectors=[vector],
            metadatas=[metadata] if metadata else None,
            ids=[doc_id],
        )
        return ids[0]

    # ================================================================
    # 检索
    # ================================================================

    def search(
        self,
        query_vector: List[float],
        top_k: int = 5,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        向量检索：找到与查询向量最相似的文档

        这是混合检索中"向量检索"部分的底层实现

        参数:
            query_vector: 查询向量（用户问题转成的向量）
            top_k: 返回前 k 个最相似的结果
            metadata_filter: 元数据过滤条件，如：
                {"category": "肉类"}  → 只搜肉类菜谱
                {"difficulty": 2}     → 只搜难度2的菜谱

        返回:
            结果列表，每个元素包含：
            {
                "id": "recipe_42",
                "text": "五花肉焯水后切块...",
                "metadata": {"dish_name": "红烧肉", "section": "操作"},
                "score": 0.89  (相似度分数，越高越相似)
            }

        示例:
            results = store.search(
                query_vector=[0.1, 0.2, ...],
                top_k=5,
                metadata_filter={"category": "肉类"},
            )
            for r in results:
                print(f"{r['metadata']['dish_name']}: {r['score']:.2f}")
        """
        # 构建查询参数
        query_kwargs = {
            "query_embeddings": [query_vector],  # 查询向量
            "n_results": top_k,                  # 返回数量
        }

        # 如果有元数据过滤条件，传入 ChromaDB
        if metadata_filter:
            query_kwargs["where"] = metadata_filter

        # 执行查询
        try:
            results = self._collection.query(**query_kwargs)
        except Exception as e:
            logger.error(f"向量检索失败: {e}")
            return []

        # 解析查询结果
        # ChromaDB 返回的是一个嵌套结构，需要手动解析
        parsed_results = []

        # 检查是否有结果
        if not results["ids"] or not results["ids"][0]:
            logger.debug("向量检索: 无结果")
            return []

        for i in range(len(results["ids"][0])):
            doc_id = results["ids"][0][i]
            text = results["documents"][0][i] if results["documents"] else ""
            metadata = results["metadatas"][0][i] if results["metadatas"] else {}
            distance = results["distances"][0][i] if results["distances"] else 0

            # 余弦距离转相似度分数
            # ChromaDB 返回的是"距离"，越小越相似
            # 我们转成"分数"，越大越相似，方便后续融合
            score = 1.0 - distance if distance is not None else 0.0

            parsed_results.append({
                "id": doc_id,
                "text": text,
                "metadata": metadata,
                "score": round(score, 4),
            })

        logger.debug(f"向量检索: 找到 {len(parsed_results)} 个结果")
        return parsed_results

    # ================================================================
    # 集合管理
    # ================================================================

    def count(self) -> int:
        """
        获取集合中的文档数量

        返回:
            文档总数

        示例:
            n = store.count()
            print(f"向量库中有 {n} 个菜谱分块")
        """
        try:
            return self._collection.count()
        except Exception:
            return 0

    def get_collection_info(self) -> Dict[str, Any]:
        """
        获取集合的详细信息

        返回:
            {
                "name": "cooking_recipes",
                "count": 500,
                "metadata": {...}
            }
        """
        return {
            "name": self._collection_name,
            "count": self.count(),
        }

    def collection_exists(self) -> bool:
        """
        检查集合是否存在且非空

        返回:
            True 如果集合存在且有数据
        """
        return self.count() > 0

    def delete_collection(self):
        """
        删除集合（慎用！）

        用途：重新初始化向量库时，先删旧的再建新的
        """
        try:
            self._client.delete_collection(name=self._collection_name)
            self._collection = None
            logger.warning(f"集合已删除: {self._collection_name}")
        except Exception as e:
            logger.error(f"删除集合失败: {e}")

    def reset(self):
        """
        重置集合：删除后重建

        相当于"格式化"向量库
        """
        self.delete_collection()
        self._init_collection()
        logger.info("向量库已重置")

    def list_all_metadatas(self) -> List[Dict[str, Any]]:
        """
        获取所有文档的元数据（用于构建倒排索引）

        用途：提取所有菜名、食材信息，建立食材→菜谱的映射

        返回:
            所有文档的元数据列表
        """
        try:
            results = self._collection.get()
            return results.get("metadatas", [])
        except Exception as e:
            logger.error(f"获取元数据失败: {e}")
            return []