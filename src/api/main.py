# ================================================================
# 文件名: main.py
# 功能: FastAPI 应用入口，负责初始化所有组件（LLM、向量库、检索器、
#       RAG管线），配置中间件和 CORS，启动 API 服务。
# ================================================================

"""
FastAPI 应用入口

启动命令: uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
"""

import sys
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

# 添加项目根目录到 Python 路径
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.utils.logger import logger, setup_logger
from src.llm.client import LLMClient
from src.database.embeddings import EmbeddingService
from src.database.vector_store import VectorStore
from src.database.inverted_index import InvertedIndex
from src.database.app_db import AppDB
from src.retrieval.keyword_search import BM25Retriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import Reranker
from src.rag.pipeline import RAGPipeline
from src.api.routes import router, set_rag_pipeline, set_app_db

# 全局变量
_rag_pipeline = None
_vector_store = None
_inverted_index = None
_bm25_retriever = None
_app_db = None


# ================================================================
# 生命周期管理
# ================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用启动和关闭时的资源管理"""
    global _rag_pipeline, _vector_store, _inverted_index, _bm25_retriever, _app_db

    # 启动时初始化
    logger.info("=" * 50)
    logger.info("烹饪智能助手启动中...")
    logger.info("=" * 50)

    try:
        _rag_pipeline, _vector_store, _inverted_index, _bm25_retriever = _initialize_app()
        set_rag_pipeline(_rag_pipeline)
        _app_db = AppDB(db_path="./data/app.db")
        _app_db.init_db()
        set_app_db(_app_db)
        _rag_pipeline.set_app_db(_app_db)
        logger.info("✅ 所有组件初始化完成，服务已就绪")
    except Exception as e:
        logger.error(f"❌ 初始化失败: {e}")
        raise

    yield

    # 关闭时清理
    logger.info("烹饪智能助手正在关闭...")
    _rag_pipeline = None
    _vector_store = None
    _inverted_index = None
    _bm25_retriever = None
    _app_db = None
    logger.info("✅ 已关闭")


def _initialize_app():
    """初始化所有组件"""
    # 1. LLM 客户端（LLMClient 内部自行加载配置）
    logger.info("初始化 LLM 客户端...")
    llm_client = LLMClient()

    # 2. 向量库
    logger.info("初始化向量库...")
    vector_store = VectorStore()
    vector_count = vector_store.count()
    logger.info(f"向量库现有 {vector_count} 条记录")

    # 3. 嵌入服务
    logger.info("初始化嵌入服务...")
    embedding_service = EmbeddingService(llm_client)

    # 4. 倒排索引（尝试加载已有索引）
    logger.info("初始化倒排索引...")
    inverted_index = InvertedIndex()
    index_path = Path("data/processed/inverted_index.json")
    if index_path.exists():
        inverted_index.load(str(index_path))
    else:
        logger.warning("倒排索引文件不存在，请先运行数据导入脚本")

    # 5. BM25 检索器（尝试加载已有文档）
    logger.info("初始化 BM25 检索器...")
    bm25_retriever = BM25Retriever()
    chunks_path = Path("data/processed/chunks.json")
    if chunks_path.exists():
        import json
        with open(chunks_path, "r", encoding="utf-8") as f:
            chunks = json.load(f)
        bm25_retriever.build(chunks)
        logger.info(f"BM25 索引构建完成: {len(chunks)} 个分块")
    else:
        logger.warning("分块文件不存在，BM25 检索器为空，请先运行数据导入脚本")

    # 6. 混合检索器
    logger.info("初始化混合检索器...")
    hybrid_retriever = HybridRetriever(
        vector_store=vector_store,
        embedding_service=embedding_service,
        bm25_retriever=bm25_retriever,
        inverted_index=inverted_index,
    )

    # 7. 重排序器
    logger.info("初始化重排序器...")
    reranker = Reranker(llm_client)

    # 8. RAG 管线
    logger.info("初始化 RAG 管线...")
    rag_pipeline = RAGPipeline(
        hybrid_retriever=hybrid_retriever,
        llm_client=llm_client,
        reranker=reranker,
    )

    return rag_pipeline, vector_store, inverted_index, bm25_retriever


# ================================================================
# 创建 FastAPI 应用
# ================================================================

app = FastAPI(
    title="烹饪智能助手 API",
    description="基于 RAG 的烹饪智能问答系统，支持混合检索、多轮对话、食材查询",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS 中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境应限制域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册路由
app.include_router(router)

# 托管前端静态文件（nginx / cloudflare tunnel 等场景下，统一走 8000 端口）
_static_dir = Path(__file__).resolve().parent.parent.parent.parent / "cooking-webui"
if _static_dir.exists():
    app.mount("/", StaticFiles(directory=str(_static_dir), html=True), name="static")


# ================================================================
# 全局异常处理
# ================================================================

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """全局异常处理"""
    logger.error(f"未捕获异常: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "服务器内部错误，请稍后重试"},
    )


# ================================================================
# 根路径
# ================================================================

@app.get("/")
async def root():
    """根路径"""
    return {
        "name": "烹饪智能助手 API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/api/health",
    }


# ================================================================
# 直接运行入口
# ================================================================

if __name__ == "__main__":
    import uvicorn
    setup_logger()
    uvicorn.run(
        "src.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )