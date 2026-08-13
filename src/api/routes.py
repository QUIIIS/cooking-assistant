# ================================================================
# 文件名: routes.py
# 功能: FastAPI 路由定义，提供 RESTful API 接口供前端/客户端调用，
#       包括智能问答、菜谱搜索、食材查询、菜谱详情等所有对外接口。
# ================================================================

"""
API 路由定义

提供接口：
  POST /api/chat              - 智能问答（核心 RAG 接口）
  POST /api/search            - 菜谱搜索
  POST /api/ingredients       - 根据食材找菜谱
  GET  /api/recipe/{id}       - 获取菜谱详情
  GET  /api/health            - 健康检查
  GET  /api/stats             - 系统统计
  GET  /api/conversations     - 对话列表
  GET  /api/conversations/{id} - 对话详情（含消息）
  POST /api/conversations     - 新建对话
  PUT  /api/conversations/{id} - 更新对话标题
  DELETE /api/conversations/{id} - 删除对话
  GET  /api/favorites         - 收藏列表
  POST /api/favorites         - 新增收藏
  DELETE /api/favorites/{id}  - 删除收藏
"""

from typing import List, Optional, Dict, Any, Tuple
import json
import time
import re
from pathlib import Path
from pydantic import BaseModel, Field
from fastapi import APIRouter, HTTPException, Query, Header
from src.utils.logger import logger
from src.rag.pipeline import RAGPipeline
from src.database.app_db import AppDB


router = APIRouter(prefix="/api", tags=["cooking"])

# 全局 RAG Pipeline 实例（由 main.py 注入）
_rag_pipeline: Optional[RAGPipeline] = None

# 全局应用数据库实例（由 main.py 注入）
_app_db: Optional[AppDB] = None

# 菜谱元数据缓存（按 recipe_id 索引，懒加载）
_recipes_map: Optional[Dict[str, Dict]] = None


def _get_recipes_map() -> Dict[str, Dict]:
    global _recipes_map
    if _recipes_map is None:
        data_path = Path(__file__).parent.parent.parent / "data" / "processed" / "recipes_structured.json"
        with open(data_path, "r", encoding="utf-8") as f:
            recipes = json.load(f)
        _recipes_map = {r["id"]: r for r in recipes}
        logger.info(f"菜谱元数据加载完成: {len(_recipes_map)} 道菜")
    return _recipes_map


def set_rag_pipeline(pipeline: RAGPipeline) -> None:
    """注入 RAG Pipeline 实例"""
    global _rag_pipeline
    _rag_pipeline = pipeline


def set_app_db(app_db: AppDB) -> None:
    """注入 AppDB 实例"""
    global _app_db
    _app_db = app_db


# ================================================================
# 请求/响应模型
# ================================================================

class ChatRequest(BaseModel):
    """智能问答请求"""
    query: str = Field(..., description="用户问题", min_length=0, max_length=2000)
    display_query: Optional[str] = Field(None, description="用户原始问题（用于存储和显示，不含前端注入的规则）")
    image_base64: Optional[str] = Field(None, description="用户上传的图片（base64），用于多模态识别")
    ingredients: Optional[List[str]] = Field(None, description="用户指定食材")
    use_llm_rerank: bool = Field(False, description="是否使用LLM重排")
    conversation_id: Optional[str] = Field(None, description="当前对话ID，为空则新建对话")
    conversation_history: Optional[List[Dict[str, str]]] = Field(
        None, description="对话历史 [{\"role\":\"user\",\"content\":\"...\"}]（优先使用 conversation_id 从数据库取）"
    )
    preferences: Optional[Dict[str, Any]] = Field(
        None, description="用户偏好，如 {\"category\":\"肉类\",\"max_difficulty\":3}"
    )


class ChatResponse(BaseModel):
    """智能问答响应"""
    answer: str = Field(..., description="LLM生成的回答")
    sources: List[Dict] = Field(default_factory=list, description="参考菜谱")
    retrieval_count: int = Field(0, description="检索到的文档数")
    intent: str = Field("", description="识别的意图")
    elapsed_seconds: float = Field(0.0, description="耗时(秒)")
    conversation_id: str = Field("", description="当前对话ID")


class SearchRequest(BaseModel):
    """菜谱搜索请求"""
    query: str = Field(..., description="搜索关键词")
    top_k: int = Field(5, ge=1, le=20, description="返回数量")
    category: Optional[str] = Field(None, description="菜系筛选")
    max_difficulty: Optional[int] = Field(None, ge=1, le=5, description="最高难度")


class IngredientRequest(BaseModel):
    """食材查询请求"""
    ingredients: List[str] = Field(..., description="食材列表", min_length=1)
    mode: str = Field("intersection", description="搜索模式: intersection/union")
    top_k: int = Field(10, ge=1, le=30, description="返回数量")
    keyword: Optional[str] = Field(None, description="需求关键词，如健身、减脂、下饭")


class RecipeDetail(BaseModel):
    """菜谱详情"""
    id: str
    name: str
    category: str
    cuisine: str
    difficulty: int
    ingredients: List[str]
    ingredients_raw: List[str]
    tools: List[str]
    steps: List[str]
    tips: List[str]
    health_info: str
    cook_time: str
    calories: Optional[int]
    images: List[str]


class HealthResponse(BaseModel):
    """健康检查响应"""
    status: str
    version: str
    models_available: Dict[str, bool]


class StatsResponse(BaseModel):
    """系统统计"""
    total_recipes: int
    total_ingredients: int
    vector_index_size: int
    total_conversations: int = 0
    total_messages: int = 0
    total_favorites: int = 0


# ---- 对话 & 收藏请求/响应模型 ----

class ConversationListItem(BaseModel):
    """对话列表项"""
    id: str
    title: str
    created_at: int
    updated_at: int
    message_count: int


class MessageItem(BaseModel):
    """消息项"""
    id: int
    conversation_id: str
    role: str
    content: str
    image_base64: Optional[str] = None
    ts: int


class ConversationDetail(BaseModel):
    """对话详情（含消息列表）"""
    id: str
    title: str
    created_at: int
    updated_at: int
    messages: List[MessageItem]


class ConversationCreate(BaseModel):
    """新建对话请求"""
    title: str = Field("新对话", description="对话标题", max_length=50)


class ConversationUpdate(BaseModel):
    """更新对话标题"""
    title: str = Field(..., description="新标题", min_length=1, max_length=50)


class FavoriteItem(BaseModel):
    """收藏项"""
    id: str
    dish_name: str
    summary: str
    content: str
    conversation_id: Optional[str] = None
    saved_at: int


class FavoriteCreate(BaseModel):
    """新增收藏请求"""
    dish_name: str = Field("收藏的菜谱", max_length=30)
    summary: str = Field("", max_length=120)
    content: str = Field(..., description="AI 完整回答")
    conversation_id: Optional[str] = None


class LoginRequest(BaseModel):
    """登录请求"""
    username: str = Field(..., description="用户名")
    password: str = Field(..., description="密码")


class LoginResponse(BaseModel):
    """登录响应"""
    user_id: str
    username: str
    display_name: str
    role: str
    max_queries: int = 0
    query_count: int = 0


# ================================================================
# 工具函数
# ================================================================

def _get_user_id(x_user_id: Optional[str] = Header(None)) -> str:
    """从请求头提取 user_id，未登录返回 'default'"""
    return x_user_id or "default"

def _extract_dish_name(text: str, fallback: str = "新对话") -> str:
    """从用户问题或 AI 回答中提取菜名，用于对话标题"""
    if not text:
        return fallback
    cleaned = text.strip()
    # 尝试匹配【菜名】xxx
    m = re.search(r'【菜名】[：:]*\s*([^【\n\r]+)', cleaned)
    if m:
        return m.group(1).strip()[:12]
    # 匹配 "怎么做" / "做法" 前面的内容
    for kw in ['怎么做', '做法', '怎么烧', '怎么炒', '怎么煮', '怎么炖', '的做法']:
        idx = cleaned.find(kw)
        if idx > 0:
            return cleaned[max(0, idx - 10):idx].strip()[:12] or fallback
    return cleaned[:12] if len(cleaned) > 12 else cleaned or fallback


# ================================================================
# 路由
# ================================================================

@router.post("/login", response_model=LoginResponse)
async def login(request: LoginRequest):
    """用户登录"""
    if not _app_db:
        raise HTTPException(status_code=503, detail="应用数据库未初始化")
    user = _app_db.login(request.username, request.password)
    if not user:
        raise HTTPException(status_code=401, detail="用户名或密码错误")
    user["user_id"] = user.pop("id")
    return LoginResponse(**user)


@router.get("/current-user", response_model=LoginResponse)
async def current_user(x_user_id: str = Header("default")):
    """获取当前用户信息"""
    if not _app_db:
        raise HTTPException(status_code=503, detail="应用数据库未初始化")
    user = _app_db.get_user(x_user_id)
    if not user:
        raise HTTPException(status_code=404, detail="用户不存在")
    user["user_id"] = user.pop("id")
    return LoginResponse(**user)


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest, x_user_id: str = Header("default")):
    """
    智能问答接口（核心 RAG 接口）

    接收用户自然语言问题，经过检索+LLM生成回答。
    支持多轮对话（conversation_id 或 conversation_history）。
    支持多模态：传入 image_base64 时先调用视觉模型识别图片再 RAG。
    消息自动存入数据库，返回 conversation_id 供前端下次请求带上。
    """
    if not _rag_pipeline:
        raise HTTPException(status_code=503, detail="RAG Pipeline 未初始化")

    # 至少要有文字或图片
    if not request.query.strip() and not request.image_base64:
        raise HTTPException(status_code=400, detail="请提供问题或上传图片")

    try:
        # 检查配额
        if _app_db and x_user_id != "default":
            allowed, used, mx = _app_db.check_quota(x_user_id)
            if not allowed:
                raise HTTPException(
                    status_code=429,
                    detail=f"已达到使用次数上限（{used}/{mx}）。请切换账号或联系管理员。"
                )

        # 1. 从数据库取历史（优先用 conversation_id）
        conversation_id = request.conversation_id
        history_from_db = None
        if conversation_id and _app_db:
            conv_data = _app_db.get_conversation(conversation_id, user_id=x_user_id)
            if conv_data:
                _, msgs = conv_data
                history_from_db = [
                    {"role": "assistant" if m["role"] == "ai" else m["role"], "content": m["content"]}
                    for m in msgs
                ]

        # 优先用 DB 历史，其次用前端传的 history
        effective_history = history_from_db or request.conversation_history

        # 2. RAG 查询
        if request.image_base64:
            result = _rag_pipeline.query_with_image(
                user_query=request.query,
                image_base64=request.image_base64,
                ingredients=request.ingredients,
                top_k=5,
                conversation_history=effective_history,
                user_id=x_user_id,
            )
        else:
            result = _rag_pipeline.query(
                user_query=request.query,
                ingredients=request.ingredients,
                top_k=5,
                use_llm_rerank=request.use_llm_rerank,
                user_preferences=request.preferences,
                conversation_history=effective_history,
                user_id=x_user_id,
            )

        # 3. 存入数据库
        conv_id = ""
        user_display = request.display_query or request.query
        if _app_db:
            now = int(time.time() * 1000)
            if not conversation_id:
                title = _extract_dish_name(user_display, "新对话")
                conversation_id = _app_db.create_conversation(title, user_id=x_user_id)
            _app_db.append_message(
                conversation_id, "user", user_display, now,
                image_base64=request.image_base64
            )
            _app_db.append_message(conversation_id, "ai", result.get("answer", ""), now)
            conv_id = conversation_id
            if x_user_id != "default":
                _app_db.incr_query_count(x_user_id)

        result["conversation_id"] = conv_id
        return ChatResponse(**result)
    except Exception as e:
        logger.error(f"/chat 异常: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/search")
async def search_recipes(request: SearchRequest):
    """
    菜谱搜索接口

    直接检索，不经过 LLM 生成，适合快速查找。
    """
    if not _rag_pipeline:
        raise HTTPException(status_code=503, detail="RAG Pipeline 未初始化")

    try:
        metadata_filter = {}
        if request.category:
            metadata_filter["category"] = request.category

        candidates = _rag_pipeline.retriever.search(
            query=request.query,
            top_k=request.top_k,
            metadata_filter=metadata_filter if metadata_filter else None,
        )

        return {
            "results": [
                {
                    "id": c.get("metadata", {}).get("recipe_id", c.get("id", "")),
                    "name": c.get("metadata", {}).get("recipe_name", ""),
                    "text": c.get("text", "")[:200],
                    "score": c.get("rerank_score", c.get("rrf_score", 0)),
                    "type": c.get("metadata", {}).get("type", ""),
                }
                for c in candidates
            ],
            "total": len(candidates),
        }
    except Exception as e:
        logger.error(f"/search 异常: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/ingredients")
async def search_by_ingredients(request: IngredientRequest):
    """
    根据食材找菜谱，并调用 LLM 生成推荐回复

    使用倒排索引精确匹配食材，然后让 LLM 生成有人情味的推荐。
    """
    if not _rag_pipeline:
        raise HTTPException(status_code=503, detail="RAG Pipeline 未初始化")

    inverted = getattr(_rag_pipeline.retriever, "inverted_index", None)
    if not inverted:
        raise HTTPException(status_code=503, detail="倒排索引未初始化")

    try:
        # 1. 搜索匹配的菜谱（top_k=200 取足够多，后续用菜系过滤）
        results = inverted.search(
            ingredients=request.ingredients,
            mode=request.mode,
            top_k=200,
        )

        if not results:
            return {"answer": "哎呀，根据这些食材我暂时没找到合适的菜谱呢～你可以试试换一些其他食材，或者直接问我某道菜的做法，我会给你详细的步骤哦！", "results": []}

        # 1.5. 如果用户指定了菜系关键词，先用菜系过滤
        if request.keyword:
            CUISINE_KEYWORDS = [
                "川菜", "粤菜", "鲁菜", "苏菜", "浙菜", "闽菜", "湘菜", "徽菜",
                "家常菜", "东北菜", "上海菜", "本帮菜", "客家菜", "清真菜",
                "云南菜", "贵州菜", "新疆菜", "赣菜", "鄂菜", "京菜", "渝菜",
                "西北菜", "潮汕菜", "台湾菜", "港式", "日式", "韩式", "泰式", "西餐",
            ]
            matched_cuisine = None
            for ck in CUISINE_KEYWORDS:
                if ck in request.keyword:
                    matched_cuisine = ck
                    break

            if matched_cuisine:
                recipes_map = _get_recipes_map()
                cuisine_filtered = []
                for r in results:
                    meta = recipes_map.get(r.get("id"), {})
                    cuisine = meta.get("cuisine", "")
                    if matched_cuisine in cuisine:
                        cuisine_filtered.append(r)
                if cuisine_filtered:
                    logger.info(
                        f"菜系过滤: {matched_cuisine}, "
                        f"{len(results)} → {len(cuisine_filtered)}"
                    )
                    results = cuisine_filtered
                else:
                    logger.info(
                        f"菜系过滤: {matched_cuisine} 无匹配，保留全部 {len(results)} 条"
                    )

        # 2. 把搜索结果格式化成提示词
        perfect_list = []
        partial_list = []

        # 过滤并分类
        perfect_list = []
        partial_list = []

        for r in results:
            extra = r.get("extra_ingredients") or []
            # 过滤掉非食材的内容
            real_extra = [
                ing for ing in extra
                if ing and len(ing) > 1
                and not ing.startswith("用于")
                and not ing.startswith("切成")
                and not ing.startswith("约加入")
                and not ing.startswith("大量")
                and not ing.startswith("少量")
                and not ing.startswith("平")
            ]
            r["extra_ingredients"] = real_extra
            if real_extra:
                partial_list.append(r)
            else:
                perfect_list.append(r)

        # 3. 构造提示词让 LLM 生成推荐（含菜系、类别标签）
        recipes_map = _get_recipes_map()
        recipe_lines = []
        for i, r in enumerate(results[:30]):
            rid = r.get("id", "")
            meta = recipes_map.get(rid, {})
            category = meta.get("category", "")
            cuisine = meta.get("cuisine", "")
            extras = []
            if category:
                extras.append(category)
            if cuisine:
                extras.append(cuisine)
            extra_str = f" [{', '.join(extras)}]" if extras else ""
            recipe_lines.append(f"{i+1}. {r.get('name', '')}{extra_str}")

        keyword_hint = ""
        keyword_rule = ""
        if request.keyword:
            keyword_hint = f"\n用户要求：{request.keyword}"
            keyword_rule = (
                f"\n重要提醒：菜系和类别标注可能不完整或为空，"
                f"请结合菜名和你的中国菜知识自行判断。"
                f"例如小酥肉、回锅肉、水煮肉片、鱼香肉丝等即使标注为空，也属于川菜。"
                f"请用你的知识判断哪些菜符合用户要求（{request.keyword}），"
                f"符合的都要推荐，不符合的跳过。"
                f"如果都不符合，如实告知用户。"
            )

        prompt = f"""用户有这些食材：{', '.join(request.ingredients)}{keyword_hint}

以下是能用这些食材做的菜：
{chr(10).join(recipe_lines)}
{keyword_rule}

请从上面列出的菜品中挑选合适的推荐（最多10道），简单介绍即可。最后问用户想学做哪一道。

重要：回答末尾必须严格按以下格式标注推荐结果（即使一道都没推荐也必须写）：
[RECOMMENDED]
菜名1
菜名2
[/RECOMMENDED]
如果一道都没推荐，写 [RECOMMENDED] 无 [/RECOMMENDED]
"""

        # 4. 调用 LLM 生成回复
        messages = [
            {"role": "system", "content": "你是一个热情友好的烹饪助手。回答时清晰明确。回答末尾必须严格输出 [RECOMMENDED]...[/RECOMMENDED] 标注，不可省略。即使一道都没推荐也要写 [RECOMMENDED] 无 [/RECOMMENDED]。"},
            {"role": "user", "content": prompt}
        ]

        answer = _rag_pipeline.llm_client.chat(
            messages=messages,
            temperature=0.5,
            max_tokens=800,
        )

        # 5. 解析 LLM 推荐的菜名，过滤结果
        recommended_names = []
        rec_match = re.search(r'\[RECOMMENDED\]\s*\n(.*?)\n\s*\[/RECOMMENDED\]', answer, re.DOTALL)
        if rec_match:
            rec_text = rec_match.group(1).strip()
            if rec_text and rec_text != "无":
                recommended_names = [name.strip() for name in rec_text.split('\n') if name.strip()]
            answer = re.sub(r'\n*\[RECOMMENDED\].*?\[/RECOMMENDED\]', '', answer, flags=re.DOTALL).strip()
            logger.info(f"LLM 推荐了 {len(recommended_names)} 道菜: {recommended_names}")
        else:
            logger.warning("LLM 未输出 [RECOMMENDED] 标注，尝试从回答中提取菜名")
            result_names = [r.get("name", "") for r in results]
            for name in result_names:
                if name and name in answer:
                    recommended_names.append(name)
            logger.info(f"从回答中提取到 {len(recommended_names)} 道菜: {recommended_names}")

        if recommended_names:
            filtered_results = [r for r in results if r.get("name") in recommended_names]
        else:
            filtered_results = []

        return {"answer": answer, "results": filtered_results}

    except Exception as e:
        logger.error(f"/ingredients 异常: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/recipe/{recipe_id}")
async def get_recipe_detail(recipe_id: str):
    """
    获取菜谱详情

    从结构化数据中按 ID 获取完整菜谱信息。
    """
    if not _rag_pipeline:
        raise HTTPException(status_code=503, detail="RAG Pipeline 未初始化")

    # 从向量库中查找该菜谱的所有分块
    try:
        collection = _rag_pipeline.retriever.vector_store._collection
        results = collection.get(
            where={"recipe_id": recipe_id},
            include=["documents", "metadatas"],
        )
    except Exception as e:
        logger.error(f"获取菜谱详情失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    if not results or not results["ids"]:
        raise HTTPException(status_code=404, detail=f"菜谱 {recipe_id} 不存在")

    # 组装详情
    metadatas = results["metadatas"]
    documents = results["documents"]

    recipe_name = metadatas[0].get("recipe_name", "") if metadatas else ""

    # 按类型分类
    ingredients = []
    ingredients_raw = []
    steps = []
    tips = []

    for meta, doc in zip(metadatas, documents):
        chunk_type = meta.get("type", "")
        if chunk_type == "ingredients":
            ingredients_raw.append(doc)
        elif chunk_type in ("step", "steps"):
            steps.append(doc)
        elif chunk_type == "tips":
            tips.append(doc)

    return {
        "id": recipe_id,
        "name": recipe_name,
        "category": metadatas[0].get("category", "") if metadatas else "",
        "cuisine": metadatas[0].get("cuisine", "") if metadatas else "",
        "difficulty": metadatas[0].get("difficulty", 2) if metadatas else 2,
        "ingredients_raw": ingredients_raw,
        "steps": steps,
        "tips": tips,
        "chunk_count": len(documents),
    }


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """健康检查"""
    models_available = {"text_model": False, "embedding_model": False, "vision_model": False}

    if _rag_pipeline:
        try:
            _rag_pipeline.llm_client.chat(
                [{"role": "user", "content": "ping"}],
                temperature=0.0, max_tokens=5,
            )
            models_available["text_model"] = True
        except Exception:
            pass

        try:
            _rag_pipeline.retriever.embedding_service.embed_text("测试")
            models_available["embedding_model"] = True
        except Exception:
            pass

    return HealthResponse(
        status="ok" if any(models_available.values()) else "degraded",
        version="1.0.0",
        models_available=models_available,
    )


@router.get("/stats", response_model=StatsResponse)
async def system_stats():
    """系统统计信息"""
    if not _rag_pipeline:
        raise HTTPException(status_code=503, detail="RAG Pipeline 未初始化")

    try:
        vector_count = _rag_pipeline.retriever.vector_store.count()
    except Exception:
        vector_count = 0

    try:
        inverted = getattr(_rag_pipeline.retriever, "inverted_index", None)
        ingredient_count = len(inverted.get_ingredients_list()) if inverted else 0
    except Exception:
        ingredient_count = 0

    # 应用数据库统计
    app_stats = {"conversations": 0, "messages": 0, "favorites": 0}
    if _app_db:
        try:
            app_stats = _app_db.stats()
        except Exception:
            pass

    return StatsResponse(
        total_recipes=0,
        total_ingredients=ingredient_count,
        vector_index_size=vector_count,
        total_conversations=app_stats["conversations"],
        total_messages=app_stats["messages"],
        total_favorites=app_stats["favorites"],
    )


# ================================================================
# 对话 CRUD 接口
# ================================================================

@router.get("/conversations", response_model=List[ConversationListItem])
async def list_conversations(x_user_id: str = Header("default")):
    if not _app_db:
        raise HTTPException(status_code=503, detail="应用数据库未初始化")
    try:
        convs = _app_db.get_conversations(user_id=x_user_id)
        return [ConversationListItem(**c) for c in convs]
    except Exception as e:
        logger.error(f"/conversations 异常: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/conversations/{conv_id}", response_model=ConversationDetail)
async def get_conversation(conv_id: str, x_user_id: str = Header("default")):
    if not _app_db:
        raise HTTPException(status_code=503, detail="应用数据库未初始化")
    try:
        data = _app_db.get_conversation(conv_id, user_id=x_user_id)
        if not data:
            raise HTTPException(status_code=404, detail=f"对话 {conv_id} 不存在")
        conv, msgs = data
        return ConversationDetail(
            id=conv["id"],
            title=conv["title"],
            created_at=conv["created_at"],
            updated_at=conv["updated_at"],
            messages=[MessageItem(**m) for m in msgs],
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"/conversations/{conv_id} 异常: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/conversations")
async def create_conversation(body: ConversationCreate, x_user_id: str = Header("default")):
    if not _app_db:
        raise HTTPException(status_code=503, detail="应用数据库未初始化")
    try:
        conv_id = _app_db.create_conversation(body.title, user_id=x_user_id)
        return {"id": conv_id, "title": body.title}
    except Exception as e:
        logger.error(f"/conversations POST 异常: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.put("/conversations/{conv_id}")
async def update_conversation(conv_id: str, body: ConversationUpdate, x_user_id: str = Header("default")):
    if not _app_db:
        raise HTTPException(status_code=503, detail="应用数据库未初始化")
    try:
        ok = _app_db.update_conversation_title(conv_id, body.title, user_id=x_user_id)
        if not ok:
            raise HTTPException(status_code=404, detail=f"对话 {conv_id} 不存在")
        return {"id": conv_id, "title": body.title}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"/conversations/{conv_id} PUT 异常: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/conversations/{conv_id}")
async def delete_conversation(conv_id: str, x_user_id: str = Header("default")):
    if not _app_db:
        raise HTTPException(status_code=503, detail="应用数据库未初始化")
    try:
        ok = _app_db.delete_conversation(conv_id, user_id=x_user_id)
        if not ok:
            raise HTTPException(status_code=404, detail=f"对话 {conv_id} 不存在")
        return {"detail": "已删除", "id": conv_id}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"/conversations/{conv_id} DELETE 异常: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ================================================================
# 收藏 CRUD 接口
# ================================================================

@router.get("/favorites", response_model=List[FavoriteItem])
async def list_favorites(x_user_id: str = Header("default")):
    if not _app_db:
        raise HTTPException(status_code=503, detail="应用数据库未初始化")
    try:
        favs = _app_db.get_favorites(user_id=x_user_id)
        return [FavoriteItem(**f) for f in favs]
    except Exception as e:
        logger.error(f"/favorites 异常: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/favorites")
async def add_favorite(body: FavoriteCreate, x_user_id: str = Header("default")):
    if not _app_db:
        raise HTTPException(status_code=503, detail="应用数据库未初始化")
    try:
        fav_id = _app_db.add_favorite(
            dish_name=body.dish_name,
            summary=body.summary,
            content=body.content,
            conversation_id=body.conversation_id,
            user_id=x_user_id,
        )
        if not fav_id:
            raise HTTPException(status_code=500, detail="收藏添加失败")
        return {"id": fav_id, "dish_name": body.dish_name}
    except Exception as e:
        logger.error(f"/favorites POST 异常: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/favorites/{fav_id}")
async def delete_favorite(fav_id: str, x_user_id: str = Header("default")):
    if not _app_db:
        raise HTTPException(status_code=503, detail="应用数据库未初始化")
    try:
        ok = _app_db.delete_favorite(fav_id, user_id=x_user_id)
        if not ok:
            raise HTTPException(status_code=404, detail=f"收藏 {fav_id} 不存在")
        return {"detail": "已删除", "id": fav_id}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"/favorites/{fav_id} DELETE 异常: {e}")
        raise HTTPException(status_code=500, detail=str(e))