# 🍳 暖心小厨 — AI 智能烹饪助手

> 基于 RAG（检索增强生成）的智能烹饪问答系统，整合火山引擎 DeepSeek-V4 + Doubao 多模态大模型，支持文字问答、图片识别、食材反查菜谱、多轮对话，做你厨房里最懂吃的 AI 伙伴。

---

## ✨ 核心功能

| 功能 | 说明 |
|---|---|
| 🧠 **智能问答** | 自然语言问菜谱做法，AI 结合检索到的真实菜谱回答，不瞎编 |
| 📸 **图片识别** | 拍张食材/菜品照片，AI 自动识别并推荐能做什么菜 |
| 🥚 **食材反查** | 输入家里有的食材，告诉你还能做什么菜，支持菜系、口味筛选 |
| 🔍 **混合检索** | 向量语义检索 + BM25 关键词检索 + 倒排索引，三路融合召回 |
| 💬 **多轮对话** | 记住上下文，支持对话历史管理、收藏菜谱 |
| ⚡ **查询缓存** | 重复问题跳过检索直接生成，秒级响应 |

---

## 🏗️ 技术架构

```
用户请求
  │
  ├─→ 意图识别（菜谱查询 / 食材搜索 / 烹饪技巧 / 闲聊...）
  │
  ├─→ 多路混合检索 ────┬→ 向量检索（语义相似度）
  │                    ├→ BM25 检索（关键词精确匹配）
  │                    └→ 倒排索引（食材精准命中）
  │
  ├─→ RRF 融合排序 + 重排序
  │
  ├─→ 上下文构建 + Prompt 模板填充
  │
  └─→ LLM 生成 → 后处理 → 返回回答
```

### 技术栈

| 层面 | 技术选型 |
|---|---|
| **大模型** | 火山引擎 DeepSeek-V4-Flash（文本）、Doubao-Seed-2.1-Pro（视觉）、Doubao-Embedding（向量化） |
| **向量数据库** | ChromaDB |
| **检索算法** | 向量余弦相似度 + BM25 + 倒排索引 → RRF 倒数排名融合 |
| **API 框架** | FastAPI + Uvicorn |
| **文档处理** | Markdown 解析 → 元数据提取 → 结构化 → 按标题分块 |
| **LLM SDK** | OpenAI SDK（兼容火山引擎 API 格式） |

---

## 📁 项目结构

```
cooking-assistant/
├── config/
│   ├── settings.yaml              # 主配置文件（模型、检索、分块等参数）
│   └── prompts/
│       ├── system_prompt.txt      # AI 角色设定（"小厨"人设）
│       └── cooking_prompt.txt     # 烹饪问答模板
├── src/
│   ├── api/                       # FastAPI 应用 + 路由
│   │   ├── main.py                # 应用入口，组件初始化，生命周期管理
│   │   └── routes.py              # 所有 RESTful API 接口
│   ├── rag/                       # RAG 核心管线
│   │   ├── pipeline.py            # 完整 RAG 流程：检索→重排→上下文→生成
│   │   ├── context_builder.py     # 上下文构建
│   │   └── generator.py           # 回答生成
│   ├── retrieval/                 # 检索模块
│   │   ├── hybrid_retriever.py    # 混合检索器（三路融合 + RRF 排序）
│   │   ├── vector_search.py       # 向量语义检索
│   │   ├── keyword_search.py      # BM25 关键词检索
│   │   ├── reranker.py            # 重排序器
│   │   └── fusion.py              # 融合算法
│   ├── llm/                       # 大模型客户端
│   │   ├── client.py              # 封装火山引擎三个模型调用
│   │   └── models.py              # 配置加载
│   ├── database/                  # 数据存储
│   │   ├── vector_store.py        # ChromaDB 向量库
│   │   ├── embeddings.py          # 文本向量化服务
│   │   ├── inverted_index.py      # 倒排索引（食材→菜谱）
│   │   └── app_db.py              # SQLite 应用数据库（对话/收藏/用户）
│   ├── processors/                # 文档处理
│   │   ├── markdown_parser.py     # Markdown 解析
│   │   ├── metadata_extractor.py  # 元数据提取（菜系、难度、时间）
│   │   ├── structured_extractor.py # 结构化提取
│   │   └── chunker.py             # 文档分块
│   ├── rules/                     # 规则引擎
│   │   ├── health_restrictions.py # 健康饮食限制
│   │   └── substitutions.py       # 食材替代规则
│   └── utils/                     # 工具
│       ├── config.py              # 配置加载
│       ├── data_loader.py         # 数据加载
│       ├── logger.py              # 日志（loguru）
│       └── text_processor.py      # 文本处理
├── scripts/
│   ├── ingest_data.py             # 数据导入脚本
│   └── run_api.py                 # API 启动脚本
├── data/
│   ├── recipes/                   # 菜谱源数据
│   ├── processed/                 # 处理后数据（chunks、索引等）
│   └── rules/                     # 规则数据
├── tests/                         # 测试用例
├── logs/                          # 运行日志
├── requirements.txt               # 依赖
├── .env.example                   # 环境变量模板
└── .gitignore
```

---

## 🚀 快速开始

### 1. 环境要求

- Python 3.10+
- 火山引擎 API Key（需开通 DeepSeek-V4、Doubao 模型服务）

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 配置环境变量

```bash
cp .env.example .env
```

编辑 `.env`，填入你的 API Key：

```
VOLC_ARK_API_KEY=你的API密钥
```

### 4. 导入菜谱数据

```bash
python scripts/ingest_data.py --data_dir "你的菜谱目录"
```

支持 Markdown (.md) 格式的菜谱文件，会自动解析、分块、向量化并建立索引。

### 5. 启动服务

```bash
python scripts/run_api.py
```

启动后访问：

- **API 服务**：http://localhost:8000
- **交互式文档**：http://localhost:8000/docs
- **健康检查**：http://localhost:8000/api/health

---

## 📡 API 接口一览

| 方法 | 路径 | 说明 |
|---|---|---|
| `POST` | `/api/chat` | 🤖 智能问答（核心接口，支持文字+图片） |
| `POST` | `/api/search` | 🔍 菜谱搜索 |
| `POST` | `/api/ingredients` | 🥚 根据食材找菜谱 |
| `GET` | `/api/recipe/{id}` | 📖 菜谱详情 |
| `GET` | `/api/health` | ❤️ 健康检查 |
| `GET` | `/api/stats` | 📊 系统统计 |
| `GET/POST` | `/api/conversations` | 💬 对话列表 / 新建对话 |
| `GET/PUT/DELETE` | `/api/conversations/{id}` | 对话详情 / 改名 / 删除 |
| `GET/POST` | `/api/favorites` | ⭐ 收藏列表 / 新增收藏 |
| `DELETE` | `/api/favorites/{id}` | 删除收藏 |
| `POST` | `/api/login` | 👤 用户登录 |

---

## 🎯 设计亮点

### 1. 混合检索 = 语义 + 关键词 + 精准匹配

- **向量检索**：理解"红烧肉"和"东坡肉"语义相近
- **BM25 检索**：精确匹配"五花肉 500g"这样的关键词
- **倒排索引**：食材精准命中，知道"鸡蛋+番茄"能做什么
- **RRF 融合**：三路结果排名融合，不依赖分数绝对值

### 2. 有温度的人设

AI 不是冷冰冰的百科全书，而是叫"小厨"的厨房老友：

- 说话像朋友聊天，先暖心回应再聊正事
- 不确定的就说"不太确定"，绝不瞎编
- 食材用量给具体数字，不说"少许""适量"

### 3. 查询缓存

重复问"红烧肉怎么做？"时，直接复用之前的检索上下文，跳过向量检索和 BM25 召回，AI 照常生成回答，既快又不丢质量。

### 4. 多模态支持

上传食材照片 → Doubao 视觉模型识别 → 自动检索匹配菜谱 → 生成推荐。

---

## ⚠️ 注意事项

- `.env` 文件包含 API 密钥，**已加入 .gitignore，不会被提交到 Git**
- `data/embedding_cache.json` 和 `data/chroma_db/` 体积较大，**已加入 .gitignore**
- 首次启动需要先运行 `ingest_data.py` 导入菜谱数据，否则检索为空
- 火山引擎 API 按量计费，请注意控制调用频率

---

## 📜 License

MIT
