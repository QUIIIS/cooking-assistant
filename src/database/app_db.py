"""
应用数据库模块
基于 Python 内置 SQLite3 存储烹饪助手的业务数据：对话历史、消息记录、收藏菜谱。

为什么用 SQLite？
  - Python 标准库内置（`import sqlite3`），无需安装任何第三方服务
  - 单文件存储，便于备份、迁移、部署（和 ChromaDB / inverted_index.json 一起放在 data/ 目录下）
  - 支持标准 SQL 查询，追加单条消息效率高，个人单机场景完全足够
  - 后续若升级多用户/云端部署，只需将 sqlite3 换成 SQLAlchemy + MySQL，上层调用接口基本不变

数据模型（3 张表）：
  1. conversations   - 对话元信息（ID、标题、时间）
  2. messages        - 消息明细（每个对话下的 user/ai 消息）
  3. favorites       - 收藏的菜谱（AI 回答完整内容 + 摘要 + 菜名）

使用示例：
    db = AppDB(db_path="./data/app.db")
    db.init_db()

    # 新建对话
    conv_id = db.create_conversation("小酥肉")
    db.append_message(conv_id, "user", "小酥肉怎么做？", 1234567890)
    db.append_message(conv_id, "ai",   "先准备猪肉、鸡蛋、淀粉...", 1234567891)

    # 取所有对话（侧边栏）
    convs = db.get_conversations()

    # 打开某条对话
    conv, msgs = db.get_conversation(conv_id)

    # 收藏
    fav_id = db.add_favorite("小酥肉", "家常做法，注意油温...", "【完整回答】...", conv_id)
    favs = db.get_favorites()
"""

import sqlite3
import time
import json
import string
import random
import hashlib
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any
from contextlib import contextmanager
from src.utils.logger import logger


class AppDB:
    """
    SQLite 应用数据库（对话历史 + 消息 + 收藏）

    所有操作内部都使用参数化查询以防止 SQL 注入。
    为避免多线程问题，每次操作都重新获取连接（check_same_thread=False）。
    """

    # ================================================================
    # 初始化 & 连接管理
    # ================================================================

    def __init__(self, db_path: str = "./data/app.db"):
        """
        初始化应用数据库实例

        参数:
            db_path: SQLite 数据库文件路径，默认 ./data/app.db
                     若父目录不存在会自动创建
        """
        db_file = Path(db_path)
        db_file.parent.mkdir(parents=True, exist_ok=True)
        self._db_path = str(db_file.resolve())
        logger.info(f"应用数据库实例就绪: {self._db_path}")

    @contextmanager
    def _get_conn(self):
        """
        获取 SQLite 连接（上下文管理器，自动 commit + 关闭）
        开启外键约束，row_factory=sqlite3.Row 使查询结果可按字段名访问
        """
        conn = sqlite3.connect(self._db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception as e:
            conn.rollback()
            raise e
        finally:
            conn.close()

    # ================================================================
    # 工具：生成唯一 ID
    # ================================================================

    @staticmethod
    def _gen_id(prefix: str) -> str:
        """
        生成类 nanoid 风格的可读唯一 ID（例: conv_a3f9_k7xz, fav_m2n8_3pqr）
        避免 SQLite 自增整数 ID，便于前端直接引用 & 跨表迁移
        """
        alphabet = string.ascii_lowercase + string.digits
        rand1 = ''.join(random.choices(alphabet, k=4))
        rand2 = ''.join(random.choices(alphabet, k=4))
        return f"{prefix}_{rand1}_{rand2}"

    # ================================================================
    # 建表（服务启动时调用一次，幂等）
    # ================================================================

    def init_db(self):
        """
        创建业务表 + 常用索引（IF NOT EXISTS 保证幂等）

        表结构：
          users(id PK, username, password_hash, display_name, role, max_queries, query_count, created_at)
          conversations(id PK, title, user_id, created_at, updated_at)
          messages(id PK AUTO, conversation_id FK->conversations, role, content, ts)
          favorites(id PK, dish_name, summary, content, conversation_id, user_id, saved_at)
          context_cache(id PK, query_text, query_embedding, context_summary, user_id, ...)
        """
        with self._get_conn() as conn:
            cur = conn.cursor()

            # --- 用户表 ---
            cur.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id              TEXT PRIMARY KEY,
                    username        TEXT UNIQUE NOT NULL,
                    password_hash   TEXT NOT NULL,
                    display_name    TEXT NOT NULL DEFAULT '用户',
                    role            TEXT NOT NULL DEFAULT 'user',
                    max_queries     INTEGER NOT NULL DEFAULT 0,
                    query_count     INTEGER NOT NULL DEFAULT 0,
                    created_at      INTEGER NOT NULL
                )
            """)

            # --- 对话表 ---
            cur.execute("""
                CREATE TABLE IF NOT EXISTS conversations (
                    id         TEXT PRIMARY KEY,
                    title      TEXT NOT NULL DEFAULT '新对话',
                    user_id    TEXT NOT NULL DEFAULT 'default',
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                )
            """)

            cur.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    role            TEXT NOT NULL CHECK (role IN ('user', 'ai')),
                    content         TEXT NOT NULL,
                    image_base64    TEXT DEFAULT NULL,
                    ts              INTEGER NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                )
            """)

            try:
                cur.execute("ALTER TABLE messages ADD COLUMN image_base64 TEXT DEFAULT NULL")
            except Exception:
                pass

            cur.execute("""
                CREATE TABLE IF NOT EXISTS favorites (
                    id              TEXT PRIMARY KEY,
                    dish_name       TEXT NOT NULL DEFAULT '收藏的菜谱',
                    summary         TEXT NOT NULL DEFAULT '',
                    content         TEXT NOT NULL,
                    conversation_id TEXT,
                    user_id         TEXT NOT NULL DEFAULT 'default',
                    saved_at        INTEGER NOT NULL
                )
            """)

            cur.execute("""
                CREATE TABLE IF NOT EXISTS context_cache (
                    id              TEXT PRIMARY KEY,
                    query_text      TEXT NOT NULL,
                    query_embedding TEXT NOT NULL,
                    context_summary TEXT NOT NULL,
                    user_id         TEXT NOT NULL DEFAULT 'default',
                    used_count      INTEGER DEFAULT 1,
                    last_used       INTEGER NOT NULL,
                    created_at      INTEGER NOT NULL
                )
            """)

            # 兼容旧库：补充 user_id 列
            for tbl in ('conversations', 'favorites', 'context_cache'):
                try:
                    cur.execute(f"ALTER TABLE {tbl} ADD COLUMN user_id TEXT NOT NULL DEFAULT 'default'")
                except Exception:
                    pass

            # 索引
            cur.execute("CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_messages_ts   ON messages(ts)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_fav_saved_at  ON favorites(saved_at)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_conv_updated  ON conversations(updated_at)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_conv_user     ON conversations(user_id)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_fav_user      ON favorites(user_id)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_cache_user    ON context_cache(user_id)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_cache_last_used ON context_cache(last_used)")

            # 预建用户（幂等）
            self._ensure_users(cur)

            # 统计
            cur.execute("SELECT COUNT(*) FROM conversations")
            n_conv = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM messages")
            n_msg = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM favorites")
            n_fav = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM users")
            n_usr = cur.fetchone()[0]

        logger.info(
            f"应用数据库建表完成: 用户={n_usr}人, 对话={n_conv}条, 消息={n_msg}条, 收藏={n_fav}条, "
            f"DB文件={self._db_path}"
        )

    def _ensure_users(self, cur):
        """预建3个用户，已存在则跳过"""
        now = int(time.time() * 1000)
        default_users = [
            ("user_zil",      "zil",      "zil123",     "我",      "admin"),
            ("user_npy",      "npy",      "npy123",     "女朋友",  "user"),
            ("user_guest",    "guest",    "guest123",   "访客",    "guest"),
        ]
        for uid, uname, pwd, dname, role in default_users:
            cur.execute("SELECT id FROM users WHERE id = ?", (uid,))
            if not cur.fetchone():
                pwd_hash = self._hash_pwd(pwd)
                cur.execute(
                    "INSERT INTO users (id, username, password_hash, display_name, role, max_queries, query_count, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, 0, ?)",
                    (uid, uname, pwd_hash, dname, role, 0 if role != 'guest' else 50, now),
                )
                logger.info(f"预建用户: {uname} ({dname})")

    @staticmethod
    def _hash_pwd(pwd: str) -> str:
        return hashlib.sha256(("cooking-salt-" + pwd).encode()).hexdigest()

    # ================================================================
    # 对话 CRUD
    # ================================================================

    def create_conversation(self, title: str = "新对话", user_id: str = "default") -> str:
        """
        新建一个空对话

        参数: title - 对话标题，user_id - 所属用户
        返回: 新建对话的 ID (str)
        """
        now = int(time.time() * 1000)
        conv_id = self._gen_id("conv")
        safe_title = (title or "新对话").strip()[:50]
        with self._get_conn() as conn:
            conn.execute(
                "INSERT INTO conversations (id, title, user_id, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (conv_id, safe_title, user_id, now, now),
            )
        logger.debug(f"新建对话: id={conv_id}, title={safe_title}, user={user_id}")
        return conv_id

    def get_conversations(self, user_id: str = "default") -> List[Dict[str, Any]]:
        """
        获取指定用户的对话列表（按 updated_at 倒序）
        """
        sql = """
            SELECT c.id, c.title, c.created_at, c.updated_at, COUNT(m.id) AS message_count
            FROM conversations c
            LEFT JOIN messages m ON m.conversation_id = c.id
            WHERE c.user_id = ?
            GROUP BY c.id
            ORDER BY c.updated_at DESC
        """
        with self._get_conn() as conn:
            rows = conn.execute(sql, (user_id,)).fetchall()
        return [dict(r) for r in rows]

    def get_conversation(self, conv_id: str, user_id: str = "default") -> Optional[Tuple[Dict[str, Any], List[Dict[str, Any]]]]:
        """
        获取单条对话，需验证 user_id
        """
        with self._get_conn() as conn:
            conv_row = conn.execute(
                "SELECT id, title, created_at, updated_at FROM conversations WHERE id = ? AND user_id = ?",
                (conv_id, user_id),
            ).fetchone()
            if conv_row is None:
                return None
            msg_rows = conn.execute(
                "SELECT id, conversation_id, role, content, image_base64, ts FROM messages "
                "WHERE conversation_id = ? ORDER BY ts ASC, id ASC",
                (conv_id,),
            ).fetchall()
        conv = dict(conv_row)
        msgs = [dict(r) for r in msg_rows]
        logger.debug(f"打开对话: id={conv_id}, 消息数={len(msgs)}, user={user_id}")
        return conv, msgs

    def update_conversation_title(self, conv_id: str, new_title: str, user_id: str = "default") -> bool:
        safe_title = (new_title or "新对话").strip()[:50]
        now = int(time.time() * 1000)
        with self._get_conn() as conn:
            cur = conn.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ? AND user_id = ?",
                (safe_title, now, conv_id, user_id),
            )
        ok = cur.rowcount > 0
        if ok:
            logger.debug(f"更新对话标题: id={conv_id} -> {safe_title}")
        return ok

    def touch_conversation(self, conv_id: str) -> None:
        now = int(time.time() * 1000)
        with self._get_conn() as conn:
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conv_id),
            )

    def delete_conversation(self, conv_id: str, user_id: str = "default") -> bool:
        with self._get_conn() as conn:
            cur = conn.execute("DELETE FROM conversations WHERE id = ? AND user_id = ?", (conv_id, user_id))
        ok = cur.rowcount > 0
        if ok:
            logger.info(f"删除对话: id={conv_id}, user={user_id}")
        return ok

    # ================================================================
    # 消息操作
    # ================================================================

    def append_message(
        self,
        conv_id: str,
        role: str,
        content: str,
        ts: Optional[int] = None,
        image_base64: Optional[str] = None,
    ) -> Optional[int]:
        """
        向指定对话追加一条消息。若对话不存在会先创建一个。

        参数:
            conv_id: 对话 ID
            role:   'user' 或 'ai'（CHECK 约束会校验，非法值报错）
            content: 消息文本
            ts:     毫秒时间戳，None 则用当前时间
            image_base64: 用户上传的图片（仅 user 消息，base64 格式）

        返回: 新插入消息的自增 ID，失败返回 None
        """
        if role not in ("user", "ai"):
            logger.error(f"append_message: 非法 role={role}")
            return None

        ts = ts or int(time.time() * 1000)

        with self._get_conn() as conn:
            exists = conn.execute(
                "SELECT 1 FROM conversations WHERE id = ?", (conv_id,)
            ).fetchone()
            if not exists:
                now = int(time.time() * 1000)
                conn.execute(
                    "INSERT INTO conversations (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                    (conv_id, "新对话", now, now),
                )
                logger.debug(f"append_message: 自动创建缺失对话 id={conv_id}")

            cur = conn.execute(
                "INSERT INTO messages (conversation_id, role, content, image_base64, ts) "
                "VALUES (?, ?, ?, ?, ?)",
                (conv_id, role, content, image_base64, ts),
            )
            new_id = cur.lastrowid

            # 触发 updated_at 更新
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (ts, conv_id),
            )

        logger.debug(
            f"追加消息: conv={conv_id}, role={role}, "
            f"content_len={len(content)}, has_image={image_base64 is not None}, msg_id={new_id}"
        )
        return new_id

    # ================================================================
    # 收藏 CRUD
    # ================================================================

    def add_favorite(
        self,
        dish_name: str,
        summary: str,
        content: str,
        conversation_id: Optional[str] = None,
        user_id: str = "default",
    ) -> Optional[str]:
        with self._get_conn() as conn:
            existed = conn.execute(
                "SELECT id FROM favorites WHERE content = ? AND user_id = ?", (content, user_id)
            ).fetchone()
            if existed:
                logger.debug(f"收藏重复，跳过: content长度={len(content)}")
                return existed["id"]

            fav_id = self._gen_id("fav")
            safe_name = (dish_name or "收藏的菜谱").strip()[:30]
            safe_summary = (summary or "").strip()[:120]
            now = int(time.time() * 1000)

            conn.execute(
                "INSERT INTO favorites (id, dish_name, summary, content, conversation_id, user_id, saved_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (fav_id, safe_name, safe_summary, content, conversation_id, user_id, now),
            )

        logger.info(f"新增收藏: id={fav_id}, dish={safe_name}, user={user_id}")
        return fav_id

    def get_favorites(self, user_id: str = "default") -> List[Dict[str, Any]]:
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT id, dish_name, summary, content, conversation_id, saved_at "
                "FROM favorites WHERE user_id = ? ORDER BY saved_at DESC",
                (user_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def is_favorited(self, content: str, user_id: str = "default") -> bool:
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT 1 FROM favorites WHERE content = ? AND user_id = ? LIMIT 1", (content, user_id)
            ).fetchone()
        return row is not None

    def delete_favorite(self, fav_id: str, user_id: str = "default") -> bool:
        with self._get_conn() as conn:
            cur = conn.execute("DELETE FROM favorites WHERE id = ? AND user_id = ?", (fav_id, user_id))
        ok = cur.rowcount > 0
        if ok:
            logger.info(f"删除收藏: id={fav_id}, user={user_id}")
        return ok

    def insert_cache_entry(
        self,
        query_text: str,
        query_embedding: List[float],
        context_summary: str,
        user_id: str = "default",
    ) -> Optional[str]:
        self._cleanup_cache(user_id=user_id)

        cache_id = self._gen_id("cache")
        now = int(time.time() * 1000)
        emb_json = json.dumps(query_embedding)

        with self._get_conn() as conn:
            conn.execute(
                "INSERT INTO context_cache (id, query_text, query_embedding, context_summary, user_id, used_count, last_used, created_at) "
                "VALUES (?, ?, ?, ?, ?, 1, ?, ?)",
                (cache_id, query_text[:200], emb_json, context_summary, user_id, now, now),
            )

        return cache_id

    def _cleanup_cache(self, max_entries: int = 1000, ttl_days: int = 30, user_id: str = "default"):
        now = int(time.time() * 1000)
        ttl_ms = ttl_days * 24 * 3600 * 1000

        with self._get_conn() as conn:
            conn.execute(
                "DELETE FROM context_cache WHERE last_used < ? AND user_id = ?",
                (now - ttl_ms, user_id),
            )
            count = conn.execute(
                "SELECT COUNT(*) FROM context_cache WHERE user_id = ?", (user_id,)
            ).fetchone()[0]
            if count > max_entries:
                conn.execute(
                    "DELETE FROM context_cache WHERE id IN ("
                    "SELECT id FROM context_cache WHERE user_id = ? ORDER BY last_used ASC LIMIT ?"
                    ")",
                    (user_id, count - max_entries),
                )

    def get_cache_stats(self, user_id: str = "default") -> Dict[str, int]:
        with self._get_conn() as conn:
            count = conn.execute(
                "SELECT COUNT(*) FROM context_cache WHERE user_id = ?", (user_id,)
            ).fetchone()[0]
        return {"cache_entries": count}

    # ================================================================
    # 用户管理
    # ================================================================

    def login(self, username: str, password: str) -> Optional[Dict[str, Any]]:
        """验证用户名密码，返回用户信息；失败返回 None"""
        pwd_hash = self._hash_pwd(password)
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT id, username, display_name, role, max_queries, query_count "
                "FROM users WHERE username = ? AND password_hash = ?",
                (username, pwd_hash),
            ).fetchone()
        if row:
            return dict(row)
        return None

    def check_quota(self, user_id: str) -> Tuple[bool, int, int]:
        """
        检查用户配额。返回 (是否允许, 已用次数, 最大次数)
        max_queries=0 表示无限制
        """
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT max_queries, query_count FROM users WHERE id = ?", (user_id,)
            ).fetchone()
        if not row:
            return (False, 0, 0)
        mx = row["max_queries"]
        used = row["query_count"]
        if mx == 0:
            return (True, used, 0)
        return (used < mx, used, mx)

    def incr_query_count(self, user_id: str) -> None:
        with self._get_conn() as conn:
            conn.execute(
                "UPDATE users SET query_count = query_count + 1 WHERE id = ?", (user_id,)
            )

    def get_user(self, user_id: str) -> Optional[Dict[str, Any]]:
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT id, username, display_name, role, max_queries, query_count FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
        return dict(row) if row else None

    def update_guest_quota(self, max_queries: int) -> bool:
        """修改访客配额限制"""
        with self._get_conn() as conn:
            cur = conn.execute(
                "UPDATE users SET max_queries = ? WHERE role = 'guest'", (max_queries,)
            )
        return cur.rowcount > 0

    # ================================================================
    # 调试 / 健康检查
    # ================================================================

    def stats(self) -> Dict[str, int]:
        with self._get_conn() as conn:
            nc = conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
            nm = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
            nf = conn.execute("SELECT COUNT(*) FROM favorites").fetchone()[0]
        return {"conversations": nc, "messages": nm, "favorites": nf}