"""
LLM 模型配置模块
定义三个模型（文本/视觉/向量）的配置数据结构
从 settings.yaml 加载配置，并处理环境变量替换
"""

import os
import yaml
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator
from src.utils.logger import logger


# ============================================================
# 第一部分：数据类定义（Pydantic 模型）
# 作用：定义配置的数据结构，自动校验类型和范围
# ============================================================

class TextModelConfig(BaseModel):
    """
    文本模型配置
    对应 settings.yaml 中 models.text 部分
    """
    name: str = Field(
        default="DeepSeek-V4-Flash",
        description="模型名称，仅用于日志显示"
    )
    model_id: str = Field(
        default="deepseek-v4-flash-ga-260731",
        description="火山引擎控制台创建的接入点ID"
    )
    temperature: float = Field(
        default=0.7,
        ge=0.0,           # >= 0
        le=2.0,           # <= 2
        description="温度参数：0=保守精准，1=平衡，2=天马行空"
    )
    max_tokens: int = Field(
        default=4096,
        ge=1,             # >= 1
        description="单次回答的最大输出 token 数"
    )

    @field_validator("model_id")
    @classmethod
    def model_id_not_empty(cls, v: str) -> str:
        """校验 model_id 不能为空字符串"""
        if not v or not v.strip():
            raise ValueError("model_id 不能为空")
        return v.strip()


class VisionModelConfig(BaseModel):
    """
    多模态模型配置
    对应 settings.yaml 中 models.vision 部分
    用于识别用户上传的食材/菜品图片
    """
    name: str = Field(
        default="Doubao-Seed-2.1-Turbo",
        description="模型名称"
    )
    model_id: str = Field(
        default="doubao-seed-2-1-turbo-260628",
        description="火山引擎接入点ID"
    )
    temperature: float = Field(
        default=0.3,
        ge=0.0,
        le=2.0,
        description="图片识别用低温度，减少幻觉和瞎编"
    )
    max_tokens: int = Field(
        default=2048,
        ge=1,
        description="图片描述不需要太长，2048 够用"
    )

    @field_validator("model_id")
    @classmethod
    def model_id_not_empty(cls, v: str) -> str:
        """校验 model_id 不能为空字符串"""
        if not v or not v.strip():
            raise ValueError("model_id 不能为空")
        return v.strip()


class EmbeddingModelConfig(BaseModel):
    """
    向量模型配置
    对应 settings.yaml 中 models.embedding 部分
    用于把菜谱文本转成向量，存入 ChromaDB
    """
    name: str = Field(
        default="Doubao-Embedding",
        description="模型名称"
    )
    model_id: str = Field(
        default="doubao-embedding-text-240715",
        description="火山引擎接入点ID"
    )
    dimension: int = Field(
        default=2560,
        ge=1,
        description="输出向量维度，Doubao Embedding 是 2560 维"
    )

    @field_validator("model_id")
    @classmethod
    def model_id_not_empty(cls, v: str) -> str:
        """校验 model_id 不能为空字符串"""
        if not v or not v.strip():
            raise ValueError("model_id 不能为空")
        return v.strip()


class VolcArkConfig(BaseModel):
    """
    火山引擎 API 配置
    对应 settings.yaml 中 volc_ark 部分
    """
    api_base: str = Field(
        default="https://ark.cn-beijing.volces.com/api/v3",
        description="火山引擎 API 地址，北京区域固定不变"
    )
    api_key: str = Field(
        default="",
        description="API 密钥，从 .env 文件读取"
    )

    @field_validator("api_key")
    @classmethod
    def api_key_not_empty(cls, v: str) -> str:
        """校验 API 密钥不能为空"""
        if not v or not v.strip():
            raise ValueError(
                "API 密钥未设置！请在 .env 文件中设置 VOLC_ARK_API_KEY"
            )
        return v.strip()


# ============================================================
# 第二部分：配置加载函数
# 作用：从 settings.yaml 读取配置，处理环境变量替换
# ============================================================

def _resolve_env_var(value: str) -> str:
    """
    替换字符串中的环境变量占位符

    支持格式：
      ${VAR_NAME} → 替换为环境变量 VAR_NAME 的值

    为什么需要？
      settings.yaml 中 api_key 写成 ${VOLC_ARK_API_KEY}
      不会把密钥明文写在配置文件里，保护隐私

    参数:
        value: 包含占位符的字符串，如 "${VOLC_ARK_API_KEY}"

    返回:
        替换后的字符串

    示例:
        _resolve_env_var("${VOLC_ARK_API_KEY}")
        → "sk-xxxxxxxxxxxxxxxx"  (从 .env 读取到的真实密钥)
    """
    # 只处理完全匹配 ${...} 的情况
    if value.startswith("${") and value.endswith("}"):
        env_var = value[2:-1]                     # 提取变量名
        resolved = os.getenv(env_var, "")         # 从环境变量读取
        if not resolved:
            logger.warning(
                f"环境变量 {env_var} 未设置，"
                f"请在 .env 文件中添加 {env_var}=你的密钥"
            )
        return resolved

    # 如果不是 ${...} 格式，原样返回
    return value


def load_config(config_path: Optional[str] = None) -> dict:
    """
    从 settings.yaml 加载所有配置

    加载流程：
    1. 找到 settings.yaml 文件
    2. 读取 YAML 内容
    3. 替换其中的环境变量占位符
    4. 返回配置字典

    参数:
        config_path: 配置文件路径，默认自动查找

    返回:
        配置字典，包含所有模块的配置参数

    示例:
        config = load_config()
        print(config["models"]["text"]["model_id"])
        → "deepseek-v4-flash-ga-260731"
    """
    # 第一步：加载 .env 环境变量
    load_dotenv()

    # 第二步：确定配置文件路径
    if config_path is None:
        # 自动查找：从当前文件往上两层到项目根目录
        project_root = Path(__file__).parent.parent.parent
        config_path = project_root / "config" / "settings.yaml"
    else:
        config_path = Path(config_path)

    # 第二步：检查文件是否存在
    if not config_path.exists():
        raise FileNotFoundError(
            f"配置文件不存在: {config_path}\n"
            f"请确保 config/settings.yaml 文件已创建"
        )

    # 第三步：读取 YAML 文件
    logger.info(f"加载配置文件: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        raw_config = yaml.safe_load(f)

    # 第四步：递归替换所有值中的环境变量占位符
    config = _replace_env_vars_recursive(raw_config)

    logger.info("配置文件加载成功")
    return config


def _replace_env_vars_recursive(obj):
    """
    递归遍历配置对象，替换所有字符串值中的环境变量

    为什么用递归？
    配置是嵌套的字典/列表结构，需要遍历每一层：
      volc_ark:
        api_key: "${VOLC_ARK_API_KEY}"  ← 需要替换这里

    参数:
        obj: 配置对象（字典、列表、字符串或其他）

    返回:
        替换后的配置对象
    """
    if isinstance(obj, dict):
        # 字典：对每个值递归处理
        return {key: _replace_env_vars_recursive(value) for key, value in obj.items()}

    elif isinstance(obj, list):
        # 列表：对每个元素递归处理
        return [_replace_env_vars_recursive(item) for item in obj]

    elif isinstance(obj, str):
        # 字符串：检查是否需要替换环境变量
        return _resolve_env_var(obj)

    else:
        # 数字、布尔值等：原样返回
        return obj


# ============================================================
# 第三部分：模型配置构建函数
# 作用：把加载的字典配置转为 Pydantic 对象，获得类型校验
# ============================================================

def build_model_configs(config: dict) -> dict:
    """
    把配置字典转为 Pydantic 模型对象

    为什么要转？
    1. 类型安全：Pydantic 自动校验每个字段的类型
    2. 代码提示：IDE 能自动补全字段名
    3. 错误提示：配置写错了会立刻报错，而不是运行时崩溃

    参数:
        config: load_config() 返回的配置字典

    返回:
        {
            "volc_ark": VolcArkConfig 对象,
            "text": TextModelConfig 对象,
            "vision": VisionModelConfig 对象,
            "embedding": EmbeddingModelConfig 对象,
        }

    示例:
        config_dict = load_config()
        configs = build_model_configs(config_dict)
        print(configs["text"].model_id)
        → "deepseek-v4-flash-ga-260731"
    """
    # 提取各个子配置
    volc_raw = config.get("volc_ark", {})
    models_raw = config.get("models", {})

    # 构建 Pydantic 对象（自动校验）
    volc_config = VolcArkConfig(**volc_raw)
    text_config = TextModelConfig(**models_raw.get("text", {}))
    vision_config = VisionModelConfig(**models_raw.get("vision", {}))
    embedding_config = EmbeddingModelConfig(**models_raw.get("embedding", {}))

    logger.info(
        f"模型配置加载完成: "
        f"文本={text_config.name}, "
        f"视觉={vision_config.name}, "
        f"向量={embedding_config.name}"
    )

    return {
        "volc_ark": volc_config,
        "text": text_config,
        "vision": vision_config,
        "embedding": embedding_config,
    }


# ============================================================
# 第四部分：便捷初始化函数
# 作用：其他模块只需调用这一个函数，一次性拿到所有配置
# ============================================================

# 全局缓存：避免重复加载配置文件
_config_cache: Optional[dict] = None


def init_config(config_path: Optional[str] = None) -> dict:
    """
    初始化所有配置（带缓存）

    用法：在 main.py 启动时调用一次，其他模块直接复用

    为什么用缓存？
    settings.yaml 只需要读一次，重复读浪费性能
    缓存起来，后续所有模块都能直接拿到配置

    参数:
        config_path: 配置文件路径，默认自动查找

    返回:
        包含所有模型配置的字典

    示例:
        configs = init_config()
        text_model = configs["text"]      # TextModelConfig 对象
        vision_model = configs["vision"]  # VisionModelConfig 对象
    """
    global _config_cache

    # 如果已经加载过，直接返回缓存
    if _config_cache is not None:
        return _config_cache

    # 加载 YAML 配置
    config_dict = load_config(config_path)

    # 构建 Pydantic 模型对象
    _config_cache = build_model_configs(config_dict)

    return _config_cache