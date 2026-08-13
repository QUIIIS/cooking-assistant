# ================================================================
# 文件名: config.py
# 功能: 配置加载器，加载 settings.yaml 和 .env 环境变量，合并为
#       统一的配置对象，供 LLMClient、VectorStore 等组件使用。
# ================================================================

"""
配置加载器

加载顺序: settings.yaml → .env 覆盖 → 返回配置对象
"""

import os
import yaml
from pathlib import Path
from typing import Dict, Any, Optional
from dotenv import load_dotenv
from src.utils.logger import logger


class ConfigObject:
    """通用配置对象，支持点号访问"""

    def __init__(self, data: Dict[str, Any]):
        for key, value in data.items():
            if isinstance(value, dict):
                value = ConfigObject(value)
            setattr(self, key, value)

    def __repr__(self):
        items = {k: v for k, v in self.__dict__.items() if not k.startswith("_")}
        return f"ConfigObject({items})"

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)


def init_config(config_path: Optional[str] = None) -> ConfigObject:
    """
    初始化配置

    1. 加载 .env 环境变量
    2. 加载 settings.yaml
    3. 用环境变量覆盖 YAML 中的占位符

    Args:
        config_path: settings.yaml 路径，默认 config/settings.yaml

    Returns:
        ConfigObject 配置对象
    """
    # 加载 .env
    env_path = Path(".env")
    if env_path.exists():
        load_dotenv(env_path)
        logger.debug(f"已加载 .env: {env_path}")
    else:
        logger.warning(".env 文件不存在，请复制 .env.example 并填写 API Key")

    # 加载 settings.yaml
    if config_path is None:
        config_path = Path("config/settings.yaml")
    else:
        config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        raw_config = yaml.safe_load(f)

    # 替换环境变量占位符
    resolved_config = _resolve_env_vars(raw_config)

    return ConfigObject(resolved_config)


def _resolve_env_vars(data: Any) -> Any:
    """
    递归替换配置中的环境变量占位符

    支持格式: ${VAR_NAME} 或 ${VAR_NAME:default_value}
    """
    import re

    if isinstance(data, dict):
        return {k: _resolve_env_vars(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [_resolve_env_vars(v) for v in data]
    elif isinstance(data, str):
        # 匹配 ${VAR_NAME} 或 ${VAR_NAME:default}
        def replace_env(match):
            full = match.group(1)
            if ":" in full:
                var_name, default = full.split(":", 1)
                return os.getenv(var_name, default)
            return os.getenv(full, "")

        return re.sub(r'\$\{([^}]+)\}', replace_env, data)
    else:
        return data


def get_config() -> ConfigObject:
    """获取全局配置（懒加载）"""
    return init_config()