# 文件名: config.py
# 功能: 配置加载器，作为 models.py 中 init_config 的便捷重导出，
#       同时提供 ConfigObject 工具类用于其他场景。

"""
配置加载器

init_config() → 实际调用 src.llm.models.init_config()，返回 Pydantic 配置对象
ConfigObject  → 通用点号访问工具类
get_config()  → 便捷函数
"""

from src.llm.models import init_config, load_config
from src.utils.logger import logger


class ConfigObject:
    """通用配置对象，支持点号访问"""

    def __init__(self, data: dict):
        for key, value in data.items():
            if isinstance(value, dict):
                value = ConfigObject(value)
            setattr(self, key, value)

    def __repr__(self):
        items = {k: v for k, v in self.__dict__.items() if not k.startswith("_")}
        return f"ConfigObject({items})"

    def get(self, key: str, default=None):
        return getattr(self, key, default)


def get_config():
    """获取全局配置"""
    return init_config()