"""
日志工具模块
基于 loguru，比 Python 自带的 logging 更好用
"""

import sys
from pathlib import Path
from loguru import logger


def setup_logger(
    log_level: str = "INFO",
    log_format: str = "{time:YYYY-MM-DD HH:mm:ss} | {level} | {name}:{function}:{line} | {message}",
    rotation: str = "10 MB",
    retention: str = "7 days",
) -> None:
    """
    初始化日志系统，一次配置全局生效

    参数:
        log_level: 日志级别，DEBUG < INFO < WARNING < ERROR
                   开发时用 DEBUG，部署后改成 INFO
        log_format: 日志输出格式
                    {time} 时间、{level} 级别、{name} 模块名
                    {function} 函数名、{line} 行号、{message} 日志内容
        rotation: 日志文件大小超过多少就创建新文件
        retention: 旧日志保留多久后自动删除
    """
    # 第一步：移除默认的日志处理器（避免重复输出）
    logger.remove()

    # 第二步：添加控制台输出（彩色，方便开发时看）
    logger.add(
        sys.stdout,                          # 输出到终端
        level=log_level,                     # 只有 >= 这个级别的日志才显示
        format=log_format,                   # 输出格式
        colorize=True,                       # 彩色输出（ERROR红色、WARNING黄色）
    )

    # 第三步：确保日志目录存在
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)             # exist_ok=True 表示目录存在也不报错

    # 第四步：添加文件输出（持久化，方便排查历史问题）
    logger.add(
        log_dir / "cooking_assistant_{time:YYYY-MM-DD}.log",  # 每天一个日志文件
        level=log_level,
        format=log_format,
        rotation=rotation,                   # 单个文件超过10MB自动切分
        retention=retention,                 # 7天前的日志自动删除
        encoding="utf-8",                    # 中文日志不乱码
    )

    # 第五步：返回配置好的 logger，其他模块直接 import 就能用
    return logger