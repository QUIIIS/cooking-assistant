# ================================================================
# 文件名: run_api.py
# 功能: 启动脚本，一键启动 API 服务。封装了环境检查、日志初始化、
#       服务启动命令，开发/生产环境通用。
# ================================================================

"""
API 启动脚本

使用方式: python scripts/run_api.py
"""

import sys
import os
from pathlib import Path

# 添加项目根目录到 Python 路径
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.logger import setup_logger


def check_env():
    """检查必要的环境变量和文件"""
    env_path = Path(".env")
    if not env_path.exists():
        print("⚠️  .env 文件不存在，请复制 .env.example 并填写 API Key")
        print("   cp .env.example .env")
        return False

    data_dir = Path("data/processed")
    if not data_dir.exists():
        print("⚠️  data/processed 目录不存在，请先运行数据导入脚本")
        print("   python scripts/ingest_data.py --data_dir <你的菜谱目录>")
        return False

    return True


def main():
    setup_logger()

    print("=" * 60)
    print("🍳 烹饪智能助手 API 启动")
    print("=" * 60)

    if not check_env():
        print("\n请完成上述检查后重新启动")
        sys.exit(1)

    import uvicorn

    host = os.getenv("API_HOST", "0.0.0.0")
    port = int(os.getenv("API_PORT", "8000"))
    reload = os.getenv("ENV", "dev") == "dev"

    print(f"\n启动地址: http://{host}:{port}")
    print(f"API 文档: http://{host}:{port}/docs")
    print(f"健康检查: http://{host}:{port}/api/health")
    print("\n按 Ctrl+C 停止服务\n")

    uvicorn.run(
        "src.api.main:app",
        host=host,
        port=port,
        reload=reload,
        log_level="info",
    )


if __name__ == "__main__":
    main()