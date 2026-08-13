"""
LLM API 客户端模块
封装火山引擎三个模型的 API 调用：
  1. DeepSeek-V4-Flash（文本对话）
  2. Doubao-Seed-2.1-Turbo（图片识别）
  3. Doubao-Embedding（文本转向量）
"""

import time
import base64
import json
import requests
from pathlib import Path
from typing import List, Optional, Union
from openai import OpenAI
from src.utils.logger import logger
from src.llm.models import init_config


class LLMClient:
    """
    LLM API 客户端

    封装了火山引擎三个模型的调用，外部只需：
        client = LLMClient()
        answer = client.chat("红烧肉怎么做？")
        vector = client.embed("五花肉 500g")
        description = client.vision("图片路径")
    """

    # ================================================================
    # 初始化
    # ================================================================

    def __init__(self, config_path: Optional[str] = None):
        """
        初始化客户端

        流程：
        1. 加载配置（从 settings.yaml + .env）
        2. 从配置中取出 API 地址和密钥
        3. 初始化 OpenAI SDK 客户端（火山引擎兼容 OpenAI 格式）
        4. 保存三个模型的配置，供后续调用

        参数:
            config_path: 配置文件路径，默认自动查找
        """
        # 第一步：加载所有配置
        configs = init_config(config_path)

        # 第二步：提取 API 配置
        volc_config = configs["volc_ark"]
        self.api_base = volc_config.api_base   # https://ark.cn-beijing.volces.com/api/v3
        self.api_key = volc_config.api_key     # 从 .env 读取的密钥

        # 第三步：保存三个模型配置
        self.text_config = configs["text"]          # DeepSeek-V4-Flash
        self.vision_config = configs["vision"]      # Doubao-Seed-2.1-Turbo
        self.embedding_config = configs["embedding"] # Doubao-Embedding

        # 第四步：初始化 OpenAI SDK 客户端
        # 火山引擎的 API 完全兼容 OpenAI 的接口格式
        # 所以只需要把 api_base 和 api_key 替换成火山引擎的就行
        self._client = OpenAI(
            base_url=self.api_base,    # 替换为火山引擎地址
            api_key=self.api_key,      # 替换为火山引擎密钥
        )

        logger.info(
            f"LLM 客户端初始化完成 "
            f"(文本: {self.text_config.name}, "
            f"视觉: {self.vision_config.name}, "
            f"向量: {self.embedding_config.name})"
        )

    # ================================================================
    # 文本对话
    # ================================================================

    def chat(
        self,
        messages: List[dict],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        max_retries: int = 3,
    ) -> str:
        """
        调用文本模型进行对话

        这是最核心的函数，所有 RAG 问答最终都通过它生成回答

        参数:
            messages: 对话消息列表，OpenAI 格式：
                [
                    {"role": "system", "content": "你是一个专业厨师..."},
                    {"role": "user", "content": "红烧肉怎么做？"},
                    {"role": "assistant", "content": "好的，红烧肉..."},
                    {"role": "user", "content": "糖色怎么炒？"}
                ]
            temperature: 温度参数，None 则用配置文件默认值
            max_tokens: 最大输出长度，None 则用配置文件默认值
            max_retries: 失败重试次数（网络波动、API限流时自动重试）

        返回:
            模型的回答文本

        异常:
            RuntimeError: 重试 max_retries 次后仍然失败
        """
        # 使用配置文件默认值，但允许调用者覆盖
        temp = temperature if temperature is not None else self.text_config.temperature
        max_tok = max_tokens if max_tokens is not None else self.text_config.max_tokens

        # 重试循环
        for attempt in range(max_retries):
            try:
                # 调用火山引擎 API（兼容 OpenAI SDK）
                response = self._client.chat.completions.create(
                    model=self.text_config.model_id,   # deepseek-v4-flash-ga-260731
                    messages=messages,                  # 对话历史
                    temperature=temp,                   # 创意度
                    max_tokens=max_tok,                 # 最大输出
                )

                # 提取回答内容
                answer = response.choices[0].message.content

                # 记录 token 用量（方便监控成本）
                usage = response.usage
                if usage:
                    logger.debug(
                        f"Token 用量: 输入={usage.prompt_tokens}, "
                        f"输出={usage.completion_tokens}, "
                        f"总计={usage.total_tokens}"
                    )

                return answer

            except Exception as e:
                # 打印错误信息
                logger.warning(
                    f"API 调用失败 (第 {attempt + 1}/{max_retries} 次): "
                    f"{type(e).__name__}: {e}"
                )

                # 如果不是最后一次尝试，等待后重试
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt  # 1秒、2秒、4秒 指数退避
                    logger.info(f"等待 {wait_time} 秒后重试...")
                    time.sleep(wait_time)
                else:
                    # 重试次数用完，抛出异常
                    raise RuntimeError(
                        f"文本模型调用失败，已重试 {max_retries} 次: {e}"
                    ) from e

        # 理论上不会走到这里（上面的循环会 return 或 raise）
        raise RuntimeError("文本模型调用失败，未知错误")

    # ================================================================
    # 图片识别
    # ================================================================

    def vision(
        self,
        image_source: Union[str, Path],
        prompt: str = "请详细描述这张图片中的食材、菜品或烹饪状态。",
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        max_retries: int = 3,
    ) -> str:
        """
        调用视觉模型识别图片

        用途：
        - 用户上传冰箱照片 → 识别有哪些食材
        - 用户拍成品菜 → 评价卖相
        - 用户拍烹饪过程 → 判断步骤是否正确

        参数:
            image_source: 图片路径（本地文件路径）
            prompt: 给模型的提示词（你想让模型"看"什么）
            temperature: 温度参数，None 则用默认值
            max_tokens: 最大输出长度
            max_retries: 失败重试次数

        返回:
            模型对图片的描述文本

        示例:
            client = LLMClient()
            result = client.vision(
                "冰箱照片.jpg",
                prompt="请列出图片中能看到的所有食材"
            )
            → "图片中可以看到：鸡蛋、番茄、土豆、青椒..."
        """
        # 第一步：把图片转成 base64 编码
        # 因为 API 只能传文本，图片需要先编码成 base64 字符串
        image_path = Path(image_source)
        if not image_path.exists():
            raise FileNotFoundError(f"图片文件不存在: {image_source}")

        with open(image_path, "rb") as f:
            image_data = base64.b64encode(f.read()).decode("utf-8")

        # 第二步：根据文件扩展名确定 MIME 类型
        suffix = image_path.suffix.lower()
        mime_map = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".gif": "image/gif",
            ".webp": "image/webp",
        }
        mime_type = mime_map.get(suffix, "image/jpeg")  # 默认按 jpeg 处理

        # 第三步：构建多模态消息
        # 火山引擎支持 OpenAI 格式的多模态 API
        messages = [
            {
                "role": "user",
                "content": [
                    # 文本部分：告诉模型要做什么
                    {"type": "text", "text": prompt},
                    # 图片部分：base64 编码的图片
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime_type};base64,{image_data}"
                        },
                    },
                ],
            }
        ]

        # 第四步：调用视觉模型
        temp = temperature if temperature is not None else self.vision_config.temperature
        max_tok = max_tokens if max_tokens is not None else self.vision_config.max_tokens

        for attempt in range(max_retries):
            try:
                response = self._client.chat.completions.create(
                    model=self.vision_config.model_id,  # doubao-seed-2-1-turbo-260628
                    messages=messages,
                    temperature=temp,
                    max_tokens=max_tok,
                )

                description = response.choices[0].message.content
                logger.info(f"图片识别成功: {image_path.name}")
                return description

            except Exception as e:
                logger.warning(
                    f"视觉模型调用失败 (第 {attempt + 1}/{max_retries} 次): "
                    f"{type(e).__name__}: {e}"
                )

                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt
                    logger.info(f"等待 {wait_time} 秒后重试...")
                    time.sleep(wait_time)
                else:
                    raise RuntimeError(
                        f"视觉模型调用失败，已重试 {max_retries} 次: {e}"
                    ) from e

        raise RuntimeError("视觉模型调用失败，未知错误")

    # ================================================================
    # 图片识别（直接接收 base64，适配前端多模态上传）
    # ================================================================

    def vision_base64(
        self,
        image_base64: str,
        prompt: str = "请详细描述这张图片中的食材、菜品或烹饪状态。",
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        max_retries: int = 3,
    ) -> str:
        """
        调用视觉模型识别图片（直接接收 base64 编码）

        与 vision() 的区别：vision() 接收本地文件路径，vision_base64() 接收 base64 字符串。
        前端图片上传后已经压缩成 base64 dataURL，此方法直接使用，无需写临时文件。

        参数:
            image_base64: 前端传来的 base64 图片（data URL 或纯 base64）
            prompt: 给模型的提示词
            temperature: 温度参数
            max_tokens: 最大输出长度
            max_retries: 失败重试次数

        返回:
            模型对图片的描述文本
        """
        # 确保是完整的 data URL 格式
        if not image_base64.startswith("data:"):
            image_base64 = f"data:image/jpeg;base64,{image_base64}"

        # 构建多模态消息
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": image_base64},
                    },
                ],
            }
        ]

        temp = temperature if temperature is not None else self.vision_config.temperature
        max_tok = max_tokens if max_tokens is not None else self.vision_config.max_tokens

        for attempt in range(max_retries):
            try:
                response = self._client.chat.completions.create(
                    model=self.vision_config.model_id,
                    messages=messages,
                    temperature=temp,
                    max_tokens=max_tok,
                )

                description = response.choices[0].message.content
                logger.info(f"图片识别成功 (base64, len={len(image_base64)})")
                return description

            except Exception as e:
                logger.warning(
                    f"视觉模型调用失败 (第 {attempt + 1}/{max_retries} 次): "
                    f"{type(e).__name__}: {e}"
                )

                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt
                    logger.info(f"等待 {wait_time} 秒后重试...")
                    time.sleep(wait_time)
                else:
                    raise RuntimeError(
                        f"视觉模型调用失败，已重试 {max_retries} 次: {e}"
                    ) from e

        raise RuntimeError("视觉模型调用失败，未知错误")

    # ================================================================
    # 文本向量化（单条）
    # ================================================================

    def embed(
        self,
        text: str,
        max_retries: int = 3,
    ) -> List[float]:
        """
        把单条文本转成向量

        用途：
        - 把菜谱分块转成向量，存入 ChromaDB
        - 把用户问题转成向量，用于检索

        参数:
            text: 要向量化的文本，如 "五花肉焯水后切块..."
            max_retries: 失败重试次数

        返回:
            向量列表，长度 = 1024
        """
        url = f"{self.api_base}/embeddings/multimodal"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        payload = {
            "model": self.embedding_config.model_id,
            "input": [{"type": "text", "text": text}],
            "encoding_format": "float",
        }

        for attempt in range(max_retries):
            try:
                response = requests.post(url, json=payload, headers=headers, timeout=30)
                result = response.json()
                if "data" in result and "embedding" in result["data"]:
                    return result["data"]["embedding"]
                raise RuntimeError(f"Embedding 返回格式异常: {result}")

            except Exception as e:
                logger.warning(
                    f"向量化失败 (第 {attempt + 1}/{max_retries} 次): {e}"
                )
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                else:
                    raise RuntimeError(f"向量化失败: {e}") from e

        raise RuntimeError("向量化失败，未知错误")

    # ================================================================
    # 文本向量化（批量）
    # ================================================================

    def embed_batch(
        self,
        texts: List[str],
        max_retries: int = 3,
    ) -> List[List[float]]:
        """
        批量向量化多条文本

        注意：Doubao-embedding-vision 的 multimodal API 不支持批量，
        所以逐条调用 embed()

        参数:
            texts: 文本列表
            max_retries: 失败重试次数

        返回:
            向量列表的列表
        """
        vectors = []
        session = requests.Session()
        session.headers.update({
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        })
        url = f"{self.api_base}/embeddings/multimodal"

        for i, text in enumerate(texts):
            payload = {
                "model": self.embedding_config.model_id,
                "input": [{"type": "text", "text": text}],
                "encoding_format": "float",
            }
            for attempt in range(max_retries):
                try:
                    response = session.post(url, json=payload, timeout=30)
                    result = response.json()
                    if "data" in result and "embedding" in result["data"]:
                        vectors.append(result["data"]["embedding"])
                        break
                    raise RuntimeError(f"Embedding 返回格式异常: {result}")
                except Exception as e:
                    if attempt < max_retries - 1:
                        time.sleep(2 ** attempt)
                    else:
                        raise RuntimeError(f"批量向量化失败: {e}") from e

            if (i + 1) % 20 == 0:
                logger.info(f"向量化进度: {i + 1}/{len(texts)}")

        session.close()
        logger.info(f"批量向量化完成: {len(texts)} 条文本")
        return vectors