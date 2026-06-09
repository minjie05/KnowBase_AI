"""
llm_util - LLM 工具模块

提供 LLM 客户端的加载和管理功能（支持 OpenAI 兼容接口和 DashScope）
"""

import os
from functools import lru_cache
from typing import Optional

from langchain_openai import ChatOpenAI


@lru_cache(maxsize=1)
def get_llm_client(
    model: Optional[str] = None,
    json_mode: bool = False,
    temperature: Optional[float] = None,
) -> ChatOpenAI:
    """
    获取 LLM 客户端单例

    Args:
        model: 模型名称，默认为环境变量 LLM_DEFAULT_MODEL
        json_mode: 是否返回 JSON 格式（启用 response_format={"type": "json_object"}）
        temperature: 采样温度，默认为环境变量 LLM_DEFAULT_TEMPERATURE

    Returns:
        ChatOpenAI 实例
    """
    api_key = os.getenv("OPENAI_API_KEY")
    api_base = os.getenv("OPENAI_API_BASE", "https://dashscope.aliyuncs.com/compatible-mode/v1")

    default_model = os.getenv("LLM_DEFAULT_MODEL", "qwen-flash")
    default_temperature = float(os.getenv("LLM_DEFAULT_TEMPERATURE", "0.1"))

    chosen_model = model or default_model
    chosen_temp = temperature if temperature is not None else default_temperature

    llm = ChatOpenAI(
        model=chosen_model,
        api_key=api_key,
        base_url=api_base,
        temperature=chosen_temp,
    )

    if json_mode:
        llm = llm.bind(response_format={"type": "json_object"})

    return llm
