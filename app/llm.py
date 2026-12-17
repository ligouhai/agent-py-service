"""LLM 封装：兼容 OpenAI 协议（DeepSeek / Qwen / 智谱等均可），无 Key 自动 Mock。

TS 对照：AsyncOpenAI ≈ openai-node；`async for` 消费流 ≈ `for await`。
"""
import asyncio
import os
from typing import AsyncIterator, Dict, List

from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com/v1")
MODEL = os.getenv("OPENAI_MODEL", "deepseek-chat")
MOCK = not API_KEY

_client = None
if not MOCK:
    from openai import AsyncOpenAI

    _client = AsyncOpenAI(api_key=API_KEY, base_url=BASE_URL)

Messages = List[Dict[str, str]]


async def complete(messages: Messages, temperature: float = 0.0) -> str:
    """一次性返回（用于意图识别、query 改写等小任务）。"""
    if MOCK:
        return ""  # Mock 模式下由调用方走规则兜底
    resp = await _client.chat.completions.create(
        model=MODEL, messages=messages, temperature=temperature
    )
    return (resp.choices[0].message.content or "").strip()


async def stream(messages: Messages, mock_text: str = "", force_text: bool = False) -> AsyncIterator[str]:
    """流式返回 token（用于最终回答）。force_text=True 时直接分片吐固定文本（拒答话术）。"""
    if MOCK or force_text:
        for i in range(0, len(mock_text), 4):
            await asyncio.sleep(0.03)  # 模拟首字延迟与吐字节奏
            yield mock_text[i : i + 4]
        return
    resp = await _client.chat.completions.create(
        model=MODEL, messages=messages, temperature=0.3, stream=True
    )
    async for chunk in resp:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content
