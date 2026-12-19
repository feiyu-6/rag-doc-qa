"""LLM 客户端抽象：OpenAI-compatible / fake。

注意：API Key 只从环境变量读取，日志中禁止输出任何密钥或完整请求体。
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from typing import Callable, List, Optional

from .config import Settings

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """LLM 调用失败（网络错误、鉴权失败、返回为空等）。"""


class LLMClient(ABC):
    """最小可用的 Chat Completion 接口。"""

    name: str = "base"

    @abstractmethod
    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """返回模型输出的纯文本。"""


class OpenAICompatibleLLM(LLMClient):
    """调用任意兼容 OpenAI Chat Completions 的服务。"""

    name = "openai_compatible"

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        timeout: float = 30.0,
        max_retries: int = 2,
        temperature: float = 0.0,
        max_tokens: int = 512,
        client=None,
        sleep_fn: Optional[Callable[[float], None]] = None,
    ) -> None:
        self.api_key = api_key or ""
        self.base_url = base_url
        self.model = model
        self.timeout = timeout
        self.max_retries = max(int(max_retries), 0)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = client
        self._sleep = sleep_fn or time.sleep

    @property
    def _api(self):
        if self._client is None:
            if not self.api_key:
                raise LLMError(
                    "LLM_PROVIDER=openai_compatible 必须配置 OPENAI_API_KEY"
                    "（可改为 LLM_PROVIDER=extractive 离线降级运行）"
                )
            try:
                from openai import OpenAI
            except ImportError as exc:  # pragma: no cover - 依赖缺失路径
                raise LLMError("调用远程 LLM 需要安装 openai SDK") from exc
            self._client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.timeout,
                max_retries=0,  # 重试由本类控制，便于测试与日志
            )
        return self._client

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        messages: List[dict] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        last_error: Optional[BaseException] = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self._api.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    timeout=self.timeout,
                )
                content = ""
                if response.choices:
                    content = (response.choices[0].message.content or "").strip()
                if not content:
                    raise LLMError("LLM 返回内容为空")
                return content
            except Exception as exc:  # noqa: BLE001 - 统一转为 LLMError
                last_error = exc
                logger.warning(
                    "LLM 调用失败 attempt=%d/%d error=%s",
                    attempt + 1,
                    self.max_retries + 1,
                    type(exc).__name__,
                )
                if attempt < self.max_retries:
                    self._sleep(min(0.5 * (2**attempt), 2.0))
        raise LLMError(
            "LLM 调用失败，已重试 {retries} 次：{error}".format(
                retries=self.max_retries, error=type(last_error).__name__
            )
        ) from last_error


class FakeLLM(LLMClient):
    """确定性假模型：不访问网络，用于测试与 CI。"""

    name = "fake"

    def __init__(self, response: str = "根据文档内容，这是测试环境生成的回答。[1]") -> None:
        self.response = response

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        return self.response


class FailingLLM(LLMClient):
    """总是失败的 LLM，用于验证降级与 502 行为。"""

    name = "failing"

    def __init__(self, message: str = "mock failure") -> None:
        self.message = message

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        raise LLMError(self.message)


def create_llm_client(settings: Settings) -> Optional[LLMClient]:
    """按 LLM_PROVIDER 构造 LLM 客户端；extractive 模式不需要 LLM。"""
    provider = (settings.llm_provider or "").strip().lower()
    if provider == "extractive":
        return None
    if provider == "fake":
        return FakeLLM()
    if provider in {"openai_compatible", "openai", "openai-compatible"}:
        return OpenAICompatibleLLM(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            model=settings.openai_model,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )
    raise LLMError(
        "未知 LLM_PROVIDER={0}，可选 openai_compatible|extractive|fake".format(
            settings.llm_provider
        )
    )
