"""LLM backend abstraction for SMAT.

A minimal async interface over multiple providers. Extend by subclassing
``LLMBackend`` and registering with ``create_backend``.

Built-in backends:
  - VLLMBackend      — vLLM-served local model (OpenAI-compatible HTTP API)
  - OpenAIBackend    — OpenAI API (GPT-4/4o, etc.)
  - AnthropicBackend — Anthropic API (Claude)
"""

import os
import time
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class Message:
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass
class LLMResponse:
    content: str
    tokens_used: int
    model: str
    latency_ms: float = 0.0


class LLMBackend(ABC):
    """Abstract async LLM backend."""

    @abstractmethod
    async def chat(self, messages: list[Message], **kwargs) -> LLMResponse:
        ...

    @property
    @abstractmethod
    def model_name(self) -> str:
        ...


class VLLMBackend(LLMBackend):
    """vLLM-served local model (OpenAI-compatible API).

    The paper's experiments all run through this backend.
    Start the server with scripts/launch_vllm.sh, then point ``base_url``
    at it (default ``http://localhost:8000``).
    """

    def __init__(
        self,
        model: str = "meta-llama/Llama-3.3-70B-Instruct",
        base_url: str = "http://localhost:8000",
        temperature: float = 0.7,
        top_p: float = 0.95,
        max_tokens: int = 2048,
        seed: int | None = None,
    ):
        from openai import AsyncOpenAI
        self._model = model
        self._temperature = temperature
        self._top_p = top_p
        self._max_tokens = max_tokens
        self._seed = seed
        self.client = AsyncOpenAI(base_url=f"{base_url}/v1", api_key="dummy")

    async def chat(self, messages: list[Message], **kwargs) -> LLMResponse:
        start = time.time()
        if self._seed is not None:
            kwargs.setdefault("seed", self._seed)
        response = await self.client.chat.completions.create(
            model=self._model,
            messages=[{"role": m.role, "content": m.content} for m in messages],
            temperature=kwargs.pop("temperature", self._temperature),
            top_p=kwargs.pop("top_p", self._top_p),
            max_tokens=kwargs.pop("max_tokens", self._max_tokens),
            **kwargs,
        )
        latency = (time.time() - start) * 1000
        content = response.choices[0].message.content or ""
        tokens = response.usage.total_tokens if response.usage else 0
        return LLMResponse(content=content, tokens_used=tokens,
                           model=self._model, latency_ms=latency)

    @property
    def model_name(self) -> str:
        return self._model


class OpenAIBackend(LLMBackend):
    """OpenAI API backend (GPT-4, GPT-4o, etc.)."""

    def __init__(
        self,
        model: str = "gpt-4o",
        api_key: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ):
        from openai import AsyncOpenAI
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self.client = AsyncOpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))

    async def chat(self, messages: list[Message], **kwargs) -> LLMResponse:
        start = time.time()
        response = await self.client.chat.completions.create(
            model=self._model,
            messages=[{"role": m.role, "content": m.content} for m in messages],
            temperature=kwargs.pop("temperature", self._temperature),
            max_tokens=kwargs.pop("max_tokens", self._max_tokens),
            **kwargs,
        )
        latency = (time.time() - start) * 1000
        content = response.choices[0].message.content or ""
        tokens = response.usage.total_tokens if response.usage else 0
        return LLMResponse(content=content, tokens_used=tokens,
                           model=self._model, latency_ms=latency)

    @property
    def model_name(self) -> str:
        return self._model


class AnthropicBackend(LLMBackend):
    """Anthropic Claude API backend."""

    def __init__(
        self,
        model: str = "claude-sonnet-4-6",
        api_key: Optional[str] = None,
        max_tokens: int = 2048,
    ):
        import anthropic
        self._model = model
        self._max_tokens = max_tokens
        self.client = anthropic.AsyncAnthropic(
            api_key=api_key or os.environ.get("ANTHROPIC_API_KEY")
        )

    async def chat(self, messages: list[Message], **kwargs) -> LLMResponse:
        start = time.time()
        system = ""
        conv = []
        for m in messages:
            if m.role == "system":
                system += m.content + "\n"
            else:
                conv.append({"role": m.role, "content": m.content})

        response = await self.client.messages.create(
            model=self._model,
            max_tokens=kwargs.pop("max_tokens", self._max_tokens),
            system=system.strip() if system else None,
            messages=conv,
            **kwargs,
        )
        latency = (time.time() - start) * 1000
        content = response.content[0].text if response.content else ""
        tokens = response.usage.input_tokens + response.usage.output_tokens
        return LLMResponse(content=content, tokens_used=tokens,
                           model=self._model, latency_ms=latency)

    @property
    def model_name(self) -> str:
        return self._model


_BACKEND_REGISTRY = {
    "vllm": VLLMBackend,
    "openai": OpenAIBackend,
    "anthropic": AnthropicBackend,
}


def create_backend(provider: str, model: str, **kwargs) -> LLMBackend:
    """Factory for creating an LLM backend by provider name."""
    if provider not in _BACKEND_REGISTRY:
        raise ValueError(
            f"Unknown provider: {provider}. "
            f"Choose from {list(_BACKEND_REGISTRY.keys())}."
        )
    return _BACKEND_REGISTRY[provider](model=model, **kwargs)
