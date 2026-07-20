"""HTTP client for sparkinfer-server OpenAI API."""

from __future__ import annotations

import json
from typing import Any, AsyncIterator

import httpx

from spark_agent.config import Settings


class SparkInferBackend:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.base = settings.backend_url.rstrip("/")
        headers = {"Content-Type": "application/json"}
        if settings.backend_api_key:
            headers["Authorization"] = f"Bearer {settings.backend_api_key}"
        self._headers = headers

    async def health(self) -> bool:
        root = self.base.removesuffix("/v1")
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                res = await client.get(f"{root}/health", headers=self._headers)
                return res.status_code == 200
        except httpx.HTTPError:
            return False

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int | None = None,
        enable_thinking: bool | None = None,
        stream: bool = False,
    ) -> dict[str, Any]:
        body = self._request_body(messages, max_tokens, enable_thinking, stream)
        async with httpx.AsyncClient(timeout=None) as client:
            res = await client.post(
                f"{self.base}/chat/completions",
                headers=self._headers,
                json=body,
            )
            res.raise_for_status()
            return res.json()

    async def stream(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int | None = None,
        enable_thinking: bool | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        body = self._request_body(messages, max_tokens, enable_thinking, stream=True)
        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream(
                "POST",
                f"{self.base}/chat/completions",
                headers=self._headers,
                json=body,
            ) as res:
                res.raise_for_status()
                async for line in res.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    yield json.loads(data)

    def _request_body(
        self,
        messages: list[dict[str, str]],
        max_tokens: int | None,
        enable_thinking: bool | None,
        stream: bool,
    ) -> dict[str, Any]:
        thinking = self.settings.enable_thinking if enable_thinking is None else enable_thinking
        body: dict[str, Any] = {
            "model": self.settings.backend_model,
            "messages": messages,
            "max_tokens": max_tokens or self.settings.default_max_tokens,
            "stream": stream,
            "enable_thinking": thinking,
        }
        if thinking:
            body["thinking_budget_tokens"] = self.settings.thinking_budget_tokens
        return body
