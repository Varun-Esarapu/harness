from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

import httpx

from .config import get_pricing

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"

BASH_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": (
            "Execute a shell command in the task working directory. "
            "Returns combined stdout/stderr and exit code."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The shell command to run.",
                },
                "timeout_s": {
                    "type": "integer",
                    "description": "Optional timeout in seconds (1 to 86400). Default is 120.",
                    "minimum": 1,
                    "maximum": 86400,
                },
            },
            "required": ["command"],
        },
    },
}


@dataclass
class LLMUsage:
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0

    @property
    def cache_hit_ratio(self) -> float:
        if self.input_tokens <= 0:
            return 0.0
        return self.cached_tokens / self.input_tokens


@dataclass
class LLMResponse:
    message: dict[str, Any]
    usage: LLMUsage
    raw: dict[str, Any]


class GroqClient:
    """Minimal Groq OpenAI-compatible Chat Completions client."""

    def __init__(self, api_key: str | None = None, base_url: str = GROQ_API_URL) -> None:
        self.api_key = api_key or os.environ.get("GROQ_API_KEY", "")
        if not self.api_key:
            raise ValueError("GROQ_API_KEY is not set. Add it to .env or your environment.")
        self.base_url = base_url

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        timeout_s: float = 120.0,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        with httpx.Client(timeout=timeout_s) as client:
            for attempt in range(4):
                resp = client.post(self.base_url, headers=headers, json=payload)
                if resp.status_code == 429 and attempt < 3:
                    retry_after = resp.headers.get("retry-after")
                    wait_s = float(retry_after) if retry_after else 5.0 * (attempt + 1)
                    time.sleep(min(wait_s, 30.0))
                    continue
                if resp.is_error:
                    raise RuntimeError(f"Groq API error {resp.status_code}: {resp.text}")
                data = resp.json()
                break

        choice = data["choices"][0]
        message = choice["message"]

        usage_raw = data.get("usage", {})
        prompt_tokens = int(usage_raw.get("prompt_tokens", 0))
        completion_tokens = int(usage_raw.get("completion_tokens", 0))
        details = usage_raw.get("prompt_tokens_details") or {}
        cached_tokens = int(details.get("cached_tokens", 0))

        uncached = max(0, prompt_tokens - cached_tokens)
        pricing = get_pricing(model)
        cost = (
            uncached * pricing.input_per_m
            + cached_tokens * pricing.cached_input_per_m
            + completion_tokens * pricing.output_per_m
        ) / 1_000_000.0

        return LLMResponse(
            message=message,
            usage=LLMUsage(
                input_tokens=prompt_tokens,
                cached_tokens=cached_tokens,
                output_tokens=completion_tokens,
                cost_usd=cost,
            ),
            raw=data,
        )
