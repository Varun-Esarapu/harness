from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ModelTier = Literal["frontier", "mid", "fast"]


@dataclass(frozen=True)
class ModelPricing:
    """USD per 1M tokens."""
    input_per_m: float
    cached_input_per_m: float
    output_per_m: float


# Approximate list prices for Groq-hosted models (USD / 1M tokens).
GROQ_PRICING: dict[str, ModelPricing] = {
    "llama-3.3-70b-versatile": ModelPricing(0.59, 0.295, 0.79),
    "llama-3.1-8b-instant": ModelPricing(0.05, 0.025, 0.08),
    "openai/gpt-oss-120b": ModelPricing(0.15, 0.075, 0.60),
    "openai/gpt-oss-20b": ModelPricing(0.075, 0.0375, 0.30),
    "qwen/qwen3.8-27b": ModelPricing(0.29, 0.145, 0.59),
    "qwen/qwen3-32b": ModelPricing(0.29, 0.145, 0.59),
}

DEFAULT_PRICING = ModelPricing(0.50, 0.25, 0.75)

# Approximate context windows in tokens.
CONTEXT_WINDOWS: dict[str, int] = {
    "llama-3.3-70b-versatile": 131_072,
    "llama-3.1-8b-instant": 131_072,
    "openai/gpt-oss-120b": 131_072,
    "openai/gpt-oss-20b": 131_072,
    "qwen/qwen3-32b": 131_072,
}


def get_pricing(model: str) -> ModelPricing:
    return GROQ_PRICING.get(model, DEFAULT_PRICING)


def get_context_window(model: str) -> int:
    return CONTEXT_WINDOWS.get(model, 131_072)


def infer_tier(model: str) -> ModelTier:
    m = model.lower()
    if any(tag in m for tag in ("120b", "70b", "astra", "opus", "carbon")):
        return "frontier"
    if any(tag in m for tag in ("32b", "20b", "sonnet")):
        return "mid"
    return "fast"
