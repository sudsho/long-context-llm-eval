"""Runner factory. Lazy import keeps optional deps from breaking the import path."""
from __future__ import annotations

from src.config import ModelSpec
from src.runners.base import Runner


def make_runner(spec: ModelSpec) -> Runner:
    p = spec.provider
    if p == "openai":
        from src.runners.openai_runner import OpenAIRunner

        return OpenAIRunner(name=spec.name, max_context=spec.max_context)
    if p == "anthropic":
        from src.runners.anthropic_runner import AnthropicRunner

        return AnthropicRunner(name=spec.name, max_context=spec.max_context)
    if p == "google":
        from src.runners.google_runner import GoogleRunner

        return GoogleRunner(name=spec.name, max_context=spec.max_context)
    if p == "hf_local":
        from src.runners.hf_local import HFLocalRunner

        return HFLocalRunner(name=spec.name, max_context=spec.max_context)
    if p == "mock":
        from src.runners.mock_runner import MockLLMRunner

        opts = dict(spec.options)
        return MockLLMRunner(
            name=spec.name,
            max_context=spec.max_context,
            attention=opts.get("attention", "full"),
            visible_chars=int(opts.get("visible_chars", 8000)),
        )
    raise ValueError(f"unknown provider: {p}")
