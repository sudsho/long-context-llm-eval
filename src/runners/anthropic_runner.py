"""Anthropic runner. Targets Claude 3.7 Sonnet via the messages API."""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

from src.runners.base import GenResult


@dataclass
class AnthropicRunner:
    name: str
    max_context: int

    def __post_init__(self) -> None:
        import anthropic

        self.client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    def generate(self, prompt: str, max_tokens: int = 512, temperature: float = 0.0) -> GenResult:
        t0 = time.time()
        msg = self.client.messages.create(
            model=self.name,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        dt = time.time() - t0
        text = "".join(block.text for block in msg.content if hasattr(block, "text"))
        usage = msg.usage
        return GenResult(
            text=text,
            prompt_tokens=int(getattr(usage, "input_tokens", 0)),
            completion_tokens=int(getattr(usage, "output_tokens", 0)),
            latency_s=dt,
            model=self.name,
        )
