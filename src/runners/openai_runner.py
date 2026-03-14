"""OpenAI runner. Uses the Responses API; requires an `openai` SDK version
that exposes `client.responses`. Swap to `client.chat.completions.create`
if you are on an older SDK.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

from src.runners.base import GenResult


@dataclass
class OpenAIRunner:
    name: str
    max_context: int

    def __post_init__(self) -> None:
        from openai import OpenAI

        self.client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

    def generate(self, prompt: str, max_tokens: int = 512, temperature: float = 0.0) -> GenResult:
        t0 = time.time()
        resp = self.client.responses.create(
            model=self.name,
            input=prompt,
            max_output_tokens=max_tokens,
            temperature=temperature,
        )
        dt = time.time() - t0
        text = resp.output_text or ""
        usage = getattr(resp, "usage", None)
        in_t = getattr(usage, "input_tokens", 0) if usage else 0
        out_t = getattr(usage, "output_tokens", 0) if usage else 0
        return GenResult(
            text=text,
            prompt_tokens=int(in_t or 0),
            completion_tokens=int(out_t or 0),
            latency_s=dt,
            model=self.name,
        )
