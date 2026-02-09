"""Google runner. Targets Gemini 2.5 via google-genai."""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

from src.runners.base import GenResult


@dataclass
class GoogleRunner:
    name: str
    max_context: int

    def __post_init__(self) -> None:
        from google import genai

        self.client = genai.Client(api_key=os.environ.get("GOOGLE_API_KEY"))

    def generate(self, prompt: str, max_tokens: int = 512, temperature: float = 0.0) -> GenResult:
        from google.genai import types

        t0 = time.time()
        resp = self.client.models.generate_content(
            model=self.name,
            contents=prompt,
            config=types.GenerateContentConfig(
                max_output_tokens=max_tokens,
                temperature=temperature,
            ),
        )
        dt = time.time() - t0
        text = resp.text or ""
        usage = getattr(resp, "usage_metadata", None)
        in_t = getattr(usage, "prompt_token_count", 0) if usage else 0
        out_t = getattr(usage, "candidates_token_count", 0) if usage else 0
        return GenResult(
            text=text,
            prompt_tokens=int(in_t or 0),
            completion_tokens=int(out_t or 0),
            latency_s=dt,
            model=self.name,
        )
