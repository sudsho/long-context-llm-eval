"""Base runner protocol all providers implement."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass
class GenResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    model: str
    raw: dict | None = None


class Runner(Protocol):
    name: str
    max_context: int

    def generate(self, prompt: str, max_tokens: int = 512, temperature: float = 0.0) -> GenResult:
        ...
