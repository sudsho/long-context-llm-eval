"""Glue between this suite and lm-evaluation-harness 0.4.5+ for shared task names.

Lets a power user point at this repo's needle / multidoc tasks from inside the
broader lm-eval ecosystem.
"""
from __future__ import annotations

from typing import Any

from src.config import ModelSpec
from src.runners.factory import make_runner


class LMEvalAdapter:
    """Thin shim that exposes generate_until-style interface."""

    def __init__(self, model_spec: ModelSpec) -> None:
        self.runner = make_runner(model_spec)

    def generate_until(self, requests: list[dict[str, Any]]) -> list[str]:
        out: list[str] = []
        for req in requests:
            r = self.runner.generate(
                req["prompt"],
                max_tokens=req.get("max_tokens", 512),
                temperature=req.get("temperature", 0.0),
            )
            out.append(r.text)
        return out

    def loglikelihood(self, requests: list[dict[str, Any]]) -> list[tuple[float, bool]]:
        # API providers don't expose log-likelihoods, so skip cleanly.
        return [(0.0, False) for _ in requests]
