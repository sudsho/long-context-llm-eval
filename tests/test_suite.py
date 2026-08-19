"""End-to-end suite test using a fake runner. No network."""
from __future__ import annotations

import json
import os
from pathlib import Path

from src.config import ModelSpec, SuiteConfig, TaskSpec
from src.runners.base import GenResult


class _Fake:
    def __init__(self, name="fake-1m", max_context=1_000_000):
        self.name = name
        self.max_context = max_context

    def generate(self, prompt: str, max_tokens: int = 512, temperature: float = 0.0) -> GenResult:
        # always answer with the planted needle
        return GenResult(
            text="BLUEFIN-42",
            prompt_tokens=len(prompt) // 4,
            completion_tokens=4,
            latency_s=0.001,
            model=self.name,
        )


def test_run_suite_smoke(tmp_path, monkeypatch):
    # patch make_runner where suite.py looks it up, not where it is defined,
    # so the patch holds regardless of module import order
    import src.suite as suite

    monkeypatch.setattr(
        suite, "make_runner", lambda spec: _Fake(name=spec.name, max_context=spec.max_context)
    )

    cfg = SuiteConfig(
        name="t",
        target_tokens=1500,
        models=[ModelSpec(provider="openai", name="fake-1m", max_context=1_000_000)],
        tasks=[
            TaskSpec(kind="needle", name="needle_t", params={"depths": [0.5], "n_haystacks": 1}),
        ],
        out_dir=Path(tmp_path),
    )
    from src.suite import run_suite

    out = run_suite(cfg, use_cache=False)
    assert out["n"] == 1
    data = json.loads(Path(out["out"]).read_text())
    assert data["records"][0]["scores"]["exact_match"] == 1.0
