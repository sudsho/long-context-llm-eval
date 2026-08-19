"""Top-level config types for suites and runs."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


Provider = Literal["openai", "anthropic", "google", "hf_local", "mock"]


class ModelSpec(BaseModel):
    provider: Provider
    name: str
    max_context: int
    temperature: float = 0.0
    # extra runner options (used by the offline mock runner: attention, visible_chars)
    options: dict[str, Any] = Field(default_factory=dict)


class TaskSpec(BaseModel):
    kind: Literal["needle", "multidoc_qa", "long_summary", "position_bias", "retrieval"]
    name: str
    params: dict[str, Any] = Field(default_factory=dict)


class SuiteConfig(BaseModel):
    name: str
    target_tokens: int
    models: list[ModelSpec]
    tasks: list[TaskSpec]
    out_dir: Path = Path("results")
    seed: int = 1729
