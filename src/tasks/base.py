"""Base Task interface. A task builds prompts and scores outputs."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TaskInstance:
    prompt: str
    expected: Any
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskResult:
    instance_id: str
    model: str
    output: str
    score: dict[str, float]
    meta: dict[str, Any] = field(default_factory=dict)


class Task:
    name: str = "base"

    def build(self, target_tokens: int, seed: int = 0) -> list[TaskInstance]:
        raise NotImplementedError

    def score(self, instance: TaskInstance, output: str) -> dict[str, float]:
        raise NotImplementedError
