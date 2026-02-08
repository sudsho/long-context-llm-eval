"""Position bias probe. Same fact placed at N evenly spaced depths.

Useful for charting the classic "lost in the middle" curve at long contexts.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass

from src.tasks.base import Task, TaskInstance
from src.tasks.needle import _make_filler, _inject


@dataclass
class PositionBiasTask(Task):
    name: str = "position_bias"
    fact: str = "The capital of Zandar is Mirelle."
    question: str = "What is the capital of Zandar?"
    expected: str = "Mirelle"
    n_positions: int = 10

    def build(self, target_tokens: int, seed: int = 0) -> list[TaskInstance]:
        rng = random.Random(seed)
        filler = _make_filler(target_tokens, rng)
        out: list[TaskInstance] = []
        depths = [i / (self.n_positions - 1) for i in range(self.n_positions)] if self.n_positions > 1 else [0.5]
        for d in depths:
            ctx = _inject(filler, self.fact, d)
            prompt = (
                f"Read the passage and answer.\n\n<passage>\n{ctx}\n</passage>\n\n"
                f"Question: {self.question}\nAnswer with just the value."
            )
            out.append(TaskInstance(prompt=prompt, expected=self.expected, meta={"depth": d}))
        return out

    def score(self, instance: TaskInstance, output: str) -> dict[str, float]:
        match = re.search(re.escape(str(instance.expected)), output, re.IGNORECASE)
        return {"exact_match": 1.0 if match else 0.0, "depth": float(instance.meta.get("depth", 0.0))}
