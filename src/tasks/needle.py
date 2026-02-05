"""Needle in a haystack task.

Builds a long filler context, injects a known fact at a configurable depth, and
asks the model to retrieve it. Score is exact match on the expected substring.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Any

from src.tasks.base import Task, TaskInstance
from src.tokens import count_tokens, truncate_to_tokens


_FILLER_SEED = (
    "The mountains were silent that morning. The patrol moved north along the "
    "ridgeline, careful with their footing on the loose shale. The wind carried "
    "a smell of pine and old smoke from camps days behind them. "
)


def _make_filler(target_tokens: int, rng: random.Random) -> str:
    chunks: list[str] = []
    while count_tokens("".join(chunks)) < target_tokens:
        chunks.append(_FILLER_SEED)
        # mild variation so the haystack is not pure repetition
        if rng.random() < 0.3:
            chunks.append(" The river below was barely visible through the fog. ")
    return truncate_to_tokens("".join(chunks), target_tokens)


def _inject(filler: str, needle: str, depth: float) -> str:
    n = max(1, len(filler))
    pos = int(n * depth)
    return filler[:pos] + " " + needle + " " + filler[pos:]


@dataclass
class NeedleTask(Task):
    needle: str = "The secret access code is BLUEFIN-42."
    question: str = "What is the secret access code?"
    expected: str = "BLUEFIN-42"
    depths: tuple[float, ...] = (0.05, 0.25, 0.5, 0.75, 0.95)
    n_haystacks: int = 1
    name: str = "needle"

    def build(self, target_tokens: int, seed: int = 0) -> list[TaskInstance]:
        rng = random.Random(seed)
        out: list[TaskInstance] = []
        for h in range(self.n_haystacks):
            filler = _make_filler(target_tokens, rng)
            for d in self.depths:
                ctx = _inject(filler, self.needle, d)
                prompt = (
                    "You are given a long passage. Read it carefully and answer the question.\n\n"
                    f"<passage>\n{ctx}\n</passage>\n\n"
                    f"Question: {self.question}\nAnswer with just the value, no extra text."
                )
                out.append(
                    TaskInstance(
                        prompt=prompt,
                        expected=self.expected,
                        meta={"depth": d, "haystack": h, "target_tokens": target_tokens},
                    )
                )
        return out

    def score(self, instance: TaskInstance, output: str) -> dict[str, float]:
        # exact match (case-insensitive substring)
        out = output.strip()
        match = re.search(re.escape(str(instance.expected)), out, re.IGNORECASE)
        return {"exact_match": 1.0 if match else 0.0}
