"""Retrieval-quality task. Plant K random key-value pairs in the haystack
and ask the model to recall N of them. Score is per-key recall and an
all-or-nothing exact-match rate over the queried keys.
"""
from __future__ import annotations

import json
import random
import re
import string
from dataclasses import dataclass, field

from src.tasks.base import Task, TaskInstance
from src.tokens import count_tokens, truncate_to_tokens


def _rand_key(rng: random.Random, n: int = 8) -> str:
    return "".join(rng.choice(string.ascii_uppercase + string.digits) for _ in range(n))


@dataclass
class RetrievalTask(Task):
    name: str = "retrieval"
    n_keys: int = 50
    n_query: int = 5
    filler_chunk: str = " Sometimes the wind picked up and carried things away. "

    def _haystack(self, target_tokens: int, rng: random.Random) -> tuple[str, dict[str, str]]:
        kv: dict[str, str] = {f"K{i:03d}": _rand_key(rng, 6) for i in range(self.n_keys)}
        items = list(kv.items())
        rng.shuffle(items)

        planted: dict[str, str] = {}
        chunks: list[str] = []
        i = 0
        while count_tokens("".join(chunks)) < target_tokens and i < len(items):
            k, v = items[i]
            chunks.append(self.filler_chunk)
            chunks.append(f" The value for {k} is {v}. ")
            planted[k] = v
            i += 1
        # pad with filler
        while count_tokens("".join(chunks)) < target_tokens:
            chunks.append(self.filler_chunk)
        text = truncate_to_tokens("".join(chunks), target_tokens)
        return text, planted

    def build(self, target_tokens: int, seed: int = 0) -> list[TaskInstance]:
        rng = random.Random(seed)
        haystack, kv = self._haystack(target_tokens, rng)
        query_keys = rng.sample(list(kv.keys()), k=min(self.n_query, len(kv)))
        prompt = (
            f"<passage>\n{haystack}\n</passage>\n\n"
            "From the passage above, recall the values for the following keys. "
            "Return a JSON object mapping key -> value with no extra commentary.\n"
            f"Keys: {', '.join(query_keys)}"
        )
        expected = {k: kv[k] for k in query_keys}
        return [TaskInstance(prompt=prompt, expected=expected, meta={"target_tokens": target_tokens})]

    def score(self, instance: TaskInstance, output: str) -> dict[str, float]:
        gold: dict[str, str] = instance.expected  # type: ignore[assignment]
        try:
            # be lenient about wrapping text
            m = re.search(r"\{.*\}", output, re.DOTALL)
            parsed = json.loads(m.group(0)) if m else {}
        except Exception:
            parsed = {}

        if not gold:
            return {"recall": 0.0, "exact_match_rate": 0.0}

        hits = sum(1 for k, v in gold.items() if str(parsed.get(k, "")).strip() == v)
        return {
            "recall": hits / len(gold),
            "exact_match_rate": 1.0 if hits == len(gold) else 0.0,
        }
