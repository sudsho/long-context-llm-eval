"""Bin-by-depth recall summarization for position bias / needle runs."""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable


def recall_by_depth(records: Iterable[dict], n_bins: int = 10) -> dict[str, float]:
    """records: iterable of {depth: float in [0,1], hit: 0/1}."""
    bins: dict[int, list[int]] = defaultdict(list)
    for r in records:
        d = float(r.get("depth", 0.0))
        b = min(n_bins - 1, int(d * n_bins))
        bins[b].append(int(r.get("hit", 0)))
    out: dict[str, float] = {}
    for b in range(n_bins):
        hits = bins.get(b, [])
        out[f"bin_{b}"] = sum(hits) / len(hits) if hits else float("nan")
    return out
