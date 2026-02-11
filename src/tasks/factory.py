"""Task factory."""
from __future__ import annotations

from typing import Any

from src.tasks.base import Task
from src.tasks.needle import NeedleTask
from src.tasks.multidoc_qa import Doc, MultiDocQATask
from src.tasks.long_summary import LongSummaryTask
from src.tasks.position_bias import PositionBiasTask
from src.tasks.retrieval import RetrievalTask


def make_task(kind: str, params: dict[str, Any]) -> Task:
    if kind == "needle":
        return NeedleTask(**params)
    if kind == "multidoc_qa":
        gold = params.get("gold_doc")
        if gold and not isinstance(gold, Doc):
            gold = Doc(**gold)
        distractors = [Doc(**d) if not isinstance(d, Doc) else d for d in params.get("distractors", [])]
        kwargs = {**params, "gold_doc": gold, "distractors": distractors}
        return MultiDocQATask(**kwargs)
    if kind == "long_summary":
        return LongSummaryTask(**params)
    if kind == "position_bias":
        return PositionBiasTask(**params)
    if kind == "retrieval":
        return RetrievalTask(**params)
    raise ValueError(f"unknown task kind: {kind}")
