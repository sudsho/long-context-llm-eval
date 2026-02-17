"""Load real long-context data for multi-doc QA and summarization.

Uses HF datasets for govreport, narrativeqa, scrolls.
"""
from __future__ import annotations

from typing import Any


def load_govreport_sample(n: int = 4) -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset("ccdv/govreport-summarization", split="validation")
    out = []
    for i, row in enumerate(ds):
        if i >= n:
            break
        out.append({"document": row["report"], "summary": row["summary"]})
    return out


def load_narrativeqa_sample(n: int = 4) -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset("narrativeqa", split="validation")
    out = []
    for i, row in enumerate(ds):
        if i >= n:
            break
        out.append(
            {
                "document": row["document"]["text"],
                "question": row["question"]["text"],
                "answers": [a["text"] for a in row["answers"]],
            }
        )
    return out
