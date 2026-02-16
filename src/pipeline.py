"""End-to-end pipeline: load suite, run, aggregate, dump.

Lets the dashboard and CLI share the same code path.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from src.config import SuiteConfig
from src.dashboard import aggregate
from src.io_utils import load_yaml, write_json
from src.suite import run_suite


def run_from_yaml(path: str | Path) -> dict[str, Any]:
    raw = load_yaml(path)
    cfg = SuiteConfig.model_validate(raw)
    res = run_suite(cfg)
    return res


def aggregate_run_file(path: str | Path) -> dict[str, Any]:
    from src.io_utils import read_json

    data = read_json(path)
    rolled = aggregate(data.get("records", []))
    out_path = Path(path).with_suffix(".agg.json")
    write_json(out_path, rolled)
    return {"out": str(out_path), **rolled}
