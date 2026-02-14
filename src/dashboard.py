"""Dashboard data loader. The FastAPI app in src/api/main.py renders these."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from src.io_utils import read_json


def list_runs(results_dir: str | Path = "results") -> list[dict[str, Any]]:
    p = Path(results_dir)
    if not p.exists():
        return []
    runs = []
    for f in sorted(p.rglob("run-*.json")):
        try:
            data = read_json(f)
            runs.append(
                {
                    "path": str(f),
                    "name": data.get("name"),
                    "target_tokens": data.get("target_tokens"),
                    "started": data.get("started"),
                    "n_records": data.get("n_records"),
                }
            )
        except Exception:
            continue
    return runs


def load_run(path: str | Path) -> dict[str, Any]:
    return read_json(path)


def aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Roll up: per (model, task) average of each score key."""
    by: dict[tuple[str, str], dict[str, list[float]]] = {}
    for r in records:
        key = (r["model"], r["task"])
        for sk, sv in (r.get("scores") or {}).items():
            if isinstance(sv, (int, float)):
                by.setdefault(key, {}).setdefault(sk, []).append(float(sv))

    out = []
    for (model, task), scores in by.items():
        row = {"model": model, "task": task}
        for sk, vals in scores.items():
            row[f"{sk}_mean"] = sum(vals) / len(vals) if vals else 0.0
            row[f"{sk}_n"] = len(vals)
        out.append(row)
    return {"rows": out}
