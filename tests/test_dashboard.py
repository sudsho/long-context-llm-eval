"""Tests for dashboard rollups."""
from __future__ import annotations

from src.dashboard import aggregate, position_curve


def test_aggregate_groups_by_model_task():
    recs = [
        {"model": "m1", "task": "t1", "scores": {"exact_match": 1.0}},
        {"model": "m1", "task": "t1", "scores": {"exact_match": 0.0}},
        {"model": "m2", "task": "t1", "scores": {"exact_match": 1.0}},
    ]
    out = aggregate(recs)
    assert len(out["rows"]) == 2
    rowmap = {(r["model"], r["task"]): r for r in out["rows"]}
    assert rowmap[("m1", "t1")]["exact_match_mean"] == 0.5
    assert rowmap[("m2", "t1")]["exact_match_mean"] == 1.0


def test_position_curve_sorted():
    recs = [
        {"model": "m1", "task": "t", "meta": {"depth": 0.9}, "scores": {"exact_match": 1.0}},
        {"model": "m1", "task": "t", "meta": {"depth": 0.1}, "scores": {"exact_match": 0.0}},
        {"model": "m2", "task": "t", "meta": {"depth": 0.5}, "scores": {"exact_match": 1.0}},
    ]
    pc = position_curve(recs)
    assert [pt["depth"] for pt in pc["m1"]] == [0.1, 0.9]
    assert pc["m2"][0]["hit"] == 1.0
