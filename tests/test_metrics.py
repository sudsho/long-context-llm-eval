"""Tests for metric functions that don't need network."""
from __future__ import annotations

from src.metrics.exact_match import contains_match, exact_match, normalize_answer
from src.metrics.position_recall import recall_by_depth


def test_normalize_answer_strips_articles_and_punct():
    assert normalize_answer("The Answer.") == "answer"
    assert normalize_answer("a Big   thing!") == "big thing"


def test_exact_match_case_insensitive():
    assert exact_match("BlueFin-42", "bluefin-42") == 1.0
    assert exact_match("nope", "yep") == 0.0


def test_contains_match():
    assert contains_match("Mirelle", "the capital is Mirelle, surely") == 1.0
    assert contains_match("Mirelle", "no idea") == 0.0


def test_recall_by_depth_buckets():
    recs = [
        {"depth": 0.05, "hit": 1},
        {"depth": 0.5, "hit": 0},
        {"depth": 0.95, "hit": 1},
    ]
    out = recall_by_depth(recs, n_bins=10)
    assert out["bin_0"] == 1.0
    assert out["bin_5"] == 0.0
    assert out["bin_9"] == 1.0
