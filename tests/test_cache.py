"""Disk cache tests."""
from __future__ import annotations

from src.cache import DiskCache


def test_put_get_roundtrip(tmp_path):
    c = DiskCache(tmp_path)
    assert c.get("p", "m") is None
    c.put("p", "m", {"text": "hi"})
    got = c.get("p", "m")
    assert got is not None
    assert got["text"] == "hi"


def test_keys_distinct_per_model(tmp_path):
    c = DiskCache(tmp_path)
    c.put("p", "m1", {"text": "a"})
    c.put("p", "m2", {"text": "b"})
    assert c.get("p", "m1")["text"] == "a"
    assert c.get("p", "m2")["text"] == "b"
