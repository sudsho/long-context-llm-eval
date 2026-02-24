"""Tests for token utils. Falls back to char-based when tiktoken unavailable."""
from __future__ import annotations

from src.tokens import count_tokens, truncate_to_tokens


def test_count_tokens_nonzero():
    assert count_tokens("hello world") > 0


def test_truncate_returns_substring_or_decoded_subset():
    big = "hello world. " * 200
    out = truncate_to_tokens(big, 20)
    assert isinstance(out, str)
    assert count_tokens(out) <= 25  # small slack for tokenizer differences


def test_truncate_zero():
    assert truncate_to_tokens("hello", 0) == ""
