"""Exact match metric, with normalization compatible with SQuAD-style eval."""
from __future__ import annotations

import re
import string


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def exact_match(reference: str, prediction: str) -> float:
    return 1.0 if normalize_answer(reference) == normalize_answer(prediction) else 0.0


def contains_match(reference: str, prediction: str) -> float:
    r = normalize_answer(reference)
    p = normalize_answer(prediction)
    return 1.0 if r and r in p else 0.0
