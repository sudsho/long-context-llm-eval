"""BERTScore F1 wrapper. Lazy import keeps torch off the critical path."""
from __future__ import annotations


def bertscore_f1(reference: str, hypothesis: str, lang: str = "en") -> float:
    from bert_score import score

    P, R, F = score([hypothesis], [reference], lang=lang, verbose=False)
    return float(F[0].item())
