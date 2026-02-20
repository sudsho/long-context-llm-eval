"""ROUGE-1/2/L wrapper around the rouge-score package."""
from __future__ import annotations


def rouge_scores(reference: str, hypothesis: str) -> dict[str, float]:
    if not reference or not hypothesis:
        return {"rouge1_f": 0.0, "rouge2_f": 0.0, "rougeL_f": 0.0}

    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    s = scorer.score(reference, hypothesis)
    return {
        "rouge1_f": s["rouge1"].fmeasure,
        "rouge2_f": s["rouge2"].fmeasure,
        "rougeL_f": s["rougeL"].fmeasure,
    }
