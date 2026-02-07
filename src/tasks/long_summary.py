"""Long summarization task. Reference is graded with ROUGE + BERTScore."""
from __future__ import annotations

from dataclasses import dataclass

from src.tasks.base import Task, TaskInstance
from src.tokens import count_tokens, truncate_to_tokens


@dataclass
class LongSummaryTask(Task):
    name: str = "long_summary"
    document: str = ""
    reference: str = ""
    target_summary_tokens: int = 300

    def build(self, target_tokens: int, seed: int = 0) -> list[TaskInstance]:
        if not self.document:
            raise ValueError("document required")
        doc = self.document
        # only truncate if doc is bigger than target
        if count_tokens(doc) > target_tokens:
            doc = truncate_to_tokens(doc, target_tokens)
        prompt = (
            "Summarize the following document. Aim for roughly "
            f"{self.target_summary_tokens} tokens. Do not invent facts.\n\n"
            f"<document>\n{doc}\n</document>\n\nSummary:"
        )
        return [TaskInstance(prompt=prompt, expected=self.reference, meta={"target_tokens": target_tokens})]

    def score(self, instance: TaskInstance, output: str) -> dict[str, float]:
        # rouge import is heavy, scope locally
        from src.metrics.rouge import rouge_scores

        ref = str(instance.expected)
        rs = rouge_scores(ref, output)
        # bertscore is optional and slow; opt-in via metrics module if installed
        try:
            from src.metrics.bertscore import bertscore_f1

            bs = bertscore_f1(ref, output)
            rs["bertscore_f1"] = bs
        except Exception:
            pass
        return rs
