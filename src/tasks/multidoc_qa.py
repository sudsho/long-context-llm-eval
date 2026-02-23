"""Multi-document QA task.

A list of distractor documents is shuffled together with one document containing
the answer. The model is asked the question and expected to return the gold span.
Scoring uses exact match and token-level F1.
"""
from __future__ import annotations

import random
import re
import string
from collections import Counter
from dataclasses import dataclass, field

from src.tasks.base import Task, TaskInstance
from src.tokens import count_tokens, truncate_to_tokens


@dataclass
class Doc:
    title: str
    body: str


@dataclass
class MultiDocQATask(Task):
    name: str = "multidoc_qa"
    question: str = ""
    answer: str = ""
    gold_doc: Doc | None = None
    distractors: list[Doc] = field(default_factory=list)

    def build(self, target_tokens: int, seed: int = 0) -> list[TaskInstance]:
        rng = random.Random(seed)
        if self.gold_doc is None:
            raise ValueError("gold_doc required")
        if not self.question:
            raise ValueError("question required")

        docs = [self.gold_doc] + list(self.distractors)
        rng.shuffle(docs)

        joined = _format_docs(docs)
        # pad with extra distractors only when we have any
        if self.distractors:
            while count_tokens(joined) < target_tokens:
                extra = rng.choice(self.distractors)
                docs.append(Doc(title=extra.title + " (continued)", body=extra.body))
                joined = _format_docs(docs)

        joined = truncate_to_tokens(joined, target_tokens)
        prompt = (
            "You will be given a set of documents. Use them to answer the question.\n\n"
            f"{joined}\n\n"
            f"Question: {self.question}\n"
            "Answer concisely. Cite the source title in brackets."
        )
        return [TaskInstance(prompt=prompt, expected=self.answer, meta={"target_tokens": target_tokens})]

    def score(self, instance: TaskInstance, output: str) -> dict[str, float]:
        gold = _normalize(str(instance.expected))
        pred = _normalize(output)
        em = 1.0 if gold and gold in pred else 0.0
        f1 = _token_f1(gold, pred)
        return {"exact_match": em, "f1": f1}


def _format_docs(docs: list[Doc]) -> str:
    parts: list[str] = []
    for i, d in enumerate(docs):
        parts.append(f"<doc id={i} title={d.title!r}>\n{d.body}\n</doc>")
    return "\n\n".join(parts)


def _normalize(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _token_f1(gold: str, pred: str) -> float:
    gt = gold.split()
    pt = pred.split()
    if not gt or not pt:
        return 0.0
    common = Counter(gt) & Counter(pt)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    p = num_same / len(pt)
    r = num_same / len(gt)
    return 2 * p * r / (p + r)
