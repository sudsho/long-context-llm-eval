"""Deterministic mock runner for offline evaluation.

This runner needs no API keys, no network, and no model download. It is a
deterministic extractive reader: it parses the passage embedded in the prompt,
locates the sentence that best matches the question, and returns the planted
value. That makes needle-in-a-haystack, position-bias, and planted-key
retrieval scorable end to end without a real model.

Two attention modes let the same harness produce a meaningful
accuracy-vs-depth/length curve:

- "full": the reader sees the whole passage. Retrieval is exact, so every
  probe scores 1.0. This proves the scoring path is wired correctly.
- "limited": the reader only attends to a fixed character budget taken from
  the head and the tail of the passage (a crude but honest model of a reader
  with a bounded effective context window). Needles that fall in the
  unattended middle are missed, so accuracy drops in the middle depths and
  degrades further as the passage grows. This reproduces the classic
  "lost in the middle" shape purely from a documented mechanism, not a random
  fudge factor.

Nothing here estimates a real frontier model. It exercises the pipeline.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

from src.runners.base import GenResult

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "what", "which", "who",
    "of", "in", "on", "for", "to", "and", "or", "value", "values", "just",
    "answer", "with", "no", "extra", "text", "passage", "question", "recall",
    "following", "keys", "key", "return", "json", "object", "mapping",
}

_MISS = "I could not find that in the passage."


def _content_words(text: str) -> set[str]:
    toks = re.findall(r"[A-Za-z0-9][A-Za-z0-9_-]*", text.lower())
    return {t for t in toks if t not in _STOPWORDS and len(t) > 1}


def _passage(prompt: str) -> str:
    m = re.search(r"<passage>\s*(.*?)\s*</passage>", prompt, re.DOTALL)
    if m:
        return m.group(1)
    # multidoc / summary style prompts have no <passage> block
    return prompt


def _question(prompt: str) -> str:
    m = re.search(r"Question:\s*(.+)", prompt)
    return m.group(1).strip() if m else ""


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def _extract_value(sentence: str) -> str:
    """Pull the answer span out of a planted fact sentence.

    Handles the two planted forms used by the tasks:
        "The secret access code is BLUEFIN-42."
        "The capital of Zandar is Mirelle."
    Returns the text after the last " is ", stripped of trailing punctuation.
    """
    m = re.search(r"\bis\b\s+(.+)", sentence)
    if not m:
        return sentence.strip().rstrip(".")
    tail = m.group(1).strip()
    tail = re.split(r"[.!?]", tail)[0]
    return tail.strip().rstrip(".")


@dataclass
class MockLLMRunner:
    """A keyless, deterministic extractive reader over the prompt's passage.

    Args:
        name: label used in results.
        max_context: advertised context window (not enforced).
        attention: "full" or "limited".
        visible_chars: in "limited" mode, total characters the reader attends
            to, split evenly between the head and the tail of the passage.
    """

    name: str = "mock-reader"
    max_context: int = 1_000_000
    attention: str = "full"
    visible_chars: int = 8000
    meta: dict = field(default_factory=dict)

    def _visible(self, passage: str) -> str:
        if self.attention == "full" or len(passage) <= self.visible_chars:
            return passage
        half = max(1, self.visible_chars // 2)
        return passage[:half] + " " + passage[-half:]

    def _answer_retrieval(self, prompt: str, visible: str) -> str:
        keys_m = re.search(r"Keys:\s*(.+)", prompt)
        wanted = [k.strip() for k in keys_m.group(1).split(",")] if keys_m else []
        found: dict[str, str] = {}
        for k in wanted:
            m = re.search(rf"value for {re.escape(k)} is ([A-Za-z0-9]+)", visible)
            if m:
                found[k] = m.group(1)
        return json.dumps(found)

    def _answer_single(self, question: str, visible: str) -> str:
        qwords = _content_words(question)
        best, best_overlap = "", 0
        for sent in _split_sentences(visible):
            overlap = len(qwords & _content_words(sent))
            if overlap > best_overlap:
                best, best_overlap = sent, overlap
        if best_overlap == 0:
            return _MISS
        return _extract_value(best)

    def generate(self, prompt: str, max_tokens: int = 512, temperature: float = 0.0) -> GenResult:
        t0 = time.time()
        passage = _passage(prompt)
        visible = self._visible(passage)

        if "JSON object mapping key" in prompt or re.search(r"\bKeys:\s", prompt):
            text = self._answer_retrieval(prompt, visible)
        else:
            text = self._answer_single(_question(prompt), visible)

        return GenResult(
            text=text,
            prompt_tokens=len(prompt) // 4,
            completion_tokens=max(1, len(text) // 4),
            latency_s=time.time() - t0,
            model=self.name,
        )
