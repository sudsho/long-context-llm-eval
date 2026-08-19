"""Tests for the offline mock runner and its wiring into the suite.

No network, no keys, no downloads.
"""
from __future__ import annotations

import json
from pathlib import Path

from src.config import ModelSpec, SuiteConfig, TaskSpec
from src.runners.factory import make_runner
from src.runners.mock_runner import MockLLMRunner
from src.suite import run_suite
from src.tasks.needle import NeedleTask
from src.tasks.retrieval import RetrievalTask


def test_full_reader_recalls_needle_at_every_depth():
    task = NeedleTask(depths=(0.05, 0.5, 0.95), n_haystacks=1)
    runner = MockLLMRunner(name="mock-full", attention="full")
    for inst in task.build(target_tokens=3000, seed=1729):
        out = runner.generate(inst.prompt)
        assert task.score(inst, out.text)["exact_match"] == 1.0


def test_limited_reader_misses_middle_needle():
    task = NeedleTask(depths=(0.5,), n_haystacks=1)
    runner = MockLLMRunner(name="mock-limited", attention="limited", visible_chars=4000)
    inst = task.build(target_tokens=8000, seed=1729)[0]
    out = runner.generate(inst.prompt)
    # a mid-passage needle falls outside the head+tail window
    assert task.score(inst, out.text)["exact_match"] == 0.0


def test_limited_reader_catches_head_and_tail_needle():
    task = NeedleTask(depths=(0.02, 0.98), n_haystacks=1)
    runner = MockLLMRunner(name="mock-limited", attention="limited", visible_chars=4000)
    for inst in task.build(target_tokens=8000, seed=1729):
        out = runner.generate(inst.prompt)
        assert task.score(inst, out.text)["exact_match"] == 1.0


def test_mock_answers_retrieval_json():
    task = RetrievalTask(n_keys=10, n_query=3)
    inst = task.build(2000, seed=1)[0]
    runner = MockLLMRunner(name="mock-full", attention="full")
    out = runner.generate(inst.prompt)
    parsed = json.loads(out.text)
    assert parsed == inst.expected
    assert task.score(inst, out.text)["recall"] == 1.0


def test_factory_builds_mock_from_spec():
    spec = ModelSpec(
        provider="mock",
        name="m",
        max_context=1000,
        options={"attention": "limited", "visible_chars": 1234},
    )
    runner = make_runner(spec)
    assert isinstance(runner, MockLLMRunner)
    assert runner.attention == "limited"
    assert runner.visible_chars == 1234


def test_run_suite_end_to_end_with_mock(tmp_path):
    cfg = SuiteConfig(
        name="offline",
        target_tokens=3000,
        models=[ModelSpec(provider="mock", name="mock-full", max_context=1_000_000)],
        tasks=[TaskSpec(kind="needle", name="needle_t", params={"depths": [0.1, 0.9]})],
        out_dir=Path(tmp_path),
    )
    out = run_suite(cfg, use_cache=False)
    data = json.loads(Path(out["out"]).read_text(encoding="utf-8"))
    assert out["n"] == 2
    assert all(r["scores"]["exact_match"] == 1.0 for r in data["records"])
