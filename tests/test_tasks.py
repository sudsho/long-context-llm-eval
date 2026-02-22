"""Tests for task builders. No network calls."""
from __future__ import annotations

import json

from src.tasks.needle import NeedleTask
from src.tasks.position_bias import PositionBiasTask
from src.tasks.retrieval import RetrievalTask
from src.tasks.multidoc_qa import Doc, MultiDocQATask


def test_needle_builds_one_per_depth():
    t = NeedleTask(depths=(0.1, 0.5, 0.9), n_haystacks=1)
    instances = t.build(target_tokens=2000, seed=0)
    assert len(instances) == 3
    for inst in instances:
        assert "BLUEFIN-42" in inst.prompt or t.needle in inst.prompt


def test_needle_score_exact():
    t = NeedleTask()
    inst = t.build(2000, seed=0)[0]
    assert t.score(inst, "BLUEFIN-42")["exact_match"] == 1.0
    assert t.score(inst, "no clue")["exact_match"] == 0.0


def test_position_bias_n_positions():
    t = PositionBiasTask(n_positions=5)
    insts = t.build(2000, seed=0)
    assert len(insts) == 5
    depths = [i.meta["depth"] for i in insts]
    assert depths == sorted(depths)


def test_retrieval_score_parses_json():
    t = RetrievalTask(n_keys=10, n_query=3)
    inst = t.build(2000, seed=1)[0]
    fake = json.dumps(inst.expected)
    assert t.score(inst, fake)["recall"] == 1.0
    assert t.score(inst, "garbage")["recall"] == 0.0


def test_multidoc_qa_em():
    t = MultiDocQATask(
        question="What is the access code?",
        answer="GAMMA-7",
        gold_doc=Doc(title="codes", body="The access code is GAMMA-7."),
        distractors=[Doc(title="other", body="some other text")],
    )
    inst = t.build(1500, seed=0)[0]
    assert t.score(inst, "the access code is GAMMA-7")["exact_match"] == 1.0
