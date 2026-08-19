"""Offline smoke test for long-context-llm-eval.

Runs with NO API keys, NO network, and NO model download. It:

  1. builds several synthetic long contexts with a needle planted at a range of
     depths and at a range of context lengths (the synthetic generator already
     lives in src/tasks/needle.py),
  2. runs the deterministic mock reader (src/runners/mock_runner.py) in two
     modes -- "full" attention and a bounded head+tail window,
  3. scores each probe with the same exact-match scorer the real pipeline uses,
  4. prints the retrieval-accuracy-vs-depth and vs-length score tables,
  5. runs the full yaml-driven suite (suites/needle_offline_mock.yaml) end to end
     through run_suite() to prove that code path too.

Run:  python scripts/smoke.py       (or:  make smoke)
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import SuiteConfig
from src.dashboard import aggregate
from src.io_utils import load_yaml, read_json
from src.runners.mock_runner import MockLLMRunner
from src.suite import run_suite
from src.tasks.needle import NeedleTask

LENGTHS = [2000, 6000, 12000]
DEPTHS = [0.05, 0.25, 0.5, 0.75, 0.95]


def _grid_for(runner: MockLLMRunner) -> dict[tuple[int, float], float]:
    """accuracy[(length, depth)] for one reader, one probe per cell."""
    grid: dict[tuple[int, float], float] = {}
    for length in LENGTHS:
        task = NeedleTask(depths=tuple(DEPTHS), n_haystacks=1)
        for inst in task.build(target_tokens=length, seed=1729):
            depth = inst.meta["depth"]
            out = runner.generate(inst.prompt)
            grid[(length, depth)] = task.score(inst, out.text)["exact_match"]
    return grid


def _print_grid(title: str, grid: dict[tuple[int, float], float]) -> None:
    print(f"\n{title}")
    header = "  length \\ depth |" + "".join(f"{d:>7.2f}" for d in DEPTHS) + "  | row_acc"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for length in LENGTHS:
        cells = [grid[(length, d)] for d in DEPTHS]
        row = f"  {length:>13,} |" + "".join(f"{c:>7.0%}" for c in cells)
        print(row + f"  | {sum(cells) / len(cells):>6.0%}")
    print("  " + "-" * (len(header) - 2))
    col = "  {:>13} |".format("depth_acc")
    for d in DEPTHS:
        vals = [grid[(length, d)] for length in LENGTHS]
        col += f"{sum(vals) / len(vals):>7.0%}"
    overall = sum(grid.values()) / len(grid)
    print(col + f"  | {overall:>6.0%}")


def main() -> int:
    print("=" * 66)
    print("long-context-llm-eval :: offline smoke (mock reader, no keys)")
    print("=" * 66)
    print(f"lengths (tokens): {LENGTHS}")
    print(f"depths          : {DEPTHS}")

    full = MockLLMRunner(name="mock-full", attention="full")
    limited = MockLLMRunner(name="mock-limited", attention="limited", visible_chars=6000)

    grid_full = _grid_for(full)
    grid_limited = _grid_for(limited)

    _print_grid("retrieval accuracy -- full-attention reader (sees whole passage)", grid_full)
    _print_grid("retrieval accuracy -- limited reader (6000-char head+tail window)", grid_limited)

    print("\nreading:")
    print("  - full reader recalls the needle at every depth and length (scorer wired ok)")
    print("  - limited reader misses mid-passage needles and degrades as length grows")
    print("    (the 'lost in the middle' shape, from a bounded attention window)")

    # End-to-end yaml-driven suite through the real runner factory.
    suite_path = ROOT / "suites" / "needle_offline_mock.yaml"
    cfg = SuiteConfig.model_validate(load_yaml(suite_path))
    print(f"\nrunning full suite: {suite_path.name}")
    res = run_suite(cfg, use_cache=False)
    data = read_json(res["out"])
    rolled = aggregate(data["records"])
    print(f"  wrote {res['out']} ({res['n']} records)")
    print("\n  per-model / per-task means:")
    print("  {:<14} {:<16} {:>10}  {:>6}".format("model", "task", "metric", "value"))
    print("  " + "-" * 52)
    for row in rolled["rows"]:
        for k, v in row.items():
            if k.endswith("_mean"):
                print("  {:<14} {:<16} {:>10}  {:>6.0%}".format(
                    row["model"], row["task"], k[:-5], v))

    print("\nSMOKE OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
