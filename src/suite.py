"""YAML-driven suite runner.

Usage:
    python -m src.suite suites/needle_32k.yaml
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys
import time
from pathlib import Path
from typing import Any

from src.cache import DiskCache
from src.config import SuiteConfig
from src.io_utils import load_yaml, write_json
from src.runners.factory import make_runner
from src.tasks.factory import make_task

log = logging.getLogger("lcleval")


def _record(task_spec, model_spec, i, inst, output, scores, res, dt_s, err) -> dict[str, Any]:
    return {
        "task": task_spec.name,
        "task_kind": task_spec.kind,
        "model": model_spec.name,
        "provider": model_spec.provider,
        "instance_id": f"{task_spec.name}::{i}",
        "output": output,
        "scores": scores,
        "meta": inst.meta,
        "latency_s": dt_s,
        "prompt_tokens": getattr(res, "prompt_tokens", None) if res else None,
        "completion_tokens": getattr(res, "completion_tokens", None) if res else None,
        "error": err,
    }


def run_suite(cfg: SuiteConfig, use_cache: bool = True) -> dict[str, Any]:
    cache = DiskCache() if use_cache else None
    out_records: list[dict[str, Any]] = []
    started = dt.datetime.now().isoformat()

    for task_spec in cfg.tasks:
        task = make_task(task_spec.kind, task_spec.params)
        instances = task.build(cfg.target_tokens, seed=cfg.seed)
        log.info("task=%s instances=%d", task_spec.name, len(instances))

        for model_spec in cfg.models:
            runner = make_runner(model_spec)
            for i, inst in enumerate(instances):
                t0 = time.time()
                output, res, err = "", None, None

                cached = cache.get(inst.prompt, model_spec.name) if cache else None
                if cached is not None:
                    output = cached.get("text", "")
                else:
                    try:
                        res = runner.generate(inst.prompt, max_tokens=512)
                        output = res.text
                        if cache:
                            cache.put(inst.prompt, model_spec.name, {"text": output})
                    except Exception as e:
                        err = repr(e)
                        log.warning("call failed: %s", err)

                dt_s = time.time() - t0
                scores = task.score(inst, output) if not err else {}
                out_records.append(_record(task_spec, model_spec, i, inst, output, scores, res, dt_s, err))

    finished = dt.datetime.now().isoformat()
    summary = {
        "name": cfg.name,
        "target_tokens": cfg.target_tokens,
        "started": started,
        "finished": finished,
        "n_records": len(out_records),
        "records": out_records,
    }
    out_path = Path(cfg.out_dir) / f"run-{int(time.time())}.json"
    write_json(out_path, summary)
    return {"out": str(out_path), "n": len(out_records)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="run a long-context eval suite")
    p.add_argument("suite", help="path to a suite yaml file")
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    raw = load_yaml(args.suite)
    cfg = SuiteConfig.model_validate(raw)
    out = run_suite(cfg, use_cache=not args.no_cache)
    print(f"wrote {out['out']} ({out['n']} records)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
