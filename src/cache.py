"""Simple disk cache for runner outputs, keyed by hash(prompt + model).

Avoids re-running expensive long-context calls during dashboard iteration.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any


class DiskCache:
    def __init__(self, root: str | Path = ".cache") -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _key(prompt: str, model: str, extra: dict[str, Any] | None = None) -> str:
        h = hashlib.sha256()
        h.update(model.encode())
        h.update(b"\x00")
        h.update(prompt.encode("utf-8"))
        if extra:
            h.update(json.dumps(extra, sort_keys=True).encode())
        return h.hexdigest()

    def get(self, prompt: str, model: str, extra: dict[str, Any] | None = None) -> dict[str, Any] | None:
        p = self.root / f"{self._key(prompt, model, extra)}.json"
        if not p.exists():
            return None
        try:
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

    def put(self, prompt: str, model: str, value: dict[str, Any], extra: dict[str, Any] | None = None) -> None:
        p = self.root / f"{self._key(prompt, model, extra)}.json"
        tmp = p.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(value, f)
        os.replace(tmp, p)
