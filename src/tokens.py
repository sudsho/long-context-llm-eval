"""Token counting helpers. Uses tiktoken for OpenAI/Anthropic-ish estimates."""
from __future__ import annotations

import functools

try:
    import tiktoken
except Exception:  # pragma: no cover
    tiktoken = None


@functools.lru_cache(maxsize=8)
def _enc(name: str = "cl100k_base"):
    if tiktoken is None:
        return None
    try:
        return tiktoken.get_encoding(name)
    except Exception:
        return None


def count_tokens(text: str, encoding: str = "cl100k_base") -> int:
    if not text:
        return 0
    enc = _enc(encoding)
    if enc is None:
        return max(1, len(text) // 4)
    return len(enc.encode(text))


def truncate_to_tokens(text: str, n_tokens: int, encoding: str = "cl100k_base") -> str:
    if n_tokens <= 0 or not text:
        return ""
    enc = _enc(encoding)
    if enc is None:
        return text[: n_tokens * 4]
    ids = enc.encode(text)
    return enc.decode(ids[:n_tokens])
