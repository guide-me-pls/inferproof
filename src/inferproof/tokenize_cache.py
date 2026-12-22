from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict
from collections.abc import Callable, Sequence
from typing import Any


def _update_digest(digest: Any, label: str, value: Any) -> None:
    digest.update(label.encode("utf-8"))
    digest.update(b"\0")
    if isinstance(value, str):
        payload = value.encode("utf-8")
    else:
        payload = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
    digest.update(len(payload).to_bytes(8, "big"))
    digest.update(payload)
    digest.update(b"\0")


def tokenizer_fingerprint(
    tokenizer: Any,
    *,
    model_id: str | None = None,
) -> str:
    """Return a deterministic identity for tokenizer behavior.

    The serialized backend tokenizer includes its normalizer, pre-tokenizer,
    vocabulary, post-processor, decoder and added-token table. The remaining
    fields cover tokenizers that do not expose that serialization.
    """

    digest = hashlib.sha256()
    _update_digest(
        digest,
        "model_id",
        model_id or getattr(tokenizer, "name_or_path", ""),
    )
    _update_digest(digest, "tokenizer_class", type(tokenizer).__qualname__)
    backend = getattr(tokenizer, "backend_tokenizer", None)
    to_str = getattr(backend, "to_str", None)
    if callable(to_str):
        _update_digest(digest, "backend_tokenizer", str(to_str()))
    else:
        fallback = {
            "vocab_size": getattr(tokenizer, "vocab_size", None),
            "len": len(tokenizer) if hasattr(tokenizer, "__len__") else None,
            "bos_token": getattr(tokenizer, "bos_token", None),
            "eos_token": getattr(tokenizer, "eos_token", None),
            "unk_token": getattr(tokenizer, "unk_token", None),
            "pad_token": getattr(tokenizer, "pad_token", None),
            "init_kwargs": getattr(tokenizer, "init_kwargs", {}),
        }
        _update_digest(digest, "tokenizer_fallback", fallback)
    return digest.hexdigest()


class ExactTokenizationCache:
    """Bounded, thread-safe cache keyed by exact prompt and tokenizer identity."""

    def __init__(
        self,
        tokenizer_fingerprint: str,
        *,
        max_entries: int = 4096,
        enabled: bool = True,
    ) -> None:
        if not tokenizer_fingerprint:
            raise ValueError("tokenizer_fingerprint cannot be empty")
        if isinstance(max_entries, bool) or max_entries <= 0:
            raise ValueError("max_entries must be a positive integer")
        self._tokenizer_fingerprint = tokenizer_fingerprint
        self._max_entries = max_entries
        self._enabled = enabled
        self._entries: OrderedDict[str, tuple[int, ...]] = OrderedDict()
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def tokenizer_identity(self) -> str:
        return self._tokenizer_fingerprint

    def get_or_compute(
        self,
        prompt: str,
        encode: Callable[[str], Sequence[int]],
    ) -> tuple[int, ...]:
        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string")
        if not callable(encode):
            raise TypeError("encode must be callable")

        if self._enabled:
            with self._lock:
                cached = self._entries.get(prompt)
                if cached is not None:
                    self._entries.move_to_end(prompt)
                    self._hits += 1
                    return cached

        token_ids = tuple(int(token_id) for token_id in encode(prompt))
        if not self._enabled:
            return token_ids

        with self._lock:
            existing = self._entries.get(prompt)
            if existing is not None:
                self._entries.move_to_end(prompt)
                self._hits += 1
                return existing
            self._entries[prompt] = token_ids
            self._misses += 1
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)
                self._evictions += 1
        return token_ids

    def stats(self) -> dict[str, int | bool]:
        with self._lock:
            return {
                "enabled": self._enabled,
                "entries": len(self._entries),
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "max_entries": self._max_entries,
            }

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
