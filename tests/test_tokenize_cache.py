from __future__ import annotations

import unittest

from inferproof.tokenize_cache import (
    ExactTokenizationCache,
    tokenizer_fingerprint,
)


class FakeBackend:
    def __init__(self, payload: str) -> None:
        self.payload = payload

    def to_str(self) -> str:
        return self.payload


class FakeTokenizer:
    name_or_path = "model-a"

    def __init__(self, payload: str = "tokenizer-v1") -> None:
        self.backend_tokenizer = FakeBackend(payload)


class TokenizeCacheTest(unittest.TestCase):
    def test_exact_hit_reuses_token_ids_without_encoding(self) -> None:
        cache = ExactTokenizationCache("tokenizer-a")
        calls = 0

        def encode(prompt: str) -> list[int]:
            nonlocal calls
            calls += 1
            return [ord(character) for character in prompt]

        first = cache.get_or_compute("exact prompt", encode)
        second = cache.get_or_compute("exact prompt", encode)

        self.assertEqual(first, tuple(ord(character) for character in "exact prompt"))
        self.assertIs(first, second)
        self.assertEqual(calls, 1)
        self.assertEqual(
            cache.stats(),
            {
                "enabled": True,
                "entries": 1,
                "hits": 1,
                "misses": 1,
                "evictions": 0,
                "max_entries": 4096,
            },
        )

    def test_disabled_cache_always_calls_encoder(self) -> None:
        cache = ExactTokenizationCache("tokenizer-a", enabled=False)
        calls = 0

        def encode(prompt: str) -> list[int]:
            nonlocal calls
            calls += 1
            return [len(prompt)]

        cache.get_or_compute("prompt", encode)
        cache.get_or_compute("prompt", encode)

        self.assertEqual(calls, 2)
        self.assertEqual(cache.stats()["entries"], 0)
        self.assertEqual(cache.stats()["hits"], 0)

    def test_cache_is_bounded_lru(self) -> None:
        cache = ExactTokenizationCache("tokenizer-a", max_entries=2)

        def encode(prompt: str) -> list[int]:
            return [len(prompt)]

        cache.get_or_compute("one", encode)
        cache.get_or_compute("two", encode)
        cache.get_or_compute("one", encode)
        cache.get_or_compute("three", encode)
        cache.get_or_compute("two", encode)
        cache.get_or_compute("one", encode)

        stats = cache.stats()
        self.assertEqual(stats["entries"], 2)
        self.assertEqual(stats["evictions"], 3)
        self.assertEqual(stats["hits"], 1)
        self.assertEqual(stats["misses"], 5)

    def test_tokenizer_fingerprint_tracks_backend_identity(self) -> None:
        first = tokenizer_fingerprint(FakeTokenizer("tokenizer-v1"))
        same = tokenizer_fingerprint(FakeTokenizer("tokenizer-v1"))
        changed = tokenizer_fingerprint(FakeTokenizer("tokenizer-v2"))

        self.assertEqual(first, same)
        self.assertNotEqual(first, changed)
        self.assertEqual(len(first), 64)


if __name__ == "__main__":
    unittest.main()
