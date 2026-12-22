from __future__ import annotations

import hashlib
import struct
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class PrefixMatch:
    token_count: int


def _block_key(parent: bytes, block: Sequence[int]) -> bytes:
    payload = struct.pack(f"<{len(block)}q", *block)
    digest = hashlib.blake2b(digest_size=16)
    digest.update(parent)
    digest.update(payload)
    return digest.digest()


class LinearPrefixIndex:
    """Reference prefix lookup that scans cached sequences token by token."""

    def __init__(
        self,
        sequences: Sequence[Sequence[int]],
        *,
        block_size: int = 16,
    ) -> None:
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        self._block_size = block_size
        self._sequences = tuple(tuple(sequence) for sequence in sequences)

    def lookup(self, query: Sequence[int]) -> PrefixMatch:
        query_tokens = tuple(query)
        block_limit = (
            len(query_tokens) // self._block_size * self._block_size
        )
        best = 0
        for sequence in self._sequences:
            limit = min(block_limit, len(sequence))
            if limit <= best:
                continue
            matched = 0
            while (
                matched < limit
                and query_tokens[matched] == sequence[matched]
            ):
                matched += 1
            matched -= matched % self._block_size
            best = max(best, matched)
            if best == block_limit:
                break
        return PrefixMatch(best)


class BlockPrefixIndex:
    """Prefix lookup keyed by parent-linked content blocks."""

    def __init__(
        self,
        sequences: Sequence[Sequence[int]],
        *,
        block_size: int = 16,
    ) -> None:
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        self._block_size = block_size
        self._blocks: dict[bytes, tuple[int, ...]] = {}
        root = b"\0" * 16
        for sequence in sequences:
            tokens = tuple(sequence)
            parent = root
            for offset in range(0, len(tokens) - block_size + 1, block_size):
                block = tokens[offset : offset + block_size]
                parent = _block_key(parent, block)
                existing = self._blocks.get(parent)
                if existing is None:
                    self._blocks[parent] = block
                elif existing != block:
                    raise RuntimeError("prefix block digest collision")

    def lookup(self, query: Sequence[int]) -> PrefixMatch:
        query_tokens = tuple(query)
        parent = b"\0" * 16
        matched = 0
        for offset in range(
            0,
            len(query_tokens) - self._block_size + 1,
            self._block_size,
        ):
            block = query_tokens[offset : offset + self._block_size]
            key = _block_key(parent, block)
            cached = self._blocks.get(key)
            if cached != block:
                break
            parent = key
            matched += self._block_size
        return PrefixMatch(matched)
