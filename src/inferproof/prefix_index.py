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


class TriePrefixIndex:
    """Prefix lookup using the token trie used by common MLX-style caches."""

    def __init__(
        self,
        sequences: Sequence[Sequence[int]],
        *,
        block_size: int = 16,
    ) -> None:
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        self._block_size = block_size
        self._root: dict[int, dict] = {}
        for sequence in sequences:
            node = self._root
            for token in sequence:
                child = node.get(token)
                if child is None:
                    child = {}
                    node[token] = child
                node = child

    def lookup(self, query: Sequence[int]) -> PrefixMatch:
        node = self._root
        matched = 0
        for token in query:
            child = node.get(token)
            if child is None:
                break
            node = child
            matched += 1
        matched -= matched % self._block_size
        return PrefixMatch(matched)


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


class FastBlockPrefixIndex:
    """Block index using Python's hash with an exact-prefix fallback guard."""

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
        self._fallback = LinearPrefixIndex(
            self._sequences,
            block_size=block_size,
        )
        self._blocks: dict[
            tuple[int, int],
            tuple[tuple[int, ...], int, int]
            | list[tuple[tuple[int, ...], int, int]],
        ] = {}
        root = (0, 0)
        for sequence_id, tokens in enumerate(self._sequences):
            parent = root
            for offset in range(
                0,
                len(tokens) - block_size + 1,
                block_size,
            ):
                block = tokens[offset : offset + block_size]
                key = (
                    hash((0, parent[0], parent[1], block)),
                    hash((1, parent[0], parent[1], block)),
                )
                record = self._blocks.get(key)
                if record is None:
                    self._blocks[key] = (
                        block,
                        sequence_id,
                        offset + block_size,
                    )
                elif record[0] != block:
                    # Keep the hit path branch-free for the normal one-record
                    # case; only a collision upgrades the bucket to a list.
                    self._blocks[key] = [
                        record,
                        (block, sequence_id, offset + block_size),
                    ]
                parent = key

    def lookup(self, query: Sequence[int]) -> PrefixMatch:
        query_tokens = tuple(query)
        parent = (0, 0)
        matched = 0
        sequence_id = -1
        for offset in range(
            0,
            len(query_tokens) - self._block_size + 1,
            self._block_size,
        ):
            block = query_tokens[offset : offset + self._block_size]
            key = (
                hash((0, parent[0], parent[1], block)),
                hash((1, parent[0], parent[1], block)),
            )
            record = self._blocks.get(key)
            if record is None:
                break
            if isinstance(record, list):
                matching = next(
                    (item for item in record if item[0] == block),
                    None,
                )
                if matching is None:
                    break
                record = matching
            elif record[0] != block:
                break
            parent = key
            matched = record[2]
            sequence_id = record[1]
        if (
            sequence_id >= 0
            and self._sequences[sequence_id][:matched] != query_tokens[:matched]
        ):
            return self._fallback.lookup(query_tokens)
        return PrefixMatch(matched)
