from __future__ import annotations

import unittest

from inferproof.prefix_index import (
    BlockPrefixIndex,
    FastBlockPrefixIndex,
    LinearPrefixIndex,
    TriePrefixIndex,
)

SEQUENCES = [
    list(range(64)) + [900, 901],
    list(range(64)) + [910, 911],
    list(range(32)) + [800, 801],
]


class PrefixIndexTest(unittest.TestCase):
    def test_block_index_matches_linear_prefix_length(self) -> None:
        linear = LinearPrefixIndex(SEQUENCES, block_size=16)
        trie = TriePrefixIndex(SEQUENCES, block_size=16)
        indexed = BlockPrefixIndex(SEQUENCES, block_size=16)
        fast = FastBlockPrefixIndex(SEQUENCES, block_size=16)
        queries = [
            list(range(64)) + [999, 1000],
            list(range(48)) + [999, 1000],
            list(range(32)) + [999, 1000],
            [900, 901],
            list(range(64)),
        ]

        for query in queries:
            self.assertEqual(
                indexed.lookup(query),
                linear.lookup(query),
            )
            self.assertEqual(
                trie.lookup(query),
                linear.lookup(query),
            )
            self.assertEqual(
                fast.lookup(query),
                linear.lookup(query),
            )

    def test_lookup_rounds_down_to_full_blocks(self) -> None:
        index = BlockPrefixIndex([list(range(64))], block_size=16)

        self.assertEqual(index.lookup(list(range(47))).token_count, 32)
        self.assertEqual(index.lookup(list(range(16))).token_count, 16)
        self.assertEqual(index.lookup(list(range(15))).token_count, 0)

    def test_negative_query_misses_at_first_block(self) -> None:
        index = BlockPrefixIndex(SEQUENCES, block_size=16)

        self.assertEqual(index.lookup([999] * 64).token_count, 0)

    def test_invalid_block_size_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "block_size"):
            LinearPrefixIndex(SEQUENCES, block_size=0)
        with self.assertRaisesRegex(ValueError, "block_size"):
            TriePrefixIndex(SEQUENCES, block_size=0)
        with self.assertRaisesRegex(ValueError, "block_size"):
            BlockPrefixIndex(SEQUENCES, block_size=0)
        with self.assertRaisesRegex(ValueError, "block_size"):
            FastBlockPrefixIndex(SEQUENCES, block_size=0)


if __name__ == "__main__":
    unittest.main()
