from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from eval.vllm_patch import SourcePatch, apply_patch, revert_patch, status


class VLLMPatchTest(unittest.TestCase):
    def test_apply_and_revert_restore_pristine_bytes(self) -> None:
        old = "        total = sum(values)\n"
        new = "        total = sum(values)  # optimized\n"
        patch = SourcePatch(
            name="demo",
            module="unused",
            description="demo",
            old_text=old,
            new_text=new,
            expected_old_sha256=hashlib.sha256(old.encode()).hexdigest(),
        )
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "scheduler.py"
            target.write_text("def run(values):\n" + old, encoding="utf-8")
            apply_patch(patch, target)
            self.assertTrue(status(target)["is_modified"])
            revert_patch("demo", target)
            self.assertFalse(status(target)["is_modified"])

    def test_refuses_when_old_text_not_unique(self) -> None:
        block = "x = 1\n"
        patch = SourcePatch(
            name="dup",
            module="unused",
            description="dup",
            old_text=block,
            new_text="x = 2\n",
            expected_old_sha256=hashlib.sha256(block.encode()).hexdigest(),
        )
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "m.py"
            target.write_text("x = 1\nx = 1\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                apply_patch(patch, target)
            self.assertEqual(target.read_text(), "x = 1\nx = 1\n")


if __name__ == "__main__":
    unittest.main()
