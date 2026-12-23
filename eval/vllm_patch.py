"""Exact-text, reversible patches for vLLM source files.

Every patch is an exact substring replacement inside a single vLLM Python
module. `apply` refuses to touch the file unless the expected original block
occurs exactly once, and stores the pristine text in a `.inferproof_patch`
backup so `revert` always restores byte-for-byte upstream behavior.

Baseline and candidate runs differ ONLY in which patch is applied.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SourcePatch:
    name: str
    module: str
    description: str
    old_text: str
    new_text: str
    expected_old_sha256: str

    def verify_digest(self) -> None:
        digest = hashlib.sha256(self.old_text.encode("utf-8")).hexdigest()
        if digest != self.expected_old_sha256:
            raise ValueError(
                f"patch {self.name} old_text digest mismatch: {digest}"
            )


def module_path(module: str) -> Path:
    spec = importlib.util.find_spec(module)
    if spec is None or spec.origin is None:
        raise RuntimeError(f"module not installed: {module}")
    return Path(spec.origin)


def backup_path(path: Path) -> Path:
    return path.with_name(path.name + ".inferproof_patch")


def apply_patch(patch: SourcePatch, path: Path | None = None) -> Path:
    patch.verify_digest()
    target = path or module_path(patch.module)
    backup = backup_path(target)
    if not backup.exists():
        backup.write_text(target.read_text(encoding="utf-8"), encoding="utf-8")
    pristine = backup.read_text(encoding="utf-8")
    count = pristine.count(patch.old_text)
    if count != 1:
        raise RuntimeError(
            f"{patch.name}: expected old_text exactly once in pristine "
            f"{target}, found {count} occurrences"
        )
    patched = pristine.replace(patch.old_text, patch.new_text, 1)
    compile(patched, str(target), "exec")
    target.write_text(patched, encoding="utf-8")
    return target


def revert_patch(name: str, path: Path, pristine_root: Path | None = None) -> Path:
    del name, pristine_root
    backup = backup_path(path)
    if not backup.exists():
        raise RuntimeError(f"no patch backup at {backup}")
    path.write_text(backup.read_text(encoding="utf-8"), encoding="utf-8")
    return path


def status(path: Path) -> dict[str, object]:
    backup = backup_path(path)
    current = path.read_text(encoding="utf-8")
    pristine = (
        backup.read_text(encoding="utf-8") if backup.exists() else current
    )
    return {
        "path": str(path),
        "has_backup": backup.exists(),
        "is_modified": current != pristine,
        "sha256": hashlib.sha256(current.encode("utf-8")).hexdigest(),
        "pristine_sha256": hashlib.sha256(
            pristine.encode("utf-8")
        ).hexdigest(),
    }


PATCHES: dict[str, SourcePatch] = {}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("apply", "revert", "status", "list"))
    parser.add_argument("--name", help="patch name (required for apply)")
    parser.add_argument("--module", default="vllm.v1.core.sched.scheduler")
    args = parser.parse_args()

    if args.action == "list":
        print(json.dumps(sorted(PATCHES), indent=2))
        return 0

    target = module_path(args.module)
    if args.action == "status":
        print(json.dumps(status(target), indent=2))
        return 0
    if args.action == "revert":
        revert_patch(args.name or "all", target)
        print(json.dumps(status(target), indent=2))
        return 0

    if not args.name or args.name not in PATCHES:
        parser.error(f"unknown patch name: {args.name}")
    apply_patch(PATCHES[args.name], target)
    print(json.dumps(status(target), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
