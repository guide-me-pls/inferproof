"""Instrument vLLM 0.35 Scheduler methods without changing scheduling logic.

Both baseline and candidate runs apply this exact same probe. Only the
scheduler implementation under test differs between runs.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

PROBE_MARKER = "# INFERPROOF_SCHEDULER_PROBE_V1"
BACKUP_SUFFIX = ".inferproof_orig"

PROBE_SNIPPET = '''

# INFERPROOF_SCHEDULER_PROBE_V1
import atexit as _ip_atexit
import cProfile as _ip_cProfile
import json as _ip_json
import os as _ip_os
import pstats as _ip_pstats
import signal as _ip_signal
import time as _ip_time


class _InferProofScheduleProbe:
    def __init__(self):
        self.schedule_ns = []
        self.method_ns = {
            "allocate_slots": 0,
            "allocate_slots_calls": 0,
            "get_computed_blocks": 0,
            "get_computed_blocks_calls": 0,
            "make_cached_request_data": 0,
            "make_cached_request_data_calls": 0,
            "update_from_output": 0,
            "update_from_output_calls": 0,
        }
        self.enabled = _ip_os.environ.get("INFERPROOF_SCHED_PROBE") == "1"
        self.profile_enabled = (
            _ip_os.environ.get("INFERPROOF_SCHED_CPROFILE") == "1"
        )
        self.profile_flag_path = _ip_os.environ.get(
            "INFERPROOF_SCHED_CPROFILE_FLAG", ""
        )
        self.profiler = _ip_cProfile.Profile() if self.profile_enabled else None
        self.out_dir = _ip_os.environ.get(
            "INFERPROOF_SCHED_PROBE_DIR", "/tmp/inferproof-sched"
        )
        self._orig_schedule = Scheduler.schedule
        self._orig_update_from_output = Scheduler.update_from_output
        self._steps_since_flush = 0

        def wrap_method(owner, name, metric):
            original = getattr(owner, name, None)
            if original is None:
                return

            def wrapped(*args, **kwargs):
                started = _ip_time.perf_counter_ns()
                try:
                    return original(*args, **kwargs)
                finally:
                    elapsed = _ip_time.perf_counter_ns() - started
                    if not self._profiling_now():
                        self.method_ns[metric] += elapsed
                        self.method_ns[metric + "_calls"] += 1

            setattr(owner, name, wrapped)

        from vllm.v1.core import kv_cache_manager as _ip_kcm

        wrap_method(
            _ip_kcm.KVCacheManager, "allocate_slots", "allocate_slots"
        )
        wrap_method(
            _ip_kcm.KVCacheManager,
            "get_computed_blocks",
            "get_computed_blocks",
        )
        wrap_method(
            Scheduler,
            "_make_cached_request_data",
            "make_cached_request_data",
        )

        probe = self

        def timed_schedule(scheduler_self, *args, **kwargs):
            prof = None
            if probe.profile_enabled:
                prof = probe.profiler
            elif probe.profile_flag_path and _ip_os.path.exists(
                probe.profile_flag_path
            ):
                if probe.profiler is None:
                    probe.profiler = _ip_cProfile.Profile()
                prof = probe.profiler
            if prof is not None:
                prof.enable()
            started = _ip_time.perf_counter_ns()
            try:
                return probe._orig_schedule(scheduler_self, *args, **kwargs)
            finally:
                elapsed = _ip_time.perf_counter_ns() - started
                if prof is not None:
                    prof.disable()
                if prof is None:
                    probe.schedule_ns.append(elapsed)
                probe._steps_since_flush += 1
                if probe._steps_since_flush >= 32:
                    probe._steps_since_flush = 0
                    probe.dump()

        def timed_update(scheduler_self, *args, **kwargs):
            started = _ip_time.perf_counter_ns()
            try:
                return probe._orig_update_from_output(
                    scheduler_self, *args, **kwargs
                )
            finally:
                if not probe._profiling_now():
                    probe.method_ns["update_from_output"] += (
                        _ip_time.perf_counter_ns() - started
                    )
                    probe.method_ns["update_from_output_calls"] += 1

        Scheduler.schedule = timed_schedule
        Scheduler.update_from_output = timed_update
        _ip_atexit.register(self.dump)

        def _on_term(signum, frame):
            self.dump()
            _ip_os._exit(0)

        try:
            _ip_signal.signal(_ip_signal.SIGTERM, _on_term)
        except ValueError:
            pass

    def _profiling_now(self) -> bool:
        return bool(
            self.profile_flag_path
            and _ip_os.path.exists(self.profile_flag_path)
        )

    def dump(self):
        if not self.enabled or not self.schedule_ns:
            return
        _ip_os.makedirs(self.out_dir, exist_ok=True)
        ordered = sorted(self.schedule_ns)
        count = len(ordered)
        summary = {
            "pid": _ip_os.getpid(),
            "schedule_calls": count,
            "schedule_total_ms": sum(ordered) / 1e6,
            "schedule_p50_ms": ordered[count // 2] / 1e6,
            "schedule_p95_ms": ordered[min(count - 1, int(count * 0.95))] / 1e6,
            "schedule_p99_ms": ordered[min(count - 1, int(count * 0.99))] / 1e6,
            "method_totals_ms": {
                key: value / 1e6
                for key, value in self.method_ns.items()
            },
        }
        target = _ip_os.path.join(
            self.out_dir, f"scheduler-{ _ip_os.getpid() }.json"
        )
        with open(target, "w", encoding="utf-8") as handle:
            _ip_json.dump(summary, handle, indent=2)
        if self.profiler is not None:
            stats = _ip_pstats.Stats(self.profiler)
            prof_target = _ip_os.path.join(
                self.out_dir, f"cprofile-{ _ip_os.getpid() }.txt"
            )
            with open(prof_target, "w", encoding="utf-8") as handle:
                stats.stream = handle
                stats.sort_stats("tottime").print_stats(40)
                stats.stream = None


_inferproof_probe = _InferProofScheduleProbe()
'''


def scheduler_path() -> Path:
    spec = importlib.util.find_spec("vllm.v1.core.sched.scheduler")
    if spec is None or spec.origin is None:
        raise RuntimeError("vllm.v1.core.sched.scheduler is not installed")
    return Path(spec.origin)


def apply_probe(path: Path) -> None:
    backup = path.with_name(path.name + BACKUP_SUFFIX)
    if not backup.exists():
        backup.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    text = backup.read_text(encoding="utf-8")
    if PROBE_MARKER in text:
        raise RuntimeError("probe already present in backup")
    path.write_text(text + PROBE_SNIPPET, encoding="utf-8")


def revert_probe(path: Path) -> None:
    backup = path.with_name(path.name + BACKUP_SUFFIX)
    if not backup.exists():
        raise RuntimeError(f"backup not found: {backup}")
    path.write_text(backup.read_text(encoding="utf-8"), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("apply", "revert", "status"))
    args = parser.parse_args()
    target = scheduler_path()
    if args.action == "apply":
        apply_probe(target)
    elif args.action == "revert":
        revert_probe(target)
    print(f"{args.action}: {target} (probe={PROBE_MARKER in target.read_text(encoding='utf-8')})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
