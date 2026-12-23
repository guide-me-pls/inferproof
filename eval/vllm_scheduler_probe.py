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


def _ip_pct(sorted_vals, frac):
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(len(sorted_vals) * frac))
    return sorted_vals[idx] / 1e6


class _InferProofScheduleProbe:
    def __init__(self):
        self.enabled = _ip_os.environ.get("INFERPROOF_SCHED_PROBE") == "1"
        self.profile_enabled = (
            _ip_os.environ.get("INFERPROOF_SCHED_CPROFILE") == "1"
        )
        self.profile_flag_path = _ip_os.environ.get(
            "INFERPROOF_SCHED_CPROFILE_FLAG", ""
        )
        self.profiler = _ip_cProfile.Profile() if self.profile_enabled else None
        self._flag_active = False
        self._window_index = 0
        self.out_dir = _ip_os.environ.get(
            "INFERPROOF_SCHED_PROBE_DIR", "/tmp/inferproof-sched"
        )
        self.hists = {}
        self.batch_queue_lens = []
        self._steps_since_flush = 0
        self._seen_executors = set()
        self._core_wrapped = False
        self._wrapped_target_cls = None
        self.init_errors = {}

        self._wrap_stage(Scheduler, "schedule", "schedule")
        self._wrap_stage(Scheduler, "update_from_output", "update_from_output")
        self._wrap_stage(Scheduler, "_make_cached_request_data", "make_cached_request_data")
        self._wrap_stage(Scheduler, "get_grammar_bitmask", "get_grammar_bitmask")
        self._wrap_stage(Scheduler, "_update_after_schedule", "update_after_schedule")

        from vllm.v1.core import kv_cache_manager as _ip_kcm
        self._wrap_stage(_ip_kcm.KVCacheManager, "allocate_slots", "allocate_slots")
        self._wrap_stage(_ip_kcm.KVCacheManager, "get_computed_blocks", "get_computed_blocks")

        _ip_atexit.register(self.dump)

        def _on_term(signum, frame):
            self.dump()
            _ip_os._exit(0)

        try:
            _ip_signal.signal(_ip_signal.SIGTERM, _on_term)
        except ValueError:
            pass

    def _wrap_core_lazy(self):
        try:
            import vllm.v1.engine.core as _ip_core_mod
            target_cls = getattr(_ip_core_mod, "EngineCoreProc", None) or target_cls
            if self._core_wrapped and target_cls is self._wrapped_target_cls:
                return
            self._core_wrapped = True
            self._wrapped_target_cls = target_cls
            self._wrap_stage(target_cls, "step", "engine_step")
            self._wrap_stage(
                target_cls, "_wait_for_output", "wait_gpu_output"
            )
            self._wrap_stage(
                target_cls, "_process_input_queue", "process_input_queue"
            )
            orig_pes = target_cls._process_engine_step
            self._pes_attached = True
            probe = self

            def timed_pes(engine_self, *args, **kwargs):
                probe._wrap_executor_instance(engine_self)
                started = _ip_time.perf_counter_ns()
                try:
                    return orig_pes(engine_self, *args, **kwargs)
                finally:
                    if not probe._in_profile():
                        elapsed = _ip_time.perf_counter_ns() - started
                        probe.hists.setdefault("process_engine_step", []).append(elapsed)
                        probe._steps_since_flush += 1
                        if probe._steps_since_flush >= 32:
                            probe._steps_since_flush = 0
                            probe.dump()

            target_cls._process_engine_step = timed_pes

            orig_bq = getattr(target_cls, "step_with_batch_queue", None)
            if orig_bq is not None:
                def wrapped_bq(engine_self, *args, **kwargs):
                    probe._wrap_executor_instance(engine_self)
                    bq = getattr(engine_self, "batch_queue", None)
                    if bq is not None and not probe._in_profile():
                        probe.batch_queue_lens.append(len(bq))
                    started = _ip_time.perf_counter_ns()
                    try:
                        return orig_bq(engine_self, *args, **kwargs)
                    finally:
                        if not probe._in_profile():
                            elapsed = _ip_time.perf_counter_ns() - started
                            probe.hists.setdefault("engine_step_batch_queue", []).append(elapsed)
                            probe._steps_since_flush += 1
                            if probe._steps_since_flush >= 32:
                                probe._steps_since_flush = 0
                                probe.dump()

                target_cls.step_with_batch_queue = wrapped_bq
        except Exception as _exc:
            import traceback as _tb
            self.init_errors["engine_core"] = repr(_exc) + chr(10) + _tb.format_exc()

    def _wrap_executor_instance(self, engine_self):
        executor = getattr(engine_self, "model_executor", None)
        if executor is None or id(executor) in self._seen_executors:
            return
        self._seen_executors.add(id(executor))
        probe = self
        for attr, metric in (
            ("execute_model", "execute_model_submit"),
            ("sample_tokens", "sample_tokens_submit"),
            ("collective_rpc", "collective_rpc"),
        ):
            original = getattr(executor, attr, None)
            if original is None:
                continue

            def make_wrapped(fn, metric_name):
                def wrapped(*args, **kwargs):
                    started = _ip_time.perf_counter_ns()
                    try:
                        return fn(*args, **kwargs)
                    finally:
                        if not probe._in_profile():
                            elapsed = _ip_time.perf_counter_ns() - started
                            probe.hists.setdefault(metric_name, []).append(elapsed)
                return wrapped

            setattr(executor, attr, make_wrapped(original, metric))

    def _in_profile(self):
        return self._sync_profiler() is not None

    def _sync_profiler(self):
        if self.profile_enabled:
            return self.profiler
        if not self.profile_flag_path:
            return None
        active = _ip_os.path.exists(self.profile_flag_path)
        if active and not self._flag_active:
            if self.profiler is None:
                self.profiler = _ip_cProfile.Profile()
            self.profiler.clear()
            self._flag_active = True
        elif not active and self._flag_active:
            self._flush_window()
            self._flag_active = False
        return self.profiler if self._flag_active else None

    def _wrap_stage(self, owner, attr, metric):
        original = getattr(owner, attr, None)
        if original is None:
            return
        probe = self

        def wrapped(*args, **kwargs):
            if metric == "schedule":
                probe._wrap_core_lazy()
            prof = probe._sync_profiler() if metric == "schedule" else None
            if prof is not None:
                prof.enable()
            started = _ip_time.perf_counter_ns()
            try:
                return original(*args, **kwargs)
            finally:
                elapsed = _ip_time.perf_counter_ns() - started
                if prof is not None:
                    prof.disable()
                if not probe._in_profile():
                    bucket = probe.hists.setdefault(metric, [])
                    bucket.append(elapsed)
                    if metric in ("schedule", "engine_step"):
                        probe._steps_since_flush += 1
                        if probe._steps_since_flush >= 32:
                            probe._steps_since_flush = 0
                            probe.dump()

        setattr(owner, attr, wrapped)

    def _flush_window(self):
        if self.profiler is None:
            return
        self.profiler.disable()
        self._window_index += 1
        _ip_os.makedirs(self.out_dir, exist_ok=True)
        stats = _ip_pstats.Stats(self.profiler)
        rows = []
        for (file_name, line_no, func_name), (
            cc, nc, tt, ct, _callers,
        ) in stats.stats.items():
            if "/vllm/" not in file_name and "inferproof" not in file_name:
                continue
            rows.append({
                "file": file_name,
                "line": line_no,
                "func": func_name,
                "calls": nc,
                "primitive_calls": cc,
                "tottime_ms": tt * 1000.0,
                "cumtime_ms": ct * 1000.0,
            })
        rows.sort(key=lambda r: r["tottime_ms"], reverse=True)
        target = _ip_os.path.join(
            self.out_dir,
            f"cprofile-window-{ _ip_os.getpid() }-{ self._window_index }.json",
        )
        tmp_target = target + ".tmp"
        with open(tmp_target, "w", encoding="utf-8") as handle:
            _ip_json.dump({
                "pid": _ip_os.getpid(),
                "window": self._window_index,
                "total_calls": stats.total_calls,
                "total_tt_ms": stats.total_tt * 1000.0,
                "vllm_functions": rows[:80],
            }, handle, indent=2)
        _ip_os.replace(tmp_target, target)
        self.profiler.clear()

    def dump(self):
        if not self.enabled or not self.hists:
            return
        _ip_os.makedirs(self.out_dir, exist_ok=True)
        hist_stats = {}
        method_totals = {}
        for name, values in self.hists.items():
            ordered = sorted(values)
            n = len(ordered)
            if not n:
                continue
            total_ms = sum(ordered) / 1e6
            method_totals[name] = total_ms
            method_totals[name + "_calls"] = n
            hist_stats[name] = {
                "calls": n,
                "total_ms": total_ms,
                "p50_ms": _ip_pct(ordered, 0.50),
                "p95_ms": _ip_pct(ordered, 0.95),
                "p99_ms": _ip_pct(ordered, 0.99),
            }
        sched = hist_stats.get("schedule", {})
        summary = {
            "pid": _ip_os.getpid(),
            "schedule_calls": sched.get("calls", 0),
            "schedule_total_ms": sched.get("total_ms", 0.0),
            "schedule_p50_ms": sched.get("p50_ms", 0.0),
            "schedule_p95_ms": sched.get("p95_ms", 0.0),
            "schedule_p99_ms": sched.get("p99_ms", 0.0),
            "stage_stats": hist_stats,
            "method_totals_ms": method_totals,
            "init_errors": self.init_errors,
            "batch_queue": (
                {
                    "samples": len(self.batch_queue_lens),
                    "mean": sum(self.batch_queue_lens) / len(self.batch_queue_lens),
                    "max": max(self.batch_queue_lens),
                }
                if self.batch_queue_lens
                else None
            ),
        }
        target = _ip_os.path.join(
            self.out_dir, f"scheduler-{ _ip_os.getpid() }.json"
        )
        tmp_target = target + ".tmp"
        with open(tmp_target, "w", encoding="utf-8") as handle:
            _ip_json.dump(summary, handle, indent=2)
        _ip_os.replace(tmp_target, target)
        if self.profiler is not None and self.profile_enabled:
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
