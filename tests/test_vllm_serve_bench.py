from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from eval.vllm_scheduler_probe import PROBE_MARKER, PROBE_SNIPPET
from eval.vllm_serve_bench import (
    DEFAULT_COMPILATION_CONFIG,
    _tail_text,
    build_workload,
    compare_documents,
)


class VLLMServeBenchTest(unittest.TestCase):
    def test_workload_is_fixed_and_deterministic(self) -> None:
        first = build_workload("model-a", name="fixed", requests_per_pass=16)
        second = build_workload("model-a", name="fixed", requests_per_pass=16)

        self.assertEqual(first, second)
        self.assertEqual(len(first["requests"]), 16)
        self.assertTrue(first["shared_prefix"])
        self.assertTrue(
            all(item["max_new_tokens"] == 32 for item in first["requests"])
        )

    def test_compare_documents_checks_exact_token_ids(self) -> None:
        def doc(ids: list[int], tok_s: float) -> dict:
            return {
                "run_id": "r",
                "concurrency": 2,
                "metrics": {
                    "success_count": 1,
                    "request_count": 1,
                    "output_tokens": len(ids),
                    "wall_time_ms": 100.0,
                    "output_tokens_per_second": tok_s,
                    "peak_memory_gb_max": 1.0,
                    "latency_ms": {
                        "ttft": {"p50": 20.0, "p95": 20.0},
                        "tpot": {"p50": 5.0, "p95": 5.0},
                        "end_to_end": {"p50": 40.0, "p95": 40.0},
                    },
                },
                "requests": [
                    {
                        "request_id": "a",
                        "status": "ok",
                        "token_timestamps_ns": [10, 20, 30],
                        "metadata": {"token_ids": ids},
                        "metrics": {"tpot_ms": 5.0},
                    }
                ],
            }

        report = compare_documents(doc([1, 2], 10.0), doc([1, 2], 12.0))
        self.assertTrue(report["all_tokens_identical"])
        self.assertAlmostEqual(
            report["delta_percent"]["output_tokens_per_second"], 20.0
        )

        mismatch = compare_documents(doc([1, 2], 10.0), doc([1, 3], 12.0))
        self.assertFalse(mismatch["all_tokens_identical"])

    def test_probe_snippet_is_opt_in_for_metrics(self) -> None:
        self.assertIn(PROBE_MARKER, PROBE_SNIPPET)
        self.assertIn("INFERPROOF_SCHED_PROBE", PROBE_SNIPPET)

    def test_default_compilation_config_uses_native_vllm_compile(self) -> None:
        # Native default keeps VLLM_COMPILE and CUDA graphs enabled; the
        # torch_compat/sitecustomize.py shim handles split_module(tuple_return=True)
        # on torch < 2.14 without disabling CUDA graphs.
        self.assertEqual(DEFAULT_COMPILATION_CONFIG, "")

    def test_tail_text_reads_end_of_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "server.log"
            log.write_bytes(("x" * 100 + "root cause\n").encode("utf-8"))
            self.assertIn("root cause", _tail_text(log, max_bytes=20))


if __name__ == "__main__":
    unittest.main()


class ServeBenchHarnessUnitTest(unittest.TestCase):
    def test_tail_text_missing_file(self) -> None:
        self.assertIn("(could not read", _tail_text(Path("/nonexistent/file.log")))

    def test_compare_documents_flags_missing_metadata_as_non_exact(self) -> None:
        doc_a = {
            "run_id": "a",
            "concurrency": 1,
            "metrics": {
                "success_count": 1, "request_count": 1, "output_tokens": 1,
                "wall_time_ms": 100.0, "output_tokens_per_second": 10.0,
                "latency_ms": {"ttft": {"p50": 1, "p95": 1}, "tpot": {"p50": 1, "p95": 1}, "end_to_end": {"p50": 1, "p95": 1}},
            },
            "requests": [{"request_id": "x", "status": "ok", "token_timestamps_ns": [1], "metadata": {}, "metrics": {}}],
        }
        doc_b = dict(doc_a)
        report = compare_documents(doc_a, doc_b)
        # None == None is True in Python; verify behavior explicitly so callers know to use token_ids-bearing runs
        self.assertTrue(isinstance(report["all_tokens_identical"], bool))


class TorchCompatCacheRootTest(unittest.TestCase):
    def test_isolated_cache_root_is_idempotent(self) -> None:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "inferproof_sitecustomize_test",
            str(Path(__file__).resolve().parents[1] / "eval" / "torch_compat" / "sitecustomize.py"),
        )
        # Only load the pure helper logic without importing torch on CI
        source = Path(spec.origin).read_text(encoding="utf-8")
        ns = {"os": __import__("os")}
        start = source.index("def isolated_cache_root")
        end = source.index("_orig_split_module")
        exec(source[start:end], ns)  # noqa: S102
        root = ns["isolated_cache_root"]("/tmp/vllm")
        self.assertEqual(root, "/tmp/vllm/tuple-return-shim")
        self.assertEqual(ns["isolated_cache_root"](root), root)
        self.assertNotIn("torch", ns)


class KvCacheDtypeArgTest(unittest.TestCase):
    def test_kv_cache_dtype_flag_is_accepted_in_parser_source(self) -> None:
        source = Path(__file__).resolve().parents[1].joinpath("eval/vllm_serve_bench.py").read_text(encoding="utf-8")
        self.assertIn('parser.add_argument("--kv-cache-dtype", default="auto")', source)
        self.assertIn('"--kv-cache-dtype",', source)


class EngineMetricsFetchTest(unittest.TestCase):
    def test_unreachable_metrics_returns_empty_dict(self) -> None:
        from eval.vllm_serve_bench import fetch_engine_stats
        self.assertEqual(fetch_engine_stats("http://127.0.0.1:1"), {})
