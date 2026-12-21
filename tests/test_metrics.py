from __future__ import annotations

import unittest

from inferproof.events import RequestTrace
from inferproof.metrics import percentile, request_metrics, summarize_run


class RequestMetricsTest(unittest.TestCase):
    def test_derives_ttft_tpot_and_throughput_from_events(self) -> None:
        trace = RequestTrace(
            request_id="request-1",
            started_ns=1_000_000_000,
            token_timestamps_ns=(
                1_100_000_000,
                1_110_000_000,
                1_120_000_000,
            ),
            finished_ns=1_120_000_000,
        )

        metrics = request_metrics(trace)

        self.assertAlmostEqual(metrics.ttft_ms or 0, 100)
        self.assertAlmostEqual(metrics.tpot_ms or 0, 10)
        self.assertAlmostEqual(metrics.end_to_end_ms, 120)
        self.assertAlmostEqual(metrics.output_tokens_per_second or 0, 25)
        self.assertEqual(metrics.output_tokens, 3)

    def test_single_token_has_no_tpot(self) -> None:
        trace = RequestTrace(
            request_id="request-1",
            started_ns=0,
            token_timestamps_ns=(20_000_000,),
            finished_ns=20_000_000,
        )

        metrics = request_metrics(trace)

        self.assertIsNone(metrics.tpot_ms)
        self.assertAlmostEqual(metrics.ttft_ms or 0, 20)

    def test_reads_peak_memory_from_trace_metadata(self) -> None:
        trace = RequestTrace(
            request_id="request-1",
            started_ns=0,
            token_timestamps_ns=(10_000_000,),
            finished_ns=10_000_000,
            metadata={"peak_memory_gb": 1.25},
        )

        metrics = request_metrics(trace)

        self.assertEqual(metrics.peak_memory_gb, 1.25)

    def test_failed_request_is_excluded_from_latency_percentiles(self) -> None:
        success = RequestTrace(
            request_id="ok",
            started_ns=0,
            token_timestamps_ns=(10_000_000,),
            finished_ns=10_000_000,
        )
        failure = RequestTrace(
            request_id="bad",
            started_ns=20_000_000,
            token_timestamps_ns=(),
            finished_ns=20_000_000,
            error="backend failed",
        )

        summary = summarize_run([success, failure], 0, 30_000_000)

        self.assertEqual(summary.request_count, 2)
        self.assertEqual(summary.success_count, 1)
        self.assertEqual(summary.error_count, 1)
        self.assertEqual(summary.output_tokens, 1)
        self.assertAlmostEqual(summary.ttft_p50_ms or 0, 10)
        self.assertAlmostEqual(summary.ttft_p95_ms or 0, 10)

    def test_run_reports_maximum_peak_memory(self) -> None:
        one = RequestTrace(
            request_id="one",
            started_ns=0,
            token_timestamps_ns=(10_000_000,),
            finished_ns=10_000_000,
            metadata={"peak_memory_gb": 1.25},
        )
        two = RequestTrace(
            request_id="two",
            started_ns=20_000_000,
            token_timestamps_ns=(30_000_000,),
            finished_ns=30_000_000,
            metadata={"peak_memory_gb": 2.5},
        )

        summary = summarize_run([one, two], 0, 40_000_000)

        self.assertEqual(summary.peak_memory_gb_max, 2.5)


class PercentileTest(unittest.TestCase):
    def test_uses_nearest_rank(self) -> None:
        values = [40, 10, 30, 20]

        self.assertEqual(percentile(values, 50), 20)
        self.assertEqual(percentile(values, 95), 40)
        self.assertIsNone(percentile([], 50))

    def test_rejects_invalid_percentage(self) -> None:
        with self.assertRaises(ValueError):
            percentile([1], 0)


if __name__ == "__main__":
    unittest.main()

