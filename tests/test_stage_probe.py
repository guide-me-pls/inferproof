from __future__ import annotations

import unittest

from eval.stage_probe import (
    STAGE_CODE_PATHS,
    build_stage_eval,
    build_workload,
    measure_stage,
)
from inferproof.stage_eval import (
    build_stage_noise_calibration,
    compare_stage_evals,
    validate_stage_eval,
)
from inferproof.tokenize_cache import (
    ExactTokenizationCache,
    tokenizer_fingerprint,
)


class FakeTokenizer:
    def __call__(
        self,
        text: str,
        add_special_tokens: bool = False,
    ) -> dict[str, list[int]]:
        return {"input_ids": [len(word) for word in text.split()]}

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool | None = None,
    ) -> str:
        parts = [f"<{message['role']}>{message['content']}" for message in messages]
        return "\n".join(parts) + ("\n<assistant>" if add_generation_prompt else "")


class FakeBackendTokenizer:
    def encode(
        self,
        prompt: str,
        add_special_tokens: bool = False,
    ) -> object:
        return type("Encoding", (), {"ids": [len(word) for word in prompt.split()]})

    def encode_batch(
        self,
        prompts: list[str],
        add_special_tokens: bool = False,
    ) -> list[object]:
        return [
            type("Encoding", (), {"ids": [len(word) for word in prompt.split()]})
            for prompt in prompts
        ]


class FakeBatchTokenizer(FakeTokenizer):
    backend_tokenizer = FakeBackendTokenizer()


TASKS = [
    {"id": "one", "prompt": "alpha beta"},
    {"id": "two", "prompt": "gamma delta epsilon"},
]


class StageProbeTest(unittest.TestCase):
    def test_chat_template_probe_is_self_comparable(self) -> None:
        document = build_stage_eval(
            "chat_template",
            "Qwen/Qwen3-0.6B",
            FakeTokenizer(),
            TASKS,
            repeats=2,
            warmup=1,
            code_revision="rev-1",
            environment={"python": "3.12", "machine": "test"},
        )
        candidate = build_stage_eval(
            "chat_template",
            "Qwen/Qwen3-0.6B",
            FakeTokenizer(),
            TASKS,
            repeats=2,
            warmup=1,
            code_revision="rev-2",
            environment={"python": "3.12", "machine": "test"},
        )

        self.assertEqual(len(document["samples"]), 4)
        self.assertIn("chat_template", STAGE_CODE_PATHS)
        validate_stage_eval(document)
        report = compare_stage_evals(
            document,
            {**document, "run_id": "copy"},
            calibration=build_stage_noise_calibration(
                [
                    {**document, "run_id": f"calibration-{index}"}
                    for index in range(3)
                ]
            ),
        )
        self.assertEqual(report["decision"], "unchanged")
        self.assertTrue(report["correctness"]["passed"])
        self.assertEqual(candidate["code"]["revision"], "rev-2")

    def test_tokenize_probe_records_token_units(self) -> None:
        samples, artifact = measure_stage(
            "tokenize",
            FakeTokenizer(),
            TASKS,
            repeats=1,
            warmup=0,
        )
        by_id = {sample["sample_id"]: sample for sample in samples}

        self.assertEqual(by_id["one:000"]["units"], 3)
        self.assertEqual(by_id["two:000"]["units"], 4)
        self.assertEqual(len(artifact), 64)

    def test_batched_tokenize_probe_records_batch_units(self) -> None:
        samples, artifact = measure_stage(
            "tokenize",
            FakeBatchTokenizer(),
            TASKS,
            repeats=2,
            warmup=1,
            tokenize_mode="batched",
            tokenize_batch_size=2,
        )

        self.assertEqual(len(samples), 2)
        self.assertEqual(samples[0]["sample_id"], "batch-000:000")
        self.assertEqual(samples[0]["units"], 7)
        self.assertEqual(len(artifact), 64)

    def test_backend_tokenize_impl_preserves_artifact(self) -> None:
        call_samples, call_artifact = measure_stage(
            "tokenize",
            FakeBatchTokenizer(),
            TASKS,
            repeats=2,
            warmup=1,
        )
        backend_samples, backend_artifact = measure_stage(
            "tokenize",
            FakeBatchTokenizer(),
            TASKS,
            repeats=2,
            warmup=1,
            tokenize_impl="backend",
        )

        self.assertEqual(call_artifact, backend_artifact)
        self.assertEqual(
            [sample["sample_id"] for sample in call_samples],
            [sample["sample_id"] for sample in backend_samples],
        )

    def test_exact_cache_preserves_artifact_and_records_hits(self) -> None:
        tokenizer = FakeBatchTokenizer()
        document = build_stage_eval(
            "tokenize_cache",
            "Qwen/Qwen3-0.6B",
            tokenizer,
            TASKS,
            repeats=2,
            warmup=1,
            code_revision="rev-1",
            environment={"python": "3.12", "machine": "test"},
            exact_cache_enabled=True,
        )
        uncached_cache = ExactTokenizationCache(
            tokenizer_fingerprint(tokenizer),
            enabled=False,
        )
        uncached_samples, uncached_artifact = measure_stage(
            "tokenize_cache",
            tokenizer,
            TASKS,
            repeats=2,
            warmup=1,
            cache=uncached_cache,
        )

        self.assertEqual(document["correctness"]["artifact_sha256"], uncached_artifact)
        self.assertEqual(
            [sample["sample_id"] for sample in document["samples"]],
            [sample["sample_id"] for sample in uncached_samples],
        )
        cache_stats = document["diagnostics"]["tokenize_cache"]
        self.assertEqual(cache_stats["entries"], 2)
        self.assertEqual(cache_stats["misses"], 2)
        self.assertEqual(cache_stats["hits"], 4)

    def test_prefix_block_index_preserves_artifact(self) -> None:
        common = {
            "stage": "prefix_cache_lookup",
            "model_id": "model-a",
            "tokenizer": FakeTokenizer(),
            "tasks": TASKS,
            "repeats": 2,
            "warmup": 1,
            "code_revision": "rev-1",
            "environment": {"python": "3.12", "machine": "test"},
            "prefix_block_size": 8,
            "prefix_target_tokens": 64,
            "prefix_cached_sequences": 4,
            "prefix_query_sequences": 4,
        }
        linear = build_stage_eval(**common, prefix_index_impl="linear")
        block = build_stage_eval(**common, prefix_index_impl="block")

        self.assertEqual(
            linear["correctness"]["artifact_sha256"],
            block["correctness"]["artifact_sha256"],
        )
        self.assertEqual(
            [sample["sample_id"] for sample in linear["samples"]],
            [sample["sample_id"] for sample in block["samples"]],
        )
        self.assertEqual(
            [sample["units"] for sample in linear["samples"]],
            [sample["units"] for sample in block["samples"]],
        )
        self.assertTrue(
            all(sample["units"] in {40, 48, 56, 64} for sample in block["samples"])
        )

    def test_batch_builder_preserves_plan_and_sample_ids(self) -> None:
        common = {
            "stage": "batch_build",
            "model_id": "model-a",
            "tokenizer": FakeTokenizer(),
            "tasks": TASKS,
            "repeats": 2,
            "warmup": 1,
            "code_revision": "rev-1",
            "environment": {"python": "3.12", "machine": "test"},
            "batch_requests": 16,
            "batch_steps": 32,
            "batch_max_tokens": 64,
            "batch_max_seqs": 8,
            "batch_prefill_chunk_tokens": 16,
        }
        reference = build_stage_eval(**common, batch_impl="reference")
        persistent = build_stage_eval(**common, batch_impl="persistent")

        self.assertEqual(
            reference["correctness"]["artifact_sha256"],
            persistent["correctness"]["artifact_sha256"],
        )
        self.assertEqual(
            [sample["sample_id"] for sample in reference["samples"]],
            [sample["sample_id"] for sample in persistent["samples"]],
        )
        self.assertEqual(
            [sample["units"] for sample in persistent["samples"]],
            [32, 32],
        )

    def test_workload_digest_depends_on_fixed_inputs(self) -> None:
        first = build_workload(
            "tokenize",
            "model-a",
            TASKS,
            repeats=2,
            warmup=1,
        )
        second = build_workload(
            "tokenize",
            "model-a",
            [{"id": "one", "prompt": "different"}],
            repeats=2,
            warmup=1,
        )

        self.assertNotEqual(first["digest"], second["digest"])
        self.assertEqual(first["id"], "tokenize:model-a:fixed-v1")


if __name__ == "__main__":
    unittest.main()
