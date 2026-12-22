from __future__ import annotations

import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from inferproof.backends.mlx import MLXBackend
from inferproof.clock import VirtualClock
from inferproof.workload import RequestSpec


class MLXBackendTest(unittest.TestCase):
    def test_timestamps_each_streamed_token(self) -> None:
        calls: list[dict[str, object]] = []

        def stream_generate(model, tokenizer, prompt, **kwargs):
            calls.append(
                {
                    "model": model,
                    "tokenizer": tokenizer,
                    "prompt": prompt,
                    **kwargs,
                }
            )
            return iter(
                [
                    SimpleNamespace(token=11, text="A"),
                    SimpleNamespace(token=12, text="B"),
                    SimpleNamespace(token=13, text="C"),
                ]
            )

        fake_module = types.ModuleType("mlx_lm")
        fake_module.load = lambda path: (object(), object())
        fake_module.stream_generate = stream_generate
        sample_utils = types.ModuleType("mlx_lm.sample_utils")
        sample_utils.make_sampler = lambda temp: f"sampler:{temp}"

        with patch.dict(
            sys.modules,
            {
                "mlx_lm": fake_module,
                "mlx_lm.sample_utils": sample_utils,
            },
        ):
            backend = MLXBackend("local-model")
            trace = backend.generate(
                RequestSpec(
                    request_id="one",
                    prompt="hello",
                    max_new_tokens=3,
                ),
                VirtualClock(),
            )

        self.assertEqual(trace.output_tokens, 3)
        self.assertEqual(trace.metadata["token_ids"], [11, 12, 13])
        self.assertEqual(trace.metadata["text"], "ABC")
        self.assertEqual(calls[0]["max_tokens"], 3)
        self.assertEqual(calls[0]["sampler"], "sampler:0.0")

    def test_chat_template_renderer_is_used_by_mlx_backend(self) -> None:
        calls: list[dict[str, object]] = []

        class FakeTokenizer:
            def apply_chat_template(
                self,
                messages,
                *,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=None,
            ):
                return "rendered-" + messages[0]["content"]

        tokenizer = FakeTokenizer()

        def stream_generate(model, tokenizer, prompt, **kwargs):
            calls.append({"prompt": prompt, **kwargs})
            return iter([SimpleNamespace(token=1, text="A")])

        fake_module = types.ModuleType("mlx_lm")
        fake_module.load = lambda path: (object(), tokenizer)
        fake_module.stream_generate = stream_generate
        sample_utils = types.ModuleType("mlx_lm.sample_utils")
        sample_utils.make_sampler = lambda temp: f"sampler:{temp}"

        with patch.dict(
            sys.modules,
            {
                "mlx_lm": fake_module,
                "mlx_lm.sample_utils": sample_utils,
            },
        ):
            backend = MLXBackend(
                "local-model",
                chat_template_renderer="transformers",
            )
            backend.generate(
                RequestSpec(
                    request_id="one",
                    prompt="hello",
                    max_new_tokens=1,
                ),
                VirtualClock(),
            )

        self.assertEqual(calls[0]["prompt"], "rendered-hello")
        self.assertEqual(
            backend.config["chat_template_renderer"],
            "transformers",
        )


if __name__ == "__main__":
    unittest.main()

