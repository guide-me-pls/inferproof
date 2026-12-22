from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any
from unittest.mock import patch

MODULE_PATH = Path(__file__).resolve().parents[1] / "eval" / "prefix_eval.py"


def load_module() -> Any:
    spec = importlib.util.spec_from_file_location("prefix_eval", MODULE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load eval/prefix_eval.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeTokenizer:
    """Whitespace tokenizer with a chat template, enough for the helpers."""

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[str]]:
        return {"input_ids": text.split()}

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


def test_build_shared_document_reaches_target() -> None:
    module = load_module()
    tokenizer = FakeTokenizer()
    document = module.build_shared_document(tokenizer, 200)
    assert len(tokenizer(document)["input_ids"]) >= 200
    for _, value in module.FACTS:
        assert value in document


def test_build_prompt_keeps_document_and_question() -> None:
    module = load_module()
    tokenizer = FakeTokenizer()
    prompt = module.build_prompt(tokenizer, "shared doc", "what is the region?")
    assert "shared doc" in prompt
    assert "what is the region?" in prompt
    assert prompt.endswith("<assistant>")


def _requests(ttfts: list[float], tokens: int = 8) -> dict[str, Any]:
    return {
        "requests": [
            {
                "ttft_s": ttft,
                "total_s": ttft + 0.05,
                "output_tokens": tokens,
                "token_ids": [1] * tokens,
            }
            for ttft in ttfts
        ]
    }


def test_compare_reports_speedup_and_exact_matches() -> None:
    module = load_module()
    baseline = _requests([0.5, 0.5, 0.5, 0.5])
    cached = _requests([0.5, 0.05, 0.05, 0.05])
    result = module.compare(baseline, cached)
    assert result["exact_token_matches"] == 4
    assert result["request_count"] == 4
    assert result["output_tokens_identical"] is True
    assert result["median_ttft_after_first_s"] == {
        "no_prefix_cache": 0.5,
        "prefix_cache": 0.05,
    }
    assert result["ttft_speedup"] == 10.0


def test_compare_flags_divergent_outputs() -> None:
    module = load_module()
    baseline = _requests([0.5, 0.4])
    cached = _requests([0.5, 0.1], tokens=7)
    result = module.compare(baseline, cached)
    assert result["exact_token_matches"] == 0
    assert result["output_tokens_identical"] is False


def test_summary_handles_missing_values() -> None:
    module = load_module()
    summary = module._summary([None, None])
    assert summary["median"] is None
    assert summary["p95"] is None
    assert module._percentile([1.0, 2.0, 3.0, 4.0], 0.5) == 2.5


def test_force_first_config_sets_environment_before_vllm_import() -> None:
    module = load_module()
    key = "VLLM_TRITON_FORCE_FIRST_CONFIG"
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop(key, None)
        assert module.configure_vllm_environment(
            triton_force_first_config=True
        )
        assert os.environ[key] == "1"
