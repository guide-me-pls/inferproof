from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from typing import Any

from inferproof.chat_template import format_user_prompt
from inferproof.clock import Clock
from inferproof.events import RequestTrace
from inferproof.workload import RequestSpec


class MLXBackend:
    """Local Apple Silicon backend built on mlx-lm."""

    name = "mlx"
    max_concurrency = 1

    def __init__(
        self,
        model_path: str,
        *,
        model_id: str | None = None,
        temp: float = 0.0,
        max_kv_size: int | None = None,
        kv_bits: int | None = None,
        kv_group_size: int = 64,
        quantized_kv_start: int = 0,
        ignore_eos: bool = True,
        chat_template: bool = True,
        enable_thinking: bool = False,
        chat_template_renderer: str = "optimized",
        prefix_cache: bool = False,
        prefix_cache_size: int = 4,
        prefix_cache_recompute_tokens: int = 32,
    ) -> None:
        try:
            from mlx_lm import load
        except ImportError as exc:
            raise RuntimeError(
                "MLX backend requires mlx-lm; install with "
                "`pip install -e '.[mlx]'`"
            ) from exc

        if not model_path:
            raise ValueError("model_path cannot be empty")
        if temp < 0:
            raise ValueError("temp cannot be negative")
        if max_kv_size is not None and max_kv_size <= 0:
            raise ValueError("max_kv_size must be positive")
        if kv_bits is not None and kv_bits not in (4, 8):
            raise ValueError("kv_bits must be 4, 8, or None")
        if kv_group_size <= 0:
            raise ValueError("kv_group_size must be positive")
        if quantized_kv_start < 0:
            raise ValueError("quantized_kv_start cannot be negative")
        if chat_template_renderer not in {
            "optimized",
            "native",
            "compiled",
            "transformers",
        }:
            raise ValueError(
                f"unknown chat_template_renderer: {chat_template_renderer}"
            )
        if prefix_cache_size <= 0:
            raise ValueError("prefix_cache_size must be positive")
        if prefix_cache_recompute_tokens < 0:
            raise ValueError("prefix_cache_recompute_tokens cannot be negative")

        self._model_path = model_path
        self._model_id = model_id
        self._temp = temp
        self._max_kv_size = max_kv_size
        self._kv_bits = kv_bits
        self._kv_group_size = kv_group_size
        self._quantized_kv_start = quantized_kv_start
        self._ignore_eos = ignore_eos
        self._chat_template = chat_template
        self._enable_thinking = enable_thinking
        self._chat_template_renderer = chat_template_renderer
        self._prefix_cache_size = prefix_cache_size
        self._prefix_cache_recompute_tokens = prefix_cache_recompute_tokens
        self._model_key = model_id or model_path
        self._prompt_cache = None
        if prefix_cache:
            from mlx_lm.models.cache import LRUPromptCache

            self._prompt_cache = LRUPromptCache(max_size=prefix_cache_size)
        self._model, self._tokenizer = load(model_path)
        try:
            import mlx.core as mx

            device_info = dict(mx.device_info())
        except (ImportError, RuntimeError):
            device_info = None
        self._device_info = device_info

    @property
    def config(self) -> dict[str, Any]:
        return {
            "model_path": self._model_path,
            "model_id": self._model_id,
            "temp": self._temp,
            "max_kv_size": self._max_kv_size,
            "kv_bits": self._kv_bits,
            "kv_group_size": self._kv_group_size,
            "quantized_kv_start": self._quantized_kv_start,
            "ignore_eos": self._ignore_eos,
            "chat_template": self._chat_template,
            "enable_thinking": self._enable_thinking,
            "chat_template_renderer": self._chat_template_renderer,
            "prefix_cache": self._prompt_cache is not None,
            "prefix_cache_size": self._prefix_cache_size,
            "prefix_cache_recompute_tokens": self._prefix_cache_recompute_tokens,
            "token_count_source": "stream_generate_yields",
            "device": self._device_info,
            "libraries": {
                package: _package_version(package)
                for package in ("mlx", "mlx-lm", "transformers")
            },
        }

    def generate(self, request: RequestSpec, clock: Clock) -> RequestTrace:
        started_ns = clock.now_ns()
        try:
            from mlx_lm import stream_generate
            from mlx_lm.sample_utils import make_sampler
        except ImportError as exc:
            raise RuntimeError("mlx-lm is no longer available") from exc

        kwargs: dict[str, Any] = {
            "max_tokens": request.max_new_tokens,
            "sampler": make_sampler(temp=self._temp),
        }
        if self._max_kv_size is not None:
            kwargs["max_kv_size"] = self._max_kv_size
        if self._kv_bits is not None:
            kwargs["kv_bits"] = self._kv_bits
            kwargs["kv_group_size"] = self._kv_group_size
            kwargs["quantized_kv_start"] = self._quantized_kv_start
        eos_token_ids = _eos_token_ids(self._tokenizer)
        if self._ignore_eos and eos_token_ids:
            import mlx.core as mx

            eos_array = mx.array(eos_token_ids)

            def suppress_eos(tokens: Any, logits: Any) -> Any:
                del tokens
                return logits.at[:, eos_array].add(-mx.inf)

            kwargs["logits_processors"] = [suppress_eos]

        prompt, prompt_format = self._format_prompt(request.prompt)
        prompt_ids: list[int] | None = None
        cache_reused_tokens = 0
        cache = None
        if self._prompt_cache is not None:
            from mlx_lm.models.cache import (
                can_trim_prompt_cache,
                make_prompt_cache,
                trim_prompt_cache,
            )

            prompt_ids = self._encode_prompt(prompt)
            cache, rest = self._prompt_cache.fetch_nearest_cache(
                self._model_key,
                prompt_ids,
            )
            cache_reused_tokens = len(prompt_ids) - len(rest)
            if (
                cache is not None
                and cache_reused_tokens
                and self._prefix_cache_recompute_tokens
                and can_trim_prompt_cache(cache)
            ):
                recompute_tokens = min(
                    cache_reused_tokens,
                    self._prefix_cache_recompute_tokens,
                )
                trim_prompt_cache(cache, recompute_tokens)
                cache_reused_tokens -= recompute_tokens
                rest = prompt_ids[cache_reused_tokens:]
            if cache is None:
                cache = make_prompt_cache(self._model, self._max_kv_size)
            kwargs["prompt_cache"] = cache
            generation_prompt: str | list[int] = rest
        else:
            generation_prompt = prompt

        token_timestamps: list[int] = []
        token_ids: list[int] = []
        text_parts: list[str] = []
        finish_reason: str | None = None
        prompt_tokens: int | None = None
        generation_tps: float | None = None
        peak_memory_gb: float | None = None
        for generated in stream_generate(
            self._model,
            self._tokenizer,
            generation_prompt,
            **kwargs,
        ):
            token_id = getattr(generated, "token", None)
            if token_id is None:
                raise RuntimeError("mlx-lm response did not expose a token id")
            token_ids.append(int(token_id))
            token_timestamps.append(clock.now_ns())
            text_part = getattr(generated, "text", "")
            if text_part:
                text_parts.append(str(text_part))
            finish_reason = getattr(generated, "finish_reason", finish_reason)
            prompt_tokens = getattr(generated, "prompt_tokens", prompt_tokens)
            generation_tps = getattr(generated, "generation_tps", generation_tps)
            peak_memory_gb = getattr(generated, "peak_memory", peak_memory_gb)

        finished_ns = clock.now_ns()
        if not token_timestamps:
            raise RuntimeError("mlx-lm generated no tokens")
        if prompt_ids is not None:
            prompt_tokens = len(prompt_ids)
        if self._prompt_cache is not None and prompt_ids is not None and cache is not None:
            self._prompt_cache.insert_cache(
                self._model_key,
                prompt_ids + token_ids,
                cache,
            )

        return RequestTrace(
            request_id=request.request_id,
            started_ns=started_ns,
            token_timestamps_ns=tuple(token_timestamps),
            finished_ns=finished_ns,
            metadata={
                **request.metadata,
                "synthetic": False,
                "token_ids": token_ids,
                "text": "".join(text_parts),
                "token_count_source": "stream_generate_yields",
                "finish_reason": finish_reason,
                "eos_blocked": bool(self._ignore_eos and eos_token_ids),
                "prompt_format": prompt_format,
                "thinking_disabled": self._chat_template
                and not self._enable_thinking,
                "prefix_cache": self._prompt_cache is not None,
                "prefix_cache_hit_tokens": cache_reused_tokens,
                "prefix_cache_recompute_tokens": self._prefix_cache_recompute_tokens,
                "prompt_tokens": prompt_tokens,
                "generation_tps": generation_tps,
                "peak_memory_gb": peak_memory_gb,
            },
        )

    def _format_prompt(self, prompt: str) -> tuple[str, str]:
        if self._chat_template and hasattr(self._tokenizer, "apply_chat_template"):
            formatted = format_user_prompt(
                self._tokenizer,
                prompt,
                renderer=self._chat_template_renderer,
                enable_thinking=self._enable_thinking,
            )
            return str(formatted), "chat_template"
        return prompt, "raw"

    def reset_state(self) -> None:
        """Discard request caches while preserving loaded weights and compiled kernels."""

        if self._prompt_cache is not None:
            from mlx_lm.models.cache import LRUPromptCache

            self._prompt_cache = LRUPromptCache(max_size=self._prefix_cache_size)

    def _encode_prompt(self, prompt: str) -> list[int]:
        add_special_tokens = self._tokenizer.bos_token is None or not prompt.startswith(
            self._tokenizer.bos_token
        )
        return list(
            self._tokenizer.encode(
                prompt,
                add_special_tokens=add_special_tokens,
            )
        )


def _eos_token_ids(tokenizer: Any) -> list[int]:
    raw_ids = getattr(tokenizer, "eos_token_ids", None)
    if raw_ids is not None:
        return sorted({int(token_id) for token_id in raw_ids})
    raw_id = getattr(tokenizer, "eos_token_id", None)
    return [] if raw_id is None else [int(raw_id)]


def _package_version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None

