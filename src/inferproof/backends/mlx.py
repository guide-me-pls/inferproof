from __future__ import annotations

from typing import Any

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

        self._model_path = model_path
        self._model_id = model_id
        self._temp = temp
        self._max_kv_size = max_kv_size
        self._model, self._tokenizer = load(model_path)

    @property
    def config(self) -> dict[str, Any]:
        return {
            "model_path": self._model_path,
            "model_id": self._model_id,
            "temp": self._temp,
            "max_kv_size": self._max_kv_size,
            "token_count_source": "stream_generate_yields",
        }

    def generate(self, request: RequestSpec, clock: Clock) -> RequestTrace:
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

        started_ns = clock.now_ns()
        token_timestamps: list[int] = []
        token_ids: list[int] = []
        finish_reason: str | None = None
        for generated in stream_generate(
            self._model,
            self._tokenizer,
            request.prompt,
            **kwargs,
        ):
            token_id = getattr(generated, "token", None)
            if token_id is None:
                raise RuntimeError("mlx-lm response did not expose a token id")
            token_ids.append(int(token_id))
            token_timestamps.append(clock.now_ns())
            finish_reason = getattr(generated, "finish_reason", finish_reason)

        finished_ns = clock.now_ns()
        if not token_timestamps:
            raise RuntimeError("mlx-lm generated no tokens")

        return RequestTrace(
            request_id=request.request_id,
            started_ns=started_ns,
            token_timestamps_ns=tuple(token_timestamps),
            finished_ns=finished_ns,
            metadata={
                **request.metadata,
                "synthetic": False,
                "token_ids": token_ids,
                "token_count_source": "stream_generate_yields",
                "finish_reason": finish_reason,
            },
        )

