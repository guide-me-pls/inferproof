from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterable
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from inferproof.clock import Clock, RealClock
from inferproof.events import RequestTrace
from inferproof.workload import RequestSpec


class BackendError(RuntimeError):
    pass


def _iter_sse_data(lines: Iterable[str]) -> Iterable[str]:
    for line in lines:
        if not line.startswith("data:"):
            continue
        payload = line.removeprefix("data:").strip()
        if not payload:
            continue
        yield payload


class VLLMBackend:
    """vLLM OpenAI-compatible streaming backend.

    The backend requires vLLM's ``return_token_ids`` extension. Counting SSE
    chunks as tokens is forbidden because a server may coalesce several tokens
    into one network chunk.
    """

    name = "vllm"
    max_concurrency = 1024

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        *,
        api_key: str | None = None,
        timeout_s: float = 600.0,
        model: str | None = None,
        ignore_eos: bool = True,
        chat_template: bool = True,
        enable_thinking: bool = False,
    ) -> None:
        try:
            import httpx
        except ImportError as exc:
            raise RuntimeError(
                "vLLM backend requires httpx; install with "
                "`pip install -e '.[vllm-client]'`"
            ) from exc

        if not base_url.startswith(("http://", "https://")):
            raise ValueError("base_url must start with http:// or https://")
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")

        self._httpx = httpx
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._timeout_s = timeout_s
        self._model = model
        self._ignore_eos = ignore_eos
        self._chat_template = chat_template
        self._enable_thinking = enable_thinking
        self._thread_local = threading.local()
        self._clients_lock = threading.Lock()
        self._all_clients: list[Any] = []

    def _get_client(self) -> Any:
        client = getattr(self._thread_local, "client", None)
        if client is None:
            timeout = self._httpx.Timeout(self._timeout_s)
            limits = self._httpx.Limits(
                max_connections=32,
                max_keepalive_connections=32,
                keepalive_expiry=60.0,
            )
            client = self._httpx.Client(timeout=timeout, limits=limits)
            self._thread_local.client = client
            with self._clients_lock:
                self._all_clients.append(client)
        return client

    def close(self) -> None:
        with self._clients_lock:
            clients = list(self._all_clients)
            self._all_clients.clear()
        for client in clients:
            client.close()

    @property
    def config(self) -> dict[str, Any]:
        return {
            "base_url": self._base_url,
            "model_override": self._model,
            "timeout_s": self._timeout_s,
            "ignore_eos": self._ignore_eos,
            "chat_template": self._chat_template,
            "enable_thinking": self._enable_thinking,
            "token_count_source": "return_token_ids",
            "http_connection_pool": "thread_local_keepalive",
            "libraries": {
                "httpx": _package_version("httpx"),
            },
        }

    def generate(self, request: RequestSpec, clock: Clock) -> RequestTrace:
        payload = self._request_payload(request)
        endpoint = (
            "/v1/chat/completions"
            if self._chat_template
            else "/v1/completions"
        )
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        started_ns = clock.now_ns()
        client = self._get_client()
        with client.stream(
                "POST",
                f"{self._base_url}{endpoint}",
                json=payload,
                headers=headers,
            ) as response:
                if response.status_code >= 400:
                    body = response.read().decode("utf-8", errors="replace")
                    raise BackendError(
                        f"vLLM returned HTTP {response.status_code}: {body[:1000]}"
                    )

                return self._trace_from_sse_lines(
                    response.iter_lines(),
                    request=request,
                    clock=clock,
                    started_ns=started_ns,
                )

    def __del__(self) -> None:
        self.close()

    def probe(self) -> dict[str, Any]:
        started = time.perf_counter()
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        timeout = self._httpx.Timeout(self._timeout_s)
        report: dict[str, Any] = {
            "schema_version": "0.1",
            "kind": "vllm_probe",
            "base_url": self._base_url,
            "model": self._model or "default",
            "passed": False,
            "models_ok": False,
            "model_present": False,
            "chat_stream_ok": False,
            "token_ids_ok": False,
            "models": [],
            "latency_ms": None,
            "error": None,
        }

        try:
            with self._httpx.Client(timeout=timeout) as client:
                response = client.get(
                    f"{self._base_url}/v1/models",
                    headers=headers,
                )
                response.raise_for_status()
                body = response.json()
            raw_models = body.get("data") if isinstance(body, dict) else None
            models = [
                item["id"]
                for item in raw_models or []
                if isinstance(item, dict) and isinstance(item.get("id"), str)
            ]
            report["models_ok"] = True
            report["models"] = models
            report["model_present"] = report["model"] in models

            trace = self.generate(
                RequestSpec(
                    request_id="probe",
                    prompt="Reply with the single token OK.",
                    max_new_tokens=1,
                ),
                RealClock(),
            )
            report["chat_stream_ok"] = trace.succeeded
            report["token_ids_ok"] = bool(
                trace.metadata and trace.metadata.get("token_ids")
            )
            report["token_ids"] = (
                trace.metadata.get("token_ids") if trace.metadata else None
            )
            report["text"] = trace.metadata.get("text") if trace.metadata else None
            report["passed"] = bool(
                report["models_ok"]
                and report["model_present"]
                and report["chat_stream_ok"]
                and report["token_ids_ok"]
            )
        except (
            self._httpx.HTTPError,
            BackendError,
            json.JSONDecodeError,
            KeyError,
            TypeError,
            ValueError,
        ) as exc:
            report["error"] = f"{type(exc).__name__}: {exc}"

        report["latency_ms"] = (time.perf_counter() - started) * 1000
        return report

    def _request_payload(self, request: RequestSpec) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self._model or "default",
            "max_tokens": request.max_new_tokens,
            "temperature": 0,
            "ignore_eos": self._ignore_eos,
            "stream": True,
            "return_token_ids": True,
        }
        if self._chat_template:
            payload["messages"] = [{"role": "user", "content": request.prompt}]
            if not self._enable_thinking:
                payload["chat_template_kwargs"] = {"enable_thinking": False}
        else:
            payload["prompt"] = request.prompt
        return payload

    def _trace_from_sse_lines(
        self,
        lines: Iterable[str],
        *,
        request: RequestSpec,
        clock: Clock,
        started_ns: int,
    ) -> RequestTrace:
        token_timestamps: list[int] = []
        token_ids: list[int] = []
        text_parts: list[str] = []
        coalesced_chunks = 0
        saw_done = False

        for data in _iter_sse_data(lines):
            if data == "[DONE]":
                saw_done = True
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError as exc:
                raise BackendError(f"invalid SSE JSON: {data[:200]}") from exc

            chunk_token_ids = self._extract_token_ids(chunk)
            chunk_text = self._extract_text(chunk)
            if chunk_text:
                text_parts.append(chunk_text)
            if not chunk_token_ids:
                continue
            if len(chunk_token_ids) > 1:
                coalesced_chunks += 1
            arrived_ns = clock.now_ns()
            token_ids.extend(chunk_token_ids)
            token_timestamps.extend([arrived_ns] * len(chunk_token_ids))

        finished_ns = clock.now_ns()
        if not token_timestamps:
            raise BackendError(
                "vLLM returned no token ids; start vLLM with a version that "
                "supports return_token_ids"
            )

        metadata = {
            **request.metadata,
            "synthetic": False,
            "token_ids": token_ids,
            "text": "".join(text_parts),
            "token_count_source": "return_token_ids",
            "coalesced_chunks": coalesced_chunks,
            "saw_done": saw_done,
            "prompt_format": "chat_template" if self._chat_template else "raw",
            "thinking_disabled": self._chat_template
            and not self._enable_thinking,
        }
        return RequestTrace(
            request_id=request.request_id,
            started_ns=started_ns,
            token_timestamps_ns=tuple(token_timestamps),
            finished_ns=finished_ns,
            metadata=metadata,
        )

    @staticmethod
    def _extract_token_ids(chunk: dict[str, Any]) -> list[int]:
        choices = chunk.get("choices")
        if not isinstance(choices, list) or not choices:
            return []

        token_ids: list[int] = []
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            raw_ids = choice.get("token_ids")
            if raw_ids is None and isinstance(choice.get("delta"), dict):
                raw_ids = choice["delta"].get("token_ids")
            if not isinstance(raw_ids, list):
                continue
            for token_id in raw_ids:
                if isinstance(token_id, int):
                    token_ids.append(token_id)
        return token_ids

    @staticmethod
    def _extract_text(chunk: dict[str, Any]) -> str:
        choices = chunk.get("choices")
        if not isinstance(choices, list):
            return ""

        parts: list[str] = []
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            text = choice.get("text")
            if isinstance(text, str):
                parts.append(text)
            delta = choice.get("delta")
            if isinstance(delta, dict) and isinstance(delta.get("content"), str):
                parts.append(delta["content"])
        return "".join(parts)


def _package_version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None

