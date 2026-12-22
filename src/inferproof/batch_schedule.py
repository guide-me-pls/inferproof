from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class RequestInput:
    request_id: str
    arrival_step: int
    priority: int
    prompt_tokens: int
    output_tokens: int

    def __post_init__(self) -> None:
        if not self.request_id:
            raise ValueError("request_id cannot be empty")
        if self.arrival_step < 0:
            raise ValueError("arrival_step cannot be negative")
        if self.prompt_tokens <= 0 or self.output_tokens <= 0:
            raise ValueError("prompt_tokens and output_tokens must be positive")


@dataclass(frozen=True)
class BatchConfig:
    max_batch_tokens: int
    max_num_seqs: int
    prefill_chunk_tokens: int

    def __post_init__(self) -> None:
        if self.max_batch_tokens <= 0:
            raise ValueError("max_batch_tokens must be positive")
        if self.max_num_seqs <= 0:
            raise ValueError("max_num_seqs must be positive")
        if self.prefill_chunk_tokens <= 0:
            raise ValueError("prefill_chunk_tokens must be positive")


@dataclass(frozen=True)
class BatchPlanStep:
    request_indices: tuple[int, ...]
    prefill_tokens: tuple[int, ...]
    decode_tokens: tuple[int, ...]


class ReferenceBatchBuilder:
    """Step scheduler that rebuilds dictionaries and sorts on every step."""

    def __init__(
        self,
        requests: Sequence[RequestInput],
        config: BatchConfig,
    ) -> None:
        self._requests = tuple(requests)
        self._config = config
        self._by_id = {
            request.request_id: request for request in self._requests
        }
        self._processed = {
            request.request_id: 0 for request in self._requests
        }
        self._decoded = {
            request.request_id: 0 for request in self._requests
        }

    def run(self, steps: int) -> tuple[BatchPlanStep, ...]:
        if steps <= 0:
            raise ValueError("steps must be positive")
        trace = []
        for step in range(steps):
            candidates = []
            for index, request in enumerate(self._requests):
                processed = self._processed[request.request_id]
                decoded = self._decoded[request.request_id]
                if request.arrival_step > step:
                    continue
                if processed >= request.prompt_tokens + request.output_tokens:
                    continue
                candidates.append(
                    {
                        "index": index,
                        "request_id": request.request_id,
                        "priority": request.priority,
                        "arrival": request.arrival_step,
                    }
                )
            candidates.sort(
                key=lambda item: (
                    -item["priority"],
                    item["arrival"],
                    item["request_id"],
                )
            )

            budget = self._config.max_batch_tokens
            plan_indices = []
            plan_prefill = []
            plan_decode = []
            for candidate in candidates:
                if len(plan_indices) >= self._config.max_num_seqs or budget <= 0:
                    break
                request = self._by_id[candidate["request_id"]]
                processed = self._processed[request.request_id]
                decoded = self._decoded[request.request_id]
                prompt_remaining = max(0, request.prompt_tokens - processed)
                prefill = 0
                decode = 0
                if prompt_remaining:
                    prefill = min(
                        prompt_remaining,
                        self._config.prefill_chunk_tokens,
                        budget,
                    )
                elif decoded < request.output_tokens:
                    decode = 1
                else:
                    continue
                budget -= prefill + decode
                self._processed[request.request_id] += prefill + decode
                self._decoded[request.request_id] += decode
                plan_indices.append(candidate["index"])
                plan_prefill.append(prefill)
                plan_decode.append(decode)
            trace.append(
                BatchPlanStep(
                    tuple(plan_indices),
                    tuple(plan_prefill),
                    tuple(plan_decode),
                )
            )
        return tuple(trace)


class PersistentBatchBuilder:
    """Step scheduler that reuses a stable order and parallel state arrays."""

    def __init__(
        self,
        requests: Sequence[RequestInput],
        config: BatchConfig,
    ) -> None:
        self._requests = tuple(requests)
        self._config = config
        self._ids = tuple(request.request_id for request in self._requests)
        self._arrival = tuple(request.arrival_step for request in self._requests)
        self._priority = tuple(request.priority for request in self._requests)
        self._prompt = tuple(request.prompt_tokens for request in self._requests)
        self._output = tuple(request.output_tokens for request in self._requests)
        self._processed = [0] * len(self._requests)
        self._decoded = [0] * len(self._requests)
        self._active = [True] * len(self._requests)
        self._order = tuple(
            sorted(
                range(len(self._requests)),
                key=lambda index: (
                    -self._priority[index],
                    self._arrival[index],
                    self._ids[index],
                ),
            )
        )

    def run(self, steps: int) -> tuple[BatchPlanStep, ...]:
        if steps <= 0:
            raise ValueError("steps must be positive")
        trace = []
        order = self._order
        arrival = self._arrival
        prompt = self._prompt
        output = self._output
        processed = self._processed
        decoded = self._decoded
        active = self._active
        config = self._config

        for step in range(steps):
            budget = config.max_batch_tokens
            plan_indices = []
            plan_prefill = []
            plan_decode = []
            for index in order:
                if len(plan_indices) >= config.max_num_seqs or budget <= 0:
                    break
                if not active[index] or arrival[index] > step:
                    continue
                prompt_remaining = prompt[index] - processed[index]
                prefill = 0
                decode = 0
                if prompt_remaining > 0:
                    prefill = min(
                        prompt_remaining,
                        config.prefill_chunk_tokens,
                        budget,
                    )
                elif decoded[index] < output[index]:
                    decode = 1
                else:
                    active[index] = False
                    continue
                processed[index] += prefill + decode
                decoded[index] += decode
                if (
                    processed[index]
                    >= prompt[index] + output[index]
                ):
                    active[index] = False
                budget -= prefill + decode
                plan_indices.append(index)
                plan_prefill.append(prefill)
                plan_decode.append(decode)
            trace.append(
                BatchPlanStep(
                    tuple(plan_indices),
                    tuple(plan_prefill),
                    tuple(plan_decode),
                )
            )
        return tuple(trace)
