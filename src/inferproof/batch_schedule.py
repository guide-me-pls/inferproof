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
        self._config = config
        request_tuple = tuple(requests)
        count = len(request_tuple)
        ids = [request.request_id for request in request_tuple]
        arrival = [request.arrival_step for request in request_tuple]
        priority = [request.priority for request in request_tuple]
        self._prompt_remaining = [
            request.prompt_tokens for request in request_tuple
        ]
        self._decode_remaining = [
            request.output_tokens for request in request_tuple
        ]
        order = tuple(
            sorted(
                range(count),
                key=lambda index: (
                    -priority[index],
                    arrival[index],
                    ids[index],
                ),
            )
        )
        self._order = order
        # Bucket arrival ranks by step; ranks are already ascending inside
        # each bucket because we walk the static order once.
        events_by_step: dict[int, list[int]] = {}
        for rank, index in enumerate(order):
            events_by_step.setdefault(arrival[index], []).append(rank)
        self._arrival_events = tuple(
            (step, tuple(ranks))
            for step, ranks in sorted(events_by_step.items())
        )

    def run(self, steps: int) -> tuple[BatchPlanStep, ...]:
        if steps <= 0:
            raise ValueError("steps must be positive")
        from bisect import insort

        trace = []
        order = self._order
        prompt_remaining = self._prompt_remaining
        decode_remaining = self._decode_remaining
        config = self._config
        max_batch_tokens = config.max_batch_tokens
        max_num_seqs = config.max_num_seqs
        prefill_chunk_tokens = config.prefill_chunk_tokens
        events = self._arrival_events
        event_count = len(events)
        event_pos = 0
        eligible: list[int] = []
        plan_step_cls = BatchPlanStep

        for step in range(steps):
            while event_pos < event_count and events[event_pos][0] <= step:
                for rank in events[event_pos][1]:
                    if decode_remaining[order[rank]] > 0:
                        insort(eligible, rank)
                event_pos += 1

            budget = max_batch_tokens
            plan_indices = []
            plan_prefill = []
            plan_decode = []
            append_index = plan_indices.append
            append_prefill = plan_prefill.append
            append_decode = plan_decode.append
            pos = 0
            eligible_count = len(eligible)
            selected = 0
            while (
                pos < eligible_count
                and selected < max_num_seqs
                and budget > 0
            ):
                index = order[eligible[pos]]
                prefill_left = prompt_remaining[index]
                if prefill_left > 0:
                    prefill_left = min(
                        prefill_left,
                        prefill_chunk_tokens,
                        budget,
                    )
                    prefill = prefill_left
                    prompt_remaining[index] -= prefill
                    append_index(index)
                    append_prefill(prefill)
                    append_decode(0)
                    budget -= prefill
                    pos += 1
                else:
                    left = decode_remaining[index] - 1
                    decode_remaining[index] = left
                    append_index(index)
                    append_prefill(0)
                    append_decode(1)
                    budget -= 1
                    if left == 0:
                        eligible.pop(pos)
                        eligible_count -= 1
                    else:
                        pos += 1
                selected += 1
            trace.append(
                plan_step_cls(
                    tuple(plan_indices),
                    tuple(plan_prefill),
                    tuple(plan_decode),
                )
            )
        return tuple(trace)
