from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "0.1"


class WorkloadError(ValueError):
    pass


@dataclass(frozen=True)
class RequestSpec:
    request_id: str
    prompt: str
    max_new_tokens: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.request_id,
            "prompt": self.prompt,
            "max_new_tokens": self.max_new_tokens,
            "metadata": self.metadata,
        }


@dataclass(frozen=True)
class Workload:
    name: str
    model: str
    seed: int
    requests: tuple[RequestSpec, ...]
    shared_prefix: str = ""
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise WorkloadError(
                f"unsupported workload schema {self.schema_version!r}; "
                f"expected {SCHEMA_VERSION!r}"
            )
        if not self.name.strip():
            raise WorkloadError("workload name cannot be empty")
        if not self.model.strip():
            raise WorkloadError("workload model cannot be empty")
        if not self.requests:
            raise WorkloadError("workload must contain at least one request")

        request_ids: set[str] = set()
        for request in self.requests:
            if not request.request_id.strip():
                raise WorkloadError("request id cannot be empty")
            if request.request_id in request_ids:
                raise WorkloadError(f"duplicate request id: {request.request_id}")
            if request.max_new_tokens <= 0:
                raise WorkloadError(
                    f"request {request.request_id!r} must generate at least one token"
                )
            request_ids.add(request.request_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "model": self.model,
            "seed": self.seed,
            "shared_prefix": self.shared_prefix,
            "requests": [request.to_dict() for request in self.requests],
        }

    def prompt_for(self, request: RequestSpec) -> str:
        if not self.shared_prefix:
            return request.prompt
        return f"{self.shared_prefix}\n\n{request.prompt}"


def load_workload(path: str | Path) -> Workload:
    workload_path = Path(path)
    try:
        document = json.loads(workload_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise WorkloadError(f"cannot read workload {workload_path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise WorkloadError(f"invalid JSON in {workload_path}: {exc}") from exc
    return workload_from_dict(document)


def workload_from_dict(document: dict[str, Any]) -> Workload:
    if not isinstance(document, dict):
        raise WorkloadError("workload root must be an object")

    raw_requests = document.get("requests")
    if not isinstance(raw_requests, list):
        raise WorkloadError("workload.requests must be an array")

    requests: list[RequestSpec] = []
    for index, raw_request in enumerate(raw_requests):
        if not isinstance(raw_request, dict):
            raise WorkloadError(f"requests[{index}] must be an object")
        try:
            request = RequestSpec(
                request_id=str(raw_request["id"]),
                prompt=str(raw_request["prompt"]),
                max_new_tokens=int(raw_request["max_new_tokens"]),
                metadata=dict(raw_request.get("metadata", {})),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise WorkloadError(f"invalid requests[{index}]: {exc}") from exc
        requests.append(request)

    try:
        return Workload(
            schema_version=str(document.get("schema_version", SCHEMA_VERSION)),
            name=str(document["name"]),
            model=str(document["model"]),
            seed=int(document.get("seed", 0)),
            requests=tuple(requests),
            shared_prefix=str(document.get("shared_prefix", "")),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise WorkloadError(f"invalid workload: {exc}") from exc

