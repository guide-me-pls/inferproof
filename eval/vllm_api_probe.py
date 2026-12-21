"""Print the vLLM API surface InferProof depends on.

This probe imports only; it does not load a model or touch the GPU. Run it after
upgrading vLLM to see which timing and cache-accounting hooks are available.
"""

from __future__ import annotations

import inspect


def main() -> int:
    import vllm

    print("version", getattr(vllm, "__version__", "unknown"))
    for name in ("LLM", "LLMEngine", "AsyncLLM", "EngineArgs", "AsyncEngineArgs"):
        print(f"has_{name}", hasattr(vllm, name))

    llm = vllm.LLM
    print("LLM.generate", inspect.signature(llm.generate))

    engine = getattr(vllm, "LLMEngine", None)
    if engine is not None:
        print("LLMEngine.add_request", inspect.signature(engine.add_request))
        print("LLMEngine.step", inspect.signature(engine.step))

    async_llm = getattr(vllm, "AsyncLLM", None)
    if async_llm is not None:
        print("AsyncLLM.generate", inspect.signature(async_llm.generate))
        print(
            "AsyncLLM.from_engine_args",
            inspect.signature(async_llm.from_engine_args),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
