from __future__ import annotations

import hashlib
from functools import lru_cache
from typing import Any

QWEN3_CHAT_TEMPLATE_SHA256 = (
    "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8"
)
QWEN3_USER_PREFIX = "<|im_start|>user\n"
QWEN3_USER_SUFFIX = (
    "<|im_end|>\n"
    "<|im_start|>assistant\n"
    "<think>\n\n</think>\n\n"
)


def _chat_template_string(tokenizer: Any) -> str | None:
    template = getattr(tokenizer, "chat_template", None)
    if isinstance(template, str) and template:
        return template
    if isinstance(template, dict):
        selected = template.get("default")
        if isinstance(selected, str) and selected:
            return selected
    return None


def _template_sha256(template: str) -> str:
    return hashlib.sha256(template.encode("utf-8")).hexdigest()


@lru_cache(maxsize=8)
def _compiled_template(template: str) -> Any:
    from transformers.utils.chat_template_utils import _compile_jinja_template

    return _compile_jinja_template(template)


def _render_with_transformers(
    tokenizer: Any,
    prompt: str,
    *,
    enable_thinking: bool,
) -> str:
    messages = [{"role": "user", "content": prompt}]
    try:
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        )
    except TypeError:
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        )


def _render_with_compiled_template(
    template: str,
    prompt: str,
    *,
    enable_thinking: bool,
) -> str:
    compiled = _compiled_template(template)
    return str(
        compiled.render(
            messages=[{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    )


def format_user_prompt(
    tokenizer: Any,
    prompt: str,
    *,
    renderer: str = "optimized",
    enable_thinking: bool = False,
) -> str:
    """Render a single-user-message prompt without changing its bytes.

    ``optimized`` uses a digest-guarded native Qwen3 path, then falls back to a
    cached compiled Jinja template, then to Transformers' public API.
    """

    if renderer not in {"optimized", "native", "compiled", "transformers"}:
        raise ValueError(f"unknown chat-template renderer: {renderer}")
    template = _chat_template_string(tokenizer)
    native_supported = (
        template is not None
        and _template_sha256(template) == QWEN3_CHAT_TEMPLATE_SHA256
        and not enable_thinking
    )
    if renderer in {"optimized", "native"} and native_supported:
        return QWEN3_USER_PREFIX + prompt + QWEN3_USER_SUFFIX
    if renderer == "native":
        raise RuntimeError("native chat-template path is not available")
    if renderer in {"optimized", "compiled"} and template is not None:
        try:
            return _render_with_compiled_template(
                template,
                prompt,
                enable_thinking=enable_thinking,
            )
        except (ImportError, RuntimeError, TypeError, ValueError):
            if renderer == "compiled":
                raise
    return _render_with_transformers(
        tokenizer,
        prompt,
        enable_thinking=enable_thinking,
    )
