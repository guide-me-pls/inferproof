from __future__ import annotations

import hashlib
import unittest
from unittest.mock import patch

from inferproof.chat_template import (
    QWEN3_USER_PREFIX,
    QWEN3_USER_SUFFIX,
    format_user_prompt,
)


class FakeTokenizer:
    def __init__(self, template: str | None = None) -> None:
        self.chat_template = template
        self.apply_calls = 0

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool | None = None,
    ) -> str:
        self.apply_calls += 1
        content = messages[0]["content"]
        return f"<user>{content}</user>"


class ChatTemplateTest(unittest.TestCase):
    def test_digest_guarded_native_path_skips_jinja(self) -> None:
        template = "known-qwen-template"
        tokenizer = FakeTokenizer(template)
        digest = hashlib.sha256(template.encode()).hexdigest()

        with patch(
            "inferproof.chat_template.QWEN3_CHAT_TEMPLATE_SHA256",
            digest,
        ):
            rendered = format_user_prompt(
                tokenizer,
                "hello",
                renderer="native",
            )

        self.assertEqual(rendered, QWEN3_USER_PREFIX + "hello" + QWEN3_USER_SUFFIX)
        self.assertEqual(tokenizer.apply_calls, 0)

    def test_unknown_template_uses_public_fallback(self) -> None:
        tokenizer = FakeTokenizer("unknown-template")
        rendered = format_user_prompt(
            tokenizer,
            "hello",
            renderer="transformers",
        )
        self.assertEqual(rendered, "<user>hello</user>")
        self.assertEqual(tokenizer.apply_calls, 1)

    def test_explicit_native_path_fails_closed(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "not available"):
            format_user_prompt(
                FakeTokenizer("unknown-template"),
                "hello",
                renderer="native",
            )


if __name__ == "__main__":
    unittest.main()
