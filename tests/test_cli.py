from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from inferproof.cli import _resolve_api_key


class CLITest(unittest.TestCase):
    def test_prefers_explicit_api_key(self) -> None:
        with patch.dict(os.environ, {"INFERPROOF_API_KEY": "from-env"}):
            self.assertEqual(_resolve_api_key("explicit"), "explicit")

    def test_uses_api_key_environment_variable(self) -> None:
        with patch.dict(os.environ, {"INFERPROOF_API_KEY": "from-env"}):
            self.assertEqual(_resolve_api_key(None), "from-env")

    def test_returns_none_without_api_key(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(_resolve_api_key(None))


if __name__ == "__main__":
    unittest.main()
