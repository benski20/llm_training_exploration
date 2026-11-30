"""``pgw chat`` for the CPU test provider: the real command, with test-only client options.

The tiny test model is not a release model, so the library's fingerprint pin must be replaced, and the test keeps the
mask stock small (``mask_scheme="plain"`` and small segments, as the SDK's product tests do). The CLI has no flags for
those on purpose; this launcher adds them to every :class:`pgw.OpenAI` the command creates, from
``PGW_TEST_CLIENT_OPTS`` (a JSON object of client options), then runs ``pgw chat`` with the given arguments.

    PGW_TEST_CLIENT_OPTS='{"model_fingerprints": {...}, "mask_scheme": "plain"}' python -m tests.chat.chat_cli_main --no-browser
"""

from __future__ import annotations

import json
import os
from typing import Any


def main() -> None:
    import pgw.sdk.client as client_mod
    from pgw.chat.cli import chat_command

    extra: dict[str, Any] = json.loads(os.environ.get("PGW_TEST_CLIENT_OPTS") or "{}")

    class WithTestOptions(client_mod.OpenAI):
        def __init__(self, *args: Any, **kw: Any) -> None:
            super().__init__(*args, **{**extra, **kw})

    client_mod.OpenAI = WithTestOptions  # type: ignore[misc]
    chat_command(prog_name="pgw chat")


if __name__ == "__main__":
    main()
