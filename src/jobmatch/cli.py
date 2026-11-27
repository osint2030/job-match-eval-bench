"""Shared entry-point wrapper for the long-running scripts."""

from __future__ import annotations

import sys
from collections.abc import Callable

from jobmatch.llm import QuotaExceededError

QUOTA_EXIT_CODE = 2


def run_cli(main: Callable[[], int | None]) -> None:
    """Run `main` and exit with its return code; turn a quota stop into a clear message.

    Everything fetched so far is in the LLM cache, so re-running the same command after the quota
    resets (or after switching model/key) continues where it stopped.
    """
    try:
        sys.exit(main() or 0)
    except QuotaExceededError as e:
        print(f"\nstopped: {e}\nRe-run the same command later; cached work is kept.", file=sys.stderr)
        sys.exit(QUOTA_EXIT_CODE)
