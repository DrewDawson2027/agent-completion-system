#!/usr/bin/env python3
"""Trusted entrypoint for the installed completion ledger CLI."""

from __future__ import annotations

import sys
from pathlib import Path


SRC = Path.home() / ".agent-completion" / "runtime" / "src"
sys.path.insert(0, str(SRC))

from agent_completion.cli import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
