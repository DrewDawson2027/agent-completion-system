#!/usr/bin/env python3
"""Thin trusted Claude Code entrypoint for the deployed completion kernel."""

from __future__ import annotations

import sys
from pathlib import Path


SRC = Path.home() / ".agent-completion" / "runtime" / "src"
sys.path.insert(0, str(SRC))

from agent_completion.hook_cli import main  # noqa: E402


if __name__ == "__main__":
    event = sys.argv[1] if len(sys.argv) > 1 else ""
    raise SystemExit(main(["claude", event]))
