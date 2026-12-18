#!/usr/bin/env python3
"""Canonical Hermes bridge installed at ~/.hermes/agent-hooks/completion-kernel.py."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

SRC = Path.home() / ".agent-completion" / "runtime" / "src"
sys.path.insert(0, str(SRC))

from agent_completion.adapters.safety import pre_action_guard, record_post_tool  # noqa: E402
from agent_completion.kernel import CompletionKernel  # noqa: E402


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except Exception:
        payload = {}
    payload = payload if isinstance(payload, dict) else {}
    event = str(payload.get("hook_event_name") or "")
    native_session_id = str(payload.get("session_id") or "")
    session_id = os.environ.get("AGENT_COMPLETION_WRAPPER_SESSION_ID") or native_session_id
    if session_id != native_session_id:
        payload = {**payload, "session_id": session_id}
    kernel = CompletionKernel(mode="strict")
    if event == "pre_tool_call":
        print(json.dumps(pre_action_guard(kernel, "hermes", payload) or {}, separators=(",", ":")))
    elif event == "post_tool_call":
        record_post_tool(kernel, "hermes", payload)
        print("{}")
    elif event == "pre_verify" and session_id:
        contract = kernel.status("hermes", session_id)
        if contract:
            decision = kernel.finalize("hermes", session_id, "")
            if not decision.allowed:
                print(json.dumps({"decision": "block", "reason": (
                    "Universal completion contract remains open: "
                    f"requirements={list(decision.missing_requirements)} gates={list(decision.failed_gates)}."
                )}, separators=(",", ":")))
                return 0
        print("{}")
    elif event == "on_session_end" and session_id and kernel.status("hermes", session_id):
        kernel.checkpoint("hermes", session_id, "Hermes session ended before contract integration", [
            "Native session end is an interruption, not completion"
        ])
        print("{}")
    else:
        print("{}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
