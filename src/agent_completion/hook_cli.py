from __future__ import annotations

import argparse
import json
import sys

from .adapters.claude import handle as handle_claude
from .adapters.codex import stop_hook as codex_stop_hook
from .adapters.codex import user_prompt_hook as codex_user_prompt_hook
from .adapters.safety import pre_action_guard, record_post_tool
from .kernel import CompletionKernel


def read_payload() -> dict:
    try:
        value = json.load(sys.stdin)
    except Exception:
        return {}
    return value if isinstance(value, dict) else {}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("harness", choices=("codex", "claude"))
    parser.add_argument("event")
    args = parser.parse_args(argv)
    payload = read_payload()
    if args.harness == "codex":
        if args.event == "UserPromptSubmit":
            print(json.dumps(codex_user_prompt_hook(payload), separators=(",", ":")))
            return 0
        if args.event == "Stop":
            response, _detail = codex_stop_hook(payload)
            print(json.dumps(response, separators=(",", ":")))
            return 0
        if args.event == "PreToolUse":
            response = pre_action_guard(
                CompletionKernel(mode="strict"), "codex", payload
            )
            if response:
                print(json.dumps(response, separators=(",", ":")))
            return 0
        if args.event == "PostToolUse":
            record_post_tool(
                CompletionKernel(mode="strict"), "codex", payload
            )
            return 0
        return 0
    if args.event == "PreToolUse":
        response = pre_action_guard(
            CompletionKernel(mode="strict"), "claude", payload
        )
        if response:
            print(json.dumps(response, separators=(",", ":")))
        return 0
    if args.event == "PostToolUse":
        record_post_tool(
            CompletionKernel(mode="strict"), "claude", payload
        )
        return 0
    code, output = handle_claude(args.event, payload)
    if output:
        # Claude Code only surfaces a blocking hook's stderr as the reason.
        # Sending a non-zero result to stdout hides the explanation and causes
        # opaque retry loops, while successful hook context belongs on stdout.
        print(output, file=sys.stderr if code else sys.stdout)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
