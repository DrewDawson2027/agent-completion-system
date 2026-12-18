#!/usr/bin/env python3
"""Run a constrained harness under an external completion contract.

This wrapper cannot intercept native in-app finalization. It therefore starts a
contract, captures the harness output, and refuses to call the run verified
until a later explicit evidence/finalize step closes the contract.
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_completion.kernel import CompletionKernel  # noqa: E402


def main() -> int:
    if len(sys.argv) == 4 and sys.argv[1] == "--finalize-contract" and sys.argv[3].startswith("--report-file="):
        kernel = CompletionKernel(mode="strict")
        located = kernel.store.load_by_contract_id(sys.argv[2])
        report_path = Path(sys.argv[3].split("=", 1)[1]).expanduser()
        if not located or not report_path.is_file():
            print("invalid contract or report file", file=sys.stderr)
            return 2
        decision = kernel.finalize(located[1], located[2], report_path.read_text(encoding="utf-8"))
        print(json.dumps(decision.to_dict(), sort_keys=True))
        return 0 if decision.allowed else 2
    parser = argparse.ArgumentParser()
    parser.add_argument("harness", choices=("aside", "hermes", "generic"))
    parser.add_argument("prompt")
    parser.add_argument("--session-id", default=None)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    session_id = args.session_id or str(uuid.uuid4())
    kernel = CompletionKernel(mode="strict")
    contract = kernel.start(harness=args.harness, session_id=session_id, prompt=args.prompt)
    if args.command:
        kernel.store.event(contract, "untrusted_command_execution_blocked")
        print(
            "Generic validation wrappers are import/readback-only and do not execute commands. "
            "Use a native guarded harness or an explicit audited raw route.",
            file=sys.stderr,
        )
        return 2
    print(
        f"Contract {contract['contract_id']} remains active. The native {args.harness} output is not verified completion. "
        "Record external evidence and finalize through agent-completion."
    )
    # An open contract is intentionally a non-success process result so shell
    # automation cannot mistake native process completion for verified outcome.
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
