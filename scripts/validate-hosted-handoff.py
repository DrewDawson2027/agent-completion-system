#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_completion.kernel import CompletionKernel  # noqa: E402
from agent_completion.manifest import ManifestError, load_manifest, run_assertions, write_evidence  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--response-file", type=Path, required=True)
    args = parser.parse_args()
    try:
        manifest = load_manifest(args.manifest.expanduser().resolve(), "hosted_chat")
    except (ManifestError, json.JSONDecodeError) as exc:
        print(f"invalid hosted-chat handoff: {exc}", file=sys.stderr)
        return 2
    response = args.response_file.expanduser().resolve()
    if not response.is_file():
        print(f"response file does not exist: {response}", file=sys.stderr)
        return 2
    kernel = CompletionKernel(mode="strict")
    session_id = str(uuid.uuid4())
    contract = kernel.start(harness="hosted_chat", session_id=session_id, prompt=manifest["prompt"])
    kernel.store.event(
        contract,
        "hosted_response_imported",
        response_sha256=hashlib.sha256(response.read_bytes()).hexdigest(),
        raw_response_logged=False,
    )
    results = run_assertions(manifest)
    evidence = write_evidence(kernel.store.root, contract["contract_id"], manifest, results)
    passed = all(item["passed"] for item in results if item["required"])
    kernel.store.event(contract, "hosted_handoff_validated", passed=passed, assertion_count=len(results))
    print(json.dumps({
        "contract_id": contract["contract_id"],
        "assertions_passed": passed,
        "evidence": f"file:{evidence}",
        "remote_interface": "advisory_only",
        "contract_closed": False,
    }, indent=2, sort_keys=True))
    # Imported output is evidence only. It cannot close its own parent contract.
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
