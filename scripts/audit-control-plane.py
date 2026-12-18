#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_completion.control_plane_audit import classify_control_plane  # noqa: E402
from agent_completion.util import atomic_write_json, utc_now  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--control-plane", type=Path, default=Path.home() / ".codex/routing/orchestrator/control_plane.py")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.input:
        payload = json.loads(args.input.read_text(encoding="utf-8"))
    else:
        result = subprocess.run(
            [sys.executable, str(args.control_plane), "--json", "doctor"],
            text=True,
            capture_output=True,
            timeout=120,
        )
        if result.returncode != 0:
            print(result.stderr, file=sys.stderr)
            return result.returncode or 1
        payload = json.loads(result.stdout)
    report = classify_control_plane(payload)
    report["recorded_at"] = utc_now()
    if args.output:
        atomic_write_json(args.output.expanduser().resolve(), report)
    print(json.dumps({key: value for key, value in report.items() if key != "items"}, indent=2, sort_keys=True))
    return 0 if report["source_ok"] and report["unclassified_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
