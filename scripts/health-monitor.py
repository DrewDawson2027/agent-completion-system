#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_completion.control_plane_audit import run_control_plane_doctor  # noqa: E402
from agent_completion.health import (  # noqa: E402
    capture_paths,
    compare_paths,
    exact_symlink_target_findings,
    managed_binary_findings,
    managed_binary_identity,
)
from agent_completion.kernel import CompletionKernel  # noqa: E402
from agent_completion.util import atomic_write_json, utc_now  # noqa: E402


HOME = Path.home()
CODEX_BINARY = HOME / ".local/bin/codex"
# Codex ships as a self-updating standalone release tree: the launcher points at
# a `current` indirection and the vendor repoints it on every upgrade. The
# release root is the invariant this runtime owns; the release directory is not.
MANAGED_BINARIES = {
    "codex": {"launcher": CODEX_BINARY, "managed_root": HOME / ".codex/packages/standalone"},
}
# Backlog policy: a bounded, fail-closed gauge. Crossing the six-hour reconciler
# window makes a contract *eligible* and is reported as telemetry only - a gate
# that reds under ordinary agent activity trains its reader to ignore it. The
# gate fails only when the backlog is genuinely out of hand: more than
# BACKLOG_COUNT_LIMIT eligible contracts, or an eligible contract older than
# BACKLOG_MAX_AGE_HOURS. Eligibility is whatever the reconciler says it is, so
# protected pending-external contracts are excluded by construction.
BACKLOG_STALE_AFTER_HOURS = 6.0
BACKLOG_COUNT_LIMIT = 10
BACKLOG_MAX_AGE_HOURS = 24.0
# Growth allowance scales with the reviewed baseline instead of staying flat, so
# a large reviewed queue is not failed by proportionally ordinary movement.
ACTIVE_GROWTH_FRACTION = 0.25
FILES = sorted(
    {
        *ROOT.glob("src/agent_completion/**/*.py"),
        *ROOT.glob("src/agent_completion/task_packs/*.json"),
        *ROOT.glob("schemas/*.json"),
        *ROOT.glob("task-packs/*.json"),
        *(path for path in ROOT.glob("scripts/*") if path.is_file()),
        *(path for path in ROOT.glob("runtime/**/*") if path.is_file()),
        HOME / ".codex/hooks/agent_completion_hook.py",
        HOME / ".codex/hooks/tool_route_prompt.py",
        HOME / ".codex/hooks/tool_route_stop.py",
        HOME / ".claude/hooks/agent-completion-hook.py",
        HOME / ".hermes/agent-hooks/completion-kernel.py",
    },
    key=str,
)
SYMLINKS = [
    HOME / ".local/bin/aside",
    HOME / ".local/bin/aside-raw",
    HOME / ".local/bin/aside-verified",
    HOME / ".local/bin/hermes",
    HOME / ".local/bin/hermes-raw",
    HOME / ".local/bin/hermes-verified",
]
EXACT_SYMLINK_TARGETS = {
    HOME / ".local/bin/aside": ROOT / "scripts/aside-route",
    HOME / ".local/bin/aside-raw": ROOT / "scripts/aside-raw",
    HOME / ".local/bin/aside-verified": ROOT / "scripts/aside-verified",
    HOME / ".local/bin/hermes": ROOT / "scripts/hermes-route",
    HOME / ".local/bin/hermes-raw": ROOT / "scripts/hermes-raw",
    HOME / ".local/bin/hermes-verified": ROOT / "scripts/hermes-verified",
}


def _run(argv: list[str], timeout: int = 120) -> tuple[int, str, str]:
    try:
        result = subprocess.run(argv, text=True, capture_output=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as exc:
        return 127, "", type(exc).__name__
    return result.returncode, result.stdout, result.stderr


def _command_evidence(name: str, argv: list[str], *, timeout: int = 120) -> dict[str, Any]:
    code, stdout, stderr = _run(argv, timeout)
    return {
        "name": name,
        "ok": code == 0,
        "returncode": code,
        "stdout_sha256": hashlib.sha256(stdout.encode()).hexdigest(),
        "stderr_sha256": hashlib.sha256(stderr.encode()).hexdigest(),
    }


def _version(command: list[str]) -> str | None:
    code, stdout, stderr = _run(command, 30)
    if code != 0:
        return None
    first = next((line.strip() for line in (stdout + "\n" + stderr).splitlines() if line.strip()), "")
    return first[:200] or None


def _binary_identity(command: list[str], *, managed_root: Path) -> dict[str, Any]:
    executable = Path(command[0]).expanduser()
    return managed_binary_identity(
        executable,
        managed_root=managed_root,
        version=_version([str(executable), *command[1:]]),
    )


def _managed_binary_identities() -> dict[str, dict[str, Any]]:
    return {
        name: _binary_identity(
            [str(contract["launcher"]), "--version"], managed_root=contract["managed_root"]
        )
        for name, contract in sorted(MANAGED_BINARIES.items())
    }


def composite_hook_runtime_findings(paths: list[Path]) -> list[dict[str, str]]:
    expected = 'COMPLETION_SRC = HOME / ".agent-completion" / "runtime" / "src"'
    launcher_pattern = re.compile(
        r'IMPLEMENTATION\s*=\s*Path\(__file__\)\.with_name\("(tool_route_(?:prompt|stop)_impl\.py)"\)'
    )
    findings: list[dict[str, str]] = []
    for path in paths:
        try:
            source = path.read_text(encoding="utf-8")
        except OSError:
            findings.append({"code": "codex_composite_hook_missing", "path": str(path)})
            continue
        match = launcher_pattern.search(source)
        if expected not in source and match:
            implementation = path.with_name(match.group(1))
            try:
                source = implementation.read_text(encoding="utf-8")
            except OSError:
                findings.append({"code": "codex_composite_hook_missing", "path": str(implementation)})
                continue
        if expected not in source:
            findings.append({"code": "codex_composite_hook_wrong_runtime", "path": str(path)})
    return findings


def capture_baseline() -> dict[str, Any]:
    kernel = CompletionKernel(mode="strict")
    audit = kernel.contract_audit()
    paths = capture_paths(FILES, SYMLINKS)
    return {
        "schema_version": 2,
        "captured_at": utc_now(),
        **paths,
        "versions": {"codex": _version([str(CODEX_BINARY), "--version"])},
        "binary_identities": _managed_binary_identities(),
        "contract_queue": {
            "active_baseline": audit["active_contracts"],
            "active_growth_alert": 10,
            "needs_repair_baseline": audit["dispositions"].get("needs_repair", 0),
        },
        "known_codex_warning_ids": ["state.rollout_db_parity"],
    }


def run_monitor(baseline: dict[str, Any], quick: bool) -> dict[str, Any]:
    findings = compare_paths(baseline)
    for finding in exact_symlink_target_findings(EXACT_SYMLINK_TARGETS):
        if finding not in findings:
            findings.append(finding)
    findings.extend(
        composite_hook_runtime_findings(
            [HOME / ".codex/hooks/tool_route_prompt.py", HOME / ".codex/hooks/tool_route_stop.py"]
        )
    )
    binary_identities = _managed_binary_identities()
    versions = {
        **{name: identity["version"] for name, identity in binary_identities.items()},
        "aside": _version([str(HOME / ".local/bin/aside-raw"), "--version"]),
        "hermes": _version([str(HOME / ".local/bin/hermes-raw"), "--version"]),
    }
    # A vendor upgrade of a managed binary is recorded, not failed: its identity is
    # enforced by managed_binary_findings, which does not move with the release.
    version_changes = [
        {"name": name, "baseline": expected, "current": versions.get(name)}
        for name, expected in sorted(baseline.get("versions", {}).items())
        if versions.get(name) != expected
    ]
    findings.extend(
        {"code": "version_drift", "path": change["name"]}
        for change in version_changes
        if change["name"] not in MANAGED_BINARIES
    )
    for name in sorted(MANAGED_BINARIES):
        expected = baseline.get("binary_identities", {}).get(name)
        if expected is None:
            # A baseline may not silently retire a source-owned binary contract.
            findings.append({"code": "binary_identity_missing_baseline", "path": name})
            continue
        findings.extend(managed_binary_findings(name, expected, binary_identities.get(name)))

    kernel = CompletionKernel(mode="strict")
    kernel_doctor = kernel.doctor()
    audit = kernel.contract_audit()
    inactive = kernel.reconcile_inactive_contracts(
        stale_after_hours=BACKLOG_STALE_AFTER_HOURS, apply=False
    )
    queue = baseline.get("contract_queue", {})
    active_baseline = int(queue.get("active_baseline", 0))
    growth_allowance = max(
        float(queue.get("active_growth_alert", 10)), ACTIVE_GROWTH_FRACTION * active_baseline
    )
    if audit["active_contracts"] - active_baseline > growth_allowance:
        findings.append({"code": "active_contract_growth", "path": "completion_queue"})
    # Repair debt is not gauged: any increase above the reviewed baseline fails.
    if audit["dispositions"].get("needs_repair", 0) > int(queue.get("needs_repair_baseline", 0)):
        findings.append({"code": "needs_repair_growth", "path": "completion_queue"})
    backlog_count = int(inactive.get("candidate_count", 0) or 0)
    backlog_max_age = inactive.get("max_candidate_age_hours")
    if backlog_count > BACKLOG_COUNT_LIMIT:
        findings.append({"code": "stale_contract_backlog", "path": "completion_queue"})
    if backlog_max_age is not None and float(backlog_max_age) > BACKLOG_MAX_AGE_HOURS:
        findings.append({"code": "stale_contract_age", "path": "completion_queue"})
    if not kernel_doctor.get("ok"):
        findings.append({"code": "kernel_doctor_failed", "path": "completion_kernel"})

    commands = [
        _command_evidence("aside_wrapper", [str(HOME / ".local/bin/aside-verified"), "--self-test"]),
        _command_evidence("hermes_wrapper", [str(HOME / ".local/bin/hermes-verified"), "--self-test"]),
        _command_evidence("hermes_hooks", [str(HOME / ".local/bin/hermes-raw"), "hooks", "doctor"]),
        _command_evidence(
            "codex_hook_import", [str(HOME / ".codex/hooks/agent_completion_hook.py"), "UserPromptSubmit"]
        ),
        _command_evidence(
            "claude_hook_import", [str(HOME / ".claude/hooks/agent-completion-hook.py"), "SessionEnd"]
        ),
        _command_evidence(
            "hermes_hook_import", [str(HOME / ".hermes/agent-hooks/completion-kernel.py")]
        ),
    ]
    raw_audit = HOME / ".agent-completion/bypass-events.jsonl"
    if raw_audit.exists() and raw_audit.stat().st_mode & 0o777 != 0o600:
        findings.append({"code": "raw_audit_permissions", "path": str(raw_audit)})
    control_summary = run_control_plane_doctor(
        home=HOME,
        interpreter=Path(sys.executable),
        timeout=120,
    )
    if not control_summary.get("source_ok") or control_summary.get("unclassified_count"):
        findings.append({"code": "control_plane_audit_failed", "path": "control_plane"})

    codex_summary: dict[str, Any] = {"status": "skipped"}
    if not quick:
        commands.append(_command_evidence("drew_doctor", ["codex-doctor"], timeout=180))
        code, stdout, _stderr = _run([str(CODEX_BINARY), "doctor", "--json"], 180)
        if code == 0:
            try:
                payload = json.loads(stdout)
                warnings = sorted(
                    check_id for check_id, check in payload.get("checks", {}).items()
                    if check.get("status") != "ok"
                )
                expected = sorted(baseline.get("known_codex_warning_ids", []))
                codex_summary = {"status": payload.get("overallStatus"), "warning_ids": warnings}
                if warnings != expected:
                    findings.append({"code": "codex_doctor_drift", "path": "codex_doctor"})
            except json.JSONDecodeError:
                findings.append({"code": "codex_doctor_invalid_json", "path": "codex_doctor"})
        else:
            findings.append({"code": "codex_doctor_failed", "path": "codex_doctor"})
        commands.append(
            _command_evidence(
                "gitleaks",
                ["gitleaks", "dir", "--no-banner", str(ROOT), "--exit-code", "1", "--redact"],
                timeout=180,
            )
        )
    findings.extend(
        {"code": "command_failed", "path": item["name"]} for item in commands if not item["ok"]
    )
    return {
        "schema_version": 2,
        "recorded_at": utc_now(),
        "ok": not findings,
        "quick": quick,
        "findings": findings,
        "versions": versions,
        "version_changes": version_changes,
        "binary_identities": binary_identities,
        "kernel": {
            "doctor_ok": kernel_doctor.get("ok"),
            "active_contracts": audit["active_contracts"],
            "dispositions": audit["dispositions"],
            "inactive_candidates": inactive.get("candidate_count", 0),
            # Aggregates and policy limits only: no contract identity or content.
            "backlog": {
                "eligible_count": backlog_count,
                "eligible_max_age_hours": backlog_max_age,
                "stale_after_hours": BACKLOG_STALE_AFTER_HOURS,
                "count_limit": BACKLOG_COUNT_LIMIT,
                "max_age_limit_hours": BACKLOG_MAX_AGE_HOURS,
            },
        },
        "control_plane": {
            "source_ok": control_summary.get("source_ok"),
            "observation_count": control_summary.get("observation_count"),
            "unclassified_count": control_summary.get("unclassified_count"),
            "ready_for_visible_task_routing": control_summary.get("ready_for_visible_task_routing"),
            "execution": control_summary.get("execution"),
        },
        "codex_doctor": codex_summary,
        "commands": commands,
        "raw_command_output_persisted": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, default=ROOT / "docs/RUNTIME_BASELINE.json")
    parser.add_argument("--output", type=Path, default=HOME / ".agent-completion/health/latest.json")
    parser.add_argument("--capture-baseline", action="store_true")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    baseline_path = args.baseline.expanduser().resolve()
    if args.capture_baseline:
        baseline = capture_baseline()
        atomic_write_json(baseline_path, baseline)
        print(json.dumps({"captured": str(baseline_path), "files": len(baseline["files"])}, sort_keys=True))
        return 0
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    report = run_monitor(baseline, args.quick)
    atomic_write_json(args.output.expanduser().resolve(), report)
    print(json.dumps({key: value for key, value in report.items() if key != "commands"}, indent=2, sort_keys=True))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
