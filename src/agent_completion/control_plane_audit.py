from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Optional


DISPOSITIONS = {
    "stale_allocator_assignment": ("allocator_registry", "verified_missing_path_preserve_registry"),
    "historical_allocator_assignment": ("allocator_registry", "preserve_historical_assignment"),
    "invalid_allocator_registry_record": ("allocator_registry", "invalid_record_preserve_for_repair"),
    "dirty_owned_work": ("ledger_owner", "preserve_owned_dirty_work"),
    "dirty_untracked_worktree": ("drew_preserved", "preserve_dirty_pending_integration_decision"),
    "untracked_clean_worktree": ("drew_preserved", "preserve_clean_pending_prune_approval"),
    "unregistered_physical_dirty_worktree": ("drew_preserved", "preserve_dirty_pending_registration"),
    "unregistered_physical_clean_worktree": ("drew_preserved", "preserve_clean_pending_registration_or_prune"),
    "unregistered_physical_worktree_error": ("drew_preserved", "preserve_broken_link_pending_manual_recovery"),
    "unregistered_physical_worktree": ("drew_preserved", "quarantine_pending_task_specific_preflight"),
    "parked_worktree_quarantined": ("drew_preserved", "preserve_explicit_worktree_quarantine"),
}


def _hash(value: Any) -> str:
    return hashlib.sha256(str(value or "").encode("utf-8", errors="replace")).hexdigest()


def classify_control_plane(payload: dict[str, Any]) -> dict[str, Any]:
    observations = payload.get("observations")
    if not isinstance(observations, list):
        raise ValueError("control-plane payload must contain observations")
    items: list[dict[str, Any]] = []
    codes: Counter[str] = Counter()
    dispositions: Counter[str] = Counter()
    unclassified = 0
    for observation in observations:
        if not isinstance(observation, dict):
            code = "invalid_observation"
            owner, disposition = "unclassified", "unclassified"
        else:
            code = str(observation.get("code") or "missing_code")
            owner, disposition = DISPOSITIONS.get(code, ("unclassified", "unclassified"))
        if disposition == "unclassified":
            unclassified += 1
        codes[code] += 1
        dispositions[disposition] += 1
        changed_paths = observation.get("paths", []) if isinstance(observation, dict) else []
        items.append(
            {
                "observation_id": _hash(f"{code}:{observation.get('path') if isinstance(observation, dict) else observation}")[:20],
                "code": code,
                "owner": owner,
                "disposition": disposition,
                "path_sha256": _hash(observation.get("path")) if isinstance(observation, dict) else None,
                "changed_path_count": len(changed_paths) if isinstance(changed_paths, list) else None,
                "changed_paths_sha256": _hash("\n".join(sorted(map(str, changed_paths)))) if isinstance(changed_paths, list) else None,
                "error_sha256": _hash(observation.get("error")) if isinstance(observation, dict) and observation.get("error") else None,
            }
        )
    return {
        "schema_version": 1,
        "source_ok": bool(payload.get("ok")),
        "ready_for_supported_task_routing": bool(payload.get("ready_for_supported_task_routing")),
        "ready_for_visible_task_routing": bool(payload.get("ready_for_visible_task_routing")),
        "observation_count": len(items),
        "unclassified_count": unclassified,
        "codes": dict(sorted(codes.items())),
        "dispositions": dict(sorted(dispositions.items())),
        "items": items,
        "raw_paths_persisted": False,
        "mutation_performed": False,
    }


def _execution_evidence(
    *,
    interpreter: Path,
    script: Path,
    environment: dict[str, str],
) -> dict[str, Any]:
    argv = [str(interpreter), str(script), "--json", "doctor"]
    return {
        "schema_version": 1,
        "interpreter_exists": interpreter.is_file(),
        "interpreter_path_sha256": _hash(interpreter),
        "script_exists": script.is_file(),
        "script_path_sha256": _hash(script),
        "argv_sha256": _hash(json.dumps(argv, separators=(",", ":"))),
        "environment_sha256": _hash(json.dumps(environment, sort_keys=True, separators=(",", ":"))),
        "returncode": None,
        "stdout_bytes": 0,
        "stdout_sha256": hashlib.sha256(b"").hexdigest(),
        "stderr_bytes": 0,
        "stderr_sha256": hashlib.sha256(b"").hexdigest(),
        "failure_stage": None,
        "error_class": None,
        "raw_output_persisted": False,
    }


def run_control_plane_doctor(
    *,
    home: Path,
    interpreter: Optional[Path] = None,
    timeout: int = 120,
) -> dict[str, Any]:
    """Run the canonical doctor with deterministic, privacy-safe evidence."""
    resolved_home = home.expanduser().resolve()
    resolved_interpreter = (interpreter or Path(sys.executable)).expanduser().resolve()
    script = (resolved_home / ".codex/routing/orchestrator/control_plane.py").resolve()
    environment = {
        "HOME": str(resolved_home),
        "PATH": os.pathsep.join(
            [
                str(resolved_home / ".agent-completion/runtime/scripts"),
                str(resolved_home / ".local/bin"),
                "/opt/homebrew/bin",
                "/usr/bin",
                "/bin",
            ]
        ),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
    }
    argv = [str(resolved_interpreter), str(script), "--json", "doctor"]
    execution = _execution_evidence(
        interpreter=resolved_interpreter,
        script=script,
        environment=environment,
    )
    empty = {
        "schema_version": 1,
        "source_ok": False,
        "ready_for_supported_task_routing": False,
        "ready_for_visible_task_routing": False,
        "observation_count": None,
        "unclassified_count": None,
        "codes": {},
        "dispositions": {},
        "items": [],
        "raw_paths_persisted": False,
        "mutation_performed": False,
        "execution": execution,
    }
    if not resolved_interpreter.is_file() or not script.is_file():
        execution["failure_stage"] = "resolution"
        return empty
    try:
        completed = subprocess.run(
            argv,
            text=True,
            capture_output=True,
            timeout=timeout,
            env=environment,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        execution["failure_stage"] = "execution"
        execution["error_class"] = type(exc).__name__
        return empty
    stdout = completed.stdout or ""
    stderr = completed.stderr or ""
    execution.update(
        {
            "returncode": completed.returncode,
            "stdout_bytes": len(stdout.encode()),
            "stdout_sha256": hashlib.sha256(stdout.encode()).hexdigest(),
            "stderr_bytes": len(stderr.encode()),
            "stderr_sha256": hashlib.sha256(stderr.encode()).hexdigest(),
        }
    )
    if completed.returncode != 0:
        execution["failure_stage"] = "process_exit"
        return empty
    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError:
        execution["failure_stage"] = "invalid_json"
        return empty
    try:
        report = classify_control_plane(payload)
    except ValueError:
        execution["failure_stage"] = "classification"
        return empty
    report["execution"] = execution
    return report
