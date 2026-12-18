from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def capture_paths(files: list[Path], symlinks: list[Path]) -> dict[str, Any]:
    symlink_state: dict[str, dict[str, Any]] = {}
    for path in symlinks:
        resolved = path.resolve() if path.exists() else None
        resolved_is_file = bool(resolved and resolved.is_file())
        symlink_state[str(path)] = {
            "is_symlink": path.is_symlink(),
            "target": os.readlink(path) if path.is_symlink() else None,
            "resolved": str(resolved) if resolved else None,
            "resolved_is_file": resolved_is_file,
            "resolved_sha256": sha256_file(resolved) if resolved_is_file and resolved else None,
        }
    return {
        "files": {
            str(path): {"exists": path.is_file(), "sha256": sha256_file(path) if path.is_file() else None}
            for path in files
        },
        "symlinks": symlink_state,
    }


def compare_paths(baseline: dict[str, Any]) -> list[dict[str, str]]:
    findings: list[dict[str, str]] = []
    for raw_path, expected in baseline.get("files", {}).items():
        path = Path(raw_path)
        if not expected.get("exists") and not path.exists():
            continue
        if not path.is_file():
            findings.append({"code": "missing_file", "path": raw_path})
        elif sha256_file(path) != expected.get("sha256"):
            findings.append({"code": "file_hash_drift", "path": raw_path})
    for raw_path, expected in baseline.get("symlinks", {}).items():
        path = Path(raw_path)
        if not expected.get("is_symlink") and not path.exists():
            continue
        if not path.is_symlink():
            findings.append({"code": "missing_symlink", "path": raw_path})
        elif os.readlink(path) != expected.get("target"):
            findings.append({"code": "symlink_target_drift", "path": raw_path})
        elif str(path.resolve()) != expected.get("resolved"):
            findings.append({"code": "symlink_resolution_drift", "path": raw_path})
        elif expected.get("resolved_is_file") and (
            not path.resolve().is_file()
            or sha256_file(path.resolve()) != expected.get("resolved_sha256")
        ):
            findings.append({"code": "symlink_resolved_hash_drift", "path": raw_path})
    return findings


def managed_binary_identity(
    launcher: Path, *, managed_root: Path, version: str | None
) -> dict[str, Any]:
    """Split a vendor-managed launcher into stable and version-scoped identity.

    A self-updating vendor binary moves its fully resolved path on every release,
    so that path cannot be an integrity invariant. What this runtime does own is
    the launcher symlink, the indirection it points at, and the release root the
    binary must stay inside. Those are recorded as the stable identity; the
    resolved release path and reported version are recorded as observations.
    """
    launcher = launcher.expanduser()
    managed_root = managed_root.expanduser()
    try:
        resolved = launcher.resolve(strict=True)
        exists = True
    except OSError:
        resolved = launcher.resolve(strict=False)
        exists = launcher.exists()
    root = managed_root.resolve(strict=False)
    try:
        within_managed_root = resolved == root or root in resolved.parents
    except OSError:
        within_managed_root = False
    return {
        "launcher": str(launcher),
        "link_target": os.readlink(launcher) if launcher.is_symlink() else None,
        "managed_root": str(managed_root),
        "within_managed_root": within_managed_root,
        "exists": exists,
        "path": str(resolved),
        "version": version,
    }


def managed_binary_findings(
    name: str, expected: Any, actual: Any
) -> list[dict[str, str]]:
    """Report drift in the parts of a managed binary identity that must not move.

    A vendor upgrade changes ``path`` and ``version`` while keeping ``link_target``
    and ``within_managed_root`` fixed, and is not a finding. A relinked launcher, a
    binary that escapes the managed release root, a missing launcher, or a binary
    that no longer reports a version are all real drift.
    """
    if not isinstance(expected, dict) or not isinstance(actual, dict):
        return [{"code": "binary_identity_invalid", "path": name}]
    if not actual.get("exists"):
        return [{"code": "binary_missing", "path": name}]
    findings: list[dict[str, str]] = []
    expected_link = expected.get("link_target")
    if "link_target" in expected:
        if actual.get("link_target") != expected_link:
            findings.append({"code": "binary_path_drift", "path": name})
    elif expected.get("path") and not actual.get("within_managed_root"):
        # Legacy baselines recorded only the version-scoped path, so the stable
        # link identity cannot be recovered from them. Containment is the only
        # invariant that survives, and it is still enforced.
        findings.append({"code": "binary_path_drift", "path": name})
    if not actual.get("within_managed_root"):
        findings.append({"code": "binary_escaped_managed_root", "path": name})
    if actual.get("version") is None:
        findings.append({"code": "binary_version_unreadable", "path": name})
    return findings


def exact_symlink_target_findings(expected_targets: dict[Path, Path]) -> list[dict[str, str]]:
    """Enforce source-owned link identity independently of a captured baseline."""
    findings: list[dict[str, str]] = []
    for path, expected_target in expected_targets.items():
        if not path.is_symlink():
            findings.append({"code": "missing_symlink", "path": str(path)})
            continue
        raw_target = os.readlink(path)
        if raw_target != str(expected_target) or path.resolve(strict=False) != expected_target.resolve(
            strict=False
        ):
            findings.append({"code": "symlink_target_drift", "path": str(path)})
        elif not expected_target.is_file():
            findings.append({"code": "symlink_target_missing", "path": str(path)})
    return findings
