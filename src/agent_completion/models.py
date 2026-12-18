from __future__ import annotations

import uuid
import re
import json
import os
import subprocess
import unicodedata
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

from .extract import external_outcome_required, extract_requirements
from .util import safe_id, sha256_text, utc_now


#: Mirrors the `status` enum in `schemas/completion-contract.schema.json`. Declared here
#: too because nothing was validating archived contracts against that schema, so the enum
#: was decoration: the kernel wrote `suspended` for months and 775 of 2968 live history
#: records failed a rule no code ever ran.
CONTRACT_STATES = {"active", "closed", "suspended", "superseded", "detached"}
SUCCESS_TERMINAL_STATES = {"success", "clean_no_op"}
TERMINAL_STATES = {
    "success",
    "clean_no_op",
    "approval_required",
    "blocked",
    "no_progress",
    "exhausted",
    "failed",
}
REQUIREMENT_STATES = {
    "unproven",
    "completed",
    "verified",
    "failed",
    "deferred",
    "blocked",
    "approval_required",
    "explicitly_removed_by_drew",
}
GATE_STATES = {"unproven", "passed", "failed", "not_applicable"}
QUALITY_DIMENSIONS = (
    "correctness",
    "coverage",
    "product_fit",
    "reliability",
    "security",
    "maintainability",
    "usability",
    "evidence_quality",
)
SOURCE_TASK_PACK_DIR = Path(__file__).resolve().parents[2] / "task-packs"
INSTALLED_TASK_PACK_DIR = Path(__file__).resolve().parent / "task_packs"
GATE_DESCRIPTIONS = {
    "requirements_coverage": "Every explicit requirement is accounted for",
    "task_verification": "Task-specific verification was run with fresh evidence",
    "final_report": "Final report exposes requested, verified, unresolved, evidence, and risk",
    "independent_review": "A fresh reviewer accepted the high-risk result",
    "plan_traceability": "Every source requirement maps to a plan item and acceptance test",
    "rendered_visual_proof": "Rendered screenshots and reference comparison exist",
    "source_coverage": "Claims are grounded in current authoritative sources",
    "live_runtime_proof": "The live runtime loaded and exercised the installed behavior",
    "external_outcome": "The real external state matches the claimed outcome",
}


# This is the complete provider-visible effect named by ARCHITECTURE.md.  The
# storage-to-canonical mapping is deliberately centralized: approval,
# supersession, retry, validation, and completion must never grow independent
# approximations of what an external action means.
ACTION_LOGICAL_EFFECT_FIELDS = (
    ("action_type", "action_type"),
    ("channel", "channel"),
    ("active_identity_hash", "active_identity_hash"),
    ("target_hash", "target_hash"),
    ("payload_hash", "canonical_payload_hash"),
    ("expected_readback_hash", "expected_readback_hash"),
    ("logical_task_id", "logical_task_id"),
    ("idempotency_contract", "idempotency_contract"),
    ("idempotency_key_sha256", "idempotency_key_sha256"),
)
# These fields are intentionally outside the logical effect. They are identity,
# approval, lifecycle, execution, evidence, or requirement-accounting metadata;
# changing them must not redefine the provider-visible action. A new action
# field must be classified here or in ACTION_LOGICAL_EFFECT_FIELDS so it cannot
# be silently omitted from replacement validation.
ACTION_LOGICAL_EFFECT_EXCLUDED_FIELDS = frozenset(
    {
        "transaction_id",
        "requirement_ids",
        "prompt_hash",
        "created_at",
        "expires_at",
        "status",
        "authorization_consumed_at",
        "readback_hash",
        "rollback_status",
        "receipt_hash",
        "execution_leases",
        "execution_attempts",
        "retry_evidence",
        "logical_effect_sha256",
        "approval_prompt_hash",
        "superseded_by_transaction_id",
        "superseded_at",
        "resolution",
        "resolution_evidence_id",
        "resolved_at",
        "execution_result_hash",
        "executed_at",
        "execution_outcome",
        "receipt_evidence_id",
        "retry_prepared_at",
        "carried_from_contract",
    }
)


def canonical_action_logical_effect(transaction: dict[str, Any]) -> dict[str, Any]:
    """Return the one canonical identity of an external logical effect."""
    return {
        canonical_name: transaction.get(storage_name)
        for storage_name, canonical_name in ACTION_LOGICAL_EFFECT_FIELDS
    }


def action_logical_effect_sha256(transaction: dict[str, Any]) -> str:
    return sha256_text(
        json.dumps(
            canonical_action_logical_effect(transaction),
            sort_keys=True,
            separators=(",", ":"),
        )
    )


def action_transaction_has_current_logical_effect(transaction: dict[str, Any]) -> bool:
    stored = str(transaction.get("logical_effect_sha256") or "")
    return bool(
        re.fullmatch(r"[a-f0-9]{64}", stored)
        and stored == action_logical_effect_sha256(transaction)
    )


def action_transactions_have_same_logical_effect(
    first: dict[str, Any], second: dict[str, Any]
) -> bool:
    """Compare complete recomputed effects, never stored digests alone."""
    return bool(
        action_transaction_has_current_logical_effect(first)
        and action_transaction_has_current_logical_effect(second)
        and canonical_action_logical_effect(first)
        == canonical_action_logical_effect(second)
    )


def _action_resolution_evidence_valid(
    transaction: dict[str, Any], evidence_by_id: dict[str, dict[str, Any]]
) -> bool:
    transaction_id = str(transaction.get("transaction_id") or "")
    evidence = evidence_by_id.get(str(transaction.get("resolution_evidence_id") or ""))
    return bool(
        evidence
        and evidence.get("kind") == "action_resolution"
        and evidence.get("target_id") == transaction_id
    )


def _verified_action_transaction_has_proof(
    transaction: dict[str, Any], evidence_by_id: dict[str, dict[str, Any]]
) -> bool:
    transaction_id = str(transaction.get("transaction_id") or "")
    readback_hash = str(transaction.get("readback_hash") or "")
    receipt = evidence_by_id.get(str(transaction.get("receipt_evidence_id") or ""))
    return bool(
        transaction.get("status") == "verified"
        and action_transaction_has_current_logical_effect(transaction)
        and receipt
        and receipt.get("kind") == "action_readback_receipt"
        and receipt.get("target_id") == transaction_id
        and receipt.get("artifact_hash") == readback_hash
        and readback_hash == transaction.get("expected_readback_hash")
        and transaction.get("execution_result_hash")
        and transaction.get("executed_at")
    )


def action_transaction_is_completion_resolved(
    transaction: dict[str, Any],
    transaction_by_id: dict[str, dict[str, Any]],
    evidence_by_id: dict[str, dict[str, Any]],
    *,
    _visited: frozenset[str] = frozenset(),
) -> bool:
    """Require proof for a verified effect or its exact replacement chain."""
    transaction_id = str(transaction.get("transaction_id") or "")
    if not transaction_id or transaction_id in _visited:
        return False
    if _verified_action_transaction_has_proof(transaction, evidence_by_id):
        return True
    if transaction.get("status") != "superseded":
        return False
    if _action_resolution_evidence_valid(transaction, evidence_by_id):
        return True
    replacement_id = str(transaction.get("superseded_by_transaction_id") or "")
    replacement = transaction_by_id.get(replacement_id)
    if (
        replacement is None
        or replacement_id == transaction_id
        or not action_transactions_have_same_logical_effect(transaction, replacement)
    ):
        return False
    return action_transaction_is_completion_resolved(
        replacement,
        transaction_by_id,
        evidence_by_id,
        _visited=_visited | {transaction_id},
    )


def unresolved_action_transaction_ids(contract: dict[str, Any]) -> list[str]:
    transactions = contract.get("action_transactions", [])
    transaction_by_id = {
        str(item.get("transaction_id") or ""): item
        for item in transactions
        if isinstance(item, dict)
    }
    evidence_by_id = {
        str(item.get("id") or ""): item
        for item in contract.get("evidence_records", [])
        if isinstance(item, dict)
    }
    return [
        (
            str(transaction.get("transaction_id") or "unknown")
            if isinstance(transaction, dict)
            else "unknown"
        )
        for transaction in transactions
        if not isinstance(transaction, dict)
        or not action_transaction_is_completion_resolved(
            transaction, transaction_by_id, evidence_by_id
        )
    ]


TASK_SCOPE_FIELDS = frozenset(
    {
        "phase",
        "goal",
        "canonical_project_identity",
        "owned_paths_relative_to_project",
        "read_only_paths_relative_to_project",
        "prohibited_paths",
        "acceptance_criteria",
        "checks",
        "approval_boundaries",
        "evidence_required",
        "stop_conditions",
        "allowed_local_action_classes",
        "explicit_zero_gated_effects",
    }
)
TASK_SCOPE_TEXT_FIELDS = (
    "phase",
    "goal",
    "canonical_project_identity",
)
TASK_SCOPE_SET_FIELDS = (
    "owned_paths_relative_to_project",
    "read_only_paths_relative_to_project",
    "prohibited_paths",
    "acceptance_criteria",
    "checks",
    "approval_boundaries",
    "evidence_required",
    "stop_conditions",
    "allowed_local_action_classes",
)
TASK_SCOPE_PATH_FIELDS = (
    "owned_paths_relative_to_project",
    "read_only_paths_relative_to_project",
    "prohibited_paths",
)
ALLOWED_LOCAL_ACTION_CLASSES = frozenset(
    {
        "local_artifact_create",
        "local_commit",
        "local_edit",
        "local_inspection",
        "local_verification",
        "local_worker_dispatch",
        "local_workspace_prepare",
    }
)
EXCLUDED_GATED_EFFECT_CLASSES = (
    "credential_or_account_change",
    "destructive",
    "external",
    "irreversible",
    "legal",
    "payment_or_purchase",
    "production_or_deployment",
    "publication",
    "signing",
)
TASK_GRANT_STATES = frozenset({"active", "revoked", "expired", "closed"})
TASK_ATTEMPT_STATES = frozenset(
    {"registered", "running", "completed", "failed", "blocked", "cancelled"}
)
GIT_EXECUTABLE = "/usr/bin/git"
GIT_BASE_POLICY_FIELDS = frozenset(
    {
        "schema_version",
        "canonical_project_identity_sha256",
        "repository_common_dir_sha256",
        "object_directory_sha256",
        "object_directory_identity_sha256",
        "object_store_config_sha256",
        "object_store_topology_sha256",
        "canonical_ref",
        "anchor_commit",
        "anchor_tree",
        "required_merge_base",
        "ancestry_rule",
        "max_behind",
        "reject_replace_refs",
        "reject_grafts",
        "reject_shallow_repository",
        "reject_object_environment",
        "reject_object_alternates",
        "reject_promisor_objects",
        "require_bound_worktree_topology",
    }
)
LEGACY_GIT_BASE_POLICY_FIELDS = GIT_BASE_POLICY_FIELDS - {
    "object_directory_sha256",
    "object_directory_identity_sha256",
    "object_store_config_sha256",
    "object_store_topology_sha256",
    "reject_object_environment",
    "reject_object_alternates",
    "reject_promisor_objects",
    "require_bound_worktree_topology",
}

TASK_CONSENT_CONTINUATION_INTENT_FIELDS = frozenset(
    {
        "logical_task_id",
        "scope_sha256",
        "grant_id",
        "grant_revision",
        "grant_nonce",
        "grant_created_at",
        "grant_issued_sequence",
        "origin_contract_id",
        "origin_prompt_hash",
        "approval_evidence_id",
        "origin_approval_evidence_sha256",
        "git_base_policy_id",
        "git_base_policy_sha256",
        "continuation_contract_id",
        "continuation_prompt_hash",
        "continuation_created_at",
        "continuation_issued_sequence",
        "continuation_binding_sha256",
    }
)

_GIT_OBJECT_ENVIRONMENT_OVERRIDES = (
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
)
_GIT_OBJECT_CONFIG_KEYS = frozenset(
    {
        "core.alternaterefscommand",
        "core.alternaterefsprefixes",
        "core.commitgraph",
        "core.multipackindex",
        "core.repositoryformatversion",
        "core.usereplacerefs",
    }
)


def _canonical_scope_text(label: str, value: Any, *, limit: int = 8000) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"task scope {label} must be a non-empty canonical string")
    if len(value) > limit or "\x00" in value or any(ord(character) < 32 and character not in "\n\t" for character in value):
        raise ValueError(f"task scope {label} contains invalid text")
    return value


def _canonical_project_relative_path(label: str, value: Any) -> str:
    path = _canonical_scope_text(label, value, limit=2000)
    if unicodedata.normalize("NFC", path) != path:
        raise ValueError(f"task scope {label} path has ambiguous Unicode normalization")
    if "\\" in path or path.startswith("/") or path.endswith("/") or "//" in path:
        raise ValueError(f"task scope {label} must contain canonical project-relative paths")
    parts = PurePosixPath(path).parts
    if not parts or any(part in {"", ".", ".."} for part in parts):
        raise ValueError(f"task scope {label} contains an escaping or ambiguous path")
    canonical = PurePosixPath(*parts).as_posix()
    if canonical != path:
        raise ValueError(f"task scope {label} path is not canonical")
    return canonical


def _git_output(project: Path, *args: str, strip: bool = True) -> str:
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("GIT_")
    }
    environment.update(
        {
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_NO_LAZY_FETCH": "1",
            "GIT_NO_REPLACE_OBJECTS": "1",
            "GIT_OPTIONAL_LOCKS": "0",
            "GIT_TERMINAL_PROMPT": "0",
        }
    )
    try:
        # The platform binary is fixed; caller PATH cannot replace the policy verifier.
        completed = subprocess.run(  # noqa: S603
            [GIT_EXECUTABLE, "--no-replace-objects", "-c", "core.fsmonitor=false", "-C", str(project), *args],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
            env=environment,
        )
    except (
        OSError,
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
        UnicodeError,
    ) as exc:
        raise ValueError(f"task consent project is not a usable Git repository: {project}") from exc
    return completed.stdout.strip() if strip else completed.stdout


def _git_optional_output(project: Path, *args: str) -> str | None:
    try:
        return _git_output(project, *args)
    except ValueError:
        return None


def _git_common_dir(project: Path) -> Path:
    value = Path(_git_output(project, "rev-parse", "--git-common-dir"))
    common_dir = (project / value).resolve() if not value.is_absolute() else value.resolve()
    if not common_dir.is_dir():
        raise ValueError("task consent repository common directory is unavailable")
    return common_dir


def _canonical_git_path(project: Path, *args: str, label: str) -> Path:
    raw = Path(_git_output(project, *args))
    path = raw if raw.is_absolute() else project / raw
    if not path.exists():
        raise ValueError(f"task consent Git {label} is unavailable")
    resolved = path.resolve()
    if path.is_symlink() or resolved != path.absolute():
        raise ValueError(f"task consent Git {label} uses unbound symlink indirection")
    return resolved


def _reject_git_object_environment() -> None:
    present = [name for name in _GIT_OBJECT_ENVIRONMENT_OVERRIDES if name in os.environ]
    if present:
        raise ValueError(
            "task consent Git object environment override is forbidden: "
            + ",".join(present)
        )


def _object_sensitive_git_config_key(key: str) -> bool:
    return bool(
        key in _GIT_OBJECT_CONFIG_KEYS
        or key.startswith("extensions.")
        or key == "include.path"
        or (key.startswith("includeif.") and key.endswith(".path"))
        or (
            key.startswith("remote.")
            and (key.endswith(".promisor") or key.endswith(".partialclonefilter"))
        )
    )


def _canonical_git_config_origin(
    project: Path, *, scope: str, origin: str
) -> dict[str, str]:
    if scope not in {"local", "worktree"} or not origin.startswith("file:"):
        raise ValueError("task consent Git configuration provenance is unbound")
    raw_path = Path(origin.removeprefix("file:"))
    candidate = raw_path if raw_path.is_absolute() else project / raw_path
    canonical = Path(os.path.abspath(candidate))
    try:
        resolved = canonical.resolve(strict=True)
    except OSError as exc:
        raise ValueError("task consent Git configuration source is unavailable") from exc
    if canonical.is_symlink() or resolved != canonical or not resolved.is_file():
        raise ValueError("task consent Git configuration source uses unbound indirection")
    return {
        "kind": "file",
        "path": str(resolved),
    }


def _object_sensitive_git_config(
    project: Path,
) -> tuple[list[dict[str, Any]], str]:
    raw = _git_output(
        project,
        "config",
        "--includes",
        "--show-origin",
        "--show-scope",
        "--null",
        "--list",
        strip=False,
    )
    fields = raw.split("\x00")
    if fields and fields[-1] == "":
        fields.pop()
    if len(fields) % 3:
        raise ValueError("task consent Git configuration output is malformed")
    entries: list[dict[str, Any]] = []
    for index in range(0, len(fields), 3):
        scope, origin, item = fields[index : index + 3]
        key, separator, value = item.partition("\n")
        if not separator or not key:
            raise ValueError("task consent Git configuration entry is malformed")
        lowered = key.lower()
        if scope == "command":
            if (origin, lowered, value) != ("command line:", "core.fsmonitor", "false"):
                raise ValueError("task consent Git command configuration is unbound")
            continue
        if scope not in {"local", "worktree"}:
            raise ValueError("task consent Git configuration scope is unbound")
        if not _object_sensitive_git_config_key(lowered):
            continue
        entries.append(
            {
                "scope": scope,
                "origin": _canonical_git_config_origin(
                    project, scope=scope, origin=origin
                ),
                "key": lowered,
                "value": value,
            }
        )
    if any(
        entry["key"] == "extensions.partialclone"
        or str(entry["key"]).endswith(".promisor")
        or str(entry["key"]).endswith(".partialclonefilter")
        for entry in entries
    ):
        raise ValueError("task consent Git base policy rejects promisor object configuration")
    # Preserve Git's emitted order: duplicate single-valued keys are last-value-wins.
    digest = sha256_text(
        json.dumps(entries, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    )
    return entries, digest


def _validate_worktree_object_topology(
    project: Path, common_dir: Path
) -> tuple[Path, str]:
    git_dir = _canonical_git_path(
        project, "rev-parse", "--absolute-git-dir", label="directory"
    )
    dot_git = project / ".git"
    if git_dir == common_dir:
        if not dot_git.is_dir() or dot_git.is_symlink() or dot_git.resolve() != git_dir:
            raise ValueError("task consent canonical checkout Git directory is unbound")
        topology_kind = "primary"
    else:
        worktrees_root = common_dir / "worktrees"
        if (
            git_dir.parent != worktrees_root
            or not dot_git.is_file()
            or dot_git.is_symlink()
        ):
            raise ValueError("task consent linked worktree Git topology is unbound")
        try:
            marker = dot_git.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise ValueError("task consent linked worktree Git indirection is unreadable") from exc
        if marker != f"gitdir: {git_dir}":
            raise ValueError("task consent linked worktree Git indirection is unbound")
        commondir = git_dir / "commondir"
        if not commondir.is_file() or commondir.is_symlink():
            raise ValueError("task consent linked worktree common directory is unbound")
        linked_common = (git_dir / commondir.read_text(encoding="utf-8").strip()).resolve()
        if linked_common != common_dir:
            raise ValueError("task consent linked worktree common directory changed")
        topology_kind = "linked"
    return git_dir, topology_kind


def _canonical_git_object_store_snapshot(project: Path) -> dict[str, str]:
    _reject_git_object_environment()
    common_dir = _git_common_dir(project)
    git_dir, topology_kind = _validate_worktree_object_topology(project, common_dir)
    object_directory = _canonical_git_path(
        project, "rev-parse", "--git-path", "objects", label="object directory"
    )
    expected_object_directory = common_dir / "objects"
    if object_directory != expected_object_directory or not object_directory.is_dir():
        raise ValueError("task consent Git object directory topology is unbound")
    for alternate_name in ("alternates", "http-alternates"):
        if (object_directory / "info" / alternate_name).exists():
            raise ValueError("task consent Git base policy rejects object alternates")
    if list((object_directory / "pack").glob("*.promisor")):
        raise ValueError("task consent Git base policy rejects promisor objects")
    _, config_sha256 = _object_sensitive_git_config(project)
    stat = object_directory.stat()
    object_directory_sha256 = sha256_text(str(object_directory))
    object_directory_identity_sha256 = sha256_text(
        json.dumps(
            {
                "path": str(object_directory),
                "device": stat.st_dev,
                "inode": stat.st_ino,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    topology_sha256 = sha256_text(
        json.dumps(
            {
                "common_dir": str(common_dir),
                "object_directory": str(object_directory),
                "object_directory_identity_sha256": object_directory_identity_sha256,
                "object_store_config_sha256": config_sha256,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    return {
        "repository_common_dir_sha256": sha256_text(str(common_dir)),
        "object_directory_sha256": object_directory_sha256,
        "object_directory_identity_sha256": object_directory_identity_sha256,
        "object_store_config_sha256": config_sha256,
        "object_store_topology_sha256": topology_sha256,
        "checkout_git_dir_sha256": sha256_text(str(git_dir)),
        "checkout_topology_kind": topology_kind,
    }


def _reject_git_base_overrides(project: Path, common_dir: Path) -> None:
    _canonical_git_object_store_snapshot(project)
    if _git_output(project, "for-each-ref", "--format=%(refname)", "refs/replace"):
        raise ValueError("task consent Git base policy rejects replacement refs")
    if (common_dir / "info" / "grafts").exists():
        raise ValueError("task consent Git base policy rejects graft history")
    if (common_dir / "shallow").exists() or _git_output(
        project, "rev-parse", "--is-shallow-repository"
    ) != "false":
        raise ValueError("task consent Git base policy rejects shallow history")


def _canonical_git_snapshot(project: Path) -> dict[str, str]:
    common_dir = _git_common_dir(project)
    _reject_git_base_overrides(project, common_dir)
    object_store = _canonical_git_object_store_snapshot(project)
    canonical_ref = _git_output(project, "symbolic-ref", "--quiet", "HEAD")
    if not canonical_ref.startswith("refs/heads/"):
        raise ValueError("task consent canonical Git base must be an attached local ref")
    anchor_commit = _git_output(project, "rev-parse", "--verify", f"{canonical_ref}^{{commit}}")
    anchor_tree = _git_output(project, "rev-parse", "--verify", f"{anchor_commit}^{{tree}}")
    return {
        "canonical_ref": canonical_ref,
        "anchor_commit": anchor_commit,
        "anchor_tree": anchor_tree,
        "repository_common_dir_sha256": sha256_text(str(common_dir)),
        "object_directory_sha256": object_store["object_directory_sha256"],
        "object_directory_identity_sha256": object_store[
            "object_directory_identity_sha256"
        ],
        "object_store_config_sha256": object_store["object_store_config_sha256"],
        "object_store_topology_sha256": object_store[
            "object_store_topology_sha256"
        ],
    }


def git_base_policy_sha256(policy: dict[str, Any]) -> str:
    return sha256_text(
        json.dumps(policy, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    )


def capture_git_base_policy(scope: dict[str, Any]) -> dict[str, Any]:
    """Capture the kernel-owned, least-authority base for future local attempts."""
    project = _canonical_project_root(scope["canonical_project_identity"])
    before = _canonical_git_snapshot(project)
    after = _canonical_git_snapshot(project)
    if before != after:
        raise ValueError("task consent canonical Git base changed during policy capture")
    return {
        "schema_version": 2,
        "canonical_project_identity_sha256": sha256_text(str(project)),
        "repository_common_dir_sha256": before["repository_common_dir_sha256"],
        "object_directory_sha256": before["object_directory_sha256"],
        "object_directory_identity_sha256": before[
            "object_directory_identity_sha256"
        ],
        "object_store_config_sha256": before["object_store_config_sha256"],
        "object_store_topology_sha256": before["object_store_topology_sha256"],
        "canonical_ref": before["canonical_ref"],
        "anchor_commit": before["anchor_commit"],
        "anchor_tree": before["anchor_tree"],
        "required_merge_base": before["anchor_commit"],
        "ancestry_rule": "anchor_descendant_only",
        "max_behind": 0,
        "reject_replace_refs": True,
        "reject_grafts": True,
        "reject_shallow_repository": True,
        "reject_object_environment": True,
        "reject_object_alternates": True,
        "reject_promisor_objects": True,
        "require_bound_worktree_topology": True,
    }


def validate_git_base_policy_structure(
    scope: dict[str, Any],
    policy: dict[str, Any],
    *,
    allow_legacy_schema: bool = False,
) -> Path:
    legacy = bool(
        allow_legacy_schema
        and isinstance(policy, dict)
        and policy.get("schema_version") == 1
    )
    expected_fields = LEGACY_GIT_BASE_POLICY_FIELDS if legacy else GIT_BASE_POLICY_FIELDS
    if not isinstance(policy, dict) or set(policy) != expected_fields:
        raise ValueError("task consent Git base policy fields do not match the schema")
    if (
        policy.get("schema_version") != (1 if legacy else 2)
        or policy.get("ancestry_rule") != "anchor_descendant_only"
        or policy.get("max_behind") != 0
        or policy.get("reject_replace_refs") is not True
        or policy.get("reject_grafts") is not True
        or policy.get("reject_shallow_repository") is not True
        or (
            not legacy
            and (
                policy.get("reject_object_environment") is not True
                or policy.get("reject_object_alternates") is not True
                or policy.get("reject_promisor_objects") is not True
                or policy.get("require_bound_worktree_topology") is not True
            )
        )
    ):
        raise ValueError("task consent Git base policy can only grant descendant history")
    project = _canonical_project_root(scope["canonical_project_identity"])
    if policy.get("canonical_project_identity_sha256") != sha256_text(str(project)):
        raise ValueError("task consent Git base policy project identity is invalid")
    digest_fields = ["repository_common_dir_sha256"]
    if not legacy:
        digest_fields.extend(
            [
                "object_directory_sha256",
                "object_directory_identity_sha256",
                "object_store_config_sha256",
                "object_store_topology_sha256",
            ]
        )
    for field in digest_fields:
        if not re.fullmatch(r"[a-f0-9]{64}", str(policy.get(field) or "")):
            raise ValueError(f"task consent Git base policy {field} is invalid")
    for field in ("anchor_commit", "anchor_tree", "required_merge_base"):
        if not re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", str(policy.get(field) or "")):
            raise ValueError(f"task consent Git base policy {field} is invalid")
    canonical_ref = policy.get("canonical_ref")
    if not isinstance(canonical_ref, str) or not re.fullmatch(
        r"refs/heads/[A-Za-z0-9][A-Za-z0-9._/-]*", canonical_ref
    ) or ".." in canonical_ref or "//" in canonical_ref or canonical_ref.endswith("/"):
        raise ValueError("task consent Git base policy canonical ref is invalid")
    if policy.get("required_merge_base") != policy.get("anchor_commit"):
        raise ValueError("task consent Git base policy merge base is not least authority")
    return project


def validate_git_base_policy(
    scope: dict[str, Any],
    policy: dict[str, Any],
    *,
    allow_legacy_schema: bool = False,
) -> dict[str, str]:
    project = validate_git_base_policy_structure(
        scope, policy, allow_legacy_schema=allow_legacy_schema
    )
    before = _canonical_git_snapshot(project)
    expected: dict[str, str] = {
        "canonical_ref": policy["canonical_ref"],
        "anchor_commit": policy["anchor_commit"],
        "anchor_tree": policy["anchor_tree"],
        "repository_common_dir_sha256": policy["repository_common_dir_sha256"],
    }
    if policy.get("schema_version") == 2:
        expected.update(
            {
                "object_directory_sha256": policy["object_directory_sha256"],
                "object_directory_identity_sha256": policy[
                    "object_directory_identity_sha256"
                ],
                "object_store_config_sha256": policy[
                    "object_store_config_sha256"
                ],
                "object_store_topology_sha256": policy[
                    "object_store_topology_sha256"
                ],
            }
        )
    if any(before.get(field) != value for field, value in expected.items()):
        raise ValueError("task consent canonical Git base moved or no longer matches policy")
    after = _canonical_git_snapshot(project)
    if before != after:
        raise ValueError("task consent canonical Git base changed during verification")
    return before


def upgrade_git_base_policy(
    scope: dict[str, Any], policy: dict[str, Any]
) -> dict[str, Any]:
    """Upgrade a fully live-validated policy-v1 anchor to topology-bound v2."""
    if policy.get("schema_version") == 2:
        validate_git_base_policy(scope, policy)
        return dict(policy)
    snapshot = validate_git_base_policy(
        scope, policy, allow_legacy_schema=True
    )
    upgraded = {
        **policy,
        "schema_version": 2,
        "object_directory_sha256": snapshot["object_directory_sha256"],
        "object_directory_identity_sha256": snapshot[
            "object_directory_identity_sha256"
        ],
        "object_store_config_sha256": snapshot["object_store_config_sha256"],
        "object_store_topology_sha256": snapshot[
            "object_store_topology_sha256"
        ],
        "reject_object_environment": True,
        "reject_object_alternates": True,
        "reject_promisor_objects": True,
        "require_bound_worktree_topology": True,
    }
    validate_git_base_policy(scope, upgraded)
    return upgraded


def _validate_git_base_policy_anchor(
    scope: dict[str, Any],
    policy: dict[str, Any],
    *,
    allow_legacy_schema: bool = False,
) -> Path:
    """Validate immutable policy objects without requiring the ref to stay current."""
    project = validate_git_base_policy_structure(
        scope, policy, allow_legacy_schema=allow_legacy_schema
    )
    common_dir = _git_common_dir(project)
    _reject_git_base_overrides(project, common_dir)
    object_store = _canonical_git_object_store_snapshot(project)
    digest_fields = ["repository_common_dir_sha256"]
    if policy.get("schema_version") == 2:
        digest_fields.extend(
            [
                "object_directory_sha256",
                "object_directory_identity_sha256",
                "object_store_config_sha256",
                "object_store_topology_sha256",
            ]
        )
    for field in digest_fields:
        if object_store[field] != policy[field]:
            raise ValueError("task consent Git base policy object-store identity changed")
    anchor_commit = _git_optional_output(
        project, "rev-parse", "--verify", f"{policy['anchor_commit']}^{{commit}}"
    )
    anchor_tree = _git_optional_output(
        project, "rev-parse", "--verify", f"{policy['anchor_commit']}^{{tree}}"
    )
    if (
        anchor_commit != policy["anchor_commit"]
        or anchor_tree != policy["anchor_tree"]
    ):
        raise ValueError("task consent Git base policy anchor object is missing or invalid")
    return project


def _verify_attempt_base_against_policy(
    scope: dict[str, Any],
    policy: dict[str, Any],
    attempt: dict[str, Any],
    *,
    require_live_policy: bool = True,
    allow_legacy_policy: bool = False,
) -> dict[str, Any]:
    if require_live_policy:
        validate_git_base_policy(
            scope, policy, allow_legacy_schema=allow_legacy_policy
        )
        project = _canonical_project_root(scope["canonical_project_identity"])
    else:
        project = _validate_git_base_policy_anchor(
            scope, policy, allow_legacy_schema=allow_legacy_policy
        )
    base_commit = str(attempt.get("base_commit") or "")
    base_tree = str(attempt.get("base_tree") or "")
    if not re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", base_commit) or not re.fullmatch(
        r"[a-f0-9]{40}|[a-f0-9]{64}", base_tree
    ):
        raise ValueError("task attempt Git base object identity is invalid")
    resolved_commit = _git_optional_output(
        project, "rev-parse", "--verify", f"{base_commit}^{{commit}}"
    )
    if resolved_commit != base_commit:
        raise ValueError("task attempt Git base commit is missing or invalid")
    resolved_tree = _git_optional_output(
        project, "rev-parse", "--verify", f"{base_commit}^{{tree}}"
    )
    if resolved_tree != base_tree:
        raise ValueError("task attempt Git base tree does not match its commit")
    merge_base = _git_optional_output(
        project, "merge-base", policy["anchor_commit"], base_commit
    )
    if not merge_base or merge_base != policy["required_merge_base"]:
        raise ValueError("task attempt has no permitted Git merge base under the base policy")
    divergence = _git_optional_output(
        project,
        "rev-list",
        "--left-right",
        "--count",
        f"{policy['anchor_commit']}...{base_commit}",
    )
    try:
        behind_text, ahead_text = str(divergence or "").split()
        behind, ahead = int(behind_text), int(ahead_text)
    except (TypeError, ValueError) as exc:
        raise ValueError("task attempt Git base divergence is unavailable") from exc
    if behind != 0 or behind > policy["max_behind"]:
        raise ValueError("task attempt Git base is behind or diverged from policy")
    if require_live_policy:
        validate_git_base_policy(
            scope, policy, allow_legacy_schema=allow_legacy_policy
        )
    else:
        _validate_git_base_policy_anchor(
            scope, policy, allow_legacy_schema=allow_legacy_policy
        )
    return {"merge_base": merge_base, "behind_count": behind, "ahead_count": ahead}


def task_attempt_checkout_verification_sha256(
    *,
    policy_id: str,
    policy_sha256: str,
    worktree_path_sha256: str,
    branch_sha256: str,
    base_commit: str,
    base_tree: str,
    merge_base: str,
    behind_count: int,
    ahead_count: int,
) -> str:
    receipt = {
        "schema_version": 1,
        "git_base_policy_id": policy_id,
        "git_base_policy_sha256": policy_sha256,
        "worktree_path_sha256": worktree_path_sha256,
        "branch_sha256": branch_sha256,
        "base_commit": base_commit,
        "base_tree": base_tree,
        "merge_base": merge_base,
        "behind_count": behind_count,
        "ahead_count": ahead_count,
        "clean": True,
    }
    return sha256_text(
        json.dumps(receipt, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    )


def _canonical_project_root(value: Any) -> Path:
    raw = _canonical_scope_text("canonical_project_identity", value, limit=2000)
    if unicodedata.normalize("NFC", raw) != raw:
        raise ValueError("task scope canonical_project_identity has ambiguous Unicode normalization")
    project = Path(raw)
    if not project.is_absolute() or str(project) != raw:
        raise ValueError("task scope canonical_project_identity must be an absolute canonical path")
    if not project.is_dir() or project.is_symlink() or project.resolve() != project:
        raise ValueError("task scope canonical_project_identity must be a real canonical directory")
    top_level = Path(_git_output(project, "rev-parse", "--show-toplevel"))
    if not top_level.is_absolute() or top_level.resolve() != project:
        raise ValueError("task scope canonical_project_identity must be the Git repository root")
    return project


def _alternate_case(name: str) -> str | None:
    for index, character in enumerate(name):
        lower = character.lower()
        upper = character.upper()
        if lower == upper:
            continue
        replacement = upper if character != upper else lower
        if len(replacement) == 1:
            return name[:index] + replacement + name[index + 1 :]
    return None


def _filesystem_is_case_insensitive(project: Path) -> bool:
    """Measure case lookup semantics without mutating the repository volume."""
    device = project.stat().st_dev
    candidates = [project, *project.parents]
    for directory in candidates:
        try:
            if directory.stat().st_dev != device:
                break
            entries = sorted(os.scandir(directory), key=lambda item: item.name)
        except OSError:
            continue
        for entry in entries:
            alternate = _alternate_case(entry.name)
            if alternate is None or alternate == entry.name:
                continue
            alias = directory / alternate
            if not os.path.lexists(alias):
                return False
            try:
                if os.path.samefile(entry.path, alias):
                    return True
            except OSError:
                continue
            return False
    raise ValueError("task scope cannot determine repository filesystem case semantics")


def _path_collision_key(
    project: Path, relative: str, *, case_insensitive: bool
) -> tuple[str, ...]:
    """Bind existing ancestors exactly, then key unresolved names by volume rules."""
    current = project
    key: list[str] = []
    unresolved = False
    for part in PurePosixPath(relative).parts:
        actual = part
        if not unresolved and current.is_dir():
            try:
                names = [entry.name for entry in os.scandir(current)]
            except OSError as exc:
                raise ValueError(
                    f"task scope cannot inspect existing path ancestor: {current}"
                ) from exc
            if part in names:
                actual = part
            elif case_insensitive:
                folded = unicodedata.normalize("NFC", part.casefold())
                aliases = [
                    name
                    for name in names
                    if unicodedata.normalize("NFC", name.casefold()) == folded
                ]
                if aliases:
                    raise ValueError(
                        "task scope path uses a non-canonical case alias of an existing entry"
                    )
                unresolved = True
            else:
                unresolved = True
        key.append(
            unicodedata.normalize("NFC", actual.casefold())
            if case_insensitive
            else actual
        )
        current = current / actual
    return tuple(key)


def _reject_path_aliases(project: Path, canonical: dict[str, Any]) -> None:
    case_insensitive = _filesystem_is_case_insensitive(project)
    resolved_by_group: dict[str, list[tuple[str, Path, tuple[str, ...]]]] = {}
    for label in TASK_SCOPE_PATH_FIELDS:
        resolved_by_group[label] = []
        for relative in canonical[label]:
            candidate = project.joinpath(*PurePosixPath(relative).parts)
            current = project
            for part in PurePosixPath(relative).parts:
                current = current / part
                if current.is_symlink():
                    raise ValueError(f"task scope {label} contains a symlink path")
            resolved_by_group[label].append(
                (
                    relative,
                    candidate,
                    _path_collision_key(
                        project, relative, case_insensitive=case_insensitive
                    ),
                )
            )

    for left_index, left_label in enumerate(TASK_SCOPE_PATH_FIELDS):
        for right_index in range(left_index, len(TASK_SCOPE_PATH_FIELDS)):
            right_label = TASK_SCOPE_PATH_FIELDS[right_index]
            for left_item_index, (left, left_path, left_key) in enumerate(
                resolved_by_group[left_label]
            ):
                right_items = resolved_by_group[right_label]
                if left_label == right_label:
                    right_items = right_items[left_item_index + 1 :]
                for right, right_path, right_key in right_items:
                    lexical_overlap = (
                        left_key == right_key
                        or left_key[: len(right_key)] == right_key
                        or right_key[: len(left_key)] == left_key
                    )
                    same_existing_path = bool(
                        left_path.exists()
                        and right_path.exists()
                        and os.path.samefile(left_path, right_path)
                    )
                    if lexical_overlap or same_existing_path:
                        raise ValueError(
                            f"task scope path ownership is ambiguous between {left_label} and {right_label}"
                        )


def canonicalize_task_scope(scope: dict[str, Any]) -> dict[str, Any]:
    """Validate and serialize the exact local-only task-consent boundary.

    This intentionally does not perform semantic matching. Set-valued fields
    have order removed, while every material string remains exact. Unknown or
    ambiguous input is rejected before a digest can be created.
    """
    if not isinstance(scope, dict) or set(scope) != TASK_SCOPE_FIELDS:
        missing = sorted(TASK_SCOPE_FIELDS - set(scope)) if isinstance(scope, dict) else []
        unknown = sorted(set(scope) - TASK_SCOPE_FIELDS) if isinstance(scope, dict) else []
        detail = "; ".join(
            item for item in (
                f"missing={','.join(missing)}" if missing else "",
                f"unknown={','.join(unknown)}" if unknown else "",
            ) if item
        )
        raise ValueError(f"task scope fields must match the kernel schema exactly{': ' + detail if detail else ''}")
    if scope.get("explicit_zero_gated_effects") is not True:
        raise ValueError("task scope must explicitly declare zero gated effects")

    project = _canonical_project_root(scope["canonical_project_identity"])
    canonical: dict[str, Any] = {
        "phase": _canonical_scope_text("phase", scope["phase"]),
        "goal": _canonical_scope_text("goal", scope["goal"]),
        "canonical_project_identity": str(project),
    }
    for label in TASK_SCOPE_SET_FIELDS:
        values = scope[label]
        if not isinstance(values, list):
            raise ValueError(f"task scope {label} must be a list")
        if label not in {"read_only_paths_relative_to_project", "prohibited_paths"} and not values:
            raise ValueError(f"task scope {label} must be a non-empty list")
        normalize = _canonical_project_relative_path if label in TASK_SCOPE_PATH_FIELDS else _canonical_scope_text
        canonical[label] = sorted({normalize(label, item) for item in values})

    _reject_path_aliases(project, canonical)

    allowed = set(canonical["allowed_local_action_classes"])
    denied = sorted(allowed - ALLOWED_LOCAL_ACTION_CLASSES)
    if denied:
        raise ValueError("task scope requests a non-local or unknown action class: " + ",".join(denied))
    canonical["explicit_zero_gated_effects"] = True
    # Dict insertion order is not the authority, but retaining schema order
    # makes audits readable. Digests below always use sorted JSON keys.
    return {field: canonical[field] for field in (
        *TASK_SCOPE_TEXT_FIELDS,
        *TASK_SCOPE_SET_FIELDS,
        "explicit_zero_gated_effects",
    )}


def task_scope_sha256(scope: dict[str, Any]) -> str:
    canonical = canonicalize_task_scope(scope)
    return sha256_text(json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False))


def verify_task_attempt_checkout(
    scope: dict[str, Any],
    attempt: dict[str, Any],
    *,
    git_base_policy: dict[str, Any] | None = None,
    git_base_policy_id: str | None = None,
    expected_git_base_policy_sha256: str | None = None,
) -> str:
    """Verify a clean checkout and return its policy-bound receipt digest.

    The policy is intentionally mandatory and kernel-owned. A caller that only
    supplies a self-consistent checkout/base tuple has not established ancestry
    from the grant's captured canonical base.
    """
    if git_base_policy is None:
        raise ValueError("task attempt Git base policy is required")
    policy_sha256 = git_base_policy_sha256(git_base_policy)
    expected_policy_id = f"P{policy_sha256[:16]}"
    if (
        git_base_policy_id != expected_policy_id
        or expected_git_base_policy_sha256 != policy_sha256
    ):
        raise ValueError("task attempt Git base policy identity or digest is invalid")
    project = _canonical_project_root(scope["canonical_project_identity"])
    raw_worktree = attempt.get("worktree_path")
    if not isinstance(raw_worktree, str):
        raise ValueError("task attempt worktree_path must be an absolute canonical path")
    worktree = Path(raw_worktree)
    if (
        not worktree.is_absolute()
        or str(worktree) != raw_worktree
        or not worktree.is_dir()
        or worktree.is_symlink()
        or worktree.resolve() != worktree
    ):
        raise ValueError("task attempt worktree_path must be a real absolute canonical directory")

    def checkout_snapshot() -> dict[str, str]:
        checkout_root = Path(_git_output(worktree, "rev-parse", "--show-toplevel"))
        if checkout_root.resolve() != worktree:
            raise ValueError("task attempt worktree_path must be the Git checkout root")
        common_dir = _git_common_dir(worktree)
        _reject_git_base_overrides(worktree, common_dir)
        object_store = _canonical_git_object_store_snapshot(worktree)
        branch_ref = _git_output(worktree, "symbolic-ref", "--quiet", "HEAD")
        branch = _git_output(worktree, "symbolic-ref", "--quiet", "--short", "HEAD")
        if not branch_ref.startswith("refs/heads/"):
            raise ValueError("task attempt checkout must use an attached local branch")
        status = _git_output(
            worktree, "status", "--porcelain=v1", "--untracked-files=all"
        )
        return {
            "repository_common_dir_sha256": sha256_text(str(common_dir)),
            "object_directory_sha256": object_store["object_directory_sha256"],
            "object_directory_identity_sha256": object_store[
                "object_directory_identity_sha256"
            ],
            "object_store_config_sha256": object_store[
                "object_store_config_sha256"
            ],
            "object_store_topology_sha256": object_store[
                "object_store_topology_sha256"
            ],
            "branch_ref": branch_ref,
            "branch": branch,
            "head": _git_output(worktree, "rev-parse", "--verify", "HEAD^{commit}"),
            "tree": _git_output(worktree, "rev-parse", "--verify", "HEAD^{tree}"),
            "status": status,
        }

    before = checkout_snapshot()
    for field in (
        "repository_common_dir_sha256",
        "object_directory_sha256",
        "object_directory_identity_sha256",
        "object_store_config_sha256",
        "object_store_topology_sha256",
    ):
        if before[field] != git_base_policy.get(field):
            raise ValueError(
                "task attempt checkout belongs to a different repository or weakened Git object store"
            )
    if _git_common_dir(project) != _git_common_dir(worktree):
        raise ValueError("task attempt checkout belongs to a different Git repository")
    if before["branch"] != attempt.get("branch"):
        raise ValueError("task attempt branch does not match the checked-out branch")
    if before["head"] != attempt.get("base_commit") or before["tree"] != attempt.get(
        "base_tree"
    ):
        raise ValueError("task attempt HEAD or tree does not match the declared base")
    if before["status"]:
        raise ValueError("task attempt checkout must be clean before registration")
    base = _verify_attempt_base_against_policy(scope, git_base_policy, attempt)
    after = checkout_snapshot()
    if after != before:
        raise ValueError("task attempt checkout changed during verification")
    return task_attempt_checkout_verification_sha256(
        policy_id=expected_policy_id,
        policy_sha256=policy_sha256,
        worktree_path_sha256=sha256_text(raw_worktree),
        branch_sha256=sha256_text(str(attempt["branch"])),
        base_commit=str(attempt["base_commit"]),
        base_tree=str(attempt["base_tree"]),
        merge_base=str(base["merge_base"]),
        behind_count=int(base["behind_count"]),
        ahead_count=int(base["ahead_count"]),
    )


def validate_persisted_task_attempt_base(
    scope: dict[str, Any],
    policy: dict[str, Any],
    *,
    policy_id: str,
    expected_policy_sha256: str,
    attempt: dict[str, Any],
    require_live_policy: bool = True,
    allow_legacy_policy: bool = False,
) -> None:
    """Revalidate the source policy and deterministic receipt from stored authority."""
    policy_sha256 = git_base_policy_sha256(policy)
    expected_policy_id = f"P{policy_sha256[:16]}"
    if policy_id != expected_policy_id or expected_policy_sha256 != policy_sha256:
        raise ValueError("task consent Git base policy identity or digest is invalid")
    if (
        attempt.get("git_base_policy_id") != policy_id
        or attempt.get("git_base_policy_sha256") != policy_sha256
    ):
        raise ValueError("task attempt Git base policy binding is invalid")
    expected_receipt = persisted_task_attempt_checkout_verification_sha256(
        scope,
        policy,
        policy_id=policy_id,
        expected_policy_sha256=policy_sha256,
        attempt=attempt,
        require_live_policy=require_live_policy,
        allow_legacy_policy=allow_legacy_policy,
    )
    if attempt.get("checkout_verification_sha256") != expected_receipt:
        raise ValueError("task attempt checkout verification digest is invalid")


def persisted_task_attempt_checkout_verification_sha256(
    scope: dict[str, Any],
    policy: dict[str, Any],
    *,
    policy_id: str,
    expected_policy_sha256: str,
    attempt: dict[str, Any],
    require_live_policy: bool = True,
    allow_legacy_policy: bool = False,
) -> str:
    policy_sha256 = git_base_policy_sha256(policy)
    if (
        expected_policy_sha256 != policy_sha256
        or policy_id != f"P{policy_sha256[:16]}"
    ):
        raise ValueError("task consent Git base policy identity or digest is invalid")
    base = _verify_attempt_base_against_policy(
        scope,
        policy,
        attempt,
        require_live_policy=require_live_policy,
        allow_legacy_policy=allow_legacy_policy,
    )
    return task_attempt_checkout_verification_sha256(
        policy_id=policy_id,
        policy_sha256=policy_sha256,
        worktree_path_sha256=str(attempt.get("worktree_path_sha256") or ""),
        branch_sha256=str(attempt.get("branch_sha256") or ""),
        base_commit=str(attempt.get("base_commit") or ""),
        base_tree=str(attempt.get("base_tree") or ""),
        merge_base=str(base["merge_base"]),
        behind_count=int(base["behind_count"]),
        ahead_count=int(base["ahead_count"]),
    )


def evidence_supersession_valid(newer: dict[str, Any], older: dict[str, Any]) -> bool:
    newer_id = str(newer.get("id") or "")
    older_id = str(older.get("id") or "")
    newer_number = int(newer_id[1:]) if re.fullmatch(r"E\d+", newer_id) else -1
    older_number = int(older_id[1:]) if re.fullmatch(r"E\d+", older_id) else -1
    source_path = newer.get("source_path")
    return bool(
        source_path
        and source_path == older.get("source_path")
        and newer.get("kind") == older.get("kind")
        and newer.get("target_id") == older.get("target_id")
        and newer_number > older_number >= 0
    )


def parse_task_consent_continuation_prompt(prompt: str) -> dict[str, Any] | None:
    matched = re.fullmatch(
        r"(?i)\s*continue\s+task\s+consent\s+"
        r"([A-Za-z0-9][A-Za-z0-9._:-]{0,199})\s+scope\s+([a-f0-9]{64})\s+"
        r"grant\s+(G[a-f0-9]{16})\s+revision\s+([0-9]+)\s+"
        r"nonce\s+([a-f0-9]{32})[.!]?\s*",
        prompt,
    )
    if matched is None:
        return None
    return {
        "logical_task_id": matched.group(1),
        "scope_sha256": matched.group(2).lower(),
        "grant_id": "G" + matched.group(3)[1:].lower(),
        "grant_revision": int(matched.group(4)),
        "grant_nonce": matched.group(5).lower(),
    }


def task_consent_continuation_binding_sha256(intent: dict[str, Any]) -> str:
    canonical = {
        key: value
        for key, value in intent.items()
        if key != "continuation_binding_sha256"
    }
    return sha256_text(
        json.dumps(
            canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
    )


def load_task_pack(task_class: str) -> dict[str, Any]:
    source_path = SOURCE_TASK_PACK_DIR / f"{task_class}.json"
    installed_path = INSTALLED_TASK_PACK_DIR / f"{task_class}.json"
    path = source_path if source_path.is_file() else installed_path
    if not path.is_file():
        return {"task_class": task_class, "required_gates": ["requirements_coverage", "task_verification", "final_report"], "evidence": []}
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("task_class") != task_class or not isinstance(value.get("required_gates"), list):
        raise ValueError(f"invalid task pack: {path}")
    return value


def default_gates(risk_tier: str, task_class: str, prompt: str) -> list[dict[str, Any]]:
    gate_specs: list[tuple[str, str, bool]] = [
        ("requirements_coverage", "Every explicit requirement is accounted for", True),
        ("task_verification", "Task-specific verification was run with fresh evidence", True),
        ("final_report", "Final report exposes requested, verified, unresolved, evidence, and risk", True),
    ]
    if task_class == "planning" or re.search(r"(?i)\b(plan|roadmap|spec|acceptance criteria|requirements traceability)\b", prompt):
        gate_specs.append(("plan_traceability", "Every source requirement maps to a plan item and acceptance test", True))
    if risk_tier == "high":
        gate_specs.append(("independent_review", "A fresh reviewer accepted the high-risk result", True))
    if task_class == "ui_design" or re.search(r"(?i)\b(ui|ux|frontend|design|figma|screenshot|css|layout|visual)\b", prompt):
        gate_specs.append(("rendered_visual_proof", "Rendered screenshots and reference comparison exist", True))
    if task_class == "research" or re.search(r"(?i)\b(research|benchmark|source-backed|investigate)\b", prompt):
        gate_specs.append(("source_coverage", "Claims are grounded in current authoritative sources", True))
    if task_class == "agent_runtime" or re.search(r"(?i)\b(agent|harness|codex|claude|hermes|aside|hook|runtime)\b", prompt):
        gate_specs.append(("live_runtime_proof", "The live runtime loaded and exercised the installed behavior", True))
    if external_outcome_required(prompt):
        gate_specs.append(("external_outcome", "The real external state matches the claimed outcome", True))
    known_ids = {item[0] for item in gate_specs}
    for gate_id in load_task_pack(task_class).get("required_gates", []):
        if gate_id not in known_ids:
            gate_specs.append((gate_id, GATE_DESCRIPTIONS.get(gate_id, gate_id.replace("_", " ").title()), True))
            known_ids.add(gate_id)
    return [
        {"id": gate_id, "description": description, "hard": hard, "status": "unproven", "evidence_links": []}
        for gate_id, description, hard in gate_specs
    ]


def new_contract(
    *,
    harness: str,
    session_id: str,
    turn_id: str | None,
    prompt: str,
    task_class: str,
    risk_tier: str,
    non_trivial: bool,
    contract_id_override: str | None = None,
    created_at_override: str | None = None,
    turn_id_hash_override: str | None = None,
    task_consent_continuation_intent: dict[str, Any] | None = None,
) -> dict[str, Any]:
    created = created_at_override or utc_now()
    session_hash = safe_id(session_id, "session")
    # Some harnesses expose no turn identifier. A constant fallback would make
    # every follow-up overwrite the previous contract/history row.
    turn_hash = turn_id_hash_override or safe_id(turn_id or uuid.uuid4().hex, "turn")
    contract_id = contract_id_override or (
        f"{harness}-{session_hash}-{turn_hash}-{uuid.uuid4().hex[:8]}"
    )
    task_pack = load_task_pack(task_class)
    action_approval = re.fullmatch(
        r"(?i)\s*approve\s+action\s+(A[a-f0-9]{16})\s+payload\s+([a-f0-9]{64})[.!]?\s*",
        prompt,
    )
    task_consent = re.fullmatch(
        r"(?i)\s*approve\s+task\s+consent\s+([A-Za-z0-9][A-Za-z0-9._:-]{0,199})"
        r"\s+scope\s+([a-f0-9]{64})[.!]?\s*",
        prompt,
    )
    task_continuation = parse_task_consent_continuation_prompt(prompt)
    # A single-use approval token authorizes already-requested work. It is not
    # a new user outcome and must never become another carried requirement.
    requirements = [] if (action_approval or task_consent or task_continuation) else extract_requirements(prompt)
    for requirement in requirements:
        requirement["acceptance_evidence"] = list(task_pack.get("evidence", []))
    outcome_required = external_outcome_required(prompt) or harness == "aside"
    # External outcomes can never use the lightweight policy. Keep this
    # invariant here as defense in depth even if a future prompt classifier
    # misses an action phrase.
    non_trivial = bool(non_trivial or outcome_required)
    requirement_amendment = re.fullmatch(
        r"(?i)\s*(?:amend|change|replace|revise)\s+(?:the\s+)?(?:requirement\s+)?(R\d+)\s+intent\s+([a-f0-9]{64})[.!]?\s*",
        prompt,
    )
    requirement_removal = re.fullmatch(
        r"(?i)\s*(?:remove|drop|exclude|waive)\s+(?:the\s+)?(?:requirement\s+)?(R\d+)[.!]?\s*",
        prompt,
    )
    gates = default_gates(risk_tier, task_class, prompt) if non_trivial else []
    if outcome_required and not any(gate["id"] == "external_outcome" for gate in gates):
        gates.append({
            "id": "external_outcome",
            "description": GATE_DESCRIPTIONS["external_outcome"],
            "hard": True,
            "status": "unproven",
            "evidence_links": [],
        })
    contract = {
        "schema_version": 2,
        "revision": 0,
        "contract_id": contract_id,
        "harness": harness,
        "session_id_hash": session_hash,
        "turn_id_hash": turn_hash,
        "prompt_hash": sha256_text(prompt),
        "action_approval_intent": (
            {"transaction_id": "A" + action_approval.group(1)[1:].lower(), "payload_hash": action_approval.group(2).lower()}
            if action_approval else None
        ),
        "task_consent_approval_intent": (
            {
                "logical_task_id": task_consent.group(1),
                "scope_sha256": task_consent.group(2).lower(),
            }
            if task_consent else None
        ),
        "task_consent_continuation_intent": (
            task_consent_continuation_intent
            if task_continuation
            else None
        ),
        "requirement_amendment_intent": (
            {"requirement_id": requirement_amendment.group(1).upper(), "intent_hash": requirement_amendment.group(2).lower()}
            if requirement_amendment else None
        ),
        "requirement_removal_intent": (
            {"requirement_id": requirement_removal.group(1).upper()}
            if requirement_removal else None
        ),
        "created_at": created,
        "updated_at": created,
        "task_class": task_class,
        "risk_tier": risk_tier,
        "non_trivial": non_trivial,
        "hook_policy": "verified_completion" if non_trivial else "trivial_response",
        "current_turn_requirement_ids": [item["id"] for item in requirements],
        "carried_requirement_ids": [],
        "status": "active",
        "requirements": requirements,
        "task_pack": task_pack,
        "gates": gates,
        "quality": {
            name: {"score": None, "threshold": None, "status": "unproven", "evidence_links": []}
            for name in QUALITY_DIMENSIONS
        },
        "external_outcome": {
            "required": outcome_required,
            "transaction_required": external_outcome_required(prompt),
            "status": "unproven" if outcome_required else "not_applicable",
            "evidence_links": [],
        },
        "independent_review": {
            "required": risk_tier == "high",
            "status": "unproven" if risk_tier == "high" else "not_applicable",
            "evidence_links": [],
        },
        "authorizations": [],
        "action_transactions": [],
        "receipts": [
            {
                "requirement_id": requirement["id"],
                "state": "requested",
                "actor": "lead",
                "owner": "lead",
                "requested_at": created,
                "completed_at": None,
                "verified_at": None,
                "evidence_links": [],
                "side_effects": [],
                "approval_dependency": requirement.get("approval_dependency"),
                "verification_status": "unproven",
                "residual_risk": None,
                "parent_integration_status": "not_applicable",
            }
            for requirement in requirements
        ],
        "worker_receipts": [],
        "evidence_records": [],
        "generator_id": "lead",
        "terminal_state": None,
        "residual_risks": [],
        "checkpoint": None,
        "finalization_attempts": 0,
        "loop": {"iteration": 0, "stagnation_count": 0, "last_evidence_fingerprint": None, "state": "active"},
    }
    errors = validate_contract(contract)
    if errors:
        raise ValueError("new completion contract is invalid: " + "; ".join(errors))
    return contract


def validate_contract(contract: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for key in (
        "schema_version", "revision", "contract_id", "harness", "requirements", "gates",
        "task_pack", "loop", "evidence_records", "status",
    ):
        if key not in contract:
            errors.append(f"missing field: {key}")
    requirement_ids: set[str] = set()
    intent = contract.get("task_consent_approval_intent")
    if intent is not None:
        if (
            not isinstance(intent, dict)
            or set(intent) != {"logical_task_id", "scope_sha256"}
            or not re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9._:-]{0,199}",
                str(intent.get("logical_task_id") or ""),
            )
            or not re.fullmatch(r"[a-f0-9]{64}", str(intent.get("scope_sha256") or ""))
        ):
            errors.append("invalid task_consent_approval_intent")
    continuation_intent = contract.get("task_consent_continuation_intent")
    if continuation_intent is not None:
        if (
            not isinstance(continuation_intent, dict)
            or set(continuation_intent) != TASK_CONSENT_CONTINUATION_INTENT_FIELDS
            or not re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9._:-]{0,199}",
                str(continuation_intent.get("logical_task_id") or ""),
            )
            or not re.fullmatch(
                r"[a-f0-9]{64}",
                str(continuation_intent.get("scope_sha256") or ""),
            )
            or not re.fullmatch(
                r"G[a-f0-9]{16}",
                str(continuation_intent.get("grant_id") or ""),
            )
            or not re.fullmatch(
                r"[a-f0-9]{32}",
                str(continuation_intent.get("grant_nonce") or ""),
            )
            or not re.fullmatch(
                r"[a-f0-9]{64}",
                str(continuation_intent.get("continuation_binding_sha256") or ""),
            )
            or task_consent_continuation_binding_sha256(continuation_intent)
            != continuation_intent.get("continuation_binding_sha256")
        ):
            errors.append("invalid task_consent_continuation_intent")
    for requirement in contract.get("requirements", []):
        rid = str(requirement.get("id") or "")
        if not rid:
            errors.append("requirement missing id")
        elif rid in requirement_ids:
            errors.append(f"duplicate requirement id: {rid}")
        requirement_ids.add(rid)
        if requirement.get("status") not in REQUIREMENT_STATES:
            errors.append(f"invalid requirement state for {rid}: {requirement.get('status')}")
    policy = str(contract.get("hook_policy") or "")
    valid_policies = {
        "verified_completion", "trivial_response", "informational_followup", "internal_exempt"
    }
    if policy not in valid_policies:
        errors.append(f"invalid hook policy: {policy or 'missing'}")
    current_ids = {str(item) for item in contract.get("current_turn_requirement_ids", [])}
    carried_ids = {str(item) for item in contract.get("carried_requirement_ids", [])}
    if current_ids & carried_ids:
        errors.append("current and carried requirement ids must be disjoint")
    if not current_ids.issubset(requirement_ids) or not carried_ids.issubset(requirement_ids):
        errors.append("current and carried requirement ids must reference known requirements")
    if current_ids | carried_ids != requirement_ids:
        errors.append("current and carried requirement ids must account for every requirement")
    external = contract.get("external_outcome", {})
    if policy == "trivial_response" and (
        contract.get("non_trivial")
        or carried_ids
        or external.get("required")
        or contract.get("action_transactions")
        or contract.get("gates")
    ):
        errors.append("trivial response policy requires a local non-triviality false contract with no carried work or gates")
    if policy == "informational_followup" and (
        contract.get("non_trivial") or not carried_ids
    ):
        errors.append("informational follow-up policy requires a lightweight turn with carried work")
    if policy == "internal_exempt" and (
        contract.get("non_trivial") or requirement_ids or contract.get("gates") or contract.get("action_transactions")
    ):
        errors.append("internal exempt policy requires an empty host-owned maintenance contract")
    for gate in contract.get("gates", []):
        if gate.get("status") not in GATE_STATES:
            errors.append(f"invalid gate state for {gate.get('id')}: {gate.get('status')}")
    transactions = contract.get("action_transactions", [])
    if transactions:
        external = contract.get("external_outcome", {})
        external_gate = next(
            (gate for gate in contract.get("gates", []) if gate.get("id") == "external_outcome"),
            None,
        )
        if not external.get("required") or not external.get("transaction_required"):
            errors.append("action transactions require external_outcome transaction enforcement")
        if external_gate is None or not external_gate.get("hard"):
            errors.append("action transactions require a hard external_outcome gate")
        if external.get("status") == "not_applicable":
            errors.append("external_outcome cannot be not_applicable when action transactions exist")
        if external_gate and external_gate.get("status") == "not_applicable":
            errors.append("external_outcome gate cannot be not_applicable when action transactions exist")
        if external_gate and (
            (external_gate.get("status") == "passed") != (external.get("status") == "passed")
        ):
            errors.append("external_outcome gate and outcome statuses must agree")
        for transaction in transactions:
            transaction_requirement_ids = {
                str(item) for item in transaction.get("requirement_ids", [])
            }
            if not transaction_requirement_ids.issubset(requirement_ids):
                errors.append(
                    "action transaction requirement ids must reference known requirements: "
                    + str(transaction.get("transaction_id") or "unknown")
                )
            if transaction.get("payload_hash") == transaction.get("expected_readback_hash"):
                errors.append(
                    "action transaction payload and expected readback hashes must differ: "
                    + str(transaction.get("transaction_id") or "unknown")
                )
        pending_transactions = unresolved_action_transaction_ids(contract)
        if pending_transactions and external_gate and external_gate.get("status") in {"passed", "not_applicable"}:
            errors.append(
                "external_outcome cannot pass with pending action transactions: "
                + ",".join(pending_transactions)
            )
    evidence_ids: set[str] = set()
    for record in contract.get("evidence_records", []):
        evidence_id = str(record.get("id") or "")
        if not evidence_id:
            errors.append("evidence record missing id")
        elif evidence_id in evidence_ids:
            errors.append(f"duplicate evidence id: {evidence_id}")
        evidence_ids.add(evidence_id)
    supersession_graph: dict[str, list[str]] = {}
    evidence_by_id = {
        str(record.get("id") or ""): record for record in contract.get("evidence_records", [])
    }
    valid_transaction_states = {
        "identity_asserted_previewed",
        "authorized",
        "authorized_pending_execution",
        "executed_pending_readback",
        "execution_failed",
        "execution_uncertain",
        "readback_mismatch",
        "receipt_mismatch",
        "expired",
        "verified",
        "superseded",
    }
    transaction_by_id = {
        str(item.get("transaction_id") or ""): item
        for item in contract.get("action_transactions", [])
    }
    if len(transaction_by_id) != len(contract.get("action_transactions", [])):
        errors.append("action transaction ids must be present and unique")
    for transaction_id, transaction in transaction_by_id.items():
        status = str(transaction.get("status") or "")
        if status not in valid_transaction_states:
            errors.append(f"invalid action transaction state: {transaction_id}:{status}")
        known_action_fields = {
            storage_name for storage_name, _ in ACTION_LOGICAL_EFFECT_FIELDS
        } | set(ACTION_LOGICAL_EFFECT_EXCLUDED_FIELDS)
        unknown_action_fields = set(transaction) - known_action_fields
        if unknown_action_fields:
            errors.append(
                "unclassified action transaction fields: "
                f"{transaction_id}:{','.join(sorted(unknown_action_fields))}"
            )
        for field in ("action_type", "channel"):
            value = transaction.get(field)
            if (
                not isinstance(value, str)
                or not value.strip()
                or len(value) > 100
            ):
                errors.append(
                    f"invalid action transaction logical effect field: {transaction_id}:{field}"
                )
        for field in (
            "active_identity_hash",
            "target_hash",
            "payload_hash",
            "expected_readback_hash",
        ):
            if not re.fullmatch(r"[a-f0-9]{64}", str(transaction.get(field) or "")):
                errors.append(
                    f"invalid action transaction logical effect field: {transaction_id}:{field}"
                )
        logical_task_id = transaction.get("logical_task_id")
        if logical_task_id is not None and not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9._:-]{0,199}", str(logical_task_id)
        ):
            errors.append(
                f"invalid action transaction logical effect field: {transaction_id}:logical_task_id"
            )
        logical_effect = transaction.get("logical_effect_sha256")
        if logical_effect is not None and not re.fullmatch(r"[a-f0-9]{64}", str(logical_effect)):
            errors.append(f"invalid action transaction logical effect digest: {transaction_id}")
        elif logical_effect is not None and not action_transaction_has_current_logical_effect(
            transaction
        ):
            errors.append(
                f"action transaction logical effect changed or digest mismatched: {transaction_id}"
            )
        idempotency_contract = transaction.get("idempotency_contract")
        idempotency_key_hash = transaction.get("idempotency_key_sha256")
        if idempotency_contract not in {None, "provider_enforced_exact_key"}:
            errors.append(f"invalid action transaction idempotency contract: {transaction_id}")
        if (idempotency_contract is None) != (idempotency_key_hash is None):
            errors.append(f"incomplete action transaction idempotency binding: {transaction_id}")
        if idempotency_key_hash is not None and not re.fullmatch(r"[a-f0-9]{64}", str(idempotency_key_hash)):
            errors.append(f"invalid action transaction idempotency key digest: {transaction_id}")
        leases = transaction.get("execution_leases", [])
        if not isinstance(leases, list):
            errors.append(f"invalid action execution lease list: {transaction_id}")
            leases = []
        lease_ids = [str(lease.get("lease_id") or "") for lease in leases if isinstance(lease, dict)]
        if len(lease_ids) != len(leases) or any(not re.fullmatch(r"L[a-f0-9]{16}", lease_id) for lease_id in lease_ids):
            errors.append(f"invalid action execution lease: {transaction_id}")
        if len(set(lease_ids)) != len(lease_ids):
            errors.append(f"duplicate action execution lease: {transaction_id}")
        for lease in leases:
            if not isinstance(lease, dict):
                continue
            claim_time = lease.get("claimed_at")
            claim_token = lease.get("execution_token_sha256")
            if (claim_time is None) != (claim_token is None) or (
                claim_token is not None
                and not re.fullmatch(r"[a-f0-9]{64}", str(claim_token))
            ):
                errors.append(f"invalid action execution lease claim: {transaction_id}")
        unused_leases = [
            lease for lease in leases
            if isinstance(lease, dict)
            and lease.get("consumed_at") is None
            and lease.get("cancelled_at") is None
        ]
        if status == "authorized_pending_execution" and len(unused_leases) > 1:
            errors.append(f"pending action execution has ambiguous unused leases: {transaction_id}")
        if status != "authorized_pending_execution" and unused_leases:
            errors.append(f"unused action execution lease in non-pending state: {transaction_id}")
        attempts = transaction.get("execution_attempts", [])
        if not isinstance(attempts, list):
            errors.append(f"invalid action execution attempt list: {transaction_id}")
            attempts = []
        attempted_lease_ids = [
            str(attempt.get("lease_id") or "") for attempt in attempts if isinstance(attempt, dict)
        ]
        if len(attempted_lease_ids) != len(attempts) or not set(attempted_lease_ids).issubset(set(lease_ids)):
            errors.append(f"action execution attempt lacks a bound lease: {transaction_id}")
        if len(set(attempted_lease_ids)) != len(attempted_lease_ids):
            errors.append(f"action execution lease was used more than once: {transaction_id}")
        lease_by_id = {
            str(lease.get("lease_id") or ""): lease
            for lease in leases
            if isinstance(lease, dict)
        }
        for attempt in attempts:
            if not isinstance(attempt, dict):
                continue
            token_hash = str(attempt.get("execution_token_sha256") or "")
            lease = lease_by_id.get(str(attempt.get("lease_id") or ""), {})
            if (
                not re.fullmatch(r"[a-f0-9]{64}", token_hash)
                or lease.get("execution_token_sha256") != token_hash
            ):
                errors.append(
                    f"action execution attempt lacks its claimed invocation: {transaction_id}"
                )
        retry_evidence = transaction.get("retry_evidence", [])
        if not isinstance(retry_evidence, list):
            errors.append(f"invalid action retry evidence list: {transaction_id}")
            retry_evidence = []
        retry_evidence_kinds = {
            "independently_confirmed_non_occurrence": "action_retry_non_occurrence",
            "provider_idempotent_resume": "action_retry_provider_idempotency",
        }
        retry_conclusions = {
            "independently_confirmed_non_occurrence": "effect_did_not_occur",
            "provider_idempotent_resume": "provider_will_deduplicate",
        }
        retry_fields = {
            "schema_version",
            "basis",
            "evidence_id",
            "verifier_id",
            "source_id",
            "request_sha256",
            "transaction_id",
            "logical_effect_sha256",
            "payload_sha256",
            "prior_lease_id",
            "prior_execution_attempt_sha256",
            "prior_executed_at",
            "idempotency_contract",
            "idempotency_key_sha256",
            "observed_at",
            "conclusion",
            "readback_sha256",
            "recorded_at",
        }
        attempt_by_lease = {
            str(attempt.get("lease_id") or ""): attempt
            for attempt in attempts
            if isinstance(attempt, dict)
        }
        for retry in retry_evidence:
            if not isinstance(retry, dict):
                errors.append(f"invalid action retry evidence: {transaction_id}")
                continue
            basis = str(retry.get("basis") or "")
            evidence_id = str(retry.get("evidence_id") or "")
            readback_digest = str(retry.get("readback_sha256") or "")
            evidence = evidence_by_id.get(evidence_id)
            verifier_id = retry.get("verifier_id")
            source_id = retry.get("source_id")
            request_digest = str(retry.get("request_sha256") or "")
            prior_lease_id = str(retry.get("prior_lease_id") or "")
            prior_attempt = attempt_by_lease.get(prior_lease_id)
            if (
                basis not in retry_evidence_kinds
                or evidence is None
                or evidence.get("kind") != retry_evidence_kinds.get(basis)
                or evidence.get("target_id") != transaction_id
            ):
                errors.append(f"action retry evidence lacks its bound record: {transaction_id}")
            if set(retry) != retry_fields or retry.get("schema_version") != 1:
                errors.append(f"invalid action retry evidence shape: {transaction_id}")
            if (
                not isinstance(verifier_id, str)
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,199}", verifier_id)
                or not isinstance(source_id, str)
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,199}", source_id)
            ):
                errors.append(f"invalid action retry verifier identity: {transaction_id}")
            if not re.fullmatch(r"[a-f0-9]{64}", readback_digest):
                errors.append(f"invalid action retry evidence readback digest: {transaction_id}")
            if (
                retry.get("transaction_id") != transaction_id
                or retry.get("logical_effect_sha256") != logical_effect
                or retry.get("payload_sha256") != transaction.get("payload_hash")
                or retry.get("idempotency_contract") != idempotency_contract
                or retry.get("idempotency_key_sha256") != idempotency_key_hash
                or retry.get("conclusion") != retry_conclusions.get(basis)
            ):
                errors.append(f"action retry evidence changed its exact request: {transaction_id}")
            if basis == "provider_idempotent_resume" and (
                idempotency_contract != "provider_enforced_exact_key"
                or not re.fullmatch(r"[a-f0-9]{64}", str(idempotency_key_hash or ""))
            ):
                errors.append(
                    f"provider action retry lacks exact-key idempotency: {transaction_id}"
                )
            if prior_attempt is None or prior_attempt.get("outcome") != "uncertain":
                errors.append(f"action retry evidence lacks its uncertain attempt: {transaction_id}")
            else:
                canonical_attempt_digest = sha256_text(
                    json.dumps(prior_attempt, sort_keys=True, separators=(",", ":"))
                )
                if (
                    retry.get("prior_execution_attempt_sha256")
                    != canonical_attempt_digest
                    or retry.get("prior_executed_at") != prior_attempt.get("executed_at")
                ):
                    errors.append(
                        f"action retry evidence changed its prior attempt: {transaction_id}"
                    )
            request = {
                "schema_version": 1,
                "basis": basis,
                "transaction_id": transaction_id,
                "logical_effect_sha256": logical_effect,
                "payload_sha256": transaction.get("payload_hash"),
                "prior_lease_id": prior_lease_id,
                "prior_execution_attempt_sha256": retry.get(
                    "prior_execution_attempt_sha256"
                ),
                "prior_executed_at": retry.get("prior_executed_at"),
                "idempotency_contract": idempotency_contract,
                "idempotency_key_sha256": idempotency_key_hash,
            }
            canonical_request_digest = sha256_text(
                json.dumps(request, sort_keys=True, separators=(",", ":"))
            )
            if (
                not re.fullmatch(r"[a-f0-9]{64}", request_digest)
                or request_digest != canonical_request_digest
            ):
                errors.append(f"invalid action retry request digest: {transaction_id}")
            matching_retry_leases = [
                lease
                for lease in leases
                if isinstance(lease, dict)
                and lease.get("basis") == basis
                and lease.get("evidence_id") == evidence_id
            ]
            if len(matching_retry_leases) != 1:
                errors.append(f"action retry evidence lacks one issued lease: {transaction_id}")
            if evidence is not None and (
                evidence.get("actor_id") != verifier_id
                or evidence.get("artifact_hash") != readback_digest
                or evidence.get("independent") is not True
                or evidence.get("verified_source") is not True
                or evidence.get("evidence")
                != (
                    "internal:trusted-action-retry:"
                    f"{verifier_id}:{source_id}:{request_digest}"
                )
            ):
                errors.append(
                    f"action retry evidence lacks trusted verifier provenance: {transaction_id}"
                )
            try:
                prior_executed = datetime.fromisoformat(
                    str(retry.get("prior_executed_at") or "").replace("Z", "+00:00")
                )
                observed = datetime.fromisoformat(
                    str(retry.get("observed_at") or "").replace("Z", "+00:00")
                )
                recorded = datetime.fromisoformat(
                    str(retry.get("recorded_at") or "").replace("Z", "+00:00")
                )
                if (
                    prior_executed.tzinfo is None
                    or observed.tzinfo is None
                    or recorded.tzinfo is None
                    or observed <= prior_executed
                    or recorded < prior_executed
                ):
                    raise ValueError
            except (TypeError, ValueError):
                errors.append(f"invalid action retry evidence timestamps: {transaction_id}")
        if status == "verified":
            if not _verified_action_transaction_has_proof(transaction, evidence_by_id):
                errors.append(f"verified action transaction lacks bound execution/readback proof: {transaction_id}")
        if status == "superseded":
            replacement_id = str(transaction.get("superseded_by_transaction_id") or "")
            replacement = transaction_by_id.get(replacement_id)
            linked_replacement = bool(
                replacement_id
                and replacement_id != transaction_id
                and replacement is not None
            )
            valid_replacement = bool(
                linked_replacement
                and action_transactions_have_same_logical_effect(
                    transaction, replacement or {}
                )
            )
            valid_resolution = _action_resolution_evidence_valid(
                transaction, evidence_by_id
            )
            if replacement_id and not linked_replacement:
                errors.append(
                    f"superseded action transaction has invalid replacement link: {transaction_id}"
                )
            if not (valid_replacement or valid_resolution):
                errors.append(
                    "superseded action transaction lacks replacement or resolution proof "
                    f"for an identical logical effect: {transaction_id}"
                )
    for record in contract.get("evidence_records", []):
        evidence_id = str(record.get("id") or "")
        supersedes = record.get("supersedes", [])
        if not isinstance(supersedes, list):
            errors.append(f"invalid evidence supersedes list: {evidence_id}")
            continue
        supersession_graph[evidence_id] = [str(item) for item in supersedes]
        for superseded_id in supersession_graph[evidence_id]:
            if superseded_id == evidence_id:
                errors.append(f"evidence cannot supersede itself: {evidence_id}")
            elif superseded_id not in evidence_ids:
                errors.append(f"dangling superseded evidence: {evidence_id}->{superseded_id}")
            elif not evidence_supersession_valid(record, evidence_by_id[superseded_id]):
                errors.append(f"invalid evidence supersession relation: {evidence_id}->{superseded_id}")
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(evidence_id: str) -> None:
        if evidence_id in visiting:
            errors.append(f"evidence supersession cycle: {evidence_id}")
            return
        if evidence_id in visited:
            return
        visiting.add(evidence_id)
        for superseded_id in supersession_graph.get(evidence_id, []):
            visit(superseded_id)
        visiting.remove(evidence_id)
        visited.add(evidence_id)

    for evidence_id in supersession_graph:
        visit(evidence_id)
    for item in [*contract.get("requirements", []), *contract.get("gates", [])]:
        for evidence_id in item.get("evidence_links", []):
            if evidence_id not in evidence_ids:
                errors.append(f"missing evidence record: {evidence_id}")
    receipts_by_requirement = {
        str(receipt.get("requirement_id") or ""): receipt for receipt in contract.get("receipts", [])
    }
    for requirement in contract.get("requirements", []):
        rid = str(requirement.get("id") or "")
        receipt = receipts_by_requirement.get(rid)
        if receipt is None:
            errors.append(f"missing requirement receipt: {rid}")
            continue
        if requirement.get("status") == "verified":
            if receipt.get("state") != "verified" or receipt.get("verification_status") != "verified":
                errors.append(f"verified requirement has inconsistent receipt: {rid}")
            if not set(requirement.get("evidence_links", [])).issubset(set(receipt.get("evidence_links", []))):
                errors.append(f"verified requirement receipt is missing evidence: {rid}")
    terminal = contract.get("terminal_state")
    if terminal is not None and terminal not in TERMINAL_STATES:
        errors.append(f"invalid terminal state: {terminal}")
    status = contract.get("status")
    if status not in CONTRACT_STATES:
        errors.append(f"invalid_status: {status}")
    if not isinstance(contract.get("revision"), int) or int(contract.get("revision", -1)) < 0:
        errors.append("invalid revision")
    return errors


def archived_contract_errors(contract: dict[str, Any]) -> list[str]:
    """What must be true of a contract at the moment it enters the durable history.

    Deliberately NOT part of `validate_contract`: that one runs inside `finalize`, one
    statement before the close, where a `success` on an `active` contract is exactly the
    correct in-flight state. Asserting it there rejected every legitimate completion —
    15 tests said so — which is the useful evidence that the rule belongs to the archive
    boundary and nowhere else.
    """
    errors: list[str] = []
    status = contract.get("status")
    if status not in CONTRACT_STATES:
        errors.append(f"invalid_status: {status}")
    elif status == "active":
        errors.append("archived_while_active: it needs a resolution, not a frozen contract")
    # `terminal_state` is the claim and is kept as-is, including an unadjudicated success.
    # What must hold is that a reader can tell the two apart without guessing, so an
    # archived contract that did not close has to say so in `completion_certified`.
    certified = contract.get("completion_certified")
    if status == "closed":
        if certified is not True:
            errors.append("closed_without_certification: completion_certified must be true")
    elif certified is not False:
        errors.append(f"uncertified_flag_missing: a {status} contract must carry "
                      "completion_certified=false")
    return errors
