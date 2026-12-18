from __future__ import annotations

import os
import json
import sqlite3
import re
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .models import (
    ALLOWED_LOCAL_ACTION_CLASSES,
    EXCLUDED_GATED_EFFECT_CLASSES,
    SUCCESS_TERMINAL_STATES,
    TASK_ATTEMPT_STATES,
    TASK_GRANT_STATES,
    TASK_CONSENT_CONTINUATION_INTENT_FIELDS,
    archived_contract_errors,
    capture_git_base_policy,
    canonicalize_task_scope,
    git_base_policy_sha256,
    persisted_task_attempt_checkout_verification_sha256,
    task_scope_sha256,
    task_consent_continuation_binding_sha256,
    upgrade_git_base_policy,
    validate_git_base_policy,
    validate_git_base_policy_structure,
    validate_persisted_task_attempt_base,
    verify_task_attempt_checkout,
)
from .util import append_jsonl, atomic_write_json, safe_id, sha256_text, utc_now

ALLOWED_HARNESSES = {"codex", "claude", "hermes", "aside", "generic", "hosted_chat"}
_TASK_GRANT_REQUIRED_FIELDS = {
    "schema_version",
    "grant_id",
    "logical_task_id",
    "origin_contract_id",
    "origin_prompt_hash",
    "canonical_scope",
    "scope_sha256",
    "allowed_local_action_classes",
    "excluded_gated_effect_classes",
    "approval_evidence_id",
    "state",
    "revision",
    "created_at",
    "updated_at",
    "expires_at",
    "revoked_at",
    "closed_at",
    "git_base_policy",
    "git_base_policy_id",
    "git_base_policy_sha256",
    "grant_nonce",
    "issued_sequence",
    "origin_approval_evidence_sha256",
}
_V2_TASK_GRANT_REQUIRED_FIELDS = _TASK_GRANT_REQUIRED_FIELDS - {
    "git_base_policy",
    "git_base_policy_id",
    "git_base_policy_sha256",
    "grant_nonce",
    "issued_sequence",
    "origin_approval_evidence_sha256",
}
_V2_TASK_GRANT_REQUIRED_FIELDS |= {
    "git_base_policy",
    "git_base_policy_id",
    "git_base_policy_sha256",
}
_LEGACY_TASK_GRANT_REQUIRED_FIELDS = _V2_TASK_GRANT_REQUIRED_FIELDS - {
    "git_base_policy",
    "git_base_policy_id",
    "git_base_policy_sha256",
}
_TASK_GRANT_OPTIONAL_FIELDS = {
    "expired_at",
    "last_attempt_at",
    "last_attempt_id",
    "last_continuation_contract_id",
    "state_reason",
}
_TASK_ATTEMPT_FIELDS = {
    "schema_version",
    "attempt_id",
    "grant_id",
    "logical_task_id",
    "scope_sha256",
    "continuation_contract_id",
    "continuation_prompt_hash",
    "control_plane_task_id_sha256",
    "worker_runtime_id_sha256",
    "attempt_number",
    "worker_generation",
    "chat_or_context_generation",
    "role",
    "model",
    "effort",
    "worktree_path_sha256",
    "branch_sha256",
    "base_commit",
    "base_tree",
    "state",
    "revision",
    "created_at",
    "updated_at",
    "finished_at",
    "git_base_policy_id",
    "git_base_policy_sha256",
    "checkout_verification_sha256",
    "grant_revision_at_registration",
    "continuation_issued_sequence",
    "continuation_binding_sha256",
}
_V2_TASK_ATTEMPT_FIELDS = _TASK_ATTEMPT_FIELDS - {
    "grant_revision_at_registration",
    "continuation_issued_sequence",
    "continuation_binding_sha256",
}
_LEGACY_TASK_ATTEMPT_FIELDS = _V2_TASK_ATTEMPT_FIELDS - {
    "git_base_policy_id",
    "git_base_policy_sha256",
    "checkout_verification_sha256",
}
_SHA256_PATTERN = re.compile(r"[a-f0-9]{64}")
_TERMINAL_TASK_ATTEMPT_STATES = frozenset(
    {"completed", "failed", "blocked", "cancelled"}
)
_TASK_ATTEMPT_TRANSITIONS = {
    "registered": frozenset({"running", *_TERMINAL_TASK_ATTEMPT_STATES}),
    "running": _TERMINAL_TASK_ATTEMPT_STATES,
}


class UnresolvedArchive(RuntimeError):
    """Raised when something tries to freeze a contract into history mid-flight.

    Deliberately loud rather than self-healing. The defect this exists to stop was silent
    for months: two of the seven archive call sites never resolved the contract, and the
    only symptom was 329 history records that read as `active` forever. A store that
    quietly supplied the missing resolution would have hidden the next such call site
    exactly as well as no check at all.
    """


class ConcurrentContractUpdate(RuntimeError):
    pass


class ConcurrentTaskAuthorityUpdate(RuntimeError):
    pass


def _sqlite_busy(exc: BaseException) -> bool:
    message = str(exc).lower()
    return isinstance(exc, sqlite3.OperationalError) and (
        "locked" in message or "busy" in message
    )


class _RetryingConnection(sqlite3.Connection):
    _attempts = 7

    def _retry(self, operation: Any, *args: Any, **kwargs: Any) -> Any:
        for attempt in range(self._attempts):
            try:
                return operation(*args, **kwargs)
            except sqlite3.OperationalError as exc:
                if not _sqlite_busy(exc):
                    raise
                if attempt + 1 == self._attempts:
                    raise ConcurrentTaskAuthorityUpdate(
                        "completion authority remained busy after bounded retry"
                    ) from exc
                time.sleep(min(0.01 * (2**attempt), 0.25))
        raise AssertionError("unreachable SQLite retry state")

    def execute(self, *args: Any, **kwargs: Any) -> sqlite3.Cursor:
        return self._retry(super().execute, *args, **kwargs)

    def executemany(self, *args: Any, **kwargs: Any) -> sqlite3.Cursor:
        return self._retry(super().executemany, *args, **kwargs)

    def executescript(self, *args: Any, **kwargs: Any) -> sqlite3.Cursor:
        return self._retry(super().executescript, *args, **kwargs)

    def commit(self) -> None:
        self._retry(super().commit)

    def rollback(self) -> None:
        self._retry(super().rollback)


def normalize_harness(value: str) -> str:
    harness = str(value or "").strip().lower()
    if harness not in ALLOWED_HARNESSES:
        raise ValueError(f"unsupported harness: {value!r}")
    return harness


class ContractStore:
    def __init__(self, root: Path | None = None) -> None:
        configured = os.environ.get("AGENT_COMPLETION_STATE_DIR")
        self.root = root or Path(configured).expanduser() if configured else root or Path.home() / ".agent-completion"
        self.active_dir = self.root / "active"
        self.history_dir = self.root / "history"
        self.events_path = self.root / "events.jsonl"
        self.database_path = self.root / "completion.sqlite3"
        self.root.mkdir(parents=True, exist_ok=True)
        self.root.chmod(0o700)
        self._initialize_database()
        self._secure_existing_state()

    def _secure_existing_state(self) -> None:
        for directory in (self.root, self.active_dir, self.history_dir):
            directory.mkdir(parents=True, exist_ok=True)
            directory.chmod(0o700)
        for path in (
            self.database_path,
            Path(str(self.database_path) + "-wal"),
            Path(str(self.database_path) + "-shm"),
            self.events_path,
            *self.active_dir.glob("*.json"),
            *self.history_dir.glob("*.json"),
        ):
            if path.exists():
                path.chmod(0o600)

    def _connect(self) -> sqlite3.Connection:
        self.root.mkdir(parents=True, exist_ok=True)
        try:
            connection = sqlite3.connect(
                self.database_path,
                timeout=15.0,
                factory=_RetryingConnection,
            )
        except sqlite3.OperationalError as exc:
            if _sqlite_busy(exc):
                raise ConcurrentTaskAuthorityUpdate(
                    "completion authority remained busy during connection"
                ) from exc
            raise
        try:
            self.database_path.chmod(0o600)
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=FULL")
            connection.execute("PRAGMA busy_timeout=15000")
            connection.execute("PRAGMA foreign_keys=ON")
        except BaseException:
            connection.close()
            raise
        return connection

    @contextmanager
    def _db(self):
        connection = self._connect()
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()
            for path in (self.database_path, Path(str(self.database_path) + "-wal"), Path(str(self.database_path) + "-shm")):
                try:
                    path.chmod(0o600)
                except FileNotFoundError:
                    # SQLite may unlink transient WAL/SHM files between the
                    # existence check and chmod when hook calls overlap.
                    pass

    @staticmethod
    def _authority_payload_without_digest(
        row: sqlite3.Row | tuple[Any, ...],
        *,
        redundant_fields: dict[str, int],
        payload_index: int,
    ) -> dict[str, Any]:
        try:
            value = json.loads(str(row[payload_index]))
        except (json.JSONDecodeError, TypeError) as exc:
            raise ValueError("legacy completion authority contains invalid JSON") from exc
        if not isinstance(value, dict):
            raise ValueError("legacy completion authority payload must be an object")
        for field, index in redundant_fields.items():
            if value.get(field) != row[index]:
                raise ValueError(
                    f"legacy completion authority row and payload disagree for {field}"
                )
        return value

    @staticmethod
    def _validated_timestamp(
        value: Any, label: str, *, optional: bool = False
    ) -> datetime | None:
        if value is None and optional:
            return None
        if not isinstance(value, str):
            raise ValueError(f"task authority {label} must be an ISO timestamp")
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"task authority {label} must be an ISO timestamp") from exc
        if parsed.tzinfo is None:
            raise ValueError(f"task authority {label} must include a timezone")
        return parsed

    @staticmethod
    def _evidence_sha256(evidence: dict[str, Any]) -> str:
        return sha256_text(
            json.dumps(
                evidence, sort_keys=True, separators=(",", ":"), ensure_ascii=False
            )
        )

    @classmethod
    def _origin_approval_evidence(
        cls, origin_contract: dict[str, Any], grant: dict[str, Any]
    ) -> dict[str, Any]:
        matches = [
            item
            for item in origin_contract.get("evidence_records", [])
            if isinstance(item, dict)
            and item.get("id") == grant.get("approval_evidence_id")
        ]
        if len(matches) != 1:
            raise ValueError("task consent grant origin approval event is missing or ambiguous")
        evidence = matches[0]
        if (
            evidence.get("kind") != "task_consent_grant_approval"
            or evidence.get("target_id") != grant.get("grant_id")
            or evidence.get("actor_id") != "Drew"
            or evidence.get("evidence")
            != f"prompt_hash:{grant.get('origin_prompt_hash')}"
        ):
            raise ValueError("task consent grant origin approval event is invalid")
        return evidence

    @staticmethod
    def _grant_issuance_binding_sha256(grant: dict[str, Any]) -> str:
        fields = {
            key: grant[key]
            for key in (
                "grant_id",
                "logical_task_id",
                "origin_contract_id",
                "origin_prompt_hash",
                "scope_sha256",
                "approval_evidence_id",
                "origin_approval_evidence_sha256",
                "grant_nonce",
                "issued_sequence",
                "created_at",
                "git_base_policy_id",
                "git_base_policy_sha256",
            )
        }
        return sha256_text(
            json.dumps(fields, sort_keys=True, separators=(",", ":"))
        )

    @staticmethod
    def _validate_sequence_binding(
        connection: sqlite3.Connection,
        *,
        sequence_id: int,
        authority_kind: str,
        authority_id: str,
        binding_sha256: str,
    ) -> None:
        row = connection.execute(
            "SELECT authority_kind, authority_id, binding_sha256 "
            "FROM task_authority_sequence WHERE sequence_id = ?",
            (sequence_id,),
        ).fetchone()
        if row != (authority_kind, authority_id, binding_sha256):
            raise ValueError("task consent authority issuance sequence binding is invalid")

    @staticmethod
    def _contract_payload_by_id(
        connection: sqlite3.Connection, contract_id: str
    ) -> tuple[dict[str, Any], bool] | None:
        active = connection.execute(
            "SELECT contract_id, status, payload_json FROM active_contracts WHERE contract_id = ?",
            (contract_id,),
        ).fetchone()
        archived = connection.execute(
            "SELECT contract_id, terminal_state, payload_json FROM contract_history WHERE contract_id = ?",
            (contract_id,),
        ).fetchone()
        if active is not None and archived is not None:
            raise ValueError("completion contract is both active and archived")
        row = active or archived
        if row is None:
            return None
        try:
            contract = json.loads(str(row[2]))
        except (json.JSONDecodeError, TypeError) as exc:
            raise ValueError("linked completion contract contains invalid JSON") from exc
        if not isinstance(contract, dict) or contract.get("contract_id") != row[0]:
            raise ValueError("linked completion contract identity is invalid")
        if active is not None:
            if contract.get("status") != row[1]:
                raise ValueError("linked active completion contract status disagrees")
            return contract, False
        if contract.get("terminal_state") != row[1] or archived_contract_errors(contract):
            raise ValueError("linked archived completion contract is not valid terminal history")
        return contract, True

    @classmethod
    def _validate_grant_payload(
        cls,
        connection: sqlite3.Connection,
        grant: dict[str, Any],
        *,
        allow_legacy_schema: bool = False,
        verify_live_policy: bool = False,
        verify_sequence_binding: bool = True,
    ) -> None:
        fields = set(grant)
        schema_version = grant.get("schema_version")
        if schema_version == 1 and allow_legacy_schema:
            required_fields = _LEGACY_TASK_GRANT_REQUIRED_FIELDS
        elif schema_version == 2 and allow_legacy_schema:
            required_fields = _V2_TASK_GRANT_REQUIRED_FIELDS
        else:
            required_fields = _TASK_GRANT_REQUIRED_FIELDS
        if not required_fields.issubset(fields) or fields - (
            required_fields | _TASK_GRANT_OPTIONAL_FIELDS
        ):
            raise ValueError("task consent grant payload fields do not match the schema")
        if schema_version not in ({1, 2, 3} if allow_legacy_schema else {3}):
            raise ValueError("task consent grant schema version is invalid")
        if not re.fullmatch(r"G[a-f0-9]{16}", str(grant.get("grant_id") or "")):
            raise ValueError("task consent grant identifier is invalid")
        for field in ("logical_task_id", "origin_contract_id"):
            value = grant.get(field)
            if not isinstance(value, str) or not value or value != value.strip():
                raise ValueError(f"task consent grant {field} is invalid")
        if not _SHA256_PATTERN.fullmatch(str(grant.get("origin_prompt_hash") or "")):
            raise ValueError("task consent grant origin prompt hash is invalid")
        canonical_scope = canonicalize_task_scope(grant.get("canonical_scope"))
        if canonical_scope != grant.get("canonical_scope"):
            raise ValueError("task consent grant scope is not canonical")
        scope_digest = task_scope_sha256(canonical_scope)
        if grant.get("scope_sha256") != scope_digest:
            raise ValueError("task consent grant scope digest is invalid")
        allowed = grant.get("allowed_local_action_classes")
        if (
            allowed != canonical_scope["allowed_local_action_classes"]
            or not isinstance(allowed, list)
            or not set(allowed).issubset(ALLOWED_LOCAL_ACTION_CLASSES)
        ):
            raise ValueError("task consent grant action classes widen its canonical scope")
        if grant.get("excluded_gated_effect_classes") != list(
            EXCLUDED_GATED_EFFECT_CLASSES
        ):
            raise ValueError("task consent grant gated-effect exclusions are invalid")
        if not re.fullmatch(r"E\d{4,}", str(grant.get("approval_evidence_id") or "")):
            raise ValueError("task consent grant approval evidence identifier is invalid")
        if grant.get("state") not in TASK_GRANT_STATES:
            raise ValueError("task consent grant lifecycle state is invalid")
        revision = grant.get("revision")
        if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
            raise ValueError("task consent grant revision is invalid")
        created_at = cls._validated_timestamp(grant.get("created_at"), "created_at")
        updated_at = cls._validated_timestamp(grant.get("updated_at"), "updated_at")
        optional_times = {
            field: cls._validated_timestamp(grant.get(field), field, optional=True)
            for field in (
            "expires_at",
            "revoked_at",
            "closed_at",
            "expired_at",
            "last_attempt_at",
            )
        }
        if created_at is None or updated_at is None:  # Defensive type narrowing.
            raise ValueError("task consent grant lifecycle timestamps are missing")
        if updated_at < created_at:
            raise ValueError("task consent grant lifecycle timestamps are out of order")
        expires_at = optional_times["expires_at"]
        if expires_at is not None and expires_at < created_at:
            raise ValueError("task consent grant expiry predates grant creation")
        last_attempt_at = optional_times["last_attempt_at"]
        if last_attempt_at is not None and not (
            created_at <= last_attempt_at <= updated_at
        ):
            raise ValueError("task consent grant last attempt timestamp is out of order")

        expected_transition = {
            "revoked": "revoked_at",
            "closed": "closed_at",
            "expired": "expired_at",
        }.get(str(grant.get("state")))
        present_transitions = {
            field for field in ("revoked_at", "closed_at", "expired_at")
            if optional_times[field] is not None
        }
        expected_transitions = {expected_transition} if expected_transition else set()
        if present_transitions != expected_transitions:
            raise ValueError("task consent grant lifecycle timestamps contradict its state")
        if expected_transition is not None:
            transition_at = optional_times[expected_transition]
            if transition_at is None:  # Defensive type narrowing.
                raise ValueError("task consent grant lifecycle transition is missing")
            if not created_at <= transition_at <= updated_at:
                raise ValueError("task consent grant lifecycle transition is out of order")
        if grant.get("state") == "expired":
            expired_at = optional_times["expired_at"]
            if expires_at is None or expired_at is None:
                raise ValueError("expired task consent grant lacks its configured expiry")
            if expires_at > datetime.now(timezone.utc) or expired_at < expires_at:
                raise ValueError("task consent grant was expired before its configured expiry")
        if schema_version in {2, 3}:
            policy = grant.get("git_base_policy")
            if not isinstance(policy, dict):
                raise ValueError("task consent grant Git base policy is missing")
            policy_sha256 = git_base_policy_sha256(policy)
            if (
                grant.get("git_base_policy_sha256") != policy_sha256
                or grant.get("git_base_policy_id") != f"P{policy_sha256[:16]}"
            ):
                raise ValueError("task consent grant Git base policy identity is invalid")
            legacy_policy = bool(
                allow_legacy_schema
                and schema_version == 2
                and policy.get("schema_version") == 1
            )
            validate_git_base_policy_structure(
                canonical_scope,
                policy,
                allow_legacy_schema=legacy_policy,
            )
            if verify_live_policy:
                validate_git_base_policy(
                    canonical_scope,
                    policy,
                    allow_legacy_schema=legacy_policy,
                )
        origin = cls._contract_payload_by_id(
            connection, str(grant["origin_contract_id"])
        )
        if origin is None:
            raise ValueError("task consent grant origin contract is missing")
        origin_contract = origin[0]
        if (
            origin_contract.get("prompt_hash") != grant["origin_prompt_hash"]
            or origin_contract.get("task_consent_approval_intent")
            != {
                "logical_task_id": grant["logical_task_id"],
                "scope_sha256": grant["scope_sha256"],
            }
        ):
            raise ValueError("task consent grant origin binding is invalid")
        approval_evidence = cls._origin_approval_evidence(origin_contract, grant)
        approval_recorded_at = cls._validated_timestamp(
            approval_evidence.get("recorded_at"), "origin approval recorded_at"
        )
        if approval_recorded_at is None or approval_recorded_at > created_at:
            raise ValueError("task consent grant predates its origin approval event")
        if schema_version == 3:
            if not re.fullmatch(r"[a-f0-9]{32}", str(grant.get("grant_nonce") or "")):
                raise ValueError("task consent grant nonce is invalid")
            issued_sequence = grant.get("issued_sequence")
            if (
                isinstance(issued_sequence, bool)
                or not isinstance(issued_sequence, int)
                or issued_sequence < 1
            ):
                raise ValueError("task consent grant issuance sequence is invalid")
            evidence_sha256 = cls._evidence_sha256(approval_evidence)
            if grant.get("origin_approval_evidence_sha256") != evidence_sha256:
                raise ValueError("task consent grant origin approval event digest is invalid")
            if verify_sequence_binding:
                cls._validate_sequence_binding(
                    connection,
                    sequence_id=issued_sequence,
                    authority_kind="grant",
                    authority_id=str(grant["grant_id"]),
                    binding_sha256=cls._grant_issuance_binding_sha256(grant),
                )

    @classmethod
    def _validate_attempt_payload(
        cls,
        connection: sqlite3.Connection,
        attempt: dict[str, Any],
        grant: dict[str, Any],
        *,
        allow_legacy_schema: bool = False,
        registration: bool = False,
        previous: dict[str, Any] | None = None,
        verify_live_base: bool = True,
    ) -> None:
        schema_version = attempt.get("schema_version")
        if schema_version == 1 and allow_legacy_schema:
            expected_fields = _LEGACY_TASK_ATTEMPT_FIELDS
        elif schema_version == 2 and allow_legacy_schema:
            expected_fields = _V2_TASK_ATTEMPT_FIELDS
        else:
            expected_fields = _TASK_ATTEMPT_FIELDS
        if set(attempt) != expected_fields:
            raise ValueError("task attempt payload fields do not match the schema")
        if schema_version not in ({1, 2, 3} if allow_legacy_schema else {3}):
            raise ValueError("task attempt schema version is invalid")
        if not re.fullmatch(r"T[a-f0-9]{16}", str(attempt.get("attempt_id") or "")):
            raise ValueError("task attempt identifier is invalid")
        if (
            attempt.get("grant_id") != grant.get("grant_id")
            or attempt.get("logical_task_id") != grant.get("logical_task_id")
            or attempt.get("scope_sha256") != grant.get("scope_sha256")
        ):
            raise ValueError("task attempt does not match its consent grant")
        for field in (
            "control_plane_task_id_sha256",
            "worker_runtime_id_sha256",
            "worktree_path_sha256",
            "branch_sha256",
            "continuation_prompt_hash",
        ):
            if not _SHA256_PATTERN.fullmatch(str(attempt.get(field) or "")):
                raise ValueError(f"task attempt {field} is invalid")
        for field in ("attempt_number", "worker_generation", "chat_or_context_generation"):
            value = attempt.get(field)
            minimum = 1 if field == "attempt_number" else 0
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"task attempt {field} is invalid")
        revision = attempt.get("revision")
        if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
            raise ValueError("task attempt revision is invalid")
        for field in ("role", "model", "effort", "continuation_contract_id"):
            value = attempt.get(field)
            if not isinstance(value, str) or not value or value != value.strip():
                raise ValueError(f"task attempt {field} is invalid")
        for field in ("base_commit", "base_tree"):
            if not re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", str(attempt.get(field) or "")):
                raise ValueError(f"task attempt {field} is invalid")
        if attempt.get("state") not in TASK_ATTEMPT_STATES:
            raise ValueError("task attempt lifecycle state is invalid")
        created_at = cls._validated_timestamp(attempt.get("created_at"), "created_at")
        updated_at = cls._validated_timestamp(attempt.get("updated_at"), "updated_at")
        finished_at = cls._validated_timestamp(
            attempt.get("finished_at"), "finished_at", optional=True
        )
        if created_at is None or updated_at is None:  # Defensive type narrowing.
            raise ValueError("task attempt lifecycle timestamps are missing")
        if updated_at < created_at:
            raise ValueError("task attempt lifecycle timestamps are out of order")
        terminal = attempt["state"] in _TERMINAL_TASK_ATTEMPT_STATES
        if terminal != (finished_at is not None):
            raise ValueError("task attempt lifecycle completion timestamp is inconsistent")
        if terminal and finished_at != updated_at:
            raise ValueError("task attempt terminal timestamp must equal its update timestamp")
        if registration and (
            attempt.get("state") != "registered"
            or attempt.get("revision") != 0
            or created_at != updated_at
            or finished_at is not None
        ):
            raise ValueError("task attempt registration lifecycle is invalid")
        if previous is not None:
            immutable_fields = _TASK_ATTEMPT_FIELDS - {
                "state",
                "revision",
                "updated_at",
                "finished_at",
            }
            if any(attempt.get(field) != previous.get(field) for field in immutable_fields):
                raise ValueError("task attempt transition changed immutable authority")
            if attempt.get("revision") != int(previous.get("revision", -1)) + 1:
                raise ValueError("task attempt transition revision is invalid")
            previous_updated_at = cls._validated_timestamp(
                previous.get("updated_at"), "previous updated_at"
            )
            if previous_updated_at is None:  # Defensive type narrowing.
                raise ValueError("previous task attempt update timestamp is missing")
            if updated_at < previous_updated_at:
                raise ValueError("task attempt transition timestamps are out of order")
            if attempt.get("state") not in _TASK_ATTEMPT_TRANSITIONS.get(
                str(previous.get("state")), frozenset()
            ):
                raise ValueError("task attempt state transition is not allowed")
        continuation = cls._contract_payload_by_id(
            connection, str(attempt["continuation_contract_id"])
        )
        if continuation is None:
            raise ValueError("task attempt continuation contract is missing")
        continuation_contract, continuation_archived = continuation
        if registration and continuation_archived:
            raise ValueError(
                "task attempt registration requires an active continuation contract"
            )
        if continuation_contract.get("prompt_hash") != attempt["continuation_prompt_hash"]:
            raise ValueError("task attempt continuation binding is invalid")
        if schema_version == 3:
            cls._validate_continuation_binding(
                connection,
                continuation_contract,
                grant,
                attempt=attempt,
                registration=registration,
            )
        elif continuation_contract.get("task_consent_continuation_intent") != {
            "logical_task_id": attempt["logical_task_id"],
            "scope_sha256": attempt["scope_sha256"],
        }:
            raise ValueError("task attempt continuation binding is invalid")
        if schema_version in {2, 3}:
            for field in ("git_base_policy_sha256", "checkout_verification_sha256"):
                if not _SHA256_PATTERN.fullmatch(str(attempt.get(field) or "")):
                    raise ValueError(f"task attempt {field} is invalid")
            if not re.fullmatch(
                r"P[a-f0-9]{16}", str(attempt.get("git_base_policy_id") or "")
            ):
                raise ValueError("task attempt git_base_policy_id is invalid")
            if (
                attempt.get("git_base_policy_id") != grant.get("git_base_policy_id")
                or attempt.get("git_base_policy_sha256")
                != grant.get("git_base_policy_sha256")
            ):
                raise ValueError("task attempt Git base policy binding is invalid")
            validate_persisted_task_attempt_base(
                grant["canonical_scope"],
                grant["git_base_policy"],
                policy_id=str(grant["git_base_policy_id"]),
                expected_policy_sha256=str(grant["git_base_policy_sha256"]),
                attempt=attempt,
                require_live_policy=verify_live_base,
                allow_legacy_policy=bool(
                    allow_legacy_schema
                    and schema_version == 2
                    and grant["git_base_policy"].get("schema_version") == 1
                ),
            )

    @classmethod
    def _validate_continuation_binding(
        cls,
        connection: sqlite3.Connection,
        continuation_contract: dict[str, Any],
        grant: dict[str, Any],
        *,
        attempt: dict[str, Any] | None = None,
        registration: bool = False,
    ) -> dict[str, Any]:
        intent = continuation_contract.get("task_consent_continuation_intent")
        if not isinstance(intent, dict) or set(intent) != TASK_CONSENT_CONTINUATION_INTENT_FIELDS:
            raise ValueError("task attempt continuation authority fields are invalid")
        if (
            task_consent_continuation_binding_sha256(intent)
            != intent.get("continuation_binding_sha256")
        ):
            raise ValueError("task attempt continuation authority digest is invalid")
        expected = {
            "logical_task_id": grant["logical_task_id"],
            "scope_sha256": grant["scope_sha256"],
            "grant_id": grant["grant_id"],
            "grant_nonce": grant["grant_nonce"],
            "grant_created_at": grant["created_at"],
            "grant_issued_sequence": grant["issued_sequence"],
            "origin_contract_id": grant["origin_contract_id"],
            "origin_prompt_hash": grant["origin_prompt_hash"],
            "approval_evidence_id": grant["approval_evidence_id"],
            "origin_approval_evidence_sha256": grant[
                "origin_approval_evidence_sha256"
            ],
            "git_base_policy_id": grant["git_base_policy_id"],
            "git_base_policy_sha256": grant["git_base_policy_sha256"],
            "continuation_contract_id": continuation_contract["contract_id"],
            "continuation_prompt_hash": continuation_contract["prompt_hash"],
            "continuation_created_at": continuation_contract["created_at"],
        }
        for field, value in expected.items():
            if intent.get(field) != value:
                raise ValueError(
                    f"task attempt continuation authority {field} binding is invalid"
                )
        for field in ("grant_revision", "grant_issued_sequence", "continuation_issued_sequence"):
            value = intent.get(field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"task attempt continuation {field} is invalid")
        continuation_created_at = cls._validated_timestamp(
            intent["continuation_created_at"], "continuation created_at"
        )
        grant_created_at = cls._validated_timestamp(
            grant["created_at"], "grant created_at"
        )
        if (
            continuation_created_at is None
            or grant_created_at is None
            or continuation_created_at < grant_created_at
            or intent["continuation_issued_sequence"] <= grant["issued_sequence"]
        ):
            raise ValueError("task attempt continuation does not postdate its grant")
        cls._validate_sequence_binding(
            connection,
            sequence_id=int(intent["continuation_issued_sequence"]),
            authority_kind="continuation",
            authority_id=str(continuation_contract["contract_id"]),
            binding_sha256=str(intent["continuation_binding_sha256"]),
        )
        if registration and intent["grant_revision"] != grant["revision"]:
            raise ValueError("task attempt continuation binds a stale grant revision")
        if attempt is not None:
            if attempt.get("grant_revision_at_registration") != intent["grant_revision"]:
                raise ValueError("task attempt registration revision binding is invalid")
            if attempt.get("continuation_issued_sequence") != intent[
                "continuation_issued_sequence"
            ]:
                raise ValueError("task attempt continuation sequence binding is invalid")
            if attempt.get("continuation_binding_sha256") != intent[
                "continuation_binding_sha256"
            ]:
                raise ValueError("task attempt continuation digest binding is invalid")
            attempt_created_at = cls._validated_timestamp(
                attempt.get("created_at"), "attempt created_at"
            )
            if attempt_created_at is None or attempt_created_at < continuation_created_at:
                raise ValueError("task attempt predates its continuation authority")
            if not registration and grant["revision"] <= intent["grant_revision"]:
                raise ValueError("task attempt continuation was not consumed atomically")
        return intent

    @classmethod
    def _validate_task_authority_rows(
        cls,
        connection: sqlite3.Connection,
    ) -> None:
        try:
            grants: dict[str, dict[str, Any]] = {}
            grant_rows = connection.execute(
                """SELECT grant_id, schema_version, logical_task_id, scope_sha256,
                          origin_contract_id, origin_prompt_hash, state, revision,
                          created_at, updated_at, payload_json
                   FROM task_consent_grants"""
            ).fetchall()
            for row in grant_rows:
                grant = cls._authority_payload_without_digest(
                    row,
                    redundant_fields={
                        "grant_id": 0,
                        "schema_version": 1,
                        "logical_task_id": 2,
                        "scope_sha256": 3,
                        "origin_contract_id": 4,
                        "origin_prompt_hash": 5,
                        "state": 6,
                        "revision": 7,
                        "created_at": 8,
                        "updated_at": 9,
                    },
                    payload_index=10,
                )
                cls._validate_grant_payload(
                    connection, grant, allow_legacy_schema=True
                )
                grants[str(grant["grant_id"])] = grant

            attempts: dict[str, dict[str, Any]] = {}
            attempt_rows = connection.execute(
                """SELECT attempt_id, schema_version, grant_id, logical_task_id,
                          scope_sha256, control_plane_task_id_sha256,
                          worker_runtime_id_sha256, attempt_number, worker_generation,
                          chat_or_context_generation, role, model, effort,
                          worktree_path_sha256, branch_sha256, base_commit, base_tree,
                          state, revision, created_at, updated_at, payload_json
                   FROM task_attempts ORDER BY sequence_id"""
            ).fetchall()
            for row in attempt_rows:
                attempt = cls._authority_payload_without_digest(
                    row,
                    redundant_fields={
                        "attempt_id": 0,
                        "schema_version": 1,
                        "grant_id": 2,
                        "logical_task_id": 3,
                        "scope_sha256": 4,
                        "control_plane_task_id_sha256": 5,
                        "worker_runtime_id_sha256": 6,
                        "attempt_number": 7,
                        "worker_generation": 8,
                        "chat_or_context_generation": 9,
                        "role": 10,
                        "model": 11,
                        "effort": 12,
                        "worktree_path_sha256": 13,
                        "branch_sha256": 14,
                        "base_commit": 15,
                        "base_tree": 16,
                        "state": 17,
                        "revision": 18,
                        "created_at": 19,
                        "updated_at": 20,
                    },
                    payload_index=21,
                )
                grant = grants.get(str(attempt.get("grant_id") or ""))
                if grant is None:
                    raise ValueError("task attempt references a missing grant")
                cls._validate_attempt_payload(
                    connection,
                    attempt,
                    grant,
                    allow_legacy_schema=True,
                    verify_live_base=False,
                )
                attempts[str(attempt["attempt_id"])] = attempt

            for grant in grants.values():
                last_attempt_id = grant.get("last_attempt_id")
                last_contract_id = grant.get("last_continuation_contract_id")
                if (last_attempt_id is None) != (last_contract_id is None):
                    raise ValueError("task consent grant last-attempt binding is incomplete")
                if last_attempt_id is not None:
                    attempt = attempts.get(str(last_attempt_id))
                    if (
                        attempt is None
                        or attempt.get("grant_id") != grant["grant_id"]
                        or attempt.get("continuation_contract_id") != last_contract_id
                    ):
                        raise ValueError("task consent grant last-attempt binding is invalid")
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(
                "legacy task consent authority migration rejected malformed state"
            ) from exc

    @classmethod
    def _migrate_task_authority_schema_v1(
        cls, connection: sqlite3.Connection
    ) -> None:
        """Atomically validate and narrow schema-v1 authority into schema v2.

        The current attached canonical ref is the deterministic forward anchor.
        Every legacy attempt must already be on or ahead of that anchor; ambiguity
        aborts before any row is rewritten.
        """
        try:
            original_grants: dict[str, dict[str, Any]] = {}
            migrated_grants: dict[str, dict[str, Any]] = {}
            grant_rows = connection.execute(
                """SELECT grant_id, schema_version, logical_task_id, scope_sha256,
                          origin_contract_id, origin_prompt_hash, state, revision,
                          created_at, updated_at, authority_sha256, payload_json
                   FROM task_consent_grants ORDER BY grant_id"""
            ).fetchall()
            for row in grant_rows:
                grant = cls._decoded_authority_payload(
                    row,
                    redundant_fields={
                        "grant_id": 0,
                        "schema_version": 1,
                        "logical_task_id": 2,
                        "scope_sha256": 3,
                        "origin_contract_id": 4,
                        "origin_prompt_hash": 5,
                        "state": 6,
                        "revision": 7,
                        "created_at": 8,
                        "updated_at": 9,
                    },
                    authority_index=10,
                    payload_index=11,
                )
                cls._validate_grant_payload(
                    connection, grant, allow_legacy_schema=True
                )
                original_grants[str(grant["grant_id"])] = grant
                if grant["schema_version"] == 1:
                    policy = capture_git_base_policy(grant["canonical_scope"])
                    policy_sha256 = git_base_policy_sha256(policy)
                    grant = {
                        **grant,
                        "schema_version": 2,
                        "git_base_policy": policy,
                        "git_base_policy_id": f"P{policy_sha256[:16]}",
                        "git_base_policy_sha256": policy_sha256,
                    }
                cls._validate_grant_payload(
                    connection, grant, allow_legacy_schema=True
                )
                migrated_grants[str(grant["grant_id"])] = grant

            migrated_attempts: list[tuple[dict[str, Any], dict[str, Any]]] = []
            attempts_by_id: dict[str, dict[str, Any]] = {}
            attempt_rows = connection.execute(
                """SELECT attempt_id, schema_version, grant_id, logical_task_id,
                          scope_sha256, control_plane_task_id_sha256,
                          worker_runtime_id_sha256, attempt_number, worker_generation,
                          chat_or_context_generation, role, model, effort,
                          worktree_path_sha256, branch_sha256, base_commit, base_tree,
                          state, revision, created_at, updated_at, authority_sha256,
                          payload_json
                   FROM task_attempts ORDER BY sequence_id"""
            ).fetchall()
            for row in attempt_rows:
                attempt = cls._decoded_authority_payload(
                    row,
                    redundant_fields={
                        "attempt_id": 0,
                        "schema_version": 1,
                        "grant_id": 2,
                        "logical_task_id": 3,
                        "scope_sha256": 4,
                        "control_plane_task_id_sha256": 5,
                        "worker_runtime_id_sha256": 6,
                        "attempt_number": 7,
                        "worker_generation": 8,
                        "chat_or_context_generation": 9,
                        "role": 10,
                        "model": 11,
                        "effort": 12,
                        "worktree_path_sha256": 13,
                        "branch_sha256": 14,
                        "base_commit": 15,
                        "base_tree": 16,
                        "state": 17,
                        "revision": 18,
                        "created_at": 19,
                        "updated_at": 20,
                    },
                    authority_index=21,
                    payload_index=22,
                )
                original_attempt = attempt
                original_grant = original_grants.get(str(attempt.get("grant_id") or ""))
                migrated_grant = migrated_grants.get(str(attempt.get("grant_id") or ""))
                if original_grant is None or migrated_grant is None:
                    raise ValueError("task attempt references a missing grant")
                cls._validate_attempt_payload(
                    connection,
                    attempt,
                    original_grant,
                    allow_legacy_schema=True,
                    verify_live_base=False,
                )
                was_legacy_attempt = attempt["schema_version"] == 1
                if was_legacy_attempt:
                    attempt = {
                        **attempt,
                        "schema_version": 2,
                        "git_base_policy_id": migrated_grant["git_base_policy_id"],
                        "git_base_policy_sha256": migrated_grant[
                            "git_base_policy_sha256"
                        ],
                    }
                    attempt["checkout_verification_sha256"] = (
                        persisted_task_attempt_checkout_verification_sha256(
                            migrated_grant["canonical_scope"],
                            migrated_grant["git_base_policy"],
                            policy_id=migrated_grant["git_base_policy_id"],
                            expected_policy_sha256=migrated_grant[
                                "git_base_policy_sha256"
                            ],
                            attempt=attempt,
                        )
                    )
                cls._validate_attempt_payload(
                    connection,
                    attempt,
                    migrated_grant,
                    allow_legacy_schema=True,
                    verify_live_base=was_legacy_attempt,
                )
                migrated_attempts.append((original_attempt, attempt))
                attempts_by_id[str(attempt["attempt_id"])] = attempt

            for grant in migrated_grants.values():
                last_attempt_id = grant.get("last_attempt_id")
                last_contract_id = grant.get("last_continuation_contract_id")
                if (last_attempt_id is None) != (last_contract_id is None):
                    raise ValueError("task consent grant last-attempt binding is incomplete")
                if last_attempt_id is not None:
                    attempt = attempts_by_id.get(str(last_attempt_id))
                    if (
                        attempt is None
                        or attempt.get("grant_id") != grant["grant_id"]
                        or attempt.get("continuation_contract_id") != last_contract_id
                    ):
                        raise ValueError("task consent grant last-attempt binding is invalid")

            for grant_id, grant in migrated_grants.items():
                if original_grants[grant_id] == grant:
                    continue
                payload = json.dumps(grant, sort_keys=True, separators=(",", ":"))
                connection.execute(
                    """UPDATE task_consent_grants
                       SET schema_version = 2, authority_sha256 = ?, payload_json = ?
                       WHERE grant_id = ?""",
                    (sha256_text(payload), payload, grant_id),
                )
            for original_attempt, attempt in migrated_attempts:
                if attempt["schema_version"] not in {2, 3}:
                    raise ValueError("task attempt schema migration did not converge")
                if original_attempt == attempt:
                    continue
                payload = json.dumps(attempt, sort_keys=True, separators=(",", ":"))
                connection.execute(
                    """UPDATE task_attempts
                       SET schema_version = 2, authority_sha256 = ?, payload_json = ?
                       WHERE attempt_id = ?""",
                    (sha256_text(payload), payload, attempt["attempt_id"]),
                )
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(
                "task consent authority schema-v1 migration rejected malformed or out-of-policy state"
            ) from exc

    @classmethod
    def _migrate_task_authority_schema_v3(
        cls, connection: sqlite3.Connection
    ) -> None:
        """Validate legacy authority completely before adding v3 causal bindings.

        Consumed v1/v2 continuations can be upgraded because their attempt rows
        already bind them to exactly one grant.  Unconsumed legacy continuation
        contracts are intentionally left unusable: their old prompt did not name
        a grant version or nonce, so migration must not mint new authority from
        them.
        """
        try:
            grant_rows = connection.execute(
                """SELECT grant_id, schema_version, logical_task_id, scope_sha256,
                          origin_contract_id, origin_prompt_hash, state, revision,
                          created_at, updated_at, authority_sha256, payload_json
                   FROM task_consent_grants ORDER BY grant_id"""
            ).fetchall()
            grants: dict[str, dict[str, Any]] = {}
            original_grants: dict[str, dict[str, Any]] = {}
            for row in grant_rows:
                grant = cls._decoded_authority_payload(
                    row,
                    redundant_fields={
                        "grant_id": 0,
                        "schema_version": 1,
                        "logical_task_id": 2,
                        "scope_sha256": 3,
                        "origin_contract_id": 4,
                        "origin_prompt_hash": 5,
                        "state": 6,
                        "revision": 7,
                        "created_at": 8,
                        "updated_at": 9,
                    },
                    authority_index=10,
                    payload_index=11,
                )
                cls._validate_grant_payload(
                    connection, grant, allow_legacy_schema=True
                )
                original_grants[str(grant["grant_id"])] = grant
                grants[str(grant["grant_id"])] = dict(grant)

            attempt_rows = connection.execute(
                """SELECT sequence_id, attempt_id, schema_version, grant_id,
                          logical_task_id, scope_sha256,
                          control_plane_task_id_sha256,
                          worker_runtime_id_sha256, attempt_number,
                          worker_generation, chat_or_context_generation, role,
                          model, effort, worktree_path_sha256, branch_sha256,
                          base_commit, base_tree, state, revision, created_at,
                          updated_at, authority_sha256, payload_json
                   FROM task_attempts ORDER BY sequence_id"""
            ).fetchall()
            original_attempts: list[tuple[int, dict[str, Any]]] = []
            attempts_by_grant: dict[str, list[tuple[int, dict[str, Any]]]] = {}
            for row in attempt_rows:
                attempt = cls._decoded_authority_payload(
                    row,
                    redundant_fields={
                        "attempt_id": 1,
                        "schema_version": 2,
                        "grant_id": 3,
                        "logical_task_id": 4,
                        "scope_sha256": 5,
                        "control_plane_task_id_sha256": 6,
                        "worker_runtime_id_sha256": 7,
                        "attempt_number": 8,
                        "worker_generation": 9,
                        "chat_or_context_generation": 10,
                        "role": 11,
                        "model": 12,
                        "effort": 13,
                        "worktree_path_sha256": 14,
                        "branch_sha256": 15,
                        "base_commit": 16,
                        "base_tree": 17,
                        "state": 18,
                        "revision": 19,
                        "created_at": 20,
                        "updated_at": 21,
                    },
                    authority_index=22,
                    payload_index=23,
                )
                grant = original_grants.get(str(attempt.get("grant_id") or ""))
                if grant is None:
                    raise ValueError("task attempt references a missing grant")
                cls._validate_attempt_payload(
                    connection,
                    attempt,
                    grant,
                    allow_legacy_schema=True,
                    verify_live_base=False,
                )
                original_attempts.append((int(row[0]), attempt))
                attempts_by_grant.setdefault(str(grant["grant_id"]), []).append(
                    (int(row[0]), attempt)
                )

            # Validate the legacy graph before allocating or rewriting any
            # authority.  This is intentionally stricter than the old reader.
            for grant_id, grant in original_grants.items():
                linked = attempts_by_grant.get(grant_id, [])
                last_attempt_id = grant.get("last_attempt_id")
                last_contract_id = grant.get("last_continuation_contract_id")
                last_attempt_at = grant.get("last_attempt_at")
                if not linked:
                    if any(
                        value is not None
                        for value in (last_attempt_id, last_contract_id, last_attempt_at)
                    ):
                        raise ValueError(
                            "task consent grant has dangling last-attempt authority"
                        )
                else:
                    last = linked[-1][1]
                    if (
                        last_attempt_id != last["attempt_id"]
                        or last_contract_id != last["continuation_contract_id"]
                        or last_attempt_at is None
                    ):
                        raise ValueError(
                            "task consent grant last-attempt binding is invalid"
                        )
                    if int(grant["revision"]) < len(linked):
                        raise ValueError(
                            "task consent grant revision predates linked attempts"
                        )

            migrated_grants: dict[str, dict[str, Any]] = {}
            for grant_id, grant in grants.items():
                if grant["schema_version"] == 3:
                    migrated_grants[grant_id] = grant
                    continue
                upgraded_policy = upgrade_git_base_policy(
                    grant["canonical_scope"], grant["git_base_policy"]
                )
                upgraded_policy_sha256 = git_base_policy_sha256(
                    upgraded_policy
                )
                approval = cls._origin_approval_evidence(
                    cls._contract_payload_by_id(
                        connection, str(grant["origin_contract_id"])
                    )[0],
                    grant,
                )
                grant = {
                    **grant,
                    "schema_version": 3,
                    "git_base_policy": upgraded_policy,
                    "git_base_policy_id": f"P{upgraded_policy_sha256[:16]}",
                    "git_base_policy_sha256": upgraded_policy_sha256,
                    "grant_nonce": sha256_text(
                        "task-consent-v3-nonce\0"
                        + json.dumps(grant, sort_keys=True, separators=(",", ":"))
                    )[:32],
                    "origin_approval_evidence_sha256": cls._evidence_sha256(
                        approval
                    ),
                }
                sequence = connection.execute(
                    "INSERT INTO task_authority_sequence("
                    "authority_kind, authority_id, binding_sha256) VALUES (?, ?, ?)",
                    ("grant", grant_id, "0" * 64),
                ).lastrowid
                if sequence is None:
                    raise RuntimeError(
                        "task consent grant migration sequence allocation failed"
                    )
                grant["issued_sequence"] = int(sequence)
                connection.execute(
                    "UPDATE task_authority_sequence SET binding_sha256 = ? "
                    "WHERE sequence_id = ? AND authority_id = ?",
                    (
                        cls._grant_issuance_binding_sha256(grant),
                        sequence,
                        grant_id,
                    ),
                )
                migrated_grants[grant_id] = grant

            migrated_attempts: list[tuple[int, dict[str, Any]]] = []
            for grant_id, linked in attempts_by_grant.items():
                grant = migrated_grants[grant_id]
                for registration_revision, (row_sequence, legacy_attempt) in enumerate(
                    linked
                ):
                    if legacy_attempt["schema_version"] == 3:
                        migrated_attempts.append((row_sequence, legacy_attempt))
                        continue
                    loaded = cls._contract_payload_by_id(
                        connection,
                        str(legacy_attempt["continuation_contract_id"]),
                    )
                    if loaded is None:
                        raise ValueError(
                            "task attempt continuation contract is missing"
                        )
                    continuation, archived = loaded
                    legacy_intent = continuation.get(
                        "task_consent_continuation_intent"
                    )
                    if legacy_intent != {
                        "logical_task_id": grant["logical_task_id"],
                        "scope_sha256": grant["scope_sha256"],
                    }:
                        raise ValueError(
                            "legacy task attempt continuation binding is invalid"
                        )
                    continuation_created_at = cls._validated_timestamp(
                        continuation.get("created_at"),
                        "continuation created_at",
                    )
                    grant_created_at = cls._validated_timestamp(
                        grant.get("created_at"), "grant created_at"
                    )
                    attempt_created_at = cls._validated_timestamp(
                        legacy_attempt.get("created_at"), "attempt created_at"
                    )
                    if (
                        continuation_created_at is None
                        or grant_created_at is None
                        or attempt_created_at is None
                        or continuation_created_at < grant_created_at
                        or attempt_created_at < continuation_created_at
                    ):
                        raise ValueError(
                            "legacy task attempt continuation causality is invalid"
                        )
                    sequence = connection.execute(
                        "INSERT INTO task_authority_sequence("
                        "authority_kind, authority_id, binding_sha256) "
                        "VALUES (?, ?, ?)",
                        (
                            "continuation",
                            continuation["contract_id"],
                            "0" * 64,
                        ),
                    ).lastrowid
                    if sequence is None:
                        raise RuntimeError(
                            "task consent continuation migration sequence allocation failed"
                        )
                    intent = {
                        "logical_task_id": grant["logical_task_id"],
                        "scope_sha256": grant["scope_sha256"],
                        "grant_id": grant["grant_id"],
                        "grant_revision": registration_revision,
                        "grant_nonce": grant["grant_nonce"],
                        "grant_created_at": grant["created_at"],
                        "grant_issued_sequence": grant["issued_sequence"],
                        "origin_contract_id": grant["origin_contract_id"],
                        "origin_prompt_hash": grant["origin_prompt_hash"],
                        "approval_evidence_id": grant["approval_evidence_id"],
                        "origin_approval_evidence_sha256": grant[
                            "origin_approval_evidence_sha256"
                        ],
                        "git_base_policy_id": grant["git_base_policy_id"],
                        "git_base_policy_sha256": grant[
                            "git_base_policy_sha256"
                        ],
                        "continuation_contract_id": continuation["contract_id"],
                        "continuation_prompt_hash": continuation["prompt_hash"],
                        "continuation_created_at": continuation["created_at"],
                        "continuation_issued_sequence": int(sequence),
                    }
                    intent["continuation_binding_sha256"] = (
                        task_consent_continuation_binding_sha256(intent)
                    )
                    connection.execute(
                        "UPDATE task_authority_sequence SET binding_sha256 = ? "
                        "WHERE sequence_id = ? AND authority_id = ?",
                        (
                            intent["continuation_binding_sha256"],
                            sequence,
                            continuation["contract_id"],
                        ),
                    )
                    continuation = {
                        **continuation,
                        "task_consent_continuation_intent": intent,
                    }
                    encoded_contract = json.dumps(
                        continuation, sort_keys=True
                    )
                    table = "contract_history" if archived else "active_contracts"
                    updated = connection.execute(
                        f"UPDATE {table} SET payload_json = ? WHERE contract_id = ?",  # noqa: S608
                        (encoded_contract, continuation["contract_id"]),
                    )
                    if updated.rowcount != 1:
                        raise ValueError(
                            "legacy continuation contract changed during migration"
                        )
                    attempt = {
                        **legacy_attempt,
                        "schema_version": 3,
                        "git_base_policy_id": grant["git_base_policy_id"],
                        "git_base_policy_sha256": grant[
                            "git_base_policy_sha256"
                        ],
                        "grant_revision_at_registration": registration_revision,
                        "continuation_issued_sequence": int(sequence),
                        "continuation_binding_sha256": intent[
                            "continuation_binding_sha256"
                        ],
                    }
                    attempt["checkout_verification_sha256"] = (
                        persisted_task_attempt_checkout_verification_sha256(
                            grant["canonical_scope"],
                            grant["git_base_policy"],
                            policy_id=grant["git_base_policy_id"],
                            expected_policy_sha256=grant[
                                "git_base_policy_sha256"
                            ],
                            attempt=attempt,
                            require_live_policy=False,
                        )
                    )
                    cls._validate_continuation_binding(
                        connection, continuation, grant, attempt=attempt
                    )
                    migrated_attempts.append((row_sequence, attempt))

            for grant_id, grant in migrated_grants.items():
                if original_grants[grant_id] == grant:
                    continue
                cls._validate_grant_payload(connection, grant)
                payload = json.dumps(
                    grant, sort_keys=True, separators=(",", ":")
                )
                updated = connection.execute(
                    """UPDATE task_consent_grants
                       SET schema_version = 3, authority_sha256 = ?,
                           payload_json = ?, grant_nonce = ?, issued_sequence = ?
                       WHERE grant_id = ?""",
                    (
                        sha256_text(payload),
                        payload,
                        grant["grant_nonce"],
                        grant["issued_sequence"],
                        grant_id,
                    ),
                )
                if updated.rowcount != 1:
                    raise ValueError(
                        "task consent grant changed during schema-v3 migration"
                    )

            for row_sequence, attempt in migrated_attempts:
                if attempt["schema_version"] != 3:
                    continue
                payload = json.dumps(
                    attempt, sort_keys=True, separators=(",", ":")
                )
                updated = connection.execute(
                    """UPDATE task_attempts
                       SET schema_version = 3, authority_sha256 = ?, payload_json = ?,
                           continuation_contract_id = ?,
                           continuation_issued_sequence = ?
                       WHERE sequence_id = ?""",
                    (
                        sha256_text(payload),
                        payload,
                        attempt["continuation_contract_id"],
                        attempt["continuation_issued_sequence"],
                        row_sequence,
                    ),
                )
                if updated.rowcount != 1:
                    raise ValueError(
                        "task attempt changed during schema-v3 migration"
                    )

            for grant in migrated_grants.values():
                cls._validate_grant_payload(connection, grant)
                cls._validate_grant_graph(connection, grant)
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(
                "task consent authority schema-v3 migration rejected malformed or ambiguous state"
            ) from exc

    def _initialize_database(self) -> None:
        required_columns = {
            "task_consent_grants": {
                "grant_id", "schema_version", "logical_task_id", "scope_sha256",
                "origin_contract_id", "origin_prompt_hash", "state", "revision",
                "payload_json", "created_at", "updated_at",
            },
            "task_attempts": {
                "sequence_id", "attempt_id", "schema_version", "grant_id",
                "logical_task_id", "scope_sha256", "control_plane_task_id_sha256",
                "worker_runtime_id_sha256", "attempt_number", "worker_generation",
                "chat_or_context_generation", "role", "model", "effort",
                "worktree_path_sha256", "branch_sha256", "base_commit", "base_tree",
                "state", "revision", "payload_json", "created_at", "updated_at",
            },
        }
        with self._db() as connection:
            existing_tables = {
                str(row[0])
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
            for table, expected in required_columns.items():
                if table not in existing_tables:
                    continue
                actual = {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}
                if not expected.issubset(actual):
                    raise RuntimeError(f"completion state has an incompatible {table} schema")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS active_contracts (
                    session_key TEXT PRIMARY KEY,
                    harness TEXT NOT NULL,
                    session_id_hash TEXT NOT NULL,
                    contract_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS contract_history (
                    contract_id TEXT PRIMARY KEY,
                    harness TEXT NOT NULL,
                    session_id_hash TEXT NOT NULL,
                    terminal_state TEXT,
                    payload_json TEXT NOT NULL,
                    archived_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    contract_id TEXT,
                    harness TEXT,
                    event TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_events_contract ON events(contract_id, id);
                CREATE INDEX IF NOT EXISTS idx_events_harness ON events(harness, id);
                CREATE TABLE IF NOT EXISTS task_authority_sequence (
                    sequence_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    authority_kind TEXT NOT NULL,
                    authority_id TEXT NOT NULL UNIQUE,
                    binding_sha256 TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS task_consent_grants (
                    grant_id TEXT PRIMARY KEY,
                    schema_version INTEGER NOT NULL,
                    logical_task_id TEXT NOT NULL,
                    scope_sha256 TEXT NOT NULL,
                    origin_contract_id TEXT NOT NULL,
                    origin_prompt_hash TEXT NOT NULL,
                    state TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    authority_sha256 TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                    ,grant_nonce TEXT
                    ,issued_sequence INTEGER
                );
                CREATE INDEX IF NOT EXISTS idx_task_grants_logical
                    ON task_consent_grants(logical_task_id, created_at);
                CREATE UNIQUE INDEX IF NOT EXISTS idx_task_grants_one_active_logical
                    ON task_consent_grants(logical_task_id) WHERE state = 'active';
                CREATE TABLE IF NOT EXISTS task_attempts (
                    sequence_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    attempt_id TEXT NOT NULL UNIQUE,
                    schema_version INTEGER NOT NULL,
                    grant_id TEXT NOT NULL,
                    logical_task_id TEXT NOT NULL,
                    scope_sha256 TEXT NOT NULL,
                    control_plane_task_id_sha256 TEXT NOT NULL,
                    worker_runtime_id_sha256 TEXT NOT NULL,
                    attempt_number INTEGER NOT NULL,
                    worker_generation INTEGER NOT NULL,
                    chat_or_context_generation INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    model TEXT NOT NULL,
                    effort TEXT NOT NULL,
                    worktree_path_sha256 TEXT NOT NULL,
                    branch_sha256 TEXT NOT NULL,
                    base_commit TEXT NOT NULL,
                    base_tree TEXT NOT NULL,
                    state TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    authority_sha256 TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    continuation_contract_id TEXT,
                    continuation_issued_sequence INTEGER,
                    FOREIGN KEY(grant_id) REFERENCES task_consent_grants(grant_id)
                );
                CREATE INDEX IF NOT EXISTS idx_task_attempts_grant
                    ON task_attempts(grant_id, sequence_id);
                CREATE UNIQUE INDEX IF NOT EXISTS idx_task_attempts_identity
                    ON task_attempts(
                        grant_id,
                        control_plane_task_id_sha256,
                        worker_runtime_id_sha256,
                        attempt_number,
                        worker_generation,
                        chat_or_context_generation
                    );
                """
            )
            connection.execute("BEGIN IMMEDIATE")
            columns = {row[1] for row in connection.execute("PRAGMA table_info(active_contracts)")}
            if "revision" not in columns:
                connection.execute("ALTER TABLE active_contracts ADD COLUMN revision INTEGER NOT NULL DEFAULT 0")
            grant_columns = {
                row[1]
                for row in connection.execute(
                    "PRAGMA table_info(task_consent_grants)"
                )
            }
            if "grant_nonce" not in grant_columns:
                connection.execute(
                    "ALTER TABLE task_consent_grants ADD COLUMN grant_nonce TEXT"
                )
            if "issued_sequence" not in grant_columns:
                connection.execute(
                    "ALTER TABLE task_consent_grants ADD COLUMN issued_sequence INTEGER"
                )
            attempt_columns = {
                row[1]
                for row in connection.execute("PRAGMA table_info(task_attempts)")
            }
            if "continuation_contract_id" not in attempt_columns:
                connection.execute(
                    "ALTER TABLE task_attempts ADD COLUMN continuation_contract_id TEXT"
                )
            if "continuation_issued_sequence" not in attempt_columns:
                connection.execute(
                    "ALTER TABLE task_attempts ADD COLUMN continuation_issued_sequence INTEGER"
                )
            legacy_authority_tables: list[str] = []
            for table in ("task_consent_grants", "task_attempts"):
                columns = {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}
                if "authority_sha256" not in columns:
                    legacy_authority_tables.append(table)
            if legacy_authority_tables:
                self._validate_task_authority_rows(connection)
            for table in legacy_authority_tables:
                connection.execute(f"ALTER TABLE {table} ADD COLUMN authority_sha256 TEXT")
                rows = connection.execute(
                    f"SELECT rowid, payload_json FROM {table}"  # noqa: S608
                ).fetchall()
                for rowid, payload_json in rows:
                    connection.execute(
                        f"UPDATE {table} SET authority_sha256 = ? WHERE rowid = ?",  # noqa: S608
                        (sha256_text(str(payload_json)), rowid),
                    )
            for table, expected in required_columns.items():
                actual = {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}
                if not (expected | {"authority_sha256"}).issubset(actual):
                    raise RuntimeError(f"completion state has an incompatible {table} schema")
            self._migrate_task_authority_schema_v1(connection)
            self._migrate_task_authority_schema_v3(connection)
            connection.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_task_grants_issued_sequence "
                "ON task_consent_grants(issued_sequence)"
            )
            connection.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_task_attempts_continuation "
                "ON task_attempts(continuation_contract_id)"
            )
            connection.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_task_attempts_continuation_sequence "
                "ON task_attempts(continuation_issued_sequence)"
            )
            self._reconcile_successful_task_grants(connection)

    @staticmethod
    def _session_key(harness: str, session_id: str) -> str:
        harness = normalize_harness(harness)
        if session_id.startswith("hash:"):
            session_hash = session_id[5:]
            if not re.fullmatch(r"[a-f0-9]{16}", session_hash):
                raise ValueError("invalid hashed session identifier")
            return f"{harness}:{session_hash}"
        return f"{harness}:{safe_id(session_id, 'session')}"

    def contract_path(self, harness: str, session_id: str) -> Path:
        harness = normalize_harness(harness)
        if session_id.startswith("hash:"):
            session_hash = session_id[5:]
            if not re.fullmatch(r"[a-f0-9]{16}", session_hash):
                raise ValueError("invalid hashed session identifier")
        else:
            session_hash = safe_id(session_id, "session")
        return self.active_dir / f"{harness}-{session_hash}.json"

    def save(self, contract: dict[str, Any], raw_session_id: str) -> Path:
        harness = normalize_harness(str(contract["harness"]))
        contract["harness"] = harness
        contract["updated_at"] = utc_now()
        path = self.contract_path(harness, raw_session_id)
        session_key = self._session_key(harness, raw_session_id)
        with self._db() as connection:
            row = connection.execute(
                "SELECT revision FROM active_contracts WHERE session_key = ?", (session_key,)
            ).fetchone()
            expected = int(contract.get("revision", 0))
            if row is None:
                contract["revision"] = 0
                payload = json.dumps(contract, sort_keys=True)
                connection.execute(
                    """INSERT INTO active_contracts(
                        session_key, harness, session_id_hash, contract_id, status, payload_json, updated_at, revision
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (session_key, harness, str(contract["session_id_hash"]), str(contract["contract_id"]),
                     str(contract["status"]), payload, str(contract["updated_at"]), 0),
                )
            else:
                current = int(row[0])
                if current != expected:
                    raise ConcurrentContractUpdate(
                        f"stale contract revision: expected {expected}, current {current}"
                    )
                contract["revision"] = current + 1
                payload = json.dumps(contract, sort_keys=True)
                updated = connection.execute(
                    """UPDATE active_contracts SET contract_id=?, status=?, payload_json=?, updated_at=?, revision=?
                       WHERE session_key=? AND revision=?""",
                    (str(contract["contract_id"]), str(contract["status"]), payload,
                     str(contract["updated_at"]), current + 1, session_key, current),
                )
                if updated.rowcount != 1:
                    raise ConcurrentContractUpdate("contract changed during update")
        atomic_write_json(path, contract)
        return path

    def load(self, harness: str, session_id: str) -> dict[str, Any] | None:
        harness = normalize_harness(harness)
        with self._db() as connection:
            row = connection.execute(
                "SELECT payload_json, revision FROM active_contracts WHERE session_key = ?",
                (self._session_key(harness, session_id),),
            ).fetchone()
        if not row:
            return None
        try:
            value = json.loads(row[0])
        except json.JSONDecodeError:
            return None
        if isinstance(value, dict):
            value.setdefault("revision", int(row[1]))
            return value
        return None

    def load_by_contract_id(self, contract_id: str) -> tuple[dict[str, Any], str, str] | None:
        with self._db() as connection:
            row = connection.execute(
                "SELECT harness, session_id_hash, payload_json, revision FROM active_contracts WHERE contract_id = ?",
                (contract_id,),
            ).fetchone()
        if not row:
            return None
        try:
            value = json.loads(row[2])
        except json.JSONDecodeError:
            return None
        if not isinstance(value, dict):
            return None
        value.setdefault("revision", int(row[3]))
        return value, str(row[0]), f"hash:{row[1]}"

    @staticmethod
    def _decoded_authority_payload(
        row: sqlite3.Row | tuple[Any, ...],
        *,
        redundant_fields: dict[str, int],
        payload_index: int,
        authority_index: int,
    ) -> dict[str, Any]:
        payload_text = str(row[payload_index])
        if not re.fullmatch(r"[a-f0-9]{64}", str(row[authority_index] or "")):
            raise ValueError("completion consent authority integrity digest is missing or invalid")
        if sha256_text(payload_text) != row[authority_index]:
            raise ValueError("completion consent authority integrity digest does not match payload")
        try:
            value = json.loads(payload_text)
        except (json.JSONDecodeError, TypeError) as exc:
            raise ValueError("completion consent authority contains invalid JSON") from exc
        if not isinstance(value, dict):
            raise ValueError("completion consent authority payload must be an object")
        for field, index in redundant_fields.items():
            if value.get(field) != row[index]:
                raise ValueError(
                    f"completion consent authority row and payload disagree for {field}"
                )
        return value

    @classmethod
    def _validated_grant_by_id(
        cls,
        connection: sqlite3.Connection,
        grant_id: str,
        *,
        verify_live_policy: bool = True,
    ) -> dict[str, Any] | None:
        row = connection.execute(
            """SELECT grant_id, schema_version, logical_task_id, scope_sha256,
                      origin_contract_id, origin_prompt_hash, state, revision,
                      created_at, updated_at, authority_sha256, payload_json
               FROM task_consent_grants WHERE grant_id = ?""",
            (grant_id,),
        ).fetchone()
        if row is None:
            return None
        grant = cls._decoded_authority_payload(
            row,
            redundant_fields={
                "grant_id": 0,
                "schema_version": 1,
                "logical_task_id": 2,
                "scope_sha256": 3,
                "origin_contract_id": 4,
                "origin_prompt_hash": 5,
                "state": 6,
                "revision": 7,
                "created_at": 8,
                "updated_at": 9,
            },
            authority_index=10,
            payload_index=11,
        )
        cls._validate_grant_payload(
            connection,
            grant,
            verify_live_policy=verify_live_policy and grant.get("state") == "active",
        )
        cls._validate_grant_graph(connection, grant)
        return grant

    def create_task_consent_grant(self, grant: dict[str, Any]) -> dict[str, Any]:
        created = dict(grant)
        try:
            with self._db() as connection:
                connection.execute("BEGIN IMMEDIATE")
                origin = self._contract_payload_by_id(
                    connection, str(created.get("origin_contract_id") or "")
                )
                if origin is None:
                    raise ValueError("task consent grant origin contract is missing")
                approval_evidence = self._origin_approval_evidence(origin[0], created)
                created["origin_approval_evidence_sha256"] = self._evidence_sha256(
                    approval_evidence
                )
                # Validate the complete candidate before allocating its durable
                # authority identity.  The sequence value is overwritten with
                # the real allocation below; only its not-yet-persisted row
                # binding is deferred.  This keeps malformed lifecycle or
                # origin authority from being masked by an identity conflict.
                created["issued_sequence"] = 1
                self._validate_grant_payload(
                    connection,
                    created,
                    verify_live_policy=True,
                    verify_sequence_binding=False,
                )
                sequence = connection.execute(
                    "INSERT INTO task_authority_sequence("
                    "authority_kind, authority_id, binding_sha256) VALUES (?, ?, ?)",
                    ("grant", created["grant_id"], "0" * 64),
                ).lastrowid
                if sequence is None:
                    raise RuntimeError("task consent grant sequence allocation failed")
                created["issued_sequence"] = int(sequence)
                issuance_binding = self._grant_issuance_binding_sha256(created)
                connection.execute(
                    "UPDATE task_authority_sequence SET binding_sha256 = ? "
                    "WHERE sequence_id = ? AND authority_id = ?",
                    (issuance_binding, sequence, created["grant_id"]),
                )
                self._validate_grant_payload(
                    connection, created, verify_live_policy=True
                )
                payload = json.dumps(created, sort_keys=True, separators=(",", ":"))
                authority_sha256 = sha256_text(payload)
                connection.execute(
                    """INSERT INTO task_consent_grants(
                        grant_id, schema_version, logical_task_id, scope_sha256,
                        origin_contract_id, origin_prompt_hash, state, revision,
                        authority_sha256, payload_json, created_at, updated_at,
                        grant_nonce, issued_sequence
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        created["grant_id"], int(created["schema_version"]), created["logical_task_id"],
                        created["scope_sha256"], created["origin_contract_id"], created["origin_prompt_hash"],
                        created["state"], int(created["revision"]), authority_sha256, payload,
                        created["created_at"], created["updated_at"],
                        created["grant_nonce"], created["issued_sequence"],
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise ValueError("an active grant or grant identity already exists for this logical task") from exc
        return created

    def task_consent_grant(
        self, grant_id: str, *, verify_live_policy: bool = True
    ) -> dict[str, Any] | None:
        with self._db() as connection:
            return self._validated_grant_by_id(
                connection,
                grant_id,
                verify_live_policy=verify_live_policy,
            )

    def issue_task_consent_continuation(
        self,
        request: dict[str, Any],
        *,
        contract_id: str,
        prompt_hash: str,
        created_at: str,
    ) -> dict[str, Any]:
        if set(request) != {
            "logical_task_id",
            "scope_sha256",
            "grant_id",
            "grant_revision",
            "grant_nonce",
        }:
            raise ValueError("task consent continuation request fields are invalid")
        with self._db() as connection:
            connection.execute("BEGIN IMMEDIATE")
            grant = self._validated_grant_by_id(
                connection, str(request["grant_id"]), verify_live_policy=True
            )
            if grant is None:
                raise ValueError("task consent continuation grant is missing")
            if grant.get("state") != "active":
                raise ValueError("task consent continuation grant is not active")
            expires_at = grant.get("expires_at")
            if expires_at and datetime.fromisoformat(
                str(expires_at).replace("Z", "+00:00")
            ) <= datetime.now(timezone.utc):
                raise ValueError("task consent continuation grant is expired")
            expected_request = {
                "logical_task_id": grant["logical_task_id"],
                "scope_sha256": grant["scope_sha256"],
                "grant_id": grant["grant_id"],
                "grant_revision": grant["revision"],
                "grant_nonce": grant["grant_nonce"],
            }
            if request != expected_request:
                raise ValueError(
                    "task consent continuation request does not match the active grant version"
                )
            sequence = connection.execute(
                "INSERT INTO task_authority_sequence("
                "authority_kind, authority_id, binding_sha256) VALUES (?, ?, ?)",
                ("continuation", contract_id, "0" * 64),
            ).lastrowid
            if sequence is None:
                raise RuntimeError("task consent continuation sequence allocation failed")
            intent = {
                **request,
                "grant_created_at": grant["created_at"],
                "grant_issued_sequence": grant["issued_sequence"],
                "origin_contract_id": grant["origin_contract_id"],
                "origin_prompt_hash": grant["origin_prompt_hash"],
                "approval_evidence_id": grant["approval_evidence_id"],
                "origin_approval_evidence_sha256": grant[
                    "origin_approval_evidence_sha256"
                ],
                "git_base_policy_id": grant["git_base_policy_id"],
                "git_base_policy_sha256": grant["git_base_policy_sha256"],
                "continuation_contract_id": contract_id,
                "continuation_prompt_hash": prompt_hash,
                "continuation_created_at": created_at,
                "continuation_issued_sequence": int(sequence),
            }
            intent["continuation_binding_sha256"] = (
                task_consent_continuation_binding_sha256(intent)
            )
            connection.execute(
                "UPDATE task_authority_sequence SET binding_sha256 = ? "
                "WHERE sequence_id = ? AND authority_id = ?",
                (intent["continuation_binding_sha256"], sequence, contract_id),
            )
            contract = {
                "contract_id": contract_id,
                "prompt_hash": prompt_hash,
                "created_at": created_at,
                "task_consent_continuation_intent": intent,
            }
            self._validate_continuation_binding(
                connection, contract, grant, registration=True
            )
            return intent

    def transition_task_consent_grant(
        self,
        grant_id: str,
        *,
        state: str,
        expected_revision: int,
        reason: str,
        timestamp_field: str,
    ) -> dict[str, Any]:
        if state not in TASK_GRANT_STATES - {"active"}:
            raise ValueError(f"invalid task consent grant state: {state}")
        expected_timestamp_field = {
            "revoked": "revoked_at",
            "closed": "closed_at",
            "expired": "expired_at",
        }[state]
        if timestamp_field != expected_timestamp_field:
            raise ValueError("task consent grant transition timestamp does not match its state")
        with self._db() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """SELECT grant_id, schema_version, logical_task_id, scope_sha256,
                          origin_contract_id, origin_prompt_hash, state, revision,
                          created_at, updated_at, authority_sha256, payload_json
                   FROM task_consent_grants WHERE grant_id = ?""",
                (grant_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"unknown task consent grant: {grant_id}")
            # A moved canonical ref invalidates continued use of the grant, but
            # must not prevent an exact, monotonic terminal safety transition.
            # The durable payload, issuance binding, linked-attempt graph,
            # active state, and optimistic revision are still validated here.
            grant = self._validated_grant_by_id(
                connection, grant_id, verify_live_policy=False
            )
            if grant is None:
                raise KeyError(f"unknown task consent grant: {grant_id}")
            current_revision = int(row[7])
            if current_revision != expected_revision:
                raise ValueError(
                    f"stale grant revision: expected {expected_revision}, current {current_revision}"
                )
            if grant.get("state") != "active":
                raise ValueError("task consent grant is not active")
            now = utc_now()
            grant["state"] = state
            grant["revision"] = current_revision + 1
            grant["updated_at"] = now
            grant[timestamp_field] = now
            grant["state_reason"] = reason
            self._validate_grant_payload(connection, grant)
            payload = json.dumps(grant, sort_keys=True, separators=(",", ":"))
            authority_sha256 = sha256_text(payload)
            updated = connection.execute(
                """UPDATE task_consent_grants
                   SET state = ?, revision = ?, authority_sha256 = ?, payload_json = ?, updated_at = ?
                   WHERE grant_id = ? AND revision = ? AND state = 'active'""",
                (
                    state, current_revision + 1, authority_sha256, payload, now,
                    grant_id, current_revision,
                ),
            )
            if updated.rowcount != 1:
                raise ValueError("task consent grant changed during transition")
        return grant

    def register_task_attempt(
        self,
        attempt: dict[str, Any],
        *,
        expected_grant_revision: int,
        verified_checkout: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        try:
            with self._db() as connection:
                connection.execute("BEGIN IMMEDIATE")
                grant = self._validated_grant_by_id(
                    connection,
                    str(attempt["grant_id"]),
                    verify_live_policy=True,
                )
                if grant is None:
                    raise ValueError("task consent grant is missing")

                # BEGIN IMMEDIATE serializes classification with insertion.  A
                # consumed continuation is either an exact replay of its one
                # registered attempt or a deterministic domain denial; no
                # contender is allowed to fall through to a SQLite exception.
                linked_attempts = self._validate_grant_graph(connection, grant)
                immutable_replay_fields = _TASK_ATTEMPT_FIELDS - {
                    "state",
                    "revision",
                    "created_at",
                    "updated_at",
                    "finished_at",
                }
                bound = next(
                    (
                        item
                        for item in linked_attempts
                        if item["continuation_contract_id"]
                        == attempt["continuation_contract_id"]
                    ),
                    None,
                )
                if bound is not None:
                    exact_replay = (
                        expected_grant_revision
                        == bound["grant_revision_at_registration"]
                        and all(
                            bound.get(field) == attempt.get(field)
                            for field in immutable_replay_fields
                        )
                    )
                    if exact_replay:
                        return dict(bound)
                    raise ValueError(
                        "task consent continuation is already bound to an attempt"
                    )
                if any(
                    item["attempt_id"] == attempt["attempt_id"]
                    for item in linked_attempts
                ):
                    raise ValueError("attempt identity was already registered")
                identity = (
                    attempt["control_plane_task_id_sha256"],
                    attempt["worker_runtime_id_sha256"],
                    attempt["attempt_number"],
                    attempt["worker_generation"],
                    attempt["chat_or_context_generation"],
                )
                if any(
                    (
                        item["control_plane_task_id_sha256"],
                        item["worker_runtime_id_sha256"],
                        item["attempt_number"],
                        item["worker_generation"],
                        item["chat_or_context_generation"],
                    )
                    == identity
                    for item in linked_attempts
                ):
                    raise ValueError("attempt identity was already registered")

                current_revision = int(grant["revision"])
                if current_revision != expected_grant_revision:
                    raise ValueError(
                        f"stale grant revision: expected {expected_grant_revision}, current {current_revision}"
                    )
                if grant.get("state") != "active":
                    raise ValueError("task consent grant is not active")
                expires_at = grant.get("expires_at")
                if expires_at and datetime.fromisoformat(str(expires_at).replace("Z", "+00:00")) <= datetime.now(timezone.utc):
                    raise ValueError("task consent grant is expired")
                if (
                    grant.get("logical_task_id") != attempt.get("logical_task_id")
                    or grant.get("scope_sha256") != attempt.get("scope_sha256")
                ):
                    raise ValueError("task attempt does not match the grant logical task and exact scope")

                self._validate_attempt_payload(
                    connection, attempt, grant, registration=True
                )
                if verified_checkout is None:
                    raise ValueError(
                        "task attempt registration requires kernel-verified checkout input"
                    )
                checkout_digest = verify_task_attempt_checkout(
                    grant["canonical_scope"],
                    verified_checkout,
                    git_base_policy=grant["git_base_policy"],
                    git_base_policy_id=grant["git_base_policy_id"],
                    expected_git_base_policy_sha256=grant[
                        "git_base_policy_sha256"
                    ],
                )
                if checkout_digest != attempt["checkout_verification_sha256"]:
                    raise ValueError(
                        "task attempt checkout changed after kernel verification"
                    )
                attempt_payload = json.dumps(attempt, sort_keys=True, separators=(",", ":"))
                attempt_authority_sha256 = sha256_text(attempt_payload)
                connection.execute(
                    """INSERT INTO task_attempts(
                        attempt_id, schema_version, grant_id, logical_task_id, scope_sha256,
                        control_plane_task_id_sha256, worker_runtime_id_sha256, attempt_number,
                        worker_generation, chat_or_context_generation, role, model, effort,
                        worktree_path_sha256, branch_sha256, base_commit, base_tree, state,
                        revision, authority_sha256, payload_json, created_at, updated_at,
                        continuation_contract_id, continuation_issued_sequence
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        attempt["attempt_id"], int(attempt["schema_version"]), attempt["grant_id"],
                        attempt["logical_task_id"], attempt["scope_sha256"],
                        attempt["control_plane_task_id_sha256"], attempt["worker_runtime_id_sha256"],
                        attempt["attempt_number"], attempt["worker_generation"],
                        attempt["chat_or_context_generation"], attempt["role"], attempt["model"],
                        attempt["effort"], attempt["worktree_path_sha256"], attempt["branch_sha256"],
                        attempt["base_commit"], attempt["base_tree"], attempt["state"],
                        int(attempt["revision"]), attempt_authority_sha256, attempt_payload,
                        attempt["created_at"], attempt["updated_at"],
                        attempt["continuation_contract_id"],
                        attempt["continuation_issued_sequence"],
                    ),
                )
                now = utc_now()
                grant["revision"] = current_revision + 1
                grant["updated_at"] = now
                grant["last_attempt_id"] = attempt["attempt_id"]
                grant["last_attempt_at"] = now
                grant["last_continuation_contract_id"] = attempt[
                    "continuation_contract_id"
                ]
                self._validate_grant_payload(connection, grant)
                grant_payload = json.dumps(grant, sort_keys=True, separators=(",", ":"))
                grant_authority_sha256 = sha256_text(grant_payload)
                updated = connection.execute(
                    """UPDATE task_consent_grants
                       SET revision = ?, authority_sha256 = ?, payload_json = ?, updated_at = ?
                       WHERE grant_id = ? AND revision = ? AND state = 'active'""",
                    (
                        current_revision + 1, grant_authority_sha256, grant_payload, now,
                        attempt["grant_id"], current_revision,
                    ),
                )
                if updated.rowcount != 1:
                    raise ValueError("task consent grant changed during attempt registration")
                self._validate_grant_payload(connection, grant)
                self._validate_grant_graph(connection, grant)
        except sqlite3.IntegrityError as exc:
            raise ValueError("attempt identity was already registered") from exc
        except ConcurrentTaskAuthorityUpdate as exc:
            raise ValueError(
                "task consent attempt registration remained busy after bounded retry"
            ) from exc
        return dict(attempt)

    def task_attempt(self, attempt_id: str) -> dict[str, Any] | None:
        with self._db() as connection:
            row = connection.execute(
                """SELECT attempt_id, schema_version, grant_id, logical_task_id,
                          scope_sha256, control_plane_task_id_sha256,
                          worker_runtime_id_sha256, attempt_number, worker_generation,
                          chat_or_context_generation, role, model, effort,
                          worktree_path_sha256, branch_sha256, base_commit, base_tree,
                          state, revision, created_at, updated_at, authority_sha256,
                          payload_json
                   FROM task_attempts WHERE attempt_id = ?""",
                (attempt_id,),
            ).fetchone()
            if row is None:
                return None
            attempt = self._decoded_authority_payload(
                row,
                redundant_fields={
                    "attempt_id": 0, "schema_version": 1, "grant_id": 2,
                    "logical_task_id": 3, "scope_sha256": 4,
                    "control_plane_task_id_sha256": 5, "worker_runtime_id_sha256": 6,
                    "attempt_number": 7, "worker_generation": 8,
                    "chat_or_context_generation": 9, "role": 10, "model": 11,
                    "effort": 12, "worktree_path_sha256": 13, "branch_sha256": 14,
                    "base_commit": 15, "base_tree": 16, "state": 17,
                    "revision": 18, "created_at": 19, "updated_at": 20,
                },
                authority_index=21,
                payload_index=22,
            )
            grant = self._validated_grant_by_id(
                connection,
                str(attempt["grant_id"]),
                verify_live_policy=False,
            )
            if grant is None:
                raise ValueError("task attempt references a missing grant")
            self._validate_attempt_payload(
                connection,
                attempt,
                grant,
                verify_live_base=False,
            )
            return attempt

    def list_task_attempts(self, grant_id: str) -> list[dict[str, Any]]:
        with self._db() as connection:
            rows = connection.execute(
                """SELECT attempt_id, schema_version, grant_id, logical_task_id,
                          scope_sha256, control_plane_task_id_sha256,
                          worker_runtime_id_sha256, attempt_number, worker_generation,
                          chat_or_context_generation, role, model, effort,
                          worktree_path_sha256, branch_sha256, base_commit, base_tree,
                          state, revision, created_at, updated_at, authority_sha256,
                          payload_json
                   FROM task_attempts WHERE grant_id = ? ORDER BY sequence_id""",
                (grant_id,),
            ).fetchall()
            if not rows:
                return []
            grant = self._validated_grant_by_id(
                connection, grant_id, verify_live_policy=False
            )
            if grant is None:
                raise ValueError("task attempts reference a missing grant")
            attempts = [
                self._decoded_authority_payload(
                row,
                redundant_fields={
                    "attempt_id": 0, "schema_version": 1, "grant_id": 2,
                    "logical_task_id": 3, "scope_sha256": 4,
                    "control_plane_task_id_sha256": 5, "worker_runtime_id_sha256": 6,
                    "attempt_number": 7, "worker_generation": 8,
                    "chat_or_context_generation": 9, "role": 10, "model": 11,
                    "effort": 12, "worktree_path_sha256": 13, "branch_sha256": 14,
                    "base_commit": 15, "base_tree": 16, "state": 17,
                    "revision": 18, "created_at": 19, "updated_at": 20,
                },
                authority_index=21,
                payload_index=22,
                )
                for row in rows
            ]
            for attempt in attempts:
                self._validate_attempt_payload(
                    connection,
                    attempt,
                    grant,
                    verify_live_base=False,
                )
            return attempts

    def transition_task_attempt(
        self, attempt_id: str, *, state: str, expected_revision: int
    ) -> dict[str, Any]:
        if state not in TASK_ATTEMPT_STATES - {"registered"}:
            raise ValueError(f"invalid task attempt state: {state}")
        require_live_base = state == "running"
        with self._db() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """SELECT attempt_id, schema_version, grant_id, logical_task_id,
                          scope_sha256, control_plane_task_id_sha256,
                          worker_runtime_id_sha256, attempt_number, worker_generation,
                          chat_or_context_generation, role, model, effort,
                          worktree_path_sha256, branch_sha256, base_commit, base_tree,
                          state, revision, created_at, updated_at, authority_sha256,
                          payload_json
                   FROM task_attempts WHERE attempt_id = ?""",
                (attempt_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"unknown task attempt: {attempt_id}")
            attempt = self._decoded_authority_payload(
                row,
                redundant_fields={
                    "attempt_id": 0, "schema_version": 1, "grant_id": 2,
                    "logical_task_id": 3, "scope_sha256": 4,
                    "control_plane_task_id_sha256": 5, "worker_runtime_id_sha256": 6,
                    "attempt_number": 7, "worker_generation": 8,
                    "chat_or_context_generation": 9, "role": 10, "model": 11,
                    "effort": 12, "worktree_path_sha256": 13, "branch_sha256": 14,
                    "base_commit": 15, "base_tree": 16, "state": 17,
                    "revision": 18, "created_at": 19, "updated_at": 20,
                },
                authority_index=21,
                payload_index=22,
            )
            grant = self._validated_grant_by_id(
                connection,
                str(attempt["grant_id"]),
                verify_live_policy=require_live_base,
            )
            if grant is None:
                raise ValueError("task attempt references a missing grant")
            self._validate_attempt_payload(
                connection,
                attempt,
                grant,
                verify_live_base=require_live_base,
            )
            current_revision = int(row[18])
            if current_revision != expected_revision:
                raise ValueError(
                    f"stale attempt revision: expected {expected_revision}, current {current_revision}"
                )
            if state not in _TASK_ATTEMPT_TRANSITIONS.get(
                str(attempt.get("state")), frozenset()
            ):
                raise ValueError("task attempt state transition is not allowed")
            previous = dict(attempt)
            now = utc_now()
            attempt["state"] = state
            attempt["revision"] = current_revision + 1
            attempt["updated_at"] = now
            if state in {"completed", "failed", "blocked", "cancelled"}:
                attempt["finished_at"] = now
            else:
                attempt["finished_at"] = None
            self._validate_attempt_payload(
                connection,
                attempt,
                grant,
                previous=previous,
                verify_live_base=require_live_base,
            )
            payload = json.dumps(attempt, sort_keys=True, separators=(",", ":"))
            authority_sha256 = sha256_text(payload)
            updated = connection.execute(
                """UPDATE task_attempts
                   SET state = ?, revision = ?, authority_sha256 = ?, payload_json = ?, updated_at = ?
                   WHERE attempt_id = ? AND revision = ?""",
                (
                    state, current_revision + 1, authority_sha256, payload, now,
                    attempt_id, current_revision,
                ),
            )
            if updated.rowcount != 1:
                raise ValueError("task attempt changed during transition")
        return attempt

    def load_archived_for_turn(
        self, harness: str, session_id: str, turn_id: str
    ) -> dict[str, Any] | None:
        """Return the newest archived contract bound to an exact session turn."""
        harness = normalize_harness(harness)
        if session_id.startswith("hash:"):
            session_hash = session_id[5:]
            if not re.fullmatch(r"[a-f0-9]{16}", session_hash):
                raise ValueError("invalid hashed session identifier")
        else:
            session_hash = safe_id(session_id, "session")
        # Stop-hook turn IDs are always raw host identifiers. Unlike the
        # session lookup used by the CLI, callers cannot inject a trusted hash.
        turn_hash = safe_id(turn_id, "turn")
        with self._db() as connection:
            rows = connection.execute(
                """SELECT payload_json FROM contract_history
                   WHERE harness = ? AND session_id_hash = ? ORDER BY rowid DESC""",
                (harness, session_hash),
            ).fetchall()
        for (payload,) in rows:
            try:
                value = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict) and value.get("turn_id_hash") == turn_hash:
                return value
        return None

    def archive(self, contract: dict[str, Any], raw_session_id: str) -> Path:
        # The one funnel into the durable history, which is why the rule lives here and
        # not at the seven call sites: a rule copied seven times is seven rules.
        errors = archived_contract_errors(contract)
        if errors:
            raise UnresolvedArchive("; ".join(errors))
        contract["harness"] = normalize_harness(str(contract["harness"]))
        source = self.contract_path(str(contract["harness"]), raw_session_id)
        target = self.history_dir / f"{contract['contract_id']}.json"
        payload = json.dumps(contract, sort_keys=True)
        with self._db() as connection:
            connection.execute(
                """
                INSERT INTO contract_history(
                    contract_id, harness, session_id_hash, terminal_state, payload_json, archived_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(contract_id) DO UPDATE SET
                    terminal_state=excluded.terminal_state,
                    payload_json=excluded.payload_json,
                    archived_at=excluded.archived_at
                """,
                (
                    str(contract["contract_id"]),
                    str(contract["harness"]),
                    str(contract["session_id_hash"]),
                    contract.get("terminal_state"),
                    payload,
                    utc_now(),
                ),
            )
            deleted = connection.execute(
                "DELETE FROM active_contracts WHERE session_key = ? AND revision = ?",
                (self._session_key(str(contract["harness"]), raw_session_id), int(contract.get("revision", 0))),
            )
            if deleted.rowcount != 1:
                raise ConcurrentContractUpdate("contract changed before archive")
            if (
                contract.get("status") == "closed"
                and contract.get("terminal_state") in SUCCESS_TERMINAL_STATES
            ):
                self._close_active_task_grants(
                    connection,
                    origin_contract_id=str(contract["contract_id"]),
                    reason="registered continuation completion contract certified successful",
                )
        atomic_write_json(target, contract)
        if source.exists():
            source.unlink()
        return target

    @classmethod
    def _close_active_task_grants(
        cls,
        connection: sqlite3.Connection,
        *,
        origin_contract_id: str,
        reason: str,
    ) -> None:
        rows = connection.execute(
            """SELECT grant_id, schema_version, logical_task_id, scope_sha256,
                      origin_contract_id, origin_prompt_hash, state, revision,
                      created_at, updated_at, authority_sha256, payload_json
               FROM task_consent_grants
               WHERE state = 'active'""",
        ).fetchall()
        now = utc_now()
        for row in rows:
            grant = cls._decoded_authority_payload(
                row,
                redundant_fields={
                    "grant_id": 0, "schema_version": 1, "logical_task_id": 2,
                    "scope_sha256": 3, "origin_contract_id": 4,
                    "origin_prompt_hash": 5, "state": 6, "revision": 7,
                    "created_at": 8, "updated_at": 9,
                },
                authority_index=10,
                payload_index=11,
            )
            cls._validate_grant_payload(connection, grant)
            attempts = cls._validate_grant_graph(connection, grant)
            grant_id = str(row[0])
            revision = int(row[7])
            linked_contract_ids = {
                str(attempt["continuation_contract_id"])
                for attempt in attempts
            }
            if origin_contract_id not in linked_contract_ids:
                continue
            grant["state"] = "closed"
            grant["revision"] = revision + 1
            grant["updated_at"] = now
            grant["closed_at"] = now
            grant["state_reason"] = reason
            cls._validate_grant_payload(connection, grant)
            payload = json.dumps(grant, sort_keys=True, separators=(",", ":"))
            authority_sha256 = sha256_text(payload)
            updated = connection.execute(
                """UPDATE task_consent_grants
                   SET state = 'closed', revision = ?, authority_sha256 = ?, payload_json = ?, updated_at = ?
                   WHERE grant_id = ? AND revision = ? AND state = 'active'""",
                (revision + 1, authority_sha256, payload, now, grant_id, revision),
            )
            if updated.rowcount != 1:
                raise ValueError("task consent grant changed during contract closure")

    @classmethod
    def _decoded_attempts_for_grant(
        cls, connection: sqlite3.Connection, grant: dict[str, Any]
    ) -> list[dict[str, Any]]:
        rows = connection.execute(
            """SELECT attempt_id, schema_version, grant_id, logical_task_id,
                      scope_sha256, control_plane_task_id_sha256,
                      worker_runtime_id_sha256, attempt_number, worker_generation,
                      chat_or_context_generation, role, model, effort,
                      worktree_path_sha256, branch_sha256, base_commit, base_tree,
                      state, revision, created_at, updated_at, authority_sha256,
                      payload_json
               FROM task_attempts WHERE grant_id = ? ORDER BY sequence_id""",
            (grant["grant_id"],),
        ).fetchall()
        attempts: list[dict[str, Any]] = []
        for row in rows:
            attempt = cls._decoded_authority_payload(
                row,
                redundant_fields={
                    "attempt_id": 0,
                    "schema_version": 1,
                    "grant_id": 2,
                    "logical_task_id": 3,
                    "scope_sha256": 4,
                    "control_plane_task_id_sha256": 5,
                    "worker_runtime_id_sha256": 6,
                    "attempt_number": 7,
                    "worker_generation": 8,
                    "chat_or_context_generation": 9,
                    "role": 10,
                    "model": 11,
                    "effort": 12,
                    "worktree_path_sha256": 13,
                    "branch_sha256": 14,
                    "base_commit": 15,
                    "base_tree": 16,
                    "state": 17,
                    "revision": 18,
                    "created_at": 19,
                    "updated_at": 20,
                },
                authority_index=21,
                payload_index=22,
            )
            cls._validate_attempt_payload(
                connection, attempt, grant, verify_live_base=False
            )
            attempts.append(attempt)
        return attempts

    @classmethod
    def _validate_grant_graph(
        cls, connection: sqlite3.Connection, grant: dict[str, Any]
    ) -> list[dict[str, Any]]:
        attempts = cls._decoded_attempts_for_grant(connection, grant)
        physical = connection.execute(
            "SELECT attempt_id, continuation_contract_id, "
            "continuation_issued_sequence FROM task_attempts "
            "WHERE grant_id = ? ORDER BY sequence_id",
            (grant["grant_id"],),
        ).fetchall()
        if len(physical) != len(attempts):
            raise ValueError("task consent grant attempt graph is ambiguous")
        seen_contracts: set[str] = set()
        seen_sequences: set[int] = set()
        for row, attempt in zip(physical, attempts, strict=True):
            if (
                row[0] != attempt["attempt_id"]
                or row[1] != attempt["continuation_contract_id"]
                or row[2] != attempt.get("continuation_issued_sequence")
            ):
                raise ValueError("task consent grant attempt graph row binding is invalid")
            contract_id = str(attempt["continuation_contract_id"])
            sequence = int(attempt["continuation_issued_sequence"])
            if contract_id in seen_contracts or sequence in seen_sequences:
                raise ValueError("task consent continuation is bound to multiple attempts")
            seen_contracts.add(contract_id)
            seen_sequences.add(sequence)
        last_fields = (
            grant.get("last_attempt_id"),
            grant.get("last_continuation_contract_id"),
            grant.get("last_attempt_at"),
        )
        if not attempts:
            if any(value is not None for value in last_fields):
                raise ValueError("task consent grant has dangling last-attempt authority")
        else:
            last = attempts[-1]
            if (
                grant.get("last_attempt_id") != last["attempt_id"]
                or grant.get("last_continuation_contract_id")
                != last["continuation_contract_id"]
                or grant.get("last_attempt_at") is None
            ):
                raise ValueError("task consent grant last-attempt binding is invalid")
        return attempts

    @classmethod
    def _reconcile_successful_task_grants(
        cls, connection: sqlite3.Connection
    ) -> None:
        rows = connection.execute(
            "SELECT contract_id, terminal_state, payload_json "
            "FROM contract_history WHERE terminal_state IN (?, ?) "
            "ORDER BY archived_at, contract_id",
            tuple(sorted(SUCCESS_TERMINAL_STATES)),
        ).fetchall()
        for row in rows:
            contract_id = str(row[0])
            try:
                candidate = json.loads(str(row[2]))
            except (json.JSONDecodeError, TypeError) as exc:
                raise ValueError(
                    "successful archived completion contract is invalid"
                ) from exc
            if (
                not isinstance(candidate, dict)
                or candidate.get("contract_id") != contract_id
                or candidate.get("terminal_state") != row[1]
            ):
                raise ValueError("successful archived completion contract is invalid")
            if candidate.get("completion_certified") is not True:
                continue
            cls._contract_payload_by_id(connection, contract_id)
            cls._close_active_task_grants(
                connection,
                origin_contract_id=contract_id,
                reason="linked completion contract certified successful",
            )

    def archived_contract(self, contract_id: str) -> dict[str, Any] | None:
        with self._db() as connection:
            row = connection.execute(
                "SELECT payload_json FROM contract_history WHERE contract_id = ?",
                (contract_id,),
            ).fetchone()
        if row is None:
            return None
        try:
            value = json.loads(row[0])
        except json.JSONDecodeError:
            return None
        return value if isinstance(value, dict) else None

    def archived_contract_file(self, contract_id: str) -> dict[str, Any] | None:
        """The other copy. `archived_contract` reads the database; this reads the file.

        They are written by two separate operations and nothing before this ever compared
        them, so a disagreement between the two was invisible. The repair path reads both.
        """
        path = self.history_dir / f"{contract_id}.json"
        if not path.is_file():
            return None
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None
        return value if isinstance(value, dict) else None

    def restore_archived_contract(self, contract: dict[str, Any]) -> Path:
        """Put back the exact bytes a repair replaced. Deliberately does not enforce the rule.

        A separate method rather than `rewrite_archived_contract(enforce_rule=False)`,
        because an optional security parameter is an optional security check: the caller
        that wants the check off is the only caller that matters. Restoring a pre-rule
        record is the one operation whose whole job is to reproduce a state the rule
        forbids, so it says so in its name and cannot be reached by asking nicely.
        """
        return self._write_archived(contract)

    def rewrite_archived_contract(self, contract: dict[str, Any]) -> Path:
        """Rewrite one already-archived record in place, db and file together.

        Separate from `archive` on purpose: `archive` moves a contract out of the active
        set and refuses anything unresolved, which is exactly wrong for repairing a record
        that is already in history and unresolved by definition.
        """
        errors = archived_contract_errors(contract)
        if errors:
            raise UnresolvedArchive("; ".join(errors))
        return self._write_archived(contract)

    def _write_archived(self, contract: dict[str, Any]) -> Path:
        contract_id = str(contract["contract_id"])
        payload = json.dumps(contract, sort_keys=True)
        with self._db() as connection:
            updated = connection.execute(
                "UPDATE contract_history SET payload_json = ?, terminal_state = ? WHERE contract_id = ?",
                (payload, contract.get("terminal_state"), contract_id),
            )
            if updated.rowcount != 1:
                raise KeyError(f"no archived contract: {contract_id}")
        target = self.history_dir / f"{contract_id}.json"
        atomic_write_json(target, contract)
        return target

    def event(self, contract: dict[str, Any] | None, event: str, **fields: Any) -> None:
        payload = {
            "timestamp": utc_now(),
            "event": event,
            "contract_id": contract.get("contract_id") if contract else None,
            "harness": contract.get("harness") if contract else fields.pop("harness", None),
            **fields,
        }
        with self._db() as connection:
            connection.execute(
                "INSERT INTO events(timestamp, contract_id, harness, event, payload_json) VALUES (?, ?, ?, ?, ?)",
                (
                    str(payload["timestamp"]),
                    payload.get("contract_id"),
                    payload.get("harness"),
                    event,
                    json.dumps(payload, sort_keys=True),
                ),
            )
        append_jsonl(self.events_path, payload)

    def integrity(self) -> dict[str, Any]:
        with self._db() as connection:
            journal_mode = connection.execute("PRAGMA journal_mode").fetchone()[0]
            integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
            active_count = connection.execute("SELECT COUNT(*) FROM active_contracts").fetchone()[0]
            event_count = connection.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        return {
            "ok": journal_mode.lower() == "wal" and integrity == "ok",
            "journal_mode": journal_mode,
            "integrity_check": integrity,
            "active_contracts": active_count,
            "events": event_count,
            "database": str(self.database_path),
        }

    def all_contracts(self) -> list[dict[str, Any]]:
        return [*self.list_active_contracts(), *self.list_archived_contracts()]

    def list_active_contracts(self) -> list[dict[str, Any]]:
        with self._db() as connection:
            rows = connection.execute("SELECT payload_json, revision FROM active_contracts").fetchall()
        contracts = []
        for payload, revision in rows:
            try:
                value = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                value["revision"] = int(revision)
                contracts.append(value)
        return contracts

    def list_archived_contracts(self) -> list[dict[str, Any]]:
        with self._db() as connection:
            rows = connection.execute("SELECT payload_json FROM contract_history").fetchall()
        contracts = []
        for (payload,) in rows:
            try:
                value = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                contracts.append(value)
        return contracts

    def contract_counts(self) -> dict[str, int]:
        with self._db() as connection:
            active = int(connection.execute("SELECT COUNT(*) FROM active_contracts").fetchone()[0])
            archived = int(connection.execute("SELECT COUNT(*) FROM contract_history").fetchone()[0])
        return {"active": active, "archived": archived, "total": active + archived}

    def contract_event_counts(self, contract_id: str) -> dict[str, int]:
        with self._db() as connection:
            rows = connection.execute(
                "SELECT event, COUNT(*) FROM events WHERE contract_id = ? GROUP BY event",
                (contract_id,),
            ).fetchall()
        return {str(event): int(count) for event, count in rows}

    def event_counts(self) -> dict[str, int]:
        with self._db() as connection:
            rows = connection.execute("SELECT event, COUNT(*) FROM events GROUP BY event").fetchall()
        return {str(event): int(count) for event, count in rows}

    def event_records(self, event: str | None = None) -> list[dict[str, Any]]:
        with self._db() as connection:
            if event is None:
                rows = connection.execute(
                    "SELECT timestamp, contract_id, harness, event, payload_json FROM events ORDER BY id"
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT timestamp, contract_id, harness, event, payload_json FROM events WHERE event = ? ORDER BY id",
                    (event,),
                ).fetchall()
        records: list[dict[str, Any]] = []
        for timestamp, contract_id, harness, event_name, payload in rows:
            try:
                fields = json.loads(payload)
            except json.JSONDecodeError:
                fields = {}
            records.append(
                {
                    "timestamp": str(timestamp),
                    "contract_id": contract_id,
                    "harness": harness,
                    "event": str(event_name),
                    "fields": fields if isinstance(fields, dict) else {},
                }
            )
        return records
