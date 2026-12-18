from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Protocol
from urllib.parse import parse_qsl, unquote, urlsplit

from .util import utc_now


READONLY_ACTIONS = {"list_tabs", "navigate", "inspect_page", "screenshot", "download"}
DRAFT_ACTIONS = {"draft_preview"}
APPROVED_ACTIONS = {
    "click", "fill", "submit", "post", "send", "payment", "settings_change", "upload"
}
FORBIDDEN_LIVE_ACTIONS = {"credential_entry", "file_execution"}
BLOCKED_URL_WORDS = {
    "accept", "authorize", "buy", "checkout", "confirm", "delete", "logout", "pay",
    "purchase", "publish", "remove", "revoke", "send", "settings", "submit", "unsubscribe",
}
SENSITIVE_QUERY_WORDS = {"access_token", "auth", "code", "credential", "key", "password", "secret", "token"}
ALLOWED_EXECUTOR = "controlled_aside_repl"
MAX_CLOCK_SKEW_SECONDS = 300


class PolicyError(ValueError):
    pass


class BrowserExecutor(Protocol):
    def execute(self, action: "TypedBrowserAction") -> dict[str, object]: ...


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _hash_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def compute_intent_hash(value: dict[str, object]) -> str:
    canonical = {key: item for key, item in value.items() if key not in {"intent_hash", "approval_token"}}
    return _hash_text(_canonical_json(canonical))


def _parse_timestamp(value: object) -> datetime:
    if not isinstance(value, str) or not value:
        raise PolicyError("timestamp must be an ISO-8601 string")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise PolicyError("timestamp must be valid ISO-8601") from exc
    if parsed.tzinfo is None:
        raise PolicyError("timestamp must include a timezone")
    return parsed.astimezone(timezone.utc)


def _validate_url(action_type: str, raw_url: object) -> str:
    if action_type == "list_tabs" and raw_url in {None, ""}:
        return ""
    if not isinstance(raw_url, str) or not raw_url:
        raise PolicyError("URL is required")
    parsed = urlsplit(raw_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise PolicyError("URL must use an explicit http(s) host")
    if parsed.username or parsed.password:
        raise PolicyError("URL credentials are forbidden")
    decoded_location = unquote(parsed.path + " " + parsed.query + " " + parsed.fragment)
    words = {item for item in re.split(r"[^a-z0-9]+", decoded_location.lower()) if item}
    if words.intersection(BLOCKED_URL_WORDS):
        raise PolicyError("URL is classified as potentially mutating")
    query_keys = {key.lower() for key, _ in parse_qsl(parsed.query, keep_blank_values=True)}
    if query_keys.intersection(SENSITIVE_QUERY_WORDS):
        raise PolicyError("URL contains a sensitive query parameter")
    return raw_url


def _strict_object(value: object, *, label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise PolicyError(f"{label} must be an object")
    return value


@dataclass(frozen=True)
class TypedBrowserAction:
    schema_version: int
    mode: str
    action_type: str
    url: str
    http_method: str
    browser_target: dict[str, object]
    interaction_target: dict[str, object] | None
    payload: dict[str, object]
    side_effect_classification: str
    active_identity: dict[str, object]
    timestamp: datetime
    intent_hash: str
    executor: str
    readback: dict[str, object]
    approval_token: str | None = None

    @property
    def account_id(self) -> str:
        value = self.active_identity.get("aside_account")
        return value if isinstance(value, str) else ""

    @classmethod
    def from_dict(cls, value: dict[str, object], *, now: datetime | None = None) -> "TypedBrowserAction":
        if not isinstance(value, dict):
            raise PolicyError("browser request must be an object")
        allowed_keys = {
            "schema_version", "mode", "action_type", "url", "http_method", "browser_target",
            "interaction_target", "payload", "side_effect_classification", "active_identity",
            "timestamp", "intent_hash", "approval_token", "executor", "readback",
        }
        extras = set(value) - allowed_keys
        if extras:
            raise PolicyError("browser request contains unsupported fields")
        if value.get("schema_version") != 1:
            raise PolicyError("browser request schema_version must be 1")
        mode = value.get("mode")
        if mode not in {"research_readonly", "draft_preview", "approved_execution"}:
            raise PolicyError("browser request mode is unsupported")
        action_type = value.get("action_type")
        if not isinstance(action_type, str) or action_type not in READONLY_ACTIONS | DRAFT_ACTIONS | APPROVED_ACTIONS | FORBIDDEN_LIVE_ACTIONS:
            raise PolicyError("browser action type is unsupported")
        executor = value.get("executor")
        if executor != ALLOWED_EXECUTOR:
            raise PolicyError("browser executor must use the controlled Aside boundary")
        timestamp = _parse_timestamp(value.get("timestamp"))
        current = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
        if abs((current - timestamp).total_seconds()) > MAX_CLOCK_SKEW_SECONDS:
            raise PolicyError("browser request timestamp is stale or in the future")
        supplied_intent = value.get("intent_hash")
        expected_intent = compute_intent_hash(value)
        if not isinstance(supplied_intent, str) or not secrets.compare_digest(supplied_intent, expected_intent):
            raise PolicyError("browser request intent hash does not match its exact content")
        browser_target = _strict_object(value.get("browser_target"), label="browser_target")
        if set(browser_target) - {"tab_id", "open_new"}:
            raise PolicyError("browser_target contains unsupported fields")
        tab_id = browser_target.get("tab_id")
        if tab_id is not None and (not isinstance(tab_id, str) or not re.fullmatch(r"(?:tab:)?[A-Za-z0-9_-]{1,128}", tab_id)):
            raise PolicyError("browser target tab_id is invalid")
        if not isinstance(browser_target.get("open_new", False), bool):
            raise PolicyError("browser target open_new must be boolean")
        interaction = value.get("interaction_target")
        if interaction is not None:
            interaction = _strict_object(interaction, label="interaction_target")
            if set(interaction) - {"selector", "description"}:
                raise PolicyError("interaction_target contains unsupported fields")
            if not isinstance(interaction.get("selector"), str) or not interaction["selector"]:
                raise PolicyError("interaction target selector is required")
        payload = _strict_object(value.get("payload"), label="payload")
        identity = _strict_object(value.get("active_identity"), label="active_identity")
        if set(identity) != {"aside_account"} or not isinstance(identity.get("aside_account"), str) or not identity["aside_account"]:
            raise PolicyError("exact active Aside account identity is required")
        readback = _strict_object(value.get("readback"), label="readback")
        if set(readback) - {"url_regex", "title_regex", "contains"}:
            raise PolicyError("readback contains unsupported fields")
        for key in ("url_regex", "title_regex"):
            predicate = readback.get(key)
            if predicate is not None:
                if not isinstance(predicate, str) or not predicate or len(predicate) > 1000:
                    raise PolicyError(f"readback {key} must be a bounded non-empty regex")
                try:
                    re.compile(predicate)
                except re.error as exc:
                    raise PolicyError(f"readback {key} is not a valid regex") from exc
        contains = readback.get("contains", [])
        if isinstance(contains, str):
            contains = [contains]
        if not isinstance(contains, list) or len(contains) > 20 or not all(
            isinstance(item, str) and 0 < len(item) <= 1000 for item in contains
        ):
            raise PolicyError("readback contains must contain bounded non-empty strings")
        http_method = str(value.get("http_method") or "").upper()
        classification = value.get("side_effect_classification")
        if action_type in READONLY_ACTIONS:
            if mode != "research_readonly" or classification != "read_only" or http_method != "GET":
                raise PolicyError("read-only actions require research_readonly, read_only, and GET")
            if action_type != "list_tabs" and not readback.get("url_regex"):
                raise PolicyError("read-only page and download actions require exact URL readback")
        elif action_type in DRAFT_ACTIONS:
            if mode != "draft_preview" or classification != "preview_only":
                raise PolicyError("draft preparation must remain preview_only")
        elif action_type in FORBIDDEN_LIVE_ACTIONS:
            raise PolicyError("credential entry and file execution are unsupported")
        elif mode != "approved_execution" or classification != "external_write" or http_method not in {"POST", "PUT", "PATCH", "DELETE"}:
            raise PolicyError("mutating actions require approved_execution and external_write")
        url = _validate_url(action_type, value.get("url"))
        token = value.get("approval_token")
        if token is not None and not isinstance(token, str):
            raise PolicyError("approval token must be a string")
        return cls(
            schema_version=1,
            mode=str(mode),
            action_type=action_type,
            url=url,
            http_method=http_method,
            browser_target=browser_target,
            interaction_target=interaction,
            payload=payload,
            side_effect_classification=str(classification),
            active_identity=identity,
            timestamp=timestamp,
            intent_hash=supplied_intent,
            executor=executor,
            readback=readback,
            approval_token=token,
        )


class ApprovalStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.path.parent.chmod(0o700)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                """CREATE TABLE IF NOT EXISTS browser_approvals (
                    token_hash TEXT PRIMARY KEY,
                    intent_hash TEXT NOT NULL,
                    action_type TEXT NOT NULL,
                    identity_hash TEXT NOT NULL,
                    destination_hash TEXT NOT NULL,
                    payload_hash TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    consumed_at TEXT
                )"""
            )
        os.chmod(self.path, 0o600)

    def issue(
        self,
        action: TypedBrowserAction,
        *,
        approved_identity: str,
        ttl_seconds: int,
        now: datetime | None = None,
    ) -> str:
        if action.mode != "approved_execution":
            raise PolicyError("approval can only be issued for approved_execution")
        if not 1 <= ttl_seconds <= 600:
            raise PolicyError("approval expiry must be between 1 and 600 seconds")
        if approved_identity != action.account_id:
            raise PolicyError("approval identity does not match the requested identity")
        current = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
        token = "aba1." + secrets.token_urlsafe(32)
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO browser_approvals VALUES (?, ?, ?, ?, ?, ?, ?, NULL)",
                (
                    _hash_text(token), action.intent_hash, action.action_type,
                    _hash_text(approved_identity), _hash_text(action.url),
                    _hash_text(_canonical_json(action.payload)),
                    (current + timedelta(seconds=ttl_seconds)).isoformat(),
                ),
            )
        return token

    def consume(
        self,
        action: TypedBrowserAction,
        token: str,
        *,
        observed_identity: str,
        now: datetime | None = None,
    ) -> None:
        if not re.fullmatch(r"aba1\.[A-Za-z0-9_-]{40,80}", token):
            raise PolicyError("approval token is malformed")
        current = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
        token_hash = _hash_text(token)
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM browser_approvals WHERE token_hash = ?", (token_hash,)
            ).fetchone()
            if row is None:
                connection.rollback()
                raise PolicyError("approval token is unknown")
            if row["consumed_at"] is not None:
                connection.rollback()
                raise PolicyError("approval token was already consumed")
            if datetime.fromisoformat(row["expires_at"]).astimezone(timezone.utc) <= current:
                connection.rollback()
                raise PolicyError("approval token expired")
            exact_matches = (
                row["intent_hash"] == action.intent_hash
                and row["action_type"] == action.action_type
                and secrets.compare_digest(row["identity_hash"], _hash_text(observed_identity))
                and secrets.compare_digest(row["destination_hash"], _hash_text(action.url))
                and secrets.compare_digest(row["payload_hash"], _hash_text(_canonical_json(action.payload)))
            )
            if not exact_matches:
                connection.rollback()
                raise PolicyError("approval token identity or exact action binding does not match")
            connection.execute(
                "UPDATE browser_approvals SET consumed_at = ? WHERE token_hash = ? AND consumed_at IS NULL",
                (current.isoformat(), token_hash),
            )
            connection.commit()


class BrowserMediator:
    def __init__(self, executor: BrowserExecutor, approvals: ApprovalStore, *, audit_path: Path | None = None) -> None:
        self.executor = executor
        self.approvals = approvals
        self.audit_path = audit_path

    def _audit(self, action: TypedBrowserAction, decision: str) -> None:
        if self.audit_path is None:
            return
        self.audit_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        record = {
            "recorded_at": utc_now(),
            "intent_hash": action.intent_hash,
            "action_type": action.action_type,
            "mode": action.mode,
            "decision": decision,
            "identity_sha256": _hash_text(action.account_id),
            "destination_sha256": _hash_text(action.url),
            "raw_payload_persisted": False,
        }
        fd = os.open(self.audit_path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as handle:
            handle.write(_canonical_json(record) + "\n")

    def execute(self, action: TypedBrowserAction, *, now: datetime | None = None) -> dict[str, object]:
        if action.mode == "approved_execution":
            if not action.approval_token:
                self._audit(action, "blocked_missing_approval")
                raise PolicyError("approved execution requires a one-time approval token")
            if getattr(self.executor, "supports_approved_execution", False) is not True:
                self._audit(action, "blocked_executor_unsupported")
                raise PolicyError(
                    "approved browser execution is unsupported until a controlled mutating executor has independent readback"
                )
            self.approvals.consume(
                action, action.approval_token, observed_identity=action.account_id, now=now
            )
        receipt = self.executor.execute(action)
        if (
            not isinstance(receipt, dict)
            or receipt.get("intent_hash") != action.intent_hash
            or receipt.get("readback_complete") is not True
            or not re.fullmatch(r"[a-f0-9]{64}", str(receipt.get("evidence_sha256") or ""))
        ):
            self._audit(action, "failed_missing_readback")
            raise PolicyError("mandatory independent readback receipt is missing or invalid")
        self._audit(action, "verified")
        return receipt
