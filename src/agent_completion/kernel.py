from __future__ import annotations

import re
import os
import hashlib
import json
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Protocol

from .archive_repair import ArchiveRepair
from .extract import classify_prompt, external_outcome_required
from .models import (
    EXCLUDED_GATED_EFFECT_CLASSES,
    TASK_ATTEMPT_STATES,
    TASK_GRANT_STATES,
    TERMINAL_STATES,
    action_logical_effect_sha256,
    action_transactions_have_same_logical_effect,
    capture_git_base_policy,
    canonicalize_task_scope,
    default_gates,
    evidence_supersession_valid,
    load_task_pack,
    new_contract,
    git_base_policy_sha256,
    parse_task_consent_continuation_prompt,
    task_scope_sha256,
    unresolved_action_transaction_ids,
    validate_contract,
    verify_task_attempt_checkout,
)
from .store import ConcurrentContractUpdate, ContractStore
from .util import redact_text, safe_id, sha256_text, utc_now


SUCCESS_CLAIM = re.compile(
    r"(?i)\b(?:done|complete(?:d)?|fixed|implemented|finished|success|resolved|healthy|"
    r"works?|working|saved|created|deployed|shipped|read\s+back\s+successfully|"
    r"ready\s+to\s+(?:ship|deploy|release)|"
    r"(?:all|the)\s+tests?\s+(?:pass|passed|are\s+passing))\b"
)
INTERNAL_REPORT_SECTIONS = ("requested outcomes", "verified", "unresolved", "evidence", "remaining risk")
USER_REPORT_SECTIONS = ("overview", "what remains", "next step")
STATUS_LABELS = {
    "active": "Still working",
    "success": "Done",
    "clean_no_op": "No changes needed",
    "approval_required": "Waiting for your approval",
    "blocked": "Blocked",
    "failed": "Could not finish",
    "deferred": "Paused",
    "exhausted": "Safe options exhausted",
    "stagnated": "No further progress possible",
    "no_progress": "No progress made",
}
STATUS_VALUES_BY_LABEL = {label.lower(): value for value, label in STATUS_LABELS.items()}
CONTRADICTORY_SUCCESS = re.compile(
    r"(?i)\b(?:all (?:requested )?work (?:is|has been) (?:done|finished|complete(?:d)?|verified)|"
    r"everything (?:is|has been) (?:done|finished|complete(?:d)?|verified)|fully complete(?:d)?|"
    r"nothing (?:else )?(?:is )?(?:needed|remains))\b"
)
NO_REMAINING_WORK = re.compile(
    r"(?i)\b(?:nothing\s+(?:else\s+)?remains|"
    r"no\s+(?:verification|work|tasks?|issues?|steps?)\s+(?:(?:is\s+)?remaining|remains)|"
    r"no\s+remaining\s+(?:verification|work|tasks?|issues?|steps?)|"
    r"remaining\s+(?:verification|work|tasks?|issues?|steps?)\s*(?::|is)?\s*(?:none|zero|0))\b"
)
REPLAY_WHOLE_TASK_SUCCESS = re.compile(
    r"(?i)(?:\bdone\b\s*[-—.!]|"
    r"\b(?:the\s+)?(?:task|request|requested work|whole request|entire request|all work)\s+"
    r"(?:is|has been)\s+(?:done|finished|complete(?:d)?|fixed|implemented|verified)\b|"
    r"\bi\s+(?:have\s+)?(?:finished|completed|implemented|fixed)\s+"
    r"(?:the\s+)?(?:task|request|requested work|whole request|entire request|all work)\b)"
)
REPLAY_NON_SUCCESS_QUALIFIER = re.compile(
    r"(?i)\b(?:blocked|approval required|deferred|failed|incomplete|"
    r"not (?:done|complete(?:d)?|finished|verified|working|healthy|ready\s+to\s+(?:ship|deploy|release))|"
    r"does(?:\s+not|n't)\s+work|do(?:\s+not|n't)\s+work|"
    r"not yet|pending|remaining|remains|outstanding|unverified|cannot|can't|residual risk|"
    r"still (?:working|in progress|open)|in progress|work(?:ing)? on)\b"
)
INFORMATIONAL_PROGRESS_QUALIFIER = re.compile(
    r"(?i)\b(?:blocked|approval required|deferred|failed|incomplete|"
    r"not (?:done|complete(?:d)?|finished|verified|working|healthy|ready\s+to\s+(?:ship|deploy|release))|"
    r"does(?:\s+not|n't)\s+work|do(?:\s+not|n't)\s+work|"
    r"not yet|pending|outstanding|unverified|cannot|can't|residual risk|"
    r"still (?:working|in progress|open)|in progress|work(?:ing)? on|"
    r"(?:but|however|although|yet)\b.{0,100}\b(?:remaining|remains|remain))\b"
)
NON_SUCCESS_STATES = TERMINAL_STATES - {"success", "clean_no_op"}
SUCCESS_STATES = TERMINAL_STATES - NON_SUCCESS_STATES

#: Every value `status` is allowed to hold. `active` is the only one that means the
#: contract is still live; everything else is a resolution, and archived contracts must
#: carry one of the resolutions rather than being frozen mid-flight.
CONTRACT_STATES = {"active", "closed", "suspended", "superseded", "detached"}
RESOLVED_STATES = CONTRACT_STATES - {"active"}
PROSPECTIVE_LABELS = {
    "task_observed",
    "missed_requirement",
    "post_completion_gap_disclosure",
    "drew_completeness_question",
    "user_correction_turn",
    "reviewer_disagreement",
    "interruption",
    "recovery_success",
    "recovery_failure",
    "false_success",
}
PROVIDER_IDEMPOTENCY_CONTRACTS = {"provider_enforced_exact_key"}
STRONG_TASK_CONTINUATION = re.compile(
    r"(?is)(?:^|[.,;!?]\s*)(?:continue\b|resume\b|recover\b|finish\b|complete\b|keep\s+going\b|"
    r"do\s+the\s+rest\b|what(?:'s|\s+is)\s+the\s+status\b|report\s+the\s+current\s+status\b)"
)
WEAK_TASK_CONTINUATION = re.compile(
    r"(?is)^\s*(?:also\b|and\b|then\b)|\b(?:still\s+need|do\s+that\s+too|that\s+one\s+too)\b"
)
EXTERNAL_NEGATION_PREFIX = r"\b(?:do\s+not|don't|don’t|without|no)\b[^,.;!?]{0,55}"
EXTERNAL_NEGATION_CHANNELS = {
    "email": re.compile(
        rf"(?is){EXTERNAL_NEGATION_PREFIX}\b(?:email|gmail|send(?:ing)?\s+(?:an?\s+)?(?:email|message))\b"
    ),
    "calendar": re.compile(
        rf"(?is){EXTERNAL_NEGATION_PREFIX}\b(?:calendar|invite|invitation|event|change\s+the\s+calendar)\b"
    ),
    "social": re.compile(
        rf"(?is){EXTERNAL_NEGATION_PREFIX}\b(?:post|publish|tweet|reply|social)\b"
    ),
    "deploy": re.compile(
        rf"(?is){EXTERNAL_NEGATION_PREFIX}\b(?:deploy|release|production)\b"
    ),
    "external": re.compile(
        rf"(?is){EXTERNAL_NEGATION_PREFIX}\bexternal\s+action\b"
    ),
}
EXTERNAL_CONTINUATION_CHANNELS = {
    "email": re.compile(
        r"(?is)\b(?:continue|resume|change|update|edit|send|draft)\b[^.;!?]{0,55}\b(?:email|gmail|message)\b"
    ),
    "calendar": re.compile(
        r"(?is)\b(?:continue|resume|change|update|edit|create|make)\b[^.;!?]{0,55}\b(?:calendar|invite|invitation|event)\b"
    ),
    "social": re.compile(
        r"(?is)\b(?:continue|resume|change|update|edit|create|make)\b[^.;!?]{0,55}\b(?:post|tweet|reply)\b"
    ),
    "deploy": re.compile(
        r"(?is)\b(?:continue|resume|change|update|deploy|release)\b[^.;!?]{0,55}\b(?:deploy|release|production)\b"
    ),
}
ANAPHORIC_TASK_CORRECTION = re.compile(
    r"(?is)^\s*(?:change\s+(?:it|that)\b|make\s+it\b|use\b.{0,55}\b(?:instead|for\s+that\b)|"
    r"use\s+(?:my\s+)?\S+\s+account\b)|\b(?:it|that)\b.{0,45}\binstead\b|"
    r"\bfor\s+that\s+(?:invitation|invite|event|email|message|action)\b"
)
TASK_TERM_STOPWORDS = {
    "about", "after", "again", "also", "and", "before", "could", "from", "have",
    "into", "just", "make", "need", "please", "that", "the", "their", "them", "then",
    "this", "through", "with", "would", "your",
}


def _task_terms(value: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9]+", value.lower())
        if len(token) >= 4 and token not in TASK_TERM_STOPWORDS
    }


def _transaction_channels(existing: dict[str, Any]) -> set[str]:
    channels: set[str] = set()
    unresolved_ids = set(unresolved_action_transaction_ids(existing))
    for item in existing.get("action_transactions", []):
        if str(item.get("transaction_id") or "unknown") not in unresolved_ids:
            continue
        value = f"{item.get('channel', '')} {item.get('action_type', '')}".lower()
        if any(token in value for token in ("calendar", "invite", "event")):
            channels.add("calendar")
        if any(token in value for token in ("email", "gmail")):
            channels.add("email")
        if any(token in value for token in ("twitter", "social", "tweet", "post", "publish")):
            channels.add("social")
        if any(token in value for token in ("deploy", "release", "production")):
            channels.add("deploy")
    return channels


def _negated_external_channels(prompt: str) -> set[str]:
    return {
        channel
        for channel, pattern in EXTERNAL_NEGATION_CHANNELS.items()
        if pattern.search(prompt)
    }


def _continued_external_channels(prompt: str) -> set[str]:
    return {
        channel
        for channel, pattern in EXTERNAL_CONTINUATION_CHANNELS.items()
        if pattern.search(prompt)
    }


def _should_carry_existing_task(
    existing: dict[str, Any], new_contract: dict[str, Any], prompt: str
) -> bool:
    """Return whether an unfinished ledger belongs to this new user turn.

    A conversation is not one perpetual task. Explicit continuations, approval
    protocol turns, and materially overlapping requests preserve unfinished
    work. A new local request must not inherit an unrelated pending external
    action merely because it lives in the same Codex thread.
    """
    if any(
        new_contract.get(key)
        for key in (
            "action_approval_intent",
            "requirement_amendment_intent",
            "requirement_removal_intent",
            "task_consent_approval_intent",
            "task_consent_continuation_intent",
        )
    ):
        return True
    if not new_contract.get("non_trivial"):
        return True
    pending_external = bool(unresolved_action_transaction_ids(existing))
    if pending_external:
        negated_channels = _negated_external_channels(prompt)
        pending_channels = _transaction_channels(existing)
        if "external" in negated_channels or bool(negated_channels & pending_channels):
            return False
        if _continued_external_channels(prompt) & pending_channels:
            return True
    if STRONG_TASK_CONTINUATION.search(prompt):
        return True
    if pending_external and ANAPHORIC_TASK_CORRECTION.search(prompt):
        return True
    if WEAK_TASK_CONTINUATION.search(prompt):
        return True
    if pending_external and not new_contract.get("external_outcome", {}).get("required"):
        return False
    new_terms = _task_terms(
        " ".join(
            str(item.get("normalized_intent") or "")
            for item in new_contract.get("requirements", [])
        )
    )
    old_terms = _task_terms(
        " ".join(
            str(item.get("normalized_intent") or "")
            for item in existing.get("requirements", [])
            if item.get("status") not in {"verified", "explicitly_removed_by_drew"}
        )
    )
    shared = new_terms & old_terms
    return bool(
        len(shared) >= 2
        and len(shared) / max(1, min(len(new_terms), len(old_terms))) >= 0.25
    )


def parse_report_sections(text: str, section_names: tuple[str, ...]) -> dict[str, str]:
    sections: dict[str, list[str]] = {name: [] for name in section_names}
    current: str | None = None
    for line in text.splitlines():
        heading = re.fullmatch(r"\s*([A-Za-z ]+):\s*", line)
        if heading:
            candidate = heading.group(1).strip().lower()
            current = candidate if candidate in sections else None
            continue
        if current is not None:
            sections[current].append(line)
    return {name: "\n".join(lines) for name, lines in sections.items()}


def _plain_sentence(value: str) -> str:
    sentence = " ".join(value.split()).strip()
    if not sentence:
        return "No additional details were recorded."
    sentence = sentence[0].upper() + sentence[1:]
    return sentence if sentence.endswith((".", "!", "?")) else sentence + "."


def _reported_status(text: str) -> str | None:
    internal = re.findall(r"(?im)^\s*completion status:\s*([a-z_]+)\s*$", text)
    if len(internal) == 1:
        return internal[0]
    friendly = re.findall(r"(?im)^\s*status:\s*([^\n]+?)\s*$", text)
    if len(friendly) == 1:
        return STATUS_VALUES_BY_LABEL.get(friendly[0].strip().lower())
    return None


@dataclass(frozen=True)
class FinalizationDecision:
    allowed: bool
    enforced: bool
    terminal_state: str | None
    reason: str
    missing_requirements: tuple[str, ...] = ()
    failed_gates: tuple[str, ...] = ()
    report_missing: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ActionRetryVerificationRequest:
    schema_version: int
    basis: str
    transaction_id: str
    logical_effect_sha256: str
    payload_sha256: str
    prior_lease_id: str
    prior_execution_attempt_sha256: str
    prior_executed_at: str
    idempotency_contract: str | None
    idempotency_key_sha256: str | None


@dataclass(frozen=True)
class VerifiedActionRetryObservation:
    schema_version: int
    verifier_id: str
    source_id: str
    basis: str
    transaction_id: str
    logical_effect_sha256: str
    payload_sha256: str
    prior_lease_id: str
    prior_execution_attempt_sha256: str
    prior_executed_at: str
    idempotency_contract: str | None
    idempotency_key_sha256: str | None
    observed_at: str
    conclusion: str
    readback_sha256: str


class TrustedActionRetryVerifier(Protocol):
    verifier_id: str
    source_id: str

    def verify_action_retry(
        self, request: ActionRetryVerificationRequest
    ) -> VerifiedActionRetryObservation: ...


class CompletionKernel:
    def __init__(
        self,
        store: ContractStore | None = None,
        mode: str = "strict",
        retry_verifier: TrustedActionRetryVerifier | None = None,
    ) -> None:
        self.store = store or ContractStore()
        default_state = (Path.home() / ".agent-completion").resolve()
        self.default_state = default_state
        self._test_state_isolated = self.store.root.expanduser().resolve() != self.default_state
        if mode not in {"shadow", "hybrid", "strict"}:
            raise ValueError(f"unsupported enforcement mode: {mode}")
        if mode != "strict" and not self.test_mode:
            raise ValueError("non-strict completion modes are test-only")
        self.mode = mode
        self._retry_verifier = retry_verifier
        self._retry_verifier_id: str | None = None
        self._retry_source_id: str | None = None
        if retry_verifier is not None:
            try:
                self._retry_verifier_id = self._canonical_retry_identity(
                    retry_verifier.verifier_id, "verifier"
                )
                self._retry_source_id = self._canonical_retry_identity(
                    retry_verifier.source_id, "source"
                )
            except AttributeError as exc:
                raise ValueError(
                    "trusted action retry verifier must declare fixed verifier and source identities"
                ) from exc
            if self._retry_verifier_id == self._retry_source_id:
                raise ValueError(
                    "trusted action retry verifier and source identities must be distinct"
                )

    @staticmethod
    def _canonical_retry_identity(value: Any, label: str) -> str:
        if not isinstance(value, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,199}", value
        ):
            raise ValueError(
                f"trusted action retry verifier {label} identity is not canonical"
            )
        return value

    def _test_mode(self) -> bool:
        return self.test_mode

    @property
    def test_mode(self) -> bool:
        return os.environ.get("AGENT_COMPLETION_TEST_MODE") == "1" and self._test_state_isolated

    def start(
        self,
        *,
        harness: str,
        session_id: str,
        prompt: str,
        turn_id: str | None = None,
        task_class: str | None = None,
        risk_tier: str | None = None,
        non_trivial: bool | None = None,
        hook_policy: str | None = None,
        hook_activation_id: str | None = None,
    ) -> dict[str, Any]:
        inferred_class, inferred_risk, inferred_non_trivial = classify_prompt(prompt)
        if hook_policy == "internal_exempt":
            existing = self.store.load(harness, session_id)
            if existing and existing.get("status") == "active":
                if existing.get("hook_policy") != "internal_exempt":
                    # Host maintenance may overlap a user task in the same
                    # session. Leave the user-owned ledger byte-for-byte intact;
                    # the authenticated composite hook also bypasses its Stop.
                    passthrough = dict(existing)
                    passthrough["hook_policy"] = "internal_exempt"
                    return passthrough
                else:
                    existing["terminal_state"] = "clean_no_op"
                    existing["status"] = "closed"
                    existing["completion_certified"] = True
                    self.store.save(existing, session_id)
                    self.store.archive(existing, session_id)
            if hook_policy == "internal_exempt":
                contract = new_contract(
                    harness=harness,
                    session_id=session_id,
                    turn_id=turn_id,
                    prompt="Host-internal maintenance task",
                    task_class="general",
                    risk_tier="low",
                    non_trivial=False,
                )
                contract["prompt_hash"] = sha256_text(prompt)
                contract["requirements"] = []
                contract["receipts"] = []
                contract["gates"] = []
                contract["current_turn_requirement_ids"] = []
                contract["carried_requirement_ids"] = []
                contract["hook_policy"] = "internal_exempt"
                contract["hook_activation_id"] = hook_activation_id or None
                contract["external_outcome"] = {
                    "required": False,
                    "transaction_required": False,
                    "status": "not_applicable",
                    "evidence_links": [],
                }
                contract["independent_review"] = {
                    "required": False,
                    "status": "not_applicable",
                    "evidence_links": [],
                }
                self.store.save(contract, session_id)
                self.store.event(contract, "internal_prompt_exempted", raw_prompt_logged=False)
                return contract
        continuation_request = parse_task_consent_continuation_prompt(prompt)
        contract_kwargs: dict[str, Any] = {}
        if continuation_request is not None:
            created_at = utc_now()
            session_hash = safe_id(session_id, "session")
            turn_hash = safe_id(turn_id or uuid.uuid4().hex, "turn")
            contract_id = (
                f"{harness}-{session_hash}-{turn_hash}-{uuid.uuid4().hex[:8]}"
            )
            continuation_intent = self.store.issue_task_consent_continuation(
                continuation_request,
                contract_id=contract_id,
                prompt_hash=sha256_text(prompt),
                created_at=created_at,
            )
            contract_kwargs = {
                "contract_id_override": contract_id,
                "created_at_override": created_at,
                "turn_id_hash_override": turn_hash,
                "task_consent_continuation_intent": continuation_intent,
            }
        contract = new_contract(
            harness=harness,
            session_id=session_id,
            turn_id=turn_id,
            prompt=prompt,
            task_class=task_class or inferred_class,
            risk_tier=risk_tier or inferred_risk,
            non_trivial=inferred_non_trivial if non_trivial is None else non_trivial,
            **contract_kwargs,
        )
        contract["hook_activation_id"] = hook_activation_id or None
        existing = self.store.load(harness, session_id)
        current_turn_requirement_ids = [item["id"] for item in contract["requirements"]]
        carried_requirement_ids: list[str] = []
        carry_existing = bool(
            existing
            and existing.get("status") == "active"
            and _should_carry_existing_task(existing, contract, prompt)
        )
        if existing and existing.get("status") == "active" and not carry_existing:
            existing["detached_at_task_boundary"] = {
                "detached_at": utc_now(),
                "replacement_contract_id": contract["contract_id"],
                "unresolved_requirement_count": sum(
                    item.get("status") not in {"verified", "explicitly_removed_by_drew"}
                    for item in existing.get("requirements", [])
                ),
                "pending_action_count": len(
                    unresolved_action_transaction_ids(existing)
                ),
                "reason": "new unrelated user task",
            }
            self._resolve_unadjudicated(
                existing, status="detached", reason="new unrelated user task"
            )
            self.store.save(existing, session_id)
            self.store.event(
                existing,
                "contract_detached_at_task_boundary",
                replacement_contract_id=contract["contract_id"],
                raw_prompt_logged=False,
            )
            self.store.archive(existing, session_id)
            existing = None
        if existing and existing.get("status") == "active":
            current_turn_requirement_ids = []
            new_requirements = list(contract["requirements"])
            contract["requirements"] = []
            contract["receipts"] = []
            carried = [
                requirement
                for requirement in existing.get("requirements", [])
                if requirement.get("mandatory", True)
                and requirement.get("status") != "explicitly_removed_by_drew"
            ]
            for requirement in carried:
                clone = dict(requirement)
                clone["id"] = str(requirement["id"])
                clone["carried_from_contract"] = existing.get("contract_id")
                clone["amendments"] = list(requirement.get("amendments", []))
                remapped_links: list[str] = []
                evidence_id_map: dict[str, str] = {}
                copied_records: list[tuple[dict[str, Any], dict[str, Any]]] = []
                for old_id in requirement.get("evidence_links", []):
                    old_record = next(
                        (item for item in existing.get("evidence_records", []) if item.get("id") == old_id),
                        None,
                    )
                    if old_record is None:
                        continue
                    copied = dict(old_record)
                    copied["id"] = f"E{len(contract['evidence_records']) + 1:04d}"
                    copied["carried_from_evidence_id"] = old_id
                    copied["carried_from_contract"] = existing.get("contract_id")
                    copied["supersedes"] = []
                    contract["evidence_records"].append(copied)
                    evidence_id_map[str(old_id)] = copied["id"]
                    copied_records.append((copied, old_record))
                    remapped_links.append(copied["id"])
                for copied, old_record in copied_records:
                    copied["supersedes"] = [
                        evidence_id_map[str(old_superseded)]
                        for old_superseded in old_record.get("supersedes", [])
                        if str(old_superseded) in evidence_id_map
                        and evidence_id_map[str(old_superseded)] != copied["id"]
                    ]
                clone["evidence_links"] = remapped_links
                if clone.get("status") == "verified" and not remapped_links:
                    clone["status"] = "unproven"
                    clone["verified_at"] = None
                contract["requirements"].append(clone)
                carried_requirement_ids.append(clone["id"])
                contract.setdefault("receipts", []).append(
                    self._new_requirement_receipt(clone, str(contract.get("created_at") or utc_now()))
                )
            next_requirement = max(
                (int(item["id"][1:]) for item in contract["requirements"] if re.fullmatch(r"R\d+", item["id"])),
                default=0,
            )
            existing_intents = {
                re.sub(r"\W+", " ", str(item.get("normalized_intent") or "").lower()).strip()
                for item in contract["requirements"]
            }
            for requirement in new_requirements:
                intent_key = re.sub(
                    r"\W+", " ", str(requirement.get("normalized_intent") or "").lower()
                ).strip()
                if intent_key and intent_key in existing_intents:
                    continue
                next_requirement += 1
                requirement["id"] = f"R{next_requirement:03d}"
                contract["requirements"].append(requirement)
                existing_intents.add(intent_key)
                current_turn_requirement_ids.append(requirement["id"])
                contract["receipts"].append(
                    self._new_requirement_receipt(requirement, str(contract.get("created_at") or utc_now()))
                )
            for transaction in existing.get("action_transactions", []):
                status = str(transaction.get("status") or "")
                carried_transaction = dict(transaction)
                carried_transaction["carried_from_contract"] = existing.get("contract_id")
                if status == "authorized":
                    carried_transaction["status"] = "identity_asserted_previewed"
                    carried_transaction["authorization_consumed_at"] = None
                    carried_transaction.pop("approval_prompt_hash", None)
                for evidence_field in ("receipt_evidence_id", "resolution_evidence_id"):
                    original_evidence_id = str(transaction.get(evidence_field) or "")
                    if not original_evidence_id:
                        continue
                    old_receipt = next(
                        (
                            item for item in existing.get("evidence_records", [])
                            if item.get("id") == original_evidence_id
                        ),
                        None,
                    )
                    if old_receipt is not None:
                        copied_receipt = dict(old_receipt)
                        copied_receipt["id"] = f"E{len(contract['evidence_records']) + 1:04d}"
                        copied_receipt["carried_from_evidence_id"] = original_evidence_id
                        copied_receipt["carried_from_contract"] = existing.get("contract_id")
                        copied_receipt["supersedes"] = []
                        contract["evidence_records"].append(copied_receipt)
                        carried_transaction[evidence_field] = copied_receipt["id"]
                contract.setdefault("action_transactions", []).append(carried_transaction)
            if carried or contract.get("action_transactions"):
                existing_gate_ids = {item["id"] for item in contract.get("gates", [])}
                for gate in existing.get("gates", []):
                    if gate.get("hard") and gate.get("id") not in existing_gate_ids:
                        carried_gate = dict(gate)
                        carried_gate["status"] = "unproven"
                        carried_gate["evidence_links"] = []
                        carried_gate["carried_from_contract"] = existing.get("contract_id")
                        contract.setdefault("gates", []).append(carried_gate)
                        existing_gate_ids.add(str(gate["id"]))
            if existing.get("external_outcome", {}).get("transaction_required"):
                contract.setdefault("external_outcome", {})["transaction_required"] = True
            if contract.get("action_transactions"):
                self._require_external_transaction_gate(contract)
            for dimension, measurement in existing.get("quality", {}).items():
                if measurement.get("threshold") is not None and dimension in contract.get("quality", {}):
                    contract["quality"][dimension] = {
                        "score": None,
                        "threshold": measurement["threshold"],
                        "status": "unproven",
                        "evidence_links": [],
                        "carried_from_contract": existing.get("contract_id"),
                    }
            self._resolve_unadjudicated(
                existing, status="superseded", reason="replaced by a continuing contract"
            )
            self.store.save(existing, session_id)
            self.store.event(existing, "contract_superseded", new_contract_id=contract["contract_id"])
            self.store.archive(existing, session_id)
        else:
            current_turn_requirement_ids = [item["id"] for item in contract["requirements"]]
        contract["current_turn_requirement_ids"] = current_turn_requirement_ids
        contract["carried_requirement_ids"] = carried_requirement_ids
        if not contract.get("non_trivial"):
            contract["hook_policy"] = (
                "informational_followup" if carried_requirement_ids else "trivial_response"
            )
        self.store.save(contract, session_id)
        self.store.event(
            contract,
            "contract_created",
            task_class=contract["task_class"],
            risk_tier=contract["risk_tier"],
            requirement_count=len(contract["requirements"]),
            raw_prompt_logged=False,
        )
        self.store.event(contract, "prospective_task_observed", task_class=contract["task_class"])
        return contract

    def status(self, harness: str, session_id: str) -> dict[str, Any] | None:
        contract = self.store.load(harness, session_id)
        if not contract:
            return None
        return self._upgrade_contract(contract, session_id)

    @staticmethod
    def _validate_logical_task_id(logical_task_id: str) -> str:
        if not isinstance(logical_task_id, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9._:-]{0,199}", logical_task_id
        ):
            raise ValueError("logical_task_id must be a stable canonical identifier")
        return logical_task_id

    @staticmethod
    def _future_expiry(expires_at: str | None) -> str | None:
        if expires_at is None:
            return None
        try:
            expiry = datetime.fromisoformat(str(expires_at).replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("task consent expiry must be an ISO-8601 timestamp") from exc
        if expiry.tzinfo is None:
            raise ValueError("task consent expiry must be timezone-aware")
        if expiry <= datetime.now(timezone.utc):
            raise ValueError("task consent expiry must be in the future")
        return expiry.astimezone(timezone.utc).replace(microsecond=0).isoformat()

    def issue_task_consent_grant(
        self,
        harness: str,
        session_id: str,
        *,
        logical_task_id: str,
        scope: dict[str, Any],
        approved_by: str,
        evidence: str,
        expires_at: str | None = None,
    ) -> dict[str, Any]:
        """Issue local-only standing consent from the current user-bound prompt."""
        contract = self._required_contract(harness, session_id)
        logical_task_id = self._validate_logical_task_id(logical_task_id)
        canonical_scope = canonicalize_task_scope(scope)
        scope_digest = task_scope_sha256(canonical_scope)
        expires_at = self._future_expiry(expires_at)
        if approved_by != "Drew" or evidence != f"prompt_hash:{contract['prompt_hash']}":
            raise ValueError("task consent requires Drew and the active user-prompt hash")
        expected_intent = {
            "logical_task_id": logical_task_id,
            "scope_sha256": scope_digest,
        }
        if contract.get("task_consent_approval_intent") != expected_intent:
            raise ValueError(
                "active user prompt must explicitly approve task consent for the exact logical task and scope"
            )
        if contract.get("external_outcome", {}).get("required") or contract.get("action_transactions"):
            raise ValueError("task consent cannot be issued for a task with gated effects")

        grant_id = f"G{uuid.uuid4().hex[:16]}"
        approval_evidence_id = self._record_evidence(
            contract,
            kind="task_consent_grant_approval",
            target_id=grant_id,
            evidence=evidence,
            actor_id="Drew",
            trusted_prompt_hash=True,
        )
        # Persist the user-bound evidence before creating authority. A crash can
        # therefore leave harmless evidence without a grant, never a grant
        # without evidence.
        self.store.save(contract, session_id)
        git_base_policy = capture_git_base_policy(canonical_scope)
        git_base_policy_digest = git_base_policy_sha256(git_base_policy)
        now = utc_now()
        grant = {
            "schema_version": 3,
            "grant_id": grant_id,
            "logical_task_id": logical_task_id,
            "origin_contract_id": contract["contract_id"],
            "origin_prompt_hash": contract["prompt_hash"],
            "canonical_scope": canonical_scope,
            "scope_sha256": scope_digest,
            "allowed_local_action_classes": canonical_scope["allowed_local_action_classes"],
            "excluded_gated_effect_classes": list(EXCLUDED_GATED_EFFECT_CLASSES),
            "approval_evidence_id": approval_evidence_id,
            "state": "active",
            "revision": 0,
            "created_at": now,
            "updated_at": now,
            "expires_at": expires_at,
            "revoked_at": None,
            "closed_at": None,
            "git_base_policy": git_base_policy,
            "git_base_policy_id": f"P{git_base_policy_digest[:16]}",
            "git_base_policy_sha256": git_base_policy_digest,
            "grant_nonce": uuid.uuid4().hex,
        }
        created = self.store.create_task_consent_grant(grant)
        self.store.event(
            contract,
            "task_consent_grant_issued",
            grant_id=grant_id,
            logical_task_id_sha256=sha256_text(logical_task_id),
            scope_sha256=scope_digest,
            expires=bool(expires_at),
        )
        return created

    def task_grant_status(self, grant_id: str) -> dict[str, Any]:
        grant = self.store.task_consent_grant(grant_id)
        if grant is None:
            raise KeyError(f"unknown task consent grant: {grant_id}")
        expires_at = grant.get("expires_at")
        if grant.get("state") == "active" and expires_at:
            expiry = datetime.fromisoformat(str(expires_at).replace("Z", "+00:00"))
            if expiry <= datetime.now(timezone.utc):
                grant = dict(grant)
                grant["stored_state"] = "active"
                grant["state"] = "expired"
        return grant

    def evaluate_task_consent(
        self,
        *,
        grant_id: str,
        logical_task_id: str,
        scope: dict[str, Any],
        expected_revision: int,
        requested_action_class: str | None = None,
    ) -> dict[str, Any]:
        """Read-only exact-scope decision. Callers cannot mint or repair grants."""
        logical_task_id = self._validate_logical_task_id(logical_task_id)
        canonical_scope = canonicalize_task_scope(scope)
        scope_digest = task_scope_sha256(canonical_scope)
        try:
            grant = self.store.task_consent_grant(grant_id)
        except (RuntimeError, ValueError):
            return {
                "allowed": False,
                "reason": "task consent grant authority is invalid",
                "grant_id": grant_id,
                "logical_task_id": logical_task_id,
                "scope_sha256": scope_digest,
                "revision": None,
            }
        if grant is None:
            return {"allowed": False, "reason": "task consent grant is missing"}
        reasons: list[str] = []
        if grant.get("state") != "active":
            reasons.append(f"task consent grant is {grant.get('state') or 'invalid'}")
        expires_at = grant.get("expires_at")
        if expires_at and datetime.fromisoformat(str(expires_at).replace("Z", "+00:00")) <= datetime.now(timezone.utc):
            reasons.append("task consent grant is expired")
        if grant.get("logical_task_id") != logical_task_id:
            reasons.append("logical task does not match")
        if grant.get("scope_sha256") != scope_digest or grant.get("canonical_scope") != canonical_scope:
            reasons.append("canonical scope does not match")
        if grant.get("revision") != expected_revision:
            reasons.append("stale grant revision")
        if requested_action_class is not None:
            if requested_action_class not in grant.get("allowed_local_action_classes", []):
                reasons.append("requested action class is not granted")
        return {
            "allowed": not reasons,
            "reason": "; ".join(reasons) if reasons else "active exact-scope local task consent",
            "grant_id": grant_id,
            "logical_task_id": logical_task_id,
            "scope_sha256": scope_digest,
            "revision": grant.get("revision"),
        }

    def revoke_task_consent_grant(
        self, grant_id: str, *, expected_revision: int, reason: str
    ) -> dict[str, Any]:
        if not reason.strip():
            raise ValueError("task consent revocation requires a reason")
        current = self.store.task_consent_grant(
            grant_id, verify_live_policy=False
        )
        if current is None:
            raise KeyError(f"unknown task consent grant: {grant_id}")
        if current.get("state") != "active":
            raise ValueError("task consent grant is not active")
        grant = self.store.transition_task_consent_grant(
            grant_id,
            state="revoked",
            expected_revision=expected_revision,
            reason=redact_text(reason, 1000),
            timestamp_field="revoked_at",
        )
        self.store.event(
            None,
            "task_consent_grant_revoked",
            harness="generic",
            grant_id=grant_id,
            logical_task_id_sha256=sha256_text(str(grant["logical_task_id"])),
        )
        return grant

    def close_task_consent_grant(
        self, grant_id: str, *, expected_revision: int, reason: str
    ) -> dict[str, Any]:
        if not reason.strip():
            raise ValueError("task consent closure requires a reason")
        current = self.store.task_consent_grant(
            grant_id, verify_live_policy=False
        )
        if current is None:
            raise KeyError(f"unknown task consent grant: {grant_id}")
        if current.get("state") != "active":
            raise ValueError("task consent grant is not active")
        return self.store.transition_task_consent_grant(
            grant_id,
            state="closed",
            expected_revision=expected_revision,
            reason=redact_text(reason, 1000),
            timestamp_field="closed_at",
        )

    def expire_task_consent_grant(
        self, grant_id: str, *, expected_revision: int
    ) -> dict[str, Any]:
        current = self.store.task_consent_grant(
            grant_id, verify_live_policy=False
        )
        if current is None:
            raise KeyError(f"unknown task consent grant: {grant_id}")
        expires_at = current.get("expires_at")
        if not expires_at:
            raise ValueError("task consent grant has no expiry")
        expiry = datetime.fromisoformat(str(expires_at).replace("Z", "+00:00"))
        if expiry > datetime.now(timezone.utc):
            raise ValueError("task consent grant has not expired")
        if "expired" not in TASK_GRANT_STATES:
            raise AssertionError("kernel task grant state model is invalid")
        return self.store.transition_task_consent_grant(
            grant_id,
            state="expired",
            expected_revision=expected_revision,
            reason="configured task consent expiry reached",
            timestamp_field="expired_at",
        )

    @staticmethod
    def _new_task_attempt(
        *,
        grant: dict[str, Any],
        attempt: dict[str, Any],
        continuation_contract: dict[str, Any],
    ) -> dict[str, Any]:
        required = {
            "control_plane_task_id", "worker_runtime_id", "attempt_number",
            "worker_generation", "chat_or_context_generation", "role", "model", "effort",
            "worktree_path", "branch", "base_commit", "base_tree",
        }
        allowed = required | {"attempt_id"}
        if not isinstance(attempt, dict) or set(attempt) - allowed or not required.issubset(attempt):
            raise ValueError("task attempt fields must match the kernel schema exactly")
        for label in ("control_plane_task_id", "worker_runtime_id", "role", "model", "effort", "branch"):
            value = attempt[label]
            if not isinstance(value, str) or not value or value != value.strip() or "\x00" in value:
                raise ValueError(f"task attempt {label} must be a non-empty canonical string")
        for label in ("attempt_number", "worker_generation", "chat_or_context_generation"):
            value = attempt[label]
            minimum = 1 if label == "attempt_number" else 0
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"task attempt {label} must be an integer >= {minimum}")
        worktree_path = attempt["worktree_path"]
        if not isinstance(worktree_path, str) or not worktree_path.startswith("/") or str(Path(worktree_path)) != worktree_path:
            raise ValueError("task attempt worktree_path must be an absolute canonical path")
        for label in ("base_commit", "base_tree"):
            if not isinstance(attempt[label], str) or not re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", attempt[label]):
                raise ValueError(f"task attempt {label} must be a Git object id")
        checkout_verification_sha256 = verify_task_attempt_checkout(
            grant["canonical_scope"],
            attempt,
            git_base_policy=grant["git_base_policy"],
            git_base_policy_id=grant["git_base_policy_id"],
            expected_git_base_policy_sha256=grant["git_base_policy_sha256"],
        )
        attempt_id = attempt.get("attempt_id") or f"T{uuid.uuid4().hex[:16]}"
        if not isinstance(attempt_id, str) or not re.fullmatch(r"T[a-f0-9]{16}", attempt_id):
            raise ValueError("task attempt_id must be a kernel attempt identifier")
        now = utc_now()
        continuation_intent = continuation_contract[
            "task_consent_continuation_intent"
        ]
        return {
            "schema_version": 3,
            "attempt_id": attempt_id,
            "grant_id": grant["grant_id"],
            "logical_task_id": grant["logical_task_id"],
            "scope_sha256": grant["scope_sha256"],
            "continuation_contract_id": continuation_contract["contract_id"],
            "continuation_prompt_hash": continuation_contract["prompt_hash"],
            "control_plane_task_id_sha256": sha256_text(attempt["control_plane_task_id"]),
            "worker_runtime_id_sha256": sha256_text(attempt["worker_runtime_id"]),
            "attempt_number": attempt["attempt_number"],
            "worker_generation": attempt["worker_generation"],
            "chat_or_context_generation": attempt["chat_or_context_generation"],
            "role": attempt["role"],
            "model": attempt["model"],
            "effort": attempt["effort"],
            "worktree_path_sha256": sha256_text(worktree_path),
            "branch_sha256": sha256_text(attempt["branch"]),
            "base_commit": attempt["base_commit"],
            "base_tree": attempt["base_tree"],
            "state": "registered",
            "revision": 0,
            "created_at": now,
            "updated_at": now,
            "finished_at": None,
            "git_base_policy_id": grant["git_base_policy_id"],
            "git_base_policy_sha256": grant["git_base_policy_sha256"],
            "checkout_verification_sha256": checkout_verification_sha256,
            "grant_revision_at_registration": continuation_intent[
                "grant_revision"
            ],
            "continuation_issued_sequence": continuation_intent[
                "continuation_issued_sequence"
            ],
            "continuation_binding_sha256": continuation_intent[
                "continuation_binding_sha256"
            ],
        }

    def register_task_attempt(
        self,
        *,
        grant_id: str,
        logical_task_id: str,
        scope: dict[str, Any],
        expected_grant_revision: int,
        attempt: dict[str, Any],
        continuation_contract_id: str,
    ) -> dict[str, Any]:
        logical_task_id = self._validate_logical_task_id(logical_task_id)
        canonical_scope = canonicalize_task_scope(scope)
        scope_digest = task_scope_sha256(canonical_scope)
        grant = self.store.task_consent_grant(grant_id)
        if grant is None:
            raise ValueError("task consent grant is missing")
        if (
            grant.get("logical_task_id") != logical_task_id
            or grant.get("scope_sha256") != scope_digest
            or grant.get("canonical_scope") != canonical_scope
        ):
            raise ValueError(
                "task attempt does not match the grant logical task and exact scope"
            )
        loaded = self.store.load_by_contract_id(continuation_contract_id)
        if loaded is None:
            raise ValueError("task attempt requires an active user-bound continuation contract")
        continuation_contract, _, _ = loaded
        continuation_intent = continuation_contract.get(
            "task_consent_continuation_intent"
        )
        if (
            not isinstance(continuation_intent, dict)
            or continuation_intent.get("logical_task_id") != logical_task_id
            or continuation_intent.get("scope_sha256") != scope_digest
            or continuation_intent.get("grant_id") != grant_id
        ):
            raise ValueError(
                "task attempt continuation must bind the exact grant, logical task, and scope"
            )
        record = self._new_task_attempt(
            grant=grant,
            attempt=attempt,
            continuation_contract=continuation_contract,
        )
        created = self.store.register_task_attempt(
            record,
            expected_grant_revision=expected_grant_revision,
            verified_checkout=attempt,
        )
        self.store.event(
            None,
            "task_attempt_registered",
            harness="generic",
            grant_id=grant_id,
            attempt_id=created["attempt_id"],
            scope_sha256=created["scope_sha256"],
        )
        return created

    def set_task_attempt_state(
        self, attempt_id: str, state: str, *, expected_revision: int
    ) -> dict[str, Any]:
        if state not in TASK_ATTEMPT_STATES - {"registered"}:
            raise ValueError(f"invalid task attempt state: {state}")
        current = self.store.task_attempt(attempt_id)
        if current is None:
            raise KeyError(f"unknown task attempt: {attempt_id}")
        transitions = {
            "registered": {"running", "completed", "failed", "blocked", "cancelled"},
            "running": {"completed", "failed", "blocked", "cancelled"},
        }
        if state not in transitions.get(str(current.get("state")), set()):
            raise ValueError("task attempt state transition is not allowed")
        return self.store.transition_task_attempt(
            attempt_id, state=state, expected_revision=expected_revision
        )

    def _upgrade_contract(self, contract: dict[str, Any], session_id: str) -> dict[str, Any]:
        changed = False
        if contract.get("schema_version") != 2:
            contract["schema_version"] = 2
            changed = True
        task_class = str(contract.get("task_class") or "general")
        task_pack = load_task_pack(task_class)
        if "loop" not in contract:
            contract["loop"] = {
                "iteration": 0, "stagnation_count": 0,
                "last_evidence_fingerprint": None, "state": "active",
            }
            changed = True
        if "evidence_records" not in contract:
            contract["evidence_records"] = []
            changed = True
        if "action_transactions" not in contract:
            contract["action_transactions"] = []
            changed = True
        for transaction in contract.get("action_transactions", []):
            changed = self._upgrade_action_transaction_fields(transaction) or changed
        if "worker_receipts" not in contract:
            contract["worker_receipts"] = []
            changed = True
        if "hook_policy" not in contract:
            contract["hook_policy"] = (
                "verified_completion" if contract.get("non_trivial", True) else "trivial_response"
            )
            changed = True
        if "current_turn_requirement_ids" not in contract:
            contract["current_turn_requirement_ids"] = [
                str(item.get("id")) for item in contract.get("requirements", []) if item.get("id")
            ]
            changed = True
        if "carried_requirement_ids" not in contract:
            contract["carried_requirement_ids"] = []
            changed = True
        existing_receipts = {item.get("requirement_id") for item in contract.get("receipts", [])}
        contract.setdefault("receipts", [])
        for requirement in contract.get("requirements", []):
            if requirement.get("id") not in existing_receipts:
                contract["receipts"].append(self._new_requirement_receipt(requirement, contract.get("created_at") or utc_now()))
                changed = True
                continue
            receipt = next(
                item for item in contract["receipts"] if item.get("requirement_id") == requirement.get("id")
            )
            if requirement.get("status") == "verified" and receipt.get("verification_status") != "verified":
                receipt.update(
                    {
                        "state": "verified",
                        "completed_at": requirement.get("verified_at"),
                        "verified_at": requirement.get("verified_at"),
                        "verification_status": "verified",
                        "evidence_links": list(requirement.get("evidence_links", [])),
                    }
                )
                changed = True
        if contract.get("task_pack") != task_pack:
            contract["task_pack"] = task_pack
            changed = True
        for requirement in contract.get("requirements", []):
            if not requirement.get("acceptance_evidence"):
                requirement["acceptance_evidence"] = list(task_pack.get("evidence", []))
                changed = True
        reconstructed_prompt = "\n".join(
            str(item.get("source_text") or "") for item in contract.get("requirements", [])
        )
        existing_gate_ids = {item.get("id") for item in contract.get("gates", [])}
        if contract.get("non_trivial") or contract.get("external_outcome", {}).get("required"):
            for gate in default_gates(
                str(contract.get("risk_tier") or "low"), task_class, reconstructed_prompt
            ):
                if gate["id"] not in existing_gate_ids:
                    contract.setdefault("gates", []).append(gate)
                    existing_gate_ids.add(gate["id"])
                    changed = True
        if contract.get("harness") == "aside" and "external_outcome" not in existing_gate_ids:
            contract.setdefault("gates", []).append(
                {
                    "id": "external_outcome",
                    "description": "The real external state matches the claimed outcome",
                    "hard": True,
                    "status": "unproven",
                    "evidence_links": [],
                }
            )
            contract.setdefault("external_outcome", {})["required"] = True
            contract["external_outcome"]["status"] = "unproven"
            contract["external_outcome"].setdefault("evidence_links", [])
            changed = True
        external = contract.setdefault("external_outcome", {})
        if "transaction_required" not in external:
            external["transaction_required"] = external_outcome_required(reconstructed_prompt)
            changed = True
        if contract.get("action_transactions"):
            changed = self._require_external_transaction_gate(contract) or changed
        if changed:
            self.store.save(contract, session_id)
            self.store.event(contract, "contract_schema_upgraded", task_class=task_class)
        return contract

    def _upgrade_action_transaction_fields(self, transaction: dict[str, Any]) -> bool:
        """Add audit-only transaction fields without changing legacy authority."""
        changed = False
        defaults: tuple[tuple[str, Any], ...] = (
            ("logical_task_id", None),
            ("idempotency_contract", None),
            ("idempotency_key_sha256", None),
            ("execution_leases", []),
            ("execution_attempts", []),
            ("retry_evidence", []),
        )
        for field, default in defaults:
            if field not in transaction:
                transaction[field] = list(default) if isinstance(default, list) else default
                changed = True
        if "logical_effect_sha256" not in transaction:
            transaction["logical_effect_sha256"] = action_logical_effect_sha256(
                transaction
            )
            changed = True
        # An already-consumed legacy authorization was executable before this
        # migration. Materialize that one existing lease; do not mint another.
        if (
            transaction.get("status") == "authorized_pending_execution"
            and not transaction.get("execution_leases")
        ):
            self._issue_execution_lease(transaction, basis="legacy_consumed_authorization")
            changed = True
        return changed

    @staticmethod
    def _new_requirement_receipt(requirement: dict[str, Any], requested_at: str) -> dict[str, Any]:
        requirement_state = str(requirement.get("status") or "unproven")
        state = "verified" if requirement_state == "verified" else "requested"
        verified_at = requirement.get("verified_at") if state == "verified" else None
        return {
            "requirement_id": requirement["id"],
            "state": state,
            "actor": "lead",
            "owner": "lead",
            "requested_at": requested_at,
            "completed_at": verified_at,
            "verified_at": verified_at,
            "evidence_links": list(requirement.get("evidence_links", [])),
            "side_effects": [],
            "approval_dependency": requirement.get("approval_dependency"),
            "verification_status": "verified" if state == "verified" else "unproven",
            "residual_risk": None,
            "parent_integration_status": "not_applicable",
        }

    @staticmethod
    def _update_requirement_receipt(
        contract: dict[str, Any], requirement_id: str, state: str, evidence_id: str
    ) -> None:
        for receipt in contract.get("receipts", []):
            if receipt.get("requirement_id") != requirement_id:
                continue
            receipt["state"] = state
            receipt.setdefault("evidence_links", []).append(evidence_id)
            if state in {"completed", "verified"}:
                receipt["completed_at"] = utc_now()
            if state == "verified":
                receipt["verified_at"] = utc_now()
                receipt["verification_status"] = "verified"
            elif state in {"failed", "deferred", "blocked", "approval_required"}:
                receipt["verification_status"] = "unresolved"
            return

    def _required_contract(self, harness: str, session_id: str) -> dict[str, Any]:
        contract = self.store.load(harness, session_id)
        if not contract:
            raise KeyError(f"no active contract for {harness}:{session_id}")
        contract = self._upgrade_contract(contract, session_id)
        errors = validate_contract(contract)
        if errors:
            raise ValueError("invalid contract: " + "; ".join(errors))
        return contract

    def verify_requirement(self, harness: str, session_id: str, requirement_id: str, evidence: str) -> dict[str, Any]:
        contract = self._required_contract(harness, session_id)
        for requirement in contract["requirements"]:
            if requirement["id"] == requirement_id:
                evidence_id = self._record_evidence(
                    contract, kind="requirement", target_id=requirement_id, evidence=evidence, allow_url=False
                )
                requirement["status"] = "verified"
                requirement["verified_at"] = utc_now()
                requirement["evidence_links"].append(evidence_id)
                self._update_requirement_receipt(contract, requirement_id, "verified", evidence_id)
                self.store.save(contract, session_id)
                self.store.event(contract, "requirement_verified", requirement_id=requirement_id)
                return contract
        raise KeyError(f"unknown requirement: {requirement_id}")

    def set_requirement_state(
        self, harness: str, session_id: str, requirement_id: str, state: str, evidence: str
    ) -> dict[str, Any]:
        if state not in {"completed", "failed", "deferred", "blocked", "approval_required", "explicitly_removed_by_drew"}:
            raise ValueError(f"unsupported non-verification state: {state}")
        contract = self._required_contract(harness, session_id)
        for requirement in contract["requirements"]:
            if requirement["id"] == requirement_id:
                if state == "explicitly_removed_by_drew":
                    expected = f"prompt_hash:{contract['prompt_hash']}"
                    if evidence != expected:
                        raise ValueError("explicit removal requires the active user-prompt hash")
                    if contract.get("requirement_removal_intent") != {"requirement_id": requirement_id}:
                        raise ValueError(f"active prompt must explicitly remove requirement {requirement_id}")
                    evidence_id = self._record_evidence(
                        contract, kind="user_prompt_approval", target_id=requirement_id, evidence=evidence,
                        trusted_prompt_hash=True,
                    )
                else:
                    evidence_id = self._record_evidence(
                        contract, kind="requirement_state", target_id=requirement_id, evidence=evidence,
                        allow_url=False,
                    )
                requirement["status"] = state
                requirement["verified_at"] = utc_now()
                requirement["evidence_links"].append(evidence_id)
                receipt_state = "deferred" if state == "explicitly_removed_by_drew" else state
                self._update_requirement_receipt(contract, requirement_id, receipt_state, evidence_id)
                self.store.save(contract, session_id)
                self.store.event(contract, "requirement_state_changed", requirement_id=requirement_id, state=state)
                return contract
        raise KeyError(f"unknown requirement: {requirement_id}")

    def verify_gate(self, harness: str, session_id: str, gate_id: str, evidence: str) -> dict[str, Any]:
        contract = self._required_contract(harness, session_id)
        if gate_id == "independent_review":
            raise ValueError("independent_review must be recorded with record_independent_review")
        if gate_id == "external_outcome":
            transactions = contract.get("action_transactions", [])
            if contract.get("external_outcome", {}).get("transaction_required") and not transactions:
                raise ValueError("external_outcome requires at least one verified action transaction")
            pending = unresolved_action_transaction_ids(contract)
            if pending:
                raise ValueError(f"external_outcome requires verified readback for transactions: {pending}")
        for gate in contract["gates"]:
            if gate["id"] == gate_id:
                evidence_id = self._record_evidence(
                    contract, kind="gate", target_id=gate_id, evidence=evidence,
                    allow_url=gate_id == "source_coverage",
                )
                gate["status"] = "passed"
                gate["evidence_links"].append(evidence_id)
                if gate_id == "external_outcome":
                    contract["external_outcome"]["status"] = "passed"
                    contract["external_outcome"]["evidence_links"].append(evidence_id)
                self.store.save(contract, session_id)
                self.store.event(contract, "gate_passed", gate_id=gate_id)
                return contract
        raise KeyError(f"unknown gate: {gate_id}")

    def reclassify_external_outcome_not_applicable(
        self, harness: str, session_id: str, evidence: str
    ) -> dict[str, Any]:
        contract = self._required_contract(harness, session_id)
        requirement_text = "\n".join(
            str(item.get("source_text") or "") for item in contract.get("requirements", [])
        )
        reclassified_task_class, _, _ = classify_prompt(requirement_text)
        if external_outcome_required(requirement_text) or reclassified_task_class == "external_action":
            raise ValueError("external outcome remains required by the active requirements")
        if contract.get("action_transactions"):
            raise ValueError("cannot reclassify external outcome after an action transaction exists")
        evidence_id = self._record_evidence(
            contract,
            kind="gate_reclassification",
            target_id="external_outcome",
            evidence=evidence,
            allow_url=False,
        )
        gate = next((item for item in contract.get("gates", []) if item["id"] == "external_outcome"), None)
        if gate:
            gate["status"] = "not_applicable"
            gate["evidence_links"].append(evidence_id)
        contract["external_outcome"] = {
            "required": False,
            "transaction_required": False,
            "status": "not_applicable",
            "evidence_links": [evidence_id],
        }
        # Reclassification is based on the current source requirements, not the
        # stale task class that caused the false positive. Otherwise any
        # non-release classifier bug is impossible to recover from even after
        # the classifier is corrected.
        task_pack = load_task_pack(reclassified_task_class)
        contract["task_class"] = reclassified_task_class
        contract["task_pack"] = task_pack
        for requirement in contract.get("requirements", []):
            requirement["acceptance_evidence"] = list(task_pack.get("evidence", []))
        self.store.save(contract, session_id)
        self.store.event(contract, "external_outcome_reclassified_not_applicable")
        return contract

    def _record_evidence(
        self,
        contract: dict[str, Any],
        *,
        kind: str,
        target_id: str,
        evidence: str,
        actor_id: str = "lead",
        command: str | None = None,
        cwd: str | None = None,
        scope: str = "targeted",
        artifact_hash: str | None = None,
        exit_status: int | None = None,
        independent: bool = False,
        trusted_prompt_hash: bool = False,
        allow_url: bool = False,
        trusted_internal: bool = False,
    ) -> str:
        verified_source = False
        normalized = evidence.strip()
        if trusted_internal and normalized.startswith("internal:"):
            verified_source = True
        elif trusted_prompt_hash and re.fullmatch(r"prompt_hash:[a-f0-9]{64}", normalized):
            verified_source = True
        elif normalized.startswith("file:"):
            path = Path(normalized[5:]).expanduser().resolve()
            if not path.is_file():
                raise ValueError(f"evidence file does not exist: {path}")
            observed_artifact_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            if artifact_hash is not None and artifact_hash != observed_artifact_hash:
                raise ValueError("evidence file changed after validation")
            artifact_hash = observed_artifact_hash
            verified_source = True
        elif allow_url and normalized.startswith("url:https://"):
            raise ValueError("URLs must be captured inside a hashed local evidence artifact")
        elif self._test_mode():
            verified_source = True
        if not verified_source:
            raise ValueError("passing evidence must be a hashed file:/absolute/path or trusted prompt hash")
        records = contract.setdefault("evidence_records", [])
        source_path = str(path) if normalized.startswith("file:") else None
        supersedes = [
            str(record["id"])
            for record in records
            if record.get("kind") == kind and record.get("target_id") == target_id
            and source_path is not None and record.get("source_path") == source_path
        ]
        existing_numbers = [
            int(str(record["id"])[1:])
            for record in records
            if re.fullmatch(r"E\d+", str(record.get("id") or ""))
        ]
        evidence_id = f"E{max(existing_numbers, default=0) + 1:04d}"
        records.append(
            {
                "id": evidence_id,
                "kind": kind,
                "target_id": target_id,
                "actor_id": redact_text(actor_id, 100),
                "independent": independent,
                "recorded_at": utc_now(),
                "evidence": redact_text(evidence, 2000),
                "command": redact_text(command, 1000) if command else None,
                "cwd_hash": sha256_text(cwd) if cwd else None,
                "scope": scope,
                "artifact_hash": artifact_hash,
                "source_path": source_path,
                "exit_status": exit_status,
                "verified_source": True,
                "test_only": self._test_mode() and not normalized.startswith(("file:", "internal:", "prompt_hash:")),
                "supersedes": supersedes,
            }
        )
        return evidence_id

    def _evidence_freshness_errors(self, contract: dict[str, Any]) -> list[str]:
        errors: list[str] = []
        evidence_by_id = {
            str(record.get("id") or ""): record for record in contract.get("evidence_records", [])
        }
        superseded_ids = {
            str(evidence_id)
            for record in contract.get("evidence_records", [])
            for evidence_id in record.get("supersedes", [])
            if str(evidence_id) in evidence_by_id
            and evidence_supersession_valid(record, evidence_by_id[str(evidence_id)])
        }
        for record in contract.get("evidence_records", []):
            if str(record.get("id") or "") in superseded_ids:
                continue
            if record.get("test_only") and not self._test_mode():
                errors.append(f"test-only evidence {record.get('id', 'unknown')} is invalid outside isolated test mode")
                continue
            source_path = record.get("source_path")
            if not source_path and str(record.get("evidence") or "").startswith("file:"):
                source_path = str(record["evidence"])[5:]
            if not source_path:
                continue
            path = Path(str(source_path)).expanduser().resolve()
            evidence_id = str(record.get("id") or "unknown")
            if not path.is_file():
                errors.append(f"stale evidence {evidence_id}: file missing")
                continue
            current_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            if current_hash != record.get("artifact_hash"):
                errors.append(f"stale evidence {evidence_id}: artifact hash changed")
        return errors

    def record_independent_review(
        self,
        harness: str,
        session_id: str,
        *,
        reviewer_id: str,
        verdict: str,
        evidence: str,
    ) -> dict[str, Any]:
        if verdict not in {"passed", "failed"}:
            raise ValueError("review verdict must be passed or failed")
        contract = self._required_contract(harness, session_id)
        if reviewer_id == contract.get("generator_id", "lead") or not reviewer_id.startswith("subagent:"):
            raise ValueError("independent reviewer cannot be the generator")
        evidence_id = self._record_evidence(
            contract,
            kind="independent_review",
            target_id="independent_review",
            evidence=evidence,
            actor_id=reviewer_id,
            independent=True,
            allow_url=False,
        )
        contract["independent_review"]["status"] = verdict
        contract["independent_review"]["reviewer_id"] = redact_text(reviewer_id, 100)
        contract["independent_review"]["evidence_links"].append(evidence_id)
        for gate in contract["gates"]:
            if gate["id"] == "independent_review":
                gate["status"] = verdict
                gate["evidence_links"].append(evidence_id)
        self.store.save(contract, session_id)
        self.store.event(contract, "independent_review_recorded", verdict=verdict, reviewer_id=redact_text(reviewer_id, 100))
        return contract

    def fail_gate(self, harness: str, session_id: str, gate_id: str, evidence: str) -> dict[str, Any]:
        contract = self._required_contract(harness, session_id)
        for gate in contract["gates"]:
            if gate["id"] == gate_id:
                evidence_id = self._record_evidence(contract, kind="gate_failure", target_id=gate_id, evidence=evidence)
                gate["status"] = "failed"
                gate["evidence_links"].append(evidence_id)
                self.store.save(contract, session_id)
                self.store.event(contract, "gate_failed", gate_id=gate_id)
                return contract
        raise KeyError(f"unknown gate: {gate_id}")

    def _resolve_unadjudicated(self, contract: dict[str, Any], *, status: str, reason: str) -> None:
        """Give an archived-but-unfinished contract an honest resolution.

        Three call sites archive a contract that never reached `finalize`: a new unrelated
        task detaches the old one, a supersession replaces it, and the staleness sweep
        suspends it. Only the sweep resolved anything; the other two froze the record
        mid-flight, so 329 of 2968 live history records carry a `terminal_state` on a
        contract still marked `active`, and 65 of those say `success`.

        `terminal_state` is deliberately **kept**, including a success. It is the agent's
        CLAIM, and `test_inactive_uncertified_terminal_is_archived_without_verified_success`
        is the shipped decision that the claim is preserved while
        `completion_certified` records whether anything adjudicated it — a first draft of
        this method discarded the claim instead and that test is what caught it. Throwing
        the claim away would also destroy the only evidence of what the run believed, which
        is the interesting part of an abandoned contract.

        What every one of the three now gets is the pair the sweep already had: a `status`
        that is a resolution rather than `active`, and `completion_certified = False`. Those
        two together are what make an unadjudicated success readable as one.
        """
        if status not in RESOLVED_STATES:
            raise ValueError(f"not a resolution: {status}")
        contract["status"] = status
        contract["lifecycle_resolution"] = reason
        contract["completion_certified"] = False

    def set_terminal(self, harness: str, session_id: str, state: str, evidence: str = "") -> dict[str, Any]:
        if state not in TERMINAL_STATES:
            raise ValueError(f"invalid terminal state: {state}")
        contract = self._required_contract(harness, session_id)
        contract["terminal_state"] = state
        if state in NON_SUCCESS_STATES and not evidence:
            raise ValueError("non-success terminal states require evidence")
        if evidence:
            evidence_id = self._record_evidence(
                contract, kind="terminal_state", target_id=state, evidence=evidence, allow_url=False
            )
            contract["residual_risks"].append(evidence_id)
        self.store.save(contract, session_id)
        self.store.event(contract, "terminal_state_requested", state=state)
        return contract

    def checkpoint(self, harness: str, session_id: str, summary: str, evidence: list[str]) -> dict[str, Any]:
        contract = self._required_contract(harness, session_id)
        contract["checkpoint"] = {
            "created_at": utc_now(),
            "summary": redact_text(summary, 2000),
            "evidence_links": [redact_text(item, 1000) for item in evidence],
            "unresolved_requirements": [
                requirement["id"] for requirement in contract["requirements"] if requirement["status"] != "verified"
            ],
        }
        self.store.save(contract, session_id)
        self.store.event(contract, "checkpoint_written", unresolved=len(contract["checkpoint"]["unresolved_requirements"]))
        return contract

    def begin_action_transaction(
        self,
        harness: str,
        session_id: str,
        *,
        action_type: str,
        channel: str,
        active_identity: str,
        target: str,
        payload_hash: str,
        expected_readback_hash: str,
        requirement_ids: list[str] | None = None,
        ttl_seconds: int = 600,
        idempotency_contract: str | None = None,
        idempotency_key: str | None = None,
        logical_task_id: str | None = None,
    ) -> dict[str, Any]:
        contract = self._required_contract(harness, session_id)
        if not 1 <= ttl_seconds <= 3600:
            raise ValueError("action transaction ttl must be between 1 and 3600 seconds")
        for label, value in (("payload_hash", payload_hash), ("expected_readback_hash", expected_readback_hash)):
            if not re.fullmatch(r"[a-f0-9]{64}", value):
                raise ValueError(f"{label} must be a SHA-256")
        if payload_hash == expected_readback_hash:
            raise ValueError(
                "expected_readback_hash must identify expected external state, not the action payload"
            )
        for label, value in (("action_type", action_type), ("channel", channel), ("active_identity", active_identity), ("target", target)):
            if not value.strip():
                raise ValueError(f"{label} must be non-empty")
        if (idempotency_contract is None) != (idempotency_key is None):
            raise ValueError("provider idempotency contract and key must be supplied together")
        if idempotency_contract is not None:
            if idempotency_contract not in PROVIDER_IDEMPOTENCY_CONTRACTS:
                raise ValueError("provider idempotency contract is not allowlisted")
            if (
                not isinstance(idempotency_key, str)
                or not idempotency_key
                or idempotency_key != idempotency_key.strip()
                or len(idempotency_key) > 1000
            ):
                raise ValueError("provider idempotency key must be a non-empty canonical string")
        if logical_task_id is not None:
            logical_task_id = self._validate_logical_task_id(logical_task_id)
        now = datetime.now(timezone.utc).replace(microsecond=0)
        known_requirement_ids = {
            str(item.get("id") or "") for item in contract.get("requirements", [])
        }
        if requirement_ids is None:
            requirement_ids = [
                requirement_id
                for requirement_id in contract.get("current_turn_requirement_ids", [])
                if requirement_id in known_requirement_ids
                and next(
                    item for item in contract["requirements"] if item["id"] == requirement_id
                ).get("status") not in {"verified", "explicitly_removed_by_drew"}
            ]
            if not requirement_ids:
                requirement_ids = [
                    str(item["id"])
                    for item in contract.get("requirements", [])
                    if item.get("mandatory", True)
                    and item.get("status") not in {"verified", "explicitly_removed_by_drew"}
                ]
        unknown_requirement_ids = set(requirement_ids) - known_requirement_ids
        if unknown_requirement_ids:
            raise ValueError(
                "action transaction references unknown requirements: "
                + ",".join(sorted(unknown_requirement_ids))
            )
        transaction = {
            "transaction_id": f"A{uuid.uuid4().hex[:16]}",
            "action_type": redact_text(action_type, 100),
            "channel": redact_text(channel, 100),
            "active_identity_hash": sha256_text(active_identity),
            "target_hash": sha256_text(target),
            "payload_hash": payload_hash,
            "expected_readback_hash": expected_readback_hash,
            "logical_task_id": logical_task_id,
            "idempotency_contract": idempotency_contract,
            "idempotency_key_sha256": sha256_text(idempotency_key) if idempotency_key else None,
            "requirement_ids": list(dict.fromkeys(requirement_ids)),
            "prompt_hash": contract["prompt_hash"],
            "created_at": now.isoformat(),
            "expires_at": (now + timedelta(seconds=ttl_seconds)).isoformat(),
            "status": "identity_asserted_previewed",
            "authorization_consumed_at": None,
            "readback_hash": None,
            "rollback_status": "not_required",
            "receipt_hash": None,
            "execution_leases": [],
            "execution_attempts": [],
            "retry_evidence": [],
        }
        transaction["logical_effect_sha256"] = action_logical_effect_sha256(
            transaction
        )
        contract.setdefault("action_transactions", []).append(transaction)
        self._require_external_transaction_gate(contract)
        self.store.save(contract, session_id)
        self.store.event(
            contract,
            "action_transaction_started",
            transaction_id=transaction["transaction_id"],
            action_type=transaction["action_type"],
            channel=transaction["channel"],
        )
        return transaction

    @staticmethod
    def _logical_effect_sha256(transaction: dict[str, Any]) -> str:
        return action_logical_effect_sha256(transaction)

    @staticmethod
    def _issue_execution_lease(
        transaction: dict[str, Any], *, basis: str, evidence_id: str | None = None
    ) -> dict[str, Any]:
        if any(
            lease.get("consumed_at") is None and lease.get("cancelled_at") is None
            for lease in transaction.get("execution_leases", [])
        ):
            raise ValueError("action transaction already has an unused execution lease")
        lease = {
            "lease_id": f"L{uuid.uuid4().hex[:16]}",
            "issued_at": utc_now(),
            "basis": basis,
            "evidence_id": evidence_id,
            "claimed_at": None,
            "execution_token_sha256": None,
            "consumed_at": None,
            "cancelled_at": None,
        }
        transaction.setdefault("execution_leases", []).append(lease)
        return lease

    def action_approval_request_decision(
        self, harness: str, session_id: str, assistant_text: str
    ) -> FinalizationDecision | None:
        """Allow an exact pending approval token as an intermediate response.

        This does not close, grade, or mutate the task. It only prevents the
        Stop hook from treating a correctly formed approval request as a failed
        completion attempt.
        """
        contract = self.store.load(harness, session_id)
        if not contract or CONTRADICTORY_SUCCESS.search(assistant_text):
            return None
        tokens = {
            ("A" + transaction_id[1:].lower(), payload_hash.lower())
            for transaction_id, payload_hash in re.findall(
                r"(?i)approve\s+action\s+(A[a-f0-9]{16})\s+payload\s+([a-f0-9]{64})",
                assistant_text,
            )
        }
        pending = {
            (str(item.get("transaction_id") or ""), str(item.get("payload_hash") or ""))
            for item in contract.get("action_transactions", [])
            if item.get("status") == "identity_asserted_previewed"
        }
        if not tokens.intersection(pending):
            return None
        self.store.event(
            contract,
            "action_approval_request_delivered",
            raw_assistant_message_logged=False,
        )
        return FinalizationDecision(
            True,
            True,
            None,
            "exact pending action approval request delivered without closing the task",
        )

    @staticmethod
    def _require_external_transaction_gate(contract: dict[str, Any]) -> bool:
        before = json.dumps(
            {
                "gates": contract.get("gates", []),
                "external_outcome": contract.get("external_outcome", {}),
                "terminal_state": contract.get("terminal_state"),
            },
            sort_keys=True,
            default=str,
        )
        pending = bool(unresolved_action_transaction_ids(contract))
        external_gate = next(
            (gate for gate in contract.get("gates", []) if gate.get("id") == "external_outcome"),
            None,
        )
        if external_gate is None:
            external_gate = {
                "id": "external_outcome",
                "description": "The real external state matches the claimed outcome",
                "hard": True,
                "status": "unproven",
                "evidence_links": [],
            }
            contract.setdefault("gates", []).append(external_gate)
        else:
            external_gate["hard"] = True
            if pending or external_gate.get("status") == "not_applicable":
                external_gate["status"] = "unproven"
        external = contract.setdefault("external_outcome", {})
        external["required"] = True
        external["transaction_required"] = True
        if pending or external.get("status") == "not_applicable":
            external["status"] = "unproven"
        external.setdefault("evidence_links", [])
        if contract.get("terminal_state") in {"success", "clean_no_op"}:
            contract["terminal_state"] = None
        after = json.dumps(
            {
                "gates": contract.get("gates", []),
                "external_outcome": contract.get("external_outcome", {}),
                "terminal_state": contract.get("terminal_state"),
            },
            sort_keys=True,
            default=str,
        )
        return before != after

    def authorize_action(
        self,
        harness: str,
        session_id: str,
        action_type: str,
        approved_by: str,
        evidence: str,
        input_hash: str,
    ) -> dict[str, Any]:
        contract = self._required_contract(harness, session_id)
        if not re.fullmatch(r"[a-f0-9]{64}", input_hash):
            raise ValueError("authorization requires the exact tool-input SHA-256")
        if approved_by != "Drew" or evidence != f"prompt_hash:{contract['prompt_hash']}":
            raise ValueError("authorization requires Drew and the active user-prompt hash")
        approval_intent = contract.get("action_approval_intent")
        if not isinstance(approval_intent, dict) or approval_intent.get("payload_hash") != input_hash:
            raise ValueError(
                "active prompt must explicitly approve the previewed transaction id and exact payload hash"
            )
        now = datetime.now(timezone.utc)
        transaction = next(
            (
                item for item in contract.get("action_transactions", [])
                if item.get("transaction_id") == approval_intent.get("transaction_id")
                and item.get("action_type") == action_type
                and item.get("payload_hash") == input_hash
                and item.get("status") == "identity_asserted_previewed"
                and datetime.fromisoformat(str(item["expires_at"]).replace("Z", "+00:00")) > now
            ),
            None,
        )
        if transaction is None:
            raise ValueError("authorization requires a current identity-asserted preview transaction for the exact payload")
        evidence_id = self._record_evidence(
            contract,
            kind="user_prompt_approval",
            target_id=action_type,
            evidence=evidence,
            actor_id="Drew",
            trusted_prompt_hash=True,
        )
        contract["authorizations"].append(
            {
                "action_type": redact_text(action_type, 100),
                "approved_by": redact_text(approved_by, 100),
                "evidence": evidence_id,
                "input_hash": input_hash,
                "approved_at": utc_now(),
                "consumed": False,
                "transaction_id": transaction["transaction_id"],
            }
        )
        transaction["status"] = "authorized"
        transaction["approval_prompt_hash"] = contract["prompt_hash"]
        for other in contract.get("action_transactions", []):
            if (
                other.get("transaction_id") != transaction["transaction_id"]
                and other.get("status") == "identity_asserted_previewed"
                and action_transactions_have_same_logical_effect(other, transaction)
            ):
                other["status"] = "superseded"
                other["superseded_by_transaction_id"] = transaction["transaction_id"]
                other["superseded_at"] = utc_now()
        self.store.save(contract, session_id)
        self.store.event(contract, "action_authorized", action_type=redact_text(action_type, 100), approved_by=redact_text(approved_by, 100))
        return contract

    def consume_authorization(
        self,
        harness: str,
        session_id: str,
        action_type: str,
        input_hash: str,
        *,
        transaction_id: str | None = None,
    ) -> bool:
        contract = self.store.load(harness, session_id)
        if not contract:
            return False
        candidates: list[tuple[dict[str, Any], dict[str, Any]]] = []
        transactions = {
            str(item.get("transaction_id") or ""): item
            for item in contract.get("action_transactions", [])
        }
        for authorization in contract.get("authorizations", []):
            candidate_id = str(authorization.get("transaction_id") or "")
            transaction = transactions.get(candidate_id)
            if (
                authorization.get("action_type") == action_type
                and authorization.get("input_hash") == input_hash
                and not authorization.get("consumed")
                and transaction is not None
                and transaction.get("status") == "authorized"
                and (transaction_id is None or candidate_id == transaction_id)
            ):
                candidates.append((authorization, transaction))
        if len(candidates) != 1:
            return False
        authorization, transaction = candidates[0]
        expires = datetime.fromisoformat(str(transaction["expires_at"]).replace("Z", "+00:00"))
        if expires <= datetime.now(timezone.utc):
            transaction["status"] = "expired"
            self.store.save(contract, session_id)
            return False
        authorization["consumed"] = True
        authorization["consumed_at"] = utc_now()
        transaction["status"] = "authorized_pending_execution"
        transaction["authorization_consumed_at"] = authorization["consumed_at"]
        self._issue_execution_lease(transaction, basis="single_use_user_approval")
        self.store.save(contract, session_id)
        self.store.event(
            contract,
            "action_authorization_consumed",
            action_type=action_type,
            transaction_id=transaction["transaction_id"],
        )
        return True

    def claim_action_execution(
        self,
        harness: str,
        session_id: str,
        action_type: str,
        input_hash: str,
        execution_token: str,
        *,
        transaction_id: str | None = None,
    ) -> dict[str, Any]:
        """Bind one exact pending transaction lease to one tool invocation."""
        if not re.fullmatch(r"[a-f0-9]{64}", input_hash):
            raise ValueError("action execution claim requires the exact tool-input SHA-256")
        if (
            not isinstance(execution_token, str)
            or not execution_token
            or execution_token != execution_token.strip()
            or len(execution_token) > 1000
        ):
            raise ValueError("action execution claim requires a canonical tool invocation token")
        contract = self._required_contract(harness, session_id)
        candidates = [
            item
            for item in contract.get("action_transactions", [])
            if item.get("action_type") == action_type
            and item.get("payload_hash") == input_hash
            and item.get("status") in {"authorized", "authorized_pending_execution"}
            and (transaction_id is None or item.get("transaction_id") == transaction_id)
        ]
        if len(candidates) != 1:
            if len(candidates) > 1:
                raise ValueError("action execution claim is ambiguous without an exact transaction id")
            raise ValueError("no exact authorized action transaction is available to claim")
        selected_id = str(candidates[0]["transaction_id"])
        if candidates[0].get("status") == "authorized":
            if not self.consume_authorization(
                harness,
                session_id,
                action_type,
                input_hash,
                transaction_id=selected_id,
            ):
                raise ValueError("exact action authorization could not be consumed")
            contract = self._required_contract(harness, session_id)
        transaction = next(
            item
            for item in contract.get("action_transactions", [])
            if item.get("transaction_id") == selected_id
        )
        if transaction.get("logical_effect_sha256") != self._logical_effect_sha256(transaction):
            raise ValueError("action transaction logical effect changed after approval")
        expires = datetime.fromisoformat(str(transaction["expires_at"]).replace("Z", "+00:00"))
        if expires <= datetime.now(timezone.utc):
            transaction["status"] = "expired"
            self.store.save(contract, session_id)
            raise ValueError("action execution claim expired")
        leases = [
            lease
            for lease in transaction.get("execution_leases", [])
            if lease.get("consumed_at") is None and lease.get("cancelled_at") is None
        ]
        if len(leases) != 1:
            raise ValueError("action execution claim requires exactly one unused lease")
        lease = leases[0]
        if lease.get("claimed_at") is not None:
            raise ValueError("action execution lease was already claimed")
        lease["claimed_at"] = utc_now()
        lease["execution_token_sha256"] = sha256_text(execution_token)
        self.store.save(contract, session_id)
        self.store.event(
            contract,
            "action_execution_claimed",
            transaction_id=selected_id,
            lease_id=lease["lease_id"],
            execution_token_sha256=lease["execution_token_sha256"],
        )
        return {
            "transaction_id": selected_id,
            "lease_id": lease["lease_id"],
            "execution_token_sha256": lease["execution_token_sha256"],
        }

    def record_action_execution(
        self,
        harness: str,
        session_id: str,
        action_type: str,
        input_hash: str,
        result_hash: str,
        success: bool,
        outcome: str | None = None,
        *,
        transaction_id: str | None = None,
        lease_id: str | None = None,
        execution_token: str | None = None,
    ) -> dict[str, Any]:
        if not re.fullmatch(r"[a-f0-9]{64}", input_hash) or not re.fullmatch(r"[a-f0-9]{64}", result_hash):
            raise ValueError("action execution hashes must be SHA-256 values")
        contract = self._required_contract(harness, session_id)
        if not execution_token:
            raise ValueError("action execution requires the claimed tool invocation token")
        token_hash = sha256_text(execution_token)
        candidates = [
            item
            for item in contract.get("action_transactions", [])
            if item.get("action_type") == action_type
            and item.get("payload_hash") == input_hash
            and item.get("status") == "authorized_pending_execution"
            and (transaction_id is None or item.get("transaction_id") == transaction_id)
            and (
                transaction_id is not None
                or any(
                    lease.get("consumed_at") is None
                    and lease.get("cancelled_at") is None
                    and lease.get("execution_token_sha256") == token_hash
                    for lease in item.get("execution_leases", [])
                )
            )
        ]
        if len(candidates) != 1:
            raise ValueError("no consumed authorization awaits this exact action execution")
        transaction = candidates[0]
        if transaction.get("logical_effect_sha256") != self._logical_effect_sha256(transaction):
            raise ValueError("action transaction logical effect changed after approval")
        matching_leases = [
            lease for lease in transaction.get("execution_leases", [])
            if lease.get("consumed_at") is None and lease.get("cancelled_at") is None
            and (lease_id is None or lease.get("lease_id") == lease_id)
            and lease.get("execution_token_sha256") == token_hash
        ]
        if len(matching_leases) != 1:
            raise ValueError("action execution requires its exact claimed unused lease")
        if outcome is None:
            outcome = "succeeded" if success else "failed"
        if outcome not in {"succeeded", "failed", "uncertain"}:
            raise ValueError("invalid action execution outcome")
        if success != (outcome == "succeeded"):
            raise ValueError("action execution success and outcome disagree")
        executed_at = utc_now()
        lease = matching_leases[0]
        lease["consumed_at"] = executed_at
        transaction["execution_result_hash"] = result_hash
        transaction["executed_at"] = executed_at
        transaction["execution_outcome"] = outcome
        transaction.setdefault("execution_attempts", []).append(
            {
                "lease_id": lease["lease_id"],
                "result_hash": result_hash,
                "executed_at": executed_at,
                "outcome": outcome,
                "execution_token_sha256": token_hash,
            }
        )
        transaction["status"] = {
            "succeeded": "executed_pending_readback",
            "failed": "execution_failed",
            "uncertain": "execution_uncertain",
        }[outcome]
        self.store.save(contract, session_id)
        self.store.event(
            contract,
            "action_execution_recorded",
            transaction_id=transaction["transaction_id"],
            success=success,
            outcome=outcome,
            result_hash=result_hash,
        )
        return transaction

    def prepare_action_retry(
        self,
        harness: str,
        session_id: str,
        transaction_id: str,
        *,
        basis: str,
        evidence: str | None = None,
    ) -> dict[str, Any]:
        if evidence is not None:
            raise ValueError(
                "caller-supplied action retry evidence is not trusted; use a configured verifier"
            )
        contract = self._required_contract(harness, session_id)
        transaction = next(
            (
                item for item in contract.get("action_transactions", [])
                if item.get("transaction_id") == transaction_id
            ),
            None,
        )
        if transaction is None:
            raise KeyError(f"unknown action transaction: {transaction_id}")
        if transaction.get("status") != "execution_uncertain":
            raise ValueError("only an uncertain action execution can be prepared for retry")
        expires = datetime.fromisoformat(str(transaction["expires_at"]).replace("Z", "+00:00"))
        if expires <= datetime.now(timezone.utc):
            transaction["status"] = "expired"
            self.store.save(contract, session_id)
            raise ValueError("action transaction approval expired before retry")
        if transaction.get("logical_effect_sha256") != self._logical_effect_sha256(transaction):
            raise ValueError("action transaction logical effect changed after approval")
        if basis not in {
            "independently_confirmed_non_occurrence",
            "provider_idempotent_resume",
        }:
            raise ValueError("action retry basis is not allowed")
        if basis == "provider_idempotent_resume" and (
            transaction.get("idempotency_contract") not in PROVIDER_IDEMPOTENCY_CONTRACTS
            or not transaction.get("idempotency_key_sha256")
        ):
            raise ValueError("provider-idempotent retry requires an allowlisted exact-key contract")
        if self._retry_verifier is None:
            raise ValueError(
                "action retry is unavailable without a configured trusted verifier"
            )
        if self._retry_verifier_id is None or self._retry_source_id is None:
            raise ValueError("action retry trusted verifier identity is unavailable")
        evidence_kind = (
            "action_retry_non_occurrence"
            if basis == "independently_confirmed_non_occurrence"
            else "action_retry_provider_idempotency"
        )
        expected_conclusion = (
            "effect_did_not_occur"
            if basis == "independently_confirmed_non_occurrence"
            else "provider_will_deduplicate"
        )
        attempts = transaction.get("execution_attempts", [])
        if not attempts:
            raise ValueError("action retry has no prior execution attempt to bind")
        prior_attempt = attempts[-1]
        if not isinstance(prior_attempt, dict) or prior_attempt.get("outcome") != "uncertain":
            raise ValueError("action retry must bind the latest uncertain execution attempt")
        if not re.fullmatch(r"L[a-f0-9]{16}", str(prior_attempt.get("lease_id") or "")):
            raise ValueError("action retry prior execution lease is invalid")
        if not isinstance(prior_attempt.get("executed_at"), str):
            raise ValueError("action retry prior execution timestamp is invalid")
        prior_attempt_sha256 = sha256_text(
            json.dumps(prior_attempt, sort_keys=True, separators=(",", ":"))
        )
        request = ActionRetryVerificationRequest(
            schema_version=1,
            basis=basis,
            transaction_id=transaction_id,
            logical_effect_sha256=str(transaction["logical_effect_sha256"]),
            payload_sha256=str(transaction["payload_hash"]),
            prior_lease_id=str(prior_attempt["lease_id"]),
            prior_execution_attempt_sha256=prior_attempt_sha256,
            prior_executed_at=str(prior_attempt["executed_at"]),
            idempotency_contract=transaction.get("idempotency_contract"),
            idempotency_key_sha256=transaction.get("idempotency_key_sha256"),
        )
        request_sha256 = sha256_text(
            json.dumps(asdict(request), sort_keys=True, separators=(",", ":"))
        )
        try:
            observation = self._retry_verifier.verify_action_retry(request)
        except Exception as exc:
            raise ValueError("trusted action retry verifier did not produce evidence") from exc
        if not isinstance(observation, VerifiedActionRetryObservation):
            raise ValueError("trusted action retry verifier returned an invalid observation type")
        request_binding_fields = (
            "schema_version",
            "basis",
            "transaction_id",
            "logical_effect_sha256",
            "payload_sha256",
            "prior_lease_id",
            "prior_execution_attempt_sha256",
            "prior_executed_at",
            "idempotency_contract",
            "idempotency_key_sha256",
        )
        if any(
            getattr(observation, field) != getattr(request, field)
            for field in request_binding_fields
        ) or (
            observation.verifier_id != self._retry_verifier_id
            or observation.source_id != self._retry_source_id
            or observation.conclusion != expected_conclusion
            or not isinstance(observation.readback_sha256, str)
            or not re.fullmatch(r"[a-f0-9]{64}", observation.readback_sha256)
        ):
            raise ValueError(
                "trusted action retry observation does not bind the exact verifier request"
            )
        if not isinstance(observation.observed_at, str):
            raise ValueError("trusted action retry observation timestamp is invalid")
        try:
            observed = datetime.fromisoformat(
                observation.observed_at.replace("Z", "+00:00")
            )
            executed = datetime.fromisoformat(
                request.prior_executed_at.replace("Z", "+00:00")
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("trusted action retry observation timestamp is invalid") from exc
        now = datetime.now(timezone.utc)
        if (
            observed.tzinfo is None
            or executed.tzinfo is None
            or observed <= executed
            or observed > now + timedelta(seconds=60)
            or now - observed > timedelta(minutes=10)
        ):
            raise ValueError(
                "trusted action retry observation is stale or predates the uncertain execution"
            )
        if datetime.fromisoformat(
            str(transaction["expires_at"]).replace("Z", "+00:00")
        ) <= now:
            raise ValueError("action transaction approval expired during retry verification")
        evidence_id = self._record_evidence(
            contract,
            kind=evidence_kind,
            target_id=transaction_id,
            evidence=(
                "internal:trusted-action-retry:"
                f"{self._retry_verifier_id}:{self._retry_source_id}:{request_sha256}"
            ),
            actor_id=self._retry_verifier_id,
            artifact_hash=observation.readback_sha256,
            independent=True,
            trusted_internal=True,
        )
        transaction.setdefault("retry_evidence", []).append(
            {
                "schema_version": 1,
                "basis": basis,
                "evidence_id": evidence_id,
                "verifier_id": self._retry_verifier_id,
                "source_id": self._retry_source_id,
                "request_sha256": request_sha256,
                "transaction_id": transaction_id,
                "logical_effect_sha256": request.logical_effect_sha256,
                "payload_sha256": request.payload_sha256,
                "prior_lease_id": request.prior_lease_id,
                "prior_execution_attempt_sha256": prior_attempt_sha256,
                "prior_executed_at": request.prior_executed_at,
                "idempotency_contract": request.idempotency_contract,
                "idempotency_key_sha256": request.idempotency_key_sha256,
                "observed_at": observation.observed_at,
                "conclusion": observation.conclusion,
                "readback_sha256": observation.readback_sha256,
                "recorded_at": utc_now(),
            }
        )
        self._issue_execution_lease(transaction, basis=basis, evidence_id=evidence_id)
        transaction["status"] = "authorized_pending_execution"
        transaction["retry_prepared_at"] = utc_now()
        self.store.save(contract, session_id)
        self.store.event(
            contract,
            "action_retry_prepared",
            transaction_id=transaction_id,
            basis=basis,
            logical_effect_sha256=transaction["logical_effect_sha256"],
        )
        return transaction

    def record_action_readback(
        self,
        harness: str,
        session_id: str,
        transaction_id: str,
        readback_hash: str | None,
        receipt: str,
        rollback_status: str = "not_required",
    ) -> dict[str, Any]:
        contract = self._required_contract(harness, session_id)
        if readback_hash is not None and not re.fullmatch(r"[a-f0-9]{64}", readback_hash):
            raise ValueError("readback_hash must be a SHA-256")
        if rollback_status not in {"not_required", "available", "completed", "failed"}:
            raise ValueError("invalid rollback status")
        for transaction in contract.get("action_transactions", []):
            if transaction.get("transaction_id") != transaction_id:
                continue
            if transaction.get("status") != "executed_pending_readback":
                raise ValueError("transaction is not awaiting readback")
            if not receipt.startswith("file:"):
                raise ValueError("readback receipt must be a hashed file:/absolute/path artifact")
            receipt_evidence_id = self._record_evidence(
                contract,
                kind="action_readback_receipt",
                target_id=transaction_id,
                evidence=receipt,
            )
            receipt_record = next(
                item for item in contract["evidence_records"] if item["id"] == receipt_evidence_id
            )
            artifact_hash = str(receipt_record.get("artifact_hash") or "")
            if readback_hash is not None and artifact_hash != readback_hash:
                transaction["status"] = "receipt_mismatch"
                self.store.save(contract, session_id)
                self.store.event(contract, "action_readback_receipt_mismatch", transaction_id=transaction_id)
                raise ValueError("readback hash does not match the independently fetched receipt artifact")
            readback_hash = artifact_hash
            transaction["readback_hash"] = readback_hash
            transaction["rollback_status"] = rollback_status
            transaction["receipt_evidence_id"] = receipt_evidence_id
            if readback_hash != transaction.get("expected_readback_hash"):
                transaction["status"] = "readback_mismatch"
                self.store.save(contract, session_id)
                self.store.event(contract, "action_readback_mismatch", transaction_id=transaction_id)
                raise ValueError("external readback does not match the previewed expected state")
            transaction["status"] = "verified"
            verified_at = utc_now()
            for requirement_id in transaction.get("requirement_ids", []):
                requirement = next(
                    (item for item in contract["requirements"] if item["id"] == requirement_id),
                    None,
                )
                if requirement is None:
                    continue
                requirement["status"] = "verified"
                requirement["verified_at"] = verified_at
                if receipt_evidence_id not in requirement["evidence_links"]:
                    requirement["evidence_links"].append(receipt_evidence_id)
                self._update_requirement_receipt(
                    contract, requirement_id, "verified", receipt_evidence_id
                )

            all_transactions_verified = not unresolved_action_transaction_ids(contract)
            all_requirements_verified = all(
                not item.get("mandatory", True)
                or item.get("status") in {"verified", "explicitly_removed_by_drew"}
                for item in contract.get("requirements", [])
            )
            if all_transactions_verified:
                external = contract.setdefault("external_outcome", {})
                external["status"] = "passed"
                external.setdefault("evidence_links", [])
                if receipt_evidence_id not in external["evidence_links"]:
                    external["evidence_links"].append(receipt_evidence_id)
                external_gate = next(
                    (item for item in contract["gates"] if item["id"] == "external_outcome"),
                    None,
                )
                if external_gate is not None:
                    external_gate["status"] = "passed"
                    if receipt_evidence_id not in external_gate["evidence_links"]:
                        external_gate["evidence_links"].append(receipt_evidence_id)
            if all_requirements_verified and all_transactions_verified:
                for gate_id in ("requirements_coverage", "task_verification"):
                    gate = next(
                        (item for item in contract["gates"] if item["id"] == gate_id),
                        None,
                    )
                    if gate is not None:
                        gate["status"] = "passed"
                        if receipt_evidence_id not in gate["evidence_links"]:
                            gate["evidence_links"].append(receipt_evidence_id)
            self.store.save(contract, session_id)
            self.store.event(contract, "action_readback_verified", transaction_id=transaction_id)
            return transaction
        raise KeyError(f"unknown action transaction: {transaction_id}")

    def resolve_action_transaction(
        self,
        harness: str,
        session_id: str,
        transaction_id: str,
        resolution: str,
        evidence: str,
        replacement_transaction_id: str | None = None,
    ) -> dict[str, Any]:
        contract = self._required_contract(harness, session_id)
        allowed_resolutions = {
            "confirmed_not_executed",
            "rolled_back",
            "abandoned_after_failure",
        }
        if resolution not in allowed_resolutions:
            raise ValueError("invalid action transaction resolution")
        transaction = next(
            (
                item for item in contract.get("action_transactions", [])
                if item.get("transaction_id") == transaction_id
            ),
            None,
        )
        if transaction is None:
            raise KeyError(f"unknown action transaction: {transaction_id}")
        resolvable_states = {
            "identity_asserted_previewed",
            "authorized",
            "authorized_pending_execution",
            "executed_pending_readback",
            "execution_failed",
            "execution_uncertain",
            "readback_mismatch",
            "receipt_mismatch",
            "expired",
        }
        if transaction.get("status") not in resolvable_states:
            raise ValueError("action transaction is not in a resolvable state")
        allowed_by_state = {
            "identity_asserted_previewed": allowed_resolutions,
            "authorized": allowed_resolutions,
            "expired": allowed_resolutions,
            "authorized_pending_execution": {"confirmed_not_executed", "rolled_back"},
            "execution_failed": {"confirmed_not_executed", "rolled_back"},
            "execution_uncertain": {"confirmed_not_executed", "rolled_back"},
            "receipt_mismatch": {"confirmed_not_executed", "rolled_back"},
            "executed_pending_readback": {"rolled_back"},
            "readback_mismatch": {"rolled_back"},
        }
        if resolution not in allowed_by_state[str(transaction.get("status"))]:
            raise ValueError("resolution is not safe for the transaction's execution certainty")
        if replacement_transaction_id:
            replacement = next(
                (
                    item for item in contract.get("action_transactions", [])
                    if item.get("transaction_id") == replacement_transaction_id
                ),
                None,
            )
            if replacement is None or replacement_transaction_id == transaction_id:
                raise ValueError("replacement transaction must identify a different existing transaction")
        resolution_evidence_id = self._record_evidence(
            contract,
            kind="action_resolution",
            target_id=transaction_id,
            evidence=evidence,
        )
        transaction["status"] = "superseded"
        transaction["resolution"] = resolution
        transaction["resolution_evidence_id"] = resolution_evidence_id
        transaction["resolved_at"] = utc_now()
        for lease in transaction.get("execution_leases", []):
            if lease.get("consumed_at") is None and lease.get("cancelled_at") is None:
                lease["cancelled_at"] = transaction["resolved_at"]
        if replacement_transaction_id:
            transaction["superseded_by_transaction_id"] = replacement_transaction_id
        self.store.save(contract, session_id)
        self.store.event(
            contract,
            "action_transaction_resolved",
            transaction_id=transaction_id,
            resolution=resolution,
            replacement_transaction_id=replacement_transaction_id,
        )
        return transaction

    def record_tool_event(
        self,
        harness: str,
        session_id: str,
        *,
        tool_name: str,
        input_hash: str,
        result_hash: str,
        success: bool,
        mutation: bool,
        cwd: str | None,
    ) -> dict[str, Any] | None:
        contract = self.store.load(harness, session_id)
        if not contract:
            return None
        if mutation:
            for gate in contract.get("gates", []):
                if gate["id"] != "requirements_coverage" and gate["status"] == "passed":
                    gate["status"] = "unproven"
                    gate.setdefault("stale_events", []).append(utc_now())
                    if gate["id"] == "independent_review":
                        contract["independent_review"]["status"] = "unproven"
                    if gate["id"] == "external_outcome":
                        contract["external_outcome"]["status"] = "unproven"
            for measurement in contract.get("quality", {}).values():
                if measurement.get("threshold") is not None:
                    measurement["status"] = "unproven"
        self.store.save(contract, session_id)
        self.store.event(
            contract,
            "tool_observed",
            tool_name=redact_text(tool_name, 120),
            input_hash=input_hash,
            result_hash=result_hash,
            success=success,
            mutation=mutation,
            cwd_hash=sha256_text(cwd) if cwd else None,
            raw_tool_payload_logged=False,
        )
        return contract

    def _archived_replay_decision(
        self, archived: dict[str, Any] | None, assistant_text: str
    ) -> FinalizationDecision | None:
        if not (
            archived
            and archived.get("status") == "closed"
            and archived.get("terminal_state") in TERMINAL_STATES
            and self.store.contract_event_counts(str(archived.get("contract_id"))).get(
                "finalization_allowed", 0
            )
        ):
            return None
        terminal = str(archived["terminal_state"])
        reported_status = _reported_status(assistant_text)
        has_status_declaration = bool(
            re.search(r"(?im)^\s*(?:completion status|status):\s*", assistant_text)
        )
        replay_success_claim = bool(SUCCESS_CLAIM.search(assistant_text))
        replay_qualified = bool(REPLAY_NON_SUCCESS_QUALIFIER.search(assistant_text))
        replay_contradiction = terminal in NON_SUCCESS_STATES and (
            bool(CONTRADICTORY_SUCCESS.search(assistant_text))
            or bool(REPLAY_WHOLE_TASK_SUCCESS.search(assistant_text))
            or (replay_success_claim and not replay_qualified)
        )
        if (
            (has_status_declaration and reported_status is None)
            or (reported_status is not None and reported_status != terminal)
            or replay_contradiction
        ):
            return FinalizationDecision(
                False,
                True,
                terminal,
                "replayed final response must declare and preserve the allowed terminal state",
            )
        return FinalizationDecision(
            True,
            True,
            terminal,
            "finalization already allowed for this turn",
        )

    def _record_response_scoped_requirements(
        self, contract: dict[str, Any], assistant_text: str
    ) -> None:
        evidence = f"internal:assistant-response-sha256:{sha256_text(assistant_text)}"
        current_ids = set(contract.get("current_turn_requirement_ids", []))
        for requirement in contract.get("requirements", []):
            requirement_id = str(requirement.get("id") or "")
            if requirement_id not in current_ids or requirement.get("status") == "verified":
                continue
            evidence_id = self._record_evidence(
                contract,
                kind="requirement",
                target_id=requirement_id,
                evidence=evidence,
                trusted_internal=True,
            )
            requirement["status"] = "verified"
            requirement["verified_at"] = utc_now()
            requirement.setdefault("evidence_links", []).append(evidence_id)
            self._update_requirement_receipt(contract, requirement_id, "verified", evidence_id)

    def note_stop_rejection(self, harness: str, session_id: str, fingerprint: str) -> bool:
        contract = self.store.load(harness, session_id)
        if not contract:
            return False
        previous = contract.get("stop_feedback", {})
        repeated = previous.get("fingerprint") == fingerprint
        contract["stop_feedback"] = {
            "fingerprint": fingerprint,
            "repeat_count": int(previous.get("repeat_count") or 0) + 1 if repeated else 1,
        }
        self.store.save(contract, session_id)
        self.store.event(contract, "stop_rejection_feedback_recorded", repeated=repeated)
        return repeated

    def open_recursive_stop_circuit(
        self,
        harness: str,
        session_id: str,
        assistant_text: str,
        *,
        response_disposition: str,
    ) -> dict[str, Any] | None:
        """End a repeated Stop cycle without changing completion truth.

        Codex marks the continuation produced by a blocking Stop hook with
        ``stop_hook_active``. Re-blocking that continuation can make the host
        invoke the model indefinitely. This transition records an auditable
        circuit marker only. Requirements, gates, receipts, terminal state, and
        external-action readbacks retain their measured values so the anti-spam
        boundary can never lower or fabricate the completion grade.
        """
        if response_disposition != "hard_stop":
            raise ValueError("invalid recursive Stop response disposition")
        last_error: ConcurrentContractUpdate | None = None
        for _ in range(3):
            contract = self.store.load(harness, session_id)
            if not contract:
                return None
            contract = self._upgrade_contract(contract, session_id)
            if contract.get("stop_circuit_breaker", {}).get("opened_at"):
                return contract
            evidence_id = self._record_evidence(
                contract,
                kind="stop_circuit_breaker",
                target_id="incomplete_close_attempt",
                evidence="internal:repeated incomplete Stop cycle ended after one corrective work turn",
                trusted_internal=True,
                allow_url=False,
            )
            contract["stop_circuit_breaker"] = {
                "opened_at": utc_now(),
                "assistant_response_hash": sha256_text(assistant_text),
                "response_disposition": response_disposition,
            }
            contract["checkpoint"] = {
                "created_at": utc_now(),
                "summary": "The completion guard ended a repeated close cycle without changing the measured completion state.",
                "evidence_links": [evidence_id],
                "unresolved_requirements": [
                    str(item.get("id") or "")
                    for item in contract.get("requirements", [])
                    if item.get("status") not in {"verified", "explicitly_removed_by_drew"}
                ],
                "assistant_response_hash": sha256_text(assistant_text),
            }
            try:
                self.store.save(contract, session_id)
            except ConcurrentContractUpdate as error:
                last_error = error
                continue
            self.store.event(
                contract,
                "recursive_stop_circuit_opened",
                finalization_attempts=int(contract.get("finalization_attempts") or 0),
                raw_assistant_message_logged=False,
            )
            return contract
        current = self.store.load(harness, session_id)
        if current and current.get("stop_circuit_breaker", {}).get("opened_at"):
            return current
        if last_error is not None:
            raise last_error
        return current

    def finalize(
        self,
        harness: str,
        session_id: str,
        assistant_text: str,
        *,
        turn_id: str | None = None,
        require_turn_binding: bool = False,
    ) -> FinalizationDecision:
        contract = self.store.load(harness, session_id)
        if require_turn_binding and contract and not turn_id and contract.get("turn_id_hash"):
            return FinalizationDecision(
                False,
                True,
                None,
                "stop event is missing its task-turn binding; active contract was not changed",
            )
        if contract and turn_id and contract.get("turn_id_hash") != safe_id(turn_id, "turn"):
            archived = self.store.load_archived_for_turn(harness, session_id, turn_id)
            replay = self._archived_replay_decision(archived, assistant_text)
            if replay:
                return replay
            return FinalizationDecision(
                True,
                False,
                None,
                "stale stop event was ignored; active contract was not changed",
            )
        if not contract:
            archived = self.store.load_archived_for_turn(harness, session_id, turn_id) if turn_id else None
            replay = self._archived_replay_decision(archived, assistant_text)
            if replay:
                return replay
            return FinalizationDecision(False, True, None, "no active completion contract; fail-closed")
        contract = self._upgrade_contract(contract, session_id)
        errors = [*validate_contract(contract), *self._evidence_freshness_errors(contract)]
        if errors:
            if contract.get("terminal_state") in {"success", "clean_no_op"}:
                contract["terminal_state"] = None
                self.store.event(contract, "terminal_state_reverted_after_rejection", reason="invalid_or_stale_evidence")
            self.store.save(contract, session_id)
            self.store.event(contract, "finalization_rejected", reason="invalid_contract", errors=errors)
            return FinalizationDecision(False, True, contract.get("terminal_state"), "invalid completion contract")
        hook_policy = str(contract.get("hook_policy") or "verified_completion")
        if hook_policy == "internal_exempt":
            contract["terminal_state"] = "clean_no_op"
            contract["status"] = "closed"
            contract["completion_certified"] = True
            self.store.save(contract, session_id)
            decision = FinalizationDecision(
                True, False, "clean_no_op", "host-internal maintenance prompt is outside the user completion gate"
            )
            self.store.event(contract, "finalization_allowed", **decision.to_dict())
            self.store.archive(contract, session_id)
            return decision
        if hook_policy == "trivial_response" and assistant_text.strip():
            self._record_response_scoped_requirements(contract, assistant_text)
            contract["terminal_state"] = "success"
            contract["status"] = "closed"
            contract["completion_certified"] = True
            self.store.save(contract, session_id)
            decision = FinalizationDecision(
                True, False, "success", "lightweight response artifact satisfies this informational turn"
            )
            self.store.event(contract, "finalization_allowed", **decision.to_dict())
            self.store.archive(contract, session_id)
            return decision
        if hook_policy == "informational_followup" and assistant_text.strip():
            success_claim = bool(SUCCESS_CLAIM.search(assistant_text))
            qualified = bool(INFORMATIONAL_PROGRESS_QUALIFIER.search(assistant_text))
            contradictory = bool(
                CONTRADICTORY_SUCCESS.search(assistant_text)
                or NO_REMAINING_WORK.search(assistant_text)
            )
            if not success_claim or (qualified and not contradictory):
                self._record_response_scoped_requirements(contract, assistant_text)
                self.store.save(contract, session_id)
                self.store.event(contract, "informational_followup_delivered")
                return FinalizationDecision(
                    True,
                    False,
                    None,
                    "informational follow-up delivered without closing the underlying work",
                )
        contract["finalization_attempts"] = int(contract.get("finalization_attempts") or 0) + 1
        missing_requirements = tuple(
            requirement["id"]
            for requirement in contract["requirements"]
            if requirement.get("mandatory", True)
            and requirement.get("status") not in {"verified", "explicitly_removed_by_drew"}
        )
        failed_gate_items = [
            gate["id"] for gate in contract["gates"]
            if gate.get("hard") and gate.get("status") not in {"passed", "not_applicable"}
        ]
        failed_gate_items.extend(
            f"quality:{dimension}"
            for dimension, measurement in contract.get("quality", {}).items()
            if measurement.get("threshold") is not None and measurement.get("status") != "passed"
        )
        pending_action_transactions = unresolved_action_transaction_ids(contract)
        completion_claim_in_response = bool(SUCCESS_CLAIM.search(assistant_text))
        evidence_ready_for_direct_completion = bool(
            completion_claim_in_response
            and not missing_requirements
            and not pending_action_transactions
            and not any(
                gate_id != "final_report" for gate_id in failed_gate_items
            )
            and not CONTRADICTORY_SUCCESS.search(assistant_text)
            and not REPLAY_NON_SUCCESS_QUALIFIER.search(assistant_text)
        )
        if evidence_ready_for_direct_completion and contract.get("terminal_state") is None:
            contract["terminal_state"] = "success"
            self.store.event(
                contract,
                "evidence_backed_direct_completion_detected",
                raw_assistant_message_logged=False,
            )
        reported_status = _reported_status(assistant_text)
        has_user_report = any(
            re.search(rf"(?im)^\s*{re.escape(section)}:\s*$", assistant_text)
            for section in USER_REPORT_SECTIONS
        )
        report_missing_items: list[str] = (
            [] if (reported_status or evidence_ready_for_direct_completion) else ["plain-English status"]
        )
        if evidence_ready_for_direct_completion:
            pass
        elif has_user_report:
            report_missing_items.extend(
                section for section in USER_REPORT_SECTIONS
                if not re.search(rf"(?im)^\s*{re.escape(section)}:\s*$", assistant_text)
            )
            leaked_internal_details = (
                re.search(r"(?im)^\s*(?:requested outcomes|verified|unresolved|evidence|remaining risk):\s*$", assistant_text)
                or re.search(r"(?i)\bfile:/", assistant_text)
                or re.search(r"(?m)\b(?:R\d{3}|E\d{4})\b", assistant_text)
            )
            if leaked_internal_details:
                report_missing_items.append("remove internal IDs, paths, and audit fields from the reply")
            if contract.get("terminal_state") in {"success", "clean_no_op"}:
                parsed_user = parse_report_sections(assistant_text, USER_REPORT_SECTIONS)
                if not re.search(r"(?im)^\s*-\s*nothing\.?\s*$", parsed_user["what remains"]):
                    report_missing_items.append("say plainly that nothing remains")
        else:
            report_missing_items.extend(
                section for section in INTERNAL_REPORT_SECTIONS
                if not re.search(rf"(?im)^\s*{re.escape(section)}:\s*$", assistant_text)
            )
            parsed_sections = parse_report_sections(assistant_text, INTERNAL_REPORT_SECTIONS)
            for item in contract["requirements"]:
                requested_line = f"{item['id']}: {item['normalized_intent']}"
                if requested_line not in parsed_sections["requested outcomes"]:
                    report_missing_items.append(f"requested outcome {item['id']}")
                if item["status"] == "verified" and requested_line not in parsed_sections["verified"]:
                    report_missing_items.append(f"verified outcome {item['id']}")
                if item["status"] not in {"verified", "explicitly_removed_by_drew"}:
                    unresolved_line = f"{item['id']} [{item['status']}]: {item['normalized_intent']}"
                    if unresolved_line not in parsed_sections["unresolved"]:
                        report_missing_items.append(f"unresolved outcome {item['id']}")
            referenced_evidence_ids = {
                evidence_id
                for item in contract["requirements"] + contract["gates"]
                for evidence_id in item.get("evidence_links", [])
            }
            report_missing_items.extend(
                f"evidence {evidence_id}"
                for evidence_id in sorted(referenced_evidence_ids)
                if f"{evidence_id}: {next((r['evidence'] for r in contract.get('evidence_records', []) if r['id'] == evidence_id), '')}" not in parsed_sections["evidence"]
            )
            if contract.get("terminal_state") in {"success", "clean_no_op"} and not re.search(
                r"(?ims)^\s*unresolved:\s*$.*?^\s*-\s*none\b", assistant_text
            ):
                report_missing_items.append("unresolved none declaration")
        report_missing = tuple(report_missing_items)
        if not report_missing and "final_report" in failed_gate_items:
            failed_gate_items.remove("final_report")
        failed_gates = tuple(failed_gate_items)
        terminal = contract.get("terminal_state")
        completion_claimed = bool(SUCCESS_CLAIM.search(assistant_text)) or terminal in {"success", "clean_no_op"}
        high_or_objective = contract.get("risk_tier") == "high" or contract.get("task_class") in {
            "code_feature",
            "ui_design",
            "external_action",
            "agent_runtime",
            "planning",
        }
        enforced = self.mode == "strict" or (self.mode == "hybrid" and high_or_objective)

        if terminal in NON_SUCCESS_STATES:
            unresolved_unclassified = [
                requirement["id"] for requirement in contract["requirements"]
                if requirement["status"] == "unproven"
            ]
            unresolved_without_evidence = [
                requirement["id"]
                for requirement in contract["requirements"]
                if requirement["status"] in {"blocked", "approval_required"} and not requirement["evidence_links"]
            ]
            if reported_status != terminal or CONTRADICTORY_SUCCESS.search(assistant_text):
                decision = FinalizationDecision(
                    False, enforced, terminal, "final report contradicts the non-success terminal state",
                    missing_requirements, failed_gates, report_missing,
                )
            elif unresolved_unclassified:
                decision = FinalizationDecision(
                    False, enforced, terminal, "non-success finalization has unclassified requirements",
                    tuple(unresolved_unclassified), failed_gates, report_missing,
                )
            elif unresolved_without_evidence or not contract.get("residual_risks"):
                decision = FinalizationDecision(
                    False,
                    enforced,
                    terminal,
                    "non-success terminal state lacks blocker evidence",
                    tuple(unresolved_without_evidence or missing_requirements),
                    failed_gates,
                    report_missing,
                )
            elif report_missing:
                decision = FinalizationDecision(
                    not enforced,
                    enforced,
                    terminal,
                    "non-success final report is missing required coverage fields",
                    missing_requirements,
                    failed_gates,
                    report_missing,
                )
            else:
                decision = FinalizationDecision(True, enforced, terminal, "honest non-success terminal state with evidence")
        elif ((not evidence_ready_for_direct_completion and reported_status != terminal)
              or missing_requirements or failed_gates or report_missing
              or terminal not in {"success", "clean_no_op"}):
            reason = "completion proof is incomplete"
            allowed = not enforced or (not completion_claimed and self.mode == "shadow")
            decision = FinalizationDecision(
                allowed,
                enforced,
                terminal,
                reason,
                missing_requirements,
                failed_gates,
                report_missing,
            )
        else:
            decision = FinalizationDecision(True, enforced, terminal, "all mandatory requirements and hard gates passed")

        if decision.allowed and not report_missing:
            evidence_id = self._record_evidence(
                contract,
                kind="final_report",
                target_id="final_report",
                evidence=f"internal:final-report-sha256:{sha256_text(assistant_text)}",
                trusted_internal=True,
            )
            for gate in contract["gates"]:
                if gate["id"] == "final_report":
                    gate["status"] = "passed"
                    gate["evidence_links"] = [evidence_id]
        if not decision.allowed and terminal in {"success", "clean_no_op"}:
            contract["terminal_state"] = None
            self.store.event(contract, "terminal_state_reverted_after_rejection", reason=decision.reason)
        self.store.save(contract, session_id)
        self.store.event(contract, "finalization_allowed" if decision.allowed else "finalization_rejected", **decision.to_dict())
        if decision.allowed and terminal in TERMINAL_STATES:
            if terminal in {"success", "clean_no_op"}:
                self.store.event(contract, "verified_success", terminal_state=terminal)
            contract["status"] = "closed"
            contract["completion_certified"] = True
            self.store.save(contract, session_id)
            self.store.archive(contract, session_id)
        return decision

    def readiness(self, harness: str, session_id: str) -> FinalizationDecision:
        """Evaluate ledger readiness without parsing prose or closing the contract."""
        contract = self.store.load(harness, session_id)
        if not contract:
            return FinalizationDecision(False, True, None, "no active completion contract; fail-closed")
        contract = self._upgrade_contract(contract, session_id)
        freshness_errors = self._evidence_freshness_errors(contract)
        missing = tuple(
            item["id"] for item in contract["requirements"]
            if item.get("mandatory", True) and item.get("status") not in {"verified", "explicitly_removed_by_drew"}
        )
        gates = tuple(
            item["id"] for item in contract["gates"]
            if item.get("hard") and item.get("status") not in {"passed", "not_applicable"}
        )
        terminal = contract.get("terminal_state")
        allowed = not missing and not gates and not freshness_errors and terminal in {"success", "clean_no_op"}
        return FinalizationDecision(
            allowed, True, terminal,
            "ledger is ready" if allowed else "ledger is not ready",
            missing, gates, tuple(freshness_errors),
        )

    def register_worker_completion(
        self, harness: str, session_id: str, worker_id: str, summary: str
    ) -> dict[str, Any]:
        contract = self._required_contract(harness, session_id)
        worker_hash = sha256_text(worker_id)[:12]
        gate_id = f"worker_integration_{worker_hash}"
        if not any(gate.get("id") == gate_id for gate in contract["gates"]):
            contract["gates"].append(
                {
                    "id": gate_id,
                    "description": "Worker output is integrated and independently verified by the parent",
                    "hard": True,
                    "status": "unproven",
                    "evidence_links": [],
                    "worker_id_hash": worker_hash,
                }
            )
        existing = next(
            (item for item in contract.setdefault("worker_receipts", []) if item.get("worker_id_hash") == worker_hash),
            None,
        )
        receipt = existing or {
            "worker_id_hash": worker_hash,
            "state": "completed",
            "actor": "worker",
            "owner": "lead",
            "requested_at": contract.get("created_at"),
            "completed_at": utc_now(),
            "verified_at": None,
            "evidence_links": [],
            "side_effects": [],
            "approval_dependency": None,
            "verification_status": "pending_parent_verification",
            "residual_risk": None,
            "parent_integration_status": "pending",
            "summary_hash": sha256_text(summary),
        }
        if existing is None:
            contract["worker_receipts"].append(receipt)
        self.store.save(contract, session_id)
        self.store.event(
            contract, "worker_completion_pending_integration",
            worker_id_hash=worker_hash, summary_hash=sha256_text(summary),
        )
        return contract

    def record_worker_receipt(
        self,
        harness: str,
        session_id: str,
        worker_id: str,
        state: str,
        evidence: str,
    ) -> dict[str, Any]:
        allowed = {"completed", "verified", "failed", "deferred", "blocked", "approval_required"}
        if state not in allowed:
            raise ValueError(f"worker receipt state must be one of {sorted(allowed)}")
        contract = self._required_contract(harness, session_id)
        worker_hash = sha256_text(worker_id)[:12]
        receipt = next(
            (item for item in contract.setdefault("worker_receipts", []) if item.get("worker_id_hash") == worker_hash),
            None,
        )
        if receipt is None:
            raise KeyError(f"unknown worker receipt: {worker_hash}")
        evidence_id = self._record_evidence(
            contract,
            kind="worker_receipt",
            target_id=worker_hash,
            evidence=evidence,
        )
        receipt["state"] = state
        receipt.setdefault("evidence_links", []).append(evidence_id)
        if state == "verified":
            receipt["verified_at"] = utc_now()
            receipt["verification_status"] = "verified"
            receipt["parent_integration_status"] = "ready_for_integration"
        elif state in {"failed", "deferred", "blocked", "approval_required"}:
            receipt["verification_status"] = "unresolved"
            receipt["parent_integration_status"] = "blocked"
        self.store.save(contract, session_id)
        self.store.event(contract, "worker_receipt_updated", worker_id_hash=worker_hash, state=state)
        return contract

    def record_prospective_label(
        self,
        harness: str,
        session_id: str,
        label: str,
        evidence: str,
        *,
        sample_kind: str = "live",
        occurred: bool,
    ) -> dict[str, Any]:
        if label not in PROSPECTIVE_LABELS:
            raise ValueError(f"unsupported prospective label: {label}")
        if sample_kind not in {"live", "canary", "calibration", "holdout", "historical"}:
            raise ValueError(f"unsupported sample kind: {sample_kind}")
        contract = self._required_contract(harness, session_id)
        evidence_id = self._record_evidence(
            contract,
            kind="prospective_label",
            target_id=label,
            evidence=evidence,
        )
        self.store.save(contract, session_id)
        self.store.event(
            contract,
            f"label_{label}_{'positive' if occurred else 'negative'}",
            evidence_id=evidence_id,
            sample_kind=sample_kind,
            task_class=contract["task_class"],
        )
        return contract

    def record_usage(
        self,
        harness: str,
        session_id: str,
        *,
        cost_usd: float | None,
        latency_seconds: float | None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        context_peak_tokens: int | None = None,
        compaction_count: int | None = None,
        tool_calls: int | None = None,
        retries: int | None = None,
        source: str,
    ) -> dict[str, Any]:
        measured = (
            cost_usd,
            latency_seconds,
            input_tokens,
            output_tokens,
            context_peak_tokens,
            compaction_count,
            tool_calls,
            retries,
        )
        if all(value is None for value in measured):
            raise ValueError("usage observation requires at least one measured field")
        if cost_usd is not None and cost_usd < 0:
            raise ValueError("cost_usd cannot be negative")
        if latency_seconds is not None and latency_seconds < 0:
            raise ValueError("latency_seconds cannot be negative")
        count_fields = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "context_peak_tokens": context_peak_tokens,
            "compaction_count": compaction_count,
            "tool_calls": tool_calls,
            "retries": retries,
        }
        if any(value is not None and value < 0 for value in count_fields.values()):
            raise ValueError("usage counts cannot be negative")
        contract = self._required_contract(harness, session_id)
        self.store.event(
            contract,
            "usage_observed",
            cost_usd=cost_usd,
            latency_seconds=latency_seconds,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            context_peak_tokens=context_peak_tokens,
            compaction_count=compaction_count,
            tool_calls=tool_calls,
            retries=retries,
            source=redact_text(source, 120),
            values_inferred=False,
        )
        return contract

    def advance_loop(self, harness: str, session_id: str, action: str) -> dict[str, Any]:
        """Advance only while evidence changes; transition to no_progress after measured stagnation."""
        contract = self._required_contract(harness, session_id)
        loop = contract.setdefault(
            "loop", {"iteration": 0, "stagnation_count": 0, "last_evidence_fingerprint": None, "state": "active"}
        )
        evidence_state = {
            "requirements": [(item["id"], item["status"], item.get("evidence_links", [])) for item in contract["requirements"]],
            "gates": [(item["id"], item["status"], item.get("evidence_links", [])) for item in contract["gates"]],
            "evidence_count": len(contract.get("evidence_records", [])),
        }
        fingerprint = sha256_text(json.dumps(evidence_state, sort_keys=True))
        loop["iteration"] = int(loop.get("iteration", 0)) + 1
        if loop.get("last_evidence_fingerprint") == fingerprint:
            loop["stagnation_count"] = int(loop.get("stagnation_count", 0)) + 1
        else:
            loop["stagnation_count"] = 0
        loop["last_evidence_fingerprint"] = fingerprint
        loop["last_action_hash"] = sha256_text(action)
        if loop["stagnation_count"] >= 3:
            evidence_id = self._record_evidence(
                contract,
                kind="loop_stagnation",
                target_id="no_progress",
                evidence=f"internal:no evidence delta across {loop['stagnation_count']} consecutive iterations",
                trusted_internal=True,
                allow_url=False,
            )
            for requirement in contract["requirements"]:
                if requirement["status"] == "unproven":
                    requirement["status"] = "blocked"
                    requirement["evidence_links"].append(evidence_id)
            contract["terminal_state"] = "no_progress"
            contract["residual_risks"].append(evidence_id)
            loop["state"] = "no_progress"
        self.store.save(contract, session_id)
        self.store.event(
            contract, "loop_advanced", iteration=loop["iteration"],
            stagnation_count=loop["stagnation_count"], state=loop["state"],
        )
        return contract

    def add_requirement(
        self,
        harness: str,
        session_id: str,
        source_text: str,
        normalized_intent: str,
        acceptance_evidence: list[str],
        mandatory: bool = True,
    ) -> dict[str, Any]:
        contract = self._required_contract(harness, session_id)
        existing_numbers = [
            int(requirement["id"][1:])
            for requirement in contract["requirements"]
            if re.fullmatch(r"R\d+", str(requirement.get("id") or ""))
        ]
        requirement_id = f"R{(max(existing_numbers, default=0) + 1):03d}"
        contract["requirements"].append(
            {
                "id": requirement_id,
                "source_text": redact_text(source_text),
                "normalized_intent": redact_text(normalized_intent),
                "task_class": contract["task_class"],
                "mandatory": mandatory,
                "acceptance_evidence": [redact_text(item, 1000) for item in acceptance_evidence],
                "approval_dependency": None,
                "responsible_actor": "lead",
                "status": "unproven",
                "verified_at": None,
                "evidence_links": [],
                "amendments": [],
            }
        )
        self.store.save(contract, session_id)
        self.store.event(contract, "requirement_added", requirement_id=requirement_id)
        return contract

    def amend_requirement(
        self,
        harness: str,
        session_id: str,
        requirement_id: str,
        new_intent: str,
        reason: str,
        approved_by: str,
        evidence: str,
    ) -> dict[str, Any]:
        contract = self._required_contract(harness, session_id)
        expected = f"prompt_hash:{contract['prompt_hash']}"
        if approved_by != "Drew" or evidence != expected:
            raise ValueError("requirement amendment requires Drew and the active user-prompt hash")
        expected_intent = {"requirement_id": requirement_id, "intent_hash": sha256_text(new_intent)}
        if contract.get("requirement_amendment_intent") != expected_intent:
            raise ValueError(
                f"active prompt must explicitly amend requirement {requirement_id} with the exact new-intent hash"
            )
        for requirement in contract["requirements"]:
            if requirement["id"] == requirement_id:
                evidence_id = self._record_evidence(
                    contract,
                    kind="user_prompt_approval",
                    target_id=requirement_id,
                    evidence=evidence,
                    actor_id="Drew",
                    trusted_prompt_hash=True,
                )
                amendment = {
                    "at": utc_now(),
                    "previous_intent": requirement["normalized_intent"],
                    "new_intent": redact_text(new_intent),
                    "reason": redact_text(reason),
                    "approved_by": redact_text(approved_by, 100),
                    "evidence_id": evidence_id,
                }
                requirement["amendments"].append(amendment)
                requirement["normalized_intent"] = amendment["new_intent"]
                requirement["status"] = "unproven"
                requirement["verified_at"] = None
                self.store.save(contract, session_id)
                self.store.event(contract, "requirement_amended", requirement_id=requirement_id, approved_by=amendment["approved_by"])
                return contract
        raise KeyError(f"unknown requirement: {requirement_id}")

    def set_quality(
        self,
        harness: str,
        session_id: str,
        dimension: str,
        score: float,
        threshold: float,
        evidence: str,
    ) -> dict[str, Any]:
        contract = self._required_contract(harness, session_id)
        if dimension not in contract["quality"]:
            raise KeyError(f"unknown quality dimension: {dimension}")
        if not 0 <= score <= 100 or not 0 <= threshold <= 100:
            raise ValueError("quality score and threshold must be between 0 and 100")
        evidence_id = self._record_evidence(contract, kind="quality", target_id=dimension, evidence=evidence)
        contract["quality"][dimension] = {
            "score": score,
            "threshold": threshold,
            "status": "passed" if score >= threshold else "failed",
            "evidence_links": [evidence_id],
        }
        self.store.save(contract, session_id)
        self.store.event(contract, "quality_measured", dimension=dimension, score=score, threshold=threshold)
        return contract

    def render_internal_report(self, harness: str, session_id: str) -> str:
        contract = self._required_contract(harness, session_id)
        verified = [item for item in contract["requirements"] if item["status"] == "verified"]
        unresolved = [
            item
            for item in contract["requirements"]
            if item["status"] not in {"verified", "explicitly_removed_by_drew"}
        ]
        evidence_ids = sorted(
            {
                link
                for item in contract["requirements"] + contract["gates"]
                for link in item.get("evidence_links", [])
            }
        )
        evidence_by_id = {item["id"]: item for item in contract.get("evidence_records", [])}
        evidence = [
            f"{evidence_id}: {evidence_by_id[evidence_id]['evidence']}"
            if evidence_id in evidence_by_id
            else evidence_id
            for evidence_id in evidence_ids
        ]
        risks = [
            f"{item}: {evidence_by_id[item]['evidence']}" if item in evidence_by_id else item
            for item in contract.get("residual_risks", [])
        ]
        lines = [
            f"Completion status: {contract.get('terminal_state') or 'active'}",
            "Requested outcomes:",
            *[f"- {item['id']}: {item['normalized_intent']}" for item in contract["requirements"]],
            "Verified:",
            *([f"- {item['id']}: {item['normalized_intent']}" for item in verified] or ["- None"]),
            "Unresolved:",
            *([f"- {item['id']} [{item['status']}]: {item['normalized_intent']}" for item in unresolved] or ["- None"]),
            "Evidence:",
            *([f"- {item}" for item in evidence] or ["- None recorded"]),
            "Remaining risk:",
            *([f"- {item}" for item in risks] or ["- None recorded"]),
        ]
        return "\n".join(lines) + "\n"

    def render_report(self, harness: str, session_id: str) -> str:
        """Render the user-facing report without exposing internal audit metadata."""
        contract = self._required_contract(harness, session_id)
        terminal = contract.get("terminal_state") or "active"
        verified = [item for item in contract["requirements"] if item["status"] == "verified"]
        unresolved = [
            item for item in contract["requirements"]
            if item["status"] not in {"verified", "explicitly_removed_by_drew"}
        ]
        checkpoint = contract.get("checkpoint") or {}
        summary = str(checkpoint.get("summary") or "").strip()
        if not summary:
            if terminal in {"success", "clean_no_op"}:
                summary = f"Completed and verified {len(verified)} requested outcome{'s' if len(verified) != 1 else ''}."
            elif verified:
                summary = (
                    f"Verified {len(verified)} requested outcome{'s' if len(verified) != 1 else ''}; "
                    f"{len(unresolved)} still need attention."
                )
            else:
                summary = "The requested work is still in progress."

        state_explanations = {
            "approval_required": "I need your approval before I can continue.",
            "blocked": "This is blocked by the issue explained in the overview.",
            "failed": "This part could not be completed.",
            "deferred": "This has been paused for later.",
            "unproven": "This has not been verified yet.",
            "completed": "This was completed but still needs final verification.",
        }
        if terminal in {"success", "clean_no_op"}:
            remaining = ["- Nothing."]
            next_step = "- No action is needed."
        else:
            remaining = [
                f"- {_plain_sentence(item['normalized_intent'])} {state_explanations.get(item['status'], 'This still needs attention.')}"
                for item in unresolved
            ] or ["- No unresolved work was recorded, but the final result has not been confirmed."]
            next_steps = {
                "approval_required": "- Approve the requested action if you want me to continue.",
                "blocked": "- Resolve the blocker described above, then I can continue.",
                "failed": "- Review the problem described above before trying again.",
                "deferred": "- Tell me when you want to resume this work.",
                "active": "- I will continue working through the remaining items.",
            }
            next_step = next_steps.get(terminal, "- Review the remaining item above before continuing.")

        return "\n".join([
            f"Status: {STATUS_LABELS.get(terminal, 'Still working')}",
            "Overview:",
            f"- {_plain_sentence(summary)}",
            "What remains:",
            *remaining,
            "Next step:",
            next_step,
        ]) + "\n"

    def doctor(self) -> dict[str, Any]:
        root = self.store.root
        checks: list[dict[str, Any]] = []
        probe: Path | None = None
        try:
            root.mkdir(parents=True, exist_ok=True)
            probe = root / f".write-probe-{uuid.uuid4().hex}"
            probe.write_text("ok\n", encoding="utf-8")
            probe.unlink()
            checks.append({"name": "state_directory_writable", "ok": True, "path": str(root)})
        except OSError as exc:
            checks.append({"name": "state_directory_writable", "ok": False, "error": str(exc)})
        finally:
            if probe is not None:
                probe.unlink(missing_ok=True)
        checks.append({"name": "enforcement_mode_valid", "ok": self.mode in {"shadow", "hybrid", "strict"}, "mode": self.mode})
        database = self.store.integrity()
        checks.append({"name": "sqlite_wal_integrity", **database})
        return {"ok": all(check["ok"] for check in checks), "checks": checks, "mode": self.mode}

    def contract_audit(self) -> dict[str, Any]:
        active = self.store.list_active_contracts()
        dispositions: dict[str, int] = {}
        by_harness: dict[str, int] = {}
        by_terminal: dict[str, int] = {}
        requirement_states: dict[str, int] = {}
        items: list[dict[str, Any]] = []
        for contract in active:
            events = self.store.contract_event_counts(str(contract.get("contract_id") or ""))
            allowed = int(events.get("finalization_allowed", 0))
            rejected = int(events.get("finalization_rejected", 0))
            terminal = contract.get("terminal_state")
            if allowed and terminal in TERMINAL_STATES:
                disposition = "archive_candidate"
            elif rejected and terminal in {"success", "clean_no_op"}:
                disposition = "needs_repair"
            elif rejected:
                # A first fail-closed Stop rejection is normal corrective work,
                # not evidence that the ledger itself is broken. Reserve
                # needs_repair for contradictory success state that survived a
                # rejection. This keeps live unfinished tasks visible without
                # making the health monitor permanently unhealthy.
                disposition = "corrective_work"
            elif terminal in TERMINAL_STATES:
                disposition = "awaiting_finalization"
            else:
                disposition = "open"
            dispositions[disposition] = dispositions.get(disposition, 0) + 1
            harness = str(contract.get("harness") or "unknown")
            by_harness[harness] = by_harness.get(harness, 0) + 1
            terminal_key = str(terminal or "none")
            by_terminal[terminal_key] = by_terminal.get(terminal_key, 0) + 1
            for requirement in contract.get("requirements", []):
                state = str(requirement.get("status") or "unknown")
                requirement_states[state] = requirement_states.get(state, 0) + 1
            items.append({
                "contract_id": contract.get("contract_id"),
                "harness": harness,
                "status": contract.get("status"),
                "terminal_state": terminal,
                "updated_at": contract.get("updated_at"),
                "finalization_allowed": allowed,
                "finalization_rejections": rejected,
                "disposition": disposition,
                "unresolved_mandatory_requirements": sum(
                    1 for requirement in contract.get("requirements", [])
                    if requirement.get("mandatory", True)
                    and requirement.get("status") not in {"verified", "explicitly_removed_by_drew"}
                ),
            })
        items.sort(key=lambda item: (str(item["harness"]), str(item["contract_id"])))
        return {
            "active_contracts": len(active),
            "by_harness": dict(sorted(by_harness.items())),
            "by_terminal": dict(sorted(by_terminal.items())),
            "requirement_states": dict(sorted(requirement_states.items())),
            "dispositions": dict(sorted(dispositions.items())),
            "items": items,
            "raw_prompts_logged": False,
        }

    def contract_reconcile_dry_run(self) -> dict[str, Any]:
        audit = self.contract_audit()
        proposed = [
            {"contract_id": item["contract_id"], "action": "archive_after_integrity_check"}
            for item in audit["items"] if item["disposition"] == "archive_candidate"
        ]
        return {
            "mode": "dry_run",
            "active_contracts": audit["active_contracts"],
            "dispositions": audit["dispositions"],
            "proposed_mutations": proposed,
            "mutated": False,
        }

    def reconcile_inactive_contracts(
        self,
        *,
        stale_after_hours: float,
        apply: bool = False,
        plan_hash: str | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Suspend inactive contracts without claiming or erasing completion truth.

        The active table represents work that may still receive tool or Stop events.
        A contract that has received no update beyond the inactivity window is moved
        to immutable history as ``suspended``. Requirements, gates, terminal state,
        evidence, and receipts are preserved exactly; no ``verified_success`` event
        is created. Pending external-action transactions always remain active.
        """
        if stale_after_hours <= 0:
            raise ValueError("stale_after_hours must be positive")
        observed_at = now or datetime.now(timezone.utc)
        if observed_at.tzinfo is None:
            observed_at = observed_at.replace(tzinfo=timezone.utc)
        audit = self.contract_audit()
        disposition_by_id = {
            str(item.get("contract_id") or ""): str(item.get("disposition") or "open")
            for item in audit["items"]
        }
        candidates: list[dict[str, Any]] = []
        candidates_by_reason: dict[str, int] = {}
        candidates_by_harness: dict[str, int] = {}
        protected_pending_external = 0
        invalid_timestamps = 0
        max_candidate_age_hours: float | None = None

        for contract in self.store.list_active_contracts():
            pending_external = bool(unresolved_action_transaction_ids(contract))
            if pending_external:
                protected_pending_external += 1
                continue
            try:
                updated_at = datetime.fromisoformat(str(contract.get("updated_at") or ""))
            except ValueError:
                invalid_timestamps += 1
                continue
            if updated_at.tzinfo is None:
                updated_at = updated_at.replace(tzinfo=timezone.utc)
            age_hours = (observed_at - updated_at).total_seconds() / 3600
            if age_hours < stale_after_hours:
                continue
            disposition = disposition_by_id.get(str(contract.get("contract_id") or ""), "open")
            reason = {
                "awaiting_finalization": "uncertified_terminal_inactive",
                "needs_repair": "rejected_inactive",
                "corrective_work": "unfinished_inactive",
                "open": "unfinished_inactive",
            }.get(disposition)
            if reason is None:
                continue
            candidate = {
                "contract_id": str(contract["contract_id"]),
                "harness": str(contract["harness"]),
                "session_id_hash": str(contract["session_id_hash"]),
                "updated_at": str(contract["updated_at"]),
                "revision": int(contract.get("revision", 0)),
                "reason": reason,
            }
            candidates.append(candidate)
            # Reported so a health gate can bound backlog age without re-deriving
            # eligibility, which would let a second definition drift from this one.
            # Aggregate only: no contract identity leaves this loop.
            if max_candidate_age_hours is None or age_hours > max_candidate_age_hours:
                max_candidate_age_hours = age_hours
            candidates_by_reason[reason] = candidates_by_reason.get(reason, 0) + 1
            harness = str(contract["harness"])
            candidates_by_harness[harness] = candidates_by_harness.get(harness, 0) + 1

        plan_payload = {
            "schema_version": 1,
            "operation": "suspend_inactive_contracts",
            "stale_after_hours": float(stale_after_hours),
            "candidates": sorted(
                candidates,
                key=lambda item: (
                    item["harness"],
                    item["session_id_hash"],
                    item["contract_id"],
                ),
            ),
        }
        computed_plan_hash = sha256_text(
            json.dumps(plan_payload, sort_keys=True, separators=(",", ":"))
        )
        if apply and plan_hash != computed_plan_hash:
            raise ValueError(
                "apply requires the exact plan hash returned by a current dry run"
            )

        suspended = 0
        skipped_changed = 0
        if apply:
            for candidate in candidates:
                session_key = f"hash:{candidate['session_id_hash']}"
                contract = self.store.load(candidate["harness"], session_key)
                if (
                    contract is None
                    or str(contract.get("contract_id") or "") != candidate["contract_id"]
                    or str(contract.get("updated_at") or "") != candidate["updated_at"]
                    or int(contract.get("revision", 0)) != candidate["revision"]
                    or bool(unresolved_action_transaction_ids(contract))
                ):
                    skipped_changed += 1
                    continue
                self._resolve_unadjudicated(
                    contract, status="suspended", reason=candidate["reason"]
                )
                contract["suspended_at"] = observed_at.isoformat()
                self.store.archive(contract, session_key)
                self.store.event(
                    contract,
                    "contract_suspended",
                    reason=candidate["reason"],
                    completion_certified=False,
                    unresolved_mandatory_requirements=sum(
                        1
                        for requirement in contract.get("requirements", [])
                        if requirement.get("mandatory", True)
                        and requirement.get("status")
                        not in {"verified", "explicitly_removed_by_drew"}
                    ),
                )
                suspended += 1

        return {
            "mode": "apply" if apply else "dry_run",
            "plan_hash": computed_plan_hash,
            "stale_after_hours": stale_after_hours,
            "candidate_count": len(candidates),
            "max_candidate_age_hours": (
                round(max_candidate_age_hours, 4) if max_candidate_age_hours is not None else None
            ),
            "candidates_by_reason": dict(sorted(candidates_by_reason.items())),
            "candidates_by_harness": dict(sorted(candidates_by_harness.items())),
            "protected_pending_external": protected_pending_external,
            "invalid_timestamps": invalid_timestamps,
            "suspended": suspended,
            "skipped_changed": skipped_changed,
            "mutated": suspended > 0,
            "raw_contract_ids_reported": False,
        }

    def audit_archived_resolutions(self, *, apply: bool = False, plan_hash: str | None = None,
                                   repair_id: str | None = None) -> dict[str, Any]:
        """Report — and only on demand repair — history written before the archive rule.

        Read-only by default. The apply path wants back the `plan_hash` the dry run
        produced, so a repair can only be authorised against a plan someone looked at.
        The first version of that hash covered `[contract_id, errors]` and was therefore
        no bond at all: changing a candidate's `terminal_state` leaves its errors — and so
        its hash — identical, and a stale approval still applied to changed evidence. It
        now covers every candidate's complete before-state, complete intended after-state,
        and both storage digests, so any change to any field invalidates it.

        Mechanics live in `archive_repair.ArchiveRepair`; this is the kernel's door to it.
        """
        repair = ArchiveRepair(self.store)
        current = repair.plan()
        summary: dict[str, Any] = {
            "archived_total": len(self.store.list_archived_contracts()),
            "candidate_count": len(current["candidates"]),
            "divergent_count": len(current["divergent"]),
            "candidates_by_reason": current["candidates_by_reason"],
            "plan_hash": current["plan_hash"],
            "plan_version": current["version"],
            "applied": 0,
            "raw_contract_ids_reported": False,
        }
        if apply:
            # No id check here: `ArchiveRepair.apply` validates it, and two checks sharing
            # one outcome are one check that nothing can tell apart.
            receipt = repair.apply(plan_hash=str(plan_hash), repair_id=str(repair_id or ""))
            summary["applied"] = receipt["applied"]
            summary["receipt"] = receipt
        return summary

    def resume_archive_repair(self, repair_id: str) -> dict[str, Any]:
        """Finish an apply that stopped part-way, from its own manifest and journal."""
        return ArchiveRepair(self.store).resume(repair_id)

    def rollback_archive_repair(self, repair_id: str) -> dict[str, Any]:
        """Undo a repair from the backup it wrote before touching anything."""
        return ArchiveRepair(self.store).rollback(repair_id)

    def repair_rejected_terminal_states(self, *, apply: bool = False) -> dict[str, Any]:
        candidates: list[dict[str, str]] = []
        for contract in self.store.list_active_contracts():
            events = self.store.contract_event_counts(str(contract.get("contract_id") or ""))
            if (
                contract.get("terminal_state") in {"success", "clean_no_op"}
                and int(events.get("finalization_rejected", 0)) > 0
                and int(events.get("finalization_allowed", 0)) == 0
            ):
                candidates.append(
                    {
                        "contract_id": str(contract["contract_id"]),
                        "harness": str(contract["harness"]),
                        "session_id_hash": str(contract["session_id_hash"]),
                    }
                )
        if apply:
            for candidate in candidates:
                session_key = f"hash:{candidate['session_id_hash']}"
                contract = self.store.load(candidate["harness"], session_key)
                if contract is None:
                    continue
                contract["terminal_state"] = None
                contract["status"] = "active"
                self.store.save(contract, session_key)
                self.store.event(
                    contract,
                    "terminal_state_reverted_after_rejection",
                    reason="deterministic lifecycle repair",
                )
        return {
            "mode": "apply" if apply else "dry_run",
            "candidate_count": len(candidates),
            "candidates": [{"contract_id": item["contract_id"], "harness": item["harness"]} for item in candidates],
            "mutated": apply and bool(candidates),
        }

    @staticmethod
    def _prospective_label_metrics(events: dict[str, int]) -> dict[str, float | int | None]:
        def rate(label: str) -> float | None:
            positive = int(events.get(f"label_{label}_positive", 0))
            negative = int(events.get(f"label_{label}_negative", 0))
            total = positive + negative
            return positive / total if total else None

        def positives(label: str) -> int:
            return int(events.get(f"label_{label}_positive", 0))

        return {
            "missed_requirement_rate": rate("missed_requirement"),
            "post_completion_gap_disclosure_rate": rate("post_completion_gap_disclosure"),
            "drew_completeness_question_rate": rate("drew_completeness_question"),
            "user_correction_turns": positives("user_correction_turn"),
            "reviewer_disagreements": positives("reviewer_disagreement"),
            "interruptions": positives("interruption"),
            "recovery_successes": positives("recovery_success"),
            "recovery_failures": positives("recovery_failure"),
        }

    def metrics(self) -> dict[str, Any]:
        active_contracts = self.store.list_active_contracts()
        archived_contracts = self.store.list_archived_contracts()
        contracts = [*active_contracts, *archived_contracts]
        counts = self.store.contract_counts()
        events = self.store.event_counts()
        requirements = [item for contract in contracts for item in contract.get("requirements", [])]
        mandatory = [item for item in requirements if item.get("mandatory", True)]
        active_mandatory = [
            item for contract in active_contracts for item in contract.get("requirements", [])
            if item.get("mandatory", True)
        ]
        active_unresolved = [
            item for item in active_mandatory
            if item.get("status") not in {"verified", "explicitly_removed_by_drew"}
        ]
        historical_unresolved = [
            item for item in mandatory
            if item.get("status") not in {"verified", "explicitly_removed_by_drew"}
        ]
        evidence_targets = [
            item for contract in contracts for item in contract.get("requirements", []) + contract.get("gates", [])
            if item.get("status") in {"verified", "passed"}
        ]
        evidenced = [item for item in evidence_targets if item.get("evidence_links")]
        review_records = [contract.get("independent_review", {}) for contract in contracts]
        review_trials = [item for item in review_records if item.get("status") in {"passed", "failed"}]
        review_failures = [item for item in review_trials if item.get("status") == "failed"]
        attempts = events.get("finalization_allowed", 0) + events.get("finalization_rejected", 0)
        prospective_tasks = events.get("prospective_task_observed", 0)
        success_ids = {
            str(record["contract_id"])
            for record in self.store.event_records("verified_success")
            if record.get("contract_id")
        }
        usage_by_contract: dict[str, dict[str, float]] = {}
        for record in self.store.event_records("usage_observed"):
            contract_id = str(record.get("contract_id") or "")
            if not contract_id:
                continue
            usage = usage_by_contract.setdefault(
                contract_id,
                {
                    "cost_usd": 0.0,
                    "latency_seconds": 0.0,
                    "input_tokens": 0.0,
                    "output_tokens": 0.0,
                    "context_peak_tokens": 0.0,
                    "compaction_count": 0.0,
                    "tool_calls": 0.0,
                    "retries": 0.0,
                },
            )
            fields = record.get("fields", {})
            if fields.get("cost_usd") is not None:
                usage["cost_usd"] += float(fields["cost_usd"])
                usage["has_cost"] = 1.0
            if fields.get("latency_seconds") is not None:
                usage["latency_seconds"] += float(fields["latency_seconds"])
                usage["has_latency"] = 1.0
            for field in (
                "input_tokens",
                "output_tokens",
                "compaction_count",
                "tool_calls",
                "retries",
            ):
                if fields.get(field) is not None:
                    usage[field] += float(fields[field])
                    usage[f"has_{field}"] = 1.0
            if fields.get("context_peak_tokens") is not None:
                usage["context_peak_tokens"] = max(
                    usage["context_peak_tokens"], float(fields["context_peak_tokens"])
                )
                usage["has_context_peak_tokens"] = 1.0
        cost_covered = [contract_id for contract_id in success_ids if usage_by_contract.get(contract_id, {}).get("has_cost")]
        latency_covered = [contract_id for contract_id in success_ids if usage_by_contract.get(contract_id, {}).get("has_latency")]
        token_covered = [
            contract_id for contract_id in success_ids
            if usage_by_contract.get(contract_id, {}).get("has_input_tokens")
            and usage_by_contract.get(contract_id, {}).get("has_output_tokens")
        ]
        context_covered = [
            contract_id for contract_id in success_ids
            if usage_by_contract.get(contract_id, {}).get("has_context_peak_tokens")
        ]
        complete_cost_coverage = bool(success_ids) and len(cost_covered) == len(success_ids)
        complete_latency_coverage = bool(success_ids) and len(latency_covered) == len(success_ids)
        return {
            "contracts": counts["total"],
            "active_contracts": counts["active"],
            "archived_contracts": counts["archived"],
            "verified_successes": events.get("verified_success", 0),
            "finalization_rejections": events.get("finalization_rejected", 0),
            "finalization_rejection_rate": events.get("finalization_rejected", 0) / attempts if attempts else None,
            "false_success_rate": (
                events.get("label_false_success_positive", 0)
                / (events.get("label_false_success_positive", 0) + events.get("label_false_success_negative", 0))
                if events.get("label_false_success_positive", 0) + events.get("label_false_success_negative", 0)
                else None
            ),
            "false_success_rejection_rate": None,
            "mandatory_requirements": len(mandatory),
            "active_mandatory_requirements": len(active_mandatory),
            "unresolved_mandatory_requirements": len(active_unresolved),
            "historical_unresolved_mandatory_requirements": len(historical_unresolved),
            "evidence_coverage": len(evidenced) / len(evidence_targets) if evidence_targets else None,
            "reviewer_failure_rate": len(review_failures) / len(review_trials) if review_trials else None,
            "checkpoint_events": events.get("checkpoint_written", 0),
            "prospective_task_count": prospective_tasks,
            **self._prospective_label_metrics(events),
            "cost_per_verified_success": (
                sum(usage_by_contract[item]["cost_usd"] for item in cost_covered) / len(success_ids)
                if complete_cost_coverage else None
            ),
            "latency_per_verified_success": (
                sum(usage_by_contract[item]["latency_seconds"] for item in latency_covered) / len(success_ids)
                if complete_latency_coverage else None
            ),
            "usage_coverage": {
                "verified_successes": len(success_ids),
                "cost_covered_successes": len(cost_covered),
                "latency_covered_successes": len(latency_covered),
                "token_covered_successes": len(token_covered),
                "context_covered_successes": len(context_covered),
            },
            "measured_totals": {
                field: int(sum(value.get(field, 0.0) for value in usage_by_contract.values()))
                for field in ("input_tokens", "output_tokens", "compaction_count", "tool_calls", "retries")
            },
            "measured_context_peak_tokens": (
                int(max((value.get("context_peak_tokens", 0.0) for value in usage_by_contract.values()), default=0.0))
                if any(value.get("has_context_peak_tokens") for value in usage_by_contract.values())
                else None
            ),
            "note": "Null metrics require prospective harness telemetry or calibrated human labels; they are not fabricated.",
        }
