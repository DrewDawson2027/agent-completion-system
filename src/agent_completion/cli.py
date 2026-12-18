from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from .kernel import CompletionKernel
from .models import TERMINAL_STATES
from .store import ConcurrentContractUpdate, ConcurrentTaskAuthorityUpdate


def _kernel(args: argparse.Namespace) -> CompletionKernel:
    return CompletionKernel(mode="strict")


def _resolve_target(args: argparse.Namespace, kernel: CompletionKernel) -> tuple[str, str]:
    contract_id = getattr(args, "contract_id", None)
    if contract_id:
        located = kernel.store.load_by_contract_id(contract_id)
        if not located:
            raise KeyError(f"no active contract: {contract_id}")
        _contract, harness, hashed_session_id = located
        return harness, hashed_session_id
    harness = getattr(args, "harness", None)
    session_id = getattr(args, "session_id", None)
    if not harness or not session_id:
        raise ValueError("provide --contract-id or both --harness and --session-id")
    return harness, session_id


def _print(value: Any) -> None:
    print(json.dumps(value, indent=2, sort_keys=True))


def _print_compact(value: Any) -> None:
    print(json.dumps(value, sort_keys=True, separators=(",", ":")))


def _state_counts(items: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in items:
        state = str(item.get("status") or "unknown")
        counts[state] = counts.get(state, 0) + 1
    return counts


def _reconciliation_output(value: dict[str, Any]) -> dict[str, Any]:
    if value.get("mode") != "apply":
        return value
    receipt = {
        "schema_version": 1,
        "operation": "suspend_inactive_contracts",
        "plan_hash": value.get("plan_hash"),
        "stale_after_hours": value.get("stale_after_hours"),
        "candidate_count": value.get("candidate_count"),
        "suspended": value.get("suspended"),
        "skipped_changed": value.get("skipped_changed"),
        "mutated": bool(value.get("mutated")),
        "raw_contract_ids_reported": False,
    }
    receipt["receipt_sha256"] = hashlib.sha256(
        json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {**value, "receipt": receipt}


def _status_summary(contract: dict[str, Any]) -> dict[str, Any]:
    """Return the context-safe state needed to operate the active contract."""
    external = contract.get("external_outcome", {})
    return {
        "ok": True,
        "contract_id": contract.get("contract_id"),
        "task_class": contract.get("task_class"),
        "risk_tier": contract.get("risk_tier"),
        "terminal_state": contract.get("terminal_state"),
        "requirements": [
            {
                "id": item.get("id"),
                "status": item.get("status"),
                "intent": item.get("normalized_intent"),
            }
            for item in contract.get("requirements", [])
        ],
        "gates": [
            {"id": item.get("id"), "status": item.get("status")}
            for item in contract.get("gates", [])
        ],
        "external_outcome": {
            "required": bool(external.get("required")),
            "status": external.get("status"),
        },
    }


def _mutation_receipt(command: str, contract: dict[str, Any]) -> dict[str, Any]:
    """Acknowledge ledger mutations without reinjecting the whole contract."""
    transactions = contract.get("action_transactions", [])
    latest_transaction = transactions[-1] if transactions else None
    return {
        "ok": True,
        "command": command,
        "contract_id": contract.get("contract_id"),
        "terminal_state": contract.get("terminal_state"),
        "requirement_states": _state_counts(contract.get("requirements", [])),
        "gate_states": _state_counts(contract.get("gates", [])),
        "external_outcome": contract.get("external_outcome", {}).get("status"),
        "transaction": (
            {
                "id": latest_transaction.get("transaction_id"),
                "status": latest_transaction.get("status"),
            }
            if latest_transaction
            else None
        ),
    }


def _boolean(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    raise argparse.ArgumentTypeError("expected true or false")


def _file_sha256(value: str) -> str:
    raw_path = value[5:] if value.startswith("file:") else value
    path = Path(raw_path).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"readback artifact is not a file: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_object_file(value: str) -> dict[str, Any]:
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"JSON input is not a file: {path}")
    if path.stat().st_size > 256 * 1024:
        raise ValueError(f"JSON input exceeds the 256 KiB limit: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"JSON input is invalid: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"JSON input must contain one object: {path}")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agent-completion")
    parser.add_argument("--contract-id", help="Target an active contract without exposing the raw harness session ID")
    sub = parser.add_subparsers(dest="command", required=True)

    start = sub.add_parser("start")
    start.add_argument("--harness", required=True)
    start.add_argument("--session-id", required=True)
    start.add_argument("--turn-id")
    start.add_argument("--prompt", required=True)
    start.add_argument("--task-class")
    start.add_argument("--risk-tier", choices=("low", "medium", "high"))

    status = sub.add_parser("status")
    status.add_argument("--harness")
    status.add_argument("--session-id")
    status.add_argument("--full", action="store_true", help="Print the complete diagnostic contract")

    verify_req = sub.add_parser("verify-requirement")
    verify_req.add_argument("--harness")
    verify_req.add_argument("--session-id")
    verify_req.add_argument("--requirement-id", required=True)
    verify_req.add_argument("--evidence", required=True)

    add_req = sub.add_parser("add-requirement")
    add_req.add_argument("--harness")
    add_req.add_argument("--session-id")
    add_req.add_argument("--source-text", required=True)
    add_req.add_argument("--intent", required=True)
    add_req.add_argument("--acceptance-evidence", action="append", default=[])
    add_req.add_argument("--optional", action="store_true")

    amend_req = sub.add_parser("amend-requirement")
    amend_req.add_argument("--harness")
    amend_req.add_argument("--session-id")
    amend_req.add_argument("--requirement-id", required=True)
    amend_req.add_argument("--intent", required=True)
    amend_req.add_argument("--reason", required=True)
    amend_req.add_argument("--approved-by", required=True)
    amend_req.add_argument("--evidence", required=True)

    req_state = sub.add_parser("set-requirement-state")
    req_state.add_argument("--harness")
    req_state.add_argument("--session-id")
    req_state.add_argument("--requirement-id", required=True)
    req_state.add_argument("--state", choices=("completed", "failed", "deferred", "blocked", "approval_required", "explicitly_removed_by_drew"), required=True)
    req_state.add_argument("--evidence", required=True)

    for name in ("verify-gate", "fail-gate"):
        command = sub.add_parser(name)
        command.add_argument("--harness")
        command.add_argument("--session-id")
        command.add_argument("--gate-id", required=True)
        command.add_argument("--evidence", required=True)

    reclassify_external = sub.add_parser("reclassify-external-outcome")
    reclassify_external.add_argument("--harness")
    reclassify_external.add_argument("--session-id")
    reclassify_external.add_argument("--not-applicable", action="store_true", required=True)
    reclassify_external.add_argument("--evidence", required=True)

    review = sub.add_parser("record-review")
    review.add_argument("--harness")
    review.add_argument("--session-id")
    review.add_argument("--reviewer-id", required=True)
    review.add_argument("--verdict", choices=("passed", "failed"), required=True)
    review.add_argument("--evidence", required=True)
    terminal = sub.add_parser("terminal")
    terminal.add_argument("--harness")
    terminal.add_argument("--session-id")
    terminal.add_argument("--state", choices=tuple(sorted(TERMINAL_STATES)), required=True)
    terminal.add_argument("--evidence", default="")

    checkpoint = sub.add_parser("checkpoint")
    checkpoint.add_argument("--harness")
    checkpoint.add_argument("--session-id")
    checkpoint.add_argument("--summary", required=True)
    checkpoint.add_argument("--evidence", action="append", default=[])

    iterate = sub.add_parser("iterate")
    iterate.add_argument("--harness")
    iterate.add_argument("--session-id")
    iterate.add_argument("--action", required=True)

    authorize = sub.add_parser("authorize-action")
    authorize.add_argument("--harness")
    authorize.add_argument("--session-id")
    authorize.add_argument("--action-type", required=True)
    authorize.add_argument("--approved-by", required=True)
    authorize.add_argument("--evidence", required=True)
    authorize.add_argument("--input-hash", required=True)

    issue_consent = sub.add_parser("issue-task-consent")
    issue_consent.add_argument("--harness")
    issue_consent.add_argument("--session-id")
    issue_consent.add_argument("--logical-task-id", required=True)
    issue_consent.add_argument("--scope-file", required=True)
    issue_consent.add_argument("--approved-by", required=True)
    issue_consent.add_argument("--evidence", required=True)
    issue_consent.add_argument("--expires-at")

    consent_status = sub.add_parser("task-consent-status")
    consent_status.add_argument("--grant-id", required=True)

    evaluate_consent = sub.add_parser("evaluate-task-consent")
    evaluate_consent.add_argument("--grant-id", required=True)
    evaluate_consent.add_argument("--logical-task-id", required=True)
    evaluate_consent.add_argument("--scope-file", required=True)
    evaluate_consent.add_argument("--expected-revision", type=int, required=True)
    evaluate_consent.add_argument("--requested-action-class")

    register_attempt = sub.add_parser("register-task-attempt")
    register_attempt.add_argument("--grant-id", required=True)
    register_attempt.add_argument("--logical-task-id", required=True)
    register_attempt.add_argument("--scope-file", required=True)
    register_attempt.add_argument("--expected-grant-revision", type=int, required=True)
    register_attempt.add_argument("--attempt-file", required=True)
    register_attempt.add_argument("--continuation-contract-id", required=True)

    attempt_state = sub.add_parser("set-task-attempt-state")
    attempt_state.add_argument("--attempt-id", required=True)
    attempt_state.add_argument(
        "--state", choices=("running", "completed", "failed", "blocked", "cancelled"),
        required=True,
    )
    attempt_state.add_argument("--expected-revision", type=int, required=True)

    for command_name in ("revoke-task-consent", "close-task-consent"):
        consent_transition = sub.add_parser(command_name)
        consent_transition.add_argument("--grant-id", required=True)
        consent_transition.add_argument("--expected-revision", type=int, required=True)
        consent_transition.add_argument("--reason", required=True)

    expire_consent = sub.add_parser("expire-task-consent")
    expire_consent.add_argument("--grant-id", required=True)
    expire_consent.add_argument("--expected-revision", type=int, required=True)

    begin_action = sub.add_parser("begin-action")
    begin_action.add_argument("--harness")
    begin_action.add_argument("--session-id")
    begin_action.add_argument("--action-type", required=True)
    begin_action.add_argument("--channel", required=True)
    begin_action.add_argument("--active-identity", required=True)
    begin_action.add_argument("--target", required=True)
    begin_action.add_argument("--payload-hash", required=True)
    expected_readback = begin_action.add_mutually_exclusive_group(required=True)
    expected_readback.add_argument(
        "--expected-readback-hash",
        help="SHA-256 of the canonical expected readback artifact; never reuse the action payload hash",
    )
    expected_readback.add_argument(
        "--expected-readback-file",
        help="Canonical expected readback artifact to hash automatically",
    )
    begin_action.add_argument(
        "--requirement-id",
        action="append",
        default=None,
        help="Requirement satisfied by this action; defaults to the current unresolved outcome",
    )
    begin_action.add_argument("--ttl-seconds", type=int, default=600)
    begin_action.add_argument(
        "--idempotency-contract", choices=("provider_enforced_exact_key",)
    )
    begin_action.add_argument("--idempotency-key")
    begin_action.add_argument("--logical-task-id")

    retry_action = sub.add_parser("prepare-action-retry")
    retry_action.add_argument("--harness")
    retry_action.add_argument("--session-id")
    retry_action.add_argument("--transaction-id", required=True)
    retry_action.add_argument(
        "--basis",
        choices=("independently_confirmed_non_occurrence", "provider_idempotent_resume"),
        required=True,
    )
    retry_action.add_argument(
        "--evidence",
        help=(
            "Deprecated and always rejected: retry evidence must come from a "
            "trusted verifier configured by the embedding runtime"
        ),
    )

    readback = sub.add_parser("record-action-readback")
    readback.add_argument("--harness")
    readback.add_argument("--session-id")
    readback.add_argument("--transaction-id", required=True)
    readback.add_argument(
        "--readback-hash",
        help="Optional artifact SHA-256 assertion; omitted means hash --receipt automatically",
    )
    readback.add_argument("--receipt", required=True)
    readback.add_argument("--rollback-status", default="not_required")

    resolve_action = sub.add_parser("resolve-action")
    resolve_action.add_argument("--harness")
    resolve_action.add_argument("--session-id")
    resolve_action.add_argument("--transaction-id", required=True)
    resolve_action.add_argument(
        "--resolution",
        choices=("confirmed_not_executed", "rolled_back", "abandoned_after_failure"),
        required=True,
    )
    resolve_action.add_argument("--evidence", required=True)
    resolve_action.add_argument("--replacement-transaction-id")

    worker_receipt = sub.add_parser("record-worker-receipt")
    worker_receipt.add_argument("--harness")
    worker_receipt.add_argument("--session-id")
    worker_receipt.add_argument("--worker-id", required=True)
    worker_receipt.add_argument("--state", choices=("completed", "verified", "failed", "deferred", "blocked", "approval_required"), required=True)
    worker_receipt.add_argument("--evidence", required=True)

    label = sub.add_parser("record-label")
    label.add_argument("--harness")
    label.add_argument("--session-id")
    label.add_argument("--label", required=True)
    label.add_argument("--evidence", required=True)
    label.add_argument("--sample-kind", default="live")
    label.add_argument("--occurred", type=_boolean, required=True)

    usage = sub.add_parser("record-usage")
    usage.add_argument("--harness")
    usage.add_argument("--session-id")
    usage.add_argument("--cost-usd", type=float)
    usage.add_argument("--latency-seconds", type=float)
    usage.add_argument("--input-tokens", type=int)
    usage.add_argument("--output-tokens", type=int)
    usage.add_argument("--context-peak-tokens", type=int)
    usage.add_argument("--compaction-count", type=int)
    usage.add_argument("--tool-calls", type=int)
    usage.add_argument("--retries", type=int)
    usage.add_argument("--source", required=True)

    quality = sub.add_parser("set-quality")
    quality.add_argument("--harness")
    quality.add_argument("--session-id")
    quality.add_argument("--dimension", required=True)
    quality.add_argument("--score", type=float, required=True)
    quality.add_argument("--threshold", type=float, required=True)
    quality.add_argument("--evidence", required=True)

    report = sub.add_parser("report")
    report.add_argument("--harness")
    report.add_argument("--session-id")

    finalize = sub.add_parser("finalize")
    finalize.add_argument("--harness")
    finalize.add_argument("--session-id")
    group = finalize.add_mutually_exclusive_group(required=True)
    group.add_argument("--assistant-text")
    group.add_argument("--assistant-text-file")

    sub.add_parser("doctor")
    sub.add_parser("metrics")
    sub.add_parser("contracts-audit")
    reconcile = sub.add_parser("contracts-reconcile")
    reconcile_mode = reconcile.add_mutually_exclusive_group(required=True)
    reconcile_mode.add_argument("--dry-run", action="store_true")
    reconcile_mode.add_argument("--apply", action="store_true")
    reconcile.add_argument("--stale-after-hours", type=float, default=6.0)
    reconcile.add_argument(
        "--plan-hash",
        help="Exact hash returned by the current dry run; required with --apply.",
    )
    repair = sub.add_parser("contracts-repair-rejected-terminals")
    repair_mode = repair.add_mutually_exclusive_group(required=True)
    repair_mode.add_argument("--dry-run", action="store_true")
    repair_mode.add_argument("--apply", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    kernel = _kernel(args)
    try:
        if args.command == "start":
            value = kernel.start(
                harness=args.harness,
                session_id=args.session_id,
                turn_id=args.turn_id,
                prompt=args.prompt,
                task_class=args.task_class,
                risk_tier=args.risk_tier,
            )
        elif args.command == "doctor":
            value = kernel.doctor()
            _print(value)
            return 0 if value["ok"] else 1
        elif args.command == "metrics":
            value = kernel.metrics()
            _print(value)
            return 0
        elif args.command == "contracts-audit":
            _print(kernel.contract_audit())
            return 0
        elif args.command == "contracts-reconcile":
            _print(
                _reconciliation_output(
                    kernel.reconcile_inactive_contracts(
                        stale_after_hours=args.stale_after_hours,
                        apply=args.apply,
                        plan_hash=args.plan_hash,
                    )
                )
            )
            return 0
        elif args.command == "contracts-repair-rejected-terminals":
            _print(kernel.repair_rejected_terminal_states(apply=args.apply))
            return 0
        elif args.command == "task-consent-status":
            _print(kernel.task_grant_status(args.grant_id))
            return 0
        elif args.command == "evaluate-task-consent":
            value = kernel.evaluate_task_consent(
                grant_id=args.grant_id,
                logical_task_id=args.logical_task_id,
                scope=_json_object_file(args.scope_file),
                expected_revision=args.expected_revision,
                requested_action_class=args.requested_action_class,
            )
            _print(value)
            return 0 if value["allowed"] else 2
        elif args.command == "register-task-attempt":
            value = kernel.register_task_attempt(
                grant_id=args.grant_id,
                logical_task_id=args.logical_task_id,
                scope=_json_object_file(args.scope_file),
                expected_grant_revision=args.expected_grant_revision,
                attempt=_json_object_file(args.attempt_file),
                continuation_contract_id=args.continuation_contract_id,
            )
            _print(value)
            return 0
        elif args.command == "set-task-attempt-state":
            _print(
                kernel.set_task_attempt_state(
                    args.attempt_id,
                    args.state,
                    expected_revision=args.expected_revision,
                )
            )
            return 0
        elif args.command == "revoke-task-consent":
            _print(
                kernel.revoke_task_consent_grant(
                    args.grant_id,
                    expected_revision=args.expected_revision,
                    reason=args.reason,
                )
            )
            return 0
        elif args.command == "close-task-consent":
            _print(
                kernel.close_task_consent_grant(
                    args.grant_id,
                    expected_revision=args.expected_revision,
                    reason=args.reason,
                )
            )
            return 0
        elif args.command == "expire-task-consent":
            _print(
                kernel.expire_task_consent_grant(
                    args.grant_id,
                    expected_revision=args.expected_revision,
                )
            )
            return 0
        else:
            harness, session_id = _resolve_target(args, kernel)
            if args.command == "status":
                value = kernel.status(harness, session_id)
                if value is None:
                    _print({"ok": False, "error": "no active contract"})
                    return 1
                _print(value if args.full else _status_summary(value))
                return 0
            elif args.command == "verify-requirement":
                value = kernel.verify_requirement(harness, session_id, args.requirement_id, args.evidence)
            elif args.command == "add-requirement":
                value = kernel.add_requirement(
                    harness,
                    session_id,
                    args.source_text,
                    args.intent,
                    args.acceptance_evidence,
                    mandatory=not args.optional,
                )
            elif args.command == "amend-requirement":
                value = kernel.amend_requirement(
                    harness,
                    session_id,
                    args.requirement_id,
                    args.intent,
                    args.reason,
                    args.approved_by,
                    args.evidence,
                )
            elif args.command == "set-requirement-state":
                value = kernel.set_requirement_state(
                    harness, session_id, args.requirement_id, args.state, args.evidence
                )
            elif args.command == "verify-gate":
                value = kernel.verify_gate(harness, session_id, args.gate_id, args.evidence)
            elif args.command == "fail-gate":
                value = kernel.fail_gate(harness, session_id, args.gate_id, args.evidence)
            elif args.command == "reclassify-external-outcome":
                value = kernel.reclassify_external_outcome_not_applicable(
                    harness, session_id, args.evidence
                )
            elif args.command == "record-review":
                value = kernel.record_independent_review(
                    harness,
                    session_id,
                    reviewer_id=args.reviewer_id,
                    verdict=args.verdict,
                    evidence=args.evidence,
                )
            elif args.command == "terminal":
                value = kernel.set_terminal(harness, session_id, args.state, args.evidence)
            elif args.command == "checkpoint":
                value = kernel.checkpoint(harness, session_id, args.summary, args.evidence)
            elif args.command == "iterate":
                value = kernel.advance_loop(harness, session_id, args.action)
            elif args.command == "authorize-action":
                value = kernel.authorize_action(
                    harness,
                    session_id,
                    args.action_type,
                    args.approved_by,
                    args.evidence,
                    args.input_hash,
                )
            elif args.command == "issue-task-consent":
                value = kernel.issue_task_consent_grant(
                    harness,
                    session_id,
                    logical_task_id=args.logical_task_id,
                    scope=_json_object_file(args.scope_file),
                    approved_by=args.approved_by,
                    evidence=args.evidence,
                    expires_at=args.expires_at,
                )
            elif args.command == "begin-action":
                expected_readback_hash = args.expected_readback_hash or _file_sha256(
                    args.expected_readback_file
                )
                if expected_readback_hash == args.payload_hash:
                    raise ValueError(
                        "expected readback cannot reuse the action payload hash; pass a canonical "
                        "--expected-readback-file or its independently computed hash"
                    )
                value = kernel.begin_action_transaction(
                    harness,
                    session_id,
                    action_type=args.action_type,
                    channel=args.channel,
                    active_identity=args.active_identity,
                    target=args.target,
                    payload_hash=args.payload_hash,
                    expected_readback_hash=expected_readback_hash,
                    requirement_ids=args.requirement_id,
                    ttl_seconds=args.ttl_seconds,
                    idempotency_contract=args.idempotency_contract,
                    idempotency_key=args.idempotency_key,
                    logical_task_id=args.logical_task_id,
                )
            elif args.command == "prepare-action-retry":
                value = kernel.prepare_action_retry(
                    harness,
                    session_id,
                    args.transaction_id,
                    basis=args.basis,
                    evidence=args.evidence,
                )
            elif args.command == "record-action-readback":
                value = kernel.record_action_readback(
                    harness,
                    session_id,
                    args.transaction_id,
                    args.readback_hash,
                    args.receipt,
                    args.rollback_status,
                )
            elif args.command == "resolve-action":
                value = kernel.resolve_action_transaction(
                    harness,
                    session_id,
                    args.transaction_id,
                    args.resolution,
                    args.evidence,
                    args.replacement_transaction_id,
                )
            elif args.command == "record-worker-receipt":
                value = kernel.record_worker_receipt(
                    harness,
                    session_id,
                    args.worker_id,
                    args.state,
                    args.evidence,
                )
            elif args.command == "record-label":
                value = kernel.record_prospective_label(
                    harness,
                    session_id,
                    args.label,
                    args.evidence,
                    sample_kind=args.sample_kind,
                    occurred=args.occurred,
                )
            elif args.command == "record-usage":
                value = kernel.record_usage(
                    harness,
                    session_id,
                    cost_usd=args.cost_usd,
                    latency_seconds=args.latency_seconds,
                    input_tokens=args.input_tokens,
                    output_tokens=args.output_tokens,
                    context_peak_tokens=args.context_peak_tokens,
                    compaction_count=args.compaction_count,
                    tool_calls=args.tool_calls,
                    retries=args.retries,
                    source=args.source,
                )
            elif args.command == "set-quality":
                value = kernel.set_quality(
                    harness,
                    session_id,
                    args.dimension,
                    args.score,
                    args.threshold,
                    args.evidence,
                )
            elif args.command == "report":
                print(kernel.render_report(harness, session_id), end="")
                return 0
            elif args.command == "finalize":
                assistant_text = args.assistant_text
                if args.assistant_text_file:
                    assistant_text = Path(args.assistant_text_file).read_text(encoding="utf-8")
                value = kernel.finalize(harness, session_id, assistant_text or "").to_dict()
                _print(value)
                return 0 if value["allowed"] else 2
            else:
                raise AssertionError(args.command)
    except (
        KeyError,
        ValueError,
        OSError,
        ConcurrentContractUpdate,
        ConcurrentTaskAuthorityUpdate,
    ) as exc:
        _print({"ok": False, "error": str(exc)})
        return 2
    if isinstance(value, dict) and value.get("contract_id") and args.command != "start":
        _print_compact(_mutation_receipt(args.command, value))
    else:
        _print(value)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
