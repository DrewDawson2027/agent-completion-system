from __future__ import annotations

import hashlib
import json
import os
from typing import Any

from ..kernel import CompletionKernel
from ..store import ConcurrentContractUpdate
from ..util import safe_id, sha256_text


TASK_CONSENT_BINDING_FIELDS = {
    "grant_id",
    "logical_task_id",
    "scope",
    "expected_grant_revision",
    "attempt",
}


def _is_host_internal_prompt(payload: dict[str, Any], prompt: str) -> bool:
    del prompt
    source = str(payload.get("prompt_source") or payload.get("origin") or "").lower()
    return source in {"host_internal", "system_maintenance"}


def _kernel() -> CompletionKernel:
    return CompletionKernel(mode="strict")


def _consume_task_consent_binding(
    payload: dict[str, Any], kernel: CompletionKernel, continuation_contract_id: str
) -> dict[str, Any] | None:
    """Register an optional host-supplied attempt against kernel authority.

    The hook has no issuance path: a caller can present an existing grant and
    exact scope, but only the kernel can accept it. Any partial or extra binding
    is rejected rather than interpreted.
    """
    binding = payload.get("task_consent_binding")
    if binding is None:
        return None
    if not isinstance(binding, dict) or set(binding) != TASK_CONSENT_BINDING_FIELDS:
        raise ValueError("Codex task consent binding must match the kernel schema exactly")
    return kernel.register_task_attempt(
        grant_id=binding["grant_id"],
        logical_task_id=binding["logical_task_id"],
        scope=binding["scope"],
        expected_grant_revision=binding["expected_grant_revision"],
        attempt=binding["attempt"],
        continuation_contract_id=continuation_contract_id,
    )


def _stop_rejection(reason: str) -> dict[str, Any]:
    """Reject a close without using Codex's broken continuation path when opted in.

    Codex builds ``decision:block`` continuation prompts with a local UUID and,
    on affected releases, later reattaches that UUID as a Responses API
    ``message.id``. The API correctly rejects it because wire message IDs must
    start with ``msg_``. Compatibility mode preserves fail-closed completion
    enforcement while avoiding the host-generated continuation entirely.
    """
    safe_stop = str(os.environ.get("AGENT_COMPLETION_CODEX_SAFE_STOP") or "").lower()
    if safe_stop in {"1", "true", "yes", "on"}:
        return {"continue": False, "stopReason": reason}
    return {"decision": "block", "reason": reason}


def user_prompt_hook(payload: dict[str, Any]) -> dict[str, Any]:
    prompt = str(payload.get("prompt") or "").strip()
    session_id = str(payload.get("session_id") or "")
    if not prompt or not session_id:
        return {"continue": True}
    internal_prompt = _is_host_internal_prompt(payload, prompt)
    kernel = _kernel()
    contract = kernel.start(
        harness="codex",
        session_id=session_id,
        turn_id=str(payload.get("turn_id") or ""),
        prompt=prompt,
        hook_policy="internal_exempt" if internal_prompt else None,
        hook_activation_id=os.environ.get("AGENT_COMPLETION_ACTIVATION_ID") or None,
    )
    task_attempt = _consume_task_consent_binding(
        payload, kernel, contract["contract_id"]
    )
    # Lightweight and informational turns stay ledger-tracked so their Stop
    # events remain correctly bound, but they do not need completion-control
    # instructions in the model context. Injecting the release contract on
    # every chat was the user-visible failure this policy split is meant to
    # prevent.
    if task_attempt is None and contract.get("hook_policy") in {
        "internal_exempt",
        "trivial_response",
        "informational_followup",
    }:
        return {"continue": True}
    command = (
        "/usr/bin/python3 -I "
        + os.path.expanduser("~/.agent-completion/runtime/runtime/agent-completion-cli.py")
    )
    message = (
        "VERIFIED COMPLETION CONTRACT. "
        f"contract={contract['contract_id']} requirements={len(contract['requirements'])} "
        f"risk={contract['risk_tier']} class={contract['task_class']}. "
        "Before finalizing, account for every requirement, run task-specific checks, record evidence, "
        "set an honest terminal state, and generate the final coverage report from the ledger. "
        f"Use `{command} --contract-id {contract['contract_id']} status`; it is intentionally compact, so do not request "
        "`--full`, command help, or inspect the CLI source unless a command actually fails. Use "
        "`verify-requirement --requirement-id ID --evidence file:/absolute/path`, "
        "`verify-gate --gate-id ID --evidence file:/absolute/path`, then "
        "`checkpoint --summary TEXT --evidence file:/absolute/path`, "
        "set `terminal --state success` (or `blocked`, `approval_required`, `failed`, `no_progress`, or `exhausted` with evidence), "
        "and run `report`. Mutation commands return compact receipts. The Stop hook performs finalization; do not call `finalize` yourself. "
        "Passing evidence must be a current hashed `file:/absolute/path`; source URLs belong inside a local claim/source ledger artifact. "
        "Substantive outcome work and plans are fail-closed; simple informational turns remain ledger-tracked without release-grade gates. "
        "Never mark a worker stop, file edit, or test start as success. "
        "Keep all proof IDs, file paths, ledger fields, and raw coverage reports internal. Every user-facing status update, completed-work "
        "overview, unresolved item, risk, and next step must be written in plain English. Never paste requirement IDs, evidence IDs, "
        "`file:/` paths, or raw completion reports into chat unless Drew explicitly asks for internal diagnostics."
    )
    if task_attempt is not None:
        message += (
            " KERNEL TASK CONSENT ACCEPTED for this distinct attempt under the exact unchanged logical task and scope. "
            "It permits only the grant's enumerated local reversible action classes. It does not authorize external, "
            "destructive, credential/account, payment, publication, production/deployment, signing, legal, or irreversible "
            "effects; those still require a separate exact-payload action transaction."
        )
    return {
        "continue": True,
        "hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": message},
    }


def stop_hook(payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    session_id = str(payload.get("session_id") or "")
    assistant_text = str(payload.get("last_assistant_message") or "")
    host_recursive_stop = payload.get("stop_hook_active") is True
    if not session_id:
        detail = {"allowed": False, "enforced": True, "reason": "missing session id; fail-closed"}
        if host_recursive_stop:
            detail["circuit_breaker"] = True
            return {
                "continue": False,
                "stopReason": (
                    "The completion guard stopped a recursive retry because the host omitted the session binding."
                ),
            }, detail
        return _stop_rejection(
            "Verified-completion gate cannot locate the session; repair the session binding before closing."
        ), detail
    kernel = _kernel()
    before = kernel.status("codex", session_id)
    activation_id = str(os.environ.get("AGENT_COMPLETION_ACTIVATION_ID") or "").strip()
    if activation_id and (
        before is None or before.get("hook_activation_id") != activation_id
    ):
        return {
            "continue": False,
            "stopReason": (
                "The completion guard stopped this close because the active task was not created "
                "by the currently enabled prompt hook. No corrective retry was created."
            ),
        }, {
            "allowed": False,
            "enforced": True,
            "terminal_state": (before or {}).get("terminal_state"),
            "reason": "prompt/Stop activation handshake mismatch; no ledger was changed",
            "circuit_breaker": True,
        }
    if host_recursive_stop and before is None:
        return {
            "continue": False,
            "stopReason": (
                "The completion guard stopped a recursive retry because no active completion contract is bindable."
            ),
        }, {
            "allowed": False,
            "enforced": True,
            "terminal_state": None,
            "reason": "recursive Stop event has no active completion contract; no ledger was changed",
            "circuit_breaker": True,
        }
    prior_finalization_attempts = int((before or {}).get("finalization_attempts") or 0)
    prior_stop_rejections = int(((before or {}).get("stop_feedback") or {}).get("repeat_count") or 0)
    turn_id = str(payload.get("turn_id") or "")
    persisted_circuit = (before or {}).get("stop_circuit_breaker", {})
    if persisted_circuit.get("opened_at") and (
        not turn_id or (before or {}).get("turn_id_hash") == safe_id(turn_id, "turn")
    ):
        same_response = persisted_circuit.get("assistant_response_hash") == sha256_text(assistant_text)
        disposition = (
            persisted_circuit.get("response_disposition") if same_response else "hard_stop"
        )
        detail = {
            "allowed": disposition == "continue",
            "enforced": True,
            "terminal_state": (before or {}).get("terminal_state"),
            "reason": "recursive Stop circuit replayed without another continuation",
            "circuit_breaker": True,
        }
        if disposition == "continue":
            return {"continue": True}, detail
        return {
            "continue": False,
            "stopReason": (
                "The completion guard preserved the prior circuit decision and did not create another retry."
            ),
        }, detail
    if (host_recursive_stop or prior_finalization_attempts > 0) and not turn_id:
        return {
            "continue": False,
            "stopReason": (
                "The completion guard stopped a recursive retry because the host omitted the active task-turn binding. "
                "The unfinished ledger was preserved unchanged."
            ),
        }, {
            "allowed": False,
            "enforced": True,
            "terminal_state": (before or {}).get("terminal_state"),
            "reason": "recursive Stop event is missing its task-turn binding; active contract was not changed",
            "circuit_breaker": True,
        }
    correction_retry = bool(
        (prior_finalization_attempts > 0 or prior_stop_rejections > 0)
        and turn_id
        and before
        and before.get("turn_id_hash") == safe_id(turn_id, "turn")
    )
    approval_decision = kernel.action_approval_request_decision(
        "codex",
        session_id,
        assistant_text,
    )
    if approval_decision is not None:
        return {"continue": True}, approval_decision.to_dict()
    decision = None
    for _ in range(3):
        try:
            decision = kernel.finalize(
                "codex",
                session_id,
                assistant_text,
                turn_id=turn_id or None,
                require_turn_binding=True,
            )
            break
        except ConcurrentContractUpdate:
            latest = kernel.status("codex", session_id)
            if latest and latest.get("stop_circuit_breaker", {}).get("opened_at"):
                return {
                    "continue": False,
                    "stopReason": (
                        "The completion guard preserved the existing anti-spam decision during an overlapping close attempt."
                    ),
                }, {
                    "allowed": False,
                    "enforced": True,
                    "terminal_state": latest.get("terminal_state"),
                    "reason": "overlapping close attempt reconciled with the existing circuit",
                    "circuit_breaker": True,
                }
    if decision is None:
        return {
            "continue": False,
            "stopReason": (
                "The completion guard stopped overlapping close attempts without changing the completion result."
            ),
        }, {
            "allowed": False,
            "enforced": True,
            "terminal_state": (kernel.status("codex", session_id) or {}).get("terminal_state"),
            "reason": "overlapping close attempts could not be reconciled safely",
            "circuit_breaker": True,
        }
    detail = decision.to_dict()
    if decision.allowed:
        return {"continue": True}, detail
    if correction_retry:
        kernel.open_recursive_stop_circuit(
            "codex",
            session_id,
            assistant_text,
            response_disposition="hard_stop",
        )
        return {
            "continue": False,
            "stopReason": (
                "The completion guard stopped another close attempt because the requested work or its verification "
                "is still incomplete. The unfinished ledger remains active for recovery."
            ),
        }, {
            **detail,
            "allowed": False,
            "reason": "completion remained unverified after the one corrective work turn",
            "circuit_breaker": True,
        }
    if decision.reason == "stop event is missing its task-turn binding; active contract was not changed":
        return _stop_rejection(
            "Verified-completion gate cannot bind this Stop event to the active task turn. "
            "Restore the task-turn binding before closing, and keep any status in plain English."
        ), detail
    missing = list(detail.get("missing_requirements") or [])
    failed_gates = set(detail.get("failed_gates") or [])
    report_missing = list(detail.get("report_missing") or [])
    problems: list[str] = []
    if missing:
        problems.append("requested outcomes are still unverified")
    if "requirements_coverage" in failed_gates:
        problems.append("requirement coverage has not been checked")
    if "task_verification" in failed_gates:
        problems.append("verification checks are still missing")
    if "live_runtime_proof" in failed_gates:
        problems.append("the installed behavior has not been proven live")
    if "external_outcome" in failed_gates:
        problems.append("the real external outcome has not been confirmed")
    if "independent_review" in failed_gates:
        problems.append("the required independent review is missing")
    if report_missing or "final_report" in failed_gates:
        problems.append("the final response does not yet match the plain completion format")
    if not problems:
        problems.append("the recorded proof is incomplete or stale")

    fingerprint = hashlib.sha256(
        json.dumps(
            {
                "missing": missing,
                "gates": sorted(failed_gates),
                "report": report_missing,
                "reason": decision.reason,
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    repeated = kernel.note_stop_rejection("codex", session_id, fingerprint)
    reason = "This reply is not ready to close because " + "; ".join(problems) + ". "
    if repeated:
        reason += (
            "The same completion attempt was rejected again without new proof. Do not retry or paraphrase the final answer. "
        )
    reason += (
        "Continue doing the task now: complete the missing work and verification before attempting to close again. "
        "Use this corrective turn for tool work, not a paraphrased status. Only a real evidence-backed blocker may end the task incomplete. "
        "Keep internal proof details out of the chat."
    )
    # Codex Stop hooks normally use decision:block to create a continuation
    # prompt. Compatibility mode hard-stops instead because affected Codex
    # versions replay the prompt's local UUID as an invalid wire message ID.
    return _stop_rejection(reason), detail
