from __future__ import annotations

from typing import Any

from ..kernel import CompletionKernel


def _kernel() -> CompletionKernel:
    return CompletionKernel(mode="strict")


def handle(event: str, payload: dict[str, Any]) -> tuple[int, str]:
    session_id = str(payload.get("session_id") or "")
    if event == "UserPromptSubmit":
        prompt = str(payload.get("prompt") or payload.get("user_prompt") or "").strip()
        if not session_id or not prompt:
            return 2, "Verified completion contract could not be created; missing prompt or session ID."
        contract = _kernel().start(harness="claude", session_id=session_id, prompt=prompt)
        return 0, (
            f"Verified completion contract {contract['contract_id']} created with "
            f"{len(contract['requirements'])} unproven requirements. Account for each requirement and record hashed file/source evidence before completion."
        )
    if event in {"TaskCompleted", "Stop"}:
        if not session_id:
            return 2, f"{event} rejected: missing session ID."
        text = str(
            payload.get("last_assistant_message")
            or payload.get("completion_message")
            or payload.get("task_subject")
            or payload.get("task_title")
            or ""
        )
        if event == "TaskCompleted":
            task_id = str(payload.get("task_id") or payload.get("task_subject") or "unknown")
            _kernel().register_worker_completion("claude", session_id, task_id, text)
            return 0, "Worker task completion recorded; parent integration remains a hard unproven gate."
        decision = _kernel().finalize("claude", session_id, text)
        if decision.allowed:
            return 0, ""
        return 2, (
            f"{event} rejected by the universal completion contract: "
            f"{decision.reason}; unresolved={list(decision.missing_requirements)}; gates={list(decision.failed_gates)}"
        )
    if event in {"SubagentStop", "TeammateIdle"}:
        contract = _kernel().status("claude", session_id) if session_id else None
        if contract:
            worker_id = str(payload.get("agent_id") or payload.get("teammate_name") or "unknown")[:120]
            _kernel().register_worker_completion("claude", session_id, worker_id, event)
            _kernel().store.event(
                contract,
                "worker_stopped_unaccepted",
                worker_id=worker_id,
            )
        return 0, "Worker stop recorded; it does not complete the parent contract."
    if event in {"PreCompact", "SessionEnd"} and session_id:
        contract = _kernel().status("claude", session_id)
        if contract:
            _kernel().checkpoint(
                "claude",
                session_id,
                f"Automatic {event} checkpoint",
                ["Hook-triggered checkpoint; verify current files and runtime state after resume"],
            )
        return 0, ""
    return 0, ""
