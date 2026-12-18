from __future__ import annotations

import hashlib
import json
import re
import shlex
from pathlib import Path
from typing import Any

from ..kernel import CompletionKernel
from ..store import ConcurrentContractUpdate


ACTION_TOOL_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)(gmail|email).*(?:(?:create|update|delete).*draft|draft.*(?:create|update|delete))"), "external_draft"),
    (re.compile(r"(?i)(gmail|email).*(send|message)"), "external_message"),
    (re.compile(r"(?i)(^|[._:])send_message($|[._:])"), "external_message"),
    (re.compile(r"(?i)(create|update|delete).*(event|calendar)|(event|calendar).*(create|update|delete)"), "calendar_change"),
    (re.compile(r"(?i)(post|publish|send).*(social|twitter|x_)|(social|twitter|x_).*(post|publish|send)"), "external_message"),
    (re.compile(r"(?i)(deploy|release)"), "deployment"),
    (re.compile(r"(?i)(purchase|payment|charge|billing)"), "financial_action"),
    (re.compile(r"(?i)(credential|secret|password|api.?key)"), "credential_change"),
    (re.compile(r"(?i)(browser|chrome|computer).*(submit|send|post|publish|delete|purchase|checkout)"), "external_interaction"),
    (re.compile(r"(?i)(?:^|[._:])mcp(?:__|[._:]).*(?:^|[._:])(?:create|update|delete|send|post|publish)(?:_|$)"), "external_api_mutation"),
)
SHELL_ACTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)\b(git\s+push|gh\s+pr\s+create|npm\s+publish|vercel\s+deploy)\b"), "deployment"),
    (re.compile(r"(?i)\bgit\s+commit\b"), "repository_change"),
    (re.compile(r"(?i)\b(rm\s|rmdir\s|diskutil\s+erase|mkfs|dd\s+.*of=/dev/)\b"), "destructive_action"),
    (re.compile(
        r"(?i)\bcurl\b[^\n]*(?:(?:-X|--request)(?:=|\s)*(?:POST|PUT|PATCH|DELETE)\b|"
        r"(?:^|\s)(?:-d\S*|--data(?:-[a-z]+)?(?:=|\s)|--json(?:=|\s)|"
        r"-F\S*|--form(?:-string)?(?:=|\s)|-T\S*|--upload-file(?:=|\s)))"
    ), "external_api_mutation"),
    (re.compile(r"(?i)\bgh\s+api\b[^\n]*(?:-X|--method|-f|--field|--raw-field)\b"), "external_api_mutation"),
    (re.compile(r"(?i)\b(?:aws|gcloud|az|kubectl|terraform|stripe|netlify|flyctl)\b[^\n]*\b(?:apply|destroy|deploy|delete|create|update|put|post|send|publish|charge)\b"), "external_api_mutation"),
)
MUTATION_TOOLS = re.compile(r"(?i)(apply_patch|write|edit|replace|delete|move|rename|create|update|send|deploy|publish)")
CONTROL_METADATA_TOOLS = re.compile(
    r"(?i)^(?:update_plan|create_goal|update_goal|request_user_input|list_agents|wait_agent)$"
)
SHELL_CONTROL_OR_WRITE = re.compile(r"[\n;|`#<>{}()]|&|\$\(")
SIMPLE_READ_ONLY_EXECUTABLES = {
    "cat", "cmp", "diff", "false", "grep", "head", "ls", "pwd", "shasum", "sleep", "stat", "tail", "true", "wc",
}
CUA_REPL_JS_TOOL = re.compile(r"(?i)^mcp__cua_repl__js$")
CUA_PLAYWRIGHT_LOCATOR_CLICK = re.compile(
    r"(?is)\bawait\s+[A-Za-z_$][A-Za-z0-9_$]*\s*\.\s*playwright\s*\.\s*"
    r"(?:getByRole|locator)\s*\([^;]{0,2048}?\)"
    r"(?:\s*\.\s*(?:filter|first|last|nth)\s*\([^;]{0,2048}?\))*"
    r"\s*\.\s*click\s*\("
)
CUA_SUBMIT_ACTION = re.compile(
    r"(?i)\b(?:submit(?:ting|ted|s)?|send(?:ing|s|sent)?|"
    r"apply|applying|applied|applies)\b"
)


def is_read_only_command(command: str) -> bool:
    if not command or SHELL_CONTROL_OR_WRITE.search(command):
        return False
    try:
        tokens = shlex.split(command)
    except ValueError:
        return False
    if not tokens or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", tokens[0]):
        return False
    executable = tokens[0]
    if "/" in executable:
        return False
    if executable in SIMPLE_READ_ONLY_EXECUTABLES:
        return True
    if executable == "plutil":
        return len(tokens) >= 3 and tokens[1] == "-lint"
    if executable == "launchctl":
        return len(tokens) >= 3 and tokens[1] == "print"
    return False


def is_completion_control_command(command: str) -> bool:
    """Require every shell statement to be one exact ledger CLI invocation."""
    if not command or re.search(r"[\n;|`#<>{}()]|(?<!&)&(?!&)|\$\(", command):
        return False
    statements = [item.strip() for item in command.split("&&")]
    if not statements or any(not item for item in statements):
        return False
    for statement in statements:
        try:
            tokens = shlex.split(statement)
        except ValueError:
            return False
        if tokens and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", tokens[0]):
            return False
        if len(tokens) < 4 or tokens[0:2] != ["/usr/bin/python3", "-I"]:
            return False
        expected_entrypoint = str(
            Path.home() / ".agent-completion/runtime/runtime/agent-completion-cli.py"
        )
        if tokens[2] != expected_entrypoint:
            return False
    return True


def _tool_name(payload: dict[str, Any]) -> str:
    return str(payload.get("tool_name") or payload.get("tool") or "")


def _tool_input(payload: dict[str, Any]) -> Any:
    return payload.get("tool_input") or payload.get("input") or payload.get("arguments") or {}


def _command(value: Any) -> str:
    if not isinstance(value, dict):
        return ""
    return str(value.get("cmd") or value.get("command") or "")


def _execution_token(payload: dict[str, Any]) -> str:
    return str(
        payload.get("tool_use_id")
        or payload.get("tool_call_id")
        or payload.get("invocation_id")
        or ""
    ).strip()


def _flatten_text(value: Any) -> str:
    chunks: list[str] = []
    if isinstance(value, str):
        chunks.append(value)
    elif isinstance(value, dict):
        for key, item in value.items():
            chunks.append(str(key))
            chunks.append(_flatten_text(item))
    elif isinstance(value, list):
        chunks.extend(_flatten_text(item) for item in value)
    return " ".join(chunks)


def _classify_cua_action(name: str, tool_input: Any) -> str | None:
    """Recognize only reviewed native-CUA locator submit call shapes."""
    if not CUA_REPL_JS_TOOL.fullmatch(name) or not isinstance(tool_input, dict):
        return None
    code = tool_input.get("code")
    if not isinstance(code, str):
        return None
    for call in CUA_PLAYWRIGHT_LOCATOR_CLICK.finditer(code):
        if CUA_SUBMIT_ACTION.search(call.group(0)):
            return "external_interaction"
    return None


def classify_action(payload: dict[str, Any]) -> str | None:
    name = _tool_name(payload)
    if re.search(r"(?i)(collaboration|spawn_agent|followup_task|list_agents|wait_agent)", name):
        return None
    for pattern, action in ACTION_TOOL_PATTERNS:
        if pattern.search(name):
            return action
    tool_input = _tool_input(payload)
    cua_action = _classify_cua_action(name, tool_input)
    if cua_action:
        return cua_action
    command = _command(tool_input)
    for pattern, action in SHELL_ACTION_PATTERNS:
        if pattern.search(command):
            return action
    blob = _flatten_text(tool_input)
    if re.search(r"(?i)(gmail|email)[A-Za-z0-9_:.\-/]*(send|message)", blob):
        return "external_message"
    if re.search(r"(?i)(gmail|email)[A-Za-z0-9_:.\-/]*(?:(?:create|update|delete)[A-Za-z0-9_:.\-/]*draft|draft[A-Za-z0-9_:.\-/]*(?:create|update|delete))", blob):
        return "external_draft"
    if re.search(r"(?i)(google[_-]?calendar|calendar)[A-Za-z0-9_:.\-/]*(create|update|delete)", blob):
        return "calendar_change"
    if re.search(
        r"(?i)(?:mcp__|tools\.)[A-Za-z0-9_:.\-/]*(?:create|update|delete|send|post|publish)[A-Za-z0-9_:.\-/]*",
        blob,
    ):
        return "external_api_mutation"
    if re.search(
        r"(?i)(curl\b.*(?:(?:-X|--request)(?:=|\s)*(?:POST|PUT|PATCH|DELETE)\b|"
        r"(?:^|\s)(?:-d\S*|--data(?:-[a-z]+)?(?:=|\s)|--json(?:=|\s)|"
        r"-F\S*|--form(?:-string)?(?:=|\s)|-T\S*|--upload-file(?:=|\s)))|"
        r"gh\s+api\b.*(?:-X|--method|-f|--field))",
        blob,
    ):
        return "external_api_mutation"
    if re.search(r"(?i)(browser|chrome|computer)", name) and re.search(
        r"(?i)\b(submit|send|post|publish|purchase|checkout|delete|confirm order|place order)\b", blob
    ):
        return "external_interaction"
    return None


def _explicit_local_commit_requested(contract: dict[str, Any] | None) -> bool:
    if not contract:
        return False
    text = "\n".join(
        str(item.get("source_text") or "") for item in contract.get("requirements", [])
    )
    if re.search(r"(?i)\b(?:do not|don't|never|without)\s+commit\b", text):
        return False
    return bool(re.search(
        r"(?i)\b(?:and\s+commit|commit\s+(?:it|this|the|all|these|changes)|"
        r"create\s+(?:a\s+)?(?:local\s+)?commit)\b",
        text,
    ))


def pre_action_guard(kernel: CompletionKernel, harness: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    action = classify_action(payload)
    if not action:
        return None
    session_id = str(payload.get("session_id") or "")
    if action == "repository_change" and _explicit_local_commit_requested(
        kernel.status(harness, session_id) if session_id else None
    ):
        return None
    tool_input = _tool_input(payload)
    input_json = json.dumps(tool_input, sort_keys=True, default=str)
    input_hash = hashlib.sha256(input_json.encode()).hexdigest()
    execution_token = _execution_token(payload)
    if session_id and execution_token:
        for _ in range(32):
            try:
                kernel.claim_action_execution(
                    harness,
                    session_id,
                    action,
                    input_hash,
                    execution_token,
                )
            except ConcurrentContractUpdate:
                continue
            except (KeyError, ValueError):
                break
            else:
                return None
    return {
        "decision": "block",
        "reason": (
            f"Verified-completion authorization gate blocked {action}. "
            f"Record Drew's prompt-backed approval for action={action} input_hash={input_hash} before retrying."
        ),
    }


def record_post_tool(kernel: CompletionKernel, harness: str, payload: dict[str, Any]) -> None:
    session_id = str(payload.get("session_id") or "")
    if not session_id:
        return
    tool_input = _tool_input(payload)
    result = payload.get("tool_result") or payload.get("result") or payload.get("output") or ""
    input_json = json.dumps(tool_input, sort_keys=True, default=str)
    result_text = json.dumps(result, sort_keys=True, default=str)
    name = _tool_name(payload)
    command = _command(tool_input)
    command_tool = bool(command or re.search(r"(?i)(exec|shell|terminal|command)", name))
    if CONTROL_METADATA_TOOLS.fullmatch(name) or is_completion_control_command(command):
        mutation = False
    else:
        mutation = bool(MUTATION_TOOLS.search(name) or (command_tool and not is_read_only_command(command)))
    structured_status = (
        str(result.get("status") or "").strip().lower()
        if isinstance(result, dict)
        else ""
    )
    uncertain_result = structured_status in {
        "timeout",
        "timed_out",
        "unknown",
        "indeterminate",
        "unavailable",
    } or bool(
        re.search(
            r"(?i)\b(?:timed?\s*out|timeout|outcome\s+unknown|unknown\s+outcome|"
            r"response\s+unavailable|connection\s+(?:lost|closed|reset))\b",
            result_text[:4000],
        )
    )
    if uncertain_result:
        success = False
        outcome = "uncertain"
    elif structured_status in {"error", "failed", "failure", "rejected"}:
        success = False
        outcome = "failed"
    elif isinstance(result, dict) and isinstance(result.get("exit_code", result.get("returncode")), int):
        success = int(result.get("exit_code", result.get("returncode"))) == 0
        outcome = "succeeded" if success else "failed"
    elif payload.get("is_error") is not None:
        success = not bool(payload.get("is_error"))
        outcome = "succeeded" if success else "failed"
    else:
        success = not bool(re.search(r"(?i)\b(traceback|exception|fatal error)\b", result_text[:4000]))
        outcome = "succeeded" if success else "failed"
    input_hash = hashlib.sha256(input_json.encode()).hexdigest()
    result_hash = hashlib.sha256(result_text.encode()).hexdigest()
    action = classify_action(payload)
    if action:
        kernel.record_action_execution(
            harness,
            session_id,
            action,
            input_hash,
            result_hash,
            success,
            outcome=outcome,
            execution_token=_execution_token(payload),
        )
    kernel.record_tool_event(
        harness,
        session_id,
        tool_name=name,
        input_hash=input_hash,
        result_hash=result_hash,
        success=success,
        mutation=mutation,
        cwd=str(payload.get("cwd") or "") or None,
    )
