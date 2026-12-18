from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import secrets
import selectors
import subprocess
import time
from pathlib import Path
from typing import Any

from .util import atomic_write_json, atomic_write_text, redact_text, utc_now


class ManifestError(ValueError):
    pass


def _nonempty_strings(value: Any, *, label: str) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not all(isinstance(item, str) and item.strip() for item in value):
        raise ManifestError(f"{label} must contain non-empty strings")
    return value


def _validate_aside_regex(value: str, *, label: str, url: bool = False) -> None:
    try:
        pattern = re.compile(value)
    except re.error as exc:
        raise ManifestError(f"{label} is not a valid regex") from exc
    probes = ("", "https://unrelated.invalid/random", "Completely unrelated page")
    if all(pattern.search(probe) is not None for probe in probes):
        raise ManifestError(f"{label} must not match arbitrary state")
    if url:
        if not re.match(r"^\^https?://[A-Za-z0-9]", value):
            raise ManifestError(f"{label} must be anchored to an explicit http(s) host")
        host_fragment = value.split("//", 1)[1].split("/", 1)[0]
        if not re.search(r"(?:\\\.|\.)", host_fragment):
            raise ManifestError(f"{label} must identify a specific host")


def load_manifest(path: Path, harness: str) -> dict[str, Any]:
    if not path.is_file():
        raise ManifestError(f"manifest does not exist: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise ManifestError("manifest schema_version must be 1")
    if value.get("harness") != harness:
        raise ManifestError(f"manifest harness must be {harness}")
    if not isinstance(value.get("prompt"), str) or not value["prompt"].strip():
        raise ManifestError("manifest prompt must be non-empty")
    assertions = value.get("assertions")
    if not isinstance(assertions, list) or not assertions:
        raise ManifestError("manifest must contain at least one assertion")
    identifiers: set[str] = set()
    for item in assertions:
        if not isinstance(item, dict):
            raise ManifestError("every assertion must be an object")
        identifier = str(item.get("id") or "")
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", identifier) or identifier in identifiers:
            raise ManifestError(f"invalid or duplicate assertion id: {identifier!r}")
        identifiers.add(identifier)
        if item.get("type") not in {"file", "command", "aside_browser"}:
            raise ManifestError(f"unsupported assertion type: {item.get('type')!r}")
        covers = item.get("covers", [])
        if not isinstance(covers, list) or not all(isinstance(entry, str) for entry in covers):
            raise ManifestError(f"assertion {identifier} covers must be a string list")
        if covers:
            raise ManifestError(
                f"assertion {identifier} cannot self-map evidence to requirements; "
                "verify requirement bindings separately from the ledger"
            )
        if item.get("type") == "file":
            digest = item.get("sha256")
            contains = item.get("contains", [])
            if digest is not None and not re.fullmatch(r"[a-f0-9]{64}", str(digest)):
                raise ManifestError(f"file assertion {identifier} sha256 must be lowercase SHA-256")
            if contains:
                _nonempty_strings(contains, label=f"file assertion {identifier} contains")
            if digest is None and not contains:
                raise ManifestError(
                    f"file assertion {identifier} requires sha256 or non-empty contains predicates"
                )
        if item.get("type") == "command":
            expected_stdout = item.get("stdout_sha256")
            contains = item.get("stdout_contains", [])
            if expected_stdout is not None and not re.fullmatch(r"[a-f0-9]{64}", str(expected_stdout)):
                raise ManifestError(f"command assertion {identifier} stdout_sha256 must be lowercase SHA-256")
            if contains:
                _nonempty_strings(contains, label=f"command assertion {identifier} stdout_contains")
            if expected_stdout is None and not contains:
                raise ManifestError(
                    f"command assertion {identifier} requires stdout_sha256 or non-empty stdout_contains"
                )
        if item.get("type") == "aside_browser":
            if not isinstance(item.get("account"), str) or not item["account"].strip():
                raise ManifestError(f"Aside assertion {identifier} requires an exact account")
            if not isinstance(item.get("url_regex"), str) or not item["url_regex"].strip():
                raise ManifestError(f"Aside assertion {identifier} requires url_regex")
            dom = item.get("dom_contains", [])
            has_dom = isinstance(dom, str) and bool(dom.strip()) or isinstance(dom, list) and bool(dom)
            has_title = isinstance(item.get("title_regex"), str) and bool(item["title_regex"].strip())
            if not has_dom and not has_title:
                raise ManifestError(f"Aside assertion {identifier} requires title_regex or dom_contains")
            _validate_aside_regex(item["url_regex"], label=f"Aside assertion {identifier} url_regex", url=True)
            open_url = item.get("open_url")
            if open_url is not None:
                if not isinstance(open_url, str) or not re.fullmatch(item["url_regex"], open_url):
                    raise ManifestError(
                        f"Aside assertion {identifier} open_url must exactly match url_regex"
                    )
            if has_title:
                _validate_aside_regex(item["title_regex"], label=f"Aside assertion {identifier} title_regex")
            if has_dom:
                _nonempty_strings(dom, label=f"Aside assertion {identifier} dom_contains")
    return value


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8", errors="replace")).hexdigest()


def _run_command(assertion: dict[str, Any]) -> dict[str, Any]:
    argv = assertion.get("argv")
    if not isinstance(argv, list) or not argv or not all(isinstance(item, str) for item in argv):
        raise ManifestError(f"command assertion {assertion['id']} requires argv")
    allowed_executables = {
        "/bin/test", "/usr/bin/stat", "/usr/bin/shasum", "/usr/bin/grep",
        "/opt/homebrew/bin/rg",
    }
    if argv[0] not in allowed_executables:
        raise ManifestError(
            f"command assertion {assertion['id']} executable is not an approved immutable path"
        )
    basename = Path(argv[0]).name
    allowed = False
    if basename == "test" and len(argv) == 3 and argv[1] in {"-e", "-f", "-d", "-s", "-r"}:
        allowed = True
    elif basename in {"stat", "shasum", "rg", "grep"} and len(argv) >= 2:
        allowed = all(
            not item.startswith(("--file", "--pre", "--pre-glob")) and item != "-f"
            for item in argv[1:]
        )
    if not allowed:
        raise ManifestError(
            f"command assertion {assertion['id']} is not in the read-only verifier allowlist"
        )
    timeout = max(1, min(int(assertion.get("timeout_seconds", 60)), 600))
    result = subprocess.run(
        argv,
        cwd=assertion.get("cwd") or None,
        text=True,
        capture_output=True,
        timeout=timeout,
        env={
            "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
            "LANG": "C",
            "LC_ALL": "C",
            "AGENT_COMPLETION_ASSERTION": "1",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "GIT_EXTERNAL_DIFF": "/usr/bin/false",
            "GIT_PAGER": "cat",
            "GIT_OPTIONAL_LOCKS": "0",
        },
    )
    expected_exit = int(assertion.get("exit_code", 0))
    contains = assertion.get("stdout_contains", [])
    if contains:
        contains = _nonempty_strings(contains, label=f"command assertion {assertion['id']} stdout_contains")
    expected_stdout = assertion.get("stdout_sha256")
    if expected_stdout is not None and not re.fullmatch(r"[a-f0-9]{64}", str(expected_stdout)):
        raise ManifestError(f"command assertion {assertion['id']} stdout_sha256 must be lowercase SHA-256")
    if expected_stdout is None and not contains:
        raise ManifestError(
            f"command assertion {assertion['id']} requires stdout_sha256 or non-empty stdout_contains"
        )
    stdout_digest = _digest(result.stdout)
    passed = (
        result.returncode == expected_exit
        and all(item in result.stdout for item in contains)
        and (expected_stdout is None or stdout_digest == expected_stdout)
    )
    return {
        "passed": passed,
        "returncode": result.returncode,
        "expected_returncode": expected_exit,
        "stdout_sha256": stdout_digest,
        "expected_stdout_sha256_matched": expected_stdout is None or stdout_digest == expected_stdout,
        "stderr_sha256": _digest(result.stderr),
        "stdout_contains_matched_sha256": [_digest(item) for item in contains if item in result.stdout],
        "argv_sha256": _digest(json.dumps(argv, separators=(",", ":"))),
    }


def _run_file(assertion: dict[str, Any]) -> dict[str, Any]:
    raw_path = assertion.get("path")
    if not isinstance(raw_path, str) or not raw_path:
        raise ManifestError(f"file assertion {assertion['id']} requires path")
    path = Path(raw_path).expanduser().resolve()
    exists = path.is_file()
    digest = hashlib.sha256(path.read_bytes()).hexdigest() if exists else None
    expected_digest = assertion.get("sha256")
    contains = assertion.get("contains", [])
    if contains:
        contains = _nonempty_strings(contains, label=f"file assertion {assertion['id']} contains")
    if expected_digest is not None and not re.fullmatch(r"[a-f0-9]{64}", str(expected_digest)):
        raise ManifestError(f"file assertion {assertion['id']} sha256 must be lowercase SHA-256")
    if expected_digest is None and not contains:
        raise ManifestError(
            f"file assertion {assertion['id']} requires sha256 or non-empty contains predicates"
        )
    text = path.read_text(encoding="utf-8", errors="replace") if exists and contains else ""
    passed = exists and (not expected_digest or digest == expected_digest) and all(item in text for item in contains)
    return {
        "passed": passed,
        "exists": exists,
        "path_sha256": _digest(str(path)),
        "content_sha256": digest,
        "expected_sha256_matched": expected_digest is None or digest == expected_digest,
        "contains_matched_sha256": [_digest(item) for item in contains if item in text],
    }


def _run_bounded_process(argv: list[str], *, timeout_seconds: int, maximum_bytes: int) -> subprocess.CompletedProcess[str]:
    process = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if process.stdout is None or process.stderr is None:
        process.kill()
        raise ManifestError("Aside readback could not establish bounded output pipes")
    selector = selectors.DefaultSelector()
    selector.register(process.stdout, selectors.EVENT_READ, "stdout")
    selector.register(process.stderr, selectors.EVENT_READ, "stderr")
    output = {"stdout": bytearray(), "stderr": bytearray()}
    total = 0
    deadline = time.monotonic() + timeout_seconds
    try:
        while selector.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                process.kill()
                process.wait()
                raise ManifestError("Aside readback timed out")
            events = selector.select(min(remaining, 0.25))
            for key, _ in events:
                chunk = os.read(key.fd, 64 * 1024)
                if not chunk:
                    selector.unregister(key.fileobj)
                    continue
                total += len(chunk)
                if total > maximum_bytes:
                    process.kill()
                    process.wait()
                    raise ManifestError("Aside readback exceeded its bounded output size")
                output[key.data].extend(chunk)
        returncode = process.wait(timeout=max(0.1, deadline - time.monotonic()))
    except subprocess.TimeoutExpired as exc:
        process.kill()
        process.wait()
        raise ManifestError("Aside readback timed out") from exc
    finally:
        selector.close()
        process.stdout.close()
        process.stderr.close()
    return subprocess.CompletedProcess(
        argv,
        returncode,
        stdout=output["stdout"].decode("utf-8", errors="replace"),
        stderr=output["stderr"].decode("utf-8", errors="replace"),
    )


def _aside_json(raw_bin: str, code: str, frame_nonce: str) -> dict[str, Any]:
    result = _run_bounded_process([raw_bin, "repl", code], timeout_seconds=60, maximum_bytes=2 * 1024 * 1024)
    if result.returncode != 0:
        raise ManifestError(f"Aside readback failed with exit {result.returncode}")
    prefix = f"ATLAS_ASIDE_READBACK_V1:{frame_nonce}:"
    suffix = f":END_ATLAS_ASIDE_READBACK_V1:{frame_nonce}"
    frames = re.findall(
        re.escape(prefix) + r"([A-Za-z0-9_-]+)" + re.escape(suffix),
        result.stdout,
    )
    if len(frames) != 1:
        raise ManifestError("Aside readback must emit exactly one authenticated result frame")
    encoded = frames[0]
    try:
        padded = encoded + "=" * (-len(encoded) % 4)
        value = json.loads(base64.urlsafe_b64decode(padded).decode("utf-8"))
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ManifestError("Aside readback emitted a malformed result frame") from exc
    if not isinstance(value, dict) or set(value) != {"url", "title", "body"}:
        raise ManifestError("Aside readback result frame has an unexpected shape")
    return value


def _run_aside_browser(assertion: dict[str, Any], raw_bin: str) -> dict[str, Any]:
    expected_account = assertion.get("account")
    account_result = _run_bounded_process(
        [raw_bin, "account", "status"], timeout_seconds=30, maximum_bytes=64 * 1024
    )
    account_match = re.search(r"(?m)^\*\s+([^\s]+)\s+", account_result.stdout)
    account = account_match.group(1) if account_match else None
    dom_limit = max(1000, min(int(assertion.get("dom_limit", 200000)), 500000))
    encoded_url_pattern = json.dumps(str(assertion.get("url_regex") or ""))
    encoded_open_url = json.dumps(str(assertion.get("open_url") or ""))
    frame_nonce = secrets.token_hex(16)
    encoded_frame_prefix = json.dumps(f"ATLAS_ASIDE_READBACK_V1:{frame_nonce}:")
    encoded_frame_suffix = json.dumps(f":END_ATLAS_ASIDE_READBACK_V1:{frame_nonce}")
    code = (
        "const tabMetadata=await listBrowserTabs();"
        f"const targetPattern=new RegExp({encoded_url_pattern});"
        f"const openUrl={encoded_open_url};"
        "const exactUrlMatch=(value)=>{const match=targetPattern.exec(String(value));"
        "return match!==null&&match.index===0&&match[0].length===String(value).length;};"
        "const target=tabMetadata.find(tab=>exactUrlMatch(tab.url));"
        "let p=null;let opened=false;"
        "if(target){p=await attachBrowserTab(target.targetId);}"
        "else if(openUrl){p=await openTab(openUrl);opened=true;}"
        f"const emit=(value)=>console.log({encoded_frame_prefix}+Buffer.from(JSON.stringify(value),'utf8').toString('base64url')+{encoded_frame_suffix});"
        "if(!p){emit({url:'',title:'',body:''});}"
        "else{try{const body=await p.locator('body').innerText();"
        f"emit({{url:await p.url(),title:await p.title(),body:body.slice(0,{dom_limit})}});}}"
        "finally{if(opened){await closeTab(p);}}}"
    )
    state = _aside_json(raw_bin, code, frame_nonce)
    url = str(state.get("url") or "")
    title = str(state.get("title") or "")
    body = str(state.get("body") or "")
    url_pattern = assertion.get("url_regex")
    title_pattern = assertion.get("title_regex")
    dom_contains = assertion.get("dom_contains", [])
    if isinstance(dom_contains, str):
        dom_contains = [dom_contains]
    if not isinstance(dom_contains, list) or not all(isinstance(item, str) for item in dom_contains):
        raise ManifestError(f"Aside assertion {assertion['id']} dom_contains must be strings")
    checks = {
        "account": expected_account is None or account == expected_account,
        "url": url_pattern is None or re.fullmatch(str(url_pattern), url) is not None,
        "title": title_pattern is None or re.search(str(title_pattern), title) is not None,
        "dom": all(item in body for item in dom_contains),
    }
    return {
        "passed": account_result.returncode == 0 and all(checks.values()),
        "checks": checks,
        "account_id_sha256": _digest(account) if account else None,
        "url_sha256": _digest(url),
        "title_sha256": _digest(title),
        "body_sha256": _digest(body),
        "dom_contains_matched_sha256": [_digest(item) for item in dom_contains if item in body],
    }


def run_assertions(manifest: dict[str, Any], *, raw_aside_bin: str | None = None) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for assertion in manifest["assertions"]:
        try:
            if assertion["type"] == "file":
                outcome = _run_file(assertion)
            elif assertion["type"] == "command":
                outcome = _run_command(assertion)
            else:
                if not raw_aside_bin:
                    raise ManifestError("Aside browser assertion requires the raw Aside binary")
                outcome = _run_aside_browser(assertion, raw_aside_bin)
        except (OSError, subprocess.SubprocessError, ManifestError, json.JSONDecodeError) as exc:
            outcome = {"passed": False, "error": redact_text(str(exc), 300)}
        results.append(
            {
                "id": assertion["id"],
                "type": assertion["type"],
                "required": bool(assertion.get("required", True)),
                "covers": [],
                **outcome,
            }
        )
    return results


def write_evidence(root: Path, contract_id: str, manifest: dict[str, Any], results: list[dict[str, Any]]) -> Path:
    evidence_path = root / "evidence" / contract_id / "manifest-readback.json"
    atomic_write_json(
        evidence_path,
        {
            "schema_version": 1,
            "contract_id": contract_id,
            "recorded_at": utc_now(),
            "harness": manifest["harness"],
            "manifest_sha256": _digest(json.dumps(manifest, sort_keys=True, separators=(",", ":"))),
            "all_required_passed": all(item["passed"] for item in results if item["required"]),
            "results": results,
            "raw_browser_content_persisted": False,
        },
    )
    return evidence_path


def integrate_manifest_results(
    kernel: Any,
    *,
    harness: str,
    session_id: str,
    contract_id: str,
    manifest: dict[str, Any],
    results: list[dict[str, Any]],
    evidence_path: Path,
) -> dict[str, Any]:
    evidence_ref = f"file:{evidence_path}"
    current = kernel.status(harness, session_id)
    mandatory = [item for item in current["requirements"] if item.get("mandatory", True)]
    if mandatory and all(item["status"] == "verified" for item in mandatory):
        coverage = next((item for item in current["gates"] if item["id"] == "requirements_coverage"), None)
        if coverage and coverage["status"] != "passed":
            kernel.verify_gate(harness, session_id, "requirements_coverage", evidence_ref)

    requested_gates = manifest.get("verify_gates", [])
    if not isinstance(requested_gates, list) or not all(isinstance(item, str) for item in requested_gates):
        raise ManifestError("verify_gates must be a string list")
    allowed_gates = {"task_verification"}
    passed_aside_browser = any(
        item.get("type") == "aside_browser" and item.get("passed") for item in results
    )
    if harness == "aside" and passed_aside_browser:
        allowed_gates.add("external_outcome")
    forbidden = set(requested_gates) - allowed_gates
    if forbidden:
        raise ManifestError(
            "manifest cannot self-certify specialized gates: " + ", ".join(sorted(forbidden))
        )
    current = kernel.status(harness, session_id)
    available = {item["id"]: item for item in current["gates"]}
    for gate_id in requested_gates:
        gate = available.get(gate_id)
        if gate is None:
            raise ManifestError(f"manifest references unknown gate: {gate_id}")
        if gate["status"] != "passed":
            if gate_id == "task_verification" and not all(
                item.get("passed") for item in results if item.get("required", True)
            ):
                raise ManifestError("task_verification requires every required assertion to pass")
            kernel.verify_gate(harness, session_id, gate_id, evidence_ref)

    report_path = evidence_path.parent / "coverage-report.md"
    current = kernel.status(harness, session_id)
    missing = [
        item["id"] for item in current["requirements"]
        if item.get("mandatory", True) and item["status"] != "verified"
    ]
    failed_gates = [
        item["id"] for item in current["gates"] if item.get("hard") and item["status"] != "passed"
    ]
    closed = False
    decision: dict[str, Any] | None = None
    remaining_except_report = [item for item in failed_gates if item != "final_report"]
    if manifest.get("auto_finalize") is True and not missing and not remaining_except_report:
        kernel.set_terminal(harness, session_id, "success")
        atomic_write_text(report_path, kernel.render_internal_report(harness, session_id))
        finalization = kernel.finalize(harness, session_id, report_path.read_text(encoding="utf-8"))
        decision = finalization.to_dict()
        closed = finalization.allowed
        if closed:
            failed_gates = []
    else:
        atomic_write_text(report_path, kernel.render_internal_report(harness, session_id))
    return {
        "contract_id": contract_id,
        "closed": closed,
        "decision": decision,
        "report": report_path,
        "missing_requirements": missing,
        "failed_gates": failed_gates,
    }
