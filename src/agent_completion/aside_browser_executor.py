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
from typing import Any, Callable

from .browser_policy import PolicyError, TypedBrowserAction
from .util import atomic_write_json


MAX_PROCESS_BYTES = 768 * 1024
MAX_EXTRACT_CHARS = 250_000
MAX_DOWNLOAD_BYTES = 10 * 1024 * 1024
FRAME_NAME = "ASIDE_VERIFIED_BROWSER_V1"


def _digest_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _bounded_process(argv: list[str], *, timeout_seconds: int, maximum_bytes: int) -> subprocess.CompletedProcess[str]:
    process = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if process.stdout is None or process.stderr is None:
        process.kill()
        raise PolicyError("controlled browser executor could not establish bounded output pipes")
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
                raise PolicyError("controlled browser executor timed out")
            for key, _ in selector.select(min(remaining, 0.25)):
                chunk = os.read(key.fd, 64 * 1024)
                if not chunk:
                    selector.unregister(key.fileobj)
                    continue
                total += len(chunk)
                if total > maximum_bytes:
                    process.kill()
                    process.wait()
                    raise PolicyError("controlled browser executor exceeded its hard output cap")
                output[key.data].extend(chunk)
        returncode = process.wait(timeout=max(0.1, deadline - time.monotonic()))
    except subprocess.TimeoutExpired as exc:
        process.kill()
        process.wait()
        raise PolicyError("controlled browser executor timed out") from exc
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


class ControlledAsideExecutor:
    supports_approved_execution = False

    def __init__(
        self,
        vendor_binary: Path,
        evidence_root: Path,
        *,
        process_runner: Callable[..., subprocess.CompletedProcess[str]] = _bounded_process,
    ) -> None:
        self.vendor_binary = vendor_binary.resolve()
        self.evidence_root = evidence_root.resolve()
        self.process_runner = process_runner
        if not self.vendor_binary.is_file() or not os.access(self.vendor_binary, os.X_OK):
            raise PolicyError("installed Aside vendor binary is unavailable")
        self.evidence_root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.evidence_root.chmod(0o700)

    def _run(self, argv: list[str], *, timeout_seconds: int = 90, maximum_bytes: int = MAX_PROCESS_BYTES) -> subprocess.CompletedProcess[str]:
        try:
            return self.process_runner(argv, timeout_seconds=timeout_seconds, maximum_bytes=maximum_bytes)
        except TypeError:
            return self.process_runner(argv, timeout=timeout_seconds, capture_output=True, text=True)

    def _assert_account(self, expected: str) -> str:
        result = self._run([str(self.vendor_binary), "account", "status"], timeout_seconds=30, maximum_bytes=64 * 1024)
        if result.returncode != 0:
            raise PolicyError("active Aside account identity is unavailable")
        match = re.search(r"(?m)^\*\s+([^\s]+)\s+", result.stdout)
        observed = match.group(1) if match else ""
        if not observed or not secrets.compare_digest(observed, expected):
            raise PolicyError("active Aside account identity does not match the request")
        return observed

    @staticmethod
    def _decode_frame(stdout: str, nonce: str) -> dict[str, Any]:
        prefix = f"{FRAME_NAME}:{nonce}:"
        suffix = f":END_{FRAME_NAME}:{nonce}"
        frames = re.findall(re.escape(prefix) + r"([A-Za-z0-9_-]+)" + re.escape(suffix), stdout)
        if len(frames) != 1:
            raise PolicyError("controlled browser executor requires exactly one authenticated result frame")
        try:
            padded = frames[0] + "=" * (-len(frames[0]) % 4)
            value = json.loads(base64.urlsafe_b64decode(padded).decode("utf-8"))
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise PolicyError("controlled browser executor returned a malformed result frame") from exc
        if not isinstance(value, dict):
            raise PolicyError("controlled browser executor returned an invalid result shape")
        return value

    def _artifact_path(self, action: TypedBrowserAction, suffix: str) -> Path:
        path = self.evidence_root / f"{action.intent_hash}{suffix}"
        resolved = path.resolve()
        if self.evidence_root not in resolved.parents:
            raise PolicyError("evidence path escaped its private root")
        return resolved

    def _draft_receipt(self, action: TypedBrowserAction) -> dict[str, object]:
        receipt_path = self._artifact_path(action, ".receipt.json")
        payload_hash = hashlib.sha256(
            json.dumps(action.payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        receipt = {
            "schema_version": 1,
            "intent_hash": action.intent_hash,
            "mode": action.mode,
            "action_type": action.action_type,
            "readback_complete": True,
            "preview_payload_sha256": payload_hash,
            "external_action_performed": False,
            "raw_payload_persisted": False,
        }
        atomic_write_json(receipt_path, receipt)
        os.chmod(receipt_path, 0o600)
        receipt["evidence_sha256"] = _digest_bytes(receipt_path.read_bytes())
        receipt["receipt_path"] = str(receipt_path)
        return receipt

    @staticmethod
    def _list_tabs_code(nonce: str) -> str:
        encoded_prefix = json.dumps(f"{FRAME_NAME}:{nonce}:")
        encoded_suffix = json.dumps(f":END_{FRAME_NAME}:{nonce}")
        return (
            f"const emit=v=>console.log({encoded_prefix}+Buffer.from(JSON.stringify(v),'utf8').toString('base64url')+{encoded_suffix});"
            "const tabs=await listBrowserTabs();"
            "emit({ok:true,tabs:tabs.map(t=>({targetId:String(t.targetId||''),url:String(t.url||''),title:String(t.title||'')}))});"
        )

    def _page_code(self, action: TypedBrowserAction, nonce: str, screenshot_path: Path | None) -> str:
        tab_id = str(action.browser_target.get("tab_id") or "")
        open_new = bool(action.browser_target.get("open_new", False)) or not tab_id
        encoded_tab = json.dumps(tab_id.removeprefix("tab:"))
        encoded_url = json.dumps(action.url)
        encoded_prefix = json.dumps(f"{FRAME_NAME}:{nonce}:")
        encoded_suffix = json.dumps(f":END_{FRAME_NAME}:{nonce}")
        encoded_screenshot = json.dumps(str(screenshot_path) if screenshot_path else "")
        return (
            f"const requestedTab={encoded_tab};const requestedUrl={encoded_url};"
            "const tabs=await listBrowserTabs();let p=null;let opened=false;"
            "if(requestedTab){const target=tabs.find(t=>t.targetId===requestedTab||t.id===('tab:'+requestedTab));"
            "if(target){p=await attachBrowserTab(target.targetId);}}"
            f"if(!p&&{json.dumps(open_new)}&&requestedUrl){{p=await openTab(requestedUrl);opened=true;}}"
            f"const emit=v=>console.log({encoded_prefix}+Buffer.from(JSON.stringify(v),'utf8').toString('base64url')+{encoded_suffix});"
            "if(!p){emit({ok:false,error:'target_unavailable'});}else{try{"
            "const observedUrl=String(await p.url());const observedTitle=String(await p.title());"
            "if(observedUrl!==requestedUrl){emit({ok:false,error:'unexpected_url'});}else{"
            "const snap=await snapshot(p);const extract=String(snap.tree||'').slice(0," + str(MAX_EXTRACT_CHARS) + ");"
            f"const shot={encoded_screenshot};if(shot){{await p.screenshot({{path:shot,fullPage:false}});}}"
            "emit({ok:true,url:observedUrl,title:observedTitle,extract:extract,screenshot:Boolean(shot)});}"
            "}finally{if(opened){await closeTab(p);}}}"
        )

    def _download_code(self, action: TypedBrowserAction, nonce: str, download_path: Path) -> str:
        encoded_url = json.dumps(action.url)
        encoded_path = json.dumps(str(download_path))
        encoded_prefix = json.dumps(f"{FRAME_NAME}:{nonce}:")
        encoded_suffix = json.dumps(f":END_{FRAME_NAME}:{nonce}")
        return (
            f"const requestedUrl={encoded_url};const outputPath={encoded_path};"
            f"const emit=v=>console.log({encoded_prefix}+Buffer.from(JSON.stringify(v),'utf8').toString('base64url')+{encoded_suffix});"
            "const response=await fetch(requestedUrl,{method:'GET',redirect:'error'});"
            "const declared=Number(response.headers.get('content-length')||0);"
            f"if(declared>{MAX_DOWNLOAD_BYTES}){{emit({{ok:false,error:'download_too_large'}});}}else{{"
            "const bytes=Buffer.from(await response.arrayBuffer());"
            f"if(bytes.length>{MAX_DOWNLOAD_BYTES}){{emit({{ok:false,error:'download_too_large'}});}}else{{"
            "await fs.writeFile(outputPath,bytes);"
            "emit({ok:response.ok,url:String(response.url),status:response.status,bytes:bytes.length,"
            "contentType:String(response.headers.get('content-type')||'')});}}}"
        )

    def _write_receipt(self, action: TypedBrowserAction, details: dict[str, object]) -> dict[str, object]:
        receipt_path = self._artifact_path(action, ".receipt.json")
        receipt = {
            "schema_version": 1,
            "intent_hash": action.intent_hash,
            "mode": action.mode,
            "action_type": action.action_type,
            "readback_complete": True,
            "identity_sha256": hashlib.sha256(action.account_id.encode()).hexdigest(),
            "url_sha256": hashlib.sha256(str(details.get("url") or "").encode()).hexdigest(),
            "title_sha256": hashlib.sha256(str(details.get("title") or "").encode()).hexdigest(),
            "details": {
                key: value for key, value in details.items()
                if key in {"status", "bytes", "content_type", "screenshot_sha256", "extract_sha256", "download_sha256"}
            },
            "raw_browser_content_persisted": bool(details.get("extract_path")),
            "external_action_performed": False,
        }
        atomic_write_json(receipt_path, receipt)
        os.chmod(receipt_path, 0o600)
        receipt["evidence_sha256"] = _digest_bytes(receipt_path.read_bytes())
        receipt["receipt_path"] = str(receipt_path)
        if details.get("extract_path"):
            receipt["extract_path"] = details["extract_path"]
        if details.get("screenshot_path"):
            receipt["screenshot_path"] = details["screenshot_path"]
        if details.get("download_path"):
            receipt["download_path"] = details["download_path"]
        return receipt

    def execute(self, action: TypedBrowserAction) -> dict[str, object]:
        if action.mode == "draft_preview":
            self._assert_account(action.account_id)
            return self._draft_receipt(action)
        if action.mode != "research_readonly":
            raise PolicyError("the installed controlled executor supports no mutating browser actions")
        self._assert_account(action.account_id)
        nonce = secrets.token_hex(16)
        if action.action_type == "list_tabs":
            code = self._list_tabs_code(nonce)
            result = self._run([str(self.vendor_binary), "repl", code], timeout_seconds=60)
            if result.returncode != 0:
                raise PolicyError(f"controlled Aside tab readback failed with exit {result.returncode}")
            frame = self._decode_frame(result.stdout, nonce)
            tabs = frame.get("tabs")
            if frame.get("ok") is not True or not isinstance(tabs, list):
                raise PolicyError("controlled Aside tab readback returned an invalid result")
            tabs_path = self._artifact_path(action, ".tabs.json")
            atomic_write_json(tabs_path, {"tabs": tabs[:200], "truncated": len(tabs) > 200})
            os.chmod(tabs_path, 0o600)
            return self._write_receipt(action, {
                "url": "", "title": "", "extract_path": str(tabs_path),
                "extract_sha256": _digest_bytes(tabs_path.read_bytes()),
            })
        if action.action_type == "download":
            download_path = self._artifact_path(action, ".download")
            code = self._download_code(action, nonce, download_path)
            result = self._run([str(self.vendor_binary), "repl", code], timeout_seconds=90)
            if result.returncode != 0:
                raise PolicyError(f"controlled Aside download failed with exit {result.returncode}")
            frame = self._decode_frame(result.stdout, nonce)
            if (
                frame.get("ok") is not True
                or str(frame.get("url") or "") != action.url
                or not download_path.is_file()
            ):
                download_path.unlink(missing_ok=True)
                raise PolicyError("controlled Aside download did not produce an exact-source artifact")
            content_type = str(frame.get("contentType") or "").lower()
            if any(word in content_type for word in ("executable", "x-msdownload", "x-sh", "javascript")):
                download_path.unlink(missing_ok=True)
                raise PolicyError("executable or script downloads are forbidden")
            os.chmod(download_path, 0o600)
            details = {
                "url": frame.get("url"), "status": frame.get("status"), "bytes": frame.get("bytes"),
                "content_type": content_type, "download_path": str(download_path),
                "download_sha256": _digest_bytes(download_path.read_bytes()),
            }
            return self._write_receipt(action, details)
        screenshot_path = self._artifact_path(action, ".png") if action.action_type == "screenshot" else None
        code = self._page_code(action, nonce, screenshot_path)
        result = self._run([str(self.vendor_binary), "repl", code], timeout_seconds=90)
        if result.returncode != 0:
            raise PolicyError(f"controlled Aside page readback failed with exit {result.returncode}")
        frame = self._decode_frame(result.stdout, nonce)
        if frame.get("ok") is not True:
            raise PolicyError("controlled Aside page target is unavailable")
        observed_url = str(frame.get("url") or "")
        observed_title = str(frame.get("title") or "")
        extract = str(frame.get("extract") or "")
        expected_url = action.readback.get("url_regex")
        expected_title = action.readback.get("title_regex")
        if observed_url != action.url:
            raise PolicyError("page navigation did not remain on the exact requested source")
        contains = action.readback.get("contains", [])
        if isinstance(contains, str):
            contains = [contains]
        if expected_url and re.fullmatch(str(expected_url), observed_url) is None:
            raise PolicyError("page URL did not match the required independent readback")
        if expected_title and re.search(str(expected_title), observed_title) is None:
            raise PolicyError("page title did not match the required independent readback")
        if not isinstance(contains, list) or not all(isinstance(item, str) and item in extract for item in contains):
            raise PolicyError("page content did not match the required independent readback")
        extract_path = self._artifact_path(action, ".snapshot.txt")
        extract_path.write_text(extract, encoding="utf-8")
        os.chmod(extract_path, 0o600)
        details: dict[str, object] = {
            "url": observed_url,
            "title": observed_title,
            "extract_path": str(extract_path),
            "extract_sha256": _digest_bytes(extract_path.read_bytes()),
        }
        if screenshot_path is not None:
            if not screenshot_path.is_file():
                raise PolicyError("exact-source screenshot receipt is missing")
            os.chmod(screenshot_path, 0o600)
            details["screenshot_path"] = str(screenshot_path)
            details["screenshot_sha256"] = _digest_bytes(screenshot_path.read_bytes())
        return self._write_receipt(action, details)
