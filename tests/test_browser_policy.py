from __future__ import annotations

import base64
import json
import re
import subprocess
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from agent_completion.aside_browser_executor import ControlledAsideExecutor, FRAME_NAME
from agent_completion.browser_policy import (
    ApprovalStore,
    BrowserMediator,
    PolicyError,
    TypedBrowserAction,
    compute_intent_hash,
)


NOW = datetime(2026, 7, 20, 15, 0, tzinfo=timezone.utc)


def request_payload(**overrides: object) -> dict[str, object]:
    value: dict[str, object] = {
        "schema_version": 1,
        "mode": "research_readonly",
        "action_type": "inspect_page",
        "url": "https://example.com/research",
        "http_method": "GET",
        "browser_target": {"tab_id": "tab:example", "open_new": False},
        "interaction_target": None,
        "payload": {},
        "side_effect_classification": "read_only",
        "active_identity": {"aside_account": "u0"},
        "timestamp": NOW.isoformat(),
        "executor": "controlled_aside_repl",
        "readback": {"url_regex": "^https://example\\.com/research$"},
    }
    value.update(overrides)
    value["intent_hash"] = compute_intent_hash(value)
    return value


class FakeExecutor:
    def __init__(self, *, readback_complete: bool = True) -> None:
        self.calls: list[TypedBrowserAction] = []
        self.readback_complete = readback_complete

    def execute(self, action: TypedBrowserAction) -> dict[str, object]:
        self.calls.append(action)
        return {
            "schema_version": 1,
            "intent_hash": action.intent_hash,
            "action_type": action.action_type,
            "mode": action.mode,
            "readback_complete": self.readback_complete,
            "evidence_sha256": "1" * 64,
            "raw_browser_content_persisted": False,
        }


class BrowserPolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.approvals = ApprovalStore(self.root / "approvals.sqlite3")

    def tearDown(self) -> None:
        self.temp.cleanup()

    def parse(self, **overrides: object) -> TypedBrowserAction:
        return TypedBrowserAction.from_dict(request_payload(**overrides), now=NOW)

    def test_readonly_inspection_and_screenshot_succeed(self) -> None:
        for action_type in ("inspect_page", "screenshot"):
            executor = FakeExecutor()
            action = self.parse(action_type=action_type)
            receipt = BrowserMediator(executor, self.approvals).execute(action, now=NOW)
            self.assertTrue(receipt["readback_complete"])
            self.assertEqual(len(executor.calls), 1)

    def test_external_actions_are_blocked_before_execution_without_approval(self) -> None:
        for action_type in ("post", "send", "payment", "settings_change", "upload"):
            executor = FakeExecutor()
            action = self.parse(
                mode="approved_execution",
                action_type=action_type,
                http_method="POST",
                interaction_target={"selector": "button", "description": action_type},
                side_effect_classification="external_write",
            )
            with self.assertRaisesRegex(PolicyError, "approval"):
                BrowserMediator(executor, self.approvals).execute(action, now=NOW)
            self.assertEqual(executor.calls, [])

    def test_encoded_mutating_navigation_is_rejected(self) -> None:
        payload = request_payload(url="https://example.com/%6c%6f%67%6f%75%74")
        with self.assertRaisesRegex(PolicyError, "mutating"):
            TypedBrowserAction.from_dict(payload, now=NOW)

    def test_direct_or_fallback_executor_is_rejected(self) -> None:
        for executor_name in ("playwright", "cdp", "direct_network", "aside_raw"):
            payload = request_payload(executor=executor_name)
            with self.assertRaisesRegex(PolicyError, "executor"):
                TypedBrowserAction.from_dict(payload, now=NOW)

    def test_malformed_and_expired_approval_cannot_execute(self) -> None:
        action = self.parse(
            mode="approved_execution",
            action_type="send",
            http_method="POST",
            interaction_target={"selector": "button.send", "description": "Send"},
            side_effect_classification="external_write",
        )
        with self.assertRaises(PolicyError):
            self.approvals.consume(action, "not-a-token", observed_identity="u0", now=NOW)
        token = self.approvals.issue(action, approved_identity="u0", ttl_seconds=1, now=NOW)
        with self.assertRaisesRegex(PolicyError, "expired"):
            self.approvals.consume(action, token, observed_identity="u0", now=NOW + timedelta(seconds=2))

    def test_approval_is_identity_bound_and_single_use(self) -> None:
        action = self.parse(
            mode="approved_execution",
            action_type="send",
            http_method="POST",
            interaction_target={"selector": "button.send", "description": "Send"},
            side_effect_classification="external_write",
        )
        token = self.approvals.issue(action, approved_identity="u0", ttl_seconds=60, now=NOW)
        with self.assertRaisesRegex(PolicyError, "identity"):
            self.approvals.consume(action, token, observed_identity="u1", now=NOW)
        self.approvals.consume(action, token, observed_identity="u0", now=NOW)
        with self.assertRaisesRegex(PolicyError, "consumed"):
            self.approvals.consume(action, token, observed_identity="u0", now=NOW)

    def test_missing_independent_readback_fails_the_action(self) -> None:
        action = self.parse()
        with self.assertRaisesRegex(PolicyError, "readback"):
            BrowserMediator(FakeExecutor(readback_complete=False), self.approvals).execute(action, now=NOW)

    def test_controlled_executor_captures_exact_source_screenshot_without_interaction(self) -> None:
        vendor = self.root / "aside-vendor"
        vendor.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        vendor.chmod(0o700)
        seen_code: list[str] = []

        def runner(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
            if argv[1:3] == ["account", "status"]:
                return subprocess.CompletedProcess(argv, 0, "* u0 active\n", "")
            code = argv[2]
            seen_code.append(code)
            nonce = re.search(rf"{FRAME_NAME}:([a-f0-9]{{32}}):", code).group(1)
            screenshot = re.search(r"const shot=(\"[^\"]+\")", code)
            if screenshot:
                Path(json.loads(screenshot.group(1))).write_bytes(b"safe-png")
            frame = {
                "ok": True,
                "url": "https://example.com/research",
                "title": "Research",
                "extract": "- heading: Research source",
                "screenshot": True,
            }
            encoded = base64.urlsafe_b64encode(json.dumps(frame).encode()).decode().rstrip("=")
            stdout = f"{FRAME_NAME}:{nonce}:{encoded}:END_{FRAME_NAME}:{nonce}\n"
            return subprocess.CompletedProcess(argv, 0, stdout, "")

        executor = ControlledAsideExecutor(vendor, self.root / "evidence", process_runner=runner)
        action = self.parse(action_type="screenshot")
        receipt = BrowserMediator(executor, self.approvals).execute(action, now=NOW)
        self.assertTrue(Path(str(receipt["screenshot_path"])).is_file())
        self.assertTrue(Path(str(receipt["extract_path"])).is_file())
        self.assertNotIn(".click(", seen_code[0])
        self.assertNotIn(".fill(", seen_code[0])
        self.assertNotIn("aside-raw", seen_code[0])

    def test_controlled_executor_download_is_bounded_and_receipted(self) -> None:
        vendor = self.root / "aside-vendor"
        vendor.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        vendor.chmod(0o700)

        def runner(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
            if argv[1:3] == ["account", "status"]:
                return subprocess.CompletedProcess(argv, 0, "* u0 active\n", "")
            code = argv[2]
            nonce = re.search(rf"{FRAME_NAME}:([a-f0-9]{{32}}):", code).group(1)
            output = Path(json.loads(re.search(r"const outputPath=(\"[^\"]+\")", code).group(1)))
            output.write_bytes(b"download evidence")
            frame = {
                "ok": True,
                "url": "https://example.com/research",
                "status": 200,
                "bytes": output.stat().st_size,
                "contentType": "text/plain",
            }
            encoded = base64.urlsafe_b64encode(json.dumps(frame).encode()).decode().rstrip("=")
            stdout = f"{FRAME_NAME}:{nonce}:{encoded}:END_{FRAME_NAME}:{nonce}\n"
            return subprocess.CompletedProcess(argv, 0, stdout, "")

        executor = ControlledAsideExecutor(vendor, self.root / "evidence", process_runner=runner)
        action = self.parse(action_type="download")
        receipt = BrowserMediator(executor, self.approvals).execute(action, now=NOW)
        self.assertEqual(Path(str(receipt["download_path"])).read_bytes(), b"download evidence")
        self.assertTrue(receipt["readback_complete"])

    def test_controlled_executor_keeps_approved_actions_disabled(self) -> None:
        vendor = self.root / "aside-vendor"
        vendor.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        vendor.chmod(0o700)
        base = request_payload(
            mode="approved_execution",
            action_type="send",
            http_method="POST",
            interaction_target={"selector": "button.send", "description": "Send"},
            side_effect_classification="external_write",
        )
        action = TypedBrowserAction.from_dict(base, now=NOW)
        token = self.approvals.issue(action, approved_identity="u0", ttl_seconds=60, now=NOW)
        with_token = dict(base)
        with_token["approval_token"] = token
        approved = TypedBrowserAction.from_dict(with_token, now=NOW)
        executor = ControlledAsideExecutor(vendor, self.root / "evidence")
        with self.assertRaisesRegex(PolicyError, "unsupported"):
            BrowserMediator(executor, self.approvals).execute(approved, now=NOW)
        self.approvals.consume(action, token, observed_identity="u0", now=NOW)

    def test_policy_audit_contains_hashes_not_secrets(self) -> None:
        secret = "TOP-SECRET-DRAFT-CONTENT"
        action = self.parse(
            mode="draft_preview",
            action_type="draft_preview",
            payload={"fields": {"body": secret}},
            side_effect_classification="preview_only",
            interaction_target={"selector": "textarea", "description": "Draft body"},
        )
        audit = self.root / "policy.jsonl"
        receipt = BrowserMediator(FakeExecutor(), self.approvals, audit_path=audit).execute(action, now=NOW)
        self.assertTrue(receipt["readback_complete"])
        text = audit.read_text(encoding="utf-8")
        self.assertNotIn(secret, text)
        record = json.loads(text)
        self.assertEqual(record["intent_hash"], action.intent_hash)
        self.assertNotIn("payload", record)


if __name__ == "__main__":
    unittest.main()
