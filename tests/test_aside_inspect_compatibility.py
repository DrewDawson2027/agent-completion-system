from __future__ import annotations

import base64
import json
import shutil
import subprocess
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from agent_completion.aside_browser_executor import ControlledAsideExecutor, FRAME_NAME
from agent_completion.browser_policy import PolicyError, TypedBrowserAction, compute_intent_hash


def _inspect_action() -> TypedBrowserAction:
    request: dict[str, object] = {
        "schema_version": 1,
        "mode": "research_readonly",
        "action_type": "inspect_page",
        "url": "https://example.com/",
        "http_method": "GET",
        "browser_target": {"tab_id": None, "open_new": True},
        "interaction_target": None,
        "payload": {},
        "side_effect_classification": "read_only",
        "active_identity": {"aside_account": "u1"},
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "executor": "controlled_aside_repl",
        "readback": {
            "url_regex": r"^https://example\.com/$",
            "title_regex": r"^Example Domain$",
            "contains": ["Example Domain"],
        },
    }
    request["intent_hash"] = compute_intent_hash(request)
    return TypedBrowserAction.from_dict(request)


def _frame(nonce: str, value: object) -> str:
    encoded = base64.urlsafe_b64encode(json.dumps(value).encode()).decode().rstrip("=")
    return f"{FRAME_NAME}:{nonce}:{encoded}:END_{FRAME_NAME}:{nonce}"


class AsideInspectCompatibilityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.vendor = self.root / "aside-vendor"
        self.vendor.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        self.vendor.chmod(0o700)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_generated_inspect_program_runs_on_documented_repl_surface(self) -> None:
        node = shutil.which("node")
        self.assertIsNotNone(node, "node is required to validate generated Aside JavaScript")

        def runner(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
            if argv[1:3] == ["account", "status"]:
                return subprocess.CompletedProcess(argv, 0, "* u1 active\n", "")
            program = (
                "globalThis.closedTabs=0;"
                "globalThis.listBrowserTabs=async()=>[];"
                "globalThis.openTab=async url=>({"
                "url:async()=>url,title:async()=>\"Example Domain\"});"
                "globalThis.snapshot=async()=>({tree:\"Example Domain content\",diff:\"\"});"
                "globalThis.closeTab=async()=>{globalThis.closedTabs+=1;};"
                + argv[2]
                + "\nif(globalThis.closedTabs!==1){throw new Error('temporary tab was not closed');}"
            )
            executed = subprocess.run(
                [str(node), "--input-type=module", "--eval", program],
                text=True,
                capture_output=True,
                timeout=10,
            )
            # Aside currently reports REPL parse failures with a successful process exit.
            # Preserve that observed wrapper behavior so this regression reproduces the
            # missing authenticated-frame failure rather than relying on Node's exit code.
            return subprocess.CompletedProcess(argv, 0, executed.stdout, executed.stderr)

        executor = ControlledAsideExecutor(
            self.vendor,
            self.root / "evidence",
            process_runner=runner,
        )
        receipt = executor.execute(_inspect_action())

        self.assertTrue(receipt["readback_complete"])
        self.assertFalse(receipt["external_action_performed"])
        extract_path = Path(str(receipt["extract_path"]))
        self.assertEqual(extract_path.read_text(encoding="utf-8"), "Example Domain content")
        self.assertEqual(extract_path.stat().st_mode & 0o777, 0o600)

    def test_authenticated_frame_rejects_missing_duplicate_forged_and_malformed_results(self) -> None:
        nonce = "a" * 32
        valid = _frame(nonce, {"ok": True})
        self.assertEqual(ControlledAsideExecutor._decode_frame(valid, nonce), {"ok": True})

        for stdout in ("", valid + "\n" + valid, _frame("b" * 32, {"ok": True})):
            with self.subTest(stdout=stdout[:80]):
                with self.assertRaisesRegex(PolicyError, "exactly one authenticated result frame"):
                    ControlledAsideExecutor._decode_frame(stdout, nonce)

        malformed = f"{FRAME_NAME}:{nonce}:bm90LWpzb24:END_{FRAME_NAME}:{nonce}"
        with self.assertRaisesRegex(PolicyError, "malformed result frame"):
            ControlledAsideExecutor._decode_frame(malformed, nonce)


if __name__ == "__main__":
    unittest.main()
