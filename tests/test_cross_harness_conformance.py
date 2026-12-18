from __future__ import annotations

import os
import json
import subprocess
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from agent_completion.adapters.claude import handle as claude_handle
from agent_completion.browser_policy import compute_intent_hash
from agent_completion.adapters.codex import stop_hook, user_prompt_hook


ROOT = Path(__file__).resolve().parents[1]


class CrossHarnessConformanceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.home = Path(self.temp.name) / "home"
        binary_dir = self.home / ".local/bin"
        binary_dir.mkdir(parents=True)
        for harness in ("aside", "hermes"):
            (binary_dir / f"{harness}-raw").symlink_to(ROOT / f"scripts/{harness}-raw")
            vendor = binary_dir / f"{harness}-vendor"
            vendor.write_text("#!/bin/sh\nprintf '%s\\n' FAKE_HARNESS_OUTPUT\n", encoding="utf-8")
            vendor.chmod(0o700)
        self.env = patch.dict(os.environ, {
            "AGENT_COMPLETION_STATE_DIR": str(Path(self.temp.name) / "state"),
            "AGENT_COMPLETION_TEST_MODE": "1",
            "HOME": str(self.home),
        })
        self.env.start()

    def tearDown(self) -> None:
        self.env.stop()
        self.temp.cleanup()

    def test_codex_native_stop_rejects_false_success(self) -> None:
        user_prompt_hook({"session_id": "codex-conformance", "turn_id": "t", "prompt": "Do it"})
        response, detail = stop_hook({"session_id": "codex-conformance", "last_assistant_message": "Done"})
        self.assertEqual(response["decision"], "block")
        self.assertTrue(detail["enforced"])

    def test_claude_native_stop_rejects_false_success(self) -> None:
        code, _ = claude_handle("UserPromptSubmit", {"session_id": "claude-conformance", "prompt": "Do it"})
        self.assertEqual(code, 0)
        code, _ = claude_handle("Stop", {"session_id": "claude-conformance", "last_assistant_message": "Done"})
        self.assertEqual(code, 2)

    def _fake_harness(self, name: str) -> tuple[Path, dict[str, str]]:
        binary = self.home / ".local/bin" / f"{name}-vendor"
        binary.write_text("#!/bin/sh\nprintf '%s\\n' FAKE_HARNESS_OUTPUT\n", encoding="utf-8")
        binary.chmod(0o700)
        return binary, dict(os.environ)

    def test_aside_wrapper_rejects_process_only_success(self) -> None:
        _binary, env = self._fake_harness("aside")
        result = subprocess.run(
            [str(ROOT / "scripts/aside-verified"), "Inspect the current browser page"],
            text=True, capture_output=True, env=env,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("autonomous agent execution is unavailable", result.stderr.lower())

    def test_aside_verified_browser_request_runs_only_the_controlled_readonly_executor(self) -> None:
        vendor = self.home / ".local/bin/aside-vendor"
        vendor.write_text(
            "#!/usr/bin/env python3\n"
            "import base64,json,re,sys\n"
            "if sys.argv[1:3] == ['account','status']:\n"
            " print('* u0 active'); raise SystemExit\n"
            "code=sys.argv[2]\n"
            "nonce=re.search(r'ASIDE_VERIFIED_BROWSER_V1:([a-f0-9]{32}):',code).group(1)\n"
            "value={'ok':True,'url':'https://example.com/research','title':'Research','extract':'Research source','screenshot':False}\n"
            "encoded=base64.urlsafe_b64encode(json.dumps(value).encode()).decode().rstrip('=')\n"
            "print(f'ASIDE_VERIFIED_BROWSER_V1:{nonce}:{encoded}:END_ASIDE_VERIFIED_BROWSER_V1:{nonce}')\n",
            encoding="utf-8",
        )
        vendor.chmod(0o700)
        request = {
            "schema_version": 1,
            "mode": "research_readonly",
            "action_type": "inspect_page",
            "url": "https://example.com/research",
            "http_method": "GET",
            "browser_target": {"tab_id": None, "open_new": True},
            "interaction_target": None,
            "payload": {},
            "side_effect_classification": "read_only",
            "active_identity": {"aside_account": "u0"},
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "executor": "controlled_aside_repl",
            "readback": {"url_regex": "^https://example\\.com/research$", "contains": ["Research source"]},
        }
        request["intent_hash"] = compute_intent_hash(request)
        request_path = Path(self.temp.name) / "browser-request.json"
        request_path.write_text(json.dumps(request), encoding="utf-8")
        result = subprocess.run(
            [str(ROOT / "scripts/aside-verified"), "--browser-request", str(request_path)],
            text=True, capture_output=True, env=os.environ,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        receipt = json.loads(result.stdout)
        self.assertTrue(receipt["readback_complete"])
        self.assertTrue(Path(receipt["extract_path"]).is_file())
        self.assertIn("verified browser readback passed", result.stderr)

    def test_aside_verified_browser_request_blocks_write_before_vendor(self) -> None:
        marker = Path(self.temp.name) / "vendor-ran"
        vendor = self.home / ".local/bin/aside-vendor"
        vendor.write_text(f"#!/bin/sh\ntouch {marker}\n", encoding="utf-8")
        vendor.chmod(0o700)
        request = {
            "schema_version": 1,
            "mode": "approved_execution",
            "action_type": "send",
            "url": "https://example.com/messages",
            "http_method": "POST",
            "browser_target": {"tab_id": "target", "open_new": False},
            "interaction_target": {"selector": "button.send", "description": "Send"},
            "payload": {"body": "test"},
            "side_effect_classification": "external_write",
            "active_identity": {"aside_account": "u0"},
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "executor": "controlled_aside_repl",
            "readback": {},
        }
        request["intent_hash"] = compute_intent_hash(request)
        request_path = Path(self.temp.name) / "write-request.json"
        request_path.write_text(json.dumps(request), encoding="utf-8")
        result = subprocess.run(
            [str(ROOT / "scripts/aside-verified"), "--browser-request", str(request_path)],
            text=True, capture_output=True, env=os.environ,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("approval", result.stderr)
        self.assertFalse(marker.exists())

    def test_hermes_wrapper_rejects_text_only_success(self) -> None:
        _binary, env = self._fake_harness("hermes")
        result = subprocess.run(
            [str(ROOT / "scripts/hermes-verified"), "Complete the task"],
            text=True, capture_output=True, env=env,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("not external-outcome proof", result.stderr.lower())

    def test_aside_route_blocks_autonomous_execution_before_vendor(self) -> None:
        capture = Path(self.temp.name) / "route.txt"
        vendor = self.home / ".local/bin/aside-vendor"
        vendor.write_text(f"#!/bin/sh\nprintf '%s' \"$*\" > {capture}\nexit 0\n", encoding="utf-8")
        vendor.chmod(0o700)
        result = subprocess.run(
            [str(ROOT / "scripts/aside-route"), "exec", "Inspect the current browser page"],
            env=os.environ,
        )
        self.assertEqual(result.returncode, 2)
        self.assertFalse(capture.exists())

    def test_aside_normal_wrapper_blocks_action_capable_prompt_before_vendor(self) -> None:
        marker = Path(self.temp.name) / "aside-vendor-ran"
        vendor = self.home / ".local/bin/aside-vendor"
        vendor.write_text(f"#!/bin/sh\ntouch {marker}\n", encoding="utf-8")
        vendor.chmod(0o700)
        result = subprocess.run(
            [str(ROOT / "scripts/aside-verified"), "Submit the purchase now"],
            text=True, capture_output=True, env=os.environ,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("autonomous agent execution is unavailable", result.stderr)
        self.assertFalse(marker.exists())

    def test_aside_route_rejects_unrestricted_browser_adapter_paths(self) -> None:
        for argv in (("repl", "console.log('readback')"), ("mcp",)):
            result = subprocess.run(
                [str(ROOT / "scripts/aside-route"), *argv], env=os.environ,
            )
            self.assertEqual(result.returncode, 2)

    def test_aside_route_allows_read_only_account_status(self) -> None:
        raw = self.home / ".local/bin/aside-vendor"
        raw.write_text("#!/bin/sh\nexit 31\n", encoding="utf-8")
        raw.chmod(0o700)
        result = subprocess.run(
            [str(ROOT / "scripts/aside-route"), "account", "status"],
            env=os.environ,
        )
        self.assertEqual(result.returncode, 31)

    def test_hermes_route_sends_oneshot_to_verified_wrapper(self) -> None:
        verified = self.home / ".local/bin/hermes-vendor"
        verified.write_text("#!/bin/sh\nexit 17\n", encoding="utf-8")
        verified.chmod(0o700)
        result = subprocess.run(
            [str(ROOT / "scripts/hermes-route"), "-z", "Do it"],
            env=os.environ,
        )
        self.assertEqual(result.returncode, 17)

    def test_hermes_route_rejects_implicit_interactive_agent(self) -> None:
        result = subprocess.run(
            [str(ROOT / "scripts/hermes-route"), "chat"],
            text=True,
            capture_output=True,
            env=os.environ,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("not available through the normal route", result.stderr)

    def test_mutating_update_commands_are_rejected_by_normal_routes(self) -> None:
        aside = subprocess.run(
            [str(ROOT / "scripts/aside-route"), "--update"], text=True, capture_output=True,
            env={**os.environ, "ASIDE_RAW_BIN": "/missing", "ASIDE_VERIFIED_BIN": "/missing"},
        )
        hermes = subprocess.run(
            [str(ROOT / "scripts/hermes-route"), "update"], text=True, capture_output=True,
            env={**os.environ, "HERMES_RAW_BIN": "/missing", "HERMES_VERIFIED_BIN": "/missing"},
        )
        self.assertEqual(aside.returncode, 2)
        self.assertEqual(hermes.returncode, 2)
        for argv in (
            [str(ROOT / "scripts/aside-route"), "account", "login", "status"],
            [str(ROOT / "scripts/aside-route"), "repl", "x", "--version"],
            [str(ROOT / "scripts/hermes-route"), "update", "--version"],
            [str(ROOT / "scripts/hermes-route"), "secrets", "-V"],
        ):
            result = subprocess.run(
                argv, text=True, capture_output=True,
                env={**os.environ, "ASIDE_RAW_BIN": "/usr/bin/true", "ASIDE_VERIFIED_BIN": "/missing",
                     "HERMES_RAW_BIN": "/usr/bin/true", "HERMES_VERIFIED_BIN": "/missing"},
            )
            self.assertEqual(result.returncode, 2, argv)

    def test_live_mode_ignores_wrapper_override_environment(self) -> None:
        home = Path(self.temp.name) / "isolated-home"
        home.mkdir()
        env = {**os.environ, "HOME": str(home), "AGENT_COMPLETION_STATE_DIR": str(home / "state")}
        env.pop("AGENT_COMPLETION_TEST_MODE", None)
        env.update({
            "ASIDE_VERIFIED_BIN": "/usr/bin/true", "HERMES_VERIFIED_BIN": "/usr/bin/true",
            "ASIDE_RAW_BIN": "/usr/bin/true", "HERMES_RAW_BIN": "/usr/bin/true",
        })
        aside = subprocess.run(
            [str(ROOT / "scripts/aside-route"), "exec", "test"], text=True, capture_output=True, env=env,
        )
        hermes = subprocess.run(
            [str(ROOT / "scripts/hermes-route"), "-z", "test"], text=True, capture_output=True, env=env,
        )
        self.assertNotEqual(aside.returncode, 0)
        self.assertNotEqual(hermes.returncode, 0)

    def test_self_test_reports_the_resolved_sibling_raw_wrapper(self) -> None:
        for harness in ("aside", "hermes"):
            env = {**os.environ, f"{harness.upper()}_RAW_BIN": "/missing/override"}
            result = subprocess.run(
                [str(ROOT / f"scripts/{harness}-verified"), "--self-test"],
                text=True, capture_output=True, env=env,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            payload = json.loads(result.stdout)
            self.assertEqual(payload["raw_binary"], str(ROOT / f"scripts/{harness}-raw"))
            self.assertTrue(payload["raw_binary_ready"])
            self.assertRegex(payload["raw_binary_sha256"], r"^[a-f0-9]{64}$")

    def test_raw_bypass_wrappers_write_privacy_safe_audit_events(self) -> None:
        state = self.home / ".agent-completion"
        for harness in ("aside", "hermes"):
            result = subprocess.run([str(ROOT / f"scripts/{harness}-raw"), "secret-argument"], env=os.environ)
            self.assertEqual(result.returncode, 0)
        records = [json.loads(line) for line in (state / "bypass-events.jsonl").read_text().splitlines()]
        self.assertEqual({item["harness"] for item in records}, {"aside", "hermes"})
        self.assertNotIn("secret-argument", json.dumps(records))

    def test_production_raw_bypass_ignores_state_root_override(self) -> None:
        decoy = Path(self.temp.name) / "decoy-state"
        env = {**os.environ, "AGENT_COMPLETION_STATE_DIR": str(decoy)}
        env.pop("AGENT_COMPLETION_TEST_MODE", None)
        canonical = self.home / ".agent-completion/bypass-events.jsonl"
        for harness in ("aside", "hermes"):
            result = subprocess.run(
                [str(ROOT / f"scripts/{harness}-raw"), "status"], env=env,
                text=True, capture_output=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(canonical.is_file())
        self.assertFalse((decoy / "bypass-events.jsonl").exists())

    def test_raw_update_gate_blocks_before_vendor_execution(self) -> None:
        marker = Path(self.temp.name) / "vendor-ran"
        for harness in ("aside", "hermes"):
            vendor = self.home / ".local/bin" / f"{harness}-vendor"
            vendor.write_text(f"#!/bin/sh\ntouch {marker}\n", encoding="utf-8")
            vendor.chmod(0o700)
        state = self.home / ".agent-completion"
        for harness, update_arg in (("aside", "--update"), ("hermes", "update")):
            result = subprocess.run(
                [str(ROOT / f"scripts/{harness}-raw"), update_arg], text=True, capture_output=True,
                env=os.environ,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("fail-closed", result.stderr)
        self.assertFalse(marker.exists())
        records = [json.loads(line) for line in (state / "bypass-events.jsonl").read_text().splitlines()]
        self.assertTrue(all(item["decision"] == "blocked_update" for item in records))

    def test_manifest_readback_cannot_self_verify_and_close_bounded_wrapper(self) -> None:
        raw, env = self._fake_harness("hermes")
        state = Path(self.temp.name) / "manifest-state"
        artifact = Path(self.temp.name) / "artifact.txt"
        artifact.write_text("verified artifact", encoding="utf-8")
        manifest = Path(self.temp.name) / "manifest.json"
        manifest.write_text(json.dumps({
            "schema_version": 1,
            "harness": "hermes",
            "prompt": "Create the verified artifact",
            "verify_gates": ["task_verification"],
            "auto_finalize": True,
            "assertions": [{
                "id": "artifact",
                "type": "file",
                "path": str(artifact),
                "contains": "verified artifact",
            }],
        }), encoding="utf-8")
        result = subprocess.run(
            [str(ROOT / "scripts/hermes-verified"), "--completion-manifest", str(manifest)],
            text=True,
            capture_output=True,
            env={**env, "HERMES_RAW_BIN": str(raw), "AGENT_COMPLETION_STATE_DIR": str(state)},
        )
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("coverage report", result.stderr)
        self.assertFalse(list((state / "history").glob("*.json")))
        current = list((state / "active").glob("*.json"))
        self.assertTrue(current)
        payload = json.loads(current[0].read_text(encoding="utf-8"))
        self.assertEqual(payload["requirements"][0]["status"], "unproven")


if __name__ == "__main__":
    unittest.main()
