from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from agent_completion.kernel import CompletionKernel
from agent_completion.store import ContractStore


ROOT = Path(__file__).resolve().parents[1]


class ArtifactTests(unittest.TestCase):
    @unittest.skipUnless((Path.home() / ".agent-completion" / "runtime" / "src").is_dir(), "host integration: needs installed runtime")
    def test_installed_cli_entrypoint_isolated_from_cwd_and_pythonpath_shadowing(self) -> None:
        wrapper = ROOT / "runtime/agent-completion-cli.py"
        source = wrapper.read_text(encoding="utf-8")
        self.assertIn('SRC = Path.home() / ".agent-completion" / "runtime" / "src"', source)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            marker = root / "shadow-ran"
            (root / "sitecustomize.py").write_text(
                f"from pathlib import Path\nPath({str(marker)!r}).write_text('ran')\n",
                encoding="utf-8",
            )
            fake_package = root / "agent_completion"
            fake_package.mkdir()
            (fake_package / "__init__.py").write_text("", encoding="utf-8")
            (fake_package / "cli.py").write_text(
                f"from pathlib import Path\nPath({str(marker)!r}).write_text('ran')\n",
                encoding="utf-8",
            )
            result = subprocess.run(
                ["/usr/bin/python3", "-I", str(wrapper), "status", "--harness", "codex", "--session-id", "none"],
                cwd=root,
                text=True,
                capture_output=True,
                env={**os.environ, "PYTHONPATH": str(root), "AGENT_COMPLETION_STATE_DIR": str(root / "state")},
            )
            self.assertIn(result.returncode, {0, 1}, result.stderr)
            self.assertEqual(result.stderr, "")
            self.assertFalse(marker.exists())

    def test_schema_and_task_packs_are_valid_json(self) -> None:
        paths = [ROOT / "schemas" / "completion-contract.schema.json", *sorted((ROOT / "task-packs").glob("*.json"))]
        self.assertGreaterEqual(len(paths), 7)
        for path in paths:
            with self.subTest(path=path):
                value = json.loads(path.read_text(encoding="utf-8"))
                self.assertIsInstance(value, dict)

    def test_task_packs_have_non_compensating_gates(self) -> None:
        for path in (ROOT / "task-packs").glob("*.json"):
            pack = json.loads(path.read_text(encoding="utf-8"))
            self.assertIn("requirements_coverage", pack["required_gates"])
            self.assertIn("task_verification", pack["required_gates"])
            self.assertIn("final_report", pack["required_gates"])
            self.assertTrue(pack["evidence"])

    def test_source_and_packaged_task_packs_are_byte_identical(self) -> None:
        source = {path.name: path.read_bytes() for path in (ROOT / "task-packs").glob("*.json")}
        packaged = {
            path.name: path.read_bytes()
            for path in (ROOT / "src/agent_completion/task_packs").glob("*.json")
        }
        self.assertEqual(packaged, source)

    def test_live_hook_templates_import_only_the_deployed_runtime(self) -> None:
        for name in (
            "codex-completion-hook.py", "claude-completion-hook.py", "hermes-completion-hook.py",
        ):
            text = (ROOT / "runtime" / name).read_text(encoding="utf-8")
            self.assertIn('".agent-completion" / "runtime" / "src"', text)
            self.assertNotIn('"Documents" / "Codex"', text)
        hermes = (ROOT / "runtime/hermes-completion-hook.py").read_text(encoding="utf-8")
        self.assertIn('CompletionKernel(mode="strict")', hermes)
        self.assertNotIn("AGENT_COMPLETION_MODE", hermes)

    def test_generic_wrapper_never_returns_success_for_an_open_contract(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [str(ROOT / "scripts/verified-harness.py"), "generic", "harmless prompt"],
                text=True,
                capture_output=True,
                env={**os.environ, "AGENT_COMPLETION_STATE_DIR": directory},
            )
        self.assertEqual(result.returncode, 2)
        self.assertIn("remains active", result.stdout)

    def test_wrapper_has_a_verified_success_reentry_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory) / "state"
            kernel = CompletionKernel(ContractStore(state), mode="strict")
            contract = kernel.start(harness="generic", session_id="reentry", prompt="Complete the bounded task")
            evidence = Path(directory) / "evidence.txt"
            evidence.write_text("verified wrapper fixture\n", encoding="utf-8")
            evidence_ref = f"file:{evidence}"
            for item in contract["requirements"]:
                kernel.verify_requirement("generic", "reentry", item["id"], evidence_ref)
            for gate in contract["gates"]:
                kernel.verify_gate("generic", "reentry", gate["id"], evidence_ref)
            kernel.set_terminal("generic", "reentry", "success")
            report = Path(directory) / "report.md"
            report.write_text(kernel.render_report("generic", "reentry"), encoding="utf-8")
            result = subprocess.run(
                [str(ROOT / "scripts/verified-harness.py"), "--finalize-contract", contract["contract_id"],
                 f"--report-file={report}"],
                text=True, capture_output=True,
                env={**os.environ, "AGENT_COMPLETION_STATE_DIR": str(state)},
            )
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_state_files_are_private(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            env = {**os.environ, "AGENT_COMPLETION_STATE_DIR": directory}
            result = subprocess.run(
                ["python3", "-m", "agent_completion.cli", "start", "--harness", "codex",
                 "--session-id", "private", "--prompt", "Do it"],
                cwd=ROOT, text=True, capture_output=True,
                env={**env, "PYTHONPATH": str(ROOT / "src")},
            )
            self.assertEqual(result.returncode, 0)
            root = Path(directory)
            self.assertEqual(root.stat().st_mode & 0o777, 0o700)
            self.assertEqual((root / "completion.sqlite3").stat().st_mode & 0o777, 0o600)

    def test_cli_expected_readback_file_cannot_reuse_payload_hash(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = root / "state"
            expected = root / "expected.json"
            expected.write_text('{"draft":"expected"}', encoding="utf-8")
            payload_hash = hashlib.sha256(expected.read_bytes()).hexdigest()
            env = {
                **os.environ,
                "AGENT_COMPLETION_STATE_DIR": str(state),
                "PYTHONPATH": str(ROOT / "src"),
            }
            start = subprocess.run(
                [
                    "python3", "-m", "agent_completion.cli", "start",
                    "--harness", "codex", "--session-id", "cli-hash-separation",
                    "--prompt", "Create and verify the external draft",
                ],
                cwd=ROOT, text=True, capture_output=True, env=env,
            )
            self.assertEqual(start.returncode, 0, start.stderr)
            begin = subprocess.run(
                [
                    "python3", "-m", "agent_completion.cli", "begin-action",
                    "--harness", "codex", "--session-id", "cli-hash-separation",
                    "--action-type", "external_draft", "--channel", "gmail",
                    "--active-identity", "drew@example.test",
                    "--target", "recipient@example.test",
                    "--payload-hash", payload_hash,
                    "--expected-readback-file", str(expected),
                ],
                cwd=ROOT, text=True, capture_output=True, env=env,
            )
            self.assertEqual(begin.returncode, 2)
            self.assertIn("cannot reuse", begin.stdout)
            current = CompletionKernel(ContractStore(state)).status(
                "codex", "cli-hash-separation"
            )
            self.assertEqual(current["action_transactions"], [])

    def test_harness_path_escape_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            env = {**os.environ, "AGENT_COMPLETION_STATE_DIR": directory, "PYTHONPATH": str(ROOT / "src")}
            result = subprocess.run(
                ["python3", "-m", "agent_completion.cli", "start", "--harness", "../escape",
                 "--session-id", "x", "--prompt", "Do it"],
                cwd=ROOT, text=True, capture_output=True, env=env,
            )
            self.assertNotEqual(result.returncode, 0)

    def test_magic_hash_session_path_escape_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = ContractStore(Path(directory))
            with self.assertRaises(ValueError):
                store.contract_path("codex", "hash:../../../escape")

    def test_cli_cannot_downgrade_to_shadow_mode(self) -> None:
        result = subprocess.run(
            ["python3", "-m", "agent_completion.cli", "--mode", "shadow", "doctor"],
            cwd=ROOT, text=True, capture_output=True,
            env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        )
        self.assertNotEqual(result.returncode, 0)

    def test_contract_audit_and_reconcile_cli_are_read_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            env = {
                **os.environ,
                "AGENT_COMPLETION_STATE_DIR": directory,
                "PYTHONPATH": str(ROOT / "src"),
            }
            start = subprocess.run(
                ["python3", "-m", "agent_completion.cli", "start", "--harness", "codex",
                 "--session-id", "audit", "--prompt", "Implement the bounded task"],
                cwd=ROOT, text=True, capture_output=True, env=env,
            )
            self.assertEqual(start.returncode, 0, start.stderr)
            audit = subprocess.run(
                ["python3", "-m", "agent_completion.cli", "contracts-audit"],
                cwd=ROOT, text=True, capture_output=True, env=env,
            )
            self.assertEqual(audit.returncode, 0, audit.stderr)
            self.assertEqual(json.loads(audit.stdout)["active_contracts"], 1)
            reconcile = subprocess.run(
                ["python3", "-m", "agent_completion.cli", "contracts-reconcile", "--dry-run"],
                cwd=ROOT, text=True, capture_output=True, env=env,
            )
            self.assertEqual(reconcile.returncode, 0, reconcile.stderr)
            self.assertEqual(json.loads(reconcile.stdout)["mode"], "dry_run")

    def test_hosted_chat_handoff_never_self_closes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            response = root / "response.md"
            response.write_text("Requested outcomes:\nVerified:\nUnresolved:\n", encoding="utf-8")
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({
                "schema_version": 1,
                "harness": "hosted_chat",
                "prompt": "Produce the bounded response",
                "assertions": [{
                    "id": "response",
                    "type": "file",
                    "path": str(response),
                    "contains": ["Requested outcomes:", "Verified:", "Unresolved:"],
                }],
            }), encoding="utf-8")
            result = subprocess.run(
                [str(ROOT / "scripts/validate-hosted-handoff.py"), "--manifest", str(manifest),
                 "--response-file", str(response)],
                text=True,
                capture_output=True,
                env={**os.environ, "AGENT_COMPLETION_STATE_DIR": str(root / "state")},
            )
            self.assertEqual(result.returncode, 2)

    def test_generic_wrapper_blocks_command_execution_before_side_effect(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            marker = root / "must-not-exist"
            result = subprocess.run(
                [
                    str(ROOT / "scripts/verified-harness.py"), "generic", "Inspect only",
                    "/usr/bin/touch", str(marker),
                ],
                text=True, capture_output=True,
                env={**os.environ, "AGENT_COMPLETION_STATE_DIR": str(root / "state")},
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("do not execute commands", result.stderr)
            self.assertFalse(marker.exists())


if __name__ == "__main__":
    unittest.main()
