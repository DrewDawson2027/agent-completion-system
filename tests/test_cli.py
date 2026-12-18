from __future__ import annotations

import io
import json
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from agent_completion.cli import build_parser, main
from agent_completion.kernel import CompletionKernel
from agent_completion.models import task_scope_sha256
from agent_completion.store import ContractStore


class CompletionCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.env = patch.dict(
            os.environ,
            {
                "AGENT_COMPLETION_STATE_DIR": str(self.root),
                "AGENT_COMPLETION_TEST_MODE": "1",
            },
        )
        self.env.start()
        self.kernel = CompletionKernel(ContractStore(self.root), mode="strict")

    def tearDown(self) -> None:
        self.env.stop()
        self.temp.cleanup()

    def run_cli(self, argv: list[str]) -> tuple[int, str]:
        output = io.StringIO()
        with redirect_stdout(output):
            code = main(argv)
        return code, output.getvalue()

    @staticmethod
    def _git(path: Path, *args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(path), *args],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    def project_root(self) -> Path:
        project = self.root / "consent-project"
        if project.exists():
            return project.resolve()
        project.mkdir()
        self._git(project, "init", "-q", "-b", "main")
        self._git(project, "config", "user.name", "CLI Tests")
        self._git(project, "config", "user.email", "cli-tests@example.invalid")
        (project / "src/agent_completion").mkdir(parents=True)
        (project / "runtime").mkdir()
        (project / "README.md").write_text("fixture\n", encoding="utf-8")
        (project / "src/agent_completion/kernel.py").write_text("# fixture\n", encoding="utf-8")
        self._git(project, "add", ".")
        self._git(project, "commit", "-q", "-m", "fixture")
        return project.resolve()

    def task_scope(self) -> dict:
        return {
            "phase": "cli-test",
            "goal": "Verify exact-scope continuation",
            "canonical_project_identity": str(self.project_root()),
            "owned_paths_relative_to_project": ["src/agent_completion/kernel.py"],
            "read_only_paths_relative_to_project": ["README.md"],
            "prohibited_paths": ["runtime/live"],
            "acceptance_criteria": ["CLI flow passes"],
            "checks": ["python3 -m pytest -q tests/test_cli.py"],
            "approval_boundaries": ["No gated effects"],
            "evidence_required": ["Current test output"],
            "stop_conditions": ["Stop on scope mismatch"],
            "allowed_local_action_classes": ["local_inspection", "local_verification"],
            "explicit_zero_gated_effects": True,
        }

    def test_terminal_help_exposes_only_valid_states(self) -> None:
        parser = build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(["terminal", "--state", "completed"])
        parsed = parser.parse_args(["terminal", "--state", "success"])
        self.assertEqual(parsed.state, "success")

    def test_prepare_retry_cli_does_not_require_caller_authored_evidence(self) -> None:
        parsed = build_parser().parse_args(
            [
                "prepare-action-retry",
                "--transaction-id",
                "A" + "0" * 16,
                "--basis",
                "independently_confirmed_non_occurrence",
            ]
        )
        self.assertIsNone(parsed.evidence)

    def test_contract_reconcile_requires_explicit_mode_and_positive_window(self) -> None:
        parser = build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(["contracts-reconcile"])
        dry_run = parser.parse_args(
            ["contracts-reconcile", "--dry-run", "--stale-after-hours", "12"]
        )
        self.assertTrue(dry_run.dry_run)
        self.assertFalse(dry_run.apply)
        self.assertEqual(dry_run.stale_after_hours, 12)
        apply = parser.parse_args(["contracts-reconcile", "--apply"])
        self.assertTrue(apply.apply)

    def test_contract_reconcile_apply_emits_hashed_receipt(self) -> None:
        result = {
            "mode": "apply",
            "plan_hash": "a" * 64,
            "stale_after_hours": 6.0,
            "candidate_count": 2,
            "suspended": 1,
            "skipped_changed": 1,
            "mutated": True,
            "raw_contract_ids_reported": False,
        }

        class FakeKernel:
            def reconcile_inactive_contracts(self, **_kwargs):
                return dict(result)

        with patch("agent_completion.cli._kernel", return_value=FakeKernel()):
            code, output = self.run_cli(
                ["contracts-reconcile", "--apply", "--plan-hash", "a" * 64]
            )
        self.assertEqual(code, 0)
        payload = json.loads(output)
        receipt = payload["receipt"]
        self.assertEqual(receipt["plan_hash"], "a" * 64)
        self.assertEqual(receipt["suspended"], 1)
        self.assertEqual(len(receipt["receipt_sha256"]), 64)
        self.assertFalse(receipt["raw_contract_ids_reported"])

    def test_status_is_compact_by_default_and_full_only_on_request(self) -> None:
        contract = self.kernel.start(
            harness="codex",
            session_id="compact-status",
            prompt="Create and verify a local canary file.",
        )
        code, output = self.run_cli(["--contract-id", contract["contract_id"], "status"])
        self.assertEqual(code, 0)
        payload = json.loads(output)
        self.assertIn("requirements", payload)
        self.assertNotIn("evidence_records", payload)
        self.assertNotIn("receipts", payload)

        code, output = self.run_cli(
            ["--contract-id", contract["contract_id"], "status", "--full"]
        )
        self.assertEqual(code, 0)
        self.assertIn("evidence_records", json.loads(output))

    def test_mutation_output_is_a_small_receipt_without_evidence_paths(self) -> None:
        contract = self.kernel.start(
            harness="codex",
            session_id="compact-mutation",
            prompt="Create and verify a local canary file.",
        )
        proof = self.root / "proof.txt"
        proof.write_text("verified\n", encoding="utf-8")
        code, output = self.run_cli(
            [
                "--contract-id",
                contract["contract_id"],
                "verify-requirement",
                "--requirement-id",
                contract["requirements"][0]["id"],
                "--evidence",
                f"file:{proof}",
            ]
        )
        self.assertEqual(code, 0)
        payload = json.loads(output)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["command"], "verify-requirement")
        self.assertNotIn(str(proof), output)
        self.assertNotIn("evidence_records", output)
        self.assertEqual(len(output.splitlines()), 1)

    def test_task_consent_cli_issues_evaluates_and_registers_without_minting_in_adapter(self) -> None:
        scope = self.task_scope()
        contract = self.kernel.start(
            harness="codex", session_id="consent-cli",
            prompt=f"Approve task consent logical-cli scope {task_scope_sha256(scope)}.",
        )
        scope_path = self.root / "scope.json"
        scope_path.write_text(json.dumps(scope), encoding="utf-8")
        code, output = self.run_cli(
            [
                "--contract-id", contract["contract_id"], "issue-task-consent",
                "--logical-task-id", "logical-cli", "--scope-file", str(scope_path),
                "--approved-by", "Drew",
                "--evidence", f"prompt_hash:{contract['prompt_hash']}",
            ]
        )
        self.assertEqual(code, 0)
        grant = json.loads(output)
        self.assertEqual(grant["state"], "active")

        code, output = self.run_cli(
            [
                "evaluate-task-consent", "--grant-id", grant["grant_id"],
                "--logical-task-id", "logical-cli", "--scope-file", str(scope_path),
                "--expected-revision", "0", "--requested-action-class", "local_verification",
            ]
        )
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(output)["allowed"])

        attempt_path = self.root / "attempt.json"
        project = self.project_root()
        attempt_path.write_text(
            json.dumps(
                {
                    "control_plane_task_id": "control-cli",
                    "worker_runtime_id": "worker-cli",
                    "attempt_number": 1,
                    "worker_generation": 1,
                    "chat_or_context_generation": 0,
                    "role": "bounded_evidence",
                    "model": "gpt-5.6-luna",
                    "effort": "medium",
                    "worktree_path": str(project),
                    "branch": self._git(project, "branch", "--show-current"),
                    "base_commit": self._git(project, "rev-parse", "HEAD"),
                    "base_tree": self._git(project, "rev-parse", "HEAD^{tree}"),
                }
            ),
            encoding="utf-8",
        )
        continuation = self.kernel.start(
            harness="codex",
            session_id="consent-cli",
            turn_id="consent-cli-continuation",
            prompt=(
                f"Continue task consent logical-cli scope {task_scope_sha256(scope)} "
                f"grant {grant['grant_id']} revision {grant['revision']} "
                f"nonce {grant['grant_nonce']}."
            ),
        )
        code, output = self.run_cli(
            [
                "register-task-attempt", "--grant-id", grant["grant_id"],
                "--logical-task-id", "logical-cli", "--scope-file", str(scope_path),
                "--expected-grant-revision", "0", "--attempt-file", str(attempt_path),
                "--continuation-contract-id", continuation["contract_id"],
            ]
        )
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output)["state"], "registered")

        widened = self.task_scope()
        widened["owned_paths_relative_to_project"].append("src/agent_completion/store.py")
        scope_path.write_text(json.dumps(widened), encoding="utf-8")
        code, output = self.run_cli(
            [
                "evaluate-task-consent", "--grant-id", grant["grant_id"],
                "--logical-task-id", "logical-cli", "--scope-file", str(scope_path),
                "--expected-revision", "1",
            ]
        )
        self.assertEqual(code, 2)
        self.assertFalse(json.loads(output)["allowed"])

    def test_task_consent_expiry_command_persists_expired_state(self) -> None:
        scope = self.task_scope()
        contract = self.kernel.start(
            harness="codex", session_id="consent-expiry-cli",
            prompt=(
                "Approve task consent logical-expiry-cli scope "
                f"{task_scope_sha256(scope)}."
            ),
        )
        expires_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        with (
            patch.object(self.kernel, "_future_expiry", return_value=expires_at),
            patch("agent_completion.kernel.utc_now", return_value=expires_at),
        ):
            grant = self.kernel.issue_task_consent_grant(
                "codex", "consent-expiry-cli", logical_task_id="logical-expiry-cli",
                scope=scope, approved_by="Drew",
                evidence=f"prompt_hash:{contract['prompt_hash']}",
                expires_at="fixture-expired",
            )
        code, output = self.run_cli(
            [
                "expire-task-consent", "--grant-id", grant["grant_id"],
                "--expected-revision", "0",
            ]
        )
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output)["state"], "expired")


if __name__ == "__main__":
    unittest.main()
