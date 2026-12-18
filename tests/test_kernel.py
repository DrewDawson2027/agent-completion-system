from __future__ import annotations

import json
import hashlib
import os
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from agent_completion import archive_repair
from agent_completion.archive_repair import (
    RepairBlocked,
    RepairPlanStale,
    RepairReadbackFailed,
    RepairUnreconciled,
)
from agent_completion.kernel import (
    ActionRetryVerificationRequest,
    CompletionKernel,
    STATUS_LABELS,
    VerifiedActionRetryObservation,
    _reported_status,
)
from agent_completion.models import (
    CONTRACT_STATES,
    load_task_pack,
    task_scope_sha256,
    validate_contract,
)
from agent_completion import models as models_module
from agent_completion import store as store_module
from agent_completion.store import ContractStore
from agent_completion.store import ConcurrentContractUpdate, UnresolvedArchive
from agent_completion.util import safe_id, sha256_text


COMPLETE_REPORT = """Completion status: success
Requested outcomes:
- Implement and verify the runtime.
Verified:
- Implementation and live verification.
Unresolved:
- None.
Evidence:
- tests/output.txt
Remaining risk:
- None recorded.
"""


class FixtureRetryVerifier:
    verifier_id = "fixture.retry-verifier"
    source_id = "fixture.provider-readback"

    def __init__(self) -> None:
        self.calls: list[ActionRetryVerificationRequest] = []
        self.overrides: dict[str, object] = {}
        self.error: Exception | None = None

    def verify_action_retry(
        self, request: ActionRetryVerificationRequest
    ) -> VerifiedActionRetryObservation:
        self.calls.append(request)
        if self.error is not None:
            raise self.error
        conclusion = (
            "effect_did_not_occur"
            if request.basis == "independently_confirmed_non_occurrence"
            else "provider_will_deduplicate"
        )
        values: dict[str, object] = {
            **asdict(request),
            "verifier_id": self.verifier_id,
            "source_id": self.source_id,
            "observed_at": datetime.now(timezone.utc).isoformat(),
            "conclusion": conclusion,
            "readback_sha256": sha256_text(
                json.dumps(
                    {
                        "source_id": self.source_id,
                        "request": asdict(request),
                        "conclusion": conclusion,
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                )
            ),
        }
        values.update(self.overrides)
        return VerifiedActionRetryObservation(**values)


class CompletionKernelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.env = patch.dict(os.environ, {"AGENT_COMPLETION_TEST_MODE": "1"})
        self.env.start()
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.store = ContractStore(self.root)
        self.retry_verifier = FixtureRetryVerifier()
        self.kernel = CompletionKernel(
            self.store, mode="hybrid", retry_verifier=self.retry_verifier
        )

    def tearDown(self) -> None:
        self.env.stop()
        self.temp.cleanup()

    def start_high_risk(self, session: str = "session-secret") -> dict:
        return self.kernel.start(
            harness="codex",
            session_id=session,
            turn_id="turn-secret",
            prompt="Implement and fully verify the agent runtime security hook.",
            task_class="agent_runtime",
            risk_tier="high",
            non_trivial=True,
        )

    def task_scope(self, **overrides: object) -> dict:
        scope = {
            "phase": "standing-consent",
            "goal": "Implement and verify the bounded local change",
            "canonical_project_identity": str(self.project_root()),
            "owned_paths_relative_to_project": ["src/agent_completion/kernel.py"],
            "read_only_paths_relative_to_project": ["README.md"],
            "prohibited_paths": ["runtime/live"],
            "acceptance_criteria": ["Focused and full tests pass"],
            "checks": ["python3 -m pytest -q"],
            "approval_boundaries": ["No external or destructive effects"],
            "evidence_required": ["Committed source and test receipt"],
            "stop_conditions": ["Stop on scope ambiguity"],
            "allowed_local_action_classes": [
                "local_edit",
                "local_inspection",
                "local_verification",
                "local_worker_dispatch",
            ],
            "explicit_zero_gated_effects": True,
        }
        scope.update(overrides)
        return scope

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
        self._git(project, "config", "user.name", "Kernel Tests")
        self._git(project, "config", "user.email", "kernel-tests@example.invalid")
        (project / "src/agent_completion").mkdir(parents=True)
        (project / "runtime").mkdir()
        (project / "README.md").write_text("fixture\n", encoding="utf-8")
        (project / "src/agent_completion/kernel.py").write_text("# fixture\n", encoding="utf-8")
        (project / "src/agent_completion/store.py").write_text("# fixture\n", encoding="utf-8")
        self._git(project, "add", ".")
        self._git(project, "commit", "-q", "-m", "fixture")
        return project.resolve()

    def local_promisor_fixture(self, project: Path) -> tuple[str, bytes]:
        remote_source = self.root / "promisor-source"
        remote_source.mkdir()
        self._git(remote_source, "init", "-q", "-b", "main")
        self._git(remote_source, "config", "user.name", "Kernel Tests")
        self._git(
            remote_source,
            "config",
            "user.email",
            "kernel-tests@example.invalid",
        )
        payload = b"absent object available only from the local promisor fixture\n"
        (remote_source / "absent.txt").write_bytes(payload)
        self._git(remote_source, "add", "absent.txt")
        self._git(remote_source, "commit", "-q", "-m", "promisor fixture")
        object_id = self._git(remote_source, "rev-parse", "HEAD:absent.txt")
        remote = self.root / "promisor.git"
        subprocess.run(
            ["/usr/bin/git", "clone", "-q", "--bare", str(remote_source), str(remote)],
            check=True,
        )
        self._git(project, "remote", "add", "origin", str(remote))
        return object_id, payload

    def assert_git_object_absent(self, project: Path, object_id: str) -> None:
        environment = dict(os.environ)
        environment["GIT_NO_LAZY_FETCH"] = "1"
        result = subprocess.run(
            ["/usr/bin/git", "-C", str(project), "cat-file", "-e", object_id],
            capture_output=True,
            env=environment,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(list((project / ".git/objects/pack").glob("*.promisor")))

    def checkout(self, suffix: str) -> Path:
        cache = getattr(self, "_checkout_cache", {})
        if suffix in cache:
            return cache[suffix]
        project = self.project_root()
        if suffix == "canonical":
            checkout = project
        else:
            checkout = (self.root / f"worktree-{suffix}").resolve()
            self._git(project, "worktree", "add", "-q", "-b", f"test/{suffix}", str(checkout), "HEAD")
        cache[suffix] = checkout
        self._checkout_cache = cache
        return checkout

    def attempt_metadata(
        self,
        suffix: str,
        *,
        attempt_number: int,
        context_generation: int = 0,
        checkout_suffix: str | None = None,
    ) -> dict:
        checkout = self.checkout(checkout_suffix or suffix)
        return {
            "control_plane_task_id": f"control-{suffix}",
            "worker_runtime_id": f"worker-{suffix}",
            "attempt_number": attempt_number,
            "worker_generation": attempt_number,
            "chat_or_context_generation": context_generation,
            "role": "high_risk_implementer",
            "model": "gpt-5.6-sol",
            "effort": "xhigh",
            "worktree_path": str(checkout),
            "branch": self._git(checkout, "branch", "--show-current"),
            "base_commit": self._git(checkout, "rev-parse", "HEAD"),
            "base_tree": self._git(checkout, "rev-parse", "HEAD^{tree}"),
        }

    def continuation_prompt_text(
        self, grant: dict, logical_task_id: str, scope: dict
    ) -> str:
        return (
            f"Continue task consent {logical_task_id} scope {task_scope_sha256(scope)} "
            f"grant {grant['grant_id']} revision {grant['revision']} "
            f"nonce {grant.get('grant_nonce', '0' * 32)}."
        )

    def consent_prompt(
        self,
        session: str,
        logical_task_id: str,
        scope: dict,
        *,
        continuation: bool = False,
        grant: dict | None = None,
    ) -> dict:
        verb = "Continue" if continuation else "Approve"
        if continuation:
            if grant is None:
                with sqlite3.connect(self.store.database_path) as connection:
                    row = connection.execute(
                        "SELECT payload_json FROM task_consent_grants "
                        "WHERE logical_task_id = ? AND state = 'active'",
                        (logical_task_id,),
                    ).fetchone()
                if row is None:
                    raise AssertionError("continuation fixture requires an active grant")
                grant = json.loads(row[0])
            prompt = self.continuation_prompt_text(grant, logical_task_id, scope)
        else:
            prompt = (
                f"{verb} task consent {logical_task_id} scope "
                f"{task_scope_sha256(scope)}."
            )
        return self.kernel.start(
            harness="codex",
            session_id=session,
            turn_id=f"{verb.lower()}-{logical_task_id}",
            prompt=prompt,
        )

    def issue_consent(self, session: str, logical_task_id: str, scope: dict) -> dict:
        contract = self.consent_prompt(session, logical_task_id, scope)
        return self.kernel.issue_task_consent_grant(
            "codex",
            session,
            logical_task_id=logical_task_id,
            scope=scope,
            approved_by="Drew",
            evidence=f"prompt_hash:{contract['prompt_hash']}",
        )

    def register_consent_attempt(
        self,
        session: str,
        grant: dict,
        logical_task_id: str,
        scope: dict,
        attempt: dict,
    ) -> dict:
        continuation = self.consent_prompt(
            session, logical_task_id, scope, continuation=True, grant=grant
        )
        return self.kernel.register_task_attempt(
            grant_id=grant["grant_id"],
            logical_task_id=logical_task_id,
            scope=scope,
            expected_grant_revision=grant["revision"],
            attempt=attempt,
            continuation_contract_id=continuation["contract_id"],
        )

    def downgrade_task_authority_to_schema_v1(
        self, grant: dict, attempt: dict
    ) -> tuple[dict, dict]:
        """Build a complete pre-v2 fixture, including its legacy continuation."""
        legacy_grant = dict(self.kernel.task_grant_status(grant["grant_id"]))
        for field in (
            "git_base_policy",
            "git_base_policy_id",
            "git_base_policy_sha256",
            "grant_nonce",
            "issued_sequence",
            "origin_approval_evidence_sha256",
        ):
            legacy_grant.pop(field)
        legacy_grant["schema_version"] = 1
        legacy_attempt = dict(attempt)
        for field in (
            "git_base_policy_id",
            "git_base_policy_sha256",
            "checkout_verification_sha256",
            "grant_revision_at_registration",
            "continuation_issued_sequence",
            "continuation_binding_sha256",
        ):
            legacy_attempt.pop(field)
        legacy_attempt["schema_version"] = 1
        encoded_grant = json.dumps(
            legacy_grant, sort_keys=True, separators=(",", ":")
        )
        encoded_attempt = json.dumps(
            legacy_attempt, sort_keys=True, separators=(",", ":")
        )
        with sqlite3.connect(self.store.database_path) as connection:
            continuation_text = connection.execute(
                "SELECT payload_json FROM active_contracts WHERE contract_id = ?",
                (attempt["continuation_contract_id"],),
            ).fetchone()[0]
            continuation = json.loads(continuation_text)
            continuation["task_consent_continuation_intent"] = {
                "logical_task_id": grant["logical_task_id"],
                "scope_sha256": grant["scope_sha256"],
            }
            connection.execute(
                """UPDATE task_consent_grants
                   SET schema_version = 1, authority_sha256 = ?, payload_json = ?,
                       grant_nonce = NULL, issued_sequence = NULL
                   WHERE grant_id = ?""",
                (sha256_text(encoded_grant), encoded_grant, grant["grant_id"]),
            )
            connection.execute(
                """UPDATE task_attempts
                   SET schema_version = 1, authority_sha256 = ?, payload_json = ?,
                       continuation_contract_id = NULL,
                       continuation_issued_sequence = NULL
                   WHERE attempt_id = ?""",
                (
                    sha256_text(encoded_attempt),
                    encoded_attempt,
                    attempt["attempt_id"],
                ),
            )
            connection.execute(
                "UPDATE active_contracts SET payload_json = ? WHERE contract_id = ?",
                (
                    json.dumps(continuation, sort_keys=True),
                    attempt["continuation_contract_id"],
                ),
            )
            connection.execute(
                "DELETE FROM task_authority_sequence WHERE authority_id IN (?, ?)",
                (grant["grant_id"], attempt["continuation_contract_id"]),
            )
        return legacy_grant, legacy_attempt

    def downgrade_task_authority_to_schema_v2(
        self, grant: dict, attempt: dict
    ) -> tuple[dict, dict]:
        """Build the policy-v1/task-authority-v2 format used by prior releases."""
        legacy_policy = dict(grant["git_base_policy"])
        for field in (
            "object_directory_sha256",
            "object_directory_identity_sha256",
            "object_store_config_sha256",
            "object_store_topology_sha256",
            "reject_object_environment",
            "reject_object_alternates",
            "reject_promisor_objects",
            "require_bound_worktree_topology",
        ):
            legacy_policy.pop(field)
        legacy_policy["schema_version"] = 1
        legacy_policy_sha256 = models_module.git_base_policy_sha256(legacy_policy)
        legacy_grant = dict(self.kernel.task_grant_status(grant["grant_id"]))
        for field in (
            "grant_nonce",
            "issued_sequence",
            "origin_approval_evidence_sha256",
        ):
            legacy_grant.pop(field)
        legacy_grant.update(
            {
                "schema_version": 2,
                "git_base_policy": legacy_policy,
                "git_base_policy_id": f"P{legacy_policy_sha256[:16]}",
                "git_base_policy_sha256": legacy_policy_sha256,
            }
        )
        legacy_attempt = dict(attempt)
        for field in (
            "grant_revision_at_registration",
            "continuation_issued_sequence",
            "continuation_binding_sha256",
        ):
            legacy_attempt.pop(field)
        legacy_attempt.update(
            {
                "schema_version": 2,
                "git_base_policy_id": legacy_grant["git_base_policy_id"],
                "git_base_policy_sha256": legacy_policy_sha256,
            }
        )
        legacy_attempt["checkout_verification_sha256"] = (
            models_module.persisted_task_attempt_checkout_verification_sha256(
                legacy_grant["canonical_scope"],
                legacy_policy,
                policy_id=legacy_grant["git_base_policy_id"],
                expected_policy_sha256=legacy_policy_sha256,
                attempt=legacy_attempt,
                require_live_policy=False,
                allow_legacy_policy=True,
            )
        )
        encoded_grant = json.dumps(
            legacy_grant, sort_keys=True, separators=(",", ":")
        )
        encoded_attempt = json.dumps(
            legacy_attempt, sort_keys=True, separators=(",", ":")
        )
        with sqlite3.connect(self.store.database_path) as connection:
            continuation_text = connection.execute(
                "SELECT payload_json FROM active_contracts WHERE contract_id = ?",
                (attempt["continuation_contract_id"],),
            ).fetchone()[0]
            continuation = json.loads(continuation_text)
            continuation["task_consent_continuation_intent"] = {
                "logical_task_id": grant["logical_task_id"],
                "scope_sha256": grant["scope_sha256"],
            }
            connection.execute(
                """UPDATE task_consent_grants
                   SET schema_version = 2, authority_sha256 = ?, payload_json = ?,
                       grant_nonce = NULL, issued_sequence = NULL
                   WHERE grant_id = ?""",
                (sha256_text(encoded_grant), encoded_grant, grant["grant_id"]),
            )
            connection.execute(
                """UPDATE task_attempts
                   SET schema_version = 2, authority_sha256 = ?, payload_json = ?,
                       continuation_contract_id = NULL,
                       continuation_issued_sequence = NULL
                   WHERE attempt_id = ?""",
                (
                    sha256_text(encoded_attempt),
                    encoded_attempt,
                    attempt["attempt_id"],
                ),
            )
            connection.execute(
                "UPDATE active_contracts SET payload_json = ? WHERE contract_id = ?",
                (
                    json.dumps(continuation, sort_keys=True),
                    attempt["continuation_contract_id"],
                ),
            )
            connection.execute(
                "DELETE FROM task_authority_sequence WHERE authority_id IN (?, ?)",
                (grant["grant_id"], attempt["continuation_contract_id"]),
            )
        return legacy_grant, legacy_attempt

    def claim_and_record_action(
        self,
        session: str,
        action_type: str,
        input_hash: str,
        result_hash: str,
        *,
        success: bool,
        outcome: str | None = None,
        invocation_id: str = "tool-use-1",
    ) -> dict:
        binding = self.kernel.claim_action_execution(
            "codex", session, action_type, input_hash, invocation_id
        )
        return self.kernel.record_action_execution(
            "codex",
            session,
            action_type,
            input_hash,
            result_hash,
            success,
            outcome=outcome,
            transaction_id=binding["transaction_id"],
            lease_id=binding["lease_id"],
            execution_token=invocation_id,
        )

    def verify_everything(self, session: str, contract: dict) -> None:
        for requirement in contract["requirements"]:
            self.kernel.verify_requirement("codex", session, requirement["id"], "tests/requirements.txt")
        for gate in contract["gates"]:
            self.pass_gate(session, gate["id"], f"tests/{gate['id']}.txt")
        self.kernel.set_terminal("codex", session, "success")

    def pass_gate(self, session: str, gate_id: str, evidence: str) -> None:
        if gate_id == "independent_review":
            self.kernel.record_independent_review(
                "codex", session, reviewer_id="subagent:fresh-reviewer", verdict="passed", evidence=evidence
            )
        else:
            self.kernel.verify_gate("codex", session, gate_id, evidence)

    def test_session_and_turn_ids_are_hashed(self) -> None:
        contract = self.start_high_risk()
        path = self.store.contract_path("codex", "session-secret")
        serialized = path.read_text(encoding="utf-8")
        self.assertNotIn("session-secret", serialized)
        self.assertNotIn("turn-secret", serialized)
        self.assertNotEqual(contract["session_id_hash"], "session-secret")

    def test_plain_status_labels_round_trip_to_one_terminal_state(self) -> None:
        self.assertEqual(len(set(STATUS_LABELS.values())), len(STATUS_LABELS))
        for state, label in STATUS_LABELS.items():
            with self.subTest(state=state):
                self.assertEqual(_reported_status(f"Status: {label}\n"), state)

    def test_repeated_turn_id_still_gets_unique_contract_history_id(self) -> None:
        first = self.kernel.start(harness="claude", session_id="same", turn_id="same-turn", prompt="Do A")
        second = self.kernel.start(harness="claude", session_id="same", turn_id="same-turn", prompt="Do B")
        self.assertNotEqual(first["contract_id"], second["contract_id"])

    def test_secret_like_prompt_content_is_redacted(self) -> None:
        fake_key = "".join(("abc123", "456789"))
        contract = self.kernel.start(
            harness="codex",
            session_id="s",
            prompt=f"Fix login password: hunter-example api_key={fake_key} for user@example.com",
            task_class="agent_runtime",
            risk_tier="high",
            non_trivial=True,
        )
        payload = json.dumps(contract)
        self.assertNotIn("hunter-example", payload)
        self.assertNotIn(fake_key, payload)
        self.assertNotIn("user@example.com", payload)
        self.assertIn("[REDACTED]", payload)

    def test_github_style_token_is_redacted(self) -> None:
        contract = self.kernel.start(
            harness="codex", session_id="github-secret",
            prompt="Use github_pat_EXAMPLE0123456789ABCDEFGHIJ for the audit",
        )
        self.assertNotIn("github_pat_EXAMPLE", json.dumps(contract))

    def test_production_gate_rejects_unverifiable_text_evidence(self) -> None:
        contract = self.start_high_risk("evidence")
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("AGENT_COMPLETION_TEST_MODE", None)
            production = CompletionKernel(self.store, mode="strict")
            with self.assertRaises(ValueError):
                production.verify_requirement(
                    "codex", "evidence", contract["requirements"][0]["id"], "I say it passed"
                )

    def test_source_gate_rejects_unreachable_url_string_as_proof(self) -> None:
        self.kernel.start(harness="codex", session_id="source-url", prompt="Research the claim", task_class="research")
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("AGENT_COMPLETION_TEST_MODE", None)
            with self.assertRaises(ValueError):
                self.kernel.verify_gate(
                    "codex", "source-url", "source_coverage", "url:https://does-not-exist.invalid/proof"
                )

    def test_false_success_is_rejected_when_requirement_missing(self) -> None:
        contract = self.start_high_risk("missing")
        for gate in contract["gates"]:
            self.pass_gate("missing", gate["id"], "evidence")
        self.kernel.set_terminal("codex", "missing", "success")
        decision = self.kernel.finalize("codex", "missing", COMPLETE_REPORT)
        self.assertFalse(decision.allowed)
        self.assertTrue(decision.missing_requirements)

    def test_missing_contract_is_fail_closed(self) -> None:
        decision = self.kernel.finalize("codex", "never-started", COMPLETE_REPORT)
        self.assertFalse(decision.allowed)
        self.assertTrue(decision.enforced)

    def test_allowed_finalization_is_idempotent_for_the_exact_turn(self) -> None:
        contract = self.kernel.start(
            harness="codex", session_id="replayed-stop", turn_id="turn-1", prompt="Complete the task"
        )
        for requirement in contract["requirements"]:
            self.kernel.set_requirement_state(
                "codex", "replayed-stop", requirement["id"], "blocked", "fixture:blocker"
            )
        self.kernel.set_terminal("codex", "replayed-stop", "blocked", "fixture:blocker")
        report = self.kernel.render_report("codex", "replayed-stop")
        self.assertTrue(self.kernel.finalize("codex", "replayed-stop", report).allowed)

        replay = self.kernel.finalize(
            "codex", "replayed-stop", report, turn_id="turn-1"
        )
        self.assertTrue(replay.allowed)
        self.assertEqual(replay.reason, "finalization already allowed for this turn")

        wrong_turn = self.kernel.finalize(
            "codex", "replayed-stop", report, turn_id="turn-2"
        )
        self.assertFalse(wrong_turn.allowed)
        self.assertEqual(wrong_turn.reason, "no active completion contract; fail-closed")

        hash_alias = self.kernel.finalize(
            "codex", "replayed-stop", report, turn_id=f"hash:{safe_id('turn-1', 'turn')}"
        )
        self.assertFalse(hash_alias.allowed)

        contradictory_claims = (
            "Everything is done and fully complete.",
            "The task is complete.",
            "The fix is done.",
            "I finished the requested work.",
            "I implemented the whole request.",
            "Done — the hook is fixed.",
            "The implementation is complete; nothing else is needed.",
        )
        for claim in contradictory_claims:
            with self.subTest(claim=claim):
                contradictory = self.kernel.finalize(
                    "codex", "replayed-stop", f"Completion status: blocked\n{claim}", turn_id="turn-1"
                )
                self.assertFalse(contradictory.allowed)
                self.assertEqual(
                    contradictory.reason,
                    "replayed final response must declare and preserve the allowed terminal state",
                )

        qualified_non_success = (
            "The implementation is complete, but the required soak remains blocked.",
            "I fixed the replay path; overall completion is still blocked.",
            "Diagnostics finished. Approval is still pending.",
        )
        for message in qualified_non_success:
            with self.subTest(message=message):
                replay = self.kernel.finalize(
                    "codex", "replayed-stop", f"Completion status: blocked\n{message}", turn_id="turn-1"
                )
                self.assertTrue(replay.allowed)

        prose_only = self.kernel.finalize(
            "codex", "replayed-stop", "The required soak remains blocked.", turn_id="turn-1"
        )
        self.assertTrue(prose_only.allowed)
        self.assertEqual(prose_only.reason, "finalization already allowed for this turn")

        duplicate_status = self.kernel.finalize(
            "codex",
            "replayed-stop",
            "Completion status: blocked\nCompletion status: success\nThe required soak remains blocked.",
            turn_id="turn-1",
        )
        self.assertFalse(duplicate_status.allowed)
        self.assertEqual(
            duplicate_status.reason,
            "replayed final response must declare and preserve the allowed terminal state",
        )

    def test_newest_archived_contract_for_reused_turn_controls_replay(self) -> None:
        first = self.kernel.start(
            harness="codex", session_id="reused-turn", turn_id="shared-turn", prompt="Complete task one",
            task_class="agent_runtime", risk_tier="high", non_trivial=True,
        )
        for requirement in first["requirements"]:
            self.kernel.set_requirement_state(
                "codex", "reused-turn", requirement["id"], "blocked", "fixture:first-blocker"
            )
        self.kernel.set_terminal("codex", "reused-turn", "blocked", "fixture:first-blocker")
        first_report = self.kernel.render_report("codex", "reused-turn")
        self.assertTrue(self.kernel.finalize("codex", "reused-turn", first_report).allowed)

        self.kernel.start(
            harness="codex", session_id="reused-turn", turn_id="shared-turn", prompt="Complete task two",
            task_class="agent_runtime", risk_tier="high", non_trivial=True,
        )
        self.assertFalse(self.kernel.finalize("codex", "reused-turn", COMPLETE_REPORT).allowed)
        third = self.kernel.start(
            harness="codex", session_id="reused-turn", turn_id="turn-3", prompt="Complete task three",
            task_class="agent_runtime", risk_tier="high", non_trivial=True,
        )
        for requirement in third["requirements"]:
            self.kernel.set_requirement_state(
                "codex", "reused-turn", requirement["id"], "blocked", "fixture:third-blocker"
            )
        self.kernel.set_terminal("codex", "reused-turn", "blocked", "fixture:third-blocker")
        third_report = self.kernel.render_report("codex", "reused-turn")
        self.assertTrue(self.kernel.finalize("codex", "reused-turn", third_report).allowed)

        replay = self.kernel.finalize(
            "codex", "reused-turn", first_report, turn_id="shared-turn"
        )
        self.assertFalse(replay.allowed)
        self.assertEqual(replay.reason, "no active completion contract; fail-closed")

    def test_non_success_state_rejects_contradictory_success_prose(self) -> None:
        contract = self.start_high_risk("contradiction")
        for requirement in contract["requirements"]:
            self.kernel.set_requirement_state("codex", "contradiction", requirement["id"], "blocked", "fixture:blocker")
        self.kernel.set_terminal("codex", "contradiction", "blocked", "fixture:blocker")
        text = self.kernel.render_report("codex", "contradiction") + "\nAll requested work is finished and verified.\n"
        decision = self.kernel.finalize("codex", "contradiction", text)
        self.assertFalse(decision.allowed)

    def test_non_success_state_rejects_unclassified_requirements(self) -> None:
        self.start_high_risk("unclassified")
        self.kernel.set_terminal("codex", "unclassified", "failed", "fixture:failure")
        text = COMPLETE_REPORT.replace("Completion status: success", "Completion status: failed")
        decision = self.kernel.finalize("codex", "unclassified", text)
        self.assertFalse(decision.allowed)

    def test_success_requires_all_hard_gates(self) -> None:
        contract = self.start_high_risk("gate")
        for requirement in contract["requirements"]:
            self.kernel.verify_requirement("codex", "gate", requirement["id"], "evidence")
        self.kernel.set_terminal("codex", "gate", "success")
        decision = self.kernel.finalize("codex", "gate", COMPLETE_REPORT)
        self.assertFalse(decision.allowed)
        self.assertIn("independent_review", decision.failed_gates)

    def test_generator_cannot_self_approve_independent_review(self) -> None:
        self.start_high_risk("self-review")
        with self.assertRaises(ValueError):
            self.kernel.record_independent_review(
                "codex", "self-review", reviewer_id="lead", verdict="passed", evidence="self assertion"
            )

    def test_contract_id_resolves_without_raw_session_id(self) -> None:
        contract = self.start_high_risk("raw-session-that-cli-should-not-need")
        located = self.store.load_by_contract_id(contract["contract_id"])
        self.assertIsNotNone(located)
        payload, harness, hashed_session = located
        self.assertEqual(harness, "codex")
        self.assertTrue(hashed_session.startswith("hash:"))
        self.kernel.verify_requirement(harness, hashed_session, payload["requirements"][0]["id"], "fixture")
        self.assertEqual(
            self.store.load_by_contract_id(contract["contract_id"])[0]["requirements"][0]["status"], "verified"
        )

    def test_optimistic_revision_rejects_lost_update(self) -> None:
        self.start_high_risk("revision")
        first = self.store.load("codex", "revision")
        second = self.store.load("codex", "revision")
        first["residual_risks"].append("first")
        self.store.save(first, "revision")
        second["residual_risks"].append("second")
        with self.assertRaises(ConcurrentContractUpdate):
            self.store.save(second, "revision")

    def test_multi_domain_prompt_gets_plan_and_runtime_gates(self) -> None:
        contract = self.kernel.start(
            harness="codex", session_id="multi", prompt="Plan and implement this agent runtime change"
        )
        gates = {item["id"] for item in contract["gates"]}
        self.assertIn("plan_traceability", gates)
        self.assertIn("live_runtime_proof", gates)
        self.assertEqual(contract["task_pack"]["task_class"], "agent_runtime")
        self.assertTrue(all(item["acceptance_evidence"] for item in contract["requirements"]))

    def test_aside_inspection_always_requires_external_outcome(self) -> None:
        contract = self.kernel.start(
            harness="aside", session_id="aside-read", prompt="Inspect the current browser page"
        )
        self.assertTrue(contract["external_outcome"]["required"])
        self.assertIn("external_outcome", {gate["id"] for gate in contract["gates"]})

    def test_requirement_receipts_distinguish_completed_from_verified(self) -> None:
        contract = self.kernel.start(harness="codex", session_id="receipt", prompt="Implement the fix")
        requirement_id = contract["requirements"][0]["id"]
        self.kernel.set_requirement_state("codex", "receipt", requirement_id, "completed", "fixture:completed")
        current = self.kernel.status("codex", "receipt")
        receipt = next(item for item in current["receipts"] if item["requirement_id"] == requirement_id)
        self.assertEqual(receipt["state"], "completed")
        self.assertEqual(receipt["verification_status"], "unproven")
        self.kernel.verify_requirement("codex", "receipt", requirement_id, "fixture:verified")
        current = self.kernel.status("codex", "receipt")
        receipt = next(item for item in current["receipts"] if item["requirement_id"] == requirement_id)
        self.assertEqual(receipt["state"], "verified")
        self.assertEqual(receipt["verification_status"], "verified")

    def test_worker_completion_creates_parent_pending_receipt(self) -> None:
        self.kernel.start(harness="codex", session_id="worker-receipt", prompt="Implement the worker task")
        contract = self.kernel.register_worker_completion("codex", "worker-receipt", "worker-one", "reported done")
        self.assertEqual(contract["worker_receipts"][0]["state"], "completed")
        self.assertEqual(contract["worker_receipts"][0]["parent_integration_status"], "pending")

    def test_verified_requirements_survive_unfinished_followup(self) -> None:
        first = self.kernel.start(harness="codex", session_id="carry-verified", prompt="Implement A")
        self.kernel.verify_requirement("codex", "carry-verified", first["requirements"][0]["id"], "fixture:a")
        second = self.kernel.start(harness="codex", session_id="carry-verified", prompt="Also implement B")
        carried = [item for item in second["requirements"] if item.get("carried_from_contract") == first["contract_id"]]
        self.assertEqual(len(carried), 1)
        self.assertEqual(carried[0]["status"], "verified")
        self.assertTrue(carried[0]["evidence_links"])
        carried_evidence = set(carried[0]["evidence_links"])
        self.assertTrue(carried_evidence.issubset({item["id"] for item in second["evidence_records"]}))
        receipt = next(item for item in second["receipts"] if item["requirement_id"] == carried[0]["id"])
        self.assertEqual(receipt["verification_status"], "verified")

    def test_superficial_report_headings_do_not_match_ledger(self) -> None:
        contract = self.start_high_risk("potato")
        self.verify_everything("potato", contract)
        report = (
            "Completion status: success\nRequested outcomes:\n- potato\nVerified:\n- potato\n"
            "Unresolved:\n- None\nEvidence:\n- potato\nRemaining risk:\n- None\n"
        )
        self.assertFalse(self.kernel.finalize("codex", "potato", report).allowed)

    def test_token_stuffed_report_with_wrong_values_is_rejected(self) -> None:
        contract = self.start_high_risk("stuffed")
        self.verify_everything("stuffed", contract)
        current = self.kernel.status("codex", "stuffed")
        requirement_lines = "\n".join(f"- {item['id']}: potato" for item in current["requirements"])
        evidence_ids = sorted({
            evidence_id for item in current["requirements"] + current["gates"]
            for evidence_id in item.get("evidence_links", [])
        })
        evidence_lines = "\n".join(f"- {evidence_id}: potato" for evidence_id in evidence_ids)
        report = (
            f"Completion status: success\nRequested outcomes:\n{requirement_lines}\n"
            f"Verified:\n{requirement_lines}\nUnresolved:\n- None\nEvidence:\n{evidence_lines}\n"
            "Remaining risk:\n- None\n"
        )
        self.assertFalse(self.kernel.finalize("codex", "stuffed", report).allowed)

    def test_loop_controller_detects_no_evidence_delta(self) -> None:
        self.start_high_risk("loop-controller")
        current = None
        for _ in range(4):
            current = self.kernel.advance_loop("codex", "loop-controller", "repeat")
        self.assertEqual(current["terminal_state"], "no_progress")
        self.assertEqual(current["loop"]["state"], "no_progress")

    def test_metrics_report_unknowns_as_null(self) -> None:
        self.start_high_risk("metrics")
        metrics = self.kernel.metrics()
        self.assertEqual(metrics["contracts"], 1)
        self.assertEqual(metrics["active_contracts"], 1)
        self.assertEqual(metrics["archived_contracts"], 0)
        self.assertEqual(metrics["prospective_task_count"], 1)
        self.assertIsNone(metrics["cost_per_verified_success"])
        self.assertIsNone(metrics["drew_completeness_question_rate"])

    def test_prospective_labels_produce_non_fabricated_rates(self) -> None:
        self.kernel.start(harness="codex", session_id="labels", prompt="Implement the task")
        self.kernel.record_prospective_label(
            "codex", "labels", "drew_completeness_question", "fixture:prompt", sample_kind="live",
            occurred=True,
        )
        metrics = self.kernel.metrics()
        self.assertEqual(metrics["prospective_task_count"], 1)
        self.assertEqual(metrics["drew_completeness_question_rate"], 1.0)
        self.assertIsNone(metrics["post_completion_gap_disclosure_rate"])

    def test_negative_label_provides_a_real_rate_denominator(self) -> None:
        self.kernel.start(harness="codex", session_id="negative-label", prompt="Implement the task")
        self.kernel.record_prospective_label(
            "codex", "negative-label", "missed_requirement", "fixture:adjudication",
            sample_kind="live", occurred=False,
        )
        self.assertEqual(self.kernel.metrics()["missed_requirement_rate"], 0.0)

    def test_usage_metrics_require_complete_success_coverage(self) -> None:
        contract = self.kernel.start(harness="codex", session_id="usage", prompt="Complete the task")
        evidence = "fixture:usage"
        for requirement in contract["requirements"]:
            self.kernel.verify_requirement("codex", "usage", requirement["id"], evidence)
        for gate in contract["gates"]:
            self.kernel.verify_gate("codex", "usage", gate["id"], evidence)
        self.kernel.record_usage(
            "codex", "usage", cost_usd=0.25, latency_seconds=10.0,
            input_tokens=100, output_tokens=50, context_peak_tokens=120,
            compaction_count=1, tool_calls=4, retries=2, source="fixture",
        )
        self.kernel.set_terminal("codex", "usage", "success")
        report = self.kernel.render_report("codex", "usage")
        self.assertTrue(self.kernel.finalize("codex", "usage", report).allowed)
        metrics = self.kernel.metrics()
        self.assertEqual(metrics["cost_per_verified_success"], 0.25)
        self.assertEqual(metrics["latency_per_verified_success"], 10.0)
        self.assertEqual(metrics["usage_coverage"]["cost_covered_successes"], 1)
        self.assertEqual(metrics["usage_coverage"]["token_covered_successes"], 1)
        self.assertEqual(metrics["usage_coverage"]["context_covered_successes"], 1)
        self.assertEqual(metrics["measured_context_peak_tokens"], 120)
        self.assertEqual(metrics["measured_totals"]["tool_calls"], 4)
        self.assertEqual(metrics["measured_totals"]["retries"], 2)

    def test_metrics_active_count_uses_active_table_not_archived_payload_status(self) -> None:
        first = self.kernel.start(harness="codex", session_id="metric-session", prompt="Implement A")
        second = self.kernel.start(harness="codex", session_id="metric-session", prompt="Implement B")
        self.assertNotEqual(first["contract_id"], second["contract_id"])
        metrics = self.kernel.metrics()
        self.assertEqual(metrics["contracts"], 2)
        self.assertEqual(metrics["active_contracts"], 1)
        self.assertEqual(metrics["archived_contracts"], 1)

    def test_contract_audit_separates_rejected_terminal_from_archive_candidates(self) -> None:
        self.start_high_risk("audit-rejected")
        self.kernel.set_terminal("codex", "audit-rejected", "success")
        decision = self.kernel.finalize(
            "codex", "audit-rejected", self.kernel.render_report("codex", "audit-rejected")
        )
        self.assertFalse(decision.allowed)
        self.assertIsNone(self.kernel.status("codex", "audit-rejected")["terminal_state"])
        audit = self.kernel.contract_audit()
        self.assertEqual(audit["active_contracts"], 1)
        self.assertEqual(audit["dispositions"], {"corrective_work": 1})
        self.assertEqual(audit["items"][0]["finalization_rejections"], 1)
        self.assertEqual(audit["items"][0]["finalization_allowed"], 0)
        self.assertEqual(audit["items"][0]["disposition"], "corrective_work")

        current = self.kernel.status("codex", "audit-rejected")
        current["terminal_state"] = "success"
        self.store.save(current, "audit-rejected")
        repaired_audit = self.kernel.contract_audit()
        self.assertEqual(repaired_audit["dispositions"], {"needs_repair": 1})

    def test_contract_reconcile_dry_run_never_mutates_state(self) -> None:
        self.start_high_risk("audit-open")
        before = self.store.integrity()["active_contracts"]
        result = self.kernel.contract_reconcile_dry_run()
        after = self.store.integrity()["active_contracts"]
        self.assertEqual(before, after)
        self.assertEqual(result["mode"], "dry_run")
        self.assertEqual(result["proposed_mutations"], [])

    def test_inactive_contract_reconcile_suspends_without_certifying_completion(self) -> None:
        with patch("agent_completion.store.utc_now", return_value="2026-07-15T00:00:00+00:00"):
            contract = self.kernel.start(
                harness="codex",
                session_id="inactive-open",
                prompt="Implement and verify the bounded task",
            )
        now = datetime(2026, 7, 15, 8, tzinfo=timezone.utc)
        dry_run = self.kernel.reconcile_inactive_contracts(
            stale_after_hours=6,
            apply=False,
            now=now,
        )
        self.assertEqual(dry_run["candidate_count"], 1)
        self.assertEqual(dry_run["candidates_by_reason"], {"unfinished_inactive": 1})
        self.assertFalse(dry_run["raw_contract_ids_reported"])
        self.assertNotIn(contract["contract_id"], json.dumps(dry_run))
        self.assertEqual(self.store.integrity()["active_contracts"], 1)

        applied = self.kernel.reconcile_inactive_contracts(
            stale_after_hours=6,
            apply=True,
            plan_hash=dry_run["plan_hash"],
            now=now,
        )
        self.assertTrue(applied["mutated"])
        self.assertEqual(self.store.integrity()["active_contracts"], 0)
        archived = self.store.list_archived_contracts()
        self.assertEqual(len(archived), 1)
        self.assertEqual(archived[0]["status"], "suspended")
        self.assertEqual(archived[0]["lifecycle_resolution"], "unfinished_inactive")
        self.assertFalse(archived[0]["completion_certified"])
        self.assertIsNone(archived[0]["terminal_state"])
        self.assertEqual(self.kernel.metrics()["verified_successes"], 0)

    def test_inactive_reconcile_preserves_recent_and_pending_external_work(self) -> None:
        with patch("agent_completion.store.utc_now", return_value="2026-07-15T04:00:00+00:00"):
            self.kernel.start(
                harness="codex",
                session_id="recent",
                prompt="Implement and verify the recent task",
            )
        with patch("agent_completion.store.utc_now", return_value="2026-07-15T00:00:00+00:00"):
            pending = self.kernel.start(
                harness="codex",
                session_id="pending-action",
                prompt="Send the approved external update",
            )
            pending["action_transactions"] = [{"status": "authorized_pending_execution"}]
            self.store.save(pending, "pending-action")
        dry_run = self.kernel.reconcile_inactive_contracts(
            stale_after_hours=6,
            apply=False,
            now=datetime(2026, 7, 15, 8, tzinfo=timezone.utc),
        )
        result = self.kernel.reconcile_inactive_contracts(
            stale_after_hours=6,
            apply=True,
            plan_hash=dry_run["plan_hash"],
            now=datetime(2026, 7, 15, 8, tzinfo=timezone.utc),
        )
        self.assertEqual(result["candidate_count"], 0)
        self.assertEqual(result["protected_pending_external"], 1)
        self.assertEqual(self.store.integrity()["active_contracts"], 2)

    def start_at(self, session_id: str, recorded_at: str, prompt: str = "Implement and verify the bounded task"):
        with patch("agent_completion.store.utc_now", return_value=recorded_at):
            return self.kernel.start(harness="codex", session_id=session_id, prompt=prompt)

    def test_inactive_reconcile_window_boundary_is_inclusive_at_exactly_six_hours(self) -> None:
        now = datetime(2026, 7, 15, 6, tzinfo=timezone.utc)
        self.start_at("exactly-six", "2026-07-15T00:00:00+00:00")
        self.start_at("just-under-six", "2026-07-15T00:00:01+00:00")
        result = self.kernel.reconcile_inactive_contracts(
            stale_after_hours=6, apply=False, now=now
        )
        self.assertEqual(result["candidate_count"], 1)
        self.assertEqual(result["max_candidate_age_hours"], 6.0)

    def test_inactive_reconcile_reports_max_candidate_age_without_contract_identity(self) -> None:
        now = datetime(2026, 7, 15, 12, tzinfo=timezone.utc)
        contract = self.start_at("oldest", "2026-07-14T12:00:00+00:00")
        self.start_at("middle", "2026-07-15T00:00:00+00:00")
        self.start_at("newest", "2026-07-15T05:00:00+00:00")
        result = self.kernel.reconcile_inactive_contracts(
            stale_after_hours=6, apply=False, now=now
        )
        self.assertEqual(result["candidate_count"], 3)
        self.assertEqual(result["max_candidate_age_hours"], 24.0)
        self.assertNotIn(contract["contract_id"], json.dumps(result))
        self.assertNotIn(contract["session_id_hash"], json.dumps(result))

    def test_max_candidate_age_ignores_protected_pending_external_work(self) -> None:
        now = datetime(2026, 7, 15, 12, tzinfo=timezone.utc)
        pending = self.start_at("ancient-pending", "2026-07-01T00:00:00+00:00", "Send the approved external update")
        pending["action_transactions"] = [{"status": "authorized_pending_execution"}]
        self.store.save(pending, "ancient-pending")
        self.start_at("ordinary-stale", "2026-07-15T05:00:00+00:00")
        result = self.kernel.reconcile_inactive_contracts(
            stale_after_hours=6, apply=False, now=now
        )
        self.assertEqual(result["candidate_count"], 1)
        self.assertEqual(result["protected_pending_external"], 1)
        # The pending-external contract is 348 h old and would dominate the gauge
        # if eligibility were re-derived instead of taken from the reconciler.
        self.assertEqual(result["max_candidate_age_hours"], 7.0)

    def test_no_candidates_reports_null_max_candidate_age(self) -> None:
        self.start_at("fresh", "2026-07-15T05:00:00+00:00")
        result = self.kernel.reconcile_inactive_contracts(
            stale_after_hours=6, apply=False, now=datetime(2026, 7, 15, 6, tzinfo=timezone.utc)
        )
        self.assertEqual(result["candidate_count"], 0)
        self.assertIsNone(result["max_candidate_age_hours"])

    def test_eligible_count_at_the_gate_boundary_excludes_protected_work(self) -> None:
        now = datetime(2026, 7, 15, 12, tzinfo=timezone.utc)
        for index in range(10):
            self.start_at(f"stale-{index}", "2026-07-15T00:00:00+00:00")
        pending = self.start_at("pending", "2026-07-15T00:00:00+00:00", "Send the approved external update")
        pending["action_transactions"] = [{"status": "authorized_pending_execution"}]
        self.store.save(pending, "pending")
        at_limit = self.kernel.reconcile_inactive_contracts(
            stale_after_hours=6, apply=False, now=now
        )
        self.assertEqual(at_limit["candidate_count"], 10)
        self.assertEqual(at_limit["protected_pending_external"], 1)

        self.start_at("stale-10", "2026-07-15T00:00:00+00:00")
        over_limit = self.kernel.reconcile_inactive_contracts(
            stale_after_hours=6, apply=False, now=now
        )
        self.assertEqual(over_limit["candidate_count"], 11)
        self.assertEqual(over_limit["protected_pending_external"], 1)

    def test_inactive_uncertified_terminal_is_archived_without_verified_success(self) -> None:
        with patch("agent_completion.store.utc_now", return_value="2026-07-15T00:00:00+00:00"):
            contract = self.kernel.start(
                harness="codex",
                session_id="uncertified-terminal",
                prompt="Implement and verify the bounded task",
            )
            contract["terminal_state"] = "success"
            self.store.save(contract, "uncertified-terminal")
        dry_run = self.kernel.reconcile_inactive_contracts(
            stale_after_hours=6,
            apply=False,
            now=datetime(2026, 7, 15, 8, tzinfo=timezone.utc),
        )
        result = self.kernel.reconcile_inactive_contracts(
            stale_after_hours=6,
            apply=True,
            plan_hash=dry_run["plan_hash"],
            now=datetime(2026, 7, 15, 8, tzinfo=timezone.utc),
        )
        self.assertEqual(result["candidates_by_reason"], {"uncertified_terminal_inactive": 1})
        archived = self.store.list_archived_contracts()[0]
        self.assertEqual(archived["terminal_state"], "success")
        self.assertFalse(archived["completion_certified"])
        self.assertEqual(self.kernel.metrics()["verified_successes"], 0)

    def test_inactive_reconcile_skips_same_second_concurrent_revision(self) -> None:
        timestamp = "2026-07-15T00:00:00+00:00"
        with patch("agent_completion.store.utc_now", return_value=timestamp):
            self.kernel.start(
                harness="codex",
                session_id="concurrent",
                prompt="Implement and verify the bounded task",
            )
        original_load = self.store.load
        changed = False

        def load_after_concurrent_write(harness: str, session_id: str):
            nonlocal changed
            contract = original_load(harness, session_id)
            if contract is not None and not changed:
                changed = True
                contract["checkpoint"] = {"summary": "concurrent update"}
                with patch("agent_completion.store.utc_now", return_value=timestamp):
                    self.store.save(contract, session_id)
                return original_load(harness, session_id)
            return contract

        plan_hash = self.kernel.reconcile_inactive_contracts(
            stale_after_hours=6,
            apply=False,
            now=datetime(2026, 7, 15, 8, tzinfo=timezone.utc),
        )["plan_hash"]
        with patch.object(self.store, "load", side_effect=load_after_concurrent_write):
            result = self.kernel.reconcile_inactive_contracts(
                stale_after_hours=6,
                apply=True,
                plan_hash=plan_hash,
                now=datetime(2026, 7, 15, 8, tzinfo=timezone.utc),
            )
        self.assertEqual(result["candidate_count"], 1)
        self.assertEqual(result["suspended"], 0)
        self.assertEqual(result["skipped_changed"], 1)
        self.assertEqual(self.store.integrity()["active_contracts"], 1)

    def test_inactive_reconcile_apply_requires_current_plan_hash(self) -> None:
        with patch("agent_completion.store.utc_now", return_value="2026-07-15T00:00:00+00:00"):
            self.kernel.start(
                harness="codex",
                session_id="hashed-plan",
                prompt="Implement and verify the bounded task",
            )
        now = datetime(2026, 7, 15, 8, tzinfo=timezone.utc)
        dry_run = self.kernel.reconcile_inactive_contracts(
            stale_after_hours=6,
            apply=False,
            now=now,
        )
        self.assertRegex(dry_run["plan_hash"], r"^[a-f0-9]{64}$")
        with self.assertRaisesRegex(ValueError, "exact plan hash"):
            self.kernel.reconcile_inactive_contracts(
                stale_after_hours=6,
                apply=True,
                plan_hash="0" * 64,
                now=now,
            )
        self.assertEqual(self.store.integrity()["active_contracts"], 1)

    def test_rejected_terminal_repair_is_targeted_and_deterministic(self) -> None:
        self.start_high_risk("repair-terminal")
        self.kernel.set_terminal("codex", "repair-terminal", "success")
        self.assertFalse(
            self.kernel.finalize(
                "codex", "repair-terminal", self.kernel.render_report("codex", "repair-terminal")
            ).allowed
        )
        current = self.kernel.status("codex", "repair-terminal")
        current["terminal_state"] = "success"
        self.store.save(current, "repair-terminal")
        dry_run = self.kernel.repair_rejected_terminal_states()
        self.assertEqual(dry_run["candidate_count"], 1)
        self.assertEqual(self.kernel.status("codex", "repair-terminal")["terminal_state"], "success")
        applied = self.kernel.repair_rejected_terminal_states(apply=True)
        self.assertTrue(applied["mutated"])
        self.assertIsNone(self.kernel.status("codex", "repair-terminal")["terminal_state"])

    def test_verified_contract_can_close(self) -> None:
        contract = self.start_high_risk("verified")
        self.verify_everything("verified", contract)
        decision = self.kernel.finalize("codex", "verified", self.kernel.render_report("codex", "verified"))
        self.assertTrue(decision.allowed)
        self.assertIsNone(self.kernel.status("codex", "verified"))
        self.assertTrue(any(self.store.history_dir.glob("*.json")))

    def test_final_report_hash_tracks_only_the_accepted_retry(self) -> None:
        self.kernel.start(harness="codex", session_id="report-retry", prompt="Implement the task")
        self.kernel.set_terminal("codex", "report-retry", "success")
        first_report = self.kernel.render_report("codex", "report-retry")
        self.assertFalse(self.kernel.finalize("codex", "report-retry", first_report).allowed)
        current = self.kernel.status("codex", "report-retry")
        final_gate = next(item for item in current["gates"] if item["id"] == "final_report")
        self.assertEqual(final_gate["status"], "unproven")
        for requirement in current["requirements"]:
            self.kernel.verify_requirement("codex", "report-retry", requirement["id"], "fixture:verified")
        current = self.kernel.status("codex", "report-retry")
        for gate in current["gates"]:
            if gate["id"] != "final_report":
                self.pass_gate("report-retry", gate["id"], "fixture:gate")
        self.kernel.set_terminal("codex", "report-retry", "success")
        second_report = self.kernel.render_report("codex", "report-retry")
        self.assertNotEqual(first_report, second_report)
        self.assertTrue(self.kernel.finalize("codex", "report-retry", second_report).allowed)
        archived = json.loads(next(self.store.history_dir.glob("*.json")).read_text(encoding="utf-8"))
        gate = next(item for item in archived["gates"] if item["id"] == "final_report")
        records = {item["id"]: item for item in archived["evidence_records"]}
        self.assertEqual(len(gate["evidence_links"]), 1)
        self.assertEqual(
            records[gate["evidence_links"][0]]["evidence"],
            f"internal:final-report-sha256:{hashlib.sha256(second_report.encode()).hexdigest()}",
        )

    def test_failed_quality_dimension_cannot_be_averaged_away(self) -> None:
        contract = self.start_high_risk("quality")
        self.verify_everything("quality", contract)
        self.kernel.set_quality("codex", "quality", "correctness", 79, 80, "review.json")
        self.kernel.set_quality("codex", "quality", "usability", 100, 80, "review.json")
        decision = self.kernel.finalize("codex", "quality", self.kernel.render_report("codex", "quality"))
        self.assertFalse(decision.allowed)
        self.assertIn("quality:correctness", decision.failed_gates)

    def test_explicit_user_removal_is_not_silent_deletion(self) -> None:
        contract = self.kernel.start(
            harness="codex", session_id="removed", prompt="Remove requirement R001",
            task_class="agent_runtime", risk_tier="high", non_trivial=True,
        )
        first = contract["requirements"][0]["id"]
        self.kernel.set_requirement_state(
            "codex", "removed", first, "explicitly_removed_by_drew", f"prompt_hash:{contract['prompt_hash']}"
        )
        for requirement in contract["requirements"][1:]:
            self.kernel.verify_requirement("codex", "removed", requirement["id"], "fixture:remaining")
        current = self.kernel.status("codex", "removed")
        for gate in current["gates"]:
            self.pass_gate("removed", gate["id"], "evidence")
        self.kernel.set_terminal("codex", "removed", "success")
        decision = self.kernel.finalize("codex", "removed", self.kernel.render_report("codex", "removed"))
        self.assertTrue(decision.allowed)

    def test_honest_blocked_terminal_requires_evidence_and_report(self) -> None:
        contract = self.start_high_risk("blocked")
        for requirement in contract["requirements"]:
            self.kernel.set_requirement_state("codex", "blocked", requirement["id"], "blocked", "connector auth unavailable")
        self.kernel.set_terminal("codex", "blocked", "blocked", "connector auth unavailable")
        text = self.kernel.render_report("codex", "blocked")
        decision = self.kernel.finalize("codex", "blocked", text)
        self.assertTrue(decision.allowed)
        self.assertEqual(self.kernel.metrics()["verified_successes"], 0)

    def test_shadow_mode_records_but_does_not_block(self) -> None:
        shadow = CompletionKernel(self.store, mode="shadow")
        shadow.start(
            harness="codex",
            session_id="shadow",
            prompt="Implement the runtime",
            task_class="agent_runtime",
            risk_tier="high",
            non_trivial=True,
        )
        decision = shadow.finalize("codex", "shadow", "Done")
        self.assertTrue(decision.allowed)
        self.assertFalse(decision.enforced)

    def test_report_is_generated_from_ledger(self) -> None:
        contract = self.start_high_risk("report")
        self.kernel.verify_requirement("codex", "report", contract["requirements"][0]["id"], "tests/a.txt")
        report = self.kernel.render_report("codex", "report")
        self.assertIn("Status: Still working", report)
        self.assertIn("Overview:", report)
        self.assertIn("What remains:", report)
        self.assertIn("Next step:", report)
        self.assertNotIn("Evidence:", report)
        self.assertNotIn("file:/", report)
        self.assertNotRegex(report, r"\b(?:R\d{3}|E\d{4})\b")

        internal = self.kernel.render_internal_report("codex", "report")
        self.assertIn("Completion status: active", internal)
        self.assertIn("Requested outcomes:", internal)
        self.assertIn("Evidence:", internal)
        self.assertRegex(internal, r"\bR\d{3}\b")

    def test_blocked_report_explains_the_situation_without_internal_metadata(self) -> None:
        contract = self.start_high_risk("plain-blocked")
        for requirement in contract["requirements"]:
            self.kernel.set_requirement_state(
                "codex", "plain-blocked", requirement["id"], "blocked", "fixture:blocker"
            )
        self.kernel.checkpoint(
            "codex", "plain-blocked",
            summary="The browser permission needed for the final check is unavailable.",
            evidence=["fixture:blocker"],
        )
        self.kernel.set_terminal("codex", "plain-blocked", "blocked", "fixture:blocker")
        report = self.kernel.render_report("codex", "plain-blocked")
        self.assertIn("Status: Blocked", report)
        self.assertIn("The browser permission needed for the final check is unavailable.", report)
        self.assertIn("This is blocked", report)
        self.assertNotIn("Evidence:", report)
        self.assertNotIn("file:/", report)
        self.assertNotRegex(report, r"\b(?:R\d{3}|E\d{4})\b")

    def test_amendment_preserves_previous_intent(self) -> None:
        first = self.kernel.start(harness="codex", session_id="amend", prompt="Implement secure MFA")
        requirement_id = first["requirements"][0]["id"]
        old = first["requirements"][0]["normalized_intent"]
        new_intent = "New scoped intent"
        contract = self.kernel.start(
            harness="codex", session_id="amend", turn_id="approval",
            prompt=f"Amend requirement {requirement_id} intent {hashlib.sha256(new_intent.encode()).hexdigest()}",
        )
        amended = self.kernel.amend_requirement(
            "codex", "amend", requirement_id, new_intent, "User clarified scope", "Drew",
            f"prompt_hash:{contract['prompt_hash']}",
        )
        amended_requirement = next(item for item in amended["requirements"] if item["id"] == requirement_id)
        amendment = amended_requirement["amendments"][0]
        self.assertEqual(amendment["previous_intent"], old)
        self.assertEqual(amendment["approved_by"], "Drew")

    def test_unauthorized_requirement_removal_and_weakening_are_rejected(self) -> None:
        contract = self.kernel.start(harness="codex", session_id="no-remove", prompt="Implement secure MFA")
        requirement_id = contract["requirements"][0]["id"]
        with self.assertRaises(ValueError):
            self.kernel.set_requirement_state(
                "codex", "no-remove", requirement_id, "explicitly_removed_by_drew",
                f"prompt_hash:{contract['prompt_hash']}",
            )
        with self.assertRaises(ValueError):
            self.kernel.amend_requirement(
                "codex", "no-remove", requirement_id, "Write a note", "weaken", "Not Drew",
                f"prompt_hash:{contract['prompt_hash']}",
            )
        with self.assertRaises(ValueError):
            self.kernel.amend_requirement(
                "codex", "no-remove", requirement_id, "Write a note", "weaken", "Drew",
                f"prompt_hash:{contract['prompt_hash']}",
            )

    def test_failed_quality_threshold_survives_followup(self) -> None:
        self.kernel.start(harness="codex", session_id="quality-carry", prompt="Implement the feature")
        self.kernel.set_quality("codex", "quality-carry", "correctness", 10, 80, "fixture:failed")
        carried = self.kernel.start(
            harness="codex", session_id="quality-carry", turn_id="followup", prompt="Also document it"
        )
        measurement = carried["quality"]["correctness"]
        self.assertEqual(measurement["threshold"], 80)
        self.assertEqual(measurement["status"], "unproven")

    def test_test_only_evidence_is_rejected_after_test_mode_ends(self) -> None:
        contract = self.kernel.start(harness="codex", session_id="test-evidence", prompt="Implement it")
        self.kernel.verify_requirement(
            "codex", "test-evidence", contract["requirements"][0]["id"], "fixture:only"
        )
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("AGENT_COMPLETION_TEST_MODE", None)
            production = CompletionKernel(self.store, mode="strict")
            decision = production.readiness("codex", "test-evidence")
        self.assertFalse(decision.allowed)
        self.assertTrue(any("test-only evidence" in item for item in decision.report_missing))

    def test_file_evidence_must_remain_fresh_at_finalization(self) -> None:
        contract = self.start_high_risk("freshness")
        proof = self.root / "proof.txt"
        proof.write_text("passed\n", encoding="utf-8")
        evidence = f"file:{proof}"
        for requirement in contract["requirements"]:
            self.kernel.verify_requirement("codex", "freshness", requirement["id"], evidence)
        for gate in contract["gates"]:
            self.pass_gate("freshness", gate["id"], evidence)
        self.kernel.set_terminal("codex", "freshness", "success")
        proof.write_text("changed\n", encoding="utf-8")
        decision = self.kernel.finalize(
            "codex", "freshness", self.kernel.render_report("codex", "freshness")
        )
        self.assertFalse(decision.allowed)
        self.assertIsNone(self.kernel.status("codex", "freshness")["terminal_state"])

    def test_fresh_reverification_supersedes_stale_evidence_without_deleting_history(self) -> None:
        contract = self.start_high_risk("fresh-reverification")
        evidence = Path(self.temp.name) / "evidence.txt"
        evidence.write_text("first", encoding="utf-8")
        requirement_id = contract["requirements"][0]["id"]
        self.kernel.verify_requirement(
            "codex", "fresh-reverification", requirement_id, f"file:{evidence}"
        )
        evidence.write_text("second", encoding="utf-8")
        self.kernel.verify_requirement(
            "codex", "fresh-reverification", requirement_id, f"file:{evidence}"
        )
        current = self.kernel.status("codex", "fresh-reverification")
        records = [
            item for item in current["evidence_records"]
            if item["kind"] == "requirement" and item["target_id"] == requirement_id
        ]
        self.assertEqual(len(records), 2)
        self.assertEqual(records[1]["supersedes"], [records[0]["id"]])
        self.assertEqual(self.kernel._evidence_freshness_errors(current), [])

    def test_unrelated_evidence_does_not_hide_an_older_stale_artifact(self) -> None:
        contract = self.start_high_risk("unrelated-evidence")
        first = Path(self.temp.name) / "first.txt"
        second = Path(self.temp.name) / "second.txt"
        first.write_text("first", encoding="utf-8")
        second.write_text("second", encoding="utf-8")
        requirement_id = contract["requirements"][0]["id"]
        self.kernel.verify_requirement(
            "codex", "unrelated-evidence", requirement_id, f"file:{first}"
        )
        self.kernel.verify_requirement(
            "codex", "unrelated-evidence", requirement_id, f"file:{second}"
        )
        first.write_text("changed", encoding="utf-8")
        errors = self.kernel._evidence_freshness_errors(
            self.kernel.status("codex", "unrelated-evidence")
        )
        self.assertTrue(any("artifact hash changed" in error for error in errors))

    def test_followup_remaps_supersession_edges_without_self_or_dangling_ids(self) -> None:
        contract = self.kernel.start(
            harness="codex", session_id="supersession-followup", prompt="Implement the feature",
            risk_tier="low",
        )
        evidence = Path(self.temp.name) / "followup.txt"
        evidence.write_text("first", encoding="utf-8")
        self.kernel.verify_gate(
            "codex", "supersession-followup", "task_verification", f"file:{evidence}"
        )
        requirement_id = contract["requirements"][0]["id"]
        self.kernel.verify_requirement(
            "codex", "supersession-followup", requirement_id, f"file:{evidence}"
        )
        evidence.write_text("second", encoding="utf-8")
        self.kernel.verify_requirement(
            "codex", "supersession-followup", requirement_id, f"file:{evidence}"
        )
        carried = self.kernel.start(
            harness="codex", session_id="supersession-followup", turn_id="next",
            prompt="Report the current status", risk_tier="low",
        )
        records = [
            item for item in carried["evidence_records"]
            if item["kind"] == "requirement" and item["target_id"] == requirement_id
        ]
        self.assertEqual(len(records), 2)
        self.assertEqual(records[1]["supersedes"], [records[0]["id"]])
        self.assertNotIn(records[1]["id"], records[1]["supersedes"])
        self.assertEqual(validate_contract(carried), [])
        evidence.write_text("stale latest", encoding="utf-8")
        self.assertTrue(self.kernel._evidence_freshness_errors(carried))

    def test_contract_validation_rejects_invalid_supersession_graph(self) -> None:
        contract = self.kernel.start(
            harness="codex", session_id="invalid-supersession", prompt="Inspect status",
            risk_tier="low",
        )
        evidence = Path(self.temp.name) / "invalid.txt"
        evidence.write_text("proof", encoding="utf-8")
        self.kernel.verify_requirement(
            "codex", "invalid-supersession", contract["requirements"][0]["id"], f"file:{evidence}"
        )
        current = self.kernel.status("codex", "invalid-supersession")
        record = current["evidence_records"][0]
        record["supersedes"] = [record["id"], "E9999"]
        errors = validate_contract(current)
        self.assertTrue(any("cannot supersede itself" in error for error in errors))
        self.assertTrue(any("dangling superseded evidence" in error for error in errors))

    def test_legacy_cross_source_supersession_cannot_hide_stale_evidence(self) -> None:
        contract = self.start_high_risk("legacy-cross-source")
        first = Path(self.temp.name) / "legacy-first.txt"
        second = Path(self.temp.name) / "legacy-second.txt"
        first.write_text("first", encoding="utf-8")
        second.write_text("second", encoding="utf-8")
        requirement_id = contract["requirements"][0]["id"]
        self.kernel.verify_requirement(
            "codex", "legacy-cross-source", requirement_id, f"file:{first}"
        )
        self.kernel.verify_requirement(
            "codex", "legacy-cross-source", requirement_id, f"file:{second}"
        )
        current = self.kernel.status("codex", "legacy-cross-source")
        records = [item for item in current["evidence_records"] if item["kind"] == "requirement"]
        records[1]["supersedes"] = [records[0]["id"]]
        first.write_text("changed", encoding="utf-8")
        self.assertTrue(any(
            "invalid evidence supersession relation" in error for error in validate_contract(current)
        ))
        self.assertTrue(any(
            "artifact hash changed" in error
            for error in self.kernel._evidence_freshness_errors(current)
        ))

    def test_external_outcome_requires_a_transaction(self) -> None:
        self.kernel.start(
            harness="codex", session_id="zero-tx", prompt="Send the email",
            task_class="external_action", risk_tier="high", non_trivial=True,
        )
        with self.assertRaises(ValueError):
            self.kernel.verify_gate("codex", "zero-tx", "external_outcome", "fixture:no-transaction")

    def test_external_outcome_requires_transaction_even_when_agent_class_wins(self) -> None:
        self.kernel.start(
            harness="codex", session_id="agent-send", prompt="Use the Codex agent to send the email",
            risk_tier="high", non_trivial=True,
        )
        with self.assertRaises(ValueError):
            self.kernel.verify_gate("codex", "agent-send", "external_outcome", "fixture:no-transaction")

    def test_action_supersession_requires_identical_recomputed_logical_effect(self) -> None:
        session = "distinct-action-effects"
        self.kernel.start(
            harness="codex",
            session_id=session,
            prompt="Send the same message to Alice and Bob and verify both deliveries",
            task_class="external_action",
        )
        payload_hash = sha256_text("same-message")
        alice = self.kernel.begin_action_transaction(
            "codex",
            session,
            action_type="external_message",
            channel="email",
            active_identity="sender@example.test",
            target="alice@example.test",
            payload_hash=payload_hash,
            expected_readback_hash=sha256_text("alice-delivered"),
        )
        bob = self.kernel.begin_action_transaction(
            "codex",
            session,
            action_type="external_message",
            channel="email",
            active_identity="sender@example.test",
            target="bob@example.test",
            payload_hash=payload_hash,
            expected_readback_hash=sha256_text("bob-delivered"),
        )
        self.assertNotEqual(
            alice["logical_effect_sha256"], bob["logical_effect_sha256"]
        )

        approval = self.kernel.start(
            harness="codex",
            session_id=session,
            turn_id="approve-bob",
            prompt=f"Approve action {bob['transaction_id']} payload {payload_hash}",
        )
        self.kernel.authorize_action(
            "codex",
            session,
            "external_message",
            "Drew",
            f"prompt_hash:{approval['prompt_hash']}",
            payload_hash,
        )
        after_approval = self.kernel.status("codex", session)
        alice_after_approval = next(
            item
            for item in after_approval["action_transactions"]
            if item["transaction_id"] == alice["transaction_id"]
        )
        self.assertEqual(
            alice_after_approval["status"], "identity_asserted_previewed"
        )
        self.assertNotIn("superseded_by_transaction_id", alice_after_approval)

        binding = self.kernel.claim_action_execution(
            "codex",
            session,
            "external_message",
            payload_hash,
            "bob-send-invocation",
            transaction_id=bob["transaction_id"],
        )
        self.kernel.record_action_execution(
            "codex",
            session,
            "external_message",
            payload_hash,
            sha256_text("bob-provider-result"),
            True,
            transaction_id=binding["transaction_id"],
            lease_id=binding["lease_id"],
            execution_token="bob-send-invocation",
        )
        bob_receipt = self.root / "bob-delivered.txt"
        bob_receipt.write_text("bob-delivered", encoding="utf-8")
        self.kernel.record_action_readback(
            "codex",
            session,
            bob["transaction_id"],
            bob["expected_readback_hash"],
            f"file:{bob_receipt}",
        )

        current = self.kernel.status("codex", session)
        transactions = {
            item["transaction_id"]: item
            for item in current["action_transactions"]
        }
        self.assertEqual(transactions[bob["transaction_id"]]["status"], "verified")
        self.assertEqual(
            transactions[alice["transaction_id"]]["status"],
            "identity_asserted_previewed",
        )
        self.assertEqual(current["external_outcome"]["status"], "unproven")
        self.assertEqual(validate_contract(current), [])
        with self.assertRaisesRegex(ValueError, "verified readback"):
            self.kernel.verify_gate(
                "codex", session, "external_outcome", f"file:{bob_receipt}"
            )
        strict_kernel = CompletionKernel(self.store, mode="strict")
        self.assertFalse(strict_kernel.finalize("codex", session, COMPLETE_REPORT).allowed)

    def test_action_supersession_isolated_by_every_logical_effect_dimension(self) -> None:
        baseline = {
            "action_type": "external_message",
            "channel": "email_provider_a",
            "active_identity": "sender-a@example.test",
            "target": "recipient-a@example.test",
            "payload_hash": "1" * 64,
            "expected_readback_hash": "2" * 64,
            "logical_task_id": "logical-task-a",
            "idempotency_contract": "provider_enforced_exact_key",
            "idempotency_key": "provider-key-a",
        }
        cases = {
            "action_type": {"action_type": "calendar_create"},
            "channel_provider": {"channel": "email_provider_b"},
            "active_identity": {"active_identity": "sender-b@example.test"},
            "target": {"target": "recipient-b@example.test"},
            "payload": {"payload_hash": "3" * 64},
            "expected_readback": {"expected_readback_hash": "4" * 64},
            "logical_task": {"logical_task_id": "logical-task-b"},
            "idempotency_contract": {
                "idempotency_contract": None,
                "idempotency_key": None,
            },
            "idempotency_key": {"idempotency_key": "provider-key-b"},
        }
        for index, (name, overrides) in enumerate(cases.items()):
            with self.subTest(effect_dimension=name):
                session = f"effect-dimension-{index}"
                self.kernel.start(
                    harness="codex",
                    session_id=session,
                    prompt="Perform both distinct external actions",
                    task_class="external_action",
                )
                variant = self.kernel.begin_action_transaction(
                    "codex", session, **{**baseline, **overrides}
                )
                approved = self.kernel.begin_action_transaction(
                    "codex", session, **baseline
                )
                self.assertNotEqual(
                    variant["logical_effect_sha256"],
                    approved["logical_effect_sha256"],
                )
                approval = self.kernel.start(
                    harness="codex",
                    session_id=session,
                    turn_id=f"approve-{name}",
                    prompt=(
                        f"Approve action {approved['transaction_id']} "
                        f"payload {baseline['payload_hash']}"
                    ),
                )
                self.kernel.authorize_action(
                    "codex",
                    session,
                    str(baseline["action_type"]),
                    "Drew",
                    f"prompt_hash:{approval['prompt_hash']}",
                    str(baseline["payload_hash"]),
                )
                current = self.kernel.status("codex", session)
                transactions = {
                    item["transaction_id"]: item
                    for item in current["action_transactions"]
                }
                self.assertEqual(
                    transactions[variant["transaction_id"]]["status"],
                    "identity_asserted_previewed",
                )
                self.assertEqual(
                    transactions[approved["transaction_id"]]["status"],
                    "authorized",
                )
                self.assertEqual(validate_contract(current), [])

    def test_identical_action_replacement_requires_verified_readback_and_rejects_tamper(self) -> None:
        session = "identical-effect-replacement"
        self.kernel.start(
            harness="codex",
            session_id=session,
            prompt="Send the exact message once",
            task_class="external_action",
        )
        expected_receipt = self.root / "identical-effect-readback.txt"
        expected_receipt.write_text("identical-effect-delivered", encoding="utf-8")
        expected_hash = hashlib.sha256(expected_receipt.read_bytes()).hexdigest()
        action = {
            "action_type": "external_message",
            "channel": "email",
            "active_identity": "sender@example.test",
            "target": "recipient@example.test",
            "payload_hash": "5" * 64,
            "expected_readback_hash": expected_hash,
            "logical_task_id": "logical-identical-send",
            "idempotency_contract": "provider_enforced_exact_key",
            "idempotency_key": "identical-provider-key",
        }
        original = self.kernel.begin_action_transaction("codex", session, **action)
        replacement = self.kernel.begin_action_transaction("codex", session, **action)
        approval = self.kernel.start(
            harness="codex",
            session_id=session,
            turn_id="approve-identical-replacement",
            prompt=(
                f"Approve action {replacement['transaction_id']} "
                f"payload {action['payload_hash']}"
            ),
        )
        self.kernel.authorize_action(
            "codex",
            session,
            str(action["action_type"]),
            "Drew",
            f"prompt_hash:{approval['prompt_hash']}",
            str(action["payload_hash"]),
        )

        pending = self.kernel.status("codex", session)
        pending_by_id = {
            item["transaction_id"]: item for item in pending["action_transactions"]
        }
        self.assertEqual(
            pending_by_id[original["transaction_id"]]["status"], "superseded"
        )
        self.assertEqual(
            pending_by_id[original["transaction_id"]][
                "superseded_by_transaction_id"
            ],
            replacement["transaction_id"],
        )
        self.assertEqual(
            set(models_module.unresolved_action_transaction_ids(pending)),
            {original["transaction_id"], replacement["transaction_id"]},
        )
        self.assertEqual(pending["external_outcome"]["status"], "unproven")
        self.assertEqual(validate_contract(pending), [])
        with self.assertRaisesRegex(ValueError, "verified readback"):
            self.kernel.verify_gate(
                "codex", session, "external_outcome", f"file:{expected_receipt}"
            )

        missing_replacement = json.loads(json.dumps(pending))
        missing_replacement["action_transactions"][0][
            "superseded_by_transaction_id"
        ] = "A" + "f" * 16
        self.assertTrue(
            any(
                "invalid replacement link" in error
                for error in validate_contract(missing_replacement)
            )
        )
        tampered_digest = json.loads(json.dumps(pending))
        tampered_digest["action_transactions"][0]["logical_effect_sha256"] = "0" * 64
        self.assertTrue(
            any(
                "logical effect changed or digest mismatched" in error
                for error in validate_contract(tampered_digest)
            )
        )
        unclassified_effect_field = json.loads(json.dumps(pending))
        unclassified_effect_field["action_transactions"][0][
            "provider_account"
        ] = "silently-ignored-provider-account"
        self.assertTrue(
            any(
                "unclassified action transaction fields" in error
                for error in validate_contract(unclassified_effect_field)
            )
        )
        changed_replacement = json.loads(json.dumps(pending))
        changed_replacement["action_transactions"][1]["target_hash"] = "f" * 64
        changed_replacement["action_transactions"][1]["logical_effect_sha256"] = (
            models_module.action_logical_effect_sha256(
                changed_replacement["action_transactions"][1]
            )
        )
        self.assertTrue(
            any(
                "identical logical effect" in error
                for error in validate_contract(changed_replacement)
            )
        )
        replacement_cycle = json.loads(json.dumps(pending))
        replacement_cycle["action_transactions"][1]["status"] = "superseded"
        replacement_cycle["action_transactions"][1][
            "superseded_by_transaction_id"
        ] = original["transaction_id"]
        self.assertEqual(
            set(models_module.unresolved_action_transaction_ids(replacement_cycle)),
            {original["transaction_id"], replacement["transaction_id"]},
        )

        binding = self.kernel.claim_action_execution(
            "codex",
            session,
            str(action["action_type"]),
            str(action["payload_hash"]),
            "identical-replacement-invocation",
            transaction_id=replacement["transaction_id"],
        )
        self.kernel.record_action_execution(
            "codex",
            session,
            str(action["action_type"]),
            str(action["payload_hash"]),
            "6" * 64,
            True,
            transaction_id=binding["transaction_id"],
            lease_id=binding["lease_id"],
            execution_token="identical-replacement-invocation",
        )
        self.kernel.record_action_readback(
            "codex",
            session,
            replacement["transaction_id"],
            expected_hash,
            f"file:{expected_receipt}",
        )
        verified = self.kernel.status("codex", session)
        self.assertEqual(models_module.unresolved_action_transaction_ids(verified), [])
        self.assertEqual(verified["external_outcome"]["status"], "passed")
        self.assertEqual(validate_contract(verified), [])

        with self.assertRaisesRegex(ValueError, "current identity-asserted preview"):
            self.kernel.authorize_action(
                "codex",
                session,
                str(action["action_type"]),
                "Drew",
                f"prompt_hash:{approval['prompt_hash']}",
                str(action["payload_hash"]),
            )
        replayed = self.kernel.status("codex", session)
        self.assertEqual(len(replayed["authorizations"]), 1)
        self.assertEqual(models_module.unresolved_action_transaction_ids(replayed), [])

    def test_concurrent_identical_action_approval_has_one_durable_winner(self) -> None:
        session = "concurrent-identical-action-approval"
        self.kernel.start(
            harness="codex",
            session_id=session,
            prompt="Send the exact message once",
            task_class="external_action",
        )
        action = {
            "action_type": "external_message",
            "channel": "email",
            "active_identity": "sender@example.test",
            "target": "recipient@example.test",
            "payload_hash": "7" * 64,
            "expected_readback_hash": "8" * 64,
        }
        original = self.kernel.begin_action_transaction("codex", session, **action)
        replacement = self.kernel.begin_action_transaction("codex", session, **action)
        approval = self.kernel.start(
            harness="codex",
            session_id=session,
            turn_id="approve-concurrent-identical",
            prompt=(
                f"Approve action {replacement['transaction_id']} "
                f"payload {action['payload_hash']}"
            ),
        )
        real_load = self.store.load
        barrier = threading.Barrier(2)

        def racing_load(harness: str, session_id: str) -> dict | None:
            contract = real_load(harness, session_id)
            barrier.wait()
            return contract

        results: list[dict] = []
        failures: list[Exception] = []
        with (
            patch.object(self.store, "load", side_effect=racing_load),
            ThreadPoolExecutor(max_workers=2) as executor,
        ):
            futures = [
                executor.submit(
                    self.kernel.authorize_action,
                    "codex",
                    session,
                    str(action["action_type"]),
                    "Drew",
                    f"prompt_hash:{approval['prompt_hash']}",
                    str(action["payload_hash"]),
                )
                for _ in range(2)
            ]
            for future in futures:
                try:
                    results.append(future.result())
                except Exception as exc:  # pragma: no branch - loser is asserted
                    failures.append(exc)

        self.assertEqual(len(results), 1)
        self.assertEqual(len(failures), 1)
        self.assertIsInstance(failures[0], ConcurrentContractUpdate)
        current = self.kernel.status("codex", session)
        current_by_id = {
            item["transaction_id"]: item for item in current["action_transactions"]
        }
        self.assertEqual(len(current["authorizations"]), 1)
        self.assertEqual(
            current_by_id[original["transaction_id"]]["status"], "superseded"
        )
        self.assertEqual(
            current_by_id[replacement["transaction_id"]]["status"], "authorized"
        )
        self.assertEqual(validate_contract(current), [])

    def test_natural_external_action_families_all_require_transactions(self) -> None:
        prompts = (
            "Email the report to Bob",
            "Reply to the customer",
            "Forward this message to the team",
            "Message Alice with the update",
            "Submit the form",
            "Launch the website",
            "Ship the app",
            "Roll this out to production",
            "Take the site live",
            "Push the branch to GitHub",
        )
        for index, prompt in enumerate(prompts):
            with self.subTest(prompt=prompt):
                contract = self.kernel.start(
                    harness="codex", session_id=f"natural-external-{index}", prompt=prompt,
                )
                self.assertTrue(contract["external_outcome"]["required"])
                self.assertTrue(contract["external_outcome"]["transaction_required"])

    def test_negated_only_external_actions_do_not_require_transactions(self) -> None:
        for index, prompt in enumerate((
            "Draft an email, but do not send it.",
            "Prepare the message. Do not send it.",
            "Review the deployment plan; do not deploy.",
            "Explain how to publish without publishing anything.",
            "Do not delete the file.",
        )):
            with self.subTest(prompt=prompt):
                contract = self.kernel.start(
                    harness="codex", session_id=f"negated-external-{index}", prompt=prompt,
                )
                self.assertFalse(contract["external_outcome"]["required"])
                self.assertFalse(contract["external_outcome"]["transaction_required"])

    def test_action_transaction_dynamically_requires_external_readback_gate(self) -> None:
        contract = self.kernel.start(
            harness="codex", session_id="dynamic-external-gate", prompt="Prepare the local draft"
        )
        self.assertFalse(contract["external_outcome"]["required"])
        payload_hash = "a" * 64
        self.kernel.begin_action_transaction(
            "codex", "dynamic-external-gate", action_type="external_message",
            channel="email", active_identity="drew@example.test", target="recipient@example.test",
            payload_hash=payload_hash, expected_readback_hash="b" * 64,
        )
        updated = self.kernel.status("codex", "dynamic-external-gate")
        self.assertTrue(updated["external_outcome"]["required"])
        self.assertTrue(updated["external_outcome"]["transaction_required"])
        gate = next(item for item in updated["gates"] if item["id"] == "external_outcome")
        self.assertTrue(gate["hard"])
        self.assertEqual(gate["status"], "unproven")
        stable_revision = updated["revision"]
        for _ in range(5):
            self.assertEqual(
                self.kernel.status("codex", "dynamic-external-gate")["revision"],
                stable_revision,
            )
        with self.assertRaises(ValueError):
            self.kernel.verify_gate(
                "codex", "dynamic-external-gate", "external_outcome", "fixture:pending-readback"
            )
        updated["external_outcome"]["required"] = False
        updated["external_outcome"]["transaction_required"] = False
        gate["status"] = "passed"
        validation_errors = validate_contract(updated)
        self.assertTrue(any("transaction enforcement" in item for item in validation_errors))
        self.assertTrue(any("pending action transactions" in item for item in validation_errors))
        updated["external_outcome"]["required"] = True
        updated["external_outcome"]["transaction_required"] = True
        updated["external_outcome"]["status"] = "not_applicable"
        gate["status"] = "not_applicable"
        not_applicable_errors = validate_contract(updated)
        self.assertTrue(any("cannot be not_applicable" in item for item in not_applicable_errors))
        self.assertTrue(any("pending action transactions" in item for item in not_applicable_errors))
        tampered_verified = json.loads(json.dumps(updated))
        tampered_verified["external_outcome"]["status"] = "unproven"
        next(g for g in tampered_verified["gates"] if g["id"] == "external_outcome")["status"] = "unproven"
        tampered_verified["action_transactions"][0]["status"] = "verified"
        self.assertTrue(
            any("lacks bound execution/readback proof" in item for item in validate_contract(tampered_verified))
        )
        tampered_superseded = json.loads(json.dumps(tampered_verified))
        tampered_superseded["action_transactions"][0]["status"] = "superseded"
        self.assertTrue(
            any("lacks replacement or resolution proof" in item for item in validate_contract(tampered_superseded))
        )

    def test_action_transaction_rejects_payload_hash_as_expected_readback(self) -> None:
        session_id = "payload-readback-hash-separation"
        self.kernel.start(
            harness="codex",
            session_id=session_id,
            prompt="Create and verify the external draft",
        )
        shared_hash = "a" * 64
        with self.assertRaisesRegex(ValueError, "expected external state"):
            self.kernel.begin_action_transaction(
                "codex",
                session_id,
                action_type="external_draft",
                channel="gmail",
                active_identity="drew@example.test",
                target="recipient@example.test",
                payload_hash=shared_hash,
                expected_readback_hash=shared_hash,
            )
        current = self.kernel.status("codex", session_id)
        self.assertEqual(current["action_transactions"], [])
        self.assertEqual(validate_contract(current), [])

    def test_followup_preserves_every_nonterminal_action_transaction(self) -> None:
        statuses = (
            "identity_asserted_previewed",
            "authorized",
            "authorized_pending_execution",
            "executed_pending_readback",
            "execution_failed",
            "readback_mismatch",
            "receipt_mismatch",
            "expired",
        )
        for index, status in enumerate(statuses):
            session_id = f"carry-action-{index}"
            self.kernel.start(harness="codex", session_id=session_id, prompt="Prepare the local draft")
            self.kernel.begin_action_transaction(
                "codex", session_id, action_type="external_message", channel="email",
                active_identity="drew@example.test", target="recipient@example.test",
                payload_hash=f"{index + 1:064x}", expected_readback_hash="f" * 64,
            )
            current = self.kernel.status("codex", session_id)
            current["action_transactions"][0]["status"] = status
            self.kernel.store.save(current, session_id)
            carried = self.kernel.start(
                harness="codex", session_id=session_id, turn_id="followup", prompt="Continue the local review"
            )
            self.assertEqual(len(carried["action_transactions"]), 1, status)
            carried_transaction = carried["action_transactions"][0]
            expected_status = (
                "identity_asserted_previewed"
                if status == "authorized"
                else status
            )
            self.assertEqual(carried_transaction["status"], expected_status, status)
            self.assertTrue(carried["external_outcome"]["required"])
            self.assertTrue(carried["external_outcome"]["transaction_required"])
            external_gate = next(g for g in carried["gates"] if g["id"] == "external_outcome")
            self.assertEqual(external_gate["status"], "unproven")
            self.assertEqual(validate_contract(carried), [])

    def test_unrelated_local_task_detaches_pending_external_action(self) -> None:
        session_id = "external-to-local-task-boundary"
        first = self.kernel.start(
            harness="codex",
            session_id=session_id,
            turn_id="calendar-turn",
            prompt="Create a calendar event and invite Tiffany",
        )
        self.kernel.begin_action_transaction(
            "codex",
            session_id,
            action_type="calendar_create",
            channel="google_calendar",
            active_identity="drew@example.test",
            target="Tiffany call",
            payload_hash="a" * 64,
            expected_readback_hash="b" * 64,
        )

        local = self.kernel.start(
            harness="codex",
            session_id=session_id,
            turn_id="assessment-turn",
            prompt=(
                "Assess how the call went, give it a letter grade, and make a subfolder "
                "for the notes. Do not email anyone or change the calendar."
            ),
        )

        self.assertEqual(local["carried_requirement_ids"], [])
        self.assertEqual(local["action_transactions"], [])
        self.assertFalse(local["external_outcome"]["required"])
        self.assertFalse(any(gate["id"] == "external_outcome" for gate in local["gates"]))
        self.assertEqual(validate_contract(local), [])
        archived = json.loads(
            (self.kernel.store.history_dir / f"{first['contract_id']}.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(
            archived["detached_at_task_boundary"]["reason"],
            "new unrelated user task",
        )
        self.assertEqual(archived["detached_at_task_boundary"]["pending_action_count"], 1)

    def test_pending_external_task_boundary_adversarial_matrix(self) -> None:
        cases = (
            (
                "Assess the remaining call notes and make a dated subfolder. "
                "Do not email anyone or change the calendar.",
                False,
            ),
            ("Analyze the attached RTF again and write local notes.", False),
            (
                "And create a local summary from the call notes; do not email anyone "
                "or change the calendar.",
                False,
            ),
            ("Change it to 4 PM.", True),
            ("Use my USC account instead.", True),
            ("Make it Friday instead.", True),
            ("Use user@example.com for that invitation.", True),
            ("Do not email anyone; continue creating the calendar invite.", True),
            ("No email is needed. Change the calendar invitation to 4 PM.", True),
            ("Without sending an email, resume the calendar task.", True),
            ("Do not post anywhere; make it Friday instead.", True),
        )
        for index, (prompt, should_carry) in enumerate(cases):
            with self.subTest(prompt=prompt):
                session_id = f"task-boundary-matrix-{index}"
                self.kernel.start(
                    harness="codex",
                    session_id=session_id,
                    turn_id="calendar-turn",
                    prompt="Create a calendar event and invite Tiffany",
                )
                self.kernel.begin_action_transaction(
                    "codex",
                    session_id,
                    action_type="calendar_create",
                    channel="google_calendar",
                    active_identity="drew@example.test",
                    target="Tiffany call",
                    payload_hash=f"{index + 1:064x}",
                    expected_readback_hash="f" * 64,
                )
                next_contract = self.kernel.start(
                    harness="codex",
                    session_id=session_id,
                    turn_id="next-turn",
                    prompt=prompt,
                )
                self.assertEqual(bool(next_contract["action_transactions"]), should_carry)
                self.assertEqual(validate_contract(next_contract), [])

    def test_email_negation_does_not_detach_non_email_message_channels(self) -> None:
        cases = (
            ("slack", "Do not email anyone; continue the Slack message."),
            ("telegram", "Do not email anyone; continue the Telegram message."),
            ("linkedin", "Do not email anyone; continue the LinkedIn message."),
        )
        for index, (channel, prompt) in enumerate(cases):
            with self.subTest(channel=channel):
                session_id = f"non-email-message-channel-{index}"
                self.kernel.start(
                    harness="codex",
                    session_id=session_id,
                    turn_id="message-turn",
                    prompt=f"Send the {channel} message",
                )
                self.kernel.begin_action_transaction(
                    "codex",
                    session_id,
                    action_type="send_message",
                    channel=channel,
                    active_identity="drew@example.test",
                    target="recipient",
                    payload_hash=f"{index + 1:064x}",
                    expected_readback_hash="f" * 64,
                )
                next_contract = self.kernel.start(
                    harness="codex",
                    session_id=session_id,
                    turn_id="next-turn",
                    prompt=prompt,
                )
                self.assertEqual(len(next_contract["action_transactions"]), 1)
                self.assertEqual(validate_contract(next_contract), [])

    def test_uncertain_or_failed_action_requires_evidence_backed_resolution(self) -> None:
        session_id = "resolve-action"
        self.kernel.start(harness="codex", session_id=session_id, prompt="Prepare the local draft")
        transaction = self.kernel.begin_action_transaction(
            "codex", session_id, action_type="external_message", channel="email",
            active_identity="drew@example.test", target="recipient@example.test",
            payload_hash="a" * 64, expected_readback_hash="b" * 64,
        )
        current = self.kernel.status("codex", session_id)
        current["action_transactions"][0]["status"] = "authorized_pending_execution"
        self.kernel.store.save(current, session_id)
        proof = self.root / "confirmed-not-executed.json"
        proof.write_text('{"executed": false}', encoding="utf-8")
        with self.assertRaises(ValueError):
            self.kernel.resolve_action_transaction(
                "codex", session_id, transaction["transaction_id"],
                "abandoned_after_failure", f"file:{proof}",
            )
        resolved = self.kernel.resolve_action_transaction(
            "codex", session_id, transaction["transaction_id"],
            "confirmed_not_executed", f"file:{proof}",
        )
        self.assertEqual(resolved["status"], "superseded")
        self.assertTrue(resolved.get("resolution_evidence_id"))
        self.assertEqual(validate_contract(self.kernel.status("codex", session_id)), [])
        carried = self.kernel.start(
            harness="codex", session_id=session_id, turn_id="after-resolution",
            prompt="Continue the local review",
        )
        self.assertEqual(carried["action_transactions"][0]["status"], "superseded")
        self.assertTrue(carried["action_transactions"][0].get("resolution_evidence_id"))
        self.assertEqual(validate_contract(carried), [])

        failed_session = "resolve-failed-action"
        self.kernel.start(harness="codex", session_id=failed_session, prompt="Prepare the local draft")
        failed = self.kernel.begin_action_transaction(
            "codex", failed_session, action_type="external_message", channel="email",
            active_identity="drew@example.test", target="recipient@example.test",
            payload_hash="c" * 64, expected_readback_hash="d" * 64,
        )
        failed_contract = self.kernel.status("codex", failed_session)
        failed_contract["action_transactions"][0]["status"] = "execution_failed"
        self.kernel.store.save(failed_contract, failed_session)
        with self.assertRaises(ValueError):
            self.kernel.resolve_action_transaction(
                "codex", failed_session, failed["transaction_id"],
                "abandoned_after_failure", f"file:{proof}",
            )
        self.kernel.resolve_action_transaction(
            "codex", failed_session, failed["transaction_id"],
            "confirmed_not_executed", f"file:{proof}",
        )

    def test_legacy_release_evidence_false_positive_can_be_reclassified(self) -> None:
        contract = self.kernel.start(
            harness="codex", session_id="legacy-release-evidence",
            prompt="Refresh the release evidence and commit this",
            risk_tier="low",
        )
        self.assertFalse(contract["external_outcome"]["required"])
        contract["gates"].append({
            "id": "external_outcome", "description": "legacy false positive", "hard": True,
            "status": "unproven", "evidence_links": [],
        })
        contract["external_outcome"] = {
            "required": True, "transaction_required": True, "status": "unproven",
            "evidence_links": [],
        }
        self.kernel.store.save(contract, "legacy-release-evidence")
        evidence = Path(self.temp.name) / "classification.json"
        evidence.write_text("{}", encoding="utf-8")
        updated = self.kernel.reclassify_external_outcome_not_applicable(
            "codex", "legacy-release-evidence", f"file:{evidence}"
        )
        gate = next(item for item in updated["gates"] if item["id"] == "external_outcome")
        self.assertEqual(gate["status"], "not_applicable")
        self.assertFalse(updated["external_outcome"]["required"])
        self.assertFalse(updated["external_outcome"]["transaction_required"])
        self.kernel.verify_requirement(
            "codex", "legacy-release-evidence", updated["requirements"][0]["id"], f"file:{evidence}"
        )
        for gate_id in ("requirements_coverage", "task_verification", "final_report"):
            self.kernel.verify_gate(
                "codex", "legacy-release-evidence", gate_id, f"file:{evidence}"
            )
        self.kernel.set_terminal("codex", "legacy-release-evidence", "success")
        self.assertTrue(self.kernel.readiness("codex", "legacy-release-evidence").allowed)

    def test_real_external_action_cannot_be_reclassified_not_applicable(self) -> None:
        self.kernel.start(
            harness="codex", session_id="real-external", prompt="Send the message now",
        )
        evidence = Path(self.temp.name) / "classification.json"
        evidence.write_text("{}", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.kernel.reclassify_external_outcome_not_applicable(
                "codex", "real-external", f"file:{evidence}"
            )

    def test_corrected_non_release_false_positive_can_be_reclassified(self) -> None:
        prompt = (
            "Create work/live-host-canary/result.txt containing exactly A_PLUS_HOOK_CANARY_OK "
            "followed by a newline. Read the file back and verify the exact content."
        )
        contract = self.kernel.start(harness="codex", session_id="local-path-false-positive", prompt=prompt)
        self.assertEqual(contract["task_class"], "general")
        contract["task_class"] = "external_action"
        contract["task_pack"] = load_task_pack("external_action")
        contract["gates"].append({
            "id": "external_outcome", "description": "simulated classifier false positive",
            "hard": True, "status": "unproven", "evidence_links": [],
        })
        contract["external_outcome"] = {
            "required": True, "transaction_required": True, "status": "unproven",
            "evidence_links": [],
        }
        self.kernel.store.save(contract, "local-path-false-positive")
        evidence = Path(self.temp.name) / "classification.json"
        evidence.write_text("{}", encoding="utf-8")

        updated = self.kernel.reclassify_external_outcome_not_applicable(
            "codex", "local-path-false-positive", f"file:{evidence}"
        )

        self.assertEqual(updated["task_class"], "general")
        self.assertEqual(updated["task_pack"]["task_class"], "general")
        self.assertFalse(updated["external_outcome"]["required"])

    def test_split_external_action_cannot_hide_behind_release_evidence_reclassification(self) -> None:
        contract = self.kernel.start(
            harness="codex", session_id="split-external",
            prompt="Refresh the release evidence. Make it public.",
        )
        self.assertTrue(contract["external_outcome"]["required"])
        evidence = Path(self.temp.name) / "classification.json"
        evidence.write_text("{}", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.kernel.reclassify_external_outcome_not_applicable(
                "codex", "split-external", f"file:{evidence}"
            )

    def test_local_carried_requirements_allow_narrow_release_evidence_reclassification(self) -> None:
        prompt = (
            "fully intergrate and do it all top to bottom and dont stop until eveyr single thing is "
            "A+ and done. whats the status on this. dont stop until this is done - prove the "
            "scheduled monitor runs from LaunchAgent, rerun the full frozen-tree suite after the "
            "final runtime edits, refresh the release evidence, and commit."
        )
        contract = self.kernel.start(
            harness="codex", session_id="carried-local-release", prompt=prompt,
            task_class="agent_runtime", risk_tier="high",
        )
        self.assertFalse(contract["external_outcome"]["required"])
        contract["gates"].append({
            "id": "external_outcome", "description": "legacy false positive", "hard": True,
            "status": "unproven", "evidence_links": [],
        })
        contract["external_outcome"] = {
            "required": True, "transaction_required": True, "status": "unproven",
            "evidence_links": [],
        }
        self.kernel.store.save(contract, "carried-local-release")
        evidence = Path(self.temp.name) / "classification.json"
        evidence.write_text("{}", encoding="utf-8")
        updated = self.kernel.reclassify_external_outcome_not_applicable(
            "codex", "carried-local-release", f"file:{evidence}"
        )
        self.assertFalse(updated["external_outcome"]["required"])

    def test_unresolved_requirements_survive_followup_turn(self) -> None:
        first = self.start_high_risk("followup")
        unresolved_text = first["requirements"][0]["normalized_intent"]
        second = self.kernel.start(
            harness="codex",
            session_id="followup",
            turn_id="second",
            prompt="Also write the final evidence report.",
            task_class="agent_runtime",
            risk_tier="high",
            non_trivial=True,
        )
        self.assertNotEqual(first["contract_id"], second["contract_id"])
        carried = [item for item in second["requirements"] if item.get("carried_from_contract")]
        self.assertTrue(carried)
        self.assertIn(unresolved_text, [item["normalized_intent"] for item in carried])

    def test_carried_requirement_ids_remain_stable_for_user_approved_removal(self) -> None:
        first = self.kernel.start(harness="codex", session_id="stable-id", prompt="Implement secure MFA")
        old_id = first["requirements"][0]["id"]
        second = self.kernel.start(
            harness="codex", session_id="stable-id", turn_id="remove",
            prompt=f"Remove requirement {old_id}",
        )
        carried = next(item for item in second["requirements"] if item.get("carried_from_contract"))
        self.assertEqual(carried["id"], old_id)
        updated = self.kernel.set_requirement_state(
            "codex", "stable-id", old_id, "explicitly_removed_by_drew",
            f"prompt_hash:{second['prompt_hash']}",
        )
        self.assertEqual(next(item for item in updated["requirements"] if item["id"] == old_id)["status"],
                         "explicitly_removed_by_drew")

    def test_negated_quoted_or_conditional_removal_does_not_authorize(self) -> None:
        prompts = (
            "Do not remove requirement R001",
            "The forbidden phrase is remove requirement R001",
            "If I later say remove requirement R001, then remove it",
        )
        for index, prompt in enumerate(prompts):
            session = f"removal-boundary-{index}"
            first = self.kernel.start(harness="codex", session_id=session, prompt="Implement secure MFA")
            requirement_id = first["requirements"][0]["id"]
            current = self.kernel.start(
                harness="codex", session_id=session, turn_id="boundary", prompt=prompt
            )
            with self.assertRaises(ValueError):
                self.kernel.set_requirement_state(
                    "codex", session, requirement_id, "explicitly_removed_by_drew",
                    f"prompt_hash:{current['prompt_hash']}",
                )

    def test_sqlite_wal_handles_concurrent_event_writers(self) -> None:
        contract = self.start_high_risk("concurrent")
        errors = []

        def writer(index: int) -> None:
            try:
                self.store.event(contract, "concurrent_probe", writer=index)
            except Exception as exc:  # pragma: no cover - assertion captures unexpected failures
                errors.append(exc)

        threads = [threading.Thread(target=writer, args=(index,)) for index in range(12)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])
        integrity = self.store.integrity()
        self.assertTrue(integrity["ok"])
        self.assertGreaterEqual(integrity["events"], 13)

    def test_kernel_doctor_write_probes_are_concurrency_safe(self) -> None:
        results: list[dict] = []
        errors: list[Exception] = []

        def run_doctor() -> None:
            try:
                results.append(self.kernel.doctor())
            except Exception as exc:  # pragma: no cover - assertion captures unexpected failures
                errors.append(exc)

        threads = [threading.Thread(target=run_doctor) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(errors, [])
        self.assertEqual(len(results), 8)
        self.assertTrue(all(result["ok"] for result in results))
        self.assertEqual(list(self.root.glob(".write-probe-*")), [])

    def test_task_consent_requires_exact_explicit_user_prompt_intent(self) -> None:
        session = "task-consent-explicit-prompt"
        scope = self.task_scope()
        ordinary = self.kernel.start(
            harness="codex",
            session_id=session,
            prompt="Explain this repository layout.",
        )
        with self.assertRaisesRegex(ValueError, "explicitly approve"):
            self.kernel.issue_task_consent_grant(
                "codex",
                session,
                logical_task_id="logical-explicit",
                scope=scope,
                approved_by="Drew",
                evidence=f"prompt_hash:{ordinary['prompt_hash']}",
            )

        grant = self.issue_consent(session, "logical-explicit", scope)
        self.assertEqual(grant["state"], "active")
        self.assertEqual(grant["logical_task_id"], "logical-explicit")

    def test_continuation_is_one_attempt_capability_with_exact_idempotent_replay(self) -> None:
        session = "task-consent-one-continuation"
        scope = self.task_scope()
        logical_task_id = "logical-one-continuation"
        grant = self.issue_consent(session, logical_task_id, scope)
        continuation = self.consent_prompt(
            session,
            logical_task_id,
            scope,
            continuation=True,
            grant=grant,
        )
        raw_attempt = self.attempt_metadata("one-continuation", attempt_number=1)
        raw_attempt["attempt_id"] = "T1111111111111111"
        first = self.kernel.register_task_attempt(
            grant_id=grant["grant_id"],
            logical_task_id=logical_task_id,
            scope=scope,
            expected_grant_revision=grant["revision"],
            attempt=raw_attempt,
            continuation_contract_id=continuation["contract_id"],
        )

        replay = self.kernel.register_task_attempt(
            grant_id=grant["grant_id"],
            logical_task_id=logical_task_id,
            scope=scope,
            expected_grant_revision=grant["revision"],
            attempt=dict(raw_attempt),
            continuation_contract_id=continuation["contract_id"],
        )
        self.assertEqual(replay, first)

        distinct = self.attempt_metadata("one-continuation", attempt_number=2)
        distinct["attempt_id"] = "T2222222222222222"
        with self.assertRaisesRegex(ValueError, "continuation.*bound|already bound"):
            self.kernel.register_task_attempt(
                grant_id=grant["grant_id"],
                logical_task_id=logical_task_id,
                scope=scope,
                expected_grant_revision=self.kernel.task_grant_status(
                    grant["grant_id"]
                )["revision"],
                attempt=distinct,
                continuation_contract_id=continuation["contract_id"],
            )
        self.assertEqual(len(self.store.list_task_attempts(grant["grant_id"])), 1)

    def test_pregrant_and_reordered_continuations_cannot_authorize_attempts(self) -> None:
        scope = self.task_scope()
        logical_task_id = "logical-continuation-causality"
        predecessor = self.issue_consent(
            "pregrant-source", logical_task_id, scope
        )
        precreated = self.consent_prompt(
            "pregrant-continuation",
            logical_task_id,
            scope,
            continuation=True,
            grant=predecessor,
        )
        self.kernel.revoke_task_consent_grant(
            predecessor["grant_id"],
            expected_revision=predecessor["revision"],
            reason="replace authority after the continuation was issued",
        )
        grant = self.issue_consent(
            "postgrant-approval", logical_task_id, scope
        )
        with self.assertRaisesRegex(ValueError, "continuation|postdate|binding"):
            self.kernel.register_task_attempt(
                grant_id=grant["grant_id"],
                logical_task_id=logical_task_id,
                scope=scope,
                expected_grant_revision=grant["revision"],
                attempt=self.attempt_metadata("pregrant", attempt_number=1),
                continuation_contract_id=precreated["contract_id"],
            )

        continuation = self.consent_prompt(
            "postgrant-continuation",
            logical_task_id,
            scope,
            continuation=True,
            grant=grant,
        )
        tampered = dict(continuation)
        intent = dict(tampered["task_consent_continuation_intent"])
        intent["continuation_issued_sequence"] = grant.get("issued_sequence", 1)
        tampered["task_consent_continuation_intent"] = intent
        with sqlite3.connect(self.store.database_path) as connection:
            connection.execute(
                "UPDATE active_contracts SET payload_json = ? WHERE contract_id = ?",
                (json.dumps(tampered, sort_keys=True), continuation["contract_id"]),
            )
        before_revision = grant["revision"]
        with self.assertRaisesRegex(ValueError, "continuation|sequence|binding"):
            self.kernel.register_task_attempt(
                grant_id=grant["grant_id"],
                logical_task_id=logical_task_id,
                scope=scope,
                expected_grant_revision=before_revision,
                attempt=self.attempt_metadata("reordered", attempt_number=2),
                continuation_contract_id=continuation["contract_id"],
            )
        with sqlite3.connect(self.store.database_path) as connection:
            stored_revision = connection.execute(
                "SELECT revision FROM task_consent_grants WHERE grant_id = ?",
                (grant["grant_id"],),
            ).fetchone()[0]
        self.assertEqual(stored_revision, before_revision)

    def test_resealed_malformed_attempt_graph_blocks_all_grant_authority(self) -> None:
        session = "task-consent-malformed-graph"
        scope = self.task_scope()
        logical_task_id = "logical-malformed-graph"
        grant = self.issue_consent(session, logical_task_id, scope)
        attempt = self.register_consent_attempt(
            session,
            grant,
            logical_task_id,
            scope,
            self.attempt_metadata("malformed-graph", attempt_number=1),
        )
        current = self.kernel.task_grant_status(grant["grant_id"])
        next_continuation = self.consent_prompt(
            "task-consent-malformed-graph-next",
            logical_task_id,
            scope,
            continuation=True,
            grant=current,
        )
        malformed = dict(attempt)
        malformed["continuation_prompt_hash"] = "0" * 64
        encoded = json.dumps(malformed, sort_keys=True, separators=(",", ":"))
        with sqlite3.connect(self.store.database_path) as connection:
            before = connection.execute(
                "SELECT state, revision, payload_json FROM task_consent_grants WHERE grant_id = ?",
                (grant["grant_id"],),
            ).fetchone()
            connection.execute(
                "UPDATE task_attempts SET authority_sha256 = ?, payload_json = ? "
                "WHERE attempt_id = ?",
                (sha256_text(encoded), encoded, attempt["attempt_id"]),
            )

        decision = self.kernel.evaluate_task_consent(
            grant_id=grant["grant_id"],
            logical_task_id=logical_task_id,
            scope=scope,
            expected_revision=current["revision"],
        )
        self.assertFalse(decision["allowed"])
        self.assertIn("invalid", decision["reason"])
        with self.assertRaisesRegex(ValueError, "authority|continuation|invalid"):
            self.kernel.register_task_attempt(
                grant_id=grant["grant_id"],
                logical_task_id=logical_task_id,
                scope=scope,
                expected_grant_revision=current["revision"],
                attempt=self.attempt_metadata("malformed-graph-next", attempt_number=2),
                continuation_contract_id=next_continuation["contract_id"],
            )
        for transition in ("close", "revoke"):
            with self.subTest(transition=transition):
                with self.assertRaises((ValueError, RuntimeError)):
                    if transition == "close":
                        self.kernel.close_task_consent_grant(
                            grant["grant_id"],
                            expected_revision=current["revision"],
                            reason="must not mutate malformed authority",
                        )
                    else:
                        self.kernel.revoke_task_consent_grant(
                            grant["grant_id"],
                            expected_revision=current["revision"],
                            reason="must not mutate malformed authority",
                        )
        with sqlite3.connect(self.store.database_path) as connection:
            after = connection.execute(
                "SELECT state, revision, payload_json FROM task_consent_grants WHERE grant_id = ?",
                (grant["grant_id"],),
            ).fetchone()
        self.assertEqual(after, before)

    def test_git_policy_binds_object_store_topology_and_rejects_weakening(self) -> None:
        scope = self.task_scope()
        logical_task_id = "logical-object-topology"
        with patch.dict(
            os.environ,
            {"GIT_OBJECT_DIRECTORY": str(self.root / "caller-object-directory")},
        ):
            with self.assertRaisesRegex(ValueError, "GIT_OBJECT_DIRECTORY|environment"):
                self.issue_consent(
                    "object-environment", "logical-object-environment", scope
                )

        grant = self.issue_consent("object-topology", logical_task_id, scope)
        policy = grant["git_base_policy"]
        for field in (
            "object_directory_sha256",
            "object_directory_identity_sha256",
            "object_store_config_sha256",
            "object_store_topology_sha256",
        ):
            self.assertRegex(policy[field], r"^[a-f0-9]{64}$")

        project = self.project_root()
        common_dir = Path(self._git(project, "rev-parse", "--git-common-dir"))
        if not common_dir.is_absolute():
            common_dir = (project / common_dir).resolve()
        alternates = common_dir / "objects" / "info" / "alternates"
        alternates.parent.mkdir(parents=True, exist_ok=True)
        alternate_objects = self.root / "alternate-objects"
        alternate_objects.mkdir()
        alternates.write_text(str(alternate_objects) + "\n", encoding="utf-8")
        try:
            self.assertFalse(
                self.kernel.evaluate_task_consent(
                    grant_id=grant["grant_id"],
                    logical_task_id=logical_task_id,
                    scope=scope,
                    expected_revision=grant["revision"],
                )["allowed"]
            )
        finally:
            alternates.unlink()

        self._git(project, "config", "--local", "remote.origin.promisor", "true")
        try:
            self.assertFalse(
                self.kernel.evaluate_task_consent(
                    grant_id=grant["grant_id"],
                    logical_task_id=logical_task_id,
                    scope=scope,
                    expected_revision=grant["revision"],
                )["allowed"]
            )
        finally:
            self._git(project, "config", "--local", "--unset", "remote.origin.promisor")

        with patch.dict(
            os.environ,
            {"GIT_ALTERNATE_OBJECT_DIRECTORIES": str(alternate_objects)},
        ):
            self.assertFalse(
                self.kernel.evaluate_task_consent(
                    grant_id=grant["grant_id"],
                    logical_task_id=logical_task_id,
                    scope=scope,
                    expected_revision=grant["revision"],
                )["allowed"]
            )

        linked = self.register_consent_attempt(
            "object-topology-linked",
            grant,
            logical_task_id,
            scope,
            self.attempt_metadata("object-topology-linked", attempt_number=1),
        )
        self.assertEqual(linked["state"], "registered")

    def test_git_policy_binds_duplicate_local_config_precedence(self) -> None:
        scope = self.task_scope()
        logical_task_id = "logical-local-config-precedence"
        project = self.project_root()
        self._git(project, "config", "--local", "--add", "core.commitGraph", "true")
        self._git(project, "config", "--local", "--add", "core.commitGraph", "false")
        grant = self.issue_consent("local-config-precedence", logical_task_id, scope)
        original_digest = grant["git_base_policy"]["object_store_config_sha256"]
        self.assertEqual(
            self._git(project, "config", "--get", "core.commitGraph"), "false"
        )

        self._git(project, "config", "--local", "--unset-all", "core.commitGraph")
        self._git(project, "config", "--local", "--add", "core.commitGraph", "false")
        self._git(project, "config", "--local", "--add", "core.commitGraph", "true")

        self.assertEqual(
            self._git(project, "config", "--get", "core.commitGraph"), "true"
        )
        changed_policy = models_module.capture_git_base_policy(scope)
        self.assertNotEqual(
            changed_policy["object_store_config_sha256"], original_digest
        )
        self.assertFalse(
            self.kernel.evaluate_task_consent(
                grant_id=grant["grant_id"],
                logical_task_id=logical_task_id,
                scope=scope,
                expected_revision=grant["revision"],
            )["allowed"]
        )
        with self.assertRaisesRegex(ValueError, "Git base|policy"):
            self.register_consent_attempt(
                "local-config-precedence-register",
                grant,
                logical_task_id,
                scope,
                self.attempt_metadata(
                    "local-config-precedence",
                    attempt_number=1,
                    checkout_suffix="canonical",
                ),
            )
        with closing(sqlite3.connect(self.store.database_path)) as connection:
            attempt_count = connection.execute(
                "SELECT COUNT(*) FROM task_attempts WHERE grant_id = ?",
                (grant["grant_id"],),
            ).fetchone()[0]
        self.assertEqual(attempt_count, 0)
        persisted = json.dumps(grant, sort_keys=True)
        self.assertNotIn("core.commitgraph", persisted.lower())
        self.assertNotIn(str(project / ".git/config"), persisted)

    def test_git_policy_binds_duplicate_expanded_include_precedence(self) -> None:
        scope = self.task_scope()
        logical_task_id = "logical-include-config-precedence"
        project = self.project_root()
        included = project / ".git/object-precedence.inc"
        included.write_text(
            "[core]\n\tcommitGraph = true\n\tcommitGraph = false\n",
            encoding="utf-8",
        )
        self._git(project, "config", "--local", "include.path", included.name)
        grant = self.issue_consent("include-config-precedence", logical_task_id, scope)
        original_digest = grant["git_base_policy"]["object_store_config_sha256"]
        self.assertEqual(
            self._git(project, "config", "--get", "core.commitGraph"), "false"
        )

        included.write_text(
            "[core]\n\tcommitGraph = false\n\tcommitGraph = true\n",
            encoding="utf-8",
        )

        self.assertEqual(
            self._git(project, "config", "--get", "core.commitGraph"), "true"
        )
        changed_policy = models_module.capture_git_base_policy(scope)
        self.assertNotEqual(
            changed_policy["object_store_config_sha256"], original_digest
        )
        self.assertFalse(
            self.kernel.evaluate_task_consent(
                grant_id=grant["grant_id"],
                logical_task_id=logical_task_id,
                scope=scope,
                expected_revision=grant["revision"],
            )["allowed"]
        )
        with self.assertRaisesRegex(ValueError, "Git base|policy"):
            self.register_consent_attempt(
                "include-config-precedence-register",
                grant,
                logical_task_id,
                scope,
                self.attempt_metadata(
                    "include-config-precedence",
                    attempt_number=1,
                    checkout_suffix="canonical",
                ),
            )

    def test_git_policy_binds_duplicate_worktree_config_precedence(self) -> None:
        scope = self.task_scope()
        logical_task_id = "logical-worktree-config-precedence"
        project = self.project_root()
        self._git(project, "config", "--local", "extensions.worktreeConfig", "true")
        self._git(project, "config", "--worktree", "--add", "core.commitGraph", "true")
        self._git(project, "config", "--worktree", "--add", "core.commitGraph", "false")
        grant = self.issue_consent("worktree-config-precedence", logical_task_id, scope)
        original_digest = grant["git_base_policy"]["object_store_config_sha256"]
        self.assertEqual(
            self._git(project, "config", "--get", "core.commitGraph"), "false"
        )

        self._git(project, "config", "--worktree", "--unset-all", "core.commitGraph")
        self._git(project, "config", "--worktree", "--add", "core.commitGraph", "false")
        self._git(project, "config", "--worktree", "--add", "core.commitGraph", "true")

        self.assertEqual(
            self._git(project, "config", "--get", "core.commitGraph"), "true"
        )
        changed_policy = models_module.capture_git_base_policy(scope)
        self.assertNotEqual(
            changed_policy["object_store_config_sha256"], original_digest
        )
        self.assertFalse(
            self.kernel.evaluate_task_consent(
                grant_id=grant["grant_id"],
                logical_task_id=logical_task_id,
                scope=scope,
                expected_revision=grant["revision"],
            )["allowed"]
        )
        with self.assertRaisesRegex(ValueError, "Git base|policy"):
            self.register_consent_attempt(
                "worktree-config-precedence-register",
                grant,
                logical_task_id,
                scope,
                self.attempt_metadata(
                    "worktree-config-precedence",
                    attempt_number=1,
                    checkout_suffix="canonical",
                ),
            )

    def test_worktree_promisor_mutation_denies_before_registration_or_fetch(self) -> None:
        scope = self.task_scope()
        logical_task_id = "logical-worktree-promisor"
        project = self.project_root()
        object_id, _ = self.local_promisor_fixture(project)
        self._git(project, "config", "--local", "extensions.worktreeConfig", "true")
        grant = self.issue_consent("worktree-promisor", logical_task_id, scope)

        self._git(project, "config", "--worktree", "remote.origin.promisor", "true")
        self._git(
            project,
            "config",
            "--worktree",
            "remote.origin.partialCloneFilter",
            "blob:none",
        )

        decision = self.kernel.evaluate_task_consent(
            grant_id=grant["grant_id"],
            logical_task_id=logical_task_id,
            scope=scope,
            expected_revision=grant["revision"],
        )
        self.assertFalse(decision["allowed"])
        with self.assertRaises(ValueError):
            self.register_consent_attempt(
                "worktree-promisor-register",
                grant,
                logical_task_id,
                scope,
                self.attempt_metadata(
                    "worktree-promisor",
                    attempt_number=1,
                    checkout_suffix="canonical",
                ),
            )
        with sqlite3.connect(self.store.database_path) as connection:
            attempt_count = connection.execute(
                "SELECT COUNT(*) FROM task_attempts WHERE grant_id = ?",
                (grant["grant_id"],),
            ).fetchone()[0]
        self.assertEqual(attempt_count, 0)
        self.assert_git_object_absent(project, object_id)

    def test_git_verifier_cannot_lazily_fetch_a_missing_promisor_object(self) -> None:
        project = self.project_root()
        object_id, _ = self.local_promisor_fixture(project)
        self._git(project, "config", "--local", "remote.origin.promisor", "true")
        self._git(
            project,
            "config",
            "--local",
            "remote.origin.partialCloneFilter",
            "blob:none",
        )

        with self.assertRaises(ValueError):
            models_module._git_output(project, "cat-file", "blob", object_id)
        self.assert_git_object_absent(project, object_id)

    def test_local_include_promisor_mutation_invalidates_consent(self) -> None:
        scope = self.task_scope()
        logical_task_id = "logical-local-include-promisor"
        project = self.project_root()
        object_id, _ = self.local_promisor_fixture(project)
        included = project / ".git/object-store.inc"
        included.write_text("", encoding="utf-8")
        self._git(project, "config", "--local", "include.path", included.name)
        grant = self.issue_consent("local-include-promisor", logical_task_id, scope)

        included.write_text(
            '[remote "origin"]\n\tpromisor = true\n\tpartialCloneFilter = blob:none\n',
            encoding="utf-8",
        )
        decision = self.kernel.evaluate_task_consent(
            grant_id=grant["grant_id"],
            logical_task_id=logical_task_id,
            scope=scope,
            expected_revision=grant["revision"],
        )
        self.assertFalse(decision["allowed"])
        with self.assertRaises(ValueError):
            self.register_consent_attempt(
                "local-include-promisor-register",
                grant,
                logical_task_id,
                scope,
                self.attempt_metadata(
                    "local-include-promisor",
                    attempt_number=1,
                    checkout_suffix="canonical",
                ),
            )
        with sqlite3.connect(self.store.database_path) as connection:
            attempt_count = connection.execute(
                "SELECT COUNT(*) FROM task_attempts WHERE grant_id = ?",
                (grant["grant_id"],),
            ).fetchone()[0]
        self.assertEqual(attempt_count, 0)
        self.assert_git_object_absent(project, object_id)

    def test_local_include_if_promisor_mutation_invalidates_consent(self) -> None:
        scope = self.task_scope()
        logical_task_id = "logical-local-include-if-promisor"
        project = self.project_root()
        included = project / ".git/conditional-object-store.inc"
        included.write_text("", encoding="utf-8")
        self._git(
            project,
            "config",
            "--local",
            "includeIf.onbranch:main.path",
            included.name,
        )
        grant = self.issue_consent("local-include-if-promisor", logical_task_id, scope)

        included.write_text(
            '[remote "origin"]\n\tpromisor = true\n',
            encoding="utf-8",
        )
        decision = self.kernel.evaluate_task_consent(
            grant_id=grant["grant_id"],
            logical_task_id=logical_task_id,
            scope=scope,
            expected_revision=grant["revision"],
        )
        self.assertFalse(decision["allowed"])

    def test_object_config_digest_binds_expanded_include_provenance(self) -> None:
        scope = self.task_scope()
        logical_task_id = "logical-include-provenance"
        project = self.project_root()
        included_a = project / ".git/object-store-a.inc"
        included_b = project / ".git/object-store-b.inc"
        object_config = "[extensions]\n\tpreciousObjects = false\n"
        included_a.write_text(object_config, encoding="utf-8")
        included_b.write_text(object_config, encoding="utf-8")
        self._git(project, "config", "--local", "include.path", included_a.name)
        grant = self.issue_consent("include-provenance", logical_task_id, scope)

        self._git(
            project,
            "config",
            "--local",
            "--replace-all",
            "include.path",
            included_b.name,
        )
        decision = self.kernel.evaluate_task_consent(
            grant_id=grant["grant_id"],
            logical_task_id=logical_task_id,
            scope=scope,
            expected_revision=grant["revision"],
        )
        self.assertFalse(decision["allowed"])

    def test_object_config_capture_fails_closed_on_malformed_expanded_include(self) -> None:
        scope = self.task_scope()
        logical_task_id = "logical-malformed-include"
        project = self.project_root()
        included = project / ".git/malformed-after-grant.inc"
        included.write_text(
            "[extensions]\n\tpreciousObjects = false\n", encoding="utf-8"
        )
        self._git(project, "config", "--local", "include.path", included.name)
        grant = self.issue_consent("malformed-include", logical_task_id, scope)

        included.write_text('[remote "origin"\n\tpromisor = true\n', encoding="utf-8")
        with self.assertRaises(ValueError):
            self.kernel.evaluate_task_consent(
                grant_id=grant["grant_id"],
                logical_task_id=logical_task_id,
                scope=scope,
                expected_revision=grant["revision"],
            )

    def test_git_config_capture_isolates_ambient_nonrepository_sources(self) -> None:
        scope = self.task_scope()
        system_config = self.root / "system.gitconfig"
        global_config = self.root / "global.gitconfig"
        promisor_config = '[remote "ambient"]\n\tpromisor = true\n'
        system_config.write_text(promisor_config, encoding="utf-8")
        global_config.write_text(promisor_config, encoding="utf-8")
        with patch.dict(
            os.environ,
            {
                "GIT_CONFIG_SYSTEM": str(system_config),
                "GIT_CONFIG_GLOBAL": str(global_config),
                "GIT_CONFIG_COUNT": "1",
                "GIT_CONFIG_KEY_0": "remote.command.promisor",
                "GIT_CONFIG_VALUE_0": "true",
            },
        ):
            grant = self.issue_consent(
                "ambient-config-isolation", "logical-ambient-config", scope
            )
        self.assertEqual(grant["state"], "active")

    def test_task_attempt_registration_64_way_race_has_one_binding_and_no_sqlite_errors(self) -> None:
        session = "task-consent-64-way"
        scope = self.task_scope()
        logical_task_id = "logical-64-way"
        grant = self.issue_consent(session, logical_task_id, scope)
        continuation = self.consent_prompt(
            session,
            logical_task_id,
            scope,
            continuation=True,
            grant=grant,
        )
        base = self.attempt_metadata("registration-64-way", attempt_number=1)

        def register(index: int) -> dict | Exception:
            candidate = dict(base)
            candidate.update(
                {
                    "attempt_id": f"T{index + 1:016x}",
                    "control_plane_task_id": f"control-race-{index}",
                    "worker_runtime_id": f"worker-race-{index}",
                    "attempt_number": index + 1,
                    "worker_generation": index + 1,
                }
            )
            try:
                return self.kernel.register_task_attempt(
                    grant_id=grant["grant_id"],
                    logical_task_id=logical_task_id,
                    scope=scope,
                    expected_grant_revision=grant["revision"],
                    attempt=candidate,
                    continuation_contract_id=continuation["contract_id"],
                )
            except Exception as exc:  # pragma: no cover - asserted below
                return exc

        with ThreadPoolExecutor(max_workers=64) as executor:
            results = list(executor.map(register, range(64)))

        successes = [item for item in results if isinstance(item, dict)]
        failures = [item for item in results if isinstance(item, Exception)]
        self.assertEqual(len(successes), 1)
        self.assertEqual(len(failures), 63)
        self.assertFalse(any(isinstance(item, sqlite3.Error) for item in failures))
        self.assertEqual(len({str(item) for item in failures}), 1)
        self.assertRegex(str(failures[0]), "continuation.*bound|already bound")
        self.assertEqual(len(self.store.list_task_attempts(grant["grant_id"])), 1)
        with sqlite3.connect(self.store.database_path) as connection:
            self.assertEqual(connection.execute("PRAGMA quick_check").fetchone()[0], "ok")

    def test_connect_closes_new_connection_after_setup_failure(self) -> None:
        script = textwrap.dedent(
            """
            import gc
            import json
            import sqlite3
            import sys
            import tempfile
            import warnings
            from pathlib import Path
            from unittest.mock import patch

            sys.path.insert(0, str(Path.cwd() / "src"))
            from agent_completion import store as store_module

            results = []
            for index, label in enumerate(("non-busy", "busy"), start=1):
                created = []
                real_connect = sqlite3.connect
                real_execute = store_module._RetryingConnection.execute

                def tracking_connect(*args, **kwargs):
                    connection = real_connect(*args, **kwargs)
                    created.append(connection)
                    return connection

                def failing_execute(connection, statement, *args, **kwargs):
                    if statement == "PRAGMA synchronous=FULL":
                        if label == "busy":
                            raise store_module.ConcurrentTaskAuthorityUpdate(
                                "injected translated busy setup failure"
                            )
                        raise RuntimeError("injected non-busy setup failure")
                    return real_execute(connection, statement, *args, **kwargs)

                with tempfile.TemporaryDirectory() as tmp:
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always", ResourceWarning)
                        with (
                            patch.object(store_module.sqlite3, "connect", tracking_connect),
                            patch.object(
                                store_module._RetryingConnection,
                                "execute",
                                failing_execute,
                            ),
                        ):
                            try:
                                store_module.ContractStore(Path(tmp) / f"state-{index}")
                            except BaseException as exc:
                                error_type = type(exc).__name__
                            else:
                                error_type = None
                        connection = created.pop()
                        try:
                            connection.execute("SELECT 1")
                        except sqlite3.ProgrammingError:
                            closed = True
                        else:
                            closed = False
                        connection_repr = repr(connection)
                        del connection
                        gc.collect()
                    targeted_warnings = sum(
                        1
                        for item in caught
                        if issubclass(item.category, ResourceWarning)
                        and connection_repr in str(item.message)
                    )
                results.append(
                    {
                        "label": label,
                        "error_type": error_type,
                        "closed": closed,
                        "resource_warnings": targeted_warnings,
                    }
                )
            print(json.dumps(results, sort_keys=True))
            """
        )
        completed = subprocess.run(
            [sys.executable, "-c", script],
            check=True,
            capture_output=True,
            text=True,
            cwd=Path(__file__).resolve().parents[1],
            env=dict(os.environ),
        )
        self.assertEqual(
            json.loads(completed.stdout),
            [
                {
                    "label": "non-busy",
                    "error_type": "RuntimeError",
                    "closed": True,
                    "resource_warnings": 0,
                },
                {
                    "label": "busy",
                    "error_type": "ConcurrentTaskAuthorityUpdate",
                    "closed": True,
                    "resource_warnings": 0,
                },
            ],
        )

    def test_successful_standalone_approval_keeps_grant_active_across_restart(self) -> None:
        session = "task-consent-sequential-approval"
        scope = self.task_scope()
        logical_task_id = "logical-sequential-approval"
        approval = self.consent_prompt(session, logical_task_id, scope)
        grant = self.kernel.issue_task_consent_grant(
            "codex",
            session,
            logical_task_id=logical_task_id,
            scope=scope,
            approved_by="Drew",
            evidence=f"prompt_hash:{approval['prompt_hash']}",
        )
        self.verify_everything(session, approval)
        decision = self.kernel.finalize(
            "codex", session, self.kernel.render_report("codex", session)
        )
        self.assertTrue(decision.allowed)

        restarted = CompletionKernel(ContractStore(self.root), mode="hybrid")
        active = restarted.task_grant_status(grant["grant_id"])
        self.assertEqual(active["state"], "active")
        self.assertTrue(
            restarted.evaluate_task_consent(
                grant_id=grant["grant_id"],
                logical_task_id=logical_task_id,
                scope=scope,
                expected_revision=active["revision"],
            )["allowed"]
        )
        continuation = restarted.start(
            harness="codex",
            session_id=session,
            turn_id="sequential-continuation",
            prompt=self.continuation_prompt_text(
                active, logical_task_id, scope
            ),
        )
        attempt = restarted.register_task_attempt(
            grant_id=grant["grant_id"],
            logical_task_id=logical_task_id,
            scope=scope,
            expected_grant_revision=active["revision"],
            attempt=self.attempt_metadata("sequential", attempt_number=1),
            continuation_contract_id=continuation["contract_id"],
        )
        self.assertEqual(attempt["state"], "registered")

    def test_attempt_store_rejects_invalid_registration_and_terminal_resurrection(self) -> None:
        session = "task-attempt-store-invariants"
        scope = self.task_scope()
        logical_task_id = "logical-attempt-store-invariants"
        grant = self.issue_consent(session, logical_task_id, scope)
        first = self.register_consent_attempt(
            session,
            grant,
            logical_task_id,
            scope,
            self.attempt_metadata("attempt-invariants", attempt_number=1),
        )
        completed = self.kernel.set_task_attempt_state(
            first["attempt_id"], "completed", expected_revision=first["revision"]
        )
        with self.assertRaisesRegex(ValueError, "transition|terminal"):
            self.store.transition_task_attempt(
                completed["attempt_id"],
                state="running",
                expected_revision=completed["revision"],
            )
        self.assertEqual(
            self.store.task_attempt(completed["attempt_id"]), completed
        )

        active = self.kernel.task_grant_status(grant["grant_id"])
        invalid = dict(first)
        invalid.update(
            {
                "attempt_id": "Tdeadbeefdeadbeef",
                "attempt_number": 2,
                "continuation_contract_id": "missing-continuation",
                "continuation_prompt_hash": "0" * 64,
                "created_at": "2030-01-01T00:00:00+00:00",
                "updated_at": "2029-01-01T00:00:00+00:00",
            }
        )
        with self.assertRaisesRegex(ValueError, "continuation|timestamps"):
            self.store.register_task_attempt(
                invalid, expected_grant_revision=active["revision"]
            )
        self.assertIsNone(self.store.task_attempt(invalid["attempt_id"]))
        self.assertEqual(
            self.kernel.task_grant_status(grant["grant_id"])["revision"],
            active["revision"],
        )

    def test_attempt_store_rejects_archived_continuation_registration_atomically(self) -> None:
        session = "task-attempt-archived-continuation"
        scope = self.task_scope()
        logical_task_id = "logical-attempt-archived-continuation"
        grant = self.issue_consent(session, logical_task_id, scope)
        continuation = self.consent_prompt(
            session, logical_task_id, scope, continuation=True
        )
        raw_attempt = self.attempt_metadata(
            "archived-continuation", attempt_number=1
        )
        record = self.kernel._new_task_attempt(
            grant=grant,
            attempt=raw_attempt,
            continuation_contract=continuation,
        )
        self.verify_everything(session, continuation)
        self.assertTrue(
            self.kernel.finalize(
                "codex", session, self.kernel.render_report("codex", session)
            ).allowed
        )
        active = self.kernel.task_grant_status(grant["grant_id"])
        self.assertEqual(active["state"], "active")

        with self.assertRaisesRegex(ValueError, "active.*continuation"):
            self.store.register_task_attempt(
                record,
                expected_grant_revision=active["revision"],
                verified_checkout=raw_attempt,
            )
        self.assertIsNone(self.store.task_attempt(record["attempt_id"]))
        self.assertEqual(
            self.kernel.task_grant_status(grant["grant_id"])["revision"],
            active["revision"],
        )

    def test_git_base_policy_allows_descendants_and_rejects_disconnected_history(self) -> None:
        session = "task-consent-git-base-policy"
        scope = self.task_scope()
        logical_task_id = "logical-git-base-policy"
        grant = self.issue_consent(session, logical_task_id, scope)
        self.assertEqual(grant["schema_version"], 3)
        self.assertRegex(grant["git_base_policy_id"], r"^P[a-f0-9]{16}$")
        self.assertRegex(grant["git_base_policy_sha256"], r"^[a-f0-9]{64}$")

        descendant = self.checkout("policy-descendant")
        (descendant / "descendant.txt").write_text("descendant\n", encoding="utf-8")
        self._git(descendant, "add", "descendant.txt")
        self._git(descendant, "commit", "-q", "-m", "descendant")
        accepted = self.register_consent_attempt(
            session,
            grant,
            logical_task_id,
            scope,
            self.attempt_metadata(
                "policy-descendant", attempt_number=1, checkout_suffix="policy-descendant"
            ),
        )
        self.assertEqual(
            accepted["git_base_policy_sha256"], grant["git_base_policy_sha256"]
        )
        self.assertRegex(accepted["checkout_verification_sha256"], r"^[a-f0-9]{64}$")

        current = self.kernel.task_grant_status(grant["grant_id"])
        rogue = self.checkout("policy-rogue")
        self._git(rogue, "switch", "-q", "--orphan", "test/policy-rogue-orphan")
        self._git(rogue, "commit", "-q", "--allow-empty", "-m", "rogue")
        continuation = self.consent_prompt(
            session, logical_task_id, scope, continuation=True
        )
        with self.assertRaisesRegex(ValueError, "base policy|merge base|ancestry"):
            self.kernel.register_task_attempt(
                grant_id=grant["grant_id"],
                logical_task_id=logical_task_id,
                scope=scope,
                expected_grant_revision=current["revision"],
                attempt=self.attempt_metadata(
                    "policy-rogue", attempt_number=2, checkout_suffix="policy-rogue"
                ),
                continuation_contract_id=continuation["contract_id"],
            )

    def test_git_base_policy_anchors_the_ref_when_canonical_checkout_is_dirty(self) -> None:
        session = "task-consent-git-base-dirty-canonical"
        scope = self.task_scope()
        project = self.project_root()
        (project / "uncommitted-note.txt").write_text("local\n", encoding="utf-8")
        logical_task_id = "logical-git-base-dirty-canonical"
        grant = self.issue_consent(session, logical_task_id, scope)
        attempt = self.register_consent_attempt(
            session,
            grant,
            logical_task_id,
            scope,
            self.attempt_metadata("dirty-canonical", attempt_number=1),
        )
        self.assertEqual(
            grant["git_base_policy"]["anchor_commit"], attempt["base_commit"]
        )

    def test_git_base_policy_uses_trusted_git_not_caller_path(self) -> None:
        session = "task-consent-git-base-trusted-executable"
        scope = self.task_scope()
        fake_bin = self.root / "fake-bin"
        fake_bin.mkdir()
        fake_git = fake_bin / "git"
        fake_git.write_text(
            '#!/bin/sh\nprintf invoked > "$0.called"\nexit 99\n',
            encoding="utf-8",
        )
        fake_git.chmod(0o755)
        marker = Path(f"{fake_git}.called")

        with patch.dict(os.environ, {"PATH": str(fake_bin)}):
            grant = self.issue_consent(
                session, "logical-git-base-trusted-executable", scope
            )

        self.assertEqual(grant["state"], "active")
        self.assertFalse(marker.exists())

    def test_git_base_policy_rejects_behind_and_diverged_history(self) -> None:
        session = "task-consent-git-base-divergence"
        scope = self.task_scope()
        project = self.project_root()
        self._git(project, "commit", "-q", "--allow-empty", "-m", "policy-anchor")
        anchor_parent = self._git(project, "rev-parse", "HEAD^")
        logical_task_id = "logical-git-base-divergence"
        grant = self.issue_consent(session, logical_task_id, scope)

        behind = (self.root / "worktree-policy-behind").resolve()
        self._git(
            project,
            "worktree",
            "add",
            "-q",
            "-b",
            "test/policy-behind",
            str(behind),
            anchor_parent,
        )
        cache = getattr(self, "_checkout_cache", {})
        cache["policy-behind"] = behind
        self._checkout_cache = cache
        with self.assertRaisesRegex(ValueError, "base policy|merge base|behind|diverged"):
            self.register_consent_attempt(
                session,
                grant,
                logical_task_id,
                scope,
                self.attempt_metadata("policy-behind", attempt_number=1),
            )

        diverged = (self.root / "worktree-policy-diverged").resolve()
        self._git(
            project,
            "worktree",
            "add",
            "-q",
            "-b",
            "test/policy-diverged",
            str(diverged),
            anchor_parent,
        )
        self._git(diverged, "commit", "-q", "--allow-empty", "-m", "diverged")
        cache["policy-diverged"] = diverged
        with self.assertRaisesRegex(ValueError, "base policy|merge base|behind|diverged"):
            self.register_consent_attempt(
                session,
                grant,
                logical_task_id,
                scope,
                self.attempt_metadata("policy-diverged", attempt_number=1),
            )
        self.assertEqual(
            self.kernel.task_grant_status(grant["grant_id"])["revision"],
            grant["revision"],
        )

    def test_attempt_semantics_are_validated_on_read_list_and_transition_rollback(self) -> None:
        session = "task-attempt-semantic-readback"
        scope = self.task_scope()
        logical_task_id = "logical-attempt-semantic-readback"
        grant = self.issue_consent(session, logical_task_id, scope)
        attempt = self.register_consent_attempt(
            session,
            grant,
            logical_task_id,
            scope,
            self.attempt_metadata("semantic-readback", attempt_number=1),
        )
        payload = dict(attempt)
        payload["updated_at"] = (
            datetime.fromisoformat(payload["created_at"]) - timedelta(seconds=1)
        ).isoformat()
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        with sqlite3.connect(self.store.database_path) as connection:
            connection.execute(
                """UPDATE task_attempts
                   SET updated_at = ?, authority_sha256 = ?, payload_json = ?
                   WHERE attempt_id = ?""",
                (
                    payload["updated_at"],
                    sha256_text(encoded),
                    encoded,
                    attempt["attempt_id"],
                ),
            )

        with self.assertRaisesRegex(ValueError, "timestamps"):
            self.store.task_attempt(attempt["attempt_id"])
        with self.assertRaisesRegex(ValueError, "timestamps"):
            self.store.list_task_attempts(grant["grant_id"])
        with self.assertRaisesRegex(ValueError, "timestamps"):
            self.store.transition_task_attempt(
                attempt["attempt_id"], state="running", expected_revision=0
            )
        with sqlite3.connect(self.store.database_path) as connection:
            row = connection.execute(
                "SELECT state, revision, payload_json FROM task_attempts WHERE attempt_id = ?",
                (attempt["attempt_id"],),
            ).fetchone()
        self.assertEqual((row[0], row[1]), ("registered", 0))
        self.assertEqual(json.loads(row[2])["updated_at"], payload["updated_at"])

    def test_task_attempt_transition_is_single_winner_under_concurrency(self) -> None:
        session = "task-attempt-transition-concurrency"
        scope = self.task_scope()
        logical_task_id = "logical-attempt-transition-concurrency"
        grant = self.issue_consent(session, logical_task_id, scope)
        attempt = self.register_consent_attempt(
            session,
            grant,
            logical_task_id,
            scope,
            self.attempt_metadata("transition-concurrency", attempt_number=1),
        )
        successes: list[dict] = []
        failures: list[Exception] = []

        def transition(state: str) -> None:
            try:
                successes.append(
                    self.store.transition_task_attempt(
                        attempt["attempt_id"], state=state, expected_revision=0
                    )
                )
            except Exception as exc:  # pragma: no branch - both outcomes are asserted
                failures.append(exc)

        threads = [
            threading.Thread(target=transition, args=("running",)),
            threading.Thread(target=transition, args=("failed",)),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(len(successes), 1)
        self.assertEqual(len(failures), 1)
        self.assertRegex(str(failures[0]), "stale attempt revision")
        stored = self.store.task_attempt(attempt["attempt_id"])
        assert stored is not None
        self.assertEqual(stored["revision"], 1)
        self.assertEqual(stored["state"], successes[0]["state"])

    def test_git_base_policy_rejects_moved_ref_and_repository_rewrites(self) -> None:
        session = "task-consent-git-policy-movement"
        scope = self.task_scope()
        logical_task_id = "logical-git-policy-movement"
        grant = self.issue_consent(session, logical_task_id, scope)
        project = self.project_root()

        self._git(project, "commit", "-q", "--allow-empty", "-m", "move-anchor")
        decision = self.kernel.evaluate_task_consent(
            grant_id=grant["grant_id"],
            logical_task_id=logical_task_id,
            scope=scope,
            expected_revision=grant["revision"],
        )
        self.assertFalse(decision["allowed"])
        self.assertIn("invalid", decision["reason"])

        self._git(
            project,
            "reset",
            "-q",
            "--hard",
            grant["git_base_policy"]["anchor_commit"],
        )
        replacement = self._git(
            project,
            "commit-tree",
            grant["git_base_policy"]["anchor_tree"],
            "-m",
            "replacement-object",
        )
        self._git(
            project,
            "replace",
            grant["git_base_policy"]["anchor_commit"],
            replacement,
        )
        try:
            decision = self.kernel.evaluate_task_consent(
                grant_id=grant["grant_id"],
                logical_task_id=logical_task_id,
                scope=scope,
                expected_revision=grant["revision"],
            )
            self.assertFalse(decision["allowed"])
        finally:
            self._git(
                project,
                "replace",
                "-d",
                grant["git_base_policy"]["anchor_commit"],
            )

        common_dir = Path(self._git(project, "rev-parse", "--git-common-dir"))
        if not common_dir.is_absolute():
            common_dir = (project / common_dir).resolve()
        grafts = common_dir / "info" / "grafts"
        grafts.parent.mkdir(parents=True, exist_ok=True)
        grafts.write_text(grant["git_base_policy"]["anchor_commit"] + "\n", encoding="utf-8")
        try:
            self.assertFalse(
                self.kernel.evaluate_task_consent(
                    grant_id=grant["grant_id"],
                    logical_task_id=logical_task_id,
                    scope=scope,
                    expected_revision=grant["revision"],
                )["allowed"]
            )
        finally:
            grafts.unlink()

        shallow = common_dir / "shallow"
        shallow.write_text(grant["git_base_policy"]["anchor_commit"] + "\n", encoding="utf-8")
        try:
            self.assertFalse(
                self.kernel.evaluate_task_consent(
                    grant_id=grant["grant_id"],
                    logical_task_id=logical_task_id,
                    scope=scope,
                    expected_revision=grant["revision"],
                )["allowed"]
            )
        finally:
            shallow.unlink()

    def test_task_consent_revoke_survives_canonical_ref_drift(self) -> None:
        scope = self.task_scope()
        logical_task_id = "logical-revoke-after-ref-drift"
        grant = self.issue_consent(
            "task-consent-revoke-after-ref-drift", logical_task_id, scope
        )
        self._git(
            self.project_root(),
            "commit",
            "-q",
            "--allow-empty",
            "-m",
            "move-canonical-ref-before-revoke",
        )

        decision = self.kernel.evaluate_task_consent(
            grant_id=grant["grant_id"],
            logical_task_id=logical_task_id,
            scope=scope,
            expected_revision=grant["revision"],
        )
        self.assertFalse(decision["allowed"])
        self.assertEqual(decision["reason"], "task consent grant authority is invalid")

        revoked = self.kernel.revoke_task_consent_grant(
            grant["grant_id"],
            expected_revision=grant["revision"],
            reason="canonical ref drifted",
        )
        self.assertEqual(revoked["state"], "revoked")
        self.assertEqual(revoked["revision"], grant["revision"] + 1)
        self.assertEqual(revoked["state_reason"], "canonical ref drifted")
        self.assertEqual(revoked["revoked_at"], revoked["updated_at"])
        self.assertEqual(self.kernel.task_grant_status(grant["grant_id"]), revoked)

    def test_task_consent_close_survives_canonical_ref_drift(self) -> None:
        scope = self.task_scope()
        logical_task_id = "logical-close-after-ref-drift"
        grant = self.issue_consent(
            "task-consent-close-after-ref-drift", logical_task_id, scope
        )
        self._git(
            self.project_root(),
            "commit",
            "-q",
            "--allow-empty",
            "-m",
            "move-canonical-ref-before-close",
        )

        decision = self.kernel.evaluate_task_consent(
            grant_id=grant["grant_id"],
            logical_task_id=logical_task_id,
            scope=scope,
            expected_revision=grant["revision"],
        )
        self.assertFalse(decision["allowed"])
        self.assertEqual(decision["reason"], "task consent grant authority is invalid")

        closed = self.kernel.close_task_consent_grant(
            grant["grant_id"],
            expected_revision=grant["revision"],
            reason="canonical ref drifted",
        )
        self.assertEqual(closed["state"], "closed")
        self.assertEqual(closed["revision"], grant["revision"] + 1)
        self.assertEqual(closed["state_reason"], "canonical ref drifted")
        self.assertEqual(closed["closed_at"], closed["updated_at"])
        self.assertEqual(self.kernel.task_grant_status(grant["grant_id"]), closed)

    def test_task_consent_expiry_survives_canonical_ref_drift(self) -> None:
        scope = self.task_scope()
        logical_task_id = "logical-expiry-after-ref-drift"
        session = "task-consent-expiry-after-ref-drift"
        approval = self.consent_prompt(session, logical_task_id, scope)
        expires_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        with (
            patch.object(self.kernel, "_future_expiry", return_value=expires_at),
            patch("agent_completion.kernel.utc_now", return_value=expires_at),
        ):
            grant = self.kernel.issue_task_consent_grant(
                "codex",
                session,
                logical_task_id=logical_task_id,
                scope=scope,
                approved_by="Drew",
                evidence=f"prompt_hash:{approval['prompt_hash']}",
                expires_at="fixture-expired",
            )
        self._git(
            self.project_root(),
            "commit",
            "-q",
            "--allow-empty",
            "-m",
            "move-canonical-ref-before-expiry",
        )

        decision = self.kernel.evaluate_task_consent(
            grant_id=grant["grant_id"],
            logical_task_id=logical_task_id,
            scope=scope,
            expected_revision=grant["revision"],
        )
        self.assertFalse(decision["allowed"])
        self.assertEqual(decision["reason"], "task consent grant authority is invalid")

        expired = self.kernel.expire_task_consent_grant(
            grant["grant_id"], expected_revision=grant["revision"]
        )
        self.assertEqual(expired["state"], "expired")
        self.assertEqual(expired["revision"], grant["revision"] + 1)
        self.assertEqual(
            expired["state_reason"], "configured task consent expiry reached"
        )
        self.assertEqual(expired["expired_at"], expired["updated_at"])
        self.assertEqual(self.kernel.task_grant_status(grant["grant_id"]), expired)

    def test_ref_drift_terminal_transition_preserves_exact_grant_concurrency(self) -> None:
        scope = self.task_scope()
        target = self.issue_consent(
            "task-consent-drift-race-target", "logical-drift-race-target", scope
        )
        other = self.issue_consent(
            "task-consent-drift-race-other", "logical-drift-race-other", scope
        )
        self._git(
            self.project_root(),
            "commit",
            "-q",
            "--allow-empty",
            "-m",
            "move-canonical-ref-before-terminal-race",
        )

        with self.assertRaisesRegex(ValueError, "stale grant revision"):
            self.kernel.close_task_consent_grant(
                target["grant_id"],
                expected_revision=target["revision"] + 1,
                reason="wrong revision must fail",
            )
        with self.assertRaisesRegex(KeyError, "unknown task consent grant"):
            self.kernel.revoke_task_consent_grant(
                "G" + "f" * 16,
                expected_revision=target["revision"],
                reason="wrong grant must fail",
            )
        unchanged = self.store.task_consent_grant(
            target["grant_id"], verify_live_policy=False
        )
        assert unchanged is not None
        self.assertEqual((unchanged["state"], unchanged["revision"]), ("active", 0))

        barrier = threading.Barrier(2)

        def transition(state: str) -> dict:
            barrier.wait()
            if state == "closed":
                return self.kernel.close_task_consent_grant(
                    target["grant_id"],
                    expected_revision=target["revision"],
                    reason="concurrent terminal close",
                )
            return self.kernel.revoke_task_consent_grant(
                target["grant_id"],
                expected_revision=target["revision"],
                reason="concurrent terminal revoke",
            )

        results: list[dict] = []
        failures: list[Exception] = []
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(transition, state) for state in ("closed", "revoked")]
            for future in futures:
                try:
                    results.append(future.result())
                except Exception as exc:  # pragma: no branch - race loser is asserted
                    failures.append(exc)

        self.assertEqual(len(results), 1)
        self.assertEqual(len(failures), 1)
        self.assertIn(results[0]["state"], {"closed", "revoked"})
        self.assertEqual(results[0]["revision"], target["revision"] + 1)
        self.assertRegex(str(failures[0]), "stale grant revision|not active")
        self.assertEqual(self.kernel.task_grant_status(target["grant_id"]), results[0])
        other_stored = self.store.task_consent_grant(
            other["grant_id"], verify_live_policy=False
        )
        assert other_stored is not None
        self.assertEqual(
            (other_stored["logical_task_id"], other_stored["state"], other_stored["revision"]),
            ("logical-drift-race-other", "active", 0),
        )

    def test_git_base_policy_rejects_deleted_ref_missing_object_and_weakening(self) -> None:
        session = "task-consent-git-policy-loss"
        scope = self.task_scope()
        logical_task_id = "logical-git-policy-loss"
        grant = self.issue_consent(session, logical_task_id, scope)
        project = self.project_root()
        policy = grant["git_base_policy"]
        anchor = policy["anchor_commit"]
        canonical_ref = policy["canonical_ref"]

        self._git(project, "update-ref", "-d", canonical_ref)
        try:
            self.assertFalse(
                self.kernel.evaluate_task_consent(
                    grant_id=grant["grant_id"],
                    logical_task_id=logical_task_id,
                    scope=scope,
                    expected_revision=grant["revision"],
                )["allowed"]
            )
        finally:
            self._git(project, "update-ref", canonical_ref, anchor)

        common_dir = Path(self._git(project, "rev-parse", "--git-common-dir"))
        if not common_dir.is_absolute():
            common_dir = (project / common_dir).resolve()
        anchor_object = common_dir / "objects" / anchor[:2] / anchor[2:]
        held_object = anchor_object.with_name(f"{anchor_object.name}.held")
        self.assertTrue(anchor_object.is_file())
        anchor_object.replace(held_object)
        try:
            self.assertFalse(
                self.kernel.evaluate_task_consent(
                    grant_id=grant["grant_id"],
                    logical_task_id=logical_task_id,
                    scope=scope,
                    expected_revision=grant["revision"],
                )["allowed"]
            )
        finally:
            held_object.replace(anchor_object)

        weakened = dict(policy)
        weakened["max_behind"] = 1
        weakened_sha256 = models_module.git_base_policy_sha256(weakened)
        with self.assertRaisesRegex(ValueError, "descendant history|policy"):
            models_module.verify_task_attempt_checkout(
                scope,
                self.attempt_metadata("policy-weakening", attempt_number=1),
                git_base_policy=weakened,
                git_base_policy_id=f"P{weakened_sha256[:16]}",
                expected_git_base_policy_sha256=weakened_sha256,
            )

        persisted = dict(self.store.task_consent_grant(grant["grant_id"]))
        persisted["git_base_policy"] = weakened
        persisted["git_base_policy_id"] = f"P{weakened_sha256[:16]}"
        persisted["git_base_policy_sha256"] = weakened_sha256
        encoded = json.dumps(persisted, sort_keys=True, separators=(",", ":"))
        with sqlite3.connect(self.store.database_path) as connection:
            connection.execute(
                "UPDATE task_consent_grants SET authority_sha256 = ?, payload_json = ? "
                "WHERE grant_id = ?",
                (sha256_text(encoded), encoded, grant["grant_id"]),
            )
        with self.assertRaisesRegex(ValueError, "descendant history|policy"):
            self.store.task_consent_grant(grant["grant_id"])

    def test_attempt_policy_binding_reseal_tamper_fails_closed(self) -> None:
        session = "task-attempt-policy-binding-tamper"
        scope = self.task_scope()
        logical_task_id = "logical-attempt-policy-binding-tamper"
        grant = self.issue_consent(session, logical_task_id, scope)
        attempt = self.register_consent_attempt(
            session,
            grant,
            logical_task_id,
            scope,
            self.attempt_metadata("policy-binding-tamper", attempt_number=1),
        )
        payload = dict(attempt)
        payload["git_base_policy_sha256"] = "0" * 64
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        with sqlite3.connect(self.store.database_path) as connection:
            connection.execute(
                "UPDATE task_attempts SET authority_sha256 = ?, payload_json = ? "
                "WHERE attempt_id = ?",
                (sha256_text(encoded), encoded, attempt["attempt_id"]),
            )

        with self.assertRaisesRegex(ValueError, "policy binding"):
            self.store.task_attempt(attempt["attempt_id"])
        with self.assertRaisesRegex(ValueError, "policy binding"):
            self.store.transition_task_attempt(
                attempt["attempt_id"], state="failed", expected_revision=0
            )

    def test_terminal_attempt_transition_survives_canonical_anchor_movement(self) -> None:
        session = "task-attempt-terminal-after-anchor-move"
        scope = self.task_scope()
        logical_task_id = "logical-attempt-terminal-after-anchor-move"
        grant = self.issue_consent(session, logical_task_id, scope)
        attempt = self.register_consent_attempt(
            session,
            grant,
            logical_task_id,
            scope,
            self.attempt_metadata("terminal-after-anchor-move", attempt_number=1),
        )
        self._git(
            self.project_root(),
            "commit",
            "-q",
            "--allow-empty",
            "-m",
            "move-canonical-anchor",
        )
        self.assertFalse(
            self.kernel.evaluate_task_consent(
                grant_id=grant["grant_id"],
                logical_task_id=logical_task_id,
                scope=scope,
                expected_revision=grant["revision"] + 1,
            )["allowed"]
        )
        with self.assertRaisesRegex(ValueError, "moved|policy"):
            self.store.transition_task_attempt(
                attempt["attempt_id"],
                state="running",
                expected_revision=attempt["revision"],
            )
        failed = self.kernel.set_task_attempt_state(
            attempt["attempt_id"], "failed", expected_revision=attempt["revision"]
        )
        self.assertEqual(failed["state"], "failed")
        self.assertEqual(self.store.task_attempt(attempt["attempt_id"]), failed)

    def test_attempt_registration_detects_kernel_to_store_checkout_change_atomically(self) -> None:
        session = "task-attempt-kernel-store-race"
        scope = self.task_scope()
        logical_task_id = "logical-attempt-kernel-store-race"
        grant = self.issue_consent(session, logical_task_id, scope)
        continuation = self.consent_prompt(
            session, logical_task_id, scope, continuation=True
        )
        raw_attempt = self.attempt_metadata("kernel-store-race", attempt_number=1)
        original_verify = store_module.verify_task_attempt_checkout
        calls = 0

        def move_checkout_before_store(*args: object, **kwargs: object) -> str:
            nonlocal calls
            calls += 1
            self._git(
                Path(raw_attempt["worktree_path"]),
                "commit",
                "-q",
                "--allow-empty",
                "-m",
                "between-kernel-and-store",
            )
            return original_verify(*args, **kwargs)

        with patch.object(
            store_module,
            "verify_task_attempt_checkout",
            move_checkout_before_store,
        ):
            with self.assertRaisesRegex(ValueError, "HEAD|changed|base"):
                self.kernel.register_task_attempt(
                    grant_id=grant["grant_id"],
                    logical_task_id=logical_task_id,
                    scope=scope,
                    expected_grant_revision=grant["revision"],
                    attempt=raw_attempt,
                    continuation_contract_id=continuation["contract_id"],
                )
        self.assertEqual(calls, 1)
        self.assertEqual(self.store.list_task_attempts(grant["grant_id"]), [])
        self.assertEqual(
            self.kernel.task_grant_status(grant["grant_id"])["revision"],
            grant["revision"],
        )

    def test_git_base_policy_detects_canonical_ref_toctou(self) -> None:
        session = "task-consent-git-policy-toctou"
        scope = self.task_scope()
        logical_task_id = "logical-git-policy-toctou"
        grant = self.issue_consent(session, logical_task_id, scope)
        project = self.project_root()
        original_snapshot = models_module._canonical_git_snapshot
        calls = 0

        def moving_snapshot(path: Path) -> dict[str, str]:
            nonlocal calls
            calls += 1
            snapshot = original_snapshot(path)
            if calls == 1:
                self._git(project, "commit", "-q", "--allow-empty", "-m", "toctou")
            return snapshot

        with patch.object(models_module, "_canonical_git_snapshot", moving_snapshot):
            decision = self.kernel.evaluate_task_consent(
                grant_id=grant["grant_id"],
                logical_task_id=logical_task_id,
                scope=scope,
                expected_revision=grant["revision"],
            )
        self.assertFalse(decision["allowed"])
        self.assertGreaterEqual(calls, 2)

    def test_schema_v1_task_authority_migrates_to_policy_bound_v3_idempotently(self) -> None:
        session = "task-consent-schema-v1-migration"
        scope = self.task_scope()
        logical_task_id = "logical-schema-v1-migration"
        grant = self.issue_consent(session, logical_task_id, scope)
        attempt = self.register_consent_attempt(
            session,
            grant,
            logical_task_id,
            scope,
            self.attempt_metadata("schema-v1-migration", attempt_number=1),
        )
        self.downgrade_task_authority_to_schema_v1(grant, attempt)

        migrated = ContractStore(self.root)
        migrated_grant = migrated.task_consent_grant(grant["grant_id"])
        migrated_attempt = migrated.task_attempt(attempt["attempt_id"])
        assert migrated_grant is not None and migrated_attempt is not None
        self.assertEqual(migrated_grant["schema_version"], 3)
        self.assertEqual(migrated_attempt["schema_version"], 3)
        self.assertEqual(
            migrated_attempt["git_base_policy_sha256"],
            migrated_grant["git_base_policy_sha256"],
        )
        snapshot = (dict(migrated_grant), dict(migrated_attempt))
        reopened = ContractStore(self.root)
        self.assertEqual(reopened.task_consent_grant(grant["grant_id"]), snapshot[0])
        self.assertEqual(reopened.task_attempt(attempt["attempt_id"]), snapshot[1])

    def test_schema_v2_policy_v1_authority_migrates_to_topology_bound_v3(self) -> None:
        session = "task-consent-schema-v2-migration"
        scope = self.task_scope()
        logical_task_id = "logical-schema-v2-migration"
        grant = self.issue_consent(session, logical_task_id, scope)
        attempt = self.register_consent_attempt(
            session,
            grant,
            logical_task_id,
            scope,
            self.attempt_metadata("schema-v2-migration", attempt_number=1),
        )
        self.downgrade_task_authority_to_schema_v2(grant, attempt)

        migrated = ContractStore(self.root)
        migrated_grant = migrated.task_consent_grant(grant["grant_id"])
        migrated_attempt = migrated.task_attempt(attempt["attempt_id"])
        assert migrated_grant is not None and migrated_attempt is not None
        self.assertEqual(migrated_grant["schema_version"], 3)
        self.assertEqual(migrated_grant["git_base_policy"]["schema_version"], 2)
        self.assertRegex(
            migrated_grant["git_base_policy"]["object_store_topology_sha256"],
            r"^[a-f0-9]{64}$",
        )
        self.assertEqual(migrated_attempt["schema_version"], 3)
        self.assertEqual(
            migrated_attempt["git_base_policy_sha256"],
            migrated_grant["git_base_policy_sha256"],
        )
        snapshot = (dict(migrated_grant), dict(migrated_attempt))
        reopened = ContractStore(self.root)
        self.assertEqual(reopened.task_consent_grant(grant["grant_id"]), snapshot[0])
        self.assertEqual(reopened.task_attempt(attempt["attempt_id"]), snapshot[1])

    def test_schema_v1_attempt_migration_rejects_reversed_time_atomically(self) -> None:
        session = "task-consent-schema-v1-invalid"
        scope = self.task_scope()
        logical_task_id = "logical-schema-v1-invalid"
        grant = self.issue_consent(session, logical_task_id, scope)
        attempt = self.register_consent_attempt(
            session,
            grant,
            logical_task_id,
            scope,
            self.attempt_metadata("schema-v1-invalid", attempt_number=1),
        )
        _, legacy_attempt = self.downgrade_task_authority_to_schema_v1(
            grant, attempt
        )
        legacy_attempt["updated_at"] = (
            datetime.fromisoformat(legacy_attempt["created_at"])
            - timedelta(seconds=1)
        ).isoformat()
        encoded_attempt = json.dumps(
            legacy_attempt, sort_keys=True, separators=(",", ":")
        )
        with sqlite3.connect(self.store.database_path) as connection:
            connection.execute(
                """UPDATE task_attempts
                   SET schema_version = 1, updated_at = ?, authority_sha256 = ?, payload_json = ?
                   WHERE attempt_id = ?""",
                (
                    legacy_attempt["updated_at"],
                    sha256_text(encoded_attempt),
                    encoded_attempt,
                    attempt["attempt_id"],
                ),
            )

        with self.assertRaisesRegex(RuntimeError, "schema-v1 migration"):
            ContractStore(self.root)
        with sqlite3.connect(self.store.database_path) as connection:
            versions = (
                connection.execute(
                    "SELECT schema_version FROM task_consent_grants WHERE grant_id = ?",
                    (grant["grant_id"],),
                ).fetchone()[0],
                connection.execute(
                    "SELECT schema_version FROM task_attempts WHERE attempt_id = ?",
                    (attempt["attempt_id"],),
                ).fetchone()[0],
            )
        self.assertEqual(versions, (1, 1))

    def test_schema_v1_attempt_migration_rejects_out_of_policy_base_atomically(self) -> None:
        session = "task-consent-schema-v1-out-of-policy"
        scope = self.task_scope()
        logical_task_id = "logical-schema-v1-out-of-policy"
        grant = self.issue_consent(session, logical_task_id, scope)
        attempt = self.register_consent_attempt(
            session,
            grant,
            logical_task_id,
            scope,
            self.attempt_metadata("schema-v1-out-of-policy", attempt_number=1),
        )
        legacy_grant, legacy_attempt = (
            self.downgrade_task_authority_to_schema_v1(grant, attempt)
        )
        encoded_grant = json.dumps(
            legacy_grant, sort_keys=True, separators=(",", ":")
        )
        encoded_attempt = json.dumps(
            legacy_attempt, sort_keys=True, separators=(",", ":")
        )
        self._git(
            self.project_root(),
            "commit",
            "-q",
            "--allow-empty",
            "-m",
            "new-migration-anchor",
        )

        with self.assertRaisesRegex(RuntimeError, "schema-v1 migration"):
            ContractStore(self.root)
        with sqlite3.connect(self.store.database_path) as connection:
            versions = (
                connection.execute(
                    "SELECT schema_version FROM task_consent_grants WHERE grant_id = ?",
                    (grant["grant_id"],),
                ).fetchone()[0],
                connection.execute(
                    "SELECT schema_version FROM task_attempts WHERE attempt_id = ?",
                    (attempt["attempt_id"],),
                ).fetchone()[0],
            )
            payloads = (
                connection.execute(
                    "SELECT payload_json FROM task_consent_grants WHERE grant_id = ?",
                    (grant["grant_id"],),
                ).fetchone()[0],
                connection.execute(
                    "SELECT payload_json FROM task_attempts WHERE attempt_id = ?",
                    (attempt["attempt_id"],),
                ).fetchone()[0],
            )
        self.assertEqual(versions, (1, 1))
        self.assertEqual(payloads, (encoded_grant, encoded_attempt))

    def test_task_attempt_requires_bound_continuation_and_verified_checkout(self) -> None:
        session = "task-consent-bound-continuation"
        self.start_high_risk(session)
        scope = self.task_scope()
        grant = self.issue_consent(session, "logical-bound", scope)
        ordinary = self.kernel.start(
            harness="codex",
            session_id=session,
            turn_id="unrelated",
            prompt="Edit and commit README.md instead.",
        )
        with self.assertRaisesRegex(ValueError, "continuation"):
            self.kernel.register_task_attempt(
                grant_id=grant["grant_id"],
                logical_task_id="logical-bound",
                scope=scope,
                expected_grant_revision=grant["revision"],
                attempt=self.attempt_metadata("unrelated", attempt_number=1),
                continuation_contract_id=ordinary["contract_id"],
            )

        dirty_attempt = self.attempt_metadata("dirty", attempt_number=1)
        Path(dirty_attempt["worktree_path"], "README.md").write_text(
            "dirty\n", encoding="utf-8"
        )
        continuation = self.consent_prompt(
            session, "logical-bound", scope, continuation=True
        )
        with self.assertRaisesRegex(ValueError, "clean"):
            self.kernel.register_task_attempt(
                grant_id=grant["grant_id"],
                logical_task_id="logical-bound",
                scope=scope,
                expected_grant_revision=grant["revision"],
                attempt=dirty_attempt,
                continuation_contract_id=continuation["contract_id"],
            )

        other = self.root / "other-repository"
        other.mkdir()
        self._git(other, "init", "-q", "-b", "main")
        self._git(other, "config", "user.name", "Kernel Tests")
        self._git(other, "config", "user.email", "kernel-tests@example.invalid")
        (other / "README.md").write_text("other\n", encoding="utf-8")
        self._git(other, "add", ".")
        self._git(other, "commit", "-q", "-m", "other")
        other_attempt = self.attempt_metadata("other", attempt_number=1)
        other_attempt.update(
            {
                "worktree_path": str(other.resolve()),
                "branch": self._git(other, "branch", "--show-current"),
                "base_commit": self._git(other, "rev-parse", "HEAD"),
                "base_tree": self._git(other, "rev-parse", "HEAD^{tree}"),
            }
        )
        continuation = self.consent_prompt(
            session, "logical-bound", scope, continuation=True
        )
        with self.assertRaisesRegex(ValueError, "repository"):
            self.kernel.register_task_attempt(
                grant_id=grant["grant_id"],
                logical_task_id="logical-bound",
                scope=scope,
                expected_grant_revision=grant["revision"],
                attempt=other_attempt,
                continuation_contract_id=continuation["contract_id"],
            )


    def test_task_consent_survives_failure_worker_replacement_and_context_compaction(self) -> None:
        session = "task-consent-continuity"
        contract = self.start_high_risk(session)
        logical_task_id = "logical-task-continuity"
        scope = self.task_scope()
        grant = self.issue_consent(session, logical_task_id, scope)

        first = self.register_consent_attempt(
            session,
            grant,
            logical_task_id,
            scope,
            self.attempt_metadata("first", attempt_number=1),
        )
        failed = self.kernel.set_task_attempt_state(
            first["attempt_id"], "failed", expected_revision=first["revision"]
        )
        self.assertEqual(failed["state"], "failed")
        active = self.kernel.task_grant_status(grant["grant_id"])
        self.assertEqual(active["state"], "active")

        second = self.register_consent_attempt(
            session,
            active,
            logical_task_id,
            scope,
            self.attempt_metadata("replacement", attempt_number=2),
        )
        after_replacement = self.kernel.task_grant_status(grant["grant_id"])
        compacted = self.register_consent_attempt(
            session,
            after_replacement,
            logical_task_id,
            scope,
            self.attempt_metadata(
                "compacted", attempt_number=3, context_generation=1
            ),
        )

        attempts = self.store.list_task_attempts(grant["grant_id"])
        self.assertEqual([item["attempt_id"] for item in attempts], [
            first["attempt_id"], second["attempt_id"], compacted["attempt_id"]
        ])
        self.assertEqual(len({item["control_plane_task_id_sha256"] for item in attempts}), 3)
        self.assertEqual(len({item["worker_runtime_id_sha256"] for item in attempts}), 3)
        self.assertEqual({item["logical_task_id"] for item in attempts}, {logical_task_id})
        self.assertEqual({item["scope_sha256"] for item in attempts}, {grant["scope_sha256"]})
        self.assertEqual(self.kernel.task_grant_status(grant["grant_id"])["state"], "active")

        self.verify_everything(session, contract)
        decision = self.kernel.finalize(
            "codex", session, self.kernel.render_report("codex", session)
        )
        self.assertTrue(decision.allowed)
        self.assertEqual(self.kernel.task_grant_status(grant["grant_id"])["state"], "closed")

    def test_failed_continuation_contract_does_not_close_task_consent(self) -> None:
        session = "task-consent-failed-contract"
        self.start_high_risk(session)
        scope = self.task_scope()
        grant = self.issue_consent(session, "logical-failed-contract", scope)
        attempt = self.register_consent_attempt(
            session,
            grant,
            "logical-failed-contract",
            scope,
            self.attempt_metadata("failed-contract", attempt_number=1),
        )
        failed = self.kernel.set_task_attempt_state(
            attempt["attempt_id"], "failed", expected_revision=attempt["revision"]
        )
        self.assertEqual(failed["state"], "failed")

        current = self.store.load("codex", session)
        assert current is not None
        for requirement in current["requirements"]:
            self.kernel.set_requirement_state(
                "codex",
                session,
                requirement["id"],
                "failed",
                "fixture:safe-attempt-failure",
            )
        self.kernel.set_terminal(
            "codex", session, "failed", "fixture:safe-attempt-failure"
        )
        decision = self.kernel.finalize(
            "codex", session, self.kernel.render_report("codex", session)
        )

        self.assertTrue(decision.allowed)
        self.assertEqual(
            self.kernel.task_grant_status(grant["grant_id"])["state"], "active"
        )

    def test_task_consent_fails_closed_for_scope_identity_revision_and_replay(self) -> None:
        session = "task-consent-negative"
        self.start_high_risk(session)
        scope = self.task_scope()
        grant = self.issue_consent(session, "logical-negative", scope)
        widened = self.task_scope(
            owned_paths_relative_to_project=[
                "src/agent_completion/kernel.py",
                "src/agent_completion/store.py",
            ]
        )
        narrowed = self.task_scope(allowed_local_action_classes=["local_inspection"])
        self.assertFalse(self.kernel.evaluate_task_consent(
            grant_id=grant["grant_id"], logical_task_id="logical-negative",
            scope=widened, expected_revision=grant["revision"],
        )["allowed"])
        self.assertFalse(self.kernel.evaluate_task_consent(
            grant_id=grant["grant_id"], logical_task_id="logical-negative",
            scope=narrowed, expected_revision=grant["revision"],
        )["allowed"])
        self.assertFalse(self.kernel.evaluate_task_consent(
            grant_id=grant["grant_id"], logical_task_id="another-logical-task",
            scope=scope, expected_revision=grant["revision"],
        )["allowed"])
        self.assertFalse(self.kernel.evaluate_task_consent(
            grant_id="G" + "0" * 16, logical_task_id="logical-negative",
            scope=scope, expected_revision=grant["revision"],
        )["allowed"])
        with self.assertRaisesRegex(ValueError, "stale grant revision"):
            continuation = self.consent_prompt(
                session, "logical-negative", scope, continuation=True
            )
            self.kernel.register_task_attempt(
                grant_id=grant["grant_id"], logical_task_id="logical-negative",
                scope=scope, expected_grant_revision=grant["revision"] + 1,
                attempt=self.attempt_metadata("stale", attempt_number=1),
                continuation_contract_id=continuation["contract_id"],
            )
        attempt = self.register_consent_attempt(
            session,
            grant,
            "logical-negative",
            scope,
            self.attempt_metadata("once", attempt_number=1),
        )
        with self.assertRaisesRegex(ValueError, "attempt identity was already registered"):
            replay = self.attempt_metadata("once", attempt_number=1)
            replay["attempt_id"] = attempt["attempt_id"]
            continuation = self.consent_prompt(
                session, "logical-negative", scope, continuation=True
            )
            self.kernel.register_task_attempt(
                grant_id=grant["grant_id"], logical_task_id="logical-negative",
                scope=scope,
                expected_grant_revision=self.kernel.task_grant_status(grant["grant_id"])["revision"],
                attempt=replay,
                continuation_contract_id=continuation["contract_id"],
            )
        current = self.kernel.task_grant_status(grant["grant_id"])
        revoked = self.kernel.revoke_task_consent_grant(
            grant["grant_id"], expected_revision=current["revision"], reason="scope changed"
        )
        self.assertEqual(revoked["state"], "revoked")
        self.assertFalse(self.kernel.evaluate_task_consent(
            grant_id=grant["grant_id"], logical_task_id="logical-negative",
            scope=scope, expected_revision=revoked["revision"],
        )["allowed"])

    def test_task_scope_canonicalization_is_exact_and_rejects_ambiguity(self) -> None:
        session = "task-consent-canonicalization"
        self.start_high_risk(session)
        scope = self.task_scope()
        reordered = dict(scope)
        reordered["allowed_local_action_classes"] = list(
            reversed(scope["allowed_local_action_classes"])
        )
        grant = self.issue_consent(session, "logical-canonical", scope)
        decision = self.kernel.evaluate_task_consent(
            grant_id=grant["grant_id"], logical_task_id="logical-canonical",
            scope=reordered, expected_revision=grant["revision"],
        )
        self.assertTrue(decision["allowed"])
        for malformed in (
            self.task_scope(unknown_field=True),
            self.task_scope(owned_paths_relative_to_project=["../escape"]),
            self.task_scope(owned_paths_relative_to_project=["src//agent_completion/kernel.py"]),
            self.task_scope(explicit_zero_gated_effects=False),
            self.task_scope(allowed_local_action_classes=["external_send"]),
        ):
            with self.subTest(malformed=malformed):
                with self.assertRaises(ValueError):
                    self.kernel.evaluate_task_consent(
                        grant_id=grant["grant_id"], logical_task_id="logical-canonical",
                        scope=malformed, expected_revision=grant["revision"],
                    )

    def test_task_scope_uses_real_case_unicode_and_symlink_semantics(self) -> None:
        session = "task-consent-filesystem-aliases"
        self.start_high_risk(session)
        project = self.project_root()
        lower = project / "readme.md"
        case_aliases = lower.exists() and os.path.samefile(project / "README.md", lower)
        case_scope = self.task_scope(
            owned_paths_relative_to_project=["README.md"],
            read_only_paths_relative_to_project=["readme.md"],
        )
        if case_aliases:
            with self.assertRaisesRegex(ValueError, "ambiguous|canonical"):
                task_scope_sha256(case_scope)
            with self.assertRaisesRegex(ValueError, "ambiguous|canonical"):
                task_scope_sha256(
                    self.task_scope(
                        owned_paths_relative_to_project=["NeverExists.txt"],
                        read_only_paths_relative_to_project=["neverexists.txt"],
                    )
                )
            with self.assertRaisesRegex(ValueError, "ambiguous|canonical"):
                task_scope_sha256(
                    self.task_scope(
                        owned_paths_relative_to_project=[
                            "FutureDirectory/NeverExists.txt"
                        ],
                        read_only_paths_relative_to_project=[
                            "futuredirectory/neverexists.txt"
                        ],
                    )
                )
            with self.assertRaisesRegex(ValueError, "ambiguous|canonical"):
                task_scope_sha256(
                    self.task_scope(
                        owned_paths_relative_to_project=["README.md/Future.txt"],
                        read_only_paths_relative_to_project=["readme.md/Other.txt"],
                    )
                )
            self.assertRegex(
                task_scope_sha256(
                    self.task_scope(
                        owned_paths_relative_to_project=["NeverExists.txt"],
                        read_only_paths_relative_to_project=["DifferentNewFile.txt"],
                    )
                ),
                r"^[a-f0-9]{64}$",
            )
        else:
            lower.write_text("distinct case-sensitive file\n", encoding="utf-8")
            self._git(project, "add", "readme.md")
            self._git(project, "commit", "-q", "-m", "case-sensitive fixture")
            self.assertRegex(task_scope_sha256(case_scope), r"^[a-f0-9]{64}$")

        alias = project / "README-link.md"
        alias.symlink_to(project / "README.md")
        self._git(project, "add", "README-link.md")
        self._git(project, "commit", "-q", "-m", "symlink fixture")
        with self.assertRaisesRegex(ValueError, "symlink"):
            task_scope_sha256(
                self.task_scope(
                    owned_paths_relative_to_project=["README-link.md"],
                    read_only_paths_relative_to_project=[],
                )
            )

        composed = "e\N{COMBINING ACUTE ACCENT}vidence.txt"
        normalized = "\N{LATIN SMALL LETTER E WITH ACUTE}vidence.txt"
        with self.assertRaisesRegex(ValueError, "normalization|ambiguous"):
            task_scope_sha256(
                self.task_scope(
                    owned_paths_relative_to_project=[composed],
                    read_only_paths_relative_to_project=[normalized],
                )
            )

    def test_any_successful_linked_continuation_closes_overlapping_attempts(self) -> None:
        origin_session = "task-consent-overlapping-origin"
        scope = self.task_scope()
        logical_task_id = "logical-overlapping-success"
        grant = self.issue_consent(origin_session, logical_task_id, scope)

        first_session = "task-consent-overlapping-first"
        first_contract = self.consent_prompt(
            first_session, logical_task_id, scope, continuation=True
        )
        first = self.kernel.register_task_attempt(
            grant_id=grant["grant_id"],
            logical_task_id=logical_task_id,
            scope=scope,
            expected_grant_revision=grant["revision"],
            attempt=self.attempt_metadata("overlap-first", attempt_number=1),
            continuation_contract_id=first_contract["contract_id"],
        )
        after_first = self.kernel.task_grant_status(grant["grant_id"])

        second_session = "task-consent-overlapping-second"
        second_contract = self.consent_prompt(
            second_session, logical_task_id, scope, continuation=True
        )
        second = self.kernel.register_task_attempt(
            grant_id=grant["grant_id"],
            logical_task_id=logical_task_id,
            scope=scope,
            expected_grant_revision=after_first["revision"],
            attempt=self.attempt_metadata("overlap-second", attempt_number=2),
            continuation_contract_id=second_contract["contract_id"],
        )
        self.assertNotEqual(first["attempt_id"], second["attempt_id"])

        self.verify_everything(first_session, first_contract)
        decision = self.kernel.finalize(
            "codex",
            first_session,
            self.kernel.render_report("codex", first_session),
        )
        self.assertTrue(decision.allowed)
        closed = self.kernel.task_grant_status(grant["grant_id"])
        self.assertEqual(closed["state"], "closed")
        self.assertFalse(
            self.kernel.evaluate_task_consent(
                grant_id=grant["grant_id"],
                logical_task_id=logical_task_id,
                scope=scope,
                expected_revision=closed["revision"],
            )["allowed"]
        )

    def test_restart_reconciles_active_grant_left_after_linked_success(self) -> None:
        scope = self.task_scope()
        logical_task_id = "logical-restart-reconciliation"
        grant = self.issue_consent(
            "restart-origin", logical_task_id, scope
        )
        continuation = self.consent_prompt(
            "restart-attempt", logical_task_id, scope, continuation=True
        )
        self.kernel.register_task_attempt(
            grant_id=grant["grant_id"],
            logical_task_id=logical_task_id,
            scope=scope,
            expected_grant_revision=grant["revision"],
            attempt=self.attempt_metadata("restart-residue", attempt_number=1),
            continuation_contract_id=continuation["contract_id"],
        )
        self.verify_everything("restart-attempt", continuation)
        self.assertTrue(
            self.kernel.finalize(
                "codex",
                "restart-attempt",
                self.kernel.render_report("codex", "restart-attempt"),
            ).allowed
        )
        closed = self.kernel.task_grant_status(grant["grant_id"])
        self.assertEqual(closed["state"], "closed")

        residue = dict(closed)
        residue["state"] = "active"
        residue["revision"] += 1
        residue["updated_at"] = datetime.now(timezone.utc).isoformat()
        residue["closed_at"] = None
        residue.pop("state_reason", None)
        payload = json.dumps(residue, sort_keys=True, separators=(",", ":"))
        with sqlite3.connect(self.store.database_path) as connection:
            connection.execute(
                """UPDATE task_consent_grants
                   SET state = 'active', revision = ?, updated_at = ?,
                       authority_sha256 = ?, payload_json = ?
                   WHERE grant_id = ?""",
                (
                    residue["revision"],
                    residue["updated_at"],
                    sha256_text(payload),
                    payload,
                    grant["grant_id"],
                ),
            )

        reopened = ContractStore(self.root)
        reconciled = reopened.task_consent_grant(grant["grant_id"])
        assert reconciled is not None
        self.assertEqual(reconciled["state"], "closed")
        self.assertEqual(reconciled["revision"], residue["revision"] + 1)

    def test_legacy_task_authority_migration_rejects_widened_action_classes_atomically(self) -> None:
        legacy_root = self.root / "legacy-task-authority"
        legacy_store = ContractStore(legacy_root)
        legacy_kernel = CompletionKernel(legacy_store, mode="hybrid")
        session = "legacy-task-authority"
        scope = self.task_scope(allowed_local_action_classes=["local_inspection"])
        contract = legacy_kernel.start(
            harness="codex",
            session_id=session,
            prompt=(
                "Approve task consent logical-legacy-authority scope "
                f"{task_scope_sha256(scope)}."
            ),
        )
        grant = legacy_kernel.issue_task_consent_grant(
            "codex",
            session,
            logical_task_id="logical-legacy-authority",
            scope=scope,
            approved_by="Drew",
            evidence=f"prompt_hash:{contract['prompt_hash']}",
        )
        with sqlite3.connect(legacy_store.database_path) as connection:
            payload = json.loads(
                connection.execute(
                    "SELECT payload_json FROM task_consent_grants WHERE grant_id = ?",
                    (grant["grant_id"],),
                ).fetchone()[0]
            )
            payload["allowed_local_action_classes"] = ["external_send"]
            connection.execute(
                "UPDATE task_consent_grants SET payload_json = ? WHERE grant_id = ?",
                (
                    json.dumps(payload, sort_keys=True, separators=(",", ":")),
                    grant["grant_id"],
                ),
            )
            connection.execute(
                "ALTER TABLE task_consent_grants DROP COLUMN authority_sha256"
            )

        with self.assertRaisesRegex(RuntimeError, "legacy|authority|migration"):
            ContractStore(legacy_root)
        with sqlite3.connect(legacy_store.database_path) as connection:
            columns = {
                row[1]
                for row in connection.execute("PRAGMA table_info(task_consent_grants)")
            }
        self.assertNotIn("authority_sha256", columns)

    def test_legacy_task_authority_migration_rejects_malformed_matrix_atomically(self) -> None:
        cases = (
            ("unknown-grant-field", False),
            ("invalid-grant-lifecycle", False),
            ("malformed-grant-json", False),
            ("unknown-attempt-field", True),
            ("contradictory-continuation", True),
        )
        for index, (case, with_attempt) in enumerate(cases, start=1):
            with self.subTest(case=case):
                root = self.root / f"legacy-malformed-{index}"
                store = ContractStore(root)
                kernel = CompletionKernel(store, mode="hybrid")
                scope = self.task_scope()
                logical_task_id = f"logical-legacy-malformed-{index}"
                session = f"legacy-malformed-{index}"
                approval = kernel.start(
                    harness="codex",
                    session_id=session,
                    prompt=(
                        f"Approve task consent {logical_task_id} scope "
                        f"{task_scope_sha256(scope)}."
                    ),
                )
                grant = kernel.issue_task_consent_grant(
                    "codex",
                    session,
                    logical_task_id=logical_task_id,
                    scope=scope,
                    approved_by="Drew",
                    evidence=f"prompt_hash:{approval['prompt_hash']}",
                )
                attempt = None
                if with_attempt:
                    continuation = kernel.start(
                        harness="codex",
                        session_id=session,
                        turn_id=f"continue-{index}",
                        prompt=self.continuation_prompt_text(
                            grant, logical_task_id, scope
                        ),
                    )
                    attempt = kernel.register_task_attempt(
                        grant_id=grant["grant_id"],
                        logical_task_id=logical_task_id,
                        scope=scope,
                        expected_grant_revision=grant["revision"],
                        attempt=self.attempt_metadata(
                            f"legacy-malformed-{index}", attempt_number=1
                        ),
                        continuation_contract_id=continuation["contract_id"],
                    )

                with sqlite3.connect(store.database_path) as connection:
                    if case in {
                        "unknown-grant-field",
                        "invalid-grant-lifecycle",
                        "malformed-grant-json",
                    }:
                        payload_text = connection.execute(
                            "SELECT payload_json FROM task_consent_grants WHERE grant_id = ?",
                            (grant["grant_id"],),
                        ).fetchone()[0]
                        if case == "malformed-grant-json":
                            replacement = "{"
                        else:
                            payload = json.loads(payload_text)
                            if case == "unknown-grant-field":
                                payload["untrusted_extension"] = True
                            else:
                                payload["state"] = "closed"
                                payload["closed_at"] = None
                                connection.execute(
                                    "UPDATE task_consent_grants SET state = 'closed' WHERE grant_id = ?",
                                    (grant["grant_id"],),
                                )
                            replacement = json.dumps(
                                payload, sort_keys=True, separators=(",", ":")
                            )
                        connection.execute(
                            "UPDATE task_consent_grants SET payload_json = ? WHERE grant_id = ?",
                            (replacement, grant["grant_id"]),
                        )
                    else:
                        assert attempt is not None
                        payload_text = connection.execute(
                            "SELECT payload_json FROM task_attempts WHERE attempt_id = ?",
                            (attempt["attempt_id"],),
                        ).fetchone()[0]
                        payload = json.loads(payload_text)
                        if case == "unknown-attempt-field":
                            payload["untrusted_extension"] = True
                        else:
                            payload["continuation_prompt_hash"] = "0" * 64
                        connection.execute(
                            "UPDATE task_attempts SET payload_json = ? WHERE attempt_id = ?",
                            (
                                json.dumps(
                                    payload, sort_keys=True, separators=(",", ":")
                                ),
                                attempt["attempt_id"],
                            ),
                        )
                    connection.execute(
                        "ALTER TABLE task_consent_grants DROP COLUMN authority_sha256"
                    )
                    connection.execute(
                        "ALTER TABLE task_attempts DROP COLUMN authority_sha256"
                    )

                with self.assertRaisesRegex(RuntimeError, "legacy|authority|migration"):
                    ContractStore(root)
                with sqlite3.connect(store.database_path) as connection:
                    for table in ("task_consent_grants", "task_attempts"):
                        columns = {
                            row[1]
                            for row in connection.execute(
                                f"PRAGMA table_info({table})"
                            )
                        }
                        self.assertNotIn("authority_sha256", columns)

    def test_task_grant_lifecycle_matrix_rejects_contradictory_legacy_authority_atomically(self) -> None:
        terminal_fields = ("revoked_at", "closed_at", "expired_at")
        cases = {
            "active-revoked": {"revoked_at": "terminal"},
            "active-closed": {"closed_at": "terminal"},
            "active-expired": {
                "expires_at": "terminal",
                "expired_at": "terminal",
            },
            "revoked-missing": {"state": "revoked"},
            "revoked-closed": {
                "state": "revoked",
                "revoked_at": "terminal",
                "closed_at": "terminal",
            },
            "revoked-expired": {
                "state": "revoked",
                "expires_at": "terminal",
                "revoked_at": "terminal",
                "expired_at": "terminal",
            },
            "closed-missing": {"state": "closed"},
            "closed-revoked": {
                "state": "closed",
                "closed_at": "terminal",
                "revoked_at": "terminal",
            },
            "closed-expired": {
                "state": "closed",
                "expires_at": "terminal",
                "closed_at": "terminal",
                "expired_at": "terminal",
            },
            "expired-missing-transition": {
                "state": "expired",
                "expires_at": "terminal",
            },
            "expired-missing-expiry": {
                "state": "expired",
                "expired_at": "terminal",
            },
            "expired-revoked": {
                "state": "expired",
                "expires_at": "terminal",
                "expired_at": "terminal",
                "revoked_at": "terminal",
            },
            "expired-closed": {
                "state": "expired",
                "expires_at": "terminal",
                "expired_at": "terminal",
                "closed_at": "terminal",
            },
            "expired-before-configured-expiry": {
                "state": "expired",
                "expires_at": "future",
                "expired_at": "terminal",
            },
            "updated-before-created": {"updated_at": "past"},
            "transition-before-created": {
                "state": "revoked",
                "revoked_at": "past",
            },
            "transition-after-updated": {
                "state": "revoked",
                "revoked_at": "future",
            },
            "expiry-before-created": {"expires_at": "past"},
        }
        for index, (case, changes) in enumerate(cases.items(), start=1):
            with self.subTest(case=case):
                root = self.root / f"legacy-lifecycle-{index}"
                store = ContractStore(root)
                kernel = CompletionKernel(store, mode="hybrid")
                scope = self.task_scope()
                logical_task_id = f"logical-lifecycle-{index}"
                grant = kernel.issue_task_consent_grant(
                    "codex",
                    f"legacy-lifecycle-{index}",
                    logical_task_id=logical_task_id,
                    scope=scope,
                    approved_by="Drew",
                    evidence=(
                        "prompt_hash:"
                        + kernel.start(
                            harness="codex",
                            session_id=f"legacy-lifecycle-{index}",
                            prompt=(
                                f"Approve task consent {logical_task_id} scope "
                                f"{task_scope_sha256(scope)}."
                            ),
                        )["prompt_hash"]
                    ),
                )
                created = datetime.fromisoformat(grant["created_at"])
                replacements = {
                    "past": (created - timedelta(seconds=1)).isoformat(),
                    "terminal": grant["updated_at"],
                    "future": (datetime.now(timezone.utc) + timedelta(days=1)).isoformat(),
                }
                payload = dict(grant)
                payload["expired_at"] = None
                for field in terminal_fields:
                    payload.setdefault(field, None)
                for field, value in changes.items():
                    payload[field] = replacements.get(value, value)
                with sqlite3.connect(store.database_path) as connection:
                    connection.execute(
                        """UPDATE task_consent_grants
                           SET state = ?, updated_at = ?, payload_json = ?
                           WHERE grant_id = ?""",
                        (
                            payload["state"],
                            payload["updated_at"],
                            json.dumps(payload, sort_keys=True, separators=(",", ":")),
                            grant["grant_id"],
                        ),
                    )
                    connection.execute(
                        "ALTER TABLE task_consent_grants DROP COLUMN authority_sha256"
                    )

                with self.assertRaisesRegex(RuntimeError, "legacy|authority|migration"):
                    ContractStore(root)
                with sqlite3.connect(store.database_path) as connection:
                    columns = {
                        row[1]
                        for row in connection.execute(
                            "PRAGMA table_info(task_consent_grants)"
                        )
                    }
                self.assertNotIn("authority_sha256", columns)

    def test_task_grant_lifecycle_is_validated_on_create_read_and_evaluation(self) -> None:
        scope = self.task_scope()
        grant = self.issue_consent("lifecycle-runtime", "logical-lifecycle-runtime", scope)
        contradictory = dict(grant)
        contradictory["revoked_at"] = contradictory["updated_at"]
        payload = json.dumps(contradictory, sort_keys=True, separators=(",", ":"))
        with sqlite3.connect(self.store.database_path) as connection:
            connection.execute(
                """UPDATE task_consent_grants
                   SET authority_sha256 = ?, payload_json = ? WHERE grant_id = ?""",
                (sha256_text(payload), payload, grant["grant_id"]),
            )
        with self.assertRaisesRegex(ValueError, "lifecycle"):
            self.store.task_consent_grant(grant["grant_id"])
        decision = self.kernel.evaluate_task_consent(
            grant_id=grant["grant_id"],
            logical_task_id="logical-lifecycle-runtime",
            scope=scope,
            expected_revision=grant["revision"],
        )
        self.assertFalse(decision["allowed"])
        self.assertIn("invalid", decision["reason"])

        create_grant = self.issue_consent(
            "lifecycle-create-source", "logical-lifecycle-create-source", scope
        )
        with sqlite3.connect(self.store.database_path) as connection:
            connection.execute(
                "DELETE FROM task_consent_grants WHERE grant_id = ?",
                (create_grant["grant_id"],),
            )
        create_grant["revoked_at"] = create_grant["updated_at"]
        with self.assertRaisesRegex(ValueError, "lifecycle"):
            self.store.create_task_consent_grant(create_grant)
        self.assertIsNone(self.store.task_consent_grant(create_grant["grant_id"]))

    def test_valid_legacy_task_authority_migration_is_durable_and_idempotent(self) -> None:
        scope = self.task_scope()
        logical_task_id = "logical-valid-legacy-authority"
        grant = self.issue_consent("valid-legacy", logical_task_id, scope)
        attempt = self.register_consent_attempt(
            "valid-legacy",
            grant,
            logical_task_id,
            scope,
            self.attempt_metadata("valid-legacy", attempt_number=1),
        )
        with sqlite3.connect(self.store.database_path) as connection:
            connection.execute(
                "ALTER TABLE task_consent_grants DROP COLUMN authority_sha256"
            )
            connection.execute(
                "ALTER TABLE task_attempts DROP COLUMN authority_sha256"
            )

        migrated = ContractStore(self.root)
        migrated_grant = migrated.task_consent_grant(grant["grant_id"])
        migrated_attempt = migrated.task_attempt(attempt["attempt_id"])
        assert migrated_grant is not None
        assert migrated_attempt is not None
        first_snapshot = (
            migrated_grant["revision"],
            migrated_grant["state"],
            migrated_attempt["revision"],
            migrated_attempt["state"],
        )
        reopened = ContractStore(self.root)
        reopened_grant = reopened.task_consent_grant(grant["grant_id"])
        reopened_attempt = reopened.task_attempt(attempt["attempt_id"])
        assert reopened_grant is not None
        assert reopened_attempt is not None
        self.assertEqual(
            (
                reopened_grant["revision"],
                reopened_grant["state"],
                reopened_attempt["revision"],
                reopened_attempt["state"],
            ),
            first_snapshot,
        )

    def test_legacy_contract_and_action_approval_survive_store_migration(self) -> None:
        session = "legacy-migration"
        self.kernel.start(
            harness="codex", session_id=session, prompt="Send the exact message"
        )
        transaction = self.kernel.begin_action_transaction(
            "codex", session, action_type="external_message", channel="email",
            active_identity="fixture-account", target="fixture-target",
            payload_hash="a" * 64, expected_readback_hash="b" * 64,
        )
        approval = self.kernel.start(
            harness="codex", session_id=session, turn_id="approve",
            prompt=f"Approve action {transaction['transaction_id']} payload {'a' * 64}",
        )
        self.kernel.authorize_action(
            "codex", session, "external_message", "Drew",
            f"prompt_hash:{approval['prompt_hash']}", "a" * 64,
        )
        before = self.store.load("codex", session)

        migrated_store = ContractStore(self.root)
        after = migrated_store.load("codex", session)
        self.assertEqual(after, before)
        self.assertEqual(after["action_transactions"][0]["status"], "authorized")
        self.assertEqual(len(after["authorizations"]), 1)
        self.assertEqual(migrated_store.list_task_attempts("G" + "0" * 16), [])

    def test_task_consent_authority_detects_payload_row_and_attempt_tamper(self) -> None:
        session = "task-consent-authority-integrity"
        self.start_high_risk(session)
        scope = self.task_scope()
        grant = self.issue_consent(session, "logical-integrity-payload", scope)
        widened = self.task_scope(
            owned_paths_relative_to_project=[
                "src/agent_completion/kernel.py",
                "src/agent_completion/store.py",
            ]
        )
        with sqlite3.connect(self.store.database_path) as connection:
            payload = json.loads(connection.execute(
                "SELECT payload_json FROM task_consent_grants WHERE grant_id = ?",
                (grant["grant_id"],),
            ).fetchone()[0])
            payload["canonical_scope"] = widened
            payload["scope_sha256"] = task_scope_sha256(widened)
            connection.execute(
                "UPDATE task_consent_grants SET payload_json = ? WHERE grant_id = ?",
                (json.dumps(payload, sort_keys=True, separators=(",", ":")), grant["grant_id"]),
            )
        decision = self.kernel.evaluate_task_consent(
            grant_id=grant["grant_id"],
            logical_task_id="logical-integrity-payload",
            scope=widened,
            expected_revision=grant["revision"],
        )
        self.assertFalse(decision["allowed"])
        self.assertIn("authority is invalid", decision["reason"])

        grant = self.issue_consent(session, "logical-integrity-row", scope)
        with sqlite3.connect(self.store.database_path) as connection:
            connection.execute(
                "UPDATE task_consent_grants SET logical_task_id = ? WHERE grant_id = ?",
                ("logical-row-tampered", grant["grant_id"]),
            )
        with self.assertRaisesRegex(ValueError, "integrity|disagree"):
            self.kernel.task_grant_status(grant["grant_id"])

        grant = self.issue_consent(session, "logical-integrity-attempt", scope)
        attempt = self.register_consent_attempt(
            session,
            grant,
            "logical-integrity-attempt",
            scope,
            self.attempt_metadata("integrity", attempt_number=1),
        )
        with sqlite3.connect(self.store.database_path) as connection:
            payload = json.loads(connection.execute(
                "SELECT payload_json FROM task_attempts WHERE attempt_id = ?",
                (attempt["attempt_id"],),
            ).fetchone()[0])
            payload["role"] = "tampered-role"
            connection.execute(
                "UPDATE task_attempts SET payload_json = ? WHERE attempt_id = ?",
                (json.dumps(payload, sort_keys=True, separators=(",", ":")), attempt["attempt_id"]),
            )
        with self.assertRaisesRegex(ValueError, "integrity|disagree"):
            self.store.task_attempt(attempt["attempt_id"])

    def test_uncertain_action_retry_requires_transaction_bound_non_occurrence(self) -> None:
        session = "uncertain-retry"
        self.kernel.start(harness="codex", session_id=session, prompt="Send the message")
        expected = self.root / "expected-readback.json"
        expected.write_text('{"sent": true}', encoding="utf-8")
        expected_hash = hashlib.sha256(expected.read_bytes()).hexdigest()
        transaction = self.kernel.begin_action_transaction(
            "codex", session, action_type="external_message", channel="email",
            active_identity="fixture-account", target="fixture-target",
            payload_hash="c" * 64, expected_readback_hash=expected_hash,
        )
        approval = self.kernel.start(
            harness="codex", session_id=session, turn_id="approve-uncertain",
            prompt=f"Approve action {transaction['transaction_id']} payload {'c' * 64}",
        )
        self.kernel.authorize_action(
            "codex", session, "external_message", "Drew",
            f"prompt_hash:{approval['prompt_hash']}", "c" * 64,
        )
        binding = self.kernel.claim_action_execution(
            "codex", session, "external_message", "c" * 64, "uncertain-first"
        )
        uncertain = self.kernel.record_action_execution(
            "codex", session, "external_message", "c" * 64, "d" * 64,
            success=False, outcome="uncertain",
            transaction_id=binding["transaction_id"],
            lease_id=binding["lease_id"],
            execution_token="uncertain-first",
        )
        with self.assertRaises(ValueError):
            self.kernel.record_action_execution(
                "codex", session, "external_message", "c" * 64, "e" * 64,
                success=True,
                transaction_id=binding["transaction_id"],
                lease_id=binding["lease_id"],
                execution_token="uncertain-first",
            )
        with self.assertRaises(ValueError):
            self.kernel.prepare_action_retry(
                "codex", session, transaction["transaction_id"],
                basis="independently_confirmed_non_occurrence", evidence="fixture:none",
            )
        retried = self.kernel.prepare_action_retry(
            "codex", session, transaction["transaction_id"],
            basis="independently_confirmed_non_occurrence",
        )
        self.assertEqual(retried["status"], "authorized_pending_execution")
        self.assertEqual(len(retried["execution_leases"]), 2)
        self.assertEqual(len(self.retry_verifier.calls), 1)
        self.assertRegex(retried["retry_evidence"][-1]["readback_sha256"], r"^[a-f0-9]{64}$")
        current = self.kernel.status("codex", session)
        self.assertEqual(validate_contract(current), [])
        missing_digest = json.loads(json.dumps(current))
        del missing_digest["action_transactions"][0]["retry_evidence"][0]["readback_sha256"]
        self.assertTrue(
            any(
                "invalid action retry evidence readback digest" in error
                for error in validate_contract(missing_digest)
            )
        )
        retry_tampering = {
            "schema_version": 2,
            "verifier_id": "fixture.other-verifier",
            "source_id": "fixture.other-source",
            "request_sha256": "0" * 64,
            "transaction_id": "A" + "0" * 16,
            "logical_effect_sha256": "0" * 64,
            "payload_sha256": "0" * 64,
            "prior_lease_id": "L" + "0" * 16,
            "prior_execution_attempt_sha256": "0" * 64,
            "prior_executed_at": "2000-01-01T00:00:00+00:00",
            "idempotency_contract": "provider_enforced_exact_key",
            "observed_at": "2000-01-01T00:00:00+00:00",
            "conclusion": "provider_will_deduplicate",
            "recorded_at": "not-a-timestamp",
        }
        for field, value in retry_tampering.items():
            with self.subTest(stored_retry_field=field):
                changed = json.loads(json.dumps(current))
                changed["action_transactions"][0]["retry_evidence"][0][field] = value
                self.assertTrue(validate_contract(changed))
        equal_observation = json.loads(json.dumps(current))
        equal_retry = equal_observation["action_transactions"][0]["retry_evidence"][0]
        equal_retry["observed_at"] = equal_retry["prior_executed_at"]
        self.assertTrue(
            any(
                "invalid action retry evidence timestamps" in error
                for error in validate_contract(equal_observation)
            )
        )
        for field, value in {
            "actor_id": "fixture.other-verifier",
            "artifact_hash": "0" * 64,
            "independent": False,
            "verified_source": False,
            "evidence": "internal:caller-assertion",
        }.items():
            with self.subTest(stored_provenance_field=field):
                changed = json.loads(json.dumps(current))
                changed["evidence_records"][-1][field] = value
                self.assertTrue(validate_contract(changed))
        self.claim_and_record_action(
            session,
            "external_message",
            "c" * 64,
            "f" * 64,
            success=True,
            invocation_id="uncertain-retry",
        )
        self.kernel.record_action_readback(
            "codex", session, transaction["transaction_id"], expected_hash,
            f"file:{expected}",
        )
        with self.assertRaises(ValueError):
            self.kernel.prepare_action_retry(
                "codex", session, transaction["transaction_id"],
                basis="independently_confirmed_non_occurrence",
            )
        current = self.kernel.status("codex", session)
        current_transaction = next(
            item for item in current["action_transactions"]
            if item["transaction_id"] == transaction["transaction_id"]
        )
        self.assertEqual(current_transaction["status"], "verified")
        self.assertEqual(uncertain["transaction_id"], transaction["transaction_id"])

    def test_uncertain_action_retry_rejects_caller_evidence_and_missing_verifier(self) -> None:
        session = "retry-asserted-digest-only"
        self.kernel.start(
            harness="codex", session_id=session, prompt="Send the exact message"
        )
        transaction = self.kernel.begin_action_transaction(
            "codex",
            session,
            action_type="external_message",
            channel="email",
            active_identity="fixture-account",
            target="fixture-target",
            payload_hash="6" * 64,
            expected_readback_hash="7" * 64,
        )
        approval = self.kernel.start(
            harness="codex",
            session_id=session,
            turn_id="approve-asserted-only",
            prompt=(
                f"Approve action {transaction['transaction_id']} payload {'6' * 64}"
            ),
        )
        self.kernel.authorize_action(
            "codex",
            session,
            "external_message",
            "Drew",
            f"prompt_hash:{approval['prompt_hash']}",
            "6" * 64,
        )
        uncertain = self.claim_and_record_action(
            session,
            "external_message",
            "6" * 64,
            "8" * 64,
            success=False,
            outcome="uncertain",
            invocation_id="asserted-only-first",
        )
        asserted_only = self.root / "asserted-only.json"
        last_attempt = uncertain["execution_attempts"][-1]
        asserted_only.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "evidence_type": "action_retry_non_occurrence",
                    "transaction_id": transaction["transaction_id"],
                    "logical_effect_sha256": uncertain["logical_effect_sha256"],
                    "prior_lease_id": last_attempt["lease_id"],
                    "observed_at": datetime.now(timezone.utc).isoformat(),
                    "conclusion": "effect_did_not_occur",
                    "readback_sha256": "6" * 64,
                },
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "caller-supplied.*not trusted"):
            self.kernel.prepare_action_retry(
                "codex",
                session,
                transaction["transaction_id"],
                basis="independently_confirmed_non_occurrence",
                evidence=f"file:{asserted_only}",
            )
        self.assertEqual(self.retry_verifier.calls, [])
        without_verifier = CompletionKernel(self.store, mode="hybrid")
        with self.assertRaisesRegex(ValueError, "without a configured trusted verifier"):
            without_verifier.prepare_action_retry(
                "codex",
                session,
                transaction["transaction_id"],
                basis="independently_confirmed_non_occurrence",
            )
        current = without_verifier.status("codex", session)["action_transactions"][0]
        self.assertEqual(current["status"], "execution_uncertain")
        self.assertEqual(len(current["execution_leases"]), 1)

    def test_uncertain_action_retry_validates_trusted_observation_matrix(self) -> None:
        session = "retry-trusted-observation-matrix"
        self.kernel.start(
            harness="codex", session_id=session, prompt="Send the exact message"
        )
        transaction = self.kernel.begin_action_transaction(
            "codex",
            session,
            action_type="external_message",
            channel="email",
            active_identity="fixture-account",
            target="fixture-target",
            payload_hash="4" * 64,
            expected_readback_hash="5" * 64,
        )
        approval = self.kernel.start(
            harness="codex",
            session_id=session,
            turn_id="approve-observation-matrix",
            prompt=f"Approve action {transaction['transaction_id']} payload {'4' * 64}",
        )
        self.kernel.authorize_action(
            "codex",
            session,
            "external_message",
            "Drew",
            f"prompt_hash:{approval['prompt_hash']}",
            "4" * 64,
        )
        uncertain = self.claim_and_record_action(
            session,
            "external_message",
            "4" * 64,
            "6" * 64,
            success=False,
            outcome="uncertain",
            invocation_id="observation-matrix-first",
        )
        prior_attempt = uncertain["execution_attempts"][-1]
        invalid_observations = {
            "wrong-verifier": {"verifier_id": "fixture.other-verifier"},
            "wrong-source": {"source_id": "fixture.other-readback"},
            "wrong-transaction": {"transaction_id": "A" + "0" * 16},
            "wrong-logical-effect": {"logical_effect_sha256": "0" * 64},
            "wrong-payload": {"payload_sha256": "0" * 64},
            "wrong-lease": {"prior_lease_id": "L" + "0" * 16},
            "wrong-attempt": {"prior_execution_attempt_sha256": "0" * 64},
            "wrong-execution-time": {"prior_executed_at": "2000-01-01T00:00:00+00:00"},
            "wrong-conclusion": {"conclusion": "provider_will_deduplicate"},
            "empty-readback": {"readback_sha256": ""},
            "stale-observation": {"observed_at": "2000-01-01T00:00:00+00:00"},
            "observation-not-after-execution": {
                "observed_at": prior_attempt["executed_at"]
            },
        }
        for name, overrides in invalid_observations.items():
            with self.subTest(invalid=name):
                self.retry_verifier.overrides = overrides
                with self.assertRaisesRegex(ValueError, "observation|stale"):
                    self.kernel.prepare_action_retry(
                        "codex",
                        session,
                        transaction["transaction_id"],
                        basis="independently_confirmed_non_occurrence",
                    )

        current = next(
            item
            for item in self.kernel.status("codex", session)["action_transactions"]
            if item["transaction_id"] == transaction["transaction_id"]
        )
        self.assertEqual(current["status"], "execution_uncertain")
        self.assertEqual(len(current["execution_leases"]), 1)
        self.assertEqual(current["execution_attempts"][-1], prior_attempt)
        self.retry_verifier.overrides = {}
        prepared = self.kernel.prepare_action_retry(
            "codex",
            session,
            transaction["transaction_id"],
            basis="independently_confirmed_non_occurrence",
        )
        self.assertEqual(prepared["status"], "authorized_pending_execution")
        self.assertEqual(len(prepared["execution_leases"]), 2)
        with self.assertRaisesRegex(ValueError, "only an uncertain"):
            self.kernel.prepare_action_retry(
                "codex",
                session,
                transaction["transaction_id"],
                basis="independently_confirmed_non_occurrence",
            )
        persisted = self.kernel.status("codex", session)["action_transactions"][0]
        self.assertEqual(len(persisted["execution_leases"]), 2)
        self.assertEqual(len(persisted["retry_evidence"]), 1)

    def test_provider_idempotent_resume_reuses_same_transaction_and_key(self) -> None:
        session = "provider-idempotent-resume"
        self.kernel.start(harness="codex", session_id=session, prompt="Submit the form")
        transaction = self.kernel.begin_action_transaction(
            "codex", session, action_type="form_submit", channel="provider",
            active_identity="fixture-account", target="fixture-target",
            payload_hash="1" * 64, expected_readback_hash="2" * 64,
            idempotency_contract="provider_enforced_exact_key",
            idempotency_key="provider-key-1",
        )
        approval = self.kernel.start(
            harness="codex", session_id=session, turn_id="approve-idempotent",
            prompt=f"Approve action {transaction['transaction_id']} payload {'1' * 64}",
        )
        self.kernel.authorize_action(
            "codex", session, "form_submit", "Drew",
            f"prompt_hash:{approval['prompt_hash']}", "1" * 64,
        )
        self.claim_and_record_action(
            session,
            "form_submit",
            "1" * 64,
            "3" * 64,
            success=False,
            outcome="uncertain",
            invocation_id="provider-first",
        )
        resumed = self.kernel.prepare_action_retry(
            "codex", session, transaction["transaction_id"],
            basis="provider_idempotent_resume",
        )
        self.assertEqual(resumed["transaction_id"], transaction["transaction_id"])
        self.assertEqual(resumed["idempotency_key_sha256"], sha256_text("provider-key-1"))
        self.assertEqual(len(resumed["execution_leases"]), 2)
        with self.assertRaisesRegex(ValueError, "only an uncertain"):
            self.kernel.prepare_action_retry(
                "codex",
                session,
                transaction["transaction_id"],
                basis="provider_idempotent_resume",
            )
        persisted = self.kernel.status("codex", session)["action_transactions"][0]
        self.assertEqual(len(persisted["execution_leases"]), 2)
        self.assertEqual(len(persisted["retry_evidence"]), 1)

    def test_action_retry_fails_closed_on_verifier_error_and_malformed_timestamp(self) -> None:
        session = "retry-verifier-failure"
        self.kernel.start(harness="codex", session_id=session, prompt="Send the exact message")
        transaction = self.kernel.begin_action_transaction(
            "codex",
            session,
            action_type="external_message",
            channel="email",
            active_identity="fixture-account",
            target="fixture-target",
            payload_hash="8" * 64,
            expected_readback_hash="9" * 64,
        )
        approval = self.kernel.start(
            harness="codex",
            session_id=session,
            turn_id="approve-retry-verifier-failure",
            prompt=f"Approve action {transaction['transaction_id']} payload {'8' * 64}",
        )
        self.kernel.authorize_action(
            "codex",
            session,
            "external_message",
            "Drew",
            f"prompt_hash:{approval['prompt_hash']}",
            "8" * 64,
        )
        self.claim_and_record_action(
            session,
            "external_message",
            "8" * 64,
            "a" * 64,
            success=False,
            outcome="uncertain",
            invocation_id="retry-verifier-failure-first",
        )
        self.retry_verifier.error = RuntimeError("provider unavailable")
        with self.assertRaisesRegex(ValueError, "did not produce evidence"):
            self.kernel.prepare_action_retry(
                "codex",
                session,
                transaction["transaction_id"],
                basis="independently_confirmed_non_occurrence",
            )
        self.retry_verifier.error = None
        self.retry_verifier.overrides = {"observed_at": 1}
        with self.assertRaisesRegex(ValueError, "timestamp"):
            self.kernel.prepare_action_retry(
                "codex",
                session,
                transaction["transaction_id"],
                basis="independently_confirmed_non_occurrence",
            )
        current = self.kernel.status("codex", session)["action_transactions"][0]
        self.assertEqual(current["status"], "execution_uncertain")
        self.assertEqual(len(current["execution_leases"]), 1)
        self.retry_verifier.overrides = {}
        prepared = self.kernel.prepare_action_retry(
            "codex",
            session,
            transaction["transaction_id"],
            basis="independently_confirmed_non_occurrence",
        )
        self.assertEqual(prepared["status"], "authorized_pending_execution")

    def test_action_execution_is_exact_transaction_lease_and_invocation_bound(self) -> None:
        session = "exact-action-execution-binding"
        self.kernel.start(harness="codex", session_id=session, prompt="Send the exact message")
        transactions = []
        for index, target in enumerate(("first-target", "second-target"), start=1):
            transaction = self.kernel.begin_action_transaction(
                "codex",
                session,
                action_type="external_message",
                channel="email",
                active_identity="fixture-account",
                target=target,
                payload_hash="b" * 64,
                expected_readback_hash=("c" if index == 1 else "d") * 64,
            )
            approval = self.kernel.start(
                harness="codex",
                session_id=session,
                turn_id=f"approve-exact-{index}",
                prompt=f"Approve action {transaction['transaction_id']} payload {'b' * 64}",
            )
            self.kernel.authorize_action(
                "codex",
                session,
                "external_message",
                "Drew",
                f"prompt_hash:{approval['prompt_hash']}",
                "b" * 64,
            )
            self.assertTrue(
                self.kernel.consume_authorization(
                    "codex", session, "external_message", "b" * 64,
                    transaction_id=transaction["transaction_id"],
                )
            )
            transactions.append(transaction)

        with self.assertRaisesRegex(ValueError, "ambiguous"):
            self.kernel.claim_action_execution(
                "codex", session, "external_message", "b" * 64, "ambiguous-call"
            )

        second_binding = self.kernel.claim_action_execution(
            "codex",
            session,
            "external_message",
            "b" * 64,
            "second-call",
            transaction_id=transactions[1]["transaction_id"],
        )
        current = self.kernel.status("codex", session)
        first = next(
            item
            for item in current["action_transactions"]
            if item["transaction_id"] == transactions[0]["transaction_id"]
        )
        with self.assertRaisesRegex(ValueError, "lease"):
            self.kernel.record_action_execution(
                "codex",
                session,
                "external_message",
                "b" * 64,
                "e" * 64,
                True,
                transaction_id=second_binding["transaction_id"],
                lease_id=first["execution_leases"][0]["lease_id"],
                execution_token="second-call",
            )

        recorded = self.kernel.record_action_execution(
            "codex",
            session,
            "external_message",
            "b" * 64,
            "f" * 64,
            True,
            transaction_id=second_binding["transaction_id"],
            lease_id=second_binding["lease_id"],
            execution_token="second-call",
        )
        self.assertEqual(recorded["transaction_id"], transactions[1]["transaction_id"])
        with self.assertRaisesRegex(ValueError, "consumed|awaiting"):
            self.kernel.record_action_execution(
                "codex",
                session,
                "external_message",
                "b" * 64,
                "0" * 64,
                True,
                transaction_id=second_binding["transaction_id"],
                lease_id=second_binding["lease_id"],
                execution_token="second-call",
            )

    def test_task_consent_is_durable_and_lifecycle_transitions_are_optimistic(self) -> None:
        session = "task-consent-restart"
        self.start_high_risk(session)
        scope = self.task_scope()
        grant = self.issue_consent(session, "logical-restart", scope)

        restarted = CompletionKernel(ContractStore(self.root), mode="hybrid")
        decision = restarted.evaluate_task_consent(
            grant_id=grant["grant_id"], logical_task_id="logical-restart", scope=scope,
            expected_revision=grant["revision"],
        )
        self.assertTrue(decision["allowed"])
        continuation = restarted.start(
            harness="codex",
            session_id=session,
            turn_id="restart-continuation",
            prompt=self.continuation_prompt_text(
                grant, "logical-restart", scope
            ),
        )
        attempt = restarted.register_task_attempt(
            grant_id=grant["grant_id"], logical_task_id="logical-restart", scope=scope,
            expected_grant_revision=grant["revision"],
            attempt=self.attempt_metadata("restart", attempt_number=1),
            continuation_contract_id=continuation["contract_id"],
        )
        restarted.set_task_attempt_state(
            attempt["attempt_id"], "failed", expected_revision=attempt["revision"]
        )
        current = restarted.task_grant_status(grant["grant_id"])
        self.assertEqual(current["state"], "active")
        with self.assertRaisesRegex(ValueError, "stale grant revision"):
            restarted.close_task_consent_grant(
                grant["grant_id"], expected_revision=grant["revision"], reason="done"
            )
        closed = restarted.close_task_consent_grant(
            grant["grant_id"], expected_revision=current["revision"], reason="done"
        )
        self.assertEqual(closed["state"], "closed")
        self.assertFalse(restarted.evaluate_task_consent(
            grant_id=grant["grant_id"], logical_task_id="logical-restart", scope=scope,
            expected_revision=closed["revision"],
        )["allowed"])

    def test_task_consent_expiry_fails_closed_and_can_be_persisted(self) -> None:
        session = "task-consent-expiry"
        self.start_high_risk(session)
        scope = self.task_scope()
        approval = self.consent_prompt(session, "logical-expiry", scope)
        expires_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        with (
            patch.object(self.kernel, "_future_expiry", return_value=expires_at),
            patch("agent_completion.kernel.utc_now", return_value=expires_at),
        ):
            grant = self.kernel.issue_task_consent_grant(
                "codex", session, logical_task_id="logical-expiry", scope=scope,
                approved_by="Drew", evidence=f"prompt_hash:{approval['prompt_hash']}",
                expires_at="fixture-expired",
            )
        status = self.kernel.task_grant_status(grant["grant_id"])
        self.assertEqual(status["state"], "expired")
        self.assertEqual(status["stored_state"], "active")
        self.assertFalse(self.kernel.evaluate_task_consent(
            grant_id=grant["grant_id"], logical_task_id="logical-expiry", scope=scope,
            expected_revision=grant["revision"],
        )["allowed"])
        expired = self.kernel.expire_task_consent_grant(
            grant["grant_id"], expected_revision=grant["revision"]
        )
        self.assertEqual(expired["state"], "expired")
        self.assertNotIn("stored_state", self.kernel.task_grant_status(grant["grant_id"]))

    def test_task_consent_rejects_duplicate_authority_and_incompatible_store_schema(self) -> None:
        session = "task-consent-duplicate"
        self.start_high_risk(session)
        scope = self.task_scope()
        self.issue_consent(session, "logical-duplicate", scope)
        duplicate_approval = self.consent_prompt(session, "logical-duplicate", scope)
        with self.assertRaisesRegex(ValueError, "active grant"):
            self.kernel.issue_task_consent_grant(
                "codex", session, logical_task_id="logical-duplicate", scope=scope,
                approved_by="Drew", evidence=f"prompt_hash:{duplicate_approval['prompt_hash']}",
            )

        malformed_root = self.root / "malformed-store"
        malformed_root.mkdir()
        connection = sqlite3.connect(malformed_root / "completion.sqlite3")
        connection.execute("CREATE TABLE task_consent_grants (grant_id TEXT PRIMARY KEY)")
        connection.commit()
        connection.close()
        with self.assertRaisesRegex(RuntimeError, "incompatible task_consent_grants schema"):
            ContractStore(malformed_root)

    def test_action_retry_detects_any_post_approval_logical_effect_change(self) -> None:
        session = "retry-effect-tamper"
        self.kernel.start(harness="codex", session_id=session, prompt="Submit the form")
        transaction = self.kernel.begin_action_transaction(
            "codex", session, action_type="form_submit", channel="provider",
            active_identity="fixture-account", target="fixture-target",
            payload_hash="4" * 64, expected_readback_hash="5" * 64,
            idempotency_contract="provider_enforced_exact_key",
            idempotency_key="stable-provider-key",
        )
        approval = self.kernel.start(
            harness="codex", session_id=session, turn_id="approve-tamper",
            prompt=f"Approve action {transaction['transaction_id']} payload {'4' * 64}",
        )
        self.kernel.authorize_action(
            "codex", session, "form_submit", "Drew",
            f"prompt_hash:{approval['prompt_hash']}", "4" * 64,
        )
        self.claim_and_record_action(
            session,
            "form_submit",
            "4" * 64,
            "6" * 64,
            success=False,
            outcome="uncertain",
            invocation_id="tamper-first",
        )
        current = self.kernel.status("codex", session)
        current_transaction = next(
            item for item in current["action_transactions"]
            if item["transaction_id"] == transaction["transaction_id"]
        )
        current_transaction["target_hash"] = "7" * 64
        self.store.save(current, session)
        with self.assertRaisesRegex(ValueError, "logical effect changed"):
            self.kernel.prepare_action_retry(
                "codex", session, transaction["transaction_id"],
                basis="provider_idempotent_resume",
            )

    def test_task_attempt_schema_accepts_runtime_records_and_rejects_lifecycle_mismatch(self) -> None:
        try:
            import jsonschema
        except ImportError:  # pragma: no cover - optional dev dependency
            self.skipTest("jsonschema is not installed")
        schema = json.loads(
            (
                Path(__file__).resolve().parents[1]
                / "schemas"
                / "completion-contract.schema.json"
            ).read_text()
        )
        jsonschema.Draft202012Validator.check_schema(schema)
        validator = jsonschema.Draft202012Validator(
            schema["$defs"]["task_attempt_authority"]
        )
        session = "task-attempt-schema"
        scope = self.task_scope()
        logical_task_id = "logical-task-attempt-schema"
        grant = self.issue_consent(session, logical_task_id, scope)
        attempt = self.register_consent_attempt(
            session,
            grant,
            logical_task_id,
            scope,
            self.attempt_metadata("task-attempt-schema", attempt_number=1),
        )
        self.assertEqual(list(validator.iter_errors(attempt)), [])

        nonterminal_with_finish = {**attempt, "finished_at": attempt["updated_at"]}
        self.assertTrue(list(validator.iter_errors(nonterminal_with_finish)))
        terminal = self.kernel.set_task_attempt_state(
            attempt["attempt_id"], "completed", expected_revision=0
        )
        self.assertEqual(list(validator.iter_errors(terminal)), [])
        terminal_without_finish = {**terminal, "finished_at": None}
        self.assertTrue(list(validator.iter_errors(terminal_without_finish)))


class ArchivedContractsCarryAResolutionTests(unittest.TestCase):
    """A2b: a contract that reaches the durable history must say how it ended.

    Measured on the live ledger before this change: 329 of 2968 archived contracts held a
    `terminal_state` while still marked `active`, 65 of them `success`, and the newest was
    three hours old — a backlog and a live leak at once. Two of the seven archive call
    sites never resolved the contract, and nothing checked, so the only symptom was history
    that reads as permanently running.
    """

    def setUp(self) -> None:
        self.env = patch.dict(os.environ, {"AGENT_COMPLETION_TEST_MODE": "1"})
        self.env.start()
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.store = ContractStore(self.root)
        self.kernel = CompletionKernel(self.store, mode="hybrid")

    def tearDown(self) -> None:
        self.env.stop()
        self.temp.cleanup()

    def _start(self, session: str, prompt: str) -> dict:
        return self.kernel.start(harness="codex", session_id=session, prompt=prompt,
                                 non_trivial=True)

    def test_a_detached_contract_is_resolved_rather_than_frozen_while_active(self) -> None:
        """The bigger of the two leaking call sites: a new unrelated task arrives."""
        first = self._start("detach", "Implement and verify the parser rewrite")
        first["terminal_state"] = "success"
        self.store.save(first, "detach")
        self.kernel.start(harness="codex", session_id="detach", non_trivial=True,
                          prompt="Book a flight to Lisbon and send the itinerary")
        archived = self.store.list_archived_contracts()
        self.assertEqual(len(archived), 1)
        record = archived[0]
        self.assertEqual(record["contract_id"], first["contract_id"])
        self.assertEqual(record["status"], "detached")
        self.assertFalse(record["completion_certified"])
        self.assertEqual(record["lifecycle_resolution"], "new unrelated user task")
        # The CLAIM survives. Discarding it would destroy the only record of what the run
        # believed, and `completion_certified` already carries the adjudication.
        self.assertEqual(record["terminal_state"], "success")

    def test_a_superseded_contract_is_resolved_too(self) -> None:
        """The second leaking site, and it is not the same code path as detachment."""
        first = self._start("supersede", "Implement and verify the parser rewrite")
        first["terminal_state"] = "blocked"
        self.store.save(first, "supersede")
        self.kernel.start(harness="codex", session_id="supersede", non_trivial=True,
                          prompt="Continue the parser rewrite and verify the remaining cases")
        archived = self.store.list_archived_contracts()
        self.assertEqual(len(archived), 1)
        self.assertEqual(archived[0]["status"], "superseded")
        self.assertFalse(archived[0]["completion_certified"])
        self.assertEqual(archived[0]["terminal_state"], "blocked")

    def test_no_archive_call_site_can_leave_a_contract_active(self) -> None:
        """The chokepoint, exercised directly.

        Seven call sites archive; a rule repeated at seven of them is seven rules, one of
        which will be forgotten — which is precisely what happened. `store.archive` refuses
        instead, so a new call site added without a resolution fails loudly on its first
        run rather than silently for months.
        """
        contract = self._start("frozen", "Implement and verify the parser rewrite")
        with self.assertRaises(UnresolvedArchive) as caught:
            self.store.archive(contract, "frozen")
        self.assertIn("archived_while_active", str(caught.exception))
        self.assertEqual(self.store.list_archived_contracts(), [])

    def test_a_resolution_without_the_uncertified_flag_is_refused(self) -> None:
        """`status` alone is not enough: absent certification must not read as certified."""
        contract = self._start("halfway", "Implement and verify the parser rewrite")
        contract["status"] = "detached"
        with self.assertRaises(UnresolvedArchive) as caught:
            self.store.archive(contract, "halfway")
        self.assertIn("uncertified_flag_missing", str(caught.exception))

    def test_a_closed_contract_must_state_that_it_was_certified(self) -> None:
        """The other half of the same field, so `absent` stops meaning `probably yes`."""
        contract = self._start("closing", "Implement and verify the parser rewrite")
        contract["status"] = "closed"
        with self.assertRaises(UnresolvedArchive) as caught:
            self.store.archive(contract, "closing")
        self.assertIn("closed_without_certification", str(caught.exception))

    def test_a_real_completion_still_closes_and_certifies(self) -> None:
        """The accepting path, because a gate that refuses everything is not a gate."""
        contract = self._start("closes", "Implement and verify the parser rewrite")
        for requirement in contract["requirements"]:
            self.kernel.verify_requirement("codex", "closes", requirement["id"],
                                           "tests/requirements.txt")
        for gate in contract["gates"]:
            if gate["id"] == "independent_review":
                self.kernel.record_independent_review(
                    "codex", "closes", reviewer_id="subagent:fresh-reviewer",
                    verdict="passed", evidence=f"tests/{gate['id']}.txt")
            else:
                self.kernel.verify_gate("codex", "closes", gate["id"],
                                        f"tests/{gate['id']}.txt")
        self.kernel.set_terminal("codex", "closes", "success")
        decision = self.kernel.finalize("codex", "closes",
                                        self.kernel.render_report("codex", "closes"))
        self.assertTrue(decision.allowed, decision.reason)
        archived = self.store.list_archived_contracts()
        self.assertEqual(archived[0]["status"], "closed")
        self.assertTrue(archived[0]["completion_certified"])

    def test_the_resolution_helper_refuses_a_status_that_is_not_a_resolution(self) -> None:
        contract = self._start("bad-status", "Implement and verify the parser rewrite")
        with self.assertRaises(ValueError):
            self.kernel._resolve_unadjudicated(contract, status="active", reason="nope")

    def _archive_a_legacy_record(self, session: str, terminal: str) -> str:
        """Write history the way the code did before the rule existed.

        Through `store.archive` with the check suspended, rather than by hand-crafting a
        row: a fixture written to satisfy the audit proves the audit accepts fixtures.
        """
        contract = self._start(session, "Implement and verify the parser rewrite")
        contract["terminal_state"] = terminal
        self.store.save(contract, session)
        with patch("agent_completion.store.archived_contract_errors", return_value=[]):
            self.store.archive(contract, session)
        return str(contract["contract_id"])

    def test_the_audit_reports_legacy_records_without_touching_them(self) -> None:
        contract_id = self._archive_a_legacy_record("legacy", "success")
        report = self.kernel.audit_archived_resolutions()
        self.assertEqual(report["candidate_count"], 1)
        self.assertEqual(report["applied"], 0)
        self.assertIn("archived_while_active", report["candidates_by_reason"])
        # Untouched means untouched: the dry run is a read.
        after = self.store.archived_contract(contract_id)
        self.assertEqual(after["status"], "active")
        self.assertEqual(after["terminal_state"], "success")

    def _apply(self, plan_hash: str, repair_id: str = "r1") -> dict:
        return self.kernel.audit_archived_resolutions(
            apply=True, plan_hash=plan_hash, repair_id=repair_id)

    def _rewrite_both_copies(self, contract_id: str, **fields) -> None:
        """Edit an archived record behind the audit's back, in the database AND the file.

        Exactly the reviewer's exploit shape: a legitimate-looking mutation of durable
        evidence that leaves the error list — and so, in the rejected version, the plan
        hash — untouched.
        """
        record = self.store.archived_contract(contract_id)
        record.update(fields)
        self._write_both_copies(contract_id, record)

    def _write_both_copies(self, contract_id: str, record: dict) -> None:
        with self.store._db() as connection:
            connection.execute(
                "UPDATE contract_history SET payload_json = ?, terminal_state = ? "
                "WHERE contract_id = ?",
                (json.dumps(record, sort_keys=True), record.get("terminal_state"), contract_id),
            )
        (self.store.history_dir / f"{contract_id}.json").write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n")

    def _delete_both_copies(self, contract_id: str) -> None:
        with self.store._db() as connection:
            connection.execute("DELETE FROM contract_history WHERE contract_id = ?",
                               (contract_id,))
        (self.store.history_dir / f"{contract_id}.json").unlink()

    def _journal_steps(self, repair_id: str = "r1") -> list[dict]:
        path = Path(self.store.root) / "repair" / repair_id / "journal.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    def _refs_with(self, step: str, repair_id: str = "r1") -> set:
        return {s["record_ref"] for s in self._journal_steps(repair_id)
                if s.get("step") == step and "record_ref" in s}

    def _evidence(self, repair_id: str = "r1") -> dict:
        path = Path(self.store.root) / "repair" / repair_id / "manual-recovery.json"
        return json.loads(path.read_text())

    def _crash_between_the_write_and_the_journal(self, count: int = 1) -> dict:
        """Die in the window the reviewer found: the write has landed, `done` has not.

        The real writer runs and the raise happens in the gap where a killed process would
        have stopped, so the first record in ref order is genuinely, durably repaired and
        the journal genuinely says it is unfinished. Nothing here is hand-built; that is the
        point, because the state this reproduces is the one the code claimed was impossible
        to be stranded in.

        Returns the pre-repair record of every contract, so a rollback can be checked byte
        for byte against what was actually there rather than against the backup it wrote.
        """
        ids = [self._archive_a_legacy_record(f"gap-{i}", "success") for i in range(count)]
        before = {i: self.store.archived_contract(i) for i in ids}
        plan = self.kernel.audit_archived_resolutions()["plan_hash"]
        real = self.store.rewrite_archived_contract

        def write_then_die(contract):
            real(contract)
            raise OSError("killed after the write landed, before the journal said so")

        with patch.object(self.store, "rewrite_archived_contract", write_then_die):
            with self.assertRaises(OSError):
                self._apply(plan)
        return before

    def _crash_the_first_write(self, ids: list[str], repair_id: str = "r1") -> None:
        """Die instead of writing, so the first record carries an intent and nothing else.

        Leaves three populations in one run: one record started and not written, and the
        rest never started at all — which is the distinction recovery now turns on.
        """
        plan = self.kernel.audit_archived_resolutions()["plan_hash"]
        with patch.object(self.store, "rewrite_archived_contract",
                          lambda contract: (_ for _ in ()).throw(OSError("stopped"))):
            with self.assertRaises(OSError):
                self._apply(plan, repair_id)

    def test_the_audit_refuses_to_apply_against_a_plan_nobody_saw(self) -> None:
        self._archive_a_legacy_record("stale-plan", "success")
        with self.assertRaises(RepairPlanStale):
            self._apply("not-the-plan")
        self.assertEqual(self.kernel.audit_archived_resolutions()["candidate_count"], 1)

    def test_the_audit_refuses_a_plan_that_has_gone_stale(self) -> None:
        """A hash taken before the history changed must not authorise a write after it."""
        self._archive_a_legacy_record("first", "success")
        plan = self.kernel.audit_archived_resolutions()["plan_hash"]
        self._archive_a_legacy_record("second", "blocked")
        with self.assertRaises(RepairPlanStale):
            self._apply(plan)

    def test_a_changed_payload_invalidates_the_plan_even_with_identical_errors(self) -> None:
        """The exploit that rejected R15, as a permanent regression.

        The rejected hash was taken over `[contract_id, errors]`. Flipping a candidate's
        `terminal_state` from `success` to `blocked` changes durable evidence and leaves
        the error list identical, so the hash did not move and an approval granted against
        the reviewed plan still authorised a write against different records. Asserting
        only "the apply raises" would be too weak — the hash itself must move, because
        that is the value a human is asked to compare.
        """
        contract_id = self._archive_a_legacy_record("stale-payload", "success")
        before = self.kernel.audit_archived_resolutions()
        self._rewrite_both_copies(contract_id, terminal_state="blocked")
        after = self.kernel.audit_archived_resolutions()
        self.assertEqual(before["candidate_count"], after["candidate_count"], 1)
        self.assertNotEqual(before["plan_hash"], after["plan_hash"])
        with self.assertRaises(RepairPlanStale):
            self._apply(before["plan_hash"])
        # And nothing was written: the record still holds the attacker's value, unrepaired.
        self.assertEqual(self.store.archived_contract(contract_id)["status"], "active")

    def test_a_field_the_repair_never_reads_still_invalidates_the_plan(self) -> None:
        """Completeness, not a list of interesting fields.

        `revision` is nothing the repair looks at, which is exactly why hashing a chosen
        subset would have missed it. The before-state is hashed whole.
        """
        contract_id = self._archive_a_legacy_record("unrelated-field", "success")
        first = self.kernel.audit_archived_resolutions()["plan_hash"]
        self._rewrite_both_copies(contract_id, revision=99)
        self.assertNotEqual(first, self.kernel.audit_archived_resolutions()["plan_hash"])

    def test_repair_records_a_resolution_and_never_invents_an_adjudication(self) -> None:
        """Repair cannot manufacture the gate run that never happened.

        The temptation is to read `terminal_state == "success"` and close the record. That
        would convert unadjudicated claims into certified completions, which is the exact
        failure the completion system exists to prevent — so the claim is preserved
        verbatim and the certification stays false.
        """
        contract_id = self._archive_a_legacy_record("repairable", "success")
        plan = self.kernel.audit_archived_resolutions()["plan_hash"]
        report = self._apply(plan)
        self.assertEqual(report["applied"], 1)
        repaired = self.store.archived_contract(contract_id)
        self.assertEqual(repaired["status"], "detached")
        self.assertFalse(repaired["completion_certified"])
        self.assertEqual(repaired["terminal_state"], "success")
        self.assertEqual(repaired["lifecycle_resolution"],
                         "archived before the resolution rule existed")
        self.assertEqual(self.kernel.audit_archived_resolutions()["candidate_count"], 0)

    def test_repair_writes_the_file_and_the_database_together(self) -> None:
        """One of the two silently disagreeing is worse than neither being repaired."""
        contract_id = self._archive_a_legacy_record("both-stores", "success")
        plan = self.kernel.audit_archived_resolutions()["plan_hash"]
        self._apply(plan)
        on_disk = json.loads((self.store.history_dir / f"{contract_id}.json").read_text())
        in_db = self.store.archived_contract(contract_id)
        self.assertEqual(on_disk["status"], "detached")
        self.assertEqual(on_disk, in_db)

    def test_a_record_whose_two_copies_disagree_blocks_the_whole_repair(self) -> None:
        """Choosing which copy is true is an adjudication, so the repair refuses to.

        Blocking the batch rather than skipping the record is the deliberate choice: a
        disagreement between the two durable copies means one of them is wrong, and a
        repair that quietly steps around it leaves the wrong one in place forever.
        """
        good = self._archive_a_legacy_record("agreeing", "success")
        odd = self._archive_a_legacy_record("disagreeing", "success")
        record = self.store.archived_contract(odd)
        record["terminal_state"] = "blocked"
        (self.store.history_dir / f"{odd}.json").write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n")
        report = self.kernel.audit_archived_resolutions()
        self.assertEqual(report["divergent_count"], 1)
        self.assertEqual(report["candidate_count"], 1)
        with self.assertRaises(RepairBlocked):
            self._apply(report["plan_hash"])
        self.assertEqual(self.store.archived_contract(good)["status"], "active")

    def test_a_missing_file_copy_counts_as_a_disagreement(self) -> None:
        """Absent is a state, not an exemption; a half-present record is still half wrong."""
        contract_id = self._archive_a_legacy_record("no-file", "success")
        (self.store.history_dir / f"{contract_id}.json").unlink()
        report = self.kernel.audit_archived_resolutions()
        self.assertEqual(report["divergent_count"], 1)
        with self.assertRaises(RepairBlocked):
            self._apply(report["plan_hash"])

    def test_one_moved_record_costs_the_batch_zero_writes(self) -> None:
        """Preflight is a whole pass before the first write, not a check inside the loop.

        Aimed at the ordering, which the end state cannot show: the moved record is sorted
        last by ref, so a per-record check would have repaired the others before reaching
        it. Both survivors must still read `active`.
        """
        ids = [self._archive_a_legacy_record(f"batch-{i}", "success") for i in range(6)]
        plan = self.kernel.audit_archived_resolutions()["plan_hash"]
        refs = sorted(ids, key=archive_repair.record_ref)
        self._rewrite_both_copies(refs[-1], terminal_state="blocked")
        with self.assertRaises(RepairPlanStale):
            self._apply(plan)
        for contract_id in ids:
            self.assertEqual(self.store.archived_contract(contract_id)["status"], "active")
        self.assertFalse((Path(self.store.root) / "repair" / "r1").exists())

    def test_the_plan_binds_the_result_it_promised_not_only_the_input(self) -> None:
        """Hashing the before-state alone would let the CODE change under the approval.

        A human approving a plan is approving "these records become that". If the repair
        logic is edited between the dry run and the apply, the inputs are untouched and a
        before-only hash still matches, so the approval would be spent on an outcome nobody
        saw. This is the one thing `after_digest` is in the hash for, and the only way to
        observe it is to change the function rather than the data.
        """
        self._archive_a_legacy_record("bound-result", "success")
        plan = self.kernel.audit_archived_resolutions()["plan_hash"]

        original = archive_repair.repaired

        def a_different_repair(record):
            after = original(record)
            after["lifecycle_resolution"] = "something else entirely"
            return after

        with patch.object(archive_repair, "repaired", a_different_repair):
            self.assertNotEqual(plan, self.kernel.audit_archived_resolutions()["plan_hash"])
            with self.assertRaises(RepairPlanStale):
                self._apply(plan)

    def test_a_record_that_moves_mid_batch_is_not_written_from_a_stale_read(self) -> None:
        """The window no preflight can close: a change after the plan, before its own write.

        Nothing outside the loop can see this, so the check has to live inside it. Seeded by
        editing a later record from inside the write of an earlier one.
        """
        ids = [self._archive_a_legacy_record(f"midbatch-{i}", "success") for i in range(4)]
        order = sorted(ids, key=archive_repair.record_ref)
        plan = self.kernel.audit_archived_resolutions()["plan_hash"]
        real = self.store.rewrite_archived_contract
        done = {"n": 0}

        def edit_the_last_one_partway(contract):
            done["n"] += 1
            if done["n"] == 1:
                self._rewrite_both_copies(order[-1], terminal_state="blocked")
            return real(contract)

        with patch.object(self.store, "rewrite_archived_contract", edit_the_last_one_partway):
            with self.assertRaises(RepairPlanStale) as caught:
                self._apply(plan)
        # The exact phrase, not "mid-batch": the file check one line below raises a message
        # containing that substring, so a loose assertion cannot tell the two checks apart.
        self.assertIn("record changed mid-batch", str(caught.exception))
        self.assertEqual(self.store.archived_contract(order[-1])["status"], "active")

    def test_a_file_copy_that_moves_mid_batch_stops_the_write_too(self) -> None:
        """The database check would answer first if both copies moved, so only one does."""
        ids = [self._archive_a_legacy_record(f"midfile-{i}", "success") for i in range(4)]
        order = sorted(ids, key=archive_repair.record_ref)
        plan = self.kernel.audit_archived_resolutions()["plan_hash"]
        real = self.store.rewrite_archived_contract
        done = {"n": 0}

        def edit_only_the_file_partway(contract):
            done["n"] += 1
            if done["n"] == 1:
                record = self.store.archived_contract(order[-1])
                record["terminal_state"] = "blocked"
                (self.store.history_dir / f"{order[-1]}.json").write_text(
                    json.dumps(record, indent=2, sort_keys=True) + "\n")
            return real(contract)

        with patch.object(self.store, "rewrite_archived_contract", edit_only_the_file_partway):
            with self.assertRaises(RepairPlanStale) as caught:
                self._apply(plan)
        self.assertIn("file copy changed mid-batch", str(caught.exception))

    def test_a_repair_that_dies_mid_batch_leaves_a_journal_and_a_backup(self) -> None:
        """What matters after a crash is not how far it got but whether it can be finished."""
        ids = [self._archive_a_legacy_record(f"crash-{i}", "success") for i in range(4)]
        plan = self.kernel.audit_archived_resolutions()["plan_hash"]
        real = self.store.rewrite_archived_contract
        calls = {"n": 0}

        def die_on_the_third(contract):
            calls["n"] += 1
            if calls["n"] == 3:
                raise OSError("disk went away")
            return real(contract)

        with patch.object(self.store, "rewrite_archived_contract", die_on_the_third):
            with self.assertRaises(OSError):
                self._apply(plan)
        directory = Path(self.store.root) / "repair" / "r1"
        self.assertEqual(len(list((directory / "backup").glob("*.json"))), len(ids))
        steps = [json.loads(line) for line in
                 (directory / "journal.jsonl").read_text().splitlines()]
        self.assertEqual(sum(1 for s in steps if s.get("step") == "done"), 2)
        self.assertEqual([s["step"] for s in steps if s["step"] in {"begin", "failed"}],
                         ["begin", "failed"])
        # The record in flight when it died is nameable only because the intent was
        # journalled BEFORE the write. Nameable is all this test observes, and reading it as
        # recoverability is what let the crash window through: what happens to that record
        # is asserted by the reconciliation tests below, which read the record itself.
        intents = [s["record_ref"] for s in steps if s.get("step") == "intent"]
        finished = {s["record_ref"] for s in steps if s.get("step") == "done"}
        in_flight = [ref for ref in intents if ref not in finished]
        self.assertEqual(len(in_flight), 1, "the interrupted record is not identifiable")
        self.assertEqual(len(intents), 3)
        self.assertEqual(json.loads((directory / "receipt.json").read_text())["outcome"],
                         "failed")

    def test_a_resumed_repair_finishes_the_records_the_first_run_did_not(self) -> None:
        ids = [self._archive_a_legacy_record(f"resume-{i}", "success") for i in range(4)]
        plan = self.kernel.audit_archived_resolutions()["plan_hash"]
        real = self.store.rewrite_archived_contract
        calls = {"n": 0}

        def die_on_the_third(contract):
            calls["n"] += 1
            if calls["n"] == 3:
                raise OSError("disk went away")
            return real(contract)

        with patch.object(self.store, "rewrite_archived_contract", die_on_the_third):
            with self.assertRaises(OSError):
                self._apply(plan)
        receipt = self.kernel.resume_archive_repair("r1")
        self.assertEqual(receipt["already_done"], 2)
        self.assertEqual(receipt["applied"], 2)
        self.assertEqual(receipt["outcome"], "complete")
        for contract_id in ids:
            self.assertEqual(self.store.archived_contract(contract_id)["status"], "detached")
        self.assertEqual(self.kernel.audit_archived_resolutions()["candidate_count"], 0)

    def test_a_resume_checks_the_records_the_journal_claims_are_done(self) -> None:
        """A journal is a record of intent, not proof of state.

        If something edited a repaired record while the run was down, resuming as though the
        journal settled it would leave the batch reporting complete over a record that is not
        in the state the receipt claims.
        """
        ids = [self._archive_a_legacy_record(f"journal-trust-{i}", "success") for i in range(4)]
        plan = self.kernel.audit_archived_resolutions()["plan_hash"]
        real = self.store.rewrite_archived_contract
        calls = {"n": 0}

        def die_on_the_third(contract):
            calls["n"] += 1
            if calls["n"] == 3:
                raise OSError("disk went away")
            return real(contract)

        with patch.object(self.store, "rewrite_archived_contract", die_on_the_third):
            with self.assertRaises(OSError):
                self._apply(plan)
        journal = (Path(self.store.root) / "repair" / "r1" / "journal.jsonl").read_text()
        done_refs = {json.loads(line)["record_ref"] for line in journal.splitlines()
                     if json.loads(line).get("step") == "done"}
        already = next(i for i in ids if archive_repair.record_ref(i) in done_refs)
        self._rewrite_both_copies(already, lifecycle_resolution="edited while it was down")
        with self.assertRaises(RepairUnreconciled):
            self.kernel.resume_archive_repair("r1")
        # And it says which record and what it found, because "resume failed" is not
        # something anyone can act on.
        [stranded] = self._evidence()["records"]
        self.assertEqual(stranded["record_ref"], archive_repair.record_ref(already))
        self.assertEqual(stranded["journal_step"], "done")
        self.assertTrue(stranded["copies_agree"])
        self.assertNotIn(stranded["found_database"],
                         {stranded["expected_before"], stranded["expected_after"]})

    def test_a_resume_refuses_when_only_the_file_copy_of_a_remaining_record_moved(self) -> None:
        """Aimed at the file half of preflight, which the database half would answer for.

        Editing both copies makes the database check fire first, so this edits only the file
        — and then nothing inside the write path can see it either, because the write
        overwrites the file and the readback compares against what it just wrote.
        """
        ids = [self._archive_a_legacy_record(f"resume-file-{i}", "success") for i in range(4)]
        plan = self.kernel.audit_archived_resolutions()["plan_hash"]
        real = self.store.rewrite_archived_contract
        calls = {"n": 0}

        def die_on_the_third(contract):
            calls["n"] += 1
            if calls["n"] == 3:
                raise OSError("disk went away")
            return real(contract)

        with patch.object(self.store, "rewrite_archived_contract", die_on_the_third):
            with self.assertRaises(OSError):
                self._apply(plan)
        # A record the run never *started* — not merely one it never finished. The record it
        # was writing when it died is classified from its copies now, so pointing this at
        # "not done" would sometimes select that one and observe the wrong guard.
        intents = self._refs_with("intent")
        remaining = next(i for i in ids if archive_repair.record_ref(i) not in intents)
        record = self.store.archived_contract(remaining)
        record["terminal_state"] = "blocked"
        (self.store.history_dir / f"{remaining}.json").write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n")
        with self.assertRaises(RepairPlanStale) as caught:
            self.kernel.resume_archive_repair("r1")
        # "since the plan" is preflight; the write loop's own file check says "mid-batch".
        # Both are RepairPlanStale and both mention the file copy, so the phrase is the
        # only thing that says which one answered.
        self.assertIn("file copy changed since the plan", str(caught.exception))

    def test_a_resume_refuses_when_a_remaining_record_moved_in_the_meantime(self) -> None:
        """A resume is an apply, so it preflights too; a pause is not an amnesty.

        The subject is a record the crashed run never started. That is the whole population
        preflight still owns: nothing the run did can explain a change to those, so the
        honest reading is a stale plan, and the honest fix is to re-plan — a different
        instruction from the one a half-written record gets.
        """
        ids = [self._archive_a_legacy_record(f"resume-guard-{i}", "success") for i in range(3)]
        self._crash_the_first_write(ids)
        intents = self._refs_with("intent")
        moved = next(i for i in ids if archive_repair.record_ref(i) not in intents)
        self._rewrite_both_copies(moved, terminal_state="blocked")
        with self.assertRaises(RepairPlanStale) as caught:
            self.kernel.resume_archive_repair("r1")
        self.assertIn("record changed since the plan", str(caught.exception))

    def test_a_record_written_just_before_the_crash_is_reconciled_not_stranded(self) -> None:
        """The window the reviewer walked through, and the reason recovery was a claim.

        A record written durably a moment before the process died is repaired on disk and
        unfinished in the journal. Classifying on the journal put it back in the remaining
        list, where preflight refused it as changed: the run could be neither finished nor
        undone. The old test asserted the record was *identifiable* — exactly one intent
        with no done — and identifying a record you cannot reconcile is a nicer failure,
        not a recovery.
        """
        before = self._crash_between_the_write_and_the_journal()
        (contract_id,) = before
        ref = archive_repair.record_ref(contract_id)
        self.assertEqual((self._refs_with("intent"), self._refs_with("done")), ({ref}, set()))
        self.assertEqual(self.store.archived_contract(contract_id)["status"], "detached")

        receipt = self.kernel.resume_archive_repair("r1")
        self.assertEqual((receipt["already_done"], receipt["applied"]), (1, 0))
        self.assertEqual(receipt["outcome"], "complete")
        # And the receipt must call it repaired rather than untouched, or the next reader
        # inherits the same false picture the journal had.
        self.assertEqual([r["state"] for r in receipt["records"]], ["repaired"])
        reconciled = [s for s in self._journal_steps()
                      if s.get("step") == "done" and s.get("reconciled")]
        self.assertEqual([s["record_ref"] for s in reconciled], [ref])
        self.assertEqual(self.kernel.audit_archived_resolutions()["candidate_count"], 0)

    def test_a_rollback_reaches_the_record_that_died_after_its_write_landed(self) -> None:
        """The other half of the same defect: `done` decided what a rollback could touch.

        So the one record a rollback most needs to reach — the one whose write landed with
        nobody to record it — was the one record it skipped, and it reported success having
        restored nothing.
        """
        before = self._crash_between_the_write_and_the_journal()
        (contract_id,) = before
        receipt = self.kernel.rollback_archive_repair("r1")
        self.assertEqual((receipt["restored"], receipt["skipped"]), (1, 0))
        self.assertEqual(self.store.archived_contract(contract_id), before[contract_id])
        on_disk = json.loads((self.store.history_dir / f"{contract_id}.json").read_text())
        self.assertEqual(on_disk, before[contract_id])
        self.assertEqual(self._refs_with("rolled_back"),
                         {archive_repair.record_ref(contract_id)})

    def test_a_resume_refuses_a_record_whose_write_reached_only_the_database(self) -> None:
        """A tear is not an unfinished record, and guessing which it is would be the bug.

        The database says repaired and the file says untouched. Either digest alone would
        classify it confidently and wrongly, so both are read and disagreement stops
        everything with the evidence a person needs to decide.
        """
        contract_id = self._archive_a_legacy_record("torn-db", "success")
        plan = self.kernel.audit_archived_resolutions()["plan_hash"]
        with patch("agent_completion.store.atomic_write_json", lambda path, value: None):
            with self.assertRaises(RepairReadbackFailed):
                self._apply(plan)
        ref = archive_repair.record_ref(contract_id)
        self.assertEqual((self._refs_with("intent"), self._refs_with("done")), ({ref}, set()))

        with self.assertRaises(RepairUnreconciled) as caught:
            self.kernel.resume_archive_repair("r1")
        self.assertIn("cannot be classified", str(caught.exception))
        evidence = self._evidence()
        self.assertEqual(evidence["during"], "resume")
        [stranded] = evidence["records"]
        self.assertEqual(stranded["record_ref"], ref)
        self.assertEqual(stranded["journal_step"], "intent")
        self.assertFalse(stranded["copies_agree"])
        self.assertEqual(stranded["found_database"], stranded["expected_after"])
        self.assertEqual(stranded["found_file"], stranded["expected_before"])
        self.assertEqual(self._refs_with("done"), set())

    def test_a_file_that_ran_ahead_of_the_database_is_the_same_tear_mirrored(self) -> None:
        """The classifier must not care which copy won; only that they disagree.

        This module writes the database first, so this half-write is the one its own
        ordering cannot produce — which is exactly why it is worth asserting: a check that
        only understands the failure it expects is a check that will meet the other one.
        """
        contract_id = self._archive_a_legacy_record("torn-file", "success")
        repaired = archive_repair.repaired(self.store.archived_contract(contract_id))
        self._crash_the_first_write([contract_id])
        (self.store.history_dir / f"{contract_id}.json").write_text(
            json.dumps(repaired, indent=2, sort_keys=True) + "\n")

        with self.assertRaises(RepairUnreconciled):
            self.kernel.resume_archive_repair("r1")
        [stranded] = self._evidence()["records"]
        self.assertFalse(stranded["copies_agree"])
        self.assertEqual(stranded["found_file"], stranded["expected_after"])
        self.assertEqual(stranded["found_database"], stranded["expected_before"])
        with self.assertRaises(RepairUnreconciled):
            self.kernel.rollback_archive_repair("r1")
        self.assertEqual(self._evidence()["during"], "rollback")
        self.assertEqual(self._refs_with("rolled_back"), set())

    def test_one_record_nobody_can_classify_costs_the_rollback_zero_restores(self) -> None:
        """Same guarantee as the plan's: classify everything, then act, or not at all."""
        ids = [self._archive_a_legacy_record(f"torn-batch-{i}", "success") for i in range(2)]
        plan = self.kernel.audit_archived_resolutions()["plan_hash"]
        real_write = store_module.atomic_write_json
        calls = {"n": 0}

        def lose_the_second_file(path, value):
            calls["n"] += 1
            return None if calls["n"] == 2 else real_write(path, value)

        with patch("agent_completion.store.atomic_write_json", lose_the_second_file):
            with self.assertRaises(RepairReadbackFailed):
                self._apply(plan)
        self.assertEqual(len(self._refs_with("intent")), 2)
        self.assertEqual(len(self._refs_with("done")), 1)

        with self.assertRaises(RepairUnreconciled):
            self.kernel.rollback_archive_repair("r1")
        self.assertEqual(self._refs_with("rolled_back"), set())
        self.assertEqual([self.store.archived_contract(i)["status"] for i in ids],
                         ["detached", "detached"])

    def test_a_stranded_record_can_be_resumed_once_a_human_has_settled_it(self) -> None:
        """Evidence is only worth writing if acting on it leads somewhere.

        The half-written record here is settled the way a person would settle it — by
        completing the write the crash lost — and the resume that refused now finishes,
        because it is still reading the record rather than the log.
        """
        contract_id = self._archive_a_legacy_record("settled", "success")
        plan = self.kernel.audit_archived_resolutions()["plan_hash"]
        with patch("agent_completion.store.atomic_write_json", lambda path, value: None):
            with self.assertRaises(RepairReadbackFailed):
                self._apply(plan)
        with self.assertRaises(RepairUnreconciled):
            self.kernel.resume_archive_repair("r1")
        self._write_both_copies(contract_id, self.store.archived_contract(contract_id))

        receipt = self.kernel.resume_archive_repair("r1")
        self.assertEqual((receipt["already_done"], receipt["applied"]), (1, 0))
        self.assertEqual(self.store.archived_contract(contract_id)["status"], "detached")

    def test_a_resume_that_has_already_finished_writes_nothing_the_second_time(self) -> None:
        """The applied classification, reached from the other direction: a recovery nobody
        can safely run twice is a recovery nobody will run at all."""
        before = self._crash_between_the_write_and_the_journal()
        (contract_id,) = before
        self.kernel.resume_archive_repair("r1")
        repaired = self.store.archived_contract(contract_id)
        second = self.kernel.resume_archive_repair("r1")
        self.assertEqual((second["already_done"], second["applied"]), (1, 0))
        self.assertEqual(self.store.archived_contract(contract_id), repaired)

    def test_a_resume_after_a_rollback_refuses_instead_of_repairing_again(self) -> None:
        """A reversed authorisation has been spent twice already; it does not stretch to a third."""
        ids = [self._archive_a_legacy_record(f"undone-{i}", "success") for i in range(2)]
        plan = self.kernel.audit_archived_resolutions()["plan_hash"]
        self._apply(plan)
        self.kernel.rollback_archive_repair("r1")
        with self.assertRaises(RepairBlocked) as caught:
            self.kernel.resume_archive_repair("r1")
        self.assertIn("was rolled back", str(caught.exception))
        self.assertEqual([self.store.archived_contract(i)["status"] for i in ids],
                         ["active", "active"])

    def test_a_second_rollback_finds_nothing_left_to_undo(self) -> None:
        """Records already back in their original state are the `remaining` classification,
        reached from the other direction — and a recovery that is not idempotent is a
        recovery nobody can safely retry."""
        ids = [self._archive_a_legacy_record(f"undo-twice-{i}", "success") for i in range(2)]
        plan = self.kernel.audit_archived_resolutions()["plan_hash"]
        self._apply(plan)
        first = self.kernel.rollback_archive_repair("r1")
        second = self.kernel.rollback_archive_repair("r1")
        self.assertEqual((first["restored"], first["untouched"]), (2, 0))
        self.assertEqual((second["restored"], second["untouched"]), (0, 2))
        self.assertEqual([self.store.archived_contract(i)["status"] for i in ids],
                         ["active", "active"])

    def test_a_record_deleted_since_the_repair_is_named_as_gone(self) -> None:
        """Recovery resolves refs through the live history, so a deleted record has to be
        reported as deleted rather than as one that merely changed."""
        ids = [self._archive_a_legacy_record(f"vanished-{i}", "success") for i in range(2)]
        self._crash_the_first_write(ids)
        intents = self._refs_with("intent")
        gone = next(i for i in ids if archive_repair.record_ref(i) not in intents)
        self._delete_both_copies(gone)
        with self.assertRaises(RepairPlanStale) as caught:
            self.kernel.resume_archive_repair("r1")
        self.assertIn("record is gone", str(caught.exception))
        # A rollback owes nothing to a record this run never wrote, so the same deletion
        # must not block it: refusing there would make an unrelated record able to strand a
        # recovery, which is the shape of defect this whole round is about.
        self.assertEqual(self.kernel.rollback_archive_repair("r1")["restored"], 0)

    def test_a_rollback_refuses_when_a_record_it_repaired_has_vanished(self) -> None:
        """The deletion a rollback cannot shrug at: it wrote that one."""
        before = self._crash_between_the_write_and_the_journal()
        (contract_id,) = before
        self._delete_both_copies(contract_id)
        with self.assertRaises(RepairPlanStale) as caught:
            self.kernel.rollback_archive_repair("r1")
        self.assertIn("record is gone", str(caught.exception))

    def test_a_rollback_puts_every_repaired_record_back_byte_for_byte(self) -> None:
        ids = [self._archive_a_legacy_record(f"undo-{i}", "success") for i in range(3)]
        before = {i: self.store.archived_contract(i) for i in ids}
        plan = self.kernel.audit_archived_resolutions()["plan_hash"]
        self._apply(plan)
        receipt = self.kernel.rollback_archive_repair("r1")
        self.assertEqual(receipt["restored"], 3)
        self.assertEqual(receipt["skipped"], 0)
        for contract_id in ids:
            self.assertEqual(self.store.archived_contract(contract_id), before[contract_id])
            on_disk = json.loads((self.store.history_dir / f"{contract_id}.json").read_text())
            self.assertEqual(on_disk, before[contract_id])
        self.assertEqual(self.kernel.audit_archived_resolutions()["candidate_count"], 3)

    def test_a_rollback_refuses_a_backup_that_is_not_the_state_it_recorded(self) -> None:
        """The backup is the only copy of the original; trusting it blindly is the one
        failure with nothing left to fall back on."""
        contract_id = self._archive_a_legacy_record("bad-backup", "success")
        plan = self.kernel.audit_archived_resolutions()["plan_hash"]
        self._apply(plan)
        backup = (Path(self.store.root) / "repair" / "r1" / "backup"
                  / f"{archive_repair.record_ref(contract_id)}.json")
        tampered = json.loads(backup.read_text())
        tampered["terminal_state"] = "blocked"
        backup.write_text(json.dumps(tampered, indent=2, sort_keys=True) + "\n")
        with self.assertRaises(RepairBlocked):
            self.kernel.rollback_archive_repair("r1")
        self.assertEqual(self.store.archived_contract(contract_id)["status"], "detached")

    def test_a_rollback_whose_file_write_vanishes_is_a_failure(self) -> None:
        """A restore that only reaches the database is the same half-write, undone."""
        self._archive_a_legacy_record("undo-half", "success")
        plan = self.kernel.audit_archived_resolutions()["plan_hash"]
        self._apply(plan)
        with patch("agent_completion.store.atomic_write_json", lambda path, value: None):
            with self.assertRaises(RepairReadbackFailed) as caught:
                self.kernel.rollback_archive_repair("r1")
        self.assertIn("file copy", str(caught.exception))

    def test_a_rollback_leaves_alone_anything_edited_since_the_repair(self) -> None:
        """Overwriting a third party's change would be a second incident, not a recovery."""
        kept = self._archive_a_legacy_record("undo-kept", "success")
        edited = self._archive_a_legacy_record("undo-edited", "success")
        plan = self.kernel.audit_archived_resolutions()["plan_hash"]
        self._apply(plan)
        self._rewrite_both_copies(edited, lifecycle_resolution="someone else was here")
        receipt = self.kernel.rollback_archive_repair("r1")
        self.assertEqual((receipt["restored"], receipt["skipped"]), (1, 1))
        self.assertEqual(self.store.archived_contract(kept)["status"], "active")
        self.assertEqual(self.store.archived_contract(edited)["lifecycle_resolution"],
                         "someone else was here")

    def test_a_repair_that_does_not_read_back_is_a_failure(self) -> None:
        """The write returning is not evidence the write landed."""
        self._archive_a_legacy_record("readback", "success")
        plan = self.kernel.audit_archived_resolutions()["plan_hash"]
        with patch.object(self.store, "rewrite_archived_contract", lambda contract: None):
            with self.assertRaises(RepairReadbackFailed) as caught:
                self._apply(plan)
        self.assertIn("database copy", str(caught.exception))

    def test_a_repair_whose_file_write_vanishes_is_a_failure_too(self) -> None:
        """The half that a database-only readback cannot see.

        The two copies are two writes. If the readback checks only the first, a repair that
        updated the row and lost the file reports success and leaves the pair disagreeing —
        which is the very state this module refuses to repair when it finds it.
        """
        contract_id = self._archive_a_legacy_record("half-written", "success")
        plan = self.kernel.audit_archived_resolutions()["plan_hash"]
        with patch("agent_completion.store.atomic_write_json", lambda path, value: None):
            with self.assertRaises(RepairReadbackFailed) as caught:
                self._apply(plan)
        self.assertIn("file copy", str(caught.exception))
        self.assertEqual(self.store.archived_contract(contract_id)["status"], "detached")

    def test_an_already_correct_closed_record_is_never_a_repair_candidate(self) -> None:
        """The repair must not touch history that was already right."""
        contract = self._start("legit", "Implement and verify the parser rewrite")
        contract["terminal_state"] = "success"
        contract["status"] = "closed"
        contract["completion_certified"] = True
        self.store.save(contract, "legit")
        self.store.archive(contract, "legit")
        report = self.kernel.audit_archived_resolutions()
        self.assertEqual((report["candidate_count"], report["divergent_count"]), (0, 0))

    def test_a_closed_record_missing_only_the_flag_keeps_its_certification(self) -> None:
        """A record that genuinely closed is certified true, not detached and denied.

        These are the 274 live records that fail only because the field is newly required.
        Sweeping them into `detached` would rewrite 274 real completions into abandonments.
        """
        contract_id = self._archive_a_legacy_record("legacy-closed", "success")
        record = self.store.archived_contract(contract_id)
        record["status"] = "closed"
        record.pop("completion_certified", None)
        self._write_both_copies(contract_id, record)
        plan = self.kernel.audit_archived_resolutions()["plan_hash"]
        self._apply(plan)
        after = self.store.archived_contract(contract_id)
        self.assertEqual(after["status"], "closed")
        self.assertTrue(after["completion_certified"])
        self.assertNotIn("lifecycle_resolution", after)

    def test_the_repair_receipt_names_no_contract_and_carries_no_payload(self) -> None:
        contract_id = self._archive_a_legacy_record("private", "success")
        plan = self.kernel.audit_archived_resolutions()["plan_hash"]
        report = self._apply(plan)
        directory = Path(self.store.root) / "repair" / "r1"
        for name in ("receipt.json", "manifest.json", "journal.jsonl"):
            text = (directory / name).read_text()
            self.assertNotIn(contract_id, text, f"{name} leaks the raw contract id")
            self.assertNotIn("Implement and verify the parser rewrite", text)
        self.assertFalse(report["receipt"]["raw_contract_ids_reported"])
        self.assertEqual(report["receipt"]["records"][0]["record_ref"],
                         archive_repair.record_ref(contract_id))
        self.assertEqual(report["receipt"]["records"][0]["state"], "repaired")

    def test_a_repair_id_cannot_be_reused_or_escape_its_directory(self) -> None:
        """The backup is named by the id, so a reused id would overwrite an undo."""
        self._archive_a_legacy_record("ids", "success")
        plan = self.kernel.audit_archived_resolutions()["plan_hash"]
        for bad in ("../elsewhere", ".hidden", ""):
            with self.assertRaises(ValueError):
                self._apply(plan, repair_id=bad)
        self._apply(plan)
        with self.assertRaises(ValueError):
            self.kernel.audit_archived_resolutions(
                apply=True, plan_hash=self.kernel.audit_archived_resolutions()["plan_hash"],
                repair_id="r1")

    def test_the_backup_is_complete_before_the_first_record_is_touched(self) -> None:
        """Ordering again: an undo written after the write it undoes is not an undo."""
        ids = [self._archive_a_legacy_record(f"order-{i}", "success") for i in range(3)]
        plan = self.kernel.audit_archived_resolutions()["plan_hash"]
        backup_dir = Path(self.store.root) / "repair" / "r1" / "backup"
        seen: list[int] = []
        real = self.store.rewrite_archived_contract

        def count_backups_first(contract):
            seen.append(len(list(backup_dir.glob("*.json"))))
            return real(contract)

        with patch.object(self.store, "rewrite_archived_contract", count_backups_first):
            self._apply(plan)
        self.assertEqual(seen, [len(ids)] * len(ids))

    def test_a_clean_history_gives_the_audit_nothing_to_do(self) -> None:
        """A reporter that always finds something is not measuring anything."""
        report = self.kernel.audit_archived_resolutions()
        self.assertEqual(report["candidate_count"], 0)
        self.assertEqual(report["candidates_by_reason"], {})

    def test_an_unknown_status_is_refused_at_the_archive_boundary(self) -> None:
        """The enum has to reject something, or it is a list of suggestions."""
        contract = self._start("weird", "Implement and verify the parser rewrite")
        contract["status"] = "finished-ish"
        contract["completion_certified"] = False
        with self.assertRaises(UnresolvedArchive) as caught:
            self.store.archive(contract, "weird")
        self.assertIn("invalid_status", str(caught.exception))

    def test_the_repair_writer_refuses_a_record_it_would_leave_broken(self) -> None:
        """The repair path writes back into history, so it needs the same rule.

        A writer that only the ARCHIVE path checks is a second door into the same room.
        """
        contract = self._start("repair-guard", "Implement and verify the parser rewrite")
        with self.assertRaises(UnresolvedArchive):
            self.store.rewrite_archived_contract(contract)

    def test_the_schema_accepts_and_refuses_the_right_shapes(self) -> None:
        """Exercise the schema, because a schema nothing validates against is decoration.

        That is not hypothetical here: the `status` enum said `["active", "closed"]` while
        the kernel had been writing `suspended` for months, and 775 of 2969 live records
        failed a rule no code ever ran. Eight cases, both directions on both branches — a
        rule that only ever refuses is indistinguishable from a broken schema.
        """
        try:
            import jsonschema
        except ImportError:  # pragma: no cover - optional dev dependency
            self.skipTest("jsonschema is not installed")
        schema = json.loads(
            (Path(__file__).resolve().parents[1]
             / "schemas" / "completion-contract.schema.json").read_text()
        )
        jsonschema.Draft202012Validator.check_schema(schema)
        validator = jsonschema.Draft202012Validator(schema)
        base = {
            "schema_version": 2, "revision": 1, "contract_id": "c", "harness": "codex",
            "session_id_hash": "0123456789abcdef", "task_class": "general",
            "risk_tier": "low", "requirements": [], "gates": [], "task_pack": {},
            "loop": {}, "evidence_records": [], "action_transactions": [], "receipts": [],
            "worker_receipts": [], "quality": {}, "status": "detached",
            "completion_certified": False, "terminal_state": "success",
        }
        without = lambda doc, key: {k: v for k, v in doc.items() if k != key}  # noqa: E731
        valid_retry = {
            "schema_version": 1,
            "basis": "independently_confirmed_non_occurrence",
            "evidence_id": "E" + "c" * 16,
            "verifier_id": "fixture.retry-verifier",
            "source_id": "fixture.provider-readback",
            "request_sha256": "e" * 64,
            "transaction_id": "A" + "a" * 16,
            "logical_effect_sha256": "f" * 64,
            "payload_sha256": "1" * 64,
            "prior_lease_id": "L" + "b" * 16,
            "prior_execution_attempt_sha256": "2" * 64,
            "prior_executed_at": "2026-09-12T00:00:00+00:00",
            "idempotency_contract": None,
            "idempotency_key_sha256": None,
            "observed_at": "2026-09-12T00:00:01+00:00",
            "conclusion": "effect_did_not_occur",
            "readback_sha256": "d" * 64,
            "recorded_at": "2026-09-12T00:00:02+00:00",
        }
        cases = [
            ("detached + uncertified", base, True),
            ("detached + certified", dict(base, completion_certified=True), False),
            ("detached, flag absent", without(base, "completion_certified"), False),
            ("closed + certified", dict(base, status="closed", completion_certified=True), True),
            ("closed + uncertified", dict(base, status="closed", completion_certified=False), False),
            ("closed, flag absent", without(dict(base, status="closed"), "completion_certified"), False),
            ("a live active contract", without(dict(base, status="active", terminal_state=None),
                                               "completion_certified"), True),
            ("an unknown status", dict(base, status="finished-ish"), False),
            (
                "a migrated consumed action lease",
                dict(
                    base,
                    action_transactions=[
                        {
                            "transaction_id": "A" + "a" * 16,
                            "status": "authorized_pending_execution",
                            "execution_leases": [
                                {
                                    "lease_id": "L" + "b" * 16,
                                    "issued_at": "2026-09-12T00:00:00+00:00",
                                    "basis": "legacy_consumed_authorization",
                                    "evidence_id": None,
                                    "consumed_at": None,
                                    "cancelled_at": None,
                                }
                            ],
                        }
                    ],
                ),
                True,
            ),
            (
                "retry evidence with a readback digest",
                dict(
                    base,
                    action_transactions=[
                        {
                            "transaction_id": "A" + "a" * 16,
                            "status": "execution_uncertain",
                            "retry_evidence": [valid_retry],
                        }
                    ],
                ),
                True,
            ),
            (
                "retry evidence without its readback digest",
                dict(
                    base,
                    action_transactions=[
                        {
                            "transaction_id": "A" + "a" * 16,
                            "status": "execution_uncertain",
                            "retry_evidence": [without(valid_retry, "readback_sha256")],
                        }
                    ],
                ),
                False,
            ),
        ]
        for label, document, expected_valid in cases:
            with self.subTest(label):
                errors = list(validator.iter_errors(document))
                self.assertEqual(not errors, expected_valid, [e.message for e in errors])

    def test_every_status_the_kernel_writes_is_declared_in_the_schema(self) -> None:
        """The enum was decoration: the kernel wrote `suspended` and nothing validated it.

        775 of 2968 live records fail the shipped schema on a value the kernel itself
        chose. Derived from the constant rather than hand-listed, so adding a state to one
        and not the other turns this red.
        """
        schema = json.loads(
            (Path(__file__).resolve().parents[1]
             / "schemas" / "completion-contract.schema.json").read_text()
        )
        self.assertEqual(set(schema["properties"]["status"]["enum"]), CONTRACT_STATES)

if __name__ == "__main__":
    unittest.main()
