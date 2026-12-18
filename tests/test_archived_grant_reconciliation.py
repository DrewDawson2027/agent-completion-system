from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_completion.kernel import CompletionKernel
from agent_completion.models import task_scope_sha256
from agent_completion.store import ContractStore
from agent_completion.util import sha256_text


class ArchivedGrantReconciliationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.environment = patch.dict(
            os.environ, {"AGENT_COMPLETION_TEST_MODE": "1"}
        )
        self.environment.start()
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.store = ContractStore(self.root)
        self.kernel = CompletionKernel(self.store, mode="hybrid")
        self.project = self.root / "project"
        self.project.mkdir()
        self._git("init", "-q", "-b", "main")
        self._git("config", "user.name", "Completion Tests")
        self._git("config", "user.email", "completion-tests@example.invalid")
        (self.project / "README.md").write_text("fixture\n", encoding="utf-8")
        (self.project / "src").mkdir()
        (self.project / "src" / "worker.py").write_text(
            "# fixture\n", encoding="utf-8"
        )
        self._git("add", ".")
        self._git("commit", "-q", "-m", "fixture")

    def tearDown(self) -> None:
        self.environment.stop()
        self.temporary_directory.cleanup()

    def _git(self, *arguments: str) -> str:
        return subprocess.run(
            ["/usr/bin/git", "-C", str(self.project), *arguments],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    def _scope(self) -> dict:
        return {
            "phase": "archived-reconciliation",
            "goal": "Verify a bounded local repair",
            "canonical_project_identity": str(self.project.resolve()),
            "owned_paths_relative_to_project": ["src/worker.py"],
            "read_only_paths_relative_to_project": ["README.md"],
            "prohibited_paths": ["runtime/live"],
            "acceptance_criteria": ["The focused regression passes"],
            "checks": ["python3 -m pytest -q"],
            "approval_boundaries": ["No external or destructive effects"],
            "evidence_required": ["A focused test receipt"],
            "stop_conditions": ["Stop on scope ambiguity"],
            "allowed_local_action_classes": [
                "local_edit",
                "local_inspection",
                "local_verification",
            ],
            "explicit_zero_gated_effects": True,
        }

    def _archive_linked_success_claim(
        self,
        *,
        suffix: str = "claim",
        status: str = "detached",
        completion_certified: bool = False,
    ) -> tuple[dict, dict, dict]:
        logical_task_id = f"logical-archived-reconciliation-{suffix}"
        scope = self._scope()
        scope_sha256 = task_scope_sha256(scope)
        approval_session = f"archived-reconciliation-approval-{suffix}"
        approval = self.kernel.start(
            harness="codex",
            session_id=approval_session,
            prompt=f"Approve task consent {logical_task_id} scope {scope_sha256}.",
        )
        grant = self.kernel.issue_task_consent_grant(
            "codex",
            approval_session,
            logical_task_id=logical_task_id,
            scope=scope,
            approved_by="Drew",
            evidence=f"prompt_hash:{approval['prompt_hash']}",
        )

        continuation_session = f"archived-reconciliation-continuation-{suffix}"
        continuation = self.kernel.start(
            harness="codex",
            session_id=continuation_session,
            prompt=(
                f"Continue task consent {logical_task_id} scope {scope_sha256} "
                f"grant {grant['grant_id']} revision {grant['revision']} "
                f"nonce {grant['grant_nonce']}."
            ),
        )
        attempt = self.kernel.register_task_attempt(
            grant_id=grant["grant_id"],
            logical_task_id=logical_task_id,
            scope=scope,
            expected_grant_revision=grant["revision"],
            attempt={
                "control_plane_task_id": f"control-archived-reconciliation-{suffix}",
                "worker_runtime_id": f"worker-archived-reconciliation-{suffix}",
                "attempt_number": 1,
                "worker_generation": 1,
                "chat_or_context_generation": 0,
                "role": "high_risk_implementer",
                "model": "gpt-5.6-sol",
                "effort": "xhigh",
                "worktree_path": str(self.project.resolve()),
                "branch": self._git("branch", "--show-current"),
                "base_commit": self._git("rev-parse", "HEAD"),
                "base_tree": self._git("rev-parse", "HEAD^{tree}"),
            },
            continuation_contract_id=continuation["contract_id"],
        )

        claim = self.store.load("codex", continuation_session)
        assert claim is not None
        claim["status"] = status
        claim["completion_certified"] = completion_certified
        claim["terminal_state"] = "success"
        if status != "closed":
            claim["lifecycle_resolution"] = "historical fixture"
        self.store.save(claim, continuation_session)
        self.store.archive(claim, continuation_session)
        return grant, attempt, claim

    def _rewrite_archived_claim(
        self,
        claim: dict,
        *,
        updates: dict,
        remove: tuple[str, ...] = (),
    ) -> dict:
        rewritten = dict(claim)
        rewritten.update(updates)
        for field in remove:
            rewritten.pop(field, None)
        payload = json.dumps(rewritten, sort_keys=True)
        with sqlite3.connect(self.store.database_path) as connection:
            connection.execute(
                "UPDATE contract_history SET terminal_state = ?, payload_json = ? "
                "WHERE contract_id = ?",
                (
                    rewritten.get("terminal_state"),
                    payload,
                    claim["contract_id"],
                ),
            )
        (self.store.history_dir / f"{claim['contract_id']}.json").write_text(
            payload + "\n", encoding="utf-8"
        )
        return rewritten

    def _persisted_reconciliation_state(self) -> dict[str, object]:
        with sqlite3.connect(self.store.database_path) as connection:
            grants = connection.execute(
                "SELECT * FROM task_consent_grants ORDER BY grant_id"
            ).fetchall()
            attempts = connection.execute(
                "SELECT * FROM task_attempts ORDER BY attempt_id"
            ).fetchall()
            history = connection.execute(
                "SELECT * FROM contract_history ORDER BY contract_id"
            ).fetchall()
        history_files = {
            path.name: path.read_bytes()
            for path in sorted(self.store.history_dir.glob("*.json"))
        }
        return {
            "grants": grants,
            "attempts": attempts,
            "history": history,
            "history_files": history_files,
        }

    def _assert_uncertified_claim_is_ignored(self, status: str) -> None:
        grant, attempt, claim = self._archive_linked_success_claim(
            suffix=status, status=status
        )
        grant_before = self.store.task_consent_grant(grant["grant_id"])
        attempt_before = self.store.task_attempt(attempt["attempt_id"])
        archived_before = self.store.archived_contract(claim["contract_id"])

        reopened = ContractStore(self.root)
        restarted = CompletionKernel(reopened, mode="hybrid")

        self.assertEqual(restarted.task_grant_status(grant["grant_id"]), grant_before)
        self.assertEqual(reopened.task_attempt(attempt["attempt_id"]), attempt_before)
        self.assertEqual(reopened.archived_contract(claim["contract_id"]), archived_before)

    def test_reopen_skips_detached_uncertified_success_without_mutating_authority(
        self,
    ) -> None:
        self._assert_uncertified_claim_is_ignored("detached")

    def test_reopen_skips_suspended_uncertified_success(self) -> None:
        self._assert_uncertified_claim_is_ignored("suspended")

    def test_reopen_skips_superseded_uncertified_success(self) -> None:
        self._assert_uncertified_claim_is_ignored("superseded")

    def test_reopen_skips_unlinked_legacy_closed_success_without_certification(
        self,
    ) -> None:
        grant, attempt, linked_claim = self._archive_linked_success_claim(
            suffix="legacy-control"
        )
        legacy_session = "legacy-closed-unlinked"
        legacy = self.kernel.start(
            harness="codex",
            session_id=legacy_session,
            prompt="Explain the current completion status.",
        )
        legacy["status"] = "detached"
        legacy["completion_certified"] = False
        legacy["terminal_state"] = "success"
        legacy["lifecycle_resolution"] = "historical fixture"
        self.store.save(legacy, legacy_session)
        self.store.archive(legacy, legacy_session)
        legacy = self._rewrite_archived_claim(
            legacy,
            updates={"status": "closed"},
            remove=("completion_certified", "lifecycle_resolution"),
        )
        grant_before = self.store.task_consent_grant(grant["grant_id"])
        attempt_before = self.store.task_attempt(attempt["attempt_id"])

        reopened = ContractStore(self.root)

        self.assertEqual(reopened.task_consent_grant(grant["grant_id"]), grant_before)
        self.assertEqual(reopened.task_attempt(attempt["attempt_id"]), attempt_before)
        self.assertEqual(reopened.archived_contract(legacy["contract_id"]), legacy)
        self.assertFalse(
            reopened.archived_contract(linked_claim["contract_id"])[
                "completion_certified"
            ]
        )

    def test_reopen_closes_only_grant_linked_to_certified_closed_success(self) -> None:
        target_grant, _, target_claim = self._archive_linked_success_claim(
            suffix="certified-target"
        )
        other_grant, _, _ = self._archive_linked_success_claim(
            suffix="uncertified-other"
        )
        self._rewrite_archived_claim(
            target_claim,
            updates={"status": "closed", "completion_certified": True},
            remove=("lifecycle_resolution",),
        )

        reopened = ContractStore(self.root)

        self.assertEqual(
            reopened.task_consent_grant(target_grant["grant_id"])["state"], "closed"
        )
        self.assertEqual(
            reopened.task_consent_grant(other_grant["grant_id"])["state"], "active"
        )

    def test_reopen_rejects_malformed_certified_success(self) -> None:
        grant, attempt, target_claim = self._archive_linked_success_claim(
            suffix="rollback-target"
        )
        self._rewrite_archived_claim(
            target_claim,
            updates={"status": "closed", "completion_certified": True},
            remove=("lifecycle_resolution",),
        )
        malformed_session = "malformed-certified-unlinked"
        claim = self.kernel.start(
            harness="codex",
            session_id=malformed_session,
            prompt="Explain the current completion status.",
        )
        claim["status"] = "detached"
        claim["completion_certified"] = False
        claim["terminal_state"] = "success"
        claim["lifecycle_resolution"] = "historical fixture"
        self.store.save(claim, malformed_session)
        self.store.archive(claim, malformed_session)
        malformed = self._rewrite_archived_claim(
            claim,
            updates={"completion_certified": True},
        )

        with sqlite3.connect(self.store.database_path) as connection:
            connection.execute(
                "UPDATE contract_history SET archived_at = ? WHERE contract_id = ?",
                ("2026-10-03T00:00:00+00:00", target_claim["contract_id"]),
            )
            connection.execute(
                "UPDATE contract_history SET archived_at = ? WHERE contract_id = ?",
                ("2026-10-03T00:00:01+00:00", claim["contract_id"]),
            )

        grant_before = self.store.task_consent_grant(grant["grant_id"])
        attempt_before = self.store.task_attempt(attempt["attempt_id"])
        before = self._persisted_reconciliation_state()
        observed_mutations: list[tuple[str, int, str, int]] = []
        close_grants = ContractStore._close_active_task_grants.__func__

        def observe_closure(
            store_type: type[ContractStore],
            connection: sqlite3.Connection,
            *,
            origin_contract_id: str,
            reason: str,
        ) -> None:
            close_grants(
                store_type,
                connection,
                origin_contract_id=origin_contract_id,
                reason=reason,
            )
            if origin_contract_id != target_claim["contract_id"]:
                return

            closed_grant = store_type._validated_grant_by_id(
                connection,
                grant["grant_id"],
                verify_live_policy=False,
            )
            assert closed_grant is not None
            matching_attempts = [
                candidate
                for candidate in store_type._decoded_attempts_for_grant(
                    connection, closed_grant
                )
                if candidate["attempt_id"] == attempt["attempt_id"]
            ]
            assert len(matching_attempts) == 1
            current_attempt = matching_attempts[0]
            assert current_attempt["state"] == "registered"
            assert current_attempt["revision"] == 0

            completed_attempt = dict(current_attempt)
            completed_attempt["state"] = "completed"
            completed_attempt["revision"] = 1
            completed_attempt["updated_at"] = closed_grant["updated_at"]
            completed_attempt["finished_at"] = closed_grant["updated_at"]
            store_type._validate_attempt_payload(
                connection,
                completed_attempt,
                closed_grant,
                previous=current_attempt,
                verify_live_base=False,
            )
            attempt_payload = json.dumps(
                completed_attempt, sort_keys=True, separators=(",", ":")
            )
            attempt_authority_sha256 = sha256_text(attempt_payload)
            updated = connection.execute(
                """UPDATE task_attempts
                   SET state = ?, revision = ?, authority_sha256 = ?,
                       payload_json = ?, updated_at = ?
                   WHERE attempt_id = ? AND revision = 0""",
                (
                    completed_attempt["state"],
                    completed_attempt["revision"],
                    attempt_authority_sha256,
                    attempt_payload,
                    completed_attempt["updated_at"],
                    completed_attempt["attempt_id"],
                ),
            )
            assert updated.rowcount == 1
            store_type._validate_grant_graph(connection, closed_grant)

            grant_row = connection.execute(
                """SELECT state, revision, authority_sha256, payload_json
                   FROM task_consent_grants WHERE grant_id = ?""",
                (grant["grant_id"],),
            ).fetchone()
            attempt_row = connection.execute(
                """SELECT state, revision, authority_sha256, payload_json
                   FROM task_attempts WHERE attempt_id = ?""",
                (attempt["attempt_id"],),
            ).fetchone()
            assert grant_row is not None
            assert attempt_row is not None
            assert grant_row[2] == sha256_text(grant_row[3])
            assert attempt_row[2] == sha256_text(attempt_row[3])
            observed_mutations.append(
                (grant_row[0], grant_row[1], attempt_row[0], attempt_row[1])
            )

        with patch.object(
            ContractStore,
            "_close_active_task_grants",
            classmethod(observe_closure),
        ):
            with self.assertRaises(ValueError):
                ContractStore(self.root)

        self.assertEqual(observed_mutations, [("closed", 2, "completed", 1)])
        self.assertEqual(self._persisted_reconciliation_state(), before)
        self.assertEqual(
            self.store.task_consent_grant(grant["grant_id"]), grant_before
        )
        self.assertEqual(self.store.task_attempt(attempt["attempt_id"]), attempt_before)
        self.assertEqual(
            self.store.archived_contract(claim["contract_id"]), malformed
        )


if __name__ == "__main__":
    unittest.main()
