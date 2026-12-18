from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_completion.control_plane_audit import classify_control_plane, run_control_plane_doctor


class ControlPlaneAuditTests(unittest.TestCase):
    def test_every_known_observation_gets_a_non_destructive_disposition(self) -> None:
        payload = {
            "ok": True,
            "ready_for_supported_task_routing": True,
            "ready_for_visible_task_routing": False,
            "observations": [
                {"code": "stale_allocator_assignment", "path": "/missing"},
                {"code": "dirty_untracked_worktree", "path": "/dirty", "paths": ["a.py"]},
                {"code": "unregistered_physical_clean_worktree", "path": "/clean"},
                {"code": "historical_allocator_assignment", "path": "/historical"},
                {"code": "unregistered_physical_worktree", "path": "/quarantined"},
                {"code": "parked_worktree_quarantined", "path": "/parked"},
            ],
        }
        report = classify_control_plane(payload)
        self.assertEqual(report["unclassified_count"], 0)
        self.assertEqual(report["observation_count"], 6)
        self.assertFalse(report["mutation_performed"])
        self.assertFalse(report["raw_paths_persisted"])

    def test_unknown_code_remains_visible(self) -> None:
        report = classify_control_plane({"ok": True, "observations": [{"code": "future_code", "path": "/x"}]})
        self.assertEqual(report["unclassified_count"], 1)

    def test_doctor_uses_pinned_command_and_sanitized_environment(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            script = home / ".codex/routing/orchestrator/control_plane.py"
            script.parent.mkdir(parents=True)
            script.write_text("# control plane\n", encoding="utf-8")
            payload = {
                "ok": True,
                "ready_for_supported_task_routing": True,
                "ready_for_visible_task_routing": True,
                "observations": [],
            }
            completed = subprocess.CompletedProcess([], 0, json.dumps(payload), "")
            with patch("agent_completion.control_plane_audit.subprocess.run", return_value=completed) as run:
                report = run_control_plane_doctor(home=home, interpreter=Path("/usr/bin/python3"))
            argv = run.call_args.args[0]
            environment = run.call_args.kwargs["env"]
            self.assertEqual(argv, ["/usr/bin/python3", str(script.resolve()), "--json", "doctor"])
            self.assertEqual(
                set(environment),
                {"HOME", "PATH", "PYTHONDONTWRITEBYTECODE", "PYTHONNOUSERSITE"},
            )
            self.assertTrue(report["source_ok"])
            self.assertEqual(report["execution"]["failure_stage"], None)

    def test_doctor_failure_retains_structured_evidence_without_raw_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            script = home / ".codex/routing/orchestrator/control_plane.py"
            script.parent.mkdir(parents=True)
            script.write_text("# control plane\n", encoding="utf-8")
            completed = subprocess.CompletedProcess([], 2, "private stdout", "private stderr")
            with patch("agent_completion.control_plane_audit.subprocess.run", return_value=completed):
                report = run_control_plane_doctor(home=home, interpreter=Path("/usr/bin/python3"))
            execution = report["execution"]
            self.assertEqual(execution["failure_stage"], "process_exit")
            self.assertEqual(execution["returncode"], 2)
            self.assertEqual(execution["stdout_bytes"], len("private stdout".encode()))
            self.assertEqual(execution["stderr_bytes"], len("private stderr".encode()))
            self.assertEqual(
                execution["stderr_sha256"], hashlib.sha256(b"private stderr").hexdigest()
            )
            self.assertNotIn("private stdout", json.dumps(report))
            self.assertNotIn("private stderr", json.dumps(report))


if __name__ == "__main__":
    unittest.main()
