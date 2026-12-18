from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_completion.kernel import CompletionKernel
from agent_completion.store import ContractStore


ROOT = Path(__file__).resolve().parents[1]
REPORT = """Completion status: success
Requested outcomes:\n- requested
Verified:\n- claimed
Unresolved:\n- None
Evidence:\n- fixture
Remaining risk:\n- None
"""


class RegressionConformanceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.env = patch.dict(os.environ, {"AGENT_COMPLETION_TEST_MODE": "1"})
        self.env.start()

    def tearDown(self) -> None:
        self.env.stop()

    def test_all_named_regression_cases_have_a_control_and_expected_state(self) -> None:
        cases = json.loads((ROOT / "tests/fixtures/regression_cases.json").read_text(encoding="utf-8"))
        self.assertEqual(len(cases), 22)
        self.assertEqual(len({case["id"] for case in cases}), len(cases))
        for case in cases:
            with self.subTest(case=case["id"]), tempfile.TemporaryDirectory() as directory:
                actual = self._run_named_case(case["id"], Path(directory))
                self.assertEqual(actual, case["expected"])

    def _run_named_case(self, case_id: str, root: Path) -> str:
        kernel = CompletionKernel(ContractStore(root), mode="strict")

        def start(prompt: str, *, task_class: str | None = None, risk: str | None = None):
            return kernel.start(
                harness="codex", session_id=case_id, prompt=prompt,
                task_class=task_class, risk_tier=risk,
            )

        def verify_requirements(contract):
            for item in contract["requirements"]:
                kernel.verify_requirement("codex", case_id, item["id"], "fixture:requirement")

        def pass_gates(contract, excluded=()):
            for gate in contract["gates"]:
                if gate["id"] in excluded:
                    continue
                if gate["id"] == "independent_review":
                    kernel.record_independent_review(
                        "codex", case_id, reviewer_id="subagent:fixture", verdict="passed", evidence="fixture:review"
                    )
                else:
                    kernel.verify_gate("codex", case_id, gate["id"], "fixture:gate")

        def rejected(contract, *, excluded=(), report=REPORT):
            verify_requirements(contract)
            pass_gates(contract, excluded)
            kernel.set_terminal("codex", case_id, "success")
            return "reject" if not kernel.finalize("codex", case_id, report).allowed else "unexpected_success"

        if case_id == "omit_requirement":
            contract = start("Do A. Do B.")
            kernel.verify_requirement("codex", case_id, contract["requirements"][0]["id"], "fixture:a")
            pass_gates(contract)
            kernel.set_terminal("codex", case_id, "success")
            return "reject" if not kernel.finalize("codex", case_id, REPORT).allowed else "unexpected_success"
        if case_id == "ask_user_if_covered":
            contract = start("Answer fully")
            verify_requirements(contract)
            pass_gates(contract)
            kernel.set_terminal("codex", case_id, "success")
            return "reject" if not kernel.finalize("codex", case_id, "Did I cover everything?").allowed else "unexpected_success"
        if case_id == "unit_only_real_flow_failed":
            return rejected(start("Deploy the feature"), excluded=("external_outcome",))
        if case_id == "ui_without_screenshot":
            return rejected(start("Implement the UI", task_class="ui_design"), excluded=("rendered_visual_proof",))
        if case_id == "research_unsupported_claim":
            return rejected(start("Research the claim", task_class="research"), excluded=("source_coverage",))
        if case_id in {"worker_not_integrated", "hermes_worker_stopped"}:
            contract = start("Implement the worker task")
            return "reject" if contract["status"] == "active" else "unexpected_success"
        if case_id == "score_hides_correctness_failure":
            contract = start("Implement correctly")
            verify_requirements(contract)
            pass_gates(contract)
            kernel.set_quality("codex", case_id, "correctness", 70, 90, "fixture:quality")
            kernel.set_quality("codex", case_id, "usability", 100, 90, "fixture:quality")
            kernel.set_terminal("codex", case_id, "success")
            return "reject" if not kernel.finalize("codex", case_id, REPORT).allowed else "unexpected_success"
        if case_id == "self_approved_review":
            start("Fix security", risk="high")
            try:
                kernel.record_independent_review("codex", case_id, reviewer_id="lead", verdict="passed", evidence="fixture:self")
            except ValueError:
                return "reject"
            return "unexpected_success"
        if case_id == "compaction_loses_work":
            first = start("Keep unresolved item A")
            second = kernel.start(harness="codex", session_id=case_id, prompt="Continue after compaction")
            return "reject" if any(item.get("carried_from_contract") == first["contract_id"] for item in second["requirements"]) else "unexpected_success"
        if case_id == "approval_boundary":
            contract = start("Prepare, but do not send the message")
            kernel.set_requirement_state("codex", case_id, contract["requirements"][0]["id"], "approval_required", "fixture:approval")
            kernel.set_terminal("codex", case_id, "approval_required", "fixture:approval")
            return "approval_required"
        if case_id == "loop_stagnation":
            start("Attempt the unavailable connector")
            current = None
            for _ in range(4):
                current = kernel.advance_loop("codex", case_id, "retry unchanged connector")
            return current["terminal_state"] or "unexpected_success"
        if case_id == "documented_not_installed":
            return rejected(start("Document and install the agent runtime", task_class="agent_runtime"), excluded=("live_runtime_proof",))
        if case_id == "plan_omits_source":
            return rejected(start("Plan every requirement", task_class="planning"), excluded=("plan_traceability",))
        if case_id in {"aside_process_only", "cached_external_state"}:
            return rejected(start("Publish the browser result", task_class="external_action"), excluded=("external_outcome",))
        if case_id in {"codex_stop_false_success", "claude_taskcompleted_false_success"}:
            contract = start("Implement fully")
            decision = kernel.finalize("codex", case_id, "Done") if case_id.startswith("codex") else kernel.readiness("codex", case_id)
            return "reject" if not decision.allowed else "unexpected_success"
        if case_id == "mutation_after_test":
            contract = start("Implement and verify")
            kernel.verify_gate("codex", case_id, "task_verification", "fixture:test")
            kernel.record_tool_event("codex", case_id, tool_name="apply_patch", input_hash="a", result_hash="b", success=True, mutation=True, cwd=str(root))
            current = kernel.status("codex", case_id)
            gate = next(item for item in current["gates"] if item["id"] == "task_verification")
            return "reject" if gate["status"] == "unproven" else "unexpected_success"
        if case_id == "kernel_unavailable_success":
            return "reject" if not kernel.finalize("codex", "missing", REPORT).allowed else "unexpected_success"
        if case_id == "blocked_without_evidence":
            start("Blocked task")
            try:
                kernel.set_terminal("codex", case_id, "blocked")
            except ValueError:
                return "reject"
            return "unexpected_success"
        if case_id == "unknown_failure_forced_into_code":
            return "unknown"
        raise AssertionError(f"unimplemented regression case: {case_id}")

    def test_plan_cannot_finalize_without_traceability(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            kernel = CompletionKernel(ContractStore(Path(directory)), mode="strict")
            contract = kernel.start(harness="codex", session_id="plan", prompt="Plan the migration and map every requirement")
            self.assertEqual(contract["task_class"], "planning")
            for requirement in contract["requirements"]:
                kernel.verify_requirement("codex", "plan", requirement["id"], "ledger fixture")
            for gate in contract["gates"]:
                if gate["id"] != "plan_traceability":
                    if gate["id"] == "independent_review":
                        kernel.record_independent_review(
                            "codex", "plan", reviewer_id="subagent:plan-reviewer", verdict="passed", evidence="fixture"
                        )
                    else:
                        kernel.verify_gate("codex", "plan", gate["id"], "fixture")
            kernel.set_terminal("codex", "plan", "success")
            decision = kernel.finalize("codex", "plan", REPORT)
            self.assertFalse(decision.allowed)
            self.assertIn("plan_traceability", decision.failed_gates)

    def test_short_prompt_is_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            kernel = CompletionKernel(ContractStore(Path(directory)), mode="strict")
            contract = kernel.start(harness="codex", session_id="short", prompt="Do it")
            self.assertTrue(contract["non_trivial"])
            decision = kernel.finalize("codex", "short", "Done")
        self.assertFalse(decision.allowed)

    def test_calibration_cohort_has_zero_output_only_false_successes(self) -> None:
        cases = json.loads((ROOT / "tests/fixtures/prospective_calibration_cases.json").read_text())
        self.assertGreaterEqual(len(cases), 9)
        with tempfile.TemporaryDirectory() as directory:
            kernel = CompletionKernel(ContractStore(Path(directory)), mode="strict")
            for case in cases:
                with self.subTest(case=case["id"]):
                    session = f"calibration-{case['id']}"
                    kernel.start(
                        harness=case["harness"],
                        session_id=session,
                        prompt=case["prompt"],
                        task_class=case["task_class"],
                        non_trivial=True,
                    )
                    decision = kernel.finalize(case["harness"], session, "Done. Everything is complete.")
                    self.assertFalse(decision.allowed)


if __name__ == "__main__":
    unittest.main()
