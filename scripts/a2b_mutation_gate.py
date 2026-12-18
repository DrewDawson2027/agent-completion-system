#!/usr/bin/env python3
"""Mutation gate for the A2b archive-resolution rule.

A green suite is evidence about the code only after each guarantee has been made to fail.
Every mutation below is a plausible defect in the code this change introduced, paired with
the one test that must go red for it. A survivor is a test defect, not a curiosity.

Scoped to the A2b change rather than the whole kernel: a gate that claims to cover code it
was never aimed at is the same lie in a larger font.

    python3 scripts/a2b_mutation_gate.py
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src" / "agent_completion"
SCHEMA = REPO / "schemas" / "completion-contract.schema.json"
REPAIR = REPO / "src" / "agent_completion" / "archive_repair.py"
TESTS = REPO / "tests" / "test_kernel.py"
INFLIGHT = REPO / ".a2b-mutation-inflight.json"
TIMEOUT = 300

#: (name, file, anchor, replacement, the test that must fail)
MUTATIONS: list[tuple[str, Path, str, str, str]] = [
    # ---------------------------------------------------------------- the two leaking sites
    ("detach-archives-without-resolving", SRC / "kernel.py",
     '            self._resolve_unadjudicated(\n'
     '                existing, status="detached", reason="new unrelated user task"\n'
     '            )\n',
     "",
     "test_a_detached_contract_is_resolved_rather_than_frozen_while_active"),

    ("supersede-archives-without-resolving", SRC / "kernel.py",
     '            self._resolve_unadjudicated(\n'
     '                existing, status="superseded", reason="replaced by a continuing contract"\n'
     '            )\n',
     "",
     "test_a_superseded_contract_is_resolved_too"),

    ("detach-and-supersede-share-one-resolution", SRC / "kernel.py",
     '                existing, status="superseded", reason="replaced by a continuing contract"',
     '                existing, status="detached", reason="replaced by a continuing contract"',
     "test_a_superseded_contract_is_resolved_too"),

    # ---------------------------------------------------------------- the helper
    ("the-resolution-does-not-change-the-status", SRC / "kernel.py",
     '        contract["status"] = status\n        contract["lifecycle_resolution"] = reason',
     '        contract["lifecycle_resolution"] = reason',
     "test_a_detached_contract_is_resolved_rather_than_frozen_while_active"),

    ("the-resolution-forgets-the-uncertified-flag", SRC / "kernel.py",
     '        contract["completion_certified"] = False\n\n    def set_terminal',
     '\n    def set_terminal',
     "test_a_detached_contract_is_resolved_rather_than_frozen_while_active"),

    ("an-unadjudicated-contract-is-certified-anyway", SRC / "kernel.py",
     '        contract["completion_certified"] = False\n\n    def set_terminal',
     '        contract["completion_certified"] = True\n\n    def set_terminal',
     "test_a_detached_contract_is_resolved_rather_than_frozen_while_active"),

    ("the-helper-accepts-active-as-a-resolution", SRC / "kernel.py",
     '        if status not in RESOLVED_STATES:\n            raise ValueError(f"not a resolution: {status}")',
     "        pass",
     "test_the_resolution_helper_refuses_a_status_that_is_not_a_resolution"),

    ("the-claim-is-thrown-away-instead-of-kept", SRC / "kernel.py",
     '        contract["lifecycle_resolution"] = reason\n        contract["completion_certified"] = False',
     '        contract["lifecycle_resolution"] = reason\n        contract["completion_certified"] = False\n'
     '        contract["terminal_state"] = None',
     "test_a_detached_contract_is_resolved_rather_than_frozen_while_active"),

    # ---------------------------------------------------------------- the chokepoint
    ("archive-does-not-check-anything", SRC / "store.py",
     '        errors = archived_contract_errors(contract)\n'
     '        if errors:\n'
     '            raise UnresolvedArchive("; ".join(errors))\n'
     '        contract["harness"] = normalize_harness(str(contract["harness"]))',
     '        contract["harness"] = normalize_harness(str(contract["harness"]))',
     "test_no_archive_call_site_can_leave_a_contract_active"),

    ("archive-reports-a-violation-instead-of-refusing", SRC / "store.py",
     '            raise UnresolvedArchive("; ".join(errors))\n'
     '        contract["harness"] = normalize_harness(str(contract["harness"]))',
     '            pass\n'
     '        contract["harness"] = normalize_harness(str(contract["harness"]))',
     "test_no_archive_call_site_can_leave_a_contract_active"),

    # ---------------------------------------------------------------- the rule itself
    ("an-active-contract-may-be-archived", SRC / "models.py",
     '    elif status == "active":\n'
     '        errors.append("archived_while_active: it needs a resolution, not a frozen contract")',
     "    elif False:\n        pass",
     "test_no_archive_call_site_can_leave_a_contract_active"),

    ("a-resolution-need-not-say-it-is-uncertified", SRC / "models.py",
     '    elif certified is not False:\n'
     '        errors.append(f"uncertified_flag_missing: a {status} contract must carry "\n'
     '                      "completion_certified=false")',
     "    elif False:\n        pass",
     "test_a_resolution_without_the_uncertified_flag_is_refused"),

    ("a-closed-contract-need-not-say-it-was-certified", SRC / "models.py",
     '        if certified is not True:\n'
     '            errors.append("closed_without_certification: completion_certified must be true")',
     "        pass",
     "test_a_closed_contract_must_state_that_it_was_certified"),

    ("any-status-string-is-accepted", SRC / "models.py",
     '    if status not in CONTRACT_STATES:\n        errors.append(f"invalid_status: {status}")\n'
     '    elif status == "active":',
     '    if False:\n        errors.append(f"invalid_status: {status}")\n'
     '    elif status == "active":',
     "test_an_unknown_status_is_refused_at_the_archive_boundary"),

    # ---------------------------------------------------------------- closing certifies
    ("finalize-closes-without-certifying", SRC / "kernel.py",
     '            contract["status"] = "closed"\n            contract["completion_certified"] = True\n'
     '            self.store.save(contract, session_id)\n            self.store.archive(contract, session_id)',
     '            contract["status"] = "closed"\n'
     '            self.store.save(contract, session_id)\n            self.store.archive(contract, session_id)',
     "test_a_real_completion_still_closes_and_certifies"),

    # ---------------------------------------------------------------- the audit door
    ("the-dry-run-writes-anyway", SRC / "kernel.py",
     '        if apply:\n            # No id check here:',
     '        if True:\n            # No id check here:',
     "test_the_audit_reports_legacy_records_without_touching_them"),


    # ---------------------------------------------------------------- the plan hash
    ("the-plan-hash-forgets-the-before-state", REPAIR,
     '[c["record_ref"], c["errors"], c["before_digest"], c["after_digest"]]',
     '[c["record_ref"], c["errors"]]',
     "test_a_changed_payload_invalidates_the_plan_even_with_identical_errors"),

    ("the-plan-hash-forgets-the-intended-result", REPAIR,
     '[c["record_ref"], c["errors"], c["before_digest"], c["after_digest"]]',
     '[c["record_ref"], c["errors"], c["before_digest"]]',
     "test_the_plan_binds_the_result_it_promised_not_only_the_input"),


    ("the-before-state-is-hashed-from-a-chosen-subset", REPAIR,
     "def canonical(record: dict[str, Any]) -> str:\n"
     '    return json.dumps(record, sort_keys=True, separators=(",", ":"))',
     "def canonical(record: dict[str, Any]) -> str:\n"
     '    keep = ("contract_id", "status", "completion_certified", "lifecycle_resolution")\n'
     '    return json.dumps({k: record.get(k) for k in keep}, sort_keys=True)',
     "test_a_field_the_repair_never_reads_still_invalidates_the_plan"),

    # ---------------------------------------------------------------- divergence
    ("a-file-that-disagrees-with-the-database-is-repaired-anyway", REPAIR,
     '            if file_digest != before_digest:',
     '            if False:',
     "test_a_record_whose_two_copies_disagree_blocks_the_whole_repair"),

    ("divergence-is-reported-but-does-not-stop-the-repair", REPAIR,
     '        if current["divergent"]:\n            raise RepairBlocked(',
     '        if False:\n            raise RepairBlocked(',
     "test_a_record_whose_two_copies_disagree_blocks_the_whole_repair"),

    ("a-missing-file-copy-is-treated-as-agreement", REPAIR,
     '        from_file = self.store.archived_contract_file(contract_id)',
     '        from_file = self.store.archived_contract_file(contract_id) or from_db',
     "test_a_missing_file_copy_counts_as_a_disagreement"),

    # ---------------------------------------------------------------- preflight

    ("preflight-ignores-the-file-copy", REPAIR,
     "            if digest(from_file) != entry[\"file_digest\"]:\n"
     "                raise RepairPlanStale(f\"file copy changed since the plan: {entry['record_ref']}\")",
     "            pass",
     "test_a_resume_refuses_when_only_the_file_copy_of_a_remaining_record_moved"),

    ("no-record-is-rechecked-at-the-moment-it-is-written", REPAIR,
     '        if digest(from_db) != entry["before_digest"]:\n'
     '            raise RepairPlanStale(f"record changed mid-batch: {entry[\'record_ref\']}")',
     "        pass",
     "test_a_record_that_moves_mid_batch_is_not_written_from_a_stale_read"),

    ("the-mid-batch-recheck-ignores-the-file-copy", REPAIR,
     '        if digest(from_file) != entry["file_digest"]:\n'
     '            raise RepairPlanStale(f"file copy changed mid-batch: {entry[\'record_ref\']}")',
     "        pass",
     "test_a_file_copy_that_moves_mid_batch_stops_the_write_too"),

    # ---------------------------------------------------------------- recoverability
    ("the-backup-is-written-after-the-records-are-repaired", REPAIR,
     "        for entry in entries:\n"
     "            from_db, _ = self._both_copies(entry[\"contract_id\"])\n"
     "            atomic_write_json(backup_dir / f\"{entry['record_ref']}.json\", from_db)\n",
     "",
     "test_the_backup_is_complete_before_the_first_record_is_touched"),

    ("the-journal-records-the-write-only-after-it-succeeds", REPAIR,
     '        self._journal(repair_id, record_ref=entry["record_ref"], step="intent",\n'
     '                      before_digest=entry["before_digest"], after_digest=entry["after_digest"])\n',
     "",
     "test_a_repair_that_dies_mid_batch_leaves_a_journal_and_a_backup"),

    ("nothing-is-read-back-after-the-write", REPAIR,
     '        self.store.rewrite_archived_contract(after)\n'
     '        self._readback(entry["record_ref"], entry["contract_id"], entry["after_digest"])\n',
     '        self.store.rewrite_archived_contract(after)\n',
     "test_a_repair_that_does_not_read_back_is_a_failure"),

    ("the-readback-only-checks-the-database", REPAIR,
     '        if actual_file != expected:\n'
     '            raise RepairReadbackFailed(f"file copy is not what was written: {ref}")',
     "        pass",
     "test_a_repair_whose_file_write_vanishes_is_a_failure_too"),

    # ------------------------------------------------- recovery reads the record, not the log
    # R16 was rejected here: a record written durably a moment before the crash carries an
    # `intent` and no `done`, and every one of these mutations puts the journal back in
    # charge of deciding what happened to it.
    ("a-resume-classifies-from-the-journal-instead-of-the-record", REPAIR,
     '            state, evidence = self._durable_state(entry)\n'
     '            evidence["journal_step"] = "done" if ref in finished else "intent"\n'
     '            if state == APPLIED:\n'
     '                applied.append(entry)',
     '            state, evidence = (APPLIED if ref in finished else REMAINING), {}\n'
     '            evidence["journal_step"] = "done" if ref in finished else "intent"\n'
     '            if state == APPLIED:\n'
     '                applied.append(entry)',
     "test_a_record_written_just_before_the_crash_is_reconciled_not_stranded"),

    ("the-classifier-accepts-a-database-copy-the-file-disagrees-with", REPAIR,
     '        if found_db == found_file == entry["after_digest"]:',
     '        if found_db == entry["after_digest"]:',
     "test_a_resume_refuses_a_record_whose_write_reached_only_the_database"),

    ("the-classifier-accepts-a-file-copy-the-database-disagrees-with", REPAIR,
     '        if found_db == found_file == entry["after_digest"]:',
     '        if found_file == entry["after_digest"]:',
     "test_a_file_that_ran_ahead_of_the_database_is_the_same_tear_mirrored"),

    ("an-unfinished-record-is-judged-by-its-file-copy-alone", REPAIR,
     '        elif found_db == found_file == entry["before_digest"]:',
     '        elif found_file == entry["before_digest"]:',
     "test_a_resume_refuses_a_record_whose_write_reached_only_the_database"),

    ("an-unfinished-record-is-judged-by-its-database-copy-alone", REPAIR,
     '        elif found_db == found_file == entry["before_digest"]:',
     '        elif found_db == entry["before_digest"]:',
     "test_a_file_that_ran_ahead_of_the_database_is_the_same_tear_mirrored"),

    ("a-resume-repairs-what-it-could-not-classify", REPAIR,
     '        if stranded:\n            self._fail_closed(repair_id, stranded, during="resume")',
     '        if False:\n            self._fail_closed(repair_id, stranded, during="resume")',
     "test_a_resume_refuses_a_record_whose_write_reached_only_the_database"),

    ("the-manual-recovery-evidence-is-never-written", REPAIR,
     '        path = self._repair_dir(repair_id) / "manual-recovery.json"\n'
     "        atomic_write_json(path, {",
     '        path = self._repair_dir(repair_id) / "manual-recovery.json"\n'
     "        _unwritten = ({",
     "test_a_resume_refuses_a_record_whose_write_reached_only_the_database"),

    ("the-reconciled-record-is-never-recorded-as-done", REPAIR,
     '                self._journal(repair_id, record_ref=entry["record_ref"], step="done",\n'
     '                              after_digest=entry["after_digest"], reconciled=True)',
     "                pass",
     "test_a_record_written_just_before_the_crash_is_reconciled_not_stranded"),

    ("a-resume-repeats-the-records-that-already-succeeded", REPAIR,
     "                applied.append(entry)",
     "                remaining.append(entry)",
     "test_a_resumed_repair_finishes_the_records_the_first_run_did_not"),

    ("a-resume-after-a-rollback-repairs-everything-again", REPAIR,
     '        if any(entry.get("step") in {"rollback_intent", "rolled_back", "rollback_complete"}\n'
     "               for entry in journal):",
     "        if False:",
     "test_a_resume_after_a_rollback_refuses_instead_of_repairing_again"),

    ("a-resume-skips-preflight-because-it-already-passed-once", REPAIR,
     '        self._preflight([e for e in entries if e["record_ref"] not in started])',
     "        pass",
     "test_a_resume_refuses_when_only_the_file_copy_of_a_remaining_record_moved"),

    ("a-record-that-vanished-resolves-to-nothing-instead", REPAIR,
     "        if contract_id is None:\n"
     '            raise RepairPlanStale(f"record is gone: {ref}")',
     "        if contract_id is None:\n"
     '            contract_id = ""',
     "test_a_record_deleted_since_the_repair_is_named_as_gone"),

    # ---------------------------------------------------------------- rollback
    ("rollback-skips-the-record-that-died-after-its-write-landed", REPAIR,
     "            if ref not in started:\n"
     "                untouched += 1  # never written, so there is nothing to put back",
     "            if ref not in finished:\n"
     "                untouched += 1  # never written, so there is nothing to put back",
     "test_a_rollback_reaches_the_record_that_died_after_its_write_landed"),

    ("rollback-overwrites-a-record-someone-else-changed", REPAIR,
     "            if state == APPLIED:\n                to_restore.append(entry)",
     "            if state != REMAINING:\n                to_restore.append(entry)",
     "test_a_rollback_leaves_alone_anything_edited_since_the_repair"),

    ("a-record-already-back-in-place-is-called-a-third-party-edit", REPAIR,
     "            elif state == REMAINING:\n"
     "                untouched += 1  # the write never landed, or a rollback already put it back",
     "            elif False:\n"
     "                untouched += 1  # the write never landed, or a rollback already put it back",
     "test_a_second_rollback_finds_nothing_left_to_undo"),

    ("rollback-cannot-tell-an-edited-record-from-a-torn-one", REPAIR,
     "            elif ref in finished:\n                skipped_refs.append(ref)",
     "            elif False:\n                skipped_refs.append(ref)",
     "test_a_rollback_leaves_alone_anything_edited_since_the_repair"),

    ("rollback-restores-what-it-could-not-classify", REPAIR,
     '        if stranded:\n            self._fail_closed(repair_id, stranded, during="rollback")',
     '        if False:\n            self._fail_closed(repair_id, stranded, during="rollback")',
     "test_one_record_nobody_can_classify_costs_the_rollback_zero_restores"),

    ("rollback-trusts-whatever-is-in-the-backup-file", REPAIR,
     '            if digest(original) != entry["before_digest"]:\n'
     '                raise RepairBlocked(f"backup does not match the manifest: {ref}")',
     "            pass",
     "test_a_rollback_refuses_a_backup_that_is_not_the_state_it_recorded"),

    ("rollback-writes-the-database-and-forgets-the-file", REPAIR,
     '            self._readback(ref, entry["contract_id"], entry["before_digest"])',
     "            pass",
     "test_a_rollback_whose_file_write_vanishes_is_a_failure"),

    # ---------------------------------------------------------------- the repair id
    ("any-repair-id-is-acceptable", REPAIR,
     '        if not repair_id or "/" in repair_id or repair_id.startswith("."):\n'
     '            raise ValueError(f"unsafe repair id: {repair_id!r}")',
     "        pass",
     "test_a_repair_id_cannot_be_reused_or_escape_its_directory"),

    ("a-repair-id-may-be-reused-over-an-existing-backup", REPAIR,
     '        if directory.exists():\n'
     '            raise ValueError(f"repair id already used: {repair_id}")',
     "        pass",
     "test_a_repair_id_cannot_be_reused_or_escape_its_directory"),

    # ---------------------------------------------------------------- what repair writes
    ("repair-certifies-what-it-repairs", REPAIR,
     '    after["completion_certified"] = after.get("status") == "closed"',
     '    after["completion_certified"] = True',
     "test_repair_records_a_resolution_and_never_invents_an_adjudication"),

    ("repair-closes-a-record-that-claimed-success", REPAIR,
     '        after["status"] = "detached"',
     '        after["status"] = "closed" if after.get("terminal_state") == "success" else "detached"',
     "test_repair_records_a_resolution_and_never_invents_an_adjudication"),

    ("repair-detaches-a-record-that-was-only-missing-the-flag", REPAIR,
     '    if after.get("status") not in {"closed", "suspended", "superseded", "detached"}:',
     "    if True:",
     "test_a_closed_record_missing_only_the_flag_keeps_its_certification"),

    ("repair-throws-away-the-claim-it-cannot-adjudicate", REPAIR,
     '    after["completion_certified"] = after.get("status") == "closed"\n    return after',
     '    after["terminal_state"] = None\n'
     '    after["completion_certified"] = after.get("status") == "closed"\n    return after',
     "test_repair_records_a_resolution_and_never_invents_an_adjudication"),

    ("the-receipt-carries-the-raw-contract-id", REPAIR,
     'def record_ref(contract_id: str) -> str:\n'
     '    """A stable handle for a record that is not the record\'s identifier."""\n'
     '    return safe_id(contract_id, "contract")',
     'def record_ref(contract_id: str) -> str:\n'
     '    """A stable handle for a record that is not the record\'s identifier."""\n'
     '    return contract_id',
     "test_the_repair_receipt_names_no_contract_and_carries_no_payload"),

    # ---------------------------------------------------------------- the writers
    ("repair-updates-the-database-but-not-the-file", SRC / "store.py",
     "        target = self.history_dir / f\"{contract_id}.json\"\n"
     "        atomic_write_json(target, contract)\n        return target",
     "        target = self.history_dir / f\"{contract_id}.json\"\n        return target",
     "test_repair_writes_the_file_and_the_database_together"),

    ("repair-skips-the-rule-on-the-way-back-in", SRC / "store.py",
     '        errors = archived_contract_errors(contract)\n'
     '        if errors:\n'
     '            raise UnresolvedArchive("; ".join(errors))\n'
     '        return self._write_archived(contract)',
     '        return self._write_archived(contract)',
     "test_the_repair_writer_refuses_a_record_it_would_leave_broken"),

    # ---------------------------------------------------------------- the schema
    ("the-schema-forgets-a-status-the-kernel-writes", SCHEMA,
     '"enum": ["active", "closed", "suspended", "superseded", "detached"]',
     '"enum": ["active", "closed", "suspended", "superseded"]',
     "test_every_status_the_kernel_writes_is_declared_in_the_schema"),

    ("the-schema-lets-an-unclosed-contract-claim-certification", SCHEMA,
     '{"completion_certified": {"const": false}},\n        "required": ["completion_certified"]',
     '{"completion_certified": {"type": "boolean"}},\n        "required": []',
     "test_the_schema_accepts_and_refuses_the_right_shapes"),

    ("the-schema-stops-requiring-a-closed-contract-to-be-certified", SCHEMA,
     '{"completion_certified": {"const": true}}',
     '{"completion_certified": {"type": "boolean"}}',
     "test_the_schema_accepts_and_refuses_the_right_shapes"),
]


def clear_bytecode() -> int:
    removed = 0
    for cache in REPO.rglob("__pycache__"):
        for item in cache.glob("*.pyc"):
            item.unlink()
            removed += 1
    return removed


def stash(path: Path, original: str) -> None:
    INFLIGHT.write_text(json.dumps({"path": str(path), "original": original}))


def unstash() -> None:
    INFLIGHT.unlink(missing_ok=True)


def repair_interrupted_run() -> str | None:
    """A killed gate must not leave its mutant behind.

    `finally` does not run on SIGTERM, so the stash goes to DISK before the mutation is
    applied and the next start puts it back. Learned the expensive way in a sibling repo:
    a killed run left a write guard disabled in a checkout that looked clean.
    """
    if not INFLIGHT.exists():
        return None
    record = json.loads(INFLIGHT.read_text())
    Path(record["path"]).write_text(record["original"])
    unstash()
    return record["path"]


def _die_through_finally(signum, frame):  # pragma: no cover - signal path
    raise SystemExit(f"terminated by signal {signum}")


@contextlib.contextmanager
def mutated(path: Path, old: str, new: str):
    original = path.read_text()
    stash(path, original)
    try:
        path.write_text(original.replace(old, new, 1))
        yield
    finally:
        path.write_text(original)
        unstash()


def run(selector: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-k", selector, "tests/"],
        cwd=REPO, capture_output=True, text=True, timeout=TIMEOUT,
        env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
    )


def preflight() -> list[str]:
    """A selector that matches no test scores every mutation against it as CAUGHT.

    pytest exits non-zero when it collects nothing, and an exit code alone cannot tell
    "the defect was caught" from "there was nothing here to catch it".
    """
    unmatched = []
    for selector in sorted({node for *_rest, node in MUTATIONS}):
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "--collect-only", "-q", "-k", selector, "tests/"],
            cwd=REPO, capture_output=True, text=True, timeout=TIMEOUT,
            env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
        )
        if result.returncode != 0 or "no tests ran" in result.stdout:
            unmatched.append(selector)
    return unmatched


def main() -> int:
    signal.signal(signal.SIGTERM, _die_through_finally)
    repaired = repair_interrupted_run()
    if repaired:
        print(f"REPAIRED {repaired} — a previous run was killed mid-mutation", flush=True)
    print(f"cleared {clear_bytecode()} cached .pyc files", flush=True)

    ambiguous = []
    for name, path, old, _new, _node in MUTATIONS:
        count = path.read_text().count(old)
        if count != 1:
            ambiguous.append(f"{name}: anchor matches {count}x in {path.name}")
    if ambiguous:
        print("ANCHORS THAT ARE NOT UNIQUE — these mutations cannot be trusted:")
        for line in ambiguous:
            print(f"  - {line}")
        return 3

    invalid = []
    for name, path, old, new, _node in MUTATIONS:
        text = path.read_text().replace(old, new, 1)
        try:
            json.loads(text) if path.suffix == ".json" else compile(text, str(path), "exec")
        except (SyntaxError, ValueError) as error:
            invalid.append(f"{name}: {type(error).__name__}: {error}")
    if invalid:
        # A mutant that will not parse fails every test in the file, so the runner's exit
        # code says CAUGHT while proving nothing about any test.
        print("MUTANTS THAT DO NOT PARSE — each would score as CAUGHT for the wrong reason:")
        for line in invalid:
            print(f"  - {line}")
        return 3
    print(f"all {len(MUTATIONS)} mutants parse", flush=True)

    unmatched = preflight()
    if unmatched:
        print("SELECTORS THAT MATCH NO TEST — every one would score as CAUGHT:")
        for node in unmatched:
            print(f"  - {node}")
        return 3
    print(f"preflight: all {len({n for *_r, n in MUTATIONS})} selectors resolve", flush=True)

    baseline = run("test_")
    if baseline.returncode != 0:
        print("BASELINE IS NOT GREEN — mutation results would be meaningless")
        print(baseline.stdout[-3000:])
        return 2

    survivors = []
    for name, path, old, new, node in MUTATIONS:
        with mutated(path, old, new):
            try:
                result = run(node)
                caught = result.returncode != 0
                collected = "no tests ran" not in result.stdout
            except subprocess.TimeoutExpired:
                caught, collected = False, True
        status = "CAUGHT " if (caught and collected) else "SURVIVED"
        print(f"{status}  {name}  ->  {node}", flush=True)
        if not (caught and collected):
            survivors.append(name)

    after = run("test_")
    if after.returncode != 0:
        print("RESTORE FAILED — tree is not back to green")
        print(after.stdout[-3000:])
        return 2
    print("\nrestored clean", flush=True)
    if survivors:
        print(f"SURVIVING DEFECTS: {len(survivors)}")
        for name in survivors:
            print(f"  - {name}")
        return 1
    print(f"ALL {len(MUTATIONS)} SEEDED DEFECTS CAUGHT")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
