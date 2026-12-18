#!/usr/bin/env python3
"""Mutation gate for the stable plan hash.

The plan hash is an authorisation token: a reviewer is quoted one, and the apply is
supposed to refuse anything else. Its two halves pull in opposite directions — the same
intent must hash the same way twice, and any change to content or destination must still
move it — so a fix for one half can silently destroy the other. Each mutation below is a
plausible way to do exactly that, paired with the one test that must go red for it.

Scoped to this change, not the whole transaction: a gate claiming coverage it was never
aimed at is the same lie in a larger font.

    python3 scripts/planhash_mutation_gate.py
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
TX = REPO / "scripts" / "rollout-transaction.py"
INFLIGHT = REPO / ".planhash-mutation-inflight.json"
TIMEOUT = 600

#: (name, file, anchor, replacement, the test that must fail)
MUTATIONS: list[tuple[str, Path, str, str, str]] = [
    # ------------------------------------------------- the fix itself, removed or weakened
    ("hash-goes-back-to-the-raw-inventory", TX,
     '                "inventory": authorized_inventory(plan),',
     '                "inventory": plan.inventory(),',
     "test_two_invocations_staging_identical_bytes_agree_on_the_plan_hash"),

    ("sources-are-never-rewritten", TX,
     '            record["source"] = without_staging_prefix(Path(source), plan.staging)',
     '            record["source"] = str(source)',
     "test_the_hash_survives_a_staging_directory_named_for_a_different_pid"),

    ("nothing-is-tokenised-at-all", TX,
     '    return STAGING_TOKEN if source == staging else str(source)\n\n\ndef mentions_path',
     '    return str(source)\n\n\ndef mentions_path',
     "test_two_invocations_staging_identical_bytes_agree_on_the_plan_hash"),

    # ------------------------------------- the other half: the token must still bind intent
    ("every-source-is-tokenised-not-just-the-staged-tree", TX,
     '    return STAGING_TOKEN if source == staging else str(source)',
     '    return STAGING_TOKEN',
     "test_only_the_staged_tree_is_tokenised_and_every_other_source_survives"),

    # Blanked at its SOURCE, not at the top-level key. That key is redundant with
    # `runtime-promote.after.digest` — the same value reaches the hash twice — so
    # mutating either one alone changes nothing observable and scores as a survivor
    # for being inert rather than for any test gap.
    ("staged-content-leaves-the-hash", TX,
     '    staging_state = path_state(staging)',
     '    staging_state = dict(path_state(staging), digest="")',
     "test_a_changed_staged_byte_still_moves_the_plan_hash"),

    ("the-apply-stops-requiring-the-reviewed-hash", TX,
     '            raise RolloutError("stale_plan", "the rollout plan changed since it was rendered")',
     '            pass',
     "test_a_plan_hash_that_was_not_reviewed_is_still_refused"),

    # ------------------------------------------------------------------ the post-condition
    ("a-leaked-staging-path-is-hashed-anyway", TX,
     '    if leaked:\n        raise RolloutError(\n'
     '            "plan_build_failed",\n'
     '            f"the staged tree survived into the plan hash for: {\', \'.join(leaked)}",\n'
     '        )\n',
     '',
     "test_any_surviving_reference_to_the_staged_tree_fails_the_plan_closed"),

    ("the-leak-check-only-watches-the-field-it-rewrote", TX,
     '    leaked = sorted(\n'
     '        str(record["stage_id"]) for record in records if mentions_path(record, plan.staging)\n'
     '    )',
     '    leaked = sorted(\n'
     '        str(record["stage_id"]) for record in records\n'
     '        if mentions_path(record.get("source"), plan.staging)\n'
     '    )',
     "test_any_surviving_reference_to_the_staged_tree_fails_the_plan_closed"),

    ("path-containment-degrades-to-a-substring", TX,
     '        return candidate == root or root in candidate.parents',
     '        return str(root) in value',
     "test_a_sibling_directory_sharing_a_prefix_is_not_mistaken_for_the_staged_tree"),

    ("nested-values-are-never-searched", TX,
     '    if isinstance(value, dict):\n'
     '        return any(mentions_path(item, root) for item in value.values())\n',
     '    if isinstance(value, dict):\n'
     '        return False\n',
     "test_a_sibling_directory_sharing_a_prefix_is_not_mistaken_for_the_staged_tree"),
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
    """A killed gate must not leave its mutant behind: `finally` skips on SIGTERM."""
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
        [sys.executable, "-m", "pytest", "-q", "-k", selector, "tests/test_rollout_transaction.py"],
        cwd=REPO, capture_output=True, text=True, timeout=TIMEOUT,
        env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
    )


def preflight() -> list[str]:
    """A selector matching no test scores every mutation against it as CAUGHT."""
    unmatched = []
    for selector in sorted({node for *_rest, node in MUTATIONS}):
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "--collect-only", "-q", "-k", selector,
             "tests/test_rollout_transaction.py"],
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

    ambiguous = [f"{name}: anchor matches {path.read_text().count(old)}x"
                 for name, path, old, _new, _node in MUTATIONS
                 if path.read_text().count(old) != 1]
    if ambiguous:
        print("ANCHORS THAT ARE NOT UNIQUE — these mutations cannot be trusted:")
        for line in ambiguous:
            print(f"  - {line}")
        return 3

    invalid = []
    for name, path, old, new, _node in MUTATIONS:
        text = path.read_text().replace(old, new, 1)
        try:
            compile(text, str(path), "exec")
        except SyntaxError as error:
            invalid.append(f"{name}: {type(error).__name__}: {error}")
    if invalid:
        print("MUTANTS THAT DO NOT PARSE — each would score as CAUGHT for the wrong reason:")
        for line in invalid:
            print(f"  - {line}")
        return 3
    print(f"all {len(MUTATIONS)} mutants parse", flush=True)

    unmatched = preflight()
    if unmatched:
        print("SELECTORS MATCHING NO TEST — the gate cannot score these:")
        for selector in unmatched:
            print(f"  - {selector}")
        return 3
    print(f"{len({n for *_r, n in MUTATIONS})} selectors preflighted", flush=True)

    survivors = []
    for index, (name, path, old, new, node) in enumerate(MUTATIONS, start=1):
        with mutated(path, old, new):
            try:
                result = run(node)
                caught = result.returncode != 0
            except subprocess.TimeoutExpired:
                caught = False
                result = None
        verdict = "CAUGHT  " if caught else "SURVIVED"
        print(f"  [{index:>2}/{len(MUTATIONS)}] {verdict} {name} -> {node}", flush=True)
        if not caught:
            survivors.append(name)

    clean = TX.read_text().count("authorized_inventory(plan)") == 1
    print(f"\nrestored {'clean' if clean else 'DIRTY — INSPECT THE TREE'}")
    if survivors:
        print(f"{len(survivors)} SURVIVOR(S) — each is a test defect:")
        for name in survivors:
            print(f"  - {name}")
        return 1
    print(f"ALL {len(MUTATIONS)} SEEDED DEFECTS CAUGHT")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
