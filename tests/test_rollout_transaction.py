"""Rollout reversibility for every path the installer touches outside the runtime.

`scripts/install-health-runtime` mutates six `~/.local/bin` symlinks, three hook
entrypoints, and the directories holding them. The runtime-tree rollback cannot
restore any of them, so these tests hold the transaction to a stricter contract:
after any injected failure - and after an explicit receipt rollback - the whole
target snapshot must be byte-, symlink-, and mode-identical to its pre-apply
state, and every target that was absent before must be absent again.

Every path used here is under a pytest `tmp_path`. Nothing reads or writes live
`~/.claude`, `~/.codex`, `~/.hermes`, `~/.local/bin`, or `~/.agent-completion`
state, and no test invokes launchctl.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
TRANSACTION = ROOT / "scripts/rollout-transaction.py"
INSTALLER = ROOT / "scripts/install-health-runtime"
COMMAND_SCRIPTS = (
    "aside-route",
    "aside-raw",
    "aside-verified",
    "hermes-route",
    "hermes-raw",
    "hermes-verified",
)
COMMAND_LINKS = (
    (".local/bin/aside", "aside-route"),
    (".local/bin/aside-raw", "aside-raw"),
    (".local/bin/aside-verified", "aside-verified"),
    (".local/bin/hermes", "hermes-route"),
    (".local/bin/hermes-raw", "hermes-raw"),
    (".local/bin/hermes-verified", "hermes-verified"),
)
HOOK_TARGETS = (
    (".codex/hooks/agent_completion_hook.py", "codex-completion-hook.py"),
    (".claude/hooks/agent-completion-hook.py", "claude-completion-hook.py"),
    (".hermes/agent-hooks/completion-kernel.py", "hermes-completion-hook.py"),
)
WITNESS = "Library/LaunchAgents/com.drew.agent-completion-health.plist"
RUNTIME_IMPORT = 'COMPLETION_SRC = HOME / ".agent-completion" / "runtime" / "src"\n'


def load_transaction():
    spec = importlib.util.spec_from_file_location("rollout_transaction", TRANSACTION)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    # Dataclass field resolution looks the defining module up in sys.modules.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def run_transaction(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(TRANSACTION), *arguments], text=True, capture_output=True
    )


def snapshot(root: Path) -> dict[str, tuple[str, int, str | None]]:
    """Byte, symlink, and mode state of every path under ``root``."""
    state: dict[str, tuple[str, int, str | None]] = {}
    for current, directories, files in os.walk(root, followlinks=False):
        base = Path(current)
        for name in directories + files:
            path = base / name
            info = path.lstat()
            mode = stat.S_IMODE(info.st_mode)
            key = path.relative_to(root).as_posix()
            if stat.S_ISLNK(info.st_mode):
                state[key] = ("symlink", mode, os.readlink(path))
            elif stat.S_ISDIR(info.st_mode):
                state[key] = ("directory", mode, None)
            else:
                state[key] = (
                    "file",
                    mode,
                    hashlib.sha256(path.read_bytes()).hexdigest(),
                )
    return state


def build_tree(path: Path, marker: str) -> Path:
    """A runtime tree carrying the command scripts and hook sources."""
    (path / "scripts").mkdir(parents=True)
    (path / "runtime").mkdir(parents=True)
    (path / "marker").write_text(marker, encoding="utf-8")
    for name in COMMAND_SCRIPTS:
        script = path / "scripts" / name
        script.write_text(f"#!/bin/sh\n# {marker} {name}\n", encoding="utf-8")
        script.chmod(0o700)
    for _, name in HOOK_TARGETS:
        source = path / "runtime" / name
        source.write_text(f"# {marker} {name}\n", encoding="utf-8")
        source.chmod(0o600)
    return path


def build_fixture(tmp_path: Path, *, populated: bool) -> tuple[Path, Path, Path, Path]:
    """A fake home plus a staged tree; ``populated`` pre-creates every target."""
    home = tmp_path / "home"
    home.mkdir()
    target = home / ".agent-completion/runtime"
    build_tree(target, "deployed-v1")
    staging = build_tree(tmp_path / "staging", "staged-v2")
    backups = tmp_path / "backups"
    if populated:
        build_tree(home / ".agent-completion/runtime.previous", "deployed-v0")
        (home / ".local/bin").mkdir(parents=True)
        for relative, _ in COMMAND_LINKS:
            (home / relative).symlink_to(home / ".vendor" / Path(relative).name)
        for relative, _ in HOOK_TARGETS:
            path = home / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"# operator-owned {relative}\n", encoding="utf-8")
            path.chmod(0o755)
        witness = home / WITNESS
        witness.parent.mkdir(parents=True)
        witness.write_text("<plist version=\"1.0\"/>\n", encoding="utf-8")
        witness.chmod(0o600)
    return home, target, staging, backups


def plan(
    home: Path,
    target: Path,
    staging: Path,
    backups: Path,
    *,
    scope: str | None = None,
) -> dict:
    scope_arguments = ["--scope", scope] if scope else []
    result = run_transaction(
        "--plan",
        "--home",
        str(home),
        "--target-root",
        str(target),
        "--staging",
        str(staging),
        "--backup-root",
        str(backups),
        *scope_arguments,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def apply(
    home: Path,
    target: Path,
    staging: Path,
    backups: Path,
    plan_hash: str,
    *extra: str,
    scope: str | None = None,
) -> subprocess.CompletedProcess[str]:
    scope_arguments = ["--scope", scope] if scope else []
    return run_transaction(
        "--apply",
        "--plan-hash",
        plan_hash,
        "--home",
        str(home),
        "--target-root",
        str(target),
        "--staging",
        str(staging),
        "--backup-root",
        str(backups),
        *scope_arguments,
        *extra,
    )


def receipt_path(backups: Path) -> Path:
    roots = sorted(path for path in backups.iterdir() if path.is_dir())
    assert roots, "the apply did not create a backup root"
    return roots[-1] / "manifest.json"


def link_identities(home: Path) -> dict[str, str]:
    return {
        relative: os.readlink(home / relative)
        for relative, _ in COMMAND_LINKS
    }


def test_runtime_only_plan_uses_six_hashed_link_witnesses_and_no_link_writes(tmp_path):
    home, target, staging, backups = build_fixture(tmp_path, populated=True)

    report = plan(home, target, staging, backups, scope="runtime-only")

    assert report["scope"] == "runtime-only"
    assert not any(item["stage_id"].startswith("command-link-") for item in report["inventory"])
    assert not any(item["stage_id"].startswith("commands-dir-") for item in report["inventory"])
    link_witnesses = [
        item for item in report["inventory"] if item["stage_id"].startswith("link-witness-")
    ]
    assert len(link_witnesses) == len(COMMAND_LINKS)
    assert {item["path"] for item in link_witnesses} == {
        str(home / relative) for relative, _ in COMMAND_LINKS
    }
    for witness in link_witnesses:
        assert witness["kind"] == "witness"
        assert witness["mutates"] is False
        assert witness["before"] == witness["after"]
        assert set(witness["before"]) == {"kind", "sha256"}
        assert witness["before"]["kind"] == "identity"
        assert len(witness["before"]["sha256"]) == 64


def test_runtime_only_stale_link_witness_refuses_before_any_deployment_mutation(tmp_path):
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    module = load_transaction()
    built = module.build_plan(home, target, staging, scope="runtime-only")
    changed = home / ".local/bin/hermes"
    changed.unlink()
    changed.symlink_to(home / ".vendor/replaced-hermes")
    before_apply = snapshot(home)

    with pytest.raises(module.RolloutError) as raised:
        module.run_apply(built, backups, None)

    assert raised.value.code == "witness_drifted"
    assert snapshot(home) == before_apply
    assert staging.is_dir()


def test_runtime_only_apply_verify_and_rollback_preserve_links_and_restore_exact_state(tmp_path):
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    before = snapshot(home)
    links_before = link_identities(home)
    report = plan(home, target, staging, backups, scope="runtime-only")

    result = apply(
        home,
        target,
        staging,
        backups,
        report["plan_hash"],
        scope="runtime-only",
    )
    assert result.returncode == 0, result.stderr
    assert link_identities(home) == links_before
    assert (target / "marker").read_text(encoding="utf-8") == "staged-v2"
    for relative, source_name in HOOK_TARGETS:
        assert (home / relative).read_bytes() == (target / "runtime" / source_name).read_bytes()

    receipt = receipt_path(backups)
    verify = run_transaction("--verify", "--receipt", str(receipt))
    assert verify.returncode == 0, verify.stderr
    verified = json.loads(verify.stdout)
    assert verified["status"] == "pass"

    rollback = run_transaction("--rollback", "--receipt", str(receipt))
    assert rollback.returncode == 0, rollback.stderr
    assert snapshot(home) == before


def test_runtime_only_injected_failure_restores_runtime_hooks_and_links_exactly(tmp_path):
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    before = snapshot(home)
    report = plan(home, target, staging, backups, scope="runtime-only")

    result = apply(
        home,
        target,
        staging,
        backups,
        report["plan_hash"],
        "--_fail-after-writes",
        "4",
        scope="runtime-only",
    )

    assert result.returncode == 2
    error = json.loads(result.stderr)
    assert error["error_code"] == "apply_failed_rolled_back"
    assert snapshot(home) == before


def test_plan_declares_the_exact_target_inventory_without_mutating_anything(tmp_path):
    home, target, staging, backups = build_fixture(tmp_path, populated=False)
    before = snapshot(home)

    report = plan(home, target, staging, backups)

    assert report["mutated"] is False
    assert snapshot(home) == before
    assert not backups.exists()

    declared = {item["path"] for item in report["inventory"]}
    expected = {
        str(home / ".agent-completion/runtime.previous"),
        str(target),
        *(str(home / relative) for relative, _ in COMMAND_LINKS),
        *(str(home / relative) for relative, _ in HOOK_TARGETS),
        str(home / ".local"),
        str(home / ".local/bin"),
        str(home / ".codex"),
        str(home / ".codex/hooks"),
        str(home / ".claude"),
        str(home / ".claude/hooks"),
        str(home / ".hermes"),
        str(home / ".hermes/agent-hooks"),
        str(home / WITNESS),
    }
    assert declared == expected

    absent = {item["path"] for item in report["inventory"] if item["absent_before"]}
    assert str(home / ".claude/hooks") in absent
    assert str(home / ".hermes/agent-hooks") in absent
    assert str(home / ".local/bin") in absent
    assert all(str(home / relative) in absent for relative, _ in HOOK_TARGETS)

    witness = next(item for item in report["inventory"] if item["kind"] == "witness")
    assert witness["path"] == str(home / WITNESS)
    assert witness["mutates"] is False
    assert report["owned_roots"] == [str(home / ".agent-completion")]


def test_apply_records_before_hash_mode_symlink_and_absence_then_reads_back(tmp_path):
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    claude_hook = home / ".claude/hooks/agent-completion-hook.py"
    original = claude_hook.read_bytes()

    report = plan(home, target, staging, backups)
    result = apply(home, target, staging, backups, report["plan_hash"])
    assert result.returncode == 0, result.stderr

    receipt = receipt_path(backups)
    assert stat.S_IMODE(receipt.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(backups.stat().st_mode) == 0o700
    manifest = json.loads(receipt.read_text(encoding="utf-8"))
    assert manifest["status"] == "applied"

    records = {item["path"]: item for item in manifest["inventory"]}
    hook_record = records[str(claude_hook)]
    assert hook_record["before"]["sha256"] == hashlib.sha256(original).hexdigest()
    assert hook_record["before"]["mode"] == 0o755
    assert hook_record["absent_before"] is False
    backup = receipt.parent / hook_record["backup"]
    assert backup.read_bytes() == original

    link_record = records[str(home / ".local/bin/hermes")]
    assert link_record["before"]["kind"] == "symlink"
    assert link_record["before"]["target"] == str(home / ".vendor/hermes")
    assert link_record["after"]["target"] == str(target / "scripts/hermes-route")

    # Live state now matches the intended after-state exactly.
    assert os.readlink(home / ".local/bin/hermes") == str(target / "scripts/hermes-route")
    assert claude_hook.read_bytes() == (target / "runtime/claude-completion-hook.py").read_bytes()
    assert stat.S_IMODE(claude_hook.stat().st_mode) == 0o700
    assert (target / "marker").read_text(encoding="utf-8") == "staged-v2"
    assert (
        home / ".agent-completion/runtime.previous/marker"
    ).read_text(encoding="utf-8") == "deployed-v1"
    # The prior rollback tree is archived rather than destroyed.
    assert (
        receipt.parent / "originals/runtime.previous/marker"
    ).read_text(encoding="utf-8") == "deployed-v0"

    verify = run_transaction("--verify", "--receipt", str(receipt))
    assert verify.returncode == 0, verify.stdout + verify.stderr
    assert json.loads(verify.stdout)["status"] == "pass"


def test_verify_accepts_legacy_schema_v1_unhashed_witness_receipt(tmp_path):
    module = load_transaction()
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    report = plan(home, target, staging, backups)
    assert apply(home, target, staging, backups, report["plan_hash"]).returncode == 0
    receipt = receipt_path(backups)
    manifest = json.loads(receipt.read_text(encoding="utf-8"))
    witness = manifest["witnesses"][0]
    legacy_state = module.path_state(Path(witness["path"]), deep=False)
    witness["before"] = legacy_state
    witness["after"] = legacy_state
    manifest.pop("scope")
    receipt.write_text(json.dumps(manifest), encoding="utf-8")

    verify = run_transaction("--verify", "--receipt", str(receipt))

    assert verify.returncode == 0, verify.stdout + verify.stderr
    assert json.loads(verify.stdout)["scope"] == "full"


def test_verify_rejects_malformed_hashed_witness_and_scope_tampering(tmp_path):
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    report = plan(home, target, staging, backups)
    assert apply(home, target, staging, backups, report["plan_hash"]).returncode == 0
    receipt = receipt_path(backups)
    original = json.loads(receipt.read_text(encoding="utf-8"))

    malformed = json.loads(json.dumps(original))
    malformed["witnesses"][0]["before"] = {"kind": "identity", "sha256": "invalid"}
    malformed["witnesses"][0]["after"] = malformed["witnesses"][0]["before"]
    receipt.write_text(json.dumps(malformed), encoding="utf-8")
    rejected = run_transaction("--verify", "--receipt", str(receipt))
    assert rejected.returncode == 2
    assert json.loads(rejected.stderr)["error_code"] == "receipt_unreadable"

    changed_scope = json.loads(json.dumps(original))
    changed_scope["scope"] = "runtime-only"
    receipt.write_text(json.dumps(changed_scope), encoding="utf-8")
    rejected = run_transaction("--verify", "--receipt", str(receipt))
    assert rejected.returncode == 2
    assert json.loads(rejected.stderr)["error_code"] == "receipt_unreadable"


def test_stale_plan_is_refused_after_a_target_changes(tmp_path):
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    report = plan(home, target, staging, backups)

    # A concurrent session rewrites the Claude hook between plan and apply.
    (home / ".claude/hooks/agent-completion-hook.py").write_text("# edited\n", encoding="utf-8")
    before = snapshot(home)

    result = apply(home, target, staging, backups, report["plan_hash"])
    assert result.returncode == 2
    assert json.loads(result.stderr)["error_code"] == "stale_plan"
    assert snapshot(home) == before
    assert not backups.exists()


def test_apply_refuses_a_target_that_drifts_between_capture_and_its_write(tmp_path):
    module = load_transaction()
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    before = snapshot(home)
    built = module.build_plan(home, target, staging)
    backup_root = module.create_backup_root(backups, built.plan_hash)
    transaction = module.Transaction(built, backup_root)
    transaction.capture()

    # The concurrent editor lands after the backup and before the hook write.
    claude_hook = home / ".claude/hooks/agent-completion-hook.py"
    claude_hook.write_text("# concurrent edit\n", encoding="utf-8")

    try:
        transaction.apply()
    except module.RolloutError as error:
        assert error.code == "target_drifted"
    else:  # pragma: no cover - the drift guard must fire
        raise AssertionError("a drifted target was overwritten")
    outcome = transaction.rollback(transaction.written)
    assert outcome["ok"] is True

    restored = snapshot(home)
    # Everything is back except the concurrent edit itself, which is never undone.
    assert restored.pop(".claude/hooks/agent-completion-hook.py")[2] == hashlib.sha256(
        b"# concurrent edit\n"
    ).hexdigest()
    reference = dict(before)
    reference.pop(".claude/hooks/agent-completion-hook.py")
    assert restored == reference


def test_failure_at_every_stage_restores_an_identical_snapshot(tmp_path):
    for populated in (False, True):
        probe = tmp_path / f"probe-{populated}"
        probe.mkdir()
        home, target, staging, backups = build_fixture(probe, populated=populated)
        report = plan(home, target, staging, backups)
        stages = [item["stage_id"] for item in report["inventory"] if item["mutates"]]
        assert stages, "the rollout must have mutating stages"

        for injected in range(len(stages) + 1):
            case = tmp_path / f"case-{populated}-{injected}"
            case.mkdir()
            home, target, staging, backups = build_fixture(case, populated=populated)
            before = snapshot(home)
            rendered = plan(home, target, staging, backups)
            result = apply(
                home,
                target,
                staging,
                backups,
                rendered["plan_hash"],
                "--_fail-after-writes",
                str(injected),
            )
            label = f"populated={populated} fail_after_writes={injected}"
            assert result.returncode == 2, f"{label}: {result.stdout} {result.stderr}"
            error = json.loads(result.stderr)
            assert error["error_code"] == "apply_failed_rolled_back", label
            assert snapshot(home) == before, label

            manifest = json.loads(receipt_path(backups).read_text(encoding="utf-8"))
            assert manifest["status"] == "rolled_back", label
            assert manifest["rollback"]["ok"] is True, label
            assert manifest["rollback"]["residual_directories"] == [], label
            assert manifest["failure_code"] == "injected_failure", label
            if not populated:
                # Absent-before targets are removed again, not left behind.
                assert not (home / ".claude").exists(), label
                assert not (home / ".hermes").exists(), label
                assert not (home / ".local").exists(), label


def test_rollback_restores_a_non_default_symlink_mode(tmp_path):
    """Mode identity for symlinks, which the default 0755 fixture cannot prove.

    `snapshot` records symlink modes, but a command symlink created with the
    default mode is restored with the same default even if the mode is never
    replayed. Only a link whose mode differs from the default makes
    `restore_symlink_mode` observable.
    """
    assert os.chmod in os.supports_follow_symlinks, (
        "this test requires lchmod; the runtime and CI platform is macOS"
    )
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    link = home / ".local/bin/hermes"
    os.chmod(link, 0o700, follow_symlinks=False)
    assert stat.S_IMODE(link.lstat().st_mode) == 0o700
    before = snapshot(home)
    assert before[".local/bin/hermes"][1] == 0o700

    report = plan(home, target, staging, backups)
    stages = [item["stage_id"] for item in report["inventory"] if item["mutates"]]
    # Fail immediately after this link has been relinked, so its rollback is the
    # first reversal performed.
    injected = stages.index("command-link-3") + 1
    result = apply(
        home,
        target,
        staging,
        backups,
        report["plan_hash"],
        "--_fail-after-writes",
        str(injected),
    )
    assert result.returncode == 2, result.stdout + result.stderr

    assert os.readlink(link) == str(home / ".vendor/hermes")
    assert stat.S_IMODE(link.lstat().st_mode) == 0o700
    assert snapshot(home) == before


def test_receipt_rolls_a_successful_rollout_back_without_the_installer(tmp_path):
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    before = snapshot(home)
    claude_hook = home / ".claude/hooks/agent-completion-hook.py"
    original = claude_hook.read_bytes()

    report = plan(home, target, staging, backups)
    result = apply(home, target, staging, backups, report["plan_hash"])
    assert result.returncode == 0, result.stderr
    assert snapshot(home) != before

    receipt = receipt_path(backups)
    manifest = json.loads(receipt.read_text(encoding="utf-8"))
    assert manifest["rollback_command"].endswith(f"--rollback --receipt {receipt}")

    rollback = run_transaction("--rollback", "--receipt", str(receipt))
    assert rollback.returncode == 0, rollback.stderr
    assert json.loads(rollback.stdout)["rollback"]["ok"] is True

    assert snapshot(home) == before
    assert claude_hook.read_bytes() == original
    assert stat.S_IMODE(claude_hook.stat().st_mode) == 0o755
    assert os.readlink(home / ".local/bin/hermes") == str(home / ".vendor/hermes")
    assert (target / "marker").read_text(encoding="utf-8") == "deployed-v1"
    assert (
        home / ".agent-completion/runtime.previous/marker"
    ).read_text(encoding="utf-8") == "deployed-v0"

    verify = run_transaction("--verify", "--receipt", str(receipt))
    assert verify.returncode == 0, verify.stdout + verify.stderr


def test_apply_mutates_nothing_outside_the_declared_inventory(tmp_path):
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    foreign = {
        home / ".claude/settings.json": '{"env":{}}\n',
        home / ".claude/hooks/other-session-hook.py": "# owned elsewhere\n",
        home / ".codex/config.toml": "model = 'x'\n",
        home / ".local/bin/codex": "#!/bin/sh\n",
    }
    for path, content in foreign.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    before = snapshot(home)

    report = plan(home, target, staging, backups)
    result = apply(home, target, staging, backups, report["plan_hash"])
    assert result.returncode == 0, result.stderr

    declared = {
        Path(item["path"]).relative_to(home).as_posix() for item in report["inventory"]
    }
    owned = Path(report["owned_roots"][0]).relative_to(home).as_posix()
    after = snapshot(home)
    changed = {
        key
        for key in set(before) | set(after)
        if before.get(key) != after.get(key)
    }
    outside = {
        key
        for key in changed
        if key not in declared and key != owned and not key.startswith(f"{owned}/")
    }
    assert outside == set()

    for path, content in foreign.items():
        assert path.read_text(encoding="utf-8") == content
    witness = home / WITNESS
    assert before[WITNESS] == after[WITNESS]
    assert witness.read_text(encoding="utf-8") == '<plist version="1.0"/>\n'


def test_rollback_preserves_a_concurrent_edit_made_after_the_apply(tmp_path):
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    claude_hook = home / ".claude/hooks/agent-completion-hook.py"
    original = claude_hook.read_bytes()

    report = plan(home, target, staging, backups)
    assert apply(home, target, staging, backups, report["plan_hash"]).returncode == 0
    receipt = receipt_path(backups)

    concurrent = b"# written by another session after the rollout\n"
    claude_hook.write_bytes(concurrent)

    rollback = run_transaction("--rollback", "--receipt", str(receipt))
    assert rollback.returncode == 0, rollback.stderr
    outcome = json.loads(rollback.stdout)["rollback"]
    assert outcome["ok"] is True
    assert claude_hook.read_bytes() == original
    preserved = [name for name in outcome["conflicts_preserved"] if "agent-completion-hook" in name]
    assert preserved, outcome
    assert (receipt.parent / preserved[0]).read_bytes() == concurrent


def test_a_blocked_rollback_refuses_before_it_mutates_anything(tmp_path):
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    report = plan(home, target, staging, backups)
    assert apply(home, target, staging, backups, report["plan_hash"]).returncode == 0
    receipt = receipt_path(backups)

    # A later install archives the tree this receipt would restore.
    shutil.rmtree(home / ".agent-completion/runtime.previous")
    applied = snapshot(home)

    rollback = run_transaction("--rollback", "--receipt", str(receipt))
    assert rollback.returncode == 3
    report = json.loads(rollback.stderr)
    assert report["error_code"] == "rollback_blocked"
    # Nothing was written, so the payload must not claim a mutation.
    assert report["mutated"] is False
    assert report["rollback"]["blocked"] == ["runtime-demote"]
    assert report["rollback"]["restored"] == []
    # The refusal must not consume the receipt it was protecting.
    assert json.loads(receipt.read_text(encoding="utf-8"))["status"] == "applied"

    # The hooks and symlinks are untouched: a rollback that cannot finish the
    # runtime swap must not half-revert the paths outside the runtime root.
    after = snapshot(home)
    assert {key: value for key, value in after.items() if not key.startswith(".agent-completion")} == {
        key: value for key, value in applied.items() if not key.startswith(".agent-completion")
    }


def test_an_out_of_order_rollback_stays_reversible_once_the_ordering_is_fixed(tmp_path):
    """Two installs, a refused rollback, then both reversed to the origin.

    The operator path is ordinary: try a rollback, get told no, fix the
    ordering, try again. A refusal that recorded itself in its own receipt made
    that second attempt impossible and left the first install irreversible.
    """
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    origin = snapshot(home)

    first = plan(home, target, staging, backups)
    assert apply(home, target, staging, backups, first["plan_hash"]).returncode == 0
    receipt_one = receipt_path(backups)

    later_staging = build_tree(tmp_path / "staging-v3", "staged-v3")
    second = plan(home, target, later_staging, backups)
    assert apply(home, target, later_staging, backups, second["plan_hash"]).returncode == 0
    receipt_two = receipt_path(backups)
    assert receipt_two != receipt_one
    installed = snapshot(home)

    # Out of order: refused, nothing mutated, receipt still applicable.
    blocked = run_transaction("--rollback", "--receipt", str(receipt_one))
    assert blocked.returncode == 3
    report = json.loads(blocked.stderr)
    assert report["error_code"] == "rollback_blocked"
    assert report["mutated"] is False
    assert report["rollback"]["blocked"] == ["runtime-demote"]
    assert snapshot(home) == installed
    assert json.loads(receipt_one.read_text(encoding="utf-8"))["status"] == "applied"

    # Fix the ordering; both roll back and the home returns to its origin.
    assert run_transaction("--rollback", "--receipt", str(receipt_two)).returncode == 0
    retried = run_transaction("--rollback", "--receipt", str(receipt_one))
    assert retried.returncode == 0, retried.stderr
    assert json.loads(retried.stdout)["rollback"]["ok"] is True
    assert snapshot(home) == origin


def test_a_directory_the_rollout_created_is_retained_when_foreign_content_appears(tmp_path):
    module = load_transaction()
    home, target, staging, backups = build_fixture(tmp_path, populated=False)
    built = module.build_plan(home, target, staging)
    backup_root = module.create_backup_root(backups, built.plan_hash)
    transaction = module.Transaction(built, backup_root)
    transaction.capture()
    transaction.apply()

    (home / ".hermes/agent-hooks/vendor-owned.py").write_text("# vendor\n", encoding="utf-8")
    outcome = transaction.rollback(transaction.written)

    assert outcome["ok"] is False
    assert str(home / ".hermes/agent-hooks") in outcome["residual_directories"]
    assert (home / ".hermes/agent-hooks/vendor-owned.py").is_file()
    assert not (home / ".claude").exists()


def test_failure_injection_is_refused_for_the_account_home(tmp_path):
    module = load_transaction()
    home, target, staging, _ = build_fixture(tmp_path, populated=False)
    arguments = [
        "--apply",
        "--plan-hash",
        "0" * 64,
        "--home",
        str(home),
        "--target-root",
        str(target),
        "--staging",
        str(staging),
        "--_fail-after-writes",
        "1",
    ]
    parsed = module.parser().parse_args(arguments)

    module.account_home = lambda: home.parent
    try:
        module.resolve_inputs(parsed)
    except module.RolloutError as error:
        assert error.code == "failure_injection_forbidden"
    else:  # pragma: no cover - the guard must fire
        raise AssertionError("failure injection was permitted inside the account home")


def test_installer_emits_a_receipt_that_restores_a_foreign_claude_hook(tmp_path):
    home = tmp_path / "home"
    target = home / ".agent-completion/runtime"
    target.mkdir(parents=True)
    (target / "prior-release-marker").write_text("deployed", encoding="utf-8")
    previous = home / ".agent-completion/runtime.previous"
    previous.mkdir(parents=True)
    (previous / "older-release-marker").write_text("older", encoding="utf-8")

    hooks = home / ".codex/hooks"
    hooks.mkdir(parents=True)
    for kind in ("prompt", "stop"):
        (hooks / f"tool_route_{kind}.py").write_text(
            RUNTIME_IMPORT
            + f"# completion_{kind}_configuration\n# AGENT_COMPLETION_ACTIVATION_ID\n",
            encoding="utf-8",
        )
    claude_hook = home / ".claude/hooks/agent-completion-hook.py"
    claude_hook.parent.mkdir(parents=True)
    foreign = b"# edited by a concurrent Claude session\n"
    claude_hook.write_bytes(foreign)
    claude_hook.chmod(0o644)

    environment = {
        **os.environ,
        "HOME": str(home),
        "AGENT_COMPLETION_HEALTH_RUNTIME": str(target),
    }
    result = subprocess.run(
        [str(INSTALLER)], env=environment, text=True, capture_output=True
    )
    assert result.returncode == 0, result.stderr

    lines = result.stdout.splitlines()
    assert lines[-1] == str(target)
    receipt = Path(lines[-2])
    assert receipt.name == "manifest.json"
    manifest = json.loads(receipt.read_text(encoding="utf-8"))
    assert manifest["status"] == "applied"
    assert manifest["readback_verified"] > 0

    # The installer replaced the concurrently edited hook, and the prior
    # rollback tree survived instead of being deleted.
    assert claude_hook.read_bytes() != foreign
    assert (
        receipt.parent / "originals/runtime.previous/older-release-marker"
    ).read_text(encoding="utf-8") == "older"
    assert (previous / "prior-release-marker").read_text(encoding="utf-8") == "deployed"

    check = subprocess.run(
        [str(INSTALLER), "--check"], env=environment, text=True, capture_output=True
    )
    assert check.returncode == 0, check.stdout + check.stderr

    rollback = subprocess.run(
        [sys.executable, str(TRANSACTION), "--rollback", "--receipt", str(receipt)],
        text=True,
        capture_output=True,
    )
    assert rollback.returncode == 0, rollback.stderr
    assert claude_hook.read_bytes() == foreign
    assert stat.S_IMODE(claude_hook.stat().st_mode) == 0o644
    assert (target / "prior-release-marker").read_text(encoding="utf-8") == "deployed"
    assert (previous / "older-release-marker").read_text(encoding="utf-8") == "older"
    assert not (home / ".hermes").exists()


# --------------------------------------------------------------------------
# Ownership: recorded, restored, and never silently discarded
# --------------------------------------------------------------------------

ALTERNATE_GIDS = tuple(gid for gid in os.getgroups() if gid != os.getgid())


def ownership(root: Path) -> dict[str, tuple[int, int]]:
    """uid/gid of every path under ``root``, following no symlink."""
    state: dict[str, tuple[int, int]] = {}
    for current, directories, files in os.walk(root, followlinks=False):
        base = Path(current)
        for name in directories + files:
            info = (base / name).lstat()
            state[str((base / name).relative_to(root))] = (info.st_uid, info.st_gid)
    return state


def test_rollback_restores_a_non_default_group_on_a_file_and_a_symlink(tmp_path):
    """Ownership is part of the restored state, not merely recorded.

    The manifest always carried before.uid/gid, but rollback never replayed
    them: a hook whose group differed came back at the directory default with
    bytes and mode identical, so the loss was invisible to every other check.
    """
    assert ALTERNATE_GIDS, "this test requires the account to belong to more than one group"
    alternate = ALTERNATE_GIDS[0]
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    hook = home / ".claude/hooks/agent-completion-hook.py"
    link = home / ".local/bin/hermes"
    os.chown(hook, -1, alternate)
    os.chown(link, -1, alternate, follow_symlinks=False)
    assert hook.lstat().st_gid == alternate
    assert link.lstat().st_gid == alternate
    before, before_owners = snapshot(home), ownership(home)

    report = plan(home, target, staging, backups)
    assert apply(home, target, staging, backups, report["plan_hash"]).returncode == 0
    receipt = receipt_path(backups)

    rollback = run_transaction("--rollback", "--receipt", str(receipt))
    assert rollback.returncode == 0, rollback.stderr
    outcome = json.loads(rollback.stdout)["rollback"]
    assert outcome["ok"] is True
    assert outcome["ownership_unrestored"] == []
    assert hook.lstat().st_gid == alternate
    assert link.lstat().st_gid == alternate
    assert snapshot(home) == before
    assert ownership(home) == before_owners


def test_an_ownership_only_concurrent_change_is_preserved_not_discarded(tmp_path):
    """A concurrent edit that changes only uid/gid is still a concurrent edit.

    Conflict detection used to compare against the predicted ``after``, which
    carries no ownership, so this change looked exactly like the value the
    rollout itself had written and was overwritten in silence.
    """
    assert ALTERNATE_GIDS, "this test requires the account to belong to more than one group"
    alternate = ALTERNATE_GIDS[0]
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    hook = home / ".claude/hooks/agent-completion-hook.py"

    report = plan(home, target, staging, backups)
    assert apply(home, target, staging, backups, report["plan_hash"]).returncode == 0
    receipt = receipt_path(backups)

    applied_bytes = hook.read_bytes()
    applied_mode = stat.S_IMODE(hook.lstat().st_mode)
    # Bytes and mode untouched; only the group moves.
    os.chown(hook, -1, alternate)
    assert hook.read_bytes() == applied_bytes
    assert stat.S_IMODE(hook.lstat().st_mode) == applied_mode

    rollback = run_transaction("--rollback", "--receipt", str(receipt))
    assert rollback.returncode == 0, rollback.stderr
    outcome = json.loads(rollback.stdout)["rollback"]
    preserved = [name for name in outcome["conflicts_preserved"] if "agent-completion-hook" in name]
    assert preserved, outcome
    assert (receipt.parent / preserved[0]).read_bytes() == applied_bytes


def test_a_rollback_that_cannot_restore_ownership_fails_closed(tmp_path):
    """Refusing to claim success is the whole contract.

    Restoring a *group* the user belongs to is unprivileged, but a different
    *uid* needs root, so this refusal is reachable on a real host. Content and
    mode are still restored - losing the bytes to save the gid would be worse -
    but the rollback must report the failure and exit non-zero.
    """
    transaction = load_transaction()
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    report = plan(home, target, staging, backups)
    assert apply(home, target, staging, backups, report["plan_hash"]).returncode == 0
    receipt = receipt_path(backups)

    manifest = json.loads(receipt.read_text(encoding="utf-8"))
    plan_object, written = transaction.manifest_plan(manifest)
    live = transaction.Transaction(plan_object, Path(manifest["backup_root"]))

    hook = str(home / ".claude/hooks/agent-completion-hook.py")
    original = transaction.chown_path

    def refuse_for_the_hook(path, owner, *, follow=True):
        if str(path).startswith(str(Path(hook).parent)):
            return False
        return original(path, owner, follow=follow)

    transaction.chown_path = refuse_for_the_hook
    try:
        result = live.rollback(written)
    finally:
        transaction.chown_path = original

    assert result["ok"] is False, result
    assert hook in result["ownership_unrestored"], result
    # Content and mode were still restored despite the refusal.
    assert Path(hook).read_text(encoding="utf-8") == f"# operator-owned {HOOK_TARGETS[1][0]}\n"
    assert stat.S_IMODE(Path(hook).lstat().st_mode) == 0o755


# --- crash, interrupt, and receipt-durability contracts ---------------------
#
# Every test below reproduces a defect that was found by executing the tool,
# not by reading it. Each one fails against the source immediately before its
# fix.


KILL_CHILD = """
import importlib.util, os, sys

spec = importlib.util.spec_from_file_location("rt", sys.argv[1])
module = importlib.util.module_from_spec(spec)
sys.modules["rt"] = module
spec.loader.exec_module(module)

target = sys.argv[2]
original = module.Transaction._apply_stage


def patched(self, stage):
    original(self, stage)
    if stage.stage_id == target:
        # Die in the exact window between the mutation and the record of it.
        os._exit(9)


module.Transaction._apply_stage = patched
raise SystemExit(module.main(sys.argv[3:]))
"""


def first_mutating_hook_stage(module, home: Path, target: Path, staging: Path) -> str:
    built = module.build_plan(home, target, staging)
    return next(stage.stage_id for stage in built.stages if stage.mutates and stage.kind == "hook")


def test_ctrl_c_mid_apply_reverses_every_write(tmp_path):
    """KeyboardInterrupt is a BaseException, so `except Exception` missed it.

    An operator pressing Ctrl-C during an install got a half-applied rollout
    and no automatic reversal at all.
    """
    module = load_transaction()
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    before = snapshot(home)
    victim = first_mutating_hook_stage(module, home, target, staging)

    built = module.build_plan(home, target, staging)
    original = module.Transaction._apply_stage

    def interrupt(self, stage):
        original(self, stage)
        if stage.stage_id == victim:
            raise KeyboardInterrupt("simulated Ctrl-C mid-apply")

    module.Transaction._apply_stage = interrupt
    try:
        with pytest.raises(KeyboardInterrupt):
            module.run_apply(built, backups, None)
    finally:
        module.Transaction._apply_stage = original

    assert snapshot(home) == before, "Ctrl-C left the rollout half applied"


def test_a_process_killed_after_a_write_is_still_reversible(tmp_path):
    """SIGKILL cannot run a handler, so the receipt has to carry the intent.

    Recording progress only *after* each write left a window: die inside it and
    the receipt never named the stage that was actually applied, so the
    rollback skipped it and `--rollback` refused the receipt outright.
    """
    module = load_transaction()
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    before = snapshot(home)
    victim = first_mutating_hook_stage(module, home, target, staging)
    report = plan(home, target, staging, backups)

    killed = subprocess.run(
        [
            sys.executable, "-c", KILL_CHILD, str(TRANSACTION), victim,
            "--apply", "--plan-hash", report["plan_hash"],
            "--home", str(home), "--target-root", str(target),
            "--staging", str(staging), "--backup-root", str(backups),
        ],
        text=True,
        capture_output=True,
    )
    assert killed.returncode == 9, killed.stderr

    receipt = receipt_path(backups)
    manifest = json.loads(receipt.read_text(encoding="utf-8"))
    assert manifest["status"] == "prepared"
    assert manifest["in_flight"] == victim, "the write-ahead intent was not durable"
    assert victim not in (manifest.get("written") or [])
    assert snapshot(home) != before, "the fixture did not actually mutate before the kill"

    recovered = run_transaction("--rollback", "--receipt", str(receipt))
    assert recovered.returncode == 0, recovered.stderr
    assert snapshot(home) == before, "a killed apply was not fully reversible"


def test_an_unwritable_backup_root_refuses_before_it_mutates_anything(tmp_path):
    """The false green: mutate first, then fail to record it.

    The rollback used to revert the targets and only afterwards discover it
    could not rewrite the receipt, leaving a durable record that still said
    `applied` over a half-reverted machine.
    """
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    report = plan(home, target, staging, backups)
    assert apply(home, target, staging, backups, report["plan_hash"]).returncode == 0
    receipt = receipt_path(backups)
    applied = snapshot(home)

    os.chmod(receipt.parent, 0o500)
    try:
        refused = run_transaction("--rollback", "--receipt", str(receipt))
    finally:
        os.chmod(receipt.parent, 0o700)

    assert refused.returncode == 3, refused.stderr
    detail = json.loads(refused.stderr)
    assert detail["error_code"] == "receipt_unwritable"
    assert detail["mutated"] is False
    assert "Traceback" not in refused.stderr
    assert snapshot(home) == applied, "a refused rollback mutated the system"
    assert json.loads(receipt.read_text(encoding="utf-8"))["status"] == "applied"

    # The receipt survived the refusal and still works.
    assert run_transaction("--rollback", "--receipt", str(receipt)).returncode == 0


def test_a_receipt_that_becomes_unwritable_mid_rollback_never_claims_applied(tmp_path):
    """The window after the writability probe and before the final record."""
    module = load_transaction()
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    report = plan(home, target, staging, backups)
    assert apply(home, target, staging, backups, report["plan_hash"]).returncode == 0
    receipt = receipt_path(backups)

    original = module.write_manifest
    calls: list[int] = []

    def fail_after_the_probe(backup_root, manifest):
        calls.append(1)
        if len(calls) > 1:
            raise OSError(28, "No space left on device")
        return original(backup_root, manifest)

    module.write_manifest = fail_after_the_probe
    try:
        with pytest.raises(module.RolloutError) as raised:
            module.run_rollback(receipt)
    finally:
        module.write_manifest = original

    assert raised.value.code == "receipt_write_failed"
    on_disk = json.loads(receipt.read_text(encoding="utf-8"))["status"]
    assert on_disk == "rolling_back", on_disk
    assert on_disk != "applied", "the receipt claimed an install that was just reversed"
    assert on_disk in module.ROLLBACK_ELIGIBLE_STATUSES, "the receipt was stranded"


def test_a_directory_already_removed_is_not_reported_as_residual(tmp_path):
    """ENOENT is the goal state, not foreign content.

    A fully correct rollback used to report failure, name paths that did not
    exist, and burn its own receipt to a status the docs call unretryable.
    """
    home, target, staging, backups = build_fixture(tmp_path, populated=False)
    before = snapshot(home)
    report = plan(home, target, staging, backups)
    assert apply(home, target, staging, backups, report["plan_hash"]).returncode == 0
    receipt = receipt_path(backups)

    shutil.rmtree(home / ".hermes")

    result = run_transaction("--rollback", "--receipt", str(receipt))
    assert result.returncode == 0, result.stderr
    record = json.loads(receipt.read_text(encoding="utf-8"))
    assert record["status"] == "rolled_back"
    assert record["rollback"]["ok"] is True
    assert record["rollback"]["residual_directories"] == []
    assert snapshot(home) == before


def test_an_unwritable_hook_parent_blocks_before_any_target_changes(tmp_path):
    """`os.access` was advisory; the preflight now performs the real create.

    Without this the rollback reverted most targets and then failed on the one
    hook whose parent it could not write, producing exactly the half-reverted
    state the docs promise cannot happen.
    """
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    before = snapshot(home)
    report = plan(home, target, staging, backups)
    assert apply(home, target, staging, backups, report["plan_hash"]).returncode == 0
    receipt = receipt_path(backups)
    applied = snapshot(home)

    hooks = home / ".claude/hooks"
    restore_mode = stat.S_IMODE(hooks.lstat().st_mode)
    os.chmod(hooks, 0o500)
    try:
        blocked = run_transaction("--rollback", "--receipt", str(receipt))
    finally:
        os.chmod(hooks, restore_mode)

    assert blocked.returncode == 3, blocked.stderr
    detail = json.loads(blocked.stderr)
    assert detail["error_code"] == "rollback_blocked"
    assert detail["mutated"] is False
    assert snapshot(home) == applied, "a blocked rollback mutated a target"
    assert json.loads(receipt.read_text(encoding="utf-8"))["status"] == "applied"

    healed = run_transaction("--rollback", "--receipt", str(receipt))
    assert healed.returncode == 0, healed.stderr
    assert snapshot(home) == before


def test_the_plan_digest_ignores_bytecode_the_installer_never_copies(tmp_path):
    """The deployed tree is imported, so the interpreter writes into it.

    `rsync_owned` excludes `__pycache__`; the digest did not, so a hook firing
    between plan and apply made the plan go stale and aborted the install.
    """
    module = load_transaction()
    tree = build_tree(tmp_path / "runtime", "deployed-v1")
    before = module.tree_digest(tree)

    # Inside a directory that already exists: creating a new one would change
    # the digest legitimately and prove nothing.
    existing = next(path for path in tree.iterdir() if path.is_dir())
    cache = existing / "__pycache__"
    cache.mkdir()
    (cache / "kernel.cpython-311.pyc").write_bytes(b"\x00compiled")
    (existing / "stray.pyc").write_bytes(b"\x00compiled")

    assert module.tree_digest(tree) == before, "the digest counted excluded bytecode"

    # rsync's `*.egg-info` glob matches directories too, so filtering only
    # files left a whole tree counted that the copy never carries.
    egg = existing / "agent_completion.egg-info"
    egg.mkdir()
    (egg / "PKG-INFO").write_text("Name: agent-completion\n", encoding="utf-8")
    assert module.tree_digest(tree) == before, "the digest counted an excluded directory"

    # A real source change is still visible.
    (existing / "kernel.py").write_text("# changed\n", encoding="utf-8")
    assert module.tree_digest(tree) != before


def test_a_concurrent_fifo_is_preserved_not_destroyed(tmp_path):
    """The kind chain had no `else`, so a non-regular file fell through it.

    Nothing was written to `conflicts/`, the object was destroyed by the
    restore, and the rollback reported success.
    """
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    report = plan(home, target, staging, backups)
    assert apply(home, target, staging, backups, report["plan_hash"]).returncode == 0
    receipt = receipt_path(backups)

    hook = home / ".claude/hooks/agent-completion-hook.py"
    hook.unlink()
    os.mkfifo(hook)

    result = run_transaction("--rollback", "--receipt", str(receipt))
    assert result.returncode == 0, result.stderr
    record = json.loads(receipt.read_text(encoding="utf-8"))
    preserved = record["rollback"]["conflicts_preserved"]
    assert preserved, "the concurrent object was destroyed without a trace"

    kept = Path(record["backup_root"]) / preserved[0]
    assert stat.S_ISFIFO(kept.lstat().st_mode), "the object was not preserved as itself"
    assert hook.read_text(encoding="utf-8") == f"# operator-owned {HOOK_TARGETS[1][0]}\n"


def test_a_conflict_that_cannot_be_moved_aside_is_not_overwritten(tmp_path):
    """Fail closed *before* the destructive restore.

    Recording the loss and carrying on would still destroy the object.
    """
    module = load_transaction()
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    report = plan(home, target, staging, backups)
    assert apply(home, target, staging, backups, report["plan_hash"]).returncode == 0
    receipt = receipt_path(backups)

    hook = home / ".claude/hooks/agent-completion-hook.py"
    hook.unlink()
    os.mkfifo(hook)

    manifest = json.loads(receipt.read_text(encoding="utf-8"))
    plan_object, written = module.manifest_plan(manifest)
    live = module.Transaction(plan_object, Path(manifest["backup_root"]))

    original = os.rename

    def refuse_the_conflict_move(source, destination, *args, **kwargs):
        if "conflicts" in str(destination):
            raise OSError(18, "Invalid cross-device link")
        return original(source, destination, *args, **kwargs)

    module.os.rename = refuse_the_conflict_move
    try:
        result = live.rollback(written)
    finally:
        module.os.rename = original

    assert result["ok"] is False, result
    assert str(hook) in result["conflicts_unpreserved"], result
    assert stat.S_ISFIFO(hook.lstat().st_mode), "the foreign object was overwritten anyway"


def test_a_preserved_empty_directory_is_named_in_the_report(tmp_path):
    """`conflicts_preserved` was a walk of `conflicts/` filtered by `not is_dir()`.

    An empty directory moved aside therefore matched nothing in the walk and
    was reported as `[]` - "we kept it but said we didn't", the same shape the
    kind chain already fixed for fifos and sockets.
    """
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    report = plan(home, target, staging, backups)
    assert apply(home, target, staging, backups, report["plan_hash"]).returncode == 0
    receipt = receipt_path(backups)

    hook = home / ".claude/hooks/agent-completion-hook.py"
    hook.unlink()
    hook.mkdir()

    result = run_transaction("--rollback", "--receipt", str(receipt))
    assert result.returncode == 0, result.stderr
    record = json.loads(receipt.read_text(encoding="utf-8"))
    preserved = record["rollback"]["conflicts_preserved"]
    assert preserved, "an empty directory was moved aside but reported as nothing kept"

    kept = Path(record["backup_root"]) / preserved[0]
    assert kept.is_dir(), "the report named something that is not the preserved object"
    assert hook.read_text(encoding="utf-8") == f"# operator-owned {HOOK_TARGETS[1][0]}\n"


def test_a_preserved_directory_names_the_object_not_its_payload(tmp_path):
    """For a non-empty directory the walk reported a *child* file.

    An operator reading the receipt was pointed at `.../hooks/<hook>/payload.txt`
    instead of the directory that was actually preserved.
    """
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    report = plan(home, target, staging, backups)
    assert apply(home, target, staging, backups, report["plan_hash"]).returncode == 0
    receipt = receipt_path(backups)

    hook = home / ".claude/hooks/agent-completion-hook.py"
    hook.unlink()
    hook.mkdir()
    (hook / "payload.txt").write_text("operator data\n", encoding="utf-8")

    result = run_transaction("--rollback", "--receipt", str(receipt))
    assert result.returncode == 0, result.stderr
    record = json.loads(receipt.read_text(encoding="utf-8"))
    preserved = record["rollback"]["conflicts_preserved"]
    assert len(preserved) == 1, f"expected the object itself, got {preserved}"
    assert not preserved[0].endswith("payload.txt"), "the report named the payload, not the object"

    kept = Path(record["backup_root"]) / preserved[0]
    assert kept.is_dir(), "the report named something that is not the preserved object"
    assert (kept / "payload.txt").read_text(encoding="utf-8") == "operator data\n"
    assert hook.read_text(encoding="utf-8") == f"# operator-owned {HOOK_TARGETS[1][0]}\n"


def test_an_unexpected_filesystem_error_reports_mutated_as_a_bool(tmp_path):
    """`mutated` is a bool in every other report and operators branch on it.

    This path emitted the string "unknown", which a strict schema check trips
    on and an `is False` test silently misreads. The value is conservative:
    the error escaped every stage-level handler, so a write cannot be ruled
    out and the report says so even when - as here - nothing was touched.
    """
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    report = plan(home, target, staging, backups)
    before = snapshot(home)

    locked = tmp_path / "locked"
    locked.mkdir()
    os.chmod(locked, 0o500)
    try:
        result = run_transaction(
            "--apply",
            "--plan-hash",
            report["plan_hash"],
            "--home",
            str(home),
            "--target-root",
            str(target),
            "--staging",
            str(staging),
            "--backup-root",
            str(locked / "refused"),
        )
    finally:
        os.chmod(locked, 0o700)

    assert result.returncode == 2, result.stderr
    detail = json.loads(result.stderr)
    assert detail["error_code"] == "filesystem_error"
    assert detail["mutated"] is True, "mutated must stay a bool, conservative when unknown"
    assert "Traceback" not in result.stderr
    assert snapshot(home) == before, "the refused apply reached a target"


def test_created_directories_are_private_even_under_a_permissive_umask(tmp_path):
    """`os.mkdir` was the only mode-unpinned write in the script.

    These directories hold 0o700 hooks that every agent session executes, and
    an unpinned `after` carried no mode, so `--verify` could not see it either.
    """
    home, target, staging, backups = build_fixture(tmp_path, populated=False)
    report = plan(home, target, staging, backups)
    previous = os.umask(0)
    try:
        assert apply(home, target, staging, backups, report["plan_hash"]).returncode == 0
    finally:
        os.umask(previous)

    created = [home / ".local", home / ".local/bin", home / ".claude", home / ".claude/hooks"]
    for directory in created:
        mode = stat.S_IMODE(directory.lstat().st_mode)
        assert mode == 0o700, f"{directory} is {oct(mode)} while holding executable hooks"

    receipt = receipt_path(backups)
    assert run_transaction("--verify", "--receipt", str(receipt)).returncode == 0

    # And the mode is now part of the contract `--verify` enforces.
    os.chmod(home / ".claude/hooks", 0o777)
    drifted = run_transaction("--verify", "--receipt", str(receipt))
    assert drifted.returncode == 1, "--verify accepted a world-writable hook directory"


def test_a_partial_rollback_resumes_from_its_receipt(tmp_path):
    """A partial rollback must be finishable, not repaired by hand.

    The operator's fix - a remount, freed space, a restored permission - is
    exactly what a retry should be able to use.
    """
    module = load_transaction()
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    before = snapshot(home)
    report = plan(home, target, staging, backups)
    assert apply(home, target, staging, backups, report["plan_hash"]).returncode == 0
    receipt = receipt_path(backups)

    hook = str(home / ".claude/hooks/agent-completion-hook.py")
    original = module.chown_path

    def refuse_for_the_hook(path, owner, *, follow=True):
        # `atomic_write` chowns its temp file, which lives in the same
        # directory under a different name.
        if str(path).startswith(str(Path(hook).parent)):
            return False
        return original(path, owner, follow=follow)

    module.chown_path = refuse_for_the_hook
    try:
        with pytest.raises(module.RolloutError):
            module.run_rollback(receipt)
    finally:
        module.chown_path = original

    partial = json.loads(receipt.read_text(encoding="utf-8"))
    assert partial["status"] == "rollback_failed"
    assert partial["status"] in module.ROLLBACK_ELIGIBLE_STATUSES, "the receipt was burned"
    outstanding = partial["written"]
    assert outstanding, "nothing was recorded as outstanding"
    assert all(
        stage["path"] == hook
        for stage in partial["inventory"]
        if stage["stage_id"] in outstanding
    ), "the retry list is not limited to the stage that failed"

    resumed = run_transaction("--rollback", "--receipt", str(receipt))
    assert resumed.returncode == 0, resumed.stderr
    record = json.loads(receipt.read_text(encoding="utf-8"))
    assert record["status"] == "rolled_back"
    assert record["rollback"]["restored"] == outstanding, "the retry re-mutated restored paths"
    assert snapshot(home) == before


def test_a_resumed_rollback_still_names_a_conflict_the_first_attempt_preserved(tmp_path):
    """`result` describes one attempt; the receipt must describe the rollback.

    A resume only reverts the outstanding stages, so the stage that moved a
    foreign object aside is not in its set and the retry preserves nothing
    new. Reporting only that attempt left the final receipt claiming nothing
    was kept while the object sat in `conflicts/` - the same defect this
    listing was rewritten to fix, reappearing at the resume boundary.
    """
    module = load_transaction()
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    report = plan(home, target, staging, backups)
    assert apply(home, target, staging, backups, report["plan_hash"]).returncode == 0
    receipt = receipt_path(backups)

    # The conflict is on the codex hook; the injected failure is on the claude
    # hook, so attempt 1 preserves the fifo and still ends partial.
    conflicted = home / HOOK_TARGETS[0][0]
    conflicted.unlink()
    os.mkfifo(conflicted)

    failing_parent = str((home / HOOK_TARGETS[1][0]).parent)
    original = module.chown_path

    def refuse_for_the_claude_hook(path, owner, *, follow=True):
        if str(path).startswith(failing_parent):
            return False
        return original(path, owner, follow=follow)

    module.chown_path = refuse_for_the_claude_hook
    try:
        with pytest.raises(module.RolloutError):
            module.run_rollback(receipt)
    finally:
        module.chown_path = original

    partial = json.loads(receipt.read_text(encoding="utf-8"))
    assert partial["status"] == "rollback_failed"
    first_pass = partial["rollback"]["conflicts_preserved"]
    assert first_pass, "the first attempt did not record the object it moved aside"
    assert not any(
        stage["path"] == str(conflicted)
        for stage in partial["inventory"]
        if stage["stage_id"] in partial["written"]
    ), "the retry set still contains the preserving stage, so this proves nothing"

    resumed = run_transaction("--rollback", "--receipt", str(receipt))
    assert resumed.returncode == 0, resumed.stderr
    record = json.loads(receipt.read_text(encoding="utf-8"))
    assert record["status"] == "rolled_back"

    preserved = record["rollback"]["conflicts_preserved"]
    assert set(first_pass) <= set(preserved), (
        f"the resume dropped what the first attempt preserved: {first_pass} -> {preserved}"
    )
    kept = Path(record["backup_root"]) / preserved[0]
    assert stat.S_ISFIFO(kept.lstat().st_mode), "the named object is not the preserved fifo"


@pytest.mark.parametrize(
    "prior",
    [
        None,
        ["not a mapping"],
        "not a mapping",
        {"conflicts_preserved": None},
        {"conflicts_preserved": "a string is iterable, which is the trap"},
        {"conflicts_preserved": 7},
        {"conflicts_preserved": [["nested"], 3, None]},
        {},
    ],
    ids=[
        "null",
        "list",
        "string",
        "entries-null",
        "entries-string",
        "entries-int",
        "entries-unhashable",
        "empty-mapping",
    ],
)
def test_a_corrupt_prior_rollback_record_cannot_break_the_carry_forward(tmp_path, prior):
    """The carry-forward reads a field of the receipt it is updating.

    By the time it runs the rollback has already happened, so raising here
    would leave the machine restored and the receipt never written - a raw
    traceback and exit 1, which is indistinguishable from `--verify`
    reporting drift. A string is the sharp case: it is iterable, so a set
    union over it silently merges single characters as if they were paths.
    """
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    before = snapshot(home)
    report = plan(home, target, staging, backups)
    assert apply(home, target, staging, backups, report["plan_hash"]).returncode == 0
    receipt = receipt_path(backups)

    manifest = json.loads(receipt.read_text(encoding="utf-8"))
    manifest["rollback"] = prior
    receipt.write_text(json.dumps(manifest), encoding="utf-8")

    result = run_transaction("--rollback", "--receipt", str(receipt))
    assert result.returncode == 0, result.stderr
    assert "Traceback" not in result.stderr

    record = json.loads(receipt.read_text(encoding="utf-8"))
    assert record["status"] == "rolled_back"
    preserved = record["rollback"]["conflicts_preserved"]
    assert isinstance(preserved, list)
    assert all(isinstance(entry, str) for entry in preserved), preserved
    assert preserved == [], "an unreadable prior record contributed entries"
    assert snapshot(home) == before


def rollout_cycle(tmp_path: Path, home: Path, target: Path, backups: Path, index: int) -> Path:
    """One full install+rollback, leaving a spent backup root behind."""
    staging = build_tree(tmp_path / f"staging-{index}", f"staged-v{index}")
    report = plan(home, target, staging, backups)
    assert apply(home, target, staging, backups, report["plan_hash"]).returncode == 0
    receipt = receipt_path(backups)
    assert run_transaction("--rollback", "--receipt", str(receipt)).returncode == 0
    return receipt


def test_backup_inventory_reports_capacity_without_deleting_anything(tmp_path):
    """Every install kept a full runtime copy forever, with no way to see it."""
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    rollout_cycle(tmp_path, home, target, backups, 1)
    rollout_cycle(tmp_path, home, target, backups, 2)
    roots_before = sorted(path.name for path in backups.iterdir() if path.is_dir())
    assert len(roots_before) == 2

    result = run_transaction("--backups", "--backup-root", str(backups))
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)

    assert report["status"] == "inventory"
    assert report["mutated"] is False
    assert report["removed"] == []
    assert report["total_bytes"] > 0
    assert sorted(path.name for path in backups.iterdir() if path.is_dir()) == roots_before


def test_prune_never_removes_a_receipt_that_is_still_rollback_eligible(tmp_path):
    """The one mistake this script cannot walk back is deleting a recovery path."""
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    rollout_cycle(tmp_path, home, target, backups, 1)

    # A second rollout left applied - still fully reversible.
    live_staging = build_tree(tmp_path / "staging-live", "staged-live")
    report = plan(home, target, live_staging, backups)
    assert apply(home, target, live_staging, backups, report["plan_hash"]).returncode == 0
    live_receipt = receipt_path(backups)
    assert json.loads(live_receipt.read_text(encoding="utf-8"))["status"] == "applied"

    pruned = run_transaction(
        "--backups", "--prune", "--keep", "0", "--backup-root", str(backups)
    )
    assert pruned.returncode == 0, pruned.stderr
    outcome = json.loads(pruned.stdout)

    assert str(live_receipt.parent) in outcome["protected"]
    assert str(live_receipt.parent) not in outcome["removed"]
    assert live_receipt.exists(), "a rollback-eligible receipt was deleted"
    # And it still works.
    assert run_transaction("--rollback", "--receipt", str(live_receipt)).returncode == 0


def test_prune_removes_only_spent_roots_and_honours_keep(tmp_path):
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    first = rollout_cycle(tmp_path, home, target, backups, 1)
    second = rollout_cycle(tmp_path, home, target, backups, 2)
    for receipt in (first, second):
        assert json.loads(receipt.read_text(encoding="utf-8"))["status"] == "rolled_back"

    kept = run_transaction("--backups", "--prune", "--backup-root", str(backups))
    assert kept.returncode == 0, kept.stderr
    outcome = json.loads(kept.stdout)
    assert outcome["removed"] == [str(first.parent)], outcome
    assert not first.parent.exists()
    assert second.parent.exists(), "--keep 1 did not retain the most recent spent root"

    everything = run_transaction(
        "--backups", "--prune", "--keep", "0", "--backup-root", str(backups)
    )
    assert json.loads(everything.stdout)["removed"] == [str(second.parent)]
    assert not second.parent.exists()


def test_an_unreadable_receipt_is_protected_rather_than_assumed_spent(tmp_path):
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    receipt = rollout_cycle(tmp_path, home, target, backups, 1)
    receipt.write_text("{not json", encoding="utf-8")

    result = run_transaction(
        "--backups", "--prune", "--keep", "0", "--backup-root", str(backups)
    )
    assert result.returncode == 0, result.stderr
    outcome = json.loads(result.stdout)
    assert str(receipt.parent) in outcome["protected"]
    assert outcome["removed"] == []
    assert receipt.parent.exists()


def test_an_unknown_receipt_status_is_never_assumed_spent(tmp_path):
    """Removable means "proven rolled_back", not "not on the protected list".

    A status this version does not know about - written by a newer tool, or by
    a future stage - must read as "cannot prove useless", never as garbage.
    """
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    receipt = rollout_cycle(tmp_path, home, target, backups, 1)
    record = json.loads(receipt.read_text(encoding="utf-8"))
    record["status"] = "quarantined_by_a_later_version"
    receipt.write_text(json.dumps(record), encoding="utf-8")

    result = run_transaction(
        "--backups", "--prune", "--keep", "0", "--backup-root", str(backups)
    )
    assert result.returncode == 0, result.stderr
    outcome = json.loads(result.stdout)
    assert outcome["removed"] == []
    assert str(receipt.parent) in outcome["protected"]
    assert receipt.parent.exists()


def test_a_receipt_from_another_schema_is_protected(tmp_path):
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    receipt = rollout_cycle(tmp_path, home, target, backups, 1)
    record = json.loads(receipt.read_text(encoding="utf-8"))
    record["schema_version"] = 99
    receipt.write_text(json.dumps(record), encoding="utf-8")

    outcome = json.loads(
        run_transaction(
            "--backups", "--prune", "--keep", "0", "--backup-root", str(backups)
        ).stdout
    )
    assert outcome["removed"] == []
    assert receipt.parent.exists()


def test_a_symlinked_backup_root_is_never_followed_or_deleted(tmp_path):
    """Following it would delete a tree that lives somewhere else entirely."""
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    rollout_cycle(tmp_path, home, target, backups, 1)

    outside = tmp_path / "somewhere-else"
    outside.mkdir()
    (outside / "precious.txt").write_text("do not delete\n", encoding="utf-8")
    (outside / "manifest.json").write_text(
        json.dumps({"schema_version": 1, "status": "rolled_back"}), encoding="utf-8"
    )
    (backups / "20990101T000000000000Z-deadbeefcafe").symlink_to(outside)

    result = run_transaction(
        "--backups", "--prune", "--keep", "0", "--backup-root", str(backups)
    )
    assert result.returncode == 0, result.stderr
    outcome = json.loads(result.stdout)
    assert str(backups / "20990101T000000000000Z-deadbeefcafe") not in outcome["removed"]
    assert (outside / "precious.txt").exists(), "a symlinked root was followed and deleted"
    assert outside.exists()


def test_a_status_that_drifts_after_the_inventory_fails_closed(tmp_path):
    """The window between reading the inventory and deleting from it."""
    module = load_transaction()
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    receipt = rollout_cycle(tmp_path, home, target, backups, 1)

    original = module.receipt_disposition
    calls: list[int] = []

    def drift_after_the_inventory(root):
        calls.append(1)
        # Call 1 is the inventory, call 2 the up-front validation of every
        # target. Drifting only from call 3 means nothing but the check
        # performed immediately before this root's own deletion can catch it -
        # which is the whole point of that check existing.
        if len(calls) > 2:
            return "applied", False
        return original(root)

    module.receipt_disposition = drift_after_the_inventory
    try:
        with pytest.raises(module.RolloutError) as raised:
            module.run_backups(backups, prune=True, keep=0)
    finally:
        module.receipt_disposition = original

    assert raised.value.code == "prune_target_drifted"
    assert raised.value.details["removed"] == []
    assert receipt.parent.exists(), "a drifted root was deleted anyway"


def test_a_symlinked_backup_base_is_refused_outright(tmp_path):
    """Its direct children are somebody else's tree."""
    real = tmp_path / "real-backups"
    real.mkdir()
    (real / "20990101T000000000000Z-deadbeefcafe").mkdir()
    link = tmp_path / "linked-backups"
    link.symlink_to(real)

    result = run_transaction("--backups", "--prune", "--backup-root", str(link))
    assert result.returncode == 2, result.stdout
    assert json.loads(result.stderr)["error_code"] == "backup_base_invalid"
    assert (real / "20990101T000000000000Z-deadbeefcafe").exists()


def test_a_negative_keep_is_refused(tmp_path):
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    receipt = rollout_cycle(tmp_path, home, target, backups, 1)

    result = run_transaction(
        "--backups", "--prune", "--keep", "-1", "--backup-root", str(backups)
    )
    assert result.returncode == 2, result.stdout
    assert json.loads(result.stderr)["error_code"] == "usage"
    assert receipt.parent.exists()


def test_prune_is_rejected_outside_backups_mode(tmp_path):
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    report = plan(home, target, staging, backups)
    assert apply(home, target, staging, backups, report["plan_hash"]).returncode == 0
    receipt = receipt_path(backups)

    result = run_transaction("--verify", "--prune", "--receipt", str(receipt))
    assert result.returncode == 2, result.stdout
    assert json.loads(result.stderr)["error_code"] == "usage"
    assert receipt.parent.exists()


def test_a_receipt_that_names_another_backup_root_is_not_spent(tmp_path):
    """A manifest moved into a root describes a rollback that happened elsewhere."""
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    receipt = rollout_cycle(tmp_path, home, target, backups, 1)
    record = json.loads(receipt.read_text(encoding="utf-8"))
    record["backup_root"] = str(backups / "some-other-root")
    receipt.write_text(json.dumps(record), encoding="utf-8")

    outcome = json.loads(
        run_transaction(
            "--backups", "--prune", "--keep", "0", "--backup-root", str(backups)
        ).stdout
    )
    assert outcome["removed"] == []
    assert str(receipt.parent) in outcome["protected"]
    assert receipt.parent.exists()


# --------------------------------------------------------------------------
# The plan hash must be a stable authorisation token.
#
# `install-health-runtime` stages into `.runtime.staging.$$`, so every stage's
# `source` carried the installer's PID. A reviewer who was quoted a hash from
# one invocation could never see it match the next one, which made "apply the
# exact plan you reviewed" unsatisfiable. These hold the hash to both halves of
# what that token has to do: identical intent must hash identically, and any
# change to content or destination must still move it.
# --------------------------------------------------------------------------


def stage_a_second_copy(tmp_path: Path, staging: Path, suffix: str) -> Path:
    """The same staged bytes at a different path, as a second run would produce."""
    twin = tmp_path / f"staging.{suffix}"
    shutil.copytree(staging, twin, symlinks=True)
    return twin


def test_two_invocations_staging_identical_bytes_agree_on_the_plan_hash(tmp_path):
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    twin = stage_a_second_copy(tmp_path, staging, "12345")

    first = plan(home, target, staging, backups)
    second = plan(home, target, twin, backups)

    assert first["plan_hash"] == second["plan_hash"]
    assert staging != twin


def test_the_hash_survives_a_staging_directory_named_for_a_different_pid(tmp_path):
    """The exact shape the installer produces: `.runtime.staging.<pid>`."""
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    hashes = set()
    for pid in (4242, 987654):
        pid_named = tmp_path / f".runtime.staging.{pid}"
        shutil.copytree(staging, pid_named, symlinks=True)
        hashes.add(plan(home, target, pid_named, backups)["plan_hash"])
    assert len(hashes) == 1


def test_a_plan_reviewed_from_one_staging_tree_applies_from_another(tmp_path):
    """The capability that was missing: review a hash, then apply it next run."""
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    reviewed = plan(home, target, staging, backups)["plan_hash"]
    shutil.rmtree(staging)                      # the reviewed run's staging is gone
    restaged = build_tree(tmp_path / ".runtime.staging.99999", "staged-v2")

    result = apply(home, target, restaged, backups, reviewed)

    assert result.returncode == 0, result.stderr
    assert (target / "marker").read_text(encoding="utf-8") == "staged-v2"


def test_a_changed_staged_byte_still_moves_the_plan_hash(tmp_path):
    """Dropping the prefix must not have made the hash blind to content.

    The edited file is deliberately NOT a hook source. A hook's bytes are bound
    twice — by `staging_digest` and by its own stage's `after.sha256` — so an
    edit there passes this test even with `staging_digest` removed from the hash
    entirely, which is how the first draft of it scored a surviving mutant.
    `marker` is covered by `staging_digest` and nothing else.
    """
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    before = plan(home, target, staging, backups)["plan_hash"]
    twin = stage_a_second_copy(tmp_path, staging, "edited")
    (twin / "marker").write_text("staged-v2-but-tampered", encoding="utf-8")

    assert plan(home, target, twin, backups)["plan_hash"] != before


def test_a_changed_hook_byte_moves_the_plan_hash_through_its_own_stage(tmp_path):
    """The second binding, asserted separately so neither can stand in for the other."""
    module = load_transaction()
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    def stage_of(built):
        return {s.stage_id: s.after.get("sha256") for s in built.stages}

    before = stage_of(module.build_plan(home, target, staging))
    (staging / "runtime/codex-completion-hook.py").write_text("# altered\n", encoding="utf-8")
    after = stage_of(module.build_plan(home, target, staging))

    changed = [k for k in before if before[k] != after[k]]
    assert len(changed) == 1, changed


def test_only_the_staged_tree_is_tokenised_and_every_other_source_survives(tmp_path):
    """The rewrite is surgical: one source changes, the rest are kept verbatim.

    Asserted on the function's output rather than through a hash comparison. A
    rewriter that tokenised every source would still produce a stable hash and
    still pass every stability test above, while quietly erasing which file each
    hook is written from.
    """
    module = load_transaction()
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    built = module.build_plan(home, target, staging)

    raw = {r["stage_id"]: r["source"] for r in built.inventory()}
    hashed = {r["stage_id"]: r["source"] for r in module.authorized_inventory(built)}
    tokenised = [k for k, v in hashed.items() if v == module.STAGING_TOKEN]

    assert tokenised == ["runtime-promote"], tokenised
    assert raw["runtime-promote"] == str(staging)
    kept = {k: v for k, v in raw.items() if k not in tokenised and v is not None}
    assert kept, "no other stage carries a source, so this proves nothing"
    assert all(hashed[k] == v for k, v in kept.items())
    assert all(str(target) in v for v in kept.values())


def test_a_plan_hash_that_was_not_reviewed_is_still_refused(tmp_path):
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    report = plan(home, target, staging, backups)
    before = snapshot(home)

    result = apply(home, target, staging, backups, "0" * 64)

    assert result.returncode != 0
    assert json.loads(result.stderr)["error_code"] == "stale_plan"
    assert snapshot(home) == before
    assert report["plan_hash"] != "0" * 64


def test_the_apply_refuses_a_hash_reviewed_against_different_staged_content(tmp_path):
    """The token is only as good as its refusal when the content moved."""
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    reviewed = plan(home, target, staging, backups)["plan_hash"]
    (staging / "runtime/codex-completion-hook.py").write_text("# swapped in\n", encoding="utf-8")
    before = snapshot(home)

    result = apply(home, target, staging, backups, reviewed)

    assert result.returncode != 0
    assert json.loads(result.stderr)["error_code"] == "stale_plan"
    assert snapshot(home) == before


def test_any_surviving_reference_to_the_staged_tree_fails_the_plan_closed(tmp_path):
    """The post-condition covers every field, not just the one being rewritten.

    `path` is seeded rather than `source`, because `source` is the field the
    rewriter handles; a guard that only watched its own output would prove
    nothing about the rest of the record.
    """
    module = load_transaction()
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    built = module.build_plan(home, target, staging)
    built.stages[0].path = str(staging / "smuggled")

    with pytest.raises(module.RolloutError) as error:
        module.authorized_inventory(built)
    assert "survived into the plan hash" in str(error.value)


def test_a_sibling_directory_sharing_a_prefix_is_not_mistaken_for_the_staged_tree(tmp_path):
    """`/tmp/s` must not read as a prefix of `/tmp/s2`; the check is path-aware."""
    module = load_transaction()
    assert module.mentions_path(str(tmp_path / "s2/file"), tmp_path / "s") is False
    assert module.mentions_path(str(tmp_path / "s/file"), tmp_path / "s") is True
    assert module.mentions_path({"a": [str(tmp_path / "s")]}, tmp_path / "s") is True


def test_no_hashed_inventory_entry_still_carries_the_staging_path(tmp_path):
    """A direct reading of the token, independent of any hash comparison."""
    module = load_transaction()
    home, target, staging, backups = build_fixture(tmp_path, populated=True)
    built = module.build_plan(home, target, staging)

    raw = {r["stage_id"]: r["source"] for r in built.inventory() if r["source"]}
    hashed = {r["stage_id"]: r["source"] for r in module.authorized_inventory(built)
              if r["source"]}
    from_staging = [k for k, v in raw.items() if v == str(staging) or str(staging) + "/" in v + "/"]

    assert from_staging, "no stage is fed from the staged tree, so this proves nothing"
    assert all(hashed[k].startswith(module.STAGING_TOKEN) for k in from_staging)
    assert not any(module.mentions_path(r, staging)
                   for r in module.authorized_inventory(built))
    # the manifest inventory still carries the real path the apply and rollback need
    assert any(str(staging) in v for v in built.inventory.__self__.inventory()[0].values()
               if isinstance(v, str)) or any(str(staging) in v for v in raw.values())
