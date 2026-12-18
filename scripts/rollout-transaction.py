#!/usr/bin/env python3
"""Transactional, reversible rollout of the deployed completion runtime.

`scripts/install-health-runtime` stages a runtime tree and then mutates paths
that live *outside* `~/.agent-completion`: the six `~/.local/bin` Aside/Hermes
command symlinks, the Codex/Claude/Hermes hook entrypoints, and the directories
holding them. The documented runtime rollback (`rm -rf runtime && mv
runtime.previous runtime`) restores only the runtime tree, so an overwritten
`~/.claude/hooks/agent-completion-hook.py` used to be unrecoverable - and that
file is edited by other live sessions.

This module owns every one of those mutations as one transaction:

* an exact pre-apply inventory of every path the rollout may touch, including
  absent-before targets and declared witnesses it must not touch;
* a `0700` backup root whose manifest records, per target, the before-hash,
  mode, ownership, symlink target, and an explicit absence marker;
* stale-plan refusal plus per-target drift refusal between capture and each
  write;
* atomic replacement (temporary file or symlink plus `rename`) everywhere;
* automatic reverse-order rollback on any failure;
* exact post-apply readback of the whole inventory;
* a receipt that reverses the entire rollout later without the installer.

Concurrency: `~/.claude/hooks` is edited by other sessions. A target that
changes between capture and its write is never overwritten - the transaction
refuses with `target_drifted` and rolls back. A target that changes *after* its
write is preserved under `conflicts/` in the backup root before the recorded
before-state is restored, so no concurrent edit is destroyed.

Reports carry paths, classifications, modes, and content hashes only; file
contents never enter stdout.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import pwd
import shutil
import stat
import sys
import tempfile
from typing import Any, Callable


SCHEMA_VERSION = 1
HOOK_MODE = 0o700
VALID_SCOPES = ("full", "runtime-only")
# Every path below is relative to the resolved home directory. Together with the
# runtime trees they are the complete declaration of what a rollout may mutate;
# `Transaction._assert_declared` refuses any write to a path outside it.
COMMAND_LINKS = (
    (".local/bin/aside", "aside-route"),
    (".local/bin/aside-raw", "aside-raw"),
    (".local/bin/aside-verified", "aside-verified"),
    (".local/bin/hermes", "hermes-route"),
    (".local/bin/hermes-raw", "hermes-raw"),
    (".local/bin/hermes-verified", "hermes-verified"),
)
HOOK_TARGETS = (
    (".codex/hooks/agent_completion_hook.py", "runtime/codex-completion-hook.py"),
    (".claude/hooks/agent-completion-hook.py", "runtime/claude-completion-hook.py"),
    (".hermes/agent-hooks/completion-kernel.py", "runtime/hermes-completion-hook.py"),
)
# Declared, hashed, verified, never written. The rollout must leave the health
# schedule exactly as it found it; `activate-health-launchagent` owns it.
WITNESS_TARGETS = ("Library/LaunchAgents/com.drew.agent-completion-health.plist",)
# `archive_previous` asserts an intermediate state: `runtime-demote` refills the
# same path immediately afterwards, so it is excluded from end-state readback.
TRANSIENT_KINDS = frozenset({"archive_previous"})


class RolloutError(RuntimeError):
    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.details = details or {}


# Kept in lockstep with `rsync_owned`'s --exclude list in
# `scripts/install-health-runtime`. A digest that counts what the copy skips
# measures a tree the rollout never deployed.
DIGEST_EXCLUDED_NAMES = frozenset({"__pycache__", ".pytest_cache", ".ruff_cache", ".DS_Store"})
DIGEST_EXCLUDED_SUFFIXES = (".pyc", ".egg-info")

# A rollback may resume a receipt whose apply died mid-flight, and a partial
# rollback records what is still outstanding, so none of these are terminal.
# `rolled_back` is absent deliberately: there is nothing left to reverse.
ROLLBACK_ELIGIBLE_STATUSES = frozenset(
    {"applied", "prepared", "rolling_back", "rollback_failed"}
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def pretty_json(value: object) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def digest_excluded(name: str) -> bool:
    """Whether `rsync_owned` would skip this entry, file or directory."""
    return name in DIGEST_EXCLUDED_NAMES or name.endswith(DIGEST_EXCLUDED_SUFFIXES)


def tree_digest(root: Path) -> str:
    """Digest a directory by relative path, kind, mode, and content.

    Skips exactly what `rsync_owned` in `scripts/install-health-runtime`
    excludes. The installed hooks import from the deployed tree, so the
    interpreter writes `__pycache__` into it whenever an agent session fires.
    Counting bytes rsync never copies made a plan go stale, and a readback
    fail, purely because a hook ran at the wrong moment.
    """
    entries: list[list[Any]] = []
    for current, directories, files in os.walk(root, followlinks=False):
        # Both lists, not just files: rsync's `*.egg-info` glob matches a
        # directory too, so filtering only files left the digest counting a
        # whole tree the copy never carries.
        directories[:] = [name for name in directories if not digest_excluded(name)]
        files = [name for name in files if not digest_excluded(name)]
        base = Path(current)
        for name in directories + files:
            path = base / name
            info = path.lstat()
            mode = stat.S_IMODE(info.st_mode)
            relative = path.relative_to(root).as_posix()
            if stat.S_ISLNK(info.st_mode):
                entries.append([relative, "l", mode, os.readlink(path)])
            elif stat.S_ISDIR(info.st_mode):
                entries.append([relative, "d", mode, None])
            elif stat.S_ISREG(info.st_mode):
                entries.append([relative, "f", mode, sha256(path.read_bytes())])
            else:
                entries.append([relative, "o", mode, None])
    entries.sort()
    return sha256(canonical_json(entries))


def path_state(path: Path, *, deep: bool = True) -> dict[str, Any]:
    """Record a target's exact state without ever following a symlink.

    `deep=False` skips the directory content digest. The rollout owns the
    *existence* of `~/.claude` and friends, never their contents: digesting a
    concurrently edited policy tree would make every plan hash stale on arrival.
    """
    try:
        info = path.lstat()
    except OSError:
        return {"kind": "absent"}
    common = {
        "mode": stat.S_IMODE(info.st_mode),
        "uid": info.st_uid,
        "gid": info.st_gid,
    }
    if stat.S_ISLNK(info.st_mode):
        return {"kind": "symlink", **common, "target": os.readlink(path)}
    if stat.S_ISDIR(info.st_mode):
        state = {"kind": "directory", **common}
        if deep:
            state["digest"] = tree_digest(path)
        return state
    if stat.S_ISREG(info.st_mode):
        return {"kind": "file", **common, "sha256": sha256(path.read_bytes())}
    return {"kind": "other", **common}


def path_identity(path: Path) -> dict[str, str]:
    """Hash an exact non-recursive path identity for a nonmutating witness.

    Witness receipts prove equality without persisting a vendor launcher target,
    owner, or mode. The hash still binds all of those fields because it covers
    the canonical serialized ``path_state`` rather than only file content.
    """
    return {"kind": "identity", "sha256": sha256(canonical_json(path_state(path, deep=False)))}


def valid_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def valid_witness_state(value: Any, *, hashed_only: bool = False) -> bool:
    """Accept only the new digest shape or an exact pre-scope schema-v1 state."""
    if not isinstance(value, dict) or not isinstance(value.get("kind"), str):
        return False
    kind = value["kind"]
    if kind == "identity":
        return set(value) == {"kind", "sha256"} and valid_sha256(value.get("sha256"))
    if hashed_only:
        return False
    if kind == "absent":
        return set(value) == {"kind"}
    common = {"kind", "mode", "uid", "gid"}
    if not common.issubset(value) or any(type(value[key]) is not int for key in common - {"kind"}):
        return False
    if kind == "symlink":
        return set(value) == common | {"target"} and isinstance(value.get("target"), str)
    if kind == "file":
        return set(value) == common | {"sha256"} and valid_sha256(value.get("sha256"))
    if kind in {"directory", "other"}:
        return set(value) == common
    return False


def witness_matches(path: Path, expected: dict[str, Any]) -> bool:
    """Compare new hashed witnesses and schema-v1 receipts from older releases."""
    if not valid_witness_state(expected):
        return False
    if expected.get("kind") == "identity":
        return path_identity(path) == expected
    deep = "digest" in expected or expected.get("kind") == "absent"
    return state_matches(path_state(path, deep=deep), expected)


def state_matches(current: dict[str, Any], expected: dict[str, Any]) -> bool:
    """Compare only the properties the rollout actually owns for each kind."""
    if current["kind"] != expected["kind"]:
        return False
    kind = expected["kind"]
    if kind == "absent":
        return True
    # Ownership is compared only where it was actually captured. An intended
    # after-state does not predict uid/gid: BSD directories hand their group to
    # the files created inside them.
    for key in ("uid", "gid"):
        if key in expected and current.get(key) != expected[key]:
            return False
    if kind == "directory":
        # A directory the rollout creates carries a pinned mode, and it holds
        # executable hooks; ignoring mode here is what let a world-writable
        # hook directory pass `--verify`. Directories the rollout merely uses
        # record no mode and keep whatever the operator chose.
        if "mode" in expected and current.get("mode") != expected["mode"]:
            return False
        # Existence is the invariant; a recorded digest (runtime trees) is too.
        return "digest" not in expected or current.get("digest") == expected["digest"]
    if kind == "symlink":
        return current.get("target") == expected.get("target")
    if kind == "file":
        return current.get("sha256") == expected.get("sha256") and current.get(
            "mode"
        ) == expected.get("mode")
    return current.get("mode") == expected.get("mode")


@dataclass
class Stage:
    """One reversible step. `before`/`after` describe `path` unless noted."""

    stage_id: str
    kind: str
    path: str
    before: dict[str, Any]
    after: dict[str, Any]
    mutates: bool
    source: str | None = None
    source_before: dict[str, Any] | None = None
    backup: str | None = None
    # What the target actually looked like immediately after its write, as
    # opposed to `after`, which is only what the plan predicted. A prediction
    # cannot know the gid a BSD directory hands to a file created inside it, so
    # conflict detection compares against this instead.
    observed: dict[str, Any] | None = None

    def plan_record(self) -> dict[str, Any]:
        return {
            "stage_id": self.stage_id,
            "kind": self.kind,
            "path": self.path,
            "before": dict(self.before),
            "after": dict(self.after),
            "mutates": self.mutates,
            "source": self.source,
            "source_before": dict(self.source_before) if self.source_before else None,
            "absent_before": self.before.get("kind") == "absent",
        }

    def manifest_record(self) -> dict[str, Any]:
        record = self.plan_record()
        record["backup"] = self.backup
        record["observed"] = dict(self.observed) if self.observed else None
        return record


@dataclass
class Plan:
    home: Path
    target_root: Path
    previous_root: Path
    staging: Path
    scope: str
    stages: tuple[Stage, ...]
    witnesses: tuple[Stage, ...]
    owned_roots: tuple[str, ...]
    plan_hash: str = ""
    declared: frozenset[str] = field(default_factory=frozenset)

    def inventory(self) -> list[dict[str, Any]]:
        return [stage.plan_record() for stage in (*self.stages, *self.witnesses)]

    def durable_stages(self) -> tuple[Stage, ...]:
        return tuple(stage for stage in self.stages if stage.kind not in TRANSIENT_KINDS)


STAGING_TOKEN = "<staging>"


def authorized_inventory(plan: Plan) -> list[dict[str, Any]]:
    """The inventory as the plan hash AUTHORISES it, without the staging prefix.

    `install-health-runtime` stages into `…/.runtime.staging.$$`, so `source` on
    every stage carried the installer's PID and two invocations that staged
    identical bytes for identical destinations produced different plan hashes.
    An approval quoting a reviewed hash could then never be satisfied by the
    apply that followed it, which is the whole point of requiring the hash.

    What the hash must bind is the content and where it lands, and both are
    already here: `staging_digest` covers the staged tree, each hook stage's
    `after.sha256` covers its own bytes, and `path` is the destination. Nothing
    the hash needs is lost by dropping a temp-directory name.

    The staged tree is the ONLY volatile root. `runtime-demote` names the target
    root and the hooks name files under it — they are written from the *promoted*
    runtime, not from the staged copy — and the target root comes from the command
    line, so every one of those is stable and left exactly as it is. The
    post-condition is what makes that safe to assume rather than assert by hand:
    if any field of any record still resolves under the staged tree, the plan
    fails closed instead of minting a token that would never match again.
    """
    records: list[dict[str, Any]] = []
    for record in plan.inventory():
        source = record.get("source")
        if source is not None:
            record["source"] = without_staging_prefix(Path(source), plan.staging)
        records.append(record)
    leaked = sorted(
        str(record["stage_id"]) for record in records if mentions_path(record, plan.staging)
    )
    if leaked:
        raise RolloutError(
            "plan_build_failed",
            f"the staged tree survived into the plan hash for: {', '.join(leaked)}",
        )
    return records


def without_staging_prefix(source: Path, staging: Path) -> str:
    """A source path with the volatile staged tree replaced by a stable token.

    A branch for paths *inside* the staged tree was written first and deleted:
    no stage produces one, so it could never run, and a check that cannot run is
    not a check — it survived its own mutation, which is how it was found.
    """
    return STAGING_TOKEN if source == staging else str(source)


def mentions_path(value: Any, root: Path) -> bool:
    """Whether any string in `value` names `root` or something beneath it.

    Compared as paths, never as substrings: `/tmp/s` must not be read as a
    prefix of `/tmp/s2`, and a spurious refusal here would block a legitimate
    rollout.
    """
    if isinstance(value, str):
        try:
            candidate = Path(value)
        except (TypeError, ValueError):
            return False
        return candidate == root or root in candidate.parents
    if isinstance(value, dict):
        return any(mentions_path(item, root) for item in value.values())
    if isinstance(value, list):
        return any(mentions_path(item, root) for item in value)
    return False


def validate_directory(path: Path, label: str) -> Path:
    """Absolute and normalized, but deliberately not real-path resolved.

    The command symlinks must carry the exact `$AGENT_COMPLETION_HEALTH_RUNTIME`
    string the installer and the health monitor compare against. Collapsing
    `/var` to `/private/var` here would write links that fail every downstream
    exact-identity check.
    """
    expanded = Path(os.path.abspath(path.expanduser()))
    if expanded.is_symlink():
        raise RolloutError("source_validation_failed", f"{label} may not be a symlink")
    if not expanded.is_dir():
        raise RolloutError("source_validation_failed", f"{label} is not an available directory")
    return expanded


def account_home() -> Path:
    """The account's home from the password database, not from $HOME."""
    return Path(os.path.realpath(pwd.getpwuid(os.getuid()).pw_dir))


def under(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def ancestors_under(path: Path, home: Path) -> list[Path]:
    """Directories `mkdir -p` would create for `path`, outermost first."""
    result: list[Path] = []
    current = path.parent
    while current != home and under(current, home):
        result.append(current)
        current = current.parent
    result.reverse()
    return result


def ensure_private_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path, 0o700)


def directory_stages(paths: list[Path], home: Path, prefix: str) -> list[Stage]:
    ordered: list[Path] = []
    for path in paths:
        for directory in ancestors_under(path, home):
            if directory not in ordered:
                ordered.append(directory)
    stages: list[Stage] = []
    for index, directory in enumerate(ordered):
        before = path_state(directory, deep=False)
        if before["kind"] not in {"absent", "directory"}:
            raise RolloutError(
                "unsupported_target_state",
                f"a required rollout directory is occupied by a {before['kind']}: {directory}",
            )
        creates = before["kind"] == "absent"
        stages.append(
            Stage(
                stage_id=f"{prefix}-dir-{index}",
                kind="directory",
                path=str(directory),
                before=before,
                # Pin the mode only for directories this rollout creates. These
                # hold 0o700 hooks that every agent session executes, and a bare
                # mkdir inherits the umask - under umask 000 that is a
                # world-writable directory, which `--verify` could not see
                # because an unpinned `after` carries no mode to compare.
                # Pre-existing directories keep whatever mode the operator chose.
                after={"kind": "directory", "mode": 0o700} if creates else {"kind": "directory"},
                mutates=creates,
            )
        )
    return stages


def leaf_stage(
    stage_id: str, kind: str, path: Path, after: dict[str, Any], source: Path | None = None
) -> Stage:
    before = path_state(path, deep=False)
    if before["kind"] in {"directory", "other"}:
        raise RolloutError(
            "unsupported_target_state",
            f"a rollout target is occupied by a {before['kind']}: {path}",
        )
    return Stage(
        stage_id=stage_id,
        kind=kind,
        path=str(path),
        before=before,
        after=after,
        mutates=not state_matches(before, after),
        source=str(source) if source else None,
    )


def witness_stage(stage_id: str, path: Path) -> Stage:
    identity = path_identity(path)
    return Stage(
        stage_id=stage_id,
        kind="witness",
        path=str(path),
        before=identity,
        after=dict(identity),
        mutates=False,
    )


def build_plan(
    home: Path, target_root: Path, staging: Path, *, scope: str = "full"
) -> Plan:
    """Build the immutable full or runtime-only rollout transaction.

    The runtime-only scope intentionally excludes every command-link write and
    instead binds the six current launcher identities as hashed witnesses.
    """
    if scope not in VALID_SCOPES:
        raise RolloutError("invalid_scope", f"unsupported rollout scope: {scope}")
    previous_root = target_root.parent / f"{target_root.name}.previous"
    staging_state = path_state(staging)
    if staging_state["kind"] != "directory":
        raise RolloutError("source_validation_failed", "the staged runtime tree is missing")

    stages: list[Stage] = []
    # 1-3. Runtime trees. `archive_previous` replaces the installer's destructive
    # `rm -rf runtime.previous`, so the prior rollback tree stays recoverable.
    previous_state = path_state(previous_root)
    stages.append(
        Stage(
            stage_id="runtime-archive-previous",
            kind="archive_previous",
            path=str(previous_root),
            before=previous_state,
            after={"kind": "absent"},
            mutates=previous_state["kind"] != "absent",
        )
    )
    target_state = path_state(target_root)
    stages.append(
        Stage(
            stage_id="runtime-demote",
            kind="demote_runtime",
            path=str(previous_root),
            before={"kind": "absent"},
            after=target_state,
            mutates=target_state["kind"] != "absent",
            source=str(target_root),
            source_before=target_state,
        )
    )
    stages.append(
        Stage(
            stage_id="runtime-promote",
            kind="promote_runtime",
            path=str(target_root),
            before=target_state,
            after={"kind": "directory", "digest": staging_state["digest"]},
            mutates=True,
            source=str(staging),
            source_before=staging_state,
        )
    )

    witnesses: list[Stage] = []

    # 4-5. Full rollouts own `~/.local/bin` and the six command symlinks.
    # Runtime-only rollouts cannot write any of them: their exact current
    # identities are plan-hashed and rechecked immediately before deployment
    # mutation and again during final readback/receipt verification.
    link_paths = [home / relative for relative, _ in COMMAND_LINKS]
    if scope == "full":
        stages.extend(directory_stages(link_paths, home, "commands"))
        for index, (relative, script) in enumerate(COMMAND_LINKS):
            stages.append(
                leaf_stage(
                    f"command-link-{index}",
                    "symlink",
                    home / relative,
                    {"kind": "symlink", "target": str(target_root / "scripts" / script)},
                )
            )
    else:
        witnesses.extend(
            witness_stage(f"link-witness-{index}", home / relative)
            for index, (relative, _) in enumerate(COMMAND_LINKS)
        )

    # 6-7. Hook directories, then the Codex/Claude/Hermes hook entrypoints. A
    # hook path that is currently a symlink is replaced by a regular file rather
    # than chmod-ed or written through, so nothing outside the inventory moves.
    hook_paths = [home / relative for relative, _ in HOOK_TARGETS]
    stages.extend(directory_stages(hook_paths, home, "hooks"))
    for index, (relative, source_relative) in enumerate(HOOK_TARGETS):
        source = staging / source_relative
        if source.is_symlink() or not source.is_file():
            raise RolloutError(
                "source_validation_failed", f"a staged hook source is missing: {source_relative}"
            )
        after = {"kind": "file", "mode": HOOK_MODE, "sha256": sha256(source.read_bytes())}
        # The hook is written from the *promoted* runtime, exactly as the shell
        # installer did: by the time this stage runs the staged tree has already
        # been renamed onto the runtime root. The expected hash still comes from
        # the staged bytes, and the write re-checks it.
        stages.append(
            leaf_stage(
                f"hook-{index}", "hook", home / relative, after, target_root / source_relative
            )
        )

    witnesses.extend(
        witness_stage(f"witness-{index}", home / relative)
        for index, relative in enumerate(WITNESS_TARGETS)
    )

    plan = Plan(
        home=home,
        target_root=target_root,
        previous_root=previous_root,
        staging=staging,
        scope=scope,
        stages=tuple(stages),
        witnesses=tuple(witnesses),
        # The runtime root holds the deployed tree, its `.previous` rollback
        # tree, and this transaction's backup roots. Rollback restores the trees
        # and deliberately retains the backup roots as the audit trail.
        owned_roots=(str(target_root.parent),),
    )
    plan.plan_hash = sha256(
        canonical_json(
            {
                "schema_version": SCHEMA_VERSION,
                "home": str(home),
                "target_root": str(target_root),
                "previous_root": str(previous_root),
                "staging_digest": staging_state["digest"],
                "scope": scope,
                "inventory": authorized_inventory(plan),
                "owned_roots": list(plan.owned_roots),
            }
        )
    )
    plan.declared = frozenset(
        {stage.path for stage in stages}
        | {stage.source for stage in stages if stage.source}
        | {str(previous_root), str(target_root), str(staging)}
    )
    return plan


def owner_of(state: dict[str, Any] | None) -> tuple[int, int] | None:
    """The (uid, gid) a recorded state carries, or None if it carries neither."""
    if not state or "uid" not in state or "gid" not in state:
        return None
    return int(state["uid"]), int(state["gid"])


def chown_path(path: Path, owner: tuple[int, int] | None, *, follow: bool = True) -> bool:
    """Apply recorded ownership. Returns False if the platform refuses.

    Restoring a *group* the invoking user belongs to is unprivileged, but
    restoring a different *uid* generally requires root. A refusal is reported,
    never swallowed: the caller fails closed on it.
    """
    if owner is None:
        return True
    try:
        os.chown(path, owner[0], owner[1], follow_symlinks=follow)
    except (OSError, NotImplementedError, ValueError):
        return False
    return True


def atomic_write(
    path: Path, data: bytes, mode: int, owner: tuple[int, int] | None = None
) -> bool:
    """Replace `path` atomically. Returns False if ownership could not be applied.

    Ownership is applied to the temporary file *before* `os.replace`, so the
    target is never observable with the wrong owner. Content and mode are still
    restored when a chown is refused - losing the bytes to save the gid would be
    the worse trade - but the refusal is returned so the rollback fails closed.
    """
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, mode)
        owned = chown_path(temporary, owner)
        os.replace(temporary, path)
        fsync_directory(path.parent)
        return owned
    finally:
        temporary.unlink(missing_ok=True)


def atomic_symlink(path: Path, target: str, owner: tuple[int, int] | None = None) -> bool:
    """Replace a symlink atomically. Returns False if ownership was refused."""
    temporary = path.parent / f".{path.name}.{os.getpid()}.link"
    temporary.unlink(missing_ok=True)
    os.symlink(target, temporary)
    try:
        owned = chown_path(temporary, owner, follow=False)
        os.replace(temporary, path)
        fsync_directory(path.parent)
        return owned
    except OSError:
        temporary.unlink(missing_ok=True)
        raise


def probe_writable(directory: Path) -> None:
    """Prove a directory accepts a create, then leave it exactly as found.

    `os.access` answers from the permission bits and is both advisory and
    wrong under ACLs, read-only mounts, and a full filesystem. The restore
    paths all create a temp file in the target's parent, so the only honest
    preflight is to perform that create and undo it.
    """
    try:
        descriptor, name = tempfile.mkstemp(prefix=".rollback-probe.", dir=directory)
    except OSError as exc:
        raise RolloutError(
            "rollback_blocked", f"a directory the rollback must write is not writable: {directory}"
        ) from exc
    os.close(descriptor)
    os.unlink(name)


def fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def restore_symlink_mode(path: Path, mode: int | None) -> None:
    if mode is None:
        return
    try:
        os.chmod(path, mode, follow_symlinks=False)
    except (OSError, NotImplementedError, ValueError):
        # Symlink modes are not settable everywhere and are not part of the
        # rollout contract; the recorded link target is.
        pass


class Transaction:
    def __init__(self, plan: Plan, backup_root: Path) -> None:
        self.plan = plan
        self.backup_root = backup_root
        self.originals = backup_root / "originals"
        self.superseded = backup_root / "superseded"
        self.conflicts = backup_root / "conflicts"
        self.written: list[Stage] = []
        self.in_flight: Stage | None = None
        self.ownership_unrestored: list[str] = []
        self.conflicts_unpreserved: list[str] = []
        self.conflicts_preserved: list[str] = []

    def pending(self) -> list[Stage]:
        """Everything a failure has to reverse, including the in-flight stage.

        A stage is appended to `written` only after `_apply_stage` returns, so
        an interrupt raised *inside* the write left the stage out of the revert
        list entirely. Ask the target which side of the write it is on.
        """
        stages = list(self.written)
        stage = self.in_flight
        if stage is not None and stage not in stages:
            deep = "digest" in stage.before or "digest" in stage.after
            if not state_matches(path_state(Path(stage.path), deep=deep), stage.before):
                stages.append(stage)
        return stages

    # -- guards ----------------------------------------------------------
    def _assert_declared(self, path: Path) -> None:
        if str(path) in self.plan.declared or under(path, self.backup_root):
            return
        raise RolloutError(
            "undeclared_target", f"refusing to mutate a path outside the inventory: {path}"
        )

    def _assert_state(self, path: Path, expected: dict[str, Any], code: str) -> None:
        deep = "digest" in expected or expected.get("kind") == "absent"
        if not state_matches(path_state(path, deep=deep), expected):
            raise RolloutError(code, f"a rollout target changed since capture: {path}")

    def _assert_witness(self, stage: Stage) -> None:
        if not witness_matches(Path(stage.path), stage.before):
            raise RolloutError(
                "witness_drifted", f"a rollout witness changed since capture: {stage.path}"
            )

    def _backup_key(self, path: Path) -> str:
        try:
            return path.relative_to(self.plan.home).as_posix()
        except ValueError:
            return f"absolute/{sha256(str(path).encode())[:16]}/{path.name}"

    # -- capture ---------------------------------------------------------
    def capture(self) -> dict[str, Any]:
        # Check nonmutating identities before even copying target backups. The
        # public apply already rebuilt the exact plan, but this closes the race
        # between that build and the first deployment write.
        for stage in self.plan.witnesses:
            self._assert_witness(stage)
        for stage in self.plan.stages:
            if not stage.mutates:
                continue
            path = Path(stage.path)
            if stage.kind in {"symlink", "hook"}:
                self._assert_state(path, stage.before, "target_drifted")
                if stage.before["kind"] == "file":
                    backup = self.originals / self._backup_key(path)
                    ensure_private_directory(backup.parent)
                    atomic_write(backup, path.read_bytes(), 0o600)
                    stage.backup = str(backup.relative_to(self.backup_root))
            elif stage.kind == "archive_previous":
                self._assert_state(path, stage.before, "target_drifted")
            else:
                self._assert_state(
                    Path(stage.source or stage.path),
                    stage.source_before or stage.before,
                    "target_drifted",
                )
        return {
            "schema_version": SCHEMA_VERSION,
            "status": "prepared",
            "plan_hash": self.plan.plan_hash,
            "home": str(self.plan.home),
            "target_root": str(self.plan.target_root),
            "previous_root": str(self.plan.previous_root),
            "scope": self.plan.scope,
            "backup_root": str(self.backup_root),
            "owned_roots": list(self.plan.owned_roots),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "inventory": [stage.manifest_record() for stage in self.plan.stages],
            "witnesses": [stage.manifest_record() for stage in self.plan.witnesses],
            "rollback_command": (
                f"/usr/bin/python3 {Path(__file__).resolve()} --rollback --receipt "
                f"{self.backup_root / 'manifest.json'}"
            ),
        }

    # -- forward ---------------------------------------------------------
    def _apply_stage(self, stage: Stage) -> None:
        path = Path(stage.path)
        self._assert_declared(path)
        if stage.kind == "directory":
            self._assert_state(path, stage.before, "target_drifted")
            os.mkdir(path, 0o700)
            # mkdir's mode argument is masked by the umask; chmod is not.
            os.chmod(path, 0o700)
        elif stage.kind == "symlink":
            self._assert_state(path, stage.before, "target_drifted")
            atomic_symlink(path, stage.after["target"])
        elif stage.kind == "hook":
            self._assert_state(path, stage.before, "target_drifted")
            payload = Path(str(stage.source)).read_bytes()
            if sha256(payload) != stage.after["sha256"]:
                raise RolloutError(
                    "source_drifted", f"the planned hook source changed: {stage.source}"
                )
            atomic_write(path, payload, stage.after["mode"])
        elif stage.kind == "archive_previous":
            self._assert_state(path, stage.before, "target_drifted")
            ensure_private_directory(self.originals)
            os.rename(path, self.originals / "runtime.previous")
        elif stage.kind in {"demote_runtime", "promote_runtime"}:
            source = Path(str(stage.source))
            self._assert_declared(source)
            self._assert_state(source, stage.source_before or {}, "target_drifted")
            self._assert_state(path, {"kind": "absent"}, "target_drifted")
            os.rename(source, path)
        else:  # pragma: no cover - stage kinds are closed
            raise RolloutError("unsupported_stage", f"unknown stage kind: {stage.kind}")
        self._readback_stage(stage)
        if stage.kind in {"symlink", "hook"}:
            # Record what the write actually produced. `after` is a prediction and
            # cannot carry ownership; this can, so a later concurrent change that
            # touches only uid/gid is still visible as a difference.
            stage.observed = path_state(path, deep=False)

    def _readback_stage(self, stage: Stage) -> None:
        path = Path(stage.path)
        expected = stage.after
        if stage.kind == "archive_previous":
            expected = {"kind": "absent"}
        deep = "digest" in expected or expected.get("kind") == "absent"
        if not state_matches(path_state(path, deep=deep), expected):
            raise RolloutError("readback_failed", f"post-write readback failed: {path}")

    def apply(
        self,
        fail_after_writes: int | None = None,
        on_progress: Callable[[], None] | None = None,
        on_stage_begin: Callable[[Stage], None] | None = None,
    ) -> None:
        if fail_after_writes == 0:
            raise RolloutError("injected_failure", "fixture-only injected failure")
        for stage in self.plan.stages:
            if not stage.mutates:
                continue
            # Write-ahead: declare the intent BEFORE the mutation. Recording
            # only after each write left a window - kill the process between
            # the write and the record and the receipt never names the stage
            # that was actually applied, so a rollback would skip it.
            if on_stage_begin is not None:
                on_stage_begin(stage)
            self.in_flight = stage
            self._apply_stage(stage)
            self.in_flight = None
            self.written.append(stage)
            # Persist progress before the next write. A SIGKILL cannot run a
            # handler, so the only thing that can make a half-applied rollout
            # reversible is a receipt that already names what was written.
            if on_progress is not None:
                on_progress()
            if fail_after_writes is not None and len(self.written) >= fail_after_writes:
                raise RolloutError("injected_failure", "fixture-only injected failure")

    def readback(self) -> int:
        stages = (*self.plan.durable_stages(), *self.plan.witnesses)
        for stage in stages:
            if stage.kind == "witness":
                self._assert_witness(stage)
            else:
                self._readback_stage(stage)
        return len(stages)

    # -- reverse ---------------------------------------------------------
    def _preserve_conflict(self, path: Path, stage: Stage) -> None:
        """Keep a concurrently written value before restoring the before-state.

        Compared against the *observed* post-write state, not the predicted
        `after`. `after` carries no ownership, so comparing against it made an
        ownership-only concurrent change indistinguishable from the value this
        rollout wrote, and the change was discarded in silence.
        """
        current = path_state(path, deep=False)
        expected = stage.observed or stage.after
        if current["kind"] == "absent" or state_matches(current, expected):
            return
        if state_matches(current, stage.before):
            # Already restored - a resumed rollback re-reverting a stage it
            # finished last time. Without this the restored original looks like
            # a concurrent edit and gets filed as a conflict against itself.
            return
        destination = self.conflicts / self._backup_key(path)
        ensure_private_directory(destination.parent)
        if current["kind"] == "file":
            atomic_write(destination, path.read_bytes(), 0o600)
        elif current["kind"] == "symlink":
            atomic_write(destination, os.readlink(path).encode("utf-8"), 0o600)
        else:
            # Anything else a concurrent writer can leave here - a fifo, a
            # socket, a device node. There is no byte stream to copy, so move
            # the object itself aside. Without this branch the kind chain fell
            # through and the restore destroyed it in silence, reporting
            # `conflicts_preserved: []` and a successful rollback.
            try:
                os.rename(path, destination)
            except OSError as exc:
                # Fail closed BEFORE the restore. Recording the loss and
                # carrying on would still destroy the object; the only safe
                # move is to leave it exactly where it is and report the stage
                # as failed.
                self.conflicts_unpreserved.append(stage.path)
                raise RolloutError(
                    "conflict_unpreserved",
                    f"a foreign object could not be moved aside; refusing to overwrite it: {path}",
                ) from exc
        # Record the object that was moved aside, not whatever a later walk of
        # `conflicts/` happens to find. Walking reported a preserved *empty*
        # directory as nothing at all, and named a child file for a non-empty
        # one - the same "kept it but said we didn't" shape the kind chain
        # above exists to prevent.
        self.conflicts_preserved.append(str(destination.relative_to(self.backup_root)))

    def _revert_stage(self, stage: Stage) -> list[str]:
        path = Path(stage.path)
        self._assert_declared(path)
        residual: list[str] = []
        if stage.kind == "directory":
            try:
                os.rmdir(path)
            except FileNotFoundError:
                # Already gone. "Absent" is the exact end state this revert is
                # trying to reach, so ENOENT is success. Treating it as residual
                # made a fully correct rollback report failure and permanently
                # burned its own receipt.
                pass
            except OSError:
                # Something outside this transaction wrote into a directory the
                # rollout created. Deleting it would destroy foreign data, so the
                # rollback reports it as residual instead.
                residual.append(stage.path)
        elif stage.kind in {"symlink", "hook"}:
            self._preserve_conflict(path, stage)
            if stage.before["kind"] == "absent":
                path.unlink(missing_ok=True)
            elif stage.before["kind"] == "file":
                original = (self.backup_root / str(stage.backup)).read_bytes()
                if sha256(original) != stage.before["sha256"]:
                    raise RolloutError("rollback_failed", f"backup hash mismatch: {path}")
                if not atomic_write(
                    path, original, stage.before["mode"], owner_of(stage.before)
                ):
                    self.ownership_unrestored.append(stage.path)
            elif stage.before["kind"] == "symlink":
                if not atomic_symlink(path, stage.before["target"], owner_of(stage.before)):
                    self.ownership_unrestored.append(stage.path)
                restore_symlink_mode(path, stage.before.get("mode"))
            else:  # pragma: no cover - filtered by leaf_stage
                raise RolloutError("rollback_failed", f"unrestorable before-state: {path}")
        elif stage.kind == "archive_previous":
            archived = self.originals / "runtime.previous"
            self._assert_tree(archived, stage.before)
            self._assert_state(path, {"kind": "absent"}, "rollback_blocked")
            os.rename(archived, path)
        elif stage.kind == "demote_runtime":
            source = Path(str(stage.source))
            self._assert_tree(path, stage.after)
            self._assert_state(source, {"kind": "absent"}, "rollback_blocked")
            os.rename(path, source)
        elif stage.kind == "promote_runtime":
            ensure_private_directory(self.superseded)
            if path_state(path, deep=False)["kind"] != "absent":
                os.rename(path, self.superseded / "runtime")
        else:  # pragma: no cover - stage kinds are closed
            raise RolloutError("unsupported_stage", f"unknown stage kind: {stage.kind}")
        return residual

    def _assert_tree(self, path: Path, expected: dict[str, Any]) -> None:
        if not state_matches(path_state(path), expected):
            raise RolloutError(
                "original_runtime_unavailable",
                f"the recorded original runtime tree is no longer intact: {path}",
            )

    def _preflight(self, stages: list[Stage]) -> list[str]:
        """Refuse a rollback that cannot complete before it mutates anything.

        The runtime trees are reverted last, so without this a receipt whose
        original tree has been archived by a *later* install would restore the
        hooks and symlinks and then strand the runtime. A blocked rollback
        leaves the rollout exactly as it was.
        """
        blocked: list[str] = []
        for stage in stages:
            try:
                # Conflict preservation, `superseded/`, and the receipt all
                # write inside the backup root, so no stage can complete if it
                # is not writable.
                probe_writable(self.backup_root)
                if stage.kind == "archive_previous":
                    self._assert_tree(self.originals / "runtime.previous", stage.before)
                    probe_writable(Path(stage.path).parent)
                elif stage.kind == "demote_runtime":
                    self._assert_tree(Path(stage.path), stage.after)
                    probe_writable(Path(str(stage.source)).parent)
                elif stage.kind == "directory":
                    # The revert removes this directory, which writes to its
                    # parent's entry list.
                    directory = Path(stage.path)
                    if directory.exists() and directory.parent.exists():
                        probe_writable(directory.parent)
                        # Emptiness is deliberately NOT asserted. At preflight a
                        # created directory still holds the very leaves this
                        # rollback is about to remove, so the only static
                        # question is whether it holds anything undeclared - and
                        # blocking on that would be worse than the existing
                        # contract. Foreign content means an unrelated writer
                        # put a file in a shared directory like ~/.claude/hooks;
                        # refusing the whole rollback would strand every other
                        # target at its new value to protect one file that
                        # `_revert_stage` already preserves by leaving the
                        # directory in place and reporting it as residual.
                elif stage.kind in {"symlink", "hook"}:
                    target = Path(stage.path)
                    if (
                        stage.before["kind"] == "absent"
                        and path_state(target, deep=False)["kind"] == "absent"
                    ):
                        # Already at its restore goal. Demanding a writable
                        # parent here would block a rollback that has nothing
                        # left to do - including when the parent itself was
                        # removed, which is exactly the end state wanted.
                        continue
                    # Every other leaf restore replaces the target through a
                    # temp file in its own parent, or unlinks it. An unwritable
                    # parent therefore fails mid-rollback, which is how a
                    # "cannot finish" rollback used to leave one hook at the new
                    # value while its siblings reverted.
                    probe_writable(target.parent)
                    if stage.before["kind"] == "file":
                        original = (self.backup_root / str(stage.backup)).read_bytes()
                        if sha256(original) != stage.before["sha256"]:
                            raise RolloutError("rollback_failed", "backup hash mismatch")
                elif stage.kind == "promote_runtime":
                    # The revert moves the deployed tree into `superseded/`,
                    # which is created inside the backup root at that moment.
                    probe_writable(self.backup_root)
                    # A leftover from an earlier partial rollback would make
                    # that move collide. Unlike the archive/demote
                    # destinations, this one is genuinely knowable up front:
                    # nothing earlier in the same rollback creates it.
                    if (self.superseded / "runtime").exists():
                        raise RolloutError(
                            "rollback_blocked",
                            f"a previous rollback left {self.superseded / 'runtime'} in place",
                        )
            except Exception:
                blocked.append(stage.stage_id)
        return blocked

    def rollback(self, stages: list[Stage]) -> dict[str, Any]:
        blocked = self._preflight(stages)
        if blocked:
            return {
                "ok": False,
                "restored": [],
                "residual_directories": [],
                "errors": sorted(blocked),
                "blocked": sorted(blocked),
                "conflicts_preserved": [],
                "ownership_unrestored": [],
                "conflicts_unpreserved": [],
            }
        restored: list[str] = []
        residual: list[str] = []
        errors: list[str] = []
        self.ownership_unrestored = []
        self.conflicts_unpreserved = []
        self.conflicts_preserved = []
        for stage in reversed(stages):
            try:
                residual.extend(self._revert_stage(stage))
                restored.append(stage.stage_id)
            except Exception:
                errors.append(stage.stage_id)
        # Exactly the objects this rollback moved aside, in the shape they were
        # moved. Not a walk of `conflicts/`: a walk cannot tell a preserved
        # empty directory from an absent one, and for a non-empty directory it
        # reports the payload instead of the object that was kept.
        conflicts = sorted(set(self.conflicts_preserved))
        unrestored = sorted(set(self.ownership_unrestored))
        unpreserved = sorted(set(self.conflicts_unpreserved))
        return {
            # A target whose ownership could not be put back is NOT a successful
            # rollback. Content and mode were restored, but the system is not the
            # system that was backed up, and saying otherwise would be the exact
            # false-green this rollout exists to prevent. The same holds for a
            # concurrent value the rollback could not move aside before
            # restoring over it.
            "ok": not errors and not residual and not unrestored and not unpreserved,
            "restored": restored,
            "residual_directories": sorted(residual),
            "errors": sorted(errors),
            "blocked": [],
            "conflicts_preserved": conflicts,
            "ownership_unrestored": unrestored,
            "conflicts_unpreserved": unpreserved,
        }


def write_manifest(backup_root: Path, manifest: dict[str, Any]) -> None:
    atomic_write(backup_root / "manifest.json", pretty_json(manifest), 0o600)


def create_backup_root(base: Path, plan_hash: str) -> Path:
    ensure_private_directory(base)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    backup_root = base / f"{stamp}-{plan_hash[:12]}"
    backup_root.mkdir(mode=0o700)
    os.chmod(backup_root, 0o700)
    return backup_root


def run_apply(plan: Plan, backup_base: Path, fail_after_writes: int | None) -> dict[str, Any]:
    backup_root = create_backup_root(backup_base, plan.plan_hash)
    receipt = backup_root / "manifest.json"
    transaction = Transaction(plan, backup_root)
    manifest = transaction.capture()
    write_manifest(backup_root, manifest)

    def begin_stage(stage: Stage) -> None:
        manifest["in_flight"] = stage.stage_id
        write_manifest(backup_root, manifest)

    def persist_progress() -> None:
        manifest["written"] = [stage.stage_id for stage in transaction.written]
        manifest["in_flight"] = None
        manifest["inventory"] = [stage.manifest_record() for stage in plan.stages]
        write_manifest(backup_root, manifest)

    try:
        transaction.apply(
            fail_after_writes, on_progress=persist_progress, on_stage_begin=begin_stage
        )
        verified = transaction.readback()
    # BaseException, not Exception: KeyboardInterrupt is a BaseException, so an
    # operator pressing Ctrl-C used to skip this rollback entirely and leave a
    # half-applied rollout behind.
    except BaseException as exc:
        result = transaction.rollback(transaction.pending())
        manifest["status"] = "rolled_back" if result["ok"] else "rollback_failed"
        manifest["rollback"] = result
        manifest["failure_code"] = getattr(exc, "code", "unexpected_error")
        manifest["failure_type"] = type(exc).__name__
        write_manifest(backup_root, manifest)
        if not isinstance(exc, Exception):
            # An interrupt is the operator's instruction, not a rollout error.
            # Every write is reversed above; the signal keeps its own identity
            # and its own exit status.
            raise
        if not result["ok"]:
            raise RolloutError(
                "rollback_incomplete",
                f"apply failed and rollback was incomplete; receipt: {receipt}",
            ) from exc
        raise RolloutError(
            "apply_failed_rolled_back",
            f"apply failed and every write was reversed; receipt: {receipt}",
        ) from exc
    manifest["status"] = "applied"
    manifest["applied_at"] = datetime.now(timezone.utc).isoformat()
    manifest["written"] = [stage.stage_id for stage in transaction.written]
    manifest["readback_verified"] = verified
    # Re-emit the inventory now that the stages carry their observed post-write
    # state. The capture-time records predate every write, so without this the
    # receipt would round-trip without ownership and a later rollback would be
    # back to comparing concurrent edits against a prediction.
    manifest["inventory"] = [stage.manifest_record() for stage in plan.stages]
    write_manifest(backup_root, manifest)
    return manifest


def load_manifest(receipt: Path) -> dict[str, Any]:
    try:
        manifest = json.loads(receipt.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RolloutError("receipt_unreadable", "cannot parse the rollback receipt") from exc
    if not isinstance(manifest, dict) or manifest.get("schema_version") != SCHEMA_VERSION:
        raise RolloutError("receipt_unreadable", "unsupported rollback receipt")
    return manifest


def restore_stage(record: dict[str, Any]) -> Stage:
    return Stage(
        stage_id=record["stage_id"],
        kind=record["kind"],
        path=record["path"],
        before=record["before"],
        after=record["after"],
        mutates=record["mutates"],
        source=record.get("source"),
        source_before=record.get("source_before"),
        backup=record.get("backup"),
        observed=record.get("observed"),
    )


def validate_manifest_scope(
    home: Path,
    scope: str,
    stages: list[Stage],
    witnesses: list[Stage],
    *,
    legacy: bool,
) -> None:
    """Bind a receipt's declared scope to its exact launcher stage shape."""
    if scope not in VALID_SCOPES:
        raise RolloutError("receipt_unreadable", "the receipt has an unsupported rollout scope")
    for witness in witnesses:
        if (
            witness.kind != "witness"
            or witness.mutates
            or witness.before != witness.after
            or not valid_witness_state(witness.before, hashed_only=not legacy)
            or (legacy and witness.before.get("kind") == "identity")
        ):
            raise RolloutError("receipt_unreadable", "the receipt has a malformed witness")

    stage_ids = {stage.stage_id for stage in stages}
    command_ids = {f"command-link-{index}" for index in range(len(COMMAND_LINKS))}
    link_witnesses = {
        witness.stage_id: witness
        for witness in witnesses
        if witness.stage_id.startswith("link-witness-")
    }
    expected_link_witnesses = {
        f"link-witness-{index}": str(home / relative)
        for index, (relative, _) in enumerate(COMMAND_LINKS)
    }
    if scope == "full":
        if not command_ids.issubset(stage_ids) or link_witnesses:
            raise RolloutError("receipt_unreadable", "the receipt stage set conflicts with full scope")
        return
    if command_ids & stage_ids or any(
        stage_id.startswith("commands-dir-") for stage_id in stage_ids
    ):
        raise RolloutError(
            "receipt_unreadable", "the receipt stage set conflicts with runtime-only scope"
        )
    if set(link_witnesses) != set(expected_link_witnesses):
        raise RolloutError("receipt_unreadable", "the runtime-only link witnesses are incomplete")
    for stage_id, expected_path in expected_link_witnesses.items():
        witness = link_witnesses[stage_id]
        if witness.path != expected_path or not valid_witness_state(
            witness.before, hashed_only=True
        ):
            raise RolloutError(
                "receipt_unreadable", "the runtime-only link witness identity is malformed"
            )


def manifest_plan(manifest: dict[str, Any]) -> tuple[Plan, list[Stage]]:
    stages = [restore_stage(record) for record in manifest["inventory"]]
    witnesses = [restore_stage(record) for record in manifest.get("witnesses", [])]
    target_root = Path(manifest["target_root"])
    scope = manifest.get("scope", "full")
    home = Path(manifest["home"])
    validate_manifest_scope(home, scope, stages, witnesses, legacy="scope" not in manifest)
    plan = Plan(
        home=home,
        target_root=target_root,
        previous_root=Path(manifest["previous_root"]),
        staging=target_root,
        scope=scope,
        stages=tuple(stages),
        witnesses=tuple(witnesses),
        owned_roots=tuple(manifest.get("owned_roots", ())),
        plan_hash=manifest["plan_hash"],
    )
    plan.declared = frozenset(
        {stage.path for stage in stages}
        | {stage.source for stage in stages if stage.source}
        | {str(plan.previous_root), str(target_root)}
    )
    order = {stage.stage_id: stage for stage in stages}
    written = list(manifest.get("written") or [])
    if not written and manifest.get("status") == "applied":
        written = [stage.stage_id for stage in stages if stage.mutates]
    # A stage whose write-ahead intent was recorded but whose completion was
    # not. The process died somewhere inside it, so ask the target which side
    # of the write it is on: anything other than the before-state has to be
    # reverted, and a target still at its before-state needs nothing.
    in_flight = manifest.get("in_flight")
    if in_flight and in_flight not in written:
        stage = order[in_flight]
        deep = "digest" in stage.before or "digest" in stage.after
        if not state_matches(path_state(Path(stage.path), deep=deep), stage.before):
            written.append(in_flight)
    return plan, [order[stage_id] for stage_id in written]


def run_rollback(receipt: Path) -> dict[str, Any]:
    manifest = load_manifest(receipt)
    entry_status = manifest.get("status")
    if entry_status not in ROLLBACK_ELIGIBLE_STATUSES:
        raise RolloutError(
            "receipt_not_applied", f"the receipt status is not applied: {entry_status}"
        )
    plan, written = manifest_plan(manifest)
    backup_root = Path(manifest["backup_root"])

    # Prove the receipt can be rewritten BEFORE touching a single target. The
    # rollback mutates first and records the outcome afterwards, so a backup
    # root that has gone read-only or full used to mutate the system and then
    # fail to update the receipt - leaving a durable record that said `applied`
    # over a half-reverted machine. Claiming a state that is not true is worse
    # than refusing, so this refuses, with nothing mutated.
    manifest["status"] = "rolling_back"
    try:
        write_manifest(backup_root, manifest)
    except OSError as exc:
        manifest["status"] = entry_status
        raise RolloutError(
            "receipt_unwritable",
            "the receipt cannot be updated, so the rollback refused before any change",
            {"receipt_status": entry_status, "reason": str(exc)},
        ) from exc

    result = Transaction(plan, backup_root).rollback(written)
    if result["blocked"]:
        manifest["status"] = entry_status
        write_manifest(backup_root, manifest)
        # The preflight refused before touching anything, so this receipt is
        # exactly as applicable as it was a moment ago. Recording the refusal
        # would strand it: `run_rollback` only accepts an `applied` receipt, so
        # a correct refusal would permanently destroy the recovery path it was
        # protecting. The status describes the system, not that an attempt was
        # made; the diagnostic travels on the error instead.
        raise RolloutError(
            "rollback_blocked",
            "rollback refused before any change; no target was modified",
            {"rollback": result, "receipt_status": manifest.get("status")},
        )
    manifest["status"] = "rolled_back" if result["ok"] else "rollback_failed"
    # `result` describes this attempt; the receipt has to describe the whole
    # rollback. A resumed attempt only reverts the outstanding stages, so the
    # stage that moved a foreign object aside is not in its set and this run
    # preserves nothing new - leaving the final receipt claiming nothing was
    # kept while the object sits in `conflicts/`. Carry the earlier attempts'
    # entries forward so the durable record cannot lose them.
    # Total by construction: the rollback above has already run, so a receipt
    # whose prior record is missing, malformed, or not even a mapping must not
    # raise here. Raising would leave the machine restored and the receipt
    # never written - a traceback and exit 1, which is indistinguishable from
    # `--verify` reporting drift. What cannot be read is carried as nothing.
    prior = manifest.get("rollback")
    carried = prior.get("conflicts_preserved") if isinstance(prior, dict) else None
    if not isinstance(carried, list):
        carried = []
    result["conflicts_preserved"] = sorted(
        set(result["conflicts_preserved"]) | {e for e in carried if isinstance(e, str)}
    )
    manifest["rollback"] = result
    manifest["rolled_back_at"] = datetime.now(timezone.utc).isoformat()
    if not result["ok"]:
        # Record exactly what is still outstanding so a retry resumes instead
        # of re-reverting what already succeeded. A partial rollback that
        # cannot be retried is a receipt that has to be repaired by hand, and
        # the operator's fix - remounting, freeing space, restoring a
        # permission - is precisely the thing a retry should be able to use.
        residual_paths = set(result["residual_directories"]) | set(result["ownership_unrestored"])
        failed = set(result["errors"])
        manifest["written"] = [
            stage.stage_id
            for stage in written
            if stage.stage_id in failed or stage.path in residual_paths
        ]
    try:
        write_manifest(backup_root, manifest)
    except OSError as exc:
        # The rollback ran, so the machine is restored and only the receipt is
        # stale. `rolling_back` is truthful and never a stale `applied`.
        # A retry is accepted but will not usually succeed: the originals this
        # receipt restores are already consumed, so the preflight refuses with
        # `rollback_blocked` and mutates nothing. `--verify` on this receipt is
        # how an operator confirms the machine really is back at `before`.
        raise RolloutError(
            "receipt_write_failed",
            "the rollback ran but its receipt could not be updated; on-disk status is rolling_back",
            {"rollback": result, "reason": str(exc)},
        ) from exc
    if not result["ok"]:
        raise RolloutError("rollback_incomplete", "rollback did not restore every target")
    return manifest


def run_verify(receipt: Path) -> dict[str, Any]:
    manifest = load_manifest(receipt)
    plan, _ = manifest_plan(manifest)
    applied = manifest.get("status") == "applied"
    drifted: list[str] = []
    # `archive_previous` and `demote_runtime` describe the same path at opposite
    # ends of the swap; each is transient in one direction and is not an
    # end-state assertion there.
    stages = (
        (*plan.durable_stages(), *plan.witnesses)
        if applied
        else (
            *(stage for stage in plan.stages if stage.kind != "demote_runtime"),
            *plan.witnesses,
        )
    )
    for stage in stages:
        expected = stage.after if applied and stage.kind != "witness" else stage.before
        if stage.kind == "witness":
            matches = witness_matches(Path(stage.path), expected)
        else:
            deep = "digest" in expected or expected.get("kind") == "absent"
            matches = state_matches(path_state(Path(stage.path), deep=deep), expected)
        if not matches:
            drifted.append(stage.path)
    return {
        "schema_version": SCHEMA_VERSION,
        "mode": "verify",
        "scope": plan.scope,
        "status": "pass" if not drifted else "drift",
        "mutated": False,
        "receipt_status": manifest.get("status"),
        "expected_state": "after" if applied else "before",
        "verified": len(stages),
        "drifted": sorted(drifted),
    }


def receipt_disposition(root: Path) -> tuple[str, bool]:
    """The receipt's status, and whether it PROVES the root is spent.

    Spent means one exact thing: a readable receipt of this schema whose status
    is `rolled_back`. Everything else - an unknown status, a future schema, a
    truncated file, a receipt that is not even an object - returns False. The
    question is never "is this safe to keep" but "can this be proven useless".
    """
    try:
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "unreadable", False
    if not isinstance(manifest, dict):
        return "unreadable", False
    status = manifest.get("status")
    if not isinstance(status, str):
        return "unreadable", False
    if manifest.get("schema_version") != SCHEMA_VERSION:
        return status, False
    # The receipt must name THIS directory. A manifest copied or moved into
    # another root describes a rollback that happened somewhere else, and
    # cannot license deleting what it now sits inside.
    if manifest.get("backup_root") != str(root):
        return status, False
    return status, status == "rolled_back"


def root_bytes(root: Path) -> int:
    """Size of a backup root, following no symlink out of it."""
    total = 0
    for current, _, files in os.walk(root, followlinks=False):
        for name in files:
            info = (Path(current) / name).lstat()
            if stat.S_ISREG(info.st_mode):
                total += info.st_size
    return total


def assert_prunable(root: Path, backup_base: Path, removed: list[str]) -> None:
    """Refuse anything that is not, right now, a spent direct child."""
    reason = None
    if root.parent != backup_base:
        reason = "not a direct child of the backup base"
    elif root.is_symlink():
        reason = "the root is a symlink"
    elif not root.is_dir():
        reason = "the root is not a directory"
    else:
        status, spent = receipt_disposition(root)
        if not spent:
            reason = f"the receipt no longer proves it spent: {status}"
    if reason is not None:
        raise RolloutError(
            "prune_target_drifted",
            f"refusing to delete a backup root: {root} ({reason})",
            {"removed": removed, "target": str(root)},
        )


def run_backups(backup_base: Path, *, prune: bool, keep: int) -> dict[str, Any]:
    """Inventory the backup roots, and prune only what is provably spent.

    Every install keeps a full copy of the runtime it replaced, and nothing
    ever removed them. Deleting a recovery path is the one mistake this script
    cannot walk back, so the default is a report and the only removable root is
    one whose receipt says `rolled_back` - already reversed, nothing left to
    recover. Anything still rollback-eligible, and anything whose receipt
    cannot be read, is protected and merely counted.
    """
    if keep < 0:
        raise RolloutError("usage", f"--keep must be zero or positive: {keep}")
    if backup_base.is_symlink():
        # Its direct children are somebody else's tree.
        raise RolloutError(
            "backup_base_invalid", f"the backup base is a symlink: {backup_base}"
        )
    entries: list[dict[str, Any]] = []
    for root in sorted(backup_base.iterdir()) if backup_base.is_dir() else []:
        # A symlinked root is never a prune target: following it would delete a
        # tree that lives somewhere else entirely.
        if root.is_symlink():
            entries.append(
                {"root": str(root), "status": "symlink", "bytes": 0, "protected": True}
            )
            continue
        if not root.is_dir():
            continue
        status, spent = receipt_disposition(root)
        entries.append(
            {
                "root": str(root),
                "status": status,
                "bytes": root_bytes(root),
                # Only a receipt that proves itself spent is removable.
                # Unknown status, wrong schema, or an unreadable receipt all
                # mean "cannot prove", which means keep.
                "protected": not spent,
            }
        )
    spent_roots = [entry for entry in entries if not entry["protected"]]
    removable = spent_roots[:-keep] if keep > 0 else spent_roots
    removed: list[str] = []
    if prune:
        # Validate every target before deleting any of them, then validate each
        # one again immediately before its own removal. The inventory above is
        # a read; a receipt can change between that read and this delete.
        for entry in removable:
            assert_prunable(Path(entry["root"]), backup_base, removed)
        for entry in removable:
            root = Path(entry["root"])
            assert_prunable(root, backup_base, removed)
            try:
                shutil.rmtree(root)
            except OSError as exc:
                raise RolloutError(
                    "prune_incomplete",
                    f"a backup root could not be removed: {root}",
                    {"removed": removed, "failed": str(root), "reason": str(exc)},
                ) from exc
            removed.append(str(root))
    return {
        "schema_version": SCHEMA_VERSION,
        "mode": "backups",
        "status": "pruned" if prune else "inventory",
        "mutated": bool(removed),
        "backup_base": str(backup_base),
        "roots": entries,
        "total_bytes": sum(entry["bytes"] for entry in entries),
        "protected_bytes": sum(entry["bytes"] for entry in entries if entry["protected"]),
        "protected": [entry["root"] for entry in entries if entry["protected"]],
        "removable": [entry["root"] for entry in removable],
        "removed": removed,
        "keep": keep,
    }


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Transactional completion-runtime rollout")
    modes = result.add_mutually_exclusive_group(required=True)
    modes.add_argument("--plan", action="store_true", help="render the immutable rollout plan")
    modes.add_argument("--apply", action="store_true", help="apply an exact pre-rendered plan")
    modes.add_argument("--rollback", action="store_true", help="reverse an applied receipt")
    modes.add_argument("--verify", action="store_true", help="read back a receipt against disk")
    modes.add_argument(
        "--backups", action="store_true", help="report backup capacity; prune only spent roots"
    )
    result.add_argument(
        "--prune", action="store_true", help="with --backups, actually remove spent roots"
    )
    result.add_argument(
        "--keep", type=int, default=1, help="spent roots to retain anyway (default 1)"
    )
    result.add_argument("--staging", help="validated staged runtime tree (plan/apply)")
    result.add_argument("--target-root", help="deployed runtime root (plan/apply)")
    result.add_argument("--home", default=None, help="home directory owning the rollout targets")
    result.add_argument("--backup-root", default=None, help="root holding backups and receipts")
    result.add_argument("--plan-hash", help="exact SHA-256 emitted by --plan; required by --apply")
    result.add_argument(
        "--scope",
        choices=VALID_SCOPES,
        default="full",
        help="plan/apply scope (default: full)",
    )
    result.add_argument("--receipt", help="manifest.json path (rollback/verify)")
    result.add_argument(
        "--quiet",
        action="store_true",
        help="print only the plan hash, receipt path, or verify status",
    )
    result.add_argument(
        "--_fail-after-writes", dest="fail_after_writes", type=int, help=argparse.SUPPRESS
    )
    return result


def resolve_inputs(args: argparse.Namespace) -> tuple[Path, Path, Path, Path]:
    if not args.staging or not args.target_root:
        raise RolloutError("usage", "--staging and --target-root are required")
    home = validate_directory(Path(args.home) if args.home else Path.home(), "home")
    staging = validate_directory(Path(args.staging), "the staged runtime tree")
    target_input = Path(args.target_root).expanduser()
    if target_input.is_symlink():
        raise RolloutError("target_validation_failed", "the runtime root may not be a symlink")
    target_root = Path(os.path.abspath(target_input))
    backup_base = (
        Path(os.path.abspath(Path(args.backup_root).expanduser()))
        if args.backup_root
        else target_root.parent / "rollout-backups"
    )
    if args.fail_after_writes is not None:
        account = account_home()
        home_real = Path(os.path.realpath(home))
        target_real = Path(os.path.realpath(target_root))
        if under(home_real, account) or under(target_real, account):
            raise RolloutError(
                "failure_injection_forbidden",
                "failure injection is refused for targets inside the account home",
            )
    return home, target_root, staging, backup_base


def emit(value: object) -> None:
    print(json.dumps(value, indent=2, sort_keys=True))


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    mode = (
        "plan"
        if args.plan
        else "apply"
        if args.apply
        else "rollback"
        if args.rollback
        else "backups"
        if args.backups
        else "verify"
    )
    try:
        if args.prune and mode != "backups":
            raise RolloutError("usage", f"--prune is only valid with --backups, not --{mode}")
        if mode == "backups":
            if not args.backup_root:
                raise RolloutError("usage", "--backups requires --backup-root")
            report = run_backups(
                Path(args.backup_root).expanduser(), prune=args.prune, keep=args.keep
            )
            if args.quiet:
                print(report["total_bytes"])
            else:
                emit(report)
            return 0
        if mode in {"rollback", "verify"}:
            if not args.receipt:
                raise RolloutError("usage", f"--{mode} requires --receipt")
            receipt = Path(args.receipt).expanduser()
            if mode == "verify":
                report = run_verify(receipt)
                if args.quiet:
                    print(report["status"])
                else:
                    emit(report)
                return 0 if report["status"] == "pass" else 1
            manifest = run_rollback(receipt)
            if args.quiet:
                print(manifest["backup_root"])
            else:
                emit(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "mode": mode,
                        "status": "rolled_back",
                        "mutated": True,
                        "receipt": str(receipt),
                        "rollback": manifest["rollback"],
                    }
                )
            return 0
        home, target_root, staging, backup_base = resolve_inputs(args)
        plan = build_plan(home, target_root, staging, scope=args.scope)
        if mode == "plan":
            if args.quiet:
                print(plan.plan_hash)
            else:
                emit(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "mode": mode,
                        "status": "planned",
                        "mutated": False,
                        "plan_hash": plan.plan_hash,
                        "scope": plan.scope,
                        "home": str(home),
                        "target_root": str(target_root),
                        "previous_root": str(plan.previous_root),
                        "owned_roots": list(plan.owned_roots),
                        "inventory": plan.inventory(),
                    }
                )
            return 0
        if not args.plan_hash or len(args.plan_hash) != 64:
            raise RolloutError("plan_hash_required", "--apply requires the exact --plan hash")
        if args.plan_hash != plan.plan_hash:
            raise RolloutError("stale_plan", "the rollout plan changed since it was rendered")
        manifest = run_apply(plan, backup_base, args.fail_after_writes)
        receipt_path = Path(manifest["backup_root"]) / "manifest.json"
        if args.quiet:
            print(receipt_path)
        else:
            emit(
                {
                    "schema_version": SCHEMA_VERSION,
                    "mode": mode,
                    "status": "applied",
                    "mutated": True,
                    "plan_hash": plan.plan_hash,
                    "scope": plan.scope,
                    "receipt": str(receipt_path),
                    "rollback_command": manifest["rollback_command"],
                    "readback_verified": manifest["readback_verified"],
                    "written": manifest["written"],
                }
            )
        return 0
    except RolloutError as exc:
        report = {
            "schema_version": SCHEMA_VERSION,
            "mode": mode,
            "status": "error",
            # `rollback_blocked` is refused by the preflight before any write,
            # so it must not claim a mutation an operator would act on.
            "mutated": exc.code
            in {
                "apply_failed_rolled_back",
                "rollback_incomplete",
                "receipt_write_failed",
                "prune_incomplete",
            },
            "error_code": exc.code,
            "message": str(exc),
        }
        report.update(exc.details)
        print(json.dumps(report, indent=2, sort_keys=True), file=sys.stderr)
        return (
            3
            if exc.code
            in {
                "rollback_incomplete",
                "rollback_blocked",
                "receipt_unwritable",
                "receipt_write_failed",
            }
            else 2
        )
    except OSError as exc:
        # Anything the filesystem refused that the code above did not convert
        # into a RolloutError. A raw traceback on stderr is not a contract an
        # operator or a script can act on, and exiting 1 through the default
        # handler is indistinguishable from `--verify` reporting drift.
        print(
            json.dumps(
                {
                    "schema_version": SCHEMA_VERSION,
                    "mode": mode,
                    "status": "error",
                    # This escaped every stage-level handler, so whether it
                    # landed before or after a write is genuinely unknown.
                    # `mutated` is a bool in every other report and operators
                    # branch on it, so report the unsafe assumption rather
                    # than widen the type: investigate, do not assume clean.
                    "mutated": True,
                    "error_code": "filesystem_error",
                    "message": str(exc),
                },
                indent=2,
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
