"""Recoverable, plan-bound repair of history written before the archive rule existed.

The first version of this was rejected, and the rejection was right. Its plan hash was
taken over `[contract_id, errors]`, so an authorisation survived any change to the record
it authorised: flip a candidate's `terminal_state` from `success` to `blocked` and the
error list — and therefore the hash — is identical. A human who reviewed a plan describing
2194 records could have that approval spent on 2194 different records. The whole point of
asking for the hash back was to bind the approval to what was reviewed, and it bound
nothing.

So the plan now hashes the **complete canonical before-state and the complete intended
after-state** of every candidate, plus both storage digests. Any change to any field of
any candidate invalidates it. Three further things the rejection asked for, each because
2194 durable records is past the size where "it worked on my machine" is a plan:

* **Preflight the whole batch before the first write.** Every candidate is re-read and
  re-digested; one divergence aborts with nothing mutated. A repair that fails halfway
  through because record 1400 moved is a worse outcome than one that never started.
* **Say when the two copies disagree.** The DB row and the `history/<id>.json` file are
  separate writes, and nothing before this compared them. If they disagree, repair stops:
  choosing which copy is true is an adjudication, and this module exists precisely because
  inventing adjudications is what went wrong the first time.
* **Be recoverable.** Backup, manifest, per-record journal, post-write readback, and
  deterministic resume and rollback. `rewrite_archived_contract` writes the DB and then
  the file; calling that "together" was wishful. It is now a two-step whose intermediate
  states are all on disk and all recoverable.

That third bullet was then rejected too, and again the rejection was right. Recovery asked
the journal which records were finished, and a process that dies after the write lands but
before the `done` line is flushed leaves a record the journal calls unfinished and the disk
calls repaired. Resume put it back in the remaining list, where preflight refused it as
changed; rollback skipped it as never written. One record, durably repaired, that neither
path would touch — while the test claimed recoverability because the journal could *name*
it. Naming a record is not reconciling it.

Recovery therefore classifies every record this run touched by re-reading **both durable
copies** and comparing them to the two states the plan named. Both agreeing on the intended
state means applied; both agreeing on the recorded state means still to do; anything else —
copies disagreeing, or agreeing on neither — is a torn write or someone else's edit, and
stops the recovery with per-record evidence on disk rather than a guess.

Receipts identify records by `record_ref` — `sha256(contract_id)[:16]` — never the raw id,
and never carry a payload.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .models import archived_contract_errors
from .util import atomic_write_json, safe_id, sha256_text, utc_now

#: Bumped when the manifest/journal layout changes in a way a resume must notice.
REPAIR_FORMAT_VERSION = 1

REPAIR_RESOLUTION = "archived before the resolution rule existed"

#: How a record's two durable copies compare to the states the plan named.
APPLIED = "applied"
REMAINING = "remaining"
UNRECONCILED = "unreconciled"


class RepairPlanStale(RuntimeError):
    """The history moved between the dry run and the apply. Nothing was written."""


class RepairBlocked(RuntimeError):
    """Something must be decided by a human before any repair can run."""


class RepairReadbackFailed(RuntimeError):
    """A record was written and did not read back as the plan said it would."""


class RepairUnreconciled(RuntimeError):
    """A record is in neither the state the plan recorded nor the one it intended.

    Deliberately not a `RepairBlocked`: a caller catching that one is handling "a human must
    choose which copy is true before this can start", and this is "a write may have torn
    half-way and nothing here can tell". Sharing an exception would let a test for one pass
    on the other, which is how the check it replaced went unnoticed.
    """


def canonical(record: dict[str, Any]) -> str:
    return json.dumps(record, sort_keys=True, separators=(",", ":"))


def digest(record: dict[str, Any] | None) -> str | None:
    return None if record is None else sha256_text(canonical(record))


def record_ref(contract_id: str) -> str:
    """A stable handle for a record that is not the record's identifier."""
    return safe_id(contract_id, "contract")


def repaired(record: dict[str, Any]) -> dict[str, Any]:
    """The record this repair intends to write. Pure, so the plan can hash it.

    It resolves only what it can know. A record frozen while active becomes `detached`
    with a resolution naming why, never a guess at what the run would have concluded, and
    `terminal_state` — the run's own claim — is copied through untouched.
    """
    after = dict(record)
    if after.get("status") not in {"closed", "suspended", "superseded", "detached"}:
        after["status"] = "detached"
        after["lifecycle_resolution"] = REPAIR_RESOLUTION
    after["completion_certified"] = after.get("status") == "closed"
    return after


class ArchiveRepair:
    """Plans and applies the repair. Holds raw ids internally, emits refs."""

    def __init__(self, store: Any) -> None:
        self.store = store
        self.repair_root = Path(store.root) / "repair"

    # ---------------------------------------------------------------- planning

    def _both_copies(self, contract_id: str) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        from_db = self.store.archived_contract(contract_id)
        from_file = self.store.archived_contract_file(contract_id)
        return from_db, from_file

    def plan(self) -> dict[str, Any]:
        """Read every archived record from both stores and describe the intended repair."""
        candidates: list[dict[str, Any]] = []
        divergent: list[dict[str, Any]] = []
        for record in self.store.list_archived_contracts():
            contract_id = str(record.get("contract_id") or "")
            errors = archived_contract_errors(record)
            if not errors:
                continue
            from_db, from_file = self._both_copies(contract_id)
            if from_db is None:
                # The listing came from the DB, so this is a race, not a state.
                raise RepairBlocked(f"record vanished mid-plan: {record_ref(contract_id)}")
            before_digest = digest(from_db)
            file_digest = digest(from_file)
            entry = {
                "record_ref": record_ref(contract_id),
                "contract_id": contract_id,
                "errors": errors,
                "before_digest": before_digest,
                "file_digest": file_digest,
                "after_digest": digest(repaired(from_db)),
                "status_before": from_db.get("status"),
                "terminal_state_before": from_db.get("terminal_state"),
            }
            if file_digest != before_digest:
                entry["divergence"] = "file_missing" if from_file is None else "file_differs_from_db"
                divergent.append(entry)
            else:
                candidates.append(entry)
        candidates.sort(key=lambda item: item["record_ref"])
        divergent.sort(key=lambda item: item["record_ref"])
        plan_hash = sha256_text(json.dumps(
            {
                "version": REPAIR_FORMAT_VERSION,
                # `file_digest` is deliberately absent: a candidate is precisely a record
                # whose two copies agree, so it is `before_digest` again. It stays on the
                # entry because preflight compares it, and in the divergent list because
                # there it is the thing that differs.
                "candidates": [
                    [c["record_ref"], c["errors"], c["before_digest"], c["after_digest"]]
                    for c in candidates
                ],
                "divergent": [[d["record_ref"], d["divergence"], d["before_digest"],
                               d["file_digest"]] for d in divergent],
            },
            sort_keys=True,
        ))
        by_reason: dict[str, int] = {}
        for item in candidates + divergent:
            for error in item["errors"]:
                key = error.split(":")[0]
                by_reason[key] = by_reason.get(key, 0) + 1
        return {
            "version": REPAIR_FORMAT_VERSION,
            "plan_hash": plan_hash,
            "candidates": candidates,
            "divergent": divergent,
            "candidates_by_reason": dict(sorted(by_reason.items())),
        }

    # ---------------------------------------------------------------- applying

    def _repair_dir(self, repair_id: str) -> Path:
        return self.repair_root / repair_id

    def _journal_path(self, repair_id: str) -> Path:
        return self._repair_dir(repair_id) / "journal.jsonl"

    def _journal(self, repair_id: str, **fields: Any) -> None:
        path = self._journal_path(repair_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"at": utc_now(), **fields}, sort_keys=True) + "\n")
            handle.flush()

    def _journal_entries(self, repair_id: str) -> list[dict[str, Any]]:
        path = self._journal_path(repair_id)
        if not path.is_file():
            return []
        entries = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                entries.append(json.loads(line))
        return entries

    def _durable_state(self, entry: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        """Say what happened to a record by reading it, never by reading the journal.

        The journal records what this repair *meant* to do and how far it got saying so. A
        process that dies between the write landing and the `done` line being flushed leaves
        a record that is fully repaired and journalled as unfinished — and classifying on
        that marker strands exactly that record, which is the rejection that produced this
        function. The durable copies are the only thing that knows.

        Both copies must agree *and* match one of the two states the plan named. A record
        whose copies disagree is a torn write; one matching neither is somebody else's edit
        or damage. Neither is something to guess at, so both fail closed.
        """
        from_db, from_file = self._both_copies(entry["contract_id"])
        found_db, found_file = digest(from_db), digest(from_file)
        if found_db == found_file == entry["after_digest"]:
            state = APPLIED
        elif found_db == found_file == entry["before_digest"]:
            state = REMAINING
        else:
            state = UNRECONCILED
        return state, {
            "record_ref": entry["record_ref"],
            "expected_before": entry["before_digest"],
            "expected_after": entry["after_digest"],
            "found_database": found_db,
            "found_file": found_file,
            "copies_agree": found_db == found_file,
        }

    def _fail_closed(self, repair_id: str, stranded: list[dict[str, Any]], *,
                     during: str) -> None:
        """Write down everything a human would need, then refuse to touch anything.

        An exception says a recovery stopped; it does not say what to look at. The evidence
        names, per record, both digests that were expected and both that were found, so the
        decision is made by someone who can see more than these two files.
        """
        path = self._repair_dir(repair_id) / "manual-recovery.json"
        atomic_write_json(path, {
            "version": REPAIR_FORMAT_VERSION,
            "repair_id": repair_id,
            "written_at": utc_now(),
            "during": during,
            "reason": "these records match neither the state the plan recorded nor the "
                      "state it intended, or their two durable copies disagree",
            "records": stranded,
        })
        self._journal(repair_id, step="manual_recovery", during=during,
                      record_refs=[record["record_ref"] for record in stranded])
        raise RepairUnreconciled(
            f"{len(stranded)} record(s) cannot be classified from their durable copies; "
            f"{during} wrote nothing. Evidence: {path}"
        )

    def _preflight(self, entries: list[dict[str, Any]]) -> None:
        """Re-read every record and refuse the batch if any one of them moved.

        Deliberately a separate pass over the whole list rather than a check inside the
        write loop: the guarantee is that a divergence costs zero writes, and a check
        interleaved with writes cannot offer that.
        """
        for entry in entries:
            from_db, from_file = self._both_copies(entry["contract_id"])
            if digest(from_db) != entry["before_digest"]:
                raise RepairPlanStale(f"record changed since the plan: {entry['record_ref']}")
            if digest(from_file) != entry["file_digest"]:
                raise RepairPlanStale(f"file copy changed since the plan: {entry['record_ref']}")

    def _write_one(self, repair_id: str, entry: dict[str, Any]) -> None:
        """Write one record, having re-checked it at the last moment it can be re-checked.

        The batch was authorised against a plan, but a long batch is not instantaneous: this
        is the only point that can see a record change while the run is in progress, so it
        re-reads both copies and refuses on either the state it started from or the result
        it was going to produce.
        """
        from_db, from_file = self._both_copies(entry["contract_id"])
        if digest(from_db) != entry["before_digest"]:
            raise RepairPlanStale(f"record changed mid-batch: {entry['record_ref']}")
        if digest(from_file) != entry["file_digest"]:
            raise RepairPlanStale(f"file copy changed mid-batch: {entry['record_ref']}")
        after = repaired(from_db)
        if digest(after) != entry["after_digest"]:
            raise RepairPlanStale(f"intended result changed: {entry['record_ref']}")
        self._journal(repair_id, record_ref=entry["record_ref"], step="intent",
                      before_digest=entry["before_digest"], after_digest=entry["after_digest"])
        self.store.rewrite_archived_contract(after)
        self._readback(entry["record_ref"], entry["contract_id"], entry["after_digest"])
        self._journal(repair_id, record_ref=entry["record_ref"], step="done",
                      after_digest=entry["after_digest"])

    def _readback(self, ref: str, contract_id: str, expected: str) -> None:
        from_db, from_file = self._both_copies(contract_id)
        actual_db, actual_file = digest(from_db), digest(from_file)
        if actual_db != expected:
            raise RepairReadbackFailed(f"database copy is not what was written: {ref}")
        if actual_file != expected:
            raise RepairReadbackFailed(f"file copy is not what was written: {ref}")

    def apply(self, *, plan_hash: str, repair_id: str) -> dict[str, Any]:
        """Repair the batch, having first written everything needed to undo it."""
        if not repair_id or "/" in repair_id or repair_id.startswith("."):
            raise ValueError(f"unsafe repair id: {repair_id!r}")
        directory = self._repair_dir(repair_id)
        if directory.exists():
            raise ValueError(f"repair id already used: {repair_id}")
        current = self.plan()
        if plan_hash != current["plan_hash"]:
            raise RepairPlanStale("plan hash does not match the current history; re-run the dry run")
        if current["divergent"]:
            raise RepairBlocked(
                f"{len(current['divergent'])} record(s) disagree between the database and the "
                "history file; deciding which copy is true is not this module's call"
            )
        # No separate preflight pass here: `self.plan()` two lines up already re-read every
        # record from both stores, and the hash comparison already aborted the batch before
        # any write. A second identical pass would only be reassuring. The window it cannot
        # close — a record changing after the plan and before its own write — is closed
        # per-record in `_write_one`, which is the only place that can see it.
        entries = current["candidates"]

        directory.mkdir(parents=True, exist_ok=True)
        directory.chmod(0o700)
        backup_dir = directory / "backup"
        for entry in entries:
            from_db, _ = self._both_copies(entry["contract_id"])
            atomic_write_json(backup_dir / f"{entry['record_ref']}.json", from_db)
        atomic_write_json(directory / "manifest.json", {
            "version": REPAIR_FORMAT_VERSION,
            "repair_id": repair_id,
            "created_at": utc_now(),
            "plan_hash": plan_hash,
            "record_count": len(entries),
            "records": [
                {k: entry[k] for k in ("record_ref", "errors", "before_digest",
                                       "file_digest", "after_digest")}
                for entry in entries
            ],
        })
        self._journal(repair_id, step="begin", plan_hash=plan_hash, record_count=len(entries))
        return self._drain(repair_id, entries, resumed=False)

    def resume(self, repair_id: str) -> dict[str, Any]:
        """Finish an interrupted apply, deciding what happened from the records themselves.

        The version this replaces asked the journal which records were done and preflighted
        the rest against their before-state. A record written durably a moment before the
        process died carries an `intent` and no `done`, so it was put back in the remaining
        list and preflight refused it — the run could be neither finished nor undone, while
        the journal cheerfully identified the record it could not help with.

        So every record this run touched is now classified by re-reading both copies.
        Records it never touched keep the ordinary staleness check, because nothing this run
        did can explain a change to them, and "the plan is stale, re-plan" is a different
        instruction from "a write may have torn".
        """
        manifest = self._manifest(repair_id)
        journal = self._journal_entries(repair_id)
        if any(entry.get("step") in {"rollback_intent", "rolled_back", "rollback_complete"}
               for entry in journal):
            # Resuming would re-apply what the rollback deliberately undid, spending an
            # authorisation that has already been spent and reversed.
            raise RepairBlocked(f"this repair was rolled back; plan a new one: {repair_id}")
        started = {e["record_ref"] for e in journal if e.get("step") == "intent"}
        finished = {e["record_ref"] for e in journal if e.get("step") == "done"}
        index = self._ref_index()
        entries = [dict(record, contract_id=self._contract_id_for(record["record_ref"], index))
                   for record in manifest["records"]]
        self._preflight([e for e in entries if e["record_ref"] not in started])
        applied: list[dict[str, Any]] = []
        remaining: list[dict[str, Any]] = []
        stranded: list[dict[str, Any]] = []
        for entry in entries:
            ref = entry["record_ref"]
            if ref not in started:
                remaining.append(entry)
                continue
            state, evidence = self._durable_state(entry)
            evidence["journal_step"] = "done" if ref in finished else "intent"
            if state == APPLIED:
                applied.append(entry)
            elif state == REMAINING and ref not in finished:
                remaining.append(entry)
            else:
                # Either the copies disagree, or a record this run read back after writing
                # is no longer what it wrote. A record it verified and someone else then
                # reverted must not be quietly repaired again on an authorisation that was
                # already spent on it.
                stranded.append(evidence)
        if stranded:
            self._fail_closed(repair_id, stranded, during="resume")
        for entry in applied:
            if entry["record_ref"] not in finished:
                # It was written; the process died before it could say so. Say so now, so
                # the receipt and any later rollback see a repair, not a gap.
                self._journal(repair_id, record_ref=entry["record_ref"], step="done",
                              after_digest=entry["after_digest"], reconciled=True)
        self._journal(repair_id, step="resume", remaining=len(remaining))
        result = self._drain(repair_id, remaining, resumed=True)
        result["already_done"] = len(applied)
        return result

    def _drain(self, repair_id: str, entries: list[dict[str, Any]], *,
               resumed: bool) -> dict[str, Any]:
        applied = 0
        try:
            for entry in entries:
                self._write_one(repair_id, entry)
                applied += 1
        except Exception as error:
            self._journal(repair_id, step="failed", applied=applied, error=type(error).__name__)
            self._write_receipt(repair_id, outcome="failed", applied=applied, resumed=resumed)
            raise
        self._journal(repair_id, step="complete", applied=applied)
        return self._write_receipt(repair_id, outcome="complete", applied=applied, resumed=resumed)

    def _manifest(self, repair_id: str) -> dict[str, Any]:
        path = self._repair_dir(repair_id) / "manifest.json"
        if not path.is_file():
            raise ValueError(f"no such repair: {repair_id}")
        return json.loads(path.read_text(encoding="utf-8"))

    def _ref_index(self) -> dict[str, str]:
        """ref -> raw id, built once.

        Resolving a ref by scanning history is correct and quadratic: `resume` and
        `rollback` each call it per record, and on the live set that is 2196 full loads of
        2971 records. A recovery path that cannot finish is not a recovery path.
        """
        return {record_ref(str(record.get("contract_id") or "")):
                str(record.get("contract_id") or "")
                for record in self.store.list_archived_contracts()}

    def _contract_id_for(self, ref: str, index: dict[str, str] | None = None) -> str:
        """Recover the raw id for a ref without ever storing one in the repair artifacts."""
        contract_id = (index if index is not None else self._ref_index()).get(ref)
        if contract_id is None:
            raise RepairPlanStale(f"record is gone: {ref}")
        return contract_id

    def _write_receipt(self, repair_id: str, *, outcome: str, applied: int,
                       resumed: bool) -> dict[str, Any]:
        manifest = self._manifest(repair_id)
        done = {e["record_ref"] for e in self._journal_entries(repair_id) if e.get("step") == "done"}
        rolled = {e["record_ref"] for e in self._journal_entries(repair_id)
                  if e.get("step") == "rolled_back"}
        receipt = {
            "version": REPAIR_FORMAT_VERSION,
            "repair_id": repair_id,
            "written_at": utc_now(),
            "plan_hash": manifest["plan_hash"],
            "outcome": outcome,
            "resumed": resumed,
            "record_count": manifest["record_count"],
            "applied": applied,
            "records": [
                {
                    "record_ref": record["record_ref"],
                    "errors": record["errors"],
                    "before_digest": record["before_digest"],
                    "after_digest": record["after_digest"],
                    "state": ("rolled_back" if record["record_ref"] in rolled
                              else "repaired" if record["record_ref"] in done else "untouched"),
                }
                for record in manifest["records"]
            ],
            "raw_contract_ids_reported": False,
        }
        atomic_write_json(self._repair_dir(repair_id) / "receipt.json", receipt)
        return receipt

    # ---------------------------------------------------------------- rollback

    def rollback(self, repair_id: str) -> dict[str, Any]:
        """Put every record this repair durably wrote back to the bytes the backup holds.

        Which records those are is decided by reading them. The version this replaces asked
        the journal for its `done` markers, so a record written a moment before the process
        died — an `intent` with no `done` — was skipped by the one operation most needed to
        reach it, and the rollback reported success having restored nothing.

        Every record is classified before anything is written, so a batch holding one record
        nobody can classify costs zero restores. A record this run verified after writing and
        someone else has since edited is left alone and reported: that change is provably not
        this run's, and overwriting it would be a second incident rather than a recovery.
        """
        manifest = self._manifest(repair_id)
        journal = self._journal_entries(repair_id)
        started = {e["record_ref"] for e in journal if e.get("step") == "intent"}
        finished = {e["record_ref"] for e in journal if e.get("step") == "done"}
        backup_dir = self._repair_dir(repair_id) / "backup"
        index = self._ref_index()
        to_restore: list[dict[str, Any]] = []
        stranded: list[dict[str, Any]] = []
        skipped_refs: list[str] = []
        untouched = 0
        for record in manifest["records"]:
            ref = record["record_ref"]
            if ref not in started:
                untouched += 1  # never written, so there is nothing to put back
                continue
            entry = dict(record, contract_id=self._contract_id_for(ref, index))
            state, evidence = self._durable_state(entry)
            evidence["journal_step"] = "done" if ref in finished else "intent"
            if state == APPLIED:
                to_restore.append(entry)
            elif state == REMAINING:
                untouched += 1  # the write never landed, or a rollback already put it back
            elif ref in finished:
                skipped_refs.append(ref)
            else:
                stranded.append(evidence)
        if stranded:
            self._fail_closed(repair_id, stranded, during="rollback")
        for ref in skipped_refs:
            self._journal(repair_id, record_ref=ref, step="rollback_skipped",
                          reason="record changed after the repair")
        restored = 0
        for entry in to_restore:
            ref = entry["record_ref"]
            original = json.loads((backup_dir / f"{ref}.json").read_text(encoding="utf-8"))
            if digest(original) != entry["before_digest"]:
                raise RepairBlocked(f"backup does not match the manifest: {ref}")
            self._journal(repair_id, record_ref=ref, step="rollback_intent")
            self.store.restore_archived_contract(original)
            self._readback(ref, entry["contract_id"], entry["before_digest"])
            self._journal(repair_id, record_ref=ref, step="rolled_back")
            restored += 1
        self._journal(repair_id, step="rollback_complete", restored=restored,
                      skipped=len(skipped_refs))
        receipt = self._write_receipt(repair_id, outcome="rolled_back", applied=restored,
                                      resumed=False)
        receipt["restored"] = restored
        receipt["skipped"] = len(skipped_refs)
        receipt["untouched"] = untouched
        return receipt
