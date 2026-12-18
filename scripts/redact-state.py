#!/usr/bin/env python3
"""Redact credential-like strings from the completion store without printing them."""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_completion.util import atomic_write_json, redact_preserve  # noqa: E402


def scrub(value):
    if isinstance(value, str):
        return redact_preserve(value)
    if isinstance(value, list):
        return [scrub(item) for item in value]
    if isinstance(value, dict):
        return {key: scrub(item) for key, item in value.items()}
    return value


def main() -> int:
    root = Path(os.environ.get("AGENT_COMPLETION_STATE_DIR", "~/.agent-completion")).expanduser()
    database = root / "completion.sqlite3"
    changed = 0
    if database.is_file():
        connection = sqlite3.connect(database)
        try:
            connection.execute("BEGIN IMMEDIATE")
            for table, key in (("active_contracts", "session_key"), ("contract_history", "contract_id"), ("events", "id")):
                for row_key, payload in connection.execute(f"SELECT {key}, payload_json FROM {table}").fetchall():
                    try:
                        parsed = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    encoded = json.dumps(scrub(parsed), sort_keys=True)
                    if encoded != payload:
                        connection.execute(f"UPDATE {table} SET payload_json=? WHERE {key}=?", (encoded, row_key))
                        changed += 1
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()
        database.chmod(0o600)
    for directory in (root / "active", root / "history"):
        for path in directory.glob("*.json"):
            parsed = json.loads(path.read_text(encoding="utf-8"))
            cleaned = scrub(parsed)
            if cleaned != parsed:
                atomic_write_json(path, cleaned)
                changed += 1
    events = root / "events.jsonl"
    if events.is_file():
        lines = []
        event_changed = False
        for line in events.read_text(encoding="utf-8").splitlines():
            parsed = json.loads(line)
            cleaned = scrub(parsed)
            event_changed = event_changed or cleaned != parsed
            lines.append(json.dumps(cleaned, sort_keys=True))
        if event_changed:
            temporary = events.with_suffix(".jsonl.tmp")
            temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
            temporary.chmod(0o600)
            os.replace(temporary, events)
            changed += 1
    print(json.dumps({"ok": True, "records_or_files_changed": changed}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
