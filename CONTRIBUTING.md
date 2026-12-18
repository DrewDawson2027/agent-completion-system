# Contributing

## Day-one path

1. Read `README.md` and `ARCHITECTURE.md`.
2. Install pinned verification dependencies with
   `python3 -m pip install '.[dev]'`.
3. Run `make release-verify`.
4. Use `PYTHONPATH=src python3 -B -m agent_completion.cli doctor` for a
   source-tree integrity check.

These commands are offline and do not mutate live runtime state. Installation,
baselining, LaunchAgent activation, queue disposition changes, authenticated
actions, and publishing are operational steps with separate ownership and
approval boundaries.

## Changing behavior

Add a failing targeted regression first, implement the narrow invariant, rerun
the target, then run the complete release gate. Preserve dirty user work and
never edit `~/.agent-completion/runtime` directly.

When the change affects deployment or health, prove the installed path after
source verification and keep a rollback snapshot. When it affects external
actions, test rejection paths for broad, stale, replayed, mismatched, or
already-consumed approval.
