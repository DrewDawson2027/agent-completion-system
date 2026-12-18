<div align="center">

# Agent Completion System

[![CI](https://github.com/DrewDawson2027/agent-completion-system/actions/workflows/ci.yml/badge.svg)](https://github.com/DrewDawson2027/agent-completion-system/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-0f766e.svg)](LICENSE)

[**Quick Start**](#quick-start) · [**How It Works**](#how-it-works) · [**Proof**](#proof) · [**Layout**](#repository-layout)

</div>

---

> A completion gate for AI coding agents.
>
> Turns each real request into a list of requirements, and lets the agent report success only once every requirement has evidence attached.

---

## The Problem

AI coding agents are good at doing the work and much worse at knowing when it is finished. A confident final message reads like proof even when nothing checked it:

```text
requirement dropped    -> agent says "done" with one item never touched
check never ran        -> "tests pass" when no test command was executed
self-grading           -> the agent that built it also approves it
context runs out       -> open items vanish when the session compacts
one good score         -> a failed correctness check gets averaged away
```

To size it, I went through the local logs of the four agent tools I use: 1,411 Codex runs, 118 Claude Code sessions and 514 sessions in two other agents (Hermes and Aside). In 969 Codex cases the agent was required to write a short routing note before finishing, and it skipped that note 778 times, an 80% miss rate. A clearly written rule was not enough, because nothing stopped the agent from finishing without following it.

## The Solution

The gate's response, shortened (illustrative wording):

```text
agent > Task complete. All requirements are implemented and tested.

→ BLOCKED: 2 required items have no evidence.
→   R3 "run the migration test"  : no command result recorded
→   R5 "update the API docs"     : no file change bound to it
→ Record evidence or end the task as blocked or failed. Success is not available yet.
```

The system sits between the agent and its final answer. Quick questions take a light path; real work gets a contract, an append-only evidence ledger and a hook that sends the agent back if anything required is still unproven.

---

## Quick Start

macOS or Linux, Python 3.11+. Everything runs against temporary fixtures and never touches an existing agent configuration.

```bash
git clone https://github.com/DrewDawson2027/agent-completion-system.git
cd agent-completion-system
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
make test
```

The package installs an `agent-completion` command:

```bash
agent-completion --help
```

Installing the live hooks is a separate, deliberate step: `scripts/install-health-runtime` stages the runtime under `~/.agent-completion/runtime` and wires the Codex, Claude Code and Hermes hook entry points in one reversible transaction. Run it with `--check` first and read [ARCHITECTURE.md](ARCHITECTURE.md).

## How It Works

1. **Sort the request.** Each prompt is classified (code feature, research, writing, external action and so on, see `src/agent_completion/task_packs/`). Trivial and informational turns are exempt.
2. **Write a contract.** Substantive work gets requirements, the check each one needs, a risk tier and the allowed endings: success, blocked or failed.
3. **Record evidence.** Command results, file changes and reviews are bound to requirements in a SQLite (WAL) store that only grows.
4. **Gate the finish.** When the agent tries to end, the hook compares its final message with the ledger and blocks success while any required item is unproven.
5. **Carry state forward.** Open items survive context compaction and session restarts instead of disappearing.

| Failure | What the system does |
| --- | --- |
| A requirement gets dropped | Any open required item blocks the final answer |
| Success claimed without proof | The check stays unproven until evidence is attached |
| The agent grades its own work | A reviewer with the same identity as the builder is rejected |
| The session runs out of context | Open items carry into the next session |
| One strong score hides a failed check | Correctness is scored on its own and can't be averaged away |

Adapters cover Codex (primary), Claude Code, Hermes and Aside, each through that harness's own hook format.

## Proof

| Surface | Result |
| --- | --- |
| Test suite (`make test`) | `488 passed, 2 skipped` on an installed host; 5 host-integration tests skip on clean CI |
| Contracts written on my own work since July 2026 | `7,502` |
| Requirements tracked | `585,899` |
| "Done" claims rejected for missing evidence | `7,056` |
| Agent sessions audited to size the problem | `2,043` |

The contract and rejection counts come from the live store on my machine; the store itself is private and not part of this repository.

## Repository Layout

```text
src/agent_completion/   kernel, contract models, store, CLI, harness adapters
runtime/                hook entry points the installer stages for each harness
scripts/                installer, health monitor, rollout and audit tools
schemas/                JSON schemas for contracts, evidence and manifests
task-packs/             per-task-class requirement templates
tests/                  unit, regression and cross-harness conformance tests
```

## Status and Scope

- Built from July 2026 on. I designed it and directed the build with Codex and Claude Code, and run it daily on my own agent work.
- Single-user and local by design: cooperative same-user consent, no network service, no telemetry.
- The launchd plist in `runtime/` and `project.manifest.json` use `/Users/you` placeholders; change them for your machine before installing.

## License

MIT. See [LICENSE](LICENSE).
