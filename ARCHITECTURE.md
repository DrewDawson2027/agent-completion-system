# Architecture

## Authority and runtime

This repository is the only editable authority. The installer atomically stages
`scripts/`, `src/`, `schemas/`, `task-packs/`, and `runtime/` beneath
`~/.agent-completion/runtime`. Live hooks import that deployed tree. The
installer retains the immediately previous tree at
`~/.agent-completion/runtime.previous` for bounded rollback.

Codex is the primary harness. Claude, Hermes, and Aside adapters preserve
compatibility and safety boundaries, but they do not substitute for Codex hook,
doctor, control-plane, or installed-runtime proof.

## Completion kernel

The strict kernel converts each substantive request into requirements, hard
gates, evidence bindings, action transactions, and an explicit terminal state.
SQLite in WAL mode is the operational store; JSON projections and reports are
derived evidence. Stored unfinished history is reconciled into immutable
inactive lifecycle records rather than deleted or certified as success.

### Task consent and attempt identity

SQLite/WAL is also the sole authority for cooperative same-UID task consent.
A grant is keyed by a kernel-issued `grant_id`, stable `logical_task_id`, and
SHA-256 of one schema-owned canonical scope. Canonicalization accepts only the
declared fields, requires a real absolute Git repository root, normalizes
project-relative paths, sorts and deduplicates set-valued fields, rejects
Unicode, case, hard-link, symlink, overlap, and escape ambiguity, and requires
an explicit zero gated-effects declaration. It uses exact equality, never
semantic similarity.

The grant lifecycle (`active`, `revoked`, `expired`, `closed`) is independent of
attempt lifecycle. Every worker dispatch, retry, replacement, or compacted
continuation registers a new auditable attempt containing hashed runtime and
checkout identity plus its role, model, effort, generations, and immutable Git
base. Grant issuance and attempt continuation each require their own exactly
parsed active user-prompt intent bound to the logical task and scope digest.
Registration verifies the checkout's real Git common directory, branch, HEAD,
tree, and clean status against a kernel-owned Git base policy captured from the
approved canonical repository. The policy fixes the attached canonical ref and
commit/tree, Git common-directory and object-store topology/identity/config,
required merge base, and a zero-behind descendant-only divergence rule. The
object-store config digest is a canonical serialization of effective local and
worktree entries that govern repository format or object lookup, plus expanded
`include`/`includeIf` directives and canonical source provenance. Raw entries
are ephemeral and only the digest is persisted. System/global config and
ambient `GIT_*` config injection are isolated; command scope is fixed and
validated.

Verification disables replacement semantics and lazy fetch, rejects replace
refs, grafts, shallow repositories, object-directory environment overrides,
alternates, effective partial-clone/promisor configuration, promisor objects,
and unbound linked-worktree or config-source indirection, requires all objects
to exist, and double-reads canonical, object-store, configuration, and worktree
state to detect cooperative races. A moved/deleted anchor,
unrelated/orphan/behind/diverged history, alternate object topology, malformed
config capture, or caller-weakened policy fails closed. Git verification uses
the fixed platform `/usr/bin/git` binary with terminal prompting disabled, so a
caller-controlled `PATH` cannot substitute the history verifier.

New registration and transition into active running work require the live
canonical ref to remain at its captured anchor. Existing attempts remain
structurally auditable and may record a terminal outcome after that ref moves;
this does not restore continuation authority.

Each continuation is created only after its grant and carries a database-issued
sequence and integrity digest over the exact grant ID, version, nonce, creation
and issuance order, origin approval event/prompt, scope, Git policy, and its own
contract/prompt identity. Registration transactionally classifies that
continuation as unbound, an exact idempotent replay, or already bound to a
distinct attempt. It then checks the active grant, expiry, expected revision,
policy-bound base, and exact initial lifecycle before inserting the sole
binding and advancing the grant revision. Bounded retry covers SQLite
connection, begin, reads, writes, commit, and rollback without exposing raw lock
errors. Authority rows carry a digest of the complete canonical payload and
every redundant SQL field is compared at load. Every grant authority read or
mutation validates the complete linked-attempt graph, including physical
continuation columns and uniqueness. The store owns the attempt
transition graph and validates exact fields, timestamps, terminal state, and
immutable bindings before and after transitions as well as on migration,
registration, read, list, and closure reconciliation. Schema-v1 authority is
upgraded atomically through schema v2 to v3 only when every legacy grant,
continuation, and attempt is valid, causal, unambiguous, and within that
least-authority Git policy. Unconsumed legacy continuations are not upgraded
into new authority.

A safe attempt failure, including honest non-success closure of its
continuation contract, does not consume or demote the grant. The standalone
approval contract is only the issuance origin and cannot close its own grant.
Certified success closes continuity only when the successful contract is linked
to a registered continuation attempt; explicit close/revoke/expiry remain
monotonic terminal paths. Adapters consume this authority; they cannot mint or
weaken it. JSON and hook receipts are projections, not a second consent store.

The grant permits only enumerated local reversible classes. Any changed or
ambiguous scope—or any external, destructive, credential/account, payment,
publication, production/deployment, signing, legal, or irreversible effect—must
take a separately authorized path.

### Gated action transactions

External actions follow one transaction:

```text
inspect -> preview -> identity assertion -> exact payload approval
-> execute -> independent readback -> rollback or receipt
```

Approval is expiring and bound to the exact logical effect: action type, channel,
identity, target, canonical payload, expected readback, logical task, and any
allowlisted provider idempotency contract/key. Consuming approval issues one
single-use execution lease. Before execution, that exact transaction and lease
are claimed by one hashed tool-invocation token; post-tool recording must match
all three. Each execution attempt is recorded against its own lease, and a
successful independently fetched readback closes the effect.

An uncertain execution has no automatic resend path. The same unexpired,
unchanged transaction can issue one more lease only through the singular trusted
retry verifier injected by the embedding runtime. Its immutable request binds
the transaction, logical-effect digest, exact payload, prior lease, canonical
digest and timestamp of the complete prior execution attempt, and exact provider
idempotency contract/key. The configured verifier fetches its fixed provider or
readback source and returns a typed observation echoing the request plus a fresh
observation time, exact conclusion, and provider-response/readback digest. The
kernel checks every field, records verifier/source provenance, and issues one
lease. Timeouts and unknown outcomes are recorded as uncertain. Any missing
configured verifier, caller-authored evidence, changed effect data, verified
readback, expiry, already-used lease, or non-idempotent ambiguous result fails closed
and requires fresh user-bound authority.

Aside's verified browser path adds a narrower mediated boundary:

```text
typed browser request -> local policy gate -> controlled Aside executor
-> independent readback -> private hash-only receipt
```

The controlled executor supports read-only research and draft previews. It
generates allowlisted REPL code locally and never accepts model-supplied JavaScript.
Its live implementation has no click/fill/submit path. Vendor-native autonomous
execution and live approved mutations remain unsupported until Aside exposes a
blockable hook or a separately reviewed mutating executor can enforce the same
boundary. See `docs/ASIDE_VERIFIED_BROWSER_BOUNDARY.md`.

## Health boundary

`scripts/health-monitor.py` compares a reviewed deployed baseline with current
instruction-safe source/runtime files, canonical binary path and version,
wrapper self-tests, kernel integrity, stale-contract backlog, and privacy-safe
control-plane readiness. It persists hashes, counts, and booleans—not raw
contract IDs, prompts, evidence, or command output.

The LaunchAgent runs every 600 seconds, inside the readiness probe's 900-second
freshness budget. `scripts/activate-health-launchagent` validates, atomically
installs, reloads, reads back, and restores the prior plist on failure.

## Release flow

`make release-verify` is the local and CI gate. A reviewed release proceeds:

1. run the release gate;
2. install the staged runtime;
3. prove source/runtime byte parity and kernel/Codex doctors;
4. capture the deployed baseline only after drift is understood;
5. activate and read back the LaunchAgent;
6. require a fresh zero-finding health report.

Publishing, pushing, authenticated mutations, and credential rotation remain
separate approval boundaries.
