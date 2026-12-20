---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Eval Live Web Viewer
---

# Eval live web viewer

The eval web viewer is a **read-only observatory** for `aiperf eval` runs: a local web page that follows a run's execution live, or replays a
retained run after it finishes. It never controls the run — there is no
cancel button, no retry button, and no way for the page to change scheduling,
scoring, or cleanup.

The viewer is built to answer six questions, in order:

1. Is the run progressing, waiting, or disconnected?
2. Which tasks need attention, and what are they doing now?
3. Is a problem attributable to the model, the tool, the verifier, or
   infrastructure?
4. What has actually been scored, under which authority and denominator?
5. Where is time being spent, and how does concurrency affect it?
6. Can I follow an agent without losing my place when new events arrive?

For running eval runs themselves, see
[Agentic Evaluations](accuracy/agentic-evals.md) and the
[Eval CLI Reference](reference/eval-cli.md). This guide covers only the web
viewer.

## Watch a running eval run: `aiperf eval run --web`

```bash
aiperf eval run -d swebench-verified -m '<model>' --url '<url>' --api-key-env MODEL_API_KEY --web
```

`--web` attaches a read-only observation pipeline to an **eval run**. It is a
presentation flag, like `--ui`:

- As soon as the eval run's plan exists, the CLI binds a web server and
  logs the page URL as an ordinary console line on **stderr** (so it carries the
  console's usual timestamp/level prefix and source suffix, and a `--ui
  dashboard` run shows it in the dashboard's log pane rather than over it):

  ```text
  12:00:00.000 INFO     eval web viewer: http://127.0.0.1:<port>/eval/<run-id> (read-only; closing the tab never cancels the run; the viewer stops when this command exits; `aiperf eval view <run-dir>` reopens the finished run)
  ```

  Open the URL in your browser yourself — the CLI never launches one. The
  run id in the URL is opaque and binds the run's plan digest, not a
  filesystem path.
- `--web-host HOST` and `--web-port PORT` choose the bind. The defaults are
  loopback and an ephemeral port, which is what you want unless something
  outside this host has to reach the viewer (a port-forward, a container
  publish, a fixed bookmark). The bind is exact — a port already in use
  refuses the run rather than moving to another one — and the accepted
  `Host`/`Origin` values and the page's CSP follow the address that actually
  bound.

  A **non-loopback host is an explicit exposure choice**: the viewer serves
  the run's evidence (agent transcripts, patches, model calls) with no TLS,
  authentication, or tenant isolation, so binding one logs a warning. Prefer
  a port-forward or an SSH tunnel over binding a public interface.

  A **wildcard address** (`0.0.0.0`, `::`) answers on every interface. The
  viewer's `Host` check then admits any *literal address* at the bound port —
  so `http://192.168.1.5:<port>/` works — and never a *name*. That is what
  keeps DNS rebinding refused: an attacker's page resolves its own domain to
  this host, and the browser then sends that domain, not an address, as
  `Host`. The wildcard is not itself a browser address, so the logged URL
  names loopback; open it with any address of this host.
- `--web` composes with every `--ui` mode (and `--quiet`) unchanged; it is
  not a UI mode. Stdout artifacts, exit codes, scheduling, and scoring are
  unaffected — observation is a passive side-channel.
- If the viewer cannot bind its port, the run is refused **before
  any execution effect** — the requested surface is never silently dropped.
- The viewer stops when the command exits. Closing the browser tab — or
  losing the connection — never cancels the run, and reconnecting later
  picks the run back up (see [Connection and freshness](#connection-and-freshness)).
- `--web` is also accepted by `aiperf eval resume RUN_DIR` and
  `aiperf eval regrade RUN_DIR`, attaching the same observer to those runs.

A **single-trial terminal** route (a YAML document, local shortcut, or
external package whose task is an externally driven terminal Driver) attaches
the same live viewer: the terminal driver reports its own lifecycle
(provision, the agent session and its wall budget, the freeze, verification)
as it runs, and the run's terminal and score project from its validated
closure when it finishes. The membership is exactly the plan's single trial
and the capability map stays honest: an external terminal agent produces no
native model or tool telemetry (those axes read unsupported), and the route
publishes no eval run report (the report axis reads a typed not-configured
unavailable). The route keeps no journal, so the viewer serves no repair or
evidence endpoints; `eval view` re-reads the finished run.

The **other** single-trial routes (an ordinary external command, or a
native single-task document) still refuse `--web` with an explanation rather
than showing an empty eval run — they have no live observation adapter:

```text
--web observes live multi-trial eval runs and live single-trial terminal runs; this is a single-trial route with no live observation adapter — rerun without --web
```

## Revisit a finished run: `aiperf eval view RUN_DIR`

```bash
aiperf eval view jobs/my-run
```

`eval view` serves one retained run directory in the same web viewer,
offline. It takes the same `--web-host`/`--web-port` bind controls as
`eval run --web`, with the same loopback/ephemeral defaults and the same
exposure warning for a non-loopback host. Two shapes are admitted: an eval
run (its `plan.json` +
`journal.jsonl` — the committed lifecycle replays from the journal) and a
single-trial terminal run (its terminal `plan.json` + `trials/` tree —
there is no journal; the validated trial closure projects the terminal
state instead). The run directory is an explicit operator-chosen path — the
browser can never supply a filesystem path. The directory is validated
(bounded, no-follow reads of the plan and, for eval runs, journal generations)
**before** the port binds, so an invalid directory fails before any listener
opens.

For eval runs the committed lifecycle is replayed into the same projection
the live view uses (terminal runs project their validated closure instead —
there is no journal to replay), and final state is labelled as such: a run
whose journal closed cleanly shows **Execution: Finished**; one whose process
ended without a close record shows **Execution: Unresolved (process ended
without a terminal receipt)**.
Live-only capabilities (settled model calls, live spans, token deltas) are
marked unavailable with a typed reason, because no live producer is attached
to a replay.

```text
12:00:00.000 INFO     eval web viewer: http://127.0.0.1:<port>/eval/<run-id> (read-only; offline/final state is labelled as such; Ctrl-C stops the viewer)
```

Ctrl-C stops the viewer. It owns no run resources, so interrupting it is a
clean exit — never a cancellation — and the retained run directory is opened
read-only and never modified.

## Observe a detached Kubernetes run

When the operator chart's `evalObservation.enabled` gate is on, the results
service hosts the same read-only observatory for detached eval runs: the
eval controller pushes bounded observation envelopes to the results server,
which projects them and serves the identical page and read protocol.

Open the run's page at:

```text
https://<results-service>/eval/kube-<namespace>~<name>~<uid>/
```

With no session, the page is a login handoff: present a Kubernetes
credential authorized to `get` the run's `aiperfevals` resource in its
namespace. The page exchanges it once for an `__Host`-pinned
`HttpOnly`+`Secure`+`SameSite=Strict` session cookie at the session mint —
the credential is never stored, never placed in the URL, and never echoed
on failure — then navigates into the run. Every page, snapshot, and
WebSocket request re-authorizes against live RBAC, and an established
subscription re-verifies its original cookie under the currently mounted signing
key and re-checks live RBAC on a 60 s cadence. Key rotation, expiry, denial,
or authorization-service failure closes the subscription rather than waiting
for the session's 8-hour TTL. HTTP 401/403 stops automatic retries and asks
the viewer to sign in again or request access.

The terminal axes read the receipt plane, not the push stream: once the
operator seals the run and the sealed manifest is stored, the report axis
resolves to the sealed identity (the digest-verified publication exactly as
uploaded), and the release axis resolves when the release receipt lands. A
connected page learns the transition itself: after the run's projected
execution goes terminal, the client re-reads its authorized snapshot on a
bounded (5 s) cadence until both axes resolve — no manual reload.

### Signing-key rotation control

The chart's generated observation Secret uses Helm `lookup` to preserve an
existing key. **Offline rendering cannot establish that the Secret already
exists:** applying a freshly rendered Secret may rotate the key unexpectedly.
Do not treat `helm template` output as a key-preserving upgrade.

Before an offline/GitOps apply, exclude the generated observation Secret from
that apply and retain the deployed Secret under separately controlled custody,
or pre-provision a Secret containing `session-key` and select it with
`evalObservation.sessionSecret` (which suppresses generated Secret rendering). Do not print the key in render logs or commit rendered Secret
data. Record whether an upgrade preserves or intentionally rotates the key;
require approval for rotation. If key continuity cannot be established, stop
the observation-serving upgrade rather than silently resetting sessions.

For intentional rotation, update the mounted Secret under the cluster's
credential controls, wait for volume propagation on every serving replica,
and verify that an established viewer disconnects within the next 60-second
recheck and must log in again. Use an unchanged-key viewer as the control:
it must remain connected while RBAC remains allowed. A stale mount or a
replica still accepting the old cookie means revocation is not yet established.
No chart-template change or cluster operation is implied by this runbook.

## The run overview

The page header keeps the run identity, the connection label, and a compact
status summary visible at all times. Below it, the overview answers "is the
run progressing and what needs attention."

### Status axes and counts

Execution, admission, results, and the final report are **independent axes**,
shown as separate labelled chips — finished execution does not mean sealed
results, and neither means resources are released:

- **Execution:** Preparing · Running · Finalizing (execution may have ended;
  evidence/report work continues) · Finished · Unresolved (process ended
  without a terminal receipt).
- **Admission:** Open · Paused (with its typed reason) · Closed.
- **Results:** Not sealed · Sealed.
- **Cancellation**, when requested: "Cancellation requested (not yet proved)"
  versus "Cancellation confirmed" — a request is not a proof.
- **Final report:** Pending · Available (generation N) · Unavailable (with
  the reason code) — live rows are retained even when the final report fails
  to load.

The counts line is always run-wide and says so, and it names each population:
finished of requested **repetitions**, active **trials**, pending
**repetitions**, retry **trials**, and — when a profile aborted — not-admitted
**repetitions**. Before the eval run has seeded its membership it reads
"Resolving task membership," never "0 of 0."

### Outcomes and the score

The classification row counts run-wide outcomes in the canonical vocabulary:
**Scored** (with pass/fail and authority per task), **Excluded**,
**Infra failed**, **Unscored**, and **Harness** faults. A nonzero harness-fault
count raises a prominent integrity warning — treat that run's scores as
needing review.

The score is always rendered beside its coverage:

- A run with no scored repetitions yet reads **"No scored coverage"** — never
  "0% accuracy."
- When a pass@1 estimate exists it renders with its authority —
  "pass@1 62.8% · provisional · N tasks with scored coverage" — and the
  "provisional" label only gives way to the final report authority when that
  report is available. The browser never recomputes pass@1 from table rows.
- Task-level scores carry their authority label — **AIPerf verified**,
  **Harbor reported**, or **Unverified replay** — and these are never pooled
  into one number.

Observation gaps are shown, not hidden: dropped provisional observations,
evicted event windows, producer restarts, and degraded metric coverage each
render as an explicit notice. Committed lifecycle records that have not yet
projected are counted visibly ("retained visibly, not dropped").

### Execution ribbon and task table

The execution ribbon draws active and recently settled trials as lanes on a
shared time axis — provision, agent, tool, and verify spans per trial. It
has a time-window selector (Last 1m / 5m / 15m / All observed), a
follow-time toggle, and a **View as table** equivalent of the same data for
accessibility. Timestamps ride the run's own observation clock, never a
browser clock subtracted from producer timestamps.

The task table lists one row per **repetition**, showing that repetition's
latest admitted trial — Task, Profile, Rep, Stage, Age, Calls, Last activity,
Outcome — with profile and outcome filters and a
"Needs attention" filter (stalled · infra failed · harness fault · not
admitted). Filters never change the run-wide denominator; filtered counts are
labelled as filtered. Repetitions with no admitted trial render explicitly and
are not selectable — there is no trial to open. When settled-call capture
is unavailable for the run's agent kind, the Calls column says "unknown" with
the capability's typed reason — a count that was never captured is not a
zero.

## The trial workbench

Selecting a trial or ribbon lane opens the trial workbench: one trial's
sessions, model calls, tools, timing, and verification evidence. The header
shows the stable trial identity (profile / task / repetition / trial),
Previous/Next navigation, the current stage, and the trial age. The agent
budget appears only when the run produced a budget observation — charged
allowance is producer-owned and is never derived from trial age.

Five tabs share one selected entity:

- **Transcript** — the sessions/calls tree, the trial's observation
  transcript, and a timing column. Disclosure is progressive: each row shows
  role/kind, a bounded sanitized preview, timing, and outcome; the full
  payload needs an explicit expansion and states its original size when
  truncated. All payload text renders as text — never HTML, Markdown, or
  terminal escapes.
- **Timeline** — spans on the trial's clock, with its own follow-time
  toggle; zooming or panning pauses follow-time independently of the
  transcript.
- **Verification** — reward, score authority, observation authority, and
  journal position per terminal record, with superseded verify-only
  generations retained as labelled history. A missing or invalid reward is
  reported as such — it is never displayed as "score 0"; a genuine 0.0 says
  "failed with score 0," and a partial reward is a retained score, not a
  pass.
- **Artifacts** — run-relative evidence references (execution record,
  digest-identified trajectory, frozen patch) rendered as inert text. A
  reference becomes a link only through deliberate activation and only to a
  same-origin evidence route; artifact names never become filesystem paths.
  Where the evidence capability is not available, the typed reason is shown
  instead of a link.
- **Metadata** — observation epoch, journal positions, budget policy, event
  window, and freshness. Producer observation freshness and transport
  heartbeat freshness are shown independently — a healthy socket does not
  prove a task is alive.

### Following without losing your place

The transcript's follow state is yours, not the stream's:

- **Follow transcript** toggles between off / following / paused. Scrolling
  away from the latest row, selecting older content, expanding an earlier
  event, or opening a deep link pauses following.
- While paused, new arrivals are counted ("N new events") and never move your
  scroll position or focus. **Jump to latest** resumes.
- Catch-up reads "Loading earlier events" — never a spinner implying the
  agent is currently running.
- The URL carries the trial, tab, and selected event
  (`?trial=…&tab=…&event=…`), so reloads and back/forward restore your
  place. URLs contain only opaque identities — never credentials or absolute
  paths.

## Connection and freshness

The connection pill is a state machine, separate from the run's execution
labels:

| Label | Meaning |
| --- | --- |
| **Connecting** | Fetching the initial snapshot. |
| **Catching up** | Bridging from the snapshot to the live stream. |
| **Live** | Applying events as they arrive. |
| **Live · quiet Ns** | The socket is open but no heartbeat has arrived for N seconds (the server heartbeats every 5 s). |
| **Live · quiet Ns — stale (no heartbeat)** | Heartbeats have been absent beyond twice their interval — a silently dead transport, never confused with a quiet-but-live run. |
| **Reconnecting** | Reconnecting with bounded backoff (capped at 30 s) after a drop; stale values stay on screen. |
| **Disconnected** | No connection. A schema mismatch is terminal and is labelled with its error rather than retried forever. |
| **Offline artifact** | The page is presenting an artifact with no observation surface (the bundled sample-fixture view). `eval view` keeps a live local connection to its own server instead, and labels the run through the execution axis. |

If the client's retained event window can no longer serve your position, the
server answers `resync_required` and the client refetches a snapshot —
selection survives by stable identity; events are never guessed.

## Reading the numbers honestly

The viewer keeps the populations that are easy to conflate separate:

- **Requested** repetitions are the resolved task × profile × repetition
  membership — a fixed denominator, never inferred from rows that happen to
  have arrived. **Finished** repetitions have an accepted terminal
  classification; **active** trials have started without a terminal record
  (started is not proof the process is alive); **pending** repetitions are
  admitted-not-started; **not-admitted** repetitions belong to an aborted
  profile and are excluded from scoring without vanishing.
- **A retry is not an additional requested repetition.** Infrastructure
  retries are extra trials under the original repetition — they count toward
  reliability and resource usage, never toward the score denominator. A
  **regrade is not a retry**: verify-only generations reopen a trial as
  labelled history, and superseded terminal results stay visible under their
  own journal generation.
- **Unknown is not zero.** Missing call counts, unreported token usage, and
  absent budget observations render as unknown with their typed reason —
  never filled with 0. Every metric carries its coverage, and every
  capability that is pending, unsupported, or unavailable says why
  (`producer_not_attached`, `agent_kind_unsupported`,
  `permission_required`, `deployment_unsupported`).

## Security boundaries

The viewer is local and read-only by construction:

- **Loopback by default.** The server binds `127.0.0.1` on an ephemeral port
  unless `--web-host`/`--web-port` choose otherwise. A non-loopback host is an
  explicit exposure choice that logs a warning — the viewer serves run evidence
  with no TLS, authentication, or tenant isolation — and a wildcard bind answers
  on every interface. Requests must carry a `Host` the bind admits: the bound
  address, the loopback spellings, or — on a wildcard bind — any *literal*
  address at the bound port, and never a name. The WebSocket must carry an
  `Origin` from that same set; anything else fails closed with a content-free
  typed error.
- **Same-origin, GET/HEAD only.** Page, assets, and API are served from one
  origin; there are no mutation routes at all — observation cannot
  acknowledge, authorize, or repair execution.
- **No filesystem access from the browser.** Assets come from a compile-time
  embedded map; run and artifact references are opaque ids resolved inside
  the admitted run only. A restrictive Content-Security-Policy rides every
  response; there are no third-party or CDN dependencies.
- **Progressive disclosure.** Role, timing, and bounded previews first; full
  payloads only on explicit expansion. Untrusted transcript and tool content
  always renders as text. Redaction, when applied, carries an explicit
  marker.
- **Opening a run is your action.** `eval view` takes its directory from the
  command line, never from the page. Read-only does not mean nonsensitive:
  trajectories can contain credentials or private source, so treat the
  loopback page as belonging to the run's owner.
- **Detached runs add a session boundary.** On the cluster edge the same
  page is served by the results service behind the chart's observation gate:
  browsers hold an `__Host`-pinned session cookie minted from a run-scoped
  RBAC check, and every read re-authorizes against live RBAC.

## Current limits

The viewer currently has these limits:

- **Eval runs and single-trial terminal runs.** The ordinary external and
  native single-trial routes refuse `--web` (they have no live adapter),
  as do the retained-terminal re-emission/regrade fast paths (they execute
  no run — use `eval view`).
- **Settled calls are the live ceiling.** During a run, native-agent model
  calls appear as they settle; live model-start and tool spans and per-call
  token deltas are not observed. The UI does not draw a running model span merely
  because no settled call has arrived recently.
- **External agents report at phase end.** Their capture is finalized after
  the agent phase and never feeds the live stream, so live settled-call
  counts are marked unavailable (`agent_kind_unsupported`) — the viewer shows
  the trial's lifecycle honestly and does not invent per-call telemetry.
- **Final artifacts arrive at finalization.** The authoritative report
  assembles after the journal closes, and validated trajectory evidence is
  served through the same-origin evidence route once it is published.
  Run-directory custody for the report and evidence edges is Unix-only;
  elsewhere those capabilities read unavailable with a typed reason. A
  foreground local run has no separate resource-release receipt
  (`deployment_unsupported`).
- **Detached Kubernetes observation covers the projected stream plus the
  receipt plane's terminal axes** (see "Observe a detached Kubernetes run").
  Detached evidence is push-model: the results server serves only
  digest-bound evidence packages the producer has pushed, and the final
  trajectory reads available only once a trajectory package has landed;
  runs whose producers push no evidence report it `unsupported`.
- **The Performance tab is disabled** with its typed reason — a capability
  gap is labelled, never faked.
