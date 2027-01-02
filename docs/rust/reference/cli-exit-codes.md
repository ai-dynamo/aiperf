---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Exit Codes
---

# Exit Codes

`aiperf` uses three base process exit codes on its command surface; the
commands with additional codes are listed under [Separate axes](#separate-axes).

| Code | Meaning |
| --- | --- |
| `0` | Success, including every `-h`/`--help` and `--version` output and a bare command namespace (for example `aiperf`, `aiperf config`, `aiperf kube`, `aiperf eval`, `aiperf metrics`, `aiperf slurm`) printing its help. Help always prints to stdout with no side effects. A bare `aiperf plugins` is also `0`, but it prints the installed-package table (followed by a one-line `Usage:` hint) rather than help, matching Python AIPerf; `aiperf plugins --help` is what prints its help. |
| `1` | Runtime failure: I/O, transport, validation of existing artifacts, orchestration, or execution errors after argv parsing succeeded. |
| `2` | Usage error: the command line itself is invalid — an unknown command, subcommand, or option; a missing required argument; an invalid option value; or a rejected option combination — decided from argv alone. |

`analyze` and `plot` are delegations to the Python implementation and report
that implementation's own codes, so their usage refusals exit `1` rather than
`2`. Every other command parses natively and follows the table **by default**;
the commands with their own exit-code axes are listed below.

`profile` and `kube profile` classify these post-clap, argv-decided refusals as
usage errors (`2`): declared per-option domain validators; positive list/count
domains (`--concurrency`, `--request-count`, `--prefill-concurrency`,
`--num-conversations`, `--num-users`, `--request-rate`, `--benchmark-duration`);
warmup zero-count domains (`--warmup-concurrency`,
`--warmup-prefill-concurrency`, `--warmup-request-count`,
`--num-warmup-sessions`); repeated `--goodput`; an invalid
`--warmup-arrival-pattern` or `--parameter-sweep-mode`; a finite out-of-range
`--request-cancellation-rate`; argv-only `--variant`/magic-list conflicts; and
non-finite list elements. List position does not change the list-element
classification. Existing argv-only combination guards for `--transport` with
`--dry-run`, opposing content-server switches, and opposing server-metrics
switches also exit `2`.

An argv `--video-audio-codec` without a positive effective channel count is a
usage error too. A positive document channel count can satisfy that domain;
without one, the same refusal exits `2` whether or not `--config` is present.
An explicitly authored CLI channel count, including zero, overrides the
document. A codec authored in the document with zero channels remains a
content error (`1`).

These classifications are not a blanket reclassification of every post-clap
refusal. Direct `--search-*` value/shape rules, `--variant` combined with direct
adaptive search, `--profile-run-cooldown-seconds` without `--num-profile-runs`
greater than 1, `--set-consistent-seed` without a sweep or multi-run, and
`--arrival-smoothness` with `--user-centric-rate` still exit `1`. An unknown
`--endpoint-type` also exits `1`: its closed-set check runs in the later
endpoint-registry validation, not in the declared CLI domain pass.

One lift runs before these checks: a multi-value CLI list beside a
document-declared `sweep:` is moved into that sweep, so its refusal reads the
document and exits `1` rather than `2`.
The merged-configuration finite-number checks do not track where a value came
from, so scalar numeric fields not intercepted by a declared argv
validator can still exit `1` for argv-authored non-finite values. This
numeric-field family spans the CLI; it is not restricted to request-rate,
duration, or token-length flags.
Config-authored invalid values still exit `1` with their own diagnostics: a
document `concurrency: 0` is refused by the typed decode as
`phase count must be >= 1`, and a typed `max_idle_gap_cap_seconds: 0` keeps its
content-error class.

A failure that requires inspecting files, the environment, or cluster state — a
missing result file, an unreadable Config-v2 document, a target that cannot be
resolved from the recorded last benchmark — exits `1` even when a flag pointed
at it. The one content-level `2` in the `config` namespace is `config expand`
on an `adaptive_search` sweep, which has no static expansion: it exits `2` on
both this build and the Python release. `config validate` accepts the same
document and exits `0`, as the Python release does — an `adaptive_search`
envelope is validated (base run plus sweep plan shape) and its points are
chosen at run time, so there is nothing further to refuse.

Profile validates argv-only numeric domains before mixed-provenance guards:
`--request-count 0` and `--concurrency 0` exit `2`. A Config-v2 zero
concurrency is rejected earlier by the typed phase-count check and exits `1`.
This is not a general rule that numeric value errors exit `1`. A request-rate
ramp can use a configured rate or a CLI rate list promoted into a grid/zip
sweep; a missing rate exits `2` without a config document and `1` with one.
Argv-only variant conflicts exit `2` with or without `--config`.

## Difference from the Python AIPerf release

The Python AIPerf release (cyclopts front end) exits `1` for every argv-shape
refusal — its front end has no usage-error exit code at all — and `1` for its
runtime failures. This build keeps a usage/runtime split, so a script that runs
both will see `2` from this build where Python AIPerf exits `1`: an unknown
command or option, a missing option value, an invalid
option value, or a malformed option value.

The Python release does use `2` itself, at four application-level checks
reachable from its CLI, and this build agrees with it on all four:

- `config init` with no `--template`, `--list`, or `--search`;
- `config expand` on an `adaptive_search` sweep, which has no static expansion;
- `analyze swim-lane` with `--out` and several run directories;
- `analyze turn-messages` with `--out` and several run directories.

The `analyze` leaves are Python delegations, so both releases run the same code.
(`analyze swim-lane` with no run directory is guarded in the same module but is
unreachable through the CLI: the front end rejects the missing `--run-dirs`
first, at exit `1`.)

A single-run `profile` cancellation reports the Python release's own
shutdown-reporting outcome. `SIGINT` cancels the run, exports whatever
completed, and exits `0` when that partial export is clean. It exits `1` when
the reporting recorded an exit error: no profiling records
(`No profile results to export`), every completed request failed
(`All N inference request(s) failed`), or a failed exporter or results-ready
marker. The no-results and all-failed reporting guards skip the final summary,
console and telemetry-sink exporters; streaming error records and the native
diagnostic report remain. `SIGTERM` is unhandled by the Python release, which
dies by signal, so this build keeps the shell-observed `143`.
A second `SIGINT` skips request drain cooperatively, not aggregation or export:
a clean single-run partial export still exits `0` and retains its summary and
artifacts. It does not emulate the Python release's second-interrupt `SIGKILL`.

A sweep, multi-run or adaptive-search invocation is different. The Python
release's multi-run parent installs no signal handler, so `Ctrl+C` escapes as
an unhandled `KeyboardInterrupt` and the process dies by the signal after the
cancelled trial has written its own partial report. Those invocations keep
`130` for `SIGINT` and `143` for `SIGTERM`; do not branch on `$? -eq 0` across
a multi-run cancellation.

`aiperf controller` publishes host-derived completed or cancelled lifecycle
only after reconciling the execution-child reap, one cancellation-latch
snapshot, and the admitted terminal after the event stream drains into one
final outcome for lifecycle, results, live-observation success, and process
exit. An admitted failed `run_terminal` is the early-failure exception: it may
publish `failed` and accept shutdown before finalization. A frozen succeeded
terminal with a zero reap remains `completed`/0 over any later latch; a
non-zero or uncodeable reap remains a contradictory failure. Without a
terminal verdict, an uninterrupted zero reap publishes `completed` and exits
`0`. `POST /api/shutdown` is not a normal execution-cancellation API. It
returns `409 Conflict` while the controller is still running or when a
configured controller Pod UID does not match; with matching identity, it
returns `202 Accepted` only for a terminal lifecycle. An admitted failed
`run_terminal` can publish `failed` and make shutdown acceptable before
finalization, but reconciliation keeps the final lifecycle `failed` rather
than converting it to `cancelled`. If that request reaches the private
child-shutdown arm, reconciliation replaces its provisional `cancelled`
lifecycle with the retained `failed` verdict. The failure-precedence rules
below preserve a non-zero exit, including `1` for an already-exited but
unreaped zero-status child without a latched signal. Before a terminal
verdict, a latched `SIGINT` or `SIGTERM` likewise selects `cancelled` and
preserves signal identity `130` or `143`, even when the reap returns zero.

An admitted failed terminal has verdict precedence over either cancellation
fact: lifecycle stays `failed`, a contradictory zero becomes `1`, and a
non-zero code (including the recorded `130`/`143`) is preserved. An admitted
cancelled terminal also selects `cancelled`/non-zero when the host reap
contradicts it. Without a terminal verdict or cancellation fact, a non-zero
child exit is `failed` with that code, and uncodeable signal death is
`failed`/`1`; raw `130`/`143` alone is not an additional cancellation fact.
Controller infrastructure errors after the API starts publish `failed` and
return an error; earlier validation errors exit `1` before that API exists.

The outer `/api/results` vocabulary is `running`, `complete`, `cancelled`, and
`incomplete`; it has no `failed` enum. When a finalized run has profile results
and a committed report, a reconciled cancelled verdict or a committed
`was_cancelled: true` summary produces `cancelled`, unless a reconciled failed
verdict outranks both and produces `complete` without rewriting the report.
Other committed reports, including partial reports, are `complete`. A finalized
run with no committed report, or whose terminal declared no profile results,
remains `running` during the 10 s Kubernetes late-results grace. When that grace expires, or
immediately when no such grace applies, only a cancelled outcome without a
recorded failure is `cancelled`; every non-cancelled no-report outcome is
`incomplete`. Unless the terminal declared no profile results, an invalid
committed report, a permission-denied or other operational I/O failure while
reading it, or a missing Kubernetes artifact directory is not a no-report
outcome: `/api/results` answers `503` instead of a status. On Unix, `ELOOP`
and `ENOTDIR` while opening the report are classified as a missing report and
follow the running/grace/no-report outcomes above instead. A run still
awaiting results is `running`. The results-retention shutdown
handshake only serves this finalized outcome and leaves its lifecycle
unchanged. Signal absorption ends before retention, so `SIGINT`/`SIGTERM`
during that wait exits `130`/`143` instead of delaying pod termination until
the retention deadline.

`analyze` and `plot` are Python delegations, and they reach the same identity
across that boundary: the parent forwards the signal it actually received
(`SIGINT` as `SIGINT`, `SIGTERM` as `SIGTERM`), records that signal's public
code when it forwards, and reports the recorded code instead of the child's
exit status. A `SIGTERM` to the parent is therefore `143` and a `SIGINT` is
`130`, whatever the child does with the forwarded signal: the cyclopts utility
suppressing `KeyboardInterrupt` to exit `130`, a child killed by the forwarded
signal with no exit code of its own, and a child that inherited the signal
ignored and finishes at `0` all report the recorded `130`/`143`. A second
signal escalates to `SIGKILL` and the recorded identity still wins. Only a
signal that arrives with no child armed is not forwarded: the process exits on
its own behalf, `130` on `SIGINT` and `143` on `SIGTERM`; while a delegation or
SLURM parent is still protecting its own finalization, the code is recorded and
absorbed until that parent returns it. This matches the Python release's own
in-process signal death.

The usage/runtime split is deliberate and is the exit-code policy of this build.

## Separate axes

- The `eval` family carries its own result-code axis on top of this policy
  (`eval compare` maps verdicts to `0`/`3`/`4`, `eval export` reserves `5`, and
  `eval run`/`resume`/`regrade` use `2` for a harness fault and `3` for an
  infrastructure stage failure). `eval run`, `eval resume` and `eval regrade`
  keep the signal that fired: `130` for `SIGINT`, `143` for `SIGTERM` and
  `129` for `SIGHUP` (always `130` on Windows), because the eval shutdown
  owner records the first operator signal and forwards that same signal to the
  engine child. A
  completed result the child still delivers after the signal (a retained
  verification pass or an interrupted multi-trial result) keeps the child's
  own exit code and output. Not every eval command that owns a shutdown signal
  reports a signal status:
  `eval images` exits `3` when the image pool is stopped, `eval eligibility`
  drains on shutdown and then propagates the cancellation as an ordinary error
  (`1`), `eval cleanup` drains on shutdown and completes its recovery rather
  than mapping the signal, and `eval view` owns no run resources and treats an
  interrupt as a clean `0`. `eval inspect` is the eval family's content-level
  `2`: a bundle that fails validation exits `2` even though the verdict came
  from reading the run directory rather than from argv, because validating the
  bundle is the command's result and a malformed one is never partially
  rendered. See the [Eval CLI Reference](eval-cli.md).
- The `graph` family carries **no** separate exit-code axis: it follows the
  table above. A missing or unreadable source, a tokenizer failure, a decode or
  lowering refusal, an environment refusal, a missing trace, and an output
  write failure all exit `1`; only clap parse errors and the two argv-decided
  argument-shape refusals (`option-not-applicable`, `source-not-local`) exit
  `2`. Every failure still carries a stable `code` in its JSON envelope,
  including in JSON mode. `graph validate` also exits `1` when it reports
  error-severity validation findings.
- `aiperf profile` runs the benchmark in a hidden protocol-v2 child process
  and adopts that child's verified exit status, so two failures that are
  **not** decided from argv keep the child's code. An engine panic
  (`internal_panic`) exits `70`, distinct from argv usage errors. A protocol
  failure or a terminal frame the child could not deliver (a rejected write or
  an expired write budget) exits `2`: the child is a machine role, and its
  protocol assigns `2` to a malformed protocol, an internal boundary failure,
  and an undeliverable terminal. The parent requires the child's status to
  agree with the terminal the child delivered, and uses the reaped status alone
  when no terminal arrived. Do not read `2` from `aiperf profile` as proof that
  the command line was wrong — apart from the argv-decided usage errors the
  table assigns `2` and the panic's `70`, every other profile failure exits
  `1`.
- A single-run operator cancellation exits its reporting outcome (`0` for a
  clean partial export, `1` when reporting recorded an exit error) on
  `SIGINT`, and `143` on `SIGTERM`, ahead of the run-outcome gates. A sweep,
  multi-run or adaptive-search cancellation exits `130` on `SIGINT` and `143`
  on `SIGTERM`, as described above. The `eval` family is described above.
