---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: HTTP API Endpoints
---

# HTTP API Endpoints

When `aiperf profile` is launched with `--api-port <PORT>`, AIPerf starts a
**read-only local live-observation server** alongside the benchmark for the
lifetime of the run. The server is opt-in — if `--api-port` is not set, no
listener is created.

This is not the Python AIPerf FastAPI service. It serves a browser page, the
`aiperf.live.view/1` projection of the run state, a Prometheus exposition of
the run's live metrics, and read-only results routes compatible with Python
AIPerf's. It has no control authority, no configuration REST API, and no
OpenAPI documentation routes.

`--api-host` (default `127.0.0.1`) controls the bind address. A non-loopback
host requires explicit host configuration; the native binary never infers a
wildcard bind. A bind conflict is a hard error — the server never silently
selects another port.

## Endpoints

| Method | Path | Response | Description |
|---|---|---|---|
| `GET` | `/metrics` | `text/plain; charset=utf-8` | Prometheus exposition of the run's live metrics. Served for a single run; a sweep listener answers `404`. |
| `GET` | `/healthz` | `application/json` `{"status":"ok"}` | Liveness probe for the local web server: `200` while the listener is up. It reports listener liveness only — there is no `FAILED`-state `503`. |
| `GET` | `/api/results` | `application/json` | `{"status":"running\|complete\|cancelled\|incomplete","results":…}`. `results` is `null` until a committed report is available, then a `ProcessRecordsResult` in Python AIPerf's shape with `results`, `errors`, and `fatal_errors`. |
| `GET` | `/api/results/list` | `application/json` | Sorted artifact names and sizes plus `ready`, `processing`, `partial`, and `failed_exporters`. Run-scoped local and Kubernetes listings contain top-level exports and checkpoints; only the separate whole-volume sidecar traverses recursively. |
| `GET` | `/api/results/files/{path}` | artifact media type | Download a published artifact. Checkpoints are available before the ready marker; other artifacts require it. |
| `GET` | `/` | `308` to the page path | Redirect to the run's (or sweep's) page. |
| `GET` | `/dashboard`, `/dashboard/` | `308` to the page path | Alias of `/`. |
| `GET` | `/runs/<id>` | `text/html` | The run page. `<id>` is the opaque run identity, never a filesystem path. |
| `GET` | `/sweeps/<id>` | `text/html` | The sweep page. |
| `GET` | `/runs/<asset>`, `/sweeps/<asset>`, `/dashboard/<asset>` | embedded asset | The page's JavaScript, stylesheet and vendored modules, served from the binary. |
| `GET` | `/api/live/runs/<id>/snapshot` | `application/json`, `cache-control: no-store` | The `aiperf.live.view/1` snapshot: `schema`, `identity`, `cursor` and bounded `frames`. |
| `GET` | `/api/live/sweeps/<id>/snapshot` | `application/json`, `cache-control: no-store` | The same envelope for a sweep. |
| `GET` | `/api/live/runs/<id>/ws` | WebSocket (`101`) | Live projection stream under the `aiperf.live.view.v1` subprotocol. |
| `GET` | `/api/live/sweeps/<id>/ws` | WebSocket (`101`) | The same stream for a sweep. |

`HEAD` is supported on every `GET` route except the WebSocket routes and
reports the `GET` status with an empty body. Buffered responses carry the
`GET` `content-length`; streamed downloads carry it only when the selected
representation's length is known. A method that is neither `GET` nor `HEAD` is
`405` with `allow: GET, HEAD`; a `HEAD` on a WebSocket route is `405` with
`allow: GET`.

A snapshot for a subject this server does not project is a `404` carrying the
typed `{"frame":"refusal","reason":"identity_mismatch",…}` body, not a bare
error. The WebSocket handshake requires the exact `aiperf.live.view.v1`
subprotocol (`400` otherwise) and an `Origin`, when one is present, that the
server admits (`403` otherwise; an absent `Origin` is a non-browser client and
is admitted). The stream is read-only and admits no application data from the
client.

Responses carry a `Content-Security-Policy`; `content-length` is present only
when the selected representation's length is known, as described above. A
request whose `Host` does not name an admitted authority of
the bound address is refused with `403` and `{"error":"forbidden_host"}`. For
the default loopback bind the admitted authorities are the loopback spellings
of the bound port; a specific non-loopback bind admits that address; a wildcard
bind admits any literal interface address.

The server is a loopback tool: it has no TLS, authentication, or tenant
isolation, and a wildcard bind exposes it to the network. Expose it only where
that is acceptable, and reach a remote run through a port-forward rather than a
public bind.

## Results contract and lifetime

These routes belong to an individual profile run and its distributed controller.
A sweep or multi-run live listener serves only the sweep projection: it does
not construct a per-run `ResultsService`, does not bind listeners for individual
trials, and answers `GET`/`HEAD` `/api/results*` with `404`. Read each trial's committed
artifacts from its own run directory instead. There is no selected-run HTTP
results listener on the one-process sweep/multi-run surface.

`GET /api/results` reports `running` before host-verified publication. After
publication with a committed report it returns `complete` or `cancelled`, with
a `ProfileResults` (Python AIPerf's shape) nested under `results.results`: profiling `records`,
separate `warmup_records`, chronological
`timeslices`, the reserved nullable `total_expected` (null on this native
surface), `completed`, `start_ns`, `end_ns`,
`was_cancelled`, `is_complete`, `incomplete_reason`, `successful_request_count`,
`error_request_count`, `error_summary`, `branch_stats`,
`conversations_ended_on_truncation`, `turns_skipped_on_truncation`,
`context_overflow_count`, `metric_duration_coverage`,
`runtime_submission_invalid_reasons`, `phase_records`, and
`pooled_spec_decode_acceptance_histogram`. Multi-phase native reports carry
`phase_records` constructed from the same facts as their phase artifacts:
identity, epoch bounds, metric records, request counts, `ErrorDetailsCount`
groups, and canonical optional telemetry/server blocks are preserved. Run,
timeslice, and phase timestamps are absolute epoch nanoseconds derived from the
runtime UTC origin, not relative run-timeline values. A virtual clock, including
the default dry-run simulated clock, has no UTC origin: run, timeslice, and phase
`start_ns`/`end_ns` fields are deliberately JSON null instead of being omitted,
rejected, or relabelled with run-relative numbers. Distinct virtual-clock
intervals are still aggregated by their original bounds before this projection.
Runtime degradation reasons and completeness
are preserved
instead of being inferred from the serialized report. The outer
`ProcessRecordsResult` also carries `errors` and `fatal_errors`. Request failures
remain in `error_summary`; coverage-validation diagnostics use `fatal_errors`,
and runtime submission invalid reasons are retained separately. If no final
report exists, a local run
immediately reports `incomplete` (or `cancelled`); the Kubernetes controller
keeps reporting `running` for its 10-second late-results window before making
that transition. A committed summary can be `complete` even when the listing
marks the export `partial` and names `failed_exporters`, matching Python AIPerf's
separate status and artifact-completeness signals. Unless the terminal declared
no profile results, an invalid committed report or one that cannot be read for
permission or other operational I/O reasons is a `503`, not a clean empty
result. On Unix, `ELOOP` and `ENOTDIR` while opening the report follow the
missing-report flow above instead. A malformed ready
marker fails the listing, but never hides an otherwise readable committed
result status.

Artifact downloads negotiate `identity`, `gzip`, or `zstd` from
`Accept-Encoding`; an unacceptable set is `406`. Successful responses carry the
artifact's media type (`application/json` for `.json`,
`application/x-ndjson` for `.jsonl`, `text/csv; charset=utf-8` for `.csv`, and
`application/vnd.apache.parquet` for `.parquet`), plus
`Content-Disposition: attachment; filename="<basename>"` and
`X-Filename: <basename>`. Non-identity responses carry `Content-Encoding`.
Missing or not-yet-ready files are `404`; traversal, absolute paths, reserved
marker names, malformed components, and symlink escapes are rejected. Path
validation errors (traversal, absolute paths, reserved marker names, malformed
components) are `400`. During the no-follow walk a symlinked component is
`404` on Unix; a non-regular target, and on Windows any reparse point, is
`422`. The local listing's top-level/checkpoint scope
does not prohibit a client from naming another safe artifact below the run
directory directly. Marker and report JSON reads are bounded; ordinary artifact
bodies use chunked streaming with a no-follow component walk rather than a
whole-file size ceiling, preserving large-result downloads without relaxing
these checks to match the Python server.

After a run's terminal snapshot and results status, or a sweep's terminal
snapshot, are published, the local listener continues accepting new connections
for `AIPERF_API_SERVER_POST_COMPLETE_GRACE` seconds (default `5.0`, valid range
`0` through `300`). `0` disables the hold and does not guarantee that a polling
client observes terminal HTTP state. Graceful SIGINT cancellation publishes
`cancelled` and retains the hold. After a local single-run listener has
recorded a shutdown signal and reaped its child, one repeated
`SIGINT`/`SIGTERM` during the finalization hold is absorbed; a further signal
exits immediately. An interrupted reporting path that never
publishes a verified terminal does not retain the hold. A sweep terminal lost to a full or
disconnected ingest, or to a panicked drain, likewise closes immediately rather
than retaining an unfinished projection. Existing connections then receive the
ordinary bounded shutdown drain.

`AIPERF_API_SERVER_COMPLETE_ACK_TIMEOUT` is recognized and validated in the
`0.1` through `60` second range (default `5.0`) but has no native effect: the
single-process listener publishes terminal state directly and has no separate
API-service acknowledgement to await.

The distributed controller serves the same results status, listing, and
artifact routes on its own API listener. Its existing managed retention window
and the independent results sidecar remain separate lifetime mechanisms.

## Routes not served

The following Python AIPerf API service routes are not served **on this
`--api-port` listener**. They are refused — `404` to a `GET` or `HEAD`, `405` to any
other method — with a JSON error body (a `HEAD` response carries no body, only
its `content-length`). They are never answered with a similarly named but
semantically different response:

`/api/config`, `/api/run`, `/api/metrics`, `/api/progress`, `/api/workers`,
`/api/results/upload/{path}`, `/api/server-metrics`,
`/api/dataset/{data,index,state}`, `/api/debug/pod-states`,
`/api/debug/worker-startup-states`, `/api/shutdown`, `/readyz`, `/ws`, `/docs`,
`/redoc`, `/openapi.json`, `/static-vendor/{asset}`, `/dashboard-v2*`,
`/api/tokenizer/{name}/bundle`.

This list applies to the local `--api-port` listener only. The distributed
controller's own API serves the results routes as well as
`POST /api/shutdown`, `GET /api/status`, `GET /api/metrics`, and
`GET /api/progress`, which the in-cluster operator uses; that is a different
listener with its own retention lifecycle.

Run results can also be read directly from the artifact directory. The
in-cluster operator results API is a separate surface documented in
[Results Server API Reference](../kubernetes/results-api.md).

## Example

```bash
aiperf profile --model my-model --url http://localhost:8000 \
    --api-port 9097 --request-count 1000 &

# Liveness probe
curl -s http://127.0.0.1:9097/healthz
# {"status":"ok"}

# The live projection snapshot
curl -s http://127.0.0.1:9097/api/live/runs/<run-id>/snapshot | jq .schema
# "aiperf.live.view/1"
```

The `/api/run` route is not served: `curl -s .../api/run` returns
`{"error":"not found"}`. The redacted launch command is in the
`run_info` block of `profile_export_aiperf.json` in the artifact directory.
