<!--
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
-->
# Operator-UI e2e scenarios outside this harness

This suite drives the real native binary — `aiperf --kube-direct-results-server
<lifecycle-root>` with `AIPERF_RESULTS_DIR` pointing at a seeded results
directory and a session-local empty Kubernetes API. The fake API returns empty
resource lists and genuine 404s for absent objects; it supplies no live CRs and
needs no real cluster. An unavailable client is a separate condition:
production returns 503 rather than presenting a live resource as archived. The
harness keeps that behavior and checks a namespace-scoped API outage against an
existing archived job.

The harness seeds disk archives and configures the fake API with no live
resources. Browser scenarios that depend on live CRs or the per-job WebSocket
are therefore out of scope. This file records those coverage gaps.

## Not covered: live-CR scenarios

The empty fixture API provides no live CRs, so the native server serves
projections with `source="archived"`. Their phases come from the persisted run
state, including `Unknown` for summary-less stubs; the fixture does not
fabricate live CR state or `source="live"` / `"both"`. These scenarios need
live-resource fixtures:

| Scenario | What it would cover |
| --- | --- |
| Live-only job | A live-only job (no on-disk run) surfacing with `source="live"`. |
| CR and archive overlap | CR + archived overlap deduping to `source="both"` with the CR phase winning. |
| Pinned epoch versus live CR | A pinned epoch ignoring the live CR's phase. |
| WebSocket immediate close | Aborting the per-job WS upgrade not spamming reconnects. |
| WebSocket garbage frame | A non-JSON WS frame not raising an uncaught error. |

The two WebSocket scenarios need a job whose phase is `Running` for the SPA to
open the socket at all (`pages/job-detail.js`: `wsActive = liveRunState.isRunning &&
viewingCurrentRun`). The empty API fixture does not provide that state.

Tests that combine both halves assert only the archived half:

- `test_dashboard_kpi_tiles_handle_zero_throughput` asserts the
  `source="archived"` row and the zero-throughput Peak Throughput tile.
- `test_jobs_list_filter_by_namespace_query_param` seeds an archived run.
- `test_artifacts_section_empty_state_without_results_ready_marker` seeds a
  readable summary without a ready marker, requires HTTP 200 for the pinned
  epoch, and checks that the job-detail page renders without page errors.
- The sweep-detail tests rely on the empty-API fixture for the absent-CR state.

## The sweep list route (`/api/v1/sweeps`)

The native results server walks the PVC for `/api/v1/sweeps`
(`crates/aiperf/src/kube/roles.rs::sweep_scan_archived` over
`<root>/<ns>/sweeps/<name>/<latest>/aggregate.json`, joined with the live CR
half by `sweep_merge`), so a seeded `aggregate.json` and the empty API render an
archived row without a bootstrapped index or real cluster. Five tests in
`test_list_pages_adversarial.py` cover the archived projection:
`test_sweeps_list_shows_three_archived_sweeps_with_rollups`,
`test_sweep_row_click_navigates_to_sweep_detail`,
`test_sweeps_list_renders_sweep_with_zero_variations`,
`test_sweeps_list_handles_only_archived_sweep_phase_running` and
`test_sweeps_list_clamps_stale_completed_children`.

The harness omits the **live half** of that list: a `source="live"` row and the
CR-wins merge. Those require live-resource fixtures, like the live-CR scenarios
above.

## Where this coverage lives

- **Live CR projection / merge** (`source=live`/`both`, CR-phase precedence,
  pinned-epoch CR suppression): the native projection itself is covered by the
  Rust integration suites for the results-server routes
  (`crates/aiperf/tests/integration/kube_native_surface.rs`) and the operator
  engine (`crates/kube/tests/operator_handlers/`). The browser rendering of a
  live/merged job is not covered; it requires live-resource fixtures or a real
  cluster.
- **Per-job WebSocket**: the server side is exercised in the Rust suites; the
  SPA's reconnect/parse-error resilience has no browser test.
- **Sweep list rendering**: the archived projection is covered by the five
  browser tests above (rows, rollups, the zero-variation and stale-clamp edge
  cases, and row-click navigation). The live half of the list is not.
