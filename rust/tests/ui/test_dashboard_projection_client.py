# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Module-level tests for the embedded dashboard's live-view projection client.

The dashboard's ``lib/ws-dispatch.js`` is the frame handler the
browser runs on every ``aiperf.live.view.v1`` frame. Its rules are load-bearing
and easy to get subtly wrong — a snapshot that installs before every part has
arrived, a diff applied against the wrong base cursor, a full-width integer
rounded through ``Number`` — so they are exercised against the real module in
Node rather than asserted by regex.

The dashboard modules import ``@preact/signals`` by bare specifier (the browser
resolves it through the page's import map). Node has no import map, so the
harness copies the dashboard ``lib/`` into a temporary directory and writes a
minimal ``node_modules/@preact/signals`` that re-exports the *vendored*
``signals.mjs``. Nothing is written inside the repository, and the module under
test is the real one — no import stripping, no hand-written stub of the code
being tested.
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
from pathlib import Path

import pytest

from tests.ui.node_utils import requires_node, run_node

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DASHBOARD = _REPO_ROOT / "crates" / "aiperf" / "assets" / "dashboard"
_DASHBOARD_LIB = _DASHBOARD / "lib"
_VENDOR_SIGNALS = _DASHBOARD / "vendor" / "signals.mjs"
_DIFF_RS = _REPO_ROOT / "crates" / "results" / "src" / "live_view" / "diff.rs"

# The projection schema and subprotocol the client must enforce.
SCHEMA = "aiperf.live.view/1"

# `pub enum DiffOp {` … the closing brace at column 0. Variants are indented
# four spaces and open a `{`; nothing else in the enum body matches that.
_DIFF_ENUM_RE = re.compile(r"pub enum DiffOp \{(?P<body>.*?)\n\}", re.DOTALL)
_DIFF_VARIANT_RE = re.compile(r"^    ([A-Z][A-Za-z0-9]*) \{", re.MULTILINE)


def _rust_diff_op_tags() -> list[str]:
    """The diff-operation tags the contract crate declares, as wire spellings."""
    body = _DIFF_ENUM_RE.search(_DIFF_RS.read_text(encoding="utf-8"))
    assert body, f"{_DIFF_RS} does not declare `pub enum DiffOp`"
    tags = []
    for variant in _DIFF_VARIANT_RE.findall(body.group("body")):
        # `ReplaceMetricsCoverage` → `replace_metrics_coverage`
        snake = re.sub(r"(?<=[a-z0-9])([A-Z])", r"_\1", variant).lower()
        tags.append(snake)
    assert tags, f"{_DIFF_RS} declared no DiffOp variants"
    return tags


def _run_projection_script(body: str) -> dict:
    """Run `body` against a real copy of the dashboard lib and return its JSON.

    `body` is appended to a preamble that imports the projection client and the
    state signals from the temporary copy; it must assign to ``report``.
    """
    with tempfile.TemporaryDirectory(prefix="aiperf-dashboard-projection-") as tmp:
        root = Path(tmp)
        shutil.copytree(_DASHBOARD_LIB, root / "lib")
        (root / "components").mkdir()
        shutil.copy2(
            _DASHBOARD / "components" / "full-metrics-table.js",
            root / "components" / "full-metrics-table.js",
        )
        (root / "package.json").write_text(
            json.dumps({"type": "module"}), encoding="utf-8"
        )

        # Bare specifier `@preact/signals` → the vendored implementation, which
        # is the same file the browser loads through the import map.
        signals_pkg = root / "node_modules" / "@preact" / "signals"
        signals_pkg.mkdir(parents=True)
        (signals_pkg / "package.json").write_text(
            json.dumps(
                {"name": "@preact/signals", "type": "module", "main": "index.mjs"}
            ),
            encoding="utf-8",
        )
        (signals_pkg / "index.mjs").write_text(
            f"export * from {json.dumps(_VENDOR_SIGNALS.as_uri())};\n", encoding="utf-8"
        )

        # The row adapter imports htm/preact for its component export. These
        # tests call only rowsFromMetrics, so a minimal module satisfies the
        # bare specifier without replacing the component under test.
        htm_pkg = root / "node_modules" / "htm"
        htm_pkg.mkdir(parents=True)
        (htm_pkg / "package.json").write_text(
            json.dumps(
                {
                    "name": "htm",
                    "type": "module",
                    "exports": {"./preact": "./preact.mjs"},
                }
            ),
            encoding="utf-8",
        )
        (htm_pkg / "preact.mjs").write_text(
            "export const html = () => null;\n", encoding="utf-8"
        )

        # Imports are absolute file URLs, so the driver can live anywhere and
        # the copied modules still resolve their own relative specifiers.
        script = (
            f"import {{ handleFrame, applyDiffOps, assembleSnapshot, "
            f"resetProjectionClient, DIFF_OPS, mergeUpstreamCoverage, addressesSubject }} "
            f"from {json.dumps((root / 'lib' / 'ws-dispatch.js').as_uri())};\n"
            f"import * as state from {json.dumps((root / 'lib' / 'state.js').as_uri())};\n"
            f"import {{ connectWebSocket, teardownWebSocket }} "
            f"from {json.dumps((root / 'lib' / 'ws.js').as_uri())};\n"
            f"import {{ subjectFromLocation, liveViewWsUrl, liveViewBasePath, liveViewSnapshotUrl, "
            f"liveViewConfigUrl, resolveApiRoute, "
            f"MAX_DIFF_OPS, MAX_SNAPSHOT_PARTS, MAX_DIFF_FRAME_BYTES, LIVE_VIEW_SUBPROTOCOL }} "
            f"from {json.dumps((root / 'lib' / 'api.js').as_uri())};\n"
            f"import {{ seriesPoints, seriesT0Ns }} "
            f"from {json.dumps((root / 'lib' / 'timeseries.js').as_uri())};\n"
            f"import {{ rowsFromMetrics }} "
            f"from {json.dumps((root / 'components' / 'full-metrics-table.js').as_uri())};\n"
            "const SCHEMA = " + json.dumps(SCHEMA) + ";\n"
            "let report = {};\n"
            f"{body}\n"
            "process.stdout.write(JSON.stringify(report));\n"
        )
        return json.loads(run_node(script))


# A tiny helper set the driver bodies use to build frames.
_DRIVER_HELPERS = """
const RUN_ID = 'run-abc';
const identity = (incarnation = '1') => ({ subject: 'run', id: RUN_ID, incarnation });
const view = (overrides = {}) => ({
  identity: identity(),
  run: { benchmark_id: 'bench-1', started_at_ns: '1700000000000000000', terminal: { state: 'not_received' }, host_clock_ns: '1700000000000000000' },
  phases: {},
  records: { success_records: 0, error_records: 0, active: false, complete: false },
  metrics: {},
  series: {},
  workers: {},
  gpus: {},
  omitted_gpus: 0,
  metrics_coverage: { worker_groups_observed: 0, worker_groups_expected: 0, stale_worker_groups: [] },
  coverage: { lossy: false, upstream_resets: 0 },
  revision: '0',
  ...overrides,
});
const begin = (partsTotal = 1, cursor = '7') => ({ frame: 'snapshot_begin', schema: SCHEMA, identity: identity(), cursor, coverage: { lossy: false, upstream_resets: 0 }, parts_total: partsTotal });
const part = (index, overrides = {}, cursor = '7') => ({ frame: 'snapshot_part', index, payload: { subject: 'run', view: view({ revision: cursor, ...overrides }) } });
const end = (cursor = '7') => ({ frame: 'snapshot_end', cursor });
const diff = (baseCursor, cursor, ops) => ({ frame: 'diff', schema: SCHEMA, identity: identity(), base_cursor: baseCursor, cursor, batch: { ops } });
const installOne = (cursor = '7') => { handleFrame(begin(1, cursor)); handleFrame(part(0, {}, cursor)); return handleFrame(end(cursor)); };
const snapshot = () => ({
  cursor: state.cursor.value,
  incarnation: state.identity.value?.incarnation ?? null,
  phases: Object.keys(state.phases.value),
  records: state.records.value,
  revision: state.view.value?.revision ?? null,
});
"""


@requires_node
def test_snapshot_parts_install_atomically():
    """A complete part set installs; the cursor and identity come from the cut."""
    report = _run_projection_script(
        _DRIVER_HELPERS
        + """
handleFrame(begin(2, '9'));
report = { afterBegin: snapshot() };
handleFrame(part(0, { phases: { '0': { index: 0, name: 'warmup', kind: 'warmup', state: 'started', stats: {} } } }, '9'));
report.afterFirstPart = snapshot();
handleFrame(part(1, { metrics: { ttft: { tag: 'ttft', header: 'TTFT', unit: 'ms', scope: { kind: 'run' }, observed_at_ns: '1', avg: 12.5 } } }, '9'));
report.afterSecondPart = snapshot();
report.endDirective = handleFrame(end('9'));
report.afterEnd = snapshot();
report.logTail = state.logs.value.slice(-1)[0].message;
"""
    )
    # Nothing is installed until the cut closes.
    assert report["afterBegin"]["cursor"] is None
    assert report["afterFirstPart"]["cursor"] is None
    assert report["afterSecondPart"]["cursor"] is None
    assert report["endDirective"] is None
    installed = report["afterEnd"]
    assert installed["cursor"] == "9"
    assert installed["incarnation"] == "1"
    assert installed["phases"] == ["0"]
    assert installed["revision"] == "9"
    assert "snapshot installed" in report["logTail"]


@requires_node
def test_incomplete_part_set_never_replaces_a_valid_view():
    """A cut that ends short resyncs and leaves the installed view untouched."""
    report = _run_projection_script(
        _DRIVER_HELPERS
        + """
installOne('7');
report.before = snapshot();
handleFrame(begin(3, '8'));
handleFrame(part(0, { phases: { '0': { index: 0, name: 'warmup', kind: 'warmup', state: 'started', stats: {} } } }, '8'));
report.directive = handleFrame(end('8'));
report.after = snapshot();
"""
    )
    assert report["before"]["cursor"] == "7"
    assert report["directive"] == {"resync": "incomplete_snapshot", "terminal": False}
    # The installed view survives, and the cursor is released so no diff can
    # be applied against a base the client does not hold.
    assert report["after"]["cursor"] is None
    assert report["after"]["phases"] == []


@requires_node
def test_diff_applies_atomically_and_advances_the_cursor():
    report = _run_projection_script(
        _DRIVER_HELPERS
        + """
installOne('7');
report.directive = handleFrame(diff('7', '8', [
  { op: 'replace_phase', key: '0', row: { index: 0, name: 'warmup', kind: 'warmup', state: 'complete', completion_reason: 'completed', stats: { requests_completed: 10 } } },
  { op: 'replace_records', row: { success_records: 10, error_records: 0, active: false, complete: true } },
  { op: 'replace_metric', key: 'ttft', row: { tag: 'ttft', header: 'TTFT', unit: 'ms', scope: { kind: 'run' }, observed_at_ns: '1', p99: 40.0 } },
]));
report.after = snapshot();
report.removeDirective = handleFrame(diff('8', '9', [{ op: 'remove_phase', key: '0' }]));
report.afterRemove = snapshot();
"""
    )
    assert report["directive"] is None
    assert report["after"]["cursor"] == "8"
    assert report["after"]["phases"] == ["0"]
    assert report["after"]["records"]["complete"] is True
    assert report["removeDirective"] is None
    assert report["afterRemove"]["phases"] == []


@requires_node
def test_diff_with_the_wrong_base_cursor_resyncs_and_changes_nothing():
    report = _run_projection_script(
        _DRIVER_HELPERS
        + """
installOne('7');
report.directive = handleFrame(diff('6', '8', [
  { op: 'replace_records', row: { success_records: 999, error_records: 0, active: false, complete: true } },
]));
report.after = snapshot();
"""
    )
    assert report["directive"] == {"resync": "cursor_mismatch", "terminal": False}
    assert report["after"]["cursor"] is None
    assert report["after"]["records"]["success_records"] == 0


@requires_node
def test_malformed_diff_is_refused_without_partial_application():
    """A batch that fails partway must not leave half of itself applied."""
    report = _run_projection_script(
        _DRIVER_HELPERS
        + """
installOne('7');
report.directive = handleFrame(diff('7', '8', [
  { op: 'replace_records', row: { success_records: 42, error_records: 0, active: false, complete: false } },
  { op: 'replace_teleport', key: 'nope' },
]));
report.after = snapshot();
"""
    )
    assert report["directive"]["resync"] == "malformed_diff"
    # The valid first operation was NOT applied: the batch is atomic.
    assert report["after"]["records"]["success_records"] == 0


@requires_node
def test_diff_before_any_snapshot_resyncs():
    report = _run_projection_script(
        _DRIVER_HELPERS
        + """
report.directive = handleFrame(diff('0', '1', []));
report.cursor = state.cursor.value;
"""
    )
    assert report["directive"] == {"resync": "diff_without_snapshot", "terminal": False}
    assert report["cursor"] is None


@requires_node
def test_schema_and_identity_mismatches_fail_closed():
    report = _run_projection_script(
        _DRIVER_HELPERS
        + """
report.schemaDirective = handleFrame({ frame: 'snapshot_begin', schema: 'aiperf.live.view/2', identity: identity(), cursor: '1', coverage: {}, parts_total: 1 });
report.identityBeforeSnapshot = handleFrame({ frame: 'diff', schema: SCHEMA, identity: { subject: 'run', id: 'other-run', incarnation: '1' }, base_cursor: '0', cursor: '1', batch: { ops: [] } });
installOne('7');
report.identityAfterSnapshot = handleFrame({ frame: 'diff', schema: SCHEMA, identity: { subject: 'run', id: 'other-run', incarnation: '1' }, base_cursor: '7', cursor: '8', batch: { ops: [] } });
report.incarnationMismatch = handleFrame({ frame: 'diff', schema: SCHEMA, identity: { subject: 'run', id: RUN_ID, incarnation: '2' }, base_cursor: '7', cursor: '8', batch: { ops: [] } });
report.unknownDirective = handleFrame({ frame: 'teleport' });
"""
    )
    assert report["schemaDirective"]["resync"] == "schema_mismatch"
    # With no installed projection there is nothing to contradict, so the
    # missing-snapshot reason is the honest one; once a view is installed a
    # foreign subject or incarnation is refused outright.
    assert report["identityBeforeSnapshot"]["resync"] == "diff_without_snapshot"
    assert report["identityAfterSnapshot"]["resync"] == "identity_mismatch"
    assert report["incarnationMismatch"]["resync"] == "identity_mismatch"
    assert report["unknownDirective"]["resync"] == "unknown_frame"


@requires_node
def test_part_index_and_duplicate_rules():
    report = _run_projection_script(
        _DRIVER_HELPERS
        + """
handleFrame(begin(2, '5'));
report.outOfRange = handleFrame(part(2, {}, '5'));
// An out-of-range part discards the cut, so reopening one is required before
// the duplicate rules can be exercised.
handleFrame(begin(2, '5'));
report.ok = handleFrame(part(0, { phases: { '0': { index: 0, name: 'warmup', kind: 'warmup', state: 'created', stats: {} } } }, '5'));
report.identicalDuplicate = handleFrame(part(0, { phases: { '0': { index: 0, name: 'warmup', kind: 'warmup', state: 'created', stats: {} } } }, '5'));
report.conflictingDuplicate = handleFrame(part(0, { phases: { '0': { index: 0, name: 'other', kind: 'warmup', state: 'created', stats: {} } } }, '5'));
report.cursor = state.cursor.value;
"""
    )
    assert report["outOfRange"]["resync"] == "invalid_parts"
    assert report["ok"] is None
    assert report["identicalDuplicate"] is None
    assert report["conflictingDuplicate"]["resync"] == "conflicting_duplicate_part"
    assert report["cursor"] is None


@requires_node
def test_reset_keeps_the_view_but_releases_the_cursor():
    report = _run_projection_script(
        _DRIVER_HELPERS
        + """
installOne('7');
report.directive = handleFrame({ frame: 'reset', schema: SCHEMA, identity: identity(), reason: 'incarnation_changed' });
report.after = snapshot();
report.logTail = state.logs.value.slice(-1)[0];
"""
    )
    assert report["directive"] == {
        "resync": "reset:incarnation_changed",
        "terminal": False,
    }
    # The last known state stays on screen; only the resume point is dropped.
    assert report["after"]["incarnation"] == "1"
    assert report["after"]["cursor"] is None
    assert report["logTail"]["severity"] == "warn"
    assert "incarnation_changed" in report["logTail"]["message"]


@requires_node
def test_refusal_is_terminal_for_reasons_a_reconnect_cannot_fix():
    report = _run_projection_script(
        _DRIVER_HELPERS
        + """
installOne('7');
report.schema = handleFrame({ frame: 'refusal', schema: SCHEMA, reason: 'schema_mismatch' });
report.unavailable = handleFrame({ frame: 'refusal', schema: SCHEMA, reason: 'snapshot_unavailable', detail: 'the cut cannot be encoded' });
report.expired = handleFrame({ frame: 'refusal', schema: SCHEMA, reason: 'cursor_expired', detail: 'replay window closed' });
report.messages = state.logs.value.slice(-2).map((e) => e.message);
"""
    )
    assert report["schema"] == {"resync": "refusal:schema_mismatch", "terminal": True}
    assert report["unavailable"] == {
        "resync": "refusal:snapshot_unavailable",
        "terminal": True,
    }
    assert report["expired"] == {"resync": "refusal:cursor_expired", "terminal": False}
    assert any("replay window closed" in m for m in report["messages"])


@requires_node
def test_ws_lifecycle_stops_terminal_refusal_and_retries_transient_reset():
    """Suppress terminal reconnects; fire a transient timer and install recovery."""
    report = _run_projection_script(
        _DRIVER_HELPERS
        + """
globalThis.window = { location: { href: 'http://127.0.0.1/' } };
const scheduled = [];
globalThis.setTimeout = (callback, milliseconds) => {
  scheduled.push({ callback, milliseconds });
  return scheduled.length;
};
class FakeWebSocket {
  static instances = [];
  constructor(_url, _protocols) {
    this.protocol = LIVE_VIEW_SUBPROTOCOL;
    FakeWebSocket.instances.push(this);
  }
  open() { this.onopen?.(); }
  receive(frame) { this.onmessage?.({ data: JSON.stringify(frame) }); }
  close() { this.onclose?.(); }
}
globalThis.WebSocket = FakeWebSocket;
const subject = { kind: 'local', subject: 'run', id: RUN_ID };
connectWebSocket({ subject });
const terminalSocket = FakeWebSocket.instances[0];
terminalSocket.open();
terminalSocket.receive({ frame: 'refusal', schema: SCHEMA, reason: 'snapshot_unavailable' });
terminalSocket.close();
report.terminal = { state: state.connection.value, scheduled: scheduled.length };
connectWebSocket({ subject });
const transientSocket = FakeWebSocket.instances[1];
transientSocket.open();
transientSocket.receive(begin(1, '7'));
transientSocket.receive(part(0));
transientSocket.receive(end('7'));
transientSocket.receive({ frame: 'reset', schema: SCHEMA, identity: identity(), reason: 'cursor_expired' });
report.transient = { state: state.connection.value, scheduled: scheduled.length };
scheduled[0].callback();
const recoveredSocket = FakeWebSocket.instances[2];
recoveredSocket.open();
recoveredSocket.receive(begin(1, '8'));
recoveredSocket.receive(part(0, {}, '8'));
recoveredSocket.receive(end('8'));
report.recovered = {
  state: state.connection.value,
  cursor: state.cursor.value,
  connections: FakeWebSocket.instances.length,
};
teardownWebSocket();
"""
    )
    assert report["terminal"] == {"state": "error", "scheduled": 0}
    # The producer's transient condition is reset/cursor_expired, not refusal.
    assert report["transient"] == {"state": "disconnected", "scheduled": 1}
    assert report["recovered"] == {
        "state": "connected",
        "cursor": "8",
        "connections": 3,
    }


@requires_node
def test_full_width_integers_stay_decimal_strings_in_state():
    """Cursors, revisions and nanosecond timestamps must not round through Number."""
    report = _run_projection_script(
        _DRIVER_HELPERS
        + """
const bigCursor = '18446744073709551615';
const bigNs = '1700000000123456789';
handleFrame(begin(1, bigCursor));
handleFrame(part(0, { run: { benchmark_id: 'b', started_at_ns: bigNs, terminal: { state: 'not_received' }, host_clock_ns: bigNs } }, bigCursor));
report.directive = handleFrame(end(bigCursor));
report.cursor = state.cursor.value;
report.cursorType = typeof state.cursor.value;
report.startedAt = state.run.value.started_at_ns;
report.startedAtType = typeof state.run.value.started_at_ns;
report.revision = state.view.value.revision;
report.revisionType = typeof state.view.value.revision;
report.incarnation = state.identity.value.incarnation;
"""
    )
    assert report["directive"] is None
    assert report["cursor"] == "18446744073709551615"
    assert report["cursorType"] == "string"
    assert report["startedAt"] == "1700000000123456789"
    assert report["startedAtType"] == "string"
    assert report["revision"] == "18446744073709551615"
    assert report["revisionType"] == "string"
    assert report["incarnation"] == "1"


@requires_node
def test_apply_diff_ops_is_pure_and_rejects_unknown_operations():
    report = _run_projection_script(
        _DRIVER_HELPERS
        + """
const base = view({ phases: { '0': { index: 0, name: 'warmup', kind: 'warmup', state: 'created', stats: {} } } });
const next = applyDiffOps(base, [{ op: 'remove_phase', key: '0' }]);
report.originalStillHasPhase = Object.keys(base.phases);
report.nextHasPhase = Object.keys(next.phases);
let threw = null;
try { applyDiffOps(base, [{ op: 'teleport' }]); } catch (error) { threw = error.message; }
report.threw = threw;
"""
    )
    assert report["originalStillHasPhase"] == ["0"]
    assert report["nextHasPhase"] == []
    assert "unknown diff operation" in report["threw"]


@requires_node
def test_assemble_snapshot_unions_rows_and_keeps_the_header():
    report = _run_projection_script(
        _DRIVER_HELPERS
        + """
const cut = {
  identity: identity(),
  cursor: '3',
  partsTotal: 2,
  parts: new Map([
    [0, view({ run: { benchmark_id: 'bench-1', started_at_ns: '10', terminal: { state: 'not_received' }, host_clock_ns: '10' } })],
    [1, view({ run: { terminal: { state: 'not_received' } }, phases: { '0': { index: 0, name: 'warmup', kind: 'warmup', state: 'created', stats: {} } }, omitted_gpus: 4 })],
  ]),
};
const merged = assembleSnapshot(cut);
report.benchmarkId = merged.run.benchmark_id;
report.phaseKeys = Object.keys(merged.phases);
report.omittedGpus = merged.omitted_gpus;
report.revision = merged.revision;
"""
    )
    # A later part carrying only rows must not blank the header part's facts.
    assert report["benchmarkId"] == "bench-1"
    assert report["phaseKeys"] == ["0"]
    assert report["omittedGpus"] == 4
    assert report["revision"] == "3"


@requires_node
def test_subject_and_endpoint_resolution_refuses_to_guess():
    report = _run_projection_script(
        _DRIVER_HELPERS
        + """
report.run = subjectFromLocation('/runs/opaque-1');
report.sweep = subjectFromLocation('/sweeps/opaque-2');
report.encoded = subjectFromLocation('/runs/a%2Fb');
report.root = subjectFromLocation('/');
report.bareIndex = subjectFromLocation('/index.html');
report.runPath = liveViewBasePath({ subject: 'run', id: 'opaque-1' });
report.sweepPath = liveViewBasePath({ subject: 'sweep', id: 'opaque-2' });
report.wsUrl = liveViewWsUrl({ subject: 'run', id: 'opaque-1' }, { href: 'http://127.0.0.1:8080/runs/opaque-1' });
"""
    )
    assert report["run"] == {"kind": "local", "subject": "run", "id": "opaque-1"}
    assert report["sweep"] == {"kind": "local", "subject": "sweep", "id": "opaque-2"}
    assert report["encoded"] == {"kind": "local", "subject": "run", "id": "a/b"}
    # A page that names no subject is refused rather than pointed at `/ws`.
    assert report["root"] is None
    assert report["bareIndex"] is None
    assert report["runPath"] == "/api/live/runs/opaque-1"
    assert report["sweepPath"] == "/api/live/sweeps/opaque-2"
    assert report["wsUrl"] == "ws://127.0.0.1:8080/api/live/runs/opaque-1/ws"


@requires_node
def test_a_cluster_page_routes_through_the_operator_surface():
    """The same page serves two deployments, and the route shape follows the
    deployment: a cluster page names its run in the query and uses the
    operator's own routes, while a page that cannot name its run refuses."""
    report = _run_projection_script(
        _DRIVER_HELPERS
        + """
report.cluster = subjectFromLocation('/dashboard/', '?ns=bench-ns&name=run-1');
report.clusterEpoch = subjectFromLocation('/dashboard/', '?ns=bench-ns&name=run-1&epoch=1777472025');
report.sweep = subjectFromLocation('/dashboard/', '?ns=bench-ns&name=sweep-1&subject=sweep');
report.unnamed = subjectFromLocation('/dashboard/', '');
report.halfNamed = subjectFromLocation('/dashboard/', '?ns=bench-ns');
report.wsUrl = liveViewWsUrl(
  subjectFromLocation('/dashboard/', '?ns=bench-ns&name=run-1'),
  { href: 'http://operator.example/dashboard/' });
report.epochWsUrl = liveViewWsUrl(
  subjectFromLocation('/dashboard/', '?ns=bench-ns&name=run-1&epoch=1777472025'),
  { href: 'http://operator.example/dashboard/' });
report.snapshotUrl = liveViewSnapshotUrl(subjectFromLocation('/dashboard/', '?ns=bench-ns&name=run-1'));
report.localSnapshotUrl = liveViewSnapshotUrl({ kind: 'local', subject: 'run', id: 'opaque-1' });
"""
    )
    assert report["cluster"] == {
        "kind": "cluster",
        "subject": "run",
        "namespace": "bench-ns",
        "name": "run-1",
        "epoch": None,
    }
    assert report["clusterEpoch"]["epoch"] == "1777472025"
    assert report["sweep"]["subject"] == "sweep"
    # A page that cannot name its run refuses rather than subscribing to
    # whatever the server happens to serve first.
    assert report["unnamed"] is None
    assert report["halfNamed"] is None
    assert report["wsUrl"] == "ws://operator.example/api/v1/jobs/bench-ns/run-1/ws"
    assert (
        report["epochWsUrl"]
        == "ws://operator.example/api/v1/jobs/bench-ns/run-1/ws?epoch=1777472025"
    )
    assert report["snapshotUrl"] == "/api/v1/jobs/bench-ns/run-1/live-view"
    assert report["localSnapshotUrl"] == "/api/live/runs/opaque-1/snapshot"


@requires_node
def test_a_path_prefixed_page_keeps_the_serving_prefix():
    """A gateway that serves the dashboard under a path prefix must keep every
    API and WebSocket call inside that prefix. Root-absolute URLs would escape
    it and hit the gateway itself."""
    report = _run_projection_script(
        _DRIVER_HELPERS
        + """
const subject = subjectFromLocation('/dashboard/', '?ns=bench-ns&name=run-1');
// No `document` yet: the module degrades to its origin-root form.
report.fallbackBase = liveViewBasePath(subject);
report.fallbackJobsRoute = resolveApiRoute('../api/v1/jobs');
// Served at the origin root: `baseURI` resolves to the same `/api/v1/...`.
globalThis.document = { baseURI: 'https://h/dashboard/?ns=bench-ns&name=run-1' };
report.rootBase = liveViewBasePath(subject);
report.rootConfig = liveViewConfigUrl(subject);
report.rootJobsRoute = resolveApiRoute('../api/v1/jobs');
report.rootSweepsRoute = resolveApiRoute('../api/v1/sweeps');
// Served behind a gateway prefix: the prefix survives.
globalThis.document = { baseURI: 'https://gw/aiperf/dashboard/?ns=bench-ns&name=run-1' };
report.prefixedBase = liveViewBasePath(subject);
report.prefixedConfig = liveViewConfigUrl(subject);
report.prefixedSnapshot = liveViewSnapshotUrl(subject);
report.prefixedWs = liveViewWsUrl(
  subject, { href: 'https://gw/aiperf/dashboard/?ns=bench-ns&name=run-1' });
report.prefixedEpochWs = liveViewWsUrl(
  subjectFromLocation('/dashboard/', '?ns=bench-ns&name=run-1&epoch=1777472025'),
  { href: 'https://gw/aiperf/dashboard/?ns=bench-ns&name=run-1&epoch=1777472025' });
report.prefixedJobsRoute = resolveApiRoute('../api/v1/jobs');
report.prefixedSweepsRoute = resolveApiRoute('../api/v1/sweeps');
const local = { kind: 'local', subject: 'run', id: 'opaque-1' };
report.prefixedLocal = liveViewBasePath(local);
"""
    )
    # Without a page location the route degrades to origin root.
    assert report["fallbackBase"] == "/api/v1/jobs/bench-ns/run-1"
    assert report["fallbackJobsRoute"] == "/api/v1/jobs"
    # At origin root the resolved path is unchanged.
    assert report["rootBase"] == "/api/v1/jobs/bench-ns/run-1"
    assert report["rootConfig"] == "/api/v1/jobs/bench-ns/run-1/config"
    # The bare-dashboard picker's collection routes resolve at origin root too.
    assert report["rootJobsRoute"] == "/api/v1/jobs"
    assert report["rootSweepsRoute"] == "/api/v1/sweeps"
    # Behind a stripped prefix the request stays under it.
    assert report["prefixedBase"] == "/aiperf/api/v1/jobs/bench-ns/run-1"
    assert report["prefixedConfig"] == "/aiperf/api/v1/jobs/bench-ns/run-1/config"
    assert report["prefixedSnapshot"] == "/aiperf/api/v1/jobs/bench-ns/run-1/live-view"
    assert report["prefixedWs"] == "wss://gw/aiperf/api/v1/jobs/bench-ns/run-1/ws"
    assert (
        report["prefixedEpochWs"]
        == "wss://gw/aiperf/api/v1/jobs/bench-ns/run-1/ws?epoch=1777472025"
    )
    # The picker lists subjects inside the prefix rather than escaping it.
    assert report["prefixedJobsRoute"] == "/aiperf/api/v1/jobs"
    assert report["prefixedSweepsRoute"] == "/aiperf/api/v1/sweeps"
    # Local mode keeps its root-absolute route: the page is served at the root.
    assert report["prefixedLocal"] == "/api/live/runs/opaque-1"


@requires_node
def test_series_helpers_convert_only_bounded_offsets():
    report = _run_projection_script(
        _DRIVER_HELPERS
        + """
const seriesMap = {
  request_throughput: { truncated: false, points: [
    { t_ns: '1700000000000000000', values: { avg: 10 } },
    { t_ns: '1700000001000000000', values: { avg: 20 } },
  ] },
};
const t0 = seriesT0Ns(seriesMap, ['request_throughput']);
report.t0 = t0;
report.points = seriesPoints(seriesMap.request_throughput, ['avg'], t0);
report.missingStat = seriesPoints(seriesMap.request_throughput, ['p99'], t0);
report.noT0 = seriesPoints(seriesMap.request_throughput, ['avg'], null);
"""
    )
    assert report["t0"] == "1700000000000000000"
    assert report["points"] == [{"t": 0, "v": 10}, {"t": 1, "v": 20}]
    # An unobserved statistic contributes no point rather than a fabricated zero.
    assert report["missingStat"] == []
    assert report["noT0"] == []


@requires_node
def test_reset_projection_client_clears_staging():
    report = _run_projection_script(
        _DRIVER_HELPERS
        + """
handleFrame(begin(2, '4'));
handleFrame(part(0, {}, '4'));
resetProjectionClient();
report.endAfterReset = handleFrame(end('4'));
report.cursor = state.cursor.value;
"""
    )
    assert report["endAfterReset"]["resync"] == "end_without_begin"
    assert report["cursor"] is None


@requires_node
def test_diff_op_vocabulary_matches_the_contract():
    """Pin the client's op tags against the results crate's live-view diff.

    A tag the server emits but the client does not implement falls into the
    refusal path, which resyncs, reconnects, receives the same diff, and loops
    forever. That skew must fail here, not in production.
    """
    report = _run_projection_script(
        _DRIVER_HELPERS
        + """
report.ops = DIFF_OPS;
report.maxOps = MAX_DIFF_OPS;
report.maxParts = MAX_SNAPSHOT_PARTS;
report.maxFrameBytes = MAX_DIFF_FRAME_BYTES;
"""
    )
    assert report["ops"] == _rust_diff_op_tags()
    # The client's own bounds mirror the contract's constants.
    assert report["maxOps"] == 4096
    assert report["maxParts"] == 64
    assert report["maxFrameBytes"] == 256 * 1024


@requires_node
def test_sweep_run_diff_ops_apply_instead_of_resyncing():
    """`replace_sweep_run` / `remove_sweep_run` are the tags the contract emits.

    The contract names the sweep-trial diff variants `*SweepRun`; the
    client's state key stays `sweep_trials` because that is the snapshot section
    `SweepView.trials` carries. A tag the client does not implement falls into
    the refusal path and loops, so the dispatch body — not just the vocabulary
    list — has to land the row.
    """
    report = _run_projection_script(
        _DRIVER_HELPERS
        + """
const before = { sweep_trials: {} };
const applied = applyDiffOps(before, [
  { op: 'replace_sweep_run', key: 'child-1', row: { id: 'child-1', state: 'terminal' } },
]);
report.applied = Object.keys(applied.sweep_trials);
report.row = applied.sweep_trials['child-1'];
const removed = applyDiffOps(applied, [{ op: 'remove_sweep_run', key: 'child-1' }]);
report.afterRemove = Object.keys(removed.sweep_trials);
"""
    )
    assert report["applied"] == ["child-1"]
    assert report["row"] == {"id": "child-1", "state": "terminal"}
    assert report["afterRemove"] == []


@requires_node
def test_new_coverage_and_omitted_gpu_ops_apply_instead_of_resyncing():
    """`replace_metrics_coverage` / `replace_omitted_gpus` are real ops."""
    report = _run_projection_script(
        _DRIVER_HELPERS
        + """
installOne('7');
report.directive = handleFrame(diff('7', '8', [
  { op: 'replace_metrics_coverage', coverage: { worker_groups_observed: 2, worker_groups_expected: 4, stale_worker_groups: [3] } },
  { op: 'replace_omitted_gpus', omitted_gpus: 6 },
]));
report.coverage = state.metricsCoverage.value;
report.omitted = state.omittedGpus.value;
report.cursor = state.cursor.value;
try { applyDiffOps(view(), [{ op: 'replace_omitted_gpus' }]); report.badCount = null; }
catch (error) { report.badCount = error.message; }
"""
    )
    assert report["directive"] is None
    assert report["coverage"] == {
        "worker_groups_observed": 2,
        "worker_groups_expected": 4,
        "stale_worker_groups": [3],
    }
    assert report["omitted"] == 6
    assert report["cursor"] == "8"
    assert "replace_omitted_gpus carried no count" in report["badCount"]


@requires_node
def test_sweep_snapshot_installs_sweep_sections_not_an_empty_run_view():
    """A sweep snapshot installs meta/spec/cells/trials; a run snapshot still installs a run view."""
    report = _run_projection_script(
        _DRIVER_HELPERS
        + """
const sweepIdentity = { subject: 'sweep', id: 'sweep-1', incarnation: '1' };
const sweepView = {
  identity: sweepIdentity,
  meta: { sweep_id: 'sweep-1', model: 'model-a', phase: 'running', total_variations: 1, runs_planned: 2 },
  spec: { sweep_type: 'grid', objectives: [{ tag: 'ttft', stat: 'avg', direction: 'lower' }], sla_filters: [] },
  params: ['concurrency'],
  cells: { '0': { index: 0, label: 'concurrency=8', values: { concurrency: '8' }, trials_planned: 2, trials_completed: 1, trials_failed: 0, trials_cancelled: 0, authoritative: { ttft: { value: 12.5, n: 1 } }, provisional: {}, converged: false } },
  trials: { 'child-1': { id: 'child-1', cell_index: 0, trial: 0, state: 'terminal', outcome: 'succeeded', headline: { ttft: 12.5 }, summary_pending: false } },
  order: 'repeated',
  trials_per_cell: 2,
  finished: false,
  coverage: { lossy: false, upstream_resets: 0 },
  revision: '3',
};
handleFrame({ frame: 'snapshot_begin', schema: SCHEMA, identity: sweepIdentity, cursor: '3', coverage: { lossy: false, upstream_resets: 0 }, parts_total: 1 });
handleFrame({ frame: 'snapshot_part', index: 0, payload: { subject: 'sweep', view: sweepView } });
report.sweepEnd = handleFrame({ frame: 'snapshot_end', cursor: '3' });
report.sweepInstalled = {
  subject: state.identity.value?.subject ?? null,
  cursor: state.cursor.value,
  revision: state.view.value?.revision ?? null,
  meta: state.sweepMeta.value,
  spec: state.sweepSpec.value,
  verdict: state.sweepVerdict.value,
  params: state.sweepParams.value,
  order: state.sweepOrder.value,
  trialsPerCell: state.sweepTrialsPerCell.value,
  finished: state.sweepFinished.value,
  cells: Object.keys(state.sweepCells.value),
  trials: Object.keys(state.sweepTrials.value),
  cell0: state.sweepCells.value['0'] ?? null,
  run: state.run.value,
};
// The new singleton ops apply against the installed sweep view and leave its
// keyed sections alone.
report.sweepDiff = handleFrame({ frame: 'diff', schema: SCHEMA, identity: sweepIdentity, base_cursor: '3', cursor: '4', batch: { ops: [
  { op: 'replace_sweep_meta', meta: { sweep_id: 'sweep-1', phase: 'succeeded' } },
  { op: 'replace_sweep_spec', spec: { sweep_type: 'grid', objectives: [], sla_filters: [], stop_kind: 'budget_exhausted' } },
  { op: 'replace_sweep_verdict', verdict: { best_trials: [{ iteration: 0, values: { concurrency: '8' }, objectives: { ttft: 12.5 } }], best_trials_truncated: false } },
] } });
report.afterSweepDiff = {
  cursor: state.cursor.value,
  phase: state.sweepMeta.value?.phase ?? null,
  stopKind: state.sweepSpec.value?.stop_kind ?? null,
  bestTrials: state.sweepVerdict.value?.best_trials?.length ?? null,
  cells: Object.keys(state.sweepCells.value),
  trials: Object.keys(state.sweepTrials.value),
};
// A malformed new op must throw exactly like its neighbours.
for (const [name, op] of [['badMeta', { op: 'replace_sweep_meta' }], ['badSpec', { op: 'replace_sweep_spec' }], ['badVerdict', { op: 'replace_sweep_verdict' }]]) {
  try { applyDiffOps(view(), [op]); report[name] = null; }
  catch (error) { report[name] = error.message; }
}
// A run snapshot still installs a run view, and the sweep signals reset.
installOne('7');
report.runInstalled = {
  subject: state.identity.value?.subject ?? null,
  benchmarkId: state.run.value?.benchmark_id ?? null,
  sweepMeta: state.sweepMeta.value,
  sweepCells: Object.keys(state.sweepCells.value),
};
"""
    )
    assert report["sweepEnd"] is None
    installed = report["sweepInstalled"]
    assert installed["subject"] == "sweep"
    assert installed["cursor"] == "3"
    assert installed["revision"] == "3"
    assert installed["meta"]["sweep_id"] == "sweep-1"
    assert installed["meta"]["phase"] == "running"
    assert installed["spec"]["sweep_type"] == "grid"
    assert installed["spec"]["objectives"] == [
        {"tag": "ttft", "stat": "avg", "direction": "lower"}
    ]
    assert installed["verdict"] is None
    assert installed["params"] == ["concurrency"]
    assert installed["order"] == "repeated"
    assert installed["trialsPerCell"] == 2
    assert installed["finished"] is False
    assert installed["cells"] == ["0"]
    assert installed["trials"] == ["child-1"]
    assert installed["cell0"]["label"] == "concurrency=8"
    # Not an empty run view: the run section was never populated.
    assert installed["run"] is None

    assert report["sweepDiff"] is None
    after = report["afterSweepDiff"]
    assert after["cursor"] == "4"
    assert after["phase"] == "succeeded"
    assert after["stopKind"] == "budget_exhausted"
    assert after["bestTrials"] == 1
    # The keyed sweep sections survive a singleton diff.
    assert after["cells"] == ["0"]
    assert after["trials"] == ["child-1"]

    assert "replace_sweep_meta carried no meta" in report["badMeta"]
    assert "replace_sweep_spec carried no spec" in report["badSpec"]
    assert "replace_sweep_verdict carried no verdict" in report["badVerdict"]

    run = report["runInstalled"]
    assert run["subject"] == "run"
    assert run["benchmarkId"] == "bench-1"
    assert run["sweepMeta"] is None
    assert run["sweepCells"] == []


@requires_node
def test_declared_bounds_are_enforced():
    """`parts_total` and the op count are refused at their contract bounds."""
    report = _run_projection_script(
        _DRIVER_HELPERS
        + """
report.tooManyParts = handleFrame({ frame: 'snapshot_begin', schema: SCHEMA, identity: identity(), cursor: '1', coverage: {}, parts_total: MAX_SNAPSHOT_PARTS + 1 });
report.zeroParts = handleFrame({ frame: 'snapshot_begin', schema: SCHEMA, identity: identity(), cursor: '1', coverage: {}, parts_total: 0 });
report.atPartsBound = handleFrame({ frame: 'snapshot_begin', schema: SCHEMA, identity: identity(), cursor: '1', coverage: {}, parts_total: MAX_SNAPSHOT_PARTS });
installOne('7');
report.tooManyOps = handleFrame(diff('7', '8', Array.from({ length: MAX_DIFF_OPS + 1 }, () => ({ op: 'remove_phase', key: 'nope' }))));
// The refused batch released the cursor, so reopen the projection before
// checking that a batch exactly at the bound is accepted.
installOne('7');
report.atOpsBound = handleFrame(diff('7', '8', Array.from({ length: MAX_DIFF_OPS }, () => ({ op: 'remove_phase', key: 'nope' }))));
report.cursor = state.cursor.value;
"""
    )
    assert report["tooManyParts"]["resync"] == "invalid_parts"
    assert report["zeroParts"]["resync"] == "invalid_parts"
    # Exactly at the bound is legal: the cut opens, and the batch applies.
    assert report["atPartsBound"] is None
    assert report["tooManyOps"]["resync"] == "malformed_diff"
    assert report["atOpsBound"] is None
    assert report["cursor"] == "8"


@requires_node
def test_snapshot_end_cursor_must_match_the_cut():
    report = _run_projection_script(
        _DRIVER_HELPERS
        + """
handleFrame(begin(1, '5'));
handleFrame(part(0, {}, '5'));
report.directive = handleFrame(end('6'));
report.cursor = state.cursor.value;
"""
    )
    assert report["directive"]["resync"] == "snapshot_cursor_mismatch"
    assert report["cursor"] is None


@requires_node
def test_snapshot_part_revision_must_match_the_cut():
    """A page from another revision is rejected, not relabelled as this cut."""
    report = _run_projection_script(
        _DRIVER_HELPERS
        + """
installOne('7');
handleFrame(begin(1, '8'));
report.directive = handleFrame(part(0, { revision: '7' }));
report.cursor = state.cursor.value;
report.viewRevision = state.view.value.revision;
report.logTail = state.logs.value.slice(-1)[0];
"""
    )
    assert report["directive"] == {
        "resync": "snapshot_cursor_mismatch",
        "terminal": False,
    }
    assert report["cursor"] is None
    assert report["viewRevision"] == "7"
    assert report["logTail"]["severity"] == "warn"
    assert "snapshot_part 0 revision 7" in report["logTail"]["message"]
    assert "snapshot_begin cursor 8" in report["logTail"]["message"]


@requires_node
def test_proto_keys_remain_own_rows_and_metrics_reach_the_table():
    """Peer-controlled __proto__ keys are data, never prototype setters."""
    report = _run_projection_script(
        _DRIVER_HELPERS
        + """
const keyed = (row) => Object.fromEntries([['__proto__', row]]);
const metric = (avg) => ({ tag: '__proto__', header: 'Prototype metric', unit: 'ms', avg });
const sections = ['phases', 'metrics', 'series', 'workers', 'gpus'];
const keysOf = (candidate, names) => Object.fromEntries(
  names.map((name) => [name, Object.keys(candidate[name] ?? {})]),
);
const tableRows = (candidate) => rowsFromMetrics(candidate.metrics).map(
  ({ key, metric, unit, avg }) => ({ key, metric, unit, avg }),
);
const merged = assembleSnapshot({
  identity: identity(),
  cursor: '7',
  parts: new Map([[0, view({
    phases: keyed({ name: 'prototype-phase' }),
    metrics: keyed(metric(4)),
    series: keyed({ truncated: false, points: [] }),
    workers: keyed({ worker_id: '__proto__' }),
    gpus: keyed({ endpoint: '__proto__', metrics: [] }),
  })]]),
});
report.snapshotKeys = keysOf(merged, sections);
report.snapshotOwnMetric = Object.hasOwn(merged.metrics, '__proto__');
report.snapshotRows = tableRows(merged);
const diffed = applyDiffOps(merged, [
  { op: 'replace_phase', key: '__proto__', row: { name: 'prototype-phase' } },
  { op: 'replace_metric', key: '__proto__', row: metric(9) },
  { op: 'replace_series', tag: '__proto__', series: { truncated: false, points: [] } },
  { op: 'replace_worker', key: '__proto__', row: { worker_id: '__proto__' } },
  { op: 'replace_gpu', key: '__proto__', row: { endpoint: '__proto__', metrics: [] } },
  { op: 'replace_sweep_cell', key: '__proto__', row: { label: 'prototype-cell' } },
  { op: 'replace_sweep_run', key: '__proto__', row: { id: '__proto__' } },
]);
report.diffKeys = keysOf(diffed, [...sections, 'sweep_cells', 'sweep_trials']);
report.diffOwnMetric = Object.hasOwn(diffed.metrics, '__proto__');
report.diffRows = tableRows(diffed);
const sweepIdentity = { subject: 'sweep', id: 'sweep-1', incarnation: '1' };
const sweep = assembleSnapshot({
  identity: sweepIdentity,
  cursor: '7',
  parts: new Map([[0, {
    identity: sweepIdentity,
    cells: keyed({ label: 'prototype-cell' }),
    trials: keyed({ id: '__proto__' }),
  }]]),
});
report.sweepKeys = keysOf(sweep, ['sweep_cells', 'sweep_trials']);
"""
    )
    expected_run_keys = {
        section: ["__proto__"]
        for section in ("phases", "metrics", "series", "workers", "gpus")
    }
    assert report["snapshotKeys"] == expected_run_keys
    assert report["snapshotOwnMetric"] is True
    assert report["snapshotRows"] == [
        {"key": "__proto__", "metric": "Prototype metric", "unit": "ms", "avg": 4}
    ]
    assert report["diffKeys"] == {
        **expected_run_keys,
        "sweep_cells": ["__proto__"],
        "sweep_trials": ["__proto__"],
    }
    assert report["diffOwnMetric"] is True
    assert report["diffRows"] == [
        {"key": "__proto__", "metric": "Prototype metric", "unit": "ms", "avg": 9}
    ]
    assert report["sweepKeys"] == {
        "sweep_cells": ["__proto__"],
        "sweep_trials": ["__proto__"],
    }


@requires_node
def test_snapshot_must_describe_the_subject_the_page_opened():
    report = _run_projection_script(
        _DRIVER_HELPERS
        + """
const expected = { subject: 'run', id: RUN_ID };
report.matching = handleFrame(begin(1, '2'), expected);
report.wrongId = handleFrame({ frame: 'snapshot_begin', schema: SCHEMA, identity: { subject: 'run', id: 'other-run', incarnation: '1' }, cursor: '2', coverage: {}, parts_total: 1 }, expected);
report.wrongSubject = handleFrame({ frame: 'snapshot_begin', schema: SCHEMA, identity: { subject: 'sweep', id: RUN_ID, incarnation: '1' }, cursor: '2', coverage: {}, parts_total: 1 }, expected);
report.unchecked = handleFrame({ frame: 'snapshot_begin', schema: SCHEMA, identity: { subject: 'run', id: 'other-run', incarnation: '1' }, cursor: '2', coverage: {}, parts_total: 1 });
report.addresses = [addressesSubject({ subject: 'run', id: RUN_ID }, expected), addressesSubject({ subject: 'run', id: 'x' }, expected)];
"""
    )
    assert report["matching"] is None
    assert report["wrongId"]["resync"] == "identity_mismatch"
    assert report["wrongSubject"]["resync"] == "identity_mismatch"
    # Without an expectation nothing is bound, which is the module-level case.
    assert report["unchecked"] is None
    assert report["addresses"] == [True, False]


@requires_node
def test_begin_level_coverage_is_not_dropped():
    """A publisher may declare coverage only on `snapshot_begin`."""
    report = _run_projection_script(
        _DRIVER_HELPERS
        + """
handleFrame({ frame: 'snapshot_begin', schema: SCHEMA, identity: identity(), cursor: '4', coverage: { last_sequence: '9007199254740993', lossy: true, upstream_resets: 2 }, parts_total: 1 });
handleFrame(part(0, {}, '4'));
handleFrame(end('4'));
report.beginOnly = state.coverage.value;
handleFrame(diff('4', '5', [{ op: 'replace_coverage', coverage: { last_sequence: '5', lossy: false, upstream_resets: 2 } }]));
report.afterNonLossyDiff = state.coverage.value;
report.merged = mergeUpstreamCoverage(
  { last_sequence: '10', lossy: false, upstream_resets: 1 },
  { last_sequence: '11', lossy: true, upstream_resets: 3 },
);
report.mergedBackwards = mergeUpstreamCoverage(
  { last_sequence: '11', lossy: false, upstream_resets: 0 },
  { last_sequence: '10', lossy: false, upstream_resets: 0 },
);
"""
    )
    # A full-width sequence survives as a decimal string, not a rounded number.
    assert report["beginOnly"]["last_sequence"] == "9007199254740993"
    assert report["beginOnly"]["lossy"] is True
    assert report["beginOnly"]["upstream_resets"] == 2
    # A later non-lossy server update cannot erase an omission the diff did not repair.
    assert report["afterNonLossyDiff"] == {
        "last_sequence": "9007199254740993",
        "lossy": True,
        "upstream_resets": 2,
    }
    assert report["merged"] == {
        "last_sequence": "11",
        "lossy": True,
        "upstream_resets": 3,
    }
    # The later sequence wins; a lower one never regresses the report.
    assert report["mergedBackwards"]["last_sequence"] == "11"


@requires_node
def test_snapshot_loss_survives_later_coverage_diffs_until_a_new_snapshot():
    """A degraded snapshot stays partial until a new snapshot replaces it.

    The producer omits an oversized row from a snapshot and marks only that
    cut lossy; its later diffs carry the projection's own non-lossy coverage
    and never restore the unchanged omitted row.
    """
    report = _run_projection_script(
        _DRIVER_HELPERS
        + """
handleFrame({ frame: 'snapshot_begin', schema: SCHEMA, identity: identity(), cursor: '4', coverage: { last_sequence: '9', lossy: true, upstream_resets: 0 }, parts_total: 1 });
handleFrame(part(0, { series: { kept: { truncated: false, points: [] } }, coverage: { last_sequence: '9', lossy: true, upstream_resets: 0 } }, '4'));
handleFrame(end('4'));
report.installed = state.coverageIsPartial();
report.directive = handleFrame(diff('4', '5', [
  { op: 'replace_phase', key: '0', row: { index: 0, name: 'profiling', kind: 'profiling', state: 'running', stats: {} } },
  { op: 'replace_coverage', coverage: { last_sequence: '10', lossy: false, upstream_resets: 1 } },
]));
report.afterDiff = state.coverage.value;
report.afterDiffPartial = state.coverageIsPartial();
report.series = Object.keys(state.view.value.series);
installOne('6');
report.afterSnapshot = state.coverageIsPartial();
"""
    )
    assert report["installed"] is True
    assert report["directive"] is None
    # The diff's newer facts land; only its claim of completeness is refused.
    assert report["afterDiff"] == {
        "last_sequence": "10",
        "lossy": True,
        "upstream_resets": 1,
    }
    assert report["afterDiffPartial"] is True
    assert report["series"] == ["kept"]
    # A complete snapshot is the repair that clears the loss.
    assert report["afterSnapshot"] is False


@requires_node
def test_coverage_is_partial_for_every_lossy_arm():
    report = _run_projection_script(
        _DRIVER_HELPERS
        + """
const install = (overrides) => {
  handleFrame(begin(1, '3'));
  handleFrame(part(0, overrides, '3'));
  return handleFrame(end('3'));
};
report.empty = state.coverageIsPartial();
install({ coverage: { last_sequence: '9', lossy: true, upstream_resets: 0 } });
report.lossyUpstream = state.coverageIsPartial();
install({ metrics_coverage: { worker_groups_observed: 1, worker_groups_expected: 4, stale_worker_groups: [] } });
report.incompleteMetrics = state.coverageIsPartial();
install({ metrics_coverage: { worker_groups_observed: 4, worker_groups_expected: 4, stale_worker_groups: [2] } });
report.staleMetrics = state.coverageIsPartial();
install({ series: { ttft: { truncated: true, points: [] } } });
report.truncatedSeries = state.coverageIsPartial();
install({});
report.complete = state.coverageIsPartial();
"""
    )
    assert report["empty"] is False
    assert report["lossyUpstream"] is True
    assert report["incompleteMetrics"] is True
    assert report["staleMetrics"] is True
    assert report["truncatedSeries"] is True
    assert report["complete"] is False


if __name__ == "__main__":  # pragma: no cover
    pytest.main([__file__, "-v"])
