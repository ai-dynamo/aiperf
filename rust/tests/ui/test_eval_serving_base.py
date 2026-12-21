# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Serving-base URL tests for the eval observatory.

The eval page is served at ``<prefix>/eval/<run_id>/``. Every API, navigation
and WebSocket route must resolve against that base so a gateway that strips a
path prefix keeps the browser inside it; a root-absolute ``/api/v1/...``
escapes to the gateway. These run the real ``lib/base.js`` in Node, at the
origin root and behind a stripped ``/aiperf`` mount.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.ui.node_utils import requires_node, run_node

_REPO_ROOT = Path(__file__).resolve().parents[2]
_EVAL = _REPO_ROOT / "crates" / "aiperf" / "assets" / "eval"
_BASE = _EVAL / "lib" / "base.js"
_CLIENT = _EVAL / "lib" / "client.js"
_LOGIN = _EVAL / "login.js"


def _run(body: str) -> dict:
    script = (
        f"import {{ resolveEvalRoute, evalApiBase, evalSessionRoute, "
        f"evalPageRoute, evalWsUrl }} from {json.dumps(_BASE.as_uri())};\n"
        "const report = {};\n"
        f"{body}\n"
        "process.stdout.write(JSON.stringify(report));\n"
    )
    return json.loads(run_node(script))


def _run_client(body: str) -> dict:
    """Run ``lib/client.js`` in Node; its only import is the pure base module."""
    script = (
        f"import {{ OBSERVE_SCHEMA, ObserveClient, runRefFromLocation }} from "
        f"{json.dumps(_CLIENT.as_uri())};\n"
        "const report = {};\n"
        f"{body}\n"
        "process.stdout.write(JSON.stringify(report));\n"
    )
    return json.loads(run_node(script))


_CONNECTION_HARNESS = """
class FakeWebSocket {
  static instances = [];
  constructor(url) {
    this.url = url;
    this.closeCalls = 0;
    FakeWebSocket.instances.push(this);
  }
  close() {
    this.closeCalls += 1;
    this.onclose?.();
  }
}
globalThis.WebSocket = FakeWebSocket;
globalThis.window = { location: { href: 'https://h/eval/run-1/' } };
const timers = [];
globalThis.setTimeout = (callback, delay) => {
  const timer = { callback, delay, cleared: false };
  timers.push(timer);
  return timer;
};
globalThis.clearTimeout = (timer) => {
  if (timer) timer.cleared = true;
};
let snapshotFetches = 0;
globalThis.fetch = async () => {
  snapshotFetches += 1;
  return {
    ok: true,
    json: async () => ({
      schema: OBSERVE_SCHEMA,
      run: { run_id: 'run-1' },
      observation_epoch: 7,
      snapshot_revision: 3,
      stream_boundary: 0,
      execution: { status: 'running' },
    }),
  };
};
async function connectedClient() {
  const states = [];
  const appliedEvents = [];
  const client = new ObserveClient({
    apiBase: '/api/v1/eval-observe/runs/run-1',
    onSnapshot: () => {},
    onEvents: (events) => appliedEvents.push(...events),
    onState: (state, detail) => states.push({ state, detail }),
  });
  await client.start();
  return {
    client,
    socket: FakeWebSocket.instances.at(-1),
    states,
    appliedEvents,
  };
}
"""


@requires_node
def test_routes_resolve_at_the_origin_root() -> None:
    report = _run(
        """
globalThis.document = { baseURI: 'https://h/eval/run-1/' };
report.api = evalApiBase('run-1');
report.session = evalSessionRoute();
report.page = evalPageRoute('run-1');
report.ws = evalWsUrl(report.api, 'https://h/eval/run-1/').href;
"""
    )
    assert report["api"] == "/api/v1/eval-observe/runs/run-1"
    assert report["session"] == "/api/v1/evals/session"
    assert report["page"] == "/eval/run-1/"
    assert report["ws"] == "wss://h/api/v1/eval-observe/runs/run-1/ws"


@requires_node
def test_routes_keep_a_stripped_gateway_prefix() -> None:
    report = _run(
        """
globalThis.document = { baseURI: 'https://gw/aiperf/eval/run-1/' };
report.api = evalApiBase('run-1');
report.session = evalSessionRoute();
report.page = evalPageRoute('run-1');
report.ws = evalWsUrl(report.api, 'https://gw/aiperf/eval/run-1/').href;
report.wsEpoch = (() => {
  const url = evalWsUrl(report.api, 'https://gw/aiperf/eval/run-1/');
  url.searchParams.set('epoch', '7');
  url.searchParams.set('revision', '3');
  return url.href;
})();
"""
    )
    assert report["api"] == "/aiperf/api/v1/eval-observe/runs/run-1"
    assert report["session"] == "/aiperf/api/v1/evals/session"
    assert report["page"] == "/aiperf/eval/run-1/"
    assert report["ws"] == "wss://gw/aiperf/api/v1/eval-observe/runs/run-1/ws"
    assert (
        report["wsEpoch"]
        == "wss://gw/aiperf/api/v1/eval-observe/runs/run-1/ws?epoch=7&revision=3"
    )


@requires_node
def test_routes_degrade_to_origin_root_without_a_document() -> None:
    report = _run(
        """
report.api = evalApiBase('run-1');
report.session = evalSessionRoute();
report.page = evalPageRoute('run-1');
report.route = resolveEvalRoute('../../api/v1/jobs');
"""
    )
    assert report["api"] == "/api/v1/eval-observe/runs/run-1"
    assert report["session"] == "/api/v1/evals/session"
    assert report["page"] == "/eval/run-1/"
    assert report["route"] == "/api/v1/jobs"


@requires_node
def test_run_identity_is_percent_encoded() -> None:
    report = _run(
        """
globalThis.document = { baseURI: 'https://gw/aiperf/eval/kube-ns~run~uid/' };
report.api = evalApiBase('kube-ns~run~uid');
report.page = evalPageRoute('kube-ns~run~uid');
report.encoded = evalApiBase('run id/with space');
"""
    )
    # `~` is unreserved and stays literal; a space and a slash are encoded so
    # the run identity remains one path segment.
    assert report["api"] == "/aiperf/api/v1/eval-observe/runs/kube-ns~run~uid"
    assert report["page"] == "/aiperf/eval/kube-ns~run~uid/"
    assert (
        report["encoded"] == "/aiperf/api/v1/eval-observe/runs/run%20id%2Fwith%20space"
    )


@requires_node
def test_run_id_is_read_from_the_end_of_the_path() -> None:
    """The run id is the final segment of ``<prefix>/eval/<run_id>/``.

    A gateway prefix that itself contains an ``eval`` segment (``/eval/eval/``,
    ``/team/eval/obs/eval/``) must not be mistaken for the run id: anchoring on
    the first ``/eval/`` match reads the prefix instead of the page's own run.
    """
    report = _run_client(
        """
report.root = runRefFromLocation('/eval/run-1/');
report.prefixed = runRefFromLocation('/aiperf/eval/run-1/');
report.evalPrefix = runRefFromLocation('/eval/eval/kube-ns~run~uid/');
report.nested = runRefFromLocation('/team/eval/obs/eval/kube-ns~n~u/');
report.noTrailingSlash = runRefFromLocation('/eval/run-1');
report.notARunPage = runRefFromLocation('/eval/');
"""
    )
    assert report["root"] == "run-1"
    assert report["prefixed"] == "run-1"
    assert report["evalPrefix"] == "kube-ns~run~uid"
    assert report["nested"] == "kube-ns~n~u"
    assert report["noTrailingSlash"] == "run-1"
    assert report["notARunPage"] is None


@requires_node
def test_event_schema_mismatch_is_terminal_without_a_snapshot_refetch() -> None:
    report = _run_client(
        _CONNECTION_HARNESS
        + """
const { client, socket, states, appliedEvents } = await connectedClient();
socket.onmessage({
  data: JSON.stringify({
    frame: 'event',
    envelope: { schema: 'aiperf.eval.observe/2' },
  }),
});
report.schemaMismatch = client.schemaMismatch;
report.retryTimerIsNull = client.retryTimer === null;
report.retryTrial = client.retryTrial;
report.state = client.state;
report.lastState = states.at(-1);
report.socketCloseCalls = socket.closeCalls;
report.appliedEventCount = appliedEvents.length;
const fetchesAfterMismatch = snapshotFetches;
for (const timer of timers) {
  if (!timer.cleared) timer.callback();
}
await Promise.resolve();
report.fetchesAfterMismatch = fetchesAfterMismatch;
report.snapshotFetches = snapshotFetches;
"""
    )
    assert report["schemaMismatch"] is True
    assert report["retryTimerIsNull"] is True
    assert report["retryTrial"] == 0
    assert report["state"] == "disconnected"
    assert report["lastState"] == {
        "state": "disconnected",
        "detail": {"error": "observation schema mismatch"},
    }
    assert report["socketCloseCalls"] == 1
    assert report["appliedEventCount"] == 0
    assert report["fetchesAfterMismatch"] == 1
    assert report["snapshotFetches"] == 1


@requires_node
def test_event_schema_mismatch_invalidates_finalization_poll() -> None:
    report = _run_client(
        _CONNECTION_HARNESS
        + """
const { client, socket } = await connectedClient();
const originalFetch = globalThis.fetch;
let releaseFinalization;
globalThis.fetch = () => new Promise((resolve) => {
  releaseFinalization = () => resolve(originalFetch());
});
socket.onmessage({
  data: JSON.stringify({
    frame: 'event',
    envelope: {
      schema: OBSERVE_SCHEMA,
      run_id: 'run-1',
      observation_epoch: 7,
      stream_sequence: 1,
      kind: 'generation_closed',
    },
  }),
});
const delayedOnClose = socket.onclose;
socket.onclose = null;
socket.onmessage({
  data: JSON.stringify({
    frame: 'event',
    envelope: { schema: 'aiperf.eval.observe/2' },
  }),
});
report.mismatchAtClose = client.schemaMismatch;
globalThis.fetch = originalFetch;
releaseFinalization();
await new Promise((resolve) => setImmediate(resolve));
report.mismatchAfterPoll = client.schemaMismatch;
report.stateAfterPoll = client.state;
delayedOnClose();
report.retryTimerIsNull = client.retryTimer === null;
report.retryTrialAfterClose = client.retryTrial;
for (const timer of timers) {
  if (!timer.cleared) timer.callback();
}
await new Promise((resolve) => setImmediate(resolve));
report.socketCountAfterRetryDrain = FakeWebSocket.instances.length;
report.fetchesAfterRetryDrain = snapshotFetches;
report.stateAfterRetryDrain = client.state;
client.reconnectNow();
await new Promise((resolve) => setImmediate(resolve));
report.explicitReconnect = {
  schemaMismatch: client.schemaMismatch,
  retryTimerIsNull: client.retryTimer === null,
  socketCount: FakeWebSocket.instances.length,
  snapshotFetches,
  state: client.state,
};
client.stop();
"""
    )
    assert report["mismatchAtClose"] is True
    assert report["mismatchAfterPoll"] is True, report
    assert report["stateAfterPoll"] == "disconnected"
    assert report["retryTimerIsNull"] is True
    assert report["retryTrialAfterClose"] == 0
    assert report["socketCountAfterRetryDrain"] == 1
    assert report["fetchesAfterRetryDrain"] == 2
    assert report["stateAfterRetryDrain"] == "disconnected"
    assert report["explicitReconnect"] == {
        "schemaMismatch": False,
        "retryTimerIsNull": True,
        "socketCount": 2,
        "snapshotFetches": 3,
        "state": "catching_up",
    }


@requires_node
def test_snapshot_schema_mismatch_closes_socket_and_ignores_late_frames() -> None:
    report = _run_client(
        _CONNECTION_HARNESS
        + """
const { client, socket, appliedEvents } = await connectedClient();
const originalFetch = globalThis.fetch;
const unhandledRejections = [];
process.on('unhandledRejection', (reason) => {
  unhandledRejections.push(String(reason));
});
client.scheduleReconnect();
globalThis.fetch = async () => {
  snapshotFetches += 1;
  return {
    ok: true,
    json: async () => ({ schema: 'aiperf.eval.observe/2' }),
  };
};
client.finalizationRefresh();
await new Promise((resolve) => setImmediate(resolve));
report.afterPoll = {
  schemaMismatch: client.schemaMismatch,
  retryTimerIsNull: client.retryTimer === null,
  socketCloseCalls: socket.closeCalls,
  socketDetached: client.socket === null,
  socketCount: FakeWebSocket.instances.length,
  snapshotFetches,
  state: client.state,
  unhandledRejections,
};
globalThis.fetch = originalFetch;
socket.onmessage({
  data: JSON.stringify({
    frame: 'event',
    envelope: {
      schema: OBSERVE_SCHEMA,
      run_id: 'run-1',
      observation_epoch: 7,
      stream_sequence: 1,
      kind: 'trial_started',
    },
  }),
});
socket.onmessage({
  data: JSON.stringify({ frame: 'resync_required', reason: 'window_evicted' }),
});
report.afterLateFrames = {
  appliedEventCount: appliedEvents.length,
  retryTimerIsNull: client.retryTimer === null,
  socketCount: FakeWebSocket.instances.length,
  snapshotFetches,
  state: client.state,
};
for (const timer of timers) {
  if (!timer.cleared) timer.callback();
}
await new Promise((resolve) => setImmediate(resolve));
report.afterTimerDrain = {
  schemaMismatch: client.schemaMismatch,
  retryTimerIsNull: client.retryTimer === null,
  socketCount: FakeWebSocket.instances.length,
  snapshotFetches,
  state: client.state,
};
client.reconnectNow();
await new Promise((resolve) => setImmediate(resolve));
report.explicitReconnect = {
  schemaMismatch: client.schemaMismatch,
  retryTimerIsNull: client.retryTimer === null,
  socketCount: FakeWebSocket.instances.length,
  snapshotFetches,
  state: client.state,
};
client.stop();
"""
    )
    assert report["afterPoll"] == {
        "schemaMismatch": True,
        "retryTimerIsNull": True,
        "socketCloseCalls": 1,
        "socketDetached": True,
        "socketCount": 1,
        "snapshotFetches": 2,
        "state": "disconnected",
        "unhandledRejections": [],
    }, report
    assert report["afterLateFrames"] == {
        "appliedEventCount": 0,
        "retryTimerIsNull": True,
        "socketCount": 1,
        "snapshotFetches": 2,
        "state": "disconnected",
    }, report
    assert report["afterTimerDrain"] == {
        "schemaMismatch": True,
        "retryTimerIsNull": True,
        "socketCount": 1,
        "snapshotFetches": 2,
        "state": "disconnected",
    }, report
    assert report["explicitReconnect"] == {
        "schemaMismatch": False,
        "retryTimerIsNull": True,
        "socketCount": 2,
        "snapshotFetches": 3,
        "state": "catching_up",
    }, report


@requires_node
def test_terminal_mismatch_ignores_late_resync_and_finalization() -> None:
    report = _run_client(
        _CONNECTION_HARNESS
        + """
const { client, socket } = await connectedClient();
socket.onmessage({
  data: JSON.stringify({
    frame: 'event',
    envelope: { schema: 'aiperf.eval.observe/2' },
  }),
});
client.finalizationRefresh();
await new Promise((resolve) => setImmediate(resolve));
report.afterFinalization = {
  schemaMismatch: client.schemaMismatch,
  retryTimerIsNull: client.retryTimer === null,
  socketCount: FakeWebSocket.instances.length,
  snapshotFetches,
  state: client.state,
};
await client.resync('trial_page_resync');
report.afterResync = {
  schemaMismatch: client.schemaMismatch,
  retryTimerIsNull: client.retryTimer === null,
  socketCount: FakeWebSocket.instances.length,
  snapshotFetches,
  state: client.state,
};
client.stop();
"""
    )
    terminal = {
        "schemaMismatch": True,
        "retryTimerIsNull": True,
        "socketCount": 1,
        "snapshotFetches": 1,
        "state": "disconnected",
    }
    assert report["afterFinalization"] == terminal, report
    assert report["afterResync"] == terminal, report


@requires_node
def test_explicit_reconnect_after_mismatch_recovers_from_http_503() -> None:
    report = _run_client(
        _CONNECTION_HARNESS
        + """
const { client, socket } = await connectedClient();
const originalFetch = globalThis.fetch;
socket.onmessage({
  data: JSON.stringify({
    frame: 'event',
    envelope: { schema: 'aiperf.eval.observe/2' },
  }),
});
globalThis.fetch = async () => {
  snapshotFetches += 1;
  return { ok: false, status: 503 };
};
client.reconnectNow();
await new Promise((resolve) => setImmediate(resolve));
report.afterFailure = {
  schemaMismatch: client.schemaMismatch,
  retryTimerArmed: client.retryTimer !== null,
  retryTrial: client.retryTrial,
  socketCount: FakeWebSocket.instances.length,
  snapshotFetches,
  state: client.state,
};
globalThis.fetch = originalFetch;
for (const timer of timers) {
  if (!timer.cleared) timer.callback();
}
await new Promise((resolve) => setImmediate(resolve));
report.afterRetry = {
  schemaMismatch: client.schemaMismatch,
  retryTimerIsNull: client.retryTimer === null,
  retryTrial: client.retryTrial,
  socketCount: FakeWebSocket.instances.length,
  snapshotFetches,
  state: client.state,
};
client.stop();
"""
    )
    assert report["afterFailure"] == {
        "schemaMismatch": False,
        "retryTimerArmed": True,
        "retryTrial": 1,
        "socketCount": 1,
        "snapshotFetches": 2,
        "state": "reconnecting",
    }, report
    assert report["afterRetry"] == {
        "schemaMismatch": False,
        "retryTimerIsNull": True,
        "retryTrial": 1,
        "socketCount": 2,
        "snapshotFetches": 3,
        "state": "catching_up",
    }, report


@requires_node
def test_ordinary_socket_close_still_schedules_recovery() -> None:
    report = _run_client(
        _CONNECTION_HARNESS
        + """
const { client, socket } = await connectedClient();
socket.close();
report.schemaMismatch = client.schemaMismatch;
report.retryTimerArmed = client.retryTimer !== null;
report.retryTrial = client.retryTrial;
report.state = client.state;
report.timerCount = timers.filter((timer) => !timer.cleared).length;
report.snapshotFetches = snapshotFetches;
client.stop();
"""
    )
    assert report["schemaMismatch"] is False
    assert report["retryTimerArmed"] is True
    assert report["retryTrial"] == 1
    assert report["state"] == "reconnecting"
    assert report["timerCount"] == 1
    assert report["snapshotFetches"] == 1


def test_login_handoff_shares_the_run_id_resolution() -> None:
    """The login document must resolve the run id through the same helper.

    A duplicated first-``/eval/`` regex would let a prefix containing ``eval``
    break sign-in navigation the same way it would break the app client.
    """
    source = _LOGIN.read_text(encoding="utf-8")
    assert "from './lib/base.js'" in source
    assert "evalRunRefFromLocation" in source


@requires_node
def test_malformed_json_is_an_explicit_terminal_rejection() -> None:
    report = _run_client(
        _CONNECTION_HARNESS
        + """
const { client, socket, states, appliedEvents } = await connectedClient();
socket.onmessage({ data: '{bad json' });
report.state = client.state;
report.detail = states.at(-1).detail;
report.applied = appliedEvents.length;
report.retry = client.retryTimer;
client.stop();
"""
    )
    assert report == {
        "state": "disconnected",
        "detail": {"error": "malformed observation JSON rejected"},
        "applied": 0,
        "retry": None,
    }


@requires_node
def test_finalization_latest_request_wins_and_resync_clears_poll() -> None:
    report = _run_client(
        _CONNECTION_HARNESS
        + """
const { client } = await connectedClient();
const applied = [];
client.onSnapshot = (snapshot) => applied.push(snapshot.final_report?.generation);
const replies = [];
globalThis.fetch = () => new Promise((resolve) => replies.push(resolve));
client.finalizationRefresh();
client.finalizationRefresh();
const doc = (generation) => ({ schema: OBSERVE_SCHEMA, run: {run_id: 'run-1'},
  observation_epoch: 7, snapshot_revision: 4, stream_boundary: 1,
  execution: { status: 'finished' }, final_report: {status: 'available', generation},
  release: 'released' });
replies[1]({ok: true, json: async () => doc(2)});
await new Promise((resolve) => setImmediate(resolve));
replies[0]({ok: true, json: async () => doc(1)});
await new Promise((resolve) => setImmediate(resolve));
report.applied = [...applied];
client.maybeScheduleFinalizationPoll({...doc(2), release: 'unknown'});
const priorTimer = client.finalizationTimer;
const resync = client.resync('window_evicted');
report.timerCleared = priorTimer.cleared && client.finalizationTimer === null;
replies[2]({ok: true, json: async () => doc(3)});
await resync;
report.appliedAfterResync = applied;
client.stop();
"""
    )
    assert report["applied"] == [2]
    assert report["timerCleared"] is True
    assert report["appliedAfterResync"] == [2, 3]


@requires_node
def test_finalization_rejects_foreign_and_older_projection_responses() -> None:
    report = _run_client(
        _CONNECTION_HARNESS
        + """
const { client, states } = await connectedClient();
let applied = 0;
client.onSnapshot = () => applied++;
const base = {schema: OBSERVE_SCHEMA, run: {run_id: 'run-1'}, observation_epoch: 7,
 snapshot_revision: 3, stream_boundary: 0, execution: {status: 'finished'}};
for (const snapshot of [
 {...base, run: {run_id: 'foreign'}}, {...base, observation_epoch: 6},
 {...base, snapshot_revision: 2},
]) {
 globalThis.fetch = async () => ({ok: true, json: async () => snapshot});
 await client.finalizationPoll(client.generation);
}
report.applied = applied;
report.rejected = states.filter((state) => state.detail?.rejected).length;
client.stop();
"""
    )
    assert report == {"applied": 0, "rejected": 3}


@requires_node
def test_snapshot_authorization_refusal_requires_login_not_backoff() -> None:
    report = _run_client(
        _CONNECTION_HARNESS
        + """
report.statuses = [];
for (const status of [401, 403]) {
 const { client, states } = await connectedClient();
 const originalFetch = globalThis.fetch;
 globalThis.fetch = async () => ({ok: false, status});
 await client.finalizationPoll(client.generation);
 report.statuses.push({state: client.state, timer: client.retryTimer,
   finalizationTimer: client.finalizationTimer, error: states.at(-1).detail.error});
 client.stop();
 globalThis.fetch = originalFetch;
}
"""
    )
    for outcome in report["statuses"]:
        assert outcome["state"] == "disconnected"
        assert outcome["timer"] is None
        assert outcome["finalizationTimer"] is None
        assert "sign in again" in outcome["error"]


@requires_node
def test_same_run_report_fold_never_regresses_on_snapshot_or_summary() -> None:
    store = _EVAL / "lib" / "store.js"
    script = rf"""
import {{ readFileSync }} from 'node:fs';
const source = readFileSync({json.dumps(str(store))}, 'utf8').replace(
  /import \{{ signal, computed, effect \}} from '@preact\/signals';/,
  `const signal = (value) => ({{value}});
   const computed = (fn) => ({{get value() {{return fn();}}}});
   const effect = () => {{}};`);
const store = await import('data:text/javascript;base64,' + Buffer.from(source).toString('base64'));
const axis = (generation) => ({{status: 'available', generation, sha256: String(generation), covered_journal_generation: generation}});
const snap = (run, generation) => ({{run: {{run_id: run}}, observation_epoch: 7,
 stream_boundary: 0, final_report: axis(generation), repetitions: []}});
const event = (generation, seq) => ({{run_id: 'run-1', observation_epoch: 7,
 entity_id: {{kind: 'run'}}, authority: 'validated_artifact', entity_revision: seq,
 stream_sequence: seq, kind: 'report_finalized', generation, sha256: String(generation), covered_journal_generation: generation}});
store.applySnapshot(snap('run-1', 1));
store.applyEnvelope(event(2, 1));
store.applySnapshot(snap('run-1', 3));
const afterNewSnapshot = store.finalReport.value.generation;
store.applySnapshot(snap('run-1', 1));
const afterOldSnapshot = store.finalReport.value.generation;
store.applyEnvelope({{...event(1, 2), authority: 'provisional_observation', kind: 'run_summary_observed', final_report: axis(1)}});
const afterSummary = store.finalReport.value.generation;
const stale = {{...axis(3), status: 'stale', latest_journal_generation: 9}};
store.applySnapshot({{...snap('run-1', 3), final_report: stale}});
store.applySnapshot(snap('run-1', 3));
const afterEqualAvailable = store.finalReport.value.status;
store.applySnapshot({{...snap('run-1', 3), final_report: {{...stale, latest_journal_generation: 7}}}});
const afterOlderStale = store.finalReport.value.latest_journal_generation;
store.applySnapshot(snap('run-2', 0));
process.stdout.write(JSON.stringify({{afterNewSnapshot, afterOldSnapshot, afterSummary, afterEqualAvailable, afterOlderStale, crossRun: store.finalReport.value.generation}}));
"""
    report = json.loads(run_node(script))
    assert report == {
        "afterNewSnapshot": 3,
        "afterOldSnapshot": 3,
        "afterSummary": 3,
        "afterEqualAvailable": "stale",
        "afterOlderStale": 9,
        "crossRun": 0,
    }


@requires_node
def test_evidence_401_and_403_are_reauthentication_failures() -> None:
    script = rf"""
import {{fetchEvidencePage}} from {json.dumps(_CLIENT.as_uri())};
const kinds = [];
for (const status of [401, 403]) {{
 globalThis.fetch = async () => ({{ok: false, status, json: async () => ({{error: {{kind: 'out_of_scope'}}}})}});
 try {{ await fetchEvidencePage('/api', 'ev1.example'); }} catch(error) {{kinds.push(error.evidenceKind);}}
}}
process.stdout.write(JSON.stringify(kinds));
"""
    assert json.loads(run_node(script)) == [
        "reauthentication_required",
        "reauthentication_required",
    ]


@requires_node
@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_unknown_attestation_rejects_rows_before_rendering(
    tmp_path: Path, newline: str
) -> None:
    source_path = _EVAL / "components" / "workbench" / "verification.js"
    verification = tmp_path / "verification.js"
    verification.write_bytes(
        source_path.read_text(encoding="utf-8").replace("\n", newline).encode("utf-8")
    )
    script = rf"""
import {{readFileSync}} from 'node:fs';
let source = readFileSync({json.dumps(str(verification))}, 'utf8');
source = source.replace(/import[\s\S]*?from ['"][^'"]+['"];\r?\n/g, '');
source = `const html = (strings, ...values) => strings.reduce((out, part, i) => out + part + (values[i] ?? ''), '');\n` + source;
source += '\nexport {{TrajectoryRowsView}};';
const {{TrajectoryRowsView}} = await import('data:text/javascript;base64,' + Buffer.from(source).toString('base64'));
const results = [undefined, 'future_attestation'].map((attestation) =>
 TrajectoryRowsView({{pages: [{{body: {{attestation, sealed: true, rows: [{{summary: 'protected row'}}]}}}}]}}));
process.stdout.write(JSON.stringify(results));
"""
    for result in json.loads(run_node(script)):
        assert "Evidence rejected" in result
        assert "protected row" not in result
        assert "digest and count verified" not in result
