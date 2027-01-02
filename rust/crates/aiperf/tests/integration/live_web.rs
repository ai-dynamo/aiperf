// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration tests for the local live web server (`live_web::LiveWebServer`):
//! the exact loopback bind and bind-conflict refusal, the page/asset/snapshot
//! routes, Host/Origin/subprotocol guards, the WebSocket
//! snapshot → diff → reset flow through the `aiperf.live.view.v1`
//! subprotocol, cursor replay and typed resets for stale/future bases, and the
//! received-vs-finalized terminal distinction. All probes are raw loopback
//! HTTP/WebSocket clients; observation callbacks are synchronous, so no
//! polling is needed after feeding an event.

use std::io::{Read as _, Write as _};
use std::net::TcpStream;
use std::time::Duration;

use aiperf::live::observation::{
    LiveObservation, ObservationLoss, ObservedTerminal, RunStartedObservation,
};
use aiperf::live::web::LiveWebServer;
use aiperf_core::protocol::runner_v2::PROTOCOL_V2;
use aiperf_core::protocol::runner_v2::RunOutcomeV2;
use aiperf_core::protocol::runner_v2::event::{
    LiveMetricV2, LiveMetricsV2, MetricSum, PhaseKindV2, PhaseLifecycleStateV2,
    PhaseProgressStatsV2, PhaseProgressV2, PhaseStateV2, RunEventKindV2, SnapshotCoverageV2,
    SnapshotScopeV2, WorkerHealthV2, WorkerStatusEntryV2, WorkerStatusV2,
};
use aiperf_results::live_view::bounds::{
    MAX_RETAINED_REVISIONS, MAX_SNAPSHOT_PART_BYTES, MAX_SNAPSHOT_PARTS,
};
use aiperf_results::live_view::envelope::LiveFrame;
use aiperf_results::live_view::identity::{LiveIdentity, SubjectKind};
use aiperf_results::live_view::value::DecimalU64;

const SUBPROTOCOL: &str = "aiperf.live.view.v1";

fn identity(id: &str) -> LiveIdentity {
    LiveIdentity {
        subject: SubjectKind::Run,
        id: id.to_owned(),
        incarnation: DecimalU64(1),
    }
}

fn started(sequence: u64) -> RunStartedObservation {
    RunStartedObservation {
        benchmark_id: "bench-live-web".to_owned(),
        started_at_ns: 1_700_000_000_000_000_000,
        sequence,
    }
}

fn phase_started(sequence: u64) -> PhaseStateV2 {
    PhaseStateV2 {
        protocol_version: PROTOCOL_V2,
        event: RunEventKindV2::PhaseState,
        sequence,
        benchmark_id: "bench-live-web".to_owned(),
        phase_index: 0,
        phase_name: "profiling".to_owned(),
        phase_kind: PhaseKindV2::Profiling,
        revision: sequence,
        state: PhaseLifecycleStateV2::Started,
        observed_at_ns: 1_700_000_000_000_000_000,
        completion_reason: None,
    }
}

fn progress(sequence: u64, completed: u64) -> PhaseProgressV2 {
    PhaseProgressV2 {
        protocol_version: PROTOCOL_V2,
        event: RunEventKindV2::PhaseProgress,
        sequence,
        benchmark_id: "bench-live-web".to_owned(),
        phase_index: 0,
        phase_name: "profiling".to_owned(),
        phase_kind: PhaseKindV2::Profiling,
        revision: sequence,
        observed_at_ns: 1_700_000_000_000_000_000,
        stats: PhaseProgressStatsV2 {
            requests_sent: 10,
            requests_completed: completed,
            total_expected_requests: Some(10),
            ..PhaseProgressStatsV2::default()
        },
    }
}

/// A parsed raw HTTP response.
#[derive(Debug)]
struct RawResponse {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl RawResponse {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    }
}

/// One raw HTTP/1.1 request over loopback; the server closes after
/// `Connection: close`.
fn http(port: u16, request: &str) -> RawResponse {
    let mut stream =
        TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, port)).expect("connect to the server");
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .expect("set read timeout");
    stream.write_all(request.as_bytes()).expect("write request");
    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .expect("read the response to close");
    parse_response(&raw)
}

fn parse_response(raw: &[u8]) -> RawResponse {
    let header_end = raw
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .map(|position| position + 4)
        .expect("the response has a header terminator");
    let head = std::str::from_utf8(&raw[..header_end]).expect("headers are utf-8");
    let mut lines = head.lines();
    let status = lines
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse::<u16>().ok())
        .expect("the status line carries a code");
    let headers = lines
        .filter_map(|line| {
            line.split_once(':')
                .map(|(name, value)| (name.trim().to_owned(), value.trim().to_owned()))
        })
        .collect();
    RawResponse {
        status,
        headers,
        body: raw[header_end..].to_vec(),
    }
}

fn get(port: u16, path: &str) -> RawResponse {
    http(
        port,
        &format!("GET {path} HTTP/1.1\r\nhost: 127.0.0.1:{port}\r\nconnection: close\r\n\r\n"),
    )
}

/// One raw WebSocket handshake; on success returns the socket. `subprotocol`
/// and `origin` are optional headers (the guards under test need their
/// absence).
fn ws_connect(
    port: u16,
    path: &str,
    subprotocol: Option<&str>,
    origin: Option<&str>,
) -> (TcpStream, RawResponse) {
    let mut stream =
        TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, port)).expect("connect to the server");
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .expect("set read timeout");
    let subprotocol_header = subprotocol
        .map(|subprotocol| format!("sec-websocket-protocol: {subprotocol}\r\n"))
        .unwrap_or_default();
    let origin_header = origin
        .map(|origin| format!("origin: {origin}\r\n"))
        .unwrap_or_default();
    let request = format!(
        "GET {path} HTTP/1.1\r\n\
         host: 127.0.0.1:{port}\r\n\
         {origin_header}\
         {subprotocol_header}\
         connection: Upgrade\r\n\
         upgrade: websocket\r\n\
         sec-websocket-version: 13\r\n\
         sec-websocket-key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n"
    );
    stream
        .write_all(request.as_bytes())
        .expect("write the handshake");
    let mut raw = Vec::new();
    let mut byte = [0_u8; 1];
    while !raw.ends_with(b"\r\n\r\n") {
        match stream.read(&mut byte) {
            Ok(0) => break,
            Ok(_) => raw.push(byte[0]),
            Err(error) => panic!("handshake read failed: {error}"),
        }
    }
    let response = parse_response(&raw);
    (stream, response)
}

/// Reads one server→client WebSocket frame (unmasked, unfragmented as
/// tungstenite sends), answering pings; returns (opcode, payload).
fn ws_read_frame(stream: &mut TcpStream) -> (u8, Vec<u8>) {
    let mut header = [0_u8; 2];
    stream
        .read_exact(&mut header)
        .expect("read the frame header");
    let opcode = header[0] & 0x0f;
    let mut length = u64::from(header[1] & 0x7f);
    if length == 126 {
        let mut extended = [0_u8; 2];
        stream.read_exact(&mut extended).expect("extended length");
        length = u64::from(u16::from_be_bytes(extended));
    } else if length == 127 {
        let mut extended = [0_u8; 8];
        stream.read_exact(&mut extended).expect("extended length");
        length = u64::from_be_bytes(extended);
    }
    assert_eq!(header[1] & 0x80, 0, "server frames are unmasked");
    let mut payload = vec![0_u8; usize::try_from(length).expect("a bounded frame")];
    stream.read_exact(&mut payload).expect("read the payload");
    if opcode == 0x9 {
        ws_send_frame(stream, 0xA, &payload);
        return ws_read_frame(stream);
    }
    (opcode, payload)
}

/// Sends one masked client→server frame.
fn ws_send_frame(stream: &mut TcpStream, opcode: u8, payload: &[u8]) {
    let mut frame = vec![0x80 | opcode];
    let mask = [0x42_u8; 4];
    if payload.len() < 126 {
        frame.push(0x80 | payload.len() as u8);
    } else {
        frame.push(0x80 | 126);
        frame.extend_from_slice(&(payload.len() as u16).to_be_bytes());
    }
    frame.extend_from_slice(&mask);
    frame.extend(
        payload
            .iter()
            .enumerate()
            .map(|(index, byte)| byte ^ mask[index % 4]),
    );
    stream.write_all(&frame).expect("write the frame");
}

/// Reads the next text frame as JSON, or the close frame.
fn ws_read_json(stream: &mut TcpStream) -> serde_json::Value {
    let (opcode, payload) = ws_read_frame(stream);
    assert_eq!(opcode, 0x1, "expected a text frame, got opcode {opcode:#x}");
    serde_json::from_slice(&payload).expect("the frame is JSON")
}

fn decoded_snapshot_frames(snapshot: &serde_json::Value) -> Vec<LiveFrame> {
    snapshot["frames"]
        .as_array()
        .expect("snapshot frames")
        .iter()
        .map(|frame| {
            let bytes = serde_json::to_vec(frame).expect("frame JSON");
            assert!(
                bytes.len() <= MAX_SNAPSHOT_PART_BYTES,
                "frame exceeded the production part budget: {} bytes",
                bytes.len()
            );
            LiveFrame::decode(&bytes).expect("every shipped frame decodes")
        })
        .collect()
}

#[test]
fn routes_snapshot_diff_and_terminal_flow() {
    let server = LiveWebServer::start("127.0.0.1", 0, identity("run-live-web")).expect("starts");
    let port = server.port();
    assert_ne!(port, 0);
    assert_eq!(
        server.url(),
        format!("http://127.0.0.1:{port}/runs/run-live-web")
    );

    // The root redirects to the run page; the page and its relatively
    // referenced assets are served under the page prefix and the kube-style
    // `/dashboard/` prefix.
    let root = get(port, "/");
    assert_eq!(root.status, 308, "{root:?}");
    assert_eq!(root.header("location"), Some("/runs/run-live-web"));

    let page = get(port, "/runs/run-live-web");
    assert_eq!(page.status, 200, "{page:?}");
    assert!(
        page.header("content-type")
            .is_some_and(|value| value.starts_with("text/html"))
    );
    assert!(page.body.starts_with(b"<!DOCTYPE html"));
    let csp = page
        .header("content-security-policy")
        .expect("every response carries the CSP");
    assert!(csp.contains("default-src 'self'"), "{csp}");
    assert!(csp.contains("frame-ancestors 'none'"), "{csp}");
    // A bracketed IPv6 literal is not expressible as a CSP `host-source`, so a
    // `ws://[::1]:port` entry is rejected as malformed and silently ignored —
    // it protects nothing and warns in the browser console on every page load.
    // The loopback spelling list must not leak one into the header.
    assert!(
        !csp.contains("//["),
        "a bracketed IPv6 literal is not a valid CSP source: {csp}"
    );
    assert!(csp.contains("ws://127.0.0.1"), "{csp}");
    assert!(csp.contains("ws://localhost"), "{csp}");

    let app_js = get(port, "/runs/app.js");
    assert_eq!(app_js.status, 200, "{app_js:?}");
    assert!(
        app_js
            .header("content-type")
            .is_some_and(|value| value.starts_with("application/javascript"))
    );
    let vendored = get(port, "/runs/vendor/preact.mjs");
    assert_eq!(vendored.status, 200, "{vendored:?}");
    let dashboard_js = get(port, "/dashboard/lib/ws.js");
    assert_eq!(dashboard_js.status, 200, "{dashboard_js:?}");

    let health = get(port, "/healthz");
    assert_eq!(health.status, 200, "{health:?}");
    assert_eq!(health.body, br#"{"status":"ok"}"#);

    // Guards: a foreign Host is refused, unsupported methods are gated, and
    // unknown paths are a plain 404.
    let foreign_host = http(
        port,
        &format!("GET /healthz HTTP/1.1\r\nhost: evil.example:{port}\r\nconnection: close\r\n\r\n"),
    );
    assert_eq!(foreign_host.status, 403, "{foreign_host:?}");
    let localhost = http(
        port,
        &format!("GET /healthz HTTP/1.1\r\nhost: localhost:{port}\r\nconnection: close\r\n\r\n"),
    );
    assert_eq!(localhost.status, 200, "the loopback spelling is admitted");
    let posted = http(
        port,
        &format!(
            "POST /healthz HTTP/1.1\r\nhost: 127.0.0.1:{port}\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
        ),
    );
    assert_eq!(posted.status, 405, "{posted:?}");
    assert_eq!(get(port, "/api/live/runs/run-live-web/config").status, 404);
    assert_eq!(get(port, "/runs/run-live-web/nested/path").status, 404);

    // Feed a synthetic run: started, phase lifecycle, progress.
    server.on_run_started(&started(1));
    server.on_phase_state(&phase_started(2));
    server.on_phase_progress(&progress(3, 4));

    let snapshot = get(port, "/api/live/runs/run-live-web/snapshot");
    assert_eq!(snapshot.status, 200, "{snapshot:?}");
    assert_eq!(snapshot.header("cache-control"), Some("no-store"));
    let snapshot: serde_json::Value =
        serde_json::from_slice(&snapshot.body).expect("the snapshot is JSON");
    assert_eq!(snapshot["schema"], "aiperf.live.view/1");
    assert_eq!(snapshot["identity"]["subject"], "run");
    assert_eq!(snapshot["identity"]["id"], "run-live-web");
    assert_eq!(snapshot["cursor"], "3");
    let frames = snapshot["frames"].as_array().expect("frames");
    assert_eq!(frames[0]["frame"], "snapshot_begin");
    assert_eq!(frames[0]["parts_total"], 1);
    assert_eq!(frames[0]["cursor"], "3");
    assert_eq!(frames[1]["frame"], "snapshot_part");
    // A part carries its subject-typed payload; the view is not flat on the
    // part. `SnapshotPart { index, payload }` and `SnapshotPayload::Run { view }`
    // nest it one level down.
    assert_eq!(frames[1]["payload"]["subject"], "run");
    assert_eq!(
        frames[1]["payload"]["view"]["phases"]["0"]["stats"]["requests_completed"],
        4
    );
    assert_eq!(frames[2]["frame"], "snapshot_end");
    assert_eq!(frames[2]["cursor"], frames[0]["cursor"]);

    // A snapshot for a subject the server does not project is a typed
    // refusal body, not a bare 404.
    let foreign = get(port, "/api/live/runs/someone-else/snapshot");
    assert_eq!(foreign.status, 404, "{foreign:?}");
    let foreign: serde_json::Value =
        serde_json::from_slice(&foreign.body).expect("typed refusal is JSON");
    assert_eq!(foreign["frame"], "refusal");
    assert_eq!(foreign["reason"], "identity_mismatch");

    // The WebSocket requires the exact subprotocol and an admitted origin.
    let ws_path = "/api/live/runs/run-live-web/ws";
    let (_, no_subprotocol) = ws_connect(port, ws_path, None, None);
    assert_eq!(no_subprotocol.status, 400, "{no_subprotocol:?}");
    let (_, wrong_subprotocol) = ws_connect(port, ws_path, Some("aiperf.live.v2"), None);
    assert_eq!(wrong_subprotocol.status, 400, "{wrong_subprotocol:?}");
    let (_, foreign_origin) = ws_connect(
        port,
        ws_path,
        Some(SUBPROTOCOL),
        Some("http://evil.example"),
    );
    assert_eq!(foreign_origin.status, 403, "{foreign_origin:?}");

    // A well-formed subscription: snapshot frames, then live diffs.
    let origin = format!("http://127.0.0.1:{port}");
    let (mut socket, handshake) = ws_connect(port, ws_path, Some(SUBPROTOCOL), Some(&origin));
    assert_eq!(handshake.status, 101, "{handshake:?}");
    assert_eq!(
        handshake.header("sec-websocket-protocol"),
        Some(SUBPROTOCOL)
    );
    assert_eq!(
        handshake.header("sec-websocket-accept"),
        Some("s3pPLMBiTxaQ9kYGzzhZRbK+xOo=")
    );

    let begin = ws_read_json(&mut socket);
    assert_eq!(begin["frame"], "snapshot_begin");
    assert_eq!(begin["cursor"], "3");
    let part = ws_read_json(&mut socket);
    assert_eq!(part["frame"], "snapshot_part");
    assert_eq!(part["payload"]["view"]["identity"]["id"], "run-live-web");
    let end = ws_read_json(&mut socket);
    assert_eq!(end["frame"], "snapshot_end");
    assert_eq!(end["cursor"], "3");

    // The next observation is one diff naming the exact base cursor.
    server.on_phase_progress(&progress(4, 9));
    let diff = ws_read_json(&mut socket);
    assert_eq!(diff["frame"], "diff");
    assert_eq!(diff["base_cursor"], "3");
    assert_eq!(diff["cursor"], "4");
    let ops = diff["batch"]["ops"].as_array().expect("ops");
    assert!(ops.iter().any(|op| op["op"] == "replace_phase"
        && op["key"] == "0"
        && op["row"]["stats"]["requests_completed"] == 9));
    assert!(ops.iter().any(|op| op["op"] == "replace_coverage"));

    // A received terminal is not yet the verified outcome; finalize is.
    server.on_terminal(ObservedTerminal {
        outcome: RunOutcomeV2::Succeeded,
        success: true,
        sequence: 5,
        run_origin_utc_ns: Some(0),
        incomplete_reason: None,
        no_profile_results: false,
        processing_diagnostics: Vec::new(),
        fatal_errors: Vec::new(),
        runtime_submission_invalid_reasons: Vec::new(),
    });
    let diff = ws_read_json(&mut socket);
    assert_eq!(diff["base_cursor"], "4");
    let run = diff["batch"]["ops"]
        .as_array()
        .expect("ops")
        .iter()
        .find(|op| op["op"] == "replace_run")
        .expect("a run replacement")["row"]
        .clone();
    assert_eq!(run["terminal"]["state"], "received");

    server.finalize(true);
    let diff = ws_read_json(&mut socket);
    assert_eq!(diff["base_cursor"], "5");
    assert_eq!(diff["cursor"], "6");
    let run = diff["batch"]["ops"]
        .as_array()
        .expect("ops")
        .iter()
        .find(|op| op["op"] == "replace_run")
        .expect("a run replacement")["row"]
        .clone();
    assert_eq!(run["terminal"]["state"], "finalized");
    assert_eq!(run["terminal"]["success"], true);

    // Observation loss is folded into coverage on the next published diff.
    server.on_observation_loss(ObservationLoss::IngestOverflow);
    let snapshot = get(port, "/api/live/runs/run-live-web/snapshot");
    let snapshot: serde_json::Value =
        serde_json::from_slice(&snapshot.body).expect("the snapshot is JSON");
    assert_eq!(
        snapshot["frames"][1]["payload"]["view"]["coverage"]["lossy"],
        true
    );

    // A retained base cursor replays the exact remaining chain.
    let (mut rejoined, handshake) = ws_connect(
        port,
        &format!("{ws_path}?base=4"),
        Some(SUBPROTOCOL),
        Some(&origin),
    );
    assert_eq!(handshake.status, 101, "{handshake:?}");
    let replayed = ws_read_json(&mut rejoined);
    assert_eq!(replayed["frame"], "diff");
    assert_eq!(replayed["base_cursor"], "4");
    assert_eq!(replayed["cursor"], "5");
    let replayed = ws_read_json(&mut rejoined);
    assert_eq!(replayed["base_cursor"], "5");
    assert_eq!(replayed["cursor"], "6");

    // A client naming another run is refused with the typed terminal reason
    // after the upgrade, so the browser stops reconnecting.
    let (mut foreign, handshake) = ws_connect(
        port,
        "/api/live/runs/someone-else/ws",
        Some(SUBPROTOCOL),
        Some(&origin),
    );
    assert_eq!(handshake.status, 101, "{handshake:?}");
    let refusal = ws_read_json(&mut foreign);
    assert_eq!(refusal["frame"], "refusal");
    assert_eq!(refusal["reason"], "identity_mismatch");
    let (opcode, _) = ws_read_frame(&mut foreign);
    assert_eq!(opcode, 0x8, "the refusal is followed by a close");

    // A client→server application frame is unsupported on the read-only
    // stream: the server closes with 1003.
    let (mut chatty, handshake) = ws_connect(port, ws_path, Some(SUBPROTOCOL), Some(&origin));
    assert_eq!(handshake.status, 101);
    // Drain the bootstrap first.
    for _ in 0..3 {
        ws_read_frame(&mut chatty);
    }
    ws_send_frame(&mut chatty, 0x1, b"cancel");
    let (opcode, payload) = ws_read_frame(&mut chatty);
    assert_eq!(opcode, 0x8, "the read-only stream closes on client data");
    assert_eq!(u16::from_be_bytes([payload[0], payload[1]]), 1003);

    // Shutdown stops the listener and joins the thread; the port refuses new
    // connections afterwards.
    server.shutdown();
    assert!(TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, port)).is_err());
}

#[test]
fn hostile_metric_peers_stay_bounded_through_snapshot_and_diff() {
    let server =
        LiveWebServer::start("127.0.0.1", 0, identity("run-hostile-peers")).expect("starts");
    let port = server.port();
    let oversized = "m".repeat(300_000);
    let observe = |sequence: u64, valid_avg: f64| {
        let metric = |tag: String, avg: Option<f64>, max: Option<f64>| {
            let header = tag.clone();
            LiveMetricV2 {
                tag,
                header,
                unit: "ms".to_owned(),
                avg,
                min: None,
                max,
                p1: None,
                p5: None,
                p10: None,
                p25: None,
                p50: None,
                p75: None,
                p90: None,
                p95: None,
                p99: None,
                std: None,
                count: None,
                sum: None,
                current: None,
            }
        };
        LiveMetricsV2 {
            profiling_final_sequence: None,
            protocol_version: PROTOCOL_V2,
            event: RunEventKindV2::LiveMetrics,
            sequence,
            benchmark_id: "bench-live-web".to_owned(),
            scope: SnapshotScopeV2::Run,
            revision: sequence,
            observed_at_ns: 1_700_000_000_000_000_000 + sequence as i64,
            coverage: SnapshotCoverageV2 {
                worker_groups_observed: 1,
                worker_groups_expected: 1,
                stale_worker_groups: Vec::new(),
            },
            metrics: vec![
                metric("nonfinite".to_owned(), Some(f64::NAN), Some(7.0)),
                metric(oversized.clone(), Some(9.0), Some(9.0)),
                metric("valid-peer".to_owned(), Some(valid_avg), Some(valid_avg)),
            ],
        }
    };

    server.on_live_metrics(&observe(1, 12.5));
    let initial = get(port, "/api/live/runs/run-hostile-peers/snapshot");
    assert_eq!(initial.status, 200, "{initial:?}");
    let initial: serde_json::Value =
        serde_json::from_slice(&initial.body).expect("the production snapshot is JSON");
    let _ = decoded_snapshot_frames(&initial);
    assert_eq!(initial["cursor"], "1");
    assert_eq!(initial["frames"][0]["coverage"]["lossy"], true);
    let view = &initial["frames"][1]["payload"]["view"];
    assert_eq!(view["coverage"]["lossy"], true);
    let metrics = view["metrics"].as_object().expect("metric rows");
    assert!(
        !metrics.contains_key(&oversized),
        "only the oversized row is omitted"
    );
    assert!(
        metrics["nonfinite"].is_object(),
        "the nonfinite row survives"
    );
    assert!(
        metrics["nonfinite"].get("avg").is_none(),
        "only NaN is absent"
    );
    assert_eq!(metrics["nonfinite"]["max"], 7.0);
    assert_eq!(metrics["valid-peer"]["avg"], 12.5);

    // Join at the published cursor. The next hostile observation must produce
    // an ordinary diff, not resurrect either offender or reset the subscriber.
    let origin = format!("http://127.0.0.1:{port}");
    let (mut socket, handshake) = ws_connect(
        port,
        "/api/live/runs/run-hostile-peers/ws?base=1",
        Some(SUBPROTOCOL),
        Some(&origin),
    );
    assert_eq!(handshake.status, 101, "{handshake:?}");
    server.on_live_metrics(&observe(2, 13.5));
    let diff = ws_read_json(&mut socket);
    assert_eq!(diff["frame"], "diff", "the next publication must not reset");
    assert_eq!(diff["base_cursor"], "1");
    assert_eq!(diff["cursor"], "2");
    let ops = diff["batch"]["ops"].as_array().expect("diff operations");
    let valid = ops
        .iter()
        .find(|op| op["op"] == "replace_metric" && op["key"] == "valid-peer")
        .expect("the valid peer advances");
    assert_eq!(valid["row"]["avg"], 13.5);
    assert!(ops.iter().all(|op| op["key"] != oversized));
    for op in ops.iter().filter(|op| op["key"] == "nonfinite") {
        assert!(op["row"].get("avg").is_none(), "NaN never resurrects");
        assert_eq!(op["row"]["max"], 7.0);
    }

    let next = get(port, "/api/live/runs/run-hostile-peers/snapshot");
    assert_eq!(next.status, 200, "{next:?}");
    let next: serde_json::Value =
        serde_json::from_slice(&next.body).expect("the next production snapshot is JSON");
    let _ = decoded_snapshot_frames(&next);
    let metrics = next["frames"][1]["payload"]["view"]["metrics"]
        .as_object()
        .expect("next metric rows");
    assert!(!metrics.contains_key(&oversized));
    assert!(metrics["nonfinite"].get("avg").is_none());
    assert_eq!(metrics["nonfinite"]["max"], 7.0);
    assert_eq!(metrics["valid-peer"]["avg"], 13.5);
    assert_eq!(next["frames"][0]["coverage"]["lossy"], true);
    server.shutdown();
}

#[test]
fn an_unpageable_snapshot_refuses_websocket_join_then_closes() {
    let server = LiveWebServer::start("127.0.0.1", 0, identity("run-no-snapshot")).expect("starts");
    let port = server.port();
    let workers = (0..(MAX_SNAPSHOT_PARTS as usize + 1) * 16)
        .map(|index| WorkerStatusEntryV2 {
            // Each bounded row is about 16 KiB, so the complete worker table
            // needs more than MAX_SNAPSHOT_PARTS rather than degrading to a
            // smaller snapshot or dropping an individually oversized row.
            worker_id: format!("{index:04}-{}", "w".repeat(16 * 1024)),
            status: WorkerHealthV2::Healthy,
            tasks_total: 0,
            tasks_completed: 0,
            tasks_failed: 0,
            cpu_percent: None,
            rss_bytes: None,
            read_chars: None,
            write_chars: None,
        })
        .collect();
    server.on_worker_status(&WorkerStatusV2 {
        protocol_version: PROTOCOL_V2,
        event: RunEventKindV2::WorkerStatus,
        sequence: 1,
        benchmark_id: "bench-live-web".to_owned(),
        revision: 1,
        observed_at_ns: 1_700_000_000_000_000_000,
        workers,
    });

    let origin = format!("http://127.0.0.1:{port}");
    let (mut socket, handshake) = ws_connect(
        port,
        "/api/live/runs/run-no-snapshot/ws",
        Some(SUBPROTOCOL),
        Some(&origin),
    );
    assert_eq!(handshake.status, 101, "{handshake:?}");
    let refusal = ws_read_json(&mut socket);
    assert_eq!(refusal["frame"], "refusal");
    assert_eq!(refusal["schema"], "aiperf.live.view/1");
    assert_eq!(refusal["reason"], "snapshot_unavailable");
    let (opcode, _) = ws_read_frame(&mut socket);
    assert_eq!(opcode, 0x8, "the refusal is followed by a close");
    server.shutdown();
}

#[test]
fn stale_and_future_base_cursors_get_typed_resets() {
    let server = LiveWebServer::start("127.0.0.1", 0, identity("run-cursors")).expect("starts");
    let port = server.port();
    let origin = format!("http://127.0.0.1:{port}");
    let events = MAX_RETAINED_REVISIONS as u64 + 10;
    for sequence in 1..=events {
        server.on_phase_progress(&progress(sequence, sequence));
    }

    // A base older than the retained window resets with cursor_expired.
    let (mut stale, handshake) = ws_connect(
        port,
        "/api/live/runs/run-cursors/ws?base=0",
        Some(SUBPROTOCOL),
        Some(&origin),
    );
    assert_eq!(handshake.status, 101, "{handshake:?}");
    let reset = ws_read_json(&mut stale);
    assert_eq!(reset["frame"], "reset");
    assert_eq!(reset["reason"], "cursor_expired");
    let (opcode, _) = ws_read_frame(&mut stale);
    assert_eq!(opcode, 0x8, "the reset is followed by a close");

    // A future cursor is a server/client disagreement, not a resync.
    let (mut future, handshake) = ws_connect(
        port,
        &format!("/api/live/runs/run-cursors/ws?base={}", events + 500),
        Some(SUBPROTOCOL),
        Some(&origin),
    );
    assert_eq!(handshake.status, 101, "{handshake:?}");
    let reset = ws_read_json(&mut future);
    assert_eq!(reset["frame"], "reset");
    assert_eq!(reset["reason"], "cursor_ahead");

    // A garbage cursor never reaches the socket.
    let (_, invalid) = ws_connect(
        port,
        "/api/live/runs/run-cursors/ws?base=nope",
        Some(SUBPROTOCOL),
        Some(&origin),
    );
    assert_eq!(invalid.status, 400, "{invalid:?}");

    // A base exactly at the current revision joins live with no replay: the
    // next observation arrives as that base's successor diff.
    let (mut current, handshake) = ws_connect(
        port,
        &format!("/api/live/runs/run-cursors/ws?base={events}"),
        Some(SUBPROTOCOL),
        Some(&origin),
    );
    assert_eq!(handshake.status, 101, "{handshake:?}");
    server.on_phase_progress(&progress(events + 1, events + 1));
    let diff = ws_read_json(&mut current);
    assert_eq!(diff["frame"], "diff");
    assert_eq!(diff["base_cursor"], events.to_string());
    assert_eq!(diff["cursor"], (events + 1).to_string());

    server.shutdown();
}

#[test]
fn a_bind_conflict_is_a_hard_error() {
    let held = std::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
        .expect("hold a loopback port");
    let port = held.local_addr().expect("the held address").port();
    let conflict = LiveWebServer::start("127.0.0.1", port, identity("run-conflict"));
    let error = match conflict {
        Ok(_) => panic!("a taken port must refuse the server"),
        Err(error) => error,
    };
    assert!(
        format!("{error:#}").contains("bind"),
        "the refusal names the bind: {error:#}"
    );
    drop(held);
    // The port is usable again once released; no silent port substitution.
    let server = LiveWebServer::start("127.0.0.1", port, identity("run-conflict")).expect("binds");
    assert_eq!(server.port(), port);
    server.shutdown();

    // An identity id that could not be embedded raw in the served paths is
    // refused at construction, before any bind.
    let invalid = LiveWebServer::start("127.0.0.1", 0, identity("../escape"));
    assert!(invalid.is_err());
}

#[test]
fn head_requests_report_the_get_length() {
    let server = LiveWebServer::start("127.0.0.1", 0, identity("run-head")).expect("starts");
    let port = server.port();
    let head = http(
        port,
        &format!(
            "HEAD /runs/app.js HTTP/1.1\r\nhost: 127.0.0.1:{port}\r\nconnection: close\r\n\r\n"
        ),
    );
    assert_eq!(head.status, 200, "{head:?}");
    assert!(head.body.is_empty());
    let get = get(port, "/runs/app.js");
    assert_eq!(
        head.header("content-length"),
        get.header("content-length"),
        "HEAD reports the GET length"
    );
    server.shutdown();
}

/// The local `--api-port` surface serves the live-observation routes and the
/// restored read-only results routes rather than the full FastAPI
/// service. This pins status, media type and body shape for those routes, and
/// the refusal of unrelated Python-service routes; results status/list/download is
/// exercised separately against a results-enabled listener.
#[test]
fn the_served_surface_is_the_live_view_and_python_service_routes_are_refused() {
    let server = LiveWebServer::start("127.0.0.1", 0, identity("run-surface")).expect("starts");
    let port = server.port();
    server.on_run_started(&started(1));

    // Every JSON body names its media type. A strict client parses a body
    // without one as an opaque byte stream, so the type is part of the
    // contract rather than a convenience.
    let health = get(port, "/healthz");
    assert_eq!(health.status, 200, "{health:?}");
    assert_eq!(
        health.header("content-type"),
        Some("application/json"),
        "{health:?}"
    );
    assert_eq!(health.body, br#"{"status":"ok"}"#);

    // The read-only live projection route: JSON, never cached.
    let snapshot = get(port, "/api/live/runs/run-surface/snapshot");
    assert_eq!(snapshot.status, 200, "{snapshot:?}");
    assert_eq!(snapshot.header("content-type"), Some("application/json"));
    assert_eq!(snapshot.header("cache-control"), Some("no-store"));
    let snapshot: serde_json::Value =
        serde_json::from_slice(&snapshot.body).expect("the snapshot is JSON");
    assert_eq!(snapshot["schema"], "aiperf.live.view/1");
    assert_eq!(snapshot["identity"]["id"], "run-surface");

    // The page is the only HTML surface, and the root redirects to it.
    let page = get(port, "/runs/run-surface");
    assert_eq!(page.status, 200, "{page:?}");
    assert!(
        page.header("content-type")
            .is_some_and(|value| value.starts_with("text/html")),
        "{page:?}"
    );
    let root = get(port, "/");
    assert_eq!(root.status, 308, "{root:?}");
    assert_eq!(root.header("location"), Some("/runs/run-surface"));

    // The guards refuse with JSON media types too.
    let foreign_host = http(
        port,
        &format!("GET /healthz HTTP/1.1\r\nhost: evil.example:{port}\r\nconnection: close\r\n\r\n"),
    );
    assert_eq!(foreign_host.status, 403, "{foreign_host:?}");
    assert_eq!(
        foreign_host.header("content-type"),
        Some("application/json"),
        "{foreign_host:?}"
    );
    let posted = http(
        port,
        &format!(
            "POST /healthz HTTP/1.1\r\nhost: 127.0.0.1:{port}\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
        ),
    );
    assert_eq!(posted.status, 405, "{posted:?}");
    assert_eq!(posted.header("allow"), Some("GET, HEAD"));
    assert_eq!(
        posted.header("content-type"),
        Some("application/json"),
        "{posted:?}"
    );

    // HEAD reports the GET status and length and carries no body.
    let health_head = http(
        port,
        &format!("HEAD /healthz HTTP/1.1\r\nhost: 127.0.0.1:{port}\r\nconnection: close\r\n\r\n"),
    );
    assert!(health_head.body.is_empty(), "{health_head:?}");
    assert_eq!(
        health_head.header("content-length"),
        health.header("content-length"),
        "HEAD reports the GET length"
    );
    assert_eq!(
        health_head.status, health.status,
        "HEAD reports the GET status"
    );

    // A WebSocket route is the one place HEAD is refused rather than served:
    // it passes the outer gate and meets the upgrade handler's GET-only gate.
    let ws_head = http(
        port,
        &format!(
            "HEAD /api/live/runs/run-surface/ws HTTP/1.1\r\nhost: 127.0.0.1:{port}\r\nconnection: close\r\n\r\n"
        ),
    );
    assert_eq!(ws_head.status, 405, "{ws_head:?}");
    assert_eq!(ws_head.header("allow"), Some("GET"), "{ws_head:?}");
    assert_eq!(
        ws_head.header("content-type"),
        Some("application/json"),
        "{ws_head:?}"
    );

    // The pre-upgrade WebSocket refusals are JSON too. Without these
    // assertions a site reverted to `finalize` would still pass on status.
    let ws_path = "/api/live/runs/run-surface/ws";
    let (_, no_subprotocol) = ws_connect(port, ws_path, None, None);
    assert_eq!(no_subprotocol.status, 400, "{no_subprotocol:?}");
    assert_eq!(
        no_subprotocol.header("content-type"),
        Some("application/json"),
        "{no_subprotocol:?}"
    );
    let (_, foreign_origin) = ws_connect(
        port,
        ws_path,
        Some(SUBPROTOCOL),
        Some("http://evil.example"),
    );
    assert_eq!(foreign_origin.status, 403, "{foreign_origin:?}");
    assert_eq!(
        foreign_origin.header("content-type"),
        Some("application/json"),
        "{foreign_origin:?}"
    );
    let (_, bad_cursor) = ws_connect(
        port,
        &format!("{ws_path}?base=nope"),
        Some(SUBPROTOCOL),
        None,
    );
    assert_eq!(bad_cursor.status, 400, "{bad_cursor:?}");
    assert_eq!(
        bad_cursor.header("content-type"),
        Some("application/json"),
        "{bad_cursor:?}"
    );

    // `ws_connect` always sends `sec-websocket-key`, so the missing-key refusal
    // needs a raw request. It is the fifth of the six JSON sites. The request
    // deliberately asks for `connection: close` rather than an upgrade: the key
    // check runs before any upgrade, and a close lets the probe read to EOF.
    let no_key = http(
        port,
        &format!(
            "GET {ws_path} HTTP/1.1\r\nhost: 127.0.0.1:{port}\r\nsec-websocket-protocol: {SUBPROTOCOL}\r\nconnection: close\r\n\r\n"
        ),
    );
    assert_eq!(no_key.status, 400, "{no_key:?}");
    assert_eq!(
        no_key.header("content-type"),
        Some("application/json"),
        "{no_key:?}"
    );
    let no_key: serde_json::Value =
        serde_json::from_slice(&no_key.body).expect("the refusal is JSON");
    assert_eq!(no_key["error"], "missing_websocket_key");

    // Unrelated Python-service routes are refused — a JSON error body, never
    // an answer shaped like the Python service under the same name. The results routes
    // are exercised against a results-enabled server below.
    for path in [
        "/api/config",
        "/api/run",
        "/api/metrics",
        "/api/progress",
        "/api/workers",
        "/api/results/upload/profile_export_aiperf.json",
        "/api/server-metrics",
        "/api/dataset/data",
        "/api/dataset/index",
        "/api/dataset/state",
        "/api/debug/pod-states",
        "/api/debug/worker-startup-states",
        "/api/shutdown",
        "/readyz",
        "/ws",
        "/docs",
        "/redoc",
        "/openapi.json",
        "/dashboard-v2",
        "/static-vendor/prism-core.js",
        "/api/tokenizer/gpt2/bundle",
    ] {
        let refused = get(port, path);
        assert_eq!(refused.status, 404, "{path} -> {refused:?}");
        assert_eq!(
            refused.header("content-type"),
            Some("application/json"),
            "{path} -> {refused:?}"
        );
        let body: serde_json::Value = serde_json::from_slice(&refused.body)
            .unwrap_or_else(|_| panic!("{path} must refuse with a JSON body: {refused:?}"));
        assert_eq!(body["error"], "not found", "{path}");

        // HEAD passes the outer gate and reaches the same refusal: the same
        // status and length, no body.
        let head = http(
            port,
            &format!("HEAD {path} HTTP/1.1\r\nhost: 127.0.0.1:{port}\r\nconnection: close\r\n\r\n"),
        );
        assert_eq!(head.status, 404, "HEAD {path} -> {head:?}");
        assert!(head.body.is_empty(), "HEAD {path} -> {head:?}");
        assert_eq!(
            head.header("content-length"),
            refused.header("content-length"),
            "HEAD {path} reports the GET length"
        );

        // Any other method meets the method gate before routing: 405, still a
        // JSON refusal, never a non-JSON answer.
        let posted = http(
            port,
            &format!(
                "POST {path} HTTP/1.1\r\nhost: 127.0.0.1:{port}\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
            ),
        );
        assert_eq!(posted.status, 405, "POST {path} -> {posted:?}");
        assert_eq!(posted.header("allow"), Some("GET, HEAD"), "POST {path}");
        assert_eq!(
            posted.header("content-type"),
            Some("application/json"),
            "POST {path} -> {posted:?}"
        );
    }

    server.shutdown();
}

/// `GET /metrics` serves the oracle's Prometheus text exposition of the run:
/// the `aiperf_info` metadata gauge first, then one summary block per
/// distribution metric (every present percentile as a quantile line, then the
/// `_sum`/`_count` companions) and one gauge block per scalar statistic.
#[test]
fn prometheus_metrics_serves_the_run_exposition() {
    let info_labels = vec![
        ("benchmark_id".to_owned(), "bm-1".to_owned()),
        ("model".to_owned(), "m".to_owned()),
        ("endpoint_type".to_owned(), "chat".to_owned()),
        ("streaming".to_owned(), "false".to_owned()),
    ];
    let server =
        LiveWebServer::start_with_info_labels("127.0.0.1", 0, identity("run-metrics"), info_labels)
            .expect("starts");
    let port = server.port();

    // Before any observation the exposition is the info block alone, exactly
    // as the oracle emits a truthy label set with an empty metric list.
    let empty = get(port, "/metrics");
    assert_eq!(empty.status, 200, "{empty:?}");
    assert_eq!(
        empty.header("content-type"),
        Some("text/plain; charset=utf-8")
    );
    assert_eq!(
        String::from_utf8(empty.body).expect("utf-8"),
        format!(
            "# HELP aiperf_info AIPerf benchmark information\n# TYPE aiperf_info gauge\naiperf_info{{benchmark_id=\"bm-1\",model=\"m\",endpoint_type=\"chat\",streaming=\"false\",version=\"{}\"}} 1\n\n",
            env!("CARGO_PKG_VERSION")
        )
    );

    server.on_live_metrics(&LiveMetricsV2 {
        profiling_final_sequence: None,
        protocol_version: PROTOCOL_V2,
        event: RunEventKindV2::LiveMetrics,
        sequence: 1,
        benchmark_id: "bm-1".to_owned(),
        scope: SnapshotScopeV2::Run,
        revision: 1,
        observed_at_ns: 1,
        coverage: SnapshotCoverageV2 {
            worker_groups_observed: 1,
            worker_groups_expected: 1,
            stale_worker_groups: Vec::new(),
        },
        metrics: vec![
            LiveMetricV2 {
                tag: "request_latency".to_owned(),
                header: "Request Latency".to_owned(),
                unit: "ms".to_owned(),
                avg: Some(100.0),
                min: Some(10.0),
                max: Some(200.0),
                p1: Some(11.0),
                p5: Some(12.0),
                p10: Some(13.0),
                p25: Some(14.0),
                p50: Some(95.0),
                p75: Some(150.0),
                p90: Some(180.0),
                p95: Some(190.0),
                p99: Some(195.0),
                std: Some(2.5),
                count: Some(500),
                sum: Some(MetricSum::Float(50000.0)),
                current: None,
            },
            LiveMetricV2 {
                tag: "request_count".to_owned(),
                header: "Request Count".to_owned(),
                unit: "requests".to_owned(),
                avg: Some(98.0),
                min: None,
                max: None,
                p1: None,
                p5: None,
                p10: None,
                p25: None,
                p50: None,
                p75: None,
                p90: None,
                p95: None,
                p99: None,
                std: None,
                count: None,
                sum: None,
                current: None,
            },
        ],
    });

    let metrics = get(port, "/metrics");
    assert_eq!(metrics.status, 200, "{metrics:?}");
    assert_eq!(
        metrics.header("content-type"),
        Some("text/plain; charset=utf-8")
    );
    let body = String::from_utf8(metrics.body).expect("utf-8");
    let labels = "benchmark_id=\"bm-1\",model=\"m\",endpoint_type=\"chat\",streaming=\"false\"";
    let expected = format!(
        concat!(
            "# HELP aiperf_info AIPerf benchmark information\n",
            "# TYPE aiperf_info gauge\n",
            "aiperf_info{{{labels},version=\"{version}\"}} 1\n",
            "\n",
            "# HELP aiperf_request_count_avg_requests Request Count average (in requests)\n",
            "# TYPE aiperf_request_count_avg_requests gauge\n",
            "aiperf_request_count_avg_requests{{{labels}}} 98.0\n",
            "# HELP aiperf_request_latency_ms Request Latency (in ms)\n",
            "# TYPE aiperf_request_latency_ms summary\n",
            "aiperf_request_latency_ms{{{labels},quantile=\"0.01\"}} 11.0\n",
            "aiperf_request_latency_ms{{{labels},quantile=\"0.05\"}} 12.0\n",
            "aiperf_request_latency_ms{{{labels},quantile=\"0.1\"}} 13.0\n",
            "aiperf_request_latency_ms{{{labels},quantile=\"0.25\"}} 14.0\n",
            "aiperf_request_latency_ms{{{labels},quantile=\"0.5\"}} 95.0\n",
            "aiperf_request_latency_ms{{{labels},quantile=\"0.75\"}} 150.0\n",
            "aiperf_request_latency_ms{{{labels},quantile=\"0.9\"}} 180.0\n",
            "aiperf_request_latency_ms{{{labels},quantile=\"0.95\"}} 190.0\n",
            "aiperf_request_latency_ms{{{labels},quantile=\"0.99\"}} 195.0\n",
            "aiperf_request_latency_ms_sum{{{labels}}} 50000.0\n",
            "aiperf_request_latency_ms_count{{{labels}}} 500\n",
            "# HELP aiperf_request_latency_avg_ms Request Latency average (in ms)\n",
            "# TYPE aiperf_request_latency_avg_ms gauge\n",
            "aiperf_request_latency_avg_ms{{{labels}}} 100.0\n",
            "# HELP aiperf_request_latency_min_ms Request Latency minimum (in ms)\n",
            "# TYPE aiperf_request_latency_min_ms gauge\n",
            "aiperf_request_latency_min_ms{{{labels}}} 10.0\n",
            "# HELP aiperf_request_latency_max_ms Request Latency maximum (in ms)\n",
            "# TYPE aiperf_request_latency_max_ms gauge\n",
            "aiperf_request_latency_max_ms{{{labels}}} 200.0\n",
            "# HELP aiperf_request_latency_std_ms Request Latency standard deviation (in ms)\n",
            "# TYPE aiperf_request_latency_std_ms gauge\n",
            "aiperf_request_latency_std_ms{{{labels}}} 2.5\n",
        ),
        labels = labels,
        version = env!("CARGO_PKG_VERSION"),
    );
    assert_eq!(body, expected);

    // A sweep projection has no run identity to describe, so the route stays a
    // plain 404 there.
    let sweep = LiveWebServer::start_sweep(
        "127.0.0.1",
        0,
        LiveIdentity {
            subject: SubjectKind::Sweep,
            id: "sweep-metrics".to_owned(),
            incarnation: DecimalU64(1),
        },
    )
    .expect("starts");
    assert_eq!(get(sweep.port(), "/metrics").status, 404);
    sweep.shutdown();
    server.shutdown();
}

#[cfg(feature = "test-util")]
fn terminal_results_hold_is_served(grace: Option<Duration>) {
    let directory = tempfile::tempdir().expect("artifact directory");
    let report = br#"{"summary":{"start_time":1,"end_time":2,"was_cancelled":false},"metrics":{"request_count":{"type":"counter","unit":"requests","series":[{"stats":{"total":1}}]}}}"#;
    std::fs::write(directory.path().join(".aiperf_results_ready.json"), b"{}")
        .expect("ready marker");
    std::fs::write(directory.path().join("profile_export_aiperf.json"), report).expect("report");
    let server = LiveWebServer::start_results_probe(
        "127.0.0.1",
        0,
        identity("run-results-hold"),
        directory.path().to_owned(),
        grace,
    )
    .expect("starts results listener");
    let port = server.port();
    // Validate non-terminal artifacts before finalization, when no grace is
    // active. These requests cannot spend the window being measured below.
    let listing = get(port, "/api/results/list");
    assert_eq!(listing.status, 200, "{listing:?}");
    let listing: serde_json::Value = serde_json::from_slice(&listing.body).expect("listing JSON");
    assert_eq!(listing["ready"], true);
    let download = get(port, "/api/results/files/profile_export_aiperf.json");
    assert_eq!(download.status, 200, "{download:?}");
    assert_eq!(download.body, report);

    let missing_get = get(port, "/api/results/files/missing.json");
    let missing_head = http(
        port,
        &format!(
            "HEAD /api/results/files/missing.json HTTP/1.1\r\nhost: 127.0.0.1:{port}\r\nconnection: close\r\n\r\n"
        ),
    );
    assert_eq!(missing_get.status, 404, "{missing_get:?}");
    assert_eq!(missing_head.status, 404, "{missing_head:?}");
    assert!(missing_head.body.is_empty(), "{missing_head:?}");
    assert_eq!(
        missing_head.header("content-length"),
        missing_get.header("content-length"),
        "HEAD on an error reports the GET content length"
    );
    for reserved in [
        ".AIPERF_RESULTS_READY.JSON",
        ".AIPERF_RESULTS_PROCESSING.JSON",
        ".AIPERF-SERVER-METRICS-private/history.sqlite",
    ] {
        let response = get(port, &format!("/api/results/files/{reserved}"));
        assert_eq!(response.status, 400, "{reserved} -> {response:?}");
    }

    server.on_terminal(ObservedTerminal {
        outcome: RunOutcomeV2::Succeeded,
        success: true,
        sequence: 1,
        run_origin_utc_ns: Some(0),
        incomplete_reason: None,
        no_profile_results: false,
        processing_diagnostics: Vec::new(),
        fatal_errors: Vec::new(),
        runtime_submission_invalid_reasons: Vec::new(),
    });
    server.finalize(true);

    let hold_started = server.take_hold_started();
    let (started_tx, started_rx) = std::sync::mpsc::channel();
    let shutdown = std::thread::spawn(move || {
        started_tx.send(()).expect("shutdown barrier");
        server.shutdown();
    });
    started_rx.recv().expect("shutdown started");
    let hold_deadline_ns = hold_started
        .recv()
        .expect("accept loop entered the post-complete hold");
    let snapshot = get(port, "/api/live/runs/run-results-hold/snapshot");
    assert_eq!(snapshot.status, 200, "{snapshot:?}");
    assert!(
        String::from_utf8_lossy(&snapshot.body).contains("finalized"),
        "terminal snapshot was observable"
    );
    let held_status = get(port, "/api/results");
    assert_eq!(held_status.status, 200, "{held_status:?}");
    let held_status: serde_json::Value =
        serde_json::from_slice(&held_status.body).expect("held status JSON");
    assert_eq!(held_status["status"], "complete");
    assert_eq!(held_status["results"]["results"]["records"][0]["avg"], 1.0);
    shutdown.join().expect("listener shutdown completed");
    let retired_ns = aiperf_core::clock::process_anchor().now_ns();
    assert!(
        retired_ns >= hold_deadline_ns,
        "shutdown retired at {retired_ns}, before the listener deadline {hold_deadline_ns}"
    );
    assert!(
        TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, port)).is_err(),
        "the listener closes after the grace expires"
    );
}

/// The reader and presentation drainer can remain wedged with their
/// observation handle alive without retaining the listener owner. The parent
/// still enters the terminal hold, serves the finalized snapshot and results,
/// and retires the socket on the ordinary deadline.
#[cfg(feature = "test-util")]
#[test]
fn wedged_observation_owner_does_not_prevent_terminal_listener_hold() {
    let directory = tempfile::tempdir().expect("artifact directory");
    std::fs::write(
        directory.path().join("profile_export_aiperf.json"),
        br#"{"summary":{"start_time":1,"end_time":2,"was_cancelled":false},"metrics":{"request_count":{"type":"counter","unit":"requests","series":[{"stats":{"total":1}}]}}}"#,
    )
    .expect("committed report");
    let server = LiveWebServer::start_results_probe(
        "127.0.0.1",
        0,
        identity("run-wedged-observer"),
        directory.path().to_owned(),
        Some(Duration::from_secs(1)),
    )
    .expect("starts results listener");
    let port = server.port();
    let observer = server.observation_probe();
    observer.on_terminal(ObservedTerminal {
        outcome: RunOutcomeV2::Succeeded,
        success: true,
        sequence: 1,
        run_origin_utc_ns: Some(0),
        incomplete_reason: None,
        no_profile_results: false,
        processing_diagnostics: Vec::new(),
        fatal_errors: Vec::new(),
        runtime_submission_invalid_reasons: Vec::new(),
    });
    observer.finalize(true);
    let hold_started = server.take_hold_started();
    let shutdown = std::thread::spawn(move || server.shutdown());
    hold_started
        .recv()
        .expect("the listener entered its hold with the observer still alive");
    let snapshot = get(port, "/api/live/runs/run-wedged-observer/snapshot");
    assert_eq!(snapshot.status, 200, "{snapshot:?}");
    assert!(String::from_utf8_lossy(&snapshot.body).contains("finalized"));
    let results = get(port, "/api/results");
    assert_eq!(results.status, 200, "{results:?}");
    let results: serde_json::Value = serde_json::from_slice(&results.body).expect("results JSON");
    assert_eq!(results["status"], "complete");
    shutdown.join().expect("listener shutdown completed");
    assert!(TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, port)).is_err());
    drop(observer);
}

#[cfg(feature = "test-util")]
#[test]
fn results_listener_holds_for_one_second_after_terminal_publication() {
    terminal_results_hold_is_served(Some(Duration::from_secs(1)));
}

#[cfg(feature = "test-util")]
#[test]
fn results_listener_holds_for_the_shipped_default_after_terminal_publication() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            "results_listener_holds_for_the_shipped_default_after_terminal_publication"
        ),
        &[("AIPERF_API_SERVER_POST_COMPLETE_GRACE", None)],
    ) {
        return;
    }
    terminal_results_hold_is_served(None);
}

#[cfg(feature = "test-util")]
#[test]
fn local_results_route_serves_a_failed_committed_report_without_a_marker() {
    let directory = tempfile::tempdir().expect("artifact directory");
    let report = br#"{"summary":{"start_time":1,"end_time":2},"metrics":{"request_count":{"type":"counter","unit":"requests","series":[{"stats":{"total":1}}]}}}"#;
    std::fs::write(directory.path().join("profile_export_aiperf.json"), report)
        .expect("committed report");
    let server = LiveWebServer::start_results_probe(
        "127.0.0.1",
        0,
        identity("run-results-failed"),
        directory.path().to_owned(),
        Some(Duration::ZERO),
    )
    .expect("start results listener");
    server.on_terminal(ObservedTerminal {
        outcome: RunOutcomeV2::Failed,
        success: false,
        sequence: 1,
        run_origin_utc_ns: Some(40),
        incomplete_reason: Some("request outcome failed".to_owned()),
        no_profile_results: false,
        processing_diagnostics: Vec::new(),
        fatal_errors: Vec::new(),
        runtime_submission_invalid_reasons: Vec::new(),
    });
    server.finalize(false);
    let response = get(server.port(), "/api/results");
    assert_eq!(response.status, 200, "{response:?}");
    let body: serde_json::Value = serde_json::from_slice(&response.body).expect("results JSON");
    assert_eq!(body["status"], "complete");
    assert_eq!(body["results"]["results"]["start_ns"], 41);
    assert_eq!(
        body["results"]["results"]["incomplete_reason"],
        "request outcome failed"
    );
}

#[cfg(feature = "test-util")]
#[test]
fn results_routes_enforce_host_and_attach_content_security_policy() {
    let directory = tempfile::tempdir().expect("artifact directory");
    let server = LiveWebServer::start_results_probe(
        "127.0.0.1",
        0,
        identity("run-results-host-guard"),
        directory.path().to_owned(),
        Some(Duration::ZERO),
    )
    .expect("start results listener");
    let port = server.port();
    let forbidden = http(
        port,
        "GET /api/results/list HTTP/1.1\r\nhost: results.example.invalid\r\nconnection: close\r\n\r\n",
    );
    assert_eq!(forbidden.status, 403, "{forbidden:?}");
    let allowed = get(port, "/api/results/list");
    assert_eq!(allowed.status, 200, "{allowed:?}");
    let csp = allowed
        .header("content-security-policy")
        .expect("results route carries CSP");
    assert!(csp.contains("default-src 'self'"), "{csp}");
}

#[cfg(feature = "test-util")]
#[test]
fn results_listener_zero_grace_closes_without_requiring_a_terminal_poll() {
    let directory = tempfile::tempdir().expect("artifact directory");
    let server = LiveWebServer::start_results_probe(
        "127.0.0.1",
        0,
        identity("run-results-zero"),
        directory.path().to_owned(),
        Some(Duration::ZERO),
    )
    .expect("starts results listener");
    let port = server.port();
    server.on_terminal(ObservedTerminal {
        outcome: RunOutcomeV2::Succeeded,
        success: true,
        sequence: 1,
        run_origin_utc_ns: Some(0),
        incomplete_reason: None,
        no_profile_results: false,
        processing_diagnostics: Vec::new(),
        fatal_errors: Vec::new(),
        runtime_submission_invalid_reasons: Vec::new(),
    });
    server.finalize(true);
    server.shutdown();
    assert!(TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, port)).is_err());
}

#[cfg(feature = "test-util")]
#[test]
fn two_trial_results_listeners_serve_independent_artifacts() {
    let directory_a = tempfile::tempdir().expect("first trial artifacts");
    let directory_b = tempfile::tempdir().expect("second trial artifacts");
    for (directory, average) in [(&directory_a, 5.0), (&directory_b, 9.0)] {
        let report = format!(
            "{{\"summary\":{{\"start_time\":100,\"end_time\":200}},\"metrics\":{{\"request_latency\":{{\"type\":\"distribution\",\"unit\":\"ms\",\"series\":[{{\"stats\":{{\"total\":1,\"avg\":{average}}}}}]}}}}}}"
        );
        std::fs::write(directory.path().join("profile_export_aiperf.json"), report)
            .expect("trial report");
    }
    let server_a = LiveWebServer::start_results_probe(
        "127.0.0.1",
        0,
        identity("trial-a"),
        directory_a.path().to_owned(),
        Some(Duration::ZERO),
    )
    .expect("start first trial listener");
    let server_b = LiveWebServer::start_results_probe(
        "127.0.0.1",
        0,
        identity("trial-b"),
        directory_b.path().to_owned(),
        Some(Duration::ZERO),
    )
    .expect("start second trial listener");
    let port_a = server_a.port();
    let port_b = server_b.port();
    assert_ne!(
        port_a, port_b,
        "each trial owns a distinct loopback listener"
    );
    for (server, expected_average) in [(&server_a, 5.0), (&server_b, 9.0)] {
        server.on_terminal(ObservedTerminal {
            outcome: RunOutcomeV2::Succeeded,
            success: true,
            sequence: 1,
            run_origin_utc_ns: Some(0),
            incomplete_reason: None,
            no_profile_results: false,
            processing_diagnostics: Vec::new(),
            fatal_errors: Vec::new(),
            runtime_submission_invalid_reasons: Vec::new(),
        });
        server.finalize(true);
        let response = get(server.port(), "/api/results");
        assert_eq!(response.status, 200, "{response:?}");
        let body: serde_json::Value =
            serde_json::from_slice(&response.body).expect("trial results");
        assert_eq!(
            body["results"]["results"]["records"][0]["avg"],
            expected_average
        );
        assert_eq!(body["results"]["results"]["is_complete"], true);
    }
    server_a.shutdown();
    server_b.shutdown();
}
