// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Sweep-subject serving tests in the raw loopback style of
//! `tests/integration/live_web.rs`: a sweep server publishes
//! `SnapshotPayload::Sweep` snapshots over HTTP and WebSocket and each
//! applied observation arrives as a fresh snapshot cut (there is no sweep
//! diff chain), while a run server keeps serving the run shape.

use std::io::{Read as _, Write as _};
use std::net::TcpStream;
use std::time::Duration;

use aiperf_core::protocol::runner_v2::event::{PhaseKindV2, PhaseProgressStatsV2};
use aiperf_core::protocol::sweep_run_event::{
    SWEEP_PROTOCOL_VERSION, SweepCellAdmissionV2, SweepCellKeyV2, SweepCellV2, SweepClosureV2,
    SweepEventKindV2, SweepEventV2, SweepExecutionPolicyV2, SweepLifecyclePhaseV2,
    SweepMetricValueV2, SweepObservationProvenanceV2, SweepObservationSourceV2,
    SweepOutcomeCountsV2, SweepOutcomeV2, SweepParameterAssignmentV2, SweepParameterDescriptorV2,
    SweepParameterValueV2, SweepPhaseV2, SweepPlanCountsV2, SweepPlanModeV2, SweepPlanTotalV2,
    SweepRunChildV2, SweepRunDispositionV2, SweepRunKeyV2, SweepRunMetricsSourceV2,
    SweepRunMetricsV2, SweepRunOrderingV2, SweepRunV2, SweepStartedV2, SweepTerminalV2,
};
use aiperf_results::live_view::bounds::{MAX_DIFF_FRAME_BYTES, MAX_SNAPSHOT_PART_BYTES};
use aiperf_results::live_view::envelope::LiveFrame;
use aiperf_results::live_view::sweep::{
    BestTrial, PlannerVerdict, SweepMeta, SweepObservation, SweepPhase, SweepRunOutcome, SweepView,
};
use aiperf_results::live_view::value::DecimalU64;

use aiperf::live::observation::LiveObservation;
use aiperf::live::web::{LiveWebServer, SweepFrameDropCounts};
use aiperf_core::protocol::runner_v2::PROTOCOL_V2;
use aiperf_core::protocol::runner_v2::event::{PhaseProgressV2, RunEventKindV2};
use aiperf_results::live_view::identity::{LiveIdentity, SubjectKind};

const SUBPROTOCOL: &str = "aiperf.live.view.v1";

fn sweep_identity(id: &str) -> LiveIdentity {
    LiveIdentity {
        subject: SubjectKind::Sweep,
        id: id.to_owned(),
        incarnation: DecimalU64(1),
    }
}

fn run_identity_for(id: &str) -> LiveIdentity {
    LiveIdentity {
        subject: SubjectKind::Run,
        id: id.to_owned(),
        incarnation: DecimalU64(1),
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

/// One raw WebSocket handshake; on success returns the socket.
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

/// Reads the next text frame as JSON.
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
fn sweep_subject_server_serves_sweep_snapshots() {
    let server = LiveWebServer::start_sweep("127.0.0.1", 0, sweep_identity("sweep-live-web"))
        .expect("starts");
    let port = server.port();
    assert_eq!(
        server.url(),
        format!("http://127.0.0.1:{port}/sweeps/sweep-live-web")
    );

    // The redirect and page follow the sweep collection.
    let root = get(port, "/");
    assert_eq!(root.status, 308, "{root:?}");
    assert_eq!(root.header("location"), Some("/sweeps/sweep-live-web"));
    let page = get(port, "/sweeps/sweep-live-web");
    assert_eq!(page.status, 200, "{page:?}");

    // Feed a one-cell, one-trial sweep: meta, plan, cell, admission,
    // terminal, headline — six observations, so the cut is at revision 6.
    server.apply_sweep_observation(&SweepObservation::Meta {
        meta: Box::new(SweepMeta {
            phase: SweepPhase::Running,
            model: Some("model-x".to_owned()),
            total_variations: Some(1),
            runs_planned: Some(1),
            ..SweepMeta::new("sweep-live-web".to_owned())
        }),
    });
    server.apply_sweep_observation(&SweepObservation::Plan {
        params: vec!["concurrency".to_owned()],
        order: Some("repeated".to_owned()),
        trials_per_cell: Some(1),
    });
    server.apply_sweep_observation(&SweepObservation::Cell {
        index: 0,
        label: "concurrency=8".to_owned(),
        values: [("concurrency".to_owned(), "8".to_owned())]
            .into_iter()
            .collect(),
        trials_planned: 1,
    });
    server.apply_sweep_observation(&SweepObservation::TrialAdmitted {
        id: "trial-0-0".to_owned(),
        cell_index: 0,
        trial: 0,
    });
    server.apply_sweep_observation(&SweepObservation::TrialTerminal {
        id: "trial-0-0".to_owned(),
        cell_index: 0,
        trial: 0,
        outcome: SweepRunOutcome::Succeeded,
        ended_at_ns: None,
    });
    server.apply_sweep_observation(&SweepObservation::TrialHeadline {
        id: "trial-0-0".to_owned(),
        values: [("request_throughput".to_owned(), 12.5)]
            .into_iter()
            .collect(),
    });

    // The HTTP snapshot is the sweep payload: begin, one part, end, with
    // the meta/cells/trials round-tripping.
    let snapshot = get(port, "/api/live/sweeps/sweep-live-web/snapshot");
    assert_eq!(snapshot.status, 200, "{snapshot:?}");
    assert_eq!(snapshot.header("cache-control"), Some("no-store"));
    let snapshot: serde_json::Value =
        serde_json::from_slice(&snapshot.body).expect("the snapshot is JSON");
    assert_eq!(snapshot["schema"], "aiperf.live.view/1");
    assert_eq!(snapshot["identity"]["subject"], "sweep");
    assert_eq!(snapshot["identity"]["id"], "sweep-live-web");
    assert_eq!(snapshot["cursor"], "6");
    let frames = snapshot["frames"].as_array().expect("frames");
    assert_eq!(frames.len(), 3);
    assert_eq!(frames[0]["frame"], "snapshot_begin");
    assert_eq!(frames[0]["parts_total"], 1);
    assert_eq!(frames[0]["cursor"], "6");
    assert_eq!(frames[1]["frame"], "snapshot_part");
    assert_eq!(frames[1]["payload"]["subject"], "sweep");
    let view = &frames[1]["payload"]["view"];
    assert_eq!(view["identity"]["subject"], "sweep");
    assert_eq!(view["identity"]["id"], "sweep-live-web");
    assert_eq!(view["revision"], "6");
    assert_eq!(view["meta"]["sweep_id"], "sweep-live-web");
    assert_eq!(view["meta"]["phase"], "running");
    assert_eq!(view["meta"]["model"], "model-x");
    assert_eq!(view["meta"]["total_variations"], 1);
    assert_eq!(view["params"][0], "concurrency");
    assert_eq!(view["cells"]["0"]["label"], "concurrency=8");
    assert_eq!(view["cells"]["0"]["values"]["concurrency"], "8");
    assert_eq!(view["cells"]["0"]["trials_planned"], 1);
    assert_eq!(view["cells"]["0"]["trials_completed"], 1);
    assert_eq!(
        view["cells"]["0"]["authoritative"]["request_throughput"]["value"],
        12.5
    );
    assert_eq!(
        view["cells"]["0"]["authoritative"]["request_throughput"]["n"],
        1
    );
    assert_eq!(view["trials"]["trial-0-0"]["state"], "terminal");
    assert_eq!(view["trials"]["trial-0-0"]["outcome"], "succeeded");
    assert_eq!(
        view["trials"]["trial-0-0"]["headline"]["request_throughput"],
        12.5
    );
    assert_eq!(view["trials"]["trial-0-0"]["summary_pending"], false);
    assert_eq!(frames[2]["frame"], "snapshot_end");
    assert_eq!(frames[2]["cursor"], frames[0]["cursor"]);

    // A run-subject request on a sweep server is the typed refusal, not a
    // bare 404.
    let foreign = get(port, "/api/live/runs/sweep-live-web/snapshot");
    assert_eq!(foreign.status, 404, "{foreign:?}");
    let foreign: serde_json::Value =
        serde_json::from_slice(&foreign.body).expect("typed refusal is JSON");
    assert_eq!(foreign["frame"], "refusal");
    assert_eq!(foreign["reason"], "identity_mismatch");

    // The WebSocket bootstrap is the same snapshot cut; each applied
    // observation then arrives as a fresh snapshot (no sweep diff chain).
    let origin = format!("http://127.0.0.1:{port}");
    let (mut socket, handshake) = ws_connect(
        port,
        "/api/live/sweeps/sweep-live-web/ws",
        Some(SUBPROTOCOL),
        Some(&origin),
    );
    assert_eq!(handshake.status, 101, "{handshake:?}");
    let begin = ws_read_json(&mut socket);
    assert_eq!(begin["frame"], "snapshot_begin");
    assert_eq!(begin["cursor"], "6");
    let part = ws_read_json(&mut socket);
    assert_eq!(part["frame"], "snapshot_part");
    assert_eq!(part["payload"]["subject"], "sweep");
    assert_eq!(part["payload"]["view"]["finished"], false);
    let end = ws_read_json(&mut socket);
    assert_eq!(end["frame"], "snapshot_end");
    assert_eq!(end["cursor"], "6");

    server.apply_sweep_observation(&SweepObservation::Finished);
    let begin = ws_read_json(&mut socket);
    assert_eq!(begin["frame"], "snapshot_begin");
    assert_eq!(begin["cursor"], "7");
    let part = ws_read_json(&mut socket);
    assert_eq!(part["frame"], "snapshot_part");
    assert_eq!(part["payload"]["view"]["finished"], true);
    assert_eq!(part["payload"]["view"]["meta"]["phase"], "running");
    let end = ws_read_json(&mut socket);
    assert_eq!(end["frame"], "snapshot_end");
    assert_eq!(end["cursor"], "7");

    // A stale base has no diff chain to replay: typed cursor_expired.
    let (mut stale, handshake) = ws_connect(
        port,
        "/api/live/sweeps/sweep-live-web/ws?base=2",
        Some(SUBPROTOCOL),
        Some(&origin),
    );
    assert_eq!(handshake.status, 101, "{handshake:?}");
    let reset = ws_read_json(&mut stale);
    assert_eq!(reset["frame"], "reset");
    assert_eq!(reset["reason"], "cursor_expired");
    let (opcode, _) = ws_read_frame(&mut stale);
    assert_eq!(opcode, 0x8, "the reset is followed by a close");

    server.shutdown();

    // A run-subject server still serves the run snapshot shape.
    let run_server =
        LiveWebServer::start("127.0.0.1", 0, run_identity_for("run-still-run")).expect("starts");
    let run_port = run_server.port();
    assert_eq!(
        run_server.url(),
        format!("http://127.0.0.1:{run_port}/runs/run-still-run")
    );
    run_server.on_phase_progress(&progress(1, 9));
    let snapshot = get(run_port, "/api/live/runs/run-still-run/snapshot");
    assert_eq!(snapshot.status, 200, "{snapshot:?}");
    let snapshot: serde_json::Value =
        serde_json::from_slice(&snapshot.body).expect("the snapshot is JSON");
    assert_eq!(snapshot["identity"]["subject"], "run");
    let frames = snapshot["frames"].as_array().expect("frames");
    assert_eq!(frames[1]["frame"], "snapshot_part");
    assert_eq!(frames[1]["payload"]["subject"], "run");
    assert_eq!(
        frames[1]["payload"]["view"]["phases"]["0"]["stats"]["requests_completed"],
        9
    );
    run_server.shutdown();

    // The sweep constructor refuses a run identity before any bind.
    assert!(LiveWebServer::start_sweep("127.0.0.1", 0, run_identity_for("run-not-sweep")).is_err());
}

#[test]
fn hostile_sweep_peers_stay_bounded_through_successive_multi_page_snapshots() {
    let server = LiveWebServer::start_sweep("127.0.0.1", 0, sweep_identity("sweep-hostile"))
        .expect("starts");
    let port = server.port();
    server.apply_sweep_observation(&SweepObservation::Plan {
        params: vec!["concurrency".to_owned()],
        order: Some("repeated".to_owned()),
        trials_per_cell: Some(1),
    });
    server.apply_sweep_observation(&SweepObservation::Cell {
        index: 0,
        label: "concurrency=8".to_owned(),
        values: [("concurrency".to_owned(), "8".to_owned())]
            .into_iter()
            .collect(),
        trials_planned: 27,
    });
    let oversized = "o".repeat(300_000);
    for (id, trial) in [
        ("nonfinite".to_owned(), 0),
        (oversized.clone(), 1),
        ("valid-peer".to_owned(), 2),
    ] {
        server.apply_sweep_observation(&SweepObservation::TrialAdmitted {
            id,
            cell_index: 0,
            trial,
        });
    }
    let headline = |id: String, valid_avg: f64, with_nonfinite: bool| {
        let mut values = [("good".to_owned(), valid_avg)]
            .into_iter()
            .collect::<std::collections::BTreeMap<_, _>>();
        if with_nonfinite {
            values.insert("bad".to_owned(), f64::NAN);
        }
        server.apply_sweep_observation(&SweepObservation::TrialHeadline { id, values });
    };
    headline("nonfinite".to_owned(), 5.0, true);
    headline(oversized.clone(), 9.0, false);
    headline("valid-peer".to_owned(), 12.5, false);
    for trial in 3..27 {
        let id = format!("valid-page-{trial:02}-{}", "p".repeat(16 * 1024));
        server.apply_sweep_observation(&SweepObservation::TrialAdmitted {
            id: id.clone(),
            cell_index: 0,
            trial,
        });
        headline(id, f64::from(trial), false);
    }
    let merged_trials = |snapshot: &serde_json::Value| {
        let mut trials = serde_json::Map::new();
        for frame in snapshot["frames"].as_array().expect("snapshot frames") {
            if frame["frame"] != "snapshot_part" {
                continue;
            }
            if let Some(rows) = frame["payload"]["view"]["trials"].as_object() {
                trials.extend(rows.iter().map(|(id, row)| (id.clone(), row.clone())));
            }
        }
        trials
    };

    let initial = get(port, "/api/live/sweeps/sweep-hostile/snapshot");
    assert_eq!(initial.status, 200, "{initial:?}");
    let initial: serde_json::Value =
        serde_json::from_slice(&initial.body).expect("the production snapshot is JSON");
    let _ = decoded_snapshot_frames(&initial);
    assert_eq!(initial["frames"][0]["coverage"]["lossy"], true);
    assert!(
        initial["frames"][0]["parts_total"]
            .as_u64()
            .is_some_and(|parts| parts > 1),
        "the hostile fixture must exercise multiple server-route pages: {initial}"
    );
    let trials = merged_trials(&initial);
    assert_eq!(trials.len(), 26, "only the oversized row is omitted");
    assert!(
        !trials.contains_key(&oversized),
        "only the oversized row is omitted"
    );
    assert_eq!(trials["nonfinite"]["headline"]["good"], 5.0);
    assert!(trials["nonfinite"]["headline"].get("bad").is_none());
    assert_eq!(trials["valid-peer"]["headline"]["good"], 12.5);
    for trial in 3..27 {
        let id = format!("valid-page-{trial:02}-{}", "p".repeat(16 * 1024));
        assert_eq!(trials[&id]["headline"]["good"], f64::from(trial));
    }

    // A later production cut must preserve the same degradation rather than
    // resurrecting the bad values or refusing/resetting the valid peer.
    headline("nonfinite".to_owned(), 5.0, true);
    headline(oversized.clone(), 9.0, false);
    headline("valid-peer".to_owned(), 13.5, false);
    let next = get(port, "/api/live/sweeps/sweep-hostile/snapshot");
    assert_eq!(next.status, 200, "{next:?}");
    let next: serde_json::Value =
        serde_json::from_slice(&next.body).expect("the next production snapshot is JSON");
    let _ = decoded_snapshot_frames(&next);
    assert_ne!(next["cursor"], initial["cursor"]);
    assert_eq!(next["frames"][0]["coverage"]["lossy"], true);
    assert!(
        next["frames"][0]["parts_total"]
            .as_u64()
            .is_some_and(|parts| parts > 1)
    );
    let trials = merged_trials(&next);
    assert_eq!(trials.len(), 26);
    assert!(!trials.contains_key(&oversized));
    assert_eq!(trials["nonfinite"]["headline"]["good"], 5.0);
    assert!(trials["nonfinite"]["headline"].get("bad").is_none());
    assert_eq!(trials["valid-peer"]["headline"]["good"], 13.5);
    for trial in 3..27 {
        let id = format!("valid-page-{trial:02}-{}", "p".repeat(16 * 1024));
        assert_eq!(trials[&id]["headline"]["good"], f64::from(trial));
    }
    server.shutdown();
}

#[test]
fn oversized_nested_objective_key_keeps_http_and_ws_refusals_bounded() {
    let oversized = "request_latency.p99.".to_owned() + &"x".repeat(MAX_DIFF_FRAME_BYTES + 1024);
    let mut view = SweepView::new(sweep_identity("sweep-oversized-key"));
    view.verdict = Some(PlannerVerdict {
        best_trials: vec![BestTrial {
            iteration: 0,
            values: std::collections::BTreeMap::new(),
            objectives: std::collections::BTreeMap::from([(oversized.clone(), f64::NAN)]),
            feasible: None,
            feasible_count: None,
        }],
        ..PlannerVerdict::default()
    });
    let server = LiveWebServer::start_sweep("127.0.0.1", 0, sweep_identity("sweep-oversized-key"))
        .expect("starts");
    server.replace_sweep_view_for_test(view);
    let port = server.port();

    let response = get(port, "/api/live/sweeps/sweep-oversized-key/snapshot");
    assert_eq!(response.status, 503, "{response:?}");
    assert!(response.body.len() < MAX_DIFF_FRAME_BYTES);
    let payload: serde_json::Value =
        serde_json::from_slice(&response.body).expect("bounded HTTP refusal");
    assert_eq!(payload["error"], "snapshot_unavailable");
    assert!(
        payload["detail"]
            .as_str()
            .is_some_and(|detail| detail.chars().count() <= 256)
    );
    assert!(
        !response
            .body
            .windows(oversized.len())
            .any(|window| window == oversized.as_bytes())
    );

    let origin = format!("http://127.0.0.1:{port}");
    let (mut socket, handshake) = ws_connect(
        port,
        "/api/live/sweeps/sweep-oversized-key/ws",
        Some(SUBPROTOCOL),
        Some(&origin),
    );
    assert_eq!(handshake.status, 101, "{handshake:?}");
    let refusal = ws_read_json(&mut socket);
    assert_eq!(refusal["frame"], "refusal");
    assert_eq!(refusal["reason"], "snapshot_unavailable");
    assert!(
        refusal["detail"]
            .as_str()
            .is_some_and(|detail| detail.chars().count() <= 256)
    );
    assert!(serde_json::to_vec(&refusal).expect("refusal JSON").len() <= MAX_DIFF_FRAME_BYTES);
    assert!(!refusal.to_string().contains(&oversized));
    let (opcode, _) = ws_read_frame(&mut socket);
    assert_eq!(opcode, 0x8, "the typed refusal is followed by a close");
    server.shutdown();
}

#[test]
fn failing_sweep_update_refuses_and_closes_raw_websocket() {
    let server = LiveWebServer::start_sweep(
        "127.0.0.1",
        0,
        sweep_identity("sweep-unavailable-live-update"),
    )
    .expect("starts");
    let port = server.port();
    let origin = format!("http://127.0.0.1:{port}");
    let (mut socket, handshake) = ws_connect(
        port,
        "/api/live/sweeps/sweep-unavailable-live-update/ws",
        Some(SUBPROTOCOL),
        Some(&origin),
    );
    assert_eq!(handshake.status, 101, "{handshake:?}");
    for expected in ["snapshot_begin", "snapshot_part", "snapshot_end"] {
        let frame = ws_read_json(&mut socket);
        assert_eq!(frame["frame"], expected, "{frame}");
    }

    let mut oversized_meta = SweepMeta::new("ignored-by-projection".to_owned());
    oversized_meta.model = Some("m".repeat(MAX_SNAPSHOT_PART_BYTES));
    server.apply_sweep_observation(&SweepObservation::Meta {
        meta: Box::new(oversized_meta),
    });

    let refusal = ws_read_json(&mut socket);
    assert_eq!(refusal["frame"], "refusal", "{refusal}");
    assert_eq!(refusal["reason"], "snapshot_unavailable", "{refusal}");
    assert!(
        refusal["detail"]
            .as_str()
            .is_some_and(|detail| detail.starts_with("the snapshot is unavailable: ")),
        "{refusal}"
    );
    let (opcode, _) = ws_read_frame(&mut socket);
    assert_eq!(opcode, 0x8, "the refusal is followed by a close");

    server.shutdown();
}

/// The current served sweep view, if the snapshot route answers.
fn sweep_view(port: u16, id: &str) -> Option<serde_json::Value> {
    let snapshot = get(port, &format!("/api/live/sweeps/{id}/snapshot"));
    if snapshot.status != 200 {
        return None;
    }
    let snapshot: serde_json::Value =
        serde_json::from_slice(&snapshot.body).expect("the snapshot is JSON");
    Some(snapshot["frames"][1]["payload"]["view"].clone())
}

/// Poll the served snapshot until `ready` holds or the deadline passes:
/// the frame drain decodes and folds asynchronously, so a test never
/// reads at a fixed instant after emitting.
fn sweep_view_when(
    port: u16,
    id: &str,
    ready: impl Fn(&serde_json::Value) -> bool,
) -> serde_json::Value {
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    loop {
        if let Some(view) = sweep_view(port, id)
            && ready(&view)
        {
            return view;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the served sweep view never reached the expected state"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// The wire family is the real seam: frames encoded with the contract
/// and queued on the bounded ingest are decoded and reduced by the drain
/// into the same served view the direct fold produces; a frame that
/// fails strict decode is a counted gap, never a fold.
#[test]
fn the_sweep_frame_ingest_decodes_and_reduces_the_wire() {
    let server = LiveWebServer::start_sweep("127.0.0.1", 0, sweep_identity("sweep-wire-fed"))
        .expect("starts");
    let port = server.port();
    let observed_at_ns = 1_700_000_000_000_000_000_i64;
    let emit = |event: SweepEventV2| {
        server.emit_sweep_frame(event.encode().expect("the frame encodes"));
    };
    emit(SweepEventV2::SweepStarted(SweepStartedV2 {
        protocol_version: SWEEP_PROTOCOL_VERSION,
        event: SweepEventKindV2::SweepStarted,
        sequence: 0,
        sweep_id: "sweep-wire-fed".to_owned(),
        incarnation: "host-test".to_owned(),
        observed_at_ns,
        revision: None,
        plan_mode: SweepPlanModeV2::Fixed,
        model: Some("model-x".to_owned()),
        store: None,
        total_variations: Some(1),
        runs_planned: Some(1),
        parameters: vec![SweepParameterDescriptorV2 {
            name: "concurrency".to_owned(),
            value_kind: None,
        }],
        trial_ceiling: Some(1),
        plan_total: Some(SweepPlanTotalV2::Known { total: 1 }),
        execution: SweepExecutionPolicyV2 {
            ordering: Some(SweepRunOrderingV2::Repeated),
            max_concurrent_trials: None,
            trials_per_cell: Some(1),
        },
        confidence: None,
    }));
    emit(SweepEventV2::SweepPhase(SweepPhaseV2 {
        protocol_version: SWEEP_PROTOCOL_VERSION,
        event: SweepEventKindV2::SweepPhase,
        sequence: 1,
        sweep_id: "sweep-wire-fed".to_owned(),
        incarnation: "host-test".to_owned(),
        observed_at_ns,
        revision: Some(0),
        phase: SweepLifecyclePhaseV2::Running,
        started_at_ns: Some(observed_at_ns),
        finished_at_ns: None,
    }));
    emit(SweepEventV2::SweepCell(SweepCellV2 {
        protocol_version: SWEEP_PROTOCOL_VERSION,
        event: SweepEventKindV2::SweepCell,
        sequence: 2,
        sweep_id: "sweep-wire-fed".to_owned(),
        incarnation: "host-test".to_owned(),
        observed_at_ns,
        revision: Some(0),
        cell: SweepCellKeyV2 {
            cell_id: "cell-0".to_owned(),
            ordinal: 0,
        },
        label: Some("concurrency=8".to_owned()),
        parameters: vec![SweepParameterAssignmentV2 {
            name: "concurrency".to_owned(),
            value: SweepParameterValueV2::Text {
                value: "8".to_owned(),
            },
        }],
        admission: SweepCellAdmissionV2::Admitted,
        trials_planned: Some(1),
    }));
    emit(SweepEventV2::SweepRun(SweepRunV2 {
        protocol_version: SWEEP_PROTOCOL_VERSION,
        event: SweepEventKindV2::SweepRun,
        sequence: 3,
        sweep_id: "sweep-wire-fed".to_owned(),
        incarnation: "host-test".to_owned(),
        observed_at_ns,
        revision: Some(0),
        trial: SweepRunKeyV2 {
            cell_id: "cell-0".to_owned(),
            repetition_index: 0,
            execution_index: 0,
        },
        disposition: SweepRunDispositionV2::Admitted {},
        child: Some(SweepRunChildV2::Local {
            benchmark_id: "trial-0-0".to_owned(),
        }),
        provenance: SweepObservationProvenanceV2 {
            source: SweepObservationSourceV2::HostLedger,
            resource_revision: None,
            cadence_ns: None,
        },
        started_at_ns: None,
        finished_at_ns: None,
        metrics: None,
    }));
    emit(SweepEventV2::SweepRun(SweepRunV2 {
        protocol_version: SWEEP_PROTOCOL_VERSION,
        event: SweepEventKindV2::SweepRun,
        sequence: 4,
        sweep_id: "sweep-wire-fed".to_owned(),
        incarnation: "host-test".to_owned(),
        observed_at_ns: observed_at_ns + 60_000_000,
        revision: Some(1),
        trial: SweepRunKeyV2 {
            cell_id: "cell-0".to_owned(),
            repetition_index: 0,
            execution_index: 0,
        },
        disposition: SweepRunDispositionV2::Completed {},
        child: Some(SweepRunChildV2::Local {
            benchmark_id: "trial-0-0".to_owned(),
        }),
        provenance: SweepObservationProvenanceV2 {
            source: SweepObservationSourceV2::HostLedger,
            resource_revision: None,
            cadence_ns: None,
        },
        started_at_ns: None,
        finished_at_ns: Some(observed_at_ns + 60_000_000),
        metrics: Some(SweepRunMetricsV2::Observed {
            source: SweepRunMetricsSourceV2::FinalizedSummary,
            values: vec![SweepMetricValueV2 {
                name: "request_throughput.avg".to_owned(),
                value: 12.5,
            }],
        }),
    }));
    emit(SweepEventV2::SweepPhase(SweepPhaseV2 {
        protocol_version: SWEEP_PROTOCOL_VERSION,
        event: SweepEventKindV2::SweepPhase,
        sequence: 5,
        sweep_id: "sweep-wire-fed".to_owned(),
        incarnation: "host-test".to_owned(),
        observed_at_ns: observed_at_ns + 120_000_000,
        revision: Some(1),
        phase: SweepLifecyclePhaseV2::Succeeded,
        started_at_ns: None,
        finished_at_ns: Some(observed_at_ns + 120_000_000),
    }));
    emit(SweepEventV2::SweepTerminal(SweepTerminalV2 {
        protocol_version: SWEEP_PROTOCOL_VERSION,
        event: SweepEventKindV2::SweepTerminal,
        sequence: 6,
        sweep_id: "sweep-wire-fed".to_owned(),
        incarnation: "host-test".to_owned(),
        observed_at_ns: observed_at_ns + 120_000_000,
        revision: None,
        outcome: SweepOutcomeV2::Completed,
        closure: SweepClosureV2::Complete {},
        plan: SweepPlanCountsV2 {
            cells: 1,
            trials: 1,
        },
        counts: SweepOutcomeCountsV2 {
            completed: 1,
            failed: 0,
            cancelled: 0,
            not_run: 0,
        },
        results: Vec::new(),
    }));

    let view = sweep_view_when(port, "sweep-wire-fed", |view| view["finished"] == true);
    assert_eq!(view["meta"]["phase"], "succeeded");
    assert_eq!(view["meta"]["model"], "model-x");
    assert_eq!(view["meta"]["total_variations"], 1);
    assert!(view["meta"]["started_at_ns"].is_string());
    assert!(view["meta"]["finished_at_ns"].is_string());
    assert_eq!(view["params"][0], "concurrency");
    assert_eq!(view["order"], "repeated");
    assert_eq!(view["trials_per_cell"], 1);
    assert_eq!(view["cells"]["0"]["label"], "concurrency=8");
    assert_eq!(view["cells"]["0"]["values"]["concurrency"], "8");
    assert_eq!(view["cells"]["0"]["trials_completed"], 1);
    assert_eq!(view["trials"]["trial-0-0"]["state"], "terminal");
    assert_eq!(view["trials"]["trial-0-0"]["outcome"], "succeeded");
    assert_eq!(
        view["trials"]["trial-0-0"]["headline"]["request_throughput.avg"],
        12.5
    );
    assert_eq!(view["trials"]["trial-0-0"]["summary_pending"], false);
    assert_eq!(view["finished"], true);
    assert_eq!(server.sweep_frame_drops(), SweepFrameDropCounts::default());

    // A frame that fails strict decode is a counted gap, never a fold.
    server.emit_sweep_frame("{\"protocol_version\":2,\"event\":\"sweep_nope\"}".to_owned());
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while server.sweep_frame_drops().malformed != 1 {
        assert!(
            std::time::Instant::now() < deadline,
            "the malformed frame was never counted"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(server.sweep_frame_drops().malformed, 1);

    server.shutdown();
}

/// The instant every wire-fed frame in these tests is stamped with.
const OBSERVED_AT_NS: i64 = 1_700_000_000_000_000_000;

/// A minimal `sweep_started` declaring one swept parameter.
fn wire_started(sweep_id: &str, sequence: u64) -> SweepEventV2 {
    SweepEventV2::SweepStarted(SweepStartedV2 {
        protocol_version: SWEEP_PROTOCOL_VERSION,
        event: SweepEventKindV2::SweepStarted,
        sequence,
        sweep_id: sweep_id.to_owned(),
        incarnation: "host-test".to_owned(),
        observed_at_ns: OBSERVED_AT_NS,
        revision: None,
        plan_mode: SweepPlanModeV2::Fixed,
        model: None,
        store: None,
        total_variations: Some(1),
        runs_planned: Some(1),
        parameters: vec![SweepParameterDescriptorV2 {
            name: "concurrency".to_owned(),
            value_kind: None,
        }],
        trial_ceiling: Some(1),
        plan_total: Some(SweepPlanTotalV2::Known { total: 1 }),
        execution: SweepExecutionPolicyV2 {
            ordering: Some(SweepRunOrderingV2::Repeated),
            max_concurrent_trials: None,
            trials_per_cell: Some(1),
        },
        confidence: None,
    })
}

/// One declared cell, named by the opaque identity a trial frame refers to.
fn wire_cell(
    sweep_id: &str,
    sequence: u64,
    cell_id: &str,
    ordinal: u32,
    value: &str,
) -> SweepEventV2 {
    SweepEventV2::SweepCell(SweepCellV2 {
        protocol_version: SWEEP_PROTOCOL_VERSION,
        event: SweepEventKindV2::SweepCell,
        sequence,
        sweep_id: sweep_id.to_owned(),
        incarnation: "host-test".to_owned(),
        observed_at_ns: OBSERVED_AT_NS,
        revision: Some(0),
        cell: SweepCellKeyV2 {
            cell_id: cell_id.to_owned(),
            ordinal,
        },
        label: Some(format!("concurrency={value}")),
        parameters: vec![SweepParameterAssignmentV2 {
            name: "concurrency".to_owned(),
            value: SweepParameterValueV2::Text {
                value: value.to_owned(),
            },
        }],
        admission: SweepCellAdmissionV2::Admitted,
        trials_planned: Some(1),
    })
}

/// A confirmed terminal carrying one observed metric, for a child the
/// caller may or may not have admitted first.
fn wire_terminal(
    sweep_id: &str,
    sequence: u64,
    cell_id: &str,
    trial: u32,
    child: &str,
    value: f64,
) -> SweepEventV2 {
    SweepEventV2::SweepRun(SweepRunV2 {
        protocol_version: SWEEP_PROTOCOL_VERSION,
        event: SweepEventKindV2::SweepRun,
        sequence,
        sweep_id: sweep_id.to_owned(),
        incarnation: "host-test".to_owned(),
        observed_at_ns: OBSERVED_AT_NS,
        revision: Some(1),
        trial: SweepRunKeyV2 {
            cell_id: cell_id.to_owned(),
            repetition_index: trial,
            execution_index: 0,
        },
        disposition: SweepRunDispositionV2::Completed {},
        child: Some(SweepRunChildV2::Local {
            benchmark_id: child.to_owned(),
        }),
        provenance: SweepObservationProvenanceV2 {
            source: SweepObservationSourceV2::HostLedger,
            resource_revision: None,
            cadence_ns: None,
        },
        started_at_ns: None,
        finished_at_ns: Some(OBSERVED_AT_NS),
        metrics: Some(SweepRunMetricsV2::Observed {
            source: SweepRunMetricsSourceV2::FinalizedSummary,
            values: vec![SweepMetricValueV2 {
                name: "request_throughput.avg".to_owned(),
                value,
            }],
        }),
    })
}

/// Wait for the drain to count one untranslatable gap.
fn wait_for_untranslatable(server: &LiveWebServer) {
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while server.sweep_frame_drops().untranslatable == 0 {
        assert!(
            std::time::Instant::now() < deadline,
            "the unplaceable frame was never counted"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// A trial frame names its cell by the cell's opaque identity, so a frame
/// whose cell frame never arrived has no coordinate the projection can
/// use. Inventing one would attribute the trial — its per-cell count and,
/// through its headline, its measurement — to a cell that never ran it.
#[test]
fn a_terminal_whose_cell_never_arrived_is_a_counted_gap() {
    let server =
        LiveWebServer::start_sweep("127.0.0.1", 0, sweep_identity("sweep-orphan")).expect("starts");
    let port = server.port();
    let emit = |event: SweepEventV2| {
        server.emit_sweep_frame(event.encode().expect("the frame encodes"));
    };
    emit(wire_started("sweep-orphan", 0));
    emit(wire_cell("sweep-orphan", 1, "cell-0", 0, "8"));
    // The terminal names `cell-1`, whose own frame never arrived.
    emit(wire_terminal(
        "sweep-orphan",
        2,
        "cell-1",
        0,
        "orphan",
        900.0,
    ));

    wait_for_untranslatable(&server);

    let view = sweep_view(port, "sweep-orphan").expect("the snapshot answers");
    assert!(
        view["trials"].get("orphan").is_none(),
        "an unplaceable terminal contributes no row: {view}"
    );
    assert_eq!(view["cells"]["0"]["trials_completed"], 0);
    assert!(
        view["cells"]["0"]["authoritative"]
            .as_object()
            .is_some_and(serde_json::Map::is_empty),
        "and no measurement is folded into cell 0: {view}"
    );

    server.shutdown();
}

/// The other half of the same rule: when the terminal DOES name a declared
/// cell, the trial is placed and credited there — not at cell 0, which is
/// what a defaulted coordinate would have produced for a child whose
/// admission was never seen.
#[test]
fn a_terminal_is_credited_to_the_cell_it_names() {
    let server =
        LiveWebServer::start_sweep("127.0.0.1", 0, sweep_identity("sweep-placed")).expect("starts");
    let port = server.port();
    let emit = |event: SweepEventV2| {
        server.emit_sweep_frame(event.encode().expect("the frame encodes"));
    };
    emit(wire_started("sweep-placed", 0));
    emit(wire_cell("sweep-placed", 1, "cell-0", 0, "8"));
    emit(wire_cell("sweep-placed", 2, "cell-1", 1, "16"));
    // No admission for this child was ever emitted.
    emit(wire_terminal(
        "sweep-placed",
        3,
        "cell-1",
        0,
        "orphan",
        900.0,
    ));

    // The drain publishes the terminal and its headline as separate
    // observations. A completed count can therefore be visible while the
    // summary is still pending; wait for both facts, not a scheduling gap.
    let view = sweep_view_when(port, "sweep-placed", |view| {
        view["cells"]["1"]["trials_completed"] == 1
            && view["trials"]["orphan"]["summary_pending"] == false
    });
    assert_eq!(
        view["trials"]["orphan"]["cell_index"], 1,
        "the row is placed where the terminal says its child ran"
    );
    assert_eq!(
        view["cells"]["1"]["authoritative"]["request_throughput.avg"]["value"],
        900.0
    );
    assert_eq!(view["cells"]["0"]["trials_completed"], 0);
    assert!(
        view["cells"]["0"]["authoritative"]
            .as_object()
            .is_some_and(serde_json::Map::is_empty),
        "cell 0 never ran this child: {view}"
    );
    assert_eq!(
        server.sweep_frame_drops(),
        SweepFrameDropCounts::default(),
        "every frame was placeable"
    );

    server.shutdown();
}
