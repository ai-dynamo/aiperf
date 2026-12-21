// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration tests for the loopback eval-observation server
//! (`eval::web::EvalWebServer`): loopback-only binding, exact Host/Origin and
//! method guards, the restrictive CSP, the snapshot and trial-page read
//! routes over a seeded projector, the WebSocket
//! subscribe → event → heartbeat → resync_required flow, the `gap_notice`
//! deliveries (live queue-overflow drops and bridged window evictions), and
//! the exact-match asset map's refusal of any browser-derived path. All
//! probes use raw loopback HTTP/WebSocket clients against a server on its
//! own thread.

use std::io::{Read as _, Write as _};
use std::net::TcpStream;
use std::sync::Arc;
use std::time::{Duration, Instant};

use aiperf::common::web_bind::WebBind;
use aiperf::eval::web::{EvalWebServer, LiveRepairSource};
use aiperf::ui::clock::SystemWallClock;
use aiperf_eval::model::observe::authority::Authority;
use aiperf_eval::model::observe::capability::{Capability, CapabilityMap, CapabilityStatus};
use aiperf_eval::model::observe::envelope::EnvelopeDraft;
use aiperf_eval::model::observe::identity::{
    EntityId, EntityRevision, JournalPosition, ObservationEpoch, StreamSequence,
};
use aiperf_eval::model::observe::payload::ObservationPayload;
use aiperf_eval::model::observe::reducer::{CursorToken, DEFAULT_REPETITION_PAGE, Projector};
use aiperf_eval::model::observe::sink::{BoundedObservationQueue, ObservationSink};
use aiperf_eval::model::report::classification::TrialClassification;
use aiperf_eval::model::report::vocabulary::Authority as ScoreAuthority;
use aiperf_eval::model::wire::journal::{EvalJournalEvent, JOURNAL_SCHEMA};
use aiperf_eval::model::wire::trial::identity::RepetitionKey;
use aiperf_eval::model::wire::trial::identity::RunRelativePath;
use aiperf_eval::model::wire::trial::identity::TrialKey;
use aiperf_eval::runs::journal::EvalJournal;
use aiperf_eval::runs::scheduler::plan::{EvalRunPlanDocument, PlannedTask};
use base64::Engine as _;
use sha2::Digest as _;

/// The capability map of a live run: committed lifecycle and settled
/// model calls are provided; the rest stays absent (read as not configured).
fn live_capabilities() -> CapabilityMap {
    let mut map = CapabilityMap::default();
    map.set(Capability::CommittedLifecycle, CapabilityStatus::Available);
    map.set(Capability::SettledModelCalls, CapabilityStatus::Available);
    map
}

/// A live server over a fresh projector (default window) and queue.
fn live_server(run_id: &str) -> (EvalWebServer, Arc<BoundedObservationQueue>) {
    live_server_on(WebBind::default(), run_id, None)
}

/// A live server with an explicit retained-window capacity.
fn live_server_with_window(
    run_id: &str,
    window_capacity: Option<usize>,
) -> (EvalWebServer, Arc<BoundedObservationQueue>) {
    live_server_on(WebBind::default(), run_id, window_capacity)
}

/// A live server on the caller's bind.
fn live_server_on(
    bind: WebBind,
    run_id: &str,
    window_capacity: Option<usize>,
) -> (EvalWebServer, Arc<BoundedObservationQueue>) {
    try_live_server_on(bind, run_id, window_capacity)
        .expect("the server binds where it was asked to")
}

/// A live server on a port the OS just released, retrying a fresh one when a
/// parallel test takes the probe's between the probe and the bind.
fn live_server_on_a_free_port(run_id: &str) -> (EvalWebServer, Arc<BoundedObservationQueue>, u16) {
    for _ in 0..8 {
        let probe = std::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
            .expect("a loopback probe port");
        let port = probe.local_addr().expect("the probe's address").port();
        drop(probe);
        let bind = WebBind {
            host: "127.0.0.1".to_owned(),
            port,
        };
        if let Ok((server, queue)) = try_live_server_on(bind, run_id, None) {
            return (server, queue, port);
        }
    }
    panic!("no free port could be bound for {run_id}");
}

/// A live server on the caller's bind, leaving a bind failure to the caller.
fn try_live_server_on(
    bind: WebBind,
    run_id: &str,
    window_capacity: Option<usize>,
) -> anyhow::Result<(EvalWebServer, Arc<BoundedObservationQueue>)> {
    let clock = Arc::new(SystemWallClock::new());
    let identity = aiperf_eval::model::observe::identity::RunIdentity {
        run_id: run_id.to_owned(),
        deployment: None,
    };
    let projector = match window_capacity {
        Some(capacity) => Projector::with_window_capacity(
            identity,
            ObservationEpoch(0),
            live_capabilities(),
            clock,
            capacity,
        ),
        None => Projector::new(identity, ObservationEpoch(0), live_capabilities(), clock),
    }
    .expect("the test run identity satisfies the bounds");
    let queue = Arc::new(BoundedObservationQueue::new());
    let (channel, receiver) = aiperf_eval::runs::scheduler::frame_channel::FrameChannel::new(
        aiperf_eval::runs::scheduler::frame_channel::FRAME_CHANNEL_CAPACITY,
    );
    let server = EvalWebServer::for_live_run(
        bind,
        run_id.to_owned(),
        Arc::new(tokio::sync::Mutex::new(projector)),
        queue.clone(),
        receiver,
        &channel,
        // No journal source: these probes never drop committed lifecycle, so
        // there is nothing to repair.
        None,
    )?;
    Ok((server, queue))
}

/// The server's bound port, parsed from its URL, whatever host it bound.
fn port_of(server: &EvalWebServer) -> u16 {
    server
        .url()
        .strip_prefix("http://")
        .expect("the server URL is http")
        .split('/')
        .next()
        .and_then(|authority| authority.rsplit_once(':'))
        .and_then(|(_, port)| port.parse::<u16>().ok())
        .expect("the server URL carries a port")
}

fn repetition(task_id: &str) -> RepetitionKey {
    RepetitionKey {
        endpoint_profile_id: "profile-a".to_owned(),
        task_id: task_id.to_owned(),
        repetition_index: 0,
    }
}

fn trial_entity(repetition: &RepetitionKey) -> EntityId {
    EntityId::Trial {
        trial: TrialKey {
            repetition: repetition.clone(),
            trial_index: 0,
        },
    }
}

/// A wildcard bind serves: it answers on every interface, so it admits any
/// literal address of this host at the bound port — and never a name, which is
/// what keeps DNS rebinding refused.
#[test]
fn a_wildcard_bind_admits_any_literal_address_but_no_name() {
    let (server, _queue) = live_server_on(
        WebBind {
            host: "0.0.0.0".to_owned(),
            port: 0,
        },
        "run-wildcard",
        None,
    );
    let port = port_of(&server);
    assert_eq!(
        server.url(),
        // The wildcard is not a browser address, so the served URL names
        // loopback.
        format!("http://127.0.0.1:{port}/eval/run-wildcard")
    );

    // Every literal address of this host reaches the page, over either family.
    for host in [
        format!("127.0.0.1:{port}"),
        format!("localhost:{port}"),
        format!("192.0.2.10:{port}"),
        format!("[2001:db8::1]:{port}"),
    ] {
        let response = http(
            port,
            &format!(
                "GET /eval/run-wildcard/ HTTP/1.1\r\nhost: {host}\r\nconnection: close\r\n\r\n"
            ),
        );
        assert_eq!(response.status, 200, "{host}: {response:?}");
    }

    // A name is not admitted, whatever it resolves to — and neither is another
    // port. This is the DNS-rebinding refusal.
    for host in [
        "evil.example".to_owned(),
        format!("evil.example:{port}"),
        "127.0.0.1:1".to_owned(),
    ] {
        let response = http(
            port,
            &format!(
                "GET /eval/run-wildcard/ HTTP/1.1\r\nhost: {host}\r\nconnection: close\r\n\r\n"
            ),
        );
        assert_eq!(response.status, 403, "{host}: {response:?}");
        let body: serde_json::Value =
            serde_json::from_slice(&response.body).expect("typed error is JSON");
        assert_eq!(body["error"]["kind"], "forbidden_host");
    }
}

/// The bind is the caller's, not the server's: a chosen port is the port the
/// listener holds and the port the served URL names, and a port already in use
/// refuses rather than moving to another one.
#[test]
fn a_chosen_port_is_the_port_that_binds() {
    // Take a free port from the OS, release it, and ask the server for it.
    let (server, _queue, chosen) = live_server_on_a_free_port("run-chosen-port");
    assert_eq!(port_of(&server), chosen);
    assert_eq!(
        server.url(),
        format!("http://127.0.0.1:{chosen}/eval/run-chosen-port")
    );
    drop(server);

    // The same port, asked for while it is held, refuses: the requested
    // surface is never silently served somewhere else.
    let _held = std::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, chosen))
        .expect("re-bind the released port");
    let error = try_live_server_on(
        WebBind {
            host: "127.0.0.1".to_owned(),
            port: chosen,
        },
        "run-port-taken",
        None,
    )
    .err()
    .expect("a taken port refuses");
    assert!(
        error.to_string().contains(&chosen.to_string()),
        "the refusal names the address it could not bind: {error:#}"
    );
}

/// One committed-envelope draft with the unstamped receipt sentinel (0): the
/// serving edge stamps receipt time.
fn committed(
    run_id: &str,
    seq: u64,
    entity_id: EntityId,
    payload: ObservationPayload,
) -> EnvelopeDraft {
    EnvelopeDraft {
        run_id: run_id.to_owned(),
        observation_epoch: ObservationEpoch(0),
        entity_id,
        entity_revision: EntityRevision(seq),
        authority: Authority::CommittedLifecycle,
        observed_at_ns: 0,
        producer: None,
        journal: Some(JournalPosition { generation: 0, seq }),
        payload,
    }
}

fn opened(run_id: &str, seq: u64) -> EnvelopeDraft {
    committed(
        run_id,
        seq,
        EntityId::Run,
        ObservationPayload::GenerationOpened {
            generation: 0,
            plan_digest: "a".repeat(64),
            comparability_key: "key".to_owned(),
            aiperf: "aiperf test".to_owned(),
        },
    )
}

fn started(run_id: &str, seq: u64, trial: &RepetitionKey) -> EnvelopeDraft {
    committed(
        run_id,
        seq,
        trial_entity(trial),
        ObservationPayload::TrialStarted { verify_only: false },
    )
}

fn finished(run_id: &str, seq: u64, trial: &RepetitionKey) -> EnvelopeDraft {
    committed(
        run_id,
        seq,
        trial_entity(trial),
        ObservationPayload::TrialFinished {
            classification: TrialClassification::Scored {
                passed: true,
                authority: ScoreAuthority::AiperfVerified,
            },
            reward: Some(1.0),
            record: RunRelativePath::new("records/profile-a/verify-0/verification.json")
                .expect("a valid run-relative record path"),
            trajectory_sha256: None,
            stop: None,
            frozen_patch: false,
            session_retire_errors: 0,
        },
    )
}

fn closed(run_id: &str, seq: u64) -> EnvelopeDraft {
    committed(
        run_id,
        seq,
        EntityId::Run,
        ObservationPayload::GenerationClosed { complete: true },
    )
}

/// A generation-tagged open: a regrade's NEW generation replaying into the
/// same observer its earlier generations did (journal position and payload
/// both carry the generation).
#[cfg(unix)]
fn opened_in_generation(run_id: &str, generation: u32, seq: u64) -> EnvelopeDraft {
    let mut draft = opened(run_id, seq);
    draft.journal = Some(JournalPosition { generation, seq });
    draft.payload = ObservationPayload::GenerationOpened {
        generation,
        plan_digest: "a".repeat(64),
        comparability_key: "key".to_owned(),
        aiperf: "aiperf test".to_owned(),
    };
    draft
}

/// A generation-tagged close (see [`opened_in_generation`]).
#[cfg(unix)]
fn closed_in_generation(run_id: &str, generation: u32, seq: u64) -> EnvelopeDraft {
    let mut draft = closed(run_id, seq);
    draft.journal = Some(JournalPosition { generation, seq });
    draft
}

fn seed_finished_run(run_id: &str, queue: &BoundedObservationQueue, trial: &RepetitionKey) {
    queue.emit(EnvelopeDraft {
        run_id: run_id.to_owned(),
        observation_epoch: ObservationEpoch(0),
        entity_id: EntityId::Run,
        entity_revision: EntityRevision(0),
        authority: Authority::CommittedLifecycle,
        observed_at_ns: 0,
        producer: None,
        journal: None,
        payload: ObservationPayload::MembershipSeeded {
            repetitions: vec![trial.clone()],
            concurrency: 1,
        },
    });
    queue.emit(opened(run_id, 0));
    queue.emit(started(run_id, 1, trial));
    queue.emit(finished(run_id, 2, trial));
    queue.emit(closed(run_id, 3));
}

/// A parsed raw HTTP response.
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
    let mut stream = TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, port))
        .expect("connect to the loopback server");
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .expect("set read timeout");
    stream
        .write_all(request.as_bytes())
        .expect("write the request");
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

/// Polls the snapshot route until `condition` holds (the drain task applies
/// asynchronously) or the deadline passes.
fn poll_snapshot(
    port: u16,
    run_id: &str,
    condition: impl Fn(&serde_json::Value) -> bool,
) -> serde_json::Value {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let response = http(
            port,
            &format!(
                "GET /api/v1/eval-observe/runs/{run_id}/snapshot HTTP/1.1\r\n\
                 host: 127.0.0.1:{port}\r\nconnection: close\r\n\r\n"
            ),
        );
        assert_eq!(response.status, 200, "snapshot responds: {response:?}");
        let body: serde_json::Value =
            serde_json::from_slice(&response.body).expect("the snapshot is JSON");
        if condition(&body) {
            return body;
        }
        assert!(
            Instant::now() < deadline,
            "snapshot never reached the state; last snapshot: {body}"
        );
        std::thread::sleep(Duration::from_millis(25));
    }
}

/// Waits until the drain's wire pump has turned the producer's committed
/// frames into counted projection-queue drops while the caller holds the
/// queue lock (the pump's emit never waits on a contended queue: each
/// reduced draft becomes a counted drop instead).
fn await_wire_pump_drops(queue: &BoundedObservationQueue, expected: u64) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while queue.committed_dropped_count() < expected {
        assert!(
            Instant::now() < deadline,
            "the drain never pumped the producer's committed frames into the \
             contended queue: {} of {expected} committed drops",
            queue.committed_dropped_count()
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

impl std::fmt::Debug for RawResponse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} {:?} ({} body bytes)",
            self.status,
            self.headers,
            self.body.len()
        )
    }
}

#[test]
fn page_assets_and_guards() {
    let (server, _queue) = live_server("run-page");
    let port = port_of(&server);

    // The bare page redirects to the trailing-slash URL so relative asset
    // URLs resolve under the run.
    let redirect = http(
        port,
        &format!(
            "GET /eval/run-page HTTP/1.1\r\nhost: 127.0.0.1:{port}\r\nconnection: close\r\n\r\n"
        ),
    );
    assert_eq!(redirect.status, 308, "{redirect:?}");
    // Relative on purpose: `page_redirect_location` emits `./<id>/` so the
    // redirect survives a serving prefix, and its own unit test
    // (`page_redirect_location_is_relative_and_carries_the_query`) pins that.
    // A root-absolute Location would drop the prefix.
    assert_eq!(redirect.header("location"), Some("./run-page/"));

    // The page serves with the restrictive CSP.
    let page = http(
        port,
        &format!(
            "GET /eval/run-page/ HTTP/1.1\r\nhost: 127.0.0.1:{port}\r\nconnection: close\r\n\r\n"
        ),
    );
    assert_eq!(page.status, 200, "{page:?}");
    assert_eq!(
        page.header("content-type"),
        Some("text/html; charset=utf-8")
    );
    let csp = page
        .header("content-security-policy")
        .expect("every response carries the CSP")
        .to_owned();
    assert!(csp.contains("default-src 'self'"), "{csp}");
    assert!(csp.contains("frame-ancestors 'none'"), "{csp}");
    assert!(csp.contains("base-uri 'none'"), "{csp}");
    assert!(csp.contains("img-src 'self' data:"), "{csp}");
    assert!(csp.contains("connect-src 'self' ws://127.0.0.1:"), "{csp}");
    // The inline import map is allowlisted by its exact SHA-256.
    let body = String::from_utf8(page.body.clone()).expect("the page is utf-8");
    let open = "<script type=\"importmap\">";
    let start = body.find(open).expect("the page carries an import map") + open.len();
    let end = body[start..]
        .find("</script>")
        .expect("the import map closes")
        + start;
    let digest = sha2::Sha256::digest(body.as_bytes().get(start..end).expect("script body"));
    let hash = base64::engine::general_purpose::STANDARD.encode(digest);
    assert!(
        csp.contains(&format!("script-src 'self' 'sha256-{hash}'")),
        "the CSP allowlists the served import map by hash: {csp}"
    );
    assert_eq!(page.header("x-content-type-options"), Some("nosniff"));
    assert_eq!(page.header("cache-control"), Some("no-store"));

    // Assets are exact-match only; vendor URLs serve the dashboard's pinned
    // bytes.
    let app = http(
        port,
        &format!(
            "GET /eval/run-page/app.js HTTP/1.1\r\nhost: 127.0.0.1:{port}\r\nconnection: close\r\n\r\n"
        ),
    );
    assert_eq!(app.status, 200, "{app:?}");
    assert_eq!(
        app.header("content-type"),
        Some("application/javascript; charset=utf-8")
    );
    let vendor = http(
        port,
        &format!(
            "GET /eval/run-page/vendor/preact.mjs HTTP/1.1\r\nhost: 127.0.0.1:{port}\r\nconnection: close\r\n\r\n"
        ),
    );
    assert_eq!(vendor.status, 200, "{vendor:?}");
    assert_eq!(
        vendor.body,
        include_bytes!("../../assets/dashboard/vendor/preact.mjs")
    );

    // Traversal and unknown paths fail closed; no filesystem path is ever
    // derived from the request.
    for path in [
        "/eval/run-page/../Cargo.toml",
        "/eval/run-page/%2e%2e/Cargo.toml",
        "/eval/run-page/lib/../style.css",
        "/eval/run-page/nope.js",
        "/eval/other-run/",
        "/eval/",
        "/",
    ] {
        let response = http(
            port,
            &format!("GET {path} HTTP/1.1\r\nhost: 127.0.0.1:{port}\r\nconnection: close\r\n\r\n"),
        );
        assert_eq!(response.status, 404, "{path}: {response:?}");
    }

    // HEAD carries the GET headers with an empty body; other methods are
    // refused.
    let head = http(
        port,
        &format!(
            "HEAD /eval/run-page/ HTTP/1.1\r\nhost: 127.0.0.1:{port}\r\nconnection: close\r\n\r\n"
        ),
    );
    assert_eq!(head.status, 200, "{head:?}");
    assert!(head.body.is_empty(), "HEAD has no body");
    assert_eq!(
        head.header("content-length"),
        Some(
            include_bytes!("../../assets/eval/index.html")
                .len()
                .to_string()
                .as_str()
        )
    );
    let post = http(
        port,
        &format!(
            "POST /eval/run-page/ HTTP/1.1\r\nhost: 127.0.0.1:{port}\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
        ),
    );
    assert_eq!(post.status, 405, "{post:?}");
    assert_eq!(post.header("allow"), Some("GET, HEAD"));
    assert!(post.header("content-security-policy").is_some());

    // The exact Host guard: anything but the bound loopback authority fails
    // closed.
    for host in ["evil.example", "127.0.0.1:1", "127.0.0.1"] {
        let response = http(
            port,
            &format!("GET /eval/run-page/ HTTP/1.1\r\nhost: {host}\r\nconnection: close\r\n\r\n"),
        );
        assert_eq!(response.status, 403, "{host}: {response:?}");
        let body: serde_json::Value =
            serde_json::from_slice(&response.body).expect("typed error is JSON");
        assert_eq!(body["error"]["kind"], "forbidden_host");
    }
    let localhost = http(
        port,
        &format!(
            "GET /eval/run-page/ HTTP/1.1\r\nhost: localhost:{port}\r\nconnection: close\r\n\r\n"
        ),
    );
    assert_eq!(localhost.status, 200, "{localhost:?}");
}

#[test]
fn asset_map_covers_every_source_file() {
    let (server, _queue) = live_server("run-assets");
    let port = port_of(&server);
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/eval");
    let mut files = Vec::new();
    let mut stack = vec![root.clone()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).expect("read the asset directory") {
            let path = entry.expect("directory entry").path();
            if path.is_dir() {
                stack.push(path);
            } else if !path
                .file_name()
                .expect("a file name")
                .to_string_lossy()
                .starts_with('.')
            {
                files.push(path);
            }
        }
    }
    assert!(files.len() >= 20, "the eval asset tree is populated");
    for file in files {
        let relative = file
            .strip_prefix(&root)
            .expect("under the asset root")
            .to_string_lossy()
            .replace('\\', "/");
        let response = http(
            port,
            &format!(
                "GET /eval/run-assets/{relative} HTTP/1.1\r\nhost: 127.0.0.1:{port}\r\nconnection: close\r\n\r\n"
            ),
        );
        assert_eq!(response.status, 200, "{relative}: {response:?}");
    }
}

#[test]
fn snapshot_round_trip_through_the_seeded_projector() {
    let (server, queue) = live_server("run-snapshot");
    let port = port_of(&server);
    seed_finished_run("run-snapshot", &queue, &repetition("task-1"));
    let snapshot = poll_snapshot(port, "run-snapshot", |snapshot| {
        snapshot["snapshot_revision"].as_u64().unwrap_or(0) >= 4
    });
    assert_eq!(snapshot["schema"], "aiperf.eval.observe/1");
    assert_eq!(snapshot["run"]["run_id"], "run-snapshot");
    assert_eq!(snapshot["execution"]["status"], "finished");
    assert_eq!(snapshot["latest_generation_complete"], true);
    assert_eq!(snapshot["aggregates"]["requested_repetitions"], 1);
    assert_eq!(snapshot["aggregates"]["finished_repetitions"], 1);
    assert_eq!(snapshot["aggregates"]["scored"], 1);
    assert_eq!(snapshot["aggregates"]["pass_at_1"], 1.0);
    assert_eq!(snapshot["repetitions"][0]["state"]["state"], "finished");
    // The seeded envelopes carried the unstamped sentinel; the serving edge
    // stamped receipt time.
    assert!(
        snapshot["repetitions"][0]["last_activity_at_ns"]
            .as_i64()
            .unwrap_or(0)
            > 0,
        "receipt stamping reached the projection: {snapshot}"
    );
    assert!(snapshot["capabilities"]["committed_lifecycle"]["status"] == "available");
}

/// The live feed, end to end over the loopback server: the suite's
/// `EvalRunEventV2` producer encodes one frame per fact onto the bounded
/// frame transport, and the server's drain decodes and reduces them into the
/// projection — the page's snapshot of one full run is served from the wire.
#[test]
fn a_live_run_is_served_from_the_wire() {
    let temp = tempfile::tempdir().expect("tempdir");
    let (fixture, mut journal) =
        begin_repair_run_dir(temp.path(), "suite-wire-fed", &"9".repeat(64));
    let run_id = "run-wire-fed";
    let clock = Arc::new(SystemWallClock::new());
    let projector = Projector::new(
        aiperf_eval::model::observe::identity::RunIdentity {
            run_id: run_id.to_owned(),
            deployment: None,
        },
        ObservationEpoch(0),
        live_capabilities(),
        clock,
    )
    .expect("the test run identity satisfies the bounds");
    let queue = Arc::new(BoundedObservationQueue::new());
    let (channel, receiver) = aiperf_eval::runs::scheduler::frame_channel::FrameChannel::new(
        aiperf_eval::runs::scheduler::frame_channel::FRAME_CHANNEL_CAPACITY,
    );
    let channel = Arc::new(channel);
    let server = EvalWebServer::for_live_run(
        WebBind::default(),
        run_id.to_owned(),
        Arc::new(tokio::sync::Mutex::new(projector)),
        queue,
        receiver,
        &channel,
        Some(LiveRepairSource {
            run_dir: &fixture.dir,
            plan_digest: &fixture.plan_digest,
        }),
    )
    .expect("the server binds on loopback");
    let port = port_of(&server);

    // The producer observes the pass: the validated prefix (the fixture
    // journal's open and start), a live stage, then the terminal and the
    // close — each appended durably to the journal before its observation,
    // exactly as the suite commits.
    let producer = aiperf_eval::runs::scheduler::observe_v2::EvalRunEventProducer::new(
        channel,
        run_id.to_owned(),
        None,
    );
    let trial_key = TrialKey {
        repetition: fixture.trial.clone(),
        trial_index: 0,
    };
    let prefix = vec![
        aiperf_eval::runs::journal::EvalJournalRecord {
            seq: 0,
            at_ns: 0,
            event: EvalJournalEvent::Opened {
                schema: JOURNAL_SCHEMA.into(),
                generation: 0,
                plan_digest: fixture.plan_digest.clone(),
                comparability_key: "7".repeat(64),
                aiperf: "fixture".into(),
            },
        },
        aiperf_eval::runs::journal::EvalJournalRecord {
            seq: 1,
            at_ns: 0,
            event: EvalJournalEvent::TrialStarted {
                key: trial_key.clone(),
                verify_only: false,
            },
        },
    ];
    aiperf_eval::runs::scheduler::progress::EvalRunProgress::replay(
        &producer,
        &fixture.trials,
        fixture.concurrency as usize,
        &[],
        &prefix,
    );
    aiperf_eval::runs::scheduler::live::EvalRunLive::stage(
        &producer,
        &trial_key,
        aiperf_eval::model::wire::trial::stage::TrialStage::Agent,
    );
    let terminal = EvalJournalEvent::TrialFinished {
        key: trial_key.clone(),
        classification: TrialClassification::Scored {
            passed: true,
            authority: ScoreAuthority::AiperfVerified,
        },
        reward: Some(1.0),
        record: RunRelativePath::new("records/p/verify-0/verification.json")
            .expect("a valid run-relative record path"),
        trajectory_sha256: None,
        stop: None,
        frozen_patch: false,
        session_retire_errors: 0,
    };
    journal
        .append(terminal.clone())
        .expect("append the terminal");
    aiperf_eval::runs::scheduler::progress::EvalRunProgress::appended(&producer, 2, terminal);
    let close = EvalJournalEvent::Closed { complete: true };
    journal.append(close.clone()).expect("append the close");
    aiperf_eval::runs::scheduler::progress::EvalRunProgress::appended(&producer, 3, close);
    drop(journal);

    let snapshot = poll_snapshot(port, run_id, |snapshot| {
        snapshot["execution"]["status"] == "finished"
    });
    assert_eq!(snapshot["schema"], "aiperf.eval.observe/1");
    assert_eq!(snapshot["run"]["run_id"], run_id);
    assert_eq!(snapshot["latest_generation_complete"], true);
    assert_eq!(snapshot["aggregates"]["requested_repetitions"], 1);
    assert_eq!(snapshot["aggregates"]["finished_repetitions"], 1);
    assert_eq!(snapshot["aggregates"]["scored"], 1);
    assert_eq!(snapshot["aggregates"]["pass_at_1"], 1.0);
    assert_eq!(snapshot["repetitions"][0]["state"]["state"], "finished");
    // The wire frames carried the unstamped sentinel; the serving edge
    // stamped receipt time.
    assert!(
        snapshot["repetitions"][0]["last_activity_at_ns"]
            .as_i64()
            .unwrap_or(0)
            > 0,
        "receipt stamping reached the projection: {snapshot}"
    );
    // A healthy run over the wire loses nothing.
    assert!(
        !snapshot["gaps"]
            .as_array()
            .is_some_and(|gaps| gaps.iter().any(|gap| gap["kind"] == "observation_dropped")),
        "no observation is dropped: {snapshot}"
    );
}

/// The transport classification keeps the repair semantics the queue-fed
/// path had: a committed-class frame that never crosses the wire (here the
/// suite plan, over the contract's frame bound at encode, reported by the
/// producer) arms the drain's journal repair, and the re-read restores the
/// membership seed — the projection still reaches the terminal, with the
/// loss surfaced as a typed gap.
#[test]
fn a_committed_wire_drop_is_repaired_from_the_journal() {
    let temp = tempfile::tempdir().expect("tempdir");
    let (fixture, mut journal) =
        begin_repair_run_dir(temp.path(), "suite-wire-repair", &"a".repeat(64));
    finish_repair_journal(&mut journal, &fixture.trial);
    let run_id = "run-wire-repair";
    let clock = Arc::new(SystemWallClock::new());
    let projector = Projector::new(
        aiperf_eval::model::observe::identity::RunIdentity {
            run_id: run_id.to_owned(),
            deployment: None,
        },
        ObservationEpoch(0),
        live_capabilities(),
        clock,
    )
    .expect("the test run identity satisfies the bounds");
    let queue = Arc::new(BoundedObservationQueue::new());
    let (channel, receiver) = aiperf_eval::runs::scheduler::frame_channel::FrameChannel::new(
        aiperf_eval::runs::scheduler::frame_channel::FRAME_CHANNEL_CAPACITY,
    );
    let channel = Arc::new(channel);
    let server = EvalWebServer::for_live_run(
        WebBind::default(),
        run_id.to_owned(),
        Arc::new(tokio::sync::Mutex::new(projector)),
        queue,
        receiver,
        &channel,
        Some(LiveRepairSource {
            run_dir: &fixture.dir,
            plan_digest: &fixture.plan_digest,
        }),
    )
    .expect("the server binds on loopback");
    let port = port_of(&server);
    let producer = aiperf_eval::runs::scheduler::observe_v2::EvalRunEventProducer::new(
        channel,
        run_id.to_owned(),
        None,
    );

    // The producer's admitted membership does not fit one frame: the
    // contract's own encoder refuses the plan frame, so the membership seed
    // never crosses the wire — a counted committed-class, oversized drop.
    let mut trials = fixture.trials.clone();
    trials.extend((0..8_000).map(|index| RepetitionKey {
        endpoint_profile_id: "p".to_owned(),
        task_id: format!("task-{index:06}-{}", "x".repeat(200)),
        repetition_index: 0,
    }));
    let trial_key = TrialKey {
        repetition: fixture.trial.clone(),
        trial_index: 0,
    };
    let prefix = vec![
        aiperf_eval::runs::journal::EvalJournalRecord {
            seq: 0,
            at_ns: 0,
            event: EvalJournalEvent::Opened {
                schema: JOURNAL_SCHEMA.into(),
                generation: 0,
                plan_digest: fixture.plan_digest.clone(),
                comparability_key: "7".repeat(64),
                aiperf: "fixture".into(),
            },
        },
        aiperf_eval::runs::journal::EvalJournalRecord {
            seq: 1,
            at_ns: 0,
            event: EvalJournalEvent::TrialStarted {
                key: trial_key.clone(),
                verify_only: false,
            },
        },
    ];
    aiperf_eval::runs::scheduler::progress::EvalRunProgress::replay(
        &producer,
        &trials,
        fixture.concurrency as usize,
        &[],
        &prefix,
    );
    // The terminal and the close commit on disk (already there via
    // finish_repair_journal) and are observed on the wire.
    let terminal = EvalJournalEvent::TrialFinished {
        key: trial_key.clone(),
        classification: TrialClassification::Scored {
            passed: true,
            authority: ScoreAuthority::AiperfVerified,
        },
        reward: Some(1.0),
        record: RunRelativePath::new("records/p/verify-0/verification.json")
            .expect("a valid run-relative record path"),
        trajectory_sha256: None,
        stop: None,
        frozen_patch: false,
        session_retire_errors: 0,
    };
    aiperf_eval::runs::scheduler::progress::EvalRunProgress::appended(&producer, 2, terminal);
    aiperf_eval::runs::scheduler::progress::EvalRunProgress::appended(
        &producer,
        3,
        EvalJournalEvent::Closed { complete: true },
    );
    drop(journal);

    // The membership the wire lost is restored from the journal re-read —
    // the disk plan's one trial, never the dropped frame's oversized list —
    // and the run still reaches its terminal.
    let snapshot = poll_snapshot(port, run_id, |snapshot| {
        snapshot["execution"]["status"] == "finished"
    });
    assert_eq!(snapshot["aggregates"]["requested_repetitions"], 1);
    assert_eq!(snapshot["aggregates"]["finished_repetitions"], 1);
    assert_eq!(snapshot["latest_generation_complete"], true);
    assert_eq!(snapshot["repetitions"][0]["state"]["state"], "finished");
    let count = snapshot["gaps"]
        .as_array()
        .expect("gap notices")
        .iter()
        .find(|gap| gap["kind"] == "observation_dropped")
        .and_then(|gap| gap["count"].as_u64())
        .expect("the snapshot carries the running dropped total");
    assert!(
        count >= 1,
        "the snapshot presents the wire loss: {snapshot}"
    );
}

#[test]
fn repetitions_pagination_and_cursor_guards() {
    let (server, queue) = live_server("run-pages");
    let port = port_of(&server);
    let trials: Vec<RepetitionKey> = (0..501)
        .map(|index| repetition(&format!("task-{index}")))
        .collect();
    queue.emit(EnvelopeDraft {
        run_id: "run-pages".to_owned(),
        observation_epoch: ObservationEpoch(0),
        entity_id: EntityId::Run,
        entity_revision: EntityRevision(0),
        authority: Authority::CommittedLifecycle,
        observed_at_ns: 0,
        producer: None,
        journal: None,
        payload: ObservationPayload::MembershipSeeded {
            repetitions: trials,
            concurrency: 4,
        },
    });
    let snapshot = poll_snapshot(port, "run-pages", |snapshot| {
        snapshot["aggregates"]["requested_repetitions"].as_u64() == Some(501)
    });
    assert_eq!(
        snapshot["repetitions"]
            .as_array()
            .expect("trial rows")
            .len(),
        DEFAULT_REPETITION_PAGE
    );
    let cursor = snapshot["next_cursor"]
        .as_str()
        .expect("a second page exists")
        .to_owned();
    let page = http(
        port,
        &format!(
            "GET /api/v1/eval-observe/runs/run-pages/repetitions?cursor={cursor} HTTP/1.1\r\n\
             host: 127.0.0.1:{port}\r\nconnection: close\r\n\r\n"
        ),
    );
    assert_eq!(page.status, 200, "{page:?}");
    let page: serde_json::Value = serde_json::from_slice(&page.body).expect("the page is JSON");
    assert_eq!(page["repetitions"].as_array().expect("trial rows").len(), 1);
    assert!(page["next_cursor"].is_null());

    // A missing or undecodable cursor fails closed.
    for suffix in ["", "?cursor=not-a-token"] {
        let response = http(
            port,
            &format!(
                "GET /api/v1/eval-observe/runs/run-pages/repetitions{suffix} HTTP/1.1\r\n\
                 host: 127.0.0.1:{port}\r\nconnection: close\r\n\r\n"
            ),
        );
        assert_eq!(response.status, 400, "{suffix}: {response:?}");
        let body: serde_json::Value =
            serde_json::from_slice(&response.body).expect("typed error is JSON");
        assert_eq!(body["error"]["kind"], "cursor_invalid");
    }
    // A cursor minted for another run is a typed resync, never a cross-run
    // merge.
    let foreign = CursorToken {
        run_id: "other-run".to_owned(),
        observation_epoch: ObservationEpoch(0),
        revision: 0,
        query_fingerprint: None,
        position: Some(0),
    }
    .encode();
    let response = http(
        port,
        &format!(
            "GET /api/v1/eval-observe/runs/run-pages/repetitions?cursor={foreign} HTTP/1.1\r\n\
             host: 127.0.0.1:{port}\r\nconnection: close\r\n\r\n"
        ),
    );
    assert_eq!(response.status, 409, "{response:?}");
    let body: serde_json::Value = serde_json::from_slice(&response.body).expect("typed error");
    assert_eq!(body["error"]["kind"], "resync_required");
    assert_eq!(body["error"]["reason"], "run_mismatch");
}

/// One raw WebSocket handshake; on success returns the socket.
fn ws_connect(port: u16, path: &str, origin: Option<&str>) -> (TcpStream, RawResponse) {
    let mut stream = TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, port))
        .expect("connect to the loopback server");
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .expect("set read timeout");
    let origin_header = origin
        .map(|origin| format!("origin: {origin}\r\n"))
        .unwrap_or_default();
    let request = format!(
        "GET {path} HTTP/1.1\r\n\
         host: 127.0.0.1:{port}\r\n\
         {origin_header}\
         connection: Upgrade\r\n\
         upgrade: websocket\r\n\
         sec-websocket-version: 13\r\n\
         sec-websocket-key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n"
    );
    stream
        .write_all(request.as_bytes())
        .expect("write the handshake");
    // Read just the headers; the 101 response has no body.
    let mut raw = Vec::new();
    let mut byte = [0_u8; 1];
    while !raw.ends_with(b"\r\n\r\n") {
        match stream.read(&mut byte) {
            Ok(0) => break,
            Ok(_) => raw.push(byte[0]),
            Err(err) => panic!("handshake read failed: {err}"),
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
    // Server frames are never masked.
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

/// Reads frames until a text frame matching `want` arrives or the deadline
/// passes; returns every text frame seen.
fn ws_read_until(stream: &mut TcpStream, deadline: Duration, want: &str) -> Vec<serde_json::Value> {
    let until = Instant::now() + deadline;
    let mut seen = Vec::new();
    loop {
        let (opcode, payload) = ws_read_frame(stream);
        if opcode == 0x8 {
            panic!("the socket closed before {want} arrived");
        }
        if opcode != 0x1 {
            continue;
        }
        let frame: serde_json::Value = serde_json::from_slice(&payload).expect("the frame is JSON");
        let matched = frame.to_string().contains(want);
        seen.push(frame);
        if matched {
            return seen;
        }
        assert!(Instant::now() < until, "never saw {want}; saw {seen:?}");
    }
}

#[test]
fn websocket_subscribe_event_heartbeat_resync() {
    let (server, queue) = live_server("run-ws");
    let port = port_of(&server);
    seed_finished_run("run-ws", &queue, &repetition("task-1"));
    let snapshot = poll_snapshot(port, "run-ws", |snapshot| {
        snapshot["snapshot_revision"].as_u64().unwrap_or(0) >= 4
    });
    let revision = snapshot["snapshot_revision"].as_u64().expect("a revision");

    // A foreign origin is refused before any upgrade.
    let (_, refused) = ws_connect(
        port,
        &format!("/api/v1/eval-observe/runs/run-ws/ws?epoch=0&revision={revision}"),
        Some("http://evil.example"),
    );
    assert_eq!(refused.status, 403, "{refused:?}");

    // A well-formed subscription bridges and then streams live frames.
    let (mut socket, handshake) = ws_connect(
        port,
        &format!("/api/v1/eval-observe/runs/run-ws/ws?epoch=0&revision={revision}"),
        Some(&format!("http://127.0.0.1:{port}")),
    );
    assert_eq!(handshake.status, 101, "{handshake:?}");
    assert_eq!(
        handshake.header("sec-websocket-accept"),
        Some("s3pPLMBiTxaQ9kYGzzhZRbK+xOo=")
    );

    // A live settled call arrives as an event frame.
    queue.emit(EnvelopeDraft {
        run_id: "run-ws".to_owned(),
        observation_epoch: ObservationEpoch(0),
        entity_id: EntityId::Run,
        entity_revision: EntityRevision(7),
        authority: Authority::ProvisionalObservation,
        observed_at_ns: 0,
        producer: None,
        journal: None,
        payload: ObservationPayload::AdmissionPaused {
            is_paused: true,
            reason: None,
            generation: 0,
        },
    });
    let frames = ws_read_until(&mut socket, Duration::from_secs(10), "\"admission_paused\"");
    let event = frames
        .iter()
        .find(|frame| frame["frame"] == "event")
        .expect("an event frame");
    assert_eq!(event["envelope"]["schema"], "aiperf.eval.observe/1");
    assert_eq!(event["envelope"]["run_id"], "run-ws");
    // Receipt stamping: the draft carried the 0 sentinel.
    assert!(event["envelope"]["observed_at_ns"].as_i64().unwrap_or(0) > 0);

    // Heartbeats arrive every 5 s.
    let frames = ws_read_until(&mut socket, Duration::from_secs(8), "\"heartbeat\"");
    let heartbeat = frames
        .iter()
        .find(|frame| frame["frame"] == "heartbeat")
        .expect("a heartbeat frame");
    assert!(heartbeat["at_ns"].as_i64().expect("a timestamp") > 0);
    ws_send_frame(&mut socket, 0x8, &[]);

    // A stale epoch gets the typed resync frame.
    let (mut socket, handshake) = ws_connect(
        port,
        "/api/v1/eval-observe/runs/run-ws/ws?epoch=999&revision=0",
        Some(&format!("http://127.0.0.1:{port}")),
    );
    assert_eq!(handshake.status, 101, "{handshake:?}");
    let frames = ws_read_until(&mut socket, Duration::from_secs(10), "resync_required");
    let resync = frames
        .iter()
        .find(|frame| frame["frame"] == "resync_required")
        .expect("a resync frame");
    assert_eq!(resync["reason"], "epoch_changed");

    // Malformed subscription parameters fail closed before the upgrade.
    let (bad, refused) = ws_connect(
        port,
        "/api/v1/eval-observe/runs/run-ws/ws?epoch=x&revision=0",
        Some(&format!("http://127.0.0.1:{port}")),
    );
    assert_eq!(refused.status, 400, "{refused:?}");
    drop(bad);
}

#[test]
fn websocket_window_evicted_resync() {
    let (server, queue) = live_server_with_window("run-evict", Some(4));
    let port = port_of(&server);
    let trial = repetition("task-1");
    queue.emit(EnvelopeDraft {
        run_id: "run-evict".to_owned(),
        observation_epoch: ObservationEpoch(0),
        entity_id: EntityId::Run,
        entity_revision: EntityRevision(0),
        authority: Authority::CommittedLifecycle,
        observed_at_ns: 0,
        producer: None,
        journal: None,
        payload: ObservationPayload::MembershipSeeded {
            repetitions: vec![trial.clone()],
            concurrency: 1,
        },
    });
    queue.emit(opened("run-evict", 0));
    queue.emit(started("run-evict", 1, &trial));
    for revision in 0..5_u64 {
        queue.emit(EnvelopeDraft {
            run_id: "run-evict".to_owned(),
            observation_epoch: ObservationEpoch(0),
            entity_id: trial_entity(&trial),
            entity_revision: EntityRevision(revision),
            authority: Authority::ProvisionalObservation,
            observed_at_ns: 0,
            producer: None,
            journal: None,
            payload: ObservationPayload::TrialStageChanged {
                stage: aiperf_eval::model::wire::trial::stage::TrialStage::Agent,
            },
        });
    }
    let snapshot = poll_snapshot(port, "run-evict", |snapshot| {
        snapshot["snapshot_revision"].as_u64().unwrap_or(0) >= 8
    });
    assert!(
        snapshot["gaps"]
            .as_array()
            .expect("gap notices")
            .iter()
            .any(|gap| gap["kind"] == "window_evicted"),
        "the eviction is visible in the snapshot: {snapshot}"
    );
    // A cursor below the evicted envelope watermark cannot be served.
    let (mut socket, handshake) = ws_connect(
        port,
        "/api/v1/eval-observe/runs/run-evict/ws?epoch=0&revision=1",
        Some(&format!("http://127.0.0.1:{port}")),
    );
    assert_eq!(handshake.status, 101, "{handshake:?}");
    let frames = ws_read_until(&mut socket, Duration::from_secs(10), "resync_required");
    let resync = frames
        .iter()
        .find(|frame| frame["frame"] == "resync_required")
        .expect("a resync frame");
    assert_eq!(resync["reason"], "window_evicted");
}

#[test]
fn retained_run_rejects_invalid_directories() {
    let empty = tempfile::tempdir().expect("tempdir");
    assert!(EvalWebServer::for_retained_run(WebBind::default(), empty.path()).is_err());
    let garbage = tempfile::tempdir().expect("tempdir");
    std::fs::write(garbage.path().join("plan.json"), b"not json").expect("write plan");
    assert!(EvalWebServer::for_retained_run(WebBind::default(), garbage.path()).is_err());

    // The admission custody opens the run root no-follow: a symlinked root
    // refuses, mirroring the evidence scope's admission posture.
    #[cfg(unix)]
    {
        let parent = tempfile::tempdir().expect("tempdir");
        let real = write_repair_run_dir(parent.path());
        let link = parent.path().join("linked-run");
        std::os::unix::fs::symlink(&real.dir, &link).expect("symlink the run root");
        assert!(
            EvalWebServer::for_retained_run(WebBind::default(), &link).is_err(),
            "a symlinked run root refuses the no-follow admission custody"
        );
    }
}

#[test]
fn binds_loopback_only() {
    let (server, _queue) = live_server("run-bind");
    let port = port_of(&server);
    assert!(server.url().starts_with("http://127.0.0.1:"));
    TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, port)).expect("loopback connects");
    // A non-loopback local address must not reach the listener. Discover one
    // via a UDP "connect" (no traffic is sent); without a non-loopback
    // interface there is nothing to refuse.
    let probe =
        std::net::UdpSocket::bind((std::net::Ipv4Addr::UNSPECIFIED, 0)).and_then(|socket| {
            socket.connect((std::net::Ipv4Addr::new(192, 0, 2, 1), 9))?;
            socket.local_addr()
        });
    if let Ok(address) = probe
        && !address.ip().is_loopback()
    {
        assert!(
            TcpStream::connect((address.ip(), port)).is_err(),
            "the listener must refuse non-loopback {address}"
        );
    }
}

/// BTreeMap import guard: the store contract reads aggregates as maps; keep
/// serde_json object construction honest in tests.
#[test]
fn summary_envelopes_reach_subscribers() {
    let (server, queue) = live_server("run-summary");
    let port = port_of(&server);
    seed_finished_run("run-summary", &queue, &repetition("task-1"));
    let _ = poll_snapshot(port, "run-summary", |snapshot| {
        snapshot["snapshot_revision"].as_u64().unwrap_or(0) >= 4
    });
    let (mut socket, handshake) = ws_connect(
        port,
        "/api/v1/eval-observe/runs/run-summary/ws?epoch=0&revision=0",
        Some(&format!("http://127.0.0.1:{port}")),
    );
    assert_eq!(handshake.status, 101, "{handshake:?}");
    // The bridge replays the retained window (including the coalescable run
    // summary the drain emitted when the aggregates first moved).
    let frames = ws_read_until(&mut socket, Duration::from_secs(10), "run_summary_observed");
    let summary = frames
        .iter()
        .filter(|frame| frame["frame"] == "event")
        .map(|frame| &frame["envelope"])
        .find(|envelope| envelope["kind"] == "run_summary_observed")
        .expect("a run summary envelope");
    assert_eq!(summary["aggregates"]["finished_repetitions"], 1);
    assert_eq!(summary["execution"]["status"], "finished");
}

#[test]
fn websocket_gap_notice_on_queue_overflow() {
    let (server, queue) = live_server("run-gap-live");
    let port = port_of(&server);
    let trial = repetition("task-1");
    queue.emit(EnvelopeDraft {
        run_id: "run-gap-live".to_owned(),
        observation_epoch: ObservationEpoch(0),
        entity_id: EntityId::Run,
        entity_revision: EntityRevision(0),
        authority: Authority::CommittedLifecycle,
        observed_at_ns: 0,
        producer: None,
        journal: None,
        payload: ObservationPayload::MembershipSeeded {
            repetitions: vec![trial.clone()],
            concurrency: 1,
        },
    });
    queue.emit(opened("run-gap-live", 0));
    let snapshot = poll_snapshot(port, "run-gap-live", |snapshot| {
        snapshot["snapshot_revision"].as_u64().unwrap_or(0) >= 2
    });
    let revision = snapshot["snapshot_revision"].as_u64().expect("a revision");
    let (mut socket, handshake) = ws_connect(
        port,
        &format!("/api/v1/eval-observe/runs/run-gap-live/ws?epoch=0&revision={revision}"),
        Some(&format!("http://127.0.0.1:{port}")),
    );
    assert_eq!(handshake.status, 101, "{handshake:?}");

    // Overflow the bounded projection queue: a burst well beyond capacity,
    // so the drain's next pass observes dropped observations and frames the
    // loss. Every draft repeats the same committed start fact, so the
    // survivors reduce to one applied envelope and the pass does not flood
    // the subscriber's bounded frame budget with event frames.
    let burst = 3 * aiperf_eval::model::observe::bounds::PROJECTION_QUEUE_CAPACITY;
    for _ in 0..burst {
        queue.emit(started("run-gap-live", 1, &trial));
    }
    let mut frames = ws_read_until(
        &mut socket,
        Duration::from_secs(10),
        "\"observation_dropped\"",
    );
    let gap_index = frames
        .iter()
        .position(|frame| frame["frame"] == "gap_notice")
        .expect("a gap_notice frame");
    let notices = frames[gap_index]["notices"]
        .as_array()
        .expect("the gap notice list");
    assert!(
        notices
            .iter()
            .any(|notice| notice["kind"] == "observation_dropped"
                && notice["count"].as_u64().unwrap_or(0) >= 1),
        "the queue overflow is a typed drop notice: {notices:?}"
    );
    // Loss is framed before the pass's newer facts: the one applied start
    // fact's event frame follows the gap notice, never precedes it.
    assert!(
        !frames[..gap_index]
            .iter()
            .any(|frame| frame["frame"] == "event" && frame["envelope"]["kind"] == "trial_started"),
        "no newer fact precedes the loss frame: {frames:?}"
    );
    frames.extend(ws_read_until(
        &mut socket,
        Duration::from_secs(10),
        "\"trial_started\"",
    ));
    let event_index = frames
        .iter()
        .position(|frame| frame["frame"] == "event" && frame["envelope"]["kind"] == "trial_started")
        .expect("the applied start fact's event frame");
    assert!(
        gap_index < event_index,
        "loss before newer facts: {frames:?}"
    );
    ws_send_frame(&mut socket, 0x8, &[]);

    // The same loss rides the snapshot's coalesced presentation.
    let snapshot = poll_snapshot(port, "run-gap-live", |snapshot| {
        snapshot["gaps"]
            .as_array()
            .is_some_and(|gaps| gaps.iter().any(|gap| gap["kind"] == "observation_dropped"))
    });
    let count = snapshot["gaps"]
        .as_array()
        .expect("gap notices")
        .iter()
        .find(|gap| gap["kind"] == "observation_dropped")
        .and_then(|gap| gap["count"].as_u64())
        .expect("the snapshot carries the running dropped total");
    assert!(count >= 1, "the snapshot presents the loss: {snapshot}");
}

#[test]
fn websocket_gap_notice_bridged_after_window_eviction() {
    // A run whose retained window (capacity 4) has already evicted before
    // the client subscribes. The envelopes are applied directly so the
    // boundary is exact: revisions 1..=8 applied, the window retains
    // revisions 5..=8, and the coalesced eviction notice rides revision 8.
    let run_id = "run-gap-bridge";
    let clock = Arc::new(SystemWallClock::new());
    let identity = aiperf_eval::model::observe::identity::RunIdentity {
        run_id: run_id.to_owned(),
        deployment: None,
    };
    let mut projector = Projector::with_window_capacity(
        identity,
        ObservationEpoch(0),
        live_capabilities(),
        clock,
        4,
    )
    .expect("the test run identity satisfies the bounds");
    let trial = repetition("task-1");
    let mut drafts = vec![
        EnvelopeDraft {
            run_id: run_id.to_owned(),
            observation_epoch: ObservationEpoch(0),
            entity_id: EntityId::Run,
            entity_revision: EntityRevision(0),
            authority: Authority::CommittedLifecycle,
            observed_at_ns: 0,
            producer: None,
            journal: None,
            payload: ObservationPayload::MembershipSeeded {
                repetitions: vec![trial.clone()],
                concurrency: 1,
            },
        },
        opened(run_id, 0),
        started(run_id, 1, &trial),
    ];
    for revision in 0..5_u64 {
        drafts.push(EnvelopeDraft {
            run_id: run_id.to_owned(),
            observation_epoch: ObservationEpoch(0),
            entity_id: trial_entity(&trial),
            entity_revision: EntityRevision(revision),
            authority: Authority::ProvisionalObservation,
            observed_at_ns: 0,
            producer: None,
            journal: None,
            payload: ObservationPayload::TrialStageChanged {
                stage: aiperf_eval::model::wire::trial::stage::TrialStage::Agent,
            },
        });
    }
    for (sequence, draft) in drafts.into_iter().enumerate() {
        projector
            .apply(&draft.into_envelope(StreamSequence(sequence as u64)))
            .expect("the seeded envelopes satisfy the run's identity");
    }
    assert_eq!(projector.revision(), 8);
    let queue = Arc::new(BoundedObservationQueue::new());
    let (channel, receiver) = aiperf_eval::runs::scheduler::frame_channel::FrameChannel::new(
        aiperf_eval::runs::scheduler::frame_channel::FRAME_CHANNEL_CAPACITY,
    );
    let server = EvalWebServer::for_live_run(
        WebBind::default(),
        run_id.to_owned(),
        Arc::new(tokio::sync::Mutex::new(projector)),
        queue,
        receiver,
        &channel,
        None,
    )
    .expect("the server binds on loopback");
    let port = port_of(&server);

    // Revision 4 is exactly at the evicted-envelope watermark: servable, and
    // the eviction notice attributed above it bridges as a gap_notice frame
    // before the newer replayed events.
    let (mut socket, handshake) = ws_connect(
        port,
        &format!("/api/v1/eval-observe/runs/{run_id}/ws?epoch=0&revision=4"),
        Some(&format!("http://127.0.0.1:{port}")),
    );
    assert_eq!(handshake.status, 101, "{handshake:?}");
    // Read the full bridge: the gap notice plus the four retained events.
    let mut frames = ws_read_until(
        &mut socket,
        Duration::from_secs(10),
        "\"trial_stage_changed\"",
    );
    while frames
        .iter()
        .filter(|frame| frame["frame"] == "event")
        .count()
        < 4
    {
        frames.extend(ws_read_until(
            &mut socket,
            Duration::from_secs(10),
            "\"trial_stage_changed\"",
        ));
    }
    let gap_index = frames
        .iter()
        .position(|frame| frame["frame"] == "gap_notice")
        .expect("a gap_notice frame");
    let notices = frames[gap_index]["notices"]
        .as_array()
        .expect("the gap notice list");
    assert!(
        notices
            .iter()
            .any(|notice| notice["kind"] == "window_evicted" && notice["evicted_before"].is_u64()),
        "the eviction notice bridges: {notices:?}"
    );
    let event_index = frames
        .iter()
        .position(|frame| frame["frame"] == "event")
        .expect("a replayed event frame");
    assert!(
        gap_index < event_index,
        "loss is framed before the newer facts: {frames:?}"
    );
    assert_eq!(
        frames
            .iter()
            .filter(|frame| frame["frame"] == "event")
            .count(),
        4,
        "the retained window above the cursor bridges in full: {frames:?}"
    );
    ws_send_frame(&mut socket, 0x8, &[]);
}

#[test]
fn websocket_cursor_beyond_projection_fails_closed() {
    let (server, _queue) = live_server("run-gap-closed");
    let port = port_of(&server);
    let (mut socket, handshake) = ws_connect(
        port,
        "/api/v1/eval-observe/runs/run-gap-closed/ws?epoch=0&revision=999999",
        Some(&format!("http://127.0.0.1:{port}")),
    );
    assert_eq!(handshake.status, 101, "{handshake:?}");
    // A cursor the projection can never reach fails closed: the socket
    // closes without leaking any event, gap, or resync frame.
    loop {
        let (opcode, payload) = ws_read_frame(&mut socket);
        if opcode == 0x8 {
            break;
        }
        if opcode == 0x1 {
            let frame: serde_json::Value =
                serde_json::from_slice(&payload).expect("the frame is JSON");
            panic!("a refused cursor must not receive frames: {frame}");
        }
    }
}

/// The repair fixture's outcome parts: the run directory, its trial key,
/// the membership seed's concurrency as the repair re-read recomputes it
/// (`resolve_pools` over the plan's run config and this host's detected
/// capacity), and the plan's digest — the admitted run identity a
/// [`LiveRepairSource`] binds.
struct RepairFixture {
    dir: std::path::PathBuf,
    trial: RepetitionKey,
    /// Every fixture trial (the first is `trial`), for multi-task fixtures.
    trials: Vec<RepetitionKey>,
    concurrency: u32,
    plan_digest: String,
}

/// Writes a minimal run directory (`plan.json` + `journal.jsonl`) whose
/// journal carries the fixture trial's open (seq 0) and start (seq 1),
/// returning the fixture parts and the LIVE journal writer (its per-record
/// fsync makes each later append durable at once) so a probe can append the
/// terminal prefix after a repair read's cutoff. `lock_sha256` salts the
/// plan identity: two directories built with different salts carry the same
/// trial keys under different plan digests.
fn begin_repair_run_dir(
    parent: &std::path::Path,
    dir_name: &str,
    lock_sha256: &str,
) -> (RepairFixture, EvalJournal) {
    begin_repair_run_dir_with_tasks(parent, dir_name, lock_sha256, &["task-1"])
}

/// The fixture run directory over an explicit task list: one trial per task
/// (repetition 0), the journal opened and the FIRST trial started.
fn begin_repair_run_dir_with_tasks(
    parent: &std::path::Path,
    dir_name: &str,
    lock_sha256: &str,
    tasks: &[&str],
) -> (RepairFixture, EvalJournal) {
    let dir = parent.join(dir_name);
    std::fs::create_dir_all(&dir).expect("create the run dir");
    let config = serde_json::from_value(serde_json::json!({
        "schema": "aiperf.eval/1",
        "dataset": { "kind": "harbor", "lock": "/unused/lock.json", "max_source_bytes": 1048576, "max_source_entries": 100, "tasks": tasks },
        "endpoint_profiles": { "p": { "urls": ["http://repair-unused.invalid:9/v1"], "model": "repair-model", "streaming": true } },
        "agent": { "kind": "native", "preset": "aiperf-shell-v1", "limits": { "model_calls": 8, "wall_time_seconds": 600.0 }, "sampling": { "temperature": 0.0, "max_output_tokens": 64 } },
        "sandbox": { "verifier_egress": "none" }, "run": {}
    }))
    .expect("the fixture config parses");
    let plan = EvalRunPlanDocument {
        schema: "aiperf.eval/1".into(),
        kind: aiperf_eval::runs::run_plan::classification::SCHEDULED_PLAN_KIND.into(),
        eligibility_program_timing: None,
        config,
        lock_sha256: lock_sha256.to_owned(),
        selection_sha256: "2".repeat(64),
        tasks: tasks
            .iter()
            .enumerate()
            .map(|(ordinal, name)| PlannedTask {
                name: (*name).into(),
                ordinal: ordinal as u32,
                harbor_sha256: "3".repeat(64),
                source_digest: "4".repeat(64),
                normalized_package_digest: "5".repeat(64),
            })
            .collect(),
        agent_definition_digest: "6".repeat(64),
        aiperf: "fixture".into(),
        image_ledger_sha256: None,
        verifier_version: None,
        comparability_key: "7".repeat(64),
        token_source: None,
        timing_comparability_key: None,
        environment: None,
        report_hash_key: "8".repeat(64),
        eligibility_task_timing: None,
    };
    std::fs::write(
        dir.join("plan.json"),
        serde_json::to_vec(&plan).expect("plan serializes"),
    )
    .expect("write the plan");
    let plan_digest = plan.digest().expect("the fixture plan digests");
    let trials: Vec<RepetitionKey> = tasks
        .iter()
        .map(|name| RepetitionKey {
            endpoint_profile_id: "p".to_owned(),
            task_id: (*name).to_owned(),
            repetition_index: 0,
        })
        .collect();
    let key = TrialKey {
        repetition: trials[0].clone(),
        trial_index: 0,
    };
    let mut journal = EvalJournal::create(
        &dir.join("journal.jsonl"),
        std::rc::Rc::new(aiperf_core::clock::SimClock::new()),
        EvalJournalEvent::Opened {
            schema: JOURNAL_SCHEMA.into(),
            generation: 0,
            plan_digest: plan_digest.clone(),
            comparability_key: plan.comparability_key.clone(),
            aiperf: "fixture".into(),
        },
    )
    .expect("create the journal");
    journal
        .append(EvalJournalEvent::TrialStarted {
            key,
            verify_only: false,
        })
        .expect("append the start");
    let concurrency = u32::try_from(
        aiperf_eval::runs::scheduler::resolve_pools(
            &plan.config.run_or_default(),
            aiperf_eval::runs::scheduler::HostCapacity::detect(),
        )
        .trials,
    )
    .expect("the fixture's resolved concurrency fits u32");
    let trial = trials[0].clone();
    (
        RepairFixture {
            dir,
            trial,
            trials,
            concurrency,
            plan_digest,
        },
        journal,
    )
}

/// Appends the fixture trial's terminal (seq 2) and the generation close
/// (seq 3) to a live repair-fixture journal.
fn finish_repair_journal(journal: &mut EvalJournal, trial: &RepetitionKey) {
    journal
        .append(EvalJournalEvent::TrialFinished {
            key: TrialKey {
                repetition: trial.clone(),
                trial_index: 0,
            },
            classification: TrialClassification::Scored {
                passed: true,
                authority: ScoreAuthority::AiperfVerified,
            },
            reward: Some(1.0),
            record: RunRelativePath::new("records/p/verify-0/verification.json")
                .expect("a valid run-relative record path"),
            trajectory_sha256: None,
            stop: None,
            frozen_patch: false,
            session_retire_errors: 0,
        })
        .expect("append the terminal");
    journal
        .append(EvalJournalEvent::Closed { complete: true })
        .expect("append the close");
}

/// Creates one more journal generation in the fixture run directory — its
/// `Opened` record bound to the same plan identity — optionally with a
/// durable close (a NON-final generation reads invalid without one).
fn create_repair_generation(
    dir: &std::path::Path,
    generation: u32,
    plan_digest: &str,
    closed: bool,
) {
    let mut journal = EvalJournal::create(
        &dir.join(format!("journal.{generation}.jsonl")),
        std::rc::Rc::new(aiperf_core::clock::SimClock::new()),
        EvalJournalEvent::Opened {
            schema: JOURNAL_SCHEMA.into(),
            generation,
            plan_digest: plan_digest.to_owned(),
            comparability_key: "7".repeat(64),
            aiperf: "fixture".into(),
        },
    )
    .expect("create the generation");
    if closed {
        journal
            .append(EvalJournalEvent::Closed { complete: true })
            .expect("close the generation");
    }
}

/// Writes a minimal run directory whose journal carries one trial's full
/// lifecycle — opened (seq 0), started (seq 1), finished (seq 2), closed
/// (seq 3).
fn write_repair_run_dir(parent: &std::path::Path) -> RepairFixture {
    let (fixture, mut journal) = begin_repair_run_dir(parent, "suite-repair", &"1".repeat(64));
    finish_repair_journal(&mut journal, &fixture.trial);
    drop(journal);
    fixture
}

/// The membership seed draft the suite's replay synthesizes (committed
/// authority, no journal position).
fn seed_draft(run_id: &str, trial: &RepetitionKey, concurrency: u32) -> EnvelopeDraft {
    EnvelopeDraft {
        run_id: run_id.to_owned(),
        observation_epoch: ObservationEpoch(0),
        entity_id: EntityId::Run,
        entity_revision: EntityRevision(0),
        authority: Authority::CommittedLifecycle,
        observed_at_ns: 0,
        producer: None,
        journal: None,
        payload: ObservationPayload::MembershipSeeded {
            repetitions: vec![trial.clone()],
            concurrency,
        },
    }
}

/// The committed-lifecycle repair finding, serving edge: a
/// committed terminal and generation close dropped by the bounded queue
/// under a contended lock are restored from a journal re-read — the
/// connected subscriber sees the typed loss BEFORE the restored terminal's
/// event frame, and the snapshot reaches the exact finished state while
/// the drop stays honestly visible in the coalesced gap presentation.
#[test]
fn committed_lifecycle_drops_are_repaired_from_the_journal() {
    let temp = tempfile::tempdir().expect("tempdir");
    let fixture = write_repair_run_dir(temp.path());
    let run_id = "run-repair-live";
    let clock = Arc::new(SystemWallClock::new());
    let projector = Projector::new(
        aiperf_eval::model::observe::identity::RunIdentity {
            run_id: run_id.to_owned(),
            deployment: None,
        },
        ObservationEpoch(0),
        live_capabilities(),
        clock,
    )
    .expect("the test run identity satisfies the bounds");
    let queue = Arc::new(BoundedObservationQueue::new());
    let (channel, receiver) = aiperf_eval::runs::scheduler::frame_channel::FrameChannel::new(
        aiperf_eval::runs::scheduler::frame_channel::FRAME_CHANNEL_CAPACITY,
    );
    let server = EvalWebServer::for_live_run(
        WebBind::default(),
        run_id.to_owned(),
        Arc::new(tokio::sync::Mutex::new(projector)),
        queue.clone(),
        receiver,
        &channel,
        Some(LiveRepairSource {
            run_dir: &fixture.dir,
            plan_digest: &fixture.plan_digest,
        }),
    )
    .expect("the server binds on loopback");
    let port = port_of(&server);
    let trial = fixture.trial.clone();

    // The seed, the generation open, and the trial's start apply; the run
    // is mid-execution with one active trial.
    queue.emit(seed_draft(run_id, &trial, fixture.concurrency));
    queue.emit(opened(run_id, 0));
    queue.emit(started(run_id, 1, &trial));
    let snapshot = poll_snapshot(port, run_id, |snapshot| {
        snapshot["aggregates"]["active_trials"].as_u64() == Some(1)
    });
    let revision = snapshot["snapshot_revision"].as_u64().expect("a revision");

    // A subscriber connected at the current boundary.
    let (mut socket, handshake) = ws_connect(
        port,
        &format!("/api/v1/eval-observe/runs/{run_id}/ws?epoch=0&revision={revision}"),
        Some(&format!("http://127.0.0.1:{port}")),
    );
    assert_eq!(handshake.status, 101, "{handshake:?}");

    // The terminal and the generation close drop under a contended queue
    // lock: committed-lifecycle loss, counted on the committed axis — the
    // journal already carries both records (the callback follows the durable
    // append), so the drain's repair pass re-reads and re-applies them.
    let held = queue.hold_queue_lock_for_probe();
    queue.emit(finished(run_id, 2, &trial));
    queue.emit(closed(run_id, 3));
    drop(held);
    // A throttled summary re-emission racing the held lock may also drop
    // (provisional); the committed axis counts exactly the two lifecycle
    // records.
    assert!(queue.dropped_count() >= 2);
    assert_eq!(queue.committed_dropped_count(), 2);

    // The subscriber sees the typed loss BEFORE the repaired terminal.
    let mut frames = ws_read_until(
        &mut socket,
        Duration::from_secs(10),
        "\"observation_dropped\"",
    );
    let gap_index = frames
        .iter()
        .position(|frame| frame["frame"] == "gap_notice")
        .expect("a gap_notice frame");
    assert!(
        !frames[..gap_index]
            .iter()
            .any(|frame| frame["frame"] == "event"
                && frame["envelope"]["kind"] == "trial_finished"),
        "no terminal precedes the loss frame: {frames:?}"
    );
    frames.extend(ws_read_until(
        &mut socket,
        Duration::from_secs(10),
        "\"trial_finished\"",
    ));
    let event_index = frames
        .iter()
        .position(|frame| {
            frame["frame"] == "event" && frame["envelope"]["kind"] == "trial_finished"
        })
        .expect("the repaired terminal's event frame");
    assert!(
        gap_index < event_index,
        "loss before the restored fact: {frames:?}"
    );
    // The restored terminal carries the durable journal position it was
    // repaired from, and the repaired close follows.
    assert_eq!(frames[event_index]["envelope"]["journal"]["seq"], 2);
    let frames = ws_read_until(
        &mut socket,
        Duration::from_secs(10),
        "\"generation_closed\"",
    );
    assert!(
        frames
            .iter()
            .any(|frame| frame["frame"] == "event"
                && frame["envelope"]["kind"] == "generation_closed"),
        "the repaired close reaches the subscriber: {frames:?}"
    );
    ws_send_frame(&mut socket, 0x8, &[]);

    // The projection reaches the exact finished state...
    let snapshot = poll_snapshot(port, run_id, |snapshot| {
        snapshot["execution"]["status"] == "finished"
    });
    assert_eq!(snapshot["aggregates"]["finished_repetitions"], 1);
    assert_eq!(snapshot["aggregates"]["active_trials"], 0);
    assert_eq!(snapshot["aggregates"]["scored"], 1);
    assert_eq!(snapshot["latest_generation_complete"], true);
    assert_eq!(snapshot["journal"]["seq"], 3);
    // ...and the loss stays honestly visible beside the repaired state.
    let count = snapshot["gaps"]
        .as_array()
        .expect("gap notices")
        .iter()
        .find(|gap| gap["kind"] == "observation_dropped")
        .and_then(|gap| gap["count"].as_u64())
        .expect("the snapshot carries the running dropped total");
    assert!(count >= 2, "the drop is still surfaced: {snapshot}");
}

/// The pre-drain loss finding: a committed drop recorded BEFORE the
/// server's drain task ever ran (startup contention) is not a silently
/// adopted baseline — the first pass surfaces it as a typed gap AND arms the
/// journal repair, which restores the exact finished state. Without that,
/// the dropped seed leaves every queued trial fact refused by the unseeded
/// projector and the run never finishes.
#[test]
fn pre_drain_committed_drops_are_surfaced_and_repaired() {
    let temp = tempfile::tempdir().expect("tempdir");
    let fixture = write_repair_run_dir(temp.path());
    let run_id = "run-repair-pre-drain";
    let clock = Arc::new(SystemWallClock::new());
    let projector = Projector::new(
        aiperf_eval::model::observe::identity::RunIdentity {
            run_id: run_id.to_owned(),
            deployment: None,
        },
        ObservationEpoch(0),
        live_capabilities(),
        clock,
    )
    .expect("the test run identity satisfies the bounds");
    let queue = Arc::new(BoundedObservationQueue::new());
    // The membership seed drops under a contended queue lock BEFORE the
    // server (and its drain) exists; the full lifecycle queues behind it.
    // The journal on disk is already complete.
    let held = queue.hold_queue_lock_for_probe();
    queue.emit(seed_draft(run_id, &fixture.trial, fixture.concurrency));
    drop(held);
    queue.emit(opened(run_id, 0));
    queue.emit(started(run_id, 1, &fixture.trial));
    queue.emit(finished(run_id, 2, &fixture.trial));
    queue.emit(closed(run_id, 3));
    assert_eq!(queue.committed_dropped_count(), 1);
    let (channel, receiver) = aiperf_eval::runs::scheduler::frame_channel::FrameChannel::new(
        aiperf_eval::runs::scheduler::frame_channel::FRAME_CHANNEL_CAPACITY,
    );
    let server = EvalWebServer::for_live_run(
        WebBind::default(),
        run_id.to_owned(),
        Arc::new(tokio::sync::Mutex::new(projector)),
        queue.clone(),
        receiver,
        &channel,
        Some(LiveRepairSource {
            run_dir: &fixture.dir,
            plan_digest: &fixture.plan_digest,
        }),
    )
    .expect("the server binds on loopback");
    let port = port_of(&server);

    // The journal (complete before the server started) repairs the dropped
    // seed and every fact the unseeded projector refused ahead of it.
    let snapshot = poll_snapshot(port, run_id, |snapshot| {
        snapshot["execution"]["status"] == "finished"
    });
    assert_eq!(snapshot["aggregates"]["requested_repetitions"], 1);
    assert_eq!(snapshot["aggregates"]["finished_repetitions"], 1);
    assert_eq!(snapshot["journal"]["seq"], 3);
    // ...and the pre-drain drop is delivered as a typed gap, never silently
    // baselined away.
    let count = snapshot["gaps"]
        .as_array()
        .expect("gap notices")
        .iter()
        .find(|gap| gap["kind"] == "observation_dropped")
        .and_then(|gap| gap["count"].as_u64())
        .expect("the snapshot carries the running dropped total");
    assert!(count >= 1, "the pre-drain drop is surfaced: {snapshot}");
}

/// The repair-interleaving finding: a committed terminal journaled
/// AFTER the repair read's cutoff but QUEUED before the replayed seed stamps
/// sorts ahead of the seed, and the unseeded projector refuses it. The
/// refusal itself must arm another repair read — the record is durable in
/// the journal ahead of its emission, so the throttled re-read replays it
/// under the restored seed. The probe defers the terminal's journal append
/// until the first repair read has provably run (the seeded, still-running
/// intermediate state), so the first replay cannot contain the terminal:
/// the run reaching the finished state afterwards is the re-armed re-read's
/// work, and only it.
#[test]
fn a_terminal_racing_the_repair_seed_is_recovered_by_the_refusal_rearm() {
    let temp = tempfile::tempdir().expect("tempdir");
    // The journal prefix carries only the open and the start; the writer
    // stays alive so the terminal lands after the first repair read.
    let (fixture, mut journal) =
        begin_repair_run_dir(temp.path(), "suite-repair-race", &"1".repeat(64));
    let run_id = "run-repair-race";
    let clock = Arc::new(SystemWallClock::new());
    let projector = Projector::new(
        aiperf_eval::model::observe::identity::RunIdentity {
            run_id: run_id.to_owned(),
            deployment: None,
        },
        ObservationEpoch(0),
        live_capabilities(),
        clock,
    )
    .expect("the test run identity satisfies the bounds");
    let queue = Arc::new(BoundedObservationQueue::new());
    // The membership seed drops under a contended queue lock; the open, the
    // start, AND the terminal observation queue behind it — the terminal's
    // journal record is NOT written yet, so the first repair read cannot
    // carry it.
    let held = queue.hold_queue_lock_for_probe();
    queue.emit(seed_draft(run_id, &fixture.trial, fixture.concurrency));
    drop(held);
    queue.emit(opened(run_id, 0));
    queue.emit(started(run_id, 1, &fixture.trial));
    queue.emit(finished(run_id, 2, &fixture.trial));
    assert_eq!(queue.committed_dropped_count(), 1);
    let (channel, receiver) = aiperf_eval::runs::scheduler::frame_channel::FrameChannel::new(
        aiperf_eval::runs::scheduler::frame_channel::FRAME_CHANNEL_CAPACITY,
    );
    let server = EvalWebServer::for_live_run(
        WebBind::default(),
        run_id.to_owned(),
        Arc::new(tokio::sync::Mutex::new(projector)),
        queue.clone(),
        receiver,
        &channel,
        Some(LiveRepairSource {
            run_dir: &fixture.dir,
            plan_digest: &fixture.plan_digest,
        }),
    )
    .expect("the server binds on loopback");
    let port = port_of(&server);

    // The first repair read (armed by the pre-existing committed drop)
    // replays only the open and the start: the projector seeds and the
    // trial activates. The queued terminal sorted ahead of the replayed
    // seed and was refused — the first read's cutoff preceded its journal
    // record, so no backlog carried it.
    let snapshot = poll_snapshot(port, run_id, |snapshot| {
        snapshot["aggregates"]["active_trials"].as_u64() == Some(1)
    });
    assert_eq!(snapshot["aggregates"]["requested_repetitions"], 1);
    assert_eq!(
        snapshot["aggregates"]["finished_repetitions"], 0,
        "the terminal was refused ahead of the seed: the first repair read preceded its journal record"
    );
    assert_eq!(snapshot["journal"]["seq"], 1);

    // The terminal's journal record lands now — durable well before the
    // throttled re-read the refusal armed (the read interval dwarfs the
    // poll cadence) — and the close follows.
    finish_repair_journal(&mut journal, &fixture.trial);
    drop(journal);

    // The re-armed repair read replays the full record set: the refused
    // terminal is restored under the seed and the run closes finished.
    let snapshot = poll_snapshot(port, run_id, |snapshot| {
        snapshot["execution"]["status"] == "finished"
    });
    assert_eq!(snapshot["aggregates"]["finished_repetitions"], 1);
    assert_eq!(snapshot["aggregates"]["scored"], 1);
    assert_eq!(snapshot["journal"]["seq"], 3);
}

/// The repair-identity finding: the repair source binds the admitted
/// plan digest captured at construction. A replaced run directory — matching
/// trial keys under a DIFFERENT plan identity, internally consistent so only
/// the binding catches it — refuses repair (typed, logged, gap-marked): no
/// foreign record is imported under the admitted run id, and the committed
/// loss stays a typed gap.
#[test]
fn a_replaced_journal_directory_refuses_repair() {
    let temp = tempfile::tempdir().expect("tempdir");
    // The admitted run: plan A and its journal prefix.
    let (fixture, journal) =
        begin_repair_run_dir(temp.path(), "suite-repair-admitted", &"1".repeat(64));
    drop(journal);
    // The replacement: the SAME trial keys under a different plan identity,
    // its journal complete through the close — self-consistent, so a bare
    // plan/journal consistency check passes it.
    let (foreign, mut foreign_journal) =
        begin_repair_run_dir(temp.path(), "suite-repair-foreign", &"9".repeat(64));
    finish_repair_journal(&mut foreign_journal, &foreign.trial);
    drop(foreign_journal);
    assert_ne!(
        fixture.plan_digest, foreign.plan_digest,
        "the replacement carries a different plan identity"
    );
    std::fs::copy(foreign.dir.join("plan.json"), fixture.dir.join("plan.json"))
        .expect("swap the plan");
    std::fs::copy(
        foreign.dir.join("journal.jsonl"),
        fixture.dir.join("journal.jsonl"),
    )
    .expect("swap the journal");

    let run_id = "run-repair-foreign-dir";
    let clock = Arc::new(SystemWallClock::new());
    let projector = Projector::new(
        aiperf_eval::model::observe::identity::RunIdentity {
            run_id: run_id.to_owned(),
            deployment: None,
        },
        ObservationEpoch(0),
        live_capabilities(),
        clock,
    )
    .expect("the test run identity satisfies the bounds");
    let queue = Arc::new(BoundedObservationQueue::new());
    // The admitted run's seed drops pre-drain; its open and start queue.
    let held = queue.hold_queue_lock_for_probe();
    queue.emit(seed_draft(run_id, &fixture.trial, fixture.concurrency));
    drop(held);
    queue.emit(opened(run_id, 0));
    queue.emit(started(run_id, 1, &fixture.trial));
    assert_eq!(queue.committed_dropped_count(), 1);
    let (channel, receiver) = aiperf_eval::runs::scheduler::frame_channel::FrameChannel::new(
        aiperf_eval::runs::scheduler::frame_channel::FRAME_CHANNEL_CAPACITY,
    );
    let server = EvalWebServer::for_live_run(
        WebBind::default(),
        run_id.to_owned(),
        Arc::new(tokio::sync::Mutex::new(projector)),
        queue.clone(),
        receiver,
        &channel,
        Some(LiveRepairSource {
            run_dir: &fixture.dir,
            plan_digest: &fixture.plan_digest,
        }),
    )
    .expect("the server binds on loopback");
    let port = port_of(&server);

    // The repair read refuses the replaced directory and the refusal is
    // gap-marked; nothing foreign is imported under the admitted run id.
    let snapshot = poll_snapshot(port, run_id, |snapshot| {
        snapshot["gaps"]
            .as_array()
            .is_some_and(|gaps| gaps.iter().any(|gap| gap["kind"] == "coverage_degraded"))
    });
    assert_eq!(
        snapshot["aggregates"]["requested_repetitions"], 0,
        "no foreign membership is imported: {snapshot}"
    );
    assert_eq!(
        snapshot["aggregates"]["finished_repetitions"], 0,
        "no foreign terminal is imported: {snapshot}"
    );
    assert_eq!(snapshot["execution"]["status"], "preparing");
    // ...and the original committed loss stays honestly surfaced.
    let count = snapshot["gaps"]
        .as_array()
        .expect("gap notices")
        .iter()
        .find(|gap| gap["kind"] == "observation_dropped")
        .and_then(|gap| gap["count"].as_u64())
        .expect("the snapshot carries the running dropped total");
    assert!(count >= 1, "the loss stays a typed gap: {snapshot}");
}

/// A membership seed whose event frame exceeds the 64 KiB event-frame bound
/// (the frame is dropped; the projection still applies the seed).
fn oversized_seed_draft(run_id: &str, trial_count: usize) -> EnvelopeDraft {
    let trials = (0..trial_count)
        .map(|index| repetition(&format!("task-{index:05}")))
        .collect::<Vec<_>>();
    let draft = EnvelopeDraft {
        run_id: run_id.to_owned(),
        observation_epoch: ObservationEpoch(0),
        entity_id: EntityId::Run,
        entity_revision: EntityRevision(0),
        authority: Authority::CommittedLifecycle,
        observed_at_ns: 0,
        producer: None,
        journal: None,
        payload: ObservationPayload::MembershipSeeded {
            repetitions: trials,
            concurrency: 4,
        },
    };
    // `encode()` enforces the event-frame bound, so size the raw JSON.
    let probe = draft.clone().into_envelope(StreamSequence(0));
    let encoded = serde_json::to_string(&probe).expect("the seed serializes");
    assert!(
        encoded.len() > aiperf_eval::model::observe::bounds::MAX_EVENT_FRAME_BYTES,
        "the fixture's seed frame must exceed the event-frame bound"
    );
    draft
}

/// The over-bound membership finding, live delivery: a committed
/// membership seed whose event frame exceeds the 64 KiB bound is APPLIED
/// (the projection holds it) but can never be framed to a connected
/// subscriber — and a subscriber connected BEFORE the seed holds an empty,
/// cursor-less view the bare gap_notice never repairs (the client resyncs
/// only on resync_required). The serving edge must force every subscriber
/// to resync, so the refetched snapshot carries the seeded rows and paging
/// cursor under the snapshot's own paged bound.
#[test]
fn an_overbound_committed_membership_forces_a_resync() {
    let (server, queue) = live_server("run-overbound-seed");
    let port = port_of(&server);
    let run_id = "run-overbound-seed";

    // The early-connected subscriber bridges from the unseeded boundary: no
    // rows, no cursor.
    let snapshot = poll_snapshot(port, run_id, |snapshot| {
        snapshot["snapshot_revision"].as_u64().is_some()
    });
    assert_eq!(snapshot["aggregates"]["requested_repetitions"], 0);
    let revision = snapshot["snapshot_revision"].as_u64().expect("a revision");
    let (mut socket, handshake) = ws_connect(
        port,
        &format!("/api/v1/eval-observe/runs/{run_id}/ws?epoch=0&revision={revision}"),
        Some(&format!("http://127.0.0.1:{port}")),
    );
    assert_eq!(handshake.status, 101, "{handshake:?}");

    // The over-bound seed applies; its frame is dropped.
    queue.emit(oversized_seed_draft(run_id, 2000));

    // The typed loss precedes the forced resync.
    let frames = ws_read_until(&mut socket, Duration::from_secs(10), "\"resync_required\"");
    let gap_index = frames
        .iter()
        .position(|frame| frame["frame"] == "gap_notice")
        .expect("the typed loss frame: {frames:?}");
    let resync_index = frames
        .iter()
        .position(|frame| frame["frame"] == "resync_required")
        .expect("the forced resync frame: {frames:?}");
    assert!(
        gap_index < resync_index,
        "the loss is visible before the resync: {frames:?}"
    );
    ws_send_frame(&mut socket, 0x8, &[]);

    // The resync's refetched snapshot carries the seeded rows and cursor.
    let snapshot = poll_snapshot(port, run_id, |snapshot| {
        snapshot["aggregates"]["requested_repetitions"].as_u64() == Some(2000)
    });
    assert!(
        !snapshot["repetitions"]
            .as_array()
            .expect("trial rows")
            .is_empty(),
        "the refetched snapshot carries the seeded rows: {snapshot}"
    );
    assert!(
        snapshot["next_cursor"].as_str().is_some(),
        "paging reaches every seeded row past the first page: {snapshot}"
    );
}

/// The over-bound membership finding, snapshot→delta bridge: a
/// subscriber that fetched its snapshot BEFORE an over-bound membership seed
/// applied bridges from a cursor whose replay contains the seed — skipping
/// the over-bound frame would silently deliver a membership-less stream.
/// The bridge must answer resync_required (and close) instead; the
/// refetched snapshot carries the seeded rows.
#[test]
fn an_overbound_committed_envelope_in_the_bridge_forces_resync() {
    let (server, queue) = live_server("run-overbound-bridge");
    let port = port_of(&server);
    let run_id = "run-overbound-bridge";

    // The pre-seed snapshot boundary.
    let snapshot = poll_snapshot(port, run_id, |snapshot| {
        snapshot["snapshot_revision"].as_u64().is_some()
    });
    let revision = snapshot["snapshot_revision"].as_u64().expect("a revision");

    // The oversized seed applies AFTER the snapshot fetch.
    queue.emit(oversized_seed_draft(run_id, 2000));
    let _ = poll_snapshot(port, run_id, |snapshot| {
        snapshot["aggregates"]["requested_repetitions"].as_u64() == Some(2000)
    });

    // Subscribing from the STALE pre-seed boundary replays the over-bound
    // membership through the bridge: resync_required, never a silent skip.
    let (mut socket, handshake) = ws_connect(
        port,
        &format!("/api/v1/eval-observe/runs/{run_id}/ws?epoch=0&revision={revision}"),
        Some(&format!("http://127.0.0.1:{port}")),
    );
    assert_eq!(handshake.status, 101, "{handshake:?}");
    let frames = ws_read_until(&mut socket, Duration::from_secs(10), "\"resync_required\"");
    assert!(
        frames
            .iter()
            .any(|frame| frame["frame"] == "resync_required"),
        "the bridge forces a resync: {frames:?}"
    );
    assert!(
        !frames
            .iter()
            .any(|frame| frame["frame"] == "event"
                && frame["envelope"]["kind"] == "membership_seeded"),
        "the over-bound membership is never partially delivered: {frames:?}"
    );
}

/// The repair-identity finding: a run directory REPLACED at the same
/// path with a byte-identical plan (same digest) but a different journal
/// passes the plan-digest binding — only the admitted root's (device, inode)
/// identity catches the swap. Repair must refuse closed and gap-marked,
/// exactly like a plan-identity replacement: nothing from the successor
/// directory is imported under the admitted run id.
#[test]
fn a_same_plan_directory_replacement_refuses_repair() {
    let temp = tempfile::tempdir().expect("tempdir");
    // The admitted run: plan + journal prefix (open, start), unresolved.
    let (fixture, journal) = begin_repair_run_dir(
        temp.path(),
        "suite-repair-admitted-same-plan",
        &"1".repeat(64),
    );
    drop(journal);
    // The successor directory: the SAME plan identity (identical salt), a
    // DIFFERENT journal — there the trial failed and the run closed.
    let (foreign, mut foreign_journal) = begin_repair_run_dir(
        temp.path(),
        "suite-repair-foreign-same-plan",
        &"1".repeat(64),
    );
    foreign_journal
        .append(EvalJournalEvent::TrialFinished {
            key: TrialKey {
                repetition: foreign.trial.clone(),
                trial_index: 0,
            },
            classification: TrialClassification::Scored {
                passed: false,
                authority: ScoreAuthority::AiperfVerified,
            },
            reward: Some(0.0),
            record: RunRelativePath::new("records/p/verify-0/verification.json")
                .expect("a valid run-relative record path"),
            trajectory_sha256: None,
            stop: None,
            frozen_patch: false,
            session_retire_errors: 0,
        })
        .expect("append the foreign terminal");
    foreign_journal
        .append(EvalJournalEvent::Closed { complete: true })
        .expect("append the foreign close");
    drop(foreign_journal);
    assert_eq!(
        fixture.plan_digest, foreign.plan_digest,
        "the plan identity is identical; only the journal differs"
    );

    let run_id = "run-repair-same-plan-swap";
    let clock = Arc::new(SystemWallClock::new());
    let projector = Projector::new(
        aiperf_eval::model::observe::identity::RunIdentity {
            run_id: run_id.to_owned(),
            deployment: None,
        },
        ObservationEpoch(0),
        live_capabilities(),
        clock,
    )
    .expect("the test run identity satisfies the bounds");
    let queue = Arc::new(BoundedObservationQueue::new());
    // The server admits the run directory FIRST (the repair source binds its
    // identity now); nothing has dropped yet, so no repair read can race the
    // swap below.
    let (channel, receiver) = aiperf_eval::runs::scheduler::frame_channel::FrameChannel::new(
        aiperf_eval::runs::scheduler::frame_channel::FRAME_CHANNEL_CAPACITY,
    );
    let server = EvalWebServer::for_live_run(
        WebBind::default(),
        run_id.to_owned(),
        Arc::new(tokio::sync::Mutex::new(projector)),
        queue.clone(),
        receiver,
        &channel,
        Some(LiveRepairSource {
            run_dir: &fixture.dir,
            plan_digest: &fixture.plan_digest,
        }),
    )
    .expect("the server binds on loopback");
    let port = port_of(&server);

    // The directory is replaced AFTER admission: the same path now names the
    // successor's directory entry (a different device/inode identity).
    let moved = temp.path().join("suite-repair-admitted-moved");
    std::fs::rename(&fixture.dir, &moved).expect("move the admitted directory aside");
    std::fs::rename(&foreign.dir, &fixture.dir).expect("swap the successor into the admitted path");

    // Only now does the admitted run's seed drop (under a contended queue
    // lock), arming the repair read; the open and start queue behind it.
    let held = queue.hold_queue_lock_for_probe();
    queue.emit(seed_draft(run_id, &fixture.trial, fixture.concurrency));
    drop(held);
    queue.emit(opened(run_id, 0));
    queue.emit(started(run_id, 1, &fixture.trial));
    assert_eq!(queue.committed_dropped_count(), 1);

    // The repair read refuses the swapped directory and the refusal is
    // gap-marked; nothing from the successor journal is imported under the
    // admitted run id.
    let snapshot = poll_snapshot(port, run_id, |snapshot| {
        snapshot["gaps"]
            .as_array()
            .is_some_and(|gaps| gaps.iter().any(|gap| gap["kind"] == "coverage_degraded"))
    });
    assert_eq!(
        snapshot["aggregates"]["requested_repetitions"], 0,
        "no foreign membership is imported: {snapshot}"
    );
    assert_eq!(
        snapshot["aggregates"]["finished_repetitions"], 0,
        "no foreign terminal is imported: {snapshot}"
    );
    assert_eq!(snapshot["execution"]["status"], "preparing");
    // ...and the original committed loss stays honestly surfaced.
    let count = snapshot["gaps"]
        .as_array()
        .expect("gap notices")
        .iter()
        .find(|gap| gap["kind"] == "observation_dropped")
        .and_then(|gap| gap["count"].as_u64())
        .expect("the snapshot carries the running dropped total");
    assert!(count >= 1, "the loss stays a typed gap: {snapshot}");
}

/// The fresh-run custody finding: a fresh `eval run --web` attaches
/// BEFORE the suite creates the run directory, so custody capture defers.
/// Were the bind deferred to the first REPAIR read, a create→replace with a
/// byte-identical plan landing between attach and the first loss would
/// capture the SUCCESSOR directory at repair time and admit it — the
/// plan-digest check cannot tell the identical plan apart. The bind happens
/// at the producer edge's first committed emission (the drain's
/// first sight of a committed journal record is the retry edge — the suite
/// created the root by then): the later replacement fails the
/// (device, inode) re-verification and repair refuses closed.
#[test]
fn a_fresh_run_replaced_before_the_first_loss_refuses_repair() {
    let temp = tempfile::tempdir().expect("tempdir");
    // Learn the admitted plan identity from a scratch build with the same
    // salt (the server binds the digest before the suite's directory
    // exists); the scratch directory itself is discarded.
    let (scratch, scratch_journal) =
        begin_repair_run_dir(temp.path(), "suite-fresh-scratch", &"1".repeat(64));
    drop(scratch_journal);
    let plan_digest = scratch.plan_digest.clone();
    std::fs::remove_dir_all(&scratch.dir).expect("discard the scratch fixture");
    let admitted = temp.path().join("suite-fresh-admitted");
    assert!(
        !admitted.exists(),
        "the admitted root does not exist at attach"
    );

    let run_id = "run-repair-fresh-replaced";
    let clock = Arc::new(SystemWallClock::new());
    let projector = Projector::new(
        aiperf_eval::model::observe::identity::RunIdentity {
            run_id: run_id.to_owned(),
            deployment: None,
        },
        ObservationEpoch(0),
        live_capabilities(),
        clock,
    )
    .expect("the test run identity satisfies the bounds");
    let queue = Arc::new(BoundedObservationQueue::new());
    let (channel, receiver) = aiperf_eval::runs::scheduler::frame_channel::FrameChannel::new(
        aiperf_eval::runs::scheduler::frame_channel::FRAME_CHANNEL_CAPACITY,
    );
    let server = EvalWebServer::for_live_run(
        WebBind::default(),
        run_id.to_owned(),
        Arc::new(tokio::sync::Mutex::new(projector)),
        queue.clone(),
        receiver,
        &channel,
        Some(LiveRepairSource {
            run_dir: &admitted,
            plan_digest: &plan_digest,
        }),
    )
    .expect("the server binds on loopback");
    let port = port_of(&server);

    // The suite creates the admitted root and its journal prefix, and the
    // first committed records flow: the producer-edge hook binds custody of
    // THIS directory at the first emission (a snapshot showing the
    // applied start additionally proves a drain pass ran).
    let (fixture, journal) =
        begin_repair_run_dir(temp.path(), "suite-fresh-admitted", &"1".repeat(64));
    assert_eq!(
        fixture.plan_digest, plan_digest,
        "the same salt binds the same plan identity"
    );
    drop(journal);
    queue.emit(seed_draft(run_id, &fixture.trial, fixture.concurrency));
    queue.emit(opened(run_id, 0));
    queue.emit(started(run_id, 1, &fixture.trial));
    let _ = poll_snapshot(port, run_id, |snapshot| {
        snapshot["aggregates"]["active_trials"].as_u64() == Some(1)
    });

    // The successor: the SAME plan identity over a DIFFERENT journal (the
    // trial finished there and the run closed) — swapped into the admitted
    // path before the first loss.
    let (foreign, mut foreign_journal) =
        begin_repair_run_dir(temp.path(), "suite-fresh-successor", &"1".repeat(64));
    finish_repair_journal(&mut foreign_journal, &foreign.trial);
    drop(foreign_journal);
    let moved = temp.path().join("suite-fresh-admitted-moved");
    std::fs::rename(&admitted, &moved).expect("move the admitted directory aside");
    std::fs::rename(&foreign.dir, &admitted).expect("swap the successor into the admitted path");

    // Only now the first loss: the terminal and the close drop under a
    // contended queue lock, arming the repair read.
    let held = queue.hold_queue_lock_for_probe();
    queue.emit(finished(run_id, 2, &fixture.trial));
    queue.emit(closed(run_id, 3));
    drop(held);
    assert_eq!(queue.committed_dropped_count(), 2);

    // Custody was bound to the ORIGINAL at the first committed record: the
    // (device, inode) re-verification fails the swapped path, repair
    // refuses closed and gap-marks the refusal, and nothing from the
    // successor journal is imported under the admitted run id.
    let snapshot = poll_snapshot(port, run_id, |snapshot| {
        snapshot["gaps"]
            .as_array()
            .is_some_and(|gaps| gaps.iter().any(|gap| gap["kind"] == "coverage_degraded"))
    });
    assert_eq!(
        snapshot["aggregates"]["finished_repetitions"], 0,
        "no successor terminal is imported: {snapshot}"
    );
    assert_eq!(
        snapshot["journal"]["seq"], 1,
        "the journal high-water never adopts the successor's records: {snapshot}"
    );
    assert_eq!(snapshot["execution"]["status"], "running");
    // ...and the original committed loss stays honestly surfaced.
    let count = snapshot["gaps"]
        .as_array()
        .expect("gap notices")
        .iter()
        .find(|gap| gap["kind"] == "observation_dropped")
        .and_then(|gap| gap["count"].as_u64())
        .expect("the snapshot carries the running dropped total");
    assert!(count >= 2, "the loss stays a typed gap: {snapshot}");
}

/// The fresh-run custody finding, end to end: the admitted root is
/// replaced with a same-plan successor between the first committed records'
/// emission and any drain application of them, and a LATER committed loss
/// arms a repair read after the swap. Custody bound at the producer edge's
/// first emission pins the ORIGINAL root, so the post-swap repair read
/// fails the (device, inode) re-verification, refuses closed (gap-marked),
/// and imports nothing from the successor's journal. The deterministic probe
/// of the bind's TIMING (first emission, no drain pass involved) is the
/// web.rs unit test
/// `the_first_committed_emission_binds_custody_before_any_drain_pass`: a
/// black-box pass through the drain cannot serialize the swap against the
/// drain's lock-free drop-counter sight, so this test locks the end-to-end
/// refusal property the bind ordering guarantees.
#[test]
fn a_fresh_run_replaced_before_any_drain_pass_binds_at_the_producer_edge() {
    let temp = tempfile::tempdir().expect("tempdir");
    // Learn the admitted plan identity from a scratch build with the same
    // salt; the scratch directory itself is discarded.
    let (scratch, scratch_journal) =
        begin_repair_run_dir(temp.path(), "suite-edge-scratch", &"1".repeat(64));
    drop(scratch_journal);
    let plan_digest = scratch.plan_digest.clone();
    std::fs::remove_dir_all(&scratch.dir).expect("discard the scratch fixture");
    let admitted = temp.path().join("suite-edge-admitted");
    assert!(
        !admitted.exists(),
        "the admitted root does not exist at attach"
    );

    let run_id = "run-repair-edge-replaced";
    let clock = Arc::new(SystemWallClock::new());
    let projector = Projector::new(
        aiperf_eval::model::observe::identity::RunIdentity {
            run_id: run_id.to_owned(),
            deployment: None,
        },
        ObservationEpoch(0),
        live_capabilities(),
        clock,
    )
    .expect("the test run identity satisfies the bounds");
    let queue = Arc::new(BoundedObservationQueue::new());
    let (channel, receiver) = aiperf_eval::runs::scheduler::frame_channel::FrameChannel::new(
        aiperf_eval::runs::scheduler::frame_channel::FRAME_CHANNEL_CAPACITY,
    );
    let channel = Arc::new(channel);
    let server = EvalWebServer::for_live_run(
        WebBind::default(),
        run_id.to_owned(),
        Arc::new(tokio::sync::Mutex::new(projector)),
        queue.clone(),
        receiver,
        &channel,
        Some(LiveRepairSource {
            run_dir: &admitted,
            plan_digest: &plan_digest,
        }),
    )
    .expect("the server binds on loopback");
    let port = port_of(&server);

    // The suite creates the admitted root and commits its first records —
    // through the REAL frame producer, under a CONTENDED projection-queue
    // lock so the drain's wire pump turns every reduced draft into a counted
    // drop: the producer-edge hook (registered on the frame channel by
    // `for_live_run`) binds custody of THIS directory synchronously on the
    // emission path, before any replacement can interpose — never in the
    // async drain, whose later bind would capture the SUCCESSOR below. (A
    // drain pass may run the armed repair read before the swap — reading the
    // ORIGINAL journal is legitimate: those ARE the admitted run's own
    // records.)
    let (fixture, journal) =
        begin_repair_run_dir(temp.path(), "suite-edge-admitted", &"1".repeat(64));
    assert_eq!(
        fixture.plan_digest, plan_digest,
        "the same salt binds the same plan identity"
    );
    drop(journal);
    let producer = aiperf_eval::runs::scheduler::observe_v2::EvalRunEventProducer::new(
        channel.clone(),
        run_id.to_owned(),
        None,
    );
    let trial_key = TrialKey {
        repetition: fixture.trial.clone(),
        trial_index: 0,
    };
    // The committed prefix the fixture journal holds: the open (seq 0) and
    // the first trial's start (seq 1).
    let prefix = vec![
        aiperf_eval::runs::journal::EvalJournalRecord {
            seq: 0,
            at_ns: 0,
            event: EvalJournalEvent::Opened {
                schema: JOURNAL_SCHEMA.into(),
                generation: 0,
                plan_digest: fixture.plan_digest.clone(),
                comparability_key: "7".repeat(64),
                aiperf: "fixture".into(),
            },
        },
        aiperf_eval::runs::journal::EvalJournalRecord {
            seq: 1,
            at_ns: 0,
            event: EvalJournalEvent::TrialStarted {
                key: trial_key.clone(),
                verify_only: false,
            },
        },
    ];
    let held = queue.hold_queue_lock_for_probe();
    aiperf_eval::runs::scheduler::progress::EvalRunProgress::replay(
        &producer,
        &fixture.trials,
        fixture.concurrency as usize,
        &[],
        &prefix,
    );
    // The pump delivers the seed, the open and the start into the held queue
    // as counted committed drops.
    await_wire_pump_drops(&queue, 3);
    drop(held);

    // The successor: the SAME plan identity over a DIFFERENT journal (the
    // trial finished there and the run closed) — swapped into the admitted
    // path before its records were ever applied.
    let (foreign, mut foreign_journal) =
        begin_repair_run_dir(temp.path(), "suite-edge-successor", &"1".repeat(64));
    finish_repair_journal(&mut foreign_journal, &foreign.trial);
    drop(foreign_journal);
    let moved = temp.path().join("suite-edge-admitted-moved");
    std::fs::rename(&admitted, &moved).expect("move the admitted directory aside");
    std::fs::rename(&foreign.dir, &admitted).expect("swap the successor into the admitted path");

    // A later loss (the terminal and the close, dropped under contention)
    // arms a repair read AFTER the swap: custody pins the original root, so
    // the (device, inode) re-verification fails the swapped path and repair
    // refuses closed — gap-marked — importing nothing from the successor.
    let terminal = EvalJournalEvent::TrialFinished {
        key: trial_key.clone(),
        classification: TrialClassification::Scored {
            passed: true,
            authority: ScoreAuthority::AiperfVerified,
        },
        reward: Some(1.0),
        record: RunRelativePath::new("records/p/verify-0/verification.json")
            .expect("a valid run-relative record path"),
        trajectory_sha256: None,
        stop: None,
        frozen_patch: false,
        session_retire_errors: 0,
    };
    let held = queue.hold_queue_lock_for_probe();
    aiperf_eval::runs::scheduler::progress::EvalRunProgress::appended(&producer, 2, terminal);
    aiperf_eval::runs::scheduler::progress::EvalRunProgress::appended(
        &producer,
        3,
        EvalJournalEvent::Closed { complete: true },
    );
    await_wire_pump_drops(&queue, 5);
    drop(held);
    assert_eq!(queue.committed_dropped_count(), 5);
    let snapshot = poll_snapshot(port, run_id, |snapshot| {
        snapshot["gaps"]
            .as_array()
            .is_some_and(|gaps| gaps.iter().any(|gap| gap["kind"] == "coverage_degraded"))
    });
    assert_eq!(
        snapshot["aggregates"]["finished_repetitions"], 0,
        "no successor terminal is imported: {snapshot}"
    );
    assert!(
        snapshot["journal"]["seq"].as_u64().unwrap_or(0) <= 1,
        "the journal high-water never adopts the successor's records: {snapshot}"
    );
    // ...and the original committed loss stays honestly surfaced.
    let count = snapshot["gaps"]
        .as_array()
        .expect("gap notices")
        .iter()
        .find(|gap| gap["kind"] == "observation_dropped")
        .and_then(|gap| gap["count"].as_u64())
        .expect("the snapshot carries the running dropped total");
    assert!(count >= 5, "the loss stays a typed gap: {snapshot}");
}

/// The custody-listing finding: the repair/follow re-read must
/// enumerate journal generations BENEATH the held custody descriptor, never
/// through the admitted path — a replacement slipping past the custody
/// re-verification could otherwise supply a shorter generation listing and
/// end a follow read early. The descriptor-relative probe sees exactly the
/// admitted root's contiguous canonical generations, and completeness is
/// still enforced across them.
#[cfg(unix)]
#[test]
fn the_custody_re_read_enumerates_generations_beneath_the_held_descriptor() {
    let temp = tempfile::tempdir().expect("tempdir");
    // Generation 0 completes (opened, started, finished, closed); the plan
    // digest is the identity every generation binds.
    let (fixture, mut journal) =
        begin_repair_run_dir(temp.path(), "suite-generations", &"1".repeat(64));
    finish_repair_journal(&mut journal, &fixture.trial);
    drop(journal);
    // Generation 1 opens under the same plan identity and stays unclosed.
    let generation_one = EvalJournal::create(
        &fixture.dir.join("journal.1.jsonl"),
        std::rc::Rc::new(aiperf_core::clock::SimClock::new()),
        EvalJournalEvent::Opened {
            schema: JOURNAL_SCHEMA.into(),
            generation: 1,
            plan_digest: fixture.plan_digest.clone(),
            comparability_key: "7".repeat(64),
            aiperf: "fixture".into(),
        },
    )
    .expect("create the second generation");
    drop(generation_one);
    // An unrelated file alongside the journals never enters the listing.
    std::fs::write(fixture.dir.join("notes.txt"), b"not a journal").expect("write a stray file");

    let custody = aiperf_core::fsio::artifact_file::open_directory_no_follow(&fixture.dir)
        .expect("open the run directory custody");
    let snapshot = aiperf_eval::runs::scheduler::progress::read_report_snapshot_beneath(&custody)
        .expect("the beneath read succeeds");
    assert_eq!(
        snapshot.generations.len(),
        2,
        "both generations enumerate beneath the held descriptor"
    );
    assert_eq!(snapshot.generations[0].len(), 4);
    assert_eq!(snapshot.generations[1].len(), 1);
    assert!(matches!(
        snapshot.generations[1][0].event,
        EvalJournalEvent::Opened { generation: 1, .. }
    ));
    assert_eq!(snapshot.prefixes.len(), 2);

    // Completeness is still enforced across the probed set: an unclosed
    // earlier generation with a successor file refuses the read.
    let (incomplete, incomplete_journal) =
        begin_repair_run_dir(temp.path(), "suite-generations-incomplete", &"2".repeat(64));
    drop(incomplete_journal);
    let successor = EvalJournal::create(
        &incomplete.dir.join("journal.1.jsonl"),
        std::rc::Rc::new(aiperf_core::clock::SimClock::new()),
        EvalJournalEvent::Opened {
            schema: JOURNAL_SCHEMA.into(),
            generation: 1,
            plan_digest: incomplete.plan_digest.clone(),
            comparability_key: "7".repeat(64),
            aiperf: "fixture".into(),
        },
    )
    .expect("create the successor generation");
    drop(successor);
    let custody = aiperf_core::fsio::artifact_file::open_directory_no_follow(&incomplete.dir)
        .expect("open the incomplete run directory custody");
    assert!(
        aiperf_eval::runs::scheduler::progress::read_report_snapshot_beneath(&custody).is_err(),
        "an unclosed non-final generation refuses the read"
    );
}

/// The custody-listing finding: the descriptor-relative generation
/// listing must preserve the path reader's missing-generation detection — a
/// GAP in the canonical sequence (a closed `journal.jsonl`, a MISSING
/// `journal.1.jsonl`, a retained `journal.2.jsonl`) is a typed integrity
/// refusal, never a silent truncation to the closed prefix that a follow
/// read would present as the run's end and stop on.
#[cfg(unix)]
#[test]
fn the_custody_re_read_refuses_a_gap_in_the_canonical_generations() {
    let temp = tempfile::tempdir().expect("tempdir");
    // Generations 0 and 1 durably closed beneath generation 2's open tail:
    // a valid, contiguous journal history.
    let (fixture, mut journal) = begin_repair_run_dir(temp.path(), "suite-gap", &"1".repeat(64));
    finish_repair_journal(&mut journal, &fixture.trial);
    drop(journal);
    create_repair_generation(&fixture.dir, 1, &fixture.plan_digest, true);
    create_repair_generation(&fixture.dir, 2, &fixture.plan_digest, false);
    let custody = aiperf_core::fsio::artifact_file::open_directory_no_follow(&fixture.dir)
        .expect("open the run directory custody");
    assert!(
        aiperf_eval::runs::scheduler::progress::read_report_snapshot_beneath(&custody).is_ok(),
        "the contiguous listing reads"
    );
    drop(custody);

    // The gap: generation 1 removed while generation 2 is retained. Both
    // readers refuse — the beneath read must never truncate to generation 0.
    std::fs::remove_file(fixture.dir.join("journal.1.jsonl")).expect("remove generation 1");
    let custody = aiperf_core::fsio::artifact_file::open_directory_no_follow(&fixture.dir)
        .expect("open the run directory custody");
    assert!(
        aiperf_eval::runs::scheduler::progress::read_report_snapshot_beneath(&custody).is_err(),
        "a gap in the canonical sequence refuses the read"
    );
    assert!(
        aiperf_eval::runs::scheduler::journal_paths(&fixture.dir).is_err(),
        "the path reader shares the missing-generation refusal"
    );
}

/// The follow finding paired with the gap refusal: while the gap
/// persists, every follow read is a typed refusal — the viewer NEVER
/// presents the truncated closed prefix as finished and never stops
/// polling — and once the missing generation is restored the retained
/// tail's durable close is observed and the run presents finished.
#[test]
fn a_retained_follow_survives_a_gap_in_the_canonical_generations() {
    let temp = tempfile::tempdir().expect("tempdir");
    // Generations 0 and 1 durably closed beneath generation 2's open tail:
    // unresolved, so the viewer follows.
    let (fixture, mut journal) =
        begin_repair_run_dir(temp.path(), "suite-follow-gap", &"1".repeat(64));
    finish_repair_journal(&mut journal, &fixture.trial);
    drop(journal);
    create_repair_generation(&fixture.dir, 1, &fixture.plan_digest, true);
    create_repair_generation(&fixture.dir, 2, &fixture.plan_digest, false);
    let run_id = fixture.plan_digest.clone();
    let server = EvalWebServer::for_retained_run(WebBind::default(), &fixture.dir)
        .expect("the retained run serves");
    let port = port_of(&server);
    let snapshot = poll_snapshot(port, &run_id, |snapshot| {
        snapshot["journal"]["generation"].as_u64() == Some(2)
    });
    assert_eq!(snapshot["execution"]["status"], "unresolved");

    // The gap: generation 1 removed while generation 2 is retained. Several
    // follow poll intervals pass (the cadence is 2 s); the run must stay
    // unresolved — the truncated closed prefix is never presented as the
    // run's end.
    std::fs::remove_file(fixture.dir.join("journal.1.jsonl")).expect("remove generation 1");
    std::thread::sleep(Duration::from_secs(5));
    let snapshot = poll_snapshot(port, &run_id, |_| true);
    assert_eq!(
        snapshot["execution"]["status"], "unresolved",
        "the gap never presents the truncated closed prefix as finished: {snapshot}"
    );

    // The gap heals (the missing generation is restored) and the retained
    // tail closes: the follow never stopped, so the close is observed and
    // the run presents finished.
    create_repair_generation(&fixture.dir, 1, &fixture.plan_digest, true);
    let (mut tail, _records) = EvalJournal::reopen(
        &fixture.dir.join("journal.2.jsonl"),
        std::rc::Rc::new(aiperf_core::clock::SimClock::new()),
    )
    .expect("reopen the retained tail generation");
    tail.append(EvalJournalEvent::Closed { complete: true })
        .expect("close the retained tail generation");
    drop(tail);
    let snapshot = poll_snapshot(port, &run_id, |snapshot| {
        snapshot["execution"]["status"] == "finished"
    });
    assert_eq!(snapshot["latest_generation_complete"], true);
}

/// Retained follow (`eval view` follows committed
/// progress when available): a retained run whose journal lacks a durable
/// close is unresolved, not finished — and the viewer must keep following the
/// journal tail through the same identity-bound, journal-ordered repair
/// machinery, so a terminal appended after the viewer started advances the
/// served snapshot and the durable close then presents the run finished. A
/// durably closed run stays fully static.
#[test]
fn a_retained_open_run_follows_new_committed_progress() {
    let temp = tempfile::tempdir().expect("tempdir");
    // Open + start only: no durable close — the retained run is unresolved.
    let (fixture, mut journal) =
        begin_repair_run_dir(temp.path(), "suite-retained-follow", &"1".repeat(64));
    let run_id = fixture.plan_digest.clone();
    let server = EvalWebServer::for_retained_run(WebBind::default(), &fixture.dir)
        .expect("the retained run serves");
    let port = port_of(&server);

    // Initially unresolved with one active trial.
    let snapshot = poll_snapshot(port, &run_id, |snapshot| {
        snapshot["aggregates"]["active_trials"].as_u64() == Some(1)
    });
    assert_eq!(snapshot["execution"]["status"], "unresolved");
    assert_eq!(snapshot["aggregates"]["finished_repetitions"], 0);

    // A terminal appended after the viewer started: the follow read applies
    // it and the snapshot advances, still unresolved without a close.
    journal
        .append(EvalJournalEvent::TrialFinished {
            key: TrialKey {
                repetition: fixture.trial.clone(),
                trial_index: 0,
            },
            classification: TrialClassification::Scored {
                passed: true,
                authority: ScoreAuthority::AiperfVerified,
            },
            reward: Some(1.0),
            record: RunRelativePath::new("records/p/verify-0/verification.json")
                .expect("a valid run-relative record path"),
            trajectory_sha256: None,
            stop: None,
            frozen_patch: false,
            session_retire_errors: 0,
        })
        .expect("append the terminal");
    let snapshot = poll_snapshot(port, &run_id, |snapshot| {
        snapshot["aggregates"]["finished_repetitions"].as_u64() == Some(1)
    });
    assert_eq!(
        snapshot["execution"]["status"], "unresolved",
        "no durable close yet: {snapshot}"
    );

    // The durable close ends the follow: the run presents finished.
    journal
        .append(EvalJournalEvent::Closed { complete: true })
        .expect("append the close");
    drop(journal);
    let snapshot = poll_snapshot(port, &run_id, |snapshot| {
        snapshot["execution"]["status"] == "finished"
    });
    assert_eq!(snapshot["aggregates"]["finished_repetitions"], 1);
    assert_eq!(snapshot["latest_generation_complete"], true);
}

/// The fresh-run finding: `eval run --web` attaches the observation
/// server BEFORE the suite creates the run directory (the suite's exclusive
/// creation rejects a precreated one), so the repair source must bind LAZILY
/// — attach captures nothing, and the admitted directory's identity
/// (plan digest + descriptor custody) is captured once the journal exists,
/// at the drain's first sight of a committed journal record (the
/// repair read's own capture is only the final fallback). Before that,
/// repair is impossible but also unnecessary: no journal means no committed
/// loss to repair. After the bind, later repairs verify the captured
/// identity: a same-plan directory replacement is refused (fail closed),
/// never imported.
#[test]
fn a_fresh_run_binds_repair_lazily_and_verifies_later_repairs() {
    let temp = tempfile::tempdir().expect("tempdir");
    // Learn the fixture plan's digest without creating the admitted run dir:
    // the digest binds plan content, so an identical scratch plan shares it.
    let (template, template_journal) =
        begin_repair_run_dir(temp.path(), "suite-fresh-template", &"1".repeat(64));
    drop(template_journal);
    let plan_digest = template.plan_digest.clone();
    let fresh_dir = temp.path().join("suite-fresh-admitted");
    assert!(
        !fresh_dir.exists(),
        "the fresh run directory does not exist at attach"
    );

    let run_id = "run-repair-fresh-lazy";
    let clock = Arc::new(SystemWallClock::new());
    let projector = Projector::new(
        aiperf_eval::model::observe::identity::RunIdentity {
            run_id: run_id.to_owned(),
            deployment: None,
        },
        ObservationEpoch(0),
        live_capabilities(),
        clock,
    )
    .expect("the test run identity satisfies the bounds");
    let queue = Arc::new(BoundedObservationQueue::new());
    // A FRESH run: the run directory does not exist at attach. The server
    // must bind and serve regardless — the repair identity is captured when
    // the journal first exists, not derived at attach.
    let (channel, receiver) = aiperf_eval::runs::scheduler::frame_channel::FrameChannel::new(
        aiperf_eval::runs::scheduler::frame_channel::FRAME_CHANNEL_CAPACITY,
    );
    let server = EvalWebServer::for_live_run(
        WebBind::default(),
        run_id.to_owned(),
        Arc::new(tokio::sync::Mutex::new(projector)),
        queue.clone(),
        receiver,
        &channel,
        Some(LiveRepairSource {
            run_dir: &fresh_dir,
            plan_digest: &plan_digest,
        }),
    )
    .expect("a fresh run attaches before its run directory exists");
    let port = port_of(&server);

    // The suite starts: it creates the run directory and journal, and the
    // first committed loss (the seed, dropped under a contended queue lock)
    // arms the first repair read — which now binds the admitted identity.
    let (fixture, _journal) =
        begin_repair_run_dir(temp.path(), "suite-fresh-admitted", &"1".repeat(64));
    assert_eq!(fixture.plan_digest, plan_digest);
    let held = queue.hold_queue_lock_for_probe();
    queue.emit(seed_draft(run_id, &fixture.trial, fixture.concurrency));
    drop(held);
    queue.emit(opened(run_id, 0));
    queue.emit(started(run_id, 1, &fixture.trial));
    assert_eq!(queue.committed_dropped_count(), 1);
    let snapshot = poll_snapshot(port, run_id, |snapshot| {
        snapshot["aggregates"]["requested_repetitions"].as_u64() == Some(1)
    });
    assert_eq!(
        snapshot["aggregates"]["active_trials"], 1,
        "the lazily bound repair restored the dropped seed: {snapshot}"
    );

    // Bind-once-then-verify: after the lazy bind, a same-plan directory
    // replacement at the admitted path is refused — its journal (here: the
    // trial FAILED and the run closed) is never imported under the admitted
    // run id.
    let (foreign, mut foreign_journal) =
        begin_repair_run_dir(temp.path(), "suite-fresh-foreign", &"1".repeat(64));
    foreign_journal
        .append(EvalJournalEvent::TrialFinished {
            key: TrialKey {
                repetition: foreign.trial.clone(),
                trial_index: 0,
            },
            classification: TrialClassification::Scored {
                passed: false,
                authority: ScoreAuthority::AiperfVerified,
            },
            reward: Some(0.0),
            record: RunRelativePath::new("records/p/verify-0/verification.json")
                .expect("a valid run-relative record path"),
            trajectory_sha256: None,
            stop: None,
            frozen_patch: false,
            session_retire_errors: 0,
        })
        .expect("append the foreign terminal");
    foreign_journal
        .append(EvalJournalEvent::Closed { complete: true })
        .expect("append the foreign close");
    drop(foreign_journal);
    assert_eq!(
        fixture.plan_digest, foreign.plan_digest,
        "the replacement carries an identical plan identity"
    );
    let moved = temp.path().join("suite-fresh-admitted-moved");
    std::fs::rename(&fixture.dir, &moved).expect("move the admitted directory aside");
    std::fs::rename(&foreign.dir, &fixture.dir).expect("swap the successor into the admitted path");

    // A second committed loss arms the next repair read, which must refuse
    // the replaced directory (coverage-degraded) and import nothing foreign.
    let held = queue.hold_queue_lock_for_probe();
    queue.emit(closed(run_id, 3));
    drop(held);
    assert_eq!(queue.committed_dropped_count(), 2);
    let snapshot = poll_snapshot(port, run_id, |snapshot| {
        snapshot["gaps"]
            .as_array()
            .is_some_and(|gaps| gaps.iter().any(|gap| gap["kind"] == "coverage_degraded"))
    });
    assert_eq!(
        snapshot["aggregates"]["finished_repetitions"], 0,
        "no foreign terminal is imported after the lazy bind: {snapshot}"
    );
    assert_eq!(
        snapshot["aggregates"]["active_trials"], 1,
        "the legitimately repaired state is untouched: {snapshot}"
    );
}

/// The repair-resnapshot finding, the exact sequence:
/// trial A terminals and its retry restart B is journaled, but B's start
/// observation DROPS while a later unrelated committed record applies — the
/// snapshot's journal high-water advances past the hole, and a connected
/// client's journal-position precedence then suppresses the repaired start's
/// event frame (the browser never shows B). After applying a repair block
/// that restores a fact at or behind the high-water, the server broadcasts
/// `resync_required` (`journal_repaired`) so every subscriber re-anchors on
/// the repaired snapshot — where B is live.
#[test]
fn a_repaired_hole_fill_behind_the_high_water_resyncs_subscribers() {
    let temp = tempfile::tempdir().expect("tempdir");
    let (fixture, mut journal) = begin_repair_run_dir_with_tasks(
        temp.path(),
        "suite-repair-hole",
        &"1".repeat(64),
        &["task-1", "task-2"],
    );
    let trial_b = fixture.trials[0].clone();
    let trial_c = fixture.trials[1].clone();
    // The durable journal: open (0), A starts (1), A fails on infrastructure
    // (2), the retry is admitted (3), B (the retry restart) starts (4), and
    // the unrelated trial's start (5) follows — all durable.
    journal
        .append(EvalJournalEvent::TrialFinished {
            key: TrialKey {
                repetition: trial_b.clone(),
                trial_index: 0,
            },
            classification: TrialClassification::InfrastructureFailed {
                cause: aiperf_core::model::agent::stop::InfrastructureCause::ContainerLost,
                trials: 1,
            },
            reward: None,
            record: RunRelativePath::new("records/p/verify-0/verification.json")
                .expect("a valid run-relative record path"),
            trajectory_sha256: None,
            stop: None,
            frozen_patch: false,
            session_retire_errors: 0,
        })
        .expect("append the infrastructure failure");
    journal
        .append(EvalJournalEvent::TrialRetry {
            key: TrialKey {
                repetition: trial_b.clone(),
                trial_index: 0,
            },
            cause: aiperf_eval::model::wire::retry::RetryCause::Infrastructure {
                cause: aiperf_core::model::agent::stop::InfrastructureCause::ContainerLost,
            },
            verify_only: false,
        })
        .expect("append the retry");
    journal
        .append(EvalJournalEvent::TrialStarted {
            key: TrialKey {
                repetition: trial_b.clone(),
                trial_index: 1,
            },
            verify_only: false,
        })
        .expect("append the restart");
    journal
        .append(EvalJournalEvent::TrialStarted {
            key: TrialKey {
                repetition: trial_c.clone(),
                trial_index: 0,
            },
            verify_only: false,
        })
        .expect("append the unrelated start");

    let run_id = "run-repair-hole-resync";
    let clock = Arc::new(SystemWallClock::new());
    let projector = Projector::new(
        aiperf_eval::model::observe::identity::RunIdentity {
            run_id: run_id.to_owned(),
            deployment: None,
        },
        ObservationEpoch(0),
        live_capabilities(),
        clock,
    )
    .expect("the test run identity satisfies the bounds");
    let queue = Arc::new(BoundedObservationQueue::new());
    let (channel, receiver) = aiperf_eval::runs::scheduler::frame_channel::FrameChannel::new(
        aiperf_eval::runs::scheduler::frame_channel::FRAME_CHANNEL_CAPACITY,
    );
    let server = EvalWebServer::for_live_run(
        WebBind::default(),
        run_id.to_owned(),
        Arc::new(tokio::sync::Mutex::new(projector)),
        queue.clone(),
        receiver,
        &channel,
        Some(LiveRepairSource {
            run_dir: &fixture.dir,
            plan_digest: &fixture.plan_digest,
        }),
    )
    .expect("the server binds on loopback");
    let port = port_of(&server);

    // Seed, open, and A's terminal+retry apply live (journal 0..=3).
    let retry_draft = |run_id: &str, seq: u64| EnvelopeDraft {
        run_id: run_id.to_owned(),
        observation_epoch: ObservationEpoch(0),
        entity_id: trial_entity(&trial_b),
        entity_revision: EntityRevision(seq),
        authority: Authority::CommittedLifecycle,
        observed_at_ns: 0,
        producer: None,
        journal: Some(JournalPosition { generation: 0, seq }),
        payload: ObservationPayload::TrialRetry {
            cause: aiperf_eval::model::observe::payload::RetryCauseObservation::Infrastructure {
                cause: aiperf_core::model::agent::stop::InfrastructureCause::ContainerLost,
            },
            verify_only: false,
        },
    };
    let failed_draft = |run_id: &str, seq: u64| EnvelopeDraft {
        run_id: run_id.to_owned(),
        observation_epoch: ObservationEpoch(0),
        entity_id: trial_entity(&trial_b),
        entity_revision: EntityRevision(seq),
        authority: Authority::CommittedLifecycle,
        observed_at_ns: 0,
        producer: None,
        journal: Some(JournalPosition { generation: 0, seq }),
        payload: ObservationPayload::TrialFinished {
            classification: TrialClassification::InfrastructureFailed {
                cause: aiperf_core::model::agent::stop::InfrastructureCause::ContainerLost,
                trials: 1,
            },
            reward: None,
            record: RunRelativePath::new("records/p/verify-0/verification.json")
                .expect("a valid run-relative record path"),
            trajectory_sha256: None,
            stop: None,
            frozen_patch: false,
            session_retire_errors: 0,
        },
    };
    queue.emit(EnvelopeDraft {
        run_id: run_id.to_owned(),
        observation_epoch: ObservationEpoch(0),
        entity_id: EntityId::Run,
        entity_revision: EntityRevision(0),
        authority: Authority::CommittedLifecycle,
        observed_at_ns: 0,
        producer: None,
        journal: None,
        payload: ObservationPayload::MembershipSeeded {
            repetitions: fixture.trials.clone(),
            concurrency: fixture.concurrency,
        },
    });
    queue.emit(opened(run_id, 0));
    queue.emit(started(run_id, 1, &trial_b));
    queue.emit(failed_draft(run_id, 2));
    queue.emit(retry_draft(run_id, 3));
    let snapshot = poll_snapshot(port, run_id, |snapshot| {
        snapshot["journal"]["seq"].as_u64() == Some(3)
    });
    let revision = snapshot["snapshot_revision"].as_u64().expect("a revision");

    // The subscriber connects at the current boundary — BEFORE the drop.
    let (mut socket, handshake) = ws_connect(
        port,
        &format!("/api/v1/eval-observe/runs/{run_id}/ws?epoch=0&revision={revision}"),
        Some(&format!("http://127.0.0.1:{port}")),
    );
    assert_eq!(handshake.status, 101, "{handshake:?}");

    // B's start (journal 4) drops under a contended queue lock; the unrelated
    // start (journal 5) applies — the high-water advances past the hole.
    let restart = EnvelopeDraft {
        run_id: run_id.to_owned(),
        observation_epoch: ObservationEpoch(0),
        entity_id: EntityId::Trial {
            trial: TrialKey {
                repetition: trial_b.clone(),
                trial_index: 1,
            },
        },
        entity_revision: EntityRevision(4),
        authority: Authority::CommittedLifecycle,
        observed_at_ns: 0,
        producer: None,
        journal: Some(JournalPosition {
            generation: 0,
            seq: 4,
        }),
        payload: ObservationPayload::TrialStarted { verify_only: false },
    };
    let held = queue.hold_queue_lock_for_probe();
    queue.emit(restart);
    drop(held);
    queue.emit(started(run_id, 5, &trial_c));
    assert_eq!(queue.committed_dropped_count(), 1);

    // The repair restores B's start BEHIND the high-water: every subscriber
    // is resynced onto the repaired snapshot (the browser's journal-position
    // precedence would suppress the bare event frame), and the refetched
    // snapshot shows B live beside the unrelated trial.
    let frames = ws_read_until(&mut socket, Duration::from_secs(10), "\"journal_repaired\"");
    assert!(
        frames
            .iter()
            .any(|frame| frame["frame"] == "resync_required"
                && frame["reason"] == "journal_repaired"),
        "the repair hole-fill resyncs subscribers: {frames:?}"
    );
    ws_send_frame(&mut socket, 0x8, &[]);
    let snapshot = poll_snapshot(port, run_id, |snapshot| {
        snapshot["aggregates"]["active_trials"].as_u64() == Some(2)
    });
    assert_eq!(
        snapshot["journal"]["seq"], 5,
        "the repaired snapshot carries the full journal: {snapshot}"
    );
    assert_eq!(snapshot["aggregates"]["finished_repetitions"], 1);
}

/// The repair-resync finding, the LATE subscriber: the hole-fill's
/// `resync_required` (`journal_repaired`) broadcast reaches only clients
/// connected at that moment. A client whose snapshot predates the repair
/// and subscribes afterwards would bridge the restored fact as a bare event
/// frame — and its journal-position precedence (the old snapshot's
/// high-water) can suppress it, losing the restore. The repair must be
/// recorded as a DURABLE, cursor-bound frontier on the projection: the
/// bridge refuses the pre-repair cursor with `journal_repaired`, and the
/// resynced client's fresh cursor bridges normally (no resync loop).
#[test]
fn a_pre_repair_cursor_resyncs_with_journal_repaired_at_the_bridge() {
    let temp = tempfile::tempdir().expect("tempdir");
    // The same hole shape as the sibling probe: open (0), A starts (1), A
    // fails on infrastructure (2), the retry is admitted (3), B (the retry
    // restart) starts (4) — the drop — and the unrelated trial's start (5)
    // advances the high-water past the hole.
    let (fixture, mut journal) = begin_repair_run_dir_with_tasks(
        temp.path(),
        "suite-repair-late-sub",
        &"1".repeat(64),
        &["task-1", "task-2"],
    );
    let trial_b = fixture.trials[0].clone();
    let trial_c = fixture.trials[1].clone();
    journal
        .append(EvalJournalEvent::TrialFinished {
            key: TrialKey {
                repetition: trial_b.clone(),
                trial_index: 0,
            },
            classification: TrialClassification::InfrastructureFailed {
                cause: aiperf_core::model::agent::stop::InfrastructureCause::ContainerLost,
                trials: 1,
            },
            reward: None,
            record: RunRelativePath::new("records/p/verify-0/verification.json")
                .expect("a valid run-relative record path"),
            trajectory_sha256: None,
            stop: None,
            frozen_patch: false,
            session_retire_errors: 0,
        })
        .expect("append the infrastructure failure");
    journal
        .append(EvalJournalEvent::TrialRetry {
            key: TrialKey {
                repetition: trial_b.clone(),
                trial_index: 0,
            },
            cause: aiperf_eval::model::wire::retry::RetryCause::Infrastructure {
                cause: aiperf_core::model::agent::stop::InfrastructureCause::ContainerLost,
            },
            verify_only: false,
        })
        .expect("append the retry");
    journal
        .append(EvalJournalEvent::TrialStarted {
            key: TrialKey {
                repetition: trial_b.clone(),
                trial_index: 1,
            },
            verify_only: false,
        })
        .expect("append the restart");
    journal
        .append(EvalJournalEvent::TrialStarted {
            key: TrialKey {
                repetition: trial_c.clone(),
                trial_index: 0,
            },
            verify_only: false,
        })
        .expect("append the unrelated start");

    let run_id = "run-repair-late-subscriber";
    let clock = Arc::new(SystemWallClock::new());
    let projector = Projector::new(
        aiperf_eval::model::observe::identity::RunIdentity {
            run_id: run_id.to_owned(),
            deployment: None,
        },
        ObservationEpoch(0),
        live_capabilities(),
        clock,
    )
    .expect("the test run identity satisfies the bounds");
    let queue = Arc::new(BoundedObservationQueue::new());
    let (channel, receiver) = aiperf_eval::runs::scheduler::frame_channel::FrameChannel::new(
        aiperf_eval::runs::scheduler::frame_channel::FRAME_CHANNEL_CAPACITY,
    );
    let server = EvalWebServer::for_live_run(
        WebBind::default(),
        run_id.to_owned(),
        Arc::new(tokio::sync::Mutex::new(projector)),
        queue.clone(),
        receiver,
        &channel,
        Some(LiveRepairSource {
            run_dir: &fixture.dir,
            plan_digest: &fixture.plan_digest,
        }),
    )
    .expect("the server binds on loopback");
    let port = port_of(&server);

    // Seed, open, A's terminal and the retry admission apply live; the
    // snapshot boundary a late subscriber would carry is taken here.
    let committed_draft = |run_id: &str,
                           seq: u64,
                           entity_id: EntityId,
                           payload: ObservationPayload|
     -> EnvelopeDraft {
        EnvelopeDraft {
            run_id: run_id.to_owned(),
            observation_epoch: ObservationEpoch(0),
            entity_id,
            entity_revision: EntityRevision(seq),
            authority: Authority::CommittedLifecycle,
            observed_at_ns: 0,
            producer: None,
            journal: Some(JournalPosition { generation: 0, seq }),
            payload,
        }
    };
    queue.emit(EnvelopeDraft {
        run_id: run_id.to_owned(),
        observation_epoch: ObservationEpoch(0),
        entity_id: EntityId::Run,
        entity_revision: EntityRevision(0),
        authority: Authority::CommittedLifecycle,
        observed_at_ns: 0,
        producer: None,
        journal: None,
        payload: ObservationPayload::MembershipSeeded {
            repetitions: fixture.trials.clone(),
            concurrency: fixture.concurrency,
        },
    });
    queue.emit(opened(run_id, 0));
    queue.emit(started(run_id, 1, &trial_b));
    queue.emit(committed_draft(
        run_id,
        2,
        trial_entity(&trial_b),
        ObservationPayload::TrialFinished {
            classification: TrialClassification::InfrastructureFailed {
                cause: aiperf_core::model::agent::stop::InfrastructureCause::ContainerLost,
                trials: 1,
            },
            reward: None,
            record: RunRelativePath::new("records/p/verify-0/verification.json")
                .expect("a valid run-relative record path"),
            trajectory_sha256: None,
            stop: None,
            frozen_patch: false,
            session_retire_errors: 0,
        },
    ));
    queue.emit(committed_draft(
        run_id,
        3,
        trial_entity(&trial_b),
        ObservationPayload::TrialRetry {
            cause: aiperf_eval::model::observe::payload::RetryCauseObservation::Infrastructure {
                cause: aiperf_core::model::agent::stop::InfrastructureCause::ContainerLost,
            },
            verify_only: false,
        },
    ));
    let snapshot = poll_snapshot(port, run_id, |snapshot| {
        snapshot["journal"]["seq"].as_u64() == Some(3)
    });
    let stale_revision = snapshot["snapshot_revision"].as_u64().expect("a revision");

    // B's restart (journal 4) drops under a contended queue lock; the
    // unrelated start (journal 5) applies — the high-water passes the hole,
    // and the repair restores the restart BEHIND it (recording the durable
    // frontier) once the replay lands.
    let restart = committed_draft(
        run_id,
        4,
        EntityId::Trial {
            trial: TrialKey {
                repetition: trial_b.clone(),
                trial_index: 1,
            },
        },
        ObservationPayload::TrialStarted { verify_only: false },
    );
    let held = queue.hold_queue_lock_for_probe();
    queue.emit(restart);
    drop(held);
    queue.emit(started(run_id, 5, &trial_c));
    assert_eq!(queue.committed_dropped_count(), 1);
    let snapshot = poll_snapshot(port, run_id, |snapshot| {
        snapshot["aggregates"]["active_trials"].as_u64() == Some(2)
    });
    assert_eq!(
        snapshot["journal"]["seq"], 5,
        "the repair restored the restart behind the high-water: {snapshot}"
    );

    // The LATE subscriber bridges from the pre-repair boundary: the durable
    // frontier refuses the stale cursor with `journal_repaired` — the
    // restored restart never rides the bridge as a bare event frame the
    // client's precedence could suppress.
    let (mut socket, handshake) = ws_connect(
        port,
        &format!("/api/v1/eval-observe/runs/{run_id}/ws?epoch=0&revision={stale_revision}"),
        Some(&format!("http://127.0.0.1:{port}")),
    );
    assert_eq!(handshake.status, 101, "{handshake:?}");
    let frames = ws_read_until(&mut socket, Duration::from_secs(10), "\"journal_repaired\"");
    assert!(
        frames
            .iter()
            .any(|frame| frame["frame"] == "resync_required"
                && frame["reason"] == "journal_repaired"),
        "the bridge refuses the pre-repair cursor: {frames:?}"
    );
    assert!(
        !frames.iter().any(|frame| frame["frame"] == "event"),
        "no replayed event precedes the resync: {frames:?}"
    );
    ws_send_frame(&mut socket, 0x8, &[]);

    // The resynced client's fresh cursor bridges normally — the frontier
    // never resync-loops: the bridge may replay facts newer than the
    // snapshot (the coalesced summary rides the queue), but no
    // resync_required arrives before the heartbeat proves the session live.
    let fresh_revision = snapshot["snapshot_revision"].as_u64().expect("a revision");
    let (mut socket, handshake) = ws_connect(
        port,
        &format!("/api/v1/eval-observe/runs/{run_id}/ws?epoch=0&revision={fresh_revision}"),
        Some(&format!("http://127.0.0.1:{port}")),
    );
    assert_eq!(handshake.status, 101, "{handshake:?}");
    let frames = ws_read_until(&mut socket, Duration::from_secs(10), "\"heartbeat\"");
    assert!(
        frames
            .iter()
            .all(|frame| frame["frame"] != "resync_required"),
        "the fresh cursor bridges without another resync: {frames:?}"
    );
    ws_send_frame(&mut socket, 0x8, &[]);
}

/// The retained-follow summary finding: an unresolved retained run's
/// SNAPSHOT translates the projection's Running to Unresolved (no durable
/// close), but the streamed run summaries carried the projector's raw
/// Running — and the browser prefers summaries. The summary path translates
/// identically.
#[test]
fn a_retained_unresolved_run_summary_reports_unresolved() {
    let temp = tempfile::tempdir().expect("tempdir");
    // Open + start only: no durable close — the retained run is unresolved.
    let (fixture, _journal) =
        begin_repair_run_dir(temp.path(), "suite-retained-summary", &"1".repeat(64));
    let run_id = fixture.plan_digest.clone();
    let server = EvalWebServer::for_retained_run(WebBind::default(), &fixture.dir)
        .expect("the retained run serves");
    let port = port_of(&server);

    let snapshot = poll_snapshot(port, &run_id, |snapshot| {
        snapshot["aggregates"]["active_trials"].as_u64() == Some(1)
    });
    assert_eq!(
        snapshot["execution"]["status"], "unresolved",
        "the snapshot translates the unresolved retained run: {snapshot}"
    );
    let revision = snapshot["snapshot_revision"].as_u64().expect("a revision");
    let (mut socket, handshake) = ws_connect(
        port,
        &format!("/api/v1/eval-observe/runs/{run_id}/ws?epoch=0&revision={revision}"),
        Some(&format!("http://127.0.0.1:{port}")),
    );
    assert_eq!(handshake.status, 101, "{handshake:?}");
    // The drain's streamed run summary must carry the same Unresolved
    // translation — never the projector's raw Running.
    let frames = ws_read_until(&mut socket, Duration::from_secs(10), "run_summary_observed");
    let summary = frames
        .iter()
        .filter(|frame| frame["frame"] == "event")
        .map(|frame| &frame["envelope"])
        .find(|envelope| envelope["kind"] == "run_summary_observed")
        .expect("a run summary envelope");
    assert_eq!(
        summary["execution"]["status"], "unresolved",
        "the streamed summary never advertises Running for an unresolved retained run: {summary}"
    );
    ws_send_frame(&mut socket, 0x8, &[]);
}

// ---------------------------------------------------------------------------
// The permissioned evidence route and the finalization handoff.
// ---------------------------------------------------------------------------

#[cfg(unix)]
use crate::eval_evidence_fixture::{CANARY, OTHER_PLAN_JSON, PLAN_JSON, key, write_run};
#[cfg(unix)]
use aiperf_eval::runs::evidence::{Disclosure, EvidenceScope, EvidenceTarget};

/// A live server over a real fixture run directory: the evidence surface and
/// the journal repair source bind the admitted directory; no journal records
/// are emitted in these probes, so neither repair nor the publication watch
/// fires. The repair source's plan digest is a placeholder — nothing reads
/// it without a committed-lifecycle drop.
#[cfg(unix)]
fn evidence_server(run_id: &str, run_dir: &std::path::Path) -> EvalWebServer {
    evidence_live_server(run_id, run_dir).0
}

/// The evidence server with its projection queue exposed: the publication
/// probes emit committed lifecycle through it so the drain's mint seam runs.
#[cfg(unix)]
fn evidence_live_server(
    run_id: &str,
    run_dir: &std::path::Path,
) -> (EvalWebServer, Arc<BoundedObservationQueue>) {
    let clock = Arc::new(SystemWallClock::new());
    let projector = Projector::new(
        aiperf_eval::model::observe::identity::RunIdentity {
            run_id: run_id.to_owned(),
            deployment: None,
        },
        ObservationEpoch(0),
        live_capabilities(),
        clock,
    )
    .expect("the test run identity satisfies the bounds");
    let plan_digest = "0".repeat(64);
    let (channel, receiver) = aiperf_eval::runs::scheduler::frame_channel::FrameChannel::new(
        aiperf_eval::runs::scheduler::frame_channel::FRAME_CHANNEL_CAPACITY,
    );
    let queue = Arc::new(BoundedObservationQueue::new());
    let server = EvalWebServer::for_live_run(
        WebBind::default(),
        run_id.to_owned(),
        Arc::new(tokio::sync::Mutex::new(projector)),
        queue.clone(),
        receiver,
        &channel,
        Some(LiveRepairSource {
            run_dir,
            plan_digest: &plan_digest,
        }),
    )
    .expect("the server binds on loopback");
    (server, queue)
}

/// One GET of the evidence route.
#[cfg(unix)]
fn evidence_get(port: u16, run_id: &str, reference: &str, query: &str) -> RawResponse {
    http(
        port,
        &format!(
            "GET /api/v1/eval-observe/runs/{run_id}/evidence/{reference}{query} HTTP/1.1\r\n\
             host: 127.0.0.1:{port}\r\nconnection: close\r\n\r\n"
        ),
    )
}

/// The evidence route's happy path: paged validated trajectory rows
/// with bounded previews, full payload content in byte windows, and artifact
/// members — under the same guards as every read route (CSP rides the
/// response, HEAD carries headers only).
#[cfg(unix)]
#[test]
fn evidence_route_pages_sealed_rows_and_content() {
    let root = tempfile::tempdir().expect("tempdir");
    let run = write_run(root.path(), PLAN_JSON, true);
    let server = evidence_server("run-evidence", &run);
    let port = port_of(&server);
    // The reference is minted server-side against the run's bound identity —
    // the route's capability model.
    let scope = EvidenceScope::open(&run, Disclosure::Full).expect("open scope");

    // A trajectory reference pages validated rows.
    let trajectory = scope
        .mint(&key(), &EvidenceTarget::Trajectory)
        .expect("mint the trajectory reference")
        .encode()
        .expect("encode");
    let response = evidence_get(port, "run-evidence", &trajectory, "");
    assert_eq!(response.status, 200, "{response:?}");
    assert!(
        response.header("content-security-policy").is_some(),
        "the restrictive CSP rides the evidence route"
    );
    let page: serde_json::Value = serde_json::from_slice(&response.body).expect("the page is JSON");
    assert_eq!(page["sealed"], true);
    assert_eq!(page["sensitivity"], "sensitive");
    assert_eq!(page["record_count"], 4);
    assert_eq!(page["rows"].as_array().expect("rows").len(), 4);
    assert_eq!(page["next_offset"], serde_json::Value::Null);
    // The owner-disclosure scope serves the canary in the bounded preview;
    // the big payload truncates visibly at 8 KiB with its original length.
    let planned = &page["rows"][1];
    assert_eq!(planned["kind"], "model_call_planned");
    let small = &planned["payloads"][0];
    assert_eq!(small["state"], "full");
    assert!(
        small["preview"].as_str().expect("preview").contains(CANARY),
        "the owner viewer serves full content"
    );
    let big = &planned["payloads"][1];
    assert_eq!(big["truncated"], true);
    assert_eq!(big["bytes"], 9 * 1024);

    // Row paging: the limit clamps to a visible page boundary.
    let first = evidence_get(port, "run-evidence", &trajectory, "?offset=0&limit=2");
    let first: serde_json::Value = serde_json::from_slice(&first.body).expect("JSON");
    assert_eq!(first["rows"].as_array().expect("rows").len(), 2);
    assert_eq!(first["next_offset"], 2);
    let second = evidence_get(port, "run-evidence", &trajectory, "?offset=2&limit=2");
    let second: serde_json::Value = serde_json::from_slice(&second.body).expect("JSON");
    assert_eq!(second["rows"].as_array().expect("rows").len(), 2);
    assert_eq!(second["next_offset"], serde_json::Value::Null);

    // HEAD carries the same headers as GET with an empty body.
    let get = evidence_get(port, "run-evidence", &trajectory, "");
    let head = http(
        port,
        &format!(
            "HEAD /api/v1/eval-observe/runs/run-evidence/evidence/{trajectory} HTTP/1.1\r\n\
             host: 127.0.0.1:{port}\r\nconnection: close\r\n\r\n"
        ),
    );
    assert_eq!(head.status, 200, "{head:?}");
    assert!(head.body.is_empty(), "HEAD serves no body");
    assert_eq!(
        head.header("content-length"),
        get.header("content-length"),
        "HEAD serves the same content-length as GET"
    );

    // A payload reference pages the full content in byte windows.
    let payload = scope
        .mint(
            &key(),
            &EvidenceTarget::TrajectoryPayload {
                seq: 1,
                role: "appended[0]".to_owned(),
            },
        )
        .expect("mint the payload reference")
        .encode()
        .expect("encode");
    let window = evidence_get(port, "run-evidence", &payload, "?limit=8");
    let window: serde_json::Value = serde_json::from_slice(&window.body).expect("JSON");
    assert_eq!(window["state"], "full");
    assert_eq!(window["content"], "user pro");
    assert_eq!(window["next_offset"], 8);
    let rest = evidence_get(port, "run-evidence", &payload, "?offset=8");
    let rest: serde_json::Value = serde_json::from_slice(&rest.body).expect("JSON");
    assert!(
        rest["content"].as_str().expect("content").contains(CANARY),
        "the full content pages through"
    );
    assert_eq!(rest["next_offset"], serde_json::Value::Null);

    // Artifact references page the member bytes with their digest.
    let patch = scope
        .mint(&key(), &EvidenceTarget::Patch)
        .expect("mint the patch reference")
        .encode()
        .expect("encode");
    let response = evidence_get(port, "run-evidence", &patch, "");
    assert_eq!(response.status, 200, "{response:?}");
    let member: serde_json::Value = serde_json::from_slice(&response.body).expect("JSON");
    assert!(
        member["content"]
            .as_str()
            .expect("content")
            .ends_with("+new\n"),
        "the frozen patch serves"
    );
    assert_eq!(member["sha256"].as_str().expect("sha256").len(), 64);
    let verification = scope
        .mint(&key(), &EvidenceTarget::Verification { generation: 0 })
        .expect("mint the verification reference")
        .encode()
        .expect("encode");
    let response = evidence_get(port, "run-evidence", &verification, "");
    let member: serde_json::Value = serde_json::from_slice(&response.body).expect("JSON");
    assert!(
        member["content"]
            .as_str()
            .expect("content")
            .contains("\"reward\":1.0"),
        "the verification record serves"
    );
}

/// The evidence route's refusals are the helper's typed, content-free
/// vocabulary: malformed, traversal-shaped, oversized, and foreign
/// references refuse closed; a seal downgrade and a content swap conflict; a
/// well-formed reference to a missing trial is not-found; a foreign run id
/// and a non-GET method hit the global guards.
#[cfg(unix)]
#[test]
fn evidence_route_refusals_are_typed_and_content_free() {
    let root = tempfile::tempdir().expect("tempdir");
    let run = write_run(root.path(), PLAN_JSON, true);
    let server = evidence_server("run-evidence-refusals", &run);
    let port = port_of(&server);
    let scope = EvidenceScope::open(&run, Disclosure::Full).expect("open scope");
    let trajectory = scope
        .mint(&key(), &EvidenceTarget::Trajectory)
        .expect("mint the trajectory reference")
        .encode()
        .expect("encode");

    let expect_typed = |reference: &str, status: u16, kind: &str| {
        let response = evidence_get(port, "run-evidence-refusals", reference, "");
        assert_eq!(response.status, status, "{reference:?}: {response:?}");
        let body: serde_json::Value =
            serde_json::from_slice(&response.body).expect("the error body is JSON");
        assert_eq!(body["error"]["kind"], kind, "{reference:?}");
        let text = String::from_utf8_lossy(&response.body);
        assert!(
            !text.contains(CANARY)
                && !text.contains("trials/")
                && !text.contains(&run.display().to_string()),
            "the typed error carries no content or protected paths: {text}"
        );
    };

    // Malformed and traversal-shaped text never reaches a lookup.
    expect_typed("ev1.not-base64!!!", 403, "out_of_scope");
    expect_typed("../snapshot", 403, "out_of_scope");
    expect_typed("no-prefix", 403, "out_of_scope");
    // An oversized reference is malformed by construction.
    let oversized = format!("ev1.{}", "A".repeat(20 * 1024));
    expect_typed(&oversized, 403, "out_of_scope");

    // A reference minted by another run's scope is foreign to this one.
    let other_root = tempfile::tempdir().expect("tempdir");
    let other_run = write_run(other_root.path(), OTHER_PLAN_JSON, true);
    let other_scope = EvidenceScope::open(&other_run, Disclosure::Full).expect("other scope");
    let foreign = other_scope
        .mint(&key(), &EvidenceTarget::Trajectory)
        .expect("foreign mint")
        .encode()
        .expect("encode");
    expect_typed(&foreign, 403, "out_of_scope");

    // A hand-crafted wire naming a trial the run does not hold (with THIS
    // scope's plan binding, so the scope check passes and resolution runs):
    // not-found, never a scope failure.
    let wire = serde_json::json!({
        "plan": scope.plan_binding(),
        "profile": "p",
        "task": "t",
        "repetition": 0,
        "trial": 9,
        "target": "patch",
        "digest": "b".repeat(64),
        "sealed": false,
    });
    let missing = format!(
        "ev1.{}",
        base64::engine::general_purpose::URL_SAFE_NO_PAD
            .encode(serde_json::to_vec(&wire).expect("wire"))
    );
    expect_typed(&missing, 404, "not_found");

    // A seal downgrade after the mint refuses: no silent unsealed serving.
    let attempt = run.join("trials/p/t/rep-0/trial-0");
    let sealed = trajectory.clone();
    std::fs::remove_file(attempt.join("trial.json")).expect("remove the seal document");
    expect_typed(&sealed, 409, "unsealed_evidence");

    // A content swap after the mint fails the digest check.
    let patch = scope
        .mint(&key(), &EvidenceTarget::Patch)
        .expect("mint the patch reference")
        .encode()
        .expect("encode");
    std::fs::write(attempt.join("patch.diff"), "diff --git tampered\n").expect("tamper the patch");
    expect_typed(&patch, 409, "digest_mismatch");

    // The global guards: a foreign run id and a non-GET method.
    let wrong_run = evidence_get(port, "run-someone-else", &trajectory, "");
    assert_eq!(wrong_run.status, 404, "{wrong_run:?}");
    let body: serde_json::Value = serde_json::from_slice(&wrong_run.body).expect("JSON");
    assert_eq!(body["error"]["kind"], "unknown_run");
    let post = http(
        port,
        &format!(
            "POST /api/v1/eval-observe/runs/run-evidence-refusals/evidence/{trajectory} HTTP/1.1\r\n\
             host: 127.0.0.1:{port}\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
        ),
    );
    assert_eq!(post.status, 405, "{post:?}");
    assert_eq!(post.header("allow"), Some("GET, HEAD"));
    // A malformed paging parameter refuses closed.
    let bad_page = evidence_get(port, "run-evidence-refusals", &trajectory, "?offset=abc");
    assert_eq!(bad_page.status, 400, "{bad_page:?}");
    let body: serde_json::Value = serde_json::from_slice(&bad_page.body).expect("JSON");
    assert_eq!(body["error"]["kind"], "page_invalid");
}

/// The serving edge's evidence mint (the publication is a serving-side
/// capability): a freshly applied trial seal
/// publishes the agent-stage evidence set, a freshly applied terminal
/// publishes the full set (its verification generation included), and every
/// published reference serves through the evidence route. A target the
/// trial does not hold stays absent — never fabricated.
#[cfg(unix)]
#[test]
fn evidence_publication_follows_the_applied_seal_and_terminal() {
    let root = tempfile::tempdir().expect("tempdir");
    let run = write_run(root.path(), PLAN_JSON, true);
    let (server, queue) = evidence_live_server("run-mint", &run);
    let port = port_of(&server);
    let trial = key().repetition.clone();
    // Subscribe from the run's start so the live stream carries the
    // publications.
    let (mut socket, handshake) = ws_connect(
        port,
        "/api/v1/eval-observe/runs/run-mint/ws?epoch=0&revision=0",
        Some(&format!("http://127.0.0.1:{port}")),
    );
    assert_eq!(handshake.status, 101, "{handshake:?}");

    queue.emit(seed_draft("run-mint", &trial, 1));
    queue.emit(opened("run-mint", 0));
    queue.emit(started("run-mint", 1, &trial));
    queue.emit(committed(
        "run-mint",
        2,
        trial_entity(&trial),
        ObservationPayload::AgentStageSealed {
            trajectory_sha256: "ab".repeat(32),
        },
    ));
    // The seal's publication: the agent-stage set, no verification group yet.
    let frames = ws_read_until(
        &mut socket,
        Duration::from_secs(10),
        "trial_evidence_published",
    );
    let seal_publication = frames
        .iter()
        .filter(|frame| frame["frame"] == "event")
        .map(|frame| &frame["envelope"])
        .find(|envelope| envelope["kind"] == "trial_evidence_published")
        .expect("the seal's evidence publication streams");
    assert_eq!(seal_publication["authority"], "validated_artifact");
    assert_eq!(seal_publication["entity_id"]["kind"], "trial");
    let seal_refs = &seal_publication["evidence_refs"];
    for key in ["trajectory", "patch", "records"] {
        assert!(
            seal_refs[key]
                .as_str()
                .is_some_and(|reference| reference.starts_with("ev1.")),
            "the seal publishes {key}: {seal_refs}"
        );
    }
    assert!(
        seal_refs.get("verification").is_none(),
        "no verification exists at the seal: {seal_refs}"
    );
    assert!(
        seal_refs.get("external_transcript").is_none(),
        "the fixture holds no phase-end capture: absent, never fabricated: {seal_refs}"
    );
    let seal_trajectory_ref = seal_refs["trajectory"].as_str().expect("trajectory ref");

    queue.emit(finished("run-mint", 3, &trial));
    queue.emit(closed("run-mint", 4));
    // The terminal's publication: the full set, including the terminal's
    // verify-0 generation; the content-bound trajectory reference re-mints
    // identically.
    let frames = ws_read_until(
        &mut socket,
        Duration::from_secs(10),
        "trial_evidence_published",
    );
    let terminal_publication = frames
        .iter()
        .filter(|frame| frame["frame"] == "event")
        .map(|frame| &frame["envelope"])
        .find(|envelope| envelope["kind"] == "trial_evidence_published")
        .expect("the terminal's evidence publication streams");
    let terminal_refs = &terminal_publication["evidence_refs"];
    assert_eq!(
        terminal_refs["trajectory"].as_str(),
        Some(seal_trajectory_ref),
        "the references are content-bound: an unchanged re-mint folds identically"
    );
    for key in ["verification", "verify_stdout", "verify_stderr"] {
        assert!(
            terminal_refs[key]["0"]
                .as_str()
                .is_some_and(|reference| reference.starts_with("ev1.")),
            "the terminal publishes the verify-0 {key}: {terminal_refs}"
        );
    }
    // The published reference is the route's capability: it serves.
    let response = evidence_get(port, "run-mint", seal_trajectory_ref, "");
    assert_eq!(response.status, 200, "{response:?}");
    let page: serde_json::Value = serde_json::from_slice(&response.body).expect("JSON");
    assert_eq!(page["sealed"], true);
    assert_eq!(page["record_count"], 4);
}

/// The retained admission's journal replay mints through the same seam: a
/// durably closed run's evidence publication lands in the retained window at
/// construction, and a subscriber from the run's start bridges it — an
/// external agent's phase-end capture targets included.
#[cfg(unix)]
#[test]
fn a_retained_run_publishes_evidence_references_in_the_replay() {
    let temp = tempfile::tempdir().expect("tempdir");
    let fixture = write_repair_run_dir(temp.path());
    // The trial's evidence on disk beside the replayed journal: the sealed
    // trajectory, the frozen patch, the records, the verify-0 members, and
    // the phase-end capture artifacts of a captured external route.
    let trial_dir = fixture.dir.join("trials/p/task-1/rep-0/trial-0");
    crate::eval_evidence_fixture::write_attempt(
        &trial_dir,
        crate::eval_evidence_fixture::fixture_records(),
    );
    crate::eval_evidence_fixture::seal_attempt(&trial_dir);
    std::fs::write(trial_dir.join("patch.diff"), "diff --git a/x b/x\n").expect("patch");
    std::fs::write(trial_dir.join("records.jsonl"), "{\"record\":1}\n").expect("records");
    let verify = trial_dir.join("verify-0");
    std::fs::create_dir(&verify).expect("verify-0");
    std::fs::write(verify.join("verification.json"), "{\"reward\":1.0}\n").expect("record");
    std::fs::write(verify.join("stdout.txt"), "verifier out\n").expect("stdout");
    std::fs::write(verify.join("stderr.txt"), "verifier err\n").expect("stderr");
    crate::eval_evidence_fixture::write_capture_artifacts(&trial_dir);

    let run_id = fixture.plan_digest.clone();
    let server = EvalWebServer::for_retained_run(WebBind::default(), &fixture.dir)
        .expect("the retained run serves");
    let port = port_of(&server);
    let (mut socket, handshake) = ws_connect(
        port,
        &format!("/api/v1/eval-observe/runs/{run_id}/ws?epoch=0&revision=0"),
        Some(&format!("http://127.0.0.1:{port}")),
    );
    assert_eq!(handshake.status, 101, "{handshake:?}");
    let frames = ws_read_until(
        &mut socket,
        Duration::from_secs(10),
        "trial_evidence_published",
    );
    let publication = frames
        .iter()
        .filter(|frame| frame["frame"] == "event")
        .map(|frame| &frame["envelope"])
        .find(|envelope| envelope["kind"] == "trial_evidence_published")
        .expect("the admission replay's evidence publication bridges");
    assert_eq!(publication["authority"], "validated_artifact");
    let refs = &publication["evidence_refs"];
    for key in ["trajectory", "patch", "records", "external_transcript"] {
        assert!(
            refs[key]
                .as_str()
                .is_some_and(|reference| reference.starts_with("ev1.")),
            "the retained replay publishes {key}: {refs}"
        );
    }
    assert!(
        refs["verification"]["0"]
            .as_str()
            .is_some_and(|reference| reference.starts_with("ev1.")),
        "the retained replay publishes the verify-0 record: {refs}"
    );
    // The published phase-end reference serves through the evidence route.
    let transcript = refs["external_transcript"]
        .as_str()
        .expect("external_transcript ref");
    let response = evidence_get(port, &run_id, transcript, "");
    assert_eq!(response.status, 200, "{response:?}");
    let page: serde_json::Value = serde_json::from_slice(&response.body).expect("JSON");
    assert!(
        page["content"]
            .as_str()
            .is_some_and(|content| content.contains("external agent transcript line")),
        "the phase-end capture serves its bytes: {page}"
    );
}

/// Writes a synthetic but fully valid publication beneath the fixture run
/// directory — the exact shape the publisher emits: content-addressed member
/// blobs, the immutable generation manifest (binding the raw `plan.json`
/// bytes hash and the journal prefix), and the atomic current-generation
/// pointer written last. Returns the pointer's `(generation, manifest_sha256)`.
#[cfg(unix)]
fn write_publication(dir: &std::path::Path, generation: u64) -> (u64, String) {
    use aiperf_eval::model::report::generation as publication;
    let plan_sha256 = format!(
        "{:x}",
        sha2::Sha256::digest(std::fs::read(dir.join("plan.json")).expect("read the plan"))
    );
    // Bind every journal generation present, exactly as the publisher's
    // validated snapshot prefixes do: the manifest's coverage is the highest
    // generation's ordinal. Order by the PARSED generation — name order sorts
    // "journal.1.jsonl" before "journal.jsonl".
    let mut journals: Vec<(u32, Vec<u8>)> = std::fs::read_dir(dir)
        .expect("list the run directory")
        .map(|entry| {
            entry
                .expect("list a run directory entry")
                .file_name()
                .into_string()
                .expect("a journal file name is utf-8")
        })
        .filter_map(|name| {
            let journal_generation: u32 = if name == "journal.jsonl" {
                0
            } else {
                name.strip_prefix("journal.")
                    .and_then(|tail| tail.strip_suffix(".jsonl"))
                    .and_then(|value| value.parse().ok())?
            };
            let bytes = std::fs::read(dir.join(&name)).expect("read the journal generation");
            Some((journal_generation, bytes))
        })
        .collect();
    journals.sort_by_key(|(generation, _)| *generation);
    let prefixes: Vec<publication::JournalPrefix> = journals
        .iter()
        .map(
            |(journal_generation, journal_bytes)| publication::JournalPrefix {
                generation: *journal_generation,
                content: publication::PublicBlob {
                    bytes: journal_bytes.len() as u64,
                    sha256: format!("{:x}", sha2::Sha256::digest(journal_bytes)),
                },
            },
        )
        .collect();
    let public = dir.join("public");
    let blobs = public.join("blobs");
    std::fs::create_dir_all(&blobs).expect("create the blob directory");
    let mut members = std::collections::BTreeMap::new();
    for (member, content) in [
        (
            publication::PublicMember::ReportJson,
            b"{\"schema\":\"fixture-report/1\"}\n".as_slice(),
        ),
        (
            publication::PublicMember::ReportMarkdown,
            b"# fixture report\n".as_slice(),
        ),
    ] {
        let blob = publication::PublicBlob {
            bytes: content.len() as u64,
            sha256: format!("{:x}", sha2::Sha256::digest(content)),
        };
        std::fs::write(blobs.join(&blob.sha256), content).expect("write the member blob");
        members.insert(member, blob);
    }
    let manifest = publication::ReportGeneration {
        schema: publication::GENERATION_SCHEMA.to_owned(),
        generation,
        projection: publication::ProjectionIdentity {
            projector: publication::PROJECTOR.to_owned(),
            rendering_version: "test".to_owned(),
            auxiliary_sha256: "9".repeat(64),
            plan_sha256,
            journal_prefixes: prefixes,
            members,
        },
    };
    manifest.validate().expect("the fixture manifest validates");
    let manifest_bytes = serde_json::to_vec(&manifest).expect("the manifest serializes");
    let manifest_sha256 = format!("{:x}", sha2::Sha256::digest(&manifest_bytes));
    let generations = public.join("generations");
    std::fs::create_dir_all(&generations).expect("create the generations directory");
    std::fs::write(
        generations.join(format!("{generation}.json")),
        &manifest_bytes,
    )
    .expect("write the generation manifest");
    let pointer = publication::ReportPointer {
        schema: publication::POINTER_SCHEMA.to_owned(),
        generation,
        manifest_sha256: manifest_sha256.clone(),
    };
    // The pointer is written last, exactly as the publisher's atomic advance.
    std::fs::write(
        public.join("current.json"),
        serde_json::to_vec(&pointer).expect("the pointer serializes"),
    )
    .expect("write the pointer");
    (generation, manifest_sha256)
}

/// The live finalization handoff: the durable
/// close alone never invents the report (the axis stays `pending`); the
/// run's own verified publication flips the projection to `available` with
/// the publisher's exact identity — and the completed live row never
/// vanishes: the trial keeps its classification under the same identity.
#[cfg(unix)]
#[test]
fn a_live_run_flips_to_the_published_report_identity_and_keeps_its_rows() {
    let temp = tempfile::tempdir().expect("tempdir");
    let (fixture, mut journal) =
        begin_repair_run_dir(temp.path(), "suite-handoff", &"1".repeat(64));
    finish_repair_journal(&mut journal, &fixture.trial);
    drop(journal);
    let run_id = "run-handoff";
    let clock = Arc::new(SystemWallClock::new());
    let projector = Projector::new(
        aiperf_eval::model::observe::identity::RunIdentity {
            run_id: run_id.to_owned(),
            deployment: None,
        },
        ObservationEpoch(0),
        live_capabilities(),
        clock,
    )
    .expect("the test run identity satisfies the bounds");
    let queue = Arc::new(BoundedObservationQueue::new());
    let (channel, receiver) = aiperf_eval::runs::scheduler::frame_channel::FrameChannel::new(
        aiperf_eval::runs::scheduler::frame_channel::FRAME_CHANNEL_CAPACITY,
    );
    let server = EvalWebServer::for_live_run(
        WebBind::default(),
        run_id.to_owned(),
        Arc::new(tokio::sync::Mutex::new(projector)),
        queue.clone(),
        receiver,
        &channel,
        Some(LiveRepairSource {
            run_dir: &fixture.dir,
            plan_digest: &fixture.plan_digest,
        }),
    )
    .expect("the server binds on loopback");
    let port = port_of(&server);

    queue.emit(seed_draft(run_id, &fixture.trial, fixture.concurrency));
    queue.emit(opened(run_id, 0));
    queue.emit(started(run_id, 1, &fixture.trial));
    queue.emit(finished(run_id, 2, &fixture.trial));
    queue.emit(closed(run_id, 3));

    // The close alone: execution finishes, the report axis stays pending.
    let snapshot = poll_snapshot(port, run_id, |snapshot| {
        snapshot["execution"]["status"] == "finished"
    });
    assert_eq!(
        snapshot["final_report"]["status"], "pending",
        "the durable close never invents the report: {snapshot}"
    );
    assert_eq!(snapshot["aggregates"]["finished_repetitions"], 1);

    // The run's own report write lands: the publication watch flips the axis
    // to the publisher's exact pointer identity.
    let (generation, manifest_sha256) = write_publication(&fixture.dir, 0);
    let snapshot = poll_snapshot(port, run_id, |snapshot| {
        snapshot["final_report"]["status"] == "available"
    });
    assert_eq!(
        snapshot["final_report"]["generation"].as_u64(),
        Some(generation),
        "the projected generation is the publisher's: {snapshot}"
    );
    assert_eq!(
        snapshot["final_report"]["sha256"].as_str(),
        Some(manifest_sha256.as_str()),
        "the projected digest is the manifest's: {snapshot}"
    );
    // Reconciliation: the completed live row never vanished — the trial
    // keeps its committed classification under the same identity.
    assert_eq!(snapshot["aggregates"]["finished_repetitions"], 1);
    assert_eq!(snapshot["aggregates"]["scored"], 1);
    let row = &snapshot["repetitions"][0];
    assert_eq!(row["repetition"]["task_id"], "task-1");
    assert_eq!(row["state"]["state"], "finished");
    assert_eq!(row["state"]["classification"]["kind"], "scored");
    assert_eq!(row["state"]["classification"]["passed"], true);
}

/// A retained run whose report already published: one verified read at
/// construction projects the authoritative identity into the first snapshot
/// (no drain runs for a durably closed run).
#[cfg(unix)]
#[test]
fn a_retained_run_projects_the_publication_read_at_construction() {
    let temp = tempfile::tempdir().expect("tempdir");
    let fixture = write_repair_run_dir(temp.path());
    let (generation, manifest_sha256) = write_publication(&fixture.dir, 0);
    let run_id = fixture.plan_digest.clone();
    let server = EvalWebServer::for_retained_run(WebBind::default(), &fixture.dir)
        .expect("the retained run serves");
    let port = port_of(&server);
    let snapshot = poll_snapshot(port, &run_id, |snapshot| {
        snapshot["final_report"]["status"] == "available"
    });
    assert_eq!(
        snapshot["final_report"]["generation"].as_u64(),
        Some(generation)
    );
    assert_eq!(
        snapshot["final_report"]["sha256"].as_str(),
        Some(manifest_sha256.as_str())
    );
    assert_eq!(snapshot["execution"]["status"], "finished");
    assert_eq!(snapshot["aggregates"]["finished_repetitions"], 1);
    assert_eq!(snapshot["aggregates"]["scored"], 1);
}

/// A retained viewer following an unfinished run: the close and the run's
/// own publication arrive through the follow/watch machinery — the axis
/// flips from pending to the publisher's identity.
#[cfg(unix)]
#[test]
fn a_retained_follow_picks_up_the_publication_written_after_the_close() {
    let temp = tempfile::tempdir().expect("tempdir");
    let (fixture, mut journal) =
        begin_repair_run_dir(temp.path(), "suite-follow-handoff", &"1".repeat(64));
    let run_id = fixture.plan_digest.clone();
    let server = EvalWebServer::for_retained_run(WebBind::default(), &fixture.dir)
        .expect("the retained run serves");
    let port = port_of(&server);
    let snapshot = poll_snapshot(port, &run_id, |snapshot| {
        snapshot["aggregates"]["active_trials"].as_u64() == Some(1)
    });
    assert_eq!(snapshot["execution"]["status"], "unresolved");
    assert_eq!(snapshot["final_report"]["status"], "pending");

    finish_repair_journal(&mut journal, &fixture.trial);
    drop(journal);
    let (generation, manifest_sha256) = write_publication(&fixture.dir, 0);
    let snapshot = poll_snapshot(port, &run_id, |snapshot| {
        snapshot["execution"]["status"] == "finished"
            && snapshot["final_report"]["status"] == "available"
    });
    assert_eq!(
        snapshot["final_report"]["generation"].as_u64(),
        Some(generation)
    );
    assert_eq!(
        snapshot["final_report"]["sha256"].as_str(),
        Some(manifest_sha256.as_str())
    );
    assert_eq!(snapshot["aggregates"]["finished_repetitions"], 1);
}

/// Failure honesty of the finalization handoff: a publication that fails
/// verification presents `unavailable` with a typed reason and the live rows
/// are retained, never vanished; a repaired republication reconciles the
/// axis to the authoritative identity.
#[cfg(unix)]
#[test]
fn a_failed_publication_presents_unavailable_and_a_repair_reconciles() {
    let temp = tempfile::tempdir().expect("tempdir");
    let (fixture, journal) =
        begin_repair_run_dir(temp.path(), "suite-handoff-failed", &"1".repeat(64));
    drop(journal);
    // A publication whose manifest does not match its pointer: the fetch
    // fails integrity verification.
    write_publication(&fixture.dir, 0);
    std::fs::write(
        fixture
            .dir
            .join("public")
            .join("generations")
            .join("0.json"),
        b"{\"corrupted\":true}",
    )
    .expect("corrupt the manifest");
    let run_id = fixture.plan_digest.clone();
    let server = EvalWebServer::for_retained_run(WebBind::default(), &fixture.dir)
        .expect("the retained run serves");
    let port = port_of(&server);
    let snapshot = poll_snapshot(port, &run_id, |snapshot| {
        snapshot["final_report"]["status"] == "unavailable"
    });
    assert!(
        snapshot["final_report"]["reason"]["code"].is_string(),
        "the failure carries a typed reason: {snapshot}"
    );
    assert_eq!(
        snapshot["aggregates"]["active_trials"], 1,
        "the live rows are retained beside the failed fetch: {snapshot}"
    );
    assert_eq!(snapshot["execution"]["status"], "unresolved");

    // The operator's repaired republication reconciles the axis (the follow
    // watch keeps observing after a failed fetch).
    let (generation, manifest_sha256) = write_publication(&fixture.dir, 0);
    let snapshot = poll_snapshot(port, &run_id, |snapshot| {
        snapshot["final_report"]["status"] == "available"
    });
    assert_eq!(
        snapshot["final_report"]["generation"].as_u64(),
        Some(generation)
    );
    assert_eq!(
        snapshot["final_report"]["sha256"].as_str(),
        Some(manifest_sha256.as_str())
    );
}

/// Report-generation supersession (final aggregate replacement identifies
/// its report generation/digest): `eval
/// regrade --web` attaches the observer BEFORE the regrade replays every
/// earlier generation, so the replayed earlier close arms the
/// publication watch while the STILL-VALID pre-regrade publication is
/// current — the axis resolves at generation 0 before the regrade publishes
/// its own. The watch must keep observing past that first resolution: the
/// regrade's publication advances the atomic pointer to a newer ordinal over
/// the same run identity, and the served state advances 0 → 1. A later
/// publication over CHANGED projection inputs with no journal change (a new
/// rendering version) advances the pointer again (1 → 2) — the watch is the
/// only observer of the pointer, so it must never have stopped. (This probe
/// drives the watch mechanics with fabricated publications via
/// [`write_publication`]; the production publisher's own journey — including
/// its ordinal reuse for unchanged inputs — is covered by the
/// `write_report`-driven tests below.)
#[cfg(unix)]
#[test]
fn a_regrades_republication_supersedes_the_resolved_report_generation() {
    let temp = tempfile::tempdir().expect("tempdir");
    let (fixture, mut journal) =
        begin_repair_run_dir(temp.path(), "suite-regrade-handoff", &"1".repeat(64));
    finish_repair_journal(&mut journal, &fixture.trial);
    drop(journal);
    // The pre-regrade report: generation 0, published before the regrade
    // attaches its observer.
    let (generation0, manifest_sha256_0) = write_publication(&fixture.dir, 0);
    let run_id = "run-regrade-handoff";
    let clock = Arc::new(SystemWallClock::new());
    let projector = Projector::new(
        aiperf_eval::model::observe::identity::RunIdentity {
            run_id: run_id.to_owned(),
            deployment: None,
        },
        ObservationEpoch(0),
        live_capabilities(),
        clock,
    )
    .expect("the test run identity satisfies the bounds");
    let queue = Arc::new(BoundedObservationQueue::new());
    let (channel, receiver) = aiperf_eval::runs::scheduler::frame_channel::FrameChannel::new(
        aiperf_eval::runs::scheduler::frame_channel::FRAME_CHANNEL_CAPACITY,
    );
    let server = EvalWebServer::for_live_run(
        WebBind::default(),
        run_id.to_owned(),
        Arc::new(tokio::sync::Mutex::new(projector)),
        queue.clone(),
        receiver,
        &channel,
        Some(LiveRepairSource {
            run_dir: &fixture.dir,
            plan_digest: &fixture.plan_digest,
        }),
    )
    .expect("the server binds on loopback");
    let port = port_of(&server);

    // The regrade's replay of the CLOSED earlier generation: the replayed
    // close arms the watch and the still-valid pre-regrade publication
    // resolves the axis at generation 0.
    queue.emit(seed_draft(run_id, &fixture.trial, fixture.concurrency));
    queue.emit(opened(run_id, 0));
    queue.emit(started(run_id, 1, &fixture.trial));
    queue.emit(finished(run_id, 2, &fixture.trial));
    queue.emit(closed(run_id, 3));
    let snapshot = poll_snapshot(port, run_id, |snapshot| {
        snapshot["final_report"]["status"] == "available"
    });
    assert_eq!(
        snapshot["final_report"]["generation"].as_u64(),
        Some(generation0),
        "the pre-regrade publication resolves first: {snapshot}"
    );
    assert_eq!(
        snapshot["final_report"]["sha256"].as_str(),
        Some(manifest_sha256_0.as_str())
    );

    // The regrade executes a NEW journal generation (its own open and durable
    // close) and publishes its own report: the pointer advances to
    // generation 1 over the same run identity.
    create_repair_generation(&fixture.dir, 1, &fixture.plan_digest, true);
    queue.emit(opened_in_generation(run_id, 1, 0));
    queue.emit(closed_in_generation(run_id, 1, 1));
    let (generation1, manifest_sha256_1) = write_publication(&fixture.dir, 1);
    assert_ne!(
        manifest_sha256_1, manifest_sha256_0,
        "the generations are distinct publications"
    );
    let snapshot = poll_snapshot(port, run_id, |snapshot| {
        snapshot["final_report"]["generation"].as_u64() == Some(generation1)
    });
    assert_eq!(
        snapshot["final_report"]["status"], "available",
        "the regrade's publication supersedes: {snapshot}"
    );
    assert_eq!(
        snapshot["final_report"]["sha256"].as_str(),
        Some(manifest_sha256_1.as_str()),
        "the served digest is the regrade's manifest: {snapshot}"
    );
    // The earlier row never vanishes beside the replacing identity.
    assert_eq!(snapshot["aggregates"]["finished_repetitions"], 1);
    assert_eq!(snapshot["aggregates"]["scored"], 1);

    // A journal-free pointer advance (changed projection inputs, e.g. a new
    // rendering version — fabricated here): the still-armed watch observes
    // generation 2.
    let (generation2, manifest_sha256_2) = write_publication(&fixture.dir, 2);
    let snapshot = poll_snapshot(port, run_id, |snapshot| {
        snapshot["final_report"]["generation"].as_u64() == Some(generation2)
    });
    assert_eq!(snapshot["final_report"]["status"], "available");
    assert_eq!(
        snapshot["final_report"]["sha256"].as_str(),
        Some(manifest_sha256_2.as_str()),
        "a journal-free republication still supersedes: {snapshot}"
    );
}

/// The production completion path publishes the finalization handoff:
/// `write_report` — the shared ending of `eval run`/`resume`/`regrade` and
/// the `eval report` leaf — runs the journal-authoritative publication
/// pipeline beneath the writer lock, so a real local run's report axis
/// resolves from a verified publication instead of pending forever. No
/// fabrication: the only `public/` content in this probe is what the
/// production path wrote.
#[cfg(unix)]
#[test]
fn the_production_report_write_publishes_the_generation_the_watch_serves() {
    let temp = tempfile::tempdir().expect("tempdir");
    let (fixture, mut journal) =
        begin_repair_run_dir(temp.path(), "suite-production-publish", &"1".repeat(64));
    finish_repair_journal(&mut journal, &fixture.trial);
    drop(journal);
    let run_id = "run-production-publish";
    let clock = Arc::new(SystemWallClock::new());
    let projector = Projector::new(
        aiperf_eval::model::observe::identity::RunIdentity {
            run_id: run_id.to_owned(),
            deployment: None,
        },
        ObservationEpoch(0),
        live_capabilities(),
        clock,
    )
    .expect("the test run identity satisfies the bounds");
    let queue = Arc::new(BoundedObservationQueue::new());
    let (channel, receiver) = aiperf_eval::runs::scheduler::frame_channel::FrameChannel::new(
        aiperf_eval::runs::scheduler::frame_channel::FRAME_CHANNEL_CAPACITY,
    );
    let server = EvalWebServer::for_live_run(
        WebBind::default(),
        run_id.to_owned(),
        Arc::new(tokio::sync::Mutex::new(projector)),
        queue.clone(),
        receiver,
        &channel,
        Some(LiveRepairSource {
            run_dir: &fixture.dir,
            plan_digest: &fixture.plan_digest,
        }),
    )
    .expect("the server binds on loopback");
    let port = port_of(&server);

    queue.emit(seed_draft(run_id, &fixture.trial, fixture.concurrency));
    queue.emit(opened(run_id, 0));
    queue.emit(started(run_id, 1, &fixture.trial));
    queue.emit(finished(run_id, 2, &fixture.trial));
    queue.emit(closed(run_id, 3));
    let snapshot = poll_snapshot(port, run_id, |snapshot| {
        snapshot["execution"]["status"] == "finished"
    });
    assert_eq!(
        snapshot["final_report"]["status"], "pending",
        "the durable close never invents the report: {snapshot}"
    );

    // The PRODUCTION completion path (the finish_eval_run/`eval report` seam).
    let outcome = aiperf_eval::runs::reporting::write_report(&fixture.dir)
        .expect("the production report write");
    assert!(outcome.json_path.is_file() && outcome.markdown_path.is_file());
    let published = aiperf_eval::runs::reporting::generation::read_current(&fixture.dir)
        .expect("the production publication verifies");
    assert_eq!(
        published.pointer.generation, 0,
        "the first publication reserves ordinal 0"
    );

    // The armed watch serves the production publication's exact identity.
    let snapshot = poll_snapshot(port, run_id, |snapshot| {
        snapshot["final_report"]["status"] == "available"
    });
    assert_eq!(
        snapshot["final_report"]["generation"].as_u64(),
        Some(published.pointer.generation),
        "the served generation is the production pointer's: {snapshot}"
    );
    assert_eq!(
        snapshot["final_report"]["sha256"].as_str(),
        Some(published.pointer.manifest_sha256.as_str()),
        "the served digest is the production manifest's: {snapshot}"
    );
    assert_eq!(snapshot["aggregates"]["finished_repetitions"], 1);

    // The publisher's idempotence: an unchanged re-run reuses the reserved
    // ordinal — the pointer's identity does not advance.
    aiperf_eval::runs::reporting::write_report(&fixture.dir)
        .expect("the unchanged re-run succeeds");
    let republished = aiperf_eval::runs::reporting::generation::read_current(&fixture.dir)
        .expect("the republication verifies");
    assert_eq!(
        republished.pointer, published.pointer,
        "unchanged projection inputs reuse the reserved ordinal"
    );
}

/// Production supersession: generation 0 published by the production
/// completion path resolves the attached server's report axis; the regrade's
/// new journal generation and its own completion publish advance the served
/// state 0 → 1 — no fabricated publication anywhere.
#[cfg(unix)]
#[test]
fn a_regrade_published_through_the_production_path_supersedes_the_served_generation() {
    let temp = tempfile::tempdir().expect("tempdir");
    let (fixture, mut journal) =
        begin_repair_run_dir(temp.path(), "suite-production-regrade", &"1".repeat(64));
    finish_repair_journal(&mut journal, &fixture.trial);
    drop(journal);
    // The pre-regrade completion publishes generation 0 through the
    // production path.
    aiperf_eval::runs::reporting::write_report(&fixture.dir).expect("the pre-regrade report write");
    let generation0 = aiperf_eval::runs::reporting::generation::read_current(&fixture.dir)
        .expect("the pre-regrade publication verifies")
        .pointer;
    assert_eq!(generation0.generation, 0);

    let run_id = "run-production-regrade";
    let clock = Arc::new(SystemWallClock::new());
    let projector = Projector::new(
        aiperf_eval::model::observe::identity::RunIdentity {
            run_id: run_id.to_owned(),
            deployment: None,
        },
        ObservationEpoch(0),
        live_capabilities(),
        clock,
    )
    .expect("the test run identity satisfies the bounds");
    let queue = Arc::new(BoundedObservationQueue::new());
    let (channel, receiver) = aiperf_eval::runs::scheduler::frame_channel::FrameChannel::new(
        aiperf_eval::runs::scheduler::frame_channel::FRAME_CHANNEL_CAPACITY,
    );
    let server = EvalWebServer::for_live_run(
        WebBind::default(),
        run_id.to_owned(),
        Arc::new(tokio::sync::Mutex::new(projector)),
        queue.clone(),
        receiver,
        &channel,
        Some(LiveRepairSource {
            run_dir: &fixture.dir,
            plan_digest: &fixture.plan_digest,
        }),
    )
    .expect("the server binds on loopback");
    let port = port_of(&server);

    // The regrade's replay of the closed earlier generation resolves the
    // still-valid pre-regrade publication first.
    queue.emit(seed_draft(run_id, &fixture.trial, fixture.concurrency));
    queue.emit(opened(run_id, 0));
    queue.emit(started(run_id, 1, &fixture.trial));
    queue.emit(finished(run_id, 2, &fixture.trial));
    queue.emit(closed(run_id, 3));
    let snapshot = poll_snapshot(port, run_id, |snapshot| {
        snapshot["final_report"]["status"] == "available"
    });
    assert_eq!(
        snapshot["final_report"]["generation"].as_u64(),
        Some(0),
        "the pre-regrade publication resolves first: {snapshot}"
    );

    // The regrade's own generation and completion: the new journal prefix
    // changes the projection inputs, so the production path publishes under
    // a NEWER ordinal and the served state advances 0 → 1.
    create_repair_generation(&fixture.dir, 1, &fixture.plan_digest, true);
    queue.emit(opened_in_generation(run_id, 1, 0));
    queue.emit(closed_in_generation(run_id, 1, 1));
    aiperf_eval::runs::reporting::write_report(&fixture.dir).expect("the regrade's report write");
    let generation1 = aiperf_eval::runs::reporting::generation::read_current(&fixture.dir)
        .expect("the regrade publication verifies")
        .pointer;
    assert_eq!(
        generation1.generation, 1,
        "the regrade's changed lineage publishes under a newer ordinal"
    );
    assert_ne!(generation1.manifest_sha256, generation0.manifest_sha256);

    let snapshot = poll_snapshot(port, run_id, |snapshot| {
        snapshot["final_report"]["generation"].as_u64() == Some(1)
    });
    assert_eq!(
        snapshot["final_report"]["status"], "available",
        "the regrade's production publication supersedes: {snapshot}"
    );
    assert_eq!(
        snapshot["final_report"]["sha256"].as_str(),
        Some(generation1.manifest_sha256.as_str()),
        "the served digest is the regrade's manifest: {snapshot}"
    );
    assert_eq!(snapshot["aggregates"]["finished_repetitions"], 1);
    assert_eq!(snapshot["aggregates"]["scored"], 1);
}

/// Failed supersession never presents the older publication as the current
/// final authority: generation 0's verified
/// publication resolves the axis, then the regrade's journal generation
/// closes while its own publication never lands (the fabricated end-state of
/// a failed republication — the pointer stays on the older ordinal). The
/// established artifact lags the durably closed lineage and must present
/// `stale` — viewable with its verified identity, never the current final
/// report — and the covering republication resolves the axis back to
/// `available`.
#[cfg(unix)]
#[test]
fn a_failed_republication_presents_the_older_publication_as_stale_never_current() {
    let temp = tempfile::tempdir().expect("tempdir");
    let (fixture, mut journal) =
        begin_repair_run_dir(temp.path(), "suite-stale-handoff", &"1".repeat(64));
    finish_repair_journal(&mut journal, &fixture.trial);
    drop(journal);
    // Generation 0's publication covers journal generation 0 (written before
    // the regrade's journal exists).
    let (generation0, manifest_sha256_0) = write_publication(&fixture.dir, 0);
    let run_id = "run-stale-handoff";
    let clock = Arc::new(SystemWallClock::new());
    let projector = Projector::new(
        aiperf_eval::model::observe::identity::RunIdentity {
            run_id: run_id.to_owned(),
            deployment: None,
        },
        ObservationEpoch(0),
        live_capabilities(),
        clock,
    )
    .expect("the test run identity satisfies the bounds");
    let queue = Arc::new(BoundedObservationQueue::new());
    let (channel, receiver) = aiperf_eval::runs::scheduler::frame_channel::FrameChannel::new(
        aiperf_eval::runs::scheduler::frame_channel::FRAME_CHANNEL_CAPACITY,
    );
    let server = EvalWebServer::for_live_run(
        WebBind::default(),
        run_id.to_owned(),
        Arc::new(tokio::sync::Mutex::new(projector)),
        queue.clone(),
        receiver,
        &channel,
        Some(LiveRepairSource {
            run_dir: &fixture.dir,
            plan_digest: &fixture.plan_digest,
        }),
    )
    .expect("the server binds on loopback");
    let port = port_of(&server);

    queue.emit(seed_draft(run_id, &fixture.trial, fixture.concurrency));
    queue.emit(opened(run_id, 0));
    queue.emit(started(run_id, 1, &fixture.trial));
    queue.emit(finished(run_id, 2, &fixture.trial));
    queue.emit(closed(run_id, 3));
    let snapshot = poll_snapshot(port, run_id, |snapshot| {
        snapshot["final_report"]["status"] == "available"
    });
    assert_eq!(
        snapshot["final_report"]["generation"].as_u64(),
        Some(generation0),
        "generation 0 resolves as the current final report: {snapshot}"
    );

    // The regrade's journal generation opens and CLOSES, but its publication
    // never lands (the degraded end-state of a failed republication — e.g.
    // the publisher's ledger refused; the report documents exist but the
    // pointer never advanced). The established gen-0 artifact now lags the
    // durably closed lineage: the served axis presents `stale` with the
    // verified identity retained, never "available".
    create_repair_generation(&fixture.dir, 1, &fixture.plan_digest, true);
    queue.emit(opened_in_generation(run_id, 1, 0));
    queue.emit(closed_in_generation(run_id, 1, 1));
    let snapshot = poll_snapshot(port, run_id, |snapshot| {
        snapshot["final_report"]["status"] == "stale"
    });
    assert_eq!(
        snapshot["final_report"]["generation"].as_u64(),
        Some(generation0),
        "the stale axis keeps the verified artifact's identity: {snapshot}"
    );
    assert_eq!(
        snapshot["final_report"]["sha256"].as_str(),
        Some(manifest_sha256_0.as_str())
    );
    assert_eq!(
        snapshot["final_report"]["covered_journal_generation"].as_u64(),
        Some(0),
        "the stale axis reports the publication's coverage: {snapshot}"
    );
    assert_eq!(
        snapshot["final_report"]["latest_journal_generation"].as_u64(),
        Some(1),
        "the stale axis names the unpublished closed lineage: {snapshot}"
    );
    assert_eq!(snapshot["aggregates"]["finished_repetitions"], 1);

    // The covering republication (now binding both journal generations)
    // supersedes and resolves the axis to the current final report.
    let (generation1, manifest_sha256_1) = write_publication(&fixture.dir, 1);
    let snapshot = poll_snapshot(port, run_id, |snapshot| {
        snapshot["final_report"]["status"] == "available"
            && snapshot["final_report"]["generation"].as_u64() == Some(generation1)
    });
    assert_eq!(
        snapshot["final_report"]["sha256"].as_str(),
        Some(manifest_sha256_1.as_str()),
        "the covering publication resolves the staleness: {snapshot}"
    );
    assert_eq!(
        snapshot["final_report"]["covered_journal_generation"].as_u64(),
        Some(1)
    );
}

/// The retained run's committed view is a real `EvalJournalAuthority`: a
/// `ReportSnapshot` — the validated accepted journal prefix — admits a wire
/// `EvalRunEventV2` fact that agrees with the journal it was read from and
/// refuses one that contradicts it. This is the invariant
/// `aiperf_eval::model::wire::eval_run::event` documents, exercised over a
/// real retained run directory rather than a test double.
#[test]
fn the_retained_snapshot_refuses_a_wire_fact_contradicting_the_journal() {
    use aiperf_eval::model::wire::eval_run::event::{
        EVAL_RUN_PROTOCOL_VERSION, EvalJournalAuthority, EvalRunEventKindV2, EvalRunEventV2,
        EvalRunTrialFinishedV2, EvalRunTrialStageV2, JournalConflict,
    };
    use aiperf_eval::model::wire::trial::identity::TrialKey as Key;
    use aiperf_eval::model::wire::trial::stage::TrialStage;

    let temp = tempfile::tempdir().expect("tempdir");
    let (fixture, mut journal) =
        begin_repair_run_dir(temp.path(), "suite-authority", &"1".repeat(64));
    finish_repair_journal(&mut journal, &fixture.trial);
    drop(journal);
    let snapshot = aiperf_eval::runs::scheduler::progress::read_report_snapshot(&fixture.dir)
        .expect("the retained run reads");
    let attempt = Key {
        repetition: fixture.trial.clone(),
        trial_index: 0,
    };
    let finished = |journal_seq: u64, passed: bool| {
        EvalRunEventV2::TrialFinished(EvalRunTrialFinishedV2 {
            protocol_version: EVAL_RUN_PROTOCOL_VERSION,
            event: EvalRunEventKindV2::TrialFinished,
            sequence: 0,
            eval_run_id: fixture.plan_digest.clone(),
            generation: 0,
            observed_at_ns: 0,
            journal_seq: Some(journal_seq),
            revision: None,
            trial: attempt.clone(),
            classification: TrialClassification::Scored {
                passed,
                authority: ScoreAuthority::AiperfVerified,
            },
            reward: passed.then_some(1.0),
            record: RunRelativePath::new("records/p/verify-0/verification.json")
                .expect("a valid run-relative record path"),
            trajectory_sha256: None,
            stop: None,
            frozen_patch: false,
            session_retire_errors: 0,
            is_replayed: false,
        })
    };

    // The snapshot answers the authority's questions from the prefix alone.
    assert_eq!(snapshot.generation(), Some(0));
    assert!(snapshot.is_closed());
    assert_eq!(snapshot.planned_repetitions(), fixture.trials.as_slice());
    assert!(matches!(
        snapshot.committed_at(2),
        Some(EvalJournalEvent::TrialFinished { .. })
    ));
    assert!(snapshot.committed_at(9).is_none());

    // A fact agreeing with the committed terminal is admitted.
    finished(2, true)
        .admit(&snapshot)
        .expect("a fact agreeing with the committed terminal is admitted");
    // The journal committed a pass; a wire frame claiming a failure for the
    // same position cannot override it.
    assert_eq!(
        finished(2, false).admit(&snapshot),
        Err(JournalConflict::JournalFactMismatch {
            kind: "trial_finished",
            seq: 2,
        })
    );
    // Nor can it name a position the retained journal does not hold.
    assert_eq!(
        finished(9, true).admit(&snapshot),
        Err(JournalConflict::JournalPositionAbsent { seq: 9 })
    );
    // The durable close supersedes a provisional fact.
    let stage = EvalRunEventV2::TrialStage(EvalRunTrialStageV2 {
        protocol_version: EVAL_RUN_PROTOCOL_VERSION,
        event: EvalRunEventKindV2::TrialStage,
        sequence: 1,
        eval_run_id: fixture.plan_digest.clone(),
        generation: 0,
        observed_at_ns: 0,
        journal_seq: None,
        revision: Some(1),
        trial: attempt,
        stage: TrialStage::Agent,
    });
    assert_eq!(
        stage.admit(&snapshot),
        Err(JournalConflict::ProvisionalAfterClose {
            kind: "trial_stage",
        })
    );
}

// ---------------------------------------------------------------------------
// The single-trial (direct-terminal) presenter adapter and the
// static-run origin bridge (a fresh client's snapshot boundary sits above the
// admission replay; the window-only evidence publications must still reach
// it).
// ---------------------------------------------------------------------------

/// A direct-terminal run directory built through the REAL terminal writers:
/// the strict plan via `write_terminal_plan` over the external-driver test
/// association fixture, and — when `closure` is armed — the canonical typed
/// `trial.json` at the plan's own trial coordinates. `capture` adds the
/// frozen patch and the phase-end capture artifacts the admission mint
/// publishes; a terminal trial never holds a native trajectory or standard
/// records, and the fixture keeps them honestly absent.
fn write_terminal_run_dir(
    parent: &std::path::Path,
    verification: aiperf_eval::model::wire::trial::record::VerifyRecord,
    disposition: Option<&str>,
    capture: bool,
) -> (std::path::PathBuf, String, TrialKey) {
    use aiperf_eval::execution::contracts::terminal_identity::test_support::terminal_association_fixture;
    use aiperf_eval::runs::run_plan::terminal::{TerminalPlanInputs, TerminalPlanSource};
    let dir = parent.join("terminal-run");
    std::fs::create_dir(&dir).expect("create the terminal run directory");
    let (imported, association) = terminal_association_fixture(false);
    let source = TerminalPlanSource {
        name: "private/fixture".to_owned(),
        ordinal: 0,
        dataset_name: String::new(),
        lock_sha256: String::new(),
        selection_sha256: String::new(),
        harbor_sha256: String::new(),
        source_digest: imported.report.source_digest.clone(),
        normalized_package_digest: imported.report.normalized_digest.clone(),
    };
    let plan = aiperf_eval::runs::run_plan::terminal::write_terminal_plan(
        &dir,
        TerminalPlanInputs {
            configuration_schema: "aiperf.eval/1".into(),
            source,
            is_public: false,
            policy: association.policy,
            runtime: association.runtime,
            trial: association.trial,
            input_archive: None,
        },
    )
    .expect("write the terminal plan");
    let attempt = plan.fields().trial_key.clone();
    let run_id = format!(
        "{:x}",
        sha2::Sha256::digest(std::fs::read(dir.join("plan.json")).expect("read the plan"))
    );
    if let Some(disposition) = disposition {
        let trial_dir = dir.join(attempt.directory().as_str());
        std::fs::create_dir_all(&trial_dir).expect("create the attempt directory");
        let terminal = aiperf_eval::model::wire::external_agent::ExternalTerminalRecord::new(
            aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(b"fixture-session"),
            aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(b"fixture-receipt"),
            aiperf_eval::model::wire::task::runtime::OwnedTaskIdentity {
                task_id: "task-dispatch".into(),
                backend: "fixture".into(),
                site: "local-fixture".into(),
                resource: "task".into(),
                generation: "generation-1".into(),
                container_generation: None,
                container: "task".into(),
                image: "fixture@sha256:identity".into(),
            },
            "fixture-command".to_owned(),
            aiperf_eval::model::wire::task::runtime::CommandState::Exited { exit_code: 0 },
        )
        .expect("a valid external terminal record");
        // The recorded disposition must equal the record's own derivation
        // (`from_original`: interrupted, else a failed verification is the
        // infrastructure disposition), or the record's own validation
        // refuses it.
        let mut closure = serde_json::json!({
            "task_id": attempt.repetition.task_id,
            "repetition_index": attempt.repetition.repetition_index,
            "trial_index": attempt.trial_index,
            "stop": null,
            "counters": null,
            "ledger": null,
            "trajectory": null,
            "clock": { "domain": "virtual" },
            "external_terminal": serde_json::to_value(&terminal).expect("terminal serializes"),
            "sandbox": {
                "verify": "authored",
                "verifier_egress": "authored",
                "verifier_network": "public",
                "egress_assertion": "enforced",
                "agent_network": "public"
            },
            "image_id": null,
            "verification": serde_json::to_value(&verification).expect("verification serializes"),
            "reward": verification.reward(),
            "teardown_errors": [],
            "leaked_environments": 0,
            "agent_kind": "external",
            "capture": "missing",
            "model_metrics": "absent",
            "artifacts": [],
            "completion": {
                "schema": "aiperf.eval.terminal-completion/1",
                "disposition": disposition
            }
        });
        if capture {
            closure["patch"] = serde_json::json!({
                "path": "patch.diff",
                "bytes": "diff --git a/x b/x\n".len(),
                "sha256": "0".repeat(64)
            });
        }
        let closure: aiperf_eval::execution::contracts::terminal_result::TerminalTrialRecord =
            serde_json::from_value(closure).expect("the closure fixture parses");
        closure.validate().expect("the closure fixture validates");
        std::fs::write(
            trial_dir.join("trial.json"),
            serde_json::to_vec_pretty(&closure).expect("the closure serializes"),
        )
        .expect("write the closure");
        if capture {
            std::fs::write(trial_dir.join("patch.diff"), "diff --git a/x b/x\n")
                .expect("write the frozen patch");
            crate::eval_evidence_fixture::write_capture_artifacts(&trial_dir);
        }
    }
    (dir, run_id, attempt)
}

/// A verified-completed terminal closure fixture (reward 1.0).
fn verified_terminal_closure() -> aiperf_eval::model::wire::trial::record::VerifyRecord {
    aiperf_eval::model::wire::trial::record::VerifyRecord::Verified {
        metrics: std::collections::BTreeMap::from([("reward".to_owned(), 1.0)]),
        exit_status: 0,
        apply: aiperf_eval::model::wire::trial::record::PatchApply::Artifacts,
        reward_digest: "original".to_owned(),
        is_reward_json: true,
    }
}

/// The terminal view of a validated closure: the seeded membership
/// is exactly the plan's single trial (never inferred), the closure's
/// terminal projects under committed-lifecycle authority, the execution axis
/// is `finished` (the closure is the durable close on this route), the report
/// axis is the typed not-configured `unavailable` (the terminal route
/// publishes no eval run report — never `pending` on a static run), and the
/// capability map advertises only the closure-backed axes.
#[test]
fn a_terminal_run_views_its_validated_closure() {
    let temp = tempfile::tempdir().expect("tempdir");
    let (dir, run_id, attempt) = write_terminal_run_dir(
        temp.path(),
        verified_terminal_closure(),
        Some("completed"),
        false,
    );
    // The `eval view` router classifies the terminal plan and serves the
    // presenter adapter.
    let server =
        EvalWebServer::for_view_run(WebBind::default(), &dir).expect("the terminal run serves");
    let port = port_of(&server);
    let snapshot = poll_snapshot(port, &run_id, |snapshot| {
        snapshot["execution"]["status"].as_str() == Some("finished")
    });
    assert_eq!(snapshot["run"]["run_id"].as_str(), Some(run_id.as_str()));
    assert_eq!(snapshot["aggregates"]["requested_repetitions"], 1);
    assert_eq!(snapshot["aggregates"]["finished_repetitions"], 1);
    assert_eq!(snapshot["aggregates"]["pending_repetitions"], 0);
    assert_eq!(snapshot["latest_generation_complete"], true);
    let trials = snapshot["repetitions"].as_array().expect("the trial page");
    assert_eq!(
        trials.len(),
        1,
        "exactly the plan's single trial: {trials:?}"
    );
    let row = &trials[0];
    assert_eq!(
        row["repetition"]["task_id"].as_str().expect("task id"),
        attempt.repetition.task_id
    );
    assert_eq!(
        row["repetition"]["endpoint_profile_id"],
        attempt.repetition.endpoint_profile_id.as_str()
    );
    assert_eq!(row["state"]["state"], "finished");
    assert_eq!(row["state"]["classification"]["kind"], "scored");
    assert_eq!(row["state"]["classification"]["passed"], true);
    // The closure-derived lifecycle names its own authority — never
    // `committed_lifecycle` where no journal exists — and the journal
    // high-water stays absent.
    assert_eq!(row["state"]["authority"], "closure_lifecycle");
    assert!(snapshot["journal"].is_null(), "{snapshot}");
    // The report axis: the typed not-configured unavailability, never a
    // permanent pending.
    assert_eq!(snapshot["final_report"]["status"], "unavailable");
    assert_eq!(snapshot["final_report"]["reason"]["code"], "not_configured");
    // The capability map: closure-backed lifecycle available under its own
    // honest label; the journal-backed lifecycle is unsupported on this
    // journal-less route; the live-only classes unsupported by the agent
    // kind; no native trajectory.
    let capabilities = &snapshot["capabilities"];
    assert_eq!(capabilities["closure_lifecycle"]["status"], "available");
    assert_eq!(capabilities["committed_lifecycle"]["status"], "unsupported");
    for capability in [
        "settled_model_calls",
        "live_model_tool_spans",
        "token_deltas",
        "final_trajectory",
    ] {
        assert_eq!(
            capabilities[capability]["status"], "unsupported",
            "{capability} is honestly unsupported: {capabilities}"
        );
    }
    assert_eq!(capabilities["final_report"]["status"], "unavailable");
    // The static run bridges nothing new after the snapshot: a fresh client
    // at the snapshot boundary receives only heartbeats.
    let revision = snapshot["snapshot_revision"].as_u64().expect("a revision");
    let (mut socket, handshake) = ws_connect(
        port,
        &format!("/api/v1/eval-observe/runs/{run_id}/ws?epoch=0&revision={revision}"),
        Some(&format!("http://127.0.0.1:{port}")),
    );
    assert_eq!(handshake.status, 101, "{handshake:?}");
    let frames = ws_read_until(&mut socket, Duration::from_secs(10), "\"heartbeat\"");
    assert!(
        frames
            .iter()
            .all(|frame| frame["frame"] != "resync_required"),
        "the fresh client bridges without a resync: {frames:?}"
    );
    ws_send_frame(&mut socket, 0x8, &[]);
}

/// The handoff: a fresh `eval view` client of a CLOSED run bootstraps from
/// the snapshot, which cannot carry the window-only admission-time evidence
/// publications — the static run's subscription bridge replays from the
/// projection's origin, so the minted references still arrive (and the
/// client's idempotent fold accepts them below its snapshot boundary). The
/// published phase-end reference then serves through the evidence route.
#[cfg(unix)]
#[test]
fn a_closed_terminal_run_bridges_its_admission_evidence_publication() {
    let temp = tempfile::tempdir().expect("tempdir");
    let (dir, run_id, _attempt) = write_terminal_run_dir(
        temp.path(),
        verified_terminal_closure(),
        Some("completed"),
        true,
    );
    let server =
        EvalWebServer::for_view_run(WebBind::default(), &dir).expect("the terminal run serves");
    let port = port_of(&server);
    let snapshot = poll_snapshot(port, &run_id, |snapshot| {
        snapshot["execution"]["status"].as_str() == Some("finished")
    });
    // The snapshot carries no evidence-reference state (window-only by
    // contract); the bridge must deliver the admission-time publication.
    let revision = snapshot["snapshot_revision"].as_u64().expect("a revision");
    let (mut socket, handshake) = ws_connect(
        port,
        &format!("/api/v1/eval-observe/runs/{run_id}/ws?epoch=0&revision={revision}"),
        Some(&format!("http://127.0.0.1:{port}")),
    );
    assert_eq!(handshake.status, 101, "{handshake:?}");
    let frames = ws_read_until(
        &mut socket,
        Duration::from_secs(10),
        "trial_evidence_published",
    );
    let publication = frames
        .iter()
        .filter(|frame| frame["frame"] == "event")
        .map(|frame| &frame["envelope"])
        .find(|envelope| envelope["kind"] == "trial_evidence_published")
        .expect("the admission-minted publication bridges to a fresh client");
    assert_eq!(publication["authority"], "validated_artifact");
    let refs = &publication["evidence_refs"];
    for key in ["patch", "external_transcript"] {
        assert!(
            refs[key]
                .as_str()
                .is_some_and(|reference| reference.starts_with("ev1.")),
            "the closure's terminal publishes {key}: {refs}"
        );
    }
    // A terminal trial holds no native trajectory, records, or verify
    // generation: absent, never fabricated.
    for key in ["trajectory", "records", "raw_capture"] {
        assert!(
            refs.get(key).is_none(),
            "{key} is honestly absent on the terminal route: {refs}"
        );
    }
    assert!(
        refs["verification"]
            .as_object()
            .is_none_or(|map| map.is_empty()),
        "no verify generations on the terminal route: {refs}"
    );
    // The published reference is the route's capability: it serves.
    let patch = refs["patch"].as_str().expect("patch ref");
    let response = evidence_get(port, &run_id, patch, "");
    assert_eq!(response.status, 200, "{response:?}");
    let page: serde_json::Value = serde_json::from_slice(&response.body).expect("JSON");
    assert!(
        page["content"]
            .as_str()
            .is_some_and(|content| content.contains("diff --git")),
        "the patch evidence serves its bytes: {page}"
    );
    ws_send_frame(&mut socket, 0x8, &[]);
}

/// A terminal run whose closure was never written (or was interrupted before
/// publication) presents Unresolved — never Finished: the seeded trial stays
/// pending and no terminal is fabricated.
#[test]
fn a_terminal_run_without_a_closure_presents_unresolved_never_finished() {
    let temp = tempfile::tempdir().expect("tempdir");
    let (dir, run_id, attempt) =
        write_terminal_run_dir(temp.path(), verified_terminal_closure(), None, false);
    let server =
        EvalWebServer::for_view_run(WebBind::default(), &dir).expect("the terminal run serves");
    let port = port_of(&server);
    let snapshot = poll_snapshot(port, &run_id, |snapshot| {
        snapshot["execution"]["status"].as_str() == Some("unresolved")
    });
    assert_eq!(snapshot["aggregates"]["requested_repetitions"], 1);
    assert_eq!(snapshot["aggregates"]["finished_repetitions"], 0);
    assert_eq!(snapshot["aggregates"]["pending_repetitions"], 1);
    let trials = snapshot["repetitions"].as_array().expect("the trial page");
    assert_eq!(trials.len(), 1);
    assert_eq!(trials[0]["state"]["state"], "pending");
    assert_eq!(
        trials[0]["repetition"]["task_id"]
            .as_str()
            .expect("task id"),
        attempt.repetition.task_id
    );
    assert_eq!(snapshot["final_report"]["status"], "unavailable");
}

/// An interrupted closure is the run's recorded disposition — the trial's
/// terminal projects as excluded/cancelled (the closure exists), but the
/// execution axis stays Unresolved: a recorded interruption is not a durable
/// complete close.
#[test]
fn an_interrupted_terminal_closure_never_presents_finished() {
    let temp = tempfile::tempdir().expect("tempdir");
    let (dir, run_id, _attempt) = write_terminal_run_dir(
        temp.path(),
        aiperf_eval::model::wire::trial::record::VerifyRecord::NotRun {},
        Some("interrupted"),
        false,
    );
    let server =
        EvalWebServer::for_view_run(WebBind::default(), &dir).expect("the terminal run serves");
    let port = port_of(&server);
    let snapshot = poll_snapshot(port, &run_id, |snapshot| {
        snapshot["execution"]["status"].as_str() == Some("unresolved")
    });
    let trials = snapshot["repetitions"].as_array().expect("the trial page");
    assert_eq!(trials.len(), 1);
    assert_eq!(trials[0]["state"]["state"], "finished");
    assert_eq!(trials[0]["state"]["classification"]["kind"], "excluded");
    assert_eq!(trials[0]["state"]["classification"]["reason"], "cancelled");
}

/// A terminal admission refusal is excluded from the scored denominators, but
/// the run's closure is not an affirmative clean close. The report and the
/// dashboard lifecycle must agree on the same artifact: incomplete, one
/// excluded trial, and no infrastructure-failure count.
#[test]
fn a_clean_admission_refusal_stays_incomplete_in_report_and_dashboard() {
    use aiperf_eval::model::report::classification::{
        AdmissionFailure, ExclusionReason, TrialClassification,
    };
    use aiperf_eval::model::wire::trial::record::{StageFailure, VerifyRecord};
    use aiperf_eval::model::wire::trial::stage::TrialStage;
    let temp = tempfile::tempdir().expect("tempdir");
    let (dir, run_id, _attempt) = write_terminal_run_dir(
        temp.path(),
        VerifyRecord::Failed(StageFailure {
            stage: TrialStage::Provision,
            reason: "admission refused".to_owned(),
            admission: Some(AdmissionFailure::Refused),
        }),
        Some("infrastructure_failed"),
        false,
    );
    // The dashboard's lifecycle close is disposition-derived: an
    // `infrastructure_failed` closure is not an affirmative clean close.
    let server =
        EvalWebServer::for_view_run(WebBind::default(), &dir).expect("the terminal run serves");
    let port = port_of(&server);
    let snapshot = poll_snapshot(port, &run_id, |snapshot| {
        snapshot["execution"]["status"].as_str() == Some("finished")
    });
    assert_eq!(snapshot["latest_generation_complete"], false);
    let trials = snapshot["repetitions"].as_array().expect("the trial page");
    assert_eq!(trials.len(), 1);
    assert_eq!(trials[0]["state"]["state"], "finished");
    assert_eq!(trials[0]["state"]["classification"]["kind"], "excluded");
    assert_eq!(
        trials[0]["state"]["classification"]["reason"],
        "admission_refused"
    );
    // The report reader on the same artifact reaches the same closure.
    let run = aiperf_eval::runs::reporting::reader::read_run_dir(&dir).unwrap();
    let (profile_id, profile) = run.profiles.iter().next().expect("one profile");
    let repetition = &profile.tasks[0].repetitions[0];
    assert_eq!(
        repetition.classification,
        TrialClassification::Excluded {
            reason: ExclusionReason::AdmissionRefused,
        }
    );
    aiperf_eval::runs::reporting::write_report(&dir).unwrap();
    let report: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("report.json")).unwrap()).unwrap();
    let profile_report = &report["profiles"][profile_id.as_str()];
    assert_eq!(profile_report["complete"], false);
    assert_eq!(profile_report["completion"], "incomplete");
    assert_eq!(profile_report["excluded"], 1);
    assert_eq!(profile_report["infrastructure_failed"], 0);
}

/// A present-but-foreign or corrupt closure refuses admission closed (the
/// closure is the committed record on this route; a contradictory one is
/// never projected), and a terminal directory carrying retained suite inputs
/// contradicts the plan's ownership and refuses.
#[test]
fn a_terminal_run_with_a_foreign_closure_or_suite_inputs_refuses_admission() {
    let temp = tempfile::tempdir().expect("tempdir");
    let (dir, _run_id, attempt) = write_terminal_run_dir(
        temp.path(),
        verified_terminal_closure(),
        Some("completed"),
        false,
    );
    let trial_dir = dir.join(attempt.directory().as_str());

    // A closure whose coordinates contradict the plan's repetition coordinate.
    let path = trial_dir.join("trial.json");
    let bytes = std::fs::read(&path).expect("read the closure");
    let mut value: serde_json::Value = serde_json::from_slice(&bytes).expect("the closure parses");
    value["repetition_index"] = serde_json::json!(1);
    std::fs::write(&path, serde_json::to_vec(&value).expect("serialize")).expect("write");
    assert!(
        EvalWebServer::for_view_run(WebBind::default(), &dir).is_err(),
        "a foreign closure refuses admission"
    );

    // Corrupt closure bytes.
    std::fs::write(&path, b"{\"task_id\":").expect("write garbage");
    assert!(
        EvalWebServer::for_view_run(WebBind::default(), &dir).is_err(),
        "a corrupt closure refuses admission"
    );

    // A retained suite input contradicts the terminal plan's ownership.
    std::fs::write(&path, bytes).expect("restore the closure");
    std::fs::write(dir.join("journal.jsonl"), "").expect("write a foreign journal");
    assert!(
        EvalWebServer::for_view_run(WebBind::default(), &dir).is_err(),
        "a suite journal beside a terminal plan refuses admission"
    );
}

// ---------------------------------------------------------------------------
// Live single-trial attach: the terminal run's live `--web` arm — attach
// before execution, the driver's actual lifecycle streamed as provisional
// facts, and the run end's committed projection read back from the validated
// closure.
// ---------------------------------------------------------------------------

/// The live terminal attach's admission surface, BEFORE any execution effect:
/// the membership is exactly the plan's single trial (never inferred), the
/// run id binds the admitted plan bytes (the identity `eval view` derives
/// from the same bytes), the execution axis reads running, the capability
/// map is the retained arm's honest reduction, and the report axis is the
/// typed not-configured unavailable from the start (this route publishes no
/// suite report — never pending on a run that cannot publish).
#[test]
#[cfg(unix)]
fn a_live_terminal_attach_serves_the_seeded_membership_and_honest_capabilities() {
    let temp = tempfile::tempdir().expect("tempdir");
    let (dir, run_id, attempt) = write_terminal_run_dir(
        temp.path(),
        verified_terminal_closure(),
        Some("completed"),
        false,
    );
    let owner = aiperf_eval::runs::run_plan::ownership::DirectRunOwner::acquire(&dir)
        .expect("the terminal run root is acquirable");
    let attachment =
        aiperf::eval::web::TerminalLiveAttachment::attach(WebBind::default(), &owner, &attempt)
            .expect("the live terminal arm attaches before execution");
    let url = attachment.url().to_owned();
    let port = url
        .strip_prefix("http://127.0.0.1:")
        .and_then(|rest| rest.split('/').next())
        .and_then(|port| port.parse::<u16>().ok())
        .expect("the server URL carries a port");
    assert!(
        url.ends_with(&format!("/eval/{run_id}")),
        "the served run id binds the admitted plan bytes: {url}"
    );
    let snapshot = poll_snapshot(port, &run_id, |snapshot| {
        snapshot["aggregates"]["requested_repetitions"].as_u64() == Some(1)
    });
    assert_eq!(snapshot["run"]["run_id"].as_str(), Some(run_id.as_str()));
    // The membership is seeded and nothing has closed: a live run reads
    // running, never finished-on-arrival.
    assert_eq!(snapshot["execution"]["status"], "running");
    assert_eq!(snapshot["aggregates"]["requested_repetitions"], 1);
    assert_eq!(snapshot["aggregates"]["finished_repetitions"], 0);
    assert_eq!(snapshot["aggregates"]["pending_repetitions"], 1);
    let trials = snapshot["repetitions"].as_array().expect("the trial page");
    assert_eq!(
        trials.len(),
        1,
        "exactly the plan's single trial: {trials:?}"
    );
    assert_eq!(
        trials[0]["repetition"]["task_id"]
            .as_str()
            .expect("task id"),
        attempt.repetition.task_id
    );
    assert_eq!(trials[0]["state"]["state"], "pending");
    // The capability map is the honest reduction: the closure-backed
    // lifecycle is available under its own label; the journal-backed
    // lifecycle is unsupported on this journal-less route; the model axes
    // are unsupported by the agent kind (an external terminal agent produces
    // no native model or tool telemetry); the report axis is the typed
    // not-configured unavailable — on a live run too, never pending.
    let capabilities = &snapshot["capabilities"];
    assert_eq!(capabilities["closure_lifecycle"]["status"], "available");
    assert_eq!(capabilities["committed_lifecycle"]["status"], "unsupported");
    for capability in [
        "settled_model_calls",
        "live_model_tool_spans",
        "token_deltas",
        "final_trajectory",
    ] {
        assert_eq!(
            capabilities[capability]["status"], "unsupported",
            "{capability} is honestly unsupported: {capabilities}"
        );
    }
    assert_eq!(capabilities["final_report"]["status"], "unavailable");
    assert_eq!(snapshot["final_report"]["status"], "unavailable");
    assert_eq!(snapshot["final_report"]["reason"]["code"], "not_configured");
    // No journal exists on this route and none is claimed: the journal
    // high-water stays empty and the closure's mint waits for the run end.
    assert!(snapshot["journal"]["seq"].is_null(), "{snapshot}");
}

/// The live terminal arm's observation follows the driver's ACTUAL
/// lifecycle: the driver's stage boundaries stream as provisional live facts
/// over the wire (with the session's wall budget), and the run end's
/// committed projection — the validated closure, read back beneath the
/// owner's custody — finishes the run exactly as the retained view of the
/// same directory presents it.
#[test]
#[cfg(unix)]
fn a_live_terminal_run_streams_the_driver_lifecycle_and_finishes_from_the_closure() {
    let temp = tempfile::tempdir().expect("tempdir");
    let (dir, run_id, attempt) = write_terminal_run_dir(
        temp.path(),
        verified_terminal_closure(),
        Some("completed"),
        false,
    );
    let owner = aiperf_eval::runs::run_plan::ownership::DirectRunOwner::acquire(&dir)
        .expect("the terminal run root is acquirable");
    let attachment =
        aiperf::eval::web::TerminalLiveAttachment::attach(WebBind::default(), &owner, &attempt)
            .expect("the live terminal arm attaches before execution");
    let url = attachment.url().to_owned();
    let port = url
        .strip_prefix("http://127.0.0.1:")
        .and_then(|rest| rest.split('/').next())
        .and_then(|port| port.parse::<u16>().ok())
        .expect("the server URL carries a port");
    let observer = attachment.observer();

    // The driver's own boundaries, in order, exactly as `execute` reports
    // them (the executor seam's order is the eval-external-agent test's).
    // (`observer` is a `dyn TerminalRunObserver`; the trait needs no import.)
    // The Provision boundary is the execution's admission: the committed
    // start projects there (the trial's directory exists durably), so the
    // trial presents as a live row.
    use aiperf_eval::model::wire::trial::stage::TrialStage;
    observer.stage(TrialStage::Provision);
    observer.stage(TrialStage::Agent);
    observer.agent_session_opened(Some(std::time::Duration::from_secs(180)));
    observer.stage(TrialStage::Freeze);
    observer.stage(TrialStage::Verify);
    let snapshot = poll_snapshot(port, &run_id, |snapshot| {
        snapshot["live_trials"]
            .as_array()
            .and_then(|live| live.first().cloned())
            .and_then(|row| row["stage"].as_str().map(str::to_owned))
            .as_deref()
            == Some("verify")
    });
    let live = snapshot["live_trials"].as_array().expect("live rows");
    assert_eq!(
        live.len(),
        1,
        "exactly the plan's single live trial: {live:?}"
    );
    assert_eq!(
        live[0]["trial"]["repetition"]["task_id"],
        attempt.repetition.task_id
    );
    assert!(
        live[0]["started_at_ns"].as_i64().unwrap_or(0) > 0,
        "the committed admission stamped the trial's start: {live:?}"
    );
    // The committed start makes the trial active on the committed axis;
    // the repetition still reads pending until the closure's terminal.
    assert_eq!(snapshot["aggregates"]["active_trials"], 1);
    assert_eq!(snapshot["aggregates"]["finished_repetitions"], 0);
    assert_eq!(snapshot["execution"]["status"], "running");
    assert!(
        !snapshot["gaps"]
            .as_array()
            .is_some_and(|gaps| gaps.iter().any(|gap| gap["kind"] == "observation_dropped")),
        "the bounded transport lost nothing: {snapshot}"
    );

    // The run end: the committed terminal and the durable close project from
    // the VALIDATED closure (read back beneath the owner's custody) — never
    // from the driver's in-process state.
    attachment.finish(&owner);
    let snapshot = poll_snapshot(port, &run_id, |snapshot| {
        snapshot["execution"]["status"].as_str() == Some("finished")
    });
    assert_eq!(snapshot["aggregates"]["finished_repetitions"], 1);
    assert_eq!(snapshot["aggregates"]["scored"], 1);
    assert_eq!(snapshot["latest_generation_complete"], true);
    let trials = snapshot["repetitions"].as_array().expect("the trial page");
    assert_eq!(trials[0]["state"]["state"], "finished");
    assert_eq!(trials[0]["state"]["classification"]["kind"], "scored");
    assert_eq!(trials[0]["state"]["classification"]["passed"], true);
    // The journal-less route's durable lifecycle names its own authority —
    // never `committed_lifecycle` (no journal exists to repair from) — and
    // the journal high-water stays absent.
    assert_eq!(trials[0]["state"]["authority"], "closure_lifecycle");
    assert!(snapshot["journal"].is_null(), "{snapshot}");
    // The live end state is the retained view's admission state for the same
    // directory (the two presentations of one run are one projection). The
    // compared axes are the timeless ones: receipt timestamps legitimately
    // differ between two serving edges.
    let retained =
        EvalWebServer::for_view_run(WebBind::default(), &dir).expect("the retained view serves");
    let retained_port = port_of(&retained);
    let retained_snapshot = poll_snapshot(retained_port, &run_id, |snapshot| {
        snapshot["execution"]["status"].as_str() == Some("finished")
    });
    assert_eq!(
        snapshot["repetitions"][0]["state"], retained_snapshot["repetitions"][0]["state"],
        "the live end state equals the retained view's trial state"
    );
    assert_eq!(
        snapshot["aggregates"], retained_snapshot["aggregates"],
        "the live end state equals the retained view's aggregates"
    );
}

/// A live terminal run whose execution never published a closure (an
/// execution refusal, or an interrupted run's unresolved presentation): the
/// run end projects no terminal — the run reads running to the viewer's
/// shutdown, never fabricated-finished; `eval view` presents it unresolved.
#[test]
#[cfg(unix)]
fn a_live_terminal_run_without_a_closure_never_fabricates_a_terminal() {
    let temp = tempfile::tempdir().expect("tempdir");
    let (dir, run_id, attempt) =
        write_terminal_run_dir(temp.path(), verified_terminal_closure(), None, false);
    let owner = aiperf_eval::runs::run_plan::ownership::DirectRunOwner::acquire(&dir)
        .expect("the terminal run root is acquirable");
    let attachment =
        aiperf::eval::web::TerminalLiveAttachment::attach(WebBind::default(), &owner, &attempt)
            .expect("the live terminal arm attaches before execution");
    let url = attachment.url().to_owned();
    let port = url
        .strip_prefix("http://127.0.0.1:")
        .and_then(|rest| rest.split('/').next())
        .and_then(|port| port.parse::<u16>().ok())
        .expect("the server URL carries a port");
    let snapshot = poll_snapshot(port, &run_id, |snapshot| {
        snapshot["aggregates"]["requested_repetitions"].as_u64() == Some(1)
    });
    assert_eq!(snapshot["execution"]["status"], "running");
    // The run end without a closure: finish projects no terminal and no
    // close. After several drain passes the projection still reads running —
    // never fabricated-finished; `eval view` presents the run unresolved
    // (the retained arm's own test).
    attachment.finish(&owner);
    std::thread::sleep(Duration::from_millis(200));
    let response = http(
        port,
        &format!(
            "GET /api/v1/eval-observe/runs/{run_id}/snapshot HTTP/1.1\r\n\
             host: 127.0.0.1:{port}\r\nconnection: close\r\n\r\n"
        ),
    );
    assert_eq!(response.status, 200, "snapshot responds: {response:?}");
    let snapshot: serde_json::Value =
        serde_json::from_slice(&response.body).expect("the snapshot is JSON");
    assert_eq!(
        snapshot["execution"]["status"], "running",
        "no closure, no fabricated terminal: {snapshot}"
    );
    assert_eq!(snapshot["aggregates"]["finished_repetitions"], 0);
    assert_eq!(snapshot["aggregates"]["pending_repetitions"], 1);
    drop(attachment);
}
