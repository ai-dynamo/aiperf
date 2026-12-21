// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real loopback transport proofs for the detached observation and evidence
//! planes; only the results-service responses are synthetic.

use aiperf::kube::deployment::observe_bridge::integration_support::{
    CLOSE_FLUSH_DEADLINE, DRAIN_INTERVAL,
};
use aiperf::kube::deployment::observe_bridge::{EvidenceSource, ObservationBridge};
use aiperf_eval::model::observe::authority::Authority;
use aiperf_eval::model::observe::bounds;
use aiperf_eval::model::observe::envelope::EnvelopeDraft;
use aiperf_eval::model::observe::envelope::ObservationEnvelope;
use aiperf_eval::model::observe::identity::ObservationEpoch;
use aiperf_eval::model::observe::identity::{EntityId, EntityRevision};
use aiperf_eval::model::observe::payload::ObservationPayload;
use aiperf_eval::model::wire::journal::EvalJournalEvent;
use aiperf_eval::model::wire::journal::JOURNAL_SCHEMA;
use aiperf_eval::model::wire::trial::identity::RepetitionKey;
use aiperf_eval::model::wire::trial::identity::TrialKey;
use aiperf_eval::runs::journal::EvalJournalRecord;
use aiperf_eval::runs::scheduler::live::EvalRunLive;
use aiperf_eval::runs::scheduler::progress::EvalRunProgress;
use std::future::Future;
use std::io::Read as _;
use std::io::Write as _;
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
};
use std::time::Duration;

fn repetition() -> RepetitionKey {
    RepetitionKey {
        endpoint_profile_id: "profile-a".to_owned(),
        task_id: "task-1".to_owned(),
        repetition_index: 0,
    }
}

fn trial(trial_index: u32) -> TrialKey {
    TrialKey {
        repetition: repetition(),
        trial_index,
    }
}

fn opened(generation: u32) -> EvalJournalEvent {
    EvalJournalEvent::Opened {
        schema: JOURNAL_SCHEMA.to_owned(),
        generation,
        plan_digest: "plan-digest".to_owned(),
        comparability_key: "comparability-key".to_owned(),
        aiperf: "aiperf 1.0".to_owned(),
    }
}

/// Runs a future on a current-thread runtime with a `LocalSet`, matching the
/// engine's process topology (roles.rs `runtime()` + `LocalSet::block_on`).
fn run_local<F: Future<Output = ()>>(future: F) {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("test runtime");
    tokio::task::LocalSet::new().block_on(&runtime, future);
}

/// A projected-token fixture in Kubernetes' real `..data` rotation layout.
fn token_dir(bytes: &[u8]) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir(dir.path().join("..revision")).unwrap();
    std::fs::write(dir.path().join("..revision/token"), bytes).unwrap();
    std::os::unix::fs::symlink("..revision", dir.path().join("..data")).unwrap();
    std::os::unix::fs::symlink("..data/token", dir.path().join("token")).unwrap();
    dir
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Recorded {
    method: String,
    path: String,
    authorization: Option<String>,
    epoch: Option<String>,
    content_type: Option<String>,
    body: Vec<u8>,
}

/// A raw loopback HTTP fixture recording exact requests, in the upload
/// plane's test pattern.
struct Fixture {
    origin: String,
    requests: Arc<Mutex<Vec<Recorded>>>,
    shutdown: Arc<std::sync::atomic::AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Fixture {
    fn serve(handler: impl Fn(&Recorded) -> (u16, Vec<u8>) + Send + Sync + 'static) -> Self {
        let listener = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).unwrap();
        listener.set_nonblocking(true).unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        let requests = Arc::new(Mutex::new(Vec::new()));
        let shutdown = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let thread = {
            let requests = Arc::clone(&requests);
            let shutdown = Arc::clone(&shutdown);
            std::thread::spawn(move || {
                while !shutdown.load(std::sync::atomic::Ordering::Relaxed) {
                    let Ok((mut stream, _)) = listener.accept() else {
                        std::thread::sleep(Duration::from_millis(5));
                        continue;
                    };
                    stream.set_nonblocking(false).unwrap();
                    let Some(recorded) = read_request(&mut stream) else {
                        continue;
                    };
                    let (status, body) = handler(&recorded);
                    requests.lock().unwrap().push(recorded);
                    let reason = if status == 200 { "OK" } else { "Error" };
                    let response = format!(
                        "HTTP/1.1 {status} {reason}\r\ncontent-length: {}\r\nconnection: close\r\ncontent-type: application/json\r\n\r\n",
                        body.len()
                    );
                    if stream.write_all(response.as_bytes()).is_ok() {
                        let _ = stream.write_all(&body);
                    }
                }
            })
        };
        Self {
            origin,
            requests,
            shutdown,
            handle: Some(thread),
        }
    }

    /// An endpoint that accepts, reads, and records a request but never
    /// responds: the accepts-but-never-responds results service. The
    /// connection is held open until fixture drop, so the producer unblocks
    /// only through its own request timeout or an explicit close deadline;
    /// the shutdown poll keeps fixture drop prompt once the client side has
    /// given up.
    fn serve_hanging() -> Self {
        let listener = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).unwrap();
        listener.set_nonblocking(true).unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        let requests = Arc::new(Mutex::new(Vec::new()));
        let shutdown = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let thread = {
            let requests = Arc::clone(&requests);
            let shutdown = Arc::clone(&shutdown);
            std::thread::spawn(move || {
                while !shutdown.load(std::sync::atomic::Ordering::Relaxed) {
                    let Ok((mut stream, _)) = listener.accept() else {
                        std::thread::sleep(Duration::from_millis(5));
                        continue;
                    };
                    stream.set_nonblocking(false).unwrap();
                    let Some(recorded) = read_request(&mut stream) else {
                        continue;
                    };
                    requests.lock().unwrap().push(recorded);
                    // Never respond: hold the connection until fixture drop.
                    while !shutdown.load(std::sync::atomic::Ordering::Relaxed) {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    drop(stream);
                }
            })
        };
        Self {
            origin,
            requests,
            shutdown,
            handle: Some(thread),
        }
    }

    fn recorded(&self) -> Vec<Recorded> {
        self.requests.lock().unwrap().clone()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        self.shutdown
            .store(true, std::sync::atomic::Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn read_request(stream: &mut std::net::TcpStream) -> Option<Recorded> {
    let mut head = Vec::new();
    let mut byte = [0_u8; 1];
    while !head.ends_with(b"\r\n\r\n") {
        if head.len() > 64 * 1024 || stream.read(&mut byte).ok()? != 1 {
            return None;
        }
        head.push(byte[0]);
    }
    let head = String::from_utf8(head).ok()?;
    let mut lines = head.split("\r\n");
    let request_line = lines.next()?;
    let mut parts = request_line.split(' ');
    let method = parts.next()?.to_owned();
    let path = parts.next()?.to_owned();
    let mut authorization = None;
    let mut epoch = None;
    let mut content_type = None;
    let mut length = 0_usize;
    for line in lines {
        if line.is_empty() {
            continue;
        }
        let (name, value) = line.split_once(':')?;
        let name = name.trim().to_ascii_lowercase();
        let value = value.trim();
        match name.as_str() {
            "authorization" => authorization = Some(value.to_owned()),
            "x-aiperf-eval-writer-epoch" => epoch = Some(value.to_owned()),
            "content-type" => content_type = Some(value.to_owned()),
            "content-length" => length = value.parse().ok()?,
            _ => {}
        }
    }
    let mut body = vec![0_u8; length];
    stream.read_exact(&mut body).ok()?;
    Some(Recorded {
        method,
        path,
        authorization,
        epoch,
        content_type,
        body,
    })
}

/// One ~`padding`-byte draft carrying a non-coalescable lifecycle payload, so
/// emitted copies fill the queue one slot each.
fn padded_draft(sequence: u64, padding: usize) -> EnvelopeDraft {
    EnvelopeDraft {
        run_id: "run-1".to_owned(),
        observation_epoch: ObservationEpoch(0),
        entity_id: EntityId::Run,
        entity_revision: EntityRevision(sequence),
        authority: Authority::ProvisionalObservation,
        observed_at_ns: 0,
        producer: None,
        journal: None,
        payload: ObservationPayload::GenerationOpened {
            generation: 0,
            plan_digest: "p".repeat(padding),
            comparability_key: "key".to_owned(),
            aiperf: "aiperf test".to_owned(),
        },
    }
}

fn bridge(fixture: &Fixture, tokens: &tempfile::TempDir) -> ObservationBridge {
    ObservationBridge::build_for_probe(
        &fixture.origin,
        "kube-fixture-submission~fixture-eval~fixture-eval-uid".to_owned(),
        7,
        &tokens.path().join("token"),
        DRAIN_INTERVAL,
        CLOSE_FLUSH_DEADLINE,
        None,
    )
    .expect("fixture bridge constructs")
}

/// Drives a synthetic suite lifecycle through the bridge's shared observer
/// slots: replayed history, appended records, and live activity.
fn emit_synthetic_lifecycle(bridge: &ObservationBridge) {
    let mut progress: Option<Arc<dyn EvalRunProgress>> = None;
    let mut live: Option<Arc<dyn EvalRunLive>> = None;
    bridge.attach(&mut progress, &mut live);
    let progress = progress.expect("bridge attaches a progress observer");
    let live = live.expect("bridge attaches a live observer");

    let history = vec![vec![
        EvalJournalRecord {
            seq: 0,
            at_ns: 100,
            event: opened(0),
        },
        EvalJournalRecord {
            seq: 1,
            at_ns: 110,
            event: EvalJournalEvent::TrialStarted {
                key: trial(0),
                verify_only: false,
            },
        },
    ]];
    let current = vec![EvalJournalRecord {
        seq: 0,
        at_ns: 200,
        event: opened(1),
    }];
    progress.replay(&[repetition()], 2, &history, &current);
    progress.appended(
        1,
        EvalJournalEvent::TrialStarted {
            key: trial(1),
            verify_only: true,
        },
    );
    live.stage(
        &trial(1),
        aiperf_eval::model::wire::trial::stage::TrialStage::Agent,
    );
    live.admission_paused(true);
    progress.appended(2, EvalJournalEvent::Closed { complete: false });
}

fn decode_lines(body: &[u8]) -> Vec<ObservationEnvelope> {
    let text = std::str::from_utf8(body).expect("frames are utf-8");
    text.split('\n')
        .map(|line| ObservationEnvelope::decode(line.as_bytes()).expect("each line decodes"))
        .collect()
}

#[test]
fn attach_shares_the_slots_with_a_preexisting_observer() {
    #[derive(Default)]
    struct Stub {
        replayed: Mutex<u64>,
        appended: Mutex<u64>,
        staged: Mutex<u64>,
    }
    impl EvalRunProgress for Stub {
        fn replay(
            &self,
            _trials: &[RepetitionKey],
            _concurrency: usize,
            _history: &[Vec<EvalJournalRecord>],
            _records: &[EvalJournalRecord],
        ) {
            *self.replayed.lock().unwrap() += 1;
        }
        fn appended(&self, _seq: u64, _event: EvalJournalEvent) {
            *self.appended.lock().unwrap() += 1;
        }
    }
    impl EvalRunLive for Stub {
        fn stage(
            &self,
            _key: &TrialKey,
            _stage: aiperf_eval::model::wire::trial::stage::TrialStage,
        ) {
            *self.staged.lock().unwrap() += 1;
        }
    }

    let fixture = Fixture::serve(|_| (200, b"{}".to_vec()));
    let tokens = token_dir(b"header.payload.signature");
    let bridge = bridge(&fixture, &tokens);
    let stub = Arc::new(Stub::default());
    let mut progress: Option<Arc<dyn EvalRunProgress>> = Some(stub.clone());
    let mut live: Option<Arc<dyn EvalRunLive>> = Some(stub.clone());
    bridge.attach(&mut progress, &mut live);

    let progress = progress.unwrap();
    let live = live.unwrap();
    progress.replay(&[repetition()], 1, &[], &[]);
    progress.appended(0, opened(0));
    live.stage(
        &trial(0),
        aiperf_eval::model::wire::trial::stage::TrialStage::Agent,
    );
    assert_eq!(*stub.replayed.lock().unwrap(), 1);
    assert_eq!(*stub.appended.lock().unwrap(), 1);
    assert_eq!(*stub.staged.lock().unwrap(), 1);
    // The adapter is the composite's second member: every observation queued.
    assert_eq!(bridge.queued_frames_for_probe(), 3);
}

#[test]
fn the_bridge_emits_envelopes_for_a_synthetic_suite_lifecycle() {
    let fixture = Fixture::serve(|_| (200, b"{}".to_vec()));
    let tokens = token_dir(b"header.payload.signature");
    run_local(async {
        let bridge = bridge(&fixture, &tokens);
        let outcome = bridge
            .drive(async {
                emit_synthetic_lifecycle(&bridge);
                42_i32
            })
            .await;
        assert_eq!(outcome, 42, "the run's outcome passes through unchanged");
        assert_eq!(
            bridge.queued_frames_for_probe(),
            0,
            "the close flush drained the queue"
        );
        assert_eq!(bridge.failed_batches_for_probe(), 0);
        assert!(!bridge.has_drainer_for_probe());
    });

    let requests = fixture.recorded();
    assert_eq!(requests.len(), 1, "one flush POST at run close");
    let request = &requests[0];
    assert_eq!(request.method, "POST");
    assert_eq!(
        request.path,
        "/api/v1/eval-observe/runs/kube-fixture-submission~fixture-eval~fixture-eval-uid/observations"
    );
    assert_eq!(
        request.authorization.as_deref(),
        Some("Bearer header.payload.signature")
    );
    assert_eq!(request.epoch.as_deref(), Some("7"));
    assert_eq!(
        request.content_type.as_deref(),
        Some("application/x-ndjson")
    );

    let envelopes = decode_lines(&request.body);
    // membership seed + 2 history records + 1 current record + 2 appended +
    // stage + admission pause.
    assert_eq!(envelopes.len(), 8);
    for envelope in &envelopes {
        assert_eq!(
            envelope.schema,
            aiperf_eval::model::observe::schema::OBSERVE_SCHEMA
        );
        assert_eq!(
            envelope.run_id,
            "kube-fixture-submission~fixture-eval~fixture-eval-uid"
        );
        assert_eq!(envelope.observation_epoch, ObservationEpoch(7));
    }
    assert!(matches!(
        envelopes[0].payload,
        ObservationPayload::MembershipSeeded { .. }
    ));
    assert!(matches!(
        envelopes[1].payload,
        ObservationPayload::GenerationOpened { generation: 0, .. }
    ));
    assert!(matches!(
        envelopes[3].payload,
        ObservationPayload::GenerationOpened { generation: 1, .. }
    ));
    assert!(matches!(
        envelopes[4].payload,
        ObservationPayload::TrialStarted { verify_only: true }
    ));
    assert!(matches!(
        envelopes[5].payload,
        ObservationPayload::TrialStageChanged { .. }
    ));
    assert!(matches!(
        envelopes[6].payload,
        ObservationPayload::AdmissionPaused {
            is_paused: true,
            ..
        }
    ));
    assert!(matches!(
        envelopes[7].payload,
        ObservationPayload::GenerationClosed { complete: false }
    ));
    // Committed lifecycle carries journal positions; provisional facts do not.
    assert_eq!(
        envelopes[1].journal,
        Some(aiperf_eval::model::observe::identity::JournalPosition {
            generation: 0,
            seq: 0
        })
    );
    assert_eq!(envelopes[5].journal, None);
    assert_eq!(envelopes[5].authority, Authority::ProvisionalObservation);
    // Transport sequences are dense in emission order within the epoch.
    let sequences: Vec<u64> = envelopes.iter().map(|e| e.stream_sequence.0).collect();
    assert_eq!(sequences, (0..sequences.len() as u64).collect::<Vec<_>>());
}

#[test]
fn push_failure_never_fails_the_run() {
    for status in [401_u16, 403, 422, 500] {
        let fixture = Fixture::serve(move |_| (status, Vec::new()));
        let tokens = token_dir(b"header.payload.signature");
        run_local(async {
            let bridge = bridge(&fixture, &tokens);
            let outcome = bridge
                .drive(async {
                    emit_synthetic_lifecycle(&bridge);
                    42_i32
                })
                .await;
            assert_eq!(
                outcome, 42,
                "a {status} push failure never changes the run's outcome"
            );
            assert_eq!(
                bridge.failed_batches_for_probe(),
                1,
                "the failed batch is counted"
            );
            assert_eq!(bridge.queued_frames_for_probe(), 0);
        });
        assert_eq!(
            fixture.recorded().len(),
            1,
            "the push was attempted for status {status}"
        );
    }
}

#[test]
fn a_malformed_token_refuses_before_any_request() {
    let fixture = Fixture::serve(|_| (200, b"{}".to_vec()));
    let tokens = token_dir(b"trailing\n");
    run_local(async {
        let bridge = bridge(&fixture, &tokens);
        let mut progress: Option<Arc<dyn EvalRunProgress>> = None;
        let mut live: Option<Arc<dyn EvalRunLive>> = None;
        bridge.attach(&mut progress, &mut live);
        progress.unwrap().appended(0, opened(0));
        bridge.stop_and_flush().await;
        assert_eq!(bridge.failed_batches_for_probe(), 1);
    });
    assert!(
        fixture.recorded().is_empty(),
        "a malformed token never reaches the wire"
    );
}

#[test]
fn stop_and_flush_is_idempotent_and_an_empty_flush_sends_nothing() {
    let fixture = Fixture::serve(|_| (200, b"{}".to_vec()));
    let tokens = token_dir(b"header.payload.signature");
    run_local(async {
        let bridge = bridge(&fixture, &tokens);
        bridge.stop_and_flush().await;
        bridge.stop_and_flush().await;
        assert!(!bridge.has_drainer_for_probe());
    });
    assert!(fixture.recorded().is_empty());
}

#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn the_close_flush_is_time_bounded_and_counts_the_drop() {
    let fixture = Fixture::serve_hanging();
    let tokens = token_dir(b"header.payload.signature");
    run_local(async {
        let bridge = ObservationBridge::build_for_probe(
            &fixture.origin,
            "kube-ns~name~uid".to_owned(),
            3,
            &tokens.path().join("token"),
            // The periodic drainer never fires during this short test.
            Duration::from_secs(60),
            Duration::from_secs(2),
            None,
        )
        .expect("fixture bridge constructs");
        // A FULL queue: 4,096 ~8-KiB frames pack into over thirty one-MiB
        // POST bodies, which a serial unbounded close flush would push for
        // > 16 minutes against an endpoint that accepts but never responds.
        let started = std::time::Instant::now();
        let outcome = bridge
            .drive(async {
                for sequence in 0..bounds::PROJECTION_QUEUE_CAPACITY as u64 {
                    bridge.emit_for_probe(padded_draft(sequence, 8 * 1024));
                }
                7_i32
            })
            .await;
        let elapsed = started.elapsed();
        assert_eq!(outcome, 7, "the run's outcome passes through unchanged");
        // Bounded by the deadline, not by queue depth: an uncancelled serial
        // flush of thirty-plus batches against the hanging endpoint would
        // cost the 30-second request timeout PER batch (> 15 minutes), so a
        // bound well above the 2-second deadline separates the two regimes.
        // It necessarily sits above one batch timeout, because the bound must
        // also clear packing time on a heavily oversubscribed runner, where
        // serializing 4,096 frames takes seconds — hence 60s, not a fixed 15s.
        assert!(
            elapsed < Duration::from_secs(60),
            "the close flush is bounded by its deadline, not by queue depth: {elapsed:?}"
        );
        assert_eq!(
            bridge.close_dropped_frames_for_probe(),
            bounds::PROJECTION_QUEUE_CAPACITY as u64,
            "every undelivered frame is counted"
        );
        assert_eq!(
            bridge.queued_frames_for_probe(),
            0,
            "nothing is left queued"
        );
        assert_eq!(
            bridge.pushed_batches_for_probe(),
            0,
            "no batch can complete against the hanging endpoint"
        );
        // The drop count itself is the deterministic witness that the
        // deadline fired: only the timeout arm of `close_flush` increments
        // `close_dropped_frames`. Whether the fixture thread finished
        // recording the in-flight request before the cancellation is
        // load-dependent — the deadline clock starts before the queue is
        // serialized, so packing 4,096 frames can consume the budget and
        // cancellation can beat complete receipt — and is NOT this test's
        // subject. The single-frame sibling below proves a genuine delivery
        // trial reaches the wire before the deadline cancels it.
    });
}

#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn the_close_flush_deadline_cancels_a_hanging_delivery() {
    let fixture = Fixture::serve_hanging();
    let tokens = token_dir(b"header.payload.signature");
    run_local(async {
        let bridge = ObservationBridge::build_for_probe(
            &fixture.origin,
            "kube-ns~name~uid".to_owned(),
            3,
            &tokens.path().join("token"),
            // The periodic drainer never fires during this short test.
            Duration::from_secs(60),
            Duration::from_secs(5),
            None,
        )
        .expect("fixture bridge constructs");
        // ONE frame: packing is trivial, so the delivery itself gets the
        // whole deadline — the receipt race the full-queue test could lose
        // (its deadline clock starts before serialization) cannot start
        // here. The endpoint accepts the request and never responds, so the
        // close deadline must cancel the in-flight delivery rather than wait
        // out the 30-second request timeout.
        let started = std::time::Instant::now();
        let outcome = bridge
            .drive(async {
                bridge.emit_for_probe(padded_draft(0, 8 * 1024));
                7_i32
            })
            .await;
        let elapsed = started.elapsed();
        assert_eq!(outcome, 7, "the run's outcome passes through unchanged");
        assert!(
            elapsed < Duration::from_secs(15),
            "the close deadline, not the request timeout, bounds the flush: {elapsed:?}"
        );
        assert_eq!(
            bridge.pushed_batches_for_probe(),
            0,
            "no batch completes against the hanging endpoint"
        );
        // Only the deadline's timeout arm counts a close-flush drop, so this
        // is the deterministic proof that the in-flight delivery was
        // cancelled by the deadline — independent of fixture scheduling.
        assert_eq!(
            bridge.close_dropped_frames_for_probe(),
            1,
            "the deadline-cancelled in-flight batch is counted and dropped"
        );
        assert_eq!(
            bridge.queued_frames_for_probe(),
            0,
            "nothing is left queued"
        );
    });
    let requests = fixture.recorded();
    assert_eq!(
        requests.len(),
        1,
        "the delivery genuinely reached the service before the deadline cancelled it"
    );
    assert_eq!(requests[0].method, "POST");
    assert!(requests[0].path.ends_with("/observations"));
}

#[test]
fn the_drainer_pushes_while_the_run_is_live() {
    let fixture = Fixture::serve(|_| (200, b"{}".to_vec()));
    let tokens = token_dir(b"header.payload.signature");
    run_local(async {
        let bridge = ObservationBridge::build_for_probe(
            &fixture.origin,
            "kube-ns~name~uid".to_owned(),
            3,
            &tokens.path().join("token"),
            Duration::from_millis(10),
            CLOSE_FLUSH_DEADLINE,
            None,
        )
        .expect("fixture bridge constructs");
        let outcome = bridge
            .drive(async {
                let mut progress: Option<Arc<dyn EvalRunProgress>> = None;
                let mut live: Option<Arc<dyn EvalRunLive>> = None;
                bridge.attach(&mut progress, &mut live);
                let progress = progress.unwrap();
                progress.appended(0, opened(0));
                // Stay alive until the drainer has pushed the first emission
                // mid-run (bounded), then emit more for the close flush.
                for _ in 0..500 {
                    if bridge.pushed_batches_for_probe() >= 1 {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
                assert!(
                    bridge.pushed_batches_for_probe() >= 1,
                    "the drainer pushed mid-run"
                );
                progress.appended(1, EvalJournalEvent::Closed { complete: true });
                "done"
            })
            .await;
        assert_eq!(outcome, "done");
        assert!(
            bridge.pushed_batches_for_probe() >= 2,
            "the drainer pushed mid-run and the close flushed the rest"
        );
        assert_eq!(bridge.queued_frames_for_probe(), 0);
    });
    let requests = fixture.recorded();
    assert!(requests.len() >= 2);
    // Mid-run and close-flush batches concatenate to the full lifecycle.
    let envelopes: Vec<ObservationEnvelope> = requests
        .iter()
        .flat_map(|request| decode_lines(&request.body))
        .collect();
    assert_eq!(envelopes.len(), 2);
    assert!(matches!(
        envelopes[0].payload,
        ObservationPayload::GenerationOpened { .. }
    ));
    assert!(matches!(
        envelopes[1].payload,
        ObservationPayload::GenerationClosed { complete: true }
    ));
}

#[test]
fn invalid_origins_are_refused_not_discarded() {
    let tokens = token_dir(b"header.payload.signature");
    for origin in [
        "http://fixture-results.svc/prefix",
        "http://fixture-results.svc?query=1",
        "http://user@fixture-results.svc",
        "ftp://fixture-results.svc",
        "not a url",
    ] {
        assert!(
            ObservationBridge::build_for_probe(
                origin,
                "kube-ns~name~uid".to_owned(),
                1,
                &tokens.path().join("token"),
                DRAIN_INTERVAL,
                CLOSE_FLUSH_DEADLINE,
                None,
            )
            .is_none(),
            "origin {origin} must refuse"
        );
    }
    assert!(
        ObservationBridge::build_for_probe(
            "http://fixture-results.svc",
            "kube-ns~name~uid".to_owned(),
            1,
            &tokens.path().join("token"),
            DRAIN_INTERVAL,
            CLOSE_FLUSH_DEADLINE,
            None,
        )
        .is_some()
    );
}

// ---------------------------------------------------------------------------
// The evidence plane: the detached push model's producer half
// ---------------------------------------------------------------------------

/// A run root under the suite admission's real custody, with one trial's
/// patch and verification record on disk, so the mint's validated reads bind
/// real bytes.
fn fixture_run() -> (
    tempfile::TempDir,
    Arc<aiperf_eval::runs::scheduler::admission::EvalRunAdmission>,
    PathBuf,
) {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("run");
    let admission =
        Arc::new(aiperf_eval::runs::scheduler::admission::EvalRunAdmission::new(&root).unwrap());
    admission.prepare_before_eval_run_root().unwrap();
    std::fs::write(root.join("plan.json"), b"{\"plan\":true}").unwrap();
    let trial_dir = root.join("trials/profile-a/task-1/rep-0/trial-0");
    std::fs::create_dir_all(trial_dir.join("verify-0")).unwrap();
    std::fs::write(trial_dir.join("patch.diff"), b"diff --git a/x b/x\n").unwrap();
    std::fs::write(
        trial_dir.join("verify-0/verification.json"),
        b"{\"reward\":1.0}",
    )
    .unwrap();
    (dir, admission, root)
}

fn finished_event() -> EvalJournalEvent {
    EvalJournalEvent::TrialFinished {
        key: trial(0),
        classification: aiperf_eval::model::report::classification::TrialClassification::Scored {
            passed: true,
            authority: aiperf_eval::model::report::vocabulary::Authority::AiperfVerified,
        },
        reward: Some(1.0),
        record: trial(0)
            .directory()
            .join("verify-0")
            .unwrap()
            .join("verification.json")
            .unwrap(),
        trajectory_sha256: None,
        stop: None,
        frozen_patch: false,
        session_retire_errors: 0,
    }
}

fn sealed_event() -> EvalJournalEvent {
    EvalJournalEvent::AgentStageSealed {
        key: trial(0),
        trajectory_sha256: "a".repeat(64),
    }
}

fn evidence_bridge(
    fixture: &Fixture,
    tokens: &tempfile::TempDir,
    admission: Arc<aiperf_eval::runs::scheduler::admission::EvalRunAdmission>,
    root: PathBuf,
) -> ObservationBridge {
    ObservationBridge::build_for_probe(
        &fixture.origin,
        "kube-fixture-submission~fixture-eval~fixture-eval-uid".to_owned(),
        7,
        &tokens.path().join("token"),
        DRAIN_INTERVAL,
        CLOSE_FLUSH_DEADLINE,
        Some(EvidenceSource::new(admission, root)),
    )
    .expect("fixture bridge constructs")
}

fn pending_mints(bridge: &ObservationBridge) -> usize {
    bridge.evidence_for_probe().unwrap().pending().len()
}

#[test]
fn the_mint_trigger_queues_seals_and_terminals_never_history() {
    let fixture = Fixture::serve(|_| (200, b"{}".to_vec()));
    let tokens = token_dir(b"header.payload.signature");
    let (_dir, admission, root) = fixture_run();
    let bridge = evidence_bridge(&fixture, &tokens, admission, root);
    let mut progress: Option<Arc<dyn EvalRunProgress>> = None;
    let mut live: Option<Arc<dyn EvalRunLive>> = None;
    bridge.attach(&mut progress, &mut live);
    let progress = progress.unwrap();

    // A replayed terminal is the projection's reconstruction, not a new
    // evidence fact: history never mints.
    let history = vec![vec![EvalJournalRecord {
        seq: 0,
        at_ns: 1,
        event: finished_event(),
    }]];
    progress.replay(&[repetition()], 1, &history, &[]);
    assert_eq!(pending_mints(&bridge), 0, "replayed history never mints");

    progress.appended(1, sealed_event());
    progress.appended(2, finished_event());
    let pending: Vec<_> = bridge.evidence_for_probe().unwrap().pending();
    assert_eq!(pending.len(), 2);
    assert_eq!(pending[0].0, trial(0));
    assert!(
        pending[0]
            .1
            .contains(&aiperf_eval::runs::evidence::EvidenceTarget::Patch)
    );
    assert!(
        !pending[0]
            .1
            .contains(&aiperf_eval::runs::evidence::EvidenceTarget::Verification { generation: 0 }),
        "the seal set carries no verification generation"
    );
    assert!(
        pending[1]
            .1
            .contains(&aiperf_eval::runs::evidence::EvidenceTarget::Verification { generation: 0 }),
        "the terminal set keys verification on the record path"
    );
}

#[test]
fn the_evidence_plane_pushes_packages_and_publishes_only_accepted_references() {
    let fixture = Fixture::serve(|_| (200, b"{}".to_vec()));
    let tokens = token_dir(b"header.payload.signature");
    let (_dir, admission, root) = fixture_run();
    run_local(async {
        let bridge = evidence_bridge(&fixture, &tokens, admission, root);
        let outcome = bridge
            .drive(async {
                let mut progress: Option<Arc<dyn EvalRunProgress>> = None;
                let mut live: Option<Arc<dyn EvalRunLive>> = None;
                bridge.attach(&mut progress, &mut live);
                let progress = progress.unwrap();
                progress.appended(0, opened(0));
                progress.appended(1, sealed_event());
                progress.appended(2, finished_event());
                9_i32
            })
            .await;
        assert_eq!(outcome, 9);
        assert_eq!(pending_mints(&bridge), 0, "the close flush drained");
    });

    let requests = fixture.recorded();
    let evidence_posts: Vec<_> = requests
        .iter()
        .filter(|request| request.path.ends_with("/evidence"))
        .collect();
    assert_eq!(
        evidence_posts.len(),
        3,
        "patch (seal set, re-minted identically at the terminal) + verification: {requests:?}"
    );
    let mut referenced = Vec::new();
    for request in &evidence_posts {
        assert_eq!(request.method, "POST");
        assert_eq!(request.epoch.as_deref(), Some("7"));
        assert_eq!(
            request.content_type.as_deref(),
            Some("application/x-aiperf-eval-evidence")
        );
        assert_eq!(
            request.authorization.as_deref(),
            Some("Bearer header.payload.signature")
        );
        let package = aiperf_eval::runs::evidence::detached::decode_package(&request.body)
            .expect("each pushed frame decodes");
        referenced.push(
            package
                .reference
                .encode()
                .expect("the minted reference encodes"),
        );
    }

    // The observation stream carries one publication per trial fact whose
    // packages were accepted, naming exactly the accepted references.
    let publications: Vec<_> = requests
        .iter()
        .filter(|request| request.path.ends_with("/observations"))
        .flat_map(|request| decode_lines(&request.body))
        .filter(|envelope| {
            matches!(
                envelope.payload,
                ObservationPayload::TrialEvidencePublished { .. }
            )
        })
        .collect();
    assert_eq!(publications.len(), 2, "seal and terminal publications");
    for envelope in &publications {
        let ObservationPayload::TrialEvidencePublished { evidence_refs } = &envelope.payload else {
            unreachable!()
        };
        if let Some(reference) = &evidence_refs.patch {
            assert!(referenced.contains(reference), "published patch was pushed");
        }
        if let Some(reference) = evidence_refs.verification.get(&0) {
            assert!(
                referenced.contains(reference),
                "published verification was pushed"
            );
        }
        assert!(
            evidence_refs.trajectory.is_none(),
            "no trajectory file was written, so no trajectory reference publishes"
        );
    }
    let terminal_refs = match &publications[1].payload {
        ObservationPayload::TrialEvidencePublished { evidence_refs } => evidence_refs.clone(),
        _ => unreachable!(),
    };
    assert!(
        terminal_refs.patch.is_some() && terminal_refs.verification.contains_key(&0),
        "the terminal publication carries the re-minted patch and the verification record"
    );
}

#[test]
fn a_rejected_package_never_publishes_and_a_full_store_disables_the_plane() {
    // 422 for every evidence POST: permanent rejection, no publication.
    let fixture = Fixture::serve(|request| {
        if request.path.ends_with("/evidence") {
            (422, b"{\"detail\":\"malformed\"}".to_vec())
        } else {
            (200, b"{}".to_vec())
        }
    });
    let tokens = token_dir(b"header.payload.signature");
    let (_dir, admission, root) = fixture_run();
    run_local(async {
        let bridge = evidence_bridge(&fixture, &tokens, admission, root);
        bridge
            .drive(async {
                let mut progress: Option<Arc<dyn EvalRunProgress>> = None;
                let mut live: Option<Arc<dyn EvalRunLive>> = None;
                bridge.attach(&mut progress, &mut live);
                progress.unwrap().appended(1, sealed_event());
            })
            .await;
        let evidence = bridge.evidence_for_probe().unwrap();
        assert_eq!(evidence.pushed_packages(), 0);
        assert!(evidence.failed_packages() > 0);
        assert_eq!(pending_mints(&bridge), 0);
    });
    let publications = fixture
        .recorded()
        .iter()
        .filter(|request| request.path.ends_with("/observations"))
        .flat_map(|request| decode_lines(&request.body))
        .filter(|envelope| {
            matches!(
                envelope.payload,
                ObservationPayload::TrialEvidencePublished { .. }
            )
        })
        .count();
    assert_eq!(
        publications, 0,
        "a rejected package's reference never publishes"
    );

    // 507: the run's store is full — the plane disables and pending mints
    // drop counted.
    let fixture = Fixture::serve(|request| {
        if request.path.ends_with("/evidence") {
            (507, b"{\"detail\":\"full\"}".to_vec())
        } else {
            (200, b"{}".to_vec())
        }
    });
    let tokens = token_dir(b"header.payload.signature");
    let (_dir, admission, root) = fixture_run();
    run_local(async {
        let bridge = evidence_bridge(&fixture, &tokens, admission, root);
        bridge
            .drive(async {
                let mut progress: Option<Arc<dyn EvalRunProgress>> = None;
                let mut live: Option<Arc<dyn EvalRunLive>> = None;
                bridge.attach(&mut progress, &mut live);
                let progress = progress.unwrap();
                progress.appended(1, sealed_event());
                progress.appended(2, finished_event());
            })
            .await;
        let evidence = bridge.evidence_for_probe().unwrap();
        assert!(evidence.is_disabled(), "a full store disables the plane");
        assert_eq!(pending_mints(&bridge), 0);
        assert!(evidence.failed_packages() > 0);
    });
}

#[test]
fn a_transient_push_failure_retries_within_the_bound() {
    // The first evidence POST fails transiently; the retry at the next pass
    // succeeds and publishes.
    let trials = Arc::new(AtomicU64::new(0));
    let seen = Arc::clone(&trials);
    let fixture = Fixture::serve(move |request| {
        if request.path.ends_with("/evidence") {
            let ordinal = seen.fetch_add(1, Ordering::Relaxed);
            if ordinal == 0 {
                return (500, b"{}".to_vec());
            }
        }
        (200, b"{}".to_vec())
    });
    let tokens = token_dir(b"header.payload.signature");
    let (_dir, admission, root) = fixture_run();
    run_local(async {
        let bridge = ObservationBridge::build_for_probe(
            &fixture.origin,
            "kube-fixture-submission~fixture-eval~fixture-eval-uid".to_owned(),
            7,
            &tokens.path().join("token"),
            // A fast drain cadence so the retry lands within the test.
            Duration::from_millis(10),
            CLOSE_FLUSH_DEADLINE,
            Some(EvidenceSource::new(admission, root)),
        )
        .expect("fixture bridge constructs");
        bridge
            .drive(async {
                let mut progress: Option<Arc<dyn EvalRunProgress>> = None;
                let mut live: Option<Arc<dyn EvalRunLive>> = None;
                bridge.attach(&mut progress, &mut live);
                progress.unwrap().appended(1, sealed_event());
                for _ in 0..500 {
                    if bridge.evidence_for_probe().unwrap().pushed_packages() >= 1 {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await;
        let evidence = bridge.evidence_for_probe().unwrap();
        assert!(
            evidence.pushed_packages() >= 1,
            "the retried package landed"
        );
    });
    assert!(
        trials.load(Ordering::Relaxed) >= 2,
        "the transient failure was retried"
    );
}
