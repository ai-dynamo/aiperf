// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic tests for the detached eval-observation routes: the ingest
//! core, the read leaves and the handshake gates run without a listener or a
//! cluster, and the session round-trip drives the real session mint/verify path
//! against a fixture cluster API (the same pattern as
//! `kube/roles/eval_results/tests.rs`).

use aiperf_eval::model::observe::authority::Authority;
use aiperf_eval::model::observe::envelope::EnvelopeDraft;
use aiperf_eval::model::observe::identity::{
    EntityId, EntityRevision, JournalPosition, StreamSequence,
};
use aiperf_eval::model::observe::payload::ObservationPayload;
use http_body_util::BodyExt as _;
use serde_json::{Value, json};

use super::super::eval_results::{
    ClusterApi, ClusterUnavailable, SealedPublication, SessionMintRequest, authorize_observation,
    session_mint_authorized,
};
use super::*;

const RUN_ID: &str = "kube-fixture-submission~fixture-eval~fixture-eval-uid";
const SESSION_KEY: &[u8] = b"fixture-session-signing-key-32b!";

/// The fixture cluster API: canned bounded documents by path, exactly the
/// shape `eval_results`' routes consume (the session exchange needs only the
/// review endpoints).
struct FixtureApi {
    review: Vec<u8>,
    access_review: Vec<u8>,
}

#[async_trait::async_trait]
impl ClusterApi for FixtureApi {
    async fn get(&self, path: &str) -> Result<Vec<u8>, ClusterUnavailable> {
        let _ = path;
        Err(ClusterUnavailable)
    }

    async fn create(&self, path: &str, body: Vec<u8>) -> Result<Vec<u8>, ClusterUnavailable> {
        let _ = body;
        match path {
            "/apis/authentication.k8s.io/v1/tokenreviews" => Ok(self.review.clone()),
            "/apis/authorization.k8s.io/v1/subjectaccessreviews" => Ok(self.access_review.clone()),
            _ => panic!("unexpected create path: {path}"),
        }
    }
}

fn session_api(authenticated: bool, allowed: bool) -> FixtureApi {
    FixtureApi {
        review: json!({
            "status": {
                "authenticated": authenticated,
                "user": {
                    "username": "system:serviceaccount:fixture-users:viewer",
                    "groups": ["fixture-viewers"],
                },
            },
        })
        .to_string()
        .into_bytes(),
        access_review: json!({"status": {"allowed": allowed}})
            .to_string()
            .into_bytes(),
    }
}

/// One valid committed-lifecycle envelope for a run at `epoch`, transport
/// order `seq`. Committed facts require their durable journal position and
/// order by it; the payload's authority class matches (the projector refuses
/// an authority/payload contradiction).
fn envelope(run_id: &str, epoch: u64, seq: u64) -> ObservationEnvelope {
    EnvelopeDraft {
        run_id: run_id.to_owned(),
        observation_epoch: ObservationEpoch(epoch),
        entity_id: EntityId::Run,
        entity_revision: EntityRevision(seq),
        authority: Authority::CommittedLifecycle,
        observed_at_ns: 0,
        producer: None,
        journal: Some(JournalPosition { generation: 0, seq }),
        payload: ObservationPayload::GenerationOpened {
            generation: 0,
            plan_digest: format!("plan-{seq}"),
            comparability_key: "key".to_owned(),
            aiperf: "aiperf test".to_owned(),
        },
    }
    .into_envelope(StreamSequence(seq))
}

fn batch(envelopes: &[ObservationEnvelope]) -> Vec<u8> {
    envelopes
        .iter()
        .map(|envelope| envelope.encode().unwrap())
        .collect::<Vec<_>>()
        .join("\n")
        .into_bytes()
}

fn fixture_eval() -> EvalKey {
    EvalKey::new("fixture-submission", "fixture-eval", "fixture-eval-uid").unwrap()
}

async fn body_json(response: Response<ResultsBody>) -> Value {
    let body = response.into_body().collect().await.unwrap().to_bytes();
    serde_json::from_slice(&body).unwrap()
}

#[test]
fn detached_run_id_round_trips_and_fails_closed() {
    let eval = parse_detached_run_id(RUN_ID).unwrap();
    assert_eq!(eval.namespace, "fixture-submission");
    assert_eq!(eval.name, "fixture-eval");
    assert_eq!(eval.uid, "fixture-eval-uid");
    for bad in [
        "",
        "kube-",
        "kube-a~b",
        "kube-a~b~c~d",
        "local-run-id",
        "kube-fixture-submission~fixture-eval~not a uid",
        "kube-kube-system~fixture-eval~fixture-eval-uid",
    ] {
        assert!(
            parse_detached_run_id(bad).is_none(),
            "refused carrier: {bad:?}"
        );
    }
}

#[tokio::test]
async fn ingest_applies_broadcasts_and_acknowledges() {
    let registry = Registry::new();
    let eval = fixture_eval();
    // Subscribe before the batch so the live frames are observable.
    let host = registry.host_for_push(RUN_ID, &eval, 7).unwrap();
    let mut receiver = host.frames.subscribe();

    let envelopes = [envelope(RUN_ID, 7, 1), envelope(RUN_ID, 7, 2)];
    let response = ingest_batch(&registry, &eval, RUN_ID, 7, &batch(&envelopes)).await;
    assert_eq!(response.status(), StatusCode::OK);
    let ack = body_json(response).await;
    assert_eq!(ack["applied"], json!(2));
    assert_eq!(ack["dropped"], json!(0));
    assert_eq!(ack["revision"], json!(2));

    let first = receiver.try_recv().expect("the first event frame");
    let second = receiver.try_recv().expect("the second event frame");
    for frame in [&first, &second] {
        assert!(frame.starts_with("{\"frame\":\"event\",\"envelope\":{"));
    }
    assert!(first.contains("\"plan-1\""));
    assert!(second.contains("\"plan-2\""));

    // An idempotent replay is a duplicate, not a new revision.
    let replay = ingest_batch(&registry, &eval, RUN_ID, 7, &batch(&envelopes[1..])).await;
    let ack = body_json(replay).await;
    assert_eq!(ack["duplicate"], json!(1));
    assert_eq!(ack["revision"], json!(2));
}

#[tokio::test]
async fn ingest_refuses_envelopes_contradicting_the_admitted_identity() {
    let registry = Registry::new();
    let eval = fixture_eval();
    // A decoded envelope naming another run refuses the whole batch.
    let foreign = envelope(
        "kube-fixture-submission~fixture-eval~fixture-other-uid",
        7,
        1,
    );
    let response = ingest_batch(&registry, &eval, RUN_ID, 7, &batch(&[foreign])).await;
    assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
    // A decoded envelope under another epoch refuses the whole batch.
    let wrong_epoch = envelope(RUN_ID, 8, 1);
    let response = ingest_batch(&registry, &eval, RUN_ID, 7, &batch(&[wrong_epoch])).await;
    assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
    // The refusals happened before hosting: nothing was created, applied or
    // framed for a batch the producer believes was rejected whole.
    assert!(
        registry.hosted(RUN_ID).is_none(),
        "no host from a refused batch"
    );
}

#[tokio::test]
async fn ingest_never_applies_a_prefix_of_a_refused_batch() {
    let registry = Registry::new();
    let eval = fixture_eval();
    // Host the run and subscribe BEFORE the seed batch so its frame is
    // observable (a broadcast receiver only sees frames sent after it
    // subscribes); the refused batches then have real state to protect.
    let host = registry.host_for_push(RUN_ID, &eval, 7).unwrap();
    let mut receiver = host.frames.subscribe();
    let seed = [envelope(RUN_ID, 7, 1)];
    let response = ingest_batch(&registry, &eval, RUN_ID, 7, &batch(&seed)).await;
    assert_eq!(response.status(), StatusCode::OK);
    let _ = receiver.try_recv().expect("the seed batch's event frame");

    // valid → contradictory: the valid prefix must not be applied either.
    let mixed = [
        envelope(RUN_ID, 7, 2),
        envelope(
            "kube-fixture-submission~fixture-eval~fixture-other-uid",
            7,
            3,
        ),
    ];
    let response = ingest_batch(&registry, &eval, RUN_ID, 7, &batch(&mixed)).await;
    assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);

    // contradictory → valid: order does not matter; nothing is applied.
    let mixed = [
        envelope(
            "kube-fixture-submission~fixture-eval~fixture-other-uid",
            7,
            4,
        ),
        envelope(RUN_ID, 7, 5),
    ];
    let response = ingest_batch(&registry, &eval, RUN_ID, 7, &batch(&mixed)).await;
    assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);

    // The projection still holds exactly the seed batch, and not one frame
    // from either refused batch reached subscribers.
    assert_eq!(host.projector.lock().await.revision(), 1);
    assert!(
        receiver.try_recv().is_err(),
        "a refused batch emits no frames"
    );

    // A subsequent all-valid batch still applies in order.
    let valid = [envelope(RUN_ID, 7, 2), envelope(RUN_ID, 7, 3)];
    let response = ingest_batch(&registry, &eval, RUN_ID, 7, &batch(&valid)).await;
    let ack = body_json(response).await;
    assert_eq!(ack["applied"], json!(2));
    assert_eq!(ack["revision"], json!(3));
    let first = receiver.try_recv().expect("the first valid frame");
    let second = receiver.try_recv().expect("the second valid frame");
    assert!(first.contains("\"plan-2\""));
    assert!(second.contains("\"plan-3\""));
}

/// The detached edge hosts journal-backed (suite) projections: a pushed
/// CLOSURE-lifecycle fact (the journal-less direct-terminal route's durable
/// lifecycle) is refused by the projector's mode gate and counted as a typed
/// per-envelope loss — it can never supersede the hosted run's journaled
/// lifecycle.
#[tokio::test]
async fn a_detached_hosted_run_refuses_closure_lifecycle_facts() {
    let registry = Registry::new();
    let eval = fixture_eval();
    let host = registry.host_for_push(RUN_ID, &eval, 7).unwrap();
    let mut receiver = host.frames.subscribe();
    // The membership seed and a journaled admission apply (suite route).
    let repetition = aiperf_eval::model::wire::trial::identity::RepetitionKey {
        endpoint_profile_id: "p".to_owned(),
        task_id: "t".to_owned(),
        repetition_index: 0,
    };
    let seed = EnvelopeDraft {
        run_id: RUN_ID.to_owned(),
        observation_epoch: ObservationEpoch(7),
        entity_id: EntityId::Run,
        entity_revision: EntityRevision(1),
        authority: Authority::CommittedLifecycle,
        observed_at_ns: 0,
        producer: None,
        journal: None,
        payload: ObservationPayload::MembershipSeeded {
            repetitions: vec![repetition.clone()],
            concurrency: 1,
        },
    }
    .into_envelope(StreamSequence(1));
    let started = EnvelopeDraft {
        run_id: RUN_ID.to_owned(),
        observation_epoch: ObservationEpoch(7),
        entity_id: EntityId::Trial {
            trial: aiperf_eval::model::wire::trial::identity::TrialKey {
                repetition: repetition.clone(),
                trial_index: 0,
            },
        },
        entity_revision: EntityRevision(2),
        authority: Authority::CommittedLifecycle,
        observed_at_ns: 0,
        producer: None,
        journal: Some(JournalPosition {
            generation: 0,
            seq: 1,
        }),
        payload: ObservationPayload::TrialStarted { verify_only: false },
    }
    .into_envelope(StreamSequence(2));
    let response = ingest_batch(&registry, &eval, RUN_ID, 7, &batch(&[seed, started])).await;
    let ack = body_json(response).await;
    assert_eq!(ack["applied"], json!(2));
    assert_eq!(ack["dropped"], json!(0));
    let _ = receiver.try_recv().expect("the seed frame");
    let _ = receiver.try_recv().expect("the admission frame");

    // A closure-lifecycle terminal pushed for the hosted (journaled) run:
    // refused by the mode gate, counted as a per-envelope loss, and the
    // hosted projection is untouched.
    let closure_terminal = EnvelopeDraft {
        run_id: RUN_ID.to_owned(),
        observation_epoch: ObservationEpoch(7),
        entity_id: EntityId::Trial {
            trial: aiperf_eval::model::wire::trial::identity::TrialKey {
                repetition,
                trial_index: 0,
            },
        },
        entity_revision: EntityRevision(3),
        authority: Authority::ClosureLifecycle,
        observed_at_ns: 0,
        producer: None,
        journal: None,
        payload: ObservationPayload::TrialFinished {
            classification:
                aiperf_eval::model::report::classification::TrialClassification::Scored {
                    passed: true,
                    authority: aiperf_eval::model::report::vocabulary::Authority::AiperfVerified,
                },
            reward: Some(1.0),
            record: aiperf_eval::model::wire::trial::identity::RunRelativePath::new(
                "trials/p/t/rep-0/trial-0/trial.json",
            )
            .expect("a valid run-relative path"),
            trajectory_sha256: None,
            stop: None,
            frozen_patch: false,
            session_retire_errors: 0,
        },
    }
    .into_envelope(StreamSequence(3));
    let response = ingest_batch(&registry, &eval, RUN_ID, 7, &batch(&[closure_terminal])).await;
    assert_eq!(response.status(), StatusCode::OK);
    let ack = body_json(response).await;
    assert_eq!(ack["applied"], json!(0));
    assert_eq!(ack["dropped"], json!(1));
    let snapshot = {
        let projector = host.projector.lock().await;
        projector.snapshot()
    };
    assert!(
        matches!(
            snapshot.repetitions[0].state,
            aiperf_eval::model::observe::snapshot::RepetitionState::Active { .. }
        ),
        "the hosted run's repetition stays active: {snapshot:?}"
    );
}

#[tokio::test]
async fn ingest_counts_undecodable_lines_as_a_typed_gap() {
    let registry = Registry::new();
    let eval = fixture_eval();
    let host = registry.host_for_push(RUN_ID, &eval, 7).unwrap();
    let mut receiver = host.frames.subscribe();

    let mut body = b"{not json}\n".to_vec();
    body.extend_from_slice(&batch(&[envelope(RUN_ID, 7, 1)]));
    let response = ingest_batch(&registry, &eval, RUN_ID, 7, &body).await;
    assert_eq!(response.status(), StatusCode::OK);
    let ack = body_json(response).await;
    assert_eq!(ack["applied"], json!(1));
    assert_eq!(ack["dropped"], json!(1));

    // The gap frame precedes the batch's event frame on the live stream.
    let gap = receiver.try_recv().expect("the gap notice frame");
    assert!(
        gap.starts_with("{\"frame\":\"gap_notice\""),
        "loss precedes facts: {gap}"
    );
    assert!(gap.contains("\"observation_dropped\""));
    let event = receiver.try_recv().expect("the event frame");
    assert!(event.starts_with("{\"frame\":\"event\""));

    // And the gap is recorded on the projection for later snapshots.
    let snapshot = host.projector.lock().await.snapshot();
    assert!(
        snapshot
            .gaps
            .iter()
            .any(|notice| matches!(notice, GapNotice::ObservationDropped { count: 1 })),
        "snapshot gaps: {:?}",
        snapshot.gaps
    );
}

#[tokio::test]
async fn ingest_rejects_a_stale_epoch_batch() {
    let registry = Registry::new();
    let eval = fixture_eval();
    let envelopes = [envelope(RUN_ID, 7, 1)];
    let response = ingest_batch(&registry, &eval, RUN_ID, 7, &batch(&envelopes)).await;
    assert_eq!(response.status(), StatusCode::OK);
    let stale = ingest_batch(
        &registry,
        &eval,
        RUN_ID,
        6,
        &batch(&[envelope(RUN_ID, 6, 1)]),
    )
    .await;
    assert_eq!(stale.status(), StatusCode::CONFLICT);
}

#[tokio::test]
async fn epoch_rotation_replaces_the_projection_and_resyncs_subscribers() {
    let registry = Registry::new();
    let eval = fixture_eval();
    let host = registry.host_for_push(RUN_ID, &eval, 7).unwrap();
    let mut receiver = host.frames.subscribe();
    let first = [envelope(RUN_ID, 7, 1)];
    ingest_batch(&registry, &eval, RUN_ID, 7, &batch(&first)).await;
    let _ = receiver.try_recv().expect("the epoch-7 event frame");

    // A push under a newer admitted epoch is a producer restart.
    let restarted = [envelope(RUN_ID, 8, 1)];
    let response = ingest_batch(&registry, &eval, RUN_ID, 8, &batch(&restarted)).await;
    assert_eq!(response.status(), StatusCode::OK);

    // Old-epoch subscribers are told to resync before any epoch-8 frame.
    let guidance = receiver.try_recv().expect("the epoch-changed guidance");
    assert_eq!(
        guidance,
        resync_frame(ResyncReason::EpochChanged),
        "old subscribers resync rather than merge across epochs"
    );
    let event = receiver.try_recv().expect("the epoch-8 event frame");
    assert!(event.starts_with("{\"frame\":\"event\""));

    let host = registry.hosted(RUN_ID).unwrap();
    let snapshot = host.projector.lock().await.snapshot();
    assert_eq!(snapshot.observation_epoch, ObservationEpoch(8));
    assert!(
        snapshot.gaps.iter().any(|notice| matches!(
            notice,
            GapNotice::ProducerRestarted { new_epoch } if *new_epoch == ObservationEpoch(8)
        )),
        "the restart gap rides every later snapshot: {:?}",
        snapshot.gaps
    );

    // An old-epoch subscription cursor can never bind again.
    let projector = host.projector.lock().await;
    assert_eq!(
        ws_bridge_frames(&projector, RUN_ID, 7, 1),
        Err(Some(ResyncReason::EpochChanged))
    );
}

#[tokio::test]
async fn ws_bridge_replays_events_and_refuses_unbindable_cursors() {
    let registry = Registry::new();
    let eval = fixture_eval();
    let envelopes = [envelope(RUN_ID, 7, 1), envelope(RUN_ID, 7, 2)];
    ingest_batch(&registry, &eval, RUN_ID, 7, &batch(&envelopes)).await;
    let host = registry.hosted(RUN_ID).unwrap();
    let projector = host.projector.lock().await;

    // A cursor at the beginning replays both retained events.
    let frames = ws_bridge_frames(&projector, RUN_ID, 7, 0).unwrap();
    assert_eq!(frames.len(), 2);
    // A cursor at the current boundary bridges to nothing.
    let frames = ws_bridge_frames(&projector, RUN_ID, 7, 2).unwrap();
    assert!(frames.is_empty());
    // A cursor beyond the projection fails closed (plain close, no frame).
    assert_eq!(ws_bridge_frames(&projector, RUN_ID, 7, 99), Err(None));
    // Another run's cursor resyncs with the run-mismatch reason.
    assert_eq!(
        ws_bridge_frames(&projector, RUN_ID, 7, 0).unwrap().len(),
        2,
        "control: the bound run still bridges"
    );
    let foreign = ws_bridge_frames(
        &projector,
        "kube-fixture-submission~other~fixture-eval-uid",
        7,
        0,
    );
    assert_eq!(foreign, Err(Some(ResyncReason::RunMismatch)));
    drop(projector);

    // Window eviction: a one-entry window cannot replay a cursor it evicted.
    let clock: Arc<dyn ProjectorClock> = Arc::new(SystemWallClock::new());
    let mut tight = Projector::with_window_capacity(
        RunIdentity {
            run_id: RUN_ID.to_owned(),
            deployment: None,
        },
        ObservationEpoch(7),
        detached_capabilities(),
        clock,
        1,
    )
    .unwrap();
    tight.apply(&envelope(RUN_ID, 7, 1)).unwrap();
    tight.apply(&envelope(RUN_ID, 7, 2)).unwrap();
    assert_eq!(
        ws_bridge_frames(&tight, RUN_ID, 7, 0),
        Err(Some(ResyncReason::WindowEvicted))
    );
}

#[test]
fn ws_handshake_gates_mirror_the_local_edge() {
    let csp = strict_csp();
    let mut headers = hyper::HeaderMap::new();
    headers.insert(UPGRADE, HeaderValue::from_static("websocket"));
    headers.insert(
        SEC_WEBSOCKET_KEY,
        HeaderValue::from_static("dGhlIHNhbXBsZSBub25jZQ=="),
    );

    // Non-GET never switches protocols.
    let response = ws_handshake_gates(
        &Method::HEAD,
        &headers,
        Some("epoch=7&revision=2"),
        true,
        &csp,
    )
    .unwrap_err();
    assert_eq!(response.status(), StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(response.headers()["allow"], "GET");
    // The upgrade token is required.
    let no_upgrade = hyper::HeaderMap::new();
    let response = ws_handshake_gates(
        &Method::GET,
        &no_upgrade,
        Some("epoch=7&revision=2"),
        true,
        &csp,
    )
    .unwrap_err();
    assert_eq!(response.status(), StatusCode::UPGRADE_REQUIRED);
    // A foreign origin is refused.
    let response = ws_handshake_gates(
        &Method::GET,
        &headers,
        Some("epoch=7&revision=2"),
        false,
        &csp,
    )
    .unwrap_err();
    assert_eq!(response.status(), StatusCode::FORBIDDEN);
    // The subscription cursor is required and numeric.
    for query in [None, Some(""), Some("epoch=7"), Some("epoch=x&revision=2")] {
        let response = ws_handshake_gates(&Method::GET, &headers, query, true, &csp).unwrap_err();
        assert_eq!(
            response.status(),
            StatusCode::BAD_REQUEST,
            "query {query:?}"
        );
    }
    // The RFC 6455 example key derives the documented accept value.
    let (epoch, revision, accept) = ws_handshake_gates(
        &Method::GET,
        &headers,
        Some("epoch=7&revision=2"),
        true,
        &csp,
    )
    .unwrap();
    assert_eq!((epoch, revision), (7, 2));
    assert_eq!(accept, "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=");
}

#[test]
fn validated_host_admits_authorities_and_refuses_ambiguity() {
    let mut headers = hyper::HeaderMap::new();
    assert!(
        validated_host(&headers).is_none(),
        "an absent Host fails closed"
    );
    headers.insert(
        HOST,
        HeaderValue::from_static("aiperf-results.aiperf.svc:8081"),
    );
    assert_eq!(
        validated_host(&headers).as_deref(),
        Some("aiperf-results.aiperf.svc:8081")
    );
    for bad in [
        "two words",
        "evil.example/path",
        "evil.example?query",
        "evil.example#frag",
        "evil.example@userinfo",
        "evil.example\\",
        ":8081",
    ] {
        headers.insert(HOST, HeaderValue::from_str(bad).unwrap());
        assert!(validated_host(&headers).is_none(), "refused host: {bad:?}");
    }
    headers.insert(HOST, HeaderValue::from_static("[fd00::1]:8081"));
    assert_eq!(validated_host(&headers).as_deref(), Some("[fd00::1]:8081"));
}

#[test]
fn request_scoped_headers_derive_from_the_validated_host() {
    let host = "aiperf-results.aiperf.svc:8081";
    let csp = request_csp(host);
    let value = csp.to_str().unwrap();
    assert!(value.contains("connect-src 'self' ws://aiperf-results.aiperf.svc:8081 wss://aiperf-results.aiperf.svc:8081"));
    assert!(value.contains("frame-ancestors 'none'"));
    let origins = request_origins(host);
    assert_eq!(
        origins,
        [
            "http://aiperf-results.aiperf.svc:8081".to_owned(),
            "https://aiperf-results.aiperf.svc:8081".to_owned()
        ]
    );
}

#[tokio::test]
async fn page_leaf_redirects_serves_the_embedded_map_and_refuses_traversal() {
    let csp = request_csp("aiperf-results.aiperf.svc:8081");
    let redirect = page_leaf_response(&Method::GET, RUN_ID, None, &csp);
    assert_eq!(redirect.status(), StatusCode::PERMANENT_REDIRECT);
    assert_eq!(
        redirect.headers()["location"],
        format!("./{RUN_ID}/").as_str()
    );

    let index = page_leaf_response(&Method::GET, RUN_ID, Some(""), &csp);
    assert_eq!(index.status(), StatusCode::OK);
    assert_eq!(index.headers()["content-type"], "text/html; charset=utf-8");
    assert!(index.headers().contains_key("content-security-policy"));
    let body = index.into_body().collect().await.unwrap().to_bytes();
    assert!(
        body.windows(9)
            .any(|window| window == b"<!DOCTYPE".as_slice())
            || body.starts_with(b"<!")
    );
    // The exact-match map refuses traversal and unknown assets.
    for leaf in [
        "../index.html",
        "..%2findex.html",
        "assets/../../roles.rs",
        "nope.js",
    ] {
        let response = page_leaf_response(&Method::GET, RUN_ID, Some(leaf), &csp);
        assert_eq!(response.status(), StatusCode::NOT_FOUND, "leaf {leaf:?}");
    }
    // HEAD carries the GET headers with an empty body.
    let head = page_leaf_response(&Method::HEAD, RUN_ID, Some("app.js"), &csp);
    assert_eq!(head.status(), StatusCode::OK);
    assert!(
        head.headers()["content-length"]
            .to_str()
            .unwrap()
            .parse::<u64>()
            .unwrap()
            > 0
    );
    let body = head.into_body().collect().await.unwrap().to_bytes();
    assert!(body.is_empty());
}

/// The slash redirect must stay inside a gateway's serving prefix. A relative
/// `Location` resolves against the public request URL, so the browser keeps
/// whatever prefix it used; a root-absolute `/eval/<id>/` would escape it.
#[test]
fn page_redirect_is_relative_and_carries_the_query() {
    let csp = request_csp("aiperf-results.aiperf.svc:8081");
    let redirect = page_redirect(&Method::GET, RUN_ID, None, &csp);
    assert_eq!(redirect.status(), StatusCode::PERMANENT_REDIRECT);
    let raw = redirect.headers()["location"].to_str().unwrap();
    assert_eq!(raw, format!("./{RUN_ID}/"));
    assert!(
        !raw.starts_with('/'),
        "a root-absolute Location drops the serving prefix"
    );

    // A deep link survives the trailing-slash canonicalization.
    let with_query = page_redirect(&Method::GET, RUN_ID, Some("trial=abc&tab=transcript"), &csp);
    assert_eq!(
        with_query.headers()["location"],
        format!("./{RUN_ID}/?trial=abc&tab=transcript")
    );

    // Resolve the raw Location exactly as a browser does: at the origin root
    // and behind a stripped `/aiperf` mount, both keep their prefix.
    for (request, expected) in [
        (
            format!("http://h/eval/{RUN_ID}"),
            format!("http://h/eval/{RUN_ID}/"),
        ),
        (
            format!("http://gw/aiperf/eval/{RUN_ID}"),
            format!("http://gw/aiperf/eval/{RUN_ID}/"),
        ),
    ] {
        let resolved = url::Url::parse(&request).unwrap().join(raw).unwrap();
        assert_eq!(resolved.as_str(), expected);
    }
}

#[tokio::test]
async fn snapshot_and_trials_serve_the_hosted_projection() {
    let registry = Registry::new();
    let eval = fixture_eval();
    let csp = strict_csp();

    // Nothing hosted yet: a typed unknown_run, not a bare 404.
    let missing = snapshot_response(
        &registry,
        RUN_ID,
        &Method::GET,
        &csp,
        &TerminalView::default(),
    )
    .await;
    assert_eq!(missing.status(), StatusCode::NOT_FOUND);
    let body = body_json(missing).await;
    assert_eq!(body["error"]["kind"], json!("unknown_run"));

    let envelopes = [envelope(RUN_ID, 7, 1)];
    ingest_batch(&registry, &eval, RUN_ID, 7, &batch(&envelopes)).await;

    let snapshot = snapshot_response(
        &registry,
        RUN_ID,
        &Method::GET,
        &csp,
        &TerminalView::default(),
    )
    .await;
    assert_eq!(snapshot.status(), StatusCode::OK);
    assert_eq!(snapshot.headers()["cache-control"], "no-store");
    assert!(snapshot.headers().contains_key("content-security-policy"));
    let document = body_json(snapshot).await;
    assert_eq!(document["schema"], json!("aiperf.eval.observe/1"));
    assert_eq!(document["run"]["run_id"], json!(RUN_ID));
    assert_eq!(
        document["run"]["deployment"],
        json!({"namespace": "fixture-submission", "name": "fixture-eval", "uid": "fixture-eval-uid"})
    );
    assert_eq!(document["observation_epoch"], json!(7));
    assert_eq!(document["snapshot_revision"], json!(1));
    // The honesty contract: the observation plane never presents seal or
    // release state the receipt plane has not established.
    assert_eq!(document["seal"], json!("not_sealed"));
    assert_eq!(document["release"], json!("unknown"));
    // The terminal axes are provided by the receipt-plane overlay; the
    // push-model trajectory evidence axis is explicitly unsupported until a
    // digest-bound package lands — never absent-by-omission.
    for axis in ["final_report", "resource_release"] {
        assert_eq!(
            document["capabilities"][axis]["status"],
            json!("available"),
            "capability {axis}"
        );
    }
    assert_eq!(
        document["capabilities"]["final_trajectory"]["status"],
        json!("unsupported")
    );

    // Trials: the cursor is required, bounded and bound to the projection.
    let no_cursor = repetitions_response(&registry, RUN_ID, &Method::GET, None, &csp).await;
    assert_eq!(no_cursor.status(), StatusCode::BAD_REQUEST);
    let garbage =
        repetitions_response(&registry, RUN_ID, &Method::GET, Some("cursor=!!!"), &csp).await;
    assert_eq!(garbage.status(), StatusCode::BAD_REQUEST);
    let token = CursorToken {
        run_id: RUN_ID.to_owned(),
        observation_epoch: ObservationEpoch(7),
        revision: 1,
        query_fingerprint: None,
        position: Some(0),
    }
    .encode();
    let page = repetitions_response(
        &registry,
        RUN_ID,
        &Method::GET,
        Some(&format!("cursor={token}")),
        &csp,
    )
    .await;
    assert_eq!(page.status(), StatusCode::OK);
    let document = body_json(page).await;
    assert_eq!(document["repetitions"], json!([]));
    assert_eq!(document["next_cursor"], Value::Null);
    // A foreign run's cursor resyncs with the typed reason.
    let foreign = CursorToken {
        run_id: "kube-fixture-submission~other~fixture-eval-uid".to_owned(),
        observation_epoch: ObservationEpoch(7),
        revision: 0,
        query_fingerprint: None,
        position: Some(0),
    }
    .encode();
    let response = repetitions_response(
        &registry,
        RUN_ID,
        &Method::GET,
        Some(&format!("cursor={foreign}")),
        &csp,
    )
    .await;
    assert_eq!(response.status(), StatusCode::CONFLICT);
    let document = body_json(response).await;
    assert_eq!(document["error"]["kind"], json!("resync_required"));
    assert_eq!(document["error"]["reason"], json!("run_mismatch"));
}

#[tokio::test]
async fn the_session_seam_round_trips_through_the_real_mint_path() {
    // Mint through the real session exchange (TokenReview + SAR + signed
    // cookie), then authorize an observation request with the cookie — the
    // round trip the eval-observe routes compose at every request.
    let api = session_api(true, true);
    let mint = SessionMintRequest {
        namespace: "fixture-submission".to_owned(),
        name: "fixture-eval".to_owned(),
    };
    let response =
        session_mint_authorized(&api, SESSION_KEY, "viewer-token", &mint, 1_000_000).await;
    assert_eq!(response.status(), StatusCode::OK);
    let cookie = response
        .headers()
        .get(hyper::header::SET_COOKIE)
        .unwrap()
        .to_str()
        .unwrap()
        .split(';')
        .next()
        .unwrap()
        .to_owned();

    let mut headers = hyper::HeaderMap::new();
    headers.insert(
        hyper::header::COOKIE,
        HeaderValue::from_str(&cookie).unwrap(),
    );
    let identity = authorize_observation(
        &api,
        SESSION_KEY,
        "fixture-submission",
        "fixture-eval",
        &headers,
        1_000_001,
    )
    .await
    .expect("the minted session authorizes an observation request");
    assert_eq!(
        identity.username,
        "system:serviceaccount:fixture-users:viewer"
    );

    // SAR denial forbids; a forged cookie is unauthorized; expiry lapses.
    let denied = session_api(true, false);
    let response = authorize_observation(
        &denied,
        SESSION_KEY,
        "fixture-submission",
        "fixture-eval",
        &headers,
        1_000_001,
    )
    .await
    .unwrap_err();
    assert_eq!(response.status(), StatusCode::FORBIDDEN);
    let mut forged = hyper::HeaderMap::new();
    forged.insert(
        hyper::header::COOKIE,
        HeaderValue::from_static("__Host-aiperf-eval-observe=v1.forged.bogus"),
    );
    let response = authorize_observation(
        &api,
        SESSION_KEY,
        "fixture-submission",
        "fixture-eval",
        &forged,
        1_000_001,
    )
    .await
    .unwrap_err();
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn the_registry_bounds_hosted_runs_by_recent_activity() {
    let registry = Registry::new();
    let eval = fixture_eval();
    let run_ids: Vec<String> = (0..=MAX_HOSTED_RUNS)
        .map(|ordinal| format!("run-{ordinal:03}"))
        .collect();
    for run_id in &run_ids {
        let envelopes = [envelope(run_id, 7, 1)];
        let response = ingest_batch(&registry, &eval, run_id, 7, &batch(&envelopes)).await;
        assert_eq!(response.status(), StatusCode::OK, "hosting {run_id}");
    }
    // The bound held: the oldest (least-recently-active) run was evicted.
    assert!(
        registry.hosted("run-000").is_none(),
        "the oldest run evicts"
    );
    assert!(registry.hosted("run-064").is_some(), "the newest run hosts");
    assert_eq!(registry.runs.lock().unwrap().len(), MAX_HOSTED_RUNS);
}

#[tokio::test]
async fn the_snapshot_overlay_surfaces_only_established_terminal_axes() {
    let registry = Registry::new();
    let eval = fixture_eval();
    let csp = strict_csp();
    let envelopes = [envelope(RUN_ID, 7, 1)];
    ingest_batch(&registry, &eval, RUN_ID, 7, &batch(&envelopes)).await;

    // Nothing established: the pinned pushed state survives.
    let pending = snapshot_response(
        &registry,
        RUN_ID,
        &Method::GET,
        &csp,
        &TerminalView::default(),
    )
    .await;
    let document = body_json(pending).await;
    assert_eq!(document["final_report"]["status"], json!("pending"));
    assert_eq!(document["seal"], json!("not_sealed"));
    assert_eq!(document["release"], json!("unknown"));

    // The receipt plane's established state overlays, axes distinct.
    let view = TerminalView {
        report: Some(SealedPublication {
            generation: 0,
            manifest_sha256: "a".repeat(64),
            covered_journal_generation: 0,
        }),
        sealed: true,
        release: TerminalRelease::Released,
    };
    let resolved = snapshot_response(&registry, RUN_ID, &Method::GET, &csp, &view).await;
    let document = body_json(resolved).await;
    assert_eq!(
        document["final_report"],
        json!({
            "status": "available",
            "generation": 0,
            "sha256": "a".repeat(64),
            "covered_journal_generation": 0,
        })
    );
    assert_eq!(document["seal"], json!("sealed"));
    assert_eq!(document["release"], json!("released"));

    // Held is established only as held — and never resolves the report.
    let view = TerminalView {
        sealed: true,
        release: TerminalRelease::Held,
        ..Default::default()
    };
    let held = snapshot_response(&registry, RUN_ID, &Method::GET, &csp, &view).await;
    let document = body_json(held).await;
    assert_eq!(document["release"], json!("held"));
    assert_eq!(document["final_report"]["status"], json!("pending"));
}

#[tokio::test]
async fn the_login_fallback_serves_only_the_handoff() {
    let unauthorized = || {
        json_response(
            StatusCode::UNAUTHORIZED,
            json!({"detail": "eval observation requires a current session"}),
        )
    };
    // The document gets the handoff page.
    let response = page_unauthorized_fallback(&Method::GET, "", unauthorized());
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response.headers()["content-type"],
        "text/html; charset=utf-8"
    );
    let body = response.into_body().collect().await.unwrap().to_bytes();
    assert!(
        body.windows(8).any(|w| w == b"login.js".as_slice()),
        "the handoff references its script"
    );
    // Its script is served; every other asset stays refused.
    let response = page_unauthorized_fallback(&Method::GET, "login.js", unauthorized());
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response.headers()["content-type"],
        "application/javascript; charset=utf-8"
    );
    let body = response.into_body().collect().await.unwrap().to_bytes();
    let helper = b"./lib/base.js";
    assert!(
        body.windows(helper.len()).any(|w| w == helper),
        "the handoff script imports its serving-base helper"
    );
    // The helper is served too: refusing it would 401 the handoff's own
    // module graph and strand the login page.
    let response = page_unauthorized_fallback(&Method::GET, "lib/base.js", unauthorized());
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response.headers()["content-type"],
        "application/javascript; charset=utf-8"
    );
    let response = page_unauthorized_fallback(&Method::GET, "app.js", unauthorized());
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    // A forbidden session (authenticated but unauthorized) is not the
    // handoff's business.
    let forbidden = json_response(StatusCode::FORBIDDEN, json!({"detail": "denied"}));
    let response = page_unauthorized_fallback(&Method::GET, "", forbidden);
    assert_eq!(response.status(), StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn the_registry_evicts_the_least_recently_used_run_on_ties() {
    let registry = Registry::new();
    let eval = fixture_eval();
    // Fill to capacity; every creation lands in the same wall second.
    for ordinal in 0..MAX_HOSTED_RUNS {
        let run_id = format!("run-{ordinal:03}");
        let envelopes = [envelope(&run_id, 7, 1)];
        let response = ingest_batch(&registry, &eval, &run_id, 7, &batch(&envelopes)).await;
        assert_eq!(response.status(), StatusCode::OK);
    }
    // Re-read the oldest-created run (now most recently used), then add one
    // more: the second-oldest — never the touched one — evicts.
    assert!(registry.hosted("run-000").is_some());
    let envelopes = [envelope("run-new", 7, 1)];
    let response = ingest_batch(&registry, &eval, "run-new", 7, &batch(&envelopes)).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert!(
        registry.hosted("run-000").is_some(),
        "the recently-used run survives"
    );
    assert!(
        registry.hosted("run-001").is_none(),
        "the least-recently-used run evicts"
    );
    assert!(registry.hosted("run-new").is_some());
}

/// A well-formed `ev1.` reference over fabricated claims for the fixture
/// run: the wire form is public (base64url JSON), so a test can construct
/// one — validity is structural only, and the store's digest and plan
/// checks are what admit or refuse it (the serving edge never trusts the
/// text).
fn evidence_ref_text(plan: &str, target: &str, digest: &str, sealed: bool) -> String {
    use base64::Engine as _;
    let wire = json!({
        "plan": plan,
        "profile": "profile-a",
        "task": "task-one",
        "repetition": 0,
        "trial": 0,
        "target": target,
        "digest": digest,
        "sealed": sealed,
    });
    format!(
        "ev1.{}",
        base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(wire.to_string().as_bytes())
    )
}

/// The landed push-model contract: the detached edge's capability map still
/// STARTS with `final_trajectory` explicitly unsupported — the flip belongs
/// to the first stored package, never to construction — and the evidence
/// leaf serves only what a push established: unknown_run before hosting,
/// not_found for evidence never pushed, the digest-bound page for admitted
/// content, and the shared typed refusals for foreign, mismatched,
/// malformed or badly paged references.
#[tokio::test]
async fn the_detached_edge_serves_only_pushed_digest_bound_evidence() {
    use sha2::Digest as _;
    let csp = strict_csp();
    let registry = Registry::new();
    let eval = fixture_eval();

    // Before hosting: a typed unknown_run like every read route.
    let missing = evidence_response(&registry, RUN_ID, "ev1.x", &Method::GET, None, &csp).await;
    assert_eq!(missing.status(), StatusCode::NOT_FOUND);
    let body = body_json(missing).await;
    assert_eq!(body["error"]["kind"], json!("unknown_run"));

    // The capability map starts explicitly unsupported — never
    // available-by-default and never absent-by-omission — while the
    // receipt-plane terminal axes stay available.
    let map = detached_capabilities();
    assert!(
        matches!(
            map.get(Capability::FinalTrajectory),
            Some(CapabilityStatus::Unsupported {
                reason: TypedReason {
                    code: ReasonCode::DeploymentUnsupported,
                    ..
                }
            })
        ),
        "detached final_trajectory starts explicitly unsupported"
    );
    for capability in [Capability::FinalReport, Capability::ResourceRelease] {
        assert!(
            matches!(map.get(capability), Some(CapabilityStatus::Available)),
            "{capability:?} stays available through the receipt-plane overlay"
        );
    }

    // Host the run with a tempdir spool and admit one package directly
    // (the push route's cluster admission is covered by the
    // kube_native_surface round-trip; this test pins the serving halves).
    let dir = tempfile::tempdir().expect("tempdir");
    let host = registry
        .host_with_spool(RUN_ID, &eval, 7, dir.path().join("evidence"))
        .expect("hosted");
    let content = b"patch bytes under test".to_vec();
    let digest = format!("{:x}", sha2::Sha256::digest(&content));
    let reference_text = evidence_ref_text(&"a".repeat(64), "patch", &digest, false);
    let reference = EvidenceRef::decode(&reference_text).expect("the fabricated reference decodes");

    // Hosted but never pushed: the reference is a typed not_found.
    let absent =
        evidence_response(&registry, RUN_ID, &reference_text, &Method::GET, None, &csp).await;
    assert_eq!(absent.status(), StatusCode::NOT_FOUND);
    let body = body_json(absent).await;
    assert_eq!(body["error"]["kind"], json!("not_found"));

    host.evidence
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .admit(
            7,
            detached::EvidencePackage {
                reference,
                content: content.clone(),
            },
        )
        .expect("the package admits");

    // The admitted reference pages the stored bytes.
    let served =
        evidence_response(&registry, RUN_ID, &reference_text, &Method::GET, None, &csp).await;
    assert_eq!(served.status(), StatusCode::OK);
    let body = body_json(served).await;
    assert_eq!(body["bytes"], json!(content.len() as u64));
    assert_eq!(body["sha256"], json!(digest));
    assert_eq!(
        body["content"],
        json!(String::from_utf8(content).expect("utf8 fixture"))
    );

    // A digest the store does not hold refuses 409 digest_mismatch.
    let wrong_digest = evidence_ref_text(&"a".repeat(64), "patch", &"f".repeat(64), false);
    let mismatch =
        evidence_response(&registry, RUN_ID, &wrong_digest, &Method::GET, None, &csp).await;
    assert_eq!(mismatch.status(), StatusCode::CONFLICT);
    let body = body_json(mismatch).await;
    assert_eq!(body["error"]["kind"], json!("digest_mismatch"));

    // A foreign plan binding refuses 403 out_of_scope.
    let foreign = evidence_ref_text(&"c".repeat(64), "patch", &digest, false);
    let foreign = evidence_response(&registry, RUN_ID, &foreign, &Method::GET, None, &csp).await;
    assert_eq!(foreign.status(), StatusCode::FORBIDDEN);
    let body = body_json(foreign).await;
    assert_eq!(body["error"]["kind"], json!("out_of_scope"));

    // A malformed reference refuses 403; a bad page grammar refuses 400.
    let malformed = evidence_response(
        &registry,
        RUN_ID,
        "ev1.not-a-reference",
        &Method::GET,
        None,
        &csp,
    )
    .await;
    assert_eq!(malformed.status(), StatusCode::FORBIDDEN);
    let bad_page = evidence_response(
        &registry,
        RUN_ID,
        &reference_text,
        &Method::GET,
        Some("offset=nope"),
        &csp,
    )
    .await;
    assert_eq!(bad_page.status(), StatusCode::BAD_REQUEST);
    let body = body_json(bad_page).await;
    assert_eq!(body["error"]["kind"], json!("page_invalid"));

    // The capability flip is the store's proof, applied by the push route:
    // once established, the snapshot advertises the axis available.
    establish_trajectory_capability(&host).await;
    let snapshot = snapshot_response(
        &registry,
        RUN_ID,
        &Method::GET,
        &csp,
        &TerminalView::default(),
    )
    .await;
    let document = body_json(snapshot).await;
    assert_eq!(
        document["capabilities"]["final_trajectory"]["status"],
        json!("available")
    );
}

/// The producer-restart coherence rule: an observation-channel restart (a
/// newer admitted writer epoch) rotates the evidence store in the SAME
/// hosted-run epoch transition that swaps the projection — an old-epoch
/// reference must refuse, even before any new-epoch evidence push.
#[tokio::test]
async fn an_observation_driven_restart_retires_old_epoch_evidence() {
    use sha2::Digest as _;
    let csp = strict_csp();
    let registry = Registry::new();
    let eval = fixture_eval();
    let dir = tempfile::tempdir().expect("tempdir");
    let spool = dir.path().join("evidence");
    let host = registry
        .host_with_spool(RUN_ID, &eval, 7, spool.clone())
        .expect("hosted");

    // Epoch 7: admit a package and serve it.
    let content = b"epoch-7 patch".to_vec();
    let digest = format!("{:x}", sha2::Sha256::digest(&content));
    let reference_text = evidence_ref_text(&"a".repeat(64), "patch", &digest, false);
    let reference = EvidenceRef::decode(&reference_text).expect("decodes");
    host.evidence
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .admit(7, detached::EvidencePackage { reference, content })
        .expect("admitted");
    let served =
        evidence_response(&registry, RUN_ID, &reference_text, &Method::GET, None, &csp).await;
    assert_eq!(served.status(), StatusCode::OK, "the epoch-7 read serves");

    // The restart arrives on the observation channel: the projection swap
    // and the evidence rotation are one hosted-run transition.
    let restart = ingest_batch(
        &registry,
        &eval,
        RUN_ID,
        8,
        &batch(&[envelope(RUN_ID, 8, 1)]),
    )
    .await;
    assert_eq!(
        restart.status(),
        StatusCode::OK,
        "the epoch-8 batch applies"
    );

    // The old-epoch reference refuses — never served across the restart.
    let stale =
        evidence_response(&registry, RUN_ID, &reference_text, &Method::GET, None, &csp).await;
    assert_eq!(stale.status(), StatusCode::NOT_FOUND);
    let body = body_json(stale).await;
    assert_eq!(body["error"]["kind"], json!("not_found"));
    assert!(
        !spool.join("7").exists(),
        "the superseded epoch's spool is removed"
    );
    // The restarted projection restarts the capability honestly: the new
    // epoch has no evidence until its own first package lands.
    let snapshot = snapshot_response(
        &registry,
        RUN_ID,
        &Method::GET,
        &csp,
        &TerminalView::default(),
    )
    .await;
    let document = body_json(snapshot).await;
    assert_eq!(
        document["capabilities"]["final_trajectory"]["status"],
        json!("unsupported")
    );
}

/// The reverse ordering: an evidence-FIRST restart funnels
/// through the same hosted-run epoch transition — the projection swaps, the
/// old epoch's evidence retires, and a newer observation batch then sees the
/// current epoch (no second swap to strand the evidence). A repeat or stale
/// transition is a no-op/refusal.
#[tokio::test]
async fn an_evidence_first_restart_carries_one_coherent_epoch_transition() {
    use sha2::Digest as _;
    let csp = strict_csp();
    let registry = Registry::new();
    let eval = fixture_eval();
    let dir = tempfile::tempdir().expect("tempdir");
    let spool = dir.path().join("evidence");
    let host = registry
        .host_with_spool(RUN_ID, &eval, 7, spool.clone())
        .expect("hosted");

    // Epoch 7 evidence served.
    let content = b"epoch-7 patch".to_vec();
    let digest = format!("{:x}", sha2::Sha256::digest(&content));
    let reference_text = evidence_ref_text(&"a".repeat(64), "patch", &digest, false);
    let reference = EvidenceRef::decode(&reference_text).expect("decodes");
    host.evidence
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .admit(7, detached::EvidencePackage { reference, content })
        .expect("admitted");

    // The evidence push's epoch transition (the shared guarded section):
    // projection swaps to 8, the store rotates, and the old reference
    // refuses.
    let rotated = match host.push_guard(8).await {
        Ok((guard, rotated)) => {
            drop(guard);
            rotated
        }
        Err(_) => panic!("the transition"),
    };
    assert!(rotated, "the first transition to 8 rotates");
    assert_eq!(host.projector.lock().await.epoch().0, 8);
    assert_eq!(
        host.evidence
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .epoch(),
        8,
        "the store and the projection share one epoch"
    );
    let stale =
        evidence_response(&registry, RUN_ID, &reference_text, &Method::GET, None, &csp).await;
    assert_eq!(
        stale.status(),
        StatusCode::NOT_FOUND,
        "old-epoch evidence retired"
    );

    // A repeat transition is a no-op; an older epoch refuses.
    let repeat = host.push_guard(8).await.expect("repeat is a no-op");
    assert!(!repeat.1);
    drop(repeat.0);
    assert!(host.push_guard(7).await.is_err(), "an older epoch refuses");

    // The new epoch's trajectory package then establishes the capability on
    // the CURRENT projection — and a later observation batch at 8 does not
    // swap it away.
    let trajectory_content = br#"{"schema":"aiperf.eval.evidence.trajectory/1","header":{"identity":"profile-a/task-one/rep-0/trial-0","sealed":true,"sensitivity":"sensitive","trajectory_sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","record_count":0,"sessions":0,"model_calls_completed":0,"model_calls_failed":0,"format_errors":0,"tool_calls_completed":0,"uncached_input_tokens":0,"cached_input_tokens":0,"output_tokens":0},"rows":[]}"#.to_vec();
    let trajectory_digest = format!("{:x}", sha2::Sha256::digest(&trajectory_content));
    let trajectory_ref = evidence_ref_text(&"a".repeat(64), "trajectory", &trajectory_digest, true);
    let trajectory = EvidenceRef::decode(&trajectory_ref).expect("decodes");
    host.evidence
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .admit(
            8,
            detached::EvidencePackage {
                reference: trajectory,
                content: trajectory_content,
            },
        )
        .expect("the epoch-8 trajectory admits");
    host.projector
        .lock()
        .await
        .establish_capability(Capability::FinalTrajectory);
    // The observation batch at the same epoch applies WITHOUT a swap: the
    // capability the evidence push established survives.
    let batch_response = ingest_batch(
        &registry,
        &eval,
        RUN_ID,
        8,
        &batch(&[envelope(RUN_ID, 8, 1)]),
    )
    .await;
    assert_eq!(batch_response.status(), StatusCode::OK);
    let snapshot = snapshot_response(
        &registry,
        RUN_ID,
        &Method::GET,
        &csp,
        &TerminalView::default(),
    )
    .await;
    let document = body_json(snapshot).await;
    assert_eq!(
        document["capabilities"]["final_trajectory"]["status"],
        json!("available"),
        "the capability established by the evidence-first push survives the observation batch"
    );
    // And the pushed trajectory serves.
    let served =
        evidence_response(&registry, RUN_ID, &trajectory_ref, &Method::GET, None, &csp).await;
    assert_eq!(
        served.status(),
        StatusCode::OK,
        "the new epoch's trajectory serves"
    );
}

/// The barrier-controlled regressions: ONE per-host transition
/// guard serializes the epoch check, the store rotation, the projection
/// swap, and each route's mutation — no non-atomic recheck anywhere. (a) A
/// transition paused between the store rotation and the projection swap
/// excludes a stale evidence flip: the guarded section refuses the
/// superseded epoch without running its mutation. (b) The same pause
/// excludes a stale observation batch: refused whole, never applied as
/// counted drops into the restarted projection.
#[tokio::test]
async fn a_paused_transition_excludes_stale_mutations() {
    use sha2::Digest as _;
    let csp = strict_csp();
    let registry = Registry::new();
    let eval = fixture_eval();
    let dir = tempfile::tempdir().expect("tempdir");
    let spool = dir.path().join("evidence");
    let host = registry
        .host_with_spool(RUN_ID, &eval, 7, spool.clone())
        .expect("hosted");

    // Epoch 7 trajectory evidence admitted and served.
    let content = br#"{"schema":"aiperf.eval.evidence.trajectory/1","header":{"identity":"profile-a/task-one/rep-0/trial-0","sealed":true,"sensitivity":"sensitive","trajectory_sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","record_count":0,"sessions":0,"model_calls_completed":0,"model_calls_failed":0,"format_errors":0,"tool_calls_completed":0,"uncached_input_tokens":0,"cached_input_tokens":0,"output_tokens":0},"rows":[]}"#.to_vec();
    let digest = format!("{:x}", sha2::Sha256::digest(&content));
    let reference_text = evidence_ref_text(&"a".repeat(64), "trajectory", &digest, true);
    let reference = EvidenceRef::decode(&reference_text).expect("decodes");
    host.evidence
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .admit(7, detached::EvidencePackage { reference, content })
        .expect("admitted");

    // Arm the transition pause, then drive the transition to 8 from an
    // observation batch in a task: it pauses between the store rotation and
    // the projection swap, holding the transition guard.
    let barrier = Arc::new(tokio::sync::Barrier::new(2));
    *host
        .transition_pause
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(barrier.clone());
    let transition = tokio::spawn({
        let registry = registry.clone();
        let eval = eval.clone();
        async move {
            ingest_batch(
                &registry,
                &eval,
                RUN_ID,
                8,
                &batch(&[envelope(RUN_ID, 8, 1)]),
            )
            .await
        }
    });
    barrier.wait().await;

    // (a) A stale flip trials while the transition is paused between the
    // rotation and the swap: its guarded section refuses the superseded
    // epoch — the mutation never runs.
    let stale_flip = host.push_guard(7).await;
    assert!(
        stale_flip.is_err(),
        "the stale flip never enters the mutation"
    );
    assert_eq!(stale_flip.unwrap_err().status(), StatusCode::CONFLICT);

    // The transition completes; its own batch applied under the guard.
    let response = transition.await.expect("the transition task joins");
    assert_eq!(
        response.status(),
        StatusCode::OK,
        "the transition's batch applied"
    );
    assert_eq!(host.projector.lock().await.epoch().0, 8);
    assert!(
        !spool.join("7").exists(),
        "the superseded epoch's spool was retired by the transition"
    );

    // (b) An observation batch resuming at the superseded epoch is refused
    // whole — never applied as counted drops.
    let stale_batch = ingest_batch(
        &registry,
        &eval,
        RUN_ID,
        7,
        &batch(&[envelope(RUN_ID, 7, 2)]),
    )
    .await;
    assert_eq!(
        stale_batch.status(),
        StatusCode::CONFLICT,
        "the stale batch refuses whole"
    );

    // And the retired epoch-7 evidence never reappears.
    let stale =
        evidence_response(&registry, RUN_ID, &reference_text, &Method::GET, None, &csp).await;
    assert_eq!(stale.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn established_subscription_rechecks_current_key_at_sixty_seconds() {
    use aiperf_core::clock::{Clock, SimClock};
    use std::cell::Cell;
    use std::rc::Rc;

    let api = session_api(true, true);
    let mint = SessionMintRequest {
        namespace: "fixture-submission".to_owned(),
        name: "fixture-eval".to_owned(),
    };
    let response =
        session_mint_authorized(&api, SESSION_KEY, "viewer-token", &mint, 1_000_000).await;
    let cookie = response.headers()[hyper::header::SET_COOKIE]
        .to_str()
        .unwrap()
        .split(';')
        .next()
        .unwrap();
    let mut headers = hyper::HeaderMap::new();
    headers.insert(
        hyper::header::COOKIE,
        HeaderValue::from_str(cookie).unwrap(),
    );
    let eval = fixture_eval();
    // Successful handshake; the cookie is nowhere near expiry.
    authorize_observation(
        &api,
        SESSION_KEY,
        &eval.namespace,
        &eval.name,
        &headers,
        1_000_000,
    )
    .await
    .unwrap();
    for (rotate, deny, missing_key, expected) in [
        (false, false, false, true), // revocation control: unchanged key/RBAC stays authorized
        (true, false, false, false),
        (false, true, false, false),
        (false, false, true, false),
    ] {
        let clock = Rc::new(SimClock::new());
        let rotated = Cell::new(false);
        let loads = Cell::new(0);
        let review = session_api(true, !deny);
        #[expect(
            clippy::result_large_err,
            reason = "The injected key loader preserves the authorization boundary's ready HTTP rejection type."
        )]
        let load_key = || {
            loads.set(loads.get() + 1);
            if missing_key {
                return Err(eval_results::session_unavailable());
            }
            Ok(if rotated.get() {
                b"rotated-session-key-32-bytes-long!".to_vec()
            } else {
                SESSION_KEY.to_vec()
            })
        };
        let mut check = Box::pin(subscription_authorized_after(
            clock.clone().sleep(RECHECK_INTERVAL.as_nanos() as i64),
            &review,
            &eval,
            &headers,
            load_key,
            || 1_000_000 + (clock.now_ns() / 1_000_000_000) as u64,
        ));
        assert!(futures::poll!(check.as_mut()).is_pending());
        rotated.set(rotate);
        clock.advance_to(59_000_000_000);
        assert!(futures::poll!(check.as_mut()).is_pending());
        assert_eq!(loads.get(), 0, "do not cache the key before the cadence");
        clock.advance_to(60_000_000_000);
        assert_eq!(check.await, expected);
        assert_eq!(loads.get(), 1);
        if rotate {
            let refusal = authorize_observation(
                &review,
                b"rotated-session-key-32-bytes-long!",
                &eval.namespace,
                &eval.name,
                &headers,
                1_000_060,
            )
            .await
            .unwrap_err();
            assert_eq!(
                refusal.status(),
                StatusCode::UNAUTHORIZED,
                "old cookie cannot reconnect"
            );
        }
    }
}

#[tokio::test]
async fn oversized_provisional_event_resets_live_and_refuses_replay() {
    let registry = Registry::new();
    let eval = fixture_eval();
    let host = registry.host_for_push(RUN_ID, &eval, 7).unwrap();
    let mut receiver = host.frames.subscribe();
    let mut large = envelope(RUN_ID, 7, 1);
    large.authority = Authority::ProvisionalObservation;
    large.journal = None;
    large.payload = host.projector.lock().await.summary_payload();
    if let ObservationPayload::RunSummaryObserved { final_report, .. } = &mut large.payload {
        *final_report = ReportStatus::Available {
            generation: 0,
            sha256: String::new(),
            covered_journal_generation: 0,
        };
    }
    let overhead = large.encode().unwrap().len();
    if let ObservationPayload::RunSummaryObserved {
        final_report: ReportStatus::Available { sha256, .. },
        ..
    } = &mut large.payload
    {
        *sha256 = "a".repeat(bounds::MAX_EVENT_FRAME_BYTES - overhead);
    }
    // The envelope itself fits decode; adding the WS wrapper crosses the bound.
    assert!(ObservationEnvelope::decode(large.encode().unwrap().as_bytes()).is_ok());
    assert!(event_frame(&large).is_err());
    let ack = body_json(ingest_batch(&registry, &eval, RUN_ID, 7, &batch(&[large])).await).await;
    assert_eq!(ack["applied"], json!(1));
    let frame: Value = serde_json::from_str(&receiver.try_recv().unwrap()).unwrap();
    assert_eq!(frame["frame"], "resync_required");
    let projector = host.projector.lock().await;
    assert!(matches!(
        ws_bridge_frames(&projector, RUN_ID, 7, 0),
        Err(Some(_))
    ));
}
