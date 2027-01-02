// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cross-process coverage for a **multi-phase** distributed run, and for the
//! controller-owned credit routing that `runtime.dispatch: centralized`
//! selects.
//!
//! Live tests drive a real `aiperf` controller process that spawns real
//! `aiperf --worker-group` children through the production `LocalLauncher`, over
//! real Velo, against an in-process mock inference server: the same path a user
//! gets from `aiperf profile --config ...` with `runtime.worker_groups > 1`.
//! SimClock companions pin exact controller-router boundaries independently of
//! host load. SIGSTOP/SIGKILL, socket readiness, and subprocess exit controls
//! deliberately retain real watchdogs: virtual time cannot drive another process.
//!
//! # Why this file exists
//!
//! The controller-owned credit lane (the `dispatch: centralized` distributed
//! path) was built and activated without any executed cross-process run behind
//! it — every test covering it drove one side of the lane, or both sides in one
//! process, on a single Velo instance. That gap hid a defect no in-process test
//! could reach: the controller addressed its credit commands to the worker
//! group's registration Velo instance rather than to the separate instance its
//! credit lane is bound on, so every centralized distributed run failed on an
//! unanswered Velo handshake. This file is the executed proof of the fixed
//! path, and its permanent guard.
//!
//! # The phase list is authored explicitly
//!
//! `credit_activation::plan_controller_owned_routing` admits only what the
//! shipped issuer can express: a positive `requests`/`sessions`/`duration`
//! bound per phase, a `concurrency`/`poisson`/`gamma`/`constant` shape, the
//! ramp and rate-series actuators over those, no adaptive scale, and more than
//! one execution worker per worker group. A multi-turn dataset is admitted
//! when the controller can reproduce its per-conversation turn counts — an
//! authored `randomSeed` and the `sequential` sampler — which the multi-turn
//! test at the end of this file exercises. The configs below sit inside all of
//! that deliberately: a run outside those bounds is refused at startup and
//! would prove nothing about the supported shape.

use crate::common;
use common::*;

/// Two active controller-owned credits, one per group, on the production router.
/// Shared only by these e2e companions; the live tests still prove process/Velo wiring.
pub(super) fn virtual_credit_topology() -> (
    std::rc::Rc<aiperf_core::clock::SimClock>,
    aiperf_engine::distributed::credit::router::ControllerCreditRouter,
    Vec<aiperf_engine::distributed::credit::protocol::RoutedCreditCommand>,
) {
    use aiperf_engine::distributed::credit::protocol::{
        WorkerGroupCreditEvent, WorkerGroupCreditFrame, worker_group_worker_id,
    };
    use aiperf_engine::distributed::credit::router::{
        ControllerCreditRouter, CreditEventOutcome, CreditPlacement, IssueCredit,
    };
    use aiperf_workloads::routing::ids::{CorrelationId, Tick};

    let clock = std::rc::Rc::new(aiperf_core::clock::SimClock::new_at(1));
    let mut router = ControllerCreditRouter::new(2, clock.clone());
    for group in 0..2 {
        assert_eq!(
            router
                .apply_event(&WorkerGroupCreditFrame::new(
                    group,
                    0,
                    WorkerGroupCreditEvent::Connected {
                        worker: worker_group_worker_id(group),
                        worker_slots: 2,
                        at: Tick(1),
                    },
                ))
                .unwrap(),
            CreditEventOutcome::Registered,
        );
    }
    let mut commands = Vec::new();
    for ordinal in 0..2 {
        let placement = router
            .route(&IssueCredit {
                cache_bust: None,
                x_correlation_id: CorrelationId::from(format!("virtual-session-{ordinal}")),
                parent_correlation_id: None,
                conversation_index: ordinal,
                turn_index: 0,
                is_final_turn: true,
                has_forks: false,
                dispatch_ordinal: ordinal,
                phase_credit_index: ordinal,
                no_request: false,
                agentic: None,
                graph_loop: None,
            })
            .unwrap();
        let CreditPlacement::Dispatch(command) = placement else {
            panic!("a connected topology must dispatch both credits");
        };
        assert_eq!(command.worker_group_id, ordinal as u32);
        commands.push(*command);
    }
    (clock, router, commands)
}

/// The exact silence cutoff and two-strike confirmation behind the SIGSTOP
/// controls below. Only group zero stops heartbeating; eviction reclaims its
/// active credit exactly once while the survivor remains able to route.
#[test]
fn simclock_silent_group_requires_two_strikes_and_reclaims_only_its_credit() {
    use aiperf_engine::distributed::credit::protocol::{
        ControllerCreditCommand, WorkerGroupCreditEvent, WorkerGroupCreditFrame,
        worker_group_worker_id,
    };
    use aiperf_workloads::routing::events::CreditReturnKind;
    use aiperf_workloads::routing::ids::Tick;

    let (clock, mut router, commands) = virtual_credit_topology();
    let cutoff = clock.now_ns() + 1_000_000_000;
    let sweep_ns = 250_000_000;
    for now in [cutoff - 1, cutoff, cutoff + 1, cutoff + 1 + sweep_ns] {
        clock.advance_to(now);
        router
            .apply_event(&WorkerGroupCreditFrame::new(
                1,
                1,
                WorkerGroupCreditEvent::Pong {
                    worker: worker_group_worker_id(1),
                    ping_at: Tick(now as u64),
                    at: Tick(now as u64),
                },
            ))
            .unwrap();
        let outcome = router.sweep_stale_worker_groups(1_000_000_000, sweep_ns as u64);
        assert!(outcome.skipped.is_none(), "{outcome:?}");
        if now <= cutoff {
            assert!(outcome.suspected.is_empty() && outcome.evicted.is_empty());
        } else if now == cutoff + 1 {
            assert_eq!(outcome.suspected, [worker_group_worker_id(0)]);
            assert!(outcome.evicted.is_empty());
        } else {
            assert!(outcome.suspected.is_empty());
            assert_eq!(outcome.evicted.len(), 1);
            let loss = &outcome.evicted[0];
            assert_eq!(loss.worker, worker_group_worker_id(0));
            assert!(loss.anomalous);
            assert_eq!(loss.terminal_returns.len(), 1);
            let ControllerCreditCommand::Credit(credit) = &commands[0].command else {
                unreachable!()
            };
            assert_eq!(loss.terminal_returns[0].credit, credit.credit);
            assert_eq!(loss.terminal_returns[0].kind, CreditReturnKind::WorkerLoss);
        }
    }
    assert!(!router.is_registered(0));
    assert!(router.is_registered(1));
    assert_eq!(router.active_credits(1).unwrap(), 1);
    assert!(
        router
            .sweep_stale_worker_groups(1_000_000_000, sweep_ns as u64)
            .evicted
            .is_empty()
    );
}

/// Worker-group processes the controller spawns. Two is the smallest topology
/// that can distinguish "the controller placed this" from "one process did
/// everything".
const WORKER_GROUPS: u32 = 2;

/// Total execution workers across the run. Admission divides this by
/// [`WORKER_GROUPS`], and refuses controller-owned routing at one worker per
/// group (a single-worker group takes the single-thread scheduled arm and would
/// never reach the credit-driven `run_centralized` path).
const WORKERS: u32 = 4;

/// Warmup request budget. Excluded from results, so it is visible only in the
/// per-record artifact's `phase_name` and in the count difference.
const WARMUP_REQUESTS: u32 = 4;

/// Profiling request budget, and therefore the run's reported `request_count`.
const PROFILING_REQUESTS: u32 = 24;

/// Synthetic conversations. Controller-owned routing names absolute
/// conversation positions over the whole corpus, so this is what admission
/// reads as the cursor's bound.
const CONVERSATIONS: u32 = 40;

/// A metrics endpoint whose counter advances on every GET, preventing slim
/// JSONL duplicate suppression from hiding a final boundary scrape.
struct PhaseCounterServer {
    url: String,
    #[cfg(unix)]
    blocked: std::sync::Arc<std::sync::atomic::AtomicBool>,
    #[cfg(unix)]
    delayed_millis: std::sync::Arc<std::sync::atomic::AtomicU64>,
    release: std::sync::Arc<tokio::sync::Semaphore>,
    stop: Option<tokio::sync::oneshot::Sender<()>>,
    task: Option<std::thread::JoinHandle<()>>,
}

impl PhaseCounterServer {
    fn start() -> Self {
        Self::with_blocked_scrape(None)
    }

    fn with_blocked_scrape(block_at: Option<u64>) -> Self {
        Self::with_scrape_gate(block_at, None)
    }

    fn with_scrape_gate(block_at: Option<u64>, delay: Option<std::time::Duration>) -> Self {
        let delayed_millis = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let handler_delayed_millis = delayed_millis.clone();
        let blocked = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let release = std::sync::Arc::new(tokio::sync::Semaphore::new(0));
        let handler_blocked = blocked.clone();
        let handler_release = release.clone();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let url = format!("http://{}/metrics", listener.local_addr().unwrap());
        let (stop, stopped) = tokio::sync::oneshot::channel();
        let (ready, started) = std::sync::mpsc::channel();
        let task = std::thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            runtime.block_on(async move {
                let counter = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
                let app = axum::Router::new().route(
                    "/metrics",
                    axum::routing::get(move || {
                        let value = counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
                        let blocked = handler_blocked.clone();
                        let release = handler_release.clone();
                        let delayed_millis = handler_delayed_millis.clone();
                        async move {
                            if block_at == Some(value) {
                                blocked.store(true, std::sync::atomic::Ordering::SeqCst);
                                if let Some(delay) = delay {
                                    let started = std::time::Instant::now();
                                    tokio::time::sleep(delay).await;
                                    delayed_millis.store(
                                        started.elapsed().as_millis() as u64,
                                        std::sync::atomic::Ordering::SeqCst,
                                    );
                                } else {
                                    release.acquire().await.unwrap().forget();
                                }
                            }
                            format!(
                                "# TYPE distributed_phase_probe_total counter\n\
                                 distributed_phase_probe_total {value}\n"
                            )
                        }
                    }),
                );
                let listener = tokio::net::TcpListener::from_std(listener).unwrap();
                ready.send(()).unwrap();
                axum::serve(listener, app)
                    .with_graceful_shutdown(async {
                        let _ = stopped.await;
                    })
                    .await
                    .unwrap();
            });
        });
        started.recv().unwrap();
        Self {
            url,
            #[cfg(unix)]
            blocked,
            #[cfg(unix)]
            delayed_millis,
            release,
            stop: Some(stop),
            task: Some(task),
        }
    }
}

impl Drop for PhaseCounterServer {
    fn drop(&mut self) {
        self.release.add_permits(1);
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
        if let Some(task) = self.task.take() {
            task.join().unwrap();
        }
    }
}

/// A two-phase Config-v2 run against `url`, optionally selecting a dispatch
/// mode. `dispatch: None` leaves `runtime.dispatch` absent, which
/// `resolve_dispatch` resolves to the default (`centralized`).
fn two_phase_config(url: &str, dispatch: Option<&str>) -> String {
    let dispatch_line = match dispatch {
        Some(mode) => format!("  dispatch: {mode}\n"),
        None => String::new(),
    };
    format!(
        "schemaVersion: \"2.0\"\n\
         benchmark:\n\
        \x20 models: [{DEFAULT_MODEL}]\n\
        \x20 endpoint:\n\
        \x20   urls: [\"{url}\"]\n\
        \x20   type: chat\n\
        \x20   streaming: true\n\
        \x20 dataset:\n\
        \x20   type: synthetic\n\
        \x20   entries: {CONVERSATIONS}\n\
        \x20   prompts:\n\
        \x20     isl: 32\n\
        \x20     osl: 8\n\
        \x20 phases:\n\
        \x20   - name: warmup\n\
        \x20     type: concurrency\n\
        \x20     requests: {WARMUP_REQUESTS}\n\
        \x20     concurrency: 2\n\
        \x20   - name: profiling\n\
        \x20     type: concurrency\n\
        \x20     requests: {PROFILING_REQUESTS}\n\
        \x20     concurrency: 4\n\
         \n\
         runtime:\n\
        \x20 workers: {WORKERS}\n\
        \x20 worker_groups: {WORKER_GROUPS}\n\
         {dispatch_line}\
        \x20 ui: none\n"
    )
}

/// Write `config` beside `dir` and run it through the real `aiperf` binary with
/// JSONL server metrics. The harness appends `--artifact-dir` and `--tokenizer`;
/// everything else is authored, so the CLI overlay cannot reshape the topology.
fn run_two_phase(
    h: &AIPerfHarness,
    dir: &tempfile::TempDir,
    dispatch: Option<&str>,
    secs: u64,
) -> (RunResult, PhaseCounterServer) {
    let metrics = PhaseCounterServer::start();
    let cfg = dir.path().join("two_phase.yaml");
    std::fs::write(&cfg, two_phase_config(&h.mock.url, dispatch)).expect("write two-phase config");
    let result = h.run_timeout_env_in_artifact_dir(
        &format!(
            "--config {} --random-seed 42 --log-level debug \
             --server-metrics-formats jsonl --server-metrics {}",
            cfg.display(),
            metrics.url
        ),
        secs,
        &[("AIPERF_SERVER_METRICS_COLLECTION_INTERVAL", "300")],
        dir.path(),
    );
    (result, metrics)
}

/// Per-record `(phase_name, global_dispatch_index)` pairs from the merged
/// artifact, which is what the controller actually wrote — not a value the test
/// kept.
fn phase_ordinals(result: &RunResult) -> std::collections::BTreeMap<String, Vec<u64>> {
    let mut by_phase: std::collections::BTreeMap<String, Vec<u64>> = Default::default();
    for record in result.artifacts.jsonl() {
        let metadata = &record["metadata"];
        let phase = metadata["phase_name"]
            .as_str()
            .expect("record metadata carries phase_name")
            .to_string();
        let ordinal = metadata["global_dispatch_index"]
            .as_u64()
            .expect("record metadata carries global_dispatch_index");
        by_phase.entry(phase).or_default().push(ordinal);
    }
    for ordinals in by_phase.values_mut() {
        ordinals.sort_unstable();
    }
    by_phase
}

/// Pin the exact boundary sequence on a counter that advances on every GET.
/// START/END or duplicate cadence rows cannot stand in for the final captures.
/// The long collection interval excludes later cadence, and endpoint ownership
/// keeps the counter within one worker group's clock domain.
fn assert_server_metrics_phase_tags(result: &RunResult, endpoint: &str) {
    let records = result.artifacts.server_metrics_jsonl();
    let values = |phase: &str| {
        let mut values = records
            .iter()
            .filter(|record| {
                record["endpoint_url"] == endpoint && record["benchmark_phase"] == phase
            })
            .map(|record| {
                record["metrics"]["distributed_phase_probe"][0]["value"]
                    .as_f64()
                    .expect("numeric distributed phase counter") as u64
            })
            .collect::<Vec<_>>();
        values.sort_unstable();
        values
    };
    assert_eq!(
        values("warmup"),
        vec![1, 2, 3, 4, 5],
        "activation/START/immediate-cadence/END/final warmup sequence: {records:?}"
    );
    assert_eq!(
        values("profiling"),
        vec![6, 7, 8, 9],
        "START/immediate-cadence/END/final profiling sequence: {records:?}"
    );
}

/// Real scheduled consumers exit at PhaseComplete before either final scrape
/// finishes. Both healthy processes must still prove health without synthetic
/// readiness/completion, through a delay longer than two silence cutoffs.
#[cfg(unix)]
#[tokio::test]
async fn healthy_final_warmup_scrapes_outlive_credit_consumers_without_eviction() {
    let h = AIPerfHarness::new().await;
    let dir = tempfile::TempDir::new().unwrap();
    let metrics: Vec<_> = (0..2)
        .map(|_| {
            PhaseCounterServer::with_scrape_gate(Some(5), Some(std::time::Duration::from_secs(22)))
        })
        .collect();
    let cfg = dir.path().join("healthy_final_scrapes.yaml");
    std::fs::write(&cfg, two_phase_config(&h.mock.url, Some("centralized"))).unwrap();
    let r = h.run_timeout_env_in_artifact_dir(
        &format!("--config {} --random-seed 42 --log-level debug --server-metrics-formats jsonl --server-metrics {} {}",
            cfg.display(), metrics[0].url, metrics[1].url),
        180,
        &[
            ("AIPERF_DISTRIBUTED_CREDIT_LIVENESS_TIMEOUT_SECS", "10"),
            ("AIPERF_SERVER_METRICS_COLLECTION_INTERVAL", "300"),
            ("AIPERF_SERVER_METRICS_WARMUP_BOUNDARY_TIMEOUT", "60"),
        ],
        dir.path(),
    );
    assert!(
        r.success(),
        "healthy finalization failed: stdout={} stderr={}",
        r.stdout,
        r.stderr
    );
    assert!(
        r.stdout
            .contains("controller awaiting server-metrics warmup finalization")
    );
    let acks: Vec<_> = r
        .stdout
        .lines()
        .filter(|line| line.contains("server-metrics warmup flush acknowledged"))
        .collect();
    assert_eq!(
        acks.len(),
        2,
        "both actual final flushes must acknowledge: {}",
        r.stdout
    );
    for endpoint in &metrics {
        let delay_ms = endpoint
            .delayed_millis
            .load(std::sync::atomic::Ordering::SeqCst);
        assert!(
            (22_000..30_000).contains(&delay_ms),
            "actual final scrape delay {delay_ms}ms must span >2 cutoffs but fit its 30s scrape budget"
        );
        assert_server_metrics_phase_tags(&r, &endpoint.url);
        println!("healthy final scrape {} delayed {delay_ms}ms", endpoint.url);
    }
    for forbidden in [
        "evicting silent worker group",
        "ABSENT",
        "FAILED",
        "collect timeout",
    ] {
        assert!(
            !r.stdout.contains(forbidden) && !r.stderr.contains(forbidden),
            "healthy process excluded ({forbidden}): {} {}",
            r.stdout,
            r.stderr
        );
    }
    assert_eq!(r.artifacts.request_count(), f64::from(PROFILING_REQUESTS));
    let exported: serde_json::Value = serde_json::from_slice(
        &std::fs::read(dir.path().join("profile_export_aiperf.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        exported["is_complete"], true,
        "healthy metrics must remain complete: {exported}"
    );
    assert!(
        exported
            .get("incomplete_reason")
            .is_none_or(serde_json::Value::is_null),
        "healthy metrics must remain complete: {exported}"
    );
    println!(
        "healthy finalization raw metrics: {:?}",
        r.artifacts.server_metrics_jsonl()
    );
    println!("healthy finalization raw export: {exported}");
}

/// Check the exported oracle credit number when warmup's actual dispatch count
/// cannot be inferred from its authored request budget. The number of warmup
/// requests may vary with the real clock; the profiling numbering invariant cannot.
async fn assert_phase_credit_numbers(warmup_requests: Option<u32>) {
    let h = AIPerfHarness::new().await;
    let dir = tempfile::TempDir::new().unwrap();
    let budget = warmup_requests.map_or(String::new(), |requests| {
        format!("      requests: {requests}\n")
    });
    let config = two_phase_config(&h.mock.url, Some("centralized")).replace(
        &format!(
            "      type: concurrency\n      requests: {WARMUP_REQUESTS}\n      concurrency: 2"
        ),
        &format!(
            "      type: constant\n{budget}      duration: 0.35\n      rate: 10\n      concurrency: 2"
        ),
    );
    let cfg = dir.path().join("phase_credit_numbers.yaml");
    std::fs::write(&cfg, config).unwrap();
    let r = h.run_timeout(&format!("--config {} --random-seed 42", cfg.display()), 180);
    assert!(r.success(), "distributed phase run failed: {}", r.stderr);
    let ordinals = phase_ordinals(&r);
    let warmup_actual = ordinals["warmup"].len() as u64;
    assert!(warmup_actual > 0, "warmup must actually issue credits");
    if let Some(budget) = warmup_requests {
        assert!(
            warmup_actual < u64::from(budget),
            "duration must stop warmup early"
        );
    }
    assert_eq!(
        ordinals["profiling"],
        (warmup_actual..warmup_actual + u64::from(PROFILING_REQUESTS)).collect::<Vec<_>>(),
        "global ordinals remain additive across actual phase dispatches",
    );
    for phase in ["warmup", "profiling"] {
        let mut credit_numbers: Vec<_> = r
            .artifacts
            .jsonl()
            .iter()
            .filter(|record| record["metadata"]["phase_name"] == phase)
            .map(|record| record["metadata"]["session_num"].as_u64().unwrap())
            .collect();
        credit_numbers.sort_unstable();
        assert_eq!(
            credit_numbers,
            (0..ordinals[phase].len() as u64).collect::<Vec<_>>(),
            "{phase} must export its actual zero-based phase credit index",
        );
    }
}

#[tokio::test]
async fn distributed_phase_credit_numbers_after_duration_only_warmup() {
    assert_phase_credit_numbers(None).await;
}

#[tokio::test]
async fn distributed_phase_credit_numbers_after_early_stopped_warmup() {
    assert_phase_credit_numbers(Some(100)).await;
}

/// A real two-phase distributed run completes end to end and reports every
/// authored request.
///
/// This is the autonomous (non-controller-owned) control for the tests below,
/// and it also guards the artifact-policy decode: the
/// canonical plan always populates `cfg.artifacts`, and `Artifacts` always
/// serializes the frontend's post-run plot controls, so a controller that
/// decoded them into the runner's `deny_unknown_fields` DTO failed **every**
/// `--worker-groups N` run — including this one — before the removal in
/// `controller.rs`.
#[tokio::test]
async fn distributed_two_phase_autonomous_run_completes_end_to_end() {
    let h = AIPerfHarness::new().await;
    let dir = tempfile::TempDir::new().unwrap();
    let (r, metrics) = run_two_phase(&h, &dir, None, 180);

    assert!(
        r.success(),
        "autonomous distributed two-phase run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    assert!(
        !r.stdout.contains("decoding runtime artifact policy")
            && !r.stderr.contains("decoding runtime artifact policy"),
        "the controller must decode cfg.artifacts past the frontend's post-run \
         plot controls:\nstdout:\n{}\nstderr:\n{}",
        r.stdout,
        r.stderr
    );
    assert_eq!(
        r.artifacts.request_count(),
        f64::from(PROFILING_REQUESTS),
        "the merged report must carry the authored profiling budget"
    );

    let ordinals = phase_ordinals(&r);
    assert_eq!(
        ordinals.keys().cloned().collect::<Vec<_>>(),
        vec!["profiling".to_string(), "warmup".to_string()],
        "both authored phases must reach the merged per-record artifact"
    );
    assert_eq!(
        ordinals["warmup"],
        (0..u64::from(WARMUP_REQUESTS)).collect::<Vec<_>>(),
        "warmup occupies the dense head of the run-wide ordinal space"
    );
    assert_eq!(
        ordinals["profiling"],
        (u64::from(WARMUP_REQUESTS)..u64::from(WARMUP_REQUESTS) + u64::from(PROFILING_REQUESTS))
            .collect::<Vec<_>>(),
        "profiling continues that space from the accumulated phase base"
    );
    assert_server_metrics_phase_tags(&r, &metrics.url);
}

/// **The proof this file exists for.**
///
/// A real distributed `Centralized` run — a real controller process, real
/// worker-group processes, controller-owned routing genuinely admitted and
/// active — completes to a merged report whose records were placed by the
/// controller's router, across two phases separated by the controller's own
/// `PhaseComplete` boundary.
///
/// This was `#[ignore]`d while the controller addressed its credit commands to
/// the worker group's *registration* Velo instance rather than to the second
/// instance its credit lane is bound on, which made every centralized
/// distributed run die on an unanswered Velo `_hello` handshake. The controller
/// now learns each group's credit route from the authenticated sender of its
/// credit events (`credit_velo::register_controller_credit_event_handler`), so
/// this is the live check of that route.
#[tokio::test]
async fn distributed_centralized_run_completes_end_to_end() {
    let h = AIPerfHarness::new().await;
    let dir = tempfile::TempDir::new().unwrap();
    let (r, metrics) = run_two_phase(&h, &dir, Some("centralized"), 240);

    assert!(
        r.success(),
        "distributed centralized run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    // Controller-owned routing was genuinely admitted, not quietly left
    // autonomous — the run would otherwise prove nothing about this path.
    assert!(
        r.stdout
            .contains("controller-owned routing: this controller issues every credit"),
        "the controller must have admitted controller-owned routing:\n{}",
        r.stderr
    );
    assert_eq!(
        r.stdout
            .matches("executing controller-issued credits instead of an autonomous phase loop")
            .count(),
        WORKER_GROUPS as usize,
        "every worker group must execute controller-issued credits:\n{}",
        r.stderr
    );
    // **The residue partition is gone for this path, proved across processes.**
    //
    // Under controller-owned routing, residue-sliced worker-group phase budgets
    // would bound nothing — the group's credit phase plan drops every stop
    // bound and executes exactly what the issuer places — so each group
    // receives the TRUE authored budget. Each
    // worker-group process reports what it was handed on its own credit-workload
    // line, in its own process, over the controller's inherited stderr: the
    // whole run's `WARMUP + PROFILING`, not the `⌈n/2⌉` share a residue slice
    // would produce for a two-group topology.
    let envelope_requests = WARMUP_REQUESTS + PROFILING_REQUESTS;
    assert_eq!(
        r.stdout
            .matches(&format!("envelope_requests={envelope_requests}"))
            .count(),
        WORKER_GROUPS as usize,
        "every worker group must receive the authored budget unsliced \
         (a residue slice would report {} and {}):\n{}",
        WARMUP_REQUESTS.div_ceil(WORKER_GROUPS) + PROFILING_REQUESTS.div_ceil(WORKER_GROUPS),
        WARMUP_REQUESTS / WORKER_GROUPS + PROFILING_REQUESTS / WORKER_GROUPS,
        r.stderr
    );

    // The issuer's own completion line reports what its router placed where.
    // Placement being *dynamic* is the claim: the inert residue partition would
    // split the budget by ordinal parity before the run began, while the
    // least-loaded router's split is whatever the groups' observed load
    // produced. Both groups doing work is what a static parity split cannot be
    // confused with when the groups are not symmetric.
    assert!(
        r.stdout
            .contains("controller-owned routing completed every phase"),
        "the issuer must have driven every phase to its boundary:\n{}",
        r.stderr
    );

    assert_eq!(
        r.artifacts.request_count(),
        f64::from(PROFILING_REQUESTS),
        "the merged report must carry the authored profiling budget"
    );
    let ordinals = phase_ordinals(&r);
    assert_eq!(
        ordinals["warmup"],
        (0..u64::from(WARMUP_REQUESTS)).collect::<Vec<_>>(),
        "the controller's own issuance authority stamps warmup's dense span"
    );
    assert_eq!(
        ordinals["profiling"],
        (u64::from(WARMUP_REQUESTS)..u64::from(WARMUP_REQUESTS) + u64::from(PROFILING_REQUESTS))
            .collect::<Vec<_>>(),
        "phase 0's `PhaseComplete` ended its workload; phase 1 is a disjoint span"
    );
    assert_server_metrics_phase_tags(&r, &metrics.url);
}

/// Uneven worker partitioning must bind each group's actual execution width,
/// without losing or duplicating credits in either authored phase.
#[tokio::test]
async fn distributed_centralized_uneven_worker_partitions_preserve_every_credit() {
    let h = AIPerfHarness::new().await;
    let dir = tempfile::TempDir::new().unwrap();
    let config = two_phase_config(&h.mock.url, Some("centralized"))
        .replace(&format!("  workers: {WORKERS}\n"), "  workers: 8\n")
        .replace(
            &format!("  worker_groups: {WORKER_GROUPS}\n"),
            "  worker_groups: 3\n",
        );
    let path = dir.path().join("uneven_worker_partitions.yaml");
    std::fs::write(&path, config).expect("write uneven worker partitions config");
    let result = h.run_timeout(
        &format!(
            "--config {} --random-seed 42 --log-level debug",
            path.display()
        ),
        240,
    );
    assert!(
        result.success(),
        "uneven centralized partition failed:\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );
    assert!(
        result
            .stdout
            .contains("controller-owned routing: this controller issues every credit")
    );
    assert_eq!(
        result
            .stdout
            .matches("executing controller-issued credits instead of an autonomous phase loop")
            .count(),
        3,
        "every planned group must enter controller-owned execution"
    );
    assert_eq!(
        result.artifacts.request_count(),
        f64::from(PROFILING_REQUESTS)
    );
    let ordinals = phase_ordinals(&result);
    assert_eq!(
        ordinals["warmup"],
        (0..u64::from(WARMUP_REQUESTS)).collect::<Vec<_>>()
    );
    assert_eq!(
        ordinals["profiling"],
        (u64::from(WARMUP_REQUESTS)..u64::from(WARMUP_REQUESTS + PROFILING_REQUESTS))
            .collect::<Vec<_>>()
    );
}

// ---------------------------------------------------------------------------
// Which merge strategy a controller-owned run actually took.
// ---------------------------------------------------------------------------

/// The line each worker-group process logs naming the record-retention path it
/// resolved (`compose_sidecars.rs`'s `record retention path selected`, the
/// `tracing::debug!` that reports `execute::exact_fold`'s decision).
///
/// It is the only place either side of the lane states the branch it took, and
/// it decides what crosses the wire: on `exact_fold=true` a worker group folds
/// its records into a `ColumnStorePartition` and ships that, and the controller
/// merges by order-independent concatenation (`merge_store_partitions`); on
/// `exact_fold=false` it ships raw `RecordsShardPartition`s that the controller
/// merges in global dispatch order. The worker groups inherit the controller's
/// stdout, so one DEBUG line per worker-group process lands in the native log output.
const RETENTION_MARKER: &str = "record retention path selected";

// No finalized per-group artifact exposes the partition-kind decision, so
// retention-only probes opt into DEBUG rather than restoring production INFO.
fn retention_probe_args(args: &str) -> String {
    format!("{args} --log-level DEBUG")
}

/// The `record retention path selected` lines a run's worker groups logged, in
/// arrival order.
fn retention_lines(stdout: &str) -> Vec<&str> {
    stdout
        .lines()
        .filter(|line| line.contains(RETENTION_MARKER))
        .collect()
}

/// Assert that every worker group in the DEBUG probe resolved `exact_fold` to
/// `expected`, and that all [`WORKER_GROUPS`] of them said so.
///
/// Counting matters as much as the value: a run where only one group logged the
/// marker would mean the other never reached the retention decision, and the
/// controller refuses a run whose groups ship different partition kinds
/// (`TerminalPartitions::insert`) rather than merging a mixture.
fn assert_every_group_chose(result: &RunResult, expected: bool, context: &str) {
    // Use the native logger's stdout only; stderr mirrors must not double-count.
    let lines = retention_lines(&result.stdout);
    assert_eq!(
        lines.len(),
        WORKER_GROUPS as usize,
        "{context}: expected one {RETENTION_MARKER:?} line per worker group, got {lines:?}"
    );
    let marker = format!("exact_fold={expected}");
    assert!(
        lines.iter().all(|line| line.contains(&marker)),
        "{context}: every worker group must have resolved {marker}; lines were {lines:?}"
    );
}

/// A dataset-deterministic projection of a merged summary: the metrics that
/// depend only on the seeded corpus and the authored budget, never on wall
/// clock, completion order, or which worker group executed a request.
///
/// These are exactly the values the two merge strategies must agree on. Their
/// inputs are small integers, so the folded merge's float sums (documented as
/// "a few ULPs" for means in general) are exact here and equality is the right
/// assertion rather than a tolerance.
fn deterministic_summary(result: &RunResult) -> serde_json::Value {
    let summary = result.artifacts.json();
    serde_json::json!({
        "request_count": summary["request_count"],
        "input_sequence_length": summary["input_sequence_length"],
        "output_sequence_length": summary["output_sequence_length"],
    })
}

/// **The exact-fold merge, proved across real processes — and pinned against
/// the retain merge it is otherwise indistinguishable from.**
///
/// `exact_fold_enabled_by_env` defaults to ON (`plan.rs`), and
/// `distributed_will_use_exact_fold` finds no disqualifier in this run's
/// envelope, so every other controller-owned test in this file has been running
/// on the folded-store merge incidentally, with nothing asserting it. A
/// regression that silently forced retain — an accidental disqualifier in the
/// gate, a worker group that stopped folding — would leave all of them green,
/// because for a single-turn run the two merges are *designed* to produce the
/// same report.
///
/// That equivalence is what makes a bare success assertion worthless here and
/// an A/B the right shape: the same config is run twice, once on each merge, and
/// the test asserts both which branch each run took (every worker group's own
/// `record retention path selected` line, in both directions) and that the two
/// branches agreed on the merged result. Neither half is sufficient alone — the
/// markers alone would not catch a folded merge that lost records, and the
/// parity alone would not catch both runs quietly taking the same path.
#[tokio::test]
async fn distributed_centralized_run_merges_folded_stores_and_agrees_with_retain() {
    let h = AIPerfHarness::new().await;
    let dir = tempfile::TempDir::new().unwrap();
    let cfg = dir.path().join("two_phase.yaml");
    std::fs::write(&cfg, two_phase_config(&h.mock.url, Some("centralized")))
        .expect("write two-phase centralized config");
    let args = retention_probe_args(&format!("--config {} --random-seed 42", cfg.display()));

    // Disjoint artifact subdirectories: both runs target the same mock, and a
    // shared root would let one run read the other's merged artifacts.
    let folded = h.run_env_in(&args, "folded", &[]);
    let retained = h.run_env_in(&args, "retained", &[("AIPERF_RUNTIME_EXACT_FOLD", "0")]);

    for (label, r) in [("exact-fold", &folded), ("retain", &retained)] {
        assert!(
            r.success(),
            "{label} centralized run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
            r.exit_code,
            r.stdout,
            r.stderr
        );
        assert!(
            r.stdout
                .contains("controller-owned routing: this controller issues every credit"),
            "{label} run must have been admitted to controller-owned routing:\n{}",
            r.stderr
        );
    }

    // The branch each run took, from the production code's own statement of it.
    assert_every_group_chose(&folded, true, "default environment");
    assert_every_group_chose(&retained, false, "AIPERF_RUNTIME_EXACT_FOLD=0");

    // The two merges agree on everything the corpus and the budget determine.
    assert_eq!(
        deterministic_summary(&folded),
        deterministic_summary(&retained),
        "the folded-store merge and the retain merge must report the same \
         dataset-deterministic metrics for the same seeded run"
    );
    assert_eq!(
        folded.artifacts.request_count(),
        f64::from(PROFILING_REQUESTS),
        "the folded merge must carry the authored profiling budget"
    );

    // The streamed per-record artifact survives the fold: folding drops the
    // retained record set the RETAIN merge ships, but the record artifact lane
    // writes each row on its way past, so the merged JSONL is whole either way.
    let folded_ordinals = phase_ordinals(&folded);
    assert_eq!(
        folded_ordinals,
        phase_ordinals(&retained),
        "both merges must produce the same dense per-phase ordinal spans"
    );
    assert_eq!(
        folded_ordinals["profiling"],
        (u64::from(WARMUP_REQUESTS)..u64::from(WARMUP_REQUESTS) + u64::from(PROFILING_REQUESTS))
            .collect::<Vec<_>>(),
        "the folded run's profiling span must still be dense and complete"
    );
}

/// Mean arrival rate for the jittered run below. Fast enough that the phase
/// completes well inside the timeout, slow enough that the issuer really does
/// sleep between arrivals rather than running at the concurrency cap.
const JITTERED_RATE_PER_SEC: f64 = 60.0;

/// A `poisson` profiling phase under controller-owned routing, across real
/// processes.
///
/// The issuer draws each interval from a seeded generator, and the exact arrival process is
/// pinned under `SimClock` in `credit_issuer.rs`. This is the cross-process
/// half: a real controller, real worker-group children, real Velo, a jittered
/// phase driven to its boundary with the whole authored budget in the merged
/// report and the ordinal space still dense.
///
/// It deliberately does NOT measure the observed coefficient of variation.
/// `request_start_monotonic_ns` is an offset from each process's own
/// `RealClockAnchor`, so timestamps minted by two different worker-group
/// processes do not share an epoch and their inter-arrival gaps cannot be
/// pooled. Making that measurable would need a common anchor on the record
/// contract, which is a separate change.
#[tokio::test]
async fn distributed_centralized_jittered_run_completes_end_to_end() {
    let h = AIPerfHarness::new().await;
    let dir = tempfile::TempDir::new().unwrap();
    let cfg = dir.path().join("jittered.yaml");
    // Swap only the profiling phase's *kind*, so every other property of the
    // admitted run is identical to the constant-paced test above and the
    // difference under test is the arrival process alone.
    let body = two_phase_config(&h.mock.url, Some("centralized")).replace(
        "\x20   - name: profiling\n\x20     type: concurrency\n",
        &format!(
            "\x20   - name: profiling\n\
            \x20     type: poisson\n\
            \x20     rate: {JITTERED_RATE_PER_SEC}\n"
        ),
    );
    assert!(
        body.contains("type: poisson"),
        "the profiling phase substitution must have applied:\n{body}"
    );
    std::fs::write(&cfg, body).expect("write jittered config");
    let r = h.run_timeout(
        &format!(
            "--config {} --random-seed 42 --log-level debug",
            cfg.display()
        ),
        240,
    );

    assert!(
        r.success(),
        "distributed centralized jittered run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    assert!(
        r.stdout
            .contains("controller-owned routing: this controller issues every credit"),
        "a jittered phase must still be admitted to controller-owned routing:\n{}",
        r.stderr
    );
    assert!(
        r.stdout
            .contains("controller-owned routing completed every phase"),
        "the issuer must have driven the jittered phase to its boundary:\n{}",
        r.stderr
    );
    assert_eq!(
        r.artifacts.request_count(),
        f64::from(PROFILING_REQUESTS),
        "a jittered phase must still spend exactly its authored budget"
    );
    let ordinals = phase_ordinals(&r);
    assert_eq!(
        ordinals["profiling"],
        (u64::from(WARMUP_REQUESTS)..u64::from(WARMUP_REQUESTS) + u64::from(PROFILING_REQUESTS))
            .collect::<Vec<_>>(),
        "the issuer's run-wide ordinal counter must still produce one dense span"
    );
}

// ---------------------------------------------------------------------------
// The liveness policy, proved against a real worker-group process that stops
// responding mid-run.
// ---------------------------------------------------------------------------

/// Profiling budget for the hung-group test. Large enough that the SIGSTOP
/// below lands inside profiling with plenty of budget left for the survivor,
/// against the deliberately slowed mock in
/// [`hung_worker_group_harness`].
#[cfg(unix)]
const HUNG_PROFILING_REQUESTS: u32 = 400;

/// Run-wide in-flight cap for the hung-group test. Four credits spread by
/// least-loaded placement across two groups means the stopped group is holding
/// work at the instant it is frozen, which is what makes the reclamation
/// assertion meaningful rather than vacuous.
#[cfg(unix)]
const HUNG_CONCURRENCY: u32 = 4;

/// Credit-lane silence the controller is configured to tolerate, in seconds.
/// The shipped default is 600 s; the run under test overrides it because the
/// point is the *mechanism*, not the shipped number.
#[cfg(unix)]
const HUNG_LIVENESS_TIMEOUT_SECS: u64 = 5;

/// Graph warmup and its metrics flush can occupy the ordinary liveness window
/// on a single-CPU runner. Give the surviving group time to finish real work
/// instead of evicting it alongside the deliberately frozen member.
#[cfg(unix)]
const GRAPH_LIVENESS_TIMEOUT_SECS: u64 = 15;

/// The generic whole-run backstop, overridden down from its 2 h default. The
/// assertions below distinguish the liveness diagnosis from this timeout; it is
/// here only so the test terminates.
#[cfg(unix)]
const HUNG_COLLECT_TIMEOUT_SECS: u64 = 45;

/// Graph collection needs the same eviction work plus survivor-only profiling
/// and metrics finalization on a single-CPU runner.
#[cfg(unix)]
const GRAPH_COLLECT_TIMEOUT_SECS: u64 = 180;

/// Wall-clock budget, measured from the freeze, for the whole run to finish:
/// detect the silence, evict, drain the budget on the survivor, stop waiting for
/// the frozen group's partition, merge, and commit its report.
///
/// Deliberately far below [`HUNG_COLLECT_TIMEOUT_SECS`], because "the run ends
/// at the generic whole-run backstop" is exactly the behavior this budget
/// exists to refuse. It is not a performance target — it is generous enough to
/// absorb the liveness timeout, one sweep interval, the surviving group's
/// remaining budget, and the controller's own 5 s process-shutdown drain on a
/// worker group that cannot answer SIGTERM.
#[cfg(unix)]
const HUNG_SETTLE_BUDGET_SECS: u64 = 30;

/// Graph survivor completion can need the same eviction/drain work plus the
/// whole profiling budget on one group. Stay below the collection backstop
/// while leaving room for that expected survivor-only work.
#[cfg(unix)]
const GRAPH_HUNG_SETTLE_BUDGET_SECS: u64 = 110;

/// The hung-group timings scaled by the CI load multiplier: on a 2 vCPU runner
/// the surviving group can miss a 5 s credit-lane liveness window while the
/// frozen group is also being starved, and the controller then evicts the wrong
/// (live) group. The liveness timeout, the whole-run backstop, and the settle
/// budget scale together so their ordering (liveness < settle < backstop) holds.
#[cfg(unix)]
fn hung_secs(base: u64) -> u64 {
    base * u64::from(deadline_scale())
}

/// A mock slow enough that the profiling phase spans seconds rather than
/// milliseconds, so the freeze below reliably lands mid-phase.
#[cfg(unix)]
async fn hung_worker_group_harness() -> AIPerfHarness {
    let cfg = MockServerConfig {
        workers: 8,
        no_tokenizer: true,
        ttft: 30.0,
        itl: 5.0,
        ..MockServerConfig::default()
    };
    AIPerfHarness::new_with(cfg).await
}

/// The two-phase centralized config, with a profiling phase long enough to
/// freeze a worker group inside it.
#[cfg(unix)]
fn hung_worker_group_config(url: &str) -> String {
    format!(
        "schemaVersion: \"2.0\"\n\
         benchmark:\n\
        \x20 models: [{DEFAULT_MODEL}]\n\
        \x20 endpoint:\n\
        \x20   urls: [\"{url}\"]\n\
        \x20   type: chat\n\
        \x20   streaming: true\n\
        \x20 dataset:\n\
        \x20   type: synthetic\n\
        \x20   entries: {CONVERSATIONS}\n\
        \x20   prompts:\n\
        \x20     isl: 32\n\
        \x20     osl: 8\n\
        \x20 phases:\n\
        \x20   - name: warmup\n\
        \x20     type: concurrency\n\
        \x20     requests: {WARMUP_REQUESTS}\n\
        \x20     concurrency: 2\n\
        \x20   - name: profiling\n\
        \x20     type: concurrency\n\
        \x20     requests: {HUNG_PROFILING_REQUESTS}\n\
        \x20     concurrency: {HUNG_CONCURRENCY}\n\
         \n\
         runtime:\n\
        \x20 workers: {WORKERS}\n\
        \x20 worker_groups: {WORKER_GROUPS}\n\
        \x20 dispatch: centralized\n\
        \x20 ui: none\n"
    )
}

/// Every descendant of `root`, by walking `/proc/<pid>/stat`'s parent field.
///
/// The worker groups are grandchildren of the harness-spawned process (`aiperf
/// profile` self-spawns the engine, and the controller inside it launches
/// them), so a direct-children scan would miss them — and a global scan for
/// `--worker-group` would capture another concurrently-running e2e test's
/// processes.
#[cfg(unix)]
fn descendants_of(root: u32) -> Vec<u32> {
    let mut children: std::collections::BTreeMap<u32, Vec<u32>> = Default::default();
    let Ok(entries) = std::fs::read_dir("/proc") else {
        return Vec::new();
    };
    for entry in entries.flatten() {
        let Some(pid) = entry
            .file_name()
            .to_str()
            .and_then(|name| name.parse::<u32>().ok())
        else {
            continue;
        };
        let Ok(stat) = std::fs::read_to_string(entry.path().join("stat")) else {
            continue;
        };
        // `stat` is `pid (comm) state ppid ...`, and `comm` may itself contain
        // spaces and parentheses, so the fields are taken after the LAST ')'.
        let Some(after_comm) = stat.rfind(')').map(|index| &stat[index + 1..]) else {
            continue;
        };
        let Some(parent) = after_comm
            .split_whitespace()
            .nth(1)
            .and_then(|field| field.parse::<u32>().ok())
        else {
            continue;
        };
        children.entry(parent).or_default().push(pid);
    }

    let mut found = Vec::new();
    let mut queue = vec![root];
    while let Some(pid) = queue.pop() {
        for child in children.get(&pid).into_iter().flatten() {
            found.push(*child);
            queue.push(*child);
        }
    }
    found
}

/// The worker-group processes this run launched, identified by the
/// `--worker-group` argument `LocalLauncher` passes them.
#[cfg(unix)]
fn worker_group_pids(root: u32) -> Vec<u32> {
    let mut pids: Vec<u32> = descendants_of(root)
        .into_iter()
        .filter(|pid| {
            std::fs::read(format!("/proc/{pid}/cmdline")).is_ok_and(|cmdline| {
                cmdline
                    .split(|byte| *byte == 0)
                    .any(|arg| arg == b"--worker-group")
            })
        })
        .collect();
    pids.sort_unstable();
    pids
}

/// A SIGSTOPped process that is always resumed and reaped, including when an
/// assertion unwinds past the end of the test.
///
/// A stopped process cannot act on SIGTERM, so the controller's own teardown
/// cannot clean this up: without the explicit SIGCONT here the frozen worker
/// group would outlive the test run.
#[cfg(unix)]
struct FrozenWorkerGroup(u32);

#[cfg(unix)]
impl FrozenWorkerGroup {
    fn freeze(pid: u32) -> Self {
        signal_pid(pid, nix::sys::signal::Signal::SIGSTOP)
            .expect("SIGSTOP the frozen worker group");
        Self(pid)
    }

    fn resume(self) {
        signal_pid(self.0, nix::sys::signal::Signal::SIGCONT)
            .expect("resume the temporarily paused worker group");
        // This process is intentionally live again; the controller retains its
        // lifecycle ownership, so the freeze guard must not kill it.
        std::mem::forget(self);
    }
}

#[cfg(unix)]
impl Drop for FrozenWorkerGroup {
    fn drop(&mut self) {
        // Best-effort teardown: `Drop` cannot report a failure, and the process
        // may already be gone.
        let _ = signal_pid(self.0, nix::sys::signal::Signal::SIGCONT);
        let _ = signal_pid(self.0, nix::sys::signal::Signal::SIGKILL);
    }
}

/// Send `signal` to `pid`, returning the delivery result.
///
/// Callers that depend on the signal landing must inspect the result: a
/// discarded `ESRCH` would let a test "kill" a process that was already gone
/// and still assert on the run's behaviour.
#[cfg(unix)]
fn signal_pid(pid: u32, signal: nix::sys::signal::Signal) -> nix::Result<()> {
    nix::sys::signal::kill(nix::unistd::Pid::from_raw(pid as i32), signal)
}

/// Completed successful inference requests the mock has served, and requests
/// currently in flight, read from the mock's own Prometheus registry.
///
/// This is the server-side observation the rank-death test synchronizes on. It
/// proves the run has actually reached inference — and has work outstanding —
/// rather than only that two worker-group processes exist.
#[cfg(unix)]
fn mock_inference_progress(mock: &MockServer) -> (u64, i64) {
    let metrics = &mock.state.recorder.metrics.aiperf;
    let completed = metrics
        .REQUESTS_TOTAL
        .with_label_values(&["/v1/chat/completions", "POST", "200"])
        .get();
    let in_flight = metrics
        .REQUESTS_IN_PROGRESS
        .with_label_values(&["/v1/chat/completions"])
        .get();
    (completed, in_flight)
}

/// The `worker_group_id` a local worker-group process was launched with, read
/// from its environment before it is killed.
///
/// `LocalLauncher` passes the id only through `AIPERF_WORKER_GROUP_ID` — the
/// command line carries just the `--worker-group` flag — so this is the only
/// way to name the victim in the controller's `worker group {id} exited ...`
/// diagnostic.
#[cfg(unix)]
fn worker_group_id_of(pid: u32) -> Option<u32> {
    let environ = std::fs::read(format!("/proc/{pid}/environ")).ok()?;
    environ
        .split(|byte| *byte == 0)
        .find_map(|entry| entry.strip_prefix(b"AIPERF_WORKER_GROUP_ID="))
        .and_then(|value| std::str::from_utf8(value).ok())
        .and_then(|value| value.parse().ok())
}

/// **The native liveness contract's executed proof.**
///
/// Readiness, named eviction and diagnosis wording are native-contract
/// assertions, not literal pinned-oracle diagnostics. Profile stdout ownership
/// is oracle-backed independently of those native messages.
///
/// One of two real worker-group processes is frozen with SIGSTOP mid-profiling.
/// SIGSTOP — not SIGKILL — is the failure this policy exists for: a killed local
/// child exits, and `run_distributed`'s per-child exit watcher already fails the
/// run on that within milliseconds, so a kill would prove the watcher rather
/// than the policy. A *stopped* process stays alive on every socket it holds and
/// simply never speaks again, which is exactly what a hung, deadlocked, or
/// network-partitioned worker group looks like to the controller, and is
/// structurally invisible to an exit watcher.
///
/// What this proves: the issuer does not park forever on an event that cannot
/// arrive. It evicts the frozen group by name, reclaims every credit that group
/// was holding as a terminal `worker_loss` rather than letting it vanish,
/// finishes the whole authored budget on the surviving group, and drives every
/// phase to its boundary.
///
/// It also proves the eviction reaches the run's *other* barrier. The
/// terminal-partition and capture barriers would otherwise require one partition and one
/// closing bundle per worker group with no exceptions, so a frozen group — which
/// ships neither, ever — would leave the run sitting on the whole-run
/// `collect_timeout` (2 h by default) long after the eviction was diagnosed.
/// The assertion on [`HUNG_SETTLE_BUDGET_SECS`] below is the measurable proof
/// that it does not.
///
/// What this test does NOT claim is that the run *succeeds*. Losing a worker
/// group means losing every record that group executed, so the run commits its
/// partial report and then fails, naming what is missing.
///
/// The same scenario doubles as the distributed-controller exit-summary
/// contract: section 7 asserts the surviving group's merged
/// summary prints on the parent's stdout and then the failed run's
/// exit-errors panel, in that order — the controller publishes its
/// `console_summary` after the export plane and before the eviction
/// `ensure!` fails the run.
#[cfg(unix)]
#[tokio::test]
async fn distributed_centralized_run_evicts_and_names_a_hung_worker_group() {
    hung_worker_group_partial_report(false, true, false, false).await;
}

#[cfg(unix)]
#[tokio::test]
async fn graph_failed_partial_persists_allocation_omission_retain_and_fold() {
    for folded in [false, true] {
        hung_worker_group_partial_report(true, folded, false, false).await;
    }
}

/// Freeze the selected member only after the issuer entered its metrics gate
/// and both real worker sidecars reached their final warmup scrape. The survivor
/// must flush/ack actual metrics before profiling and partial export can finish.
#[cfg(unix)]
#[tokio::test]
async fn graph_warmup_metrics_loss_commits_survivor_sidecar_without_fabricated_ack() {
    hung_worker_group_partial_report(true, true, false, true).await;
}

/// The ordinary credit consumer has exited too: lost metrics authority must
/// yield failed partial output while the survivor supplies its real final ACK.
#[cfg(unix)]
#[tokio::test]
async fn ordinary_warmup_metrics_loss_commits_survivor_sidecar_without_fabricated_ack() {
    hung_worker_group_partial_report(false, true, false, true).await;
}

/// Combined fault: a worker-group eviction AND a controller phase-bundle
/// failure in the same run — the eviction cause stays primary, the committed
/// root report is retained, and the bundle failure registers as a failed
/// primary export (partial-ready, never a complete marker). Both retention
/// arms.
#[cfg(unix)]
#[tokio::test]
async fn distributed_failed_partial_and_bundle_failure_keeps_eviction_primary() {
    for folded in [false, true] {
        hung_worker_group_partial_report(false, folded, true, false).await;
    }
}

fn evicted_worker_group_id(eviction: &str) -> Option<u32> {
    let mut fields = eviction
        .split_whitespace()
        .filter_map(|field| field.strip_prefix("worker="));
    let worker = fields.next()?;
    if fields.next().is_some() {
        return None;
    }
    // The public credit identity is padded to ten digits, independent of the
    // roster width. Compare complete fields: a group-0 prefix also matches 1.
    (0..WORKER_GROUPS).find(|group| worker == format!("worker-group-{group:010}"))
}

#[test]
fn eviction_worker_identity_matches_only_exact_admitted_group() {
    for group in 0..WORKER_GROUPS {
        let line = format!("WARNING eviction worker=worker-group-{group:010} reclaimed=2");
        assert_eq!(evicted_worker_group_id(&line), Some(group));
    }
    for invalid in [
        "worker=worker-group-0",
        "worker=worker-group-1",
        "worker=worker-group-0000000002",
        "worker=worker-group-0000000001suffix",
        "worker=worker-group-0000000001 worker=worker-group-0000000000",
        "peer=worker-group-0000000001",
        "worker=worker-group-00000000010",
    ] {
        assert_eq!(evicted_worker_group_id(invalid), None, "{invalid}");
    }
}

#[cfg(unix)]
async fn hung_worker_group_partial_report(
    graph: bool,
    folded: bool,
    block_bundle: bool,
    metrics_gate_loss: bool,
) {
    use std::io::Read as _;
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    let h = hung_worker_group_harness().await;
    let metrics: Vec<_> = if metrics_gate_loss {
        (0..2)
            .map(|_| PhaseCounterServer::with_blocked_scrape(Some(5)))
            .collect()
    } else {
        Vec::new()
    };
    let metrics_args: Vec<String> = if metrics_gate_loss {
        vec![
            "--log-level".into(),
            "debug".into(),
            "--server-metrics-formats".into(),
            "jsonl".into(),
            "--server-metrics".into(),
            metrics[0].url.clone(),
            metrics[1].url.clone(),
        ]
    } else {
        Vec::new()
    };
    let dir = tempfile::TempDir::new().unwrap();
    let cfg = dir.path().join("hung_worker_group.yaml");
    let mut config = hung_worker_group_config(&h.mock.url);
    if graph {
        let fixture = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/dag/multi_root_single_turn.dag.jsonl"
        );
        let start = config.find("  dataset:\n").unwrap();
        let end = config.find("  phases:\n").unwrap();
        config.replace_range(
            start..end,
            &format!("  dataset:\n    type: file\n    path: {fixture}\n    format: dag_jsonl\n"),
        );
        config = config.replace("requests:", "sessions:");
    }
    std::fs::write(&cfg, config).expect("write config");
    if block_bundle {
        // A plain file where the controller's profiling phase directory
        // belongs: the phase bundle write fails AFTER the authoritative root
        // commit, on top of the eviction the run already suffered.
        std::fs::create_dir(h.artifact_path().join("phases")).expect("phases dir");
        std::fs::write(
            h.artifact_path().join("phases/profiling"),
            "blocks the bundle",
        )
        .expect("block the profiling phase directory");
    }

    let collect_timeout = if graph {
        GRAPH_COLLECT_TIMEOUT_SECS
    } else {
        HUNG_COLLECT_TIMEOUT_SECS
    };
    let mut child = std::process::Command::new(exec_binary())
        .args([
            "profile",
            "--config",
            &cfg.display().to_string(),
            "--random-seed",
            "42",
            "--artifact-dir",
            &h.artifact_path().display().to_string(),
            "--tokenizer",
            &default_tokenizer(),
        ])
        .env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .env("PYTHONUNBUFFERED", "1")
        .args(if graph {
            vec!["--allow-dataset-wrap"]
        } else {
            vec![]
        })
        .args(&metrics_args)
        .env("AIPERF_SERVER_METRICS_COLLECTION_INTERVAL", "300")
        .env("AIPERF_RUNTIME_EXACT_FOLD", if folded { "1" } else { "0" })
        .env(
            "AIPERF_DISTRIBUTED_CREDIT_LIVENESS_TIMEOUT_SECS",
            hung_secs(if graph {
                GRAPH_LIVENESS_TIMEOUT_SECS
            } else {
                HUNG_LIVENESS_TIMEOUT_SECS
            })
            .to_string(),
        )
        .env(
            "AIPERF_DISTRIBUTED_COLLECT_TIMEOUT_SECS",
            hung_secs(collect_timeout).to_string(),
        )
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn aiperf");

    // Incremental capture: the freeze below has to be timed against what the
    // run has already logged, which a blocking `read_to_string` cannot show.
    // Profile's post-handoff records belong to stdout. Observe that stream
    // incrementally so readiness can trigger SIGSTOP; drain stderr separately
    // for bootstrap/fatal diagnostics without treating it as a console mirror.
    let console = Arc::new(Mutex::new(Vec::<u8>::new()));
    let mut out_pipe = child.stdout.take().expect("child stdout");
    let stdout_thread = {
        let console = Arc::clone(&console);
        std::thread::spawn(move || {
            let mut chunk = [0u8; 8192];
            while let Ok(read) = out_pipe.read(&mut chunk) {
                if read == 0 {
                    break;
                }
                console
                    .lock()
                    .expect("stdout buffer")
                    .extend_from_slice(&chunk[..read]);
            }
        })
    };
    let mut err_pipe = child.stderr.take().expect("child stderr");
    let stderr_thread = std::thread::spawn(move || {
        let mut sink = String::new();
        let _ = err_pipe.read_to_string(&mut sink);
        sink
    });

    let seen = |needle: &str| -> usize {
        console
            .lock()
            .expect("stdout buffer")
            .windows(needle.len())
            .filter(|window| *window == needle.as_bytes())
            .count()
    };

    // Both worker groups have their credit lanes connected — the controller
    // cannot issue anything until every group reports up, so freezing before
    // this point would prove the registration deadline rather than liveness.
    let ready_deadline = Instant::now() + Duration::from_secs(120);
    let ready_marker = if graph {
        "graph phase executing controller-issued credits instead of its own trace partition"
    } else {
        "executing controller-issued credits instead of an autonomous phase loop"
    };
    while seen(ready_marker) < WORKER_GROUPS as usize {
        assert!(
            Instant::now() < ready_deadline,
            "worker groups never reached their credit workloads:\n{}",
            String::from_utf8_lossy(&console.lock().expect("stdout buffer"))
        );
        assert!(
            child.try_wait().expect("try_wait").is_none(),
            "the run exited before its worker groups reached the credit lane:\n{}",
            String::from_utf8_lossy(&console.lock().expect("stdout buffer"))
        );
        std::thread::sleep(Duration::from_millis(50));
    }
    let pids = worker_group_pids(child.id());
    assert_eq!(pids.len(), WORKER_GROUPS as usize);
    let victim = if metrics_gate_loss {
        // Lowering prepends the inference endpoint before the two explicit
        // metrics URLs. Modulo ownership is therefore mock -> 0, metrics[0]
        // -> 1, metrics[1] -> 0; the first explicit endpoint belongs to 1.
        *pids
            .iter()
            .find(|pid| worker_group_id_of(**pid) == Some(1))
            .expect("the first explicit metrics endpoint's owning process")
    } else {
        *pids.last().expect("a worker-group pid")
    };
    let victim_group = worker_group_id_of(victim).expect("the chosen victim's admitted group id");
    let _frozen = if metrics_gate_loss {
        let deadline = Instant::now() + Duration::from_secs(120);
        while seen("controller awaiting server-metrics warmup finalization") == 0
            || !metrics
                .iter()
                .all(|endpoint| endpoint.blocked.load(std::sync::atomic::Ordering::SeqCst))
        {
            assert!(
                Instant::now() < deadline,
                "never reached issuer wait and both actual final warmup scrapes:\n{}",
                String::from_utf8_lossy(&console.lock().unwrap())
            );
            assert!(child.try_wait().unwrap().is_none());
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(
            seen("server-metrics warmup flush acknowledged"),
            0,
            "no final scrape was released yet"
        );
        let frozen = FrozenWorkerGroup::freeze(victim);
        loop {
            let stopped =
                std::fs::read_to_string(format!("/proc/{victim}/stat")).is_ok_and(|stat| {
                    stat.rsplit_once(')').is_some_and(|(_, fields)| {
                        matches!(fields.split_whitespace().next(), Some("T" | "t"))
                    })
                });
            if stopped {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "selected metrics owner did not stop before final scrape release"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        for endpoint in &metrics {
            endpoint.release.add_permits(1);
        }
        frozen
    } else {
        // Workload markers describe construction, not phase activation. Warmup
        // admits at most two requests at once, so a full four-request window
        // proves profiling is executing before either process is paused.
        let profiling_deadline = Instant::now() + Duration::from_secs(hung_secs(120));
        while mock_inference_progress(&h.mock).1 < i64::from(HUNG_CONCURRENCY) {
            assert!(
                Instant::now() < profiling_deadline,
                "graph execution never filled its profiling request window:\n{}",
                String::from_utf8_lossy(&console.lock().expect("stdout buffer"))
            );
            assert!(child.try_wait().expect("try_wait").is_none());
            std::thread::sleep(Duration::from_millis(1));
        }
        // Attribute observed inference to the SELECTED PID, not the fleet.
        // Stop both groups and let the mock finish their old requests. Resume
        // only the victim; the next new in-flight request can only be theirs.
        // RAII kills/resumes every paused child if an assertion fails.
        let mut paused: Vec<_> = pids
            .iter()
            .map(|pid| FrozenWorkerGroup::freeze(*pid))
            .collect();
        let deadline = Instant::now() + Duration::from_secs(hung_secs(10));
        loop {
            let stopped = pids.iter().all(|pid| {
                std::fs::read_to_string(format!("/proc/{pid}/stat")).is_ok_and(|stat| {
                    stat.rsplit_once(')').is_some_and(|(_, fields)| {
                        matches!(fields.split_whitespace().next(), Some("T" | "t"))
                    })
                })
            });
            if stopped && mock_inference_progress(&h.mock).1 == 0 {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "could not drain requests with every worker group paused"
            );
            assert!(child.try_wait().expect("try_wait").is_none());
            std::thread::sleep(Duration::from_millis(5));
        }
        paused.pop().expect("victim guard").resume();
        let inference_deadline = Instant::now() + Duration::from_secs(hung_secs(10));
        loop {
            if mock_inference_progress(&h.mock).1 > 0 {
                break;
            }
            assert!(
                Instant::now() < inference_deadline,
                "the selected worker group {victim_group} never issued inference while its peer was paused"
            );
            assert!(child.try_wait().expect("try_wait").is_none());
            std::thread::sleep(Duration::from_millis(1));
        }
        let frozen = FrozenWorkerGroup::freeze(victim);
        for peer in paused {
            peer.resume();
        }
        frozen
    };
    let froze_at = Instant::now();

    let hard_deadline = Instant::now() + Duration::from_secs(hung_secs(240));
    let status = loop {
        if let Some(status) = child.try_wait().expect("try_wait") {
            break status;
        }
        if Instant::now() >= hard_deadline {
            let _ = child.kill();
            panic!(
                "the run never terminated after a worker group stopped responding:\n{}",
                String::from_utf8_lossy(&console.lock().expect("stdout buffer"))
            );
        }
        std::thread::sleep(Duration::from_millis(100));
    };
    let settled_in = froze_at.elapsed();
    stdout_thread.join().expect("stdout capture thread");
    let stderr = stderr_thread.join().expect("stderr capture thread");
    // Decode the complete stream once: reads can split a UTF-8 panel border.
    let stdout = String::from_utf8(console.lock().expect("stdout buffer").clone())
        .expect("complete stdout must be UTF-8");
    let log = &stdout;

    // 1. The frozen group is evicted by the liveness sweep, and NAMED.
    assert!(
        log.contains("evicting a worker group that stopped proving liveness on its credit lane"),
        "the controller must diagnose the silent group rather than time out generically \
         (exit {status}):\n{log}\nstderr:\n{stderr}"
    );
    let eviction = log
        .lines()
        .find(|line| {
            line.contains(
                "evicting a worker group that stopped proving liveness on its credit lane",
            )
        })
        .expect("the eviction line just asserted present");
    let evicted_id = evicted_worker_group_id(eviction).unwrap_or_else(|| {
        panic!(
            "the eviction must name one exact admitted worker group:\n{eviction}\nstderr:\n{stderr}"
        )
    });

    assert_eq!(
        evicted_id, victim_group,
        "the diagnosed loss must name the selected frozen process"
    );

    // 2. The issuer did not park: it drove every phase to its boundary on the
    //    survivor, with the whole authored budget issued.
    assert!(
        log.contains("controller-owned routing completed every phase"),
        "the issuer must complete rather than wait forever on the frozen group:\n{log}\nstderr:\n{stderr}"
    );
    let completion = log
        .lines()
        .find(|line| line.contains("controller-owned routing completed every phase"))
        .expect("the completion line just asserted present");
    assert!(
        completion.contains(&format!(
            "issued={}",
            HUNG_PROFILING_REQUESTS + WARMUP_REQUESTS
        )),
        "the surviving worker group must have taken the whole authored budget:\n{completion}\nstderr:\n{stderr}"
    );
    assert!(
        completion.contains(&format!(
            "settled={}",
            HUNG_PROFILING_REQUESTS + WARMUP_REQUESTS
        )),
        "every issued credit must reach exactly one terminal, including the frozen \
         group's:\n{completion}\nstderr:\n{stderr}"
    );

    // 3. The frozen group's in-flight credits are accounted as lost, not
    //    silently dropped.
    assert!(
        metrics_gate_loss || !completion.contains("worker_loss=0"),
        "the frozen group's in-flight credits must be reclaimed as worker_loss:\n{completion}\nstderr:\n{stderr}"
    );
    assert!(
        completion.contains("worker_loss="),
        "the issuer's completion line must report its worker-loss tally:\n{completion}\nstderr:\n{stderr}"
    );

    // 4. The run ENDS on the eviction rather than on the generic whole-run
    //    backstop. Before the collect barrier learned about evictions, the only
    //    thing that could end this run was `collect_timeout` — the run cost the
    //    full deadline (hours in production, `HUNG_COLLECT_TIMEOUT_SECS` here)
    //    no matter how early the group was diagnosed.
    let settle_budget = if graph {
        GRAPH_HUNG_SETTLE_BUDGET_SECS
    } else {
        HUNG_SETTLE_BUDGET_SECS
    };
    assert!(
        settled_in < Duration::from_secs(hung_secs(settle_budget)),
        "the run must end on the eviction, not on the {}s whole-run \
         collect timeout; it took {settled_in:?}:\n{log}\nstderr:\n{stderr}",
        hung_secs(collect_timeout)
    );
    assert!(
        !log.contains("distributed run timed out with")
            && !stderr.contains("distributed run timed out with"),
        "the run must not reach its whole-run collect timeout at all:\n{log}\nstderr:\n{stderr}"
    );
    assert!(
        log.contains("no longer waiting for it"),
        "the controller must say it stopped waiting for the evicted group's terminal \
         partition:\n{log}\nstderr:\n{stderr}"
    );

    // 5. The run does NOT claim success. The surviving group's data is real and
    //    is committed, but a report that is missing a whole worker group's
    //    records must never be mistaken for a complete run, so the run fails and
    //    names exactly what is absent.
    assert!(
        !status.success(),
        "a run that lost a worker group must not report success (exit {status}):\n{log}\nstderr:\n{stderr}"
    );
    let loss = log
        .lines()
        .find(|line| line.contains("worker group(s) to the credit issuer's liveness eviction"))
        .unwrap_or_else(|| {
            panic!(
                "the run's failure must name the lost worker group(s):\n{log}\nstderr:\n{stderr}"
            )
        });
    assert!(
        loss.contains("absent from it"),
        "the failure must state that the evicted group's records are missing from the \
         report:\n{loss}\nstderr:\n{stderr}"
    );

    // 6. ...and the partial report IS committed, so the surviving group's
    //    measurements are not thrown away with the group that died.
    let report = h.artifact_path().join("aiperf-v2.json");
    assert!(
        report.exists(),
        "the merged report over the surviving worker group(s) must still be committed at {}",
        report.display()
    );

    if metrics_gate_loss {
        let ack_lines: Vec<_> = log
            .lines()
            .filter(|line| line.contains("server-metrics warmup flush acknowledged"))
            .collect();
        assert_eq!(
            ack_lines.len(),
            1,
            "exactly the surviving worker owes and sends a real flush acknowledgement: {ack_lines:?}"
        );
        assert!(
            ack_lines[0].contains(&format!("worker_group_id={}", 1 - victim_group)),
            "lost endpoint owner must never acquire a fabricated acknowledgement: {ack_lines:?}"
        );
        let artifacts = ArtifactReader {
            dir: h.artifact_path().to_owned(),
        };
        let path = artifacts
            .find_file("*server_metrics_export.jsonl")
            .expect("root merged metrics sidecar, not a worker-local file");
        let metrics_jsonl = std::fs::read_to_string(path).unwrap();
        eprintln!(
            "WARMUP_METRICS_LOSS selected_group={victim_group} acknowledgements={ack_lines:?}\nRAW_MERGED_SERVER_METRICS_JSONL\n{metrics_jsonl}"
        );
        let rows: Vec<serde_json::Value> = metrics_jsonl
            .lines()
            .filter(|line| !line.trim().is_empty())
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert!(
            rows.iter().all(|row| row["endpoint_url"] != metrics[0].url),
            "lost member's sidecar cannot be invented or merged: {rows:?}"
        );
        let warmup: Vec<_> = rows
            .iter()
            .filter(|row| {
                row["endpoint_url"] == metrics[1].url && row["benchmark_phase"] == "warmup"
            })
            .map(|row| {
                row["metrics"]["distributed_phase_probe"][0]["value"]
                    .as_f64()
                    .unwrap() as u64
            })
            .collect();
        assert!(
            warmup.contains(&5),
            "survivor's actual blocked final scrape must be flushed into the root sidecar: {rows:?}"
        );
        assert!(
            rows.iter().any(|row| row["endpoint_url"] == metrics[1].url
                && row["benchmark_phase"] == "profiling"),
            "the actual surviving metrics stream continues after gate release"
        );
    }
    let raw: serde_json::Value = serde_json::from_slice(&std::fs::read(&report).unwrap()).unwrap();
    if metrics_gate_loss {
        eprintln!(
            "RAW_FAILED_PARTIAL_REPORT\n{}",
            std::fs::read_to_string(&report).unwrap()
        );
        eprintln!(
            "RAW_FAILED_PARTIAL_EXPORT\n{}",
            std::fs::read_to_string(h.artifact_path().join("profile_export_aiperf.json")).unwrap()
        );
    }
    if graph {
        let omission = &raw["run"]["graph_facts_omission"];
        assert!(raw["run"].get("graph").is_none());
        assert!(raw["run"].get("executed_workers").is_none());
        assert_eq!(raw["run"]["workload"], "graph");
        assert_eq!(omission["reason"], "prepared_worker_allocation_unavailable");
        let missing = omission["missing_worker_group_ids"].as_array().unwrap();
        assert_eq!(missing.len(), 1);
        let missing_id = u32::try_from(missing[0].as_u64().unwrap())
            .expect("missing worker-group identity must fit u32");
        assert_eq!(
            missing_id, evicted_id,
            "the omission must identify exactly the evicted group:\n{eviction}\nstderr:\n{stderr}"
        );
        let exported: serde_json::Value = serde_json::from_slice(
            &std::fs::read(h.artifact_path().join("profile_export_aiperf.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(exported["is_complete"], false);
        assert_eq!(exported["was_cancelled"], false);
        let reason = exported["incomplete_reason"].as_str().unwrap();
        assert!(reason.contains("credit issuer's liveness eviction"));
        assert!(reason.contains(omission["disclosure"].as_str().unwrap()));
    } else {
        assert!(raw["run"].get("graph").is_none());
        assert!(raw["run"].get("graph_facts_omission").is_none());
    }

    if !block_bundle {
        // 6c. The partial run's phase bundle is the qualified observed
        //    subset — exactly the survivor's measured phases — and the per-phase
        //    reports inherit the root incomplete reason, which gains the
        //    disclosure sentence (after the omission disclosure on graph).
        let manifest_path = h.artifact_path().join("phase_manifest.json");
        let manifest: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&manifest_path).unwrap_or_else(|_| {
                panic!(
                    "the survivor measured two phases, so the controller-owned \
                     manifest must exist at {}",
                    manifest_path.display()
                )
            }))
            .expect("manifest parses");
        let phases = manifest["phases"].as_array().expect("phases");
        assert_eq!(
            phases.len(),
            2,
            "only the survivor's measured phases, nothing invented for the evicted \
             group: {manifest}"
        );
        assert_eq!(phases[0]["phase_name"], "warmup");
        assert_eq!(phases[1]["phase_name"], "profiling");
        assert!(
            phases[1]["start_ns"].is_i64() && phases[1]["end_ns"].is_i64(),
            "the survivor drove both phases to their boundaries: {manifest}"
        );
        let phase_json: serde_json::Value = serde_json::from_slice(
            &std::fs::read(
                h.artifact_path()
                    .join("phases/profiling/profile_export_aiperf.json"),
            )
            .expect("the survivor's profiling phase export"),
        )
        .expect("phase export parses");
        assert_eq!(phase_json["is_complete"], false);
        let phase_reason = phase_json["incomplete_reason"]
            .as_str()
            .expect("per-phase incomplete reason");
        assert!(
            phase_reason.contains("credit issuer's liveness eviction"),
            "the original eviction cause stays primary per phase: {phase_reason}"
        );
        assert!(
            phase_reason.contains("Per-phase artifacts cover only the reporting worker group(s)"),
            "the qualified-subset sentence: {phase_reason}"
        );
        let root_export: serde_json::Value = serde_json::from_slice(
            &std::fs::read(h.artifact_path().join("profile_export_aiperf.json")).unwrap(),
        )
        .unwrap();
        if graph {
            let window_start = phases[1]["start_ns"].as_i64().expect("profiling start");
            let window_end = phases[1]["end_ns"].as_i64().expect("profiling drain end");
            let window_s = (window_end - window_start) as f64 / 1_000_000_000.0;
            let count = root_export["request_count"]["avg"]
                .as_f64()
                .expect("graph root request count");
            let throughput = root_export["request_throughput"]["avg"]
                .as_f64()
                .expect("graph root throughput");
            let extent_s = root_export["benchmark_duration"]["avg"]
                .as_f64()
                .expect("graph record extent");
            assert!(
                window_s > extent_s && extent_s > 0.0 && count > 0.0,
                "graph window {window_s}s must exceed the positive record extent \
                 {extent_s}s with a positive count {count}"
            );
            let expected = count / window_s;
            let tolerance = expected * 1e-9;
            assert!(
                (throughput - expected).abs() <= tolerance,
                "graph root rate uses the survivor's measured lifecycle window \
                 (expected {expected}, got {throughput}, folded={folded})"
            );
            let extent_rate = count / extent_s;
            assert!(
                (extent_rate - expected).abs() > tolerance
                    && (throughput - extent_rate).abs() > tolerance,
                "graph fixture must distinguish lifecycle and record-extent rates \
                 (window {window_s}s, extent {extent_s}s, folded={folded})"
            );
        }
        let root_reason = root_export["incomplete_reason"].as_str().unwrap();
        assert!(
            root_reason.contains("Per-phase artifacts cover only the reporting worker group(s)"),
            "the root reason carries the qualified-subset sentence: {root_reason}"
        );
    }

    // 6d. Combined fault: when the phase bundle ALSO failed, the original
    //    eviction cause stays primary, the committed root report is retained,
    //    the bundle failure registers as a failed primary export outcome
    //    (partial-ready, never a complete marker), and the bundle's
    //    best-effort still attempted the sibling phase and the manifest.
    if block_bundle {
        assert!(
            log.contains("worker group(s) to the credit issuer's liveness eviction"),
            "the eviction stays the primary diagnosis: {log}"
        );
        let marker: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(h.artifact_path().join(".aiperf_results_ready.json"))
                .expect("partial results-ready marker must exist"),
        )
        .expect("marker parses");
        assert_eq!(marker["ready"], true);
        assert_eq!(marker["partial"], true);
        assert!(
            marker["failed_exporters"]
                .as_array()
                .expect("failed_exporters")
                .iter()
                .any(|exporter| exporter == "distributed_phase_bundle"),
            "the bundle failure registers as a failed primary export: {marker}"
        );
        assert!(
            h.artifact_path()
                .join("phases/warmup/profile_export_aiperf.json")
                .is_file(),
            "the sibling phase export was still attempted"
        );
        let manifest: serde_json::Value = serde_json::from_slice(
            &std::fs::read(h.artifact_path().join("phase_manifest.json"))
                .expect("the manifest was still attempted"),
        )
        .expect("manifest parses");
        let phases = manifest["phases"].as_array().expect("phases");
        assert_eq!(
            phases.len(),
            2,
            "the survivor's measured phases: {manifest}"
        );
        assert!(
            phases[1].get("metrics_json").is_none(),
            "the failed phase lists no artifact paths but keeps its entry: {phases:?}"
        );
        // Policy: the committed root's reason carries the
        // eviction cause AND the qualified-subset sentence, and every
        // successfully written phase report inherits both — even with the
        // profiling phase's own artifact blocked.
        let root_export: serde_json::Value = serde_json::from_slice(
            &std::fs::read(h.artifact_path().join("profile_export_aiperf.json"))
                .expect("root genai export retained"),
        )
        .expect("root export parses");
        assert_eq!(root_export["is_complete"], false);
        let root_reason = root_export["incomplete_reason"]
            .as_str()
            .expect("root reason");
        assert!(
            root_reason.contains("credit issuer's liveness eviction"),
            "eviction cause primary: {root_reason}"
        );
        assert!(
            root_reason.contains("Per-phase artifacts cover only the reporting worker group(s)"),
            "the qualified-subset sentence is committed: {root_reason}"
        );
        let warmup_json: serde_json::Value = serde_json::from_slice(
            &std::fs::read(
                h.artifact_path()
                    .join("phases/warmup/profile_export_aiperf.json"),
            )
            .expect("the sibling phase export was written"),
        )
        .expect("warmup phase export parses");
        assert_eq!(warmup_json["is_complete"], false);
        let warmup_reason = warmup_json["incomplete_reason"]
            .as_str()
            .expect("phase reason");
        assert!(
            warmup_reason.contains("credit issuer's liveness eviction"),
            "the surviving phase inherits the eviction cause: {warmup_reason}"
        );
        assert!(
            warmup_reason.contains("Per-phase artifacts cover only the reporting worker group(s)"),
            "the surviving phase inherits the qualified-subset sentence: {warmup_reason}"
        );
    }

    // 7. The evicted run's exit summary and failure panel. The
    //    distributed controller publishes its merged `console_summary` after
    //    the export plane and BEFORE the eviction `ensure!` fails the run, so
    //    the parent's stdout must show the surviving worker group's full
    //    end-of-run summary and then the failed run's exit-errors panel — in
    //    that order. Until this scenario the summary's distributed-controller
    //    publication arm had no e2e coverage.
    for marker in [
        "LLM Metrics",
        "CLI Command:",
        "Benchmark Duration",
        "Log File:",
    ] {
        assert!(
            stdout.contains(marker),
            "missing {marker:?} from the evicted run's summary:\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
    }
    let summary_at = stdout.find("CLI Command:").expect("summary trailer");
    let panel_at = stdout.find("AIPerf System Exit Errors").unwrap_or_else(|| {
        panic!("the failed run must print its exit-errors panel:\n{stdout}\nstderr:\n{stderr}")
    });
    assert!(
        summary_at < panel_at,
        "the summary must precede the failure panel:\n{stdout}\nstderr:\n{stderr}"
    );
    // The panel body is textwrap-filled and bordered, so match the diagnosis
    // on whitespace-normalized text with the border bars stripped.
    let flat = stdout
        .replace('│', " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    assert!(
        flat.contains("worker group(s) to the credit issuer's liveness eviction"),
        "the panel must carry the eviction diagnosis:\n{stdout}\nstderr:\n{stderr}"
    );

    // The lines the whole test is about, echoed under `--nocapture` so a reader
    // can see the diagnosis rather than only that it matched.
    println!("eviction:   {}", eviction.trim());
    println!("completion: {}", completion.trim());
    println!("loss:       {}", loss.trim());
    println!(
        "settled in: {settled_in:?} after the freeze (whole-run collect timeout was \
         {}s)",
        hung_secs(collect_timeout)
    );
}

// ---------------------------------------------------------------------------
// Rank DEATH (process exit), as distinct from the liveness policy above.
// ---------------------------------------------------------------------------

/// The two-phase config with `runtime.dispatch` selectable. `None` leaves the
/// key absent, which `resolve_dispatch` resolves to the default
/// (`centralized`) — the path a user gets from a plain
/// `runtime.worker_groups: 2`.
#[cfg(unix)]
fn rank_death_config(url: &str, dispatch: Option<&str>) -> String {
    let dispatch_line = dispatch
        .map(|mode| format!("  dispatch: {mode}\n"))
        .unwrap_or_default();
    format!(
        "schemaVersion: \"2.0\"\n\
         benchmark:\n\
        \x20 models: [{DEFAULT_MODEL}]\n\
        \x20 endpoint:\n\
        \x20   urls: [\"{url}\"]\n\
        \x20   type: chat\n\
        \x20   streaming: true\n\
        \x20 dataset:\n\
        \x20   type: synthetic\n\
        \x20   entries: {CONVERSATIONS}\n\
        \x20   prompts:\n\
        \x20     isl: 32\n\
        \x20     osl: 8\n\
        \x20 phases:\n\
        \x20   - name: warmup\n\
        \x20     type: concurrency\n\
        \x20     requests: {WARMUP_REQUESTS}\n\
        \x20     concurrency: 2\n\
        \x20   - name: profiling\n\
        \x20     type: concurrency\n\
        \x20     requests: {HUNG_PROFILING_REQUESTS}\n\
        \x20     concurrency: {HUNG_CONCURRENCY}\n\
         \n\
         runtime:\n\
        \x20 workers: {WORKERS}\n\
        \x20 worker_groups: {WORKER_GROUPS}\n\
        {dispatch_line}\
        \x20 ui: none\n"
    )
}

/// **Does a distributed run fail closed when a rank DIES?**
///
/// The liveness test above freezes a group with SIGSTOP precisely because a
/// killed local child is a *different* mechanism: the controller owns the child
/// process and `ControllerProcessWatchers` reports its exit. That mechanism had
/// no executed end-to-end proof — only the watcher's own unit-level integration
/// test and a comment in the liveness test. This test supplies the missing
/// measurement: a real `aiperf profile` controller, real `--worker-group`
/// children, real Velo, real mock inference, and a real SIGKILL of one group
/// mid-run.
///
/// It is parameterized over the dispatch mode because the exit watcher must be
/// independent of routing: `watch_worker_group` is called for every launched
/// handle, and `observes_process_exit` is `child.is_some()` — neither consults
/// the credit routing plan. The autonomous run is the default a user gets; the
/// centralized run is the mode the liveness test uses.
///
/// The whole-run collect timeout is overridden far below its 2 h default so a
/// regression that *misses* the death still terminates. Asserting that the run
/// did NOT end on that timeout is what makes the test a measurement of the exit
/// watcher rather than of the backstop.
///
/// The kill is synchronized on **observed inference** from the mock's own
/// registry — at least one request served and one in flight — not on process
/// existence plus a sleep. `cfg.ttft` is milliseconds, so the harness's "30 s"
/// is 30 ms and a slow-starting worker could otherwise be killed before it
/// serves anything. The assertions then pin the contract: exit code 1, a
/// diagnostic naming the selected group and reporting SIGKILL, and **no
/// committed artifacts at all**.
#[cfg(unix)]
#[tokio::test]
async fn distributed_rank_death_fails_closed() {
    for dispatch in [None, Some("centralized")] {
        rank_death_fails_closed(dispatch).await;
    }
}

#[cfg(unix)]
async fn rank_death_fails_closed(dispatch: Option<&str>) {
    use std::io::Read as _;
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    let h = hung_worker_group_harness().await;
    let dir = tempfile::TempDir::new().unwrap();
    let cfg = dir.path().join("rank_death.yaml");
    std::fs::write(&cfg, rank_death_config(&h.mock.url, dispatch)).expect("write config");

    let mut child = std::process::Command::new(exec_binary())
        .args([
            "profile",
            "--config",
            &cfg.display().to_string(),
            "--random-seed",
            "42",
            "--artifact-dir",
            &h.artifact_path().display().to_string(),
            "--tokenizer",
            &default_tokenizer(),
        ])
        .env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .env("PYTHONUNBUFFERED", "1")
        .env(
            "AIPERF_DISTRIBUTED_COLLECT_TIMEOUT_SECS",
            hung_secs(HUNG_COLLECT_TIMEOUT_SECS).to_string(),
        )
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn aiperf");

    let console = Arc::new(Mutex::new(Vec::<u8>::new()));
    let mut out_pipe = child.stdout.take().expect("child stdout");
    let stdout_thread = {
        let console = Arc::clone(&console);
        std::thread::spawn(move || {
            let mut chunk = [0u8; 8192];
            while let Ok(read) = out_pipe.read(&mut chunk) {
                if read == 0 {
                    break;
                }
                console
                    .lock()
                    .expect("stdout buffer")
                    .extend_from_slice(&chunk[..read]);
            }
        })
    };
    let mut err_pipe = child.stderr.take().expect("child stderr");
    let stderr_thread = std::thread::spawn(move || {
        let mut sink = String::new();
        let _ = err_pipe.read_to_string(&mut sink);
        sink
    });

    // 1. Wait until both worker groups are live processes.
    let pid_deadline = Instant::now() + Duration::from_secs(120);
    let pids = loop {
        assert!(
            child.try_wait().expect("try_wait").is_none(),
            "the run exited before its worker groups were launched:\n{}",
            String::from_utf8_lossy(&console.lock().expect("stdout buffer"))
        );
        let pids = worker_group_pids(child.id());
        if pids.len() == WORKER_GROUPS as usize {
            break pids;
        }
        assert!(
            Instant::now() < pid_deadline,
            "worker-group processes never appeared under pid {}",
            child.id()
        );
        std::thread::sleep(Duration::from_millis(50));
    };

    // 2. Synchronize on OBSERVED INFERENCE, not on process existence plus a
    //    sleep. `cfg.ttft` is in MILLISECONDS (`latency.rs` converts it through
    //    `ms_to_ns`), so the harness's "30 s" is 30 ms: a slow-starting worker
    //    can be killed before it ever serves a request, and every assertion
    //    below would still hold. Wait until the mock has served at least one
    //    request AND has one in flight, so the kill provably lands on a run
    //    with work outstanding.
    let inference_deadline = Instant::now() + Duration::from_secs(120);
    let (served_before_kill, in_flight_before_kill) = loop {
        assert!(
            child.try_wait().expect("try_wait").is_none(),
            "the run exited before any inference request was observed:\n{}",
            String::from_utf8_lossy(&console.lock().expect("stdout buffer"))
        );
        let progress = mock_inference_progress(&h.mock);
        if progress.0 > 0 && progress.1 > 0 {
            break progress;
        }
        assert!(
            Instant::now() < inference_deadline,
            "no in-flight inference request was observed within the 120s deadline \
             (completed={}, in_flight={}):\n{}",
            progress.0,
            progress.1,
            String::from_utf8_lossy(&console.lock().expect("stdout buffer"))
        );
        std::thread::sleep(Duration::from_millis(20));
    };
    // The synchronization above is the contract, not a convenience: the kill
    // must land after inference was observed. Assert it explicitly so a
    // regression that shortens the wait — and kills a slow-starting worker
    // before it serves anything — fails here instead of passing on a run that
    // never started.
    assert!(
        served_before_kill > 0 && in_flight_before_kill > 0,
        "[{}] the kill must land after inference was observed \
         (served={served_before_kill}, in_flight={in_flight_before_kill})",
        dispatch.unwrap_or("autonomous")
    );

    // SIGKILL — a process death, not a freeze. No SIGCONT is needed: a killed
    // process is already reaped by the controller's watcher. Signal delivery is
    // checked: a discarded `ESRCH` would let the test "kill" a process that was
    // already gone and still assert on the run's behaviour.
    let victim = *pids.last().expect("a worker-group pid");
    let victim_group = worker_group_id_of(victim).unwrap_or_else(|| {
        panic!(
            "could not read AIPERF_WORKER_GROUP_ID from worker-group pid {victim}; \
             the diagnostic cannot be checked against the victim"
        )
    });
    signal_pid(victim, nix::sys::signal::Signal::SIGKILL).unwrap_or_else(|error| {
        panic!("SIGKILL pid {victim} (worker group {victim_group}) failed: {error}")
    });
    let killed_at = Instant::now();

    let hard_deadline = Instant::now() + Duration::from_secs(240);
    let status = loop {
        if let Some(status) = child.try_wait().expect("try_wait") {
            break status;
        }
        if Instant::now() >= hard_deadline {
            let _ = child.kill();
            panic!(
                "the run never terminated after a worker group was killed:\n{}",
                String::from_utf8_lossy(&console.lock().expect("stdout buffer"))
            );
        }
        std::thread::sleep(Duration::from_millis(100));
    };
    let settled_in = killed_at.elapsed();
    stdout_thread.join().expect("stdout capture thread");
    let stderr = stderr_thread.join().expect("stderr capture thread");
    let stdout = String::from_utf8(console.lock().expect("stdout buffer").clone())
        .expect("complete stdout must be UTF-8");
    let log = &stdout;
    let mode = dispatch.unwrap_or("autonomous");

    // 1. The run exits 1 — the specific fail-closed status, not merely
    //    "not success".
    assert_eq!(
        status.code(),
        Some(1),
        "[{mode}] a run that lost a worker group to process death must exit 1 \
         (got {status}):\n{log}\nstderr:\n{stderr}"
    );

    // 2. The death was DIAGNOSED by the child-exit watcher, not merely survived
    //    until the generic whole-run backstop. This is the measurement: the
    //    run must end well before the collect timeout AND must not print the
    //    collect-timeout diagnostic.
    assert!(
        settled_in < Duration::from_secs(hung_secs(HUNG_SETTLE_BUDGET_SECS)),
        "[{mode}] the run must end on the observed exit, not on the {}s whole-run \
         collect timeout; it took {settled_in:?}:\n{log}\nstderr:\n{stderr}",
        hung_secs(HUNG_COLLECT_TIMEOUT_SECS)
    );
    assert!(
        !log.contains("distributed run timed out with")
            && !stderr.contains("distributed run timed out with"),
        "[{mode}] the run must not reach its whole-run collect timeout:\n{log}\nstderr:\n{stderr}"
    );

    // 3. The diagnostic names the SELECTED group and reports the SIGKILL. A
    //    clean exit, another signal, or a different group must not satisfy
    //    this.
    let expected_exit = format!("worker group {victim_group} exited");
    let named = log
        .lines()
        .chain(stderr.lines())
        .find(|line| line.contains(expected_exit.as_str()))
        .unwrap_or_else(|| {
            panic!(
                "[{mode}] the failure must name worker group {victim_group} as the one \
                 that exited:\n{log}\nstderr:\n{stderr}"
            )
        });
    assert!(
        named.contains("SIGKILL") || named.contains("signal: 9"),
        "[{mode}] the diagnosis must report the SIGKILL death, not a clean exit or \
         another signal: {named}"
    );

    // 4. The run commits NOTHING. "Commits nothing" is the regression
    //    contract: the local child-death path bails before the report commit,
    //    so both artifacts must be absent. A committed report that merely
    //    carries a `run` field, or a GenAI export marked incomplete, is still
    //    a regression this test must refuse.
    let report = h.artifact_path().join("aiperf-v2.json");
    let genai = h.artifact_path().join("profile_export_aiperf.json");
    let committed_report = report.exists();
    let committed_genai_export = genai.exists();
    assert!(
        !committed_report,
        "[{mode}] the run must commit no native report after a rank death; found {}:\n{log}\nstderr:\n{stderr}",
        report.display()
    );
    assert!(
        !committed_genai_export,
        "[{mode}] the run must commit no GenAI export after a rank death; found {}:\n{log}\nstderr:\n{stderr}",
        genai.display()
    );

    println!(
        "[{mode}] rank death: exit={status} settled_in={settled_in:?} \
         served_before_kill={served_before_kill} in_flight_before_kill={in_flight_before_kill} \
         victim=worker group {victim_group} committed_report={committed_report} \
         committed_genai_export={committed_genai_export}"
    );
    println!("[{mode}] diagnosis: {}", named.trim());
}

// ---------------------------------------------------------------------------
// Multi-turn controller-owned routing, over a corpus whose conversations have
// genuinely DIFFERENT lengths.
// ---------------------------------------------------------------------------

/// Authored turn count of each conversation in the multi-turn fixture, in
/// corpus order. Deliberately non-uniform, and deliberately starting at a
/// one-turn conversation: a cursor that assumed *any* single turn count would
/// get this corpus wrong on its very first draw.
const MULTI_TURN_SHAPE: [u32; 8] = [1, 2, 3, 4, 1, 2, 3, 4];

/// Wire budget equal to the corpus's total authored turns. With repeated
/// sampling this does not reserve continuations: scheduling latency determines
/// which complete or truncated chains exhaust the cap.
const MULTI_TURN_REQUESTS: u32 = 20;

/// In-flight cap. Low enough that several conversations are mid-flight at once
/// (so continuations and fresh draws interleave, which is where a
/// sticky-routing or turn-count mistake shows up) without the budget being
/// spent before any continuation is released.
const MULTI_TURN_CONCURRENCY: u32 = 3;

/// Fixed seed. Controller-owned multi-turn routing *requires* an authored one:
/// the controller reads each conversation's turn count from the corpus it
/// composes itself, and a derived seed would be injected into the worker
/// envelopes only after that.
const MULTI_TURN_SEED: u32 = 20260916;

/// Write the JSONL `multi_turn` corpus described by [`MULTI_TURN_SHAPE`].
///
/// A file dataset rather than a synthetic `turns` distribution, because the
/// per-conversation turn counts are then *authored* and the assertions below
/// can name them exactly instead of re-deriving a distribution.
fn write_multi_turn_dataset(dir: &std::path::Path) -> std::path::PathBuf {
    let mut lines = String::new();
    for (session, turns) in MULTI_TURN_SHAPE.iter().enumerate() {
        let turns: Vec<serde_json::Value> = (0..*turns)
            .map(|turn| {
                serde_json::json!({
                    "text": format!("session {session} turn {turn}: describe topic {session}"),
                    "output_length": 8,
                })
            })
            .collect();
        lines.push_str(
            &serde_json::json!({"session_id": format!("s{session}"), "turns": turns}).to_string(),
        );
        lines.push('\n');
    }
    let path = dir.join("multi_turn.jsonl");
    std::fs::write(&path, lines).expect("write multi-turn dataset");
    path
}

/// The multi-turn centralized config. One phase, so the draw walk starts at
/// corpus position 0 and the turn accounting below is not entangled with a
/// preceding phase's tail.
fn multi_turn_config(url: &str, dataset: &std::path::Path) -> String {
    format!(
        "schemaVersion: \"2.0\"\n\
         randomSeed: {MULTI_TURN_SEED}\n\
         benchmark:\n\
        \x20 models: [{DEFAULT_MODEL}]\n\
        \x20 endpoint:\n\
        \x20   urls: [\"{url}\"]\n\
        \x20   type: chat\n\
        \x20   streaming: true\n\
        \x20 dataset:\n\
        \x20   type: file\n\
        \x20   format: multi_turn\n\
        \x20   path: {}\n\
        \x20 phases:\n\
        \x20   - name: profiling\n\
        \x20     type: concurrency\n\
        \x20     requests: {MULTI_TURN_REQUESTS}\n\
        \x20     concurrency: {MULTI_TURN_CONCURRENCY}\n\
        \x20 artifacts:\n\
        \x20   records:\n\
        \x20     - jsonl\n\
         \n\
         runtime:\n\
        \x20 workers: {WORKERS}\n\
        \x20 worker_groups: {WORKER_GROUPS}\n\
        \x20 dispatch: centralized\n\
        \x20 ui: none\n",
        dataset.display(),
    )
}

/// Authored turn count of the conversation a record's `conversation_id` names.
/// The `multi_turn` loader keys conversations by the authored `session_id`, so
/// `sN` maps straight back to `MULTI_TURN_SHAPE[N]`.
fn authored_turns(conversation_id: &str) -> u32 {
    let index: usize = conversation_id
        .strip_prefix('s')
        .and_then(|index| index.parse().ok())
        .unwrap_or_else(|| panic!("unexpected conversation id {conversation_id:?}"));
    MULTI_TURN_SHAPE[index]
}

/// **The proof that controller-owned routing drives real, non-uniform
/// multi-turn conversations.**
///
/// A real two-process distributed `Centralized` run over a corpus mixing one-,
/// two-, three-, and four-turn conversations. Before this, admission refused
/// every multi-turn run outright, because the controller's cursor had a single
/// turn count for the whole corpus and could not decide when any given session
/// was on its final turn.
///
/// The load-bearing assertion is that **no record carries a turn index its own
/// conversation does not have**. That is what distinguishes real
/// per-conversation sequencing from any uniform assumption: a cursor fixed at
/// one turn would never emit a turn 1, and a cursor fixed at four would hand
/// the one-turn conversations a continuation that has no authored turn and no
/// parked predecessor on any worker group.
#[tokio::test]
async fn distributed_centralized_multi_turn_runs_each_conversations_own_turn_count() {
    if cfg!(target_os = "macos") {
        return; // artifact e2es are flaky on macOS CI
    }
    let h = AIPerfHarness::new().await;
    let dir = tempfile::TempDir::new().unwrap();
    let dataset = write_multi_turn_dataset(dir.path());
    let cfg = dir.path().join("multi_turn_centralized.yaml");
    std::fs::write(&cfg, multi_turn_config(&h.mock.url, &dataset))
        .expect("write multi-turn centralized config");
    let r = h.run_timeout(
        &retention_probe_args(&format!("--config {}", cfg.display())),
        240,
    );

    assert!(
        r.success(),
        "distributed centralized multi-turn run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    // Admitted, and admitted *as multi-turn*: the controller reports how many
    // of the conversations it may name have more than one turn, straight from
    // the turn-count vector it derived. A run that fell back to the uniform
    // single-turn cursor would report zero here.
    assert!(
        r.stdout
            .contains("controller-owned routing: this controller issues every credit"),
        "the controller must have admitted controller-owned routing:\n{}",
        r.stderr
    );
    let multi_turn_conversations = MULTI_TURN_SHAPE.iter().filter(|turns| **turns > 1).count();
    assert!(
        r.stdout.contains(&format!(
            "multi_turn_conversations={multi_turn_conversations}"
        )),
        "the controller must have derived this corpus's real turn counts:\n{}",
        r.stderr
    );
    // Every issued credit settled normally. This is the sticky-routing proof
    // for a multi-turn run: a continuation placed on a group that did not run
    // its predecessor has no parked turn to materialize, so that group settles
    // it `Failed` rather than executing it. Zero failures means no conversation
    // migrated worker groups mid-session.
    assert!(
        r.artifacts
            .jsonl()
            .iter()
            .all(|record| record["error"].is_null()),
        "a multi-turn session that migrated worker groups must not hide a failed inference"
    );
    // Multi-turn distributed is sound on the exact-fold concat merge and ONLY
    // there: a multi-turn conversation's per-turn dispatch ordinal diverges from
    // the sampler's per-conversation draw index, which is what the retain merge
    // orders by. `validate_distributed_run_shape` refuses multi-turn when it
    // predicts retain, and `run_distributed`'s merge-time backstop fails the run
    // if a group falls back anyway — so this run reaching its assertions at all
    // already implies the folded path. Pin it positively regardless: both of
    // those are refusals, and neither would notice a *future* retain merge that
    // learned to accept multi-turn without learning to order it.
    assert_every_group_chose(&r, true, "multi-turn controller-owned routing");

    let records = r.artifacts.jsonl();
    assert_eq!(
        records.len(),
        MULTI_TURN_REQUESTS as usize,
        "the controller's budget bounds turns, and every one must reach the merged artifact"
    );

    // Per conversation: which turn indices its records carry.
    let mut by_conversation: std::collections::BTreeMap<String, Vec<u32>> = Default::default();
    for record in &records {
        let metadata = &record["metadata"];
        let conversation = metadata["conversation_id"]
            .as_str()
            .expect("record metadata carries conversation_id")
            .to_string();
        let turn = u32::try_from(
            metadata["turn_index"]
                .as_u64()
                .expect("record metadata carries turn_index"),
        )
        .expect("turn index fits u32");
        by_conversation.entry(conversation).or_default().push(turn);
    }

    let mut ran_to_final_turn: std::collections::BTreeSet<u32> = Default::default();
    for (conversation, turns) in &by_conversation {
        let authored = authored_turns(conversation);
        let highest = *turns.iter().max().expect("a non-empty turn list");
        assert!(
            highest < authored,
            "{conversation} has {authored} authored turn(s) but executed turn index {highest}: \
             the cursor is sequencing it against some other conversation's length"
        );
        // Turn indices form a prefix walk: for a conversation drawn `k` times,
        // turn 0 appears `k` times and each later turn no more often than the
        // one before it, because turn `n + 1` is released only by turn `n`'s
        // normal terminal.
        let mut occurrences = vec![0usize; authored as usize];
        for turn in turns {
            occurrences[*turn as usize] += 1;
        }
        for window in occurrences.windows(2) {
            assert!(
                window[0] >= window[1],
                "{conversation} executed turn counts {occurrences:?}, which is not a prefix walk: \
                 a continuation ran without its predecessor"
            );
        }
        if occurrences.last().copied().unwrap_or(0) > 0 {
            ran_to_final_turn.insert(authored);
        }
    }

    // Non-vacuity: the corpus's *longest* conversations actually reached their
    // own final turn. Without this, a run that executed only first turns would
    // satisfy every assertion above.
    assert!(
        ran_to_final_turn.contains(&4),
        "no four-turn conversation reached turn 3; observed lengths that completed: \
         {ran_to_final_turn:?}, records: {by_conversation:?}"
    );
    assert!(
        ran_to_final_turn.len() >= 3,
        "conversations of at least three different authored lengths must have run to their own \
         final turn, proving the cursor reads each conversation's length rather than one number; \
         completed lengths: {ran_to_final_turn:?}"
    );
}

// ---------------------------------------------------------------------------
// The heartbeat producer: the contrasting half of the hung-worker-group test
// above. That one proves a genuinely silent group IS evicted; this one proves
// a genuinely busy but quiet one is NOT.
// ---------------------------------------------------------------------------

/// Credit-lane silence the controller tolerates in the long-request test,
/// overridden far down from the shipped 600 s so the test can be quick — and so
/// the worker group, which inherits this variable from the controller it is
/// launched by, derives a heartbeat period of a quarter of it.
const SLOW_LIVENESS_TIMEOUT_SECS: u64 = 5;

/// Mock time-to-first-token, in milliseconds, for the long-request test.
/// Deliberately longer than [`SLOW_LIVENESS_TIMEOUT_SECS`]: one request must
/// occupy the group for longer than the controller's entire silence budget, so
/// the group would be evicted if it had nothing to say while working.
const SLOW_TTFT_MS: f64 = 7_000.0;

/// Requests in the long-request test. Four across [`WORKER_GROUPS`] groups at
/// [`SLOW_CONCURRENCY`] in flight: two rounds, so the silence under test is a
/// steady-state property of serving requests rather than something that could
/// be confused with startup. The run is then about 15 s of real request time.
const SLOW_REQUESTS: u32 = 4;

/// In-flight cap: one long request per worker group, so EVERY group is busy for
/// the whole run.
///
/// This is deliberate, not incidental. A heartbeat names the credit it is
/// reporting progress for, so a group holding nothing has nothing to send; an
/// idle registered group still proves liveness only through credit lifecycle
/// events. Keeping both groups busy tests the producer rather than that gap.
const SLOW_CONCURRENCY: u32 = WORKER_GROUPS;

/// Worker groups serving one non-streaming request each, with no other
/// concurrent work to report — the exact shape `credit_liveness_policy`'s own
/// documentation names as its false-positive case.
fn long_request_config(url: &str) -> String {
    format!(
        "schemaVersion: \"2.0\"\n\
         benchmark:\n\
        \x20 models: [{DEFAULT_MODEL}]\n\
        \x20 endpoint:\n\
        \x20   urls: [\"{url}\"]\n\
        \x20   type: chat\n\
        \x20   streaming: false\n\
        \x20 dataset:\n\
        \x20   type: synthetic\n\
        \x20   entries: 8\n\
        \x20   prompts:\n\
        \x20     isl: 32\n\
        \x20     osl: 4\n\
        \x20 phases:\n\
        \x20   - name: profiling\n\
        \x20     type: concurrency\n\
        \x20     requests: {SLOW_REQUESTS}\n\
        \x20     concurrency: {SLOW_CONCURRENCY}\n\
         \n\
         runtime:\n\
        \x20 workers: {WORKERS}\n\
        \x20 worker_groups: {WORKER_GROUPS}\n\
        \x20 dispatch: centralized\n\
        \x20 ui: none\n"
    )
}

/// **The heartbeat producer's executed proof, across real processes.**
///
/// Each worker group serves one *non-streaming* request at a time, each
/// occupying it for longer than the controller's entire configured silence
/// budget, with no other in-flight credit to return and no streamed first token
/// to report. Every lifecycle event the controller's router refreshes liveness
/// on — `FirstToken`, `Return`, `Pong` — is therefore absent for the whole of
/// each request.
///
/// Before the periodic heartbeat existed, this run was indistinguishable to the
/// controller from the SIGSTOPped group in
/// [`distributed_centralized_run_evicts_and_names_a_hung_worker_group`]: the
/// sweep would evict the groups and the run would commit a partial report and
/// fail. The assertions are therefore the exact negations of
/// that test's — no eviction, and a successful run carrying the whole authored
/// budget.
#[tokio::test]
async fn a_worker_group_serving_one_long_request_is_not_evicted_for_silence() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        workers: 4,
        no_tokenizer: true,
        ttft: SLOW_TTFT_MS,
        itl: 5.0,
        ..MockServerConfig::default()
    })
    .await;
    let dir = tempfile::TempDir::new().unwrap();
    let cfg = dir.path().join("long_request.yaml");
    std::fs::write(&cfg, long_request_config(&h.mock.url)).expect("write config");

    let r = h.run_env(
        &format!(
            "--config {} --random-seed 42 --log-level debug",
            cfg.display()
        ),
        &[(
            "AIPERF_DISTRIBUTED_CREDIT_LIVENESS_TIMEOUT_SECS",
            &SLOW_LIVENESS_TIMEOUT_SECS.to_string(),
        )],
    );

    // Controller-owned routing was genuinely admitted; otherwise the liveness
    // policy this test is about would never have been installed.
    assert!(
        r.stdout
            .contains("controller-owned routing: this controller issues every credit"),
        "the controller must have admitted controller-owned routing:\n{}",
        r.stderr
    );
    assert!(
        !r.stdout.contains("evicting a worker group"),
        "a worker group that is genuinely working must keep proving liveness; it was evicted \
         instead:\nstderr:\n{}",
        r.stderr
    );
    assert!(
        r.success(),
        "the long-request run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    assert_eq!(
        r.artifacts.request_count(),
        f64::from(SLOW_REQUESTS),
        "every authored request must reach the merged report"
    );
}

// ---------------------------------------------------------------------------
// Time-varying admission: the controller's ramp actuators.
// ---------------------------------------------------------------------------

/// Requests the ramped run below issues in its profiling phase. Large enough
/// that each half of the phase carries a readable median of issue intervals,
/// small enough to keep the run short.
const RAMP_REQUESTS: u32 = 48;

/// Authored steady-state arrival rate for that run, in requests per second.
const RAMP_RATE_PER_SEC: u32 = 48;

/// Authored steady-state in-flight cap for that run.
const RAMP_CONCURRENCY: u32 = 8;

/// Ramp duration in seconds, shared by the concurrency and rate ramps.
///
/// Chosen so the rate ramp binds for the whole budget. The controller starts
/// the ramp at its floor, `RAMP_RATE_PER_SEC * RAMP_UPDATE_SECONDS /
/// RAMP_SECONDS` = 0.3/s, and draws the first interval at that floor, so the
/// first credit issues about 3.3s into the phase. Later intervals are drawn at
/// the ramp's value when each is drawn, so the remaining credits issue at a
/// rising ~10/s to ~20/s and the budget runs out about 6.5s in, well before the
/// ramp would reach the authored rate. Against the harness's zero-latency mock
/// neither the authored concurrency cap nor its ramp binds without host load;
/// the rate ramp alone paces the run.
const RAMP_SECONDS: f64 = 16.0;

/// The controller's rate-ramp update cadence, in seconds.
///
/// Mirrors `aiperf_workloads::timing::RATE_RAMP_UPDATE_INTERVAL_NS` (100ms), which both
/// sets how often the ramp's value steps and derives its floor.
const RAMP_UPDATE_SECONDS: f64 = 0.1;

/// A single-profiling-phase centralized config carrying the concurrency and
/// rate ramps under test.
fn ramp_config(url: &str) -> String {
    format!(
        "schemaVersion: \"2.0\"\n\
         benchmark:\n\
        \x20 models: [{DEFAULT_MODEL}]\n\
        \x20 endpoint:\n\
        \x20   urls: [\"{url}\"]\n\
        \x20   type: chat\n\
        \x20   streaming: true\n\
        \x20 dataset:\n\
        \x20   type: synthetic\n\
        \x20   entries: {CONVERSATIONS}\n\
        \x20   prompts:\n\
        \x20     isl: 32\n\
        \x20     osl: 8\n\
        \x20 phases:\n\
        \x20   - name: profiling\n\
        \x20     type: constant\n\
        \x20     requests: {RAMP_REQUESTS}\n\
        \x20     rate: {RAMP_RATE_PER_SEC}\n\
        \x20     concurrency: {RAMP_CONCURRENCY}\n\
        \x20     concurrency_ramp: {{ duration: {RAMP_SECONDS}, strategy: linear }}\n\
        \x20     rate_ramp: {{ duration: {RAMP_SECONDS}, strategy: linear }}\n\
         \n\
         runtime:\n\
        \x20 workers: {WORKERS}\n\
        \x20 worker_groups: {WORKER_GROUPS}\n\
        \x20 dispatch: centralized\n\
        \x20 ui: none\n"
    )
}

/// The issue intervals the rate ramp's configuration implies, in seconds:
/// element `k` is the interval between the controller's credits `k` and `k + 1`.
///
/// Models the controller's renewal pacer (`PhasePacer::Renewal` over a
/// `Constant` generator): the ramp applies its floor synchronously at phase
/// start, the first interval is drawn at that floor, and each later interval
/// is drawn at the ramp's value when it is drawn — a linear ramp stepped every
/// [`RAMP_UPDATE_SECONDS`]. Host load can delay draws and so shorten a few
/// intervals slightly (the ramp has moved on), but it does not change the shape.
fn configured_ramp_intervals_secs() -> Vec<f64> {
    let target = f64::from(RAMP_RATE_PER_SEC);
    let floor = target * RAMP_UPDATE_SECONDS / RAMP_SECONDS;
    let mut elapsed = 1.0 / floor;
    (1..RAMP_REQUESTS)
        .map(|_| {
            let stepped =
                ((elapsed / RAMP_UPDATE_SECONDS).floor() * RAMP_UPDATE_SECONDS).min(RAMP_SECONDS);
            let interval = 1.0 / (floor + (target - floor) * stepped / RAMP_SECONDS);
            elapsed += interval;
            interval
        })
        .collect()
}

/// The controller's issue interval at each dispatch slot, estimated from the
/// per-record artifacts, in seconds: element `k` holds every estimate of the
/// interval between the controller's credits `k` and `k + 1`.
///
/// Each record carries the controller's `global_dispatch_index` (the order it
/// issued the credit in) and `credit_issued_monotonic_ns`, stamped on its
/// worker-group process's own monotonic clock, which is anchored at that
/// process's start. Timestamps are therefore compared only within one worker:
/// two consecutive records of one worker at ordinals `a < b` span `b - a` of
/// the controller's intervals, and their gap divided by `b - a` estimates each
/// of those intervals. Normalizing by the ordinal span makes the estimate
/// independent of how the controller routed credits across workers.
fn issue_interval_estimates_secs(result: &RunResult) -> Vec<Vec<f64>> {
    let mut by_worker: std::collections::BTreeMap<String, Vec<(u64, i64)>> = Default::default();
    for record in result.artifacts.jsonl() {
        let metadata = &record["metadata"];
        let worker = metadata["worker_id"]
            .as_str()
            .unwrap_or_else(|| panic!("record metadata carries worker_id: {record}"))
            .to_string();
        let ordinal = metadata["global_dispatch_index"]
            .as_u64()
            .unwrap_or_else(|| panic!("record metadata carries global_dispatch_index: {record}"));
        let issued = metadata["credit_issued_monotonic_ns"]
            .as_i64()
            .unwrap_or_else(|| panic!("record metadata carries credit_issued: {record}"));
        by_worker.entry(worker).or_default().push((ordinal, issued));
    }
    let mut ordinals: Vec<u64> = by_worker.values().flatten().map(|(o, _)| *o).collect();
    ordinals.sort_unstable();
    assert_eq!(
        ordinals,
        (0..u64::from(RAMP_REQUESTS)).collect::<Vec<_>>(),
        "a single-phase controller-owned run must stamp each credit's dispatch ordinal exactly once"
    );
    let mut estimates = vec![Vec::new(); RAMP_REQUESTS as usize - 1];
    for mut records in by_worker.into_values() {
        records.sort_unstable();
        for pair in records.windows(2) {
            let ((from, from_ns), (to, to_ns)) = (pair[0], pair[1]);
            let per_interval = (to_ns - from_ns) as f64 / 1e9 / (to - from) as f64;
            for slot in from..to {
                estimates[slot as usize].push(per_interval);
            }
        }
    }
    estimates
}

/// The median of `values`, which must be non-empty.
fn median_secs(mut values: Vec<f64>) -> f64 {
    assert!(!values.is_empty(), "a median needs at least one value");
    values.sort_unstable_by(f64::total_cmp);
    values[values.len() / 2]
}

/// **A real cross-process controller-owned run whose authored `concurrency_ramp`
/// and `rate_ramp` actually change what the controller admits over the phase.**
///
/// The claim is that the controller paces credits *from the ramp's floor* and
/// *never above the authored rate*, rather than "the run completed": a
/// controller that parsed the ramps and then ignored them — which is what this
/// path did before the actuator loop existed, and what lifting the admission
/// check alone would still produce — issues on the authored `1/48s` grid from
/// the first credit.
///
/// Both readouts compare the controller's measured issue intervals
/// ([`issue_interval_estimates_secs`]) against the ones the configuration
/// implies ([`configured_ramp_intervals_secs`]), split at the middle of the
/// budget:
///
/// - **starts from the floor**: the early half's median interval must be far
///   above the authored interval — beyond the midpoint between the authored
///   interval (~21ms) and the configured ramp's early median (~77ms).
/// - **never overshoots the authored rate**: the late half's median interval,
///   where the ramp is fastest, must still be longer than the authored one.
///
/// Both hold in the direction host load pushes: load can only stretch an
/// interval, and the renewal pacer fires on absolute times from phase start, so
/// a stalled credit is followed by a catch-up rather than a shifted schedule; a
/// median moves at most a few ranks for each stall. The shape of the rise
/// between the halves is deliberately not asserted here: load stretches every
/// wall-clock interval toward a common floor, which compresses the early/late
/// difference (measured 76ms/68ms against a configured 78ms/57ms under a
/// four-thread suite). The rise is proven on the controller's exact issue
/// instants under an injected clock by `aiperf_engine::distributed`'s
/// `a_rate_ramp_cut_short_by_its_budget_rises_from_its_floor_without_overshooting`,
/// which mirrors this phase. Records carry no controller-side intended issue
/// time, only each worker group's receipt stamp, so no end-to-end artifact
/// exposes that schedule free of load.
#[tokio::test]
async fn distributed_centralized_ramps_change_admission_over_the_phase() {
    let h = AIPerfHarness::new().await;
    let dir = tempfile::TempDir::new().unwrap();
    let cfg = dir.path().join("ramped.yaml");
    std::fs::write(&cfg, ramp_config(&h.mock.url)).expect("write ramped config");
    let result = h.run_timeout_in_artifact_dir(
        &format!(
            "--config {} --random-seed 42 --log-level debug",
            cfg.display()
        ),
        240,
        &dir.path().join("ramped"),
    );
    assert!(
        result.success(),
        "the ramped run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        result.exit_code,
        result.stdout,
        result.stderr
    );
    assert!(
        result
            .stdout
            .contains("controller-owned routing: this controller issues every credit"),
        "the ramped run must have admitted controller-owned routing:\n{}",
        result.stderr
    );
    assert_eq!(
        result.artifacts.request_count(),
        f64::from(RAMP_REQUESTS),
        "a ramp throttles issuance; it must not lose any of the authored budget"
    );

    let half = (RAMP_REQUESTS as usize - 1) / 2;
    let configured = configured_ramp_intervals_secs();
    let configured_early = median_secs(configured[..half].to_vec());
    let configured_late = median_secs(configured[half..].to_vec());
    let authored = 1.0 / f64::from(RAMP_RATE_PER_SEC);

    let estimates = issue_interval_estimates_secs(&result);
    let measured_early = median_secs(estimates[..half].concat());
    let measured_late = median_secs(estimates[half..].concat());
    let readout = format!(
        "measured early/late median interval {:.1}ms/{:.1}ms, configured ramp {:.1}ms/{:.1}ms, \
         authored {:.1}ms",
        measured_early * 1e3,
        measured_late * 1e3,
        configured_early * 1e3,
        configured_late * 1e3,
        authored * 1e3
    );
    eprintln!("ramp admission readout: {readout}");

    let floor_bar = (authored + configured_early) / 2.0;
    assert!(
        measured_early > floor_bar,
        "the controller's early credits must be paced from the ramp's floor rather than the \
         authored rate (early median must exceed {:.1}ms): {readout}\nper-slot estimates (s): \
         {estimates:?}",
        floor_bar * 1e3
    );
    assert!(
        measured_late > authored,
        "the controller must never issue faster than the authored rate, even where the ramp is \
         fastest (late median must exceed {:.1}ms): {readout}\nper-slot estimates (s): \
         {estimates:?}",
        authored * 1e3
    );
}

// ---------------------------------------------------------------------------
// Closed-loop admission: the controller's own adaptive_scale controller.
// ---------------------------------------------------------------------------

/// Duration of the adaptive profiling phase, in seconds.
///
/// The controller assesses once per second and `ramp_until_fail` needs several
/// windows to discover a boundary, breach it, and hold it through sustain. This
/// leaves room for roughly a dozen.
const ADAPTIVE_SECONDS: f64 = 16.0;

/// A controller-owned run whose profiling-phase admission is decided by an
/// adaptive controller rather than by the authored cap.
///
/// The authored `concurrency` is deliberately far above the adaptive maximum: a
/// controller that parsed `adaptive_scale` and then admitted on the authored cap
/// would saturate the mock immediately and produce a completely different
/// trajectory.
///
/// The phase carries *both* a `requests` budget and a `duration`, because the
/// two sides demand different things of it: every distributed phase must carry
/// a `requests` or `sessions` budget (`controller.rs`'s partition accounting
/// needs one), while `adaptive_scale` requires a duration long enough to assess
/// more than once. The budget is set far above anything this phase can issue so
/// the duration is what actually binds.
fn adaptive_config(url: &str) -> String {
    format!(
        "schemaVersion: \"2.0\"\n\
         benchmark:\n\
        \x20 models: [{DEFAULT_MODEL}]\n\
        \x20 endpoint:\n\
        \x20   urls: [\"{url}\"]\n\
        \x20   type: chat\n\
        \x20   streaming: true\n\
        \x20 dataset:\n\
        \x20   type: synthetic\n\
        \x20   entries: 2000\n\
        \x20   prompts:\n\
        \x20     isl: 32\n\
        \x20     osl: 8\n\
        \x20 phases:\n\
        \x20   - name: profiling\n\
        \x20     type: concurrency\n\
        \x20     concurrency: 64\n\
        \x20     requests: 1000000\n\
        \x20     duration: {ADAPTIVE_SECONDS}\n\
        \x20     adaptive_scale:\n\
        \x20       enabled: true\n\
        \x20       control_variable: concurrency\n\
        \x20       min_concurrency: 1\n\
        \x20       maximum: 48\n\
        \x20       assessment_period: 1.0\n\
        \x20       min_completed_requests: 1\n\
        \x20       sustain_duration: 1.0\n\
        \x20       strategy:\n\
        \x20         type: ramp_until_fail\n\
        \x20         step_policy: sla_margin\n\
        \x20         base_step: 3\n\
        \x20         max_step_multiplier: 1\n\
        \x20     sla:\n\
        \x20       request_latency:\n\
        \x20         p95:\n\
        \x20           le: 100\n\
         \n\
         runtime:\n\
        \x20 workers: {WORKERS}\n\
        \x20 worker_groups: {WORKER_GROUPS}\n\
        \x20 dispatch: centralized\n\
        \x20 ui: none\n"
    )
}

/// **A real cross-process controller-owned run whose `adaptive_scale`
/// controller genuinely retargets admission from measurements its worker
/// groups made.**
///
/// This is the executed proof that the feedback path exists at all. The
/// controller process runs the adaptive controller and owns admission; the
/// requests it is deciding about run in two *other* processes, and the only way
/// their latencies reach the decision is the credit lane's periodic window
/// report. Three independent readouts, each failing for a different broken
/// wiring:
///
/// - the controller wrote `adaptive_scale_events.jsonl` at all, and its windows
///   carry a non-zero `sample_count`. A controller whose reports never arrived
///   still emits windows — empty ones, assessed as inconclusive forever — so it
///   is the sample count, not the file, that proves the wire carried
///   measurements.
/// - at least one `adaptive_decision` *raised* the control value. That is the
///   actuator writing the issuer's own admission cell; without it the run would
///   sit at the authored minimum for the whole phase.
/// - the run saturated: `boundary_discovered` means a reported window breached
///   the SLA and the controller stepped back. That closes the loop in the other
///   direction — a wire carrying only optimistic measurements could raise
///   forever and discover nothing.
///
/// The mock is configured with `ttft_concurrency_quad_ms`, so its latency grows
/// with offered concurrency: saturation is a deterministic function of what the
/// controller admits rather than of load on the machine running the test.
#[tokio::test]
async fn distributed_centralized_adaptive_scale_closes_its_loop_over_the_credit_lane() {
    let cfg = aiperf_mock_server::config::MockServerConfig {
        ttft: 15.0,
        itl: 0.0,
        ttft_concurrency_quad_ms: 3.0,
        ttft_jitter_cv: 0.0,
        itl_jitter_cv: 0.0,
        ..Default::default()
    };
    let h = AIPerfHarness::new_with(cfg).await;

    let dir = tempfile::TempDir::new().unwrap();
    let config_path = dir.path().join("adaptive.yaml");
    std::fs::write(&config_path, adaptive_config(&h.mock.url)).expect("write adaptive config");
    let result = h.run_timeout(
        &format!(
            "--config {} --random-seed 42 --log-level debug --extra-inputs ignore_eos:true",
            config_path.display()
        ),
        300,
    );
    assert!(
        result.success(),
        "the adaptive controller-owned run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        result.exit_code,
        result.stdout,
        result.stderr
    );
    assert!(
        result
            .stdout
            .contains("controller-owned routing: this controller issues every credit"),
        "the run must have admitted controller-owned routing:\n{}",
        result.stderr
    );

    let events_path = result
        .artifacts
        .find_file("**/adaptive_scale_events.jsonl")
        .expect("the controller wrote adaptive_scale_events.jsonl");
    let events: Vec<serde_json::Value> = std::fs::read_to_string(&events_path)
        .expect("read the adaptive event log")
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).expect("an adaptive event decodes"))
        .collect();
    assert!(!events.is_empty(), "the adaptive event log is empty");

    let measured_windows = events
        .iter()
        .filter(|event| {
            event["event"] == "adaptive_window"
                && event["sample_count"]
                    .as_u64()
                    .is_some_and(|count| count > 0)
        })
        .count();
    assert!(
        measured_windows > 0,
        "every assessment window was empty, so no worker-group measurement crossed the credit \
         lane and the controller cannot have decided anything from data:\n{events:#?}"
    );

    let raised = events.iter().any(|event| {
        event["event"] == "adaptive_decision"
            && match (
                event["control_value_before"].as_f64(),
                event["control_value_after"].as_f64(),
            ) {
                (Some(before), Some(after)) => after > before,
                _ => false,
            }
    });
    assert!(
        raised,
        "no adaptive decision raised the control value, so the controller's own admission was \
         never retargeted by what its worker groups measured:\n{events:#?}"
    );

    let names: std::collections::HashSet<&str> = events
        .iter()
        .filter_map(|event| event["event"].as_str())
        .collect();
    assert!(
        names.contains("boundary_discovered"),
        "the run never discovered a boundary, so no reported window ever breached the SLA: the \
         feedback path carried only measurements that agreed with raising:\n{names:?}"
    );
}

/// The mirror image of the credit-lane proof above: the SAME adaptive shape
/// under autonomous dispatch has no aggregate observer — adaptive bounds are
/// run-global and never sliced per worker group, so each group would build
/// its own controller over the full `[minimum, maximum]` while measuring only
/// its own share of the load. Admission refuses the shape before any worker
/// group launches and names `runtime.dispatch: centralized` as the supported
/// mode. This pins, end to end, the gate `validate_distributed_phase_budgets`
/// applies to `duration`/`adaptive_scale` bounds.
#[tokio::test]
async fn distributed_autonomous_adaptive_scale_is_refused_at_admission() {
    let h = AIPerfHarness::new().await;
    let dir = tempfile::TempDir::new().unwrap();
    let config_path = dir.path().join("adaptive-autonomous.yaml");
    std::fs::write(&config_path, adaptive_config(&h.mock.url)).expect("write adaptive config");
    {
        let dispatch = "independent";
        // `--tokenizer builtin` keeps the refusal path offline-venue-proof:
        // the harness otherwise appends its default tokenizer, and the
        // controller resolves corpus facts (tokenizer included) before the
        // phase admission this test exercises.
        let result = h.run_timeout(
            &format!(
                "--config {} --random-seed 42 --dispatch {dispatch} --tokenizer builtin",
                config_path.display()
            ),
            120,
        );
        assert!(
            !result.success(),
            "autonomous ({dispatch}) adaptive run must be refused at admission; stdout:\n{}\nstderr:\n{}",
            result.stdout,
            result.stderr
        );
        let output = format!("{}\n{}", result.stdout, result.stderr);
        assert!(
            output.contains("adaptive_scale") && output.contains("centralized"),
            "autonomous ({dispatch}) adaptive refusal must name the bound and the supported dispatch mode; stdout:\n{}\nstderr:\n{}",
            result.stdout,
            result.stderr
        );
    }
}

/// A multi-turn controller-owned run that once hit three refusals at
/// admission: no authored `randomSeed`, a `shuffle` sampler, and one execution
/// worker per worker group. The controller now composes its corpus with the
/// shared seed every worker envelope carries, replays the shuffle sampler
/// itself, and a lone worker hosts its group's credits on the issuer's reactor.
#[tokio::test]
async fn distributed_centralized_seedless_shuffled_multi_turn_runs_at_one_worker_per_group() {
    if cfg!(target_os = "macos") {
        return; // artifact e2es are flaky on macOS CI
    }
    let h = AIPerfHarness::new().await;
    let dir = tempfile::TempDir::new().unwrap();
    let dataset = write_multi_turn_dataset(dir.path());
    let config = multi_turn_config(&h.mock.url, &dataset)
        .replace(&format!("randomSeed: {MULTI_TURN_SEED}\n"), "")
        .replace(
            "   format: multi_turn\n",
            "   format: multi_turn\n    sampling: shuffle\n",
        )
        .replace(
            &format!("workers: {WORKERS}\n"),
            &format!("workers: {WORKER_GROUPS}\n"),
        );
    assert!(!config.contains("randomSeed"), "{config}");
    assert!(config.contains("sampling: shuffle"), "{config}");
    let cfg = dir.path().join("seedless_shuffled.yaml");
    std::fs::write(&cfg, config).expect("write seedless shuffled config");
    let r = h.run_timeout(
        &format!("--config {} --log-level debug", cfg.display()),
        240,
    );
    assert!(
        r.success(),
        "seedless shuffled multi-turn run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    assert!(
        r.stdout
            .contains("controller-owned routing: this controller issues every credit"),
        "the controller must own routing:\n{}",
        r.stderr
    );
    assert!(
        r.artifacts
            .jsonl()
            .iter()
            .all(|record| record["error"].is_null()),
        "seedless shuffled multi-turn records must contain no failed inference"
    );
    let records = r.artifacts.jsonl();
    assert_eq!(records.len(), MULTI_TURN_REQUESTS as usize);
    let mut first_turn_order = Vec::new();
    for record in &records {
        let metadata = &record["metadata"];
        let conversation = metadata["conversation_id"].as_str().unwrap().to_owned();
        let turn = metadata["turn_index"].as_u64().unwrap() as u32;
        assert!(
            turn < authored_turns(&conversation),
            "{conversation} executed turn {turn} past its authored length"
        );
        if turn == 0 {
            first_turn_order.push(conversation);
        }
    }
    assert!(!first_turn_order.is_empty());
}

/// A `fixed_schedule` phase replayed by the controller across two worker
/// groups: every trace entry runs exactly once, under the local workload's
/// `fixed-schedule-{conversation_id}` session identity.
#[tokio::test]
async fn distributed_centralized_fixed_schedule_replays_every_entry_once() {
    fixed_schedule_replay(None).await;
}

#[tokio::test]
async fn distributed_default_fixed_schedule_enforces_session_and_prefill_ceilings() {
    fixed_schedule_replay(Some((2, 1))).await;
}

async fn fixed_schedule_replay(caps: Option<(usize, usize)>) {
    if cfg!(target_os = "macos") {
        return; // artifact e2es are flaky on macOS CI
    }
    const ENTRIES: usize = 12;
    let h = AIPerfHarness::new().await;
    let dir = tempfile::TempDir::new().unwrap();
    let mut trace = String::new();
    for entry in 0..ENTRIES {
        trace.push_str(
            &serde_json::json!({
                "timestamp": if caps.is_some() { 0 } else { entry * 40 },
                "input_length": 16,
                "output_length": 4,
                "hash_ids": [entry],
            })
            .to_string(),
        );
        trace.push('\n');
    }
    let trace_path = dir.path().join("trace.jsonl");
    std::fs::write(&trace_path, trace).expect("write trace");
    let admission = caps.map_or_else(String::new, |(sessions, prefill)| {
        format!("      concurrency: {sessions}\n      prefill_concurrency: {prefill}\n")
    });
    let dispatch = if caps.is_some() {
        ""
    } else {
        "  dispatch: centralized\n"
    };
    let config = format!(
        "schemaVersion: \"2.0\"\n\
         benchmark:\n\
        \x20 models: [{DEFAULT_MODEL}]\n\
        \x20 endpoint:\n\
        \x20   urls: [\"{url}\"]\n\
        \x20   type: chat\n\
        \x20   streaming: true\n\
        \x20 dataset:\n\
        \x20   type: file\n\
        \x20   format: mooncake_trace\n\
        \x20   path: {path}\n\
        \x20 phases:\n\
        \x20   - name: profiling\n\
        \x20     type: fixed_schedule\n\
         {admission}\
        \x20 artifacts:\n\
        \x20   records:\n\
        \x20     - jsonl\n\
         \n\
         runtime:\n\
        \x20 workers: {WORKERS}\n\
        \x20 worker_groups: {WORKER_GROUPS}\n\
         {dispatch}\
        \x20 ui: none\n",
        url = h.mock.url,
        path = trace_path.display(),
    );
    let cfg = dir.path().join("fixed_schedule.yaml");
    std::fs::write(&cfg, config).expect("write fixed-schedule config");
    let r = h.run_timeout(
        &format!("--config {} --log-level debug", cfg.display()),
        240,
    );
    assert!(
        r.success(),
        "distributed fixed-schedule run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    assert!(
        r.stdout
            .contains("controller-owned routing: this controller issues every credit"),
        "the controller must own the replay:\n{}",
        r.stderr
    );
    let records = r.artifacts.jsonl();
    assert_eq!(
        records.len(),
        ENTRIES,
        "every trace entry runs exactly once"
    );
    if let Some((sessions, prefill)) = caps {
        for (end_field, cap) in [("request_end_ns", sessions), ("request_ack_ns", prefill)] {
            let mut events = Vec::new();
            for record in &records {
                let metadata = &record["metadata"];
                let start = metadata["request_start_ns"]
                    .as_i64()
                    .expect("raw request start");
                let end = metadata[end_field].as_i64().expect("raw admission release");
                assert!(end >= start);
                events.push((start, 1i64));
                events.push((end, -1i64));
            }
            events.sort_unstable();
            let mut active = 0i64;
            let mut peak = 0i64;
            for (_, change) in events {
                active += change;
                peak = peak.max(active);
            }
            assert_eq!(active, 0);
            assert!(
                peak <= cap as i64,
                "{end_field} admission peak {peak} exceeds {cap}"
            );
        }
    }
    let mut sessions: Vec<String> = records
        .iter()
        .map(|record| {
            record["metadata"]["x_correlation_id"]
                .as_str()
                .unwrap_or_default()
                .to_owned()
        })
        .collect();
    sessions.sort();
    sessions.dedup();
    assert_eq!(
        sessions.len(),
        ENTRIES,
        "one session per entry: {sessions:?}"
    );
    assert!(
        sessions
            .iter()
            .all(|session| session.starts_with("fixed-schedule-")),
        "{sessions:?}"
    );
}

/// The authored text of each turn of the failed-first-turn conversation.
const FAILED_CHAIN_TURNS: [&str; 3] = [
    "failed chain opening question",
    "failed chain follow-up question",
    "failed chain closing question",
];

/// A controller-owned fixed-schedule conversation whose first turn fails still
/// runs its whole authored chain, end to end through the real controller,
/// worker groups and HTTP transport.
///
/// The mock fails exactly one request (an error budget of one at a 100% rate),
/// and the conversation's first turn is the only request scheduled at
/// timestamp 0, so it is the one that fails. The raw records must keep that
/// failure, run each later turn exactly once from its authored text (there is
/// no reply to splice, so no assistant message may appear before the first
/// completed turn), and count the whole chain plus the independent entry.
#[tokio::test]
async fn distributed_fixed_schedule_continues_a_conversation_after_its_failed_first_turn() {
    if cfg!(target_os = "macos") {
        return; // artifact e2es are flaky on macOS CI
    }
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        workers: 8,
        no_tokenizer: true,
        random_seed: Some(7),
        error_rate: 100.0,
        error_status_codes: vec![500],
        error_budget: Some(1),
        ..MockServerConfig::default()
    })
    .await;
    let dir = tempfile::TempDir::new().unwrap();
    let mut trace = String::new();
    for (turn, text) in FAILED_CHAIN_TURNS.iter().enumerate() {
        let mut entry = serde_json::json!({
            "session_id": "failed-chain",
            "text_input": text,
            "output_length": 4,
        });
        if turn == 0 {
            entry["timestamp"] = serde_json::json!(0);
        } else {
            entry["delay"] = serde_json::json!(20);
        }
        trace.push_str(&entry.to_string());
        trace.push('\n');
    }
    trace.push_str(
        &serde_json::json!({
            "session_id": "independent",
            "timestamp": 300,
            "text_input": "independent question",
            "output_length": 4,
        })
        .to_string(),
    );
    trace.push('\n');
    let trace_path = dir.path().join("trace.jsonl");
    std::fs::write(&trace_path, trace).expect("write trace");
    let config = format!(
        "schemaVersion: \"2.0\"\n\
         benchmark:\n\
        \x20 models: [{DEFAULT_MODEL}]\n\
        \x20 endpoint:\n\
        \x20   urls: [\"{url}\"]\n\
        \x20   type: chat\n\
        \x20   streaming: true\n\
        \x20 dataset:\n\
        \x20   type: file\n\
        \x20   format: mooncake_trace\n\
        \x20   path: {path}\n\
        \x20 phases:\n\
        \x20   - name: profiling\n\
        \x20     type: fixed_schedule\n\
        \x20 artifacts:\n\
        \x20   raw: true\n\
        \x20   records:\n\
        \x20     - jsonl\n\
         \n\
         runtime:\n\
        \x20 workers: {WORKERS}\n\
        \x20 worker_groups: {WORKER_GROUPS}\n\
        \x20 dispatch: centralized\n\
        \x20 ui: none\n",
        url = h.mock.url,
        path = trace_path.display(),
    );
    let cfg = dir.path().join("failed_first_turn.yaml");
    std::fs::write(&cfg, config).expect("write failed-first-turn config");
    let r = h.run_timeout(
        &format!("--config {} --log-level debug", cfg.display()),
        240,
    );
    assert!(
        r.success(),
        "a partially failed distributed run still succeeds (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    assert!(
        r.stdout
            .contains("controller-owned routing: this controller issues every credit"),
        "the controller must own the replay:\n{}",
        r.stdout
    );

    let raw = r.artifacts.raw_records();
    assert_eq!(
        raw.len(),
        FAILED_CHAIN_TURNS.len() + 1,
        "the whole authored chain plus the independent entry is sent once each: {raw:#?}"
    );
    assert_eq!(
        r.artifacts.jsonl().len(),
        raw.len(),
        "the retained records count the same chain"
    );
    let text_of = |record: &serde_json::Value| record["payload"].to_string();
    let mut chain: Vec<&serde_json::Value> = raw
        .iter()
        .filter(|record| text_of(record).contains("failed chain"))
        .collect();
    chain.sort_by_key(|record| record["metadata"]["turn_index"].as_u64());
    let turns: Vec<Option<u64>> = chain
        .iter()
        .map(|record| record["metadata"]["turn_index"].as_u64())
        .collect();
    assert_eq!(
        turns,
        vec![Some(0), Some(1), Some(2)],
        "each authored turn runs exactly once: {chain:#?}"
    );
    let sessions: std::collections::BTreeSet<&str> = chain
        .iter()
        .map(|record| {
            record["metadata"]["x_correlation_id"]
                .as_str()
                .expect("raw record session")
        })
        .collect();
    assert_eq!(
        sessions.len(),
        1,
        "one session carries the chain: {sessions:?}"
    );

    let failed: Vec<&serde_json::Value> = raw
        .iter()
        .filter(|record| !record["error"].is_null())
        .collect();
    assert_eq!(failed.len(), 1, "exactly the injected failure: {raw:#?}");
    assert_eq!(
        failed[0]["metadata"]["turn_index"].as_u64(),
        Some(0),
        "the first turn is the failure"
    );
    assert!(
        text_of(failed[0]).contains(FAILED_CHAIN_TURNS[0]),
        "the failed record is the chain's first turn: {:#}",
        failed[0]
    );
    assert!(
        chain[1..].iter().all(|record| record["error"].is_null()),
        "the continuation turns succeed: {chain:#?}"
    );

    // The continuation after the failure is built from authored content: its
    // own text is present and no assistant reply was fabricated for the
    // failed turn.
    let follow_up = &chain[1]["payload"];
    assert!(
        follow_up.to_string().contains(FAILED_CHAIN_TURNS[1]),
        "the follow-up sends its authored text: {follow_up:#}"
    );
    let assistant_messages = follow_up["messages"]
        .as_array()
        .expect("chat payload messages")
        .iter()
        .filter(|message| message["role"] == "assistant")
        .count();
    assert_eq!(
        assistant_messages, 0,
        "a failed turn has no reply to splice: {follow_up:#}"
    );
    assert!(
        chain[2]["payload"]
            .to_string()
            .contains(FAILED_CHAIN_TURNS[2]),
        "the closing turn sends its authored text: {:#}",
        chain[2]["payload"]
    );
}

/// The controller ROOT profiling rate divides by the merged measured
/// lifecycle window, not the record extent — here deliberately separated by a
/// fixed_schedule first-turn delay (`auto_offset: false`, so each entry fires
/// at `timestamp_ms - start_offset` from the phase anchor: entries at 3000ms+
/// with `start_offset: 1000` give a true ~2s gap).
#[cfg(unix)]
#[tokio::test]
async fn distributed_root_rate_uses_measured_window_not_record_extent() {
    const ENTRIES: usize = 6;
    let h = AIPerfHarness::new().await;
    let dir = tempfile::TempDir::new().unwrap();
    let mut trace = String::new();
    // Two early entries at 0/100ms, four profiling entries at 3000ms+. The
    // oracle's shared loader window comes from the FIRST offset-bearing phase
    // (here profiling's start_offset=1000), so the early pair is dropped at
    // load and no phase can recover it; warmup therefore authors no offsets
    // and draws from the windowed corpus instead of replaying trace times.
    for (index, timestamp) in [0, 100, 3000, 3100, 3200, 3300].iter().enumerate() {
        trace.push_str(
            &serde_json::json!({
                "timestamp": timestamp,
                "input_length": 16,
                "output_length": 4,
                "hash_ids": [index],
            })
            .to_string(),
        );
        trace.push('\n');
    }
    let trace_path = dir.path().join("trace.jsonl");
    std::fs::write(&trace_path, trace).expect("write trace");
    let config = format!(
        "schemaVersion: \"2.0\"\n\
         benchmark:\n\
        \x20 models: [{DEFAULT_MODEL}]\n\
        \x20 endpoint:\n\
        \x20   urls: [\"{url}\"]\n\
        \x20   type: chat\n\
        \x20   streaming: true\n\
        \x20 dataset:\n\
        \x20   type: file\n\
        \x20   format: mooncake_trace\n\
        \x20   path: {path}\n\
        \x20 phases:\n\
        \x20 - name: warmup\n\
        \x20   type: concurrency\n\
        \x20   concurrency: 1\n\
        \x20   requests: 2\n\
        \x20 - name: profiling\n\
        \x20   type: fixed_schedule\n\
        \x20   auto_offset: false\n\
        \x20   start_offset: 1000\n\
         \n\
         runtime:\n\
        \x20 workers: {WORKERS}\n\
        \x20 worker_groups: {WORKER_GROUPS}\n\
        \x20 dispatch: centralized\n\
        \x20 ui: none\n",
        url = h.mock.url,
        path = trace_path.display(),
    );
    let cfg = dir.path().join("fixed_schedule_window.yaml");
    std::fs::write(&cfg, config).expect("write fixed-schedule config");
    let r = h.run_timeout(&format!("--config {}", cfg.display()), 240);
    assert!(
        r.success(),
        "distributed fixed-schedule window run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    let manifest: serde_json::Value = serde_json::from_slice(
        &std::fs::read(h.artifact_path().join("phase_manifest.json")).expect("root manifest"),
    )
    .expect("manifest parses");
    let phases = manifest["phases"].as_array().expect("phases");
    assert_eq!(phases.len(), 2, "{manifest}");
    assert_eq!(phases[0]["phase_name"], "warmup");
    assert_eq!(phases[1]["phase_name"], "profiling");
    let (window_start, window_end) = (
        phases[1]["start_ns"].as_i64().expect("measured start"),
        phases[1]["end_ns"].as_i64().expect("measured end"),
    );
    assert!(window_start < window_end, "measured window ordered");
    let window_s = (window_end - window_start) as f64 / 1_000_000_000.0;
    let report = r.artifacts.json();
    assert_eq!(
        report["request_count"]["avg"].as_f64(),
        Some((ENTRIES - 2) as f64),
        "the four profiling entries ran: {report}"
    );
    // The report's benchmark_duration is the record extent; the measured
    // lifecycle window deliberately exceeds it by ~2s of first-turn offset.
    let extent_s = report["benchmark_duration"]["avg"]
        .as_f64()
        .expect("benchmark_duration");
    assert!(
        window_s >= extent_s + 1.0,
        "the lifecycle window must deliberately exceed the record extent \
         (window {window_s}s vs extent {extent_s}s)"
    );
    let throughput = report["request_throughput"]["avg"]
        .as_f64()
        .expect("root throughput");
    let expected = (ENTRIES - 2) as f64 / window_s;
    assert!(
        (throughput - expected).abs() <= expected * 1e-9,
        "root rate divides by the measured window (expected {expected}, got {throughput})"
    );
    let extent_rate = (ENTRIES - 2) as f64 / extent_s;
    assert!(
        (throughput - extent_rate).abs() > extent_rate * 0.1,
        "the record-extent rate {extent_rate} must NOT be what the root reports"
    );
}

/// Public multi-group replay uses the controller's global wire budget rather
/// than partitioning a turn cap by the number of roots each group owns.
#[tokio::test]
async fn distributed_fixed_schedule_uneven_turns_preserve_wire_cap() {
    let directory = tempfile::tempdir().unwrap();
    let trace = directory.path().join("uneven replay.jsonl");
    let turn_counts = [2_u64, 6];
    let expected_turns: std::collections::BTreeSet<_> = turn_counts
        .into_iter()
        .enumerate()
        .flat_map(|(root, count)| (0..count).map(move |turn| (format!("root-{root}"), turn)))
        .collect();
    let rows: Vec<_> = turn_counts
        .into_iter()
        .enumerate()
        .map(|(root, count)| {
            let turns: Vec<_> = (0..count)
                .map(|turn| {
                    serde_json::json!({
                        "timestamp": turn,
                        "text": format!("root-{root}-turn-{turn}"),
                        "output_length": 1,
                    })
                })
                .collect();
            serde_json::json!({"session_id": format!("root-{root}"), "turns": turns}).to_string()
        })
        .collect();
    std::fs::write(&trace, rows.join("\n") + "\n").unwrap();
    for dispatch in [None, Some("centralized"), Some("independent")] {
        for cap in [None, Some(7)] {
            let h = AIPerfHarness::new_with(MockServerConfig {
                fast: true,
                workers: 8,
                no_tokenizer: true,
                request_capture_capacity: 32,
                ..MockServerConfig::default()
            })
            .await;
            h.mock.state.clear_request_captures();
            let mut phase = serde_json::json!({
                "name": "profiling", "type": "fixed_schedule",
            });
            if let Some(cap) = cap {
                phase["requests"] = serde_json::json!(cap);
            }
            let mut config = serde_json::json!({
                "schemaVersion": "2.0", "randomSeed": 7,
                "runtime": {"workers": WORKERS, "worker_groups": WORKER_GROUPS, "ui": "none"},
                "benchmark": {
                    "models": [DEFAULT_MODEL],
                    "endpoint": {"urls": [h.mock.url], "type": "chat", "streaming": true},
                    "dataset": {"type": "file", "format": "multi_turn", "path": trace,
                        "sampling": "sequential"},
                    "phases": [phase],
                    "artifacts": {"raw": true, "records": ["jsonl"]},
                },
            });
            if let Some(dispatch) = dispatch {
                config["runtime"]["dispatch"] = serde_json::json!(dispatch);
            }
            let path = directory.path().join("config.json");
            std::fs::write(&path, config.to_string()).unwrap();
            let result = h.run_timeout(
                &format!(
                    "--config \"{}\" --tokenizer builtin --log-level debug",
                    path.display()
                ),
                240,
            );
            let captures = h.mock.state.request_captures();
            let posts: Vec<_> = captures
                .iter()
                .filter(|capture| capture.method == "POST")
                .collect();
            result.retain_proof(
                "distributed_fixed_schedule_uneven_turns_preserve_wire_cap",
                &format!("{}-cap-{}", dispatch.unwrap_or("default"), cap.unwrap_or(8)),
                serde_json::json!({"dispatch": dispatch, "cap": cap, "turn_counts": [2, 6],
                    "worker_groups": WORKER_GROUPS, "workers": WORKERS}),
                &[("inference", captures.clone())],
            );
            if dispatch == Some("independent") {
                assert!(
                    !result.success(),
                    "independent fixed replay must be refused"
                );
                let diagnostic = format!("{}\n{}", result.stdout, result.stderr);
                assert!(
                    diagnostic
                        .contains("distributed runs support only request-bounded phase types"),
                    "{diagnostic}"
                );
                assert!(posts.is_empty(), "refusal must precede inference HTTP");
                continue;
            }
            assert!(result.success(), "{}\n{}", result.stdout, result.stderr);
            assert!(
                result
                    .stdout
                    .contains("controller-owned routing: this controller issues every credit"),
                "{}\n{}",
                result.stdout,
                result.stderr
            );
            assert_eq!(
                retention_lines(&result.stdout).len(),
                WORKER_GROUPS as usize,
                "each worker group must have executed its retention decision"
            );
            let expected = cap.unwrap_or(8) as usize;
            let records = result.artifacts.jsonl();
            let raw = result.artifacts.raw_records();
            assert_eq!(raw.len(), expected);
            assert!(
                raw.iter().all(|record| record["error"].is_null()),
                "inference errors: {raw:?}"
            );
            assert!(!result.artifacts.was_cancelled());
            assert_eq!(records.len(), expected);
            assert_eq!(posts.len(), expected);
            assert_eq!(result.artifacts.request_count(), expected as f64);
            assert_eq!(
                phase_ordinals(&result)["profiling"],
                (0..expected as u64).collect::<Vec<_>>()
            );
            let mut identities = std::collections::BTreeSet::new();
            for record in records {
                let metadata = &record["metadata"];
                let identity = (
                    metadata["conversation_id"].as_str().unwrap().to_owned(),
                    metadata["turn_index"].as_u64().unwrap(),
                );
                assert!(
                    expected_turns.contains(&identity),
                    "unauthored turn: {identity:?}"
                );
                assert!(identities.insert(identity), "duplicate logical turn");
            }
            if cap.is_none() {
                assert_eq!(identities, expected_turns);
            }
        }
    }
}
