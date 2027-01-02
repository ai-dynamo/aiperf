// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The publisher's observation sequence folded through a real sweep
//! server (raw loopback HTTP, the style of `live_web.rs`'s tests), and
//! the per-child server suppression decision.

use std::io::{Read as _, Write as _};
use std::net::TcpStream;
use std::time::Duration;

use aiperf_core::model::report::aggregate_output::SummaryMetricObservation;
use aiperf_core::model::report::aggregate_output::SummaryStat;

use std::collections::BTreeMap;
use std::path::PathBuf;

use aiperf_core::config::model::phase::SlaFilter as ConfigSlaFilter;
use aiperf_core::config::model::runtime::Runtime;
use aiperf_core::model::report::aggregate_output::RunSummaryObservation;
use aiperf_core::planner_protocol::ObservationStat;
use aiperf_results::live_view::sweep::SweepPhase;
use aiperf_workloads::resolve::planner::AdaptiveCellEarlyStop;

use aiperf::live::web::{LiveWebServer, SweepFrameDropCounts};
use aiperf::sweep::trials::{ProfileRunOutcome, ProfileRunResult};
use aiperf::sweep_live_probe::*;

/// One raw HTTP/1.1 GET over loopback; the server closes after
/// `Connection: close`. Returns (status, body).
fn get(port: u16, path: &str) -> (u16, Vec<u8>) {
    let mut stream =
        TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, port)).expect("connect to the server");
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .expect("set read timeout");
    stream
        .write_all(
            format!("GET {path} HTTP/1.1\r\nhost: 127.0.0.1:{port}\r\nconnection: close\r\n\r\n")
                .as_bytes(),
        )
        .expect("write request");
    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .expect("read the response to close");
    let header_end = raw
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .map(|position| position + 4)
        .expect("the response has a header terminator");
    let head = std::str::from_utf8(&raw[..header_end]).expect("headers are utf-8");
    let status = head
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse::<u16>().ok())
        .expect("the status line carries a code");
    (status, raw[header_end..].to_vec())
}

fn runtime_with_port(port: u16) -> Runtime {
    Runtime {
        api_port: Some(port),
        ..Runtime::default()
    }
}

/// The invocation run identity (a `benchmark_id`) every publisher here
/// derives its served sweep identity from.
const RUN_IDENTITY: &str = "0123456789ab";

/// The current served sweep view, if the snapshot route answers.
fn snapshot_view(port: u16, id: &str) -> Option<serde_json::Value> {
    let (status, body) = get(port, &format!("/api/live/sweeps/{id}/snapshot"));
    if status != 200 {
        return None;
    }
    let snapshot: serde_json::Value = serde_json::from_slice(&body).expect("the snapshot is JSON");
    Some(snapshot["frames"][1]["payload"]["view"].clone())
}

/// Poll the served snapshot until `ready` holds or the deadline passes.
/// The frame drain decodes and folds asynchronously, so a test never
/// reads at a fixed instant after publishing.
fn view_when(port: u16, id: &str, ready: impl Fn(&serde_json::Value) -> bool) -> serde_json::Value {
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    loop {
        if let Some(view) = snapshot_view(port, id)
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

fn summary() -> RunSummaryObservation {
    RunSummaryObservation {
        metrics: BTreeMap::from([(
            "request_latency".to_owned(),
            SummaryMetricObservation {
                unit: "ms".to_owned(),
                stats: BTreeMap::from([(SummaryStat::Avg, 100.0), (SummaryStat::P99, 250.0)]),
            },
        )]),
        ..RunSummaryObservation::default()
    }
}

/// The publisher's lifecycle sequence for a synthetic one-cell plan —
/// declared facts, cell, admitted, executing, terminal, headline, cell
/// convergence, a cooldown interval, the planner verdict, finished —
/// crosses the `SweepEventV2` frame ingest and folds into the expected
/// [`aiperf_results::live_view::sweep::SweepView`] on the served snapshot.
#[test]
fn the_publisher_sequence_folds_into_the_expected_sweep_view() {
    let runtime = runtime_with_port(0);
    let mut publisher = SweepLivePublisher::start(Some(&runtime), RUN_IDENTITY)
        .expect("the sweep server binds")
        .expect("a declared api port starts the sweep server");
    publisher.declare(
        Some("model-x"),
        Some(1),
        Some(1),
        static_spec(
            Some("grid"),
            Some("concurrency-ramp"),
            &[ConfigSlaFilter {
                metric_tag: "request_latency".to_owned(),
                stat: "p99".to_owned(),
                op: "le".to_owned(),
                threshold: 250.0,
            }],
        ),
        &PlanDeclaration {
            params: vec!["concurrency".to_owned()],
            order: Some("repeated".to_owned()),
            trials_per_cell: Some(1),
        },
    );
    publisher.cell(
        0,
        "concurrency=8",
        BTreeMap::from([("concurrency".to_owned(), "8".to_owned())]),
        1,
    );
    publisher.run_started("trial-0-0", 0, 0);
    publisher.trial_executing("trial-0-0");
    publisher.run_finished("trial-0-0", RunEnd::Succeeded(&summary()));
    publisher.cell_converged(0);

    // The host-owned cooldown appears while in force and clears at its
    // observed end; the planner verdict carries the stop reason and the
    // host's iteration count.
    publisher.cooldown(2.5);
    let cooling = view_when(publisher.port(), publisher.id(), |view| {
        view["cooldown_seconds"].as_f64() == Some(2.5)
    });
    assert_eq!(cooling["cooldown_seconds"], 2.5);
    publisher.cooldown_ended();
    publisher.verdict(Some("monotonic_precision_reached"), Some(3));
    publisher.finish(SweepPhase::Succeeded);

    let view = view_when(publisher.port(), publisher.id(), |view| {
        view["finished"] == true
    });

    // The declared meta, with the terminal phase and both host-observed
    // instants; a local sweep carries no store provenance.
    assert_eq!(view["meta"]["sweep_id"], publisher.id());
    assert_eq!(view["meta"]["phase"], "succeeded");
    assert_eq!(view["meta"]["model"], "model-x");
    assert_eq!(view["meta"]["total_variations"], 1);
    assert_eq!(view["meta"]["runs_planned"], 1);
    assert!(view["meta"]["started_at_ns"].is_string());
    assert!(view["meta"]["finished_at_ns"].is_string());
    assert!(view["meta"].get("source").is_none());

    // The declared spec: sweep type, the recipe's Pareto axes as
    // objectives, and the declared filter.
    assert_eq!(view["spec"]["sweep_type"], "grid");
    assert_eq!(view["spec"]["objectives"][0]["tag"], "request_latency");
    assert_eq!(view["spec"]["objectives"][0]["stat"], "p95");
    assert_eq!(view["spec"]["objectives"][0]["direction"], "lower");
    assert_eq!(
        view["spec"]["objectives"][1]["tag"],
        "output_token_throughput"
    );
    assert_eq!(view["spec"]["objectives"][1]["direction"], "higher");
    assert_eq!(view["spec"]["sla_filters"][0]["tag"], "request_latency");
    assert_eq!(view["spec"]["sla_filters"][0]["stat"], "p99");
    assert_eq!(view["spec"]["sla_filters"][0]["op"], "le");
    assert_eq!(view["spec"]["sla_filters"][0]["threshold"], 250.0);

    // The planner verdict the host published: the closed stop classification,
    // the planner's own reason and its iteration count, and no invented
    // winner.
    assert_eq!(view["verdict"]["stop_kind"], "converged");
    assert_eq!(
        view["verdict"]["convergence_reason"],
        "monotonic_precision_reached"
    );
    assert_eq!(view["verdict"]["iteration_count"], 3);
    assert_eq!(
        view["verdict"]["best_trials"]
            .as_array()
            .expect("best_trials")
            .len(),
        0
    );
    // Under TWO declared objectives (the recipe's Pareto axes) no single
    // host-observed best exists: any pick would invent a cross-objective
    // trade-off the host never declared, so the fact stays absent.
    assert!(view.get("host_observed_best").is_none(), "{view}");

    // The cooldown interval cleared at its observed end.
    assert!(view.get("cooldown_seconds").is_none(), "{view}");

    // The plan and its one cell.
    assert_eq!(view["params"][0], "concurrency");
    assert_eq!(view["order"], "repeated");
    assert_eq!(view["trials_per_cell"], 1);
    assert_eq!(view["cells"]["0"]["label"], "concurrency=8");
    assert_eq!(view["cells"]["0"]["values"]["concurrency"], "8");
    assert_eq!(view["cells"]["0"]["trials_planned"], 1);
    assert_eq!(view["cells"]["0"]["trials_completed"], 1);
    assert_eq!(view["cells"]["0"]["converged"], true);
    assert_eq!(
        view["cells"]["0"]["authoritative"]["request_latency.p99"]["value"],
        250.0
    );
    assert_eq!(
        view["cells"]["0"]["authoritative"]["request_latency.avg"]["value"],
        100.0
    );

    // The trial: admitted, executed, confirmed terminal, headline under
    // the flat `<metric>.<stat>` tags, summary not pending.
    assert_eq!(view["trials"]["trial-0-0"]["cell_index"], 0);
    assert_eq!(view["trials"]["trial-0-0"]["trial"], 0);
    assert_eq!(view["trials"]["trial-0-0"]["state"], "terminal");
    assert_eq!(view["trials"]["trial-0-0"]["outcome"], "succeeded");
    assert!(view["trials"]["trial-0-0"]["started_at_ns"].is_string());
    assert!(view["trials"]["trial-0-0"]["ended_at_ns"].is_string());
    assert_eq!(
        view["trials"]["trial-0-0"]["headline"]["request_latency.p99"],
        250.0
    );
    assert_eq!(view["trials"]["trial-0-0"]["summary_pending"], false);
    assert_eq!(view["finished"], true);

    // Every frame arrived: the bounded transport dropped nothing.
    assert_eq!(publisher.frame_drops(), SweepFrameDropCounts::default());
}

fn throughput_summary(value: f64) -> RunSummaryObservation {
    RunSummaryObservation {
        metrics: BTreeMap::from([(
            "output_token_throughput".to_owned(),
            SummaryMetricObservation {
                unit: "tok/s".to_owned(),
                stats: BTreeMap::from([(SummaryStat::Avg, value)]),
            },
        )]),
        ..RunSummaryObservation::default()
    }
}

/// Under ONE declared objective the host's own observed best is a real,
/// host-held fact: it rides the verdict as `host_observed_best` — its
/// variation values (the redacted public projection) and its objective
/// value keyed `<metric>.<stat>` — and it never fills the planner's
/// recommendation list. With no completed trial it stays absent.
#[test]
fn a_single_objective_search_publishes_the_hosts_observed_best() {
    let runtime = runtime_with_port(0);
    let mut publisher = SweepLivePublisher::start(Some(&runtime), RUN_IDENTITY)
        .expect("the sweep server binds")
        .expect("a declared api port starts the sweep server");
    publisher.declare(
        Some("model-x"),
        None,
        Some(2),
        search_spec(
            &[aiperf_core::planner_protocol::Objective {
                name: "output_token_throughput.avg".to_owned(),
                metric: "output_token_throughput".to_owned(),
                stat: ObservationStat::Avg,
                direction: aiperf_core::planner_protocol::ObjectiveDirection::Maximize,
                threshold: None,
            }],
            &[],
        ),
        &PlanDeclaration {
            params: vec!["concurrency".to_owned()],
            order: None,
            trials_per_cell: Some(1),
        },
    );
    publisher.cell(
        0,
        "concurrency=8",
        BTreeMap::from([("concurrency".to_owned(), "8".to_owned())]),
        1,
    );
    publisher.cell(
        1,
        "concurrency=16",
        BTreeMap::from([("concurrency".to_owned(), "16".to_owned())]),
        1,
    );

    // A verdict before any trial completed carries no host-observed best:
    // none is synthesized from trials that have not finished.
    publisher.verdict(Some("monotonic_precision_reached"), Some(0));
    let view = view_when(publisher.port(), publisher.id(), |view| {
        view["verdict"]["stop_kind"] == "converged"
    });
    assert!(view.get("host_observed_best").is_none(), "{view}");

    publisher.run_started("trial-0-0", 0, 0);
    publisher.trial_executing("trial-0-0");
    publisher.run_finished("trial-0-0", RunEnd::Succeeded(&throughput_summary(100.0)));
    publisher.run_started("trial-1-0", 1, 0);
    publisher.trial_executing("trial-1-0");
    publisher.run_finished("trial-1-0", RunEnd::Succeeded(&throughput_summary(300.0)));
    publisher.verdict(Some("budget_exhausted"), Some(2));
    publisher.finish(SweepPhase::Succeeded);

    let view = view_when(publisher.port(), publisher.id(), |view| {
        view["verdict"]["stop_kind"] == "budget_exhausted" && view["finished"] == true
    });
    // The host observed every trial's parameters and outcome; the best
    // observed by the declared objective is the higher-throughput cell.
    assert_eq!(view["host_observed_best"]["values"]["concurrency"], "16");
    assert_eq!(
        view["host_observed_best"]["objectives"]["output_token_throughput.avg"],
        300.0
    );
    // The planner's recommendation list stays the planner's: empty, and
    // never filled with the host's observed best.
    assert_eq!(
        view["verdict"]["best_trials"]
            .as_array()
            .expect("best_trials")
            .len(),
        0
    );
    // Every frame arrived: the bounded transport dropped nothing.
    assert_eq!(publisher.frame_drops(), SweepFrameDropCounts::default());
}

/// A failed trial is a confirmed terminal that contributes no measured
/// value: no headline, and the cell counts it apart from completions.
#[test]
fn a_failed_trial_contributes_no_headline() {
    let runtime = runtime_with_port(0);
    let mut publisher = SweepLivePublisher::start(Some(&runtime), RUN_IDENTITY)
        .expect("the sweep server binds")
        .expect("a declared api port starts the sweep server");
    publisher.declare(
        None,
        Some(1),
        Some(1),
        static_spec(Some("grid"), None, &[]),
        &PlanDeclaration {
            params: Vec::new(),
            order: Some("repeated".to_owned()),
            trials_per_cell: Some(1),
        },
    );
    publisher.cell(0, "base", BTreeMap::new(), 1);
    publisher.run_started("trial-0-0", 0, 0);
    publisher.trial_executing("trial-0-0");
    publisher.run_finished("trial-0-0", RunEnd::Failed("exit code 1".to_owned()));
    publisher.finish(end_phase(false, true));

    let view = view_when(publisher.port(), publisher.id(), |view| {
        view["finished"] == true
    });
    assert_eq!(view["meta"]["phase"], "partially_failed");
    assert_eq!(view["trials"]["trial-0-0"]["state"], "terminal");
    assert_eq!(view["trials"]["trial-0-0"]["outcome"], "failed");
    assert_eq!(
        view["trials"]["trial-0-0"]["headline"]
            .as_object()
            .expect("headline map")
            .len(),
        0
    );
    // A failed trial will never publish a summary, so it is not pending
    // one: the view says the summary is absent rather than still coming.
    assert_eq!(view["trials"]["trial-0-0"]["summary_pending"], false);
    assert_eq!(view["cells"]["0"]["trials_failed"], 1);
    assert_eq!(view["cells"]["0"]["trials_completed"], 0);
    assert_eq!(
        view["cells"]["0"]["authoritative"]
            .as_object()
            .expect("authoritative map")
            .len(),
        0
    );
}

/// A resumed publisher replays both durable trials before computing its
/// terminal phase: the earlier failure cannot disappear behind a later
/// success. The drained terminal snapshot and the truthful results-route
/// refusal both remain readable during the listener's post-complete hold.
#[test]
fn infrastructure_shortened_replay_is_not_marked_as_convergence() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            "infrastructure_shortened_replay_is_not_marked_as_convergence"
        ),
        &[("AIPERF_API_SERVER_POST_COMPLETE_GRACE", Some("0"))],
    ) {
        return;
    }
    let runtime = runtime_with_port(0);
    let mut publisher = SweepLivePublisher::start(Some(&runtime), RUN_IDENTITY)
        .expect("the sweep server binds")
        .expect("a declared api port starts the sweep server");
    publisher.declare(
        None,
        Some(3),
        Some(6),
        static_spec(Some("grid"), None, &[]),
        &PlanDeclaration {
            params: Vec::new(),
            order: Some("independent".to_owned()),
            trials_per_cell: Some(2),
        },
    );
    publisher.replay_cell(
        0,
        "infrastructure",
        BTreeMap::new(),
        2,
        &[ProfileRunResult::succeeded(
            0,
            "run_0001",
            PathBuf::from("run_0001"),
            summary(),
        )],
        Some(AdaptiveCellEarlyStop::InfrastructureFailure),
    );
    publisher.replay_cell(
        1,
        "converged",
        BTreeMap::new(),
        2,
        &[ProfileRunResult::succeeded(
            0,
            "run_0001",
            PathBuf::from("run_0001"),
            summary(),
        )],
        Some(AdaptiveCellEarlyStop::Convergence),
    );
    publisher.replay_cell(
        2,
        "converged-on-final-trial",
        BTreeMap::new(),
        2,
        &[
            ProfileRunResult::succeeded(0, "run_0001", PathBuf::from("run_0001"), summary()),
            ProfileRunResult::succeeded(1, "run_0002", PathBuf::from("run_0002"), summary()),
        ],
        Some(AdaptiveCellEarlyStop::Convergence),
    );
    publisher.finish(SweepPhase::Succeeded);
    let view = view_when(publisher.port(), publisher.id(), |view| {
        view["finished"] == true
    });
    assert_eq!(view["cells"]["0"]["trials_planned"], 2);
    assert_eq!(view["cells"]["0"]["trials_completed"], 1);
    assert_eq!(view["cells"]["0"]["converged"], false);
    assert_eq!(view["cells"]["1"]["converged"], true);
    assert_eq!(view["cells"]["2"]["trials_completed"], 2);
    assert_eq!(view["cells"]["2"]["converged"], false);
}

/// A resumed publisher replays both durable trials before computing its
/// terminal phase: the earlier failure cannot disappear behind a later
/// success. The drained terminal snapshot and the truthful results-route
/// refusal both remain readable during the listener's post-complete hold.
#[test]
fn resumed_two_trial_failure_survives_replay_and_terminal_hold() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            "resumed_two_trial_failure_survives_replay_and_terminal_hold"
        ),
        &[("AIPERF_API_SERVER_POST_COMPLETE_GRACE", Some("1"))],
    ) {
        return;
    }
    let runtime = runtime_with_port(0);
    let mut publisher = SweepLivePublisher::start(Some(&runtime), RUN_IDENTITY)
        .expect("the sweep server binds")
        .expect("a declared api port starts the sweep server");
    publisher.declare(
        None,
        Some(1),
        Some(2),
        static_spec(Some("grid"), None, &[]),
        &PlanDeclaration {
            params: Vec::new(),
            order: Some("independent".to_owned()),
            trials_per_cell: Some(2),
        },
    );
    publisher.cell(0, "base", BTreeMap::new(), 2);
    let trials = vec![
        ProfileRunResult::failed(
            0,
            "run_0001",
            PathBuf::from("run_0001"),
            Some("exit code 1".to_owned()),
        ),
        ProfileRunResult::succeeded(1, "run_0002", PathBuf::from("run_0002"), summary()),
    ];
    for result in &trials {
        publisher.replay_trial(0, result);
    }
    let any_trial_failed = trials
        .iter()
        .any(|result| matches!(result.outcome, ProfileRunOutcome::Failed { .. }));
    publisher.finish(end_phase(false, any_trial_failed));
    let view = view_when(publisher.port(), publisher.id(), |view| {
        view["finished"] == true
    });
    assert_eq!(view["meta"]["phase"], "partially_failed");
    assert_eq!(view["trials"].as_object().expect("two trials").len(), 2);
    assert_eq!(view["cells"]["0"]["trials_failed"], 1);
    assert_eq!(view["cells"]["0"]["trials_completed"], 1);
    assert_eq!(
        view["trials"]["replayed-native-trial-00000000-run-0001"]["outcome"],
        "failed"
    );
    assert_eq!(
        view["trials"]["replayed-native-trial-00000000-run-0002"]["outcome"],
        "succeeded"
    );

    let port = publisher.port();
    let sweep_id = publisher.id().to_owned();
    let hold_started = publisher.take_hold_started();
    let shutdown = std::thread::spawn(move || drop(publisher));
    let hold_deadline_ns = hold_started
        .recv()
        .expect("the sweep accept loop entered the terminal hold");
    let held = snapshot_view(port, &sweep_id).expect("the drained terminal snapshot is held");
    assert_eq!(held["meta"]["phase"], "partially_failed");
    assert_eq!(held["trials"].as_object().expect("two trials").len(), 2);
    assert_eq!(get(port, "/api/results").0, 404);
    shutdown.join().expect("the sweep listener retired");
    assert!(aiperf_core::clock::process_anchor().now_ns() >= hold_deadline_ns);
    assert!(TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, port)).is_err());
}

/// A failed terminal delivery must not retain an unfinished projection.
fn assert_delivery_failure_closes_without_hold(mut publisher: SweepLivePublisher) {
    assert!(publisher.frame_drops().disconnected >= 1);
    assert_eq!(
        snapshot_view(publisher.port(), publisher.id()).expect("snapshot")["finished"],
        false
    );
    let port = publisher.port();
    let hold_started = publisher.take_hold_started();
    let shutdown = std::thread::spawn(move || drop(publisher));
    assert!(
        hold_started
            .recv_timeout(Duration::from_millis(250))
            .is_err(),
        "a dropped or panicked terminal entered the retention hold"
    );
    shutdown
        .join()
        .expect("failed terminal delivery closed immediately");
    assert!(TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, port)).is_err());
}

#[test]
fn disconnected_terminal_closes_without_post_complete_hold() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            "disconnected_terminal_closes_without_post_complete_hold"
        ),
        &[("AIPERF_API_SERVER_POST_COMPLETE_GRACE", Some("5"))],
    ) {
        return;
    }
    let runtime = runtime_with_port(0);
    let mut publisher = SweepLivePublisher::start(Some(&runtime), RUN_IDENTITY)
        .expect("the sweep server binds")
        .expect("a declared api port starts the sweep server");
    publisher.disconnect_sweep_ingest();
    publisher.finish(SweepPhase::Succeeded);
    assert_delivery_failure_closes_without_hold(publisher);
}

#[test]
fn panicked_terminal_drain_closes_without_post_complete_hold() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            "panicked_terminal_drain_closes_without_post_complete_hold"
        ),
        &[("AIPERF_API_SERVER_POST_COMPLETE_GRACE", Some("5"))],
    ) {
        return;
    }
    let runtime = runtime_with_port(0);
    let mut publisher = SweepLivePublisher::start(Some(&runtime), RUN_IDENTITY)
        .expect("the sweep server binds")
        .expect("a declared api port starts the sweep server");
    publisher.panic_sweep_drain();
    publisher.finish(SweepPhase::Succeeded);
    assert_delivery_failure_closes_without_hold(publisher);
}

/// The sweep/multi-run decision: a child of a sweep invocation never
/// binds the per-run surface; a single run keeps it. The sweep server
/// holds the invocation's one api port for the whole sweep, so a second
/// (per-child) bind on it is refused — the defect the suppression
/// prevents.
#[test]
fn a_sweep_invocation_has_one_listener_and_children_bind_none() {
    assert!(!child_binds_per_run_server(true));
    assert!(child_binds_per_run_server(false));

    let runtime = runtime_with_port(0);
    let publisher = SweepLivePublisher::start(Some(&runtime), RUN_IDENTITY)
        .expect("the sweep server binds")
        .expect("a declared api port starts the sweep server");
    let conflict = LiveWebServer::start("127.0.0.1", publisher.port(), run_identity("child-run"));
    assert!(
        conflict.is_err(),
        "a per-child bind on the sweep's port is refused"
    );

    // No declared api port: no sweep surface at all.
    assert!(
        SweepLivePublisher::start(None, RUN_IDENTITY)
            .expect("no runtime")
            .is_none()
    );
    assert!(
        SweepLivePublisher::start(Some(&Runtime::default()), RUN_IDENTITY)
            .expect("no api port")
            .is_none()
    );
}

/// The served sweep identity is derived from the invocation's run identity,
/// never minted: two servers started for one run identity serve the same
/// `sweep-` id in the benchmark-id shape, and another invocation's run
/// identity serves another, so a stale browser URL never resolves to a later
/// invocation's sweep.
#[test]
fn the_served_sweep_identity_derives_from_the_invocation_run_identity() {
    let start = |identity: &str| {
        SweepLivePublisher::start(Some(&runtime_with_port(0)), identity)
            .expect("the sweep server binds")
            .expect("a declared api port starts the sweep server")
    };
    let first = start(RUN_IDENTITY);
    let again = start(RUN_IDENTITY);
    let later = start("ba9876543210");
    assert_eq!(
        first.id(),
        again.id(),
        "one run identity serves one sweep id"
    );
    assert_ne!(first.id(), later.id(), "another invocation serves another");
    let hex = first
        .id()
        .strip_prefix("sweep-")
        .expect("the served id keeps its sweep- marker");
    assert_eq!(hex.len(), 12, "{}", first.id());
    assert!(
        hex.bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)),
        "{}",
        first.id()
    );
}
