// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Full hosted lifecycle regressions, inspecting published reports, not projections.

use crate::hosted::scheduled_tests::zero_delay_host;
use crate::hosted::*;
use aiperf_core::model::exchange::TextTokenizer as _;

use serde_json::{Value, json};

fn document(path: &std::path::Path) -> String {
    json!({"schemaVersion":"2.0", "randomSeed":7, "benchmark": {
        "model":"mock-model", "endpoint":{"type":"chat", "url":"http://127.0.0.1:9"},
        "tokenizer":{"name":"cl100k_base"},
        "dataset":{"type":"file","path":path,"format":"dag_jsonl","sampling":"sequential"},
        "server_metrics":{"enabled":false},
        "phases":{"type":"concurrency","concurrency":1,"sessions":1}
    }})
    .to_string()
}

fn write_turns(path: &std::path::Path, extra: Value, turns: usize) {
    let turn = json!({"messages":[{"role":"user","content":"hello"}],
        "max_tokens":1,"delay":1.0,"extra":extra});
    std::fs::write(
        path,
        json!({"session_id":"root","turns":vec![turn; turns]}).to_string(),
    )
    .unwrap();
}

fn write_snapshot(path: &std::path::Path) {
    let first = json!({"role":"user","content":"u0"});
    let second = json!({"role":"user","content":"u1"});
    std::fs::write(
        path,
        json!({
            "session_id":"root",
            "context_mode":"message_array_without_responses",
            "turns":[
                {"messages":[first.clone()],"max_tokens":1},
                {"messages":[first,second],"max_tokens":1}
            ]
        })
        .to_string(),
    )
    .unwrap();
}

fn prepared(doc: &str) -> Result<PreparedWorkload, EmbedError> {
    prepare(
        AuthoredRun {
            config: ConfigSource::Text(doc),
            overrides: RunOverrides::default(),
        },
        &HostEnvironment::default(),
    )
}

fn disclosure() -> HostDisclosure {
    HostDisclosure {
        label: "graph dispatch regression stand-in".into(),
        facts: Default::default(),
    }
}

fn evidence() -> EngineEvidence {
    EngineEvidence {
        format: "graph-dispatch-test".into(),
        body: json!({"stand_in":true}),
    }
}

#[test]
fn authored_hints_are_typed_prepare_refusals_and_never_reach_start() {
    for (extra, what) in [
        (json!({"priority":1}), "graph-hosted authored hints"),
        (
            json!({"policy_class":"gold"}),
            "graph-hosted authored hints",
        ),
        (json!({"priority":"high"}), "request hint priority"),
        (
            json!({"preferred_dp_rank":1}),
            "graph-hosted authored hints",
        ),
        (
            json!({"preferred_prefill_dp_rank":1}),
            "graph-hosted authored hints",
        ),
        (json!({"strict_priority":1}), "graph-hosted authored hints"),
        (
            json!({"kv_hints":{"source_worker":0,"source_dp_rank":0}}),
            "graph-hosted authored hints",
        ),
    ] {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("dag.jsonl");
        write_turns(&path, extra.clone(), 1);
        let mut starts = 0;
        // The continuation can only run if public prepare actually returns Ok.
        // Do not turn a start error into apparent evidence of early refusal.
        let result = prepared(&document(&path)).map(|work| {
            starts += 1;
            work.participant(disclosure()).unwrap().start(
                SimInstant::from_nanos(700),
                aiperf_results::metrics::native_report_observer_factory(),
                aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
            )
        });
        assert_eq!(starts, 0, "{extra}: prepare must refuse before start");
        let Err(EmbedError::Unsupported { what: actual, why }) = result else {
            panic!("{extra}: expected typed Unsupported from prepare");
        };
        assert_eq!(actual, what);
        assert!(!why.is_empty());
        println!(
            "RAW_PREPARE_REFUSAL {}",
            json!({"extra":extra,"what":actual,"why":why,"start_calls":starts})
        );
    }
}

#[test]
fn non_default_profile_with_raw_system_is_refused_before_rendering() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("dag.jsonl");
    let turn = json!({
        "messages":[{"role":"user","content":"hello"}],
        "raw_system":[{"type":"text","text":"vendor rules"}],
        "endpoint":"default",
        "max_tokens":1
    });
    std::fs::write(
        &path,
        json!({"session_id":"root","turns":[turn]}).to_string(),
    )
    .unwrap();
    let mut doc: Value = serde_json::from_str(&document(&path)).unwrap();
    doc["benchmark"]["replayEngine"] = json!("graph");
    let work = prepared(&doc.to_string()).unwrap();
    let mut run = work.resolved_run().run.clone();
    // Additional profiles belong to the strict resolved request contract, not
    // public Config-v2 authoring. This is the same canonical preparation input
    // live graph execution consumes.
    run.cfg.endpoint_profiles.insert(
        "secondary".into(),
        json!({
            "type":"messages",
            "urls":["http://127.0.0.1:9"],
            "streaming":false,
            "wait_for_model_timeout":0.0
        }),
    );
    let mut selected: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    selected["turns"][0]["endpoint"] = json!("secondary");
    std::fs::write(&path, selected.to_string()).unwrap();
    let corpus =
        aiperf_workloads::hosted::corpus::lower(&run, &HostEnvironment::default()).unwrap();
    let factory = aiperf_workloads::hosted::corpus::hosted_renderer_factory(
        &corpus,
        corpus.plan.prepared_tokenizer.clone().unwrap(),
        corpus.plan.tokenizer.apply_chat_template,
    )
    .unwrap();
    let result = aiperf_workloads::hosted::graph_hosted::runtime::prepare(
        &corpus.plan,
        &mut work.summary().clone(),
        factory,
    );
    // The refusal is the same whichever layer classifies it; assert the
    // message names the selector and the default profile restriction.
    let rendered = match result {
        Err(error) => format!("{error:?}"),
        Ok(_) => panic!("a Messages selector was rendered through default Chat"),
    };
    assert!(
        rendered.contains("graph endpoint profile selector"),
        "{rendered}"
    );
    assert!(rendered.contains("secondary"), "{rendered}");

    // Differential control: the same authored body under the default Chat
    // profile remains admitted; Chat's own live dialect drops raw_system.
    let mut control: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    control["turns"][0]["endpoint"] = json!("default");
    std::fs::write(&path, control.to_string()).unwrap();
    let corpus =
        aiperf_workloads::hosted::corpus::lower(&run, &HostEnvironment::default()).unwrap();
    let factory = aiperf_workloads::hosted::corpus::hosted_renderer_factory(
        &corpus,
        corpus.plan.prepared_tokenizer.clone().unwrap(),
        corpus.plan.tokenizer.apply_chat_template,
    )
    .unwrap();
    aiperf_workloads::hosted::graph_hosted::runtime::prepare(
        &corpus.plan,
        &mut work.summary().clone(),
        factory,
    )
    .expect("default profile must remain supported");
}

#[test]
fn graph_streaming_override_selects_the_matching_renderer() {
    fn submission(doc: &str) -> SubmitRequest {
        let work = prepared(doc).unwrap();
        assert_eq!(work.summary().family, WorkloadFamily::Graph);
        let mut host = work.participant(disclosure()).unwrap();
        let mut frame = host
            .start(
                SimInstant::from_nanos(0),
                aiperf_results::metrics::native_report_observer_factory(),
                aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
            )
            .unwrap();
        for _ in 0..32 {
            frame = zero_delay_host(frame, &mut host);
            if let Some(submit) = frame.submits.into_iter().next() {
                println!(
                    "graph streaming selected ids={:?} provenance={:?}",
                    submit.prompt.ids, submit.prompt.provenance
                );
                return submit;
            }
            assert!(!host.is_finished(), "graph finished without a submission");
            let wake = frame.next_wakeup.expect("unfinished graph needs a wakeup");
            frame = host
                .step(StepInput {
                    now: wake,
                    observations: &[],
                    halt: None,
                })
                .unwrap();
        }
        panic!("graph produced no submission within 32 steps");
    }

    let tokenizer = aiperf_core::tokenizers::TiktokenTokenizer::new(
        aiperf_core::tokenizers::TiktokenEncoding::Cl100kBase,
    );
    for default_streaming in [false, true] {
        for node_streaming in [false, true] {
            let root = tempfile::tempdir().unwrap();
            let path = root.path().join("dag.jsonl");
            let turn = json!({
                "messages":[{"role":"user","content":"hello"}],
                "streaming":node_streaming,
                "max_tokens":1
            });
            std::fs::write(
                &path,
                json!({"session_id":"root","turns":[turn]}).to_string(),
            )
            .unwrap();
            let mut doc: Value = serde_json::from_str(&document(&path)).unwrap();
            doc["benchmark"]["replay_engine"] = json!("graph");
            doc["benchmark"]["endpoint"] = json!({
                "type":"template",
                "url":"http://127.0.0.1:9",
                "streaming":default_streaming,
                "template":{"body":"{\"prompt\":\"stream={{ stream }}\"}"}
            });
            let request = submission(&doc.to_string());
            let rendered = tokenizer.decode(&request.prompt.ids).unwrap();
            assert_eq!(
                rendered,
                if node_streaming {
                    "stream=True"
                } else {
                    "stream=False"
                },
                "default_streaming={default_streaming} node_streaming={node_streaming}"
            );
        }
    }
}

#[test]
fn dispatch_errors_fail_and_publish_an_aborted_stamp() {
    // One turn exercises the flat fast path; two turns exercise the general DAG.
    for (turns, extra, expected) in [
        (1, json!({"priority":"high"}), "request hint priority"),
        (2, json!({"priority":"high"}), "request hint priority"),
        (1, json!({"priority":1}), "graph-hosted authored hints"),
        (
            1,
            json!({"policy_class":"gold"}),
            "graph-hosted authored hints",
        ),
    ] {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("dag.jsonl");
        write_turns(&path, json!({}), turns);
        let doc = document(&path);
        let work = prepared(&doc).unwrap();
        let mut summary = work.summary().clone();
        let env = HostEnvironment::default();
        let clean =
            aiperf_workloads::hosted::corpus::lower(&work.resolved_run().run, &env).unwrap();
        let renderer_factory = aiperf_workloads::hosted::corpus::hosted_renderer_factory(
            &clean,
            clean.plan.prepared_tokenizer.clone().unwrap(),
            clean.plan.tokenizer.apply_chat_template,
        )
        .unwrap();
        let graph = aiperf_workloads::hosted::graph_hosted::runtime::prepare(
            &clean.plan,
            &mut summary,
            renderer_factory,
        )
        .unwrap();

        drop(clean);

        // Deliberately inject a refused body AFTER the successful preparation.
        // Production retains one immutable plan and never takes this bypass. It
        // keeps dispatch-error and emission-invariant regressions live even after
        // early validation makes these hints unreachable through public prepare.
        write_turns(&path, extra.clone(), turns);
        let faulty = crate::hosted::corpus::lower(&work.resolved_run().run, &env).unwrap();
        let mut host = work.participant(disclosure()).unwrap();
        host.replace_body(
            aiperf_workloads::hosted::graph_hosted::runtime::factory(faulty.plan, graph)
                .unwrap()
                .factory(),
        );

        let now = SimInstant::from_nanos(700);
        let first = host
            .start(
                now,
                aiperf_results::metrics::native_report_observer_factory(),
                aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
            )
            .unwrap();
        assert!(first.submits.is_empty());
        let mut wake = first.next_wakeup.expect("authored delay must park start");
        let mut failure = None;
        for _ in 0..32 {
            match host.step(StepInput {
                now: wake,
                observations: &[],
                halt: None,
            }) {
                Err(error) => {
                    failure = Some(error);
                    break;
                }
                Ok(frame) => {
                    assert!(
                        frame.submits.is_empty(),
                        "refused request may not be submitted"
                    );
                    if host.is_finished() {
                        break;
                    }
                    wake = frame
                        .next_wakeup
                        .expect("unfinished graph must have a wakeup");
                }
            }
        }
        assert!(
            matches!(failure, Some(EmbedError::Execution(_))),
            "dispatch error must fail the run"
        );
        assert!(
            !host.is_finished(),
            "poisoned execution is never a healthy finish"
        );
        assert_eq!(
            host.reactor()
                .unwrap()
                .executor
                .state
                .borrow()
                .records
                .len(),
            0
        );
        let Err(failed) = host.finish(LedgerDigestBuilder::new().finish(), evidence()) else {
            panic!("zero-submission dispatch failure must not report Ok");
        };
        let published = root.path().join("published");
        failed.report.write_artifacts(&published).unwrap();
        assert!(!published.join("report.json").exists());
        let raw: Value =
            serde_json::from_slice(&std::fs::read(published.join("failed-report.json")).unwrap())
                .unwrap();
        println!("RAW_DISPATCH_REPORT turns={turns} extra={extra} {raw}");
        assert_eq!(raw["verdict"], "failed");
        assert_eq!(raw["stamp"]["aborted"], true);
        assert_eq!(raw["stamp"]["reconciliation"], "not completed");
        assert_eq!(raw["stamp"]["refused_conditions"], json!([]));
        assert!(raw["reason"].as_str().unwrap().contains(expected));
        // FailedReport intentionally publishes no benchmark ledger or metrics.
        assert!(raw.get("ledger").is_none());
        assert!(raw.get("simulation").is_none());
        let text = std::fs::read_to_string(published.join("failed-report.txt")).unwrap();
        assert!(text.contains("Aborted: true"));
        assert!(text.contains(expected));
    }
}

#[test]
fn default_delay_cancellation_settles_before_engine_without_failing_the_graph() {
    for turns in [1, 2] {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("dag.jsonl");
        write_turns(&path, json!({}), turns);
        let mut doc: Value = serde_json::from_str(&document(&path)).unwrap();
        // Omitted delay defaults to zero after body send. The explicit host
        // acknowledges this client-only attempt before engine arrival.
        doc["benchmark"]["phases"]["cancellation"] = json!({"rate":100.0});
        let mut host = prepared(&doc.to_string())
            .unwrap()
            .participant(disclosure())
            .unwrap();
        let mut frame = host
            .start(
                SimInstant::from_nanos(700),
                aiperf_results::metrics::native_report_observer_factory(),
                aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
            )
            .unwrap();
        for _ in 0..32 {
            frame = zero_delay_host(frame, &mut host);
            assert!(
                frame.submits.is_empty(),
                "post-send zero-deadline requests never reach the engine"
            );
            assert!(
                frame.cancels.is_empty(),
                "no engine obligation needs cancellation"
            );
            if host.is_finished() {
                break;
            }
            frame = host
                .step(StepInput {
                    now: frame
                        .next_wakeup
                        .expect("unfinished graph must have a wakeup"),
                    observations: &[],
                    halt: None,
                })
                .unwrap_or_else(|error| panic!("legitimate withdrawal failed: {error:?}"));
        }
        assert!(host.is_finished());
        let report = host
            .finish(LedgerDigestBuilder::new().finish(), evidence())
            .unwrap_or_else(|failed| panic!("{:?}", failed.cause));
        let published = root.path().join("published");
        report.write_artifacts(&published).unwrap();
        let raw: Value =
            serde_json::from_slice(&std::fs::read(published.join("report.json")).unwrap()).unwrap();
        println!("RAW_CLIENT_CANCELLATION_REPORT turns={turns} {raw}");
        assert_eq!(raw["verdict"], "Ok");
        assert_eq!(raw["ledger"]["withdrawn"], 0);
        assert_eq!(raw["ledger"]["client_only"], turns);
        assert_eq!(raw["ledger"]["by_status"], json!([0, 0, 0, 0]));
        assert_eq!(raw["stamp"]["aborted"], false);
        assert_eq!(raw["stamp"]["reconciliation"], "matched");
        assert_eq!(raw["simulation"]["phases"][0]["request_errors"], turns);
        assert!(
            raw["records"]
                .as_array()
                .unwrap()
                .iter()
                .all(|record| record["outcome"] == "Canceled"
                    && record["simulation_timing"]["request_sent_at_ns"].is_number()
                    && record["simulation_timing"]["engine_arrived_at_ns"].is_null()
                    && record["metrics"]["error_details"]["code"] == 499)
        );
        assert!(!published.join("failed-report.json").exists());
    }
}

#[test]
fn valid_zero_submission_host_cutoff_is_truncated_not_failed() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("dag.jsonl");
    write_turns(
        &path,
        json!({"priority":0,"strict_priority":0,"policy_class":null}),
        1,
    );
    let mut host = prepared(&document(&path))
        .unwrap()
        .participant(disclosure())
        .unwrap();
    let now = SimInstant::from_nanos(700);
    assert!(
        host.start(
            now,
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap()
        .submits
        .is_empty()
    );
    let stopped = host
        .step(StepInput {
            now,
            observations: &[],
            halt: Some(HaltCause::VirtualTimeLimit { limit: now }),
        })
        .unwrap();
    assert!(stopped.submits.is_empty());
    assert!(host.is_finished());
    let report = host
        .finish(LedgerDigestBuilder::new().finish(), evidence())
        .unwrap_or_else(|failed| panic!("{:?}", failed.cause));
    let published = root.path().join("published");
    report.write_artifacts(&published).unwrap();
    let raw: Value =
        serde_json::from_slice(&std::fs::read(published.join("report.json")).unwrap()).unwrap();
    println!("RAW_EMPTY_CUTOFF_REPORT {raw}");
    assert_eq!(raw["ledger"]["submitted"], 0);
    assert_eq!(raw["verdict"], "Truncated");
    assert_eq!(raw["stamp"]["truncated"], true);
    assert_eq!(raw["stamp"]["aborted"], false);
    assert_eq!(raw["stamp"]["reconciliation"], "matched");
    assert_eq!(raw["stamp"]["refused_conditions"], json!([]));
    assert!(!published.join("failed-report.json").exists());
}

#[test]
fn graph_session_positions_restart_for_each_session_in_flat_and_multinode_drives() {
    for turns in [1, 2] {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("dag.jsonl");
        write_turns(&path, json!({}), turns);
        let first: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let mut second = first.clone();
        second["session_id"] = json!("other-root");
        // Two authored roots avoid relying on the source's wrap policy.
        std::fs::write(&path, format!("{first}\n{second}\n")).unwrap();
        let mut doc: Value = serde_json::from_str(&document(&path)).unwrap();
        doc["benchmark"]["phases"]["sessions"] = json!(2);
        doc["benchmark"]["phases"]["concurrency"] = json!(2);
        let mut host = prepared(&doc.to_string())
            .unwrap()
            .participant(disclosure())
            .unwrap();
        let mut now = SimInstant::from_nanos(700);
        let mut frame = host
            .start(
                now,
                aiperf_results::metrics::native_report_observer_factory(),
                aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
            )
            .unwrap();
        let mut sessions = std::collections::BTreeMap::<String, Vec<u32>>::new();
        let mut ledger = LedgerDigestBuilder::new();
        for _ in 0..256 {
            frame = zero_delay_host(frame, &mut host);
            assert!(frame.cancels.is_empty());
            let facts: Vec<_> = frame
                .submits
                .into_iter()
                .map(|request| {
                    let session = request.session.as_ref().unwrap();
                    sessions
                        .entry(session.key.as_str().into())
                        .or_default()
                        .push(session.position);
                    ledger
                        .record(request.id, TerminalStatus::Completed, now, 0)
                        .unwrap();
                    Observation::Terminal {
                        id: request.id,
                        at: now,
                        status: TerminalStatus::Completed,
                        echo: TerminalEcho {
                            arrival: now,
                            input_tokens: request.prompt.ids.len() as u32,
                        },
                        usage: Usage::default(),
                        cause: None,
                    }
                })
                .collect();
            if host.is_finished() {
                break;
            }
            if facts.is_empty() {
                now = frame
                    .next_wakeup
                    .expect("unfinished graph needs a wakeup or submission");
            }
            frame = host
                .step(StepInput {
                    now,
                    observations: &facts,
                    halt: None,
                })
                .unwrap();
        }
        assert!(host.is_finished());
        assert_eq!(
            sessions.len(),
            2,
            "two independent graph sessions must be observed"
        );
        for positions in sessions.values() {
            assert_eq!(positions, &(0..turns as u32).collect::<Vec<_>>());
        }
        let report = host
            .finish(ledger.finish(), evidence())
            .unwrap_or_else(|failed| panic!("{:?}", failed.cause));
        let published = root.path().join("published");
        report.write_artifacts(&published).unwrap();
        let raw: Value =
            serde_json::from_slice(&std::fs::read(published.join("report.json")).unwrap()).unwrap();
        assert_eq!(raw["ledger"]["submitted"], turns * 2);
        assert_eq!(
            raw["simulation"]["phases"][0]["completion_reason"],
            "Completed"
        );
        assert_eq!(raw["stamp"]["reconciliation"], "matched");
    }
}

struct DiscardEvents;

impl aiperf_workloads::graph::events::GraphExecutionEventSink for DiscardEvents {
    fn emit(
        &self,
        _event: aiperf_workloads::graph::events::GraphExecutionEvent,
    ) -> Result<(), aiperf_workloads::graph::errors::TraceError> {
        Ok(())
    }
}

/// Draw `count` cancellation decisions from the chain link at `index`.
fn cancellation_draws(
    policies: &[std::rc::Rc<dyn aiperf_workloads::graph::policy::NodeDispatchPolicy>],
    index: usize,
    count: usize,
) -> Vec<Option<i64>> {
    let info = aiperf_workloads::graph::policy::NodeDispatchInfo {
        trace_id: "trace".into(),
        node_id: "node".into(),
        max_tokens: None,
        is_dag_child: false,
    };
    let draws = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
    let sink = draws.clone();
    let policy = policies[index].clone();
    aiperf_core::clock::drive_local(Box::pin(async move {
        for _ in 0..count {
            let permit = policy.admit(&info).await.unwrap();
            sink.borrow_mut().push(permit.options().cancel_after_ns);
        }
    }));
    draws.take()
}

#[test]
fn node_policy_chain_built_once_for_both_drivers() {
    use aiperf_core::rng::{RngRoot, namespace};
    use aiperf_workloads::graph::policy::{
        DagChildStopConfig, DagChildTruncationLedger, GraphCancellationConfig, GraphRequestBudget,
        NodePolicyLink,
    };
    use aiperf_workloads::timing::{Phase, RunState, StopChecker, StopConfig};
    use std::{rc::Rc, sync::Arc};

    let stop = || DagChildStopConfig {
        checker: Arc::new(StopChecker::new(&StopConfig::default())),
        run_state: RunState::default().into_shared(),
        truncations: DagChildTruncationLedger::default(),
        request_budget: Some(GraphRequestBudget::new(8)),
    };
    let cancellation = |rng_root| GraphCancellationConfig {
        rate: 50.0,
        delay_seconds: 0.25,
        rng_root,
        phase: Phase::Profiling,
    };
    let clock: Rc<dyn aiperf_core::clock::Clock> = Rc::new(aiperf_core::clock::SimClock::new());
    let events: Arc<dyn aiperf_workloads::graph::events::GraphExecutionEventSink> =
        Arc::new(DiscardEvents);
    let phase_root = RngRoot::new(Some(7));
    let worker_id = 3;
    let worker_root =
        phase_root.derive_indexed_root(namespace::GRAPH_NODE_CANCELLATION_WORKER, worker_id as u64);
    let expected = |rng_root, has_issue_observer| {
        vec![
            NodePolicyLink::PrefillSlots { limit: 2 },
            NodePolicyLink::Cancellation {
                rate: 50.0,
                delay_seconds: 0.25,
                rng_root,
                phase: Phase::Profiling,
            },
            NodePolicyLink::StopCondition {
                has_request_budget: true,
                has_issue_observer,
            },
        ]
    };

    // Both drivers return a `NodePolicyChain`, which only the shared
    // constructor can build. The live driver derives its per-worker root and
    // installs the issue emitter; handed that same derived root, the hosted
    // driver builds the same links apart from the emitter it never installs.
    let live = aiperf_engine::graph::execution::worker_node_policy_chain(
        Some(2),
        Some(cancellation(phase_root)),
        Some(stop()),
        &events,
        worker_id,
        clock.clone(),
    )
    .unwrap();
    let hosted = aiperf_workloads::hosted::graph_hosted::runtime::hosted_node_policy_chain(
        Some(2),
        Some(cancellation(worker_root)),
        Some(stop()),
        clock.clone(),
    )
    .unwrap();
    assert_eq!(live.links(), expected(worker_root, true));
    assert_eq!(hosted.links(), expected(worker_root, false));
    let (live_policies, live_prefill) = live.into_parts();
    let (hosted_policies, hosted_prefill) = hosted.into_parts();
    assert_eq!(live_policies.len(), hosted_policies.len());
    assert!(live_prefill.is_some() && hosted_prefill.is_some());
    // Identical roots give identical cancellation draws, and those draws are
    // the bare timing policy's stream over that root.
    let live_draws = cancellation_draws(&live_policies, 1, 64);
    assert_eq!(live_draws, cancellation_draws(&hosted_policies, 1, 64));
    let mut reference =
        aiperf_workloads::timing::BernoulliFixedDelay::new(Some(50.0), 0.25, worker_root).unwrap();
    let reference_draws: Vec<_> = (0..64)
        .map(|_| {
            aiperf_workloads::timing::CancellationPolicy::next_cancel_delay_ns(
                &mut reference,
                Phase::Profiling,
            )
        })
        .collect();
    assert_eq!(live_draws, reference_draws);
    assert!(live_draws.iter().any(Option::is_some) && live_draws.iter().any(Option::is_none));

    // The hosted driver draws from the phase root it is given, underived, so
    // its existing cancellation draws and golden ledgers are unchanged.
    let hosted_phase = aiperf_workloads::hosted::graph_hosted::runtime::hosted_node_policy_chain(
        None,
        Some(cancellation(phase_root)),
        None,
        clock.clone(),
    )
    .unwrap();
    assert_eq!(
        hosted_phase.links(),
        [NodePolicyLink::Cancellation {
            rate: 50.0,
            delay_seconds: 0.25,
            rng_root: phase_root,
            phase: Phase::Profiling,
        }]
    );

    // Each driver keeps its own prefill acceptance: live refuses a zero pool,
    // hosted builds one.
    let live_zero = aiperf_engine::graph::execution::worker_node_policy_chain(
        Some(0),
        None,
        None,
        &events,
        worker_id,
        clock.clone(),
    );
    assert_eq!(
        live_zero.err().map(|error| error.to_string()),
        Some("graph prefill_concurrency must be positive".to_owned())
    );
    let hosted_zero = aiperf_workloads::hosted::graph_hosted::runtime::hosted_node_policy_chain(
        Some(0),
        None,
        None,
        clock,
    )
    .unwrap();
    assert_eq!(
        hosted_zero.links(),
        [NodePolicyLink::PrefillSlots { limit: 0 }]
    );
}

#[test]
fn snapshot_completed_reply_releases_the_next_turn() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("snapshot.jsonl");
    write_snapshot(&path);
    let mut host = prepared(&document(&path))
        .unwrap()
        .participant(disclosure())
        .unwrap();
    let now = SimInstant::from_nanos(700);
    let frame = host
        .start(
            now,
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap();
    let frame = zero_delay_host(frame, &mut host);
    let first = frame
        .submits
        .first()
        .expect("snapshot turn zero must be submitted");
    let input_tokens = first.prompt.ids.len() as u32;
    let first = first.id;
    let next = host
        .step(StepInput {
            now: frame.next_wakeup.unwrap_or(now),
            observations: &[Observation::Terminal {
                id: first,
                at: now,
                status: TerminalStatus::Completed,
                echo: TerminalEcho {
                    arrival: now,
                    input_tokens,
                },
                usage: Usage::default(),
                cause: None,
            }],
            halt: None,
        })
        .expect("a completed snapshot reply must release its successor");
    assert_eq!(next.submits.len(), 1);
}

#[test]
fn snapshot_missing_replies_fail_before_a_shortened_next_turn() {
    for status in [TerminalStatus::Failed, TerminalStatus::Canceled] {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("snapshot.jsonl");
        write_snapshot(&path);
        let mut document: Value = serde_json::from_str(&document(&path)).unwrap();
        if status == TerminalStatus::Canceled {
            document["benchmark"]["phases"]["cancellation"] = json!({"rate":100.0});
        }
        let mut host = prepared(&document.to_string())
            .unwrap()
            .participant(disclosure())
            .unwrap();
        let now = SimInstant::from_nanos(700);
        let started = host.start(
            now,
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        );
        let started = started.and_then(|frame| {
            if status == TerminalStatus::Failed {
                return Ok(zero_delay_host(frame, &mut host));
            }
            assert_eq!(frame.submits.len(), 1);
            let id = frame.submits[0].id;
            let started = host.step(StepInput {
                now,
                observations: &[Observation::TransportStarted { id, at: now }],
                halt: None,
            })?;
            assert!(started.cancels.is_empty());
            let sent = host.step(StepInput {
                now,
                observations: &[Observation::RequestSent { id, at: now }],
                halt: None,
            })?;
            assert_eq!(
                sent.cancels,
                [id],
                "configured zero deadline fires only after send"
            );
            host.step(StepInput {
                now,
                observations: &[Observation::TerminalBeforeEngine {
                    id,
                    at: now,
                    outcome: ClientOutcome::Canceled,
                }],
                halt: None,
            })
        });
        let input_tokens = started
            .as_ref()
            .ok()
            .and_then(|frame| frame.submits.first())
            .map(|first| first.prompt.ids.len() as u32)
            .unwrap_or(1);
        let first = host
            .reactor()
            .unwrap()
            .executor
            .state
            .borrow()
            .records
            .keys()
            .next()
            .copied()
            .expect("snapshot turn zero must be staged");
        let mut terminal = (status == TerminalStatus::Failed).then_some(Observation::Terminal {
            id: first,
            at: now,
            status,
            echo: TerminalEcho {
                arrival: now,
                input_tokens,
            },
            usage: Usage::default(),
            cause: None,
        });
        let mut failure = None;
        let mut frame = match started {
            Ok(frame) => Some(frame),
            Err(error) => {
                failure = Some(error);
                None
            }
        };
        if failure.is_none() {
            for _ in 0..32 {
                let current = frame.take().expect("unfinished snapshot drive");
                match host.step(StepInput {
                    now: current.next_wakeup.unwrap_or(now),
                    observations: terminal.as_slice(),
                    halt: None,
                }) {
                    Err(error) => {
                        failure = Some(error);
                        break;
                    }
                    Ok(next) => {
                        assert!(
                            next.submits.is_empty(),
                            "a shortened snapshot successor was submitted after {status:?}"
                        );
                        terminal = None;
                        if host.is_finished() {
                            break;
                        }
                        frame = Some(next);
                    }
                }
            }
        }
        let error = failure.unwrap_or_else(|| {
            panic!("{status:?}: the snapshot successor must refuse its missing reply")
        });
        let rendered = format!("{error:?}");
        assert!(
            rendered.contains("missing the live response after snapshot turn 0"),
            "{status:?}: unexpected error {rendered}"
        );
        let state = host.reactor().unwrap().executor.state.borrow();
        assert_eq!(state.records.len(), 1, "{status:?}: staged records");
        assert!(state.records.contains_key(&first), "{status:?}");
        assert!(
            state.issued_scopes.is_empty(),
            "{status:?}: only the first request was staged; its terminal closed its scope"
        );
    }
}

// This finite, supported generator profile is the deterministic compaction-abort
// profile used by the native end-to-end owner: each later turn has an aborted
// attempt followed by apply_once, with no tools or parallel branches.
const GENERATED_ABORT_PROFILE: &str = r#"schema_version = 5
seed = 42
[load]
num_sessions = 1
concurrent_sessions = 1
restart_delay_ms = { kind = "fixed", value = 0 }
[trajectory]
turns = { kind = "fixed", value = 3 }
think_time_ms = { kind = "fixed", value = 0 }
output_tokens = { kind = "fixed", value = 8 }
[tokens]
block_size = 4
system_prefix_tokens = { kind = "fixed", value = 8 }
tool_catalog_tokens = { kind = "fixed", value = 8 }
repository_tokens = { kind = "fixed", value = 8 }
session_tokens = { kind = "fixed", value = 8 }
user_tokens = { kind = "fixed", value = 8 }
tool_result_tokens = { kind = "fixed", value = 8 }
context_window_tokens = 96
[behavior]
tool_probability = 0.0
parallel_tool_probability = 0.0
subagent_probability = 0.0
swarm_probability = 0.0
completion_probability = 0.0
[compaction]
trigger_fraction = 0.5
summary_input_tokens = { kind = "fixed", value = 8 }
summary_output_tokens = { kind = "fixed", value = 8 }
retained_recent_tokens = 8
abort_probability = 1.0
retry_probability = 0.0
max_attempts = 2
abort_after_ms = { kind = "fixed", value = 10 }
"#;

fn generated_abort_case(
    competing_ms: Option<i64>,
    before_engine: bool,
    early_engine_failure: bool,
) {
    use aiperf_core::model::metrics::{RecordIngest, outcome::Outcome};
    use aiperf_workloads::graph::generated_agent::model::CompactionExpectedEffect;
    use aiperf_workloads::graph::generated_agent::{GeneratorConfig, TreePlanner};
    const MS: i64 = 1_000_000;
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("planned-abort.toml");
    std::fs::write(&path, GENERATED_ABORT_PROFILE).unwrap();
    let document = json!({"schemaVersion":"2.0","benchmark":{
        "model":"mock-model","endpoint":{"type":"chat","url":"http://127.0.0.1:9"},
        "tokenizer":{"name":"builtin"},"server_metrics":{"enabled":false},
        "artifacts":{"dir":root.path().join("unused-native-artifacts")},
        "dataset":{"type":"file","format":"generated_agent","path":path,"sampling":"sequential"},
        "phases":{"type":"source_paced","sessions":1,"concurrency":1}
    }})
    .to_string();
    let prepared = prepared(&document).expect("finite generated-agent abort profile is supported");
    assert_eq!(prepared.summary().family, WorkloadFamily::Graph);
    let planner = TreePlanner::new(
        GeneratorConfig::parse(GENERATED_ABORT_PROFILE)
            .unwrap()
            .resolve()
            .unwrap(),
    )
    .unwrap();
    let tree = planner.plan_tree(0).unwrap();
    let planned: Vec<_> = tree
        .nodes
        .iter()
        .map(|node| {
            (
                node.node_id.clone(),
                node.compaction_attempt.as_ref().is_some_and(|attempt| {
                    attempt.expected_effect == CompactionExpectedEffect::NoMutationAborted
                }),
            )
        })
        .collect();
    let aborts = planned.iter().filter(|(_, abort)| *abort).count();
    assert!(
        aborts > 0,
        "the actual generator must plan aborted attempts"
    );
    let mut corpus =
        crate::hosted::corpus::lower(&prepared.resolved_run().run, &HostEnvironment::default())
            .unwrap();
    assert_eq!(
        planner.tree_count(),
        Some(1),
        "finite session count selects the supported static generator path"
    );
    assert!(!early_engine_failure || !before_engine);
    let mut host = if let Some(delay_ms) = competing_ms {
        // generated_agent intentionally refuses authored phase cancellation.
        // Inject this earlier/tied competitor only AFTER successful supported
        // public preparation, to test the existing runtime's defense in depth
        // against the actual generated node, not a mocked abort discriminator.
        for phase in &mut corpus.plan.phases {
            phase.common_mut().cancellation =
                Some(aiperf_core::protocol::protocol_dto::CancellationSpec {
                    rate: 100.0,
                    delay: delay_ms as f64 / 1000.0,
                });
        }
        let renderer = crate::hosted::corpus::hosted_renderer_factory(
            &corpus,
            corpus.plan.prepared_tokenizer.clone().unwrap(),
            corpus.plan.tokenizer.apply_chat_template,
        )
        .unwrap();
        let graph = aiperf_workloads::hosted::graph_hosted::runtime::prepare(
            &corpus.plan,
            &mut prepared.summary().clone(),
            renderer,
        )
        .unwrap();
        let mut host = prepared.participant(disclosure()).unwrap();
        host.replace_body(
            aiperf_workloads::hosted::graph_hosted::runtime::factory(corpus.plan, graph)
                .unwrap()
                .factory(),
        );
        host
    } else {
        prepared.participant(disclosure()).unwrap()
    };
    let mut output = host
        .start(
            SimInstant::from_nanos(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap();
    let mut ledger = LedgerDigestBuilder::new();
    let mut captured = Vec::new();
    let mut now = 0;
    for (ordinal, (node, abort)) in planned.iter().enumerate() {
        assert_eq!(
            output.submits.len(),
            1,
            "linear generated plan must reach node {node}"
        );
        assert!(output.cancels.is_empty());
        let request = output.submits.remove(0);
        assert_eq!(request.session.as_ref().unwrap().position as usize, ordinal);
        assert_eq!(request.ready_at, SimInstant::from_nanos(now));
        let started = now + 2 * MS;
        let sent = now + 5 * MS;
        // The real graph phase retains its independent periodic progress
        // wakeup (PhaseConfig's default is 2s). Preserve it, rather than
        // pretending this request owns every timer in the participant.
        let inherited_wakeup = output.next_wakeup;
        let delay_ms = if *abort {
            Some(competing_ms.unwrap_or(10).min(10))
        } else {
            competing_ms
        };
        let send_deadline = delay_ms.map(|delay| SimInstant::from_nanos(sent + delay * MS));
        if let Some(deadline) = send_deadline {
            assert!(
                inherited_wakeup.is_none_or(|inherited| inherited > deadline),
                "fixture must expose the request deadline rather than mask it behind unrelated progress"
            );
        }
        let step = |host: &mut HostedWorkload, at, observations: &[Observation]| {
            host.step(StepInput {
                now: SimInstant::from_nanos(at),
                observations,
                halt: None,
            })
            .unwrap()
        };
        let start_output = step(
            &mut host,
            started,
            &[Observation::TransportStarted {
                id: request.id,
                at: SimInstant::from_nanos(started),
            }],
        );
        assert!(start_output.submits.is_empty());
        assert!(start_output.cancels.is_empty());
        assert_eq!(
            start_output.next_wakeup, inherited_wakeup,
            "transport start must preserve the phase timer without arming the request deadline"
        );
        let sent_output = step(
            &mut host,
            sent,
            &[Observation::RequestSent {
                id: request.id,
                at: SimInstant::from_nanos(sent),
            }],
        );
        assert_eq!(
            sent_output.next_wakeup,
            inherited_wakeup.into_iter().chain(send_deadline).min(),
            "send arms exactly the request deadline while retaining unrelated phase progress"
        );
        assert!(sent_output.submits.is_empty());
        assert!(sent_output.cancels.is_empty());
        let client_only = *abort && before_engine;
        if !client_only {
            let arrived = step(
                &mut host,
                sent,
                &[Observation::EngineArrived {
                    id: request.id,
                    at: SimInstant::from_nanos(sent),
                }],
            );
            assert!(arrived.submits.is_empty());
            assert!(arrived.cancels.is_empty());
        }
        let terminal_at;
        let status;
        if *abort && !early_engine_failure {
            terminal_at = sent + delay_ms.unwrap() * MS;
            let before = step(&mut host, terminal_at - 1, &[]);
            assert!(before.cancels.is_empty());
            let actions = step(&mut host, terminal_at, &[]);
            assert_eq!(
                actions.cancels,
                [request.id],
                "{node}: send+delay owns the cancellation instant"
            );
            assert!(actions.submits.is_empty());
            status = TerminalStatus::Canceled;
            output = if client_only {
                step(
                    &mut host,
                    terminal_at,
                    &[Observation::TerminalBeforeEngine {
                        id: request.id,
                        at: SimInstant::from_nanos(terminal_at),
                        outcome: ClientOutcome::Canceled,
                    }],
                )
            } else {
                ledger
                    .record(request.id, status, SimInstant::from_nanos(terminal_at), 0)
                    .unwrap();
                step(
                    &mut host,
                    terminal_at,
                    &[Observation::Terminal {
                        id: request.id,
                        at: SimInstant::from_nanos(terminal_at),
                        status,
                        echo: TerminalEcho {
                            arrival: SimInstant::from_nanos(sent),
                            input_tokens: request.prompt.ids.len() as u32,
                        },
                        usage: Default::default(),
                        cause: None,
                    }],
                )
            };
        } else {
            terminal_at = sent + MS;
            status = if *abort {
                TerminalStatus::Failed
            } else {
                TerminalStatus::Completed
            };
            let tokens = if *abort { 0 } else { request.max_output_tokens };
            let mut facts: Vec<_> = (0..tokens)
                .map(|token_id| Observation::Token {
                    id: request.id,
                    at: SimInstant::from_nanos(terminal_at),
                    token_id,
                })
                .collect();
            facts.push(Observation::Terminal {
                id: request.id,
                at: SimInstant::from_nanos(terminal_at),
                status,
                echo: TerminalEcho {
                    arrival: SimInstant::from_nanos(sent),
                    input_tokens: request.prompt.ids.len() as u32,
                },
                usage: Default::default(),
                cause: None,
            });
            ledger
                .record(
                    request.id,
                    status,
                    SimInstant::from_nanos(terminal_at),
                    tokens,
                )
                .unwrap();
            output = step(&mut host, terminal_at, &facts);
        }
        captured.push((request.id, *abort, now, started, sent, terminal_at, status));
        now = terminal_at;
    }
    assert!(output.submits.is_empty());
    assert!(
        host.is_finished(),
        "every actual generator node, including apply_once successors, must drain"
    );
    let report = host
        .finish(ledger.finish(), evidence())
        .unwrap_or_else(|failed| panic!("{:?}", failed.cause));
    assert_eq!(report.ledger().submitted as usize, planned.len());
    assert_eq!(
        report.ledger().client_only as usize,
        if before_engine { aborts } else { 0 }
    );
    assert_eq!(
        report.ledger().engine_arrived as usize,
        planned.len() - if before_engine { aborts } else { 0 }
    );
    assert_eq!(
        report.ledger().by_status,
        [
            (planned.len() - aborts) as u64,
            0,
            if !before_engine && !early_engine_failure {
                aborts as u64
            } else {
                0
            },
            if early_engine_failure {
                aborts as u64
            } else {
                0
            },
        ],
        "native classification must not rewrite independent physical engine status"
    );
    let planned_won = !early_engine_failure && competing_ms.is_none_or(|delay| delay >= 10);
    let phase = &report.simulation().unwrap().phases[0];
    assert_eq!(phase.completion_reason.as_deref(), Some("Completed"));
    assert_eq!(
        phase.request_errors as usize,
        if planned_won { 0 } else { aborts }
    );
    let published = root.path().join("published");
    report.write_artifacts(&published).unwrap();
    let raw: Value =
        serde_json::from_slice(&std::fs::read(published.join("report.json")).unwrap()).unwrap();
    let rows = raw["records"].as_array().unwrap();
    assert_eq!(rows.len(), planned.len());
    for (id, abort, ready, started, sent, terminal, status) in &captured {
        let id = json!(id.as_uuid_bytes());
        let row = rows.iter().find(|row| row["id"] == id).unwrap();
        let record: RecordIngest = serde_json::from_value(row["metrics"].clone()).unwrap();
        assert_eq!(record.start_ns, *started);
        assert_eq!(row["simulation_timing"]["ready_at_ns"], *ready);
        assert_eq!(row["simulation_timing"]["request_sent_at_ns"], *sent);
        assert_eq!(row["simulation_timing"]["settled_at_ns"], *terminal);
        if *abort {
            assert_eq!(
                row["settlement_source"],
                if before_engine {
                    "client_only"
                } else {
                    "engine"
                }
            );
            assert_eq!(
                row["simulation_timing"]["engine_arrived_at_ns"].is_null(),
                before_engine
            );
            if planned_won {
                assert_eq!(Outcome::of_record(&record), Outcome::Canceled);
                assert!(record.canceled && !record.errored, "{row}");
                assert!(
                    record.error_details.is_none(),
                    "the plan's expected abort is not Failed/499: {row}"
                );
                assert_eq!(row["normalized_outcome"], "Canceled");
            } else {
                assert_eq!(Outcome::of_record(&record), Outcome::Failed);
                assert!(record.errored && !record.canceled, "{row}");
                assert_eq!(row["normalized_outcome"], "Failed");
                if early_engine_failure {
                    assert_ne!(record.error_details.as_ref().unwrap().code, Some(499));
                    assert_eq!(record.cancellation_observed_ns, None);
                } else {
                    assert_eq!(record.error_details.as_ref().unwrap().code, Some(499));
                }
            }
            if !early_engine_failure {
                assert_eq!(record.cancellation_observed_ns, Some(*terminal));
                assert_eq!(*status, TerminalStatus::Canceled);
            }
        } else {
            assert_eq!(
                Outcome::of_record(&record),
                Outcome::Complete,
                "ordinary/apply_once successor must complete: {row}"
            );
        }
    }
}

#[test]
fn generated_planned_abort_remains_canceled_after_send_in_engine_and_client_only_settlements() {
    for before_engine in [false, true] {
        generated_abort_case(None, before_engine, false);
    }
}

#[test]
fn generated_planned_abort_wins_a_tied_configured_deadline() {
    for before_engine in [false, true] {
        generated_abort_case(Some(10), before_engine, false);
    }
}

#[test]
fn generated_abort_with_an_earlier_configured_deadline_remains_failed_499() {
    for before_engine in [false, true] {
        generated_abort_case(Some(5), before_engine, false);
    }
}

#[test]
fn generated_abort_intent_does_not_reclassify_an_earlier_engine_failure() {
    generated_abort_case(None, false, true);
}
