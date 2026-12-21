// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for the parent module.

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use std::io::Write;
use std::sync::Arc;

use crate::dataset::loaders::format_resolution::is_authored_graph_format;
use crate::graph::tools::ResolvedTraceEnvironment;
use aiperf_core::config::model::BenchmarkRun;
use aiperf_core::config::model::dataset::Dataset;
use aiperf_core::segment_store::program::PromptItem;
use aiperf_core::tokenizers::TiktokenTokenizer;
use async_trait::async_trait;
use flate2::{Compression, write::GzEncoder};
use serde_json::json;
use {
    aiperf_core::model::graph::model::GraphRecord,
    aiperf_core::model::graph::model::GraphTracePlan,
    aiperf_core::model::graph::model::GraphTraceProgram, aiperf_core::model::graph::model::LlmNode,
};
use {
    aiperf_core::segment_store::segment::ContentMetadata,
    aiperf_core::segment_store::segment::SegmentStore,
};

use super::*;

#[test]
fn dag_conversion_preserves_both_parent_resolution_fields() {
    let digest = "a".repeat(64);
    let spec: crate::input::dataset_input::FileDatasetSpec = serde_json::from_value(json!({
        "path": "https://example.com/trace.jsonl",
        "format": "dag_jsonl",
        "resolved_version": "unversioned",
        "resolved_sha256": digest,
    }))
    .unwrap();
    let input = DagJsonlFileInput::from(spec);
    assert_eq!(input.resolved_version.as_deref(), Some("unversioned"));
    assert_eq!(input.resolved_sha256.as_deref(), Some(digest.as_str()));
}

fn prompt_messages<'a>(
    graph: &GraphRecord,
    node: &LlmNode,
    store: &'a dyn SegmentStore,
) -> Vec<(&'a [u8], &'a [u32])> {
    let mut current = Some(node.program);
    let mut chain = Vec::new();
    while let Some(id) = current {
        chain.push(id);
        current = graph.programs.node(id).unwrap().prefix;
    }
    chain
        .into_iter()
        .rev()
        .flat_map(|id| {
            graph
                .programs
                .own_items(id)
                .unwrap()
                .iter()
                .map(|item| match item {
                    PromptItem::Seg(view) => {
                        let token_ids = store
                            .handles()
                            .find_map(|handle| {
                                let node = store.node(handle)?;
                                match node.metadata {
                                    ContentMetadata::Message { token_ids, .. }
                                        if node.bytes == Some(*view) =>
                                    {
                                        Some(token_ids)
                                    }
                                    _ => None,
                                }
                            })
                            .expect("fixture view must retain authoritative message metadata");
                        (store.bytes(*view).unwrap(), token_ids)
                    }
                    _ => panic!("fixture must contain only static message views"),
                })
        })
        .collect()
}

#[test]
fn recorded_agent_warmup_program_preserves_overlay_views_and_pass_order() {
    let mut base = LayeredSegmentBuilder::new();
    let workspace = base.intern_raw(b"workspace").unwrap();
    let base = Arc::new(base.freeze().unwrap());
    let workspace_view = base.view(workspace).unwrap();
    let mut store = LayeredSegmentBuilder::over(base).unwrap();
    let prompt = WarmupPrompt::build(&TiktokenTokenizer::builtin()).unwrap();
    let handle = prompt.intern(&mut store).unwrap();
    let plan = eval_replay_warmup_plan("replay", 2, true, &prompt, handle, &mut store).unwrap();
    let store = store.freeze().unwrap();
    plan.graph.programs.validate(&store).unwrap();
    assert_eq!(store.view(workspace).unwrap(), workspace_view);
    assert_eq!(store.bytes(workspace_view).unwrap(), b"workspace");
    assert_eq!(plan.trace.id, "replay::warmup");
    let first = plan.graph.nodes["warmup_llm"].as_llm().unwrap();
    let second = plan.graph.nodes["warmup_llm_1"].as_llm().unwrap();
    assert_eq!(first.program, second.program);
    assert_eq!(first.max_tokens, Some(1));
    assert!(first.streaming);
    for node in [first, second] {
        let messages = prompt_messages(&plan.graph, node, &store);
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].0, br#"{"role":"user","content":"ping"}"#);
        assert!(!messages[0].1.is_empty());
    }
    let edges: Vec<_> = plan
        .graph
        .edges
        .iter()
        .map(|edge| (edge.source.as_str(), edge.target.as_str()))
        .collect();
    assert_eq!(
        edges,
        [
            (
                aiperf_core::model::graph::model::START_NODE_ID,
                "warmup_llm"
            ),
            ("warmup_llm", "warmup_llm_1"),
            (
                "warmup_llm_1",
                aiperf_core::model::graph::model::END_NODE_ID
            ),
        ]
    );
}

fn raw(value: Value) -> Box<RawValue> {
    serde_json::value::to_raw_value(&value).unwrap()
}

#[test]
fn eval_run_arm_refuses_a_binding_whose_plan_hash_diverges() {
    // The runtime re-hashes plan.json at prepare: a binding minted
    // against other bytes (a post-bind swap, or hand-authored) must be
    // refused before any trial read — the runtime cannot trust the
    // binding's provenance claims without re-verifying them.
    let dir = tempfile::tempdir().expect("temporary run dir");
    std::fs::write(
        dir.path().join("plan.json"),
        br#"{"schema":"aiperf.eval/1"}"#,
    )
    .expect("write plan");
    let binding = json!({
        "schema": "aiperf.eval.replay-binding/1",
        "plan_digest": "1".repeat(64),
        "plan_sha256": "0".repeat(64),
        "hardware": "test",
        "cache_isolation": "fresh",
        "trials": [{
            "trial": "default/t/rep-0/trial-0",
            "trial_dir": "trial-0",
            "trajectory_sha256": "2".repeat(64),
            "recorded_image": format!("img@sha256:{}", "a".repeat(64)),
            "executed_image": format!("img@sha256:{}", "a".repeat(64)),
            "environment": {},
        }],
    });
    let input: RecordedAgentDatasetInput = decode_graph_input(&raw(json!({
        "type": "file",
        "format": "agent_recording",
        "path": dir.path(),
        "graph": {"source_format": "eval_run", "eval_run": binding,
            "execute_tools": false, "resume": false,
            "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0,
            "emit_warmup": false},
    })))
    .expect("dataset decodes");
    let error = input
        .prepare(
            "agent_recording",
            "chat",
            &TiktokenTokenizer::builtin(),
            None,
            GraphInputExecutionPolicy {
                recorded_agent_default: false,
                ..GraphInputExecutionPolicy::default()
            },
        )
        .expect_err("a binding whose plan hash diverges is refused");
    assert!(
        format!("{error:#}").contains("diverges from the replay binding"),
        "unexpected error: {error:#}"
    );
}

#[test]
fn hash_bounded_file_refuses_an_oversized_read() {
    let dir = tempfile::tempdir().expect("temporary dir");
    let path = dir.path().join("big.bin");
    std::fs::write(&path, vec![0_u8; 1024]).expect("write big file");
    let error = hash_bounded_file(&path, 16).expect_err("oversized read is refused");
    assert!(
        format!("{error:#}").contains("integrity read bound"),
        "unexpected error: {error:#}"
    );
}

#[test]
fn cache_isolation_policy_maps_to_the_wire_transform() {
    use aiperf_core::config::model::dataset::EvalReplayCacheIsolation;
    // Absent keeps recorded content byte-verbatim; `fresh` applies the
    // first-message-prefix transform; `off` explicitly disables.
    assert_eq!(
        recorded_agent_cache_bust_target(None).unwrap(),
        CacheBustTarget::None
    );
    assert_eq!(
        recorded_agent_cache_bust_target(Some(EvalReplayCacheIsolation::Off)).unwrap(),
        CacheBustTarget::None
    );
    assert_eq!(
        recorded_agent_cache_bust_target(Some(EvalReplayCacheIsolation::Fresh)).unwrap(),
        CacheBustTarget::FirstTurnPrefix
    );
    // `warm` reuses a recorded namespace these sources do not carry: it
    // refuses rather than silently degrading to `fresh`.
    let error = recorded_agent_cache_bust_target(Some(EvalReplayCacheIsolation::Warm))
        .expect_err("warm is refused without a recorded namespace");
    assert!(
        error.to_string().contains("records no cache namespace"),
        "unexpected refusal: {error:#}"
    );
    // The provenance label records the applied transform identity.
    assert_eq!(
        CacheBustTarget::FirstTurnPrefix.replay_cache_isolation_mode(),
        "first_message_prefix"
    );
    assert_eq!(CacheBustTarget::None.replay_cache_isolation_mode(), "off");
}

#[test]
fn auto_source_format_routes_atif_json_and_preserves_strict_json() {
    let dataset = |path: &Path| {
        json!({
            "type": "file",
            "format": "agent_recording",
            "path": path.to_string_lossy().into_owned(),
            "graph": {"source_format": "auto",
                "execute_tools": false, "resume": false,
                "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0,
                "emit_warmup": false},
        })
    };
    let document: Value = serde_json::from_slice(
        &std::fs::read(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/input/fixtures/recorded_agent_session_import/atif/v1.8-tools.json"),
        )
        .expect("read ATIF fixture"),
    )
    .expect("decode ATIF fixture");
    let temporary = tempfile::tempdir().expect("temporary Auto ATIF sources");
    for (name, bytes) in [
        ("compact.json", serde_json::to_vec(&document).unwrap()),
        ("pretty.json", serde_json::to_vec_pretty(&document).unwrap()),
    ] {
        let path = temporary.path().join(name);
        std::fs::write(&path, bytes).expect("write Auto ATIF source");
        let dataset = dataset(&path);
        let input: RecordedAgentDatasetInput =
            decode_graph_input(&raw(dataset.clone())).expect("dataset decodes");
        assert!(
            input
                .imported_selection_request()
                .expect("selection request resolves")
                .is_some(),
            "auto did not route {name} into imported discovery"
        );
        assert!(
            selected_imported_agent_request(&dataset)
                .expect("controller selection resolves")
                .is_some(),
            "controller did not route {name} into imported acquisition"
        );
    }

    // A strict Mini-SWE JSON/manifest stays with strict resolution rather
    // than being captured by the imported ATIF route.
    let manifest = temporary.path().join("manifest.json");
    std::fs::write(
        &manifest,
        br#"{"format":"mini-swe-agent-recording","trajectory":{"messages":[]}}"#,
    )
    .expect("write strict JSON source");
    let dataset = dataset(&manifest);
    let input: RecordedAgentDatasetInput =
        decode_graph_input(&raw(dataset.clone())).expect("dataset decodes");
    assert!(
        input
            .imported_selection_request()
            .expect("selection request resolves")
            .is_none()
    );
    assert!(
        selected_imported_agent_request(&dataset)
            .expect("controller selection resolves")
            .is_none()
    );

    // A `.jsonl` session stream under auto is still imported.
    let input: RecordedAgentDatasetInput = decode_graph_input(&raw(json!({
        "type": "file",
        "format": "agent_recording",
        "path": "session.jsonl",
        "graph": {"source_format": "auto",
            "execute_tools": false, "resume": false,
            "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0,
            "emit_warmup": false},
    })))
    .expect("dataset decodes");
    assert!(
        input
            .imported_selection_request()
            .expect("selection request resolves")
            .is_some(),
        "auto still routes a rootless .jsonl into imported discovery"
    );
}

#[test]
fn auto_atif_pin_preserves_custody_after_the_authored_source_changes() {
    for graph in [
        Some(json!({"source_format": "auto",
            "execute_tools": false, "resume": false,
            "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0,
            "emit_warmup": false})),
        None,
    ] {
        let temporary = tempfile::tempdir().expect("temporary Auto ATIF source");
        let source = temporary.path().join("session.json");
        std::fs::copy(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/input/fixtures/recorded_agent_session_import/atif/v1.8-tools.json"),
            &source,
        )
        .expect("copy Auto ATIF source");
        let mut document = json!({
            "type": "file",
            "format": "agent_recording",
            "path": source.to_string_lossy().into_owned(),
            "sampling": "sequential",
            "options": {},
        });
        if let Some(graph) = graph {
            document["graph"] = graph;
        }
        let mut dataset: aiperf_core::config::model::dataset::Dataset =
            serde_json::from_value(document).expect("decode typed Auto ATIF dataset");
        assert!(
            pin_dataset_auto_atif_source_format(&mut dataset).expect("pin Auto ATIF"),
            "the controller's content-detected selection must be pinned"
        );
        std::fs::write(&source, br#"{"kind":"replacement"}"#).expect("replace authored source");
        std::fs::remove_file(&source).expect("remove authored source");
        assert!(
            selected_dataset_imported_agent_request(&dataset)
                .expect("pinned worker selection resolves without the authored path")
                .is_some(),
            "the worker must retain controller-custodied import selection"
        );
    }
}

#[test]
fn recorded_agent_assignment_plan_skips_non_agent_dataset_before_strict_decode() {
    let dataset = json!({
        "type": "file",
        "format": "dag_jsonl",
        "path": "/not-read.jsonl",
        "dag_jsonl_options": {"projected_only": true}
    });

    assert!(
        prepare_recorded_agent_worker_group_assignment_plan(
            &dataset,
            &[],
            "chat",
            None,
            GraphInputExecutionPolicy::default(),
        )
        .expect("non-agent datasets must skip recorded-agent decoding")
        .is_none()
    );
}

#[test]
fn assignment_plan_identity_matches_worker_group_terminal_fold() {
    let plan = RecordedAgentWorkerGroupAssignmentPlan {
        template_trace_ids: vec!["distributed-import-0".into()],
        task_templates: BTreeMap::from([(
            "distributed-import-0".into(),
            crate::graph::replay::ReplayTaskFacts {
                identity: aiperf_core::model::graph::driver::ReplayTaskIdentity {
                    adapter: "fixture".into(),
                    family: "fixture".into(),
                    task_id: "source-task".into(),
                    primary_role: None,
                },
                expected_call_count: 2,
                recorded_stop_verified: false,
            },
        )]),
        phase_index: 1,
        session_limit: 3,
    };
    let expected = plan
        .assignments(2, 3)
        .expect("valid worker group assignment");
    assert_eq!(
        plan.expected_call_count(expected.iter().next().expect("one assignment"))
            .expect("assignment resolves its authored call count"),
        2
    );
    let assignment = expected.iter().next().expect("one assignment");
    let facts = plan.task_facts(assignment).expect("admitted task facts");
    assert_eq!(facts.identity.task_id, "source-task");
    assert!(!facts.recorded_stop_verified);
    let mut foreign = assignment.clone();
    foreign.template_trace_id = Some("not-admitted".into());
    assert!(plan.task_facts(&foreign).is_err());
    foreign.template_trace_id = None;
    assert!(plan.task_facts(&foreign).is_err());
    let mut shortened = plan;
    shortened.session_limit = 0;
    assert!(shortened.assignments(0, 3).unwrap().is_empty());
    assert_eq!(shortened.task_templates().len(), 1);
    let trace_id = "phase-1::distributed-import-0::instance-2".to_owned();
    let trajectory_id = format!("{trace_id}::trajectory");
    let terminal = crate::graph::supplement::TraceTerminalSupplement::new(
        "run".into(),
        trajectory_id.clone(),
        trace_id.clone(),
        0,
        "recorded_replay",
    )
    .with_planned_identity(
        crate::graph::supplement::PlannedReplayTraceInstance::from_distributed_instance(
            2,
            trajectory_id,
            trace_id,
        ),
    );

    assert!(
        crate::graph::supplement::merge_graph_worker_group_supplements(
            &expected,
            [crate::graph::supplement::GraphWorkerGroupSupplement::new(
                2,
                vec![terminal],
                std::collections::BTreeSet::new(),
            )],
        )
        .is_ok()
    );
}

#[test]
fn built_in_resolver_inventory_matches_workload_inventory() {
    let resolver = BuiltinRunnerGraphInputAdapterResolver::new();
    assert_eq!(
        resolver.supported_formats(),
        aiperf_core::config::model::workload_kind::builtin_graph_formats().to_vec()
    );
}

#[derive(Debug)]
struct CountingResolver {
    load_calls: AtomicUsize,
    endpoint_id: Mutex<Option<String>>,
}

#[tokio::test]
async fn execution_loader_refuses_a_cycle_from_a_custom_resolver() {
    let tokenizer = TiktokenTokenizer::builtin();
    let error = load_execution_graph_input(
        &graph_cycle_test_support::CyclicResolver,
        &raw(json!({"format": "custom"})),
        &GraphInputContext {
            tokenizer: &tokenizer,
            run_random_seed: None,
            load_timing: None,
        },
        "chat",
        GraphInputExecutionPolicy::default(),
        None,
    )
    .await
    .expect_err("execution boundary must reject the custom cyclic bundle");
    assert_eq!(error.to_string(), graph_cycle_test_support::CYCLE_ERROR);
}

#[derive(Debug)]
struct NonFiniteResolver;

#[async_trait(?Send)]
impl GraphInputAdapterResolver for NonFiniteResolver {
    fn validate_identity(&self, _raw: &RawValue) -> Result<()> {
        Ok(())
    }

    async fn load(
        &self,
        _raw: &RawValue,
        _context: &GraphInputContext<'_>,
    ) -> Result<PreparedRunnerGraphInput> {
        let mut graph =
            serde_json::from_value::<aiperf_core::model::graph::model::GraphRecord>(json!({
                "state": {"out": {}},
                "nodes": {"node": {"output": "out"}},
                "edges": [{"source": "START", "target": "node"}]
            }))?;
        let Some(aiperf_core::model::graph::model::ExecutableGraphNode::Llm(node)) =
            Arc::make_mut(&mut graph.nodes).get_mut("node")
        else {
            panic!("non-finite fixture has an LLM node")
        };
        node.min_start_delay_us = Some(f64::NAN);
        Ok(PreparedRunnerGraphInput {
            bundle: GraphInputBundle {
                programs: vec![GraphTraceProgram::static_graph(GraphTracePlan {
                    graph,
                    trace: aiperf_core::model::graph::model::TraceRecord {
                        id: "non-finite".into(),
                        graph_ref: None,
                        initial_state: BTreeMap::new(),
                    },
                    arrival_offset_ns: None,
                })],
                segments: Arc::new(
                    aiperf_core::segment_store::layered::LayeredSegmentStore::default(),
                ),
                metadata: aiperf_core::model::graph::input::GraphInputMetadata {
                    format: "custom".into(),
                    root_count: 1,
                    node_count: 1,
                    warning_facts: Vec::new(),
                },
                concurrent_windows: None,
            },
            remote_provenance: None,
            random_seed: None,
            default_output_tokens: 1,
            allow_dataset_wrap: false,
            t_star_window: TStarWindow::default(),
            cache_bust_target: CacheBustTarget::None,
            cache_bust_media_uuids: false,
            recorded_agent_manifest_digest: None,
            catalog: None,
            lazy_recipe: None,
            refusal_set: aiperf_core::model::graph::input::GraphRefusalSet::Unchecked,
        })
    }
}

#[tokio::test]
async fn execution_loader_refuses_non_finite_timing_from_a_custom_resolver() {
    let tokenizer = TiktokenTokenizer::builtin();
    let error = load_execution_graph_input(
        &NonFiniteResolver,
        &raw(json!({"format": "custom"})),
        &GraphInputContext {
            tokenizer: &tokenizer,
            run_random_seed: None,
            load_timing: None,
        },
        "chat",
        GraphInputExecutionPolicy::default(),
        None,
    )
    .await
    .expect_err("execution boundary must reject non-finite timing");
    assert_eq!(
        error.to_string(),
        "min_start_delay_us must be finite on node \"node\""
    );
}

#[derive(Debug)]
struct OutOfRangeResolver;

#[async_trait(?Send)]
impl GraphInputAdapterResolver for OutOfRangeResolver {
    fn validate_identity(&self, _raw: &RawValue) -> Result<()> {
        Ok(())
    }

    async fn load(
        &self,
        _raw: &RawValue,
        _context: &GraphInputContext<'_>,
    ) -> Result<PreparedRunnerGraphInput> {
        let mut graph =
            serde_json::from_value::<aiperf_core::model::graph::model::GraphRecord>(json!({
                "state": {"out": {}},
                "nodes": {"node": {"output": "out"}},
                "edges": [{"source": "START", "target": "node"}]
            }))?;
        let Some(aiperf_core::model::graph::model::ExecutableGraphNode::Llm(node)) =
            Arc::make_mut(&mut graph.nodes).get_mut("node")
        else {
            panic!("out-of-range fixture has an LLM node")
        };
        // Finite, non-negative, and outside the scheduler's signed-nanosecond
        // domain: exactly the case a finite-only bound would let through.
        node.min_start_delay_us = Some(1.0e300);
        Ok(PreparedRunnerGraphInput {
            bundle: GraphInputBundle {
                programs: vec![GraphTraceProgram::static_graph(GraphTracePlan {
                    graph,
                    trace: aiperf_core::model::graph::model::TraceRecord {
                        id: "out-of-range".into(),
                        graph_ref: None,
                        initial_state: BTreeMap::new(),
                    },
                    arrival_offset_ns: None,
                })],
                segments: Arc::new(
                    aiperf_core::segment_store::layered::LayeredSegmentStore::default(),
                ),
                metadata: aiperf_core::model::graph::input::GraphInputMetadata {
                    format: "custom".into(),
                    root_count: 1,
                    node_count: 1,
                    warning_facts: Vec::new(),
                },
                concurrent_windows: None,
            },
            remote_provenance: None,
            random_seed: None,
            default_output_tokens: 1,
            allow_dataset_wrap: false,
            t_star_window: TStarWindow::default(),
            cache_bust_target: CacheBustTarget::None,
            cache_bust_media_uuids: false,
            recorded_agent_manifest_digest: None,
            catalog: None,
            lazy_recipe: None,
            refusal_set: aiperf_core::model::graph::input::GraphRefusalSet::Unchecked,
        })
    }
}

#[tokio::test]
async fn execution_loader_refuses_out_of_range_timing_from_a_custom_resolver() {
    let tokenizer = TiktokenTokenizer::builtin();
    let error = load_execution_graph_input(
        &OutOfRangeResolver,
        &raw(json!({"format": "custom"})),
        &GraphInputContext {
            tokenizer: &tokenizer,
            run_random_seed: None,
            load_timing: None,
        },
        "chat",
        GraphInputExecutionPolicy::default(),
        None,
    )
    .await
    .expect_err("execution boundary must reject out-of-range timing");
    assert_eq!(
        error.to_string(),
        "min_start_delay_us must fit i64 nanoseconds on node \"node\""
    );
}

#[test]
fn graph_refusal_set_defaults_to_unchecked() {
    // An adapter that constructs a prepared bundle without deciding still gets
    // the boundary pass; only an explicit declaration opts out.
    assert_eq!(
        aiperf_core::model::graph::input::GraphRefusalSet::default(),
        aiperf_core::model::graph::input::GraphRefusalSet::Unchecked
    );
}

#[tokio::test]
async fn inspection_loader_refuses_non_finite_custom_graph_before_rendering() {
    let tokenizer = TiktokenTokenizer::builtin();
    let error = prepare_local_graph_inspection_input(
        &NonFiniteResolver,
        std::path::Path::new("/tmp/non-finite.graph"),
        "custom",
        &tokenizer,
        "chat",
        None,
        0,
    )
    .await
    .expect_err("inspection must not serialize non-finite topology");
    assert_eq!(
        error.to_string(),
        "min_start_delay_us must be finite on node \"node\""
    );
}

#[tokio::test]
async fn inspection_loader_retains_cycles_for_diagnostic_reporting() {
    let tokenizer = TiktokenTokenizer::builtin();
    let prepared = prepare_local_graph_inspection_input(
        &graph_cycle_test_support::CyclicResolver,
        std::path::Path::new("/tmp/cycle.graph"),
        "custom",
        &tokenizer,
        "chat",
        None,
        0,
    )
    .await
    .expect("inspection must retain graph cycles for detailed reporting");
    let issues =
        crate::graph::inspect::validate_detailed(&prepared.bundle.programs[0].profiling.graph);
    assert_eq!(issues[0].code, "graph-cycle");
}

#[async_trait(?Send)]
impl GraphInputAdapterResolver for CountingResolver {
    fn validate_identity(&self, _raw: &RawValue) -> Result<()> {
        panic!("inspection preparation must load without a separate validation pass")
    }

    async fn load(
        &self,
        raw: &RawValue,
        context: &GraphInputContext<'_>,
    ) -> Result<PreparedRunnerGraphInput> {
        self.load_calls.fetch_add(1, Ordering::Relaxed);
        assert_eq!(context.run_random_seed, Some(73));
        assert_eq!(
            raw.get(),
            r#"{"type":"file","format":"dag_jsonl","path":"/tmp/input.dag.jsonl","sampling":"sequential"}"#
        );
        let bundle = compile_dag_jsonl_input(
            GraphInputConfig {
                load: LoadConfig::new(DatasetSource::Inline(json!([
                    {"session_id":"root","turns":[{"messages":[{"role":"user","content":"hello"}]}]}
                ]))),
                root_limit: None,
            },
            context.tokenizer,
        )
        .await
        .map_err(anyhow::Error::from)?;
        Ok(PreparedRunnerGraphInput {
            bundle,
            remote_provenance: None,
            random_seed: None,
            default_output_tokens: 16,
            allow_dataset_wrap: true,
            t_star_window: TStarWindow::default(),
            cache_bust_target: CacheBustTarget::None,
            cache_bust_media_uuids: false,
            recorded_agent_manifest_digest: None,
            catalog: None,
            lazy_recipe: None,
            refusal_set: aiperf_core::model::graph::input::GraphRefusalSet::Unchecked,
        })
    }

    async fn load_for_endpoint(
        &self,
        raw: &RawValue,
        context: &GraphInputContext<'_>,
        endpoint_id: &str,
    ) -> Result<PreparedRunnerGraphInput> {
        *self.endpoint_id.lock().unwrap() = Some(endpoint_id.to_owned());
        self.load(raw, context).await
    }
}

#[tokio::test]
async fn prepare_local_graph_inspection_input_loads_once_with_sequential_file_wire_shape() {
    let resolver = CountingResolver {
        load_calls: AtomicUsize::new(0),
        endpoint_id: Mutex::new(None),
    };
    let tokenizer = TiktokenTokenizer::builtin();

    let prepared = prepare_local_graph_inspection_input(
        &resolver,
        std::path::Path::new("/tmp/input.dag.jsonl"),
        "dag_jsonl",
        &tokenizer,
        "messages",
        None,
        73,
    )
    .await
    .unwrap();

    assert_eq!(resolver.load_calls.load(Ordering::Relaxed), 1);
    assert_eq!(
        resolver.endpoint_id.lock().unwrap().as_deref(),
        Some("messages")
    );
    assert_eq!(prepared.bundle.programs.len(), 1);
}

#[test]
fn identity_decode_skips_adapter_owned_fields_without_retaining_them() {
    assert_eq!(
        std::mem::size_of::<GraphInputIdentity>(),
        std::mem::size_of::<String>(),
        "the selector DTO must retain only its discriminator"
    );
    let resolver = BuiltinRunnerGraphInputAdapterResolver::new();
    resolver
        .validate_identity(&raw(json!({
            "type": "file",
            "format": "dag_jsonl",
            "future_adapter_field": {
                "opaque": "x".repeat(1 << 20),
                "nested": [{"owned_by": "selected adapter"}]
            }
        })))
        .unwrap();
}

#[test]
fn stock_resolver_selects_the_strict_recorded_agent_adapter() {
    let resolver = BuiltinRunnerGraphInputAdapterResolver::new();
    resolver
        .validate_identity(&raw(json!({
            "type": "file",
            "format": "agent_recording",
            "path": "recording.json"
        })))
        .expect("stock composition registers agent_recording");
}

#[tokio::test]
async fn otel_genai_adapter_lowers_openinference_and_genai_spans_to_graph() {
    let resolver = BuiltinRunnerGraphInputAdapterResolver::new();
    let input = raw(json!({
        "type": "file",
        "format": "otel_genai",
        "sampling": "sequential",
        "records": {
            "resourceSpans": [{
                "scopeSpans": [{
                    "spans": [
                        {
                            "traceId": "0123456789abcdef0123456789abcdef",
                            "spanId": "0000000000000001",
                            "name": "agent run",
                            "kind": 1,
                            "attributes": [{
                                "key": "openinference.span.kind",
                                "value": {"stringValue": "AGENT"}
                            }]
                        },
                        {
                            "traceId": "0123456789abcdef0123456789abcdef",
                            "spanId": "0000000000000002",
                            "parentSpanId": "0000000000000001",
                            "name": "chat completion",
                            "kind": 3,
                            "attributes": [
                                {
                                    "key": "gen_ai.operation.name",
                                    "value": {"stringValue": "chat"}
                                },
                                {
                                    "key": "gen_ai.input.messages",
                                    "value": {"stringValue": "[{\"role\":\"user\",\"content\":\"hello\"}]"}
                                },
                                {
                                    "key": "gen_ai.system",
                                    "value": {"stringValue": "openai"}
                                },
                                {
                                    "key": "server.address",
                                    "value": {"stringValue": "example.test"}
                                }
                            ],
                            "events": [{"name": "gen_ai.choice"}]
                        }
                    ]
                }]
            }]
        }
    }));

    let prepared = resolver
        .load(
            &input,
            &GraphInputContext {
                tokenizer: &TiktokenTokenizer::builtin(),
                run_random_seed: Some(42),
                load_timing: None,
            },
        )
        .await
        .expect("OTLP GenAI input lowers through the stock adapter");

    assert_eq!(prepared.bundle.metadata.format, "otel_genai");
    assert_eq!(prepared.bundle.metadata.root_count, 1);
    assert_eq!(prepared.bundle.metadata.node_count, 2);
    let graph = &prepared.bundle.programs[0].profiling.graph;
    assert_eq!(graph.llm_node_count(), 2);
    let llm = graph
        .nodes
        .values()
        .filter_map(|node| node.as_llm())
        .find(|node| {
            node.metadata.get("otel.span_id") == Some(&Value::String("0000000000000002".into()))
        })
        .expect("GenAI chat span lowers to an LLM node");
    assert!(llm.streaming);
    assert_eq!(graph.programs.node(llm.program).unwrap().counts.messages, 1);
    let empty = graph
        .nodes
        .values()
        .filter_map(|node| node.as_llm())
        .find(|node| {
            node.metadata.get("otel.span_id") == Some(&Value::String("0000000000000001".into()))
        })
        .expect("input-free agent span remains executable");
    assert_eq!(
        empty.program,
        aiperf_core::segment_store::program::ProgramId::EMPTY
    );
}

#[tokio::test]
async fn otel_genai_adapter_reads_gzipped_jsonl_and_typed_message_attributes() {
    let fixture = tempfile::Builder::new()
        .suffix(".jsonl.gz")
        .tempfile()
        .expect("temporary OTLP fixture");
    let mut encoder = GzEncoder::new(
        fixture.reopen().expect("reopen fixture"),
        Compression::default(),
    );
    writeln!(encoder, "{}", json!({
        "resourceSpans": [{"scopeSpans": [{"spans": [{
            "traceId": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "spanId": "0000000000000001",
            "name": "typed chat",
            "kind": 3,
            "attributes": [
                {"key": "gen_ai.operation.name", "value": {"stringValue": "chat"}},
                {"key": "gen_ai.input.messages", "value": {"arrayValue": {"values": [{"kvlistValue": {"values": [
                    {"key": "role", "value": {"stringValue": "user"}},
                    {"key": "content", "value": {"stringValue": "hello"}}
                ]}}]}}}
            ]
        }]}]}]
    }))
    .expect("write gzipped OTLP JSONL");
    encoder.finish().expect("finish gzip fixture");

    let resolver = BuiltinRunnerGraphInputAdapterResolver::new();
    let input = raw(json!({
        "type": "file", "format": "otel_genai", "path": fixture.path()
    }));
    let prepared = resolver
        .load(
            &input,
            &GraphInputContext {
                tokenizer: &TiktokenTokenizer::builtin(),
                run_random_seed: None,
                load_timing: None,
            },
        )
        .await
        .expect("gzipped OTLP JSONL lowers");
    assert_eq!(prepared.bundle.metadata.root_count, 1);
    assert_eq!(prepared.bundle.metadata.node_count, 1);
}

#[tokio::test]
async fn otel_genai_adapter_folds_recorded_non_llm_spans_into_state_and_delay() {
    let resolver = BuiltinRunnerGraphInputAdapterResolver::new();
    let input = raw(json!({
        "type": "file", "format": "otel_genai", "records": {
            "resourceSpans": [{"scopeSpans": [{"spans": [
                {
                    "traceId": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                    "spanId": "0000000000000001", "name": "retrieval",
                    "kind": 1, "startTimeUnixNano": "1000000", "endTimeUnixNano": "51000000",
                    "attributes": [
                        {"key": "gen_ai.operation.name", "value": {"stringValue": "retrieve"}},
                        {"key": "output.value", "value": {"stringValue": "{\"documents\":[\"a\"]}"}}
                    ]
                },
                {
                    "traceId": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                    "spanId": "0000000000000005", "parentSpanId": "0000000000000001",
                    "name": "nested retrieval", "kind": 1,
                    "startTimeUnixNano": "20000000", "endTimeUnixNano": "31000000",
                    "attributes": [{"key": "gen_ai.operation.name", "value": {"stringValue": "retrieve"}}]
                },
                {
                    "traceId": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                    "spanId": "0000000000000002", "parentSpanId": "0000000000000005",
                    "name": "chat", "kind": 3,
                    "attributes": [
                        {"key": "gen_ai.operation.name", "value": {"stringValue": "chat"}},
                        {"key": "gen_ai.request.max_tokens", "value": {"intValue": "9"}}
                    ]
                },
                {
                    "traceId": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                    "spanId": "0000000000000003", "parentSpanId": "0000000000000002",
                    "name": "guardrail", "kind": 1, "startTimeUnixNano": "60000000", "endTimeUnixNano": "80000000",
                    "attributes": [{"key": "gen_ai.operation.name", "value": {"stringValue": "guardrail"}}]
                },
                {
                    "traceId": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                    "spanId": "0000000000000004", "parentSpanId": "0000000000000003",
                    "name": "second chat", "kind": 3,
                    "attributes": [{"key": "gen_ai.operation.name", "value": {"stringValue": "chat"}}]
                }
            ]}]}]
        }
    }));
    let prepared = resolver
        .load(
            &input,
            &GraphInputContext {
                tokenizer: &TiktokenTokenizer::builtin(),
                run_random_seed: None,
                load_timing: None,
            },
        )
        .await
        .expect("OTLP replay ancestors lower through state and edges");
    let plan = &prepared.bundle.programs[0].profiling;
    assert_eq!(plan.graph.llm_node_count(), 2);
    assert_eq!(
        plan.trace
            .initial_state
            .get("otel_replay_0000000000000001_output"),
        Some(&json!({"documents":["a"]}))
    );
    let first = plan
        .graph
        .nodes
        .iter()
        .find_map(|(id, node)| {
            (node.as_llm()?.metadata.get("otel.span_id") == Some(&json!("0000000000000002")))
                .then_some(id)
        })
        .expect("first chat node");
    let second = plan
        .graph
        .nodes
        .iter()
        .find_map(|(id, node)| {
            (node.as_llm()?.metadata.get("otel.span_id") == Some(&json!("0000000000000004")))
                .then_some(id)
        })
        .expect("second chat node");
    let leading = plan
        .graph
        .edges
        .iter()
        .find(|edge| edge.target == *first)
        .expect("leading replay chain reaches first LLM");
    assert_eq!(
        leading.source,
        aiperf_core::model::graph::model::START_NODE_ID
    );
    assert_eq!(leading.min_start_delay_us, Some(50_000.0));
    assert_eq!(
        plan.graph.nodes[first].as_llm().unwrap().max_tokens,
        Some(9)
    );
    let rerouted = plan
        .graph
        .edges
        .iter()
        .find(|edge| edge.source == *first && edge.target == *second)
        .expect("intermediate replay span is folded into direct edge");
    assert_eq!(rerouted.delay_after_predecessor_us, Some(20_000.0));
}

/// A null OTLP attribute is absent at the adapter boundary, not merely inside
/// the readers.
///
/// The same trace lowers twice: once with `output.value`, `input.value` and
/// `gen_ai.system` present as JSON `null` AnyValues, and once with those
/// attributes omitted. Every observable — the seeded replay state, the
/// executable node set, the compiled prompt, the token cap and the provenance
/// metadata — must be identical, because a null AnyValue carries no value.
#[tokio::test]
async fn otel_genai_adapter_treats_a_null_attribute_as_absent() {
    let document = |with_nulls: bool| {
        let mut retrieval = vec![
            json!({"key": "gen_ai.operation.name", "value": {"stringValue": "retrieve"}}),
            json!({
                "key": "gen_ai.output.messages",
                "value": {"stringValue": "[{\"role\":\"assistant\",\"content\":\"done\"}]"}
            }),
        ];
        let mut chat = vec![
            json!({"key": "gen_ai.operation.name", "value": {"stringValue": "chat"}}),
            json!({"key": "gen_ai.request.max_tokens", "value": {"intValue": "9"}}),
            json!({
                "key": "gen_ai.input.messages",
                "value": {"stringValue": "[{\"role\":\"user\",\"content\":\"hello\"}]"}
            }),
        ];
        if with_nulls {
            retrieval.push(json!({"key": "output.value", "value": {"stringValue": null}}));
            chat.push(json!({"key": "input.value", "value": {"stringValue": null}}));
            chat.push(json!({"key": "gen_ai.system", "value": {"stringValue": null}}));
        }
        json!({
            "type": "file", "format": "otel_genai", "records": {
                "resourceSpans": [{"scopeSpans": [{"spans": [
                    {
                        "traceId": "cccccccccccccccccccccccccccccccc",
                        "spanId": "0000000000000001", "name": "retrieval", "kind": 1,
                        "startTimeUnixNano": "1000000", "endTimeUnixNano": "51000000",
                        "attributes": retrieval
                    },
                    {
                        "traceId": "cccccccccccccccccccccccccccccccc",
                        "spanId": "0000000000000002", "parentSpanId": "0000000000000001",
                        "name": "chat", "kind": 3, "attributes": chat
                    }
                ]}]}]
            }
        })
    };
    let load = |document: Value| async move {
        let resolver = BuiltinRunnerGraphInputAdapterResolver::new();
        resolver
            .load(
                &raw(document),
                &GraphInputContext {
                    tokenizer: &TiktokenTokenizer::builtin(),
                    run_random_seed: None,
                    load_timing: None,
                },
            )
            .await
            .expect("OTLP lowers")
    };
    fn chat_node(plan: &GraphTracePlan) -> &LlmNode {
        plan.graph
            .nodes
            .values()
            .find_map(|node| {
                let llm = node.as_llm()?;
                (llm.metadata.get("otel.span_id") == Some(&json!("0000000000000002")))
                    .then_some(llm)
            })
            .expect("chat node")
    }

    let base = load(document(false)).await;
    let null = load(document(true)).await;
    let base_plan = &base.bundle.programs[0].profiling;
    let null_plan = &null.bundle.programs[0].profiling;

    assert_eq!(
        null_plan.trace.initial_state, base_plan.trace.initial_state,
        "a null output.value must seed exactly what an absent one seeds"
    );
    assert_eq!(
        null_plan
            .trace
            .initial_state
            .get("otel_replay_0000000000000001_output"),
        Some(&json!([{"role": "assistant", "content": "done"}])),
        "a null output.value must not shadow the recorded messages"
    );
    assert_eq!(
        null_plan.graph.llm_node_count(),
        base_plan.graph.llm_node_count(),
        "a null attribute must not change the executable node set"
    );

    let base_chat = chat_node(base_plan);
    let null_chat = chat_node(null_plan);
    assert_eq!(null_chat.max_tokens, base_chat.max_tokens);
    assert_eq!(
        null_chat.metadata, base_chat.metadata,
        "a null attribute publishes no provenance"
    );
    assert_eq!(null_chat.metadata.get("otel.gen_ai.system"), None);

    let base_prompt = prompt_messages(&base_plan.graph, base_chat, base.bundle.segments.as_ref());
    let null_prompt = prompt_messages(&null_plan.graph, null_chat, null.bundle.segments.as_ref());
    assert_eq!(
        null_prompt, base_prompt,
        "a null input.value must not drop the recorded prompt"
    );
    assert!(
        !null_prompt.is_empty(),
        "the recorded prompt is retained through the fallback key"
    );
}

/// One minimal OTLP GenAI input with a single executable chat span and the
/// given `osl` control.
fn otel_chat_input(osl: Value) -> Box<RawValue> {
    raw(json!({
        "type": "file",
        "format": "otel_genai",
        "sampling": "sequential",
        "records": {
            "resourceSpans": [{"scopeSpans": [{"spans": [{
                "traceId": "0123456789abcdef0123456789abcdef",
                "spanId": "0000000000000001",
                "name": "chat completion",
                "kind": 3,
                "attributes": [
                    {"key": "gen_ai.operation.name", "value": {"stringValue": "chat"}},
                    {"key": "gen_ai.input.messages", "value": {"stringValue": "[{\"role\":\"user\",\"content\":\"hello\"}]"}}
                ]
            }]}]}]
        },
        "osl": osl,
    }))
}

#[tokio::test]
async fn otel_genai_osl_accepts_distribution_spec_and_resolves_expected_default() {
    let load = |osl: Value| {
        let input = otel_chat_input(osl);
        let resolver = BuiltinRunnerGraphInputAdapterResolver::new();
        async move {
            resolver
                .load(
                    &input,
                    &GraphInputContext {
                        tokenizer: &TiktokenTokenizer::builtin(),
                        run_random_seed: Some(42),
                        load_timing: None,
                    },
                )
                .await
        }
    };

    // The ordinary CLI `--osl` shape: the constant control resolves to the
    // deterministic expected value.
    let prepared = load(json!({"mean": 3.0, "stddev": 0.0}))
        .await
        .expect("mean/stddev osl decodes through the shared distribution spec");
    assert_eq!(prepared.default_output_tokens, 3);

    // A nonzero stddev stays a distribution control; the prepared default
    // remains the expected value — the stddev is not sampled at
    // preparation, and span-recorded output usage still wins per node.
    let prepared = load(json!({"mean": 3.0, "stddev": 1.5}))
        .await
        .expect("nonzero-stddev osl keeps the distribution shape");
    assert_eq!(prepared.default_output_tokens, 3);

    // The accepted typed-run scalar override is unchanged.
    let prepared = load(json!({"value": 3.0}))
        .await
        .expect("typed value override still decodes");
    assert_eq!(prepared.default_output_tokens, 3);

    // Malformed controls fail closed: a Normal shape without its mean.
    let error = load(json!({"stddev": 1.0}))
        .await
        .expect_err("a stddev without a mean is malformed");
    assert!(
        format!("{error:#}").contains("missing field `mean`"),
        "{error:#}"
    );
}

#[tokio::test]
async fn recorded_agent_adapter_discovers_and_lowers_the_manifest_corpus() {
    let fixture_root = aiperf_test_support::workspace_root()
        .join("crates/workloads/tests/fixtures/recorded_agent_replay");
    // The corpus is committed in-tree, so a missing recording is a broken
    // fixture path rather than an unavailable optional dependency.
    assert!(
        fixture_root
            .join("recordings")
            .join("pinchbench-openclaw-task_k8s_debugging-recording.json.zst")
            .is_file(),
        "the canonical replay corpus is committed in-tree; a missing recording means the fixture path drifted"
    );
    let resolver = BuiltinRunnerGraphInputAdapterResolver::new();
    let input = raw(json!({
        "type": "file",
        "format": "agent_recording",
        "replay_root": fixture_root,
        "path": "canonical_manifest.json"
    }));

    let prepared = resolver
        .load(
            &input,
            &GraphInputContext {
                tokenizer: &TiktokenTokenizer::builtin(),
                run_random_seed: Some(42),
                load_timing: None,
            },
        )
        .await
        .expect("recorded-agent manifest lowers through the stock adapter");

    assert_eq!(prepared.bundle.metadata.format, "agent_recording");
    let fixture = crate::graph::recorded_agent::CanonicalReplayFixture::load()
        .expect("canonical fixture loads");
    assert_eq!(
        prepared.recorded_agent_manifest_digest.as_deref(),
        Some(fixture.manifest_digest.as_str())
    );
    assert_eq!(prepared.bundle.metadata.root_count, 5);
    assert_eq!(prepared.bundle.metadata.node_count, 118);
    assert!(
        prepared
            .bundle
            .programs
            .iter()
            .all(|program| program.driver.kind == "recorded_replay")
    );
}

#[tokio::test]
async fn recorded_agent_tool_execution_stages_pinch_task_pack_workspace_files() {
    let fixture_root = tempfile::tempdir().expect("temporary replay root");
    fs::create_dir_all(fixture_root.path().join("benchmark/pinchbench/tasks"))
        .expect("task-pack directories exist");
    fs::create_dir_all(fixture_root.path().join("benchmark/pinchbench/assets"))
        .expect("task-pack assets directory exists");
    fs::write(
        fixture_root
            .path()
            .join("benchmark/pinchbench/manifest.json"),
        serde_json::to_vec(&json!({
            "tasks": [{
                "task_id": "task_k8s_debugging",
                "path": "tasks/task_k8s_debugging.md"
            }]
        }))
        .expect("manifest serializes"),
    )
    .expect("task-pack manifest is written");
    fs::write(
        fixture_root
            .path()
            .join("benchmark/pinchbench/tasks/task_k8s_debugging.md"),
        b"---\nworkspace_files:\n  - source: input.txt\n    dest: config/input.txt\n---\n# Task\n",
    )
    .expect("task file is written");
    fs::write(
        fixture_root
            .path()
            .join("benchmark/pinchbench/assets/input.txt"),
        b"staged product fixture\n",
    )
    .expect("task asset is written");
    let source_fixture = aiperf_test_support::workspace_root().join("crates/workloads/tests/fixtures/recorded_agent_replay/recordings/pinchbench-openclaw-task_k8s_debugging-recording.json.zst");
    assert!(
        source_fixture.is_file(),
        "the canonical replay corpus is committed in-tree; a missing recording means the fixture path drifted"
    );
    let recording: Value = serde_json::from_slice(&aiperf_core::fsio::test_util::decode(
        &fs::read(source_fixture).expect("source recording fixture is readable"),
    ))
    .expect("source recording is JSON");
    fs::write(
        fixture_root.path().join("recording.json"),
        serde_json::to_vec(&recording).expect("recording serializes"),
    )
    .expect("recording is written below replay root");
    let resolver = BuiltinRunnerGraphInputAdapterResolver::new();
    let input = raw(json!({
        "type": "file",
        "format": "agent_recording",
        "replay_root": fixture_root.path(),
        "path": "recording.json",
        "graph": {"source_format": "auto", "emit_warmup": false, "resume": false, "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0,
            "execute_tools": true,
            "pinch_image": "aiperf-recorded-agent-pinchbench:v1"
        }
    }));

    let prepared = resolver
        .load(
            &input,
            &GraphInputContext {
                tokenizer: &TiktokenTokenizer::builtin(),
                run_random_seed: Some(42),
                load_timing: None,
            },
        )
        .await
        .expect("tool-enabled recorded-agent input resolves every recipe");

    let environment = ResolvedTraceEnvironment::from_spec(
        prepared.bundle.programs[0]
            .environment
            .as_ref()
            .expect("tool-enabled replay retains its environment"),
    )
    .expect("transport recipe resolves");
    assert_eq!(environment.workspace.files.len(), 1);
    assert_eq!(
        environment.workspace.files[0].destination,
        "config/input.txt"
    );
    let graph = &prepared.bundle.programs[0].profiling.graph;
    let (wire, _) = prompt_messages(
        graph,
        graph.nodes["llm_0"].as_llm().unwrap(),
        prepared.bundle.segments.as_ref(),
    )[0];
    let message: Value = serde_json::from_slice(wire)
        .expect("recorded message remains valid JSON after workspace staging");
    assert!(
        message.is_object(),
        "recorded message remains populated after workspace staging"
    );
    let store = prepared.bundle.segments.as_ref();
    let node = store
        .node(environment.workspace.files[0].content)
        .expect("staged task file travels in the graph segment store");
    assert!(
        matches!(node.metadata, ContentMetadata::Raw),
        "Pinch workspace content must be stored as raw bytes"
    );
    let wire = store.bytes(node.bytes.unwrap()).unwrap();
    assert_eq!(wire, b"staged product fixture\n");
}

#[test]
fn local_swe_testbed_is_staged_once_and_shared_by_every_program() {
    // `replay_root/testbed` is one dataset-level tree, not a per-task one. The
    // second call must be served from the staged spec: removing the tree after
    // the first stage would fail a re-walk, so success here proves the tree is
    // read once and reused.
    let root = tempfile::tempdir().expect("temporary replay root");
    let testbed = root.path().join("testbed");
    fs::create_dir_all(testbed.join("django")).expect("testbed tree exists");
    fs::write(testbed.join("django/client.py"), b"print('shared')\n").expect("testbed file");
    let mut store = LayeredSegmentBuilder::new();
    let mut staged = None;
    let first = stage_local_swe_testbed(
        root.path(),
        "task-a",
        60_000_000_000,
        &mut staged,
        &mut store,
    )
    .expect("first local SWE-Bench task stages the shared testbed");
    fs::remove_dir_all(&testbed).expect("the staged tree is removed");
    let second = stage_local_swe_testbed(
        root.path(),
        "task-b",
        60_000_000_000,
        &mut staged,
        &mut store,
    )
    .expect("the second task reuses the staged spec instead of re-reading the tree");
    assert_eq!(first, second);
    assert_eq!(second.workdir, "/testbed");
    assert!(second.mount_workspace);
    assert_eq!(second.files.len(), 1);
    assert_eq!(second.files[0].destination, "django/client.py");
    assert!(!second.files[0].is_executable);
    let node = store
        .node(second.files[0].content)
        .expect("the staged bytes live in the shared segment store");
    assert_eq!(
        store.bytes(node.bytes.unwrap()).unwrap(),
        b"print('shared')\n"
    );
}

#[test]
fn pinch_task_pack_manifest_is_decoded_once_per_pack() {
    // The pack-wide manifest serves every task. Corrupting it after the first
    // task proves the second task reuses the decoded manifest instead of
    // re-reading and re-parsing the same file.
    let root = tempfile::tempdir().expect("temporary replay root");
    let pack = root.path().join("benchmark/pinchbench");
    fs::create_dir_all(pack.join("tasks")).expect("task directory exists");
    fs::create_dir_all(pack.join("assets")).expect("asset directory exists");
    let manifest_path = pack.join("manifest.json");
    fs::write(
        &manifest_path,
        serde_json::to_vec(&json!({
            "tasks": [
                {"task_id": "task_a", "path": "tasks/task_a.md"},
                {"task_id": "task_b", "path": "tasks/task_b.md"}
            ]
        }))
        .expect("manifest serializes"),
    )
    .expect("manifest writes");
    fs::write(
        pack.join("tasks/task_a.md"),
        b"---\nworkspace_files:\n  - source: a.txt\n    dest: a.txt\n---\n# A\n",
    )
    .expect("task a writes");
    fs::write(
        pack.join("tasks/task_b.md"),
        b"---\nworkspace_files:\n  - source: b.txt\n    dest: b.txt\n---\n# B\n",
    )
    .expect("task b writes");
    fs::write(pack.join("assets/a.txt"), b"a\n").expect("asset a writes");
    fs::write(pack.join("assets/b.txt"), b"b\n").expect("asset b writes");

    let metadata = crate::graph::recorded_agent::RecordedAgentMetadata {
        manifest: Some("<open-lab-root>/benchmark/pinchbench/manifest.json".into()),
        ..crate::graph::recorded_agent::RecordedAgentMetadata::default()
    };
    let mut store = LayeredSegmentBuilder::new();
    let mut manifests = BTreeMap::new();
    let first = stage_pinch_task_workspace(
        root.path(),
        &metadata,
        "task_a",
        &mut store,
        &mut manifests,
        vec!["bash".into(), "-c".into()],
        1,
    )
    .expect("first task stages from the pack manifest");
    // A re-parse would now fail; the memoized manifest must serve the second task.
    fs::write(&manifest_path, b"tasks: [not valid yaml").expect("manifest is corrupted");
    let second = stage_pinch_task_workspace(
        root.path(),
        &metadata,
        "task_b",
        &mut store,
        &mut manifests,
        vec!["bash".into(), "-c".into()],
        1,
    )
    .expect("second task reuses the decoded manifest");
    assert_eq!(first.files.len(), 1);
    assert_eq!(first.files[0].destination, "a.txt");
    assert_eq!(second.files.len(), 1);
    assert_eq!(second.files[0].destination, "b.txt");
    assert_eq!(manifests.len(), 1, "one manifest entry per pack");
}

#[tokio::test]
async fn selected_adapter_owns_the_only_strict_decode_and_direct_load() {
    let resolver = BuiltinRunnerGraphInputAdapterResolver::new();
    let input = raw(json!({
        "type": "file",
        "format": "dag_jsonl",
        "sampling": "sequential",
        "records": [{
            "session_id": "root",
            "turns": [{"messages": [{"role": "user", "content": "hello"}]}]
        }],
        "osl": {"value": 3.0},
        "options": {"inter_turn_delay_cap_seconds": 0.5}
    }));
    let prepared = resolver
        .load(
            &input,
            &GraphInputContext {
                tokenizer: &TiktokenTokenizer::builtin(),
                run_random_seed: Some(42),
                load_timing: None,
            },
        )
        .await
        .unwrap();

    assert_eq!(prepared.bundle.metadata.format, "dag_jsonl");
    assert_eq!(prepared.bundle.metadata.root_count, 1);
    assert_eq!(prepared.bundle.metadata.node_count, 1);
    assert_eq!(prepared.default_output_tokens, 3);
}

/// The authored `dag_jsonl` adapter must carry `dataset.synthesis.
/// allow_dataset_wrap` into [`PreparedRunnerGraphInput::allow_dataset_wrap`],
/// which is exactly the value the phase-admission wrap gate consumes. The
/// authored value reaches the gate unchanged, so an explicit `false` is never
/// widened into permitting wrap. Absence keeps the authored-graph default of
/// permitting wrap.
#[tokio::test]
async fn dag_jsonl_adapter_honors_allow_dataset_wrap() {
    let resolver = BuiltinRunnerGraphInputAdapterResolver::new();
    let tokenizer = TiktokenTokenizer::builtin();
    let context = GraphInputContext {
        tokenizer: &tokenizer,
        run_random_seed: Some(42),
        load_timing: None,
    };
    for (authored, expected) in [(Some(false), false), (Some(true), true), (None, true)] {
        let mut input = json!({
            "type": "file",
            "format": "dag_jsonl",
            "sampling": "sequential",
            "records": [{
                "session_id": "root",
                "turns": [{"messages": [{"role": "user", "content": "hello"}]}]
            }]
        });
        if let Some(authored) = authored {
            input["synthesis"] = json!({
                "speedup_ratio": 1.0,
                "prefix_len_multiplier": 1.0,
                "prefix_root_multiplier": 1,
                "prompt_len_multiplier": 1.0,
                "output_len_multiplier": 1.0,
                "allow_dataset_wrap": authored
            });
        }
        let prepared = resolver
            .load(&raw(input), &context)
            .await
            .unwrap_or_else(|error| panic!("authored={authored:?}: {error:#}"));
        assert_eq!(
            prepared.allow_dataset_wrap, expected,
            "authored allow_dataset_wrap={authored:?} must reach the wrap gate"
        );
    }
}

/// `conditional_graph` shares the authored-graph `prepare` path with
/// `dag_jsonl`, so the same derivation must hold for it. Asserting the shared
/// prepared value (rather than a parsed synthesis field) proves the setting is
/// threaded, not merely decoded.
#[test]
fn authored_graph_prepare_honors_allow_dataset_wrap() {
    for format in ["dag_jsonl", "conditional_graph"] {
        for (authored, expected) in [(Some(false), false), (Some(true), true), (None, true)] {
            let mut value = json!({
                "type": "file",
                "path": "/authored.jsonl",
                "format": format,
            });
            if let Some(authored) = authored {
                value["synthesis"] = json!({
                    "speedup_ratio": 1.0,
                    "prefix_len_multiplier": 1.0,
                    "prefix_root_multiplier": 1,
                    "prompt_len_multiplier": 1.0,
                    "output_len_multiplier": 1.0,
                    "allow_dataset_wrap": authored
                });
            }
            let input: DagJsonlFileInput = serde_json::from_value(value).unwrap();
            let prepared = input.prepare(format).unwrap();
            assert_eq!(
                prepared.allow_dataset_wrap, expected,
                "{format} authored allow_dataset_wrap={authored:?}"
            );
        }
    }
}

/// Public DAG preparation derives the same authored wrap permission as file
/// inputs, on both remote-source shapes, without fetching either source.
#[test]
fn public_dag_jsonl_prepare_honors_allow_dataset_wrap() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::public_dag_jsonl_prepare_honors_allow_dataset_wrap"
        ),
        &[(aiperf_core::config::model::dataset::HF_ROUTE_ENV, None)],
    ) {
        return;
    }
    for source in [
        json!({"type": "url", "url": "https://example.invalid/authored.jsonl"}),
        json!({
            "type": "hugging_face",
            "dataset": "org/authored",
            "subset": "default",
            "split": "train"
        }),
    ] {
        for (authored, expected) in [(Some(false), false), (Some(true), true), (None, true)] {
            let mut value = json!({
                "name": "public-authored-dag",
                "format": "dag_jsonl",
                "source": source,
                "sampling": "sequential"
            });
            if let Some(authored) = authored {
                value["synthesis"] = json!({
                    "speedup_ratio": 1.0,
                    "prefix_len_multiplier": 1.0,
                    "prefix_root_multiplier": 1,
                    "prompt_len_multiplier": 1.0,
                    "output_len_multiplier": 1.0,
                    "allow_dataset_wrap": authored
                });
            }
            let input: PublicDatasetSpec = serde_json::from_value(value).unwrap();
            let prepared = futures::executor::block_on(prepare_public(
                input,
                "dag_jsonl",
                &crate::dataset::loader::AcquisitionPolicy::default(),
            ))
            .unwrap();
            assert_eq!(
                prepared.allow_dataset_wrap, expected,
                "public source={source} authored allow_dataset_wrap={authored:?}"
            );
        }
    }
}

/// `conditional_graph` shares the authored-graph input DTO with `dag_jsonl`
/// but its compiler reads no loader options, so it must refuse
/// `inter_turn_delay_cap_seconds` instead of accepting a flag it silently
/// drops. The `dag_jsonl` half of the pair is
/// [`selected_adapter_owns_the_only_strict_decode_and_direct_load`], which
/// still admits the same option.
#[tokio::test]
async fn conditional_graph_refuses_the_inter_turn_delay_cap_it_cannot_apply() {
    let resolver = BuiltinRunnerGraphInputAdapterResolver::new();
    let input = raw(json!({
        "type": "file",
        "format": "conditional_graph",
        "sampling": "sequential",
        "records": [{"graph": {}, "traces": []}],
        "options": {"inter_turn_delay_cap_seconds": 0.5}
    }));
    let error = resolver
        .load(
            &input,
            &GraphInputContext {
                tokenizer: &TiktokenTokenizer::builtin(),
                run_random_seed: Some(42),
                load_timing: None,
            },
        )
        .await
        .expect_err("conditional_graph cannot apply a per-turn delay cap");
    let message = format!("{error:#}");
    assert!(
        message.contains(
            "conditional_graph graph input does not support option \
             \"inter_turn_delay_cap_seconds\""
        ),
        "the refusal must name the actual format and the option: {message}"
    );
    for remedy in [
        "--inter-turn-delay-cap-seconds",
        "dag_jsonl-only",
        "Remove the cap",
        "conditional_graph edge anchors",
    ] {
        assert!(
            message.contains(remedy),
            "the refusal must explain {remedy:?}: {message}"
        );
    }
}

/// The public authored route shares the option allowlist with the file route.
///
/// If `prepare_public` validated only the public-specific fields, a
/// Config-v2-authored public `conditional_graph` would accept
/// `inter_turn_delay_cap_seconds` and hand it to a compiler that reads no
/// loader options — the same silent drop the file route refuses.
#[test]
fn public_conditional_graph_refuses_the_inter_turn_delay_cap_it_cannot_apply() {
    let input: PublicDatasetSpec = serde_json::from_value(json!({
        "name": "public-authored-conditional",
        "format": "conditional_graph",
        "source": {"type": "url", "url": "https://example.invalid/authored.json"},
        "sampling": "sequential",
        "options": {"inter_turn_delay_cap_seconds": 0.5}
    }))
    .unwrap();
    // `PreparedDagJsonlInput` carries no `Debug` (its `LoadConfig` has none), so
    // the error is destructured rather than taken with `expect_err`.
    let Err(error) = futures::executor::block_on(prepare_public(
        input,
        "conditional_graph",
        &crate::dataset::loader::AcquisitionPolicy::default(),
    )) else {
        panic!("public conditional_graph cannot apply a per-turn delay cap");
    };
    let message = format!("{error:#}");
    assert!(
        message.contains(
            "conditional_graph graph input does not support option \
             \"inter_turn_delay_cap_seconds\""
        ),
        "the refusal must name the actual format and the option: {message}"
    );
    assert!(
        message.contains("conditional_graph edge anchors"),
        "the refusal must explain the remedy: {message}"
    );
}

/// The public `dag_jsonl` route still admits the cap, which its compiler reads.
#[test]
fn public_dag_jsonl_admits_the_inter_turn_delay_cap() {
    let input: PublicDatasetSpec = serde_json::from_value(json!({
        "name": "public-authored-dag",
        "format": "dag_jsonl",
        "source": {"type": "url", "url": "https://example.invalid/authored.jsonl"},
        "sampling": "sequential",
        "options": {"inter_turn_delay_cap_seconds": 0.5, "max_conversations": 4}
    }))
    .unwrap();
    let prepared = futures::executor::block_on(prepare_public(
        input,
        "dag_jsonl",
        &crate::dataset::loader::AcquisitionPolicy::default(),
    ))
    .expect("dag_jsonl reads the cap");
    assert_eq!(
        prepared
            .input
            .load
            .options
            .get("inter_turn_delay_cap_seconds")
            .and_then(serde_json::Value::as_f64),
        Some(0.5)
    );
    assert!(
        !prepared
            .input
            .load
            .options
            .contains_key("max_conversations"),
        "max_conversations is consumed into root_limit, not a loader option"
    );
    assert_eq!(prepared.input.root_limit, Some(4));
}

/// The timed entry point records a dataset phase through the trait default.
///
/// `dag_jsonl` implements only `load`, so the default owns the timing envelope
/// and records the phase without an adapter-specific timing override.
#[tokio::test]
async fn timed_load_records_a_dataset_phase_for_an_adapter_without_an_override() {
    use aiperf_test_support::env_guard::{EnvVarRestore, env_lock};

    // The recorder captures its mode at construction, so the process-wide
    // environment lock is released before any await (never hold it across one).
    let recorder = {
        let _lock = env_lock();
        let _timing = EnvVarRestore::set(crate::dataset::dataset_timing::DATASET_TIMING_ENV, "1");
        let _allocations =
            EnvVarRestore::unset(crate::dataset::dataset_timing::DATASET_ALLOCATIONS_ENV);
        crate::dataset::dataset_timing::DatasetLoadTimingRecorder::real()
    };
    let resolver = BuiltinRunnerGraphInputAdapterResolver::new();
    let input = raw(json!({
        "type": "file",
        "format": "dag_jsonl",
        "sampling": "sequential",
        "records": [{
            "session_id": "root",
            "turns": [{"messages": [{"role": "user", "content": "hello"}]}]
        }],
        "osl": {"value": 3.0}
    }));
    {
        // Stand in for the runtime's pre-load phase, so the assertion can show
        // the adapter's phase arriving *after* preparation, not instead of it.
        let _tokenizer = recorder.span("tokenizer_load");
        resolver
            .load_for_endpoint_with_policy_timed(
                &input,
                &GraphInputContext {
                    tokenizer: &TiktokenTokenizer::builtin(),
                    run_random_seed: Some(42),
                    load_timing: Some(&recorder),
                },
                "chat",
                GraphInputExecutionPolicy::default(),
                Some(&recorder),
            )
            .await
            .expect("timed dag_jsonl load");
    }
    let timings = recorder.finish();
    assert_eq!(
        timings.phase_names(),
        vec!["tokenizer_load", GRAPH_INPUT_LOAD_PHASE],
        "the default timed path must contribute the graph load envelope"
    );
    assert!(
        timings.timing_collected,
        "a record carrying the adapter's phase is a collected load"
    );
    assert!(
        timings.phase_total_ns(GRAPH_INPUT_LOAD_PHASE) > 0,
        "the envelope must cover the adapter's real work"
    );
    // A graph load names its input exactly as a scheduled load does. This
    // source is inline records, so the kind is `records` — never `file` — and
    // the digest is absent with the reason it was not computed.
    let source = timings
        .source
        .as_ref()
        .expect("a graph load must name the source it read");
    assert_eq!(source.kind, "records");
    assert_eq!(source.path, None);
    assert_eq!(source.name, None);
    assert_eq!(source.seed, Some(42));
    assert_eq!(
        source.content.digest_status,
        LoadContentIdentity::RECORDS_NOT_DIGESTED
    );
    assert!(source.content.bytes.is_some());
    assert_eq!(source.content.digest, None);
}

/// `load_execution_graph_input` records the bundle validation it performs.
///
/// The validation span is the execution boundary's own work, after the adapter
/// returns. A successful load through the boundary must name it, so a reader
/// can tell the boundary's validation from the adapter's load.
#[tokio::test]
async fn the_execution_boundary_records_its_bundle_validation() {
    use aiperf_test_support::env_guard::{EnvVarRestore, env_lock};

    let recorder = {
        let _lock = env_lock();
        let _timing = EnvVarRestore::set(crate::dataset::dataset_timing::DATASET_TIMING_ENV, "1");
        let _allocations =
            EnvVarRestore::unset(crate::dataset::dataset_timing::DATASET_ALLOCATIONS_ENV);
        crate::dataset::dataset_timing::DatasetLoadTimingRecorder::real()
    };
    let resolver = BuiltinRunnerGraphInputAdapterResolver::new();
    let input = raw(json!({
        "type": "file",
        "format": "dag_jsonl",
        "sampling": "sequential",
        "records": [{
            "session_id": "root",
            "turns": [{"messages": [{"role": "user", "content": "hello"}]}]
        }],
        "osl": {"value": 3.0}
    }));
    load_execution_graph_input(
        &resolver,
        &input,
        &GraphInputContext {
            tokenizer: &TiktokenTokenizer::builtin(),
            run_random_seed: Some(42),
            load_timing: Some(&recorder),
        },
        "chat",
        GraphInputExecutionPolicy::default(),
        Some(&recorder),
    )
    .await
    .expect("timed dag_jsonl load through the execution boundary");

    let phases = recorder.finish().phase_names();
    assert!(
        phases.contains(&GRAPH_INPUT_LOAD_PHASE),
        "the adapter's load envelope must be recorded: {phases:?}"
    );
    assert!(
        phases.contains(&"graph_bundle_validate"),
        "the boundary's bundle validation must be recorded: {phases:?}"
    );
}

#[tokio::test]
async fn selected_adapter_rejects_unknown_full_shape_fields() {
    let resolver = BuiltinRunnerGraphInputAdapterResolver::new();
    let input = raw(json!({
        "type": "file",
        "format": "dag_jsonl",
        "records": [],
        "future_adapter_field": true
    }));
    let error = resolver
        .load(
            &input,
            &GraphInputContext {
                tokenizer: &TiktokenTokenizer::builtin(),
                run_random_seed: Some(42),
                load_timing: None,
            },
        )
        .await
        .expect_err("unknown adapter fields must fail");
    assert!(format!("{error:#}").contains("future_adapter_field"));
}

#[tokio::test]
async fn weka_adapter_strictly_decodes_and_compiles_directly_to_graph() {
    let resolver = BuiltinRunnerGraphInputAdapterResolver::new();
    let input = RawValue::from_string(
        r#"{
            "type":"file",
            "format":"weka_trace",
            "sampling":"sequential",
            "records":[{
                "id":"root",
                "models":["m"],
                "block_size":16,
                "hash_id_scope":"global",
                "requests":[{
                    "t":1.5,
                    "type":"n",
                    "model":"m",
                    "in":16,
                    "out":7,
                    "hash_ids":[184467440737095516170]
                },{
                    "t":2.5,
                    "type":"n",
                    "model":"m",
                    "in":16,
                    "out":7,
                    "hash_ids":[202914184810805067786]
                }]
            }],
            "random_seed":91,
            "synthesis":{
                "speedup_ratio":1.0,
                "prefix_len_multiplier":1.0,
                "prefix_root_multiplier":1,
                "prompt_len_multiplier":1.0,
                "output_len_multiplier":1.0,
                "max_osl":3,
                "allow_dataset_wrap":true,
                "idle_gap_cap_seconds":60.0,
                "corpus":"sonnet"
            }
        }"#
        .to_owned(),
    )
    .expect("literal WEKA graph input");

    let prepared = resolver
        .load(
            &input,
            &GraphInputContext {
                tokenizer: &TiktokenTokenizer::builtin(),
                run_random_seed: Some(42),
                load_timing: None,
            },
        )
        .await
        .expect("direct WEKA compiler");
    assert_eq!(prepared.bundle.metadata.format, "weka_trace");
    assert_eq!(prepared.bundle.metadata.root_count, 1);
    assert_eq!(prepared.bundle.metadata.node_count, 2);
    let graph = &prepared.bundle.programs[0].profiling.graph;
    let nodes = graph
        .nodes
        .values()
        .map(|node| {
            node.as_llm()
                .expect("WEKA request must lower to an LLM node")
        })
        .collect::<Vec<_>>();
    let [node, next_node] = nodes.as_slice() else {
        panic!("fixture must lower to two WEKA LLM nodes")
    };
    assert_eq!(node.max_tokens, Some(3));
    // The two hashes have the same low 64 bits. Distinct materialized
    // messages prove the adapter preserved their distinct wide `i128` values
    // through graph lowering instead of narrowing the WEKA hash ids.
    let prompt_wire = |node: &aiperf_core::model::graph::model::LlmNode| {
        let messages = prompt_messages(graph, node, prepared.bundle.segments.as_ref());
        let [(wire, _)] = messages.as_slice() else {
            panic!("single-block WEKA node must retain one message segment")
        };
        wire.to_vec()
    };
    assert_ne!(
        prompt_wire(node),
        prompt_wire(next_node),
        "wide WEKA hashes with identical low 64 bits must produce distinct graph messages"
    );
    assert_eq!(prepared.random_seed, Some(91));
    assert!(prepared.allow_dataset_wrap);
}

/// A graph load must name the input it read, exactly as a scheduled load does.
///
/// The common recorded-trace source is a directory of trace files: it is
/// genuinely a local `file` source, but it reports no byte count and no digest,
/// because either would mean reading every file inside the measured load
/// region. The single-file case reports the size one metadata read establishes.
#[tokio::test]
async fn weka_graph_source_names_a_directory_without_fabricating_bytes() {
    use aiperf_test_support::env_guard::{EnvVarRestore, env_lock};

    let directory = tempfile::tempdir().expect("trace directory");
    // The directory loader reads `.json` trace documents, which is the shape
    // the checked-in WEKA corpora use.
    let trace = directory.path().join("trace.json");
    std::fs::write(&trace, format!("{}\n", wide_weka_trace(WIDE_HASH_A)))
        .expect("write trace fixture");
    let trace_bytes = std::fs::metadata(&trace).expect("trace metadata").len();

    let recorder = {
        let _lock = env_lock();
        let _timing = EnvVarRestore::set(crate::dataset::dataset_timing::DATASET_TIMING_ENV, "1");
        let _allocations =
            EnvVarRestore::unset(crate::dataset::dataset_timing::DATASET_ALLOCATIONS_ENV);
        crate::dataset::dataset_timing::DatasetLoadTimingRecorder::real()
    };
    let resolver = BuiltinRunnerGraphInputAdapterResolver::new();
    let tokenizer = TiktokenTokenizer::builtin();
    let context = GraphInputContext {
        tokenizer: &tokenizer,
        run_random_seed: Some(42),
        load_timing: Some(&recorder),
    };
    let directory_input = raw(json!({
        "type": "file",
        "format": "weka_trace",
        "path": directory.path(),
        "sampling": "sequential",
        "options": {},
    }));
    resolver
        .load(&directory_input, &context)
        .await
        .expect("WEKA directory graph load");
    let directory_source = recorder.finish().source.expect("directory source");
    assert_eq!(directory_source.kind, "file");
    assert_eq!(
        directory_source.path.as_deref(),
        Some(directory.path().to_string_lossy().as_ref())
    );
    assert_eq!(directory_source.seed, Some(42));
    assert_eq!(directory_source.content.bytes, None);
    assert_eq!(directory_source.content.digest, None);
    assert_eq!(
        directory_source.content.digest_status,
        LoadContentIdentity::DIRECTORY_NOT_DIGESTED
    );
    assert!(
        directory_source.content.modified_unix_ns.is_some(),
        "one metadata read establishes the directory's modification time"
    );

    let file_input = raw(json!({
        "type": "file",
        "format": "weka_trace",
        "path": trace,
        "sampling": "sequential",
        "options": {},
    }));
    resolver
        .load(&file_input, &context)
        .await
        .expect("WEKA file graph load");
    let file_source = recorder.finish().source.expect("file source");
    assert_eq!(file_source.kind, "file");
    assert_eq!(file_source.content.bytes, Some(trace_bytes));
    assert_eq!(
        file_source.content.digest_status,
        LoadContentIdentity::FILE_NOT_DIGESTED
    );
}

/// Two adjacent recorded hash ids above `u64::MAX` that share one f64
/// (the collapse the exact-records cohort exists to prevent).
const WIDE_HASH_A: &str = "18446744073709551616";
const WIDE_HASH_B: &str = "18446744073709551617";

/// A schema-valid WEKA trace document — string root id, declared models,
/// positive block size, global scope, one request whose two block hashes
/// match its 32-token input — carrying the given hash-id lexemes.
fn wide_weka_trace(hashes: &str) -> String {
    format!(
        r#"{{"id":"root","models":["m"],"block_size":16,"hash_id_scope":"global","requests":[{{"t":1.5,"type":"n","model":"m","in":32,"out":7,"hash_ids":[{hashes}]}}]}}"#
    )
}

/// A typed run whose dataset is one WEKA file dataset. `records` is
/// injected as exact raw text (the config-model retention the CLI funnel
/// and the wire codec preserve); `None` leaves a path-backed dataset.
fn wide_weka_run(dataset: Value, records: Option<String>) -> BenchmarkRun {
    let mut run: BenchmarkRun = serde_json::from_value(json!({
        "benchmark_id": "run-1", "artifact_dir": "/tmp/not-created",
        "cfg": {
            "models": {"strategy": "round_robin", "items": [{"name": "m"}]},
            "endpoint": {
                "type": "chat", "urls": ["http://127.0.0.1:8000"],
                "url_strategy": "round_robin", "streaming": true,
                "per_chunk_usage": false, "polling_interval_seconds": 0.1,
                "proxy_from_env": false, "use_legacy_max_tokens": false,
                "use_server_token_count": false, "timeout_seconds": 21600.0,
                "connection_reuse": "pooled", "ssl_verify": true,
                "connection_limit": 2500, "keepalive_timeout": 300.0,
                "download_video_content": false, "extra": {}, "headers": {},
                "http2": false, "wait_for_model_timeout": 0.0,
                "wait_for_model_interval": 5.0, "wait_for_model_mode": "inference"
            },
            "transport": {"type": "http"},
            "runtime": {"workers": 1, "workers_min": null, "worker_groups": 1, "ui": "none"},
            // The codec requires a complete canonical config, not the
            // partial authoring model that serde can default successfully.
            "tokenizer": null,
            "metrics": {"slos": {}, "steady_state": {"enabled": false}},
            "artifacts": {"trace": false, "inputs_path": "inputs.json"},
            "datasets": [dataset],
            "phases": [{"name": "profiling", "type": "concurrency", "concurrency": 1,
                "exclude_from_results": false, "seamless": false, "requests": 1}],
            "export": {
                "visibility": {"dev_mode": false, "show_internal_metrics": false, "show_experimental_metrics": false},
                "genai_perf": {"enabled": false, "json": false, "csv": false},
                "console_txt": {
                    "enabled": false, "width": 140, "title": "AIPerf",
                    "metrics": {}, "model_names": [], "usage_diff_threshold_pct": 10.0,
                    "osl_mismatch_threshold_pct": 5.0, "osl_mismatch_max_tokens": 50.0
                },
                "server_metrics": {"json": false, "csv": false},
                "plugin_exporters": []
            },
            "gpu_telemetry": {"enabled": false, "collector": "dcgm", "mode": "summary", "metrics_file": null, "urls": []},
            "server_metrics": {"enabled": false, "formats": [], "urls": [], "discovery": {"mode": "auto", "namespace": null, "label_selector": null}},
            "network_latency": {"enabled": false, "mean_ms": null, "ping_interval": 1.0},
            "accuracy": null,
            "agent": null,
            "endpoint_profiles": {},
            "scenario": null,
            "replay_engine": null,
            "burst_phase_starts": null,
            "system_idle_gap_cap_seconds": null,
            "ignore_trace_delays": false,
            "trajectory_start_min_ratio": 0.25,
            "trajectory_start_max_ratio": 0.75,
            "unsafe_override": false,
        },
        "cli_command": null, "label": "", "random_seed": null,
        "planned_replay_traces": [], "sweep_id": null, "trial": 0,
        "variation": null, "variables": {},
    }))
    .expect("typed run");
    if let Some(records) = records {
        let Some(Dataset::File(file)) = run
            .cfg
            .datasets
            .as_mut()
            .and_then(|datasets| datasets.first_mut())
        else {
            panic!("file dataset");
        };
        file.records = Some(RawValue::from_string(records).expect("valid raw records JSON"));
    }
    run
}

/// The native chain under proof: protocol-v2 codec round trip (the
/// child handoff) -> factory workload projection -> the real WEKA graph
/// compiler. Returns the factory config text (for raw-lexeme inspection,
/// never re-parsed to `Value`) and the prepared nodes' prompt wires.
async fn drive_wide_weka(run: &BenchmarkRun) -> (String, Vec<Vec<u8>>) {
    use {
        aiperf_core::protocol::runner_v2::PROTOCOL_V2,
        aiperf_core::protocol::runner_v2::RunRequestV2,
        aiperf_core::protocol::runner_v2::decode_run_request_v2,
    };
    let wire = serde_json::to_vec(&RunRequestV2 {
        protocol_version: PROTOCOL_V2,
        run: run.clone(),
    })
    .expect("canonical encode");
    let decoded = decode_run_request_v2(&wire).expect("wire decode");
    let (_, config) = crate::input::execution_input::factory_workload_input(&decoded.run)
        .expect("factory workload projection");
    let config_text = config.get().to_owned();
    #[derive(Deserialize)]
    struct DatasetProbe {
        dataset: Box<RawValue>,
    }
    let probe: DatasetProbe =
        serde_json::from_str(&config_text).expect("factory config dataset probe");
    let resolver = BuiltinRunnerGraphInputAdapterResolver::new();
    let prepared = resolver
        .load(
            &probe.dataset,
            &GraphInputContext {
                tokenizer: &TiktokenTokenizer::builtin(),
                run_random_seed: Some(42),
                load_timing: None,
            },
        )
        .await
        .expect("WEKA graph preparation");
    let graph = &prepared.bundle.programs[0].profiling.graph;
    let wires = graph
        .nodes
        .values()
        .map(|node| {
            let node = node.as_llm().expect("WEKA request lowers to an LLM node");
            prompt_messages(graph, node, prepared.bundle.segments.as_ref())
                .into_iter()
                .flat_map(|(bytes, _)| bytes.to_vec())
                .collect::<Vec<u8>>()
        })
        .collect::<Vec<_>>();
    (config_text, wires)
}

/// The decisive native witness: adjacent >u64 WEKA
/// hash ids A=2^64 and B=2^64+1 stay exact from the typed run through the
/// codec and the factory projection into the prepared graph payload.
/// [A,A] and [A,B] are distinguishable in that payload (non-vacuous), and
/// each inline case is byte-identical to its path-backed twin.
#[tokio::test]
async fn wide_weka_records_stay_exact_from_codec_through_graph_preparation() {
    let adjacent = format!("{WIDE_HASH_A},{WIDE_HASH_B}");
    let doubled = format!("{WIDE_HASH_A},{WIDE_HASH_A}");
    let inline_dataset =
        json!({"type":"file","format":"weka_trace","sampling":"sequential","options":{}});

    let (inline_ab_config, inline_ab) = drive_wide_weka(&wide_weka_run(
        inline_dataset.clone(),
        Some(format!("[{}]", wide_weka_trace(&adjacent))),
    ))
    .await;
    let (inline_aa_config, inline_aa) = drive_wide_weka(&wide_weka_run(
        inline_dataset.clone(),
        Some(format!("[{}]", wide_weka_trace(&doubled))),
    ))
    .await;
    // Raw lexemes survive the codec and the factory projection verbatim:
    // the two ids are distinct in the emitted text, and the doubled case
    // never sees B. (No `Value` re-parse: a Value view conflates them.)
    assert!(
        inline_ab_config.contains(&format!(r#""hash_ids":[{adjacent}]"#)),
        "exact adjacent lexemes in the factory config: {inline_ab_config}"
    );
    assert!(
        inline_aa_config.contains(&format!(r#""hash_ids":[{doubled}]"#))
            && !inline_aa_config.contains(WIDE_HASH_B),
        "the doubled case carries A twice and never B: {inline_aa_config}"
    );
    // Non-vacuity: the two inline cases prepare distinct prompt payloads.
    assert_ne!(
        inline_ab, inline_aa,
        "[A,A] and [A,B] must prepare distinguishable hash-dependent content"
    );

    // Path-backed parity: the same documents read from a file prepare the
    // identical payload (the existing raw-text path loader is the oracle).
    let directory = tempfile::tempdir().expect("trace directory");
    let mut path_wires = Vec::new();
    for hashes in [&adjacent, &doubled] {
        let path = directory.path().join("trace.jsonl");
        std::fs::write(
            &path,
            format!(
                "{}
",
                wide_weka_trace(hashes)
            ),
        )
        .unwrap();
        let path_dataset = json!({
            "type": "file", "format": "weka_trace", "path": path,
            "sampling": "sequential", "options": {}
        });
        let (_, wires) = drive_wide_weka(&wide_weka_run(path_dataset, None)).await;
        path_wires.push(wires);
    }
    assert_eq!(
        inline_ab, path_wires[0],
        "inline [A,B] must match the path-backed prepared payload"
    );
    assert_eq!(
        inline_aa, path_wires[1],
        "inline [A,A] must match the path-backed prepared payload"
    );
}

#[tokio::test]
async fn tracelab_adapter_compiles_native_rows_directly_to_graph() {
    let resolver = BuiltinRunnerGraphInputAdapterResolver::new();
    let directory = tempfile::tempdir().expect("TraceLab fixture directory");
    let path = directory.path().join("trace.jsonl.gz");
    let row = json!({
        "session_id": "session",
        "round_index": 0,
        "model": "model-a",
        "input_tokens_total": 64,
        "prefix_tokens": 0,
        "newly_append_tokens": 64,
        "output_tokens": 7,
        "timing_events": [
            {"timestamp": "2026-08-25T00:00:00Z", "event_type": "user_message"},
            {"timestamp": "2026-08-25T00:00:00.025Z", "event_type": "text"}
        ]
    });
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    writeln!(encoder, "{row}").expect("encode TraceLab row");
    fs::write(&path, encoder.finish().expect("finish TraceLab gzip"))
        .expect("write TraceLab gzip fixture");
    let input = raw(json!({
        "type": "file",
        "format": "tracelab",
        "sampling": "sequential",
        "path": path,
        "options": {"block_size": 64}
    }));

    let prepared = resolver
        .load(
            &input,
            &GraphInputContext {
                tokenizer: &TiktokenTokenizer::builtin(),
                run_random_seed: Some(42),
                load_timing: None,
            },
        )
        .await
        .expect("native TraceLab graph input");
    assert_eq!(prepared.bundle.metadata.format, "tracelab");
    assert_eq!(prepared.bundle.metadata.root_count, 1);
    assert_eq!(prepared.bundle.metadata.node_count, 1);
    let node = prepared.bundle.programs[0].profiling.graph.nodes["session:0"]
        .as_llm()
        .expect("TraceLab row lowers to an LLM node");
    assert_eq!(
        node.request
            .as_ref()
            .and_then(|request| request.model.as_deref()),
        Some("model-a")
    );
    assert_eq!(node.max_tokens, Some(7));
}

#[tokio::test]
async fn weka_adapter_accepts_random_prompt_corpus() {
    let resolver = BuiltinRunnerGraphInputAdapterResolver::new();
    let input = RawValue::from_string(
        r#"{
            "type":"file",
            "format":"weka_trace",
            "sampling":"sequential",
            "records":[{
                "id":"root",
                "models":["m"],
                "block_size":16,
                "hash_id_scope":"global",
                "requests":[{
                    "t":1.5,
                    "type":"n",
                    "model":"m",
                    "in":16,
                    "out":7,
                    "hash_ids":[184467440737095516170]
                }]
            }],
            "synthesis":{
                "speedup_ratio":1.0,
                "prefix_len_multiplier":1.0,
                "prefix_root_multiplier":1,
                "prompt_len_multiplier":1.0,
                "output_len_multiplier":1.0,
                "max_osl":3,
                "allow_dataset_wrap":true,
                "idle_gap_cap_seconds":60.0
            },
            "prompts":{"corpus":"random"}
        }"#
        .to_owned(),
    )
    .expect("literal WEKA graph input");

    let prepared = resolver
        .load(
            &input,
            &GraphInputContext {
                tokenizer: &TiktokenTokenizer::builtin(),
                run_random_seed: Some(42),
                load_timing: None,
            },
        )
        .await
        .expect("direct WEKA compiler with random prompt corpus");
    assert_eq!(prepared.bundle.metadata.format, "weka_trace");
    assert_eq!(prepared.bundle.metadata.root_count, 1);
    assert_eq!(prepared.bundle.metadata.node_count, 1);
    let node = prepared.bundle.programs[0].profiling.graph.nodes["root:0"]
        .as_llm()
        .unwrap();
    assert_eq!(node.max_tokens, Some(3));
    assert_eq!(
        prepared.bundle.programs[0]
            .profiling
            .graph
            .programs
            .node(node.program)
            .unwrap()
            .counts
            .messages,
        1
    );
}

#[test]
fn direct_graph_wrap_authority_is_not_linear_synthesis() {
    let synthesis = json!({
        "speedup_ratio": 1.0, "prefix_len_multiplier": 1.0, "prefix_root_multiplier": 1,
        "prompt_len_multiplier": 1.0, "output_len_multiplier": 1.0,
        "allow_dataset_wrap": true,
        "trajectory_start_min_ratio": 0.0, "trajectory_start_max_ratio": 0.0
    });
    let input: DagJsonlFileInput = serde_json::from_value(json!({
        "type": "file", "path": "/direct.jsonl", "format": "dag_jsonl", "synthesis": synthesis
    }))
    .unwrap();
    input
        .validate("dag_jsonl")
        .expect("wrap permission is graph authority, not linear synthesis");
}

#[test]
fn direct_graph_linear_synthesis_knobs_keep_the_existing_refusal() {
    for (knob, value) in [
        ("corpus", json!("random")),
        ("speedup_ratio", json!(2.0)),
        ("prefix_len_multiplier", json!(2.0)),
        ("prefix_root_multiplier", json!(2)),
        ("prompt_len_multiplier", json!(2.0)),
        ("output_len_multiplier", json!(2.0)),
        ("max_isl", json!(10)),
        ("max_osl", json!(10)),
        ("use_think_time_only", json!(true)),
        ("max_context_length", json!(10)),
        ("idle_gap_cap_seconds", json!(1.0)),
        ("trajectory_start_min_ratio", json!(0.25)),
        ("trajectory_start_max_ratio", json!(0.5)),
        ("t_star_random_seed", json!(7)),
        ("dataset_sampling_strategy", json!("shuffle")),
        ("cache_bust_target", json!("system")),
    ] {
        let mut synthesis = json!({
            "speedup_ratio": 1.0, "prefix_len_multiplier": 1.0, "prefix_root_multiplier": 1,
            "prompt_len_multiplier": 1.0, "output_len_multiplier": 1.0,
            "allow_dataset_wrap": true
        });
        synthesis[knob] = value;
        if knob == "trajectory_start_min_ratio" {
            synthesis["trajectory_start_max_ratio"] = json!(0.5);
        }
        let input: DagJsonlFileInput = serde_json::from_value(json!({
            "type": "file", "path": "/direct.jsonl", "format": "dag_jsonl", "synthesis": synthesis
        }))
        .unwrap();
        assert_eq!(
            input.validate("dag_jsonl").unwrap_err().to_string(),
            "direct graph input does not accept linear trace synthesis",
            "{knob}"
        );
    }
}

/// The plan mirrors the run's trajectory-start window onto a replay file
/// dataset's synthesis block (as `--scenario agentperf-v2` does with its
/// `[0, 1]` default). Agentic replay reads the run's window, so it accepts
/// only an exact mirror; the graph route still refuses any window.
#[test]
fn dag_jsonl_agentic_replay_accepts_only_the_run_window_mirror() {
    let raw = serde_json::value::to_raw_value(&json!({
        "type": "file", "path": "/direct.jsonl", "format": "dag_jsonl",
        "synthesis": {
            "speedup_ratio": 1.0, "prefix_len_multiplier": 1.0, "prefix_root_multiplier": 1,
            "prompt_len_multiplier": 1.0, "output_len_multiplier": 1.0,
            "trajectory_start_min_ratio": 0.0, "trajectory_start_max_ratio": 1.0,
            "idle_gap_cap_seconds": null
        },
        "cache_bust": {"target": "first_turn_prefix"}
    }))
    .unwrap();
    assert_eq!(
        validate_dag_jsonl_replay_input(&raw, (Some(0.0), Some(1.0))).unwrap(),
        Some("first_turn_prefix".to_owned())
    );
    for run_window in [(Some(0.0), Some(0.5)), (None, None)] {
        let error = validate_dag_jsonl_replay_input(&raw, run_window)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("reads the run's trajectory-start window"),
            "{run_window:?}: {error}"
        );
    }
    let input: DagJsonlFileInput = serde_json::from_str(raw.get()).unwrap();
    assert_eq!(
        input.validate("dag_jsonl").unwrap_err().to_string(),
        "direct graph input does not accept linear trace synthesis"
    );
}

#[test]
fn graph_sampling_strategy_parses_each_accepted_spelling() {
    assert_eq!(
        GraphSamplingStrategy::parse(None).unwrap(),
        GraphSamplingStrategy::Sequential
    );
    assert_eq!(
        GraphSamplingStrategy::parse(Some("sequential")).unwrap(),
        GraphSamplingStrategy::Sequential
    );
    assert_eq!(
        GraphSamplingStrategy::parse(Some("shuffle")).unwrap(),
        GraphSamplingStrategy::Shuffle
    );
    assert_eq!(
        GraphSamplingStrategy::parse(Some("random")).unwrap(),
        GraphSamplingStrategy::Random
    );
}

/// The same flag feeds this workspace's dataset-level sampler registry and
/// the oracle's `_normalize_name`: case and hyphens fold, whitespace does not.
#[test]
fn graph_sampling_strategy_normalizes_case_without_trimming() {
    for spelling in ["Shuffle", "SHUFFLE"] {
        assert_eq!(
            GraphSamplingStrategy::parse(Some(spelling)).unwrap(),
            GraphSamplingStrategy::Shuffle,
            "{spelling}"
        );
    }
    assert_eq!(
        GraphSamplingStrategy::parse(Some("Sequential")).unwrap(),
        GraphSamplingStrategy::Sequential
    );
    assert_eq!(
        GraphSamplingStrategy::parse(Some("RANDOM")).unwrap(),
        GraphSamplingStrategy::Random
    );
    for padded in [" shuffle ", " Sequential "] {
        assert!(
            GraphSamplingStrategy::parse(Some(padded)).is_err(),
            "{padded:?} must not resolve"
        );
    }
}

#[test]
fn graph_sampling_strategy_refuses_unknown_spelling() {
    let error = GraphSamplingStrategy::parse(Some("round_robin")).unwrap_err();
    assert_eq!(
        error.to_string(),
        "unknown dataset_sampling_strategy \"round_robin\": accepted values are \
         \"sequential\", \"shuffle\", and \"random\""
    );
}

/// [`GraphSamplingStrategy::ACCEPTED_WIRE_SPELLINGS`] is the single source
/// of truth for the accepted set: [`GraphSamplingStrategy::parse`] matches
/// against it, every entry must parse back to itself, and the refusal
/// message must name every entry. A spelling added to the enum without
/// joining the list (or a message that stops naming one) fails here.
#[test]
fn accepted_wire_spellings_are_the_parsed_set() {
    let mut parsed = Vec::new();
    for spelling in GraphSamplingStrategy::ACCEPTED_WIRE_SPELLINGS {
        let strategy = GraphSamplingStrategy::parse(Some(spelling))
            .unwrap_or_else(|error| panic!("{spelling:?} must parse: {error}"));
        assert_eq!(strategy.as_wire_str(), spelling, "{spelling:?} round-trip");
        parsed.push(strategy);
    }
    parsed.sort_by_key(|strategy| strategy.as_wire_str());
    parsed.dedup();
    assert_eq!(
        parsed.len(),
        GraphSamplingStrategy::ACCEPTED_WIRE_SPELLINGS.len(),
        "the accepted list must not repeat a strategy"
    );

    // Exhaustiveness: `parse` consults only the const, so a spelling
    // outside it is refused — it cannot be accepted yet omitted from the
    // refusal message and the pinned help. Near-misses that normalize to a
    // non-member must therefore fail rather than fall through to a variant.
    for outside in [
        "round_robin",
        "shuffled",
        "sequential_",
        "sequential-sampling",
    ] {
        let error = GraphSamplingStrategy::parse(Some(outside))
            .expect_err("a spelling outside the accepted set must be refused");
        assert!(
            error
                .to_string()
                .contains("unknown dataset_sampling_strategy"),
            "{outside:?} must be refused with the named error: {error}"
        );
    }

    let message = GraphSamplingStrategy::parse(Some("round_robin"))
        .unwrap_err()
        .to_string();
    for spelling in GraphSamplingStrategy::ACCEPTED_WIRE_SPELLINGS {
        assert!(
            message.contains(spelling),
            "the refusal must name {spelling:?}: {message}"
        );
    }
}

#[test]
fn recorded_public_prompt_corpus_is_resolved_from_prompts() {
    let prepared = prepare_recorded_public(
        PublicDatasetSpec {
            system_prompt: None,
            context_mode: None,
            osl: None,
            name: "weka-public".into(),
            format: "weka_trace".into(),
            weka_nested_timestamp_basis: None,
            source: PublicDatasetSourceSpec::Url {
                url: "https://example.invalid/weka.json".into(),
            },
            sampling: "sequential".into(),
            entries: Some(1),
            entries_explicit: None,
            random_seed: None,
            options: Map::new(),
            prompts: Some(PromptSelectionSpec {
                corpus: Some("random".into()),
            }),
            synthesis: None,
            cache_bust: None,
            prefetch_media_urls: false,
            end_conversation_on_truncation: None,
        },
        "weka_trace",
        &GraphInputContext {
            tokenizer: &TiktokenTokenizer::builtin(),
            run_random_seed: Some(42),
            load_timing: None,
        },
        &crate::dataset::loader::AcquisitionPolicy::default(),
    )
    .expect("public recorded input with prompt corpus");
    assert_eq!(prepared.input.prompt_corpus, PromptCorpus::Random);
}

/// Recorded lowering authors per-node output budgets on the shared
/// `emit_one_node` path, reserving `default_output_tokens` for nodes without
/// one. This case pins that shared path through an aiperf_trace file fixture,
/// not every format independently. A new path that bypasses shared lowering
/// requires its own output-budget coverage.
#[tokio::test]
async fn recorded_lowering_authors_max_tokens_on_every_llm_node() {
    let temporary = tempfile::tempdir().unwrap();
    let path = temporary.path().join("trace.jsonl");
    std::fs::write(&path, replay_control_fixture("aiperf_trace")).unwrap();
    let prepared = BuiltinRunnerGraphInputAdapterResolver::new()
        .load(
            &raw(json!({
                "type": "file", "format": "aiperf_trace", "path": path,
                "random_seed": 91, "prompts": {"corpus": "sonnet"}
            })),
            &GraphInputContext {
                tokenizer: &TiktokenTokenizer::builtin(),
                run_random_seed: Some(42),
                load_timing: None,
            },
        )
        .await
        .expect("recorded aiperf_trace source");
    let mut llm_nodes = 0_usize;
    for program in &prepared.bundle.programs {
        for (node_id, node) in program.profiling.graph.nodes.iter() {
            if let aiperf_core::model::graph::model::ExecutableGraphNode::Llm(llm) = node {
                llm_nodes += 1;
                assert!(
                    llm.max_tokens.is_some(),
                    "recorded node {node_id:?} must retain its authored output budget"
                );
            }
        }
    }
    assert!(
        llm_nodes > 0,
        "the fixture must lower at least one LLM node"
    );
}

#[test]
fn recorded_public_refuses_unknown_dataset_sampling_strategy() {
    let error = prepare_recorded_public(
        PublicDatasetSpec {
            system_prompt: None,
            context_mode: None,
            osl: None,
            name: "weka-public".into(),
            format: "weka_trace".into(),
            weka_nested_timestamp_basis: None,
            source: PublicDatasetSourceSpec::Url {
                url: "https://example.invalid/weka.json".into(),
            },
            sampling: "sequential".into(),
            entries: Some(1),
            entries_explicit: None,
            random_seed: None,
            options: Map::new(),
            prompts: None,
            synthesis: Some(TraceSynthesisSpec {
                corpus: None,
                speedup_ratio: 1.0,
                prefix_len_multiplier: 1.0,
                prefix_root_multiplier: 1,
                prompt_len_multiplier: 1.0,
                output_len_multiplier: 1.0,
                max_isl: None,
                max_osl: None,
                use_think_time_only: false,
                max_context_length: None,
                allow_dataset_wrap: None,
                idle_gap_cap_seconds: None,
                trajectory_start_min_ratio: None,
                trajectory_start_max_ratio: None,
                t_star_random_seed: 0,
                dataset_sampling_strategy: Some("round_robin".into()),
                cache_bust_target: None,
            }),
            cache_bust: None,
            prefetch_media_urls: false,
            end_conversation_on_truncation: None,
        },
        "weka_trace",
        &GraphInputContext {
            tokenizer: &TiktokenTokenizer::builtin(),
            run_random_seed: Some(42),
            load_timing: None,
        },
        &crate::dataset::loader::AcquisitionPolicy::default(),
    )
    .err()
    .expect("unknown dataset sampling strategy must be refused");
    let message = error.to_string();
    assert!(
        message.contains("round_robin") && message.contains("shuffle"),
        "{message}"
    );
}

#[tokio::test]
async fn inline_source_adapter_preserves_random_pool_authored_topology() {
    use crate::dataset::DatasetLoader;
    use crate::dataset::loaders::RandomPoolDatasetLoader;

    let directory = tempfile::tempdir().unwrap();
    for field in ["texts", "images", "audios", "videos"] {
        for count in [1, 2] {
            let row = json!({field: ["hello"]});
            let authored = serde_json::value::RawValue::from_string(
                serde_json::to_string_pretty(&vec![row; count]).unwrap(),
            )
            .unwrap();
            let source = recorded_inline_source(&authored);
            let DatasetSource::Bytes(bytes) = &source else {
                panic!("array must keep ordinary row semantics");
            };
            let path = directory.path().join("rows.jsonl");
            std::fs::write(&path, bytes).unwrap();
            let actual = RandomPoolDatasetLoader
                .load(&LoadConfig::new(source))
                .await
                .unwrap();
            let expected = RandomPoolDatasetLoader
                .load(&LoadConfig::new(DatasetSource::Path(path)))
                .await
                .unwrap();
            assert_eq!(actual.len(), count);
            for (actual, expected) in actual.iter().zip(&expected) {
                assert_eq!(actual.value, expected.value);
                assert_eq!(actual.group_key, expected.group_key);
            }
        }
    }
    for name in [
        "queries", "text", "image", "audio", "video", "texts", "images", "audios", "videos",
    ] {
        let value = json!({name: [{"text":"first"}], "z_neighbor":[{"text":"neighbor"}]});
        let authored =
            RawValue::from_string(serde_json::to_string_pretty(&value).unwrap()).unwrap();
        let source = recorded_inline_source(&authored);
        assert!(matches!(&source, DatasetSource::InlineObject(_)));
        let actual = RandomPoolDatasetLoader
            .load(&LoadConfig::new(source))
            .await
            .unwrap();
        let expected = RandomPoolDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Inline(value)))
            .await
            .unwrap();
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(&expected) {
            assert_eq!(actual.value, expected.value);
            assert_eq!(actual.group_key, expected.group_key);
        }
    }
    let authored = RawValue::from_string("[{\n\"text\":\"escaped \\\"quote\\\" and \\\\ slash\\nline\",\n\"id\":18446744073709551617\n}]".to_owned()).unwrap();
    let DatasetSource::Bytes(bytes) = recorded_inline_source(&authored) else {
        panic!("array bytes");
    };
    assert_eq!(
        &bytes[..],
        br#"{"text":"escaped \"quote\" and \\ slash\nline","id":18446744073709551617}"#
    );
}

/// The direct dag_jsonl adapter routes inline records through the same
/// exact-row byte carriage as the recorded adapters: each row's authored
/// text reaches the compiler unmodified (the compiler's typed decode owns
/// per-field numeric-domain refusals).
#[test]
fn dag_jsonl_inline_records_keep_exact_row_text() {
    let spec: DagJsonlFileInput = serde_json::from_str(
        r#"{"type":"file","format":"dag_jsonl","sampling":"sequential",
            "records":[{"session_id":"s","hash":18446744073709551616}]}"#,
    )
    .expect("dag_jsonl file input decodes with exact raw records");
    let prepared = spec.prepare("dag_jsonl").expect("prepare succeeds");
    let DatasetSource::Bytes(bytes) = &prepared.input.load.source else {
        panic!("inline records become exact per-row bytes");
    };
    assert_eq!(
        std::str::from_utf8(bytes).expect("rows are UTF-8"),
        r#"{"session_id":"s","hash":18446744073709551616}"#,
        "wide identifier lexeme survives verbatim"
    );
}

/// `use_think_time_only` threads into the shared WEKA compiler's loader
/// options for both formats that compiler serves. The user-visible timing
/// equivalence is proven by the native dry-run tracelab suite; these units
/// pin the producer-side threading seam only.
#[test]
fn recorded_file_think_time_only_threads_for_weka_and_tracelab() {
    for format in ["weka_trace", "tracelab"] {
        let input: RecordedFileInput = serde_json::from_value(json!({
            "type": "file",
            "format": format,
            "path": "/direct.jsonl",
            "synthesis": {
                "speedup_ratio": 1.0,
                "prefix_len_multiplier": 1.0,
                "prefix_root_multiplier": 1,
                "prompt_len_multiplier": 1.0,
                "output_len_multiplier": 1.0,
                "use_think_time_only": true
            }
        }))
        .expect("recorded file input decodes");
        let prepared = prepare_recorded_file(
            input,
            format,
            &GraphInputContext {
                tokenizer: &TiktokenTokenizer::builtin(),
                run_random_seed: Some(42),
                load_timing: None,
            },
        )
        .expect("recorded file input prepares");
        assert_eq!(
            prepared.input.load.options.get("use_think_time_only"),
            Some(&Value::Bool(true)),
            "{format}"
        );
    }
}

#[test]
fn recorded_public_think_time_only_threads_for_weka_and_tracelab() {
    for format in ["weka_trace", "tracelab"] {
        let prepared = prepare_recorded_public(
            PublicDatasetSpec {
                system_prompt: None,
                context_mode: None,
                osl: None,
                name: "recorded-public".into(),
                format: format.into(),
                weka_nested_timestamp_basis: None,
                source: PublicDatasetSourceSpec::Url {
                    url: "https://example.invalid/trace.jsonl".into(),
                },
                sampling: "sequential".into(),
                entries: Some(1),
                entries_explicit: None,
                random_seed: None,
                options: Map::new(),
                prompts: None,
                synthesis: Some(
                    serde_json::from_value(json!({
                        "speedup_ratio": 1.0,
                        "prefix_len_multiplier": 1.0,
                        "prefix_root_multiplier": 1,
                        "prompt_len_multiplier": 1.0,
                        "output_len_multiplier": 1.0,
                        "use_think_time_only": true
                    }))
                    .expect("synthesis spec decodes"),
                ),
                cache_bust: None,
                prefetch_media_urls: false,
                end_conversation_on_truncation: None,
            },
            format,
            &GraphInputContext {
                tokenizer: &TiktokenTokenizer::builtin(),
                run_random_seed: Some(42),
                load_timing: None,
            },
            &crate::dataset::loader::AcquisitionPolicy::default(),
        )
        .expect("public recorded input prepares");
        assert_eq!(
            prepared.input.load.options.get("use_think_time_only"),
            Some(&Value::Bool(true)),
            "{format}"
        );
    }
}

#[test]
fn recorded_public_weka_rejects_a_string_max_conversations() {
    // A Config-v2 `options:` bag is an untyped `Map<String, Value>`, so a
    // string `max_conversations` can reach the adapter; the graph WEKA
    // path reads it with `as_u64` and must fail closed rather than
    // silently fall back to `entries`.
    let mut options = Map::new();
    options.insert("max_conversations".into(), Value::String("5".into()));
    let error = match prepare_recorded_public(
        PublicDatasetSpec {
            system_prompt: None,
            context_mode: None,
            osl: None,
            name: "recorded-public".into(),
            format: "weka_trace".into(),
            weka_nested_timestamp_basis: None,
            source: PublicDatasetSourceSpec::Url {
                url: "https://example.invalid/trace.jsonl".into(),
            },
            sampling: "sequential".into(),
            entries: Some(1),
            entries_explicit: None,
            random_seed: None,
            options,
            prompts: None,
            synthesis: None,
            cache_bust: None,
            prefetch_media_urls: false,
            end_conversation_on_truncation: None,
        },
        "weka_trace",
        &GraphInputContext {
            tokenizer: &TiktokenTokenizer::builtin(),
            run_random_seed: Some(42),
            load_timing: None,
        },
        &crate::dataset::loader::AcquisitionPolicy::default(),
    ) {
        Ok(_) => panic!("a string max_conversations must fail closed"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("max_conversations"), "{error:#}");
}

fn replay_control_fixture(format: &str) -> String {
    if format == "aiperf_trace" {
        return json!({
            "schema": "aiperf.trace.v1", "session_id": 7, "block_size": 16,
            "segments": [
                {"role": "user", "kind": ["text"], "hash_ids": [1], "tokens": 16}
            ],
            "inference_calls": [
                {"ts": 0.0, "model": "m", "ttft_ms": 100.0,
                 "e2e_latency_ms": 200.0, "segment_refs": [0],
                 "usage": {"output_tokens": 3}},
                {"ts": 1000.0, "model": "m", "ttft_ms": 100.0,
                 "e2e_latency_ms": 210.0, "segment_refs": [0], "previous_ref": 0,
                 "usage": {"output_tokens": 5}}
            ]
        })
        .to_string();
    }
    assert_eq!(format, "dynamo_trace");
    [(0, 3, 200), (1000, 5, 210)]
        .into_iter()
        .map(|(start, output, duration)| {
            json!({
                "schema": "dynamo.request.trace.v1", "event_type": "request_end",
                "event_time_unix_ms": start + duration,
                "agent_context": {"session_id": "root"},
                "request": {
                    "request_id": format!("r-{start}"), "model": "m",
                    "request_received_ms": start, "total_time_ms": duration,
                    "ttft_ms": 100.0, "input_tokens": 16, "output_tokens": output,
                    "replay": {"trace_block_size": 16, "input_length": 16,
                               "input_sequence_hashes": [7]}
                }
            })
            .to_string()
        })
        .collect::<Vec<_>>()
        .join("\n")
        + "\n"
}

#[test]
fn hosted_recorded_adapters_suppress_ambient_timing_without_changing_inputs() {
    const MARKER: &str = "HOSTED_ADAPTER_TIMING";
    if let Some(output) = aiperf_test_support::isolation::captured_child_output(
        concat!(
            module_path!(),
            "::hosted_recorded_adapters_suppress_ambient_timing_without_changing_inputs"
        ),
        &[
            ("AIPERF_WEKA_TIMING", Some("1")),
            ("AIPERF_WEKA_LOWER_STATS", Some("1")),
            ("AIPERF_AIPERF_TRACE_TIMING", Some("1")),
        ],
    ) {
        let stderr = String::from_utf8(output.stderr).expect("UTF-8 adapter diagnostics");
        for (format, diagnostic) in [
            ("aiperf_trace", "[aiperf-trace-timing]"),
            ("dynamo_trace", "[weka-timing]"),
        ] {
            for mode in ["hosted", "native"] {
                let begin = format!("{MARKER} BEGIN {format} {mode}\n");
                let end = format!("{MARKER} END {format} {mode}\n");
                assert_eq!(stderr.matches(&begin).count(), 1, "{stderr}");
                assert_eq!(stderr.matches(&end).count(), 1, "{stderr}");
                let (_, remaining) = stderr.split_once(&begin).expect("load begin marker");
                let (logs, _) = remaining.split_once(&end).expect("load end marker");
                if mode == "native" {
                    assert!(
                        logs.contains(diagnostic),
                        "{format}: native timing control was not exercised: {logs}"
                    );
                } else {
                    for forbidden in ["[aiperf-trace-timing]", "[weka-timing]", "[lower-stats]"] {
                        assert!(
                            !logs.contains(forbidden),
                            "{format}: hosted adapter emitted {forbidden}: {logs}"
                        );
                    }
                }
            }
        }
        return;
    }

    let temporary = tempfile::tempdir().expect("adapter timing fixture directory");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("graph acquisition runtime");
    let resolver = BuiltinRunnerGraphInputAdapterResolver::new();
    let tokenizer = TiktokenTokenizer::builtin();
    let context = GraphInputContext {
        tokenizer: &tokenizer,
        run_random_seed: Some(42),
        load_timing: None,
    };
    for format in ["aiperf_trace", "dynamo_trace"] {
        let mut fixture = replay_control_fixture(format);
        let expected_nodes = if format == "dynamo_trace" {
            // The shared recorded lowerer's native timing output requires more
            // than 1500 nodes. Cross that threshold so losing the adapter's
            // policy override cannot pass merely because diagnostics stayed quiet.
            let template: Value = serde_json::from_str(fixture.lines().next().unwrap()).unwrap();
            fixture = (0..1501)
                .map(|index| {
                    let mut row = template.clone();
                    row["event_time_unix_ms"] = json!(index * 1000 + 200);
                    row["request"]["request_id"] = json!(format!("timing-{index}"));
                    row["request"]["request_received_ms"] = json!(index * 1000);
                    row.to_string() + "\n"
                })
                .collect();
            1501
        } else {
            2
        };
        let path = temporary.path().join(format!("{format}.jsonl"));
        std::fs::write(&path, fixture).expect("write adapter timing fixture");
        let source = raw(json!({
            "type": "file", "format": format, "path": path,
            "sampling": "sequential", "random_seed": 91,
            "prompts": {"corpus": "sonnet"}
        }));
        let mut snapshots = Vec::new();
        for (mode, suppress_preparation_timing) in [("hosted", true), ("native", false)] {
            eprintln!("{MARKER} BEGIN {format} {mode}");
            let prepared = runtime
                .block_on(resolver.load_for_endpoint_with_policy(
                    &source,
                    &context,
                    "chat",
                    GraphInputExecutionPolicy {
                        suppress_preparation_timing,
                        ..Default::default()
                    },
                ))
                .expect("successful recorded adapter acquisition");
            eprintln!("{MARKER} END {format} {mode}");
            assert_eq!(prepared.bundle.metadata.format, format);
            assert_eq!(prepared.bundle.metadata.root_count, 1);
            assert_eq!(prepared.bundle.metadata.node_count, expected_nodes);
            let graphs = prepared
                .bundle
                .programs
                .iter()
                .map(|program| serde_json::to_value(&program.profiling).unwrap())
                .collect::<Vec<_>>();
            let store = prepared.bundle.segments.as_ref();
            let segments = store
                .handles()
                .map(|handle| {
                    let node = store.required_node(handle).unwrap();
                    (
                        node.role().map(str::to_owned),
                        node.token_ids().map(<[u32]>::to_vec),
                        node.bytes.map(|view| store.bytes(view).unwrap().to_vec()),
                    )
                })
                .collect::<Vec<_>>();
            snapshots.push((graphs, segments));
        }
        assert_eq!(
            snapshots[0], snapshots[1],
            "{format}: hosted policy changed prepared inputs"
        );
    }
}

async fn assert_recorded_file_control_disclosure(format: &str, control: &str) {
    let temporary = tempfile::tempdir().expect("recorded replay fixture directory");
    let path = temporary.path().join("trace.jsonl");
    std::fs::write(&path, replay_control_fixture(format)).expect("write recorded replay fixture");
    let baseline = json!({
        "type": "file", "format": format, "path": path,
        "sampling": "sequential", "random_seed": 91,
        "prompts": {"corpus": "sonnet"},
        "synthesis": {
            "speedup_ratio": 1.0, "prefix_len_multiplier": 1.0,
            "prefix_root_multiplier": 1, "prompt_len_multiplier": 1.0,
            "output_len_multiplier": 1.0, "idle_gap_cap_seconds": null,
            "use_think_time_only": false, "max_osl": null
        }
    });
    let mut authored = baseline.clone();
    authored["synthesis"][control] = match control {
        "use_think_time_only" => json!(true),
        "max_osl" => json!(1),
        _ => panic!("unknown replay control"),
    };
    let resolver = BuiltinRunnerGraphInputAdapterResolver::new();
    let tokenizer = TiktokenTokenizer::builtin();
    let context = GraphInputContext {
        tokenizer: &tokenizer,
        run_random_seed: Some(42),
        load_timing: None,
    };
    let baseline = resolver
        .load(&raw(baseline), &context)
        .await
        .expect("baseline compiles");
    let authored = resolver
        .load(&raw(authored), &context)
        .await
        .expect("authored control compiles");
    let root = if format == "aiperf_trace" {
        "7"
    } else {
        "root"
    };
    for prepared in [&baseline, &authored] {
        assert_eq!(prepared.random_seed, Some(91));
        assert_eq!(prepared.bundle.metadata.format, format);
        assert_eq!(prepared.bundle.metadata.root_count, 1);
        assert_eq!(prepared.bundle.metadata.node_count, 2);
        assert_eq!(prepared.bundle.programs.len(), 1);
        let plan = &prepared.bundle.programs[0].profiling;
        assert_eq!(plan.trace.id, root);
        assert_eq!(plan.graph.nodes.len(), 2);
        for (turn, budget, arrival, duration) in [(0, 3, 0, 200_000), (1, 5, 1_000_000, 210_000)] {
            let node = plan.graph.nodes[&format!("{root}:{turn}")]
                .as_llm()
                .expect("recorded inference node");
            assert_eq!(node.max_tokens, Some(budget));
            assert_eq!(node.metadata["arrival_offset_us"], arrival);
            assert_eq!(node.metadata["recorded_api_time_us"], duration);
        }
        // The virtual START anchor is retained alongside the continuation.
        assert_eq!(plan.graph.edges.len(), 2);
        let start = plan
            .graph
            .edges
            .iter()
            .find(|edge| edge.source == aiperf_core::model::graph::model::START_NODE_ID)
            .expect("virtual start edge");
        assert_eq!(start.target, format!("{root}:0"));
        assert_eq!(start.min_start_delay_us, Some(0.0));
        assert_eq!(start.delay_after_predecessor_us, None);
        assert_eq!(start.delay_after_predecessor_start_us, None);
        assert_eq!(start.delay_after_predecessor_first_token_us, None);
        let edge = plan
            .graph
            .edges
            .iter()
            .find(|edge| edge.source == format!("{root}:0"))
            .expect("recorded continuation edge");
        assert_eq!(edge.target, format!("{root}:1"));
        assert_eq!(edge.delay_after_predecessor_us, Some(800_000.0));
        assert_eq!(edge.min_start_delay_us, None);
        assert_eq!(edge.delay_after_predecessor_start_us, None);
        assert_eq!(edge.delay_after_predecessor_first_token_us, None);
    }
    // Compare the executable timing, budgets and identities before the disclosure oracle.
    assert_eq!(
        serde_json::to_value(&baseline.bundle.programs[0].profiling).unwrap(),
        serde_json::to_value(&authored.bundle.programs[0].profiling).unwrap(),
    );
    assert!(
        !baseline
            .bundle
            .metadata
            .warning_facts
            .iter()
            .any(|warning| warning.code == "recorded_replay_control_ignored")
    );
    let full_control = format!("synthesis.{control}");
    let warnings = &authored.bundle.metadata.warning_facts;
    let graph = &authored.bundle.programs[0].profiling.graph;
    let budgets = graph
        .nodes
        .values()
        .map(|node| {
            node.as_llm()
                .expect("asserted inference node")
                .max_tokens
                .expect("asserted recorded budget")
                .to_string()
        })
        .collect::<Vec<_>>()
        .join(",");
    let continuation_delay_us = graph
        .edges
        .iter()
        .find(|edge| edge.source == format!("{root}:0"))
        .expect("asserted continuation edge")
        .delay_after_predecessor_us
        .expect("asserted continuation delay");
    eprintln!(
        "replay_premises format={format} control={full_control} roots={} nodes={} budgets={budgets} continuation_delay_us={continuation_delay_us}",
        authored.bundle.metadata.root_count, authored.bundle.metadata.node_count
    );
    assert!(
        warnings
            .iter()
            .any(|warning| warning.code == "recorded_replay_control_ignored"
                && warning.context.get("format").map(String::as_str) == Some(format)
                && warning.context.get("control") == Some(&full_control)),
        "missing replay-control disclosure for {format}/{full_control}: {warnings:?}"
    );
}

fn replay_disclosure_synthesis(think_time: bool, max_osl: Option<u32>) -> Value {
    json!({
        "speedup_ratio": 1.0, "prefix_len_multiplier": 1.0,
        "prefix_root_multiplier": 1, "prompt_len_multiplier": 1.0,
        "output_len_multiplier": 1.0, "idle_gap_cap_seconds": null,
        "use_think_time_only": think_time, "max_osl": max_osl
    })
}

#[test]
fn ignored_replay_disclosures_are_scoped_and_default_quiet() {
    let defaults: TraceSynthesisSpec =
        serde_json::from_value(replay_disclosure_synthesis(false, None)).unwrap();
    let mut unauthored = replay_disclosure_synthesis(false, None);
    let fields = unauthored.as_object_mut().unwrap();
    fields.remove("use_think_time_only");
    fields.remove("max_osl");
    let unauthored: TraceSynthesisSpec = serde_json::from_value(unauthored).unwrap();
    let authored: TraceSynthesisSpec =
        serde_json::from_value(replay_disclosure_synthesis(true, Some(1))).unwrap();
    for format in ["dynamo_trace", "aiperf_trace", "weka_trace", "tracelab"] {
        assert!(ignored_recorded_replay_controls(format, None).is_empty());
        assert!(ignored_recorded_replay_controls(format, Some(&defaults)).is_empty());
        assert!(ignored_recorded_replay_controls(format, Some(&unauthored)).is_empty());
        if matches!(format, "weka_trace" | "tracelab") {
            assert!(ignored_recorded_replay_controls(format, Some(&authored)).is_empty());
        } else {
            let controls = ignored_recorded_replay_controls(format, Some(&authored));
            assert_eq!(
                controls.iter().map(|item| item.control).collect::<Vec<_>>(),
                ["synthesis.use_think_time_only", "synthesis.max_osl"]
            );
        }
    }
}

#[tokio::test]
async fn recorded_replay_disclosures_append_ordered_facts_without_replacing_warnings() {
    for format in ["dynamo_trace", "aiperf_trace"] {
        let temporary = tempfile::tempdir().unwrap();
        let path = temporary.path().join("trace.jsonl");
        std::fs::write(&path, replay_control_fixture(format)).unwrap();
        let baseline = BuiltinRunnerGraphInputAdapterResolver::new()
            .load(
                &raw(json!({
                    "type": "file", "format": format, "path": path,
                    "random_seed": 91, "prompts": {"corpus": "sonnet"},
                    "synthesis": replay_disclosure_synthesis(false, None)
                })),
                &GraphInputContext {
                    tokenizer: &TiktokenTokenizer::builtin(),
                    run_random_seed: Some(42),
                    load_timing: None,
                },
            )
            .await
            .expect("baseline recorded source");
        let existing = GraphInputWarning::new("existing_fact", BTreeMap::new());
        let mut bundle = baseline.bundle;
        bundle.metadata.warning_facts.push(existing.clone());
        let synthesis = serde_json::from_value(replay_disclosure_synthesis(true, Some(1))).unwrap();
        let prepared = finish_recorded_input(
            bundle,
            None,
            baseline.random_seed,
            baseline.default_output_tokens,
            baseline.allow_dataset_wrap,
            baseline.t_star_window,
            baseline.cache_bust_target,
            baseline.cache_bust_media_uuids,
            ignored_recorded_replay_controls(format, Some(&synthesis)),
            format,
        )
        .expect("successful finish retains unrelated facts");
        let facts = &prepared.bundle.metadata.warning_facts;
        assert_eq!(facts.len(), 3);
        assert_eq!(facts[0], existing);
        for (fact, control, message_fragment) in [
            (
                &facts[1],
                "synthesis.use_think_time_only",
                "recorded replay timing",
            ),
            (&facts[2], "synthesis.max_osl", "recorded output budgets"),
        ] {
            assert_eq!(fact.code, "recorded_replay_control_ignored");
            assert_eq!(fact.context.len(), 3);
            assert_eq!(fact.context["format"], format);
            assert_eq!(fact.context["control"], control);
            assert!(fact.context["message"].contains(message_fragment));
        }
    }
}

#[tokio::test]
async fn ignored_replay_controls_preserve_invalid_cap_option_and_empty_source_errors() {
    for format in ["dynamo_trace", "aiperf_trace"] {
        let temporary = tempfile::tempdir().unwrap();
        let path = temporary.path().join("trace.jsonl");
        std::fs::write(&path, replay_control_fixture(format)).unwrap();
        let empty = temporary.path().join("empty.jsonl");
        std::fs::write(&empty, "").unwrap();
        for (source, synthesis, options, expected) in [
            (
                &path,
                replay_disclosure_synthesis(true, Some(0)),
                json!({}),
                Some("token caps must be positive"),
            ),
            (
                &path,
                replay_disclosure_synthesis(true, Some(1)),
                json!({"unexpected": true}),
                Some("loader option"),
            ),
            (
                &empty,
                replay_disclosure_synthesis(true, Some(1)),
                json!({}),
                None,
            ),
        ] {
            let result = BuiltinRunnerGraphInputAdapterResolver::new()
                .load(
                    &raw(json!({
                        "type": "file", "format": format, "path": source,
                        "random_seed": 91, "synthesis": synthesis, "options": options
                    })),
                    &GraphInputContext {
                        tokenizer: &TiktokenTokenizer::builtin(),
                        run_random_seed: Some(42),
                        load_timing: None,
                    },
                )
                .await;
            let error = result.expect_err("invalid input must remain an error");
            if let Some(expected) = expected {
                assert!(
                    format!("{error:#}").contains(expected),
                    "{format}: {error:#}"
                );
            }
        }
    }
}

#[tokio::test]
async fn dynamo_public_ignored_controls_remain_refused() {
    let result = BuiltinRunnerGraphInputAdapterResolver::new()
        .load(
            &raw(json!({
                "type": "public", "name": "not-fetched", "format": "dynamo_trace",
                "source": {"type": "url", "url": "http://127.0.0.1:9/not-fetched"},
                "synthesis": replay_disclosure_synthesis(true, Some(1))
            })),
            &GraphInputContext {
                tokenizer: &TiktokenTokenizer::builtin(),
                run_random_seed: Some(42),
                load_timing: None,
            },
        )
        .await;
    let error = result.expect_err("Dynamo Public stays unsupported");
    assert!(format!("{error:#}").contains("does not support public dataset sources"));
}

#[tokio::test]
async fn dynamo_file_think_time_only_discloses_unchanged_replay() {
    assert_recorded_file_control_disclosure("dynamo_trace", "use_think_time_only").await;
}

#[tokio::test]
async fn dynamo_file_max_osl_discloses_unchanged_replay() {
    assert_recorded_file_control_disclosure("dynamo_trace", "max_osl").await;
}

#[tokio::test]
async fn aiperf_file_think_time_only_discloses_unchanged_replay() {
    assert_recorded_file_control_disclosure("aiperf_trace", "use_think_time_only").await;
}

#[tokio::test]
async fn aiperf_file_max_osl_discloses_unchanged_replay() {
    assert_recorded_file_control_disclosure("aiperf_trace", "max_osl").await;
}

#[tokio::test]
async fn aiperf_trace_adapter_strictly_decodes_and_compiles_directly_to_graph() {
    let resolver = BuiltinRunnerGraphInputAdapterResolver::new();
    let input = raw(json!({
        "type": "file",
        "format": "aiperf_trace",
        "records": {
            "schema": "aiperf.trace.v1",
            "session_id": 7,
            "block_size": 16,
            "segments": [
                {"role": "user", "kind": ["text"], "hash_ids": [1], "tokens": 16}
            ],
            "inference_calls": [
                {"ts": 0.0, "segment_refs": [0], "usage": {"output_tokens": 3}}
            ]
        },
        "random_seed": 91
    }));

    let prepared = resolver
        .load(
            &input,
            &GraphInputContext {
                tokenizer: &TiktokenTokenizer::builtin(),
                run_random_seed: Some(42),
                load_timing: None,
            },
        )
        .await
        .expect("direct aiperf_trace compiler");
    assert_eq!(prepared.bundle.metadata.format, "aiperf_trace");
    assert_eq!(prepared.bundle.metadata.root_count, 1);
    assert_eq!(prepared.bundle.metadata.node_count, 1);
    assert!(
        prepared.bundle.programs[0]
            .profiling
            .graph
            .nodes
            .contains_key("7:0")
    );
    assert_eq!(prepared.random_seed, Some(91));
}

#[test]
fn recorded_request_carries_tstar_window_on_synthesis() {
    let input: RecordedFileInput = serde_json::from_str(
        &json!({
            "type": "file",
            "format": "weka_trace",
            "sampling": "sequential",
            "records": {"id": "root", "models": ["m"], "block_size": 16,
                "hash_id_scope": "global", "requests": []},
            "synthesis": {
                "speedup_ratio": 1.0,
                "prefix_len_multiplier": 1.0,
                "prefix_root_multiplier": 1,
                "prompt_len_multiplier": 1.0,
                "output_len_multiplier": 1.0,
                "trajectory_start_min_ratio": 0.1,
                "trajectory_start_max_ratio": 0.9,
                "t_star_random_seed": 777
            }
        })
        .to_string(),
    )
    .expect("recorded request with t* synthesis knobs decodes");
    let synthesis = input.synthesis.expect("synthesis block present");
    assert_eq!(synthesis.trajectory_start_min_ratio, Some(0.1));
    assert_eq!(synthesis.trajectory_start_max_ratio, Some(0.9));
    assert_eq!(synthesis.t_star_random_seed, 777);
}

#[tokio::test]
async fn dynamo_adapter_rejects_inline_records_before_source_acquisition() {
    let resolver = BuiltinRunnerGraphInputAdapterResolver::new();
    let input = raw(json!({
        "type": "file",
        "format": "dynamo_trace",
        "sampling": "sequential",
        "records": []
    }));
    let error = resolver
        .load(
            &input,
            &GraphInputContext {
                tokenizer: &TiktokenTokenizer::builtin(),
                run_random_seed: Some(42),
                load_timing: None,
            },
        )
        .await
        .expect_err("product Dynamo input must remain path-backed");
    assert!(format!("{error:#}").contains("requires a file, directory, or segmented-prefix path"));
}

#[tokio::test]
async fn dynamo_adapter_streams_a_path_and_compiles_directly_to_graph() {
    let temporary = tempfile::tempdir().unwrap();
    let path = temporary.path().join("trace.jsonl");
    std::fs::write(
        &path,
        serde_json::to_vec(&json!({
            "schema": "dynamo.request.trace.v1",
            "event_type": "request_end",
            "event_time_unix_ms": 1,
            "agent_context": {"session_id": "root"},
            "request": {
                "request_id": "r", "model": "m", "input_tokens": 16,
                "output_tokens": 1, "replay": {
                    "trace_block_size": 16, "input_length": 16,
                    "input_sequence_hashes": [7]
                }
            }
        }))
        .unwrap(),
    )
    .unwrap();
    let resolver = BuiltinRunnerGraphInputAdapterResolver::new();
    let input = raw(json!({
        "type": "file",
        "format": "dynamo_trace",
        "sampling": "sequential",
        "path": path,
        "synthesis": {
            "speedup_ratio": 1.0,
            "prefix_len_multiplier": 1.0,
            "prefix_root_multiplier": 1,
            "prompt_len_multiplier": 1.0,
            "output_len_multiplier": 1.0
        },
        "prompts": {
            "corpus": "sonnet"
        }
    }));
    let prepared = resolver
        .load(
            &input,
            &GraphInputContext {
                tokenizer: &TiktokenTokenizer::builtin(),
                run_random_seed: Some(42),
                load_timing: None,
            },
        )
        .await
        .expect("direct Dynamo compiler");
    assert_eq!(prepared.bundle.metadata.format, "dynamo_trace");
    assert_eq!(prepared.bundle.metadata.root_count, 1);
    assert_eq!(prepared.bundle.metadata.node_count, 1);
    assert_eq!(prepared.bundle.programs[0].profiling.trace.id, "root");
}

/// A Hermès/EXO request-only replay sends recorded call bodies verbatim and
/// has no conversation-level system carrier, so an authored `system_prompt`
/// must refuse before the source is read rather than silently no-op.
#[test]
fn request_replay_refuses_an_authored_system_prompt() {
    let dataset = json!({
        "type": "file",
        "format": "agent_recording",
        "path": "/nonexistent-request-replay/recording.json",
        "sampling": "sequential",
        "options": {},
        "system_prompt": "host policy",
        "graph": {
            "source_format": "hermes",
            "execute_tools": false,
            "container_stop_timeout_seconds": 5.0,
            "session_close_grace_seconds": 1.0,
            "emit_warmup": false,
            "resume": false
        }
    });
    let input: RecordedAgentDatasetInput =
        serde_json::from_value(dataset).expect("request-only dataset decodes");
    let error = input
        .prepare_request_only_replay(RecordedAgentSourceFormat::Hermes, None)
        .expect_err("request replay must refuse an authored system prompt");
    assert!(
        format!("{error:#}").contains("rejects system_prompt"),
        "the refusal names the field: {error:#}"
    );
}

// The lib unit-test crate's one attachment of the shared fetcher;
// `agentx::hf_dataset`'s route tests reach it here.
#[path = "../../../../workloads/tests/dataset_huggingface/support/route_fetcher.rs"]
pub(crate) mod route_fetcher;

#[test]
fn recorded_public_input_routes_acquisition_from_the_environment() {
    use aiperf_test_support::env_guard::{EnvVarRestore, env_lock};
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::recorded_public_input_routes_acquisition_from_the_environment"
        ),
        &[],
    ) {
        return;
    }
    let _lock = env_lock();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let tokenizer = TiktokenTokenizer::builtin();
    let context = GraphInputContext {
        tokenizer: &tokenizer,
        run_random_seed: None,
        load_timing: None,
    };
    for route in ["viewer", "auto", "artifact"] {
        let _env = EnvVarRestore::set(aiperf_core::config::model::dataset::HF_ROUTE_ENV, route);
        let spec: PublicDatasetSpec = serde_json::from_value(json!({
            "name":"weka-public", "format":"weka_trace",
            "source":{"type":"hugging_face", "dataset":"org/ds", "subset":"default", "split":"train"}
        }))
        .unwrap();
        let mut prepared = prepare_recorded_public(
            spec,
            "weka_trace",
            &context,
            &crate::dataset::loader::AcquisitionPolicy::default(),
        )
        .unwrap();
        let fetcher = route_fetcher::RouteFetcher::new();
        prepared.input.load.fetcher = fetcher.clone();
        let result = runtime.block_on(crate::graph::recorded_trace::source::load_weka_documents(
            &prepared.input.load,
        ));
        let urls = fetcher.requested();
        if route == "artifact" {
            assert!(
                result
                    .unwrap_err()
                    .to_string()
                    .contains("requires a pinned revision")
            );
            assert!(
                urls.is_empty(),
                "pin refusal must precede acquisition: {urls:?}"
            );
        } else {
            assert_eq!(result.unwrap().len(), 1);
            assert_eq!(
                urls.iter().any(|url| url.contains("/rows")),
                route == "viewer"
            );
            assert_eq!(
                urls.iter().any(|url| url.contains("/api/datasets/")),
                route == "auto"
            );
        }
    }
}

/// The production DAG public-dataset path reads `AIPERF_DATASET_HF_ROUTE` into
/// the `LoadConfig` it hands the loader. The route tests set `hf_route`
/// directly, so this is the only coverage of the environment-to-`LoadConfig`
/// wiring on this path: dropping the assignment would leave them green.
#[test]
fn public_dag_input_reads_the_hf_route_from_the_environment() {
    use aiperf_core::env::hf_route::HfRoute;
    use aiperf_test_support::env_guard::{EnvVarRestore, env_lock};

    // This test writes an *invalid* route into the process environment. Other
    // tests in this binary read that variable without taking `env_lock`
    // (`prepare_public`, `prepare_recorded_public`), so an in-process write
    // makes them fail with the invalid value's error. Run in a child.
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::public_dag_input_reads_the_hf_route_from_the_environment"
        ),
        &[],
    ) {
        return;
    }

    fn spec() -> PublicDatasetSpec {
        PublicDatasetSpec {
            system_prompt: None,
            context_mode: None,
            osl: None,
            name: "weka-public".into(),
            format: "weka_trace".into(),
            weka_nested_timestamp_basis: None,
            source: PublicDatasetSourceSpec::HuggingFace {
                dataset: "org/ds".into(),
                subset: "default".into(),
                split: "train".into(),
                revision: None,
            },
            sampling: "sequential".into(),
            entries: None,
            entries_explicit: None,
            end_conversation_on_truncation: None,
            random_seed: None,
            prompts: None,
            synthesis: None,
            cache_bust: None,
            prefetch_media_urls: false,
            options: serde_json::Map::new(),
        }
    }

    let _lock = env_lock();
    {
        let _unset = EnvVarRestore::unset(aiperf_core::config::model::dataset::HF_ROUTE_ENV);
        let prepared = futures::executor::block_on(prepare_public(
            spec(),
            "weka_trace",
            &crate::dataset::loader::AcquisitionPolicy::default(),
        ))
        .expect("the default route prepares");
        assert_eq!(prepared.input.load.hf_route, HfRoute::Viewer);
    }
    {
        let _set = EnvVarRestore::set(
            aiperf_core::config::model::dataset::HF_ROUTE_ENV,
            "artifact",
        );
        let prepared = futures::executor::block_on(prepare_public(
            spec(),
            "weka_trace",
            &crate::dataset::loader::AcquisitionPolicy::default(),
        ))
        .expect("the artifact route prepares");
        assert_eq!(prepared.input.load.hf_route, HfRoute::Artifact);
    }
    {
        let _set = EnvVarRestore::set(
            aiperf_core::config::model::dataset::HF_ROUTE_ENV,
            "artifactt",
        );
        let error = futures::executor::block_on(prepare_public(
            spec(),
            "weka_trace",
            &crate::dataset::loader::AcquisitionPolicy::default(),
        ))
        .err()
        .expect("an unrecognized route must fail preparation");
        assert!(
            error.to_string().contains("AIPERF_DATASET_HF_ROUTE"),
            "the failure must name the variable: {error}"
        );
    }
}

/// Both public graph preparation families preserve the authored output-length
/// fallback instead of replacing it with one token.
#[tokio::test]
async fn public_graph_osl_resolves_the_expected_default() {
    let spec = |format: &str| {
        serde_json::from_value::<PublicDatasetSpec>(json!({
            "name": "graph-public",
            "format": format,
            "source": {"type": "url", "url": "https://example.invalid/graph.jsonl"},
            "osl": {"value": 7},
            "sampling": "shuffle"
        }))
        .expect("public graph input decodes")
    };
    let tokenizer = TiktokenTokenizer::builtin();
    let context = GraphInputContext {
        tokenizer: &tokenizer,
        run_random_seed: Some(42),
        load_timing: None,
    };

    let mut recorded_spec = spec("weka_trace");
    recorded_spec.sampling = "sequential".into();
    let recorded = prepare_recorded_public(
        recorded_spec,
        "weka_trace",
        &context,
        &crate::dataset::loader::AcquisitionPolicy::default(),
    )
    .expect("public recorded graph prepares");
    assert_eq!(recorded.default_output_tokens, 7);

    for format in ["dag_jsonl", "conditional_graph"] {
        let prepared = prepare_public(
            spec(format),
            format,
            &crate::dataset::loader::AcquisitionPolicy::default(),
        )
        .await
        .expect("public direct graph prepares");
        assert_eq!(
            prepared.default_output_tokens, 7,
            "public {format} must preserve dataset.osl"
        );
        assert_eq!(prepared.sampling_strategy, GraphSamplingStrategy::Shuffle);
    }
}

/// A public graph that authors no `osl` still resolves the one-token fallback
/// on both preparation families; the authored bound is not invented.
#[tokio::test]
async fn public_graph_without_osl_keeps_the_one_token_default() {
    let spec = |format: &str| {
        serde_json::from_value::<PublicDatasetSpec>(json!({
            "name": "graph-public",
            "format": format,
            "source": {"type": "url", "url": "https://example.invalid/graph.jsonl"}
        }))
        .expect("public graph input decodes")
    };
    let tokenizer = TiktokenTokenizer::builtin();
    let context = GraphInputContext {
        tokenizer: &tokenizer,
        run_random_seed: Some(42),
        load_timing: None,
    };

    let recorded = prepare_recorded_public(
        spec("weka_trace"),
        "weka_trace",
        &context,
        &crate::dataset::loader::AcquisitionPolicy::default(),
    )
    .expect("public recorded graph prepares");
    assert_eq!(recorded.default_output_tokens, 1);

    for format in ["dag_jsonl", "conditional_graph"] {
        let prepared = prepare_public(
            spec(format),
            format,
            &crate::dataset::loader::AcquisitionPolicy::default(),
        )
        .await
        .expect("public direct graph prepares");
        assert_eq!(
            prepared.default_output_tokens, 1,
            "public {format} without dataset.osl keeps the one-token fallback"
        );
    }
}

/// `dataset.osl` on both authored graph routes is bounded at `u32`, not
/// `usize`, and the ceiling itself is still accepted.
///
/// `graph_input.rs` bounded the expected value at `usize::MAX as f64`, which is
/// 64 bits on every supported target and therefore never fired: a `dag_jsonl`
/// dataset with `osl: 1e18` passed and became a 4-exabyte
/// `Vec::with_capacity` reservation. The sampled OSL path
/// (`TurnFinalizer::finalize_turn`) and `synthesis.max_osl` already use `u32`.
#[test]
fn graph_dataset_osl_refuses_a_value_past_u32() {
    let authored = |osl: f64| -> DagJsonlFileInput {
        serde_json::from_value(json!({
            "type": "file",
            "path": "/dev/null",
            "format": "dag_jsonl",
            "sampling": "sequential",
            "osl": {"value": osl},
        }))
        .expect("authored dag_jsonl input decodes")
    };

    assert_eq!(
        authored(f64::from(u32::MAX))
            .default_output_tokens()
            .expect("the u32 ceiling itself must still be accepted"),
        u32::MAX as usize,
    );

    let error = authored(f64::from(u32::MAX) + 1.0)
        .default_output_tokens()
        .expect_err("u32::MAX + 1 tokens must be refused");
    assert!(error.to_string().contains("graph dataset.osl"), "{error}");

    let huge = authored(1e18);
    let error = huge
        .default_output_tokens()
        .expect_err("1e18 tokens must be refused");
    assert!(
        error.to_string().contains("1000000000000000000"),
        "the diagnostic must name the offending value: {error}"
    );

    let error = recorded_default_output_tokens(huge.osl.as_ref())
        .expect_err("the recorded route must refuse 1e18 too");
    assert!(
        error.to_string().contains("recorded graph dataset.osl"),
        "{error}"
    );
}

/// A `dataset.osl` expected value at or below zero cannot become a completion
/// budget, so both authored graph routes refuse it where the fallback is
/// resolved, before any request or allocation.
///
/// `aiperf config validate` still admits such an `osl` because the shared
/// sampling grammar treats a fixed zero as oracle-legal on the linear route;
/// the graph routes bound it where the expected value becomes a budget. This
/// is a deliberate divergence.
#[test]
fn graph_dataset_osl_refuses_a_non_positive_value() {
    let authored = |osl: f64| -> DagJsonlFileInput {
        serde_json::from_value(json!({
            "type": "file",
            "path": "/dev/null",
            "format": "dag_jsonl",
            "sampling": "sequential",
            "osl": {"value": osl},
        }))
        .expect("authored dag_jsonl input decodes")
    };

    for value in [0.0, -1.0] {
        let error = authored(value)
            .default_output_tokens()
            .expect_err("a non-positive expected value must be refused");
        assert!(
            error.to_string().contains("graph dataset.osl"),
            "the diagnostic must name the authored surface for {value}: {error}"
        );
    }

    let zero = authored(0.0);
    let error = recorded_default_output_tokens(zero.osl.as_ref())
        .expect_err("the recorded route must refuse a zero expected value");
    assert!(
        error.to_string().contains("recorded graph dataset.osl"),
        "{error}"
    );
}

/// The `hugging_face_file` public source behind `--public-dataset agentperf_v2
/// --hf-subset <model>/<side>` downloads one repository file into the shared
/// hub cache and reads it as the same `dag_jsonl` file `--input-file` would.
/// The cache is warmed and the Hub is never contacted (offline mode), so the
/// gated real repository is not needed.
#[test]
fn public_hub_file_source_reads_the_cached_file_as_dag_jsonl() {
    const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";
    const PATH: &str = "glm-5.3-flash/public.dag.jsonl";
    let home = tempfile::tempdir().unwrap();
    // The load keys its hub cache on the injected `HF_ENDPOINT` authority, so
    // the warmed repository sits under that endpoint's namespaced root.
    let repo = crate::dataset::huggingface::hf_hub_cache_path_for_endpoint(
        &home.path().join("hub"),
        "http://127.0.0.1:9",
    )
    .join("datasets--ArtificialAnalysis--agentperf-v2");
    std::fs::create_dir_all(repo.join("refs")).unwrap();
    std::fs::write(repo.join("refs/main"), COMMIT).unwrap();
    let file = repo.join("snapshots").join(COMMIT).join(PATH);
    std::fs::create_dir_all(file.parent().unwrap()).unwrap();
    std::fs::write(
        &file,
        concat!(
            r#"{"session_id":"a","turns":[{"messages":[{"role":"user","content":"one"}]}]}"#,
            "\n",
            r#"{"session_id":"b","turns":[{"messages":[{"role":"user","content":"two"}]}]}"#,
            "\n",
        ),
    )
    .unwrap();
    let home_path = home.path().to_str().unwrap().to_owned();
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::public_hub_file_source_reads_the_cached_file_as_dag_jsonl"
        ),
        &[
            ("HF_HOME", Some(home_path.as_str())),
            ("HF_HUB_OFFLINE", Some("1")),
            ("HF_ENDPOINT", Some("http://127.0.0.1:9")),
            ("HF_TOKEN", None),
            ("HUGGING_FACE_HUB_TOKEN", None),
            (aiperf_core::config::model::dataset::HF_ROUTE_ENV, None),
        ],
    ) {
        return;
    }
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let resolver = BuiltinRunnerGraphInputAdapterResolver::new();
    let tokenizer = TiktokenTokenizer::builtin();
    let context = GraphInputContext {
        tokenizer: &tokenizer,
        run_random_seed: Some(7),
        load_timing: None,
    };
    let prepared = runtime
        .block_on(resolver.load(
            &raw(json!({
                "type": "public",
                "name": "agentperf_v2",
                "format": "dag_jsonl",
                "sampling": "sequential",
                "source": {
                    "type": "hugging_face_file",
                    "dataset": "ArtificialAnalysis/agentperf-v2",
                    "path": PATH
                }
            })),
            &context,
        ))
        .expect("the cached hub file loads as dag_jsonl");
    assert_eq!(prepared.bundle.metadata.format, "dag_jsonl");
    assert_eq!(prepared.bundle.programs.len(), 2);

    // A different file of the same repository is not in the cache: offline,
    // that is a named cache miss, never a silent fallback to another file.
    let Err(error) = runtime.block_on(resolver.load(
        &raw(json!({
            "type": "public",
            "name": "agentperf_v2",
            "format": "dag_jsonl",
            "sampling": "sequential",
            "source": {
                "type": "hugging_face_file",
                "dataset": "ArtificialAnalysis/agentperf-v2",
                "path": "kimi-k3/public.dag.jsonl"
            }
        })),
        &context,
    )) else {
        panic!("an uncached file must not load offline");
    };
    let message = format!("{error:#}");
    assert!(
        message.contains("kimi-k3/public.dag.jsonl") && message.contains("HF_HUB_OFFLINE"),
        "{message}"
    );
}

/// The run request is control input: a resolved single-file source whose
/// path escapes the repository is refused before any cache or network access.
#[tokio::test]
async fn public_hub_file_source_refuses_an_escaping_path() {
    let resolver = BuiltinRunnerGraphInputAdapterResolver::new();
    let tokenizer = TiktokenTokenizer::builtin();
    for path in ["../outside.dag.jsonl", "/etc/passwd", "a\\b.dag.jsonl"] {
        let Err(error) = resolver
            .load(
                &raw(json!({
                    "type": "public",
                    "name": "agentperf_v2",
                    "format": "dag_jsonl",
                    "sampling": "sequential",
                    "source": {
                        "type": "hugging_face_file",
                        "dataset": "ArtificialAnalysis/agentperf-v2",
                        "path": path
                    }
                })),
                &GraphInputContext {
                    tokenizer: &tokenizer,
                    run_random_seed: None,
                    load_timing: None,
                },
            )
            .await
        else {
            panic!("{path}: an escaping path must be refused");
        };
        let message = format!("{error:#}");
        assert!(
            message.contains("must be a relative path inside the repository"),
            "{path}: {message}"
        );
    }
}

/// A run request carries the resolved single-file shape (`path`), never the
/// catalog's unresolved `path_template`.
#[test]
fn public_hub_file_source_decodes_only_in_its_resolved_shape() {
    let spec: PublicDatasetSpec = serde_json::from_value(json!({
        "name": "agentperf_v2",
        "format": "dag_jsonl",
        "sampling": "sequential",
        "source": {
            "type": "hugging_face_file",
            "dataset": "ArtificialAnalysis/agentperf-v2",
            "path": "glm-5.3-flash/public.dag.jsonl",
            "revision": "main"
        }
    }))
    .expect("the resolved single-file source decodes strictly");
    assert!(matches!(
        spec.source,
        PublicDatasetSourceSpec::HuggingFaceFile { ref revision, .. } if revision.as_deref() == Some("main")
    ));
    // The unresolved catalog spelling is not a run-request source.
    assert!(
        serde_json::from_value::<PublicDatasetSpec>(json!({
            "name": "agentperf_v2",
            "format": "dag_jsonl",
            "source": {
                "type": "hugging_face_file",
                "dataset": "ArtificialAnalysis/agentperf-v2",
                "path_template": "{subset}.dag.jsonl"
            }
        }))
        .is_err()
    );
}

/// A public `dag_jsonl` source: the same synthesis envelope and run-window
/// mirror check as a file source, read only from `cache_bust.target`.
#[test]
fn public_dag_jsonl_agentic_replay_holds_the_file_synthesis_envelope() {
    let public = |synthesis: Value, cache_bust: Value| {
        raw(json!({
            "type": "public", "name": "agentperf_v2", "format": "dag_jsonl",
            "sampling": "sequential",
            "source": {"type": "url", "url": "http://127.0.0.1:9/never-fetched.jsonl"},
            "synthesis": synthesis,
            "cache_bust": cache_bust
        }))
    };
    let mirror = json!({
        "speedup_ratio": 1.0, "prefix_len_multiplier": 1.0, "prefix_root_multiplier": 1,
        "prompt_len_multiplier": 1.0, "output_len_multiplier": 1.0,
        "trajectory_start_min_ratio": 0.0, "trajectory_start_max_ratio": 1.0,
        "idle_gap_cap_seconds": null
    });
    let input = public(mirror.clone(), json!({"target": "system_prefix"}));
    assert_eq!(
        validate_dag_jsonl_replay_input(&input, (Some(0.0), Some(1.0))).unwrap(),
        Some("system_prefix".to_owned())
    );
    // A dataset window other than the run's is refused, not ignored.
    let error = validate_dag_jsonl_replay_input(&input, (Some(0.25), Some(0.75)))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("reads the run's trajectory-start window"),
        "{error}"
    );
    // The recorded-graph `synthesis.cache_bust_target` spelling is not a
    // dag_jsonl cache-bust source (the oracle reads `cache_bust.target`).
    let mut aliased = mirror.clone();
    aliased["cache_bust_target"] = json!("system_prefix");
    let error = format!(
        "{:#}",
        validate_dag_jsonl_replay_input(&public(aliased, Value::Null), (Some(0.0), Some(1.0)))
            .unwrap_err()
    );
    assert!(
        error.contains("does not accept linear trace synthesis"),
        "{error}"
    );
    let mut transformed = mirror;
    transformed["speedup_ratio"] = json!(2.0);
    assert!(
        validate_dag_jsonl_replay_input(&public(transformed, Value::Null), (Some(0.0), Some(1.0)))
            .is_err(),
        "a public synthesis transform is refused, not ignored"
    );
}

/// The graph route refuses an unsupported cache-bust target for a public
/// source before acquisition, exactly as for a file source.
#[tokio::test]
async fn public_dag_jsonl_graph_route_refuses_an_unsupported_cache_bust() {
    let resolver = BuiltinRunnerGraphInputAdapterResolver::new();
    let tokenizer = TiktokenTokenizer::builtin();
    let Err(error) = resolver
        .load(
            &raw(json!({
                "type": "public", "name": "agentperf_v2", "format": "dag_jsonl",
                "sampling": "sequential",
                "source": {"type": "url", "url": "http://127.0.0.1:9/never-fetched.jsonl"},
                "cache_bust": {"target": "system_prefix"}
            })),
            &GraphInputContext {
                tokenizer: &tokenizer,
                run_random_seed: None,
                load_timing: None,
            },
        )
        .await
    else {
        panic!("an unsupported cache_bust must be refused before acquisition");
    };
    let message = format!("{error:#}");
    assert!(
        message.contains("only dag_jsonl accepts first_turn_prefix"),
        "{message}"
    );
}

/// Trajectory acquisition does not apply the graph route's target policy:
/// every target agentic replay places survives preparation for both source
/// arms, while the graph route still refuses each one except
/// `first_turn_prefix` before acquisition.
#[tokio::test]
async fn dag_jsonl_trajectory_preparation_admits_every_replay_cache_bust_target() {
    let file = |target: &str| {
        raw(json!({
            "type": "file", "format": "dag_jsonl",
            "records": [{"session_id": "a", "turns": [{"messages": [{"role": "user", "content": "x"}]}]}],
            "cache_bust": {"target": target}
        }))
    };
    let public = |target: &str| {
        raw(json!({
            "type": "public", "name": "agentperf_v2", "format": "dag_jsonl",
            "sampling": "sequential",
            "source": {"type": "url", "url": "http://127.0.0.1:9/never-fetched.jsonl"},
            "cache_bust": {"target": target}
        }))
    };
    let resolver = BuiltinRunnerGraphInputAdapterResolver::new();
    let tokenizer = TiktokenTokenizer::builtin();
    for target in [
        "system_prefix",
        "system_suffix",
        "first_turn_prefix",
        "first_turn_suffix",
        "warmup_isolation_system",
        "warmup_isolation_first_turn",
    ] {
        for (arm, input) in [("file", file(target)), ("public", public(target))] {
            let prepared =
                prepare_dag_jsonl_replay_input(&input, &AcquisitionPolicy::default(), None)
                    .await
                    .unwrap_or_else(|error| panic!("{arm} {target}: {error:#}"));
            assert_eq!(
                prepared.cache_bust_target.as_deref(),
                Some(target),
                "{arm} {target}"
            );
            if target == "first_turn_prefix" {
                continue;
            }
            let Err(error) = resolver
                .load(
                    &input,
                    &GraphInputContext {
                        tokenizer: &tokenizer,
                        run_random_seed: None,
                        load_timing: None,
                    },
                )
                .await
            else {
                panic!("the graph route must refuse {arm} {target}");
            };
            let message = format!("{error:#}");
            assert!(
                message.contains("only dag_jsonl accepts first_turn_prefix"),
                "{arm} {target}: {message}"
            );
        }
    }
}

/// Remote agentic replay uses the same resolver, pins and provenance as the
/// graph adapter before the synchronous source loader runs.
#[cfg(feature = "remote-datasets")]
#[tokio::test]
async fn dag_jsonl_agentic_replay_input_materializes_remote_provenance() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::dag_jsonl_agentic_replay_input_materializes_remote_provenance"
        ),
        &[("NETRC", None)],
    ) {
        return;
    }
    const DAG: &[u8] = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/dag/small.dag.jsonl"
    ));
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/small.dag.jsonl", listener.local_addr().unwrap());
    let origin = std::thread::spawn(move || {
        for _ in 0..3 {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = [0_u8; 2048];
            let read = std::io::Read::read(&mut stream, &mut request).unwrap();
            let request = String::from_utf8_lossy(&request[..read]);
            let sidecar = request.contains(".aiperf.json");
            let head = request.starts_with("HEAD ");
            let (status, body) = if sidecar {
                ("404 Not Found", &b"not found"[..])
            } else {
                ("200 OK", DAG)
            };
            let response = format!(
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nETag: \"v1\"\r\nConnection: close\r\n\r\n",
                body.len()
            );
            std::io::Write::write_all(&mut stream, response.as_bytes()).unwrap();
            if !head {
                std::io::Write::write_all(&mut stream, body).unwrap();
            }
        }
    });
    let cache = tempfile::tempdir().unwrap();
    let acquisition = AcquisitionPolicy::Network {
        hf_endpoint: crate::dataset::loader::hugging_face_endpoint(),
        remote_cache_dir: Some(cache.path().to_path_buf()),
        ambient_netrc: true,
    };
    let prepared = prepare_dag_jsonl_replay_input(
        &raw(json!({"type": "file", "format": "dag_jsonl", "path": url.clone()})),
        &acquisition,
        None,
    )
    .await;
    if prepared
        .as_ref()
        .is_ok_and(|prepared| prepared.remote_provenance.is_some())
    {
        origin
            .join()
            .expect("origin served HEAD, sidecar, and data GET");
    }
    let prepared = prepared.expect("remote agentic replay preparation succeeds");
    let provenance = prepared
        .remote_provenance
        .expect("remote provenance is retained");
    assert_eq!(provenance["ref"], serde_json::json!(url));
    assert_eq!(
        provenance["resolved_version"],
        serde_json::json!("etag:\"v1\"")
    );
    assert_eq!(provenance["format"], serde_json::json!("dag_jsonl"));
    assert_eq!(provenance["source_type"], serde_json::json!("remote_file"));
    assert_eq!(
        provenance["files"][0]["sha256"],
        serde_json::json!(format!("{:x}", <sha2::Sha256 as sha2::Digest>::digest(DAG)))
    );
}

/// Graph-family refusal happens during remote adoption, before replay lowering.
#[cfg(feature = "remote-datasets")]
#[tokio::test]
async fn conditional_graph_remote_input_is_refused_before_replay_lowering() {
    const DAG: &[u8] = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/dag/small.dag.jsonl"
    ));
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/small.dag.jsonl", listener.local_addr().unwrap());
    let origin = std::thread::spawn(move || {
        for _ in 0..2 {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = [0_u8; 2048];
            let read = std::io::Read::read(&mut stream, &mut request).unwrap();
            let request = String::from_utf8_lossy(&request[..read]);
            let body = if request.contains(".aiperf.json") {
                "{\"aiperf_manifest_version\":1,\"format\":\"conditional_graph\"}".as_bytes()
            } else {
                DAG
            };
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nETag: \"v1\"\r\nConnection: close\r\n\r\n",
                body.len()
            );
            std::io::Write::write_all(&mut stream, response.as_bytes()).unwrap();
            if !request.starts_with("HEAD ") {
                std::io::Write::write_all(&mut stream, body).unwrap();
            }
        }
    });
    let cache = tempfile::tempdir().unwrap();
    let acquisition = AcquisitionPolicy::Network {
        hf_endpoint: crate::dataset::loader::hugging_face_endpoint(),
        remote_cache_dir: Some(cache.path().to_path_buf()),
        ambient_netrc: false,
    };
    let error = match prepare_dag_jsonl_replay_input(
        &raw(json!({
            "type": "file",
            "format": "conditional_graph",
            "path": url,
        })),
        &acquisition,
        None,
    )
    .await
    {
        Ok(_) => panic!("conditional_graph unexpectedly reached graph replay lowering"),
        Err(error) => error,
    };
    assert!(format!("{error:#}").contains("not supported"), "{error}");
    origin
        .join()
        .expect("origin served HEAD, sidecar, and data GET");
}

/// A local DAG remains usable without the remote-datasets feature.
#[cfg(not(feature = "remote-datasets"))]
#[tokio::test]
async fn dag_jsonl_agentic_replay_without_remote_feature_loads_local_file() {
    const DAG: &[u8] = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/dag/small.dag.jsonl"
    ));
    let directory = tempfile::tempdir().unwrap();
    let source = directory.path().join("small.dag.jsonl");
    std::fs::write(&source, DAG).unwrap();
    let prepared = prepare_dag_jsonl_replay_input(
        &raw(json!({
            "type": "file", "format": "dag_jsonl",
            "path": source.to_string_lossy(),
        })),
        &AcquisitionPolicy::default(),
        None,
    )
    .await
    .expect("local agentic replay preparation succeeds without remote-datasets");
    assert!(prepared.remote_provenance.is_none());
    let program = crate::graph::dag_source::load_dag_jsonl_program(&prepared.input.load)
        .await
        .expect("the local DAG file is read and parsed");
    assert_eq!(program.conversations.len(), 3);
}

/// The no-remote arm refuses a remote reference before any network access.
#[cfg(not(feature = "remote-datasets"))]
#[tokio::test]
async fn dag_jsonl_agentic_replay_without_remote_feature_refuses_remote_file() {
    let error = match prepare_dag_jsonl_replay_input(
        &raw(json!({
            "type": "file", "format": "dag_jsonl",
            "path": "http://example.invalid/small.dag.jsonl",
        })),
        &AcquisitionPolicy::default(),
        None,
    )
    .await
    {
        Ok(_) => panic!("remote input unexpectedly prepared without remote-datasets"),
        Err(error) => error,
    };
    let message = format!("{error:#}");
    assert!(message.contains("remote-datasets"), "{message}");
}

/// Agentic replay takes the verbatim system prompt from either source arm.
#[tokio::test]
async fn dag_jsonl_agentic_replay_input_carries_the_system_prompt() {
    let prepared = prepare_dag_jsonl_replay_input(
        &raw(json!({
            "type": "file", "format": "dag_jsonl",
            "records": [{"session_id": "a", "turns": [{"messages": [{"role": "user", "content": "x"}]}]}],
            "system_prompt": "Be exact."
        })),
        &AcquisitionPolicy::default(),
        None,
    )
    .await
    .unwrap();
    assert_eq!(prepared.system_prompt.as_deref(), Some("Be exact."));
    assert_eq!(prepared.cache_bust_target, None);
}

/// An authored `dag_jsonl` dataset honours a first-turn-prefix cache bust
/// (the agentperf-v2 scenario lock); any other target, or any marker on
/// `conditional_graph`, fails closed instead of being dropped.
#[test]
fn authored_graph_cache_bust_admits_only_dag_jsonl_first_turn_prefix() {
    let spec = |target: &str| DatasetCacheBustSpec {
        target: Some(target.to_owned()),
        media_uuids: false,
    };
    assert_eq!(
        authored_graph_cache_bust("dag_jsonl", None).unwrap(),
        CacheBustTarget::None
    );
    assert_eq!(
        authored_graph_cache_bust("dag_jsonl", Some(&spec("none"))).unwrap(),
        CacheBustTarget::None
    );
    assert_eq!(
        authored_graph_cache_bust("dag_jsonl", Some(&spec("first_turn_prefix"))).unwrap(),
        CacheBustTarget::FirstTurnPrefix
    );
    for (format, target) in [
        ("dag_jsonl", "warmup_isolation_system"),
        ("conditional_graph", "first_turn_prefix"),
    ] {
        let error = authored_graph_cache_bust(format, Some(&spec(target))).unwrap_err();
        assert!(error.to_string().contains(target), "{error}");
    }
}

/// The authored-graph route set is a subset of the built-in inventory and names
/// exactly the two lowering formats. A new format joins one side of this split
/// deliberately: marking a recorded route authored would bind authored-graph
/// body policy to a corpus whose compiler already emits a per-node limit.
#[test]
fn authored_graph_formats_stay_in_the_builtin_inventory() {
    let authored = aiperf_core::config::model::workload_kind::builtin_graph_formats()
        .iter()
        .copied()
        .filter(|format| is_authored_graph_format(format))
        .collect::<Vec<_>>();
    assert_eq!(authored, ["dag_jsonl", "conditional_graph"]);
    // Every recorded public format shares the dataset's `public` discriminator,
    // so this classification is the only place the route is distinguished.
    for recorded in ["weka_trace", "dynamo_trace", "aiperf_trace", "tracelab"] {
        assert!(
            !is_authored_graph_format(recorded),
            "{recorded} replays a recorded corpus"
        );
    }
    assert!(!is_authored_graph_format("not_a_graph_format"));
}

#[test]
fn authored_dag_input_propagates_shuffle_and_refuses_random() {
    let authored = |sampling: &str| -> DagJsonlFileInput {
        serde_json::from_value(json!({
            "type": "file",
            "path": "/dev/null",
            "format": "dag_jsonl",
            "sampling": sampling,
        }))
        .expect("authored dag_jsonl input decodes")
    };

    let prepared = authored("Shuffle")
        .prepare("dag_jsonl")
        .expect("shuffle is a supported authored corpus draw");
    let window = prepared.t_star_window(Some(7));
    assert_eq!(window.sampling_strategy, GraphSamplingStrategy::Shuffle);
    assert_eq!(window.run_random_seed, 7);

    let error = authored("random")
        .prepare("dag_jsonl")
        .err()
        .expect("random replacement draws remain refused");
    assert!(
        error
            .to_string()
            .contains("requires sequential or shuffle root selection"),
        "{error}"
    );
}

/// A hosted acquisition policy replaces the graph load's ambient fetcher; the
/// native default keeps it. The end-to-end `.netrc` behavior is covered by
/// `dataset::fetch`'s hosted/native pair. The load also carries the policy
/// itself, which downstream loaders read for the cache-only route.
#[test]
fn graph_public_loads_apply_the_acquisition_policy_to_the_fetcher() {
    use crate::dataset::loader::{AcquisitionPolicy, DatasetSource, LoadConfig};

    let mut load = LoadConfig::new(DatasetSource::Url("https://example.test/x.json".into()));
    let ambient = Arc::clone(&load.fetcher);
    load.apply_acquisition(&AcquisitionPolicy::default());
    assert!(
        Arc::ptr_eq(&ambient, &load.fetcher),
        "the native policy keeps the ambient fetcher"
    );
    assert_eq!(
        load.acquisition,
        AcquisitionPolicy::default(),
        "the load carries the run's policy, not its own Network default"
    );

    let hosted = AcquisitionPolicy::Network {
        hf_endpoint: "http://mirror.invalid".to_owned(),
        remote_cache_dir: None,
        ambient_netrc: false,
    };
    load.apply_acquisition(&hosted);
    assert!(
        !Arc::ptr_eq(&ambient, &load.fetcher),
        "a hosted policy replaces the fetcher that would read .netrc"
    );
    assert_eq!(
        load.acquisition, hosted,
        "the load carries the hosted policy instead of the Network default"
    );
    assert_eq!(
        load.acquisition.hf_endpoint(),
        "http://mirror.invalid",
        "the load uses the injected authority instead of recapturing HF_ENDPOINT"
    );

    let cache_only = AcquisitionPolicy::CacheOnly {
        hf_endpoint: "http://mirror.invalid".to_owned(),
        hf_hub_cache: Some(std::path::PathBuf::from("/cache/hub")),
        remote_cache_dir: None,
    };
    load.apply_acquisition(&cache_only);
    assert_eq!(
        load.acquisition, cache_only,
        "a cache-only policy reaches the load's own acquisition field"
    );
}

/// The public single-file Hub source acquires under the caller's policy, not
/// the process-global `HF_HUB_OFFLINE` flag. A cache-only policy serves the
/// file from that policy's own hub cache and refuses a miss by name instead of
/// reaching the Hub.
#[test]
fn graph_public_hub_file_source_honors_a_cache_only_policy() {
    use crate::dataset::loader::AcquisitionPolicy;

    // `prepare_public` reads the route selector from the environment, so the
    // body runs in a child with a known-clean value. The Hub endpoint is
    // unreachable and the process-global offline flags are unset: only the
    // policy can keep acquisition off the network.
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::graph_public_hub_file_source_honors_a_cache_only_policy"
        ),
        &[
            ("HF_ENDPOINT", Some("http://127.0.0.1:9")),
            ("HF_HUB_OFFLINE", None),
            ("TRANSFORMERS_OFFLINE", None),
            ("HF_HOME", None),
            (aiperf_core::config::model::dataset::HF_ROUTE_ENV, None),
        ],
    ) {
        return;
    }

    const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";
    const PATH: &str = "glm-5.3-flash/public.dag.jsonl";
    let home = tempfile::tempdir().unwrap();
    let hub = home.path().join("hub");
    let repo = hub.join("datasets--ArtificialAnalysis--agentperf-v2");
    std::fs::create_dir_all(repo.join("refs")).unwrap();
    std::fs::write(repo.join("refs/main"), COMMIT).unwrap();
    let file = repo.join("snapshots").join(COMMIT).join(PATH);
    std::fs::create_dir_all(file.parent().unwrap()).unwrap();
    std::fs::write(&file, "{\"session_id\":\"a\",\"turns\":[]}\n").unwrap();

    let spec = |path: &str| -> PublicDatasetSpec {
        serde_json::from_value(json!({
            "name": "agentperf_v2",
            "format": "dag_jsonl",
            "sampling": "sequential",
            "source": {
                "type": "hugging_face_file",
                "dataset": "ArtificialAnalysis/agentperf-v2",
                "path": path
            }
        }))
        .expect("public single-file graph input decodes")
    };
    let policy = AcquisitionPolicy::CacheOnly {
        hf_endpoint: "http://127.0.0.1:9".to_owned(),
        hf_hub_cache: Some(hub.clone()),
        remote_cache_dir: None,
    };
    let prepared = futures::executor::block_on(prepare_public(spec(PATH), "dag_jsonl", &policy))
        .expect("the cached file resolves under a cache-only policy");
    assert!(
        matches!(&prepared.input.load.source, DatasetSource::Path(local) if local == &file),
        "the cached snapshot is read as a local file: {:?}",
        prepared.input.load.source
    );
    assert_eq!(
        prepared.input.load.acquisition, policy,
        "the prepared load carries the cache-only policy"
    );

    // A file that is not in the policy's cache fails closed. The endpoint is
    // unreachable, so a network attempt would surface a connection error
    // rather than this named miss.
    let Err(error) = futures::executor::block_on(prepare_public(
        spec("kimi-k3/public.dag.jsonl"),
        "dag_jsonl",
        &policy,
    )) else {
        panic!("an uncached file must not resolve under a cache-only policy");
    };
    let message = format!("{error:#}");
    assert!(
        message.contains("kimi-k3/public.dag.jsonl")
            && message.contains("cache-only acquisition policy"),
        "the refusal must name the file and the policy: {message}"
    );

    // No hub cache at all fails closed instead of falling back to the ambient
    // `HF_HOME`.
    let Err(error) = futures::executor::block_on(prepare_public(
        spec(PATH),
        "dag_jsonl",
        &AcquisitionPolicy::CacheOnly {
            hf_endpoint: "http://127.0.0.1:9".to_owned(),
            hf_hub_cache: None,
            remote_cache_dir: None,
        },
    )) else {
        panic!("a cache-only policy with no hub cache must fail closed");
    };
    let message = format!("{error:#}");
    assert!(
        message.contains("no resolvable Hugging Face cache")
            && message.contains("cache-only acquisition policy"),
        "{message}"
    );
}

/// A network policy keeps the existing single-file route: with the file in the
/// policy-selected mirror cache, ambient `HF_ENDPOINT` unset, and the Hub
/// offline, preparation still resolves it without contacting the network.
///
/// The network route hands the blocking hf-hub lookup to Tokio's blocking pool
/// (`fetch_dataset_file`'s `spawn_blocking`), as every production caller runs
/// inside a Tokio runtime, so this test must too: a runtime-less
/// executor panics with "there is no reactor running" before the cache is read.
#[tokio::test]
async fn graph_public_hub_file_source_network_policy_keeps_the_cached_route() {
    use crate::dataset::loader::AcquisitionPolicy;

    const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";
    const PATH: &str = "glm-5.3-flash/public.dag.jsonl";
    let home = tempfile::tempdir().unwrap();
    let repo = crate::dataset::huggingface::hf_hub_cache_path_for_endpoint(
        &home.path().join("hub"),
        "http://127.0.0.1:9",
    )
    .join("datasets--ArtificialAnalysis--agentperf-v2");
    std::fs::create_dir_all(repo.join("refs")).unwrap();
    std::fs::write(repo.join("refs/main"), COMMIT).unwrap();
    let file = repo.join("snapshots").join(COMMIT).join(PATH);
    std::fs::create_dir_all(file.parent().unwrap()).unwrap();
    std::fs::write(&file, "{\"session_id\":\"a\",\"turns\":[]}\n").unwrap();
    let home_path = home.path().to_str().unwrap().to_owned();
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::graph_public_hub_file_source_network_policy_keeps_the_cached_route"
        ),
        &[
            ("HF_HOME", Some(home_path.as_str())),
            ("HF_HUB_OFFLINE", Some("1")),
            ("HF_ENDPOINT", None),
            ("HF_TOKEN", None),
            ("HUGGING_FACE_HUB_TOKEN", None),
            (aiperf_core::config::model::dataset::HF_ROUTE_ENV, None),
        ],
    ) {
        return;
    }

    let spec: PublicDatasetSpec = serde_json::from_value(json!({
        "name": "agentperf_v2",
        "format": "dag_jsonl",
        "sampling": "sequential",
        "source": {
            "type": "hugging_face_file",
            "dataset": "ArtificialAnalysis/agentperf-v2",
            "path": PATH
        }
    }))
    .expect("public single-file graph input decodes");
    let prepared = prepare_public(
        spec,
        "dag_jsonl",
        &AcquisitionPolicy::Network {
            hf_endpoint: "http://127.0.0.1:9".to_owned(),
            remote_cache_dir: None,
            ambient_netrc: true,
        },
    )
    .await
    .expect("the cached file resolves under a network policy");
    let DatasetSource::Path(local) = &prepared.input.load.source else {
        panic!("the single-file source becomes a local path");
    };
    assert!(
        local.ends_with(format!("snapshots/{COMMIT}/{PATH}")),
        "{}",
        local.display()
    );
    assert_eq!(
        std::fs::read(local).unwrap(),
        b"{\"session_id\":\"a\",\"turns\":[]}\n"
    );
    assert_eq!(
        prepared.input.load.acquisition.hf_endpoint(),
        "http://127.0.0.1:9",
        "the graph load retains the policy's injected mirror with ambient HF_ENDPOINT unset"
    );
}

#[test]
fn selected_dataset_imported_agent_request_owns_the_custody_predicate() {
    // An agent_recording file dataset with an imported source format selects
    // the controller-custodied delivery.
    let imported = Dataset::File(
        serde_json::from_value::<aiperf_core::config::model::dataset::FileDataset>(json!({
            "path": "/tmp/sessions",
            "format": "agent_recording",
            "sampling": "sequential",
            "options": {},
            "graph": {
                "source_format": "codex",
                "execute_tools": false,
                "container_stop_timeout_seconds": 5.0,
                "session_close_grace_seconds": 1.0,
                "emit_warmup": false,
                "resume": false,
            },
        }))
        .expect("decode imported-session dataset"),
    );
    assert!(
        selected_dataset_imported_agent_request(&imported)
            .expect("predicate evaluates")
            .is_some(),
        "agent_recording with an imported source format is controller-custodied"
    );

    // A file dataset of another format is not: only the imported
    // recorded-agent selection is custodied.
    let plain = Dataset::File(
        serde_json::from_value::<aiperf_core::config::model::dataset::FileDataset>(json!({
            "path": "/tmp/trace.jsonl",
            "format": "dag_jsonl",
            "sampling": "sequential",
            "options": {},
        }))
        .expect("decode plain file dataset"),
    );
    assert!(
        selected_dataset_imported_agent_request(&plain)
            .expect("predicate evaluates")
            .is_none(),
        "a non-agent_recording dataset is not controller-custodied"
    );
}
