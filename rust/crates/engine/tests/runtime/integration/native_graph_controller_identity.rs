// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Scripted controller credits through Application's real graph and JSONL publishers.
//! Reuses the selected-output controller lane's command/return handshake and the
//! live-handoff suite's DistributedExecutionHooks injection, not a model of graph identity.
//! No real controller issuer, network, artifact merge, or warmup handoff is exercised.
//! An excluded, credit-driven warmup phase is scripted ahead of profiling in one test; it
//! has a session budget and no cache-pressure/lane-prime recycle, so it stashes no handoff
//! and profiling stays on the fresh `plan_for` path.

use std::cell::RefCell;
use std::collections::{BTreeSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use aiperf_core::protocol::protocol_dto::ArtifactSpec;
use aiperf_engine::capture::execute::worker_group_live::WORKER_GROUP_ENV_LOCK;
use aiperf_engine::kernel::distributed_hooks::{
    DistributedExecutionHooks, DistributedRecordsShipper, DistributedWorkerGroupLiveSink,
    WorkerGroupPhaseSignal,
};
use aiperf_engine::kernel::event_writer::Sequencer;
use aiperf_engine::runtime::application::{Application, EnvelopeV2, OperationV2};
use aiperf_engine::runtime::extensions::{
    AIPerfRegistry, AIPerfRegistryFactory, BuiltinAIPerfRegistryFactory, ExtensionError,
};
use aiperf_workloads::graph::tstar::{PermutationDraw, sampler_shuffle_seed};
use aiperf_workloads::routing::events::CreditReturnKind;
use aiperf_workloads::routing::ids::{CorrelationId, CreditId};
use aiperf_workloads::scheduling::credit_work::{
    ControllerCredit, ControllerWorkCommand, CreditWorkSource, WorkerCreditEvent,
};
use serde_json::{Value, json};

use crate::runtime_integration::native_graph_fixtures::seeded_document;

/// Credit ids of the excluded warmup phase, disjoint from the profiling `100 + index` ids.
const WARMUP_CREDIT_BASE: u64 = 500;

#[derive(Debug)]
struct ControllerScript {
    order: Vec<u64>,
    /// Release the next credit only after the previous trace returns.
    staggered: bool,
    dispatch_base: u64,
    /// Phase-local credit indices issued, in this order, through an excluded credit-driven
    /// warmup that is authored phase 0. Empty means profiling is the only phase.
    warmup: Vec<u64>,
    /// Authored phase index of the profiling credits: 0, or 1 after `warmup`.
    profiling_phase: u32,
    /// Wire `conversation_index` for a phase-local credit index. A graph credit's template
    /// and identity come from `phase_credit_index`, so this must never reach published ids.
    conversation_index: fn(u64) -> u64,
    /// WEKA correlations include the authored node coordinate, unlike the DAG fixture.
    recorded_chain: bool,
    returned: Mutex<Vec<u64>>,
    warmup_returned: Mutex<Vec<u64>>,
}

impl ControllerScript {
    fn new(order: Vec<u64>, staggered: bool, dispatch_base: u64) -> Self {
        Self {
            order,
            staggered,
            dispatch_base,
            warmup: vec![],
            profiling_phase: 0,
            conversation_index: |index| 70_000 + index,
            recorded_chain: false,
            returned: Mutex::new(vec![]),
            warmup_returned: Mutex::new(vec![]),
        }
    }
}

struct ScriptedLane {
    script: Arc<ControllerScript>,
    pending: RefCell<VecDeque<ControllerWorkCommand>>,
    remaining: RefCell<VecDeque<u64>>,
    warmup_remaining: RefCell<VecDeque<u64>>,
    /// Phases already started; heartbeat retransmits of a Ready must not restart one.
    begun: RefCell<BTreeSet<u32>>,
    wake: tokio::sync::Notify,
}

impl ScriptedLane {
    fn enqueue(&self, command: ControllerWorkCommand) {
        self.pending.borrow_mut().push_back(command);
        self.wake.notify_one();
    }

    fn issue_next(&self, warmup: bool) {
        let queue = if warmup {
            &self.warmup_remaining
        } else {
            &self.remaining
        };
        if let Some(index) = queue.borrow_mut().pop_front() {
            // Run-global transport ordinals continue across phases, unlike `phase_credit_index`.
            let (credit, label, ledger_offset) = if warmup {
                (WARMUP_CREDIT_BASE + index, "warmup", 0)
            } else {
                (100 + index, "controller", self.script.warmup.len() as u64)
            };
            self.enqueue(ControllerWorkCommand::Credit(Box::new(ControllerCredit {
                execution_phase: u32::from(!warmup && !self.script.warmup.is_empty()),
                profiling: !warmup,
                cache_bust: None,
                credit: CreditId(credit),
                x_correlation_id: CorrelationId::from(format!("{label}-credit-{index}")),
                conversation_index: (self.script.conversation_index)(index),
                turn_index: 0,
                is_final_turn: true,
                // Deliberately distinct from the phase-local identity coordinate.
                dispatch_ordinal: self.script.dispatch_base + ledger_offset + index,
                phase_credit_index: index,
                dispatched_utc_ns: None,
                agentic: None,
                graph_loop: None,
            })));
        }
    }
}

#[async_trait::async_trait(?Send)]
impl CreditWorkSource for ScriptedLane {
    async fn recv(&self) -> anyhow::Result<Option<ControllerWorkCommand>> {
        loop {
            if let Some(command) = self.pending.borrow_mut().pop_front() {
                return Ok(Some(command));
            }
            self.wake.notified().await;
        }
    }

    async fn report(&self, event: WorkerCreditEvent) -> anyhow::Result<()> {
        match event {
            WorkerCreditEvent::GraphPhaseReady { phase } => {
                if !self.begun.borrow_mut().insert(phase) {
                    return Ok(());
                }
                // Phases start in authored order: excluded warmup (if any), then profiling.
                assert_eq!(self.begun.borrow().len(), phase as usize + 1);
                let warmup = !self.script.warmup.is_empty() && phase == 0;
                assert!(
                    warmup || phase == self.script.profiling_phase,
                    "unscripted graph phase {phase}"
                );
                self.enqueue(ControllerWorkCommand::BeginGraphPhase { phase });
                let count = if warmup {
                    self.script.warmup.len()
                } else if self.script.staggered {
                    1
                } else {
                    self.script.order.len()
                };
                for _ in 0..count {
                    self.issue_next(warmup);
                }
            }
            WorkerCreditEvent::Return { credit, kind, .. } => {
                assert_eq!(kind, CreditReturnKind::Normal, "credit={credit:?}");
                if credit.0 >= WARMUP_CREDIT_BASE {
                    let count = {
                        let mut returned = self.script.warmup_returned.lock().unwrap();
                        returned.push(credit.0 - WARMUP_CREDIT_BASE);
                        returned.len()
                    };
                    if count == self.script.warmup.len() {
                        self.enqueue(ControllerWorkCommand::PhaseComplete { phase: 0 });
                    }
                    return Ok(());
                }
                let count = {
                    let mut returned = self.script.returned.lock().unwrap();
                    returned.push(credit.0.checked_sub(100).unwrap());
                    returned.len()
                };
                if count == self.script.order.len() {
                    self.enqueue(ControllerWorkCommand::PhaseComplete {
                        phase: self.script.profiling_phase,
                    });
                } else if self.script.staggered {
                    self.issue_next(false);
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn worker_slots(&self) -> u32 {
        1
    }
}

#[derive(Debug)]
struct Hooks(Arc<ControllerScript>);

#[async_trait::async_trait(?Send)]
impl DistributedExecutionHooks for Hooks {
    async fn ship_artifacts_if_enabled(
        &self,
        _: &Path,
        _: &ArtifactSpec,
        _: &[PathBuf],
    ) -> anyhow::Result<()> {
        Ok(())
    }
    fn records_shipper_from_env(
        &self,
    ) -> anyhow::Result<Option<Box<dyn DistributedRecordsShipper>>> {
        Ok(None)
    }
    fn worker_group_live_sink_from_env(
        &self,
        _: &str,
    ) -> anyhow::Result<Option<Arc<dyn DistributedWorkerGroupLiveSink>>> {
        Ok(None)
    }
    fn controller_resolved_tokenizer_repository(&self, _: &str) -> Option<String> {
        None
    }
    async fn await_controller_phase_advance(&self, _: &str) -> anyhow::Result<()> {
        Ok(())
    }
    async fn send_controller_phase_signal(
        &self,
        _: &str,
        _: WorkerGroupPhaseSignal,
    ) -> anyhow::Result<()> {
        Ok(())
    }
    async fn connect_credit_work_source(
        &self,
        slots: u32,
    ) -> anyhow::Result<Option<Rc<dyn CreditWorkSource>>> {
        assert_eq!(slots, 1);
        Ok(Some(Rc::new(ScriptedLane {
            script: self.0.clone(),
            pending: RefCell::new(VecDeque::new()),
            remaining: RefCell::new(self.0.order.iter().copied().collect()),
            warmup_remaining: RefCell::new(self.0.warmup.iter().copied().collect()),
            begun: RefCell::new(BTreeSet::new()),
            wake: tokio::sync::Notify::new(),
        })))
    }
}

struct RegistryFactory(Arc<ControllerScript>);
impl AIPerfRegistryFactory for RegistryFactory {
    fn build(&self) -> Result<AIPerfRegistry, ExtensionError> {
        let mut registry = BuiltinAIPerfRegistryFactory.build()?;
        registry
            .register_distributed_hooks(Arc::new(Hooks(self.0.clone())))
            .map_err(|error| ExtensionError::rejected(error.to_string()))?;
        Ok(registry)
    }
}

/// Restored before releasing the environment lock, including on assertion failure.
struct GroupEnvironment(Vec<(&'static str, Option<std::ffi::OsString>)>);
impl GroupEnvironment {
    fn set(id: u32, count: u32) -> Self {
        use aiperf_core::model::distributed::{WORKER_GROUP_COUNT_ENV, WORKER_GROUP_ID_ENV};
        let previous =
            [WORKER_GROUP_ID_ENV, WORKER_GROUP_COUNT_ENV].map(|key| (key, std::env::var_os(key)));
        // SAFETY: this test holds WORKER_GROUP_ENV_LOCK inside an isolated child.
        unsafe {
            std::env::set_var(WORKER_GROUP_ID_ENV, id.to_string());
            std::env::set_var(WORKER_GROUP_COUNT_ENV, count.to_string());
        }
        Self(previous.into())
    }
}
impl Drop for GroupEnvironment {
    fn drop(&mut self) {
        // SAFETY: the caller's environment lock outlives this guard.
        unsafe {
            for (key, value) in &self.0 {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
struct PublishedIdentity {
    x_request_id: String,
    session_num: u64,
    turn_index: u64,
    conversation_id: String,
    x_correlation_id: String,
}

fn identity_field(id: &PublishedIdentity, field: usize) -> &str {
    [
        id.x_request_id.as_str(),
        id.conversation_id.as_str(),
        id.x_correlation_id.as_str(),
    ][field]
}

/// Every parsed row of one publisher, split by the phase that produced it.
#[derive(Debug)]
struct Published {
    /// Rows of the excluded warmup phase (authored phase 0), if one was scripted.
    warmup: Vec<PublishedIdentity>,
    profiling: Vec<PublishedIdentity>,
}

/// Fresh controller instances are named `phase-<P>::<template>::instance-<phase_credit_index>`,
/// and that name is the published `conversation_id`. Returns the template component.
///
/// Pins the ordinal to the published `session_num`: a `plan_for(
/// phase_credit_index, name_ordinal, credit)` call passing `credit.conversation_index` as
/// `name_ordinal` would leave the draw and `report_session_num` on `phase_credit_index`
/// but mint `instance-<conversation_index>`. Scrambled maps yield `instance-2004`
/// etc. against session numbers 0..3. This direct suffix pin also rejects a
/// uniform `70_000 + index` relabelling.
fn template_of(id: &PublishedIdentity, phase: u32) -> &str {
    id.conversation_id
        .strip_prefix(&format!("phase-{phase}::"))
        .and_then(|rest| rest.strip_suffix(&format!("::instance-{}", id.session_num)))
        .filter(|template| !template.is_empty())
        .unwrap_or_else(|| {
            panic!(
                "conversation_id {:?} is not phase-{phase}::<template>::instance-{}",
                id.conversation_id, id.session_num
            )
        })
}

fn check_identities(
    path: &Path,
    phase: u32,
    identities: &mut [PublishedIdentity],
    sessions: &[u64],
    recorded_chain: bool,
) {
    identities.sort_by_key(|id| (id.session_num, id.turn_index));
    let mut expected = sessions
        .iter()
        .flat_map(|&session| (0..3).map(move |turn| (session, turn)))
        .collect::<Vec<_>>();
    expected.sort_unstable();
    assert_eq!(
        identities
            .iter()
            .map(|id| (id.session_num, id.turn_index))
            .collect::<Vec<_>>(),
        expected,
        "every node of every controller credit must be published exactly once in phase {phase}: {path:?}"
    );
    assert_eq!(
        identities
            .iter()
            .map(|id| &id.x_request_id)
            .collect::<BTreeSet<_>>()
            .len(),
        identities.len(),
        "duplicate request id in {path:?}"
    );
    assert_eq!(
        identities
            .iter()
            .map(|id| &id.conversation_id)
            .collect::<BTreeSet<_>>()
            .len(),
        sessions.len(),
        "different credits must not collapse conversation identity: {path:?}"
    );
    assert_eq!(
        identities
            .iter()
            .map(|id| &id.x_correlation_id)
            .collect::<BTreeSet<_>>()
            .len(),
        if recorded_chain {
            identities.len()
        } else {
            sessions.len()
        },
        "DAG correlations identify a trace; WEKA correlations also identify its node: {path:?}"
    );
    for turns in identities.as_chunks::<3>().0 {
        assert!(
            turns
                .iter()
                .all(|turn| turn.conversation_id == turns[0].conversation_id
                    && (recorded_chain || turn.x_correlation_id == turns[0].x_correlation_id)),
            "this chain must retain its conversation/correlation identity: {path:?}"
        );
    }
    // The fresh path's namespace: phase-qualified, ordinal == phase-local session_num, and
    // never a run-global ledger ordinal or the wire conversation_index.
    for id in identities.iter() {
        let template = template_of(id, phase);
        let expected = if recorded_chain {
            format!("{}:{template}:{}", id.conversation_id, id.turn_index)
        } else {
            format!("{}:{template}", id.conversation_id)
        };
        assert_eq!(
            id.x_correlation_id, expected,
            "correlation must retain the source identity and authored node coordinate: {id:?}"
        );
    }
    println!("published {} phase {phase}: {identities:?}", path.display());
}

fn published_ids(path: &Path, script: &ControllerScript) -> Published {
    let text = fs::read_to_string(path).unwrap();
    let mut warmup = vec![];
    let mut profiling = vec![];
    for line in text.lines() {
        let row: Value = serde_json::from_str(line).unwrap();
        assert!(row["error"].is_null(), "{path:?}: {row}");
        let metadata = &row["metadata"];
        let (phase, rows) = match metadata["phase_kind"].as_str().unwrap() {
            "profiling" => (script.profiling_phase, &mut profiling),
            "warmup" if !script.warmup.is_empty() => (0, &mut warmup),
            kind => panic!("unscripted {kind} row in {path:?}: {row}"),
        };
        assert_eq!(
            metadata["phase_index"].as_u64(),
            Some(u64::from(phase)),
            "{path:?}: {row}"
        );
        let field = |key: &str| {
            let value = metadata[key].as_str().unwrap();
            assert!(!value.is_empty(), "{path:?}: missing {key}: {row}");
            value.to_owned()
        };
        rows.push(PublishedIdentity {
            x_request_id: field("x_request_id"),
            session_num: metadata["session_num"].as_u64().unwrap(),
            turn_index: metadata["turn_index"].as_u64().unwrap(),
            conversation_id: field("conversation_id"),
            x_correlation_id: field("x_correlation_id"),
        });
    }
    let mut sessions = script.order.clone();
    sessions.sort_unstable();
    check_identities(
        path,
        script.profiling_phase,
        &mut profiling,
        &sessions,
        script.recorded_chain,
    );
    let mut warmup_sessions = script.warmup.clone();
    warmup_sessions.sort_unstable();
    check_identities(
        path,
        0,
        &mut warmup,
        &warmup_sessions,
        script.recorded_chain,
    );
    Published { warmup, profiling }
}

fn execute_script(document: &Value, artifacts: &Path, script: ControllerScript) -> Published {
    assert!(
        !artifacts.exists(),
        "each execution must own a fresh output directory"
    );
    let script = Arc::new(script);
    let app = Application::new(
        format!("blake3:{}", "a".repeat(64)),
        &RegistryFactory(script.clone()),
        aiperf_engine::runtime::execution_factories::native_execution_factories(),
        Arc::new(
            aiperf_workloads::input::graph_input::BuiltinRunnerGraphInputAdapterResolver::new(),
        ),
        Arc::new(
            aiperf_workloads::input::dataset_input::BuiltinRunnerDatasetInputAdapterResolver::new(),
        ),
        Arc::new(
            aiperf_core::protocol::sidecar_input::BuiltinRunnerSidecarInputAdapterResolver::new(),
        ),
    )
    .unwrap();
    let mut document = document.clone();
    document["artifact_dir"] = json!(artifacts);
    let result = app.handle_v2(
        EnvelopeV2 {
            protocol_version: 2,
            operation: OperationV2::Execute,
            run: serde_json::from_value(document).unwrap(),
        },
        &Sequencer::new(),
        None,
    );
    assert_eq!(result.exit_code, 0, "{:?}", result.response);
    for (returned, expected, phase) in [
        (&script.returned, &script.order, "profiling"),
        (&script.warmup_returned, &script.warmup, "warmup"),
    ] {
        let mut returned = returned.lock().unwrap().clone();
        let mut expected = expected.clone();
        returned.sort_unstable();
        expected.sort_unstable();
        assert_eq!(
            returned, expected,
            "controller path must execute and settle every scripted {phase} credit"
        );
    }
    let records = published_ids(&artifacts.join("records.jsonl"), &script);
    let raw = published_ids(&artifacts.join("raw.jsonl"), &script);
    assert_eq!(
        records.warmup, raw.warmup,
        "both publishers must carry identical warmup fields"
    );
    assert_eq!(
        records.profiling, raw.profiling,
        "both publishers must carry identical fields"
    );
    for (field, name) in ["x_request_id", "conversation_id", "x_correlation_id"]
        .into_iter()
        .enumerate()
    {
        let profiling = records
            .profiling
            .iter()
            .map(|id| identity_field(id, field))
            .collect::<BTreeSet<_>>();
        assert!(
            records
                .warmup
                .iter()
                .all(|id| !profiling.contains(identity_field(id, field))),
            "excluded warmup and profiling must not share {name}"
        );
    }
    records
}

fn execute(
    document: &Value,
    artifacts: &Path,
    order: Vec<u64>,
    staggered: bool,
    dispatch_base: u64,
) -> Vec<PublishedIdentity> {
    execute_script(
        document,
        artifacts,
        ControllerScript::new(order, staggered, dispatch_base),
    )
    .profiling
}

#[test]
fn controller_credit_graph_identities_repeat_in_published_artifacts() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::controller_credit_graph_identities_repeat_in_published_artifacts"
        ),
        &[],
    ) {
        return;
    }
    let _lock = WORKER_GROUP_ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    // Optional evidence retention still allocates a unique directory on every invocation.
    let temporary = match std::env::var_os("AIPERF_CONTROLLER_E2E_EVIDENCE") {
        Some(parent) => tempfile::Builder::new()
            .prefix("controller-identity-")
            .tempdir_in(parent)
            .unwrap(),
        None => tempfile::tempdir().unwrap(),
    };
    let root = temporary.path().to_owned();
    if std::env::var_os("AIPERF_CONTROLLER_E2E_EVIDENCE").is_some() {
        let _ = temporary.keep();
    }
    let mut document = seeded_document(&root);
    document["cfg"]["runtime"]["dispatch"] = json!("centralized");
    document["cfg"]["phases"][0]["sessions"] = json!(4);
    document["cfg"]["phases"][0]["concurrency"] = json!(2);
    let first;
    {
        let _env = GroupEnvironment::set(0, 1);
        first = execute(
            &document,
            &root.join("first"),
            vec![0, 1, 2, 3],
            false,
            10_000,
        );
        let repeated = execute(
            &document,
            &root.join("repeated"),
            vec![0, 1, 2, 3],
            false,
            10_000,
        );
        assert_eq!(
            first, repeated,
            "the same controller-credit document must repeat all four identity fields"
        );
        let uneven = execute(
            &document,
            &root.join("staggered"),
            vec![3, 1, 0, 2],
            true,
            20_000,
        );
        assert_eq!(
            first, uneven,
            "credit order, return-gated arrival and run-global dispatch ordinals must not enter identity"
        );
    }
    // These are real worker-group partitions executing sequentially through the
    // same hook seam, not a live controller/router or controller artifact merge.
    for (label, orders) in [
        ("placed", [vec![0, 2, 3], vec![1]]),
        ("reassigned", [vec![2], vec![3, 1, 0]]),
    ] {
        let mut combined = vec![];
        for (group, order) in orders.into_iter().enumerate() {
            let _env = GroupEnvironment::set(group as u32, 2);
            combined.extend(execute(
                &document,
                &root.join(format!("{label}-group-{group}")),
                order,
                true,
                30_000,
            ));
        }
        combined.sort_by_key(|id| (id.session_num, id.turn_index));
        assert_eq!(
            first, combined,
            "multi-group placement must not change any published identity: {label}"
        );
    }
}

const TEMPLATES: [&str; 2] = ["alpha-chain", "beta-chain"];

/// One three-request WEKA chain (each request extends the previous hash-id prefix).
fn weka_trace(name: &str, first_hash: u64) -> Value {
    let request = |t: f64, input: u64, blocks: u64| {
        json!({"t": t, "type": "s", "model": "mock", "in": input, "out": 1,
            "hash_ids": (first_hash..first_hash + blocks).collect::<Vec<_>>(),
            "api_time": 0.001})
    };
    json!({
        "id": name, "models": ["mock"], "block_size": 16, "hash_id_scope": "local",
        "tool_tokens": 0, "system_tokens": 0,
        "requests": [request(0.0, 32, 2), request(0.01, 48, 3), request(0.02, 64, 4)]
    })
}

/// Two authored recorded (WEKA) templates drawn with `shuffle`, an excluded credit-driven
/// warmup (authored phase 0, two sessions) and four profiling sessions (authored phase 1) on
/// the centralized lane. `dag_jsonl` cannot do this: its draw is hard-wired sequential.
fn two_template_document(root: &Path, random_seed: u64) -> Value {
    let mut document = seeded_document(root);
    let dataset = root.join("weka-traces.jsonl");
    fs::write(
        &dataset,
        format!(
            "{}\n{}\n",
            weka_trace(TEMPLATES[0], 1),
            weka_trace(TEMPLATES[1], 101)
        ),
    )
    .unwrap();
    document["random_seed"] = json!(random_seed);
    document["cfg"]["runtime"]["dispatch"] = json!("centralized");
    document["cfg"]["replay_engine"] = json!("graph");
    // Recorded gaps are real waits under the clock the WEKA handoff suite also uses.
    document["cfg"]["transport"]["clock"] = json!("real");
    document["cfg"]["artifacts"] = json!({"trace": false, "inputs_path": "inputs.json",
        "records_path": "records.jsonl", "raw_path": "raw.jsonl"});
    // Neutral synthesis; a [0, 0] trajectory window disables t* priming, so no handoff exists.
    document["cfg"]["datasets"] = json!([{
        "type": "file", "path": dataset, "format": "weka_trace",
        "sampling": "sequential", "options": {},
        "synthesis": {"allow_dataset_wrap": true, "speedup_ratio": 1.0,
            "prefix_len_multiplier": 1.0, "prefix_root_multiplier": 1,
            "prompt_len_multiplier": 1.0, "output_len_multiplier": 1.0,
            "trajectory_start_min_ratio": 0.0, "trajectory_start_max_ratio": 0.0,
            "dataset_sampling_strategy": "shuffle"}
    }]);
    // A session budget with no cache-pressure/lane-prime makes the warmup credit-driven, not a
    // directive, and it stashes no handoff: profiling must take the fresh path.
    document["cfg"]["phases"] = json!([
        {"type": "concurrency", "name": "warmup", "kind": "warmup", "concurrency": 2,
         "sessions": 2, "exclude_from_results": true, "seamless": false},
        {"type": "concurrency", "name": "profiling", "kind": "profiling", "concurrency": 2,
         "sessions": 4, "exclude_from_results": false, "seamless": false}
    ]);
    document
}

/// Even wire `conversation_index` values that neither equal nor monotonically follow the
/// phase-local credit index.
fn scrambled_even(index: u64) -> u64 {
    const SCRAMBLE: [u64; 4] = [2, 0, 3, 1];
    2 * (1_000 + 4 * (index / 4) + SCRAMBLE[(index % 4) as usize])
}

/// The adjacent odd value: the same shuffle pass, opposite offset.
fn scrambled_odd(index: u64) -> u64 {
    scrambled_even(index) + 1
}

fn same_as_index(index: u64) -> u64 {
    index
}

/// Template equality across sessions must be exactly equality of `draw.index(phase_credit_index)`.
fn assert_template_draw(identities: &[PublishedIdentity], phase: u32, draw: &PermutationDraw) {
    let templates = identities
        .chunks(3)
        .enumerate()
        .map(|(index, turns)| {
            assert_eq!(turns[0].session_num, index as u64, "{turns:?}");
            template_of(&turns[0], phase)
        })
        .collect::<Vec<_>>();
    for (left, a) in templates.iter().enumerate() {
        for (right, b) in templates.iter().enumerate() {
            assert_eq!(
                a == b,
                draw.index(left as u64, 2) == draw.index(right as u64, 2),
                "phase {phase} sessions {left}/{right} templates {a:?}/{b:?} must follow \
                 the draw over phase_credit_index"
            );
        }
    }
    for template in TEMPLATES {
        assert!(
            templates
                .iter()
                .any(|published| published.contains(template)),
            "phase {phase} never drew authored template {template}: {templates:?}"
        );
    }
}

#[test]
fn controller_credit_template_draw_ignores_conversation_index_after_excluded_phase() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::controller_credit_template_draw_ignores_conversation_index_after_excluded_phase"
        ),
        &[],
    ) {
        return;
    }
    let _lock = WORKER_GROUP_ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let temporary = match std::env::var_os("AIPERF_CONTROLLER_E2E_EVIDENCE") {
        Some(parent) => tempfile::Builder::new()
            .prefix("controller-shuffle-")
            .tempdir_in(parent)
            .unwrap(),
        None => tempfile::tempdir().unwrap(),
    };
    let root = temporary.path().to_owned();
    if std::env::var_os("AIPERF_CONTROLLER_E2E_EVIDENCE").is_some() {
        let _ = temporary.keep();
    }
    // The run's real draw is `shuffle(sampler_shuffle_seed(random_seed))` over two templates.
    // Pick the first seed whose second pass is the reverse of its first (draw(0) != draw(2)),
    // so the actual order differs from the sequential `x % 2` alternation and a regression to
    // sequential selection cannot pass.
    let random_seed = (17..=256)
        .find(|&seed| {
            let draw = PermutationDraw::shuffle(sampler_shuffle_seed(seed));
            draw.index(0, 2) != draw.index(2, 2)
        })
        .expect("bounded seed set must contain a shuffle that reverses its second epoch");
    let draw = PermutationDraw::shuffle(sampler_shuffle_seed(random_seed));
    let document = two_template_document(&root, random_seed);

    // Non-vacuity of the fixture itself. Within one shuffle pass the two offsets are
    // complementary, so substituting the even or odd scrambled value selects opposite
    // templates, one of which differs from the real draw; the values neither equal nor
    // follow the index.
    for index in 0..4 {
        let (even, odd) = (scrambled_even(index), scrambled_odd(index));
        assert_ne!(draw.index(even, 2), draw.index(odd, 2));
        assert!(
            draw.index(even, 2) != draw.index(index, 2)
                || draw.index(odd, 2) != draw.index(index, 2)
        );
        assert!(even != index && odd != index);
    }
    assert!((0..3).any(|index| scrambled_even(index + 1) < scrambled_even(index)));
    assert_ne!(draw.index(0, 2), draw.index(1, 2));

    let _env = GroupEnvironment::set(0, 1);
    // Equivalent executions differing only in wire conversation_index, run-global dispatch
    // base (mixed parity, so a stale ledger coordinate would also flip the draw), arrival order
    // and return gating. The identity map is the phase-local index, so it is mutation-blind.
    let [identity, even, odd] = [
        (
            "index",
            same_as_index as fn(u64) -> u64,
            10_000,
            vec![0, 1, 2, 3],
            vec![0, 1],
            false,
        ),
        (
            "even",
            scrambled_even,
            20_001,
            vec![3, 1, 0, 2],
            vec![1, 0],
            true,
        ),
        (
            "odd",
            scrambled_odd,
            30_003,
            vec![2, 0, 3, 1],
            vec![0, 1],
            true,
        ),
    ]
    .map(
        |(label, conversation_index, dispatch_base, order, warmup, staggered)| {
            execute_script(
                &document,
                &root.join(label),
                ControllerScript {
                    warmup,
                    profiling_phase: 1,
                    conversation_index,
                    recorded_chain: true,
                    ..ControllerScript::new(order, staggered, dispatch_base)
                },
            )
        },
    );
    assert_eq!(identity.warmup.len(), 2 * 3, "excluded warmup rows");
    assert_eq!(identity.profiling.len(), 4 * 3, "profiling rows");
    for (label, run) in [("even", &even), ("odd", &odd)] {
        assert_eq!(
            identity.warmup, run.warmup,
            "conversation_index must not enter excluded-phase identity or template draw: {label}"
        );
        assert_eq!(
            identity.profiling, run.profiling,
            "conversation_index must not enter profiling identity or template draw: {label}"
        );
    }
    for run in [&identity, &even, &odd] {
        // Fresh phase-1 names with restarted phase-local ordinals, and the draw's templates.
        assert_template_draw(&run.warmup, 0, &draw);
        assert_template_draw(&run.profiling, 1, &draw);
        // Pinned independently of `draw`: pass 0 is [a, b] and, by seed choice, pass 1 is
        // [b, a]; sequential selection would instead give a, b, a, b.
        let template = |index: usize| template_of(&run.profiling[index * 3], 1);
        assert_ne!(template(0), template(1));
        assert_eq!(template(1), template(2));
        assert_eq!(template(0), template(3));
    }
}
