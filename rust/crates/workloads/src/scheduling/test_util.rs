// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Test-only prepared conversation sources over the live dataset path, shared
//! by the scheduling runtime suites and by every higher crate that drives a
//! scheduled workload in its tests.

#![cfg(any(test, feature = "test-util"))]
#![expect(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "test-util fixtures: a fixture that cannot be built fails its test loudly"
)]

use crate::multiturn::{
    ConversationSource, NativeDatasetConversationSource, PreparedEndpointTableResolver,
    PreparedTurnEndpointResolver, prepare_resident_dataset,
};
use aiperf_core::model::exchange::credit::PreparedEndpointReference;

/// Build a conversation source over the live native dataset + prepared chat
/// endpoint path from inline `multi_turn` conversation JSON.
pub(crate) async fn build_prepared_source(
    conversations: serde_json::Value,
    model: &str,
    output_tokens: usize,
) -> Box<dyn ConversationSource> {
    use crate::dataset::loaders::LoaderRegistry;
    use crate::dataset::loaders::compose::ComposeConfig;
    use crate::dataset::{DatasetSource, LoadConfig};
    use aiperf_core::endpoints::{EndpointRegistry, PreparedEndpointTable, RawEndpointConfig};
    use aiperf_core::registry::EndpointId;
    use aiperf_core::rng::RngRoot;
    use aiperf_core::tokenizers::TiktokenTokenizer;
    let dataset = LoaderRegistry::with_core_formats()
        .unwrap()
        .build_dataset(
            Some("multi_turn"),
            &LoadConfig::new(DatasetSource::Inline(conversations)),
            &ComposeConfig::new(model, RngRoot::new(Some(1))),
            &TiktokenTokenizer::builtin(),
        )
        .await
        .unwrap();
    let registry = EndpointRegistry::builtin().unwrap();
    let endpoint_id = EndpointId::new("chat").unwrap();
    let endpoint = registry
        .prepare(
            &endpoint_id,
            RawEndpointConfig {
                streaming: true,
                use_server_token_count: true,
                ..RawEndpointConfig::default()
            },
        )
        .unwrap();
    let mut table = PreparedEndpointTable::new();
    let key = table.push(endpoint).unwrap();
    let reference = PreparedEndpointReference { key, endpoint_id };
    let resolver: std::rc::Rc<dyn PreparedTurnEndpointResolver> = std::rc::Rc::new(
        PreparedEndpointTableResolver::single(std::rc::Rc::new(table), reference).unwrap(),
    );
    let resident = prepare_resident_dataset(
        dataset,
        resolver.as_ref(),
        model,
        &crate::multiturn::DEFAULT_RESIDENT_DATASET_LOWERER,
    )
    .unwrap();
    Box::new(
        NativeDatasetConversationSource::sequential_with_prepared_resolver(
            crate::dataset::ResidentDatasetView::full(resident),
            model,
            output_tokens,
            resolver,
        )
        .unwrap(),
    )
}

/// Multi-turn corpus of `entries` conversations (`session_0000`..), each with
/// `turns` turns, wired the way a **controller-owned-routing** worker group is:
/// the whole corpus is sampleable and every draw addresses an absolute position,
/// because the controller — not this process — decides which conversation runs.
///
/// That is
/// `NativeDatasetConversationSource::whole_corpus_position_addressed_with_prepared_resolver`:
/// no ownership stride at all (not even one inherited from
/// `AIPERF_WORKER_GROUP_*`), and stride 1 from offset 0.
pub async fn position_addressed_multi_turn_source(
    entries: usize,
    turns: usize,
    model: &str,
) -> Box<dyn ConversationSource> {
    position_addressed_multi_turn_source_with_policy(entries, turns, model, false).await
}

/// Controller-owned multi-turn source with an explicit truncation policy.
pub async fn position_addressed_multi_turn_source_with_policy(
    entries: usize,
    turns: usize,
    model: &str,
    end_conversation_on_truncation: bool,
) -> Box<dyn ConversationSource> {
    use crate::dataset::loaders::LoaderRegistry;
    use crate::dataset::loaders::compose::ComposeConfig;
    use crate::dataset::{DatasetSource, LoadConfig};
    use aiperf_core::registry::EndpointId;
    use aiperf_core::rng::RngRoot;
    use aiperf_core::tokenizers::TiktokenTokenizer;
    let conversations = (0..entries)
        .map(|index| {
            serde_json::json!({
                "session_id": format!("session_{index:04}"),
                "turns": (0..turns.max(1))
                    .map(|turn| serde_json::json!({
                        "text": format!("conversation {index} turn {turn}"),
                        "output_length": 2,
                    }))
                    .collect::<Vec<_>>(),
            })
        })
        .collect::<Vec<_>>();
    let dataset = LoaderRegistry::with_core_formats()
        .unwrap()
        .build_dataset(
            Some("multi_turn"),
            &LoadConfig::new(DatasetSource::Inline(serde_json::json!(conversations))),
            &ComposeConfig::new(model, RngRoot::new(Some(1))),
            &TiktokenTokenizer::builtin(),
        )
        .await
        .unwrap();
    let endpoint_id = EndpointId::new("chat").unwrap();
    let prepared = aiperf_core::endpoints::EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &endpoint_id,
            aiperf_core::endpoints::RawEndpointConfig {
                streaming: true,
                use_server_token_count: true,
                ..aiperf_core::endpoints::RawEndpointConfig::default()
            },
        )
        .unwrap();
    let mut table = aiperf_core::endpoints::PreparedEndpointTable::new();
    let key = table.push(prepared).unwrap();
    let resolver: std::rc::Rc<dyn crate::multiturn::PreparedTurnEndpointResolver> =
        std::rc::Rc::new(
            crate::multiturn::PreparedEndpointTableResolver::single(
                std::rc::Rc::new(table),
                aiperf_core::model::exchange::credit::PreparedEndpointReference {
                    key,
                    endpoint_id,
                },
            )
            .unwrap(),
        );
    let resident = prepare_resident_dataset(
        dataset,
        resolver.as_ref(),
        model,
        &crate::multiturn::DEFAULT_RESIDENT_DATASET_LOWERER,
    )
    .unwrap();
    Box::new(
        NativeDatasetConversationSource::whole_corpus_position_addressed_with_prepared_resolver(
            crate::dataset::ResidentDatasetView::full(resident),
            model,
            2,
            resolver,
            None,
        )
        .unwrap()
        .with_end_conversation_on_truncation(end_conversation_on_truncation),
    )
}

/// Synthetic multi-turn source with `turns` `input_tokens`-word prompts.
pub async fn synthetic_prepared_source(
    turns: usize,
    input_tokens: usize,
    output_tokens: usize,
    think_time_ms: Option<u64>,
    model: &str,
) -> Box<dyn ConversationSource> {
    let mut turn_objs = Vec::new();
    for index in 0..turns.max(1) {
        let mut turn = serde_json::json!({
            "text": format!("turn {index}: {}", vec!["lorem"; input_tokens].join(" ")),
            "output_length": output_tokens,
        });
        if index > 0 {
            turn["delay"] = serde_json::json!(think_time_ms.unwrap_or(0));
        }
        turn_objs.push(turn);
    }
    build_prepared_source(
        serde_json::json!([{"session_id":"synthetic","turns": turn_objs}]),
        model,
        output_tokens,
    )
    .await
}

/// Trace-timestamped single-turn conversation source for fixed-schedule tests.
pub async fn timestamped_prepared_source(
    entries: &[(&str, f64)],
    model: &str,
) -> Box<dyn ConversationSource> {
    let convs = entries
        .iter()
        .map(|(id, timestamp)| {
            serde_json::json!({
                "session_id": id,
                "turns": [{"text": "hello", "timestamp": timestamp, "output_length": 1}],
            })
        })
        .collect::<Vec<_>>();
    build_prepared_source(serde_json::json!(convs), model, 1).await
}

/// The scheduling runtime's observer for its own suites: the performance
/// collector, plus the response-settlement view a live measurement sink keeps.
///
/// `aiperf-workloads` cannot build the results-side native metrics observer,
/// so the runtime suites substitute this sink. It forwards every event the
/// collector consumes and answers `is_response_settled` from the settlement
/// and terminal events, exactly as the native observer does for a request it
/// has seen arrive.
struct SettlementTrackingObserver {
    collector: std::rc::Rc<aiperf_core::dispatch::observer::CollectorObserver>,
    arrived: std::cell::RefCell<std::collections::HashSet<uuid::Uuid>>,
    settled: std::cell::RefCell<std::collections::HashSet<uuid::Uuid>>,
}

impl aiperf_core::model::exchange::dispatch::RequestObserver for SettlementTrackingObserver {
    fn on_arrival(&self, uuid: uuid::Uuid, arrival_ns: i64, input: usize, output: usize) {
        self.arrived.borrow_mut().insert(uuid);
        self.collector.on_arrival(uuid, arrival_ns, input, output);
    }
    fn on_admit(&self, uuid: uuid::Uuid, admit_ns: i64, reused_input_tokens: usize) {
        self.collector.on_admit(uuid, admit_ns, reused_input_tokens);
    }
    fn on_token(&self, uuid: uuid::Uuid, at_ns: i64) {
        self.collector.on_token(uuid, at_ns);
    }
    fn on_output_tokens(&self, uuid: uuid::Uuid, at_ns: i64, tokens: u64) {
        self.collector.on_output_tokens(uuid, at_ns, tokens);
    }
    fn on_empty_content_frame(&self, uuid: uuid::Uuid, at_ns: i64) {
        self.collector.on_empty_content_frame(uuid, at_ns);
    }
    fn on_response_settled(&self, uuid: uuid::Uuid) {
        if self.arrived.borrow().contains(&uuid) {
            self.settled.borrow_mut().insert(uuid);
        }
    }
    fn is_response_settled(&self, uuid: uuid::Uuid) -> bool {
        self.settled.borrow().contains(&uuid)
    }
    fn on_terminal(
        &self,
        uuid: uuid::Uuid,
        status: aiperf_core::model::exchange::dispatch::ReplayTerminalStatus,
    ) {
        self.on_response_settled(uuid);
        self.collector.on_terminal(uuid, status);
    }
    fn on_terminal_at(
        &self,
        uuid: uuid::Uuid,
        status: aiperf_core::model::exchange::dispatch::ReplayTerminalStatus,
        at_ns: i64,
    ) {
        self.on_response_settled(uuid);
        self.collector.on_terminal_at(uuid, status, at_ns);
    }
}

/// The measurement sink of [`scheduled_runtime`]: it retains record
/// dimensions, as the native metrics observer does by default, so the runtime
/// builds the same per-request identities a live run builds.
struct DimensionRetainingMeasurement;

impl aiperf_core::model::exchange::dispatch::RequestObserver for DimensionRetainingMeasurement {
    fn on_arrival(&self, _uuid: uuid::Uuid, _arrival_ns: i64, _input: usize, _output: usize) {}
    fn on_admit(&self, _uuid: uuid::Uuid, _admit_ns: i64, _reused_input_tokens: usize) {}
    fn on_token(&self, _uuid: uuid::Uuid, _at_ns: i64) {}
    fn on_terminal(
        &self,
        _uuid: uuid::Uuid,
        _status: aiperf_core::model::exchange::dispatch::ReplayTerminalStatus,
    ) {
    }
    fn retains_record_dimensions(&self) -> bool {
        true
    }
}

/// A scheduled runtime over `dispatcher` with a performance collector and the
/// settlement-tracking observer above, for tests that never read the native
/// metrics summary. The engine's `native_scheduled_runtime` is the same
/// composition with the results-side native observer.
pub fn scheduled_runtime(
    clock: std::rc::Rc<dyn aiperf_core::clock::Clock>,
    start_ns: i64,
    dispatcher: std::rc::Rc<dyn crate::scheduling::scheduled::TurnDispatcher>,
    stop: crate::timing::StopConfig,
    enforce_stop: bool,
    phase: crate::timing::Phase,
) -> std::rc::Rc<crate::scheduling::scheduled::ScheduledRuntime> {
    scheduled_runtime_with_gate(clock, start_ns, dispatcher, stop, enforce_stop, None, phase)
}

/// [`scheduled_runtime`] with an issuance gate.
pub fn scheduled_runtime_with_gate(
    clock: std::rc::Rc<dyn aiperf_core::clock::Clock>,
    start_ns: i64,
    dispatcher: std::rc::Rc<dyn crate::scheduling::scheduled::TurnDispatcher>,
    stop: crate::timing::StopConfig,
    enforce_stop: bool,
    gate: Option<std::rc::Rc<dyn crate::scheduling::scheduled::IssuanceGate>>,
    phase: crate::timing::Phase,
) -> std::rc::Rc<crate::scheduling::scheduled::ScheduledRuntime> {
    let collector = std::rc::Rc::new(aiperf_core::dispatch::observer::CollectorObserver::new(
        true,
    ));
    let observer = std::rc::Rc::new(SettlementTrackingObserver {
        collector: collector.clone(),
        arrived: std::cell::RefCell::default(),
        settled: std::cell::RefCell::default(),
    });
    crate::scheduling::scheduled::ScheduledRuntime::new(
        clock,
        start_ns,
        dispatcher,
        stop,
        enforce_stop,
        collector,
        std::rc::Rc::new(DimensionRetainingMeasurement),
        observer,
        gate,
        phase,
    )
}

/// A [`LedgerSink`](crate::scheduling::ledger_facts::LedgerSink) that keeps
/// every fact as the JSON row the engine's ledger writer would emit, framed by
/// that writer's header and footer kinds and delivery counts.
#[derive(Default)]
pub struct RecordingLedgerSink {
    rows: std::cell::RefCell<Vec<serde_json::Value>>,
}

impl crate::scheduling::ledger_facts::LedgerSink for RecordingLedgerSink {
    fn observe(&self, fact: crate::scheduling::ledger_facts::LedgerFact) -> bool {
        let mut rows = self.rows.borrow_mut();
        let mut row = serde_json::to_value(&fact).expect("ledger facts serialize");
        row["sequence"] = serde_json::json!(rows.len() + 1);
        rows.push(row);
        true
    }
}

impl RecordingLedgerSink {
    /// The header, every observed fact in order, and a footer whose delivery
    /// counts are the observed fact kinds.
    pub fn rows(&self) -> Vec<serde_json::Value> {
        let facts = self.rows.borrow();
        let count = |kind: &str| facts.iter().filter(|row| row["kind"] == kind).count();
        let mut rows = vec![serde_json::json!({"kind": "header"})];
        rows.extend(facts.iter().cloned());
        rows.push(serde_json::json!({
            "kind": "footer",
            "producers_closed": true,
            "delivery": {
                "stream_complete": true,
                "attempted": facts.len(),
                "written": facts.len(),
                "lost": 0,
                "phases_attached": count("phase_attached"),
                "accepted": count("accepted"),
                "dispositions": count("disposition"),
            },
        }));
        rows
    }
}
