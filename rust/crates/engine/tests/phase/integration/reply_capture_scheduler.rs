// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real scheduler-hook proof for replies without server or sink token counts.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::model::exchange::TokenizerResult;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::measure::ModelResponseMetadata;
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_engine::phase::phase_runtime::run_scheduled_workload;
use aiperf_workloads::multiturn::{ConversationSource, NativeDatasetConversationSource};
use aiperf_workloads::scheduling::request_rate::{RequestRateConfig, RequestRateWorkload};
use aiperf_workloads::scheduling::scheduled::TurnDispatcher;

const REPLY: &str = "reasoning回答 and assistant reply";

#[derive(Default)]
struct RecordingTokenizer {
    calls: Mutex<Vec<(std::thread::ThreadId, String, usize)>>,
}

impl TextTokenizer for RecordingTokenizer {
    fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        let tokens = TiktokenTokenizer::builtin().encode(text)?;
        self.calls
            .lock()
            .unwrap()
            .push((std::thread::current().id(), text.into(), tokens.len()));
        Ok(tokens)
    }
    fn decode(&self, ids: &[u32]) -> TokenizerResult<String> {
        TiktokenTokenizer::builtin().decode(ids)
    }
    fn bos_token_id(&self) -> Option<u32> {
        None
    }
    fn eos_token_id(&self) -> Option<u32> {
        None
    }
    fn name(&self) -> &str {
        "scheduler-reply-recording"
    }
    fn has_blocking_io(&self) -> bool {
        true
    }
}

struct ReplyDispatcher {
    clock: Rc<dyn Clock>,
    usage: Option<u64>,
    turns: RefCell<Vec<(usize, bytes::Bytes)>>,
}

#[async_trait::async_trait(?Send)]
impl TurnDispatcher for ReplyDispatcher {
    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        self.turns.borrow_mut().push((
            turn.input_length,
            turn.request_body.as_ref().unwrap().to_wire()?,
        ));
        let now = self.clock.now_ns();
        observer.on_admit(turn.uuid, now, 0);
        on_first_token(0);
        observer.on_token(turn.uuid, now);
        observer.on_terminal(turn.uuid, ReplayTerminalStatus::Completed);
        Ok(TurnDispatchOutcome {
            completion_error:
                aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
            start_ns: now,
            end_ns: now,
            last_content_ns: Some(now),
            terminal: ReplayTerminalStatus::Completed,
            response_text: REPLY.into(),
            model_response: ModelResponseMetadata {
                content: Some(REPLY.into()),
                ..Default::default()
            },
            completion_tokens: self.usage,
            prompt_tokens: None,
            chat_capture: None,
            http: Default::default(),
        })
    }
}

async fn source(tokenizer: Arc<dyn TextTokenizer>) -> Box<dyn ConversationSource> {
    use aiperf_core::endpoints::{EndpointRegistry, PreparedEndpointTable, RawEndpointConfig};
    use aiperf_workloads::dataset::loaders::LoaderRegistry;
    use aiperf_workloads::dataset::loaders::compose::ComposeConfig;
    use aiperf_workloads::dataset::{DatasetSource, LoadConfig};
    use aiperf_workloads::multiturn::{PreparedEndpointTableResolver, prepare_resident_dataset};
    let dataset = LoaderRegistry::with_core_formats()
        .unwrap()
        .build_dataset(
            Some("multi_turn"),
            &LoadConfig::new(DatasetSource::Inline(serde_json::json!([{
                "session_id": "reply", "turns": [
                    {"text": "first user", "output_length": 4},
                    {"text": "second user", "output_length": 4},
                ],
            }]))),
            &ComposeConfig::new("model", aiperf_core::rng::RngRoot::new(Some(7))),
            &TiktokenTokenizer::builtin(),
        )
        .await
        .unwrap();
    let id = aiperf_core::registry::registry_id::RegistryId::new("chat").unwrap();
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(&id, RawEndpointConfig::default())
        .unwrap();
    let mut table = PreparedEndpointTable::new();
    let key = table.push(endpoint).unwrap();
    let resolver = Rc::new(
        PreparedEndpointTableResolver::single(
            Rc::new(table),
            aiperf_core::model::exchange::credit::PreparedEndpointReference {
                key,
                endpoint_id: id,
            },
        )
        .unwrap(),
    );
    let dataset = prepare_resident_dataset(
        dataset,
        resolver.as_ref(),
        "model",
        &aiperf_workloads::multiturn::DEFAULT_RESIDENT_DATASET_LOWERER,
    )
    .unwrap();
    Box::new(
        NativeDatasetConversationSource::sequential_with_prepared_resolver(
            aiperf_workloads::dataset::ResidentDatasetView::full(dataset),
            "model",
            4,
            resolver,
        )
        .unwrap()
        .with_response_tokenizer(tokenizer),
    )
}

#[tokio::test(flavor = "current_thread")]
async fn request_rate_hook_pools_missing_reply_count_and_preserves_context() {
    let reactor = std::thread::current().id();
    let expected = TiktokenTokenizer::builtin().count(REPLY).unwrap();
    let mut results = Vec::new();
    for usage in [Some(expected as u64), None] {
        let tokenizer = Arc::new(RecordingTokenizer::default());
        let workload = Rc::new(
            RequestRateWorkload::new(
                RequestRateConfig {
                    arrival_pattern: aiperf_core::protocol::protocol_dto::ArrivalPattern::Constant,
                    request_rate: Some(1000.0),
                    arrival_smoothness: None,
                    session_concurrency: Some(1),
                    prefill_concurrency: None,
                    seed: 7,
                },
                source(tokenizer.clone()).await,
            )
            .unwrap(),
        );
        let clock = RealClock::new();
        let dispatcher = Rc::new(ReplyDispatcher {
            clock: clock.clone(),
            usage,
            turns: RefCell::new(Vec::new()),
        });
        let report = tokio::task::LocalSet::new()
            .run_until(run_scheduled_workload(
                workload,
                clock.clone(),
                clock.now_ns(),
                dispatcher.clone(),
                aiperf_workloads::timing::StopConfig {
                    total_expected_requests: Some(2),
                    ..Default::default()
                },
                true,
            ))
            .await
            .unwrap();
        assert_eq!(report.performance.request_counts.completed_requests, 2);
        let calls = tokenizer.calls.lock().unwrap();
        if usage.is_none() {
            assert_eq!(calls.len(), 1, "only the non-final reply needs capture");
            assert_ne!(calls[0].0, reactor);
            assert_eq!(calls[0].1, REPLY);
            assert_eq!(calls[0].2, expected);
        } else {
            assert!(calls.is_empty(), "server usage must bypass the tokenizer");
        }
        results.push(dispatcher.turns.borrow().clone());
    }
    assert_eq!(
        results[0], results[1],
        "pooled count must preserve exact cumulative count and body"
    );
    assert_eq!(results[1].len(), 2);
    assert!(String::from_utf8_lossy(&results[1][1].1).contains(REPLY));
}
