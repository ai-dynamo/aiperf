// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Owned replay tails outlive waiters without global per-call barriers.

use super::*;
use std::future::Future;
use std::sync::Mutex;
use std::task::Poll;

fn profile() -> PreparedEndpointProfile {
    PreparedEndpointProfile {
        profile: aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2 {
            profile_id: "default".into(),
            endpoint_id: aiperf_core::registry::EndpointId::new("chat").unwrap(),
            config: aiperf_core::endpoints::RawEndpointConfig {
                urls: vec!["http://127.0.0.1:1".into()],
                streaming: false,
                ..Default::default()
            },
            connection_reuse:
                aiperf_core::model::exchange::measure::ConnectionReuseStrategy::Pooled,
            client: Default::default(),
            session_header: None,
        },
        model: "fixture".into(),
    }
}

fn record(text: &str) -> RequestRecord {
    let body = serde_json::json!({
        "choices": [{"message": {"role":"assistant", "content":text}, "finish_reason":"stop"}],
        "usage": {"prompt_tokens":3, "completion_tokens":2},
    })
    .to_string();
    RequestRecord {
        end_ns: Some(30),
        recv_start_ns: Some(20),
        status: Some(200),
        responses: vec![aiperf_core::model::exchange::measure::Response::Text(
            aiperf_core::model::exchange::measure::TextResponse {
                perf_ns: 20,
                body: bytes::Bytes::from(body.clone()),
                text: body,
                content_type: Some("application/json".into()),
            },
        )],
        ..RequestRecord::started(10)
    }
}

const REQUEST: &[u8] =
    br#"{"model":"fixture","messages":[{"role":"user","content":"input"}],"max_tokens":20}"#;

struct CountGate {
    entered: Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
    released: Mutex<bool>,
    wake: std::sync::Condvar,
}

struct Release(Arc<CountGate>);
impl Drop for Release {
    fn drop(&mut self) {
        *self.0.released.lock().unwrap() = true;
        self.0.wake.notify_all();
    }
}

impl aiperf_core::model::exchange::TextTokenizer for CountGate {
    fn name(&self) -> &str {
        "model-call-report-count-gate"
    }

    fn encode(&self, text: &str) -> aiperf_core::model::exchange::TokenizerResult<Vec<u32>> {
        if text == "held-output" {
            if let Some(entered) = self.entered.lock().unwrap().take() {
                let _ = entered.send(());
            }
            let mut released = self.released.lock().unwrap();
            while !*released {
                released = self.wake.wait(released).unwrap();
            }
        }
        Ok(text.bytes().map(u32::from).collect())
    }
    fn decode(&self, ids: &[u32]) -> aiperf_core::model::exchange::TokenizerResult<String> {
        Ok(ids.iter().filter_map(|id| char::from_u32(*id)).collect())
    }
    fn bos_token_id(&self) -> Option<u32> {
        None
    }
    fn eos_token_id(&self) -> Option<u32> {
        None
    }
}

#[test]
fn dropped_waiter_keeps_report_and_independent_call_does_not_wait_global_barrier() {
    let clock = aiperf_core::clock::test_util::frozen_clock::FrozenClock::new();
    let done = Rc::new(std::cell::Cell::new(false));
    let completed = done.clone();
    let outcome = clock.clone().drive(Box::pin(async move {
        let (entered, counting) = tokio::sync::oneshot::channel();
        let gate = Arc::new(CountGate {
            entered: Mutex::new(Some(entered)),
            released: Mutex::new(false),
            wake: std::sync::Condvar::new(),
        });
        let release = Release(gate.clone());
        let mut replay = ModelCallReplay::open(
            &profile(),
            clock.clone(),
            0,
            ReplayTokenAccounting::Tokenizer(gate.clone()),
        )
        .unwrap();
        let first_uuid = Uuid::new_v4();
        {
            let first = replay.replay(ReplayedModelCall {
                uuid: first_uuid,
                correlation_id: None,
                request_body: REQUEST,
                request_path: "/v1/chat/completions",
                record: record("held-output"),
            });
            tokio::pin!(first);
            std::future::poll_fn(|cx| match first.as_mut().poll(cx) {
                Poll::Pending => Poll::Ready(()),
                Poll::Ready(_) => panic!("held replay report completed inline"),
            })
            .await;
        }
        counting.await.unwrap();
        // The accepted first task retains its original sink. Use the actual
        // server-reported producer for the next call so its report needs no
        // tokenizer permit, even when the process pool has only one thread.
        replay.sink = ModelCallReplay::open(
            &profile(),
            clock.clone(),
            0,
            ReplayTokenAccounting::ServerReported,
        )
        .unwrap()
        .sink;
        let second_uuid = Uuid::new_v4();
        {
            let second = replay.replay(ReplayedModelCall {
                uuid: second_uuid,
                correlation_id: None,
                request_body: REQUEST,
                request_path: "/v1/chat/completions",
                record: record("independent-output"),
            });
            // Receipt ordering, not elapsed wall time, is the oracle.
            second.await.unwrap();
            assert!(
                !*gate.released.lock().unwrap(),
                "second receipt precedes first report release"
            );
            drop(release);
        }
        let collection = replay.finish().await.unwrap();
        assert_eq!(collection.records.len(), 2);
        for uuid in [first_uuid, second_uuid] {
            let ingest = &collection
                .records
                .iter()
                .find(|(id, _)| *id == uuid)
                .unwrap()
                .1;
            assert_eq!(
                ingest.end_ns, 30,
                "report completion must not restamp the terminal"
            );
            if uuid == first_uuid {
                assert_eq!(ingest.tokens.output, Some("held-output".len() as u64));
            } else {
                // Only the sink changed; the retained observer still uses the
                // original client-count policy. Server usage remains separate.
                assert_eq!(ingest.tokens.output, None);
                assert_eq!(ingest.usage.completion_tokens, Some(2));
            }
        }
        completed.set(true);
    }));
    assert!(!outcome.deadlocked);
    assert!(done.get());
}

#[test]
fn server_replay_and_preacceptance_refusal_finish_under_strict_sim_clock() {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let local = clock.clone();
    let done = Rc::new(std::cell::Cell::new(false));
    let completed = done.clone();
    let outcome = clock.drive(Box::pin(async move {
        let replay =
            ModelCallReplay::open(&profile(), local, 0, ReplayTokenAccounting::ServerReported)
                .unwrap();
        replay
            .replay(ReplayedModelCall {
                uuid: Uuid::new_v4(),
                correlation_id: None,
                request_body: REQUEST,
                request_path: "/v1/chat/completions",
                record: record("visible"),
            })
            .await
            .unwrap();
        let invalid = replay
            .replay(ReplayedModelCall {
                uuid: Uuid::new_v4(),
                correlation_id: None,
                request_body: REQUEST,
                request_path: "/v1/chat/completions",
                record: RequestRecord::started(10),
            })
            .await;
        assert!(invalid.is_err());
        let collection = replay.finish().await.unwrap();
        assert_eq!(collection.records.len(), 1);
        assert!(collection.records[0].1.tokens.client_input.is_none());
        completed.set(true);
    }));
    assert!(!outcome.deadlocked);
    assert!(done.get());
}
