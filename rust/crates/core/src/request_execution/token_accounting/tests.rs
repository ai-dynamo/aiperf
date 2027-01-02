// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Owner-local unit controls.

use super::*;
use crate::model::exchange::ChatTemplateRequest;
use crate::tokenizers::ScalarOnlyTokenizer;
use std::sync::atomic::Ordering;

fn reset_input_cache() {
    let _ = INPUT_COUNTS.try_with(|cache| *cache.borrow_mut() = InputCountCache::default());
}

fn payload(texts: &[&str], pretokenised: u64) -> ExtractedPayload {
    ExtractedPayload {
        texts: texts.iter().map(|text| (*text).to_string()).collect(),
        pretokenised_token_count: pretokenised,
        ..ExtractedPayload::default()
    }
}

fn counter() -> EndpointInputTokenCounter {
    EndpointInputTokenCounter::new(Arc::new(ScalarOnlyTokenizer), false)
}

#[derive(Default)]
struct CountingTokenizer {
    calls: std::sync::atomic::AtomicUsize,
    static_calls: std::sync::atomic::AtomicUsize,
    template_calls: std::sync::atomic::AtomicUsize,
    fails: std::sync::atomic::AtomicBool,
    template_fails: std::sync::atomic::AtomicBool,
    swallows_template_failure: bool,
    dynamic_template: bool,
    render_roles: bool,
    rendered: std::sync::Mutex<Vec<String>>,
}

impl TextTokenizer for CountingTokenizer {
    fn encode(&self, text: &str) -> crate::model::exchange::TokenizerResult<Vec<u32>> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        if text.starts_with("static-") {
            self.static_calls.fetch_add(1, Ordering::Relaxed);
        }
        if self.fails.load(Ordering::Relaxed) {
            return Err(crate::model::exchange::TokenizerError::Encode(
                "fixture failure".into(),
            ));
        }
        ScalarOnlyTokenizer.encode(text)
    }

    fn apply_chat_template(
        &self,
        messages: &[serde_json::Value],
        add_generation_prompt: bool,
    ) -> crate::model::exchange::TokenizerResult<Option<Vec<u32>>> {
        self.template_calls.fetch_add(1, Ordering::Relaxed);
        if self.fails.load(Ordering::Relaxed) || self.template_fails.load(Ordering::Relaxed) {
            if self.swallows_template_failure {
                return Ok(None);
            }
            return Err(crate::model::exchange::TokenizerError::Encode(
                "fixture failure".into(),
            ));
        }
        if messages[0]["role"] == "textless" {
            return Ok(None);
        }
        if self.render_roles {
            let mut rendered = messages
                .iter()
                .map(|message| {
                    format!(
                        "{}:{}|",
                        message["role"].as_str().unwrap(),
                        message["content"].as_str().unwrap()
                    )
                })
                .collect::<String>();
            if add_generation_prompt {
                rendered.push_str("assistant:");
            }
            self.rendered.lock().unwrap().push(rendered.clone());
            return self.encode(&rendered).map(Some);
        }
        Ok(Some(vec![1; serde_json::to_vec(messages).unwrap().len()]))
    }

    fn decode(&self, ids: &[u32]) -> crate::model::exchange::TokenizerResult<String> {
        ScalarOnlyTokenizer.decode(ids)
    }

    fn bos_token_id(&self) -> Option<u32> {
        None
    }

    fn eos_token_id(&self) -> Option<u32> {
        None
    }

    fn name(&self) -> &str {
        "counting"
    }

    fn has_dynamic_chat_template(&self) -> bool {
        self.dynamic_template
    }

    fn apply_prepared_chat_template(
        &self,
        request: &ChatTemplateRequest,
    ) -> crate::model::exchange::TokenizerResult<Option<Vec<u32>>> {
        self.apply_chat_template(&request.messages, request.add_generation_prompt)
    }
    fn render_chat_template(
        &self,
        messages: &[serde_json::Value],
        add_generation_prompt: bool,
    ) -> crate::model::exchange::TokenizerResult<Option<String>> {
        assert!(
            self.render_roles,
            "only the role-rendering fixture exposes text"
        );
        let mut rendered = messages
            .iter()
            .map(|message| {
                format!(
                    "{}:{}|",
                    message["role"].as_str().unwrap(),
                    message["content"].as_str().unwrap()
                )
            })
            .collect::<String>();
        if add_generation_prompt {
            rendered.push_str("assistant:");
        }
        Ok(Some(rendered))
    }
}

/// Byte-count tokenizer that records which thread encoded each text,
/// optionally advertising blocking I/O like a remote tokenizer.
#[derive(Default)]
struct ThreadRecordingTokenizer {
    threads: std::sync::Mutex<Vec<std::thread::ThreadId>>,
    is_remote: bool,
}

impl TextTokenizer for ThreadRecordingTokenizer {
    fn encode(&self, text: &str) -> crate::model::exchange::TokenizerResult<Vec<u32>> {
        self.threads
            .lock()
            .unwrap()
            .push(std::thread::current().id());
        ScalarOnlyTokenizer.encode(text)
    }

    fn has_blocking_io(&self) -> bool {
        self.is_remote
    }

    fn decode(&self, token_ids: &[u32]) -> crate::model::exchange::TokenizerResult<String> {
        ScalarOnlyTokenizer.decode(token_ids)
    }

    fn bos_token_id(&self) -> Option<u32> {
        None
    }

    fn eos_token_id(&self) -> Option<u32> {
        None
    }

    fn name(&self) -> &str {
        "thread-recording"
    }
}

fn response(content: &str, reasoning: &str) -> ModelResponseMetadata {
    ModelResponseMetadata {
        content: Some(content.to_owned()),
        reasoning: Some(reasoning.to_owned()),
        ..ModelResponseMetadata::default()
    }
}

#[tokio::test(flavor = "current_thread")]
async fn pooled_counts_match_the_inline_counts() {
    reset_input_cache();
    let accounting = RecordTokenAccounting::endpoint(Arc::new(ScalarOnlyTokenizer), false);
    let uuid = Uuid::new_v4();
    let response = response(&"a".repeat(4000), "think");
    let input = "x".repeat(3000);
    let sent = ReportedSentRequest(&payload(&[input.as_str()], 0));
    let counts = accounting
        .prepare(
            crate::request_execution::frozen_clock::FrozenClock::new().as_ref(),
            uuid,
            Some(&response),
            Some((
                crate::request_execution::token_accounting::SentInput::Extracted(
                    crate::request_execution::token_accounting::SentRequestInputs::extracted(&sent)
                        .map(std::borrow::Cow::into_owned),
                ),
                7,
            )),
        )
        .resolve()
        .await
        .unwrap();
    assert_eq!(
        counts,
        RecordTokenCounts {
            visible: Some(visible_token_counts(
                uuid,
                accounting.tokenizer.as_ref(),
                response.content.as_deref(),
                response.reasoning.as_deref(),
            )),
            input: Some(accounting.input.count_sent_input_tokens(uuid, &sent, 7)),
        }
    );
    assert_eq!(
        counts.visible,
        Some(VisibleTokenCounts {
            output: Some(4000),
            reasoning: Some(5),
        })
    );
    assert_eq!(counts.input, Some(Some(3000)));
}

#[tokio::test(flavor = "current_thread")]
async fn prepared_real_reports_leave_the_calling_thread_regardless_of_text_size() {
    let caller = std::thread::current().id();
    for (len, offloaded) in [(1024, true), (1025, true)] {
        let tokenizer = Arc::new(ThreadRecordingTokenizer::default());
        let accounting =
            RecordTokenAccounting::new(tokenizer.clone(), Arc::new(AuthoredInputTokenCounter));
        let response = ModelResponseMetadata {
            content: Some("a".repeat(len)),
            ..ModelResponseMetadata::default()
        };
        let counts = accounting
            .prepare(
                crate::request_execution::frozen_clock::FrozenClock::new().as_ref(),
                Uuid::new_v4(),
                Some(&response),
                None,
            )
            .resolve()
            .await
            .unwrap();
        assert_eq!(counts.visible.and_then(|visible| visible.output), Some(len));
        let threads = tokenizer.threads.lock().unwrap().clone();
        assert_eq!(threads.len(), 1);
        assert_eq!(threads[0] != caller, offloaded, "{len} bytes");
    }
}

#[tokio::test(flavor = "current_thread")]
async fn a_remote_tokenizer_never_counts_on_the_calling_thread() {
    let tokenizer = Arc::new(ThreadRecordingTokenizer {
        is_remote: true,
        ..ThreadRecordingTokenizer::default()
    });
    let accounting =
        RecordTokenAccounting::new(tokenizer.clone(), Arc::new(AuthoredInputTokenCounter));
    let response = response("hi", "");
    let counts = accounting
        .prepare(
            crate::request_execution::frozen_clock::FrozenClock::new().as_ref(),
            Uuid::new_v4(),
            Some(&response),
            None,
        )
        .resolve()
        .await
        .unwrap();
    assert_eq!(counts.visible.and_then(|visible| visible.output), Some(2));
    let threads = tokenizer.threads.lock().unwrap().clone();
    assert_eq!(threads.len(), 1);
    assert_ne!(threads[0], std::thread::current().id());
}

#[tokio::test(flavor = "current_thread")]
async fn a_remote_input_tokenizer_never_counts_on_the_calling_thread() {
    let remote = Arc::new(ThreadRecordingTokenizer {
        is_remote: true,
        ..ThreadRecordingTokenizer::default()
    });
    let accounting = RecordTokenAccounting::new(
        Arc::new(ScalarOnlyTokenizer),
        Arc::new(EndpointInputTokenCounter::new(remote.clone(), false)),
    );
    let sent = ReportedSentRequest(&payload(&["short"], 0));
    let counts = accounting
        .prepare(
            crate::request_execution::frozen_clock::FrozenClock::new().as_ref(),
            Uuid::new_v4(),
            None,
            Some((
                crate::request_execution::token_accounting::SentInput::Extracted(
                    crate::request_execution::token_accounting::SentRequestInputs::extracted(&sent)
                        .map(std::borrow::Cow::into_owned),
                ),
                1,
            )),
        )
        .resolve()
        .await
        .unwrap();
    assert_eq!(counts.input, Some(Some(5)));
    let threads = remote.threads.lock().unwrap().clone();
    assert_eq!(threads.len(), 1);
    assert_ne!(threads[0], std::thread::current().id());
}

/// Records observer events in order.
#[derive(Default)]
struct EventLog(RefCell<Vec<String>>);

impl RequestObserver for EventLog {
    fn on_arrival(&self, _uuid: Uuid, _arrival_ns: i64, _input: usize, _output: usize) {}

    fn on_admit(&self, _uuid: Uuid, _admit_ns: i64, _reused_input_tokens: usize) {}

    fn on_token(&self, _uuid: Uuid, _at_ns: i64) {}

    fn on_visible_output_tokens(
        &self,
        _uuid: Uuid,
        output_tokens: Option<usize>,
        reasoning_tokens: Option<usize>,
    ) {
        self.0
            .borrow_mut()
            .push(format!("visible {output_tokens:?} {reasoning_tokens:?}"));
    }

    fn on_input_tokens(&self, _uuid: Uuid, input_tokens: Option<usize>) {
        self.0.borrow_mut().push(format!("input {input_tokens:?}"));
    }

    fn on_terminal(&self, _uuid: Uuid, status: ReplayTerminalStatus) {
        self.0.borrow_mut().push(format!("terminal {status:?}"));
    }
}

#[tokio::test(flavor = "current_thread")]
async fn counts_only_preparation_emits_no_terminal_event() {
    let observer = EventLog::default();
    let uuid = Uuid::from_u128(2913);
    let accounting = RecordTokenAccounting::endpoint(Arc::new(ScalarOnlyTokenizer), false);
    let counts = accounting.prepare(
        crate::request_execution::frozen_clock::FrozenClock::new().as_ref(),
        uuid,
        None,
        None,
    );
    counts.resolve().await.unwrap().emit(&observer, uuid);
    assert!(observer.0.borrow().is_empty());
}

#[tokio::test(flavor = "current_thread")]
async fn counts_precede_the_terminal() {
    // A completed response with authored input, and a failed trial whose
    // attempted body alone is counted through a pooled remote tokenizer.
    let remote = Arc::new(ThreadRecordingTokenizer {
        is_remote: true,
        ..ThreadRecordingTokenizer::default()
    });
    let response = response(&"a".repeat(4000), "");
    let authored_accounting = RecordTokenAccounting::new(
        Arc::new(ScalarOnlyTokenizer),
        Arc::new(AuthoredInputTokenCounter),
    );
    let attempted_accounting = RecordTokenAccounting::endpoint(remote.clone(), false);
    let attempted = payload(&["failed prompt"], 0);
    let cases = [
        (
            &authored_accounting,
            Some(&response),
            SentInput::Extracted(None),
            9,
            ReplayTerminalStatus::Completed,
            (Some(9), Some(4000)),
            &[
                "visible Some(4000) None",
                "input Some(9)",
                "terminal Completed",
            ][..],
        ),
        (
            &attempted_accounting,
            None,
            SentInput::Extracted(Some(attempted)),
            999,
            ReplayTerminalStatus::Failed,
            (Some(13), None),
            &["input Some(13)", "terminal Failed"][..],
        ),
    ];
    for (accounting, response, sent, authored, terminal, (input, output), expected) in cases {
        let uuid = Uuid::new_v4();
        let log = EventLog::default();
        let counts = accounting.prepare(
            crate::request_execution::frozen_clock::FrozenClock::new().as_ref(),
            uuid,
            response,
            Some((sent, authored)),
        );
        let returned = counts.resolve().await.unwrap();
        returned.emit(&log, uuid);
        log.on_terminal_at(uuid, terminal, 17);
        assert_eq!(returned.input, Some(input));
        assert_eq!(returned.visible.and_then(|visible| visible.output), output);
        let events = log.0.borrow();
        assert_eq!(
            events.iter().map(String::as_str).collect::<Vec<_>>(),
            expected
        );
    }
    let threads = remote.threads.lock().unwrap();
    assert!(!threads.is_empty());
    assert!(threads.iter().all(|id| *id != std::thread::current().id()));
}

#[tokio::test(flavor = "current_thread")]
async fn count_reports_only_the_requested_halves() {
    let accounting = RecordTokenAccounting::new(
        Arc::new(ScalarOnlyTokenizer),
        Arc::new(AuthoredInputTokenCounter),
    );
    let uuid = Uuid::new_v4();
    assert_eq!(
        accounting
            .prepare(
                crate::request_execution::frozen_clock::FrozenClock::new().as_ref(),
                uuid,
                None,
                None
            )
            .resolve()
            .await
            .unwrap(),
        RecordTokenCounts::default()
    );
    // The authored policy reports its length without decoding the body.
    assert_eq!(
        accounting
            .prepare(
                crate::request_execution::frozen_clock::FrozenClock::new().as_ref(),
                uuid,
                None,
                Some((SentInput::Extracted(None), 42))
            )
            .resolve()
            .await
            .unwrap(),
        RecordTokenCounts {
            visible: None,
            input: Some(Some(42)),
        }
    );
}

#[test]
fn static_first_turn_input_token_count_is_cached_across_sessions() {
    reset_input_cache();
    let tokenizer = Arc::new(CountingTokenizer::default());
    let accounting = RecordTokenAccounting::endpoint(tokenizer.clone(), false);
    for session in 0..32 {
        // Session-specific envelope fields must not defeat reuse of the
        // exact endpoint inputs. Authored hints are not ISL authority.
        let body = serde_json::to_vec(&serde_json::json!({
            "prompt": if session % 2 == 0 { "hello world" } else { "goodbye now" },
            "session_id": session,
        }))
        .unwrap();
        let sent = JsonSentRequest::new(&body, |body: &serde_json::Value| {
            payload(&[body["prompt"].as_str().unwrap()], 0)
        });
        assert_eq!(
            accounting
                .input
                .count_sent_input_tokens(Uuid::new_v4(), &sent, session),
            Some(11)
        );
    }
    let calls = tokenizer.calls.load(Ordering::Relaxed);
    assert_eq!(
        calls, 4,
        "a single OS thread counts two inputs twice, then reuses them"
    );
}

#[test]
fn static_first_turn_working_set_survives_unique_later_turns_on_two_threads() {
    let workers = (0..2)
        .map(|worker| {
            std::thread::spawn(move || {
                reset_input_cache();
                let tokenizer = Arc::new(CountingTokenizer::default());
                let accounting = RecordTokenAccounting::endpoint(tokenizer.clone(), false);
                for pass in 0..10 {
                    for template in 0..100 {
                        for turn in 0..10 {
                            let text = if turn == 0 {
                                format!("static-{template}")
                            } else {
                                format!("history-{worker}-{pass}-{template}-{turn}")
                            };
                            let inputs = payload(&[&text], 0);
                            assert_eq!(
                                accounting.input.count_sent_input_tokens(
                                    Uuid::new_v4(),
                                    &ReportedSentRequest(&inputs),
                                    0
                                ),
                                Some(text.len())
                            );
                        }
                    }
                    let calls = tokenizer.static_calls.load(Ordering::Relaxed);
                    assert_eq!(
                        calls,
                        100 * (pass + 1).min(2),
                        "static working set must hit after second-sighting admission"
                    );
                }
            })
        })
        .collect::<Vec<_>>();
    for worker in workers {
        worker.join().unwrap();
    }
}

#[test]
fn three_thousand_templates_with_ten_turns_reuse_across_ghost_admission() {
    std::thread::spawn(|| {
        reset_input_cache();
        let tokenizer = Arc::new(CountingTokenizer::default());
        let counter = EndpointInputTokenCounter::new(tokenizer.clone(), false);
        for pass in 0..4 {
            for template in 0..3000 {
                for turn in 0..10 {
                    let text = if turn == 0 {
                        format!("static-{template}")
                    } else {
                        format!("history-{pass}-{template}-{turn}")
                    };
                    assert_eq!(
                        counter.count_extracted(&payload(&[&text], 0)).unwrap(),
                        Some(text.len())
                    );
                }
            }
            assert_eq!(
                tokenizer.static_calls.load(Ordering::Relaxed),
                3000 * (pass + 1).min(2)
            );
        }
    })
    .join()
    .unwrap();
}

#[test]
fn a_thousand_sixteen_kib_static_inputs_fit_the_bounded_working_set() {
    std::thread::spawn(|| {
        reset_input_cache();
        let tokenizer = Arc::new(CountingTokenizer::default());
        let counter = EndpointInputTokenCounter::new(tokenizer.clone(), false);
        for _ in 0..3 {
            for template in 0..1000 {
                let text = format!("static-{template}{}", "x".repeat(16 * 1024));
                assert_eq!(
                    counter.count_extracted(&payload(&[&text], 0)).unwrap(),
                    Some(text.len())
                );
            }
        }
        assert_eq!(tokenizer.static_calls.load(Ordering::Relaxed), 2000);
    })
    .join()
    .unwrap();
}

#[test]
fn byte_budget_reservation_is_process_wide_and_released_on_eviction_and_drop() {
    let used = Arc::new(AtomicUsize::new(INPUT_CACHE_PROCESS_BYTES - 4096));
    let barrier = Arc::new(std::sync::Barrier::new(9));
    let workers = (0..8)
        .map(|_| {
            let used = used.clone();
            let barrier = barrier.clone();
            std::thread::spawn(move || {
                barrier.wait();
                reserve_input_bytes(&used, 1024)
            })
        })
        .collect::<Vec<_>>();
    barrier.wait();
    let admitted = workers
        .into_iter()
        .map(|worker| usize::from(worker.join().unwrap()))
        .sum::<usize>();
    assert_eq!(admitted, 4);
    assert_eq!(used.load(Ordering::Relaxed), INPUT_CACHE_PROCESS_BYTES);
    used.fetch_sub(1024, Ordering::Relaxed);
    assert!(reserve_input_bytes(&used, 1024));
    assert!(!reserve_input_bytes(&used, 1));

    // Drop refunds the cache's exact retained capacity, not key length.
    let tokenizer: Arc<dyn TextTokenizer> = Arc::new(CountingTokenizer::default());
    let mut cache = InputCountCache::default();
    let key = b"budget".to_vec();
    let identity = InputCountIdentity::new(&tokenizer, false, &key);
    cache.insert(
        identity,
        InputCountEntry {
            _tokenizer: Arc::downgrade(&tokenizer),
            key,
            count: Some(6),
            last_used: 0,
        },
    );
    assert_eq!(cache.bytes, 6);
    cache.remove(identity);
    assert_eq!(cache.bytes, 0);
    assert!(cache.recency.is_empty());
}

fn insert_test_key(
    cache: &mut InputCountCache,
    tokenizer: &Arc<dyn TextTokenizer>,
    index: usize,
    bytes: usize,
) -> (InputCountIdentity, Vec<u8>) {
    let mut key = vec![0; bytes];
    key[..8].copy_from_slice(&index.to_le_bytes());
    let identity = InputCountIdentity::new(tokenizer, false, &key);
    cache.insert(
        identity,
        InputCountEntry {
            _tokenizer: Arc::downgrade(tokenizer),
            key: key.clone(),
            count: Some(index),
            last_used: 0,
        },
    );
    (identity, key)
}

/// Single-threaded deterministic model: 32 sequential cache instances use
/// an injected estimate and each retains 128/1000 keys. This is not a
/// benchmark or a relaxed-atomic race test; those interleavings are reasoned.
#[test]
fn thirty_two_simulated_threads_each_retain_a_fair_hot_set() {
    let budget = Arc::new(AtomicUsize::new(0));
    let tokenizer: Arc<dyn TextTokenizer> = Arc::new(CountingTokenizer::default());
    let mut caches = Vec::new();
    let threads = Arc::new(AtomicUsize::new(32));
    // Model 32 live accounting threads in adversarial fill order: one
    // completely fills before the next starts accounting.
    for _ in 0..32 {
        let mut cache = InputCountCache::default();
        cache.budget = budget.clone();
        cache.thread_estimate = threads.clone();
        for index in 0usize..1000 {
            cache.epoch += 1;
            insert_test_key(&mut cache, &tokenizer, index, 16 * 1024);
        }
        caches.push(cache);
    }
    assert_eq!(budget.load(Ordering::Relaxed), INPUT_CACHE_PROCESS_BYTES);
    for cache in &mut caches {
        let mut hits = 0;
        for index in 0usize..1000 {
            let mut key = vec![0; 16 * 1024];
            key[..8].copy_from_slice(&index.to_le_bytes());
            let identity = InputCountIdentity::new(&tokenizer, false, &key);
            hits += usize::from(cache.lookup(identity, &key).0.is_some());
        }
        // 64 MiB cannot retain 32 x 1000 x 16 KiB. Every thread gets
        // the same capacity-limited 12.8% instead of later threads' 0%.
        assert_eq!(hits, 128);
        for index in 872usize..1000 {
            let mut key = vec![0; 16 * 1024];
            key[..8].copy_from_slice(&index.to_le_bytes());
            let identity = InputCountIdentity::new(&tokenizer, false, &key);
            assert_eq!(cache.lookup(identity, &key).0, Some(Some(index)));
        }
    }
    drop(caches);
    assert_eq!(budget.load(Ordering::Relaxed), 0);
}

#[test]
fn joining_threads_reclaim_an_early_threads_excess_on_a_cache_hit() {
    let mut cache = InputCountCache::default();
    let tokenizer: Arc<dyn TextTokenizer> = Arc::new(CountingTokenizer::default());
    let mut newest = None;
    for index in 0..1000 {
        cache.epoch += 1;
        newest = Some(insert_test_key(&mut cache, &tokenizer, index, 16 * 1024));
    }
    assert_eq!(cache.entries.len(), 1000);
    assert_eq!(cache.bytes, 1000 * 16 * 1024);
    cache.thread_estimate.store(32, Ordering::Relaxed);
    // Other joining caches occupy the rest of the shared process cap.
    let other_bytes = INPUT_CACHE_PROCESS_BYTES - cache.bytes;
    cache
        .budget
        .store(INPUT_CACHE_PROCESS_BYTES, Ordering::Relaxed);
    let (identity, key) = newest.unwrap();
    assert_eq!(cache.lookup(identity, &key).0, Some(Some(999)));
    assert_eq!(cache.entries.len(), 128);
    assert_eq!(cache.bytes, INPUT_CACHE_PROCESS_BYTES / 32);
    assert_eq!(
        cache.budget.load(Ordering::Relaxed),
        other_bytes + cache.bytes
    );
    // Without that refund, the process cap would starve this joining cache.
    let mut newcomer = InputCountCache::default();
    newcomer.budget = cache.budget.clone();
    newcomer.thread_estimate = cache.thread_estimate.clone();
    insert_test_key(&mut newcomer, &tokenizer, 1000, 16 * 1024);
    assert_eq!(newcomer.entries.len(), 1);
}

#[test]
fn failed_net_reservation_preserves_live_entries_and_recency() {
    let mut cache = InputCountCache::default();
    let tokenizer: Arc<dyn TextTokenizer> = Arc::new(CountingTokenizer::default());
    let (identity, key) = insert_test_key(&mut cache, &tokenizer, 0, 64);
    cache
        .budget
        .store(INPUT_CACHE_PROCESS_BYTES, Ordering::Relaxed);
    insert_test_key(&mut cache, &tokenizer, 1, 128);
    assert_eq!(cache.bytes, 64);
    assert_eq!(cache.entries.len(), 1);
    assert_eq!(cache.recency.len(), 1);
    assert_eq!(cache.lookup(identity, &key).0, Some(Some(0)));
    // Equal-size replacement transfers our reservation even at process cap.
    let (replacement, key) = insert_test_key(&mut cache, &tokenizer, 2, 64);
    assert_eq!(cache.lookup(replacement, &key).0, Some(Some(2)));
    assert!(!cache.entries.contains_key(&identity));
    assert_eq!(
        cache.budget.load(Ordering::Relaxed),
        INPUT_CACHE_PROCESS_BYTES
    );
}

#[test]
fn failed_admission_at_local_entry_limit_does_not_waste_evictions() {
    let mut cache = InputCountCache::default();
    let tokenizer: Arc<dyn TextTokenizer> = Arc::new(CountingTokenizer::default());
    for index in 0..INPUT_CACHE_ENTRIES {
        cache.epoch += 1;
        insert_test_key(&mut cache, &tokenizer, index, 8);
    }
    assert_eq!(cache.entries.len(), INPUT_CACHE_ENTRIES);
    cache
        .budget
        .store(INPUT_CACHE_PROCESS_BYTES, Ordering::Relaxed);
    // Even reclaiming all 32 KiB of our keys cannot fund this 64 KiB key.
    // Reserving before evicting is what keeps this rejection from
    // discarding the oldest entry pointlessly.
    insert_test_key(
        &mut cache,
        &tokenizer,
        INPUT_CACHE_ENTRIES,
        INPUT_CACHE_KEY_BYTES,
    );
    assert_eq!(cache.entries.len(), INPUT_CACHE_ENTRIES);
    assert_eq!(cache.recency.len(), INPUT_CACHE_ENTRIES);
    assert_eq!(cache.bytes, 8 * INPUT_CACHE_ENTRIES);
    for index in 0..INPUT_CACHE_ENTRIES {
        let key = index.to_le_bytes();
        let identity = InputCountIdentity::new(&tokenizer, false, &key);
        assert_eq!(cache.lookup(identity, &key).0, Some(Some(index)));
    }
}

#[test]
fn admission_sweeps_dead_tokenizers_and_refunds_their_keys() {
    let mut cache = InputCountCache::default();
    let tokenizer: Arc<dyn TextTokenizer> = Arc::new(CountingTokenizer::default());
    let (dead, _) = insert_test_key(&mut cache, &tokenizer, 0, 128);
    drop(tokenizer);
    let tokenizer: Arc<dyn TextTokenizer> = Arc::new(CountingTokenizer::default());
    insert_test_key(&mut cache, &tokenizer, 1, 64);
    assert!(cache.entries.contains_key(&dead), "scans are amortized");
    for index in 2..=INPUT_DEAD_SWEEP_ADMISSIONS {
        insert_test_key(&mut cache, &tokenizer, index, 64);
    }
    assert!(!cache.entries.contains_key(&dead));
    assert_eq!(cache.bytes, INPUT_DEAD_SWEEP_ADMISSIONS * 64);
    assert_eq!(cache.budget.load(Ordering::Relaxed), cache.bytes);
}

#[test]
fn exhausted_process_budget_skips_insert_without_changing_count_or_leaking_bytes() {
    reset_input_cache();
    let budget = Arc::new(AtomicUsize::new(INPUT_CACHE_PROCESS_BYTES));
    INPUT_COUNTS.with(|cache| cache.borrow_mut().budget = budget.clone());
    let tokenizer = Arc::new(CountingTokenizer::default());
    let counter = EndpointInputTokenCounter::new(tokenizer.clone(), false);
    let inputs = payload(&["exact even when full"], 3);
    for _ in 0..4 {
        assert_eq!(counter.count_extracted(&inputs).unwrap(), Some(23));
    }
    INPUT_COUNTS.with(|cache| {
        let cache = cache.borrow();
        assert!(cache.entries.is_empty());
        assert!(cache.recency.is_empty());
        assert_eq!(cache.bytes, 0);
    });
    assert_eq!(tokenizer.calls.load(Ordering::Relaxed), 4);
    assert_eq!(budget.load(Ordering::Relaxed), INPUT_CACHE_PROCESS_BYTES);
    reset_input_cache();
    assert_eq!(budget.load(Ordering::Relaxed), INPUT_CACHE_PROCESS_BYTES);
}

#[test]
fn process_counter_refunds_real_eviction_cache_drop_and_accounting_thread_exit() {
    fn insert(cache: &mut InputCountCache, tokenizer: &Arc<dyn TextTokenizer>, index: usize) {
        // Distinct exact keys with controlled retained capacity.
        let mut key = Vec::with_capacity(64);
        key.extend_from_slice(index.to_string().as_bytes());
        let identity = InputCountIdentity::new(tokenizer, false, &key);
        cache.insert(
            identity,
            InputCountEntry {
                _tokenizer: Arc::downgrade(tokenizer),
                key,
                count: Some(index),
                last_used: 0,
            },
        );
    }
    let budget = Arc::new(AtomicUsize::new(0));
    let tokenizer: Arc<dyn TextTokenizer> = Arc::new(CountingTokenizer::default());
    {
        let mut cache = InputCountCache::default();
        cache.budget = budget.clone();
        for index in 0..INPUT_CACHE_ENTRIES {
            insert(&mut cache, &tokenizer, index);
        }
        assert_eq!(budget.load(Ordering::Relaxed), 64 * INPUT_CACHE_ENTRIES);
        insert(&mut cache, &tokenizer, INPUT_CACHE_ENTRIES);
        assert_eq!(cache.entries.len(), INPUT_CACHE_ENTRIES);
        assert_eq!(
            budget.load(Ordering::Relaxed),
            64 * INPUT_CACHE_ENTRIES,
            "eviction must refund the displaced key before reserving its replacement"
        );
    }
    assert_eq!(
        budget.load(Ordering::Relaxed),
        0,
        "cache Drop refunds all retained capacity"
    );
    let thread_budget = budget.clone();
    std::thread::spawn(move || {
        reset_input_cache();
        INPUT_COUNTS.with(|cache| cache.borrow_mut().budget = thread_budget.clone());
        let tokenizer = Arc::new(CountingTokenizer::default());
        let counter = EndpointInputTokenCounter::new(tokenizer, false);
        for _ in 0..2 {
            assert_eq!(
                counter.count_extracted(&payload(&["thread"], 0)).unwrap(),
                Some(6)
            );
        }
        assert!(thread_budget.load(Ordering::Relaxed) > 0);
    })
    .join()
    .unwrap();
    assert_eq!(
        budget.load(Ordering::Relaxed),
        0,
        "thread exit refunds its TLS cache"
    );
}

#[test]
fn count_eviction_pressure_preserves_a_recent_static_input_and_recounts_the_oldest() {
    reset_input_cache();
    let tokenizer = Arc::new(CountingTokenizer::default());
    let counter = EndpointInputTokenCounter::new(tokenizer.clone(), false);
    for template in 0..INPUT_CACHE_ENTRIES {
        let inputs = payload(&[&format!("static-{template}")], 0);
        for _ in 0..2 {
            counter.count_extracted(&inputs).unwrap();
        }
    }
    let recent = payload(&["static-0"], 0);
    counter.count_extracted(&recent).unwrap();
    let before = tokenizer.calls.load(Ordering::Relaxed);
    for _ in 0..2 {
        counter.count_extracted(&payload(&["new"], 0)).unwrap();
    }
    counter.count_extracted(&recent).unwrap();
    assert_eq!(tokenizer.calls.load(Ordering::Relaxed), before + 2);
    counter.count_extracted(&payload(&["static-1"], 0)).unwrap();
    assert_eq!(tokenizer.calls.load(Ordering::Relaxed), before + 3);
}

#[test]
fn input_cache_keys_exact_text_template_tools_tokens_and_policy() {
    reset_input_cache();
    let tokenizer = Arc::new(CountingTokenizer::default());
    let templated = EndpointInputTokenCounter::new(tokenizer.clone(), true);
    let bare = EndpointInputTokenCounter::new(tokenizer.clone(), false);
    let mut inputs = payload(&["hello"], 0);
    inputs.messages = Some(vec![
        serde_json::json!({"role": "user", "content": "hello"}),
    ]);
    let initial = templated.count_extracted(&inputs).unwrap().unwrap();
    assert_eq!(templated.count_extracted(&inputs).unwrap(), Some(initial));
    assert_eq!(templated.count_extracted(&inputs).unwrap(), Some(initial));
    assert_eq!(bare.count_extracted(&inputs).unwrap(), Some(5));
    inputs.messages.as_mut().unwrap()[0]["role"] = "assistant".into();
    assert_ne!(templated.count_extracted(&inputs).unwrap(), Some(initial));
    inputs.tool_texts.push("tool".into());
    let with_tools = templated.count_extracted(&inputs).unwrap().unwrap();
    inputs.pretokenised_token_count = 7;
    assert_eq!(
        templated.count_extracted(&inputs).unwrap(),
        Some(with_tools + 7)
    );
    inputs.texts = vec!["changed".into()];
    assert_eq!(bare.count_extracted(&inputs).unwrap(), Some(14));
    assert_eq!(tokenizer.template_calls.load(Ordering::Relaxed), 5);

    // Identical diagnostic names do not establish tokenizer identity.
    let other = Arc::new(CountingTokenizer::default());
    let other_counter = EndpointInputTokenCounter::new(other.clone(), false);
    assert_eq!(other_counter.count_extracted(&inputs).unwrap(), Some(14));
    assert_eq!(other.calls.load(Ordering::Relaxed), 1);
}

#[test]
fn input_cache_retains_absence_and_real_zero_but_not_failures() {
    reset_input_cache();
    let tokenizer = Arc::new(CountingTokenizer::default());
    let counter = EndpointInputTokenCounter::new(tokenizer.clone(), true);
    let mut inputs = payload(&[], 0);
    inputs.messages = Some(vec![serde_json::json!({"role": "textless"})]);
    for _ in 0..3 {
        assert_eq!(counter.count_extracted(&inputs).unwrap(), None);
    }
    assert_eq!(tokenizer.template_calls.load(Ordering::Relaxed), 2);
    assert_eq!(
        counter.count_extracted(&payload(&[""], 0)).unwrap(),
        Some(0)
    );
    assert_eq!(
        counter.count_extracted(&payload(&[""], 0)).unwrap(),
        Some(0)
    );
    assert_eq!(
        counter.count_extracted(&payload(&[""], 0)).unwrap(),
        Some(0)
    );
    assert_eq!(tokenizer.calls.load(Ordering::Relaxed), 2);

    tokenizer.fails.store(true, Ordering::Relaxed);
    let failed = payload(&["retry"], 0);
    assert!(counter.count_extracted(&failed).is_err());
    assert!(counter.count_extracted(&failed).is_err());
    // A failed template with no bare text still yields absent ISL, but
    // that absence must not mask a later successful template invocation.
    inputs.messages = Some(vec![serde_json::json!({"role": "user"})]);
    assert_eq!(counter.count_extracted(&inputs).unwrap(), None);
    tokenizer.fails.store(false, Ordering::Relaxed);
    assert!(counter.count_extracted(&inputs).unwrap().is_some());
    assert_eq!(counter.count_extracted(&failed).unwrap(), Some(5));
    assert_eq!(tokenizer.calls.load(Ordering::Relaxed), 5);
}

#[test]
fn input_cache_is_per_os_thread_and_does_not_retain_tokenizer_values() {
    reset_input_cache();
    let tokenizer = Arc::new(CountingTokenizer::default());
    let counter = Arc::new(EndpointInputTokenCounter::new(tokenizer.clone(), false));
    for _ in 0..3 {
        assert_eq!(
            counter.count_extracted(&payload(&["same"], 0)).unwrap(),
            Some(4)
        );
    }
    let worker = counter.clone();
    std::thread::spawn(move || {
        for _ in 0..3 {
            assert_eq!(
                worker.count_extracted(&payload(&["same"], 0)).unwrap(),
                Some(4)
            );
        }
    })
    .join()
    .unwrap();
    assert_eq!(tokenizer.calls.load(Ordering::Relaxed), 4);
    let weak = Arc::downgrade(&tokenizer);
    drop(counter);
    drop(tokenizer);
    assert!(weak.upgrade().is_none());
}

#[test]
fn input_cache_is_bounded_and_oversized_inputs_are_still_counted() {
    INPUT_COUNTS.with(|cache| *cache.borrow_mut() = InputCountCache::default());
    let tokenizer = Arc::new(CountingTokenizer::default());
    let counter = EndpointInputTokenCounter::new(tokenizer.clone(), false);
    let first = payload(&["first"], 0);
    for _ in 0..2 {
        assert_eq!(counter.count_extracted(&first).unwrap(), Some(5));
    }
    for index in 0..INPUT_CACHE_ENTRIES {
        for _ in 0..2 {
            counter
                .count_extracted(&payload(&[&format!("input-{index}")], 0))
                .unwrap();
        }
    }
    counter.count_extracted(&first).unwrap();
    assert_eq!(
        tokenizer.calls.load(Ordering::Relaxed),
        2 * INPUT_CACHE_ENTRIES + 3
    );
    // Large individual entries fit the key cap, but exceed the aggregate
    // cap before reaching the entry-count cap.
    for index in 0..INPUT_CACHE_ENTRIES {
        let inputs = payload(
            &[&format!("{index}{}", "x".repeat(INPUT_CACHE_KEY_BYTES / 2))],
            0,
        );
        for _ in 0..2 {
            counter.count_extracted(&inputs).unwrap();
        }
    }
    INPUT_COUNTS.with(|cache| {
        let cache = cache.borrow();
        assert!(cache.entries.len() < INPUT_CACHE_ENTRIES);
        assert!(cache.bytes <= INPUT_CACHE_BYTES);
    });
    let oversized = payload(&[&"x".repeat(INPUT_CACHE_KEY_BYTES)], 0);
    assert!(InputCountKey::for_extracted(&oversized, false).is_none());
    let before = tokenizer.calls.load(Ordering::Relaxed);
    for _ in 0..2 {
        assert_eq!(
            counter.count_extracted(&oversized).unwrap(),
            Some(INPUT_CACHE_KEY_BYTES)
        );
    }
    assert_eq!(tokenizer.calls.load(Ordering::Relaxed), before + 2);
}

#[test]
fn cache_hit_refreshes_lru_and_weak_identity_reserves_a_dropped_allocation() {
    fn admit(
        cache: &mut InputCountCache,
        tokenizer: &Arc<dyn TextTokenizer>,
        key: Vec<u8>,
    ) -> InputCountIdentity {
        let identity = InputCountIdentity::new(tokenizer, false, &key);
        assert_eq!(cache.lookup(identity, &key), (None, false));
        assert_eq!(cache.lookup(identity, &key), (None, true));
        cache.insert(
            identity,
            InputCountEntry {
                _tokenizer: Arc::downgrade(tokenizer),
                key,
                count: Some(42),
                last_used: 0,
            },
        );
        identity
    }
    let tokenizer: Arc<dyn TextTokenizer> = Arc::new(CountingTokenizer::default());
    let mut cache = InputCountCache::default();
    let first = admit(&mut cache, &tokenizer, b"first".to_vec());
    let second = admit(&mut cache, &tokenizer, b"second".to_vec());
    for index in 2..INPUT_CACHE_ENTRIES {
        admit(&mut cache, &tokenizer, index.to_string().into_bytes());
    }
    assert_eq!(cache.lookup(first, b"first"), (Some(Some(42)), false));
    admit(&mut cache, &tokenizer, b"newest".to_vec());
    assert!(cache.entries.contains_key(&first));
    assert!(
        !cache.entries.contains_key(&second),
        "a hit must refresh recency rather than preserve FIFO order"
    );
    let address = Arc::as_ptr(&tokenizer);
    let weak = Arc::downgrade(&tokenizer);
    drop(tokenizer);
    assert!(weak.upgrade().is_none());
    drop(weak);
    // The cache's Weak keeps the allocation reserved. Same-sized fresh
    // models cannot recycle its address and inherit the old count.
    for _ in 0..1024 {
        let replacement: Arc<dyn TextTokenizer> = Arc::new(CountingTokenizer::default());
        assert!(!std::ptr::addr_eq(Arc::as_ptr(&replacement), address));
        let identity = InputCountIdentity::new(&replacement, false, b"first");
        assert!(cache.lookup(identity, b"first").0.is_none());
    }
}

#[test]
fn ghost_admission_is_bounded_and_hash_collisions_cannot_supply_a_count() {
    let tokenizer: Arc<dyn TextTokenizer> = Arc::new(CountingTokenizer::default());
    let mut cache = InputCountCache::default();
    let identity = InputCountIdentity::new(&tokenizer, false, b"exact");
    cache.insert(
        identity,
        InputCountEntry {
            _tokenizer: Arc::downgrade(&tokenizer),
            key: b"exact".to_vec(),
            count: Some(99),
            last_used: 0,
        },
    );
    assert!(
        cache
            .lookup(identity, b"different key with same fingerprint")
            .0
            .is_none()
    );
    for index in 0..INPUT_GHOST_ENTRIES * 2 {
        let key = index.to_string();
        let identity = InputCountIdentity::new(&tokenizer, false, key.as_bytes());
        cache.lookup(identity, key.as_bytes());
    }
    assert!(cache.ghosts.len() <= INPUT_GHOST_ENTRIES);
    assert!(cache.ghost_order.len() <= INPUT_GHOST_ENTRIES);
}

#[test]
fn key_precheck_skips_large_text_and_template_messages_and_normalizes_empty_messages() {
    let mut inputs = payload(&[&"x".repeat(INPUT_CACHE_KEY_BYTES)], 0);
    assert!(!InputCountKey::fits_budget(&inputs, false));
    inputs.texts.clear();
    inputs.messages = Some(vec![
        serde_json::json!({"content": "x".repeat(INPUT_CACHE_KEY_BYTES)}),
    ]);
    assert!(!InputCountKey::fits_budget(&inputs, true));
    assert!(InputCountKey::fits_budget(&inputs, false));
    inputs.messages = None;
    let absent = InputCountKey::for_extracted(&inputs, true);
    inputs.messages = Some(Vec::new());
    assert_eq!(InputCountKey::for_extracted(&inputs, true), absent);
}

#[test]
fn ok_none_template_fallback_is_cached_but_dynamic_templates_are_not() {
    reset_input_cache();
    let tokenizer = Arc::new(CountingTokenizer {
        swallows_template_failure: true,
        ..CountingTokenizer::default()
    });
    tokenizer.template_fails.store(true, Ordering::Relaxed);
    let counter = EndpointInputTokenCounter::new(tokenizer.clone(), true);
    let mut inputs = payload(&["hello"], 0);
    inputs.messages = Some(vec![
        serde_json::json!({"role": "user", "content": "hello"}),
    ]);
    for _ in 0..3 {
        assert_eq!(counter.count_extracted(&inputs).unwrap(), Some(5));
    }
    tokenizer.template_fails.store(false, Ordering::Relaxed);
    assert_eq!(counter.count_extracted(&inputs).unwrap(), Some(5));
    assert_eq!(tokenizer.template_calls.load(Ordering::Relaxed), 2);

    let dynamic = Arc::new(CountingTokenizer {
        dynamic_template: true,
        ..CountingTokenizer::default()
    });
    let counter = EndpointInputTokenCounter::new(dynamic.clone(), true);
    for _ in 0..3 {
        assert!(counter.count_extracted(&inputs).unwrap().is_some());
    }
    assert_eq!(dynamic.template_calls.load(Ordering::Relaxed), 3);
}

#[test]
fn thread_teardown_counts_without_assuming_tls_destructor_order() {
    struct Teardown {
        counter: EndpointInputTokenCounter,
        result: std::sync::mpsc::Sender<(bool, Option<usize>)>,
    }
    impl Drop for Teardown {
        fn drop(&mut self) {
            let unavailable = INPUT_COUNTS.try_with(|_| ()).is_err();
            let count = self
                .counter
                .count_extracted(&payload(&["last"], 0))
                .unwrap();
            let _ = self.result.send((unavailable, count));
        }
    }
    thread_local! {
        static TEARDOWN: RefCell<Option<Teardown>> = const { RefCell::new(None) };
    }
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let tokenizer = Arc::new(CountingTokenizer::default());
        TEARDOWN.with(|slot| {
            *slot.borrow_mut() = Some(Teardown {
                counter: EndpointInputTokenCounter::new(tokenizer.clone(), false),
                result: sender,
            })
        });
        let counter = EndpointInputTokenCounter::new(tokenizer, false);
        assert_eq!(
            counter.count_extracted(&payload(&["first"], 0)).unwrap(),
            Some(5)
        );
    })
    .join()
    .unwrap();
    // Platforms need not destroy these TLS keys in the same order. Whether
    // the cache was available or not, teardown must preserve exact counting.
    let (_, count) = receiver.recv().unwrap();
    assert_eq!(count, Some(4));
}

// Oracle divergence (not ported): transformers 5.x's
// `return_dict` flip makes the oracle's records path drop the chat-template
// ISL to the bare-text count (its `isinstance(tokens, list)` gate fails on
// the returned `BatchEncoding`; executing the oracle yields templated 10
// ids vs bare 2). The native records-level counter must keep the templated
// count whenever a chat template renders — this pin guards the behavior
// the oracle lost.
struct ChatFixtureTokenizer {
    renders: bool,
}

impl crate::model::exchange::TextTokenizer for ChatFixtureTokenizer {
    fn encode(&self, text: &str) -> crate::model::exchange::TokenizerResult<Vec<u32>> {
        // One id per whitespace-separated word: the fixture body's
        // bare-text count is 2.
        Ok(text.split_whitespace().map(|_| 1_u32).collect())
    }

    fn decode(&self, _token_ids: &[u32]) -> crate::model::exchange::TokenizerResult<String> {
        Ok(String::new())
    }

    fn bos_token_id(&self) -> Option<u32> {
        None
    }

    fn eos_token_id(&self) -> Option<u32> {
        None
    }

    fn name(&self) -> &str {
        "chat-fixture"
    }

    fn apply_chat_template(
        &self,
        _messages: &[serde_json::Value],
        _add_generation_prompt: bool,
    ) -> crate::model::exchange::TokenizerResult<Option<Vec<u32>>> {
        Ok(self.renders.then(|| vec![0_u32; 10]))
    }
}

#[test]
fn endpoint_input_counter_reports_the_templated_chat_count() {
    let payload = |messages| crate::endpoints::models::ExtractedPayload {
        num_choices: 1,
        texts: vec!["hello world".to_owned()],
        tool_texts: Vec::new(),
        image_count: 0,
        owns_image_count: false,
        audio_count: 0,
        video_count: 0,
        pretokenised_token_count: 0,
        messages,
    };
    let messages = Some(vec![
        serde_json::json!({"role": "user", "content": "hello world"}),
    ]);

    let templating =
        EndpointInputTokenCounter::new(Arc::new(ChatFixtureTokenizer { renders: true }), true);
    assert_eq!(
        templating
            .count_extracted(&payload(messages.clone()))
            .unwrap(),
        Some(10),
        "a rendering chat template must win over the bare-text count (2)"
    );

    // No template renders (None) — the count degrades to the bare-text
    // path, the correct behavior for untemplated tokenizers.
    let bare =
        EndpointInputTokenCounter::new(Arc::new(ChatFixtureTokenizer { renders: false }), true);
    assert_eq!(bare.count_extracted(&payload(messages)).unwrap(), Some(2));
}

fn anthropic_canonical_body() -> Vec<u8> {
    use crate::endpoints::models::Turn;
    use crate::model::exchange::credit::CreditPhase;
    use serde_json::json;
    use {
        crate::endpoints::EndpointRegistry, crate::endpoints::PreparedRequest,
        crate::endpoints::RawEndpointConfig,
    };

    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &crate::registry::EndpointId::new("messages").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    let turns = [Turn {
        raw_messages: Some(vec![
            json!({"role":"user","content":"ask"}),
            json!({"role":"assistant","content":[{"type":"tool_use","name":"lookup","input":{"q":"x"}}]}),
            json!({"role":"user","content":[
                {"type":"tool_result","content":"done"},
                {"type":"tool_result","content":[{"type":"text","text":"nested"}]}
            ]}),
        ]),
        raw_tools: Some(vec![
            json!({"name":"lookup","description":"find","input_schema":{"type":"object"}}),
        ]),
        ..Turn::default()
    }];
    let request = PreparedRequest::new(
        "model",
        &turns,
        None,
        None,
        CreditPhase::Profiling,
        None,
        None,
        None,
    );
    endpoint
        .format_payload(&request)
        .unwrap()
        .materialize_standalone()
        .unwrap()
        .to_vec()
}

fn anthropic_inputs(body: &serde_json::Value) -> ExtractedPayload {
    use crate::endpoints::Endpoint;
    crate::endpoints::MessagesEndpoint.extract_payload_inputs(body)
}

fn anthropic_template_len() -> usize {
    serde_json::to_vec(&serde_json::json!([
        {"role":"user","content":"ask"},
        {"role":"assistant","content":""},
        {"role":"user","content":""}
    ]))
    .unwrap()
    .len()
}

#[test]
fn anthropic_canonical_body_template_and_fallback_counts() {
    let body = anthropic_canonical_body();
    for (apply_template, fails, swallows) in [
        (true, false, false),
        (true, true, true),
        (true, true, false),
        (false, false, false),
    ] {
        reset_input_cache();
        let tokenizer = Arc::new(CountingTokenizer {
            swallows_template_failure: swallows,
            ..CountingTokenizer::default()
        });
        tokenizer.template_fails.store(fails, Ordering::Relaxed);
        let counter = EndpointInputTokenCounter::new(tokenizer.clone(), apply_template);
        // 58 = name/description 6+4, schema 17, use 6+9, results 4+6, six spaces.
        let expected = if apply_template && !fails {
            anthropic_template_len() + 58
        } else {
            // Bare text adds "ask " (4 bytes) to the same 58 supplemental bytes.
            62
        };
        for _ in 0..3 {
            let sent = JsonSentRequest::new(&body, anthropic_inputs);
            assert_eq!(
                counter.count_sent_input_tokens(Uuid::nil(), &sent, 999),
                Some(expected)
            );
        }
        // Disabled: zero; Err retries all three; success/None admits on sighting two.
        let calls = if !apply_template {
            0
        } else if fails && !swallows {
            3
        } else {
            2
        };
        assert_eq!(tokenizer.template_calls.load(Ordering::Relaxed), calls);
        if apply_template && fails && !swallows {
            tokenizer.template_fails.store(false, Ordering::Relaxed);
            let sent = JsonSentRequest::new(&body, anthropic_inputs);
            // Recovery restores normalized-message JSON bytes plus the 58-byte tool ledger.
            assert_eq!(
                counter.count_sent_input_tokens(Uuid::nil(), &sent, 999),
                Some(anthropic_template_len() + 58),
                "a failed template must not cache its bare-text fallback"
            );
        }
    }
}

fn anthropic_system_body(
    system: Option<&str>,
    raw_system: Option<Vec<serde_json::Value>>,
) -> Vec<u8> {
    use crate::endpoints::models::Turn;
    use crate::model::exchange::credit::CreditPhase;
    use {
        crate::endpoints::EndpointRegistry, crate::endpoints::PreparedRequest,
        crate::endpoints::RawEndpointConfig,
    };
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &crate::registry::EndpointId::new("messages").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    let turns = [Turn {
        raw_messages: Some(vec![serde_json::json!({"role":"user","content":"ask"})]),
        raw_system,
        ..Turn::default()
    }];
    let request = PreparedRequest::new(
        "model",
        &turns,
        system.map(Into::into),
        None,
        CreditPhase::Profiling,
        None,
        None,
        None,
    );
    endpoint
        .format_payload(&request)
        .unwrap()
        .materialize_standalone()
        .unwrap()
        .to_vec()
}

#[test]
fn anthropic_system_canonical_body_rendering_and_cache_mutation() {
    use serde_json::json;
    reset_input_cache();
    let tokenizer = Arc::new(CountingTokenizer {
        render_roles: true,
        ..CountingTokenizer::default()
    });
    let counter = EndpointInputTokenCounter::new(tokenizer.clone(), true);
    let raw = vec![
        json!({"type":"text","text":"second","cache_control":{"type":"ephemeral"},"vendor":7}),
    ];
    for (stage, system, raw_system, expected_system, rendered) in [
        (
            0,
            Some("first second"),
            None,
            json!("first second"),
            "system:first second|user:ask|assistant:",
        ),
        (
            1,
            None,
            Some(raw.clone()),
            json!(raw),
            "system:second|user:ask|assistant:",
        ),
        (
            2,
            Some("first "),
            Some(raw.clone()),
            json!([{"type":"text","text":"first "},raw[0]]),
            "system:first second|user:ask|assistant:",
        ),
        (
            3,
            Some("third longer "),
            Some(raw.clone()),
            json!([{"type":"text","text":"third longer "},raw[0]]),
            "system:third longer second|user:ask|assistant:",
        ),
        (
            4,
            Some("second first"),
            None,
            json!("second first"),
            "system:second first|user:ask|assistant:",
        ),
        (5, None, None, json!(null), "user:ask|assistant:"),
    ] {
        let bytes = anthropic_system_body(system, raw_system);
        let before = bytes.clone();
        let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            body.get("system"),
            (!expected_system.is_null()).then_some(&expected_system)
        );
        for _ in 0..3 {
            let sent = JsonSentRequest::new(&bytes, anthropic_inputs);
            assert_eq!(
                counter.count_sent_input_tokens(Uuid::nil(), &sent, 999),
                Some(rendered.len())
            );
        }
        // Each changed input renders twice before second-sighting admission; the third hits.
        assert_eq!(
            tokenizer.template_calls.load(Ordering::Relaxed),
            (stage + 1) * 2
        );
        assert_eq!(tokenizer.rendered.lock().unwrap().last().unwrap(), rendered);
        assert_eq!(bytes, before);
    }
}

#[test]
fn anthropic_system_fallback_disabled_and_custom_error_retry() {
    let bytes = anthropic_system_body(Some("first second"), None);
    for (enabled, fails, swallows) in [
        (true, true, true),
        (true, true, false),
        (false, false, false),
    ] {
        reset_input_cache();
        let tokenizer = Arc::new(CountingTokenizer {
            render_roles: true,
            swallows_template_failure: swallows,
            ..CountingTokenizer::default()
        });
        tokenizer.template_fails.store(fails, Ordering::Relaxed);
        let counter = EndpointInputTokenCounter::new(tokenizer.clone(), enabled);
        for _ in 0..3 {
            let sent = JsonSentRequest::new(&bytes, anthropic_inputs);
            assert_eq!(
                counter.count_sent_input_tokens(Uuid::nil(), &sent, 999),
                Some("first second ask".len())
            );
        }
        // Disabled: zero; None caches after two; Err remains uncached for all three.
        assert_eq!(
            tokenizer.template_calls.load(Ordering::Relaxed),
            if !enabled {
                0
            } else if swallows {
                2
            } else {
                3
            }
        );
        tokenizer.template_fails.store(false, Ordering::Relaxed);
        let sent = JsonSentRequest::new(&bytes, anthropic_inputs);
        let expected = if enabled && !swallows {
            "system:first second|user:ask|assistant:"
        } else {
            "first second ask"
        };
        assert_eq!(
            counter.count_sent_input_tokens(Uuid::nil(), &sent, 999),
            Some(expected.len())
        );
    }
}

#[test]
fn anthropic_tool_changes_invalidate_cached_template_counts() {
    reset_input_cache();
    let tokenizer = Arc::new(CountingTokenizer::default());
    let counter = EndpointInputTokenCounter::new(tokenizer.clone(), true);
    let mut body: serde_json::Value = serde_json::from_slice(&anthropic_canonical_body()).unwrap();
    // Cumulative byte growth: schema +7, tool input +5, result +4; joins are unchanged.
    for (stage, additional) in [(0, 0), (1, 7), (2, 12), (3, 16)] {
        match stage {
            1 => body["tools"][0]["input_schema"]["type"] = "longer_object".into(),
            2 => body["messages"][1]["content"][0]["input"]["q"] = "longer".into(),
            3 => body["messages"][2]["content"][0]["content"] = "finished".into(),
            _ => {}
        }
        let bytes = serde_json::to_vec(&body).unwrap();
        for _ in 0..3 {
            let sent = JsonSentRequest::new(&bytes, anthropic_inputs);
            assert_eq!(
                counter.count_sent_input_tokens(Uuid::nil(), &sent, 999),
                Some(anthropic_template_len() + 58 + additional)
            );
        }
        // Each changed input renders twice before second-sighting admission; the third hits.
        assert_eq!(
            tokenizer.template_calls.load(Ordering::Relaxed),
            (stage + 1) * 2
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn anthropic_pooled_accounting_retains_supplemental_tool_text() {
    let body = anthropic_canonical_body();
    let sent = JsonSentRequest::new(&body, anthropic_inputs);
    let accounting = RecordTokenAccounting::endpoint(Arc::new(CountingTokenizer::default()), true);
    let counts = accounting
        .prepare(
            crate::request_execution::frozen_clock::FrozenClock::new().as_ref(),
            Uuid::nil(),
            None,
            Some((
                crate::request_execution::token_accounting::SentInput::Extracted(
                    crate::request_execution::token_accounting::SentRequestInputs::extracted(&sent)
                        .map(std::borrow::Cow::into_owned),
                ),
                999,
            )),
        )
        .resolve()
        .await
        .unwrap();
    // The pool preserves normalized-message JSON bytes plus the same 58-byte tool ledger.
    assert_eq!(counts.input, Some(Some(anthropic_template_len() + 58)));
}

#[test]
fn bare_texts_join_with_one_space_and_add_pretokenized_input() {
    let count = counter().count_sent_input_tokens(
        Uuid::nil(),
        &ReportedSentRequest(&payload(&["ab", "cd"], 3)),
        999,
    );
    assert_eq!(count, Some(5 + 3));
}

#[test]
fn nothing_tokenizable_is_absent_not_the_authored_length() {
    let counter = counter();
    for authored in [0, 5, 42] {
        for _ in 0..2 {
            // A live image-only body carries no known client tokens,
            // even when the authored scheduling hint is zero or positive.
            assert_eq!(
                counter.count_sent_input_tokens(
                    Uuid::new_v4(),
                    &ReportedSentRequest(&payload(&[], 0)),
                    authored,
                ),
                None
            );
            assert_eq!(
                counter.count_sent_input_tokens(
                    Uuid::new_v4(),
                    &ReportedSentRequest(&payload(&[], 7)),
                    authored,
                ),
                Some(7)
            );
            // A genuine measured empty-string count is present zero.
            assert_eq!(
                counter.count_sent_input_tokens(
                    Uuid::new_v4(),
                    &ReportedSentRequest(&payload(&[""], 0)),
                    authored,
                ),
                Some(0)
            );
        }
    }
}

#[test]
fn json_sent_request_decodes_the_exact_body_after_send() {
    let sent = JsonSentRequest::new(br#"{"prompt":"hello"}"#, |body: &serde_json::Value| {
        payload(&[body["prompt"].as_str().unwrap()], 0)
    });
    assert_eq!(
        counter().count_sent_input_tokens(Uuid::nil(), &sent, 0),
        Some(5)
    );
    let opaque = JsonSentRequest::new(b"not json", |_: &serde_json::Value| unreachable!());
    assert_eq!(
        counter().count_sent_input_tokens(Uuid::nil(), &opaque, 9),
        None
    );
}

#[test]
fn deep_shared_request_freezes_template_and_drops_deep_messages() {
    let deep = format!(
        "{{\"outer\":{}{{\"n\":1}}{}}}",
        "[".repeat(253),
        "]".repeat(253),
    );
    let body = format!(
        "{{\"messages\":[{{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{{\"function\":{{\"name\":\"deep\",\"arguments\":\"hello\"}},\"metadata\":{deep}}}]}}]}}"
    );
    let extract = std::sync::Arc::new(|body: &serde_json::Value| {
        let mut extracted = payload(&["hello"], 0);
        extracted.messages = body["messages"].as_array().cloned();
        extracted
    });
    let prepare = std::sync::Arc::new(|extracted: &ExtractedPayload| {
        assert!(extracted.messages.is_some());
        Ok(Some(PreparedChatTemplate::TokenCount(5)))
    });
    let sent = JsonSentRequest::new_shared(body.as_bytes(), extract, prepare);
    let extracted = sent.extracted().expect("deep extraction succeeds");
    assert!(matches!(
        sent.prepared_chat_template(),
        Some(Ok(Some(PreparedChatTemplate::TokenCount(5))))
    ));
    assert!(extracted.messages.is_none());
    assert_eq!(extracted.texts, ["hello"]);
}

/// Deliberately preserves a recursive message metadata tree, unlike the builtin
/// Chat extractor's normalized projection, so the deep-template guard is real.
#[derive(Debug)]
struct DeepMessageEndpoint {
    inner: Arc<dyn crate::endpoints::PreparedEndpoint>,
}

impl crate::endpoints::PreparedEndpoint for DeepMessageEndpoint {
    fn config(&self) -> &crate::endpoints::EffectiveEndpointConfig {
        self.inner.config()
    }
    fn format_payload(
        &self,
        request: &crate::endpoints::PreparedRequest<'_>,
    ) -> crate::endpoints::models::EndpointResult<crate::segment_store::body_plan::BodyPlan> {
        self.inner.format_payload(request)
    }
    fn headers(&self) -> &crate::model::exchange::headers::HeaderList {
        self.inner.headers()
    }
    fn readiness_policy(
        &self,
        model: &str,
    ) -> crate::endpoints::models::EndpointResult<crate::endpoints::ReadinessPolicy> {
        self.inner.readiness_policy(model)
    }
    fn parse_response(
        &self,
        response: &crate::model::exchange::endpoint_models::ServerResponse,
    ) -> crate::endpoints::models::EndpointResult<
        Option<crate::model::exchange::endpoint_models::ParsedResponse>,
    > {
        self.inner.parse_response(response)
    }
    fn extract_payload_inputs(&self, body: &serde_json::Value) -> ExtractedPayload {
        let mut extracted = payload(&["hello"], 0);
        extracted.messages = body["messages"].as_array().cloned();
        extracted
    }
    fn build_assistant_turn(
        &self,
        record: &crate::model::exchange::endpoint_models::RequestRecord,
    ) -> crate::endpoints::models::EndpointResult<Option<crate::endpoints::models::Turn>> {
        self.inner.build_assistant_turn(record)
    }
    fn captures_assistant_turn(&self) -> bool {
        self.inner.captures_assistant_turn()
    }
}

async fn assert_deep_template_count(dynamic_template: bool, apply_chat_template: bool) {
    let tokenizer = std::sync::Arc::new(CountingTokenizer {
        dynamic_template,
        ..CountingTokenizer::default()
    });
    let accounting = RecordTokenAccounting::new(
        tokenizer.clone(),
        std::sync::Arc::new(EndpointInputTokenCounter::new(
            tokenizer.clone(),
            apply_chat_template,
        )),
    );
    let deep = format!(
        "{{\"outer\":{}{{\"n\":1}}{}}}",
        "[".repeat(253),
        "]".repeat(253),
    );
    let body = format!(
        "{{\"messages\":[{{\"role\":\"user\",\"content\":\"hello\",\"metadata\":{deep}}}]}}"
    );
    let expected = if apply_chat_template {
        body.len() - "{\"messages\":".len() - 1
    } else {
        "hello".len()
    };
    let endpoint = crate::endpoints::EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &crate::registry::EndpointId::new("chat").unwrap(),
            crate::endpoints::RawEndpointConfig::default(),
        )
        .unwrap()
        .into();
    let endpoint: Arc<dyn crate::endpoints::PreparedEndpoint> =
        Arc::new(DeepMessageEndpoint { inner: endpoint });
    let sent = SentInput::Json {
        body: bytes::Bytes::from(body).into(),
        endpoint,
        deep: DeepJson::Allow,
    };
    let pending = accounting.prepare(
        &crate::clock::SimClock::new(),
        Uuid::nil(),
        None,
        Some((sent, 0)),
    );
    assert_eq!(tokenizer.template_calls.load(Ordering::Relaxed), 0);
    let counts = pending
        .resolve()
        .await
        .expect("deep template count resolves");
    assert_eq!(counts.input, Some(Some(expected)));
    if apply_chat_template {
        assert!(expected > 5, "frozen template differs from plain text");
    }
    assert_eq!(
        tokenizer.template_calls.load(Ordering::Relaxed),
        usize::from(apply_chat_template),
        "disabled templating must not render on the deep worker"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn deep_dynamic_template_is_consumed_from_frozen_input() {
    assert_deep_template_count(true, true).await;
}

#[tokio::test(flavor = "current_thread")]
async fn deep_static_template_is_frozen_on_the_worker() {
    assert_deep_template_count(false, true).await;
}

#[tokio::test(flavor = "current_thread")]
async fn deep_disabled_template_uses_bare_text_without_rendering() {
    assert_deep_template_count(false, false).await;
}

#[test]
fn pinned_sent_request_defers_reading_and_decodes_once_across_fragment_boundaries() {
    use crate::model::exchange::transport::body_views::BodyChunks;
    use bytes::Bytes;
    use std::sync::atomic::AtomicUsize;
    struct Chunks {
        bytes: Vec<Bytes>,
        reads: AtomicUsize,
    }
    impl BodyChunks for Chunks {
        fn chunk_count(&self) -> usize {
            self.bytes.len()
        }
        fn chunk(&self, index: usize) -> &[u8] {
            self.reads.fetch_add(1, Ordering::Relaxed);
            &self.bytes[index]
        }
    }
    let wire = Bytes::from_static(br#"{"prompt":"hello","n":2}"#);
    for split in 1..wire.len() {
        let owner = Arc::new(Chunks {
            bytes: vec![wire.slice(..split), wire.slice(split..)],
            reads: AtomicUsize::new(0),
        });
        let body = WireBody::Views(PinnedBody::new(owner.clone()).unwrap());
        owner.reads.store(0, Ordering::Relaxed);
        let extractions = std::cell::Cell::new(0);
        let sent = JsonSentRequest::from_wire(&body, |body: &serde_json::Value| {
            extractions.set(extractions.get() + 1);
            let mut inputs = payload(&[body["prompt"].as_str().unwrap()], 0);
            inputs.num_choices = body["n"].as_u64().unwrap();
            inputs
        });
        assert_eq!(
            AuthoredInputTokenCounter.count_sent_input_tokens(Uuid::nil(), &sent, 17),
            Some(17)
        );
        assert_eq!(
            owner.reads.load(Ordering::Relaxed),
            0,
            "retention and authored accounting must not read wire"
        );
        assert_eq!(sent.extracted().unwrap().num_choices, 2);
        let reads = owner.reads.load(Ordering::Relaxed);
        assert!(reads > 0);
        assert_eq!(sent.extracted().unwrap().num_choices, 2);
        assert_eq!(owner.reads.load(Ordering::Relaxed), reads);
        assert_eq!(extractions.get(), 1);
    }
}

/// The dispatch accounting seam reads a pinned body as a wire view rather
/// than copying it to contiguous bytes first. Both forms must decode to the
/// exact same extracted payload, at every fragment boundary.
#[test]
fn wire_and_contiguous_sent_requests_extract_identically() {
    use crate::model::exchange::transport::body_views::BodyChunks;
    use crate::model::exchange::transport::body_views::PinnedBody;
    use crate::model::exchange::transport::body_views::WireBody;
    use bytes::Bytes;
    use std::sync::Arc;
    struct Chunks(Vec<Bytes>);
    impl BodyChunks for Chunks {
        fn chunk_count(&self) -> usize {
            self.0.len()
        }
        fn chunk(&self, index: usize) -> &[u8] {
            &self.0[index]
        }
    }
    let wire = Bytes::from_static(br#"{"prompt":"hello","n":2,"image_count":3}"#);
    let extract = |body: &serde_json::Value| {
        let mut inputs = payload(&[body["prompt"].as_str().unwrap()], 0);
        inputs.num_choices = body["n"].as_u64().unwrap();
        inputs.image_count = body["image_count"].as_u64().unwrap() as u32;
        inputs
    };
    let expected = JsonSentRequest::new(&wire, extract)
        .extracted()
        .unwrap()
        .into_owned();
    for split in 1..wire.len() {
        let owner = Arc::new(Chunks(vec![wire.slice(..split), wire.slice(split..)]));
        let body = WireBody::Views(PinnedBody::new(owner).unwrap());
        let sent = JsonSentRequest::from_wire(&body, extract);
        assert_eq!(
            sent.extracted().unwrap().into_owned(),
            expected,
            "pinned body split at {split} must extract like the contiguous bytes"
        );
    }
    let contiguous = WireBody::Contiguous(wire.clone());
    assert_eq!(
        JsonSentRequest::from_wire(&contiguous, extract)
            .extracted()
            .unwrap()
            .into_owned(),
        expected
    );
}

#[test]
fn authored_policy_never_decodes_the_body() {
    let sent = JsonSentRequest::new(
        br#"{"prompt":"x"}"#,
        |_: &serde_json::Value| -> ExtractedPayload {
            panic!("authored accounting must not extract the sent body")
        },
    );
    for authored in [0, 5, 11] {
        assert_eq!(
            AuthoredInputTokenCounter.count_sent_input_tokens(Uuid::nil(), &sent, authored),
            Some(authored)
        );
    }
}

/// Encodes every input to a fixed-length token run, so a count identifies
/// which tokenizer produced it without depending on the text.
struct FixedCountTokenizer(usize);

impl TextTokenizer for FixedCountTokenizer {
    fn encode(&self, _text: &str) -> crate::model::exchange::TokenizerResult<Vec<u32>> {
        Ok(vec![1; self.0])
    }

    fn decode(&self, _token_ids: &[u32]) -> crate::model::exchange::TokenizerResult<String> {
        Err(crate::model::exchange::TokenizerError::Decode(
            "decode is not used by this test".into(),
        ))
    }

    fn bos_token_id(&self) -> Option<u32> {
        None
    }

    fn eos_token_id(&self) -> Option<u32> {
        None
    }

    fn name(&self) -> &str {
        "fixed-count"
    }
}

async fn input_count_for_model(
    accounting: &RecordTokenAccounting,
    model: &str,
    text: &str,
) -> Option<usize> {
    let payload = payload(&[text], 0);
    let sent = ReportedSentRequest(&payload);
    accounting
        .for_model(model)
        .prepare(
            crate::request_execution::frozen_clock::FrozenClock::new().as_ref(),
            Uuid::new_v4(),
            None,
            Some((
                crate::request_execution::token_accounting::SentInput::Extracted(
                    crate::request_execution::token_accounting::SentRequestInputs::extracted(&sent)
                        .map(std::borrow::Cow::into_owned),
                ),
                text.len(),
            )),
        )
        .resolve()
        .await
        .expect("a scaffold tokenizer never fails")
        .input
        .flatten()
}

/// The oracle tokenizes each request with the tokenizer of the wire model it
/// names (`InferenceResultParser.get_tokenizer(request_record.model_name)`).
/// A run's default accounting must not leak onto a model that has its own.
#[tokio::test(flavor = "current_thread")]
async fn per_model_accounting_uses_the_requests_own_tokenizer() {
    reset_input_cache();
    let accounting = RecordTokenAccounting::endpoint(Arc::new(ScalarOnlyTokenizer), false)
        .with_models(BTreeMap::from([(
            "model-b".to_string(),
            RecordTokenAccounting::endpoint(Arc::new(FixedCountTokenizer(7)), false),
        )]));

    // Ten scalar bytes on the default tokenizer.
    assert_eq!(
        input_count_for_model(&accounting, "model-a", "abcdefghij").await,
        Some(10)
    );
    // The same text on the model with its own tokenizer.
    assert_eq!(
        input_count_for_model(&accounting, "model-b", "abcdefghij").await,
        Some(7)
    );
    // A model the run never listed keeps the default, which is also what a
    // single-model run does for its one model.
    assert_eq!(
        input_count_for_model(&accounting, "model-c", "abcdefghij").await,
        Some(10)
    );
}

/// A run with no per-model table resolves to itself, so the single-tokenizer
/// path is unchanged and pays no lookup allocation.
#[test]
fn accounting_without_per_model_overrides_resolves_to_itself() {
    let accounting = RecordTokenAccounting::endpoint(Arc::new(ScalarOnlyTokenizer), false);
    for model in ["model-a", "", "model-b"] {
        assert!(std::ptr::eq(accounting.for_model(model), &accounting));
    }
}

/// A tool-result message carries a `tool_call_id` the chat template consumes.
///
/// The oracle counts the templated input, not the bare text: dropping the id
/// changes the rendered prompt, and a cached fallback for a *missing* id must
/// never poison the id-bearing request that follows it.
#[test]
fn tool_result_call_id_preserves_real_templated_input_count() {
    use crate::endpoints::extract_payload;
    use crate::tokenizers::HuggingFaceTokenizer;
    use serde_json::{Map, json};

    let directory = tempfile::tempdir().unwrap();
    let vocab: Map<String, serde_json::Value> = [
        "[UNK]",
        "user",
        "Weather?",
        "tool",
        "Sunny",
        "abc123def",
        "assistant",
    ]
    .into_iter()
    .enumerate()
    .map(|(id, token)| (token.to_owned(), json!(id)))
    .collect();
    std::fs::write(
        directory.path().join("tokenizer.json"),
        serde_json::to_vec(&json!({
            "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
            "normalizer": null, "pre_tokenizer": {"type": "WhitespaceSplit"},
            "post_processor": null, "decoder": null,
            "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "[UNK]"}
        }))
        .unwrap(),
    )
    .unwrap();
    std::fs::write(
        directory.path().join("tokenizer_config.json"),
        serde_json::to_vec(&json!({"chat_template": concat!(
            "{% for message in messages %}",
            "{% if message.role == 'tool' %}",
            "{% if message.tool_call_id is not defined %}",
            "{{ raise_exception('Tool results require tool_call_id') }}",
            "{% endif %}{{ message.tool_call_id }} ",
            "{% endif %}{{ message.role }} {{ message.content }} ",
            "{% endfor %}assistant",
        )}))
        .unwrap(),
    )
    .unwrap();
    let tokenizer = Arc::new(HuggingFaceTokenizer::from_directory(directory.path()).unwrap());
    let counter = EndpointInputTokenCounter::new(tokenizer.clone(), true);
    let body = json!({"messages": [
        {"role": "user", "content": "Weather?"},
        {"role": "tool", "content": "Sunny", "tool_call_id": "abc123def"},
    ]});
    let extracted = extract_payload(&body);
    let messages = extracted.messages.as_deref().unwrap();
    // user Weather? abc123def tool Sunny assistant: six independent words.
    assert_eq!(
        tokenizer
            .apply_chat_template(messages, true)
            .unwrap()
            .map(|tokens| tokens.len()),
        Some(6)
    );
    assert_eq!(tokenizer.count(&extracted.texts.join(" ")).unwrap(), 2);

    let missing_body = json!({"messages": [
        {"role": "user", "content": "Weather?"},
        {"role": "tool", "content": "Sunny"},
    ]});
    let missing = extract_payload(&missing_body);
    assert!(
        tokenizer
            .apply_chat_template(missing.messages.as_deref().unwrap(), true)
            .unwrap()
            .is_none()
    );

    reset_input_cache();
    let missing_bytes = serde_json::to_vec(&missing_body).unwrap();
    let missing_sent = JsonSentRequest::new(&missing_bytes, extract_payload);
    for _ in 0..2 {
        assert_eq!(
            counter.count_sent_input_tokens(Uuid::nil(), &missing_sent, 999),
            Some(2)
        );
    }
    // A cached missing-ID fallback must never poison the ID-bearing request.
    let body_bytes = serde_json::to_vec(&body).unwrap();
    let sent = JsonSentRequest::new(&body_bytes, extract_payload);
    for _ in 0..2 {
        assert_eq!(
            counter.count_sent_input_tokens(Uuid::nil(), &sent, 999),
            Some(6)
        );
    }
}

/// The ids a token-only host submits are live accounting's own rendering:
/// for every payload shape their length is the live count.
#[test]
fn encoded_input_ids_have_the_live_count() {
    let tokenizer: Arc<dyn TextTokenizer> =
        Arc::new(crate::tokenizers::TiktokenTokenizer::builtin());
    let counter = EndpointInputTokenCounter::new(tokenizer.clone(), false);
    for payload in [
        serde_json::json!({"messages": [{"role": "user", "content": "hello there"}]}),
        serde_json::json!({
            "messages": [{"role": "system", "content": "rules"}, {"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "read_file",
                "parameters": {"type": "object"}}}]
        }),
        serde_json::json!({"prompt": "complete this"}),
    ] {
        let extracted = crate::endpoints::extract_payload(&payload);
        let ids = counter.encode_extracted(&extracted).unwrap().unwrap();
        assert_eq!(
            Some(ids.len()),
            counter.count_extracted(&extracted).unwrap(),
            "{payload}"
        );
        assert_eq!(ids, tokenizer.encode(&extracted.texts.join(" ")).unwrap());
    }
    let empty = crate::endpoints::extract_payload(&serde_json::json!({}));
    assert_eq!(counter.encode_extracted(&empty).unwrap(), None);
}

/// The ids path calls the same template as the count: a dynamic template is
/// refused, a template that declines falls back to bare text, and a
/// rendered template's ids have the template count.
#[test]
fn encoded_input_ids_follow_the_template_policy() {
    let messages = Some(vec![serde_json::json!({"role": "user", "content": "hi"})]);
    let extracted = ExtractedPayload {
        texts: vec!["hi".into(), "tool".into()],
        tool_texts: vec!["tool".into()],
        messages,
        ..ExtractedPayload::default()
    };
    let dynamic = EndpointInputTokenCounter::new(
        Arc::new(CountingTokenizer {
            dynamic_template: true,
            ..CountingTokenizer::default()
        }),
        true,
    );
    assert!(dynamic.encode_extracted(&extracted).is_err());

    let declining = CountingTokenizer {
        swallows_template_failure: true,
        ..CountingTokenizer::default()
    };
    declining.template_fails.store(true, Ordering::Relaxed);
    let declining = EndpointInputTokenCounter::new(Arc::new(declining), true);
    let ids = declining.encode_extracted(&extracted).unwrap().unwrap();
    assert_eq!(ids, ScalarOnlyTokenizer.encode("hi tool").unwrap());
    assert_eq!(
        Some(ids.len()),
        declining.count_extracted(&extracted).unwrap()
    );

    let rendering = EndpointInputTokenCounter::new(
        Arc::new(CountingTokenizer {
            render_roles: true,
            ..CountingTokenizer::default()
        }),
        true,
    );
    let ids = rendering.encode_extracted(&extracted).unwrap().unwrap();
    assert_eq!(
        ids,
        [
            ScalarOnlyTokenizer.encode("user:hi|assistant:").unwrap(),
            ScalarOnlyTokenizer.encode("tool").unwrap()
        ]
        .concat()
    );
    assert_eq!(
        Some(ids.len()),
        rendering.count_extracted(&extracted).unwrap()
    );
}

/// Spliced ids follow the template policy too: a rendered template's text is
/// split where the reply's probe landed (role markers and generation prompt
/// encoded exactly), bare text preserves the live joining spaces, and a
/// rendering that uses the reply other than verbatim is refused.
#[test]
fn spliced_input_ids_split_the_rendering_at_reply_probes() {
    let reply = [9_u32, 9];
    let splice = ReplySplice::new(0, 0, &reply);
    let payload = |content: &str| ExtractedPayload {
        texts: vec!["hi".into(), content.into(), "next".into()],
        messages: Some(vec![
            serde_json::json!({"role": "user", "content": "hi"}),
            serde_json::json!({"role": "assistant", "content": content}),
            serde_json::json!({"role": "user", "content": "next"}),
        ]),
        ..ExtractedPayload::default()
    };
    let (probe, control, witness) = (
        payload(&splice.probe),
        payload(&splice.control),
        payload(&splice.witness),
    );
    let rendering = EndpointInputTokenCounter::new(
        Arc::new(CountingTokenizer {
            render_roles: true,
            ..CountingTokenizer::default()
        }),
        true,
    );
    let ids = rendering
        .encode_extracted_spliced(
            &probe,
            &control,
            std::slice::from_ref(&witness),
            std::slice::from_ref(&splice),
        )
        .unwrap()
        .unwrap();
    assert_eq!(
        ids,
        [
            ScalarOnlyTokenizer.encode("user:hi|assistant:").unwrap(),
            reply.to_vec(),
            ScalarOnlyTokenizer.encode("|user:next|assistant:").unwrap(),
        ]
        .concat()
    );

    let bare = counter()
        .encode_extracted_spliced(
            &probe,
            &control,
            std::slice::from_ref(&witness),
            std::slice::from_ref(&splice),
        )
        .unwrap()
        .unwrap();
    assert_eq!(
        bare,
        [
            ScalarOnlyTokenizer.encode("hi ").unwrap(),
            reply.to_vec(),
            ScalarOnlyTokenizer.encode(" next").unwrap(),
        ]
        .concat()
    );

    // Actual reply ids and live accounting agree exactly, including both
    // separator-bearing segments and total input length.
    let actual_reply = "xY";
    let reply = ScalarOnlyTokenizer.encode(actual_reply).unwrap();
    let splice = ReplySplice::new(0, 0, &reply);
    let (probe, control, witness) = (
        payload(&splice.probe),
        payload(&splice.control),
        payload(&splice.witness),
    );
    let spliced = counter()
        .encode_extracted_spliced(
            &probe,
            &control,
            std::slice::from_ref(&witness),
            std::slice::from_ref(&splice),
        )
        .unwrap()
        .unwrap();
    let live_payload = payload(actual_reply);
    let live = counter().encode_extracted(&live_payload).unwrap().unwrap();
    assert_eq!(spliced, live);
    assert_eq!(
        spliced.len(),
        counter().count_extracted(&live_payload).unwrap().unwrap()
    );

    // The reply's length, not the reply: the renderings differ by more than
    // the substitution.
    let length = |content: &str| ExtractedPayload {
        texts: vec![content.chars().count().to_string()],
        ..ExtractedPayload::default()
    };
    let error = counter()
        .encode_extracted_spliced(
            &length(&splice.probe),
            &length(&splice.control),
            std::slice::from_ref(&length(&splice.witness)),
            std::slice::from_ref(&splice),
        )
        .unwrap_err();
    assert!(error.contains("other than verbatim"), "{error}");
}

/// The ordinary witness separates a reply the body ignores from a transform
/// that maps both private-use sentinels to one value. The two-render proof
/// accepted the negative control because probe substitution reproduced its
/// equally collapsed control.
#[test]
fn spliced_input_ids_refuse_a_sentinel_collapsing_transform() {
    let reply = [9_u32, 9];
    let splice = ReplySplice::new(0, 0, &reply);
    let payload = |content: &str| ExtractedPayload {
        texts: vec!["hi".into(), content.into(), "next".into()],
        ..ExtractedPayload::default()
    };
    let collapsed = payload("redacted");
    let error = counter()
        .encode_extracted_spliced(
            &collapsed,
            &collapsed,
            std::slice::from_ref(&payload(&splice.witness)),
            std::slice::from_ref(&splice),
        )
        .unwrap_err();
    assert!(error.contains("collapses or transforms"), "{error}");

    // Positive control: a body that ignores the reply produces the same
    // rendering for all three inputs and remains admissible.
    let unused = payload("fixed instructions");
    let ids = counter()
        .encode_extracted_spliced(
            &unused,
            &unused,
            std::slice::from_ref(&unused),
            std::slice::from_ref(&splice),
        )
        .unwrap()
        .unwrap();
    assert_eq!(
        ids,
        ScalarOnlyTokenizer
            .encode("hi fixed instructions next")
            .unwrap()
    );
}

/// A template may carry one assistant reply and intentionally ignore another.
/// Only the ignored reply's own witness is unchanged; a different reply's
/// witness must not make selective omission look like a collapsing transform.
#[test]
fn selective_reply_templates_use_per_reply_witnesses() {
    let first_ids = [9_u32, 9];
    let second_ids = [10_u32, 10];
    let replies = [
        ReplySplice::new(0, 0, &first_ids),
        ReplySplice::new(0, 1, &second_ids),
    ];
    for carried in 0..replies.len() {
        let omitted = 1 - carried;
        let selective = |content: &str| ExtractedPayload {
            texts: vec!["hi".into(), content.into(), "next".into()],
            ..ExtractedPayload::default()
        };
        let probe = selective(&replies[carried].probe);
        let control = selective(&replies[carried].control);
        let witnesses: [ExtractedPayload; 2] = std::array::from_fn(|index| {
            if index == carried {
                selective(&replies[index].witness)
            } else {
                selective(&replies[carried].probe)
            }
        });
        let ids = counter()
            .encode_extracted_spliced(&probe, &control, &witnesses, &replies)
            .unwrap()
            .unwrap();
        assert_eq!(
            ids,
            [
                ScalarOnlyTokenizer.encode("hi ").unwrap(),
                replies[carried].ids.to_vec(),
                ScalarOnlyTokenizer.encode(" next").unwrap(),
            ]
            .concat(),
            "carried={carried}"
        );

        // If the ignored reply's own ordinary witness changes the rendering,
        // omission is not established and the transform remains refused.
        let mut transformed = witnesses.clone();
        transformed[omitted] = ExtractedPayload {
            texts: vec![
                "hi".into(),
                replies[carried].probe.clone(),
                replies[omitted].witness.clone(),
                "next".into(),
            ],
            ..ExtractedPayload::default()
        };
        let error = counter()
            .encode_extracted_spliced(&probe, &control, &transformed, &replies)
            .unwrap_err();
        assert!(error.contains("collapses or transforms"), "{error}");
    }
}

/// A real tiktoken BPE with `hello` and ` world` merges, plus single-byte
/// fallback tokens. No pretrained or network asset is required.
fn merging_tokenizer() -> (
    tempfile::TempDir,
    Arc<crate::tokenizers::NativeTiktokenTokenizer>,
) {
    use base64::Engine as _;
    let engine = base64::engine::general_purpose::STANDARD;
    let dir = tempfile::tempdir().unwrap();
    let mut content = String::new();
    for byte in 0_u8..=255 {
        content.push_str(&format!("{} {}\n", engine.encode([byte]), byte as u32));
    }
    content.push_str(&format!("{} 256\n", engine.encode(b"hello")));
    content.push_str(&format!("{} 257\n", engine.encode(b" world")));
    std::fs::write(dir.path().join("tiktoken.model"), content).unwrap();
    let tokenizer = crate::tokenizers::NativeTiktokenTokenizer::from_directory(dir.path()).unwrap();
    (dir, Arc::new(tokenizer))
}

/// Native BPE encoding with a static test template that joins message content.
/// The template wrapper only supplies the rendering; all IDs come from the real
/// tiktoken merge table above.
struct TemplateNativeTokenizer(Arc<crate::tokenizers::NativeTiktokenTokenizer>);

impl TemplateNativeTokenizer {
    fn render(messages: &[serde_json::Value]) -> String {
        messages
            .iter()
            .map(|message| message["content"].as_str().unwrap())
            .collect()
    }
}

impl TextTokenizer for TemplateNativeTokenizer {
    fn encode(&self, text: &str) -> crate::model::exchange::TokenizerResult<Vec<u32>> {
        self.0.encode(text)
    }

    fn decode(&self, token_ids: &[u32]) -> crate::model::exchange::TokenizerResult<String> {
        self.0.decode(token_ids)
    }

    fn name(&self) -> &str {
        self.0.name()
    }

    fn render_chat_template(
        &self,
        messages: &[serde_json::Value],
        _add_generation_prompt: bool,
    ) -> crate::model::exchange::TokenizerResult<Option<String>> {
        Ok(Some(Self::render(messages)))
    }

    fn apply_chat_template(
        &self,
        messages: &[serde_json::Value],
        _add_generation_prompt: bool,
    ) -> crate::model::exchange::TokenizerResult<Option<Vec<u32>>> {
        self.0.encode(&Self::render(messages)).map(Some)
    }

    fn bos_token_id(&self) -> Option<u32> {
        self.0.bos_token_id()
    }

    fn eos_token_id(&self) -> Option<u32> {
        self.0.eos_token_id()
    }
}

/// Bare and templated joining-BPE controls prove the exclusion, including a
/// difference in both IDs and length, while compatible text remains equal.
#[test]
fn reply_splicing_does_not_claim_cross_reply_bpe_parity() {
    let (_dir, tokenizer) = merging_tokenizer();
    let whole = tokenizer.encode("hello world").unwrap();
    let segments = [
        tokenizer.encode("hello ").unwrap(),
        tokenizer.encode("world").unwrap(),
    ]
    .concat();
    assert_ne!(whole, segments);
    assert_ne!(whole.len(), segments.len());
    let compatible = tokenizer.encode("hello next").unwrap();
    let compatible_segments = [
        tokenizer.encode("hello ").unwrap(),
        tokenizer.encode("next").unwrap(),
    ]
    .concat();
    assert_eq!(compatible, compatible_segments);

    let bare = EndpointInputTokenCounter::new(tokenizer.clone(), false);
    for (reply, equal) in [("world", false), ("next", true)] {
        let reply_ids = tokenizer.encode(reply).unwrap();
        let splice = ReplySplice::new(0, 0, &reply_ids);
        let payload = |content: &str| ExtractedPayload {
            texts: vec![format!("hello {content}")],
            ..ExtractedPayload::default()
        };
        let witness = payload(&splice.witness);
        let spliced = bare
            .encode_extracted_spliced(
                &payload(&splice.probe),
                &payload(&splice.control),
                std::slice::from_ref(&witness),
                std::slice::from_ref(&splice),
            )
            .unwrap()
            .unwrap();
        let live = bare.encode_extracted(&payload(reply)).unwrap().unwrap();
        assert_eq!(spliced == live, equal, "bare reply={reply}");
        if !equal {
            assert_ne!(spliced.len(), live.len(), "bare reply={reply}");
        }
    }

    let templated =
        EndpointInputTokenCounter::new(Arc::new(TemplateNativeTokenizer(tokenizer.clone())), true);
    for (reply, equal) in [("world", false), ("next", true)] {
        let reply_ids = tokenizer.encode(reply).unwrap();
        let splice = ReplySplice::new(0, 0, &reply_ids);
        let payload = |content: &str| ExtractedPayload {
            messages: Some(vec![
                serde_json::json!({"role":"user","content":"hello "}),
                serde_json::json!({"role":"assistant","content":content}),
            ]),
            ..ExtractedPayload::default()
        };
        let witness = payload(&splice.witness);
        let spliced = templated
            .encode_extracted_spliced(
                &payload(&splice.probe),
                &payload(&splice.control),
                std::slice::from_ref(&witness),
                std::slice::from_ref(&splice),
            )
            .unwrap()
            .unwrap();
        let live = templated
            .encode_extracted(&payload(reply))
            .unwrap()
            .unwrap();
        assert_eq!(spliced == live, equal, "template reply={reply}");
        if !equal {
            assert_ne!(spliced.len(), live.len(), "template reply={reply}");
        }
    }
}
