// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Post-response accounting through the real metrics observer.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use aiperf_core::clock::SimClock;
use aiperf_core::clock::test_util::frozen_clock::FrozenClock;
use aiperf_core::endpoints::models::ExtractedPayload;
use aiperf_core::model::exchange::dispatch::{ReplayTerminalStatus, RequestObserver};
use aiperf_core::model::exchange::{TextTokenizer, TokenizerResult};
use aiperf_core::model::metrics::MetricsConfig;
use aiperf_core::request_execution::token_accounting::{
    EndpointInputTokenCounter, InputTokenCounter, RecordTokenAccounting, ReportedSentRequest,
};
use aiperf_core::tokenizers::ScalarOnlyTokenizer;
use aiperf_results::metrics::observer::NativeMetricsObserver;
use uuid::Uuid;

#[tokio::test(flavor = "current_thread")]
async fn counts_only_preparation_never_marks_response_settled() {
    let clock = FrozenClock::new();
    let observer = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
    let uuid = Uuid::from_u128(2913);
    observer.on_arrival(uuid, 0, 1, 1);
    let accounting = RecordTokenAccounting::endpoint(Arc::new(ScalarOnlyTokenizer), false);
    let counts = accounting
        .prepare(clock.as_ref(), uuid, None, None)
        .resolve()
        .await
        .unwrap();
    // The public observer callbacks consume only the requested halves. Count
    // preparation/emission has no terminal or received-response authority.
    if let Some(visible) = counts.visible {
        observer.on_visible_output_tokens(uuid, visible.output, visible.reasoning);
    }
    if let Some(input) = counts.input {
        observer.on_input_tokens(uuid, input);
    }
    assert!(!observer.is_response_settled(uuid));
}

struct CountingTokenizer(Arc<AtomicUsize>);

impl TextTokenizer for CountingTokenizer {
    fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        self.0.fetch_add(1, Ordering::Relaxed);
        ScalarOnlyTokenizer.encode(text)
    }
    fn decode(&self, ids: &[u32]) -> TokenizerResult<String> {
        ScalarOnlyTokenizer.decode(ids)
    }
    fn bos_token_id(&self) -> Option<u32> {
        None
    }
    fn eos_token_id(&self) -> Option<u32> {
        None
    }
    fn name(&self) -> &str {
        "record-counting-fixture"
    }
}

#[test]
fn post_response_cache_keeps_record_input_counts_identical_to_uncached_accounting() {
    for inputs in [
        payload(&["hello", "world"], 3),
        payload(&[], 0),
        payload(&[""], 0),
    ] {
        let calls = Arc::new(AtomicUsize::new(0));
        // A distinct tokenizer identity guarantees a cold reference calculation
        // without exposing the counter's private uncached path or TLS reset.
        let reference =
            EndpointInputTokenCounter::new(Arc::new(CountingTokenizer(calls.clone())), false);
        let uncached = reference.count_extracted(&inputs).unwrap();
        let tokenizer = Arc::new(CountingTokenizer(calls.clone()));
        let counter = EndpointInputTokenCounter::new(tokenizer, false);
        let clock = std::rc::Rc::new(SimClock::new());
        let observer = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
        for _ in 0..4 {
            let uuid = Uuid::new_v4();
            observer.on_arrival(uuid, 0, 999, 2);
            observer.on_admit(uuid, 0, 0);
            observer.on_input_tokens(
                uuid,
                counter.count_sent_input_tokens(uuid, &ReportedSentRequest(&inputs), 999),
            );
            observer.on_output_tokens(uuid, 1, 2);
            clock.advance_to(10);
            observer.on_terminal(uuid, ReplayTerminalStatus::Completed);
        }
        let collection = observer.finish_with_records();
        assert_eq!(collection.records.len(), 4);
        for (_, record) in collection.records {
            assert_eq!(record.tokens.input, uncached.map(|count| count as u64));
            assert_eq!(record.tokens.client_input, record.tokens.input);
            assert_eq!(record.tokens.output, Some(2));
        }
        assert_eq!(
            calls.load(Ordering::Relaxed),
            if inputs.texts.is_empty() { 0 } else { 3 }
        );
    }
}

fn payload(texts: &[&str], pretokenised: u64) -> ExtractedPayload {
    ExtractedPayload {
        texts: texts.iter().map(|text| (*text).to_string()).collect(),
        pretokenised_token_count: pretokenised,
        ..ExtractedPayload::default()
    }
}
