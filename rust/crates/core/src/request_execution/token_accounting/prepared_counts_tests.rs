// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Owned report preparation, independent of an observer or caller lifetime.

use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};

use crate::clock::SimClock;
use crate::model::exchange::TokenizerError;
use crate::model::exchange::TokenizerResult;
use tokio::sync::oneshot;

use super::*;
use crate::request_execution::frozen_clock::FrozenClock;

#[derive(Default)]
struct ProbeTokenizer {
    encodes: AtomicUsize,
    renders: AtomicUsize,
    clock: AtomicUsize,
    dynamic: bool,
    fallback: usize,
    fails_encoding: bool,
    caller: Option<std::thread::ThreadId>,
    inline_caller: Option<std::thread::ThreadId>,
}

impl ProbeTokenizer {
    /// Thread rules every deferred render and encode obeys.
    fn assert_deferred_thread(&self) {
        if let Some(caller) = self.caller {
            assert_ne!(std::thread::current().id(), caller);
        }
        if let Some(caller) = self.inline_caller {
            assert_eq!(std::thread::current().id(), caller);
        }
    }

    /// The fixture template renders its clock reading.
    fn render(&self, clock: u64) -> TokenizerResult<Option<Vec<u32>>> {
        self.renders.fetch_add(1, Ordering::SeqCst);
        match self.fallback {
            1 => Ok(None),
            2 => Err(TokenizerError::Encode("template unavailable".into())),
            3 | 4 => panic!("test template render panic"),
            _ => self.encode(&clock.to_string()).map(Some),
        }
    }
}

impl TextTokenizer for ProbeTokenizer {
    fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        self.encodes.fetch_add(1, Ordering::SeqCst);
        self.assert_deferred_thread();
        if self.fails_encoding {
            return Err(TokenizerError::Encode("fixture encoding failure".into()));
        }
        Ok(text.bytes().map(u32::from).collect())
    }

    fn decode(&self, _: &[u32]) -> TokenizerResult<String> {
        Err(TokenizerError::Decode("not used".into()))
    }

    fn bos_token_id(&self) -> Option<u32> {
        None
    }
    fn eos_token_id(&self) -> Option<u32> {
        None
    }
    fn name(&self) -> &str {
        "prepared-count-probe"
    }
    fn has_dynamic_chat_template(&self) -> bool {
        self.dynamic
    }

    fn apply_prepared_chat_template(
        &self,
        request: &crate::model::exchange::ChatTemplateRequest,
    ) -> TokenizerResult<Option<Vec<u32>>> {
        self.assert_deferred_thread();
        let captured = request
            .captured_at
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs();
        self.render(captured)
    }

    fn apply_chat_template(
        &self,
        _: &[serde_json::Value],
        _: bool,
    ) -> TokenizerResult<Option<Vec<u32>>> {
        self.render(self.clock.load(Ordering::SeqCst) as u64)
    }
}

struct TemplateOnlyTokenizer(Arc<ProbeTokenizer>);

impl TextTokenizer for TemplateOnlyTokenizer {
    fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        self.0.encode(text)
    }
    fn decode(&self, tokens: &[u32]) -> TokenizerResult<String> {
        self.0.decode(tokens)
    }
    fn bos_token_id(&self) -> Option<u32> {
        None
    }
    fn eos_token_id(&self) -> Option<u32> {
        None
    }
    fn name(&self) -> &str {
        "template-only-extension"
    }
    fn has_dynamic_chat_template(&self) -> bool {
        true
    }
    fn apply_chat_template(
        &self,
        messages: &[serde_json::Value],
        generation: bool,
    ) -> TokenizerResult<Option<Vec<u32>>> {
        self.0.apply_chat_template(messages, generation)
    }
}

fn input() -> ExtractedPayload {
    ExtractedPayload {
        texts: vec!["hello".into()],
        messages: Some(vec![serde_json::json!({"role":"user", "content":"hello"})]),
        ..Default::default()
    }
}

fn probe_accounting(
    tokenizer: Arc<ProbeTokenizer>,
    apply_chat_template: bool,
) -> RecordTokenAccounting {
    let clock = tokenizer.clone();
    RecordTokenAccounting::endpoint(tokenizer, apply_chat_template).with_template_clock(move || {
        std::time::UNIX_EPOCH
            + std::time::Duration::from_secs(clock.clock.load(Ordering::SeqCst) as u64)
    })
}

#[tokio::test(flavor = "current_thread")]
async fn required_visible_counts_leave_input_deferred_and_are_not_recounted() {
    for is_virtual in [false, true] {
        for required_report in [false, true] {
            let clock: Rc<dyn Clock> = if is_virtual {
                Rc::new(SimClock::new())
            } else {
                FrozenClock::new()
            };
            let tokenizer = Arc::new(ProbeTokenizer {
                dynamic: true,
                ..Default::default()
            });
            tokenizer.clock.store(12_345, Ordering::SeqCst);
            let accounting = probe_accounting(tokenizer.clone(), true);
            let mut pending = accounting.prepare(
                clock.as_ref(),
                Uuid::from_u128(401),
                Some(&ModelResponseMetadata {
                    content: Some("answer".into()),
                    reasoning: Some("why".into()),
                    ..Default::default()
                }),
                Some((SentInput::Extracted(Some(input())), 999)),
            );
            let retained = pending.retained_bytes();
            let visible = pending.resolve_visible_required().await.unwrap().unwrap();
            assert_eq!(visible.output, Some(6));
            assert_eq!(visible.reasoning, Some(3));
            assert_eq!(tokenizer.renders.load(Ordering::SeqCst), 0);
            assert_eq!(tokenizer.encodes.load(Ordering::SeqCst), 2);
            assert_eq!(pending.retained_bytes(), retained - 9);
            pending
                .set_response(&ModelResponseMetadata::default())
                .unwrap();
            assert_eq!(
                pending.resolve_visible_required().await.unwrap(),
                Some(visible)
            );
            let counts = if required_report {
                pending.resolve_required().await
            } else {
                pending.resolve().await
            }
            .unwrap();
            assert_eq!(counts.visible, Some(visible));
            assert_eq!(counts.input, Some(Some(5)));
            assert_eq!(tokenizer.renders.load(Ordering::SeqCst), 1);
            assert_eq!(tokenizer.encodes.load(Ordering::SeqCst), 3);
        }
    }
}

#[tokio::test(flavor = "current_thread")]
async fn required_visible_counts_do_not_execute_a_panicking_input_template() {
    for is_virtual in [false, true] {
        let clock: Rc<dyn Clock> = if is_virtual {
            Rc::new(SimClock::new())
        } else {
            FrozenClock::new()
        };
        let tokenizer = Arc::new(ProbeTokenizer {
            dynamic: true,
            fallback: 3,
            ..Default::default()
        });
        let accounting = probe_accounting(tokenizer.clone(), true);
        let mut pending = accounting.prepare(
            clock.as_ref(),
            Uuid::from_u128(402),
            Some(&ModelResponseMetadata {
                content: Some("answer".into()),
                ..Default::default()
            }),
            Some((SentInput::Extracted(Some(input())), 999)),
        );
        assert_eq!(
            pending
                .resolve_visible_required()
                .await
                .unwrap()
                .unwrap()
                .output,
            Some(6)
        );
        assert_eq!(tokenizer.renders.load(Ordering::SeqCst), 0);
        assert_eq!(
            pending.resolve().await,
            Err(TokenCountProcessingError::Panicked)
        );
        assert_eq!(tokenizer.encodes.load(Ordering::SeqCst), 1);
    }
}

struct GatedVisibleTokenizer {
    entered: Mutex<Option<oneshot::Sender<()>>>,
    release: Mutex<mpsc::Receiver<()>>,
}

impl TextTokenizer for GatedVisibleTokenizer {
    fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        if let Some(entered) = self.entered.lock().unwrap().take() {
            let _ = entered.send(());
            self.release.lock().unwrap().recv().unwrap();
        }
        Ok(text.bytes().map(u32::from).collect())
    }
    fn decode(&self, _: &[u32]) -> TokenizerResult<String> {
        Err(TokenizerError::Decode("unused gate decoder".into()))
    }
    fn bos_token_id(&self) -> Option<u32> {
        None
    }
    fn eos_token_id(&self) -> Option<u32> {
        None
    }
    fn name(&self) -> &str {
        "gated-visible"
    }
}

#[tokio::test(flavor = "current_thread")]
async fn dropping_required_visible_await_preserves_text_and_pending_input() {
    let (entered, started) = oneshot::channel();
    let (release, gate) = mpsc::channel();
    let accounting = RecordTokenAccounting::endpoint(
        Arc::new(GatedVisibleTokenizer {
            entered: Mutex::new(Some(entered)),
            release: Mutex::new(gate),
        }),
        false,
    );
    let mut pending = accounting.prepare(
        FrozenClock::new().as_ref(),
        Uuid::from_u128(403),
        Some(&ModelResponseMetadata {
            content: Some("answer".into()),
            ..Default::default()
        }),
        Some((SentInput::Extracted(Some(input())), 999)),
    );
    let retained = pending.retained_bytes();
    {
        let visible = pending.resolve_visible_required();
        tokio::pin!(visible);
        tokio::select! {
            result = &mut visible => panic!("gated visible work finished early: {result:?}"),
            result = started => result.unwrap(),
        }
    }
    assert_eq!(pending.retained_bytes(), retained);
    release.send(()).unwrap();
    let counts = pending.resolve().await.unwrap();
    assert_eq!(counts.visible.unwrap().output, Some(6));
    assert_eq!(counts.input, Some(Some(5)));
}

#[tokio::test(flavor = "current_thread")]
async fn injected_template_clock_reaches_model_overrides() {
    let tokenizer = Arc::new(ProbeTokenizer {
        dynamic: true,
        ..Default::default()
    });
    let accounting = RecordTokenAccounting::endpoint(tokenizer.clone(), true)
        .with_models(BTreeMap::from([(
            "other".into(),
            RecordTokenAccounting::endpoint(tokenizer, true),
        )]))
        .with_template_clock(|| std::time::UNIX_EPOCH + std::time::Duration::from_secs(12_345));
    for model in ["default", "other"] {
        let counts = accounting
            .for_model(model)
            .prepare(
                &SimClock::new(),
                Uuid::from_u128(404),
                None,
                Some((SentInput::Extracted(Some(input())), 999)),
            )
            .resolve()
            .await
            .unwrap();
        assert_eq!(counts.input, Some(Some(5)));
    }
}

#[tokio::test(flavor = "current_thread")]
async fn response_attachment_reuses_original_prepared_input_and_execution_mode() {
    for is_virtual in [false, true] {
        let virtual_clock = Rc::new(SimClock::new());
        let clock: Rc<dyn Clock> = if is_virtual {
            virtual_clock.clone()
        } else {
            FrozenClock::new()
        };
        let tokenizer = Arc::new(ProbeTokenizer {
            dynamic: true,
            ..Default::default()
        });
        tokenizer.clock.store(12_345, Ordering::SeqCst);
        let accounting = probe_accounting(tokenizer.clone(), true);
        let mut pending = accounting.prepare(
            clock.as_ref(),
            Uuid::from_u128(31),
            None,
            Some((
                crate::request_execution::token_accounting::SentInput::Extracted(Some(
                    (input()).clone(),
                )),
                999,
            )),
        );

        assert_eq!(tokenizer.renders.load(Ordering::SeqCst), 0);
        assert_eq!(tokenizer.encodes.load(Ordering::SeqCst), 0);
        let before = pending.retained_bytes();
        tokenizer.clock.store(9, Ordering::SeqCst);
        let mut response = ModelResponseMetadata {
            content: Some("answer".into()),
            reasoning: Some("why".into()),
            ..Default::default()
        };
        pending.set_response(&response).unwrap();
        response.content = Some("[redacted]".into());
        response.reasoning = None;
        assert_eq!(tokenizer.renders.load(Ordering::SeqCst), 0);
        assert_eq!(tokenizer.encodes.load(Ordering::SeqCst), 0);
        assert!(pending.retained_bytes() >= before + 9);
        let counts = pending.resolve().await.unwrap();
        assert_eq!(counts.input, Some(Some(5)));
        assert_eq!(
            counts.visible.unwrap(),
            crate::request_execution::reduce::VisibleTokenCounts {
                output: Some(6),
                reasoning: Some(3)
            }
        );

        assert_eq!(tokenizer.renders.load(Ordering::SeqCst), 1);
        assert_eq!(virtual_clock.scheduled_count(), 0);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn response_attachment_does_not_hide_deferred_template_failure() {
    let tokenizer = Arc::new(ProbeTokenizer {
        dynamic: true,
        fallback: 3,
        ..Default::default()
    });
    let accounting = probe_accounting(tokenizer.clone(), true);
    let clock = SimClock::new();
    let mut pending = accounting.prepare(
        &clock,
        Uuid::from_u128(32),
        None,
        Some((
            crate::request_execution::token_accounting::SentInput::Extracted(Some(
                (input()).clone(),
            )),
            999,
        )),
    );
    assert_eq!(
        pending.set_response(&ModelResponseMetadata {
            content: Some("actual".into()),
            ..Default::default()
        }),
        Ok(())
    );
    assert_eq!(tokenizer.renders.load(Ordering::SeqCst), 0);
    assert_eq!(tokenizer.encodes.load(Ordering::SeqCst), 0);
    assert_eq!(
        pending.resolve().await,
        Err(TokenCountProcessingError::Panicked)
    );
    assert_eq!(tokenizer.renders.load(Ordering::SeqCst), 1);
    assert_eq!(tokenizer.encodes.load(Ordering::SeqCst), 1);
    assert_eq!(clock.scheduled_count(), 0);
}

#[tokio::test(flavor = "current_thread")]
async fn preparation_owns_payload_and_does_not_encode_or_submit() {
    fn assert_send_static<T: Send + 'static>(_: &T) {}
    let tokenizer = Arc::new(ProbeTokenizer {
        caller: Some(std::thread::current().id()),
        ..Default::default()
    });
    let accounting = probe_accounting(tokenizer.clone(), false);
    let pending = {
        let response = ModelResponseMetadata {
            content: Some("answer".repeat(500)),
            reasoning: Some("why".into()),
            ..Default::default()
        };
        let payload = input();
        accounting.prepare(
            FrozenClock::new().as_ref(),
            Uuid::from_u128(1),
            Some(&response),
            Some((
                crate::request_execution::token_accounting::SentInput::Extracted(Some(
                    (payload).clone(),
                )),
                999,
            )),
        )
    };
    assert_send_static(&pending);
    assert_eq!(tokenizer.encodes.load(Ordering::SeqCst), 0);
    let counts = pending.resolve().await.unwrap();
    assert_eq!(counts.input, Some(Some(5)));
    assert_eq!(counts.visible.unwrap().output, Some(3000));
    assert_eq!(counts.visible.unwrap().reasoning, Some(3));
    let unused = accounting.prepare(
        FrozenClock::new().as_ref(),
        Uuid::from_u128(2),
        None,
        Some((
            crate::request_execution::token_accounting::SentInput::Extracted(Some(
                (input()).clone(),
            )),
            999,
        )),
    );
    let calls = tokenizer.encodes.load(Ordering::SeqCst);
    drop(unused);
    assert_eq!(tokenizer.encodes.load(Ordering::SeqCst), calls);
}

#[tokio::test(flavor = "current_thread")]
async fn pending_json_pins_views_without_reading_or_tokenizer_callbacks() {
    struct ObservedJson {
        chunks: Vec<bytes::Bytes>,
        reads: Arc<AtomicUsize>,
    }
    impl crate::model::exchange::transport::body_views::BodyChunks for ObservedJson {
        fn chunk_count(&self) -> usize {
            self.reads.fetch_add(1, Ordering::SeqCst);
            self.chunks.len()
        }
        fn chunk(&self, index: usize) -> &[u8] {
            self.reads.fetch_add(1, Ordering::SeqCst);
            &self.chunks[index]
        }
    }
    let reads = Arc::new(AtomicUsize::new(0));
    let body = WireBody::Views(
        PinnedBody::new(Arc::new(ObservedJson {
            chunks: br#"{"messages":[{"role":"user","content":"hello"}]}"#
                .chunks(7)
                .map(bytes::Bytes::copy_from_slice)
                .collect(),
            reads: reads.clone(),
        }))
        .unwrap(),
    );
    let endpoint: Arc<dyn crate::endpoints::PreparedEndpoint> =
        crate::endpoints::EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &crate::registry::EndpointId::new("chat").unwrap(),
                crate::endpoints::RawEndpointConfig::default(),
            )
            .unwrap()
            .into();
    let tokenizer = Arc::new(ProbeTokenizer {
        dynamic: true,
        caller: Some(std::thread::current().id()),
        ..Default::default()
    });
    tokenizer.clock.store(7, Ordering::SeqCst);
    let accounting = probe_accounting(tokenizer.clone(), true);
    reads.store(0, Ordering::SeqCst);
    let prepare = || {
        accounting.prepare(
            FrozenClock::new().as_ref(),
            Uuid::from_u128(53),
            None,
            Some((
                SentInput::Json {
                    body: body.clone(),
                    endpoint: endpoint.clone(),
                    deep: DeepJson::Allow,
                },
                999,
            )),
        )
    };
    let unused = prepare();
    assert!(unused.retained_bytes() >= body.len());
    drop(unused);
    assert_eq!(reads.load(Ordering::SeqCst), 0);
    assert_eq!(tokenizer.encodes.load(Ordering::SeqCst), 0);
    assert_eq!(tokenizer.renders.load(Ordering::SeqCst), 0);
    let pending = prepare();
    assert_eq!(reads.load(Ordering::SeqCst), 0);
    tokenizer.clock.store(12345, Ordering::SeqCst);
    assert_eq!(pending.resolve().await.unwrap().input, Some(Some(1)));
    assert!(reads.load(Ordering::SeqCst) > 0);
    assert_eq!(tokenizer.renders.load(Ordering::SeqCst), 1);
    assert_eq!(tokenizer.encodes.load(Ordering::SeqCst), 1);
}

/// Preparation on the reactor only captures owned inputs and the render
/// instant; the strict render and the encode both run in the pool job, which
/// still reads the instant captured at preparation.
#[tokio::test(flavor = "current_thread")]
async fn dynamic_template_is_captured_at_preparation_and_rendered_in_the_pool() {
    let tokenizer = Arc::new(ProbeTokenizer {
        dynamic: true,
        caller: Some(std::thread::current().id()),
        ..Default::default()
    });
    tokenizer.clock.store(7, Ordering::SeqCst);
    let accounting = probe_accounting(tokenizer.clone(), true);
    let pending = accounting.prepare(
        FrozenClock::new().as_ref(),
        Uuid::from_u128(3),
        None,
        Some((
            crate::request_execution::token_accounting::SentInput::Extracted(Some(
                (input()).clone(),
            )),
            999,
        )),
    );

    assert_eq!(tokenizer.renders.load(Ordering::SeqCst), 0);
    assert_eq!(tokenizer.encodes.load(Ordering::SeqCst), 0);
    // Pending work owns the original facts and only a scalar render instant;
    // no tokenizer callback or template preparation has run.
    let work = pending.work.as_ref().unwrap();
    let (SentInput::Extracted(Some(owned)), _) = work.input.as_ref().unwrap() else {
        panic!("the extracted fixture must remain owned until resolution");
    };
    assert_eq!(owned.messages, input().messages);
    assert_eq!(
        work.template_instant,
        Some(std::time::UNIX_EPOCH + std::time::Duration::from_secs(7))
    );
    tokenizer.clock.store(12345, Ordering::SeqCst);
    assert_eq!(pending.resolve().await.unwrap().input, Some(Some(1)));

    assert_eq!(tokenizer.renders.load(Ordering::SeqCst), 1);
    assert_eq!(tokenizer.encodes.load(Ordering::SeqCst), 1);
}

#[tokio::test(flavor = "current_thread")]
async fn dynamic_unavailable_and_failed_templates_keep_bare_text_fallback() {
    for fallback in [1, 2] {
        let tokenizer = Arc::new(ProbeTokenizer {
            dynamic: true,
            fallback,
            ..Default::default()
        });
        let accounting = probe_accounting(tokenizer.clone(), true);
        let payload = input();
        let prepared = accounting.prepare(
            FrozenClock::new().as_ref(),
            Uuid::from_u128(4),
            None,
            Some((
                crate::request_execution::token_accounting::SentInput::Extracted(Some(
                    (payload).clone(),
                )),
                999,
            )),
        );
        assert_eq!(tokenizer.renders.load(Ordering::SeqCst), 0);
        assert_eq!(prepared.resolve().await.unwrap().input, Some(Some(5)));
        assert_eq!(tokenizer.renders.load(Ordering::SeqCst), 1);
        let next_request = accounting.prepare(
            FrozenClock::new().as_ref(),
            Uuid::from_u128(5),
            None,
            Some((
                crate::request_execution::token_accounting::SentInput::Extracted(Some(
                    (payload).clone(),
                )),
                999,
            )),
        );
        assert_eq!(next_request.resolve().await.unwrap().input, Some(Some(5)));
    }
}

#[tokio::test(flavor = "current_thread")]
async fn dynamic_profile_keeps_bare_input_cache_reuse_without_messages() {
    for messages in [None, Some(Vec::new())] {
        let tokenizer = Arc::new(ProbeTokenizer {
            dynamic: true,
            ..Default::default()
        });
        let accounting = probe_accounting(tokenizer.clone(), true);
        let clock = SimClock::new();
        let mut payload = input();
        payload.messages = messages;
        for ordinal in 0..3 {
            let counts = accounting
                .prepare(
                    &clock,
                    Uuid::from_u128(60 + ordinal),
                    None,
                    Some((SentInput::Extracted(Some(payload.clone())), 999)),
                )
                .resolve()
                .await
                .unwrap();
            assert_eq!(counts.input, Some(Some(5)));
        }
        // Preserve the existing second-sighting admission: two computations,
        // then a hit. A captured but unused template instant must not bypass it.
        assert_eq!(tokenizer.encodes.load(Ordering::SeqCst), 2);
        assert_eq!(tokenizer.renders.load(Ordering::SeqCst), 0);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn custom_template_only_tokenizer_runs_only_during_report_resolution() {
    let probe = Arc::new(ProbeTokenizer::default());
    probe.clock.store(7, Ordering::SeqCst);
    let accounting =
        RecordTokenAccounting::endpoint(Arc::new(TemplateOnlyTokenizer(probe.clone())), true);
    let pending = accounting.prepare(
        FrozenClock::new().as_ref(),
        Uuid::from_u128(6),
        None,
        Some((
            crate::request_execution::token_accounting::SentInput::Extracted(Some(
                (input()).clone(),
            )),
            999,
        )),
    );
    assert_eq!(probe.renders.load(Ordering::SeqCst), 0);
    assert_eq!(probe.encodes.load(Ordering::SeqCst), 0);
    probe.clock.store(12345, Ordering::SeqCst);
    // An opaque extension without the explicit-instant seam renders only now.
    assert_eq!(pending.resolve().await.unwrap().input, Some(Some(5)));
    assert_eq!(probe.renders.load(Ordering::SeqCst), 1);
    assert_eq!(probe.encodes.load(Ordering::SeqCst), 1);
}

struct GatedCounter {
    entered: Mutex<Option<oneshot::Sender<()>>>,
    release: Mutex<mpsc::Receiver<()>>,
    observed: Mutex<Option<oneshot::Sender<String>>>,
}

impl InputTokenCounter for GatedCounter {
    fn count_sent_input_tokens(
        &self,
        _: Uuid,
        sent: &dyn SentRequestInputs,
        _: usize,
    ) -> Option<usize> {
        self.entered
            .lock()
            .unwrap()
            .take()
            .unwrap()
            .send(())
            .unwrap();
        self.release.lock().unwrap().recv().unwrap();
        let text = sent.extracted().unwrap().texts[0].clone();
        self.observed
            .lock()
            .unwrap()
            .take()
            .unwrap()
            .send(text.clone())
            .unwrap();
        Some(text.len())
    }
    fn needs_chat_messages(&self) -> bool {
        false
    }
    fn has_blocking_io(&self) -> bool {
        true
    }
}

#[tokio::test(flavor = "current_thread")]
async fn dropped_resolver_never_waits_and_pool_job_keeps_owned_input() {
    let (entered, started) = oneshot::channel();
    let (release, gate) = mpsc::channel();
    let (observed, result) = oneshot::channel();
    let accounting = RecordTokenAccounting::new(
        Arc::new(ProbeTokenizer::default()),
        Arc::new(GatedCounter {
            entered: Mutex::new(Some(entered)),
            release: Mutex::new(gate),
            observed: Mutex::new(Some(observed)),
        }),
    );
    let pending = accounting.prepare(
        FrozenClock::new().as_ref(),
        Uuid::from_u128(7),
        None,
        Some((
            crate::request_execution::token_accounting::SentInput::Extracted(Some(
                (input()).clone(),
            )),
            999,
        )),
    );
    let task = tokio::spawn(pending.resolve());
    started.await.unwrap();
    task.abort();
    assert!(task.await.unwrap_err().is_cancelled());
    release.send(()).unwrap();
    assert_eq!(result.await.unwrap(), "hello");
}

#[tokio::test(flavor = "current_thread")]
async fn virtual_counts_resolve_in_one_poll_while_a_real_report_is_held() {
    let (entered, started) = oneshot::channel();
    let (release, gate) = mpsc::channel();
    let (observed, finished) = oneshot::channel();
    let real = RecordTokenAccounting::new(
        Arc::new(ProbeTokenizer::default()),
        Arc::new(GatedCounter {
            entered: Mutex::new(Some(entered)),
            release: Mutex::new(gate),
            observed: Mutex::new(Some(observed)),
        }),
    );
    let pending = real.prepare(
        FrozenClock::new().as_ref(),
        Uuid::from_u128(16),
        None,
        Some((
            crate::request_execution::token_accounting::SentInput::Extracted(Some(
                (input()).clone(),
            )),
            999,
        )),
    );
    let task = tokio::spawn(pending.resolve());
    started.await.unwrap();
    let clock = SimClock::new();
    let virtual_accounting = RecordTokenAccounting::endpoint(
        Arc::new(ProbeTokenizer {
            inline_caller: Some(std::thread::current().id()),
            ..Default::default()
        }),
        false,
    );
    let pending = virtual_accounting.prepare(
        &clock,
        Uuid::from_u128(17),
        None,
        Some((
            crate::request_execution::token_accounting::SentInput::Extracted(Some(
                (input()).clone(),
            )),
            999,
        )),
    );
    let mut resolution = Box::pin(pending.resolve());
    let counts = std::future::poll_fn(|context| {
        let result = std::future::Future::poll(resolution.as_mut(), context);
        assert!(result.is_ready());
        result
    })
    .await
    .unwrap();
    assert_eq!(counts.input, Some(Some(5)));
    assert_eq!(clock.now_ns(), 0);
    assert_eq!(clock.scheduled_count(), 0);
    release.send(()).unwrap();
    assert_eq!(finished.await.unwrap(), "hello");
    assert_eq!(task.await.unwrap().unwrap().input, Some(Some(5)));
}

struct PanickingCounter;
impl InputTokenCounter for PanickingCounter {
    fn count_sent_input_tokens(
        &self,
        _: Uuid,
        _: &dyn SentRequestInputs,
        _: usize,
    ) -> Option<usize> {
        panic!("test count panic");
    }
    fn needs_sent_inputs(&self) -> bool {
        false
    }
}

#[tokio::test(flavor = "current_thread")]
async fn pool_panic_is_a_typed_processing_error_without_an_observer() {
    let accounting = RecordTokenAccounting::new(
        Arc::new(ProbeTokenizer::default()),
        Arc::new(PanickingCounter),
    );
    let pending = accounting.prepare(
        FrozenClock::new().as_ref(),
        Uuid::from_u128(8),
        None,
        Some((
            crate::request_execution::token_accounting::SentInput::Extracted(Some(
                (input()).clone(),
            )),
            999,
        )),
    );
    assert_eq!(
        pending.resolve().await,
        Err(TokenCountProcessingError::Panicked)
    );
}

#[tokio::test(flavor = "current_thread")]
async fn required_resolution_stops_dependent_action_on_count_failure() {
    for clock in [
        FrozenClock::new(),
        Rc::new(SimClock::new()) as Rc<dyn Clock>,
    ] {
        for panics in [false, true] {
            let counter: Arc<dyn InputTokenCounter> = if panics {
                Arc::new(PanickingCounter)
            } else {
                Arc::new(AuthoredInputTokenCounter)
            };
            let accounting =
                RecordTokenAccounting::new(Arc::new(ProbeTokenizer::default()), counter);
            let pending = accounting.prepare(
                clock.as_ref(),
                Uuid::from_u128(29),
                None,
                Some((
                    crate::request_execution::token_accounting::SentInput::Extracted(Some(
                        (input()).clone(),
                    )),
                    19,
                )),
            );
            let mut dependent_action = false;
            let result = async {
                let counts = pending.resolve_required().await?;
                dependent_action = true;
                Ok::<_, TokenCountProcessingError>(counts)
            }
            .await;
            if panics {
                assert_eq!(result, Err(TokenCountProcessingError::Panicked));
                assert!(!dependent_action);
            } else {
                assert_eq!(result.unwrap().input, Some(Some(19)));
                assert!(dependent_action);
            }
        }
    }
}

#[tokio::test(flavor = "current_thread")]
async fn template_panics_are_deferred_and_typed_for_all_backends() {
    for template_only in [false, true] {
        let probe = Arc::new(ProbeTokenizer {
            dynamic: true,
            fallback: 3,
            ..Default::default()
        });
        let tokenizer: Arc<dyn TextTokenizer> = if template_only {
            Arc::new(TemplateOnlyTokenizer(probe.clone()))
        } else {
            probe.clone()
        };
        let accounting = RecordTokenAccounting::endpoint(tokenizer, true);
        let pending = accounting.prepare(
            FrozenClock::new().as_ref(),
            Uuid::from_u128(9),
            None,
            Some((
                crate::request_execution::token_accounting::SentInput::Extracted(Some(
                    (input()).clone(),
                )),
                999,
            )),
        );
        // Neither an explicit time-aware backend nor an opaque extension may
        // execute its template while pending work is constructed.
        assert_eq!(probe.renders.load(Ordering::SeqCst), 0);
        assert_eq!(probe.encodes.load(Ordering::SeqCst), 0);
        assert_eq!(
            pending.resolve().await,
            Err(TokenCountProcessingError::Panicked)
        );
        assert_eq!(probe.renders.load(Ordering::SeqCst), 1);
    }
}

/// A panic inside the deferred render (preparation succeeded) is contained
/// by the pool job under a real clock and by the inline job under a virtual
/// clock, and both surface as the typed processing error.
#[test]
fn deferred_render_panic_is_typed_under_real_and_virtual_clocks() {
    for is_virtual in [false, true] {
        let probe = Arc::new(ProbeTokenizer {
            dynamic: true,
            fallback: 4,
            ..Default::default()
        });
        let accounting = probe_accounting(probe.clone(), true);
        let sim = Rc::new(SimClock::new());
        let clock: Rc<dyn Clock> = if is_virtual {
            sim.clone()
        } else {
            FrozenClock::new()
        };
        let pending = accounting.prepare(
            clock.as_ref(),
            Uuid::from_u128(16),
            None,
            Some((
                crate::request_execution::token_accounting::SentInput::Extracted(Some(
                    (input()).clone(),
                )),
                999,
            )),
        );
        assert_eq!(probe.renders.load(Ordering::SeqCst), 0);
        let resolved = if is_virtual {
            let mut resolved = None;
            let outcome = sim.clone().drive(Box::pin(async {
                resolved = Some(pending.resolve().await);
            }));
            assert!(!outcome.deadlocked);
            resolved.unwrap()
        } else {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap()
                .block_on(pending.resolve())
        };
        assert_eq!(
            resolved,
            Err(TokenCountProcessingError::Panicked),
            "virtual={is_virtual}"
        );
        assert_eq!(probe.renders.load(Ordering::SeqCst), 1);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn dropping_an_unpolled_resolver_does_not_start_counting() {
    let tokenizer = Arc::new(ProbeTokenizer::default());
    let accounting = probe_accounting(tokenizer.clone(), false);
    let response = ModelResponseMetadata {
        content: Some("answer".into()),
        ..Default::default()
    };
    let pending = accounting.prepare(
        FrozenClock::new().as_ref(),
        Uuid::from_u128(10),
        Some(&response),
        None,
    );
    let resolver = pending.resolve();
    drop(resolver);
    assert_eq!(tokenizer.encodes.load(Ordering::SeqCst), 0);
}

#[tokio::test(flavor = "current_thread")]
async fn prepared_counts_match_direct_algorithm_for_empty_missing_and_encoding_errors() {
    for fails_encoding in [false, true] {
        for apply_chat_template in [false, true] {
            let accounting = probe_accounting(
                Arc::new(ProbeTokenizer {
                    dynamic: apply_chat_template,
                    fails_encoding,
                    ..Default::default()
                }),
                apply_chat_template,
            );
            for payload in [
                ExtractedPayload::default(),
                ExtractedPayload {
                    texts: vec![String::new()],
                    ..Default::default()
                },
                ExtractedPayload {
                    pretokenised_token_count: 7,
                    ..Default::default()
                },
                ExtractedPayload {
                    texts: vec!["你好".into(), " world".into()],
                    tool_texts: vec!["tool".into()],
                    pretokenised_token_count: 11,
                    ..Default::default()
                },
                ExtractedPayload {
                    tool_texts: vec!["one".into(), "two".into()],
                    pretokenised_token_count: 13,
                    ..input()
                },
            ] {
                for content in [None, Some(""), Some("answer回答")] {
                    let response = ModelResponseMetadata {
                        content: content.map(str::to_owned),
                        reasoning: Some("why".into()),
                        ..Default::default()
                    };
                    let sent = ReportedSentRequest(&payload);
                    let prepared = accounting
                        .prepare(
                            FrozenClock::new().as_ref(),
                            Uuid::from_u128(11),
                            Some(&response),
                            Some((crate::request_execution::token_accounting::SentInput::Extracted(crate::request_execution::token_accounting::SentRequestInputs::extracted(&sent).map(std::borrow::Cow::into_owned)), 999)),
                        )
                        .resolve()
                        .await
                        .unwrap();
                    let direct = RecordTokenCounts {
                        visible: Some(visible_token_counts(
                            Uuid::from_u128(11),
                            accounting.tokenizer.as_ref(),
                            response.content.as_deref(),
                            response.reasoning.as_deref(),
                        )),
                        input: Some(accounting.input.count_sent_input_tokens(
                            Uuid::from_u128(11),
                            &sent,
                            999,
                        )),
                    };
                    assert_eq!(prepared, direct);
                }
            }
            assert_eq!(
                accounting
                    .prepare(FrozenClock::new().as_ref(), Uuid::from_u128(12), None, None)
                    .resolve()
                    .await
                    .unwrap(),
                RecordTokenCounts::default()
            );
        }
    }
}

#[tokio::test(flavor = "current_thread")]
async fn authored_preparation_never_extracts_sent_body_and_retains_zero() {
    struct ObservedBody(Arc<AtomicUsize>);
    impl crate::model::exchange::transport::body_views::BodyChunks for ObservedBody {
        fn chunk_count(&self) -> usize {
            1
        }
        fn chunk(&self, _: usize) -> &[u8] {
            self.0.fetch_add(1, Ordering::SeqCst);
            b"not-json"
        }
    }
    let reads = Arc::new(AtomicUsize::new(0));
    let owner = Arc::new(ObservedBody(reads.clone()));
    let unused_owner = Arc::downgrade(&owner);
    let body = PinnedBody::new(owner).unwrap();
    reads.store(0, Ordering::SeqCst);
    let endpoint = crate::endpoints::EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &crate::registry::EndpointId::new("chat").unwrap(),
            crate::endpoints::RawEndpointConfig::default(),
        )
        .unwrap()
        .into();
    let sent = SentInput::Json {
        body: WireBody::Views(body),
        endpoint,
        deep: DeepJson::Allow,
    };
    let accounting = RecordTokenAccounting::new(
        Arc::new(ProbeTokenizer::default()),
        Arc::new(AuthoredInputTokenCounter),
    );
    let baseline_bytes = accounting
        .prepare(FrozenClock::new().as_ref(), Uuid::from_u128(12), None, None)
        .retained_bytes();
    let pending = accounting.prepare(
        FrozenClock::new().as_ref(),
        Uuid::from_u128(13),
        None,
        Some((sent, 0)),
    );
    assert_eq!(pending.retained_bytes(), baseline_bytes);
    assert!(
        unused_owner.upgrade().is_none(),
        "unused canonical body must not remain pinned"
    );
    assert_eq!(
        pending.resolve().await.unwrap(),
        RecordTokenCounts {
            visible: None,
            input: Some(Some(0))
        }
    );
    assert_eq!(reads.load(Ordering::SeqCst), 0);
}

#[test]
fn strict_virtual_resolution_needs_no_clock_events_or_external_wakes() {
    for dynamic in [false, true] {
        for fails_encoding in [false, true] {
            let clock = std::rc::Rc::new(SimClock::new());
            let tokenizer = Arc::new(ProbeTokenizer {
                dynamic,
                fails_encoding,
                inline_caller: Some(std::thread::current().id()),
                ..Default::default()
            });
            tokenizer.clock.store(7, Ordering::SeqCst);
            let accounting = probe_accounting(tokenizer.clone(), dynamic);
            let pending = {
                let response = ModelResponseMetadata {
                    content: Some("answer".repeat(4096)),
                    reasoning: Some("why".into()),
                    ..Default::default()
                };
                accounting.prepare(
                    clock.as_ref(),
                    Uuid::from_u128(14),
                    Some(&response),
                    Some((
                        crate::request_execution::token_accounting::SentInput::Extracted(Some(
                            (input()).clone(),
                        )),
                        999,
                    )),
                )
            };
            assert_eq!(tokenizer.encodes.load(Ordering::SeqCst), 0);
            tokenizer.clock.store(12345, Ordering::SeqCst);
            let mut resolved = None;
            let outcome = clock.clone().drive(Box::pin(async {
                resolved = Some(pending.resolve().await);
            }));
            assert!(!outcome.deadlocked);
            assert_eq!(clock.now_ns(), 0);
            assert_eq!(clock.scheduled_count(), 0);
            assert!(clock.next_event_time().is_none());
            let counts = resolved.unwrap().unwrap();
            if fails_encoding {
                assert_eq!(counts.visible, Some(VisibleTokenCounts::default()));
                assert_eq!(counts.input, Some(None));
            } else {
                assert_eq!(counts.visible.unwrap().output, Some(6 * 4096));
                assert_eq!(counts.visible.unwrap().reasoning, Some(3));
                assert_eq!(counts.input, Some(Some(if dynamic { 1 } else { 5 })));
            }
            assert_eq!(
                tokenizer.renders.load(Ordering::SeqCst),
                usize::from(dynamic)
            );
        }
    }
}

#[test]
fn strict_virtual_empty_and_panicking_counts_finish_without_clock_events() {
    let clock = std::rc::Rc::new(SimClock::new());
    for panics in [false, true] {
        let counter: Arc<dyn InputTokenCounter> = if panics {
            Arc::new(PanickingCounter)
        } else {
            Arc::new(AuthoredInputTokenCounter)
        };
        let accounting = RecordTokenAccounting::new(Arc::new(ProbeTokenizer::default()), counter);
        let pending = accounting.prepare(
            clock.as_ref(),
            Uuid::from_u128(15),
            None,
            Some((
                crate::request_execution::token_accounting::SentInput::Extracted(Some(
                    (input()).clone(),
                )),
                0,
            )),
        );
        let mut resolved = None;
        let outcome = clock.clone().drive(Box::pin(async {
            resolved = Some(pending.resolve().await);
        }));
        assert!(!outcome.deadlocked);
        assert_eq!(clock.scheduled_count(), 0);
        if panics {
            assert_eq!(resolved.unwrap(), Err(TokenCountProcessingError::Panicked));
        } else {
            assert_eq!(
                resolved.unwrap().unwrap(),
                RecordTokenCounts {
                    visible: None,
                    input: Some(Some(0))
                }
            );
        }
    }
}

#[test]
fn pool_failure_and_panic_have_distinct_processing_error_variants() {
    use crate::tokenizers::tokenize_pool::OffloadError;
    assert_eq!(
        TokenCountProcessingError::from(OffloadError::PoolUnavailable),
        TokenCountProcessingError::PoolUnavailable
    );
    assert_eq!(
        TokenCountProcessingError::from(OffloadError::Panicked),
        TokenCountProcessingError::Panicked
    );
}
