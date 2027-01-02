// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Composed-Weka reset-context parity.
//!
//! Oracle `62510dc2b` replaces accumulated messages at a reset before
//! appending its full window.
//! The turn-2 body must retain RESET and omega, never the pre-reset alpha or reply.
//!
//! The canonical source-program compiler
//! ([`aiperf_workloads::agentx::source_programs::compile_dataset`]) compiles replacement
//! boundaries into immutable prefix-chain roots — no per-turn reset flags, no
//! baked benchmark-id markers. Cache-bust marker identity is a runtime
//! session-value binding applied before materialization.

use std::sync::Arc;

use aiperf_core::endpoints::{EndpointRegistry, RawEndpointConfig};
use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::model::exchange::endpoint::Overrides;
use aiperf_core::registry::registry_id::RegistryId as EndpointId;
use aiperf_workloads::agentx::loader::{ReconstructedConversation, ReconstructedTurn};
use aiperf_workloads::agentx::source_programs::compile_dataset;
use aiperf_workloads::agentx::synth::ChatMessage;
use aiperf_workloads::dataset::model::SessionId;
use aiperf_workloads::dataset::request::{ConversationSession, EndpointRequestMaterializer};
use serde_json::Value;

fn turn(timestamp_ms: f64, content: &str, reset_context: bool) -> ReconstructedTurn {
    ReconstructedTurn {
        timestamp_ms: Some(timestamp_ms),
        delay_ms: None,
        api_time_ms: None,
        source_trace_id: "t".into(),
        source_outer_idx: 0,
        source_inner_idx: None,
        source_kind: "weka_main".into(),
        model: "m".into(),
        max_tokens: 8,
        raw_messages: vec![ChatMessage::plain("user", content)],
        reset_context,
        theoretical_prefix_cache_hit_blocks: 0,
        theoretical_prefix_cache_total_blocks: 1,
        input_kind: None,
        spawn_branch: Vec::new(),
        join_prerequisite: Vec::new(),
    }
}

#[test]
fn canonical_source_programs_restore_bind_and_emit_original_windows() {
    use aiperf_core::segment_store::body_plan::RequestBody;
    use aiperf_workloads::dataset::program_bindings::session_value_key;
    use aiperf_workloads::dataset::snapshot::PreparedDatasetSnapshot;
    use std::num::NonZeroU32;

    for target in [
        CacheBustTarget::None,
        CacheBustTarget::FirstTurnPrefix,
        CacheBustTarget::FirstTurnSuffix,
        CacheBustTarget::SystemPrefix,
        CacheBustTarget::SystemSuffix,
        CacheBustTarget::WarmupIsolationFirstTurn,
        CacheBustTarget::WarmupIsolationSystem,
    ] {
        for use_legacy in [false, true] {
            let mut baseline_wire = std::collections::BTreeMap::new();
            for server_counts in [false, true] {
                let mut empty = turn(1.0, "", false);
                empty.raw_messages.clear();
                let mut replacement = turn(2.0, "RESET", true);
                replacement
                    .raw_messages
                    .insert(0, ChatMessage::plain("system", "system"));
                let mut conversation = ReconstructedConversation {
                    session_id: "s::fa:003".into(),
                    replay_scope_id: "s".into(),
                    parent_conversation_id: Some("s".into()),
                    turns: vec![
                        turn(0.0, "alpha", false),
                        empty,
                        replacement,
                        turn(3.0, "omega", false),
                    ],
                };
                for message in conversation
                    .turns
                    .iter_mut()
                    .flat_map(|turn| &mut turn.raw_messages)
                {
                    message.authored_tokens = Some(100 + message.content.len());
                }
                let count_calls = std::sync::atomic::AtomicUsize::new(0);
                let client_count = |text: &str| {
                    count_calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    text.len()
                };
                let policy = if server_counts {
                    aiperf_workloads::agentx::source_programs::SourceInputCounts::ServerAuthored
                } else {
                    aiperf_workloads::agentx::source_programs::SourceInputCounts::Client(
                        &client_count,
                    )
                };
                let source = aiperf_workloads::agentx::source_programs::compile_dataset(
                    &[conversation],
                    false,
                    false,
                    target,
                    policy,
                )
                .unwrap();
                assert_eq!(
                    count_calls.load(std::sync::atomic::Ordering::Relaxed),
                    if server_counts { 0 } else { 4 }
                );
                let archive = PreparedDatasetSnapshot::from_dataset(&source)
                    .unwrap()
                    .encode()
                    .unwrap();
                drop(source);
                let endpoint = EndpointRegistry::builtin()
                    .unwrap()
                    .prepare(
                        &EndpointId::new("chat").unwrap(),
                        RawEndpointConfig {
                            use_legacy_max_tokens: use_legacy,
                            use_server_token_count: server_counts,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                let mut restored = PreparedDatasetSnapshot::decode(&archive)
                    .unwrap()
                    .restore()
                    .unwrap();
                restored.lower_programs(endpoint.as_ref(), "m").unwrap();
                let mut session =
                    ConversationSession::new(Arc::new(restored), SessionId::from("s::fa:003"))
                        .unwrap();
                let isolation = matches!(
                    target,
                    CacheBustTarget::WarmupIsolationFirstTurn
                        | CacheBustTarget::WarmupIsolationSystem
                );
                if target != CacheBustTarget::None && !isolation {
                    session
                        .bind_session_value(
                            session_value_key(0).unwrap(),
                            bytes::Bytes::from_static(b"012345abcdef"),
                        )
                        .unwrap();
                }
                for phase in [CreditPhase::Warmup, CreditPhase::Profiling] {
                    for index in [3, 1, 0, 2] {
                        session.seek_to(index).unwrap();
                        let cap =
                            (phase == CreditPhase::Warmup).then(|| NonZeroU32::new(1).unwrap());
                        let request = session
                            .materialize_prepared(
                                &EndpointRequestMaterializer,
                                endpoint.as_ref(),
                                "m",
                                phase,
                                &Overrides::new(),
                                cap,
                            )
                            .unwrap();
                        assert!(matches!(request.body, RequestBody::Views(_)));
                        let wire = request.body.to_wire().unwrap();
                        let key = (phase == CreditPhase::Warmup, index);
                        if server_counts {
                            assert_eq!(baseline_wire.get(&key).unwrap(), &wire);
                            use aiperf_core::model::exchange::dispatch::ObservedUsage;
                            use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
                            use aiperf_core::model::exchange::dispatch::RequestObserver;
                            use {
                                aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata,
                                aiperf_results::metrics::observer::NativeMetricsObserver,
                            };
                            for prompt_tokens in [None, Some(31)] {
                                let clock = std::rc::Rc::new(aiperf_core::clock::SimClock::new());
                                let observer = NativeMetricsObserver::new(
                                    clock.clone(),
                                    0,
                                    aiperf_core::model::metrics::MetricsConfig {
                                        use_server_token_count: true,
                                        ..Default::default()
                                    },
                                );
                                let uuid = uuid::Uuid::from_u128(1);
                                observer.register_metadata(
                                    uuid,
                                    RequestMetricMetadata {
                                        client_input_tokens: Some(request.input_tokens),
                                        ..Default::default()
                                    },
                                );
                                observer.on_arrival(
                                    uuid,
                                    0,
                                    request.input_tokens.unwrap() as usize,
                                    8,
                                );
                                observer.on_admit(uuid, 0, 0);
                                observer.on_usage(
                                    uuid,
                                    ObservedUsage {
                                        prompt_tokens,
                                        ..Default::default()
                                    },
                                );
                                clock.advance_to(10);
                                observer.on_terminal(uuid, ReplayTerminalStatus::Completed);
                                let collection = observer.finish_with_records();
                                let record = &collection.records[0].1;
                                assert_eq!(
                                    record.tokens.input,
                                    prompt_tokens.map(|count| count as u64)
                                );
                                assert_eq!(record.tokens.client_input, None);
                                let raw = serde_json::to_value(record).unwrap();
                                assert_eq!(
                                    raw["tokens"]["input"],
                                    serde_json::json!(prompt_tokens)
                                );
                                assert!(raw["tokens"]["client_input"].is_null());
                            }
                        } else {
                            baseline_wire.insert(key, wire.clone());
                        }
                        let body: Value = serde_json::from_slice(&wire).unwrap();
                        let field = if use_legacy {
                            "max_tokens"
                        } else {
                            "max_completion_tokens"
                        };
                        assert_eq!(body[field], if cap.is_some() { 1 } else { 8 });
                        assert_eq!(request.max_tokens, Some(if cap.is_some() { 1 } else { 8 }));
                        let mut expected = if index < 2 {
                            vec!["alpha".to_string()]
                        } else {
                            vec!["system".to_string(), "RESET".to_string()]
                        };
                        if index == 3 {
                            expected.push("omega".to_string());
                        }
                        let authored = session
                            .materialize_authored_input_prepared(endpoint.as_ref(), "m")
                            .unwrap();
                        let authored: Value =
                            serde_json::from_slice(&authored.to_wire().unwrap()).unwrap();
                        assert_eq!(authored[field], 8);
                        assert_eq!(
                            authored["messages"]
                                .as_array()
                                .unwrap()
                                .iter()
                                .map(|m| m["content"].as_str().unwrap().to_owned())
                                .collect::<Vec<_>>(),
                            expected
                        );
                        if target != CacheBustTarget::None
                            && (!isolation || phase == CreditPhase::Warmup)
                        {
                            let carrier = usize::from(index >= 2 && target.marks_first_user_turn());
                            let suffix = matches!(
                                target,
                                CacheBustTarget::FirstTurnSuffix | CacheBustTarget::SystemSuffix
                            );
                            let marker = if isolation {
                                "[warmup]\n\n"
                            } else if suffix {
                                "\n\n[rid:012345abcdef]"
                            } else {
                                "[rid:012345abcdef]\n\n"
                            };
                            expected[carrier] = if suffix {
                                format!("{}{marker}", expected[carrier])
                            } else {
                                format!("{marker}{}", expected[carrier])
                            };
                        }
                        assert_eq!(
                            body["messages"]
                                .as_array()
                                .unwrap()
                                .iter()
                                .map(|m| m["content"].as_str().unwrap().to_owned())
                                .collect::<Vec<_>>(),
                            expected
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn composed_weka_reset_turn_discards_prior_history() {
    assert_reset_body(
        false,
        &[
            "RESET full window",
            "recorded assistant",
            "omega post-reset",
        ],
    );
}

#[test]
fn composed_weka_reset_turn_rejects_live_replies_with_cached_snapshot() {
    assert_reset_body(
        true,
        &[
            "RESET full window",
            "recorded assistant",
            "omega post-reset",
        ],
    );
}

#[test]
fn reset_windows_keep_tree_markers_at_the_oracle_placement() {
    for target in [
        CacheBustTarget::FirstTurnPrefix,
        CacheBustTarget::FirstTurnSuffix,
        CacheBustTarget::SystemPrefix,
        CacheBustTarget::SystemSuffix,
    ] {
        for cached in [false, true] {
            for has_system in [false, true] {
                let mut reset = turn(1.0, "RESET user", true);
                if has_system {
                    reset
                        .raw_messages
                        .insert(0, ChatMessage::plain("system", "RESET system"));
                }
                let conversation = ReconstructedConversation {
                    session_id: "s".into(),
                    replay_scope_id: "s".into(),
                    parent_conversation_id: None,
                    turns: vec![turn(0.0, "alpha", false), reset, turn(2.0, "omega", false)],
                };
                let mut dataset = compile_dataset(
                    &[conversation],
                    false,
                    false,
                    target,
                    aiperf_workloads::agentx::source_programs::SourceInputCounts::Client(
                        &|s: &str| s.len(),
                    ),
                )
                .unwrap();
                let endpoint = EndpointRegistry::builtin()
                    .unwrap()
                    .prepare(
                        &EndpointId::new("chat").unwrap(),
                        RawEndpointConfig::default(),
                    )
                    .unwrap();
                if cached {
                    let snapshot =
                        aiperf_workloads::dataset::snapshot::PreparedDatasetSnapshot::from_dataset(
                            &dataset,
                        )
                        .unwrap()
                        .encode()
                        .unwrap();
                    dataset = aiperf_workloads::dataset::snapshot::PreparedDatasetSnapshot::decode(
                        &snapshot,
                    )
                    .unwrap()
                    .restore()
                    .unwrap();
                }
                // Both fresh and restored source roots require endpoint binding.
                dataset.lower_programs(endpoint.as_ref(), "m").unwrap();
                let mut session =
                    ConversationSession::new(Arc::new(dataset), SessionId::from("s")).unwrap();
                // Bind the compiled layout's scalar slot zero before any
                // materialization, exactly as runtime realization does.
                session
                    .bind_session_value(
                        aiperf_workloads::dataset::program_bindings::session_value_key(0).unwrap(),
                        bytes::Bytes::from_static(b"012345abcdef"),
                    )
                    .unwrap();
                // The canonical layout renders the bound session value as the
                // marker: "[rid:012345abcdef]\n\n" as a prefix,
                // "\n\n[rid:012345abcdef]" as a suffix.
                let marker = if matches!(
                    target,
                    CacheBustTarget::FirstTurnSuffix | CacheBustTarget::SystemSuffix
                ) {
                    "\n\n[rid:012345abcdef]"
                } else {
                    "[rid:012345abcdef]\n\n"
                };
                for index in 0..3 {
                    session.advance_to(index).unwrap();
                    let request = session
                        .materialize_prepared(
                            &EndpointRequestMaterializer,
                            endpoint.as_ref(),
                            "m",
                            CreditPhase::Profiling,
                            &Overrides::new(),
                            None,
                        )
                        .unwrap();
                    assert!(matches!(
                        request.body,
                        aiperf_core::segment_store::body_plan::RequestBody::Views(_)
                    ));
                    assert_eq!(request.image_count, Some(0));
                    let body: Value =
                        serde_json::from_slice(&request.body.to_wire().unwrap()).unwrap();
                    assert_eq!(
                        body.to_string().matches("[rid:").count(),
                        1,
                        "target={target:?} cached={cached}: {body}"
                    );
                    if index > 0 {
                        let role = if has_system && !target.marks_first_user_turn() {
                            "system"
                        } else {
                            "user"
                        };
                        let marked = body["messages"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .find(|message| message["role"] == role)
                            .unwrap()["content"]
                            .as_str()
                            .unwrap();
                        let content = if role == "system" {
                            "RESET system"
                        } else {
                            "RESET user"
                        };
                        let expected = if matches!(
                            target,
                            CacheBustTarget::FirstTurnPrefix | CacheBustTarget::SystemPrefix
                        ) {
                            format!("{marker}{content}")
                        } else {
                            format!("{content}{marker}")
                        };
                        assert_eq!(marked, expected, "target={target:?} cached={cached}");
                        assert!(!body.to_string().contains("alpha"));
                    }
                }
            }
        }
    }
}

#[test]
fn reset_markers_and_recorded_assistant_share_the_retained_window() {
    for target in [
        CacheBustTarget::FirstTurnPrefix,
        CacheBustTarget::FirstTurnSuffix,
        CacheBustTarget::SystemPrefix,
        CacheBustTarget::SystemSuffix,
    ] {
        for cached in [false, true] {
            let reset = if matches!(
                target,
                CacheBustTarget::FirstTurnPrefix | CacheBustTarget::SystemPrefix
            ) {
                "[rid:012345abcdef]\n\nRESET full window".to_string()
            } else {
                "RESET full window\n\n[rid:012345abcdef]".to_string()
            };
            assert_reset_body_with_marker(
                cached,
                true,
                target,
                &[&reset, "recorded assistant", "omega post-reset"],
            );
        }
    }
}

fn assert_reset_body(cached: bool, expected: &[&str]) {
    assert_reset_body_with_marker(cached, cached, CacheBustTarget::None, expected);
}

fn assert_reset_body_with_marker(
    cached: bool,
    capture: bool,
    target: CacheBustTarget,
    expected: &[&str],
) {
    let mut last = turn(200.0, "omega post-reset", false);
    last.raw_messages
        .insert(0, ChatMessage::plain("assistant", "recorded assistant"));
    let conv = ReconstructedConversation {
        session_id: "s".into(),
        replay_scope_id: "s".into(),
        parent_conversation_id: None,
        turns: vec![
            turn(0.0, "alpha pre-reset", false),
            // A mid-conversation reset: the delta is the FULL re-emitted
            // window, which under the pin REPLACES the accumulated history.
            turn(100.0, "RESET full window", true),
            last,
        ],
    };
    let mut dataset = compile_dataset(
        &[conv],
        true,
        false,
        target,
        aiperf_workloads::agentx::source_programs::SourceInputCounts::Client(&|text: &str| {
            text.split_whitespace().count()
        }),
    )
    .expect("compile");
    // Replacement boundaries compile into immutable prefix-chain roots; the
    // canonical dataset carries NO per-turn reset flag — the reset is visible
    // in the materialized window, not in turn metadata.
    assert!(!dataset.conversations()[0].turns[1].reset_context);
    if cached {
        let snapshot =
            aiperf_workloads::dataset::snapshot::PreparedDatasetSnapshot::from_dataset(&dataset)
                .unwrap()
                .encode()
                .unwrap();
        dataset = aiperf_workloads::dataset::snapshot::PreparedDatasetSnapshot::decode(&snapshot)
            .unwrap()
            .restore()
            .unwrap();
        assert!(!dataset.conversations()[0].turns[1].reset_context);
    }

    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &EndpointId::new("chat").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    // Snapshot restoration does not retain endpoint-specific prepared programs.
    // Bind both fresh and restored canonical roots before materialization.
    dataset.lower_programs(endpoint.as_ref(), "m").unwrap();
    let mut session =
        ConversationSession::new(Arc::new(dataset), SessionId::from("s".to_string())).unwrap();
    if target != CacheBustTarget::None {
        session
            .bind_session_value(
                aiperf_workloads::dataset::program_bindings::session_value_key(0).unwrap(),
                bytes::Bytes::from_static(b"012345abcdef"),
            )
            .unwrap();
    }
    assert!(!session.should_capture_response());
    let mut body = None;
    for turn_index in 0..3 {
        session.advance_to(turn_index).unwrap();
        let request = session
            .materialize_prepared(
                &EndpointRequestMaterializer,
                endpoint.as_ref(),
                "m",
                CreditPhase::Profiling,
                &Overrides::new(),
                None,
            )
            .unwrap();
        assert!(
            matches!(
                request.body,
                aiperf_core::segment_store::body_plan::RequestBody::Views(_)
            ),
            "prepared WEKA turn {turn_index} must emit pinned program views"
        );
        assert_eq!(request.image_count, Some(0));
        body = Some(request.body);
        if capture && turn_index < 2 {
            let wire = serde_json::to_vec(&serde_json::json!({
                "role": "assistant", "content": format!("LIVE server reply {turn_index}")
            }))
            .unwrap();
            let error = session
                .capture_response(
                    aiperf_core::endpoints::models::Turn {
                        lowered: Some(smallvec::smallvec![bytes::Bytes::from(wire)]),
                        ..Default::default()
                    },
                    7,
                    Some(0),
                )
                .unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("does not accept live assistant responses")
            );
        }
    }

    drop(session);
    drop(endpoint);
    let body = body.unwrap().to_wire().unwrap();
    let parsed: Value = serde_json::from_slice(&body).unwrap();
    let contents: Vec<&str> = parsed["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|message| message["content"].as_str())
        .collect();

    assert_eq!(contents, expected);
    assert!(!parsed.to_string().contains("LIVE server reply"));
}
