// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Delayed production materialization from immutable, in-flight context pins.

use std::sync::{Arc, Weak};

use aiperf_core::endpoints::models::Turn as EndpointTurn;
use aiperf_core::endpoints::{EndpointRegistry, PreparedEndpoint, RawEndpointConfig};
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::model::exchange::endpoint::Overrides;
use aiperf_core::registry::registry_id::RegistryId;
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_core::segment_store::body_plan::RequestBody;
use aiperf_workloads::dataset::model::{Conversation, ConversationContextMode, SessionId, Turn};
use aiperf_workloads::dataset::request::{
    ConversationContextSnapshot, ConversationSession, EndpointRequestMaterializer,
    MaterializedRequest,
};
use aiperf_workloads::dataset::{Dataset, ResidentDatasetView};
use bytes::Bytes;
use tokio::sync::{mpsc, oneshot};

const TEXTS: [&str; 6] = [
    "alpha root λ",
    "alpha tail",
    "beta root λ",
    "beta tail",
    "gamma root λ",
    "gamma tail",
];

struct InFlightContext {
    pin: ConversationContextSnapshot,
    second_pin: ConversationContextSnapshot,
    expected_wire: Vec<u8>,
    turn_index: usize,
    reply_backing: Weak<[u8]>,
    dequeued: oneshot::Sender<()>,
}

fn prepared_dataset(endpoint: &dyn PreparedEndpoint) -> Arc<Dataset> {
    let mut builder = LayeredSegmentBuilder::new();
    let mut conversation = Conversation::new("async-roots");
    for (index, content) in TEXTS.into_iter().enumerate() {
        let messages = serde_json::json!([{"role": "user", "content": content}]);
        let raw_messages = builder
            .intern_raw(Bytes::from(serde_json::to_vec(&messages).unwrap()))
            .unwrap();
        conversation.turns.push(Turn {
            raw_messages: Some(raw_messages),
            input_tokens: Some(index as u64 + 1),
            reset_context: matches!(index, 2 | 4),
            ..Turn::default()
        });
    }
    let mut dataset = Dataset::new(
        vec![conversation],
        Arc::new(builder.freeze().unwrap()),
        Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
        "sequential",
        ConversationContextMode::DeltasWithoutResponses,
    )
    .unwrap();
    dataset.lower_programs(endpoint, "model").unwrap();
    let dataset = Arc::new(dataset);
    let view = ResidentDatasetView::full(dataset.clone());
    for index in 0..TEXTS.len() {
        assert!(view.has_prepared_request(0, index));
    }
    dataset
}

fn reply_text(index: usize) -> String {
    format!("captured-{index}: λ \"quoted\"\nsecond line")
}

fn capture_reply(session: &mut ConversationSession, index: usize) -> Weak<[u8]> {
    let message = serde_json::json!({"role": "assistant", "content": reply_text(index)});
    // Track the actual encoded splice backing, not a synthetic cache or a
    // snapshot wrapper: capture_response and the body sink own these Bytes.
    let owner: Arc<[u8]> = serde_json::to_vec(&message).unwrap().into();
    let backing = Arc::downgrade(&owner);
    session
        .capture_response(
            EndpointTurn {
                lowered: Some(smallvec::smallvec![Bytes::from_owner(owner)]),
                ..EndpointTurn::default()
            },
            index as u64 + 10,
            Some(0),
        )
        .unwrap();
    backing
}

fn assert_compiled_request(request: &MaterializedRequest, index: usize) -> Vec<u8> {
    assert!(
        matches!(&request.body, RequestBody::Views(_)),
        "turn {index} must use compiled program emission, not formatter fallback"
    );
    let wire = request.body.to_wire().unwrap().as_ref().to_vec();
    let body: serde_json::Value = serde_json::from_slice(&wire).unwrap();
    let root = index - index % 2;
    let expected_messages = if index == root {
        serde_json::json!([{"role": "user", "content": TEXTS[index]}])
    } else {
        serde_json::json!([
            {"role": "user", "content": TEXTS[root]},
            {"role": "assistant", "content": reply_text(root)},
            {"role": "user", "content": TEXTS[index]}
        ])
    };
    assert_eq!(body["messages"], expected_messages, "turn {index}");
    assert_eq!(body["model"], "model");
    let expected_tokens = if index == root {
        index as u64 + 1
    } else {
        (root as u64 + 1) + (root as u64 + 10) + (index as u64 + 1)
    };
    assert_eq!(request.input_tokens, Some(expected_tokens), "turn {index}");
    assert_eq!(request.image_count, Some(0), "turn {index}");
    assert_eq!(request.turn_index, index);
    assert_eq!(request.is_final_turn, index + 1 == TEXTS.len());
    wire
}

#[tokio::test(flavor = "current_thread")]
async fn delayed_compiled_contexts_survive_root_changes_and_reclaim_after_last_pin() {
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &RegistryId::new("chat").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    let dataset = prepared_dataset(endpoint.as_ref());
    let dataset_owner = Arc::downgrade(&dataset);
    let (queue, mut pending) = mpsc::channel::<InFlightContext>(1);
    let (release, released) = oneshot::channel();
    let endpoint = endpoint.as_ref();
    let dataset_lifetime = &dataset_owner;

    // These futures share one worker thread, just like the non-Send production
    // materializer. Dequeue acknowledgements force genuine async interleaving;
    // the release gate prevents any pinned materialization until all roots have
    // been visited and the live session has been dropped. No timing sleeps.
    let advance = async move {
        let mut session =
            ConversationSession::new(dataset, SessionId::from("async-roots")).unwrap();
        let mut pinned_replies: Vec<Weak<[u8]>> = Vec::new();
        let mut unpinned_replies: Vec<Weak<[u8]>> = Vec::new();
        for index in 0..TEXTS.len() {
            session.advance_to(index).unwrap();
            if index % 2 == 0 {
                assert!(
                    unpinned_replies
                        .iter()
                        .all(|owner| owner.upgrade().is_none())
                );
                assert!(pinned_replies.iter().all(|owner| owner.upgrade().is_some()));
            }
            let request = session
                .materialize_prepared(
                    &EndpointRequestMaterializer,
                    endpoint,
                    "model",
                    CreditPhase::Profiling,
                    &Overrides::new(),
                    None,
                )
                .unwrap();
            let expected_wire = assert_compiled_request(&request, index);
            drop(request);

            if index % 2 == 0 {
                pinned_replies.push(capture_reply(&mut session, index));
            } else {
                // First materialization through either pin happens only after
                // the release gate; the baseline above used the live session.
                let pin = session.pin_context().unwrap();
                let second_pin = pin.clone();
                let (dequeued, received) = oneshot::channel();
                queue
                    .send(InFlightContext {
                        pin,
                        second_pin,
                        expected_wire,
                        turn_index: index,
                        reply_backing: pinned_replies.last().unwrap().clone(),
                        dequeued,
                    })
                    .await
                    .unwrap();
                received.await.unwrap();
                // Capturing after pinning also exercises copy-on-write within
                // the same root, before advancing to a different root.
                unpinned_replies.push(capture_reply(&mut session, index));
            }
        }
        drop(session);
        drop(queue);
        assert!(pinned_replies.iter().all(|owner| owner.upgrade().is_some()));
        assert!(
            unpinned_replies
                .iter()
                .all(|owner| owner.upgrade().is_none())
        );
        assert!(dataset_lifetime.upgrade().is_some());
        release.send(()).unwrap();
    };

    let materialize = async move {
        let mut in_flight = Vec::new();
        for expected_turn in [1, 3, 5] {
            let context = pending.recv().await.unwrap();
            assert_eq!(context.turn_index, expected_turn);
            let InFlightContext {
                pin,
                second_pin,
                expected_wire,
                turn_index,
                reply_backing,
                dequeued,
            } = context;
            in_flight.push((pin, second_pin, expected_wire, turn_index, reply_backing));
            dequeued.send(()).unwrap();
        }
        released.await.unwrap();
        assert!(pending.recv().await.is_none());
        assert!(dataset_lifetime.upgrade().is_some());
        for (pin, second_pin, expected_wire, index, backing) in in_flight {
            assert!(backing.upgrade().is_some());
            for snapshot in [&pin, &second_pin] {
                let replay = snapshot
                    .materialize_prepared(
                        &EndpointRequestMaterializer,
                        endpoint,
                        "model",
                        CreditPhase::Profiling,
                        &Overrides::new(),
                        None,
                    )
                    .unwrap();
                assert_eq!(assert_compiled_request(&replay, index), expected_wire);
            }
            drop(pin);
            assert!(
                backing.upgrade().is_some(),
                "the second pin still owns turn {index}"
            );
            let replay = second_pin
                .materialize_prepared(
                    &EndpointRequestMaterializer,
                    endpoint,
                    "model",
                    CreditPhase::Profiling,
                    &Overrides::new(),
                    None,
                )
                .unwrap();
            assert_eq!(assert_compiled_request(&replay, index), expected_wire);
            drop(replay);
            drop(second_pin);
            assert!(
                backing.upgrade().is_none(),
                "last pin must release turn {index}"
            );
        }
    };

    tokio::join!(advance, materialize);
    assert!(
        dataset_owner.upgrade().is_none(),
        "all dataset pins must be released"
    );
}
