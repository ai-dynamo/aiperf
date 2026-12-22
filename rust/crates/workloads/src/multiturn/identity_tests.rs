// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Coordinate identity for native dataset sources: an unconfigured source uses
//! its explicit local-declared scope, and a configured one derives identities
//! from the run-wide coordinates and shared mint.

use super::*;
use crate::dataset::loaders::{LoaderRegistry, compose::ComposeConfig};
use crate::dataset::{DatasetSource, LoadConfig};
use aiperf_core::dispatch::identity::{
    DuplicateCoordinate, IdentityCoordinates, IdentityKind, IdentityMint, absolute_lane,
    derive_uuid,
};
use aiperf_core::model::distributed::ModuloWorkerGroupPartition;
use aiperf_core::model::exchange::credit::{
    CreditPhase::{self, Profiling, Warmup},
    IssuedCredit, TurnResponse,
};
use aiperf_core::rng::RngRoot;
use serde_json::json;
use std::{cell::RefCell, rc::Rc};
use uuid::Uuid;

type Mint = Rc<RefCell<IdentityMint>>;
type Source = NativeDatasetConversationSource;

struct Fixture {
    view: crate::dataset::ResidentDatasetView,
    resolver: Rc<dyn PreparedTurnEndpointResolver>,
}

async fn fixture() -> Fixture {
    let turns = json!([{"text":"hello","output_length":4},{"text":"again","output_length":4}]);
    let dataset = LoaderRegistry::with_core_formats()
        .unwrap()
        .build_dataset(
            Some("multi_turn"),
            &LoadConfig::new(DatasetSource::Inline(json!([
                {"session_id":"solo","turns":turns},
                {"session_id":"other","turns":turns},
            ]))),
            &ComposeConfig::new("test-model", RngRoot::new(Some(1))),
            &aiperf_core::tokenizers::TiktokenTokenizer::builtin(),
        )
        .await
        .unwrap();
    let resolver = crate::multiturn::tests::chat_resolver();
    let resident = prepare_resident_dataset(
        dataset,
        resolver.as_ref(),
        "test-model",
        &DEFAULT_RESIDENT_DATASET_LOWERER,
    )
    .unwrap();
    let view = crate::dataset::ResidentDatasetView::full(resident);
    Fixture { view, resolver }
}

impl Fixture {
    fn source(&self) -> Source {
        // Explicit partition: never read the ambient worker-group environment.
        Source::sequential_with_prepared_resolver_for_partition(
            self.view.clone(),
            "test-model",
            4,
            self.resolver.clone(),
            Some(ModuloWorkerGroupPartition::direct()),
        )
        .unwrap()
    }

    fn configured(&self, seed: u64, scope: &str, mint: &Mint) -> Source {
        let mut source = self.source();
        source
            .configure_identity(seed, scope, mint.clone())
            .unwrap();
        source
    }
}

/// `(conversation, session id, request id)` for the next session's turn: a
/// materialized first turn, or an identity-only deferred turn at `deferred`.
fn draw(
    source: &mut Source,
    phase: CreditPhase,
    deferred: Option<usize>,
) -> (String, String, Uuid) {
    let session = source.next(None).unwrap();
    let options = aiperf_core::dispatch::turn::TurnBuildOptions {
        phase,
        ..Default::default()
    };
    let turn = match deferred {
        None => session.build_first_turn(None, options),
        Some(index) => session.build_deferred_turn(index, None, options),
    }
    .unwrap();
    (
        session.conversation_id.clone(),
        session.x_correlation_id.clone(),
        turn.uuid,
    )
}

fn v(id: &str) -> usize {
    Uuid::parse_str(id).unwrap().get_version_num()
}

// Spells out the source's coordinate fields (sessions use the bare phase scope,
// requests append the credit phase). The hash framing itself is pinned by the
// golden vectors in `aiperf_core::dispatch::identity`.
fn session_id(seed: u64, scope: &str, template: &str, lane: u64, generation: u64) -> Uuid {
    let coordinate = IdentityCoordinates {
        seed,
        phase: scope,
        template,
        lane,
        lane_generation: generation,
        occurrence: 0,
        session_position: 0,
        attempt: 0,
    };
    derive_uuid(IdentityKind::Session, coordinate)
}

fn request_id(
    seed: u64,
    scope: &str,
    phase: &str,
    template: &str,
    lane: u64,
    generation: u64,
    position: u64,
) -> Uuid {
    let phase = format!("{scope}:{phase}");
    derive_uuid(
        IdentityKind::Request,
        IdentityCoordinates {
            seed,
            phase: &phase,
            template,
            lane,
            lane_generation: generation,
            occurrence: 0,
            session_position: position,
            attempt: 0,
        },
    )
}

#[tokio::test]
async fn unconfigured_source_derives_reproducible_local_declared_ids() {
    let fx = fixture().await;
    let samplers = crate::dataset::SamplerRegistry::with_builtin_strategies().unwrap();
    let seeded = |deferred: bool| {
        Source::preferred_with_prepared_resolver_for_partition(
            fx.view.clone(),
            "test-model",
            4,
            RngRoot::new(Some(7)),
            &samplers,
            fx.resolver.clone(),
            Some(ModuloWorkerGroupPartition::direct()),
            None,
        )
        .unwrap()
        .with_deferred_turn_bodies(deferred)
    };
    for deferred in [None, Some(0)] {
        let (conv_a, session_a, request_a) =
            draw(&mut seeded(deferred.is_some()), Profiling, deferred);
        let (conv_b, session_b, request_b) =
            draw(&mut seeded(deferred.is_some()), Profiling, deferred);
        assert_eq!(conv_a, conv_b, "the same seed draws the same conversation");
        // Identity is mandatory: an unconfigured source mints from its declared
        // local scope instead of falling back to random UUIDs.
        assert_eq!(session_a, session_b);
        assert_eq!(request_a, request_b);
        assert_eq!((v(&session_a), request_a.get_version_num()), (8, 8));
    }
}

#[tokio::test]
async fn opted_in_source_mints_reproducible_v8_ids_from_its_coordinates() {
    let fx = fixture().await;
    for deferred in [None, Some(1)] {
        let drive = || {
            let mint = Mint::default();
            let mut source = fx
                .configured(7, "phase:0", &mint)
                .with_deferred_turn_bodies(deferred.is_some());
            (draw(&mut source, Profiling, deferred), mint)
        };
        let (first, mint) = drive();
        assert_eq!(first, drive().0, "same coordinates, same identities");
        let (conv, session, request) = first;
        let position = deferred.unwrap_or(0) as u64;
        assert_eq!(session, session_id(7, "phase:0", &conv, 0, 0).to_string());
        let lane = absolute_lane(0, 0);
        assert_eq!(
            request,
            request_id(7, "phase:0", "Profiling", &conv, lane, 0, position)
        );
        assert_eq!((v(&session), request.get_version_num()), (8, 8));
        assert_eq!(mint.borrow().len(), 2, "one session and one request claim");
    }
}

#[tokio::test]
async fn request_phase_vectors_use_fixed_v1_labels() {
    let fx = fixture().await;
    // Literal request coordinates intentionally bypass request_id's phase
    // construction. Dispatch's UUID golden vectors pin the hashing itself.
    for (phase, phase_bytes) in [(Warmup, "phase:0:Warmup"), (Profiling, "phase:0:Profiling")] {
        let source = fx.configured(7, "phase:0", &Mint::default());
        let session = source.session_for("solo", "fixed".into()).unwrap();
        let turn = session
            .build_first_turn(
                None,
                TurnBuildOptions {
                    phase,
                    ..Default::default()
                },
            )
            .unwrap();
        let expected = derive_uuid(
            IdentityKind::Request,
            IdentityCoordinates {
                seed: 7,
                phase: phase_bytes,
                template: "solo",
                lane: 0,
                lane_generation: 0,
                occurrence: 0,
                session_position: 0,
                attempt: 0,
            },
        );
        assert_eq!(turn.uuid, expected);
    }
}

#[tokio::test]
async fn seed_phase_credit_phase_and_generation_isolate_identities() {
    let fx = fixture().await;
    let first = |seed, scope: &str, phase| {
        draw(
            &mut fx.configured(seed, scope, &Mint::default()),
            phase,
            None,
        )
    };
    let base = first(7, "phase:0", Profiling);
    for other in [
        first(8, "phase:0", Profiling),
        first(7, "phase:1", Profiling),
    ] {
        assert_ne!(base.1, other.1);
        assert_ne!(base.2, other.2);
    }
    // The credit phase is request-only: same session id, different request.
    let warmup = first(7, "phase:0", Warmup);
    assert_eq!(base.1, warmup.1);
    assert_ne!(base.2, warmup.2);

    // Caller-supplied session ids keep their text, but each newly opened
    // session advances the lane generation, so same-template requests differ.
    let source = fx.configured(7, "phase:0", &Mint::default());
    let requests: Vec<_> = ["a", "b"]
        .into_iter()
        .map(|id| {
            let session = source.session_for("solo", id.into()).unwrap();
            assert_eq!(session.x_correlation_id, id);
            let options = aiperf_core::dispatch::turn::TurnBuildOptions {
                phase: Profiling,
                ..Default::default()
            };
            session.build_first_turn(None, options).unwrap().uuid
        })
        .collect();
    assert_eq!(
        requests[0],
        request_id(7, "phase:0", "Profiling", "solo", absolute_lane(0, 0), 0, 0)
    );
    assert_eq!(
        requests[1],
        request_id(7, "phase:0", "Profiling", "solo", absolute_lane(0, 0), 1, 0)
    );
}

#[tokio::test]
async fn shared_mint_rejects_a_second_source_claiming_the_same_coordinates() {
    let fx = fixture().await;
    let shared = Mint::default();
    draw(&mut fx.configured(7, "phase:0", &shared), Profiling, None);
    let error = fx
        .configured(7, "phase:0", &shared)
        .next(None)
        .expect_err("the duplicate session coordinate is refused");
    assert!(
        error.downcast_ref::<DuplicateCoordinate>().is_some(),
        "{error:#}"
    );
    // Rejection is coordinate-based: another phase scope shares the mint.
    draw(&mut fx.configured(7, "phase:1", &shared), Profiling, None);
    assert_eq!(shared.borrow().len(), 4);
}

// A caller-supplied session id avoids the session claim, so only the request
// path can reject the second claim of the same coordinates.
#[tokio::test]
async fn request_claims_go_through_the_shared_mint_independently_of_sessions() {
    let fx = fixture().await;
    for deferred in [None, Some(0)] {
        let shared = Mint::default();
        let build = |source: &Source| {
            let session = source.session_for("solo", "stable".into()).unwrap();
            let options = aiperf_core::dispatch::turn::TurnBuildOptions {
                phase: Profiling,
                ..Default::default()
            };
            match deferred {
                None => session.build_first_turn(None, options),
                Some(index) => session.build_deferred_turn(index, None, options),
            }
        };
        let source = |mint: &Mint| {
            fx.configured(7, "phase:0", mint)
                .with_deferred_turn_bodies(deferred.is_some())
        };
        let first = build(&source(&shared)).unwrap();
        let error =
            build(&source(&shared)).expect_err("the duplicate request coordinate is refused");
        let duplicate = error
            .downcast_ref::<DuplicateCoordinate>()
            .expect("the refusal is a DuplicateCoordinate");
        assert_eq!(duplicate.id, first.uuid);
        assert_eq!(
            shared.borrow().len(),
            1,
            "only the first request was claimed"
        );
    }
}

#[tokio::test]
async fn identity_lane_packs_the_worker_group_into_session_coordinates() {
    let fx = fixture().await;
    assert_eq!(fx.source().identity_lane(), absolute_lane(0, 0));
    let partition = ModuloWorkerGroupPartition::new(1, 2).unwrap();
    let mut source = Source::sequential_with_prepared_resolver_for_partition(
        fx.view.clone(),
        "test-model",
        4,
        fx.resolver.clone(),
        Some(partition),
    )
    .unwrap();
    assert_eq!(source.identity_lane(), absolute_lane(1, 0));
    source
        .configure_identity(7, "phase:0", Mint::default())
        .unwrap();
    let lane = absolute_lane(1, 0);
    let (conv, session, request) = draw(&mut source, Profiling, None);
    assert_eq!(
        session,
        session_id(7, "phase:0", &conv, lane, 0).to_string()
    );
    assert_eq!(
        request,
        request_id(7, "phase:0", "Profiling", &conv, lane, 0, 0)
    );
}

#[test]
fn sources_without_identity_support_refuse_configuration() {
    struct Stub;
    impl ConversationSource for Stub {
        fn conversations(
            &self,
        ) -> Box<dyn ExactSizeIterator<Item = &crate::dataset::model::ConversationMetadata> + '_>
        {
            Box::new(std::iter::empty())
        }
        fn next(&mut self, _: Option<String>) -> anyhow::Result<SampledSession> {
            anyhow::bail!("unused")
        }
        fn session_for(&self, _: &str, _: String) -> anyhow::Result<SampledSession> {
            anyhow::bail!("unused")
        }
    }
    let refusal = Stub.configure_identity(7, "phase:0", Mint::default());
    assert!(matches!(refusal, Err(IdentityConfigRequired { .. })));
    assert_eq!(Stub.identity_lane(), 0);
}

async fn completed_reply(source: &Source, credit: &IssuedCredit) -> PreparedTurnResponse {
    source
        .prepare_reply_capture(
            credit,
            TurnResponse {
                text: "captured reply".into(),
                assistant_message: None,
                assistant_raw_messages: None,
                output_token_ids: None,
                client_completion_tokens: None,
                completion_tokens: Some(1),
                terminal: aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
            },
        )
        .await
        .unwrap()
}

#[tokio::test]
async fn deferred_continuations_keep_coordinates_across_metadata_and_reply_order() {
    let fx = fixture().await;
    let mut baseline = None;
    for metadata_lookups in [false, true] {
        for reverse_replies in [false, true] {
            let mint = Mint::default();
            let mut source = fx
                .configured(7, "phase:0", &mint)
                .with_deferred_turn_bodies(true);
            let options = TurnBuildOptions {
                phase: Profiling,
                ..Default::default()
            };
            let mut firsts = Vec::new();
            for _ in 0..2 {
                let session = source.next(None).unwrap();
                firsts.push(session.build_deferred_turn(0, None, options).unwrap());
            }
            assert_eq!(source.identity_generation.get(), 2);
            assert_eq!(mint.borrow().len(), 4);
            let mut ids = vec![(Uuid::nil(), Uuid::nil()); 2];
            let order = if reverse_replies { [1, 0] } else { [0, 1] };
            for index in order {
                let first = &firsts[index];
                let credit = first.to_issued_credit(index as u64, 0, None);
                if metadata_lookups {
                    // Fixed-schedule reply handling reconstructs metadata
                    // before asking for the deferred continuation body.
                    for _ in 0..2 {
                        source.next_turn_metadata_by_id(&credit).unwrap();
                    }
                }
                let response = completed_reply(&source, &credit).await;
                let next = source
                    .next_turn_by_id(&credit, response, options)
                    .unwrap()
                    .unwrap();
                assert!(next.deferred_body);
                assert!(next.request_body.is_none());
                assert!(!next.session.has_walking_state());
                assert!(source.sessions.borrow().is_empty());
                assert_eq!(
                    next.uuid,
                    request_id(
                        7,
                        "phase:0",
                        "Profiling",
                        &first.conversation_id,
                        0,
                        index as u64,
                        1,
                    )
                );
                ids[index] = (first.uuid, next.uuid);
                // Body retirement is not identity retirement: metadata must
                // continue to refer to the original generation until terminal.
                source.next_turn_metadata_by_id(&credit).unwrap();
                assert_eq!(
                    source.identity_sessions.borrow()[&credit.x_correlation_id],
                    (index as u64, 0)
                );
                let last = next.to_issued_credit(index as u64 + 2, 0, None);
                let response = completed_reply(&source, &last).await;
                assert!(
                    source
                        .next_turn_by_id(&last, response, options)
                        .unwrap()
                        .is_none()
                );
                assert!(
                    !source
                        .identity_sessions
                        .borrow()
                        .contains_key(&credit.x_correlation_id)
                );
            }
            assert!(source.identity_sessions.borrow().is_empty());
            assert_eq!(
                source.identity_generation.get(),
                2,
                "reconstruction never allocates"
            );
            assert_eq!(mint.borrow().len(), 6, "only sessions and requests claim");
            match &baseline {
                None => baseline = Some(ids),
                Some(expected) => assert_eq!(&ids, expected),
            }
        }
    }
}

#[tokio::test]
async fn clones_and_body_resets_keep_identity_until_explicit_retirement() {
    let fx = fixture().await;
    for deferred in [false, true] {
        let mint = Mint::default();
        let source = fx
            .configured(7, "phase:0", &mint)
            .with_deferred_turn_bodies(deferred);
        let session = source.session_for("solo", "caller".into()).unwrap();
        let cloned = session.clone();
        assert!(Rc::ptr_eq(&session.backend, &cloned.backend));
        let options = TurnBuildOptions {
            phase: Profiling,
            ..Default::default()
        };
        let build = |session: &SampledSession| {
            if deferred {
                session.build_deferred_turn(0, None, options)
            } else {
                session.build_first_turn(None, options)
            }
        };
        let first = build(&cloned).unwrap();
        ConversationSource::release_session(&source, "caller");
        assert!(source.sessions.borrow().is_empty());
        let reconstructed = source.session_for("solo", "caller".into()).unwrap();
        assert!(!Rc::ptr_eq(&session.backend, &reconstructed.backend));
        let duplicate = build(&reconstructed).unwrap_err();
        assert_eq!(
            duplicate.downcast_ref::<DuplicateCoordinate>().unwrap().id,
            first.uuid
        );
        assert_eq!(source.identity_sessions.borrow()["caller"], (0, 0));
        assert_eq!(source.identity_generation.get(), 1);
        assert_eq!(
            mint.borrow().len(),
            1,
            "caller labels do not claim session UUIDs"
        );
        source.release_marker("caller");
        source.release_marker("caller");
        assert!(source.identity_sessions.borrow().is_empty());
        assert!(source.sessions.borrow().is_empty());
        let replacement = source.session_for("solo", "caller".into()).unwrap();
        let replacement_first = build(&replacement).unwrap();
        assert_eq!(replacement.x_correlation_id, "caller");
        assert_eq!(
            replacement_first.uuid,
            request_id(7, "phase:0", "Profiling", "solo", 0, 1, 0)
        );
        assert_ne!(first.uuid, replacement_first.uuid);
        assert_eq!(source.identity_generation.get(), 2);
        assert_eq!(source.identity_sessions.borrow()["caller"], (1, 0));
        // Retiring the source's binding does not erase claims held by a clone.
        assert!(build(&cloned).is_err());
        assert_eq!(mint.borrow().len(), 2);
    }
}

/// Exercise continuation through reply capture, not recorded jump-resume.
/// Pinning materialize's identity position to zero must collide on turn two.
#[tokio::test]
async fn continuation_turns_mint_their_own_request_identity() {
    let fx = fixture().await;
    let mint = Mint::default();
    let mut source = fx.configured(7, "phase:0", &mint);
    let session = source.next(None).unwrap();
    assert_eq!(mint.borrow().len(), 1, "one session claim before building");
    let options = aiperf_core::dispatch::turn::TurnBuildOptions {
        phase: Profiling,
        ..Default::default()
    };
    let first = session.build_first_turn(None, options).unwrap();
    assert_eq!(first.turn_index, 0);
    assert!(!first.is_final_turn());
    assert_eq!(mint.borrow().len(), 2, "first request claimed separately");
    let reply = session
        .backend
        .prepare_reply_capture(aiperf_core::model::exchange::credit::TurnResponse {
            text: "captured reply".into(),
            assistant_message: None,
            assistant_raw_messages: None,
            output_token_ids: None,
            client_completion_tokens: None,
            completion_tokens: Some(1),
            terminal: aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
        })
        .await
        .unwrap();
    let second = session.build_next_turn(&first, reply, options).unwrap();
    assert_eq!(second.turn_index, 1);
    assert!(second.is_final_turn());
    assert_ne!(first.uuid, second.uuid);
    for (position, turn) in [(0, &first), (1, &second)] {
        assert_eq!(turn.uuid.get_version_num(), 8);
        assert_eq!(
            turn.uuid,
            request_id(
                7,
                "phase:0",
                "Profiling",
                &session.conversation_id,
                0,
                0,
                position
            )
        );
    }
    assert_eq!(
        mint.borrow().len(),
        3,
        "one session plus both request claims"
    );
}

#[tokio::test]
async fn late_identity_configuration_refuses_without_splitting_live_or_retired_custody() {
    let fx = fixture().await;
    for deferred in [false, true] {
        for configured in [false, true] {
            let mint = Mint::default();
            let mut source = if configured {
                fx.configured(7, "phase:0", &mint)
            } else {
                fx.source()
            }
            .with_deferred_turn_bodies(deferred);
            let old_seed = source.identity_seed;
            let old_scope = source.identity_scope.clone();
            let old_basis = source.identity_basis;
            let old_mint = source.identity_mint.clone();
            let session = source.session_for("solo", "caller".into()).unwrap();
            let cloned = session.clone();
            let foreign_mint = Mint::default();
            assert!(
                source
                    .configure_identity(99, "replacement", foreign_mint.clone())
                    .is_err()
            );
            assert_eq!(source.identity_seed, old_seed);
            assert_eq!(source.identity_scope, old_scope);
            assert_eq!(source.identity_basis, old_basis);
            assert!(Rc::ptr_eq(&source.identity_mint, &old_mint));
            // Both request phases still use the original source's cached bytes.
            for (position, phase, spelling) in [(0, Warmup, "Warmup"), (1, Profiling, "Profiling")]
            {
                let turn = cloned
                    .build_deferred_turn(
                        position,
                        None,
                        TurnBuildOptions {
                            phase,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                assert_eq!(
                    turn.uuid,
                    request_id(
                        old_seed,
                        &old_scope,
                        spelling,
                        "solo",
                        0,
                        0,
                        position as u64
                    )
                );
            }
            assert_eq!(old_mint.borrow().len(), 2);
            assert!(foreign_mint.borrow().is_empty());
            source.release_marker("caller");
            assert!(source.identity_sessions.borrow().is_empty());
            // Retirement must not unlock a source while an old clone survives.
            assert!(
                source
                    .configure_identity(99, "replacement", foreign_mint)
                    .is_err()
            );
            assert!(
                cloned
                    .build_deferred_turn(
                        0,
                        None,
                        TurnBuildOptions {
                            phase: Warmup,
                            ..Default::default()
                        }
                    )
                    .is_err()
            );
        }
    }
}

#[tokio::test]
async fn a_new_phase_can_configure_after_another_source_advances_the_shared_generation() {
    let fx = fixture().await;
    let shared = RunScopedSampler::default();
    let samplers = crate::dataset::SamplerRegistry::with_builtin_strategies().unwrap();
    let make_source = || {
        Source::preferred_with_prepared_resolver_for_partition(
            fx.view.clone(),
            "test-model",
            4,
            RngRoot::new(Some(7)),
            &samplers,
            fx.resolver.clone(),
            Some(ModuloWorkerGroupPartition::direct()),
            Some(&shared),
        )
        .unwrap()
    };
    let mint = Mint::default();
    let mut warmup = make_source();
    warmup
        .configure_identity(7, "warmup", mint.clone())
        .unwrap();
    let live_warmup = warmup.session_for("solo", "warmup-live".into()).unwrap();
    let mut profiling = make_source();
    assert_eq!(profiling.identity_generation.get(), 1);
    profiling
        .configure_identity(7, "profiling", mint.clone())
        .unwrap();
    let live_profile = profiling
        .session_for("solo", "profiling-live".into())
        .unwrap();
    let first = live_warmup
        .build_deferred_turn(0, None, TurnBuildOptions::default())
        .unwrap();
    let second = live_profile
        .build_deferred_turn(0, None, TurnBuildOptions::default())
        .unwrap();
    assert_ne!(first.uuid, second.uuid);
    assert_eq!(profiling.identity_generation.get(), 2);
    assert_eq!(mint.borrow().len(), 2);
}
