// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for the parent module.

use std::collections::HashMap;

use crate::scheduling::test_util::synthetic_prepared_source;

use super::*;

async fn workload(users: usize, rate: f64, turns: usize) -> UserCentricWorkload {
    let source = synthetic_prepared_source(turns, 4, 1, None, "m").await;
    UserCentricWorkload::new(
        UserCentricConfig {
            num_users: users,
            request_rate: rate,
            concurrency: None,
            prefill_concurrency: None,
        },
        source,
        aiperf_core::model::exchange::credit::CreditPhase::Profiling,
    )
    .unwrap()
}

struct ObservedDraws {
    source: Box<dyn ConversationSource>,
    draws: Rc<Cell<usize>>,
    retired_identities: Rc<RefCell<Vec<String>>>,
    fail_on: Option<usize>,
}

impl ConversationSource for ObservedDraws {
    fn conversations(
        &self,
    ) -> Box<dyn ExactSizeIterator<Item = &crate::dataset::model::ConversationMetadata> + '_> {
        self.source.conversations()
    }

    fn sampled_conversations(
        &self,
    ) -> Box<dyn ExactSizeIterator<Item = &crate::dataset::model::ConversationMetadata> + '_> {
        self.source.sampled_conversations()
    }

    fn next(&mut self, correlation: Option<String>) -> Result<SampledSession> {
        let draw = self.draws.get() + 1;
        self.draws.set(draw);
        if self.fail_on == Some(draw) {
            bail!("injected initial user sampling failure");
        }
        self.source.next(correlation)
    }

    fn session_for(&self, id: &str, correlation: String) -> Result<SampledSession> {
        self.source.session_for(id, correlation)
    }

    fn release_marker(&self, correlation: &str) {
        self.source.release_marker(correlation);
    }

    fn retire_conversation_identity(&self, correlation: &str) {
        self.retired_identities
            .borrow_mut()
            .push(correlation.to_owned());
        self.source.retire_conversation_identity(correlation);
    }

    fn cache_bust_phase(&self) -> Option<crate::multiturn::cache_bust::RunScopedMarkers> {
        self.source.cache_bust_phase()
    }
}

async fn observed_workload(
    fail_on: Option<usize>,
) -> (
    UserCentricWorkload,
    Rc<Cell<usize>>,
    Rc<RefCell<Vec<String>>>,
) {
    let draws = Rc::new(Cell::new(0));
    let retired_identities = Rc::new(RefCell::new(Vec::new()));
    let source = ObservedDraws {
        source: synthetic_prepared_source(3, 4, 1, None, "m").await,
        draws: draws.clone(),
        retired_identities: retired_identities.clone(),
        fail_on,
    };
    let workload = UserCentricWorkload::new(
        UserCentricConfig {
            num_users: 4,
            request_rate: 20.0,
            concurrency: None,
            prefill_concurrency: None,
        },
        Box::new(source),
        aiperf_core::model::exchange::credit::CreditPhase::Profiling,
    )
    .unwrap();
    (workload, draws, retired_identities)
}

#[tokio::test]
async fn initial_users_sample_once_at_setup_not_control_construction() {
    let (workload, draws, _) = observed_workload(None).await;
    let control = workload.control();
    assert_eq!(control.snapshot().actual_value, 0);
    assert!(workload.session_slots().is_none());
    assert!(workload.prefill_slots().is_none());
    assert_eq!(draws.get(), 0);
    workload.setup().await.unwrap();
    workload.setup().await.unwrap();
    assert_eq!(workload.prepared_initial_users().unwrap().len(), 4);
    assert_eq!(draws.get(), 4);
    assert_eq!(control.snapshot().actual_value, 4);
    assert_eq!(workload.pool.identity_retention.borrow().len(), 4);
    workload.on_sending_complete();
    assert!(workload.pool.retain_identity("closed").is_err());
}

#[tokio::test]
async fn unmarked_user_retirement_releases_identity_exactly_once() {
    let (workload, _, retired_identities) = observed_workload(None).await;
    workload.setup().await.unwrap();
    let correlation_id = workload.prepared_initial_users().unwrap()[0]
        .turn
        .x_correlation_id
        .clone();
    assert!(workload.source.borrow().cache_bust_phase().is_none());

    workload.pool.retire(&correlation_id);
    workload
        .pool
        .release_identity(workload.source.as_ref(), &correlation_id);
    // Duplicate predecessor cleanup no longer owns this caller; the successor
    // minted below must start with fresh retention ownership.
    workload
        .pool
        .release_identity(workload.source.as_ref(), &correlation_id);

    assert_eq!(*retired_identities.borrow(), vec![correlation_id.clone()]);
    assert_eq!(workload.pool.identity_retention.borrow().len(), 3);
    assert!(
        !workload
            .pool
            .identity_retention
            .borrow()
            .contains(&correlation_id)
    );

    let _successor = workload
        .source
        .borrow_mut()
        .next(Some(correlation_id.clone()))
        .unwrap();
    workload.pool.retain_identity(&correlation_id).unwrap();
    assert_eq!(retired_identities.borrow().len(), 1);
    assert!(
        workload
            .pool
            .identity_retention
            .borrow()
            .contains(&correlation_id)
    );
    workload
        .pool
        .release_identity(workload.source.as_ref(), &correlation_id);
    assert_eq!(
        *retired_identities.borrow(),
        vec![correlation_id.clone(), correlation_id]
    );
}

#[tokio::test]
async fn initial_sampling_failure_is_sticky_without_more_draws() {
    let (workload, draws, _) = observed_workload(Some(2)).await;
    let first = workload.setup().await.unwrap_err().to_string();
    assert!(first.contains("injected initial user sampling failure"));
    assert_eq!(workload.setup().await.unwrap_err().to_string(), first);
    assert!(workload.prepared_initial_users().is_err());
    assert_eq!(draws.get(), 2);
}

#[tokio::test]
async fn setup_binds_fresh_user_to_actual_sample_length() {
    let workload = workload(4, 20.0, 3).await;
    workload.setup().await.unwrap();
    let initial_users = workload.prepared_initial_users().unwrap();
    let fresh = initial_users
        .iter()
        .find(|user| workload.pool.order(&user.turn.x_correlation_id) == Some(0))
        .unwrap();
    assert_eq!(fresh.turn.num_turns, 3);
    assert_eq!(initial_users.len(), 4);
}

#[tokio::test]
async fn adaptive_scale_up_staggers_and_scale_down_reports_retiring() {
    let workload = workload(4, 10.0, 3).await;
    workload.setup().await.unwrap();
    workload.pool.queue_initialized.set(true);
    let control = workload.control();
    control.set_target_users(6, 1_000).unwrap();
    assert_eq!(control.target_users(), 6);
    assert_eq!(workload.pool.turn_gap_ns.get(), 600_000_000);
    let mut spawn_times = workload
        .pool
        .spawns
        .borrow()
        .iter()
        .map(|entry| entry.at_ns)
        .collect::<Vec<_>>();
    spawn_times.sort_unstable();
    assert_eq!(spawn_times, vec![1_000, 100_001_000]);

    control.set_target_users(2, 2_000).unwrap();
    let snapshot = control.snapshot();
    assert_eq!(snapshot.target_value, 2);
    assert_eq!(snapshot.actual_value, 4);
    assert_eq!(snapshot.retiring_users, 2);
    assert!(!workload.pool.should_spawn());
    assert!(!workload.pool.should_spawn_replacement());
}

#[tokio::test]
async fn adaptive_target_rejects_zero() {
    let workload = workload(2, 10.0, 2).await;
    assert!(
        workload
            .control()
            .set_target_users(0, 0)
            .unwrap_err()
            .to_string()
            .contains("positive")
    );
}

async fn marked_workload(
    markers: crate::multiturn::cache_bust::RunScopedMarkers,
    users: usize,
    fail_on: Option<usize>,
) -> (UserCentricWorkload, Rc<Cell<usize>>) {
    use crate::dataset::loaders::LoaderRegistry;
    use crate::dataset::loaders::compose::ComposeConfig;
    use crate::dataset::{DatasetSource, LoadConfig, ResidentDatasetView};
    use crate::multiturn::{
        NativeDatasetConversationSource, PreparedEndpointTableResolver,
        PreparedTurnEndpointResolver, prepare_resident_dataset,
    };
    use aiperf_core::endpoints::{EndpointRegistry, PreparedEndpointTable, RawEndpointConfig};
    use aiperf_core::model::exchange::credit::PreparedEndpointReference;
    use aiperf_core::registry::EndpointId;
    let dataset = LoaderRegistry::with_core_formats()
        .unwrap()
        .build_dataset(
            Some("multi_turn"),
            &LoadConfig::new(DatasetSource::Inline(serde_json::json!([{
                "session_id": "c0", "turns": [{"text": "hello"}, {"text": "again"}]
            }]))),
            &ComposeConfig::new("m", aiperf_core::rng::RngRoot::new(Some(1))),
            &aiperf_core::tokenizers::TiktokenTokenizer::builtin(),
        )
        .await
        .unwrap();
    let endpoint_id = EndpointId::new("chat").unwrap();
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(&endpoint_id, RawEndpointConfig::default())
        .unwrap();
    let mut table = PreparedEndpointTable::new();
    let key = table.push(endpoint).unwrap();
    let resolver: Rc<dyn PreparedTurnEndpointResolver> = Rc::new(
        PreparedEndpointTableResolver::single(
            Rc::new(table),
            PreparedEndpointReference { key, endpoint_id },
        )
        .unwrap(),
    );
    let resident = prepare_resident_dataset(
        dataset,
        resolver.as_ref(),
        "m",
        &crate::multiturn::DEFAULT_RESIDENT_DATASET_LOWERER,
    )
    .unwrap();
    let source = NativeDatasetConversationSource::sequential_with_prepared_resolver(
        ResidentDatasetView::full(resident),
        "m",
        2,
        resolver,
    )
    .unwrap()
    .with_cache_bust_markers(markers);
    let draws = Rc::new(Cell::new(0));
    let workload = UserCentricWorkload::new(
        UserCentricConfig {
            num_users: users,
            request_rate: 1.0,
            concurrency: None,
            prefill_concurrency: None,
        },
        Box::new(ObservedDraws {
            source: Box::new(source),
            draws: draws.clone(),
            retired_identities: Rc::new(RefCell::new(Vec::new())),
            fail_on,
        }),
        aiperf_core::model::exchange::credit::CreditPhase::Profiling,
    )
    .unwrap();
    (workload, draws)
}

struct ImmediateDispatcher {
    clock: Rc<dyn aiperf_core::clock::Clock>,
    sent: Rc<Cell<usize>>,
}

#[async_trait(?Send)]
impl crate::scheduling::scheduled::TurnDispatcher for ImmediateDispatcher {
    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        observer: &dyn aiperf_core::model::exchange::dispatch::RequestObserver,
        _on_first_token: &dyn Fn(i64),
    ) -> Result<aiperf_core::model::exchange::measure::TurnDispatchOutcome> {
        use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
        self.sent.set(self.sent.get() + 1);
        observer.on_terminal(turn.uuid, ReplayTerminalStatus::Completed);
        Ok(aiperf_core::model::exchange::measure::TurnDispatchOutcome {
            completion_error:
                aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
            start_ns: self.clock.now_ns(),
            end_ns: self.clock.now_ns(),
            last_content_ns: None,
            terminal: ReplayTerminalStatus::Completed,
            response_text: String::new(),
            model_response: Default::default(),
            chat_capture: None,
            prompt_tokens: None,
            completion_tokens: Some(0),
            http: Default::default(),
        })
    }
}

fn marker_run() -> crate::multiturn::cache_bust::RunScopedMarkers {
    crate::multiturn::cache_bust::RunScopedMarkers::new(
        "user-phase".into(),
        aiperf_core::model::exchange::cache_bust::CacheBustTarget::FirstTurnPrefix,
        None,
    )
}

fn assert_cancelled_timer_releases_markers(users: usize, stop: crate::timing::StopConfig) {
    use aiperf_core::clock::Clock;
    use aiperf_core::clock::SimClock;
    use aiperf_core::clock::drive_sim;
    let setup_runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let markers = marker_run();
    let (old, draws) = setup_runtime.block_on(marked_workload(markers.for_phase(0), users, None));
    old.source
        .borrow()
        .cache_bust_phase()
        .unwrap()
        .activate(0)
        .unwrap();
    setup_runtime.block_on(old.setup()).unwrap();
    setup_runtime.block_on(old.setup()).unwrap();
    assert_eq!(draws.get(), users);
    let issued_marker = old.prepared_initial_users().unwrap()[0]
        .turn
        .cache_bust
        .clone()
        .unwrap();
    let old_keys: Vec<_> = old
        .pool
        .identity_retention
        .borrow()
        .iter()
        .cloned()
        .collect();
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let sent = Rc::new(Cell::new(0));
    let observed = sent.clone();
    let old = Rc::new(old);
    let executed = old.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let runtime = crate::scheduling::test_util::scheduled_runtime(
            runtime_clock.clone(),
            runtime_clock.now_ns(),
            Rc::new(ImmediateDispatcher {
                clock: runtime_clock,
                sent: observed,
            }),
            stop,
            true,
            crate::timing::cancellation::Phase::Profiling,
        );
        executed.execute(runtime).await.unwrap();
        executed.on_sending_complete();
    });
    assert!(!outcome.deadlocked);
    assert_eq!(sent.get(), 1);
    if users == 1 {
        assert_eq!(
            old.pool
                .users
                .borrow()
                .values()
                .next()
                .unwrap()
                .next_send_ns,
            1_000_000_000,
            "continuation was materialized and paced before cancellation"
        );
    }
    assert_eq!(
        draws.get(),
        users,
        "cancellation must not sample replacements"
    );
    assert!(old.pool.identity_retention.borrow().is_empty());
    for key in &old_keys {
        assert!(!markers.has_retained_marker(key));
    }
    let frontier = old
        .source
        .borrow()
        .cache_bust_phase()
        .unwrap()
        .seal()
        .unwrap();
    assert_eq!(frontier, users as u64);
    let (next, _) = setup_runtime.block_on(marked_workload(markers.for_phase(0), users, None));
    let next_phase = next.source.borrow().cache_bust_phase().unwrap();
    next_phase.activate(frontier).unwrap();
    setup_runtime.block_on(next.setup()).unwrap();
    assert_ne!(
        next.prepared_initial_users().unwrap()[0]
            .turn
            .cache_bust
            .as_ref()
            .unwrap()
            .text,
        issued_marker.text
    );
    assert!(markers.has_retained_marker(&old_keys[0]));
    let successor = markers
        .mint("c0", Some(&old_keys[0]), None)
        .unwrap()
        .unwrap();
    old.on_sending_complete();
    old.pool.release_identity(old.source.as_ref(), &old_keys[0]);
    assert!(markers.has_retained_marker(&old_keys[0]));
    assert_eq!(
        markers
            .mint("c0", Some(&old_keys[0]), None)
            .unwrap()
            .unwrap(),
        successor
    );
    assert!(
        !issued_marker.text.is_empty(),
        "issued credit retains its marker bytes"
    );
    assert_eq!(next_phase.seal().unwrap(), frontier + users as u64);
    next.on_sending_complete();
}

#[test]
fn cancelled_initial_timer_releases_markers_before_numeric_caller_reuse() {
    assert_cancelled_timer_releases_markers(
        2,
        crate::timing::StopConfig {
            total_expected_requests: Some(1),
            ..Default::default()
        },
    );
}

#[test]
fn cancelled_continuation_timer_releases_markers_before_next_phase() {
    assert_cancelled_timer_releases_markers(
        1,
        crate::timing::StopConfig {
            expected_duration_ns: Some(1),
            ..Default::default()
        },
    );
}

#[tokio::test]
async fn partial_setup_failure_releases_markers_without_redrawing() {
    let markers = marker_run();
    let phase = markers.for_phase(0);
    phase.activate(0).unwrap();
    let (workload, draws) = marked_workload(phase.clone(), 2, Some(2)).await;
    let error = workload.setup().await.unwrap_err().to_string();
    assert_eq!(workload.setup().await.unwrap_err().to_string(), error);
    assert_eq!(draws.get(), 2);
    assert!(workload.pool.identity_retention.borrow().is_empty());
    for planned in &workload.planned_users {
        assert!(!markers.has_retained_marker(&planned.user_id.to_string()));
    }
    assert_eq!(
        phase.seal().unwrap(),
        1,
        "consumed ordinals are never rewound"
    );
}

#[tokio::test]
async fn single_turn_dataset_is_rejected() {
    let source = synthetic_prepared_source(1, 4, 1, None, "m").await;
    let result = UserCentricWorkload::new(
        UserCentricConfig {
            num_users: 2,
            request_rate: 10.0,
            concurrency: None,
            prefill_concurrency: None,
        },
        source,
        aiperf_core::model::exchange::credit::CreditPhase::Profiling,
    );
    assert!(matches!(result, Err(error) if error.to_string().contains("multi-turn")));
}

async fn scoped_workload(
    users: usize,
    rate: f64,
    turns: usize,
    id_scope: ModuloWorkerGroupPartition,
) -> UserCentricWorkload {
    let source = synthetic_prepared_source(turns, 4, 1, None, "m").await;
    UserCentricWorkload::with_prefill_slots(
        UserCentricConfig {
            num_users: users,
            request_rate: rate,
            concurrency: None,
            prefill_concurrency: None,
        },
        source,
        None,
        aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        None,
        id_scope,
        UserCentricPhaseScope::single(),
    )
    .unwrap()
}

#[tokio::test]
async fn identity_scope_keeps_the_oracle_user_id_sequence() {
    // The single issuer is the (0, 1) partition: plan ids and churn
    // allocations stay the dense 1-based sequence the pinned oracle
    // fixture (`scheduling_python_62510dc2b.json`) compares against.
    let workload = scoped_workload(2, 20.0, 3, ModuloWorkerGroupPartition::direct()).await;
    let planned: Vec<u64> = workload
        .planned_users
        .iter()
        .map(|user| user.user_id)
        .collect();
    assert_eq!(planned, vec![2, 3], "plan burns virtually-done user 1");
    assert_eq!(workload.pool.allocate_user_id(), 4);
    assert_eq!(workload.pool.allocate_user_id(), 5);
}

#[tokio::test]
async fn scoped_user_ids_stay_in_the_shard_residue_class_and_disjoint() {
    // Four shards of one user each (the `users == workers` shape) must not
    // re-issue one another's ids: shard `g` of `M` owns `id % M == g` for
    // the seeded plan and every churn allocation after it.
    let mut allocated: HashMap<u64, u32> = HashMap::new();
    for index in 0..4u32 {
        let scope = ModuloWorkerGroupPartition::new(index, 4).unwrap();
        let workload = scoped_workload(1, 20.0, 3, scope).await;
        let planned: Vec<u64> = workload
            .planned_users
            .iter()
            .map(|user| user.user_id)
            .collect();
        let max_planned = *planned.iter().max().unwrap();
        let churn = [
            workload.pool.allocate_user_id(),
            workload.pool.allocate_user_id(),
        ];
        for id in planned.iter().chain(churn.iter()) {
            assert_eq!(
                *id % 4,
                u64::from(index),
                "shard {index} minted {id} outside its residue class"
            );
            assert!(
                allocated.insert(*id, index).is_none(),
                "id {id} collides across shards"
            );
        }
        assert!(
            churn.iter().all(|id| *id > max_planned),
            "churn ids {churn:?} must continue above the plan's {max_planned}"
        );
        assert_eq!(churn[0] + 4, churn[1], "churn strides by the modulus");
    }
}

/// The shards' shares of the authored cohort reconstruct it exactly. This is
/// the property a thread-sliced `user_centric` phase exists to preserve: at
/// maximal sharding a shard-local plan seeds nothing but a fresh user, so no
/// shard starts in steady state and `--workers` silently changes the planned
/// turn mix.
#[test]
fn shard_shares_reconstruct_the_authored_cohort() {
    let authored = plan_user_centric(4, 2, 200.0);
    // The authored cohort: three users with one turn left, plus the fresh
    // replacement.
    assert_eq!(
        authored
            .initial_users
            .iter()
            .map(|user| user.max_turns)
            .collect::<Vec<_>>(),
        vec![1, 1, 1, 2]
    );

    let cohort = |thread_id: u32| AuthoredUserCentricCohort {
        users: 4,
        request_rate: 200.0,
        thread_id,
        workers: 4,
    };
    let mut reconstructed: Vec<crate::timing::user_centric::InitialUser> = (0..4)
        .flat_map(|thread_id| cohort(thread_id).shard_initial_users(2).0)
        .collect();
    reconstructed.sort_by_key(|user| user.user_id);
    assert_eq!(reconstructed, authored.initial_users);

    // Each shard owns exactly its residue class of the authored cohort, and
    // the id sequence continues from the authored plan so a replacement
    // cannot collide with another shard's initial users.
    for thread_id in 0..4 {
        let (share, next_user_id) = cohort(thread_id).shard_initial_users(2);
        assert_eq!(share.len(), 1, "shard {thread_id} owns one authored user");
        assert_eq!(next_user_id, 6, "ids continue past the authored cohort");
    }
    // The degenerate case: a shard-local plan at
    // `workers == users` would seed only the fresh user, so the seeded caps
    // would vanish. They survive here.
    assert_eq!(cohort(0).shard_initial_users(2).0[0].max_turns, 1);
    assert_eq!(cohort(3).shard_initial_users(2).0[0].max_turns, 2);
    assert_eq!(
        cohort(0).shard_initial_users(2).0[0].max_turns,
        plan_user_centric(1, 2, 200.0).initial_users[0].max_turns - 1,
        "the shard-local plan would have seeded a two-turn fresh user instead"
    );

    // An UNEVEN split. The share is derived from the slicer's own residue
    // rule, not from a per-shard count, so it must partition the authored
    // cohort exactly even when the authored `users` do not divide evenly —
    // the case least likely to hold if the two were computed differently.
    let uneven = |thread_id: u32| AuthoredUserCentricCohort {
        users: 5,
        request_rate: 200.0,
        thread_id,
        workers: 3,
    };
    let authored_five = plan_user_centric(5, 2, 200.0);
    let mut uneven_reconstructed: Vec<crate::timing::user_centric::InitialUser> = (0..3)
        .flat_map(|thread_id| uneven(thread_id).shard_initial_users(2).0)
        .collect();
    uneven_reconstructed.sort_by_key(|user| user.user_id);
    assert_eq!(uneven_reconstructed, authored_five.initial_users);
    assert_eq!(
        (0..3)
            .map(|thread_id| uneven(thread_id).shard_initial_users(2).0.len())
            .collect::<Vec<_>>(),
        vec![2, 2, 1],
        "users=5 over workers=3 splits 2/2/1, matching the slicer's owned_positions"
    );
}

async fn phase_scoped_workload(
    users: usize,
    rate: f64,
    turns: usize,
    phase_scope: UserCentricPhaseScope,
) -> UserCentricWorkload {
    let source = synthetic_prepared_source(turns, 4, 1, None, "m").await;
    UserCentricWorkload::with_prefill_slots(
        UserCentricConfig {
            num_users: users,
            request_rate: rate,
            concurrency: None,
            prefill_concurrency: None,
        },
        source,
        None,
        aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        None,
        ModuloWorkerGroupPartition::direct(),
        phase_scope,
    )
    .unwrap()
}

#[tokio::test]
async fn single_phase_scope_keeps_the_oracle_user_id_sequence() {
    // The identity scope (0, 1) of a single-phase run maps every id to
    // itself: plan ids and churn allocations stay the dense sequence the
    // pinned oracle fixture (`scheduling_python_62510dc2b.json`) compares
    // against.
    let workload = phase_scoped_workload(2, 20.0, 3, UserCentricPhaseScope::single()).await;
    let planned: Vec<u64> = workload
        .planned_users
        .iter()
        .map(|user| user.user_id)
        .collect();
    assert_eq!(planned, vec![2, 3], "plan burns virtually-done user 1");
    assert_eq!(workload.pool.allocate_user_id(), 4);
    assert_eq!(workload.pool.allocate_user_id(), 5);
}

#[tokio::test]
async fn phase_scopes_mint_disjoint_id_spaces_across_phases() {
    // Two user-centric phases in one run must not re-issue each other's
    // correlation ids: phase `p` of `P` owns `id % P == p` for the seeded
    // plan and every churn allocation after it.
    let warm = phase_scoped_workload(2, 20.0, 3, UserCentricPhaseScope::new(0, 2).unwrap()).await;
    let hot = phase_scoped_workload(2, 20.0, 3, UserCentricPhaseScope::new(1, 2).unwrap()).await;
    let mut warm_ids: HashSet<u64> = warm.planned_users.iter().map(|user| user.user_id).collect();
    let mut hot_ids: HashSet<u64> = hot.planned_users.iter().map(|user| user.user_id).collect();
    assert_eq!(
        warm_ids.iter().copied().collect::<HashSet<_>>(),
        HashSet::from([4, 6]),
        "phase 0 owns the even residue class"
    );
    assert_eq!(
        hot_ids.iter().copied().collect::<HashSet<_>>(),
        HashSet::from([5, 7]),
        "phase 1 owns the odd residue class"
    );
    // Churn continues each phase's own residue class above its plan.
    for _ in 0..3 {
        assert!(warm_ids.insert(warm.pool.allocate_user_id()));
        assert!(hot_ids.insert(hot.pool.allocate_user_id()));
    }
    assert!(warm_ids.iter().all(|id| id % 2 == 0));
    assert!(hot_ids.iter().all(|id| id % 2 == 1));
    assert!(warm_ids.is_disjoint(&hot_ids));
}

#[tokio::test]
async fn phase_scope_applies_to_the_authored_cohort_arm() {
    // A cohort-bound shard carries authored-plan ids, and two phases bind
    // the SAME authored user to the same shard (thread 0 owns authored
    // user 2 in both): without the phase remap both phases mint id 2.
    // Phase 1's scope must move its copy into its own residue class.
    let cohort = AuthoredUserCentricCohort {
        users: 4,
        request_rate: 200.0,
        thread_id: 0,
        workers: 4,
    };
    let source = synthetic_prepared_source(2, 4, 1, None, "m").await;
    let scoped = UserCentricWorkload::with_prefill_slots(
        UserCentricConfig {
            num_users: 1,
            request_rate: 50.0,
            concurrency: None,
            prefill_concurrency: None,
        },
        source,
        None,
        aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        Some(cohort),
        ModuloWorkerGroupPartition::direct(),
        UserCentricPhaseScope::new(1, 2).unwrap(),
    )
    .unwrap();
    let planned: Vec<u64> = scoped
        .planned_users
        .iter()
        .map(|user| user.user_id)
        .collect();
    assert_eq!(
        planned,
        vec![5],
        "authored user 2 mapped into phase 1's residue class"
    );
    // The churn base continues past the authored plan's own maximum
    // (id 5), remapped: 6 * 2 + 1.
    assert_eq!(scoped.pool.allocate_user_id(), 13);
    assert_eq!(scoped.pool.allocate_user_id(), 15);
}

async fn dual_scoped_workload(
    users: usize,
    rate: f64,
    turns: usize,
    id_scope: ModuloWorkerGroupPartition,
    phase_scope: UserCentricPhaseScope,
) -> UserCentricWorkload {
    let source = synthetic_prepared_source(turns, 4, 1, None, "m").await;
    UserCentricWorkload::with_prefill_slots(
        UserCentricConfig {
            num_users: users,
            request_rate: rate,
            concurrency: None,
            prefill_concurrency: None,
        },
        source,
        None,
        aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        None,
        id_scope,
        phase_scope,
    )
    .unwrap()
}

#[tokio::test]
async fn composed_phase_and_shard_scopes_mint_disjoint_ids() {
    // The merged end state is `id = (l*P + p)*m + i` with churn stride
    // `P*m`: two phases across a four-shard grid must mint pairwise
    // disjoint id spaces for the seeded plan and every churn allocation,
    // each cell owning its residue `p*m + i (mod P*m)`. This pins the
    // composition itself: a resolution that applied both remaps but left
    // the churn stride at `P` would collide (phase 0 shard 1's local id 3
    // and phase 1 shard 0's churn base would both mint 13 at P=2, m=2)
    // while passing each axis's own test.
    let (phases, shards) = (2u32, 4u32);
    let modulus = u64::from(phases * shards);
    let mut allocated: HashMap<u64, (u32, u32)> = HashMap::new();
    for p in 0..phases {
        for i in 0..shards {
            let workload = dual_scoped_workload(
                2,
                20.0,
                3,
                ModuloWorkerGroupPartition::new(i, shards).unwrap(),
                UserCentricPhaseScope::new(p, phases).unwrap(),
            )
            .await;
            let planned: Vec<u64> = workload
                .planned_users
                .iter()
                .map(|user| user.user_id)
                .collect();
            let max_planned = *planned.iter().max().unwrap();
            let churn = [
                workload.pool.allocate_user_id(),
                workload.pool.allocate_user_id(),
                workload.pool.allocate_user_id(),
            ];
            for id in planned.iter().chain(churn.iter()) {
                assert_eq!(
                    *id % modulus,
                    u64::from(p * shards + i),
                    "phase {p} shard {i} minted {id} outside its composed residue class"
                );
                assert!(
                    allocated.insert(*id, (p, i)).is_none(),
                    "id {id} collides across the phase x shard grid"
                );
            }
            assert!(
                churn.iter().all(|id| *id > max_planned),
                "churn ids {churn:?} must continue above the plan's {max_planned}"
            );
            assert_eq!(
                churn[0] + modulus,
                churn[1],
                "churn strides by the composed modulus"
            );
        }
    }
}

#[test]
fn phase_scope_requires_ordinal_below_count() {
    assert!(UserCentricPhaseScope::new(0, 0).is_err());
    assert!(UserCentricPhaseScope::new(2, 2).is_err());
    assert!(UserCentricPhaseScope::new(1, 2).is_ok());
    assert_eq!(
        UserCentricPhaseScope::single(),
        UserCentricPhaseScope::new(0, 1).unwrap()
    );
}
