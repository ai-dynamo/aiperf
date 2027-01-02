// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual profiling refill ownership observed before queued dispatch callbacks.

use std::cell::{Cell, RefCell};
use std::future::Future;
use std::rc::Rc;
use std::task::{Context, Poll, Waker};

use crate::timing::StopConfig;
use crate::timing::phase::PhaseProgressError;
use aiperf_core::clock::SimClock;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
use aiperf_core::model::exchange::credit::IssuedCredit;
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;

use super::*;
use aiperf_core::registry::EndpointId;
use {
    crate::multiturn::NativeDatasetConversationSource,
    crate::multiturn::PreparedEndpointTableResolver, crate::multiturn::prepare_resident_dataset,
};
use {
    crate::scheduling::scheduled::TurnDispatcher,
    crate::scheduling::scheduled::TurnLifecycleObserver,
};
use {
    aiperf_core::endpoints::EndpointRegistry, aiperf_core::endpoints::PreparedEndpointTable,
    aiperf_core::endpoints::RawEndpointConfig,
};

fn source() -> Box<dyn ConversationSource> {
    let rows = super::gate_setup_tests::rows();
    let dataset = crate::agentx::source_programs::compile_dataset(
        &rows,
        true,
        false,
        CacheBustTarget::FirstTurnPrefix,
        crate::agentx::source_programs::SourceInputCounts::Client(&str::len),
    )
    .unwrap();
    let endpoint_id = EndpointId::new("chat").unwrap();
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &endpoint_id,
            RawEndpointConfig {
                streaming: true,
                use_server_token_count: true,
                ..Default::default()
            },
        )
        .unwrap();
    let mut table = PreparedEndpointTable::new();
    let key = table.push(endpoint).unwrap();
    let resolver = Rc::new(
        PreparedEndpointTableResolver::single(
            Rc::new(table),
            PreparedEndpointReference { key, endpoint_id },
        )
        .unwrap(),
    );
    let resident = prepare_resident_dataset(
        dataset,
        resolver.as_ref(),
        "test-model",
        &crate::multiturn::DEFAULT_RESIDENT_DATASET_LOWERER,
    )
    .unwrap();
    Box::new(
        NativeDatasetConversationSource::sequential_with_prepared_resolver(
            crate::dataset::ResidentDatasetView::full(resident),
            "test-model",
            1,
            resolver,
        )
        .unwrap(),
    )
}

struct NoDispatch;

#[async_trait::async_trait(?Send)]
impl TurnDispatcher for NoDispatch {
    async fn dispatch_turn(
        &self,
        _: TurnToSend,
        _: &dyn RequestObserver,
        _: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        anyhow::bail!("refill inspection must precede wire dispatch")
    }
}

struct RejectRefill {
    refused: Cell<usize>,
}

impl TurnLifecycleObserver for RejectRefill {
    fn on_issue(&self, _: &TurnToSend) -> bool {
        true
    }

    fn on_first_token(&self, _: uuid::Uuid) {}

    fn on_terminal(&self, _: &IssuedCredit, _: &TurnDispatchOutcome) {}

    fn on_tree_owner_admitted(&self, remaining: u64) -> Result<(), PhaseProgressError> {
        // The untouched survivor has three remaining turns. A fresh refill has
        // six, while the drained old owner has none (or a dormant zero cursor).
        if remaining == 3 {
            Ok(())
        } else {
            self.refused.set(self.refused.get() + 1);
            Err(PhaseProgressError::TreeAdmissionClosed)
        }
    }
}

fn refill_case(refuse: bool) {
    let executor = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    executor.block_on(tokio::task::LocalSet::new().run_until(async move {
        let mut config = super::gate_setup_tests::config();
        config.cache_bust_target =
            aiperf_core::model::exchange::cache_bust::CacheBustTarget::FirstTurnPrefix;
        let mut plan = (*config.lanes).clone();
        plan.lanes.push(plan.lanes[0].clone());
        config.lanes = std::sync::Arc::new(plan);
        config.concurrency = 2;
        let initial = prepare_profiling(
            &config,
            aiperf_core::dispatch::identity::IdentityScope::local_declared("agentic-local"),
        )
        .unwrap();
        let (old_root, survivor_root, handoff) = {
            let mut book = initial.book.borrow_mut();
            let drained = book.lanes[0].as_mut().unwrap();
            drained.members[0].next_index = 6;
            drained.members[0].state = MemberState::Terminal;
            drained.recorded_prefixes.insert("root".into(), 6);
            let old_root = drained.root_id();
            let survivor_root = book.lanes[1].as_ref().unwrap().root_id();
            let handoff = book.to_handoff(
                &initial.shapes,
                |instance| instance.recorded_prefixes.clone(),
                WarmupHandoffMode::Pressure,
            );
            (old_root, survivor_root, handoff)
        };
        assert!(handoff.lanes[&0].members.is_empty());
        let previous_passes = handoff.recycle_pass.clone();
        assert!(!previous_passes.is_empty());
        assert!(previous_passes.contains_key("root"));
        *config.warmup_handoff.lock().unwrap() = Some(handoff);
        let prepared = prepare_profiling(
            &config,
            aiperf_core::dispatch::identity::IdentityScope::local_declared("agentic-local"),
        )
        .unwrap();
        assert_eq!(
            prepared.gate.completed_prefixes(&old_root).unwrap()[0].next_turn_index,
            6
        );
        assert_eq!(
            prepared.gate.completed_prefixes(&survivor_root).unwrap()[0].next_turn_index,
            3
        );
        let book = prepared.book.clone();
        let shapes = prepared.shapes.clone();
        let runtime = crate::scheduling::test_util::scheduled_runtime(
            Rc::new(SimClock::new()),
            0,
            Rc::new(NoDispatch),
            StopConfig::default(),
            false,
            crate::timing::Phase::Profiling,
        );
        let observer = Rc::new(RejectRefill {
            refused: Cell::new(0),
        });
        if refuse {
            runtime.set_turn_lifecycle_observer(observer.clone());
        }
        let ledger_slot = Rc::new(RefCell::new(None));
        let driver_slot = RefCell::new(None);
        let mut execution = Box::pin(execute_profiling(
            runtime.clone(),
            Rc::new(RefCell::new(source())),
            &config,
            None,
            &ledger_slot,
            &driver_slot,
            prepared,
            false,
        ));
        let mut context = Context::from_waker(Waker::noop());
        assert!(matches!(
            execution.as_mut().poll(&mut context),
            Poll::Pending
        ));
        let driver = driver_slot.borrow().as_ref().unwrap().clone();
        let gate = driver.gate().borrow();
        assert_eq!(
            gate.completed_prefixes(&survivor_root).unwrap()[0].next_turn_index,
            3
        );
        if refuse {
            assert!(observer.refused.get() > 0);
            assert!(book.borrow().lanes[0].is_none());
            assert_eq!(
                gate.completed_prefixes(&old_root).unwrap()[0].next_turn_index,
                6
            );
            let current = book.borrow().to_handoff(
                &shapes,
                |instance| instance.recorded_prefixes.clone(),
                WarmupHandoffMode::Pressure,
            );
            assert_eq!(current.recycle_pass, previous_passes);
        } else {
            let book = book.borrow();
            let replacement = book.lanes[0].as_ref().unwrap();
            assert_ne!(replacement.root_id(), old_root);
            assert_eq!(replacement.root_template, "root");
            assert_eq!(replacement.members[0].next_index, 0);
            assert!(replacement.lease.is_some());
            assert!(
                gate.completed_prefixes(&replacement.root_id())
                    .unwrap()
                    .is_empty()
            );
            assert!(gate.completed_prefixes(&old_root).unwrap().is_empty());
            let current = book.to_handoff(
                &shapes,
                |instance| instance.recorded_prefixes.clone(),
                WarmupHandoffMode::Pressure,
            );
            let mut expected_passes = previous_passes;
            *expected_passes.get_mut("root").unwrap() += 1;
            assert_eq!(current.recycle_pass, expected_passes);
        }
        assert!(!runtime.has_fatal_error());
        drop(gate);
        drop(execution);
        runtime.scheduler().cancel_pending();
        driver.complete_phase();
        driver.close_leases();
    }));
}

#[test]
fn successful_execute_refill_replaces_only_the_drained_runtime_root() {
    refill_case(false);
}

#[test]
fn refused_execute_refill_preserves_inherited_gate_prefixes() {
    refill_case(true);
}
