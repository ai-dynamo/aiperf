// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Behavioural composition tests for the passive execution infrastructure.

mod agentic_tests;
mod agentperf_v2_tests;
mod artifact_tests;
mod binding_tests;
mod core_tests;
mod corpus_tests;
mod credential_tests;
mod load_tests;
mod m10_format_tests;
mod preparation_tests;
mod scripted_engine;
mod withdrawal_fuzz_tests;

use aiperf_core::clock::Clock;
use aiperf_core::clock::{
    SimClock,
    park::{SimPollProgress, Starved, poll_until_parked},
};
use aiperf_core::rng::{
    ConfiguredRandomGenerator, PythonRandomGenerator, RandomGenerator, RngRoot,
    RuntimeRngBackend::{Python, Rust},
    RustRandomGenerator, with_runtime_rng_backend,
};
use std::{future::poll_fn, pin::pin, rc::Rc, task::Poll};

#[test]
fn host_alone_advances_the_clock_and_local_tasks_resume() {
    let clock = Rc::new(SimClock::new_at(-100));
    let task_clock = clock.clone();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let _guard = runtime.enter();
    let local = tokio::task::LocalSet::new();
    let mut body = pin!(local.run_until(async move {
        tokio::task::spawn_local(async move {
            task_clock.sleep(10).await;
            7
        })
        .await
        .unwrap()
    }));
    let mut progress = SimPollProgress::new(&clock);
    assert!(
        poll_until_parked(&clock, &mut progress, body.as_mut())
            .unwrap()
            .is_pending()
    );
    assert_eq!(clock.now_ns(), -100);
    assert_eq!(clock.next_event_time(), Some(-90));
    clock.advance_to(-90);
    assert_eq!(
        poll_until_parked(&clock, &mut progress, body.as_mut()).unwrap(),
        Poll::Ready(7)
    );
    assert_eq!(clock.now_ns(), -90);
    assert_eq!(clock.next_event_time(), None);
}

#[test]
fn self_waking_work_is_rejected_without_advancing_time() {
    let clock = SimClock::new_at(42);
    let mut progress = SimPollProgress::new(&clock);
    let body = poll_fn::<(), _>(|cx| {
        cx.waker().wake_by_ref();
        Poll::Pending
    });
    assert_eq!(
        poll_until_parked(&clock, &mut progress, pin!(body)),
        Err(Starved { at_ns: 42 })
    );
    assert_eq!(clock.now_ns(), 42);
}

#[test]
fn scoped_backends_control_seeded_draws_and_retained_streams() {
    let mut retained = with_runtime_rng_backend(Python, || {
        let mut seeded = ConfiguredRandomGenerator::from_seed_or_entropy(Some(7));
        assert_eq!(
            seeded.random(),
            PythonRandomGenerator::from_seed_or_entropy(Some(7)).random()
        );
        let mut derived =
            RngRoot::new(Some(7)).derive_generator::<ConfiguredRandomGenerator>("scope");
        let mut expected = RngRoot::new(Some(7)).derive_generator::<PythonRandomGenerator>("scope");
        assert_eq!(derived.random(), expected.random());
        seeded
    });
    with_runtime_rng_backend(Rust, || {
        let mut generator = ConfiguredRandomGenerator::from_seed_or_entropy(Some(7));
        assert_eq!(
            generator.random(),
            RustRandomGenerator::from_seed(Some(7)).random()
        );
        let mut expected = PythonRandomGenerator::from_seed_or_entropy(Some(7));
        expected.random();
        assert_eq!(retained.random(), expected.random());
    });
}

#[test]
fn nested_scope_restores_enclosing_rust_scope_after_unwind() {
    let rust_draw = RustRandomGenerator::from_seed(Some(7)).random();
    let python_draw = PythonRandomGenerator::from_seed_or_entropy(Some(7)).random();
    assert_ne!(rust_draw, python_draw);
    with_runtime_rng_backend(Rust, || {
        let unwound = std::panic::catch_unwind(|| {
            with_runtime_rng_backend(Python, || panic!("scope unwind"))
        });
        assert!(unwound.is_err());
        let mut generator = ConfiguredRandomGenerator::from_seed_or_entropy(Some(7));
        assert_eq!(generator.random(), rust_draw);
    });
}

#[test]
fn coordinate_scope_preserves_request_identity_and_shared_duplicate_custody() {
    use aiperf_core::dispatch::identity::{IdentityKind, IdentityMint, IdentityScope};
    let scope = IdentityScope {
        seed: 7,
        phase: "profiling".into(),
        lane: 2,
        mint: Rc::new(std::cell::RefCell::new(IdentityMint::default())),
    };
    let mint_request = |scope: &IdentityScope, generation| {
        scope.mint.borrow_mut().mint(
            IdentityKind::Request,
            scope.coordinate("root", generation, 0, 0, 0),
        )
    };
    let first = mint_request(&scope, 0).unwrap();
    assert_eq!(first.to_string(), "eecead4b-f576-86d7-8432-9c21c4095a07");
    assert_eq!(mint_request(&scope.clone(), 0).unwrap_err().id, first);
    let recycled = mint_request(&scope, 1).unwrap();
    assert_ne!(first, recycled);
    let replay = IdentityScope {
        mint: Default::default(),
        ..scope
    };
    assert_eq!(first, mint_request(&replay, 0).unwrap());
    assert_eq!(recycled, mint_request(&replay, 1).unwrap());
}
