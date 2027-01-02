// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `CancelLatch` contract tests.
//!
//! The no-runtime tests below are the no-task proof: `fire`, `child` and
//! `cascade_to` are exercised where no Tokio runtime exists, so any hidden
//! `spawn` or reactor dependency would panic, and the token's cancellation is
//! asserted visible synchronously, which a spawned task could not achieve
//! without a yield.

use aiperf_core::model::agent::cancel::CancelSource;
use aiperf_workloads::agent::api::cancel::CancelLatch;
use aiperf_workloads::agent::api::cancel::CancelOnDrop;

#[test]
fn fresh_latch_is_unfired() {
    let latch = CancelLatch::new();
    assert_eq!(latch.source(), None);
    assert!(!latch.token().is_cancelled());
}

#[test]
fn first_fire_wins_and_keeps_its_source() {
    let latch = CancelLatch::new();
    assert!(latch.fire(CancelSource::Operator));
    assert_eq!(latch.source(), Some(CancelSource::Operator));
    assert!(!latch.fire(CancelSource::WallTime));
    assert_eq!(latch.source(), Some(CancelSource::Operator));
}

#[test]
fn token_is_cancelled_exactly_when_the_latch_fires() {
    let latch = CancelLatch::new();
    let token = latch.token().clone();
    assert!(!token.is_cancelled());
    assert!(latch.fire(CancelSource::StopCondition));
    assert!(token.is_cancelled());
}

#[test]
fn child_fires_with_parent_and_never_propagates_up() {
    // No Tokio runtime exists in this test: child() spawns no task.
    let parent = CancelLatch::new();
    let child = parent.child();
    assert!(!child.token().is_cancelled());
    assert_eq!(child.source(), None);

    assert!(parent.fire(CancelSource::Operator));
    // The child token is cancelled synchronously (no yield), and the child
    // reports Parent: the parent's fire fired the child latch.
    assert!(child.token().is_cancelled());
    assert_eq!(child.source(), Some(CancelSource::Parent));
    // The child's first-fire-wins latch is already lost to the parent fire.
    assert!(!child.fire(CancelSource::WallTime));
    assert_eq!(child.source(), Some(CancelSource::Parent));

    let parent = CancelLatch::new();
    let child = parent.child();
    assert!(child.fire(CancelSource::WallTime));
    assert!(!parent.token().is_cancelled());
    assert_eq!(parent.source(), None);
}

#[test]
fn child_keeps_its_own_earlier_source() {
    let parent = CancelLatch::new();
    let child = parent.child();
    assert!(child.fire(CancelSource::Operator));
    assert!(parent.fire(CancelSource::PhaseEnd));
    assert_eq!(child.source(), Some(CancelSource::Operator));
}

#[test]
fn cascade_to_fires_the_dependent_with_parent_and_never_propagates_up() {
    // No Tokio runtime exists in this test: cascade_to and fire spawn no task.
    let latch = CancelLatch::new();
    let dependent = CancelLatch::new();
    latch.cascade_to(&dependent);
    assert!(!dependent.token().is_cancelled());

    assert!(latch.fire(CancelSource::WallTime));
    // The dependent's own token is really cancelled, synchronously.
    assert!(dependent.token().is_cancelled());
    assert_eq!(dependent.source(), Some(CancelSource::Parent));

    let latch = CancelLatch::new();
    let dependent = CancelLatch::new();
    latch.cascade_to(&dependent);
    assert!(dependent.fire(CancelSource::Operator));
    assert!(!latch.token().is_cancelled());
    assert_eq!(latch.source(), None);
}

#[test]
fn cascade_to_after_fire_fires_the_dependent_immediately() {
    let latch = CancelLatch::new();
    assert!(latch.fire(CancelSource::Operator));
    let dependent = CancelLatch::new();
    latch.cascade_to(&dependent);
    assert!(dependent.token().is_cancelled());
    assert_eq!(dependent.source(), Some(CancelSource::Parent));
}

#[test]
fn cascade_chain_terminates_and_fires_in_order() {
    let first = CancelLatch::new();
    let second = CancelLatch::new();
    let third = CancelLatch::new();
    first.cascade_to(&second);
    second.cascade_to(&third);
    // A registration cycle must not recurse indefinitely.
    third.cascade_to(&first);
    assert!(first.fire(CancelSource::PhaseEnd));
    assert!(second.token().is_cancelled());
    assert!(third.token().is_cancelled());
    assert_eq!(second.source(), Some(CancelSource::Parent));
    assert_eq!(third.source(), Some(CancelSource::Parent));
}

#[test]
fn a_cascade_registered_on_a_child_fires_when_the_parent_fires() {
    let parent = CancelLatch::new();
    let child = parent.child();
    let dependent = CancelLatch::new();
    child.cascade_to(&dependent);
    assert!(parent.fire(CancelSource::Operator));
    // The parent's fire fired the child latch, so the child's own cascade
    // dependent fired with Parent too.
    assert_eq!(child.source(), Some(CancelSource::Parent));
    assert!(child.token().is_cancelled());
    assert_eq!(dependent.source(), Some(CancelSource::Parent));
    assert!(dependent.token().is_cancelled());
    // The child already fired through the parent: a later direct fire wins
    // nothing, and the dependent keeps its first source.
    assert!(!child.fire(CancelSource::PhaseEnd));
    assert_eq!(dependent.source(), Some(CancelSource::Parent));
}

#[test]
fn a_cascade_on_a_grandchild_fires_when_the_root_fires() {
    let root = CancelLatch::new();
    let child = root.child();
    let grandchild = child.child();
    let dependent = CancelLatch::new();
    grandchild.cascade_to(&dependent);
    assert!(root.fire(CancelSource::WallTime));
    assert_eq!(child.source(), Some(CancelSource::Parent));
    assert_eq!(grandchild.source(), Some(CancelSource::Parent));
    assert_eq!(dependent.source(), Some(CancelSource::Parent));
    assert!(dependent.token().is_cancelled());
}

#[test]
fn a_dropped_intermediate_does_not_sever_descendant_cascades() {
    let root = CancelLatch::new();
    let middle = root.child();
    let leaf = middle.child();
    let dependent = CancelLatch::new();
    leaf.cascade_to(&dependent);
    // Dropping the intermediate reparents the leaf's latch link to the root;
    // the root's fire must still run the leaf's own latch fire (source and
    // cascade dependents).
    drop(middle);
    assert!(root.fire(CancelSource::Operator));
    assert_eq!(leaf.source(), Some(CancelSource::Parent));
    assert!(leaf.token().is_cancelled());
    assert_eq!(dependent.source(), Some(CancelSource::Parent));
    assert!(dependent.token().is_cancelled());
}

#[test]
fn a_descendant_created_after_an_intermediate_drop_still_fires() {
    let root = CancelLatch::new();
    let middle = root.child();
    let leaf = middle.child();
    drop(middle);
    let tip = leaf.child();
    let dependent = CancelLatch::new();
    tip.cascade_to(&dependent);
    drop(leaf);
    assert!(root.fire(CancelSource::Operator));
    assert_eq!(tip.source(), Some(CancelSource::Parent));
    assert!(tip.token().is_cancelled());
    assert_eq!(dependent.source(), Some(CancelSource::Parent));
    assert!(dependent.token().is_cancelled());
}

#[test]
fn a_mixed_child_and_cascade_cycle_fires_every_dependent() {
    // A child-to-root cascade fires the root while `a` is still draining;
    // the sibling's latch fire must still run through the drain
    // (first-fire-wins is the latch's own flag, never token state), so its
    // cascade dependent fires too.
    let root = CancelLatch::new();
    let a = root.child();
    let first = a.child();
    let second = a.child();
    first.cascade_to(&root);
    let dependent = CancelLatch::new();
    second.cascade_to(&dependent);
    assert!(a.fire(CancelSource::Operator));
    assert_eq!(first.source(), Some(CancelSource::Parent));
    assert_eq!(second.source(), Some(CancelSource::Parent));
    assert_eq!(dependent.source(), Some(CancelSource::Parent));
    assert!(dependent.token().is_cancelled());
    assert_eq!(root.source(), Some(CancelSource::Parent));
    assert!(root.token().is_cancelled());
}

#[test]
fn a_child_of_a_fired_parent_is_born_fired_with_parent() {
    let parent = CancelLatch::new();
    assert!(parent.fire(CancelSource::Operator));
    let child = parent.child();
    assert!(child.token().is_cancelled());
    assert_eq!(child.source(), Some(CancelSource::Parent));
    assert!(!child.fire(CancelSource::WallTime));
    assert_eq!(child.source(), Some(CancelSource::Parent));
}

#[test]
fn a_child_created_by_a_reentrant_wake_is_born_fired_and_cascades() {
    // A synchronous token waker can run `child()` while the parent's fire is
    // mid-traversal: the parent's fired flag is set but its token is not yet
    // cancelled. Birth state must come from the flag, never the token.
    use std::future::Future;
    use std::sync::Arc;
    use std::task::{Context, Poll, Wake, Waker};

    thread_local! {
        static OWNERS: std::cell::RefCell<Option<(CancelLatch, CancelLatch)>> =
            const { std::cell::RefCell::new(None) };
        static MADE: std::cell::RefCell<Option<CancelLatch>> =
            const { std::cell::RefCell::new(None) };
    }

    struct RegisterOnWake;
    impl Wake for RegisterOnWake {
        fn wake(self: Arc<Self>) {
            OWNERS.with(|owners| {
                let (root, dependent) = owners.borrow().clone().expect("owners set");
                let child = root.child();
                child.cascade_to(&dependent);
                MADE.with(|made| *made.borrow_mut() = Some(child));
            });
        }
    }

    let root = CancelLatch::new();
    let existing = root.child();
    let dependent = CancelLatch::new();
    OWNERS.with(|owners| *owners.borrow_mut() = Some((root.clone(), dependent.clone())));
    let waker = Waker::from(Arc::new(RegisterOnWake));
    let mut context = Context::from_waker(&waker);
    let mut waiter = std::pin::pin!(existing.cancelled());
    assert!(matches!(waiter.as_mut().poll(&mut context), Poll::Pending));

    assert!(root.fire(CancelSource::Operator));

    MADE.with(|made| {
        let child = made.borrow().clone().expect("the wake ran mid-fire");
        assert!(child.token().is_cancelled());
        assert_eq!(child.source(), Some(CancelSource::Parent));
        assert!(dependent.token().is_cancelled());
        assert_eq!(dependent.source(), Some(CancelSource::Parent));
        assert!(!child.fire(CancelSource::WallTime));
        assert_eq!(child.source(), Some(CancelSource::Parent));
    });
}

#[test]
fn a_reentrant_drop_mid_drain_fires_the_reparented_descendant() {
    // A synchronous token waker drops the sole owner of `middle` while the
    // root's fire is mid-traversal: `middle`'s Drop reparents `leaf` toward
    // the root's already-taken child list. The reparenting must observe the
    // root's fired flag and fire `leaf` (and its cascade dependent)
    // synchronously with Parent — the taken traversal can never revisit it.
    use std::future::Future;
    use std::sync::Arc;
    use std::task::{Context, Poll, Wake, Waker};

    thread_local! {
        static MIDDLE: std::cell::RefCell<Option<CancelLatch>> =
            const { std::cell::RefCell::new(None) };
    }

    struct DropOnWake;
    impl Wake for DropOnWake {
        fn wake(self: Arc<Self>) {
            let middle = MIDDLE.with(|slot| slot.borrow_mut().take());
            drop(middle);
        }
    }

    let root = CancelLatch::new();
    let first = root.child();
    let middle = root.child();
    let leaf = middle.child();
    let dependent = CancelLatch::new();
    leaf.cascade_to(&dependent);
    MIDDLE.with(|slot| *slot.borrow_mut() = Some(middle));
    let waker = Waker::from(Arc::new(DropOnWake));
    let mut context = Context::from_waker(&waker);
    let mut waiter = std::pin::pin!(first.cancelled());
    assert!(matches!(waiter.as_mut().poll(&mut context), Poll::Pending));

    assert!(root.fire(CancelSource::Operator));

    assert!(leaf.token().is_cancelled());
    assert_eq!(leaf.source(), Some(CancelSource::Parent));
    assert!(dependent.token().is_cancelled());
    assert_eq!(dependent.source(), Some(CancelSource::Parent));
    // The leaf fired through the reparenting: a later direct fire wins
    // nothing and the first source is kept.
    assert!(!leaf.fire(CancelSource::WallTime));
    assert_eq!(leaf.source(), Some(CancelSource::Parent));
}

#[test]
fn an_intermediate_dropped_after_the_parent_fire_fires_nothing_new() {
    // The fire already took and fired the whole subtree, so the later drop's
    // reparenting finds an empty child list and leaves every descendant's
    // first source alone.
    let root = CancelLatch::new();
    let middle = root.child();
    let leaf = middle.child();
    let dependent = CancelLatch::new();
    leaf.cascade_to(&dependent);
    assert!(root.fire(CancelSource::Operator));
    drop(middle);
    assert_eq!(leaf.source(), Some(CancelSource::Parent));
    assert!(leaf.token().is_cancelled());
    assert_eq!(dependent.source(), Some(CancelSource::Parent));
    assert!(!leaf.fire(CancelSource::WallTime));
    assert_eq!(leaf.source(), Some(CancelSource::Parent));
}

#[test]
fn a_born_fired_child_created_from_a_token_waker_never_relocks_the_ancestor() {
    // The mixed child/cascade cycle fires the root (through the cascade)
    // while `a` is still draining; `second`'s own latch fire then cancels its
    // token and runs the synchronous waker, whose `root.child()` observes the
    // fired flag and must produce a born-fired child without touching any
    // ancestor's token node. Latch tokens are standalone (module
    // documentation), so there is nothing to lock.
    use std::future::Future;
    use std::sync::Arc;
    use std::task::{Context, Poll, Wake, Waker};

    thread_local! {
        static ROOT: std::cell::RefCell<Option<CancelLatch>> =
            const { std::cell::RefCell::new(None) };
        static MADE: std::cell::RefCell<Option<CancelLatch>> =
            const { std::cell::RefCell::new(None) };
    }

    struct ChildOnWake;
    impl Wake for ChildOnWake {
        fn wake(self: Arc<Self>) {
            ROOT.with(|root| {
                let root = root.borrow().clone().expect("root set");
                let child = root.child();
                MADE.with(|made| *made.borrow_mut() = Some(child));
            });
        }
    }

    let root = CancelLatch::new();
    let a = root.child();
    let first = a.child();
    let second = a.child();
    first.cascade_to(&root);
    ROOT.with(|slot| *slot.borrow_mut() = Some(root.clone()));
    let waker = Waker::from(Arc::new(ChildOnWake));
    let mut context = Context::from_waker(&waker);
    let mut waiter = std::pin::pin!(second.cancelled());
    assert!(matches!(waiter.as_mut().poll(&mut context), Poll::Pending));

    assert!(a.fire(CancelSource::Operator));

    MADE.with(|made| {
        let child = made.borrow().clone().expect("the wake ran mid-fire");
        assert!(child.token().is_cancelled());
        assert_eq!(child.source(), Some(CancelSource::Parent));
        assert!(!child.fire(CancelSource::WallTime));
        assert_eq!(child.source(), Some(CancelSource::Parent));
    });
    assert_eq!(root.source(), Some(CancelSource::Parent));
    assert!(root.token().is_cancelled());
}

#[test]
fn a_waker_dropping_an_already_fired_sibling_mid_drain_completes() {
    // `middle` is created before `a`, so the cascade-fired root's drain
    // reaches it first; by the time `second`'s waker runs, `middle` has
    // already fired. Dropping its sole owner mid-drain must be unremarkable:
    // latch tokens are standalone, so the drop touches no token-tree parent
    // (module documentation).
    use std::future::Future;
    use std::sync::Arc;
    use std::task::{Context, Poll, Wake, Waker};

    thread_local! {
        static MIDDLE: std::cell::RefCell<Option<CancelLatch>> =
            const { std::cell::RefCell::new(None) };
        static DROPPED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    struct DropOnWake;
    impl Wake for DropOnWake {
        fn wake(self: Arc<Self>) {
            let middle = MIDDLE.with(|slot| slot.borrow_mut().take());
            drop(middle);
            DROPPED.with(|dropped| dropped.set(true));
        }
    }

    let root = CancelLatch::new();
    let middle = root.child();
    let leaf = middle.child();
    let dependent = CancelLatch::new();
    leaf.cascade_to(&dependent);
    let a = root.child();
    let first = a.child();
    let second = a.child();
    first.cascade_to(&root);
    MIDDLE.with(|slot| *slot.borrow_mut() = Some(middle));
    let waker = Waker::from(Arc::new(DropOnWake));
    let mut context = Context::from_waker(&waker);
    let mut waiter = std::pin::pin!(second.cancelled());
    assert!(matches!(waiter.as_mut().poll(&mut context), Poll::Pending));

    assert!(a.fire(CancelSource::Operator));

    assert!(DROPPED.with(std::cell::Cell::get));
    assert_eq!(second.source(), Some(CancelSource::Parent));
    assert_eq!(leaf.source(), Some(CancelSource::Parent));
    assert!(dependent.token().is_cancelled());
    assert_eq!(dependent.source(), Some(CancelSource::Parent));
    assert_eq!(root.source(), Some(CancelSource::Parent));
}

#[test]
fn a_child_created_on_a_mid_drain_parent_from_a_grandchild_wake_is_born_fired() {
    // The cascade fires the root while `a` is mid-drain, and the root's
    // re-entered fire returns early on the already-fired `a`. When the drain
    // reaches `leaf`, the waker calls `second.child()`; `second`'s fired flag
    // was set at fire entry, so the child is born fired with Parent and no
    // token-tree ancestor is touched.
    use std::future::Future;
    use std::sync::Arc;
    use std::task::{Context, Poll, Wake, Waker};

    thread_local! {
        static SECOND: std::cell::RefCell<Option<CancelLatch>> =
            const { std::cell::RefCell::new(None) };
        static MADE: std::cell::RefCell<Option<CancelLatch>> =
            const { std::cell::RefCell::new(None) };
    }

    struct ChildOnWake;
    impl Wake for ChildOnWake {
        fn wake(self: Arc<Self>) {
            SECOND.with(|second| {
                let second = second.borrow().clone().expect("second set");
                let child = second.child();
                MADE.with(|made| *made.borrow_mut() = Some(child));
            });
        }
    }

    let root = CancelLatch::new();
    let a = root.child();
    let first = a.child();
    let second = a.child();
    let leaf = second.child();
    first.cascade_to(&root);
    SECOND.with(|slot| *slot.borrow_mut() = Some(second.clone()));
    let waker = Waker::from(Arc::new(ChildOnWake));
    let mut context = Context::from_waker(&waker);
    let mut waiter = std::pin::pin!(leaf.cancelled());
    assert!(matches!(waiter.as_mut().poll(&mut context), Poll::Pending));

    assert!(a.fire(CancelSource::Operator));

    MADE.with(|made| {
        let child = made.borrow().clone().expect("the wake ran mid-fire");
        assert!(child.token().is_cancelled());
        assert_eq!(child.source(), Some(CancelSource::Parent));
        assert!(!child.fire(CancelSource::WallTime));
        assert_eq!(child.source(), Some(CancelSource::Parent));
    });
    assert_eq!(second.source(), Some(CancelSource::Parent));
    assert_eq!(leaf.source(), Some(CancelSource::Parent));
    assert_eq!(root.source(), Some(CancelSource::Parent));
}

#[test]
fn cancel_on_drop_fires_on_drop() {
    let latch = CancelLatch::new();
    let token = latch.token().clone();
    {
        let _guard = CancelOnDrop::new(latch.clone(), CancelSource::PhaseEnd);
        assert!(!token.is_cancelled());
    }
    assert!(token.is_cancelled());
    assert_eq!(latch.source(), Some(CancelSource::PhaseEnd));
}

#[tokio::test]
async fn cancelled_awaits_the_fire() {
    // The latch is worker-local (Rc), so the waiter runs on a LocalSet.
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let latch = CancelLatch::new();
            let waiter = latch.clone();
            let handle = tokio::task::spawn_local(async move {
                waiter.cancelled().await;
                waiter.source()
            });
            tokio::task::yield_now().await;
            assert!(latch.fire(CancelSource::Operator));
            assert_eq!(handle.await.unwrap(), Some(CancelSource::Operator));
        })
        .await;
}
