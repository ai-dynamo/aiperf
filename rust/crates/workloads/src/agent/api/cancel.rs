// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Owned cancellation latches over [`tokio_util::sync::CancellationToken`].
//!
//! A [`CancelLatch`] is the only owner side of an agent cancellation scope.
//! The request plane receives only [`CancelLatch::token()`] and never sees a
//! source; the agent runner reads the source from its own latches after
//! settlement.
//!
//! Latch tokens are never token-tree children: every latch token is
//! standalone, and all downward propagation runs through the latch layer's
//! own registration lists. The latch layer is the complete propagation path,
//! so a latch's token is cancelled only by its own `fire`, and no latch
//! operation reachable from a synchronous token waker (child creation, latch
//! drop) can touch an ancestor's token node — there are no token-tree
//! ancestors to touch. Callers may still build `child_token()` subtrees
//! below a latch's token; the latch's fire propagates into them while the
//! latch is alive. A latch dropped without firing orphans such
//! caller-created subtrees (their root node is gone), so owners hold their
//! latches for the scope's lifetime.
//!
//! Propagation mechanics (shared by every method below): `fire` is
//! first-fire-wins on an explicit flag and synchronously fires live
//! descendant latches, then cancels the token, then fires cascade
//! dependents, all with no task spawned. Registrations never extend a
//! latch's lifetime: children and dependents are held weakly, pruned on the
//! next registration or fire, and drained on fire, so a fired or closed
//! session's entries never retain a latch state, and even a cascade cycle is
//! reclaimed once its owners drop. A dropped latch reparents its live
//! children to its own parent, so dropping an intermediate latch never
//! severs propagation to a live descendant, whatever the creation order;
//! when that parent has already fired (including mid-drain, its stored child
//! list already taken), the reparented children fire synchronously with
//! [`CancelSource::Parent`] instead of joining a list no traversal will
//! drain again. A child created from an already-fired ancestor is born fired
//! with [`CancelSource::Parent`] — its fresh token cancelled at birth so
//! token and latch agree — and never fires again.

use std::cell::{Cell, RefCell};
use std::rc::{Rc, Weak};

use aiperf_core::model::agent::cancel::CancelSource;
use smallvec::SmallVec;
use tokio_util::sync::CancellationToken;

#[derive(Debug)]
struct LatchState {
    token: CancellationToken,
    source: Cell<Option<CancelSource>>,
    fired: Cell<bool>,
    parent: RefCell<Option<Weak<LatchState>>>,
    dependents: RefCell<SmallVec<[Weak<LatchState>; 1]>>,
    children: RefCell<SmallVec<[Weak<LatchState>; 1]>>,
}

impl Drop for LatchState {
    fn drop(&mut self) {
        // Take the child list up front (via `get_mut`, so no `RefCell`
        // borrow is held): a fired parent fires the reparented children
        // synchronously below, and those fires may re-enter `Drop` on other
        // latches.
        let children = std::mem::take(self.children.get_mut());
        let Some(parent) = self.parent.borrow().as_ref().and_then(Weak::upgrade) else {
            return;
        };
        // Consult the parent's fired FLAG (never its token state). When the
        // parent has fired — including mid-drain, where its stored child list
        // was already taken and will never be traversed again — the
        // reparented children participate in that fire now instead of
        // joining a list no traversal will drain.
        if parent.fired.get() {
            for child in children {
                if let Some(state) = child.upgrade() {
                    CancelLatch(state).fire(CancelSource::Parent);
                }
            }
            return;
        }
        let mut siblings = parent.children.borrow_mut();
        siblings.retain(|weak| weak.strong_count() > 0);
        for child in children {
            if let Some(state) = child.upgrade() {
                *state.parent.borrow_mut() = Some(Rc::downgrade(&parent));
                siblings.push(child);
            }
        }
    }
}

/// Owner side of one cancellation scope; worker-local (`Rc`-backed, not
/// `Send`). See the module documentation for the propagation mechanics.
#[derive(Debug, Clone)]
pub struct CancelLatch(Rc<LatchState>);

impl CancelLatch {
    /// A fresh, unfired latch.
    pub fn new() -> Self {
        Self(Rc::new(LatchState {
            token: CancellationToken::new(),
            source: Cell::new(None),
            fired: Cell::new(false),
            parent: RefCell::new(None),
            dependents: RefCell::new(SmallVec::new()),
            children: RefCell::new(SmallVec::new()),
        }))
    }

    /// Fire the latch with `source`.
    ///
    /// Returns `true` iff this is the first fire from any route (direct, an
    /// ancestor's fire, or a cascade); a later `fire` keeps the earlier
    /// source and returns `false`. Cycles between two latches terminate
    /// because the re-entered `fire` observes the already-fired flag.
    pub fn fire(&self, source: CancelSource) -> bool {
        if self.0.fired.replace(true) {
            return false;
        }
        self.0.source.set(Some(source));
        let children = std::mem::take(&mut *self.0.children.borrow_mut());
        for child in children {
            if let Some(state) = child.upgrade() {
                Self(state).fire(CancelSource::Parent);
            }
        }
        self.0.token.cancel();
        let dependents = std::mem::take(&mut *self.0.dependents.borrow_mut());
        for dependent in dependents {
            if let Some(state) = dependent.upgrade() {
                Self(state).fire(CancelSource::Parent);
            }
        }
        true
    }

    /// The source of the first fire, or [`CancelSource::Parent`] when the
    /// token was cancelled without one. The latch layer never cancels a token
    /// without firing its latch first, so the fallback is reachable only when
    /// a caller cancelled the token directly, violating the token contract;
    /// `None` while unfired.
    pub fn source(&self) -> Option<CancelSource> {
        self.0
            .source
            .get()
            .or_else(|| self.0.token.is_cancelled().then_some(CancelSource::Parent))
    }

    /// The token handed to the request plane.
    ///
    /// It is cancelled exactly when the latch fires. Callers receive only the
    /// token; they never see a source and must not cancel it themselves.
    /// Callers may build `child_token()` subtrees below it — the latch's fire
    /// propagates into them while the latch is alive (the module
    /// documentation covers the dropped-unfired orphan edge).
    pub fn token(&self) -> &CancellationToken {
        &self.0.token
    }

    /// A child latch. Firing any ancestor fires every live descendant with
    /// [`CancelSource::Parent`]; a child's fire never propagates up.
    ///
    /// The parent's fired flag decides birth state: a child of an
    /// already-fired ancestor is born fired with [`CancelSource::Parent`]
    /// (its token cancelled at birth) and is never registered or fired
    /// again. The child's token is standalone like every latch token — see
    /// the module documentation.
    pub fn child(&self) -> CancelLatch {
        // `fire` sets the flag at entry, before any token cancellation, and
        // latches are worker-local (`Rc`): a waker re-entering `child()`
        // during an ancestor's fire runs on the same thread, so this read is
        // ordered after the set by program order.
        let is_born_fired = self.0.fired.get();
        let token = CancellationToken::new();
        if is_born_fired {
            token.cancel();
        }
        let child = Rc::new(LatchState {
            token,
            source: Cell::new(is_born_fired.then_some(CancelSource::Parent)),
            fired: Cell::new(is_born_fired),
            parent: RefCell::new(Some(Rc::downgrade(&self.0))),
            dependents: RefCell::new(SmallVec::new()),
            children: RefCell::new(SmallVec::new()),
        });
        if !is_born_fired {
            let mut children = self.0.children.borrow_mut();
            children.retain(|weak| weak.strong_count() > 0);
            children.push(Rc::downgrade(&child));
        }
        Self(child)
    }

    /// Register `dependent` so that firing this latch also fires it with
    /// [`CancelSource::Parent`], synchronously, inside `fire`.
    ///
    /// Unlike [`Self::child`], a cascade is not lineage: the dependent is not
    /// the latch's descendant and never propagates further up. Registration
    /// is session-scoped only (a session's `abort` cascades to its `stop`
    /// under `aiperf profile`). If this latch has already fired, the
    /// dependent is fired immediately.
    pub fn cascade_to(&self, dependent: &CancelLatch) {
        if self.0.fired.get() {
            dependent.fire(CancelSource::Parent);
            return;
        }
        let mut dependents = self.0.dependents.borrow_mut();
        dependents.retain(|weak| weak.strong_count() > 0);
        dependents.push(Rc::downgrade(&dependent.0));
    }

    /// Resolve when the latch has fired.
    pub async fn cancelled(&self) {
        self.0.token.cancelled().await;
    }
}

impl Default for CancelLatch {
    fn default() -> Self {
        Self::new()
    }
}

/// Fires its latch with `source` when dropped.
///
/// This is how a phase-stop owner expresses "dropping the workload future is
/// the stop": the phase drops the future, the guard's `Drop` fires the latch.
#[derive(Debug)]
pub struct CancelOnDrop {
    latch: CancelLatch,
    source: CancelSource,
}

impl CancelOnDrop {
    /// Arm a guard that fires `latch` with `source` on drop.
    pub fn new(latch: CancelLatch, source: CancelSource) -> Self {
        Self { latch, source }
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.latch.fire(self.source);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fired_cascade_cycle_reclaims_both_latches() {
        let a = CancelLatch::new();
        let b = CancelLatch::new();
        a.cascade_to(&b);
        b.cascade_to(&a);
        let a_weak = Rc::downgrade(&a.0);
        let b_weak = Rc::downgrade(&b.0);
        assert!(a.fire(CancelSource::Operator));
        assert_eq!(b.source(), Some(CancelSource::Parent));
        drop(a);
        drop(b);
        assert!(a_weak.upgrade().is_none());
        assert!(b_weak.upgrade().is_none());
    }

    #[test]
    fn an_unfired_cascade_cycle_reclaims_both_latches() {
        let a = CancelLatch::new();
        let b = CancelLatch::new();
        a.cascade_to(&b);
        b.cascade_to(&a);
        let a_weak = Rc::downgrade(&a.0);
        let b_weak = Rc::downgrade(&b.0);
        drop(a);
        drop(b);
        assert!(a_weak.upgrade().is_none());
        assert!(b_weak.upgrade().is_none());
    }

    #[test]
    fn a_dropped_child_is_pruned_from_the_parent() {
        let parent = CancelLatch::new();
        let child = parent.child();
        let child_weak = Rc::downgrade(&child.0);
        drop(child);
        assert!(child_weak.upgrade().is_none());
        let _live = parent.child();
        assert_eq!(parent.0.children.borrow().len(), 1);
    }

    #[test]
    fn a_dropped_chain_reclaims_every_latch() {
        let root = CancelLatch::new();
        let middle = root.child();
        let leaf = middle.child();
        let root_weak = Rc::downgrade(&root.0);
        let middle_weak = Rc::downgrade(&middle.0);
        let leaf_weak = Rc::downgrade(&leaf.0);
        drop(leaf);
        drop(middle);
        drop(root);
        assert!(root_weak.upgrade().is_none());
        assert!(middle_weak.upgrade().is_none());
        assert!(leaf_weak.upgrade().is_none());
    }

    #[test]
    fn a_dropped_intermediate_reparents_live_children() {
        let root = CancelLatch::new();
        let middle = root.child();
        let leaf = middle.child();
        drop(middle);
        // The leaf moved to the root's child list at the drop.
        assert_eq!(root.0.children.borrow().len(), 1);
        let live = root.0.children.borrow()[0].upgrade();
        assert!(live.is_some_and(|state| Rc::ptr_eq(&state, &leaf.0)));
    }
}
