// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Stable, deterministic identity and time types.
//!
//! Every identity here derives `Ord`/`PartialOrd` from its payload (not from
//! insertion order, pointer identity, or a random generator), so any
//! collection keyed or sorted by these types produces a stable, reproducible
//! iteration order across runs. The crate never calls a system clock: callers
//! inject [`Tick`] values from whatever monotonic source they own (wall
//! clock, simulated clock, or a wire-provided timestamp).
//!
//! # Identities are shared strings, not owned ones
//!
//! [`WorkerId`] and [`CorrelationId`] wrap [`Arc<str>`]. Cloning one is a
//! refcount increment, never a heap allocation or a byte copy. That is
//! load-bearing rather than cosmetic: the router's warm path clones an
//! identity several times per decision (the routing key, the sticky-hit
//! lookup result, the selected worker, the correlation stamped into a
//! [`crate::routing::events::CreditReservation`], the worker reported back in
//! [`crate::routing::transitions::RouteOutcome`]), and with a `String` payload each of
//! those was a separate `malloc`. Constructing one from a `&str` or `String`
//! still allocates exactly once, at the boundary where the bytes enter the
//! router; every clone after that is free.

use std::sync::Arc;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Declare a shared-string identity newtype over [`Arc<str>`].
///
/// Hand-rolls `Serialize`/`Deserialize` rather than deriving them because
/// `serde`'s `Arc` support sits behind its `rc` feature, which this workspace
/// does not enable. The wire form is a plain string either way: these ids
/// cross the distributed credit lane, so the serialized shape is an external
/// contract.
macro_rules! shared_string_id {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
        pub struct $name(Arc<str>);

        impl $name {
            /// Borrow the identity as a string slice.
            pub fn as_str(&self) -> &str {
                &self.0
            }

            /// Borrow the identity as its shared handle, for a caller that
            /// wants to hold the same allocation without going through
            /// `Arc<str>` reconstruction.
            pub fn as_shared(&self) -> &Arc<str> {
                &self.0
            }
        }

        impl Default for $name {
            fn default() -> Self {
                Self(Arc::from(""))
            }
        }

        impl From<&str> for $name {
            fn from(value: &str) -> Self {
                Self(Arc::from(value))
            }
        }

        impl From<String> for $name {
            fn from(value: String) -> Self {
                Self(Arc::from(value))
            }
        }

        impl From<Arc<str>> for $name {
            fn from(value: Arc<str>) -> Self {
                Self(value)
            }
        }

        impl From<$name> for Arc<str> {
            fn from(value: $name) -> Self {
                value.0
            }
        }

        impl AsRef<str> for $name {
            fn as_ref(&self) -> &str {
                &self.0
            }
        }

        impl std::fmt::Display for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(&self.0)
            }
        }

        impl Serialize for $name {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                serializer.serialize_str(&self.0)
            }
        }

        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                let raw = String::deserialize(deserializer)?;
                Ok(Self(Arc::from(raw)))
            }
        }
    };
}

shared_string_id! {
    /// Stable worker identity used by routing and lifecycle messages.
    ///
    /// Ordering is lexicographic over the wrapped string content (`Arc`'s
    /// `Ord` forwards to its pointee, so this is byte ordering over the id,
    /// not pointer ordering), which every deterministic ordering in this
    /// crate depends on: the worker slot vector in
    /// [`crate::routing::state::RouterState`] is kept sorted by it, and
    /// `select_least_loaded`'s final tie-break is "lowest `WorkerId` wins".
    WorkerId
}

shared_string_id! {
    /// A session/DAG-node correlation id: the routing key for sticky affinity.
    CorrelationId
}

/// A caller-assigned, per-credit sequence identity.
///
/// The router never generates these; the coordinator (later tasks) owns
/// allocation so ids stay stable across dispatch/return/duplicate-return
/// replays and across the wire for distributed execution.
#[derive(
    Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize,
)]
pub struct CreditId(pub u64);

impl From<u64> for CreditId {
    fn from(value: u64) -> Self {
        Self(value)
    }
}

/// An injected monotonic timestamp.
///
/// This crate never reads a system clock; every mutation that needs "now"
/// takes a `Tick` from the caller so behavior stays deterministic under a
/// simulated clock and reproducible in unit tests.
///
/// # A `Tick` is an opaque ordinal, not a duration
///
/// Almost every use of a tick in this crate is **ordering only** — most
/// notably `last_sent_at`, tie-break priority 3, which is merely compared
/// between workers. A caller is therefore free to mint ticks from a plain
/// monotonic counter, and two of the three consumers in this repository do:
/// `crate::scheduling::centralized_router::CentralizedRouterAdapter` and
/// `crate::graph::trace_router::TraceRouter` both feed a bare sequence
/// (1, 2, 3, …), while `aiperf_engine::distributed`'s `ControllerCreditRouter` feeds
/// real nanoseconds from its injected `Clock`. All three are valid; the unit
/// is the caller's business.
///
/// **Except for the staleness APIs.**
/// [`RouterState::stale_workers`](crate::routing::state::RouterState::stale_workers),
/// [`RouterState::begin_stale_sweep`](crate::routing::state::RouterState::begin_stale_sweep),
/// [`RouterState::request_cancellation`](crate::routing::state::RouterState::request_cancellation),
/// and [`sweep_stale_workers`](crate::routing::transitions::sweep_stale_workers) (which
/// wraps the first) are the four functions in the crate that treat a
/// *difference between* two ticks as an elapsed quantity, comparing it
/// against a caller-supplied threshold. A
/// caller of those three staleness functions must supply ticks whose
/// differences are meaningful as elapsed time — i.e. a real clock-backed tick.
/// Passing an ordinal counter
/// compares "events since start" against a time threshold and evicts live
/// workers (or never evicts dead ones) with no error anywhere. The local and
/// graph adapters' counter-based ticks must never reach those three functions;
/// any local heartbeat-eviction path must move its consumer onto a
/// clock-backed tick first.
#[derive(
    Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize,
)]
pub struct Tick(pub u64);

impl From<u64> for Tick {
    fn from(value: u64) -> Self {
        Self(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `Ord` must compare the id bytes, not the `Arc` pointers. Two ids with
    /// the same content but separate allocations must compare equal, and
    /// ordering must be lexicographic regardless of allocation addresses --
    /// `RouterState`'s sorted slot vector and `select_least_loaded`'s final
    /// "lowest `WorkerId` wins" tie-break both rest on this.
    #[test]
    fn worker_id_ordering_follows_content_not_pointer_identity() {
        let a = WorkerId::from("worker-a");
        let b = WorkerId::from("worker-b");
        // Separately allocated, so any pointer-based comparison would be
        // free to order these two either way.
        let a_again = WorkerId::from(String::from("worker-a"));
        assert!(!Arc::ptr_eq(a.as_shared(), a_again.as_shared()));

        assert_eq!(a, a_again);
        assert_eq!(a.cmp(&a_again), std::cmp::Ordering::Equal);
        assert!(a < b);

        let mut ids = vec![b.clone(), a_again.clone(), a.clone()];
        ids.sort();
        assert_eq!(ids, vec![a.clone(), a_again, b]);

        // Equal content must also hash equally, so hash containers keyed by
        // an id do not depend on which clone the caller happens to hold.
        let mut set = std::collections::HashSet::new();
        set.insert(a);
        assert!(set.contains(&WorkerId::from("worker-a")));
    }

    /// Cloning an identity shares one allocation rather than copying bytes.
    /// This is what keeps identity handling off the routing path's cost
    /// ledger entirely — the warm path's remaining allocation is the
    /// load-bucket transition, not any of the several id clones a route
    /// performs. Asserting the refcount makes that explicit rather than
    /// leaving it implied by the allocation probe's total.
    #[test]
    fn cloning_an_identity_shares_one_allocation() {
        let original = CorrelationId::from("session-root");
        assert_eq!(Arc::strong_count(original.as_shared()), 1);

        let clones: Vec<CorrelationId> = (0..8).map(|_| original.clone()).collect();
        assert_eq!(Arc::strong_count(original.as_shared()), 9);
        for clone in &clones {
            assert!(Arc::ptr_eq(clone.as_shared(), original.as_shared()));
        }

        drop(clones);
        assert_eq!(Arc::strong_count(original.as_shared()), 1);
    }

    /// The wire form is a plain string: these ids cross the distributed
    /// credit lane, so the serialized shape is an external contract.
    #[test]
    fn identities_serialize_as_plain_strings_and_round_trip() {
        let worker = WorkerId::from("worker-7");
        let correlation = CorrelationId::from("session-42");

        assert_eq!(serde_json::to_string(&worker).unwrap(), "\"worker-7\"");
        assert_eq!(
            serde_json::to_string(&correlation).unwrap(),
            "\"session-42\""
        );

        assert_eq!(
            serde_json::from_str::<WorkerId>("\"worker-7\"").unwrap(),
            worker
        );
        assert_eq!(
            serde_json::from_str::<CorrelationId>("\"session-42\"").unwrap(),
            correlation
        );
    }

    #[test]
    fn string_conversions_and_display_are_preserved() {
        assert_eq!(WorkerId::from("w").as_str(), "w");
        assert_eq!(WorkerId::from(String::from("w")).as_str(), "w");
        assert_eq!(WorkerId::from(Arc::<str>::from("w")).as_str(), "w");
        assert_eq!(WorkerId::from("w").to_string(), "w");
        assert_eq!(WorkerId::default().as_str(), "");
        assert_eq!(CorrelationId::default().as_str(), "");

        let shared: Arc<str> = CorrelationId::from("c").into();
        assert_eq!(&*shared, "c");
    }
}
