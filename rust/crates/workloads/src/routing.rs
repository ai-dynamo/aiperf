// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Low-level credit-routing state containers.
//!
//! This crate is the dependency-light foundation for centralized/distributed
//! worker routing: stable identities, wire-safe credit reservation/lifecycle
//! DTOs, and a synchronous, single-threaded, coordinator-owned state machine
//! ([`state::RouterState`]) covering worker registration/dispatchability,
//! heartbeat state, min-load buckets, active-credit sets, sticky root/alias
//! bindings with FORK refcounts, cancellation state, a deferred
//! `no_request` queue, and worker-loss reclamation.
//!
//! [`state::RouterState`] implements only the *mechanics* (insert, look up,
//! move between buckets, remove). [`transitions`] is the Python-parity
//! transition-policy layer built on top of it: routing key computation,
//! sticky-first selection, least-loaded tie-breaking, sticky create/
//! rebind/evict timing, FORK refcount registration/release, settlement, the
//! deferred `no_request` return shape, and worker ready/loss/cancellation
//! transitions.
//!
//! Three consumers use it: `aiperf_engine::runtime` (the local centralized
//! executor's `CentralizedRouterAdapter`), `crate::graph` (whole-trace
//! placement's `TraceRouter`), and `aiperf_engine::distributed` (the
//! controller's credit lane). This crate depends on neither engine module.
//!
//! Every mutation on [`state::RouterState`] is synchronous `&mut self`.
//! There is no `Arc<Mutex<_>>`, no atomic used for routing state, and no
//! cross-thread lock anywhere in this crate; the caller is responsible for
//! single-threading calls into it from one coordinator loop.
//!
//! [`registry::WorkerRegistry`] sits beside those as a small shared helper
//! rather than a fourth layer: the two thread-per-core consumers both drive
//! the router from a dense `0..count` worker-index range, and both need the
//! same index <-> [`ids::WorkerId`] translation (including the zero-padded
//! naming that keeps lexicographic identity order agreeing with numeric index
//! order for the final tie-break).
//!
//! `parity` sits beside it for the same reason: the two thread-per-core
//! consumers each wrap this crate's selection policy independently, so the
//! canonical script they are both pinned to — and this crate's own answer to
//! it — belong to the crate that owns the policy, not to either consumer.
//!
//! There is deliberately no root re-export block: every consumer imports
//! from the owning module (`ids`, `registry`, `state`, `transitions`,
//! `events`, `error`, and — under `test-support` — `parity`), so there is
//! exactly one path to each item.

pub mod error;
pub mod events;
pub mod ids;
/// The shared cross-consumer routing-parity conformance fixture. Gated
/// rather than a plain public module: it exists to let a downstream
/// adapter's own test prove it agrees with this crate's policy, not for
/// production consumption, so it stays out of the crate's real public
/// surface unless a dev-dependency opts in (the same shape as
/// `aiperf-engine`'s own `test-util` feature).
#[cfg(any(test, feature = "test-util"))]
pub mod parity;
pub mod registry;
pub mod state;
pub mod transitions;
