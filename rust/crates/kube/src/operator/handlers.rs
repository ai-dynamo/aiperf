// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Client-bound domain handlers for the in-cluster AIPerf operator.
//!
//! This crate is the port of the Python AIPerf operator's `handlers/` — the half of the
//! Python `kopf` operator that talks to the apiserver, the controller, and the
//! results volume. The pure, I/O-free half lives in the [`reconcile`] module; the
//! reconcile machinery (registry, timers, finalizers, patch objects, retry
//! state, events, namespace claim) lives in `operator::engine`.
//!
//! The split is deliberate: [`reconcile`] is deterministic and testable
//! without a cluster, the rest of this crate is not. Every decision this crate makes about
//! *what* to write is delegated to [`reconcile`]; this crate decides only
//! *when* and *where* to write it.
//!
//! # Contracts
//!
//! Condition types, reasons, messages, Kubernetes event reasons and messages,
//! terminal `status.error` strings, annotation and label keys, object names,
//! JSON-patch op lists, and on-disk marker bytes are all user- and wire-visible.
//! They reproduce the Python AIPerf operator's spelling exactly.
//!
//! # Clock discipline
//!
//! Every timestamp routes through [`crate::operator::engine::clock::EngineClock`].
//! Nothing here calls `tokio::time`, `SystemTime::now`, or `Instant::now`. The
//! engine runs handlers on a single-threaded `tokio::task::LocalSet`, so
//! handlers must tolerate cooperative interleaving across objects exactly as
//! they would under kopf's single asyncio loop.

// The shared kube HTTP fake. Declared once here because a `#[path]` module
// loaded from two places in the same target is two distinct modules, and
// clippy's `duplicate_mod` is right to say so.
#[cfg(test)]
#[allow(dead_code)] // The shared support also serves suites not compiled here.
#[path = "../../tests/operator_handlers/support/fake_kube.rs"]
mod fake_kube;

// The shared child-process isolation helper, for the same reason as
// `fake_kube`: `eval` and `startup` both need it, and a `#[path]` module
// declared twice in one target would be two distinct modules.
#[cfg(test)]
pub(crate) use aiperf_test_support::isolation;

pub mod bootstrap;
pub mod cleanup;
pub mod completion;
pub mod completion_fetch;
pub mod context;
pub mod create;
pub mod eval;
pub mod identity;
pub mod jobset_terminal;
pub mod kube_ops;
pub mod lifecycle;
pub mod monitor;
pub mod observation;
pub mod pod_restarts;
pub mod preflight;
pub mod private_sweep_child;
pub mod reconcile;
pub mod registration;
pub mod run;
pub mod startup;
pub mod sweep;
pub(crate) mod terminal_condition;

pub use context::HandlerContext;
