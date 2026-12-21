// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Reconcile machinery for the in-cluster AIPerf operator.
//!
//! This module reproduces the kopf framework's *observable* behavior: what an
//! observer of the cluster can see. Kopf's internals
//! are not a contract; its effects are. The effects reproduced here:
//!
//! * **Informers** ([`watch`]) over the AIPerf custom resources, Pods, and
//!   JobSets: paginated listing, resource-version recovery (re-list on
//!   `410 Gone`), bounded reconnect backoff, and explicit shutdown, built on
//!   `kube::runtime::watcher`.
//! * **Handler registry** ([`registry`], [`handler`]): create / update /
//!   field / delete / resume / event / timer registrations with kopf's
//!   matching rules (`when=` callbacks, label/annotation filters, field
//!   old/new value filters, field-change detection, per-cause id dedup).
//! * **Finalizers** ([`reconcile`]): installed before the first handling
//!   cycle and released only after delete handlers finish, in kopf's order.
//! * **Patch objects and diff-base persistence** ([`patch`], [`essence`]):
//!   the merge-patch overlay handlers write into, split body/status
//!   application, resourceVersion-guarded JSON-patch transforms, and the
//!   `kopf.zalando.org/last-handled-configuration` annotation (ignoring
//!   `spec.inlineRecords`).
//! * **Sub-handler retry state** ([`progress`]): per-handler records under
//!   `kopf.zalando.org/<handler-id>` annotations (read back from
//!   `status.kopf.progress` for kopf-written state), with kopf's exact
//!   temporary-vs-permanent outcome and delay semantics.
//! * **Timers** ([`timers`]): `interval` / `initial_delay` / `idle`
//!   semantics as a per-object daemon loop.
//! * **Namespace claim** ([`namespace_claim`]): the
//!   `coordination.k8s.io/v1` Lease acquire/renew/release algorithm with the
//!   conditional merge-patch renewal and fail-closed rejection handling.
//! * **Event emission** ([`events`]): core/v1 `Event` posting with kopf's
//!   exact event body shape, message truncation, and retry backoffs.
//!
//! All timing routes through the injected [`aiperf_core::clock::Clock`] so
//! tests drive a simulated clock; nothing here calls `tokio::time`
//! directly. The engine is deliberately single-threaded (a
//! `tokio::task::LocalSet`), matching kopf's single asyncio loop: handlers
//! must tolerate concurrent invocation across objects (cooperative
//! interleaving), exactly as under kopf.
//!
//! Domain handlers (job create/monitor/completion, sweep, eval) live in
//! [`crate::operator::handlers`] and plug into [`registry::HandlerRegistry`];
//! this module provides only the machinery and the registry they register into.

pub mod cancellation;
pub mod client;
pub mod clock;
pub mod error;
pub mod essence;
pub mod events;
pub mod fetch_client;
pub mod handler;
pub mod json_paths;
pub mod namespace_claim;
pub mod namespace_pattern;
pub mod native_binary;
pub mod native_role;
pub mod patch;
pub mod progress;
pub mod reconcile;
pub mod registry;
pub mod retry;
pub mod runtime;
pub mod timefmt;
pub mod timers;
pub mod watch;
