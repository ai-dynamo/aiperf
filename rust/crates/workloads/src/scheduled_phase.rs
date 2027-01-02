// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Transport-neutral scheduled-phase policy and contracts.
//!
//! This owner includes authored-phase lowering, adaptive policy, prepared plans,
//! sidecars, scheduled execution and injected native-report finalization.
//! Concrete native transport, capture, results accumulation and live publication
//! remain with their owning backends and enter through explicit traits/factories.

pub mod adaptive;
pub mod controller;
pub mod measurement;
pub mod policy;
pub mod resources;
pub mod runtime;

pub use controller::{NoopScheduledPhaseController, RampScheduledPhaseController};
pub use policy::ScheduledPhasePolicy;
pub use resources::{NoopScheduledPhaseResources, ScheduledPhaseResources, SlotPoolPhaseResources};
