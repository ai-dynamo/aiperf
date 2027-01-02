// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Registry-key identity for every open, dynamically extensible registry.
//!
//! Datasets, samplers, transports, workloads, exporters, and actuators are all
//! registered under a case/hyphen-insensitive name. This crate owns the one
//! normalized key type they share ([`registry_id`]) and the typed
//! canonical-option validation vocabulary built on it ([`registry_option`]).
//! [`register`] holds the one registration form every `linkme` slice uses,
//! and [`descriptor`] the build-independent plugin descriptors planning
//! resolves against.

pub mod declaration_origin;
pub mod descriptor;
pub mod register;
pub mod registry_id;
pub mod registry_option;

/// Endpoint identifier: a normalized registry ID used for endpoint binding.
pub type EndpointId = registry_id::RegistryId;
