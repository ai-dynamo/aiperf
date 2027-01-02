// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Docker preflight over the injectable provider boundary owned by
//! `crate::execution`: plan/capability admission, Compose configuration
//! policy, and NativeGraph adapter authorization.

#[cfg(test)]
mod compose_lease_tests;
mod preflight;

use super::*;
use crate::model::wire::package::NativeGraphProfile;
use crate::source::import::HarborTaskPackage;
use std::path::Path;

pub use self::preflight::{
    ComposePreflightRequest, preflight_compose_configuration,
    resolve_native_graph_adapter_authorization,
};
