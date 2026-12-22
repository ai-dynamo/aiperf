// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Stable lowest owner of eval vocabulary and persisted documents.
//!
//! The package is the one stable model-tier owner of the eval vocabulary: [`core`] holds immutable evaluation identities, scores,
//! trials and the Harbor result format; [`wire`] holds the eval wire values and
//! persisted documents shared by observers and deployment contracts;
//! [`provider`] holds provider capability and model-endpoint authority
//! contracts; [`report`] holds the path-free public outcome and suite-report
//! contracts; and [`observe`] holds the versioned read-only observation
//! contract. Each module keeps the documentation of the package it came from.

pub mod core;
pub mod observe;
pub mod provider;
pub mod report;
pub mod wire;
