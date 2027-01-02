// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native Hugging Face dataset acquisition integration coverage.

#[path = "integration/offline_identity.rs"]
mod offline_identity;

#[path = "integration/hub_revalidation.rs"]
mod hub_revalidation;

#[path = "integration/revision_shards.rs"]
mod revision_shards;

#[path = "integration/revision_streaming.rs"]
mod revision_streaming;

#[path = "integration/synthetic_calibration.rs"]
mod synthetic_calibration;

#[path = "support/hf_cache.rs"]
mod hf_cache;
