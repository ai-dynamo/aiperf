// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Real-binary dry-run product tests, including optional exporter IO.
//!
//! Run the complete suite with `cargo test -p aiperf --test dry_run`, or
//! select a module or row with Cargo's normal test-name filter (for example,
//! `dry_run::virtual_workers`). Cargo supplies the exact `aiperf` binary it
//! built for this integration-test target.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use aiperf_test_support::native_executable;

#[path = "dry_run/common.rs"]
mod common;
#[allow(dead_code)]
#[path = "support/common.rs"]
mod shared_request;

#[path = "dry_run/support/streaming_product.rs"]
pub(crate) mod streaming_product;
#[cfg(feature = "streaming")]
pub(crate) mod support {
    #[cfg(feature = "streaming")]
    pub(crate) use super::streaming_product::*;
}

mod dry_run {
    mod agentx_replay_timing;
    mod component_packages;
    mod dataset_load_timing;
    // The harness file and the directory holding the suites share the suite's
    // name by construction, so the dry-run suite repeats it. Renaming either
    // would change this module's test paths.
    #[allow(clippy::module_inception)]
    mod dry_run;
    mod graph_composition_controls;
    mod hash_block_separators;
    mod mlflow;
    mod otel_genai;
    mod positional_dataset_rows;
    mod random_pool_batches;
    mod recorded_replay_controls;
    mod streaming_shadow_replay;
    mod system_prompt_raw_payload;
    mod timing;
    mod timing_extended;
    mod tracelab;
    mod unknown_transport_field;
    mod virtual_workers;
    mod weka_nested_timestamp_basis;
    mod weka_selection_observability;
}

#[allow(unused_imports)]
pub(crate) use aiperf_test_support::artifact_json;
#[allow(unused_imports)]
pub(crate) use aiperf_test_support::timing_helpers;
