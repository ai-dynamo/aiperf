// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! AIPerf's native command and execution host.
//!
//! The `aiperf` package exposes this library as `aiperf` and installs the
//! executable of the same name. Library consumers import its modules directly:
//!
//! ```no_run
//! use aiperf::execute_mode;
//!
//! let is_execution = execute_mode::is_execution_mode(&["--execute-v2".to_owned()]);
//! assert!(is_execution);
//! ```
//!
//! Public command parsing and execution stay in this crate. Internal protocol-v2,
//! worker-role, aggregation, and capability modes are intentionally isolated from
//! that public command surface.

#[cfg(test)]
#[allow(dead_code)]
#[path = "../tests/support/crd_advertised_keys.rs"]
mod crd_advertised_keys;

#[cfg(all(test, any(feature = "eval", feature = "kube")))]
use aiperf_core::clock::test_util::paused_clock;

#[cfg(test)]
#[path = "../../workloads/tests/graph_generated_agent/support/generated_agent_over_bound_profile.rs"]
mod generated_agent_over_bound_profile;

pub mod analyze_trace;
#[cfg(test)]
mod authoring_differential;
pub(crate) mod cache;
mod canonical_options;
pub mod chat;
pub mod cli_docs;
pub mod command_line;
pub mod common;
pub mod compare;
pub(crate) mod completion;
pub mod config;
pub mod delegate;
mod developer_mode;
pub mod diagnostics;
pub mod dispatch;
pub mod disposition_ledger;
pub mod distributed_role;
pub mod error_report;
#[cfg(feature = "eval")]
pub mod eval;
pub mod execute_mode;
#[cfg(any(unix, feature = "distributed"))]
mod execution_credentials;
mod experimental;
pub mod host;
#[cfg(test)]
mod hosted;
pub mod playback;
#[cfg(test)]
use aiperf_core::fsio::test_util as fixture_archive;
pub(crate) mod generated_agent_plan;
pub mod graph;
#[cfg(test)]
use aiperf_test_support::isolation;
#[cfg(feature = "kube")]
pub mod kube;
#[cfg(test)]
#[allow(unused_imports)]
pub(crate) use aiperf_test_support::mock_hub;
mod dashboard_view;
mod literal_regex;
pub mod live;
mod local_results;
pub mod logging;
pub mod metrics_list;
mod native_event_stream;
#[doc(hidden)]
pub mod option_surface;
pub mod plugins;
pub mod profile;
pub mod signals;
#[cfg(feature = "test-util")]
pub use sweep::live::integration_support as sweep_live_probe;
mod syslimits;
pub use syslimits::raise_fd_limit;
#[cfg(feature = "distributed")]
pub mod slurm;
pub mod speed_bench;
pub mod stats;
mod summary;
pub mod sweep;
#[cfg(test)]
mod test_env;
pub mod tools;
pub mod tui;
#[cfg(feature = "eval")]
pub mod ui;
#[cfg(test)]
use aiperf_test_support::tracing_capture;

/// Read budget for `profile_export_aiperf.json`: the producer's full projected
/// configuration allowance plus 64 MiB for metrics and envelope fields.
///
/// `genai_perf::render_json` adds `PROJECTED_CONFIG_LIMITS.max_bytes` to its
/// metrics text length; a whole-document cap equal to the configuration budget
/// alone therefore rejects legitimate near-ceiling inline datasets. Metrics have
/// no producer-side size ceiling: the extra 64 MiB is a reader budget, not a
/// guarantee that every possible export fits. Oversized regular files are refused
/// before reading; streams are read only through the cap plus one byte.
pub(crate) const MAX_SUMMARY_EXPORT_BYTES: u64 =
    aiperf_core::model::report::export_config::PROJECTED_CONFIG_LIMITS.max_bytes as u64
        + 64 * 1024 * 1024;
