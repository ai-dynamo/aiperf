// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites share one explicitly registered test executable.
//!
//! Handler suites are registered here as they land, using the repository
//! convention `#[path = "integration/<suite>.rs"] mod <suite>;`. Shared
//! helpers live under `tests/support/` and are declared individually.

#[path = "integration/cleanup.rs"]
mod cleanup;
#[path = "integration/completion.rs"]
mod completion;
#[allow(dead_code)] // Individual suites use different portions of shared HTTP support.
#[path = "support/fake_kube.rs"]
mod fake_kube;
#[allow(dead_code)] // Individual suites use different portions of the rig.
#[path = "support/harness.rs"]
mod harness;

#[path = "integration/distributed_parity_controls.rs"]
mod distributed_parity_controls;
#[path = "integration/eval.rs"]
mod eval;
#[path = "integration/fake_kube.rs"]
mod fake_kube_contract;
#[path = "integration/jobset_terminal.rs"]
mod jobset_terminal;
#[path = "integration/lifecycle.rs"]
mod lifecycle;
#[path = "integration/pod_restarts.rs"]
mod pod_restarts;
#[path = "integration/runs_index_recovery_controls.rs"]
mod runs_index_recovery_controls;
#[path = "integration/sweep_harvest_retry.rs"]
mod sweep_harvest_retry;
