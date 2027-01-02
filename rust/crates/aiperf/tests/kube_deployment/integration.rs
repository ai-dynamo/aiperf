// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! External runtime and results-plane integration proofs.

// `support/controller_fixture.rs` is shared with the library's unit tests and
// therefore names its contract imports through `crate::kube::deployment`; the
// integration crate root imports that module so the path resolves here too.

#[cfg(all(
    target_os = "linux",
    feature = "test-util",
    feature = "eval-kubernetes"
))]
#[path = "support/controller_fixture.rs"]
mod controller_fixture;
#[cfg(all(
    target_os = "linux",
    feature = "test-util",
    feature = "eval-kubernetes"
))]
#[path = "integration/controller_terminal.rs"]
mod controller_terminal;

#[cfg(target_os = "linux")]
#[path = "integration/kernel_process.rs"]
mod kernel_process;
#[cfg(target_os = "linux")]
#[path = "integration/kernel_supervisor.rs"]
mod kernel_supervisor;

#[cfg(all(target_os = "linux", feature = "test-util"))]
#[path = "integration/observation_bridge.rs"]
mod observation_bridge;

#[path = "integration/upload_http.rs"]
mod upload_http;
