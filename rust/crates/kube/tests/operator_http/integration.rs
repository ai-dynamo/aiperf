// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites share one explicitly registered test executable.
//!
//! Every test-bearing file under `tests/integration/` is registered here with
//! `#[path = "integration/<suite>.rs"] mod <suite>;`; shared helpers live
//! under `tests/support/` and are declared individually.

#[path = "support/server.rs"]
mod server;

#[path = "integration/progress_client.rs"]
mod progress_client;

// The validator failure-path fixtures are real `/bin/sh` role processes.
#[cfg(unix)]
#[path = "integration/validators.rs"]
mod validators;
