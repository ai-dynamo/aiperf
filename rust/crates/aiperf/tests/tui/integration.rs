// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites share one explicitly registered test executable.

#[path = "integration/adaptive_snapshots.rs"]
mod adaptive_snapshots;
#[path = "integration/eval_snapshots.rs"]
mod eval_snapshots;
#[path = "integration/sweep_snapshots.rs"]
mod sweep_snapshots;

#[path = "support/snapshot.rs"]
mod snapshot;

#[cfg(feature = "test-util")]
#[path = "integration/terminal_restore.rs"]
mod terminal_restore;
