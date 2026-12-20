// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites share one explicitly registered test executable.

#[cfg(feature = "hub-download")]
#[path = "integration/hub_lock_concurrency.rs"]
mod hub_lock_concurrency;
#[cfg(feature = "hub-download")]
#[path = "integration/hub_lock_waiters.rs"]
mod hub_lock_waiters;

#[cfg(feature = "hub-download")]
#[path = "support/hub_lock.rs"]
mod hub_lock_fixture;
