// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared helpers for this crate's integration suites.

/// Run `fut` on a fresh current-thread runtime and `LocalSet`.
///
/// The transport stack is single-loop `Rc`/`RefCell` state, so its integration
/// suites drive it on a current-thread runtime with a local task set rather than
/// a multi-threaded one.
pub fn run_local<F: std::future::Future>(fut: F) -> F::Output {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build current-thread runtime");
    let local = tokio::task::LocalSet::new();
    local.block_on(&rt, fut)
}
