// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual endpoint transport, thread and secret-delivery integration proofs.

/// Run one preflight test body with enough stack for its nested debug future.
pub(crate) fn run_with_large_stack<T: Send>(work: impl FnOnce() -> T + Send) -> T {
    std::thread::scope(|scope| {
        std::thread::Builder::new()
            .name("preflight-probe".to_owned())
            .stack_size(32 << 20)
            .spawn_scoped(scope, work)
            .unwrap()
            .join()
            .unwrap_or_else(|payload| std::panic::resume_unwind(payload))
    })
}
