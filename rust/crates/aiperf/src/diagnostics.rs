// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Native process diagnostics hooks.

/// Register a best-effort SIGUSR1 stack-dump handler on Unix.
///
/// `kill -USR1 <pid>` writes a backtrace for the current process to stderr.
///
/// The formatting and printing never run inside a signal handler: SIGUSR1 is
/// blocked on the calling thread (inherited by threads spawned afterward) and
/// a dedicated thread blocks in `sigwait`, doing the actual work in ordinary
/// thread context. This mirrors the sigwait-based forwarder in `signals.rs`
/// and avoids calling non-async-signal-safe functions (`eprintln!`,
/// `Backtrace::force_capture`) from an `extern "C"` handler, which could
/// deadlock if the interrupted thread held the stdio lock or the allocator.
pub fn register_sigusr1_faulthandler() {
    #[cfg(unix)]
    {
        use std::sync::atomic::{AtomicBool, Ordering};

        use nix::sys::signal::{SigSet, Signal};

        static REGISTERED: AtomicBool = AtomicBool::new(false);
        if REGISTERED.swap(true, Ordering::SeqCst) {
            return;
        }
        let mut set = SigSet::empty();
        set.add(Signal::SIGUSR1);
        // Spawned threads inherit this mask, leaving the wait thread below as
        // the only handler for SIGUSR1.
        if set.thread_block().is_err() {
            return;
        }
        std::thread::spawn(move || {
            loop {
                // Matches signals.rs: ignore a transient sigwait error and
                // keep waiting, rather than permanently stop handling SIGUSR1
                // for the rest of the process's life.
                let _ = set.wait();
                let _ = aiperf_core::terminal::output::emit_err("SIGUSR1 backtrace:\n");
                let _ = aiperf_core::terminal::output::emit_err(&format!(
                    "{:?}\n",
                    std::backtrace::Backtrace::force_capture()
                ));
            }
        });
    }
}
