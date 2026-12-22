// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! In-memory `tracing` capture for asserting operator log lines.

use std::io::Write;
use std::sync::{Arc, Mutex};

/// A `fmt` writer that appends every event line into a shared buffer.
///
/// The engine runs on the test's single thread (`LocalSet`), so a
/// thread-local default subscriber sees every event the cycle and its
/// `spawn_local` tasks emit.
#[derive(Clone, Default)]
pub struct LogCapture {
    buffer: Arc<Mutex<Vec<u8>>>,
}

impl LogCapture {
    /// Install as the thread-local default subscriber until the guard drops.
    #[must_use]
    pub fn install(&self) -> tracing::subscriber::DefaultGuard {
        let writer = self.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_writer(move || writer.clone())
            .with_ansi(false)
            .with_max_level(tracing::Level::DEBUG)
            .finish();
        tracing::subscriber::set_default(subscriber)
    }

    /// The number of captured event lines containing `needle`.
    #[must_use]
    pub fn count(&self, needle: &str) -> usize {
        String::from_utf8_lossy(&self.buffer.lock().expect("log buffer poisoned"))
            .matches(needle)
            .count()
    }
}

impl Write for LogCapture {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.buffer.lock().expect("log buffer poisoned").write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.buffer.lock().expect("log buffer poisoned").flush()
    }
}
