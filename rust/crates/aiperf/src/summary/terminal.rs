// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Process facts for the summary's rich [`ConsoleEnvironment`].

use std::io::IsTerminal;

use aiperf_results::rich::environment::ConsoleEnvironment;

/// Probe stdout and the standard streams the way a default `Console()` does.
pub(crate) fn detect_environment() -> ConsoleEnvironment {
    ConsoleEnvironment::from_process(std::io::stdout().is_terminal(), standard_stream_width())
}

/// Probe stderr and the standard streams for a stderr-bound rich surface
/// (the eval completion summary): the summary's own stream decides the
/// terminal-ness, while width still follows Rich's `_STD_STREAMS` order.
pub(crate) fn detect_stderr_environment() -> ConsoleEnvironment {
    ConsoleEnvironment::from_process(std::io::stderr().is_terminal(), standard_stream_width())
}

/// Width of the first of stdin, stdout, stderr that is a terminal
/// (`rich.console._STD_STREAMS` probed with `os.get_terminal_size`).
#[cfg(unix)]
fn standard_stream_width() -> Option<usize> {
    [libc::STDIN_FILENO, libc::STDOUT_FILENO, libc::STDERR_FILENO]
        .into_iter()
        .find_map(|fd| {
            let mut size = libc::winsize {
                ws_row: 0,
                ws_col: 0,
                ws_xpixel: 0,
                ws_ypixel: 0,
            };
            // SAFETY: TIOCGWINSZ writes one `winsize` into the valid,
            // exclusively borrowed `size`; a non-terminal fd fails with no write.
            let ok = unsafe { libc::ioctl(fd, libc::TIOCGWINSZ, &mut size) } == 0;
            // Python's `get_terminal_size` succeeds with 0 columns on some
            // pseudo-terminals; rich then falls back to 80.
            ok.then_some(usize::from(size.ws_col))
        })
        .filter(|width| *width > 0)
}

#[cfg(not(unix))]
fn standard_stream_width() -> Option<usize> {
    None
}
