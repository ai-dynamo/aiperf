// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[test]
fn trace_names_preserve_the_observed_startup_boundary() {
    for (trace, expected) in [
        (DriverSessionTrace::default(), "exec-never-spawned"),
        (
            DriverSessionTrace {
                exec_spawned: true,
                ..DriverSessionTrace::default()
            },
            "exec-attached-no-eof-no-exit-no-hello",
        ),
        (
            DriverSessionTrace {
                exec_spawned: true,
                hello_written: true,
                ..DriverSessionTrace::default()
            },
            "exec-attached-no-eof-no-exit-hello-flushed",
        ),
        (
            DriverSessionTrace {
                exec_spawned: true,
                stdout_eof_observed: true,
                ..DriverSessionTrace::default()
            },
            "exec-attached-eof-no-exit",
        ),
        (
            DriverSessionTrace {
                exec_spawned: true,
                exit_status_observed: true,
                exec_exit_status: Some(126),
                ..DriverSessionTrace::default()
            },
            "exec-attached-exit-observed",
        ),
    ] {
        assert_eq!(trace.as_str(), expected);
    }
}
