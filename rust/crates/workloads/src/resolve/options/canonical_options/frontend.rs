// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Frontend-only canonical option declarations.
//!
//! The process and presentation options of `aiperf profile`: they select how the command runs and
//! reports and never enter the plan.

use std::path::PathBuf;

use aiperf_core::canonical_options;

canonical_options! {
    owner = frontend;
    options_root = crate::resolve::options;

    #[option(
        cli(
            long = "config",
            heading = "Input",
            display_order = 0,
            order = 1,
            short = 'f',
            help = "Config-v2 file (YAML or JSON) to drive the benchmark; CLI flags override file values",
        ),
    )]
    config: PathBuf;

    #[option(
        cli(
            long = "dataset-cache-archive",
            heading = "Input",
            display_order = 1,
            order = 2,
            help = "Restore prepared content from an archive created by `aiperf cache create`, without local dataset loading/recomposition; existing untyped local files may still be probed for format. Ordinary scheduled remote sources are independently resolved and may be downloaded; offline mode uses verified remote caches. Diagnostic `aiperf cache restore` performs no remote acquisition or dataset recomposition, but may probe local formats. Single-process execution only",
        ),
    )]
    dataset_cache_archive: PathBuf;

    #[option(
        cli(
            long = "no-sweep-table",
            heading = "Sweeps and Search",
            order = 3,
            shape = switch,
            help = "Suppress the per-cell streaming sweep table during multi-variation sweeps. Auto-suppressed when stdout is non-interactive or for single-cell sweeps; under the dashboard UI the table is held and printed once the dashboard closes",
        ),
    )]
    no_sweep_table: bool;

    #[option(
        cli(
            long = "show-env",
            heading = "Advanced",
            order = 4,
            shape = switch,
            help = "Print the resolved value and precedence source (cli/env/yaml/default) of every Config-v2 environment overlay field after static admission, then exit without running the benchmark",
        ),
    )]
    show_env: bool;

    #[option(
        cli(
            long = "record-processors",
            heading = "Advanced",
            order = 5,
            visible_aliases = ["record-processor-service-count"],
            help = "Accepted and ignored: record-processor thread count is selected by the native runtime, so this value has no effect",
        ),
    )]
    record_processors: u32;

    #[option(
        cli(
            long = "verbose",
            heading = "Advanced",
            order = 6,
            short = 'v',
            action = Count,
            shape = plain,
            help = "Increase log verbosity to DEBUG",
        ),
    )]
    verbose: u8;

    #[option(
        cli(
            long = "extra-verbose",
            heading = "Advanced",
            order = 7,
            shape = switch,
            help = "Increase log verbosity to TRACE",
        ),
    )]
    extra_verbose: bool;

    #[option(
        cli(
            long = "vv",
            heading = "Advanced",
            order = 8,
            shape = switch,
            help = "Increase log verbosity to TRACE (alias of --extra-verbose)",
        ),
    )]
    vv: bool;

    #[option(
        cli(
            long = "log-level",
            heading = "Advanced",
            order = 9,
            // `Option<T>` lets an absent flag leave YAML `logging.level`
            // standing; the flag itself still requires one enumerated value.
            num_args = 1,
            value_enum = true,
            help = "Set the logging verbosity level: trace, debug, info, notice, warning, success, error, or critical (case-insensitive)",
        ),
    )]
    log_level: Option<aiperf_core::config::logging::LogLevel>;
}
