// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `wire = derived` marks a leaf with no direct wire field; a generated YAML
//! apply implies a direct wire field, so a YAML-surfaced option declaring
//! `wire = derived` without yaml `apply = manual` must fail at declaration
//! time. (A CLI-only option may declare it: with no YAML surface there is no
//! generated apply to contradict.)

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    #[option(
        cli(long = "export-level", help = "Which export files to write"),
        yaml(canonical = "export_level"),
        wire = derived,
        absence = default(default_export_level),
        validate = accept_any_authored_value,
        auto = literal,
        samples(
            cli_valid = ["records"],
            cli_invalid = [],
            yaml_valid = ["\"summary\""],
            yaml_invalid = ["42"],
        ),
    )]
    export_level: String;
}

fn main() {}
