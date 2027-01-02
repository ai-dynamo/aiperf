// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! An `enum_values` parser already owns both surfaces' decoding, so
//! declaring a stored-form `transform` alongside it would create two owners
//! of the stored form and must fail at declaration time.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    #[option(
        cli(
            long = "export-level",
            help = "Which export files to write",
        ),
        yaml(canonical = "export_level"),
        absence = default(default_export_level),
        validate = accept_any_authored_value,
        enum_values = parse_export_level,
        transform = transform_trim,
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
