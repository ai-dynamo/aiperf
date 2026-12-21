// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A `switch` CLI surface authors no values, so declaring CLI value samples
//! for one must fail at declaration time rather than silently skipping the
//! generated sample tests. The `yaml(...)` surface is present so only the
//! CLI samples are offending.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    #[option(
        cli(
            long = "use-legacy-max-tokens",
            help = "Emit max_tokens instead of max_completion_tokens",
            shape = "switch",
        ),
        yaml(canonical = "use_legacy_max_tokens", aliases = ["useLegacyMaxTokens"]),
        absence = default(default_use_legacy_max_tokens),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            cli_valid = ["true"],
            cli_invalid = ["bogus"],
            yaml_valid = ["true", "false"],
            yaml_invalid = ["bogus"],
        ),
    )]
    use_legacy_max_tokens: bool;
}

fn main() {}
