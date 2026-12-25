// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Two members of the SAME section accepting the same alias spelling must
//! fail to compile: member aliases decode inside the one generated section
//! struct, so a repeated alias within the section is a true duplicate (the
//! duplicate-spelling gate scopes member aliases by section).

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    section(
        key = "resetKvCache",
        union = bool_or,
        wire = crate::canonical_plan::ResetKvCacheConfig,
    );

    #[option(
        yaml(canonical = "resetKvCache.timeoutSeconds", aliases = ["timeout_seconds"]),
        absence = grouped(reset_kv_cache_section_default),
        validate = validate_timeout_seconds,
        auto = literal,
        samples(
            yaml_valid = ["30"],
            yaml_invalid = ["-1"],
        ),
    )]
    reset_kv_cache_timeout_seconds: f64;

    #[option(
        yaml(canonical = "resetKvCache.requestSeconds", aliases = ["timeout_seconds"]),
        absence = grouped(reset_kv_cache_section_default),
        validate = validate_timeout_seconds,
        auto = literal,
        samples(
            yaml_valid = ["30"],
            yaml_invalid = ["-1"],
        ),
    )]
    reset_kv_cache_request_seconds: f64;
}

fn main() {}
