// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A member alias that spells a sibling member's canonical key must fail to
//! compile: member aliases decode inside the one generated section struct,
//! so the alias and the sibling's key would decode the same YAML key.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    section(
        key = "resetKvCache",
        union = bool_or,
        wire = crate::canonical_plan::ResetKvCacheConfig,
    );

    #[option(
        yaml(canonical = "resetKvCache.timeoutSeconds"),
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
        yaml(canonical = "resetKvCache.requestSeconds", aliases = ["timeoutSeconds"]),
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
