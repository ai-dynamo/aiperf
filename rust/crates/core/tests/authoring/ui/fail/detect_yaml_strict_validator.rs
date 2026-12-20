// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A `detect` auto policy on a YAML-surface leaf whose option-level
//! validator is not the unqualified `accept_any_authored_value` must fail
//! closed: the generated apply runs the validator on the raw `auto` token
//! before the hand fold maps it, so a strict validator would silently break
//! the declared detect policy.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    #[option(
        yaml(canonical = "type", apply = manual),
        absence = default(default_endpoint_type),
        validate = validate_endpoint_type,
        auto = detect("endpoint_urls"),
        samples(
            yaml_valid = ["chat"],
            yaml_invalid = ["42"],
        ),
    )]
    endpoint_type: String;
}

fn main() {}
