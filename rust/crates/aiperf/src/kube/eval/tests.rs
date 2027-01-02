// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Parse-level guards for the `aiperf kube eval results` Service-proxy coordinates.
//!
//! `--results-service-port` is read only inside the `--results-service`/`--results-service-namespace`
//! proxy arm (`results.rs`), so an orphaned port would be silently ignored. Unlike its sibling
//! `--token-origin`, this flag carries a default (`8081`); clap's `requires` still fires only for an
//! explicitly supplied value because a default-sourced match is not "explicit" for requirement
//! gathering, which the third test pins.

use super::*;

const RESULTS_BASE: [&str; 9] = [
    "aiperf kube eval",
    "results",
    "fixture-eval",
    "--kube-context",
    "selected",
    "--namespace",
    "fixture-submission",
    "--output",
    "out",
];

fn results_matches(extra: &[&str]) -> clap::ArgMatches {
    completion_command()
        .try_get_matches_from(RESULTS_BASE.iter().copied().chain(extra.iter().copied()))
        .expect("the results invocation must parse")
}

fn results_port(matches: &clap::ArgMatches) -> u16 {
    let (_, results) = matches.subcommand().expect("results subcommand matches");
    *results
        .get_one::<u16>("results_service_port")
        .expect("the port has a default")
}

/// `--results-service-port` only carries meaning through `--results-service`; without it the flag
/// would be silently ignored, so the CLI must reject the orphaned combination.
#[test]
fn results_service_port_without_results_service_is_a_usage_error() {
    let error = completion_command()
        .try_get_matches_from(
            RESULTS_BASE
                .iter()
                .copied()
                .chain(["--results-service-port", "9090"]),
        )
        .expect_err("--results-service-port without --results-service must be rejected");
    assert_eq!(
        error.kind(),
        clap::error::ErrorKind::MissingRequiredArgument
    );
    let rendered = error.to_string();
    assert!(rendered.contains("--results-service-port"), "{rendered}");
    assert!(
        rendered.contains("--results-service <RESULTS_SERVICE>"),
        "{rendered}"
    );
}

/// The complete proxy binding parses and the supplied port is retained rather than defaulted.
#[test]
fn results_service_port_parses_with_the_proxy_binding_and_keeps_its_value() {
    let matches = results_matches(&[
        "--results-service",
        "reports",
        "--results-service-namespace",
        "reports-ns",
        "--results-service-port",
        "9090",
    ]);
    assert_eq!(results_port(&matches), 9090);
}

/// The port default must not turn `--results-service` into an always-required argument: an
/// invocation that never mentions the proxy still parses and keeps the default port.
#[test]
fn results_without_any_service_flags_still_parses_despite_the_port_default() {
    let matches = results_matches(&[]);
    assert_eq!(results_port(&matches), 8081);
}
