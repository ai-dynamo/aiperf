// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The AgentX constructor's environment choice reaches actual HF acquisition.

// The lib unit-test crate attaches the shared fetcher once, beside the graph
// input tests (`clippy::duplicate_mod`); this file reaches it there.
use crate::input::graph_input::tests::route_fetcher;

#[test]
fn agentx_hf_input_routes_acquisition_from_the_environment() {
    use aiperf_test_support::env_guard::{EnvVarRestore, env_lock};
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::agentx_hf_input_routes_acquisition_from_the_environment"
        ),
        &[],
    ) {
        return;
    }
    let _lock = env_lock();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    for route in ["viewer", "auto", "artifact"] {
        let _env = EnvVarRestore::set(aiperf_core::config::model::dataset::HF_ROUTE_ENV, route);
        let mut config = super::hf_load_config(
            &super::HfDatasetRef::new("org/ds"),
            &crate::dataset::loader::AcquisitionPolicy::default(),
        )
        .unwrap();
        let fetcher = route_fetcher::RouteFetcher::new();
        config.fetcher = fetcher.clone();
        let physical = runtime
            .block_on(super::load_revision_jsonl_source(&config))
            .unwrap();
        assert!(physical.is_none());
        assert!(fetcher.requested().is_empty());
        let result = runtime.block_on(super::load_raw_rows(&config));
        let urls = fetcher.requested();
        if route == "artifact" {
            let error = result.unwrap_err().to_string();
            assert!(error.contains("requires a pinned revision"), "{error}");
            assert!(
                urls.is_empty(),
                "pin refusal must precede acquisition: {urls:?}"
            );
        } else {
            let rows = result.unwrap();
            assert_eq!(rows.len(), 1);
            let expected = if route == "viewer" {
                "viewer row"
            } else {
                "artifact row"
            };
            assert_eq!(rows[0].value["text"], expected);
            assert_eq!(
                urls.iter().any(|url| url.contains("/rows")),
                route == "viewer"
            );
            assert_eq!(
                urls.iter().any(|url| url.contains("/api/datasets/")),
                route == "auto"
            );
        }
    }
}

/// A hosted trajectory run hands the WEKA adapter the host's acquisition
/// policy. Its injected Hub authority must select every request (and, through
/// the same policy, the endpoint-scoped cache) even when ambient `HF_ENDPOINT`
/// names a different Hub; the child load carries that whole policy, including
/// its no-`.netrc` credential rule.
#[test]
fn agentx_hf_input_follows_the_injected_hub_endpoint_over_ambient() {
    use aiperf_test_support::env_guard::{EnvVarRestore, env_lock};
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::agentx_hf_input_follows_the_injected_hub_endpoint_over_ambient"
        ),
        &[],
    ) {
        return;
    }
    let _lock = env_lock();
    let _ambient = EnvVarRestore::set("HF_ENDPOINT", "http://ambient.invalid");
    let hosted = crate::dataset::loader::AcquisitionPolicy::Network {
        hf_endpoint: "http://mirror.invalid".to_owned(),
        remote_cache_dir: None,
        ambient_netrc: false,
    };
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    for route in ["viewer", "auto"] {
        let _route = EnvVarRestore::set(aiperf_core::config::model::dataset::HF_ROUTE_ENV, route);
        let dataset = super::HfDatasetRef::new("org/ds");
        let mut config = super::hf_load_config(&dataset, &hosted).unwrap();
        assert_eq!(
            config.acquisition, hosted,
            "the child load carries the host policy, not a fresh ambient capture"
        );
        let fetcher = route_fetcher::RouteFetcher::new();
        config.fetcher = fetcher.clone();
        let acquired = runtime
            .block_on(super::acquire_hf_rows_with(&dataset, &config))
            .unwrap();
        let super::AcquiredHfRows::Documents(rows) = acquired else {
            panic!("an injected fetcher never takes the physical JSONL route");
        };
        assert_eq!(rows.len(), 1, "{route}");
        let urls = fetcher.requested();
        assert!(!urls.is_empty(), "{route}: the load made no request");
        assert!(
            urls.iter().all(|url| url.contains("mirror.invalid")),
            "{route}: every request targets the injected mirror: {urls:?}"
        );
        assert!(
            !urls.iter().any(|url| url.contains("ambient.invalid")),
            "{route}: ambient HF_ENDPOINT leaked into acquisition: {urls:?}"
        );
    }
}
