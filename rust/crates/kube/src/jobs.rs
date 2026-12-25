// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! AIPerfJob admission validators: Config-v2 materialization, credential-transport safety,
//! worker topology, controller projection, and inline records publication checks used by the
//! `kube validate` command. The in-cluster admission webhook does not depend on this module:
//! it shells out to the private `--kube-validate-job` role, which runs the operator-side copy
//! of these checks.

mod controller_projection;
pub mod credential_transport;
mod epoch;
mod inline_records;
mod kube_diagnostics;
mod multi_run;
mod validators;
mod worker_topology;

pub use controller_projection::{
    pin_in_cluster_ui, pin_materialized_in_cluster_ui, platform_controller_projection,
    refuse_authored_controller_api_endpoint,
};
pub use epoch::kubernetes_epoch;
pub use inline_records::bridge::{
    config_without_records, materialize_spec, observe_producer_value, with_producer_diagnostics,
    with_restore,
};
pub use inline_records::refusal::InlineRecordsRefusal;
pub use inline_records::validate_inline_records_publication;
pub use kube_diagnostics::materialization_error_text;
pub use multi_run::{
    KubeRoutingRefusal, MULTI_RUN_FIELDS, MultiRunPhase, canonical_multi_run_body,
    coerce_json_float, coerce_json_int, normalize_rendered_multi_run, requires_multiple_trials,
};
pub use validators::{resolve_validated_job_request, validate_admitted_job, validate_local_job};
pub use worker_topology::{
    PrivateWorkerTopology, private_worker_topology, stamp_derived_worker_groups,
    stamp_direct_worker_topology,
};

/// Private job materialization version constant.
pub const PRIVATE_JOB_MATERIALIZATION_VERSION: &str = "aiperf.kube-job-materialization.v2";

/// Redact a URL for logging.
pub fn redact_url(url: &str) -> String {
    aiperf_core::model::exchange::redact::redact_url(url)
}

/// Extract Config-v2 authoring from a Kubernetes spec.
pub fn config_v2_authoring_from_kube_spec(
    spec: &serde_json::Value,
) -> anyhow::Result<serde_json::Value> {
    const CONFIG_V2_FIELDS: &[&str] = &[
        "schemaVersion",
        "schema_version",
        "benchmark",
        "randomSeed",
        "random_seed",
        "runtime",
        "variables",
        "sweep",
        "multiRun",
        "multi_run",
        "plot",
        "noSweepTable",
        "no_sweep_table",
    ];
    let fields = spec
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("Config-v2 YAML document must be a mapping"))?;
    let mut authoring = serde_json::Map::new();
    for key in CONFIG_V2_FIELDS {
        if let Some(value) = fields.get(*key) {
            // Preserve expressions and their original context until the canonical
            // renderer runs; resolved multi-run normalization belongs after it.
            authoring.insert((*key).to_owned(), value.clone());
        }
    }
    if !authoring.contains_key("schemaVersion") && !authoring.contains_key("schema_version") {
        anyhow::bail!("Config-v2 authoring requires schemaVersion");
    }
    if !authoring.contains_key("benchmark") {
        anyhow::bail!("Config-v2 authoring requires benchmark");
    }
    Ok(serde_json::Value::Object(authoring))
}
