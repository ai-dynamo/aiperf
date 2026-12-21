// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Controller projection for Kubernetes jobs.

use aiperf_workloads::resolve::options::config::template::SecretSnapshot;
use aiperf_workloads::resolve::options::config::yaml_value::ConfigYamlValue;
use anyhow::{Context, Result};

use crate::jobs::credential_transport::independently_injected_header_paths;

/// Oracle `apply_k8s_runtime_config` (`kubernetes/spec_converter.py`) pins
/// every operator-materialized run to `--ui simple`: no pod owns a terminal.
/// Without the pin, an omitted `runtime.ui` would take the model's interactive
/// `dashboard` default inside the cluster, with its dashboard-only live
/// cadence, live sweeps and live-from-start GPU telemetry.
///
/// Applied to the rendered Config-v2 authoring, like the in-cluster
/// `artifacts.dir`, so the materializer derives an unauthored live cadence
/// from `simple`. The submitted document keeps its authored UI. Config-v2
/// admits the runtime at the envelope or under `benchmark`, never both; the
/// pin writes to whichever placement is authored, and a `null` placement is
/// an omitted one.
pub fn pin_in_cluster_ui(document: &mut ConfigYamlValue) -> Result<()> {
    let runtime = if document
        .get("runtime")
        .is_some_and(ConfigYamlValue::is_object)
    {
        document.get_mut("runtime")
    } else {
        document.get_mut("benchmark").and_then(|benchmark| {
            if benchmark
                .get("runtime")
                .is_none_or(ConfigYamlValue::is_null)
            {
                benchmark
                    .mapping_insert("runtime".to_owned(), ConfigYamlValue::Mapping(Vec::new()));
            }
            benchmark.get_mut("runtime")
        })
    }
    .context("Config-v2 authoring benchmark must be an object")?;
    anyhow::ensure!(
        runtime.is_object(),
        "Config-v2 authoring runtime must be an object"
    );
    runtime.mapping_insert(
        "ui".to_owned(),
        ConfigYamlValue::from_plain_value(serde_json::json!("simple")),
    );
    Ok(())
}

/// [`pin_in_cluster_ui`] for a run the submitter already materialized (direct
/// mode, whose controller run ships in its manifest): the materializer
/// resolved an unauthored `stats_interval` from the unpinned UI, so it is
/// re-derived from `simple`; an authored cadence is kept.
pub fn pin_materialized_in_cluster_ui(run: &mut aiperf_core::config::model::BenchmarkRun) {
    use aiperf_core::config::model::runtime::UiType;
    let is_cadence_authored = run
        .cfg
        .input_config_fields
        .as_ref()
        .is_some_and(|fields| fields.contains("runtime.stats_interval"));
    let runtime = run.cfg.runtime.get_or_insert_with(Default::default);
    runtime.ui = UiType::Simple;
    if !is_cadence_authored {
        runtime.stats_interval = Some(UiType::Simple.default_stats_interval_seconds());
    }
}

/// Refuse an authored `runtime.apiPort`/`runtime.apiHost` for a Kubernetes run.
///
/// The controller pod binds the operator-resolved
/// `AIPERF_K8S_PORT_API_SERVICE` (default 9090) on all interfaces, and the
/// operator's progress client and the CLI dial exactly that port, so an authored
/// value is never consulted: the CRDs admit the keys (they are Config-v2
/// runtime fields), but honoring them would split the listener from every
/// client. The Python AIPerf operator overwrites them with the pinned port;
/// ignoring an authored value silently is the one outcome that misleads, so it
/// is refused by name.
pub fn refuse_authored_controller_api_endpoint(
    run: &aiperf_core::config::model::BenchmarkRun,
) -> Result<()> {
    let Some(runtime) = run.cfg.runtime.as_ref() else {
        return Ok(());
    };
    let authored: Vec<&str> = [
        (runtime.api_port.is_some(), "runtime.apiPort"),
        (runtime.api_host.is_some(), "runtime.apiHost"),
    ]
    .into_iter()
    .filter_map(|(is_authored, name)| is_authored.then_some(name))
    .collect();
    anyhow::ensure!(
        authored.is_empty(),
        "{} cannot be authored for a Kubernetes run: the controller binds the \
         operator-resolved AIPERF_K8S_PORT_API_SERVICE (default 9090), and the operator \
         and CLI dial that port, so an authored value would be silently ignored; remove \
         it (configure the controller API port on the operator instead)",
        authored.join(" and ")
    );
    Ok(())
}

/// Lower one admitted AIPerfJob through the native Config-v2 materializer for
/// the native operator.
pub fn platform_controller_projection(
    run: &aiperf_core::config::model::BenchmarkRun,
    pod_template: Option<&serde_json::Value>,
) -> Result<(String, String)> {
    refuse_authored_controller_api_endpoint(run)?;
    let inventory = SecretSnapshot::capture().inventory();
    let paths = independently_injected_header_paths(run, pod_template)?;
    let (projection, slots) = aiperf_core::protocol::controller::join::projection::SecretFreeRun::extract_platform_with_inventory(run, &inventory, &paths)?;
    let public = aiperf_core::protocol::controller::encode_controller_projection(&projection)?;
    let private = base64::Engine::encode(
        &base64::engine::general_purpose::STANDARD,
        slots.encode_private()?,
    );
    Ok((public, private))
}
