// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! AIPerfJob admission validators: Config-v2 materialization and credential-transport safety checks.

use aiperf_core::config::model::artifacts::UserFile;
use aiperf_core::protocol::runner_v2::RunRequestV2;
use aiperf_workloads::resolve::config::materialize;
use aiperf_workloads::resolve::options::config;
use aiperf_workloads::resolve::options::config::yaml_value::ConfigYamlValue;
use anyhow::{Context, Result};
use serde_json::Value;

use crate::jobs::{
    controller_projection::platform_controller_projection,
    credential_transport::validate_kubernetes_credential_transport, epoch::kubernetes_epoch,
    worker_topology::private_worker_topology,
};

/// Resolve one admitted AIPerfJob's Config-v2 authoring into a canonical
/// `RunRequestV2`, running every check that can reject tenant-authored
/// input: Config-v2 resolution/validation, user-file rendering, and
/// credential-transport safety. No network access, no side effects.
///
/// Reached only from [`resolve_validated_job_request`] with
/// `isolate_environment == true`, which then adds the worker-replica count
/// and controller projection on top. The materializer
/// (`--kube-materialize-job`) is not in this crate: it lives beside the
/// operator-side copy in `kube_roles`, which has its own resolver.
fn resolve_admitted_job_request(
    job: &aiperf_core::kubernetes_contracts::AIPerfJob,
    expand_environment: bool,
) -> Result<RunRequestV2> {
    resolve_job_request(job, true, expand_environment)
}

/// The non-isolating variant of [`resolve_admitted_job_request`]: Config-v2
/// `${VAR}` references resolve from the process environment. Reached only
/// from [`resolve_validated_job_request`] with `isolate_environment ==
/// false`; no in-workspace caller passes `false` today, and `kube validate`
/// isolates.
fn resolve_local_job_request(
    job: &aiperf_core::kubernetes_contracts::AIPerfJob,
    expand_environment: bool,
) -> Result<RunRequestV2> {
    resolve_job_request(job, false, expand_environment)
}

fn resolve_job_request(
    job: &aiperf_core::kubernetes_contracts::AIPerfJob,
    isolate_environment: bool,
    expand_environment: bool,
) -> Result<RunRequestV2> {
    // The CRD admits number-or-template unions. The post-render transform
    // normalizes that policy and enforces one trial before typed decoding can
    // validate-and-drop it; the unrendered spec cannot establish Job routing.
    let spec = serde_json::to_value(&job.spec).context("encode admitted AIPerfJob spec")?;
    let mut authoring = crate::jobs::config_v2_authoring_from_kube_spec(&spec)?;
    authoring
        .get_mut("benchmark")
        .and_then(Value::as_object_mut)
        .context("Config-v2 authoring benchmark must be an object")?
        .entry("artifacts".to_owned())
        .or_insert_with(|| serde_json::json!({}));
    let artifacts = authoring
        .pointer_mut("/benchmark/artifacts")
        .and_then(Value::as_object_mut)
        .context("Config-v2 authoring benchmark.artifacts must be an object")?;
    artifacts.insert(
        "dir".to_owned(),
        serde_json::Value::String("/results".to_owned()),
    );
    let user_files = render_kubernetes_authoring_user_files(&mut authoring, job)?;
    let source =
        serde_yaml::to_string(&authoring).context("encode embedded Config-v2 job authoring")?;
    // A present inline-records carrier restores its exact source text into the
    // lossless records owner at its digest-bound phase point: `authored` text
    // re-enters before template/environment rendering (rendered exactly once,
    // like the equivalent inline source, under the same isolated reference
    // policy), `effective` text re-enters after rendering and is never
    // re-rendered. Either way the bytes never round-trip through `Value` and
    // are verified (version/phase/digest/source admission at contract decode,
    // association at restore) before they can influence compilation. The
    // skeleton the carrier was detached from carries no records, so the
    // plain-Value encoding above loses nothing.
    let carrier = job.spec.inline_records.as_ref();
    // Defense in depth for in-process callers: the role also isolates the
    // whole process before any materialization. Every consumer of this
    // resolve isolates `${VAR}` too — operator admission, and `kube
    // validate`, whose leaves are cluster-bound.
    let materialize = || {
        config::env::without_host_local_env_overlays(|| {
            crate::jobs::inline_records::bridge::with_restore(carrier, |restore| {
                let normalize = |document: &mut ConfigYamlValue| {
                    crate::jobs::normalize_rendered_multi_run(document, true)
                };
                if expand_environment {
                    materialize::materialize_config_v2_source_with_records_and_cli_overlays(
                        &source,
                        restore,
                        None,
                        None,
                        None,
                        Some(&normalize),
                    )
                } else {
                    materialize::materialize_config_v2_resolved_source_with_records_and_cli_overlays(
                        &source,
                        restore,
                        None,
                        None,
                        None,
                        Some(&normalize),
                    )
                }
            })
        })
    };
    let mut request = if isolate_environment {
        config::env::with_isolated_config_v2_environment_references(materialize)
    } else {
        materialize()
    }
    .context("materialize admitted AIPerfJob benchmark authoring")?;
    if let Some(user_files) = user_files {
        request
            .run
            .cfg
            .artifacts
            .get_or_insert_with(Default::default)
            .user_files = Some(user_files);
    }
    render_kubernetes_user_files(&mut request.run, job)?;
    // The marker check only. Admission must NOT also run the CLI's
    // `validate_operator_credential_transport` arm (`aiperf::kube`),
    // which redacts literal credentials to `<redacted>` and then demands a
    // Secret-backed env var: an admitted CR carries its literal credential
    // through to the pods with no redaction step, so that arm would refuse a
    // runnable benchmark. The oracle's `validate_manifest` runs this same
    // marker check on the authored spec
    // (`a56e9873:src/aiperf/kubernetes/validate.py:436,551`). The asymmetry
    // with `aiperf kube validate` is deliberate.
    validate_kubernetes_credential_transport(&request.run, job.spec.pod_template.as_ref())?;
    Ok(request)
}

/// Pure validation: runs the exact same Config-v2 resolution and
/// credential-transport safety checks the materializer does — the shared
/// [`resolve_admitted_job_request`] core plus the controller-projection
/// credential classification and its ConfigMap-size bound — but performs no
/// endpoint probe and no memory estimate. The resolved `BenchmarkRun` and
/// the projection (which carries the extracted private credential slots)
/// are discarded here, never serialized into any response: unlike the
/// materializer, the admission-time validator must never be able to leak
/// tenant-authored config content even by accident, because the caller
/// forwards only success/failure into its verdict.
///
/// **This wrapper has no callers.** It and [`validate_local_job`] are
/// exported for API symmetry only; nothing in this workspace calls either.
/// The live client-side entry point is [`resolve_validated_job_request`],
/// which `kube validate` calls directly (`aiperf::kube`). The
/// results server's `POST /api/v1/validate` instead supervises the private
/// `--kube-validate-job` role, sharing the webhook's module-local core. The data flow is the
/// reverse of what the names suggest: these wrappers call
/// [`resolve_validated_job_request`] through `validate_job`, not the other
/// way around.
///
/// This is **not** the in-cluster admission webhook's validator: the private
/// `--kube-validate-job` role resolves the unqualified name to
/// `kube::roles::validate_admitted_job`, a second copy of this core that lives
/// beside the materializer it must match. The two copies share the multi-run
/// resolver but are otherwise separate; a check added to one path does not
/// reach the other.
///
/// The checks are the ones public `kube validate` relies on for AIPerfJob
/// documents (`crate::kube::validate_file`): the typed CR decode proves only
/// the envelope (`spec.benchmark` stays an opaque `Value` there), so local
/// validation needs the same semantic pass. `kube validate` reaches it
/// through [`resolve_validated_job_request`], not through this wrapper,
/// which has no callers. A locally authored CR carries no
/// apiserver-assigned `creationTimestamp`/`namespace`; every consumer of
/// those fields here already tolerates their absence (template contexts
/// default them), so the shared admission checks agree. Local validation also
/// performs the encoder's credential-redaction preflight, which admission does
/// not run; the complete leaf verdicts are not identical. A bare AIPerf config
/// takes the same shared checks and isolation: the
/// leaves that consume it are cluster-bound, so `${VAR}` resolution from the
/// submitter's environment would bless a document they refuse.
pub fn validate_admitted_job(job: &aiperf_core::kubernetes_contracts::AIPerfJob) -> Result<()> {
    validate_job(job, true)
}

/// The local-client variant of [`validate_admitted_job`]: identical checks,
/// but Config-v2 `${VAR}` references resolve from the process environment
/// because this is the `aiperf kube` client's own validation rather than
/// operator admission (`resolve_local_job_request`). Like
/// [`validate_admitted_job`], this wrapper has no callers; the live entry
/// point is [`resolve_validated_job_request`].
pub fn validate_local_job(job: &aiperf_core::kubernetes_contracts::AIPerfJob) -> Result<()> {
    validate_job(job, false)
}

/// The live client-side validation entry point: runs the admission checks and
/// returns the resolved request they ran on. `kube validate` calls this
/// directly; the results server's `POST /api/v1/validate` instead runs the
/// webhook's private `--kube-validate-job` role. [`validate_admitted_job`] and
/// [`validate_local_job`] are unused wrappers around it.
///
/// `kube validate` is the documented preflight for `kube profile` and
/// `kube generate`, and those leaves decide credential transport on the
/// **resolved** run: a value that becomes a literal only during resolution
/// (a `${VAR:literal-default}` default, or a `${VAR}` the client's
/// environment supplies) is redacted to an unresolved marker and then
/// refused unless a Secret-backed pod env var carries it. Validating the
/// authored document cannot see that, so the caller reuses this one
/// materialization rather than resolving the same authoring twice. Set
/// `expand_environment` only for authored input. The public validator has already
/// resolved its envelope under isolation and passes false; raw admission checks
/// and standalone validation wrappers pass true.
pub fn resolve_validated_job_request(
    job: &aiperf_core::kubernetes_contracts::AIPerfJob,
    isolate_environment: bool,
    expand_environment: bool,
) -> Result<RunRequestV2> {
    config::template::with_secret_scrubbing(|| {
        // The oracle declares `connectionsPerWorker: int, ge=1`.
        // A zero value would divide by zero in `private_worker_topology`
        // (`concurrency.div_ceil(0)`), so admission rejects it cleanly.
        if let Some(connections_per_worker) = job.spec.connections_per_worker {
            anyhow::ensure!(
                connections_per_worker >= 1,
                "spec.connectionsPerWorker must be at least 1"
            );
        }
        let request = if isolate_environment {
            resolve_admitted_job_request(job, expand_environment)?
        } else {
            resolve_local_job_request(job, expand_environment)?
        };
        let canonical_run = serde_json::to_string(&request.run)
            .context("encode canonical AIPerfJob BenchmarkRun")?;
        let _topology = private_worker_topology(job.spec.connections_per_worker, &canonical_run)?;
        let (run_config, _execution_slots) =
            platform_controller_projection(&request.run, job.spec.pod_template.as_ref())?;
        anyhow::ensure!(
            run_config.len() <= 1_048_576,
            "controller projection exceeds Kubernetes ConfigMap data limit"
        );
        Ok(request)
    })
}

fn validate_job(
    job: &aiperf_core::kubernetes_contracts::AIPerfJob,
    isolate_environment: bool,
) -> Result<()> {
    resolve_validated_job_request(job, isolate_environment, true).map(|_request| ())
}

fn render_kubernetes_user_files(
    run: &mut aiperf_core::config::model::BenchmarkRun,
    job: &aiperf_core::kubernetes_contracts::AIPerfJob,
) -> Result<()> {
    let Some(files) = run
        .cfg
        .artifacts
        .as_mut()
        .and_then(|artifacts| artifacts.user_files.take())
    else {
        return Ok(());
    };
    let mut context = run.variables.clone();
    context.insert(
        "epoch".to_owned(),
        serde_json::Value::String(kubernetes_epoch(job)),
    );
    context.insert(
        "job_name".to_owned(),
        serde_json::Value::String(job.metadata.name.clone()),
    );
    context.insert(
        "namespace".to_owned(),
        serde_json::Value::String(job.metadata.namespace.clone().unwrap_or_default()),
    );
    context.insert(
        "model".to_owned(),
        serde_json::Value::String(
            run.cfg
                .models
                .as_ref()
                .and_then(|models| models.items.first())
                .map(|model| model.name.clone())
                .unwrap_or_default(),
        ),
    );
    context.insert(
        "endpoint_url".to_owned(),
        serde_json::Value::String(
            run.cfg
                .endpoint
                .as_ref()
                .and_then(|endpoint| endpoint.urls.first())
                .map(|url| super::redact_url(url))
                .unwrap_or_default(),
        ),
    );
    context.insert(
        "artifact_dir".to_owned(),
        serde_json::Value::String(run.artifact_dir.display().to_string()),
    );
    let files = config::template::run_template_within_deadline(
        "Kubernetes artifacts.user_files",
        config::template::MAX_TEMPLATE_DURATION,
        move || {
            let environment = config::template::bounded_user_files_environment();
            let mut files = files;
            for file in &mut files {
                config::template::template_worker_checkpoint()?;
                if !file.content.contains("{{")
                    && !file.content.contains("{%")
                    && !file.content.contains("{#")
                {
                    continue;
                }
                file.content = config::template::render_template_with_json_context(
                    &environment,
                    &file.content,
                    &context,
                )
                .context("render Kubernetes artifacts.user_files template")?;
            }
            Ok(files)
        },
    )?;
    run.cfg
        .artifacts
        .as_mut()
        .context("canonical run artifacts")?
        .user_files = Some(files);
    Ok(())
}

fn render_kubernetes_authoring_user_files(
    authoring: &mut Value,
    job: &aiperf_core::kubernetes_contracts::AIPerfJob,
) -> Result<Option<Vec<UserFile>>> {
    let variables = authoring
        .get("variables")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let Some(benchmark) = authoring
        .get_mut("benchmark")
        .and_then(Value::as_object_mut)
    else {
        return Ok(None);
    };
    let model = benchmark
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let endpoint_url = benchmark
        .get("endpoint")
        .and_then(Value::as_object)
        .and_then(|endpoint| {
            endpoint.get("url").or_else(|| {
                endpoint
                    .get("urls")
                    .and_then(Value::as_array)
                    .and_then(|urls| urls.first())
            })
        })
        .and_then(Value::as_str)
        .map(super::redact_url)
        .unwrap_or_default();
    let Some(artifacts) = benchmark
        .get_mut("artifacts")
        .and_then(Value::as_object_mut)
    else {
        return Ok(None);
    };
    let files = if artifacts.contains_key("user_files") {
        artifacts.get_mut("user_files")
    } else {
        artifacts.get_mut("userFiles")
    };
    let Some(files) = files.and_then(Value::as_array_mut) else {
        return Ok(None);
    };
    let mut context = variables;
    context.insert(
        "epoch".to_owned(),
        serde_json::Value::String(kubernetes_epoch(job)),
    );
    context.insert(
        "job_name".to_owned(),
        serde_json::Value::String(job.metadata.name.clone()),
    );
    context.insert(
        "namespace".to_owned(),
        serde_json::Value::String(job.metadata.namespace.clone().unwrap_or_default()),
    );
    context.insert("model".to_owned(), serde_json::Value::String(model));
    context.insert(
        "endpoint_url".to_owned(),
        serde_json::Value::String(endpoint_url),
    );
    context.insert(
        "artifact_dir".to_owned(),
        serde_json::Value::String("/results".to_owned()),
    );
    let files = aiperf_workloads::resolve::options::user_files::render_user_file_entries(
        files,
        &context,
        "Kubernetes",
    )?;
    artifacts.remove("user_files");
    artifacts.remove("userFiles");
    Ok(Some(files))
}
