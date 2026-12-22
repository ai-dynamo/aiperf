// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Config-v2 normalization: the typed document decode lowered into a
//! partial canonical run, plus the user-file, records and artifact lowering.

use crate::resolve::config::document::deserialize_config_v2_document;
use crate::resolve::config::sections::{ConfigAccuracyCapture, ConfigArtifacts};
use crate::resolve::options::canonical_options::benchmark::ConfigTransport;
use crate::resolve::options::canonical_options::dataset::*;
use crate::resolve::options::canonical_options::phase::*;
use crate::resolve::options::canonical_plan::{
    ArtifactsOverlay, CanonicalOverlay, ContentServerOverlay, DocumentSection, EndpointOverlay,
    MetricsOverlay, MlflowOverlay, NetworkLatencyOverlay, OtelOverlay, PartialCanonicalRun,
    RuntimeOverlay, WandbOverlay, default_artifacts, default_endpoint,
};
use crate::resolve::options::config::shapes::{ConfigModels, ConfigSummary, ConfigUserFile};
use crate::resolve::options::config::values::normalize_http_url;
use crate::resolve::options::config::yaml_value::ConfigYamlValue;
use crate::resolve::options::user_files::{
    UserFileTemplate, resolve_user_file_format, validate_user_file_path,
};
use aiperf_core::config::authoring::value::AuthoredValue;
use aiperf_core::config::model::artifacts::Artifacts;
use aiperf_core::config::model::config::{
    DEFAULT_TRAJECTORY_START_MAX_RATIO, DEFAULT_TRAJECTORY_START_MIN_RATIO,
};
use aiperf_core::config::model::endpoint::EndpointType;
use aiperf_core::config::model::metrics::Metrics;
use aiperf_core::config::model::models::{ModelItem, Models};
use aiperf_core::config::model::transport::{DryRunConfig, Transport};
use aiperf_core::protocol::validate_trajectory_start_window;
use anyhow::Context;
use anyhow::{Result, anyhow, bail, ensure};
use serde_json::Value;

pub fn parse_config_v2_normalized(normalized: ConfigYamlValue) -> Result<PartialCanonicalRun> {
    // Provenance reads a records-confined observation view (wide recorded
    // identifiers appear as their exact decimal strings — shape, never the
    // data); the authoritative tree below keeps every digit for the typed
    // decode, the request, and the artifacts.
    let provenance_view = normalized.provenance_observation_value()?;
    parse_config_v2_normalized_with_provenance_observation(normalized, provenance_view)
}

/// Decode an already-observed tree without repeating the provenance walk.
///
/// Callers that author CLI-only values after rendering capture the observation
/// first, then pass it here so the inserted values are not attributed to YAML.
pub fn parse_config_v2_normalized_with_provenance_observation(
    normalized: ConfigYamlValue,
    provenance_view: Value,
) -> Result<PartialCanonicalRun> {
    let input_config_datasets =
        crate::resolve::options::input_config_provenance::config_datasets(&provenance_view);
    let (document, canonical_root) =
        deserialize_config_v2_document(normalized).context("decode Config-v2 YAML source")?;
    ensure!(
        document.schema_version == "2.0",
        "Config-v2 requires schemaVersion: \"2.0\""
    );
    let multi_run = match document.multi_run {
        Some(multi_run) => {
            // The document decode runs the two-stage capture finalizer to
            // surface any authoring error at every coordinate parse. The
            // resolved section is read here for the grouped seed policy; the
            // section is still never serialized into the run (profile
            // compilation extracts it from the same normalized tree with
            // decode_config_v2_multi_run_tree).
            Some(multi_run.into_multi_run("multiRun")?)
        }
        None => None,
    };
    // Grouped-run context for the root seed's absence policy
    // (`canonical_options::root::consistent_seed_fallback`): a sweep of any
    // kind, or more than one profile trial, is a grouped run whose members
    // replay identically. Captured here because the sweep envelope is removed
    // before coordinate materialization (scenario expansion) and the policy
    // must still see it.
    let grouped_seed_context =
        crate::resolve::options::canonical_options::root::GroupedSeedContext {
            consistent_seed: multi_run
                .as_ref()
                .and_then(|multi_run| multi_run.set_consistent_seed)
                .unwrap_or(true),
            grouped_run_seed: document.sweep.is_some()
                || multi_run
                    .as_ref()
                    .and_then(|multi_run| multi_run.num_runs)
                    .unwrap_or(1)
                    > 1,
        };
    let envelope_runtime = document.runtime;
    let variables = document.variables;
    let _sweep = document.sweep;
    let _plot = document.plot;
    let _no_sweep_table = document.no_sweep_table;
    // Stage two of the benchmark decode (see `ConfigBenchmarkCapture`):
    // split and decode the captured section before any field is consumed, so
    // benchmark authoring errors fail closed with leaf-precise paths after
    // the schemaVersion/multiRun envelope checks above.
    let (mut benchmark, canonical_benchmark) = document.benchmark.decode()?;
    ensure!(
        envelope_runtime.is_none() || benchmark.runtime.is_none(),
        "Config-v2 runtime may be authored either at the envelope or benchmark level, not both"
    );
    // The model/models mutex group's YAML half: exactly one of the two
    // canonical fragment fields authors the benchmark's models (the
    // pair-only group policy covers the both-authored case on the CLI side;
    // this ensure also rejects the neither-authored case).
    ensure!(
        canonical_benchmark.model.is_some() ^ canonical_benchmark.model_names.is_some(),
        "Config-v2 requires exactly one of benchmark.model or benchmark.models"
    );
    let has_finite_dataset = benchmark.dataset.is_some() ^ benchmark.datasets.is_some();
    let has_streams = benchmark.dataset_streams.is_some();
    if benchmark.dataset.is_some() && benchmark.datasets.is_some()
        || !(has_finite_dataset ^ has_streams)
    {
        return Err(DatasetAuthoringError::envelope(DatasetEnvelopeRule::Sources).into());
    }

    let mut run = PartialCanonicalRun {
        grouped_seed_context: Some(grouped_seed_context),
        yaml_phases_is_list: provenance_view
            .get("benchmark")
            .and_then(|benchmark| benchmark.get("phases"))
            .map(Value::is_array),
        ..PartialCanonicalRun::default()
    };
    run.config.input_config_datasets = input_config_datasets;
    if !variables.is_empty() {
        push_document_section(&mut run, "variables", DocumentSection::Variables(variables));
    }
    // The document root's canonical options apply onto the resolved base
    // after each authored value passes its declared canonical validator,
    // mirroring the endpoint fragment's apply below.
    let root_operations = canonical_root.apply(&mut run)?;
    run.yaml_operations.extend(root_operations);
    // The hand-written models fold keeps its decode-time validation point, reading
    // the decoded canonical fragment fields (both leaves declare
    // `apply = manual`): the fragment is borrowed by the generated apply
    // below, so the fold clones out of it. The section replays as the two
    // per-field operations the CLI flags construct: the strategy (the
    // `Detailed` form's resolved default fills an unauthored one) and the
    // items.
    if let Some(models) = canonical_benchmark
        .model_names
        .clone()
        .map(ConfigModels::into_models)
        .or_else(|| {
            canonical_benchmark.model.clone().map(|name| Models {
                strategy: Default::default(),
                items: vec![ModelItem {
                    name,
                    weight: None,
                    ..Default::default()
                }],
            })
        })
    {
        let key = if canonical_benchmark.model.is_some() {
            "benchmark.model"
        } else {
            "benchmark.models"
        };
        run.yaml_operations.extend([
            (key, CanonicalOverlay::ModelStrategy(models.strategy)),
            (key, CanonicalOverlay::ModelItems(models.items)),
        ]);
    }
    // Stage two of the endpoint decode (see `ConfigEndpointCapture`): split
    // and decode the captured section before any field is consumed, so
    // endpoint authoring errors fail closed with leaf-precise paths.
    let (endpoint_authored, endpoint_canonical) = benchmark.endpoint.decode()?;
    // The endpoint section authors YAML-layer operations onto the
    // materializer's `default_endpoint()` base. The scratch endpoint receives
    // only the union-section stores (reset-KV-cache, server profiler), which
    // the decode re-emits as their typed operations below.
    let mut endpoint = default_endpoint();
    // Oracle parity: with no authored type, a template source —
    // endpoint.template or a string extra.payload_template — selects the
    // template endpoint.
    let has_template_source = endpoint_canonical.template.is_some()
        || endpoint_authored
            .extra
            .get("payload_template")
            .is_some_and(Value::is_string);
    let endpoint_type = match endpoint_canonical.endpoint_type.as_deref() {
        // `type: auto` is refused on both surfaces: the endpoint type cannot
        // be inferred from the endpoint URL, so the reserved spelling fails
        // closed rather than silently meaning `chat`. The CLI half refuses it
        // identically through the declaration's CLI validator.
        Some("auto") => bail!(
            "{}",
            crate::resolve::options::canonical_options::endpoint::endpoint_type_auto_refusal(
                "endpoint.type"
            )
        ),
        Some(authored) => authored.to_owned(),
        // The document's implied type: template when it carries a template
        // source, the declared endpoint-type default otherwise (the same
        // owner the option's `absence` policy names, so the two cannot drift).
        None => {
            if has_template_source {
                "template".to_owned()
            } else {
                crate::resolve::options::canonical_options::endpoint::default_endpoint_type()
            }
        }
    };
    run.yaml_operations.push((
        "benchmark.endpoint.type",
        CanonicalOverlay::Endpoint(EndpointOverlay::Type(AuthoredValue::Explicit(
            EndpointType(endpoint_type.clone()),
        ))),
    ));
    let is_dry_run = endpoint_canonical.dry_run.is_some();
    // A set SageMaker endpoint name derives the runtime URL at materialize
    // (the derivation owns the region requirement and host math), so the
    // YAML surface needs no `url`/`urls` for it — the oracle's
    // `_apply_sagemaker_before_validation` fills `urls` ahead of its
    // required-field check the same way. And its missing-name message beats
    // that check when the sagemaker transport is selected with neither a
    // name nor an explicit path, so the fold reproduces both arms. The
    // selection routes through the endpoint leaf (the oracle's surface) or
    // the native-only root `benchmark.transport`; both name the missing
    // flag rather than the bare urls requirement.
    let sagemaker_derives_url = endpoint_canonical
        .sagemaker
        .as_ref()
        .and_then(|sagemaker| sagemaker.endpoint_name.as_deref())
        .is_some_and(|name| !name.is_empty());
    let sagemaker_missing_name = !sagemaker_derives_url
        && (endpoint_canonical.transport.as_deref() == Some("sagemaker")
            || matches!(
                canonical_benchmark.transport,
                Some(ConfigTransport::SageMaker)
            ))
        && endpoint_canonical.path.is_none();
    let urls = match (
        endpoint_canonical.url.as_deref(),
        endpoint_canonical.urls.as_deref(),
    ) {
        // Singular `url: auto` authors detection, exactly like `--url auto`.
        (Some("auto"), None) => AuthoredValue::Auto,
        (Some(url), None) => AuthoredValue::Explicit(vec![normalize_http_url(url)]),
        // The plural wins whenever it is authored and non-empty: the
        // capture's url→urls hoist (the oracle's
        // `normalize_before_validation`) has
        // already dropped a co-authored singular, and a list-valued singular
        // arrives here as `urls` too.
        (_, Some(urls)) if !urls.is_empty() => {
            AuthoredValue::Explicit(urls.iter().map(|url| normalize_http_url(url)).collect())
        }
        // An authored-but-empty `urls` rejects (the oracle's
        // `min_length=1`), including the both-authored case whose dropped
        // singular left an empty list.
        (_, Some(_)) => bail!("Config-v2 endpoint.urls must not be empty"),
        // The analytic dry_run transport opens no sockets; the engine derives
        // the reported identity from the transport mode, so no URL is authored
        // or dialed.
        (None, None) if is_dry_run => AuthoredValue::Explicit(Vec::new()),
        (None, None) if sagemaker_derives_url => AuthoredValue::Explicit(Vec::new()),
        (None, None) if sagemaker_missing_name => {
            bail!("{}", aiperf_core::config::sagemaker::MISSING_ENDPOINT_NAME)
        }
        (None, None) => bail!("Config-v2 endpoint requires url or urls"),
    };
    run.yaml_operations.push((
        if endpoint_canonical.url.is_some() {
            "benchmark.endpoint.url"
        } else {
            "benchmark.endpoint.urls"
        },
        CanonicalOverlay::Endpoint(EndpointOverlay::Urls(urls)),
    ));
    // The engine maps 0 to no total timeout (seconds_to_optional_ns),
    // matching the oracle's "0 = no timeout"; the stricter CLI flag requires
    // a positive value. The generated fragment validates each authored value
    // with the option's declared canonical validator before applying it.
    run.yaml_operations
        .extend(endpoint_canonical.apply(&mut endpoint)?);
    // The chat-only gate reads the document's authored values, so it runs
    // after the canonical apply validated `uuid_and_strip`.
    let uuid_and_strip = endpoint_canonical.uuid_and_strip.unwrap_or(false);
    ensure!(
        !uuid_and_strip || endpoint_type == "chat",
        "endpoint.uuid_and_strip is only supported by the chat endpoint"
    );
    // An authored `false` is an operation too: it disables the hook.
    if endpoint_canonical.reset_kv_cache.is_some() {
        run.yaml_operations.push((
            "benchmark.endpoint.resetKvCache",
            CanonicalOverlay::Endpoint(EndpointOverlay::ResetKvCache(
                endpoint.reset_kv_cache.take(),
            )),
        ));
    }
    if endpoint_canonical.server_profiler.is_some() {
        run.yaml_operations.push((
            "benchmark.endpoint.serverProfiler",
            CanonicalOverlay::Endpoint(EndpointOverlay::ServerProfiler(
                endpoint.server_profiler.take(),
            )),
        ));
    }
    if !endpoint_authored.headers.is_empty() {
        run.yaml_operations.push((
            "benchmark.endpoint.headers",
            CanonicalOverlay::Endpoint(EndpointOverlay::Headers(endpoint_authored.headers)),
        ));
    }
    // The `template` section is `apply = manual`: the generated fragment
    // decoded and validated it, and this fold owns the store onto the
    // wire's separate top-level fields.
    if let Some(template) = &endpoint_canonical.template {
        // The schema's TemplateConfig.responseField defaults to "text"; the
        // engine treats "text" as the implicit default (template.rs). The
        // generated accessor reads the declaration-owned default.
        run.yaml_operations.push((
            "benchmark.endpoint.template",
            CanonicalOverlay::Endpoint(EndpointOverlay::Template {
                body: template.body.clone(),
                response_field: template.response_field_or_default(),
            }),
        ));
    }
    // The `sagemaker` section is `apply = manual`: the generated fragment
    // decoded it, and this fold stores the routing group onto the typed
    // endpoint. The materialize-time derivation owns everything a set
    // endpoint name implies (transport fill, URL derivation, SigV4 default).
    if let Some(sagemaker) = &endpoint_canonical.sagemaker {
        run.yaml_operations.push((
            "benchmark.endpoint.sagemaker",
            CanonicalOverlay::Endpoint(EndpointOverlay::SageMaker(
                aiperf_core::model::exchange::endpoint::SageMakerRouting {
                    endpoint_name: sagemaker.endpoint_name.clone(),
                    target_model: sagemaker.target_model.clone(),
                    inference_component_name: sagemaker.inference_component_name.clone(),
                    target_variant: sagemaker.target_variant.clone(),
                },
            )),
        ));
    }
    // The endpoint-level transport plugin id is validated by its declared
    // canonical validator (`validate_endpoint_transport`) inside the
    // generated apply above — the base's post-fold ensure moves to that
    // position. The value stays on the canonical fragment for the
    // contradiction check and the sagemaker routing against
    // `benchmark.transport` below.
    let endpoint_transport = endpoint_canonical.transport.clone();
    if !endpoint_authored.extra.is_empty() {
        run.yaml_operations.push((
            "benchmark.endpoint.extra",
            CanonicalOverlay::Endpoint(EndpointOverlay::Extra(endpoint_authored.extra)),
        ));
    }
    // The tokenizer operation leaf's per-field fold: every authored field
    // routes into the `PartialTokenizer` authored slots (never the typed
    // config slot — that stays the protocol-v2 typed-run path's alone), so
    // `tokenizer.name: auto` fires detection with evidence at
    // materialization, consistent with the CLI token. Only authored fields
    // push; an omitted member stays Absent and materializes the
    // declaration-owned default (`default_tokenizer`), and a nameless
    // section still takes the primary-model derivation exactly like the hand
    // store's `None` name (an Absent name slot with no typed config slot
    // resolves the same way).
    if let Some(tokenizer) = canonical_benchmark.tokenizer.clone() {
        if let Some(name) = tokenizer.name {
            let name = if name == "auto" {
                AuthoredValue::Auto
            } else {
                AuthoredValue::Explicit(Some(name))
            };
            run.yaml_operations.push((
                "benchmark.tokenizer.name",
                CanonicalOverlay::TokenizerName(name),
            ));
        }
        if let Some(revision) = tokenizer.revision {
            run.yaml_operations.push((
                "benchmark.tokenizer.revision",
                CanonicalOverlay::TokenizerRevision(revision),
            ));
        }
        if let Some(trust_remote_code) = tokenizer.trust_remote_code {
            run.yaml_operations.push((
                "benchmark.tokenizer.trustRemoteCode",
                CanonicalOverlay::TokenizerTrustRemoteCode(trust_remote_code),
            ));
        }
        if let Some(apply_chat_template) = tokenizer.apply_chat_template {
            run.yaml_operations.push((
                "benchmark.tokenizer.applyChatTemplate",
                CanonicalOverlay::TokenizerApplyChatTemplate(apply_chat_template),
            ));
        }
        if let Some(server_url) = tokenizer.server_url {
            run.yaml_operations.push((
                "benchmark.tokenizer.serverUrl",
                CanonicalOverlay::TokenizerServerUrl(AuthoredValue::Explicit(Some(server_url))),
            ));
        }
    }
    // Each arm also names the document key that authored the transport.
    let (transport_key, transport) = match (
        canonical_benchmark.transport.clone(),
        endpoint_canonical.dry_run,
    ) {
        (Some(_), Some(_)) => {
            bail!(
                "Config-v2 accepts exactly one of benchmark.transport or benchmark.endpoint.dryRun"
            )
        }
        (Some(transport), None) => {
            // `endpoint.transport` is the oracle's transport home; native
            // keeps selection at `benchmark.transport`, so the leaf is a
            // consistency check when both are authored (and a routing
            // source in the `(None, None)` arm below). The leaf's declared
            // validator gates the spelling to the shipped ids; anything
            // else fails closed as a contradiction.
            let consistent = match endpoint_transport.as_deref() {
                None => true,
                Some("http") => matches!(transport, ConfigTransport::Http),
                Some("sagemaker") => matches!(transport, ConfigTransport::SageMaker),
                Some(_) => false,
            };
            ensure!(
                consistent,
                "endpoint.transport = \"{}\" contradicts benchmark.transport",
                endpoint_transport.as_deref().unwrap_or_default()
            );
            let key = if endpoint_transport.is_some() {
                "benchmark.transport, benchmark.endpoint.transport"
            } else {
                "benchmark.transport"
            };
            (key, AuthoredValue::Explicit(transport.into_transport()))
        }
        (None, Some(dry_run)) => {
            // An endpoint.transport = "http" alongside dryRun is not a
            // contradiction: the schema's dryRun description licenses
            // overriding the endpoint's transport, so dry_run wins. The
            // generated fragment already validated each authored member
            // (the schema's DryRunSettings bounds) in the canonical apply
            // above; the fold owns only the cross-owner store.
            ensure!(
                endpoint_transport.as_deref() != Some("sagemaker"),
                "endpoint.transport = \"sagemaker\" contradicts benchmark.endpoint.dryRun"
            );
            let transport = AuthoredValue::Explicit(Transport::DryRun(Box::new(DryRunConfig {
                ttft_ms: dry_run.ttft_ms,
                itl_ms: dry_run.itl_ms,
                ttft_per_isl_token_ms: dry_run.ttft_per_isl_token_ms,
                ttft_concurrency_quad_ms: dry_run.ttft_concurrency_quad_ms,
                itl_per_osl_token_ms: dry_run.itl_per_osl_token_ms,
                itl_concurrency_lin_ms: dry_run.itl_concurrency_lin_ms,
                ttft_jitter_cv: dry_run.ttft_jitter_cv,
                itl_jitter_cv: dry_run.itl_jitter_cv,
                seed: dry_run.seed,
                latency_model: dry_run.latency_model,
                kv_utilization: dry_run.kv_utilization,
                clock: dry_run.clock,
                // Not part of the schema's DryRunSettings authoring surface.
                virtual_workers: None,
            })));
            let key = if endpoint_transport.is_some() {
                "benchmark.endpoint.dryRun, benchmark.endpoint.transport"
            } else {
                "benchmark.endpoint.dryRun"
            };
            (key, transport)
        }
        // The routed sagemaker leaf: the oracle keeps transport selection on
        // the endpoint, so `endpoint.transport: sagemaker` authors the
        // benchmark transport when nothing else does.
        (None, None) if endpoint_transport.as_deref() == Some("sagemaker") => (
            "benchmark.endpoint.transport",
            AuthoredValue::Explicit(Transport::SageMaker),
        ),
        // The same leaf's conflict surface: `endpoint.transport: http` with
        // a set SageMaker endpoint name is the oracle's transport-conflict
        // rejection (its endpoint config owns selection outright). Route it
        // as explicit so the derivation's conflict check fires; an `Absent`
        // here would let the derivation's fill silently discard the authored
        // value.
        //
        // `http` is explicit in every case, not only alongside a SageMaker
        // name: the oracle detects the transport from the URL scheme only
        // `if not model_endpoint.transport`, so an authored
        // `endpoint.transport: http` must stop detection. An `Absent` here
        // would let a `grpc://` or `ws://` URL select a different transport
        // than the one the user wrote.
        (None, None) if endpoint_transport.as_deref() == Some("http") => (
            "benchmark.endpoint.transport",
            AuthoredValue::Explicit(Transport::Http),
        ),
        // An `endpoint.transport` the arms above do not route is still
        // authored: its operation leaves selection to detection.
        (None, None) => ("benchmark.endpoint.transport", AuthoredValue::Absent),
    };
    if !matches!(transport, AuthoredValue::Absent) || endpoint_transport.is_some() {
        run.yaml_operations
            .push((transport_key, CanonicalOverlay::Transport(transport)));
    }
    if let Some(capture) = benchmark.otel {
        // Two-stage section decode (see `ConfigOtelCapture`): the required
        // `metricsUrl` presence gate inside keeps the hand-written decoder's
        // exact failure.
        let (otel, canonical) = capture.decode()?;
        // The section, its plain leaves, and the constructor-owned and
        // hand-decoded leaves all ride the YAML layer; the scratch sink only
        // receives the constructor-owned leaf's decoded value.
        let mut sink = crate::resolve::options::canonical_plan::otel_sink_default();
        let operations = canonical.apply(&mut sink)?;
        run.yaml_operations.push((
            "benchmark.otel",
            CanonicalOverlay::OtelField(OtelOverlay::Section),
        ));
        run.yaml_operations.extend(operations);
        if canonical.stream_metrics_enabled.is_some() {
            run.yaml_operations.push((
                "benchmark.otel.streamMetricsEnabled",
                CanonicalOverlay::OtelField(OtelOverlay::StreamMetricsEnabled(
                    sink.stream_metrics_enabled,
                )),
            ));
        }
        if !otel.resource_attributes.is_empty() {
            run.yaml_operations.push((
                "benchmark.otel.resourceAttributes",
                CanonicalOverlay::OtelField(OtelOverlay::ResourceAttributes(
                    otel.resource_attributes,
                )),
            ));
        }
    }
    if let Some(capture) = benchmark.wandb {
        let (_wandb, canonical) = capture.decode()?;
        let mut sink = crate::resolve::options::canonical_plan::wandb_sink_default();
        let operations = canonical.apply(&mut sink)?;
        // Every accepted key is canonical-owned, so the regular side is
        // empty. The grouped online/syncUrl/project policy keeps the
        // hand-written `ConfigWandb::into_export` checks and messages
        // verbatim against the document's sink (the YAML operations
        // replayed onto the scratch sink).
        for (_, overlay) in &operations {
            if let CanonicalOverlay::WandbField(WandbOverlay::Field(op)) = overlay {
                op.clone().apply(&mut sink);
            }
        }
        ensure!(
            !sink.online || sink.sync_url.is_none(),
            "benchmark.wandb.online cannot be combined with benchmark.wandb.syncUrl"
        );
        ensure!(
            !sink.online
                || sink
                    .project
                    .as_deref()
                    .is_some_and(|project| !project.trim().is_empty()),
            "benchmark.wandb.online requires a nonempty benchmark.wandb.project"
        );
        run.yaml_operations.push((
            "benchmark.wandb",
            CanonicalOverlay::WandbField(WandbOverlay::Section),
        ));
        run.yaml_operations.extend(operations);
    }
    if let Some(capture) = benchmark.mlflow {
        let (mlflow, canonical) = capture.decode()?;
        // Absence (or an explicit null) of the required tracking URI fails
        // here; a present but trim-empty value fails in the generated apply's
        // declared validator — both with the hand-written `into_export`
        // message.
        ensure!(
            canonical.tracking_uri.as_ref().is_some_and(Option::is_some),
            "benchmark.mlflow requires a non-empty trackingUri"
        );
        let mut sink = crate::resolve::options::canonical_plan::mlflow_sink_default();
        let operations = canonical.apply(&mut sink)?;
        // `artifactGlobs` is canonical-owned: the generated apply already
        // assigned the raw list to the sink. The hand-owned per-entry
        // trim/reject-empty transform runs here, after the canonical apply,
        // keeping the exact `into_export` message and first-error order. The
        // tracking URI, experiment, and run name carry their trim/trim-drop
        // transforms on their declarations, so the generated apply already
        // stored their final forms.
        sink.artifact_globs = std::mem::take(&mut sink.artifact_globs)
            .into_iter()
            .map(|value| {
                let value = value.trim();
                ensure!(
                    !value.is_empty(),
                    "benchmark.mlflow.artifactGlobs entries cannot be empty"
                );
                Ok(value.to_owned())
            })
            .collect::<Result<Vec<_>>>()?;
        run.yaml_operations.push((
            "benchmark.mlflow",
            CanonicalOverlay::MlflowField(MlflowOverlay::Section),
        ));
        run.yaml_operations.extend(operations);
        if canonical.artifact_globs.is_some() {
            run.yaml_operations.push((
                "benchmark.mlflow.artifactGlobs",
                CanonicalOverlay::MlflowField(MlflowOverlay::ArtifactGlobs(sink.artifact_globs)),
            ));
        }
        if !mlflow.tags.is_empty() {
            run.yaml_operations.push((
                "benchmark.mlflow.tags",
                CanonicalOverlay::MlflowField(MlflowOverlay::Tags(mlflow.tags)),
            ));
        }
    }
    // The generated metrics fragment validates each authored value with the
    // option's declared canonical validator: plain leaves become YAML-layer
    // field operations, and the section leaves still apply onto the
    // resolved base.
    // The generated metrics fragment validates each authored value with the
    // option's declared canonical validator: plain leaves become YAML-layer
    // field operations, and the grouped `steadyState` section leaves ride
    // their own per-field operations below (a present section materializes
    // the declared section default first, exactly like the deleted
    // whole-section install's grouped apply).
    if let Some(canonical) = benchmark.metrics {
        let steady_state = canonical.steady_state.clone();
        let mut metrics = Metrics::default();
        run.yaml_operations.extend(canonical.apply(&mut metrics)?);
        if let Some(steady_state) = steady_state {
            run.yaml_operations.push((
                "benchmark.metrics.steadyState",
                CanonicalOverlay::MetricsField(MetricsOverlay::SteadyStateSection),
            ));
            if let Some(enabled) = steady_state.enabled {
                run.yaml_operations.push((
                    "benchmark.metrics.steadyState.enabled",
                    CanonicalOverlay::MetricsField(MetricsOverlay::SteadyStateEnabled(enabled)),
                ));
            }
            if let Some(fraction) = steady_state.fraction {
                run.yaml_operations.push((
                    "benchmark.metrics.steadyState.fraction",
                    CanonicalOverlay::MetricsField(MetricsOverlay::SteadyStateFraction(fraction)),
                ));
            }
            if let Some(hybrid_latency) = steady_state.hybrid_latency {
                run.yaml_operations.push((
                    "benchmark.metrics.steadyState.hybridLatency",
                    CanonicalOverlay::MetricsField(MetricsOverlay::SteadyStateHybridLatency(
                        hybrid_latency,
                    )),
                ));
            }
        }
    }
    if !benchmark.slos.is_empty() {
        run.yaml_operations.push((
            "benchmark.slos",
            CanonicalOverlay::MetricsField(MetricsOverlay::Slos(benchmark.slos)),
        ));
    }
    ensure!(
        benchmark.phases.is_none() || (benchmark.profiling.is_none() && benchmark.warmup.is_none()),
        "benchmark.phases conflicts with benchmark.profiling/benchmark.warmup"
    );
    // Hoist the oracle's per-phase agentic knobs to their native run-level
    // homes before the dataset window and run.config assignments consume
    // them.
    let phases_key = match (
        benchmark.phases.is_some(),
        benchmark.warmup.is_some(),
        benchmark.profiling.is_some(),
    ) {
        (false, true, true) => "benchmark.warmup, benchmark.profiling",
        (false, true, false) => "benchmark.warmup",
        (false, false, true) => "benchmark.profiling",
        _ => "benchmark.phases",
    };
    let phase_items = decode_phase_items(
        benchmark.phases.take(),
        benchmark.warmup.take(),
        benchmark.profiling.take(),
    )?;
    let phase_knobs = PhaseAgenticKnobs::collect(phase_items.iter().map(|(item, _)| item))?;
    // The root key, the retired per-phase knob, and the `dataset.synthesis`
    // key all name one semantic window. Merge the root/phase spellings first
    // and reconcile with the dataset spelling inside the finite
    // branch; the effective pair is then hoisted to
    // `run.config.trajectory_start_*` so the canonical planner projects one
    // completed window onto every dataset whose replay reads one.
    // The root spellings decode into the canonical fragment: the
    // hand-written merge keeps reading the decoded fields at its decode-time
    // validation point, so the three-spelling conflict policy and its verbatim
    // messages are unchanged. Only validation remains here — the values
    // derive at materialization through the declared
    // `derived(PhaseAgenticKnobs::collect)` absence policy.
    let root_authored_window = (
        canonical_benchmark.trajectory_start_min_ratio.is_some(),
        canonical_benchmark.trajectory_start_max_ratio.is_some(),
    );
    let phase_authored_window = (
        phase_knobs.trajectory_start_min_ratio.is_some(),
        phase_knobs.trajectory_start_max_ratio.is_some(),
    );
    let mut trajectory_window = (
        merge_phase_knob(
            "trajectoryStartMinRatio",
            canonical_benchmark.trajectory_start_min_ratio,
            phase_knobs.trajectory_start_min_ratio,
        )?,
        merge_phase_knob(
            "trajectoryStartMaxRatio",
            canonical_benchmark.trajectory_start_max_ratio,
            phase_knobs.trajectory_start_max_ratio,
        )?,
    );
    // Root-vs-phase agreement for the burst knob; its value derives at
    // materialization like the window bounds.
    let _ = merge_phase_knob(
        "burstPhaseStarts",
        canonical_benchmark.burst_phase_starts,
        phase_knobs.burst_phase_starts,
    )?;
    let _ = merge_phase_knob(
        "finiteReplay",
        canonical_benchmark.finite_replay,
        phase_knobs.finite_replay,
    )?;
    // The single dataset's `ignoreTraceDelays` authors the same run-level
    // wire field as the root key; the enforced single-dataset envelope makes
    // the hoist unambiguous. It is read before the dataset items move into
    // their overlay and merged with the root spelling after the branch.
    let mut dataset_ignore_trace_delays = None;
    if has_finite_dataset {
        let datasets_key = if benchmark.datasets.is_some() {
            "benchmark.datasets"
        } else {
            "benchmark.dataset"
        };
        let authored = match benchmark.datasets {
            // Oracle parity: the plural form is a single-entry list whose
            // entry requires a non-empty `name` (`max_length=1`, normalized by
            // the single-dataset-list normalizer).
            Some(list) => {
                if list.len() != 1 {
                    return Err(
                        DatasetAuthoringError::envelope(DatasetEnvelopeRule::ListLength).into(),
                    );
                }
                if !list[0].name.as_deref().is_some_and(|name| !name.is_empty()) {
                    return Err(DatasetAuthoringError::envelope(DatasetEnvelopeRule::Name).into());
                }
                list
            }
            None => vec![
                benchmark
                    .dataset
                    .ok_or_else(|| DatasetAuthoringError::envelope(DatasetEnvelopeRule::Sources))?,
            ],
        };
        let authored = authored
            .into_iter()
            .map(|yaml| {
                let mut item = PartialDataset::default();
                yaml.apply(&mut item)?;
                Ok(item)
            })
            .collect::<Result<Vec<_>>>()?;
        // `dataset.synthesis.trajectoryStart*Ratio` is the third spelling of
        // the same window: where two spellings both author a bound they must
        // agree, and the refusal names the spelling that authored each side.
        let synthesis_window = authored[0]
            .synthesis
            .explicit()
            .map(|synthesis| {
                (
                    synthesis.trajectory_start_min_ratio,
                    synthesis.trajectory_start_max_ratio,
                )
            })
            .unwrap_or((None, None));
        for (key, hoisted, authored) in [
            (
                "trajectory_start_min_ratio",
                trajectory_window.0,
                synthesis_window.0,
            ),
            (
                "trajectory_start_max_ratio",
                trajectory_window.1,
                synthesis_window.1,
            ),
        ] {
            if let (Some(hoisted), Some(authored)) = (hoisted, authored) {
                ensure!(
                    hoisted == authored,
                    "benchmark.{key} conflicts with benchmark.dataset.synthesis.{key}"
                );
            }
        }
        let min_spelling = if root_authored_window.0 {
            "benchmark.trajectory_start_min_ratio"
        } else if phase_authored_window.0 {
            "trajectoryStartMinRatio"
        } else {
            "benchmark.dataset.synthesis.trajectory_start_min_ratio"
        };
        let max_spelling = if root_authored_window.1 {
            "benchmark.trajectory_start_max_ratio"
        } else if phase_authored_window.1 {
            "trajectoryStartMaxRatio"
        } else {
            "benchmark.dataset.synthesis.trajectory_start_max_ratio"
        };
        trajectory_window = (
            trajectory_window.0.or(synthesis_window.0),
            trajectory_window.1.or(synthesis_window.1),
        );
        validate_authored_trajectory_window(
            trajectory_window.0.map(|value| (min_spelling, value)),
            trajectory_window.1.map(|value| (max_spelling, value)),
        )?;
        let has_trajectory_window = trajectory_window.0.is_some() || trajectory_window.1.is_some();
        dataset_ignore_trace_delays = authored
            .iter()
            .find_map(|dataset| dataset.ignore_trace_delays.explicit().copied());
        // The items lower at materialization (`lower_dataset_items`); the
        // decoder lowers them once here only to report the document's
        // dataset errors in decode order, under the parse context.
        crate::resolve::options::canonical_options::dataset::lower_dataset_items(
            &authored,
            has_trajectory_window,
            uuid_and_strip,
        )
        .map_err(|error| {
            crate::resolve::options::canonical_options::dataset::DatasetAuthoringError::from_lowering(
                error,
                0,
                datasets_key == "benchmark.datasets",
            )
            .for_item(&authored[0])
        })?;
        run.yaml_operations.push((
            datasets_key,
            CanonicalOverlay::DatasetItems {
                items: authored,
                has_trajectory_window,
                uuid_and_strip,
            },
        ));
    } else {
        // No dataset door exists here, so only the root key and the retired
        // per-phase knob can have authored the window.
        validate_authored_trajectory_window(
            trajectory_window.0.map(|value| {
                (
                    if root_authored_window.0 {
                        "benchmark.trajectory_start_min_ratio"
                    } else {
                        "trajectoryStartMinRatio"
                    },
                    value,
                )
            }),
            trajectory_window.1.map(|value| {
                (
                    if root_authored_window.1 {
                        "benchmark.trajectory_start_max_ratio"
                    } else {
                        "trajectoryStartMaxRatio"
                    },
                    value,
                )
            }),
        )?;
    }
    // Both authoring homes name the same run-level wire field. A document
    // that authors the root key and the dataset key together must agree;
    // otherwise the root spelling wins only when the dataset is silent.
    if let (Some(root), Some(dataset)) = (
        canonical_benchmark.ignore_trace_delays,
        dataset_ignore_trace_delays,
    ) {
        ensure!(
            root == dataset,
            "benchmark.ignore_trace_delays conflicts with \
             benchmark.dataset.ignore_trace_delays"
        );
    }
    if let Some(ignore) = canonical_benchmark
        .ignore_trace_delays
        .or(dataset_ignore_trace_delays)
    {
        push_document_section(
            &mut run,
            "benchmark.ignoreTraceDelays",
            DocumentSection::IgnoreTraceDelays(ignore),
        );
    }
    if let Some(streams) = benchmark.dataset_streams {
        push_document_section(
            &mut run,
            "benchmark.dataset_streams",
            DocumentSection::DatasetStreams(streams.into_dataset_streams()),
        );
    }
    if let Some(shadow) = benchmark.shadow_replay {
        push_document_section(
            &mut run,
            "benchmark.shadow_replay",
            DocumentSection::ShadowReplay(shadow),
        );
    }

    ensure!(
        !phase_items.is_empty(),
        "Config-v2 requires benchmark phases"
    );
    // The items lower at materialization (`lower_phase_items`), where the
    // first-phase seamless refusal and the scenario timing defaults apply;
    // the decoder lowers them once here only to report the document's phase
    // errors in decode order, under the parse context.
    crate::resolve::options::canonical_options::phase::lower_phase_items(
        &phase_items,
        canonical_benchmark.scenario.as_deref(),
    )?;
    run.yaml_operations.push((
        phases_key,
        CanonicalOverlay::PhaseItems {
            items: phase_items,
            scenario: canonical_benchmark.scenario.clone(),
        },
    ));
    // The mutex ensure at parse guarantees at most one placement authored the
    // section, so the surviving capture can name its own decode path.
    let runtime_section = if envelope_runtime.is_some() {
        "runtime"
    } else {
        "benchmark.runtime"
    };
    let runtime_benchmark_placed = envelope_runtime.is_none() && benchmark.runtime.is_some();
    if let Some((runtime, operations)) = envelope_runtime
        .or(benchmark.runtime)
        .map(|capture| capture.into_runtime(runtime_section))
        .transpose()?
    {
        // The hand-owned `workersMax` remainder rides a per-field operation;
        // the generated fragment's plain leaves already ride theirs, and the
        // materializer's `Runtime::default` is the base the deleted
        // whole-section install carried (an unauthored `workersMax` stores
        // the default `None` either way). Provenance parity: the generated
        // leaf operations key off the envelope prefix (`runtime.*`), so a
        // benchmark-placed section keeps a presence marker under the deleted
        // install's `benchmark.runtime` key (the envelope placement's leaves
        // project through their own keys, as before).
        if runtime_benchmark_placed {
            run.yaml_operations.push((
                "benchmark.runtime",
                CanonicalOverlay::RuntimeField(RuntimeOverlay::Section),
            ));
        }
        if let Some(workers_max) = runtime.workers_max {
            run.yaml_operations.push((
                "benchmark.runtime.workersMax",
                CanonicalOverlay::RuntimeField(RuntimeOverlay::WorkersMax(workers_max)),
            ));
        }
        run.yaml_operations.extend(operations);
    }
    if let Some((_accuracy, operations)) = benchmark
        .accuracy
        .map(ConfigAccuracyCapture::into_accuracy)
        .transpose()?
    {
        run.yaml_operations.extend(operations);
    }
    if let Some(agent) = benchmark.agent {
        push_document_section(
            &mut run,
            "benchmark.agent",
            DocumentSection::Agent(agent.into_agent()),
        );
    }
    if let Some(agentx_fast) = benchmark.agentx_fast {
        // The gated leaf rides the same generated field operation its CLI
        // switch constructs (a RootNode CLI-slot store, one layer down).
        run.yaml_operations.push((
            "benchmark.agentxFast",
            CanonicalOverlay::Benchmark(
                crate::resolve::options::canonical_options::benchmark::BenchmarkOp::AgentxFast(
                    agentx_fast,
                ),
            ),
        ));
    }
    // The benchmark owner's canonical options (`replay_engine`,
    // `unsafe_override`, `scenario`, and the `metadata` section) apply onto
    // the resolved base after each authored value passes its declared
    // canonical validator, in declaration order, assigning the RootNode
    // fields' `config` slots. The `model`/`models` pair and the
    // trajectory-window and burst scalars declare `apply = manual`: the
    // generated apply validates them only, and the hand-written folds above
    // already read the decoded fragment fields.
    run.yaml_operations
        .extend(canonical_benchmark.apply(&mut run.config)?);
    if let Some(authored) = benchmark.artifacts {
        // Stage two of the artifacts decode (see `ConfigArtifactsCapture`):
        // split and decode the captured section before any field is consumed,
        // so artifacts authoring errors fail closed with leaf-precise paths.
        let (authored, canonical) = authored.decode()?;
        // `dir` decodes into the canonical fragment now: the generated apply
        // validates it (`apply = manual`) and the hand store below reads the
        // fragment field. Its wire target is the run-level artifact root.
        if let Some(dir) = canonical.dir.clone() {
            run.yaml_operations.push((
                "benchmark.artifacts.dir",
                CanonicalOverlay::ArtifactDir(dir),
            ));
        }
        // Preserve the authored `exportOutputsJson` bool past the eager
        // path-presence resolution in `config_artifacts`: an authored value
        // folds as a config-sourced overlay before any CLI overlay, so a
        // later `--export-level raw` implication cannot re-enable an authored
        // `false`, while an explicit CLI flag still overrides it.
        let authored_outputs_json = authored.export_outputs_json;
        // The explicitly selected profile artifact contract folds as a
        // config-sourced overlay before any CLI overlay, so a later
        // `--profile-artifact-contract` wins; the hand field already decoded
        // the closed set with explicit-null rejection.
        let authored_profile_contract = authored.profile_contract;
        // `prefix` folds as a config-sourced overlay reusing the CLI
        // normalization path; a later `--profile-export-prefix` still wins.
        // The key decodes into the canonical fragment now: the generated
        // apply validates it (`apply = manual`) and the hand push below
        // reads the fragment field.
        let authored_prefix = canonical.profile_export_prefix.clone();
        // `exportLevel` folds as the same config-sourced overlay the CLI
        // pushes, after the stem so derived names follow an authored prefix.
        let authored_export_level = canonical.export_level.clone();
        // `summary` gates the aiperf-v1 summary JSON (the CSV summary is
        // emitted regardless, matching the Python oracle); `sliceDuration`
        // feeds the same typed metrics field as `--slice-duration`, which a
        // CLI overlay still overrides. Both decode into the canonical
        // fragment now (manual leaves): the `summary: true`
        // rejection stays in the hand `summary_json_enabled` fold, and the
        // slice window's positivity rule keeps its verbatim prefix below.
        let summary_json = canonical
            .summary
            .as_ref()
            .map(ConfigSummary::summary_json_enabled)
            .transpose()?;
        let slice_duration_seconds = canonical
            .slice_duration
            .as_ref()
            .map(|duration| duration.to_positive_seconds("Config-v2 artifacts.sliceDuration"))
            .transpose()?;
        // `user_files` decodes into the canonical fragment too (the element
        // struct stays hand-owned); the per-entry validation and the store
        // keep their decode-time validation point.
        if let Some(files) = &canonical.user_files {
            push_document_section(
                &mut run,
                "benchmark.artifacts.userFiles",
                DocumentSection::UserFileTemplates(lower_config_user_files(files.clone())?),
            );
        }
        // The hand-written side resolves the derived paths and folded fields
        // first; the canonical fragment then applies onto that resolved base
        // after each authored value passes its declared canonical validator,
        // mirroring the endpoint fragment's apply. `records` is a
        // manual operation leaf on the fragment: its fold clears the
        // default records path first, then dispatches per format.
        let artifacts_raw = authored.raw;
        let mut artifacts = config_artifacts(authored)?;
        if let Some(records) = &canonical.records {
            records.apply(&mut artifacts)?;
        }
        run.yaml_operations.extend(canonical.apply(&mut artifacts)?);
        push_document_section(
            &mut run,
            "benchmark.artifacts",
            DocumentSection::Artifacts(artifacts),
        );
        // The hand-owned `raw` toggle rides the stack beside the
        // `exportOutputsJson` bool (same double-carry: the install's resolved
        // base keeps the value, the operation keeps it explicit past a later
        // CLI export-root replacement).
        run.yaml_operations.push((
            "benchmark.artifacts.raw",
            CanonicalOverlay::ArtifactsField(ArtifactsOverlay::Raw(artifacts_raw)),
        ));
        // Route the summary gate through a config-sourced export field
        // overlay (applied after the export root resolves) so a CLI
        // export-root replacement such as `--otel-url` cannot silently
        // re-enable an authored `summary: false`.
        if let Some(enabled) = summary_json {
            push_document_section(
                &mut run,
                "benchmark.artifacts.summary",
                DocumentSection::GenaiPerfJson(enabled),
            );
        }
        if let Some(seconds) = slice_duration_seconds {
            run.yaml_operations.push((
                "benchmark.artifacts.sliceDuration",
                CanonicalOverlay::MetricsField(MetricsOverlay::SliceDurationSeconds(seconds)),
            ));
        }
        if let Some(enabled) = authored_outputs_json {
            run.yaml_operations.push((
                "benchmark.artifacts.exportOutputsJson",
                CanonicalOverlay::ArtifactsField(ArtifactsOverlay::OutputsJson(enabled)),
            ));
        }
        if let Some(contract) = authored_profile_contract {
            run.yaml_operations.push((
                "benchmark.artifacts.profile_contract",
                CanonicalOverlay::ArtifactsField(ArtifactsOverlay::ProfileContract(
                    contract.as_str().to_owned(),
                    "artifacts.profile_contract",
                )),
            ));
        }
        if let Some(prefix) = authored_prefix {
            run.yaml_operations.push((
                "benchmark.artifacts.prefix",
                // Config-v2 authoring: the oracle's CLI-only absolute-prefix
                // reduction does not apply, so this variant runs the shared
                // stem rules without reducing and rejects an absolute prefix.
                // The oracle accepts one and writes outside the artifact
                // directory; the rejection is a deliberate fail-closed
                // divergence.
                CanonicalOverlay::ArtifactsField(ArtifactsOverlay::ConfigProfileExportPrefix(
                    prefix,
                    "artifacts.prefix",
                )),
            ));
        }
        if let Some(level) = authored_export_level {
            ensure!(
                matches!(level.as_str(), "summary" | "records" | "raw"),
                "Config-v2 artifacts.exportLevel must be one of: summary, records, raw"
            );
            run.yaml_operations.push((
                "benchmark.artifacts.exportLevel",
                CanonicalOverlay::ArtifactsField(ArtifactsOverlay::ExportLevel(level)),
            ));
        }
    }
    // The `gpu_telemetry` section store is canonical-owned now: the generated
    // section apply inside `canonical_benchmark.apply` above materializes the
    // `GpuTelemetryConfig` default onto the config slot, and the fold-default
    // `enabled` member resolves `enabled = true` for an empty section —
    // reproducing `ConfigEnabled.default_true` byte-identically.
    if let Some(capture) = benchmark.server_metrics {
        let (server_metrics, canonical) = capture.decode()?;
        // The sink starts at the resolved default so an omitted `urls` or
        // `formats` keeps the materialized default; the generated apply
        // assigns only the authored leaves. The hand-owned `enabled` toggle
        // (its detection arm is runtime-ready with no authoring surface)
        // rides its own per-field operation, replacing the deleted
        // whole-section install: an authored section authors the toggle's
        // decoded value (default `true`) as `Explicit`, so a later `Auto`
        // detection op cannot replace it — the install's `config` presence
        // did the same through the materializer's explicit-base rule.
        let mut sink = crate::resolve::options::canonical_plan::default_server_metrics();
        let operations = canonical.apply(&mut sink)?;
        run.yaml_operations.push((
            "benchmark.server_metrics.enabled",
            CanonicalOverlay::ServerMetricsEnabled(AuthoredValue::Explicit(server_metrics.enabled)),
        ));
        if let Some(discovery) = server_metrics.discovery {
            run.yaml_operations.push((
                "benchmark.server_metrics.discovery",
                CanonicalOverlay::ServerMetricsDiscovery(discovery.into_wire()?),
            ));
        }
        run.yaml_operations.extend(operations);
    }
    if let Some(content_server) = canonical_benchmark.content_server {
        let content_server = absolutize_content_server_dir(content_server)?;
        let mut scratch =
            crate::resolve::options::canonical_options::benchmark::content_server::default_config();
        run.yaml_operations.push((
            "benchmark.content_server",
            CanonicalOverlay::ContentServer(ContentServerOverlay::Section),
        ));
        run.yaml_operations
            .extend(content_server.apply(&mut scratch)?);
    }
    // The network-latency section rides per-field operations carrying the
    // decoded (default-filled) members; the exact-store arms reproduce the
    // deleted whole-section install against the materializer's default base
    // (the decoder fills every omitted member from the same default).
    if let Some(network_latency) = canonical_benchmark.network_latency {
        run.yaml_operations.extend([
            (
                "benchmark.network_latency.enabled",
                CanonicalOverlay::NetworkLatency(NetworkLatencyOverlay::Enabled(
                    network_latency.enabled,
                )),
            ),
            (
                "benchmark.network_latency.mean_ms",
                CanonicalOverlay::NetworkLatency(NetworkLatencyOverlay::MeanMsExact(
                    network_latency.mean_ms,
                )),
            ),
            (
                "benchmark.network_latency.ping_interval",
                CanonicalOverlay::NetworkLatency(NetworkLatencyOverlay::PingInterval(
                    network_latency.ping_interval,
                )),
            ),
        ]);
    }
    // The root
    // keys' generated operations carry their authored values, and an absent
    // root key derives the agreed per-phase or `dataset.synthesis` value
    // through the declared `absence = derived(PhaseAgenticKnobs::collect)`
    // policy where those items lower. The fold above keeps only its
    // decode-time validations (the three-spelling conflict
    // policy and the authored-window check).
    let input_config_fields = crate::resolve::options::input_config_provenance::yaml_fields(
        &provenance_view,
        run.yaml_operations.iter().map(|(key, _)| *key),
    );
    run.config.input_config_fields = Some(input_config_fields);
    Ok(run)
}

/// Record one whole-section Config v2 value as a YAML-layer operation.
pub fn push_document_section(
    run: &mut PartialCanonicalRun,
    key: &'static str,
    section: DocumentSection,
) {
    run.yaml_operations
        .push((key, CanonicalOverlay::Document(section)));
}

/// Resolve an authored content-server directory to an absolute path lexically
/// (`std::path::absolute`) without touching the filesystem: validation never
/// creates or inspects the directory; it must exist when execution begins.
pub fn absolutize_content_server_dir(
    mut config: crate::resolve::options::canonical_options::benchmark::content_server::CanonicalContentServerYaml,
) -> Result<
    crate::resolve::options::canonical_options::benchmark::content_server::CanonicalContentServerYaml,
>{
    if let Some(Some(dir)) = &mut config.content_dir {
        *dir = std::path::absolute(&*dir).map_err(|error| {
            anyhow!(
                "failed to resolve contentServer.contentDir {}: {error}",
                dir.display()
            )
        })?;
    }
    Ok(config)
}

/// Validate a trajectory-start window the way its author reads it: each bound
/// is named by the spelling that authored it, and a bound nobody authored is
/// completed from the documented 0.25/0.75 defaults
/// (`BasePhaseConfig.trajectory_start_*_ratio`) and marked `(unauthored
/// default)`. The oracle resolves the pair against those defaults, so a
/// half-authored window can already be unusable -- and quoting the completed
/// side as a plain value would send the reader looking for text nobody wrote.
pub fn validate_authored_trajectory_window(
    min: Option<(&'static str, f64)>,
    max: Option<(&'static str, f64)>,
) -> Result<()> {
    if min.is_none() && max.is_none() {
        return Ok(());
    }
    validate_trajectory_start_window(
        (
            min.map(|(name, _)| name)
                .unwrap_or("trajectory_start_min_ratio (unauthored default)"),
            Some(
                min.map(|(_, value)| value)
                    .unwrap_or(DEFAULT_TRAJECTORY_START_MIN_RATIO),
            ),
        ),
        (
            max.map(|(name, _)| name)
                .unwrap_or("trajectory_start_max_ratio (unauthored default)"),
            Some(
                max.map(|(_, value)| value)
                    .unwrap_or(DEFAULT_TRAJECTORY_START_MAX_RATIO),
            ),
        ),
    )
    .map_err(anyhow::Error::msg)
}

pub fn lower_config_user_files(files: Vec<ConfigUserFile>) -> Result<Vec<UserFileTemplate>> {
    files
        .into_iter()
        .enumerate()
        .map(|(index, file)| {
            let field = format!("Config-v2 artifacts.user_files[{index}]");
            let path = validate_user_file_path(&file.path, &format!("{field}.path"))?;
            let format = resolve_user_file_format(file.format.as_deref(), &file.content, &field)?;
            Ok(UserFileTemplate {
                path,
                format,
                content: file.content,
            })
        })
        .collect()
}

pub fn config_artifacts(authored: ConfigArtifacts) -> Result<Artifacts> {
    let mut artifacts = default_artifacts();
    artifacts.raw_path = authored.raw.then(|| "profile_export_raw.jsonl".to_owned());
    artifacts.outputs_path = authored
        .export_outputs_json
        .unwrap_or(authored.raw)
        .then(|| "outputs.json".to_owned());
    // `plot_required` and `auto_plot` are canonical-owned: the generated
    // fragment applies them onto this resolved base after `config_artifacts`
    // returns (see the caller), so no hand-written assignment survives here.
    // An omitted `auto_plot` leaves the base default in place rather than
    // forcing `false`.
    // `trace` and `show_trace_timing` are canonical-owned too: the generated
    // apply folds both fragment fields through the declared `fold_trace_flags`
    // onto this base (`--export-http-trace` and `--show-trace-timing` both
    // enable native HTTP trace capture, matching the CLI). `records` is
    // canonical-owned as a manual leaf: the caller applies the fragment's
    // `ConfigRecords` value before the generated apply.
    Ok(artifacts)
}

#[cfg(test)]
mod tests {
    use super::*;

    const EXPLICIT_HTTP_WITH_GRPC_URL: &str = r#"
schemaVersion: "2.0"
benchmark:
  model: meta-llama/Llama-3.1-8B-Instruct
  endpoint:
    transport: http
    url: grpc://localhost:50051
  dataset:
    type: synthetic
    entries: 10
    prompts:
      isl: 16
      osl: 8
  phases:
    type: concurrency
    concurrency: 1
    requests: 10
"#;

    fn transport_document() -> Value {
        serde_json::json!({
            "schemaVersion": "2.0",
            "benchmark": {
                "model": "m",
                "transport": {"type": "http"},
                "endpoint": {
                    "type": "chat",
                    "transport": "http",
                    "url": "http://127.0.0.1:8000",
                    "path": "/fixture",
                },
                "dataset": {
                    "type": "synthetic", "entries": 4,
                    "prompts": {"isl": 8, "osl": 4},
                },
                "phases": {"type": "concurrency", "concurrency": 1, "requests": 4},
            },
        })
    }

    #[test]
    fn retained_transport_variants_still_normalize() {
        for transport in [
            serde_json::json!({"type": "http"}),
            serde_json::json!({"type": "sagemaker"}),
            serde_json::json!({"type": "grpc"}),
            serde_json::json!({"type": "dry_run"}),
            serde_json::json!({"type": "websocket"}),
            serde_json::json!({"type": "plugin", "id": "vendor/test:1.0", "parameters": {}}),
        ] {
            let mut document = transport_document();
            document["benchmark"]["transport"] = transport.clone();
            document["benchmark"]["endpoint"]
                .as_object_mut()
                .unwrap()
                .remove("transport");
            let run = crate::resolve::config::render::parse_config_v2_partial_source(
                &document.to_string(),
            )
            .unwrap_or_else(|error| panic!("retained transport {transport}: {error:#}"));
            let actual = run
                .yaml_operations
                .iter()
                .find_map(|(_, overlay)| match overlay {
                    CanonicalOverlay::Transport(AuthoredValue::Explicit(transport)) => {
                        Some(transport.canonical_id())
                    }
                    _ => None,
                })
                .expect("root transport must be explicitly preserved");
            assert_eq!(actual, transport["type"].as_str().unwrap());
        }
    }

    fn transport_overlay(source: &str) -> AuthoredValue<Transport> {
        let run = crate::resolve::config::render::parse_config_v2_partial_source(source)
            .expect("config normalizes");
        run.yaml_operations
            .iter()
            .find_map(|(key, overlay)| match (key, overlay) {
                (&"benchmark.endpoint.transport", CanonicalOverlay::Transport(value)) => {
                    Some(value.clone())
                }
                _ => None,
            })
            .expect("endpoint.transport is authored")
    }

    /// A Config-v2 `phases:` item carrying `rateSeries` on a non-rate phase
    /// type is refused while the document is decoded, not at execution.
    ///
    /// The Python oracle at a56e9873 authors `rate_series` only on
    /// `RatePhaseConfig`, a model under
    /// `extra="forbid"`, so a series on a concurrency-, fixed-schedule- or
    /// source-paced phase is a structural unknown-field failure there. The
    /// document decoder lowers every authored phase item through
    /// `lower_phase_item`, which refuses the combination before any run is
    /// materialized. This pins that wiring: the refusal is reached by the
    /// Config-v2 YAML surface itself, so a producer reading the head phase's
    /// rate can never observe a non-rate phase carrying a series.
    #[test]
    fn config_v2_phases_refuse_rate_series_on_non_rate_phase_types() {
        let source = |phase_type: &str| {
            format!(
                r#"
schemaVersion: "2.0"
benchmark:
  model: m
  endpoint:
    transport: http
    url: http://127.0.0.1:8000
  dataset:
    type: synthetic
    entries: 4
    prompts:
      isl: 8
      osl: 4
  phases:
    type: {phase_type}
    requests: 10
    rateSeries:
      points:
        - {{timeS: 0, qps: 5}}
        - {{timeS: 5, qps: 10}}
"#
            )
        };

        for phase_type in ["concurrency", "fixed_schedule", "source_paced"] {
            let error =
                crate::resolve::config::render::parse_config_v2_partial_source(&source(phase_type))
                    .expect_err("a series on a non-rate phase must be refused at decode");
            assert!(
                format!("{error:#}").contains("rateSeries requires a rate-controlled phase type"),
                "{phase_type}: unexpected error: {error:#}"
            );
        }

        // Control: the same series on a rate-controlled phase decodes, so the
        // refusal above is specific to the phase type and not a malformed
        // fixture.
        crate::resolve::config::render::parse_config_v2_partial_source(&source("poisson"))
            .expect("a series on a rate-controlled phase decodes");
    }

    /// The oracle detects the transport from the URL scheme only
    /// `if not model_endpoint.transport`, so an authored
    /// `endpoint.transport: http` must stop detection instead of letting a
    /// `grpc://` URL select gRPC.
    #[test]
    fn explicit_http_endpoint_transport_stops_url_scheme_detection() {
        // `Transport` does not implement `PartialEq`, so
        // `AuthoredValue<Transport>` cannot be compared with
        // `assert_eq!`. Deriving `PartialEq` across that config enum purely for
        // this assertion would widen a public trait bound; matching the variant
        // and value keeps the check test-local and states exactly what the
        // oracle's `if not model_endpoint.transport` guard requires.
        assert!(matches!(
            transport_overlay(EXPLICIT_HTTP_WITH_GRPC_URL),
            AuthoredValue::Explicit(Transport::Http)
        ));
    }
}
