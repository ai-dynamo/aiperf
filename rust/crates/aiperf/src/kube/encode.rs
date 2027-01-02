// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Config-v2 authoring encoder for `kube profile`.
//!
//! The oracle embeds `AIPerfConfig.model_dump(by_alias, exclude_unset,
//! exclude_none)` — the authored projection of the resolved config — as the
//! AIPerfJob's `spec.benchmark`. The native encoder keeps the `--config`
//! document as authored and adds what the command line or the environment
//! changed:
//!
//! - the baseline is a compile of the `--config` document *alone* — no CLI
//!   flags and no `AIPERF_*` overlay — so it is what the cluster (which has
//!   no submitter environment) would make of the document's literals;
//! - the authored projection of the locally compiled run
//!   (`aiperf_core::model::report::input_config::project_authored`, redacted like the
//!   `input_config` artifact) is compared with the baseline's projection of
//!   the document's own authored fields, and only values that differ from
//!   the baseline are encoded — a document literal that already produces the
//!   local value stays untouched, and every CLI- or env-authored value that
//!   overrides one is written into the document;
//! - a changed declared option is written at its `OptionPath` in the
//!   spelling the CRD advertises (`endpoint.timeout_seconds` authors
//!   `benchmark.endpoint.timeout`), replacing any other spelling of the key;
//! - changed phase and dataset lists, and any other changed section without
//!   a declared wire store, are written as projected. Against a
//!   same-coordinate baseline (the sweep caller) a changed section differs
//!   only by the overlay, so its documented literal stays the base and only
//!   the overlay's leaves are applied — never the first cell's coordinate
//!   values.
//!
//! `kube sweep` reuses [`authored_benchmark`] for the same reason: the sweep
//! CR is materialized in-cluster with no submitter environment, so a
//! non-host-local `AIPERF_*` overlay has to be written into the emitted
//! `spec.benchmark` rather than left for the cluster to re-apply. The sweep
//! arm encodes no benchmark CLI flags (`kube generate --operator` forwards
//! only `--model`/`--url`, applied after encoding), so only the environment
//! half of the comparison can differ there. Its caller honours the same
//! reproduction contract below against the first validated sweep coordinate.
//!
//! Every key the encoder writes uses the spelling the AIPerfJob CRD's
//! structural schema advertises: camelCase, except inside the `agent`
//! subtree (the recorded native-only snake_case carve-out). The apiserver prunes
//! keys the schema does not advertise, so a snake_case write would vanish at
//! admission while the local reproduction check (which decodes both
//! spellings) still passed. The CRD advertises both envelope `runtime` and
//! `benchmark.runtime`. The encoder folds the former into the latter to
//! emit one location: Config v2 refuses both placements at once, even though
//! admission would accept either.
//!
//! The same admission rule applies to keys the document authored but the
//! encoder did not rewrite (a leaf the document-only baseline already
//! produces keeps its authored literal): before the document leaves the
//! encoder, [`normalize_advertised_benchmark_keys`] renames every key under
//! a typed schema node to its advertised spelling and refuses a key with no
//! advertised spelling at all, so nothing the apiserver would prune rides
//! the CR silently.
//!
//! The caller re-materializes the encoded document with every Config-v2
//! environment overlay excluded and environment references isolated (the
//! operator does not substitute `${VAR}` from the submitter's environment)
//! and refuses to submit one that does not reproduce the locally compiled
//! run ([`verify_reproduces`]), so an encoding gap — or a credential the CR
//! can carry only as a redaction placeholder — fails closed instead of
//! changing the benchmark in the cluster. Ordinary credentials never ride in
//! the CR: like the oracle's masked `SecretStr` dump, the emitted document
//! carries redaction placeholders ([`redact_document_credentials`]) and the
//! pods receive the values only through Secret-backed env vars (checked before
//! submission by `aiperf_kube::jobs::credential_transport::validate_kubernetes_credential_transport`).
//! Profiler URLs and arbitrary start objects are the deliberate exception:
//! their executable CR values stay exact because they are not Secret-restorable
//! string slots. Public job-spec, result, diagnostic, and profile-export copies
//! redact them independently, as this module's security rule requires.

use std::collections::BTreeSet;

use aiperf_core::config::model::dataset::Dataset;
use aiperf_core::config::model::run::BenchmarkRun;

use anyhow::{Context, Result};
use serde_json::{Map, Value};

/// Document-root keys the encoded single-run document does not carry as
/// authored: the orchestration envelopes (refused before encoding), the local
/// plot receipt, and both seed spellings, which are dropped here and
/// re-inserted from the run's resolved seed as `randomSeed` below.
const DROPPED_ENVELOPE_KEYS: &[&str] = &[
    "sweep",
    "multiRun",
    "multi_run",
    "plot",
    "noSweepTable",
    "no_sweep_table",
    "randomSeed",
    "random_seed",
];

/// Refuse credential strings that cannot be restored by the Kubernetes Secret
/// transport. The existing slot extractor distinguishes credentials from
/// numeric generation limits, so this does not reject fields such as
/// `max_tokens` merely because the public export redactor masks them.
pub(crate) fn refuse_nonrestorable_endpoint_credentials(run: &BenchmarkRun) -> Result<()> {
    let cfg =
        serde_json::to_value(&run.cfg).context("encode endpoint credential inspection view")?;
    let mut endpoints = Vec::new();
    if let Some(endpoint) = cfg.get("endpoint") {
        endpoints.push(("endpoint", "/cfg/endpoint/extra".to_owned(), endpoint));
    }
    if let Some(profiles) = cfg.get("endpoint_profiles").and_then(Value::as_object) {
        for (name, endpoint) in profiles {
            let escaped = name.replace('~', "~0").replace('/', "~1");
            endpoints.push((
                "endpoint_profiles",
                format!("/cfg/endpoint_profiles/{escaped}/extra"),
                endpoint,
            ));
        }
    }
    for (section, path, endpoint) in endpoints {
        let Some(extra) = endpoint.get("extra") else {
            continue;
        };
        let mut remaining = extra.clone();
        if let Some(map) = remaining.as_object_mut() {
            map.remove("payload_template");
        }
        if aiperf_core::config::redact::contains_credential_value(&remaining, true) {
            anyhow::bail!(
                "cannot carry the credential-bearing values in {section}: credential-bearing {path} has no Secret-restorable transport: use an endpoint API key, sensitive header, endpoint URL, proxy URL, request-template Secret slot, or dataset URL instead of embedding credentials in extra inputs"
            );
        }
    }
    Ok(())
}

/// Encode the authored Config-v2 document of a compiled single run: the
/// `--config` document's envelope (template `variables`; an authored root
/// `runtime` folds into `benchmark.runtime` to avoid dual placement)
/// with its `benchmark` re-encoded by [`authored_benchmark`] and
/// the run's root seed. `baseline` is the document-only compile (no CLI, no
/// environment) the comparison in [`authored_benchmark`] encodes against.
pub(crate) fn authored_document(
    run: &BenchmarkRun,
    document: Option<&Value>,
    baseline: Option<&BenchmarkRun>,
) -> Result<Map<String, Value>> {
    let mut envelope = document
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    for key in DROPPED_ENVELOPE_KEYS {
        envelope.remove(*key);
    }
    envelope.remove("schema_version");
    envelope.insert("schemaVersion".to_owned(), Value::String("2.0".to_owned()));
    // The dual-placed runtime section folds into `benchmark.runtime` at CR
    // encode (Config v2 refuses both placements at once), so the CR carries
    // one canonical spelling. Both CRDs also advertise the envelope
    // `spec.runtime` placement, and the materializer accepts either
    // placement for CRs authored directly.
    let envelope_runtime = envelope.remove("runtime");
    let mut benchmark = authored_benchmark(run, document, baseline, envelope_runtime, None, false)?;
    redact_document_credentials(&mut benchmark);
    let mut tree =
        aiperf_workloads::resolve::options::config::yaml_value::ConfigYamlValue::from_plain_value(
            Value::Object(benchmark),
        );
    let carrier = crate::kube::inline_records::from_effective_run(&mut tree, run)?;
    envelope.remove("inlineRecords");
    if let Some(carrier) = carrier {
        envelope.insert("inlineRecords".to_owned(), serde_json::to_value(carrier)?);
    }
    envelope.insert("benchmark".to_owned(), tree.to_plain_value()?);
    if let Some(seed) = run.random_seed {
        envelope.remove("random_seed");
        envelope.insert("randomSeed".to_owned(), Value::from(seed));
    }
    Ok(envelope)
}

/// Encode the authored Config-v2 `benchmark` mapping of a compiled run.
/// `document` is the parsed `--config` document, when one was given, and
/// `baseline` its document-only compile: a key the document authors keeps
/// its document literal when the baseline already produces the locally
/// compiled value, and takes the locally compiled value (authored by a CLI
/// flag or an `AIPERF_*` overlay) when it does not. `envelope_runtime` is
/// the document's root `runtime:` section, folded into `benchmark.runtime`
/// as the base layer so the CR carries one canonical placement (both
/// placements stay admitted).
///
/// `restricted_paths` is the projection a caller uses when its baseline does
/// not compile on its own (`baseline` is then `None`): only leaves under one
/// of these dotted display paths are written, because without a baseline
/// every authored value looks changed. The sweep caller passes the paths of
/// the present environment overlay, which are the only values that can differ
/// from the document there — anything else, a swept leaf's coordinate value
/// in particular, would be a value no cell of the emitted sweep template runs.
///
/// `coordinate_baseline` says the baseline is a second materialization of the
/// *same* coordinate with the environment overlay excluded (the sweep caller),
/// not the document compiled on its own. Every difference between the two
/// projections is then the overlay, so a section rewritten wholesale must keep
/// the document's own section as its base: writing the projection would carry
/// the first cell's coordinate values — a value no cell of the emitted sweep
/// runs — into the base template.
pub(crate) fn authored_benchmark(
    run: &BenchmarkRun,
    document: Option<&Value>,
    baseline: Option<&BenchmarkRun>,
    envelope_runtime: Option<Value>,
    restricted_paths: Option<&BTreeSet<String>>,
    coordinate_baseline: bool,
) -> Result<Map<String, Value>> {
    let full = crate::kube::inline_records::config_without_records(run)?;
    let authored = redacted_projection(&full, run.cfg.input_config_fields.as_ref());
    // The baseline carries the document's own stack-derived provenance: the
    // fields the document alone authors, as its compile recorded them.
    let from_document = match baseline {
        Some(baseline) => {
            let baseline_full = crate::kube::inline_records::config_without_records(baseline)?;
            redacted_projection(&baseline_full, baseline.cfg.input_config_fields.as_ref())
        }
        None => Map::new(),
    };
    let mut benchmark = document
        .and_then(|document| document.get("benchmark"))
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    // Envelope-first merge: an authored root `runtime:` is the base layer
    // under `benchmark.runtime` (spelling-normalized to the advertised
    // camelCase), so nothing the CRD does not advertise reaches the CR.
    if let Some(Value::Object(leaves)) = envelope_runtime {
        let runtime = section_container(&mut benchmark, "runtime");
        for (leaf, value) in leaves {
            let key = to_camel(&leaf);
            if key != leaf {
                // Never keep the unadvertised spelling.
                runtime.remove(&leaf);
            }
            // Envelope-first merge: the envelope section is the base layer
            // under an authored `benchmark.runtime`.
            runtime.entry(key).or_insert(value);
        }
    }
    let mut declared_wires = BTreeSet::new();
    for descriptor in
        aiperf_workloads::resolve::options::canonical_options::canonical_option_inventory()
    {
        let (Some(wire), Some(yaml)) = (descriptor.wire, descriptor.yaml) else {
            continue;
        };
        // The runtime section is dual-placed: its declared options root at
        // `runtime.` and encode at the advertised `benchmark.runtime`.
        let target = descriptor
            .path
            .strip_prefix("benchmark.")
            .map(str::to_owned)
            .or_else(|| {
                descriptor
                    .path
                    .starts_with("runtime.")
                    .then(|| descriptor.path.to_owned())
            });
        let Some(target) = target else {
            continue;
        };
        let Some(value) = pointer(&authored, wire) else {
            continue;
        };
        declared_wires.insert(wire);
        if pointer(&from_document, wire) == Some(value) {
            continue;
        }
        // Without a baseline only an overlay-named leaf can differ from the
        // document; a restricted projection writes nothing else.
        if restricted_paths.is_some_and(|paths| {
            !paths
                .iter()
                .any(|path| dotted_paths_intersect(path, &target))
        }) {
            continue;
        }
        set_option(&mut benchmark, &target, yaml, value.clone());
    }
    for (section, value) in &authored {
        if from_document.get(section) == Some(value) {
            continue;
        }
        if restricted_paths.is_some() {
            // A restricted projection has no baseline, so every projected
            // section differs wholesale — including the sweep's own
            // coordinate values. Only the declared leaves above are written;
            // every section keeps the document's authored literal.
            continue;
        }
        match section.as_str() {
            "models" => {
                // The projection owns the complete model section: a strategy-only
                // change still needs baseline-equal items, and a names list must
                // not be replaced by a partial mapping. Remove the singular alias.
                benchmark.remove("model");
                benchmark.insert(section.clone(), value.clone());
            }
            "datasets" => {
                // Against a same-coordinate baseline the section differs from
                // it only by the environment overlay, so the base template is
                // the document's own dataset section with just those leaves
                // applied. Writing the projection wholesale would carry the
                // first cell's swept values into a template no cell runs.
                if coordinate_baseline
                    && let Some(baseline_section) = from_document.get(section)
                    && let Some(diff) = overlay_diff(value, baseline_section)
                    && apply_dataset_overlay_diff(&mut benchmark, &diff)
                {
                    continue;
                }
                benchmark.remove("dataset");
                benchmark.insert(section.clone(), value.clone());
            }
            "phases" => {
                // The `profiling:`/`warmup:` spelling of the phase list
                // conflicts with `phases`.
                benchmark.remove("profiling");
                benchmark.remove("warmup");
                benchmark.insert(section.clone(), value.clone());
            }
            _ => match (value, from_document.get(section)) {
                // A section mapping merges leaf by leaf: declared leaves are
                // already encoded at their keys; every other changed leaf is
                // written as projected under the document's section spelling.
                (Value::Object(leaves), document_section) => {
                    let inventory =
                        aiperf_workloads::resolve::options::canonical_options::canonical_option_inventory();
                    // A wire-only group section (no canonical leaf paths
                    // below the section — `export` groups the exporter
                    // subsections) must not appear in the document: each
                    // covered subfield routes to its canonical leaf, and
                    // internal wire fields (no declared leaf, e.g. the sink's
                    // `enabled` flag) stay out of the document. The
                    // dual-placed `runtime` section's declared options root
                    // at `runtime.` rather than `benchmark.runtime.`.
                    let group_section = !inventory.iter().any(|descriptor| {
                        let path = descriptor
                            .path
                            .strip_prefix("benchmark.")
                            .unwrap_or(descriptor.path);
                        path == section.as_str() || path.starts_with(&format!("{section}."))
                    });
                    for (leaf, leaf_value) in leaves {
                        let wire = format!("{section}.{leaf}");
                        // A declared wire is already encoded at its canonical
                        // key; writing it again under the wire section name
                        // would author a key the document schema does not
                        // accept.
                        if declared_wires.contains(wire.as_str())
                            || document_section.and_then(|node| node.get(leaf)) == Some(leaf_value)
                        {
                            continue;
                        }
                        if group_section {
                            // A group subsection's coverage is per-subfield,
                            // not all-or-nothing: a declared wire below
                            // `export.mlflow.` covers only its own leaf.
                            let Value::Object(subfields) = leaf_value else {
                                continue;
                            };
                            for (subfield, subvalue) in subfields {
                                let sub_wire = format!("{wire}.{subfield}");
                                if declared_wires.contains(sub_wire.as_str())
                                    || declared_wires.iter().any(|declared| {
                                        declared.starts_with(&format!("{sub_wire}."))
                                    })
                                    || document_section
                                        .and_then(|node| node.get(leaf))
                                        .and_then(|node| node.get(subfield))
                                        == Some(subvalue)
                                {
                                    continue;
                                }
                                let canonical = format!("benchmark.{leaf}.{subfield}");
                                let Some(descriptor) = inventory
                                    .iter()
                                    .find(|descriptor| descriptor.path == canonical)
                                else {
                                    continue;
                                };
                                let Some(yaml) = descriptor.yaml else {
                                    continue;
                                };
                                let Some(target) = descriptor.path.strip_prefix("benchmark.")
                                else {
                                    continue;
                                };
                                set_option(&mut benchmark, target, yaml, subvalue.clone());
                            }
                            continue;
                        }
                        // Declared wires may nest deeper than the section's
                        // leaf granularity: a covered leaf's subfields are
                        // encoded individually, not written wholesale.
                        if declared_wires
                            .iter()
                            .any(|declared| declared.starts_with(&format!("{wire}.")))
                        {
                            continue;
                        }
                        let container = section_container(&mut benchmark, section);
                        // Write the CRD-advertised spelling, replacing the
                        // document's other spelling of the same leaf.
                        let key = advertised_leaf(section, leaf);
                        if key != *leaf {
                            container.remove(leaf.as_str());
                        }
                        container.insert(key, leaf_value.clone());
                    }
                }
                _ => {
                    let key = to_camel(section);
                    if key != *section {
                        benchmark.remove(section.as_str());
                    }
                    benchmark.insert(key, value.clone());
                }
            },
        }
    }
    // Typed public datasets carry the catalog key in `name`, while the
    // materializer requires the `dataset` selector for that same lookup.
    // Restore the selector explicitly instead of relying on the metadata label.
    let public_names = run
        .cfg
        .datasets
        .iter()
        .flatten()
        .enumerate()
        .filter_map(|(index, dataset)| match dataset {
            Dataset::Public(public) => Some((index, public.name.clone())),
            _ => None,
        })
        .collect::<Vec<_>>();
    if let Some(datasets) = benchmark.get_mut("datasets").and_then(Value::as_array_mut) {
        for (index, dataset) in datasets.iter_mut().enumerate() {
            let Some(dataset) = dataset.as_object_mut() else {
                continue;
            };
            if dataset.get("type").and_then(Value::as_str) == Some("public")
                && dataset.get("dataset").is_none()
                && let Some((_, name)) = public_names
                    .iter()
                    .find(|(public_index, _)| *public_index == index)
            {
                dataset.insert("dataset".to_owned(), Value::String(name.clone()));
            }
        }
    }
    // A single unnamed dataset authors the singular `dataset:` shorthand,
    // whose name defaults like the CLI-built dataset's.
    if let Some(Value::Array(datasets)) = benchmark.get("datasets")
        && let [dataset] = datasets.as_slice()
        && dataset.get("name").is_none()
    {
        let dataset = dataset.clone();
        benchmark.remove("datasets");
        benchmark.insert("dataset".to_owned(), dataset);
    }
    // Keys the document authored but the encoder did not rewrite keep their
    // authored literal — and, without this pass, their authored spelling. The
    // decoder accepts both spellings, but the apiserver prunes keys the CRD
    // does not advertise, so normalize every embedded key to the advertised
    // spelling (refusing one with none) before the document can ride the CR.
    refuse_nonrestorable_endpoint_credentials(run)?;
    normalize_advertised_benchmark_keys(&mut benchmark)?;
    Ok(benchmark)
}

/// Fail closed unless `remote` (the encoded document re-materialized)
/// reproduces `local` (the locally compiled run). Only the credentials the
/// cluster injects from Secret-backed env vars compare redacted
/// ([`redact_secret_routed`]); every other field compares as authored, so a
/// credential the CR can carry only as a redaction placeholder (an
/// `--extra-inputs api_key`, a token in a scrape or sink URL, a template
/// body) refuses instead of reaching the cluster as `<redacted>`.
///
/// `encoded_as` names the CR object the document is being encoded into
/// (`AIPerfJob`, `AIPerfSweep`) and `remedy` the next action a refusal can
/// recommend, so neither diagnostic tells a sweep caller to fix an AIPerfJob.
pub(crate) fn verify_reproduces(
    local: &BenchmarkRun,
    remote: &BenchmarkRun,
    encoded_as: &str,
    remedy: &str,
) -> Result<()> {
    crate::kube::inline_records::verify_raw_reproduces(local, remote)?;
    let comparable = |run: &BenchmarkRun| -> Result<Map<String, Value>> {
        let mut cfg = serde_json::to_value(&run.cfg).context("serialize run config")?;
        redact_secret_routed(&mut cfg);
        let Value::Object(mut cfg) = cfg else {
            anyhow::bail!("run config is not a mapping");
        };
        cfg.remove("input_config_fields");
        cfg.remove("input_config_datasets");
        Ok(cfg)
    };
    let (local_cfg, remote_cfg) = (comparable(local)?, comparable(remote)?);
    let mut differing: BTreeSet<String> = local_cfg
        .keys()
        .chain(remote_cfg.keys())
        .filter(|key| local_cfg.get(*key) != remote_cfg.get(*key))
        .cloned()
        .collect();
    // The encoded document also carries the envelope's seed and template
    // variables, and the run label derives from the run: those must
    // reproduce too, not only the benchmark config.
    for (key, local_value, remote_value) in [
        (
            "randomSeed",
            serde_json::json!(local.random_seed),
            serde_json::json!(remote.random_seed),
        ),
        (
            "label",
            serde_json::json!(&local.label),
            serde_json::json!(&remote.label),
        ),
        (
            "variables",
            serde_json::json!(&local.variables),
            serde_json::json!(&remote.variables),
        ),
    ] {
        if local_value != remote_value {
            differing.insert(key.to_owned());
        }
    }
    if differing.is_empty() {
        return Ok(());
    }
    // A section that matches once fully redacted differs only in a
    // credential the encoder wrote as a placeholder.
    let fully_redacted = |map: &Map<String, Value>| {
        let original = Value::Object(map.clone());
        let mut value = original.clone();
        aiperf_core::config::redact::redact_input_config(&mut value);
        // Profiler and template differences are executable mismatches, not
        // Secret-backed credential placeholders; keep them visible to the
        // diagnostic split.
        restore_profiler_projection(&original, &mut value);
        restore_template_projection(&original, &mut value);
        value
    };
    let (local_redacted, remote_redacted) =
        (fully_redacted(&local_cfg), fully_redacted(&remote_cfg));
    let (credential, other): (Vec<&str>, Vec<&str>) =
        differing.iter().map(String::as_str).partition(|key| {
            // Envelope keys are not credential placeholders; they are plain
            // differences.
            let in_cfg = local_cfg.contains_key(*key) || remote_cfg.contains_key(*key);
            in_cfg && local_redacted.get(*key) == remote_redacted.get(*key)
        });
    anyhow::ensure!(
        credential.is_empty(),
        "the Config-v2 document encoded for Kubernetes cannot carry the credential-bearing \
         values in {}: the {encoded_as} would hold redaction placeholders, and only the API key, \
         sensitive headers, endpoint URLs, proxy URLs, dataset URLs, and endpoint control paths \
         reach the pods through Secret-backed env vars",
        credential.join(", ")
    );
    anyhow::bail!(
        "the Config-v2 document encoded for Kubernetes would not reproduce this benchmark \
         (sections that differ: {}); the operator re-expands Config-v2 environment references \
         in the emitted document, so a resolved value that still reads as a reference — \
         `${{OUTER:literal-${{INNER:fallback}}}}` resolves to the literal \
         `literal-${{INNER:fallback}}` — changes there. Author a receiver-stable value (no \
         `${{...}}` inside a resolved value); {remedy}",
        other.join(", ")
    )
}

/// Redact, in a serialized run config, credentials that reach Kubernetes pods
/// through Secret-backed env vars (checked by
/// `aiperf_kube::jobs::credential_transport::validate_kubernetes_credential_transport`): default and named
/// API keys, sensitive headers, endpoint URLs, authenticated proxy URLs,
/// dataset paths, and endpoint control paths. Profiler bodies and target URLs
/// stay exact so they cannot create false Secret-restoration slots; public
/// persisted/display copies redact them separately.
fn redact_secret_routed(cfg: &mut Value) {
    // The reproduction check compares the encoded CR against the locally
    // compiled run, so a dataset path the CR carries redacted must compare
    // redacted on both sides. `redact_url` is idempotent, so an already
    // redacted path is unchanged.
    if let Some(mapping) = cfg.as_object_mut() {
        redact_dataset_paths(mapping);
    }
    if let Some(profiles) = cfg
        .get_mut("endpoint_profiles")
        .and_then(Value::as_object_mut)
    {
        for endpoint in profiles.values_mut().filter_map(Value::as_object_mut) {
            redact_secret_routed_endpoint(endpoint);
        }
    }
    let Some(endpoint) = cfg.get_mut("endpoint").and_then(Value::as_object_mut) else {
        return;
    };
    redact_secret_routed_endpoint(endpoint);
}

/// Redact the Secret-restorable fields of one serialized endpoint profile.
fn redact_secret_routed_endpoint(endpoint: &mut Map<String, Value>) {
    use aiperf_core::model::exchange::redact::REDACTED_VALUE;
    use aiperf_core::model::exchange::redact::is_sensitive_header_name;
    use aiperf_core::model::exchange::redact::redact_url;
    let secrets = aiperf_core::model::exchange::redact::endpoint_secret_values(endpoint);
    for field in ["path", "readiness_path", "readinessPath"] {
        aiperf_core::model::exchange::redact::redact_endpoint_path_field(endpoint, field, &secrets);
    }
    for reset_key in ["reset_kv_cache", "resetKvCache"] {
        if let Some(reset) = endpoint.get_mut(reset_key).and_then(Value::as_object_mut) {
            aiperf_core::model::exchange::redact::redact_endpoint_path_field(
                reset, "path", &secrets,
            );
        }
    }
    for profiler_key in ["server_profiler", "serverProfiler"] {
        if let Some(profiler) = endpoint
            .get_mut(profiler_key)
            .and_then(Value::as_object_mut)
        {
            for field in ["start_path", "startPath", "stop_path", "stopPath"] {
                aiperf_core::model::exchange::redact::redact_endpoint_path_field(
                    profiler, field, &secrets,
                );
            }
        }
    }
    for api_key_field in ["api_key", "apiKey"] {
        if let Some(api_key) = endpoint.get_mut(api_key_field)
            && !api_key.is_null()
        {
            *api_key = Value::String(REDACTED_VALUE.to_owned());
        }
    }
    if let Some(headers) = endpoint.get_mut("headers").and_then(Value::as_object_mut) {
        for (name, value) in headers.iter_mut() {
            if is_sensitive_header_name(&name.to_lowercase()) {
                *value = Value::String(REDACTED_VALUE.to_owned());
            }
        }
    }
    if let Some(urls) = endpoint.get_mut("urls").and_then(Value::as_array_mut) {
        for url in urls.iter_mut() {
            if let Some(text) = url.as_str() {
                *url = Value::String(redact_url(text));
            }
        }
    }
    aiperf_core::config::redact::redact_endpoint_proxy(endpoint);
    if let Some(template) = endpoint.get_mut("template") {
        redact_credential_template(template);
    }
    if let Some(template) = endpoint
        .get_mut("extra")
        .and_then(Value::as_object_mut)
        .and_then(|extra| extra.get_mut("payload_template"))
    {
        redact_credential_template(template);
    }
}

fn redact_credential_template(template: &mut Value) {
    use aiperf_core::model::exchange::redact::REDACTED_VALUE;

    if !aiperf_core::config::redact::endpoint_template_contains_credentials(template) {
        return;
    }
    if let Some(body) = template
        .as_object_mut()
        .and_then(|template| template.get_mut("body"))
    {
        *body = Value::String(REDACTED_VALUE.to_owned());
    } else {
        *template = Value::String(REDACTED_VALUE.to_owned());
    }
}

/// Restore one endpoint's executable profiler fields after public projection
/// redaction, without changing any Secret-routed credential placeholder.
fn restore_profiler_values(original: &Value, output: &mut Value) {
    for profiler_key in ["server_profiler", "serverProfiler"] {
        let Some(original_profiler) = original.get(profiler_key) else {
            continue;
        };
        let Some(output_profiler) = output.get_mut(profiler_key).and_then(Value::as_object_mut)
        else {
            continue;
        };
        for field in ["urls", "start_body", "startBody"] {
            if let Some(value) = original_profiler.get(field) {
                output_profiler.insert(field.to_owned(), value.clone());
            }
        }
    }
}

/// Restore executable request-template fields for the reproduction diagnostic.
/// Public persisted and display copies still redact them.
fn restore_template_projection(original: &Value, output: &mut Value) {
    fn restore_endpoint(original: &Value, output: &mut Value) {
        if let Some(template) = original.get("template")
            && !aiperf_core::config::redact::endpoint_template_contains_credentials(template)
        {
            output["template"] = template.clone();
        }
        if let Some(template) = original
            .get("extra")
            .and_then(Value::as_object)
            .and_then(|extra| extra.get("payload_template"))
            && !aiperf_core::config::redact::endpoint_template_contains_credentials(template)
        {
            output["extra"]["payload_template"] = template.clone();
        }
    }

    if let (Some(original_endpoint), Some(output_endpoint)) =
        (original.get("endpoint"), output.get_mut("endpoint"))
    {
        restore_endpoint(original_endpoint, output_endpoint);
    }
    if let (Some(original_profiles), Some(output_profiles)) = (
        original.get("endpoint_profiles").and_then(Value::as_object),
        output
            .get_mut("endpoint_profiles")
            .and_then(Value::as_object_mut),
    ) {
        for (name, original_endpoint) in original_profiles {
            if let Some(output_endpoint) = output_profiles.get_mut(name) {
                restore_endpoint(original_endpoint, output_endpoint);
            }
        }
    }
}

/// Restore executable endpoint control fields for the default and every
/// additional endpoint profile. Public copies still redact each of these fields.
fn restore_profiler_projection(original: &Value, output: &mut Value) {
    if let (Some(original_endpoint), Some(output_endpoint)) =
        (original.get("endpoint"), output.get_mut("endpoint"))
    {
        restore_profiler_values(original_endpoint, output_endpoint);
    }
    if let (Some(original_profiles), Some(output_profiles)) = (
        original.get("endpoint_profiles").and_then(Value::as_object),
        output
            .get_mut("endpoint_profiles")
            .and_then(Value::as_object_mut),
    ) {
        for (name, original_profile) in original_profiles {
            if let Some(output_profile) = output_profiles.get_mut(name) {
                restore_profiler_values(original_profile, output_profile);
            }
        }
    }
}

fn redacted_projection(full: &Value, fields: Option<&BTreeSet<String>>) -> Map<String, Value> {
    let mut projected =
        aiperf_core::model::report::input_config::project_authored(full.clone(), fields).view;
    carry_public_catalog_subsets(full, &mut projected);
    // Profiler fields are executable values, not string slots the Secret
    // transport can restore. Preserve their exact bodies and URL query bytes
    // here; public persisted/display copies redact them at their owners.
    // Endpoint control paths use the exact private-slot transport instead.
    let executable = projected.clone();
    // Secret-routed credentials encode as redaction placeholders and reach
    // the pods only through Secret-backed env vars (checked before submission).
    aiperf_core::config::redact::redact_input_config(&mut projected);
    restore_profiler_projection(&executable, &mut projected);
    match projected {
        Value::Object(map) => map,
        _ => Map::new(),
    }
}

/// Re-spell a catalog public dataset's authored subset as `hf_subset`.
///
/// The typed run has no `hf_subset`: resolution folds the subset into the
/// catalog `source` (`source.subset` for a Hugging Face entry, the file `path`
/// for a single-file entry). Projected by authored field, such a dataset keeps
/// only the authored part of that resolved source — `{subset: ...}` or `{}` —
/// which Config v2 reads as an incomplete generic source and refuses. A
/// catalog dataset whose projected source authors nothing beyond the subset is
/// therefore encoded the way a document authors it: the catalog name plus
/// `hf_subset`, which the receiver resolves against the same catalog entry.
/// Any other projected source member (`--hf-split`, `--hf-revision`) has no
/// catalog-dataset spelling and stays as projected, for the reproduction gate
/// to refuse.
fn carry_public_catalog_subsets(full: &Value, projected: &mut Value) {
    use aiperf_core::config::model::public_catalog;
    let (Some(typed_items), Some(items)) = (
        full.get("datasets").and_then(Value::as_array),
        projected.get_mut("datasets").and_then(Value::as_array_mut),
    ) else {
        return;
    };
    for (typed, item) in typed_items.iter().zip(items) {
        let Some(item) = item.as_object_mut() else {
            continue;
        };
        let Some(name) = typed.get("name").and_then(Value::as_str) else {
            continue;
        };
        // Positional pairing holds only while the projection kept every item;
        // a mismatched pair is left for the reproduction gate.
        if typed.get("type").and_then(Value::as_str) != Some("public")
            || item.get("type").is_some_and(|kind| kind != "public")
            || item.get("name").is_some_and(|projected| projected != name)
        {
            continue;
        }
        let Some(Value::Object(source)) = item.get("source") else {
            continue;
        };
        if source.keys().any(|key| key != "subset") {
            continue;
        }
        let Some((canonical, meta)) = public_catalog::lookup_entry(name) else {
            continue;
        };
        if canonical != name {
            continue;
        }
        let is_hub_file = public_catalog::is_hub_file_source(&meta.source);
        let authors_nothing = source.is_empty();
        let subset = if is_hub_file {
            typed
                .get("source")
                .and_then(|resolved| public_catalog::hub_file_subset(name, resolved))
        } else {
            source
                .get("subset")
                .and_then(Value::as_str)
                .map(str::to_owned)
        };
        match subset {
            Some(subset) => {
                item.remove("source");
                item.insert("hf_subset".to_owned(), Value::String(subset));
            }
            // Nothing authored under the catalog source: the name alone
            // resolves it.
            None if authors_nothing && !is_hub_file => {
                item.remove("source");
            }
            None => continue,
        }
        if !item.contains_key("name") && !item.contains_key("dataset") {
            item.insert("name".to_owned(), Value::String(name.to_owned()));
        }
    }
}

fn pointer<'a>(map: &'a Map<String, Value>, dotted: &str) -> Option<&'a Value> {
    let mut segments = dotted.split('.');
    let mut node = map.get(segments.next()?)?;
    for segment in segments {
        node = node.get(segment)?;
    }
    Some(node)
}

/// Whether two dotted Config-v2 paths address overlapping leaves: equal, or
/// one a dotted ancestor of the other. Compared with `_` and case removed, so
/// the CRD's camelCase and Config v2's snake_case are the same path, and with
/// a leading `benchmark` segment ignored, because the encoder's wire paths
/// drop the envelope root while a scenario run's override keeps it.
pub(crate) fn dotted_paths_intersect(left: &str, right: &str) -> bool {
    fn normalize(path: &str) -> String {
        let path = path.strip_prefix("benchmark.").unwrap_or(path);
        path.split('.')
            .map(|segment| segment.replace('_', "").to_ascii_lowercase())
            .collect::<Vec<_>>()
            .join(".")
    }
    let (left, right) = (normalize(left), normalize(right));
    left == right
        || left.strip_prefix(&format!("{right}.")).is_some()
        || right.strip_prefix(&format!("{left}.")).is_some()
}

/// The part of `authored` that differs from `baseline`: an object holding only
/// the changed leaves, `None` when nothing differs. Both values are
/// projections of the same coordinate, so every difference is whatever overlay
/// the encode is carrying.
fn overlay_diff(authored: &Value, baseline: &Value) -> Option<Value> {
    match (authored, baseline) {
        (Value::Object(authored), Value::Object(baseline)) => {
            let mut changed = Map::new();
            for (key, value) in authored {
                match baseline.get(key) {
                    Some(base) => {
                        if let Some(diff) = overlay_diff(value, base) {
                            changed.insert(key.clone(), diff);
                        }
                    }
                    None => {
                        changed.insert(key.clone(), value.clone());
                    }
                }
            }
            (!changed.is_empty()).then_some(Value::Object(changed))
        }
        (Value::Array(authored), Value::Array(baseline)) if authored.len() == baseline.len() => {
            let mut changed = Vec::with_capacity(authored.len());
            let mut differing = false;
            for (value, base) in authored.iter().zip(baseline) {
                match overlay_diff(value, base) {
                    Some(diff) => {
                        differing = true;
                        changed.push(diff);
                    }
                    // A `null` placeholder: this element is unchanged, so it
                    // contributes no leaf to the overlay.
                    None => changed.push(Value::Null),
                }
            }
            differing.then_some(Value::Array(changed))
        }
        (authored, baseline) => (authored != baseline).then(|| authored.clone()),
    }
}

/// Apply an [`overlay_diff`] of the projected `datasets` list to the
/// document's own dataset section, keeping that section's spelling (the
/// singular `dataset:` shorthand or the `datasets:` list) and every leaf the
/// overlay did not author. Returns `false` when the document carries no
/// dataset section of the matching shape, so the caller writes the projection
/// wholesale instead.
fn apply_dataset_overlay_diff(benchmark: &mut Map<String, Value>, diff: &Value) -> bool {
    let Value::Array(diff) = diff else {
        return false;
    };
    if diff.iter().all(Value::is_null) {
        // Nothing in the overlay touches this section.
        return true;
    }
    if benchmark.contains_key("datasets") {
        let Some(Value::Array(datasets)) = benchmark.get_mut("datasets") else {
            return false;
        };
        if datasets.len() != diff.len() {
            return false;
        }
        for (dataset, diff) in datasets.iter_mut().zip(diff) {
            if !diff.is_null() {
                merge_overlay_diff(dataset, diff);
            }
        }
        return true;
    }
    let Some(base @ Value::Object(_)) = benchmark.get("dataset").cloned() else {
        return false;
    };
    let [only] = diff.as_slice() else {
        return false;
    };
    if only.is_null() {
        return true;
    }
    let mut dataset = base;
    merge_overlay_diff(&mut dataset, only);
    benchmark.insert("dataset".to_owned(), dataset);
    true
}

/// Merge an [`overlay_diff`] into `target`, leaving every leaf the diff does
/// not name untouched.
fn merge_overlay_diff(target: &mut Value, diff: &Value) {
    match (target, diff) {
        (Value::Object(target), Value::Object(diff)) => {
            for (key, value) in diff {
                match target.get_mut(key) {
                    Some(existing) => merge_overlay_diff(existing, value),
                    None => {
                        target.insert(key.clone(), value.clone());
                    }
                }
            }
        }
        (Value::Array(target), Value::Array(diff)) if target.len() == diff.len() => {
            for (target, diff) in target.iter_mut().zip(diff) {
                if !diff.is_null() {
                    merge_overlay_diff(target, diff);
                }
            }
        }
        (target, diff) => *target = diff.clone(),
    }
}

/// Write `value` at the dotted `target` below `benchmark`, removing every
/// other accepted spelling of the leaf key in its container. The written
/// key is the spelling the CRD advertises (camelCase outside the `agent`
/// subtree): the apiserver prunes keys the schema does not advertise, so a
/// snake_case write would vanish at admission while the local reproduction
/// check (which decodes both spellings) still passed.
fn set_option(
    benchmark: &mut Map<String, Value>,
    target: &str,
    yaml: aiperf_core::config::authoring::descriptor::CanonicalYamlSurface,
    value: Value,
) {
    let (parents, leaf) = match target.rsplit_once('.') {
        Some((parents, leaf)) => (Some(parents), leaf),
        None => (None, target),
    };
    let mut container = benchmark;
    for segment in parents.into_iter().flat_map(|parents| parents.split('.')) {
        container = section_container(container, segment);
    }
    let canonical_leaf = yaml.canonical.rsplit('.').next().unwrap_or(yaml.canonical);
    let mut spellings: BTreeSet<String> = std::iter::once(canonical_leaf.to_owned())
        .chain(yaml.aliases.iter().map(|alias| (*alias).to_owned()))
        .collect();
    let twins: Vec<String> = spellings
        .iter()
        .map(|spelling| to_camel(spelling))
        .collect();
    spellings.extend(twins);
    for spelling in &spellings {
        container.remove(spelling.as_str());
    }
    container.insert(advertised_leaf(parents.unwrap_or(""), leaf), value);
}

/// pydantic `to_camel` of a snake_case key segment.
pub(crate) fn to_camel(segment: &str) -> String {
    let mut out = String::with_capacity(segment.len());
    let mut upper = false;
    for ch in segment.chars() {
        if ch == '_' {
            upper = !out.is_empty();
        } else if upper {
            out.extend(ch.to_uppercase());
            upper = false;
        } else {
            out.push(ch);
        }
    }
    out
}

/// The CRD-advertised spelling of a leaf key: camelCase everywhere except
/// inside the `agent` subtree, the recorded native-only snake_case
/// carve-out.
/// `parents` is the dotted path of the leaf's container below `benchmark`.
fn advertised_leaf(parents: &str, leaf: &str) -> String {
    if parents == "agent" || parents.starts_with("agent.") {
        leaf.to_owned()
    } else {
        to_camel(leaf)
    }
}

/// The mapping for `section` below `benchmark`, under the advertised
/// camelCase spelling. The benchmark level advertises camelCase section
/// names only, so a document-authored snake spelling is renamed when the
/// encoder writes into the section (the Config-v2 decode accepts both
/// spellings; the rename matters only at admission, which prunes
/// unadvertised keys).
#[expect(
    clippy::unreachable,
    reason = "invariant: a non-mapping slot is replaced with a mapping just above"
)]
fn section_container<'a>(
    benchmark: &'a mut Map<String, Value>,
    section: &str,
) -> &'a mut Map<String, Value> {
    let camel = to_camel(section);
    if camel != section
        && benchmark.contains_key(section)
        && !benchmark.contains_key(&camel)
        && let Some(value) = benchmark.remove(section)
    {
        benchmark.insert(camel.clone(), value);
    }
    let child = benchmark
        .entry(camel)
        .or_insert_with(|| Value::Object(Map::new()));
    if !child.is_object() {
        *child = Value::Object(Map::new());
    }
    if let Value::Object(child) = child {
        child
    } else {
        unreachable!("just replaced with a mapping")
    }
}

/// The AIPerfJob CRD's structural schema for `spec`, parsed once from the
/// embedded Helm template (the same source the CRD generator splices and
/// `check-crds` pins). Go-template lines belong to the Helm skeleton around
/// the generated schema and are stripped before parsing.
pub(crate) fn job_spec_schema() -> Result<&'static Value> {
    static SCHEMA: std::sync::OnceLock<Result<Value, String>> = std::sync::OnceLock::new();
    SCHEMA
        .get_or_init(|| {
            let template = include_str!(
                "../../../../deploy/helm/aiperf-operator/templates/crd-aiperfjob.yaml"
            );
            let stripped = template
                .lines()
                .filter(|line| !line.contains("{{") && !line.contains("}}"))
                .collect::<Vec<_>>()
                .join("\n");
            let crd: Value = serde_yaml::from_str(&stripped)
                .map_err(|error| format!("parse the embedded AIPerfJob CRD template: {error}"))?;
            crd.pointer("/spec/versions/0/schema/openAPIV3Schema/properties/spec")
                .cloned()
                .ok_or_else(|| "the embedded AIPerfJob CRD template has no spec schema".to_owned())
        })
        .as_ref()
        .map_err(|error| anyhow::anyhow!("{error}"))
}

/// The AIPerfJob CRD's structural schema for `spec.benchmark`.
fn job_benchmark_schema() -> Result<&'static Value> {
    job_spec_schema()?
        .pointer("/properties/benchmark")
        .ok_or_else(|| {
            anyhow::anyhow!("the embedded AIPerfJob CRD template has no spec.benchmark schema")
        })
}

/// Normalize every key of the embedded Config-v2 `benchmark` document to the
/// spelling the CRD's structural schema advertises. The apiserver prunes
/// keys the schema does not advertise while the Config-v2 decoder accepts
/// both spellings, so an authored snake_case key would vanish at admission
/// while the reproduction check still passed: rename it to the advertised
/// camelCase spelling, and refuse a key with no advertised spelling at all
/// instead of letting it prune silently. Free-form subtrees — schema nodes
/// with `x-kubernetes-preserve-unknown-fields`, map-typed
/// `additionalProperties`, or no field advertisement at all — keep their
/// keys untouched: admission preserves them and their keys are user data
/// (header names, SLO names, factory payloads), never field spellings.
pub(crate) fn normalize_advertised_benchmark_keys(
    benchmark: &mut Map<String, Value>,
) -> Result<()> {
    let schema = job_benchmark_schema()?;
    let mut node = Value::Object(std::mem::take(benchmark));
    normalize_node(schema, &mut node, "benchmark")?;
    let Value::Object(map) = node else {
        anyhow::bail!("benchmark key normalization replaced the benchmark mapping");
    };
    *benchmark = map;
    Ok(())
}

/// The recursive walk behind [`normalize_advertised_benchmark_keys`].
fn normalize_node(schema: &Value, node: &mut Value, path: &str) -> Result<()> {
    if schema.get("x-kubernetes-preserve-unknown-fields") == Some(&Value::Bool(true)) {
        return Ok(());
    }
    match node {
        Value::Object(map) => {
            if let Some(properties) = schema.get("properties").and_then(Value::as_object) {
                rename_to_advertised(map, properties, path)?;
                for (key, value) in map.iter_mut() {
                    if let Some(child) = properties.get(key) {
                        normalize_node(child, value, &format!("{path}.{key}"))?;
                    }
                }
            } else if let Some(additional) = schema.get("additionalProperties")
                && additional.is_object()
            {
                for (key, value) in map.iter_mut() {
                    normalize_node(additional, value, &format!("{path}.{key}"))?;
                }
            }
            Ok(())
        }
        Value::Array(items) => {
            if let Some(item_schema) = schema.get("items") {
                for (index, item) in items.iter_mut().enumerate() {
                    normalize_node(item_schema, item, &format!("{path}[{index}]"))?;
                }
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Rename every key of `map` that the schema's `properties` does not
/// advertise to its advertised camelCase spelling. A key with no advertised
/// spelling at all is refused: it would be pruned at admission no matter how
/// it is spelled. The `agent` subtree needs no carve-out here — its
/// advertised spellings are snake_case, so an authored snake key is already
/// advertised and a camel key has no advertised twin to rename to.
fn rename_to_advertised(
    map: &mut Map<String, Value>,
    properties: &Map<String, Value>,
    path: &str,
) -> Result<()> {
    let keys: Vec<String> = map.keys().cloned().collect();
    for key in keys {
        if properties.contains_key(&key) {
            continue;
        }
        let camel = to_camel(&key);
        if camel != key && properties.contains_key(&camel) {
            // The encoder's own writes already use the advertised spelling;
            // on a collision the compiled (camel) value wins, as in
            // `set_option`. A validated document cannot carry both spellings
            // of one field (the decoder rejects the duplicate).
            let Some(value) = map.remove(&key) else {
                anyhow::bail!("{path}.{key} vanished while renaming it to {camel}");
            };
            map.entry(camel).or_insert(value);
            continue;
        }
        anyhow::bail!(
            "{path}.{key} is not advertised by the AIPerfJob CRD: the apiserver prunes \
             unadvertised keys at admission, so author the advertised spelling instead"
        );
    }
    Ok(())
}

fn is_reference_without_literal(value: &Value) -> bool {
    fn reference(text: &str) -> bool {
        let Some(expression) = text
            .strip_prefix("${")
            .and_then(|text| text.strip_suffix('}'))
        else {
            return false;
        };
        let (name, default) = expression.split_once(':').unwrap_or((expression, ""));
        let valid_name = name
            .bytes()
            .next()
            .is_some_and(|byte| byte.is_ascii_alphabetic() || byte == b'_')
            && name
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_');
        valid_name && (default.is_empty() || reference(default))
    }
    value.as_str().is_some_and(reference)
}

fn template_value_is_reference(template: &Value, is_reference: &dyn Fn(&Value) -> bool) -> bool {
    is_reference(
        template
            .as_object()
            .and_then(|template| template.get("body"))
            .unwrap_or(template),
    )
}

/// Redact, in the emitted `benchmark` document, credentials that reach
/// Kubernetes pods through Secret-backed env vars (checked before submission by
/// `aiperf_kube::jobs::credential_transport::validate_kubernetes_credential_transport`): default and named
/// API keys, sensitive headers, endpoint URLs, authenticated proxy URLs,
/// credential-bearing request templates, dataset paths, and endpoint control
/// paths. Profiler bodies and target URLs stay exact; control paths restore
/// through exact private slots. Document literals are rewritten to the redaction
/// placeholder like CLI- or env-authored values, so those Secret-routed
/// credentials never ride the CR.
pub(crate) fn redact_document_credentials(benchmark: &mut Map<String, Value>) {
    redact_dataset_paths(benchmark);
    redact_scrape_and_sink_urls(benchmark);
    // Only a full-value reference with no literal default is preserved for
    // isolated operator resolution. Mixed values and literal fallbacks contain
    // cleartext spans and must use a Secret slot instead.
    let is_reference = is_reference_without_literal;
    for key in ["endpointProfiles", "endpoint_profiles"] {
        if let Some(profiles) = benchmark.get_mut(key).and_then(Value::as_object_mut) {
            for endpoint in profiles.values_mut().filter_map(Value::as_object_mut) {
                redact_document_endpoint(endpoint, &is_reference);
            }
        }
    }
    let Some(endpoint) = benchmark.get_mut("endpoint").and_then(Value::as_object_mut) else {
        return;
    };
    redact_document_endpoint(endpoint, &is_reference);
}

/// Redact URL credentials (userinfo and sensitive query parameters) in the
/// server-metrics and GPU-telemetry scrape URLs and in the exporter/sink URLs
/// (`otel.metricsUrl`, `mlflow.trackingUri`, `wandb.syncUrl`), in either
/// spelling. The exported `input_config` already redacts these
/// ([`aiperf_core::config::redact::redact_input_config`]); the public CR must not
/// be the weaker boundary. No Secret transport carries them, so a credential
/// that is redacted here does not reproduce the compiled run and
/// [`verify_reproduces`] refuses the encoding by name instead of letting the CR
/// hold either the secret or a placeholder the pods would execute.
fn redact_scrape_and_sink_urls(benchmark: &mut Map<String, Value>) {
    use aiperf_core::model::exchange::redact::redact_url;

    fn redact_value(value: &mut Value) {
        match value {
            Value::String(text) => {
                if !is_reference_without_literal(&Value::String(text.clone())) {
                    *text = redact_url(text);
                }
            }
            Value::Array(items) => items.iter_mut().for_each(redact_value),
            _ => {}
        }
    }

    for section in [
        "serverMetrics",
        "server_metrics",
        "gpuTelemetry",
        "gpu_telemetry",
    ] {
        match benchmark.get_mut(section) {
            // The URL shorthands: one URL string or a list of them.
            Some(value @ (Value::String(_) | Value::Array(_))) => redact_value(value),
            Some(Value::Object(fields)) => {
                for key in ["urls", "url"] {
                    if let Some(value) = fields.get_mut(key) {
                        redact_value(value);
                    }
                }
            }
            _ => {}
        }
    }
    for (section, keys) in [
        ("otel", ["metricsUrl", "metrics_url"]),
        ("mlflow", ["trackingUri", "tracking_uri"]),
        ("wandb", ["syncUrl", "sync_url"]),
    ] {
        if let Some(fields) = benchmark.get_mut(section).and_then(Value::as_object_mut) {
            for key in keys {
                if let Some(value) = fields.get_mut(key) {
                    redact_value(value);
                }
            }
        }
    }
}

/// Redact the Secret-restorable fields of one authored endpoint profile while
/// preserving Config-v2 environment references.
fn redact_document_endpoint(
    endpoint: &mut Map<String, Value>,
    is_reference: &dyn Fn(&Value) -> bool,
) {
    use aiperf_core::model::exchange::redact::REDACTED_VALUE;
    use aiperf_core::model::exchange::redact::is_sensitive_header_name;
    use aiperf_core::model::exchange::redact::redact_url;
    let secrets = aiperf_core::model::exchange::redact::endpoint_secret_values(endpoint);
    for field in ["path", "readiness_path", "readinessPath"] {
        if !endpoint.get(field).is_some_and(is_reference) {
            aiperf_core::model::exchange::redact::redact_endpoint_path_field(
                endpoint, field, &secrets,
            );
        }
    }
    for reset_key in ["reset_kv_cache", "resetKvCache"] {
        if let Some(reset) = endpoint.get_mut(reset_key).and_then(Value::as_object_mut)
            && !reset.get("path").is_some_and(is_reference)
        {
            aiperf_core::model::exchange::redact::redact_endpoint_path_field(
                reset, "path", &secrets,
            );
        }
    }
    for profiler_key in ["server_profiler", "serverProfiler"] {
        if let Some(profiler) = endpoint
            .get_mut(profiler_key)
            .and_then(Value::as_object_mut)
        {
            for field in ["start_path", "startPath", "stop_path", "stopPath"] {
                if !profiler.get(field).is_some_and(is_reference) {
                    aiperf_core::model::exchange::redact::redact_endpoint_path_field(
                        profiler, field, &secrets,
                    );
                }
            }
        }
    }
    for key in ["apiKey", "api_key"] {
        if endpoint
            .get(key)
            .and_then(Value::as_str)
            .is_some_and(|value| !value.is_empty())
            && !endpoint.get(key).is_some_and(is_reference)
        {
            endpoint.insert(key.to_owned(), Value::String(REDACTED_VALUE.to_owned()));
        }
    }
    if let Some(headers) = endpoint.get_mut("headers").and_then(Value::as_object_mut) {
        for (name, value) in headers.iter_mut() {
            if is_sensitive_header_name(&name.to_lowercase())
                && value.is_string()
                && !is_reference(value)
            {
                *value = Value::String(REDACTED_VALUE.to_owned());
            }
        }
    }
    for key in ["urls", "url"] {
        match endpoint.get_mut(key) {
            Some(Value::Array(urls)) => {
                for url in urls.iter_mut() {
                    if let Some(text) = url.as_str() {
                        *url = Value::String(redact_url(text));
                    }
                }
            }
            Some(value) => {
                if let Some(text) = value.as_str() {
                    let redacted = redact_url(text);
                    *value = Value::String(redacted);
                }
            }
            None => {}
        }
    }
    aiperf_core::config::redact::redact_endpoint_proxy(endpoint);
    if !endpoint
        .get("template")
        .is_some_and(|template| template_value_is_reference(template, is_reference))
        && let Some(template) = endpoint.get_mut("template")
    {
        redact_credential_template(template);
    }
    if !endpoint
        .get("extra")
        .and_then(Value::as_object)
        .and_then(|extra| extra.get("payload_template"))
        .is_some_and(|template| template_value_is_reference(template, is_reference))
        && let Some(template) = endpoint
            .get_mut("extra")
            .and_then(Value::as_object_mut)
            .and_then(|extra| extra.get_mut("payload_template"))
    {
        redact_credential_template(template);
    }
}

/// Rewrite every authored dataset `path` that carries a credential to its
/// redacted form, in place.
///
/// A presigned URL keeps its bearer credential in the query string and a
/// credentialed URL may carry userinfo, so the authored `path` is a
/// credential exactly like an endpoint URL. The dataset-specific redactor
/// checks the remote scheme before applying URL heuristics, keeping local
/// paths and credential-free references byte-stable. The `datasets:` list,
/// the singular `dataset:` shorthand, and the authored-provenance
/// `input_config_datasets` map are all covered. A `${VAR}` reference in a
/// non-credential position is not a cleartext credential and keeps its bytes,
/// but it is not proof about the whole value either: a remote path that also
/// carries a cleartext signature still loses the signature, and a
/// `${VAR:default}` reference wrapping the whole value keeps its reference
/// bytes while losing the credential inside the default
/// ([`aiperf_core::model::exchange::redact::redact_dataset_path`]).
fn redact_dataset_paths(benchmark: &mut Map<String, Value>) {
    fn redact_one(dataset: &mut Value) {
        let Some(path) = dataset.get_mut("path") else {
            return;
        };
        let Some(text) = path.as_str() else {
            return;
        };
        *path = Value::String(aiperf_core::model::exchange::redact::redact_dataset_path(
            text,
        ));
    }
    if let Some(datasets) = benchmark.get_mut("datasets").and_then(Value::as_array_mut) {
        for dataset in datasets.iter_mut() {
            redact_one(dataset);
        }
    }
    if let Some(dataset) = benchmark.get_mut("dataset") {
        redact_one(dataset);
    }
    if let Some(datasets) = benchmark
        .get_mut("input_config_datasets")
        .and_then(Value::as_object_mut)
    {
        for dataset in datasets.values_mut() {
            redact_one(dataset);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn authored_benchmark_pairs_public_selectors_by_original_dataset_index() {
        let source = "schemaVersion: '2.0'\nbenchmark:\n  model: m\n  endpoint: {url: http://localhost:8000}\n  dataset: {type: file, path: ./prompts.jsonl, format: single_turn, sampling: sequential}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\n";
        let mut run =
            aiperf_workloads::resolve::options::config::env::without_host_local_env_overlays(
                || {
                    aiperf_workloads::resolve::config::materialize::materialize_config_v2_source(
                        source,
                    )
                },
            )
            .unwrap()
            .run;
        let first = run.cfg.datasets.as_ref().unwrap()[0].clone();
        let mtbench = serde_json::from_value(serde_json::json!({
            "type": "public",
            "name": "spec_al_mtbench",
            "format": "mt_bench",
            "source": {},
            "options": {},
            "sampling": "sequential"
        }))
        .unwrap();
        let gsm8k = serde_json::from_value(serde_json::json!({
            "type": "public",
            "name": "spec_al_gsm8k",
            "format": "spec_al_gsm8k",
            "source": {},
            "options": {},
            "sampling": "sequential"
        }))
        .unwrap();
        run.cfg.datasets = Some(vec![first, mtbench, gsm8k]);
        run.cfg
            .input_config_fields
            .as_mut()
            .expect("document provenance")
            .insert("datasets".to_owned());
        let encoded = authored_benchmark(&run, None, None, None, None, false).unwrap();
        let datasets = encoded["datasets"].as_array().expect("encoded datasets");
        assert_eq!(datasets.len(), 3);
        assert_eq!(datasets[1]["dataset"], "spec_al_mtbench");
        assert_eq!(datasets[2]["dataset"], "spec_al_gsm8k");
    }

    #[test]
    fn projected_models_replace_shorthand_without_a_document_baseline() {
        let source = "schemaVersion: '2.0'\nbenchmark:\n  model: mock-model\n  endpoint: {url: http://localhost:8000}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\n";
        let local =
            aiperf_workloads::resolve::options::config::env::without_config_v2_env_overlays(|| {
                aiperf_workloads::resolve::config::materialize::materialize_config_v2_source(source)
            })
            .unwrap()
            .run;
        let document: Value = serde_yaml::from_str(source).unwrap();
        for baseline in [None, Some(&local)] {
            let encoded =
                Value::Object(authored_document(&local, Some(&document), baseline).unwrap());
            let benchmark = &encoded["benchmark"];
            assert_ne!(
                benchmark.get("model").is_some(),
                benchmark.get("models").is_some()
            );
            if baseline.is_none() {
                assert_eq!(benchmark["models"]["items"][0]["name"], "mock-model");
            } else {
                assert_eq!(benchmark["model"], "mock-model");
            }
            let remote =
                aiperf_workloads::resolve::options::config::env::without_config_v2_env_overlays(
                    || {
                        crate::kube::inline_records::materialize_spec(
                            &encoded,
                            None,
                            None,
                            Some(local.artifact_dir.clone()),
                        )
                    },
                )
                .expect("one model spelling rematerializes")
                .run;
            verify_reproduces(&local, &remote, "AIPerfJob", "author settings in --config")
                .expect("model identity and the complete run reproduce");
        }
    }

    #[test]
    fn strategy_only_model_projection_preserves_items() {
        for declaration in [
            "model: m",
            "models: [a, b]",
            "models: {strategy: weighted, items: [{name: a, weight: 0.25, lora: adapter-a}, {name: b, weight: 0.75}]}",
        ] {
            let source = format!(
                "schemaVersion: '2.0'\nbenchmark:\n  {declaration}\n  endpoint: {{url: http://localhost:8000}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases: {{type: concurrency, concurrency: 1, requests: 1}}\n"
            );
            let baseline = aiperf_workloads::resolve::options::config::env::without_config_v2_env_overlays(|| {
                aiperf_workloads::resolve::config::materialize::materialize_config_v2_source(&source)
            })
            .unwrap()
            .run;
            let mut local = baseline.clone();
            local.cfg.models.as_mut().unwrap().strategy =
                aiperf_core::config::model::models::ModelStrategy::Random;
            // The real CLI overlay records this path as authored; mutating only
            // the resolved value would correctly leave it out of the projection.
            local
                .cfg
                .input_config_fields
                .as_mut()
                .expect("document provenance")
                .insert("models.strategy".to_owned());
            let document: Value = serde_yaml::from_str(&source).unwrap();
            let encoded =
                Value::Object(authored_document(&local, Some(&document), Some(&baseline)).unwrap());
            assert!(encoded["benchmark"].get("model").is_none());
            assert_eq!(encoded["benchmark"]["models"]["strategy"], "random");
            let remote =
                aiperf_workloads::resolve::options::config::env::without_config_v2_env_overlays(
                    || {
                        crate::kube::inline_records::materialize_spec(
                            &encoded,
                            None,
                            None,
                            Some(local.artifact_dir.clone()),
                        )
                    },
                )
                .expect("strategy-only projection keeps the required model items")
                .run;
            verify_reproduces(&local, &remote, "AIPerfJob", "author settings in --config")
                .expect("strategy and every original model item reproduce");
        }
    }

    #[test]
    fn authored_document_drops_null_seed_aliases_and_writes_only_the_resolved_seed() {
        let source = "schemaVersion: '2.0'\nbenchmark:\n  model: m\n  endpoint: {url: http://localhost:8000}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\n";
        let mut run =
            aiperf_workloads::resolve::options::config::env::without_host_local_env_overlays(
                || {
                    aiperf_workloads::resolve::config::materialize::materialize_config_v2_source(
                        source,
                    )
                },
            )
            .unwrap()
            .run;
        for alias in ["randomSeed", "random_seed"] {
            let mut document: Value = serde_yaml::from_str(source).unwrap();
            document[alias] = Value::Null;
            for seed in [None, Some(0), Some(42)] {
                run.random_seed = seed;
                let encoded = authored_document(&run, Some(&document), Some(&run)).unwrap();
                assert!(!encoded.contains_key("random_seed"));
                match seed {
                    Some(seed) => assert_eq!(encoded["randomSeed"], Value::from(seed)),
                    None => assert!(!encoded.contains_key("randomSeed")),
                }
            }
        }
    }

    #[test]
    fn profiler_document_reproduces_with_exact_body_and_urls() {
        let source = "schemaVersion: '2.0'\nbenchmark:\n  model: m\n  endpoint:\n    url: http://localhost:8000\n    serverProfiler:\n      urls: ['http://worker:9090/path?token=profiler-secret']\n      startBody: {num_steps: 2, nested: {keep: true}}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\n";
        let run = aiperf_workloads::resolve::options::config::env::without_host_local_env_overlays(
            || aiperf_workloads::resolve::config::materialize::materialize_config_v2_source(source),
        )
        .unwrap()
        .run;
        let document: Value = serde_yaml::from_str(source).unwrap();
        let encoded = authored_document(&run, Some(&document), Some(&run)).unwrap();
        assert_eq!(
            encoded["benchmark"]["endpoint"]["serverProfiler"]["startBody"]["num_steps"],
            2
        );
        assert_eq!(
            encoded["benchmark"]["endpoint"]["serverProfiler"]["urls"][0],
            "http://worker:9090/path?token=profiler-secret"
        );
        let remote =
            aiperf_workloads::resolve::options::config::env::without_host_local_env_overlays(
                || {
                    aiperf_workloads::resolve::config::materialize::materialize_config_v2_source(
                        &serde_yaml::to_string(&encoded).unwrap(),
                    )
                },
            )
            .unwrap()
            .run;
        verify_reproduces(
            &run,
            &remote,
            "AIPerfJob",
            "author these settings in --config instead",
        )
        .expect("profiler document reproduces exactly");
        assert_eq!(
            remote
                .cfg
                .endpoint
                .as_ref()
                .unwrap()
                .server_profiler
                .as_ref()
                .unwrap()
                .start_body,
            run.cfg
                .endpoint
                .as_ref()
                .unwrap()
                .server_profiler
                .as_ref()
                .unwrap()
                .start_body
        );

        let mut mismatched = remote.clone();
        mismatched
            .cfg
            .endpoint
            .as_mut()
            .unwrap()
            .server_profiler
            .as_mut()
            .unwrap()
            .start_body
            .as_mut()
            .unwrap()
            .insert("num_steps".to_owned(), Value::from(3));
        let error = verify_reproduces(
            &run,
            &mismatched,
            "AIPerfJob",
            "author these settings in --config instead",
        )
        .expect_err("an executable profiler mismatch must fail")
        .to_string();
        assert!(
            error.contains("would not reproduce this benchmark"),
            "{error}"
        );
        assert!(error.contains("receiver-stable"), "{error}");
        assert!(!error.contains("credential-bearing"), "{error}");
    }

    #[test]
    fn named_template_mismatch_keeps_receiver_stable_guidance() {
        let source = "schemaVersion: '2.0'\nbenchmark:\n  model: m\n  endpoint: {url: 'http://localhost:8000'}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\n";
        let mut local =
            aiperf_workloads::resolve::options::config::env::without_host_local_env_overlays(
                || {
                    aiperf_workloads::resolve::config::materialize::materialize_config_v2_source(
                        source,
                    )
                },
            )
            .unwrap()
            .run;
        local.cfg.endpoint_profiles.insert(
            "named".to_owned(),
            serde_json::json!({
                "type": "chat",
                "urls": ["http://localhost:8000/v1"],
                "template": "{\"prompt\":\"first\",\"safe\":1}"
            }),
        );
        let mut remote = local.clone();
        remote.cfg.endpoint_profiles["named"]["template"] =
            Value::String("{\"prompt\":\"second\",\"safe\":1}".to_owned());

        let error = verify_reproduces(
            &local,
            &remote,
            "AIPerfJob",
            "author these settings in --config instead",
        )
        .expect_err("an executable template mismatch must fail")
        .to_string();
        assert!(
            error.contains("would not reproduce this benchmark"),
            "{error}"
        );
        assert!(error.contains("receiver-stable"), "{error}");
        assert!(!error.contains("credential-bearing"), "{error}");
    }

    fn yaml_surface(
        canonical: &'static str,
        aliases: &'static [&'static str],
    ) -> aiperf_core::config::authoring::descriptor::CanonicalYamlSurface {
        aiperf_core::config::authoring::descriptor::CanonicalYamlSurface { canonical, aliases }
    }

    /// The written key is the CRD-advertised camelCase spelling, and every
    /// other accepted spelling of the leaf is removed from the container.
    #[test]
    fn set_option_writes_the_advertised_spelling() {
        let mut benchmark: Map<String, Value> = serde_json::from_str(
            r#"{"endpoint": {"url_strategy": "round_robin", "urlStrategy": "round_robin", "timeout": 5}}"#,
        )
        .expect("benchmark fixture");
        set_option(
            &mut benchmark,
            "endpoint.url_strategy",
            yaml_surface("url_strategy", &["urlStrategy"]),
            Value::String("pooled".to_owned()),
        );
        let endpoint = benchmark["endpoint"].as_object().expect("endpoint map");
        assert_eq!(
            endpoint.get("urlStrategy"),
            Some(&Value::String("pooled".to_owned()))
        );
        assert!(!endpoint.contains_key("url_strategy"));
        assert_eq!(endpoint.get("timeout"), Some(&Value::from(5)));
    }

    /// A declared camel-canonical leaf (`apiKey`) stays camel; its snake
    /// alias is removed.
    #[test]
    fn set_option_keeps_a_camel_canonical_leaf() {
        let mut benchmark: Map<String, Value> =
            serde_json::from_str(r#"{"endpoint": {"api_key": "sk-old"}}"#).expect("fixture");
        set_option(
            &mut benchmark,
            "endpoint.api_key",
            yaml_surface("apiKey", &["api_key"]),
            Value::String("<redacted>".to_owned()),
        );
        let endpoint = benchmark["endpoint"].as_object().expect("endpoint map");
        assert_eq!(
            endpoint.get("apiKey"),
            Some(&Value::String("<redacted>".to_owned()))
        );
        assert!(!endpoint.contains_key("api_key"));
    }

    /// Missing sections are created under the advertised camelCase spelling,
    /// and a document-authored snake spelling is renamed when the encoder
    /// writes into the section (the CRD advertises camelCase section names).
    #[test]
    fn section_container_uses_the_advertised_spelling() {
        let mut benchmark = Map::new();
        section_container(&mut benchmark, "dataset_streams");
        assert!(benchmark.contains_key("datasetStreams"));

        let mut benchmark: Map<String, Value> =
            serde_json::from_str(r#"{"dataset_streams": {"reliability": {}}}"#).expect("fixture");
        let container = section_container(&mut benchmark, "dataset_streams");
        container.insert("reliability".to_owned(), Value::Object(Map::new()));
        assert!(benchmark.contains_key("datasetStreams"));
        assert!(!benchmark.contains_key("dataset_streams"));
    }

    /// The `agent` subtree keeps its recorded snake_case carve-out.
    #[test]
    fn agent_subtree_keys_stay_snake() {
        assert_eq!(
            advertised_leaf("agent", "child_model_calls"),
            "child_model_calls"
        );
        assert_eq!(advertised_leaf("agent.limits", "max_total"), "max_total");
        assert_eq!(advertised_leaf("endpoint", "url_strategy"), "urlStrategy");
        assert_eq!(advertised_leaf("", "agentx_fast"), "agentxFast");
    }

    /// Credentials in the emitted document are redaction placeholders;
    /// `${VAR}` template references are not credentials and stay intact.
    #[test]
    fn redact_document_credentials_redacts_literals_only() {
        let mut benchmark: Map<String, Value> = serde_json::from_str(
            r#"{"endpoint": {
                "apiKey": "sk-secret",
                "headers": {"Authorization": "Bearer tok", "X-Trace": "keep"},
                "urls": ["http://user:pass@host:8000/v1", "http://plain.test"],
                "serverProfiler": {
                    "urls": ["http://worker:9090?token=profiler-secret"],
                    "startBody": {"token": "keep-executable-body"}
                },
                "template": "${PROMPT_TEMPLATE}"
            }}"#,
        )
        .expect("fixture");
        redact_document_credentials(&mut benchmark);
        let endpoint = &benchmark["endpoint"];
        assert_eq!(endpoint["apiKey"], Value::String("<redacted>".to_owned()));
        assert_eq!(
            endpoint["headers"]["Authorization"],
            Value::String("<redacted>".to_owned())
        );
        assert_eq!(
            endpoint["headers"]["X-Trace"],
            Value::String("keep".to_owned())
        );
        assert_eq!(
            endpoint["urls"][0],
            Value::String("http://<redacted>@host:8000/v1".to_owned())
        );
        assert_eq!(
            endpoint["urls"][1],
            Value::String("http://plain.test".to_owned())
        );
        assert_eq!(
            endpoint["serverProfiler"]["urls"][0],
            "http://worker:9090?token=profiler-secret"
        );
        assert_eq!(
            endpoint["serverProfiler"]["startBody"]["token"],
            "keep-executable-body"
        );
        assert_eq!(
            endpoint["template"],
            Value::String("${PROMPT_TEMPLATE}".to_owned())
        );
    }

    #[test]
    fn named_profile_document_credentials_are_redacted() {
        let mut benchmark: Map<String, Value> = serde_json::from_value(serde_json::json!({
            "endpointProfiles": {
                "camel": {
                    "apiKey": "named-camel-secret",
                    "headers": {"Authorization": "named-header-secret", "X-Trace": "keep"},
                    "urls": ["http://user:named-url-secret@host:8000/v1?token=named-query-secret&keep=1"]
                }
            },
            "endpoint_profiles": {
                "snake": {
                    "api_key": "named-snake-secret",
                    "url": "http://user:named-singular-secret@host:8001/v1",
                    "proxy": "http://user:named-proxy-secret@proxy:3128"
                }
            }
        }))
        .unwrap();
        redact_document_credentials(&mut benchmark);
        let camel = &benchmark["endpointProfiles"]["camel"];
        assert_eq!(camel["apiKey"], "<redacted>");
        assert_eq!(camel["headers"]["Authorization"], "<redacted>");
        assert_eq!(camel["headers"]["X-Trace"], "keep");
        assert_eq!(
            camel["urls"][0],
            "http://<redacted>@host:8000/v1?token=<redacted>&keep=1"
        );
        let snake = &benchmark["endpoint_profiles"]["snake"];
        assert_eq!(snake["api_key"], "<redacted>");
        assert_eq!(snake["url"], "http://<redacted>@host:8001/v1");
        assert_eq!(snake["proxy"], "http://<redacted>@proxy:3128");
    }

    #[test]
    fn document_templates_and_mixed_credentials_use_secret_slots() {
        let benign_jinja = "{\"text\": {{ texts|tojson }}}";
        let mut benchmark: Map<String, Value> = serde_json::from_value(serde_json::json!({
            "endpointProfiles": {
                "mixed": {
                    "apiKey": "sk-live-${SUFFIX:public}",
                    "headers": {
                        "Authorization": "Bearer live-secret-${SUFFIX:public}",
                        "X-Pure": "${API_TOKEN}"
                    },
                    "template": "{\"api_key\":\"json-template-secret\"}"
                },
                "jinja": {
                    "template": "{\"headers\":{\"Authorization\":\"Bearer jinja-secret\"},\"texts\": {{ texts|tojson }}}"
                },
                "named": {"template": "nv-embedqa"},
                "benign": {"template": benign_jinja},
                "pure": {"apiKey": "${API_KEY}"},
                "fallback": {"apiKey": "${API_KEY:sk-live-fallback}"},
                "nested": {"apiKey": "${A:${B}}"},
                "structured": {
                    "template": {
                        "body": "{\"api_key\":\"structured-secret\"}",
                        "responseField": "text"
                    }
                },
                "extraTemplate": {
                    "extra": {"payload_template": "{\"api_key\":\"extra-secret\"}"}
                },
                "substitution": {"template": "{\"token\": {{ token|tojson }}}"},
                "singleQuote": {"template": "{{ {'api_key': 'single-secret'} | tojson }}"},
                "profiler": {"serverProfiler": {"startBody": {"template": "backend-default"}}}
            }
        }))
        .unwrap();
        redact_document_credentials(&mut benchmark);
        let profiles = &benchmark["endpointProfiles"];
        assert_eq!(profiles["mixed"]["apiKey"], "<redacted>");
        assert_eq!(profiles["mixed"]["headers"]["Authorization"], "<redacted>");
        assert_eq!(profiles["mixed"]["headers"]["X-Pure"], "${API_TOKEN}");
        assert_eq!(profiles["mixed"]["template"], "<redacted>");
        assert_eq!(profiles["jinja"]["template"], "<redacted>");
        assert_eq!(profiles["named"]["template"], "nv-embedqa");
        assert_eq!(profiles["benign"]["template"], benign_jinja);
        assert_eq!(profiles["pure"]["apiKey"], "${API_KEY}");
        assert_eq!(profiles["fallback"]["apiKey"], "<redacted>");
        assert_eq!(profiles["nested"]["apiKey"], "${A:${B}}");
        assert_eq!(profiles["structured"]["template"]["body"], "<redacted>");
        assert_eq!(profiles["structured"]["template"]["responseField"], "text");
        assert_eq!(
            profiles["extraTemplate"]["extra"]["payload_template"],
            "<redacted>"
        );
        assert_eq!(
            profiles["substitution"]["template"],
            "{\"token\": {{ token|tojson }}}"
        );
        assert_eq!(profiles["singleQuote"]["template"], "<redacted>");
        assert_eq!(
            profiles["profiler"]["serverProfiler"]["startBody"]["template"],
            "backend-default"
        );
    }

    #[test]
    fn authored_document_refuses_nonrestorable_named_credentials() {
        let source = "schemaVersion: '2.0'\nbenchmark:\n  model: m\n  endpoint: {url: 'http://localhost:8000'}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\n";
        let document: Value = serde_yaml::from_str(source).unwrap();
        let run = aiperf_workloads::resolve::options::config::env::without_host_local_env_overlays(
            || aiperf_workloads::resolve::config::materialize::materialize_config_v2_source(source),
        )
        .unwrap()
        .run;
        for field in ["client_secret", "hf_token"] {
            let mut local = run.clone();
            local
                .cfg
                .input_config_fields
                .get_or_insert_with(Default::default)
                .insert("endpoint_profiles".to_owned());
            local.cfg.endpoint_profiles.insert(
                "named".to_owned(),
                serde_json::json!({
                    "type": "chat",
                    "urls": ["http://localhost:8000/v1"],
                    "extra": {(field): "named-extra-secret"}
                }),
            );
            let error = authored_document(&local, Some(&document), Some(&run))
                .expect_err("non-restorable named credentials must fail closed")
                .to_string();
            assert!(error.contains("no Secret-restorable transport"), "{error}");
            assert!(error.contains("endpoint_profiles/named"), "{error}");
        }
    }

    #[test]
    fn authored_document_allows_benign_generation_extras() {
        let source = "schemaVersion: '2.0'\nbenchmark:\n  model: m\n  endpoint: {url: 'http://localhost:8000'}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\n";
        let document: Value = serde_yaml::from_str(source).unwrap();
        let run = aiperf_workloads::resolve::options::config::env::without_host_local_env_overlays(
            || aiperf_workloads::resolve::config::materialize::materialize_config_v2_source(source),
        )
        .unwrap()
        .run;
        let mut local = run.clone();
        local
            .cfg
            .input_config_fields
            .get_or_insert_with(Default::default)
            .insert("endpoint_profiles".to_owned());
        local.cfg.endpoint_profiles.insert(
            "named".to_owned(),
            serde_json::json!({
                "type": "chat",
                "urls": ["http://localhost:8000/v1"],
                "extra": {
                    "return_token_ids": true,
                    "token_count": 8,
                    "stop_token_ids": [1, 2],
                    "allowed_token_ids": [3, 4],
                    "truncate_prompt_tokens": 512,
                    "spaces_between_special_tokens": true,
                    "session_id": "abc"
                }
            }),
        );
        authored_document(&local, Some(&document), Some(&run))
            .expect("documented benign generation fields must remain submittable");
    }

    #[test]
    fn reproduction_accepts_secret_routed_template_placeholders() {
        let source = "schemaVersion: '2.0'\nbenchmark:\n  model: m\n  endpoint: {url: 'http://localhost:8000'}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\n";
        let run = aiperf_workloads::resolve::options::config::env::without_host_local_env_overlays(
            || aiperf_workloads::resolve::config::materialize::materialize_config_v2_source(source),
        )
        .unwrap()
        .run;
        let mut local = run.clone();
        local
            .cfg
            .input_config_fields
            .get_or_insert_with(Default::default)
            .insert("endpoint_profiles".to_owned());
        local.cfg.endpoint_profiles.insert(
            "named".to_owned(),
            serde_json::json!({
                "type": "chat",
                "urls": ["http://localhost:8000/v1"],
                "template": "{\"api_key\":\"named-template-secret\"}",
                "extra": {"payload_template": "{\"api_key\":\"extra-template-secret\"}"}
            }),
        );
        let mut remote = local.clone();
        remote.cfg.endpoint_profiles["named"]["template"] = Value::String("<redacted>".to_owned());
        remote.cfg.endpoint_profiles["named"]["extra"]["payload_template"] =
            Value::String("<redacted>".to_owned());
        verify_reproduces(&local, &remote, "AIPerfJob", "regenerate the manifest")
            .expect("Secret-routed template placeholders reproduce the local run");
    }

    #[test]
    fn authored_document_redacts_endpoint_control_paths() {
        let source = "schemaVersion: '2.0'\nbenchmark:\n  model: m\n  endpoint:\n    url: 'http://localhost:8000'\n    apiKey: segment-secret\n    headers: {'X-API-KEY': unicode-document-secret}\n    path: /v1/segment-secret/unicode-document-secret?token=query-secret\n    readinessPath: /ready?token=ready-secret\n    resetKvCache: {path: /reset/segment-secret?api_key=reset-secret}\n    serverProfiler: {startPath: /start/segment-secret?token=start-secret, stopPath: /stop?token=stop-secret}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\n";
        let document: Value = serde_yaml::from_str(source).unwrap();
        let run = aiperf_workloads::resolve::options::config::env::without_host_local_env_overlays(
            || aiperf_workloads::resolve::config::materialize::materialize_config_v2_source(source),
        )
        .unwrap()
        .run;
        let encoded = authored_document(&run, Some(&document), Some(&run))
            .expect("document-only baseline encodes");
        let serialized = serde_json::to_string(&encoded).unwrap();
        for secret in [
            "segment-secret",
            "unicode-document-secret",
            "query-secret",
            "ready-secret",
            "reset-secret",
            "start-secret",
            "stop-secret",
        ] {
            assert!(!serialized.contains(secret), "document leaked {secret}");
        }
        let endpoint = &encoded["benchmark"]["endpoint"];
        assert_eq!(endpoint["headers"]["X-API-KEY"], "<redacted>");
        assert_eq!(
            endpoint["path"],
            "/v1/<redacted>/<redacted>?token=<redacted>"
        );
        assert_eq!(endpoint["readinessPath"], "/ready?token=<redacted>");
        assert_eq!(
            endpoint["resetKvCache"]["path"],
            "/reset/<redacted>?api_key=<redacted>"
        );
        assert_eq!(
            endpoint["serverProfiler"]["startPath"],
            "/start/<redacted>?token=<redacted>"
        );
        assert_eq!(
            endpoint["serverProfiler"]["stopPath"],
            "/stop?token=<redacted>"
        );
    }

    #[test]
    fn profiler_restoration_preserves_absent_endpoint_sections() {
        for original in [
            serde_json::json!({}),
            serde_json::json!({"endpoint": {"urls": ["http://localhost:8000"]}}),
            serde_json::json!({"endpoint_profiles": {"secondary": {"serverProfiler": {
                "urls": ["http://worker:9090"],
                "startBody": {"num_steps": 2}
            }}}}),
        ] {
            let mut output = original.clone();
            restore_profiler_projection(&original, &mut output);
            assert_eq!(output, original);
        }
        let original = serde_json::json!({
            "endpoint": {"server_profiler": {"start_body": {"num_steps": 2}}},
            "endpoint_profiles": {"secondary": {"serverProfiler": {
                "startBody": {"num_steps": 3}
            }}}
        });
        let mut projected = serde_json::json!({});
        restore_profiler_projection(&original, &mut projected);
        assert_eq!(projected, serde_json::json!({}));
    }

    #[test]
    fn projection_redacts_endpoint_control_paths_and_preserves_profiler_values() {
        let full = serde_json::json!({
            "endpoint": {
                "api_key": "segment-secret",
                "headers": {"X-API-\u{212A}EY": "unicode-path-secret"},
                "path": "/v1/segment-secret/unicode-path-secret?api_key=direct-secret",
                "readiness_path": "/ready?token=readiness-secret",
                "reset_kv_cache": {"path": "/reset/segment-secret?api_key=reset-secret"},
                "server_profiler": {
                    "urls": ["http://worker:9090?token=profiler-secret"],
                    "start_body": {"num_steps": 2, "nested": {"keep": null}},
                    "start_path": "/start/segment-secret?token=start-secret",
                    "stop_path": "/stop?token=stop-secret"
                }
            },
            "endpoint_profiles": {"secondary": {
                "apiKey": "secondary-segment-secret",
                "readinessPath": "/secondary/secondary-segment-secret",
                "resetKvCache": {"path": "/secondary-reset?api_key=secondary-reset-secret"},
                "serverProfiler": {
                    "urls": ["http://secondary:9090?token=secondary-secret"],
                    "startBody": {"profile_prefix": "secondary-body"},
                    "startPath": "/secondary-start/secondary-segment-secret",
                    "stopPath": "/secondary-stop?token=secondary-stop-secret"
                }
            }}
        });
        let fields = BTreeSet::from([
            "endpoint.api_key".to_owned(),
            "endpoint.headers.X-API-\u{212A}EY".to_owned(),
            "endpoint.path".to_owned(),
            "endpoint.readiness_path".to_owned(),
            "endpoint.reset_kv_cache.path".to_owned(),
            "endpoint.server_profiler.urls".to_owned(),
            "endpoint.server_profiler.start_body".to_owned(),
            "endpoint.server_profiler.start_path".to_owned(),
            "endpoint.server_profiler.stop_path".to_owned(),
            "endpoint_profiles".to_owned(),
        ]);
        let projected = redacted_projection(&full, Some(&fields));
        let serialized = serde_json::to_string(&projected).unwrap();
        for secret in [
            "segment-secret",
            "unicode-path-secret",
            "direct-secret",
            "readiness-secret",
            "reset-secret",
            "start-secret",
            "stop-secret",
            "secondary-segment-secret",
            "secondary-reset-secret",
            "secondary-stop-secret",
        ] {
            assert!(
                !serialized.contains(secret),
                "executable projection leaked {secret}: {serialized}"
            );
        }
        let endpoint = &projected["endpoint"];
        assert_eq!(endpoint["api_key"], "<redacted>");
        assert_eq!(endpoint["headers"]["X-API-\u{212A}EY"], "<redacted>");
        assert_eq!(
            endpoint["path"],
            "/v1/<redacted>/<redacted>?api_key=<redacted>"
        );
        assert_eq!(endpoint["readiness_path"], "/ready?token=<redacted>");
        assert_eq!(
            endpoint["reset_kv_cache"]["path"],
            "/reset/<redacted>?api_key=<redacted>"
        );
        assert_eq!(
            endpoint["server_profiler"]["urls"][0],
            "http://worker:9090?token=profiler-secret"
        );
        assert_eq!(
            endpoint["server_profiler"]["start_body"],
            serde_json::json!({"num_steps": 2, "nested": {"keep": null}})
        );
        assert_eq!(
            endpoint["server_profiler"]["start_path"],
            "/start/<redacted>?token=<redacted>"
        );
        assert_eq!(
            endpoint["server_profiler"]["stop_path"],
            "/stop?token=<redacted>"
        );
        let secondary = &projected["endpoint_profiles"]["secondary"];
        assert_eq!(secondary["apiKey"], "<redacted>");
        assert_eq!(secondary["readinessPath"], "/secondary/<redacted>");
        assert_eq!(
            secondary["resetKvCache"]["path"],
            "/secondary-reset?api_key=<redacted>"
        );
        assert_eq!(
            secondary["serverProfiler"]["urls"][0],
            "http://secondary:9090?token=secondary-secret"
        );
        assert_eq!(
            secondary["serverProfiler"]["startBody"],
            serde_json::json!({"profile_prefix": "secondary-body"})
        );
        assert_eq!(
            secondary["serverProfiler"]["startPath"],
            "/secondary-start/<redacted>"
        );
        assert_eq!(
            secondary["serverProfiler"]["stopPath"],
            "/secondary-stop?token=<redacted>"
        );
    }

    #[test]
    fn encoded_job_spec_download_redacts_structural_control_queries() {
        let full = serde_json::json!({
            "endpoint": {
                "api_key": "encoded-raw-key",
                "path": "/v1/encoded-raw-key",
                "readiness_path": "/ready?token=encoded-ready-secret",
                "reset_kv_cache": {"path": "/reset?api_key=encoded-reset-secret"},
                "server_profiler": {
                    "start_path": "/start?token=encoded-start-secret",
                    "stop_path": "/stop?token=encoded-stop-secret"
                }
            }
        });
        let fields = BTreeSet::from([
            "endpoint.api_key".to_owned(),
            "endpoint.path".to_owned(),
            "endpoint.readiness_path".to_owned(),
            "endpoint.reset_kv_cache.path".to_owned(),
            "endpoint.server_profiler.start_path".to_owned(),
            "endpoint.server_profiler.stop_path".to_owned(),
        ]);
        let projected = redacted_projection(&full, Some(&fields));
        assert_eq!(projected["endpoint"]["api_key"], "<redacted>");
        let downloaded = crate::local_results::redact_download_bytes(
            "job_spec.json",
            serde_json::to_vec(&Value::Object(projected)).unwrap(),
        );
        let text = String::from_utf8(downloaded).unwrap();
        for secret in [
            "encoded-raw-key",
            "encoded-ready-secret",
            "encoded-reset-secret",
            "encoded-start-secret",
            "encoded-stop-secret",
        ] {
            assert!(!text.contains(secret), "encoded job_spec leaked: {text}");
        }
        let value: Value = serde_json::from_str(&text).unwrap();
        let endpoint = &value["endpoint"];
        assert_eq!(endpoint["api_key"], "<redacted>");
        assert_eq!(endpoint["path"], "/v1/<redacted>");
        assert_eq!(endpoint["readiness_path"], "/ready?token=<redacted>");
        assert_eq!(
            endpoint["reset_kv_cache"]["path"],
            "/reset?api_key=<redacted>"
        );
        assert_eq!(
            endpoint["server_profiler"]["start_path"],
            "/start?token=<redacted>"
        );
        assert_eq!(
            endpoint["server_profiler"]["stop_path"],
            "/stop?token=<redacted>"
        );
    }

    #[test]
    fn redact_document_credentials_redacts_named_proxy_literals() {
        let mut benchmark: Map<String, Value> = serde_json::from_str(
            r#"{
                "endpointProfiles": {
                    "camel": {"proxy": "http://camel:camel-secret@proxy.test:3128"}
                },
                "endpoint_profiles": {
                    "snake": {"proxy": "http://snake:snake-secret@proxy.test:3129"}
                }
            }"#,
        )
        .expect("fixture");
        redact_document_credentials(&mut benchmark);
        let serialized = serde_json::to_string(&benchmark).unwrap();
        for secret in ["camel-secret", "snake-secret"] {
            assert!(!serialized.contains(secret), "{serialized}");
        }
        assert_eq!(
            benchmark["endpointProfiles"]["camel"]["proxy"],
            "http://<redacted>@proxy.test:3128"
        );
        assert_eq!(
            benchmark["endpoint_profiles"]["snake"]["proxy"],
            "http://<redacted>@proxy.test:3129"
        );
    }

    /// A credentialed dataset `path` is a credential like an endpoint URL:
    /// the emitted document carries it redacted, while a local path, a
    /// credential-free reference, and a `${VAR}` reference stay authored.
    #[test]
    fn redact_document_credentials_redacts_dataset_paths() {
        let mut benchmark: Map<String, Value> = serde_json::from_str(
            r#"{
                "datasets": [
                    {"type": "file", "path": "https://bucket.test/data.jsonl?X-Amz-Signature=sig-secret&X-Amz-Credential=AKIA"},
                    {"type": "file", "path": "/tmp/local.jsonl"}
                ],
                "dataset": {"type": "file", "path": "https://alice:hunter2@host.test/data.jsonl"},
                "input_config_datasets": {
                    "0": {"path": "https://bucket.test/data.jsonl?X-Amz-Signature=sig-secret&X-Amz-Credential=AKIA"},
                    "1": {"path": "${DATASET_PATH}"}
                }
            }"#,
        )
        .expect("fixture");
        redact_document_credentials(&mut benchmark);
        assert_eq!(
            benchmark["datasets"][0]["path"],
            Value::String(
                "https://bucket.test/data.jsonl?X-Amz-Signature=<redacted>&X-Amz-Credential=<redacted>"
                    .to_owned()
            )
        );
        assert_eq!(
            benchmark["datasets"][1]["path"],
            Value::String("/tmp/local.jsonl".to_owned())
        );
        assert_eq!(
            benchmark["dataset"]["path"],
            Value::String("https://<redacted>@host.test/data.jsonl".to_owned())
        );
        assert_eq!(
            benchmark["input_config_datasets"]["0"]["path"],
            Value::String(
                "https://bucket.test/data.jsonl?X-Amz-Signature=<redacted>&X-Amz-Credential=<redacted>"
                    .to_owned()
            )
        );
        assert_eq!(
            benchmark["input_config_datasets"]["1"]["path"],
            Value::String("${DATASET_PATH}".to_owned())
        );
        let rendered = serde_json::to_string(&benchmark).expect("serialize fixture");
        assert!(
            !rendered.contains("sig-secret"),
            "the presigned signature must not survive redaction"
        );
        assert!(
            !rendered.contains("hunter2"),
            "URL userinfo must not survive redaction"
        );
    }

    #[test]
    fn dataset_redaction_preserves_local_paths_with_userinfo_like_names() {
        for path in ["C:/corpus/user@corp.jsonl", "data:v2/user@corp.jsonl"] {
            let mut benchmark = serde_json::json!({
                "datasets": [{"type": "file", "path": path}]
            });
            aiperf_core::config::redact::redact_input_config(&mut benchmark);
            redact_document_credentials(benchmark.as_object_mut().unwrap());
            assert_eq!(benchmark["datasets"][0]["path"], path);
        }
    }

    /// A `${VAR}` reference does not make the whole path safe: a cleartext
    /// signature beside it is still a bearer credential and must not ride the
    /// CR. The reference itself keeps its bytes.
    #[test]
    fn dataset_redaction_redacts_a_signature_next_to_an_environment_reference() {
        let mut benchmark = serde_json::json!({
            "datasets": [{
                "type": "file",
                "path": "https://bucket.test/d.jsonl?X-Amz-Signature=cleartext-canary&x=${TAG:public}"
            }]
        });
        redact_document_credentials(benchmark.as_object_mut().unwrap());
        assert_eq!(
            benchmark["datasets"][0]["path"],
            "https://bucket.test/d.jsonl?X-Amz-Signature=<redacted>&x=${TAG:public}"
        );
        let rendered = serde_json::to_string(&benchmark).expect("serialize fixture");
        assert!(!rendered.contains("cleartext-canary"), "{rendered}");
    }

    /// Seeded authored snake_case keys are rewritten to the CRD-advertised
    /// camelCase spelling even when the encoder never rewrote the leaf (the
    /// decoder accepts both spellings; admission prunes the snake one).
    #[test]
    fn normalize_renames_seeded_snake_keys() {
        let mut benchmark: Map<String, Value> = serde_json::from_str(
            r#"{
                "endpoint": {"url": "http://llm.test:8000", "connection_reuse": "never"},
                "metrics": {"steady_state": {"enabled": true, "hybrid_latency": false}},
                "network_latency": {"mean_ms": 5}
            }"#,
        )
        .expect("fixture");
        normalize_advertised_benchmark_keys(&mut benchmark).expect("normalize");
        let endpoint = &benchmark["endpoint"];
        assert_eq!(
            endpoint["connectionReuse"],
            Value::String("never".to_owned())
        );
        assert!(endpoint.get("connection_reuse").is_none());
        let steady = &benchmark["metrics"]["steadyState"];
        assert_eq!(steady["enabled"], Value::Bool(true));
        assert_eq!(steady["hybridLatency"], Value::Bool(false));
        assert!(steady.get("hybrid_latency").is_none());
        // A preserve-unknown section's inner keys are user data admission
        // keeps: renamed at the advertised section level, untouched inside.
        assert_eq!(benchmark["networkLatency"]["mean_ms"], Value::from(5));
    }

    /// A key with no advertised spelling at a typed node refuses instead of
    /// pruning silently at admission.
    #[test]
    fn normalize_refuses_an_unadvertised_key() {
        let mut benchmark: Map<String, Value> = serde_json::from_str(
            r#"{"endpoint": {"url": "http://llm.test:8000", "bogus_key": 1}}"#,
        )
        .expect("fixture");
        let error = normalize_advertised_benchmark_keys(&mut benchmark)
            .expect_err("unadvertised key refuses");
        assert!(
            format!("{error:#}").contains("benchmark.endpoint.bogus_key"),
            "{error:#}"
        );
    }

    /// Free-form maps (header names are user data) and the agent subtree's
    /// advertised snake spellings keep their keys.
    #[test]
    fn normalize_keeps_free_form_and_agent_keys() {
        let mut benchmark: Map<String, Value> = serde_json::from_str(
            r#"{
                "endpoint": {"url": "http://llm.test:8000", "headers": {"X_Custom_Header": "v"}},
                "agent": {"kind": "custom", "limits": {"model_calls": 3}}
            }"#,
        )
        .expect("fixture");
        normalize_advertised_benchmark_keys(&mut benchmark).expect("normalize");
        assert!(
            benchmark["endpoint"]["headers"]
                .get("X_Custom_Header")
                .is_some()
        );
        assert_eq!(benchmark["agent"]["limits"]["model_calls"], Value::from(3));
    }

    /// Array items recurse against the item schema.
    #[test]
    fn normalize_walks_array_items() {
        let mut benchmark: Map<String, Value> = serde_json::from_str(
            r#"{"artifacts": {"user_files": [{"path": "f.txt", "content": "hi"}]}}"#,
        )
        .expect("fixture");
        normalize_advertised_benchmark_keys(&mut benchmark).expect("normalize");
        let files = &benchmark["artifacts"]["userFiles"];
        assert_eq!(files[0]["path"], Value::String("f.txt".to_owned()));
        assert!(benchmark["artifacts"].get("user_files").is_none());
    }

    #[test]
    fn verify_reproduces_named_proxy_without_default_endpoint() {
        let source = "schemaVersion: '2.0'\nrandomSeed: 42\nbenchmark:\n  model: m\n  tokenizer: {name: builtin}\n  endpoint: {url: http://127.0.0.1:9}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\n";
        let mut local =
            aiperf_workloads::resolve::config::materialize::materialize_config_v2_source(source)
                .expect("local authoring")
                .run;
        local.cfg.endpoint = None;
        local.cfg.endpoint_profiles.insert(
            "named".to_owned(),
            serde_json::json!({"proxy": "http://named:named-roundtrip-secret@proxy.test:3128"}),
        );
        let mut remote = local.clone();
        remote.cfg.endpoint_profiles.insert(
            "named".to_owned(),
            serde_json::json!({"proxy": "http://<redacted>@proxy.test:3128"}),
        );
        verify_reproduces(
            &local,
            &remote,
            "AIPerfJob",
            "author these settings in --config instead",
        )
        .expect("Secret-routed named proxy reproduces");
        remote.cfg.endpoint_profiles.insert(
            "named".to_owned(),
            serde_json::json!({"proxy": "http://proxy.test:3129"}),
        );
        assert!(
            verify_reproduces(
                &local,
                &remote,
                "AIPerfJob",
                "author these settings in --config instead",
            )
            .is_err()
        );
    }

    #[test]
    fn verify_reproduces_credentialed_proxy_document_roundtrip() {
        const RAW: &str = "http://user:roundtrip-proxy-canary@proxy.test:3128";
        const REDACTED: &str = "http://<redacted>@proxy.test:3128";
        let source = format!(
            "schemaVersion: '2.0'\nrandomSeed: 42\nbenchmark:\n  model: m\n  tokenizer: {{name: builtin}}\n  endpoint: {{url: http://127.0.0.1:9, proxy: '{RAW}'}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases: {{type: concurrency, concurrency: 1, requests: 1}}\n"
        );
        let document: Value = serde_yaml::from_str(&source).expect("parse authored document");
        let local =
            aiperf_workloads::resolve::config::materialize::materialize_config_v2_source(&source)
                .expect("local authoring")
                .run;
        let document = authored_document(&local, Some(&document), Some(&local)).expect("encode");
        let encoded = Value::Object(document);
        assert!(!encoded.to_string().contains("roundtrip-proxy-canary"));
        assert_eq!(
            encoded.pointer("/benchmark/endpoint/proxy"),
            Some(&Value::String(REDACTED.to_owned()))
        );
        let mut remote = aiperf_workloads::resolve::options::config::env::without_config_v2_env_overlays(|| {
            aiperf_workloads::resolve::options::config::env::with_isolated_config_v2_environment_references(|| {
                crate::kube::inline_records::materialize_spec(
                    &encoded,
                    None,
                    None,
                    Some(local.artifact_dir.clone()),
                )
            })
        })
        .expect("decode encoded document")
        .run;
        verify_reproduces(
            &local,
            &remote,
            "AIPerfJob",
            "author these settings in --config instead",
        )
        .expect("Secret-routed proxy reproduces");
        assert_eq!(
            remote
                .cfg
                .endpoint
                .as_ref()
                .and_then(|endpoint| endpoint.proxy.as_deref()),
            Some(REDACTED)
        );
        remote.cfg.endpoint.as_mut().unwrap().proxy = Some("http://proxy.test:3129".to_owned());
        assert!(
            verify_reproduces(
                &local,
                &remote,
                "AIPerfJob",
                "author these settings in --config instead",
            )
            .is_err()
        );
    }

    #[test]
    fn verify_reproduces_credentialed_dataset_document_roundtrip() {
        const RAW: &str = "https://bucket.test/data.jsonl?X-Amz-Signature=roundtrip-canary";
        let source = format!(
            "schemaVersion: '2.0'\nrandomSeed: 42\nbenchmark:\n  model: m\n  tokenizer: {{name: builtin}}\n  endpoint: {{url: http://127.0.0.1:9}}\n  dataset: {{type: file, path: '{RAW}', sampling: sequential}}\n  phases: {{type: concurrency, concurrency: 1, requests: 1}}\n"
        );
        let local =
            aiperf_workloads::resolve::config::materialize::materialize_config_v2_source(&source)
                .expect("local authoring")
                .run;
        let document = authored_document(&local, None, None).expect("encode");
        let encoded = Value::Object(document);
        assert!(!encoded.to_string().contains("roundtrip-canary"));
        let mut remote = aiperf_workloads::resolve::options::config::env::without_config_v2_env_overlays(|| {
            aiperf_workloads::resolve::options::config::env::with_isolated_config_v2_environment_references(|| {
                crate::kube::inline_records::materialize_spec(
                    &encoded,
                    None,
                    None,
                    Some(local.artifact_dir.clone()),
                )
            })
        })
        .expect("decode encoded document")
        .run;
        verify_reproduces(
            &local,
            &remote,
            "AIPerfJob",
            "author these settings in --config instead",
        )
        .expect("Secret-routed paths reproduce");
        let aiperf_core::config::model::dataset::Dataset::File(file) =
            &mut remote.cfg.datasets.as_mut().unwrap()[0]
        else {
            panic!("file dataset")
        };
        assert_eq!(
            file.path.as_deref(),
            Some("https://bucket.test/data.jsonl?X-Amz-Signature=<redacted>")
        );
        file.path = Some("https://bucket.test/different.jsonl".to_owned());
        assert!(
            verify_reproduces(
                &local,
                &remote,
                "AIPerfJob",
                "author these settings in --config instead"
            )
            .is_err()
        );
    }

    #[test]
    fn inferred_remote_finite_replay_format_survives_authored_document_and_reproduction() {
        let authored = serde_json::json!({
            "schemaVersion": "2.0", "randomSeed": 42,
            "benchmark": {
                "model": "m", "finite_replay": true, "replayEngine": "trajectory",
                "tokenizer": {"name": "builtin"},
                "endpoint": {"url": "http://127.0.0.1:9"},
                "dataset": {"type": "file", "path": "https://example.invalid/trace.jsonl", "sampling": "sequential"},
                "phases": {"type": "concurrency", "concurrency": 1, "requests": 1},
            },
        });
        // Model the matching manifest result without any origin acquisition.
        // This proves executable publication, not authoritative format authorship.
        let mut resolved = authored.clone();
        resolved["benchmark"]["dataset"]["format"] = serde_json::json!("weka_trace");
        let local = aiperf_workloads::resolve::config::materialize::materialize_config_v2_source(
            &resolved.to_string(),
        )
        .expect("resolved remote finite replay")
        .run;
        let encoded = Value::Object(
            authored_document(&local, Some(&authored), None).expect("encode resolved format"),
        );
        assert_eq!(encoded["benchmark"]["dataset"]["format"], "weka_trace");
        let rematerialize = |document: &Value| {
            aiperf_workloads::resolve::options::config::env::without_config_v2_env_overlays(|| {
                aiperf_workloads::resolve::options::config::env::with_isolated_config_v2_environment_references(|| {
                    crate::kube::inline_records::materialize_spec(document, None, None, Some(local.artifact_dir.clone()))
                })
            })
        };
        let remote = rematerialize(&encoded).expect("strict receiver retains its resolved format");
        verify_reproduces(
            &local,
            &remote.run,
            "AIPerfJob",
            "retain the resolved remote format",
        )
        .expect("resolved publication must reproduce the executable configuration");

        // Negative control: dropping the publication path loses the loader.
        // Reproduction ignores input_config_fields and cannot prove its authority.
        let mut missing_publication = local.clone();
        missing_publication
            .cfg
            .input_config_fields
            .as_mut()
            .unwrap()
            .remove("datasets.0.format");
        let omitted =
            Value::Object(authored_document(&missing_publication, Some(&authored), None).unwrap());
        assert!(omitted["benchmark"]["dataset"].get("format").is_none());
        assert!(
            rematerialize(&omitted).is_err(),
            "untyped finite replay must not pass strict receiver materialization"
        );
    }

    /// The exact-records gate at the head of `verify_reproduces` must not
    /// regress the representable path: records inside the 64-bit domain ride
    /// the encoded document's carrier, re-materialize to byte-identical
    /// record text, and pass; changed representable digits still refuse.
    #[test]
    fn verify_reproduces_passes_representable_records_on_the_encoded_path() {
        let source = "schemaVersion: \"2.0\"\nrandomSeed: 42\nbenchmark:\n  model: m\n  replayEngine: graph\n  tokenizer: {name: builtin}\n  endpoint: {url: http://127.0.0.1:9}\n  dataset: {type: file, format: weka_trace, sampling: sequential, records: [{hash_ids: [7, 8]}]}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\n";
        let local =
            aiperf_workloads::resolve::config::materialize::materialize_config_v2_source(source)
                .expect("materialize local run")
                .run;
        let document = authored_document(&local, None, None).expect("encode document");
        let encoded = Value::Object(document);
        let artifact_dir = local.artifact_dir.clone();
        let remote = aiperf_workloads::resolve::options::config::env::without_config_v2_env_overlays(|| {
            aiperf_workloads::resolve::options::config::env::with_isolated_config_v2_environment_references(|| {
                crate::kube::inline_records::materialize_spec(
                    &encoded,
                    None,
                    None,
                    Some(artifact_dir),
                )
            })
        })
        .expect("re-materialize encoded document")
        .run;
        verify_reproduces(
            &local,
            &remote,
            "AIPerfJob",
            "author these settings in --config instead",
        )
        .expect("representable records reproduce");
        let mut changed = remote.clone();
        let aiperf_core::config::model::dataset::Dataset::File(file) =
            &mut changed.cfg.datasets.as_mut().unwrap()[0]
        else {
            panic!("file dataset");
        };
        file.records = Some(
            serde_json::value::RawValue::from_string(r#"[{"hash_ids":[8,7]}]"#.to_owned())
                .expect("raw records"),
        );
        assert!(
            verify_reproduces(
                &local,
                &changed,
                "AIPerfJob",
                "author these settings in --config instead"
            )
            .is_err()
        );
    }
}
