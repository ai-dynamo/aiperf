// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Config-v2 template rendering and coordinate application: Jinja rendering at
//! a coordinate, named sweep entry selection, environment substitution and
//! the scoped partial-source parse.

use crate::resolve::config::analysis::{parse_config_v2_rendered_tree, parse_config_v2_tree};
use crate::resolve::config::materialize::{RecordsRestore, RenderedAuthoringTransform};
use crate::resolve::config::normalize::parse_config_v2_normalized;
use crate::resolve::config::yaml_guard::guard_config_v2_yaml_source;
use crate::resolve::options::canonical_plan::PartialCanonicalRun;
use crate::resolve::options::config::yaml_value::ConfigYamlValue;
use anyhow::Context;
use anyhow::{Result, bail, ensure};
use serde_json::Value;
use std::collections::BTreeMap;

/// Render Config-v2 authoring templates with an explicit, bounded context.
/// A static coordinate may seed `variables.*`; workers never receive this raw
/// source or re-render it.
pub fn render_config_v2_templates_at_coordinate(
    text: &str,
    coordinate: Option<&BTreeMap<String, Value>>,
) -> Result<String> {
    render_config_v2_templates_at_coordinate_with_environment(text, coordinate, true)
}

pub fn render_resolved_config_v2_templates_at_coordinate(
    text: &str,
    coordinate: Option<&BTreeMap<String, Value>>,
) -> Result<String> {
    render_config_v2_templates_at_coordinate_with_environment(text, coordinate, false)
}

pub fn render_config_v2_templates_at_coordinate_with_environment(
    text: &str,
    coordinate: Option<&BTreeMap<String, Value>>,
    expand_environment: bool,
) -> Result<String> {
    crate::resolve::options::config::template::with_secret_scrubbing(|| {
        let text = if expand_environment {
            substitute_config_v2_environment(text)?
        } else {
            text.to_owned()
        };
        render_config_v2_template_text(text, coordinate, None, false)
    })
}

/// Whether a Config-v2 source contains Jinja syntax that can change its structure.
/// Environment references alone do not select the template-rendering path.
pub fn contains_config_v2_template_syntax(text: &str) -> bool {
    text.contains("{{") || text.contains("{%") || text.contains("{#")
}

/// Synchronous records restoration into the renderer's separate context tree.
pub type RecordsTemplateContext<'a> = dyn Fn(&mut ConfigYamlValue) -> Result<()> + 'a;

/// Renders environment-substituted Config-v2 text inside the caller's secret
/// scope, which also learns the parsed document's credentials.
pub fn render_config_v2_template_text(
    text: String,
    coordinate: Option<&BTreeMap<String, Value>>,
    records_context: Option<&RecordsTemplateContext<'_>>,
    multi_run_only: bool,
) -> Result<String> {
    let plain =
        !multi_run_only && coordinate.is_none() && !contains_config_v2_template_syntax(&text);
    let mut raw = match parse_config_v2_tree(&text) {
        Ok(raw) => raw,
        // The plain fast path returns these exact bytes for the caller's
        // parser to diagnose, preserving its error ordering and context rather
        // than introducing an earlier renderer error for malformed documents.
        Err(_) if plain => return Ok(text),
        Err(error) => return Err(error),
    };
    crate::resolve::options::config::template::record_document_secrets(&raw);
    if multi_run_only && raw.get("multiRun").is_none() && raw.get("multi_run").is_none() {
        return Ok("{}".to_owned());
    }
    if plain {
        return Ok(text);
    }
    if raw
        .pointer("/sweep/type")
        .and_then(ConfigYamlValue::as_str)
        .is_some_and(|kind| kind.contains("{{"))
    {
        bail!(
            "unknown sweep type {:?}",
            raw.pointer("/sweep/type")
                .and_then(ConfigYamlValue::as_str)
                .unwrap_or_default()
        );
    }
    let mut variables: Vec<(String, ConfigYamlValue)> = raw
        .get("variables")
        .and_then(ConfigYamlValue::as_mapping)
        .map(|entries| entries.to_vec())
        .unwrap_or_default();
    if let Some(coordinate) = coordinate {
        for (path, value) in coordinate {
            if let Some(name) = path.strip_prefix("variables.") {
                let value = ConfigYamlValue::from_plain_value(value.clone());
                match variables.iter_mut().find(|(key, _)| key == name) {
                    Some((_, existing)) => *existing = value,
                    None => variables.push((name.to_owned(), value)),
                }
            } else {
                apply_static_coordinate_to_document(&mut raw, path, value)?;
            }
        }
    } else {
        apply_sweep_parameter_first_values(&raw, &mut variables);
    }
    // A non-mapping `variables` block is left for the typed decode to refuse
    // ("expected a map") instead of being silently replaced.
    if raw.get("variables").is_none_or(ConfigYamlValue::is_object)
        && (!variables.is_empty() || raw.get("variables").is_some())
    {
        raw["variables"] = ConfigYamlValue::Mapping(variables);
    }
    let expanded = if multi_run_only {
        // Resolve sweep mechanics in the same base/first-axis variable context,
        // without rendering unrelated benchmark expressions or records. The full
        // document is a read-only context, never the source of execution bytes.
        let fragment = ConfigYamlValue::Mapping(
            ["variables", "multiRun", "multi_run"]
                .into_iter()
                .filter_map(|key| raw.get(key).cloned().map(|value| (key.to_owned(), value)))
                .collect(),
        );
        crate::resolve::options::config::template::expand_config_templates_with_records_context(
            fragment, raw,
        )?
    } else if let Some(restore_context) = records_context {
        let mut context = raw.clone();
        restore_context(&mut context)?;
        crate::resolve::options::config::template::expand_config_templates_with_records_context(
            raw, context,
        )?
    } else {
        crate::resolve::options::config::template::expand_config_templates(raw)?
    };
    let rendered = serde_yaml::to_string(&expanded).context("encode expanded Config-v2 YAML")?;
    ensure!(
        rendered.len() <= aiperf_core::protocol::execute::MAX_EXECUTE_REQUEST_BYTES,
        "Config-v2 expanded YAML exceeds byte limit"
    );
    Ok(rendered)
}

/// Apply `sweep.parameters` first values to the base `variables` block. The
/// base render takes the first value of every swept `variables.*`, exactly as
/// a concrete coordinate takes its own; a parameter addressing any other
/// document path names a static coordinate, not a variable.
fn apply_sweep_parameter_first_values(
    raw: &ConfigYamlValue,
    variables: &mut Vec<(String, ConfigYamlValue)>,
) {
    let Some(parameters) = raw
        .pointer("/sweep/parameters")
        .and_then(ConfigYamlValue::as_mapping)
    else {
        return;
    };
    for (path, values) in parameters {
        if let Some(name) = path.strip_prefix("variables.")
            && let Some(value) = values.as_sequence().and_then(|values| values.first())
        {
            let value = value.clone();
            match variables.iter_mut().find(|(key, _)| key == name) {
                Some((_, existing)) => *existing = value,
                None => variables.push((name.to_owned(), value)),
            }
        }
    }
}

/// Render one Config-v2 authoring expression in the document's base context:
/// the whole document as a read-only template context (`benchmark.*` flattened
/// to top-level names, the context static coordinates render in) with the base
/// `variables` block applied. Only the expression is rendered, so an unrelated
/// benchmark expression that resolves only per coordinate cannot decide
/// whether the expression resolves.
///
/// Environment references are the caller's to substitute, exactly as for
/// [`render_resolved_config_v2_templates_at_coordinate`]: the context this
/// reads must already carry their resolved values.
pub fn render_resolved_config_v2_base_context_expression(
    text: &str,
    expression: &str,
) -> Result<Value> {
    let mut context = parse_config_v2_tree(text)?;
    let mut variables: Vec<(String, ConfigYamlValue)> = context
        .get("variables")
        .and_then(ConfigYamlValue::as_mapping)
        .map(|entries| entries.to_vec())
        .unwrap_or_default();
    apply_sweep_parameter_first_values(&context, &mut variables);
    let mut fragment = vec![(
        "expression".to_owned(),
        ConfigYamlValue::from_plain_value(Value::String(expression.to_owned())),
    )];
    // A non-mapping `variables` block is left for the caller's own decode to
    // refuse ("expected a map") instead of being silently replaced.
    if context
        .get("variables")
        .is_none_or(ConfigYamlValue::is_object)
        && (!variables.is_empty() || context.get("variables").is_some())
    {
        let block = ConfigYamlValue::Mapping(variables);
        // The read-only context carries the same merged block the fragment
        // resolves through, so `variables.<name>` and `<name>` agree.
        context["variables"] = block.clone();
        fragment.insert(0, ("variables".to_owned(), block));
    }
    let expanded =
        crate::resolve::options::config::template::expand_config_templates_with_records_context(
            ConfigYamlValue::Mapping(fragment),
            context,
        )?;
    match expanded.get("expression") {
        Some(value) => value.to_plain_value(),
        None => Ok(Value::Null),
    }
}

pub fn apply_static_coordinate_to_document(
    document: &mut ConfigYamlValue,
    path: &str,
    value: &Value,
) -> Result<()> {
    let current = document
        .get_mut("benchmark")
        .context("Config-v2 static coordinate requires benchmark")?;
    let segments = path.split('.').collect::<Vec<_>>();
    ensure!(
        !segments.is_empty() && segments.iter().all(|segment| !segment.is_empty()),
        "invalid static sweep parameter path {path:?}"
    );
    apply_static_coordinate_segments(
        current,
        &segments,
        path,
        value,
        StaticCoordinateContext::Benchmark,
        false,
        false,
    )
}

/// Resolve a CLI phase selector without splitting template syntax or literal
/// dots inside a phase name. Numeric and role selectors already have stable
/// meanings; authored names use their phase-list position.
pub fn cli_lifted_phase_coordinate_path(document: &ConfigYamlValue, path: &str) -> Result<String> {
    let Some(rest) = path.strip_prefix("phases.") else {
        return Ok(path.to_owned());
    };
    let Some((selector, field)) = rest.rsplit_once('.') else {
        return Ok(path.to_owned());
    };
    if matches!(selector, "profiling" | "warmup")
        || (!selector.is_empty() && selector.bytes().all(|byte| byte.is_ascii_digit()))
    {
        return Ok(path.to_owned());
    }
    let phases = document
        .get("benchmark")
        .and_then(|benchmark| benchmark.get("phases"))
        .context("CLI phase coordinate requires benchmark phases")?;
    if let Some(entries) = phases.as_sequence() {
        let position = entries
            .iter()
            .position(|phase| phase.get("name").and_then(ConfigYamlValue::as_str) == Some(selector))
            .with_context(|| {
                format!("static sweep parameter {path:?}: no phases entry named {selector:?}")
            })?;
        return Ok(format!("phases.{position}.{field}"));
    }
    if phases.is_object() {
        let name = phases.get("name").and_then(ConfigYamlValue::as_str);
        ensure!(
            name == Some(selector),
            "static sweep parameter {path:?}: no phases entry named {selector:?}"
        );
        return Ok(format!("phases.profiling.{field}"));
    }
    bail!("static sweep parameter {path:?}: phases must be a mapping or named-entry list")
}

/// Apply one CLI-lifted static coordinate. A lifted `--request-rate` keeps an
/// already rate-controlled phase's discriminator, but replaces a
/// non-rate-controlled discriminator just as the scalar CLI overlay does.
/// Document-authored rate axes deliberately retain the strict YAML behavior.
#[cfg(test)]
pub fn apply_cli_lifted_static_coordinate_to_document(
    document: &mut ConfigYamlValue,
    path: &str,
    value: &Value,
) -> Result<()> {
    let path = cli_lifted_phase_coordinate_path(document, path)?;
    apply_static_coordinate_to_document(document, &path, value)?;
    if is_phase_rate_path(&path) {
        apply_cli_lifted_rate_type_to_rendered_document(document, &path)?;
    }
    Ok(())
}

/// Apply only the scalar-rate discriminator and unsupported-field policy after
/// rendering. The already-rendered rate value and every YAML winner stay put.
pub fn apply_cli_lifted_rate_type_to_rendered_document(
    document: &mut ConfigYamlValue,
    path: &str,
) -> Result<()> {
    ensure!(
        is_phase_rate_path(path),
        "CLI rate type transition requires a direct phase rate path, got {path:?}"
    );
    let current = document
        .get_mut("benchmark")
        .context("Config-v2 static coordinate requires benchmark")?;
    let segments = path.split('.').collect::<Vec<_>>();
    apply_static_coordinate_segments(
        current,
        &segments,
        path,
        &Value::Null,
        StaticCoordinateContext::Benchmark,
        true,
        true,
    )
}

fn is_phase_rate_path(path: &str) -> bool {
    path.strip_prefix("phases.")
        .and_then(|path| path.strip_suffix(".rate"))
        .is_some_and(|selector| !selector.is_empty() && !selector.contains('.'))
}

fn apply_cli_rate_type(current: &mut ConfigYamlValue, full_path: &str) {
    if !is_phase_rate_path(full_path) {
        return;
    }
    let phase_type = current
        .get("type")
        .and_then(ConfigYamlValue::as_str)
        .unwrap_or("concurrency")
        .to_owned();
    // Scalar `--request-rate` supersedes a document rate series even when it
    // preserves an already rate-controlled discriminator.
    for field in ["rateSeries", "rate_series"] {
        let _ = current.mapping_remove(field);
    }
    if matches!(
        phase_type.as_str(),
        "concurrency" | "fixed_schedule" | "source_paced"
    ) {
        current.mapping_insert(
            "type".to_owned(),
            ConfigYamlValue::from_plain_value(Value::String("poisson".to_owned())),
        );
        if phase_type == "fixed_schedule" {
            for field in [
                "autoOffset",
                "startOffset",
                "endOffset",
                "auto_offset",
                "start_offset",
                "end_offset",
            ] {
                let _ = current.mapping_remove(field);
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StaticCoordinateContext {
    Benchmark,
    Phase,
    Other,
}

fn apply_static_coordinate_segments(
    current: &mut ConfigYamlValue,
    segments: &[&str],
    full_path: &str,
    value: &Value,
    context: StaticCoordinateContext,
    cli_lifted: bool,
    rate_type_only: bool,
) -> Result<()> {
    if !current.is_object() {
        anyhow::bail!("static sweep parameter {full_path:?} traverses a non-mapping");
    }
    let (segment, remaining) = segments
        .split_first()
        .context("static sweep coordinate path unexpectedly empty")?;
    if remaining.is_empty() {
        // Assign the final segment whether or not the base authored it. The
        // oracle's `_set_nested_value` does the same (`expand.py` at ai-dynamo/aiperf @ 62510dc2b,
        // `current[last] = value` on a dict), so the common "base fixes one
        // field of a mapping, the sweep varies a sibling" pattern —
        // `prompts: {isl: 8}` plus `dataset.prompts.osl: [4, 8]` — runs there
        // and was refused here. The subsequent typed decode rejects unknown
        // members of strict structs. Admitted open `options` maps deliberately
        // accept arbitrary members, so this is not a universal spelling check.
        // Dataset-kind admission and typed synthesis authoring still apply.
        // Missing mapping parents are created below;
        // existing non-mappings still refuse.
        if cli_lifted {
            apply_cli_rate_type(current, full_path);
        }
        if rate_type_only {
            return Ok(());
        }
        current.mapping_insert(
            (*segment).to_owned(),
            ConfigYamlValue::from_plain_value(value.clone()),
        );
        return Ok(());
    }
    if context == StaticCoordinateContext::Phase
        && current.get(segment).is_none()
        && (*segment == "profiling"
            || current.get("type").and_then(ConfigYamlValue::as_str) == Some("warmup"))
    {
        // Only the profiling alias descends into the default singular phase.
        // A warmup alias descends only into an explicitly warmup-typed phase;
        // every other role mismatch remains a strict-decode refusal.
        return apply_static_coordinate_segments(
            current,
            remaining,
            full_path,
            value,
            StaticCoordinateContext::Other,
            cli_lifted,
            rate_type_only,
        );
    }
    // The singular `dataset:` shorthand is addressed by its authored `name`,
    // or `default` when it authors none (oracle `_normalize_dataset_and_phases`
    // injects `{"name": "default", **ds}`), so `datasets.<name>.X` descends
    // into the singular mapping when no `datasets:` list is authored. The
    // oracle instead auto-vivifies a phantom `datasets:` mapping beside
    // `dataset:`, which its own mutual-exclusivity validation then rejects;
    // this implements the documented semantic the oracle cannot execute.
    if context == StaticCoordinateContext::Benchmark
        && *segment == "datasets"
        && current.get("datasets").is_none()
        && current.get("dataset").is_some()
        && remaining.first().is_some_and(|selector| {
            current
                .get("dataset")
                .and_then(|dataset| dataset.get("name"))
                .and_then(ConfigYamlValue::as_str)
                .unwrap_or("default")
                == *selector
        })
    {
        ensure!(
            remaining.len() >= 2,
            "static sweep parameter {full_path:?} must name a field inside the dataset entry"
        );
        let dataset = current
            .get_mut("dataset")
            .context("static sweep parameter: dataset unexpectedly missing")?;
        return apply_static_coordinate_segments(
            dataset,
            &remaining[1..],
            full_path,
            value,
            StaticCoordinateContext::Other,
            cli_lifted,
            rate_type_only,
        );
    }
    if current.get(segment).is_none() {
        // Preserve the named singular-dataset alias contract rather than
        // creating a competing phantom `datasets` mapping for a wrong name.
        ensure!(
            context != StaticCoordinateContext::Benchmark
                || *segment != "datasets"
                || current.get("dataset").is_none(),
            "static sweep parameter {full_path:?} targets an unknown dataset entry"
        );
        current.mapping_insert(
            (*segment).to_owned(),
            ConfigYamlValue::from_plain_value(Value::Object(Default::default())),
        );
    }
    let child = current
        .get_mut(segment)
        .context("static sweep parameter: inserted mapping unexpectedly missing")?;
    if let Some(entries) = child.as_sequence_mut()
        && is_named_sweep_entry_list(entries)
    {
        // List-of-named-entries (`phases:`, `datasets:`): the next segment
        // selects the entry — numeric index (phases only), exact `name`, or
        // the profiling-kind fallback — mirroring the oracle's
        // `_find_phase_or_recipe_alias`. Unnamed lists fall through to the
        // generic recursion, which rejects the descent as a non-mapping.
        let (selector, rest) = remaining
            .split_first()
            .context("static sweep coordinate path unexpectedly empty")?;
        ensure!(
            !rest.is_empty(),
            "static sweep parameter {full_path:?} must name a field inside the {segment} entry"
        );
        let entry = select_named_sweep_entry(entries, segment, selector, full_path)?;
        let child_context = if context == StaticCoordinateContext::Benchmark && *segment == "phases"
        {
            StaticCoordinateContext::Phase
        } else {
            StaticCoordinateContext::Other
        };
        return apply_static_coordinate_segments(
            entry,
            rest,
            full_path,
            value,
            child_context,
            cli_lifted,
            rate_type_only,
        );
    }
    let child_context = if context == StaticCoordinateContext::Benchmark
        && matches!(*segment, "phases" | "profiling" | "warmup")
    {
        StaticCoordinateContext::Phase
    } else {
        StaticCoordinateContext::Other
    };
    apply_static_coordinate_segments(
        child,
        remaining,
        full_path,
        value,
        child_context,
        cli_lifted,
        rate_type_only,
    )
}

/// Every entry is a mapping carrying a string `name` (oracle
/// `_is_named_dict_list`); unnamed lists reject the descent instead of
/// guessing positional semantics the author did not write.
pub fn is_named_sweep_entry_list(entries: &[ConfigYamlValue]) -> bool {
    !entries.is_empty()
        && entries.iter().all(|entry| {
            entry.as_mapping().is_some_and(|entry| {
                entry
                    .iter()
                    .any(|(name, value)| name == "name" && value.is_string())
            })
        })
}

pub fn select_named_sweep_entry<'a>(
    entries: &'a mut [ConfigYamlValue],
    parent: &str,
    selector: &str,
    full_path: &str,
) -> Result<&'a mut ConfigYamlValue> {
    let is_phases = parent == "phases";
    if is_phases && !selector.is_empty() && selector.bytes().all(|byte| byte.is_ascii_digit()) {
        // A numeric phases selector resolves positionally and never falls
        // through to name matching (oracle `_find_phase_or_recipe_alias`).
        if let Ok(index) = selector.parse::<usize>()
            && let Some(entry) = entries.get_mut(index)
        {
            return Ok(entry);
        }
        bail!("static sweep parameter {full_path:?}: no phases entry at index {selector:?}");
    }
    if let Some(position) = entries
        .iter()
        .position(|entry| entry.get("name").and_then(ConfigYamlValue::as_str) == Some(selector))
    {
        return Ok(&mut entries[position]);
    }
    if is_phases && selector == "profiling" {
        // `phases.profiling.X` shorthand for the unique profiling-kind phase:
        // kind is explicit or inferred from a canonical warmup/profiling name,
        // falling back to the single untyped non-warmup phase (oracle
        // `_profiling_alias_candidates`).
        let mut candidates = Vec::new();
        let mut untyped_candidates = Vec::new();
        for (index, entry) in entries.iter().enumerate() {
            let name = entry.get("name").and_then(ConfigYamlValue::as_str);
            let kind = match entry.get("kind").and_then(ConfigYamlValue::as_str) {
                Some(kind) => Some(kind),
                None if matches!(name, Some("warmup") | Some("profiling")) => name,
                None => None,
            };
            if kind == Some("profiling") {
                candidates.push(index);
            } else if kind.is_none() && name != Some("warmup") {
                untyped_candidates.push(index);
            }
        }
        if candidates.len() > 1 {
            let names = candidates
                .iter()
                .map(|index| sweep_entry_name(&entries[*index]))
                .collect::<Vec<_>>()
                .join(", ");
            bail!(
                "static sweep parameter {full_path:?} is ambiguous: {} profiling phases exist ({names}). Use an explicit phase name or a numeric index like 'phases.0'",
                candidates.len()
            );
        }
        let position = if candidates.len() == 1 {
            candidates.first().copied()
        } else if untyped_candidates.len() == 1 {
            untyped_candidates.first().copied()
        } else {
            None
        };
        if let Some(position) = position {
            return Ok(&mut entries[position]);
        }
    }
    let names = entries
        .iter()
        .map(sweep_entry_name)
        .collect::<Vec<_>>()
        .join(", ");
    bail!(
        "static sweep parameter {full_path:?}: no {parent} entry named {selector:?} (existing: {names})"
    )
}

/// The `name` of a list entry; named-list descent only runs on lists where
/// every entry carries a string name, so the fallback is unreachable.
pub fn sweep_entry_name(entry: &ConfigYamlValue) -> &str {
    entry
        .get("name")
        .and_then(ConfigYamlValue::as_str)
        .unwrap_or("<unnamed>")
}

/// `${VAR}` / `${VAR:default}` substitution in parsed Config-v2 string values,
/// never in mapping keys or YAML syntax, mirroring the Python oracle
/// (ai-dynamo/aiperf @ 62510dc2b). Presence, not
/// non-emptiness, decides: a present-but-empty variable substitutes the empty
/// string for both `${VAR}` and `${VAR:default}`; only a missing variable takes
/// the default or errors. Deliberately
/// kept on
/// `std::env::var` rather than migrated to `aiperf_core::env::read_raw`: `name` is
/// parsed out of the author's own YAML at runtime, not one of this crate's
/// statically known `AIPERF_*` constants, and `read_raw` requires a
/// `&'static str` precisely because every other migrated call site documents
/// one fixed variable name via a colocated string constant. An arbitrary
/// author-supplied name has no such fixed identity to document.
///
/// Substituted values of credential-named variables join the caller's open
/// [`crate::resolve::options::config::template::SecretScope`] so later errors can scrub them.
///
/// When [`crate::resolve::options::config::env::config_v2_environment_references_isolated`]
/// holds (operator-owned materialization), the process environment
/// is never read: `${VAR:default}` yields its default and `${VAR}` fails
/// closed with [`crate::resolve::options::config::env::IsolatedConfigV2EnvironmentReference`].
pub fn substitute_config_v2_environment(text: &str) -> Result<String> {
    if !text.contains("${") {
        return Ok(text.to_owned());
    }

    fn substitute_string(text: &str, expanded_bytes: &mut usize) -> Result<Value> {
        let mut output = String::with_capacity(text.len());
        let mut append = |value: &str| -> Result<()> {
            *expanded_bytes = expanded_bytes
                .checked_add(value.len())
                .filter(|size| *size <= aiperf_core::protocol::execute::MAX_EXECUTE_REQUEST_BYTES)
                .context("Config-v2 expanded environment exceeds byte limit")?;
            output.push_str(value);
            Ok(())
        };
        let mut whole_reference = text.starts_with("${") && text.find('}') == Some(text.len() - 1);
        let mut remainder = text;
        while let Some(start) = remainder.find("${") {
            append(&remainder[..start])?;
            let reference = &remainder[start + 2..];
            let end = reference
                .find('}')
                .context("unterminated Config-v2 environment reference")?;
            let expression = &reference[..end];
            let (name, default) = expression.split_once(':').unwrap_or((expression, ""));
            let valid_name = name
                .bytes()
                .next()
                .is_some_and(|byte| byte.is_ascii_alphabetic() || byte == b'_')
                && name
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_');
            if !valid_name {
                // Python's reference regex leaves other ${...} syntax literal,
                // including prompt placeholders such as ${user.name} or ${1}.
                append("${")?;
                remainder = reference;
                whole_reference = false;
                continue;
            }
            // An operator's environment is not the tenant author's.
            let isolated =
                crate::resolve::options::config::env::config_v2_environment_references_isolated();
            let value = if isolated {
                None
            } else {
                std::env::var(name).ok()
            };
            if crate::resolve::options::config::template::is_sensitive_env_name(name) {
                crate::resolve::options::config::template::record_secret(
                    value.as_deref().unwrap_or(default),
                );
            }
            match value {
                Some(value) => append(&value)?,
                None if expression.contains(':') => append(default)?,
                None if isolated => {
                    return Err(
                        crate::resolve::options::config::env::IsolatedConfigV2EnvironmentReference
                            .into(),
                    );
                }
                None => bail!("missing Config-v2 environment variable {name:?}"),
            }
            remainder = &reference[end + 1..];
        }
        append(remainder)?;
        // The oracle checks the substituted result, not only the authored input:
        // an environment value can introduce an orphan opener. Do not recursively
        // expand that value; only reject an unterminated reference in its residue.
        // The oracle pattern is `\$\{[^}\n]*$` (`env_vars.py`); Python's `$`
        // also matches before one final newline, so exactly one trailing `\n` is
        // dropped from the residue before looking for a closing `}` or newline (pinned ai-dynamo/aiperf @ 62510dc2b).
        if let Some(start) = output.rfind("${") {
            let residue = &output[start + 2..];
            let residue = residue.strip_suffix('\n').unwrap_or(residue);
            ensure!(
                residue.contains(['}', '\n']),
                "unterminated Config-v2 environment reference"
            );
        }
        if whole_reference {
            crate::resolve::options::config::template::coerce_rendered(output)
        } else {
            Ok(Value::String(output))
        }
    }

    fn visit(node: &mut ConfigYamlValue, expanded_bytes: &mut usize) -> Result<()> {
        match node {
            ConfigYamlValue::Json(Value::String(value)) => {
                *node = ConfigYamlValue::Json(substitute_string(value, expanded_bytes)?);
            }
            ConfigYamlValue::Sequence(values) => {
                for value in values {
                    visit(value, expanded_bytes)?;
                }
            }
            ConfigYamlValue::Mapping(entries) => {
                for (_, value) in entries {
                    visit(value, expanded_bytes)?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    let mut document = parse_config_v2_tree(text)?;
    crate::resolve::options::config::template::record_document_secrets(&document);
    visit(&mut document, &mut 0)?;
    crate::resolve::options::config::template::record_document_secrets(&document);
    // Exact JSON is a YAML subset and quotes every string, preventing substituted
    // prompts/headers from becoming tags, aliases, comments or extra mapping keys.
    let output = document.to_json_text();
    ensure!(
        output.len() <= aiperf_core::protocol::execute::MAX_EXECUTE_REQUEST_BYTES,
        "Config-v2 expanded environment exceeds byte limit"
    );
    Ok(output)
}

pub fn parse_config_v2_partial_source(text: &str) -> Result<PartialCanonicalRun> {
    parse_config_v2_partial_source_at_coordinate(text, None)
}

pub fn parse_config_v2_resolved_source_at_coordinate(
    text: &str,
    coordinate: Option<&BTreeMap<String, Value>>,
) -> Result<PartialCanonicalRun> {
    parse_config_v2_resolved_source_at_coordinate_with(text, coordinate, None)
}

/// [`parse_config_v2_resolved_source_at_coordinate`] plus an optional
/// after-render authoring transform.
///
/// The transform runs on the rendered, coordinate-applied tree and before the
/// typed decode, so a caller can complete a value that only resolves after
/// template rendering (for example a `dataset.type` written as `{{ kind }}`)
/// without the pre-render text ever satisfying the decode's requirement.
pub fn parse_config_v2_resolved_source_at_coordinate_with(
    text: &str,
    coordinate: Option<&BTreeMap<String, Value>>,
    after_render: Option<&RenderedAuthoringTransform<'_>>,
) -> Result<PartialCanonicalRun> {
    crate::resolve::options::config::template::with_secret_scrubbing(|| {
        parse_config_v2_partial_source_scoped_with(text, coordinate, false, None, after_render)
    })
}

pub fn parse_config_v2_partial_source_at_coordinate(
    text: &str,
    coordinate: Option<&BTreeMap<String, Value>>,
) -> Result<PartialCanonicalRun> {
    parse_config_v2_partial_source_at_coordinate_with_environment(text, coordinate, true)
}

pub fn parse_config_v2_partial_source_at_coordinate_with_environment(
    text: &str,
    coordinate: Option<&BTreeMap<String, Value>>,
    expand_environment: bool,
) -> Result<PartialCanonicalRun> {
    crate::resolve::options::config::template::with_secret_scrubbing(|| {
        parse_config_v2_partial_source_scoped(text, coordinate, expand_environment)
    })
}

/// Body of [`parse_config_v2_partial_source_at_coordinate_with_environment`]:
/// render, decode and normalize under the caller's secret scope.
pub fn parse_config_v2_partial_source_scoped(
    text: &str,
    coordinate: Option<&BTreeMap<String, Value>>,
    expand_environment: bool,
) -> Result<PartialCanonicalRun> {
    parse_config_v2_partial_source_scoped_with(text, coordinate, expand_environment, None, None)
}

/// [`parse_config_v2_partial_source_scoped`] plus an optional records restore
/// hook on the lossless tree at its phase-pinned point (see
/// [`RecordsRestore`]): before template rendering for authored text, or after
/// rendering and parsing — before provenance observation and the typed
/// decode — for resolved text, which is treated as data and never as an
/// unrendered template alternative.
pub fn parse_config_v2_partial_source_scoped_with(
    text: &str,
    coordinate: Option<&BTreeMap<String, Value>>,
    expand_environment: bool,
    restore: Option<&RecordsRestore>,
    after_render: Option<&RenderedAuthoringTransform<'_>>,
) -> Result<PartialCanonicalRun> {
    let mut normalized =
        render_config_v2_source_with_records(text, coordinate, expand_environment, restore)?;
    if let Some(transform) = after_render {
        transform(&mut normalized)?;
    }
    parse_config_v2_normalized(normalized)
}

pub fn render_config_v2_source_with_records(
    text: &str,
    coordinate: Option<&BTreeMap<String, Value>>,
    expand_environment: bool,
    restore: Option<&RecordsRestore>,
) -> Result<ConfigYamlValue> {
    let text = guard_config_v2_yaml_source(text)?;
    let restored;
    let text = match restore {
        Some(RecordsRestore::BeforeRender { restore, .. }) => {
            let mut tree = parse_config_v2_tree(text).context("normalize Config-v2 YAML source")?;
            restore(&mut tree)?;
            // The re-emitted exact text re-enters the normal render and parse
            // below, so the restored records render exactly once.
            restored = tree.to_json_text();
            restored.as_str()
        }
        _ => text,
    };
    let text = if let Some(RecordsRestore::AfterRender(restore_context)) = restore {
        // Only the skeleton crosses environment substitution and rendering.
        // Validated effective records enrich the renderer's read-only context
        // afterwards, never its traversal or serialization authority.
        let substituted = if expand_environment {
            substitute_config_v2_environment(text)?
        } else {
            text.to_owned()
        };
        render_config_v2_template_text(substituted, coordinate, Some(*restore_context), false)?
    } else if expand_environment {
        render_config_v2_templates_at_coordinate(text, coordinate)?
    } else {
        render_resolved_config_v2_templates_at_coordinate(text, coordinate)?
    };
    let mut normalized =
        parse_config_v2_rendered_tree(&text).context("normalize Config-v2 YAML source")?;
    match restore {
        Some(RecordsRestore::AfterRender(restore)) => restore(&mut normalized)?,
        Some(RecordsRestore::BeforeRender {
            validate_rendered, ..
        }) => validate_rendered(&mut normalized)?,
        None => {}
    }
    Ok(normalized)
}

#[cfg(test)]
mod template_syntax_tests {
    use super::contains_config_v2_template_syntax;

    #[test]
    fn expressions_statements_and_comments_select_template_rendering() {
        for source in ["value: '{{ x }}'", "{% if x %}", "{# comment #}"] {
            assert!(contains_config_v2_template_syntax(source), "{source}");
        }
        for source in ["benchmark: {}", "model: ${COMPUTE_NODE_MODEL}"] {
            assert!(!contains_config_v2_template_syntax(source), "{source}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::config::model::dataset::Dataset;

    #[test]
    fn environment_value_with_unterminated_reference_is_rejected() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::environment_value_with_unterminated_reference_is_rejected"
            ),
            &[("AIPERF_CFGV2_TEST_MODEL", Some("mock-${UNTERMINATED"))],
        ) {
            return;
        }
        let error = parse_config_v2_partial_source(
            "schemaVersion: '2.0'\nbenchmark:\n  model: ${AIPERF_CFGV2_TEST_MODEL}\n  endpoint: {url: http://localhost:8000}\n  dataset: {type: synthetic, prompts: {isl: 8}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\n",
        )
        .expect_err("an environment value must not smuggle an unterminated reference past validation");
        assert!(
            error.chain().any(|cause| cause
                .to_string()
                .contains("unterminated Config-v2 environment reference")),
            "{error:#}"
        );
    }

    /// The oracle's check is `\$\{[^}\n]*$` on the substituted result
    /// (`env_vars.py`): Python's `$` also matches before one final newline,
    /// and a substituted value is never expanded again (pinned ai-dynamo/aiperf @ 62510dc2b).
    #[test]
    fn environment_value_unterminated_reference_follows_the_oracle_pattern() {
        const TEST: &str = concat!(
            module_path!(),
            "::environment_value_unterminated_reference_follows_the_oracle_pattern"
        );
        if aiperf_test_support::isolation::ran_in_child(
            TEST,
            &[
                ("AIPERF_CFGV2_TEST_FINAL_NEWLINE", Some("${X\n")),
                ("AIPERF_CFGV2_TEST_NEWLINE_THEN_TEXT", Some("${X\nY")),
                ("AIPERF_CFGV2_TEST_TWO_NEWLINES", Some("${X\n\n")),
                (
                    "AIPERF_CFGV2_TEST_COMPLETE_REFERENCE",
                    Some("${AIPERF_CFGV2_TEST_NOPE}"),
                ),
                ("AIPERF_CFGV2_TEST_UNSET_DEFAULT", None),
            ],
        ) {
            return;
        }
        let substitute = |reference: &str| {
            substitute_config_v2_environment(&format!("key: \"x-{reference}\"\n"))
        };
        let rejected = |reference: &str| {
            let error = substitute(reference)
                .expect_err("an environment value must not leave an unterminated reference");
            assert!(
                error.chain().any(|cause| cause
                    .to_string()
                    .contains("unterminated Config-v2 environment reference")),
                "{reference}: {error:#}"
            );
        };
        // One final newline is what Python's `$` skips, so the opener stays unterminated.
        rejected("${AIPERF_CFGV2_TEST_FINAL_NEWLINE}");
        // A newline before more text, or a second newline, ends the `[^}\n]*` run.
        for reference in [
            "${AIPERF_CFGV2_TEST_NEWLINE_THEN_TEXT}",
            "${AIPERF_CFGV2_TEST_TWO_NEWLINES}",
        ] {
            substitute(reference).expect("a newline terminates the oracle's opener run");
        }
        // The substituted value is not expanded again; its own complete reference is literal.
        let output = substitute("${AIPERF_CFGV2_TEST_COMPLETE_REFERENCE}")
            .expect("a substituted complete reference stays literal");
        assert!(output.contains("x-${AIPERF_CFGV2_TEST_NOPE}"), "{output}");
        // An unset variable's default is substituted text too, so the same rule applies.
        rejected("${AIPERF_CFGV2_TEST_UNSET_DEFAULT:${Y}");
        substitute("${AIPERF_CFGV2_TEST_UNSET_DEFAULT:${Y}}")
            .expect("a default whose reference closes is not an orphan opener");
    }

    /// A coordinate on a field the base omits is assigned, not refused: the
    /// oracle's `_set_nested_value` writes the final segment unconditionally
    /// (`expand.py`), so `prompts: {isl: 8}` in the base plus
    /// `dataset.prompts.osl` in the sweep runs there (pinned ai-dynamo/aiperf @ 62510dc2b).
    #[test]
    fn static_coordinate_assigns_a_final_field_the_base_omits() {
        let mut document = parse_config_v2_tree(
            "benchmark:\n  dataset:\n    type: synthetic\n    prompts:\n      isl: 8\n",
        )
        .expect("parse base document");

        apply_static_coordinate_to_document(&mut document, "dataset.prompts.osl", &Value::from(4))
            .expect("a coordinate on an absent sibling field must be assigned");

        assert_eq!(document["benchmark"]["dataset"]["prompts"]["osl"], 4);
        assert_eq!(
            document["benchmark"]["dataset"]["prompts"]["isl"], 8,
            "the base's authored sibling must survive"
        );
    }

    #[test]
    fn cli_lifted_rate_replaces_only_non_rate_controlled_phase_types() {
        for (authored, expected) in [
            ("{name: main, type: concurrency, concurrency: 2}", "poisson"),
            (
                "{name: main, type: fixed_schedule, autoOffset: true, startOffset: 3, endOffset: 8}",
                "poisson",
            ),
            (
                "{name: main, type: fixed_schedule, auto_offset: false, start_offset: 3, end_offset: 8}",
                "poisson",
            ),
            ("{name: main, type: source_paced}", "poisson"),
            ("{name: main, type: gamma, rate: 2, smoothness: 1}", "gamma"),
            ("{name: main, type: constant, rate: 2}", "constant"),
            (
                "{name: main, type: user_centric, rate: 2, users: 3}",
                "user_centric",
            ),
        ] {
            let mut document =
                parse_config_v2_tree(&format!("benchmark:\n  phases: [{authored}]\n"))
                    .expect("parse phase");
            apply_cli_lifted_static_coordinate_to_document(
                &mut document,
                "phases.main.rate",
                &Value::from(10.0),
            )
            .expect("apply lifted rate");
            let phase = &document["benchmark"]["phases"][0];
            assert_eq!(phase["type"], expected, "{authored}");
            assert_eq!(phase["rate"], 10.0, "{authored}");
            if authored.contains("fixed_schedule") {
                for field in [
                    "autoOffset",
                    "startOffset",
                    "endOffset",
                    "auto_offset",
                    "start_offset",
                    "end_offset",
                ] {
                    assert!(phase.get(field).is_none(), "{field}: {phase}");
                }
            }
        }

        let mut document = parse_config_v2_tree(
            "benchmark:\n  phases: [{name: main, type: constant, rateSeries: [{time: 0, rate: 2}]}]\n",
        )
        .expect("parse rate-series phase");
        apply_cli_lifted_static_coordinate_to_document(
            &mut document,
            "phases.main.rate",
            &Value::from(10.0),
        )
        .expect("replace a series with scalar rate");
        let phase = &document["benchmark"]["phases"][0];
        assert_eq!(phase["type"], "constant");
        assert!(phase.get("rateSeries").is_none());
        assert_eq!(phase["rate"], 10.0);

        let mut document =
            parse_config_v2_tree("benchmark:\n  phases: [{name: main, type: concurrency}]\n")
                .expect("parse concurrency phase");
        apply_static_coordinate_to_document(&mut document, "phases.main.rate", &Value::from(10.0))
            .expect("apply document-authored rate");
        assert_eq!(document["benchmark"]["phases"][0]["type"], "concurrency");
    }

    #[test]
    fn singular_phase_aliases_do_not_apply_warmup_to_default_profiling() {
        let mut document =
            parse_config_v2_tree("benchmark:\n  phases: {concurrency: 1, requests: 1}\n")
                .expect("parse default singular phase");
        apply_static_coordinate_to_document(
            &mut document,
            "phases.profiling.rate",
            &Value::from(4.0),
        )
        .expect("profiling alias updates the default phase");
        apply_static_coordinate_to_document(
            &mut document,
            "phases.warmup.requests",
            &Value::from(8),
        )
        .expect("warmup mismatch remains visible to strict decode");
        let phase = &document["benchmark"]["phases"];
        assert_eq!(phase["rate"], 4.0);
        assert_eq!(phase["requests"], 1);
        assert_eq!(phase["warmup"]["requests"], 8);
    }

    fn coordinate_source(dataset: &str) -> String {
        format!(
            "schemaVersion: '2.0'\nbenchmark:\n  model: m\n  endpoint: {{url: http://localhost:8000}}\n  dataset: {dataset}\n  phases: {{type: concurrency, concurrency: 1, requests: 1}}\n"
        )
    }

    #[test]
    fn omitted_static_coordinate_fields_reach_typed_dataset_lowering() {
        // An omitted leaf under an authored `prompts` parent. The lowering
        // requires `isl` (or a sequence distribution), so the base authors it;
        // the scalar arm lowers to `Distribution.value`, the detailed arm to
        // `Distribution.mean` (`ConfigDistribution::into_distribution`).
        for (path, scalar) in [
            ("dataset.prompts.osl", true),
            ("dataset.prompts.osl.mean", false),
        ] {
            let coordinate = BTreeMap::from([(path.to_owned(), Value::from(4))]);
            let run = parse_config_v2_partial_source_at_coordinate(
                &coordinate_source("{type: synthetic, prompts: {isl: 8}}"),
                Some(&coordinate),
            )
            .expect("an omitted leaf must pass the product typed-decode seam");
            let datasets = run.yaml_datasets().unwrap().unwrap();
            let Dataset::Synthetic(synthetic) = &datasets[0] else {
                panic!("expected synthetic dataset");
            };
            let osl = synthetic
                .prompts
                .osl
                .as_ref()
                .expect("the coordinate authors osl");
            if scalar {
                assert_eq!(osl.value, Some(4.0), "{path}");
                assert_eq!(osl.mean, None, "{path}");
            } else {
                assert_eq!(osl.mean, Some(4.0), "{path}");
                assert_eq!(osl.value, None, "{path}");
            }
        }

        // An omitted `prompts` parent: the coordinate creates it and authors
        // both members, so the lowering's `isl` requirement is satisfied.
        let coordinate = BTreeMap::from([
            ("dataset.prompts.isl".to_owned(), Value::from(8)),
            ("dataset.prompts.osl.mean".to_owned(), Value::from(4)),
        ]);
        let run = parse_config_v2_partial_source_at_coordinate(
            &coordinate_source("{type: synthetic}"),
            Some(&coordinate),
        )
        .expect("an omitted prompts parent must pass the product typed-decode seam");
        let datasets = run.yaml_datasets().unwrap().unwrap();
        let Dataset::Synthetic(synthetic) = &datasets[0] else {
            panic!("expected synthetic dataset");
        };
        assert_eq!(synthetic.prompts.isl.value, Some(8.0));
        assert_eq!(synthetic.prompts.osl.as_ref().unwrap().mean, Some(4.0));
    }

    #[test]
    fn static_coordinate_strict_parent_rejects_typos_but_open_options_retain_them() {
        let coordinate = BTreeMap::from([("dataset.prompts.ossl".to_owned(), Value::from(4))]);
        let error = parse_config_v2_partial_source_at_coordinate(
            &coordinate_source("{type: synthetic, prompts: {isl: 8}}"),
            Some(&coordinate),
        )
        .expect_err("a strict prompt parent must reject the misspelled leaf");
        let message = format!("{error:#}");
        assert!(message.contains("unknown field `ossl`"), "{message}");

        let coordinate = BTreeMap::from([(
            "dataset.options.tool_shaped_messags".to_owned(),
            Value::from(true),
        )]);
        let run = parse_config_v2_partial_source_at_coordinate(
            &coordinate_source(
                "{type: public, source: {type: hugging_face, dataset: example/corpus, text_column: body}, options: {existing: keep}}",
            ),
            Some(&coordinate),
        )
        .expect("an open loader-options bag deliberately accepts arbitrary keys");
        let datasets = run.yaml_datasets().unwrap().unwrap();
        let Dataset::Public(public) = &datasets[0] else {
            panic!("expected generic public dataset");
        };
        assert_eq!(
            public.options,
            serde_json::from_value::<serde_json::Map<String, Value>>(serde_json::json!({
                "existing": "keep",
                "text_column": "body",
                "tool_shaped_messags": true,
            }))
            .unwrap()
        );

        // A wire-level file options map does not grant document-authoring
        // admission: the same coordinate remains invalid on a file dataset.
        let error = parse_config_v2_partial_source_at_coordinate(
            &coordinate_source("{type: file, format: single_turn, records: [{text: hello}]}"),
            Some(&coordinate),
        )
        .and_then(|run| run.yaml_datasets())
        .expect_err("file document options must remain refused");
        assert!(format!("{error:#}").contains("options"), "{error:#}");
    }

    #[test]
    fn phase_alias_segments_do_not_skip_dataset_fields() {
        for alias in ["profiling", "warmup"] {
            let mut document = parse_config_v2_tree(
                "benchmark:\n  dataset: {type: synthetic}\n  phases: [{name: main, type: concurrency, requests: 1}]\n",
            )
            .unwrap();
            let path = format!("dataset.{alias}.entries");
            apply_static_coordinate_to_document(&mut document, &path, &Value::from(4)).unwrap();
            assert!(document["benchmark"]["dataset"].get("entries").is_none());
            assert_eq!(document["benchmark"]["dataset"][alias]["entries"], 4);
            let coordinate = BTreeMap::from([(path, Value::from(4))]);
            let error = parse_config_v2_partial_source_at_coordinate(
                &coordinate_source("{type: synthetic}"),
                Some(&coordinate),
            )
            .expect_err("the typed dataset rejects a phase-only alias as an unknown member");
            assert!(format!("{error:#}").contains(&format!("unknown field `{alias}`")));

            apply_static_coordinate_to_document(
                &mut document,
                &format!("phases.main.{alias}.requests"),
                &Value::from(3),
            )
            .expect("phase entry alias remains supported");
            let phase = &document["benchmark"]["phases"][0];
            if alias == "profiling" {
                assert_eq!(phase["requests"], 3);
                assert!(phase.get(alias).is_none());
            } else {
                // A warmup selector cannot silently retarget a profiling phase.
                // Keep the mismatched member for strict typed decode to refuse.
                assert_eq!(phase["requests"], 1);
                assert_eq!(phase[alias]["requests"], 3);
            }

            let mut single =
                parse_config_v2_tree("benchmark:\n  phases: {type: concurrency, requests: 1}\n")
                    .unwrap();
            apply_static_coordinate_to_document(
                &mut single,
                &format!("phases.{alias}.requests"),
                &Value::from(3),
            )
            .expect("a single phase mapping retains its alias semantics");
            let phase = &single["benchmark"]["phases"];
            if alias == "profiling" {
                assert_eq!(phase["requests"], 3);
                assert!(phase.get(alias).is_none());
            } else {
                assert_eq!(phase["requests"], 1);
                assert_eq!(phase[alias]["requests"], 3);

                for (path, expected) in [
                    ("phases.warmup.requests", "no phases entry named \"warmup\""),
                    ("phases.main.warmup.requests", "unknown field `warmup`"),
                ] {
                    let source = coordinate_source("{type: synthetic, prompts: {isl: 8}}").replace(
                        "phases: {type: concurrency, concurrency: 1, requests: 1}",
                        "phases: [{name: main, type: concurrency, concurrency: 1, requests: 1}]",
                    );
                    let coordinate = BTreeMap::from([(path.to_owned(), Value::from(3))]);
                    let error =
                        parse_config_v2_partial_source_at_coordinate(&source, Some(&coordinate))
                            .expect_err("warmup cannot select the profiling phase");
                    let message = format!("{error:#}");
                    assert!(message.contains(expected), "{path}: {message}");
                }
            }
        }
    }

    #[test]
    fn static_coordinate_creates_missing_mapping_parents() {
        for path in ["dataset.prompts.osl", "dataset.prompts.osl.mean"] {
            let mut document =
                parse_config_v2_tree("benchmark:\n  dataset:\n    type: synthetic\n")
                    .expect("parse omitted prompts");
            apply_static_coordinate_to_document(&mut document, path, &Value::from(4))
                .expect("missing mapping parents are authored by the coordinate");
            let prompts = &document["benchmark"]["dataset"]["prompts"];
            if path.ends_with(".mean") {
                assert_eq!(prompts["osl"]["mean"], 4);
            } else {
                assert_eq!(prompts["osl"], 4);
            }
            assert_eq!(document["benchmark"]["dataset"]["type"], "synthetic");
        }
    }

    #[test]
    fn static_coordinate_does_not_replace_a_scalar_parent_or_unknown_dataset_alias() {
        let mut document =
            parse_config_v2_tree("benchmark:\n  dataset:\n    type: synthetic\n    prompts: 3\n")
                .unwrap();
        let error = apply_static_coordinate_to_document(
            &mut document,
            "dataset.prompts.osl",
            &Value::from(4),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("traverses a non-mapping"), "{error}");
        let error = apply_static_coordinate_to_document(
            &mut document,
            "datasets.other.entries",
            &Value::from(4),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("unknown dataset entry"), "{error}");
        assert!(document["benchmark"].get("datasets").is_none());
    }
}
