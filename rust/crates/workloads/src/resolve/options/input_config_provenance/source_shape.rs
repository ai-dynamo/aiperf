// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Normalize authored shapes into resolved owners without filling execution defaults.

use serde_json::{Map, Value};

/// Map authored members to their resolved owners before collecting provenance.
/// Only declared authoring models are traversed; endpoint payloads and open
/// dictionaries retain their keys, values, and nulls exactly as authored.
pub(super) fn normalize(document: &Value) -> Value {
    let mut document = document.clone();
    let Some(benchmark) = document.get_mut("benchmark").and_then(Value::as_object_mut) else {
        return document;
    };
    normalize_phases(benchmark);
    normalize_datasets(benchmark);
    normalize_endpoint(benchmark);
    normalize_artifacts(benchmark);
    document
}

fn take(map: &mut Map<String, Value>, names: &[&str]) -> Option<Value> {
    names
        .iter()
        .find_map(|name| map.remove(*name).filter(|value| !value.is_null()))
}

fn rename(map: &mut Map<String, Value>, names: &[&str], target: &str) {
    if let Some(value) = take(map, names) {
        map.insert(target.to_owned(), value);
    }
}

fn insert_if_absent(map: &mut Map<String, Value>, name: &str, value: Value) {
    if !value.is_null() {
        let slot = map.entry(name.to_owned()).or_insert(Value::Null);
        if slot.is_null() {
            *slot = value;
        }
    }
}

fn object<'a>(map: &'a mut Map<String, Value>, name: &str) -> Option<&'a mut Map<String, Value>> {
    let value = map.entry(name.to_owned()).or_insert(Value::Null);
    if value.is_null() {
        *value = Value::Object(Map::new());
    }
    value.as_object_mut()
}

fn one_or_many(value: Value) -> Vec<Value> {
    match value {
        Value::Array(values) => values,
        Value::Null => Vec::new(),
        value => vec![value],
    }
}

fn normalize_phases(benchmark: &mut Map<String, Value>) {
    if !benchmark
        .get("phases")
        .is_some_and(|value| !value.is_null())
    {
        let mut phases = Vec::new();
        for role in ["warmup", "profiling"] {
            if let Some(authored) = benchmark.remove(role) {
                for mut phase in one_or_many(authored) {
                    if let Some(phase) = phase.as_object_mut() {
                        // The section itself authors the phase role, independently
                        // of a generated phase name or other execution defaults.
                        insert_if_absent(phase, "kind", Value::String(role.to_owned()));
                    }
                    phases.push(phase);
                }
            }
        }
        if !phases.is_empty() {
            benchmark.insert("phases".to_owned(), Value::Array(phases));
        }
    }
    let mut hoisted = Map::new();
    if let Some(phases) = benchmark.get_mut("phases") {
        match phases {
            Value::Array(phases) => {
                for phase in phases {
                    normalize_phase(phase, &mut hoisted);
                }
            }
            phase => normalize_phase(phase, &mut hoisted),
        }
    }
    for (name, value) in hoisted {
        insert_if_absent(benchmark, &name, value);
    }
}

fn normalize_phase(value: &mut Value, hoisted: &mut Map<String, Value>) {
    let Some(phase) = value.as_object_mut() else {
        return;
    };
    for (snake, camel) in [
        ("trajectory_start_min_ratio", "trajectoryStartMinRatio"),
        ("trajectory_start_max_ratio", "trajectoryStartMaxRatio"),
        ("burst_phase_starts", "burstPhaseStarts"),
        ("finite_replay", "finiteReplay"),
        ("system_idle_gap_cap_seconds", "systemIdleGapCapSeconds"),
    ] {
        if let Some(value) = take(phase, &[snake, camel]) {
            insert_if_absent(hoisted, snake, value);
        }
    }
    if let Some(mut adaptive) = take(phase, &["adaptive_scale", "adaptiveScale"]) {
        if let Some(adaptive) = adaptive.as_object_mut() {
            normalize_adaptive(adaptive);
            if let Some(sla) = phase.remove("sla") {
                normalize_sla(sla, adaptive);
            }
        }
        phase.insert("adaptive_scale".to_owned(), adaptive);
    }
}

fn normalize_adaptive(adaptive: &mut Map<String, Value>) {
    rename(adaptive, &["controlVariable"], "control_variable");
    rename(
        adaptive,
        &[
            "min_concurrency",
            "minConcurrency",
            "control_min",
            "controlMin",
        ],
        "minimum",
    );
    rename(
        adaptive,
        &[
            "max_concurrency",
            "maxConcurrency",
            "control_max",
            "controlMax",
        ],
        "maximum",
    );
    rename(
        adaptive,
        &["assessment_period", "assessmentPeriod", "window"],
        "assessment_period_seconds",
    );
    rename(
        adaptive,
        &["sustain_duration", "sustainDuration"],
        "sustain_duration_seconds",
    );
    if let Some(Value::Object(control)) = adaptive.remove("control") {
        for (source, target) in [
            ("variable", "control_variable"),
            ("min", "minimum"),
            ("max", "maximum"),
        ] {
            if let Some(value) = control.get(source).filter(|value| !value.is_null()) {
                // Lowering gives nested control members precedence over flat
                // spellings; no missing bound is supplied here.
                adaptive.insert(target.to_owned(), value.clone());
            }
        }
    }
    if let Some(Value::Object(mut strategy)) = adaptive.remove("strategy") {
        for (names, target) in [
            (&["type"][..], "strategy_type"),
            (&["step_policy", "stepPolicy"][..], "step_policy"),
            (&["base_step", "baseStep"][..], "base_step"),
            (
                &["max_step_multiplier", "maxStepMultiplier"][..],
                "max_step_multiplier",
            ),
            (&["step_percent", "stepPercent"][..], "step_percent"),
        ] {
            if let Some(value) = take(&mut strategy, names) {
                adaptive.insert(target.to_owned(), value);
            }
        }
    }
}

fn normalize_sla(value: Value, adaptive: &mut Map<String, Value>) {
    let Some(metrics) = value.as_object() else {
        return;
    };
    let mut filters = Vec::new();
    for (metric, stats) in metrics {
        let Some(stats) = stats.as_object() else {
            continue;
        };
        for (stat, bounds) in stats {
            for op in ["le", "ge"] {
                if let Some(threshold) = bounds.get(op).filter(|value| !value.is_null()) {
                    filters.push(serde_json::json!({
                        "metric_tag": metric, "stat": stat, "op": op,
                        "threshold": threshold,
                    }));
                }
            }
        }
    }
    // Match ConfigAdaptiveScale::into_value's latency-first lexical order.
    filters.sort_by_key(|filter| {
        let metric = filter["metric_tag"].as_str().unwrap_or_default();
        (
            !metric.contains("latency"),
            metric.to_owned(),
            filter["stat"].as_str().unwrap_or_default().to_owned(),
        )
    });
    adaptive.insert("sla_filters".to_owned(), Value::Array(filters));
}

fn normalize_datasets(benchmark: &mut Map<String, Value>) {
    let mut hoisted = Map::new();
    if let Some(dataset) = benchmark.get_mut("dataset") {
        normalize_dataset(dataset, &mut hoisted);
    }
    if let Some(Value::Array(datasets)) = benchmark.get_mut("datasets") {
        for dataset in datasets {
            normalize_dataset(dataset, &mut hoisted);
        }
    }
    for (name, value) in hoisted {
        insert_if_absent(benchmark, &name, value);
    }
}

fn normalize_dataset(value: &mut Value, hoisted: &mut Map<String, Value>) {
    let Some(dataset) = value.as_object_mut() else {
        return;
    };
    if let Some(value) = take(dataset, &["ignore_trace_delays", "ignoreTraceDelays"]) {
        insert_if_absent(hoisted, "ignore_trace_delays", value);
    }
    if let Some(synthesis) = dataset.get("synthesis").and_then(Value::as_object) {
        for (snake, camel) in [
            ("trajectory_start_min_ratio", "trajectoryStartMinRatio"),
            ("trajectory_start_max_ratio", "trajectoryStartMaxRatio"),
        ] {
            if let Some(value) = synthesis.get(snake).or_else(|| synthesis.get(camel)) {
                insert_if_absent(hoisted, snake, value.clone());
            }
        }
    }
    match dataset.get("type").and_then(Value::as_str) {
        Some("file") => normalize_file(dataset),
        Some("public") => normalize_public(dataset),
        Some("agent_tasks") => {
            if let Some(path) = dataset.remove("path")
                && let Some(source) = object(dataset, "source")
            {
                source.insert("instructions".to_owned(), path);
            }
        }
        _ => normalize_synthetic(dataset),
    }
}

fn normalize_synthetic(dataset: &mut Map<String, Value>) {
    for (names, owner, target) in [
        (
            &["prompt_batch_size", "promptBatchSize"][..],
            "prompts",
            "batch_size",
        ),
        (
            &["image_batch_size", "imageBatchSize"][..],
            "images",
            "batch_size",
        ),
        (
            &["audio_batch_size", "audioBatchSize"][..],
            "audio",
            "batch_size",
        ),
        (
            &["video_batch_size", "videoBatchSize"][..],
            "video",
            "batch_size",
        ),
        (&["block_size", "blockSize"][..], "prompts", "block_size"),
    ] {
        if let Some(value) = take(dataset, names)
            && let Some(owner) = object(dataset, owner)
        {
            owner.insert(target.to_owned(), value);
        }
    }
    rename(
        dataset,
        &["turn_delay", "turnDelay", "turnDelayMs"],
        "turn_delay_ms",
    );
    for field in ["turns", "turn_delay_ms"] {
        if let Some(value) = dataset.get_mut(field) {
            normalize_distribution(value);
        }
    }
    for (owner, fields) in [
        ("images", &["width", "height"][..]),
        ("audio", &["length"][..]),
        ("prompts", &["isl", "osl"][..]),
    ] {
        if let Some(owner) = dataset.get_mut(owner).and_then(Value::as_object_mut) {
            for field in fields {
                if let Some(value) = owner.get_mut(*field) {
                    normalize_distribution(value);
                }
            }
        }
    }
    if let Some(prompts) = dataset.get_mut("prompts").and_then(Value::as_object_mut) {
        normalize_prompts(prompts);
    }
}

fn normalize_prompts(prompts: &mut Map<String, Value>) {
    for name in ["sequence_distribution", "sequenceDistribution"] {
        if let Some(entries) = prompts.get_mut(name).and_then(Value::as_array_mut) {
            normalize_sequence(entries);
        }
    }
    for name in ["random_range_ratio", "randomRangeRatio"] {
        if let Some(value) = prompts.get_mut(name)
            && let Some(pair) = value.as_array()
            && pair.len() == 2
        {
            *value = serde_json::json!({"input": pair[0], "output": pair[1]});
        }
    }
}

fn normalize_sequence(entries: &mut [Value]) {
    for entry in entries {
        let Some(entry) = entry.as_object_mut() else {
            continue;
        };
        for (field, names) in [
            ("isl", &["isl_stddev", "islStddev"][..]),
            ("osl", &["osl_stddev", "oslStddev"][..]),
        ] {
            let stddev = take(entry, names).filter(|value| !value.is_null());
            if let Some(value) = entry.get_mut(field) {
                if value.is_number()
                    && let Some(stddev) = stddev
                {
                    *value = serde_json::json!({"mean": value.clone(), "stddev": stddev});
                }
                normalize_distribution(value);
            }
        }
    }
}

fn normalize_distribution(value: &mut Value) {
    let Some(distribution) = value.as_object_mut() else {
        return;
    };
    if let Some(Value::Array(peaks)) = distribution.get_mut("peaks") {
        for peak in peaks {
            let Some(peak) = peak.as_object_mut() else {
                continue;
            };
            if !peak.contains_key("distribution") {
                let mut inline = Map::new();
                for field in [
                    "type", "value", "mean", "stddev", "median", "min", "max", "peaks", "points",
                ] {
                    if let Some(value) = peak.remove(field) {
                        inline.insert(field.to_owned(), value);
                    }
                }
                peak.insert("distribution".to_owned(), Value::Object(inline));
            }
            if let Some(value) = peak.get_mut("distribution") {
                normalize_distribution(value);
            }
        }
    }
}

fn normalize_file(dataset: &mut Map<String, Value>) {
    for (names, target) in [
        (
            &["prompt_batch_size", "promptBatchSize"][..],
            "text_batch_size",
        ),
        (
            &["image_batch_size", "imageBatchSize"][..],
            "image_batch_size",
        ),
        (
            &["audio_batch_size", "audioBatchSize"][..],
            "audio_batch_size",
        ),
        (
            &["video_batch_size", "videoBatchSize"][..],
            "video_batch_size",
        ),
        (&["block_size", "blockSize"][..], "block_size"),
        (
            &["trace_session_sample_ratio", "traceSessionSampleRatio"][..],
            "trace_session_sample_ratio",
        ),
        (
            &["inter_turn_delay_cap_seconds", "interTurnDelayCapSeconds"][..],
            "inter_turn_delay_cap_seconds",
        ),
        (
            &["max_idle_gap_cap_seconds", "maxIdleGapCapSeconds"][..],
            "max_idle_gap_cap_seconds",
        ),
        (&["replay_speedup", "replaySpeedup"][..], "replay_speedup"),
        (
            &["open_loop_replay", "openLoopReplay"][..],
            "open_loop_replay",
        ),
        (
            &["open_loop_strict", "openLoopStrict"][..],
            "open_loop_strict",
        ),
        (&["omit_kv_hints", "omitKvHints"][..], "omit_kv_hints"),
        (
            &["force_min_tokens", "forceMinTokens"][..],
            "force_min_tokens",
        ),
    ] {
        move_option(dataset, names, target);
    }
    for (owner, target) in [
        ("prompts", "text_batch_size"),
        ("images", "image_batch_size"),
        ("audio", "audio_batch_size"),
        ("video", "video_batch_size"),
    ] {
        let batch = dataset
            .get_mut(owner)
            .and_then(Value::as_object_mut)
            .and_then(|owner| take(owner, &["batch_size", "batchSize"]));
        if let Some(batch) = batch
            && let Some(options) = object(dataset, "options")
        {
            options.insert(target.to_owned(), batch);
        }
    }
}

fn move_option(dataset: &mut Map<String, Value>, names: &[&str], target: &str) {
    if let Some(value) = take(dataset, names)
        && let Some(options) = object(dataset, "options")
    {
        options.insert(target.to_owned(), value);
    }
}

fn normalize_public(dataset: &mut Map<String, Value>) {
    if let Some(selector) = dataset.remove("dataset") {
        // The typed public identity owns this selector. A separately authored
        // display name remains authoritative in the curated export projection.
        insert_if_absent(dataset, "name", selector);
    }
    if let Some(subset) = take(dataset, &["hf_subset", "hfSubset"])
        && let Some(source) = object(dataset, "source")
    {
        source.insert("subset".to_owned(), subset);
    }
    if let Some(repository) = take(dataset, &["hf_weka_dataset", "hfWekaDataset"])
        && let Some(source) = object(dataset, "source")
    {
        source.insert("dataset".to_owned(), repository);
    }
    if let Some(repository) = take(dataset, &["hf_mooncake_dataset", "hfMooncakeDataset"])
        && let Some(source) = object(dataset, "source")
    {
        source.insert("dataset".to_owned(), repository);
    }
    if let Some(split) = take(dataset, &["hf_mooncake_split", "hfMooncakeSplit"])
        && let Some(source) = object(dataset, "source")
    {
        source.insert("split".to_owned(), split);
    }
    if let Some(mapping) = take(
        dataset,
        &["mooncake_trace_to_hf_mapping", "mooncakeTraceToHfMapping"],
    ) && let Some(options) = object(dataset, "options")
    {
        options.insert("mooncake_trace_to_hf_mapping".to_owned(), mapping);
    }
    if let Some(Value::Object(filters)) = dataset.remove("filters")
        && !filters.is_empty()
        && let Some(options) = object(dataset, "options")
    {
        options.extend(filters);
    }
    move_option(
        dataset,
        &["inter_turn_delay_cap_seconds", "interTurnDelayCapSeconds"],
        "inter_turn_delay_cap_seconds",
    );
    normalize_public_source(dataset);
}

fn normalize_public_source(dataset: &mut Map<String, Value>) {
    let Some(source) = dataset.get_mut("source").and_then(Value::as_object_mut) else {
        return;
    };
    if source.get("type").and_then(Value::as_str) != Some("hugging_face") {
        return;
    }
    // This declared ConfigPublicDatasetSource is not an arbitrary source
    // payload. Its routing options move out; identity members stay untouched.
    let format = take(source, &["format", "layout"]);
    let text = take(source, &["text_column", "textColumn"]);
    let output = take(source, &["output_column", "outputColumn"]);
    let length = take(source, &["output_len", "outputLen"]);
    if let Some(format) = format {
        insert_if_absent(dataset, "format", format);
    }
    let text_key = match dataset.get("format").and_then(Value::as_str) {
        Some("hf_instruction_response") => "prompt_column",
        Some("hf_conversation") => "conversation_column",
        _ => "text_column",
    };
    for (key, value) in [
        (text_key, text),
        ("output_column", output),
        ("output_len", length),
    ] {
        if let Some(value) = value
            && let Some(options) = object(dataset, "options")
        {
            options.insert(key.to_owned(), value);
        }
    }
}

fn normalize_endpoint(benchmark: &mut Map<String, Value>) {
    let Some(endpoint) = benchmark.get_mut("endpoint").and_then(Value::as_object_mut) else {
        return;
    };
    if let Some(Value::Object(mut template)) = endpoint.remove("template") {
        if let Some(body) = template.remove("body") {
            endpoint.insert("template".to_owned(), body);
        }
        if let Some(response) = take(&mut template, &["response_field", "responseField"]) {
            endpoint.insert("response_field".to_owned(), response);
        }
    }
    let dry_run = take(endpoint, &["dry_run", "dryRun"]).filter(|value| !value.is_null());
    let transport = endpoint.remove("transport");
    if let Some(mut dry_run) = dry_run {
        if let Some(fields) = dry_run.as_object_mut() {
            // Provenance-only discriminator: choosing the dryRun section
            // authors this transport kind, not any default timing parameter.
            fields.insert("type".to_owned(), Value::String("dry_run".to_owned()));
        }
        benchmark.insert("transport".to_owned(), dry_run);
    } else if let Some(transport) = transport {
        insert_if_absent(
            benchmark,
            "transport",
            serde_json::json!({"type": transport}),
        );
    }
}

/// Export-level operations author these resolved leaves, not a wire level field.
pub(super) fn artifact_level_members(level: &str) -> &'static [&'static str] {
    match level {
        "summary" | "records" | "raw" => &[
            "records_path",
            "records_csv_path",
            "records_parquet_path",
            "raw_path",
        ],
        _ => &[],
    }
}

fn normalize_artifacts(benchmark: &mut Map<String, Value>) {
    let Some(artifacts) = benchmark
        .get_mut("artifacts")
        .and_then(Value::as_object_mut)
    else {
        return;
    };
    let duration = take(artifacts, &["slice_duration", "sliceDuration"]);
    let summary = artifacts.remove("summary").filter(|value| !value.is_null());
    if let Some(trace) = take(artifacts, &["show_trace_timing", "showTraceTiming"]) {
        insert_if_absent(artifacts, "trace", trace);
    }
    if let Some(Value::String(level)) = take(artifacts, &["export_level", "exportLevel"]) {
        for member in artifact_level_members(&level) {
            insert_if_absent(artifacts, member, Value::Bool(true));
        }
    }
    rename(artifacts, &["raw"], "raw_path");
    if let Some(records) = artifacts.remove("records") {
        match records {
            Value::Bool(_) => {
                artifacts.insert("records_path".to_owned(), Value::Bool(true));
            }
            Value::Array(formats) => {
                for format in formats {
                    let target = match format.as_str() {
                        Some("jsonl") => "records_path",
                        Some("csv") => "records_csv_path",
                        Some("parquet") => "records_parquet_path",
                        _ => continue,
                    };
                    artifacts.insert(target.to_owned(), Value::Bool(true));
                }
            }
            _ => {}
        }
    }
    if let Some(duration) = duration
        && let Some(metrics) = object(benchmark, "metrics")
    {
        metrics.insert("slice_duration_seconds".to_owned(), duration);
    }
    if summary.is_some()
        && let Some(export) = object(benchmark, "export")
        && let Some(genai_perf) = object(export, "genai_perf")
    {
        // Only the selected leaf matters; its actual boolean comes from the
        // validated resolved run, not this provenance-shaped placeholder.
        genai_perf.insert("json".to_owned(), Value::Bool(true));
    }
}

#[cfg(test)]
mod tests {
    use super::normalize;
    use serde_json::json;

    #[test]
    fn phase_sections_preserve_positions_and_hoist_only_authored_members() {
        let normalized = normalize(&json!({"benchmark": {
            "warmup": {"requests": 2, "burstPhaseStarts": false},
            "profiling": [{"name": "first", "requests": 3}, {"name": "last", "requests": 4}]
        }}));
        assert_eq!(
            normalized["benchmark"],
            json!({
                "phases": [{"kind": "warmup", "requests": 2},
                    {"kind": "profiling", "name": "first", "requests": 3},
                    {"kind": "profiling", "name": "last", "requests": 4}],
                "burst_phase_starts": false
            })
        );
    }

    #[test]
    fn adaptive_control_strategy_and_sla_follow_typed_flattening() {
        let normalized = normalize(&json!({"benchmark": {"phases": {
            "adaptiveScale": {"controlMin": 2, "maxConcurrency": 8,
                "control": {"variable": "concurrency", "min": 3},
                "window": 1, "sustainDuration": 2,
                "strategy": {"type": "aimd", "stepPolicy": "additive", "baseStep": 1}},
            "sla": {"output_token_throughput": {"avg": {"ge": 5}},
                "request_latency": {"p99": {"le": 4}}}
        }}}));
        assert_eq!(
            normalized["benchmark"]["phases"]["adaptive_scale"],
            json!({
                "control_variable": "concurrency", "minimum": 3, "maximum": 8,
                "assessment_period_seconds": 1, "sustain_duration_seconds": 2,
                "strategy_type": "aimd", "step_policy": "additive", "base_step": 1,
                "sla_filters": [
                    {"metric_tag": "request_latency", "stat": "p99", "op": "le", "threshold": 4},
                    {"metric_tag": "output_token_throughput", "stat": "avg", "op": "ge", "threshold": 5}]
            })
        );
    }

    #[test]
    fn distributions_nest_inline_peaks_without_adding_weights_or_defaults() {
        let normalized = normalize(&json!({"benchmark": {"dataset": {"prompts": {
            "isl": {"peaks": [{"mean": 8}, {"distribution": 4, "weight": 2},
                {"peaks": [{"value": 3}]}]},
            "sequenceDistribution": [{"isl": 8, "islStddev": 2, "osl": 4, "probability": 100}]
        }}}}));
        assert_eq!(
            normalized["benchmark"]["dataset"]["prompts"],
            json!({
                "isl": {"peaks": [{"distribution": {"mean": 8}},
                    {"distribution": 4, "weight": 2},
                    {"distribution": {"peaks": [{"distribution": {"value": 3}}]}}]},
                "sequenceDistribution": [{"isl": {"mean": 8, "stddev": 2}, "osl": 4, "probability": 100}]
            })
        );
    }

    #[test]
    fn synthetic_batch_block_and_delay_aliases_move_to_declared_owners() {
        let normalized = normalize(&json!({"benchmark": {"dataset": {
            "promptBatchSize": 2, "image_batch_size": 3, "audioBatchSize": 4,
            "video_batch_size": 5, "blockSize": 16, "turnDelay": {"mean": 7}
        }}}));
        assert_eq!(
            normalized["benchmark"]["dataset"],
            json!({
                "prompts": {"batch_size": 2, "block_size": 16}, "images": {"batch_size": 3},
                "audio": {"batch_size": 4}, "video": {"batch_size": 5}, "turn_delay_ms": {"mean": 7}
            })
        );
    }

    #[test]
    fn file_shorthands_and_nested_batches_move_without_implied_replay_defaults() {
        let normalized = normalize(&json!({"benchmark": {"datasets": [{"type": "file",
            "prompts": {"batchSize": 2, "corpus": "custom"}, "imageBatchSize": 3,
            "block_size": 16, "openLoopStrict": true, "replaySpeedup": 2,
            "options": {"UserKey": null}, "ignoreTraceDelays": false
        }]}}));
        assert_eq!(
            normalized["benchmark"],
            json!({"datasets": [{"type": "file",
            "prompts": {"corpus": "custom"}, "options": {"UserKey": null,
                "text_batch_size": 2, "image_batch_size": 3, "block_size": 16,
                "open_loop_strict": true, "replay_speedup": 2}}], "ignore_trace_delays": false})
        );
    }

    #[test]
    fn public_source_options_move_and_unknown_source_payloads_are_untouched() {
        let normalized = normalize(&json!({"benchmark": {"datasets": [
            {"type": "public", "source": {"type": "hugging_face", "dataset": "org/data",
                "layout": "hf_instruction_response", "textColumn": "CamelColumn"},
                "filters": {"UserFilter": "keep"}},
            {"type": "public", "source": {"type": "custom", "textColumn": null,
                "BodyKey": {"NestedKey": true}}}
        ]}}));
        assert_eq!(
            normalized["benchmark"]["datasets"][0],
            json!({"type": "public",
            "format": "hf_instruction_response", "source": {"type": "hugging_face", "dataset": "org/data"},
            "options": {"prompt_column": "CamelColumn", "UserFilter": "keep"}})
        );
        assert_eq!(
            normalized["benchmark"]["datasets"][1]["source"],
            json!({
            "type": "custom", "textColumn": null, "BodyKey": {"NestedKey": true}})
        );
    }

    #[test]
    fn agent_task_paths_and_synthesis_hoists_do_not_fill_other_members() {
        let normalized = normalize(&json!({"benchmark": {"datasets": [
            {"type": "agent_tasks", "path": "instructions.jsonl"},
            {"type": "file", "synthesis": {"trajectoryStartMinRatio": 0.2}}
        ]}}));
        assert_eq!(
            normalized["benchmark"],
            json!({"datasets": [
            {"type": "agent_tasks", "source": {"instructions": "instructions.jsonl"}},
            {"type": "file", "synthesis": {"trajectoryStartMinRatio": 0.2}}
        ], "trajectory_start_min_ratio": 0.2})
        );
    }

    #[test]
    fn endpoint_template_payloads_and_user_dictionaries_remain_verbatim() {
        let body = json!(r#"{"CamelKey":null,"Nested":[{"type":"fixed","peaks":[1]}]}"#);
        let normalized = normalize(&json!({"benchmark": {
            "endpoint": {"template": {"body": body.clone(), "responseField": "AnswerKey"},
                "extra": {"CamelKey": null}, "headers": {"X-UserHeader": "value"}},
            "transport": {"type": "plugin", "id": "vendor/test:1.0",
                "parameters": {"ParameterKey": null}},
            "datasets": [{"type": "file", "records": [{"RowKey": null}],
                "options": {"OptionKey": {"NestedKey": null}}}],
            "otel": {"resourceAttributes": {"ResourceKey": "keep"}}
        }}));
        assert_eq!(normalized["benchmark"]["endpoint"]["template"], body);
        assert_eq!(
            normalized["benchmark"]["endpoint"]["response_field"],
            "AnswerKey"
        );
        assert_eq!(
            normalized["benchmark"]["endpoint"]["extra"],
            json!({"CamelKey": null})
        );
        assert_eq!(
            normalized["benchmark"]["endpoint"]["headers"],
            json!({"X-UserHeader": "value"})
        );
        assert_eq!(
            normalized["benchmark"]["transport"]["parameters"],
            json!({"ParameterKey": null})
        );
        assert_eq!(
            normalized["benchmark"]["datasets"][0]["records"],
            json!([{"RowKey": null}])
        );
        assert_eq!(
            normalized["benchmark"]["datasets"][0]["options"],
            json!({"OptionKey": {"NestedKey": null}})
        );
        assert_eq!(
            normalized["benchmark"]["otel"]["resourceAttributes"],
            json!({"ResourceKey": "keep"})
        );
    }

    #[test]
    fn transport_and_slice_duration_move_without_filling_timing_defaults() {
        let normalized = normalize(&json!({"benchmark": {
            "endpoint": {"dryRun": {"ttftMs": 12}}, "artifacts": {"sliceDuration": "2s"}
        }}));
        assert_eq!(
            normalized["benchmark"],
            json!({"endpoint": {}, "transport": {"type": "dry_run", "ttftMs": 12},
            "artifacts": {}, "metrics": {"slice_duration_seconds": "2s"}})
        );
        assert_eq!(
            normalize(&json!({"benchmark": {"endpoint": {"transport": "sagemaker"}}}))["benchmark"]
                ["transport"],
            json!({"type": "sagemaker"})
        );
    }

    #[test]
    fn null_optional_owners_do_not_hide_authored_moved_members() {
        let normalized = normalize(&json!({"benchmark": {
            "metrics": null, "artifacts": {"sliceDuration": 2},
            "transport": null, "endpoint": {"transport": "sagemaker"},
            "dataset": {"images": null, "imageBatchSize": 3,
                "prompts": {"sequenceDistribution": [
                    {"isl": 8, "islStddev": null, "osl": 4, "probability": 100}]}},
            "phases": {"adaptiveScale": {"controlMin": 2, "control": {"min": null}}}
        }}));
        assert_eq!(
            normalized["benchmark"]["metrics"],
            json!({"slice_duration_seconds": 2})
        );
        assert_eq!(
            normalized["benchmark"]["transport"],
            json!({"type": "sagemaker"})
        );
        assert_eq!(
            normalized["benchmark"]["dataset"]["images"],
            json!({"batch_size": 3})
        );
        assert_eq!(
            normalized["benchmark"]["dataset"]["prompts"]["sequenceDistribution"][0]["isl"],
            8
        );
        assert_eq!(
            normalized["benchmark"]["phases"]["adaptive_scale"]["minimum"],
            2
        );
    }

    #[test]
    fn random_range_pair_aliases_follow_typed_split_members() {
        for name in ["random_range_ratio", "randomRangeRatio"] {
            let mut prompts = serde_json::Map::new();
            prompts.insert(name.to_owned(), json!([0.2, 0.4]));
            let normalized = normalize(&json!({"benchmark": {"dataset": {"prompts": prompts}}}));
            assert_eq!(
                normalized["benchmark"]["dataset"]["prompts"][name],
                json!({"input": 0.2, "output": 0.4})
            );
        }
        let document = json!({"benchmark": {"dataset": {"prompts": {
            "randomRangeRatio": {"input": 0.2, "output": 0.4}
        }}}});
        assert_eq!(normalize(&document), document);
    }

    #[test]
    fn moved_option_projection_excludes_unrelated_resolved_defaults() {
        let authored = json!({"benchmark": {"dataset": {
            "type": "file", "replaySpeedup": 2
        }}});
        let fields = super::super::config_fields(&authored);
        let projected = aiperf_core::model::report::input_config::project_authored(
            json!({"datasets": [{
                "type": "file", "options": {
                    "replay_speedup": 2, "open_loop_replay": false, "max_idle_gap_cap_seconds": 30
                }
            }]}),
            Some(&fields),
        )
        .view;
        assert_eq!(
            projected,
            json!({"datasets": [{"type": "file", "options": {"replay_speedup": 2}}]})
        );
    }

    #[test]
    fn option_projection_preserves_authored_dictionary_members_verbatim() {
        let authored = json!({"benchmark": {"dataset": {"type": "file", "options": {
            "CamelKey": null, "NestedKey": {"ChildKey": null}
        }}}});
        let fields = super::super::config_fields(&authored);
        let projected = aiperf_core::model::report::input_config::project_authored(
            json!({"datasets": [{
                "type": "file", "options": {
                    "CamelKey": null, "NestedKey": {"ChildKey": null}, "unauthored_default": true
                }
            }]}),
            Some(&fields),
        )
        .view;
        assert_eq!(
            projected,
            json!({"datasets": [{"type": "file", "options": {
                "CamelKey": null, "NestedKey": {"ChildKey": null}
            }}]})
        );
    }

    #[test]
    fn pinned_forms_and_rate_series_are_not_reinterpreted() {
        let document = json!({"benchmark": {
            "contentServer": {"contentDir": "/media", "maxTrackedRecords": 100},
            "phases": {"rateSeries": [[0, 2], [1, 3]], "concurrencyRamp": "2s"},
            "dataset": {"prompts": {"isl": 8, "osl": {"mean": 4}}},
            "artifacts": {"user_files": [{"path": "custom.json", "content": {"CamelKey": null}}]}
        }});
        assert_eq!(normalize(&document), document);
    }
}
