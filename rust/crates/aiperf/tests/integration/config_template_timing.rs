// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native template resource-bound proof.

use aiperf::config::probe_expand_templates;
use anyhow::Result;
use serde_json::{Value, json};
use std::time::{Duration, Instant};

fn expand_scoped(document: Value) -> Result<Value> {
    probe_expand_templates(document, None)
}

fn expand_model(template: &str) -> Result<Value> {
    let document = json!({"benchmark": {"model": template}});
    expand_scoped(document)
}

fn expect_error(template: &str) -> String {
    let started = Instant::now();
    let error = expand_model(template).expect_err("template must be refused");
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "refusal took {:?}",
        started.elapsed()
    );
    format!("{error:#}")
}

fn expect_render(template: &str) -> Value {
    let started = Instant::now();
    let expanded = expand_model(template).expect("template must render");
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "render took {:?}",
        started.elapsed()
    );
    expanded
}

#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn native_string_repetition_limit_rejects_gigabyte_amplifier() {
    // MiniJinja 3.1 checks a known-size allocation against fuel before it
    // happens, so the budget usually refuses first; the 100 MB repetition cap
    // refuses it otherwise. Either way nothing is allocated.
    let error = expect_error("{{ 'x' * 10**9 }}");
    assert!(
        error.contains("engine ran out of fuel") || error.contains("repeated string is too large"),
        "{error}"
    );
}

#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn set_doubling_bomb_exhausts_fuel_after_bounded_growth() {
    let bomb = "{% set s = 'x' * 50000000 %}{% set s = s ~ s %}{% set s = s ~ s %}";
    // The 50 MB repetition and first 100 MB concatenation fit the 5M-fuel
    // (320M-unit) budget. The next 200 MB operation exceeds the remaining
    // 170M units and is refused before allocation. The intermediate's `length`
    // filter spends another 100M units on its input.
    let intermediate = "{% set s = 'x' * 50000000 %}{% set s = s ~ s %}m-{{ s | length }}";
    let expanded = expect_render(intermediate);
    assert_eq!(expanded["benchmark"]["model"], json!("m-100000000"));

    let error = expect_error(bomb);
    assert!(error.contains("engine ran out of fuel"), "{error}");

    let scaled = "{% set s = 'x' * 1000 %}{% set s = s ~ s %}{% set s = s ~ s %}\
                {% set s = s ~ s %}{% set s = s ~ s %}m-{{ s | length }}";
    let expanded = expect_render(scaled);
    assert_eq!(expanded["benchmark"]["model"], json!("m-16000"));
}

#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn composition_statements_cannot_read_files_without_a_loader() {
    for template in [
        "{% include 'config.yaml' %}",
        "{% import 'macros.j2' as m %}",
        "{% from 'macros.j2' import m %}",
        "{% extends 'base.j2' %}",
    ] {
        let error = expect_error(template);
        assert!(error.contains("template not found"), "{template}: {error}");
    }
}

#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn materializing_filters_reject_lazily_repeated_sequences() {
    for template in [
        "{{ (range(100000) * 1000) | list | length }}",
        "{{ (range(10) * 10000000) | join(',') }}",
        "{{ ([1] * 100000000) | sum }}",
    ] {
        let error = expect_error(template);
        assert!(error.contains("exceeds the 100000-item limit"), "{error}");
    }
    let error = expect_error("{{ range(100001) | length }}");
    assert!(error.contains("range has too many elements"), "{error}");
}

#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn size_predictable_string_filters_reject_amplification() {
    let error = expect_error("{{ ('x' * 1000) | replace('x', 'y' * 100000) }}");
    assert!(error.contains("`replace` output exceeds"), "{error}");
    let error = expect_error("{{ 'a' | indent(100000000, true) }}");
    assert!(error.contains("`indent` output exceeds"), "{error}");
}

#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn deadline_bounds_native_containment() {
    let document = json!({"benchmark": {"model": "{{ -1 in (range(100000) * 1000) }}"}});
    let started = Instant::now();
    let error = probe_expand_templates(document, Some(Duration::from_millis(20)))
        .expect_err("slow containment must time out");
    assert!(started.elapsed() < Duration::from_secs(5));
    // Whichever bound lands first: the deadline, or fuel stopping the walk.
    let error = format!("{error:#}");
    assert!(
        error.contains("exceeded the 20 ms time limit") || error.contains("engine ran out of fuel"),
        "{error}"
    );
}

#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn undefined_attribute_and_name_are_reported_like_python() {
    let document = json!({"benchmark": {
        "phases": [{"name": "profiling", "rate": 5}],
        "model": "{{ phases.nope.rate }}",
    }});
    let error = expand_scoped(document).expect_err("undefined attribute fails");
    assert!(
        format!("{error:#}").contains("at benchmark.model: 'dict object' has no attribute 'nope'"),
        "{error:#}"
    );
    let error = expect_error("{{ model_nme }}");
    assert!(error.contains("'model_nme' is undefined"), "{error}");
    let error = expect_error("{{ 9223372036854775807 * 100000000000000000000 }}");
    assert!(!error.contains("undefined"), "{error}");
    assert!(!error.contains("invalid template reference"), "{error}");
}
