// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native user-file rendering resource-bound proof.

use std::time::{Duration, Instant};

use serde_json::json;

use aiperf::config::probe_render_user_files;

fn render_error(template: &str) -> String {
    let entries = json!([{"path": "note.txt", "content": template}])
        .as_array()
        .expect("entries array")
        .clone();
    let context = serde_json::Map::new();
    let error = probe_render_user_files(entries, context, "Kubernetes".to_owned(), None)
        .expect_err("template must be refused");
    format!("{error:#}")
}

#[test]
fn loop_bomb_exhausts_the_render_fuel() {
    // Nested native ranges are 10^10 loop instructions without fuel.
    let error = render_error(
        "{% for a in range(100000) %}{% for b in range(100000) %}x{% endfor %}{% endfor %}",
    );
    assert!(error.contains("engine ran out of fuel"), "{error}");
}

#[test]
fn materializing_filters_reject_lazily_repeated_sequences() {
    let error = render_error("{{ (range(100000) * 1000) | list | length }}");
    assert!(error.contains("exceeds the 100000-item limit"), "{error}");
}

#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn deadline_bounds_native_containment() {
    // `in` over the largest repetition MiniJinja allows (10^8 elements)
    // iterates natively inside one VM instruction. Fuel meters each element,
    // so the render stops on its own within one budget and the join returns
    // promptly; the 20 ms deadline expires first and reports the limit.
    let entries = json!([{"path": "note.txt", "content": "{{ -1 in (range(100000) * 1000) }}"}])
        .as_array()
        .expect("entries array")
        .clone();
    let started = Instant::now();
    let error = probe_render_user_files(
        entries,
        serde_json::Map::new(),
        "Kubernetes".to_owned(),
        Some(Duration::from_millis(20)),
    )
    .expect_err("slow containment must time out");
    assert!(started.elapsed() < Duration::from_secs(5));
    // Whichever bound lands first: the deadline, or fuel stopping the walk.
    let error = format!("{error:#}");
    assert!(
        error.contains("exceeded the 20 ms time limit") || error.contains("engine ran out of fuel"),
        "{error}"
    );
}
