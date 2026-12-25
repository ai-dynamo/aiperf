// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Independent native-v2 media statistics oracle over actual emitted rows.

use std::collections::BTreeMap;

use serde_json::Value;

pub(crate) fn assert_media_metrics(report: &Value, rows: &[Value]) {
    // Preserve the actual parsed artifact values in the parent-owned raw test
    // log before fixture TempDirs disappear; the proof driver can reparse them.
    eprintln!(
        "measured-media artifact witness {}",
        serde_json::json!({"report": report, "media_rows": rows})
    );
    if rows.is_empty() {
        assert!(
            report.get("media_metrics").is_none(),
            "no synthetic empty distributions: {report}"
        );
        return;
    }
    let completed: Vec<&Value> = rows
        .iter()
        .filter(|row| {
            row["completed"]
                .as_bool()
                .expect("every media row has an explicit completion state")
        })
        .collect();
    assert_eq!(report["media_counters"]["total_fetches"], rows.len());
    assert_eq!(
        report["media_counters"]["completed_fetches"],
        completed.len()
    );
    assert_eq!(
        report["media_counters"]["incomplete_fetches"],
        rows.len() - completed.len()
    );
    if completed.is_empty() {
        assert!(
            report.get("media_metrics").is_none(),
            "incomplete-only rows produce no completed-fetch distributions: {report}"
        );
        return;
    }
    let mut per_rid: BTreeMap<&str, (f64, f64)> = BTreeMap::new();
    for row in &completed {
        let rollup = per_rid
            .entry(row["rid"].as_str().expect("observed RID"))
            .or_default();
        rollup.0 += row["bytes"].as_f64().expect("observed bytes");
        rollup.1 += 1.0;
    }
    let metrics = report["media_metrics"]
        .as_object()
        .expect("measured media distributions");
    assert_eq!(metrics.len(), 6, "exact existing metric set");
    let timings = [
        ("time_to_media_fetch", "time_to_media_fetch_ns"),
        ("media_serving_latency", "serving_latency_ns"),
        ("media_time_to_first_byte", "time_to_first_byte_ns"),
        ("media_transfer_duration", "transfer_duration_ns"),
    ];
    for (name, column) in timings {
        assert_distribution(
            &metrics[name],
            "ns",
            completed
                .iter()
                .map(|row| row[column].as_f64().unwrap())
                .collect(),
        );
    }
    assert_distribution(
        &metrics["media_bytes_served"],
        "bytes",
        per_rid.values().map(|(bytes, _)| *bytes).collect(),
    );
    assert_distribution(
        &metrics["media_fetch_count"],
        "count",
        per_rid.values().map(|(_, count)| *count).collect(),
    );
}

fn assert_distribution(metric: &Value, unit: &str, mut samples: Vec<f64>) {
    assert_eq!(metric["type"], "distribution");
    assert_eq!(metric["unit"], unit);
    let series = metric["series"].as_array().unwrap();
    assert_eq!(series.len(), 1);
    assert!(series[0]["labels"].is_null());
    assert!(series[0].get("endpoint_url").is_none());
    assert!(series[0].get("timeslices").is_none());
    let stats = &series[0]["stats"];
    samples.sort_by(f64::total_cmp);
    let count = samples.len();
    let sum: f64 = samples.iter().sum();
    let avg = sum / count as f64;
    let std = if count == 1 {
        0.0
    } else {
        (samples
            .iter()
            .map(|value| (value - avg).powi(2))
            .sum::<f64>()
            / (count - 1) as f64)
            .sqrt()
    };
    assert_eq!(stats["count"], count);
    for (key, expected) in [
        ("sum", sum),
        ("avg", avg),
        ("min", samples[0]),
        ("max", samples[count - 1]),
        ("std", std),
    ] {
        close(&stats[key], expected);
    }
    assert_eq!(stats["percentiles"].as_object().unwrap().len(), 9);
    for percentile in [1, 5, 10, 25, 50, 75, 90, 95, 99] {
        let position = (count - 1) as f64 * f64::from(percentile) / 100.0;
        let lower = position.floor() as usize;
        let upper = position.ceil() as usize;
        let expected =
            samples[lower] * (1.0 - position.fract()) + samples[upper] * position.fract();
        close(&stats["percentiles"][format!("p{percentile}")], expected);
    }
}

fn close(actual: &Value, expected: f64) {
    let actual = actual.as_f64().expect("finite measured statistic");
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-9 * expected.abs().max(1.0),
        "actual {actual}, expected {expected}"
    );
}
