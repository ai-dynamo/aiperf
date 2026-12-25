// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A redirected profiling run emits the oracle's rolling realtime
//! block when `AIPERF_UI_REALTIME_METRICS_ENABLED` asks for it.
//!
//! The headless default stays byte-silent (the oracle's
//! `_apply_verbosity_and_ui`), so the gate is the explicit opt-in an
//! external benchmark harness sets.

use crate::common;
use common::*;

use aiperf_mock_server::config::MockServerConfig;

/// The opt-in under test.
const ENV: &str = "AIPERF_UI_REALTIME_METRICS_ENABLED";

/// A duration-bounded single-worker profiling run of `seconds`.
fn args(url: &str, seconds: u32) -> String {
    args_with_workers(url, seconds, 1)
}

/// A duration-bounded profiling run of `seconds` on `workers` fixed workers.
/// `workers > 1` takes the thread-per-core sharded path, whose coordinator
/// publishes the live tables (the default on any multi-core host once the
/// concurrency is at least two).
fn args_with_workers(url: &str, seconds: u32, workers: u32) -> String {
    format!(
        "--model {DEFAULT_MODEL} --url {url} --endpoint-type chat --streaming \
         --benchmark-duration {seconds} --concurrency 4 --workers-max {workers} \
         --export-level raw --tokenizer builtin \
         --synthetic-input-tokens-mean 32 --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean 8 --output-tokens-stddev 0"
    )
}

/// Assert stdout carries at least one complete realtime block.
fn assert_block_rendered(stdout: &str) {
    assert!(
        stdout.contains("[realtime "),
        "the opt-in must emit the block; stdout:\n{stdout}"
    );
    assert!(
        stdout.contains(" profiling]"),
        "the block header names the profiling phase; stdout:\n{stdout}"
    );
    let summary = stdout
        .lines()
        .find(|line| line.contains("done=") && line.contains("rps="))
        .unwrap_or_else(|| panic!("no counter/rate summary row; stdout:\n{stdout}"));
    assert!(
        summary.contains("tput_in=") && summary.contains("tput_out="),
        "the summary row carries both token rates: {summary}"
    );
    assert!(
        summary.contains("ok=") && summary.contains("err="),
        "the summary row carries the success and error counters: {summary}"
    );
    // The latency rows follow, with the oracle's p50/p75/p95/p99 columns.
    let ttft = stdout
        .lines()
        .find(|line| line.contains("ttft") && line.contains("p50="))
        .unwrap_or_else(|| panic!("no ttft row; stdout:\n{stdout}"));
    for column in ["p50=", "p75=", "p95=", "p99="] {
        assert!(ttft.contains(column), "ttft row missing {column}: {ttft}");
    }
}

/// The value of `key=` in a block row (`done=1,234` -> 1234.0).
fn field(row: &str, key: &str) -> f64 {
    let start = row
        .find(&format!("{key}="))
        .unwrap_or_else(|| panic!("no {key}= in {row}"))
        + key.len()
        + 1;
    let value: String = row[start..]
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.' || *c == ',')
        .filter(|c| *c != ',')
        .collect();
    value
        .parse()
        .unwrap_or_else(|_| panic!("unparseable {key}= in {row}"))
}

/// Assert stdout carries at least two blocks, one per cadence tick, whose
/// counters advance and whose second tick derives a positive delta rate.
fn assert_blocks_advance(stdout: &str) {
    assert_block_rendered(stdout);
    let headers = stdout
        .lines()
        .filter(|line| line.contains("[realtime "))
        .count();
    let summaries: Vec<&str> = stdout
        .lines()
        .filter(|line| line.contains("done=") && line.contains("rps="))
        .collect();
    // The block's scheduler row (`  sent=N  in_flight=N  cancelled=N
    // duration=...`), not the engine's `sending complete | sent=...,
    // in_flight=...` phase notice, which carries no `duration=`.
    let schedulers: Vec<&str> = stdout
        .lines()
        .filter(|line| {
            line.contains("  sent=")
                && line.contains("  in_flight=")
                && line.contains("  duration=")
        })
        .collect();
    assert!(
        summaries.len() >= 2 && headers == summaries.len() && schedulers.len() == headers,
        "one header, summary and scheduler row per tick, at least two ticks; stdout:\n{stdout}"
    );
    let (first, last) = (summaries[0], summaries[summaries.len() - 1]);
    assert!(
        field(last, "done") > field(first, "done"),
        "completed counters advance between ticks: {first} -> {last}"
    );
    assert!(
        field(schedulers[schedulers.len() - 1], "sent") > field(schedulers[0], "sent"),
        "issued counters advance between ticks: {} -> {}",
        schedulers[0],
        schedulers[schedulers.len() - 1]
    );
    assert!(
        field(summaries[1], "rps") > 0.0,
        "the second tick derives a positive delta rate: {}",
        summaries[1]
    );
}

fn mock() -> MockServerConfig {
    MockServerConfig {
        fast: true,
        no_tokenizer: true,
        workers: 1,
        ..MockServerConfig::default()
    }
}

#[tokio::test]
async fn realtime_block_opt_in_emits_counters_and_rate_headless() {
    let h = AIPerfHarness::new_with(mock()).await;
    let r = h.run_env(
        &format!("{} --stats-interval 1", args(&h.mock.url, 8)),
        &[(ENV, "true")],
    );
    assert!(r.success(), "profile failed: {}", r.stderr);
    assert_blocks_advance(&r.stdout);
}

/// The flagship AgentX caller passes no `--workers-max`, so on any
/// multi-core host with concurrency >= 2 the run shards. The sharded
/// coordinator must feed the block a profiling-scoped table too.
#[tokio::test]
async fn realtime_block_renders_on_a_sharded_run() {
    let h = AIPerfHarness::new_with(mock()).await;
    let r = h.run_env(
        &format!(
            "{} --stats-interval 1",
            args_with_workers(&h.mock.url, 8, 2)
        ),
        &[(ENV, "true")],
    );
    assert!(r.success(), "profile failed: {}", r.stderr);
    assert_blocks_advance(&r.stdout);
}

#[tokio::test]
async fn realtime_block_stays_silent_without_the_opt_in() {
    let h = AIPerfHarness::new_with(mock()).await;
    let r = h.run_env_without(
        &format!("{} --stats-interval 1", args(&h.mock.url, 8)),
        &[],
        &[ENV],
    );
    assert!(r.success(), "profile failed: {}", r.stderr);
    assert!(
        !r.stdout.contains("[realtime "),
        "a redirected run without the opt-in stays silent; stdout:\n{}",
        r.stdout
    );
    assert!(
        r.stdout.contains("NVIDIA AIPerf | LLM Metrics"),
        "the results table still renders; stdout:\n{}",
        r.stdout
    );
}

/// Long enough that the 30 s live cadence -- the explicit `--stats-interval
/// 30` below, and the fallback an authored `0` resolves to
/// (`Runtime::realtime_metrics_interval`) -- publishes a profiling-scoped
/// table while the phase still runs. A shorter run publishes no phase table
/// at that cadence, so a silent result would prove nothing about the gate.
const CADENCE_RUN_SECONDS: u32 = 40;

/// The positive control for the zero-interval test below: the identical run
/// at the identical 30 s cadence renders the block, so the zero-interval
/// run's silence comes from the gate, not from a missing table.
#[tokio::test]
async fn realtime_block_renders_at_a_thirty_second_cadence() {
    let h = AIPerfHarness::new_with(mock()).await;
    let r = h.run_env(
        &format!(
            "{} --stats-interval 30",
            args(&h.mock.url, CADENCE_RUN_SECONDS)
        ),
        &[(ENV, "true")],
    );
    assert!(r.success(), "profile failed: {}", r.stderr);
    assert_block_rendered(&r.stdout);
}

#[tokio::test]
async fn realtime_block_zero_stats_interval_disables_the_log_block() {
    let h = AIPerfHarness::new_with(mock()).await;
    let r = h.run_env(
        &format!(
            "{} --stats-interval 0",
            args(&h.mock.url, CADENCE_RUN_SECONDS)
        ),
        &[(ENV, "true")],
    );
    assert!(r.success(), "profile failed: {}", r.stderr);
    assert!(
        !r.stdout.contains("[realtime "),
        "`--stats-interval 0` disables only the per-tick log block; stdout:\n{}",
        r.stdout
    );
}
