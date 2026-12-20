// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tuned-mock timing and data checks for `profile_export_raw.jsonl`.
#![allow(clippy::doc_lazy_continuation, clippy::field_reassign_with_default)]
//!
//! # The raw-record schema this parses
//!
//! Each line of `profile_export_raw.jsonl` (see
//! `aiperf_results::records::RawRecordRow`) carries:
//!   * `metadata.request_start_ns` / `request_end_ns` — the reference
//!     wall-clock epoch bounds (omitted under a virtual clock), alongside the
//!     monotonic companions below; these tests pin the monotonic values.
//!   * `metadata.request_start_monotonic_ns` / `request_end_monotonic_ns` —
//!     request bounds on the run's monotonic clock timeline, NOT wall-clock.
//!     Their difference is the `latency_ms` this module computes below, which
//!     these tests pin against `ttft + (osl-1)*itl`. It is NOT always
//!     byte-identical to the metrics store's own `request_latency` metric,
//!     which uses `last_content_ns.unwrap_or(end_ns) - start_ns` and so can
//!     differ when a trailing usage-only or `[DONE]` frame arrives after the
//!     last content chunk. A test that configures the mock's trailing
//!     usage-chunk delay declares it via
//!     `TunedExpectations::trailing_usage_delay_ms` so the raw-bounds
//!     expectation stays terminal-anchored; the content-bounded
//!     `request_latency` metric contract is asserted from `outputs.json`
//!     instead (see `test_trailing_usage_chunk_latency.rs`).
//!   * `start_perf_ns` — the request's start on the perf-counter timeline that
//!     `responses[].perf_ns` share (a DIFFERENT epoch from
//!     `request_start_monotonic_ns`, so never subtract one from the other).
//!   * `responses[]` — one entry per received SSE frame, each
//!     `{ perf_ns, packets: [{ name: "data", value: "<chunk>" }] }`. The chunk
//!     `value` is either a JSON `chat.completion.chunk` or the literal `[DONE]`.
//!
//! # Generated-token accounting
//!
//! OSL is the count of *generated-token* chunks — a data chunk whose
//! `choices[0].delta.content` or Messages `delta.text` is present (non-null).
//! It EXCLUDES:
//!   * the terminal `[DONE]` sentinel,
//!   * the `stream_options.include_usage` usage chunk (empty `choices`), which
//!     arrives ~0 ms after the last token, and
//!   * `reasoning_content` chunks (reasoning models stream those separately).
//!   Counting a trailing usage or `[DONE]` chunk inflates OSL and dilutes ITL,
//!   which is why
//!   callers pin a NON-reasoning model (`gpt-4`) so `content` chunks == the
//!   requested output cap exactly.
//!
//! Timing derived per record (all in milliseconds):
//!   * TTFT   = (first content chunk `perf_ns` - `start_perf_ns`)
//!   * ITL    = mean gap between consecutive content chunks' `perf_ns`
//!   * latency = (`request_end_monotonic_ns` - `request_start_monotonic_ns`),
//!     which approximates but is not always identical to the metrics store's
//!     `request_latency` (see above)
//!

use serde_json::Value;

use super::MockServerConfig;

/// Strict host-clock comparisons belong to the explicit, one-case-at-a-time
/// Make tier. Ordinary e2e coverage checks wire and metric anchors instead.
/// This flag does not establish a quiet host or relax any strict tolerance.
pub fn serial_timing_tier() -> bool {
    match std::env::var("AIPERF_E2E_TIMING_TIER") {
        Err(std::env::VarError::NotPresent) => false,
        Ok(value) if value == "serial" => true,
        value => panic!("invalid explicit e2e timing tier: {value:?}"),
    }
}

/// Extra milliseconds added to the strict TTFT or ITL tolerances in the serial
/// tier, from `AIPERF_E2E_TIMING_TTFT_SLACK_MS` / `AIPERF_E2E_TIMING_ITL_SLACK_MS`
/// (default 0). A shared 2 vCPU CI runner's sleep-based mock overshoots a 10 ms
/// token gap by several milliseconds, and multi-process cases overshoot the
/// first token by tens, even with one test running, so CI states its slack
/// explicitly. It relaxes no tolerance anywhere else and does not make a run
/// comparable with a quiet host.
fn timing_slack_ms(variable: &str) -> f64 {
    match std::env::var(variable) {
        Err(std::env::VarError::NotPresent) => 0.0,
        Ok(value) => match value.parse::<f64>() {
            Ok(slack) if slack.is_finite() && slack >= 0.0 => slack,
            _ => panic!("invalid {variable}: {value:?}"),
        },
        Err(error) => panic!("invalid {variable}: {error}"),
    }
}

fn ttft_slack_ms() -> f64 {
    timing_slack_ms("AIPERF_E2E_TIMING_TTFT_SLACK_MS")
}

/// Explicit serial-tier ITL allowance for coarse shared-host scheduling.
pub fn itl_slack_ms() -> f64 {
    timing_slack_ms("AIPERF_E2E_TIMING_ITL_SLACK_MS")
}

/// Index standard/raw rows by unique request identity, refusing duplicates.
pub fn records_by_request_id<'a>(
    rows: &'a [Value],
    plane: &str,
) -> std::collections::BTreeMap<&'a str, &'a Value> {
    let mut indexed = std::collections::BTreeMap::new();
    for row in rows {
        let id = row["metadata"]["x_request_id"]
            .as_str()
            .expect("request id");
        assert!(
            indexed.insert(id, row).is_none(),
            "duplicate {plane} request id {id}"
        );
    }
    indexed
}

/// Reconcile exported metrics with the exact captured content-frame timestamps,
/// not a host-clock target. Usage and terminal frames never count as content.
pub fn assert_raw_records_wire_consistent(
    records: &[Value],
    metrics: &[Value],
    osl: usize,
    model: Option<&str>,
) {
    assert!(!records.is_empty());
    assert_eq!(records.len(), metrics.len());
    let raw_by_id = records_by_request_id(records, "raw");
    let metrics_by_id = records_by_request_id(metrics, "metric");
    assert!(
        raw_by_id.keys().eq(metrics_by_id.keys()),
        "raw and metric request id sets differ"
    );
    for record in records {
        assert_eq!(record["status"], 200);
        assert!(record.get("error").is_none_or(Value::is_null));
        let id = record["metadata"]["x_request_id"]
            .as_str()
            .expect("request id");
        let row = metrics_by_id[id];
        assert!(row["error"].is_null());
        for field in [
            "request_start_monotonic_ns",
            "first_token_monotonic_ns",
            "request_end_monotonic_ns",
        ] {
            assert_eq!(record["metadata"][field], row["metadata"][field]);
        }
        let meta = &record["metadata"];
        let start = meta["request_start_monotonic_ns"].as_i64().unwrap();
        let first = meta["first_token_monotonic_ns"].as_i64().unwrap();
        let end = meta["request_end_monotonic_ns"].as_i64().unwrap();
        assert!(start <= first && first <= end);
        let perf_start = record["start_perf_ns"].as_i64().unwrap();
        let mut previous = perf_start;
        for response in record["responses"].as_array().unwrap() {
            let perf = response["perf_ns"].as_i64().unwrap();
            assert!(previous <= perf && perf - perf_start <= end - start);
            previous = perf;
        }
        let content: Vec<_> = data_chunks(record)
            .into_iter()
            .filter(|(_, obj)| is_content_chunk(obj))
            .collect();
        assert_eq!(content.len(), osl, "content frames for {id}");
        if let Some(model) = model {
            for (_, obj) in &content {
                assert_eq!(obj["model"], model);
            }
        }
        let first_perf = content.first().unwrap().0;
        let last_perf = content.last().unwrap().0;
        assert_eq!(first_perf - perf_start, first - start);
        let ttft = (first_perf - perf_start) as f64 / 1e6;
        let latency = (last_perf - perf_start) as f64 / 1e6;
        for (metric, expected) in [("time_to_first_token", ttft), ("request_latency", latency)] {
            let actual = row["metrics"][metric]["value"].as_f64().unwrap();
            assert!(
                actual.is_finite() && (actual - expected).abs() < 0.01,
                "{id}: {metric} {actual} disagrees with captured anchors {expected}"
            );
        }
        let tokens = row["metrics"]["output_sequence_length"]["value"]
            .as_f64()
            .unwrap();
        assert!(tokens > 1.0);
        let itl = row["metrics"]["inter_token_latency"]["value"]
            .as_f64()
            .unwrap();
        let expected = (last_perf - first_perf) as f64 / 1e6 / (tokens - 1.0);
        assert!(
            itl.is_finite() && (itl - expected).abs() < 0.01,
            "{id}: ITL {itl} disagrees with captured anchors {expected}"
        );
    }
}

/// A mock tuned for deterministic, jitter-free per-token latency and fixed
/// sequence lengths — the target every timing assertion is checked against.
///
/// Analytic mode (scheduler off, the default) is used so per-request latency is
/// `ttft + (osl - 1) * itl` independent of concurrency, and `no_tokenizer` keeps
/// the mock fast to start without a HF download. Both jitter CVs are pinned to 0
/// so the model is exact, not distributional.
pub fn tuned_mock_config(ttft_ms: f64, itl_ms: f64) -> MockServerConfig {
    let mut cfg = MockServerConfig::default();
    cfg.no_tokenizer = true;
    cfg.ttft = ttft_ms;
    cfg.itl = itl_ms;
    cfg.ttft_jitter_cv = 0.0;
    cfg.itl_jitter_cv = 0.0;
    cfg.scheduler_enabled = false;
    cfg.fast = false;
    cfg
}

/// The tuned values each raw record's timing + data must reproduce.
#[derive(Debug, Clone)]
pub struct TunedExpectations {
    /// Configured mock TTFT (ms) — the first content token should arrive this
    /// long after request start, within `tol_ms`.
    pub ttft_ms: f64,
    /// Configured mock ITL (ms) — the mean inter-content-token gap, within
    /// `tol_ms`.
    pub itl_ms: f64,
    /// Requested output cap == the exact number of content chunks per record.
    pub osl: usize,
    /// Expected model string on each response chunk, when set.
    pub model: Option<String>,
    /// Expected HTTP status on each record (defaults to 200).
    pub status: u16,
    /// One-sided TTFT tolerance (ms). TTFT folds in connection setup + first-token
    /// queue wait, which inflates under CPU contention (a full parallel e2e suite,
    /// or a fork/multi-worker-group run); in isolation the overhead is ~1-2 ms. Kept tight,
    /// not a wide band — pass a small value for an isolated run.
    pub ttft_tol_ms: f64,
    /// One-sided ITL tolerance (ms). ITL is steady-state per-token pacing (the mock
    /// sleeps `itl` between tokens regardless of CPU pressure) and averages over the
    /// stream, so it stays knife-edge tight (~0.1 ms isolated, ~1 ms under load).
    pub itl_tol_ms: f64,
    /// The mock's configured delay between the last content chunk and the
    /// trailing usage-only chunk (`MockServerConfig::trailing_usage_delay_ms`).
    /// The raw record's `request_end_monotonic_ns` is the transport terminal —
    /// the oracle's exported `request_end_ns` is likewise the last SSE
    /// response's arrival — so with a nonzero trailing delay the raw-bounds
    /// latency expectation is `ttft + (osl-1)*itl + trailing_usage_delay_ms`.
    /// The content-bounded `request_latency` metric excludes the delay; assert
    /// that half from `outputs.json`, not from the raw bounds. Default 0.0: the
    /// trailing chunk then follows immediately and the two bounds coincide.
    pub trailing_usage_delay_ms: f64,
}

impl TunedExpectations {
    /// Tuned expectations for `(ttft_ms, itl_ms, osl)` with tight default
    /// tolerances and an HTTP-200 success expectation. Defaults leave TTFT enough
    /// headroom to be non-flaky in the shared parallel e2e suite while ITL stays
    /// knife-edge; tighten both for an isolated run.
    pub fn new(ttft_ms: f64, itl_ms: f64, osl: usize) -> Self {
        Self {
            ttft_ms,
            itl_ms,
            osl,
            model: None,
            status: 200,
            // TTFT error is one-sided, not jitter: the window spans connection
            // setup plus the mock's first-token sleep, and a sleep only resolves
            // to host scheduler wakeup granularity, so it always overshoots and
            // has no load-independent bound (observed +13.8ms at 87 concurrent
            // test binaries). Sizing this from the last observed sample invites a
            // re-widen after every load change, so it is fixed by what it must
            // DETECT: a dropped first-token delay (TTFT -> ~0ms) or a doubled one
            // (-> ~2x tuned), each a full tuned-TTFT away. 40ms clears both by a
            // wide margin at the 100ms TTFT these tests tune to.
            ttft_tol_ms: 40.0,
            itl_tol_ms: 2.0,
            trailing_usage_delay_ms: 0.0,
        }
    }

    /// Pin the model each response chunk must carry.
    pub fn model(mut self, model: &str) -> Self {
        self.model = Some(model.to_string());
        self
    }

    /// Override both tolerances (ms): TTFT and ITL.
    pub fn tol_ms(mut self, ttft_tol_ms: f64, itl_tol_ms: f64) -> Self {
        self.ttft_tol_ms = ttft_tol_ms;
        self.itl_tol_ms = itl_tol_ms;
        self
    }

    /// Declare the mock's trailing usage-chunk delay (ms) so the raw-bounds
    /// latency expectation includes it (the raw record's terminal is
    /// transport-terminal-anchored; see the field doc).
    pub fn trailing_usage_delay_ms(mut self, delay_ms: f64) -> Self {
        self.trailing_usage_delay_ms = delay_ms;
        self
    }
}

/// The timing + data extracted from one raw record.
#[derive(Debug, Clone)]
pub struct RawRecordTiming {
    /// Count of content-bearing (generated-token) chunks == OSL.
    pub osl: usize,
    /// (first content `perf_ns` - `start_perf_ns`) in ms, if any content chunk.
    pub ttft_ms: Option<f64>,
    /// Mean gap between consecutive content chunks in ms, if >= 2 chunks.
    pub itl_ms: Option<f64>,
    /// (`request_end_monotonic_ns` - `request_start_monotonic_ns`) in ms.
    pub latency_ms: f64,
    /// HTTP status, if present.
    pub status: Option<u16>,
    /// Model string observed on the first content chunk, if present.
    pub model: Option<String>,
}

/// Iterate a raw record's SSE data chunks, yielding `(perf_ns, parsed_json)` for
/// every non-`[DONE]` data packet.
fn data_chunks(record: &Value) -> Vec<(i64, Value)> {
    let mut out = Vec::new();
    let Some(responses) = record.get("responses").and_then(Value::as_array) else {
        return out;
    };
    for resp in responses {
        let perf_ns = resp.get("perf_ns").and_then(Value::as_i64).unwrap_or(0);
        let Some(packets) = resp.get("packets").and_then(Value::as_array) else {
            continue;
        };
        for packet in packets {
            if packet.get("name").and_then(Value::as_str) != Some("data") {
                continue;
            }
            let Some(raw) = packet.get("value").and_then(Value::as_str) else {
                continue;
            };
            let trimmed = raw.trim();
            if trimmed == "[DONE]" {
                continue;
            }
            if let Ok(obj) = serde_json::from_str::<Value>(trimmed) {
                out.push((perf_ns, obj));
            }
        }
    }
    out
}

/// True when a Chat `choices[0].delta.content` or Messages `delta.text` frame
/// carries a generated token. This defines OSL and excludes usage and
/// `reasoning_content`-only chunks.
fn is_content_chunk(obj: &Value) -> bool {
    obj.get("choices")
        .and_then(Value::as_array)
        .and_then(|choices| choices.first())
        .and_then(|choice| choice.get("delta"))
        .and_then(|delta| delta.get("content"))
        .map(|content| !content.is_null())
        .unwrap_or(false)
        || obj
            .pointer("/delta/text")
            .and_then(Value::as_str)
            .is_some_and(|text| !text.is_empty())
        || (obj["type"] == "response.output_text.delta"
            && obj["delta"].as_str().is_some_and(|text| !text.is_empty()))
}

/// `extract_timing` defaults missing request anchors to zero, so the magnitude
/// checks cannot be the only guard against records that never carried them.
fn assert_latency_anchors_present(index: usize, record: &Value) {
    let metadata = &record["metadata"];
    let start = metadata["request_start_monotonic_ns"].as_i64();
    let end = metadata["request_end_monotonic_ns"].as_i64();
    assert!(
        start.is_some() && end.is_some_and(|end| Some(end) >= start),
        "record {index}: request start/end monotonic anchors missing or inverted: {metadata}"
    );
}

/// Extract the tuned-relevant timing + data from a single raw record.
pub fn extract_timing(record: &Value) -> RawRecordTiming {
    let start_perf_ns = record.get("start_perf_ns").and_then(Value::as_i64);
    let metadata = record.get("metadata");
    let request_start_ns = metadata
        .and_then(|m| m.get("request_start_monotonic_ns"))
        .and_then(Value::as_i64)
        .unwrap_or(0);
    let request_end_ns = metadata
        .and_then(|m| m.get("request_end_monotonic_ns"))
        .and_then(Value::as_i64)
        .unwrap_or(0);

    let chunks = data_chunks(record);
    let content_perf: Vec<i64> = chunks
        .iter()
        .filter(|(_, obj)| is_content_chunk(obj))
        .map(|(perf_ns, _)| *perf_ns)
        .collect();

    let model = chunks
        .iter()
        .find(|(_, obj)| is_content_chunk(obj))
        .and_then(|(_, obj)| obj.get("model").and_then(Value::as_str))
        .map(str::to_string);

    let ttft_ms = match (start_perf_ns, content_perf.first()) {
        (Some(start), Some(&first)) => Some((first - start) as f64 / 1e6),
        _ => None,
    };

    let itl_ms = if content_perf.len() >= 2 {
        let gaps: Vec<f64> = content_perf
            .windows(2)
            .map(|pair| (pair[1] - pair[0]) as f64 / 1e6)
            .collect();
        Some(gaps.iter().sum::<f64>() / gaps.len() as f64)
    } else {
        None
    };

    RawRecordTiming {
        osl: content_perf.len(),
        ttft_ms,
        itl_ms,
        latency_ms: (request_end_ns - request_start_ns) as f64 / 1e6,
        status: record
            .get("status")
            .and_then(Value::as_u64)
            .map(|s| s as u16),
        model,
    }
}

/// Detect timer virtualization that collapses the mock's `timerfd` sleeps.
///
/// Returns `true` (and prints a clear `SKIP:` line) when the first record's
/// measured TTFT is drastically below the tuned value (`< tuned / 4`), which is
/// only possible when the configured first-token sleep was not observed.
pub fn timing_fast_forwarded(records: &[Value], tuned_ttft_ms: f64) -> bool {
    let Some(first) = records.first() else {
        return false;
    };
    let Some(ttft) = extract_timing(first).ttft_ms else {
        return false;
    };
    if ttft < tuned_ttft_ms / 4.0 {
        eprintln!(
            "SKIP: timing e2e requires an un-sandboxed / real-timer environment \
             (mock timerfd sleeps were fast-forwarded: first-record TTFT {ttft:.3}ms \
             is far below tuned {tuned_ttft_ms}ms)"
        );
        return true;
    }
    false
}

/// Assert every raw record's on-the-wire TIMING (TTFT / ITL / request_latency)
/// and DATA (OSL / model / status) reproduces the tuned mock within
/// `expected.tol_ms`.
///
/// Panics with a per-record diagnostic on the first violation. `records` must be
/// non-empty — an empty slice means the run produced no `profile_export_raw.jsonl`
/// (wrong `--export-level`, or the run failed), which is itself a failure.
pub fn assert_raw_records_timing_and_data(records: &[Value], expected: &TunedExpectations) {
    assert!(
        !records.is_empty(),
        "no raw records to verify — did the run pass `--export-level raw` and succeed?"
    );

    // Magnitude bounds compare host timers and belong to the serial tier; the
    // default tier still checks status, OSL, model, and that timing is present.
    let strict_timing = serial_timing_tier();
    let ttft_tol = expected.ttft_tol_ms + ttft_slack_ms();
    let itl_tol = expected.itl_tol_ms + itl_slack_ms();
    // Latency tolerance accumulates TTFT tolerance and one ITL tolerance per gap.
    let latency_tol = ttft_tol + (expected.osl.saturating_sub(1)) as f64 * itl_tol;
    // The raw-bounds latency ends at the transport terminal. A trailing
    // usage-only chunk delayed by the mock's `trailing_usage_delay_ms` knob
    // arrives after the last content chunk, so the terminal-anchored
    // expectation carries the delay as an explicit term.
    let expected_latency = expected.ttft_ms
        + (expected.osl.saturating_sub(1)) as f64 * expected.itl_ms
        + expected.trailing_usage_delay_ms;
    let latency_formula = if expected.trailing_usage_delay_ms > 0.0 {
        "ttft + (osl-1)*itl + trailing_usage_delay_ms"
    } else {
        "ttft + (osl-1)*itl"
    };

    for (index, record) in records.iter().enumerate() {
        let timing = extract_timing(record);
        assert_latency_anchors_present(index, record);

        assert_eq!(
            timing.status,
            Some(expected.status),
            "record {index}: status {:?} != expected {}\n{record}",
            timing.status,
            expected.status
        );

        assert_eq!(
            timing.osl, expected.osl,
            "record {index}: OSL (content chunks) {} != expected {} \
             (did a usage/[DONE] chunk leak in, or a reasoning model split the stream?)",
            timing.osl, expected.osl
        );

        if let Some(want_model) = &expected.model {
            assert_eq!(
                timing.model.as_deref(),
                Some(want_model.as_str()),
                "record {index}: model {:?} != expected {want_model:?}",
                timing.model
            );
        }

        let ttft = timing
            .ttft_ms
            .unwrap_or_else(|| panic!("record {index}: no content chunk, cannot measure TTFT"));
        assert!(
            !strict_timing || (ttft - expected.ttft_ms).abs() <= ttft_tol,
            "record {index}: TTFT {ttft:.2}ms is not within {ttft_tol}ms of tuned {}ms",
            expected.ttft_ms
        );

        if expected.osl >= 2 {
            let itl = timing.itl_ms.unwrap_or_else(|| {
                panic!("record {index}: OSL {} but no ITL computed", timing.osl)
            });
            assert!(
                !strict_timing || (itl - expected.itl_ms).abs() <= itl_tol,
                "record {index}: mean ITL {itl:.3}ms is not within {itl_tol}ms of tuned {}ms",
                expected.itl_ms
            );
        }

        assert!(
            !strict_timing || (timing.latency_ms - expected_latency).abs() <= latency_tol,
            "record {index}: raw-bounds latency {:.2}ms is not within {latency_tol}ms of \
             tuned {expected_latency:.2}ms ({latency_formula})",
            timing.latency_ms
        );
    }
}

/// Assert every raw record's TIMING against the tuned `(ttft_ms, itl_ms)` using
/// **each record's own OSL** — for paths where the output length is not a fixed
/// constant (authored-payload multi-turn `inputs_json`, or a `dag_jsonl` graph
/// whose nodes carry a `max_tokens` the mock streams a variable count for,
/// because aiperf sends no exact-output control on those bodies).
///
/// Per record: TTFT ~= `ttft_ms`, mean ITL ~= `itl_ms` (when OSL >= 2), and
/// `request_latency` ~= `ttft_ms + (osl - 1) * itl_ms` where `osl` is the
/// record's measured content-chunk count. Each record must be a streamed HTTP
/// 200 with at least one content token.
/// `ttft_tol_ms` and `itl_tol_ms` are split because they degrade differently
/// under load: ITL is steady-state per-token pacing (the mock sleeps `itl`
/// between tokens regardless of CPU pressure, and averaging over the stream
/// smooths read jitter), so it stays knife-edge tight; TTFT folds in connection
/// setup + first-token queue wait, which inflates under CPU contention (many
/// concurrent subprocess-heavy e2e tests, or a fork/multi-worker-group graph run). Give
/// TTFT the headroom it needs for the path, keep ITL tight.
pub fn assert_raw_records_timing_self_consistent(
    records: &[Value],
    ttft_ms: f64,
    itl_ms: f64,
    ttft_tol_ms: f64,
    itl_tol_ms: f64,
) {
    assert_raw_records_timing_self_consistent_model(
        records,
        ttft_ms,
        itl_ms,
        ttft_tol_ms,
        itl_tol_ms,
        None,
    )
}

/// Like [`assert_raw_records_timing_self_consistent`] but additionally pins the
/// `model` on every record's content chunks when `model` is `Some` — the DATA
/// check the fixed-OSL variant carries. Callers whose payloads pin a model
/// (e.g. the multi-turn `inputs_json` fixtures streaming `gpt-4`) should assert
/// it here too, so a model-routing regression cannot hide behind timing-only
/// coverage.
pub fn assert_raw_records_timing_self_consistent_model(
    records: &[Value],
    ttft_ms: f64,
    itl_ms: f64,
    ttft_tol_ms: f64,
    itl_tol_ms: f64,
    model: Option<&str>,
) {
    assert!(
        !records.is_empty(),
        "no raw records to verify — did the run pass `--export-level raw` and succeed?"
    );

    let strict_timing = serial_timing_tier();
    let ttft_tol_ms = ttft_tol_ms + ttft_slack_ms();
    let itl_tol_ms = itl_tol_ms + itl_slack_ms();

    for (index, record) in records.iter().enumerate() {
        let timing = extract_timing(record);
        assert_latency_anchors_present(index, record);

        assert_eq!(
            timing.status,
            Some(200),
            "record {index}: status {:?} != 200\n{record}",
            timing.status
        );
        assert!(
            timing.osl >= 1,
            "record {index}: no content (generated-token) chunks in the stream"
        );

        if let Some(want_model) = model {
            assert_eq!(
                timing.model.as_deref(),
                Some(want_model),
                "record {index}: model {:?} != expected {want_model:?}",
                timing.model
            );
        }

        let ttft = timing
            .ttft_ms
            .unwrap_or_else(|| panic!("record {index}: no content chunk, cannot measure TTFT"));
        assert!(
            !strict_timing || (ttft - ttft_ms).abs() <= ttft_tol_ms,
            "record {index}: TTFT {ttft:.2}ms is not within {ttft_tol_ms}ms of tuned {ttft_ms}ms"
        );

        if timing.osl >= 2 {
            let itl = timing.itl_ms.unwrap_or_else(|| {
                panic!("record {index}: OSL {} but no ITL computed", timing.osl)
            });
            assert!(
                !strict_timing || (itl - itl_ms).abs() <= itl_tol_ms,
                "record {index}: mean ITL {itl:.3}ms is not within {itl_tol_ms}ms of tuned {itl_ms}ms"
            );
        }

        // Latency inherits the TTFT contention plus one ITL-tol per gap.
        let expected_latency = ttft_ms + (timing.osl.saturating_sub(1)) as f64 * itl_ms;
        let latency_tol = ttft_tol_ms + (timing.osl.saturating_sub(1)) as f64 * itl_tol_ms.max(0.5);
        assert!(
            !strict_timing || (timing.latency_ms - expected_latency).abs() <= latency_tol,
            "record {index}: request_latency {:.2}ms is not within {latency_tol}ms of \
             self-consistent {expected_latency:.2}ms (ttft + (osl-1)*itl, osl={})",
            timing.latency_ms,
            timing.osl
        );
    }
}

/// Parsing-only coverage for generated-token classification and timing.
#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// One millisecond in nanoseconds.
    const MS: i64 = 1_000_000;

    fn content_chunk(model: &str, token: &str) -> serde_json::Value {
        json!({
            "id": "chatcmpl-x",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": model,
            "choices": [{
                "index": 0,
                "finish_reason": null,
                "delta": {"content": token},
            }],
        })
    }

    fn reasoning_chunk(model: &str, token: &str) -> serde_json::Value {
        json!({
            "id": "chatcmpl-x",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": model,
            "choices": [{
                "index": 0,
                "finish_reason": null,
                "delta": {"content": null, "reasoning_content": token},
            }],
        })
    }

    fn messages_text_chunk(token: &str) -> serde_json::Value {
        json!({"type": "content_block_delta", "delta": {"text": token}})
    }

    fn usage_chunk(model: &str) -> serde_json::Value {
        json!({
            "id": "chatcmpl-x",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": model,
            "choices": [],
            "usage": {"prompt_tokens": 64, "completion_tokens": 1, "total_tokens": 65},
        })
    }

    fn response_entry(perf_ns: i64, raw: &str) -> serde_json::Value {
        json!({
            "perf_ns": perf_ns,
            "packets": [{"name": "data", "value": raw}],
        })
    }

    fn chunk_entry(perf_ns: i64, chunk: &serde_json::Value) -> serde_json::Value {
        response_entry(perf_ns, &chunk.to_string())
    }

    fn record(
        start_perf_ns: i64,
        request_start_ns: i64,
        request_end_ns: i64,
        status: u16,
        responses: Vec<serde_json::Value>,
    ) -> serde_json::Value {
        json!({
            "start_perf_ns": start_perf_ns,
            "status": status,
            "metadata": {
                "request_start_monotonic_ns": request_start_ns,
                "request_end_monotonic_ns": request_end_ns,
            },
            "responses": responses,
        })
    }

    fn wire_fixture() -> (Value, Value) {
        let mut raw = record(
            100 * MS,
            0,
            500 * MS,
            200,
            vec![
                chunk_entry(200 * MS, &content_chunk("gpt-4", "a")),
                chunk_entry(250 * MS, &content_chunk("gpt-4", "b")),
                chunk_entry(600 * MS, &usage_chunk("gpt-4")),
                response_entry(600 * MS, "[DONE]"),
            ],
        );
        raw["metadata"]["x_request_id"] = json!("request-1");
        raw["metadata"]["first_token_monotonic_ns"] = json!(100 * MS);
        let metrics = json!({"metadata": raw["metadata"], "error": null,
        "metrics": {
            "time_to_first_token": {"value": 100.0},
            "request_latency": {"value": 150.0},
            "inter_token_latency": {"value": 50.0},
            "output_sequence_length": {"value": 2.0}
        }});
        (raw, metrics)
    }

    #[test]
    fn wire_reconciliation_excludes_terminal_tail_without_host_targets() {
        let (raw, metrics) = wire_fixture();
        assert_raw_records_wire_consistent(&[raw], &[metrics], 2, Some("gpt-4"));
    }

    #[test]
    #[should_panic(expected = "request_latency")]
    fn wire_reconciliation_rejects_terminal_anchored_latency() {
        let (raw, mut metrics) = wire_fixture();
        metrics["metrics"]["request_latency"]["value"] = json!(500.0);
        assert_raw_records_wire_consistent(&[raw], &[metrics], 2, Some("gpt-4"));
    }

    #[test]
    #[should_panic(expected = "content frames")]
    fn wire_reconciliation_rejects_usage_as_content() {
        let (raw, metrics) = wire_fixture();
        assert_raw_records_wire_consistent(&[raw], &[metrics], 3, Some("gpt-4"));
    }

    #[test]
    #[should_panic(expected = "duplicate raw request id")]
    fn wire_reconciliation_rejects_duplicate_raw_id_masking_unmatched_error() {
        let (raw, metrics) = wire_fixture();
        let mut unmatched = metrics.clone();
        unmatched["metadata"]["x_request_id"] = json!("unmatched");
        unmatched["error"] = json!({"message": "must not be unchecked"});
        assert_raw_records_wire_consistent(
            &[raw.clone(), raw],
            &[metrics, unmatched],
            2,
            Some("gpt-4"),
        );
    }

    #[test]
    #[should_panic(expected = "duplicate metric request id")]
    fn wire_reconciliation_rejects_duplicate_metric_id() {
        let (raw, metrics) = wire_fixture();
        let mut second = raw.clone();
        second["metadata"]["x_request_id"] = json!("request-2");
        assert_raw_records_wire_consistent(
            &[raw, second],
            &[metrics.clone(), metrics],
            2,
            Some("gpt-4"),
        );
    }

    #[test]
    #[should_panic(expected = "raw and metric request id sets differ")]
    fn wire_reconciliation_rejects_unmatched_metric_row() {
        let (raw, mut metrics) = wire_fixture();
        metrics["metadata"]["x_request_id"] = json!("unmatched");
        metrics["error"] = json!({"message": "must not be unchecked"});
        assert_raw_records_wire_consistent(&[raw], &[metrics], 2, Some("gpt-4"));
    }

    #[test]
    fn wire_reconciliation_joins_reordered_unique_records() {
        let (raw, metrics) = wire_fixture();
        let mut second_raw = raw.clone();
        let mut second_metrics = metrics.clone();
        second_raw["metadata"]["x_request_id"] = json!("request-2");
        second_metrics["metadata"]["x_request_id"] = json!("request-2");
        assert_raw_records_wire_consistent(
            &[raw, second_raw],
            &[second_metrics, metrics],
            2,
            Some("gpt-4"),
        );
    }

    #[test]
    fn osl_excludes_reasoning_usage_and_done() {
        let start = MS;
        let responses = vec![
            chunk_entry(start + 40 * MS, &reasoning_chunk("gpt-4", "hmm")),
            chunk_entry(start + 100 * MS, &content_chunk("gpt-4", "hello")),
            chunk_entry(start + 100 * MS, &usage_chunk("gpt-4")),
            response_entry(start + 100 * MS, "[DONE]"),
        ];
        let rec = record(start, 0, 171 * MS, 200, responses);

        let timing = extract_timing(&rec);
        assert_eq!(timing.osl, 1, "only the content chunk counts toward OSL");
        assert_eq!(timing.status, Some(200));
        assert_eq!(timing.model.as_deref(), Some("gpt-4"));
        assert_eq!(
            timing.ttft_ms,
            Some(100.0),
            "TTFT from content chunk perf_ns"
        );
        assert_eq!(timing.itl_ms, None, "osl==1 has no inter-token gap");
        assert_eq!(timing.latency_ms, 171.0);
    }

    #[test]
    fn single_content_chunk_has_no_itl() {
        let start = 5 * MS;
        let responses = vec![chunk_entry(start + 100 * MS, &content_chunk("gpt-4", "a"))];
        let rec = record(start, 0, 105 * MS, 200, responses);

        let timing = extract_timing(&rec);
        assert_eq!(timing.osl, 1);
        assert_eq!(timing.ttft_ms, Some(100.0));
        assert_eq!(timing.itl_ms, None);
        assert_eq!(timing.latency_ms, 105.0);
    }

    #[test]
    fn multi_content_itl_from_content_gaps_only() {
        let start = 2 * MS;
        let responses = vec![
            chunk_entry(start + 100 * MS, &content_chunk("gpt-4", "t0")),
            chunk_entry(start + 112 * MS, &content_chunk("gpt-4", "t1")),
            chunk_entry(start + 116 * MS, &usage_chunk("gpt-4")),
            chunk_entry(start + 120 * MS, &content_chunk("gpt-4", "t2")),
            response_entry(start + 120 * MS, "[DONE]"),
        ];
        let rec = record(start, 0, 130 * MS, 200, responses);

        let timing = extract_timing(&rec);
        assert_eq!(timing.osl, 3, "three content chunks");
        assert_eq!(timing.ttft_ms, Some(100.0));
        let itl = timing.itl_ms.expect("osl>=2 yields an ITL");
        assert!(
            (itl - 10.0).abs() < 1e-9,
            "ITL should be the mean of content-only gaps (12, 8) = 10, got {itl}"
        );
        assert_eq!(timing.latency_ms, 130.0);
    }

    #[test]
    fn reasoning_prefix_does_not_shift_ttft() {
        let start = 0;
        let responses = vec![
            chunk_entry(10 * MS, &reasoning_chunk("gpt-4", "r0")),
            chunk_entry(20 * MS, &reasoning_chunk("gpt-4", "r1")),
            chunk_entry(100 * MS, &content_chunk("gpt-4", "c0")),
            chunk_entry(110 * MS, &content_chunk("gpt-4", "c1")),
        ];
        let rec = record(start, 0, 110 * MS, 200, responses);

        let timing = extract_timing(&rec);
        assert_eq!(timing.osl, 2, "only content chunks, reasoning excluded");
        assert_eq!(timing.ttft_ms, Some(100.0), "TTFT anchors on first content");
        assert_eq!(timing.itl_ms, Some(10.0));
    }

    #[test]
    fn empty_and_content_free_records() {
        let empty = record(0, 0, 50 * MS, 200, vec![]);
        let t = extract_timing(&empty);
        assert_eq!(t.osl, 0);
        assert_eq!(t.ttft_ms, None);
        assert_eq!(t.itl_ms, None);
        assert_eq!(t.model, None);
        assert_eq!(t.latency_ms, 50.0);

        let no_content = record(
            0,
            0,
            50 * MS,
            200,
            vec![
                chunk_entry(10 * MS, &reasoning_chunk("gpt-4", "r")),
                chunk_entry(20 * MS, &usage_chunk("gpt-4")),
                response_entry(20 * MS, "[DONE]"),
            ],
        );
        let t = extract_timing(&no_content);
        assert_eq!(t.osl, 0, "reasoning/usage/[DONE] never count as content");
        assert_eq!(t.ttft_ms, None);
        assert_eq!(t.itl_ms, None);
    }

    #[test]
    fn is_content_chunk_predicate() {
        assert!(is_content_chunk(&content_chunk("m", "x")));
        assert!(is_content_chunk(&messages_text_chunk("x")));
        assert!(!is_content_chunk(&reasoning_chunk("m", "x")));
        assert!(!is_content_chunk(&usage_chunk("m")));
        assert!(!is_content_chunk(&json!({"choices": [{"index": 0}]})));
        assert!(!is_content_chunk(&json!({})));
    }

    #[test]
    fn data_chunks_skips_done_and_nondata() {
        let rec = json!({
            "responses": [
                {"perf_ns": 10 * MS, "packets": [{"name": "data", "value": content_chunk("m", "a").to_string()}]},
                {"perf_ns": 20 * MS, "packets": [{"name": "event", "value": "ping"}]},
                {"perf_ns": 30 * MS, "packets": [{"name": "data", "value": "[DONE]"}]},
            ],
        });
        let chunks = data_chunks(&rec);
        assert_eq!(
            chunks.len(),
            1,
            "only the parseable JSON data packet survives"
        );
        assert_eq!(chunks[0].0, 10 * MS);
    }
}
