// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native TraceLab recorded-agent trace conversion.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader, Cursor};
use std::time::{Duration, Instant};

use chrono::{DateTime, NaiveDateTime};
use flate2::read::MultiGzDecoder;
#[cfg(test)]
use serde_json::json;
use serde_json::{Map, Value};

use crate::dataset::huggingface::load_raw_rows;
use crate::dataset::{DatasetSource, LoadConfig};
use crate::graph::recorded_trace::weka_timestamps::{
    JOIN_EPSILON_SECONDS, WekaNestedTimestampBasis,
};
use crate::graph::recorded_trace::{RecordedTraceError, RecordedTraceInputConfig};
use aiperf_core::fsio::compression::FrameEncoding;
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::model::graph::input::GraphInputBundle;

use crate::graph::weka_trace::WekaLoaderOptions;
use crate::graph::weka_trace::compile_weka_trace_input_from_traces;
use crate::graph::weka_trace::weka::schema::{WekaEntry, WekaLeaf, WekaSubagent, WekaTrace};

/// Recognize the distinctive TraceLab first-record keys without parsing a replay.
#[must_use]
pub fn can_detect(value: &Value) -> bool {
    value.as_object().is_some_and(|object| {
        [
            "session_id",
            "round_index",
            "input_tokens_total",
            "prefix_tokens",
            "newly_append_tokens",
            "timing_events",
        ]
        .iter()
        .all(|key| object.contains_key(*key))
    })
}

/// Whether a record's first `timing_events` entry carries a non-null
/// `timestamp`: the oracle `record_has_timestamp` arm that promotes a TraceLab
/// run to a recorded fixed schedule.
///
/// Presence alone decides, exactly as the oracle's `is not None` test does;
/// this probe does not validate the timestamp's type or parseability. A non-null
/// value is a promotion witness, not a guarantee of usable round timing. An
/// absent, empty or non-array `timing_events`, or a first entry that is not an
/// object, supplies no promotion witness.
#[must_use]
pub fn first_timing_event_has_timestamp(record: &Map<String, Value>) -> bool {
    record
        .get("timing_events")
        .and_then(Value::as_array)
        .and_then(|events| events.first())
        .and_then(Value::as_object)
        .and_then(|event| event.get("timestamp"))
        .is_some_and(|value| !value.is_null())
}

#[cfg(test)]
mod detection_tests {
    use super::*;

    #[test]
    fn first_timing_event_timestamp_presence_is_the_promotion_probe() {
        let probe =
            |row: Value| first_timing_event_has_timestamp(row.as_object().expect("object fixture"));
        assert!(probe(json!({"timing_events": [
            {"event_type": "user_message", "timestamp": "2026-08-25T00:00:00Z"}
        ]})));
        // Presence, not parseability: a numeric stamp still counts.
        assert!(probe(json!({"timing_events": [{"timestamp": 12.5}]})));
        // Only the first event is consulted.
        assert!(!probe(json!({"timing_events": [
            {"event_type": "user_message"},
            {"event_type": "text", "timestamp": "2026-08-25T00:00:00Z"}
        ]})));
        assert!(!probe(json!({"timing_events": [{"timestamp": null}]})));
        assert!(!probe(json!({"timing_events": []})));
        assert!(!probe(json!({"timing_events": null})));
        assert!(!probe(json!({"timing_events": ["2026-08-25T00:00:00Z"]})));
        assert!(!probe(json!({"timestamp": 1.0})));
    }

    #[test]
    fn graph_autodetection_tracelab_requires_all_keys_without_value_validation() {
        let row = json!({"session_id":null, "round_index":null, "input_tokens_total":null, "prefix_tokens":null, "newly_append_tokens":null, "timing_events":null});
        assert!(can_detect(&row));
        for key in row.as_object().unwrap().keys() {
            let mut missing = row.clone();
            missing.as_object_mut().unwrap().remove(key);
            assert!(!can_detect(&missing), "{key}");
        }
        assert!(!can_detect(&Value::Null));
        assert!(!can_detect(&json!([])));
    }
}

const DEFAULT_BLOCK_SIZE: usize = 64;

/// The pinned oracle's `Environment.DATASET.TRACELAB_SUBAGENT_JOIN`
/// (`environment.py`), consumed at
/// `tracelab_trace.py`.
///
/// @env type: bool (Python/Pydantic spellings, case-insensitive, no whitespace)
/// @env default: const
/// @env description: TraceLab subagent join switch. When true (default) the loader recovers subagent parent/child links by timing containment and nests each recovered child as a subagent entry inside its parent trace; false emits every recorded session as an independent flat trace, the shape the corpus literally records. Process-environment only, matching Python AIPerf, which keeps this knob out of the authored config; an authored `options.subagent_join` on the dataset wins over this variable. An unparseable or non-Unicode value fails the dataset build with an error naming the variable. The read is exact-case: the uppercase name only, unlike Python AIPerf's case-insensitive pydantic-settings binding.
const TRACELAB_SUBAGENT_JOIN_ENV: &str = "AIPERF_DATASET_TRACELAB_SUBAGENT_JOIN";
const DEFAULT_TRACELAB_SUBAGENT_JOIN: bool = true;
/// The pinned oracle's `Environment.DATASET.TRACELAB_CODEX_SUBAGENT_JOIN`
/// (`environment.py`), consumed at `tracelab_trace.py`.
///
/// @env type: bool (Python/Pydantic spellings, case-insensitive, no whitespace)
/// @env default: const
/// @env description: TraceLab Codex subagent-join switch. When true (default) the join also runs over codex sessions, which expose only a coarse session-level spawn/wait window; false keeps only the precise blocking-tool-call (Claude) join. The parent switch disables both. Process-environment only; an authored `options.codex_subagent_join` wins over this variable. An unparseable or non-Unicode value fails the dataset build with an error naming the variable. The read is exact-case: the uppercase name only, unlike Python AIPerf's case-insensitive pydantic-settings binding.
const TRACELAB_CODEX_SUBAGENT_JOIN_ENV: &str = "AIPERF_DATASET_TRACELAB_CODEX_SUBAGENT_JOIN";
const DEFAULT_TRACELAB_CODEX_SUBAGENT_JOIN: bool = true;
/// The pinned oracle's `Environment.DATASET.TRACELAB_MIN_SPAWN_MS`
/// (`environment.py`), consumed at `tracelab_trace.py`.
///
/// @env type: u64 milliseconds (Pydantic integer-string grammar)
/// @env default: const
/// @env description: Minimum wall latency, in milliseconds, for a spawning tool call to count as a subagent round-trip in the TraceLab join. Short calls are overwhelmingly no-op or error returns, and admitting them widens the containment window enough to capture unrelated concurrent sessions. Applies to the Claude blocking-call join only; the codex coarse window is not latency-gated. Process-environment only; an authored `options.min_spawn_ms` wins over this variable. Accepts Python AIPerf's integer-string spellings (see `aiperf_core::env::parse_oracle_int`); a malformed, negative, out-of-range, or non-Unicode value fails the dataset build with an error naming the variable. The read is exact-case: the uppercase name only, unlike Python AIPerf's case-insensitive pydantic-settings binding.
const TRACELAB_MIN_SPAWN_MS_ENV: &str = "AIPERF_DATASET_TRACELAB_MIN_SPAWN_MS";
const DEFAULT_TRACELAB_MIN_SPAWN_MS: u64 = 10_000;

#[derive(Clone, Copy)]
struct TraceLabOptions {
    suppress_preparation_timing: bool,
    block_size: usize,
    is_subagent_join_enabled: bool,
    is_codex_join_enabled: bool,
    min_spawn_ms: u64,
    /// The one shared WEKA loader option this boundary admits; forwarded to
    /// the shared compiler's strict loader-option decode after conversion.
    use_think_time_only: bool,
}

impl Default for TraceLabOptions {
    fn default() -> Self {
        Self {
            suppress_preparation_timing: false,
            block_size: DEFAULT_BLOCK_SIZE,
            is_subagent_join_enabled: DEFAULT_TRACELAB_SUBAGENT_JOIN,
            is_codex_join_enabled: DEFAULT_TRACELAB_CODEX_SUBAGENT_JOIN,
            min_spawn_ms: DEFAULT_TRACELAB_MIN_SPAWN_MS,
            use_think_time_only: false,
        }
    }
}

impl TraceLabOptions {
    fn parse(values: &Map<String, Value>) -> Result<Self, RecordedTraceError> {
        let mut options = Self::default();
        for (name, value) in values {
            match name.as_str() {
                "block_size" => {
                    options.block_size = value
                        .as_u64()
                        .and_then(|value| usize::try_from(value).ok())
                        .filter(|value| *value > 0)
                        .ok_or_else(|| {
                            RecordedTraceError(
                                "TraceLab block_size must be a positive integer".into(),
                            )
                        })?;
                }
                "subagent_join" => {
                    options.is_subagent_join_enabled = value.as_bool().ok_or_else(|| {
                        RecordedTraceError("TraceLab subagent_join must be boolean".into())
                    })?;
                }
                "codex_subagent_join" => {
                    options.is_codex_join_enabled = value.as_bool().ok_or_else(|| {
                        RecordedTraceError("TraceLab codex_subagent_join must be boolean".into())
                    })?;
                }
                "min_spawn_ms" => {
                    options.min_spawn_ms = value.as_u64().ok_or_else(|| {
                        RecordedTraceError(
                            "TraceLab min_spawn_ms must be a non-negative integer".into(),
                        )
                    })?;
                }
                "use_think_time_only" => {
                    options.use_think_time_only = value.as_bool().ok_or_else(|| {
                        RecordedTraceError("TraceLab use_think_time_only must be boolean".into())
                    })?;
                }
                other => {
                    return Err(RecordedTraceError(format!(
                        "tracelab graph input does not support loader option {other:?}"
                    )));
                }
            }
        }
        Ok(options)
    }

    /// Resolve the three subagent-join controls from the authored `options`
    /// bag first and the pinned oracle's process-environment switches second.
    ///
    /// The oracle exposes these only as `AIPERF_DATASET_TRACELAB_*` settings
    /// (`environment.py`), so a user migrating a Python run keeps
    /// the same variable names. An authored option is the explicit per-run
    /// choice and wins over the ambient variable; the oracle has no authored
    /// counterpart, so no oracle-reachable input changes meaning.
    fn resolve(values: &Map<String, Value>) -> Result<Self, RecordedTraceError> {
        Self::resolve_with(values, aiperf_core::env::read_raw)
    }

    /// [`Self::resolve`] with an injectable environment read, so the switch
    /// parsing and precedence are testable without mutating the process
    /// environment.
    fn resolve_with(
        values: &Map<String, Value>,
        read: impl Fn(&'static str) -> Result<Option<String>, aiperf_core::env::EnvError>,
    ) -> Result<Self, RecordedTraceError> {
        let mut options = Self::parse(values)?;
        if !values.contains_key("subagent_join") {
            options.is_subagent_join_enabled = env_switch_bool(&read, TRACELAB_SUBAGENT_JOIN_ENV)?
                .unwrap_or(options.is_subagent_join_enabled);
        }
        if !values.contains_key("codex_subagent_join") {
            options.is_codex_join_enabled =
                env_switch_bool(&read, TRACELAB_CODEX_SUBAGENT_JOIN_ENV)?
                    .unwrap_or(options.is_codex_join_enabled);
        }
        if !values.contains_key("min_spawn_ms") {
            options.min_spawn_ms = env_switch_min_spawn_ms(&read)?.unwrap_or(options.min_spawn_ms);
        }
        Ok(options)
    }
}

/// Read one boolean environment switch with the oracle's Pydantic spelling
/// grammar. An unparseable or non-Unicode value fails closed naming the
/// variable, matching the oracle's settings-validation error.
fn env_switch_bool(
    read: &impl Fn(&'static str) -> Result<Option<String>, aiperf_core::env::EnvError>,
    var: &'static str,
) -> Result<Option<bool>, RecordedTraceError> {
    let Some(raw) = read(var).map_err(|error| RecordedTraceError(error.to_string()))? else {
        return Ok(None);
    };
    aiperf_core::env::parse_python_bool(var, &raw, aiperf_core::env::BoolValueRedaction::Expose)
        .map(Some)
        .map_err(|error| RecordedTraceError(error.to_string()))
}

/// Read the minimum spawning-call latency switch. The oracle field is a
/// non-negative integer (`environment.py`) parsed with Pydantic's
/// integer-string grammar; a negative, non-integer, or non-Unicode value fails
/// closed naming the variable.
fn env_switch_min_spawn_ms(
    read: &impl Fn(&'static str) -> Result<Option<String>, aiperf_core::env::EnvError>,
) -> Result<Option<u64>, RecordedTraceError> {
    let Some(raw) =
        read(TRACELAB_MIN_SPAWN_MS_ENV).map_err(|error| RecordedTraceError(error.to_string()))?
    else {
        return Ok(None);
    };
    aiperf_core::env::parse_oracle_int(&raw).map(Some).ok_or_else(|| {
        RecordedTraceError(format!(
            "{TRACELAB_MIN_SPAWN_MS_ENV} must be a non-negative integer number of milliseconds, \
             got {raw:?}"
        ))
    })
}

#[derive(Clone)]
struct Session {
    id: String,
    rows: Vec<Value>,
}

struct TimedRound<'a> {
    submitted: f64,
    api_time: Option<f64>,
    row: &'a Value,
}

#[derive(Clone)]
struct Spawn {
    parent_id: String,
    child_id: String,
    start: f64,
    end: f64,
    /// Wire-only: the subagent marker's `duration_ms`, which the compiler's
    /// typed subagent does not keep.
    #[cfg_attr(not(test), allow(dead_code))]
    duration_ms: u64,
}

struct HashIdMinter {
    next: i64,
}

impl HashIdMinter {
    fn new() -> Self {
        Self { next: 1 }
    }

    /// Append `count` fresh ids to `out` without staging them through a
    /// temporary vector.
    fn extend_into(&mut self, out: &mut Vec<i64>, count: usize) -> Result<(), RecordedTraceError> {
        let count = i64::try_from(count).map_err(|_| {
            RecordedTraceError("TraceLab hash-id count exceeds the signed identifier space".into())
        })?;
        let first = self.next;
        let end = first
            .checked_add(count)
            .ok_or_else(|| RecordedTraceError("TraceLab hash-id namespace is exhausted".into()))?;
        self.next = end;
        out.extend(first..end);
        Ok(())
    }
}

/// Parse, convert, select, and lower one TraceLab corpus through native WEKA graph.
///
/// Typed conversion validates the **whole** corpus before the cap, so a corpus
/// whose converted ids collide fails here even when the colliding trace is one
/// the cap would have dropped. The document path, which stops decoding at the
/// cap, would have accepted the same corpus. The stricter outcome is intended:
/// the cap selects traces, it does not license publishing two traces under one
/// identity.
pub async fn compile_tracelab_trace_input(
    mut config: RecordedTraceInputConfig,
    tokenizer: &dyn TextTokenizer,
) -> Result<GraphInputBundle, RecordedTraceError> {
    config.validate()?;
    // TraceLab conversion emits root-trace absolute child timestamps and rejects
    // pre-marker children itself; pin the absolute basis so the WEKA nested
    // normalization below is a validated no-op regardless of any authored value
    // (the config layer already rejects an authored basis outside Weka scope).
    config.weka_nested_timestamp_basis = Some(WekaNestedTimestampBasis::Absolute);
    let mut options = TraceLabOptions::resolve(&config.load.options)?;
    options.suppress_preparation_timing = config.suppress_preparation_timing;
    // These switches decide the trace shape and are read per process, so a
    // distributed run can resolve different values in different worker groups.
    // Log the resolved values so a run whose groups disagree is at least
    // attributable from the logs.
    tracing::info!(
        subagent_join = options.is_subagent_join_enabled,
        codex_subagent_join = options.is_codex_join_enabled,
        min_spawn_ms = options.min_spawn_ms,
        "TraceLab dataset compiled with resolved subagent-join switches"
    );
    // TraceLab-owned loader options end at the conversion; an authored
    // `use_think_time_only` is the shared WEKA compiler's option. Build the
    // forwarded set and decode it here, before the corpus is read, so an
    // invalid shared option fails without paying for acquisition.
    config.load.options.clear();
    if options.use_think_time_only {
        config
            .load
            .options
            .insert("use_think_time_only".into(), Value::Bool(true));
    }
    let weka_options = WekaLoaderOptions::parse(&config)?;
    let rows = load_rows(&mut config.load).await?;
    let traces = convert_rows(rows, options)?;
    let trace_order = traces
        .iter()
        .enumerate()
        .map(|(index, trace)| (trace.id.clone(), index))
        .collect::<HashMap<_, _>>();
    let traces = traces
        .into_iter()
        .map(ConvertedTrace::into_weka_trace)
        .collect::<Result<Vec<_>, _>>()?;
    let mut bundle = compile_weka_trace_input_from_traces(
        config,
        tokenizer,
        traces,
        "TraceLab source",
        weka_options,
    )
    .await?;
    bundle.programs.sort_by_key(|program| {
        trace_order
            .get(&program.profiling.trace.id)
            .copied()
            .unwrap_or(usize::MAX)
    });
    bundle.metadata.format = "tracelab".into();
    Ok(bundle)
}

async fn load_rows(config: &mut LoadConfig) -> Result<Vec<Value>, RecordedTraceError> {
    // Take an in-memory corpus instead of borrowing it: the typed lowering runs
    // after this returns, so a `config.load.source` that still owned the raw
    // `Value` tree would hold the whole corpus alongside the typed one and
    // double peak memory for `Inline`/`Bytes`/`InlineObject` sources. The
    // placeholder is never read — the caller only uses `config.load.options`
    // and the caps after acquisition.
    match std::mem::replace(&mut config.source, DatasetSource::Inline(Value::Null)) {
        DatasetSource::Inline(Value::Array(values)) => Ok(values),
        DatasetSource::Inline(value) => Ok(vec![value]),
        DatasetSource::Bytes(bytes) if FrameEncoding::is_gzip(&bytes) => parse_json_lines(
            BufReader::new(MultiGzDecoder::new(Cursor::new(bytes))),
            "in-memory TraceLab gzip",
        ),
        DatasetSource::Bytes(bytes) | DatasetSource::InlineObject(bytes) => parse_json_lines(
            BufReader::new(Cursor::new(bytes)),
            "in-memory TraceLab JSONL",
        ),
        DatasetSource::Path(path) => {
            if path.is_dir() {
                return Err(RecordedTraceError(format!(
                    "TraceLab source {} must be a JSONL file, not a directory",
                    path.display()
                )));
            }
            let file = File::open(&path).map_err(|error| {
                RecordedTraceError(format!(
                    "Cannot read TraceLab file {}: {error}",
                    path.display()
                ))
            })?;
            let label = path.display().to_string();
            if path
                .extension()
                .and_then(|value| value.to_str())
                .is_some_and(|value| value.eq_ignore_ascii_case("gz"))
            {
                parse_json_lines(BufReader::new(MultiGzDecoder::new(file)), &label)
            } else {
                parse_json_lines(BufReader::new(file), &label)
            }
        }
        other => {
            config.source = other;
            load_raw_rows(config)
                .await
                .map(|rows| rows.into_iter().map(|row| row.value).collect())
                .map_err(Into::into)
        }
    }
}

fn parse_json_lines(
    mut reader: impl BufRead,
    label: &str,
) -> Result<Vec<Value>, RecordedTraceError> {
    let mut rows = Vec::new();
    let mut bytes = Vec::new();
    let mut line_number = 0_usize;
    loop {
        bytes.clear();
        let read = reader.read_until(b'\n', &mut bytes).map_err(|error| {
            RecordedTraceError(format!("Cannot read TraceLab file {label}: {error}"))
        })?;
        if read == 0 {
            break;
        }
        line_number += 1;
        let line = std::str::from_utf8(&bytes).map_err(|error| {
            RecordedTraceError(format!("Cannot read TraceLab file {label}: {error}"))
        })?;
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let row = serde_json::from_str(line).map_err(|error| {
            RecordedTraceError(format!(
                "Invalid JSON in TraceLab file {label} at line {line_number}: {error}"
            ))
        })?;
        rows.push(row);
    }
    Ok(rows)
}

/// Diagnostic-only sub-phase accumulator for the TraceLab conversion.
///
/// `AIPERF_WEKA_TIMING` already attributes the shared WEKA phases, but the
/// TraceLab-owned conversion runs entirely before them, so a slow TraceLab load
/// cannot be attributed to a step. This sums each labelled sub-phase across
/// every session and reports one total per label on the same presence-only
/// switch. Disabled it costs one branch per mark and changes nothing.
struct Diag {
    enabled: bool,
    spans: Vec<(&'static str, Duration)>,
}

impl Diag {
    fn new(suppress_preparation_timing: bool) -> Self {
        Self {
            enabled: !suppress_preparation_timing
                && crate::graph::weka_trace::weka_timing_requested(),
            spans: Vec::new(),
        }
    }

    /// Start a sub-phase only when the diagnostic is enabled.
    ///
    /// Reading the wall clock unconditionally would make every TraceLab
    /// conversion touch host time even with `AIPERF_WEKA_TIMING` unset or
    /// hosted preparation suppressing timing, which a virtual-clock run must
    /// never do.
    fn start(&self) -> Option<Instant> {
        self.enabled.then(Instant::now)
    }

    fn mark(&mut self, label: &'static str, started: Option<Instant>) {
        let Some(started) = started.filter(|_| self.enabled) else {
            return;
        };
        let elapsed = started.elapsed();
        match self.spans.iter_mut().find(|(name, _)| *name == label) {
            Some((_, total)) => *total += elapsed,
            None => self.spans.push((label, elapsed)),
        }
    }

    fn report(&self) {
        for (label, total) in &self.spans {
            tracing::debug!(
                phase = label,
                elapsed = ?total,
                "tracelab conversion sub-phase total"
            );
        }
    }
}

fn convert_rows(
    rows: Vec<Value>,
    options: TraceLabOptions,
) -> Result<Vec<ConvertedTrace>, RecordedTraceError> {
    let mut diag = Diag::new(options.suppress_preparation_timing);
    let started = diag.start();
    let sessions = group_sessions(rows);
    diag.mark("group_sessions", started);
    if sessions.is_empty() {
        return Err(RecordedTraceError(
            "TraceLab source contains no sessions".into(),
        ));
    }
    let started = diag.start();
    let links = if options.is_subagent_join_enabled {
        build_join_index(&sessions, options, &mut diag)?
    } else {
        HashMap::new()
    };
    diag.mark("build_join_index", started);
    let session_ids = sessions
        .iter()
        .map(|session| session.id.as_str())
        .collect::<HashSet<_>>();
    let mut children = HashMap::<String, Vec<Spawn>>::new();
    for session in &sessions {
        let Some(spawn) = links.get(&session.id) else {
            continue;
        };
        if session_ids.contains(spawn.parent_id.as_str()) && !links.contains_key(&spawn.parent_id) {
            children
                .entry(spawn.parent_id.clone())
                .or_default()
                .push(spawn.clone());
        }
    }
    let nested = children
        .values()
        .flatten()
        .map(|spawn| spawn.child_id.as_str())
        .collect::<HashSet<_>>();
    let rows_by_id = sessions
        .iter()
        .map(|session| (session.id.as_str(), session.rows.as_slice()))
        .collect::<HashMap<_, _>>();
    let mut placed = HashSet::new();
    let mut traces = Vec::new();
    let mut trace_ids = HashSet::new();
    for session in &sessions {
        if nested.contains(session.id.as_str()) {
            continue;
        }
        let child_rows = children
            .get(&session.id)
            .into_iter()
            .flatten()
            .filter_map(|spawn| {
                rows_by_id
                    .get(spawn.child_id.as_str())
                    .map(|rows| (spawn, *rows))
            })
            .collect::<Vec<_>>();
        if let Some(trace) = build_trace(
            session,
            &child_rows,
            options.block_size,
            &mut placed,
            &mut diag,
        )
        .map_err(|error| session_conversion_error(&session.id, error))?
        {
            insert_trace(trace, &mut trace_ids, &mut traces)?;
        }
    }
    for session in &sessions {
        if nested.contains(session.id.as_str())
            && !placed.contains(session.id.as_str())
            && let Some(trace) =
                build_trace(session, &[], options.block_size, &mut placed, &mut diag)
                    .map_err(|error| session_conversion_error(&session.id, error))?
        {
            insert_trace(trace, &mut trace_ids, &mut traces)?;
        }
    }
    if traces.is_empty() {
        return Err(RecordedTraceError(
            "TraceLab source contains no dated sessions".into(),
        ));
    }
    diag.report();
    Ok(traces)
}

/// [`convert_rows`] rendered back to the WEKA wire the pinned oracle emits.
///
/// Only the oracle parity golden and the conversion unit tests read the wire;
/// the production path lowers the typed traces directly.
#[cfg(test)]
fn convert_rows_wire(
    rows: Vec<Value>,
    options: TraceLabOptions,
) -> Result<Vec<Value>, RecordedTraceError> {
    Ok(convert_rows(rows, options)?
        .iter()
        .map(ConvertedTrace::to_wire)
        .collect())
}

fn session_conversion_error(session_id: &str, error: RecordedTraceError) -> RecordedTraceError {
    RecordedTraceError(format!(
        "converting TraceLab session {session_id:?}: {error}"
    ))
}

fn insert_trace(
    trace: ConvertedTrace,
    ids: &mut HashSet<String>,
    traces: &mut Vec<ConvertedTrace>,
) -> Result<(), RecordedTraceError> {
    if !ids.insert(trace.id.clone()) {
        return Err(RecordedTraceError(format!(
            "TraceLab source contains duplicate converted trace id {:?}",
            trace.id
        )));
    }
    traces.push(trace);
    Ok(())
}

fn group_sessions(rows: Vec<Value>) -> Vec<Session> {
    let mut sessions = Vec::<Session>::new();
    let mut positions = HashMap::<String, usize>::new();
    for row in rows {
        // Borrow the id for the position lookup: a row that lands in an
        // already-open session needs no allocation at all, and only the first
        // row of a session owns the id string.
        let Some(id) = row
            .get("session_id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
        else {
            continue;
        };
        let position = match positions.get(id).copied() {
            Some(position) => position,
            None => {
                let position = sessions.len();
                positions.insert(id.to_owned(), position);
                sessions.push(Session {
                    id: id.to_owned(),
                    rows: Vec::new(),
                });
                position
            }
        };
        sessions[position].rows.push(row);
    }
    sessions
}

fn parse_timestamp(value: &str) -> Result<f64, RecordedTraceError> {
    if let Ok(timestamp) = DateTime::parse_from_rfc3339(value) {
        return Ok(timestamp.timestamp_micros() as f64 / 1_000_000.0);
    }
    let naive = NaiveDateTime::parse_from_str(value, "%Y-%m-%dT%H:%M:%S%.f").map_err(|error| {
        RecordedTraceError(format!("invalid TraceLab timestamp {value:?}: {error}"))
    })?;
    Ok(naive.and_utc().timestamp_micros() as f64 / 1_000_000.0)
}

/// Fold one round's input and output timestamps in a single pass. The round
/// only needs the latest input, the earliest output, and the latest output, so
/// materializing two `Vec<f64>` per row just to reduce them is pure churn.
fn round_timing(row: &Value) -> Result<Option<(f64, Option<f64>)>, RecordedTraceError> {
    let events = row
        .get("timing_events")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or_default();
    let mut submitted: Option<f64> = None;
    let mut earliest_output: Option<f64> = None;
    let mut last_output: Option<f64> = None;
    for event in events {
        let kind = event.get("event_type").and_then(Value::as_str);
        let is_input = matches!(kind, Some("user_message" | "tool_result"));
        let is_output = matches!(kind, Some("text" | "reasoning" | "tool_call"));
        if !is_input && !is_output {
            continue;
        }
        let Some(stamp) = event.get("timestamp").and_then(Value::as_str) else {
            continue;
        };
        let stamp = parse_timestamp(stamp)?;
        if is_input {
            submitted = Some(submitted.map_or(stamp, |current| current.max(stamp)));
        } else {
            earliest_output = Some(earliest_output.map_or(stamp, |current| current.min(stamp)));
            last_output = Some(last_output.map_or(stamp, |current| current.max(stamp)));
        }
    }
    let Some(submitted) = submitted.or(earliest_output) else {
        return Ok(None);
    };
    let api_time = last_output.map(|last| (last - submitted).max(0.0));
    Ok(Some((submitted, api_time)))
}

fn ordered_rounds(rows: &[Value]) -> Result<Vec<TimedRound<'_>>, RecordedTraceError> {
    let mut timed = Vec::new();
    for row in rows {
        if let Some((submitted, api_time)) = round_timing(row)? {
            timed.push(TimedRound {
                submitted,
                api_time,
                row,
            });
        }
    }
    timed.sort_by(|left, right| {
        left.submitted.total_cmp(&right.submitted).then_with(|| {
            left.row
                .get("round_index")
                .and_then(Value::as_i64)
                .unwrap_or(0)
                .cmp(
                    &right
                        .row
                        .get("round_index")
                        .and_then(Value::as_i64)
                        .unwrap_or(0),
                )
        })
    });
    Ok(timed)
}

/// Fold one session's recorded timestamps into its `(earliest, latest)` span.
/// The span is a running min/max, so the previous shape collected every stamp
/// of every row into one `Vec<f64>` per session only to reduce it.
fn session_span(rows: &[Value]) -> Result<Option<(f64, f64)>, RecordedTraceError> {
    let mut span: Option<(f64, f64)> = None;
    let mut observe = |stamp: f64| {
        span = Some(match span {
            Some((earliest, latest)) => (earliest.min(stamp), latest.max(stamp)),
            None => (stamp, stamp),
        });
    };
    for row in rows {
        if let Some(events) = row.get("timing_events").and_then(Value::as_array) {
            for event in events {
                if let Some(stamp) = event.get("timestamp").and_then(Value::as_str) {
                    observe(parse_timestamp(stamp)?);
                }
            }
        }
        if let Some(tools) = row.get("tools").and_then(Value::as_array) {
            for tool in tools {
                for stamp in [tool.get("emitted_at"), tool.get("result_at")]
                    .into_iter()
                    .flatten()
                {
                    if let Some(stamp) = stamp.as_str() {
                        observe(parse_timestamp(stamp)?);
                    }
                }
            }
        }
    }
    Ok(span)
}

fn identity(session: &Session) -> (Option<&str>, Option<&str>) {
    let first = session.rows.first();
    (
        first
            .and_then(|row| row.get("user"))
            .and_then(Value::as_str),
        first
            .and_then(|row| row.get("project"))
            .and_then(Value::as_str),
    )
}

fn build_join_index(
    sessions: &[Session],
    options: TraceLabOptions,
    diag: &mut Diag,
) -> Result<HashMap<String, Spawn>, RecordedTraceError> {
    let started = diag.start();
    let mut spans = HashMap::<&str, (f64, f64)>::new();
    for session in sessions {
        if let Some(span) = session_span(&session.rows).map_err(|error| {
            RecordedTraceError(format!(
                "converting TraceLab session {:?}: {error}",
                session.id
            ))
        })? {
            spans.insert(&session.id, span);
        }
    }
    diag.mark("join.session_span", started);
    let started = diag.start();
    let mut windows = Vec::<(f64, f64, &str, u64)>::new();
    for session in sessions {
        let is_codex = session
            .rows
            .first()
            .and_then(|row| row.get("provider"))
            .and_then(Value::as_str)
            == Some("codex");
        if is_codex {
            if !options.is_codex_join_enabled {
                continue;
            }
            let mut spawns = Vec::new();
            let mut waits = Vec::new();
            for tool in session
                .rows
                .iter()
                .filter_map(|row| row.get("tools").and_then(Value::as_array))
                .flatten()
            {
                match tool.get("tool_name").and_then(Value::as_str) {
                    Some("spawn_agent") => {
                        if let Some(value) = tool.get("emitted_at").and_then(Value::as_str) {
                            spawns.push(
                                parse_timestamp(value).map_err(|error| {
                                    session_conversion_error(&session.id, error)
                                })?,
                            );
                        }
                    }
                    Some("wait_agent") => {
                        if let Some(value) = tool.get("result_at").and_then(Value::as_str) {
                            waits.push(
                                parse_timestamp(value).map_err(|error| {
                                    session_conversion_error(&session.id, error)
                                })?,
                            );
                        }
                    }
                    _ => {}
                }
            }
            if let Some((start, end)) = spawns
                .into_iter()
                .reduce(f64::min)
                .zip(waits.into_iter().reduce(f64::max))
                .filter(|(start, end)| end > start)
            {
                windows.push((start, end, &session.id, ((end - start) * 1000.0) as u64));
            }
            continue;
        }
        for tool in session
            .rows
            .iter()
            .filter_map(|row| row.get("tools").and_then(Value::as_array))
            .flatten()
        {
            if !matches!(
                tool.get("tool_name").and_then(Value::as_str),
                Some("Agent" | "Task")
            ) {
                continue;
            }
            let Some(duration_ms) = tool.get("tool_wall_latency_ms").and_then(Value::as_u64) else {
                continue;
            };
            if duration_ms < options.min_spawn_ms {
                continue;
            }
            let Some(start) = tool.get("emitted_at").and_then(Value::as_str) else {
                continue;
            };
            let Some(end) = tool.get("result_at").and_then(Value::as_str) else {
                continue;
            };
            windows.push((
                parse_timestamp(start)
                    .map_err(|error| session_conversion_error(&session.id, error))?,
                parse_timestamp(end)
                    .map_err(|error| session_conversion_error(&session.id, error))?,
                &session.id,
                duration_ms,
            ));
        }
    }
    let sessions_by_id = sessions
        .iter()
        .map(|session| (session.id.as_str(), session))
        .collect::<HashMap<_, _>>();
    diag.mark("join.windows", started);
    let started = diag.start();
    let mut links = HashMap::new();
    for child in sessions {
        let Some((child_start, child_end)) = spans.get(child.id.as_str()).copied() else {
            continue;
        };
        let mut candidates = windows
            .iter()
            .filter(|(start, end, parent_id, _)| {
                *parent_id != child.id
                    && child_start >= *start
                    && child_end <= *end
                    && sessions_by_id
                        .get(*parent_id)
                        .is_some_and(|parent| identity(parent) == identity(child))
            })
            .collect::<Vec<_>>();
        candidates.sort_by(|left, right| {
            (left.1 - left.0)
                .total_cmp(&(right.1 - right.0))
                .then_with(|| left.0.total_cmp(&right.0))
                .then_with(|| left.2.cmp(right.2))
        });
        if let Some((start, end, parent_id, duration_ms)) = candidates.first() {
            links.insert(
                child.id.clone(),
                Spawn {
                    parent_id: (*parent_id).to_string(),
                    child_id: child.id.clone(),
                    start: *start,
                    end: *end,
                    duration_ms: *duration_ms,
                },
            );
        }
    }
    diag.mark("join.match", started);
    Ok(links)
}

/// TraceLab applies Python's `int(row.get(key) or 0)`, rather than the
/// Pydantic integer grammar used by the typed dataset rows. In particular,
/// JSON floats truncate toward zero while float-looking strings are invalid.
fn token_count(row: &Value, key: &str) -> Result<i128, RecordedTraceError> {
    let value = row.get(key).unwrap_or(&Value::Null);
    if !aiperf_core::cpython_compat::repr::value_is_truthy(value) {
        return Ok(0);
    }
    let result = match value {
        Value::Number(number) => {
            if let Some(value) = number.as_i64() {
                Ok(i128::from(value))
            } else if let Some(value) = number.as_u64() {
                Ok(i128::from(value))
            } else {
                number
                    .as_f64()
                    .ok_or_else(|| "number is not representable as a double".to_string())
                    .and_then(|value| {
                        if !value.is_finite()
                            || !(i128::MIN as f64..i128::MAX as f64).contains(&value)
                        {
                            return Err(
                                "number exceeds the native integer staging range".to_string()
                            );
                        }
                        Ok(value.trunc() as i128)
                    })
            }
        }
        Value::Bool(value) => Ok(i128::from(*value)),
        Value::String(text) => python_int_string(text),
        _ => Err("value has no Python int() conversion".to_string()),
    };
    result.map_err(|error| {
        RecordedTraceError(format!(
            "TraceLab {key} must be accepted by Python int(): {error}"
        ))
    })
}

/// Return the value of a Unicode 15.x decimal digit, matching the pinned
/// CPython 3.13 oracle's Unicode 15.1 repertoire (identical to 15.0 here).
/// Each decimal block is ten contiguous code points in digit order; storing
/// the zero code point keeps the table compact.
fn python_decimal_digit(character: char) -> Option<u32> {
    const ZERO_CODE_POINTS: &[u32] = &[
        0x30, 0x660, 0x6F0, 0x7C0, 0x966, 0x9E6, 0xA66, 0xAE6, 0xB66, 0xBE6, 0xC66, 0xCE6, 0xD66,
        0xDE6, 0xE50, 0xED0, 0xF20, 0x1040, 0x1090, 0x17E0, 0x1810, 0x1946, 0x19D0, 0x1A80, 0x1A90,
        0x1B50, 0x1BB0, 0x1C40, 0x1C50, 0xA620, 0xA8D0, 0xA900, 0xA9D0, 0xA9F0, 0xAA50, 0xABF0,
        0xFF10, 0x104A0, 0x10D30, 0x11066, 0x110F0, 0x11136, 0x111D0, 0x112F0, 0x11450, 0x114D0,
        0x11650, 0x116C0, 0x11730, 0x118E0, 0x11950, 0x11C50, 0x11D50, 0x11DA0, 0x11F50, 0x16A60,
        0x16AC0, 0x16B50, 0x1D7CE, 0x1D7D8, 0x1D7E2, 0x1D7EC, 0x1D7F6, 0x1E140, 0x1E2F0, 0x1E4F0,
        0x1E950, 0x1FBF0,
    ];
    let code_point = u32::from(character);
    let index = ZERO_CODE_POINTS.partition_point(|start| *start <= code_point);
    let zero = *ZERO_CODE_POINTS.get(index.checked_sub(1)?)?;
    let value = code_point - zero;
    (value < 10).then_some(value)
}

/// Python `int()`'s base-10 string grammar: surrounding Unicode White_Space,
/// a sign, and single underscores between digits are accepted; decimal points
/// and exponent notation are not. Unlike `str.strip()`, `int()` does not treat
/// U+001C..U+001F as whitespace.
fn python_int_string(raw: &str) -> Result<i128, String> {
    let raw = raw.trim();
    let (negative, digits) = match raw.strip_prefix('-') {
        Some(digits) => (true, digits),
        None => (false, raw.strip_prefix('+').unwrap_or(raw)),
    };
    let mut magnitude = 0_u128;
    let mut previous_was_digit = false;
    for character in digits.chars() {
        if character == '_' {
            if !previous_was_digit {
                return Err("invalid underscore in integer string".to_string());
            }
            previous_was_digit = false;
            continue;
        }
        let Some(digit) = python_decimal_digit(character) else {
            return Err("invalid decimal integer string".to_string());
        };
        magnitude = magnitude
            .checked_mul(10)
            .and_then(|value| value.checked_add(u128::from(digit)))
            .ok_or_else(|| "integer string exceeds the native staging range".to_string())?;
        previous_was_digit = true;
    }
    if !previous_was_digit {
        return Err("invalid decimal integer string".to_string());
    }
    if negative {
        if magnitude == i128::MAX as u128 + 1 {
            return Ok(i128::MIN);
        }
        i128::try_from(magnitude)
            .map(|value| -value)
            .map_err(|_| "integer string exceeds the native staging range".to_string())
    } else {
        i128::try_from(magnitude)
            .map_err(|_| "integer string exceeds the native staging range".to_string())
    }
}

fn hash_chains(
    rounds: &[TimedRound<'_>],
    block_size: usize,
    minter: &mut HashIdMinter,
) -> Result<Vec<Vec<i64>>, RecordedTraceError> {
    // Each round's chain is the reused prefix of the previous chain plus the
    // round's new blocks, so the previous chain already holds that prefix: copy
    // it straight out of `chains` instead of cloning the chain twice per round
    // (once to build the next chain and once to keep it for the round after).
    let mut chains: Vec<Vec<i64>> = Vec::with_capacity(rounds.len());
    let mut previous: Option<usize> = None;
    for round in rounds {
        let total = token_count(round.row, "input_tokens_total")?.max(0);
        let prefix = token_count(round.row, "prefix_tokens")?.max(0).min(total);
        let total = usize::try_from(total).map_err(|_| {
            RecordedTraceError(
                "TraceLab input_tokens_total exceeds the platform integer range".into(),
            )
        })?;
        let prefix = usize::try_from(prefix).map_err(|_| {
            RecordedTraceError("TraceLab prefix_tokens exceeds the platform integer range".into())
        })?;
        let blocks = total / block_size;
        let reused = previous.map_or(0, |index| {
            (prefix / block_size).min(chains[index].len()).min(blocks)
        });
        let mut current = Vec::with_capacity(blocks);
        if let Some(index) = previous {
            current.extend_from_slice(&chains[index][..reused]);
        }
        minter.extend_into(&mut current, blocks - reused)?;
        previous = Some(chains.len());
        chains.push(current);
    }
    Ok(chains)
}

/// One converted TraceLab trace, in the shape the WEKA compiler consumes.
///
/// The typed form carries the fields the compiler's `WekaLeaf` keeps and renders
/// the wire only for the oracle parity golden.
struct ConvertedTrace {
    id: String,
    block_size: usize,
    requests: Vec<ConvertedEntry>,
    /// First-seen model order, which the oracle wire records and the compiler's
    /// typed trace does not; kept so the parity golden can render it.
    #[cfg_attr(not(test), allow(dead_code))]
    models: Vec<String>,
}

enum ConvertedEntry {
    Leaf(ConvertedLeaf),
    Subagent(ConvertedSubagent),
}

struct ConvertedLeaf {
    t: f64,
    model: String,
    input: u64,
    output: u64,
    hashes: Vec<i64>,
    api_time: Option<f64>,
    think_time: Option<f64>,
    /// Wire-only: see [`ConvertedTrace`].
    #[cfg(test)]
    input_type: &'static str,
    /// Wire-only: see [`ConvertedTrace`].
    #[cfg(test)]
    stop: &'static str,
}

struct ConvertedSubagent {
    t: f64,
    agent_id: String,
    status: &'static str,
    requests: Vec<ConvertedEntry>,
    /// Wire-only: see [`ConvertedTrace`].
    #[cfg(test)]
    subagent_type: String,
    /// Wire-only: see [`ConvertedTrace`].
    #[cfg(test)]
    duration_ms: u64,
    /// Wire-only: see [`ConvertedTrace`].
    #[cfg(test)]
    total_tokens: u64,
    /// Wire-only: see [`ConvertedTrace`].
    #[cfg(test)]
    tool_use_count: usize,
    /// First-seen model order; see [`ConvertedTrace`].
    models: Vec<String>,
}

impl ConvertedTrace {
    /// Lower one converted trace into the compiler's typed trace.
    ///
    /// Every check the shared schema applied to the converted wire that this
    /// conversion can still violate is repeated here: a scope id is non-empty
    /// and colon-free, and no subagent id repeats or collides with the trace id.
    fn into_weka_trace(self) -> Result<WekaTrace, RecordedTraceError> {
        let mut scopes = HashSet::new();
        scopes.insert(self.id.clone());
        let requests = self
            .requests
            .into_iter()
            .map(|entry| entry.into_weka(&mut scopes))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(WekaTrace {
            id: self.id,
            block_size: self.block_size,
            global_hash_scope: false,
            requests,
        })
    }

    /// Render the converted trace back to the WEKA wire the oracle emits.
    #[cfg(test)]
    fn to_wire(&self) -> Value {
        let mut rounds = 0_usize;
        let mut subagents = 0_usize;
        let mut input_tokens = 0_u64;
        let mut output_tokens = 0_u64;
        for entry in &self.requests {
            match entry {
                ConvertedEntry::Leaf(leaf) => {
                    rounds += 1;
                    input_tokens += leaf.input;
                    output_tokens += leaf.output;
                }
                ConvertedEntry::Subagent(_) => subagents += 1,
            }
        }
        json!({
            "id": self.id,
            "models": self.models,
            "block_size": self.block_size,
            "hash_id_scope": "local",
            "tool_tokens": 0,
            "system_tokens": 0,
            "requests": self.requests.iter().map(ConvertedEntry::to_wire).collect::<Vec<_>>(),
            "totals": {
                "rounds": rounds,
                "subagents": subagents,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "source": "tracelab"
            }
        })
    }
}

impl ConvertedEntry {
    fn into_weka(self, scopes: &mut HashSet<String>) -> Result<WekaEntry, RecordedTraceError> {
        match self {
            Self::Leaf(leaf) => Ok(WekaEntry::Leaf(WekaLeaf {
                start_seconds: leaf.t,
                model: leaf.model,
                input_tokens: usize::try_from(leaf.input).map_err(|_| {
                    RecordedTraceError(
                        "TraceLab request input tokens exceed the platform integer range".into(),
                    )
                })?,
                output_tokens: usize::try_from(leaf.output).map_err(|_| {
                    RecordedTraceError(
                        "TraceLab request output tokens exceed the platform integer range".into(),
                    )
                })?,
                hashes: leaf.hashes.into_iter().map(i128::from).collect(),
                duration_seconds: leaf.api_time.unwrap_or(0.0),
                streaming: false,
                ttft_seconds: None,
                think_time_seconds: leaf.think_time,
            })),
            Self::Subagent(subagent) => {
                if subagent.agent_id.is_empty() || subagent.agent_id.contains(':') {
                    return Err(RecordedTraceError(format!(
                        "TraceLab subagent id {:?} must be non-empty and cannot contain ':'",
                        subagent.agent_id
                    )));
                }
                if !scopes.insert(subagent.agent_id.clone()) {
                    return Err(RecordedTraceError(format!(
                        "TraceLab subagent id {:?} is duplicated or collides with the trace id",
                        subagent.agent_id
                    )));
                }
                let requests = subagent
                    .requests
                    .into_iter()
                    .map(|entry| entry.into_weka(scopes))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(WekaEntry::Subagent(WekaSubagent {
                    t: subagent.t,
                    agent_id: subagent.agent_id,
                    status: subagent.status.to_string(),
                    requests,
                }))
            }
        }
    }

    /// Render one converted request back to the WEKA wire the oracle emits.
    #[cfg(test)]
    fn to_wire(&self) -> Value {
        match self {
            Self::Leaf(leaf) => json!({
                "t": leaf.t,
                "type": "n",
                "model": leaf.model,
                "in": leaf.input,
                "out": leaf.output,
                "hash_ids": leaf.hashes,
                "input_types": [leaf.input_type],
                "output_types": ["text"],
                "stop": leaf.stop,
                "api_time": leaf.api_time,
                "think_time": leaf.think_time,
            }),
            Self::Subagent(subagent) => json!({
                "t": subagent.t,
                "type": "subagent",
                "agent_id": subagent.agent_id,
                "subagent_type": subagent.subagent_type,
                "duration_ms": subagent.duration_ms,
                "total_tokens": subagent.total_tokens,
                "tool_use_count": subagent.tool_use_count,
                "status": subagent.status,
                "requests": subagent.requests.iter().map(ConvertedEntry::to_wire).collect::<Vec<_>>(),
                "models": subagent.models,
                "tool_tokens": 0,
                "system_tokens": 0,
            }),
        }
    }
}

fn build_requests(
    rounds: &[TimedRound<'_>],
    hashes: Vec<Vec<i64>>,
    base: f64,
) -> Result<(Vec<ConvertedLeaf>, Vec<String>), RecordedTraceError> {
    let mut requests = Vec::new();
    let mut models = Vec::<String>::new();
    let mut previous_end: Option<f64> = None;
    for (round, hash_ids) in rounds.iter().zip(hashes) {
        let model = round
            .row
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string();
        if !models.contains(&model) {
            models.push(model.clone());
        }
        let timestamp = round.submitted - base;
        let think_time = previous_end.map(|end| (timestamp - end).max(0.0));
        let output = token_count(round.row, "output_tokens")?
            .saturating_add(token_count(round.row, "reasoning_output_tokens")?)
            .max(1);
        let output = u64::try_from(output).map_err(|_| {
            RecordedTraceError("TraceLab output tokens exceed the u64 integer range".into())
        })?;
        let input =
            u64::try_from(token_count(round.row, "input_tokens_total")?.max(1)).map_err(|_| {
                RecordedTraceError("TraceLab input tokens exceed the u64 integer range".into())
            })?;
        requests.push(ConvertedLeaf {
            t: rounded(timestamp),
            model,
            input,
            output,
            hashes: hash_ids,
            api_time: round.api_time.map(rounded),
            think_time: think_time.map(rounded),
            // The compiler's typed leaf keeps neither the type lists nor the
            // stop reason; only the oracle parity golden compares them.
            #[cfg(test)]
            input_type: if round
                .row
                .get("first_input_event_type")
                .and_then(Value::as_str)
                == Some("tool_result")
            {
                "tool_result"
            } else {
                "text"
            },
            #[cfg(test)]
            stop: if round
                .row
                .get("timing_events")
                .and_then(Value::as_array)
                .is_some_and(|events| {
                    events.iter().any(|event| {
                        event.get("event_type").and_then(Value::as_str) == Some("tool_call")
                    })
                }) {
                "tool_use"
            } else {
                "end_turn"
            },
        });
        previous_end = Some(timestamp + round.api_time.unwrap_or(0.0));
    }
    Ok((requests, models))
}

fn build_trace(
    session: &Session,
    children: &[(&Spawn, &[Value])],
    block_size: usize,
    placed: &mut HashSet<String>,
    diag: &mut Diag,
) -> Result<Option<ConvertedTrace>, RecordedTraceError> {
    let started = diag.start();
    let rounds = ordered_rounds(&session.rows)?;
    diag.mark("trace.ordered_rounds", started);
    let Some(first) = rounds.first() else {
        return Ok(None);
    };
    let base = first.submitted;
    let mut minter = HashIdMinter::new();
    let started = diag.start();
    let hashes = hash_chains(&rounds, block_size, &mut minter)?;
    diag.mark("trace.hash_chains", started);
    let started = diag.start();
    let (requests, mut models) = build_requests(&rounds, hashes, base)?;
    diag.mark("trace.build_requests", started);
    let started = diag.start();
    let mut pending = HashMap::<usize, Vec<ConvertedSubagent>>::new();
    let mut subagents = 0_usize;
    for (spawn, child_rows) in children {
        let child_rounds = ordered_rounds(child_rows)?;
        let Some(child_first) = child_rounds.first() else {
            continue;
        };
        let child_hashes = hash_chains(&child_rounds, block_size, &mut minter)?;
        let (mut inner, child_models) = build_requests(&child_rounds, child_hashes, base)?;
        let marker_time = spawn.start - base;
        // TraceLab conversion authors root-absolute nested timestamps. The
        // containment join should make a materially pre-marker child
        // impossible; surface a broken join instead of silently rewriting the
        // recorded time (upstream `_tracelab_convert.build_subagent_entry`).
        // Sub-microsecond jitter still snaps to the exact marker time.
        for request in &mut inner {
            let time = request.t;
            if time + JOIN_EPSILON_SECONDS < marker_time {
                return Err(RecordedTraceError(format!(
                    "TraceLab child {:?} request timestamp {time:?} precedes its spawn marker {marker_time:?}",
                    spawn.child_id,
                )));
            }
            if time < marker_time {
                request.t = marker_time;
            }
        }
        inner[0].think_time = None;
        let child_end = child_rounds
            .iter()
            .map(|round| round.submitted + round.api_time.unwrap_or(0.0))
            .reduce(f64::max)
            .unwrap_or(child_first.submitted);
        #[cfg(test)]
        let total_tokens = inner
            .iter()
            .map(|request| request.input + request.output)
            .sum::<u64>();
        let marker = ConvertedSubagent {
            t: rounded(marker_time),
            agent_id: safe_id(&spawn.child_id),
            status: if child_end <= spawn.end {
                "completed"
            } else {
                "incomplete"
            },
            requests: inner.into_iter().map(ConvertedEntry::Leaf).collect(),
            #[cfg(test)]
            subagent_type: child_models
                .first()
                .cloned()
                .unwrap_or_else(|| "unknown".to_string()),
            #[cfg(test)]
            duration_ms: spawn.duration_ms,
            #[cfg(test)]
            total_tokens,
            #[cfg(test)]
            tool_use_count: child_rows
                .iter()
                .filter_map(|row| row.get("tools").and_then(Value::as_array))
                .map(Vec::len)
                .sum::<usize>(),
            models: child_models,
        };
        let anchor = requests
            .iter()
            .enumerate()
            .rev()
            .find_map(|(index, request)| (request.t <= marker_time).then_some(index));
        let Some(anchor) = anchor else {
            continue;
        };
        for model in &marker.models {
            if !models.iter().any(|known| known == model) {
                models.push(model.clone());
            }
        }
        pending.entry(anchor).or_default().push(marker);
        placed.insert(spawn.child_id.clone());
        subagents += 1;
    }
    let mut entries: Vec<ConvertedEntry> = Vec::with_capacity(requests.len() + subagents);
    if pending.is_empty() {
        entries.extend(requests.into_iter().map(ConvertedEntry::Leaf));
    } else {
        for (index, request) in requests.into_iter().enumerate() {
            entries.push(ConvertedEntry::Leaf(request));
            if let Some(mut markers) = pending.remove(&index) {
                markers.sort_by(|left, right| left.t.total_cmp(&right.t));
                entries.extend(markers.into_iter().map(ConvertedEntry::Subagent));
            }
        }
    }
    diag.mark("trace.assemble", started);
    Ok(Some(ConvertedTrace {
        id: safe_id(&session.id),
        block_size,
        requests: entries,
        models,
    }))
}

fn safe_id(value: &str) -> String {
    let mut output = String::new();
    let mut previous_was_unsafe = false;
    for character in value.chars() {
        let is_safe = character.is_ascii_alphanumeric() || matches!(character, '.' | '_' | '-');
        if is_safe {
            previous_was_unsafe = false;
            output.push(character);
        } else if !previous_was_unsafe {
            previous_was_unsafe = true;
            output.push('_');
        }
        if output.len() >= 150 {
            break;
        }
    }
    while output.len() > 150 {
        output.pop();
    }
    output
}

fn rounded(value: f64) -> f64 {
    (value * 1_000_000.0).round() / 1_000_000.0
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use flate2::Compression;
    use flate2::write::GzEncoder;
    use serde_json::{Value, json};

    use crate::dataset::{DatasetSource, LoadConfig};
    use crate::graph::recorded_trace::{PromptCorpus, RecordedTraceInputConfig};
    use aiperf_core::tokenizers::TiktokenTokenizer;

    use super::*;

    /// A disabled diagnostic must not capture an instant. An unconditional
    /// `Instant::now()` here would touch host time on every TraceLab
    /// conversion, including virtual-clock runs.
    #[test]
    fn a_disabled_diag_reads_no_wall_clock() {
        let mut diag = Diag {
            enabled: false,
            spans: Vec::new(),
        };
        assert!(diag.start().is_none());
        diag.mark("disabled", None);
        assert!(diag.spans.is_empty());
    }

    fn event(kind: &str, second: u32) -> Value {
        json!({
            "event_type": kind,
            "timestamp": format!("2026-05-31T12:00:{second:02}Z")
        })
    }

    #[test]
    fn hosted_conversion_never_starts_diagnostic_marks() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::hosted_conversion_never_starts_diagnostic_marks"
            ),
            &[("AIPERF_WEKA_TIMING", Some("1"))],
        ) {
            return;
        }
        assert!(crate::graph::weka_trace::weka_timing_requested());
        let mut hosted = Diag::new(true);
        assert!(hosted.start().is_none());
        hosted.mark("hosted", hosted.start());
        assert!(hosted.spans.is_empty());
        assert!(Diag::new(false).start().is_some());
    }

    fn row(session: &str, round: u32, submitted: u32, input: u64, prefix: u64) -> Value {
        json!({
            "provider": "claude",
            "project": "project-a",
            "user": "user-a",
            "session_id": session,
            "round_index": round,
            "model": if round == 1 { "model-b" } else { "model-a" },
            "input_tokens_total": input,
            "prefix_tokens": prefix,
            "newly_append_tokens": input.saturating_sub(prefix),
            "output_tokens": 10,
            "reasoning_output_tokens": if round == 1 { 5 } else { 0 },
            "first_input_event_type": if round == 1 { "tool_result" } else { "user_message" },
            "timing_events": [event(if round == 1 { "tool_result" } else { "user_message" }, submitted), event(if round == 1 { "tool_call" } else { "text" }, submitted + 1)],
            "tools": []
        })
    }

    fn tool(name: &str, emitted: u32, result: u32) -> Value {
        json!({
            "tool_name": name,
            "emitted_at": format!("2026-05-31T12:00:{emitted:02}Z"),
            "result_at": format!("2026-05-31T12:00:{result:02}Z"),
            "tool_wall_latency_ms": (result - emitted) * 1000
        })
    }

    fn config(
        source: DatasetSource,
        options: serde_json::Map<String, Value>,
    ) -> RecordedTraceInputConfig {
        let mut load = LoadConfig::new(source);
        load.options = options;
        RecordedTraceInputConfig {
            load,
            root_limit: None,
            max_context_length: None,
            max_osl: None,
            idle_gap_cap_seconds: None,
            prompt_corpus: PromptCorpus::Coding,
            content_root_seed: 7,
            window_size: None,
            suppress_preparation_timing: false,
            weka_nested_timestamp_basis: None,
        }
    }

    #[test]
    fn conversion_preserves_timing_counts_models_and_compacting_hash_chains() {
        let rows = vec![
            row("claude:s", 2, 20, 128, 64),
            row("claude:s", 0, 0, 256, 0),
            row("claude:s", 1, 10, 384, 256),
        ];
        let converted = convert_rows_wire(rows, TraceLabOptions::default()).unwrap();
        let trace = &converted[0];
        assert_eq!(trace["id"], "claude_s");
        assert_eq!(trace["models"], json!(["model-a", "model-b"]));
        assert_eq!(trace["block_size"], 64);
        let requests = trace["requests"].as_array().unwrap();
        assert_eq!(
            requests
                .iter()
                .map(|r| r["t"].as_f64().unwrap())
                .collect::<Vec<_>>(),
            vec![0.0, 10.0, 20.0]
        );
        assert_eq!(requests[0]["hash_ids"], json!([1, 2, 3, 4]));
        assert_eq!(requests[1]["hash_ids"], json!([1, 2, 3, 4, 5, 6]));
        assert_eq!(requests[2]["hash_ids"], json!([1, 7]));
        assert_eq!(requests[1]["out"], 15);
        assert_eq!(requests[1]["input_types"], json!(["tool_result"]));
        assert_eq!(requests[1]["stop"], "tool_use");
        assert_eq!(requests[1]["think_time"], 9.0);
        assert_eq!(requests[1]["api_time"], 1.0);
        assert_eq!(safe_id("claude:/unsafe id"), "claude_unsafe_id");
        assert_eq!(safe_id(&"a".repeat(151)).len(), 150);

        let output_only = json!({
            "timing_events": [event("text", 4)]
        });
        let (_, api_time) = round_timing(&output_only).unwrap().unwrap();
        assert_eq!(api_time, Some(0.0));

        let wider_blocks = TraceLabOptions {
            block_size: 128,
            ..TraceLabOptions::default()
        };
        let converted =
            convert_rows_wire(vec![row("claude:wide", 0, 0, 256, 0)], wider_blocks).unwrap();
        assert_eq!(converted[0]["requests"][0]["hash_ids"], json!([1, 2]));
    }

    #[test]
    fn conversion_matches_python_int_token_coercion_and_refusals() {
        let mut numeric = row("claude:numeric", 0, 0, 0, 0);
        for (key, value) in [
            ("input_tokens_total", "256"),
            ("prefix_tokens", "64"),
            ("output_tokens", "10"),
            ("reasoning_output_tokens", "5"),
        ] {
            numeric[key] = json!(value);
        }
        let converted = convert_rows_wire(vec![numeric], TraceLabOptions::default())
            .expect("numeric strings coerce like the oracle");
        assert_eq!(converted[0]["requests"][0]["in"], 256);
        assert_eq!(converted[0]["requests"][0]["out"], 15);
        assert_eq!(converted[0]["requests"][0]["hash_ids"], json!([1, 2, 3, 4]));

        let mut fractional = row("claude:fractional", 0, 0, 0, 0);
        fractional["input_tokens_total"] = json!(128.9);
        fractional["prefix_tokens"] = json!(64.9);
        fractional["output_tokens"] = json!(8.9);
        fractional["reasoning_output_tokens"] = json!(1.9);
        let converted = convert_rows_wire(vec![fractional], TraceLabOptions::default())
            .expect("JSON numbers truncate toward zero like Python int()");
        assert_eq!(converted[0]["requests"][0]["in"], 128);
        assert_eq!(converted[0]["requests"][0]["out"], 9);
        assert_eq!(converted[0]["requests"][0]["hash_ids"], json!([1, 2]));

        let mut negative = row("claude:negative", 0, 0, 0, 0);
        negative["input_tokens_total"] = json!(-128);
        negative["prefix_tokens"] = json!(-64);
        negative["output_tokens"] = json!(-8);
        negative["reasoning_output_tokens"] = json!(-2);
        let converted = convert_rows_wire(vec![negative], TraceLabOptions::default())
            .expect("negative integers reach the oracle's per-field clamps");
        assert_eq!(converted[0]["requests"][0]["in"], 1);
        assert_eq!(converted[0]["requests"][0]["out"], 1);
        assert_eq!(converted[0]["requests"][0]["hash_ids"], json!([]));

        for key in [
            "input_tokens_total",
            "prefix_tokens",
            "output_tokens",
            "reasoning_output_tokens",
        ] {
            for invalid_value in [json!("not-a-number"), json!("256.0"), json!("128.9")] {
                let mut invalid = row("claude:invalid", 0, 0, 256, 0);
                invalid[key] = invalid_value;
                let error = convert_rows_wire(vec![invalid], TraceLabOptions::default())
                    .expect_err("Python int() rejects non-integer strings");
                assert!(error.to_string().contains(key), "{key}: {error}");
            }
        }

        for falsey in [
            json!(null),
            json!(false),
            json!(0),
            json!(0.0),
            json!(""),
            json!([]),
            json!({}),
        ] {
            let row = json!({"count": falsey});
            assert_eq!(token_count(&row, "count").unwrap(), 0, "{row}");
        }
        for (value, expected) in [
            (json!(128.9), 128),
            (json!(-128.9), -128),
            (json!("1_024"), 1_024),
            (json!("-7"), -7),
            (json!("１２８"), 128),
            (json!("\u{7c1}\u{7c2}"), 12),
            (json!("\u{b}12\u{c}"), 12),
            (json!("\u{a0}12\u{3000}"), 12),
            (json!("\u{85}12"), 12),
            (json!(true), 1),
        ] {
            let row = json!({"count": value});
            assert_eq!(token_count(&row, "count").unwrap(), expected, "{row}");
        }
        for unicode_16_only in [
            "\u{116d0}",
            "\u{116da}",
            "\u{11bf0}",
            "\u{16130}",
            "\u{16d70}",
        ] {
            let row = json!({"count": unicode_16_only});
            assert!(
                token_count(&row, "count").is_err(),
                "CPython 3.13 Unicode 15.1 rejects {unicode_16_only:?}"
            );
        }
        for invalid in [
            "\u{1c}12\u{1f}",
            "\u{1f}12",
            " \t\n",
            "\u{3000}",
            "1__0",
            "_10",
            "10_",
            "+_10",
        ] {
            let row = json!({"count": invalid});
            assert!(
                token_count(&row, "count").is_err(),
                "Python int() rejects {invalid:?}"
            );
        }
    }

    #[test]
    fn conversion_recovers_claude_and_codex_children_and_keeps_grandchildren() {
        let mut parent = vec![
            row("claude:root", 0, 0, 128, 0),
            row("claude:root", 1, 4, 128, 64),
        ];
        parent[1]["tools"] = json!([tool("Agent", 5, 50), tool("Task", 8, 30)]);
        let child = vec![
            row("claude:child", 0, 10, 128, 0),
            row("claude:child", 1, 20, 192, 128),
        ];
        let mut mid = row("claude:mid", 0, 11, 128, 0);
        mid["tools"] = json!([tool("Agent", 12, 25)]);
        let leaf = row("claude:leaf", 0, 15, 128, 0);
        let mut codex_parent = vec![
            row("codex:root", 0, 0, 128, 0),
            row("codex:root", 1, 55, 128, 64),
        ];
        codex_parent[0]["provider"] = json!("codex");
        codex_parent[1]["provider"] = json!("codex");
        codex_parent[0]["project"] = json!("project-codex");
        codex_parent[1]["project"] = json!("project-codex");
        codex_parent[0]["tools"] =
            json!([{"tool_name":"spawn_agent","emitted_at":"2026-05-31T12:00:05Z"}]);
        codex_parent[1]["tools"] =
            json!([{"tool_name":"wait_agent","result_at":"2026-05-31T12:00:50Z"}]);
        let mut codex_child = row("codex:child", 0, 20, 128, 0);
        codex_child["provider"] = json!("codex");
        codex_child["project"] = json!("project-codex");

        let rows: Vec<Value> = parent
            .into_iter()
            .chain(child)
            .chain([mid, leaf])
            .chain(codex_parent)
            .chain([codex_child])
            .collect();
        let without_join = TraceLabOptions {
            is_subagent_join_enabled: false,
            ..TraceLabOptions::default()
        };
        let standalone = convert_rows_wire(rows.clone(), without_join).unwrap();
        assert!(standalone.iter().any(|trace| trace["id"] == "claude_child"));
        assert!(standalone.iter().all(|trace| {
            trace["requests"]
                .as_array()
                .is_some_and(|requests| requests.iter().all(|entry| entry["type"] != "subagent"))
        }));

        let without_codex = TraceLabOptions {
            is_codex_join_enabled: false,
            ..TraceLabOptions::default()
        };
        let claude_only = convert_rows_wire(rows.clone(), without_codex).unwrap();
        assert!(claude_only.iter().any(|trace| trace["id"] == "codex_child"));
        assert!(
            !claude_only
                .iter()
                .any(|trace| trace["id"] == "claude_child")
        );

        let converted = convert_rows_wire(rows, TraceLabOptions::default()).unwrap();
        let ids = converted
            .iter()
            .map(|trace| trace["id"].as_str().unwrap())
            .collect::<Vec<_>>();
        assert!(ids.contains(&"claude_root"));
        assert!(ids.contains(&"claude_leaf"));
        assert!(ids.contains(&"codex_root"));
        assert!(!ids.contains(&"claude_child"));
        assert!(!ids.contains(&"codex_child"));
        let root = converted
            .iter()
            .find(|trace| trace["id"] == "claude_root")
            .unwrap();
        let nested = root["requests"]
            .as_array()
            .unwrap()
            .iter()
            .find(|entry| entry["type"] == "subagent")
            .unwrap();
        assert_eq!(nested["agent_id"], "claude_child");
        assert_eq!(nested["duration_ms"], 22_000);
        let codex = converted
            .iter()
            .find(|trace| trace["id"] == "codex_root")
            .unwrap();
        assert!(
            codex["requests"]
                .as_array()
                .unwrap()
                .iter()
                .any(|entry| entry["agent_id"] == "codex_child")
        );
    }

    /// The oracle's three subagent-join switches are process-environment
    /// settings (`environment.py`). They supply the defaults for
    /// the authored `options` bag, which wins when it names the key.
    #[test]
    fn env_switches_supply_join_defaults_and_authored_options_win() {
        let env = |name: &'static str| -> Result<Option<String>, aiperf_core::env::EnvError> {
            Ok(match name {
                TRACELAB_SUBAGENT_JOIN_ENV => Some("false".to_owned()),
                TRACELAB_CODEX_SUBAGENT_JOIN_ENV => Some("0".to_owned()),
                TRACELAB_MIN_SPAWN_MS_ENV => Some(" 25000 ".to_owned()),
                _ => None,
            })
        };
        let resolved =
            TraceLabOptions::resolve_with(&serde_json::Map::new(), env).expect("switches parse");
        assert!(!resolved.is_subagent_join_enabled);
        assert!(!resolved.is_codex_join_enabled);
        assert_eq!(resolved.min_spawn_ms, 25_000);

        let authored = json!({
            "subagent_join": true,
            "codex_subagent_join": true,
            "min_spawn_ms": 0,
        });
        let resolved = TraceLabOptions::resolve_with(
            authored.as_object().expect("authored options object"),
            env,
        )
        .expect("authored options parse");
        assert!(resolved.is_subagent_join_enabled);
        assert!(resolved.is_codex_join_enabled);
        assert_eq!(resolved.min_spawn_ms, 0);

        // Unset switches keep the oracle's defaults.
        let resolved = TraceLabOptions::resolve_with(&serde_json::Map::new(), |_| Ok(None))
            .expect("defaults resolve");
        assert!(resolved.is_subagent_join_enabled);
        assert!(resolved.is_codex_join_enabled);
        assert_eq!(resolved.min_spawn_ms, DEFAULT_TRACELAB_MIN_SPAWN_MS);

        // The oracle's integer grammar accepts single internal underscores
        // and an all-zero fractional suffix.
        for raw in ["10_000", " 10_000 ", "10000.0"] {
            let resolved = TraceLabOptions::resolve_with(&serde_json::Map::new(), |name| {
                Ok((name == TRACELAB_MIN_SPAWN_MS_ENV).then(|| raw.to_owned()))
            })
            .expect("an oracle-reachable integer spelling parses");
            assert_eq!(resolved.min_spawn_ms, 10_000, "{raw:?}");
        }
    }

    #[test]
    fn env_switch_invalid_values_fail_closed_naming_the_variable() {
        for (var, raw) in [
            (TRACELAB_SUBAGENT_JOIN_ENV, "maybe"),
            (TRACELAB_CODEX_SUBAGENT_JOIN_ENV, " true"),
            (TRACELAB_MIN_SPAWN_MS_ENV, "-1"),
            (TRACELAB_MIN_SPAWN_MS_ENV, "10.5"),
        ] {
            // `Option::expect` keeps this free of a `Debug` bound on the Ok
            // type: TraceLabOptions deliberately derives only Clone/Copy.
            let error = TraceLabOptions::resolve_with(&serde_json::Map::new(), |name| {
                Ok((name == var).then(|| raw.to_owned()))
            })
            .err()
            .expect("an invalid switch value must fail closed");
            assert!(
                error.to_string().contains(var),
                "{var}={raw:?} must name the variable: {error}"
            );
        }
        let error = TraceLabOptions::resolve_with(&serde_json::Map::new(), |_| {
            Err(aiperf_core::env::EnvError::new(
                TRACELAB_SUBAGENT_JOIN_ENV,
                "non-Unicode value",
            ))
        })
        .err()
        .expect("a non-Unicode switch must fail closed");
        assert!(error.to_string().contains(TRACELAB_SUBAGENT_JOIN_ENV));
    }

    /// The resolved switch reaches the conversion: the same corpus that nests
    /// children by default emits flat traces when the environment disables the
    /// join.
    #[test]
    fn env_subagent_join_switch_changes_the_converted_trace_shape() {
        let mut parent = vec![row("claude:root", 0, 0, 128, 0)];
        parent[0]["tools"] = json!([tool("Agent", 5, 50)]);
        let child = row("claude:child", 0, 10, 128, 0);
        let rows = parent.into_iter().chain([child]).collect::<Vec<_>>();

        let joined = convert_rows_wire(
            rows.clone(),
            TraceLabOptions::resolve_with(&serde_json::Map::new(), |_| Ok(None))
                .expect("defaults resolve"),
        )
        .expect("join conversion");
        assert!(!joined.iter().any(|trace| trace["id"] == "claude_child"));
        assert!(joined.iter().any(|trace| {
            trace["requests"]
                .as_array()
                .is_some_and(|requests| requests.iter().any(|entry| entry["type"] == "subagent"))
        }));

        let flat = convert_rows_wire(
            rows,
            TraceLabOptions::resolve_with(&serde_json::Map::new(), |name| {
                Ok((name == TRACELAB_SUBAGENT_JOIN_ENV).then(|| "false".to_owned()))
            })
            .expect("flat switch resolves"),
        )
        .expect("flat conversion");
        assert!(flat.iter().any(|trace| trace["id"] == "claude_child"));
        assert!(flat.iter().all(|trace| {
            trace["requests"]
                .as_array()
                .is_some_and(|requests| requests.iter().all(|entry| entry["type"] != "subagent"))
        }));
    }

    #[test]
    fn pre_marker_child_is_rejected_instead_of_rewritten() {
        let session = Session {
            id: "claude:root".to_owned(),
            rows: vec![row("claude:root", 0, 0, 128, 0)],
        };
        let child_rows = vec![row("claude:child", 0, 0, 128, 0)];
        let base = ordered_rounds(&session.rows).unwrap()[0].submitted;
        // The containment join cannot author this input; drive build_trace
        // directly so a future non-containment join fails loudly instead of
        // silently rewriting the recorded time.
        let spawn = Spawn {
            parent_id: "claude:root".to_owned(),
            child_id: "claude:child".to_owned(),
            start: base + 100.0,
            end: base + 150.0,
            duration_ms: 50_000,
        };
        let mut placed = HashSet::new();
        let error = match build_trace(
            &session,
            &[(&spawn, &child_rows)],
            64,
            &mut placed,
            &mut Diag::new(false),
        ) {
            Ok(_) => panic!("materially pre-marker child must fail"),
            Err(error) => error,
        };
        assert_eq!(
            error.to_string(),
            "TraceLab child \"claude:child\" request timestamp 0.0 precedes its spawn marker 100.0"
        );
    }

    #[test]
    fn sub_microsecond_pre_marker_jitter_clamps_to_the_exact_marker_time() {
        let session = Session {
            id: "claude:root".to_owned(),
            rows: vec![row("claude:root", 0, 0, 128, 0)],
        };
        let child_rows = vec![row("claude:child", 0, 0, 128, 0)];
        let base = ordered_rounds(&session.rows).unwrap()[0].submitted;
        let spawn = Spawn {
            parent_id: "claude:root".to_owned(),
            child_id: "claude:child".to_owned(),
            start: base + 5e-7,
            end: base + 50.0,
            duration_ms: 50_000,
        };
        let expected = spawn.start - base;
        assert!(expected > 0.0 && expected < JOIN_EPSILON_SECONDS);
        let mut placed = HashSet::new();
        let trace = build_trace(
            &session,
            &[(&spawn, &child_rows)],
            64,
            &mut placed,
            &mut Diag::new(false),
        )
        .unwrap()
        .unwrap();
        let marker = trace
            .requests
            .iter()
            .find_map(|entry| match entry {
                ConvertedEntry::Subagent(subagent) => Some(subagent),
                ConvertedEntry::Leaf(_) => None,
            })
            .expect("the joined child must be a subagent marker");
        // The child request snaps to the exact unrounded marker time; the
        // rounded form differs, so the assertions below separate the two.
        assert_ne!(rounded(expected), expected);
        let ConvertedEntry::Leaf(child_request) = &marker.requests[0] else {
            panic!("the child's first request must be a leaf");
        };
        assert_eq!(child_request.t, expected);
        assert_eq!(marker.t, rounded(expected));
    }

    /// The boundary admits the shared WEKA think-time flag (forwarded to the
    /// shared compiler) and keeps refusing every other unknown loader option.
    #[test]
    fn tracelab_options_admits_only_the_shared_think_time_flag() {
        let options = TraceLabOptions::parse(&serde_json::Map::from_iter([(
            "use_think_time_only".to_owned(),
            Value::Bool(true),
        )]))
        .expect("the shared WEKA think-time flag is admitted");
        assert!(options.use_think_time_only);
        // `Option::expect` keeps this free of a `Debug` bound on the Ok type:
        // TraceLabOptions deliberately derives only Clone/Copy.
        let error = TraceLabOptions::parse(&serde_json::Map::from_iter([(
            "inter_turn_delay_cap_seconds".to_owned(),
            json!(1.0),
        )]))
        .err()
        .expect("the per-turn cap remains TraceLab-unsupported");
        assert!(
            error.to_string().contains("does not support loader option"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn compiler_reads_plain_and_gzip_and_reports_source_errors() {
        let directory = tempfile::tempdir().unwrap();
        let rows = [
            row("claude:z", 0, 0, 128, 0),
            row("claude:z", 1, 10, 192, 128),
            row("claude:a", 0, 20, 64, 0),
        ];
        let bytes = rows
            .iter()
            .map(|row| serde_json::to_string(row).unwrap() + "\n")
            .collect::<String>();
        let plain = directory.path().join("trace.jsonl");
        std::fs::write(&plain, &bytes).unwrap();
        let gzip = directory.path().join("trace.jsonl.gz");
        let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(bytes.as_bytes()).unwrap();
        std::fs::write(&gzip, encoder.finish().unwrap()).unwrap();

        let plain_bundle = compile_tracelab_trace_input(
            config(DatasetSource::Path(plain), Default::default()),
            &TiktokenTokenizer::builtin(),
        )
        .await
        .unwrap();
        let gzip_bundle = compile_tracelab_trace_input(
            config(DatasetSource::Path(gzip), Default::default()),
            &TiktokenTokenizer::builtin(),
        )
        .await
        .unwrap();
        assert_eq!(plain_bundle.metadata.format, "tracelab");
        assert_eq!(plain_bundle.metadata.root_count, 2);
        assert_eq!(plain_bundle.metadata.node_count, 3);
        assert_eq!(plain_bundle.metadata, gzip_bundle.metadata);
        assert_eq!(
            plain_bundle
                .programs
                .iter()
                .map(|program| program.profiling.trace.id.as_str())
                .collect::<Vec<_>>(),
            ["claude_z", "claude_a"]
        );

        let empty = directory.path().join("empty.jsonl");
        std::fs::write(&empty, "").unwrap();
        let error = match compile_tracelab_trace_input(
            config(DatasetSource::Path(empty), Default::default()),
            &TiktokenTokenizer::builtin(),
        )
        .await
        {
            Ok(_) => panic!("empty TraceLab source must fail"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("no sessions"));

        let bad = directory.path().join("bad.jsonl");
        std::fs::write(&bad, "{}\n{oops\n").unwrap();
        let error = match compile_tracelab_trace_input(
            config(DatasetSource::Path(bad), Default::default()),
            &TiktokenTokenizer::builtin(),
        )
        .await
        {
            Ok(_) => panic!("invalid TraceLab JSON must fail"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("line 2"));

        let non_utf8 = directory.path().join("non-utf8.jsonl");
        std::fs::write(&non_utf8, b"{\"session_id\":\"s\"}\n\xff").unwrap();
        let error = match compile_tracelab_trace_input(
            config(DatasetSource::Path(non_utf8), Default::default()),
            &TiktokenTokenizer::builtin(),
        )
        .await
        {
            Ok(_) => panic!("non-UTF-8 TraceLab source must fail"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("Cannot read TraceLab file"));

        let corrupt_gzip = directory.path().join("corrupt.jsonl.gz");
        std::fs::write(&corrupt_gzip, [0x1f, 0x8b, 0x08, 0x00]).unwrap();
        let error = match compile_tracelab_trace_input(
            config(DatasetSource::Path(corrupt_gzip), Default::default()),
            &TiktokenTokenizer::builtin(),
        )
        .await
        {
            Ok(_) => panic!("corrupt TraceLab gzip must fail"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("Cannot read TraceLab file"));

        let mut zero_block_size = Map::new();
        zero_block_size.insert("block_size".into(), json!(0));
        let error = match compile_tracelab_trace_input(
            config(
                DatasetSource::Inline(row("claude:s", 0, 0, 64, 0)),
                zero_block_size,
            ),
            &TiktokenTokenizer::builtin(),
        )
        .await
        {
            Ok(_) => panic!("zero TraceLab block size must fail"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("positive integer"));
    }

    #[tokio::test]
    async fn all_context_rejected_sessions_report_the_smallest_tracelab_peak() {
        let mut input = config(
            DatasetSource::Inline(Value::Array(vec![
                row("claude:large", 0, 0, 128, 0),
                row("claude:small", 0, 1, 64, 0),
            ])),
            Default::default(),
        );
        input.max_context_length = Some(20);

        let error = match compile_tracelab_trace_input(input, &TiktokenTokenizer::builtin()).await {
            Ok(_) => panic!("all context-rejected TraceLab sessions must fail"),
            Err(error) => error,
        };
        assert!(
            error
                .to_string()
                .contains("No eligible traces in TraceLab source after filter-then-cap"),
            "unexpected error: {error}"
        );
        assert!(
            error.to_string().contains(
                "Smallest trace requires 74 tokens; raise --max-context-length to at least that \
                 (e.g. --max-context-length 74)"
            ),
            "unexpected error: {error}"
        );
    }
    /// The typed conversion validates the **whole** converted corpus before the
    /// cap, so a defect in a trace the cap would have dropped fails the load.
    ///
    /// The witness is a **subagent-scope** collision, not a duplicate trace id.
    /// A duplicate trace id is rejected by `insert_trace` inside `convert_rows`,
    /// which runs over the whole corpus before selection on both the typed and
    /// the document path, so it fails identically on either side and cannot
    /// distinguish them. The scope check lives in `ConvertedEntry::into_weka`,
    /// which only the typed path runs before the cap.
    ///
    /// `safe_id` maps both `:` and `?` to `_`, so the two children below lower to
    /// the same `agent_id` inside the parent trace. The parent is the second
    /// session, so `root_limit = 1` drops it; the document path stopped at the
    /// cap and never decoded it, so this corpus compiled there.
    #[tokio::test]
    async fn a_post_cap_subagent_scope_collision_fails_the_whole_load() {
        let mut parent = vec![
            row("claude:parent", 0, 0, 128, 0),
            row("claude:parent", 1, 4, 128, 64),
        ];
        parent[1]["tools"] = json!([tool("Agent", 5, 50)]);
        let mut rows = vec![row("claude:kept", 0, 0, 128, 0)];
        rows.extend(parent);
        // Both children sit inside the parent's `[12:00:05, 12:00:50]` spawn
        // window and differ only in the character `safe_id` erases.
        rows.push(row("claude:c1:a", 0, 10, 128, 0));
        rows.push(row("claude:c1?a", 0, 20, 128, 0));

        // The pre-cap conversion accepts this corpus: the collision is
        // introduced only by the typed lowering, so the cap cannot hide it.
        let converted = convert_rows(rows.clone(), TraceLabOptions::default())
            .expect("the pre-cap conversion accepts the corpus");
        assert_eq!(converted.len(), 2, "kept trace plus the parent trace");

        let bytes = rows
            .iter()
            .map(|row| serde_json::to_string(row).unwrap() + "\n")
            .collect::<String>();
        let mut input = config(DatasetSource::Bytes(bytes.into()), Default::default());
        input.root_limit = Some(1);
        let error = compile_tracelab_trace_input(input, &TiktokenTokenizer::builtin())
            .await
            .err()
            .expect("a post-cap subagent-scope collision must fail the load");
        assert!(
            error.to_string().contains(
                "TraceLab subagent id \"claude_c1_a\" is duplicated or collides with the trace id"
            ),
            "{error}"
        );
    }

    /// One corpus through both entry points: the typed hand-off and the
    /// document path must lower to the same graph.
    ///
    /// The document path is built as `convert_rows` rendered back to the wire
    /// and handed over as an inline array, so this compares the two lowerings over one corpus rather
    /// than two fixtures. Only `metadata.format` is allowed to differ: the
    /// typed path stamps `tracelab`, the document path keeps the WEKA default.
    ///
    /// The fixture exercises the shapes the two paths could plausibly diverge
    /// on: a joined subagent, a grandchild left standalone, and a second
    /// root trace.
    #[tokio::test]
    async fn typed_and_document_paths_lower_one_corpus_to_the_same_graph() {
        let mut parent = vec![
            row("claude:root", 0, 0, 128, 0),
            row("claude:root", 1, 4, 128, 64),
        ];
        parent[1]["tools"] = json!([tool("Agent", 5, 50), tool("Task", 8, 30)]);
        let mut mid = row("claude:mid", 0, 11, 128, 0);
        mid["tools"] = json!([tool("Agent", 12, 25)]);
        let rows: Vec<Value> = parent
            .into_iter()
            .chain([
                row("claude:child", 0, 10, 128, 0),
                row("claude:child", 1, 20, 192, 128),
                mid,
                row("claude:leaf", 0, 15, 128, 0),
                row("claude:second", 0, 30, 96, 0),
            ])
            .collect();
        let bytes = rows
            .iter()
            .map(|row| serde_json::to_string(row).unwrap() + "\n")
            .collect::<String>();
        let tokenizer = TiktokenTokenizer::builtin();

        let typed = compile_tracelab_trace_input(
            config(DatasetSource::Bytes(bytes.into()), Default::default()),
            &tokenizer,
        )
        .await
        .expect("the typed path loads the corpus");

        let wire = convert_rows(rows, TraceLabOptions::default())
            .expect("the corpus converts")
            .iter()
            .map(ConvertedTrace::to_wire)
            .collect::<Vec<_>>();
        // Order the document path's programs by converted-trace order so both
        // sides are compared in one order; otherwise the comparison would be
        // measuring the reorder rather than the lowering.
        let trace_order = wire
            .iter()
            .enumerate()
            .filter_map(|(index, trace)| {
                trace
                    .get("id")
                    .and_then(Value::as_str)
                    .map(|id| (id.to_owned(), index))
            })
            .collect::<HashMap<_, _>>();
        let mut document_config = config(
            DatasetSource::Inline(Value::Array(wire)),
            Default::default(),
        );
        document_config.weka_nested_timestamp_basis = Some(WekaNestedTimestampBasis::Absolute);
        let mut document = crate::graph::weka_trace::compile_weka_trace_input_with_source(
            document_config,
            &tokenizer,
            "TraceLab source",
        )
        .await
        .expect("the document path loads the corpus");
        document.programs.sort_by_key(|program| {
            trace_order
                .get(&program.profiling.trace.id)
                .copied()
                .unwrap_or(usize::MAX)
        });

        assert_eq!(typed.metadata.format, "tracelab");
        assert!(
            typed.programs.len() > 1,
            "the fixture must lower more than one root trace"
        );
        assert_eq!(
            graph_fingerprint(&typed),
            graph_fingerprint(&document),
            "typed and document lowerings disagree"
        );
    }

    /// Stable fold over the loaded graph, excluding `metadata.format`.
    ///
    /// Mirrors the calibration bench's content checksum so the two paths are
    /// compared on exactly the identity the receipt pins, minus the one field
    /// the paths are allowed to differ on.
    fn graph_fingerprint(bundle: &GraphInputBundle) -> u64 {
        use aiperf_core::model::graph::model::ExecutableGraphNode;

        fn fold(hash: u64, value: u64) -> u64 {
            (hash ^ value).wrapping_mul(0x0100_0000_01b3)
        }
        fn fold_bytes(hash: u64, bytes: &[u8]) -> u64 {
            bytes
                .iter()
                .fold(hash, |hash, byte| fold(hash, u64::from(*byte)))
        }

        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        hash = fold(hash, bundle.programs.len() as u64);
        for program in &bundle.programs {
            let plan = &program.profiling;
            hash = fold_bytes(hash, plan.trace.id.as_bytes());
            hash = fold(hash, plan.graph.nodes.len() as u64);
            for (node_id, node) in plan.graph.nodes.iter() {
                hash = fold_bytes(hash, node_id.as_bytes());
                match node {
                    ExecutableGraphNode::Llm(node) => {
                        hash = fold_bytes(hash, b"llm");
                        hash = fold_bytes(hash, node.output.as_bytes());
                        hash = fold(hash, u64::from(node.streaming));
                        hash = fold(hash, node.max_tokens.unwrap_or(0) as u64);
                    }
                    ExecutableGraphNode::Tool(node) => {
                        hash = fold_bytes(hash, b"tool");
                        hash = fold_bytes(hash, node.output.as_bytes());
                        for command in &node.commands {
                            hash = fold_bytes(hash, command.as_bytes());
                        }
                    }
                    ExecutableGraphNode::NoRequest(node) => {
                        hash = fold_bytes(hash, b"no_request");
                        hash = fold_bytes(hash, node.output.as_bytes());
                    }
                }
            }
            hash = fold(hash, plan.graph.edges.len() as u64);
            for edge in &plan.graph.edges {
                hash = fold_bytes(hash, edge.source.as_bytes());
                hash = fold_bytes(hash, edge.target.as_bytes());
                hash = fold(
                    hash,
                    edge.delay_after_predecessor_us.unwrap_or(0.0).to_bits(),
                );
            }
        }
        hash
    }
}

#[cfg(test)]
mod oracle_goldens {
    //! Oracle-executed golden consumer for the TraceLab loader.
    //!
    //! `tests/graph_weka_trace/fixtures/tracelab_oracle_62510dc2b.json` is
    //! captured by the golden generator, driving the Python oracle's real
    //! `TraceLabTraceDatasetLoader.load_dataset` over literal gzipped corpora. Success cases replay the same rows through the native
    //! `convert_rows` and compare the weka-shaped trace dicts field-for-field
    //! (id order normalized). Error cases pin the refusal structure; the
    //! wording divergences are retained as deliberate native behavior.

    use serde_json::Value;

    use super::*;

    const GOLDEN: &str =
        include_str!("../../../tests/graph_weka_trace/fixtures/tracelab_oracle_62510dc2b.json");

    #[test]
    fn tracelab_conversion_matches_oracle_goldens() {
        let golden: Value = serde_json::from_str(GOLDEN).expect("golden parses");
        let cases = golden["cases"].as_array().expect("cases array");
        assert_eq!(
            cases
                .iter()
                .map(|case| case["name"].as_str().unwrap().to_string())
                .collect::<Vec<_>>(),
            [
                "single_session_two_rounds",
                "two_sessions_interleaved",
                "round_out_of_order",
                "undated_round",
                "subagent_join_claude",
                "error_invalid_json",
                "error_no_session_ids",
            ],
            "golden case-name membership"
        );
        for case in cases {
            let name = case["name"].as_str().unwrap();
            let outcome = &case["outcome"];
            match outcome["kind"].as_str().unwrap() {
                "traces" => {
                    let rows = case["rows"].as_array().expect("rows array").clone();
                    let expected_traces = outcome["traces"].as_object().expect("traces map");
                    if expected_traces.is_empty() {
                        // Divergence (documented, class (c)): the oracle silently
                        // accepts an all-undated corpus and returns an empty trace
                        // set; the native refuses it fail-closed with
                        // "contains no dated sessions".
                        let error = convert_rows_wire(rows, TraceLabOptions::default())
                            .expect_err("native must refuse an all-undated corpus");
                        assert!(
                            error.to_string().contains("contains no dated sessions"),
                            "{name}: native refusal substrate: {error}"
                        );
                        continue;
                    }
                    let native = convert_rows_wire(rows, TraceLabOptions::default())
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    let by_id =
                        |trace: &Value| trace["id"].as_str().unwrap_or_default().to_string();
                    let mut expected: Vec<Value> = outcome["traces"]
                        .as_object()
                        .expect("traces map")
                        .values()
                        .map(|list| list[0].clone())
                        .collect();
                    expected.sort_by_key(by_id);
                    let mut native_sorted = native;
                    native_sorted.sort_by_key(by_id);
                    assert_eq!(native_sorted, expected, "{name}: trace conversion mismatch");
                }
                "error" => {
                    let message = outcome["message"].as_str().expect("error message");
                    let body = case["body"].as_str().expect("raw body");
                    let rows = parse_json_lines(body.as_bytes(), "<TRACE_FILE>");
                    match name {
                        "error_invalid_json" => {
                            // The oracle wraps json errors as "invalid literal: line
                            // 1 column 1 (char 0)"; the native serde message is
                            // "expected value at line 1 column 1". The structural
                            // prefix and the line number match; the detail wording
                            // differs (documented class-(c) wording divergence).
                            assert!(message.contains("Invalid JSON in TraceLab file"));
                            let error = rows.expect_err("native must reject invalid JSON");
                            let text = error.to_string();
                            assert!(
                                text.starts_with("Invalid JSON in TraceLab file")
                                    && text.contains("at line 2"),
                                "{name}: native refusal substrate: {text}"
                            );
                        }
                        "error_no_session_ids" => {
                            // Oracle: "No TraceLab sessions found in '<path>'. Every
                            // row must carry a 'session_id'." — the native refusal
                            // names the same condition without the path.
                            assert!(message.contains("No TraceLab sessions found"));
                            let parsed = rows.expect("body parses");
                            let error = convert_rows_wire(parsed, TraceLabOptions::default())
                                .expect_err("native must reject session-less rows");
                            assert!(
                                error
                                    .to_string()
                                    .contains("TraceLab source contains no sessions"),
                                "{name}: native refusal substrate: {error}"
                            );
                        }
                        other => panic!("unhandled error case {other}"),
                    }
                }
                other => panic!("{name}: unknown outcome kind {other}"),
            }
        }
    }
}
