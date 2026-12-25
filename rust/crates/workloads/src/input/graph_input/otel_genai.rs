// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! OpenTelemetry JSON GenAI graph-input adapter.
//!
//! The adapter consumes OTLP/HTTP JSON exports directly and projects their
//! causal GenAI span topology into the executable graph.  The current graph has
//! no recorded-output replay node, so non-inference spans are folded into
//! trace-local state and their observed duration is carried by rerouted edges.
//!
//! # Decoding
//!
//! A document is decoded straight into the fields this adapter reads instead of
//! into a `serde_json::Value` tree that is discarded immediately afterwards.
//! Every field the adapter does not read is consumed by [`ValidatedSkip`], which
//! validates it exactly as the `Value` reader did (UTF-8 strings and keys,
//! finite numbers, the recursion limit) without retaining it. Strings that the
//! input can lend are borrowed from the corpus (`Cow::Borrowed`) rather than
//! copied; only a string whose escapes force serde's scratch buffer is owned.
//!
//! The decode is load-time only. The per-request path consumes the
//! `GraphTraceProgram`s this module emits, and those are unchanged.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::fs;
use std::io::{BufRead, BufReader, Read};
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, ensure};
use async_trait::async_trait;
use flate2::read::GzDecoder;
use serde::Deserialize;
use serde::de::value::MapAccessDeserializer;
use serde::de::{self, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Number, Value, value::RawValue};

use crate::dataset::dataset_timing::DatasetLoadTimingRecorder;
use crate::dataset::loader::{ReplayFirstKey, SkipKey, ValidatedSkip, raw_value_map};
use crate::graph::tstar::TStarWindow;
use crate::input::dataset_input::DistributionSpec;
use aiperf_core::model::exchange::endpoint::Handle;
use aiperf_core::model::graph::validate::validate;
use aiperf_core::segment_store::layered::LayeredSegmentBuilder;
use {
    crate::input::graph_input::CacheBustTarget, crate::input::graph_input::GRAPH_INPUT_LOAD_PHASE,
    crate::input::graph_input::GraphInputAdapter, crate::input::graph_input::GraphInputContext,
    crate::input::graph_input::GraphInputExecutionPolicy,
    crate::input::graph_input::PreparedRunnerGraphInput,
    crate::input::graph_input::note_authored_source,
};
use {
    aiperf_core::model::graph::input::GraphInputBundle,
    aiperf_core::model::graph::input::GraphInputMetadata,
    aiperf_core::model::graph::input::GraphInputWarning,
};
use {
    aiperf_core::model::graph::model::ChannelSpec,
    aiperf_core::model::graph::model::ExecutableGraphNode,
    aiperf_core::model::graph::model::GraphRecord,
    aiperf_core::model::graph::model::GraphTracePlan,
    aiperf_core::model::graph::model::GraphTraceProgram, aiperf_core::model::graph::model::LlmNode,
    aiperf_core::model::graph::model::LlmRequestSpec,
    aiperf_core::model::graph::model::START_NODE_ID, aiperf_core::model::graph::model::StaticEdge,
    aiperf_core::model::graph::model::TraceRecord,
};
use {
    aiperf_core::segment_store::program::ByteView,
    aiperf_core::segment_store::program::ProgramBuilder,
    aiperf_core::segment_store::program::ProgramId,
    aiperf_core::segment_store::program::PromptItem,
};

/// Native OTLP/HTTP JSON adapter for OpenInference and OTel GenAI spans.
#[derive(Debug)]
pub(super) struct OtelGenaiRunnerGraphInputAdapter;

#[async_trait(?Send)]
impl GraphInputAdapter for OtelGenaiRunnerGraphInputAdapter {
    fn format(&self) -> &'static str {
        "otel_genai"
    }

    async fn load(
        &self,
        raw: &RawValue,
        context: &GraphInputContext<'_>,
    ) -> Result<PreparedRunnerGraphInput> {
        self.load_timed(raw, context, None).await
    }

    async fn load_for_endpoint_with_policy_timed(
        &self,
        raw: &RawValue,
        context: &GraphInputContext<'_>,
        _endpoint_id: &str,
        _policy: GraphInputExecutionPolicy,
        timing: Option<&DatasetLoadTimingRecorder>,
    ) -> Result<PreparedRunnerGraphInput> {
        // Overriding the timed method replaces the trait default, so this
        // adapter binds the shared envelope itself and nests its own sub-phases
        // inside it.
        let _load = timing.map(|recorder| recorder.span(GRAPH_INPUT_LOAD_PHASE));
        self.load_timed(raw, context, timing).await
    }
}

impl OtelGenaiRunnerGraphInputAdapter {
    async fn load_timed(
        &self,
        raw: &RawValue,
        context: &GraphInputContext<'_>,
        timing: Option<&DatasetLoadTimingRecorder>,
    ) -> Result<PreparedRunnerGraphInput> {
        let input: OtelGenaiInput =
            serde_json::from_str(raw.get()).context("decoding direct otel_genai graph input")?;
        input.validate(self.format())?;
        // OTLP exports arrive either as one local path or as inline records;
        // `validate` has already refused a source with neither.
        note_authored_source(
            context,
            input.path.as_deref(),
            input.records.as_deref(),
            input.random_seed.or(context.run_random_seed),
        );
        let mut recorded_mark = timing.map(DatasetLoadTimingRecorder::mark);
        // The corpus bytes must outlive the spans borrowed from them, so they
        // are read before the span table is declared and held for the whole
        // decode. An inline `records` source lends its authored text instead.
        let owned_corpus = match &input.path {
            Some(path) => Some(read_corpus(path)?),
            None => None,
        };
        let mut spans = Vec::new();
        match (&input.path, &input.records, owned_corpus.as_deref()) {
            (Some(path), None, Some(corpus)) => {
                for_each_document(path, corpus, &mut |document| {
                    flatten_resource_spans_into(document, &mut spans)
                })?;
            }
            (None, Some(records), None) => {
                refuse_out_of_domain_integers(records)?;
                flatten_resource_spans_into(
                    serde_json::from_str(records.get()).context("decoding inline OTLP records")?,
                    &mut spans,
                )?;
            }
            _ => {
                return Err(anyhow!(
                    "an OTLP graph input requires exactly one of path, records or documents"
                ));
            }
        }
        recorded_mark = record_phase(timing, recorded_mark, "otel_read_documents");
        ensure!(!spans.is_empty(), "OTLP input contains no spans");
        let traces = group_traces(spans);
        recorded_mark = record_phase(timing, recorded_mark, "otel_group_traces");
        let bundle = lower_otel(traces, input.entries, timing, &mut recorded_mark)?;
        ensure!(
            !bundle.programs.is_empty(),
            "OTLP GenAI input contains no executable GenAI client spans"
        );
        Ok(PreparedRunnerGraphInput {
            bundle,
            remote_provenance: None,
            random_seed: input.random_seed,
            default_output_tokens: input.default_output_tokens()?,
            allow_dataset_wrap: true,
            t_star_window: TStarWindow::default(),
            cache_bust_target: CacheBustTarget::None,
            cache_bust_media_uuids: false,
            recorded_agent_manifest_digest: None,
            catalog: None,
            lazy_recipe: None,
            // Every lowered trace passed the full `validate` superset above,
            // which refuses on any finding.
            refusal_set: aiperf_core::model::graph::input::GraphRefusalSet::Empty,
        })
    }
}

/// Record one completed product sub-phase and return the new mark.
fn record_phase(
    timing: Option<&DatasetLoadTimingRecorder>,
    previous: Option<u64>,
    phase: &'static str,
) -> Option<u64> {
    match (timing, previous) {
        (Some(recorder), Some(previous)) => Some(recorder.record(phase, previous)),
        _ => None,
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OtelGenaiInput {
    #[serde(rename = "type")]
    input_type: String,
    format: String,
    #[serde(default)]
    path: Option<PathBuf>,
    /// Inline OTLP records, captured as exact authored text: the rows decode
    /// to exact i64/u64 numerics — an integer lexeme outside that domain must
    /// refuse before any row is read, not round through f64.
    #[serde(default)]
    records: Option<Box<RawValue>>,
    #[serde(default = "default_sequential")]
    sampling: String,
    #[serde(default)]
    entries: Option<usize>,
    #[serde(default)]
    random_seed: Option<u64>,
    /// Output-length fallback for spans without a recorded limit, in the
    /// shared engine distribution grammar (scalar `value` or parametric
    /// `mean`/`stddev`/...). The fallback resolves to the deterministic
    /// `expected_value().ceil()` — a Normal stddev is not sampled at
    /// preparation — and never overrides span-recorded output usage
    /// (`span_output_tokens`).
    #[serde(default)]
    osl: Option<DistributionSpec>,
    #[serde(default)]
    options: Map<String, Value>,
}

impl OtelGenaiInput {
    fn validate(&self, expected_format: &str) -> Result<()> {
        ensure!(
            self.input_type == "file",
            "otel_genai input type must be \"file\""
        );
        ensure!(
            self.format == expected_format,
            "direct graph adapter {expected_format:?} received dataset.format={:?}",
            self.format
        );
        ensure!(
            self.path.is_some() ^ self.records.is_some(),
            "otel_genai requires exactly one of path or records"
        );
        ensure!(
            self.sampling.eq_ignore_ascii_case("sequential"),
            "otel_genai requires sequential root selection"
        );
        ensure!(
            self.entries != Some(0),
            "otel_genai entries must be positive when configured"
        );
        ensure!(
            self.options.is_empty(),
            "otel_genai does not support dataset options"
        );
        Ok(())
    }

    fn default_output_tokens(&self) -> Result<usize> {
        super::recorded_default_output_tokens(self.osl.as_ref())
    }
}

/// The inline-records domain guard: walk the exact authored text and refuse
/// any integer lexeme the document decode cannot hold exactly (outside
/// i64/u64), naming the lexeme — before any row is read. Authored floats are
/// the OTLP numeric shape and pass (f64 is their domain); path-backed files
/// keep their own per-line decode, unchanged.
fn refuse_out_of_domain_integers(raw: &RawValue) -> Result<()> {
    refuse_out_of_domain_integers_at(raw.get(), 0)
}

fn refuse_out_of_domain_integers_at(text: &str, depth: usize) -> Result<()> {
    ensure!(
        depth < 128,
        "inline OTLP records exceed the JSON nesting budget (128)"
    );
    let trimmed = text.trim();
    match trimmed.as_bytes().first() {
        Some(b'{') => {
            // A generic raw map: `serde_json::Map` deserializes only
            // `Value` values, which is exactly the narrowing this guard
            // runs ahead of.
            let object: BTreeMap<String, Box<RawValue>> =
                serde_json::from_str(trimmed).context("decoding inline OTLP records object")?;
            for value in object.values() {
                refuse_out_of_domain_integers_at(value.get(), depth + 1)?;
            }
            Ok(())
        }
        Some(b'[') => {
            let items: Vec<Box<RawValue>> =
                serde_json::from_str(trimmed).context("decoding inline OTLP records array")?;
            for item in items {
                refuse_out_of_domain_integers_at(item.get(), depth + 1)?;
            }
            Ok(())
        }
        _ => {
            let unsigned = trimmed.strip_prefix('-').unwrap_or(trimmed);
            let is_integer_lexeme = !unsigned.is_empty()
                && unsigned.bytes().all(|byte| byte.is_ascii_digit())
                && (unsigned.len() == 1 || !unsigned.starts_with('0'));
            if is_integer_lexeme {
                ensure!(
                    trimmed.parse::<i64>().is_ok() || trimmed.parse::<u64>().is_ok(),
                    "inline OTLP records integer {trimmed} exceeds the 64-bit JSON value domain; \
                     otel_genai reads exact i64/u64 numerics — keep identifiers within the signed \
                     or unsigned 64-bit domain"
                );
            }
            Ok(())
        }
    }
}

fn default_sequential() -> String {
    "sequential".into()
}

/// The extension that names the payload, looking through a `.gz` suffix.
fn inner_extension(path: &Path) -> Option<String> {
    let extension = path
        .extension()
        .and_then(|extension| extension.to_str())
        .map(str::to_ascii_lowercase);
    if extension.as_deref() == Some("gz") {
        path.file_stem()
            .and_then(|stem| std::path::Path::new(stem).extension())
            .and_then(|extension| extension.to_str())
            .map(str::to_ascii_lowercase)
    } else {
        extension
    }
}

/// The per-record bound for one authored OTLP JSONL line.
///
/// This is the same bound the trajectory log reader applies to one inline
/// record ([`aiperf_core::model::agent::trajectory::MAX_INLINE_RECORD_BYTES`], 16 MiB):
/// both are authored JSONL documents whose records are decoded one at a time,
/// so one repository-wide record bound keeps a record accepted by one reader
/// from being silently refused by another.
const MAX_OTLP_RECORD_BYTES: usize = aiperf_core::model::agent::trajectory::MAX_INLINE_RECORD_BYTES;

/// The total decoded-corpus bound for one OTLP input.
///
/// The corpus is held for the whole decode because spans borrow its text
/// (`Cow::Borrowed`), so this bound is the memory the zero-copy decode is
/// admitted under. It matches the 1 GiB admission bound this crate already
/// applies to one trajectory log (`graph_input::MAX_EVAL_TRAJECTORY_LOG_BYTES`):
/// both are authored trace corpora read once at graph-input preparation.
const MAX_OTLP_CORPUS_BYTES: u64 = 1 << 30;

/// Read an OTLP corpus into the bytes its documents are decoded from.
fn read_corpus(path: &Path) -> Result<Vec<u8>> {
    read_corpus_with_limits(path, MAX_OTLP_RECORD_BYTES, MAX_OTLP_CORPUS_BYTES)
}

/// Read an OTLP corpus under explicit record and total bounds.
///
/// Both bounds fail closed and name the limit and the path: a truncated corpus
/// would decode into a graph that silently omits authored spans.
fn read_corpus_with_limits(path: &Path, record_limit: usize, corpus_limit: u64) -> Result<Vec<u8>> {
    ensure!(
        matches!(inner_extension(path).as_deref(), Some("json" | "jsonl")),
        "OTLP input {path:?} must end in .json, .jsonl, .json.gz, or .jsonl.gz"
    );
    let extension = path
        .extension()
        .and_then(|extension| extension.to_str())
        .map(str::to_ascii_lowercase);
    let file = fs::File::open(path).with_context(|| format!("opening OTLP input {path:?}"))?;
    // The gzip arm bounds the DECOMPRESSED stream: a cap on the compressed
    // side would let a few-KB gzip bomb expand past it.
    let source: Box<dyn Read> = if extension.as_deref() == Some("gz") {
        Box::new(GzDecoder::new(file))
    } else {
        Box::new(file)
    };
    let mut reader = BufReader::new(source);
    if inner_extension(path).as_deref() == Some("jsonl") {
        read_jsonl_corpus(path, &mut reader, record_limit, corpus_limit)
    } else {
        read_whole_corpus(path, &mut reader, corpus_limit)
    }
}

/// Read one whole-document OTLP corpus, bounded by the total corpus limit.
///
/// A `.json` input is one document, so the per-record limit does not apply; its
/// size is bounded by the corpus limit, which is the memory a whole-document
/// decode necessarily holds.
fn read_whole_corpus(path: &Path, reader: &mut impl BufRead, corpus_limit: u64) -> Result<Vec<u8>> {
    let mut corpus = Vec::new();
    (&mut *reader)
        .take(corpus_limit + 1)
        .read_to_end(&mut corpus)
        .with_context(|| format!("reading OTLP input {path:?}"))?;
    ensure!(
        corpus.len() as u64 <= corpus_limit,
        "OTLP input {path:?} exceeds the {corpus_limit}-byte decoded corpus bound"
    );
    Ok(corpus)
}

/// Read a JSONL OTLP corpus, bounding each record and the total.
///
/// The record bound is applied before the newline scan, so an over-long record
/// is refused instead of buffered without limit. The corpus accumulates the
/// accepted bytes because spans borrow them, so the total bound is checked as
/// it grows.
fn read_jsonl_corpus(
    path: &Path,
    reader: &mut impl BufRead,
    record_limit: usize,
    corpus_limit: u64,
) -> Result<Vec<u8>> {
    let mut corpus = Vec::new();
    let mut record_start = 0_usize;
    let mut ordinal = 0_usize;
    loop {
        let read = (&mut *reader)
            .take(record_limit as u64 + 1)
            .read_until(b'\n', &mut corpus)
            .with_context(|| format!("reading OTLP input {path:?}"))?;
        if read == 0 {
            break;
        }
        ordinal += 1;
        ensure!(
            corpus.len() - record_start <= record_limit,
            "OTLP input {path:?} record {ordinal} exceeds the {record_limit}-byte record bound"
        );
        ensure!(
            corpus.len() as u64 <= corpus_limit,
            "OTLP input {path:?} exceeds the {corpus_limit}-byte decoded corpus bound"
        );
        record_start = corpus.len();
    }
    Ok(corpus)
}

/// Hand each authored OTLP document to `visit`, in authored order.
///
/// A `.jsonl` corpus is one document per line, and each document is lowered
/// into the shared span table before the next is decoded, so the live decoded
/// state is one document's size rather than the whole corpus's. Documents are
/// visited in authored order, so a malformed document reports at the first
/// document that fails — including a document whose spans fail to flatten,
/// which a decode-everything-first pass would have masked behind a later
/// document's decode error.
///
/// `corpus` is the bounded read produced by [`read_corpus`]: the record and
/// total bounds are enforced there, before any document is decoded.
fn for_each_document<'a, F>(path: &Path, corpus: &'a [u8], visit: &mut F) -> Result<()>
where
    F: FnMut(MaybeObject<OtlpDocument<'a>>) -> Result<()>,
{
    if inner_extension(path).as_deref() == Some("jsonl") {
        for line in corpus.split(|byte| *byte == b'\n') {
            if line.iter().all(u8::is_ascii_whitespace) {
                continue;
            }
            visit(serde_json::from_slice(line).context("decoding OTLP JSONL record")?)?;
        }
        Ok(())
    } else {
        visit(serde_json::from_slice(corpus).context("decoding OTLP JSON")?)
    }
}

/// One decoded OTLP span.
///
/// Identifiers, names and attribute keys borrow the corpus text, so a span is
/// cheap to build and to clone. `attributes` is a small ordered list rather
/// than a map: the adapter only ever looks values up by key, and a repeated key
/// keeps its last value exactly as the map it replaced did.
#[derive(Debug, Clone)]
struct Span<'a> {
    trace_id: Cow<'a, str>,
    span_id: Cow<'a, str>,
    parent_span_id: Option<Cow<'a, str>>,
    name: Cow<'a, str>,
    kind: i64,
    start_time_unix_nano: Option<u64>,
    end_time_unix_nano: Option<u64>,
    attributes: Vec<(Cow<'a, str>, AttrValue<'a>)>,
    is_streaming: bool,
}

impl<'a> Span<'a> {
    /// The value of the last attribute named `key`, treating a JSON `null`
    /// value as absent.
    ///
    /// An OTLP exporter emits an attribute whose `AnyValue` is JSON `null` when
    /// the source had no value, so the attribute is present in the table
    /// without carrying a value. The GenAI semantic conventions read attributes
    /// by value, so a null attribute is not a value: reading it as present
    /// would shadow the next fallback key (`input.value` before
    /// `gen_ai.input.messages`, `output.value` before `gen_ai.output.messages`)
    /// and seed a null recorded output into trace state. Presence is therefore
    /// decided by value, never by key alone.
    fn attribute(&self, key: &str) -> Option<&AttrValue<'a>> {
        self.attributes
            .iter()
            .rev()
            .find(|(name, _)| name.as_ref() == key)
            .map(|(_, value)| value)
            .filter(|value| !value.is_null())
    }
}

/// One decoded OTLP attribute value.
///
/// The overwhelmingly common shape is a `stringValue` holding a string, which
/// is borrowed from the corpus. Every other shape keeps the `serde_json::Value`
/// the previous reader produced, so the conversion is exact.
#[derive(Debug, Clone)]
enum AttrValue<'a> {
    Str(Cow<'a, str>),
    Other(Value),
}

impl<'a> AttrValue<'a> {
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(text) => Some(text),
            Self::Other(value) => value.as_str(),
        }
    }

    fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Str(_) => None,
            Self::Other(value) => value.as_u64(),
        }
    }

    /// Whether this attribute carries JSON `null`, which reads as absent.
    fn is_null(&self) -> bool {
        matches!(self, Self::Other(Value::Null))
    }

    /// The value this attribute carries as a `serde_json::Value`.
    fn to_value(&self) -> Value {
        match self {
            Self::Str(text) => Value::String(text.to_string()),
            Self::Other(value) => value.clone(),
        }
    }

    fn into_value(self) -> Value {
        match self {
            Self::Str(text) => Value::String(text.into_owned()),
            Self::Other(value) => value,
        }
    }
}

// ---------------------------------------------------------------------------
// Typed OTLP document decode
// ---------------------------------------------------------------------------

/// The first member of a map, with `Value`'s raw-value special case applied.
///
/// `serde_json`'s `raw_value` feature makes `Value` reparse a map whose first
/// key is `$serde_json::private::RawValue`. That special case lives in
/// `ValueVisitor::visit_map`, not in `MapAccess`, so a typed visitor that reads
/// the sentinel as an ordinary key would accept input the `Value` reader
/// rejected (and reject input it accepted). Every map visitor here reads its
/// first member through this helper.
enum MapHead<'de> {
    /// The map is empty.
    End,
    /// The first key was the raw-value sentinel. The map is consumed and this
    /// is the value `Value`'s own decoder produced for it.
    RawValue(Value),
    /// An ordinary first key, whose value the caller must still read.
    Key(Cow<'de, str>),
}

/// Read a map's first member, applying `Value`'s raw-value special case.
fn next_map_head<'de, A: MapAccess<'de>>(map: &mut A) -> Result<MapHead<'de>, A::Error> {
    match map.next_key::<SkipKey<'de>>()? {
        None => Ok(MapHead::End),
        Some(key) if key.is_raw_value() => Ok(MapHead::RawValue(raw_value_map(map)?)),
        Some(key) => Ok(MapHead::Key(key.into_key())),
    }
}

/// Convert a `Value`-decode error into the caller's error type.
fn value_error<E: de::Error>(error: serde_json::Error) -> E {
    E::custom(error)
}

/// A decoded OTLP export document: only `resourceSpans` is read.
struct OtlpDocument<'a> {
    resource_spans: Option<MaybeArray<MaybeObject<OtlpResourceSpans<'a>>>>,
}

struct OtlpResourceSpans<'a> {
    scope_spans: Option<MaybeArray<MaybeObject<OtlpScopeSpans<'a>>>>,
}

struct OtlpScopeSpans<'a> {
    spans: Option<MaybeArray<MaybeObject<OtlpSpan<'a>>>>,
}

/// A span member set. Every field is captured without validating its shape so
/// the reader can report the same condition, in the same order, as the `Value`
/// walker it replaced.
struct OtlpSpan<'a> {
    trace_id: Option<Captured<'a>>,
    span_id: Option<Captured<'a>>,
    parent_span_id: Option<Captured<'a>>,
    name: Option<Captured<'a>>,
    kind: Option<Captured<'a>>,
    start_time_unix_nano: Option<Captured<'a>>,
    end_time_unix_nano: Option<Captured<'a>>,
    attributes: Option<MaybeArray<MaybeObject<OtlpAttribute<'a>>>>,
    events: Option<MaybeArray<MaybeObject<OtlpEvent<'a>>>>,
}

struct OtlpAttribute<'a> {
    key: Option<Captured<'a>>,
    value: Option<AnyValueDoc<'a>>,
}

struct OtlpEvent<'a> {
    name: Option<Captured<'a>>,
}

impl<'de> Deserialize<'de> for OtlpDocument<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_map(OtlpDocumentVisitor)
    }
}

struct OtlpDocumentVisitor;

impl<'de> Visitor<'de> for OtlpDocumentVisitor {
    type Value = OtlpDocument<'de>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("an OTLP export document")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut resource_spans = None;
        let mut first = true;
        loop {
            let key = if first {
                first = false;
                match next_map_head(&mut map)? {
                    MapHead::End => break,
                    MapHead::RawValue(value) => {
                        return <OtlpDocument<'de> as Deserialize<'de>>::deserialize(value)
                            .map_err(value_error);
                    }
                    MapHead::Key(key) => key,
                }
            } else {
                match map.next_key::<Cow<'de, str>>()? {
                    Some(key) => key,
                    None => break,
                }
            };
            if key.as_ref() == "resourceSpans" {
                resource_spans = Some(map.next_value()?);
            } else {
                map.next_value::<ValidatedSkip>()?;
            }
        }
        Ok(OtlpDocument { resource_spans })
    }
}

impl<'de> Deserialize<'de> for OtlpResourceSpans<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_map(OtlpResourceSpansVisitor)
    }
}

struct OtlpResourceSpansVisitor;

impl<'de> Visitor<'de> for OtlpResourceSpansVisitor {
    type Value = OtlpResourceSpans<'de>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("an OTLP resourceSpans entry")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut scope_spans = None;
        let mut first = true;
        loop {
            let key = if first {
                first = false;
                match next_map_head(&mut map)? {
                    MapHead::End => break,
                    MapHead::RawValue(value) => {
                        return <OtlpResourceSpans<'de> as Deserialize<'de>>::deserialize(value)
                            .map_err(value_error);
                    }
                    MapHead::Key(key) => key,
                }
            } else {
                match map.next_key::<Cow<'de, str>>()? {
                    Some(key) => key,
                    None => break,
                }
            };
            if key.as_ref() == "scopeSpans" {
                scope_spans = Some(map.next_value()?);
            } else {
                map.next_value::<ValidatedSkip>()?;
            }
        }
        Ok(OtlpResourceSpans { scope_spans })
    }
}

impl<'de> Deserialize<'de> for OtlpScopeSpans<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_map(OtlpScopeSpansVisitor)
    }
}

struct OtlpScopeSpansVisitor;

impl<'de> Visitor<'de> for OtlpScopeSpansVisitor {
    type Value = OtlpScopeSpans<'de>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("an OTLP scopeSpans entry")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut spans = None;
        let mut first = true;
        loop {
            let key = if first {
                first = false;
                match next_map_head(&mut map)? {
                    MapHead::End => break,
                    MapHead::RawValue(value) => {
                        return <OtlpScopeSpans<'de> as Deserialize<'de>>::deserialize(value)
                            .map_err(value_error);
                    }
                    MapHead::Key(key) => key,
                }
            } else {
                match map.next_key::<Cow<'de, str>>()? {
                    Some(key) => key,
                    None => break,
                }
            };
            if key.as_ref() == "spans" {
                spans = Some(map.next_value()?);
            } else {
                map.next_value::<ValidatedSkip>()?;
            }
        }
        Ok(OtlpScopeSpans { spans })
    }
}

impl<'de> Deserialize<'de> for OtlpSpan<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_map(OtlpSpanVisitor)
    }
}

struct OtlpSpanVisitor;

impl<'de> Visitor<'de> for OtlpSpanVisitor {
    type Value = OtlpSpan<'de>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("an OTLP span")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut span = OtlpSpan {
            trace_id: None,
            span_id: None,
            parent_span_id: None,
            name: None,
            kind: None,
            start_time_unix_nano: None,
            end_time_unix_nano: None,
            attributes: None,
            events: None,
        };
        let mut first = true;
        loop {
            let key = if first {
                first = false;
                match next_map_head(&mut map)? {
                    MapHead::End => break,
                    MapHead::RawValue(value) => {
                        return <OtlpSpan<'de> as Deserialize<'de>>::deserialize(value)
                            .map_err(value_error);
                    }
                    MapHead::Key(key) => key,
                }
            } else {
                match map.next_key::<Cow<'de, str>>()? {
                    Some(key) => key,
                    None => break,
                }
            };
            match key.as_ref() {
                "traceId" => span.trace_id = Some(map.next_value()?),
                "spanId" => span.span_id = Some(map.next_value()?),
                "parentSpanId" => span.parent_span_id = Some(map.next_value()?),
                "name" => span.name = Some(map.next_value()?),
                "kind" => span.kind = Some(map.next_value()?),
                "startTimeUnixNano" => span.start_time_unix_nano = Some(map.next_value()?),
                "endTimeUnixNano" => span.end_time_unix_nano = Some(map.next_value()?),
                "attributes" => span.attributes = Some(map.next_value()?),
                "events" => span.events = Some(map.next_value()?),
                _ => {
                    map.next_value::<ValidatedSkip>()?;
                }
            }
        }
        Ok(span)
    }
}

impl<'de> Deserialize<'de> for OtlpAttribute<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_map(OtlpAttributeVisitor)
    }
}

struct OtlpAttributeVisitor;

impl<'de> Visitor<'de> for OtlpAttributeVisitor {
    type Value = OtlpAttribute<'de>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("an OTLP attribute")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut key = None;
        let mut value = None;
        let mut first = true;
        loop {
            let name = if first {
                first = false;
                match next_map_head(&mut map)? {
                    MapHead::End => break,
                    MapHead::RawValue(value) => {
                        return <OtlpAttribute<'de> as Deserialize<'de>>::deserialize(value)
                            .map_err(value_error);
                    }
                    MapHead::Key(key) => key,
                }
            } else {
                match map.next_key::<Cow<'de, str>>()? {
                    Some(name) => name,
                    None => break,
                }
            };
            match name.as_ref() {
                "key" => key = Some(map.next_value()?),
                "value" => value = Some(map.next_value()?),
                _ => {
                    map.next_value::<ValidatedSkip>()?;
                }
            }
        }
        Ok(OtlpAttribute { key, value })
    }
}

impl<'de> Deserialize<'de> for OtlpEvent<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_map(OtlpEventVisitor)
    }
}

struct OtlpEventVisitor;

impl<'de> Visitor<'de> for OtlpEventVisitor {
    type Value = OtlpEvent<'de>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("an OTLP span event")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut name = None;
        let mut first = true;
        loop {
            let key = if first {
                first = false;
                match next_map_head(&mut map)? {
                    MapHead::End => break,
                    MapHead::RawValue(value) => {
                        return <OtlpEvent<'de> as Deserialize<'de>>::deserialize(value)
                            .map_err(value_error);
                    }
                    MapHead::Key(key) => key,
                }
            } else {
                match map.next_key::<Cow<'de, str>>()? {
                    Some(key) => key,
                    None => break,
                }
            };
            if key.as_ref() == "name" {
                name = Some(map.next_value()?);
            } else {
                map.next_value::<ValidatedSkip>()?;
            }
        }
        Ok(OtlpEvent { name })
    }
}

/// A JSON object decoded as `T`, or any other JSON value.
///
/// The OTLP reader distinguishes "this member is not an object" from "this
/// member is missing", so it can report the same shape error the `Value` walker
/// reported. A non-object is consumed and validated, then discarded.
enum MaybeObject<T> {
    Object(T),
    Other,
}

impl<'de, T: Deserialize<'de>> Deserialize<'de> for MaybeObject<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(MaybeObjectVisitor(PhantomData))
    }
}

struct MaybeObjectVisitor<T>(PhantomData<T>);

impl<'de, T: Deserialize<'de>> Visitor<'de> for MaybeObjectVisitor<T> {
    type Value = MaybeObject<T>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a JSON object or any other JSON value")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        match next_map_head(&mut map)? {
            MapHead::End => {
                T::deserialize(MapAccessDeserializer::new(map)).map(MaybeObject::Object)
            }
            MapHead::RawValue(value) => {
                <MaybeObject<T> as Deserialize<'de>>::deserialize(value).map_err(value_error)
            }
            MapHead::Key(key) => {
                T::deserialize(MapAccessDeserializer::new(ReplayFirstKey::new(map, key)))
                    .map(MaybeObject::Object)
            }
        }
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(MaybeObject::Other)
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Ok(MaybeObject::Other)
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        Ok(MaybeObject::Other)
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        Ok(MaybeObject::Other)
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Ok(MaybeObject::Other)
    }

    fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
        Ok(MaybeObject::Other)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        while seq.next_element::<ValidatedSkip>()?.is_some() {}
        Ok(MaybeObject::Other)
    }
}

/// A JSON array decoded as `Vec<T>`, or any other JSON value.
enum MaybeArray<T> {
    Array(Vec<T>),
    Other,
}

impl<'de, T: Deserialize<'de>> Deserialize<'de> for MaybeArray<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(MaybeArrayVisitor(PhantomData))
    }
}

struct MaybeArrayVisitor<T>(PhantomData<T>);

impl<'de, T: Deserialize<'de>> Visitor<'de> for MaybeArrayVisitor<T> {
    type Value = MaybeArray<T>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a JSON array or any other JSON value")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let mut items = Vec::new();
        while let Some(item) = seq.next_element::<T>()? {
            items.push(item);
        }
        Ok(MaybeArray::Array(items))
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(MaybeArray::Other)
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Ok(MaybeArray::Other)
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        Ok(MaybeArray::Other)
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        Ok(MaybeArray::Other)
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Ok(MaybeArray::Other)
    }

    fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
        Ok(MaybeArray::Other)
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        match next_map_head(&mut map)? {
            MapHead::RawValue(value) => {
                <MaybeArray<T> as Deserialize<'de>>::deserialize(value).map_err(value_error)
            }
            MapHead::End => Ok(MaybeArray::Other),
            MapHead::Key(_) => {
                map.next_value::<ValidatedSkip>()?;
                while map.next_key::<ValidatedSkip>()?.is_some() {
                    map.next_value::<ValidatedSkip>()?;
                }
                Ok(MaybeArray::Other)
            }
        }
    }
}

/// A JSON value decoded with `Value`-equivalent validation that borrows its
/// strings from the document instead of copying them.
#[derive(Debug, Clone)]
enum Captured<'a> {
    Null,
    Bool(bool),
    Number(Number),
    Str(Cow<'a, str>),
    Array(Vec<Captured<'a>>),
    Object(Vec<(Cow<'a, str>, Captured<'a>)>),
}

impl<'a> Captured<'a> {
    /// The `serde_json::Value` this capture stands for.
    fn into_value(self) -> Value {
        match self {
            Self::Null => Value::Null,
            Self::Bool(value) => Value::Bool(value),
            Self::Number(value) => Value::Number(value),
            Self::Str(text) => Value::String(text.into_owned()),
            Self::Array(items) => {
                Value::Array(items.into_iter().map(Captured::into_value).collect())
            }
            Self::Object(members) => {
                // A `Map` keeps the last value for a repeated key and orders
                // its keys; both are what the `Value` reader produced.
                let mut map = Map::new();
                for (key, value) in members {
                    map.insert(key.into_owned(), value.into_value());
                }
                Value::Object(map)
            }
        }
    }

    /// The capture an owned `serde_json::Value` stands for.
    ///
    /// Used when `Value`'s raw-value special case has already reparsed a
    /// sentinel map into a tree, so the capture must own its contents.
    fn from_value(value: Value) -> Self {
        match value {
            Value::Null => Self::Null,
            Value::Bool(value) => Self::Bool(value),
            Value::Number(value) => Self::Number(value),
            Value::String(text) => Self::Str(Cow::Owned(text)),
            Value::Array(items) => {
                Self::Array(items.into_iter().map(Captured::from_value).collect())
            }
            Value::Object(map) => Self::Object(
                map.into_iter()
                    .map(|(key, value)| (Cow::Owned(key), Captured::from_value(value)))
                    .collect(),
            ),
        }
    }
}

impl<'de> Deserialize<'de> for Captured<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(CapturedVisitor)
    }
}

struct CapturedVisitor;

impl<'de> Visitor<'de> for CapturedVisitor {
    type Value = Captured<'de>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a JSON value")
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(Captured::Null)
    }

    fn visit_bool<E: de::Error>(self, value: bool) -> Result<Self::Value, E> {
        Ok(Captured::Bool(value))
    }

    fn visit_i64<E: de::Error>(self, value: i64) -> Result<Self::Value, E> {
        Ok(Captured::Number(Number::from(value)))
    }

    fn visit_u64<E: de::Error>(self, value: u64) -> Result<Self::Value, E> {
        Ok(Captured::Number(Number::from(value)))
    }

    fn visit_f64<E: de::Error>(self, value: f64) -> Result<Self::Value, E> {
        Number::from_f64(value)
            .map(Captured::Number)
            .ok_or_else(|| E::custom("number out of range"))
    }

    fn visit_borrowed_str<E: de::Error>(self, value: &'de str) -> Result<Self::Value, E> {
        Ok(Captured::Str(Cow::Borrowed(value)))
    }

    fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
        Ok(Captured::Str(Cow::Owned(value.to_owned())))
    }

    fn visit_string<E: de::Error>(self, value: String) -> Result<Self::Value, E> {
        Ok(Captured::Str(Cow::Owned(value)))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let mut items = Vec::new();
        while let Some(item) = seq.next_element::<Captured<'de>>()? {
            items.push(item);
        }
        Ok(Captured::Array(items))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut members = Vec::new();
        match next_map_head(&mut map)? {
            MapHead::End => return Ok(Captured::Object(members)),
            MapHead::RawValue(value) => return Ok(Captured::from_value(value)),
            MapHead::Key(key) => members.push((key, map.next_value::<Captured<'de>>()?)),
        }
        while let Some(key) = map.next_key::<Cow<'de, str>>()? {
            members.push((key, map.next_value::<Captured<'de>>()?));
        }
        Ok(Captured::Object(members))
    }
}

/// An OTLP `AnyValue` captured without validating its variant semantics.
///
/// The reader must report "multiple variants" ahead of any single variant's own
/// error, so the members are captured first and interpreted afterwards.
enum AnyValueDoc<'a> {
    Empty,
    Single(Cow<'a, str>, Captured<'a>),
    Multiple(Vec<(Cow<'a, str>, Captured<'a>)>),
    NotObject,
}

impl<'a> AnyValueDoc<'a> {
    fn from_members(members: Vec<(Cow<'a, str>, Captured<'a>)>) -> Self {
        // The `Map` this replaced held one entry per key — the last value, in
        // the first occurrence's position — so a repeated key is one member,
        // not two variants. Counting the authored members instead would turn
        // `{"stringValue":"a","stringValue":"b"}` into a multiple-variant
        // rejection the `Value` reader never reported.
        let mut collapsed: Vec<(Cow<'a, str>, Captured<'a>)> = Vec::with_capacity(members.len());
        for (key, value) in members {
            match collapsed
                .iter_mut()
                .find(|(name, _)| name.as_ref() == key.as_ref())
            {
                Some(entry) => entry.1 = value,
                None => collapsed.push((key, value)),
            }
        }
        match collapsed.len() {
            0 => Self::Empty,
            1 => match collapsed.pop() {
                Some((key, value)) => Self::Single(key, value),
                None => Self::Empty,
            },
            _ => Self::Multiple(collapsed),
        }
    }
}

impl<'de> Deserialize<'de> for AnyValueDoc<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(AnyValueDocVisitor)
    }
}

struct AnyValueDocVisitor;

impl<'de> Visitor<'de> for AnyValueDocVisitor {
    type Value = AnyValueDoc<'de>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("an OTLP AnyValue object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut members = Vec::new();
        match next_map_head(&mut map)? {
            MapHead::End => return Ok(AnyValueDoc::from_members(members)),
            MapHead::RawValue(value) => {
                return Ok(into_any_value_doc(Captured::from_value(value)));
            }
            MapHead::Key(key) => members.push((key, map.next_value::<Captured<'de>>()?)),
        }
        while let Some(key) = map.next_key::<Cow<'de, str>>()? {
            members.push((key, map.next_value::<Captured<'de>>()?));
        }
        Ok(AnyValueDoc::from_members(members))
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(AnyValueDoc::NotObject)
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Ok(AnyValueDoc::NotObject)
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        Ok(AnyValueDoc::NotObject)
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        Ok(AnyValueDoc::NotObject)
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Ok(AnyValueDoc::NotObject)
    }

    fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
        Ok(AnyValueDoc::NotObject)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        while seq.next_element::<ValidatedSkip>()?.is_some() {}
        Ok(AnyValueDoc::NotObject)
    }
}

/// Append every span of one decoded OTLP export document to `spans`.
///
/// Errors are returned in document order, exactly as a per-document decode that
/// stopped at the first failing document did.
fn flatten_resource_spans_into<'a>(
    document: MaybeObject<OtlpDocument<'a>>,
    spans: &mut Vec<Span<'a>>,
) -> Result<()> {
    let MaybeObject::Object(document) = document else {
        return Err(anyhow!("OTLP root must contain an array resourceSpans"));
    };
    let Some(MaybeArray::Array(resource_spans)) = document.resource_spans else {
        return Err(anyhow!("OTLP root must contain an array resourceSpans"));
    };
    for resource in resource_spans {
        let MaybeObject::Object(resource) = resource else {
            return Err(anyhow!(
                "OTLP resourceSpans entry must contain an array scopeSpans"
            ));
        };
        let Some(MaybeArray::Array(scope_spans)) = resource.scope_spans else {
            return Err(anyhow!(
                "OTLP resourceSpans entry must contain an array scopeSpans"
            ));
        };
        for scope in scope_spans {
            let MaybeObject::Object(scope) = scope else {
                return Err(anyhow!("OTLP scopeSpans entry must contain an array spans"));
            };
            let Some(MaybeArray::Array(raw_spans)) = scope.spans else {
                return Err(anyhow!("OTLP scopeSpans entry must contain an array spans"));
            };
            for raw in raw_spans {
                spans.push(decode_span(raw)?);
            }
        }
    }
    Ok(())
}

/// The text a captured member carries when it is a JSON string.
fn captured_text<'x>(captured: &'x Captured<'_>) -> Option<&'x str> {
    match captured {
        Captured::Str(text) => Some(text),
        _ => None,
    }
}

fn decode_span<'a>(raw: MaybeObject<OtlpSpan<'a>>) -> Result<Span<'a>> {
    let MaybeObject::Object(span) = raw else {
        return Err(anyhow!("OTLP span must be an object"));
    };
    // Attributes decode before the identifiers, preserving the original error
    // precedence: a malformed attribute array is reported ahead of a missing
    // identifier rather than after it.
    let attributes = match span.attributes {
        Some(MaybeArray::Array(entries)) => decode_attributes(entries)?,
        Some(MaybeArray::Other) => return Err(anyhow!("OTLP span attributes must be an array")),
        None => Vec::new(),
    };
    let is_streaming = match &span.events {
        Some(MaybeArray::Array(events)) => events.iter().any(|event| {
            let MaybeObject::Object(event) = event else {
                return false;
            };
            event.name.as_ref().and_then(captured_text) == Some("gen_ai.choice")
        }),
        _ => false,
    };
    Ok(Span {
        trace_id: take_string(span.trace_id, "traceId")?,
        span_id: take_string(span.span_id, "spanId")?,
        parent_span_id: take_optional_string(span.parent_span_id),
        name: take_string(span.name, "name")?,
        kind: span
            .kind
            .as_ref()
            .and_then(|kind| match kind {
                Captured::Number(number) => number.as_i64(),
                _ => None,
            })
            .unwrap_or_default(),
        start_time_unix_nano: timestamp(span.start_time_unix_nano, "startTimeUnixNano")?,
        end_time_unix_nano: timestamp(span.end_time_unix_nano, "endTimeUnixNano")?,
        attributes,
        is_streaming,
    })
}

/// Take a required string member, or report it as an OTLP span field error.
fn take_string<'a>(field: Option<Captured<'a>>, name: &str) -> Result<Cow<'a, str>> {
    match field {
        Some(Captured::Str(text)) => Ok(text),
        _ => Err(anyhow!("OTLP span {name} must be a string")),
    }
}

/// Take an optional identifier: an absent member and an empty one are both
/// "no parent", exactly as before.
fn take_optional_string<'a>(field: Option<Captured<'a>>) -> Option<Cow<'a, str>> {
    match field {
        Some(Captured::Str(text)) if !text.is_empty() => Some(text),
        _ => None,
    }
}

fn timestamp(field: Option<Captured<'_>>, name: &str) -> Result<Option<u64>> {
    let Some(value) = field else {
        return Ok(None);
    };
    match value {
        Captured::Str(text) => text
            .parse()
            .with_context(|| format!("decoding OTLP span {name}"))
            .map(Some),
        Captured::Number(number) => number
            .as_u64()
            .ok_or_else(|| anyhow!("OTLP span {name} must be an unsigned integer"))
            .map(Some),
        _ => Err(anyhow!("OTLP span {name} must be an unsigned integer")),
    }
}

fn decode_attributes<'a>(
    entries: Vec<MaybeObject<OtlpAttribute<'a>>>,
) -> Result<Vec<(Cow<'a, str>, AttrValue<'a>)>> {
    let mut decoded = Vec::with_capacity(entries.len());
    for entry in entries {
        let MaybeObject::Object(entry) = entry else {
            return Err(anyhow!("OTLP attribute must be an object"));
        };
        let key = match entry.key {
            Some(Captured::Str(key)) => key,
            _ => return Err(anyhow!("OTLP attribute key must be a string")),
        };
        let value = entry
            .value
            .ok_or_else(|| anyhow!("OTLP attribute {key:?} has no value"))?;
        decoded.push((key, decode_any_value(value)?));
    }
    Ok(decoded)
}

/// Return whether a member key names a supported `AnyValue` variant.
fn is_supported_variant(name: &str) -> bool {
    matches!(
        name,
        "stringValue"
            | "boolValue"
            | "intValue"
            | "doubleValue"
            | "bytesValue"
            | "arrayValue"
            | "kvlistValue"
    )
}

fn decode_any_value(doc: AnyValueDoc<'_>) -> Result<AttrValue<'_>> {
    match doc {
        AnyValueDoc::NotObject => Err(anyhow!("OTLP AnyValue must be an object")),
        AnyValueDoc::Empty => Err(anyhow!("OTLP AnyValue has no supported variant")),
        AnyValueDoc::Single(name, value) => {
            if is_supported_variant(name.as_ref()) {
                decode_variant(name.as_ref(), value)
            } else {
                Err(anyhow!("OTLP AnyValue has no supported variant"))
            }
        }
        AnyValueDoc::Multiple(members) => {
            // The multiplicity check must run to completion before any member
            // is interpreted: a malformed `{"aValue":..., "bValue":...}` must
            // report the multiple variant error, not whichever arm its first
            // variant would have taken.
            let mut found = None;
            for (name, value) in members {
                if is_supported_variant(name.as_ref()) {
                    if found.is_some() {
                        return Err(anyhow!("OTLP AnyValue contains multiple variants"));
                    }
                    found = Some((name, value));
                }
            }
            match found {
                Some((name, value)) => decode_variant(name.as_ref(), value),
                None => Err(anyhow!("OTLP AnyValue has no supported variant")),
            }
        }
    }
}

fn decode_variant<'a>(name: &str, value: Captured<'a>) -> Result<AttrValue<'a>> {
    match name {
        "stringValue" => match value {
            Captured::Str(text) => Ok(AttrValue::Str(text)),
            other => Ok(AttrValue::Other(other.into_value())),
        },
        "boolValue" | "doubleValue" | "bytesValue" => Ok(AttrValue::Other(value.into_value())),
        "intValue" => match value {
            Captured::Str(text) => text
                .parse::<i64>()
                .map(|value| AttrValue::Other(Value::from(value)))
                .context("decoding OTLP intValue"),
            Captured::Number(number) => Ok(AttrValue::Other(Value::Number(number))),
            _ => Err(anyhow!("OTLP intValue must be a number or decimal string")),
        },
        "arrayValue" => {
            let Captured::Object(mut members) = value else {
                return Err(anyhow!("OTLP arrayValue must contain an array values"));
            };
            let Some(Captured::Array(values)) = take_captured_member(&mut members, "values") else {
                return Err(anyhow!("OTLP arrayValue must contain an array values"));
            };
            let mut decoded = Vec::with_capacity(values.len());
            for value in values {
                decoded.push(decode_any_value(into_any_value_doc(value))?.into_value());
            }
            Ok(AttrValue::Other(Value::Array(decoded)))
        }
        "kvlistValue" => {
            let Captured::Object(mut members) = value else {
                return Err(anyhow!("OTLP kvlistValue must contain an array values"));
            };
            let Some(Captured::Array(entries)) = take_captured_member(&mut members, "values")
            else {
                return Err(anyhow!("OTLP kvlistValue must contain an array values"));
            };
            let mut decoded = Map::new();
            for entry in entries {
                let Captured::Object(mut entry) = entry else {
                    return Err(anyhow!("OTLP kvlist entry must be an object"));
                };
                let Some(Captured::Str(key)) = take_captured_member(&mut entry, "key") else {
                    return Err(anyhow!("OTLP kvlist key must be a string"));
                };
                let value = take_captured_member(&mut entry, "value")
                    .ok_or_else(|| anyhow!("OTLP kvlist entry has no value"))?;
                decoded.insert(
                    key.into_owned(),
                    decode_any_value(into_any_value_doc(value))?.into_value(),
                );
            }
            Ok(AttrValue::Other(Value::Object(decoded)))
        }
        other => Err(anyhow!("OTLP AnyValue variant {other:?} is not supported")),
    }
}

/// Remove the last member named `name`, matching the map the previous decode
/// collected into (a repeated key keeps its last value).
fn take_captured_member<'a>(
    members: &mut Vec<(Cow<'a, str>, Captured<'a>)>,
    name: &str,
) -> Option<Captured<'a>> {
    let index = members.iter().rposition(|(key, _)| key.as_ref() == name)?;
    Some(members.remove(index).1)
}

/// Reinterpret a captured JSON value as an OTLP `AnyValue`.
fn into_any_value_doc(value: Captured<'_>) -> AnyValueDoc<'_> {
    match value {
        Captured::Object(members) => AnyValueDoc::from_members(members),
        _ => AnyValueDoc::NotObject,
    }
}

fn lower_otel(
    traces: Vec<(String, Vec<Span<'_>>)>,
    limit: Option<usize>,
    timing: Option<&DatasetLoadTimingRecorder>,
    recorded_mark: &mut Option<u64>,
) -> Result<GraphInputBundle> {
    let mut pool = LayeredSegmentBuilder::new();
    let mut programs = Vec::new();
    let mut warnings = BTreeSet::new();
    for (trace_id, spans) in traces {
        if let Some(program) = lower_trace(&trace_id, &spans, &mut pool, &mut warnings)? {
            programs.push(program);
            if limit.is_some_and(|limit| programs.len() >= limit) {
                break;
            }
        }
    }
    *recorded_mark = record_phase(timing, *recorded_mark, "otel_lower_traces");
    let root_count = programs.len();
    let node_count = programs
        .iter()
        .map(|program: &GraphTraceProgram| program.profiling.graph.llm_node_count())
        .sum();
    let segments = Arc::new(pool.freeze()?);
    *recorded_mark = record_phase(timing, *recorded_mark, "otel_freeze");
    Ok(GraphInputBundle {
        programs,
        segments,
        metadata: GraphInputMetadata {
            format: "otel_genai".into(),
            root_count,
            node_count,
            warning_facts: warnings.into_iter().collect(),
        },
        concurrent_windows: None,
    })
}

/// Group spans by trace while retaining the trace order from the OTLP input.
///
/// A linear search through prior groups becomes quadratic for recordings with
/// many short traces, so retain a trace-id-to-slot index alongside the ordered
/// groups.
fn group_traces<'a>(spans: Vec<Span<'a>>) -> Vec<(String, Vec<Span<'a>>)> {
    let mut indexes = HashMap::<String, usize>::new();
    let mut traces = Vec::<(String, Vec<Span<'a>>)>::new();
    for span in spans {
        if let Some(index) = indexes.get(span.trace_id.as_ref()).copied() {
            traces[index].1.push(span);
        } else {
            let index = traces.len();
            let trace_id = span.trace_id.to_string();
            indexes.insert(trace_id.clone(), index);
            traces.push((trace_id, vec![span]));
        }
    }
    traces
}

fn lower_trace<'a, 's>(
    trace_id: &str,
    spans: &'s [Span<'a>],
    pool: &mut LayeredSegmentBuilder,
    warnings: &mut BTreeSet<GraphInputWarning>,
) -> Result<Option<GraphTraceProgram>> {
    let mut by_id = HashMap::new();
    for span in spans {
        ensure!(
            by_id.insert(span.span_id.as_ref(), span).is_none(),
            "OTLP trace {trace_id:?} contains duplicate span id {:?}",
            span.span_id
        );
    }
    let mut kept = BTreeSet::new();
    for span in spans.iter().filter(|span| is_genai(span)) {
        let mut cursor = Some(span);
        while let Some(current) = cursor {
            if !kept.insert(current.span_id.as_ref()) {
                break;
            }
            cursor = current
                .parent_span_id
                .as_deref()
                .and_then(|id| by_id.get(id).copied());
        }
    }
    if kept.is_empty() {
        return Ok(None);
    }
    let llm_ids = spans
        .iter()
        .filter(|span| kept.contains(span.span_id.as_ref()) && is_llm(span))
        .map(|span| span.span_id.as_ref())
        .collect::<BTreeSet<_>>();
    if llm_ids.is_empty() {
        return Ok(None);
    }
    let collapsed = kept.len() - llm_ids.len();
    if collapsed > 0 {
        warnings.insert(GraphInputWarning::new(
            "otel_genai_replay_spans_collapsed",
            BTreeMap::from([("count".into(), collapsed.to_string())]),
        ));
    }
    let mut graph = GraphRecord::default();
    let mut programs = ProgramBuilder::new();
    let mut initial_state = BTreeMap::new();
    let mut names = BTreeSet::new();
    let mut node_by_span = HashMap::new();
    for span in spans.iter().filter(|span| {
        kept.contains(span.span_id.as_ref()) && !llm_ids.contains(span.span_id.as_ref())
    }) {
        let channel = format!("otel_replay_{}_output", span.span_id);
        Arc::make_mut(&mut graph.state).insert(channel.clone(), ChannelSpec::default());
        if let Some(value) = replay_output(span) {
            initial_state.insert(channel, value);
        }
    }
    for span in spans
        .iter()
        .filter(|span| llm_ids.contains(span.span_id.as_ref()))
    {
        let node_id = unique_node_id(span.name.as_ref(), span.span_id.as_ref(), &mut names);
        let messages = input_messages(span);
        let compiled_messages = match messages.as_array() {
            Some(array) if !array.is_empty() => compile_message_values(pool, array)?,
            _ => Vec::new(),
        };
        let mut program = ProgramId::EMPTY;
        for handle in compiled_messages {
            program = programs.node(
                Some(program),
                &[PromptItem::Seg(ByteView::new(pool, handle)?)],
                0,
                0,
                pool,
            )?;
        }
        let output = format!("{node_id}_response");
        Arc::make_mut(&mut graph.state).insert(output.clone(), ChannelSpec::default());
        Arc::make_mut(&mut graph.nodes).insert(
            node_id.clone(),
            ExecutableGraphNode::Llm(LlmNode {
                output,
                streaming: span.is_streaming,
                inputs: Vec::new(),
                min_start_delay_us: None,
                max_tokens: span_output_tokens(span),
                program,
                request: Some(LlmRequestSpec::raw_messages(
                    None,
                    span.attribute("gen_ai.request.model")
                        .and_then(AttrValue::as_str)
                        .map(String::from),
                    None,
                )),
                recorded_assistant_response: None,
                current_turn_messages: None,
                metadata: otel_metadata(span, trace_id),
            }),
        );
        node_by_span.insert(span.span_id.as_ref(), node_id);
    }
    graph.programs = programs.finish();
    graph.edges = fold_span_edges(spans, &kept, &llm_ids, &node_by_span);
    let validation = validate(&graph);
    ensure!(
        validation.is_empty(),
        "OTLP trace {trace_id:?} lowered to an invalid graph: {}",
        validation
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("; ")
    );
    Ok(Some(GraphTraceProgram::static_graph(GraphTracePlan {
        graph,
        trace: TraceRecord {
            id: trace_id.to_ascii_lowercase(),
            graph_ref: None,
            initial_state,
        },
        arrival_offset_ns: None,
    })))
}

/// Intern one decoded message array as message handles.
///
/// Each message is serialized once with the same `serde_json` serializer, so
/// the interned bytes, role and token list are identical to an array-wide wire
/// while avoiding the array-sized copy and a dead raw node.
fn compile_message_values(
    pool: &mut LayeredSegmentBuilder,
    messages: &[Value],
) -> Result<Vec<Handle>> {
    let mut wire = Vec::new();
    messages
        .iter()
        .map(|message| {
            wire.clear();
            serde_json::to_writer(&mut wire, message).context("serializing OTLP input message")?;
            // `message_array` keeps only objects, so the role read cannot fail
            // here; an absent role is the same `user` default
            // `compile_message_array` applies.
            let role = message
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or("user");
            pool.intern_message(role, &wire, Vec::<u32>::new())
                .map_err(|error| anyhow!("{error}"))
        })
        .collect()
}

/// Emit only executable LLM edges while preserving the elapsed time spent in
/// each skipped ancestor span. OTLP parentage is a forest, so following each
/// retained root through replay children cannot introduce an execution cycle.
fn fold_span_edges<'a, 's>(
    spans: &'s [Span<'a>],
    kept: &BTreeSet<&'s str>,
    llm_ids: &BTreeSet<&'s str>,
    node_by_span: &HashMap<&'s str, String>,
) -> Vec<StaticEdge> {
    let mut children = HashMap::<&'s str, Vec<&'s Span<'a>>>::new();
    let mut roots = Vec::new();
    for span in spans
        .iter()
        .filter(|span| kept.contains(span.span_id.as_ref()))
    {
        match span
            .parent_span_id
            .as_deref()
            .filter(|id| kept.contains(*id))
        {
            Some(parent) => children.entry(parent).or_default().push(span),
            None => roots.push(span),
        }
    }
    let mut edges = Vec::new();
    for root in roots {
        emit_folded_descendants(
            root,
            START_NODE_ID,
            &[],
            &children,
            llm_ids,
            node_by_span,
            &mut edges,
        );
    }
    edges
}

fn emit_folded_descendants<'a, 's>(
    span: &'s Span<'a>,
    source: &str,
    skipped_intervals: &[(u64, u64)],
    children: &HashMap<&'s str, Vec<&'s Span<'a>>>,
    llm_ids: &BTreeSet<&'s str>,
    node_by_span: &HashMap<&'s str, String>,
    edges: &mut Vec<StaticEdge>,
) {
    let is_executable = llm_ids.contains(span.span_id.as_ref());
    if is_executable {
        let target = node_by_span[span.span_id.as_ref()].as_str();
        if source != target {
            let delay = interval_duration_us(skipped_intervals);
            edges.push(StaticEdge {
                source: source.to_owned(),
                target: target.to_owned(),
                // START has no completion timestamp in the executor. A leading
                // collapsed span therefore uses the node's start-floor anchor.
                delay_after_predecessor_us: (source != START_NODE_ID && delay > 0.0)
                    .then_some(delay),
                min_start_delay_us: (source == START_NODE_ID && delay > 0.0).then_some(delay),
                delay_after_predecessor_start_us: None,
                delay_after_predecessor_first_token_us: None,
            });
        }
        for child in children.get(span.span_id.as_ref()).into_iter().flatten() {
            emit_folded_descendants(child, target, &[], children, llm_ids, node_by_span, edges);
        }
    } else {
        let mut accumulated = skipped_intervals.to_vec();
        if let (Some(start), Some(end)) = (span.start_time_unix_nano, span.end_time_unix_nano)
            && end >= start
        {
            accumulated.push((start, end));
        }
        for child in children.get(span.span_id.as_ref()).into_iter().flatten() {
            emit_folded_descendants(
                child,
                source,
                &accumulated,
                children,
                llm_ids,
                node_by_span,
                edges,
            );
        }
    }
}

fn interval_duration_us(intervals: &[(u64, u64)]) -> f64 {
    let mut intervals = intervals.to_vec();
    intervals.sort_unstable();
    let mut merged = 0_u64;
    let mut current: Option<(u64, u64)> = None;
    for (start, end) in intervals {
        match current {
            Some((current_start, current_end)) if start <= current_end => {
                current = Some((current_start, current_end.max(end)));
            }
            Some((current_start, current_end)) => {
                merged = merged.saturating_add(current_end - current_start);
                current = Some((start, end));
            }
            None => current = Some((start, end)),
        }
    }
    if let Some((start, end)) = current {
        merged = merged.saturating_add(end - start);
    }
    merged as f64 / 1_000.0
}

fn span_output_tokens(span: &Span<'_>) -> Option<usize> {
    ["gen_ai.request.max_tokens", "gen_ai.usage.output_tokens"]
        .into_iter()
        .filter_map(|key| span.attribute(key))
        .find_map(AttrValue::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .filter(|value| *value > 0)
}

fn replay_output(span: &Span<'_>) -> Option<Value> {
    if let Some(output) = span.attribute("output.value") {
        return match output {
            AttrValue::Str(text) => serde_json::from_str(text)
                .ok()
                .or_else(|| Some(Value::String(text.to_string()))),
            AttrValue::Other(Value::String(text)) => serde_json::from_str(text)
                .ok()
                .or_else(|| Some(Value::String(text.clone()))),
            AttrValue::Other(value) => Some(value.clone()),
        };
    }
    match span.attribute("gen_ai.output.messages") {
        Some(AttrValue::Str(text)) => match serde_json::from_str(text) {
            Ok(Value::Array(messages)) => Some(message_array(messages)),
            Ok(_) | Err(_) => None,
        },
        Some(AttrValue::Other(Value::String(text))) => match serde_json::from_str(text) {
            Ok(Value::Array(messages)) => Some(message_array(messages)),
            Ok(_) | Err(_) => None,
        },
        Some(AttrValue::Other(Value::Array(messages))) => Some(message_array(messages.clone())),
        _ => None,
    }
}

fn is_genai(span: &Span<'_>) -> bool {
    span.attribute("openinference.span.kind").is_some()
        || span
            .attributes
            .iter()
            .any(|(key, value)| key.starts_with("gen_ai.") && !value.is_null())
}

fn is_llm(span: &Span<'_>) -> bool {
    match span
        .attribute("openinference.span.kind")
        .and_then(AttrValue::as_str)
    {
        Some("LLM" | "AGENT") => true,
        Some(_) => false,
        None => match span
            .attribute("gen_ai.operation.name")
            .and_then(AttrValue::as_str)
        {
            Some(
                "chat" | "text_completion" | "generate_content" | "invoke_agent" | "create_message",
            ) => true,
            Some(_) => false,
            None => span.kind == 3,
        },
    }
}
fn input_messages(span: &Span<'_>) -> Value {
    if let Some(input) = span.attribute("input.value") {
        if let Some(text) = input.as_str() {
            return match serde_json::from_str(text) {
                Ok(Value::Array(messages)) => message_array(messages),
                Ok(Value::Object(message)) => Value::Array(vec![Value::Object(message)]),
                Ok(_) => Value::Array(Vec::new()),
                Err(_) => Value::Array(vec![serde_json::json!({"role":"user","content":text})]),
            };
        }
        return match input {
            AttrValue::Other(Value::Array(messages)) => message_array(messages.clone()),
            AttrValue::Other(Value::Object(message)) => {
                Value::Array(vec![Value::Object(message.clone())])
            }
            _ => Value::Array(Vec::new()),
        };
    }
    match span.attribute("gen_ai.input.messages") {
        None => Value::Array(Vec::new()),
        Some(input) => match input.as_str() {
            Some(text) => match serde_json::from_str(text) {
                Ok(Value::Array(messages)) => message_array(messages),
                Ok(_) | Err(_) => Value::Array(Vec::new()),
            },
            None => match input {
                AttrValue::Other(Value::Array(messages)) => message_array(messages.clone()),
                _ => Value::Array(Vec::new()),
            },
        },
    }
}

fn message_array(messages: Vec<Value>) -> Value {
    Value::Array(
        messages
            .into_iter()
            .filter(Value::is_object)
            .collect::<Vec<_>>(),
    )
}

fn otel_metadata(span: &Span<'_>, trace_id: &str) -> BTreeMap<String, Value> {
    let mut metadata = BTreeMap::from([
        (
            "otel.span_id".into(),
            Value::String(span.span_id.to_string()),
        ),
        ("otel.trace_id".into(), Value::String(trace_id.to_owned())),
    ]);
    for key in ["gen_ai.system", "server.address", "server.port"] {
        if let Some(value) = span.attribute(key) {
            metadata.insert(format!("otel.{key}"), value.to_value());
        }
    }
    metadata
}

/// The last eight characters of `text`, or all of it when it is shorter.
///
/// The split is taken on a character index, never on `len() - 8`: a span id is
/// hex today, but a byte slice of a multi-byte id would split a code point and
/// panic.
fn last_eight_chars(text: &str) -> &str {
    text.char_indices()
        .rev()
        .nth(7)
        .map_or(text, |(index, _)| &text[index..])
}

fn unique_node_id(name: &str, span_id: &str, used: &mut BTreeSet<String>) -> String {
    let base = format!("{}_{}", sanitize(name), last_eight_chars(span_id));
    if used.insert(base.clone()) {
        return base;
    }
    let mut index = 2;
    loop {
        let candidate = format!("{base}-{index}");
        if used.insert(candidate.clone()) {
            return candidate;
        }
        index += 1;
    }
}

fn sanitize(name: &str) -> String {
    let value = name
        .trim()
        .chars()
        .map(|character| {
            if character.is_alphanumeric() || character == '_' {
                character
            } else {
                '_'
            }
        })
        .collect::<String>()
        .trim_matches('_')
        .to_owned();
    if !value.is_empty() {
        value
    } else {
        "span".into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Decode one document the way the adapter does, from exact authored bytes.
    fn decode_document(bytes: &[u8]) -> Result<Vec<Span<'_>>> {
        let mut spans = Vec::new();
        flatten_resource_spans_into(
            serde_json::from_slice(bytes).context("decoding OTLP JSON")?,
            &mut spans,
        )?;
        Ok(spans)
    }

    /// Decode one span object the way the adapter does.
    fn decode_span_text(text: &str) -> Result<Span<'_>> {
        let raw: MaybeObject<OtlpSpan<'_>> =
            serde_json::from_str(text).expect("fixture parses as a span");
        decode_span(raw)
    }

    /// Decode one `AnyValue` object the way the adapter does.
    fn decode_any_value_text(text: &str) -> Result<AttrValue<'_>> {
        let captured: Captured<'_> = serde_json::from_str(text).expect("fixture parses");
        decode_any_value(into_any_value_doc(captured))
    }

    /// The direct per-message compile interns exactly the bytes the array-wire
    /// path interned.
    ///
    /// The pre-change path serialized the filtered array once and read each
    /// message's byte slice back out of that wire. Serializing each message on
    /// its own must produce those same bytes, including escaping, member order
    /// and nested containers, or the prompt wire would silently change.
    #[test]
    fn direct_message_compile_matches_the_array_wire_compile() {
        let authored = serde_json::json!([
            {"role": "user", "content": "héllo \"quoted\"\n\ttab / slash"},
            {"content": "no role member"},
            {"role": "assistant", "content": "done", "extra": [1, 2, {"k": null}]},
            {"role": "user", "content": "αβγ"},
            // A non-object entry is filtered before either path sees it.
            42
        ]);
        let filtered = message_array(authored.as_array().expect("authored array").clone());
        let array = filtered.as_array().expect("filtered array");

        // The bytes the array-wire path interned: the raw slices of the one
        // serialized array.
        let wire = serde_json::to_vec(&filtered).expect("serialize the array wire");
        let raw: Vec<&RawValue> = serde_json::from_slice(&wire).expect("parse the array wire");
        let expected = raw
            .iter()
            .map(|message| message.get().as_bytes().to_vec())
            .collect::<Vec<_>>();

        // The bytes the direct path interns.
        let mut got = Vec::new();
        let mut buffer = Vec::new();
        for message in array {
            buffer.clear();
            serde_json::to_writer(&mut buffer, message).expect("serialize one message");
            got.push(buffer.clone());
        }

        assert_eq!(
            got, expected,
            "per-message bytes must equal the array-wire slices"
        );
    }

    /// Lowering interns the message nodes and nothing else.
    ///
    /// The pre-change path also interned the whole message array as a `Raw`
    /// node that no handle referenced: it existed only to be re-parsed by
    /// `compile_message_array`. This assertion fails on that tree (three nodes
    /// for two messages) and passes once the array node is gone.
    #[test]
    fn lowering_interns_no_dead_raw_array_node() {
        let messages = serde_json::json!([
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "world"}
        ]);
        let spans = vec![
            Span {
                trace_id: "trace".into(),
                span_id: "root".into(),
                parent_span_id: None,
                name: "agent".into(),
                kind: 1,
                attributes: vec![(
                    Cow::Borrowed("openinference.span.kind"),
                    AttrValue::Other(Value::from("AGENT")),
                )],
                ..test_span()
            },
            Span {
                trace_id: "trace".into(),
                span_id: "llm".into(),
                parent_span_id: Some("root".into()),
                name: "chat".into(),
                kind: 3,
                attributes: vec![
                    (
                        Cow::Borrowed("openinference.span.kind"),
                        AttrValue::Other(Value::from("LLM")),
                    ),
                    (
                        Cow::Borrowed("gen_ai.input.messages"),
                        AttrValue::Other(Value::String(messages.to_string())),
                    ),
                ],
                ..test_span()
            },
        ];

        let mut pool = LayeredSegmentBuilder::new();
        let mut warnings = BTreeSet::new();
        lower_trace("trace", &spans, &mut pool, &mut warnings)
            .expect("trace lowers")
            .expect("trace keeps an executable span");
        let store = pool.freeze().expect("segment store freezes");
        let nodes: usize = store
            .layer_footprints()
            .map(|footprint| footprint.nodes)
            .sum();
        assert_eq!(
            nodes, 2,
            "only the two message nodes are interned; the pre-change path also \
             interned the whole array as a dead raw node"
        );
    }

    /// Each document is lowered before the next one is decoded.
    ///
    /// A `.jsonl` corpus is one document per line. Decoding every line into a
    /// `Vec<Value>` first would hold the whole corpus as live trees and would
    /// also report a later line's decode error ahead of an earlier line's
    /// lowering error. The two failure kinds below are chosen so the two
    /// orders disagree: line 1 decodes but cannot be flattened, line 2 does not
    /// decode at all. Streaming reports line 1; decode-all-first reports line 2.
    #[test]
    fn jsonl_documents_are_lowered_before_the_next_is_decoded() {
        let fixture = tempfile::Builder::new()
            .suffix(".jsonl")
            .tempfile()
            .expect("temporary OTLP fixture");
        // Line 1 is valid JSON whose root carries no `resourceSpans` array, so
        // it decodes and then fails to flatten. Line 2 is not JSON at all.
        std::fs::write(
            fixture.path(),
            "{\"resourceSpans\":7}\n{\"resourceSpans\": [ truncated\n",
        )
        .expect("write fixture");
        let corpus = std::fs::read(fixture.path()).expect("read fixture");

        let mut spans = Vec::new();
        let mut visited = 0_usize;
        let error = for_each_document(fixture.path(), &corpus, &mut |document| {
            visited += 1;
            flatten_resource_spans_into(document, &mut spans)
        })
        .expect_err("line 1 cannot be flattened");
        let message = format!("{error:#}");
        assert_eq!(visited, 1, "line 1 is visited before line 2 is decoded");
        assert!(
            message.contains("must contain an array resourceSpans"),
            "line 1's lowering error is reported, not line 2's decode error: {message}"
        );
    }

    /// The inline-records guard refuses exactly the integer lexemes the
    /// document decode cannot hold (outside i64/u64), naming the exact text
    /// before any row is read; in-domain integers, authored floats, hex-string
    /// span ids, nulls, and nested shapes pass through untouched.
    #[test]
    fn inline_records_refuse_only_out_of_domain_integer_lexemes() {
        let input = |records: &str| {
            serde_json::from_str::<OtelGenaiInput>(&format!(
                r#"{{"type":"file","format":"otel_genai","records":{records}}}"#
            ))
            .expect("input decodes")
        };
        // In-domain content is preserved exactly: i64::MIN/MAX, u64::MAX, an
        // authored float, a hex-string id, a null, and a nested container.
        let accepted = input(
            r#"[{"span_id":"0000000000000002","parent":null,"attributes":{"min":-9223372036854775808,"max":9223372036854775807,"umax":18446744073709551615,"when":1.5e12,"nested":{"ok":[1]}}}]"#,
        );
        let records = accepted.records.as_ref().expect("records are present");
        refuse_out_of_domain_integers(records).expect("in-domain records read exactly");
        // The authored text still decodes to the exact 64-bit values.
        let captured: Captured<'_> =
            serde_json::from_str(records.get()).expect("in-domain records decode");
        let value = captured.into_value();
        assert_eq!(
            value[0]["attributes"]["umax"],
            Value::from(18446744073709551615_u64),
            "u64::MAX survives the read unchanged"
        );
        // Out-of-domain integer lexemes refuse with the exact text named.
        for lexeme in ["18446744073709551616", "-9223372036854775809"] {
            let error = input(&format!(r#"[{{"attributes":{{"wide":{lexeme}}}}}]"#));
            let records = error.records.as_ref().expect("records are present");
            let error = refuse_out_of_domain_integers(records)
                .expect_err("out-of-domain integer must refuse");
            let message = format!("{error:#}");
            assert!(
                message.contains(lexeme),
                "the exact lexeme is named: {message}"
            );
            assert!(
                message.contains("64-bit JSON value domain"),
                "the domain is named: {message}"
            );
        }
        // Non-vacuous: the refused lexeme would have rounded through f64.
        let narrowed: Value = serde_json::from_str(r#"[{"wide":18446744073709551616}]"#)
            .expect("a plain Value parse rounds");
        assert_eq!(
            narrowed[0]["wide"],
            Value::from(18446744073709551616_f64),
            "the guard's refused lexeme is exactly the f64-narrowing case"
        );
    }

    /// Every `AnyValue` rejection names the same condition as before, including
    /// the multi-variant case, which must keep firing before any member is
    /// interpreted.
    #[test]
    fn any_value_rejections_name_the_same_condition_as_before() {
        for (fixture, expected) in [
            ("5", "OTLP AnyValue must be an object"),
            (
                r#"{"nothingSupported":1}"#,
                "OTLP AnyValue has no supported variant",
            ),
            // Two supported variants: the multiplicity error must win over
            // whichever arm the first variant would otherwise take.
            (
                r#"{"stringValue":"a","intValue":1}"#,
                "OTLP AnyValue contains multiple variants",
            ),
            (
                r#"{"intValue":1,"stringValue":"a"}"#,
                "OTLP AnyValue contains multiple variants",
            ),
            // A malformed first variant must not be reported when a second
            // supported variant is also present.
            (
                r#"{"arrayValue":0,"stringValue":"a"}"#,
                "OTLP AnyValue contains multiple variants",
            ),
            (
                r#"{"intValue":true}"#,
                "OTLP intValue must be a number or decimal string",
            ),
            (
                r#"{"arrayValue":5}"#,
                "OTLP arrayValue must contain an array values",
            ),
            (
                r#"{"arrayValue":{}}"#,
                "OTLP arrayValue must contain an array values",
            ),
            (
                r#"{"kvlistValue":5}"#,
                "OTLP kvlistValue must contain an array values",
            ),
            (
                r#"{"kvlistValue":{}}"#,
                "OTLP kvlistValue must contain an array values",
            ),
            (
                r#"{"kvlistValue":{"values":[5]}}"#,
                "OTLP kvlist entry must be an object",
            ),
            (
                r#"{"kvlistValue":{"values":[{}]}}"#,
                "OTLP kvlist key must be a string",
            ),
            (
                r#"{"kvlistValue":{"values":[{"key":"k"}]}}"#,
                "OTLP kvlist entry has no value",
            ),
            (
                r#"{"arrayValue":{"values":[{"intValue":true}]}}"#,
                "OTLP intValue must be a number or decimal string",
            ),
        ] {
            assert_eq!(
                decode_any_value_text(fixture)
                    .map(|value| value.into_value())
                    .map_err(|error| format!("{error}"))
                    .expect_err(fixture),
                expected,
                "rejection for {fixture} must be unchanged"
            );
        }
    }

    /// The typed decode produces exactly the values the `Value` walker
    /// produced, including nested arrays and key/value lists.
    #[test]
    fn any_value_decodes_nested_variants_unchanged() {
        assert_eq!(
            decode_any_value_text(
                r#"{"arrayValue":{"values":[
                    {"stringValue":"a"},
                    {"intValue":"-7"},
                    {"boolValue":true},
                    {"kvlistValue":{"values":[{"key":"k","value":{"doubleValue":1.5}}]}}
                ]}}"#
            )
            .expect("fixture decodes")
            .into_value(),
            serde_json::json!(["a", -7, true, {"k": 1.5}])
        );
        assert_eq!(
            decode_any_value_text(r#"{"intValue":42}"#)
                .expect("fixture decodes")
                .into_value(),
            serde_json::json!(42),
            "an intValue already in the numeric domain passes through"
        );
        // A repeated `values` member keeps its last value, as the map the
        // previous reader collected into did.
        assert_eq!(
            decode_any_value_text(
                r#"{"arrayValue":{"values":[{"stringValue":"a"}],"values":[{"stringValue":"b"}]}}"#
            )
            .expect("fixture decodes")
            .into_value(),
            serde_json::json!(["b"])
        );
        // A repeated *variant* key is one member with the last value, not two
        // variants: the `Map` the previous reader scanned collapsed it the
        // same way, so this must not become a multiple-variant rejection.
        assert_eq!(
            decode_any_value_text(r#"{"stringValue":"a","stringValue":"b"}"#)
                .expect("a repeated variant key is one member")
                .into_value(),
            serde_json::json!("b")
        );
    }

    #[test]
    fn span_attribute_rejection_precedes_missing_identifiers() {
        let error = decode_span_text(r#"{"attributes": {"not": "an array"}}"#)
            .expect_err("attributes must refuse");
        assert_eq!(format!("{error}"), "OTLP span attributes must be an array");

        let error = decode_span_text(r#"{"attributes": [{"key": "k"}]}"#)
            .expect_err("attribute value missing");
        assert_eq!(format!("{error}"), "OTLP attribute \"k\" has no value");

        let error =
            decode_span_text(r#"{"attributes": [5]}"#).expect_err("attribute must be an object");
        assert_eq!(format!("{error}"), "OTLP attribute must be an object");

        let error = decode_span_text(r#"{"attributes": [{"value": {"stringValue": "v"}}]}"#)
            .expect_err("attribute key missing");
        assert_eq!(format!("{error}"), "OTLP attribute key must be a string");
    }

    /// A span that is not an object reports the shape error the `Value` walker
    /// reported, not a missing-identifier error.
    #[test]
    fn non_object_span_reports_the_object_error() {
        let error = decode_span_text("5").expect_err("a scalar span must refuse");
        assert_eq!(format!("{error}"), "OTLP span must be an object");
    }

    /// Unknown members are validated exactly as the `Value` reader validated
    /// them: they are not rejected, but invalid UTF-8, an out-of-range number
    /// and a too-deep nesting inside one still refuse.
    #[test]
    fn unknown_members_are_accepted_but_still_validated() {
        let document = br#"{"resourceSpans":[{"scopeSpans":[{"spans":[{"traceId":"t","spanId":"s","name":"n","vendor":{"a":[1,2,{"b":null}]}}]}]}],"vendorRoot":true}"#;
        let spans = decode_document(document).expect("unknown members are accepted");
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].trace_id, "t");

        // A number outside the f64 domain is a decode error, exactly as it was
        // when the whole document was decoded into `Value`.
        let out_of_range = br#"{"resourceSpans":[],"vendor":1e999}"#;
        assert!(
            serde_json::from_slice::<Value>(out_of_range).is_err(),
            "the reference reader rejects this document"
        );
        assert!(
            decode_document(out_of_range).is_err(),
            "the typed reader must reject it too"
        );

        // Nesting past the recursion limit is a decode error in both readers.
        let mut deep = String::from(r#"{"resourceSpans":[],"vendor":"#);
        deep.push_str(&"[".repeat(200));
        deep.push_str(&"]".repeat(200));
        deep.push('}');
        assert!(
            serde_json::from_slice::<Value>(deep.as_bytes()).is_err(),
            "the reference reader rejects the deep document"
        );
        assert!(
            decode_document(deep.as_bytes()).is_err(),
            "the typed reader must reject it too"
        );
    }

    /// `serde_json`'s `raw_value` feature makes `Value` reparse a map whose
    /// first key is `$serde_json::private::RawValue`. The typed decode replaced
    /// a `Value` walk, so it must reproduce that special case at every map
    /// position: accept what the `Value` reader accepted, reject what it
    /// rejected, and report the sentinel's own error first.
    #[test]
    fn raw_value_sentinel_matches_the_value_reader() {
        const SENTINEL: &str = "$serde_json::private::RawValue";

        // A sentinel-wrapped root document is reparsed by `Value`, so the typed
        // decode must read the wrapped document.
        let wrapped_root = format!(
            r#"{{"{SENTINEL}":"{{\"resourceSpans\":[{{\"scopeSpans\":[{{\"spans\":[{{\"traceId\":\"t\",\"spanId\":\"s\",\"name\":\"n\"}}]}}]}}]}}"}}"#
        );
        let reference: Value =
            serde_json::from_str(&wrapped_root).expect("Value reparses the sentinel");
        assert!(reference.is_object(), "the reference reader sees an object");
        let spans =
            decode_document(wrapped_root.as_bytes()).expect("typed decode accepts the root");
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].trace_id, "t");

        // A sentinel-wrapped array and object at intermediate positions are
        // reparsed too.
        let wrapped_array = format!(
            r#"{{"resourceSpans":{{"{SENTINEL}":"[{{\"scopeSpans\":[{{\"spans\":[{{\"traceId\":\"t\",\"spanId\":\"s\",\"name\":\"n\"}}]}}]}}]"}}}}"#
        );
        let spans =
            decode_document(wrapped_array.as_bytes()).expect("typed decode accepts the array");
        assert_eq!(spans[0].trace_id, "t");
        let wrapped_span = format!(
            r#"{{"resourceSpans":[{{"scopeSpans":[{{"spans":[{{"{SENTINEL}":"{{\"traceId\":\"t\",\"spanId\":\"s\",\"name\":\"n\"}}"}}]}}]}}]}}"#
        );
        let spans =
            decode_document(wrapped_span.as_bytes()).expect("typed decode accepts the span");
        assert_eq!(spans[0].trace_id, "t");

        // A sentinel-wrapped `traceId` string and attribute value are reparsed
        // to the string, so the model override survives.
        let wrapped_trace_id =
            format!(r#"{{"traceId":{{"{SENTINEL}":"\"abc\""}},"spanId":"s","name":"n"}}"#);
        let span = decode_span_text(&wrapped_trace_id).expect("typed decode accepts the traceId");
        assert_eq!(span.trace_id, "abc");
        let wrapped_value = format!(r#"{{"stringValue":{{"{SENTINEL}":"\"model-x\""}}}}"#);
        let value = decode_any_value_text(&wrapped_value).expect("typed decode accepts the value");
        assert_eq!(value.as_str(), Some("model-x"));

        // The `AnyValueDoc` path itself (an attribute's `value`) reparses a
        // sentinel-wrapped object.
        let wrapped_any_value = format!(
            r#"{{"resourceSpans":[{{"scopeSpans":[{{"spans":[{{"traceId":"t","spanId":"s","name":"n","attributes":[{{"key":"gen_ai.request.model","value":{{"{SENTINEL}":"{{\"stringValue\":\"model-x\"}}"}}}}]}}]}}]}}]}}"#
        );
        let spans =
            decode_document(wrapped_any_value.as_bytes()).expect("typed decode accepts the value");
        assert_eq!(
            spans[0]
                .attribute("gen_ai.request.model")
                .and_then(AttrValue::as_str),
            Some("model-x")
        );

        // A sentinel key after the first position is an ordinary member in both
        // readers.
        let non_first = format!(r#"{{"traceId":"t","spanId":"s","name":"n","{SENTINEL}":"5"}}"#);
        let reference: Value =
            serde_json::from_str(&non_first).expect("the sentinel is an ordinary member");
        assert!(reference.is_object());
        let span = decode_span_text(&non_first).expect("typed decode accepts the member");
        assert_eq!(span.trace_id, "t");

        // Reject direction: a payload `Value` cannot parse, or a number outside
        // its range, is an error in both readers. The sentinel's own error is
        // reported before a later member's.
        let invalid = format!(r#"{{"{SENTINEL}":"not json","later":1e999}}"#);
        assert!(
            serde_json::from_str::<Value>(&invalid).is_err(),
            "the reference reader rejects the invalid payload"
        );
        let invalid_document = format!(r#"{{"resourceSpans":[],"vendor":{invalid}}}"#);
        let error = decode_document(invalid_document.as_bytes())
            .expect_err("the typed reader rejects the invalid payload");
        assert!(
            !format!("{error:#}").contains("number out of range"),
            "the sentinel's error precedes the later member's: {error:#}"
        );
        let out_of_range = format!(r#"{{"{SENTINEL}":"1e999"}}"#);
        assert!(
            serde_json::from_str::<Value>(&out_of_range).is_err(),
            "the reference reader rejects the out-of-range payload"
        );
        let out_of_range_document = format!(r#"{{"resourceSpans":[],"vendor":{out_of_range}}}"#);
        assert!(
            decode_document(out_of_range_document.as_bytes()).is_err(),
            "the typed reader rejects the out-of-range payload"
        );
    }

    /// The mutant guard for the borrowed decode: an unescaped document string
    /// is a slice of the corpus, not a fresh copy. A decode that copies every
    /// string fails this.
    #[test]
    fn unescaped_document_strings_are_borrowed_from_the_corpus() {
        let corpus = br#"{"resourceSpans":[{"scopeSpans":[{"spans":[{"traceId":"0123456789abcdef0123456789abcdef","spanId":"0123456789abcdef","name":"chat gpt","kind":3,"attributes":[{"key":"gen_ai.operation.name","value":{"stringValue":"chat"}}]}]}]}]}"#;
        let spans = decode_document(corpus).expect("document decodes");
        let span = &spans[0];
        let start = corpus.as_ptr() as usize;
        let end = start + corpus.len();
        let is_borrowed = |text: &str| {
            let pointer = text.as_ptr() as usize;
            pointer >= start && pointer + text.len() <= end
        };
        assert!(is_borrowed(span.trace_id.as_ref()), "traceId is borrowed");
        assert!(is_borrowed(span.span_id.as_ref()), "spanId is borrowed");
        assert!(is_borrowed(span.name.as_ref()), "name is borrowed");
        let (key, value) = &span.attributes[0];
        assert!(is_borrowed(key.as_ref()), "attribute key is borrowed");
        match value {
            AttrValue::Str(text) => assert!(is_borrowed(text.as_ref()), "stringValue is borrowed"),
            other => panic!("expected a borrowed stringValue, got {other:?}"),
        }
    }

    /// An escaped string is owned, and still decodes to the same text.
    #[test]
    fn escaped_strings_decode_to_the_same_text() {
        let corpus = br#"{"resourceSpans":[{"scopeSpans":[{"spans":[{"traceId":"t","spanId":"s","name":"a\"b","attributes":[{"key":"gen_ai.input.messages","value":{"stringValue":"[{\"role\":\"user\",\"content\":\"hi\"}]"}}]}]}]}]}"#;
        let spans = decode_document(corpus).expect("document decodes");
        assert_eq!(spans[0].name, "a\"b");
        assert_eq!(
            input_messages(&spans[0]),
            serde_json::json!([{"role": "user", "content": "hi"}])
        );
    }

    /// Every span field decodes to the value the `Value` walker produced.
    #[test]
    fn span_fields_decode_unchanged() {
        let spans = decode_document(
            br#"{"resourceSpans":[{"scopeSpans":[{"spans":[
                {"traceId":"T","spanId":"S","parentSpanId":"P","name":"n","kind":3,
                 "startTimeUnixNano":"1700000000000000001","endTimeUnixNano":1700000000000000002,
                 "attributes":[{"key":"gen_ai.request.max_tokens","value":{"intValue":"64"}}],
                 "events":[{"name":"other"},{"name":"gen_ai.choice"}]},
                {"traceId":"T","spanId":"S2","parentSpanId":"","name":"n","kind":"3",
                 "startTimeUnixNano":true,
                 "attributes":[]}
            ]}]}]}"#,
        );
        // The second span's `kind` is not a number and its timestamp is not a
        // number: both are reported, in field order.
        let error = spans.expect_err("the second span has an invalid timestamp");
        assert_eq!(
            format!("{error}"),
            "OTLP span startTimeUnixNano must be an unsigned integer"
        );

        let spans = decode_document(
            br#"{"resourceSpans":[{"scopeSpans":[{"spans":[
                {"traceId":"T","spanId":"S","parentSpanId":"P","name":"n","kind":3,
                 "startTimeUnixNano":"1700000000000000001","endTimeUnixNano":1700000000000000002,
                 "attributes":[{"key":"gen_ai.request.max_tokens","value":{"intValue":"64"}}],
                 "events":[{"name":"other"},{"name":"gen_ai.choice"}]},
                {"traceId":"T","spanId":"S2","parentSpanId":"","name":"n","kind":"3",
                 "attributes":[]}
            ]}]}]}"#,
        )
        .expect("document decodes");
        assert_eq!(spans.len(), 2);
        assert_eq!(spans[0].trace_id, "T");
        assert_eq!(spans[0].span_id, "S");
        assert_eq!(spans[0].parent_span_id.as_deref(), Some("P"));
        assert_eq!(spans[0].name, "n");
        assert_eq!(spans[0].kind, 3);
        assert_eq!(
            spans[0].start_time_unix_nano,
            Some(1_700_000_000_000_000_001)
        );
        assert_eq!(spans[0].end_time_unix_nano, Some(1_700_000_000_000_000_002));
        assert!(
            spans[0].is_streaming,
            "a gen_ai.choice event marks streaming"
        );
        assert_eq!(span_output_tokens(&spans[0]), Some(64));
        // A non-numeric `kind` defaults to 0 and an empty parent id is absent.
        assert_eq!(spans[1].kind, 0);
        assert_eq!(spans[1].parent_span_id, None);
        assert!(!spans[1].is_streaming);
    }

    /// The corpus emits hex span ids, so it cannot exercise a multi-byte id.
    /// The suffix must be taken on a character boundary: a byte slice of
    /// `len() - 8` splits a code point and panics.
    #[test]
    fn node_id_suffix_takes_the_last_eight_characters() {
        assert_eq!(last_eight_chars("0123456789abcdef"), "89abcdef");
        assert_eq!(last_eight_chars("01234567"), "01234567");
        assert_eq!(last_eight_chars("abc"), "abc");
        assert_eq!(last_eight_chars(""), "");
        // Each of these characters is two bytes in UTF-8, so byte length 20 is
        // character length 10.
        let multibyte = "αβγδεζηθικ";
        assert_eq!(multibyte.len(), 20);
        assert_eq!(last_eight_chars(multibyte), "γδεζηθικ");

        let mut used = BTreeSet::new();
        assert_eq!(
            unique_node_id("agent run", multibyte, &mut used),
            "agent_run_γδεζηθικ"
        );
        assert_eq!(
            unique_node_id("agent run", multibyte, &mut used),
            "agent_run_γδεζηθικ-2",
            "duplicate suffixes still disambiguate"
        );
    }

    #[test]
    fn groups_interleaved_traces_in_first_seen_order() {
        let spans = vec![
            Span {
                trace_id: Cow::Borrowed("b"),
                ..test_span()
            },
            Span {
                trace_id: Cow::Borrowed("a"),
                ..test_span()
            },
            Span {
                trace_id: Cow::Borrowed("b"),
                ..test_span()
            },
        ];

        let traces = group_traces(spans);

        assert_eq!(
            traces
                .iter()
                .map(|(trace_id, spans)| (trace_id.as_str(), spans.len()))
                .collect::<Vec<_>>(),
            vec![("b", 2), ("a", 1)]
        );
    }

    fn test_span() -> Span<'static> {
        Span {
            trace_id: Cow::Borrowed(""),
            span_id: Cow::Borrowed("span"),
            parent_span_id: None,
            name: Cow::Borrowed("span"),
            kind: 3,
            start_time_unix_nano: None,
            end_time_unix_nano: None,
            attributes: Vec::new(),
            is_streaming: false,
        }
    }

    #[test]
    fn replay_output_parses_a_string_encoded_genai_message_array() {
        let span = Span {
            trace_id: Cow::Borrowed("trace"),
            span_id: Cow::Borrowed("span"),
            parent_span_id: None,
            name: Cow::Borrowed("replay"),
            kind: 0,
            start_time_unix_nano: None,
            end_time_unix_nano: None,
            attributes: vec![(
                Cow::Borrowed("gen_ai.output.messages"),
                AttrValue::Str(Cow::Borrowed(
                    r#"[{"role":"assistant","content":"completed"},42]"#,
                )),
            )],
            is_streaming: false,
        };

        assert_eq!(
            replay_output(&span),
            Some(serde_json::json!([{"role":"assistant","content":"completed"}]))
        );
    }

    /// A null-valued OTLP attribute is absent, never present.
    ///
    /// An exporter emits `{"key": k, "value": {"stringValue": null}}` where the
    /// source carried no value, so the GenAI semantic conventions read `k` by
    /// value. Each reader is exercised in all four states — absent, null,
    /// present-and-valid, present-and-wrong-type — and the null arm must be
    /// byte-identical to the absent arm. A valid attribute still wins, and a
    /// wrong-typed one keeps its own non-null behaviour rather than being
    /// silently reclassified as absent.
    #[test]
    fn null_attribute_is_absent_for_every_reader() {
        let with = |attributes: Vec<(&'static str, Value)>| Span {
            attributes: attributes
                .into_iter()
                .map(|(key, value)| (Cow::Borrowed(key), AttrValue::Other(value)))
                .collect(),
            ..test_span()
        };
        let messages = Value::Array(vec![serde_json::json!({"role": "user", "content": "hi"})]);

        // input.value: null must fall through to gen_ai.input.messages.
        let absent = with(vec![("gen_ai.input.messages", messages.clone())]);
        let null = with(vec![
            ("input.value", Value::Null),
            ("gen_ai.input.messages", messages.clone()),
        ]);
        let valid = with(vec![("input.value", messages.clone())]);
        let wrong_type = with(vec![("input.value", Value::from(7))]);
        assert_eq!(
            input_messages(&absent),
            messages,
            "absent reads the fallback"
        );
        assert_eq!(
            input_messages(&null),
            input_messages(&absent),
            "null == absent"
        );
        assert_eq!(input_messages(&valid), messages, "a valid value wins");
        assert_eq!(
            input_messages(&wrong_type),
            Value::Array(Vec::new()),
            "a wrong-typed value is not a message array"
        );

        // gen_ai.input.messages: null must equal absent (both empty).
        let empty = with(Vec::new());
        let null_messages = with(vec![("gen_ai.input.messages", Value::Null)]);
        assert_eq!(input_messages(&empty), Value::Array(Vec::new()));
        assert_eq!(input_messages(&null_messages), input_messages(&empty));

        // output.value: null must fall through to gen_ai.output.messages.
        let recorded = Value::String(r#"[{"role":"assistant","content":"done"}]"#.to_owned());
        let expected = Some(serde_json::json!([{"role":"assistant","content":"done"}]));
        let absent = with(vec![("gen_ai.output.messages", recorded.clone())]);
        let null = with(vec![
            ("output.value", Value::Null),
            ("gen_ai.output.messages", recorded.clone()),
        ]);
        let valid = with(vec![("output.value", recorded)]);
        let wrong_type = with(vec![("output.value", Value::from(7))]);
        assert_eq!(
            replay_output(&absent),
            expected,
            "absent reads the fallback"
        );
        assert_eq!(
            replay_output(&null),
            replay_output(&absent),
            "null == absent"
        );
        assert_eq!(replay_output(&valid), expected, "a valid value wins");
        assert_eq!(
            replay_output(&wrong_type),
            Some(Value::from(7)),
            "a wrong-typed value keeps its own recorded shape"
        );

        // gen_ai.output.messages: null must equal absent (both no seed).
        let empty = with(Vec::new());
        let null_output = with(vec![("gen_ai.output.messages", Value::Null)]);
        assert_eq!(replay_output(&empty), None);
        assert_eq!(replay_output(&null_output), replay_output(&empty));

        // Output-token cap: null must fall through to the usage key.
        let absent = with(vec![("gen_ai.usage.output_tokens", Value::from(9))]);
        let null = with(vec![
            ("gen_ai.request.max_tokens", Value::Null),
            ("gen_ai.usage.output_tokens", Value::from(9)),
        ]);
        let valid = with(vec![("gen_ai.request.max_tokens", Value::from(7))]);
        let wrong_type = with(vec![
            ("gen_ai.request.max_tokens", Value::from("seven")),
            ("gen_ai.usage.output_tokens", Value::from(9)),
        ]);
        assert_eq!(span_output_tokens(&absent), Some(9));
        assert_eq!(span_output_tokens(&null), span_output_tokens(&absent));
        assert_eq!(span_output_tokens(&valid), Some(7));
        assert_eq!(span_output_tokens(&wrong_type), Some(9));

        // Provenance metadata: a null attribute is not published.
        let absent = with(Vec::new());
        let null = with(vec![("gen_ai.system", Value::Null)]);
        let valid = with(vec![("gen_ai.system", Value::String("openai".to_owned()))]);
        assert!(!otel_metadata(&absent, "t").contains_key("otel.gen_ai.system"));
        assert_eq!(otel_metadata(&null, "t"), otel_metadata(&absent, "t"));
        assert_eq!(
            otel_metadata(&valid, "t").get("otel.gen_ai.system"),
            Some(&Value::String("openai".to_owned()))
        );

        // Classification: a null attribute does not make a span GenAI.
        // `kind: 0` keeps the OTLP-kind fallback out of the comparison.
        let with = |attributes: Vec<(&'static str, Value)>| Span {
            kind: 0,
            attributes: attributes
                .into_iter()
                .map(|(key, value)| (Cow::Borrowed(key), AttrValue::Other(value)))
                .collect(),
            ..test_span()
        };
        let absent = with(Vec::new());
        let null = with(vec![
            ("gen_ai.operation.name", Value::Null),
            ("openinference.span.kind", Value::Null),
        ]);
        let valid = with(vec![(
            "gen_ai.operation.name",
            Value::String("chat".to_owned()),
        )]);
        let wrong_type = with(vec![("gen_ai.operation.name", Value::from(5))]);
        assert!(!is_genai(&absent));
        assert_eq!(is_genai(&null), is_genai(&absent), "null == absent");
        assert!(is_genai(&valid), "a valid gen_ai attribute classifies");
        assert!(
            is_genai(&wrong_type),
            "a non-null gen_ai attribute still classifies the span"
        );
        assert!(!is_llm(&absent), "kind 0 is not executable on its own");
        assert_eq!(is_llm(&null), is_llm(&absent), "null == absent");
        assert!(is_llm(&valid), "a valid operation name is executable");
        assert_eq!(is_llm(&wrong_type), is_llm(&absent));
    }

    /// Write `text` gzip-compressed to a fresh fixture with `suffix`.
    fn write_gzip_fixture(suffix: &str, text: &[u8]) -> tempfile::NamedTempFile {
        use std::io::Write as _;

        let fixture = tempfile::Builder::new()
            .suffix(suffix)
            .tempfile()
            .expect("temporary OTLP fixture");
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::best());
        encoder.write_all(text).expect("compress fixture");
        std::fs::write(fixture.path(), encoder.finish().expect("finish gzip"))
            .expect("write fixture");
        fixture
    }

    /// Decode one corpus into the span identities it contributes, in order.
    fn decoded_span_identities(path: &Path, corpus: &[u8]) -> Vec<(String, String, String)> {
        let mut identities = Vec::new();
        for_each_document(path, corpus, &mut |document| {
            let mut spans = Vec::new();
            flatten_resource_spans_into(document, &mut spans)?;
            identities.extend(spans.into_iter().map(|span| {
                (
                    span.trace_id.into_owned(),
                    span.span_id.into_owned(),
                    span.name.into_owned(),
                )
            }));
            Ok(())
        })
        .expect("corpus decodes");
        identities
    }

    /// A gzip bomb is refused on the DECOMPRESSED side, not expanded.
    ///
    /// The payload compresses to a few hundred bytes but expands past the
    /// record bound. A cap applied to the compressed input would accept it, so
    /// this fails unless the bound is on the decoded stream. The limits are
    /// test-sized; production runs the same code path with the repository's
    /// 16 MiB record bound.
    #[test]
    fn gzip_bomb_is_refused_rather_than_expanded() {
        let record_limit = 1024_usize;
        // One record, no newline, far past the record bound.
        let compressed = {
            use std::io::Write as _;
            let mut encoder =
                flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::best());
            encoder
                .write_all(&vec![b'a'; 256 * 1024])
                .expect("write bomb");
            encoder.finish().expect("finish bomb")
        };
        assert!(
            compressed.len() < record_limit,
            "the fixture must be smaller than the bound it defeats: {} bytes",
            compressed.len()
        );
        let fixture = tempfile::Builder::new()
            .suffix(".jsonl.gz")
            .tempfile()
            .expect("temporary OTLP fixture");
        std::fs::write(fixture.path(), &compressed).expect("write fixture");

        let error = read_corpus_with_limits(fixture.path(), record_limit, 1 << 20)
            .expect_err("a decompressed record past the bound must refuse");
        let message = format!("{error:#}");
        assert!(
            message.contains("record 1") && message.contains("1024-byte record bound"),
            "the record and its limit are named: {message}"
        );
        assert!(
            message.contains(&format!("{:?}", fixture.path())),
            "the path is named: {message}"
        );
    }

    /// One over-long record is refused rather than buffered without limit.
    #[test]
    fn over_long_record_is_refused() {
        let record_limit = 64_usize;
        let fixture = tempfile::Builder::new()
            .suffix(".jsonl")
            .tempfile()
            .expect("temporary OTLP fixture");
        std::fs::write(
            fixture.path(),
            format!("{}\n", "a".repeat(record_limit + 1)),
        )
        .expect("write fixture");

        let error = read_corpus_with_limits(fixture.path(), record_limit, 1 << 20)
            .expect_err("an over-long record must refuse");
        let message = format!("{error:#}");
        assert!(
            message.contains("record 1") && message.contains("64-byte record bound"),
            "the record and its limit are named: {message}"
        );
        assert!(
            message.contains(&format!("{:?}", fixture.path())),
            "the path is named: {message}"
        );
    }

    /// A corpus past the total bound is refused, plain and gzip alike.
    #[test]
    fn corpus_over_the_total_bound_is_refused() {
        let corpus_limit = 64_u64;
        let plain = tempfile::Builder::new()
            .suffix(".jsonl")
            .tempfile()
            .expect("temporary OTLP fixture");
        std::fs::write(plain.path(), "{\"a\":1}\n".repeat(16)).expect("write fixture");
        let error = read_corpus_with_limits(plain.path(), 1024, corpus_limit)
            .expect_err("a plain corpus past the total bound must refuse");
        let message = format!("{error:#}");
        assert!(
            message.contains("64-byte decoded corpus bound"),
            "the total limit is named: {message}"
        );

        // The same bound applies to the DECOMPRESSED stream: the compressed
        // fixture is smaller than the bound it defeats.
        let gzip_limit = 4096_u64;
        let gzip = write_gzip_fixture(".jsonl.gz", &b"{\"a\":1}\n".repeat(4096));
        let compressed_len = std::fs::metadata(gzip.path()).expect("metadata").len();
        assert!(
            compressed_len <= gzip_limit,
            "the fixture must be smaller than the bound it defeats: {compressed_len} bytes"
        );
        let error = read_corpus_with_limits(gzip.path(), 1024, gzip_limit)
            .expect_err("a decompressed corpus past the total bound must refuse");
        let message = format!("{error:#}");
        assert!(
            message.contains("4096-byte decoded corpus bound"),
            "the total limit is named: {message}"
        );
    }

    /// Inputs within the bounds read and decode exactly as the previous
    /// whole-buffer implementation did.
    ///
    /// The reference below is the removed implementation: `fs::read` for a
    /// plain input and an unbounded `GzDecoder::read_to_end` for a gzip input.
    /// Both the exact bytes and the decoded span identities must match, so the
    /// bounded read changes no record, order, or parse.
    #[test]
    fn in_bounds_inputs_read_and_decode_identically() {
        let jsonl = concat!(
            "{\"resourceSpans\":[{\"scopeSpans\":[{\"spans\":[",
            "{\"traceId\":\"t1\",\"spanId\":\"s1\",\"name\":\"chat\",",
            "\"kind\":3,\"attributes\":[{\"key\":\"gen_ai.operation.name\",",
            "\"value\":{\"stringValue\":\"chat\"}}]}]}]}]}\n",
            "\n",
            "{\"resourceSpans\":[{\"scopeSpans\":[{\"spans\":[",
            "{\"traceId\":\"t2\",\"spanId\":\"s2\",\"name\":\"agent\",",
            "\"kind\":1,\"attributes\":[{\"key\":\"openinference.span.kind\",",
            "\"value\":{\"stringValue\":\"AGENT\"}}]}]}]}]}\n",
        );
        let json = concat!(
            "{\"resourceSpans\":[{\"scopeSpans\":[{\"spans\":[",
            "{\"traceId\":\"t3\",\"spanId\":\"s3\",\"name\":\"chat\",",
            "\"kind\":3,\"attributes\":[{\"key\":\"gen_ai.operation.name\",",
            "\"value\":{\"stringValue\":\"chat\"}}]}]}]}]}\n",
        );

        for (suffix, text) in [(".jsonl", jsonl), (".json", json)] {
            let plain = tempfile::Builder::new()
                .suffix(suffix)
                .tempfile()
                .expect("temporary OTLP fixture");
            std::fs::write(plain.path(), text).expect("write fixture");
            let reference = std::fs::read(plain.path()).expect("reference read");
            let corpus = read_corpus(plain.path()).expect("plain corpus reads");
            assert_eq!(corpus, reference, "plain {suffix} bytes are unchanged");
            assert_eq!(
                decoded_span_identities(plain.path(), &corpus),
                decoded_span_identities(plain.path(), &reference),
                "plain {suffix} decodes identically"
            );

            let gzip = write_gzip_fixture(&format!("{suffix}.gz"), text.as_bytes());
            let mut reference = Vec::new();
            std::io::Read::read_to_end(
                &mut GzDecoder::new(std::fs::File::open(gzip.path()).expect("open reference gzip")),
                &mut reference,
            )
            .expect("reference decompression");
            let corpus = read_corpus(gzip.path()).expect("gzip corpus reads");
            assert_eq!(
                corpus, reference,
                "gzip {suffix} decoded bytes are unchanged"
            );
            assert_eq!(
                decoded_span_identities(gzip.path(), &corpus),
                decoded_span_identities(gzip.path(), &reference),
                "gzip {suffix} decodes identically"
            );
        }
    }
}
