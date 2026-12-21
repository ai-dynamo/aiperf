// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native Dynamo request-trace compiler.

pub mod dynamo {
    pub mod schema;
}

use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::segment_store::LayeredSegmentBuilder;
use serde_json::value::RawValue;
use serde_json::{Map, Value};

use crate::graph::recorded_trace::content::CorpusContentSynthesizer;
use crate::graph::recorded_trace::source::load_dynamo_documents;
use crate::graph::recorded_trace::trie::{
    IdleWarpMode, RecordedGraphLowering, RecordedRequest, graph_plan, lower_recorded_graph,
};
use crate::graph::recorded_trace::{
    BlockHash, RecordedTraceError, RecordedTraceInputConfig, rejected_peak_context_error,
};
use aiperf_core::model::graph::input::{GraphInputBundle, GraphInputMetadata};
use aiperf_core::model::graph::model::GraphTraceProgram;
use dynamo::schema::{EventType, ReplayMetrics, RequestMetrics, TraceRecord, parse_record};

const DEFAULT_VIRTUAL_BLOCK_SIZE: usize = 16;

/// Name of the environment variable bounding subagent chain depth during
/// Dynamo session-forest validation.
///
/// @env type: usize
/// @env default: const
/// @env description: Maximum subagent chain depth accepted while validating a Dynamo session forest. Unset or unparseable as a positive `usize` falls back to the default of 16; an explicit `0` is rejected as invalid.
const DYNAMO_MAX_SUBAGENT_DEPTH_ENV: &str = "AIPERF_DYNAMO_MAX_SUBAGENT_DEPTH";
const DEFAULT_DYNAMO_MAX_SUBAGENT_DEPTH: usize = 16;

/// Reads and parses [`DYNAMO_MAX_SUBAGENT_DEPTH_ENV`] without caching, so unit
/// tests can exercise it directly.
fn dynamo_max_subagent_depth_from_environment() -> usize {
    aiperf_core::env::read_raw(DYNAMO_MAX_SUBAGENT_DEPTH_ENV)
        .ok()
        .flatten()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(DEFAULT_DYNAMO_MAX_SUBAGENT_DEPTH)
}

#[derive(Debug)]
struct SessionChain {
    id: String,
    parent: Option<String>,
    records: Vec<TraceRecord>,
}

#[derive(Debug, Hash, PartialEq, Eq)]
enum DedupKey<'a> {
    Request(&'a str, &'a str),
    Tool(EventType, &'a str, &'a str, i64, Option<&'a str>),
}

/// Deduplication identity of one parsed record, borrowed from the record so a
/// retained record costs no owned key copy.
fn dedup_key(record: &TraceRecord) -> Option<DedupKey<'_>> {
    let context = record.context.as_ref()?;
    match record.event_type {
        EventType::RequestEnd => record
            .request
            .as_ref()
            .map(|request| DedupKey::Request(&context.session_id, &request.request_id)),
        event_type => record.tool.as_ref().map(|tool| {
            DedupKey::Tool(
                event_type,
                &context.session_id,
                &tool.tool_call_id,
                record.event_time_ms,
                tool.status.as_deref(),
            )
        }),
    }
}

/// Maximum bytes of one authored line the key pre-pass inspects.
///
/// The pre-pass exists to recognise a repeat of a `request_end` identity before
/// paying for the full parse, so its own cost has to stay small and bounded. A
/// capture that puts the key fields beyond this bound is left to the full
/// parser: the pre-pass declines to classify it, which costs the dedup skip but
/// never changes the retained set or a diagnostic.
const KEY_SCAN_LIMIT: usize = 1024;

/// A byte scanner over one already-validated JSON object.
///
/// [`RawValue`] guarantees the text is valid JSON, so the scanner never has to
/// diagnose malformed input; it only has to find four values and decline
/// (return `None`) whenever the shape is not exactly the one it can prove. It
/// exists because a second `serde_json` decode of every line — the obvious way
/// to read the key — costs a full token scan per line even on a capture with no
/// repeats, which is a measurable whole-load regression. This scanner reads
/// only the prefix it needs and stops as soon as the identity is complete.
struct KeyScanner<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> KeyScanner<'a> {
    fn new(text: &'a str) -> Self {
        let limit = text.len().min(KEY_SCAN_LIMIT);
        Self {
            bytes: &text.as_bytes()[..limit],
            at: 0,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.at).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let byte = self.peek()?;
        self.at += 1;
        Some(byte)
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.at += 1;
        }
    }

    fn expect(&mut self, byte: u8) -> Option<()> {
        self.skip_ws();
        (self.bump()? == byte).then_some(())
    }

    /// Read one JSON string, returning its borrowed contents.
    ///
    /// An escape sequence yields `None`: a value the scanner cannot hand back
    /// as a borrowed slice is left to the full parser.
    fn string(&mut self) -> Option<&'a str> {
        self.skip_ws();
        if self.bump()? != b'"' {
            return None;
        }
        let start = self.at;
        loop {
            match self.bump()? {
                // Valid JSON and a quote boundary: the slice is UTF-8.
                b'"' => return std::str::from_utf8(&self.bytes[start..self.at - 1]).ok(),
                b'\\' => return None,
                _ => {}
            }
        }
    }

    /// Consume one JSON string without returning it, allowing escapes.
    fn skip_string(&mut self) -> Option<()> {
        self.skip_ws();
        if self.bump()? != b'"' {
            return None;
        }
        loop {
            match self.bump()? {
                b'"' => return Some(()),
                b'\\' => {
                    self.bump()?;
                }
                _ => {}
            }
        }
    }

    /// Consume one JSON value without interpreting it.
    fn skip_value(&mut self) -> Option<()> {
        self.skip_ws();
        match self.peek()? {
            b'"' => self.skip_string(),
            b'{' | b'[' => {
                let mut depth = 0_usize;
                loop {
                    match self.bump()? {
                        b'"' => {
                            self.at -= 1;
                            self.skip_string()?;
                        }
                        b'{' | b'[' => depth += 1,
                        b'}' | b']' => {
                            depth = depth.checked_sub(1)?;
                            if depth == 0 {
                                return Some(());
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {
                // number / true / false / null
                while let Some(byte) = self.peek() {
                    if matches!(byte, b',' | b'}' | b']' | b' ' | b'\t' | b'\n' | b'\r') {
                        break;
                    }
                    self.at += 1;
                }
                Some(())
            }
        }
    }

    /// Read an object's members, invoking `member` for every key.
    ///
    /// `member` returns `Some(true)` to stop early; the remainder of the object
    /// is then left unread, which is what makes the pre-pass cheap.
    fn object(
        &mut self,
        mut member: impl FnMut(&mut Self, &'a str) -> Option<bool>,
    ) -> Option<bool> {
        self.expect(b'{')?;
        loop {
            self.skip_ws();
            match self.peek()? {
                b'}' => {
                    self.at += 1;
                    return Some(false);
                }
                b',' => {
                    self.at += 1;
                    continue;
                }
                b'"' => {}
                _ => return None,
            }
            let key = self.string()?;
            self.expect(b':')?;
            if member(self, key)? {
                return Some(true);
            }
        }
    }
}

/// Borrowed `request_end` dedup identity of one raw line, or `None` when the
/// line is not exactly a `request_end` record this cheap shape can classify.
///
/// The identity is `(agent_context.session_id, request.request_id)` — the same
/// pair [`dedup_key`] derives for an [`EventType::RequestEnd`] record. Every
/// other event type, and every record shape the scanner cannot confirm, returns
/// `None` so the caller keeps the full-parse path for it.
///
/// The schema must be on the top-level object. A sink envelope (no top-level
/// `schema`) is left to the full parser: an absent `schema` key and a `null`
/// one are treated differently by [`unwrap_sink_envelope`], so guessing here
/// could classify a document the full parser rejects.
///
/// A line it *does* classify is only used to recognise a repeat of an identity;
/// that repeat is skipped only when its raw text is byte-identical to the first
/// occurrence, which the caller has already parsed in full. A repeat that
/// differs in any way — including a malformed non-key field this scanner never
/// reads — still takes the full parser, so its diagnostic is unchanged.
fn cheap_request_end_key(raw: &RawValue) -> Option<(&str, &str)> {
    let mut scanner = KeyScanner::new(raw.get());
    scanner.expect(b'{')?;
    let mut schema = None;
    let mut event_type = None;
    let mut session = None;
    let mut request_id = None;
    let mut seen = [false; 4];
    loop {
        scanner.skip_ws();
        match scanner.peek()? {
            b'}' => break,
            b',' => {
                scanner.at += 1;
                continue;
            }
            b'"' => {}
            _ => return None,
        }
        let key = scanner.string()?;
        scanner.expect(b':')?;
        match key {
            "schema" => {
                if seen[0] {
                    return None;
                }
                seen[0] = true;
                schema = Some(scanner.string()?);
            }
            "event_type" => {
                if seen[1] {
                    return None;
                }
                seen[1] = true;
                event_type = Some(scanner.string()?);
            }
            "agent_context" => {
                if seen[2] {
                    return None;
                }
                seen[2] = true;
                let mut found = None;
                scanner.object(|scanner, member| {
                    if member == "session_id" {
                        if found.is_some() {
                            return None;
                        }
                        found = Some(scanner.string()?);
                        return Some(false);
                    }
                    scanner.skip_value()?;
                    Some(false)
                })?;
                session = Some(found?);
            }
            "request" => {
                if seen[3] {
                    return None;
                }
                seen[3] = true;
                let mut found = None;
                let stopped = scanner.object(|scanner, member| {
                    if member == "request_id" {
                        if found.is_some() {
                            return None;
                        }
                        found = Some(scanner.string()?);
                        // Nothing after this key can change the classification,
                        // so stop before the (large) remainder of the request.
                        return Some(
                            schema == Some("dynamo.request.trace.v1")
                                && event_type == Some("request_end")
                                && session.is_some(),
                        );
                    }
                    scanner.skip_value()?;
                    Some(false)
                })?;
                request_id = Some(found?);
                if stopped {
                    return Some((session?, request_id?));
                }
            }
            _ => scanner.skip_value()?,
        }
    }
    if schema? != "dynamo.request.trace.v1" || event_type? != "request_end" {
        return None;
    }
    Some((session?, request_id?))
}

/// Parse, deduplicate, select, and lower a Dynamo capture exactly once.
pub async fn compile_dynamo_trace_input(
    config: RecordedTraceInputConfig,
    tokenizer: &dyn TextTokenizer,
) -> Result<GraphInputBundle, RecordedTraceError> {
    config.validate()?;
    reject_loader_options(&config)?;
    let documents = load_dynamo_documents(&config.load).await?;
    let records = collect_records(documents)?;
    let chains = build_chains(records)?;
    validate_forest(&chains)?;
    let selected = select_trees(&chains, config.root_limit, config.max_context_length)?;
    // Resolve this authority across the complete capture, not just the selected
    // trees, before any per-tree build. A mixed-size tree cannot be hidden behind
    // a root or context filter and make the remaining trees silently executable.
    let block_size = resolve_block_size(&chains)?;
    let owned = CorpusContentSynthesizer::build_owned(
        tokenizer,
        config.prompt_corpus,
        config.content_root_seed,
    )?;
    let mut content = owned.as_synthesizer();
    let mut store = LayeredSegmentBuilder::new();
    let mut programs = Vec::with_capacity(selected.len());
    for (root, session_ids) in selected {
        let requests = build_tree_requests(&chains, &session_ids, block_size)?;
        let graph = lower_recorded_graph(RecordedGraphLowering {
            requests,
            block_size,
            idle_gap_cap_seconds: config.idle_gap_cap_seconds,
            idle_warp_mode: IdleWarpMode::BusyPeriod,
            hash_scope: None,
            tail_scope: &root,
            content: &mut content,
            store: &mut store,
            content_parent_min_match_blocks: None,
            fork_parent_message_layout: false,
            suppress_preparation_timing: config.suppress_preparation_timing,
            emit_prefix_cache_blocks: false,
        })?;
        let mut plan = graph_plan(graph, root);
        plan.trace.graph_ref = Some(plan.trace.id.clone());
        programs.push(GraphTraceProgram::static_graph(plan));
    }
    programs.sort_by(|left, right| left.profiling.trace.id.cmp(&right.profiling.trace.id));
    if programs.is_empty() {
        return Err(RecordedTraceError(
            "Dynamo selection contains no session trees".into(),
        ));
    }
    let metadata = GraphInputMetadata {
        format: "dynamo_trace".into(),
        root_count: programs.len(),
        node_count: programs
            .iter()
            .map(|program| program.profiling.graph.llm_node_count())
            .sum(),
        warning_facts: Vec::new(),
    };
    Ok(GraphInputBundle {
        programs,
        segments: Arc::new(store.freeze()?),
        metadata,
        concurrent_windows: None,
    })
}

fn reject_loader_options(config: &RecordedTraceInputConfig) -> Result<(), RecordedTraceError> {
    if let Some(name) = config.load.options.keys().next() {
        return Err(RecordedTraceError(format!(
            "dynamo_trace graph input does not support loader option {name:?}"
        )));
    }
    Ok(())
}

fn collect_records(documents: Vec<Box<RawValue>>) -> Result<Vec<TraceRecord>, RecordedTraceError> {
    // Cheap key-only pre-pass. A capture is mostly `request_end` lines and
    // only a small fraction survive deduplication, so classify each line by
    // the two fields its dedup identity is made of and skip the full parse of
    // a repeat. A line the cheap shape cannot classify is parsed in full, so
    // the pre-pass never changes which record is kept — only how much work a
    // dropped repeat costs. Identities are claimed in authored order, so the
    // first occurrence is the one that survives, exactly as the full-parse
    // dedup below keeps the first.
    //
    // Skipping a repeat is sound only when its raw line is byte-identical to
    // the first occurrence of that identity. The first occurrence is always
    // parsed in full, so an identical repeat can only parse to the same
    // outcome. A repeat whose text differs in any way — including a malformed
    // non-key field the cheap shape never reads — takes the full parser, so
    // its diagnostic is preserved exactly.
    let mut first_text = HashMap::<(&str, &str), &str>::new();
    let mut parse = Vec::with_capacity(documents.len());
    for value in &documents {
        parse.push(match cheap_request_end_key(value) {
            Some(key) => match first_text.entry(key) {
                Entry::Vacant(slot) => {
                    slot.insert(value.get());
                    true
                }
                Entry::Occupied(slot) => *slot.get() != value.get(),
            },
            None => true,
        });
    }
    drop(first_text);
    let mut records = Vec::with_capacity(documents.len());
    // Consume the documents: the pre-pass above is the only reader that needs
    // all of them alive at once, so each raw line is freed as soon as it has
    // been parsed instead of staying resident next to the growing `records`.
    for (source_order, (value, parse)) in documents.into_iter().zip(parse).enumerate() {
        if !parse {
            continue;
        }
        if let Some(record) = parse_record(&value, source_order)? {
            records.push(record);
        }
    }
    // Deduplicate in source order with keys borrowed from the parsed records:
    // the first record for an identity is kept and every repeat is dropped.
    // The pre-pass has already removed repeated `request_end` identities; this
    // pass owns the tool-event identities and any record the pre-pass left
    // unclassified.
    let mut seen = HashSet::new();
    let mut retained = Vec::with_capacity(records.len());
    for record in &records {
        retained.push(dedup_key(record).is_none_or(|key| seen.insert(key)));
    }
    drop(seen);
    let mut retained = retained.into_iter();
    records.retain(|_| retained.next().unwrap_or(false));
    if records.is_empty() {
        return Err(RecordedTraceError(
            "Dynamo trace contains no typed request/tool records".into(),
        ));
    }
    Ok(records)
}

fn build_chains(
    records: Vec<TraceRecord>,
) -> Result<BTreeMap<String, SessionChain>, RecordedTraceError> {
    if !records.iter().any(|record| record.context.is_some()) {
        return Err(RecordedTraceError(
            "Dynamo trace has no agent_context session identity; replay-only records cannot form a graph"
                .into(),
        ));
    }
    let mut parents = HashMap::<String, String>::new();
    let mut grouped = HashMap::<String, Vec<TraceRecord>>::new();
    for record in records {
        let Some(context) = record.context.as_ref() else {
            continue;
        };
        // Borrowed for the lookups below; the session id is owned once, when a
        // session is first seen, instead of once per record.
        let session_id = context.session_id.as_str();
        if !parents.contains_key(session_id) {
            let candidate = match context
                .parent_trajectory_id
                .as_deref()
                .filter(|parent| !parent.is_empty())
            {
                Some(parent) => (parent != session_id).then_some(parent),
                None => context
                    .parent_session_id
                    .as_deref()
                    .filter(|parent| !parent.is_empty() && *parent != session_id),
            };
            if let Some(parent) = candidate {
                parents.insert(session_id.to_string(), parent.to_string());
            }
        }
        match grouped.get_mut(session_id) {
            Some(events) => events.push(record),
            None => {
                grouped.insert(session_id.to_string(), vec![record]);
            }
        }
    }
    let mut chains = BTreeMap::new();
    for (session_id, mut events) in grouped {
        events.sort_by_key(|record| (record.event_time_ms, record.source_order));
        for record in &events {
            if record.event_type == EventType::RequestEnd
                && let Some(request) = &record.request
            {
                validate_request_counts(request, &session_id)?;
            }
        }
        events.retain(|record| record.event_type == EventType::RequestEnd);
        if events.is_empty() {
            continue;
        }
        validate_session_id(&session_id)?;
        let parent = parents.get(&session_id).cloned();
        chains.insert(
            session_id.clone(),
            SessionChain {
                id: session_id,
                parent,
                records: events,
            },
        );
    }
    if chains.is_empty() {
        return Err(RecordedTraceError(
            "Dynamo trace contains no request_end records with session identity".into(),
        ));
    }
    Ok(chains)
}

pub fn validate_request_counts(
    request: &RequestMetrics,
    session_id: &str,
) -> Result<(), RecordedTraceError> {
    for (field, value) in [
        ("input_tokens", request.input_tokens),
        ("output_tokens", request.output_tokens),
        ("cached_tokens", request.cached_tokens),
    ] {
        if value.is_some_and(|value| value < 0) {
            return Err(RecordedTraceError(format!(
                "Dynamo session {session_id:?} request {field} cannot be negative during native lowering"
            )));
        }
    }
    if request
        .replay
        .as_ref()
        .is_some_and(|replay| replay.input_length < 0)
    {
        return Err(RecordedTraceError(format!(
            "Dynamo session {session_id:?} replay input_length cannot be negative during native lowering"
        )));
    }
    Ok(())
}

pub fn validate_session_id(session_id: &str) -> Result<(), RecordedTraceError> {
    if session_id.is_empty() || session_id.contains(':') {
        return Err(RecordedTraceError(format!(
            "Dynamo session id {session_id:?} must be non-empty and cannot contain ':'"
        )));
    }
    Ok(())
}

fn validate_forest(chains: &BTreeMap<String, SessionChain>) -> Result<(), RecordedTraceError> {
    let max_depth = dynamo_max_subagent_depth_from_environment();
    if max_depth == 0 {
        return Err(RecordedTraceError(
            "AIPERF_DYNAMO_MAX_SUBAGENT_DEPTH must be positive".into(),
        ));
    }
    validate_forest_depth(chains, max_depth)
}

/// Reject a parent cycle and any chain longer than `max_depth` sessions.
///
/// `max_depth` is the number of sessions in a chain, counting the session
/// itself, so a lone root has depth 1 and `max_depth == 1` admits only roots.
///
/// The bound is load-bearing for cost, not only for correctness. Both this walk
/// and [`select_trees`] follow one parent link per session, so without a bound
/// ancestor traversal is quadratic in chain depth: a chain of `n` sessions
/// walks up to `n` ancestors `n` times. Refusing an over-deep chain here keeps
/// root selection linear in the number of sessions.
///
/// The caller rejects an explicit zero, which is why the loop below is the only
/// depth guard: a `depth == 1` check before the walk cannot fail once zero is
/// gone, and an unreachable guard reads as protection that does not exist.
fn validate_forest_depth(
    chains: &BTreeMap<String, SessionChain>,
    max_depth: usize,
) -> Result<(), RecordedTraceError> {
    debug_assert!(max_depth > 0, "caller rejects an explicit zero depth");
    for session_id in chains.keys() {
        let mut current = session_id.as_str();
        // Borrowed session ids: the walk visits each ancestor without owning it.
        let mut seen = HashSet::new();
        let mut depth = 1_usize;
        seen.insert(current);
        while let Some(parent) = chains
            .get(current)
            .and_then(|chain| chain.parent.as_deref())
            .filter(|parent| chains.contains_key(*parent))
        {
            if !seen.insert(parent) {
                return Err(RecordedTraceError(format!(
                    "Dynamo session parent cycle includes {parent:?}"
                )));
            }
            depth += 1;
            if depth > max_depth {
                return Err(RecordedTraceError(format!(
                    "Dynamo session {session_id:?} exceeds maximum subagent depth {max_depth}"
                )));
            }
            current = parent;
        }
    }
    Ok(())
}

fn select_trees(
    chains: &BTreeMap<String, SessionChain>,
    root_limit: Option<usize>,
    max_context: Option<usize>,
) -> Result<Vec<(String, Vec<String>)>, RecordedTraceError> {
    let mut trees = BTreeMap::<&str, Vec<&str>>::new();
    for session_id in chains.keys() {
        let mut root = session_id.as_str();
        while let Some(parent) = chains
            .get(root)
            .and_then(|chain| chain.parent.as_deref())
            .filter(|parent| chains.contains_key(*parent))
        {
            root = parent;
        }
        trees.entry(root).or_default().push(session_id.as_str());
    }
    let mut selected = Vec::new();
    let mut scanned = 0;
    let mut smallest_rejected = None;
    for (root, mut sessions) in trees {
        sessions.sort();
        let peak = sessions
            .iter()
            .flat_map(|session| &chains[*session].records)
            .try_fold(0, |peak: usize, record| {
                request_peak_context(record.request.as_ref()).map(|context| peak.max(context))
            })?;
        scanned += 1;
        if let Some(limit) = max_context
            && peak > limit
        {
            smallest_rejected =
                Some(smallest_rejected.map_or(peak, |smallest: usize| smallest.min(peak)));
            continue;
        }
        selected.push((
            root.to_string(),
            sessions.into_iter().map(str::to_string).collect(),
        ));
        if selected.len() >= root_limit.unwrap_or(usize::MAX) {
            break;
        }
    }
    if selected.is_empty() {
        if let (Some(limit), Some(smallest)) = (max_context, smallest_rejected) {
            return Err(rejected_peak_context_error(
                "Dynamo selection",
                scanned,
                root_limit,
                limit,
                smallest,
            ));
        }
        return Err(RecordedTraceError(
            "Dynamo selection rejected every session tree".into(),
        ));
    }
    Ok(selected)
}

/// A token count the Dynamo schema validated as non-negative.
fn token_count(value: i64) -> Result<usize, RecordedTraceError> {
    usize::try_from(value).map_err(|_| {
        RecordedTraceError(format!(
            "Dynamo capture token count {value} is outside this platform's range"
        ))
    })
}

/// A request's input tokens: the replay input length, else a positive
/// recorded input count, else one.
fn request_input_tokens(request: Option<&RequestMetrics>) -> Result<usize, RecordedTraceError> {
    if let Some(replay) = request.and_then(|request| request.replay.as_ref()) {
        return token_count(replay.input_length);
    }
    request
        .and_then(|request| request.input_tokens)
        .filter(|value| *value > 0)
        .map_or(Ok(1), token_count)
}

/// A request's positive recorded output tokens, if any.
fn request_output_tokens(
    request: Option<&RequestMetrics>,
) -> Result<Option<usize>, RecordedTraceError> {
    request
        .and_then(|request| request.output_tokens)
        .filter(|value| *value > 0)
        .map(token_count)
        .transpose()
}

fn request_peak_context(request: Option<&RequestMetrics>) -> Result<usize, RecordedTraceError> {
    let input = request_input_tokens(request)?;
    // Emission upgrades a zero or absent recorded output to one
    // (`NormalizedTurn::output_tokens` is 0 for both, and `build_tree_requests`
    // emits `turn.output_tokens.max(1)` because `Turn.max_tokens` is `ge=1`),
    // so the peak-context filter must charge the same one token the wire
    // request will carry. Charging zero instead admits a trace whose emitted
    // request is one token over the configured limit — exactly the mid-run 4xx
    // the filter exists to prevent.
    let output = request_output_tokens(request)?.unwrap_or(1);
    Ok(input.saturating_add(output))
}

/// Collapse a stream of replay records to their single shared block size, or
/// `fallback` when none carry one. A capture that mixes block sizes is rejected.
fn unique_block_size<'a>(
    replays: impl Iterator<Item = &'a ReplayMetrics>,
    fallback: usize,
) -> Result<usize, RecordedTraceError> {
    let mut found = None;
    for replay in replays {
        if let Some(value) = found
            && value != replay.block_size
        {
            return Err(RecordedTraceError(format!(
                "Dynamo capture mixes replay block sizes {} and {}",
                value, replay.block_size
            )));
        }
        found = Some(replay.block_size);
    }
    Ok(found.unwrap_or(fallback))
}

fn resolve_block_size(
    chains: &BTreeMap<String, SessionChain>,
) -> Result<usize, RecordedTraceError> {
    unique_block_size(
        chains
            .values()
            .flat_map(|chain| &chain.records)
            .filter_map(|record| record.request.as_ref())
            .filter_map(|request| request.replay.as_ref()),
        DEFAULT_VIRTUAL_BLOCK_SIZE,
    )
}

#[derive(Debug)]
struct NormalizedTurn<'a> {
    /// Borrowed from the chain the turn came from; the owned copy is written
    /// once per emitted request instead of once per normalized turn.
    session_id: &'a str,
    parent_session_id: Option<&'a str>,
    turn_index: usize,
    start_ms: i64,
    duration_ms: i64,
    input_tokens: usize,
    output_tokens: usize,
    hashes: Vec<BlockHash>,
    request: Option<&'a RequestMetrics>,
    is_final: bool,
    virtual_fallback: bool,
    /// Index of this turn's session within the tree's session list, used as the
    /// per-session key for virtual hash carry-over.
    session_slot: usize,
}

fn build_tree_requests(
    chains: &BTreeMap<String, SessionChain>,
    session_ids: &[String],
    block_size: usize,
) -> Result<Vec<RecordedRequest>, RecordedTraceError> {
    let block_size = tree_block_size(chains, session_ids, block_size)?;
    let mut turns = Vec::<NormalizedTurn<'_>>::with_capacity(
        session_ids
            .iter()
            .map(|session_id| chains[session_id].records.len())
            .sum(),
    );
    for (session_slot, session_id) in session_ids.iter().enumerate() {
        let chain = &chains[session_id];
        let request_records = &chain.records;
        for (turn_index, record) in request_records.iter().enumerate() {
            let request = record.request.as_ref();
            let input_tokens = request_input_tokens(request)?;
            let virtual_fallback = request.is_none_or(|request| request.replay.is_none());
            let output_tokens = request_output_tokens(request)?.unwrap_or(0);
            let duration_ms = request_duration_ms(record.event_time_ms, request)?;
            let start_ms = request
                .and_then(|request| request.request_received_ms)
                .unwrap_or_else(|| record.event_time_ms.saturating_sub(duration_ms));
            turns.push(NormalizedTurn {
                session_id: chain.id.as_str(),
                parent_session_id: chain.parent.as_deref(),
                turn_index,
                start_ms,
                duration_ms,
                input_tokens,
                output_tokens,
                hashes: Vec::new(),
                request,
                is_final: turn_index + 1 == request_records.len(),
                virtual_fallback,
                session_slot,
            });
        }
    }
    let mut order = (0..turns.len()).collect::<Vec<_>>();
    order.sort_by_key(|index| {
        (
            turns[*index].start_ms,
            turns[*index].session_id,
            turns[*index].turn_index,
        )
    });
    let mut next_virtual = -1_i64;
    let mut virtual_previous = HashMap::<usize, Vec<BlockHash>>::new();
    for &index in &order {
        let turn = &mut turns[index];
        if let Some(replay) = turn.request.and_then(|request| request.replay.as_ref()) {
            let input_length = token_count(replay.input_length)?;
            let geometry = normalize_replay_geometry(input_length, block_size, &replay.hashes)?;
            let hashes = geometry.complete_block_hashes;
            virtual_previous.insert(turn.session_slot, hashes.clone());
            turn.hashes = hashes;
        } else {
            let full_blocks = turn.input_tokens / block_size;
            let mut hashes = virtual_previous
                .get(&turn.session_slot)
                .cloned()
                .unwrap_or_default();
            hashes.truncate(full_blocks);
            while hashes.len() < full_blocks {
                hashes.push(BlockHash::from(next_virtual));
                next_virtual -= 1;
            }
            virtual_previous.insert(turn.session_slot, hashes.clone());
            turn.hashes = hashes;
        }
    }
    let origin_ms = turns.iter().map(|turn| turn.start_ms).min().unwrap_or(0);
    let by_session = turns.iter().enumerate().fold(
        HashMap::<&str, Vec<usize>>::new(),
        |mut map, (index, turn)| {
            map.entry(turn.session_id).or_default().push(index);
            map
        },
    );
    let causal = turns
        .iter()
        .map(|turn| {
            if turn.turn_index > 0 {
                return Some(format!("{}:{}", turn.session_id, turn.turn_index - 1));
            }
            let parent = turn.parent_session_id?;
            by_session.get(parent).and_then(|indices| {
                indices
                    .iter()
                    .copied()
                    .filter(|index| turns[*index].start_ms <= turn.start_ms)
                    .max_by_key(|index| (turns[*index].start_ms, turns[*index].turn_index))
                    .map(|index| format!("{}:{}", turns[index].session_id, turns[index].turn_index))
            })
        })
        .collect::<Vec<_>>();
    let mut requests = Vec::with_capacity(turns.len());
    for index in order {
        // The turn's hash list is moved into the request it emits: the
        // normalized turn is not read again after this loop.
        let turn = &mut turns[index];
        let mut headers = aiperf_core::model::exchange::headers::HeaderList::new();
        headers.insert("x-dynamo-session-id".into(), turn.session_id.to_string());
        if let Some(parent) = turn.parent_session_id {
            headers.insert("x-dynamo-parent-session-id".into(), parent.to_string());
        }
        if turn.is_final {
            headers.insert("x-dynamo-session-final".into(), "true".into());
        }
        let small_prompt =
            turn.hashes.len().min(turn.input_tokens / block_size) == 0 && turn.input_tokens > 0;
        let mut dynamo = Map::new();
        dynamo.insert(
            "session_id".into(),
            Value::String(turn.session_id.to_string()),
        );
        dynamo.insert(
            "parent_session_id".into(),
            turn.parent_session_id
                .map_or(Value::Null, |parent| Value::String(parent.to_string())),
        );
        dynamo.insert("turn_index".into(), Value::from(turn.turn_index));
        dynamo.insert("small_prompt".into(), Value::Bool(small_prompt));
        let mut metadata = BTreeMap::new();
        metadata.insert("dynamo".into(), Value::Object(dynamo));
        metadata.insert(
            "expected".into(),
            serde_json::json!({
                "input_tokens": turn.request.and_then(|request| request.input_tokens),
                "output_tokens": turn.request.and_then(|request| request.output_tokens),
                "cache_read_tokens": turn.request.and_then(|request| request.cached_tokens),
            }),
        );
        if turn.virtual_fallback {
            metadata.insert("virtual_hash_fallback".into(), Value::Bool(true));
        }
        requests.push(RecordedRequest {
            node_id: format!("{}:{}", turn.session_id, turn.turn_index),
            chain_id: turn.session_id.to_string(),
            turn_index: turn.turn_index,
            order: requests.len(),
            hash_ids: std::mem::take(&mut turn.hashes),
            input_tokens: turn.input_tokens,
            output_tokens: turn.output_tokens,
            start_seconds: turn.start_ms.saturating_sub(origin_ms) as f64 / 1_000.0,
            duration_seconds: turn.duration_ms as f64 / 1_000.0,
            model: turn.request.and_then(|request| request.model.clone()),
            streaming: turn
                .request
                .is_some_and(|request| request.ttft_ms.is_some()),
            ttft_seconds: turn
                .request
                .and_then(|request| request.ttft_ms)
                .map(|value| value / 1_000.0),
            causal_parent_id: causal[index].clone(),
            async_ancestors: HashSet::new(),
            max_tokens: turn.output_tokens.max(1),
            extra_headers: headers,
            adapter_metadata: metadata,
            explicit_tags: None,
            block_lens: None,
        });
    }
    Ok(requests)
}

fn tree_block_size(
    chains: &BTreeMap<String, SessionChain>,
    session_ids: &[String],
    fallback: usize,
) -> Result<usize, RecordedTraceError> {
    unique_block_size(
        session_ids
            .iter()
            .flat_map(|session| &chains[session].records)
            .filter_map(|record| record.request.as_ref())
            .filter_map(|request| request.replay.as_ref()),
        fallback,
    )
}

/// Complete-block hash geometry proven consistent with a recorded input length.
///
/// Recorded traces publish one hash per *touched* KV block, including a trailing
/// partially filled block. Only complete blocks have stable content, so the
/// trailing partial hash is dropped here and its residual tokens are reported as
/// `tail_tokens` rather than as a block.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NormalizedReplayGeometry {
    /// Complete-block hashes in recorded order, partial trailing block removed.
    pub complete_block_hashes: Vec<BlockHash>,
    /// Recorded input length in tokens, exactly as published.
    // Only the bounded streaming decoder carries the recorded length and residual
    // forward; the finite compiler drops the residual during prompt emission.
    pub input_length: usize,
    /// Tokens beyond the retained complete blocks.
    pub tail_tokens: usize,
}

/// Validate recorded replay geometry and drop a trailing partial-block hash.
///
/// Returns `Err` when `(input_length, block_size, hash_count)` cannot describe
/// any real prefix: a nonzero length with no hashes, or a length outside
/// `((n-1) * block_size, n * block_size]`.
pub fn normalize_replay_geometry(
    input_length: usize,
    block_size: usize,
    hashes: &[BlockHash],
) -> Result<NormalizedReplayGeometry, RecordedTraceError> {
    validate_replay_alignment(input_length, block_size, hashes.len())?;
    let mut complete_block_hashes = hashes.to_vec();
    if !complete_block_hashes.is_empty()
        && input_length < complete_block_hashes.len().saturating_mul(block_size)
    {
        complete_block_hashes.pop();
    }
    let retained_tokens = complete_block_hashes.len().saturating_mul(block_size);
    Ok(NormalizedReplayGeometry {
        tail_tokens: input_length.saturating_sub(retained_tokens),
        complete_block_hashes,
        input_length,
    })
}

fn validate_replay_alignment(
    input_length: usize,
    block_size: usize,
    hash_count: usize,
) -> Result<(), RecordedTraceError> {
    if hash_count == 0 {
        if input_length == 0 {
            return Ok(());
        }
    } else {
        let lower = (hash_count - 1).saturating_mul(block_size);
        let upper = hash_count.saturating_mul(block_size);
        if lower < input_length && input_length <= upper {
            return Ok(());
        }
    }
    Err(RecordedTraceError(format!(
        "Dynamo replay hash geometry is incompatible: input_length={input_length}, block_size={block_size}, hashes={hash_count}"
    )))
}

fn request_duration_ms(
    event_time_ms: i64,
    request: Option<&RequestMetrics>,
) -> Result<i64, RecordedTraceError> {
    if let Some(total) = request.and_then(|request| request.total_time_ms) {
        if !total.is_finite() || total < i64::MIN as f64 || total >= i64::MAX as f64 {
            return Err(RecordedTraceError(
                "Dynamo total_time_ms is outside the finite i64 range".into(),
            ));
        }
        return Ok((total.round_ties_even() as i64).max(0));
    }
    Ok(request
        .and_then(|request| request.request_received_ms)
        .map_or(0, |received| event_time_ms.saturating_sub(received).max(0)))
}

#[cfg(test)]
mod tests {
    use crate::dataset::{DatasetSource, LoadConfig};
    use crate::graph::recorded_trace::content::RecordedContentSynthesizer;
    use aiperf_core::segment_store::program::PromptItem;
    use aiperf_core::tokenizers::TiktokenTokenizer;
    use serde_json::json;

    use super::*;
    use crate::graph::recorded_trace::PromptCorpus;

    /// Re-serialize `json!`-built records into raw tokens for `collect_records`.
    fn raws(values: Vec<Value>) -> Vec<Box<RawValue>> {
        values
            .iter()
            .map(|value| serde_json::value::to_raw_value(value).unwrap())
            .collect()
    }

    /// The fields that identify a retained record, in a comparable shape.
    type RecordProjection = (
        usize,
        EventType,
        i64,
        Option<String>,
        Option<String>,
        Option<String>,
    );

    fn projection(records: &[TraceRecord]) -> Vec<RecordProjection> {
        records
            .iter()
            .map(|record| {
                (
                    record.source_order,
                    record.event_type,
                    record.event_time_ms,
                    record
                        .context
                        .as_ref()
                        .map(|context| context.session_id.clone()),
                    record
                        .request
                        .as_ref()
                        .map(|request| request.request_id.clone()),
                    record.tool.as_ref().map(|tool| tool.tool_call_id.clone()),
                )
            })
            .collect()
    }

    /// The key-only pre-pass keeps exactly the records the full-parse dedup
    /// keeps, in the same order, over a corpus that exercises every dedup
    /// branch: repeated `request_end` identities, distinct identities, a
    /// `request_end` with no request payload, tool-event identities that differ
    /// only by time or status, a record with no agent context, and a sink
    /// envelope.
    #[test]
    fn key_pre_pass_matches_full_parse_dedup() {
        let mut records = Vec::new();
        for (session, request, at) in [
            ("a", "r0", 1_000),
            ("a", "r0", 1_000),
            ("a", "r0", 1_010),
            ("a", "r1", 1_020),
            ("b", "r0", 1_030),
            ("a", "r0", 1_040),
            ("a", "r1", 1_050),
        ] {
            records.push(fallback_record(session, request, at, 16));
        }
        records.push(json!({
            "schema": "dynamo.request.trace.v1",
            "event_type": "request_end",
            "event_time_unix_ms": 1_060,
            "agent_context": {"session_id": "a"},
            "request": null
        }));
        for (session, call, at, status) in [
            ("a", "t0", 1_070, "running"),
            ("a", "t0", 1_070, "running"),
            ("a", "t0", 1_080, "succeeded"),
            ("a", "t1", 1_090, "running"),
        ] {
            records.push(json!({
                "schema": "dynamo.request.trace.v1",
                "event_type": "tool_start",
                "event_time_unix_ms": at,
                "agent_context": {"session_id": session},
                "tool": {"tool_call_id": call, "tool_class": "shell", "status": status}
            }));
        }
        records.push(json!({
            "schema": "dynamo.request.trace.v1",
            "event_type": "request_end",
            "event_time_unix_ms": 1_100,
            "request": {"request_id": "r0"}
        }));
        records.push(json!({
            "event": {
                "schema": "dynamo.request.trace.v1",
                "event_type": "request_end",
                "event_time_unix_ms": 1_110,
                "agent_context": {"session_id": "c"},
                "request": {"request_id": "r0"}
            }
        }));

        let actual = collect_records(raws(records.clone())).unwrap();

        // Reference: parse every document, then dedup exactly as the
        // full-parse implementation did.
        let documents = raws(records);
        let mut reference = Vec::new();
        for (source_order, value) in documents.iter().enumerate() {
            if let Some(record) = parse_record(value, source_order).unwrap() {
                reference.push(record);
            }
        }
        let mut seen = HashSet::new();
        let mut keep = Vec::with_capacity(reference.len());
        for record in &reference {
            keep.push(dedup_key(record).is_none_or(|key| seen.insert(key)));
        }
        drop(seen);
        let mut keep = keep.into_iter();
        reference.retain(|_| keep.next().unwrap_or(false));

        assert_eq!(projection(&actual), projection(&reference));
    }

    /// A shape the cheap decode cannot confirm falls back to the full parser,
    /// so its diagnostic is unchanged.
    #[test]
    fn key_pre_pass_falls_back_to_the_full_parser() {
        let documents = raws(vec![json!({
            "schema": "dynamo.request.trace.v1",
            "event_type": "request_end",
            "event_time_unix_ms": 1_000,
            "agent_context": {"session_id": "a"},
            "request": {"request_id": 7}
        })]);
        assert_eq!(cheap_request_end_key(&documents[0]), None);
        let error = collect_records(documents).unwrap_err();
        assert!(
            format!("{error}").contains("request.request_id must be a string"),
            "{error}"
        );

        // A `null` top-level schema is not the same as an absent one:
        // `unwrap_sink_envelope` keeps the top-level object, so the full parser
        // rejects it. The cheap shape must not unwrap the envelope and accept
        // it as a duplicate.
        let documents = raws(vec![json!({
            "schema": null,
            "event": {
                "schema": "dynamo.request.trace.v1",
                "event_type": "request_end",
                "event_time_unix_ms": 1_000,
                "agent_context": {"session_id": "a"},
                "request": {"request_id": "r0"}
            }
        })]);
        assert_eq!(cheap_request_end_key(&documents[0]), None);
        assert!(collect_records(documents).is_err());
    }

    /// The scanner stops as soon as the identity is complete, so a request body
    /// far larger than the scan limit still classifies when the key is early.
    #[test]
    fn key_pre_pass_stops_before_a_large_request_body() {
        let mut line = String::from(
            r#"{"schema":"dynamo.request.trace.v1","event_type":"request_end","agent_context":{"session_id":"a"},"request":{"request_id":"r0","replay":{"input_sequence_hashes":["#,
        );
        line.push_str(&vec!["1"; 20_000].join(","));
        line.push_str("]}}}");
        let raw = RawValue::from_string(line).unwrap();
        assert_eq!(cheap_request_end_key(&raw), Some(("a", "r0")));
    }

    /// A key beyond the scan limit is declined, not misread: the line still
    /// takes the full parser and is deduplicated by it.
    #[test]
    fn key_pre_pass_declines_a_key_beyond_the_scan_limit() {
        let padding = "x".repeat(KEY_SCAN_LIMIT + 1);
        let line = format!(
            r#"{{"schema":"dynamo.request.trace.v1","padding":"{padding}","event_type":"request_end","event_time_unix_ms":1000,"agent_context":{{"session_id":"a"}},"request":{{"request_id":"r0","input_tokens":16,"output_tokens":1,"request_received_ms":1000,"total_time_ms":0.0}}}}"#
        );
        let raw = RawValue::from_string(line).unwrap();
        assert_eq!(cheap_request_end_key(&raw), None);
        let documents = vec![
            RawValue::from_string(raw.get().to_string()).unwrap(),
            RawValue::from_string(raw.get().to_string()).unwrap(),
        ];
        assert_eq!(collect_records(documents).unwrap().len(), 1);
    }

    /// An escaped key value is declined rather than returned unescaped.
    #[test]
    fn key_pre_pass_declines_an_escaped_value() {
        let raw = RawValue::from_string(
            "{\"schema\":\"dynamo.request.trace.v1\",\"event_type\":\"request_end\",\"agent_context\":{\"session_id\":\"a\\nb\"},\"request\":{\"request_id\":\"r0\"}}".to_string(),
        )
        .unwrap();
        assert!(
            raw.get().contains("\\n"),
            "the raw text keeps the escape: {}",
            raw.get()
        );
        assert_eq!(cheap_request_end_key(&raw), None);
    }

    /// A duplicate whose non-key body is invalid is not silently dropped: the
    /// pre-pass recognises the repeat but hands it to the full parser, so the
    /// diagnostic the full parser raises is preserved exactly.
    #[test]
    fn malformed_duplicate_keeps_the_full_parser_diagnostic() {
        for malformed in [
            {
                let mut record = fallback_record("a", "r0", 1_010, 16);
                record["request"]["input_tokens"] = json!("not-an-integer");
                record
            },
            {
                let mut record = fallback_record("a", "r0", 1_010, 16);
                record["event_source"] = json!("bogus");
                record
            },
            {
                let mut record = fallback_record("a", "r0", 1_010, 16);
                record["request"]["replay"] = json!({
                    "trace_block_size": 16,
                    "input_length": 16,
                    "input_sequence_hashes": [-1]
                });
                record
            },
        ] {
            let documents = raws(vec![fallback_record("a", "r0", 1_000, 16), malformed]);
            // The cheap shape must still recognise the repeat, so this test
            // exercises the pre-pass rather than its full-parse fallback.
            assert_eq!(
                cheap_request_end_key(&documents[1]),
                Some(("a", "r0")),
                "the malformed line must classify as a repeat of the first identity"
            );
            let expected = parse_record(&documents[1], 1).unwrap_err().to_string();
            let error = collect_records(documents).unwrap_err().to_string();
            assert_eq!(error, expected);
        }
    }

    fn prompt_token_ids(bundle: &GraphInputBundle, node_id: &str) -> Vec<u32> {
        let graph = &bundle.programs[0].profiling.graph;
        let store = bundle.segments.as_ref();
        let node = graph.nodes[node_id].as_llm().unwrap();
        let mut current = Some(node.program);
        let mut chain = Vec::new();
        while let Some(id) = current {
            chain.push(id);
            current = graph.programs.node(id).expect("compiled program").prefix;
        }
        let mut tokens = Vec::new();
        for item in chain
            .into_iter()
            .rev()
            .flat_map(|id| graph.programs.own_items(id).expect("compiled items"))
        {
            if let PromptItem::Seg(view) = item {
                let handle = store
                    .handles()
                    .find(|handle| store.node(*handle).and_then(|node| node.bytes) == Some(*view))
                    .expect("stored prompt message");
                tokens.extend(
                    store
                        .required_node(handle)
                        .unwrap()
                        .token_ids()
                        .expect("prompt token ids"),
                );
            }
        }
        tokens
    }

    fn inline_config(records: Vec<Value>) -> RecordedTraceInputConfig {
        RecordedTraceInputConfig {
            load: LoadConfig::new(DatasetSource::Inline(Value::Array(records))),
            root_limit: None,
            max_context_length: None,
            max_osl: None,
            idle_gap_cap_seconds: Some(60.0),
            prompt_corpus: PromptCorpus::Sonnet,
            content_root_seed: 42,
            window_size: None,
            suppress_preparation_timing: false,
            weka_nested_timestamp_basis: None,
        }
    }

    fn fallback_record(session: &str, request_id: &str, start_ms: i64, input: i64) -> Value {
        json!({
            "schema": "dynamo.request.trace.v1",
            "event_type": "request_end",
            "event_time_unix_ms": start_ms,
            "agent_context": {"session_id": session},
            "request": {
                "request_id": request_id,
                "input_tokens": input,
                "output_tokens": 1,
                "request_received_ms": start_ms,
                "total_time_ms": 0
            }
        })
    }

    #[tokio::test]
    async fn inline_tree_lowers_headers_partial_tail_and_streaming() {
        let records = vec![
            json!({
                "schema": "dynamo.request.trace.v1", "event_type": "request_end",
                "event_time_unix_ms": 1000,
                "agent_context": {"session_id": "root"},
                "request": {"request_id": "r0", "model": "m", "input_tokens": 21,
                    "output_tokens": 0, "ttft_ms": 0, "request_received_ms": 500,
                    "replay": {"trace_block_size": 16, "input_length": 21,
                        "input_sequence_hashes": [1, 999]}}
            }),
            json!({
                "schema": "dynamo.request.trace.v1", "event_type": "request_end",
                "event_time_unix_ms": 1300,
                "agent_context": {"session_id": "child", "parent_session_id": "root"},
                "request": {"request_id": "c0", "input_tokens": 7, "output_tokens": 4,
                    "request_received_ms": 900}
            }),
        ];
        let config = RecordedTraceInputConfig {
            load: LoadConfig::new(DatasetSource::Inline(Value::Array(records))),
            root_limit: None,
            max_context_length: None,
            max_osl: None,
            idle_gap_cap_seconds: Some(60.0),
            prompt_corpus: PromptCorpus::Sonnet,
            content_root_seed: 42,
            window_size: None,
            suppress_preparation_timing: false,
            weka_nested_timestamp_basis: None,
        };
        let bundle = compile_dynamo_trace_input(config, &TiktokenTokenizer::builtin())
            .await
            .unwrap();
        let graph = &bundle.programs[0].profiling.graph;
        assert!(graph.nodes["root:0"].as_llm().unwrap().streaming);
        assert_eq!(graph.nodes["root:0"].as_llm().unwrap().max_tokens, Some(1));
        let expected_tokenizer = TiktokenTokenizer::builtin();
        let expected_owned =
            CorpusContentSynthesizer::build_owned(&expected_tokenizer, PromptCorpus::Sonnet, 42)
                .unwrap();
        let mut expected_content = expected_owned.as_synthesizer();
        let mut expected = expected_content.block_tokens(&[1], 16, None).unwrap();
        expected.extend(expected_content.tail_tokens(5, "root:root:0:partial_tail"));
        assert_eq!(prompt_token_ids(&bundle, "root:0"), expected);
        // `dynamo_trace` lowers with `emit_prefix_cache_blocks: false`: no
        // emitted artifact and no metric reads the ideal prefix-cache totals for
        // this format, so the pass is skipped and the metadata keys are absent.
        // A format that starts emitting them again must change this assertion.
        assert!(
            !graph.nodes["root:0"]
                .as_llm()
                .unwrap()
                .metadata
                .contains_key("theoretical_prefix_cache_total_blocks"),
            "dynamo_trace must not stamp prefix-cache block totals"
        );
        assert_eq!(
            graph.nodes["child:0"].as_llm().unwrap().metadata["dynamo"]["small_prompt"],
            true
        );
    }

    /// `dynamo_trace` lowers each tree from a serial (non-rayon) caller, which
    /// selects the bounded content pool; a rayon-worker caller skips that pool
    /// and keeps the standard fan-out. Both routes must emit identical
    /// programs. Each tree has four requests with sub-block outputs, so the
    /// response pass has four jobs (more than one chunk on any pool of two or
    /// more workers) and zero synthesis units: only the `units` clause of the
    /// small-pass gate in `run_parallel_in_pool` can inline it.
    ///
    /// This is an equivalence test and cannot detect removal of that gate: the
    /// inline and fan-out forms are byte-identical by design. The gate's
    /// behavior is pinned by fork counts in the recorded-trace test
    /// `production_emitter_gates_on_computed_units_and_selected_pool`. What this
    /// test adds is that the serial-caller route is exercised on a host where
    /// the bounded pool exists, and it fails (rather than passing vacuously)
    /// where that pool is unavailable. It measures no cost or speedup.
    #[test]
    fn small_trees_through_bounded_pool_match_rayon_worker_fanout() {
        use crate::dataset::rayon_width::{RayonSharedWidth, rayon_shared_width_from_env};

        fn record(tree: i64, node: i64) -> Value {
            let session = if node == 0 {
                json!({"session_id": format!("tree-{tree:02}")})
            } else {
                json!({
                    "session_id": format!("tree-{tree:02}-c{node}"),
                    "parent_session_id": format!("tree-{tree:02}")
                })
            };
            json!({
                "schema": "dynamo.request.trace.v1",
                "event_type": "request_end",
                "event_time_unix_ms": 1_000 + tree * 10 + node,
                "agent_context": session,
                "request": {
                    "request_id": format!("r{node}"), "input_tokens": 48, "output_tokens": 8,
                    "request_received_ms": 500 + tree * 10 + node,
                    "replay": {
                        "trace_block_size": 16,
                        "input_length": 48,
                        "input_sequence_hashes": [1, 2, 100 + tree * 10 + node]
                    }
                }
            })
        }
        fn small_tree_records() -> Vec<Value> {
            (0..24)
                .flat_map(|tree| (0..4).map(move |node| record(tree, node)))
                .collect()
        }
        fn compile_on_current_thread() -> Vec<Value> {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            let bundle = runtime
                .block_on(compile_dynamo_trace_input(
                    inline_config(small_tree_records()),
                    &TiktokenTokenizer::builtin(),
                ))
                .unwrap();
            assert_eq!(bundle.programs.len(), 24);
            for program in &bundle.programs {
                assert_eq!(program.profiling.graph.nodes.len(), 4);
            }
            bundle
                .programs
                .iter()
                .map(|program| serde_json::to_value(program).unwrap())
                .collect()
        }

        // The bounded content pool exists only at width >= 2: at least two
        // available CPUs and no rayon pin below two. Without it the serial
        // caller keeps the serial fan-out and this test would compare a route with
        // itself, so require it instead of passing vacuously.
        let cpus = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
        let pinned_below_two = matches!(
            rayon_shared_width_from_env(),
            RayonSharedWidth::Pinned(pin) if pin < 2
        );
        assert!(
            cpus >= 2 && !pinned_below_two,
            "the bounded content pool is unavailable on this host ({cpus} CPUs, \
             pinned below two: {pinned_below_two}); this test needs it"
        );
        assert!(
            rayon::current_thread_index().is_none(),
            "the serial caller must not be a rayon worker"
        );
        let serial_caller = compile_on_current_thread();
        let rayon_worker = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap()
            .install(|| {
                assert!(rayon::current_thread_index().is_some());
                compile_on_current_thread()
            });
        assert_eq!(serial_caller, rayon_worker);
    }

    #[tokio::test]
    async fn request_end_without_optional_request_payload_lowers_as_fallback_turn() {
        let config = RecordedTraceInputConfig {
            load: LoadConfig::new(DatasetSource::Inline(json!([{
                "schema": "dynamo.request.trace.v1",
                "event_type": "request_end",
                "event_time_unix_ms": 1000,
                "agent_context": {"session_id": "root"},
                "request": null
            }]))),
            root_limit: None,
            max_context_length: None,
            max_osl: None,
            idle_gap_cap_seconds: Some(60.0),
            prompt_corpus: PromptCorpus::Sonnet,
            content_root_seed: 42,
            window_size: None,
            suppress_preparation_timing: false,
            weka_nested_timestamp_basis: None,
        };

        let bundle = compile_dynamo_trace_input(config, &TiktokenTokenizer::builtin())
            .await
            .expect("request is optional in the Dynamo v1 trace schema");
        let node = bundle.programs[0].profiling.graph.nodes["root:0"]
            .as_llm()
            .unwrap();
        assert_eq!(node.max_tokens, Some(1));
        assert_eq!(node.metadata["input_tokens"], 1);
        assert_eq!(node.metadata["expected"]["input_tokens"], Value::Null);
        assert_eq!(node.metadata["expected"]["output_tokens"], Value::Null);
        assert_eq!(node.metadata["virtual_hash_fallback"], true);
    }

    #[test]
    fn virtual_hashes_follow_global_start_order_and_do_not_resurrect_after_shrink() {
        let mut child = fallback_record("b", "b0", 1_000, 16);
        child["agent_context"]["parent_session_id"] = json!("a");
        let records = vec![
            fallback_record("a", "a0", 0, 32),
            child,
            fallback_record("a", "a1", 2_000, 16),
            fallback_record("a", "a2", 3_000, 32),
        ];
        let chains = build_chains(collect_records(raws(records)).unwrap()).unwrap();
        let requests = build_tree_requests(&chains, &["a".into(), "b".into()], 16).unwrap();
        let hashes = requests
            .iter()
            .map(|request| {
                (
                    request.node_id.as_str(),
                    request
                        .hash_ids
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>(),
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(
            hashes,
            [
                ("a:0", vec!["-1".into(), "-2".into()]),
                ("b:0", vec!["-3".into()]),
                ("a:1", vec!["-1".into()]),
                ("a:2", vec!["-1".into(), "-4".into()]),
            ]
        );
    }

    #[tokio::test]
    async fn mixed_block_sizes_fail_even_when_selection_would_hide_one_tree() {
        let mut first = fallback_record("a", "a0", 0, 16);
        first["request"]["replay"] = json!({
            "trace_block_size": 16,
            "input_length": 16,
            "input_sequence_hashes": [1]
        });
        let mut hidden = fallback_record("z", "z0", 1, 32);
        hidden["request"]["replay"] = json!({
            "trace_block_size": 32,
            "input_length": 32,
            "input_sequence_hashes": [2]
        });
        let mut config = inline_config(vec![first, hidden]);
        config.root_limit = Some(1);
        let error = compile_dynamo_trace_input(config, &TiktokenTokenizer::builtin())
            .await
            .err()
            .expect("mixed block sizes must fail before selected-tree build");
        assert!(error.to_string().contains("mixes replay block sizes"));
    }

    #[test]
    fn first_non_self_parent_from_any_event_is_the_single_tree_authority() {
        let records = vec![
            json!({
                "schema": "dynamo.request.trace.v1", "event_type": "tool_start",
                "event_time_unix_ms": 0,
                "agent_context": {
                    "session_id": "child", "parent_trajectory_id": "root"
                },
                "tool": {"tool_call_id": "t", "tool_class": "shell"}
            }),
            fallback_record("child", "c0", 1, 16),
            fallback_record("root", "r0", 0, 16),
            json!({
                "schema": "dynamo.request.trace.v1", "event_type": "tool_start",
                "event_time_unix_ms": 2,
                "agent_context": {
                    "session_id": "child", "parent_trajectory_id": "other"
                },
                "tool": {"tool_call_id": "t2", "tool_class": "shell"}
            }),
        ];
        let chains = build_chains(collect_records(raws(records)).unwrap()).unwrap();
        assert_eq!(chains["child"].parent.as_deref(), Some("root"));
        let trees = select_trees(&chains, None, None).unwrap();
        assert_eq!(
            trees,
            [("root".into(), vec!["child".into(), "root".into()])]
        );
    }

    #[test]
    fn authoritative_self_trajectory_does_not_use_fallback_parent() {
        let mut child = fallback_record("child", "c0", 1, 16);
        child["agent_context"] = json!({
            "session_id": "child",
            "parent_trajectory_id": "child",
            "parent_session_id": "root"
        });
        let records = vec![fallback_record("root", "r0", 0, 16), child];
        let chains = build_chains(collect_records(raws(records)).unwrap()).unwrap();
        assert_eq!(chains["child"].parent, None);
        assert_eq!(
            select_trees(&chains, None, None).unwrap(),
            [
                ("child".into(), vec!["child".into()]),
                ("root".into(), vec!["root".into()]),
            ]
        );
    }

    #[test]
    fn all_context_rejected_trees_report_the_smallest_peak() {
        let records = vec![
            fallback_record("larger", "l0", 0, 120),
            fallback_record("smaller", "s0", 1, 40),
        ];
        let chains = build_chains(collect_records(raws(records)).unwrap()).unwrap();
        let error = select_trees(&chains, None, Some(20))
            .expect_err("every session tree exceeds the context cap");
        assert!(
            error.0.contains("No eligible traces in Dynamo selection after filter-then-cap (scanned 2, --max-context-length=20"),
            "{}",
            error.0
        );
        assert!(
            error.0.contains("Smallest trace requires 41 tokens; raise --max-context-length to at least that (e.g. --max-context-length 41) to admit any trace."),
            "{}",
            error.0
        );
    }

    #[test]
    fn zero_recorded_output_charges_the_emitted_one_token_against_the_cap() {
        // A recorded `output_tokens: 0` is emitted as `max_tokens: 1`
        // (`Turn.max_tokens` is `ge=1`), so the peak-context filter must charge
        // the same one token the wire request will carry. A 20-token prompt
        // with a zero recorded output peaks at 21 and must be rejected at a cap
        // of 20; the 19-token prompt is the fitting control that must still be
        // admitted, proving the boundary is exactly the emitted request size.
        let zero_output = json!({
            "schema": "dynamo.request.trace.v1", "event_type": "request_end",
            "event_time_unix_ms": 1,
            "agent_context": {"session_id": "zero-out"},
            "request": {"request_id": "z0", "input_tokens": 20, "output_tokens": 0,
                "request_received_ms": 1, "total_time_ms": 0}
        });
        let fitting = json!({
            "schema": "dynamo.request.trace.v1", "event_type": "request_end",
            "event_time_unix_ms": 2,
            "agent_context": {"session_id": "fits"},
            "request": {"request_id": "f0", "input_tokens": 19, "output_tokens": 0,
                "request_received_ms": 2, "total_time_ms": 0}
        });
        let chains =
            build_chains(collect_records(raws(vec![zero_output, fitting])).unwrap()).unwrap();
        let selected =
            select_trees(&chains, None, Some(20)).expect("the 19+1 trace still fits the cap");
        assert_eq!(
            selected,
            [("fits".into(), vec!["fits".into()])],
            "a 20-token prompt with an emitted 1-token output peaks at 21 and must be rejected"
        );
        // The smallest rejected tree reports the emitted charge: the 19-token
        // prompt plus its emitted 1-token output peaks at 20, not the recorded 19.
        let error =
            select_trees(&chains, None, Some(19)).expect_err("both trees exceed a 19-token cap");
        assert!(
            error.0.contains("Smallest trace requires 20 tokens"),
            "{}",
            error.0
        );
    }

    #[test]
    fn tool_only_session_scope_is_dropped_before_node_id_validation() {
        let records = vec![
            json!({
                "schema": "dynamo.request.trace.v1", "event_type": "tool_start",
                "event_time_unix_ms": 0,
                "agent_context": {"session_id": "tool:only"},
                "tool": {"tool_call_id": "t", "tool_class": "shell"}
            }),
            fallback_record("root", "r0", 1, 16),
        ];
        let chains = build_chains(collect_records(raws(records)).unwrap()).unwrap();
        assert_eq!(
            chains.keys().map(String::as_str).collect::<Vec<_>>(),
            ["root"]
        );
    }

    /// Build one chain of `depth` sessions named `s0` (root) .. `s{depth-1}`,
    /// each session parented by the one before it.
    pub(super) fn parent_chain(depth: usize) -> BTreeMap<String, SessionChain> {
        let records = (0..depth)
            .map(|index| {
                let mut record = fallback_record(&format!("s{index}"), &format!("r{index}"), 1, 16);
                if index > 0 {
                    record["agent_context"]["parent_session_id"] = json!(format!("s{}", index - 1));
                }
                record
            })
            .collect::<Vec<_>>();
        build_chains(collect_records(raws(records)).unwrap()).unwrap()
    }

    /// The depth guard's boundary is the chain length itself: a chain of exactly
    /// `max_depth` sessions is admitted and one more session is refused. This is
    /// the whole guard — there is no separate "depth 1" pre-check, because the
    /// caller has already rejected an explicit zero and a root's depth is 1.
    #[test]
    fn forest_depth_guard_admits_the_limit_and_refuses_one_past_it() {
        let chains = parent_chain(4);
        validate_forest_depth(&chains, 4).expect("a chain of exactly four sessions is admitted");

        let error = validate_forest_depth(&chains, 3)
            .expect_err("a chain of four sessions exceeds a limit of three");
        assert!(
            error
                .0
                .contains("Dynamo session \"s3\" exceeds maximum subagent depth 3"),
            "{}",
            error.0
        );

        // The deepest session is the one refused, not the root: a limit of one
        // admits only the lone root's own tree, so every child is over budget.
        assert!(
            validate_forest_depth(&parent_chain(1), 1).is_ok(),
            "a lone root is depth one and fits a limit of one"
        );
        assert!(
            validate_forest_depth(&parent_chain(2), 1).is_err(),
            "one parent link is depth two and exceeds a limit of one"
        );
    }

    /// A parent cycle is refused before `select_trees` walks it to a root, which
    /// would otherwise loop forever.
    #[test]
    fn forest_parent_cycle_is_refused() {
        let mut first = fallback_record("a", "a0", 1, 16);
        first["agent_context"]["parent_session_id"] = json!("b");
        let mut second = fallback_record("b", "b0", 2, 16);
        second["agent_context"]["parent_session_id"] = json!("a");
        let chains = build_chains(collect_records(raws(vec![first, second])).unwrap()).unwrap();
        let error = validate_forest_depth(&chains, 16).expect_err("a parent cycle is refused");
        assert!(error.0.contains("parent cycle includes"), "{}", error.0);
    }
}

#[cfg(test)]
mod dynamo_max_subagent_depth_env_tests {
    use super::tests::parent_chain;
    use super::*;

    #[test]
    fn unset_falls_back_to_default_of_sixteen() {
        // The depth is read at each call by the loader path. Each case runs in
        // a child, as the zero-value sibling already does, so no in-process
        // mutex serializes them.
        if aiperf_test_support::isolation::ran_in_child(
            concat!(module_path!(), "::unset_falls_back_to_default_of_sixteen"),
            &[(DYNAMO_MAX_SUBAGENT_DEPTH_ENV, None)],
        ) {
            return;
        }
        assert_eq!(dynamo_max_subagent_depth_from_environment(), 16);
    }

    #[test]
    fn valid_value_is_parsed() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(module_path!(), "::valid_value_is_parsed"),
            &[(DYNAMO_MAX_SUBAGENT_DEPTH_ENV, Some("4"))],
        ) {
            return;
        }
        assert_eq!(dynamo_max_subagent_depth_from_environment(), 4);
    }

    #[test]
    fn unparseable_value_falls_back_to_default() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(module_path!(), "::unparseable_value_falls_back_to_default"),
            &[(DYNAMO_MAX_SUBAGENT_DEPTH_ENV, Some("not-a-number"))],
        ) {
            return;
        }
        assert_eq!(dynamo_max_subagent_depth_from_environment(), 16);
    }

    /// An explicit zero is the reachable refusal for a too-small limit: the env
    /// wrapper rejects it before the depth walk, which is why the walk itself
    /// carries no separate `depth == 1` pre-check.
    ///
    /// Runs in a fresh child process with the variable set there. An in-process
    /// guard would only serialize the tests in this module, but `validate_forest`
    /// is also called from the loader tests, which never take that guard;
    /// setting the process-wide variable to zero in-process would make a
    /// concurrent loader observe `max_depth == 0` and fail. The child confines
    /// the mutation to a process no other test shares.
    #[test]
    fn explicit_zero_depth_is_refused_before_the_walk() {
        use aiperf_test_support::isolation::ran_in_child;
        let name = concat!(
            module_path!(),
            "::explicit_zero_depth_is_refused_before_the_walk"
        );
        if ran_in_child(name, &[(DYNAMO_MAX_SUBAGENT_DEPTH_ENV, Some("0"))]) {
            return;
        }
        // A walk-first implementation must encounter a real parent edge;
        // even without debug assertions it cannot pass the positivity message.
        let chains = parent_chain(2);
        let error = validate_forest(&chains).expect_err("an explicit zero depth is invalid");
        assert!(error.0.contains("must be positive"), "{}", error.0);
    }
}
