// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded normalization of Hermès traces and EXO conversion manifests.

use std::collections::HashSet;
use std::fmt;
use std::io::{Cursor, Read, Write};
use std::ops::Deref;
use std::path::Path;
use std::sync::Arc;

use serde_json::{Map, Value};
use zip::ZipArchive;

use super::discovery::{
    AcquiredHermesSource, AcquiredHermesSourceFile, AcquisitionLimits, RecordedAgentInputError,
    acquire_hermes_exo_recordings, acquire_hermes_replay_source,
};
use aiperf_core::fsio::compression::FrameEncoding;

const HERMES_TRACE_FORMAT: &str = "hermes-v2026.5.16-trace";
const EXO_MANIFEST_FORMAT: &str = "EXO-hermes-sanity-checks-conversion-1.0";
const EXO_TIMING_SOURCE: &str = "EXO-hermes-sanity-checks";

/// Filename suffix an EXO manifest recording declares for `compression`.
///
/// The EXO contract pairs each `output_compression` value with one suffix, and
/// the manifest's inventory must agree with it. This is EXO naming, not frame
/// identification, so it stays here rather than beside the magic table.
fn exo_recording_suffix(compression: FrameEncoding) -> &'static str {
    match compression {
        FrameEncoding::Gzip => ".json.gz",
        FrameEncoding::Zstd => ".json.zst",
        FrameEncoding::None => ".json",
    }
}

/// The source-side timing facts for one request.
#[derive(Clone, Debug, PartialEq)]
pub struct HermesSourceTiming {
    pub prefill_s: f64,
    pub decode_s: f64,
}

/// Hermès/EXO facts retained for artifact provenance but never used as execution authority.
#[derive(Clone, Debug, PartialEq)]
pub struct HermesSourceProvenance {
    pub source_name: Arc<str>,
    pub config: Arc<str>,
    pub model: Arc<str>,
    pub hardware: Arc<str>,
    pub engine: Arc<str>,
    pub harness: Arc<str>,
    pub task_id: Arc<str>,
    pub trial: u64,
    pub score: Option<f64>,
    pub speculative: Option<Arc<str>>,
    pub tools: Arc<[Value]>,
    pub totals: Arc<Value>,
    pub output_message: Arc<Value>,
    pub prompt_tokens: u64,
    pub uncached_prompt_tokens: u64,
}

/// A prefix view into one immutable per-trace message arena.
#[derive(Clone)]
pub struct HermesMessageHistory {
    messages: Arc<[Value]>,
    end: usize,
}

impl HermesMessageHistory {
    fn new(messages: Arc<[Value]>, end: usize) -> Self {
        Self { messages, end }
    }
}

impl AsRef<[Value]> for HermesMessageHistory {
    fn as_ref(&self) -> &[Value] {
        &self.messages[..self.end]
    }
}

impl Deref for HermesMessageHistory {
    type Target = [Value];

    fn deref(&self) -> &Self::Target {
        self.as_ref()
    }
}

impl fmt::Debug for HermesMessageHistory {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.as_ref().fmt(formatter)
    }
}

impl PartialEq for HermesMessageHistory {
    fn eq(&self, other: &Self) -> bool {
        self.as_ref() == other.as_ref()
    }
}

impl PartialEq<Vec<Value>> for HermesMessageHistory {
    fn eq(&self, other: &Vec<Value>) -> bool {
        self.as_ref() == other.as_slice()
    }
}

/// Digest of one acquired source object, before any decompression or normalization.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HermesSourceDigest {
    pub source_name: String,
    pub blake3: String,
}

/// One canonical request reconstructed from a recorded Hermès turn.
#[derive(Clone, Debug, PartialEq)]
pub struct ValidatedHermesReplayCall {
    pub messages: HermesMessageHistory,
    pub recorded_completion_tokens: u64,
    pub trace_identity: Arc<str>,
    pub source_timing: HermesSourceTiming,
    pub source_provenance: HermesSourceProvenance,
    pub request_only: bool,
}

/// Complete direct-replay corpus, in deterministic source and turn order.
#[derive(Clone, Debug, PartialEq)]
pub struct ValidatedHermesReplayCorpus {
    pub calls: Vec<ValidatedHermesReplayCall>,
    pub source_format: String,
    pub exo_manifest_digest: Option<String>,
    pub source_digests: Vec<HermesSourceDigest>,
}

#[derive(Debug)]
struct ExoManifest {
    compression: FrameEncoding,
    recordings: Vec<ExoManifestEntry>,
}

#[derive(Debug)]
struct ExoManifestEntry {
    recording: String,
    source: String,
    config: String,
    hardware: String,
    engine: String,
    speculative: Option<String>,
    harness: String,
    task_id: String,
    trial: u64,
    score: Option<f64>,
    model_calls: u64,
    prompt_tokens_peak: u64,
    completion_tokens: u64,
    recorded_total_s: f64,
}

struct NormalizationBudget {
    calls: usize,
    messages: usize,
    bytes: usize,
    limits: AcquisitionLimits,
}

impl NormalizationBudget {
    fn new(limits: AcquisitionLimits) -> Self {
        Self {
            calls: 0,
            messages: 0,
            bytes: 0,
            limits,
        }
    }

    fn charge_call(
        &mut self,
        message_count: usize,
        normalized_bytes: usize,
        path: &Path,
    ) -> Result<(), RecordedAgentInputError> {
        self.calls = checked_normalized_add(self.calls, 1, path, "call")?;
        if self.calls > self.limits.max_normalized_calls {
            return Err(normalized_limit_error(path, "call count"));
        }
        self.messages =
            checked_normalized_add(self.messages, message_count, path, "message count")?;
        if self.messages > self.limits.max_normalized_messages {
            return Err(normalized_limit_error(path, "message count"));
        }
        self.charge_bytes(normalized_bytes, path)
    }

    fn charge_bytes(&mut self, bytes: usize, path: &Path) -> Result<(), RecordedAgentInputError> {
        self.bytes = checked_normalized_add(self.bytes, bytes, path, "byte count")?;
        if self.bytes > self.limits.max_normalized_bytes {
            return Err(normalized_limit_error(path, "byte size"));
        }
        Ok(())
    }
}

fn checked_normalized_add(
    total: usize,
    next: usize,
    path: &Path,
    label: &str,
) -> Result<usize, RecordedAgentInputError> {
    total.checked_add(next).ok_or_else(|| {
        RecordedAgentInputError(format!(
            "{}: Hermès normalized {label} overflow",
            path.display()
        ))
    })
}

fn normalized_limit_error(path: &Path, label: &str) -> RecordedAgentInputError {
    RecordedAgentInputError(format!(
        "{}: Hermès normalized output exceeds {label} limit",
        path.display()
    ))
}

struct CountingWriter(usize);

impl Write for CountingWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0 = self
            .0
            .checked_add(bytes.len())
            .ok_or_else(|| std::io::Error::other("JSON size overflow"))?;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn encoded_json_size(value: &Value, path: &Path) -> Result<usize, RecordedAgentInputError> {
    let mut writer = CountingWriter(0);
    serde_json::to_writer(&mut writer, value).map_err(|error| {
        RecordedAgentInputError(format!(
            "{}: cannot measure normalized Hermès JSON: {error}",
            path.display()
        ))
    })?;
    Ok(writer.0)
}

/// Discover and normalize a Hermès v2026.5.16 trace source or EXO conversion manifest.
pub fn discover_hermes_request_replay_input(
    replay_root: Option<&Path>,
    source: &Path,
) -> Result<ValidatedHermesReplayCorpus, RecordedAgentInputError> {
    discover_hermes_request_replay_input_with_limits(
        replay_root,
        source,
        AcquisitionLimits::default(),
    )
}

pub(super) fn discover_hermes_request_replay_input_with_limits(
    replay_root: Option<&Path>,
    source: &Path,
    limits: AcquisitionLimits,
) -> Result<ValidatedHermesReplayCorpus, RecordedAgentInputError> {
    match acquire_hermes_replay_source(replay_root, source, limits)? {
        AcquiredHermesSource::Files { files, root } => {
            discover_hermes_files(root.as_ref(), source, files, limits)
        }
        AcquiredHermesSource::Archive { path, bytes } => {
            let files = read_hermes_zip(&path, bytes, limits)?;
            discover_direct_hermes_files(files, limits)
        }
    }
}

fn discover_hermes_files(
    root: Option<&super::discovery::AcquisitionRoot>,
    source: &Path,
    files: Vec<AcquiredHermesSourceFile>,
    limits: AcquisitionLimits,
) -> Result<ValidatedHermesReplayCorpus, RecordedAgentInputError> {
    if files.len() == 1 && is_exo_manifest(&files[0])? {
        let root = root.ok_or_else(|| {
            RecordedAgentInputError(format!(
                "{}: replay_root is required for an EXO conversion manifest",
                source.display()
            ))
        })?;
        if files[0].bytes.len() > limits.max_manifest_source_bytes {
            return Err(RecordedAgentInputError(format!(
                "{}: EXO manifest exceeds acquisition size limit",
                files[0].path.display()
            )));
        }
        let manifest = parse_exo_manifest(&files[0])?;
        let manifest_relative_path = files[0].root_relative_path.as_deref().ok_or_else(|| {
            RecordedAgentInputError(format!(
                "{}: EXO manifest is not anchored beneath replay_root",
                files[0].path.display()
            ))
        })?;
        let recording_paths = manifest
            .recordings
            .iter()
            .map(|entry| entry.recording.clone())
            .collect::<Vec<_>>();
        let recordings = acquire_hermes_exo_recordings(
            root,
            manifest_relative_path,
            &recording_paths,
            manifest.compression,
            limits,
        )?;
        return discover_exo_recordings(recordings, &files[0], manifest, limits);
    }
    if files
        .iter()
        .map(is_exo_manifest)
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .any(|is_manifest| is_manifest)
    {
        return Err(RecordedAgentInputError(
            "EXO conversion manifest is ambiguous with Hermès trace candidates".into(),
        ));
    }
    discover_direct_hermes_files(files, limits)
}

fn discover_direct_hermes_files(
    files: Vec<AcquiredHermesSourceFile>,
    limits: AcquisitionLimits,
) -> Result<ValidatedHermesReplayCorpus, RecordedAgentInputError> {
    let mut files = files;
    files.sort_by(|left, right| left.normalized_name.cmp(&right.normalized_name));
    let mut calls = Vec::new();
    let mut identities = HashSet::new();
    let mut source_digests = Vec::with_capacity(files.len());
    let mut budget = NormalizationBudget::new(limits);
    for file in files {
        let trace_calls = normalize_hermes_trace(&file, &mut budget)?;
        let trace_identity = trace_calls
            .first()
            .ok_or_else(|| {
                RecordedAgentInputError(format!(
                    "{}: Hermès trace contains no replay calls",
                    file.path.display()
                ))
            })?
            .trace_identity
            .to_string();
        if !identities.insert(trace_identity.clone()) {
            return Err(RecordedAgentInputError(format!(
                "{}: duplicate Hermès trace identity {trace_identity:?}",
                file.path.display()
            )));
        }
        source_digests.push(HermesSourceDigest {
            source_name: file.normalized_name.clone(),
            blake3: file.source_digest.clone(),
        });
        calls.extend(trace_calls);
    }
    finish_hermes_corpus(calls, None, source_digests)
}

fn normalize_hermes_trace(
    file: &AcquiredHermesSourceFile,
    budget: &mut NormalizationBudget,
) -> Result<Vec<ValidatedHermesReplayCall>, RecordedAgentInputError> {
    let value: Value = serde_json::from_slice(&file.bytes).map_err(|error| {
        RecordedAgentInputError(format!(
            "{}: invalid Hermès JSON: {error}",
            file.path.display()
        ))
    })?;
    let trace = required_object(&value, &file.path, "Hermès trace")?;
    reject_unknown_fields(
        trace,
        &[
            "config",
            "model",
            "hardware",
            "engine",
            "speculative",
            "spec",
            "harness",
            "task_id",
            "trial",
            "score",
            "tools",
            "turns",
            "totals",
        ],
        &file.path,
        "Hermès trace",
    )?;
    let config = required_string(trace, "config", &file.path, "Hermès trace")?;
    let model = required_string(trace, "model", &file.path, "Hermès trace")?;
    let hardware = required_string(trace, "hardware", &file.path, "Hermès trace")?;
    let engine = required_string(trace, "engine", &file.path, "Hermès trace")?;
    let harness = required_string(trace, "harness", &file.path, "Hermès trace")?;
    let task_id = required_string(trace, "task_id", &file.path, "Hermès trace")?;
    let trial = required_u64(trace, "trial", &file.path, "Hermès trace")?;
    let score = optional_nullable_f64(trace, "score", &file.path, "Hermès trace")?;
    if trace.contains_key("speculative") && trace.contains_key("spec") {
        return Err(RecordedAgentInputError(format!(
            "{}: Hermès trace cannot contain both speculative and spec",
            file.path.display()
        )));
    }
    let speculative = trace
        .get("speculative")
        .or_else(|| trace.get("spec"))
        .map(|value| {
            value
                .as_str()
                .filter(|value| !value.is_empty())
                .map(ToOwned::to_owned)
                .ok_or_else(|| {
                    RecordedAgentInputError(format!(
                        "{}: Hermès trace speculative mode must be a non-empty string",
                        file.path.display()
                    ))
                })
        })
        .transpose()?;
    let tools = required_array(trace, "tools", &file.path, "Hermès trace")?.clone();
    if !tools.iter().all(Value::is_object) {
        return Err(RecordedAgentInputError(format!(
            "{}: Hermès trace tools must contain objects",
            file.path.display()
        )));
    }
    let totals = trace
        .get("totals")
        .filter(|value| value.is_object())
        .cloned()
        .ok_or_else(|| {
            RecordedAgentInputError(format!(
                "{}: Hermès trace totals must be an object",
                file.path.display()
            ))
        })?;
    let totals_object = totals.as_object().ok_or_else(|| {
        RecordedAgentInputError(format!(
            "{}: Hermès trace totals must be an object",
            file.path.display()
        ))
    })?;
    validate_hermes_totals(totals_object, &file.path)?;
    let turns = required_array(trace, "turns", &file.path, "Hermès trace")?;
    if turns.is_empty() {
        return Err(RecordedAgentInputError(format!(
            "{}: Hermès trace turns must be non-empty",
            file.path.display()
        )));
    }
    if budget
        .calls
        .checked_add(turns.len())
        .is_none_or(|calls| calls > budget.limits.max_normalized_calls)
    {
        return Err(normalized_limit_error(&file.path, "call count"));
    }

    let trace_identity: Arc<str> = format!("{harness}:{task_id}:trial-{trial}").into();
    let mut history = Vec::new();
    let mut history_bytes = 0usize;
    struct Turn {
        history_end: usize,
        completion_tokens: u64,
        prompt_tokens: u64,
        uncached_prompt_tokens: u64,
        prefill_s: f64,
        decode_s: f64,
        output_message: Arc<Value>,
    }
    let mut normalized_turns = Vec::with_capacity(turns.len());
    let mut prompt_tokens_peak = 0u64;
    let mut uncached_prompt_tokens_total = 0u64;
    let mut completion_tokens_total = 0u64;
    let mut prefill_s_total = 0.0;
    let mut decode_s_total = 0.0;
    for (index, turn) in turns.iter().enumerate() {
        let turn = required_object(turn, &file.path, &format!("Hermès turn {index}"))?;
        reject_unknown_fields(
            turn,
            &[
                "turn",
                "prompt_tokens",
                "uncached_prompt_tokens",
                "completion_tokens",
                "input_messages",
                "output_message",
                "prefill_s",
                "decode_s",
            ],
            &file.path,
            &format!("Hermès turn {index}"),
        )?;
        let prompt_tokens = required_u64(turn, "prompt_tokens", &file.path, "Hermès turn")?;
        let uncached_prompt_tokens =
            required_u64(turn, "uncached_prompt_tokens", &file.path, "Hermès turn")?;
        let completion_tokens = required_u64(turn, "completion_tokens", &file.path, "Hermès turn")?;
        let prefill_s = required_nonnegative_f64(turn, "prefill_s", &file.path, "Hermès turn")?;
        let decode_s = required_nonnegative_f64(turn, "decode_s", &file.path, "Hermès turn")?;
        prompt_tokens_peak = prompt_tokens_peak.max(prompt_tokens);
        uncached_prompt_tokens_total = uncached_prompt_tokens_total
            .checked_add(uncached_prompt_tokens)
            .ok_or_else(|| {
                RecordedAgentInputError(format!(
                    "{}: Hermès uncached prompt token total overflow",
                    file.path.display()
                ))
            })?;
        completion_tokens_total = completion_tokens_total
            .checked_add(completion_tokens)
            .ok_or_else(|| {
                RecordedAgentInputError(format!(
                    "{}: Hermès completion token total overflow",
                    file.path.display()
                ))
            })?;
        prefill_s_total += prefill_s;
        decode_s_total += decode_s;
        if !prefill_s_total.is_finite() || !decode_s_total.is_finite() {
            return Err(RecordedAgentInputError(format!(
                "{}: Hermès timing total overflow",
                file.path.display()
            )));
        }
        let input_messages = required_array(turn, "input_messages", &file.path, "Hermès turn")?;
        if budget
            .messages
            .checked_add(history.len())
            .and_then(|messages| messages.checked_add(input_messages.len()))
            .is_none_or(|messages| messages > budget.limits.max_normalized_messages)
        {
            return Err(normalized_limit_error(&file.path, "message count"));
        }
        for message in input_messages {
            validate_message(message, &file.path, "Hermès turn input_messages")?;
            history_bytes = checked_normalized_add(
                history_bytes,
                encoded_json_size(message, &file.path)?,
                &file.path,
                "history byte count",
            )?;
            history.push(message.clone());
        }
        let output_message = turn.get("output_message").ok_or_else(|| {
            RecordedAgentInputError(format!(
                "{}: Hermès turn is missing output_message",
                file.path.display()
            ))
        })?;
        validate_message(output_message, &file.path, "Hermès turn output_message")?;
        let call_bytes = checked_normalized_add(
            history_bytes,
            encoded_json_size(output_message, &file.path)?,
            &file.path,
            "call byte count",
        )?;
        budget.charge_call(history.len(), call_bytes, &file.path)?;
        normalized_turns.push(Turn {
            history_end: history.len(),
            completion_tokens,
            prompt_tokens,
            uncached_prompt_tokens,
            prefill_s,
            decode_s,
            output_message: Arc::new(output_message.clone()),
        });
    }
    if required_u64(
        totals_object,
        "prompt_tokens_peak",
        &file.path,
        "Hermès totals",
    )? != prompt_tokens_peak
        || required_u64(
            totals_object,
            "uncached_prompt_tokens",
            &file.path,
            "Hermès totals",
        )? != uncached_prompt_tokens_total
        || required_u64(
            totals_object,
            "completion_tokens",
            &file.path,
            "Hermès totals",
        )? != completion_tokens_total
        || !float_matches(
            required_nonnegative_f64(totals_object, "prefill_s", &file.path, "Hermès totals")?,
            prefill_s_total,
        )
        || !float_matches(
            required_nonnegative_f64(totals_object, "decode_s", &file.path, "Hermès totals")?,
            decode_s_total,
        )
        || !float_matches(
            required_nonnegative_f64(totals_object, "total_s", &file.path, "Hermès totals")?,
            prefill_s_total + decode_s_total,
        )
    {
        return Err(RecordedAgentInputError(format!(
            "{}: Hermès totals disagree with turn facts",
            file.path.display()
        )));
    }
    let messages: Arc<[Value]> = history.into();
    let source_name: Arc<str> = file.normalized_name.clone().into();
    let config: Arc<str> = config.into();
    let model: Arc<str> = model.into();
    let hardware: Arc<str> = hardware.into();
    let engine: Arc<str> = engine.into();
    let harness: Arc<str> = harness.into();
    let task_id: Arc<str> = task_id.into();
    let speculative = speculative.map(Arc::from);
    let tools: Arc<[Value]> = tools.into();
    let totals = Arc::new(totals);
    let calls = normalized_turns
        .into_iter()
        .map(|turn| ValidatedHermesReplayCall {
            messages: HermesMessageHistory::new(messages.clone(), turn.history_end),
            recorded_completion_tokens: turn.completion_tokens,
            trace_identity: trace_identity.clone(),
            source_timing: HermesSourceTiming {
                prefill_s: turn.prefill_s,
                decode_s: turn.decode_s,
            },
            source_provenance: HermesSourceProvenance {
                source_name: source_name.clone(),
                config: config.clone(),
                model: model.clone(),
                hardware: hardware.clone(),
                engine: engine.clone(),
                harness: harness.clone(),
                task_id: task_id.clone(),
                trial,
                score,
                speculative: speculative.clone(),
                tools: tools.clone(),
                totals: totals.clone(),
                output_message: turn.output_message,
                prompt_tokens: turn.prompt_tokens,
                uncached_prompt_tokens: turn.uncached_prompt_tokens,
            },
            request_only: true,
        })
        .collect();
    Ok(calls)
}

fn is_exo_manifest(file: &AcquiredHermesSourceFile) -> Result<bool, RecordedAgentInputError> {
    let value: Value = serde_json::from_slice(&file.bytes).map_err(|error| {
        RecordedAgentInputError(format!("{}: invalid JSON: {error}", file.path.display()))
    })?;
    Ok(value
        .as_object()
        .and_then(|object| object.get("format"))
        .is_some_and(Value::is_string))
}

fn parse_exo_manifest(
    file: &AcquiredHermesSourceFile,
) -> Result<ExoManifest, RecordedAgentInputError> {
    let value: Value = serde_json::from_slice(&file.bytes).map_err(|error| {
        RecordedAgentInputError(format!(
            "{}: invalid EXO manifest JSON: {error}",
            file.path.display()
        ))
    })?;
    let object = required_object(&value, &file.path, "EXO manifest")?;
    reject_unknown_fields(
        object,
        &[
            "format",
            "source",
            "output_compression",
            "scanned",
            "converted",
            "filters",
            "recordings",
        ],
        &file.path,
        "EXO manifest",
    )?;
    let format = required_string(object, "format", &file.path, "EXO manifest")?;
    if format != EXO_MANIFEST_FORMAT {
        return Err(RecordedAgentInputError(format!(
            "{}: unsupported EXO manifest format {format:?}",
            file.path.display()
        )));
    }
    required_string(object, "source", &file.path, "EXO manifest")?;
    let compression =
        match required_string(object, "output_compression", &file.path, "EXO manifest")?.as_str() {
            "gzip" => FrameEncoding::Gzip,
            "zstd" => FrameEncoding::Zstd,
            "none" => FrameEncoding::None,
            other => {
                return Err(RecordedAgentInputError(format!(
                    "{}: unsupported EXO output_compression {other:?}",
                    file.path.display()
                )));
            }
        };
    let scanned = required_u64(object, "scanned", &file.path, "EXO manifest")?;
    let converted = required_u64(object, "converted", &file.path, "EXO manifest")?;
    let filters = required_object_value(object, "filters", &file.path, "EXO manifest")?;
    reject_unknown_fields(
        filters,
        &["config", "harness", "task_id", "trial", "limit"],
        &file.path,
        "EXO manifest filters",
    )?;
    for key in ["config", "harness", "task_id", "trial"] {
        validate_nullable_string_array(filters, key, &file.path, "EXO manifest filters")?;
    }
    match filters.get("limit") {
        Some(Value::Null) => {}
        Some(value) if value.as_u64().is_some_and(|value| value > 0) => {}
        _ => {
            return Err(RecordedAgentInputError(format!(
                "{}: EXO manifest filters limit must be null or a positive integer",
                file.path.display()
            )));
        }
    }
    let recordings = required_array(object, "recordings", &file.path, "EXO manifest")?;
    if recordings.is_empty() {
        return Err(RecordedAgentInputError(format!(
            "{}: EXO manifest recordings must be non-empty",
            file.path.display()
        )));
    }
    if usize::try_from(converted).ok() != Some(recordings.len()) || scanned < converted {
        return Err(RecordedAgentInputError(format!(
            "{}: EXO manifest inventory counts are inconsistent",
            file.path.display()
        )));
    }
    let recordings = recordings
        .iter()
        .enumerate()
        .map(|(index, recording)| {
            parse_exo_manifest_entry(recording, index, compression, &file.path)
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(ExoManifest {
        compression,
        recordings,
    })
}

fn discover_exo_recordings(
    files: Vec<AcquiredHermesSourceFile>,
    manifest: &AcquiredHermesSourceFile,
    manifest_dto: ExoManifest,
    limits: AcquisitionLimits,
) -> Result<ValidatedHermesReplayCorpus, RecordedAgentInputError> {
    if files.len() != manifest_dto.recordings.len() {
        return Err(RecordedAgentInputError(format!(
            "{}: EXO manifest inventory resolution is incomplete",
            manifest.path.display()
        )));
    }
    let mut calls = Vec::new();
    let mut identities = HashSet::new();
    let mut budget = NormalizationBudget::new(limits);
    let mut source_digests = Vec::with_capacity(files.len() + 1);
    source_digests.push(HermesSourceDigest {
        source_name: manifest.normalized_name.clone(),
        blake3: manifest.source_digest.clone(),
    });
    for (file, inventory) in files.into_iter().zip(manifest_dto.recordings.iter()) {
        validate_exo_recording(
            &file,
            inventory,
            manifest_dto.compression,
            &mut budget,
            &mut calls,
            &mut identities,
        )?;
        source_digests.push(HermesSourceDigest {
            source_name: file.normalized_name.clone(),
            blake3: file.source_digest.clone(),
        });
    }
    finish_hermes_corpus(
        calls,
        Some(blake3::hash(&manifest.bytes).to_hex().to_string()),
        source_digests,
    )
}

fn validate_exo_recording(
    file: &AcquiredHermesSourceFile,
    inventory: &ExoManifestEntry,
    compression: FrameEncoding,
    budget: &mut NormalizationBudget,
    calls: &mut Vec<ValidatedHermesReplayCall>,
    identities: &mut HashSet<String>,
) -> Result<(), RecordedAgentInputError> {
    let value: Value = serde_json::from_slice(&file.bytes).map_err(|error| {
        RecordedAgentInputError(format!(
            "{}: invalid converted EXO recording: {error}",
            file.path.display()
        ))
    })?;
    let recording = required_object(&value, &file.path, "converted EXO recording")?;
    reject_unknown_fields(
        recording,
        &[
            "format",
            "mini_version",
            "task",
            "metadata",
            "summary",
            "events",
            "trajectory",
        ],
        &file.path,
        "converted EXO recording",
    )?;
    if required_string(recording, "format", &file.path, "converted EXO recording")?
        != "mini-swe-agent-recording-1.0"
    {
        return Err(RecordedAgentInputError(format!(
            "{}: EXO manifest recording is not a converted Mini-SWE-Agent recording",
            file.path.display()
        )));
    }
    required_string(
        recording,
        "mini_version",
        &file.path,
        "converted EXO recording",
    )?;
    required_string(recording, "task", &file.path, "converted EXO recording")?;
    let metadata =
        required_object_value(recording, "metadata", &file.path, "converted EXO recording")?;
    reject_unknown_fields(
        metadata,
        &[
            "instance_id",
            "model_name",
            "benchmark",
            "source",
            "conversion",
            "tools",
        ],
        &file.path,
        "converted EXO metadata",
    )?;
    if required_string(metadata, "benchmark", &file.path, "converted EXO metadata")?
        != "EXO-hermes-sanity-checks"
    {
        return Err(exo_contract_error(
            &file.path,
            "benchmark marker is invalid",
        ));
    }
    let source = required_object_value(
        metadata,
        "source",
        &file.path,
        "converted EXO recording metadata",
    )?;
    if source.get("format").and_then(Value::as_str) != Some(HERMES_TRACE_FORMAT) {
        return Err(RecordedAgentInputError(format!(
            "{}: EXO recording does not identify the supported Hermès source format",
            file.path.display()
        )));
    }
    reject_unknown_fields(
        source,
        &[
            "project",
            "format",
            "path",
            "config",
            "hardware",
            "engine",
            "speculative",
            "harness",
            "task_id",
            "trial",
            "score",
            "totals",
        ],
        &file.path,
        "EXO recording source",
    )?;
    if required_string(source, "project", &file.path, "EXO recording source")? != "EXO" {
        return Err(exo_contract_error(
            &file.path,
            "source project marker is invalid",
        ));
    }
    let source_path = required_string(source, "path", &file.path, "EXO recording source")?;
    let config = required_string(source, "config", &file.path, "EXO recording source")?;
    let hardware = required_string(source, "hardware", &file.path, "EXO recording source")?;
    let engine = required_string(source, "engine", &file.path, "EXO recording source")?;
    let harness = required_string(source, "harness", &file.path, "EXO recording source")?;
    let task_id = required_string(source, "task_id", &file.path, "EXO recording source")?;
    let trial = required_u64(source, "trial", &file.path, "EXO recording source")?;
    let score = required_nullable_f64(source, "score", &file.path, "EXO recording source")?;
    let speculative =
        required_nullable_string(source, "speculative", &file.path, "EXO recording source")?;
    let model = required_string(
        metadata,
        "model_name",
        &file.path,
        "converted EXO recording metadata",
    )?;
    let tools = required_array(metadata, "tools", &file.path, "converted EXO metadata")?.clone();
    if !tools.iter().all(Value::is_object) {
        return Err(exo_contract_error(&file.path, "tools must contain objects"));
    }
    let totals = source
        .get("totals")
        .cloned()
        .ok_or_else(|| exo_contract_error(&file.path, "source totals are missing"))?;
    let totals_object = required_object(&totals, &file.path, "EXO recording totals")?;
    validate_hermes_totals(totals_object, &file.path)?;
    validate_manifest_inventory(
        inventory,
        compression,
        &file.normalized_name,
        &source_path,
        &config,
        &hardware,
        &engine,
        speculative.as_deref(),
        &harness,
        &task_id,
        trial,
        score,
        totals_object,
        &file.path,
    )?;
    let trace_identity = format!("{harness}:{task_id}:trial-{trial}");
    if !identities.insert(trace_identity.clone()) {
        return Err(RecordedAgentInputError(format!(
            "{}: EXO manifest resolves duplicate trace identity {trace_identity:?}",
            file.path.display()
        )));
    }
    if required_string(
        metadata,
        "instance_id",
        &file.path,
        "converted EXO metadata",
    )? != trace_identity
    {
        return Err(exo_contract_error(
            &file.path,
            "instance identity is inconsistent",
        ));
    }
    let conversion =
        required_object_value(metadata, "conversion", &file.path, "converted EXO metadata")?;
    validate_exo_conversion(conversion, !tools.is_empty(), &file.path)?;
    let summary =
        required_object_value(recording, "summary", &file.path, "converted EXO recording")?;
    let (summary_model_calls, summary_total_duration_ms) =
        validate_exo_summary(summary, &file.path)?;
    let events = required_array(recording, "events", &file.path, "converted EXO recording")?;
    if summary_model_calls != events.len() as u64 || summary_model_calls != inventory.model_calls {
        return Err(exo_contract_error(
            &file.path,
            "model-call summary is inconsistent",
        ));
    }
    if events.is_empty() {
        return Err(exo_contract_error(&file.path, "events must be non-empty"));
    }
    if budget
        .calls
        .checked_add(events.len())
        .is_none_or(|calls| calls > budget.limits.max_normalized_calls)
    {
        return Err(normalized_limit_error(&file.path, "call count"));
    }
    if !float_matches(
        summary_total_duration_ms,
        inventory.recorded_total_s * 1_000.0,
    ) {
        return Err(exo_contract_error(
            &file.path,
            "recorded duration inventory is inconsistent",
        ));
    }
    let mut previous_timestamp = 0.0;
    let mut expected_timestamp = 0.0;
    let mut prompt_tokens_peak = 0u64;
    let mut completion_tokens_total = 0u64;
    let mut normalized_messages = Vec::with_capacity(events.len());
    let mut event_rows = Vec::with_capacity(events.len());
    let model: Arc<str> = model.into();
    let tools: Arc<[Value]> = tools.into();
    for (index, event) in events.iter().enumerate() {
        let event = required_object(event, &file.path, &format!("converted EXO event {index}"))?;
        reject_unknown_fields(
            event,
            &[
                "id",
                "type",
                "timestamp",
                "step",
                "duration_ns",
                "duration_ms",
                "request_messages",
                "provider_request",
                "response_message",
                "actions",
                "cost",
            ],
            &file.path,
            "converted EXO event",
        )?;
        if required_u64(event, "id", &file.path, "converted EXO event")? != index as u64
            || required_u64(event, "step", &file.path, "converted EXO event")? != index as u64
            || event.get("type").and_then(Value::as_str) != Some("model_call")
        {
            return Err(RecordedAgentInputError(format!(
                "{}: EXO recording contains non-request event",
                file.path.display()
            )));
        }
        let timestamp =
            required_nonnegative_f64(event, "timestamp", &file.path, "converted EXO event")?;
        if timestamp < previous_timestamp {
            return Err(RecordedAgentInputError(format!(
                "{}: EXO recording events are not ordered",
                file.path.display()
            )));
        }
        previous_timestamp = timestamp;
        if !float_matches(timestamp, expected_timestamp) {
            return Err(exo_contract_error(
                &file.path,
                "event timestamps are inconsistent",
            ));
        }
        let event_actions = required_array(event, "actions", &file.path, "converted EXO event")?;
        if !event_actions.is_empty()
            || required_nonnegative_f64(event, "cost", &file.path, "converted EXO event")? != 0.0
        {
            return Err(exo_contract_error(
                &file.path,
                "event carries executable actions or cost",
            ));
        }
        let request =
            required_object_value(event, "provider_request", &file.path, "converted EXO event")?;
        let request_messages =
            required_array(event, "request_messages", &file.path, "converted EXO event")?;
        let messages = required_array(request, "messages", &file.path, "converted EXO request")?;
        if request_messages != messages {
            return Err(exo_contract_error(
                &file.path,
                "request message inventories disagree",
            ));
        }
        for message in messages {
            validate_message(message, &file.path, "converted EXO request messages")?;
        }
        validate_exo_provider_request(request, &model, messages, &tools, &file.path)?;
        let response =
            required_object_value(event, "response_message", &file.path, "converted EXO event")?;
        validate_exo_response_message(response, &file.path)?;
        let extra = required_object_value(response, "extra", &file.path, "converted EXO response")?;
        reject_unknown_fields(
            extra,
            &["actions", "cost", "response", "timing"],
            &file.path,
            "converted EXO response extra",
        )?;
        if extra
            .get("actions")
            .and_then(Value::as_array)
            .is_none_or(|actions| !actions.is_empty())
        {
            return Err(RecordedAgentInputError(format!(
                "{}: EXO recording contains executable actions",
                file.path.display()
            )));
        }
        if required_nonnegative_f64(extra, "cost", &file.path, "converted EXO response")? != 0.0 {
            return Err(exo_contract_error(&file.path, "response cost must be zero"));
        }
        let timing = required_object_value(extra, "timing", &file.path, "converted EXO response")?;
        if timing.get("source").and_then(Value::as_str) != Some(EXO_TIMING_SOURCE) {
            return Err(RecordedAgentInputError(format!(
                "{}: EXO recording timing source is invalid",
                file.path.display()
            )));
        }
        let prompt_tokens =
            required_u64(timing, "recorded_prompt_tokens", &file.path, "EXO timing")?;
        let uncached_prompt_tokens = required_u64(
            timing,
            "recorded_uncached_prompt_tokens",
            &file.path,
            "EXO timing",
        )?;
        let completion_tokens = required_u64(
            timing,
            "recorded_completion_tokens",
            &file.path,
            "EXO timing",
        )?;
        prompt_tokens_peak = prompt_tokens_peak.max(prompt_tokens);
        completion_tokens_total = completion_tokens_total
            .checked_add(completion_tokens)
            .ok_or_else(|| exo_contract_error(&file.path, "completion token total overflow"))?;
        let prefill_ms =
            required_nonnegative_f64(timing, "ttft_duration_ms", &file.path, "EXO timing")?;
        let decode_ms =
            required_nonnegative_f64(timing, "generation_duration_ms", &file.path, "EXO timing")?;
        let duration_ms =
            required_nonnegative_f64(event, "duration_ms", &file.path, "converted EXO event")?;
        let duration_ns = required_u64(event, "duration_ns", &file.path, "converted EXO event")?;
        if !float_matches(duration_ms, prefill_ms + decode_ms)
            || duration_ns != ((prefill_ms + decode_ms) * 1_000_000.0).round() as u64
        {
            return Err(exo_contract_error(
                &file.path,
                "event duration is inconsistent",
            ));
        }
        validate_exo_usage(extra, timing, prompt_tokens, completion_tokens, &file.path)?;
        let message_bytes = messages.iter().try_fold(0usize, |total, message| {
            checked_normalized_add(
                total,
                encoded_json_size(message, &file.path)?,
                &file.path,
                "message byte count",
            )
        })?;
        let call_bytes = checked_normalized_add(
            message_bytes,
            encoded_json_size(&Value::Object(response.clone()), &file.path)?,
            &file.path,
            "call byte count",
        )?;
        budget.charge_call(messages.len(), call_bytes, &file.path)?;
        let messages: Arc<[Value]> = messages.clone().into();
        normalized_messages.push(messages.clone());
        event_rows.push((
            messages,
            completion_tokens,
            prompt_tokens,
            uncached_prompt_tokens,
            prefill_ms,
            decode_ms,
            Arc::new(Value::Object(response.clone())),
        ));
        expected_timestamp += (prefill_ms + decode_ms) / 1_000.0;
    }
    if prompt_tokens_peak != inventory.prompt_tokens_peak
        || completion_tokens_total != inventory.completion_tokens
        || !float_matches(expected_timestamp * 1_000.0, summary_total_duration_ms)
    {
        return Err(exo_contract_error(
            &file.path,
            "event totals disagree with manifest inventory",
        ));
    }
    validate_exo_trajectory(
        recording,
        normalized_messages.last(),
        event_rows.last(),
        &file.path,
    )?;
    let source_name: Arc<str> = file.normalized_name.clone().into();
    let config: Arc<str> = config.into();
    let hardware: Arc<str> = hardware.into();
    let engine: Arc<str> = engine.into();
    let harness: Arc<str> = harness.into();
    let task_id: Arc<str> = task_id.into();
    let speculative = speculative.map(Arc::from);
    let totals = Arc::new(totals);
    let trace_identity: Arc<str> = trace_identity.into();
    for (
        messages,
        completion_tokens,
        prompt_tokens,
        uncached_prompt_tokens,
        prefill_ms,
        decode_ms,
        response,
    ) in event_rows
    {
        let end = messages.len();
        calls.push(ValidatedHermesReplayCall {
            messages: HermesMessageHistory::new(messages, end),
            recorded_completion_tokens: completion_tokens,
            trace_identity: trace_identity.clone(),
            source_timing: HermesSourceTiming {
                prefill_s: prefill_ms / 1_000.0,
                decode_s: decode_ms / 1_000.0,
            },
            source_provenance: HermesSourceProvenance {
                source_name: source_name.clone(),
                config: config.clone(),
                model: model.clone(),
                hardware: hardware.clone(),
                engine: engine.clone(),
                harness: harness.clone(),
                task_id: task_id.clone(),
                trial,
                score,
                speculative: speculative.clone(),
                tools: tools.clone(),
                totals: totals.clone(),
                output_message: response,
                prompt_tokens,
                uncached_prompt_tokens,
            },
            request_only: true,
        });
    }
    Ok(())
}

fn parse_exo_manifest_entry(
    value: &Value,
    index: usize,
    compression: FrameEncoding,
    path: &Path,
) -> Result<ExoManifestEntry, RecordedAgentInputError> {
    let entry = required_object(value, path, &format!("EXO recording {index}"))?;
    reject_unknown_fields(
        entry,
        &[
            "recording",
            "source",
            "config",
            "hardware",
            "engine",
            "speculative",
            "harness",
            "task_id",
            "trial",
            "score",
            "model_calls",
            "prompt_tokens_peak",
            "completion_tokens",
            "recorded_total_s",
        ],
        path,
        "EXO recording inventory",
    )?;
    let recording = required_string(entry, "recording", path, "EXO recording inventory")?;
    let valid_suffix = recording.ends_with(exo_recording_suffix(compression));
    if !valid_suffix {
        return Err(exo_contract_error(
            path,
            "recording suffix disagrees with output_compression",
        ));
    }
    let model_calls = required_u64(entry, "model_calls", path, "EXO recording inventory")?;
    if model_calls == 0 {
        return Err(exo_contract_error(
            path,
            "recording model_calls must be positive",
        ));
    }
    Ok(ExoManifestEntry {
        recording,
        source: required_string(entry, "source", path, "EXO recording inventory")?,
        config: required_string(entry, "config", path, "EXO recording inventory")?,
        hardware: required_string(entry, "hardware", path, "EXO recording inventory")?,
        engine: required_string(entry, "engine", path, "EXO recording inventory")?,
        speculative: required_nullable_string(
            entry,
            "speculative",
            path,
            "EXO recording inventory",
        )?,
        harness: required_string(entry, "harness", path, "EXO recording inventory")?,
        task_id: required_string(entry, "task_id", path, "EXO recording inventory")?,
        trial: required_u64(entry, "trial", path, "EXO recording inventory")?,
        score: required_nullable_f64(entry, "score", path, "EXO recording inventory")?,
        model_calls,
        prompt_tokens_peak: required_u64(
            entry,
            "prompt_tokens_peak",
            path,
            "EXO recording inventory",
        )?,
        completion_tokens: required_u64(
            entry,
            "completion_tokens",
            path,
            "EXO recording inventory",
        )?,
        recorded_total_s: required_nonnegative_f64(
            entry,
            "recorded_total_s",
            path,
            "EXO recording inventory",
        )?,
    })
}

#[allow(clippy::too_many_arguments)]
fn validate_manifest_inventory(
    inventory: &ExoManifestEntry,
    compression: FrameEncoding,
    recording_name: &str,
    source: &str,
    config: &str,
    hardware: &str,
    engine: &str,
    speculative: Option<&str>,
    harness: &str,
    task_id: &str,
    trial: u64,
    score: Option<f64>,
    totals: &Map<String, Value>,
    path: &Path,
) -> Result<(), RecordedAgentInputError> {
    let suffix_matches = recording_name.ends_with(exo_recording_suffix(compression));
    let score_matches = match (inventory.score, score) {
        (Some(left), Some(right)) => float_matches(left, right),
        (None, None) => true,
        _ => false,
    };
    if inventory.recording != recording_name
        || !suffix_matches
        || inventory.source != source
        || inventory.config != config
        || inventory.hardware != hardware
        || inventory.engine != engine
        || inventory.speculative.as_deref() != speculative
        || inventory.harness != harness
        || inventory.task_id != task_id
        || inventory.trial != trial
        || !score_matches
        || required_u64(totals, "prompt_tokens_peak", path, "EXO recording totals")?
            != inventory.prompt_tokens_peak
        || required_u64(totals, "completion_tokens", path, "EXO recording totals")?
            != inventory.completion_tokens
        || !float_matches(
            required_nonnegative_f64(totals, "total_s", path, "EXO recording totals")?,
            inventory.recorded_total_s,
        )
    {
        return Err(exo_contract_error(
            path,
            "recording facts disagree with manifest inventory",
        ));
    }
    Ok(())
}

fn validate_exo_conversion(
    conversion: &Map<String, Value>,
    has_tools: bool,
    path: &Path,
) -> Result<(), RecordedAgentInputError> {
    reject_unknown_fields(
        conversion,
        &[
            "suite",
            "mode",
            "history_reconstruction",
            "recorded_tools_in_provider_request",
            "tool_execution_events",
            "absolute_timestamps_available",
            "sampling_parameters_available",
        ],
        path,
        "EXO conversion metadata",
    )?;
    if required_string(conversion, "suite", path, "EXO conversion metadata")?
        != "EXO Hermes Sanity Checks"
        || required_string(conversion, "mode", path, "EXO conversion metadata")? != "inference_only"
        || required_string(
            conversion,
            "history_reconstruction",
            path,
            "EXO conversion metadata",
        )? != "concatenated Hermes input_messages deltas"
        || required_bool(
            conversion,
            "recorded_tools_in_provider_request",
            path,
            "EXO conversion metadata",
        )? != has_tools
        || required_u64(
            conversion,
            "tool_execution_events",
            path,
            "EXO conversion metadata",
        )? != 0
        || required_bool(
            conversion,
            "absolute_timestamps_available",
            path,
            "EXO conversion metadata",
        )?
        || required_bool(
            conversion,
            "sampling_parameters_available",
            path,
            "EXO conversion metadata",
        )?
    {
        return Err(exo_contract_error(path, "conversion markers are invalid"));
    }
    Ok(())
}

fn validate_exo_summary(
    summary: &Map<String, Value>,
    path: &Path,
) -> Result<(u64, f64), RecordedAgentInputError> {
    reject_unknown_fields(
        summary,
        &[
            "started_at",
            "finished_at",
            "total_duration_ns",
            "total_duration_ms",
            "model_calls",
            "tool_calls",
            "model_duration_ns",
            "model_duration_ms",
            "tool_duration_ns",
            "tool_duration_ms",
            "model_time_fraction",
            "tool_time_fraction",
        ],
        path,
        "EXO recording summary",
    )?;
    let started_at =
        required_nonnegative_f64(summary, "started_at", path, "EXO recording summary")?;
    let finished_at =
        required_nonnegative_f64(summary, "finished_at", path, "EXO recording summary")?;
    let total_ns = required_u64(summary, "total_duration_ns", path, "EXO recording summary")?;
    let total_ms =
        required_nonnegative_f64(summary, "total_duration_ms", path, "EXO recording summary")?;
    let model_ns = required_u64(summary, "model_duration_ns", path, "EXO recording summary")?;
    let model_ms =
        required_nonnegative_f64(summary, "model_duration_ms", path, "EXO recording summary")?;
    if started_at != 0.0
        || !float_matches(finished_at * 1_000.0, total_ms)
        || total_ns != (total_ms * 1_000_000.0).round() as u64
        || model_ns != total_ns
        || !float_matches(model_ms, total_ms)
        || required_u64(summary, "tool_calls", path, "EXO recording summary")? != 0
        || required_u64(summary, "tool_duration_ns", path, "EXO recording summary")? != 0
        || required_nonnegative_f64(summary, "tool_duration_ms", path, "EXO recording summary")?
            != 0.0
        || required_nonnegative_f64(
            summary,
            "model_time_fraction",
            path,
            "EXO recording summary",
        )? != 1.0
        || required_nonnegative_f64(summary, "tool_time_fraction", path, "EXO recording summary")?
            != 0.0
    {
        return Err(exo_contract_error(path, "summary fields are inconsistent"));
    }
    Ok((
        required_u64(summary, "model_calls", path, "EXO recording summary")?,
        total_ms,
    ))
}

fn validate_exo_provider_request(
    request: &Map<String, Value>,
    model: &str,
    messages: &[Value],
    tools: &[Value],
    path: &Path,
) -> Result<(), RecordedAgentInputError> {
    let allowed = if tools.is_empty() {
        &["model", "messages", "stream"][..]
    } else {
        &["model", "messages", "stream", "tools", "tool_choice"][..]
    };
    reject_unknown_fields(request, allowed, path, "converted EXO provider request")?;
    if required_string(request, "model", path, "converted EXO provider request")? != model
        || !required_bool(request, "stream", path, "converted EXO provider request")?
        || required_array(request, "messages", path, "converted EXO provider request")? != messages
    {
        return Err(exo_contract_error(
            path,
            "provider request fields are inconsistent",
        ));
    }
    if tools.is_empty() {
        return Ok(());
    }
    if required_array(request, "tools", path, "converted EXO provider request")? != tools
        || request.get("tool_choice").and_then(Value::as_str) != Some("auto")
    {
        return Err(exo_contract_error(
            path,
            "provider tool fields are inconsistent",
        ));
    }
    Ok(())
}

fn validate_exo_usage(
    extra: &Map<String, Value>,
    timing: &Map<String, Value>,
    prompt_tokens: u64,
    completion_tokens: u64,
    path: &Path,
) -> Result<(), RecordedAgentInputError> {
    reject_unknown_fields(
        timing,
        &[
            "source",
            "ttft_duration_ms",
            "generation_duration_ms",
            "stream_total_duration_ms",
            "recorded_prompt_tokens",
            "recorded_uncached_prompt_tokens",
            "recorded_completion_tokens",
            "streamed",
        ],
        path,
        "EXO timing",
    )?;
    let response = required_object_value(extra, "response", path, "converted EXO response extra")?;
    reject_unknown_fields(
        response,
        &["usage"],
        path,
        "converted EXO response envelope",
    )?;
    let usage = required_object_value(response, "usage", path, "converted EXO response envelope")?;
    reject_unknown_fields(
        usage,
        &["prompt_tokens", "completion_tokens", "total_tokens"],
        path,
        "converted EXO usage",
    )?;
    let total = prompt_tokens
        .checked_add(completion_tokens)
        .ok_or_else(|| exo_contract_error(path, "usage token total overflow"))?;
    let ttft = required_nonnegative_f64(timing, "ttft_duration_ms", path, "EXO timing")?;
    let generation =
        required_nonnegative_f64(timing, "generation_duration_ms", path, "EXO timing")?;
    if required_u64(usage, "prompt_tokens", path, "converted EXO usage")? != prompt_tokens
        || required_u64(usage, "completion_tokens", path, "converted EXO usage")?
            != completion_tokens
        || required_u64(usage, "total_tokens", path, "converted EXO usage")? != total
        || !float_matches(
            required_nonnegative_f64(timing, "stream_total_duration_ms", path, "EXO timing")?,
            ttft + generation,
        )
        || !required_bool(timing, "streamed", path, "EXO timing")?
    {
        return Err(exo_contract_error(
            path,
            "response usage or timing is inconsistent",
        ));
    }
    Ok(())
}

fn validate_exo_response_message(
    response: &Map<String, Value>,
    path: &Path,
) -> Result<(), RecordedAgentInputError> {
    reject_unknown_fields(
        response,
        &[
            "role",
            "content",
            "tool_calls",
            "tool_call_id",
            "name",
            "reasoning_content",
            "reasoning",
            "thinking",
            "extra",
        ],
        path,
        "converted EXO response message",
    )?;
    if response
        .get("role")
        .and_then(Value::as_str)
        .filter(|role| !role.is_empty())
        .is_none()
    {
        return Err(exo_contract_error(path, "response role is invalid"));
    }
    Ok(())
}

type ExoEventRow = (Arc<[Value]>, u64, u64, u64, f64, f64, Arc<Value>);

fn validate_exo_trajectory(
    recording: &Map<String, Value>,
    messages: Option<&Arc<[Value]>>,
    row: Option<&ExoEventRow>,
    path: &Path,
) -> Result<(), RecordedAgentInputError> {
    let trajectory =
        required_object_value(recording, "trajectory", path, "converted EXO recording")?;
    reject_unknown_fields(trajectory, &["messages"], path, "converted EXO trajectory")?;
    let trajectory_messages =
        required_array(trajectory, "messages", path, "converted EXO trajectory")?;
    let (Some(messages), Some(row)) = (messages, row) else {
        return Err(exo_contract_error(path, "trajectory has no final event"));
    };
    let mut expected = messages.to_vec();
    let response = row
        .6
        .as_object()
        .ok_or_else(|| exo_contract_error(path, "final response is not an object"))?;
    let mut output = response.clone();
    output.remove("extra");
    expected.push(Value::Object(output));
    if trajectory_messages != &expected {
        return Err(exo_contract_error(
            path,
            "trajectory does not match final request and response",
        ));
    }
    Ok(())
}

fn validate_nullable_string_array(
    object: &Map<String, Value>,
    key: &str,
    path: &Path,
    label: &str,
) -> Result<(), RecordedAgentInputError> {
    match object.get(key) {
        Some(Value::Null) => Ok(()),
        Some(Value::Array(values))
            if !values.is_empty()
                && values
                    .iter()
                    .all(|value| value.as_str().is_some_and(|value| !value.is_empty())) =>
        {
            Ok(())
        }
        _ => Err(RecordedAgentInputError(format!(
            "{}: {label} {key} must be null or a non-empty string array",
            path.display()
        ))),
    }
}

fn required_nullable_string(
    object: &Map<String, Value>,
    key: &str,
    path: &Path,
    label: &str,
) -> Result<Option<String>, RecordedAgentInputError> {
    match object.get(key) {
        Some(Value::Null) => Ok(None),
        Some(Value::String(value)) if !value.is_empty() => Ok(Some(value.clone())),
        _ => Err(RecordedAgentInputError(format!(
            "{}: {label} {key} must be null or a non-empty string",
            path.display()
        ))),
    }
}

fn optional_nullable_f64(
    object: &Map<String, Value>,
    key: &str,
    path: &Path,
    label: &str,
) -> Result<Option<f64>, RecordedAgentInputError> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => finite_number(value, path, &format!("{label} {key}")).map(Some),
    }
}

fn required_nullable_f64(
    object: &Map<String, Value>,
    key: &str,
    path: &Path,
    label: &str,
) -> Result<Option<f64>, RecordedAgentInputError> {
    match object.get(key) {
        Some(Value::Null) => Ok(None),
        Some(value) => finite_number(value, path, &format!("{label} {key}")).map(Some),
        None => Err(RecordedAgentInputError(format!(
            "{}: {label} is missing {key}",
            path.display()
        ))),
    }
}

fn required_bool(
    object: &Map<String, Value>,
    key: &str,
    path: &Path,
    label: &str,
) -> Result<bool, RecordedAgentInputError> {
    object.get(key).and_then(Value::as_bool).ok_or_else(|| {
        RecordedAgentInputError(format!(
            "{}: {label} {key} must be a boolean",
            path.display()
        ))
    })
}

fn float_matches(left: f64, right: f64) -> bool {
    let scale = left.abs().max(right.abs()).max(1.0);
    (left - right).abs() <= scale * 1.0e-9
}

fn exo_contract_error(path: &Path, detail: &str) -> RecordedAgentInputError {
    RecordedAgentInputError(format!(
        "{}: converted EXO contract violation: {detail}",
        path.display()
    ))
}

fn read_hermes_zip(
    path: &Path,
    bytes: Vec<u8>,
    limits: AcquisitionLimits,
) -> Result<Vec<AcquiredHermesSourceFile>, RecordedAgentInputError> {
    let mut archive = ZipArchive::new(Cursor::new(bytes)).map_err(|error| {
        RecordedAgentInputError(format!("{}: invalid Hermès ZIP: {error}", path.display()))
    })?;
    if archive.len() > limits.max_corpus_recordings {
        return Err(RecordedAgentInputError(format!(
            "{}: Hermès ZIP exceeds entry count limit",
            path.display()
        )));
    }
    let mut names = HashSet::new();
    let mut compressed_total = 0usize;
    let mut decompressed_total = 0usize;
    let mut files = Vec::new();
    for index in 0..archive.len() {
        let mut entry = archive.by_index(index).map_err(|error| {
            RecordedAgentInputError(format!(
                "{}: cannot read Hermès ZIP entry: {error}",
                path.display()
            ))
        })?;
        let name = normalize_zip_name(entry.name(), path)?;
        if !names.insert(name.clone()) {
            return Err(RecordedAgentInputError(format!(
                "{}: Hermès ZIP contains duplicate entry {name:?}",
                path.display()
            )));
        }
        if entry.is_dir() {
            continue;
        }
        if entry.is_symlink()
            || entry
                .unix_mode()
                .is_some_and(|mode| mode & 0o170000 != 0o100000)
        {
            return Err(RecordedAgentInputError(format!(
                "{}: Hermès ZIP contains a non-regular entry {name:?}",
                path.display()
            )));
        }
        if !name.ends_with(".json") {
            return Err(RecordedAgentInputError(format!(
                "{}: Hermès ZIP contains a non-JSON entry {name:?}",
                path.display()
            )));
        }
        let compressed = usize::try_from(entry.compressed_size()).map_err(|_| {
            RecordedAgentInputError(format!(
                "{}: Hermès ZIP entry size exceeds platform limit",
                path.display()
            ))
        })?;
        let decompressed = usize::try_from(entry.size()).map_err(|_| {
            RecordedAgentInputError(format!(
                "{}: Hermès ZIP entry size exceeds platform limit",
                path.display()
            ))
        })?;
        charge_zip_budget(
            &mut compressed_total,
            compressed,
            limits.max_corpus_source_bytes,
            path,
            "compressed",
        )?;
        if compressed > limits.max_recording_source_bytes {
            return Err(RecordedAgentInputError(format!(
                "{}: Hermès ZIP entry exceeds source size limit",
                path.display()
            )));
        }
        charge_zip_budget(
            &mut decompressed_total,
            decompressed,
            limits.max_corpus_decompressed_bytes,
            path,
            "decompressed",
        )?;
        if decompressed > limits.max_recording_decompressed_bytes {
            return Err(RecordedAgentInputError(format!(
                "{}: Hermès ZIP entry exceeds decompressed size limit",
                path.display()
            )));
        }
        let mut payload = Vec::with_capacity(decompressed);
        entry
            .by_ref()
            .take(decompressed as u64 + 1)
            .read_to_end(&mut payload)
            .map_err(|error| {
                RecordedAgentInputError(format!(
                    "{}: cannot read Hermès ZIP entry {name:?}: {error}",
                    path.display()
                ))
            })?;
        if payload.len() != decompressed {
            return Err(RecordedAgentInputError(format!(
                "{}: Hermès ZIP entry {name:?} has an invalid size",
                path.display()
            )));
        }
        files.push(AcquiredHermesSourceFile {
            path: path.join(&name),
            root_relative_path: None,
            source_digest: blake3::hash(&payload).to_hex().to_string(),
            normalized_name: name,
            bytes: payload,
        });
    }
    files.sort_by(|left, right| left.normalized_name.cmp(&right.normalized_name));
    if files.is_empty() {
        return Err(RecordedAgentInputError(format!(
            "{}: Hermès ZIP contains no JSON traces",
            path.display()
        )));
    }
    Ok(files)
}

fn normalize_zip_name(name: &str, path: &Path) -> Result<String, RecordedAgentInputError> {
    if name.is_empty()
        || name.starts_with('/')
        || name.contains('\\')
        || name.len() >= 2 && name.as_bytes()[1] == b':' && name.as_bytes()[0].is_ascii_alphabetic()
    {
        return Err(RecordedAgentInputError(format!(
            "{}: Hermès ZIP has an unsafe entry path",
            path.display()
        )));
    }
    let trimmed = name.trim_end_matches('/');
    if trimmed.is_empty()
        || trimmed
            .split('/')
            .any(|part| part.is_empty() || matches!(part, "." | ".."))
    {
        return Err(RecordedAgentInputError(format!(
            "{}: Hermès ZIP has an unsafe entry path {name:?}",
            path.display()
        )));
    }
    Ok(trimmed.into())
}

fn validate_hermes_totals(
    totals: &Map<String, Value>,
    path: &Path,
) -> Result<(), RecordedAgentInputError> {
    reject_unknown_fields(
        totals,
        &[
            "prompt_tokens_peak",
            "uncached_prompt_tokens",
            "completion_tokens",
            "prefill_s",
            "decode_s",
            "total_s",
        ],
        path,
        "Hermès totals",
    )?;
    required_u64(totals, "prompt_tokens_peak", path, "Hermès totals")?;
    required_u64(totals, "uncached_prompt_tokens", path, "Hermès totals")?;
    required_u64(totals, "completion_tokens", path, "Hermès totals")?;
    required_nonnegative_f64(totals, "prefill_s", path, "Hermès totals")?;
    required_nonnegative_f64(totals, "decode_s", path, "Hermès totals")?;
    required_nonnegative_f64(totals, "total_s", path, "Hermès totals")?;
    Ok(())
}

fn charge_zip_budget(
    total: &mut usize,
    next: usize,
    maximum: usize,
    path: &Path,
    label: &str,
) -> Result<(), RecordedAgentInputError> {
    *total = total.checked_add(next).ok_or_else(|| {
        RecordedAgentInputError(format!(
            "{}: Hermès ZIP {label} byte count overflow",
            path.display()
        ))
    })?;
    if *total > maximum {
        return Err(RecordedAgentInputError(format!(
            "{}: Hermès ZIP exceeds aggregate {label} size limit",
            path.display()
        )));
    }
    Ok(())
}

fn finish_hermes_corpus(
    calls: Vec<ValidatedHermesReplayCall>,
    exo_manifest_digest: Option<String>,
    source_digests: Vec<HermesSourceDigest>,
) -> Result<ValidatedHermesReplayCorpus, RecordedAgentInputError> {
    if calls.is_empty() {
        return Err(RecordedAgentInputError(
            "Hermès input contains no replay calls".into(),
        ));
    }
    Ok(ValidatedHermesReplayCorpus {
        calls,
        source_format: HERMES_TRACE_FORMAT.into(),
        exo_manifest_digest,
        source_digests,
    })
}

fn required_object<'a>(
    value: &'a Value,
    path: &Path,
    label: &str,
) -> Result<&'a Map<String, Value>, RecordedAgentInputError> {
    value.as_object().ok_or_else(|| {
        RecordedAgentInputError(format!("{}: {label} must be an object", path.display()))
    })
}

fn required_object_value<'a>(
    object: &'a Map<String, Value>,
    key: &str,
    path: &Path,
    label: &str,
) -> Result<&'a Map<String, Value>, RecordedAgentInputError> {
    object.get(key).and_then(Value::as_object).ok_or_else(|| {
        RecordedAgentInputError(format!(
            "{}: {label} {key} must be an object",
            path.display()
        ))
    })
}

fn required_array<'a>(
    object: &'a Map<String, Value>,
    key: &str,
    path: &Path,
    label: &str,
) -> Result<&'a Vec<Value>, RecordedAgentInputError> {
    object.get(key).and_then(Value::as_array).ok_or_else(|| {
        RecordedAgentInputError(format!(
            "{}: {label} {key} must be an array",
            path.display()
        ))
    })
}

fn required_string(
    object: &Map<String, Value>,
    key: &str,
    path: &Path,
    label: &str,
) -> Result<String, RecordedAgentInputError> {
    let value = object
        .get(key)
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| {
            RecordedAgentInputError(format!(
                "{}: {label} {key} must be a non-empty string",
                path.display()
            ))
        })?;
    Ok(value.into())
}

fn required_u64(
    object: &Map<String, Value>,
    key: &str,
    path: &Path,
    label: &str,
) -> Result<u64, RecordedAgentInputError> {
    object.get(key).and_then(Value::as_u64).ok_or_else(|| {
        RecordedAgentInputError(format!(
            "{}: {label} {key} must be a non-negative integer",
            path.display()
        ))
    })
}

fn required_nonnegative_f64(
    object: &Map<String, Value>,
    key: &str,
    path: &Path,
    label: &str,
) -> Result<f64, RecordedAgentInputError> {
    let value = object.get(key).ok_or_else(|| {
        RecordedAgentInputError(format!("{}: {label} is missing {key}", path.display()))
    })?;
    let value = finite_number(value, path, &format!("{label} {key}"))?;
    if value < 0.0 {
        return Err(RecordedAgentInputError(format!(
            "{}: {label} {key} must be non-negative",
            path.display()
        )));
    }
    Ok(value)
}

fn finite_number(value: &Value, path: &Path, label: &str) -> Result<f64, RecordedAgentInputError> {
    let value = value
        .as_f64()
        .filter(|value| value.is_finite())
        .ok_or_else(|| {
            RecordedAgentInputError(format!(
                "{}: {label} must be a finite number",
                path.display()
            ))
        })?;
    Ok(value)
}

fn validate_message(
    value: &Value,
    path: &Path,
    label: &str,
) -> Result<(), RecordedAgentInputError> {
    let object = value.as_object().ok_or_else(|| {
        RecordedAgentInputError(format!("{}: {label} must contain objects", path.display()))
    })?;
    reject_unknown_fields(
        object,
        &[
            "role",
            "content",
            "tool_calls",
            "tool_call_id",
            "name",
            "reasoning_content",
            "reasoning",
            "thinking",
        ],
        path,
        label,
    )?;
    if object
        .get("role")
        .and_then(Value::as_str)
        .filter(|role| !role.is_empty())
        .is_none()
    {
        return Err(RecordedAgentInputError(format!(
            "{}: {label} message role must be a non-empty string",
            path.display()
        )));
    }
    Ok(())
}

fn reject_unknown_fields(
    object: &Map<String, Value>,
    allowed: &[&str],
    path: &Path,
    label: &str,
) -> Result<(), RecordedAgentInputError> {
    if let Some(field) = object
        .keys()
        .find(|field| !allowed.contains(&field.as_str()))
    {
        return Err(RecordedAgentInputError(format!(
            "{}: {label} has unknown field {field:?}",
            path.display()
        )));
    }
    Ok(())
}
