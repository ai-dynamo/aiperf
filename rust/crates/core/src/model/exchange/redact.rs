// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared redaction for exported artifacts and diagnostics: HTTP headers and
//! URLs that may carry credentials.
//!
//! The artifact boundaries that emit HTTP headers — the raw records writer,
//! the rich `trace_data` projection, and the transport's capture-time record —
//! route through this one matcher so they cannot disagree.
//!
//! The matcher ports the oracle's `is_sensitive_header_name` (pinned ai-dynamo/aiperf @ 62510dc2b): an
//! exact-name set plus a deliberately fail-safe substring layer, so
//! deployment-specific credential headers (e.g. `X-Acme-Token`) are redacted
//! too. The URL redactor ports the oracle's `redact_url` (pinned ai-dynamo/aiperf @ 80662af4)
//! and is string-based by design: it must still redact a
//! URL the `url` crate refuses to parse, which is exactly when a parse-based
//! redactor leaks. The request-replay artifact redactor (`aiperf-engine`
//! `request_replay_artifacts`) is a separate surface with its own
//! recursive-JSON contract.

use std::collections::BTreeMap;
use std::sync::{LazyLock, OnceLock};

use regex::Regex;
use serde_json::{Map, Value};
use zeroize::Zeroize;

mod cli_command;

pub use cli_command::redact_cli_command;

/// Replacement value for a redacted credential, in headers and URLs alike.
/// Ports the oracle's `REDACTED_VALUE`.
pub const REDACTED_VALUE: &str = "<redacted>";

/// Transport environment names whose literal values must be redacted.
pub const CREDENTIAL_TRANSPORT_ENV_NAMES: &[&str] = &[
    "AIPERF_INJECTED_API_KEY",
    "AIPERF_INJECTED_HEADERS",
    "AIPERF_INJECTED_ENDPOINT_URLS",
    "AIPERF_INJECTED_PROXY_URL",
    "AIPERF_INJECTED_DATASET_URLS",
    "AIPERF_INJECTED_SECRET_SLOTS",
    "OPENAI_API_KEY",
];

/// Actual dataset secret values that require Secret references and redaction.
pub const DATASET_SECRET_ENV_NAMES: &[&str] = &[
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
];

/// Decode one hexadecimal digit (either case), or `None` for a non-hex byte.
#[must_use]
pub fn hex_value(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// Header names whose values are redacted before they reach any artifact.
///
/// Case-insensitive per HTTP semantics; the original (or transport-normalized)
/// key case is preserved on the emitted record, only the value is replaced.
/// Ports the oracle's `_SENSITIVE_HEADER_NAMES` (same pin).
pub const SENSITIVE_HEADER_NAMES: &[&str] = &[
    "authorization",
    "proxy-authorization",
    "x-api-key",
    "api-key",
    "ocp-apim-subscription-key",
    "x-goog-api-key",
    "x-functions-key",
    "aeg-sas-key",
    "x-amz-security-token",
    "cookie",
    "set-cookie",
    "x-auth-token",
    "x-access-token",
    "x-session-token",
    "x-csrf-token",
    "x-xsrf-token",
];

/// Credential-bearing name fragments. Ports the oracle's
/// `_SENSITIVE_HEADER_SUBSTRINGS` (same pin): endpoint
/// configs accept arbitrary user headers, so an exact-name list can never be
/// complete — a deployment may authenticate with `X-Acme-Token`. Deliberately
/// fail-safe: over-redacting a benign header costs readability, while
/// under-redacting leaks a credential into artifacts and logs.
const SENSITIVE_HEADER_SUBSTRINGS: &[&str] = &[
    "auth",
    "token",
    "secret",
    "password",
    "passwd",
    "credential",
    "cookie",
    "apikey",
    "api-key",
    "api_key",
    "session",
    "signature",
    "sas-key",
    "access-key",
    "private-key",
];

/// Whether `name` (any case) is a sensitive header whose value must be
/// redacted before it leaves the process in an artifact.
pub fn is_sensitive_header_name(name: &str) -> bool {
    if SENSITIVE_HEADER_NAMES
        .iter()
        .any(|sensitive| name.eq_ignore_ascii_case(sensitive))
    {
        return true;
    }
    let lowered = name.to_ascii_lowercase();
    SENSITIVE_HEADER_SUBSTRINGS
        .iter()
        .any(|fragment| lowered.contains(fragment))
}

/// Visible marker for values redacted by runtime environment provenance.
pub const ENV_REDACTED_VALUE: &str = "[REDACTED:env-sourced]";

/// The private per-process credential slot placeholder. One shared constant so
/// the admission credential-parity check and the join projection never drift
/// on the marker's spelling.
pub const LOCAL_SECRET_VALUE: &str = "<aiperf-local-secret-v1>";

/// Whether a credential field value is an unresolved transport/redaction
/// marker. Anchored: a marker must BE the whole value, occupy a
/// credential position of a URL (the userinfo or a sensitive query-parameter
/// value), or be the credential portion of a scheme-prefixed value (the
/// established `Bearer <redacted>` shape). A legitimate value that merely
/// contains marker text as a substring is not unresolved.
pub fn is_unresolved_marker_value(value: &str) -> bool {
    if [REDACTED_VALUE, ENV_REDACTED_VALUE, LOCAL_SECRET_VALUE].contains(&value) {
        return true;
    }
    marker_in_url_credential_position(value) || marker_after_scheme_prefix(value)
}

/// Marker in a URL credential position (userinfo or a sensitive
/// query-parameter value), proven by per-occurrence probe: swapping ONE
/// occurrence for a unique probe must leave redaction's output UNCHANGED from
/// redacting the original and CHANGED relative to the probe — the probe sat
/// where the redactor erases credentials. Merely touching the URL elsewhere
/// proves nothing, and replace-all would let a path-position
/// near-miss mask a userinfo marker in the same URL (mixed-position
/// residual), so occurrences are probed independently.
fn marker_in_url_credential_position(value: &str) -> bool {
    const PROBE: &str = "aiperf-unresolved-marker-probe";
    for marker in [REDACTED_VALUE, ENV_REDACTED_VALUE, LOCAL_SECRET_VALUE] {
        if !value.contains(marker) {
            continue;
        }
        let redacted = redact_url(value);
        let mut start = 0;
        while let Some(at) = value[start..].find(marker) {
            let at = start + at;
            let probed = format!("{}{}{}", &value[..at], PROBE, &value[at + marker.len()..]);
            if redact_url(&probed) == redacted && redact_url(&probed) != probed {
                return true;
            }
            start = at + marker.len();
        }
    }
    false
}

/// Marker as the credential portion of a scheme-prefixed value: the value ends
/// in whitespace plus exactly the marker (e.g. `Bearer <redacted>` — the
/// established unresolved header shape). A marker embedded in the
/// scheme token or trailing content is not this shape.
fn marker_after_scheme_prefix(value: &str) -> bool {
    let Some((head, tail)) = value.rsplit_once(char::is_whitespace) else {
        return false;
    };
    !head.is_empty() && [REDACTED_VALUE, ENV_REDACTED_VALUE, LOCAL_SECRET_VALUE].contains(&tail)
}

// Longest observed suffix matching a private prefix, in linear time and with
// matcher storage bounded by the shorter input. Cuts can bisect UTF-8 bytes.
fn suffix_prefix_overlap(left: &[u8], right: &[u8]) -> usize {
    let cap = left.len().min(right.len());
    if cap == 0 {
        return 0;
    }
    let right = &right[..cap];
    let mut failure = vec![0; cap];
    for at in 1..cap {
        let mut matched = failure[at - 1];
        while matched > 0 && right[at] != right[matched] {
            matched = failure[matched - 1];
        }
        if right[at] == right[matched] {
            matched += 1;
        }
        failure[at] = matched;
    }
    let mut matched = 0;
    for byte in &left[left.len() - cap..] {
        while matched > 0 && (matched == cap || *byte != right[matched]) {
            matched = failure[matched - 1];
        }
        if *byte == right[matched] {
            matched += 1;
        }
    }
    matched
}

// Match original bytes, merge overlaps/adjacency, then replace once. Actual
// short cut fragments must not intercept a longer credential's start and leave
// its suffix visible. Existing synthesized markers remain idempotent.
type RedactionSpan = (usize, usize, usize, usize);

fn redact_matching_spans(bytes: &[u8], needles: &[Vec<u8>]) -> (Vec<u8>, Vec<RedactionSpan>) {
    redact_matching_spans_at_edges(bytes, needles, Vec::new(), ENV_REDACTED_VALUE.as_bytes())
}

fn redact_matching_spans_at_edges(
    bytes: &[u8],
    needles: &[Vec<u8>],
    mut ranges: Vec<(usize, usize)>,
    replacement: &[u8],
) -> (Vec<u8>, Vec<RedactionSpan>) {
    let mut at = 0;
    'scan: while at < bytes.len() {
        let matching_length = needles
            .iter()
            .filter(|needle| !needle.is_empty() && bytes[at..].starts_with(needle))
            .map(Vec::len)
            .max();
        for marker in [ENV_REDACTED_VALUE, REDACTED_VALUE] {
            if bytes[at..].starts_with(marker.as_bytes()) {
                // A secret may begin inside a synthesized marker and extend
                // beyond it. Replace the whole marker through the longest such
                // secret, rather than skipping the marker and leaking the
                // suffix. Matches contained by the marker stay protected.
                let crossing_end = needles
                    .iter()
                    .filter(|needle| !needle.is_empty())
                    .flat_map(|needle| {
                        (0..marker.len()).filter_map(move |offset| {
                            let start = at + offset;
                            (offset + needle.len() > marker.len()
                                && bytes[start..].starts_with(needle))
                            .then_some(start + needle.len())
                        })
                    })
                    .max();
                if let Some(end) = crossing_end {
                    ranges.push((at, end));
                }
                at += marker.len();
                continue 'scan;
            }
        }
        if let Some(length) = matching_length {
            ranges.push((at, at + length));
        }
        at += 1;
    }
    ranges.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (start, end) in ranges {
        if let Some(last) = merged.last_mut().filter(|last| last.1 >= start) {
            last.1 = last.1.max(end);
        } else {
            merged.push((start, end));
        }
    }
    let mut output = Vec::with_capacity(bytes.len());
    let mut spans = Vec::with_capacity(merged.len());
    let mut cursor = 0;
    for (start, end) in merged {
        output.extend_from_slice(&bytes[cursor..start]);
        let replaced_start = output.len();
        output.extend_from_slice(replacement);
        spans.push((start, end, replaced_start, output.len()));
        cursor = end;
    }
    output.extend_from_slice(&bytes[cursor..]);
    (output, spans)
}

/// Streaming companion of [`redact_matching_spans`]: match all original
/// positions before emitting them, so a short cut fragment cannot intercept a
/// longer credential's start and leave its suffix visible. The pending window
/// is bounded by the largest registered spelling plus the largest marker, not
/// by the input length. Marks union overlapping AND adjacent matches, including
/// arbitrarily long chains.
///
/// Private on purpose: the needle set is the exact secret provenance, so the
/// only way to drive this matcher is through [`SecretValues`], which never
/// hands the needles back to the caller.
fn matching(
    reader: &mut impl std::io::Read,
    writer: &mut impl std::io::Write,
    needles: &[Vec<u8>],
) -> std::io::Result<bool> {
    // A secret can begin anywhere inside a marker and continue past its end.
    // Keep enough lookahead for the longest marker and that complete secret;
    // needle-only capacity would hide long marker-crossing secrets.
    let capacity = needles
        .iter()
        .map(Vec::len)
        .max()
        .unwrap_or(0)
        .max(ENV_REDACTED_VALUE.len())
        .saturating_add(ENV_REDACTED_VALUE.len().saturating_sub(1));
    let mut pending: std::collections::VecDeque<(u8, bool)> =
        std::collections::VecDeque::with_capacity(capacity);
    let mut eof = false;
    let mut protected = 0;
    let mut replacing = false;
    let mut changed = false;
    loop {
        while pending.len() < capacity && !eof {
            let mut byte = [0];
            if reader.read(&mut byte)? == 0 {
                eof = true;
            } else {
                pending.push_back((byte[0], false));
            }
        }
        if pending.is_empty() {
            return Ok(changed);
        }
        if protected == 0 {
            let length = needles
                .iter()
                .filter(|needle| {
                    !needle.is_empty()
                        && pending.len() >= needle.len()
                        && pending
                            .iter()
                            .take(needle.len())
                            .map(|item| item.0)
                            .eq(needle.iter().copied())
                })
                .map(Vec::len)
                .max()
                .unwrap_or(0);
            let marker = [ENV_REDACTED_VALUE, REDACTED_VALUE]
                .into_iter()
                .find(|marker| {
                    pending
                        .iter()
                        .take(marker.len())
                        .map(|item| item.0)
                        .eq(marker.bytes())
                });
            if let Some(marker) = marker {
                let pending_view = &pending;
                let crossing_end = needles
                    .iter()
                    .filter(|needle| !needle.is_empty())
                    .flat_map(|needle| {
                        (0..marker.len()).filter_map(move |offset| {
                            (offset + needle.len() > marker.len()
                                && pending_view.len() >= offset + needle.len()
                                && pending_view
                                    .iter()
                                    .skip(offset)
                                    .take(needle.len())
                                    .map(|item| item.0)
                                    .eq(needle.iter().copied()))
                            .then_some(offset + needle.len())
                        })
                    })
                    .max()
                    .unwrap_or(0);
                for item in pending.iter_mut().take(crossing_end) {
                    item.1 = true;
                }
                protected = marker.len();
            } else {
                for item in pending.iter_mut().take(length) {
                    item.1 = true;
                }
            }
        }
        protected = protected.saturating_sub(1);
        if let Some((byte, marked)) = pending.pop_front() {
            if marked {
                changed = true;
                if !replacing {
                    writer.write_all(ENV_REDACTED_VALUE.as_bytes())?;
                }
            } else {
                writer.write_all(&[byte])?;
            }
            replacing = marked;
        }
    }
}

/// Runtime-only exact secret provenance. Values are never serialized or printed.
/// A header name need not look credential-like when its value came from an environment indirection.
///
/// The third element memoizes `Self::text_needles`. Redaction runs once per
/// diagnostic field on every failed request and once per map key during export,
/// so the needle set is built once per provenance value set rather than on
/// every call. It is derived state only: `Clone` drops it and the equality
/// impls ignore it, so provenance semantics are exactly those of the two value
/// vectors.
#[derive(Default)]
pub struct SecretValues(Vec<String>, Vec<Vec<u8>>, OnceLock<Vec<Vec<u8>>>);

impl Clone for SecretValues {
    fn clone(&self) -> Self {
        Self(self.0.clone(), self.1.clone(), OnceLock::new())
    }
}

impl PartialEq for SecretValues {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0 && self.1 == other.1
    }
}

impl Eq for SecretValues {}

impl Drop for SecretValues {
    fn drop(&mut self) {
        self.wipe();
    }
}

/// Writer action for one existing native trajectory record. Never serialized.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PersistenceDisposition {
    /// No cut-derived payload withholding is needed.
    #[default]
    Unchanged,
    /// Elide only the owning tool result, retaining its pre-cut identity.
    ToolOutput,
    /// Elide dependent appended history, retaining trusted planning controls.
    History,
    /// Use the existing whole-record elision/pseudonym projection.
    Whole,
}

struct CutOwner {
    session: String,
    wire_id: String,
    generation: u64,
}

#[derive(Default)]
struct PersistenceState {
    values: SecretValues,
    cut_commands: std::collections::BTreeSet<String>,
    owners: BTreeMap<u64, (String, String)>,
    observed_tool_outputs: std::collections::BTreeSet<u64>,
    unsafe_owners: BTreeMap<u64, CutOwner>,
    dependent_sessions: BTreeMap<String, u64>,
    models: BTreeMap<(String, u32), bool>,
    model_records: BTreeMap<uuid::Uuid, (String, u32)>,
    records: BTreeMap<u64, PersistenceDisposition>,
    generation: u64,
}

/// Per-trial persistence-only provenance shared with a file writer.
/// Full private values and affected producer identities are retained, never
/// fragment needles. A cut withholds only its owning tool/history records.
/// No lock spans IO, redaction or an await; this is not client authority.
#[derive(Clone, Default)]
pub struct PersistenceSecrets(std::sync::Arc<std::sync::Mutex<PersistenceState>>);

impl std::fmt::Debug for PersistenceSecrets {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PersistenceSecrets").finish_non_exhaustive()
    }
}

impl PersistenceSecrets {
    /// Seed full private values; fragments are never retained as needles.
    pub fn new(values: SecretValues) -> Self {
        Self(std::sync::Arc::new(std::sync::Mutex::new(
            PersistenceState {
                values,
                ..Default::default()
            },
        )))
    }
    fn state(&self) -> std::io::Result<std::sync::MutexGuard<'_, PersistenceState>> {
        self.0
            .lock()
            .map_err(|_| std::io::Error::other("persistence provenance unavailable"))
    }
    /// Immutable full-value snapshot for the existing artifact redactor.
    pub fn snapshot(&self) -> std::io::Result<SecretValues> {
        Ok(self.state()?.values.clone())
    }
    /// Retain admitted full values without changing earlier phase values.
    pub fn extend(&self, values: &SecretValues) -> std::io::Result<()> {
        if !values.is_empty() {
            let mut state = self.state()?;
            state.values = state.values.union(values);
        }
        Ok(())
    }
    /// Mark only an actual command edge; discard transient matching fragments.
    pub fn capture_command_cut(
        &self,
        command: &str,
        bytes: &[u8],
        cut: usize,
    ) -> std::io::Result<()> {
        if !self.snapshot()?.fragments_at_cut(bytes, cut)?.is_empty() {
            self.state()?.cut_commands.insert(command.to_owned());
        }
        Ok(())
    }
    /// Associate an actual producer-assigned ToolCallPlanned record sequence.
    /// Provider labels are data, never the owner identity.
    pub fn register_tool_owner(
        &self,
        planned_seq: u64,
        session: &str,
        wire_id: &str,
    ) -> std::io::Result<()> {
        let mut state = self.state()?;
        if state.owners.contains_key(&planned_seq) {
            return Err(std::io::Error::other(
                "duplicate persistence producer identity",
            ));
        }
        state
            .owners
            .insert(planned_seq, (session.to_owned(), wire_id.to_owned()));
        Ok(())
    }
    /// Bind actual retained/merge cuts to the existing planned-record identity.
    /// None is not a fabricated zero identity and is never treated as proof.
    pub fn retain_tool_output(
        &self,
        planned_seq: Option<u64>,
        call: &str,
        command: &str,
        bytes: &[u8],
        cuts: &[usize],
    ) -> std::io::Result<()> {
        for cut in cuts {
            self.capture_command_cut(command, bytes, *cut)?;
        }
        let mut state = self.state()?;
        let cut = state.cut_commands.contains(command);
        let Some(seq) = planned_seq else {
            return if cut {
                Err(std::io::Error::other(
                    "persistence producer identity unavailable",
                ))
            } else {
                Ok(())
            };
        };
        let (session, wire_id) =
            state.owners.get(&seq).cloned().ok_or_else(|| {
                std::io::Error::other("persistence producer identity unavailable")
            })?;
        if wire_id != call {
            return Err(std::io::Error::other(
                "persistence producer identity mismatch",
            ));
        }
        state.observed_tool_outputs.insert(seq);
        if !cut || state.unsafe_owners.contains_key(&seq) {
            return Ok(());
        }
        state.generation = state
            .generation
            .checked_add(1)
            .ok_or_else(|| std::io::Error::other("persistence generation exhausted"))?;
        let generation = state.generation;
        state.unsafe_owners.insert(
            seq,
            CutOwner {
                session,
                wire_id,
                generation,
            },
        );
        Ok(())
    }
    /// Bind an actual render cut to its owning planned record. The rendered
    /// head/tail split can divide a private value the dispatcher's merge kept
    /// whole. The cut is keyed only by this record's producer identity —
    /// never by a reusable wire or command label — so an unrelated session
    /// sharing the call id keeps its own clean truncation untouched. When no
    /// private value straddles an actual cut nothing is registered; when one
    /// does, the owning record must already be registered (fail closed).
    pub fn retain_render_cut(
        &self,
        planned_seq: u64,
        bytes: &[u8],
        cuts: &[usize],
    ) -> std::io::Result<()> {
        let values = self.snapshot()?;
        let mut intersects = false;
        for cut in cuts {
            if !values.fragments_at_cut(bytes, *cut)?.is_empty() {
                intersects = true;
                break;
            }
        }
        if !intersects {
            return Ok(());
        }
        let mut state = self.state()?;
        let (session, wire_id) =
            state.owners.get(&planned_seq).cloned().ok_or_else(|| {
                std::io::Error::other("persistence producer identity unavailable")
            })?;
        if state.unsafe_owners.contains_key(&planned_seq) {
            return Ok(());
        }
        state.generation = state
            .generation
            .checked_add(1)
            .ok_or_else(|| std::io::Error::other("persistence generation exhausted"))?;
        let generation = state.generation;
        state.unsafe_owners.insert(
            planned_seq,
            CutOwner {
                session,
                wire_id,
                generation,
            },
        );
        Ok(())
    }
    /// Whether output bounding was checked for this exact producer and session.
    /// Owner registration alone supplies no evidence about the output's cuts.
    pub fn observed_tool_output(&self, planned_seq: u64, session: &str) -> std::io::Result<bool> {
        let state = self.state()?;
        Ok(state.observed_tool_outputs.contains(&planned_seq)
            && state
                .owners
                .get(&planned_seq)
                .is_some_and(|(owner, _)| owner == session))
    }
    /// Whether this exact native producer record observed a private cut.
    pub fn withholds_tool(&self, planned_seq: u64, session: &str) -> std::io::Result<bool> {
        Ok(self
            .state()?
            .unsafe_owners
            .get(&planned_seq)
            .is_some_and(|owner| owner.session == session))
    }
    /// Mark a producer-proven dependent delegated session before issuance.
    /// First registration advances this scope's frontier; repeats retain the
    /// original generation so older request-BEGIN snapshots stay meaningful.
    pub fn withhold_session(&self, session: &str) -> std::io::Result<()> {
        let mut state = self.state()?;
        if state.dependent_sessions.contains_key(session) {
            return Ok(());
        }
        state.generation = state
            .generation
            .checked_add(1)
            .ok_or_else(|| std::io::Error::other("persistence generation exhausted"))?;
        let generation = state.generation;
        state
            .dependent_sessions
            .insert(session.to_owned(), generation);
        Ok(())
    }
    /// Register one producer-proven native logical model call before queueing.
    ///
    /// Idempotent on agreement, like [`Self::mark_record`]: a context-
    /// compaction's summarization sub-calls register the upcoming call's
    /// identity before the runner's write-ahead plan re-registers it with the
    /// same decision (the compaction changes no persistence posture — a cut
    /// already in the history is still summarized from, never laundered). A
    /// conflicting re-registration is a provenance violation and fails closed.
    pub fn register_model(&self, session: &str, call: u32, withheld: bool) -> std::io::Result<()> {
        let mut state = self.state()?;
        let key = (session.to_owned(), call);
        if let Some(existing) = state.models.get(&key) {
            if *existing != withheld {
                return Err(std::io::Error::other(
                    "persistence model-call decision changed",
                ));
            }
            return Ok(());
        }
        state.models.insert(key, withheld);
        Ok(())
    }
    /// Exact native UUID linkage selects this existing session/logical call.
    /// Missing producer metadata is unknown, never an implicit safe result.
    pub fn model_privacy(&self, session: &str, call: u32) -> std::io::Result<Option<bool>> {
        Ok(self
            .state()?
            .models
            .get(&(session.to_owned(), call))
            .copied())
    }
    /// Bind an issued request's producer-minted record UUID to its registered
    /// native model call at issuance, before settlement. The (session, call)
    /// registration must already exist (queueing order), and a UUID is never
    /// reassigned.
    pub fn register_model_record(
        &self,
        record: uuid::Uuid,
        session: &str,
        call: u32,
    ) -> std::io::Result<()> {
        let mut state = self.state()?;
        if !state.models.contains_key(&(session.to_owned(), call)) {
            return Err(std::io::Error::other(
                "persistence producer identity unavailable",
            ));
        }
        if state.model_records.contains_key(&record) {
            return Err(std::io::Error::other(
                "duplicate native model record identity",
            ));
        }
        state
            .model_records
            .insert(record, (session.to_owned(), call));
        Ok(())
    }
    /// Immutable issued-request associations for native raw persistence.
    pub fn model_records(&self) -> std::io::Result<BTreeMap<uuid::Uuid, (String, u32)>> {
        Ok(self.state()?.model_records.clone())
    }
    /// Whether this session itself observed a cut or was marked dependent.
    /// Producer sessions consult this at queueing; delegated children are
    /// marked before issuance.
    pub fn session_withheld(&self, session: &str) -> std::io::Result<bool> {
        let state = self.state()?;
        Ok(state.dependent_sessions.contains_key(session)
            || state
                .unsafe_owners
                .values()
                .any(|owner| owner.session == session))
    }
    /// Register the immutable writer action at the synchronous producer boundary.
    pub fn mark_record(&self, seq: u64, action: PersistenceDisposition) -> std::io::Result<()> {
        let mut state = self.state()?;
        if let Some(existing) = state.records.get(&seq) {
            if *existing != action {
                return Err(std::io::Error::other("persistence record decision changed"));
            }
        } else {
            state.records.insert(seq, action);
        }
        Ok(())
    }
    /// Writer decision keyed by the actual existing record sequence.
    pub fn record_privacy(&self, seq: u64) -> std::io::Result<PersistenceDisposition> {
        Ok(self.state()?.records.get(&seq).copied().unwrap_or_default())
    }
    /// Immutable request-BEGIN generation; no clock-domain comparison is used.
    pub fn request_generation(&self) -> std::io::Result<u64> {
        Ok(self.state()?.generation)
    }
    /// Listener-only candidate matching. Untrusted header labels are never
    /// exact producer identity: a positive result means labelled uncertainty.
    /// Only cuts/dependencies within this request's immutable generation count.
    pub fn listener_candidate(
        &self,
        value: Option<&serde_json::Value>,
        session_candidate: Option<&str>,
        generation: u64,
    ) -> std::io::Result<bool> {
        let state = self.state()?;
        let ids: std::collections::BTreeSet<&str> = state
            .unsafe_owners
            .values()
            .filter(|owner| owner.generation <= generation)
            .map(|owner| owner.wire_id.as_str())
            .collect();
        let dependent = session_candidate.is_some_and(|session| {
            state
                .dependent_sessions
                .get(session)
                .is_some_and(|created| *created <= generation)
        });
        fn visit(value: &serde_json::Value, ids: &std::collections::BTreeSet<&str>) -> bool {
            match value {
                serde_json::Value::Object(object) => {
                    let id =
                        if object.get("role").and_then(serde_json::Value::as_str) == Some("tool") {
                            object.get("tool_call_id")
                        } else {
                            match object.get("type").and_then(serde_json::Value::as_str) {
                                Some("function_call_output") => object.get("call_id"),
                                Some("tool_result") => object.get("tool_use_id"),
                                _ => None,
                            }
                        };
                    id.and_then(serde_json::Value::as_str)
                        .is_some_and(|id| ids.contains(id))
                        || object.values().any(|child| visit(child, ids))
                }
                serde_json::Value::Array(items) => items.iter().any(|child| visit(child, ids)),
                _ => false,
            }
        }
        Ok(dependent || value.is_some_and(|value| visit(value, &ids)))
    }
}

impl std::fmt::Debug for SecretValues {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SecretValues")
            .field("count", &(self.0.len() + self.1.len()))
            .finish()
    }
}

impl SecretValues {
    /// Retain explicitly secret-class values, ignoring empty values.
    pub fn new(values: impl IntoIterator<Item = String>) -> Self {
        Self(
            values
                .into_iter()
                .filter(|value| !value.is_empty())
                .collect(),
            Vec::new(),
            OnceLock::new(),
        )
    }
    /// Whether no secret values were registered.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty() && self.1.is_empty()
    }

    /// Wipes the provenance values and the derived needle memo. A copy made by
    /// `Clone` wipes its own buffers; a caller that has already rendered a
    /// value into its own storage is outside this type's reach.
    fn wipe(&mut self) {
        self.0.zeroize();
        self.1.zeroize();
        if let Some(needles) = self.2.get_mut() {
            needles.zeroize();
        }
    }

    /// Union two provenance sets so layered restoration never drops values.
    /// Duplicates are harmless to the exact-match redactors and kept out here.
    pub fn union(&self, other: &SecretValues) -> SecretValues {
        let mut values = self.0.clone();
        for value in &other.0 {
            if !values.contains(value) {
                values.push(value.clone());
            }
        }
        let mut bytes = self.1.clone();
        for value in &other.1 {
            if !bytes.contains(value) {
                bytes.push(value.clone());
            }
        }
        SecretValues(values, bytes, OnceLock::new())
    }

    /// Stream `reader` into `writer`, replacing every exact original-byte
    /// occurrence with [`ENV_REDACTED_VALUE`], and report whether any
    /// replacement occurred.
    ///
    /// The needle set is the exact secret provenance, so it deliberately never
    /// leaves this module: the held-member projector drives the match without
    /// being able to read a secret value back out.
    pub fn redact_stream_into(
        &self,
        reader: &mut impl std::io::Read,
        writer: &mut impl std::io::Write,
    ) -> std::io::Result<bool> {
        matching(reader, writer, &self.byte_needles())
    }

    /// The decoded-JSON-member companion of [`Self::redact_stream_into`],
    /// matching the JSON-escaped and display-control-stripped spellings of the
    /// same values rather than their original bytes.
    pub fn redact_stream_text_into(
        &self,
        reader: &mut impl std::io::Read,
        writer: &mut impl std::io::Write,
    ) -> std::io::Result<bool> {
        matching(reader, writer, self.text_needles())
    }

    fn byte_needles(&self) -> Vec<Vec<u8>> {
        let mut needles = self.1.clone();
        for value in &self.0 {
            needles.push(value.as_bytes().to_vec());
            if let Ok(quoted) = serde_json::to_string(value) {
                // Only an actual codec spelling of the FULL value; proper
                // substrings are considered solely at the observed cut edge.
                needles.push(quoted.as_bytes()[1..quoted.len() - 1].to_vec());
            }
        }
        needles.sort_unstable();
        needles.dedup();
        needles
    }

    /// Redact complete matches and only the private windows at actual cut edges.
    /// Head/tail segments are projected separately so a discarded middle cannot
    /// create a fictitious match. One span union prevents overlapping matches
    /// from exposing each other's suffixes; no fragment becomes a global needle.
    pub fn redact_output_segment(
        &self,
        bytes: &[u8],
        prefix_cut: bool,
        suffix_cut: bool,
        replacement: &[u8],
    ) -> (Vec<u8>, Vec<(usize, usize)>) {
        let needles = self.byte_needles();
        let mut edges = Vec::new();
        for secret in &needles {
            if prefix_cut {
                let length = suffix_prefix_overlap(secret, bytes);
                if length > 0 {
                    edges.push((0, length));
                }
            }
            if suffix_cut {
                let length = suffix_prefix_overlap(bytes, secret);
                if length > 0 {
                    edges.push((bytes.len() - length, bytes.len()));
                }
            }
        }
        let (output, spans) = redact_matching_spans_at_edges(bytes, &needles, edges, replacement);
        (
            output,
            spans
                .into_iter()
                .map(|(start, end, _, _)| (start, end))
                .collect(),
        )
    }

    /// Derive only private fragments actually intersecting one retained-byte cut.
    /// No proper substring is registered without matching this observed boundary.
    pub fn fragments_at_cut(&self, bytes: &[u8], cut: usize) -> std::io::Result<Self> {
        if cut > bytes.len() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "invalid output cut",
            ));
        }
        let mut fragments = Self::default();
        for secret in &self.byte_needles() {
            let left = suffix_prefix_overlap(&bytes[..cut], secret);
            if left > 0 && left < secret.len() {
                fragments.add_fragment(&bytes[cut - left..cut]);
            }
            let right = suffix_prefix_overlap(secret, &bytes[cut..]);
            if right > 0 && right < secret.len() {
                fragments.add_fragment(&bytes[cut..cut + right]);
            }
        }
        Ok(fragments)
    }

    fn add_fragment(&mut self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        // New provenance invalidates the memoized exact-value needle set. Wipe
        // the replaced set rather than dropping it unwiped: it holds secret
        // spellings, and `Drop` only reaches the memo present at destruction.
        if let Some(mut needles) = self.2.take() {
            needles.zeroize();
        }
        let lossy = String::from_utf8_lossy(bytes).into_owned();
        if !self.0.contains(&lossy) {
            self.0.push(lossy);
        }
        if std::str::from_utf8(bytes).is_err() {
            if !self.1.iter().any(|value| value == bytes) {
                self.1.push(bytes.to_vec());
            }
            // The model codec may trim an incomplete code point at a head/tail
            // edge instead of replacing it. Retain that actual representation,
            // not every possible substring of the original private value.
            let start = bytes
                .iter()
                .position(|byte| byte & 0xc0 != 0x80)
                .unwrap_or(bytes.len());
            let suffix = &bytes[start..];
            let end =
                std::str::from_utf8(suffix).map_or_else(|error| error.valid_up_to(), str::len);
            if let Ok(text) = std::str::from_utf8(&suffix[..end])
                && !text.is_empty()
                && !self.0.iter().any(|value| value == text)
            {
                self.0.push(text.to_owned());
            }
        }
    }

    /// Whether text is exactly one known secret value.
    pub fn contains_exact_text(&self, text: &str) -> bool {
        self.0.iter().any(|secret| secret == text)
    }

    /// Whether text contains an exact known value or its JSON-escaped spelling.
    pub fn contains_text(&self, text: &str) -> bool {
        self.0.iter().any(|secret| {
            text.contains(secret)
                || serde_json::to_string(secret)
                    .ok()
                    .is_some_and(|quoted| text.contains(&quoted[1..quoted.len() - 1]))
        })
    }

    /// Whether any known value occurs in `text` OUTSIDE every mask span.
    /// Per-occurrence, mirroring the admission side's anchored
    /// probe: an occurrence fully contained in a mask occurrence is the
    /// substitution marker's own text, not a leak — an authored value that is
    /// a substring of a marker (e.g. `secret` inside `<aiperf-local-secret-v1>`)
    /// must not misclassify the projected wire as leaking. An occurrence
    /// overlapping a mask only partially still counts (fail closed). Empty
    /// masks/values match nothing (they would mask or match every position).
    pub fn contains_text_outside_spans(&self, text: &str, masks: &[&str]) -> bool {
        let mut spans: Vec<(usize, usize)> = Vec::new();
        for mask in masks.iter().filter(|mask| !mask.is_empty()) {
            let mut start = 0;
            while let Some(at) = text.get(start..).and_then(|tail| tail.find(mask)) {
                let at = start + at;
                spans.push((at, at + mask.len()));
                // Advance one CHAR past the match start: overlapping matches
                // stay findable and multi-byte text never splits a boundary.
                start = at + text[at..].chars().next().map_or(1, char::len_utf8);
            }
        }
        self.0
            .iter()
            .filter(|secret| !secret.is_empty())
            .any(|secret| {
                let mut spellings = vec![secret.clone()];
                if let Ok(quoted) = serde_json::to_string(secret) {
                    spellings.push(quoted[1..quoted.len() - 1].to_string());
                }
                spellings
                    .iter()
                    .filter(|spelling| !spelling.is_empty())
                    .any(|spelling| {
                        let mut start = 0;
                        while let Some(at) = text.get(start..).and_then(|tail| tail.find(spelling))
                        {
                            let at = start + at;
                            let end = at + spelling.len();
                            if !spans.iter().any(|&(s, e)| s <= at && end <= e) {
                                return true;
                            }
                            start = at + text[at..].chars().next().map_or(1, char::len_utf8);
                        }
                        false
                    })
            })
    }
    /// Redact exact values and their JSON-escaped spellings from diagnostic or raw text.
    pub fn redact_text(&self, text: &str) -> String {
        let output = redact_matching_spans(text.as_bytes(), self.text_needles()).0;
        String::from_utf8(output).unwrap_or_else(|_| ENV_REDACTED_VALUE.to_owned())
    }

    /// Apply structural URL redaction, then exact-inventory spans over path,
    /// fragment, and query values. Query names and original escapes are
    /// preserved; matching uses a decoded view mapped to original spans.
    pub fn redact_url(&self, url: &str) -> String {
        self.redact_url_exact(&redact_url(url))
    }

    /// Apply exact-inventory spans without structural URL redaction.
    fn redact_url_exact(&self, url: &str) -> String {
        let (before_fragment, fragment) = url
            .split_once('#')
            .map_or((url, None), |(head, tail)| (head, Some(tail)));
        let (prefix, query) = before_fragment
            .split_once('?')
            .map_or((before_fragment, None), |(head, tail)| (head, Some(tail)));
        let mut output = self.redact_url_prefix(prefix);
        if let Some(query) = query {
            output.push('?');
            for (index, pair) in query.split('&').enumerate() {
                if index > 0 {
                    output.push('&');
                }
                if let Some((name, value)) = pair.split_once('=') {
                    output.push_str(name);
                    output.push('=');
                    output.push_str(&self.redact_url_component(value, true));
                } else {
                    output.push_str(pair);
                }
            }
        }
        if let Some(fragment) = fragment {
            output.push('#');
            output.push_str(&self.redact_url_component(fragment, false));
        }
        output
    }

    /// Redact the authority and path separately. Percent-encoded path bytes
    /// are matched without treating `+` as space; generic URI paths and
    /// authorities are never decoded and reserialized wholesale.
    fn redact_url_prefix(&self, prefix: &str) -> String {
        if let Some(scheme_end) = prefix.find("://") {
            let authority_start = scheme_end + 3;
            if let Some(relative_path) = prefix[authority_start..].find('/') {
                let path_start = authority_start + relative_path;
                let mut output = self.redact_url_component(&prefix[..path_start], false);
                output.push_str(&self.redact_url_component(&prefix[path_start..], false));
                return output;
            }
        }
        self.redact_url_component(prefix, false)
    }

    /// Redact one URL component without decoding or reserializing it. Valid
    /// `%HH` triplets match case-insensitively through a decoded view, while
    /// malformed escapes remain literal. Raw `+` is space only when requested.
    pub fn redact_url_component(&self, value: &str, plus_as_space: bool) -> String {
        let raw = self.redact_text(value);
        let mut decoded = Vec::with_capacity(raw.len());
        let mut origins = Vec::with_capacity(raw.len());
        let bytes = raw.as_bytes();
        let mut index = 0;
        while index < bytes.len() {
            if bytes[index] == b'%'
                && index + 2 < bytes.len()
                && let (Some(high), Some(low)) =
                    (hex_value(bytes[index + 1]), hex_value(bytes[index + 2]))
            {
                decoded.push(high << 4 | low);
                origins.push(index);
                index += 3;
                continue;
            }
            decoded.push(if plus_as_space && bytes[index] == b'+' {
                b' '
            } else {
                bytes[index]
            });
            origins.push(index);
            index += 1;
        }
        let needles = self.text_needles();
        let mut spans = redact_matching_spans(&decoded, needles).1;
        spans.sort_unstable_by_key(|span| std::cmp::Reverse(span.0));
        let mut output = raw.into_bytes();
        for (start, end, _, _) in spans {
            let original_start = origins[start];
            let original_end = origins.get(end).copied().unwrap_or(output.len());
            output.splice(
                original_start..original_end,
                ENV_REDACTED_VALUE.as_bytes().iter().copied(),
            );
        }
        String::from_utf8(output).unwrap_or_else(|_| ENV_REDACTED_VALUE.to_owned())
    }

    /// Redact only JSON string values, preserving every object key verbatim.
    pub fn redact_json_values(&self, value: &mut serde_json::Value) {
        match value {
            serde_json::Value::String(text) => *text = self.redact_text(text),
            serde_json::Value::Number(_) | serde_json::Value::Bool(_) | serde_json::Value::Null => {
                let spelling = value.to_string();
                let redacted = self.redact_text(&spelling);
                if redacted != spelling {
                    *value = serde_json::Value::String(redacted);
                }
            }
            serde_json::Value::Array(items) => {
                for item in items {
                    self.redact_json_values(item);
                }
            }
            serde_json::Value::Object(map) => {
                for item in map.values_mut() {
                    self.redact_json_values(item);
                }
            }
        }
    }

    /// The exact-value needle set, built once per provenance value set. Every
    /// spelling, the length-descending sort, and the dedup define the set;
    /// memoization must not change it.
    fn text_needles(&self) -> &[Vec<u8>] {
        self.2.get_or_init(|| {
            let mut needles = Vec::new();
            for secret in &self.0 {
                for spelling in [
                    secret.clone(),
                    crate::fsio::text::strip_display_controls(secret),
                ] {
                    if !spelling.is_empty() {
                        if let Ok(quoted) = serde_json::to_string(&spelling) {
                            needles.push(quoted[1..quoted.len() - 1].to_owned());
                        }
                        needles.push(spelling);
                    }
                }
            }
            needles.sort_unstable_by_key(|needle| std::cmp::Reverse(needle.len()));
            needles.dedup();
            needles.into_iter().map(String::into_bytes).collect()
        })
    }
    /// Sanitize a persistence copy of arbitrary bytes without lossy UTF-8 conversion.
    /// JSON payloads preserve their schema keys and numeric measurements.
    pub fn redact_bytes(&self, bytes: &[u8]) -> Vec<u8> {
        if self.is_empty() {
            return bytes.to_vec();
        }
        if let Ok(mut value) = serde_json::from_slice::<serde_json::Value>(bytes) {
            if self.redact_json(&mut value) {
                if let Ok(redacted) = serde_json::to_vec(&value) {
                    return redacted;
                }
            } else {
                return bytes.to_vec();
            }
        }
        self.redact_bytes_with_offsets(bytes, &[]).0
    }

    /// Redact raw captures and rebase cumulative chunk offsets. A mark inside a
    /// replaced span maps conservatively to its start; completing frames cannot
    /// become observable before the original bytes arrived.
    pub fn redact_bytes_with_offsets(&self, bytes: &[u8], offsets: &[u64]) -> (Vec<u8>, Vec<u64>) {
        let mut needles = Vec::new();
        for secret in &self.0 {
            needles.push(secret.as_bytes().to_vec());
            if let Ok(quoted) = serde_json::to_string(secret) {
                needles.push(quoted.as_bytes()[1..quoted.len() - 1].to_vec());
            }
        }
        needles.extend(self.1.iter().cloned());
        needles.sort_unstable_by_key(|needle| std::cmp::Reverse(needle.len()));
        needles.dedup();
        let (output, spans) = redact_matching_spans(bytes, &needles);
        let remapped = offsets
            .iter()
            .map(|offset| {
                let mut old = 0;
                let mut new = 0;
                for &(start, end, replaced_start, replaced_end) in &spans {
                    if *offset < start as u64 {
                        break;
                    }
                    if *offset < end as u64 {
                        return replaced_start as u64;
                    }
                    old = end;
                    new = replaced_end;
                }
                (new as u64).saturating_add(offset.saturating_sub(old as u64))
            })
            .collect();
        (output, remapped)
    }

    /// Decode, redact, and re-encode a trusted URL-safe padded base64 body field.
    /// Encoded text is never itself passed through string redaction.
    pub fn redact_base64(&self, value: &mut serde_json::Value) -> bool {
        use base64::Engine as _;
        let Some(encoded) = value.as_str() else {
            return false;
        };
        let Ok(bytes) = base64::engine::general_purpose::URL_SAFE.decode(encoded) else {
            return false;
        };
        let redacted = self.redact_bytes(&bytes);
        if redacted == bytes {
            return false;
        }
        *value =
            serde_json::Value::String(base64::engine::general_purpose::URL_SAFE.encode(redacted));
        true
    }
    /// Sanitize validated provider envelopes. Fixed schema keys and closed
    /// discriminants survive; open payload bags never inherit those exemptions.
    /// Individual documents redact exact values; use the sequence projection
    /// for deltas, where decoded payload fragments are matched together.
    pub fn redact_provider_json(&self, value: &mut serde_json::Value) -> bool {
        self.redact_provider_sequence(std::slice::from_mut(value))
    }

    /// Protect open user JSON, including private values rendered as primitives.
    /// Trusted numeric measurements must use their owning typed projection instead.
    pub fn redact_arbitrary_json(&self, value: &mut serde_json::Value) -> bool {
        self.redact_provider_value(value, true)
    }

    fn redact_provider_value(&self, value: &mut serde_json::Value, arbitrary: bool) -> bool {
        if self.is_empty() {
            return false;
        }
        match value {
            serde_json::Value::String(text) => {
                if arbitrary
                    && let Ok(mut decoded) = serde_json::from_str::<serde_json::Value>(text)
                    && self.redact_provider_value(&mut decoded, true)
                {
                    *text = decoded.to_string();
                    return true;
                }
                let redacted = self.redact_text(text);
                let changed = *text != redacted;
                *text = redacted;
                changed
            }
            serde_json::Value::Array(items) => items.iter_mut().fold(false, |changed, item| {
                self.redact_provider_value(item, arbitrary) | changed
            }),
            serde_json::Value::Object(object) => {
                let mut changed = false;
                if arbitrary {
                    changed |= self.redact_json(value);
                    if let serde_json::Value::Object(object) = value {
                        for child in object.values_mut() {
                            changed |= self.redact_provider_value(child, true);
                        }
                    }
                    return changed;
                }
                // Only names belonging to the fixed provider envelope are
                // structural. Unknown extension names are arbitrary data.
                let fixed = [
                    "type",
                    "object",
                    "status",
                    "role",
                    "id",
                    "item_id",
                    "call_id",
                    "response",
                    "output",
                    "input",
                    "content",
                    "part",
                    "item",
                    "delta",
                    "text",
                    "arguments",
                    "metadata",
                    "parameters",
                    "input_schema",
                    "extra_body",
                    "tools",
                    "tool_calls",
                    "function",
                    "name",
                    "choices",
                    "message",
                    "messages",
                    "temperature",
                    "max_tokens",
                    "stream",
                    "stream_options",
                    "index",
                    "output_index",
                    "content_index",
                    "sequence_number",
                    "usage",
                    "input_tokens",
                    "output_tokens",
                    "total_tokens",
                    "prompt_tokens",
                    "completion_tokens",
                    "model",
                    "created",
                    "created_at",
                    "finish_reason",
                    "stop_reason",
                    "content_block",
                    "partial_json",
                    "cache_creation_input_tokens",
                    "cache_read_input_tokens",
                    "error",
                    "code",
                    "refusal",
                    "annotations",
                    "logprobs",
                ];
                let unknown: Vec<_> = object
                    .keys()
                    .filter(|key| !fixed.contains(&key.as_str()))
                    .cloned()
                    .collect();
                let mut extensions = serde_json::Map::new();
                for key in unknown {
                    if let Some(child) = object.remove(&key) {
                        extensions.insert(key, child);
                    }
                }
                let mut extensions = serde_json::Value::Object(extensions);
                changed |= self.redact_json(&mut extensions);
                if let serde_json::Value::Object(extensions) = extensions {
                    for (mut key, child) in extensions {
                        while object.contains_key(&key) {
                            key.push('#');
                        }
                        object.insert(key, child);
                    }
                }
                let tool_input =
                    object.get("type").and_then(serde_json::Value::as_str) == Some("tool_use");
                let argument_delta = object.get("type").and_then(serde_json::Value::as_str)
                    == Some("response.function_call_arguments.delta");
                for (key, child) in object.iter_mut() {
                    let closed = match key.as_str() {
                        "type" | "object" => child.as_str().is_some_and(|kind| {
                            matches!(
                                kind,
                                "response"
                                    | "message"
                                    | "function"
                                    | "function_call"
                                    | "function_call_output"
                                    | "output_text"
                                    | "input_text"
                                    | "input_image"
                                    | "refusal"
                                    | "response.created"
                                    | "response.in_progress"
                                    | "response.completed"
                                    | "response.failed"
                                    | "response.incomplete"
                                    | "response.output_text.delta"
                                    | "response.output_text.done"
                                    | "response.function_call_arguments.delta"
                                    | "response.function_call_arguments.done"
                                    | "response.output_item.added"
                                    | "response.output_item.done"
                                    | "response.content_part.added"
                                    | "response.content_part.done"
                                    | "chat.completion"
                                    | "chat.completion.chunk"
                                    | "message_start"
                                    | "message_delta"
                                    | "message_stop"
                                    | "content_block_start"
                                    | "content_block_delta"
                                    | "content_block_stop"
                                    | "ping"
                                    | "text_delta"
                                    | "input_json_delta"
                                    | "text"
                                    | "tool_use"
                                    | "tool_result"
                            )
                        }),
                        "status" => child.as_str().is_some_and(|status| {
                            matches!(
                                status,
                                "completed"
                                    | "in_progress"
                                    | "incomplete"
                                    | "failed"
                                    | "cancelled"
                                    | "queued"
                            )
                        }),
                        "finish_reason" | "stop_reason" => child.as_str().is_some_and(|reason| {
                            matches!(
                                reason,
                                "stop"
                                    | "length"
                                    | "tool_calls"
                                    | "function_call"
                                    | "content_filter"
                                    | "end_turn"
                                    | "max_tokens"
                                    | "stop_sequence"
                                    | "tool_use"
                                    | "pause_turn"
                                    | "refusal"
                            )
                        }),
                        "role" => child.as_str().is_some_and(|role| {
                            matches!(role, "assistant" | "user" | "system" | "developer" | "tool")
                        }),
                        _ => false,
                    };
                    if !closed {
                        changed |= self.redact_provider_value(
                            child,
                            (tool_input && key == "input")
                                || (argument_delta && key == "delta")
                                || key == "partial_json"
                                || matches!(
                                    key.as_str(),
                                    "arguments"
                                        | "metadata"
                                        | "parameters"
                                        | "input_schema"
                                        | "extra_body"
                                ),
                        );
                    }
                }
                changed
            }
            serde_json::Value::Number(_) | serde_json::Value::Bool(_) | serde_json::Value::Null
                if arbitrary =>
            {
                let original = value.to_string();
                let redacted = self.redact_text(&original);
                if redacted == original {
                    false
                } else {
                    *value = serde_json::Value::String(redacted);
                    true
                }
            }
            _ => false,
        }
    }

    /// Sanitize consecutive decoded provider documents with bounded rolling
    /// credential matching. Equal payload paths and provider item/choice IDs
    /// define a stream; unrelated/interleaved identities never join. Retained
    /// documents are mutated retroactively when a later fragment completes a
    /// match. Only matched bytes are removed, not unrelated prose.
    pub fn redact_provider_sequence(&self, values: &mut [serde_json::Value]) -> bool {
        fn collect(value: &serde_json::Value, path: String, output: &mut Vec<(String, String)>) {
            match value {
                serde_json::Value::String(text) => {
                    // Closed discriminants and identity fields are not payload streams.
                    let key = path.rsplit('/').next().unwrap_or("");
                    let arbitrary = path.split('/').any(|part| {
                        matches!(
                            part,
                            "arguments" | "metadata" | "parameters" | "input_schema" | "extra_body"
                        )
                    });
                    if arbitrary
                        || !matches!(
                            key,
                            "type"
                                | "object"
                                | "status"
                                | "role"
                                | "id"
                                | "item_id"
                                | "call_id"
                                | "stop_reason"
                                | "finish_reason"
                        )
                    {
                        output.push((path, text.clone()));
                    }
                }
                serde_json::Value::Array(items) => {
                    for (index, item) in items.iter().enumerate() {
                        collect(item, format!("{path}/{index}"), output);
                    }
                }
                serde_json::Value::Object(object) => {
                    for (key, child) in object {
                        let key = key.replace('~', "~0").replace('/', "~1");
                        collect(child, format!("{path}/{key}"), output);
                    }
                }
                _ => {}
            }
        }
        if self.is_empty() {
            return false;
        }
        // Each decoded byte retains the entire original escape-atom span.
        // Retained capture bytes bound source storage; matcher state is bounded
        // by the largest credential. No second argument-size limit is invented.
        fn inner_string_spans(
            scope: &SecretValues,
            source: &[(u8, usize, usize)],
            entries: &mut [(usize, String, String, Vec<bool>)],
            max: usize,
        ) {
            let mut at = 0;
            let mut quoted = false;
            let mut window: std::collections::VecDeque<(u8, usize, usize)> =
                std::collections::VecDeque::new();
            while at < source.len() {
                let byte = source[at].0;
                if byte == b'"' {
                    quoted = !quoted;
                    window.clear();
                    at += 1;
                    continue;
                }
                if !quoted {
                    at += 1;
                    continue;
                }
                if source[at..]
                    .iter()
                    .take(ENV_REDACTED_VALUE.len())
                    .map(|part| part.0)
                    .eq(ENV_REDACTED_VALUE.bytes())
                {
                    at += ENV_REDACTED_VALUE.len();
                    window.clear();
                    continue;
                }
                let start = at;
                let (decoded, length) = if byte == b'\\' {
                    let Some(next) = source.get(at + 1).map(|part| part.0) else {
                        break;
                    };
                    let mut length = if next == b'u' { 6 } else { 2 };
                    if next == b'u' && at + 6 <= source.len() {
                        let code = source[at + 2..at + 6].iter().try_fold(0u16, |code, part| {
                            hex_value(part.0).map(|digit| code * 16 + u16::from(digit))
                        });
                        if code.is_some_and(|code| (0xd800..=0xdbff).contains(&code)) {
                            length = 12;
                        }
                    }
                    if at + length > source.len() {
                        break;
                    }
                    let mut literal = vec![b'"'];
                    literal.extend(source[at..at + length].iter().map(|part| part.0));
                    literal.push(b'"');
                    match serde_json::from_slice::<String>(&literal) {
                        Ok(decoded) => (decoded.into_bytes(), length),
                        Err(_) => {
                            // Invalid escape syntax cannot contribute a valid
                            // decoded argument string; do not bridge across it.
                            window.clear();
                            at += length;
                            continue;
                        }
                    }
                } else {
                    (vec![byte], 1)
                };
                at += length;
                for byte in decoded {
                    window.push_back((byte, start, at));
                    while window.len() > max {
                        window.pop_front();
                    }
                    for secret in &scope.0 {
                        if window.len() >= secret.len()
                            && window
                                .iter()
                                .rev()
                                .take(secret.len())
                                .map(|part| part.0)
                                .eq(secret.bytes().rev())
                        {
                            for &(_, begin, end) in window.iter().rev().take(secret.len()) {
                                for &(_, owner, offset) in &source[begin..end] {
                                    entries[owner].3[offset] = true;
                                }
                            }
                        }
                    }
                }
            }
        }
        let max = self.0.iter().map(String::len).max().unwrap_or(0);
        let mut entries = Vec::new();
        let mut groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (document, value) in values.iter().enumerate() {
            let identity = format!(
                "{}:{}:{}:{}",
                value["item_id"], value["output_index"], value["content_index"], value["index"]
            );
            let mut strings = Vec::new();
            collect(value, String::new(), &mut strings);
            for (path, text) in strings {
                let index = entries.len();
                let semantic_path =
                    if path == "/text" && value["type"] == "response.output_text.delta" {
                        "/delta"
                    } else {
                        &path
                    };
                groups
                    .entry(format!("{identity}:{semantic_path}"))
                    .or_default()
                    .push(index);
                let mask = vec![false; text.len()];
                entries.push((document, path, text, mask));
            }
        }
        for group in groups.values() {
            let mut window: std::collections::VecDeque<(u8, usize, usize)> =
                std::collections::VecDeque::new();
            let mut previous: Option<usize> = None;
            for &entry in group {
                let document = entries[entry].0;
                if previous.is_some_and(|previous| {
                    document > previous
                        && values[previous + 1..document].iter().any(|value| {
                            value["delta"].is_string()
                                || value
                                    .pointer("/delta/text")
                                    .is_some_and(serde_json::Value::is_string)
                                || value
                                    .pointer("/delta/partial_json")
                                    .is_some_and(serde_json::Value::is_string)
                                || (value["type"] == "response.output_text.delta"
                                    && value["text"].is_string())
                        })
                }) {
                    window.clear();
                }
                previous = Some(document);
                let bytes = entries[entry].2.as_bytes().to_vec();
                let mut skip_until = 0;
                for (at, byte) in bytes.iter().copied().enumerate() {
                    if bytes[at..].starts_with(ENV_REDACTED_VALUE.as_bytes()) {
                        skip_until = at + ENV_REDACTED_VALUE.len();
                        window.clear();
                    }
                    if at < skip_until {
                        continue;
                    }
                    window.push_back((byte, entry, at));
                    while window.len() > max {
                        window.pop_front();
                    }
                    for secret in &self.0 {
                        if window.len() >= secret.len()
                            && window
                                .iter()
                                .rev()
                                .take(secret.len())
                                .map(|(byte, _, _)| *byte)
                                .eq(secret.bytes().rev())
                        {
                            for &(_, owner, offset) in window.iter().rev().take(secret.len()) {
                                entries[owner].3[offset] = true;
                            }
                        }
                    }
                }
            }
        }
        for group in groups.values() {
            let mut source = Vec::new();
            let mut previous: Option<usize> = None;
            for &entry in group {
                let (document, path, text, _) = &entries[entry];
                let is_arguments = path.ends_with("/arguments")
                    || path.ends_with("/partial_json")
                    || (path == "/delta"
                        && values[*document]["type"] == "response.function_call_arguments.delta");
                if !is_arguments {
                    continue;
                }
                let interrupted = previous.is_some_and(|previous| {
                    *document > previous
                        && values[previous + 1..*document].iter().any(|value| {
                            value["delta"].is_string()
                                || value
                                    .pointer("/delta/text")
                                    .is_some_and(serde_json::Value::is_string)
                                || value
                                    .pointer("/delta/partial_json")
                                    .is_some_and(serde_json::Value::is_string)
                                || (value["type"] == "response.output_text.delta"
                                    && value["text"].is_string())
                        })
                });
                let document = *document;
                let bytes = text.as_bytes().to_vec();
                if interrupted {
                    inner_string_spans(self, &source, &mut entries, max);
                    source.clear();
                }
                previous = Some(document);
                source.extend(
                    bytes
                        .into_iter()
                        .enumerate()
                        .map(|(at, byte)| (byte, entry, at)),
                );
            }
            inner_string_spans(self, &source, &mut entries, max);
        }
        let mut changed = false;
        for (document, path, text, mask) in entries {
            if mask.iter().any(|matched| *matched) {
                let mut redacted = Vec::new();
                let mut inside = false;
                for (byte, matched) in text.bytes().zip(mask) {
                    if matched {
                        if !inside {
                            redacted.extend_from_slice(ENV_REDACTED_VALUE.as_bytes());
                        }
                    } else {
                        redacted.push(byte);
                    }
                    inside = matched;
                }
                if let Some(value) = values[document].pointer_mut(&path) {
                    *value = serde_json::Value::String(
                        String::from_utf8(redacted).unwrap_or_else(|_| ENV_REDACTED_VALUE.into()),
                    );
                    changed = true;
                }
            }
        }
        for value in values {
            changed |= self.redact_provider_value(value, false);
        }
        changed
    }

    /// Redact complete SSE capture payloads semantically, retaining SSE framing.
    /// Multiline data is decoded as one JSON document. Invalid or truncated
    /// documents fail closed with an explicit label. Marks within a rewritten
    /// frame map to its start; its end is released only at the original end.
    pub fn redact_sse_bytes_with_offsets(
        &self,
        bytes: &[u8],
        offsets: &[u64],
    ) -> (Vec<u8>, Vec<u64>) {
        if self.is_empty() {
            return (bytes.to_vec(), offsets.to_vec());
        }
        // `replace` allocates a full-length copy unconditionally; a captured
        // response almost never carries CRLF, so only normalize when one is
        // actually present. `replace` is a no-op on a string without `\r`.
        let lossy = String::from_utf8_lossy(bytes);
        let normalized = if lossy.contains('\r') {
            std::borrow::Cow::Owned(lossy.replace("\r\n", "\n"))
        } else {
            lossy
        };
        // One pass over the frames: the decode result is both the document and
        // the validity signal. A frame that fails to decode is exactly the
        // frame the invalid check flags, and it keeps its `Null` sentinel.
        let mut documents: Vec<serde_json::Value> = Vec::new();
        let mut invalid = false;
        for frame in normalized.split("\n\n") {
            let data = frame
                .lines()
                .filter_map(|line| line.strip_prefix("data:"))
                .map(|line| line.strip_prefix(' ').unwrap_or(line))
                .collect::<Vec<_>>()
                .join("\n");
            match serde_json::from_str(&data) {
                Ok(document) => documents.push(document),
                Err(_) => {
                    documents.push(serde_json::Value::Null);
                    if !data.is_empty() && data != "[DONE]" {
                        invalid = true;
                    }
                }
            }
        }
        let changed = self.redact_provider_sequence(&mut documents);
        let framing_changed = normalized
            .lines()
            .filter(|line| !line.starts_with("data:"))
            .any(|line| {
                if let Some(event) = line.strip_prefix("event:") {
                    let mut kind = serde_json::json!({"type": event.trim()});
                    self.redact_provider_json(&mut kind)
                } else if let Some((name, payload)) = line.split_once(':') {
                    (!matches!(name, "id" | "retry" | "") && self.contains_text(name))
                        || self.contains_text(payload)
                } else {
                    self.contains_text(line)
                }
            });
        if !changed && !invalid && !framing_changed {
            return (bytes.to_vec(), offsets.to_vec());
        }
        let mut document_index = 0;
        let mut output = Vec::new();
        let mut spans = Vec::new();
        let mut cursor = 0;
        while cursor < bytes.len() {
            let remaining = &bytes[cursor..];
            let delimiter = remaining
                .windows(2)
                .position(|part| part == b"\n\n")
                .map(|at| (at, 2))
                .into_iter()
                .chain(
                    remaining
                        .windows(4)
                        .position(|part| part == b"\r\n\r\n")
                        .map(|at| (at, 4)),
                )
                .min_by_key(|(at, _)| *at);
            let (length, separator) = delimiter.unwrap_or((remaining.len(), 0));
            let end = cursor + length + separator;
            let start = output.len();
            let frame = String::from_utf8_lossy(&remaining[..length]);
            let mut data = Vec::new();
            for line in frame.lines() {
                if let Some(payload) = line.strip_prefix("data:") {
                    data.push(payload.strip_prefix(' ').unwrap_or(payload));
                } else {
                    if let Some(event) = line.strip_prefix("event:") {
                        let mut kind = serde_json::json!({"type": event.trim()});
                        self.redact_provider_json(&mut kind);
                        output.extend_from_slice(b"event: ");
                        output.extend_from_slice(
                            kind["type"]
                                .as_str()
                                .unwrap_or(ENV_REDACTED_VALUE)
                                .as_bytes(),
                        );
                    } else if let Some((name, payload)) = line.split_once(':') {
                        if matches!(name, "id" | "retry" | "") {
                            output.extend_from_slice(name.as_bytes());
                        } else {
                            output.extend_from_slice(self.redact_text(name).as_bytes());
                        }
                        output.push(b':');
                        output.extend_from_slice(self.redact_text(payload).as_bytes());
                    } else {
                        output.extend_from_slice(self.redact_text(line).as_bytes());
                    }
                    output.push(b'\n');
                }
            }
            if !data.is_empty() {
                let joined = data.join("\n");
                output.extend_from_slice(b"data: ");
                if joined == "[DONE]" {
                    output.extend_from_slice(b"[DONE]");
                } else if serde_json::from_str::<serde_json::Value>(&joined).is_ok() {
                    if let Some(value) = documents.get(document_index) {
                        output.extend_from_slice(value.to_string().as_bytes());
                    } else {
                        output.extend_from_slice(b"[REDACTED:invalid-provider-payload]");
                    }
                } else {
                    output.extend_from_slice(b"[REDACTED:invalid-provider-payload]");
                }
                output.push(b'\n');
            }
            output.push(b'\n');
            spans.push((cursor, end, start, output.len()));
            cursor = end;
            document_index += 1;
        }
        let marks = offsets
            .iter()
            .map(|offset| {
                for &(start, end, new_start, new_end) in &spans {
                    if *offset < end as u64 {
                        return new_start as u64;
                    }
                    if *offset == end as u64 {
                        return new_end as u64;
                    }
                    let _ = start;
                }
                output.len() as u64
            })
            .collect();
        (output, marks)
    }

    /// Redact object keys without traversing their values. Renamed keys get
    /// deterministic collision-free markers, never overwriting an existing member.
    pub fn redact_json_keys(&self, value: &mut serde_json::Value) -> bool {
        self.redact_json_keys_except(value, None)
    }

    /// Redact object keys except one closed protocol key. The exempt key stays
    /// in the collision set, so another dynamic key cannot take its place.
    pub fn redact_json_keys_except(
        &self,
        value: &mut serde_json::Value,
        exempt: Option<&str>,
    ) -> bool {
        let serde_json::Value::Object(values) = value else {
            return false;
        };
        let original = std::mem::take(values);
        let reserved: std::collections::BTreeSet<_> = original.keys().cloned().collect();
        let mut changed = false;
        for (key, child) in original {
            if exempt == Some(key.as_str()) {
                values.insert(key, child);
                continue;
            }
            let mut sanitized = self.redact_text(&key);
            if sanitized != key {
                changed = true;
                let base = sanitized.clone();
                let mut index = 0;
                while reserved.contains(&sanitized) || values.contains_key(&sanitized) {
                    index += 1;
                    sanitized = format!("{base}#{index}");
                }
            }
            values.insert(sanitized, child);
        }
        changed
    }

    /// Redact arbitrary JSON keys and values. Renamed keys get deterministic
    /// collision-free markers, never overwriting an existing member.
    pub fn redact_json(&self, value: &mut serde_json::Value) -> bool {
        match value {
            serde_json::Value::String(text) => {
                let redacted = self.redact_text(text);
                if *text == redacted {
                    false
                } else {
                    *text = redacted;
                    true
                }
            }
            serde_json::Value::Array(values) => values
                .iter_mut()
                .fold(false, |changed, value| self.redact_json(value) | changed),
            serde_json::Value::Object(values) => {
                let original = std::mem::take(values);
                let reserved: std::collections::BTreeSet<_> = original.keys().cloned().collect();
                let mut changed = false;
                for (key, mut child) in original {
                    changed |= self.redact_json(&mut child);
                    let mut sanitized = self.redact_text(&key);
                    if sanitized != key {
                        changed = true;
                        let base = sanitized.clone();
                        let mut index = 0;
                        while reserved.contains(&sanitized) || values.contains_key(&sanitized) {
                            index += 1;
                            sanitized = format!("{base}#{index}");
                        }
                    }
                    values.insert(sanitized, child);
                }
                changed
            }
            _ => false,
        }
    }
}

/// Redact an independent serialized configuration with the same all-occurrence
/// token policy as record backing. No decoded value supplies emitted bytes.
pub fn redact_raw_json_text(
    text: &str,
    inventory: &SecretValues,
    limits: crate::fsio::raw_json::RawJsonLimits,
) -> Result<String, crate::fsio::raw_json::RawJsonError> {
    if text.len() > limits.max_bytes {
        return Err(crate::fsio::raw_json::RawJsonError::Limit);
    }
    let edits = redact_raw_records(text, inventory, limits)?;
    crate::fsio::raw_json::apply_substitutions(text, &edits, limits)
}

/// Inspect every raw key and string occurrence before recording privacy edits.
/// The decoded parse is only an admission oracle; untouched bytes remain raw.
pub fn redact_raw_records(
    raw: &str,
    inventory: &SecretValues,
    limits: crate::fsio::raw_json::RawJsonLimits,
) -> Result<Vec<crate::fsio::raw_json::Substitution>, crate::fsio::raw_json::RawJsonError> {
    use crate::fsio::raw_json::{
        DuplicatePolicy, KeyToken, RawJsonError, RawJsonLimits, Span, Substitution, Visitor,
        bounded_json, inspect_finite, visit,
    };

    struct Redactor<'a> {
        inventory: &'a SecretValues,
        limits: RawJsonLimits,
        edits: Vec<Substitution>,
        encoded_bytes: usize,
    }
    impl Redactor<'_> {
        fn replace(&mut self, span: Span, decoded: &str) -> Result<(), RawJsonError> {
            let encoded = bounded_json(decoded, false, self.limits.max_bytes)?;
            self.encoded_bytes = self
                .encoded_bytes
                .checked_add(encoded.len())
                .filter(|bytes| *bytes <= self.limits.max_bytes)
                .ok_or(RawJsonError::Limit)?;
            self.edits.push(Substitution { span, encoded });
            Ok(())
        }
    }
    impl Visitor for Redactor<'_> {
        fn value(
            &mut self,
            _: &[String],
            span: Span,
            string: Option<&str>,
        ) -> Result<(), RawJsonError> {
            if let Some(text) = string {
                let redacted = self.inventory.redact_text(text);
                if redacted != text {
                    self.replace(span, &redacted)?;
                }
            }
            Ok(())
        }

        fn object_keys(&mut self, _: Span, keys: &[KeyToken]) -> Result<(), RawJsonError> {
            let reserved: std::collections::BTreeSet<_> =
                keys.iter().map(|key| key.decoded.as_str()).collect();
            let mut assigned = std::collections::BTreeSet::new();
            let mut names: BTreeMap<String, String> = BTreeMap::new();
            for key in keys {
                let sanitized = if let Some(name) = names.get(&key.decoded) {
                    name.clone()
                } else {
                    let mut name = self.inventory.redact_text(&key.decoded);
                    if name != key.decoded {
                        let base = name.clone();
                        let mut index = 0usize;
                        while reserved.contains(name.as_str()) || assigned.contains(&name) {
                            index += 1;
                            name = format!("{base}#{index}");
                        }
                    }
                    assigned.insert(name.clone());
                    names.insert(key.decoded.clone(), name.clone());
                    name
                };
                if sanitized != key.decoded {
                    self.replace(key.span, &sanitized)?;
                }
            }
            Ok(())
        }
    }

    inspect_finite(raw, limits)?;
    let mut redactor = Redactor {
        inventory,
        limits,
        edits: Vec::new(),
        encoded_bytes: 0,
    };
    visit(
        raw,
        limits,
        DuplicatePolicy::RedactAllOccurrences,
        &mut redactor,
    )?;
    Ok(redactor.edits)
}

/// Return a copy of `headers` with every sensitive value replaced by
/// [`REDACTED_VALUE`]. Key case and non-sensitive values pass through.
pub fn redact_header_map<'a>(
    headers: impl IntoIterator<Item = (&'a String, &'a String)>,
) -> BTreeMap<String, String> {
    headers
        .into_iter()
        .map(|(name, value)| {
            let value = if is_sensitive_header_name(name) {
                REDACTED_VALUE.to_string()
            } else {
                value.clone()
            };
            (name.clone(), value)
        })
        .collect()
}

/// Any scheme followed by `://` then userinfo up to the last `@` in the
/// authority. The userinfo segment is bounded by `/?#` so `@` inside a path or
/// query string (e.g. `/users@example.com`, `?email=a@b.com`) is never matched.
///
/// The segment deliberately does not exclude `@`. A password may itself contain
/// one — `postgresql://u:p@ss@host/db` — and excluding `@` stops the match at
/// the first one, redacting only `u:p` and leaving the password's tail (`ss`)
/// in the output. Greedy matching to the last `@` in the authority redacts the
/// whole userinfo instead.
///
/// This is a deliberate divergence from the pinned oracle,
/// which excludes `@` and leaks that tail;
/// the threat is embedded credentials escaping redaction.
static SCHEME_USERINFO: LazyLock<Regex> = LazyLock::new(|| {
    crate::literal_regex::literal_regex(r"([A-Za-z][A-Za-z0-9+.\-]*://)([^/?#]+)@")
});

/// Protocol-relative authority userinfo, recognized only at the start of an
/// origin-relative control value. The general bare-userinfo pass stays skipped.
static SCHEME_RELATIVE_USERINFO: LazyLock<Regex> =
    LazyLock::new(|| crate::literal_regex::literal_regex(r"^(//[^/?#]+)@"));

/// Bare `user:pass@host` userinfo with no scheme prefix; requires `:` before
/// `@` and applies only when the scheme pass changed nothing and the URL has
/// no `://` at all.
///
/// Deliberately diverges from the current oracle, which bounds this class at
/// `/`, `?` and `#`. A bare password may contain those characters; excluding
/// them leaves `user:pa/ss@host` unredacted. Retaining the earlier `[^@]+`
/// class removes the whole credential. The cost is that a password containing
/// `@` still leaks its tail in this form, which the scheme pass does not.
static BARE_USERINFO: LazyLock<Regex> =
    LazyLock::new(|| crate::literal_regex::literal_regex(r"^([^@:]+:[^@]+)@"));

/// One query parameter's separator, raw name, and value spans. Only the value
/// span is rewritten on a match; rebuilding through a URL parser would
/// additionally normalize escaping, parameter ordering, and path bytes,
/// changing URLs that carry no credentials at all.
static QUERY_PARAMETER: LazyLock<Regex> =
    LazyLock::new(|| crate::literal_regex::literal_regex(r"([?&])([^=&#]*)=([^&#]*)"));

/// Credential-carrying query parameter names, full-matched case-insensitively
/// against the percent-decoded name. Ports the oracle's
/// `_SENSITIVE_URL_QUERY_PARAMETER_NAME_PATTERN`.
static SENSITIVE_QUERY_NAME: LazyLock<Regex> = LazyLock::new(|| {
    crate::literal_regex::literal_regex(concat!(
        r"(?i)^(?:",
        r"api[-_ ]?key|apikey|key|token|access[-_ ]?token|auth[-_ ]?token|",
        r"bearer[-_ ]?token|id[-_ ]?token|refresh[-_ ]?token|secret|",
        r"client[-_ ]?secret|password|passwd|credential|access[-_ ]?key[-_ ]?id|",
        r"awsaccesskeyid|sig|signature|x-amz-signature|x-amz-security-token|",
        r"x-amz-credential|x-goog-signature|x-goog-credential",
        r")$"
    ))
});

/// Redact credentials in URL userinfo and sensitive query parameters.
///
/// Ports the oracle's `redact_url` (pinned ai-dynamo/aiperf @ 80662af4).
/// Handles URIs of any scheme (http,
/// https, postgresql, mysql, sqlite, file, ...) plus bare `user:pass@host`,
/// and returns the input unchanged when no credentials are embedded. Being
/// string-based, it still redacts URLs the `url` crate refuses to parse (an
/// out-of-range port, say) — exactly the inputs a parse-based redactor leaks.
///
/// Deliberately diverges from the current oracle in two credential cases. The
/// oracle's scheme userinfo class excludes `@`, so
/// `postgresql://u:p@ss@host/db` redacts only `u:p` and leaks the password's
/// tail; the scheme pass matches to the last `@` in the authority instead. Its
/// bare class excludes `/`, `?` and `#`, which leaks a bare password containing
/// one of those characters; the native bare class retains the whole credential.
pub fn redact_url(url: &str) -> String {
    let result = redact_scheme_userinfo(url);
    let result = if result == url && !url.contains("://") {
        BARE_USERINFO
            .replace(&result, format!("{REDACTED_VALUE}@"))
            .into_owned()
    } else {
        result
    };
    redact_sensitive_query_parameters(&result)
}

/// Redact scheme-qualified userinfo without applying the scheme-less heuristic.
fn redact_scheme_userinfo(url: &str) -> String {
    SCHEME_USERINFO
        .replace_all(url, format!("${{1}}{REDACTED_VALUE}@"))
        .into_owned()
}

/// Restore a private URL without discarding a public content-pin fragment.
///
/// Host-side dataset pinning redacts credentials but deliberately leaves the
/// `#sha256=<64 hex>` fragment public. Secret transports replace the credential
/// portion, not that public pin. The returned value preserves an existing pin or
/// attaches the encoded one, and is accepted only when its redacted topology is
/// byte-identical to the public URL. Inputs without that fragment retain the
/// original exact-redaction behavior.
#[must_use]
pub fn restore_url_with_public_pin(secret: &str, public: &str) -> Option<String> {
    let Some((_, digest)) = public.split_once("#sha256=") else {
        return (redact_url(secret) == public).then(|| secret.to_owned());
    };
    if digest.len() != 64 || !digest.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return None;
    }
    let restored = if secret.contains('#') {
        secret.to_owned()
    } else {
        format!("{secret}#sha256={digest}")
    };
    (redact_url(&restored) == public).then_some(restored)
}

/// Redact URL credentials in any scheme-qualified remote dataset path.
///
/// The gate is "does this value start with a URI scheme", not "is this one of
/// the schemes the dataset fetcher accepts": a credential is a credential
/// whatever the scheme, and a path the run cannot fetch (`gs://`, `az://`, a
/// typo'd `htps://`) must still not persist its userinfo or query signature on
/// the CR or in the exported `input_config`. The run fails closed later, at
/// reference parsing, without ever having carried the secret. Local paths have
/// no `scheme://` prefix and stay byte-stable rather than being rewritten by
/// the scheme-less userinfo heuristic (`C:/corpus/user@corp.jsonl`,
/// `data:v2/user@corp.jsonl`). Scheme parsing is case-insensitive, unlike
/// filesystem path syntax.
///
/// A `${VAR}` reference is never proof about the *whole* value. A remote path
/// that mixes an authored reference with a cleartext credential — a presigned
/// signature next to a `${TAG:public}` default, say — still carries a bearer
/// credential, so the credential spans of a scheme-qualified path are redacted
/// whether or not a reference also appears in it. A reference in a
/// non-credential position keeps its bytes; one that occupies a credential
/// position (userinfo or a sensitive query value) becomes [`REDACTED_VALUE`],
/// which is an unresolved marker and therefore fails closed instead of
/// executing as a literal reference. The same holds for a reference that wraps
/// the whole value: `${DATASET_URL:https://user:pass@host/x.jsonl}` keeps its
/// reference bytes and loses the userinfo, which makes it a fail-closed marker
/// that the Secret-backed `AIPERF_INJECTED_DATASET_URLS` transport must fill.
pub fn redact_dataset_path(path: &str) -> String {
    if is_scheme_qualified(path) {
        redact_url(path)
    } else {
        path.to_owned()
    }
}

/// Return a copy of `headers` with sensitive values replaced by [`REDACTED_VALUE`].
///
/// Every sensitive-named entry is replaced, regardless of its value's type;
/// values of non-sensitive entries pass through unchanged.
pub fn redact_headers(headers: &Value) -> Value {
    let Some(map) = headers.as_object() else {
        return headers.clone();
    };
    let mut out = Map::new();
    for (key, value) in map {
        // Python lowercases with `str.lower` (full Unicode: the Kelvin sign
        // U+212A lowers to `k`), while the core matcher folds ASCII only, so
        // lower first and let the core matcher own the name policy.
        if is_sensitive_header_name(&key.to_lowercase()) {
            out.insert(key.clone(), Value::String(REDACTED_VALUE.to_owned()));
        } else {
            out.insert(key.clone(), value.clone());
        }
    }
    Value::Object(out)
}

/// Redact credential-bearing endpoint request templates in place.
///
/// A template whose body carries a credential loses the body (an opaque template
/// loses itself). The recursive open-bag walk ([`redact_recursive_metadata`])
/// redacts the remaining credential-named keys regardless of value type, and
/// redacts URL credentials on benign string leaves.
/// This is the policy the exported `input_config` applies, so the persisted and
/// served spec is not the weaker boundary.
fn redact_request_templates_and_extras(endpoint: &mut Map<String, Value>) {
    fn redact_template(template: &mut Value) {
        if !crate::config::redact::endpoint_template_contains_credentials(template) {
            return;
        }
        match template.as_object_mut().and_then(|map| map.get_mut("body")) {
            Some(body) => *body = Value::String(REDACTED_VALUE.to_owned()),
            None => *template = Value::String(REDACTED_VALUE.to_owned()),
        }
    }

    if let Some(template) = endpoint.get_mut("template") {
        redact_template(template);
    }
    if let Some(extra) = endpoint.get_mut("extra")
        && let Some(template) = extra
            .as_object_mut()
            .and_then(|extra| extra.get_mut("payload_template"))
    {
        redact_template(template);
    }
}

/// Redact URL credentials in every string of `value` (a URL string or a list of
/// them); other shapes are left untouched.
fn redact_url_strings(value: &mut Value) {
    match value {
        Value::String(text) => *text = redact_url(text),
        Value::Array(items) => items.iter_mut().for_each(redact_url_strings),
        _ => {}
    }
}

/// Redact the server-metrics and GPU-telemetry scrape URLs and the
/// exporter/sink URLs, in both the CR spelling and the snake_case model dump.
fn redact_scrape_and_sink_urls(benchmark: &mut Map<String, Value>) {
    for section in [
        "serverMetrics",
        "server_metrics",
        "gpuTelemetry",
        "gpu_telemetry",
    ] {
        match benchmark.get_mut(section) {
            Some(value @ (Value::String(_) | Value::Array(_))) => redact_url_strings(value),
            Some(Value::Object(fields)) => {
                for key in ["urls", "url"] {
                    if let Some(value) = fields.get_mut(key) {
                        redact_url_strings(value);
                    }
                }
            }
            _ => {}
        }
    }
    let redact_sink = |fields: Option<&mut Map<String, Value>>, keys: &[&str]| {
        if let Some(fields) = fields {
            for key in keys {
                if let Some(value) = fields.get_mut(*key) {
                    redact_url_strings(value);
                }
            }
        }
    };
    redact_sink(
        benchmark.get_mut("otel").and_then(Value::as_object_mut),
        &["metricsUrl", "metrics_url"],
    );
    redact_sink(
        benchmark.get_mut("mlflow").and_then(Value::as_object_mut),
        &["trackingUri", "tracking_uri"],
    );
    redact_sink(
        benchmark.get_mut("wandb").and_then(Value::as_object_mut),
        &["syncUrl", "sync_url"],
    );
    if let Some(export) = benchmark.get_mut("export").and_then(Value::as_object_mut) {
        redact_sink(
            export.get_mut("otel").and_then(Value::as_object_mut),
            &["endpoint"],
        );
        redact_sink(
            export.get_mut("mlflow").and_then(Value::as_object_mut),
            &["tracking_uri"],
        );
        redact_sink(
            export.get_mut("wandb").and_then(Value::as_object_mut),
            &["sync_url"],
        );
    }
}

/// Capture endpoint credentials that can also occur inside a control path.
/// Existing redaction markers are outputs, not newly discovered credentials.
fn endpoint_secret_values_with_unicode(
    endpoint: &Map<String, Value>,
    match_unicode: bool,
) -> SecretValues {
    let api_keys = ["apiKey", "api_key"]
        .into_iter()
        .filter_map(|key| endpoint.get(key))
        .filter_map(Value::as_str);
    let headers = endpoint
        .get("headers")
        .and_then(Value::as_object)
        .into_iter()
        .flat_map(|headers| headers.iter())
        .filter(|(name, _)| {
            is_sensitive_header_name(name)
                || (match_unicode && is_sensitive_header_name(&name.to_lowercase()))
        })
        .filter_map(|(_, value)| value.as_str());
    endpoint_secret_values_from_credentials(api_keys.chain(headers))
}

/// Capture API-key and sensitive-header values from runtime credentials,
/// including trimmed Bearer tokens. Existing redaction markers are ignored.
#[must_use]
pub fn endpoint_secret_values_from_credentials<'a>(
    credentials: impl IntoIterator<Item = &'a str>,
) -> SecretValues {
    let mut values: Vec<String> = credentials
        .into_iter()
        .filter(|value| ![REDACTED_VALUE, ENV_REDACTED_VALUE, LOCAL_SECRET_VALUE].contains(value))
        .map(str::to_owned)
        .collect();
    let bearer_tokens: Vec<String> = values
        .iter()
        .filter_map(|value| {
            value.split_once(' ').and_then(|(scheme, token)| {
                scheme
                    .eq_ignore_ascii_case("Bearer")
                    .then_some(token.trim())
            })
        })
        .map(str::to_owned)
        .collect();
    values.extend(bearer_tokens);
    SecretValues::new(values)
}

/// Capture the full public-exchange credential inventory, including sensitive
/// header names recognized by Python's full Unicode lowercase mapping.
#[must_use]
pub fn endpoint_secret_values(endpoint: &Map<String, Value>) -> SecretValues {
    endpoint_secret_values_with_unicode(endpoint, true)
}

/// Redact structural URL credentials first, protecting synthesized markers
/// from the exact-inventory pass. Control paths never use the bare-userinfo
/// heuristic: their colons and at-signs are legal bytes, even when an earlier
/// redaction removed the leading slash.
#[must_use]
pub fn redact_endpoint_path(raw: &str, secrets: &SecretValues) -> String {
    let structural = redact_scheme_userinfo(raw);
    let structural = if raw.starts_with("//") {
        SCHEME_RELATIVE_USERINFO
            .replace(&structural, format!("//{REDACTED_VALUE}@"))
            .into_owned()
    } else {
        structural
    };
    let structural = redact_sensitive_query_parameters(&structural);
    secrets
        .redact_url_exact(&structural)
        .replace(ENV_REDACTED_VALUE, REDACTED_VALUE)
}

/// Redact one serialized endpoint control-path field in place.
pub fn redact_endpoint_path_field(
    container: &mut Map<String, Value>,
    field: &str,
    secrets: &SecretValues,
) {
    if let Some(value) = container.get_mut(field)
        && let Some(raw) = value.as_str()
    {
        let redacted = redact_endpoint_path(raw, secrets);
        if redacted != raw {
            *value = Value::String(redacted);
        }
    }
}

/// Apply the endpoint mutations of `redact_endpoint_spec` to a benchmark
/// object known to hold an `endpoint` object.
fn redact_benchmark_endpoint(benchmark: &mut Value) {
    fn redact_endpoint(endpoint: &mut Map<String, Value>) {
        let secrets = endpoint_secret_values(endpoint);
        for field in ["path", "readinessPath", "readiness_path"] {
            redact_endpoint_path_field(endpoint, field, &secrets);
        }
        for reset_key in ["resetKvCache", "reset_kv_cache"] {
            if let Some(reset) = endpoint.get_mut(reset_key).and_then(Value::as_object_mut) {
                redact_endpoint_path_field(reset, "path", &secrets);
            }
        }
        for key in ["apiKey", "api_key"] {
            if endpoint.get(key).is_some_and(|value| !value.is_null()) {
                endpoint.insert(key.to_owned(), Value::String(REDACTED_VALUE.to_owned()));
            }
        }
        if endpoint.get("headers").is_some_and(Value::is_object) {
            let redacted = redact_headers(&endpoint["headers"]);
            endpoint.insert("headers".to_owned(), redacted);
        }
        for key in ["urls", "url"] {
            let Some(value) = endpoint.get(key) else {
                continue;
            };
            if let Some(url) = value.as_str() {
                endpoint.insert(key.to_owned(), Value::String(redact_url(url)));
            } else if let Some(list) = value.as_array() {
                let redacted: Vec<Value> = list
                    .iter()
                    .map(|entry| match entry.as_str() {
                        Some(url) => Value::String(redact_url(url)),
                        None => entry.clone(),
                    })
                    .collect();
                endpoint.insert(key.to_owned(), Value::Array(redacted));
            }
        }
        if let Some(proxy) = endpoint.get_mut("proxy")
            && let Some(url) = proxy.as_str()
        {
            *proxy = Value::String(redact_url(url));
        }
        redact_request_templates_and_extras(endpoint);
        for profiler_key in ["serverProfiler", "server_profiler"] {
            let Some(profiler) = endpoint
                .get_mut(profiler_key)
                .and_then(Value::as_object_mut)
            else {
                continue;
            };
            if let Some(urls) = profiler.get_mut("urls").and_then(Value::as_array_mut) {
                for url in urls {
                    if let Some(raw) = url.as_str() {
                        *url = Value::String(redact_url(raw));
                    }
                }
            }
            for path_key in ["startPath", "start_path", "stopPath", "stop_path"] {
                redact_endpoint_path_field(profiler, path_key, &secrets);
            }
            for body_key in ["startBody", "start_body"] {
                if profiler.get(body_key).is_some_and(|value| !value.is_null()) {
                    profiler.insert(
                        body_key.to_owned(),
                        Value::String(REDACTED_VALUE.to_owned()),
                    );
                }
            }
        }
    }

    if let Some(endpoint) = benchmark.get_mut("endpoint").and_then(Value::as_object_mut) {
        redact_endpoint(endpoint);
    }
    for profiles_key in ["endpoint_profiles", "endpointProfiles"] {
        if let Some(profiles) = benchmark
            .get_mut(profiles_key)
            .and_then(Value::as_object_mut)
        {
            for profile in profiles.values_mut().filter_map(Value::as_object_mut) {
                redact_endpoint(profile);
            }
        }
    }
}

/// Redact one dataset path string for persistence.
///
/// Scheme-qualified references go through the dataset-path policy. A scheme-less
/// string is a local path and stays byte-stable, except that one carrying a
/// sensitive query parameter (`host/data.jsonl?X-Amz-Signature=...`) is a
/// credential-bearing reference authored without a scheme, which a local path
/// essentially never is; its credential spans are redacted too.
fn redact_persisted_dataset_path(path: &str) -> String {
    let redacted = crate::model::exchange::redact::redact_dataset_path(path);
    if redacted == path && path.contains('?') {
        redact_url(path)
    } else {
        redacted
    }
}

/// Apply the shared open-bag policy at every metadata boundary, including
/// nested envelopes. Closed numeric metric/config fields stay intact.
fn redact_recursive_metadata(value: &mut Value, is_open_bag: bool) {
    if value.is_object() {
        redact_benchmark_endpoint(value);
        if let Some(fields) = value.as_object_mut() {
            redact_scrape_and_sink_urls(fields);
        }
        redact_dataset_paths(value);
    }
    match value {
        Value::Object(map) => {
            for (key, child) in map {
                if key == "inlineRecords" {
                    *child = Value::String("omitted-non-replayable".to_owned());
                } else if (is_open_bag
                    && crate::model::exchange::redact::is_sensitive_extra_input_key(key))
                    || (!child.is_null()
                        && crate::config::redact::credential_field(key, child, false))
                {
                    *child = Value::String(REDACTED_VALUE.to_owned());
                } else {
                    redact_recursive_metadata(
                        child,
                        is_open_bag
                            || matches!(key.as_str(), "metadata" | "options" | "extra" | "headers"),
                    );
                }
            }
        }
        Value::Array(items) => items
            .iter_mut()
            .for_each(|child| redact_recursive_metadata(child, is_open_bag)),
        Value::String(text) => *text = redact_persisted_dataset_path(text),
        _ => {}
    }
}

/// Redact one dataset's string `path` or pinned `path.ref` in place. The
/// recursive open-bag walk ([`redact_recursive_metadata`]) redacts option URLs.
fn redact_dataset_path_value(dataset: &mut Value) {
    let Some(dataset) = dataset.as_object_mut() else {
        return;
    };
    let Some(path) = dataset.get_mut("path") else {
        return;
    };
    match path {
        Value::String(path) => *path = redact_persisted_dataset_path(path),
        Value::Object(path) => {
            if let Some(Value::String(reference)) = path.get_mut("ref") {
                *reference = redact_persisted_dataset_path(reference);
            }
        }
        _ => {}
    }
}

/// Redact dataset paths in list/map `datasets` and singular `dataset` shapes.
fn redact_dataset_paths(benchmark: &mut Value) {
    let Some(benchmark) = benchmark.as_object_mut() else {
        return;
    };
    if let Some(datasets) = benchmark.get_mut("datasets") {
        match datasets {
            Value::Array(datasets) => {
                for dataset in datasets {
                    redact_dataset_path_value(dataset);
                }
            }
            Value::Object(datasets) => {
                for dataset in datasets.values_mut() {
                    redact_dataset_path_value(dataset);
                }
            }
            _ => {}
        }
    }
    if let Some(dataset) = benchmark.get_mut("dataset") {
        redact_dataset_path_value(dataset);
    }
}

/// Redact transport and dataset-secret environment values without changing execution input.
///
/// Valid Secret references are retained. Literal secrets and malformed
/// `valueFrom` shapes are tombstoned so persisted specs and result routes cannot
/// carry a credential or an invalid selector. Literal identity paths are retained.
fn redact_transport_env(spec: &mut Value) {
    fn redact_env_array(env: &mut [Value]) {
        for entry in env {
            let Some(name) = entry.get("name").and_then(Value::as_str) else {
                continue;
            };
            if !CREDENTIAL_TRANSPORT_ENV_NAMES.contains(&name)
                && !DATASET_SECRET_ENV_NAMES.contains(&name)
            {
                continue;
            }
            if entry.get("value").is_some() {
                entry["value"] = Value::String(REDACTED_VALUE.to_owned());
            }
            if let Some(value_from) = entry.get_mut("valueFrom") {
                let valid = value_from.as_object().is_some_and(|mapping| {
                    if mapping.len() != 1 {
                        return false;
                    }
                    let Some(reference) = mapping.get("secretKeyRef").and_then(Value::as_object)
                    else {
                        return false;
                    };
                    reference
                        .keys()
                        .all(|key| ["name", "key", "optional"].contains(&key.as_str()))
                        && reference
                            .get("name")
                            .and_then(Value::as_str)
                            .is_some_and(|value| !value.is_empty())
                        && reference
                            .get("key")
                            .and_then(Value::as_str)
                            .is_some_and(|value| !value.is_empty())
                        && matches!(reference.get("optional"), None | Some(Value::Bool(false)))
                });
                if !valid {
                    entry["valueFrom"] = Value::String(REDACTED_VALUE.to_owned());
                }
            }
        }
    }
    fn redact_container(container: Option<&mut Value>) {
        if let Some(container) = container
            && let Some(env) = container.get_mut("env").and_then(Value::as_array_mut)
        {
            redact_env_array(env);
        }
    }
    redact_container(Some(&mut *spec));
    redact_container(spec.get_mut("podTemplate"));
    redact_container(spec.get_mut("extraPodSpec"));
    if let Some(extra) = spec
        .get_mut("podTemplate")
        .and_then(|template| template.get_mut("extraPodSpec"))
    {
        redact_container(Some(&mut *extra));
        for container in extra
            .get_mut("initContainers")
            .and_then(Value::as_array_mut)
            .into_iter()
            .flatten()
        {
            redact_container(Some(container));
        }
    }
    for container in spec
        .get_mut("initContainers")
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten()
    {
        redact_container(Some(container));
    }
    for container in spec
        .get_mut("podTemplate")
        .and_then(|template| template.get_mut("initContainers"))
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten()
    {
        redact_container(Some(container));
    }
    for container in spec
        .get_mut("extraPodSpec")
        .and_then(|extra| extra.get_mut("initContainers"))
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten()
    {
        redact_container(Some(container));
    }
}

/// Return a credential-safe copy of a CR spec or benchmark configuration.
///
/// Kubernetes CRs use the public `apiKey` spelling while Python model dumps may
/// use `api_key`; both shapes cross persistence boundaries, so both are
/// handled without normalizing the rest of the user-authored document. Dataset
/// paths are credentials too: redaction covers them even without an endpoint.
pub fn redact_endpoint_spec(spec: &Value) -> Value {
    let mut redacted = spec.clone();
    redact_transport_env(&mut redacted);
    redact_recursive_metadata(&mut redacted, false);
    redacted
}

/// Whether `value` carries a URI scheme followed by `://` (RFC 3986
/// `scheme = ALPHA *( ALPHA / DIGIT / "+" / "-" / "." )`). Any scheme counts:
/// [`redact_url`] redacts userinfo and sensitive query parameters for every
/// scheme, so restricting the gate to a known set would leak the credentials of
/// every other one.
///
/// The scheme token need not start the value. A whole-value `${VAR:default}`
/// reference is sanctioned authoring (the operator-bound refusal recommends it,
/// and the reference is resolved at materialization), and its credential lives
/// inside the default: `${DATASET_URL:https://user:pass@host/x.jsonl}` would
/// otherwise pass the gate byte-stable and ride the CR and the preview. The
/// token immediately before `://` is the scheme, so the reference prefix is
/// tolerated without a reference grammar and a local path (which has no `://`
/// at all) stays byte-stable.
fn is_scheme_qualified(value: &str) -> bool {
    let Some(separator) = value.find("://") else {
        return false;
    };
    let is_scheme_character =
        |character: char| character.is_ascii_alphanumeric() || matches!(character, '+' | '-' | '.');
    let scheme = value[..separator]
        .rsplit(|character: char| !is_scheme_character(character))
        .next()
        .unwrap_or_default();
    let mut characters = scheme.chars();
    characters
        .next()
        .is_some_and(|first| first.is_ascii_alphabetic())
        && characters.all(is_scheme_character)
}

/// Whether a URL carries userinfo or a sensitive query parameter by shape.
///
/// This deliberately ignores parameter values, so a pre-redacted signing
/// envelope still receives expiry and transport checks. It never treats a
/// placeholder value as proof that an otherwise unsigned URL is credentialed.
#[must_use]
pub fn url_has_credential_shape(url: &str) -> bool {
    if SCHEME_USERINFO.is_match(url) || (!url.contains("://") && BARE_USERINFO.is_match(url)) {
        return true;
    }
    QUERY_PARAMETER.captures_iter(url).any(|captures| {
        captures
            .get(2)
            .is_some_and(|name| is_sensitive_query_parameter_name(name.as_str()))
    })
}

/// Replace the value of every credential-carrying query parameter. Only the
/// value span is rewritten; the separator and the raw parameter name are
/// re-emitted byte-for-byte.
fn redact_sensitive_query_parameters(url: &str) -> String {
    QUERY_PARAMETER
        .replace_all(url, |captures: &regex::Captures<'_>| {
            // Groups 1 and 2 are non-optional in QUERY_PARAMETER, so a match
            // always carries both spans.
            let separator = &captures[1];
            let name = &captures[2];
            if is_sensitive_query_parameter_name(name) {
                format!("{separator}{name}={REDACTED_VALUE}")
            } else {
                captures[0].to_string()
            }
        })
        .into_owned()
}

/// Redact credential-carrying parameters in a bare query string (no leading
/// `?`), the form a server records from `request.uri().query()`.
///
/// [`redact_url`]'s parameter pass keys its match on a `?`/`&` separator, so a
/// bare query string would otherwise pass through unredacted even though it is
/// exactly the untrusted request input a listener persists. Only the value
/// span of a sensitive parameter is rewritten; names, separators, and
/// non-sensitive pairs keep their exact bytes, so a correlation tag such as
/// `rid`/`mi`/`td` survives redaction and still parses back out.
pub fn redact_query_string(query: &str) -> String {
    // The synthetic `?` gives the first pair the separator the matcher needs;
    // it is removed again so the caller's byte contract (no leading `?`) holds.
    let redacted = redact_sensitive_query_parameters(&format!("?{query}"));
    redacted.strip_prefix('?').unwrap_or(&redacted).to_owned()
}

/// Whether one raw URL query parameter name carries credentials.
///
/// A server percent-decodes the parameter name before dispatching, so
/// `api%5Fkey`, `%61pi_key`, and `api_key` all name the same parameter;
/// matching the raw text alone would let an encoded spelling smuggle a secret
/// through unredacted. Python's `re.IGNORECASE` additionally matches U+0130
/// (İ) and U+0131 (ı) against a literal `i` where the regex crate's Unicode
/// simple fold does not, so the decoded name normalizes both first (verified
/// against the oracle, whose re.IGNORECASE redacts e.g.
/// `apİ_key`).
pub fn is_sensitive_query_parameter_name(name: &str) -> bool {
    let decoded = unquote_plus(name).replace(['\u{0130}', '\u{0131}'], "i");
    SENSITIVE_QUERY_NAME.is_match(&decoded)
}

/// Classify an already-decoded URL query name without decoding it a second time.
pub fn is_decoded_sensitive_query_parameter_name(name: &str) -> bool {
    SENSITIVE_QUERY_NAME.is_match(&name.replace(['\u{0130}', '\u{0131}'], "i"))
}

/// Whether a request-body extra-input key names a credential.
///
/// `--extra-inputs` accepts an open bag of vendor request fields, so the
/// matcher is the union of the sensitive header names (exact and fail-safe
/// substring layers) and the sensitive URL query-parameter names: a key such
/// as `api_key`, `x-acme-token`, or `client_secret` redacts its value in every
/// exported copy. Request-body keys conventionally use underscores where
/// headers use hyphens, so the header-name layers match the
/// underscore-normalized spelling (`access_key` → `access-key`); the query
/// layer already matches both. The substring layer deliberately over-redacts
/// — a benign generation parameter whose name carries a credential fragment
/// (e.g. `min_tokens`) loses readability in exports, while an unmatched
/// credential would leak.
pub fn is_sensitive_extra_input_key(name: &str) -> bool {
    is_sensitive_header_name(&name.replace('_', "-")) || is_sensitive_query_parameter_name(name)
}

/// Redact credential values in one authored `--extra-inputs` token.
///
/// The token keeps the oracle's two authored forms
/// (`parse_str_or_dict_as_tuple_list`):
///
/// - Comma-joined `KEY:VALUE` pairs, each split on the FIRST colon:
///   `api_key:SECRET,ignore_eos:true`.
/// - A JSON object: `{"api_key": "SECRET", "keep": 1}`. The token is parsed
///   with serde_json and walked recursively ([`redact_extra_json_value`]):
///   credential-named keys redact at any depth and any value type; string
///   leaves under benign keys keep only their credential URL parts redacted.
///   A token that does not parse as a JSON object is replaced wholesale
///   (fail closed). A key spelled with JSON escapes (`"api` + a JSON `_` hex
///   escape + `key"`) matches after decoding here, since the value is parsed.
///
/// Keys matching [`is_sensitive_extra_input_key`] have their whole value
/// replaced by [`REDACTED_VALUE`]. Pair values under benign keys pass through
/// [`redact_url`] individually: a benign key may still carry a credentialed
/// URL (a presigned `image_url:https://bucket/x?X-Amz-Signature=...`), which
/// the key matcher alone would pass through. The URL pass is value-scoped
/// because its query-value spans run to the end of the input — correct on one
/// URL, destructive over a whole token. Both passes rewrite only credential
/// parts, so a token without credentials AND without a repeated key passes
/// through byte-for-byte and redaction is idempotent; a credential-bearing
/// or duplicate-key JSON token re-serializes compactly, normalizing its
/// benign members' spacing alongside the redacted ones.
pub fn redact_extra_inputs_token(token: &str) -> String {
    if token.starts_with('{') {
        redact_extra_inputs_json(token)
    } else {
        redact_extra_inputs_pairs(token)
    }
}

/// Pair form: `KEY:VALUE` pairs joined by commas, split on the first colon.
fn redact_extra_inputs_pairs(token: &str) -> String {
    token
        .split(',')
        .map(|pair| match pair.split_once(':') {
            Some((key, _))
                if is_sensitive_extra_input_key(key.trim().trim_matches(['\'', '"'])) =>
            {
                format!("{key}:{REDACTED_VALUE}")
            }
            Some((key, value)) => format!("{key}:{}", redact_url_value(value)),
            _ => pair.to_owned(),
        })
        .collect::<Vec<_>>()
        .join(",")
}

/// Redact URL credentials in one authored value, preserving surrounding
/// quotes. The value is the whole span after the pair's first colon, or one
/// JSON string's contents — so [`redact_url`]'s end-of-input spans terminate
/// exactly at the value's end.
fn redact_url_value(value: &str) -> String {
    let bytes = value.as_bytes();
    if bytes.len() >= 2 {
        let (first, last) = (bytes[0], bytes[bytes.len() - 1]);
        if (first == b'\'' && last == b'\'') || (first == b'"' && last == b'"') {
            return format!(
                "{}{}{}",
                first as char,
                redact_url(&value[1..value.len() - 1]),
                last as char,
            );
        }
    }
    redact_url(value)
}

/// Recursively redact credentials in one parsed extra-inputs value.
///
/// Object members whose key matches [`is_sensitive_extra_input_key`] — at any
/// depth — have their whole value replaced by [`REDACTED_VALUE`], whatever
/// the value's type: a nested `{"provider": {"api_key": "sk-..."}}` redacts
/// the same as a top-level key. Every other value recurses;
/// string leaves pass through [`redact_url`] (change-only) so a benign key
/// carrying a credentialed URL still loses its credential parts while benign
/// content passes through unchanged. Redaction is idempotent.
pub fn redact_extra_json_value(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::Object(object) => {
            for (key, child) in object.iter_mut() {
                if is_sensitive_extra_input_key(key) {
                    *child = serde_json::Value::String(REDACTED_VALUE.to_string());
                } else {
                    redact_extra_json_value(child);
                }
            }
        }
        serde_json::Value::Array(items) => {
            for child in items {
                redact_extra_json_value(child);
            }
        }
        serde_json::Value::String(text) => {
            let redacted = redact_url(text);
            if redacted != *text {
                *text = redacted;
            }
        }
        _ => {}
    }
}

/// JSON-object form: parse, walk, and re-serialize only when changed.
///
/// The CLI already rejects a `{`-prefixed `--extra-inputs` token that is not
/// a strict JSON object (`profile.rs`'s `_parse_str_as_tuple_list` port), so
/// anything reaching a printed/exported command line parsed once — but the
/// redactor still fails closed on the unexpected: an unparseable or
/// non-object token is replaced wholesale rather than trusted to a textual
/// scanner, which false-matches on legal JSON whose strings contain `": "`-
/// shaped content. A benign
/// object returns byte-for-byte; a redacted one re-serializes compactly
/// (member order preserved), which differs from any authored spacing — an
/// accepted, recorded divergence on credential-bearing tokens only. A token
/// with a repeated key at any depth re-serializes from the walked value even
/// when the walk changed nothing: serde_json keeps only the last value of a
/// duplicate key, so returning the original text would print an earlier
/// duplicate's credential; the CLI's own parser drops the
/// same earlier values, so the line never displays a dispatched secret here
/// — this closes a display-only bypass.
fn redact_extra_inputs_json(token: &str) -> String {
    let Ok(mut value) = serde_json::from_str::<serde_json::Value>(token) else {
        return REDACTED_VALUE.to_string();
    };
    if !value.is_object() {
        return REDACTED_VALUE.to_string();
    }
    let original = value.clone();
    redact_extra_json_value(&mut value);
    if value == original && !json_has_duplicate_keys(token) {
        return token.to_string();
    }
    serde_json::to_string(&value).unwrap_or_else(|_| REDACTED_VALUE.to_string())
}

/// Whether one strict-JSON token repeats a key at any object depth.
///
/// serde_json drops earlier duplicate values silently, so the walk-and-compare
/// above cannot see them; this scan compares decoded key spellings.
/// Malformed JSON returns true so persistence callers fail closed instead of
/// retaining uninspectable original bytes.
///
/// One streaming pass with serde visitors: no value tree is built, and only the
/// member names of the objects on the current path are held. The scan stops at
/// the first duplicate.
pub fn json_has_duplicate_keys(token: &str) -> bool {
    use serde::de::{DeserializeSeed, Error as _, MapAccess, SeqAccess, Visitor};

    /// Visits one JSON value, failing on the first object that repeats a member.
    struct Scan;

    impl<'de> DeserializeSeed<'de> for Scan {
        type Value = ();

        fn deserialize<D: serde::Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
            deserializer.deserialize_any(self)
        }
    }

    impl<'de> Visitor<'de> for Scan {
        type Value = ();

        fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
            formatter.write_str("a JSON value")
        }

        fn visit_bool<E>(self, _: bool) -> Result<(), E> {
            Ok(())
        }

        fn visit_i64<E>(self, _: i64) -> Result<(), E> {
            Ok(())
        }

        fn visit_u64<E>(self, _: u64) -> Result<(), E> {
            Ok(())
        }

        fn visit_f64<E>(self, _: f64) -> Result<(), E> {
            Ok(())
        }

        fn visit_str<E>(self, _: &str) -> Result<(), E> {
            Ok(())
        }

        fn visit_unit<E>(self) -> Result<(), E> {
            Ok(())
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut items: A) -> Result<(), A::Error> {
            while items.next_element_seed(Scan)?.is_some() {}
            Ok(())
        }

        fn visit_map<A: MapAccess<'de>>(self, mut members: A) -> Result<(), A::Error> {
            let mut names = std::collections::HashSet::new();
            while let Some(name) = members.next_key::<String>()? {
                if !names.insert(name) {
                    return Err(A::Error::custom("duplicate object member"));
                }
                members.next_value_seed(Scan)?;
            }
            Ok(())
        }
    }

    let mut deserializer = serde_json::Deserializer::from_str(token);
    let scanned = Scan
        .deserialize(&mut deserializer)
        .and_then(|()| deserializer.end());
    // Any error, the duplicate stop or malformed input alike, fails closed.
    scanned.is_err()
}

/// Redact every value in each `--extra-inputs` window of an assembled command
/// string.
///
/// The window opens at a bare `--extra-inputs` flag and covers every following
/// value token until the next `-`-prefixed flag token (the flag collects one
/// or more values); `--extra-inputs=<token>` redacts its inline value without
/// opening a window. Single- and double-quoted value tokens keep their quotes;
/// quote matching is deliberately escape-naive, matching the oracle's own
/// command redactors. Tokens outside a window pass through byte-for-byte and
/// redaction is idempotent.
pub fn redact_cli_extra_inputs(command: &str) -> String {
    let mut out = String::with_capacity(command.len());
    let bytes = command.as_bytes();
    let mut in_window = false;
    let mut at = 0;
    while at < bytes.len() {
        let start = at;
        while at < bytes.len() && bytes[at].is_ascii_whitespace() {
            at += 1;
        }
        out.push_str(&command[start..at]);
        if at >= bytes.len() {
            break;
        }
        let token_start = at;
        let mut quote: Option<u8> = None;
        while at < bytes.len() {
            let byte = bytes[at];
            match quote {
                Some(closing) if byte == closing => quote = None,
                Some(_) => {}
                None if matches!(byte, b'\'' | b'"') => quote = Some(byte),
                None if byte.is_ascii_whitespace() => break,
                _ => {}
            }
            at += 1;
        }
        let token = &command[token_start..at];
        if token == "--extra-inputs" {
            in_window = true;
            out.push_str(token);
        } else if let Some(value) = token.strip_prefix("--extra-inputs=") {
            out.push_str("--extra-inputs=");
            out.push_str(&redact_quoted_value_token(value));
        } else if is_cli_flag_token(token) {
            in_window = false;
            out.push_str(token);
        } else if in_window {
            out.push_str(&redact_quoted_value_token(token));
        } else {
            out.push_str(token);
        }
    }
    out
}

/// Redact one quoted or bare value token, preserving its surrounding quotes.
fn redact_quoted_value_token(token: &str) -> String {
    let bytes = token.as_bytes();
    if bytes.len() >= 2 {
        let (first, last) = (bytes[0], bytes[bytes.len() - 1]);
        if (first == b'\'' && last == b'\'') || (first == b'"' && last == b'"') {
            return format!(
                "{}{}{}",
                first as char,
                redact_extra_inputs_token(&token[1..token.len() - 1]),
                last as char,
            );
        }
    }
    redact_extra_inputs_token(token)
}

/// A flag token as the oracle's window logic sees one: `-x...` or `--...`.
/// Shared by every command-redaction window so the windows cannot drift.
pub fn is_cli_flag_token(token: &str) -> bool {
    let mut chars = token.chars();
    chars.next() == Some('-')
        && chars
            .next()
            .is_some_and(|second| second == '-' || second.is_alphabetic())
}

/// Port of `urllib.parse.unquote_plus` for query parameter names: `+` decodes
/// to space and each valid `%XX` triple to its byte, while invalid triples
/// stay literal. A result that is not UTF-8 falls back to the raw name —
/// undecodable octets cannot name a sensitive parameter on the server either
/// (per the oracle).
fn unquote_plus(name: &str) -> String {
    if !name.bytes().any(|byte| matches!(byte, b'+' | b'%')) {
        return name.to_string();
    }
    let bytes = name.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        match bytes[index] {
            b'+' => {
                decoded.push(b' ');
                index += 1;
            }
            b'%' if index + 3 <= bytes.len()
                && let (Some(high), Some(low)) =
                    (hex_value(bytes[index + 1]), hex_value(bytes[index + 2])) =>
            {
                decoded.push(high << 4 | low);
                index += 3;
            }
            byte => {
                decoded.push(byte);
                index += 1;
            }
        }
    }
    String::from_utf8(decoded).unwrap_or_else(|_| name.to_string())
}

// Diagnostic userinfo may be split across lines by an untrusted error body.
// Control whitespace and legal apostrophes are data until the last authority
// '@'; URL/quote/ordinary-space boundaries end the span. Usernames exclude spaces so
// surrounding prose is not mistaken for a username. Readable line structure is
// retained in replacements, not used as a credential boundary.
static URL_USERINFO: LazyLock<Regex> = LazyLock::new(|| {
    crate::literal_regex::literal_regex(r#"(?i)((?:[a-z][a-z0-9+.\-]*:)?//)([^ "/?#]+)@"#)
});

static DIAGNOSTIC_BARE_USERINFO: LazyLock<Regex> = LazyLock::new(|| {
    crate::literal_regex::literal_regex(r#"(?i)(^|[\s'"(=])([^ :@"/?#]+:[^ "/?#]+)@"#)
});

// Diagnostic assignment names are bounded, explicit vocabulary, NOT the broad
// structured-extra/header substring classifier. No dispatch semantics change.
const SECRET_ASSIGNMENT_NAMES: &str = concat!(
    r"api[-_ ]?key|access[-_]?token|auth[-_]?token|bearer[-_]?token|",
    r"client[-_]?secret|refresh[-_]?token|id[-_]?token|db[-_]?password|",
    r"x[-_]api[-_]?key|aws[-_]secret[-_]access[-_]key|private[-_]?key|",
    r"token|secret|password|passwd|signature",
);

/// A header-shaped name the crate's own classifier decides on.
///
/// Two spellings qualify. A hyphen separates a header name from the bounded
/// assignment vocabulary (`min_tokens`, `client_secret`, `signature_count`),
/// which the diagnostic grammar deliberately leaves alone; deployment-specific
/// credential headers (`X-Tenant-Credential`, `X-Acme-Auth`, `X-Session-Id`)
/// have that shape. HTTP field names need no hyphen at all — `XAcmeAuth` is a
/// legal field name — so the conventional vendor `X` prefix covers the
/// non-hyphenated spelling too; the leading `\b` keeps it from matching the
/// tail of a longer name (`someXAcmeAuth`).
///
/// Bare names without either signal stay out of scope on purpose. The
/// classifier's substring layer would otherwise rewrite ordinary body
/// parameters and metrics that a provider error body legitimately echoes
/// (`promptTokens`, `sessionId`, `maxOutputTokens`), which are not headers.
/// [`is_sensitive_header_name`] — the classifier the artifact writers already
/// use — makes the final call for both spellings.
///
/// Accepted over-redaction: the substring layer is fail-safe, so a benign
/// hyphenated field whose name carries a credential fragment loses its value
/// (`X-Max-Tokens: 100`, `max-tokens: 100`). That is the documented trade for
/// never leaking a deployment credential under an unrecognized name; the
/// bounded assignment vocabulary is what keeps snake_case parameters intact.
const CLASSIFIED_HEADER_NAME: &str =
    r"(?:[A-Za-z][A-Za-z0-9_]*(?:-[A-Za-z0-9_]+)+|\bx[A-Za-z0-9_]+)";

// Match recognized names and separators only. A shared scanner owns ALL value
// termination: quotes must be escape-aware, LF/CR/tab cannot split a token, and
// cookies/authorization own a whole header value rather than one cookie pair.
static SECRET_FIELD_PREFIX: LazyLock<Regex> = LazyLock::new(|| {
    crate::literal_regex::literal_regex(&format!(
        concat!(
            // Keep the oracle-supported separator-free header grammar. A
            // serialized key's backslash-quote delimiters are framing, not value.
            r#"(?i)(?:(?P<header>(?:proxy-)?authorization|"#,
            r#"x-api-key|api-key|ocp-apim-subscription-key|x-goog-api-key|"#,
            r#"x-functions-key|aeg-sas-key|x-amz-security-token|cookie|set-cookie|"#,
            r#"x-auth-token|x-access-token|x-session-token|x-csrf-token|x-xsrf-token)"#,
            r#"['"]?\s*(?:[:=]\s*)?|\b(?P<name>{names})['"]?\s*[:=]\s*|"#,
            r#"\\+["'](?P<escaped_name>{names})\\+["']\s*[:=]\s*|"#,
            // A header-shaped name the classifier calls sensitive, in its
            // escaped (double-serialized) spelling. Without this branch the
            // escaped quotes block the unescaped alternative and
            // `{\"X-Tenant-Credential\": \"secret\"}` keeps its value.
            r#"\\+["'](?P<escaped_classified>{classified})\\+["']\s*[:=]\s*|"#,
            // Any other header-shaped name the crate's own classifier calls
            // sensitive. Requires an explicit separator so a bare header name
            // in prose is not mistaken for an assignment.
            r#"(?P<classified_header>{classified})['"]?\s*[:=]\s*)"#,
        ),
        names = SECRET_ASSIGNMENT_NAMES,
        classified = CLASSIFIED_HEADER_NAME,
    ))
});

static ANCHORED_SECRET_FIELD_PREFIX: LazyLock<Regex> = LazyLock::new(|| {
    crate::literal_regex::literal_regex(&format!("^(?:{})", SECRET_FIELD_PREFIX.as_str()))
});

// The CLI error boundary renders operator-facing prose, and that prose may
// legitimately name a header — the oracle's own refusal reads `Cannot combine
// AUTHORIZATION header with AUTH argument or credentials encoded in URL`.
// `SECRET_FIELD_PREFIX` keeps the oracle's separator-free header grammar, so it
// treats a bare header name followed by a word as an assignment and rewrites
// that refusal. Requiring an explicit `:`/`=` keeps real assignments
// (`Authorization: Bearer x`, `api_key=x`) redacting while leaving prose
// byte-for-byte intact. Used only by [`redact_cli_diagnostic`]; the stored/
// structured call sites keep the oracle-faithful grammar.
static SEPARATED_SECRET_FIELD_PREFIX: LazyLock<Regex> = LazyLock::new(|| {
    crate::literal_regex::literal_regex(&format!(
        concat!(
            r#"(?i)(?:(?P<header>(?:proxy-)?authorization|"#,
            r#"x-api-key|api-key|ocp-apim-subscription-key|x-goog-api-key|"#,
            r#"x-functions-key|aeg-sas-key|x-amz-security-token|cookie|set-cookie|"#,
            r#"x-auth-token|x-access-token|x-session-token|x-csrf-token|x-xsrf-token)"#,
            r#"['"]?\s*[:=]\s*|\b(?P<name>{names})['"]?\s*[:=]\s*|"#,
            r#"\\+["'](?P<escaped_name>{names})\\+["']\s*[:=]\s*|"#,
            r#"\\+["'](?P<escaped_classified>{classified})\\+["']\s*[:=]\s*|"#,
            // ONE branch, not two: the header, the auth scheme keyword, and the
            // separator are a single alternative. `Authorization ` alone must
            // never be a complete prefix — `Bearer` would then be part of the
            // value and `whole_header` would swallow the rest of the text,
            // rewriting the oracle's own refusal. The scheme keyword is what
            // makes this a credential; prose that merely names the header
            // (`AUTHORIZATION header with ...`) has no scheme and no match.
            // `token` is deliberately not a scheme here: `authorization token`
            // is ordinary prose, unlike `Bearer`/`Basic`/`Digest`.
            r#"(?P<scheme_header>(?:proxy-)?authorization)['"]?\s+(?P<scheme>bearer|basic|digest)\s+|"#,
            r#"(?P<classified_header>{classified})['"]?\s*[:=]\s*)"#,
        ),
        names = SECRET_ASSIGNMENT_NAMES,
        classified = CLASSIFIED_HEADER_NAME,
    ))
});

static NEXT_FIELD_PREFIX: LazyLock<Regex> = LazyLock::new(|| {
    crate::literal_regex::literal_regex(r#"(?i)^['"]?(?P<name>[a-z_][a-z0-9_.-]*)['"]?\s*[:=]"#)
});

fn redacted_span(value: &str) -> String {
    let mut redacted = REDACTED_VALUE.to_owned();
    let mut in_whitespace = false;
    for ch in value.chars() {
        // CR is not retained inside removed spans: the strict projection
        // neutralizes it outside spans too. Preserve only readable LF/tab so
        // that CR-to-space conversion cannot change a later pass's boundaries.
        if ch == '\r' {
            continue;
        }
        if matches!(ch, '\n' | '\t') {
            redacted.push(ch);
            in_whitespace = true;
        } else if in_whitespace {
            redacted.push_str(REDACTED_VALUE);
            in_whitespace = false;
        }
    }
    if in_whitespace {
        redacted.push_str(REDACTED_VALUE);
    }
    redacted
}

fn known_next_field(value: &str) -> bool {
    let field = value.trim_start_matches(['\'', '"']);
    if ANCHORED_SECRET_FIELD_PREFIX.is_match(field) {
        return true;
    }
    NEXT_FIELD_PREFIX.captures(value).is_some_and(|capture| {
        matches!(
            capture["name"].to_ascii_lowercase().as_str(),
            "content-type"
                | "content-length"
                | "x-request-id"
                | "x-correlation-id"
                | "request_id"
                | "request-id"
                | "component_id"
                | "component-id"
                | "model"
                | "host"
                | "path"
                | "endpoint"
                | "keep"
                | "requests"
                | "completion_tokens"
                | "count"
                | "status"
                | "code"
        )
    })
}

// Quotes close only when unescaped. A truncated quote has no proven boundary:
// consume its remainder fail-closed. Returned byte indices are ASCII delimiter
// positions or the input length, hence always UTF-8 boundaries.
fn quoted_value_end(value: &str) -> usize {
    let bytes = value.as_bytes();
    let quote = bytes[0];
    let mut at = 1;
    while at < bytes.len() {
        match bytes[at] {
            b'\\' => at = (at + 2).min(bytes.len()),
            byte if byte == quote => return at + 1,
            _ => at += 1,
        }
    }
    bytes.len()
}

// Match the quoted-assignment openings understood by ERROR_URL, then inspect
// only their spans. A backslash in an ordinary unquoted query is not an escape
// boundary and must not trigger conservative diagnostic suffix removal.
fn quoted_query_needs_redaction(mut value: &str) -> bool {
    while let Some(at) = value.find('=') {
        value = &value[at + 1..];
        if value.starts_with(['\'', '"']) {
            let end = quoted_value_end(value);
            if value[..end].contains(['\r', '\n', '\t', '\\']) {
                return true;
            }
            value = &value[end..];
        }
    }
    false
}

// A query-style token may spell its surrounding quotes as \" or \'. The
// escaped delimiters belong to the token, not to an outer diagnostic string.
// Runs encoding an escaped inner quote do not close it; missing closure is EOS.
fn escaped_quote_opener(value: &str) -> Option<(usize, u8)> {
    let depth = value.bytes().take_while(|byte| *byte == b'\\').count();
    let quote = *value.as_bytes().get(depth)?;
    (depth > 0 && matches!(quote, b'\'' | b'"')).then_some((depth, quote))
}

fn escaped_quoted_value_end(value: &str, depth: usize, quote: u8) -> usize {
    let bytes = value.as_bytes();
    // JSON serialization maps delimiter runs 1 -> 3 -> 7 -> ... . Inner
    // escaped quotes use the other residue; retain the opener's depth instead
    // of assuming every serialized key has only one serialization layer.
    let period = 2 * (depth + 1);
    let mut at = depth + 1;
    while at < bytes.len() {
        if bytes[at] == b'\\' {
            let start = at;
            while at < bytes.len() && bytes[at] == b'\\' {
                at += 1;
            }
            if at < bytes.len() && bytes[at] == quote && (at - start) % period == depth {
                return at + 1;
            }
        } else {
            at += 1;
        }
    }
    bytes.len()
}

/// End of one unquoted credential value.
///
/// Accepted trade: a field-shaped token that starts a NEW physical line ends the
/// value even when the credential legitimately continues, so
/// `token: abc\ndef: ghi\njkl` becomes `token: <redacted>\ndef: ghi\njkl`. The
/// alternative — consuming to end of text — swallowed the next line's field and
/// corrupted the record. A continuation line that is not field-shaped is still
/// consumed (`api_key: first\nsecond-line-tail` redacts both lines).
fn unquoted_value_end(value: &str, whole_header: bool) -> usize {
    // An ordinary assignment's already-redacted value does not own the
    // sentence delimiter its producer appended afterward. Require the complete
    // delimiter: a colon directly attached to more text belongs to the
    // credential. Whole-header values also consume same-line spaces, so they
    // never take this shortcut.
    if !whole_header
        && value
            .strip_prefix(REDACTED_VALUE)
            .is_some_and(|remaining| remaining.starts_with(": "))
    {
        return REDACTED_VALUE.len();
    }
    let mut at = escaped_quote_opener(value).map_or(0, |(depth, quote)| {
        escaped_quoted_value_end(value, depth, quote)
    });
    let mut backslashes = 0;
    while at < value.len() {
        let Some(ch) = value[at..].chars().next() else {
            break;
        };
        // Quoted cookie pairs belong to the complete header, not an outer
        // diagnostic string. Consume their escaped literals before continuing.
        if whole_header && matches!(ch, '\'' | '"') && value[..at].trim_end().ends_with('=') {
            at += quoted_value_end(&value[at..]);
            continue;
        }
        // Only odd backslash runs escape a quote in an unquoted token. Track
        // parity forward so long runs never require repeated backward scans.
        if matches!(ch, '\'' | '"') && backslashes % 2 == 1 {
            at += ch.len_utf8();
            backslashes = 0;
            continue;
        }
        backslashes = if ch == '\\' { backslashes + 1 } else { 0 };
        if matches!(ch, '\'' | '"' | '}' | ']') || (!whole_header && matches!(ch, '&' | ',' | ';'))
        {
            return at;
        }
        if ch.is_whitespace() {
            let run_start = at;
            let mut physical_line = false;
            let mut continuation = false;
            let mut ordinary_space = None;
            // Consume each run once. Track the first space before any control
            // continuation.
            for whitespace in value[at..].chars() {
                if !whitespace.is_whitespace() {
                    break;
                }
                if whitespace == ' ' && !continuation && ordinary_space.is_none() {
                    ordinary_space = Some(at);
                }
                physical_line |= matches!(whitespace, '\r' | '\n');
                continuation |= matches!(whitespace, '\r' | '\n' | '\t');
                at += whitespace.len_utf8();
            }
            let remainder = &value[at..];
            // Whole headers cannot end at another cookie pair or an ordinary
            // same-line word. Only a recognized next field across a physical
            // line boundary demonstrates a separate header/diagnostic field.
            // A field-shaped token at the start of a NEW physical line is such
            // a field even when it is not on the bounded benign allowlist
            // (`api_key: X\nnext: ok` must not swallow `next:`); a credential
            // that legitimately spans lines keeps its continuation because a
            // continuation line is not field-shaped.
            let next_field = known_next_field(remainder)
                || (physical_line && NEXT_FIELD_PREFIX.captures(remainder).is_some());
            if next_field && (!whole_header || physical_line)
                || (!whole_header && remainder.starts_with("--"))
            {
                return run_start;
            }
            // Ordinary spaces delimit unquoted tokens, preserving adjacent
            // benign prose. Control-whitespace runs (including indentation)
            // are continuations, never evidence that a credential ended.
            if !whole_header && let Some(end) = ordinary_space {
                return end;
            }
            continue;
        }
        at += ch.len_utf8();
    }
    value.len()
}

struct DiagnosticRedactionSpan {
    start: usize,
    end: usize,
    quote: Option<u8>,
}

#[expect(
    clippy::expect_used,
    reason = "invariant: capture 0 exists for every match and every prefix regex alternative binds one recognized name group; panicking fails closed rather than leaving a secret unredacted"
)]
fn secret_field_spans_with(prefix_re: &Regex, value: &str) -> Vec<DiagnosticRedactionSpan> {
    let mut spans = Vec::new();
    let mut cursor = 0;
    for capture in prefix_re.captures_iter(value) {
        // Capture zero always exists for a regex match.
        let prefix = capture.get(0).expect("matched secret-field prefix exists");
        if prefix.start() < cursor {
            continue;
        }
        let remaining = &value[prefix.end()..];
        let quoted = remaining.starts_with(['\'', '"']);
        let classified = capture
            .name("classified_header")
            .or_else(|| capture.name("escaped_classified"));
        let name = capture
            .name("header")
            .or_else(|| capture.name("scheme_header"))
            .or_else(|| capture.name("name"))
            .or_else(|| capture.name("escaped_name"))
            .or(classified)
            .expect("matched secret prefix has a recognized name");
        // The classifier decides sensitivity for every header-shaped name; the
        // bounded list above only supplies the oracle's separator-free grammar
        // and whole-header semantics.
        if classified.is_some() && !is_sensitive_header_name(name.as_str()) {
            continue;
        }
        // A classified name that derives from a whole-header field keeps that
        // field's value grammar. `X_Authorization: Bearer <token>` carries a
        // whole credential value, not one word of it; without this the
        // classified layer matches the name at an earlier position than the
        // `authorization` substring does and would redact only the scheme
        // keyword, leaving the token itself in the record.
        let lowered = name.as_str().to_ascii_lowercase();
        let whole_header = matches!(
            lowered.as_str(),
            "authorization" | "proxy-authorization" | "cookie" | "set-cookie"
        ) || (classified.is_some()
            && ["authorization", "cookie"]
                .iter()
                .any(|whole| lowered.contains(whole)));
        let end = if quoted {
            quoted_value_end(remaining)
        } else {
            unquoted_value_end(remaining, whole_header)
        };
        cursor = prefix.end() + end;
        spans.push(DiagnosticRedactionSpan {
            start: prefix.end(),
            end: cursor,
            quote: quoted.then(|| remaining.as_bytes()[0]),
        });
    }
    spans
}

fn redact_span_union(value: &str, mut spans: Vec<DiagnosticRedactionSpan>) -> String {
    spans.sort_unstable_by_key(|span| (span.start, span.end));
    let mut union: Vec<DiagnosticRedactionSpan> = Vec::with_capacity(spans.len());
    for span in spans {
        if let Some(previous) = union.last_mut()
            && span.start < previous.end
        {
            if span.end > previous.end {
                // Only a span owning the union's exact outer boundary can
                // retain its quote framing; a crossing union has no such owner.
                previous.quote = if span.start == previous.start {
                    span.quote
                } else {
                    None
                };
                previous.end = span.end;
            } else if span.start == previous.start && span.end == previous.end {
                previous.quote = previous.quote.or(span.quote);
            }
            // A guard wholly inside a quoted secret value must not discard the
            // outer field's proven quotes. Otherwise a second pass could eat
            // benign text immediately after that closing quote (idempotence).
        } else {
            union.push(span);
        }
    }
    let mut redacted = String::with_capacity(value.len());
    let mut cursor = 0;
    for span in union {
        redacted.push_str(&value[cursor..span.start]);
        if let Some(quote) = span.quote {
            redacted.push(quote as char);
        }
        redacted.push_str(&redacted_span(&value[span.start..span.end]));
        if let Some(quote) = span.quote {
            // Keep balanced literals, even for truncated input, so a later
            // pass cannot reinterpret benign following fields as secret tails.
            redacted.push(quote as char);
        }
        cursor = span.end;
    }
    redacted.push_str(&value[cursor..]);
    redacted
}

/// Remove credential values from one user-visible diagnostic.
///
/// Hosts, paths, component IDs, ordinary adjacent prose, and demonstrably
/// separate benign fields survive. Ambiguous header continuations are consumed
/// fail-closed. LF/tab line structure is retained; reapplication is idempotent
/// on this function's own output. It is not idempotent on a *re-flattened*
/// equivalent: a whole-header value ends at a next field only across a physical
/// line break, so flattening first lets the span run to end-of-string (see
/// `logging/format.rs::EventText::body`).
pub fn redact_diagnostic(value: impl AsRef<str>) -> String {
    redact_diagnostic_with(&SECRET_FIELD_PREFIX, value.as_ref())
}

/// Flatten and scrub one credential-bearing diagnostic for Kubernetes status.
///
/// Exact held values are removed before the generic URL and field redactors, so
/// an origin that echoes a signature cannot disclose it in a termination
/// message. Whitespace is flattened to one line, matching the kubelet's
/// termination-message contract.
#[must_use]
pub fn redact_credential_text(text: &str, secrets: &[String]) -> String {
    let flattened = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut spellings = Vec::new();
    for secret in secrets {
        spellings.push(secret.clone());
        let decoded = percent_encoding::percent_decode_str(secret)
            .decode_utf8_lossy()
            .into_owned();
        spellings.push(decoded.clone());
        spellings.push(secret.split_whitespace().collect::<Vec<_>>().join(" "));
        let normalized = decoded.split_whitespace().collect::<Vec<_>>();
        spellings.push(normalized.join(" "));
        for separator in ["%09", "%0A", "%0D", "%20%20", "%C2%A0"] {
            spellings.push(normalized.join(separator));
        }
    }
    spellings.sort();
    spellings.dedup();
    let held = SecretValues::new(spellings);
    redact_diagnostic(held.redact_text(&flattened))
}

/// Truncate UTF-8 to at most `limit` bytes without splitting a code point.
#[must_use]
pub fn truncate_utf8_at_byte_limit(text: &str, limit: usize) -> String {
    if text.len() <= limit {
        return text.to_owned();
    }
    let mut end = limit;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    text[..end].to_owned()
}

#[cfg(test)]
mod credential_text_tests {
    use super::*;

    #[test]
    fn credential_text_removes_held_and_embedded_secrets() {
        let secrets = vec!["raw-signature-canary".to_owned()];
        let text = "download failed\n  https://bucket.test/data?X-Amz-Signature=raw-signature-canary\n  Authorization: Bearer header-canary";
        let scrubbed = redact_credential_text(text, &secrets);
        assert!(!scrubbed.contains("raw-signature-canary"), "{scrubbed}");
        assert!(!scrubbed.contains("header-canary"), "{scrubbed}");
        assert!(!scrubbed.contains('\n'), "{scrubbed}");
    }

    #[test]
    fn credential_text_normalizes_encoded_and_unicode_whitespace() {
        let text = concat!(
            "tab=shared%09secret; lf=shared\nsecret; cr=shared\rsecret; ",
            "double=shared  secret; encoded-nbsp=shared%C2%A0secret; unicode-nbsp=shared\u{a0}secret"
        );
        let scrubbed = redact_credential_text(text, &["shared secret".to_owned()]);
        for forbidden in [
            "shared%09secret",
            "shared\nsecret",
            "shared\rsecret",
            "shared  secret",
            "shared%C2%A0secret",
            "shared\u{a0}secret",
        ] {
            assert!(
                !scrubbed.contains(forbidden),
                "{forbidden} leaked in {scrubbed}"
            );
        }
    }

    #[test]
    fn utf8_truncation_respects_the_byte_limit() {
        assert_eq!(truncate_utf8_at_byte_limit("abé🙂", 4), "abé");
        assert_eq!(truncate_utf8_at_byte_limit("abé🙂", 3), "ab");
        assert_eq!(truncate_utf8_at_byte_limit("abc", 4), "abc");
        assert_eq!(truncate_utf8_at_byte_limit("🙂", 0), "");
    }
}

/// Redact a fully rendered CLI failure for the top-level error boundary.
///
/// Same URL-credential handling as [`redact_diagnostic`], but the
/// credential-assignment scan requires an explicit separator
/// (`SEPARATED_SECRET_FIELD_PREFIX`), so a diagnostic that merely names a
/// header is not rewritten. Real assignments (`Authorization: Bearer x`,
/// `api_key=x`), the space-separated header form (`Authorization Bearer x`),
/// `--flag VALUE`, and URL userinfo still redact.
pub fn redact_cli_diagnostic(value: impl AsRef<str>) -> String {
    let separated = redact_diagnostic_with(&SEPARATED_SECRET_FIELD_PREFIX, value.as_ref());
    redact_cli_separated_flags(&separated)
}

/// A `--flag VALUE` option at the CLI boundary. The value is redacted only when
/// it is the last token or is followed by another option, because this boundary
/// also renders operator-facing prose in which a flag is named before a
/// sentence (`--api-key cannot form a valid Authorization header`). A real
/// option value is a single token followed by the end of the text or the next
/// `-`-prefixed flag.
///
/// Deliberately narrower than [`redact_diagnostic`], which redacts the
/// separator-free header grammar (`--api-key VALUE`) wherever the value ends.
/// A value followed by a positional token (`--api-key VALUE model`) is
/// indistinguishable from a flag named before a sentence, and no live call site
/// emits that form: the assembled-command redactor
/// ([`redact_cli_command`]) and the artifact redactors cover it, so the
/// unresolved case is confined to a rendered error text that both spells a
/// secret option and then continues with a bare word. Guessing from the value's
/// shape instead would corrupt prose (`--api-key REQUIRED.`) to close a leak no
/// producer creates.
static CLI_SEPARATED_SECRET_FLAG: LazyLock<Regex> = LazyLock::new(|| {
    crate::literal_regex::literal_regex(concat!(
        r#"(?i)(--(?:api[-_]?key|access[-_]?token|auth[-_]?token|bearer[-_]?token|"#,
        r#"token|secret|password)\s+)('[^']*'|"[^"]*"|[^\s]+)"#,
    ))
});

fn redact_cli_separated_flags(value: &str) -> String {
    CLI_SEPARATED_SECRET_FLAG
        .replace_all(value, |capture: &regex::Captures<'_>| {
            let end = capture.get(2).map_or(0, |value| value.end());
            // CR is a shell separator only as the first half of CRLF, but it
            // must be trimmed here or a CR-terminated value (`--api-key sk-x\r\n`)
            // leaves `\r\n` as "trailing text", fails both completeness tests,
            // and returns the match unchanged — the credential survives.
            let trailing = value[end..].trim_start_matches([' ', '\t', '\n', '\r']);
            if !(trailing.is_empty() || trailing.starts_with('-')) {
                return capture[0].to_owned();
            }
            // Mirror `redact_cli_command`: an already-quoted public marker keeps
            // its exact quoting, so the two CLI boundaries cannot disagree about
            // marker framing when one feeds the other.
            if matches!(
                &capture[2],
                "<redacted>" | "'<redacted>'" | "\"<redacted>\""
            ) {
                return capture[0].to_owned();
            }
            format!("{}<redacted>", &capture[1])
        })
        .into_owned()
}

// Standalone HTTP authentication schemes occur in remote error prose without
// an Authorization label. Basic is recognizable by its decoded user:password
// shape; this preserves prose such as "Basic authentication required". An
// unlabelled base64 blob has no such evidence and is not a credential by itself.
static STANDALONE_AUTH: LazyLock<Regex> = LazyLock::new(|| {
    crate::literal_regex::literal_regex(
        r"(?i)\b(?P<scheme>bearer|basic)[ \t]+(?P<credential>[a-z0-9._~+/=-]+)",
    )
});

#[expect(
    clippy::expect_used,
    reason = "invariant: `credential` is a non-optional group of STANDALONE_AUTH; panicking fails closed rather than leaving a secret unredacted"
)]
fn standalone_auth_spans(value: &str, spans: &mut Vec<DiagnosticRedactionSpan>) {
    use base64::Engine as _;

    for captures in STANDALONE_AUTH.captures_iter(value) {
        let credential = captures.name("credential").expect("credential capture");
        if captures["scheme"].eq_ignore_ascii_case("basic") {
            let encoded = credential.as_str();
            let decoded = base64::engine::general_purpose::STANDARD
                .decode(encoded)
                .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(encoded));
            if !decoded.is_ok_and(|bytes| bytes.contains(&b':')) {
                continue;
            }
        }
        spans.push(DiagnosticRedactionSpan {
            start: credential.start(),
            end: credential.end(),
            quote: None,
        });
    }
}

fn redact_diagnostic_with(prefix_re: &Regex, value: &str) -> String {
    let userinfo =
        |capture: &regex::Captures<'_>| format!("{}{}@", &capture[1], redacted_span(&capture[2]));
    // Every pass below can only match when the input carries the delimiter its
    // pattern requires: a scheme userinfo needs `//` and `@`, a bare userinfo
    // needs `@`, and `ERROR_URL`'s two alternatives need an authority prefix
    // (`//` or `<redacted>@`) or a `?`/`#` query or fragment. Testing the
    // delimiter first is exactly equivalent — no match is possible without it —
    // and it keeps the first redaction in a process from compiling patterns
    // that provably cannot match. That one-time compilation dominates the cost
    // of the first call.
    let mut value = std::borrow::Cow::Borrowed(value);
    if value.contains("//") && value.contains('@') {
        value = std::borrow::Cow::Owned(URL_USERINFO.replace_all(&value, userinfo).into_owned());
    }
    if value.contains('@') {
        value = std::borrow::Cow::Owned(
            DIAGNOSTIC_BARE_USERINFO
                .replace_all(&value, userinfo)
                .into_owned(),
        );
    }
    // Decide BOTH rules on the same original framing and remove their union.
    // A field replacement must not erase the guard's escape evidence, and a
    // guard must not erase an in-query field prefix before that field's value
    // continuation past the URL token has been classified. Ordinary benign
    // queries, including unquoted backslashes, retain their existing contract.
    let mut spans = secret_field_spans_with(prefix_re, &value);
    standalone_auth_spans(&value, &mut spans);
    if value.contains("//") || value.contains('<') || value.contains('?') || value.contains('#') {
        for token in ERROR_URL.find_iter(&value) {
            let url = token.as_str();
            if let Some(at) = url.find(['?', '#'])
                && query_follows_url_shaped_token(url)
                && quoted_query_needs_redaction(&url[at + 1..])
            {
                spans.push(DiagnosticRedactionSpan {
                    start: token.start() + at + 1,
                    end: token.end(),
                    quote: None,
                });
            }
        }
    }
    redact_span_union(&value, spans)
}

// Match text rather than parse URLs: malformed ports/escapes must not bypass
// sanitization. Apostrophes within a token remain URL data. Only an assignment
// opening a quoted value consumes its internal whitespace through an unescaped
// closing quote or EOS, including a lone terminal backslash;
// authority/path apostrophes cannot accidentally pair with a later query quote.
// A leading diagnostic quote is outside a schemeless token. Angle brackets
// remain token data so <redacted> is consumed whole (idempotence).
static ERROR_URL: LazyLock<Regex> = LazyLock::new(|| {
    crate::literal_regex::literal_regex(
        r#"(?i)(?:(?:(?P<authority_prefix>[a-z][a-z0-9+.\-]*://|//)|<redacted>@)(?:=(?:'(?:[^'\\]|\\[\s\S])*(?:'|\\?$)|"(?:[^"\\]|\\[\s\S])*(?:"|\\?$))|[^\s"])+|(?:[^\s'"](?:=(?:'(?:[^'\\]|\\[\s\S])*(?:'|\\?$)|"(?:[^"\\]|\\[\s\S])*(?:"|\\?$))|[^\s"])*)?[?#](?:=(?:'(?:[^'\\]|\\[\s\S])*(?:'|\\?$)|"(?:[^"\\]|\\[\s\S])*(?:"|\\?$))|[^\s"])+)"#,
    )
});

/// Whether the `?`/`#` in an [`ERROR_URL`] match begins a real query or
/// fragment rather than prose punctuation.
///
/// The regex's second alternative matches any non-space token, so ordinary
/// prose (`rate limited?(retry)`, `failed?code=500`) matches too and would lose
/// everything after the `?`. A query or fragment only follows a URL-shaped
/// token: an empty path (the token starts with the separator), or a path,
/// authority, host, or percent-escape (`/`, `.`, `:`, `@`, `%`). A plain word is
/// not a URL. The first alternative (`scheme://`, `//`, `<redacted>@`) is
/// URL-shaped by construction and never reaches this check.
///
/// A bare single-label relative token (`v1?opaque=secret`, `localhost?q=secret`,
/// `host?opaque=secret`) is deliberately NOT URL-shaped. It is a legal relative
/// reference, but in a persisted transport error it is indistinguishable from
/// prose punctuation, and stripping it would
/// restore exactly the corruption this check exists to prevent. The credential
/// risk is covered independently of URL shape: [`redact_diagnostic`] runs first
/// and the assignment pass redacts a sensitive parameter name on any token
/// (`v1?api_key=...`, `v1?token=...`), so only an innocently named parameter
/// carrying a credential survives — and no shape rule can tell that apart from
/// prose either.
fn query_follows_url_shaped_token(token: &str) -> bool {
    let Some(at) = token.find(['?', '#']) else {
        return false;
    };
    let prefix = &token[..at];
    prefix.is_empty() || prefix.contains(['/', '.', ':', '@', '%'])
}

/// Stricter projection for persisted transport errors. Every query and fragment
/// of a URL-shaped token is removed, including innocently named parameters; a
/// token with no URL structure before the separator (`v1?opaque=secret`,
/// `localhost?q=secret`) is prose punctuation and keeps its bytes, with
/// sensitive parameter names still redacted by the assignment pass.
/// CLI command sanitization intentionally continues to preserve benign query
/// values.
pub fn redact_error_detail(value: &str) -> String {
    let diagnostic = redact_diagnostic(value);
    ERROR_URL
        .replace_all(&diagnostic, |capture: &regex::Captures<'_>| {
            // A prose `?`/`#` (no URL-shaped token before it) is not a query
            // start: leave the token byte-for-byte intact.
            if capture.name("authority_prefix").is_none()
                && !query_follows_url_shaped_token(&capture[0])
            {
                return capture[0].to_owned();
            }
            let mut url = capture[0].to_owned();
            // Invalid userinfo may contain additional '@' bytes. Remove all
            // authority bytes before the last '@', not just the first pair.
            // Authority identity comes only from the matched leading prefix,
            // never from a nested scheme in the path or query.
            let start = capture
                .name("authority_prefix")
                .map_or(0, |prefix| prefix.as_str().len());
            let end = url[start..]
                .find(['/', '?', '#'])
                .map_or(url.len(), |at| start + at);
            if let Some(at) = url[start..end].rfind('@') {
                url.replace_range(start..start + at, REDACTED_VALUE);
            }
            match url.find(['?', '#']) {
                Some(at) => format!("{}{REDACTED_VALUE}", &url[..=at]),
                None => url,
            }
        })
        .chars()
        // Error text also reaches the console table. Preserve readable line
        // structure, but never persist terminal-active C0/C1 control bytes.
        .map(|ch| {
            if ch.is_control() && !matches!(ch, '\n' | '\t') {
                ' '
            } else {
                ch
            }
        })
        .collect()
}

// ===========================================================================
// `redact_string`
//
// The arbitrary-string redactor: the `_redact_diagnostic_assignments`
// projection followed by the three `_STRING_REDACTION_PATTERNS`
// substitutions. This is a different contract from [`redact_diagnostic`]
// (the span-union machinery): it does no URL userinfo handling —
// callers compose it with [`redact_url`] for that, exactly as the oracle's
// `_redact_sweep_string` does.
// ===========================================================================

/// The character-class body of Python's `\s` for `str` patterns: ASCII
/// whitespace, the C0 separators U+001C..U+001F, and the Unicode space set.
/// The regex crate's `\s` is Unicode `White_Space`, which excludes the C0
/// separators — the oracle's port notes call that difference out explicitly.
const PY_SPACE: &str = "\\t\\n\\x0b\\x0c\\r\\x1c-\\x1f \\u{0085}\\u{00a0}\\u{1680}\\u{2000}-\\u{200a}\\u{2028}\\u{2029}\\u{202f}\\u{205f}\\u{3000}";

/// `_DIAGNOSTIC_SPACE`: the whitespace a diagnostic value's continuation may
/// carry. Deliberately excludes the C0 separators Python's `\s` would match —
/// those must not terminate a value.
const DIAGNOSTIC_SPACE: &str = "\\t-\\r \\u{0085}\\u{00a0}\\u{1680}\\u{2000}-\\u{200a}\\u{2028}\\u{2029}\\u{202f}\\u{205f}\\u{3000}";

/// `_DIAGNOSTIC_ASSIGNMENT_NAMES`.
const DIAGNOSTIC_ASSIGNMENT_NAMES: &str = concat!(
    r"api[-_ ]?key|access[-_]?token|auth[-_]?token|bearer[-_]?token|",
    r"client[-_]?secret|refresh[-_]?token|id[-_]?token|db[-_]?password|",
    r"x[-_]api[-_]?key|aws[-_]secret[-_]access[-_]key|private[-_]?key|",
    r"token|secret|password|passwd|signature"
);

/// `_DIAGNOSTIC_ASSIGNMENT_PREFIX`.
static DIAGNOSTIC_ASSIGNMENT_PREFIX: LazyLock<Regex> = LazyLock::new(|| {
    crate::literal_regex::literal_regex(&format!(
        r#"(?i)\b(?:{DIAGNOSTIC_ASSIGNMENT_NAMES})['"]?[{DIAGNOSTIC_SPACE}]*[:=][{DIAGNOSTIC_SPACE}]*|\\+['"](?:{DIAGNOSTIC_ASSIGNMENT_NAMES})\\+['"][{DIAGNOSTIC_SPACE}]*[:=][{DIAGNOSTIC_SPACE}]*"#
    ))
});

/// `_DIAGNOSTIC_HEADER_PREFIX`.
static DIAGNOSTIC_HEADER_PREFIX: LazyLock<Regex> = LazyLock::new(|| {
    let mut names: Vec<&str> = SENSITIVE_HEADER_NAMES.to_vec();
    names.sort_unstable();
    crate::literal_regex::literal_regex(&format!(
        r#"(?i)(?:{})['"]?[{DIAGNOSTIC_SPACE}]*(?:[:=][{DIAGNOSTIC_SPACE}]*)?"#,
        names.join("|")
    ))
});

/// `_DIAGNOSTIC_NEXT_FIELD`.
static DIAGNOSTIC_NEXT_FIELD: LazyLock<Regex> = LazyLock::new(|| {
    crate::literal_regex::literal_regex(&format!(
        r#"(?i)^['"]?(?P<name>[a-z_][a-z0-9_.-]*)['"]?[{DIAGNOSTIC_SPACE}]*[:=]"#
    ))
});

/// `_DIAGNOSTIC_BENIGN_FIELDS`.
const DIAGNOSTIC_BENIGN_FIELDS: &[&str] = &[
    "content-type",
    "content-length",
    "x-request-id",
    "x-correlation-id",
    "request_id",
    "request-id",
    "component_id",
    "component-id",
    "model",
    "host",
    "path",
    "endpoint",
    "keep",
    "requests",
    "completion_tokens",
    "count",
    "status",
    "code",
];

/// `_STRING_REDACTION_PATTERNS`, in list order.
static STRING_REDACTION_PATTERNS: LazyLock<Vec<(Regex, String)>> = LazyLock::new(|| {
    let mut non_auth: Vec<&str> = SENSITIVE_HEADER_NAMES
        .iter()
        .copied()
        .filter(|name| !matches!(*name, "authorization" | "proxy-authorization"))
        .collect();
    non_auth.sort_unstable();
    let alternation = non_auth.join("|");
    vec![
        (
            crate::literal_regex::literal_regex(&format!(
                r#"(?i)((?:proxy-)?authorization['":{PY_SPACE}]*(?:bearer|basic)?[{PY_SPACE}]*)[^'"}}\n]+"#
            )),
            format!("${{1}}{REDACTED_VALUE}"),
        ),
        (
            crate::literal_regex::literal_regex(&format!(
                r"(?i)\b(api[-_ ]?key|token|secret)[{PY_SPACE}]*=[{PY_SPACE}]*[^&{PY_SPACE}]+"
            )),
            format!("${{1}}={REDACTED_VALUE}"),
        ),
        (
            crate::literal_regex::literal_regex(&format!(
                r#"(?i)({alternation})['":{PY_SPACE}]*[^{PY_SPACE},;'"}}]+"#
            )),
            format!("${{1}}: {REDACTED_VALUE}"),
        ),
    ]
});

/// `_diagnostic_whitespace`.
fn diagnostic_whitespace(ch: char) -> bool {
    matches!(
        ch,
        '\t'..='\r'
            | ' '
            | '\u{0085}'
            | '\u{00a0}'
            | '\u{1680}'
            | '\u{2000}'..='\u{200a}'
            | '\u{2028}'
            | '\u{2029}'
            | '\u{202f}'
            | '\u{205f}'
            | '\u{3000}'
    )
}

/// `_diagnostic_known_next_field`.
fn diagnostic_known_next_field(value: &[char]) -> bool {
    let field: String = value
        .iter()
        .skip_while(|ch| matches!(ch, '\'' | '"'))
        .collect();
    let anchored = |regex: &Regex| regex.find(&field).is_some_and(|m| m.start() == 0);
    if anchored(&DIAGNOSTIC_ASSIGNMENT_PREFIX) || anchored(&DIAGNOSTIC_HEADER_PREFIX) {
        return true;
    }
    let original: String = value.iter().collect();
    DIAGNOSTIC_NEXT_FIELD
        .captures(&original)
        .is_some_and(|captures| {
            DIAGNOSTIC_BENIGN_FIELDS.contains(&captures["name"].to_lowercase().as_str())
        })
}

/// `_diagnostic_redacted_span`: the value collapses to
/// `<redacted>`, retaining LF/tab structure with a fresh redaction per line.
fn diagnostic_redacted_span(value: &[char]) -> String {
    let mut out = String::from(REDACTED_VALUE);
    let mut in_whitespace = false;
    for &ch in value {
        if ch == '\r' {
            continue;
        }
        if ch == '\n' || ch == '\t' {
            out.push(ch);
            in_whitespace = true;
        } else if in_whitespace {
            out.push_str(REDACTED_VALUE);
            in_whitespace = false;
        }
    }
    if in_whitespace {
        out.push_str(REDACTED_VALUE);
    }
    out
}

/// `_diagnostic_quoted_end`.
fn diagnostic_quoted_end(value: &[char]) -> usize {
    let mut at = 1;
    while at < value.len() {
        if value[at] == '\\' {
            at += 2;
        } else if value[at] == value[0] {
            return at + 1;
        } else {
            at += 1;
        }
    }
    value.len()
}

/// `_diagnostic_assignment_end`.
fn diagnostic_assignment_end(value: &[char]) -> usize {
    if matches!(value.first(), Some('\'') | Some('"')) {
        return diagnostic_quoted_end(value);
    }
    let mut at = 0;
    let depth = value.iter().take_while(|&&ch| ch == '\\').count();
    if depth > 0 && depth < value.len() && matches!(value[depth], '\'' | '"') {
        let quote = value[depth];
        let period = 2 * (depth + 1);
        at = depth + 1;
        while at < value.len() {
            if value[at] == '\\' {
                let start = at;
                while at < value.len() && value[at] == '\\' {
                    at += 1;
                }
                if at < value.len() && value[at] == quote && (at - start) % period == depth {
                    at += 1;
                    break;
                }
            } else {
                at += 1;
            }
        }
    }
    let mut backslashes = 0_usize;
    while at < value.len() {
        let ch = value[at];
        if matches!(ch, '\'' | '"') && backslashes % 2 == 1 {
            at += 1;
            backslashes = 0;
            continue;
        }
        backslashes = if ch == '\\' { backslashes + 1 } else { 0 };
        if matches!(ch, '\'' | '"' | '}' | ']' | '&' | ',' | ';') {
            return at;
        }
        if diagnostic_whitespace(ch) {
            let start = at;
            let mut ordinary_space = None;
            let mut continuation = false;
            while at < value.len() && diagnostic_whitespace(value[at]) {
                if value[at] == ' ' && !continuation && ordinary_space.is_none() {
                    ordinary_space = Some(at);
                }
                continuation |= matches!(value[at], '\r' | '\n' | '\t');
                at += 1;
            }
            if diagnostic_known_next_field(&value[at..]) || value[at..].starts_with(&['-', '-']) {
                return start;
            }
            if let Some(space) = ordinary_space {
                return space;
            }
            continue;
        }
        at += 1;
    }
    value.len()
}

/// `_redact_diagnostic_assignments`.
fn redact_diagnostic_assignments(value: &str) -> String {
    let chars: Vec<char> = value.chars().collect();
    // The regex reports byte offsets; the oracle's slices are char offsets.
    let byte_starts: Vec<usize> = value.char_indices().map(|(byte, _)| byte).collect();
    let char_at_byte = |byte: usize| byte_starts.partition_point(|start| *start < byte);

    let mut out = String::new();
    let mut cursor = 0_usize; // char index, per the oracle
    let mut search_from = 0_usize; // byte index for finditer's non-overlap scan
    while let Some(found) = DIAGNOSTIC_ASSIGNMENT_PREFIX.find_at(value, search_from) {
        search_from = found.end();
        let start = char_at_byte(found.start());
        let end = char_at_byte(found.end());
        if start < cursor {
            continue;
        }
        out.extend(&chars[cursor..end]);
        let remaining = &chars[end..];
        let span_end = diagnostic_assignment_end(remaining);
        let quote = match remaining.first() {
            Some(ch @ ('\'' | '"')) => Some(*ch),
            _ => None,
        };
        if let Some(quote) = quote {
            out.push(quote);
        }
        out.push_str(&diagnostic_redacted_span(&remaining[..span_end]));
        if let Some(quote) = quote {
            out.push(quote);
        }
        cursor = end + span_end;
    }
    out.extend(&chars[cursor..]);
    out
}

/// Redact credentials embedded in an arbitrary string (e.g., an exception
/// repr or a sweep variation display label).
///
/// Ports the oracle's `redact_string`: the
/// diagnostic-assignment projection, then the three string-redaction pattern
/// substitutions. Unlike [`redact_diagnostic`] it does no URL userinfo or
/// query handling; compose it with [`redact_url`] where the oracle does.
///
/// One deliberate divergence: Python's `re.IGNORECASE` folds U+0130/U+0131
/// against a literal `i`; the regex crate's Unicode simple fold does not, so
/// a credential name carrying those codepoints (e.g. `sİgnature=`) is not
/// matched. The oracle's own primary credential-name checks (`str.lower`)
/// do not fold them either.
pub fn redact_string(value: &str) -> String {
    let mut value = redact_diagnostic_assignments(value);
    for (pattern, replacement) in STRING_REDACTION_PATTERNS.iter() {
        value = pattern
            .replace_all(&value, replacement.as_str())
            .into_owned();
    }
    value
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn persisted_spec_combines_transport_and_recursive_dataset_redaction() {
        let spec = serde_json::json!({
            "benchmark": {
                "endpoint": {"extra": {"token": "extra-canary", "temperature": 0.2}},
                "datasets": [{
                    "path": {
                        "ref": "https://datasets.invalid/data?X-Amz-Signature=pinned-url-canary",
                        "resolved_version": "etag:1"
                    },
                    "options": {
                        "source_url": "https://datasets.invalid/other?X-Amz-Signature=option-url-canary"
                    }
                }]
            },
            "inlineRecords": {"json": "inline-canary"},
            "podTemplate": {"env": [
                {"name": "HF_TOKEN", "value": "literal-env-canary"},
                {"name": "AIPERF_INJECTED_DATASET_URLS", "valueFrom": {
                    "secretKeyRef": {"name": "dataset-urls", "key": "urls", "optional": false}
                }},
                {"name": "AWS_SECRET_ACCESS_KEY", "valueFrom": {
                    "secretKeyRef": {"name": "aws", "key": "key", "optional": true}
                }},
                {"name": "HF_TOKEN_PATH", "value": "/mnt/hf/token"}
            ]}
        });
        let safe = redact_endpoint_spec(&spec);
        let text = safe.to_string();
        for canary in [
            "extra-canary",
            "pinned-url-canary",
            "option-url-canary",
            "inline-canary",
            "literal-env-canary",
        ] {
            assert!(!text.contains(canary), "persisted spec leaked {canary}");
        }
        assert_eq!(safe["podTemplate"]["env"][0]["value"], REDACTED_VALUE);
        assert_eq!(safe["podTemplate"]["env"][1], spec["podTemplate"]["env"][1]);
        assert_eq!(safe["podTemplate"]["env"][2]["valueFrom"], REDACTED_VALUE);
        assert_eq!(safe["podTemplate"]["env"][3], spec["podTemplate"]["env"][3]);
        assert_eq!(safe["benchmark"]["endpoint"]["extra"]["temperature"], 0.2);
        assert_eq!(
            safe["benchmark"]["datasets"][0]["path"]["resolved_version"],
            "etag:1"
        );
        assert_eq!(safe["inlineRecords"], "omitted-non-replayable");
        assert_eq!(spec["podTemplate"]["env"][0]["value"], "literal-env-canary");
    }

    /// `wipe` is private, so its only non-test caller is the `Drop` impl; if
    /// `Drop` is removed, `-D warnings` would reject the now-dead `wipe`.
    /// This asserts the wipe body directly, and the companion below pins the
    /// destructor itself. The destructor *call* cannot be asserted without
    /// inspecting freed memory.
    #[test]
    fn secret_values_wipe_clears_the_provenance_values() {
        let mut values = SecretValues::new(["hunter2".to_string()]);
        assert!(!values.is_empty());
        values.wipe();
        assert!(values.is_empty());
    }

    /// A `T: Drop` bound is accepted only for a type with its own `Drop` impl,
    /// so removing the destructor fails to compile.
    #[allow(drop_bounds)]
    fn assert_has_own_drop<T: Drop>() {}

    #[test]
    fn secret_values_have_their_own_drop() {
        assert_has_own_drop::<SecretValues>();
    }

    /// The oracle's `test_diagnostic_compound_and_serialized_keys_redact_values`.
    #[test]
    fn redact_string_compound_and_serialized_keys_redact_values() {
        for name in [
            "client_secret",
            "refresh_token",
            "id_token",
            "db_password",
            "x_api_key",
            "AWS_SECRET_ACCESS_KEY",
            "private_key",
            "passwd",
            "signature",
        ] {
            for value in [
                format!("{name}=planted-credential keep=yes"),
                format!("\"{name}\": \"planted-credential\", \"keep\": \"yes\""),
                format!(
                    "{{\\\"{name}\\\": \\\"planted-credential\\\", \\\"keep\\\": \\\"yes\\\"}}"
                ),
                format!(
                    "{{\\\"{name}\\\": \\\"planted-credential with \\\\\\\"inner\\\\\\\" tail\\\", \\\"keep\\\": \\\"yes\\\"}}"
                ),
                format!("{name}=\"planted-credential\\\"tail"),
                format!("{name}=\\\"planted-credential"),
            ] {
                let redacted = redact_string(&value);
                assert!(
                    !redacted.contains("planted-credential"),
                    "{name}: {value} -> {redacted}"
                );
                assert!(!redacted.contains("inner"), "{name}: {value} -> {redacted}");
                assert!(
                    redacted.contains(REDACTED_VALUE),
                    "{name}: {value} -> {redacted}"
                );
                if value.contains("keep") {
                    assert!(redacted.contains("keep"), "{name}: {value} -> {redacted}");
                }
                assert_eq!(redact_string(&redacted), redacted, "{name}: not idempotent");
            }
        }
    }

    /// The oracle's
    /// `test_diagnostic_names_do_not_inherit_structured_extra_substring_matching`.
    #[test]
    fn redact_string_benign_compound_names_pass_through() {
        for value in [
            "client_secret_count=42",
            "refresh_token_count=42",
            "private_key_count=42",
            "db_passwords=42",
            "signature_count=42",
            "min_tokens=42",
        ] {
            assert_eq!(redact_string(value), value);
        }
    }

    /// The oracle's `test_diagnostic_splitters_follow_rust_continuation_rules`,
    /// plus the plain-ASCII-space case it deliberately does not pin: a space
    /// before an unknown next field ends the value at that space (the
    /// "documented word loss" rule), so `SEKRIT-2` survives in both
    /// implementations.
    #[test]
    fn redact_string_splitters_follow_continuation_rules() {
        for name in ["client_secret", "signature", "passwd"] {
            for separator in ["\t ", "\n  ", "\r\n ", "\u{2003}", "\x1c"] {
                let value = format!("{name}=SEKRIT-1{separator}SEKRIT-2 keep=yes");
                let redacted = redact_string(&value);
                assert!(
                    !redacted.contains("SEKRIT"),
                    "{name} {separator:?}: {redacted}"
                );
                assert!(
                    redacted.ends_with(" keep=yes"),
                    "{name} {separator:?}: {redacted}"
                );
                assert_eq!(redact_string(&redacted), redacted);
                for retained in ['\n', '\t'] {
                    assert_eq!(
                        redacted.matches(retained).count(),
                        value.matches(retained).count()
                    );
                }
            }
            let redacted = redact_string(&format!("{name}=SEKRIT-1 SEKRIT-2 keep=yes"));
            assert_eq!(redacted, format!("{name}=<redacted> SEKRIT-2 keep=yes"));
        }
    }

    /// The oracle's `test_diagnostic_cross_line_boundary_preserves_the_next_field_name`.
    #[test]
    fn redact_string_cross_line_boundary_preserves_the_next_field_name() {
        assert_eq!(
            redact_string("client_secret:\n  SEKRIT\nkeep: yes"),
            "client_secret:\n  <redacted>\nkeep: yes"
        );
    }

    /// The oracle's `test_diagnostic_serialized_values_follow_the_openers_escape_depth`.
    #[test]
    fn redact_string_serialized_values_follow_the_openers_escape_depth() {
        for depth in [1_usize, 3, 7] {
            for name in ["api_key", "client_secret"] {
                let slash = "\\".repeat(depth);
                let inner = "\\".repeat(2 * depth + 1);
                let value = format!(
                    "{{{slash}\"{name}{slash}\": {slash}\"SEKRIT more {inner}\"inner{inner}\" SEKRIT{slash}\", {slash}\"keep{slash}\": {slash}\"yes{slash}\"}}"
                );
                let redacted = redact_string(&value);
                assert!(!redacted.contains("SEKRIT"), "{depth}/{name}: {redacted}");
                assert!(!redacted.contains("inner"), "{depth}/{name}: {redacted}");
                assert!(redacted.contains("keep"), "{depth}/{name}: {redacted}");
                assert_eq!(redact_string(&redacted), redacted);
            }
        }
    }

    /// The oracle's `test_diagnostic_assignment_prose_has_documented_word_loss`.
    #[test]
    fn redact_string_assignment_prose_has_documented_word_loss() {
        for (value, expected) in [
            (
                "Invalid signature: request rejected",
                "Invalid signature: <redacted> rejected",
            ),
            (
                "open /etc/passwd: permission denied",
                "open /etc/passwd: <redacted> denied",
            ),
            (
                "Invalid refresh_token: token expired",
                "Invalid refresh_token: <redacted> expired",
            ),
        ] {
            assert_eq!(redact_string(value), expected);
        }
    }

    /// The three `_STRING_REDACTION_PATTERNS` substitutions directly: the
    /// authorization header with a scheme, the query-style assignment, and
    /// the non-auth header forms.
    #[test]
    fn redact_string_pattern_substitutions() {
        assert_eq!(
            redact_string("Authorization: Bearer sk-abc123"),
            "Authorization: Bearer <redacted>"
        );
        assert_eq!(
            redact_string("api_key=sk-123&keep=1"),
            "api_key=<redacted>&keep=1"
        );
        assert_eq!(
            redact_string("X-Api-Key: sk-9, other"),
            "X-Api-Key: <redacted>, other"
        );
    }

    /// Occurrences fully inside a substitution-marker span are the
    /// marker's own text, not a leak; the same value outside any span is.
    #[test]
    fn contains_text_outside_spans_masks_marker_internal_occurrences() {
        let secrets = SecretValues::new(["secret".into()]);
        let masks = ["<aiperf-local-secret-v1>"];
        // The collision shape: the value occurs only inside the marker.
        assert!(
            !secrets
                .contains_text_outside_spans(r#"{"apiKey":"<aiperf-local-secret-v1>"}"#, &masks),
            "a marker-internal occurrence is not a leak"
        );
        // The same value outside every span is a real leak.
        assert!(
            secrets.contains_text_outside_spans(
                r#"{"apiKey":"<aiperf-local-secret-v1>","note":"secret"}"#,
                &masks
            ),
            "an occurrence outside every marker span is a leak"
        );
        // Partial overlap fails closed (counts as a leak): the occurrence
        // starts inside the marker span and ends outside it.
        let straddler = SecretValues::new(["v1>x".into()]);
        assert!(
            straddler.contains_text_outside_spans("<aiperf-local-secret-v1>x", &masks),
            "an occurrence only partially inside a marker span is a leak"
        );
        // The JSON-escaped spelling is probed too: `sec"ret` escaped in the
        // wire outside the marker is a leak.
        let escaped = SecretValues::new(["sec\"ret".into()]);
        assert!(
            escaped.contains_text_outside_spans(
                r#"{"note":"sec\"ret","apiKey":"<aiperf-local-secret-v1>"}"#,
                &masks
            ),
            "the JSON-escaped spelling outside the marker is a leak"
        );
        // Boundary safety: an empty mask matches nothing
        // rather than overrunning, and multi-byte secrets/text never split a
        // char boundary while scanning.
        let multibyte = SecretValues::new(["sécret".into()]);
        assert!(
            multibyte.contains_text_outside_spans(
                "préfix sécret <aiperf-local-secret-v1>",
                &["", "<aiperf-local-secret-v1>"]
            ),
            "a multi-byte value outside the marker is a leak"
        );
        assert!(
            !multibyte.contains_text_outside_spans(
                "préfix <aiperf-local-secret-v1>",
                &["", "<aiperf-local-secret-v1>"]
            ),
            "the marker alone is not a leak even with an empty mask present"
        );
        // Boundary BINDING: a byte-wise `at + 1` advance
        // would split the multi-byte first char and panic on these — the
        // char-wise step finds the later occurrence instead.
        // A needle whose first char is multi-byte: the masked occurrence is
        // stepped past intact and the later unmasked occurrence is found.
        let leading_multibyte = SecretValues::new(["écrit".into()]);
        assert!(
            leading_multibyte.contains_text_outside_spans("<m-écrit> écrit", &["<m-écrit>"]),
            "the occurrence outside the mask is found after stepping past a multi-byte match"
        );
        // Overlapping multi-byte masks: with `→ab→ab→`, the
        // mask occurs at 0..8 AND at 5..13 — only a char-wise step past the
        // first match finds the second, and only then is the second `ab`
        // masked; asserting false binds the mask loop's advancement.
        let overlapped = SecretValues::new(["ab".into()]);
        assert!(
            !overlapped.contains_text_outside_spans("→ab→ab→", &["→ab→"]),
            "both occurrences sit inside the overlapping mask spans"
        );
    }

    #[test]
    fn actual_cut_withholding_is_call_scoped_without_global_fragment_needles() {
        let seed = SecretValues::new(["secret".into()]);
        let scope = PersistenceSecrets::new(seed.clone());
        let writer = scope.clone();
        let other = PersistenceSecrets::new(seed);
        scope
            .register_tool_owner(7, "session-a", "reused-provider-id")
            .unwrap();
        scope
            .register_tool_owner(8, "session-b", "reused-provider-id")
            .unwrap();
        let before = scope.request_generation().unwrap();
        scope
            .capture_command_cut("command-1", b"safe secret payload", 8)
            .unwrap();
        scope
            .retain_tool_output(
                Some(7),
                "reused-provider-id",
                "command-1",
                b"safe secret payload",
                &[],
            )
            .unwrap();
        assert!(writer.withholds_tool(7, "session-a").unwrap());
        assert!(!writer.withholds_tool(7, "session-b").unwrap());
        assert!(!writer.withholds_tool(8, "session-b").unwrap());
        assert!(!other.withholds_tool(7, "session-a").unwrap());
        assert_eq!(writer.snapshot().unwrap().redact_text("sec|ret"), "sec|ret");
        let body = serde_json::json!({"messages":[{"role":"tool","tool_call_id":"reused-provider-id","content":"sec"}]});
        assert!(!scope.listener_candidate(Some(&body), None, before).unwrap());
        assert!(
            scope
                .listener_candidate(Some(&body), None, scope.request_generation().unwrap())
                .unwrap(),
            "listener result is uncertain, not an exact session claim"
        );
        scope.register_model("session-a", 0, true).unwrap();
        scope.register_model("session-b", 0, false).unwrap();
        assert_eq!(scope.model_privacy("session-a", 0).unwrap(), Some(true));
        assert_eq!(scope.model_privacy("session-b", 0).unwrap(), Some(false));
        assert!(scope.capture_command_cut("command-1", b"safe", 5).is_err());
        assert!(!format!("{scope:?}").contains("secret"));
    }

    #[test]
    fn model_record_binding_requires_registration_and_never_reassigns() {
        let scope = PersistenceSecrets::default();
        let record = uuid::Uuid::from_u128(42);
        // Settlement linkage without the queueing registration is unproven.
        assert!(scope.register_model_record(record, "session-a", 0).is_err());
        scope.register_model("session-a", 0, false).unwrap();
        scope.register_model_record(record, "session-a", 0).unwrap();
        // A UUID is bound once, to exactly one producer identity.
        assert!(scope.register_model_record(record, "session-a", 0).is_err());
        scope.register_model("session-b", 0, true).unwrap();
        assert!(scope.register_model_record(record, "session-b", 0).is_err());
        let records = scope.model_records().unwrap();
        assert_eq!(records.get(&record), Some(&("session-a".to_owned(), 0u32)));
        assert!(!format!("{scope:?}").contains("session-a"));
    }

    #[test]
    fn dependent_session_registration_advances_generation_once() {
        let scope = PersistenceSecrets::default();
        assert_eq!(scope.request_generation().unwrap(), 0);
        scope.withhold_session("child").unwrap();
        assert_eq!(scope.request_generation().unwrap(), 1);
        assert!(!scope.listener_candidate(None, Some("child"), 0).unwrap());
        assert!(scope.listener_candidate(None, Some("child"), 1).unwrap());
        scope.withhold_session("child").unwrap();
        assert_eq!(scope.request_generation().unwrap(), 1);
        scope.withhold_session("other-child").unwrap();
        assert_eq!(scope.request_generation().unwrap(), 2);
        assert!(
            !scope
                .listener_candidate(None, Some("other-child"), 1)
                .unwrap()
        );
        assert!(
            scope
                .listener_candidate(None, Some("other-child"), 2)
                .unwrap()
        );
        assert_eq!(scope.state().unwrap().dependent_sessions["child"], 1);
    }

    #[test]
    fn dependent_session_generation_exhaustion_preserves_state_and_idempotence() {
        let scope = PersistenceSecrets::default();
        scope.withhold_session("child").unwrap();
        // Exercise the checked boundary without manufacturing 2^64 events.
        scope.state().unwrap().generation = u64::MAX;
        scope.withhold_session("child").unwrap();
        let error = scope.withhold_session("new-child").unwrap_err();
        assert_eq!(error.to_string(), "persistence generation exhausted");
        assert_eq!(scope.request_generation().unwrap(), u64::MAX);
        assert!(!scope.session_withheld("new-child").unwrap());
        assert!(scope.session_withheld("child").unwrap());
        let state = scope.state().unwrap();
        assert_eq!(state.dependent_sessions.len(), 1);
        assert_eq!(state.dependent_sessions["child"], 1);
    }

    #[test]
    fn session_withheld_reflects_own_cuts_and_dependent_marks_only() {
        let scope = PersistenceSecrets::new(SecretValues::new(["secret".into()]));
        assert!(!scope.session_withheld("session-a").unwrap());
        assert!(!scope.session_withheld("child").unwrap());
        scope.withhold_session("child").unwrap();
        assert!(scope.session_withheld("child").unwrap());
        assert!(!scope.session_withheld("session-a").unwrap());
        scope.register_tool_owner(3, "session-a", "call-1").unwrap();
        scope
            .capture_command_cut("cmd", b"safe secret payload", 8)
            .unwrap();
        scope
            .retain_tool_output(Some(3), "call-1", "cmd", b"safe secret payload", &[])
            .unwrap();
        assert!(scope.session_withheld("session-a").unwrap());
        // An unrelated session sharing the wire id is not tainted by it.
        scope.register_tool_owner(4, "session-b", "call-1").unwrap();
        assert!(!scope.session_withheld("session-b").unwrap());
    }

    #[test]
    fn output_cut_evidence_requires_checked_output_and_matching_owner() {
        let scope = PersistenceSecrets::new(SecretValues::new(["ab-private".into()]));
        scope.register_tool_owner(7, "session-a", "call").unwrap();
        scope.register_tool_owner(8, "session-b", "call").unwrap();
        assert!(!scope.observed_tool_output(7, "session-a").unwrap());
        assert!(
            scope
                .retain_tool_output(Some(7), "wrong", "cmd", b"safe discarded", &[4])
                .is_err()
        );
        assert!(!scope.observed_tool_output(7, "session-a").unwrap());
        scope
            .retain_tool_output(Some(7), "call", "cmd", b"safe discarded", &[4])
            .unwrap();
        assert!(scope.observed_tool_output(7, "session-a").unwrap());
        assert!(!scope.observed_tool_output(7, "session-b").unwrap());
        assert!(!scope.observed_tool_output(8, "session-b").unwrap());
        assert!(!scope.withholds_tool(7, "session-a").unwrap());
        assert!(!scope.session_withheld("session-a").unwrap());
        // Manual clean output is allowed but cannot fabricate producer proof.
        scope
            .retain_tool_output(None, "call", "manual", b"safe", &[])
            .unwrap();
        assert!(!scope.observed_tool_output(8, "session-b").unwrap());
    }

    #[test]
    fn render_cut_binds_the_owning_record_never_a_shared_wire_id() {
        let scope = PersistenceSecrets::new(SecretValues::new(["ab-private".into()]));
        // The rendered head boundary splits the value: 4996 head bytes plus
        // "ab-p", so the retained-byte cut at 5000 straddles it.
        let mut rendered = b"x".repeat(4996);
        rendered.extend_from_slice(b"ab-private");
        rendered.extend_from_slice(&b"y".repeat(5000));
        scope.register_tool_owner(7, "session-a", "c1").unwrap();
        scope
            .retain_render_cut(7, &rendered, &[5000, 5013])
            .unwrap();
        assert!(scope.withholds_tool(7, "session-a").unwrap());
        assert!(scope.session_withheld("session-a").unwrap());
        // A clean truncation in an unrelated session sharing the wire id
        // registers nothing and taints nothing.
        scope.register_tool_owner(8, "session-b", "c1").unwrap();
        let clean = b"z".repeat(12_000);
        scope.retain_render_cut(8, &clean, &[5000, 5013]).unwrap();
        assert!(!scope.withholds_tool(8, "session-b").unwrap());
        assert!(!scope.session_withheld("session-b").unwrap());
        // An intersecting cut without a registered producer fails closed.
        assert!(
            scope
                .retain_render_cut(9, &rendered, &[5000, 5013])
                .is_err()
        );
        // A cut beyond the retained bytes is rejected, not ignored.
        assert!(scope.retain_render_cut(8, &clean, &[usize::MAX]).is_err());
    }

    #[test]
    fn control_cut_projection_masks_only_actual_edge_windows_and_unions_overlaps() {
        let controls = SecretValues::new(["secret".into(), "bcdef".into()]);
        assert_eq!(
            controls
                .redact_output_segment(b"unrelated head", false, true, b"[REDACTED]")
                .0,
            b"unrelated head"
        );
        assert_eq!(
            controls
                .redact_output_segment(b"visible sec", false, true, b"[REDACTED]")
                .0,
            b"visible [REDACTED]"
        );
        assert_eq!(
            controls
                .redact_output_segment(b"ret tail", true, false, b"[REDACTED]")
                .0,
            b"[REDACTED] tail"
        );
        let overlap = SecretValues::new(["abc".into(), "bcdef".into()]);
        assert_eq!(
            overlap
                .redact_output_segment(b"abcdef", false, false, b"[REDACTED]")
                .0,
            b"[REDACTED]"
        );
    }

    #[test]
    fn encoded_secret_edges_match_only_observed_raw_or_json_spellings() {
        let values = SecretValues::new(["sec\nret".into()]);
        let encoded_prefix = b"public sec\\";
        assert!(
            !values
                .fragments_at_cut(encoded_prefix, encoded_prefix.len())
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            values
                .redact_output_segment(encoded_prefix, false, true, b"[REDACTED]")
                .0,
            b"public [REDACTED]"
        );
        assert_eq!(
            values
                .redact_output_segment(b"public unrelated", false, true, b"[REDACTED]")
                .0,
            b"public unrelated"
        );
        assert_eq!(
            values
                .redact_output_segment(b"public sec\\", false, false, b"[REDACTED]")
                .0,
            encoded_prefix,
            "a prefix without an actual cut is not a fragment needle"
        );
    }

    #[test]
    fn utf8_cut_fragments_protect_raw_and_actual_codec_representations() {
        let scope = SecretValues::new(["Ω-secret".into()]);
        let fragment = scope.fragments_at_cut(b"prefix \xce", 8).unwrap();
        let raw = fragment.redact_bytes_with_offsets(b"prefix \xce", &[8]);
        assert_eq!(raw.0, format!("prefix {ENV_REDACTED_VALUE}").as_bytes());
        assert_eq!(raw.1, vec![raw.0.len() as u64]);
        assert_eq!(
            fragment.redact_text("prefix �"),
            format!("prefix {ENV_REDACTED_VALUE}")
        );
        assert_eq!(fragment.redact_bytes(b"\xffsafe"), b"\xffsafe");
    }

    #[test]
    fn overlap_union_prevents_short_fragments_exposing_credential_suffixes() {
        let scope = SecretValues::new(["abc".into(), "bcdef".into()]);
        assert_eq!(scope.redact_text("abcdef"), ENV_REDACTED_VALUE);
        let (bytes, marks) = scope.redact_bytes_with_offsets(b"abcdef", &[0, 1, 3, 6]);
        assert_eq!(bytes, ENV_REDACTED_VALUE.as_bytes());
        assert_eq!(marks, vec![0, 0, 0, bytes.len() as u64]);
    }

    #[test]
    fn secret_values_union_preserves_both_sets_and_is_idempotent() {
        let first = SecretValues::new(["canary-a".into(), "shared".into()]);
        let second = SecretValues::new(["shared".into(), "canary-b".into()]);
        let union = first.union(&second);
        for expected in ["canary-a", "shared", "canary-b"] {
            assert!(union.contains_text(expected));
        }
        assert!(!union.contains_text("unrelated"));
        // Idempotent: re-unioning the same set changes nothing.
        assert_eq!(union, union.union(&first).union(&second));
        // Defaults and empties are identity elements; nothing is invented.
        let empty = SecretValues::default();
        assert!(empty.is_empty());
        assert_eq!(empty.union(&SecretValues::default()), empty);
        assert_eq!(first.union(&empty), first);
        // Redacted Debug survives union: only the count is observable.
        let debug = format!("{:?}", union);
        assert!(debug.contains("count"));
        for secret in ["canary-a", "canary-b", "shared"] {
            assert!(!debug.contains(secret));
        }
    }

    /// The memoized exact-value needle set must be byte-identical to a fresh
    /// per-call construction, and the redacted output must not move for a
    /// corpus of overlapping needles, needles at the very start and end, an
    /// empty secret, a repeated secret, and escaped/control spellings.
    #[test]
    fn text_needles_are_memoized_without_changing_the_matched_set() {
        // A fresh per-call construction of the needle set, the reference the
        // memoized set is compared against.
        fn reference_needles(values: &SecretValues) -> Vec<Vec<u8>> {
            let mut needles = Vec::new();
            for secret in &values.0 {
                for spelling in [
                    secret.clone(),
                    crate::fsio::text::strip_display_controls(secret),
                ] {
                    if !spelling.is_empty() {
                        if let Ok(quoted) = serde_json::to_string(&spelling) {
                            needles.push(quoted[1..quoted.len() - 1].to_owned());
                        }
                        needles.push(spelling);
                    }
                }
            }
            needles.sort_unstable_by_key(|needle| std::cmp::Reverse(needle.len()));
            needles.dedup();
            needles.into_iter().map(String::into_bytes).collect()
        }

        let secrets = SecretValues::new([
            // Overlapping needles: each is a substring of a longer one.
            "token-abc".to_owned(),
            "abc".to_owned(),
            // A JSON-escaped spelling and a display-control spelling.
            "sec\"ret".to_owned(),
            "ctrl\u{7}char".to_owned(),
            // Repeated value: dedup must not change the matched set.
            "abc".to_owned(),
        ]);
        assert_eq!(
            secrets.text_needles(),
            reference_needles(&secrets).as_slice()
        );

        // A needle at the very start and the very end, and a needle repeated
        // several times in one input.
        assert_eq!(
            secrets.redact_text("abc tail"),
            format!("{ENV_REDACTED_VALUE} tail")
        );
        assert_eq!(
            secrets.redact_text("head token-abc"),
            format!("head {ENV_REDACTED_VALUE}")
        );
        assert_eq!(
            secrets.redact_text("abc token-abc abc"),
            format!("{ENV_REDACTED_VALUE} {ENV_REDACTED_VALUE} {ENV_REDACTED_VALUE}")
        );
        assert_eq!(secrets.redact_text(""), "");
        assert_eq!(secrets.redact_text("no secret here"), "no secret here");
        // The JSON-escaped and display-control-stripped spellings are matched.
        assert_eq!(
            secrets.redact_text(r#"{"k":"sec\"ret"}"#),
            format!(r#"{{"k":"{ENV_REDACTED_VALUE}"}}"#)
        );
        assert_eq!(secrets.redact_text("ctrlchar"), ENV_REDACTED_VALUE);

        // An empty secret contributes no needle, so nothing is redacted.
        let empty = SecretValues::new([String::new()]);
        assert!(empty.text_needles().is_empty());
        assert_eq!(empty.redact_text("nothing here"), "nothing here");

        // A clone rebuilds the set rather than sharing it, and new provenance
        // invalidates the memoized set.
        let cloned = secrets.clone();
        assert_eq!(cloned.text_needles(), reference_needles(&cloned).as_slice());
        let mut extended = secrets.clone();
        extended.add_fragment(b"fresh-secret");
        assert_eq!(
            extended.text_needles(),
            reference_needles(&extended).as_slice()
        );
        assert_eq!(extended.redact_text("fresh-secret"), ENV_REDACTED_VALUE);
    }

    #[test]
    fn secret_values_do_not_redact_their_own_replacement_markers() {
        let scope = SecretValues::new(["s".into(), "env".into()]);
        assert_eq!(
            scope.redact_text("s env"),
            format!("{ENV_REDACTED_VALUE} {ENV_REDACTED_VALUE}")
        );
        let sanitized = scope.redact_text("s env");
        assert_eq!(scope.redact_text(&sanitized), sanitized);
        let raw = scope.redact_bytes_with_offsets(b"s env", &[5]).0;
        let (again, marks) = scope.redact_bytes_with_offsets(&raw, &[raw.len() as u64]);
        assert_eq!(again, raw);
        assert_eq!(marks, vec![raw.len() as u64]);
        let scope = SecretValues::new(["long-secret".into(), "long".into()]);
        assert_eq!(scope.redact_text("long-secret"), ENV_REDACTED_VALUE);

        let crossing = SecretValues::new(["acted>012345678901234567890123456789".into()]);
        let input = format!("before {REDACTED_VALUE}012345678901234567890123456789 after");
        let expected = format!("before {ENV_REDACTED_VALUE} after");
        assert_eq!(crossing.redact_text(&input), expected);
        assert_eq!(crossing.redact_text(&expected), expected);
        let mut streamed = Vec::new();
        assert!(
            crossing
                .redact_stream_text_into(&mut input.as_bytes(), &mut streamed)
                .unwrap()
        );
        assert_eq!(String::from_utf8(streamed).unwrap(), expected);
    }

    #[test]
    fn secret_values_preserve_binary_json_and_conservative_chunk_offsets() {
        let secret = "long-env-canary-0123456789";
        let scope = SecretValues::new([secret.into()]);
        let bytes = [b"\xff".as_slice(), secret.as_bytes(), b"\xfe".as_slice()].concat();
        let sanitized = scope.redact_bytes(&bytes);
        assert_eq!(sanitized[0], 255);
        assert_eq!(*sanitized.last().unwrap(), 254);
        assert!(
            sanitized
                .windows(ENV_REDACTED_VALUE.len())
                .any(|part| part == ENV_REDACTED_VALUE.as_bytes())
        );
        let (redacted, marks) =
            scope.redact_bytes_with_offsets(&bytes, &[1, 10, bytes.len() as u64]);
        assert_eq!(redacted, sanitized);
        assert_eq!(marks, vec![1, 1, sanitized.len() as u64]);
        let json = format!("{{\"number\":3,\"text\":\"{secret}\"}}");
        let value: serde_json::Value =
            serde_json::from_slice(&scope.redact_bytes(json.as_bytes())).unwrap();
        assert_eq!(value["number"], 3);
        assert_eq!(value["text"], ENV_REDACTED_VALUE);
        assert!(!format!("{scope:?}").contains(secret));
    }

    #[test]
    fn sse_custom_field_name_secret_forces_semantic_rewrite() {
        let scope = SecretValues::new(["canary123".into()]);
        for field in ["canary123: harmless", "canary123: canary123"] {
            let wire = format!("{field}\ndata: {{\"type\":\"ping\"}}\n\n");
            let (redacted, offsets) =
                scope.redact_sse_bytes_with_offsets(wire.as_bytes(), &[wire.len() as u64]);
            let text = String::from_utf8(redacted).unwrap();
            assert!(!text.contains("canary123"));
            assert!(text.contains(ENV_REDACTED_VALUE));
            assert!(text.contains("data:"));
            assert_eq!(offsets, vec![text.len() as u64]);
        }
        let benign = b"x-benign: harmless\ndata: {\"type\":\"ping\"}\n\n";
        assert_eq!(
            scope.redact_sse_bytes_with_offsets(benign, &[benign.len() as u64]),
            (benign.to_vec(), vec![benign.len() as u64])
        );
    }

    #[test]
    fn arbitrary_json_redacts_keys_without_collision_or_discriminant_exemptions() {
        let scope = SecretValues::new(["completed".into(), "type".into()]);
        let mut value = serde_json::json!({"type": "completed", "<redacted>": 1,
            "[REDACTED:env-sourced]": 2, "status": "completed"});
        assert!(scope.redact_json(&mut value));
        assert_eq!(value.as_object().unwrap().len(), 4);
        assert_eq!(value[ENV_REDACTED_VALUE], 2);
        assert_eq!(value[format!("{ENV_REDACTED_VALUE}#1")], ENV_REDACTED_VALUE);
        assert_eq!(value["status"], ENV_REDACTED_VALUE);
        let mut provider = serde_json::json!({"type":"response.completed", "status":"completed",
            "metadata":{"type":"completed"}});
        scope.redact_provider_json(&mut provider);
        assert_eq!(provider["type"], "response.completed");
        assert_eq!(provider["status"], "completed");
        assert_ne!(provider["metadata"]["type"], "completed");
    }

    #[test]
    fn provider_sequence_redacts_every_split_without_losing_unrelated_prose() {
        let scope = SecretValues::new(["canary".into()]);
        for split in 1..6 {
            let mut docs = vec![
                serde_json::json!({"type":"response.output_text.delta", "delta":format!("hello {}", &"canary"[..split])}),
                serde_json::json!({"type":"response.output_text.delta", "delta":format!("{} world", &"canary"[split..])}),
            ];
            assert!(scope.redact_provider_sequence(&mut docs));
            assert!(docs[0]["delta"].as_str().unwrap().starts_with("hello "));
            assert!(docs[1]["delta"].as_str().unwrap().ends_with(" world"));
            assert!(
                !docs
                    .iter()
                    .map(|doc| doc["delta"].as_str().unwrap())
                    .collect::<String>()
                    .contains("canary")
            );
        }
        let mut docs: Vec<_> = "canary"
            .chars()
            .map(|ch| serde_json::json!({"delta":ch.to_string()}))
            .collect();
        assert!(scope.redact_provider_sequence(&mut docs));
        assert!(docs.iter().all(|doc| doc["delta"] == ENV_REDACTED_VALUE));
        let sse = b"data: {\"delta\":\"can\"}\n\ndata: {\"delta\":\"ary\"}\n\ndata: [DONE]\n\n";
        let (bytes, marks) = scope.redact_sse_bytes_with_offsets(sse, &[3, sse.len() as u64]);
        let text = String::from_utf8(bytes.clone()).unwrap();
        assert!(!text.contains("can"));
        assert!(!text.contains("ary"));
        assert!(text.contains("[DONE]"));
        assert_eq!(marks, vec![0, bytes.len() as u64]);
        let (invalid, _) = scope.redact_sse_bytes_with_offsets(b"data: {bad canary", &[]);
        assert!(
            String::from_utf8(invalid)
                .unwrap()
                .contains("invalid-provider-payload")
        );
    }

    #[test]
    fn provider_stream_ignores_ping_joins_aliases_and_is_idempotent() {
        let scope = SecretValues::new(["canary".into()]);
        let mut docs = vec![
            serde_json::json!({"type":"response.output_text.delta","delta":"can"}),
            serde_json::json!({"type":"ping"}),
            serde_json::json!({"type":"response.output_text.delta","text":"ary"}),
        ];
        assert!(scope.redact_provider_sequence(&mut docs));
        assert_eq!(docs[0]["delta"], ENV_REDACTED_VALUE);
        assert_eq!(docs[2]["text"], ENV_REDACTED_VALUE);
        assert_eq!(docs[1]["type"], "ping");
        let short = SecretValues::new(["s".into()]);
        let original = docs.clone();
        assert!(!short.redact_provider_sequence(&mut docs));
        assert_eq!(docs, original);
        let scope = SecretValues::new(["a".into()]);
        let bytes = b"event: message_start\r\ndata: {\"type\":\"message_start\"}\r\n\r\n";
        assert_eq!(
            scope.redact_sse_bytes_with_offsets(bytes, &[3, bytes.len() as u64]),
            (bytes.to_vec(), vec![3, bytes.len() as u64])
        );
        let bytes = format!("data: {{\"delta\":\"{ENV_REDACTED_VALUE}\"}}\n\n");
        assert_eq!(
            short.redact_sse_bytes_with_offsets(bytes.as_bytes(), &[]).0,
            bytes.as_bytes()
        );
    }

    /// The SSE redactor decodes each frame once and skips the CRLF normalize
    /// when no CR is present. The `invalid` decision is exactly: non-empty, not
    /// `[DONE]`, and not decodable. A valid JSON `null` document is NOT a
    /// decode failure, so it must not force a rewrite.
    #[test]
    fn sse_invalid_decision_and_crlf_normalization_are_unchanged() {
        let scope = SecretValues::new(["canary".into()]);

        // Valid `null` document, nothing else to change: the capture is
        // returned byte-for-byte, CRLF included. A decode-failure sentinel
        // would have forced the rewrite and normalized the frame to LF.
        let null_frame = b"data: null\r\n\r\n";
        assert_eq!(
            scope.redact_sse_bytes_with_offsets(null_frame, &[null_frame.len() as u64]),
            (null_frame.to_vec(), vec![null_frame.len() as u64])
        );
        // `[DONE]` is not decodable but is explicitly not invalid.
        let done = b"data: [DONE]\r\n\r\n";
        assert_eq!(
            scope.redact_sse_bytes_with_offsets(done, &[done.len() as u64]),
            (done.to_vec(), vec![done.len() as u64])
        );
        // An empty data field is not decodable and is explicitly not invalid.
        let blank = b"data: \r\n\r\n";
        assert_eq!(
            scope.redact_sse_bytes_with_offsets(blank, &[blank.len() as u64]),
            (blank.to_vec(), vec![blank.len() as u64])
        );

        // A valid `null` document survives a rewrite of a neighbouring frame.
        let mixed = b"data: null\n\ndata: {\"delta\":\"canary\"}\n\n";
        assert_eq!(
            scope.redact_sse_bytes_with_offsets(mixed, &[]).0,
            format!("data: null\n\ndata: {{\"delta\":\"{ENV_REDACTED_VALUE}\"}}\n\n").as_bytes()
        );

        // A CRLF capture that IS rewritten normalizes to LF, as it always did.
        let crlf = b"data: {\"delta\":\"canary\"}\r\n\r\n";
        assert_eq!(
            scope.redact_sse_bytes_with_offsets(crlf, &[]).0,
            format!("data: {{\"delta\":\"{ENV_REDACTED_VALUE}\"}}\n\n").as_bytes()
        );

        // A genuinely undecodable frame still fails closed with the label.
        let bad = b"data: {bad canary";
        assert!(
            String::from_utf8(scope.redact_sse_bytes_with_offsets(bad, &[]).0)
                .unwrap()
                .contains("invalid-provider-payload")
        );
    }

    #[test]
    fn escaped_tool_argument_strings_redact_source_spans_at_every_split() {
        for (secret, arguments) in [
            (
                "canary",
                r#"{"command":"\u0063an\u0061ry","keep":"unrelated prose"}"#,
            ),
            (
                "🦀canary",
                r#"{"command":"\ud83e\udd80c\u0061nary","keep":"unrelated prose"}"#,
            ),
        ] {
            let scope = SecretValues::new([secret.into()]);
            for dialect in ["responses", "messages"] {
                let frame = |fragment: &str| {
                    if dialect == "responses" {
                        serde_json::json!({"type":"response.function_call_arguments.delta", "delta":fragment})
                    } else {
                        serde_json::json!({"type":"content_block_delta", "index":0,
                            "delta":{"type":"input_json_delta","partial_json":fragment}})
                    }
                };
                let path = if dialect == "responses" {
                    "/delta"
                } else {
                    "/delta/partial_json"
                };
                let mut single = frame(arguments);
                assert!(scope.redact_provider_json(&mut single));
                let decoded: serde_json::Value =
                    serde_json::from_str(single.pointer(path).unwrap().as_str().unwrap()).unwrap();
                assert!(!decoded["command"].as_str().unwrap().contains(secret));
                assert_eq!(decoded["keep"], "unrelated prose");
                for split in 1..arguments.len() {
                    let mut docs = vec![
                        frame(&arguments[..split]),
                        serde_json::json!({"type":"ping"}),
                        frame(&arguments[split..]),
                    ];
                    assert!(
                        scope.redact_provider_sequence(&mut docs),
                        "{dialect} split {split}"
                    );
                    let joined = [0, 2]
                        .iter()
                        .map(|&index| docs[index].pointer(path).unwrap().as_str().unwrap())
                        .collect::<String>();
                    let decoded: serde_json::Value = serde_json::from_str(&joined).unwrap();
                    assert!(
                        !decoded["command"].as_str().unwrap().contains(secret),
                        "{dialect} split {split}"
                    );
                    assert_eq!(decoded["keep"], "unrelated prose");
                    // Fragments retaining original unrelated suffix bytes stay
                    // in their original frame rather than being redistributed.
                    assert!(
                        docs[2]
                            .pointer(path)
                            .unwrap()
                            .as_str()
                            .unwrap()
                            .ends_with(&arguments[split..])
                            || docs[2]
                                .pointer(path)
                                .unwrap()
                                .as_str()
                                .unwrap()
                                .ends_with("\"unrelated prose\"}")
                    );
                }
            }
        }
    }

    #[test]
    fn trusted_base64_never_redacts_encoded_spelling() {
        use base64::Engine as _;
        let scope = SecretValues::new(["YW".into()]);
        let mut value = serde_json::json!("YWJj");
        assert!(!scope.redact_base64(&mut value));
        assert_eq!(value, "YWJj");
        let scope = SecretValues::new(["abc".into()]);
        assert!(scope.redact_base64(&mut value));
        assert_eq!(
            base64::engine::general_purpose::URL_SAFE
                .decode(value.as_str().unwrap())
                .unwrap(),
            ENV_REDACTED_VALUE.as_bytes()
        );
    }

    #[test]
    fn trusted_base64_redacts_url_safe_binary_bytes() {
        use base64::Engine as _;
        let encoding = base64::engine::general_purpose::URL_SAFE;
        let scope = SecretValues::new(["secret".into()]);
        let mut value = serde_json::json!(encoding.encode(b"\xfb\xffsecret\xff"));
        assert!(value.as_str().unwrap().starts_with("-_"));
        assert!(scope.redact_base64(&mut value));
        let decoded = encoding.decode(value.as_str().unwrap()).unwrap();
        assert_eq!(
            decoded,
            [
                b"\xfb\xff".as_slice(),
                ENV_REDACTED_VALUE.as_bytes(),
                b"\xff".as_slice()
            ]
            .concat()
        );
    }

    const DIAGNOSTIC_REDACTORS: [fn(&str) -> String; 2] =
        [|value| redact_diagnostic(value), redact_error_detail];

    #[test]
    fn diagnostic_hardened_assignment_grammar_is_bounded_and_escape_aware() {
        for name in [
            "client_secret",
            "refresh_token",
            "id_token",
            "db_password",
            "x_api_key",
            "AWS_SECRET_ACCESS_KEY",
            "private_key",
            "passwd",
            "signature",
        ] {
            for value in [
                format!("{name}=planted-credential keep=yes"),
                format!("\"{name}\": \"planted-credential\", \"keep\": \"yes\""),
                format!(r#"{{\"{name}\": \"planted-credential\", \"keep\": \"yes\"}}"#),
                format!(
                    r#"{{\"{name}\": \"planted-credential with \\\"inner\\\" tail\", \"keep\": \"yes\"}}"#
                ),
            ] {
                for redact in DIAGNOSTIC_REDACTORS {
                    let redacted = redact(&value);
                    assert!(
                        !redacted.contains("planted-credential"),
                        "{value}: {redacted}"
                    );
                    assert!(!redacted.contains("inner"), "{value}: {redacted}");
                    assert!(redacted.contains("keep"), "{value}: {redacted}");
                    assert_eq!(redact(&redacted), redacted, "{value}");
                }
            }
            for suffix in ["\"planted-credential\\\"tail", r#"\"planted-credential"#] {
                let value = format!("{name}={suffix}");
                assert!(!redact_diagnostic(value).contains("planted-credential"));
            }
        }
        for value in [
            "client_secret_count=42",
            "refresh_token_count=42",
            "private_key_count=42",
            "db_passwords=42",
            "signature_count=42",
            "min_tokens=42",
        ] {
            assert_eq!(redact_diagnostic(value), value);
        }
        assert_eq!(
            redact_diagnostic("Authorization header is missing"),
            "Authorization <redacted>"
        );
    }

    #[test]
    fn diagnostic_preserves_the_sentence_colon_after_a_redacted_query_value() {
        let value = concat!(
            "Failed to download SpecBench dataset from ",
            "http://<redacted>@127.0.0.1:8080/question.jsonl?api_key=<redacted>: ",
            "HTTP 503 Dataset Backend Refusal: controlled failure"
        );
        assert_eq!(redact_diagnostic(value), value);
        assert_eq!(redact_cli_diagnostic(value), value);
    }

    #[test]
    fn diagnostic_redactors_consume_marker_prefixed_credential_suffixes() {
        for value in [
            "api_key=<redacted>:suffix-secret",
            "https://user:password@host.test/v1?api_key=<redacted>:suffix-secret",
            "Authorization: <redacted>:suffix-secret",
            "Authorization: <redacted>: still-secret",
            "Cookie: session=<redacted>:suffix-secret",
            "Cookie: session=<redacted>: still-secret",
        ] {
            for redact in DIAGNOSTIC_REDACTORS {
                let redacted = redact(value);
                assert!(!redacted.contains("suffix-secret"), "{value} -> {redacted}");
                assert!(!redacted.contains("still-secret"), "{value} -> {redacted}");
                assert!(!redacted.contains("password"), "{value} -> {redacted}");
            }
            let redacted = redact_cli_diagnostic(value);
            assert!(!redacted.contains("suffix-secret"), "{value} -> {redacted}");
            assert!(!redacted.contains("still-secret"), "{value} -> {redacted}");
            assert!(!redacted.contains("password"), "{value} -> {redacted}");
        }
        assert_eq!(
            redact_diagnostic("api_key=<redacted>:suffix-secret"),
            "api_key=<redacted>"
        );
    }

    #[test]
    fn diagnostic_guard_and_field_spans_cover_the_union_of_original_continuations() {
        for value in [
            concat!(
                r#"failed https://h.test/v1?q="\\"&token=abc"#,
                "\tSEKRIT and more"
            ),
            concat!(
                r#"failed https://h.test/v1?q="\\"&token=abc"#,
                "\nSEKRIT and more"
            ),
            "failed https://h.test/v1?q=\"a\tb\"&authorization=Bearer SEKRIT",
            r#"failed https://h.test/v1?q="\\"&cookie=a=1; session=SEKRIT"#,
            concat!(r#"failed /v1?q="\\"&password=abc"#, "\r\nSEKRIT and more"),
            concat!(
                r#"failed https://h.test/v1?q="\\"&client_secret=abc"#,
                "\nSEKRIT and more"
            ),
            r#"failed https://h.test/v1?x_authorization="\\\"SEKRIT"&keep=SEKRIT-tail"#,
        ] {
            for redact in DIAGNOSTIC_REDACTORS {
                let redacted = redact(value);
                assert!(!redacted.contains("SEKRIT"), "{value:?}: {redacted:?}");
                assert!(redacted.starts_with("failed "), "{redacted}");
                assert_eq!(redact(&redacted), redacted, "{value:?}");
            }
        }
    }

    #[test]
    fn diagnostic_span_union_keeps_outer_quote_framing_for_contained_guards() {
        for name in ["token", "api_key", "client_secret"] {
            let value = format!(r#"{name}="https://h.test/v1?q='a\b'"tail"#);
            let expected = format!(r#"{name}="<redacted>"tail"#);
            for redact in DIAGNOSTIC_REDACTORS {
                assert_eq!(redact(&value), expected);
                assert_eq!(redact(&expected), expected);
            }
        }
    }

    #[test]
    fn diagnostic_serialized_values_follow_the_openers_escape_depth() {
        for depth in [1, 3, 7] {
            for name in ["api_key", "client_secret"] {
                let slash = "\\".repeat(depth);
                let inner = "\\".repeat(2 * depth + 1);
                let value = format!(
                    r#"{{{slash}"{name}{slash}": {slash}"SEKRIT more {inner}"inner{inner}" SEKRIT{slash}", {slash}"keep{slash}": {slash}"yes{slash}"}}"#
                );
                for redact in DIAGNOSTIC_REDACTORS {
                    let redacted = redact(&value);
                    assert!(!redacted.contains("SEKRIT"), "{value}: {redacted}");
                    assert!(!redacted.contains("inner"), "{value}: {redacted}");
                    assert!(redacted.contains("keep"), "{value}: {redacted}");
                    assert_eq!(redact(&redacted), redacted);
                }
            }
        }
    }

    #[test]
    fn diagnostic_assignment_splitter_and_cross_line_name_controls() {
        for separator in ["\t ", "\n  ", "\r\n ", "\u{2003}", "\u{001c}"] {
            for name in ["client_secret", "signature", "passwd"] {
                let value = format!("{name}=SEKRIT-1{separator}SEKRIT-2 keep=yes");
                for redact in DIAGNOSTIC_REDACTORS {
                    let redacted = redact(&value);
                    assert!(!redacted.contains("SEKRIT"), "{value:?}: {redacted:?}");
                    assert!(redacted.ends_with(" keep=yes"));
                    assert_eq!(redact(&redacted), redacted);
                }
            }
        }
        assert_eq!(
            redact_diagnostic("client_secret:\n  SEKRIT\nkeep: yes"),
            "client_secret:\n  <redacted>\nkeep: yes"
        );
    }

    #[test]
    fn explicit_assignment_names_accept_the_documented_prose_word_loss() {
        for (value, expected) in [
            (
                "Invalid signature: request rejected",
                "Invalid signature: <redacted> rejected",
            ),
            (
                "open /etc/passwd: permission denied",
                "open /etc/passwd: <redacted> denied",
            ),
            (
                "Invalid refresh_token: token expired",
                "Invalid refresh_token: <redacted> expired",
            ),
        ] {
            for redact in DIAGNOSTIC_REDACTORS {
                assert_eq!(redact(value), expected);
            }
        }
    }

    #[test]
    fn diagnostic_query_guard_cannot_be_disabled_by_a_header_replacement() {
        let value =
            r#"failed https://host.test/v1?x_authorization="\\\"planted-value"&keep=planted-tail"#;
        let redacted = redact_diagnostic(value);
        assert!(!redacted.contains("planted-value"));
        assert!(!redacted.contains("planted-tail"));
        assert!(redacted.contains("https://host.test/v1?"));
        assert_eq!(redact_diagnostic(&redacted), redacted);
        for benign in [
            r"https://host.test/v1?keep=one\two",
            "https://host.test/v1?keep=yes&count=3",
        ] {
            assert_eq!(redact_diagnostic(benign), benign);
        }
    }

    #[test]
    fn error_detail_redacts_relative_queries_and_neutralizes_terminal_controls() {
        for value in [
            "failed /v1?opaque=private-query#fragment-secret",
            "failed ?opaque=private-query#fragment-secret",
            "failed #fragment-secret",
            "failed host.test/v1?opaque=private-query#fragment-secret",
            "failed //host.test/v1?opaque=private-query#fragment-secret",
            "failed https://host.test/v1?opaque=private-query#fragment-secret",
            "failed\u{1b}[2J\u{009b}0m /v1?opaque=private-query",
        ] {
            let redacted = redact_error_detail(value);
            assert!(!redacted.contains("private-query"));
            assert!(!redacted.contains("fragment-secret"));
            assert!(!redacted.contains(['\u{1b}', '\u{009b}']));
            assert_eq!(redact_error_detail(&redacted), redacted);
        }
    }

    /// A `?`/`#` in prose is punctuation, not a URL query start. The strict
    /// projection must leave the token intact rather than erasing everything
    /// after the separator.
    #[test]
    fn error_detail_leaves_prose_question_marks_intact() {
        for value in [
            "rate limited?(retry)",
            "failed?code=500",
            "the server said no?#really",
        ] {
            assert_eq!(redact_error_detail(value), value, "{value:?}");
            assert_eq!(redact_diagnostic(value), value, "{value:?}");
        }
    }

    /// A credential value must not swallow the following line's field. The
    /// redactor exists to protect the record, not to corrupt it.
    #[test]
    fn error_detail_does_not_consume_the_next_line() {
        let value = "api_key: X\nnext: ok";
        assert_eq!(redact_diagnostic(value), "api_key: <redacted>\nnext: ok");
        assert_eq!(redact_error_detail(value), "api_key: <redacted>\nnext: ok");
        // The credential itself is still redacted.
        assert!(!redact_error_detail(value).contains("X\n"));
        // A continuation line that is not field-shaped is still part of the
        // credential and stays redacted.
        let continuation = "api_key: first\nsecond-line-tail";
        assert!(!redact_error_detail(continuation).contains("second-line-tail"));
        assert_eq!(
            redact_error_detail(continuation),
            "api_key: <redacted>\n<redacted>"
        );
    }

    /// The diagnostic redactor must honour the crate's own header classifier,
    /// not only its bounded name list: a provider-owned credential under a
    /// deployment-specific header name must not survive.
    #[test]
    fn diagnostic_redacts_classifier_sensitive_header_names() {
        for name in ["X-Tenant-Credential", "X-Acme-Auth", "X-Session-Id"] {
            assert!(
                is_sensitive_header_name(name),
                "classifier must call {name} sensitive"
            );
            for value in [
                format!("{name}: planted-credential"),
                format!("{name}=planted-credential keep=yes"),
                format!("\"{name}\": \"planted-credential\", \"keep\": \"yes\""),
            ] {
                for redact in DIAGNOSTIC_REDACTORS {
                    let redacted = redact(&value);
                    assert!(
                        !redacted.contains("planted-credential"),
                        "{value}: {redacted}"
                    );
                    assert!(redacted.contains("keep") || !value.contains("keep"));
                    assert_eq!(redact(&redacted), redacted, "{value}");
                }
            }
        }
        // The bounded assignment vocabulary is unchanged: a plain lowercase
        // assignment name is not a header and must not be rewritten.
        for value in [
            "min_tokens=42",
            "client_secret_count=42",
            "signature_count=42",
        ] {
            assert_eq!(redact_diagnostic(value), value);
        }
    }

    /// The exact provider-error-body shape that reached five artifact surfaces
    /// verbatim: a provider-owned credential under a deployment-specific header.
    /// Every surface renders the same `ErrorDetails::into_redacted` message, so
    /// proving this function covers the body proves the surfaces do.
    #[test]
    fn provider_error_body_classifier_headers_are_redacted() {
        let body = concat!(
            r#"{"error": {"message": "upstream rejected the request", "headers": "#,
            r#""X-Tenant-Credential: Z38CANTENANT0001; X-Acme-Auth: Z38CANACME0002; "#,
            r#"X-Session-Id: Z38CANSESSION0003", "type": "invalid_request_error"}}"#,
        );
        let redacted = redact_error_detail(body);
        for canary in ["Z38CANTENANT0001", "Z38CANACME0002", "Z38CANSESSION0003"] {
            assert!(!redacted.contains(canary), "leaked {canary}: {redacted}");
        }
        // The diagnostic survives; only the credential values are replaced.
        assert!(
            redacted.contains("upstream rejected the request"),
            "{redacted}"
        );
        assert_eq!(redact_error_detail(&redacted), redacted);
    }

    #[test]
    fn error_detail_redacts_scheme_relative_authorities_idempotently() {
        for value in [
            "failed //private-user:private-credential@host.test/v1",
            "failed //private-user@host.test/v1",
            "failed //private-user:private-credential@extra-user:extra-secret@host.test/v1?opaque=private-query",
            "failed //private-user:private-credential@host.test:bad/%ZZ?opaque=private-query#fragment-secret",
        ] {
            let redacted = redact_error_detail(value);
            for secret in [
                "private-user",
                "private-credential",
                "extra-user",
                "extra-secret",
                "private-query",
                "fragment-secret",
            ] {
                assert!(!redacted.contains(secret), "leaked {secret}: {redacted}");
            }
            assert!(redacted.contains("host.test"));
            assert_eq!(redact_error_detail(&redacted), redacted);
        }
    }

    #[test]
    fn diagnostic_redacts_apostrophe_userinfo_in_all_authority_forms() {
        for prefix in ["https://", "//", ""] {
            for userinfo in [
                "alice:sec'ret",
                "ali'ce:private-credential",
                "ali'ce:sec'ret",
            ] {
                let value = format!("failed {prefix}{userinfo}@host.test/v1");
                let redacted = redact_diagnostic(&value);
                assert_eq!(redacted, format!("failed {prefix}<redacted>@host.test/v1"));
                assert_eq!(redact_diagnostic(&redacted), redacted);
                assert_eq!(redact_error_detail(&redacted), redacted);
            }
        }
    }

    #[test]
    fn error_detail_redacts_apostrophe_and_single_quoted_query_values() {
        for prefix in ["https://host.test", "//host.test", "host.test", ""] {
            for query in [
                "opaque=private-'query-tail",
                "opaque='private-query with quoted-query-tail'",
                "opaque='private-query'&next='quoted-query-tail with spaces'",
                r#"opaque="private-query with quoted-query-tail""#,
            ] {
                for wrapper in ["", "'", "\""] {
                    let value = format!("failed {wrapper}{prefix}/v1?{query}{wrapper}");
                    let redacted = redact_error_detail(&value);
                    for secret in ["private-", "query-tail", "with spaces"] {
                        assert!(!redacted.contains(secret), "leaked {secret}: {redacted}");
                    }
                    assert!(redacted.contains("/v1?"), "{redacted}");
                    assert_eq!(redact_error_detail(&redacted), redacted);
                }
            }
        }
    }

    #[test]
    fn error_detail_uses_leading_authority_prefix_with_nested_schemes() {
        for prefix in ["https://", "//"] {
            for userinfo in [
                "private-user:private-credential",
                "alice:sec'ret",
                "alice:sec'ret@extra-user:extra-secret",
            ] {
                for suffix in [
                    "/v1?next=https://other.test",
                    "/http://other.test",
                    "/it's/http://other.test?opaque='private-query with quoted-query-tail'",
                ] {
                    for wrapper in ["", "'", "\""] {
                        let value = format!(
                            "failed {wrapper}{prefix}{userinfo}@host.test{suffix}{wrapper}"
                        );
                        let redacted = redact_error_detail(&value);
                        for secret in [
                            "private-user",
                            "private-credential",
                            "alice",
                            "sec'ret",
                            "extra-user",
                            "extra-secret",
                            "private-query",
                            "quoted-query-tail",
                        ] {
                            assert!(!redacted.contains(secret), "leaked {secret}: {redacted}");
                        }
                        assert!(redacted.contains("<redacted>@host.test"), "{redacted}");
                        assert_eq!(redact_error_detail(&redacted), redacted);
                    }
                }
            }
        }
    }

    #[test]
    fn sensitive_names_match_case_insensitively() {
        for name in [
            "authorization",
            "Authorization",
            "AUTHORIZATION",
            "Proxy-Authorization",
            "Cookie",
            "Set-Cookie",
            "X-Api-Key",
            "API-Key",
            "OCP-APIM-Subscription-Key",
            "X-Goog-Api-Key",
            "X-Functions-Key",
            "AEG-Sas-Key",
            "X-Amz-Security-Token",
            "X-Auth-Token",
            "X-Access-Token",
            "X-Session-Token",
            "X-Csrf-Token",
            "X-Xsrf-Token",
        ] {
            assert!(is_sensitive_header_name(name), "{name} must be sensitive");
        }
    }

    #[test]
    fn credential_name_fragments_match() {
        // The substring layer exists for deployment-specific credential
        // headers an exact-name list cannot anticipate (oracle parity).
        for name in [
            "X-Acme-Token",
            "X-Custom-Auth",
            "X-Tenant-Secret",
            "X-Session-Id",
            "X-ApiKey",
            "WWW-Authenticate",
        ] {
            assert!(
                is_sensitive_header_name(name),
                "{name} must match a credential fragment"
            );
        }
    }

    #[test]
    fn non_sensitive_names_pass() {
        for name in [
            "content-type",
            "x-request-id",
            "x-correlation-id",
            "accept",
            "x-custom-tracking",
        ] {
            assert!(!is_sensitive_header_name(name), "{name} must pass through");
        }
    }

    #[test]
    fn redact_header_map_preserves_key_case_and_other_values() {
        let headers = BTreeMap::from([
            ("Authorization".to_string(), "Bearer secret".to_string()),
            ("Content-Type".to_string(), "application/json".to_string()),
        ]);
        let redacted = redact_header_map(&headers);
        assert_eq!(
            redacted.get("Authorization").map(String::as_str),
            Some(REDACTED_VALUE),
        );
        assert_eq!(
            redacted.get("Content-Type").map(String::as_str),
            Some("application/json"),
        );
    }

    #[test]
    fn secret_values_decode_url_spans_without_rewriting_input() {
        let secrets = SecretValues::new([
            "tenant/secret value".to_owned(),
            "a+b".to_owned(),
            "a*b~c".to_owned(),
        ]);
        for input in [
            "tenant/secret value",
            "tenant%2Fsecret%20value",
            "tenant%2fsecret+value",
            "%74enant%2Fsecret%20value",
            "a%2Bb",
            "a*b~c",
            "a%2Ab%7Ec",
            "a%2ab%7ec",
        ] {
            let redacted = secrets.redact_url_component(input, true);
            assert!(redacted.contains(ENV_REDACTED_VALUE), "{input}: {redacted}");
            assert!(!redacted.contains("tenant/secret value"), "{redacted}");
            assert!(!redacted.contains("tenant%2Fsecret"), "{redacted}");
            assert!(!redacted.contains("tenant%2fsecret"), "{redacted}");
            assert!(!redacted.contains("%74enant"), "{redacted}");
            assert!(!redacted.contains("a%2Bb"), "{redacted}");
            assert!(!redacted.contains("a%2Ab"), "{redacted}");
            assert!(!redacted.contains("a%2ab"), "{redacted}");
        }
        for input in [
            "https://example.test:badport/%zz",
            "not a url %zz",
            "https://example.test/?x=%zz",
            "https://example.test/plain",
        ] {
            assert_eq!(secrets.redact_url(input), input, "{input}");
        }
        let once = secrets
            .redact_url("https://example.test/tenant%2Fsecret%20value?x=tenant%2Fsecret+value");
        assert!(!once.contains("tenant%2Fsecret+value"), "{once}");
        assert_eq!(secrets.redact_url(&once), once);
        assert_eq!(
            SecretValues::new(["a b".to_owned()]).redact_url("https://example.test/a+b"),
            "https://example.test/a+b",
            "a generic URI path plus is not a space"
        );
    }

    #[test]
    fn redact_url_redacts_userinfo_for_any_scheme() {
        assert_eq!(
            redact_url("http://user:secret@host:99999/metrics"),
            "http://<redacted>@host:99999/metrics"
        );
        assert_eq!(
            redact_url("postgresql://user:secret@db:5432/mlflow"),
            "postgresql://<redacted>@db:5432/mlflow"
        );
        assert_eq!(
            redact_url("https://token-only@host/metrics"),
            "https://<redacted>@host/metrics"
        );
    }

    #[test]
    fn redact_url_redacts_bare_userinfo_without_scheme() {
        assert_eq!(redact_url("user:pass@host:99999"), "<redacted>@host:99999");
    }

    /// A password may contain `@`. Matching to the first one would redact only
    /// the leading `user:p` and leave the password's tail in the output, so the
    /// scheme pass matches to the last `@` in the authority. This is the one
    /// deliberate divergence from the pinned oracle. The bare
    /// form below is NOT covered by it and stays oracle-identical.
    #[test]
    fn redact_url_redacts_userinfo_whose_password_contains_at_sign() {
        for (input, expected) in [
            (
                "postgresql://u:p@ss@host/db",
                "postgresql://<redacted>@host/db",
            ),
            (
                "https://user:p@ss@example.com/v1",
                "https://<redacted>@example.com/v1",
            ),
            ("https://a@b@c@host/x", "https://<redacted>@host/x"),
        ] {
            assert_eq!(redact_url(input), expected, "{input}");
        }
    }

    /// The bare form has no scheme, so `/`, `?` and `#` do not delimit an
    /// authority there and must stay inside the password class. Excluding them
    /// stops the match before the `@` and leaves the credential in the output.
    #[test]
    fn redact_url_redacts_bare_userinfo_whose_password_contains_a_url_delimiter() {
        for (input, expected) in [
            ("user:pa/ss@host:99999", "<redacted>@host:99999"),
            ("user:p?w@host", "<redacted>@host"),
            ("user:p#w@host/db", "<redacted>@host/db"),
        ] {
            assert_eq!(redact_url(input), expected, "{input}");
        }
    }

    /// Both implementations stop a bare password containing `@` at the first
    /// one. Pinned deliberately: this is the coverage the scheme pass buys and
    /// the bare form does not.
    #[test]
    fn redact_url_bare_userinfo_stops_at_the_first_at_sign() {
        assert_eq!(
            redact_url("user:p@ss@host:99999"),
            "<redacted>@ss@host:99999"
        );
    }

    /// The last-`@` rule must not reach past the authority: an `@` in a path or
    /// query string stays untouched. The bare form keeps its path too, but it
    /// stops at the first `@`, so its tail is not redacted.
    #[test]
    fn redact_url_last_at_rule_stops_at_the_authority() {
        for (input, expected) in [
            (
                "https://user:p@ss@host/v1/users@example.com",
                "https://<redacted>@host/v1/users@example.com",
            ),
            (
                "https://user:p@ss@host?email=a@b.com",
                "https://<redacted>@host?email=a@b.com",
            ),
            ("user:p@ss@host/path@x", "<redacted>@ss@host/path@x"),
        ] {
            assert_eq!(redact_url(input), expected, "{input}");
        }
    }

    #[test]
    fn redact_url_leaves_at_signs_in_path_and_query_alone() {
        let url = "http://host/users@example.com?email=a@b.com";
        assert_eq!(redact_url(url), url);
    }

    /// The userinfo and query passes compose in one URL, and an encoded
    /// separator spelling is redacted too.
    #[test]
    fn redact_url_redacts_userinfo_and_query_parameters_together() {
        assert_eq!(
            redact_url(
                "https://user:password@example.invalid/v1?api_key=secret&safe=one&token=two"
            ),
            "https://<redacted>@example.invalid/v1?api_key=<redacted>&safe=one&token=<redacted>"
        );
        assert_eq!(
            redact_url("https://example.invalid/?api%5Fkey=secret"),
            "https://example.invalid/?api%5Fkey=<redacted>"
        );
    }

    /// The oracle's `[-_ ]?` word boundaries also admit the zero-separator
    /// spellings, and the plus spelling decodes to the space variant. Ordinary
    /// names, and spellings the pattern does not admit (double separators,
    /// missing literal hyphens), are kept.
    #[test]
    fn redact_url_matches_the_oracles_optional_separator_spellings() {
        for name in [
            "accesstoken",
            "ACCESSTOKEN",
            "authtoken",
            "bearertoken",
            "idtoken",
            "refreshtoken",
            "clientsecret",
            "accesskeyid",
            "access+key+id",
        ] {
            assert_eq!(
                redact_url(&format!("https://example.invalid/?{name}=secret")),
                format!("https://example.invalid/?{name}=<redacted>"),
                "{name}"
            );
        }
        for name in ["monkey", "token_count", "access--key", "xamzsignature"] {
            let url = format!("https://example.invalid/?{name}=secret");
            assert_eq!(redact_url(&url), url, "{name}");
        }
    }

    #[test]
    fn redact_url_leaves_credentialess_and_schemeless_inputs_unchanged() {
        for url in [
            "http://host/metrics",
            "host:99999/metrics",
            "http://host/metrics?rows=10",
        ] {
            assert_eq!(redact_url(url), url);
        }
    }

    #[test]
    fn restoring_a_private_url_preserves_the_public_content_pin() {
        let digest = "a".repeat(64);
        let secret = "https://bucket.test/data?X-Amz-Signature=secret";
        let public = format!("https://bucket.test/data?X-Amz-Signature=<redacted>#sha256={digest}");
        let restored = restore_url_with_public_pin(secret, &public).expect("restore pinned URL");
        assert_eq!(restored, format!("{secret}#sha256={digest}"));
        assert_eq!(
            redact_url(&restored),
            public,
            "re-redaction must be non-vacuous"
        );
        assert_eq!(
            restore_url_with_public_pin(&restored, &public).as_deref(),
            Some(restored.as_str()),
            "an already restored pin is idempotent"
        );
        assert!(
            restore_url_with_public_pin(&restored, &public.replace(&digest, &"b".repeat(64)))
                .is_none(),
            "a different pin refuses restoration"
        );
        assert!(
            restore_url_with_public_pin(secret, &public.replace(&digest, "not-a-digest")).is_none(),
            "a malformed public pin refuses restoration"
        );
        assert_eq!(
            restore_url_with_public_pin(
                secret,
                "https://bucket.test/data?X-Amz-Signature=<redacted>"
            )
            .as_deref(),
            Some(secret),
            "ordinary Secret restoration is unchanged without a pin"
        );
    }

    #[test]
    fn redact_url_redacts_sensitive_query_parameter_values_only() {
        assert_eq!(
            redact_url("http://host/metrics?api_key=k&rows=10"),
            "http://host/metrics?api_key=<redacted>&rows=10"
        );
        for name in [
            "token",
            "SIG",
            "x-amz-signature",
            "client_secret",
            "password",
        ] {
            let redacted = redact_url(&format!("http://host/metrics?{name}=v"));
            assert_eq!(redacted, format!("http://host/metrics?{name}=<redacted>"));
        }
    }

    #[test]
    fn redact_query_string_redacts_a_bare_query_without_a_leading_question_mark() {
        // `redact_url`'s parameter pass needs a `?`/`&` separator, so the
        // bare form a listener records from `request.uri().query()` would
        // otherwise pass through untouched. The first pair is the load-bearing
        // case: it carries no separator of its own.
        assert_eq!(
            redact_query_string("api_key=SECRET&rows=10"),
            "api_key=<redacted>&rows=10"
        );
        // Correlation tags are non-sensitive names and keep their bytes, so
        // `parse_media_tag` still finds `rid`/`mi`/`td` after redaction.
        assert_eq!(
            redact_query_string("rid=req-1&mi=0&td=1000&token=SECRET"),
            "rid=req-1&mi=0&td=1000&token=<redacted>"
        );
        // Empty and credential-free queries are unchanged.
        assert_eq!(redact_query_string(""), "");
        assert_eq!(redact_query_string("raw=1&rows=10"), "raw=1&rows=10");
        // Idempotent: redacting a redacted query changes nothing.
        let once = redact_query_string("api_key=SECRET");
        assert_eq!(redact_query_string(&once), once);
    }

    #[test]
    fn redact_url_matches_percent_decoded_parameter_names() {
        // The server decodes the name before dispatch; each of these encodes
        // the sensitive name `api_key` (per the oracle).
        for name in ["api%5Fkey", "%61pi_key", "api+key"] {
            let redacted = redact_url(&format!("http://host/metrics?{name}=v"));
            assert_eq!(redacted, format!("http://host/metrics?{name}=<redacted>"));
        }
    }

    #[test]
    fn redact_url_matches_python_ignorecase_unicode_extras() {
        // Python's re.IGNORECASE folds U+0130 (İ) and U+0131 (ı) into the i
        // class, which the regex crate's Unicode simple fold does not; both
        // implementations fold U+017F (ſ) to s and U+212A (K) to k. Pinned
        // against the oracle executed on these exact inputs.
        for name in ["apİ_key", "apı_key", "ſig", "Key"] {
            let redacted = redact_url(&format!("http://host/metrics?{name}=v"));
            assert_eq!(redacted, format!("http://host/metrics?{name}=<redacted>"));
        }
        // And the percent-encoded (UTF-8) spellings of İ and ı.
        for name in ["ap%C4%B0_key", "ap%C4%B1_key"] {
            let redacted = redact_url(&format!("http://host/metrics?{name}=v"));
            assert_eq!(redacted, format!("http://host/metrics?{name}=<redacted>"));
        }
    }

    #[test]
    fn redact_url_keeps_undecodable_parameter_names_raw() {
        // %FF is not UTF-8; it cannot name a sensitive parameter on the
        // server either, so the oracle keeps the raw text rather than
        // dropping it.
        let url = "http://host/metrics?%FF=v";
        assert_eq!(redact_url(url), url);
    }

    #[test]
    fn redact_url_handles_userinfo_and_query_together() {
        assert_eq!(
            redact_url("http://user:secret@host:99999/metrics?api_key=k"),
            "http://<redacted>@host:99999/metrics?api_key=<redacted>"
        );
    }

    #[test]
    fn diagnostic_and_error_detail_redact_control_split_credentials() {
        for whitespace in ["\n", "\r", "\r\n", "\t"] {
            for prefix in ["https://", "//", ""] {
                let value = format!(
                    "{prefix}split-user:private-prefix{whitespace}split-secret@host.test/v1"
                );
                for redact in DIAGNOSTIC_REDACTORS {
                    let redacted = redact(&value);
                    for secret in ["split-user", "private-prefix", "split-secret"] {
                        assert!(!redacted.contains(secret), "{value:?} leaked: {redacted:?}");
                    }
                    assert!(redacted.contains("@host.test/v1"), "{redacted:?}");
                    assert_eq!(redact(&redacted), redacted);
                    assert_eq!(redacted.matches('\n').count(), value.matches('\n').count());
                    assert_eq!(redacted.matches('\t').count(), value.matches('\t').count());
                }
            }
            for field in [
                "Authorization: Bearer",
                "X-Api-Key:",
                "password=",
                "{\"token\":",
            ] {
                let value = format!(
                    "{field}private-prefix{whitespace}  split-secret and the server said try again later"
                );
                for redact in DIAGNOSTIC_REDACTORS {
                    let redacted = redact(&value);
                    assert!(!redacted.contains("private-prefix"), "{redacted:?}");
                    assert!(!redacted.contains("split-secret"), "{redacted:?}");
                    assert_eq!(redact(&redacted), redacted, "{value:?}");
                    if !field.starts_with("Authorization") {
                        assert!(
                            redacted.contains("and the server said try again later"),
                            "{redacted:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn diagnostic_and_error_detail_redact_multiline_escaped_and_truncated_quotes() {
        for value in [
            "?opaque='private-prefix\nquery-tail'",
            "https://host.test/v1?opaque=\"private-prefix\nquery-tail\"",
            "?opaque='private-prefix\\' query-tail'",
            "?opaque=\"private-prefix\\\" query-tail\"",
            "password=\"private-prefix\\\" escaped-tail\" model=benign",
            "password='private-prefix\\' escaped-tail' model=benign",
            "{\"password\":\"private-prefix\\\" escaped-tail\",\"keep\":7}",
            "{'password':'private-prefix\\' escaped-tail','keep':7}",
            "password=\"private-prefix\\\" escaped-tail",
            "?opaque='private-prefix\nquery-tail",
        ] {
            for redact in DIAGNOSTIC_REDACTORS {
                let redacted = redact(value);
                for secret in ["private-prefix", "query-tail", "escaped-tail"] {
                    assert!(!redacted.contains(secret), "{value:?} leaked: {redacted:?}");
                }
                assert_eq!(redact(&redacted), redacted, "{value:?}");
                assert_eq!(redacted.matches('\n').count(), value.matches('\n').count());
                if value.contains("model=benign") {
                    assert!(redacted.contains("model=benign"));
                }
                if value.contains("keep") {
                    assert!(redacted.contains("keep"));
                }
            }
        }
    }

    #[test]
    fn oracle_header_and_escaped_token_forms_do_not_leak() {
        // Secret-absence pins from the oracle (ai-dynamo/aiperf @ 577ecf9680);
        // byte-for-byte replacement shape is not the contract.
        for value in [
            "Authorization Bearer parity-secret",
            "invalid authorization bearer parity-secret",
            "x-api-key parity-secret",
            "ocp-apim-subscription-key parity-secret",
            "cookie session=parity-secret",
            "Set-Cookie sid=parity-secret",
            "x_authorization: Bearer parity-secret",
            r#"token=\"parity-secret\""#,
            r"token=\'parity-secret\'",
            "x-auth-token parity-secret",
            "x-access-token parity-secret",
            "x-session-token parity-secret",
            "x-csrf-token parity-secret",
            "x-xsrf-token parity-secret",
            "AuthorizationBearer parity-secret",
            "x-api-keyparity-secret",
        ] {
            for redact in DIAGNOSTIC_REDACTORS {
                let redacted = redact(&format!("component-42 failed {value}"));
                assert!(
                    !redacted.contains("parity-secret"),
                    "{value:?}: {redacted:?}"
                );
                assert!(redacted.contains("component-42 failed"));
                assert_eq!(redact(&redacted), redacted, "{value:?}");
            }
        }
    }

    #[test]
    fn escaped_quoted_tokens_consume_inner_quotes_and_keep_adjacent_prose() {
        for quote in ['"', '\''] {
            for inner in [
                "escaped-token-secret".to_owned(),
                format!(r"prefix\\\{quote}escaped-token-secret"),
            ] {
                let token = format!("\\{quote}{inner}\\{quote}");
                assert_eq!(
                    escaped_quoted_value_end(&token, 1, quote as u8),
                    token.len()
                );
                for redact in DIAGNOSTIC_REDACTORS {
                    let redacted = redact(&format!(
                        "token={token} and the server said try again later"
                    ));
                    assert!(!redacted.contains("escaped-token-secret"));
                    assert!(redacted.ends_with(" and the server said try again later"));
                    assert_eq!(redact(&redacted), redacted);
                    let truncated = format!("token=\\{quote}{inner}\\");
                    let redacted = redact(&truncated);
                    assert!(!redacted.contains("escaped-token-secret"));
                    assert_eq!(redact(&redacted), redacted);
                }
            }
        }
    }

    #[test]
    fn escaped_quotes_inside_unquoted_tokens_do_not_strand_credentials() {
        for value in [
            r#"token=\\\"parity-secret\\\""#,
            r#"token=prefix\"parity-secret\""#,
            r#"token=\\\'parity-secret\\\'"#,
            r#"token=prefix\'parity-secret\'"#,
        ] {
            for redact in DIAGNOSTIC_REDACTORS {
                let redacted = redact(&format!(
                    "component-42 failed {value} and the server said try again later"
                ));
                assert!(
                    !redacted.contains("parity-secret"),
                    "{value:?}: {redacted:?}"
                );
                assert!(redacted.starts_with("component-42 failed token=<redacted>"));
                assert!(redacted.ends_with(" and the server said try again later"));
                assert_eq!(redact(&redacted), redacted, "{value:?}");
            }
        }
        for quote in ['"', '\''] {
            for run in 0..=6 {
                let prefix = format!("prefix{}", "\\".repeat(run));
                let value = format!("{prefix}{quote}parity-secret{quote}");
                let end = if run % 2 == 0 {
                    prefix.len()
                } else {
                    // The escaped opener is consumed; the unescaped closer
                    // remains the ordinary scanner's structural boundary.
                    value.len() - 1
                };
                assert_eq!(unquoted_value_end(&value, false), end, "{value:?}");
            }
        }
    }

    #[test]
    fn terminal_backslashes_cannot_strand_unterminated_quoted_credentials() {
        for quote in ['"', '\''] {
            for content in [
                "terminal-backslash-secret",
                r"a\b terminal-backslash-secret",
            ] {
                for trailing in 1..=4 {
                    let quoted = format!("{quote}{content}{}", "\\".repeat(trailing));
                    assert_eq!(quoted_value_end(&quoted), quoted.len());
                    for prefix in [
                        "https://host.test/v1",
                        "//host.test/v1",
                        "host.test/v1",
                        "/v1",
                        "",
                    ] {
                        let url = format!("{prefix}?opaque={quoted}");
                        let matched = ERROR_URL.find(&url).expect("query token must match");
                        assert_eq!(matched.as_str(), url, "truncated quoted URL: {url:?}");
                        for redact in DIAGNOSTIC_REDACTORS {
                            let redacted = redact(&format!("component-42 failed {url}"));
                            assert!(
                                !redacted.contains("terminal-backslash-secret"),
                                "{redacted:?}"
                            );
                            assert!(redacted.contains("component-42 failed"));
                            if !prefix.is_empty() {
                                assert!(redacted.contains(prefix), "{redacted:?}");
                            }
                            assert_eq!(redact(&redacted), redacted);
                        }
                    }
                    for prefix in ["https://host.test/key=", "//host.test/key="] {
                        let url = format!("{prefix}{quoted}");
                        assert_eq!(
                            ERROR_URL
                                .find(&url)
                                .expect("authority token must match")
                                .as_str(),
                            url,
                            "truncated quoted authority: {url:?}"
                        );
                    }
                    for value in [
                        format!("component-42 password={quoted}"),
                        format!("component-42 {{\"password\":{quoted}"),
                    ] {
                        for redact in DIAGNOSTIC_REDACTORS {
                            let redacted = redact(&value);
                            assert!(
                                !redacted.contains("terminal-backslash-secret"),
                                "{redacted:?}"
                            );
                            assert!(redacted.contains("component-42"));
                            assert_eq!(redact(&redacted), redacted);
                        }
                    }
                    // An even trailing run leaves the following quote unescaped;
                    // an odd run escapes it, so EOS remains the only boundary.
                    let closed = format!("{quoted}{quote} model=benign");
                    let end = if trailing % 2 == 0 {
                        quoted.len() + quote.len_utf8()
                    } else {
                        closed.len()
                    };
                    assert_eq!(quoted_value_end(&closed), end);
                    for redact in DIAGNOSTIC_REDACTORS {
                        let redacted = redact(&format!("password={closed}"));
                        assert!(!redacted.contains("terminal-backslash-secret"));
                        assert_eq!(redacted.contains("model=benign"), trailing % 2 == 0);
                        assert_eq!(redact(&redacted), redacted);
                    }
                }
            }
        }
    }

    #[test]
    fn long_header_and_whitespace_runs_preserve_scanner_boundaries() {
        let header = format!(
            "Cookie: {}header-tail\nHost: host.test",
            "a ".repeat(16_384)
        );
        let continuation = format!(
            "password=secret\n{}private-tail and the server said try again later",
            " \t".repeat(16_384)
        );
        for redact in DIAGNOSTIC_REDACTORS {
            let redacted = redact(&header);
            assert_eq!(redacted, "Cookie: <redacted>\nHost: host.test");
            assert_eq!(redact(&redacted), redacted);
            let redacted = redact(&continuation);
            assert!(!redacted.contains("private-tail"));
            assert!(redacted.ends_with(" and the server said try again later"));
            assert_eq!(redacted.matches('\t').count(), 16_384);
            assert_eq!(redact(&redacted), redacted);
        }
        // A space before control whitespace still ends an ordinary token;
        // indentation after a control continuation does not. Unicode whitespace
        // retains its prior ownership rather than creating a new boundary.
        for (value, end) in [
            ("secret \n tail", 6),
            ("secret\n   tail rest", 14),
            ("secret\u{2003} tail", 9),
            ("secret\u{2003}\t tail rest", 15),
        ] {
            assert_eq!(unquoted_value_end(value, false), end, "{value:?}");
        }
        assert!(!known_next_field(&"a ".repeat(16_384)));
        assert!(known_next_field("password=value"));
    }

    #[test]
    fn diagnostic_query_guard_distinguishes_unquoted_backslashes_from_quoted_escapes() {
        for prefix in ["", "https://host.test/v1", "//host.test/v1", "/v1"] {
            for query in [r"?keep=one\two", r"?keep='ordinary'&next=one\two"] {
                let value = format!("failed {prefix}{query} component-42 with readable prose");
                assert_eq!(redact_diagnostic(&value), value);
                assert_eq!(redact_diagnostic(redact_diagnostic(&value)), value);
                let strict = redact_error_detail(&value);
                assert!(!strict.contains(r"one\two"), "{strict:?}");
                assert!(strict.contains("component-42 with readable prose"));
                assert_eq!(redact_error_detail(&strict), strict);
            }
            for query in [
                r#"?opaque='private\"tail'"#,
                r#"?opaque="private\'tail""#,
                "?opaque='private\ntail'",
                "?opaque='private\ttail'",
                "?keep='ordinary'&opaque='private\\\"tail'",
            ] {
                let value = format!("failed {prefix}{query} component-42 with readable prose");
                for redact in DIAGNOSTIC_REDACTORS {
                    let redacted = redact(&value);
                    assert!(!redacted.contains("private"), "{redacted:?}");
                    assert!(!redacted.contains("tail"), "{redacted:?}");
                    assert!(redacted.contains("component-42 with readable prose"));
                    assert_eq!(redact(&redacted), redacted);
                    assert_eq!(redacted.matches('\n').count(), value.matches('\n').count());
                    assert_eq!(redacted.matches('\t').count(), value.matches('\t').count());
                }
            }
        }
    }

    #[test]
    fn whole_cookie_and_authorization_headers_preserve_separate_benign_headers() {
        let value = concat!(
            "Content-Type: application/json; charset=UTF-8\n",
            "Cookie: first=cookie-secret-a; second=cookie-secret-b\n",
            "X-Request-ID: component-42 with readable prose\n",
            "Set-Cookie: first=\"cookie-secret-c\"; second='cookie-secret-d'; Path=/; HttpOnly\n",
            "Host: host.test\n",
            "Authorization: Bearer auth-prefix\n auth-tail\n",
            "X-Correlation-ID: transport-http with readable prose\n",
            "password=hunter2 and the server said try again later",
        );
        for redact in DIAGNOSTIC_REDACTORS {
            let redacted = redact(value);
            for secret in [
                "cookie-secret-a",
                "cookie-secret-b",
                "cookie-secret-c",
                "cookie-secret-d",
                "auth-prefix",
                "auth-tail",
                "hunter2",
            ] {
                assert!(!redacted.contains(secret), "{redacted:?}");
            }
            for benign in [
                "Content-Type: application/json; charset=UTF-8",
                "X-Request-ID: component-42 with readable prose",
                "Host: host.test",
                "X-Correlation-ID: transport-http with readable prose",
                "password=<redacted> and the server said try again later",
            ] {
                assert!(redacted.contains(benign), "lost {benign:?}: {redacted:?}");
            }
            assert_eq!(redact(&redacted), redacted);
        }
        assert_eq!(
            redact_diagnostic("password=hunter2 and the server said try again later"),
            "password=<redacted> and the server said try again later"
        );
    }

    #[test]
    fn redacts_urls_headers_and_structured_secret_fields() {
        let diagnostic = concat!(
            "connect https://user:password@host.test/v1; ",
            "fallback=user2:password2@other.test; ",
            "Authorization: Bearer auth-secret\n",
            "x-api-key: header-secret, api_key=query-secret&keep=yes; ",
            r#"{"token":"json-secret","requests":7}"#,
        );

        let redacted = redact_diagnostic(diagnostic);

        for secret in [
            "user:password",
            "user2:password2",
            "auth-secret",
            "header-secret",
            "query-secret",
            "json-secret",
        ] {
            assert!(!redacted.contains(secret), "leaked {secret:?}: {redacted}");
        }
        assert!(redacted.contains("https://<redacted>@host.test/v1"));
        assert!(redacted.contains("keep=yes"));
        assert!(redacted.contains(r#""requests":7"#));
    }

    #[test]
    fn preserves_actionable_non_secret_values_and_is_idempotent() {
        let diagnostic = "unknown endpoint chat; model=foo@bar; completion_tokens=12; https://host.test/users@example.com";
        let once = redact_diagnostic(diagnostic);
        assert_eq!(once, diagnostic);
        assert_eq!(redact_diagnostic(&once), once);
    }

    #[test]
    fn redacts_cookies_and_quoted_multiword_secret_values() {
        let diagnostic = concat!(
            "Cookie: session=sentinel-cookie-value\n",
            "Set-Cookie: auth=secret-cookie\n",
            r#"password="hunter 2" token='two words' "#,
            r#"{"secret":"multi word secret","keep":7}"#,
        );

        let redacted = redact_diagnostic(diagnostic);

        for secret in [
            "sentinel-cookie-value",
            "secret-cookie",
            "hunter 2",
            "two words",
            "multi word secret",
        ] {
            assert!(!redacted.contains(secret), "leaked {secret:?}: {redacted}");
        }
        // Quoted multiword values are consumed whole, leaving no suffix leak.
        assert!(!redacted.contains("2\""));
        assert!(!redacted.contains("words'"));
        // Benign non-secret structure survives.
        assert!(redacted.contains(r#""keep":7"#));
        assert_eq!(redact_diagnostic(&redacted), redacted);
    }

    #[test]
    fn extra_input_keys_match_the_sensitive_name_rules() {
        // One exact header name, one query-pattern word, one compound, and
        // the fail-safe substring layer (deployment-specific credential names
        // and the deliberate over-redaction of credential-fragmented benign
        // generation parameters).
        for key in [
            "authorization",
            "api_key",
            "client_secret",
            "x-acme-token",
            "tenant_session",
            "min_tokens",
            "max_tokens",
            "token_count",
        ] {
            assert!(is_sensitive_extra_input_key(key), "{key} must match");
        }
        for key in ["ignore_eos", "payload_template", "stop"] {
            assert!(!is_sensitive_extra_input_key(key), "{key} must pass");
        }
    }

    #[test]
    fn extra_inputs_token_redacts_pair_values_of_sensitive_keys() {
        assert_eq!(
            redact_extra_inputs_token("api_key:SECRET-EXTRA"),
            "api_key:<redacted>"
        );
        assert_eq!(
            redact_extra_inputs_token("api_key:SECRET-EXTRA,ignore_eos:true,min_tokens:b:256"),
            "api_key:<redacted>,ignore_eos:true,min_tokens:<redacted>"
        );
        // Keys and benign values keep their authored bytes, including the
        // template source and colon-bearing benign values.
        assert_eq!(
            redact_extra_inputs_token("payload_template:/tmp/t.json,stop:['</s>']"),
            "payload_template:/tmp/t.json,stop:['</s>']"
        );
        // A credential in any pair position redacts; idempotent.
        let once = redact_extra_inputs_token("keep:1,auth_token:SECRET-EXTRA");
        assert_eq!(once, "keep:1,auth_token:<redacted>");
        assert_eq!(redact_extra_inputs_token(&once), once);
    }

    #[test]
    fn extra_inputs_token_redacts_json_values_of_sensitive_keys_at_any_depth() {
        // A redacted object re-serializes compactly (order preserved).
        assert_eq!(
            redact_extra_inputs_token(r#"{"api_key": "SECRET-EXTRA", "keep": 1}"#),
            r#"{"api_key":"<redacted>","keep":1}"#
        );
        assert_eq!(
            redact_extra_inputs_token(r#"{"token":123,"nested":{"secret":"x"},"keep":[1,2]}"#),
            r#"{"token":"<redacted>","nested":{"secret":"<redacted>"},"keep":[1,2]}"#
        );
        // Benign objects pass through byte-for-byte.
        let benign = r#"{"stop": ["</s>", "it's done"], "ignore_eos": true}"#;
        assert_eq!(redact_extra_inputs_token(benign), benign);
        let once = redact_extra_inputs_token(r#"{"password":null}"#);
        assert_eq!(once, r#"{"password":"<redacted>"}"#);
        assert_eq!(redact_extra_inputs_token(&once), once);
    }

    #[test]
    fn extra_inputs_json_redacts_nested_and_non_scalar_credentials() {
        // A credential-named key redacts at any depth and any value
        // type — a nested provider object and an array-valued key alike.
        assert_eq!(
            redact_extra_inputs_token(r#"{"provider": {"api_key": "sk-NESTED-1"}, "keep": 1}"#),
            r#"{"provider":{"api_key":"<redacted>"},"keep":1}"#
        );
        assert_eq!(
            redact_extra_inputs_token(r#"{"api_key": ["sk-NESTED-2", "other"]}"#),
            r#"{"api_key":"<redacted>"}"#
        );
        // Legal JSON whose strings carry `": "`-shaped content does not
        // bypass the redactor (a regex scanner would false-match).
        for token in [
            r#"{"stop": ["</s>", ":"], "api_key": "sk-BYPASS-1"}"#,
            "{\"stop\": [\"\\n\\n\", \" : \"], \"client_secret\": \"sk-BYPASS-2\"}",
        ] {
            let redacted = redact_extra_inputs_token(token);
            assert!(!redacted.contains("sk-BYPASS"), "leaked: {redacted}");
            assert!(redacted.contains("<redacted>"), "{redacted}");
        }
        // Fail closed: a `{`-prefixed token that is not a strict JSON object
        // is replaced wholesale rather than trusted to a textual scan.
        assert_eq!(redact_extra_inputs_token("{bad json"), "<redacted>");
        // A benign valid object stays an object (byte-preserved).
        assert!(redact_extra_inputs_token(r#"{"a": 1}"#).starts_with('{'));
        // A valid JSON non-object still fails closed: the CLI's own parser
        // accepts objects only, so one can never be dispatched.
        assert_eq!(redact_extra_inputs_token(r#"{"unused"}"#), "<redacted>");
    }

    #[test]
    fn duplicate_json_keys_compare_decoded_names_and_fail_closed() {
        for value in [
            concat!(r#"{"name":1,"n"#, r"\", r#"u0061me":2}"#),
            r#"{"nested":{"name":1,"name":2}}"#,
            r#"{"a":[1,{"b":null}],"a":2}"#,
            r#"[true,{"x":"y","x":-1.5e3}]"#,
            "{malformed",
            r#"{"a":1} trailing"#,
        ] {
            assert!(json_has_duplicate_keys(value), "normalization required");
        }
        for value in [
            r#"{"name":1,"other":2}"#,
            r#"[{"name":1},{"name":2}]"#,
            r#"{"a":{"a":{"a":[]}},"b":"a"}"#,
        ] {
            assert!(!json_has_duplicate_keys(value), "distinct object keys");
        }
    }

    #[test]
    fn extra_inputs_json_duplicate_keys_never_print_an_earlier_credential() {
        // serde_json keeps only the last value of a duplicate key, so
        // an earlier duplicate's credential is never dispatched — but
        // returning the original text would PRINT it. Duplicate-key tokens
        // re-serialize from the walked value instead.
        for token in [
            r#"{"provider":{"api_key":"sk-DUP-1"},"provider":{"region":"us"}}"#,
            r#"{"meta":{"session_token":"sk-DUP-2"},"meta":{"tier":"gold"}}"#,
            r#"{"image_url":"https://b/x?X-Amz-Signature=sk-DUP-3","image_url":"https://b/y"}"#,
        ] {
            let redacted = redact_extra_inputs_token(token);
            for secret in ["sk-DUP-1", "sk-DUP-2", "sk-DUP-3"] {
                assert!(!redacted.contains(secret), "leaked {secret}: {redacted}");
            }
            assert!(!redacted.contains("sk-DUP"), "leaked: {redacted}");
        }
        // The walked (last-value) content is what prints, credential-free.
        assert_eq!(
            redact_extra_inputs_token(
                r#"{"provider":{"api_key":"sk-DUP-1"},"provider":{"region":"us"}}"#
            ),
            r#"{"provider":{"region":"us"}}"#
        );
        // Duplicates of a benign key also re-serialize (pathological but
        // consistent): no original-text return when keys repeat.
        let benign_dup = redact_extra_inputs_token(r#"{"a": 1, "a": 2}"#);
        assert_eq!(benign_dup, r#"{"a":2}"#);
        // Idempotent on the re-serialized form.
        let once = redact_extra_inputs_token(
            r#"{"provider":{"api_key":"sk-DUP-1"},"provider":{"region":"us"}}"#,
        );
        assert_eq!(redact_extra_inputs_token(&once), once);
    }

    #[test]
    fn extra_input_keys_match_underscore_spellings() {
        // Request-body keys use underscores where headers use hyphens.
        for key in ["access_key", "private_key", "sas_key", "aws_access_key"] {
            assert!(is_sensitive_extra_input_key(key), "{key} must match");
        }
        assert_eq!(
            redact_extra_inputs_token("access_key:SECRET-EXTRA"),
            "access_key:<redacted>"
        );
    }

    #[test]
    fn cli_extra_inputs_redacts_window_and_inline_forms() {
        let command = concat!(
            "aiperf profile --extra-inputs 'api_key:SECRET-EXTRA' ",
            "--extra-inputs ignore_eos:true 'auth_token:SECRET-EXTRA' ",
            "--extra-inputs='client_secret:SECRET-EXTRA' ",
            "--extra-inputs '{\"token\": \"SECRET-EXTRA\", \"keep\": 1}' ",
            "--model 'mock' --concurrency 2"
        );
        let redacted = redact_cli_extra_inputs(command);
        assert!(!redacted.contains("SECRET-EXTRA"), "{redacted}");
        for expected in [
            "--extra-inputs 'api_key:<redacted>'",
            "--extra-inputs ignore_eos:true 'auth_token:<redacted>'",
            "--extra-inputs='client_secret:<redacted>'",
            // Redacted JSON re-serializes compactly (order preserved).
            "--extra-inputs '{\"token\":\"<redacted>\",\"keep\":1}'",
            "--model 'mock' --concurrency 2",
        ] {
            assert!(redacted.contains(expected), "lost {expected}: {redacted}");
        }
        assert_eq!(redact_cli_extra_inputs(&redacted), redacted);
    }

    #[test]
    fn extra_inputs_token_redacts_credentialed_urls_under_benign_keys() {
        // A benign key does not make a credentialed URL value safe: the
        // redact_url pass catches userinfo and signed-query credentials that
        // the key matcher alone would pass through.
        for (token, secret) in [
            (
                "image_url:https://user:planted-userinfo@bucket.test/x",
                "planted-userinfo",
            ),
            (
                "image_url:https://bucket.test/x?X-Amz-Signature=planted-sig",
                "planted-sig",
            ),
            (
                "reference:127.0.0.1:9000/p?token=planted-query",
                "planted-query",
            ),
        ] {
            let redacted = redact_extra_inputs_token(token);
            assert!(!redacted.contains(secret), "leaked {secret}: {redacted}");
        }
        assert_eq!(
            redact_extra_inputs_token(
                "image_url:https://bucket.test/x?X-Amz-Signature=planted-sig"
            ),
            "image_url:https://bucket.test/x?X-Amz-Signature=<redacted>"
        );
        // JSON-form URL values redact the same way, inside their quotes.
        let json = redact_extra_inputs_token(
            r#"{"image_url": "https://bucket.test/x?sig=planted-sig", "keep": 1}"#,
        );
        assert!(!json.contains("planted-sig"), "{json}");
        assert!(json.contains(r#""keep":1"#), "{json}");
        // Benign tokens still pass through byte-for-byte (idempotent).
        for benign in [
            "ignore_eos:true,min_tokens:<redacted>",
            "stop:['</s>'],payload_template:/tmp/t.json",
            r#"{"stop": ["</s>", "it's done"], "n": 1}"#,
        ] {
            assert_eq!(redact_extra_inputs_token(benign), benign);
        }
    }

    #[test]
    fn cli_extra_inputs_window_closes_at_the_next_flag() {
        let command =
            "aiperf profile --extra-inputs api_key:SECRET-EXTRA --model 'mock' token:SECRET-EXTRA";
        let redacted = redact_cli_extra_inputs(command);
        assert_eq!(
            redacted,
            "aiperf profile --extra-inputs api_key:<redacted> --model 'mock' token:SECRET-EXTRA"
        );
        // No flag anywhere: every remaining value token redacts.
        let redacted = redact_cli_extra_inputs("--extra-inputs a:1 password:SECRET-EXTRA");
        assert_eq!(redacted, "--extra-inputs a:1 password:<redacted>");
        // A command without the flag is unchanged.
        let plain = "aiperf profile --model 'mock' --url 'http://host/v1?keep=1'";
        assert_eq!(redact_cli_extra_inputs(plain), plain);
    }

    #[test]
    fn cli_diagnostic_leaves_header_naming_prose_intact() {
        // The CLI boundary must not rewrite operator-facing prose that
        // merely names a header. The oracle's own refusals read exactly like this.
        for prose in [
            "Cannot combine AUTHORIZATION header with AUTH argument or credentials encoded in URL",
            "--api-key cannot form a valid Authorization header",
            "OPENAI_API_KEY cannot form a valid Authorization header",
        ] {
            assert_eq!(
                redact_cli_diagnostic(prose),
                prose,
                "the boundary rewrote a prose diagnostic"
            );
            // The stored/structured call sites keep the oracle's separator-free
            // grammar, which is precisely why the boundary needs its own prefix.
            assert_ne!(
                redact_diagnostic(prose),
                prose,
                "the separator-free grammar was expected to rewrite this: {prose}"
            );
        }
    }

    #[test]
    fn cli_diagnostic_still_redacts_assignments_and_url_userinfo() {
        assert_eq!(
            redact_cli_diagnostic("Authorization: Bearer sk-secret"),
            "Authorization: <redacted>"
        );
        assert_eq!(
            redact_cli_diagnostic("api_key=sk-secret"),
            "api_key=<redacted>"
        );
        let url = redact_cli_diagnostic("bad url http://user:pa55word@host/v1");
        assert!(!url.contains("pa55word"), "{url}");
        assert!(url.contains("http://<redacted>@host/v1"), "{url}");
    }

    #[test]
    fn cli_diagnostic_redacts_space_separated_credential_forms() {
        // The CLI boundary redacts the `:`/`=` forms and the space-separated
        // option and header forms alike, matching `redact_diagnostic`
        // and `redact_cli_command`.
        assert_eq!(
            redact_cli_diagnostic("aiperf profile --api-key sk-planted-secret"),
            "aiperf profile --api-key <redacted>"
        );
        assert_eq!(
            redact_cli_diagnostic("aiperf profile --api-key sk-planted-secret --model m"),
            "aiperf profile --api-key <redacted> --model m"
        );
        assert_eq!(
            redact_cli_diagnostic("Authorization Bearer sk-planted-secret"),
            "Authorization Bearer <redacted>"
        );
        assert_eq!(
            redact_cli_diagnostic("Proxy-Authorization Basic sk-planted-secret"),
            "Proxy-Authorization Basic <redacted>"
        );
        // Operator-facing prose that merely names the flag or header is still
        // byte-for-byte intact.
        for prose in [
            "--api-key cannot form a valid Authorization header",
            "Cannot combine AUTHORIZATION header with AUTH argument or credentials encoded in URL",
            "OPENAI_API_KEY cannot form a valid Authorization header",
        ] {
            assert_eq!(redact_cli_diagnostic(prose), prose, "{prose}");
        }
        assert_eq!(
            redact_cli_diagnostic(redact_cli_diagnostic("--api-key sk-planted-secret")),
            "--api-key <redacted>"
        );
    }

    /// The CLI prefix carries its own copy of the escaped-classified branch, so
    /// it needs its own proof: the diagnostic tests only cover
    /// `DIAGNOSTIC_REDACTORS`, which does not include `redact_cli_diagnostic`.
    #[test]
    fn cli_diagnostic_redacts_escaped_classified_header_names() {
        for (value, canary) in [
            (r#"{\"X-Tenant-Credential\": \"Z49CLI01\"}"#, "Z49CLI01"),
            (r#"{\"X-Acme-Auth\": \"Z49CLI02\"}"#, "Z49CLI02"),
            (r#"{\"XAcmeAuth\": \"Z49CLI03\"}"#, "Z49CLI03"),
        ] {
            let redacted = redact_cli_diagnostic(value);
            assert!(!redacted.contains(canary), "{value}: {redacted}");
            assert_eq!(redact_cli_diagnostic(&redacted), redacted, "{value}");
        }
        let benign = r#"{\"keep\": \"yes\"}"#;
        assert_eq!(redact_cli_diagnostic(benign), benign);
    }

    /// A CRLF-terminated value is still a complete value. Before the CR was
    /// trimmed, the trailing run failed both completeness tests and the match
    /// was returned unchanged — the credential survived.
    #[test]
    fn cli_diagnostic_redacts_cr_terminated_flag_values() {
        assert_eq!(
            redact_cli_diagnostic("--api-key sk-planted-secret\r\n"),
            "--api-key <redacted>\r\n"
        );
        assert_eq!(
            redact_cli_diagnostic("--api-key sk-planted-secret\r"),
            "--api-key <redacted>\r"
        );
        // A CR-bearing continuation is still a continuation, not a new token.
        assert_eq!(
            redact_cli_diagnostic("--api-key sk-planted-secret\r\n--model m"),
            "--api-key <redacted>\r\n--model m"
        );
    }

    /// Both CLI boundaries must frame an already-public marker identically, so
    /// re-redacting text produced by `redact_cli_command` cannot change it.
    #[test]
    fn cli_diagnostic_preserves_public_marker_quoting() {
        for command in [
            "--api-key '<redacted>'",
            "--api-key \"<redacted>\"",
            "--api-key <redacted>",
        ] {
            assert_eq!(redact_cli_diagnostic(command), command, "{command}");
            assert_eq!(
                redact_cli_command(redact_cli_diagnostic(command)),
                command,
                "{command}"
            );
        }
    }

    /// A legal HTTP field name needs no hyphen. The vendor-prefixed bare
    /// spelling (`XAcmeAuth`) is the same deployment-credential class the
    /// hyphenated classifier layer covers, and must not survive.
    #[test]
    fn diagnostic_redacts_bare_vendor_prefixed_header_names() {
        for name in ["XAcmeAuth", "xacmeauth", "XTenantCredential", "XSessionId"] {
            assert!(
                is_sensitive_header_name(name),
                "classifier must call {name} sensitive"
            );
            for value in [
                format!("{name}: Z49CANARYBARE01"),
                format!("{name}=Z49CANARYBARE01"),
                format!("\"{name}\": \"Z49CANARYBARE01\""),
                format!("{name}: Z49CANARYBARE01; keep=yes"),
            ] {
                for redact in DIAGNOSTIC_REDACTORS {
                    let redacted = redact(&value);
                    assert!(!redacted.contains("Z49CANARYBARE01"), "{value}: {redacted}");
                    assert!(redacted.contains("keep") || !value.contains("keep"));
                    assert_eq!(redact(&redacted), redacted, "{value}");
                }
            }
        }
        // Prose that merely names the header, with no separator, stays intact.
        for prose in [
            "the XAcmeAuth header is required",
            "someXAcmeAuth: Z49CANARYBARE02",
        ] {
            assert_eq!(redact_diagnostic(prose), prose, "{prose}");
        }
        // A classified name derived from a whole-header field keeps that
        // field's value grammar: `Bearer <token>` is one value, so the bare
        // classified match must not redact only the scheme keyword.
        for (value, canary) in [
            (
                "XAcmeAuthorization: Bearer Z49CANARYBARE03",
                "Z49CANARYBARE03",
            ),
            ("x_authorization: Bearer Z49CANARYBARE04", "Z49CANARYBARE04"),
            ("x_cookie: sid=Z49CANARYBARE05", "Z49CANARYBARE05"),
        ] {
            for redact in DIAGNOSTIC_REDACTORS {
                let redacted = redact(value);
                assert!(!redacted.contains(canary), "{value}: {redacted}");
                assert_eq!(redact(&redacted), redacted, "{value}");
            }
        }
    }

    /// The bare-name layer stops at the vendor prefix on purpose: ordinary body
    /// parameters and metrics a provider error body echoes are not headers, and
    /// the classifier's substring layer would otherwise rewrite them.
    #[test]
    fn diagnostic_leaves_non_header_body_parameters_intact() {
        for value in [
            "promptTokens=42",
            "completionTokens=42",
            "maxOutputTokens=1024",
            "sessionId=Z49BENIGN01",
            "min_tokens=42",
            "client_secret_count=42",
        ] {
            assert_eq!(redact_diagnostic(value), value, "{value}");
            assert_eq!(redact_error_detail(value), value, "{value}");
            assert_eq!(redact_cli_diagnostic(value), value, "{value}");
        }
    }

    /// Residual boundary: a bare single-label relative token with a query is
    /// not treated as a URL by the strict projection, so an innocently named
    /// parameter survives. The credential risk is covered independently of URL
    /// shape by the assignment pass, which redacts a sensitive parameter name
    /// on any token — including this one.
    #[test]
    fn bare_single_label_token_query_redacts_sensitive_parameters_only() {
        // Sensitive names redact regardless of the token's URL shape.
        for (value, expected) in [
            ("v1?api_key=Z49CANARYQ1", "v1?api_key=<redacted>"),
            ("v1?token=Z49CANARYQ2", "v1?token=<redacted>"),
            ("v1?access_token=Z49CANARYQ3", "v1?access_token=<redacted>"),
        ] {
            for redact in DIAGNOSTIC_REDACTORS {
                assert_eq!(redact(value), expected, "{value}");
            }
        }
        // A real path is URL-shaped, so the strict projection strips its query.
        assert_eq!(
            redact_error_detail("/v1?opaque=Z49CANARYQ4"),
            "/v1?<redacted>"
        );
        // A bare single-label token is indistinguishable from prose punctuation
        // and is deliberately left alone (see `query_follows_url_shaped_token`).
        for value in [
            "v1?opaque=Z49CANARYQ5",
            "localhost?q=Z49CANARYQ6",
            "host?opaque=Z49CANARYQ7",
            "failed?code=500",
        ] {
            assert_eq!(redact_error_detail(value), value, "{value}");
            assert_eq!(redact_diagnostic(value), value, "{value}");
        }
    }

    /// Residual boundary: the CLI prose boundary redacts `--flag VALUE` only
    /// when the value ends the text or precedes another option. The artifact
    /// redactors cover the positional case, so the gap is confined to rendered
    /// error prose — which is exactly why the rule cannot be widened without
    /// eating the sentence after a flag name.
    #[test]
    fn cli_diagnostic_flag_value_followed_by_positional_is_a_documented_boundary() {
        let command = "aiperf profile --api-key Z49CANARYF1 model";
        // The artifact redactors redact the value.
        for redact in DIAGNOSTIC_REDACTORS {
            assert_eq!(redact(command), "aiperf profile --api-key <redacted> model");
        }
        // The CLI prose boundary does not: `model` could be the next word of a
        // sentence naming the flag. Pinned so a future widening is deliberate.
        assert_eq!(redact_cli_diagnostic(command), command);
        // The supported forms still redact at this boundary.
        for (value, expected) in [
            (
                "aiperf profile --api-key Z49CANARYF2",
                "aiperf profile --api-key <redacted>",
            ),
            (
                "aiperf profile --api-key Z49CANARYF3 --model m",
                "aiperf profile --api-key <redacted> --model m",
            ),
        ] {
            assert_eq!(redact_cli_diagnostic(value), expected, "{value}");
        }
        // And prose that names the flag is still byte-for-byte intact.
        let prose = "--api-key cannot form a valid Authorization header";
        assert_eq!(redact_cli_diagnostic(prose), prose);
    }

    /// Standalone schemes use their own span matcher, not the named-field
    /// resolver; ordinary Basic-auth prose remains useful to the operator.
    #[test]
    fn cli_diagnostic_scheme_words_preserve_noncredential_prose() {
        for prose in [
            "Basic authentication required",
            "digest abc",
            r#"{"error":"Basic authentication required"}"#,
        ] {
            assert_eq!(redact_cli_diagnostic(prose), prose, "{prose}");
        }
        // The scheme keyword is consumed with the header; only the credential
        // after it is replaced.
        assert_eq!(
            redact_cli_diagnostic("Authorization Bearer sk-planted-secret"),
            "Authorization Bearer <redacted>"
        );
        assert_eq!(
            redact_cli_diagnostic("Proxy-Authorization Basic sk-planted-secret"),
            "Proxy-Authorization Basic <redacted>"
        );
        // Prose that names the header has no scheme keyword, so the
        // branch cannot match and the refusal survives byte-for-byte.
        let refusal =
            "Cannot combine AUTHORIZATION header with AUTH argument or credentials encoded in URL";
        assert_eq!(redact_cli_diagnostic(refusal), refusal);
    }

    #[test]
    fn standalone_auth_credentials_never_survive_diagnostics() {
        for (value, secret) in [
            (
                "Rejected credential: Bearer bare-token-369",
                "bare-token-369",
            ),
            ("Rejected credential: Basic dXNlcjpwYXNz", "dXNlcjpwYXNz"),
            ("basic dTpwYQ", "dTpwYQ"),
            (r#"{"detail":"bEaReR json-token-369"}"#, "json-token-369"),
            ("bearer x", "x"),
        ] {
            for redact in DIAGNOSTIC_REDACTORS {
                let redacted = redact(value);
                assert!(!redacted.contains(secret), "{value}: {redacted}");
                assert!(redacted.contains("<redacted>"), "{redacted}");
                assert_eq!(redact(&redacted), redacted);
            }
            let redacted = redact_cli_diagnostic(value);
            assert!(!redacted.contains(secret), "{value}: {redacted}");
            assert!(redacted.contains("<redacted>"));
        }
    }

    /// A double-serialized (escaped) header-shaped name must redact like the
    /// unescaped spelling: the escaped quotes block the unescaped alternative,
    /// so without a dedicated branch `{\"X-Tenant-Credential\": \"secret\"}`
    /// keeps its value while `{\"api_key\": \"secret\"}` redacts.
    #[test]
    fn diagnostic_redacts_escaped_classified_header_names() {
        for (value, canary) in [
            (r#"{\"X-Tenant-Credential\": \"Z49ESC01\"}"#, "Z49ESC01"),
            (r#"{\"X-Acme-Auth\": \"Z49ESC02\"}"#, "Z49ESC02"),
            (r#"{\"XAcmeAuth\": \"Z49ESC03\"}"#, "Z49ESC03"),
        ] {
            for redact in DIAGNOSTIC_REDACTORS {
                let redacted = redact(value);
                assert!(!redacted.contains(canary), "{value}: {redacted}");
                assert_eq!(redact(&redacted), redacted, "{value}");
            }
        }
        // A benign escaped name still passes through.
        let benign = r#"{\"keep\": \"yes\"}"#;
        assert_eq!(redact_diagnostic(benign), benign);
        assert_eq!(redact_error_detail(benign), benign);
    }

    /// Accepted trade: a field-shaped token that starts a new physical line
    /// ends the value, so a credential that legitimately spans lines loses only
    /// its first line. Pinned so the trade is visible rather than discovered.
    #[test]
    fn diagnostic_multi_line_field_shaped_continuation_is_a_documented_trade() {
        for redact in DIAGNOSTIC_REDACTORS {
            assert_eq!(
                redact("token: abc\ndef: ghi\njkl"),
                "token: <redacted>\ndef: ghi\njkl"
            );
            // A continuation line that is not field-shaped is still consumed.
            assert_eq!(
                redact("api_key: first\nsecond-line-tail"),
                "api_key: <redacted>\n<redacted>"
            );
        }
    }

    /// Accepted fail-safe over-redaction: the classifier's substring layer
    /// redacts a benign hyphenated field whose name carries a credential
    /// fragment. Pinned so the cost is visible and is not mistaken for a leak.
    #[test]
    fn diagnostic_over_redacts_benign_hyphenated_credential_fragment_names() {
        for value in ["X-Max-Tokens: 100", "max-tokens: 100"] {
            let expected = format!("{}: <redacted>", value.split(':').next().unwrap_or(value));
            assert_eq!(redact_diagnostic(value), expected, "{value}");
        }
    }
}
