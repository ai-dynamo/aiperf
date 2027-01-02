// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The redacted trajectory projection.
//!
//! Redaction parity with the Playback Bundle v1 exclusion list: every payload
//! reference becomes [`BlobRef::Elided`](aiperf_core::model::agent::trajectory::BlobRef::Elided)
//! keeping only its byte length, and
//! every user-derived label the trajectory carries — session identities, tool
//! names, and the task segment of a trial identity — is replaced by a
//! keyed pseudonym. Fixed enum labels, timings, call indices, token usage,
//! termination kinds, byte lengths, and content digests are kept: the
//! redacted form still answers "what happened, when, and how big" without
//! exposing what was said. Kept digests are integrity anchors over retained
//! content; the "never an unkeyed hash" rule governs labels — no unkeyed
//! digest ever stands in for a label.
//!
//! The pseudonym key comes from the run's own Protected key material (the
//! eval run's `plan.json` report hash key), so pseudonyms are stable within
//! one run and unforgeable off it. Each label kind is HMAC-domained, which
//! also serves as the sub-key separation for the shared run key. Without a
//! run key (a bare trial directory), the caller generates a per-invocation
//! ephemeral key: pseudonyms then hold within one render only.
//!
//! Provider- or harness-minted identifiers (`ToolCallId`, `parent_call`,
//! record UUIDs) may carry provider-authored text, so they are NOT content
//! free: they pseudonymize like any label. When no run key exists (a bare
//! trial directory), the caller supplies a per-invocation ephemeral key
//! ([`TrajectoryRedactor::ephemeral`]): joins survive within one render, no
//! raw provider text prints, and no unkeyed hash ever stands in for a label.
//! There is deliberately no raw-id keyless mode: the implicit-downgrade rule
//! forbids one.
//!
//! The same redactor backs `eval inspect --redact` at render time — one
//! policy, one owner.

use std::fmt::Write as _;

use aiperf_core::model::agent::trajectory::Blob;
use aiperf_core::model::agent::trajectory::TrajectoryEvent;
use aiperf_core::model::agent::trajectory::TrajectoryRecord;
use aiperf_core::model::exchange::wire::ToolCallId;
use hmac::{Hmac, Mac};
use sha2::Sha256;

/// One HMAC-SHA256 domain separator for each pseudonymized label kind, so a
/// value's pseudonym reveals nothing about its equality across kinds.
const DOMAIN_SESSION: &[u8] = b"aiperf.trajectory.redact.session";
const DOMAIN_TOOL: &[u8] = b"aiperf.trajectory.redact.tool";
const DOMAIN_TOOL_CALL: &[u8] = b"aiperf.trajectory.redact.tool-call";
const DOMAIN_TASK: &[u8] = b"aiperf.trajectory.redact.task";
const DOMAIN_BUDGET_CAUSE: &[u8] = b"aiperf.trajectory.redact.budget-cause";
const DOMAIN_BUDGET_UNIT: &[u8] = b"aiperf.trajectory.redact.budget-unit";

type HmacSha256 = Hmac<Sha256>;

/// The redacted projection policy. Cloning is cheap; the key never leaves
/// the redactor and never prints.
#[derive(Clone)]
pub struct TrajectoryRedactor {
    key: [u8; 32],
}

impl std::fmt::Debug for TrajectoryRedactor {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("TrajectoryRedactor")
            .field("keyed", &true)
            .finish_non_exhaustive()
    }
}

impl TrajectoryRedactor {
    /// A redactor keyed by the run's Protected key material; labels become
    /// stable keyed pseudonyms.
    pub fn keyed(key: [u8; 32]) -> Self {
        Self { key }
    }

    /// A redactor under a per-invocation ephemeral key the caller generated
    /// from OS entropy, for targets with no run key (a bare trial
    /// directory). Pseudonyms hold within one render only; nothing is ever
    /// omitted or printed raw.
    pub fn ephemeral(key: [u8; 32]) -> Self {
        Self { key }
    }

    /// The pseudonym for one user-derived label: a keyed HMAC-SHA256 digest
    /// (first 16 lowercase hex characters) under the label kind's domain.
    /// The key is always present — the run's key, or the caller's ephemeral
    /// one for a bare trial.
    #[expect(
        clippy::expect_used,
        reason = "invariant: HMAC accepts keys of any length, so new_from_slice cannot fail"
    )]
    fn pseudonym(&self, domain: &[u8], label: &str) -> String {
        let mut mac = HmacSha256::new_from_slice(&self.key).expect("HMAC key length is free");
        mac.update(domain);
        mac.update(&[0x00]);
        mac.update(label.as_bytes());
        let digest = mac.finalize().into_bytes();
        let mut hex = String::with_capacity(16);
        for byte in &digest[..8] {
            let _ = write!(&mut hex, "{byte:02x}");
        }
        format!("hmac-sha256:{hex}")
    }

    /// A provider-minted tool-call id under redaction: pseudonymized like
    /// any label (joins survive by stability within the key's scope). A
    /// pseudonym is 28 ASCII bytes, always within ToolCallId's 1..=256 bound.
    #[expect(
        clippy::expect_used,
        reason = "invariant: a pseudonym is 28 ASCII bytes, inside ToolCallId's 1..=256 bound"
    )]
    fn call_id(&self, id: &ToolCallId) -> ToolCallId {
        ToolCallId::new(self.pseudonym(DOMAIN_TOOL_CALL, id.as_str()))
            .expect("a pseudonym is a valid tool-call id")
    }

    /// The redacted form of a trial identity. The run writer's exact
    /// layout (`profile/task/rep-N/trial-M` with numeric N and M) keeps
    /// the shareable profile id and the structural segments; the task
    /// segment — a possibly private task id — becomes a pseudonym. Any other
    /// shape (a bare trial directory name, a non-standard tree) is treated
    /// as wholly user-derived and pseudonymizes whole.
    pub fn redact_identity(&self, identity: &str) -> String {
        let segments: Vec<&str> = identity.split('/').collect();
        let run_layout = segments.len() == 4
            && segments[2]
                .strip_prefix("rep-")
                .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
            && segments[3]
                .strip_prefix("trial-")
                .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()));
        if run_layout {
            let task = self.pseudonym(DOMAIN_TASK, segments[1]);
            return format!("{}/{task}/{}", segments[0], segments[2..4].join("/"));
        }
        self.pseudonym(DOMAIN_TASK, identity)
    }

    /// Redact one record in place: payloads become elided references with
    /// their lengths kept; user-derived labels become pseudonyms.
    pub fn redact_record(&self, record: &mut TrajectoryRecord) {
        for blob in record.blobs_mut() {
            let len = match blob.reference() {
                aiperf_core::model::agent::trajectory::BlobRef::Stored { len, .. }
                | aiperf_core::model::agent::trajectory::BlobRef::Elided { len } => len,
            };
            *blob = Blob::elided(len);
        }
        match &mut record.event {
            TrajectoryEvent::Started(started) => {
                started.session_id = self.pseudonym(DOMAIN_SESSION, &started.session_id);
                if let Some(parent) = &mut started.parent_call {
                    *parent = self.call_id(parent);
                }
            }
            TrajectoryEvent::ModelCallCompleted(completed) => {
                for call in &mut completed.tool_calls {
                    call.name = self.pseudonym(DOMAIN_TOOL, &call.name);
                    call.call_id = self.call_id(&call.call_id);
                }
            }
            TrajectoryEvent::FormatError(error) => {
                // The retained rejected assembly's declared calls carry the
                // same label classes as a completion's; pseudonymize them
                // identically or a redacted artifact leaks the raw tool names
                // and provider-minted call ids of exactly the failed calls.
                for call in &mut error.tool_calls {
                    call.name = self.pseudonym(DOMAIN_TOOL, &call.name);
                    call.call_id = self.call_id(&call.call_id);
                }
            }
            TrajectoryEvent::BudgetRefused(refused) => {
                refused.cause = self.pseudonym(DOMAIN_BUDGET_CAUSE, &refused.cause);
                refused.unit = self.pseudonym(DOMAIN_BUDGET_UNIT, &refused.unit);
            }
            TrajectoryEvent::ToolCallPlanned(planned) => {
                planned.tool = self.pseudonym(DOMAIN_TOOL, &planned.tool);
                planned.call_id = self.call_id(&planned.call_id);
            }
            TrajectoryEvent::ToolCallCompleted(completed) => {
                completed.call_id = self.call_id(&completed.call_id);
            }
            _ => {}
        }
    }

    /// The redacted projection of one record.
    pub fn redacted(&self, record: &TrajectoryRecord) -> TrajectoryRecord {
        let mut record = record.clone();
        self.redact_record(&mut record);
        record
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::model::agent::limits::AgentLimits;
    use aiperf_core::model::agent::limits::ChildLimits;
    use aiperf_core::model::agent::limits::TokenLimits;
    use aiperf_core::model::agent::trajectory::AgentDefinitionDigest;
    use aiperf_core::model::agent::trajectory::AgentPath;
    use aiperf_core::model::agent::trajectory::Blob;
    use aiperf_core::model::agent::trajectory::BlobRef;
    use aiperf_core::model::agent::trajectory::ModelCallIndex;
    use aiperf_core::model::agent::trajectory::ModelCallPlannedEvent;
    use aiperf_core::model::agent::trajectory::StartedEvent;
    use std::num::{NonZeroU8, NonZeroU32, NonZeroU64};

    /// The known-answer pin for the pseudonym construction: HMAC-SHA256 over
    /// `domain || 0x00 || label` under the run key, first 16 hex characters
    /// (constants computed with RFC 2104 reference tooling).
    #[test]
    fn pseudonyms_match_the_known_answers() {
        let redactor = TrajectoryRedactor::keyed([7u8; 32]);
        assert_eq!(
            redactor.pseudonym(DOMAIN_TOOL, "bash"),
            "hmac-sha256:f099f4d1ce1b0c68"
        );
        let session = TrajectoryRedactor::keyed([3u8; 32]);
        assert_eq!(
            session.pseudonym(DOMAIN_SESSION, "session-1"),
            "hmac-sha256:72de3c3e320a5933"
        );
        let task = TrajectoryRedactor::keyed([9u8; 32]);
        assert_eq!(
            task.pseudonym(DOMAIN_TASK, "my-task"),
            "hmac-sha256:7d8375064425e77b"
        );
    }

    fn test_limits() -> AgentLimits {
        AgentLimits {
            max_parallel_tool_calls: std::num::NonZeroU8::MIN,
            model_calls: NonZeroU32::new(4).expect("nonzero"),
            tool_calls: None,
            max_tool_calls_per_turn: Some(NonZeroU32::new(32).expect("nonzero")),
            command_timeout_ns: NonZeroU64::new(60_000_000_000).expect("nonzero"),
            tokens: TokenLimits {
                uncached_input: None,
                cached_input: None,
                output: None,
                total: None,
            },
            context_tokens: None,
            enable_summarize: false,
            proactive_summarization_threshold: None,
            wall_time_ns: None,
            working_time_ns: None,
            history_bytes: Some(NonZeroU32::new(8 * 1024 * 1024).expect("nonzero")),
            max_response_bytes: NonZeroU32::new(8 * 1024 * 1024).expect("nonzero"),
            consecutive_format_errors: Some(NonZeroU8::new(3).expect("nonzero")),
            children: ChildLimits {
                max_live: 0,
                max_total: 0,
                max_depth: 0,
            },
        }
    }

    fn started_record(session_id: &str) -> TrajectoryRecord {
        TrajectoryRecord {
            persistence: None,
            seq: 0,
            path: AgentPath::root(),
            at_ns: 1_000,
            event: TrajectoryEvent::Started(Box::new(StartedEvent {
                program: AgentDefinitionDigest::new("a".repeat(64)).expect("valid digest"),
                limits: test_limits(),
                parent_call: None,
                session_id: session_id.to_owned(),
            })),
        }
    }

    /// The retained rejected assembly's declared calls carry the same label
    /// classes as a completion's: a redacted format_error record must
    /// pseudonymize its tool names and call ids exactly as a
    /// model_call_completed does, while its payloads elide keeping lengths.
    #[test]
    fn a_format_error_records_declared_call_labels_pseudonymize() {
        use aiperf_core::model::agent::trajectory::FormatErrorEvent;
        use aiperf_core::model::agent::trajectory::FormatErrorKind;
        use aiperf_core::model::agent::trajectory::ToolCallHeader;
        use aiperf_core::model::agent::trajectory::Usage;
        let canary_name = "mystery-tool-never-render";
        let canary_id = "call_raw-never-render";
        let record = TrajectoryRecord {
            persistence: None,
            seq: 2,
            path: AgentPath::root(),
            at_ns: 3_000,
            event: TrajectoryEvent::FormatError(FormatErrorEvent {
                call: ModelCallIndex::new(0),
                kind: FormatErrorKind::NoToolCall,
                usage: Usage::default(),
                message: Some(Blob::stored(
                    0,
                    bytes::Bytes::from_static(b"{\"role\":\"assistant\"}"),
                )),
                tool_calls: vec![ToolCallHeader {
                    call_id: ToolCallId::new(canary_id).expect("id"),
                    name: canary_name.to_string(),
                    args: Blob::stored(1, bytes::Bytes::from_static(b"{\"q\":1}")),
                }],
                finish: None,
                record_uuid: None,
            }),
        };
        let redactor = TrajectoryRedactor::keyed([7u8; 32]);
        let redacted = redactor.redacted(&record);
        let TrajectoryEvent::FormatError(error) = &redacted.event else {
            panic!("format_error record");
        };
        let header = &error.tool_calls[0];
        assert!(
            header.name.starts_with("hmac-sha256:"),
            "the declared tool name pseudonymizes: {}",
            header.name
        );
        assert!(
            header.call_id.as_str().starts_with("hmac-sha256:"),
            "the declared call id pseudonymizes: {}",
            header.call_id.as_str()
        );
        assert_eq!(
            error.message.as_ref().expect("message").reference(),
            BlobRef::Elided { len: 20 },
            "the retained assembly elides keeping its length"
        );
        assert_eq!(
            header.args.reference(),
            BlobRef::Elided { len: 7 },
            "the declared call's argument payload elides keeping its length"
        );
        let serialized = serde_json::to_string(&redacted).expect("serialize");
        assert!(
            !serialized.contains(canary_name) && !serialized.contains(canary_id),
            "no raw label survives redaction: {serialized}"
        );
    }

    #[test]
    fn budget_refusal_labels_pseudonymize_without_changing_diagnostics() {
        use aiperf_core::model::agent::trajectory::BudgetRefusedEvent;

        let canary = "CANARY-private-budget-label";
        let record = TrajectoryRecord {
            persistence: None,
            seq: 1,
            path: AgentPath::root(),
            at_ns: 2_000,
            event: TrajectoryEvent::BudgetRefused(BudgetRefusedEvent {
                cause: canary.to_owned(),
                unit: canary.to_owned(),
                requested: 4_096,
                committed: 12_000,
                limit: Some(16_384),
                remaining: Some(4_384),
            }),
        };
        for redactor in [
            TrajectoryRedactor::keyed([7u8; 32]),
            TrajectoryRedactor::ephemeral([9u8; 32]),
        ] {
            let redacted = redactor.redacted(&record);
            let TrajectoryEvent::BudgetRefused(refused) = &redacted.event else {
                panic!("budget_refused record");
            };
            assert!(refused.cause.starts_with("hmac-sha256:"));
            assert!(refused.unit.starts_with("hmac-sha256:"));
            assert_ne!(refused.cause, refused.unit, "label domains are separated");
            assert_eq!(refused.requested, 4_096);
            assert_eq!(refused.committed, 12_000);
            assert_eq!(refused.limit, Some(16_384));
            assert_eq!(refused.remaining, Some(4_384));
            assert_eq!(redacted.seq, record.seq);
            assert_eq!(redacted.at_ns, record.at_ns);
            let serialized = serde_json::to_string(&redacted).expect("serialize");
            assert!(!serialized.contains(canary), "{serialized}");
            assert_eq!(
                serialized,
                serde_json::to_string(&redactor.redacted(&record)).expect("serialize"),
                "pseudonyms are stable within one key"
            );
        }
        let TrajectoryEvent::BudgetRefused(original) = &record.event else {
            panic!("original budget_refused record");
        };
        assert_eq!(original.cause, canary);
        assert_eq!(original.unit, canary);
    }

    #[test]
    fn payloads_elide_keeping_lengths_and_labels_pseudonymize() {
        let canary = "sk-canary-never-render";
        let mut record = started_record(canary);
        let planned = TrajectoryRecord {
            persistence: None,
            seq: 1,
            path: AgentPath::root(),
            at_ns: 2_000,
            event: TrajectoryEvent::ModelCallPlanned(ModelCallPlannedEvent {
                call: ModelCallIndex::new(0),
                appended: vec![Blob::stored(0, bytes::Bytes::from(canary.as_bytes()))],
                policy_records: Vec::new(),
                tools: None,
                sampling: Blob::stored(1, bytes::Bytes::from_static(b"{}")),
                max_output_tokens: Some(16),
            }),
        };
        let redactor = TrajectoryRedactor::keyed([7u8; 32]);
        redactor.redact_record(&mut record);
        let redacted = redactor.redacted(&planned);

        let TrajectoryEvent::Started(started) = &record.event else {
            panic!("started record");
        };
        assert_ne!(started.session_id, canary);
        assert!(started.session_id.starts_with("hmac-sha256:"));

        let TrajectoryEvent::ModelCallPlanned(planned) = &redacted.event else {
            panic!("planned record");
        };
        assert_eq!(
            planned.appended[0].reference(),
            BlobRef::Elided {
                len: canary.len() as u64
            }
        );
        assert!(planned.appended[0].payload().is_none());
        assert_eq!(planned.sampling.reference(), BlobRef::Elided { len: 2 });
        let serialized = serde_json::to_string(&redacted).expect("serialize");
        assert!(!serialized.contains(canary));
    }

    #[test]
    fn pseudonyms_are_consistent_domain_separated_and_keyless_omits() {
        let redactor = TrajectoryRedactor::keyed([3u8; 32]);
        let a = redactor.pseudonym(DOMAIN_TOOL, "bash");
        let b = redactor.pseudonym(DOMAIN_TOOL, "bash");
        let c = redactor.pseudonym(DOMAIN_SESSION, "bash");
        assert_eq!(a, b, "stable within one key and domain");
        assert_ne!(a, c, "domain-separated");
        let other_key = TrajectoryRedactor::keyed([4u8; 32]);
        assert_ne!(a, other_key.pseudonym(DOMAIN_TOOL, "bash"), "key-separated");
        let ephemeral = TrajectoryRedactor::ephemeral([9u8; 32]);
        let tag = ephemeral.pseudonym(DOMAIN_TOOL, "bash");
        assert!(tag.starts_with("hmac-sha256:"), "ephemeral pseudonymizes");
        assert_ne!(tag, a, "a different key is a different pseudonym");
    }

    #[test]
    fn keyed_redaction_pseudonymizes_call_ids_and_ephemeral_does_too() {
        let id = ToolCallId::new("call-1").expect("valid id");
        let keyed = TrajectoryRedactor::keyed([5u8; 32]);
        let pseudonym = keyed.call_id(&id);
        assert!(pseudonym.as_str().starts_with("hmac-sha256:"));
        assert_eq!(pseudonym, keyed.call_id(&id), "stable so joins survive");
        let ephemeral = TrajectoryRedactor::ephemeral([6u8; 32]);
        let tag = ephemeral.call_id(&id);
        assert!(tag.as_str().starts_with("hmac-sha256:"));
        assert_eq!(
            tag,
            ephemeral.call_id(&id),
            "joins survive within one render"
        );
        assert_ne!(tag, pseudonym, "a different key is a different pseudonym");
    }

    #[test]
    fn identity_redaction_keeps_only_the_exact_run_layout_structure() {
        let keyed = TrajectoryRedactor::keyed([9u8; 32]);
        let redacted = keyed.redact_identity("echo/my-task/rep-0/trial-0");
        assert_eq!(redacted, "echo/hmac-sha256:7d8375064425e77b/rep-0/trial-0");
        // A non-standard 4-segment tree (no rep-/trial- grammar)
        // pseudonymizes whole rather than leaking three raw segments.
        let nonstandard = keyed.redact_identity("PRIV-A/PRIV-B/PRIV-C/PRIV-D");
        assert_eq!(nonstandard.matches('/').count(), 0, "pseudonymized whole");
        assert!(!nonstandard.contains("PRIV"));
        // A bare directory name pseudonymizes whole too.
        assert!(!keyed.redact_identity("attempt").contains("attempt"));
    }

    #[test]
    fn debug_never_prints_the_key() {
        let redactor = TrajectoryRedactor::keyed([0xabu8; 32]);
        let debug = format!("{redactor:?}");
        assert!(!debug.contains("ab"), "no key material in Debug: {debug}");
        assert!(debug.contains("keyed: true"));
        assert!(debug.contains(".."), "non-exhaustive marker: {debug}");
    }
}
