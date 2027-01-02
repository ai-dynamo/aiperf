// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared fixtures for the agent crate's tests: a resolved spec, a map blob
//! resolver, one representative record per event variant, and a deterministic
//! PRNG. Imported by the consolidated integration suites, never a test target.

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::num::{NonZeroU8, NonZeroU32, NonZeroU64};
use std::sync::Arc;

use bytes::Bytes;
use uuid::Uuid;

use aiperf_core::model::agent::limits::AgentCounters;
use aiperf_core::model::agent::limits::AgentLimits;
use aiperf_core::model::agent::limits::AgentTimeLedger;
use aiperf_core::model::agent::limits::ChildLimits;
use aiperf_core::model::agent::limits::TokenLimits;
use aiperf_core::model::agent::spec::AgentPresetId;
use aiperf_core::model::agent::spec::AgentProgram;
use aiperf_core::model::agent::spec::AgentSpec;
use aiperf_core::model::agent::spec::ObservationFormat;
use aiperf_core::model::agent::spec::ObservationSpec;
use aiperf_core::model::agent::spec::PromptRef;
use aiperf_core::model::agent::spec::SamplingSpec;
use aiperf_core::model::agent::spec::ToolCatalog;
use aiperf_core::model::agent::spec::ToolConcurrency;
use aiperf_core::model::agent::spec::ToolLoopSpec;
use aiperf_core::model::agent::spec::ToolSpec;
use aiperf_core::model::agent::spec::TrajectoryMode;
use aiperf_core::model::agent::stop::AgentStopReason;
use aiperf_core::model::agent::stop::HarnessFaultCode;
use aiperf_core::model::agent::stop::ProviderFailureClass;
use aiperf_core::model::agent::tool::ToolTermination;
use aiperf_core::model::agent::trajectory::AgentDefinitionDigest;
use aiperf_core::model::agent::trajectory::AgentPath;
use aiperf_core::model::agent::trajectory::Blob;
use aiperf_core::model::agent::trajectory::BlobRef;
use aiperf_core::model::agent::trajectory::BudgetRefusedEvent;
use aiperf_core::model::agent::trajectory::ChildStartedEvent;
use aiperf_core::model::agent::trajectory::ChildStoppedEvent;
use aiperf_core::model::agent::trajectory::FormatErrorEvent;
use aiperf_core::model::agent::trajectory::FormatErrorKind;
use aiperf_core::model::agent::trajectory::ModelCallCompletedEvent;
use aiperf_core::model::agent::trajectory::ModelCallFailedEvent;
use aiperf_core::model::agent::trajectory::ModelCallFirstTokenEvent;
use aiperf_core::model::agent::trajectory::ModelCallIndex;
use aiperf_core::model::agent::trajectory::ModelCallPlannedEvent;
use aiperf_core::model::agent::trajectory::StartedEvent;
use aiperf_core::model::agent::trajectory::StoppedEvent;
use aiperf_core::model::agent::trajectory::ToolCallCompletedEvent;
use aiperf_core::model::agent::trajectory::ToolCallHeader;
use aiperf_core::model::agent::trajectory::ToolCallPlannedEvent;
use aiperf_core::model::agent::trajectory::TrajectoryEvent;
use aiperf_core::model::agent::trajectory::TrajectoryRecord;
use aiperf_core::model::agent::trajectory::Usage;
use aiperf_core::model::agent::trajectory::WaitKind;
use aiperf_core::model::agent::trajectory::WaitedEvent;
use aiperf_core::model::exchange::measure::FinishReason;
use aiperf_core::model::exchange::wire::ToolCallId;
use aiperf_workloads::agent::blobs::{BlobResolveError, BlobResolveErrorKind, BlobResolver};

/// A fixed 64-hex digest for fixtures.
pub const DIGEST_HEX: &str = "abababababababababababababababababababababababababababababababab";

/// Build the shared test spec: a tool loop with one exclusive (`bash`) and
/// one shared (`read`) tool.
pub fn build_spec() -> Arc<AgentSpec> {
    let catalog = ToolCatalog::new(vec![
        ToolSpec {
            name: "bash".to_string(),
            description: Some("run a command".to_string()),
            parameters: Bytes::from_static(br#"{"type":"object"}"#),
            concurrency: ToolConcurrency::Exclusive,
        },
        ToolSpec {
            name: "read".to_string(),
            description: None,
            parameters: Bytes::from_static(br#"{"type":"object"}"#),
            concurrency: ToolConcurrency::Shared,
        },
    ])
    .expect("fixture catalog has unique names");
    Arc::new(AgentSpec {
        program: AgentProgram::ToolLoop(ToolLoopSpec {
            preset: AgentPresetId::Echo,
            completion: aiperf_core::model::agent::spec::CompletionPolicy::SubmitTool,
            prompt: PromptRef {
                system: "system".to_string(),
                task: "task".to_string(),
            },
            tools: catalog,
            observation: ObservationSpec {
                max_bytes: 10_000,
                head_bytes: 5_000,
                tail_bytes: 5_000,
                format: ObservationFormat::Plain,
            },
            delegation: None,
        }),
        limits: AgentLimits {
            // The synthetic fixture exists to exercise Shared batching, so it
            // authors the ceiling rather than the serial default. No golden
            // uses it; the echo goldens keep the default.
            max_parallel_tool_calls: std::num::NonZeroU8::new(
                aiperf_core::model::agent::spec::MAX_PARALLEL_TOOL_CALLS as u8,
            )
            .expect("the ceiling is positive"),
            model_calls: NonZeroU32::new(250).expect("nonzero"),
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
            wall_time_ns: Some(NonZeroU64::new(1_800_000_000_000).expect("nonzero")),
            working_time_ns: None,
            history_bytes: Some(NonZeroU32::new(8 * 1024 * 1024).expect("nonzero")),
            max_response_bytes: NonZeroU32::new(8 * 1024 * 1024).expect("nonzero"),
            consecutive_format_errors: Some(NonZeroU8::new(3).expect("nonzero")),
            children: ChildLimits {
                max_live: 0,
                max_total: 0,
                max_depth: 0,
            },
        },
        sampling: SamplingSpec {
            temperature: Some(0.7),
            max_output_tokens: Some(4096),
        },
        model_retry: Default::default(),
        trajectory: TrajectoryMode::Full,
        definition_digest: AgentDefinitionDigest::new(DIGEST_HEX).expect("fixture digest"),
    })
}

/// A blob-store map resolver over dense per-trial sequence numbers.
#[derive(Debug, Default)]
pub struct MapResolver {
    /// Payload bytes by blob sequence number.
    pub payloads: BTreeMap<u32, Bytes>,
}

impl MapResolver {
    /// Store a payload under the next dense sequence number and return its
    /// in-memory blob.
    pub fn store(&mut self, payload: Bytes) -> Blob {
        let blob_seq = self.payloads.len() as u32;
        self.payloads.insert(blob_seq, payload.clone());
        Blob::stored(blob_seq, payload)
    }
}

impl BlobResolver for MapResolver {
    fn resolve(&self, reference: &BlobRef) -> Result<Bytes, BlobResolveError> {
        match reference {
            BlobRef::Stored { blob_seq, .. } => {
                self.payloads
                    .get(blob_seq)
                    .cloned()
                    .ok_or(BlobResolveError {
                        reference: *reference,
                        kind: BlobResolveErrorKind::NotFound,
                    })
            }
            BlobRef::Elided { .. } => Err(BlobResolveError {
                reference: *reference,
                kind: BlobResolveErrorKind::Elided,
            }),
        }
    }
}

/// A deterministic xorshift64* PRNG for trajectory generation.
pub struct Rng(u64);

impl Rng {
    /// Seed the generator.
    pub fn new(seed: u64) -> Self {
        Self(if seed == 0 { 1 } else { seed })
    }

    /// The next pseudo-random word.
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// A pseudo-random word below `bound`.
    pub fn below(&mut self, bound: u64) -> u64 {
        self.next_u64() % bound
    }
}

/// A deterministic fixture UUID (not random, so tests are reproducible).
pub fn fixture_uuid(n: u64) -> Uuid {
    Uuid::from_u64_pair(n, n.wrapping_mul(31))
}

/// One representative record per `TrajectoryEvent` variant, in a legal fold
/// order, with payloads stored in the resolver.
pub fn all_variant_records(resolver: &mut MapResolver) -> Vec<TrajectoryRecord> {
    let spec = build_spec();
    let mut records = Vec::new();
    let mut seq = 0u64;
    let mut at_ns = 1_000_000i64;
    macro_rules! push {
        ($event:expr $(,)?) => {
            records.push(TrajectoryRecord {
                persistence: None,
                seq,
                path: AgentPath::root(),
                at_ns,
                event: $event,
            });
            seq += 1;
            at_ns += 1_000;
        };
    }

    push!(TrajectoryEvent::Started(Box::new(StartedEvent {
        program: AgentDefinitionDigest::new(DIGEST_HEX).expect("fixture digest"),
        limits: spec.limits.clone(),
        parent_call: None,
        session_id: "session-1".to_string(),
    })),);
    push!(TrajectoryEvent::ModelCallPlanned(ModelCallPlannedEvent {
        call: ModelCallIndex::new(0),
        appended: vec![resolver.store(Bytes::from_static(b"{}"))],
        tools: Some(resolver.store(Bytes::from_static(b"[]"))),
        policy_records: Vec::new(),
        sampling: resolver.store(Bytes::from_static(b"{\"temperature\":0.7}")),
        max_output_tokens: Some(4096),
    }),);
    push!(TrajectoryEvent::ModelCallFirstToken(
        ModelCallFirstTokenEvent {
            call: ModelCallIndex::new(0),
        }
    ),);
    push!(TrajectoryEvent::ModelCallCompleted(
        ModelCallCompletedEvent {
            call: ModelCallIndex::new(0),
            message: resolver.store(Bytes::from_static(b"{\"role\":\"assistant\"}")),
            tool_calls: vec![ToolCallHeader {
                call_id: ToolCallId::new("call_1").expect("fixture id"),
                name: "read".to_string(),
                args: resolver.store(Bytes::from_static(b"{\"path\":\"/x\"}")),
            }],
            finish: FinishReason::ToolCalls,
            usage: Usage {
                prompt_tokens: 100,
                cached_prompt_tokens: 40,
                completion_tokens: 20,
            },
            record_uuid: fixture_uuid(1),
        }
    ),);
    push!(TrajectoryEvent::ToolCallPlanned(ToolCallPlannedEvent {
        call_id: ToolCallId::new("call_1").expect("fixture id"),
        tool: "read".to_string(),
        args: resolver.store(Bytes::from_static(b"{\"path\":\"/x\"}")),
    }),);
    push!(TrajectoryEvent::ToolCallCompleted(ToolCallCompletedEvent {
        call_id: ToolCallId::new("call_1").expect("fixture id"),
        termination: ToolTermination::Exited { code: 0 },
        output: resolver.store(Bytes::from_static(b"file contents")),
        raw_output_bytes: 13,
        duration_ns: 55_000,
    }),);
    // A failed call, then a format-error call, then a clean final call.
    push!(TrajectoryEvent::ModelCallPlanned(ModelCallPlannedEvent {
        call: ModelCallIndex::new(1),
        appended: Vec::new(),
        tools: None,
        policy_records: Vec::new(),
        sampling: resolver.store(Bytes::from_static(b"{\"temperature\":0.7}")),
        max_output_tokens: Some(4096),
    }),);
    push!(TrajectoryEvent::ModelCallFailed(ModelCallFailedEvent {
        call: ModelCallIndex::new(1),
        class: ProviderFailureClass::Unavailable,
    }),);
    push!(TrajectoryEvent::ModelCallPlanned(ModelCallPlannedEvent {
        call: ModelCallIndex::new(2),
        appended: Vec::new(),
        tools: None,
        policy_records: Vec::new(),
        sampling: resolver.store(Bytes::from_static(b"{\"temperature\":0.7}")),
        max_output_tokens: Some(4096),
    }),);
    push!(TrajectoryEvent::FormatError(FormatErrorEvent {
        call: ModelCallIndex::new(2),
        kind: FormatErrorKind::NoToolCall,
        usage: Usage::default(),
        // The retained rejected assembly: declared-but-invalid calls persist
        // with their raw argument bytes.
        message: Some(resolver.store(Bytes::from_static(
            b"{\"role\":\"assistant\",\"content\":\"no call\"}",
        ))),
        tool_calls: vec![ToolCallHeader {
            call_id: ToolCallId::new("call_bad").expect("fixture id"),
            name: "mystery".to_string(),
            args: resolver.store(Bytes::from_static(b"{\"q\":1}")),
        }],
        finish: Some(FinishReason::ToolCalls),
        record_uuid: Some(fixture_uuid(9)),
    }),);
    push!(TrajectoryEvent::Waited(WaitedEvent {
        kind: WaitKind::Queue,
        ns: 2_000,
    }),);
    // A proactive compaction between settled work: no call to settle; the
    // record carries the complete post-compaction history (the retained
    // system message plus the handoff), and the sub-call usage charges the
    // fold's counters.
    push!(TrajectoryEvent::ContextCompaction(
        aiperf_core::model::agent::trajectory::ContextCompactionEvent {
            call: None,
            trigger: aiperf_core::model::agent::trajectory::CompactionTrigger::ProactiveThreshold,
            tier: aiperf_core::model::agent::trajectory::CompactionTier::Summarized,
            retained: 1,
            dropped: 1,
            history: vec![
                resolver.store(Bytes::from_static(b"{\"role\":\"system\"}")),
                resolver.store(Bytes::from_static(
                    b"{\"role\":\"user\",\"content\":\"handoff\"}",
                )),
            ],
            policy_records: vec![],
            usage: Usage {
                prompt_tokens: 10,
                cached_prompt_tokens: 0,
                completion_tokens: 5,
            },
        }
    ),);
    push!(TrajectoryEvent::ModelCallPlanned(ModelCallPlannedEvent {
        call: ModelCallIndex::new(3),
        appended: Vec::new(),
        tools: None,
        policy_records: Vec::new(),
        sampling: resolver.store(Bytes::from_static(b"{\"temperature\":0.7}")),
        max_output_tokens: Some(4096),
    }),);
    push!(TrajectoryEvent::ModelCallCompleted(
        ModelCallCompletedEvent {
            call: ModelCallIndex::new(3),
            message: resolver.store(Bytes::from_static(b"{\"role\":\"assistant\"}")),
            tool_calls: Vec::new(),
            finish: FinishReason::Stop,
            usage: Usage {
                prompt_tokens: 200,
                cached_prompt_tokens: 0,
                completion_tokens: 5,
            },
            record_uuid: fixture_uuid(2),
        }
    ),);
    push!(TrajectoryEvent::ChildStarted(Box::new(ChildStartedEvent {
        child: AgentPath::root().child(0),
        program: AgentDefinitionDigest::new(DIGEST_HEX).expect("fixture digest"),
        limits: spec.limits.clone(),
    })),);
    push!(TrajectoryEvent::ChildStopped(ChildStoppedEvent {
        child: AgentPath::root().child(0),
        stop: AgentStopReason::Limit {
            limit: aiperf_core::model::agent::limits::AgentLimitKind::ModelCalls,
        },
        // The child's charges fold into the parent's counters (the stopped
        // record below carries the sum).
        counters: AgentCounters {
            model_calls: 2,
            tool_calls: 1,
            uncached_input_tokens: 30,
            cached_input_tokens: 0,
            output_tokens: 7,
            format_errors: 0,
        },
    }),);
    push!(TrajectoryEvent::BudgetRefused(BudgetRefusedEvent {
        cause: "reservation_exceeds_limit".to_string(),
        unit: "output_tokens".to_string(),
        requested: 4_096,
        committed: 12_000,
        limit: Some(16_384),
        remaining: Some(4_384),
    }),);
    push!(TrajectoryEvent::Stopped(Box::new(StoppedEvent {
        stop: AgentStopReason::HarnessFault {
            code: HarnessFaultCode::SettlementLost,
        },
        ledger: AgentTimeLedger {
            wall_time_ns: (at_ns - 1_000_000) as u64,
            queue_ns: 2_000,
            provision_ns: 0,
            backoff_ns: 0,
            sink_ns: 0,
        },
        counters: AgentCounters {
            model_calls: 6,
            tool_calls: 2,
            // The compaction's sub-call usage (10 prompt, 5 completion)
            // charges the fold exactly like a completion's.
            uncached_input_tokens: 300,
            cached_input_tokens: 40,
            output_tokens: 37,
            format_errors: 1,
        },
    })),);
    // The final push's increments are intentionally unused.
    let _ = (seq, at_ns);
    records
}
