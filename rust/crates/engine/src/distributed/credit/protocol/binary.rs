// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Version 12 credit frames: explicit tags, fixed-width LE scalars, bounded strings.
//!
//! Header: `ACRD`, u16 version, u8 direction (1 command, 2 event), u32 group,
//! u64 sequence, u8 variant. Strings/vectors have u32 byte/item counts; booleans
//! and optional values have strict 0/1 tags. No serde layout is part of this wire.

use super::scalar::{Reader, Writer, invalid};
use super::*;
use aiperf_workloads::routing::events::CreditReturnKind;

type Result<T> = std::result::Result<T, CreditProtocolError>;
pub(super) const MAGIC: &[u8; 4] = b"ACRD";
pub(super) const COMMAND: u8 = 1;
pub(super) const EVENT: u8 = 2;
pub(super) const COMMAND_BATCH: u8 = 3;
pub(super) const EVENT_BATCH: u8 = 4;
pub(super) const FRAME_HEADER_BYTES: usize = 20;
pub(super) const BATCH_HEADER_BYTES: usize = 11;

pub(super) fn prefix(out: &mut Writer, version: u16, kind: u8) -> Result<()> {
    out.raw(MAGIC)?;
    out.u16(version)?;
    out.u8(kind)
}

pub(super) fn read_prefix(input: &mut Reader<'_>) -> Result<u8> {
    if input.raw(4)? != MAGIC {
        return Err(invalid("invalid credit magic"));
    }
    let declared = input.u16()?;
    if declared != CREDIT_PROTOCOL_VERSION {
        return Err(CreditProtocolError::Version { declared });
    }
    input.u8()
}

pub(super) fn bounded(bytes: &[u8]) -> Result<()> {
    if bytes.len() > MAX_CREDIT_FRAME_BYTES {
        return Err(CreditProtocolError::Oversized { bytes: bytes.len() });
    }
    Ok(())
}

fn header(out: &mut Writer, version: u16, kind: u8, group: u32, sequence: u64) -> Result<()> {
    prefix(out, version, kind)?;
    out.u32(group)?;
    out.u64(sequence)
}

fn write_marker(
    out: &mut Writer,
    marker: Option<&aiperf_core::model::exchange::cache_bust::CacheBustMarker>,
) -> Result<()> {
    use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
    out.optional(marker, |out, marker| {
        out.u8(match marker.target {
            CacheBustTarget::None => 0,
            CacheBustTarget::SystemPrefix => 1,
            CacheBustTarget::SystemSuffix => 2,
            CacheBustTarget::FirstTurnPrefix => 3,
            CacheBustTarget::FirstTurnSuffix => 4,
            CacheBustTarget::WarmupIsolationSystem => 5,
            CacheBustTarget::WarmupIsolationFirstTurn => 6,
        })?;
        out.string(&marker.text)
    })
}

fn read_marker(
    input: &mut Reader<'_>,
) -> Result<Option<aiperf_core::model::exchange::cache_bust::CacheBustMarker>> {
    use aiperf_core::model::exchange::cache_bust::CacheBustMarker;
    use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
    input.optional(|input| {
        let target = match input.u8()? {
            0 => CacheBustTarget::None,
            1 => CacheBustTarget::SystemPrefix,
            2 => CacheBustTarget::SystemSuffix,
            3 => CacheBustTarget::FirstTurnPrefix,
            4 => CacheBustTarget::FirstTurnSuffix,
            5 => CacheBustTarget::WarmupIsolationSystem,
            6 => CacheBustTarget::WarmupIsolationFirstTurn,
            _ => return Err(invalid("unknown cache-bust target tag")),
        };
        Ok(CacheBustMarker {
            target,
            text: input.string()?.into(),
        })
    })
}

fn write_dispatch(out: &mut Writer, dispatch: &CreditDispatch) -> Result<()> {
    out.u32(dispatch.execution_phase)?;
    out.boolean(dispatch.profiling)?;
    out.u64(dispatch.credit.0)?;
    out.string(dispatch.x_correlation_id.as_str())?;
    out.optional(dispatch.parent_correlation_id.as_ref(), |out, value| {
        out.string(value.as_str())
    })?;
    out.u64(dispatch.conversation_index)?;
    out.u32(dispatch.turn_index)?;
    out.boolean(dispatch.is_final_turn)?;
    out.boolean(dispatch.has_forks)?;
    out.u64(dispatch.dispatch_ordinal)?;
    out.u64(dispatch.phase_credit_index)?;
    out.u64(dispatch.dispatched_at.0)?;
    out.optional(dispatch.dispatched_utc_ns, Writer::i64)?;
    write_marker(out, dispatch.cache_bust.as_ref())?;
    out.optional(dispatch.agentic.as_deref(), write_agentic)?;
    // Version 11: the graph loop lane instance a whole-trace credit names.
    out.optional(dispatch.graph_loop.as_ref(), write_graph_loop)
}

/// One graph loop lane instance: lane, kind tag (0 primer, 1 replay with its
/// advances and optional continued primer ordinal), then the loop digest.
fn write_graph_loop(
    out: &mut Writer,
    instance: &aiperf_workloads::scheduling::credit_work::graph_loop::GraphLoopInstance,
) -> Result<()> {
    use aiperf_workloads::scheduling::credit_work::graph_loop::GraphLoopInstanceKind;
    out.u32(instance.lane)?;
    match instance.kind {
        GraphLoopInstanceKind::Primer => out.u8(0)?,
        GraphLoopInstanceKind::Replay {
            advances,
            continues_primer,
        } => {
            out.u8(1)?;
            out.u64(advances)?;
            out.optional(continues_primer, Writer::u64)?;
        }
    }
    out.raw(&instance.loop_digest)
}

/// Strictly decode one graph loop lane instance and enforce its static bounds.
fn read_graph_loop(
    input: &mut Reader<'_>,
) -> Result<aiperf_workloads::scheduling::credit_work::graph_loop::GraphLoopInstance> {
    use aiperf_workloads::scheduling::credit_work::graph_loop::{
        GraphLoopInstance, GraphLoopInstanceKind,
    };
    let lane = input.u32()?;
    let kind = match input.u8()? {
        0 => GraphLoopInstanceKind::Primer,
        1 => GraphLoopInstanceKind::Replay {
            advances: input.u64()?,
            continues_primer: input.optional(Reader::u64)?,
        },
        _ => return Err(invalid("unknown graph loop instance kind")),
    };
    let instance = GraphLoopInstance {
        lane,
        kind,
        loop_digest: input
            .raw(32)?
            .try_into()
            .map_err(|_| invalid("graph loop digest is not 32 bytes"))?,
    };
    instance
        .validate()
        .map_err(|_| invalid("graph loop instance violates its static bounds"))?;
    Ok(instance)
}

/// One agentic replay node, positional after the cache-bust marker.
fn write_agentic(
    out: &mut Writer,
    node: &aiperf_workloads::scheduling::credit_work::agentic::AgenticTurnIdentity,
) -> Result<()> {
    out.raw(node.request_uuid.as_bytes())?;
    out.string(&node.template_id)?;
    out.string(&node.session_id)?;
    out.string(&node.request_correlation_id)?;
    out.u32(node.turn_index)?;
    out.u32(node.num_turns)?;
    out.u64(node.max_output_tokens)?;
    out.u64(node.input_length)?;
    out.count(node.session_values.len())?;
    for (key, value) in &node.session_values {
        out.u32(*key)?;
        out.count(value.len())?;
        out.raw(value)?;
    }
    out.u32(node.agent_depth)?;
    out.boolean(node.is_spawn)?;
    out.optional(node.parent_correlation_id.as_deref(), Writer::string)?;
    out.optional(node.root_correlation_id.as_deref(), Writer::string)?;
    out.optional(node.cache_bust_marker.as_deref(), Writer::string)?;
    out.optional(node.cache_bust_target.as_deref(), Writer::string)?;
    out.u32(node.phase_index)?;
    out.raw(&node.body_digest)?;
    // Version 10: the controller driver's loop-slice marks and the build's
    // generation limit override (one token on a primer).
    out.boolean(node.outside_slice)?;
    out.optional(node.slice_lane, Writer::u32)?;
    out.optional(
        node.output_token_limit_override
            .map(std::num::NonZeroU32::get),
        Writer::u32,
    )
}

/// Strictly decode one agentic replay node and enforce its static bounds, so
/// a corrupted or hostile frame never reaches the worker's rebuild.
fn read_agentic(
    input: &mut Reader<'_>,
) -> Result<Box<aiperf_workloads::scheduling::credit_work::agentic::AgenticTurnIdentity>> {
    let request_uuid = uuid::Uuid::from_bytes(
        input
            .raw(16)?
            .try_into()
            .map_err(|_| invalid("agentic node request uuid is not 16 bytes"))?,
    );
    let template_id = input.string()?.to_owned();
    let session_id = input.string()?.to_owned();
    let request_correlation_id = input.string()?.to_owned();
    let turn_index = input.u32()?;
    let num_turns = input.u32()?;
    let max_output_tokens = input.u64()?;
    let input_length = input.u64()?;
    // Each value is at least its u32 key plus its u32 length prefix.
    let count = input.count(8)?;
    if count > aiperf_workloads::scheduling::credit_work::agentic::MAX_AGENTIC_SESSION_VALUES {
        return Err(invalid("agentic node carries too many session values"));
    }
    let mut session_values = Vec::with_capacity(count);
    for _ in 0..count {
        let key = input.u32()?;
        let len = input.count(1)?;
        session_values.push((key, input.raw(len)?.to_vec()));
    }
    let node = aiperf_workloads::scheduling::credit_work::agentic::AgenticTurnIdentity {
        request_uuid,
        template_id,
        session_id,
        request_correlation_id,
        turn_index,
        num_turns,
        max_output_tokens,
        input_length,
        session_values,
        agent_depth: input.u32()?,
        is_spawn: input.boolean()?,
        parent_correlation_id: input.optional(|input| Ok(input.string()?.to_owned()))?,
        root_correlation_id: input.optional(|input| Ok(input.string()?.to_owned()))?,
        cache_bust_marker: input.optional(|input| Ok(input.string()?.to_owned()))?,
        cache_bust_target: input.optional(|input| Ok(input.string()?.to_owned()))?,
        phase_index: input.u32()?,
        body_digest: input
            .raw(32)?
            .try_into()
            .map_err(|_| invalid("agentic node body digest is not 32 bytes"))?,
        outside_slice: input.boolean()?,
        slice_lane: input.optional(Reader::u32)?,
        output_token_limit_override: input
            .optional(Reader::u32)?
            .map(|limit| {
                std::num::NonZeroU32::new(limit)
                    .ok_or_else(|| invalid("agentic node generation limit override is zero"))
            })
            .transpose()?,
    };
    node.validate()
        .map_err(|_| invalid("agentic node identity violates its static bounds"))?;
    Ok(Box::new(node))
}

fn read_dispatch(input: &mut Reader<'_>) -> Result<CreditDispatch> {
    Ok(CreditDispatch {
        execution_phase: input.u32()?,
        profiling: input.boolean()?,
        credit: CreditId(input.u64()?),
        x_correlation_id: CorrelationId::from(input.string()?),
        parent_correlation_id: input.optional(|input| Ok(CorrelationId::from(input.string()?)))?,
        conversation_index: input.u64()?,
        turn_index: input.u32()?,
        is_final_turn: input.boolean()?,
        has_forks: input.boolean()?,
        dispatch_ordinal: input.u64()?,
        phase_credit_index: input.u64()?,
        dispatched_at: Tick(input.u64()?),
        dispatched_utc_ns: input.optional(Reader::i64)?,
        cache_bust: read_marker(input)?,
        agentic: input.optional(read_agentic)?,
        graph_loop: input.optional(read_graph_loop)?,
    })
}

fn write_command(out: &mut Writer, frame: &ControllerCreditFrame) -> Result<()> {
    header(
        out,
        frame.protocol_version,
        COMMAND,
        frame.worker_group_id,
        frame.sequence,
    )?;
    write_command_body(out, &frame.command)
}

/// The bytes after the frame header. Shared by the owning encoder and the
/// borrowed length probe so a measured length is the length that gets written.
fn write_command_body(out: &mut Writer, command: &ControllerCreditCommand) -> Result<()> {
    match command {
        ControllerCreditCommand::Credit(dispatch) => {
            out.u8(0)?;
            write_dispatch(out, dispatch)?;
        }
        ControllerCreditCommand::Cancel { credits, at } => {
            out.u8(1)?;
            out.u64(at.0)?;
            out.count(credits.len())?;
            for credit in credits {
                out.u64(credit.0)?;
            }
        }
        ControllerCreditCommand::Ping { at } => {
            out.u8(2)?;
            out.u64(at.0)?;
        }
        ControllerCreditCommand::PhaseComplete { phase } => {
            out.u8(3)?;
            out.u32(*phase)?;
        }
        ControllerCreditCommand::AdaptiveSustain { phase } => {
            out.u8(4)?;
            out.u32(*phase)?;
        }
        ControllerCreditCommand::Shutdown { reason } => {
            out.u8(5)?;
            out.u8(match reason {
                ShutdownReason::RunComplete => 0,
                ShutdownReason::Cancelled => 1,
                ShutdownReason::ControllerFailure => 2,
            })?;
        }
        ControllerCreditCommand::BeginGraphPhase { phase } => {
            out.u8(6)?;
            out.u32(*phase)?;
        }
        ControllerCreditCommand::FlushGraphWindow { phase } => {
            out.u8(7)?;
            out.u32(*phase)?;
        }
        ControllerCreditCommand::GraphPrefillTarget {
            phase,
            generation,
            limit,
        } => {
            out.u8(8)?;
            out.u32(*phase)?;
            out.u64(*generation)?;
            out.u32(*limit)?;
        }
        ControllerCreditCommand::Grant {
            lease,
            phase,
            expires_in_ns,
            concurrency_cap,
            prefill_budget,
            max_retained_bytes,
            records,
        } => {
            out.u8(9)?;
            out.u64(lease.epoch)?;
            out.u64(lease.ordinal)?;
            out.u32(*phase)?;
            out.optional(*expires_in_ns, Writer::u64)?;
            out.u32(*concurrency_cap)?;
            out.optional(*prefill_budget, Writer::u32)?;
            out.u64(*max_retained_bytes)?;
            out.count(records.len())?;
            for record in records {
                write_dispatch(out, record)?;
            }
        }
        ControllerCreditCommand::Revoke { lease, phase } => {
            out.u8(10)?;
            out.u64(lease.epoch)?;
            out.u64(lease.ordinal)?;
            out.u32(*phase)?;
        }
        ControllerCreditCommand::TimePong {
            sequence,
            sent_at_ns,
        } => {
            out.u8(11)?;
            out.u64(*sequence)?;
            out.i64(*sent_at_ns)?;
        }
        ControllerCreditCommand::FinishGraphLoop { phase } => {
            out.u8(12)?;
            out.u32(*phase)?;
        }
    }
    Ok(())
}

fn write_sample(out: &mut Writer, sample: &AdaptiveRequestSample) -> Result<()> {
    out.i64(sample.request_latency_ns)?;
    out.optional(sample.ttft_ns, Writer::i64)?;
    out.optional(sample.inter_token_latency_ns, Writer::f64)?;
    out.optional(sample.output_sequence_length, Writer::u32)
}

pub(super) fn sample_len(sample: &AdaptiveRequestSample) -> usize {
    11 + usize::from(sample.ttft_ns.is_some()) * 8
        + usize::from(sample.inter_token_latency_ns.is_some()) * 8
        + usize::from(sample.output_sequence_length.is_some()) * 4
}

fn write_event(out: &mut Writer, frame: &WorkerGroupCreditFrame) -> Result<()> {
    header(
        out,
        frame.protocol_version,
        EVENT,
        frame.worker_group_id,
        frame.sequence,
    )?;
    write_event_body(out, &frame.event)
}

/// The bytes after the frame header. Shared by the owning encoder and the
/// borrowed length probe so a measured length is the length that gets written.
fn write_event_body(out: &mut Writer, event: &WorkerGroupCreditEvent) -> Result<()> {
    let tag = match event {
        WorkerGroupCreditEvent::Connected { .. } => 0,
        WorkerGroupCreditEvent::Dispatchable { .. } => 1,
        WorkerGroupCreditEvent::Pong { .. } => 2,
        WorkerGroupCreditEvent::Heartbeat(_) => 3,
        WorkerGroupCreditEvent::FirstToken(_) => 4,
        WorkerGroupCreditEvent::Return(_) => 5,
        WorkerGroupCreditEvent::NoRequest(_) => 6,
        WorkerGroupCreditEvent::WorkerLost(_) => 7,
        WorkerGroupCreditEvent::AdaptiveWindow(_) => 8,
        WorkerGroupCreditEvent::GraphPhaseReady { .. } => 9,
        WorkerGroupCreditEvent::GraphWindowFlushed { .. } => 10,
        WorkerGroupCreditEvent::GraphPrefillApplied { .. } => 11,
        WorkerGroupCreditEvent::GraphWarmupCompleted { .. } => 12,
        WorkerGroupCreditEvent::RevokeAttestation { .. } => 13,
        WorkerGroupCreditEvent::TimePing { .. } => 14,
        WorkerGroupCreditEvent::NodeRefused { .. } => 15,
        WorkerGroupCreditEvent::GraphLoopSlicePassed { .. } => 16,
    };
    out.u8(tag)?;
    out.string(event.worker().as_str())?;
    match event {
        WorkerGroupCreditEvent::Connected {
            worker_slots, at, ..
        } => {
            out.u32(*worker_slots)?;
            out.u64(at.0)?;
        }
        WorkerGroupCreditEvent::Dispatchable {
            dispatchable, at, ..
        } => {
            out.boolean(*dispatchable)?;
            out.u64(at.0)?;
        }
        WorkerGroupCreditEvent::Pong { ping_at, at, .. } => {
            out.u64(ping_at.0)?;
            out.u64(at.0)?;
        }
        WorkerGroupCreditEvent::Heartbeat(event) | WorkerGroupCreditEvent::FirstToken(event) => {
            out.u64(event.credit.0)?;
            out.u64(event.at.0)?;
        }
        WorkerGroupCreditEvent::Return(event) => {
            out.u64(event.credit.0)?;
            out.u8(match event.kind {
                CreditReturnKind::Normal => 0,
                CreditReturnKind::Failed => 1,
                CreditReturnKind::Cancelled => 2,
                CreditReturnKind::Duplicate => 3,
                CreditReturnKind::WorkerLoss => 4,
            })?;
            out.u64(event.at.0)?;
            out.boolean(event.context_overflow)?;
            out.u8(match event.completion_error {
                aiperf_workloads::routing::events::CompletionEvidence::Unreported => 0,
                aiperf_workloads::routing::events::CompletionEvidence::Unknown => 1,
                aiperf_workloads::routing::events::CompletionEvidence::Absent => 2,
                aiperf_workloads::routing::events::CompletionEvidence::Present => 3,
            })?;
            out.boolean(event.end_conversation_on_truncation)?;
        }
        WorkerGroupCreditEvent::NoRequest(hint) => {
            out.u32(hint.phase)?;
            out.u32(hint.slot)?;
            out.u64(hint.event.at.0)?;
        }
        WorkerGroupCreditEvent::WorkerLost(event) => out.u64(event.at.0)?,
        WorkerGroupCreditEvent::AdaptiveWindow(report) => {
            out.u32(report.phase)?;
            out.u32(report.errors)?;
            out.u32(report.cancelled)?;
            out.i64(report.start_ns)?;
            out.i64(report.end_ns)?;
            out.count(report.successful_requests.len())?;
            for sample in &report.successful_requests {
                write_sample(out, sample)?;
            }
        }
        WorkerGroupCreditEvent::GraphPhaseReady { phase, at, .. }
        | WorkerGroupCreditEvent::GraphWindowFlushed { phase, at, .. } => {
            out.u32(*phase)?;
            out.u64(at.0)?;
        }
        WorkerGroupCreditEvent::GraphPrefillApplied {
            phase,
            generation,
            limit,
            at,
            ..
        } => {
            out.u32(*phase)?;
            out.u64(*generation)?;
            out.u32(*limit)?;
            out.u64(at.0)?;
        }
        WorkerGroupCreditEvent::GraphWarmupCompleted {
            phase,
            successful,
            at,
            ..
        } => {
            out.u32(*phase)?;
            out.boolean(*successful)?;
            out.u64(at.0)?;
        }
        WorkerGroupCreditEvent::RevokeAttestation {
            lease,
            phase,
            undrawn,
            at,
            ..
        } => {
            out.u64(lease.epoch)?;
            out.u64(lease.ordinal)?;
            out.u32(*phase)?;
            out.count(undrawn.len())?;
            for credit in undrawn {
                out.u64(credit.0)?;
            }
            out.u64(at.0)?;
        }
        WorkerGroupCreditEvent::TimePing {
            sequence,
            sent_at_ns,
            ..
        } => {
            out.u64(*sequence)?;
            out.i64(*sent_at_ns)?;
        }
        WorkerGroupCreditEvent::NodeRefused {
            credit, reason, at, ..
        } => {
            out.u64(credit.0)?;
            out.string(reason)?;
            out.u64(at.0)?;
        }
        WorkerGroupCreditEvent::GraphLoopSlicePassed {
            phase, lane, at, ..
        } => {
            out.u32(*phase)?;
            out.u32(*lane)?;
            out.u64(at.0)?;
        }
    }
    Ok(())
}

pub(super) fn command_len(frame: &ControllerCreditFrame) -> Result<usize> {
    let mut out = Writer::counting();
    write_command(&mut out, frame)?;
    Ok(out.len())
}

/// Encoded length of one command frame addressed to `worker_group_id`, without
/// owning the command. The header's version and sequence are fixed-width, so
/// any values measure the same length as the frame that will carry it. Lets a
/// byte-budget check measure a borrowed command instead of cloning it.
pub(super) fn command_len_for(
    worker_group_id: u32,
    command: &ControllerCreditCommand,
) -> Result<usize> {
    let mut out = Writer::counting();
    header(
        &mut out,
        CREDIT_PROTOCOL_VERSION,
        COMMAND,
        worker_group_id,
        0,
    )?;
    write_command_body(&mut out, command)?;
    Ok(out.len())
}

pub(super) fn event_len(frame: &WorkerGroupCreditFrame) -> Result<usize> {
    let mut out = Writer::counting();
    write_event(&mut out, frame)?;
    Ok(out.len())
}

/// Encoded length of one event frame reported by `worker_group_id`, without
/// owning the event. See [`command_len_for`].
pub(super) fn event_len_for(worker_group_id: u32, event: &WorkerGroupCreditEvent) -> Result<usize> {
    let mut out = Writer::counting();
    header(&mut out, CREDIT_PROTOCOL_VERSION, EVENT, worker_group_id, 0)?;
    write_event_body(&mut out, event)?;
    Ok(out.len())
}

fn allocate(len: usize) -> Result<Writer> {
    if len > MAX_CREDIT_FRAME_BYTES {
        return Err(CreditProtocolError::Oversized { bytes: len });
    }
    Ok(Writer::allocating(len))
}

pub(super) fn encode_controller(frame: &ControllerCreditFrame) -> Result<Vec<u8>> {
    let mut out = allocate(command_len(frame)?)?;
    write_command(&mut out, frame)?;
    Ok(out.finish())
}

pub(super) fn encode_worker(frame: &WorkerGroupCreditFrame) -> Result<Vec<u8>> {
    let mut out = allocate(event_len(frame)?)?;
    write_event(&mut out, frame)?;
    Ok(out.finish())
}

pub(super) fn decode_controller(bytes: &[u8]) -> Result<ControllerCreditFrame> {
    bounded(bytes)?;
    let mut input = Reader::new(bytes);
    if read_prefix(&mut input)? != COMMAND {
        return Err(invalid("not a controller credit frame"));
    }
    let group = input.u32()?;
    let sequence = input.u64()?;
    let command = match input.u8()? {
        0 => ControllerCreditCommand::Credit(Box::new(read_dispatch(&mut input)?)),
        1 => {
            let at = Tick(input.u64()?);
            let count = input.count(8)?;
            let mut credits = Vec::with_capacity(count);
            for _ in 0..count {
                credits.push(CreditId(input.u64()?));
            }
            ControllerCreditCommand::Cancel { credits, at }
        }
        2 => ControllerCreditCommand::Ping {
            at: Tick(input.u64()?),
        },
        3 => ControllerCreditCommand::PhaseComplete {
            phase: input.u32()?,
        },
        4 => ControllerCreditCommand::AdaptiveSustain {
            phase: input.u32()?,
        },
        5 => ControllerCreditCommand::Shutdown {
            reason: match input.u8()? {
                0 => ShutdownReason::RunComplete,
                1 => ShutdownReason::Cancelled,
                2 => ShutdownReason::ControllerFailure,
                _ => return Err(invalid("unknown shutdown reason")),
            },
        },
        6 => ControllerCreditCommand::BeginGraphPhase {
            phase: input.u32()?,
        },
        7 => ControllerCreditCommand::FlushGraphWindow {
            phase: input.u32()?,
        },
        8 => ControllerCreditCommand::GraphPrefillTarget {
            phase: input.u32()?,
            generation: input.u64()?,
            limit: input.u32()?,
        },
        9 => {
            let lease = LeaseId {
                epoch: input.u64()?,
                member: group,
                ordinal: input.u64()?,
            };
            let phase = input.u32()?;
            let expires_in_ns = input.optional(Reader::u64)?;
            let concurrency_cap = input.u32()?;
            let prefill_budget = input.optional(Reader::u32)?;
            let max_retained_bytes = input.u64()?;
            // Smallest dispatch: fixed fields, an empty correlation string,
            // absent parent and extension tags. Execution phase and profiling
            // are mandatory; no ancillary policy values are carried.
            // Reject impossible counts before allocation.
            let count = input.count(60)?;
            let mut records = Vec::with_capacity(count);
            for _ in 0..count {
                records.push(read_dispatch(&mut input)?);
            }
            ControllerCreditCommand::Grant {
                lease,
                phase,
                expires_in_ns,
                concurrency_cap,
                prefill_budget,
                max_retained_bytes,
                records,
            }
        }
        10 => ControllerCreditCommand::Revoke {
            lease: LeaseId {
                epoch: input.u64()?,
                member: group,
                ordinal: input.u64()?,
            },
            phase: input.u32()?,
        },
        11 => ControllerCreditCommand::TimePong {
            sequence: input.u64()?,
            sent_at_ns: input.i64()?,
        },
        12 => ControllerCreditCommand::FinishGraphLoop {
            phase: input.u32()?,
        },
        _ => return Err(invalid("unknown controller credit tag")),
    };
    input.finish()?;
    let frame = ControllerCreditFrame::new(group, sequence, command);
    frame.validate()?;
    Ok(frame)
}

fn read_sample(input: &mut Reader<'_>) -> Result<AdaptiveRequestSample> {
    Ok(AdaptiveRequestSample {
        request_latency_ns: input.i64()?,
        ttft_ns: input.optional(Reader::i64)?,
        inter_token_latency_ns: input.optional(Reader::f64)?,
        output_sequence_length: input.optional(Reader::u32)?,
    })
}

pub(super) fn decode_worker(bytes: &[u8]) -> Result<WorkerGroupCreditFrame> {
    bounded(bytes)?;
    let mut input = Reader::new(bytes);
    if read_prefix(&mut input)? != EVENT {
        return Err(invalid("not a worker credit frame"));
    }
    let group = input.u32()?;
    let sequence = input.u64()?;
    let tag = input.u8()?;
    // Refuse unknown tags before consuming a potentially allocation-bearing identity.
    if tag > 16 {
        return Err(invalid("unknown worker credit tag"));
    }
    let worker = WorkerId::from(input.string()?);
    let event = match tag {
        0 => WorkerGroupCreditEvent::Connected {
            worker,
            worker_slots: input.u32()?,
            at: Tick(input.u64()?),
        },
        1 => WorkerGroupCreditEvent::Dispatchable {
            worker,
            dispatchable: input.boolean()?,
            at: Tick(input.u64()?),
        },
        2 => WorkerGroupCreditEvent::Pong {
            worker,
            ping_at: Tick(input.u64()?),
            at: Tick(input.u64()?),
        },
        3 | 4 => {
            let event = CreditHeartbeatEvent {
                worker,
                credit: CreditId(input.u64()?),
                at: Tick(input.u64()?),
            };
            if tag == 3 {
                WorkerGroupCreditEvent::Heartbeat(event)
            } else {
                WorkerGroupCreditEvent::FirstToken(event)
            }
        }
        5 => WorkerGroupCreditEvent::Return(CreditReturnEvent {
            worker,
            credit: CreditId(input.u64()?),
            kind: match input.u8()? {
                0 => CreditReturnKind::Normal,
                1 => CreditReturnKind::Failed,
                2 => CreditReturnKind::Cancelled,
                3 => CreditReturnKind::Duplicate,
                4 => CreditReturnKind::WorkerLoss,
                _ => return Err(invalid("unknown credit return kind")),
            },
            at: Tick(input.u64()?),
            context_overflow: input.boolean()?,
            completion_error: match input.u8()? {
                0 => aiperf_workloads::routing::events::CompletionEvidence::Unreported,
                1 => aiperf_workloads::routing::events::CompletionEvidence::Unknown,
                2 => aiperf_workloads::routing::events::CompletionEvidence::Absent,
                3 => aiperf_workloads::routing::events::CompletionEvidence::Present,
                _ => return Err(invalid("unknown credit return completion evidence")),
            },
            end_conversation_on_truncation: input.boolean()?,
        }),
        6 => WorkerGroupCreditEvent::NoRequest(SlotNoRequestEvent {
            phase: input.u32()?,
            slot: input.u32()?,
            event: NoRequestEvent {
                worker,
                at: Tick(input.u64()?),
            },
        }),
        7 => WorkerGroupCreditEvent::WorkerLost(WorkerLossEvent {
            worker,
            at: Tick(input.u64()?),
        }),
        8 => {
            let phase = input.u32()?;
            let errors = input.u32()?;
            let cancelled = input.u32()?;
            let start_ns = input.i64()?;
            let end_ns = input.i64()?;
            let count = input.count(11)?;
            if count > MAX_ADAPTIVE_WINDOW_SAMPLES {
                return Err(CreditProtocolError::AdaptiveWindow(
                    "sample count exceeds per-report limit".into(),
                ));
            }
            let mut successful_requests = Vec::with_capacity(count);
            for _ in 0..count {
                successful_requests.push(read_sample(&mut input)?);
            }
            WorkerGroupCreditEvent::AdaptiveWindow(Box::new(AdaptiveWindowReport {
                worker,
                phase,
                successful_requests,
                errors,
                cancelled,
                start_ns,
                end_ns,
            }))
        }
        9 => WorkerGroupCreditEvent::GraphPhaseReady {
            worker,
            phase: input.u32()?,
            at: Tick(input.u64()?),
        },
        10 => WorkerGroupCreditEvent::GraphWindowFlushed {
            worker,
            phase: input.u32()?,
            at: Tick(input.u64()?),
        },
        11 => WorkerGroupCreditEvent::GraphPrefillApplied {
            worker,
            phase: input.u32()?,
            generation: input.u64()?,
            limit: input.u32()?,
            at: Tick(input.u64()?),
        },
        12 => WorkerGroupCreditEvent::GraphWarmupCompleted {
            worker,
            phase: input.u32()?,
            successful: input.boolean()?,
            at: Tick(input.u64()?),
        },
        13 => {
            let lease = LeaseId {
                epoch: input.u64()?,
                member: group,
                ordinal: input.u64()?,
            };
            let phase = input.u32()?;
            let count = input.count(8)?;
            let mut undrawn = Vec::with_capacity(count);
            for _ in 0..count {
                undrawn.push(CreditId(input.u64()?));
            }
            WorkerGroupCreditEvent::RevokeAttestation {
                worker,
                lease,
                phase,
                undrawn,
                at: Tick(input.u64()?),
            }
        }
        14 => WorkerGroupCreditEvent::TimePing {
            worker,
            sequence: input.u64()?,
            sent_at_ns: input.i64()?,
        },
        15 => {
            let credit = CreditId(input.u64()?);
            let reason = input.string()?;
            if reason.len()
                > aiperf_workloads::scheduling::credit_work::agentic::MAX_NODE_REFUSAL_REASON_BYTES
            {
                return Err(invalid("agentic node refusal reason exceeds its bound"));
            }
            WorkerGroupCreditEvent::NodeRefused {
                worker,
                credit,
                reason: reason.to_owned(),
                at: Tick(input.u64()?),
            }
        }
        16 => WorkerGroupCreditEvent::GraphLoopSlicePassed {
            worker,
            phase: input.u32()?,
            lane: input.u32()?,
            at: Tick(input.u64()?),
        },
        other => return Err(invalid(&format!("unknown worker credit event tag {other}"))),
    };
    input.finish()?;
    let frame = WorkerGroupCreditFrame::new(group, sequence, event);
    frame.validate()?;
    Ok(frame)
}
