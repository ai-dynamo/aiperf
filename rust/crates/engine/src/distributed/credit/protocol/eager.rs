// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Byte-budget splitting before sequence allocation, and bounded AM coalescing.
//!
//! Split semantic commands/events first, then assign one fresh contiguous
//! sequence to each resulting frame under the sender's submission lock. Batching
//! accepts already sequenced frames and never changes a sequence, target or tick.
//! It never waits for more input; callers supply only work already queued.
//!
//! Granted sends pack one message at a time under both the byte budget and the
//! grant's item cap (`BatchPacker`), retaining at most the batch under
//! construction — never the expanded split of the whole input.

use super::binary::{self, BATCH_HEADER_BYTES, FRAME_HEADER_BYTES};
use super::scalar::{Reader, Writer, invalid};
use super::*;
use std::borrow::Cow;

type Result<T> = std::result::Result<T, CreditProtocolError>;

/// Maximum complete eager message, with a 16 KiB margin below Velo v0.19's
/// `rendezvous/transparent.rs::DEFAULT_THRESHOLD` (256 KiB).
///
/// A transport configured with a smaller threshold must use a correspondingly
/// smaller budget. This is not a claim about unverified upstream configurations.
pub const CREDIT_EAGER_CEILING: usize = 240 * 1024;

/// Complete-message budget, including external headers, authentication and any
/// envelope byte expansion. The codec's own frame/batch prefixes are counted too.
///
/// The signed bridge nests two MessagePack byte arrays and can expand each raw
/// byte fourfold: use expansion 4 and reserve its actual worst-case envelope,
/// peer and signature overhead, then check the final sealed bytes. Token/MAC binary
/// envelopes ordinarily use expansion 1. A budget is not proof of those wrappers.
#[derive(Clone, Copy, Debug)]
pub struct EagerBudget {
    payload_limit: usize,
}

impl EagerBudget {
    /// Reserve framing/envelope bytes and optional MAC bytes under the standard
    /// eager ceiling. `body_expansion` is a nonzero worst-case multiplicative
    /// bound on how many envelope bytes each encoded credit byte becomes.
    pub fn new(framing_and_envelope: usize, mac: usize, body_expansion: usize) -> Result<Self> {
        Self::with_ceiling(
            CREDIT_EAGER_CEILING,
            framing_and_envelope,
            mac,
            body_expansion,
        )
    }

    /// Use an explicitly smaller complete-message ceiling, for a negotiated
    /// transport limit or a tightly bounded test. Never permits a larger ceiling.
    pub fn with_ceiling(
        ceiling: usize,
        framing_and_envelope: usize,
        mac: usize,
        body_expansion: usize,
    ) -> Result<Self> {
        if ceiling > CREDIT_EAGER_CEILING || body_expansion == 0 {
            return Err(CreditProtocolError::Encode(
                "invalid eager ceiling or expansion".into(),
            ));
        }
        let overhead = framing_and_envelope
            .checked_add(mac)
            .ok_or_else(|| CreditProtocolError::Encode("eager overhead overflow".into()))?;
        let available = ceiling
            .checked_sub(overhead)
            .ok_or_else(|| CreditProtocolError::Encode("eager overhead exceeds ceiling".into()))?;
        let payload_limit = available / body_expansion;
        if payload_limit < BATCH_HEADER_BYTES + 4 + FRAME_HEADER_BYTES {
            return Err(CreditProtocolError::Encode(
                "eager budget cannot fit a credit batch item".into(),
            ));
        }
        Ok(Self { payload_limit })
    }

    /// Maximum encoded payload bytes, before the external wrapper is applied.
    #[must_use]
    pub fn payload_limit(self) -> usize {
        self.payload_limit
    }

    fn require(self, len: usize) -> Result<()> {
        if len > self.payload_limit {
            Err(CreditProtocolError::Encode(format!(
                "credit requires {len} bytes, eager payload budget is {}",
                self.payload_limit
            )))
        } else {
            Ok(())
        }
    }

    fn item_limit(self) -> usize {
        self.payload_limit - BATCH_HEADER_BYTES - 4
    }
}

/// Lazily split commands in input order: Cancel ids chunk by exact byte
/// capacity, every other command is one whole piece. Each piece is validated
/// and byte-checked as it is produced; at most the current chunk is retained
/// beyond the caller's own input.
///
/// A non-cancellation command is yielded borrowed, as is an empty cancel-all,
/// so a caller that only needs to inspect or measure a piece pays no clone for
/// those. A non-empty `Cancel` is chunked by exact byte capacity and yielded
/// owned — even when it would fit whole — so the submission precheck and the
/// cursor each hold a copy of it.
pub(crate) fn split_commands<'a>(
    input: &'a [ControllerCreditCommand],
    budget: EagerBudget,
) -> impl Iterator<Item = Result<Cow<'a, ControllerCreditCommand>>> + 'a {
    input
        .iter()
        .flat_map(move |command| split_command_pieces(command, budget))
}

fn split_command_pieces<'a>(
    command: &'a ControllerCreditCommand,
    budget: EagerBudget,
) -> Box<dyn Iterator<Item = Result<Cow<'a, ControllerCreditCommand>>> + 'a> {
    if let ControllerCreditCommand::Cancel { credits, at } = command {
        let base = FRAME_HEADER_BYTES + 8 + 4;
        if let Err(error) = budget.require(BATCH_HEADER_BYTES + 4 + base) {
            return Box::new(std::iter::once(Err(error)));
        }
        if credits.is_empty() {
            return Box::new(std::iter::once(Ok(Cow::Borrowed(command))));
        }
        let count = (budget.item_limit() - base) / 8;
        if count == 0 {
            return Box::new(std::iter::once(Err(CreditProtocolError::Encode(
                "eager budget cannot fit one cancel id".into(),
            ))));
        }
        let at = *at;
        return Box::new(credits.chunks(count).map(move |chunk| {
            Ok(Cow::Owned(ControllerCreditCommand::Cancel {
                credits: chunk.to_vec(),
                at,
            }))
        }));
    }
    let member = match command {
        ControllerCreditCommand::Grant { lease, .. }
        | ControllerCreditCommand::Revoke { lease, .. } => lease.member,
        _ => 0,
    };
    // Validate and measure against the borrowed command: the frame that will
    // carry it is only built later, by the caller that needs an owned piece.
    let checked = command
        .validate_for(member)
        .and_then(|()| binary::command_len_for(member, command))
        .and_then(|len| budget.require(BATCH_HEADER_BYTES + 4 + len));
    match checked {
        Ok(()) => Box::new(std::iter::once(Ok(Cow::Borrowed(command)))),
        Err(error) => Box::new(std::iter::once(Err(error))),
    }
}

/// Split Cancel ids without changing their order or tick. Empty Cancel means
/// cancel-all and stays one frame; nonempty input never produces an empty chunk.
/// Every other command, including both correlation strings of Credit, must fit
/// as one item. No arbitrary string cap exists apart from the actual byte budget.
///
/// Returned commands fit in a batch, including its prefix and item length. Caller
/// allocates sequences only after this operation succeeds, before any submission.
pub fn split_controller_command(
    command: &ControllerCreditCommand,
    budget: EagerBudget,
) -> Result<Vec<ControllerCreditCommand>> {
    split_commands(std::slice::from_ref(command), budget)
        .map(|piece| piece.map(Cow::into_owned))
        .collect()
}

fn window_chunk(
    report: &AdaptiveWindowReport,
    samples: &[AdaptiveRequestSample],
    first: bool,
) -> WorkerGroupCreditEvent {
    WorkerGroupCreditEvent::AdaptiveWindow(Box::new(AdaptiveWindowReport {
        worker: report.worker.clone(),
        phase: report.phase,
        successful_requests: samples.to_vec(),
        errors: if first { report.errors } else { 0 },
        cancelled: if first { report.cancelled } else { 0 },
        start_ns: report.start_ns,
        end_ns: report.end_ns,
    }))
}

/// Lazily split events in input order: adaptive reports chunk by exact encoded
/// sample bytes (preserving every sample, optional value, phase and window
/// boundary; errors/cancelled ride the first chunk; an empty window stays one
/// frame), every other event is one whole piece. This does not move adaptive
/// reporting to another lane or acknowledge delivery.
pub(crate) fn split_events<'a>(
    input: &'a [WorkerGroupCreditEvent],
    budget: EagerBudget,
) -> impl Iterator<Item = Result<Cow<'a, WorkerGroupCreditEvent>>> + 'a {
    input
        .iter()
        .flat_map(move |event| split_event_pieces(event, budget))
}

fn split_event_pieces<'a>(
    event: &'a WorkerGroupCreditEvent,
    budget: EagerBudget,
) -> Box<dyn Iterator<Item = Result<Cow<'a, WorkerGroupCreditEvent>>> + 'a> {
    let WorkerGroupCreditEvent::AdaptiveWindow(report) = event else {
        let checked = binary::event_len_for(0, event)
            .and_then(|len| budget.require(BATCH_HEADER_BYTES + 4 + len));
        return match checked {
            Ok(()) => Box::new(std::iter::once(Ok(Cow::Borrowed(event)))),
            Err(error) => Box::new(std::iter::once(Err(error))),
        };
    };
    if let Err(error) = report.validate() {
        return Box::new(std::iter::once(Err(error)));
    }
    let empty = window_chunk(report, &[], true);
    let base = match binary::event_len(&WorkerGroupCreditFrame::new(0, 0, empty)) {
        Ok(base) => base,
        Err(error) => return Box::new(std::iter::once(Err(error))),
    };
    if let Err(error) = budget.require(BATCH_HEADER_BYTES + 4 + base) {
        return Box::new(std::iter::once(Err(error)));
    }
    if report.successful_requests.is_empty() {
        return Box::new(std::iter::once(Ok(Cow::Borrowed(event))));
    }
    let capacity = budget.item_limit() - base;
    // Every sample must fit one chunk; checking the whole report here keeps a
    // mid-report failure from ever following already-produced chunks.
    if report
        .successful_requests
        .iter()
        .any(|sample| binary::sample_len(sample) > capacity)
    {
        return Box::new(std::iter::once(Err(CreditProtocolError::Encode(
            "eager budget cannot fit one adaptive sample".into(),
        ))));
    }
    Box::new(
        WindowChunks {
            report,
            next: 0,
            capacity,
            first: true,
        }
        .map(|chunk| chunk.map(Cow::Owned)),
    )
}

/// One adaptive report's lazy chunk production: each pull walks the next
/// contiguous sample range that fits the byte capacity. Every sample fit
/// `capacity` when the iterator was built, so the walk always advances.
struct WindowChunks<'a> {
    report: &'a AdaptiveWindowReport,
    next: usize,
    capacity: usize,
    first: bool,
}

impl Iterator for WindowChunks<'_> {
    type Item = Result<WorkerGroupCreditEvent>;

    fn next(&mut self) -> Option<Self::Item> {
        let samples = &self.report.successful_requests;
        if self.next == samples.len() {
            return None;
        }
        let start = self.next;
        let mut bytes = 0;
        while self.next < samples.len() {
            let len = binary::sample_len(&samples[self.next]);
            if self.next > start && bytes + len > self.capacity {
                break;
            }
            bytes += len;
            self.next += 1;
        }
        let chunk = window_chunk(self.report, &samples[start..self.next], self.first);
        self.first = false;
        Some(Ok(chunk))
    }
}

/// Split adaptive reports by exact encoded sample bytes, preserving every sample,
/// optional value, phase and window boundary. Errors/cancelled appear only in the
/// first chunk. An empty window remains one frame. Other events must fit whole.
/// This does not move adaptive reporting to another lane or acknowledge delivery.
pub fn split_worker_group_event(
    event: &WorkerGroupCreditEvent,
    budget: EagerBudget,
) -> Result<Vec<WorkerGroupCreditEvent>> {
    split_events(std::slice::from_ref(event), budget)
        .map(|piece| piece.map(Cow::into_owned))
        .collect()
}

/// Incremental assembly of credit batches under both the complete-message byte
/// budget and an optional granted item cap. At most one batch — bounded by the
/// byte budget — is retained while packing; completed batches are handed out
/// one at a time, so the encoder never retains the expanded whole input.
///
/// The item cap counts LOGICAL authority items, not wire frames: a Grant
/// command's weight is its record count while every other frame weighs one —
/// the same unit the sender's window charges and the receiver's gate enforces.
/// The wire batch header still counts frames.
pub(crate) struct BatchPacker {
    budget: EagerBudget,
    kind: u8,
    max_items: usize,
    open: Vec<Vec<u8>>,
    open_len: usize,
    open_weight: usize,
}

impl BatchPacker {
    /// A command batch packer. `max_batch_items` is the member's granted
    /// per-message item cap; `None` asserts no grant and applies the byte
    /// budget alone.
    pub(crate) fn commands(budget: EagerBudget, max_batch_items: Option<u32>) -> Result<Self> {
        Self::new(binary::COMMAND_BATCH, budget, max_batch_items)
    }

    /// An event batch packer, under the same rules as [`Self::commands`].
    pub(crate) fn events(budget: EagerBudget, max_batch_items: Option<u32>) -> Result<Self> {
        Self::new(binary::EVENT_BATCH, budget, max_batch_items)
    }

    fn new(kind: u8, budget: EagerBudget, max_batch_items: Option<u32>) -> Result<Self> {
        let max_items = match max_batch_items {
            Some(0) => {
                return Err(CreditProtocolError::Encode(
                    "granted batch item cap is zero".into(),
                ));
            }
            Some(cap) => cap as usize,
            None => usize::MAX,
        };
        Ok(Self {
            budget,
            kind,
            max_items,
            open: Vec::new(),
            open_len: BATCH_HEADER_BYTES,
            open_weight: 0,
        })
    }

    /// Offer one encoded item with its logical authority weight, returning the
    /// completed batch (and its total weight) when this item opened a fresh
    /// one. Items are never dropped, merged, or reordered; a single item
    /// heavier than the granted cap can never fit and is refused before any
    /// sequence commits.
    pub(crate) fn push(&mut self, bytes: Vec<u8>, weight: u32) -> Result<Option<(Vec<u8>, u32)>> {
        self.budget.require(BATCH_HEADER_BYTES + 4 + bytes.len())?;
        let weight = weight as usize;
        if weight > self.max_items {
            return Err(CreditProtocolError::Encode(
                "a single credit item exceeds the granted batch item cap".into(),
            ));
        }
        if !self.open.is_empty()
            && (self.open_weight + weight > self.max_items
                || self.open_len + 4 + bytes.len() > self.budget.payload_limit())
        {
            let completed = self.seal()?;
            self.open_len += 4 + bytes.len();
            self.open_weight += weight;
            self.open.push(bytes);
            return Ok(Some(completed));
        }
        self.open_len += 4 + bytes.len();
        self.open_weight += weight;
        self.open.push(bytes);
        Ok(None)
    }

    /// Seal the batch under construction, if any items were offered, returning
    /// its bytes and total logical weight.
    pub(crate) fn finish(&mut self) -> Result<Option<(Vec<u8>, u32)>> {
        if self.open.is_empty() {
            return Ok(None);
        }
        self.seal().map(Some)
    }

    fn seal(&mut self) -> Result<(Vec<u8>, u32)> {
        let weight = u32::try_from(self.open_weight).map_err(|_| {
            CreditProtocolError::Encode("credit batch authority weight exceeds u32".into())
        })?;
        let mut out = Writer::allocating(self.open_len);
        binary::prefix(&mut out, CREDIT_PROTOCOL_VERSION, self.kind)?;
        out.count(self.open.len())?;
        for bytes in std::mem::take(&mut self.open) {
            out.count(bytes.len())?;
            out.raw(&bytes)?;
        }
        self.open_len = BATCH_HEADER_BYTES;
        self.open_weight = 0;
        Ok((out.finish(), weight))
    }
}

fn encode_batches<T>(
    frames: &[T],
    budget: EagerBudget,
    kind: u8,
    encode: impl Fn(&T) -> Result<Vec<u8>>,
    identity: impl Fn(&T) -> (u32, u64),
    weight: impl Fn(&T) -> u32,
) -> Result<Vec<Vec<u8>>> {
    // One pass with one open batch: target/sequence contiguity is validated as
    // items stream through and no second encoded copy of the input is retained.
    // An error returns without exposing any completed batch, so a later
    // malformed item cannot produce a partial send. All allocations stay bounded
    // per wire item; caller-owned input length is not a remote allocation request.
    let mut packer = BatchPacker::new(kind, budget, None)?;
    let mut batches = Vec::new();
    let mut previous: Option<(u32, u64)> = None;
    for frame in frames {
        let current = identity(frame);
        if let Some((group, sequence)) = previous
            && (group != current.0 || sequence.checked_add(1) != Some(current.1))
        {
            return Err(CreditProtocolError::Encode(
                "credit batch requires one group and contiguous sequences".into(),
            ));
        }
        previous = Some(current);
        if let Some((batch, _weight)) = packer.push(encode(frame)?, weight(frame))? {
            batches.push(batch);
        }
    }
    if let Some((batch, _)) = packer.finish()? {
        batches.push(batch);
    }
    Ok(batches)
}

/// Coalesce already split/sequenced commands into eager batches in input order.
/// Empty input yields no batch. Rejects mixed targets, sequence gaps/overflow,
/// malformed frames and any item unable to fit the complete-message budget.
pub fn encode_controller_batches(
    frames: &[ControllerCreditFrame],
    budget: EagerBudget,
) -> Result<Vec<Vec<u8>>> {
    encode_batches(
        frames,
        budget,
        binary::COMMAND_BATCH,
        ControllerCreditFrame::encode,
        |frame| (frame.worker_group_id, frame.sequence),
        |frame| u32::try_from(frame.command.authority_items()).unwrap_or(u32::MAX),
    )
}

/// Coalesce already split/sequenced events, without dropping or merging reports.
/// Uses the same strict target/sequence and complete-byte-budget rules as commands.
pub fn encode_worker_group_batches(
    frames: &[WorkerGroupCreditFrame],
    budget: EagerBudget,
) -> Result<Vec<Vec<u8>>> {
    encode_batches(
        frames,
        budget,
        binary::EVENT_BATCH,
        WorkerGroupCreditFrame::encode,
        |frame| (frame.worker_group_id, frame.sequence),
        // Events carry no authority records: one logical item per frame.
        |_| 1,
    )
}

fn decode_batch<T>(
    bytes: &[u8],
    kind: u8,
    decode: impl Fn(&[u8]) -> Result<T>,
    identity: impl Fn(&T) -> (u32, u64),
) -> Result<Vec<T>> {
    binary::bounded(bytes)?;
    let mut input = Reader::new(bytes);
    if binary::read_prefix(&mut input)? != kind {
        return Err(invalid("wrong credit batch direction"));
    }
    let count = input.count(4 + FRAME_HEADER_BYTES)?;
    if count == 0 {
        return Err(invalid("empty credit batch"));
    }
    let mut frames = Vec::with_capacity(count);
    let mut previous: Option<(u32, u64)> = None;
    for _ in 0..count {
        let len = input.count(1)?;
        let frame = decode(input.raw(len)?)?;
        let current = identity(&frame);
        if let Some((group, sequence)) = previous
            && (group != current.0 || sequence.checked_add(1) != Some(current.1))
        {
            return Err(invalid(
                "credit batch requires one group and contiguous sequences",
            ));
        }
        previous = Some(current);
        frames.push(frame);
    }
    input.finish()?;
    // No caller can observe an early frame before every later item was validated.
    Ok(frames)
}

/// Decode a complete bounded command batch, validating every item and consuming
/// all bytes before returning. Never applies a partial prefix to a consumer.
pub fn decode_controller_batch(bytes: &[u8]) -> Result<Vec<ControllerCreditFrame>> {
    decode_batch(
        bytes,
        binary::COMMAND_BATCH,
        decode_controller_frame,
        |frame| (frame.worker_group_id, frame.sequence),
    )
}

/// Decode a complete bounded event batch with atomic validation of mixed variants.
pub fn decode_worker_group_batch(bytes: &[u8]) -> Result<Vec<WorkerGroupCreditFrame>> {
    decode_batch(
        bytes,
        binary::EVENT_BATCH,
        decode_worker_group_frame,
        |frame| (frame.worker_group_id, frame.sequence),
    )
}
