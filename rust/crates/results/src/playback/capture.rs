// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Private per-trial `PlaybackEventCapture` seam.
//!
//! An execution owner (recorded-agent replay composition or the shared native
//! trial worker) attaches this seam before the first observable transition
//! and feeds it producer-redacted events. Redaction and identity bounds happen
//! before an event enters the capture buffer; this seam has no raw-payload
//! accessor, generic callback, or artifact download capability.

use std::collections::BTreeSet;

use crate::playback::bundle::{
    BundleError, EventDetail, EventKind, MAX_EVENT_COUNT, MAX_LEDGER_BYTES, MAX_PARENT_COUNT,
    MAX_ROW_BYTES, PlaybackEventV1, validate_identity,
};

/// One producer-redacted event admitted to the capture buffer.
#[derive(Clone, Debug, PartialEq)]
pub struct CaptureEvent {
    /// Stable event identifier.
    pub event_id: String,
    /// Trial-local monotonic observation time in nanoseconds.
    pub observed_ns: u64,
    /// Causal parent event identifiers (already emitted).
    pub parent_event_ids: Vec<String>,
    /// Closed, redacted detail variant.
    pub detail: EventDetail,
}

/// Capture admission failure.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum CaptureError {
    /// A clock value precedes the captured trial origin.
    #[error("capture clock value precedes the attempt origin")]
    ClockBeforeOrigin,
    /// An offset is lower than the prior emitted offset.
    #[error("capture offset moved backward")]
    BackwardOffset,
    /// A parent identifier is unknown or duplicate.
    #[error("capture parent identifier is unknown or duplicate")]
    UnknownParent,
    /// A parent sequence is not lower than the child sequence.
    #[error("capture parent sequence is not lower than the child")]
    ForwardParent,
    /// A terminal event was followed by another event.
    #[error("capture event follows a terminal event")]
    AfterTerminal,
    /// The fixed per-trial event budget was exhausted.
    #[error("capture event budget exhausted")]
    BudgetExhausted,
    /// The fixed per-trial byte budget was exhausted.
    #[error("capture byte budget exhausted")]
    ByteBudgetExhausted,
    /// A bounded identity or numeric value failed validation.
    #[error(transparent)]
    Invalid(#[from] BundleError),
}

/// Fixed per-trial capture budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CaptureBudget {
    /// Maximum number of admitted events.
    pub max_events: usize,
    /// Maximum canonical JSONL bytes, including each row's newline.
    pub max_bytes: usize,
}

impl Default for CaptureBudget {
    fn default() -> Self {
        Self {
            max_events: MAX_EVENT_COUNT,
            max_bytes: MAX_LEDGER_BYTES as usize,
        }
    }
}

/// Private, redaction-before-retention playback event capture.
#[derive(Clone, Debug, PartialEq)]
pub struct PlaybackEventCapture {
    origin_ns: u64,
    budget: CaptureBudget,
    events: Vec<PlaybackEventV1>,
    total_bytes: usize,
    known_ids: BTreeSet<String>,
    last_offset_ns: u64,
    terminal_seen: bool,
}

impl PlaybackEventCapture {
    /// Attach a capture seam at the trial monotonic origin.
    ///
    /// The origin is captured once before the first `execution_started` event.
    #[must_use]
    pub fn attach(origin_ns: u64, budget: CaptureBudget) -> Self {
        Self {
            origin_ns,
            budget,
            events: Vec::new(),
            total_bytes: 0,
            known_ids: BTreeSet::new(),
            last_offset_ns: 0,
            terminal_seen: false,
        }
    }

    /// Admit one producer-redacted event, assigning sequence and offset.
    pub fn capture(&mut self, event: CaptureEvent) -> Result<(), CaptureError> {
        if self.terminal_seen {
            return Err(CaptureError::AfterTerminal);
        }
        if event.observed_ns < self.origin_ns {
            return Err(CaptureError::ClockBeforeOrigin);
        }
        let offset_ns = event.observed_ns - self.origin_ns;
        if offset_ns < self.last_offset_ns {
            return Err(CaptureError::BackwardOffset);
        }
        self.validate_event(&event)?;

        let sequence = self.events.len() as u64;
        let row = PlaybackEventV1 {
            event_id: event.event_id.clone(),
            sequence,
            offset_ns,
            parent_event_ids: normalize_parents(&event.parent_event_ids),
            detail: event.detail,
        };
        let bytes = serialized_len(&row)?;
        if bytes > MAX_ROW_BYTES {
            return Err(BundleError::SizeLimit("ledger row").into());
        }
        let total_bytes = self
            .total_bytes
            .checked_add(bytes + 1)
            .filter(|total| *total <= self.budget.max_bytes && (*total as u64) <= MAX_LEDGER_BYTES)
            .ok_or(CaptureError::ByteBudgetExhausted)?;
        if self.events.len() >= self.budget.max_events {
            return Err(CaptureError::BudgetExhausted);
        }

        self.known_ids.insert(event.event_id);
        self.last_offset_ns = offset_ns;
        self.terminal_seen = row.detail.kind() == EventKind::ExecutionTerminal;
        self.total_bytes = total_bytes;
        self.events.push(row);
        Ok(())
    }

    fn validate_event(&self, event: &CaptureEvent) -> Result<(), CaptureError> {
        validate_identity("event_id", &event.event_id)?;
        if self.known_ids.contains(&event.event_id) {
            return Err(CaptureError::UnknownParent);
        }
        if event.parent_event_ids.len() > MAX_PARENT_COUNT {
            return Err(CaptureError::UnknownParent);
        }
        let mut seen = BTreeSet::new();
        for parent in &event.parent_event_ids {
            validate_identity("parent_event_id", parent)?;
            if !self.known_ids.contains(parent) || !seen.insert(parent.clone()) {
                return Err(CaptureError::UnknownParent);
            }
            // Only admitted rows enter known_ids; their assigned sequence is
            // already lower than the next row. Membership proves precedence.
        }
        crate::playback::bundle::validate_detail(&event.detail).map_err(CaptureError::Invalid)
    }

    /// Whether a terminal event has been captured.
    #[must_use]
    pub fn is_terminal(&self) -> bool {
        self.terminal_seen
    }

    /// The captured redacted rows in sequence order.
    #[must_use]
    pub fn events(&self) -> &[PlaybackEventV1] {
        &self.events
    }
}

/// Sort and de-duplicate parent identifiers into canonical lexicographic order.
fn normalize_parents(parents: &[String]) -> Vec<String> {
    let mut set: BTreeSet<&str> = BTreeSet::new();
    for parent in parents {
        set.insert(parent.as_str());
    }
    set.into_iter().map(str::to_owned).collect()
}

/// Exact canonical JSON byte length of one row, without retaining the encoding.
///
/// The row is serialized again at bundle encode; measuring it through a
/// counting writer keeps the admission bound exact without a throwaway
/// allocation per admitted event.
fn serialized_len(row: &PlaybackEventV1) -> Result<usize, BundleError> {
    let mut counter = ByteCounter::default();
    serde_json::to_writer(&mut counter, row)
        .map_err(|_| BundleError::InvalidIdentity("serialization".to_owned()))?;
    Ok(counter.0)
}

/// Counts written bytes and discards them.
#[derive(Default)]
struct ByteCounter(usize);

impl std::io::Write for ByteCounter {
    fn write(&mut self, buffer: &[u8]) -> std::io::Result<usize> {
        self.0 += buffer.len();
        Ok(buffer.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}
