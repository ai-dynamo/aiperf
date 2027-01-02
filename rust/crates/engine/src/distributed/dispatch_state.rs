// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Per-request dispatch state and distribution-miss accounting.
//!
//! Each `request_id` transitions from indexed to in-flight to done. Duplicate
//! issue commands are no-ops, and commands for unavailable requests are counted
//! and surfaced rather than silently skipped.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use super::dataset_session::DatasetIndex;

/// An endpoint-ready request the worker group's dataset fan-out issuer dispatches from the
/// fan-out index: the target URL and exact body bytes to POST. The controller
/// broadcasts compiled requests, and each worker group dispatches its owned requests.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireRequest {
    /// The endpoint URL to POST to (e.g. `http://host:port/v1/chat/completions`).
    pub url: String,
    /// The exact request body bytes (e.g. an OpenAI chat-completions JSON).
    pub body: Vec<u8>,
}

/// The chat-completions body the controller's dataset fan-out compiles into a
/// [`WireRequest`] for each synthetic profiling request.
///
/// This is serialized with `serde_json` directly rather than built as a
/// `serde_json::Value` and re-encoded, so the declaration order below *is* the
/// serialized key order. `fan_out_body_encodes_identically_to_the_json_macro`
/// pins the emitted body bytes against the canonical `json!` key order and
/// spellings.
#[derive(Serialize)]
pub(crate) struct FanOutChatBody<'a> {
    /// Served model name.
    pub model: &'a str,
    /// One user turn.
    pub messages: [FanOutChatMessage<'a>; 1],
    /// Output-token cap.
    pub max_tokens: u32,
    /// Whether the response streams.
    pub stream: bool,
}

/// One chat-completions message in a [`FanOutChatBody`].
#[derive(Serialize)]
pub(crate) struct FanOutChatMessage<'a> {
    /// Message role.
    pub role: &'static str,
    /// Message text.
    pub content: &'a str,
}

/// The dispatch state of one `request_id`. `Unknown` is the implicit default (absent
/// from the tracker's map); the tracker only records the terminal transitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequestState {
    /// Issued, awaiting its response. A second "issue R" is a duplicate.
    InFlight,
    /// Completed (response observed or terminal). A second "issue R" is a duplicate.
    Done,
}

/// What the caller should do with an "issue request R" command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DispatchDecision<R> {
    /// Dispatch this payload; the request is now `InFlight`.
    Issue(R),
    /// Already in-flight or done — do nothing (exactly-once-issue dedup).
    Duplicate,
    /// The request is not indexed on this worker group (a `DistributionMiss`); counted and
    /// surfaced, never silently skipped.
    Miss,
}

/// Tracks per-request dispatch state for one worker group and counts distribution misses. Holds
/// only the non-default (`InFlight`/`Done`) states — `Unknown` is absence.
#[derive(Debug, Default)]
pub struct DispatchTracker {
    states: HashMap<u64, RequestState>,
    misses: u64,
    issued: u64,
    completed: u64,
}

impl DispatchTracker {
    /// A fresh tracker (every request `Unknown`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Handle an "issue request R" command against this worker group's dataset `index`.
    ///
    /// - `InFlight`/`Done` → [`DispatchDecision::Duplicate`] (dedup; no state change).
    /// - indexed & not yet issued → [`DispatchDecision::Issue`], transition `InFlight`.
    /// - not indexed → [`DispatchDecision::Miss`], counted (the caller should have
    ///   bounded-awaited the index first; this is the defense-in-depth guard).
    pub fn on_issue<R: Clone>(
        &mut self,
        request_id: u64,
        index: &DatasetIndex<R>,
    ) -> DispatchDecision<R> {
        match self.states.get(&request_id) {
            Some(RequestState::InFlight | RequestState::Done) => DispatchDecision::Duplicate,
            None => match index.get(request_id) {
                Some(payload) => {
                    self.states.insert(request_id, RequestState::InFlight);
                    self.issued += 1;
                    DispatchDecision::Issue(payload.clone())
                }
                None => {
                    self.misses += 1;
                    DispatchDecision::Miss
                }
            },
        }
    }

    /// Mark a request complete (`InFlight` → `Done`). Idempotent; a completion for a
    /// never-issued request is recorded as `Done` (a defensive terminal).
    pub fn on_complete(&mut self, request_id: u64) {
        let was_inflight = matches!(self.states.get(&request_id), Some(RequestState::InFlight));
        self.states.insert(request_id, RequestState::Done);
        if was_inflight {
            self.completed += 1;
        }
    }

    /// The current state of a request (`None` = `Unknown`).
    #[cfg(any(test, feature = "test-util"))]
    pub fn state(&self, request_id: u64) -> Option<RequestState> {
        self.states.get(&request_id).copied()
    }

    /// Total accepted distribution misses, kept as a distinct count and never folded
    /// into server errors. The dataset fan-out issuer fails the run when it is nonzero.
    pub fn distribution_misses(&self) -> u64 {
        self.misses
    }

    /// Number of requests issued (transitioned to `InFlight`).
    pub fn issued(&self) -> u64 {
        self.issued
    }

    /// Number of issued requests that completed.
    pub fn completed(&self) -> u64 {
        self.completed
    }

    /// Requests still in flight (issued, not yet completed).
    pub fn in_flight(&self) -> u64 {
        self.issued.saturating_sub(self.completed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distributed::dataset_session::{DatasetIndex, DatasetPublisher, DatasetRequest};

    /// The fan-out builds its chat-completions body as a typed struct instead
    /// of a `serde_json::Value`. The emitted body bytes are the wire contract,
    /// so they must stay identical to the canonical `json!` form — same
    /// keys, same order, same scalar spellings.
    #[test]
    fn fan_out_body_encodes_identically_to_the_json_macro() {
        for (model, request_id) in [("model", 0_u64), ("qwen-3", 41), ("a\"b\\c", 7)] {
            let content = format!("benchmark request {request_id}");
            let typed = serde_json::to_vec(&FanOutChatBody {
                model,
                messages: [FanOutChatMessage {
                    role: "user",
                    content: &content,
                }],
                max_tokens: 8,
                stream: false,
            })
            .expect("encode typed body");
            let value = serde_json::to_vec(&serde_json::json!({
                "model": model,
                "messages": [{"role": "user", "content": content}],
                "max_tokens": 8,
                "stream": false,
            }))
            .expect("encode json! body");
            assert_eq!(
                typed, value,
                "the typed fan-out body must encode exactly as the json! form for {model:?}"
            );
        }
    }

    async fn index_of(ids: &[u64]) -> DatasetIndex<String> {
        let publisher = DatasetPublisher::<String>::new();
        let sub = publisher.attach_raw();
        publisher.add(
            ids.iter()
                .map(|&request_id| DatasetRequest {
                    request_id,
                    payload: format!("req-{request_id}"),
                })
                .collect(),
        );
        publisher.finalize();
        DatasetIndex::build_owned(sub, |_| true).await
    }

    #[tokio::test]
    async fn indexed_request_issues_once_then_dedups() {
        let index = index_of(&[7]).await;
        let mut tracker = DispatchTracker::new();
        assert_eq!(
            tracker.on_issue(7, &index),
            DispatchDecision::Issue("req-7".to_string())
        );
        assert_eq!(tracker.state(7), Some(RequestState::InFlight));
        assert_eq!(tracker.issued(), 1);
        assert_eq!(tracker.on_issue(7, &index), DispatchDecision::Duplicate);
        tracker.on_complete(7);
        assert_eq!(tracker.state(7), Some(RequestState::Done));
        assert_eq!(tracker.completed(), 1);
        assert_eq!(tracker.on_issue(7, &index), DispatchDecision::Duplicate);
        assert_eq!(tracker.issued(), 1, "no double issue");
        assert_eq!(tracker.distribution_misses(), 0);
    }

    #[tokio::test]
    async fn unknown_request_is_a_counted_miss_not_a_silent_skip() {
        let index = index_of(&[0, 1, 2]).await;
        let mut tracker = DispatchTracker::new();
        assert_eq!(tracker.on_issue(99, &index), DispatchDecision::Miss);
        assert_eq!(tracker.on_issue(42, &index), DispatchDecision::Miss);
        assert_eq!(tracker.distribution_misses(), 2);
        assert_eq!(tracker.issued(), 0);
        assert_eq!(tracker.state(99), None);
    }

    #[tokio::test]
    async fn in_flight_accounting_tracks_issued_minus_completed() {
        let index = index_of(&[0, 1, 2, 3]).await;
        let mut tracker = DispatchTracker::new();
        for id in 0..4 {
            assert!(matches!(
                tracker.on_issue(id, &index),
                DispatchDecision::Issue(_)
            ));
        }
        assert_eq!(tracker.in_flight(), 4);
        tracker.on_complete(0);
        tracker.on_complete(1);
        assert_eq!(tracker.in_flight(), 2);
        assert_eq!(tracker.completed(), 2);
    }
}
