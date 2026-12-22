// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compact signals retained by authored unresolved credits, not transport tasks.

use std::collections::BTreeMap;

use crate::routing::events::CreditReturnKind;
use crate::routing::ids::CreditId;
use crate::routing::ids::Tick;
use anyhow::{Result, ensure};

use super::{CreditWorkSource, WorkerCreditEvent};

type ReportFuture = std::pin::Pin<Box<dyn std::future::Future<Output = Result<()>>>>;

/// Exactly one submitted report future, retained across command/timer polls.
/// The event and its transport-side staging remain charged until it completes.
pub struct ReportDriver<K> {
    pending: Option<(K, ReportFuture)>,
}

impl<K> Default for ReportDriver<K> {
    fn default() -> Self {
        Self { pending: None }
    }
}

impl<K: Copy> ReportDriver<K> {
    pub fn is_pending(&self) -> bool {
        self.pending.is_some()
    }

    pub fn start(
        &mut self,
        key: K,
        source: std::rc::Rc<dyn CreditWorkSource>,
        event: WorkerCreditEvent,
    ) -> Result<()> {
        ensure!(self.pending.is_none(), "a report is already submitted");
        self.pending = Some((key, Box::pin(async move { source.report(event).await })));
        Ok(())
    }

    pub fn poll(&mut self, cx: &mut std::task::Context<'_>) -> std::task::Poll<(K, Result<()>)> {
        let Some((key, future)) = self.pending.as_mut() else {
            return std::task::Poll::Pending;
        };
        match future.as_mut().poll(cx) {
            std::task::Poll::Pending => std::task::Poll::Pending,
            std::task::Poll::Ready(result) => {
                let key = *key;
                self.pending = None;
                std::task::Poll::Ready((key, result))
            }
        }
    }
}

/// One closed adaptive window, streamed without cloning its sample inventory.
/// While it is retained, new measurements stay in the sampler's current window.
/// Both inventories are O(authored unresolved work), not a hidden HTTP cap.
pub struct AdaptiveReportCursor {
    phase: u32,
    stats: crate::adaptive::window::WindowStats,
    samples: std::vec::IntoIter<crate::adaptive::window::RequestSample>,
    first: bool,
}

impl AdaptiveReportCursor {
    pub fn new(phase: u32, mut stats: crate::adaptive::window::WindowStats) -> Self {
        let samples = std::mem::take(&mut stats.successful_requests).into_iter();
        Self {
            phase,
            stats,
            samples,
            first: true,
        }
    }
}

impl Iterator for AdaptiveReportCursor {
    type Item = WorkerCreditEvent;

    fn next(&mut self) -> Option<Self::Item> {
        if !self.first && self.samples.len() == 0 {
            return None;
        }
        let stats = crate::adaptive::window::WindowStats {
            successful_requests: self
                .samples
                .by_ref()
                .take(super::ADAPTIVE_WINDOW_REPORT_CHUNK)
                .collect(),
            errors: if self.first { self.stats.errors } else { 0 },
            cancelled: if self.first { self.stats.cancelled } else { 0 },
            elapsed_sec: self.stats.elapsed_sec,
            start_ns: self.stats.start_ns,
            end_ns: self.stats.end_ns,
        };
        self.first = false;
        Some(WorkerCreditEvent::AdaptiveWindow {
            phase: self.phase,
            stats: Box::new(stats),
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SignalKind {
    // Scheduled credit consumers are distributed-gated; graph credits retain
    // their terminal signals in every build without producing first tokens.
    FirstToken,
    Return,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SignalKey {
    credit: CreditId,
    kind: SignalKind,
}

impl SignalKey {
    fn index(self) -> usize {
        match self.kind {
            SignalKind::FirstToken => 0,
            SignalKind::Return => 1,
        }
    }
}

struct Retained<T> {
    active: Option<T>,
    first_token: Option<Tick>,
    terminal: Option<(CreditReturnKind, crate::routing::events::ReturnDetail)>,
    next: [Option<SignalKey>; 2],
}

/// One entry per authored unsettled credit, including completed HTTP work.
/// Only two intrusive links are added; callbacks create no tasks or queue nodes.
pub struct CreditSignals<T> {
    entries: BTreeMap<CreditId, Retained<T>>,
    head: Option<SignalKey>,
    tail: Option<SignalKey>,
}

impl<T> Default for CreditSignals<T> {
    fn default() -> Self {
        Self {
            entries: BTreeMap::new(),
            head: None,
            tail: None,
        }
    }
}

impl<T> CreditSignals<T> {
    pub fn contains(&self, credit: CreditId) -> bool {
        self.entries.contains_key(&credit)
    }

    pub fn insert(&mut self, credit: CreditId, active: T) -> Result<()> {
        ensure!(
            !self.contains(credit),
            "controller reused an unsettled credit identity"
        );
        self.entries.insert(
            credit,
            Retained {
                active: Some(active),
                first_token: None,
                terminal: None,
                next: [None; 2],
            },
        );
        Ok(())
    }

    pub fn get(&self, credit: &CreditId) -> Option<&T> {
        self.entries
            .get(credit)
            .and_then(|entry| entry.active.as_ref())
    }

    pub fn keys(&self) -> impl Iterator<Item = &CreditId> {
        self.entries.keys()
    }

    pub fn active_keys(&self) -> impl Iterator<Item = &CreditId> {
        self.entries
            .iter()
            .filter_map(|(credit, entry)| entry.active.as_ref().map(|_| credit))
    }

    /// Whether no authored unsettled credits or pending terminal signals remain.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn first_token(&mut self, credit: CreditId, at: Tick) {
        let Some(entry) = self.entries.get_mut(&credit) else {
            return;
        };
        if entry.first_token.is_some() || entry.terminal.is_some() {
            return;
        }
        entry.first_token = Some(at);
        self.append(SignalKey {
            credit,
            kind: SignalKind::FirstToken,
        });
    }

    pub fn terminal(&mut self, credit: CreditId, kind: CreditReturnKind) {
        self.terminal_with_detail(
            credit,
            kind,
            crate::routing::events::ReturnDetail::default(),
        );
    }

    /// [`Self::terminal`] with the executed response's context-overflow and
    /// completion-error evidence, which the controller's agentic driver reads.
    pub fn terminal_with_detail(
        &mut self,
        credit: CreditId,
        kind: CreditReturnKind,
        detail: crate::routing::events::ReturnDetail,
    ) {
        let entry = self.entries.entry(credit).or_insert_with(|| Retained {
            active: None,
            first_token: None,
            terminal: None,
            next: [None; 2],
        });
        if entry.terminal.is_some() {
            return;
        }
        entry.active = None;
        entry.terminal = Some((kind, detail));
        self.append(SignalKey {
            credit,
            kind: SignalKind::Return,
        });
    }

    fn append(&mut self, key: SignalKey) {
        if let Some(tail) = self.tail {
            if let Some(entry) = self.entries.get_mut(&tail.credit) {
                entry.next[tail.index()] = Some(key);
            }
        } else {
            self.head = Some(key);
        }
        self.tail = Some(key);
    }

    pub fn next(&self) -> Option<(SignalKey, WorkerCreditEvent)> {
        let key = self.head?;
        let entry = self.entries.get(&key.credit)?;
        let event = match key.kind {
            SignalKind::FirstToken => WorkerCreditEvent::FirstToken {
                credit: key.credit,
                at: entry.first_token?,
            },
            SignalKind::Return => WorkerCreditEvent::Return {
                credit: key.credit,
                kind: entry.terminal?.0,
                context_overflow: entry.terminal?.1.context_overflow,
                completion_error: entry.terminal?.1.completion_error,
                end_conversation_on_truncation: entry.terminal?.1.end_conversation_on_truncation,
            },
        };
        Some((key, event))
    }

    pub fn submitted(&mut self, key: SignalKey) -> Result<()> {
        ensure!(
            self.head == Some(key),
            "credit signal submission lost its ready-list position"
        );
        let entry = self
            .entries
            .get_mut(&key.credit)
            .ok_or_else(|| anyhow::anyhow!("submitted credit signal has no retained entry"))?;
        self.head = entry.next[key.index()].take();
        if self.head.is_none() {
            self.tail = None;
        }
        if key.kind == SignalKind::Return {
            self.entries.remove(&key.credit);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::rc::Rc;

    #[test]
    fn adaptive_cursor_iterator_preserves_empty_windows_chunk_boundaries_and_exhaustion() {
        use crate::adaptive::window::{RequestSample, WindowStats};

        let chunk = super::super::ADAPTIVE_WINDOW_REPORT_CHUNK;
        for count in [0, 1, chunk, chunk + 1, 2 * chunk + 1] {
            let mut window = WindowStats::empty(11, 29);
            window.errors = 3;
            window.cancelled = 2;
            window.successful_requests = (0..count)
                .map(|index| RequestSample {
                    request_latency_ns: index as i64,
                    ttft_ns: Some(7),
                    inter_token_latency_ns: Some(2.0),
                    output_sequence_length: Some(4),
                })
                .collect();
            let expected = window.clone();
            let mut cursor = AdaptiveReportCursor::new(5, window);
            // Collect requires the actual Iterator contract, not an inherent next.
            let reports = (&mut cursor).collect::<Vec<_>>();
            assert_eq!(reports.len(), count.div_ceil(chunk).max(1));
            let mut samples = Vec::new();
            for (index, event) in reports.into_iter().enumerate() {
                let WorkerCreditEvent::AdaptiveWindow { phase, stats } = event else {
                    panic!("adaptive cursor emitted a non-window event");
                };
                assert_eq!(phase, 5);
                assert!(stats.successful_requests.len() <= chunk);
                assert_eq!(stats.errors, if index == 0 { 3 } else { 0 });
                assert_eq!(stats.cancelled, if index == 0 { 2 } else { 0 });
                assert_eq!(stats.elapsed_sec, expected.elapsed_sec);
                assert_eq!(stats.start_ns, expected.start_ns);
                assert_eq!(stats.end_ns, expected.end_ns);
                samples.extend(stats.successful_requests);
            }
            assert_eq!(samples, expected.successful_requests);
            assert!(Iterator::next(&mut cursor).is_none());
            assert!(Iterator::next(&mut cursor).is_none());
        }
    }

    #[test]
    fn credit_signal_empty_matches_retained_entries_until_submission() {
        let mut signals = CreditSignals::default();
        assert!(signals.is_empty());
        assert_eq!(signals.len(), 0);
        assert!(signals.next().is_none());
        signals.insert(CreditId(1), ()).unwrap();
        assert!(!signals.is_empty());
        assert_eq!(signals.len(), 1);
        assert!(signals.next().is_none());
        signals.terminal(CreditId(1), CreditReturnKind::Normal);
        assert!(!signals.is_empty());
        assert_eq!(signals.len(), 1);
        let (key, _) = signals.next().unwrap();
        assert_eq!(signals.next().unwrap().0, key);
        assert_eq!(signals.len(), 1);
        signals.submitted(key).unwrap();
        assert!(signals.is_empty());
        assert_eq!(signals.len(), 0);
        assert!(signals.next().is_none());
    }

    #[test]
    fn observed_ticks_and_callback_order_survive_a_full_transport_window() {
        let mut signals = CreditSignals::default();
        for credit in 0..100_000 {
            signals.insert(CreditId(credit), ()).unwrap();
        }
        for credit in (0..100_000).rev() {
            signals.first_token(CreditId(credit), Tick(credit + 7));
            signals.terminal(CreditId(credit), CreditReturnKind::Normal);
        }
        for credit in (0..100_000).rev() {
            let (key, event) = signals.next().unwrap();
            assert!(
                matches!(event, WorkerCreditEvent::FirstToken { credit: id, at } if id == CreditId(credit) && at == Tick(credit + 7))
            );
            // Polling does not release storage or advance the pending submission.
            assert_eq!(signals.next().unwrap().0, key);
            signals.submitted(key).unwrap();
            let (key, event) = signals.next().unwrap();
            assert!(
                matches!(event, WorkerCreditEvent::Return { credit: id, kind: CreditReturnKind::Normal, .. } if id == CreditId(credit))
            );
            signals.submitted(key).unwrap();
        }
        assert!(signals.is_empty());
    }

    #[test]
    fn terminal_releases_active_resources_but_retains_its_pending_signal() {
        let active = Rc::new(());
        let mut signals = CreditSignals::default();
        signals.insert(CreditId(1), active.clone()).unwrap();
        signals.first_token(CreditId(1), Tick(4));
        let (first, _) = signals.next().unwrap();
        signals.terminal(CreditId(1), CreditReturnKind::Cancelled);
        assert_eq!(Rc::strong_count(&active), 1);
        assert!(!signals.is_empty());
        assert!(signals.get(&CreditId(1)).is_none());
        signals.submitted(first).unwrap();
        let (terminal, _) = signals.next().unwrap();
        signals.submitted(terminal).unwrap();
        assert!(signals.is_empty());
    }

    /// A refusal settles through `terminal`, which carries no evidence, and
    /// that is what the controller reads as a refusal before issue.
    #[test]
    fn a_bare_failed_terminal_is_a_refusal_before_issue() {
        let mut signals = CreditSignals::<()>::default();
        signals.terminal(CreditId(1), CreditReturnKind::Failed);
        let (_, event) = signals.next().unwrap();
        let WorkerCreditEvent::Return {
            kind,
            completion_error,
            ..
        } = event
        else {
            panic!("expected a return, got {event:?}");
        };
        assert!(crate::routing::events::is_refusal_before_issue(
            kind,
            completion_error
        ));
    }
}
