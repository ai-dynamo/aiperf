// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Live measurement observer that tees into the adaptive window sampler.

use std::rc::Rc;

use aiperf_core::clock::Clock;
use aiperf_core::model::exchange::dispatch::ObservedTokenKind;
use aiperf_core::model::exchange::dispatch::ObservedUsage;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use uuid::Uuid;

use crate::adaptive::runtime::SharedWindowSampler;

/// Forwards every measurement event to the ordinary run observer while feeding
/// returned-request state to a [`crate::adaptive::WindowSampler`].
///
/// The observer converts the sink's relative millisecond timestamps back onto
/// the injected clock's integer-nanosecond timeline. Timestamped terminals
/// preserve their source instant through both the delegate and sampler.
pub struct AdaptiveObserver {
    delegate: Rc<dyn RequestObserver>,
    sampler: SharedWindowSampler,
    clock: Rc<dyn Clock>,
    start_ns: i64,
}

impl AdaptiveObserver {
    /// Build a tee observer sharing the run clock and its relative-time origin.
    pub fn new(
        delegate: Rc<dyn RequestObserver>,
        sampler: SharedWindowSampler,
        clock: Rc<dyn Clock>,
        start_ns: i64,
    ) -> Self {
        Self {
            delegate,
            sampler,
            clock,
            start_ns,
        }
    }

    /// Lift a run-relative observer timestamp onto the absolute clock timeline.
    ///
    /// Pure integer arithmetic, so it is bit-identical to the metrics
    /// observer's placement of the same event; an `f64` millisecond round here
    /// could place one event a nanosecond apart in the two accumulators.
    fn absolute_ns(&self, relative_ns: i64) -> i64 {
        self.start_ns.saturating_add(relative_ns)
    }
}

impl RequestObserver for AdaptiveObserver {
    fn on_arrival(
        &self,
        uuid: Uuid,
        arrival_ns: i64,
        input_length: usize,
        requested_output_length: usize,
    ) {
        self.delegate
            .on_arrival(uuid, arrival_ns, input_length, requested_output_length);
        self.sampler
            .borrow_mut()
            .on_arrival(uuid, self.absolute_ns(arrival_ns));
    }

    fn on_token_eligibility(&self, uuid: Uuid, input_token_eligible: bool, produces_tokens: bool) {
        self.delegate
            .on_token_eligibility(uuid, input_token_eligible, produces_tokens);
    }

    fn on_admit(&self, uuid: Uuid, admit_ns: i64, reused_input_tokens: usize) {
        self.delegate.on_admit(uuid, admit_ns, reused_input_tokens);
        self.sampler
            .borrow_mut()
            .on_admit(uuid, self.absolute_ns(admit_ns));
    }

    fn on_token(&self, uuid: Uuid, at_ns: i64) {
        self.delegate.on_token(uuid, at_ns);
        self.sampler
            .borrow_mut()
            .on_token(uuid, self.absolute_ns(at_ns));
    }

    fn on_classified_token(&self, uuid: Uuid, at_ns: i64, kind: ObservedTokenKind) {
        self.delegate.on_classified_token(uuid, at_ns, kind);
        self.sampler
            .borrow_mut()
            .on_token(uuid, self.absolute_ns(at_ns));
    }

    fn on_output_tokens(&self, uuid: Uuid, at_ns: i64, tokens: u64) {
        self.delegate.on_output_tokens(uuid, at_ns, tokens);
        self.sampler
            .borrow_mut()
            .on_token(uuid, self.absolute_ns(at_ns));
    }

    fn on_server_token_count(&self, uuid: Uuid) {
        self.delegate.on_server_token_count(uuid);
    }

    fn on_empty_content_frame(&self, uuid: Uuid, at_ns: i64) {
        // A timing marker, not a token: the measurement delegate keeps the
        // content-frame trace, and the adaptive sampler needs the same frame
        // because a zero-token opener anchors TTFT and marks the explicit-empty
        // first chunk that selects the whole-OSL ITL divisor.
        self.delegate.on_empty_content_frame(uuid, at_ns);
        self.sampler
            .borrow_mut()
            .on_empty_content_frame(uuid, self.absolute_ns(at_ns));
    }

    fn on_usage(&self, uuid: Uuid, usage: ObservedUsage) {
        self.delegate.on_usage(uuid, usage);
        self.sampler.borrow_mut().on_usage(uuid, usage);
    }

    fn on_visible_output_tokens(
        &self,
        uuid: Uuid,
        output_tokens: Option<usize>,
        reasoning_tokens: Option<usize>,
    ) {
        self.delegate
            .on_visible_output_tokens(uuid, output_tokens, reasoning_tokens);
    }

    fn on_input_tokens(&self, uuid: Uuid, input_tokens: Option<usize>) {
        self.delegate.on_input_tokens(uuid, input_tokens);
    }

    fn on_operation_settled(
        &self,
        uuid: Uuid,
        terminal: ReplayTerminalStatus,
        original_start_ns: i64,
        original_end_ns: i64,
    ) {
        self.delegate
            .on_operation_settled(uuid, terminal, original_start_ns, original_end_ns);
    }

    fn on_response_settled(&self, uuid: Uuid) {
        self.delegate.on_response_settled(uuid);
    }

    fn is_response_settled(&self, uuid: Uuid) -> bool {
        self.delegate.is_response_settled(uuid)
    }

    fn on_terminal(&self, uuid: Uuid, status: ReplayTerminalStatus) {
        self.delegate.on_terminal(uuid, status);
        self.sampler
            .borrow_mut()
            .on_terminal(uuid, status, self.clock.now_ns());
    }

    fn on_terminal_at(&self, uuid: Uuid, status: ReplayTerminalStatus, at_ns: i64) {
        self.delegate.on_terminal_at(uuid, status, at_ns);
        self.sampler
            .borrow_mut()
            .on_terminal(uuid, status, self.absolute_ns(at_ns));
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use aiperf_core::clock::SimClock;
    use aiperf_core::dispatch::observer::CollectorObserver;

    use super::*;
    use crate::adaptive::window::TumblingWindowSampler;

    #[derive(Default)]
    struct CountObserver(
        RefCell<usize>,
        RefCell<Vec<(Uuid, bool, bool)>>,
        RefCell<Vec<Uuid>>,
    );

    impl RequestObserver for CountObserver {
        fn on_arrival(&self, _: Uuid, _: i64, _: usize, _: usize) {}
        fn on_token_eligibility(&self, uuid: Uuid, input: bool, output: bool) {
            self.1.borrow_mut().push((uuid, input, output));
        }
        fn on_server_token_count(&self, uuid: Uuid) {
            self.2.borrow_mut().push(uuid);
        }
        fn on_admit(&self, _: Uuid, _: i64, _: usize) {}
        fn on_token(&self, _: Uuid, _: i64) {
            *self.0.borrow_mut() += 1;
        }
        fn on_terminal(&self, _: Uuid, _: ReplayTerminalStatus) {}
    }

    #[test]
    fn operation_settlement_forwards_original_span_without_adaptive_sampling() {
        #[derive(Default)]
        struct Settlements(RefCell<Vec<(Uuid, ReplayTerminalStatus, i64, i64)>>);
        impl RequestObserver for Settlements {
            fn on_arrival(&self, _: Uuid, _: i64, _: usize, _: usize) {}
            fn on_admit(&self, _: Uuid, _: i64, _: usize) {}
            fn on_token(&self, _: Uuid, _: i64) {}
            fn on_terminal(&self, _: Uuid, _: ReplayTerminalStatus) {
                panic!("operation facts must not emit native terminals");
            }
            fn on_operation_settled(
                &self,
                uuid: Uuid,
                terminal: ReplayTerminalStatus,
                start_ns: i64,
                end_ns: i64,
            ) {
                self.0.borrow_mut().push((uuid, terminal, start_ns, end_ns));
            }
        }
        let clock = Rc::new(SimClock::new());
        let sampler: SharedWindowSampler =
            Rc::new(RefCell::new(Box::new(TumblingWindowSampler::new(1_000))));
        let delegate = Rc::new(Settlements::default());
        let observer =
            AdaptiveObserver::new(delegate.clone(), sampler.clone(), clock.clone(), 1_000);
        let mut expected = Vec::new();
        for (index, terminal) in [
            ReplayTerminalStatus::Completed,
            ReplayTerminalStatus::Failed,
            ReplayTerminalStatus::Canceled,
            ReplayTerminalStatus::Rejected,
        ]
        .into_iter()
        .enumerate()
        {
            let uuid = Uuid::from_u128(index as u128 + 100);
            observer.on_arrival(uuid, 17, 3, 4);
            observer.on_admit(uuid, 23, 0);
            observer.on_token(uuid, 31);
            clock.advance_to(9_000_000);
            observer.on_operation_settled(uuid, terminal, 23, 47);
            expected.push((uuid, terminal, 23, 47));
        }
        assert_eq!(*delegate.0.borrow(), expected);
        let stats = sampler.borrow_mut().take(clock.now_ns());
        assert!(stats.successful_requests.is_empty());
        assert_eq!(stats.errors, 0);
        assert_eq!(stats.cancelled, 0);
    }

    #[test]
    fn endpoint_eligibility_reaches_the_delegate_without_sampling_tokens() {
        let clock = Rc::new(SimClock::new());
        let sampler: SharedWindowSampler =
            Rc::new(RefCell::new(Box::new(TumblingWindowSampler::new(0))));
        let delegate = Rc::new(CountObserver::default());
        let observer = AdaptiveObserver::new(delegate.clone(), sampler.clone(), clock, 0);
        let uuid = Uuid::from_u128(4);
        observer.on_arrival(uuid, 0, 8, 1);
        for (input, output) in [(true, true), (true, false), (false, false)] {
            observer.on_token_eligibility(uuid, input, output);
        }
        observer.on_server_token_count(uuid);
        observer.on_terminal_at(uuid, ReplayTerminalStatus::Completed, 1_000_000);

        assert_eq!(*delegate.2.borrow(), vec![uuid]);
        assert_eq!(
            *delegate.1.borrow(),
            vec![
                (uuid, true, true),
                (uuid, true, false),
                (uuid, false, false)
            ]
        );
        assert_eq!(*delegate.0.borrow(), 0);
        let stats = sampler.borrow_mut().take(1_000_000);
        // No token event means no adaptive inference sample, not a sample with
        // fabricated zero timing/count fields.
        assert!(stats.successful_requests.is_empty());
        assert_eq!(stats.errors, 1);
    }

    /// Adaptive runs report the same post-response client ISL and visible
    /// output counts as every other run: the tee forwards both to the
    /// metrics delegate.
    #[test]
    fn post_response_token_counts_reach_the_delegate() {
        #[derive(Default)]
        struct Counts(
            RefCell<Vec<Option<usize>>>,
            RefCell<Vec<(Option<usize>, Option<usize>)>>,
        );
        impl RequestObserver for Counts {
            fn on_arrival(&self, _: Uuid, _: i64, _: usize, _: usize) {}
            fn on_admit(&self, _: Uuid, _: i64, _: usize) {}
            fn on_token(&self, _: Uuid, _: i64) {}
            fn on_input_tokens(&self, _: Uuid, input: Option<usize>) {
                self.0.borrow_mut().push(input);
            }
            fn on_visible_output_tokens(
                &self,
                _: Uuid,
                output: Option<usize>,
                reasoning: Option<usize>,
            ) {
                self.1.borrow_mut().push((output, reasoning));
            }
            fn on_terminal(&self, _: Uuid, _: ReplayTerminalStatus) {}
        }
        let sampler: SharedWindowSampler =
            Rc::new(RefCell::new(Box::new(TumblingWindowSampler::new(0))));
        let delegate = Rc::new(Counts::default());
        let observer =
            AdaptiveObserver::new(delegate.clone(), sampler, Rc::new(SimClock::new()), 0);
        let uuid = Uuid::from_u128(9);
        observer.on_arrival(uuid, 0, 3, 1);
        observer.on_input_tokens(uuid, Some(11));
        observer.on_visible_output_tokens(uuid, Some(2), None);
        assert_eq!(*delegate.0.borrow(), vec![Some(11)]);
        assert_eq!(*delegate.1.borrow(), vec![(Some(2), None)]);
    }

    #[test]
    fn empty_content_frame_reaches_the_sampler_and_anchors_ttft() {
        // The adaptive tee must forward the empty content frame, not only the
        // measurement delegate: the opener anchors TTFT and selects the
        // whole-OSL ITL divisor. Without the forward the sampler reports TTFT
        // at the first real token (50 ms) and ITL (450 - 50) / (2 - 1) = 400 ms.
        let clock = Rc::new(SimClock::new());
        let sampler: SharedWindowSampler =
            Rc::new(RefCell::new(Box::new(TumblingWindowSampler::new(0))));
        let delegate = Rc::new(CountObserver::default());
        let observer = AdaptiveObserver::new(delegate, sampler.clone(), clock.clone(), 0);
        let uuid = Uuid::from_u128(0x269);
        observer.on_arrival(uuid, 0, 1, 2);
        observer.on_empty_content_frame(uuid, 0);
        observer.on_token(uuid, 50_000_000);
        observer.on_token(uuid, 450_000_000);
        observer.on_usage(
            uuid,
            ObservedUsage {
                completion_tokens: Some(2),
                first_content_chunk_tokens: Some(0),
                ..ObservedUsage::default()
            },
        );
        clock.advance_to(450_000_000);
        observer.on_terminal_at(uuid, ReplayTerminalStatus::Completed, 450_000_000);

        let stats = sampler.borrow_mut().take(1_000_000_000);
        assert_eq!(stats.completed(), 1);
        assert_eq!(stats.successful_requests[0].ttft_ns, Some(0));
        assert_eq!(
            stats.successful_requests[0].inter_token_latency_ns,
            Some(225_000_000.0)
        );
    }

    #[test]
    fn forwards_and_joins_relative_token_times_on_the_clock_timeline() {
        let clock = Rc::new(SimClock::new());
        let sampler: SharedWindowSampler =
            Rc::new(RefCell::new(Box::new(TumblingWindowSampler::new(100))));
        let delegate = Rc::new(CountObserver::default());
        let observer = AdaptiveObserver::new(delegate.clone(), sampler.clone(), clock.clone(), 100);
        let uuid = Uuid::new_v4();
        observer.on_arrival(uuid, 0, 1, 2);
        observer.on_token(uuid, 1000000);
        clock.advance_to(2_000_100);
        observer.on_terminal(uuid, ReplayTerminalStatus::Completed);
        let stats = sampler.borrow_mut().take(clock.now_ns());
        assert_eq!(*delegate.0.borrow(), 1);
        assert_eq!(stats.successful_requests[0].ttft_ns, Some(1_000_000));
        assert_eq!(stats.successful_requests[0].request_latency_ns, 1_000_000);
    }

    #[test]
    fn counted_output_frame_does_not_create_an_adaptive_itl() {
        let clock = Rc::new(SimClock::new());
        let sampler: SharedWindowSampler =
            Rc::new(RefCell::new(Box::new(TumblingWindowSampler::new(0))));
        let delegate = Rc::new(CountObserver::default());
        let observer = AdaptiveObserver::new(delegate, sampler.clone(), clock.clone(), 0);
        let uuid = Uuid::new_v4();
        observer.on_arrival(uuid, 0, 1, 3);
        observer.on_output_tokens(uuid, 1_000_000, 3);
        observer.on_usage(
            uuid,
            ObservedUsage {
                prompt_tokens: Some(1),
                completion_tokens: Some(3),
                ..ObservedUsage::default()
            },
        );
        clock.advance_to(2_000_000);
        observer.on_terminal(uuid, ReplayTerminalStatus::Completed);

        let stats = sampler.borrow_mut().take(clock.now_ns());
        assert_eq!(stats.successful_requests[0].output_sequence_length, Some(3));
        assert_eq!(stats.successful_requests[0].inter_token_latency_ns, None);
    }

    #[test]
    fn classified_tokens_are_forwarded_and_sampled_exactly_once() {
        let clock = Rc::new(SimClock::new());
        let sampler: SharedWindowSampler =
            Rc::new(RefCell::new(Box::new(TumblingWindowSampler::new(0))));
        let delegate = Rc::new(CountObserver::default());
        let observer = AdaptiveObserver::new(delegate.clone(), sampler.clone(), clock.clone(), 0);
        let uuid = Uuid::new_v4();
        observer.on_arrival(uuid, 0, 1, 1);
        observer.on_classified_token(uuid, 1000000, ObservedTokenKind::Reasoning);
        observer.on_usage(
            uuid,
            ObservedUsage {
                prompt_tokens: Some(1),
                completion_tokens: Some(1),
                ..ObservedUsage::default()
            },
        );
        clock.advance_to(2_000_000);
        observer.on_terminal(uuid, ReplayTerminalStatus::Completed);

        let stats = sampler.borrow_mut().take(clock.now_ns());
        assert_eq!(*delegate.0.borrow(), 1);
        assert_eq!(stats.successful_requests[0].output_sequence_length, Some(1));
        assert_eq!(stats.successful_requests[0].ttft_ns, Some(1_000_000));
    }

    #[test]
    fn terminal_timestamp_reaches_the_collector_through_the_adaptive_wrapper() {
        let clock = Rc::new(SimClock::new());
        let sampler: SharedWindowSampler =
            Rc::new(RefCell::new(Box::new(TumblingWindowSampler::new(0))));
        let delegate = Rc::new(CollectorObserver::new(false));
        let observer = AdaptiveObserver::new(delegate.clone(), sampler, clock, 0);
        let uuid = Uuid::from_u128(3);

        observer.on_arrival(uuid, 0, 8, 1);
        observer.on_admit(uuid, 1_000_000, 0);
        observer.on_token(uuid, 10_000_000);
        observer.on_terminal_at(uuid, ReplayTerminalStatus::Completed, 15_000_000);

        assert_eq!(delegate.finish(15.0).throughput.duration_ms, 15.0);
    }
}
