// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tumbling returned-request windows.
//!
//! The sampler works as follows: token observations
//! are joined to a request by id, successful requests enter the window only at
//! terminal return, and [`take`](WindowSampler::take) resets completed-window
//! aggregates while retaining still-in-flight request state.

use aiperf_core::model::exchange::dispatch::ObservedRequestScalars;
use aiperf_core::model::exchange::dispatch::ObservedUsage;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::metrics::RecordIngest;
use aiperf_core::model::metrics::itl::decode_tokens_after_explicit_empty_first_chunk;
use aiperf_core::model::metrics::itl::decode_tokens_after_first_chunk;
use rustc_hash::FxHashMap;
use uuid::Uuid;

/// Per-request inputs used by quality-filtered goodput.
#[derive(Clone, Debug, PartialEq)]
pub struct RequestSample {
    /// Request-start through last meaningful token latency in nanoseconds.
    pub request_latency_ns: i64,
    /// Time to first token in nanoseconds, when a token was observed.
    pub ttft_ns: Option<i64>,
    /// Mean inter-token latency in nanoseconds over the authoritative completion
    /// count after the first content chunk, falling back to OSL minus one when
    /// that chunk's count is unavailable or inconsistent. Present only when more
    /// than one token frame was observed and usage reported multiple tokens.
    pub inter_token_latency_ns: Option<f64>,
    /// Authoritative completion-token count, when endpoint usage was returned.
    pub output_sequence_length: Option<usize>,
}

impl RequestSample {
    /// Project native operation observations without waiting for report enrichment.
    ///
    /// `started_ns` is the original effective admission/request start on the
    /// absolute clock timeline. Native scalar timestamps are RUN-relative; only
    /// token timestamps are lifted here, using the run origin, never a phase
    /// origin. The caller retains request identity, exclusions and single-feed
    /// selection, and classifies a completed return without token timing as an error.
    pub fn from_request_scalars(
        started_ns: i64,
        run_origin_ns: i64,
        observations: &ObservedRequestScalars,
    ) -> Option<Self> {
        let first_ns = observations.first_token_ns?;
        Some(Self::from_observed_tokens(
            started_ns,
            run_origin_ns.saturating_add(first_ns),
            run_origin_ns.saturating_add(observations.last_token_ns.unwrap_or(first_ns)),
            observations.token_frame_count,
            observations.usage.completion_tokens,
            observations
                .usage
                .first_content_chunk_tokens
                .map(|count| count as u64),
            observations.first_content_chunk_explicit_empty,
        ))
    }

    /// Derive a successful sample from observed token-frame timing and endpoint usage.
    ///
    /// All timestamps share one clock timeline. `started_ns` is backend admission,
    /// or request start when admission is unavailable. `output_sequence_length`
    /// is server completion usage, never a client count or requested length.
    /// The caller owns terminal classification and window membership.
    ///
    /// `first_content_chunk_explicit_empty` marks an `allow_empty_content`
    /// opener that anchored TTFT without delivering a token: the divisor is then
    /// the whole OSL, exactly as the oracle's `_decode_token_count` does. Every
    /// other shape keeps the first-chunk-aware `OSL - 1` fallback.
    pub fn from_observed_tokens(
        started_ns: i64,
        first_ns: i64,
        last_ns: i64,
        token_frame_count: usize,
        output_sequence_length: Option<usize>,
        first_content_chunk_tokens: Option<u64>,
        first_content_chunk_explicit_empty: bool,
    ) -> Self {
        let inter_token_latency_ns = output_sequence_length
            .filter(|_| token_frame_count > 1)
            .and_then(|count| {
                if first_content_chunk_explicit_empty {
                    decode_tokens_after_explicit_empty_first_chunk(count as u64)
                } else {
                    decode_tokens_after_first_chunk(count as u64, first_content_chunk_tokens)
                }
            })
            .map(|count| last_ns.saturating_sub(first_ns).max(0) as f64 / count as f64);
        Self {
            request_latency_ns: last_ns.saturating_sub(started_ns).max(0),
            ttft_ns: Some(first_ns.saturating_sub(started_ns).max(0)),
            inter_token_latency_ns,
            output_sequence_length,
        }
    }
}

/// One non-overlapping adaptive assessment window.
#[derive(Clone, Debug, PartialEq)]
pub struct WindowStats {
    /// Successful requests returned during the window.
    pub successful_requests: Vec<RequestSample>,
    /// Failed or rejected requests returned during the window, plus any
    /// nominally completed return that carried no meaningful token timing.
    pub errors: usize,
    /// Cancelled requests returned during the window.
    pub cancelled: usize,
    /// Window duration in seconds on the injected clock.
    pub elapsed_sec: f64,
    /// Inclusive window start on the injected clock's nanosecond timeline.
    pub start_ns: i64,
    /// Window end on the injected clock's nanosecond timeline.
    pub end_ns: i64,
}

impl WindowStats {
    /// Build an empty window spanning `start_ns..end_ns`.
    pub fn empty(start_ns: i64, end_ns: i64) -> Self {
        Self {
            successful_requests: Vec::new(),
            errors: 0,
            cancelled: 0,
            elapsed_sec: elapsed_seconds(start_ns, end_ns),
            start_ns,
            end_ns,
        }
    }

    /// Successful request-latency samples in nanoseconds.
    pub fn latency_samples(&self) -> Vec<f64> {
        self.successful_requests
            .iter()
            .map(|sample| sample.request_latency_ns as f64)
            .collect()
    }

    /// Successful TTFT samples in nanoseconds.
    pub fn ttft_samples(&self) -> Vec<f64> {
        self.successful_requests
            .iter()
            .filter_map(|sample| sample.ttft_ns.map(|value| value as f64))
            .collect()
    }

    /// Successful mean-ITL samples in nanoseconds.
    pub fn itl_samples(&self) -> Vec<f64> {
        self.successful_requests
            .iter()
            .filter_map(|sample| sample.inter_token_latency_ns)
            .collect()
    }

    /// Successful output sequence lengths for requests with an observed count.
    pub fn output_sequence_lengths(&self) -> impl Iterator<Item = usize> + '_ {
        self.successful_requests
            .iter()
            .filter_map(|sample| sample.output_sequence_length)
    }

    /// Successful request count.
    pub fn completed(&self) -> usize {
        self.successful_requests.len()
    }

    /// All returned trials, including failures and cancellations.
    pub fn total(&self) -> usize {
        self.completed() + self.errors + self.cancelled
    }

    /// Completed-request throughput in requests per second.
    pub fn throughput(&self) -> f64 {
        if self.elapsed_sec <= 0.0 {
            0.0
        } else {
            self.completed() as f64 / self.elapsed_sec
        }
    }

    /// Observed output-token throughput in tokens per second.
    pub fn output_token_throughput(&self) -> f64 {
        if self.elapsed_sec <= 0.0 {
            0.0
        } else {
            self.output_sequence_lengths().sum::<usize>() as f64 / self.elapsed_sec
        }
    }
}

/// Accumulates request lifecycle observations and snapshots tumbling windows.
///
/// Implementations are intentionally single-loop objects. Callers typically
/// store one behind `Rc<RefCell<Box<dyn WindowSampler>>>`; no lock is needed.
pub trait WindowSampler {
    /// Ingest one already-terminal native request record.
    ///
    /// Worker-local backends use this path after returning immutable records to
    /// the coordinator; callback-oriented transports use the lifecycle methods
    /// below. Implementations must preserve identical classification and
    /// latency formulas across both inputs.
    fn on_record(&mut self, record: &RecordIngest);
    /// Ingest one operation-terminal sample independently of report readiness.
    ///
    /// `request_started_ns` is the original request start, not its admission or
    /// report-completion time, on the sampler's clock timeline. The caller owns
    /// UUID deduplication, overflow exclusions and callback/record/sample feed
    /// selection. A completed return without a sample counts as an error.
    fn on_sample(
        &mut self,
        request_started_ns: i64,
        status: ReplayTerminalStatus,
        sample: Option<RequestSample>,
    );
    /// Record the request's arrival on the clock timeline.
    fn on_arrival(&mut self, uuid: Uuid, at_ns: i64);
    /// Replace the provisional arrival start with transport/backend admission.
    /// The default preserves samplers whose source does not expose admission.
    fn on_admit(&mut self, _uuid: Uuid, _at_ns: i64) {}
    /// Record one non-empty output-token delta on the clock timeline.
    fn on_token(&mut self, uuid: Uuid, at_ns: i64);
    /// Record one content-bearing frame that delivered no new tokens.
    ///
    /// The transport reports these for the deduplicated Responses
    /// `output_text.done` placeholder and, under the chat `allow_empty_content`
    /// opt-in, for an explicit empty content or reasoning chunk. A zero-token
    /// frame that arrives before any token is that opt-in opener: it anchors
    /// TTFT and marks the request's explicit-empty first chunk, so the ITL
    /// divisor is the whole OSL. Later zero-token frames only extend the frame
    /// sequence, exactly as the retained record's `TokenEmission` trace does.
    ///
    /// The default preserves samplers whose source does not expose empty
    /// content frames.
    fn on_empty_content_frame(&mut self, _uuid: Uuid, _at_ns: i64) {}
    /// Record authoritative endpoint usage for a request, when available.
    fn on_usage(&mut self, _uuid: Uuid, _usage: ObservedUsage) {}
    /// Record terminal return and classify it into the current window.
    fn on_terminal(&mut self, uuid: Uuid, status: ReplayTerminalStatus, at_ns: i64);
    /// Ignore future terminal records whose original request start predates `at_ns`.
    fn ignore_records_started_before(&mut self, _at_ns: i64) {}
    /// Snapshot and reset the completed portion of the current window.
    fn take(&mut self, end_ns: i64) -> WindowStats;
}

/// Join state for one in-flight request.
///
/// Terminal conversion reads only the first token instant, the last token
/// instant, and the frame count, so this keeps those three aggregates instead
/// of a per-token timestamp list: [`on_token`](WindowSampler::on_token) runs
/// once per token frame of every request, and retaining every instant would
/// reallocate a growing `Vec` for no additional observable state.
#[derive(Debug)]
struct InFlightRequest {
    request_started_ns: i64,
    started_ns: i64,
    /// First observed token instant in nanoseconds, when a token was observed.
    first_token_ns: Option<i64>,
    /// Most recent observed token instant in nanoseconds.
    last_token_ns: i64,
    /// Number of observed token frames.
    token_frame_count: usize,
    output_sequence_length: Option<usize>,
    first_content_chunk_tokens: Option<usize>,
    /// The first content-bearing frame was the chat `allow_empty_content`
    /// opener, so the ITL divisor is the whole OSL rather than `OSL - 1`.
    first_content_chunk_explicit_empty: bool,
}

/// Default single-loop [`WindowSampler`] implementation.
#[derive(Debug)]
pub struct TumblingWindowSampler {
    window_started_at_ns: i64,
    in_flight: FxHashMap<Uuid, InFlightRequest>,
    completed: Vec<RequestSample>,
    errors: usize,
    cancelled: usize,
    ignore_started_before_ns: Option<i64>,
}

impl TumblingWindowSampler {
    /// Start a sampler whose first window begins at `start_ns`.
    pub fn new(start_ns: i64) -> Self {
        Self {
            window_started_at_ns: start_ns,
            in_flight: FxHashMap::default(),
            completed: Vec::new(),
            errors: 0,
            cancelled: 0,
            ignore_started_before_ns: None,
        }
    }

    /// Number of request lifecycles currently awaiting terminal return.
    pub fn in_flight(&self) -> usize {
        self.in_flight.len()
    }

    /// Ingest one already-terminal native request record.
    ///
    /// Thread-per-core graph workers finalize native records before returning
    /// a trace. The coordinator can feed those records directly without
    /// replaying a synthetic callback sequence or sharing a mutable sampler
    /// across worker threads. Formulas match the ordinary observer path:
    /// admission is the latency origin, meaningful token timestamps determine
    /// TTFT/request latency, and endpoint usage owns OSL/ITL reconciliation.
    pub fn process_record(&mut self, record: &RecordIngest) {
        self.on_record(record);
    }

    fn should_ignore_started_at(&self, started_ns: i64) -> bool {
        self.ignore_started_before_ns
            .is_some_and(|cutoff| started_ns < cutoff)
    }
}

impl WindowSampler for TumblingWindowSampler {
    fn on_record(&mut self, record: &RecordIngest) {
        if self.should_ignore_started_at(record.start_ns) {
            return;
        }
        let status = if record.canceled {
            ReplayTerminalStatus::Canceled
        } else if record.errored {
            ReplayTerminalStatus::Failed
        } else {
            ReplayTerminalStatus::Completed
        };
        let sample = (status == ReplayTerminalStatus::Completed)
            .then(|| {
                let first = record.first_token_ns?;
                Some(RequestSample::from_observed_tokens(
                    record.admit_ns.unwrap_or(record.start_ns),
                    first,
                    record.last_token_ns.unwrap_or(first),
                    record.token_frame_count as usize,
                    record.usage.completion_tokens.and_then(count_to_usize),
                    record.tokens.first_content_chunk_tokens,
                    record.tokens.first_content_chunk_explicit_empty,
                ))
            })
            .flatten();
        self.on_sample(record.start_ns, status, sample);
    }

    fn on_sample(
        &mut self,
        request_started_ns: i64,
        status: ReplayTerminalStatus,
        sample: Option<RequestSample>,
    ) {
        if self.should_ignore_started_at(request_started_ns) {
            return;
        }
        match status {
            ReplayTerminalStatus::Completed => match sample {
                Some(sample) => self.completed.push(sample),
                None => self.errors += 1,
            },
            ReplayTerminalStatus::Canceled => self.cancelled += 1,
            ReplayTerminalStatus::Rejected | ReplayTerminalStatus::Failed => self.errors += 1,
        }
    }

    fn on_arrival(&mut self, uuid: Uuid, at_ns: i64) {
        self.in_flight.insert(
            uuid,
            InFlightRequest {
                request_started_ns: at_ns,
                started_ns: at_ns,
                first_token_ns: None,
                last_token_ns: at_ns,
                token_frame_count: 0,
                output_sequence_length: None,
                first_content_chunk_tokens: None,
                first_content_chunk_explicit_empty: false,
            },
        );
    }

    fn on_admit(&mut self, uuid: Uuid, at_ns: i64) {
        if let Some(request) = self.in_flight.get_mut(&uuid) {
            request.started_ns = at_ns;
        }
    }

    fn on_token(&mut self, uuid: Uuid, at_ns: i64) {
        if let Some(request) = self.in_flight.get_mut(&uuid) {
            if request.first_token_ns.is_none() {
                request.first_token_ns = Some(at_ns);
            }
            request.last_token_ns = at_ns;
            request.token_frame_count += 1;
        }
    }

    fn on_empty_content_frame(&mut self, uuid: Uuid, at_ns: i64) {
        if let Some(request) = self.in_flight.get_mut(&uuid) {
            // A zero-token frame before any other content frame is the opted-in
            // explicit empty first chunk: the Responses done placeholder always
            // follows streamed deltas, so it can never be first. Latch the
            // oracle's ITL-divisor signal and anchor TTFT here, where the
            // request has no content timing yet.
            if request.first_token_ns.is_none() {
                request.first_content_chunk_explicit_empty = true;
                request.first_token_ns = Some(at_ns);
            }
            request.last_token_ns = at_ns;
            request.token_frame_count += 1;
        }
    }

    fn on_usage(&mut self, uuid: Uuid, usage: ObservedUsage) {
        if let Some(request) = self.in_flight.get_mut(&uuid) {
            request.output_sequence_length = usage.completion_tokens.and_then(count_to_usize);
            request.first_content_chunk_tokens =
                usage.first_content_chunk_tokens.and_then(count_to_usize);
        }
    }

    fn on_terminal(&mut self, uuid: Uuid, status: ReplayTerminalStatus, _at_ns: i64) {
        let request = self.in_flight.remove(&uuid);
        if request
            .as_ref()
            .is_some_and(|request| self.should_ignore_started_at(request.request_started_ns))
        {
            return;
        }
        match status {
            ReplayTerminalStatus::Completed => {
                let Some(request) = request else {
                    self.errors += 1;
                    return;
                };
                let Some(first) = request.first_token_ns else {
                    // A completed response without token timing is an error;
                    // role, usage, and finish frames alone are not a successful
                    // inference sample.
                    self.errors += 1;
                    return;
                };
                self.completed.push(RequestSample::from_observed_tokens(
                    request.started_ns,
                    first,
                    request.last_token_ns,
                    request.token_frame_count,
                    request.output_sequence_length,
                    request.first_content_chunk_tokens.map(|value| value as u64),
                    request.first_content_chunk_explicit_empty,
                ));
            }
            ReplayTerminalStatus::Canceled => self.cancelled += 1,
            ReplayTerminalStatus::Rejected | ReplayTerminalStatus::Failed => self.errors += 1,
        }
    }

    fn ignore_records_started_before(&mut self, at_ns: i64) {
        self.ignore_started_before_ns = Some(at_ns);
    }

    fn take(&mut self, end_ns: i64) -> WindowStats {
        let start_ns = self.window_started_at_ns;
        self.window_started_at_ns = end_ns;
        let successful_requests = std::mem::take(&mut self.completed);
        // Hand the peak window's sample capacity back to the accumulator so a
        // steady run does not regrow this buffer from zero on every assessment
        // tick. One buffer is retained, bounded by the busiest window.
        self.completed = Vec::with_capacity(successful_requests.capacity());
        WindowStats {
            successful_requests,
            errors: std::mem::take(&mut self.errors),
            cancelled: std::mem::take(&mut self.cancelled),
            elapsed_sec: elapsed_seconds(start_ns, end_ns),
            start_ns,
            end_ns,
        }
    }
}

fn elapsed_seconds(start_ns: i64, end_ns: i64) -> f64 {
    end_ns.saturating_sub(start_ns).max(0) as f64 / 1_000_000_000.0
}

fn count_to_usize<T>(value: T) -> Option<usize>
where
    T: TryInto<usize>,
{
    value.try_into().ok()
}

#[cfg(test)]
use aiperf_test_support::isolation;

#[cfg(test)]
mod tests {
    use aiperf_core::model::metrics::Phase;

    use super::*;

    #[test]
    fn joins_tokens_to_terminal_and_resets_only_completed_window_state() {
        let mut sampler = TumblingWindowSampler::new(0);
        let completed = Uuid::new_v4();
        let spanning = Uuid::new_v4();
        sampler.on_arrival(completed, 10);
        sampler.on_token(completed, 20);
        sampler.on_token(completed, 30);
        sampler.on_usage(
            completed,
            ObservedUsage {
                prompt_tokens: Some(3),
                completion_tokens: Some(5),
                first_content_chunk_tokens: Some(3),
                ..ObservedUsage::default()
            },
        );
        sampler.on_arrival(spanning, 40);
        sampler.on_token(spanning, 50);
        sampler.on_terminal(completed, ReplayTerminalStatus::Completed, 40);

        let first = sampler.take(1_000_000_000);
        assert_eq!(first.completed(), 1);
        assert_eq!(first.successful_requests[0].request_latency_ns, 20);
        assert_eq!(first.successful_requests[0].ttft_ns, Some(10));
        assert_eq!(
            first.successful_requests[0].inter_token_latency_ns,
            Some(5.0)
        );
        assert_eq!(first.successful_requests[0].output_sequence_length, Some(5));
        assert_eq!(
            sampler.in_flight(),
            1,
            "in-flight joins survive a window take"
        );

        sampler.on_terminal(spanning, ReplayTerminalStatus::Completed, 60);
        let second = sampler.take(2_000_000_000);
        assert_eq!(second.completed(), 1);
        assert_eq!(second.successful_requests[0].ttft_ns, Some(10));
        assert_eq!(second.successful_requests[0].inter_token_latency_ns, None);
        assert_eq!(second.successful_requests[0].output_sequence_length, None);
        assert_eq!(second.elapsed_sec, 1.0);
    }

    #[test]
    fn rates_include_failed_and_cancelled_attempts_in_the_total() {
        let stats = WindowStats {
            successful_requests: vec![RequestSample {
                request_latency_ns: 10,
                ttft_ns: None,
                inter_token_latency_ns: None,
                output_sequence_length: Some(8),
            }],
            errors: 1,
            cancelled: 2,
            elapsed_sec: 2.0,
            start_ns: 0,
            end_ns: 2_000_000_000,
        };
        assert_eq!(stats.total(), 4);
        assert_eq!(stats.throughput(), 0.5);
        assert_eq!(stats.output_token_throughput(), 4.0);
    }

    #[test]
    fn errored_and_cancelled_returns_drop_partial_token_joins() {
        let mut sampler = TumblingWindowSampler::new(0);
        let failed = Uuid::new_v4();
        let cancelled = Uuid::new_v4();
        sampler.on_arrival(failed, 0);
        sampler.on_token(failed, 10);
        sampler.on_terminal(failed, ReplayTerminalStatus::Failed, 20);
        sampler.on_arrival(cancelled, 0);
        sampler.on_token(cancelled, 10);
        sampler.on_terminal(cancelled, ReplayTerminalStatus::Canceled, 20);
        let stats = sampler.take(100);
        assert!(stats.successful_requests.is_empty());
        assert_eq!(stats.errors, 1);
        assert_eq!(stats.cancelled, 1);
        assert_eq!(stats.total(), 2);
        assert_eq!(sampler.in_flight(), 0);
    }

    #[test]
    fn completed_response_without_meaningful_tokens_is_an_error() {
        let mut sampler = TumblingWindowSampler::new(0);
        let uuid = Uuid::new_v4();
        sampler.on_arrival(uuid, 10);
        sampler.on_terminal(uuid, ReplayTerminalStatus::Completed, 20);

        let stats = sampler.take(100);
        assert!(stats.successful_requests.is_empty());
        assert_eq!(stats.errors, 1);
        assert_eq!(stats.total(), 1);
    }

    #[test]
    fn admission_replaces_arrival_as_the_latency_origin() {
        let mut sampler = TumblingWindowSampler::new(0);
        let uuid = Uuid::new_v4();
        sampler.on_arrival(uuid, 10);
        sampler.on_admit(uuid, 20);
        sampler.on_token(uuid, 30);
        sampler.on_terminal(uuid, ReplayTerminalStatus::Completed, 40);

        let stats = sampler.take(100);
        assert_eq!(stats.successful_requests[0].ttft_ns, Some(10));
        assert_eq!(stats.successful_requests[0].request_latency_ns, 10);
    }

    #[test]
    fn ignores_pre_sustain_terminal_records_by_request_start() {
        let mut sampler = TumblingWindowSampler::new(0);
        let pre_sustain = Uuid::new_v4();
        sampler.on_arrival(pre_sustain, 10);
        sampler.on_admit(pre_sustain, 16);
        sampler.on_token(pre_sustain, 20);
        sampler.ignore_records_started_before(15);
        sampler.on_terminal(pre_sustain, ReplayTerminalStatus::Completed, 30);

        let post_sustain = Uuid::new_v4();
        sampler.on_arrival(post_sustain, 15);
        sampler.on_token(post_sustain, 25);
        sampler.on_terminal(post_sustain, ReplayTerminalStatus::Completed, 35);

        let stats = sampler.take(100);
        assert_eq!(stats.completed(), 1);
        assert_eq!(stats.errors, 0);
        assert_eq!(stats.total(), 1);
        assert_eq!(sampler.in_flight(), 0);
        assert_eq!(stats.successful_requests[0].request_latency_ns, 10);
    }

    #[test]
    fn ignores_pre_sustain_native_records_by_request_start() {
        let mut sampler = TumblingWindowSampler::new(0);
        sampler.ignore_records_started_before(15);

        let mut ignored = RecordIngest::minimal(10, 50, Phase::Profiling);
        ignored.first_token_ns = Some(20);
        ignored.last_token_ns = Some(20);
        ignored.token_frame_count = 1;
        sampler.process_record(&ignored);

        let mut kept = RecordIngest::minimal(15, 50, Phase::Profiling);
        kept.first_token_ns = Some(25);
        kept.last_token_ns = Some(25);
        kept.token_frame_count = 1;
        sampler.process_record(&kept);

        let stats = sampler.take(100);
        assert_eq!(stats.completed(), 1);
        assert_eq!(stats.errors, 0);
        assert_eq!(stats.total(), 1);
        assert_eq!(sampler.in_flight(), 0);
        assert_eq!(stats.successful_requests[0].request_latency_ns, 10);
    }

    #[test]
    fn observed_token_samples_preserve_count_and_timing_rules() {
        for (frames, output, first_chunk, expected_itl) in [
            (1, Some(5), Some(3), None),
            (2, None, None, None),
            (2, Some(0), None, None),
            (2, Some(1), None, None),
            (2, Some(5), None, Some(2.5)),
            (2, Some(5), Some(1), Some(2.5)),
            (2, Some(5), Some(3), Some(5.0)),
        ] {
            assert_eq!(
                RequestSample::from_observed_tokens(20, 30, 40, frames, output, first_chunk, false,),
                RequestSample {
                    request_latency_ns: 20,
                    ttft_ns: Some(10),
                    inter_token_latency_ns: expected_itl,
                    output_sequence_length: output,
                }
            );
        }
        let inverted = RequestSample::from_observed_tokens(20, 10, 5, 2, Some(5), None, false);
        assert_eq!(inverted.request_latency_ns, 0);
        assert_eq!(inverted.ttft_ns, Some(0));
        assert_eq!(inverted.inter_token_latency_ns, Some(0.0));
        let saturated =
            RequestSample::from_observed_tokens(i64::MIN, i64::MAX, i64::MAX, 1, None, None, false);
        assert_eq!(saturated.request_latency_ns, i64::MAX);
        assert_eq!(saturated.ttft_ns, Some(i64::MAX));
        assert_eq!(saturated.inter_token_latency_ns, None);
    }

    #[test]
    fn scalar_samples_match_native_and_callback_formulas_with_run_origin() {
        let origin = 1_000;
        for (completion_tokens, first_chunk) in [
            (None, None),
            (Some(0), None),
            (Some(1), None),
            (Some(5), None),
            (Some(5), Some(3)),
        ] {
            for frames in [1, 2] {
                for (first, last) in [(30, Some(40)), (30, None), (40, Some(30)), (-5, Some(10))] {
                    let observations = ObservedRequestScalars {
                        credit_issued_ns: 10,
                        dispatch_start_ns: Some(20),
                        first_token_ns: Some(first),
                        last_token_ns: if frames == 1 { Some(first) } else { last },
                        token_frame_count: frames,
                        usage: ObservedUsage {
                            completion_tokens,
                            first_content_chunk_tokens: first_chunk,
                            ..ObservedUsage::default()
                        },
                        first_content_chunk_explicit_empty: false,
                    };
                    let mut scalar = TumblingWindowSampler::new(origin);
                    scalar.on_sample(
                        origin + 10,
                        ReplayTerminalStatus::Completed,
                        RequestSample::from_request_scalars(origin + 20, origin, &observations),
                    );

                    let mut native = TumblingWindowSampler::new(origin);
                    let mut record =
                        RecordIngest::minimal(origin + 10, origin + 90, Phase::Profiling);
                    record.admit_ns = Some(origin + 20);
                    record.first_token_ns = Some(origin + first);
                    record.last_token_ns = observations.last_token_ns.map(|at| origin + at);
                    record.token_frame_count = frames as u32;
                    record.usage.completion_tokens = completion_tokens.map(|count| count as u64);
                    record.tokens.first_content_chunk_tokens =
                        first_chunk.map(|count| count as u64);
                    record.tokens.output = Some(999);
                    native.on_record(&record);

                    let mut callbacks = TumblingWindowSampler::new(origin);
                    let uuid = Uuid::from_u128(1);
                    callbacks.on_arrival(uuid, origin + 10);
                    callbacks.on_admit(uuid, origin + 20);
                    callbacks.on_token(uuid, origin + first);
                    if frames > 1 {
                        callbacks.on_token(uuid, origin + last.unwrap_or(first));
                    }
                    callbacks.on_usage(uuid, observations.usage);
                    callbacks.on_terminal(uuid, ReplayTerminalStatus::Completed, origin + 90);
                    let expected = native.take(origin + 100);
                    assert_eq!(scalar.take(origin + 100), expected);
                    assert_eq!(callbacks.take(origin + 100), expected);
                }
            }
        }
    }

    #[test]
    fn scalar_samples_preserve_full_width_server_usage_and_frame_count() {
        let Some(frames) = (u32::MAX as usize).checked_add(1) else {
            return;
        };
        let output = frames + 8;
        let observations = ObservedRequestScalars {
            credit_issued_ns: 10,
            dispatch_start_ns: Some(20),
            first_token_ns: Some(30),
            last_token_ns: Some(40),
            token_frame_count: frames,
            usage: ObservedUsage {
                completion_tokens: Some(output),
                first_content_chunk_tokens: Some(output - 2),
                ..ObservedUsage::default()
            },
            first_content_chunk_explicit_empty: false,
        };
        let sample = RequestSample::from_request_scalars(1_020, 1_000, &observations).unwrap();
        assert_eq!(sample.request_latency_ns, 20);
        assert_eq!(sample.ttft_ns, Some(10));
        assert_eq!(sample.inter_token_latency_ns, Some(5.0));
        assert_eq!(sample.output_sequence_length, Some(output));
    }

    #[test]
    fn scalar_terminal_classification_does_not_require_report_counts() {
        let observations = ObservedRequestScalars {
            credit_issued_ns: 10,
            dispatch_start_ns: None,
            first_token_ns: None,
            last_token_ns: None,
            token_frame_count: 0,
            usage: ObservedUsage {
                completion_tokens: Some(99),
                ..ObservedUsage::default()
            },
            first_content_chunk_explicit_empty: false,
        };
        let sample = RequestSample::from_request_scalars(1_010, 1_000, &observations);
        assert_eq!(sample, None, "usage alone is not meaningful token timing");
        let mut sampler = TumblingWindowSampler::new(1_000);
        for status in [
            ReplayTerminalStatus::Completed,
            ReplayTerminalStatus::Failed,
            ReplayTerminalStatus::Rejected,
            ReplayTerminalStatus::Canceled,
        ] {
            sampler.on_sample(1_010, status, sample.clone());
        }
        let stats = sampler.take(1_100);
        assert_eq!(stats.completed(), 0);
        assert_eq!(stats.errors, 3);
        assert_eq!(stats.cancelled, 1);
        assert_eq!(sampler.in_flight(), 0);
    }

    #[test]
    fn scalar_samples_keep_original_start_cutoff_and_operation_window() {
        let observations = ObservedRequestScalars {
            credit_issued_ns: 10,
            dispatch_start_ns: Some(20),
            first_token_ns: Some(30),
            last_token_ns: Some(40),
            token_frame_count: 2,
            usage: ObservedUsage::default(),
            first_content_chunk_explicit_empty: false,
        };
        let mut sampler = TumblingWindowSampler::new(1_000);
        sampler.ignore_records_started_before(1_015);
        assert_eq!(sampler.take(1_025).total(), 0);
        let sample = RequestSample::from_request_scalars(1_020, 1_000, &observations);
        for status in [
            ReplayTerminalStatus::Completed,
            ReplayTerminalStatus::Failed,
            ReplayTerminalStatus::Canceled,
        ] {
            sampler.on_sample(1_010, status, sample.clone());
        }
        sampler.on_sample(1_015, ReplayTerminalStatus::Completed, sample);
        let operation_window = sampler.take(1_050);
        assert_eq!(operation_window.start_ns, 1_025);
        assert_eq!(operation_window.completed(), 1);
        assert_eq!(operation_window.errors, 0);
        assert_eq!(operation_window.cancelled, 0);
        assert_eq!(operation_window.successful_requests[0].ttft_ns, Some(10));
        assert_eq!(
            operation_window.successful_requests[0].request_latency_ns,
            20
        );
        // Report enrichment may finish in a later window; it is not a second
        // sampler input. Feed selection and UUID dedup remain the caller's job.
        assert_eq!(sampler.take(2_000).total(), 0);
    }

    #[test]
    fn scalar_samples_use_explicit_effective_start_and_saturating_run_conversion() {
        let observations = ObservedRequestScalars {
            credit_issued_ns: 10,
            dispatch_start_ns: Some(20),
            first_token_ns: Some(30),
            last_token_ns: Some(40),
            token_frame_count: 2,
            usage: ObservedUsage::default(),
            first_content_chunk_explicit_empty: false,
        };
        let admission = RequestSample::from_request_scalars(1_020, 1_000, &observations).unwrap();
        let request_start =
            RequestSample::from_request_scalars(1_010, 1_000, &observations).unwrap();
        assert_eq!(admission.ttft_ns, Some(10));
        assert_eq!(request_start.ttft_ns, Some(20));
        assert_eq!(request_start.request_latency_ns, 30);
        let saturated = RequestSample::from_request_scalars(0, i64::MAX, &observations).unwrap();
        assert_eq!(saturated.ttft_ns, Some(i64::MAX));
        assert_eq!(saturated.request_latency_ns, i64::MAX);
        let negative = ObservedRequestScalars {
            first_token_ns: Some(-30),
            last_token_ns: Some(-20),
            ..observations
        };
        let saturated = RequestSample::from_request_scalars(i64::MIN, i64::MIN, &negative).unwrap();
        assert_eq!(saturated.ttft_ns, Some(0));
        assert_eq!(saturated.request_latency_ns, 0);
    }

    #[test]
    fn native_and_callback_samples_match_without_client_token_authority() {
        for (completion_tokens, first_chunk) in [
            (None, None),
            (Some(0_u64), None),
            (Some(1), None),
            (Some(5), None),
            (Some(5), Some(3_u64)),
        ] {
            for frames in [1, 2] {
                for (first, last) in [(30, Some(40)), (30, None), (40, Some(30)), (-5, Some(10))] {
                    let mut native = TumblingWindowSampler::new(0);
                    let mut callbacks = TumblingWindowSampler::new(0);
                    let mut record = RecordIngest::minimal(10, 90, Phase::Profiling);
                    record.admit_ns = Some(20);
                    record.first_token_ns = Some(first);
                    record.last_token_ns = if frames == 1 { Some(first) } else { last };
                    record.token_frame_count = frames;
                    record.usage.completion_tokens = completion_tokens;
                    record.tokens.first_content_chunk_tokens = first_chunk;
                    // Client/report counts cannot replace absent endpoint usage.
                    record.tokens.output = Some(999);
                    record.tokens.reasoning = Some(777);
                    record.tokens.requested_output = Some(555);
                    native.on_record(&record);

                    let uuid = Uuid::from_u128(1);
                    callbacks.on_arrival(uuid, 10);
                    callbacks.on_admit(uuid, 20);
                    callbacks.on_token(uuid, first);
                    if frames > 1 {
                        callbacks.on_token(uuid, last.unwrap_or(first));
                    }
                    callbacks.on_usage(
                        uuid,
                        ObservedUsage {
                            completion_tokens: completion_tokens.and_then(count_to_usize),
                            first_content_chunk_tokens: first_chunk.and_then(count_to_usize),
                            ..ObservedUsage::default()
                        },
                    );
                    callbacks.on_terminal(uuid, ReplayTerminalStatus::Completed, 90);
                    assert_eq!(native.take(100), callbacks.take(100));
                }
            }
        }
    }

    #[test]
    fn native_and_callback_without_admission_keep_distinct_start_origins() {
        for cutoff in [None, Some(15)] {
            let mut native = TumblingWindowSampler::new(0);
            let mut callbacks = TumblingWindowSampler::new(0);
            if let Some(cutoff) = cutoff {
                native.ignore_records_started_before(cutoff);
                callbacks.ignore_records_started_before(cutoff);
            }
            let mut record = RecordIngest::minimal(20, 50, Phase::Profiling);
            record.first_token_ns = Some(30);
            record.last_token_ns = Some(40);
            record.token_frame_count = 2;
            record.usage.completion_tokens = Some(5);
            native.on_record(&record);

            let uuid = Uuid::from_u128(1);
            callbacks.on_arrival(uuid, 10);
            callbacks.on_token(uuid, 30);
            callbacks.on_token(uuid, 40);
            callbacks.on_usage(
                uuid,
                ObservedUsage {
                    completion_tokens: Some(5),
                    ..ObservedUsage::default()
                },
            );
            callbacks.on_terminal(uuid, ReplayTerminalStatus::Completed, 50);
            let native_stats = native.take(100);
            let callback_stats = callbacks.take(100);
            assert_eq!(native_stats.successful_requests[0].ttft_ns, Some(10));
            assert_eq!(native_stats.successful_requests[0].request_latency_ns, 20);
            if cutoff.is_some() {
                assert_eq!(callback_stats.total(), 0);
            } else {
                assert_eq!(callback_stats.successful_requests[0].ttft_ns, Some(20));
                assert_eq!(callback_stats.successful_requests[0].request_latency_ns, 30);
                assert_eq!(
                    native_stats.successful_requests[0].inter_token_latency_ns,
                    callback_stats.successful_requests[0].inter_token_latency_ns
                );
            }
            assert_eq!(callbacks.in_flight(), 0);
        }
    }

    #[test]
    fn invalid_first_chunk_usage_keeps_osl_minus_one_fallback() {
        if isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(invalid_first_chunk_usage_keeps_osl_minus_one_fallback)
            ),
            &[],
        ) {
            return;
        }
        for first_chunk in [0, 5, 6] {
            let mut native = TumblingWindowSampler::new(0);
            let mut callbacks = TumblingWindowSampler::new(0);
            let mut record = RecordIngest::minimal(10, 50, Phase::Profiling);
            record.admit_ns = Some(20);
            record.first_token_ns = Some(30);
            record.last_token_ns = Some(40);
            record.token_frame_count = 2;
            record.usage.completion_tokens = Some(5);
            record.tokens.first_content_chunk_tokens = Some(first_chunk);
            native.on_record(&record);

            let uuid = Uuid::from_u128(1);
            callbacks.on_arrival(uuid, 10);
            callbacks.on_admit(uuid, 20);
            callbacks.on_token(uuid, 30);
            callbacks.on_token(uuid, 40);
            callbacks.on_usage(
                uuid,
                ObservedUsage {
                    completion_tokens: Some(5),
                    first_content_chunk_tokens: Some(first_chunk as usize),
                    ..ObservedUsage::default()
                },
            );
            callbacks.on_terminal(uuid, ReplayTerminalStatus::Completed, 50);
            let native_stats = native.take(100);
            assert_eq!(native_stats, callbacks.take(100));
            assert_eq!(
                native_stats.successful_requests[0].output_sequence_length,
                Some(5)
            );
            assert_eq!(
                native_stats.successful_requests[0].inter_token_latency_ns,
                Some(2.5)
            );
        }
    }

    #[test]
    fn explicit_empty_first_chunk_divides_adaptive_itl_by_the_whole_osl() {
        // `--allow-empty-content` retained an explicit empty opener: it anchored
        // TTFT without delivering a token, so every output token lies in the
        // decode window. OSL 2 over a 400 ms decode window is 200 ms per token;
        // the `OSL - 1` fallback reported 400 ms. Both adaptive inputs that
        // carry the signal -- the native scalar path and the retained record --
        // must agree, and the ordinary path must keep the fallback.
        let observations = ObservedRequestScalars {
            credit_issued_ns: 0,
            dispatch_start_ns: Some(0),
            first_token_ns: Some(0),
            last_token_ns: Some(400_000_000),
            token_frame_count: 2,
            usage: ObservedUsage {
                completion_tokens: Some(2),
                first_content_chunk_tokens: Some(0),
                ..ObservedUsage::default()
            },
            first_content_chunk_explicit_empty: true,
        };

        let scalar = RequestSample::from_request_scalars(0, 0, &observations).unwrap();
        assert_eq!(scalar.inter_token_latency_ns, Some(200_000_000.0));

        let mut sampler = TumblingWindowSampler::new(0);
        let mut record = RecordIngest::minimal(0, 400_000_000, Phase::Profiling);
        record.admit_ns = Some(0);
        record.first_token_ns = Some(0);
        record.last_token_ns = Some(400_000_000);
        record.token_frame_count = 2;
        record.usage.completion_tokens = Some(2);
        record.tokens.first_content_chunk_tokens = Some(0);
        record.tokens.first_content_chunk_explicit_empty = true;
        sampler.process_record(&record);
        let stats = sampler.take(1_000_000_000);
        assert_eq!(
            stats.successful_requests[0].inter_token_latency_ns,
            Some(200_000_000.0)
        );

        // The same shape without the latch is the ordinary path: the reported
        // first-chunk token count of 0 is inconsistent, so `OSL - 1` applies.
        let ordinary = ObservedRequestScalars {
            first_content_chunk_explicit_empty: false,
            ..observations
        };
        let ordinary_sample = RequestSample::from_request_scalars(0, 0, &ordinary).unwrap();
        assert_eq!(ordinary_sample.inter_token_latency_ns, Some(400_000_000.0));
    }

    #[test]
    fn callback_empty_content_frame_anchors_ttft_and_selects_the_whole_osl_divisor() {
        // An opted-in empty opener at 0 ms, real token frames at 50 and 450 ms,
        // OSL 2. The opener anchored TTFT without delivering a token, so every
        // output token lies in the 450 ms decode window and the divisor is the
        // whole OSL: 450 / 2 = 225 ms. A sampler that ignores the empty frame
        // loses both the opener timestamp and the latch and reports
        // (450 - 50) / (2 - 1) = 400 ms.
        let mut sampler = TumblingWindowSampler::new(0);
        let uuid = Uuid::from_u128(0x269);
        sampler.on_arrival(uuid, 0);
        sampler.on_admit(uuid, 0);
        sampler.on_empty_content_frame(uuid, 0);
        sampler.on_token(uuid, 50_000_000);
        sampler.on_token(uuid, 450_000_000);
        sampler.on_usage(
            uuid,
            ObservedUsage {
                completion_tokens: Some(2),
                first_content_chunk_tokens: Some(0),
                ..ObservedUsage::default()
            },
        );
        sampler.on_terminal(uuid, ReplayTerminalStatus::Completed, 450_000_000);

        let stats = sampler.take(1_000_000_000);
        assert_eq!(stats.completed(), 1);
        let sample = &stats.successful_requests[0];
        assert_eq!(sample.ttft_ns, Some(0), "the empty opener anchors TTFT");
        assert_eq!(
            sample.inter_token_latency_ns,
            Some(225_000_000.0),
            "the whole OSL divides the full 450 ms decode window"
        );
    }

    #[test]
    fn callback_empty_content_frame_matches_the_retained_record() {
        // The same request through both inputs: a zero-token `TokenEmission`
        // frame in the retained trace and an `on_empty_content_frame` callback
        // on the lifecycle path. The two adaptive inputs must agree.
        let mut record = RecordIngest::minimal(0, 450_000_000, Phase::Profiling);
        record.admit_ns = Some(0);
        record.first_token_ns = Some(0);
        record.last_token_ns = Some(450_000_000);
        record.token_frame_count = 3;
        record.usage.completion_tokens = Some(2);
        record.tokens.first_content_chunk_tokens = Some(0);
        record.tokens.first_content_chunk_explicit_empty = true;
        let mut native = TumblingWindowSampler::new(0);
        native.process_record(&record);

        let mut callbacks = TumblingWindowSampler::new(0);
        let uuid = Uuid::from_u128(0x269);
        callbacks.on_arrival(uuid, 0);
        callbacks.on_admit(uuid, 0);
        callbacks.on_empty_content_frame(uuid, 0);
        callbacks.on_token(uuid, 50_000_000);
        callbacks.on_token(uuid, 450_000_000);
        callbacks.on_usage(
            uuid,
            ObservedUsage {
                completion_tokens: Some(2),
                first_content_chunk_tokens: Some(0),
                ..ObservedUsage::default()
            },
        );
        callbacks.on_terminal(uuid, ReplayTerminalStatus::Completed, 450_000_000);

        assert_eq!(native.take(1_000_000_000), callbacks.take(1_000_000_000));
    }

    #[test]
    fn later_empty_content_frame_extends_the_trace_without_selecting_the_divisor() {
        // The Responses `output_text.done` placeholder is a zero-token content
        // frame that always follows streamed deltas. It extends the frame
        // sequence and the last-content instant, but it is not the opted-in
        // opener, so the ordinary `OSL - 1` fallback still applies.
        let mut record = RecordIngest::minimal(0, 500_000_000, Phase::Profiling);
        record.admit_ns = Some(0);
        record.first_token_ns = Some(50_000_000);
        record.last_token_ns = Some(500_000_000);
        record.token_frame_count = 3;
        record.usage.completion_tokens = Some(2);
        let mut native = TumblingWindowSampler::new(0);
        native.process_record(&record);

        let mut callbacks = TumblingWindowSampler::new(0);
        let uuid = Uuid::from_u128(0x269);
        callbacks.on_arrival(uuid, 0);
        callbacks.on_admit(uuid, 0);
        callbacks.on_token(uuid, 50_000_000);
        callbacks.on_token(uuid, 450_000_000);
        callbacks.on_empty_content_frame(uuid, 500_000_000);
        callbacks.on_usage(
            uuid,
            ObservedUsage {
                completion_tokens: Some(2),
                ..ObservedUsage::default()
            },
        );
        callbacks.on_terminal(uuid, ReplayTerminalStatus::Completed, 500_000_000);

        let native_stats = native.take(1_000_000_000);
        let callback_stats = callbacks.take(1_000_000_000);
        assert_eq!(native_stats, callback_stats);
        assert_eq!(
            callback_stats.successful_requests[0].inter_token_latency_ns,
            Some(450_000_000.0)
        );
    }

    #[test]
    fn native_and_callback_windows_keep_start_cutoff_and_return_membership() {
        let mut native = TumblingWindowSampler::new(0);
        let mut callbacks = TumblingWindowSampler::new(0);
        native.ignore_records_started_before(15);
        callbacks.ignore_records_started_before(15);
        for (id, start) in [(1, 10), (2, 15)] {
            let uuid = Uuid::from_u128(id);
            callbacks.on_arrival(uuid, start);
            callbacks.on_admit(uuid, 20);
            callbacks.on_token(uuid, 30);
        }
        assert_eq!(native.take(40), callbacks.take(40));
        assert_eq!(callbacks.in_flight(), 2);

        for (id, start) in [(1, 10), (2, 15)] {
            let mut record = RecordIngest::minimal(start, 50, Phase::Profiling);
            record.admit_ns = Some(20);
            record.first_token_ns = Some(30);
            record.token_frame_count = 1;
            native.on_record(&record);
            callbacks.on_terminal(Uuid::from_u128(id), ReplayTerminalStatus::Completed, 50);
        }
        let native_stats = native.take(100);
        assert_eq!(native_stats, callbacks.take(100));
        assert_eq!(native_stats.completed(), 1);
        assert_eq!(native_stats.start_ns, 40);
        assert_eq!(callbacks.in_flight(), 0);
        // A repeated completed callback has no retained join; it stays an error.
        callbacks.on_terminal(Uuid::from_u128(2), ReplayTerminalStatus::Completed, 110);
        assert_eq!(callbacks.take(120).errors, 1);
    }

    #[test]
    fn terminal_native_records_match_observer_window_formulas() {
        let mut sampler = TumblingWindowSampler::new(0);
        let mut completed = RecordIngest::minimal(10, 50, Phase::Profiling);
        completed.admit_ns = Some(20);
        completed.first_token_ns = Some(30);
        completed.last_token_ns = Some(40);
        completed.token_frame_count = 2;
        completed.usage.completion_tokens = Some(5);
        completed.tokens.first_content_chunk_tokens = Some(3);
        sampler.process_record(&completed);

        let mut failed = RecordIngest::minimal(10, 50, Phase::Profiling);
        failed.errored = true;
        sampler.process_record(&failed);
        let mut cancelled = RecordIngest::minimal(10, 50, Phase::Profiling);
        cancelled.canceled = true;
        sampler.process_record(&cancelled);

        let stats = sampler.take(1_000_000_000);
        assert_eq!(stats.completed(), 1);
        assert_eq!(stats.errors, 1);
        assert_eq!(stats.cancelled, 1);
        assert_eq!(stats.successful_requests[0].request_latency_ns, 20);
        assert_eq!(stats.successful_requests[0].ttft_ns, Some(10));
        assert_eq!(
            stats.successful_requests[0].inter_token_latency_ns,
            Some(5.0)
        );
        assert_eq!(stats.successful_requests[0].output_sequence_length, Some(5));
    }
}
