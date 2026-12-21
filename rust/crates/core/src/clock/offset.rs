// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cross-host clock-offset estimation for controller-stamped records.
//!
//! In a distributed run the controller and every worker group are separate
//! machines with separate clocks. The controller stamps each credit with its
//! own issue instant, and the executing worker group stamps the record from
//! its own clock, so a raw comparison of the two carries the difference
//! between the hosts' clocks. This module estimates that difference so the
//! exported `credit_issued_ns` can name the controller's issue instant in the
//! worker group's timeline instead of the worker group's admission tick.
//!
//! # Why a minimum filter
//!
//! Each credit receipt yields one sample, `worker_receive − controller_issue`.
//! That is a *one-way* measurement, so every sample carries the network transit
//! as a positive bias: `sample = clock_skew + network_transit`. The estimator is
//! therefore the **minimum** of a sliding window (NTP's clock filter, RFC 5905),
//! because the smallest sample is the one that met the least delay. Min
//! filtering makes the transit term small, never zero, so the surviving
//! one-way transit is removed separately by [`ClockOffsetTracker::correction_ns`]
//! from a measured baseline round trip.
//!
//! Min filtering is asymmetric under drift: a *falling* true offset is picked
//! up on the very next sample, but a *rising* one is only tracked once the
//! window fully evicts the stale low sample. That same asymmetry is why samples
//! are screened before admission — one spuriously low sample would otherwise
//! own the correction until the window evicted it.
//!
//! # What this type is not
//!
//! It holds no clock and performs no I/O. Callers read their own clock and pass
//! both timestamps to [`ClockOffsetTracker::observe`], and the asynchronous
//! round-trip probe that establishes the baseline belongs to the transport that
//! can send it; this module owns only the arithmetic that probe feeds
//! ([`ClockOffsetTracker::apply_baseline_rtt`]).
//!
//! [`BaselineRttProbe`] is that probe's *control* state — which sequence to send
//! next, when a probe has timed out, when the round is complete, and when the
//! next round is due — expressed without a clock so the transport only has to
//! carry two frames and wake the state machine at
//! [`BaselineRttProbe::deadline_ns`].
//!
//! # Oracle parity
//!
//! Ports the pinned oracle's `ClockOffsetTracker` (at `62510dc2b`): the same
//! sliding window, the same median-absolute-deviation low-outlier gate with
//! downward-step re-seed, the same `correction_ns = offset_ns − min_rtt/2`
//! with a raw-offset fallback, and the same default knobs
//! (`Environment.WORKER.CLOCK_*`).

use std::collections::VecDeque;

/// Nanoseconds in one second, for the second-denominated plausibility bounds.
const NANOS_PER_SECOND: f64 = 1_000_000_000.0;

/// Tuning for [`ClockOffsetTracker`].
///
/// Every field mirrors one `Environment.WORKER.CLOCK_*` knob at the pinned
/// oracle, including its default, so a native distributed run estimates the
/// offset under the same rules a Python one does.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClockOffsetConfig {
    /// Recent samples retained by the min filter
    /// (`CLOCK_OFFSET_WINDOW_SIZE`, default 20).
    pub window_size: usize,
    /// Samples required before [`ClockOffsetTracker::is_calibrated`] and before
    /// low-outlier rejection has a population to judge against
    /// (`CLOCK_OFFSET_MIN_SAMPLES`, default 5).
    pub min_samples: usize,
    /// Absolute plausibility bound on one sample, in nanoseconds
    /// (`CLOCK_OFFSET_MAX_ABS_SEC`, default 3600s). Zero disables the bound.
    pub max_abs_ns: i64,
    /// Multiplier on the window's median absolute deviation that sets the
    /// low-outlier rejection band (`CLOCK_OFFSET_OUTLIER_FACTOR`, default 4.0).
    /// Zero disables low-outlier rejection.
    pub outlier_factor: f64,
    /// Floor on that band, in nanoseconds
    /// (`CLOCK_OFFSET_OUTLIER_FLOOR_SEC`, default 1ms), so a window of
    /// near-identical samples does not reject everything that follows.
    pub outlier_floor_ns: i64,
    /// Consecutive low-outlier rejections after which the window is cleared and
    /// re-seeded from the rejected sample
    /// (`CLOCK_OFFSET_RESET_AFTER_REJECTS`, default 10).
    pub reset_after_rejects: u32,
    /// Plausibility bound on one round-trip probe, in nanoseconds
    /// (`CLOCK_PROBE_MAX_RTT_SEC`, default 50ms). Zero disables the bound.
    pub max_rtt_ns: i64,
}

impl Default for ClockOffsetConfig {
    fn default() -> Self {
        Self {
            window_size: 20,
            min_samples: 5,
            max_abs_ns: seconds_to_ns(3600.0),
            outlier_factor: 4.0,
            outlier_floor_ns: seconds_to_ns(0.001),
            reset_after_rejects: 10,
            max_rtt_ns: seconds_to_ns(0.05),
        }
    }
}

/// Convert a second-denominated bound into nanoseconds, saturating at the
/// integer range rather than wrapping a nonsensical configuration into a
/// negative bound.
fn seconds_to_ns(seconds: f64) -> i64 {
    let ns = seconds * NANOS_PER_SECOND;
    if !ns.is_finite() {
        return 0;
    }
    if ns >= i64::MAX as f64 {
        i64::MAX
    } else if ns <= i64::MIN as f64 {
        i64::MIN
    } else {
        ns as i64
    }
}

/// Median of a non-empty slice, as a float so an even-length window averages
/// its two middle samples (the oracle's `_median`).
fn median(values: &[i64]) -> f64 {
    let mut ordered = values.to_vec();
    ordered.sort_unstable();
    let mid = ordered.len() / 2;
    if !ordered.len().is_multiple_of(2) {
        ordered[mid] as f64
    } else {
        (ordered[mid - 1] as f64 + ordered[mid] as f64) / 2.0
    }
}

/// Why a round-trip probe round produced no baseline.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BaselineRttOutcome {
    /// The round's minimum RTT became the new baseline.
    Measured,
    /// Every probe in the round was implausible or none round-tripped, so the
    /// previous baseline (if any) stands.
    NoSample,
}

/// Worker-side estimate of the controller↔worker clock offset.
///
/// Feed it one sample per received credit with
/// [`observe`](Self::observe), then convert a worker timestamp into the
/// controller's frame with [`correct_timestamp`](Self::correct_timestamp) or
/// read the value to subtract from [`correction_ns`](Self::correction_ns).
#[derive(Clone, Debug)]
pub struct ClockOffsetTracker {
    config: ClockOffsetConfig,
    window: VecDeque<i64>,
    consecutive_rejects: u32,
    offset_ns: Option<i64>,
    sample_count: u64,
    rejected_sample_count: u64,
    baseline_rtt_ns: Option<i64>,
    baseline_measurement_count: u64,
    estimated_one_way_ns: Option<i64>,
}

impl ClockOffsetTracker {
    /// Construct a tracker under `config`.
    ///
    /// A zero `window_size` would make the min filter meaningless, so it is
    /// raised to one; every other knob keeps its configured value, including
    /// the zero that disables a bound.
    pub fn new(config: ClockOffsetConfig) -> Self {
        let config = ClockOffsetConfig {
            window_size: config.window_size.max(1),
            ..config
        };
        Self {
            window: VecDeque::with_capacity(config.window_size),
            config,
            consecutive_rejects: 0,
            offset_ns: None,
            sample_count: 0,
            rejected_sample_count: 0,
            baseline_rtt_ns: None,
            baseline_measurement_count: 0,
            estimated_one_way_ns: None,
        }
    }

    /// The tuning this tracker runs under.
    pub fn config(&self) -> ClockOffsetConfig {
        self.config
    }

    /// Record one offset sample from an explicit pair of timestamps.
    ///
    /// `issued_at_ns` is the controller's wall-clock issue instant and
    /// `received_at_ns` this worker group's wall-clock receipt instant. The
    /// sample is admitted only when it survives the absolute plausibility
    /// bound and the low-outlier gate; a rejected sample returns the previous
    /// offset unchanged.
    ///
    /// Returns the updated raw min-filtered offset — still `clock_skew +
    /// min_transit`; use [`correction_ns`](Self::correction_ns) for the value
    /// to apply to a timestamp.
    pub fn observe(&mut self, issued_at_ns: i64, received_at_ns: i64) -> Option<i64> {
        let sample = received_at_ns.saturating_sub(issued_at_ns);
        if !self.accept_sample(sample) {
            self.rejected_sample_count += 1;
            return self.offset_ns;
        }
        if self.window.len() == self.config.window_size {
            self.window.pop_front();
        }
        self.window.push_back(sample);
        self.sample_count += 1;
        self.offset_ns = self.window.iter().copied().min();
        self.offset_ns
    }

    /// Decide whether a raw offset sample may enter the window.
    fn accept_sample(&mut self, sample: i64) -> bool {
        if self.config.max_abs_ns != 0
            && sample.unsigned_abs() > self.config.max_abs_ns.unsigned_abs()
        {
            return false;
        }
        if !self.is_low_outlier(sample) {
            self.consecutive_rejects = 0;
            return true;
        }
        self.consecutive_rejects += 1;
        if self.consecutive_rejects < self.config.reset_after_rejects {
            return false;
        }
        // A sustained run of low outliers is not noise, it is the true offset
        // having stepped down (controller restart, NTP step). Drop the stale
        // window so the filter re-seeds from the new level immediately instead
        // of rejecting reality for the rest of the run.
        self.window.clear();
        self.consecutive_rejects = 0;
        true
    }

    /// Whether `sample` sits implausibly far below the window's median.
    ///
    /// Median absolute deviation rather than standard deviation: the sample
    /// distribution is right-skewed (transit only ever adds), and a single
    /// outlier would inflate a standard deviation enough to hide itself.
    fn is_low_outlier(&self, sample: i64) -> bool {
        if self.config.outlier_factor == 0.0 || self.window.len() < self.config.min_samples {
            return false;
        }
        let values: Vec<i64> = self.window.iter().copied().collect();
        let window_median = median(&values);
        let deviations: Vec<i64> = values
            .iter()
            .map(|value| (*value as f64 - window_median).abs() as i64)
            .collect();
        let mad = median(&deviations);
        let band = (self.config.outlier_factor * mad).max(self.config.outlier_floor_ns as f64);
        (sample as f64) < window_median - band
    }

    /// True once enough samples have been admitted for a reliable estimate.
    pub fn is_calibrated(&self) -> bool {
        self.sample_count >= self.config.min_samples as u64
    }

    /// Spread between the window's largest and smallest samples, or `None`
    /// before any sample was admitted.
    #[cfg(any(test, feature = "test-util"))]
    pub fn offset_range_ns(&self) -> Option<i64> {
        let min = self.window.iter().copied().min()?;
        let max = self.window.iter().copied().max()?;
        Some(max - min)
    }

    /// Raw min-filtered sample, `clock_skew + min_transit`.
    pub fn offset_ns(&self) -> Option<i64> {
        self.offset_ns
    }

    /// Samples admitted to the window.
    pub fn sample_count(&self) -> u64 {
        self.sample_count
    }

    /// Samples discarded by the plausibility and outlier gates.
    #[cfg(any(test, feature = "test-util"))]
    pub fn rejected_sample_count(&self) -> u64 {
        self.rejected_sample_count
    }

    /// Minimum RTT of the most recent probe round, or `None` if none was
    /// measured.
    pub fn baseline_rtt_ns(&self) -> Option<i64> {
        self.baseline_rtt_ns
    }

    /// Completed probe rounds that produced an RTT.
    #[cfg(any(test, feature = "test-util"))]
    pub fn baseline_measurement_count(&self) -> u64 {
        self.baseline_measurement_count
    }

    /// Half of the baseline RTT, the estimated one-way transit.
    pub fn estimated_one_way_ns(&self) -> Option<i64> {
        self.estimated_one_way_ns
    }

    /// Estimated clock skew with network transit removed.
    ///
    /// `offset_ns − estimated_one_way_ns`, available only once both an offset
    /// sample and a baseline RTT exist.
    pub fn estimated_clock_skew_ns(&self) -> Option<i64> {
        Some(self.offset_ns?.saturating_sub(self.estimated_one_way_ns?))
    }

    /// The offset to **subtract** from a worker timestamp to reach controller
    /// time.
    ///
    /// This is the only value that should be applied to a timestamp or stamped
    /// onto a record. It is [`estimated_clock_skew_ns`](Self::estimated_clock_skew_ns)
    /// when a baseline RTT was measured, and the raw `offset_ns` otherwise.
    ///
    /// The distinction matters: `offset_ns` is `clock_skew + min_transit`, so
    /// applying it directly biases corrected timestamps one one-way hop earlier
    /// than true controller time. Subtracting the one-way estimate cancels that
    /// term to within the path-asymmetry error. When no baseline was measured
    /// the transit term is unknown, not zero, and the raw offset is the honest
    /// fallback.
    pub fn correction_ns(&self) -> Option<i64> {
        self.estimated_clock_skew_ns().or(self.offset_ns)
    }

    /// Convert a worker wall-clock timestamp into the controller's frame.
    ///
    /// Returns the input unchanged before the first sample.
    pub fn correct_timestamp(&self, worker_timestamp_ns: i64) -> i64 {
        match self.correction_ns() {
            Some(correction) => worker_timestamp_ns.saturating_sub(correction),
            None => worker_timestamp_ns,
        }
    }

    /// Apply one completed probe round's round-trip times as the new baseline.
    ///
    /// Probes slower than the configured bound are discarded first: halving an
    /// inflated round trip produces an inflated one-way estimate, which
    /// over-corrects every exported timestamp, and a probe that slow says more
    /// about queueing behind real credits than about the path.
    ///
    /// Each round replaces the baseline outright rather than folding into the
    /// previous one, so a re-measurement tracks a path that genuinely changed;
    /// taking the minimum over the round's probes is what keeps a round that
    /// raced real credit traffic bounded.
    pub fn apply_baseline_rtt(&mut self, round_rtts_ns: &[i64]) -> BaselineRttOutcome {
        let plausible = round_rtts_ns
            .iter()
            .copied()
            .filter(|rtt| *rtt >= 0)
            .filter(|rtt| self.config.max_rtt_ns == 0 || *rtt <= self.config.max_rtt_ns);
        let Some(min_rtt) = plausible.min() else {
            return BaselineRttOutcome::NoSample;
        };
        self.baseline_rtt_ns = Some(min_rtt);
        self.estimated_one_way_ns = Some(min_rtt / 2);
        self.baseline_measurement_count += 1;
        BaselineRttOutcome::Measured
    }
}

/// Tuning for [`BaselineRttProbe`].
///
/// Every field mirrors one `Environment.WORKER.CLOCK_PROBE_*` /
/// `CLOCK_REMEASURE_INTERVAL` knob at the pinned oracle, including its default,
/// so a native probe round is shaped exactly like a Python one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClockProbeConfig {
    /// Successful round trips targeted per round (`CLOCK_PROBE_COUNT`, default
    /// 5). A timed-out or implausible probe does not consume this quota.
    pub probe_count: usize,
    /// Cap on pings sent in one round (`CLOCK_PROBE_BUDGET / CLOCK_PROBE_TIMEOUT`,
    /// default 30). Timed-out probes retry out of this budget rather than the
    /// successful-probe quota, because on a real cluster the credit router is
    /// routinely not echoing yet when the worker container starts.
    pub max_attempts: usize,
    /// Per-probe timeout in nanoseconds (`CLOCK_PROBE_TIMEOUT`, default 1s).
    pub timeout_ns: i64,
    /// Interval between rounds, in nanoseconds (`CLOCK_REMEASURE_INTERVAL`,
    /// default 300s). Zero disables re-measurement, leaving the first round as
    /// the only measurement.
    pub remeasure_interval_ns: i64,
}

impl Default for ClockProbeConfig {
    fn default() -> Self {
        Self {
            probe_count: 5,
            max_attempts: 30,
            timeout_ns: seconds_to_ns(1.0),
            remeasure_interval_ns: seconds_to_ns(300.0),
        }
    }
}

/// What the transport must do next to keep one probe round moving.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ProbeStep {
    /// Send a ping carrying this sequence and send instant, then wake the probe
    /// at [`BaselineRttProbe::deadline_ns`] or feed it the matching pong.
    Send {
        /// Probe sequence number to carry on the frame.
        sequence: u64,
        /// This side's clock at the moment the ping was handed to the
        /// transport. Echoed back verbatim so the reply is self-describing.
        sent_at_ns: i64,
    },
    /// The round finished with at least one plausible round trip. Hand these to
    /// [`ClockOffsetTracker::apply_baseline_rtt`].
    RoundComplete(Vec<i64>),
    /// The round finished with no plausible round trip, so the previous
    /// baseline stands.
    RoundEmpty,
    /// Nothing to do yet; wait for [`BaselineRttProbe::deadline_ns`].
    Idle,
}

/// One probe round's in-flight state.
#[derive(Debug, Default)]
struct ProbeRound {
    rtts: Vec<i64>,
    attempts: usize,
    pending: Option<PendingProbe>,
}

#[derive(Clone, Copy, Debug)]
struct PendingProbe {
    sequence: u64,
    sent_at_ns: i64,
    deadline_ns: i64,
}

/// Worker-initiated credit-lane round-trip probe, as a clock-free state machine.
///
/// Ports the control flow of the pinned oracle's
/// `ClockOffsetTracker.measure_baseline_rtt` (at `62510dc2b`): a
/// monotonically increasing ping sequence across the tracker's whole lifetime, a
/// per-probe timeout that retries out of the attempt budget, a plausibility
/// bound that discards a slow round trip without consuming the successful-probe
/// quota, and one [`ClockOffsetTracker::apply_baseline_rtt`] per completed
/// round rather than one per probe.
///
/// It owns no clock and performs no I/O: the transport reads its own clock, sends
/// the [`ProbeStep::Send`] it is handed, and calls [`Self::on_pong`] or
/// [`Self::on_deadline`] when the matching reply arrives or the deadline passes.
///
/// # Sequence numbers are never reused
///
/// A probe that times out may still be answered later, and crediting that stale
/// reply to the next probe would report a round trip far shorter than the real
/// one — which would then win `min(rtts)` and understate the one-way transit.
/// The sequence counter therefore increases across the whole lifetime of the
/// probe, never per round, so a stale reply can never match the sequence a later
/// round is awaiting. A caller that rebuilds the probe for a sub-lifetime of the
/// lane must use [`BaselineRttProbe::new_starting_at`] to keep the ranges
/// disjoint.
///
/// # Rounds are serialized
///
/// One round is open at a time. The pin serializes its own re-measurement against
/// a still-running startup probe with a lock for the same reason: two concurrent
/// rounds would fight over the single in-flight pong slot and cross their
/// sequence numbers.
#[derive(Debug)]
pub struct BaselineRttProbe {
    config: ClockOffsetConfig,
    probe: ClockProbeConfig,
    next_sequence: u64,
    round: Option<ProbeRound>,
    started: bool,
    next_round_at_ns: Option<i64>,
}

impl BaselineRttProbe {
    /// Build a probe under `probe`, taking the round-trip plausibility bound from
    /// `config` so the bound has exactly one owner — the same
    /// `CLOCK_PROBE_MAX_RTT_SEC` knob the tracker's
    /// [`apply_baseline_rtt`](ClockOffsetTracker::apply_baseline_rtt) applies.
    pub fn new(config: ClockOffsetConfig, probe: ClockProbeConfig) -> Self {
        Self::new_starting_at(config, probe, 0)
    }

    /// Build a probe whose first ping carries `first_sequence`.
    ///
    /// A caller that rebuilds the probe for a sub-lifetime of the credit lane —
    /// one per phase, say — must give each instance a disjoint range, or the
    /// guarantee [`Self`] documents (a stale reply can never match a later
    /// round's sequence) holds only within one instance. A reply delayed past
    /// its timeout *and* past the phase boundary would otherwise be free to
    /// collide with the next phase's first sequence, be credited to it, and
    /// report a round trip far shorter than the real one — which then wins
    /// `min(rtts)` and understates the one-way transit.
    pub fn new_starting_at(
        config: ClockOffsetConfig,
        probe: ClockProbeConfig,
        first_sequence: u64,
    ) -> Self {
        Self {
            config,
            probe,
            next_sequence: first_sequence,
            round: None,
            started: false,
            next_round_at_ns: None,
        }
    }

    /// The tuning this probe runs under.
    pub fn config(&self) -> ClockProbeConfig {
        self.probe
    }

    /// Whether a round is currently open.
    pub fn is_running(&self) -> bool {
        self.round.is_some()
    }

    /// The instant at which the transport must call [`Self::on_deadline`], or
    /// `None` when nothing is scheduled.
    ///
    /// While a probe is outstanding this is that probe's timeout; between rounds
    /// it is the next round's start. `None` means "no further work", which is
    /// what a disabled re-measurement interval produces after the first round.
    pub fn deadline_ns(&self) -> Option<i64> {
        match &self.round {
            Some(round) => round.pending.map(|pending| pending.deadline_ns),
            None => self.next_round_at_ns,
        }
    }

    /// The sequence currently awaiting a reply, if any.
    pub fn sequence_in_flight(&self) -> Option<u64> {
        self.round
            .as_ref()
            .and_then(|round| round.pending)
            .map(|pending| pending.sequence)
    }

    /// Start the first round, or the next one once it is due.
    ///
    /// Idempotent while a round is open or before the next round's deadline, so
    /// a driver may call it unconditionally at startup and on every deadline.
    pub fn start(&mut self, now_ns: i64) -> ProbeStep {
        if self.round.is_some() {
            return ProbeStep::Idle;
        }
        if self.started && self.next_round_at_ns.is_none_or(|at| now_ns < at) {
            return ProbeStep::Idle;
        }
        self.started = true;
        self.next_round_at_ns = None;
        self.round = Some(ProbeRound::default());
        self.send_next(now_ns)
    }

    /// Feed one inbound pong.
    ///
    /// A reply whose sequence does not match the probe in flight is dropped: the
    /// pin's `handle_pong` does the same, for the reason [`Self`] documents.
    pub fn on_pong(&mut self, sequence: u64, now_ns: i64) -> ProbeStep {
        let Some(round) = self.round.as_mut() else {
            return ProbeStep::Idle;
        };
        let Some(pending) = round.pending else {
            return ProbeStep::Idle;
        };
        if pending.sequence != sequence {
            return ProbeStep::Idle;
        }
        round.pending = None;
        let rtt_ns = now_ns.saturating_sub(pending.sent_at_ns);
        // A probe slower than the bound says more about queueing behind real
        // credits than about the path, and halving it would over-correct every
        // exported timestamp. It is not a sample, and it does not consume the
        // successful-probe quota either.
        if self.config.max_rtt_ns == 0 || rtt_ns <= self.config.max_rtt_ns {
            round.rtts.push(rtt_ns);
        }
        self.send_next(now_ns)
    }

    /// Advance past a deadline: time out the outstanding probe, or begin the
    /// next round.
    pub fn on_deadline(&mut self, now_ns: i64) -> ProbeStep {
        let timed_out = self
            .round
            .as_ref()
            .and_then(|round| round.pending)
            .is_some_and(|pending| now_ns >= pending.deadline_ns);
        if timed_out {
            if let Some(round) = self.round.as_mut() {
                round.pending = None;
            }
            return self.send_next(now_ns);
        }
        if self.round.is_none() {
            return self.start(now_ns);
        }
        ProbeStep::Idle
    }

    /// Send the round's next ping, or close the round when it is satisfied.
    fn send_next(&mut self, now_ns: i64) -> ProbeStep {
        let Some(round) = self.round.as_mut() else {
            return ProbeStep::Idle;
        };
        if round.rtts.len() >= self.probe.probe_count || round.attempts >= self.probe.max_attempts {
            return self.complete_round(now_ns);
        }
        round.attempts += 1;
        let sequence = self.next_sequence;
        self.next_sequence = self.next_sequence.wrapping_add(1);
        round.pending = Some(PendingProbe {
            sequence,
            sent_at_ns: now_ns,
            deadline_ns: now_ns.saturating_add(self.probe.timeout_ns),
        });
        ProbeStep::Send {
            sequence,
            sent_at_ns: now_ns,
        }
    }

    /// Close the open round and schedule the next one.
    fn complete_round(&mut self, now_ns: i64) -> ProbeStep {
        let Some(round) = self.round.take() else {
            return ProbeStep::Idle;
        };
        self.next_round_at_ns = (self.probe.remeasure_interval_ns > 0)
            .then(|| now_ns.saturating_add(self.probe.remeasure_interval_ns));
        if round.rtts.is_empty() {
            ProbeStep::RoundEmpty
        } else {
            ProbeStep::RoundComplete(round.rtts)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tracker(config: ClockOffsetConfig) -> ClockOffsetTracker {
        ClockOffsetTracker::new(config)
    }

    /// A window of `count` samples at `base`, fed in ascending order.
    fn seed(tracker: &mut ClockOffsetTracker, base: i64, count: usize) {
        for _ in 0..count {
            tracker.observe(0, base);
        }
    }

    #[test]
    fn the_minimum_sample_wins_and_the_window_evicts_the_oldest() {
        let mut tracker = tracker(ClockOffsetConfig {
            window_size: 3,
            ..ClockOffsetConfig::default()
        });
        assert_eq!(tracker.observe(0, 10), Some(10));
        assert_eq!(tracker.observe(0, 20), Some(10));
        assert_eq!(tracker.observe(0, 30), Some(10));
        // The 10 is now the oldest sample and leaves with the next append, so
        // the minimum rises to the next smallest survivor.
        assert_eq!(tracker.observe(0, 40), Some(20));
        assert_eq!(tracker.offset_range_ns(), Some(20));
        assert_eq!(tracker.sample_count(), 4);
    }

    #[test]
    fn a_sample_is_the_receive_minus_issue_difference() {
        let mut tracker = tracker(ClockOffsetConfig::default());
        assert_eq!(tracker.observe(1_000, 1_250), Some(250));
        assert_eq!(tracker.observe(2_000, 2_010), Some(10));
    }

    #[test]
    fn an_implausible_sample_is_discarded_and_keeps_the_previous_offset() {
        let mut tracker = tracker(ClockOffsetConfig {
            max_abs_ns: 1_000,
            ..ClockOffsetConfig::default()
        });
        assert_eq!(tracker.observe(0, 500), Some(500));
        assert_eq!(tracker.observe(0, 5_000), Some(500));
        assert_eq!(tracker.observe(0, -5_000), Some(500));
        assert_eq!(tracker.rejected_sample_count(), 2);
        assert_eq!(tracker.sample_count(), 1);
    }

    #[test]
    fn a_zero_bound_disables_the_plausibility_gate() {
        let mut tracker = tracker(ClockOffsetConfig {
            max_abs_ns: 0,
            ..ClockOffsetConfig::default()
        });
        assert_eq!(
            tracker.observe(0, i64::from(i32::MAX)),
            Some(i64::from(i32::MAX))
        );
        assert_eq!(tracker.rejected_sample_count(), 0);
    }

    #[test]
    fn a_low_outlier_is_rejected_once_the_window_has_a_population() {
        let mut tracker = tracker(ClockOffsetConfig {
            min_samples: 3,
            outlier_factor: 4.0,
            outlier_floor_ns: 0,
            ..ClockOffsetConfig::default()
        });
        seed(&mut tracker, 1_000_000, 5);
        // A window of identical samples has zero MAD, so the band is the floor
        // (zero here) and anything strictly below the median is an outlier.
        assert_eq!(tracker.observe(0, 1), Some(1_000_000));
        assert_eq!(tracker.rejected_sample_count(), 1);
        assert_eq!(tracker.sample_count(), 5);
    }

    #[test]
    fn a_high_sample_is_never_rejected_because_the_estimator_is_a_minimum() {
        let mut tracker = tracker(ClockOffsetConfig {
            min_samples: 3,
            outlier_floor_ns: 0,
            ..ClockOffsetConfig::default()
        });
        seed(&mut tracker, 1_000_000, 5);
        assert_eq!(tracker.observe(0, 9_000_000), Some(1_000_000));
        assert_eq!(tracker.rejected_sample_count(), 0);
        assert_eq!(tracker.sample_count(), 6);
    }

    #[test]
    fn the_outlier_floor_keeps_a_near_identical_window_from_rejecting_everything() {
        let mut tracker = tracker(ClockOffsetConfig {
            min_samples: 3,
            outlier_factor: 4.0,
            outlier_floor_ns: 1_000,
            ..ClockOffsetConfig::default()
        });
        seed(&mut tracker, 1_000_000, 5);
        // 500ns below the median is inside the 1us floor band.
        assert_eq!(tracker.observe(0, 999_500), Some(999_500));
        assert_eq!(tracker.rejected_sample_count(), 0);
    }

    #[test]
    fn a_zero_outlier_factor_disables_low_outlier_rejection() {
        let mut tracker = tracker(ClockOffsetConfig {
            min_samples: 1,
            outlier_factor: 0.0,
            ..ClockOffsetConfig::default()
        });
        seed(&mut tracker, 1_000_000, 5);
        assert_eq!(tracker.observe(0, 1), Some(1));
        assert_eq!(tracker.rejected_sample_count(), 0);
    }

    #[test]
    fn a_sustained_run_of_low_outliers_reseeds_the_window() {
        let mut tracker = tracker(ClockOffsetConfig {
            min_samples: 3,
            outlier_factor: 4.0,
            outlier_floor_ns: 0,
            reset_after_rejects: 3,
            ..ClockOffsetConfig::default()
        });
        seed(&mut tracker, 1_000_000, 5);
        // Rejections one and two leave the stale window in place.
        assert_eq!(tracker.observe(0, 10), Some(1_000_000));
        assert_eq!(tracker.observe(0, 10), Some(1_000_000));
        assert_eq!(tracker.rejected_sample_count(), 2);
        // The third consecutive rejection is read as a real downward step: the
        // window is cleared and re-seeded from the new level.
        assert_eq!(tracker.observe(0, 10), Some(10));
        assert_eq!(tracker.sample_count(), 6);
        assert_eq!(tracker.rejected_sample_count(), 2);
        assert_eq!(tracker.offset_range_ns(), Some(0));
    }

    #[test]
    fn an_admitted_sample_resets_the_rejection_run() {
        let mut tracker = tracker(ClockOffsetConfig {
            min_samples: 3,
            outlier_floor_ns: 0,
            reset_after_rejects: 3,
            ..ClockOffsetConfig::default()
        });
        seed(&mut tracker, 1_000_000, 5);
        assert_eq!(tracker.observe(0, 10), Some(1_000_000));
        assert_eq!(tracker.observe(0, 10), Some(1_000_000));
        // A plausible sample in between clears the run, so the next low sample
        // starts counting from one again.
        assert_eq!(tracker.observe(0, 1_000_000), Some(1_000_000));
        assert_eq!(tracker.observe(0, 10), Some(1_000_000));
        assert_eq!(tracker.rejected_sample_count(), 3);
        assert_eq!(tracker.sample_count(), 6);
    }

    #[test]
    fn calibration_needs_the_configured_sample_count() {
        let mut tracker = tracker(ClockOffsetConfig {
            min_samples: 3,
            ..ClockOffsetConfig::default()
        });
        assert!(!tracker.is_calibrated());
        seed(&mut tracker, 100, 2);
        assert!(!tracker.is_calibrated());
        seed(&mut tracker, 100, 1);
        assert!(tracker.is_calibrated());
    }

    #[test]
    fn the_correction_falls_back_to_the_raw_offset_without_a_baseline() {
        let mut tracker = tracker(ClockOffsetConfig::default());
        assert_eq!(tracker.correction_ns(), None);
        assert_eq!(tracker.correct_timestamp(7), 7);
        tracker.observe(0, 1_000);
        assert_eq!(tracker.correction_ns(), Some(1_000));
        assert_eq!(tracker.correct_timestamp(5_000), 4_000);
    }

    #[test]
    fn a_measured_baseline_removes_half_the_round_trip_from_the_correction() {
        let mut tracker = tracker(ClockOffsetConfig::default());
        tracker.observe(0, 1_000);
        assert_eq!(
            tracker.apply_baseline_rtt(&[400, 380, 420]),
            BaselineRttOutcome::Measured
        );
        assert_eq!(tracker.baseline_rtt_ns(), Some(380));
        assert_eq!(tracker.estimated_one_way_ns(), Some(190));
        assert_eq!(tracker.estimated_clock_skew_ns(), Some(810));
        assert_eq!(tracker.correction_ns(), Some(810));
        assert_eq!(tracker.correct_timestamp(1_000), 190);
        assert_eq!(tracker.baseline_measurement_count(), 1);
    }

    #[test]
    fn a_round_without_a_plausible_probe_leaves_the_previous_baseline_standing() {
        let mut tracker = tracker(ClockOffsetConfig {
            max_rtt_ns: 1_000,
            ..ClockOffsetConfig::default()
        });
        tracker.observe(0, 1_000);
        tracker.apply_baseline_rtt(&[500]);
        assert_eq!(tracker.baseline_rtt_ns(), Some(500));
        assert_eq!(
            tracker.apply_baseline_rtt(&[5_000, 9_000]),
            BaselineRttOutcome::NoSample
        );
        assert_eq!(tracker.baseline_rtt_ns(), Some(500));
        assert_eq!(tracker.baseline_measurement_count(), 1);
        assert_eq!(
            tracker.apply_baseline_rtt(&[]),
            BaselineRttOutcome::NoSample
        );
    }

    #[test]
    fn a_zero_rtt_bound_admits_any_round_trip() {
        let mut tracker = tracker(ClockOffsetConfig {
            max_rtt_ns: 0,
            ..ClockOffsetConfig::default()
        });
        assert_eq!(
            tracker.apply_baseline_rtt(&[1_000_000_000]),
            BaselineRttOutcome::Measured
        );
        assert_eq!(tracker.estimated_one_way_ns(), Some(500_000_000));
    }

    #[test]
    fn a_negative_round_trip_is_not_a_sample() {
        let mut tracker = tracker(ClockOffsetConfig::default());
        assert_eq!(
            tracker.apply_baseline_rtt(&[-5, -1]),
            BaselineRttOutcome::NoSample
        );
        assert_eq!(tracker.baseline_rtt_ns(), None);
    }

    #[test]
    fn the_default_config_matches_the_oracle_environment_defaults() {
        let config = ClockOffsetConfig::default();
        assert_eq!(config.window_size, 20);
        assert_eq!(config.min_samples, 5);
        assert_eq!(config.max_abs_ns, 3_600_000_000_000);
        assert_eq!(config.outlier_factor, 4.0);
        assert_eq!(config.outlier_floor_ns, 1_000_000);
        assert_eq!(config.reset_after_rejects, 10);
        assert_eq!(config.max_rtt_ns, 50_000_000);
    }

    #[test]
    fn a_zero_window_size_is_raised_to_one() {
        let tracker = tracker(ClockOffsetConfig {
            window_size: 0,
            ..ClockOffsetConfig::default()
        });
        assert_eq!(tracker.config().window_size, 1);
    }

    #[test]
    fn the_median_of_an_even_window_averages_its_middle_samples() {
        assert_eq!(median(&[4, 1, 3, 2]), 2.5);
        assert_eq!(median(&[3, 1, 2]), 2.0);
        assert_eq!(median(&[7]), 7.0);
    }

    // ---------------------------------------------------------------------
    // BaselineRttProbe
    // ---------------------------------------------------------------------

    fn probe(probe: ClockProbeConfig) -> BaselineRttProbe {
        BaselineRttProbe::new(ClockOffsetConfig::default(), probe)
    }

    /// Three successful probes, a one-second timeout, no re-measurement.
    fn short_probe() -> BaselineRttProbe {
        probe(ClockProbeConfig {
            probe_count: 3,
            max_attempts: 10,
            timeout_ns: 1_000,
            remeasure_interval_ns: 0,
        })
    }

    #[test]
    fn a_round_sends_one_probe_at_a_time_and_completes_after_the_probe_count() {
        let mut probe = short_probe();
        assert_eq!(
            probe.start(100),
            ProbeStep::Send {
                sequence: 0,
                sent_at_ns: 100
            }
        );
        assert_eq!(probe.deadline_ns(), Some(1_100));
        assert_eq!(probe.sequence_in_flight(), Some(0));
        assert_eq!(
            probe.on_pong(0, 150),
            ProbeStep::Send {
                sequence: 1,
                sent_at_ns: 150
            }
        );
        assert_eq!(
            probe.on_pong(1, 210),
            ProbeStep::Send {
                sequence: 2,
                sent_at_ns: 210
            }
        );
        assert_eq!(
            probe.on_pong(2, 280),
            ProbeStep::RoundComplete(vec![50, 60, 70])
        );
        assert!(!probe.is_running());
        // No re-measurement configured, so nothing is scheduled again.
        assert_eq!(probe.deadline_ns(), None);
        assert_eq!(probe.start(10_000), ProbeStep::Idle);
    }

    #[test]
    fn a_timed_out_probe_retries_out_of_the_attempt_budget_not_the_quota() {
        let mut probe = probe(ClockProbeConfig {
            probe_count: 1,
            max_attempts: 3,
            timeout_ns: 1_000,
            remeasure_interval_ns: 0,
        });
        assert_eq!(
            probe.start(0),
            ProbeStep::Send {
                sequence: 0,
                sent_at_ns: 0
            }
        );
        // Before the deadline nothing happens.
        assert_eq!(probe.on_deadline(999), ProbeStep::Idle);
        assert_eq!(
            probe.on_deadline(1_000),
            ProbeStep::Send {
                sequence: 1,
                sent_at_ns: 1_000
            }
        );
        assert_eq!(
            probe.on_deadline(2_000),
            ProbeStep::Send {
                sequence: 2,
                sent_at_ns: 2_000
            }
        );
        // The third attempt was the last the budget allows, so the round closes
        // with no sample rather than looping forever.
        assert_eq!(probe.on_deadline(3_000), ProbeStep::RoundEmpty);
    }

    #[test]
    fn a_stale_reply_never_matches_the_probe_now_in_flight() {
        let mut probe = short_probe();
        assert_eq!(
            probe.start(0),
            ProbeStep::Send {
                sequence: 0,
                sent_at_ns: 0
            }
        );
        // Sequence 0 times out and sequence 1 goes out.
        assert_eq!(
            probe.on_deadline(1_000),
            ProbeStep::Send {
                sequence: 1,
                sent_at_ns: 1_000
            }
        );
        // The late reply to sequence 0 arrives; crediting it would report a
        // 2us round trip for a probe that has only been out for 1us.
        assert_eq!(probe.on_pong(0, 2_000), ProbeStep::Idle);
        assert_eq!(probe.sequence_in_flight(), Some(1));
    }

    #[test]
    fn an_implausible_round_trip_is_discarded_without_consuming_the_quota() {
        let mut probe = BaselineRttProbe::new(
            ClockOffsetConfig {
                max_rtt_ns: 1_000,
                ..ClockOffsetConfig::default()
            },
            ClockProbeConfig {
                probe_count: 1,
                max_attempts: 10,
                timeout_ns: 10_000_000,
                remeasure_interval_ns: 0,
            },
        );
        assert_eq!(
            probe.start(0),
            ProbeStep::Send {
                sequence: 0,
                sent_at_ns: 0
            }
        );
        // 5us round trip, over the 1us bound: discarded, and the quota is still
        // unsatisfied so another probe goes out.
        assert_eq!(
            probe.on_pong(0, 5_000),
            ProbeStep::Send {
                sequence: 1,
                sent_at_ns: 5_000
            }
        );
        // A plausible one closes the round, and only it is reported.
        assert_eq!(probe.on_pong(1, 5_400), ProbeStep::RoundComplete(vec![400]));
    }

    #[test]
    fn a_round_with_no_plausible_probe_reports_empty() {
        let mut probe = BaselineRttProbe::new(
            ClockOffsetConfig {
                max_rtt_ns: 10,
                ..ClockOffsetConfig::default()
            },
            ClockProbeConfig {
                probe_count: 1,
                max_attempts: 1,
                timeout_ns: 1_000,
                remeasure_interval_ns: 0,
            },
        );
        probe.start(0);
        assert_eq!(probe.on_pong(0, 5_000), ProbeStep::RoundEmpty);
    }

    #[test]
    fn a_pong_with_no_probe_in_flight_is_ignored() {
        let mut probe = short_probe();
        assert_eq!(probe.on_pong(0, 10), ProbeStep::Idle);
        probe.start(0);
        assert_eq!(probe.on_pong(99, 10), ProbeStep::Idle);
        assert_eq!(probe.sequence_in_flight(), Some(0));
    }

    #[test]
    fn the_next_round_starts_only_once_its_interval_has_passed() {
        let mut probe = probe(ClockProbeConfig {
            probe_count: 1,
            max_attempts: 1,
            timeout_ns: 1_000,
            remeasure_interval_ns: 5_000,
        });
        probe.start(0);
        assert_eq!(probe.on_pong(0, 100), ProbeStep::RoundComplete(vec![100]));
        assert_eq!(probe.deadline_ns(), Some(5_100));
        assert_eq!(probe.on_deadline(5_099), ProbeStep::Idle);
        assert_eq!(
            probe.on_deadline(5_100),
            ProbeStep::Send {
                sequence: 1,
                sent_at_ns: 5_100
            }
        );
    }

    #[test]
    fn sequence_numbers_keep_increasing_across_rounds() {
        let mut probe = probe(ClockProbeConfig {
            probe_count: 1,
            max_attempts: 1,
            timeout_ns: 1_000,
            remeasure_interval_ns: 1_000,
        });
        probe.start(0);
        assert_eq!(probe.on_pong(0, 100), ProbeStep::RoundComplete(vec![100]));
        assert_eq!(
            probe.on_deadline(1_100),
            ProbeStep::Send {
                sequence: 1,
                sent_at_ns: 1_100
            }
        );
    }

    #[test]
    fn starting_twice_while_a_round_is_open_is_a_no_op() {
        let mut probe = short_probe();
        probe.start(0);
        assert_eq!(probe.start(1), ProbeStep::Idle);
        assert_eq!(probe.sequence_in_flight(), Some(0));
    }

    /// A caller that rebuilds the probe for a sub-lifetime of the lane must be
    /// able to keep the sequence ranges disjoint, or a reply delayed past a
    /// phase boundary could collide with the next phase's first sequence.
    #[test]
    fn a_probe_can_start_from_a_disjoint_sequence_range() {
        let mut probe = BaselineRttProbe::new_starting_at(
            ClockOffsetConfig::default(),
            ClockProbeConfig {
                probe_count: 1,
                max_attempts: 1,
                timeout_ns: 1_000,
                remeasure_interval_ns: 0,
            },
            1 << 32,
        );
        assert_eq!(
            probe.start(0),
            ProbeStep::Send {
                sequence: 1 << 32,
                sent_at_ns: 0
            }
        );
        assert_eq!(
            probe.on_pong(1 << 32, 100),
            ProbeStep::RoundComplete(vec![100])
        );
    }

    #[test]
    fn the_default_probe_config_matches_the_oracle_environment_defaults() {
        let config = ClockProbeConfig::default();
        assert_eq!(config.probe_count, 5);
        assert_eq!(config.max_attempts, 30);
        assert_eq!(config.timeout_ns, 1_000_000_000);
        assert_eq!(config.remeasure_interval_ns, 300_000_000_000);
    }
}
