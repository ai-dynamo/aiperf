// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Oracle timing-manager and phase-lifecycle lines.
//!
//! Fields carry the oracle's `CreditPhaseStats` values; `Display` applies the
//! oracle formatters' Python truthiness (a zero target is omitted) and
//! spellings (`{:,}` grouping, `{:.1f}`/`{:.2f}`, float `repr`).

use std::fmt;

use super::oracle_level;
use crate::cpython_compat::repr::{
    ascii_title, float_format_g, float_str, optional_float_str, str_list_repr,
};
use crate::fsio::number_format::comma_u64;

/// A phase as the oracle runner names it: `Phase {name} ({kind})`.
#[derive(Clone, Copy, Debug)]
pub struct PhaseIdentity<'a> {
    /// The phase's authored name.
    pub name: &'a str,
    /// The oracle `CreditPhase` value of its kind (`warmup`/`profiling`).
    pub kind: &'static str,
}

impl fmt::Display for PhaseIdentity<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Phase {} ({})", self.name, self.kind)
    }
}

/// `Initialized N phase(s): [...]`: the configured phase program, each name
/// as `name.replace('_', ' ').title()` in a Python list repr. Phase names
/// are ASCII-validated, so the ASCII narrowing of `str.title()`
/// ([`ascii_title`]) is exact here.
pub struct PhasesInitialized<'a> {
    /// The phases' authored names, in program order.
    pub phase_names: Vec<&'a str>,
}

impl fmt::Display for PhasesInitialized<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let titled: Vec<String> = self
            .phase_names
            .iter()
            .map(|name| ascii_title(&name.replace('_', " ")))
            .collect();
        write!(
            f,
            "Initialized {} phase(s): {}",
            self.phase_names.len(),
            str_list_repr(&titled)
        )
    }
}

/// `Creating interval generator: ...`, a request-rate phase's authored
/// arrival policy with Python's `None`/float spellings.
pub struct IntervalGeneratorCreated<'a> {
    /// The oracle `ArrivalPattern` value.
    pub pattern: &'a str,
    /// The authored request rate, `None` for a concurrency burst.
    pub rate: Option<f64>,
    /// The authored gamma smoothness, `None` when not authored.
    pub smoothness: Option<f64>,
}

impl fmt::Display for IntervalGeneratorCreated<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Creating interval generator: pattern={}, rate={}, smoothness={}",
            self.pattern,
            optional_float_str(self.rate),
            optional_float_str(self.smoothness),
        )
    }
}

/// The phase-start notice (`_format_phase_started`).
pub struct PhaseStarted<'a> {
    /// The phase.
    pub phase: PhaseIdentity<'a>,
    /// Position in the resolved phase program.
    pub phase_index: usize,
    /// Position among profiling phases; `None` for warmup.
    pub profiling_index: Option<usize>,
    /// Target request count, omitted when absent or zero.
    pub total_expected_requests: Option<u64>,
    /// Target duration in seconds, omitted when absent or zero. The oracle
    /// interpolates the authored float (`phase.duration`) as `{:.1f}`,
    /// rounding the exact binary value half-to-even, which Rust's `{:.1}`
    /// reproduces.
    pub expected_duration_s: Option<f64>,
    /// Target session count, omitted when absent or zero.
    pub expected_num_sessions: Option<u64>,
}

impl fmt::Display for PhaseStarted<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} started | phase_index={}",
            self.phase, self.phase_index
        )?;
        if let Some(index) = self.profiling_index {
            write!(f, " | profiling_index={index}")?;
        }
        let mut targets = Vec::new();
        if let Some(requests) = self.total_expected_requests.filter(|n| *n > 0) {
            targets.push(format!("{} requests", comma_u64(requests)));
        }
        if let Some(duration) = self.expected_duration_s.filter(|s| *s != 0.0) {
            targets.push(format!("{duration:.1}s duration"));
        }
        if let Some(sessions) = self.expected_num_sessions.filter(|n| *n > 0) {
            targets.push(format!("{} sessions", comma_u64(sessions)));
        }
        if !targets.is_empty() {
            write!(f, " | target: {}", targets.join(", "))?;
        }
        Ok(())
    }
}

/// The phase sending-complete notice (`_format_phase_sending_complete`).
pub struct PhaseSendingComplete<'a> {
    /// The phase.
    pub phase: PhaseIdentity<'a>,
    /// Requests sent so far.
    pub requests_sent: u64,
    /// Requests completed so far.
    pub requests_completed: u64,
    /// Requests still in flight.
    pub in_flight_requests: u64,
    /// Sessions sent; the sessions part is omitted when zero.
    pub sent_sessions: u64,
    /// Sessions completed.
    pub completed_sessions: u64,
    /// Whether the sending deadline elapsed.
    pub timeout_triggered: bool,
}

impl fmt::Display for PhaseSendingComplete<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} sending complete | sent={}, completed={}, in_flight={}",
            self.phase,
            comma_u64(self.requests_sent),
            comma_u64(self.requests_completed),
            comma_u64(self.in_flight_requests),
        )?;
        if self.sent_sessions > 0 {
            write!(
                f,
                " | sessions: sent={}, completed={}",
                comma_u64(self.sent_sessions),
                comma_u64(self.completed_sessions),
            )?;
        }
        if self.timeout_triggered {
            f.write_str(" | timeout_triggered=True")?;
        }
        Ok(())
    }
}

/// The phase-complete notice (`_format_phase_complete`).
pub struct PhaseComplete<'a> {
    /// The phase.
    pub phase: PhaseIdentity<'a>,
    /// Final completed requests.
    pub completed: u64,
    /// Final cancelled requests.
    pub cancelled: u64,
    /// Final request errors.
    pub errors: u64,
    /// Final sent sessions; the sessions part is omitted when absent or zero.
    pub sent_sessions: Option<u64>,
    /// Final completed sessions.
    pub completed_sessions: u64,
    /// Final cancelled sessions.
    pub cancelled_sessions: u64,
    /// Conversations ended early on output-cap truncation.
    pub sessions_ended_on_truncation: u64,
    /// Their unsent turns attributable while sending remained open.
    pub turns_skipped_on_truncation: u64,
    /// Seconds from phase start to the last request's end.
    pub elapsed_s: f64,
    /// Whether the return grace period elapsed.
    pub grace_period_timeout: bool,
    /// Whether the phase was cancelled.
    pub was_cancelled: bool,
}

impl fmt::Display for PhaseComplete<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} complete | completed={}, cancelled={}, errors={}",
            self.phase,
            comma_u64(self.completed),
            comma_u64(self.cancelled),
            comma_u64(self.errors),
        )?;
        if self.sent_sessions.is_some_and(|sent| sent > 0) {
            write!(
                f,
                " | sessions: completed={}, cancelled={}",
                comma_u64(self.completed_sessions),
                comma_u64(self.cancelled_sessions),
            )?;
        }
        if self.sessions_ended_on_truncation > 0 {
            write!(
                f,
                " | ended_on_truncation={} (skipped_turns={})",
                comma_u64(self.sessions_ended_on_truncation),
                comma_u64(self.turns_skipped_on_truncation)
            )?;
        }
        write!(f, " | elapsed={:.2}s", self.elapsed_s)?;
        if self.grace_period_timeout {
            f.write_str(" | grace_period_timeout=True")?;
        }
        if self.was_cancelled {
            f.write_str(" | was_cancelled=True")?;
        }
        Ok(())
    }
}

/// The lifecycle event a phase runner waits for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhaseWait {
    /// `{kind} phase sending`: every credit issued.
    Sending,
    /// `{kind} phase credits returned`: every issued credit returned.
    CreditsReturned,
}

/// A named phase wait: `{kind} phase sending` / `{kind} phase credits returned`.
#[derive(Clone, Copy, Debug)]
pub struct PhaseWaitEvent {
    /// The oracle `CreditPhase` value of the phase kind.
    pub phase_kind: &'static str,
    /// The awaited lifecycle event.
    pub wait: PhaseWait,
}

impl fmt::Display for PhaseWaitEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let event = match self.wait {
            PhaseWait::Sending => "sending",
            PhaseWait::CreditsReturned => "credits returned",
        };
        write!(f, "{} phase {event}", self.phase_kind)
    }
}

/// `Waiting for event '...' with timeout of {repr}s`, a bounded wait with a
/// positive deadline.
pub struct PhaseEventWaitStarted {
    /// The awaited event.
    pub event: PhaseWaitEvent,
    /// Seconds left, spelled as Python's float `repr`.
    pub timeout_s: f64,
}

impl fmt::Display for PhaseEventWaitStarted {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Waiting for event '{}' with timeout of {}s",
            self.event,
            float_str(self.timeout_s)
        )
    }
}

/// `Timeout of {repr}s elapsed for event '...'`, a bounded wait whose
/// deadline elapsed.
pub struct PhaseEventWaitTimedOut {
    /// The awaited event.
    pub event: PhaseWaitEvent,
    /// The wait's deadline in seconds, spelled as Python's float `repr`.
    pub timeout_s: f64,
}

impl fmt::Display for PhaseEventWaitTimedOut {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Timeout of {}s elapsed for event '{}'",
            float_str(self.timeout_s),
            self.event
        )
    }
}

/// `All credits completed`, after the last phase.
pub struct AllCreditsCompleted;

impl fmt::Display for AllCreditsCompleted {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("All credits completed")
    }
}

/// The AgentX replay strategy's once-per-phase system-idle cap summary
/// (`AgenticReplayStrategy.cleanup_on_abort`).
///
/// `limit` uses Python's `:g` (six significant digits, no trailing zeros) and
/// `skipped` is fixed to three decimals.
pub struct SystemIdleCapSummary {
    /// The configured cap in seconds, rendered with Python's `:g`.
    pub limit_s: f64,
    /// Positive common shifts applied by the cap.
    pub jumps: u64,
    /// Total time the cap skipped, in seconds, rendered `{:.3f}`.
    pub skipped_s: f64,
}

impl fmt::Display for SystemIdleCapSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Global system-idle cap summary: limit={}s, jumps={}, skipped={:.3}s",
            float_format_g(self.limit_s),
            self.jumps,
            self.skipped_s,
        )
    }
}

/// `Global system-idle cap advanced all pending replay timers by {:.3f}s`,
/// the AgentX replay strategy's per-shift DEBUG line.
pub struct SystemIdleCapAdvanced {
    /// The common shift applied to every pending timer, in seconds.
    pub shifted_s: f64,
}

impl fmt::Display for SystemIdleCapAdvanced {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Global system-idle cap advanced all pending replay timers by {:.3}s",
            self.shifted_s
        )
    }
}

/// One per-trace idle-watchdog decision from `ReplayBarrierCoordinator`.
pub struct TraceIdleWatchdog<'a> {
    /// Runtime tree root whose watchdog made the decision.
    pub root: &'a str,
    /// Decision and its oracle-visible values.
    pub decision: TraceIdleWatchdogDecision<'a>,
}

/// The eight DEBUG decisions emitted by the per-trace idle watchdog.
pub enum TraceIdleWatchdogDecision<'a> {
    /// A watchdog was armed for this delay while the root was idle.
    Armed {
        /// Seconds until the watchdog fires; zero after cap expiry.
        delay_s: f64,
        /// Requests still on the wire when the watchdog was armed.
        in_flight: usize,
    },
    /// An arm request found an existing watchdog.
    AlreadyArmed,
    /// An admitted request cancelled the outstanding watchdog.
    CancelledByIssue {
        /// Conversation whose admitted request cancelled the watchdog.
        conversation_id: &'a str,
        /// Turn within that conversation.
        turn_index: i64,
        /// Requests on the wire after admitting this turn.
        in_flight: usize,
    },
    /// A completion left another request in flight, so no watchdog was armed.
    NotArmedAfterCompletion {
        /// Conversation whose turn completed.
        conversation_id: &'a str,
        /// Turn within that conversation.
        turn_index: i64,
        /// Requests still on the wire after this completion.
        in_flight: usize,
    },
    /// The watchdog fired while the root was busy.
    FiredBusy {
        /// Requests still on the wire when the watchdog fired.
        in_flight: usize,
    },
    /// The watchdog expired but no pending timer could be advanced.
    FiredNoAdvance {
        /// Timers still waiting to fire, excluding activated callbacks.
        pending_timers: usize,
    },
    /// A non-issuing grouped timer completed after cap expiry.
    ReapplyExpiredCap,
    /// An activated root-group task has not finished settling its issuance.
    Deferred {
        /// Activated, unfinished tasks in the root's logical timer group.
        running_group_tasks: usize,
    },
}

impl fmt::Display for TraceIdleWatchdog<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Idle watchdog root={}: ", self.root)?;
        match &self.decision {
            TraceIdleWatchdogDecision::Armed { delay_s, in_flight } => {
                write!(f, "armed for {delay_s:.3}s, in_flight={in_flight}")
            }
            TraceIdleWatchdogDecision::AlreadyArmed => f.write_str("already armed, not re-armed"),
            TraceIdleWatchdogDecision::CancelledByIssue {
                conversation_id,
                turn_index,
                in_flight,
            } => write!(
                f,
                "cancelled by {conversation_id}#{turn_index} issue, in_flight={in_flight}"
            ),
            TraceIdleWatchdogDecision::NotArmedAfterCompletion {
                conversation_id,
                turn_index,
                in_flight,
            } => write!(
                f,
                "not armed after {conversation_id}#{turn_index} completed, in_flight={in_flight}"
            ),
            TraceIdleWatchdogDecision::FiredBusy { in_flight } => {
                write!(f, "fired with in_flight={in_flight}, nothing advanced")
            }
            TraceIdleWatchdogDecision::FiredNoAdvance { pending_timers } => write!(
                f,
                "fired but advanced nothing, pending_timers={pending_timers}"
            ),
            TraceIdleWatchdogDecision::ReapplyExpiredCap => {
                f.write_str("re-enforcing after a timer ran without issuing a request")
            }
            TraceIdleWatchdogDecision::Deferred {
                running_group_tasks,
            } => write!(f, "deferred, running_group_tasks={running_group_tasks}"),
        }
    }
}

/// `Per-trace idle cap advanced replay root {root} by {:.3f}s`, the AgentX
/// replay strategy's per-root DEBUG line for one positive cap jump.
pub struct PerTraceIdleCapAdvanced<'a> {
    /// The replay root whose pending timers advanced.
    pub root: &'a str,
    /// The common shift applied to the root's pending timers, in seconds.
    pub shifted_s: f64,
}

impl fmt::Display for PerTraceIdleCapAdvanced<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Per-trace idle cap advanced replay root {} by {:.3}s",
            self.root, self.shifted_s
        )
    }
}

oracle_level!(Info:
    PhasesInitialized<'_>,
    IntervalGeneratorCreated<'_>,
    PhaseEventWaitStarted,
    PhaseEventWaitTimedOut,
    SystemIdleCapSummary,
);
oracle_level!(Debug:
    PerTraceIdleCapAdvanced<'_>,
    SystemIdleCapAdvanced,
    TraceIdleWatchdog<'_>,
);
oracle_level!(Notice:
    PhaseStarted<'_>,
    PhaseSendingComplete<'_>,
    PhaseComplete<'_>,
    AllCreditsCompleted,
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::report::oracle_log::{OracleLevel, OracleLogEvent};

    const PROFILING: PhaseIdentity<'static> = PhaseIdentity {
        name: "profiling",
        kind: "profiling",
    };

    #[test]
    fn phases_initialized_titles_names_in_a_python_list() {
        let event = PhasesInitialized {
            phase_names: vec!["warmup", "profiling", "long_tail"],
        };
        assert_eq!(
            event.to_string(),
            "Initialized 3 phase(s): ['Warmup', 'Profiling', 'Long Tail']"
        );
        assert_eq!(event.level(), OracleLevel::Info);
    }

    #[test]
    fn interval_generator_spells_python_none_and_floats() {
        let burst = IntervalGeneratorCreated {
            pattern: "concurrency_burst",
            rate: None,
            smoothness: None,
        };
        assert_eq!(
            burst.to_string(),
            "Creating interval generator: pattern=concurrency_burst, rate=None, smoothness=None"
        );
        let rate = IntervalGeneratorCreated {
            pattern: "gamma",
            rate: Some(20.0),
            smoothness: Some(1.5),
        };
        assert_eq!(
            rate.to_string(),
            "Creating interval generator: pattern=gamma, rate=20.0, smoothness=1.5"
        );
    }

    #[test]
    fn phase_started_matches_the_oracle_formatter() {
        let event = PhaseStarted {
            phase: PROFILING,
            phase_index: 1,
            profiling_index: Some(0),
            total_expected_requests: Some(1_000),
            expected_duration_s: Some(3.0),
            expected_num_sessions: Some(0),
        };
        assert_eq!(
            event.to_string(),
            "Phase profiling (profiling) started | phase_index=1 | profiling_index=0 \
             | target: 1,000 requests, 3.0s duration"
        );
        assert_eq!(event.level(), OracleLevel::Notice);
        let warmup = PhaseStarted {
            phase: PhaseIdentity {
                name: "warmup",
                kind: "warmup",
            },
            phase_index: 0,
            profiling_index: None,
            total_expected_requests: None,
            expected_duration_s: None,
            expected_num_sessions: None,
        };
        assert_eq!(
            warmup.to_string(),
            "Phase warmup (warmup) started | phase_index=0"
        );
    }

    #[test]
    fn phase_started_duration_spells_python_one_decimal_for_fractions() {
        // Expected strings from the pinned oracle's interpreter:
        // `f"{0.75:.1f}", f"{2.5:.1f}", f"{0.25:.1f}", f"{2.25:.1f}",
        // f"{0.05:.1f}"` -> `0.8 2.5 0.2 2.2 0.1` (exact ties round to even;
        // 0.05 sits above its tie in binary).
        for (seconds, expected) in [
            (0.75, "0.8"),
            (2.5, "2.5"),
            (0.25, "0.2"),
            (2.25, "2.2"),
            (0.05, "0.1"),
        ] {
            let event = PhaseStarted {
                phase: PROFILING,
                phase_index: 0,
                profiling_index: Some(0),
                total_expected_requests: None,
                expected_duration_s: Some(seconds),
                expected_num_sessions: None,
            };
            assert_eq!(
                event.to_string(),
                format!(
                    "Phase profiling (profiling) started | phase_index=0 | profiling_index=0 \
                     | target: {expected}s duration"
                ),
                "{seconds}"
            );
        }
    }

    #[test]
    fn phase_sending_complete_matches_the_oracle_formatter() {
        let event = PhaseSendingComplete {
            phase: PROFILING,
            requests_sent: 1_234,
            requests_completed: 1_230,
            in_flight_requests: 4,
            sent_sessions: 0,
            completed_sessions: 0,
            timeout_triggered: true,
        };
        assert_eq!(
            event.to_string(),
            "Phase profiling (profiling) sending complete | sent=1,234, completed=1,230, \
             in_flight=4 | timeout_triggered=True"
        );
        let sessions = PhaseSendingComplete {
            sent_sessions: 3,
            completed_sessions: 2,
            timeout_triggered: false,
            ..event
        };
        assert!(
            sessions
                .to_string()
                .ends_with("in_flight=4 | sessions: sent=3, completed=2")
        );
        assert_eq!(sessions.level(), OracleLevel::Notice);
    }

    #[test]
    fn phase_complete_matches_the_oracle_formatter() {
        let event = PhaseComplete {
            phase: PROFILING,
            completed: 40,
            cancelled: 0,
            errors: 0,
            sent_sessions: Some(0),
            completed_sessions: 0,
            cancelled_sessions: 0,
            sessions_ended_on_truncation: 0,
            turns_skipped_on_truncation: 0,
            elapsed_s: 1.005,
            grace_period_timeout: false,
            was_cancelled: false,
        };
        assert_eq!(
            event.to_string(),
            "Phase profiling (profiling) complete | completed=40, cancelled=0, errors=0 \
             | elapsed=1.00s"
        );
        let flagged = PhaseComplete {
            sent_sessions: Some(2),
            completed_sessions: 1,
            cancelled_sessions: 1,
            sessions_ended_on_truncation: 2,
            turns_skipped_on_truncation: 5,
            grace_period_timeout: true,
            was_cancelled: true,
            ..event
        };
        assert_eq!(
            flagged.to_string(),
            "Phase profiling (profiling) complete | completed=40, cancelled=0, errors=0 \
             | sessions: completed=1, cancelled=1 | ended_on_truncation=2 (skipped_turns=5) \
             | elapsed=1.00s | grace_period_timeout=True | was_cancelled=True"
        );
    }

    #[test]
    fn event_waits_spell_the_python_float_repr() {
        // Oracle console spellings: `repr(3.0 + 0 - 0.000226518)` and a
        // returns deadline after a three-second sending window.
        let sending = PhaseWaitEvent {
            phase_kind: "profiling",
            wait: PhaseWait::Sending,
        };
        let returned = PhaseWaitEvent {
            phase_kind: "warmup",
            wait: PhaseWait::CreditsReturned,
        };
        let started = PhaseEventWaitStarted {
            event: sending,
            timeout_s: 2.999773482,
        };
        assert_eq!(
            started.to_string(),
            "Waiting for event 'profiling phase sending' with timeout of 2.999773482s"
        );
        let timed_out = PhaseEventWaitTimedOut {
            event: returned,
            timeout_s: 1.9974663160000001,
        };
        assert_eq!(
            timed_out.to_string(),
            "Timeout of 1.9974663160000001s elapsed for event 'warmup phase credits returned'"
        );
        assert_eq!(started.level(), OracleLevel::Info);
        assert_eq!(timed_out.level(), OracleLevel::Info);
        assert_eq!(AllCreditsCompleted.to_string(), "All credits completed");
        assert_eq!(AllCreditsCompleted.level(), OracleLevel::Notice);
    }

    #[test]
    fn system_idle_cap_lines_match_the_agentx_oracle() {
        // `cleanup_on_abort`: `limit={:g}s` trims an integral cap's trailing
        // zeros and `skipped={:.3f}s` keeps three decimals.
        let summary = SystemIdleCapSummary {
            limit_s: 0.5,
            jumps: 2,
            skipped_s: 3.0,
        };
        assert_eq!(
            summary.to_string(),
            "Global system-idle cap summary: limit=0.5s, jumps=2, skipped=3.000s"
        );
        assert_eq!(summary.level(), OracleLevel::Info);
        let control = SystemIdleCapSummary {
            limit_s: 10.0,
            jumps: 0,
            skipped_s: 0.0,
        };
        assert_eq!(
            control.to_string(),
            "Global system-idle cap summary: limit=10s, jumps=0, skipped=0.000s"
        );

        let advanced = SystemIdleCapAdvanced { shifted_s: 1.5 };
        assert_eq!(
            advanced.to_string(),
            "Global system-idle cap advanced all pending replay timers by 1.500s"
        );
        assert_eq!(advanced.level(), OracleLevel::Debug);

        let per_trace = PerTraceIdleCapAdvanced {
            root: "root",
            shifted_s: 4.5,
        };
        assert_eq!(
            per_trace.to_string(),
            "Per-trace idle cap advanced replay root root by 4.500s"
        );
        assert_eq!(per_trace.level(), OracleLevel::Debug);
    }

    #[test]
    fn root_idle_cap_deferral_line_matches_the_agentx_oracle() {
        let deferred = TraceIdleWatchdog {
            root: "session/root",
            decision: TraceIdleWatchdogDecision::Deferred {
                running_group_tasks: 2,
            },
        };
        assert_eq!(
            deferred.to_string(),
            "Idle watchdog root=session/root: deferred, running_group_tasks=2"
        );
        assert_eq!(deferred.level(), OracleLevel::Debug);
    }

    #[test]
    fn trace_idle_watchdog_decisions_match_the_oracle_byte_for_byte() {
        use TraceIdleWatchdogDecision as Decision;
        let events = [
            TraceIdleWatchdog {
                root: "root",
                decision: Decision::Armed {
                    delay_s: 0.05,
                    in_flight: 0,
                },
            },
            TraceIdleWatchdog {
                root: "root",
                decision: Decision::AlreadyArmed,
            },
            TraceIdleWatchdog {
                root: "root",
                decision: Decision::CancelledByIssue {
                    conversation_id: "child",
                    turn_index: 2,
                    in_flight: 1,
                },
            },
            TraceIdleWatchdog {
                root: "root",
                decision: Decision::NotArmedAfterCompletion {
                    conversation_id: "parent",
                    turn_index: 3,
                    in_flight: 2,
                },
            },
            TraceIdleWatchdog {
                root: "root",
                decision: Decision::FiredBusy { in_flight: 4 },
            },
            TraceIdleWatchdog {
                root: "root",
                decision: Decision::FiredNoAdvance { pending_timers: 5 },
            },
            TraceIdleWatchdog {
                root: "root",
                decision: Decision::ReapplyExpiredCap,
            },
        ];
        let expected = [
            "Idle watchdog root=root: armed for 0.050s, in_flight=0",
            "Idle watchdog root=root: already armed, not re-armed",
            "Idle watchdog root=root: cancelled by child#2 issue, in_flight=1",
            "Idle watchdog root=root: not armed after parent#3 completed, in_flight=2",
            "Idle watchdog root=root: fired with in_flight=4, nothing advanced",
            "Idle watchdog root=root: fired but advanced nothing, pending_timers=5",
            "Idle watchdog root=root: re-enforcing after a timer ran without issuing a request",
        ];
        for (event, expected) in events.iter().zip(expected) {
            assert_eq!(event.to_string(), expected);
            assert_eq!(event.level(), OracleLevel::Debug);
        }
    }
}
