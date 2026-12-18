// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! CLI-side benchmark watchdog: live pod, event, and node diagnosis while
//! `aiperf kube profile` follows an operator job.
//!
//! Two layers:
//!
//! - [`Watchdog`] is the pure diagnosis engine. Callers hand it snapshots and
//!   the elapsed run time and it returns structured [`Finding`]s. It owns no
//!   clock, no I/O, and no Kubernetes types, so its behaviour is exercised
//!   deterministically by unit tests.
//! - [`monitor`] is the live loop that polls the Kubernetes API for the
//!   followed job's Pods, the namespace's Events, the cluster's Nodes, and the
//!   cluster's Namespaces, feeds the engine, and emits each finding to stderr.
//!   A failed read is never fatal: a failed Pod or Event poll is retried on
//!   the next tick, and the one-shot node-capacity and stale-namespace checks
//!   report a cluster-scope refusal once and otherwise stay silent.
//!
//! `kube debug` remains the one-shot evidence snapshot; this is the continuous
//! monitor that runs during a foreground follow. It never changes the run's
//! outcome — findings are presentation only, and the operator's CR verdict
//! still owns the exit code.

use super::*;
use aiperf_core::env::read_raw;
use k8s_openapi::api::core::v1::{
    ContainerState as K8sContainerState, ContainerStatus, Namespace as K8sNamespace,
    Node as K8sNode, Pod as K8sPod,
};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::time::Instant;

/// Lifetime retention budget for rendered findings. Findings are once-per-
/// condition, so this only binds under pathological churn; past it the engine
/// keeps counting by severity and stops retaining the rendered text.
const MAX_RETAINED_FINDINGS: usize = 512;
/// Lifetime retention budget for dedup fingerprints. When it is exhausted, new
/// fingerprints are not retained and a condition may be reported again; the
/// status line reports the exhausted budget.
const MAX_DEDUP_FINGERPRINTS: usize = 4096;
/// Lifetime retention budget for tracked Pods. The least recently seen Pod is
/// evicted when a new Pod would exceed it.
const MAX_TRACKED_PODS: usize = 256;
/// Phase transitions retained per Pod.
const MAX_PHASE_HISTORY: usize = 32;
/// A namespace must be at least this old before it is called stale, so an
/// actively starting benchmark's namespace is never reported as leftover.
const STALE_NAMESPACE_MIN_AGE_SECONDS: i64 = 3600;

const MAX_WATCHDOG_PODS: u32 = 64;
const MAX_WATCHDOG_EVENTS: u32 = 128;
/// Bounded event-page walk: 8 x 128 events covers a noisy namespace without
/// letting the monitor spend a tick walking an unbounded list.
const MAX_WATCHDOG_EVENT_PAGES: usize = 8;
const MAX_WATCHDOG_NODES: u32 = 256;
const MAX_WATCHDOG_NAMESPACES: u32 = 512;
/// Operator namespace excluded from the stale-namespace count.
const OPERATOR_NAMESPACE: &str = "aiperf-system";

/// Interval between watchdog pod-state polls.
///
/// @env type: f64
/// @env default: const
/// @env description: Seconds between CLI-side watchdog pod-state polls; finite (0,300].
pub const WATCHDOG_POLL_INTERVAL_ENV: &str = "AIPERF_K8S_WATCHDOG_POLL_INTERVAL_SECONDS";
const DEFAULT_WATCHDOG_POLL_INTERVAL_SECONDS: f64 = 5.0;

/// Interval between watchdog status lines.
///
/// @env type: f64
/// @env default: const
/// @env description: Seconds between CLI-side watchdog status lines on stderr; finite (0,3600].
pub const WATCHDOG_STATUS_INTERVAL_ENV: &str = "AIPERF_K8S_WATCHDOG_STATUS_INTERVAL_SECONDS";
const DEFAULT_WATCHDOG_STATUS_INTERVAL_SECONDS: f64 = 10.0;

/// Seconds a Pod may stay Pending before a warning.
///
/// @env type: f64 (1..=3600)
/// @env default: const
/// @env description: Seconds a Pod may remain Pending before the CLI-side watchdog or operator raises a warning; finite [1,3600].
pub const WATCHDOG_PENDING_THRESHOLD_ENV: &str = "AIPERF_K8S_WATCHDOG_PENDING_THRESHOLD_SECONDS";
pub(crate) const DEFAULT_WATCHDOG_PENDING_THRESHOLD: f64 = 30.0;

/// Seconds a Pod may stay Pending before escalation to critical.
///
/// @env type: f64 (1..=3600)
/// @env default: const
/// @env description: Seconds a Pod may remain Pending before the CLI-side watchdog or operator escalates to critical; finite [1,3600] and not less than the warning threshold.
pub const WATCHDOG_PENDING_CRITICAL_THRESHOLD_ENV: &str =
    "AIPERF_K8S_WATCHDOG_PENDING_CRITICAL_THRESHOLD_SECONDS";
pub(crate) const DEFAULT_WATCHDOG_PENDING_CRITICAL_THRESHOLD: f64 = 90.0;

/// Restart count that marks a crash loop.
///
/// @env type: i64 (1..=100)
/// @env default: const
/// @env description: Container restart count at which the CLI-side watchdog or operator reports a crash loop; integer 1..=100.
pub const WATCHDOG_CRASHLOOP_RESTART_THRESHOLD_ENV: &str =
    "AIPERF_K8S_WATCHDOG_CRASHLOOP_RESTART_THRESHOLD";
pub(crate) const DEFAULT_WATCHDOG_CRASHLOOP_RESTART_THRESHOLD: i64 = 2;

/// Watchdog ticks between Kubernetes event checks.
///
/// @env type: u64
/// @env default: const
/// @env description: CLI-side watchdog ticks between Kubernetes event checks; integer 1..=1000.
pub const WATCHDOG_EVENT_CHECK_INTERVAL_TICKS_ENV: &str =
    "AIPERF_K8S_WATCHDOG_EVENT_CHECK_INTERVAL_TICKS";
const DEFAULT_WATCHDOG_EVENT_CHECK_INTERVAL_TICKS: u64 = 3;

/// Severity of one watchdog finding.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum Severity {
    /// Informational observation (phase transition, capacity line).
    Info,
    /// A condition worth investigating that is not yet fatal.
    Warning,
    /// A condition that will fail or is failing the deployment.
    Critical,
}

impl Severity {
    /// The uppercase label used in the emitted line.
    pub fn label(self) -> &'static str {
        match self {
            Self::Info => "INFO",
            Self::Warning => "WARNING",
            Self::Critical => "CRITICAL",
        }
    }
}

/// One structured watchdog finding.
///
/// `category` is the machine-readable grouping key (`pod-pending`,
/// `crash-loop`, `container-imagepullbackoff`, `oom-killed`, ...);
/// `message` is the human-readable description; `suggestion` is the
/// investigation step, when the reference behaviour has one.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Finding {
    pub severity: Severity,
    pub category: String,
    pub message: String,
    pub pod: Option<String>,
    pub suggestion: Option<String>,
}

impl Finding {
    fn new(severity: Severity, category: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            severity,
            category: category.into(),
            message: message.into(),
            pod: None,
            suggestion: None,
        }
    }

    fn with_pod(mut self, pod: &str) -> Self {
        self.pod = Some(pod.to_owned());
        self
    }

    fn with_suggestion(mut self, suggestion: impl Into<String>) -> Self {
        self.suggestion = Some(suggestion.into());
        self
    }

    /// The stderr text for this finding: a severity-prefixed line, then an
    /// indented suggestion line when one exists.
    pub fn render(&self) -> String {
        let mut text = format!("[WATCHDOG:{}] {}\n", self.severity.label(), self.message);
        if let Some(suggestion) = &self.suggestion {
            text.push_str(&format!("[WATCHDOG]  -> {suggestion}\n"));
        }
        text
    }
}

/// Container lifecycle state as the watchdog classifies it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ContainerPhase {
    Running,
    Waiting,
    Terminated,
    Unknown,
}

/// One container's status inside a Pod snapshot.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ContainerSnapshot {
    pub name: String,
    pub ready: bool,
    pub phase: ContainerPhase,
    pub reason: Option<String>,
    pub message: Option<String>,
    pub exit_code: Option<i32>,
}

/// One Pod's status, decoupled from the Kubernetes types for testability.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PodSnapshot {
    pub name: String,
    pub phase: String,
    pub ready: bool,
    pub restarts: i32,
    pub containers: Vec<ContainerSnapshot>,
}

/// One Kubernetes Event, decoupled from the Kubernetes types.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EventSnapshot {
    pub type_: String,
    pub reason: String,
    pub message: String,
    pub involved_object: String,
    /// Most recent occurrence, in Unix seconds; `None` sorts last.
    pub last_timestamp_seconds: Option<i64>,
}

/// One Namespace's identity and age, so staleness is decided from more than
/// the name prefix.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NamespaceSnapshot {
    pub name: String,
    pub uid: String,
    /// Age in seconds; `None` when the API published no creation timestamp, in
    /// which case the namespace is never called stale.
    pub age_seconds: Option<i64>,
}

/// One Node's allocatable GPU capacity.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NodeSnapshot {
    pub name: String,
    pub allocatable_gpu: i64,
}

/// Watchdog tunables, read from the documented `AIPERF_K8S_WATCHDOG_*`
/// environment variables.
#[derive(Clone, Copy, Debug)]
pub struct Thresholds {
    pub poll_interval: Duration,
    pub status_interval: Duration,
    pub pending_threshold: Duration,
    pub pending_critical_threshold: Duration,
    pub crashloop_restart_threshold: i32,
    pub event_check_interval_ticks: u64,
}

impl Thresholds {
    /// Read the documented thresholds, refusing out-of-range values.
    pub fn load() -> Result<Self> {
        let pending_threshold = seconds(
            WATCHDOG_PENDING_THRESHOLD_ENV,
            DEFAULT_WATCHDOG_PENDING_THRESHOLD,
            1.0,
            3600.0,
            false,
        )?;
        let pending_critical_threshold = seconds(
            WATCHDOG_PENDING_CRITICAL_THRESHOLD_ENV,
            DEFAULT_WATCHDOG_PENDING_CRITICAL_THRESHOLD,
            1.0,
            3600.0,
            false,
        )?;
        ensure!(
            pending_critical_threshold >= pending_threshold,
            "{} must not be less than {}",
            WATCHDOG_PENDING_CRITICAL_THRESHOLD_ENV,
            WATCHDOG_PENDING_THRESHOLD_ENV
        );
        Ok(Self {
            poll_interval: seconds(
                WATCHDOG_POLL_INTERVAL_ENV,
                DEFAULT_WATCHDOG_POLL_INTERVAL_SECONDS,
                0.0,
                300.0,
                true,
            )?,
            status_interval: seconds(
                WATCHDOG_STATUS_INTERVAL_ENV,
                DEFAULT_WATCHDOG_STATUS_INTERVAL_SECONDS,
                0.0,
                3600.0,
                true,
            )?,
            pending_threshold,
            pending_critical_threshold,
            crashloop_restart_threshold: count(
                WATCHDOG_CRASHLOOP_RESTART_THRESHOLD_ENV,
                DEFAULT_WATCHDOG_CRASHLOOP_RESTART_THRESHOLD,
                1,
                100,
            )? as i32,
            event_check_interval_ticks: count(
                WATCHDOG_EVENT_CHECK_INTERVAL_TICKS_ENV,
                DEFAULT_WATCHDOG_EVENT_CHECK_INTERVAL_TICKS as i64,
                1,
                1000,
            )? as u64,
        })
    }
}

/// Read one seconds-valued tunable. `exclusive_minimum` distinguishes the
/// interval knobs (which must stay positive so the loop cannot spin) from the
/// thresholds (which may sit at their documented lower bound).
fn seconds(
    name: &'static str,
    default: f64,
    minimum: f64,
    maximum: f64,
    exclusive_minimum: bool,
) -> Result<Duration> {
    let raw = read_raw(name).map_err(|error| anyhow::anyhow!("{error}"))?;
    parse_seconds(
        name,
        raw.as_deref(),
        default,
        minimum,
        maximum,
        exclusive_minimum,
    )
}

/// The pure half of [`seconds`], so the accepted grammar is testable without
/// mutating the process environment.
fn parse_seconds(
    name: &'static str,
    raw: Option<&str>,
    default: f64,
    minimum: f64,
    maximum: f64,
    exclusive_minimum: bool,
) -> Result<Duration> {
    let value = raw
        .map_or(Some(default), aiperf_core::env::parse_oracle_float)
        .filter(|value| {
            value.is_finite()
                && if exclusive_minimum {
                    *value > minimum
                } else {
                    *value >= minimum
                }
                && *value <= maximum
        })
        .with_context(|| {
            format!(
                "{} must be finite and in {}{minimum},{maximum}]",
                name,
                if exclusive_minimum { "(" } else { "[" }
            )
        })?;
    let duration = Duration::try_from_secs_f64(value)
        .with_context(|| format!("{} is not a representable duration", name))?;
    ensure!(!duration.is_zero(), "{} is below timer precision", name);
    Ok(duration)
}

/// Read one integer-valued tunable.
fn count(name: &'static str, default: i64, minimum: i64, maximum: i64) -> Result<i64> {
    let raw = read_raw(name).map_err(|error| anyhow::anyhow!("{error}"))?;
    parse_count(name, raw.as_deref(), default, minimum, maximum)
}

/// The pure half of [`count`], so the accepted grammar is testable without
/// mutating the process environment.
fn parse_count(
    name: &'static str,
    raw: Option<&str>,
    default: i64,
    minimum: i64,
    maximum: i64,
) -> Result<i64> {
    let value = match raw {
        None => default,
        Some(raw) => aiperf_core::env::parse_python_int(raw)
            .filter(|value| (minimum..=maximum).contains(value))
            .with_context(|| format!("{} must be an integer in {minimum}..={maximum}", name))?,
    };
    Ok(value)
}

/// Per-Pod history the engine keeps across ticks.
#[derive(Clone, Debug)]
struct Timeline {
    role: &'static str,
    first_seen: Duration,
    last_seen: Duration,
    last_transition: Duration,
    last_phase: String,
    phase_history: Vec<(Duration, String)>,
    last_restart_count: i32,
    pending_warned: bool,
    pending_critical_warned: bool,
    crashloop_warned: bool,
}

impl Timeline {
    fn new(role: &'static str, elapsed: Duration) -> Self {
        Self {
            role,
            first_seen: elapsed,
            last_seen: elapsed,
            last_transition: elapsed,
            last_phase: "Unknown".to_owned(),
            phase_history: Vec::new(),
            last_restart_count: 0,
            pending_warned: false,
            pending_critical_warned: false,
            crashloop_warned: false,
        }
    }
}

/// The pure diagnosis engine.
pub struct Watchdog {
    namespace: String,
    thresholds: Thresholds,
    /// Retained rendered findings, bounded by [`MAX_RETAINED_FINDINGS`].
    problems: Vec<Finding>,
    /// Severity counters over every finding ever recorded, including those
    /// past the retention budget.
    critical_count: usize,
    warning_count: usize,
    info_count: usize,
    timelines: BTreeMap<String, Timeline>,
    /// Dedup fingerprints, bounded by [`MAX_DEDUP_FINGERPRINTS`].
    seen: HashSet<String>,
    /// Set once the fingerprint budget is exhausted; from then on new
    /// conditions may be reported again rather than silently suppressed.
    dedup_exhausted: bool,
    completed: BTreeSet<String>,
    last_status: Duration,
    stale_namespaces: usize,
}

impl Watchdog {
    pub fn new(namespace: impl Into<String>, thresholds: Thresholds) -> Self {
        Self {
            namespace: namespace.into(),
            thresholds,
            problems: Vec::new(),
            critical_count: 0,
            warning_count: 0,
            info_count: 0,
            timelines: BTreeMap::new(),
            seen: HashSet::new(),
            dedup_exhausted: false,
            completed: BTreeSet::new(),
            last_status: Duration::ZERO,
            stale_namespaces: 0,
        }
    }

    /// Every finding recorded so far, in detection order.
    #[cfg(any(test, feature = "test-util"))]
    pub fn problems(&self) -> &[Finding] {
        &self.problems
    }

    /// Whether any critical finding has been recorded.
    #[cfg(any(test, feature = "test-util"))]
    pub fn has_critical(&self) -> bool {
        self.critical_count > 0
    }

    /// Analyze one Pod snapshot set, returning the findings it produced.
    pub fn observe_pods(&mut self, pods: &[PodSnapshot], elapsed: Duration) -> Vec<Finding> {
        let thresholds = self.thresholds;
        // One allocation per poll: the timeline is borrowed from
        // `self.timelines`/`self.completed` (split fields) for the whole loop
        // body, and `self.namespace` is cloned so no `&self` borrow overlaps.
        let namespace = self.namespace.clone();
        let mut findings = Vec::new();
        for pod in pods {
            let timeline =
                track_timeline(&mut self.timelines, &mut self.completed, &pod.name, elapsed);

            if pod.phase != timeline.last_phase {
                let previous = timeline.last_phase.clone();
                let time_in_previous = elapsed.saturating_sub(timeline.last_transition);
                timeline.last_transition = elapsed;
                if timeline.phase_history.len() >= MAX_PHASE_HISTORY {
                    timeline.phase_history.remove(0);
                }
                timeline.phase_history.push((elapsed, pod.phase.clone()));
                timeline.last_phase = pod.phase.clone();
                findings.push(
                    Finding::new(
                        Severity::Info,
                        "phase-transition",
                        format!(
                            "{}({}): {previous} -> {}  (in {previous} for {}, total +{})",
                            timeline.role,
                            short_pod_name(&pod.name),
                            pod.phase,
                            format_duration(time_in_previous),
                            format_duration(elapsed)
                        ),
                    )
                    .with_pod(&pod.name),
                );
            }

            if pod.phase == "Pending" {
                let pending_duration = elapsed.saturating_sub(timeline.first_seen);
                if pending_duration > thresholds.pending_critical_threshold
                    && !timeline.pending_critical_warned
                {
                    timeline.pending_critical_warned = true;
                    findings.push(
                        Finding::new(
                            Severity::Critical,
                            "pod-pending-critical",
                            format!(
                                "Pod {} stuck Pending for {}! Likely resource exhaustion or scheduling constraint.",
                                pod.name,
                                format_duration(pending_duration)
                            ),
                        )
                        .with_pod(&pod.name)
                        .with_suggestion(format!(
                            "1) kubectl describe pod -n {namespace} {} | tail -20\n  2) kubectl get ns | grep aiperf | wc -l  (check stale namespaces)\n  3) kubectl describe node | grep -A 10 'Allocated'",
                            pod.name
                        )),
                    );
                } else if pending_duration > thresholds.pending_threshold
                    && !timeline.pending_warned
                {
                    timeline.pending_warned = true;
                    findings.push(
                        Finding::new(
                            Severity::Warning,
                            "pod-pending",
                            format!(
                                "Pod {} Pending for {} (threshold: {}). May be waiting for resources.",
                                pod.name,
                                format_duration(pending_duration),
                                format_duration(thresholds.pending_threshold)
                            ),
                        )
                        .with_pod(&pod.name)
                        .with_suggestion(format!(
                            "kubectl describe pod -n {namespace} {} | tail -20",
                            pod.name
                        )),
                    );
                }
            }

            if pod.restarts > timeline.last_restart_count {
                let previous = timeline.last_restart_count;
                timeline.last_restart_count = pod.restarts;
                findings.push(
                    Finding::new(
                        Severity::Info,
                        "restart",
                        format!(
                            "Restart detected: {}({}) restarts {previous} -> {}",
                            timeline.role,
                            short_pod_name(&pod.name),
                            pod.restarts
                        ),
                    )
                    .with_pod(&pod.name),
                );
                if pod.restarts >= thresholds.crashloop_restart_threshold
                    && !timeline.crashloop_warned
                {
                    timeline.crashloop_warned = true;
                    findings.push(
                        Finding::new(
                            Severity::Critical,
                            "crash-loop",
                            format!(
                                "Pod {} restarted {}x - likely CrashLoopBackOff.",
                                pod.name, pod.restarts
                            ),
                        )
                        .with_pod(&pod.name)
                        .with_suggestion(format!(
                            "kubectl -n {namespace} logs {} --previous",
                            pod.name
                        )),
                    );
                }
            } else {
                timeline.last_restart_count = pod.restarts;
            }

            classify_container_states(
                pod,
                &namespace,
                &mut self.seen,
                &mut self.dedup_exhausted,
                &mut findings,
            );

            if !self.completed.contains(&pod.name)
                && matches!(pod.phase.as_str(), "Succeeded" | "Failed")
            {
                self.completed.insert(pod.name.clone());
                let age = elapsed.saturating_sub(timeline.first_seen);
                let role = timeline.role;
                if pod.phase == "Succeeded" {
                    findings.push(
                        Finding::new(
                            Severity::Info,
                            "pod-succeeded",
                            format!(
                                "{role}({}) completed successfully (age={}, +{})",
                                short_pod_name(&pod.name),
                                format_duration(age),
                                format_duration(elapsed)
                            ),
                        )
                        .with_pod(&pod.name),
                    );
                } else {
                    findings.push(
                        Finding::new(
                            Severity::Critical,
                            "pod-failed",
                            format!("Pod {} FAILED after {}.", pod.name, format_duration(age)),
                        )
                        .with_pod(&pod.name)
                        .with_suggestion(format!(
                            "kubectl -n {namespace} logs {} --all-containers",
                            pod.name
                        )),
                    );
                }
            }
        }
        self.record(findings)
    }

    /// Analyze the namespace's Events, newest first, returning the findings
    /// they produced. The reference monitor sorted by last timestamp and kept
    /// the newest page, so a noisy namespace cannot push fresh failures out of
    /// the bounded list.
    pub fn observe_events(&mut self, events: &[EventSnapshot]) -> Vec<Finding> {
        let mut ordered: Vec<&EventSnapshot> = events.iter().collect();
        ordered.sort_by(|left, right| {
            right
                .last_timestamp_seconds
                .cmp(&left.last_timestamp_seconds)
        });
        let mut findings = Vec::new();
        for event in ordered {
            let fingerprint = format!(
                "{}/{}/{}/{}",
                event.type_,
                event.involved_object,
                event.reason,
                clip(&event.message, 80)
            );
            if self.seen.contains(&fingerprint) {
                continue;
            }
            if classify_event(event, &mut findings) {
                self.remember(fingerprint);
            }
        }
        self.record(findings)
    }

    /// Report cluster GPU capacity once per observation.
    pub fn observe_nodes(&mut self, nodes: &[NodeSnapshot]) -> Vec<Finding> {
        let total: i64 = nodes.iter().map(|node| node.allocatable_gpu).sum();
        let mut findings = Vec::new();
        if total > 0 {
            findings.push(Finding::new(
                Severity::Info,
                "node-capacity",
                format!(
                    "Cluster GPUs: {total} allocatable across {} node(s)",
                    nodes.len()
                ),
            ));
        }
        self.record(findings)
    }

    /// Count leftover `aiperf-*` namespaces and warn above two.
    ///
    /// A namespace is stale only when its name carries the `aiperf-` prefix, it
    /// is neither the monitored namespace nor the operator namespace, it
    /// publishes a creation timestamp, and it is at least
    /// [`STALE_NAMESPACE_MIN_AGE_SECONDS`] old. The age gate keeps a benchmark
    /// that is starting right now from being reported as leftover, and the
    /// finding names the exact namespaces (with UIDs) so the operator deletes
    /// an inspected target rather than a name prefix.
    pub fn observe_namespaces(&mut self, namespaces: &[NamespaceSnapshot]) -> Vec<Finding> {
        let stale: Vec<&NamespaceSnapshot> = namespaces
            .iter()
            .filter(|namespace| {
                namespace.name.starts_with("aiperf-")
                    && namespace.name != self.namespace
                    && namespace.name != OPERATOR_NAMESPACE
                    && namespace
                        .age_seconds
                        .is_some_and(|age| age >= STALE_NAMESPACE_MIN_AGE_SECONDS)
            })
            .collect();
        self.stale_namespaces = stale.len();
        let mut findings = Vec::new();
        if stale.len() > 2 {
            let listed = stale
                .iter()
                .take(3)
                .map(|namespace| format!("{} (uid {})", namespace.name, namespace.uid))
                .collect::<Vec<_>>()
                .join(", ");
            let first = stale[0];
            findings.push(
                Finding::new(
                    Severity::Warning,
                    "stale-namespaces",
                    format!(
                        "Found {} stale aiperf-* namespaces older than {}s: {listed}. These consume cluster resources.",
                        stale.len(),
                        STALE_NAMESPACE_MIN_AGE_SECONDS
                    ),
                )
                .with_suggestion(format!(
                    "Confirm identity, then act on that one namespace:\n  kubectl get ns {} -o jsonpath='{{.metadata.uid}}'   # expect {}\n  aiperf kube cleanup --namespace {} --force   # deletes its finished workloads, not the namespace\n  kubectl delete namespace {}   # only if the namespace itself should go",
                    first.name, first.uid, first.name, first.name
                )),
            );
        } else if stale.is_empty() {
            findings.push(Finding::new(
                Severity::Info,
                "stale-namespaces",
                "Cluster clean - no stale namespaces",
            ));
        } else {
            findings.push(Finding::new(
                Severity::Info,
                "stale-namespaces",
                format!(
                    "Found {} other aiperf-* namespace(s) (within normal range)",
                    stale.len()
                ),
            ));
        }
        self.record(findings)
    }

    /// The periodic status line, when the status interval has elapsed.
    pub fn take_status_line(&mut self, elapsed: Duration) -> Option<String> {
        if elapsed.saturating_sub(self.last_status) < self.thresholds.status_interval {
            return None;
        }
        self.last_status = elapsed;
        let pods = self.timelines.len();
        // Counters, not a scan of the retained findings: the retained list is
        // bounded and may have dropped older entries.
        let dedup = if self.dedup_exhausted {
            " dedup_exhausted=true"
        } else {
            ""
        };
        Some(format!(
            "[WATCHDOG] status: ns={} elapsed={} pods={pods} stale_ns={} critical={} warnings={}{dedup}\n",
            self.namespace,
            format_duration(elapsed),
            self.stale_namespaces,
            self.critical_count,
            self.warning_count
        ))
    }

    fn record(&mut self, findings: Vec<Finding>) -> Vec<Finding> {
        for finding in &findings {
            match finding.severity {
                Severity::Critical => self.critical_count += 1,
                Severity::Warning => self.warning_count += 1,
                Severity::Info => self.info_count += 1,
            }
            if self.problems.len() < MAX_RETAINED_FINDINGS {
                self.problems.push(finding.clone());
            }
        }
        findings
    }

    /// Retain a dedup fingerprint within the budget. Past the budget the
    /// fingerprint is dropped and [`Self::dedup_exhausted`] records that
    /// deduplication is degraded, so a condition may be reported again.
    fn remember(&mut self, fingerprint: String) -> bool {
        remember_fingerprint(&mut self.seen, &mut self.dedup_exhausted, fingerprint)
    }
}

/// Track one Pod, evicting the least recently seen Pod when the budget is
/// full, and bound each Pod's phase history. Takes the two maps it touches
/// rather than the whole watchdog, so the returned timeline borrows only
/// `timelines` and the caller keeps using the dedup state alongside it.
fn track_timeline<'a>(
    timelines: &'a mut BTreeMap<String, Timeline>,
    completed: &mut BTreeSet<String>,
    name: &str,
    elapsed: Duration,
) -> &'a mut Timeline {
    if !timelines.contains_key(name) && timelines.len() >= MAX_TRACKED_PODS {
        let evicted = timelines
            .iter()
            .min_by_key(|(_, timeline)| timeline.last_seen)
            .map(|(name, _)| name.clone());
        if let Some(evicted) = evicted {
            // The completed marker is bounded with the Pod it belongs to;
            // a Pod that reappears after eviction is re-reported, which is
            // the documented degradation rather than unbounded growth.
            timelines.remove(&evicted);
            completed.remove(&evicted);
        }
    }
    let timeline = timelines
        .entry(name.to_owned())
        .or_insert_with(|| Timeline::new(pod_role(name), elapsed));
    timeline.last_seen = elapsed;
    timeline
}

/// Retain a dedup fingerprint within the budget. Past the budget the
/// fingerprint is dropped and `exhausted` records that deduplication is
/// degraded, so a condition may be reported again rather than silently
/// suppressed.
fn remember_fingerprint(
    seen: &mut HashSet<String>,
    exhausted: &mut bool,
    fingerprint: String,
) -> bool {
    if seen.len() >= MAX_DEDUP_FINGERPRINTS {
        *exhausted = true;
        return true;
    }
    seen.insert(fingerprint)
}

/// Detect problematic container states on one Pod. Each (pod, container,
/// reason) is reported once.
fn classify_container_states(
    pod: &PodSnapshot,
    namespace: &str,
    seen: &mut HashSet<String>,
    dedup_exhausted: &mut bool,
    findings: &mut Vec<Finding>,
) {
    for container in &pod.containers {
        match container.phase {
            ContainerPhase::Waiting => {
                let Some(reason) = container.reason.as_deref() else {
                    continue;
                };
                if !matches!(
                    reason,
                    "CrashLoopBackOff"
                        | "ImagePullBackOff"
                        | "ErrImagePull"
                        | "ErrImageNeverPull"
                        | "CreateContainerConfigError"
                        | "InvalidImageName"
                ) {
                    continue;
                }
                let fingerprint = format!("{}/{}/{reason}", pod.name, container.name);
                if !remember_fingerprint(seen, dedup_exhausted, fingerprint) {
                    continue;
                }
                let detail = clip(container.message.as_deref().unwrap_or("N/A"), 100);
                let hint = if matches!(
                    reason,
                    "ImagePullBackOff" | "ErrImagePull" | "ErrImageNeverPull"
                ) {
                    " -- For locally built images, use: --image-pull-policy IfNotPresent (or imagePullPolicy: IfNotPresent in YAML)"
                } else {
                    ""
                };
                findings.push(
                    Finding::new(
                        Severity::Critical,
                        format!("container-{}", reason.to_ascii_lowercase()),
                        format!(
                            "{} in {}: {reason} - {detail}{hint}",
                            container.name, pod.name
                        ),
                    )
                    .with_pod(&pod.name),
                );
            }
            ContainerPhase::Terminated => {
                if container.reason.as_deref() == Some("OOMKilled") {
                    let fingerprint = format!("{}/{}/OOMKilled", pod.name, container.name);
                    if remember_fingerprint(seen, dedup_exhausted, fingerprint) {
                        findings.push(
                            Finding::new(
                                Severity::Critical,
                                "oom-killed",
                                format!(
                                    "{} in {}: OOMKilled. Process exceeded memory limits.",
                                    container.name, pod.name
                                ),
                            )
                            .with_pod(&pod.name)
                            .with_suggestion("Increase memory limits in benchmark config."),
                        );
                    }
                } else if container.exit_code == Some(137) {
                    let fingerprint = format!("{}/{}/sigkill-137", pod.name, container.name);
                    if remember_fingerprint(seen, dedup_exhausted, fingerprint) {
                        findings.push(
                            Finding::new(
                                Severity::Warning,
                                "sigkill",
                                format!(
                                    "{} in {}: killed by SIGKILL (exit 137). May be pod eviction due to node memory pressure.",
                                    container.name, pod.name
                                ),
                            )
                            .with_pod(&pod.name)
                            .with_suggestion(format!(
                                "1) kubectl describe pod -n {namespace} {} | grep -A5 'Status'\n  2) kubectl get events -n {namespace} --field-selector involvedObject.name={} | grep Evict\n  3) kubectl describe node | grep -A5 'Conditions'",
                                pod.name, pod.name
                            )),
                        );
                    }
                } else if let Some(exit_code) = container.exit_code
                    && exit_code != 0
                {
                    let fingerprint = format!("{}/{}/exit-{exit_code}", pod.name, container.name);
                    if remember_fingerprint(seen, dedup_exhausted, fingerprint) {
                        findings.push(
                            Finding::new(
                                Severity::Warning,
                                "container-exit",
                                format!(
                                    "{} in {}: exit code {exit_code} (reason: {})",
                                    container.name,
                                    pod.name,
                                    container.reason.as_deref().unwrap_or("Completed")
                                ),
                            )
                            .with_pod(&pod.name),
                        );
                    }
                }
            }
            ContainerPhase::Running | ContainerPhase::Unknown => {}
        }
    }
}

/// Classify one Event. Returns whether it matched a handler (and so should be
/// fingerprinted by the caller).
fn classify_event(event: &EventSnapshot, findings: &mut Vec<Finding>) -> bool {
    let message = clip(&event.message, 120);
    match event.reason.as_str() {
        "FailedScheduling" => {
            let severity = if event.message.contains("Insufficient") {
                Severity::Critical
            } else {
                Severity::Warning
            };
            findings.push(
                Finding::new(
                    severity,
                    "scheduling-failure",
                    format!("{}: FailedScheduling - {message}", event.involved_object),
                )
                .with_pod(&event.involved_object)
                .with_suggestion(
                    "kubectl get ns | grep aiperf- | wc -l  (clean up stale namespaces if > 5)",
                ),
            );
            true
        }
        "FailedMount" | "FailedAttachVolume" => {
            findings.push(
                Finding::new(
                    Severity::Warning,
                    "volume-issue",
                    format!("{}: {} - {message}", event.involved_object, event.reason),
                )
                .with_pod(&event.involved_object),
            );
            true
        }
        "BackOff" if event.type_ == "Warning" => {
            findings.push(
                Finding::new(
                    Severity::Warning,
                    "container-backoff",
                    format!("{}: BackOff - {message}", event.involved_object),
                )
                .with_pod(&event.involved_object),
            );
            true
        }
        "Evicted" => {
            findings.push(
                Finding::new(
                    Severity::Critical,
                    "pod-evicted",
                    format!("{}: Evicted - {message}", event.involved_object),
                )
                .with_pod(&event.involved_object)
                .with_suggestion(
                    "Node under memory/disk pressure. Reduce worker count or pod memory limits.",
                ),
            );
            true
        }
        "Killing" => {
            findings.push(
                Finding::new(
                    Severity::Info,
                    "killing",
                    format!(
                        "Event: {} being killed - {}",
                        event.involved_object,
                        clip(&event.message, 100)
                    ),
                )
                .with_pod(&event.involved_object),
            );
            true
        }
        _ => false,
    }
}

/// Pod role from its name, matching the reference monitor's classification.
fn pod_role(name: &str) -> &'static str {
    if name.contains("controller") {
        "controller"
    } else if name.contains("worker") {
        "worker"
    } else {
        "unknown"
    }
}

/// The unique pod-name suffix, keeping generated names distinguishable.
fn short_pod_name(name: &str) -> &str {
    name.rsplit_once('-').map_or(name, |(_, suffix)| suffix)
}

/// Human-readable duration: `42s` under a minute, `3m07s` above.
fn format_duration(duration: Duration) -> String {
    let seconds = duration.as_secs_f64();
    if seconds < 60.0 {
        format!("{seconds:.0}s")
    } else {
        format!(
            "{}m{:02}s",
            duration.as_secs() / 60,
            duration.as_secs() % 60
        )
    }
}

/// Clip a message to `limit` characters, on a character boundary.
fn clip(text: &str, limit: usize) -> String {
    if text.chars().count() <= limit {
        return text.to_owned();
    }
    text.chars().take(limit).collect()
}

/// Map a Kubernetes Pod into the engine's snapshot.
fn pod_snapshot(pod: &K8sPod) -> PodSnapshot {
    let phase = pod
        .status
        .as_ref()
        .and_then(|status| status.phase.clone())
        .unwrap_or_else(|| "Unknown".to_owned());
    let mut containers = Vec::new();
    let mut all_ready = true;
    let mut restarts = 0_i32;
    let statuses = pod
        .status
        .as_ref()
        .and_then(|status| status.container_statuses.as_ref())
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let init_statuses = pod
        .status
        .as_ref()
        .and_then(|status| status.init_container_statuses.as_ref())
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    for status in statuses.iter().chain(init_statuses) {
        restarts += status.restart_count;
        all_ready &= status.ready;
        containers.push(container_snapshot(status));
    }
    if containers.is_empty() {
        all_ready = false;
    }
    PodSnapshot {
        name: pod.metadata.name.clone().unwrap_or_default(),
        ready: all_ready && phase == "Running",
        phase,
        restarts,
        containers,
    }
}

/// Map one Kubernetes container status into the engine's snapshot.
fn container_snapshot(status: &ContainerStatus) -> ContainerSnapshot {
    let (phase, reason, message, exit_code) = match &status.state {
        None => (ContainerPhase::Unknown, None, None, None),
        Some(K8sContainerState {
            running: Some(_), ..
        }) => (ContainerPhase::Running, None, None, None),
        Some(K8sContainerState {
            waiting: Some(waiting),
            ..
        }) => (
            ContainerPhase::Waiting,
            waiting.reason.clone(),
            waiting
                .message
                .clone()
                .map(aiperf_core::model::exchange::redact::redact_diagnostic),
            None,
        ),
        Some(K8sContainerState {
            terminated: Some(terminated),
            ..
        }) => (
            ContainerPhase::Terminated,
            terminated.reason.clone(),
            terminated
                .message
                .clone()
                .map(aiperf_core::model::exchange::redact::redact_diagnostic),
            Some(terminated.exit_code),
        ),
        Some(_) => (ContainerPhase::Unknown, None, None, None),
    };
    ContainerSnapshot {
        name: status.name.clone(),
        ready: status.ready,
        phase,
        reason,
        message,
        exit_code,
    }
}

/// Map a Kubernetes Event into the engine's snapshot.
fn event_snapshot(event: &Event) -> EventSnapshot {
    EventSnapshot {
        type_: event.type_.clone().unwrap_or_else(|| "Normal".to_owned()),
        reason: event.reason.clone().unwrap_or_default(),
        message: aiperf_core::model::exchange::redact::redact_diagnostic(
            event.message.clone().unwrap_or_default(),
        ),
        involved_object: event.involved_object.name.clone().unwrap_or_default(),
        last_timestamp_seconds: event
            .last_timestamp
            .as_ref()
            .map(|time| time.0.timestamp())
            .or_else(|| event.event_time.as_ref().map(|time| time.0.timestamp())),
    }
}

/// Map a Kubernetes Node into the engine's snapshot.
fn node_snapshot(node: &K8sNode) -> NodeSnapshot {
    let allocatable_gpu = node
        .status
        .as_ref()
        .and_then(|status| status.allocatable.as_ref())
        .and_then(|allocatable| allocatable.get("nvidia.com/gpu"))
        .and_then(|quantity| quantity.0.parse::<i64>().ok())
        .unwrap_or(0);
    NodeSnapshot {
        name: node.metadata.name.clone().unwrap_or_default(),
        allocatable_gpu,
    }
}

/// Depth of the watchdog's diagnostic queue. Deep enough to absorb a burst of
/// findings between status lines, bounded so a stalled reader cannot make the
/// monitor retain an unbounded backlog.
const DIAGNOSTIC_QUEUE_DEPTH: usize = 256;

/// Bounded, non-blocking delivery of watchdog diagnostics to stderr.
///
/// The monitor shares a current-thread runtime and a `select!` loop with CR
/// observation, controller progress and Ctrl-C handling, so a synchronous
/// stderr write would let a stalled reader (an open pipe nobody drains) block
/// the whole follower — including its ability to observe that the job already
/// finished. Findings are admitted with `try_send` into a bounded channel
/// drained by a detached writer thread; a full channel drops the line and
/// counts it, and shutdown never waits for a stuck sink.
struct Diagnostics {
    sender: Option<std::sync::mpsc::SyncSender<String>>,
    dropped: usize,
}

impl Diagnostics {
    fn new() -> Self {
        let (sender, receiver) = std::sync::mpsc::sync_channel::<String>(DIAGNOSTIC_QUEUE_DEPTH);
        // Detached on purpose: a writer stuck on a stalled sink must not keep
        // the follower alive, and process exit reaps the thread.
        let _ = std::thread::Builder::new()
            .name("aiperf-watchdog-stderr".to_owned())
            .spawn(move || {
                for line in receiver.iter() {
                    let _ = aiperf_core::terminal::output::emit_err(&line);
                }
            });
        Self {
            sender: Some(sender),
            dropped: 0,
        }
    }

    /// Admit one line without blocking. Returns whether it was queued.
    fn emit(&mut self, line: &str) -> bool {
        let Some(sender) = self.sender.as_ref() else {
            return false;
        };
        admit(sender, &mut self.dropped, line)
    }
}

/// The admission policy behind [`Diagnostics::emit`], separated so the
/// non-blocking contract is testable without a thread or a real sink.
fn admit(sender: &std::sync::mpsc::SyncSender<String>, dropped: &mut usize, line: &str) -> bool {
    match sender.try_send(line.to_owned()) {
        Ok(()) => true,
        Err(std::sync::mpsc::TrySendError::Full(_)) => {
            *dropped += 1;
            false
        }
        Err(std::sync::mpsc::TrySendError::Disconnected(_)) => false,
    }
}

/// Whether a list failure is the apiserver refusing cluster-scope access.
fn is_scope_refusal(error: &kube::Error) -> bool {
    matches!(error, kube::Error::Api(status) if status.code == 403)
}

/// The live monitor: poll the followed job's Pods, the namespace's Events, the
/// cluster's Nodes, and the cluster's Namespaces, and emit findings to stderr.
///
/// It never returns an error, and it ends only when the caller drops the future
/// (the follow finished) or when a bad threshold configuration disables it with
/// a visible warning rather than failing the follow.
pub async fn monitor(client: Client, namespace: String, job_id: String) {
    let mut diagnostics = Diagnostics::new();
    let thresholds = match Thresholds::load() {
        Ok(thresholds) => thresholds,
        Err(error) => {
            // Even this one line goes through the sink: the follower must not
            // block on a stalled stderr reader.
            diagnostics.emit(&format!(
                "[WATCHDOG:WARNING] CLI watchdog disabled: {error}\n"
            ));
            return;
        }
    };
    let selector = format!(
        "{}={job_id}",
        aiperf_core::kubernetes_contracts::vocabulary::labels::JOB_ID
    );
    let pods: Api<Pod> = Api::namespaced(client.clone(), &namespace);
    let events: Api<Event> = Api::namespaced(client.clone(), &namespace);
    let nodes: Api<Node> = Api::all(client.clone());
    let namespaces: Api<K8sNamespace> = Api::all(client);
    let mut watchdog = Watchdog::new(namespace, thresholds);
    diagnostics.emit(&format!(
        "[WATCHDOG] monitoring started for {} job={} poll={} status={}\n",
        watchdog.namespace,
        job_id,
        format_duration(thresholds.poll_interval),
        format_duration(thresholds.status_interval)
    ));
    let started = Instant::now();
    let mut tick: u64 = 0;
    let mut pod_page_warned = false;
    let mut namespace_page_warned = false;
    let mut node_scope_refused = false;
    let mut namespace_scope_refused = false;
    loop {
        tick += 1;
        let elapsed = started.elapsed();
        match pods
            .list(
                &ListParams::default()
                    .labels(&selector)
                    .limit(MAX_WATCHDOG_PODS),
            )
            .await
        {
            Ok(list) => {
                let snapshots: Vec<PodSnapshot> = list.items.iter().map(pod_snapshot).collect();
                for finding in watchdog.observe_pods(&snapshots, elapsed) {
                    diagnostics.emit(&finding.render());
                }
                // A bounded page that continues means the job has more Pods
                // than this monitor covers; say so once instead of reporting
                // partial coverage as complete.
                if !pod_page_warned
                    && list
                        .metadata
                        .continue_
                        .as_ref()
                        .is_some_and(|token| !token.is_empty())
                {
                    pod_page_warned = true;
                    diagnostics.emit(&format!(
                        "[WATCHDOG:WARNING] Pod listing truncated at {MAX_WATCHDOG_PODS}; later Pods are not monitored\n"
                    ));
                }
            }
            Err(error) => tracing::debug!(%error, "watchdog pod list failed"),
        }
        if tick.is_multiple_of(thresholds.event_check_interval_ticks) {
            // Kubernetes does not return a page in timestamp order, so a
            // single bounded page cannot be trusted to contain the newest
            // events. Walk a bounded number of pages and let the engine sort.
            let mut snapshots: Vec<EventSnapshot> = Vec::new();
            let mut token: Option<String> = None;
            for _ in 0..MAX_WATCHDOG_EVENT_PAGES {
                let mut params = ListParams::default().limit(MAX_WATCHDOG_EVENTS);
                if let Some(token) = token.as_deref() {
                    params = params.continue_token(token);
                }
                match events.list(&params).await {
                    Ok(list) => {
                        snapshots.extend(list.items.iter().map(event_snapshot));
                        token = list.metadata.continue_.filter(|token| !token.is_empty());
                        if token.is_none() {
                            break;
                        }
                    }
                    Err(error) => {
                        tracing::debug!(%error, "watchdog event list failed");
                        break;
                    }
                }
            }
            if !snapshots.is_empty() {
                for finding in watchdog.observe_events(&snapshots) {
                    diagnostics.emit(&finding.render());
                }
            }
        }
        if tick == 2 {
            match nodes
                .list(&ListParams::default().limit(MAX_WATCHDOG_NODES))
                .await
            {
                Ok(list) => {
                    let snapshots: Vec<NodeSnapshot> =
                        list.items.iter().map(node_snapshot).collect();
                    for finding in watchdog.observe_nodes(&snapshots) {
                        diagnostics.emit(&finding.render());
                    }
                    // A partial page would report a cluster-wide GPU total
                    // computed from only some nodes; label it instead.
                    if list
                        .metadata
                        .continue_
                        .as_ref()
                        .is_some_and(|token| !token.is_empty())
                    {
                        diagnostics.emit(&format!(
                            "[WATCHDOG:WARNING] Node listing truncated at {MAX_WATCHDOG_NODES}; the GPU total covers only the returned page\n"
                        ));
                    }
                }
                Err(error) if is_scope_refusal(&error) && !node_scope_refused => {
                    node_scope_refused = true;
                    diagnostics.emit(
                        "[WATCHDOG:INFO] Node capacity check skipped: no cluster-wide node list permission\n",
                    );
                }
                Err(error) => tracing::debug!(%error, "watchdog node list failed"),
            }
        }
        if tick == 3 {
            match namespaces
                .list(&ListParams::default().limit(MAX_WATCHDOG_NAMESPACES))
                .await
            {
                Ok(list) => {
                    let now = chrono::Utc::now();
                    let snapshots: Vec<NamespaceSnapshot> = list
                        .items
                        .iter()
                        .filter_map(|namespace| {
                            Some(NamespaceSnapshot {
                                name: namespace.metadata.name.clone()?,
                                uid: namespace.metadata.uid.clone().unwrap_or_default(),
                                age_seconds: namespace
                                    .metadata
                                    .creation_timestamp
                                    .as_ref()
                                    .map(|created| (now - created.0).num_seconds()),
                            })
                        })
                        .collect();
                    for finding in watchdog.observe_namespaces(&snapshots) {
                        diagnostics.emit(&finding.render());
                    }
                    // An incomplete namespace page could undercount stale
                    // namespaces while still reporting "Cluster clean".
                    if !namespace_page_warned
                        && list
                            .metadata
                            .continue_
                            .as_ref()
                            .is_some_and(|token| !token.is_empty())
                    {
                        namespace_page_warned = true;
                        diagnostics.emit(&format!(
                            "[WATCHDOG:WARNING] Namespace listing truncated at {MAX_WATCHDOG_NAMESPACES}; the stale-namespace count may be low\n"
                        ));
                    }
                }
                Err(error) if is_scope_refusal(&error) && !namespace_scope_refused => {
                    namespace_scope_refused = true;
                    diagnostics.emit(
                        "[WATCHDOG:INFO] Stale-namespace check skipped: no cluster-wide namespace list permission\n",
                    );
                }
                Err(error) => tracing::debug!(%error, "watchdog namespace list failed"),
            }
        }
        if let Some(line) = watchdog.take_status_line(elapsed) {
            let dropped = diagnostics.dropped;
            let line = line.trim_end();
            let line = if dropped > 0 {
                format!("{line} dropped={dropped}\n")
            } else {
                format!("{line}\n")
            };
            diagnostics.emit(&line);
        }
        tokio::time::sleep(thresholds.poll_interval).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn thresholds() -> Thresholds {
        Thresholds {
            poll_interval: Duration::from_secs(5),
            status_interval: Duration::from_secs(10),
            pending_threshold: Duration::from_secs(30),
            pending_critical_threshold: Duration::from_secs(90),
            crashloop_restart_threshold: 2,
            event_check_interval_ticks: 3,
        }
    }

    fn pod(name: &str, phase: &str) -> PodSnapshot {
        PodSnapshot {
            name: name.to_owned(),
            phase: phase.to_owned(),
            ready: phase == "Running",
            restarts: 0,
            containers: Vec::new(),
        }
    }

    fn seconds(value: u64) -> Duration {
        Duration::from_secs(value)
    }

    #[test]
    fn pending_pod_escalates_once_from_warning_to_critical() {
        let mut watchdog = Watchdog::new("bench", thresholds());
        let pending = [pod("aiperf-bench-workers-0-0", "Pending")];
        // The first observation reports the phase transition only.
        let first = watchdog.observe_pods(&pending, seconds(0));
        assert_eq!(first.len(), 1);
        assert_eq!(first[0].category, "phase-transition");
        assert_eq!(first[0].severity, Severity::Info);
        assert_eq!(
            first[0].message,
            "worker(0): Unknown -> Pending  (in Unknown for 0s, total +0s)"
        );
        assert!(watchdog.observe_pods(&pending, seconds(29)).is_empty());

        let warning = watchdog.observe_pods(&pending, seconds(31));
        assert_eq!(warning.len(), 1);
        assert_eq!(warning[0].severity, Severity::Warning);
        assert_eq!(warning[0].category, "pod-pending");
        assert_eq!(
            warning[0].message,
            "Pod aiperf-bench-workers-0-0 Pending for 31s (threshold: 30s). May be waiting for resources."
        );

        // The warning is not repeated on the next tick.
        assert!(watchdog.observe_pods(&pending, seconds(60)).is_empty());

        let critical = watchdog.observe_pods(&pending, seconds(91));
        assert_eq!(critical.len(), 1);
        assert_eq!(critical[0].severity, Severity::Critical);
        assert_eq!(critical[0].category, "pod-pending-critical");
        assert!(
            critical[0]
                .message
                .starts_with("Pod aiperf-bench-workers-0-0 stuck Pending for 1m31s!")
        );
        assert!(watchdog.observe_pods(&pending, seconds(120)).is_empty());
        assert!(watchdog.has_critical());
    }

    #[test]
    fn crash_loop_needs_a_restart_increase_at_the_threshold() {
        let mut watchdog = Watchdog::new("bench", thresholds());
        let mut running = pod("aiperf-bench-workers-0-1", "Running");
        let first = watchdog.observe_pods(&[running.clone()], seconds(0));
        assert_eq!(first.len(), 1);
        assert_eq!(first[0].category, "phase-transition");

        running.restarts = 1;
        let first = watchdog.observe_pods(&[running.clone()], seconds(5));
        assert_eq!(first.len(), 1);
        assert_eq!(first[0].category, "restart");
        assert_eq!(first[0].severity, Severity::Info);

        running.restarts = 2;
        let second = watchdog.observe_pods(&[running.clone()], seconds(10));
        assert_eq!(second.len(), 2);
        assert_eq!(second[1].category, "crash-loop");
        assert_eq!(second[1].severity, Severity::Critical);
        assert_eq!(
            second[1].message,
            "Pod aiperf-bench-workers-0-1 restarted 2x - likely CrashLoopBackOff."
        );
        assert_eq!(
            second[1].suggestion.as_deref(),
            Some("kubectl -n bench logs aiperf-bench-workers-0-1 --previous")
        );

        // A steady restart count is not a new restart.
        assert!(watchdog.observe_pods(&[running], seconds(15)).is_empty());
    }

    #[test]
    fn waiting_container_failures_are_reported_once_per_reason() {
        let mut watchdog = Watchdog::new("bench", thresholds());
        let mut broken = pod("aiperf-bench-workers-0-2", "Pending");
        broken.containers.push(ContainerSnapshot {
            name: "worker-0".to_owned(),
            ready: false,
            phase: ContainerPhase::Waiting,
            reason: Some("ImagePullBackOff".to_owned()),
            message: Some("Back-off pulling image \"aiperf:local\"".to_owned()),
            exit_code: None,
        });
        let findings = watchdog.observe_pods(&[broken.clone()], seconds(0));
        let image = findings
            .iter()
            .find(|finding| finding.category == "container-imagepullbackoff")
            .expect("image pull finding");
        assert_eq!(image.severity, Severity::Critical);
        assert!(image.message.contains("--image-pull-policy IfNotPresent"));
        assert!(
            watchdog
                .observe_pods(&[broken], seconds(5))
                .iter()
                .all(|finding| { finding.category != "container-imagepullbackoff" })
        );
    }

    #[test]
    fn terminated_containers_classify_oom_sigkill_and_nonzero_exit() {
        let mut watchdog = Watchdog::new("bench", thresholds());
        let mut failed = pod("aiperf-bench-workers-0-3", "Failed");
        failed.containers = vec![
            ContainerSnapshot {
                name: "oom".to_owned(),
                ready: false,
                phase: ContainerPhase::Terminated,
                reason: Some("OOMKilled".to_owned()),
                message: None,
                exit_code: Some(137),
            },
            ContainerSnapshot {
                name: "sigkill".to_owned(),
                ready: false,
                phase: ContainerPhase::Terminated,
                reason: Some("Error".to_owned()),
                message: None,
                exit_code: Some(137),
            },
            ContainerSnapshot {
                name: "exit".to_owned(),
                ready: false,
                phase: ContainerPhase::Terminated,
                reason: Some("Error".to_owned()),
                message: None,
                exit_code: Some(2),
            },
        ];
        let findings = watchdog.observe_pods(&[failed], seconds(12));
        let categories: Vec<&str> = findings
            .iter()
            .map(|finding| finding.category.as_str())
            .collect();
        assert!(categories.contains(&"oom-killed"));
        assert!(categories.contains(&"sigkill"));
        assert!(categories.contains(&"container-exit"));
        assert!(categories.contains(&"pod-failed"));
        let oom = findings
            .iter()
            .find(|finding| finding.category == "oom-killed")
            .expect("oom finding");
        assert_eq!(oom.severity, Severity::Critical);
        let exit = findings
            .iter()
            .find(|finding| finding.category == "container-exit")
            .expect("exit finding");
        assert_eq!(exit.severity, Severity::Warning);
        assert_eq!(
            exit.message,
            "exit in aiperf-bench-workers-0-3: exit code 2 (reason: Error)"
        );
    }

    #[test]
    fn events_are_classified_and_fingerprinted() {
        let mut watchdog = Watchdog::new("bench", thresholds());
        let events = vec![
            EventSnapshot {
                type_: "Warning".to_owned(),
                reason: "FailedScheduling".to_owned(),
                message: "0/4 nodes are available: 4 Insufficient nvidia.com/gpu.".to_owned(),
                involved_object: "aiperf-bench-workers-0-0".to_owned(),
                last_timestamp_seconds: Some(100),
            },
            EventSnapshot {
                type_: "Warning".to_owned(),
                reason: "FailedScheduling".to_owned(),
                message: "0/4 nodes are available: 4 node(s) had untolerated taint.".to_owned(),
                involved_object: "aiperf-bench-workers-0-1".to_owned(),
                last_timestamp_seconds: Some(101),
            },
            EventSnapshot {
                type_: "Warning".to_owned(),
                reason: "Evicted".to_owned(),
                message: "The node was low on resource: memory.".to_owned(),
                involved_object: "aiperf-bench-workers-0-2".to_owned(),
                last_timestamp_seconds: Some(102),
            },
            EventSnapshot {
                type_: "Warning".to_owned(),
                reason: "BackOff".to_owned(),
                message: "Back-off restarting failed container.".to_owned(),
                involved_object: "aiperf-bench-workers-0-3".to_owned(),
                last_timestamp_seconds: Some(103),
            },
            EventSnapshot {
                type_: "Normal".to_owned(),
                reason: "Scheduled".to_owned(),
                message: "Successfully assigned.".to_owned(),
                involved_object: "aiperf-bench-workers-0-4".to_owned(),
                last_timestamp_seconds: Some(104),
            },
        ];
        let findings = watchdog.observe_events(&events);
        let categories: Vec<&str> = findings
            .iter()
            .map(|finding| finding.category.as_str())
            .collect();
        // Newest first: BackOff (103), Evicted (102), FailedScheduling taint
        // (101), FailedScheduling Insufficient (100). The Normal Scheduled
        // event matches no handler.
        assert_eq!(
            categories,
            vec![
                "container-backoff",
                "pod-evicted",
                "scheduling-failure",
                "scheduling-failure"
            ]
        );
        assert_eq!(findings[0].severity, Severity::Warning);
        assert_eq!(findings[1].severity, Severity::Critical);
        assert_eq!(findings[2].severity, Severity::Warning);
        assert_eq!(findings[3].severity, Severity::Critical);
        assert!(
            findings[3]
                .message
                .contains("4 Insufficient nvidia.com/gpu")
        );

        // The same events on the next tick produce nothing new.
        assert!(watchdog.observe_events(&events).is_empty());
    }

    fn namespace(name: &str, uid: &str, age_seconds: i64) -> NamespaceSnapshot {
        NamespaceSnapshot {
            name: name.to_owned(),
            uid: uid.to_owned(),
            age_seconds: Some(age_seconds),
        }
    }

    #[test]
    fn stale_namespaces_warn_only_above_two() {
        let mut watchdog = Watchdog::new("bench", thresholds());
        let clean = watchdog.observe_namespaces(&[
            namespace("bench", "u0", 7200),
            namespace(OPERATOR_NAMESPACE, "u1", 7200),
        ]);
        assert_eq!(clean.len(), 1);
        assert_eq!(clean[0].severity, Severity::Info);
        assert_eq!(clean[0].message, "Cluster clean - no stale namespaces");

        let two = watchdog.observe_namespaces(&[
            namespace("bench", "u0", 7200),
            namespace("aiperf-old-a", "u2", 7200),
            namespace("aiperf-old-b", "u3", 7200),
        ]);
        assert_eq!(two[0].severity, Severity::Info);
        assert_eq!(
            two[0].message,
            "Found 2 other aiperf-* namespace(s) (within normal range)"
        );

        let three = watchdog.observe_namespaces(&[
            namespace("aiperf-old-a", "u2", 7200),
            namespace("aiperf-old-b", "u3", 7200),
            namespace("aiperf-old-c", "u4", 7200),
        ]);
        assert_eq!(three[0].severity, Severity::Warning);
        assert_eq!(
            three[0].message,
            "Found 3 stale aiperf-* namespaces older than 3600s: aiperf-old-a (uid u2), aiperf-old-b (uid u3), aiperf-old-c (uid u4). These consume cluster resources."
        );
        let suggestion = three[0].suggestion.as_deref().expect("suggestion");
        assert!(suggestion.contains("kubectl get ns aiperf-old-a -o jsonpath="));
        assert!(suggestion.contains("expect u2"));
        assert!(suggestion.contains("aiperf kube cleanup --namespace aiperf-old-a --force"));
    }

    #[test]
    fn young_or_unidentified_namespaces_are_never_stale() {
        let mut watchdog = Watchdog::new("bench", thresholds());
        // Three aiperf-* namespaces, but one is freshly created and one has no
        // creation timestamp: only the aged one can be stale.
        let findings = watchdog.observe_namespaces(&[
            namespace("aiperf-just-started", "u1", 5),
            NamespaceSnapshot {
                name: "aiperf-unknown-age".to_owned(),
                uid: "u2".to_owned(),
                age_seconds: None,
            },
            namespace("aiperf-old", "u3", 7200),
        ]);
        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0].severity, Severity::Info);
        assert_eq!(
            findings[0].message,
            "Found 1 other aiperf-* namespace(s) (within normal range)"
        );
    }

    #[test]
    fn node_capacity_is_reported_only_when_gpus_exist() {
        let mut watchdog = Watchdog::new("bench", thresholds());
        assert!(
            watchdog
                .observe_nodes(&[NodeSnapshot {
                    name: "cpu-only".to_owned(),
                    allocatable_gpu: 0,
                }])
                .is_empty()
        );
        let findings = watchdog.observe_nodes(&[
            NodeSnapshot {
                name: "gpu-a".to_owned(),
                allocatable_gpu: 4,
            },
            NodeSnapshot {
                name: "gpu-b".to_owned(),
                allocatable_gpu: 8,
            },
        ]);
        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0].category, "node-capacity");
        assert_eq!(
            findings[0].message,
            "Cluster GPUs: 12 allocatable across 2 node(s)"
        );
    }

    #[test]
    fn findings_render_with_the_documented_prefixes() {
        let finding = Finding::new(Severity::Critical, "crash-loop", "Pod x restarted 2x")
            .with_pod("x")
            .with_suggestion("kubectl logs x --previous");
        assert_eq!(
            finding.render(),
            "[WATCHDOG:CRITICAL] Pod x restarted 2x\n[WATCHDOG]  -> kubectl logs x --previous\n"
        );
        assert_eq!(
            Finding::new(Severity::Info, "x", "y").render(),
            "[WATCHDOG:INFO] y\n"
        );
    }

    #[test]
    fn status_line_respects_the_status_interval() {
        let mut watchdog = Watchdog::new("bench", thresholds());
        assert!(watchdog.take_status_line(seconds(0)).is_none());
        let line = watchdog.take_status_line(seconds(10)).expect("status line");
        assert_eq!(
            line,
            "[WATCHDOG] status: ns=bench elapsed=10s pods=0 stale_ns=0 critical=0 warnings=0\n"
        );
        assert!(watchdog.take_status_line(seconds(15)).is_none());
        assert!(watchdog.take_status_line(seconds(20)).is_some());
    }

    #[test]
    fn pod_snapshot_maps_container_states_and_restarts() {
        let pod: K8sPod = serde_json::from_value(serde_json::json!({
            "apiVersion": "v1",
            "kind": "Pod",
            "metadata": {"name": "aiperf-bench-workers-0-0"},
            "status": {
                "phase": "Running",
                "containerStatuses": [
                    {"name": "worker-0", "ready": true, "restartCount": 1, "state": {"running": {}}},
                    {"name": "worker-1", "ready": false, "restartCount": 2,
                     "state": {"waiting": {"reason": "CrashLoopBackOff", "message": "back-off"}}}
                ],
                "initContainerStatuses": [
                    {"name": "init", "ready": true, "restartCount": 0,
                     "state": {"terminated": {"reason": "Completed", "exitCode": 0}}}
                ]
            }
        }))
        .expect("pod");
        let snapshot = pod_snapshot(&pod);
        assert_eq!(snapshot.name, "aiperf-bench-workers-0-0");
        assert_eq!(snapshot.phase, "Running");
        assert_eq!(snapshot.restarts, 3);
        assert!(!snapshot.ready);
        assert_eq!(snapshot.containers.len(), 3);
        assert_eq!(snapshot.containers[0].phase, ContainerPhase::Running);
        assert!(snapshot.containers[0].ready);
        assert_eq!(snapshot.containers[1].phase, ContainerPhase::Waiting);
        assert_eq!(
            snapshot.containers[1].reason.as_deref(),
            Some("CrashLoopBackOff")
        );
        assert_eq!(snapshot.containers[2].phase, ContainerPhase::Terminated);
        assert_eq!(snapshot.containers[2].exit_code, Some(0));
    }

    #[test]
    fn pod_snapshot_marks_a_pod_without_container_statuses_unready() {
        let pod: K8sPod = serde_json::from_value(serde_json::json!({
            "apiVersion": "v1",
            "kind": "Pod",
            "metadata": {"name": "pending-pod"},
            "status": {"phase": "Pending"}
        }))
        .expect("pod");
        let snapshot = pod_snapshot(&pod);
        assert_eq!(snapshot.phase, "Pending");
        assert!(!snapshot.ready);
        assert!(snapshot.containers.is_empty());
    }

    #[test]
    fn event_and_node_snapshots_map_the_relevant_fields() {
        let event: Event = serde_json::from_value(serde_json::json!({
            "apiVersion": "v1",
            "kind": "Event",
            "metadata": {"name": "e"},
            "type": "Warning",
            "reason": "FailedScheduling",
            "message": "0/4 nodes are available",
            "lastTimestamp": "2026-11-03T12:00:00Z",
            "involvedObject": {"kind": "Pod", "name": "aiperf-bench-workers-0-0"}
        }))
        .expect("event");
        let snapshot = event_snapshot(&event);
        assert_eq!(snapshot.type_, "Warning");
        assert_eq!(snapshot.reason, "FailedScheduling");
        assert_eq!(snapshot.involved_object, "aiperf-bench-workers-0-0");
        assert_eq!(
            snapshot.last_timestamp_seconds,
            Some(1_793_707_200),
            "the Event's lastTimestamp becomes Unix seconds"
        );

        let node: Node = serde_json::from_value(serde_json::json!({
            "apiVersion": "v1",
            "kind": "Node",
            "metadata": {"name": "node-1"},
            "status": {"allocatable": {"cpu": "16", "nvidia.com/gpu": "4"}}
        }))
        .expect("node");
        let snapshot = node_snapshot(&node);
        assert_eq!(snapshot.name, "node-1");
        assert_eq!(snapshot.allocatable_gpu, 4);
    }

    #[test]
    fn durations_match_the_reference_formatting() {
        assert_eq!(format_duration(Duration::ZERO), "0s");
        assert_eq!(format_duration(seconds(42)), "42s");
        assert_eq!(format_duration(Duration::from_secs(187)), "3m07s");
        assert_eq!(format_duration(Duration::from_secs(300)), "5m00s");
    }

    #[test]
    fn pod_role_and_short_name_follow_the_reference_classification() {
        assert_eq!(pod_role("aiperf-bench-controller-0-0"), "controller");
        assert_eq!(pod_role("aiperf-bench-workers-0-1"), "worker");
        assert_eq!(pod_role("something-else"), "unknown");
        assert_eq!(short_pod_name("aiperf-bench-workers-0-1"), "1");
        assert_eq!(short_pod_name("plain"), "plain");
    }

    #[test]
    fn seconds_grammar_accepts_the_oracle_float_and_refuses_out_of_range() {
        let name = WATCHDOG_PENDING_THRESHOLD_ENV;
        assert_eq!(
            parse_seconds(name, None, 30.0, 1.0, 3600.0, false).expect("default"),
            seconds(30)
        );
        assert_eq!(
            parse_seconds(name, Some(" 45 "), 30.0, 1.0, 3600.0, false).expect("trimmed"),
            seconds(45)
        );
        assert_eq!(
            parse_seconds(name, Some("1_0"), 30.0, 1.0, 3600.0, false).expect("underscore"),
            seconds(10)
        );
        // The documented lower bound is inclusive for a threshold.
        assert_eq!(
            parse_seconds(name, Some("1"), 30.0, 1.0, 3600.0, false).expect("lower bound"),
            seconds(1)
        );
        for rejected in ["0", "3601", "-1", "nan", "inf", "abc", ""] {
            assert!(
                parse_seconds(name, Some(rejected), 30.0, 1.0, 3600.0, false).is_err(),
                "{rejected:?} must be refused"
            );
        }
        // Interval knobs keep an exclusive lower bound so the loop cannot spin.
        let interval = WATCHDOG_POLL_INTERVAL_ENV;
        assert!(parse_seconds(interval, Some("0"), 5.0, 0.0, 300.0, true).is_err());
        assert_eq!(
            parse_seconds(interval, Some("0.5"), 5.0, 0.0, 300.0, true).expect("sub-second"),
            Duration::from_millis(500)
        );
    }

    #[test]
    fn count_grammar_uses_the_shared_python_int_grammar() {
        let name = WATCHDOG_CRASHLOOP_RESTART_THRESHOLD_ENV;
        assert_eq!(parse_count(name, None, 2, 1, 100).expect("default"), 2);
        assert_eq!(
            parse_count(name, Some(" 5 "), 2, 1, 100).expect("trimmed"),
            5
        );
        assert_eq!(parse_count(name, Some("+5"), 2, 1, 100).expect("sign"), 5);
        assert_eq!(parse_count(name, Some("5.0"), 2, 1, 100).expect("float"), 5);
        assert_eq!(
            parse_count(name, Some("1_0"), 2, 1, 100).expect("underscore"),
            10
        );
        for rejected in ["0", "101", "5.5", "abc", ""] {
            assert!(
                parse_count(name, Some(rejected), 2, 1, 100).is_err(),
                "{rejected:?} must be refused"
            );
        }
    }

    #[test]
    fn events_without_a_timestamp_sort_last() {
        let mut watchdog = Watchdog::new("bench", thresholds());
        let events = vec![
            EventSnapshot {
                type_: "Warning".to_owned(),
                reason: "Evicted".to_owned(),
                message: "untimed".to_owned(),
                involved_object: "untimed".to_owned(),
                last_timestamp_seconds: None,
            },
            EventSnapshot {
                type_: "Warning".to_owned(),
                reason: "Evicted".to_owned(),
                message: "timed".to_owned(),
                involved_object: "timed".to_owned(),
                last_timestamp_seconds: Some(7),
            },
        ];
        let findings = watchdog.observe_events(&events);
        assert_eq!(findings.len(), 2);
        assert_eq!(findings[0].pod.as_deref(), Some("timed"));
        assert_eq!(findings[1].pod.as_deref(), Some("untimed"));
    }

    #[test]
    fn a_stalled_reader_never_blocks_admission() {
        // The receiver is never drained: this is the stalled-pipe case that a
        // synchronous stderr write would turn into a hung follower.
        let (sender, receiver) = std::sync::mpsc::sync_channel(2);
        let mut dropped = 0;
        assert!(admit(&sender, &mut dropped, "a"));
        assert!(admit(&sender, &mut dropped, "b"));
        // Full: admission must return immediately and count the loss.
        assert!(!admit(&sender, &mut dropped, "c"));
        assert_eq!(dropped, 1);
        // A closed reader is also non-blocking.
        drop(receiver);
        assert!(!admit(&sender, &mut dropped, "d"));
        assert_eq!(dropped, 1);
    }

    #[test]
    fn lifetime_retention_stays_bounded_under_churn() {
        let mut watchdog = Watchdog::new("bench", thresholds());
        for tick in 0..2000_u64 {
            // Half the Pods reach a terminal phase so the completed set is
            // exercised, not just the running timelines.
            let pods: Vec<PodSnapshot> = (0..8)
                .map(|index| {
                    let phase = if index % 2 == 0 {
                        "Succeeded"
                    } else {
                        "Running"
                    };
                    pod(&format!("aiperf-bench-workers-{tick}-{index}"), phase)
                })
                .collect();
            watchdog.observe_pods(&pods, seconds(tick));
            let events: Vec<EventSnapshot> = (0..8)
                .map(|index| EventSnapshot {
                    type_: "Warning".to_owned(),
                    reason: "Evicted".to_owned(),
                    message: format!("evicted-{tick}-{index}"),
                    involved_object: format!("pod-{tick}-{index}"),
                    last_timestamp_seconds: Some(tick as i64),
                })
                .collect();
            watchdog.observe_events(&events);
        }
        assert!(watchdog.problems().len() <= MAX_RETAINED_FINDINGS);
        assert!(watchdog.timelines.len() <= MAX_TRACKED_PODS);
        // The completed markers are bounded with the Pods they belong to.
        assert!(watchdog.completed.len() <= MAX_TRACKED_PODS);
        assert!(watchdog.seen.len() <= MAX_DEDUP_FINGERPRINTS);
        // Past the fingerprint budget deduplication is explicitly degraded
        // rather than silently suppressing new conditions.
        assert!(watchdog.dedup_exhausted);
        // Counters keep the full history even though the rendered list is
        // bounded.
        assert!(watchdog.critical_count > MAX_RETAINED_FINDINGS);
        for timeline in watchdog.timelines.values() {
            assert!(timeline.phase_history.len() <= MAX_PHASE_HISTORY);
        }
    }

    #[test]
    fn cluster_derived_messages_are_redacted_at_the_snapshot_boundary() {
        let pod: K8sPod = serde_json::from_value(serde_json::json!({
            "apiVersion": "v1",
            "kind": "Pod",
            "metadata": {"name": "p"},
            "status": {
                "phase": "Pending",
                "containerStatuses": [{
                    "name": "c", "ready": false, "restartCount": 0,
                    "state": {"waiting": {
                        "reason": "ImagePullBackOff",
                        "message": "pull https://user:secret@registry.example/img failed"
                    }}
                }]
            }
        }))
        .expect("pod");
        let snapshot = pod_snapshot(&pod);
        let message = snapshot.containers[0].message.clone().expect("message");
        assert!(
            !message.contains("secret"),
            "credential must not survive: {message}"
        );
    }
}
