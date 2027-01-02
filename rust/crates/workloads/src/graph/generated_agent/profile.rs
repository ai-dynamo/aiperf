// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The agent-loadgen schema-5 profile surface and its resolution.
//!
//! The authored shape is the oracle's TOML schema, accepted verbatim; the
//! byte-exact plan contract is defined against this file.
//!
//! The profile is untrusted input. The adapter owns the bounded no-follow read
//! and hands this module bytes; everything here is strict decoding plus
//! validation, with no I/O.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::graph::generated_agent::distribution::UIntDistribution;
use crate::graph::generated_agent::error::{Error, Result};
use crate::graph::generated_agent::limits::limits;

/// The only schema version this source accepts.
pub const GENERATOR_SCHEMA_VERSION: u32 = 5;

// The caps this module enforces are the `Limits` fields in
// [`crate::graph::generated_agent::limits`], read once per process and
// overridable through `AIPERF_GENERATED_AGENT_*`.
// They live there rather than here because the planner's eager budget enforces
// the same run-wide values, and two owners for one bound is how a profile gets
// validated against a cap the budget does not agree with.

/// An authored schema-5 profile.
///
/// Unknown fields fail, so a misspelled key is refused rather than silently
/// ignored.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeneratorConfig {
    /// Must be [`GENERATOR_SCHEMA_VERSION`].
    pub schema_version: u32,
    /// The plan's root seed. This is not a run-root derivation.
    #[serde(default)]
    pub seed: u64,
    /// How top-level session trees start.
    #[serde(default)]
    pub load: LoadOverrides,
    /// Turn counts, think time and output budgets.
    #[serde(default)]
    pub trajectory: TrajectoryOverrides,
    /// Token shapes for every segment class.
    #[serde(default)]
    pub tokens: TokenOverrides,
    /// Action probabilities.
    #[serde(default)]
    pub behavior: BehaviorOverrides,
    /// Compaction behaviour.
    #[serde(default)]
    pub compaction: CompactionOverrides,
    /// Subagent and swarm shape.
    #[serde(default)]
    pub subagents: SubagentOverrides,
    /// Tool classes and their timing.
    #[serde(default)]
    pub tools: ToolOverrides,
    /// Per-tree safety limits.
    #[serde(default)]
    pub limits: LimitOverrides,
}

/// The `[load]` section.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoadOverrides {
    /// Total top-level session trees generated for the finite run.
    pub num_sessions: Option<usize>,
    /// Number of closed-loop top-level session streams kept active.
    pub concurrent_sessions: Option<usize>,
    /// Ramp-up spacing between the first task in each active top-level stream.
    pub startup_interval_ms: Option<u64>,
    /// Delay before a completed top-level stream starts its next session tree.
    pub restart_delay_ms: Option<UIntDistribution>,
    /// Stop starting new session trees in the streams after this many minutes.
    pub duration_minutes: Option<f64>,
    /// Open-loop session arrivals from a rate schedule, instead of streams.
    pub arrivals: Option<ArrivalOverrides>,
}

/// A piecewise session arrival rate: one value per consecutive bucket.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArrivalOverrides {
    /// The length of one bucket.
    pub bucket_minutes: f64,
    /// Rates in sessions per minute; mutually exclusive with
    /// `requests_per_second`.
    pub sessions_per_minute: Option<Vec<f64>>,
    /// Rates in requests per second; mutually exclusive with
    /// `sessions_per_minute`.
    pub requests_per_second: Option<Vec<f64>>,
    /// How the rate changes inside the schedule.
    #[serde(default)]
    pub interpolation: Interpolation,
}

/// How the arrival rate changes inside the schedule.
#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Interpolation {
    /// Each bucket holds its rate constant.
    #[default]
    Step,
    /// The rate moves linearly between bucket midpoints.
    Linear,
}

/// Unit of an arrival schedule's rates.
#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RateUnit {
    /// Rates are sessions per minute.
    SessionsPerMinute,
    /// Rates are requests per second.
    RequestsPerSecond,
}

/// How top-level session trees start, after resolution.
#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ResolvedLoad {
    /// Closed-loop streams: each starts its next tree after the previous one ends.
    Streams {
        /// `None` runs until `duration_minutes` elapses.
        num_sessions: Option<usize>,
        /// How many streams are kept active.
        concurrent_sessions: usize,
        /// Ramp-up spacing between the first task in each active stream.
        startup_interval_ms: u64,
        /// Delay before a stream starts its next tree.
        restart_delay_ms: UIntDistribution,
        /// Stop starting new trees after this many minutes.
        duration_minutes: Option<f64>,
    },
    /// Open loop: trees start at arrival times sampled from a rate schedule.
    Arrivals {
        /// The length of one bucket.
        bucket_minutes: f64,
        /// The unit the rates are expressed in.
        rate_unit: RateUnit,
        /// One rate per bucket.
        rates: Vec<f64>,
        /// How the rate changes inside the schedule.
        interpolation: Interpolation,
    },
}

impl ResolvedLoad {
    /// A zero-delay closed-loop stream set; `streams(16, 8)` is the default load.
    #[must_use]
    pub fn streams(num_sessions: usize, concurrent_sessions: usize) -> Self {
        Self::Streams {
            num_sessions: Some(num_sessions),
            concurrent_sessions,
            startup_interval_ms: 0,
            restart_delay_ms: UIntDistribution::fixed(0),
            duration_minutes: None,
        }
    }
}

/// The `[trajectory]` section.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrajectoryOverrides {
    /// Turns per session.
    pub turns: Option<UIntDistribution>,
    /// Think time between turns.
    pub think_time_ms: Option<UIntDistribution>,
    /// Output budget per turn.
    pub output_tokens: Option<UIntDistribution>,
}

/// The `[tokens]` section.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TokenOverrides {
    /// The block size every input length is quantized to.
    pub block_size: Option<usize>,
    /// System-prompt size.
    pub system_prefix_tokens: Option<UIntDistribution>,
    /// Tool-catalog size.
    pub tool_catalog_tokens: Option<UIntDistribution>,
    /// Tree-scoped repository segment size.
    pub repository_tokens: Option<UIntDistribution>,
    /// Session-unique environment segment size.
    pub session_tokens: Option<UIntDistribution>,
    /// User-prompt size.
    pub user_tokens: Option<UIntDistribution>,
    /// Tool-result size.
    pub tool_result_tokens: Option<UIntDistribution>,
    /// The context window compaction is measured against.
    pub context_window_tokens: Option<usize>,
}

/// The `[behavior]` section.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BehaviorOverrides {
    /// Probability a turn calls one tool.
    pub tool_probability: Option<f64>,
    /// Probability a turn calls several tools in parallel.
    pub parallel_tool_probability: Option<f64>,
    /// Probability a turn spawns a subagent.
    pub subagent_probability: Option<f64>,
    /// Probability a turn spawns a swarm.
    pub swarm_probability: Option<f64>,
    /// Probability a turn completes the session.
    pub completion_probability: Option<f64>,
}

/// The `[compaction]` section.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompactionOverrides {
    /// Whether compaction can trigger.
    pub enabled: Option<bool>,
    /// The fraction of the context window that triggers compaction.
    pub trigger_fraction: Option<f64>,
    /// Summary input size.
    pub summary_input_tokens: Option<UIntDistribution>,
    /// Summary output budget.
    pub summary_output_tokens: Option<UIntDistribution>,
    /// How much recent context is retained after compaction.
    pub retained_recent_tokens: Option<usize>,
    /// Probability the first attempt aborts without mutating.
    pub abort_probability: Option<f64>,
    /// Probability a failed attempt is retried.
    pub retry_probability: Option<f64>,
    /// Maximum physical attempts in one operation.
    pub max_attempts: Option<usize>,
    /// How long after dispatch an aborted attempt is canceled.
    pub abort_after_ms: Option<UIntDistribution>,
}

/// The `[subagents]` section.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SubagentOverrides {
    /// Maximum nesting depth below the root.
    pub max_depth: Option<usize>,
    /// Turns per child session.
    pub turns: Option<UIntDistribution>,
    /// Children per spawn.
    pub fanout: Option<UIntDistribution>,
    /// Delay before a spawned child's first request.
    pub spawn_delay_ms: Option<UIntDistribution>,
    /// Probability a parent waits for its children.
    pub blocking_probability: Option<f64>,
}

/// The `[tools]` section.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolOverrides {
    /// The tool classes a turn may draw from.
    pub classes: Option<Vec<ToolClass>>,
    /// How many tools a parallel turn calls.
    pub parallel_count: Option<UIntDistribution>,
    /// Probability a failed call is retried.
    pub retry_probability: Option<f64>,
}

/// The `[limits]` section.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LimitOverrides {
    /// Maximum nodes in one tree.
    pub max_nodes: Option<usize>,
    /// Maximum sessions in one tree.
    pub max_sessions: Option<usize>,
    /// Cumulative input-token budget for one tree.
    pub max_total_input_tokens: Option<u64>,
}

/// One tool class a turn may draw from.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ToolClass {
    /// The class name, for example `read` or `shell`.
    pub name: String,
    /// The class's relative selection weight.
    pub weight: f64,
    /// The call's latency.
    pub latency_ms: UIntDistribution,
    /// The result's size in tokens.
    pub result_tokens: UIntDistribution,
    /// Probability the call fails.
    #[serde(default)]
    pub error_probability: f64,
}

/// A profile with every omitted field resolved to the oracle's neutral default.
///
/// This is the planner's input contract: [`crate::graph::generated_agent::plan::TreePlanner`] consumes
/// it and nothing else.
#[derive(Debug, Clone, Serialize)]
pub struct ResolvedGeneratorConfig {
    /// The plan's root seed.
    pub seed: u64,
    /// How trees start.
    pub load: ResolvedLoad,
    /// Turns per session.
    pub turns: UIntDistribution,
    /// Turns per child session.
    pub subagent_turns: UIntDistribution,
    /// Think time between turns.
    pub think_time_ms: UIntDistribution,
    /// Output budget per turn.
    pub output_tokens: UIntDistribution,
    /// The block size every input length is quantized to.
    pub block_size: usize,
    /// System-prompt size.
    pub system_prefix_tokens: UIntDistribution,
    /// Tool-catalog size.
    pub tool_catalog_tokens: UIntDistribution,
    /// Tree-scoped repository segment size.
    pub repository_tokens: UIntDistribution,
    /// Session-unique environment segment size.
    pub session_tokens: UIntDistribution,
    /// User-prompt size.
    pub user_tokens: UIntDistribution,
    /// Tool-result size.
    pub tool_result_tokens: UIntDistribution,
    /// The context window compaction is measured against.
    pub context_window_tokens: usize,
    /// Probability a turn calls one tool.
    pub tool_probability: f64,
    /// Probability a turn calls several tools in parallel.
    pub parallel_tool_probability: f64,
    /// Probability a turn spawns a subagent.
    pub subagent_probability: f64,
    /// Probability a turn spawns a swarm.
    pub swarm_probability: f64,
    /// Probability a turn completes the session.
    pub completion_probability: f64,
    /// Whether compaction can trigger.
    pub compaction_enabled: bool,
    /// The fraction of the context window that triggers compaction.
    pub compaction_trigger_fraction: f64,
    /// Summary input size.
    pub summary_input_tokens: UIntDistribution,
    /// Summary output budget.
    pub summary_output_tokens: UIntDistribution,
    /// How much recent context is retained after compaction.
    pub retained_recent_tokens: usize,
    /// Probability the first attempt aborts without mutating.
    pub compaction_abort_probability: f64,
    /// Probability a failed attempt is retried.
    pub compaction_retry_probability: f64,
    /// Maximum physical attempts in one operation.
    pub compaction_max_attempts: usize,
    /// How long after dispatch an aborted attempt is canceled.
    pub compaction_abort_after_ms: UIntDistribution,
    /// Maximum nesting depth below the root.
    pub max_depth: usize,
    /// Children per spawn.
    pub fanout: UIntDistribution,
    /// Delay before a spawned child's first request.
    pub spawn_delay_ms: UIntDistribution,
    /// Probability a parent waits for its children.
    pub blocking_probability: f64,
    /// The tool classes a turn may draw from.
    pub tool_classes: Vec<ToolClass>,
    /// How many tools a parallel turn calls.
    pub parallel_count: UIntDistribution,
    /// Probability a failed call is retried.
    pub retry_probability: f64,
    /// Maximum nodes in one tree.
    pub max_nodes: usize,
    /// Maximum sessions in one tree.
    pub max_sessions: usize,
    /// Cumulative input-token budget for one tree.
    pub max_total_input_tokens: u64,
}

impl GeneratorConfig {
    /// Decodes a profile from its TOML text.
    ///
    /// The caller owns the read; this function owns only the schema. Unknown
    /// fields and a wrong schema version are refused here.
    pub fn parse(text: &str) -> Result<Self> {
        // The version is validated before the strict struct parse so a wrong
        // version is reported as such rather than as an unknown field. Nothing
        // is ignored: the strict parse still rejects unknown fields and the
        // version must match exactly.
        let value: toml::Value = toml::from_str(text).map_err(|error| Error::Decode {
            message: format!("generator config is not valid TOML: {error}"),
        })?;
        let table = value.as_table().ok_or_else(|| Error::Decode {
            message: "generator config must be a TOML table".to_owned(),
        })?;
        let schema_version = table
            .get("schema_version")
            .ok_or_else(|| Error::Decode {
                message: "generator config is missing `schema_version`".to_owned(),
            })?
            .as_integer()
            .ok_or_else(|| Error::Decode {
                message: "generator config `schema_version` must be an integer".to_owned(),
            })?;
        if u32::try_from(schema_version) != Ok(GENERATOR_SCHEMA_VERSION) {
            return Err(Error::SchemaVersion {
                message: format!(
                    "unsupported generator schema version {schema_version}, expected {GENERATOR_SCHEMA_VERSION}"
                ),
            });
        }
        let config: Self = toml::from_str(text).map_err(|error| Error::Decode {
            message: error.to_string(),
        })?;
        Ok(config)
    }

    /// Resolves every omitted field to the oracle's neutral default.
    ///
    /// Validation of every distribution, probability and limit happens here,
    /// so a resolved config is always internally consistent.
    pub fn resolve(self) -> Result<ResolvedGeneratorConfig> {
        if self.schema_version != GENERATOR_SCHEMA_VERSION {
            return Err(Error::SchemaVersion {
                message: format!(
                    "unsupported generator schema version {}, expected {}",
                    self.schema_version, GENERATOR_SCHEMA_VERSION
                ),
            });
        }
        let mut resolved = ResolvedGeneratorConfig::defaults(self.seed);
        resolved.load = self.load.resolve()?;
        replace(&mut resolved.turns, self.trajectory.turns);
        replace(&mut resolved.think_time_ms, self.trajectory.think_time_ms);
        replace(&mut resolved.output_tokens, self.trajectory.output_tokens);
        replace(&mut resolved.block_size, self.tokens.block_size);
        replace(
            &mut resolved.system_prefix_tokens,
            self.tokens.system_prefix_tokens,
        );
        replace(
            &mut resolved.tool_catalog_tokens,
            self.tokens.tool_catalog_tokens,
        );
        replace(
            &mut resolved.repository_tokens,
            self.tokens.repository_tokens,
        );
        replace(&mut resolved.session_tokens, self.tokens.session_tokens);
        replace(&mut resolved.user_tokens, self.tokens.user_tokens);
        replace(
            &mut resolved.tool_result_tokens,
            self.tokens.tool_result_tokens,
        );
        replace(
            &mut resolved.context_window_tokens,
            self.tokens.context_window_tokens,
        );
        replace(
            &mut resolved.tool_probability,
            self.behavior.tool_probability,
        );
        replace(
            &mut resolved.parallel_tool_probability,
            self.behavior.parallel_tool_probability,
        );
        replace(
            &mut resolved.subagent_probability,
            self.behavior.subagent_probability,
        );
        replace(
            &mut resolved.swarm_probability,
            self.behavior.swarm_probability,
        );
        replace(
            &mut resolved.completion_probability,
            self.behavior.completion_probability,
        );
        replace(&mut resolved.compaction_enabled, self.compaction.enabled);
        replace(
            &mut resolved.compaction_trigger_fraction,
            self.compaction.trigger_fraction,
        );
        replace(
            &mut resolved.summary_input_tokens,
            self.compaction.summary_input_tokens,
        );
        replace(
            &mut resolved.summary_output_tokens,
            self.compaction.summary_output_tokens,
        );
        replace(
            &mut resolved.retained_recent_tokens,
            self.compaction.retained_recent_tokens,
        );
        replace(
            &mut resolved.compaction_abort_probability,
            self.compaction.abort_probability,
        );
        replace(
            &mut resolved.compaction_retry_probability,
            self.compaction.retry_probability,
        );
        replace(
            &mut resolved.compaction_max_attempts,
            self.compaction.max_attempts,
        );
        replace(
            &mut resolved.compaction_abort_after_ms,
            self.compaction.abort_after_ms,
        );
        replace(&mut resolved.max_depth, self.subagents.max_depth);
        replace(&mut resolved.subagent_turns, self.subagents.turns);
        replace(&mut resolved.fanout, self.subagents.fanout);
        replace(&mut resolved.spawn_delay_ms, self.subagents.spawn_delay_ms);
        replace(
            &mut resolved.blocking_probability,
            self.subagents.blocking_probability,
        );
        replace(&mut resolved.tool_classes, self.tools.classes);
        replace(&mut resolved.parallel_count, self.tools.parallel_count);
        replace(
            &mut resolved.retry_probability,
            self.tools.retry_probability,
        );
        replace(&mut resolved.max_nodes, self.limits.max_nodes);
        replace(&mut resolved.max_sessions, self.limits.max_sessions);
        replace(
            &mut resolved.max_total_input_tokens,
            self.limits.max_total_input_tokens,
        );
        resolved.validate()?;
        // AIPerf caps the per-tree limits for memory safety. A profile may
        // lower them but not raise them, and the refusal names the cap.
        let limits = limits()?;
        if resolved.max_nodes as u64 > limits.max_nodes {
            return Err(Error::Limit {
                limit: "limits.max_nodes".to_owned(),
                cap: limits.max_nodes,
                declared: resolved.max_nodes as u64,
            });
        }
        if resolved.max_sessions as u64 > limits.max_sessions {
            return Err(Error::Limit {
                limit: "limits.max_sessions".to_owned(),
                cap: limits.max_sessions,
                declared: resolved.max_sessions as u64,
            });
        }
        if resolved.max_total_input_tokens > limits.total_input_tokens {
            return Err(Error::Limit {
                limit: "limits.max_total_input_tokens".to_owned(),
                cap: limits.total_input_tokens,
                declared: resolved.max_total_input_tokens,
            });
        }
        Ok(resolved)
    }
}

impl LoadOverrides {
    /// Resolves the `[load]` section, rejecting a mixed streams/arrivals form.
    fn resolve(self) -> Result<ResolvedLoad> {
        let Some(arrivals) = self.arrivals else {
            let num_sessions = match (self.num_sessions, self.duration_minutes) {
                (None, Some(_)) => None,
                (num_sessions, _) => Some(num_sessions.unwrap_or(16)),
            };
            return Ok(ResolvedLoad::Streams {
                num_sessions,
                concurrent_sessions: self.concurrent_sessions.unwrap_or(8),
                startup_interval_ms: self.startup_interval_ms.unwrap_or(0),
                restart_delay_ms: self.restart_delay_ms.unwrap_or(UIntDistribution::fixed(0)),
                duration_minutes: self.duration_minutes,
            });
        };
        if self.num_sessions.is_some()
            || self.concurrent_sessions.is_some()
            || self.startup_interval_ms.is_some()
            || self.restart_delay_ms.is_some()
            || self.duration_minutes.is_some()
        {
            return Err(Error::Field {
                field: "load.arrivals".to_owned(),
                message: "replaces num_sessions, concurrent_sessions, startup_interval_ms, \
                          restart_delay_ms, and duration_minutes; remove them"
                    .to_owned(),
            });
        }
        let (rate_unit, rates) = match (arrivals.sessions_per_minute, arrivals.requests_per_second)
        {
            (Some(rates), None) => (RateUnit::SessionsPerMinute, rates),
            (None, Some(rates)) => (RateUnit::RequestsPerSecond, rates),
            _ => {
                return Err(Error::Field {
                    field: "load.arrivals".to_owned(),
                    message: "needs exactly one of sessions_per_minute or requests_per_second"
                        .to_owned(),
                });
            }
        };
        Ok(ResolvedLoad::Arrivals {
            bucket_minutes: arrivals.bucket_minutes,
            rate_unit,
            rates,
            interpolation: arrivals.interpolation,
        })
    }
}

/// Applies an override only when the profile authored it.
fn replace<T>(target: &mut T, value: Option<T>) {
    if let Some(value) = value {
        *target = value;
    }
}

impl ResolvedGeneratorConfig {
    /// Neutral defaults for every field a profile omits.
    ///
    /// There is no per-harness preset: traffic shape comes only from the
    /// profile, and the wire header dialect is chosen at run time.
    pub(crate) fn defaults(seed: u64) -> Self {
        Self {
            seed,
            load: ResolvedLoad::streams(16, 8),
            turns: UIntDistribution::uniform(4, 10),
            subagent_turns: UIntDistribution::uniform(2, 5),
            think_time_ms: UIntDistribution::log_normal(750.0, 0.8, 25, 15_000),
            output_tokens: UIntDistribution::log_normal(450.0, 0.9, 16, 4096),
            block_size: 16,
            system_prefix_tokens: UIntDistribution::fixed(7_000),
            tool_catalog_tokens: UIntDistribution::fixed(11_000),
            repository_tokens: UIntDistribution::log_normal(2_000.0, 0.7, 256, 12_000),
            session_tokens: UIntDistribution::uniform(128, 1024),
            user_tokens: UIntDistribution::log_normal(180.0, 0.9, 16, 4096),
            tool_result_tokens: UIntDistribution::log_normal(700.0, 1.1, 16, 16_384),
            context_window_tokens: 128_000,
            tool_probability: 0.48,
            parallel_tool_probability: 0.08,
            subagent_probability: 0.10,
            swarm_probability: 0.025,
            completion_probability: 0.10,
            compaction_enabled: true,
            compaction_trigger_fraction: 0.78,
            summary_input_tokens: UIntDistribution::uniform(256, 1024),
            summary_output_tokens: UIntDistribution::uniform(512, 2048),
            retained_recent_tokens: 8_192,
            compaction_abort_probability: 0.0,
            compaction_retry_probability: 0.0,
            compaction_max_attempts: 3,
            compaction_abort_after_ms: UIntDistribution::fixed(10),
            max_depth: 2,
            fanout: UIntDistribution::uniform(2, 4),
            spawn_delay_ms: UIntDistribution::uniform(5, 100),
            blocking_probability: 0.72,
            tool_classes: default_tool_classes(),
            parallel_count: UIntDistribution::uniform(2, 4),
            retry_probability: 0.35,
            max_nodes: 10_000,
            max_sessions: 1_000,
            max_total_input_tokens: 250_000_000,
        }
    }

    /// Applies the `--agent-arrival-rate-scale` override to an arrival schedule.
    ///
    /// `dataset.options.arrival_rate_scale` multiplies every rate in the
    /// schedule, so the resolved load differs from the profile's.
    /// A streams profile carries no arrival schedule, so the override is
    /// refused rather than silently ignored.
    pub fn apply_arrival_rate_scale(&mut self, scale: f64) -> Result<()> {
        if !scale.is_finite() || scale <= 0.0 {
            return Err(Error::Field {
                field: "dataset.options.arrival_rate_scale".to_owned(),
                message: format!("must be finite and positive, got {scale}"),
            });
        }
        match &mut self.load {
            ResolvedLoad::Arrivals { rates, .. } => {
                for rate in rates.iter_mut() {
                    *rate *= scale;
                }
                if rates.iter().any(|rate| !rate.is_finite()) {
                    return Err(Error::Field {
                        field: "dataset.options.arrival_rate_scale".to_owned(),
                        message: format!("scaling by {scale} overflows an arrival rate"),
                    });
                }
                Ok(())
            }
            ResolvedLoad::Streams { .. } => Err(Error::Field {
                field: "dataset.options.arrival_rate_scale".to_owned(),
                message: "an arrival-rate scale applies to an arrival schedule; this profile's \
                          load is streams"
                    .to_owned(),
            }),
        }
    }

    /// Applies a `source_paced` phase's `concurrency` override to a streams
    /// load.
    ///
    /// The override replaces `load.concurrent_sessions`, the number of root
    /// sessions kept in flight (not a request cap), and is re-checked against
    /// the load's own bounds. An arrival schedule has no stream count, so the
    /// override is refused rather than silently ignored.
    pub fn apply_concurrency_override(&mut self, concurrency: usize) -> Result<()> {
        match &mut self.load {
            ResolvedLoad::Streams {
                concurrent_sessions,
                ..
            } => {
                *concurrent_sessions = concurrency;
                self.load.validate().map_err(|error| match error {
                    Error::Field { field, message } if field == "load.concurrent_sessions" => {
                        Error::Field {
                            field: "phase.concurrency".to_owned(),
                            message: format!("overrides load.concurrent_sessions and {message}"),
                        }
                    }
                    other => other,
                })
            }
            ResolvedLoad::Arrivals { .. } => Err(Error::Field {
                field: "phase.concurrency".to_owned(),
                message: "a source_paced concurrency (--concurrency) replaces a streams \
                          profile's concurrent_sessions; this profile's load is an arrival \
                          schedule, which has no stream count"
                    .to_owned(),
            }),
        }
    }

    /// Checks every distribution, probability and limit.
    pub(crate) fn validate(&self) -> Result<()> {
        let limits = limits()?;
        self.load.validate()?;
        if self.block_size == 0 {
            return Err(Error::Field {
                field: "tokens.block_size".to_owned(),
                message: "token block size must be greater than zero".to_owned(),
            });
        }
        if self.block_size as u64 > limits.block_size {
            return Err(Error::Limit {
                limit: "tokens.block_size".to_owned(),
                cap: limits.block_size,
                declared: self.block_size as u64,
            });
        }
        if self.context_window_tokens < self.block_size {
            return Err(Error::Field {
                field: "tokens.context_window_tokens".to_owned(),
                message: "context window must be at least one token block".to_owned(),
            });
        }
        if self.context_window_tokens as u64 > limits.context_window_tokens {
            return Err(Error::Limit {
                limit: "tokens.context_window_tokens".to_owned(),
                cap: limits.context_window_tokens,
                declared: self.context_window_tokens as u64,
            });
        }
        if self.max_depth as u64 > limits.depth {
            return Err(Error::Limit {
                limit: "subagents.max_depth".to_owned(),
                cap: limits.depth,
                declared: self.max_depth as u64,
            });
        }
        if self.max_nodes == 0 || self.max_sessions == 0 || self.max_total_input_tokens == 0 {
            return Err(Error::Field {
                field: "limits".to_owned(),
                message: "generation limits must be greater than zero".to_owned(),
            });
        }
        // Every distribution is checked against the cap that would refuse its
        // value anyway, grouped by what the value is. A bound the planner only
        // applies *after* allocating for the value is not a bound: `segment`
        // builds one label per token block from whatever the prefix
        // distributions sample, so an uncapped `system_prefix_tokens` allocates
        // its labels long before the tree-level stored-token budget is charged.
        for (name, distribution) in [
            ("system prefix tokens", &self.system_prefix_tokens),
            ("tool catalog tokens", &self.tool_catalog_tokens),
            ("repository tokens", &self.repository_tokens),
            ("session tokens", &self.session_tokens),
            ("user tokens", &self.user_tokens),
            ("tool result tokens", &self.tool_result_tokens),
            ("summary input tokens", &self.summary_input_tokens),
        ] {
            distribution.validate(name, limits.stored_tree_tokens)?;
        }
        for (name, distribution) in [
            ("turns", &self.turns),
            ("subagent turns", &self.subagent_turns),
            ("subagent fanout", &self.fanout),
            ("parallel tool count", &self.parallel_count),
        ] {
            distribution.validate(name, limits.max_nodes)?;
        }
        for (name, distribution) in [
            ("think time", &self.think_time_ms),
            ("compaction abort delay", &self.compaction_abort_after_ms),
            ("spawn delay", &self.spawn_delay_ms),
        ] {
            distribution.validate(name, limits.delay_ms)?;
        }
        for (name, distribution) in [
            ("output tokens", &self.output_tokens),
            ("summary output tokens", &self.summary_output_tokens),
        ] {
            distribution.validate(name, u32::MAX as u64)?;
        }
        for (name, distribution) in [
            ("turns", &self.turns),
            ("subagent turns", &self.subagent_turns),
            ("output tokens", &self.output_tokens),
            ("summary output tokens", &self.summary_output_tokens),
            ("subagent fanout", &self.fanout),
            ("parallel tool count", &self.parallel_count),
        ] {
            if distribution.bounds().0 == 0 {
                return Err(Error::Field {
                    field: name.to_owned(),
                    message: "must always be greater than zero".to_owned(),
                });
            }
        }
        for (name, probability) in [
            ("tool_probability", self.tool_probability),
            ("parallel_tool_probability", self.parallel_tool_probability),
            ("subagent_probability", self.subagent_probability),
            ("swarm_probability", self.swarm_probability),
            ("completion_probability", self.completion_probability),
            ("blocking_probability", self.blocking_probability),
            ("retry_probability", self.retry_probability),
            (
                "compaction_abort_probability",
                self.compaction_abort_probability,
            ),
            (
                "compaction_retry_probability",
                self.compaction_retry_probability,
            ),
        ] {
            validate_probability(name, probability)?;
        }
        if self.compaction_max_attempts == 0 {
            return Err(Error::Field {
                field: "compaction.max_attempts".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }
        if (self.compaction_abort_probability > 0.0 || self.compaction_retry_probability > 0.0)
            && self.compaction_max_attempts < 2
        {
            return Err(Error::Field {
                field: "compaction.max_attempts".to_owned(),
                message: "must be at least two when retries are enabled".to_owned(),
            });
        }
        let action_total = self.tool_probability
            + self.parallel_tool_probability
            + self.subagent_probability
            + self.swarm_probability
            + self.completion_probability;
        if action_total > 1.0 {
            return Err(Error::Field {
                field: "behavior".to_owned(),
                message: "action probabilities sum to more than one".to_owned(),
            });
        }
        if !self.compaction_trigger_fraction.is_finite()
            || !(0.0..=1.0).contains(&self.compaction_trigger_fraction)
        {
            return Err(Error::Field {
                field: "compaction.trigger_fraction".to_owned(),
                message: "must be between zero and one".to_owned(),
            });
        }
        if self.tool_classes.is_empty() {
            return Err(Error::Field {
                field: "tools.classes".to_owned(),
                message: "at least one tool class is required".to_owned(),
            });
        }
        let mut names = BTreeSet::new();
        let mut weight = 0.0;
        for class in &self.tool_classes {
            if class.name.trim().is_empty() || !names.insert(&class.name) {
                return Err(Error::Field {
                    field: "tools.classes".to_owned(),
                    message: "tool class names must be non-empty and unique".to_owned(),
                });
            }
            if !class.weight.is_finite() || class.weight <= 0.0 {
                return Err(Error::Field {
                    field: "tools.classes".to_owned(),
                    message: format!("tool class {:?} has an invalid weight", class.name),
                });
            }
            validate_probability("tool error probability", class.error_probability)?;
            class.latency_ms.validate("tool latency", limits.delay_ms)?;
            class
                .result_tokens
                .validate("tool result tokens", limits.stored_tree_tokens)?;
            weight += class.weight;
        }
        if !weight.is_finite() || weight <= 0.0 {
            return Err(Error::Field {
                field: "tools.classes".to_owned(),
                message: "tool class weights are invalid".to_owned(),
            });
        }
        Ok(())
    }
}

impl ResolvedLoad {
    /// Checks the load's own bounds.
    fn validate(&self) -> Result<()> {
        let limits = limits()?;
        match self {
            Self::Streams {
                num_sessions,
                concurrent_sessions,
                restart_delay_ms,
                duration_minutes,
                ..
            } => {
                if *num_sessions == Some(0) {
                    return Err(Error::Field {
                        field: "load.num_sessions".to_owned(),
                        message: "must be greater than zero".to_owned(),
                    });
                }
                if *concurrent_sessions == 0 {
                    return Err(Error::Field {
                        field: "load.concurrent_sessions".to_owned(),
                        message: "must be greater than zero".to_owned(),
                    });
                }
                if num_sessions.is_some_and(|sessions| *concurrent_sessions > sessions) {
                    return Err(Error::Field {
                        field: "load.concurrent_sessions".to_owned(),
                        message: "must not exceed num_sessions".to_owned(),
                    });
                }
                if let Some(minutes) = duration_minutes
                    && (!minutes.is_finite() || *minutes <= 0.0)
                {
                    return Err(Error::Field {
                        field: "load.duration_minutes".to_owned(),
                        message: "must be a positive number".to_owned(),
                    });
                }
                restart_delay_ms.validate("restart delay", limits.delay_ms)
            }
            Self::Arrivals {
                bucket_minutes,
                rates,
                ..
            } => {
                if !bucket_minutes.is_finite() || *bucket_minutes <= 0.0 {
                    return Err(Error::Field {
                        field: "load.arrivals.bucket_minutes".to_owned(),
                        message: "must be a positive number".to_owned(),
                    });
                }
                if rates.is_empty() {
                    return Err(Error::Field {
                        field: "load.arrivals".to_owned(),
                        message: "an arrival schedule needs at least one rate".to_owned(),
                    });
                }
                if rates.iter().any(|rate| !rate.is_finite() || *rate < 0.0) {
                    return Err(Error::Field {
                        field: "load.arrivals".to_owned(),
                        message: "arrival rates must be finite and non-negative".to_owned(),
                    });
                }
                if rates.iter().all(|rate| *rate == 0.0) {
                    return Err(Error::Field {
                        field: "load.arrivals".to_owned(),
                        message: "an arrival schedule needs at least one positive rate".to_owned(),
                    });
                }
                Ok(())
            }
        }
    }

    /// Schedule length for arrivals, or the stream duration when one is set.
    ///
    /// The oracle's `duration_ms`; the plan summary reports it in minutes.
    pub(crate) fn duration_ms(&self) -> Option<u64> {
        let minutes = match self {
            Self::Streams {
                duration_minutes, ..
            } => (*duration_minutes)?,
            Self::Arrivals {
                bucket_minutes,
                rates,
                ..
            } => bucket_minutes * rates.len() as f64,
        };
        Some((minutes * 60_000.0).round() as u64)
    }
}

/// Checks that a probability is finite and inside `[0, 1]`.
fn validate_probability(name: &str, value: f64) -> Result<()> {
    if !value.is_finite() || !(0.0..=1.0).contains(&value) {
        return Err(Error::Field {
            field: name.to_owned(),
            message: "must be between zero and one".to_owned(),
        });
    }
    Ok(())
}

/// The built-in cross-harness tool baseline.
fn default_tool_classes() -> Vec<ToolClass> {
    [
        ("read", 0.27, 40, 350, 128, 2_000, 0.01),
        ("search", 0.21, 80, 900, 128, 4_000, 0.03),
        ("shell", 0.21, 100, 2_500, 64, 8_000, 0.08),
        ("patch", 0.13, 120, 1_800, 64, 3_000, 0.05),
        ("network", 0.08, 300, 5_000, 128, 12_000, 0.10),
        ("orchestration", 0.10, 20, 250, 32, 512, 0.03),
    ]
    .into_iter()
    .map(
        |(name, weight, min_latency, max_latency, min_tokens, max_tokens, error_probability)| {
            ToolClass {
                name: name.to_string(),
                weight,
                latency_ms: UIntDistribution::log_normal(
                    (min_latency + max_latency) as f64 / 2.0,
                    0.9,
                    min_latency,
                    max_latency,
                ),
                result_tokens: UIntDistribution::log_normal(
                    (min_tokens + max_tokens) as f64 / 2.0,
                    1.0,
                    min_tokens,
                    max_tokens,
                ),
                error_probability,
            }
        },
    )
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn resolve(text: &str) -> Result<ResolvedGeneratorConfig> {
        GeneratorConfig::parse(text)?.resolve()
    }

    #[test]
    fn omitted_fields_resolve_to_the_oracle_defaults() {
        let resolved = resolve("schema_version = 5").unwrap();
        assert_eq!(resolved.seed, 0);
        assert_eq!(resolved.load, ResolvedLoad::streams(16, 8));
        assert_eq!(resolved.block_size, 16);
        assert_eq!(resolved.context_window_tokens, 128_000);
        assert_eq!(resolved.turns, UIntDistribution::uniform(4, 10));
        assert_eq!(
            resolved.output_tokens,
            UIntDistribution::log_normal(450.0, 0.9, 16, 4096)
        );
        assert_eq!(
            resolved.system_prefix_tokens,
            UIntDistribution::fixed(7_000)
        );
        assert_eq!(
            resolved.tool_catalog_tokens,
            UIntDistribution::fixed(11_000)
        );
        assert_eq!(resolved.compaction_max_attempts, 3);
        assert_eq!(resolved.retained_recent_tokens, 8_192);
        assert_eq!(resolved.max_depth, 2);
        assert_eq!(resolved.tool_classes.len(), 6);
        assert_eq!(resolved.max_nodes, 10_000);
        assert_eq!(resolved.max_sessions, 1_000);
        assert_eq!(resolved.max_total_input_tokens, 250_000_000);
    }

    #[test]
    fn authored_fields_override_the_defaults() {
        let resolved = resolve(
            "schema_version = 5\nseed = 7\n[load]\nnum_sessions = 4\nconcurrent_sessions = 2\n\
             [trajectory]\nturns = { kind = \"fixed\", value = 3 }\n[tokens]\nblock_size = 8\n",
        )
        .unwrap();
        assert_eq!(resolved.seed, 7);
        assert_eq!(resolved.turns, UIntDistribution::fixed(3));
        assert_eq!(resolved.block_size, 8);
        assert_eq!(resolved.load, ResolvedLoad::streams(4, 2));
    }

    #[test]
    fn a_concurrency_override_replaces_the_stream_count_and_refuses_arrivals() {
        let mut streams =
            resolve("schema_version = 5\n[load]\nnum_sessions = 4\nconcurrent_sessions = 2\n")
                .unwrap();
        streams.apply_concurrency_override(3).unwrap();
        assert_eq!(streams.load, ResolvedLoad::streams(4, 3));
        for over in [0, 5] {
            let error = streams.apply_concurrency_override(over).unwrap_err();
            assert!(error.to_string().contains("phase.concurrency"), "{error}");
        }
        let mut arrivals = resolve(
            "schema_version = 5\n[load.arrivals]\nbucket_minutes = 1.0\n\
             sessions_per_minute = [60.0]\n",
        )
        .unwrap();
        let error = arrivals.apply_concurrency_override(2).unwrap_err();
        assert!(error.to_string().contains("arrival schedule"), "{error}");
    }

    #[test]
    fn an_arrival_rate_scale_multiplies_the_schedule_and_refuses_streams() {
        let mut arrivals = resolve(
            "schema_version = 5\n[load.arrivals]\nbucket_minutes = 1.0\n\
             sessions_per_minute = [60.0, 120.0]\n",
        )
        .unwrap();
        arrivals.apply_arrival_rate_scale(0.5).unwrap();
        let ResolvedLoad::Arrivals { rates, .. } = &arrivals.load else {
            panic!("expected an arrival schedule");
        };
        assert_eq!(rates, &[30.0, 60.0]);
        for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
            let error = arrivals.apply_arrival_rate_scale(bad).unwrap_err();
            assert!(
                error.to_string().contains("finite and positive"),
                "{bad}: {error}"
            );
        }
        let mut streams =
            resolve("schema_version = 5\n[load]\nnum_sessions = 4\nconcurrent_sessions = 2\n")
                .unwrap();
        let error = streams.apply_arrival_rate_scale(2.0).unwrap_err();
        assert!(error.to_string().contains("arrival schedule"), "{error}");
    }

    #[test]
    fn schema_three_gets_the_generic_unsupported_version_refusal() {
        let error = resolve("schema_version = 3").unwrap_err();
        assert!(
            matches!(error, Error::SchemaVersion { ref message }
                if message == "unsupported generator schema version 3, expected 5"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn unknown_fields_are_refused() {
        let error = resolve("schema_version = 5\nnot_a_field = 1").unwrap_err();
        assert!(
            matches!(error, Error::Decode { .. }),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn a_missing_schema_version_is_refused() {
        let error = GeneratorConfig::parse("seed = 1").unwrap_err();
        assert!(
            matches!(error, Error::Decode { .. }),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn a_seed_above_i64_cannot_be_decoded() {
        // 2^63 does not fit TOML's integer, so the profile never resolves.
        let error =
            GeneratorConfig::parse("schema_version = 5\nseed = 9223372036854775808").unwrap_err();
        assert!(
            matches!(error, Error::Decode { .. }),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn a_profile_may_lower_but_not_raise_the_caps() {
        let limits = limits().unwrap();
        let lowered =
            resolve("schema_version = 5\n[limits]\nmax_nodes = 10\nmax_sessions = 2\n").unwrap();
        assert_eq!(lowered.max_nodes, 10);
        assert_eq!(lowered.max_sessions, 2);

        let error = resolve(&format!(
            "schema_version = 5\n[limits]\nmax_nodes = {}\n",
            limits.max_nodes + 1
        ))
        .unwrap_err();
        assert!(
            matches!(error, Error::Limit { ref limit, cap, declared }
                if limit == "limits.max_nodes" && cap == limits.max_nodes && declared == limits.max_nodes + 1),
            "unexpected error: {error}"
        );

        let error = resolve(&format!(
            "schema_version = 5\n[limits]\nmax_sessions = {}\n",
            limits.max_sessions + 1
        ))
        .unwrap_err();
        assert!(
            matches!(error, Error::Limit { ref limit, cap, declared }
                if limit == "limits.max_sessions" && cap == limits.max_sessions && declared == limits.max_sessions + 1),
            "unexpected error: {error}"
        );
    }

    /// `limits.max_total_input_tokens` may be lowered but not raised past
    /// AIPerf's per-tree cap; the refusal names the field and the cap.
    #[test]
    fn max_total_input_tokens_above_its_cap_is_refused() {
        let limits = limits().unwrap();
        let at_cap = resolve(&format!(
            "schema_version = 5\n[limits]\nmax_total_input_tokens = {}\n",
            limits.total_input_tokens
        ))
        .unwrap();
        assert_eq!(at_cap.max_total_input_tokens, limits.total_input_tokens);

        let error = resolve(&format!(
            "schema_version = 5\n[limits]\nmax_total_input_tokens = {}\n",
            limits.total_input_tokens + 1
        ))
        .unwrap_err();
        assert!(
            matches!(error, Error::Limit { ref limit, cap, declared }
                if limit == "limits.max_total_input_tokens"
                    && cap == limits.total_input_tokens
                    && declared == limits.total_input_tokens + 1),
            "unexpected error: {error}"
        );
    }

    /// Every distribution is capped by the bound its value is measured in:
    /// token sizes at the per-tree stored-token cap, counts at the node cap,
    /// delays at the delay cap (one year by default) and output budgets at
    /// `u32::MAX`. For a representative field of each group, the cap itself is
    /// accepted and one above it is refused with a message naming that field
    /// and that cap — so a field wired to the wrong group fails here.
    #[test]
    fn each_distribution_group_is_capped_at_its_own_ceiling() {
        let limits = limits().unwrap();
        let output_cap = u64::from(u32::MAX);
        for (section, key, name, cap) in [
            (
                "tokens",
                "user_tokens",
                "user tokens",
                limits.stored_tree_tokens,
            ),
            (
                "tokens",
                "system_prefix_tokens",
                "system prefix tokens",
                limits.stored_tree_tokens,
            ),
            ("trajectory", "turns", "turns", limits.max_nodes),
            ("subagents", "fanout", "subagent fanout", limits.max_nodes),
            ("trajectory", "think_time_ms", "think time", limits.delay_ms),
            (
                "subagents",
                "spawn_delay_ms",
                "spawn delay",
                limits.delay_ms,
            ),
            (
                "compaction",
                "abort_after_ms",
                "compaction abort delay",
                limits.delay_ms,
            ),
            ("load", "restart_delay_ms", "restart delay", limits.delay_ms),
            ("trajectory", "output_tokens", "output tokens", output_cap),
            (
                "compaction",
                "summary_output_tokens",
                "summary output tokens",
                output_cap,
            ),
        ] {
            let profile = |value: u64| {
                format!(
                    "schema_version = 5\n[{section}]\n{key} = {{ kind = \"fixed\", value = {value} }}\n"
                )
            };
            resolve(&profile(cap))
                .unwrap_or_else(|error| panic!("{section}.{key} at its cap {cap}: {error}"));
            let error = resolve(&profile(cap + 1)).unwrap_err();
            assert!(
                matches!(error, Error::Limit { ref limit, cap: got, declared }
                    if limit == name && got == cap && declared == cap + 1),
                "{section}.{key}: unexpected error: {error}"
            );
            let message = error.to_string();
            assert!(
                message.contains(name) && message.contains(&cap.to_string()),
                "{section}.{key}: the refusal names the field and its cap: {message}"
            );
        }
        assert_eq!(
            limits.delay_ms,
            365 * 24 * 60 * 60 * 1_000,
            "the shipped delay cap is one year"
        );
    }

    /// The block size, the context window and the subagent depth each size a
    /// resource the planner allocates or recurses through, and none of them is
    /// bounded by another field: a huge block size spins the codeword capacity
    /// check and sizes every codeword buffer, and a huge depth recurses
    /// `generate_session` until the stack overflows. Each therefore needs its
    /// own upper bound, refused by name and value.
    #[test]
    fn an_unbounded_block_size_context_window_or_depth_is_refused() {
        let limits = limits().unwrap();
        for (profile, field, cap) in [
            (
                format!(
                    "schema_version = 5\n[tokens]\nblock_size = {}\n",
                    limits.block_size + 1
                ),
                "tokens.block_size",
                limits.block_size,
            ),
            (
                format!(
                    "schema_version = 5\n[tokens]\ncontext_window_tokens = {}\n",
                    limits.context_window_tokens + 1
                ),
                "tokens.context_window_tokens",
                limits.context_window_tokens,
            ),
            (
                format!(
                    "schema_version = 5\n[subagents]\nmax_depth = {}\n",
                    limits.depth + 1
                ),
                "subagents.max_depth",
                limits.depth,
            ),
        ] {
            let error = resolve(&profile).unwrap_err();
            let Error::Limit {
                limit,
                cap: got_cap,
                declared,
            } = &error
            else {
                panic!("{field}: expected a limit refusal, got {error}");
            };
            assert_eq!(limit, field, "profile: {profile}");
            assert_eq!(*got_cap, cap, "profile: {profile}");
            assert_eq!(*declared, cap + 1, "profile: {profile}");
        }
    }

    #[test]
    fn a_mixed_streams_and_arrivals_load_is_refused() {
        let error = resolve(
            "schema_version = 5\n[load]\nnum_sessions = 4\n[load.arrivals]\nbucket_minutes = 1.0\n\
             sessions_per_minute = [60.0]\n",
        )
        .unwrap_err();
        assert!(
            matches!(error, Error::Field { ref field, .. } if field == "load.arrivals"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn an_arrival_schedule_needs_exactly_one_rate_unit() {
        let error = resolve(
            "schema_version = 5\n[load.arrivals]\nbucket_minutes = 1.0\nsessions_per_minute = [60.0]\n\
             requests_per_second = [1.0]\n",
        )
        .unwrap_err();
        assert!(
            matches!(error, Error::Field { ref field, .. } if field == "load.arrivals"),
            "unexpected error: {error}"
        );
    }

    /// An aborted or retried compaction needs a later attempt to apply, so a
    /// profile that enables either with a single attempt is refused by name.
    #[test]
    fn compaction_retries_with_a_single_attempt_are_refused() {
        for knob in ["abort_probability", "retry_probability"] {
            let error = resolve(&format!(
                "schema_version = 5\n[compaction]\n{knob} = 0.5\nmax_attempts = 1\n"
            ))
            .unwrap_err();
            assert!(
                matches!(error, Error::Field { ref field, ref message }
                    if field == "compaction.max_attempts"
                        && message == "must be at least two when retries are enabled"),
                "unexpected error for {knob}: {error}"
            );
            let resolved = resolve(&format!(
                "schema_version = 5\n[compaction]\n{knob} = 0.5\nmax_attempts = 2\n"
            ))
            .unwrap();
            assert_eq!(resolved.compaction_max_attempts, 2);
        }
        // A single attempt is fine when nothing can need a second one.
        let resolved = resolve("schema_version = 5\n[compaction]\nmax_attempts = 1\n").unwrap();
        assert_eq!(resolved.compaction_max_attempts, 1);
    }

    #[test]
    fn an_invalid_probability_is_refused() {
        let error =
            resolve("schema_version = 5\n[behavior]\ntool_probability = 1.5\n").unwrap_err();
        assert!(
            matches!(error, Error::Field { ref field, .. } if field == "tool_probability"),
            "unexpected error: {error}"
        );
    }

    /// TOML 1.0 spells the non-finite floats `nan` and `inf`, and every
    /// floating-point field in the profile is guarded by an `is_finite` check.
    /// A profile that declares one must be refused by name rather than
    /// resolved into a plan whose durations are NaN — `NaN > 1.0` is false and
    /// `NaN` sorts unpredictably, so an unguarded field would silently produce
    /// a tree no bound can reject.
    #[test]
    fn a_non_finite_number_in_the_profile_is_refused() {
        for (profile, field) in [
            (
                "schema_version = 5\n[behavior]\ntool_probability = nan\n",
                "tool_probability",
            ),
            (
                "schema_version = 5\n[behavior]\ncompletion_probability = inf\n",
                "completion_probability",
            ),
            (
                "schema_version = 5\n[compaction]\ntrigger_fraction = nan\n",
                "compaction.trigger_fraction",
            ),
            (
                "schema_version = 5\n[load]\nduration_minutes = inf\n",
                "load.duration_minutes",
            ),
            (
                "schema_version = 5\n[load.arrivals]\nbucket_minutes = nan\n\
                 sessions_per_minute = [60.0]\n",
                "load.arrivals.bucket_minutes",
            ),
            (
                "schema_version = 5\n[load.arrivals]\nbucket_minutes = 1.0\n\
                 sessions_per_minute = [nan]\n",
                "load.arrivals",
            ),
        ] {
            let error = resolve(profile).unwrap_err();
            let Error::Field { field: got, .. } = &error else {
                panic!("{field}: expected a field refusal, got {error}");
            };
            assert_eq!(got, field, "profile: {profile}");
        }
    }
}
