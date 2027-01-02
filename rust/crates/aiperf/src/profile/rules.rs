// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Declared cross-option argument rules of `aiperf profile`.
//!
//! A rule names the CLI options it concerns (resolved against the declared
//! options by a test) and checks the parsed arguments. Rule lists run in
//! declaration order at the position the command evaluates them, so the
//! first failing rule is the first error a user sees.

use aiperf_core::config::authoring::source::OpSource;
use aiperf_core::config::authoring::value::AuthoredValue;
use aiperf_core::config::model::phase::PhaseRole;
use aiperf_core::config::model::telemetry::NetworkLatencyConfig;
use aiperf_core::config::model::transport::Transport;
use anyhow::{Context, Result, bail, ensure};

use super::{is_native_custom_dataset_type, native_custom_dataset_types};
use aiperf_workloads::resolve::config::normalize::validate_authored_trajectory_window;
use aiperf_workloads::resolve::options::canonical_options::benchmark::BenchmarkOp;
use aiperf_workloads::resolve::options::canonical_options::dataset::DatasetField;
use aiperf_workloads::resolve::options::canonical_options::endpoint::EndpointOp;
use aiperf_workloads::resolve::options::canonical_options::phase::PhaseField;
use aiperf_workloads::resolve::options::canonical_plan::{
    CanonicalOverlay, DatasetSelector, EndpointOverlay, NetworkLatencyOverlay,
    PartialCanonicalPlan, PhaseSelector, SelectedDatasetField, SelectedPhaseField,
};

/// A source-neutral rule over one materialized owner. Source records only
/// distinguish authored intent and render the user's spelling; values come
/// from the owner, not from a CLI fragment or a Config-v2 document.
// `concerns` is read only by the test module (id uniqueness and
// declared-concern coverage); production reads `id` and `check`.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct OwnerRule<T> {
    id: &'static str,
    concerns: &'static [&'static str],
    check: fn(&T, &PartialCanonicalPlan) -> Result<()>,
}

macro_rules! owner_rule {
    ($id:literal, [$($concern:literal),* $(,)?], |$owner:ident, $plan:ident| $body:block) => {
        OwnerRule {
            id: $id,
            concerns: &[$($concern),*],
            check: |$owner, $plan| {
                $body
                Ok(())
            },
        }
    };
}

/// The highest-precedence authored operation for a rule concern. Derived
/// operations never invent a user spelling.
fn authored_source(
    plan: &PartialCanonicalPlan,
    selects: impl Fn(&CanonicalOverlay) -> bool,
) -> Option<&OpSource> {
    plan.sourced_operations()
        .filter(|(source, overlay)| source.spelling.is_authored() && selects(overlay))
        .max_by_key(|(source, _)| source.layer)
        .map(|(source, _)| source)
}

static NETWORK_LATENCY: &[OwnerRule<NetworkLatencyConfig>] = &[
    owner_rule!(
        "arguments.network_latency_automatic",
        ["network-latency-automatic", "network-latency-mean"],
        |owner, plan| {
            let automatic = authored_source(plan, |overlay| {
                matches!(
                    overlay,
                    CanonicalOverlay::NetworkLatency(NetworkLatencyOverlay::Automatic(true))
                )
            });
            let mean = authored_source(plan, |overlay| {
                matches!(
                    overlay,
                    CanonicalOverlay::NetworkLatency(NetworkLatencyOverlay::MeanMs(_))
                )
            });
            if let (Some(automatic), Some(mean)) = (automatic, mean) {
                ensure!(
                    automatic.layer != mean.layer || owner.mean_ms.is_none(),
                    "Cannot use both {} and {} together. Automatic measures the RTT; mean sets it directly.",
                    automatic.spelling,
                    mean.spelling,
                );
            }
        }
    ),
    owner_rule!(
        "arguments.network_latency_ping_interval_2",
        ["network-latency-ping-interval", "network-latency-automatic"],
        |owner, plan| {
            // The gate is the CLI converter's flag rule (its message names the
            // flags): a YAML-authored `networkLatency.pingInterval` is an exact
            // section-member store and stays accepted without `automatic`.
            let interval = authored_source(plan, |overlay| {
                matches!(
                    overlay,
                    CanonicalOverlay::NetworkLatency(NetworkLatencyOverlay::PingInterval(_))
                )
            })
            .filter(|source| {
                matches!(
                    source.spelling,
                    aiperf_core::config::authoring::source::Spelling::Flag(_)
                )
            });
            if let Some(interval) = interval {
                let mean = authored_source(plan, |overlay| {
                    matches!(
                        overlay,
                        CanonicalOverlay::NetworkLatency(NetworkLatencyOverlay::MeanMs(_))
                    )
                })
                .filter(|source| {
                    matches!(
                        source.spelling,
                        aiperf_core::config::authoring::source::Spelling::Flag(_)
                    )
                });
                ensure!(
                    mean.is_none(),
                    "{} only applies with --network-latency-automatic, not with --network-latency-mean.",
                    interval.spelling,
                );
                let automatic = authored_source(plan, |overlay| {
                    matches!(
                        overlay,
                        CanonicalOverlay::NetworkLatency(NetworkLatencyOverlay::Automatic(true))
                    )
                });
                ensure!(
                    automatic.is_some() && owner.enabled && owner.mean_ms.is_none(),
                    "{} only applies when --network-latency-automatic is set (or --network-latency-mean is provided).",
                    interval.spelling,
                );
            }
        }
    ),
];

/// Evaluate the network-latency family after its operations have landed. The
/// isolated materializer neither detects nor lowers unrelated owners.
/// Test-only wholesale evaluator: production replays the family rule by rule
/// through `run_network_latency_rule` at the established positions.
#[cfg(test)]
pub(super) fn check_network_latency(plan: &PartialCanonicalPlan) -> Result<()> {
    let owner = plan.materialized_network_latency();
    NETWORK_LATENCY
        .iter()
        .try_for_each(|rule| (rule.check)(&owner, plan))
}

/// Run one network-latency rule by id. The hand-written sweep interleaved the
/// family with the mean/ping-interval domain validators (mutex, then domains,
/// then the ping-interval gate), so `compile_profile_inner` addresses the
/// rules individually; an unknown id is a programming error and fails closed.
pub(super) fn run_network_latency_rule(plan: &PartialCanonicalPlan, id: &str) -> Result<()> {
    let owner = plan.materialized_network_latency();
    let rule = NETWORK_LATENCY
        .iter()
        .find(|rule| rule.id == id)
        .with_context(|| format!("unknown network-latency rule id {id}"))?;
    (rule.check)(&owner, plan)
}

/// Run one stack rule of `family` by id. The wiring replays the established
/// first-error order across families, so `compile_profile_inner` addresses
/// rules individually; an unknown id is a programming error and fails closed.
pub(super) fn run_stack_rule(
    family: &'static [StackRule],
    id: &str,
    plan: &PartialCanonicalPlan,
) -> Result<()> {
    let rule = family
        .iter()
        .find(|rule| rule.id == id)
        .with_context(|| format!("unknown stack rule id {id}"))?;
    (rule.check)(&(), plan)
}

/// The highest-precedence authored operation for one phase field on items of
/// `role`. Derived operations never invent a user spelling.
fn authored_phase_field(
    plan: &PartialCanonicalPlan,
    role: PhaseRole,
    field: impl Fn(&PhaseField) -> bool,
) -> Option<&SelectedPhaseField> {
    plan.sourced_operations()
        .filter(|(source, _)| source.spelling.is_authored())
        .filter_map(|(source, overlay)| match overlay {
            CanonicalOverlay::PhaseField(selected)
                if selected.selector == PhaseSelector::Role(role) && field(&selected.field) =>
            {
                Some((source, selected))
            }
            _ => None,
        })
        .max_by_key(|(source, _)| source.layer)
        .map(|(_, selected)| selected)
}

/// The highest-precedence authored operation for one profiling-phase field.
/// Derived operations never invent a user spelling.
fn authored_profiling_phase_field(
    plan: &PartialCanonicalPlan,
    field: impl Fn(&PhaseField) -> bool,
) -> Option<&SelectedPhaseField> {
    authored_phase_field(plan, PhaseRole::Profiling, field)
}

/// The authored string payload of one selected phase-field operation. A
/// closure returning a borrowed string needs these explicit lifetimes.
fn authored_phase_string<'a>(
    plan: &'a PartialCanonicalPlan,
    role: PhaseRole,
    selects: impl Fn(&PhaseField) -> bool,
    extract: impl Fn(&'a PhaseField) -> Option<&'a str>,
) -> Option<&'a str> {
    authored_phase_field(plan, role, selects).and_then(|selected| extract(&selected.field))
}

/// The authored seconds of a duration-shaped phase operation: a
/// `ConfigDuration` seconds payload, a `ConfigRamp` number, or a bare scalar.
/// CLI knobs pack into exactly these shapes; YAML literals and detailed ramps
/// are the `lower_phase_item` twins' surface.
fn authored_seconds(field: &PhaseField) -> Option<f64> {
    use aiperf_workloads::resolve::options::canonical_options::phase::{
        ConfigDuration, ConfigRamp,
    };
    match field {
        PhaseField::Duration(AuthoredValue::Explicit(ConfigDuration::Seconds(seconds)))
        | PhaseField::GracePeriod(AuthoredValue::Explicit(ConfigDuration::Seconds(seconds))) => {
            Some(*seconds)
        }
        PhaseField::ConcurrencyRamp(AuthoredValue::Explicit(ConfigRamp::Number(seconds)))
        | PhaseField::PrefillRamp(AuthoredValue::Explicit(ConfigRamp::Number(seconds)))
        | PhaseField::RateRamp(AuthoredValue::Explicit(ConfigRamp::Number(seconds))) => {
            Some(*seconds)
        }
        PhaseField::AgenticCacheWarmupDuration(AuthoredValue::Explicit(seconds))
        | PhaseField::AgenticWarmupGracePeriod(AuthoredValue::Explicit(seconds)) => Some(*seconds),
        _ => None,
    }
}

/// A declared rule over the operation stack alone: typed authored operations
/// supply presence, values, and spellings.
pub(super) type StackRule = OwnerRule<()>;

/// A phase knob's item role, operation selector, and diagnostic flag
/// spelling.
type PhaseKnob = (PhaseRole, fn(&PhaseField) -> bool, &'static str);

/// A gated dataset option's operation selector and its presence diagnostic.
type DatasetOptionGate = (
    fn(&aiperf_workloads::resolve::options::canonical_options::dataset::DatasetField) -> bool,
    &'static str,
);

/// Whether fixed-schedule profiling is in effect: an authored
/// `--fixed-schedule` operation, or the trace-timestamp auto-promotion the
/// wiring records as a Derived operation (the fragment slots read the
/// post-promotion fragment; the stack keeps the promotion distinct so
/// diagnostics can name it).
fn fixed_schedule_active(plan: &PartialCanonicalPlan) -> bool {
    fixed_schedule_authored(plan) || trace_auto_promoted_fixed_schedule(plan)
}

fn fixed_schedule_authored(plan: &PartialCanonicalPlan) -> bool {
    authored_profiling_phase_field(plan, |field| matches!(field, PhaseField::FixedSchedule(_)))
        .is_some_and(|selected| {
            matches!(
                selected.field,
                PhaseField::FixedSchedule(AuthoredValue::Explicit(true))
            )
        })
}

/// Offsets may edit a configured fixed phase as well as an explicit CLI replay.
/// Configured phases are list operations, rather than CLI field operations.
fn fixed_schedule_authored_for_offsets(plan: &PartialCanonicalPlan) -> bool {
    if let Some(selected) = authored_profiling_phase_field(plan, |field| {
        matches!(
            field,
            PhaseField::FixedSchedule(_)
                | PhaseField::PhaseType(_)
                | PhaseField::Rate(_)
                | PhaseField::RateSeries(_)
                | PhaseField::UserCentricRate(_)
        )
    }) {
        return match &selected.field {
            PhaseField::FixedSchedule(AuthoredValue::Explicit(value)) => *value,
            PhaseField::PhaseType(AuthoredValue::Explicit(value)) => value == "fixed_schedule",
            // These CLI operations replace a configured fixed phase's kind.
            _ => false,
        };
    }
    plan.sourced_operations()
        .filter(|(source, _)| source.spelling.is_authored())
        .filter_map(|(source, overlay)| match overlay {
            CanonicalOverlay::PhaseItems { items, scenario } => Some((
                source,
                aiperf_workloads::resolve::options::canonical_options::phase::lower_phase_items(
                    items,
                    scenario.as_deref(),
                ),
            )),
            _ => None,
        })
        .max_by_key(|(source, _)| source.layer)
        .and_then(|(_, phases)| phases.ok())
        .is_some_and(|phases| {
            phases.iter().any(|phase| {
                phase.common.kind == Some(PhaseRole::Profiling)
                    && matches!(
                        phase.kind,
                        aiperf_core::config::model::phase::PhaseKind::FixedSchedule { .. }
                    )
            })
        })
}

/// Fixed-schedule timing coherence, evaluated over the operation stack: the
/// CLI knobs land as typed `PhaseField` operations and each rule reads their
/// authored presence and values. The knob reads are
/// byte-identical to the established `ProfileArgs` checks; the `lower_phase_item`
/// YAML twins (different wording, same domains) sit as post-rules backstops in
/// `compile_profile_inner`, and `fixed_schedule.excludes_arrival_smoothness`
/// reads the trace-timestamp auto-promotion's derived operation.
pub(super) static FIXED_SCHEDULE: &[StackRule] = &[
    owner_rule!(
        "fixed_schedule.offsets_ordered",
        ["fixed-schedule-start-offset", "fixed-schedule-end-offset"],
        |_owner, plan| {
            let offset_value = |selected: &SelectedPhaseField| match &selected.field {
                PhaseField::StartOffset(AuthoredValue::Explicit(value))
                | PhaseField::EndOffset(AuthoredValue::Explicit(value)) => Some(*value),
                _ => None,
            };
            let start = authored_profiling_phase_field(plan, |field| {
                matches!(field, PhaseField::StartOffset(_))
            })
            .and_then(offset_value);
            let end = authored_profiling_phase_field(plan, |field| {
                matches!(field, PhaseField::EndOffset(_))
            })
            .and_then(offset_value);
            ensure!(
                start.is_none_or(|value| value >= 0)
                    && end.is_none_or(|value| value >= 0)
                    && match (start, end) {
                        (Some(start), Some(end)) => start <= end,
                        _ => true,
                    },
                "fixed-schedule offsets must be non-negative with start <= end"
            );
        }
    ),
    owner_rule!(
        "fixed_schedule.auto_offset_excludes_start_offset",
        ["fixed-schedule-auto-offset", "fixed-schedule-start-offset"],
        |_owner, plan| {
            let auto = authored_profiling_phase_field(plan, |field| {
                matches!(field, PhaseField::AutoOffset(AuthoredValue::Explicit(true)))
            });
            let start = authored_profiling_phase_field(plan, |field| {
                matches!(field, PhaseField::StartOffset(_))
            });
            ensure!(
                !(auto.is_some() && start.is_some()),
                "--fixed-schedule-auto-offset true conflicts with --fixed-schedule-start-offset"
            );
        }
    ),
    owner_rule!(
        "fixed_schedule.excludes_request_rate",
        ["fixed-schedule", "request-rate"],
        |_owner, plan| {
            let fixed = fixed_schedule_active(plan);
            let rate =
                authored_profiling_phase_field(plan, |field| matches!(field, PhaseField::Rate(_)));
            ensure!(
                !(fixed && rate.is_some()),
                "--request-rate cannot be combined with fixed-schedule profiling; use --warmup-request-rate for independent warmup pacing"
            );
        }
    ),
    owner_rule!(
        "fixed_schedule.excludes_user_centric",
        ["fixed-schedule", "user-centric-rate", "num-users"],
        |_owner, plan| {
            let fixed = fixed_schedule_active(plan);
            let user_centric = authored_profiling_phase_field(plan, |field| {
                matches!(field, PhaseField::UserCentricRate(_) | PhaseField::Users(_))
            });
            ensure!(
                !(fixed && user_centric.is_some()),
                "--user-centric-rate and --num-users cannot be combined with fixed-schedule profiling: fixed replay uses authored trace timing; remove both flags to replay the trace"
            );
        }
    ),
    owner_rule!(
        "fixed_schedule.excludes_rate_series",
        ["fixed-schedule", "request-rate-series"],
        |_owner, plan| {
            let fixed = fixed_schedule_active(plan);
            let series = authored_profiling_phase_field(plan, |field| {
                matches!(field, PhaseField::RateSeries(_))
            });
            ensure!(
                !(fixed && series.is_some()),
                "--request-rate-series cannot be combined with --fixed-schedule: rate series requires rate-controlled profiling"
            );
        }
    ),
    owner_rule!(
        "fixed_schedule.excludes_arrival_smoothness",
        ["fixed-schedule", "arrival-smoothness"],
        |_owner, plan| {
            let fixed = fixed_schedule_active(plan);
            let smoothness = authored_profiling_phase_field(plan, |field| {
                matches!(field, PhaseField::Smoothness(_))
            });
            ensure!(
                !(fixed && smoothness.is_some()),
                "--arrival-smoothness cannot be combined with --fixed-schedule: fixed replay uses authored timestamps, not arrival smoothness. {}",
                if trace_auto_promoted_fixed_schedule(plan) {
                    "Trace dataset has per-record timestamps and was auto-promoted to fixed_schedule. Remove --arrival-smoothness to replay the trace, or pass --no-fixed-schedule to keep your selected timing mode and ignore trace timestamps."
                } else if yaml_layer_authored(plan) {
                    "Remove --arrival-smoothness to replay the trace, or remove --fixed-schedule and author a rate-controlled profiling phase in YAML to use arrival smoothness and ignore trace timestamps."
                } else {
                    "Remove --arrival-smoothness to replay the trace, or remove --fixed-schedule and pass --no-fixed-schedule to keep your selected timing mode and ignore trace timestamps."
                }
            );
        }
    ),
    owner_rule!(
        "fixed_schedule.offsets_require_fixed_schedule",
        [
            "fixed-schedule",
            "fixed-schedule-auto-offset",
            "fixed-schedule-start-offset",
            "fixed-schedule-end-offset",
        ],
        |_owner, plan| {
            let fixed = fixed_schedule_authored_for_offsets(plan);
            let offsets = authored_profiling_phase_field(plan, |field| {
                matches!(
                    field,
                    PhaseField::AutoOffset(_)
                        | PhaseField::StartOffset(_)
                        | PhaseField::EndOffset(_)
                )
            });
            ensure!(
                fixed || offsets.is_none(),
                "fixed-schedule offset options require --fixed-schedule"
            );
        }
    ),
];

/// Evaluate the fixed-schedule family over the operation stack. Test-only
/// wrapper: production replays each rule individually via `run_stack_rule` at
/// its established `compile_profile_inner` position; this whole-family
/// evaluator exists for the rule-order tests.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn check_fixed_schedule(plan: &PartialCanonicalPlan) -> Result<()> {
    FIXED_SCHEDULE
        .iter()
        .try_for_each(|rule| (rule.check)(&(), plan))
}

/// The highest-precedence authored scenario name, for diagnostics that name
/// the scenario the run locks to.
fn authored_scenario(plan: &PartialCanonicalPlan) -> Option<&str> {
    plan.sourced_operations()
        .filter(|(source, _)| source.spelling.is_authored())
        .filter_map(|(source, overlay)| match overlay {
            CanonicalOverlay::Benchmark(
                aiperf_workloads::resolve::options::canonical_options::benchmark::BenchmarkOp::Scenario(name),
            ) => Some((source, name)),
            _ => None,
        })
        .max_by_key(|(source, _)| source.layer)
        .map(|(_, name)| name.as_str())
}

/// The highest-precedence CLI-authored trajectory window bound selected by
/// `selects`, with its flag spelling for the diagnostic. The Config-v2
/// document and hoisted phase-knob paths name their keys through the shared
/// decoder helper (`validate_trajectory_start_window`); this rule keeps the
/// CLI-spelling contract the `ProfileArgs` slot had.
fn authored_trajectory_ratio(
    plan: &PartialCanonicalPlan,
    selects: impl Fn(
        &aiperf_workloads::resolve::options::canonical_options::benchmark::BenchmarkOp,
    ) -> bool,
) -> Option<(&'static str, f64)> {
    plan.sourced_operations()
        .filter(|(source, _)| source.spelling.is_authored())
        .filter_map(|(source, overlay)| match overlay {
            CanonicalOverlay::Benchmark(op) if selects(op) => Some((source, op)),
            _ => None,
        })
        .max_by_key(|(source, _)| source.layer)
        .and_then(|(source, op)| {
            let value = match op {
                aiperf_workloads::resolve::options::canonical_options::benchmark::BenchmarkOp::TrajectoryStartMinRatio(
                    value,
                )
                | aiperf_workloads::resolve::options::canonical_options::benchmark::BenchmarkOp::TrajectoryStartMaxRatio(
                    value,
                ) => *value,
                _ => return None,
            };
            match &source.spelling {
                aiperf_core::config::authoring::source::Spelling::Flag(flag) => Some((*flag, value)),
                _ => None,
            }
        })
}

/// Whether the trace dataset's timestamps auto-promoted the run to fixed
/// schedule. Recorded as a derived CLI-layer operation at promotion rather
/// than as a `ProfileArgs` mutation.
fn trace_auto_promoted_fixed_schedule(plan: &PartialCanonicalPlan) -> bool {
    plan.sourced_operations().any(|(source, _)| {
        matches!(
            source.spelling,
            aiperf_core::config::authoring::source::Spelling::Derived(
                "trace timestamps promote fixed schedule"
            )
        )
    })
}

/// Whether any operation was authored in the Config-v2 document layer.
fn yaml_layer_authored(plan: &PartialCanonicalPlan) -> bool {
    plan.sourced_operations().any(|(source, _)| {
        source.layer == aiperf_core::config::authoring::source::Layer::Yaml
            && source.spelling.is_authored()
    })
}

/// Phase timing and arrival rules over the operation stack, in the established
/// `TIMING_AND_ARRIVAL` order. Each rule reads the typed
/// knob operations; the `lower_phase_item` YAML twins (different wording, same
/// domains) sit as post-rules backstops. `arguments.trajectory_start_min_ratio` stays with
/// the benchmark family: s10 moved the trajectory window into the
/// materializer and its rule reads the resolved window instead.
pub(super) static TIMING_AND_ARRIVAL_RULES: &[StackRule] = &[
    owner_rule!(
        "arguments.grace_period_requires_duration",
        ["scenario", "benchmark-duration", "benchmark-grace-period"],
        |_owner, plan| {
            let grace = authored_phase_field(plan, PhaseRole::Profiling, |field| {
                matches!(field, PhaseField::GracePeriod(_))
            });
            let duration = authored_phase_field(plan, PhaseRole::Profiling, |field| {
                matches!(field, PhaseField::Duration(_))
            });
            if grace.is_some() && duration.is_none() {
                let scenario_hint = authored_scenario(plan)
                    .map(|scenario| {
                        format!(
                            " Under --scenario {scenario}, pass --benchmark-duration explicitly (at least the scenario's minimum) to tune the grace period."
                        )
                    })
                    .unwrap_or_default();
                bail!(
                    "--benchmark-grace-period requires --benchmark-duration to be set. Grace period only applies after a duration-bounded run; drop --benchmark-grace-period or pass --benchmark-duration as well.{scenario_hint}"
                );
            }
        }
    ),
    owner_rule!(
        "arguments.durations_positive",
        [
            "warmup-duration",
            "concurrency-ramp-duration",
            "prefill-concurrency-ramp-duration",
            "request-rate-ramp-duration",
            "warmup-concurrency-ramp-duration",
            "warmup-prefill-concurrency-ramp-duration",
            "warmup-request-rate-ramp-duration",
            "agentic-cache-warmup-duration",
        ],
        |_owner, plan| {
            let knobs: [PhaseKnob; 8] = [
                (
                    PhaseRole::Warmup,
                    |field| matches!(field, PhaseField::Duration(_)),
                    "--warmup-duration",
                ),
                (
                    PhaseRole::Profiling,
                    |field| matches!(field, PhaseField::ConcurrencyRamp(_)),
                    "--concurrency-ramp-duration",
                ),
                (
                    PhaseRole::Profiling,
                    |field| matches!(field, PhaseField::PrefillRamp(_)),
                    "--prefill-concurrency-ramp-duration",
                ),
                (
                    PhaseRole::Profiling,
                    |field| matches!(field, PhaseField::RateRamp(_)),
                    "--request-rate-ramp-duration",
                ),
                (
                    PhaseRole::Warmup,
                    |field| matches!(field, PhaseField::ConcurrencyRamp(_)),
                    "--warmup-concurrency-ramp-duration",
                ),
                (
                    PhaseRole::Warmup,
                    |field| matches!(field, PhaseField::PrefillRamp(_)),
                    "--warmup-prefill-concurrency-ramp-duration",
                ),
                (
                    PhaseRole::Warmup,
                    |field| matches!(field, PhaseField::RateRamp(_)),
                    "--warmup-request-rate-ramp-duration",
                ),
                (
                    PhaseRole::Profiling,
                    |field| matches!(field, PhaseField::AgenticCacheWarmupDuration(_)),
                    "--agentic-cache-warmup-duration",
                ),
            ];
            for (role, selects, name) in knobs {
                let seconds = authored_phase_field(plan, role, selects)
                    .and_then(|selected| authored_seconds(&selected.field));
                ensure!(
                    seconds.is_none_or(|value| value > 0.0),
                    "{name} must be positive"
                );
            }
        }
    ),
    owner_rule!(
        "arguments.grace_periods_finite_non_negative",
        [
            "benchmark-grace-period",
            "warmup-grace-period",
            "agentic-warmup-grace-period",
        ],
        |_owner, plan| {
            let knobs: [PhaseKnob; 3] = [
                (
                    PhaseRole::Profiling,
                    |field| matches!(field, PhaseField::GracePeriod(_)),
                    "--benchmark-grace-period",
                ),
                (
                    PhaseRole::Warmup,
                    |field| matches!(field, PhaseField::GracePeriod(_)),
                    "--warmup-grace-period",
                ),
                (
                    PhaseRole::Profiling,
                    |field| matches!(field, PhaseField::AgenticWarmupGracePeriod(_)),
                    "--agentic-warmup-grace-period",
                ),
            ];
            for (role, selects, name) in knobs {
                let seconds = authored_phase_field(plan, role, selects)
                    .and_then(|selected| authored_seconds(&selected.field));
                // A non-finite grace period would serialize as null on the
                // protocol-v2 wire, silently discarding the authored value
                // (profiling degrades to GracePeriod::Disabled).
                ensure!(
                    seconds.is_none_or(|value| value.is_finite()),
                    "{name} must be finite; native runs do not support infinite durations, use a large finite value"
                );
                ensure!(
                    seconds.is_none_or(|value| value >= 0.0),
                    "{name} must be non-negative"
                );
            }
        }
    ),
    owner_rule!(
        "arguments.failed_request_threshold",
        ["failed-request-threshold"],
        |_owner, plan| {
            let threshold = authored_profiling_phase_field(plan, |field| {
                matches!(field, PhaseField::FailedRequestThreshold(_))
            })
            .and_then(|selected| match &selected.field {
                PhaseField::FailedRequestThreshold(AuthoredValue::Explicit(value)) => Some(*value),
                _ => None,
            });
            ensure!(
                threshold.is_none_or(|value| (0.0..=1.0).contains(&value)),
                "--failed-request-threshold must be between 0 and 1"
            );
        }
    ),
    owner_rule!(
        "arguments.trajectory_start_min_ratio",
        ["trajectory-start-min-ratio", "trajectory-start-max-ratio"],
        |_owner, plan| {
            let min = authored_trajectory_ratio(plan, |op| {
                matches!(
                    op,
                    aiperf_workloads::resolve::options::canonical_options::benchmark::BenchmarkOp::TrajectoryStartMinRatio(_)
                )
            });
            let max = authored_trajectory_ratio(plan, |op| {
                matches!(
                    op,
                    aiperf_workloads::resolve::options::canonical_options::benchmark::BenchmarkOp::TrajectoryStartMaxRatio(_)
                )
            });
            validate_authored_trajectory_window(min, max)?;
        }
    ),
    owner_rule!(
        "arguments.request_cancellation_delay",
        ["request-cancellation-delay", "request-cancellation-rate"],
        |_owner, plan| {
            let delay = authored_profiling_phase_field(plan, |field| {
                matches!(field, PhaseField::CancellationDelay(_))
            });
            let rate = authored_profiling_phase_field(plan, |field| {
                matches!(field, PhaseField::CancellationRate(_))
            });
            ensure!(
                delay.is_none() || rate.is_some(),
                "--request-cancellation-delay requires --request-cancellation-rate"
            );
        }
    ),
    owner_rule!(
        "arguments.user_centric_rate",
        ["user-centric-rate", "num-users"],
        |_owner, plan| {
            let rate = authored_profiling_phase_field(plan, |field| {
                matches!(field, PhaseField::UserCentricRate(_))
            });
            let users =
                authored_profiling_phase_field(plan, |field| matches!(field, PhaseField::Users(_)));
            ensure!(
                rate.is_some() == users.is_some(),
                "--user-centric-rate and --num-users must be supplied together"
            );
        }
    ),
    owner_rule!(
        "arguments.user_centric_rate_2",
        ["user-centric-rate", "request-rate", "request-rate-series"],
        |_owner, plan| {
            let user_centric = authored_profiling_phase_field(plan, |field| {
                matches!(field, PhaseField::UserCentricRate(_))
            });
            let rate_controlled = authored_profiling_phase_field(plan, |field| {
                matches!(field, PhaseField::Rate(_) | PhaseField::RateSeries(_))
            });
            ensure!(
                user_centric.is_none() || rate_controlled.is_none(),
                "--user-centric-rate conflicts with --request-rate/--request-rate-series"
            );
        }
    ),
    owner_rule!(
        "arguments.request_rate",
        ["request-rate", "request-rate-series"],
        |_owner, plan| {
            let rate =
                authored_profiling_phase_field(plan, |field| matches!(field, PhaseField::Rate(_)));
            let series = authored_profiling_phase_field(plan, |field| {
                matches!(field, PhaseField::RateSeries(_))
            });
            ensure!(
                rate.is_none() || series.is_none(),
                "--request-rate conflicts with --request-rate-series"
            );
        }
    ),
    owner_rule!(
        "arguments.arrival_smoothness_requires_gamma",
        ["arrival-smoothness", "arrival-pattern"],
        |_owner, plan| {
            let smoothness = authored_profiling_phase_field(plan, |field| {
                matches!(field, PhaseField::Smoothness(_))
            });
            let pattern = authored_phase_string(
                plan,
                PhaseRole::Profiling,
                |field| matches!(field, PhaseField::ArrivalPattern(_)),
                |field| match field {
                    PhaseField::ArrivalPattern(AuthoredValue::Explicit(pattern)) => {
                        Some(pattern.as_str())
                    }
                    _ => None,
                },
            );
            ensure!(
                smoothness.is_none() || pattern.is_none_or(|pattern| pattern == "gamma"),
                "--arrival-smoothness requires --arrival-pattern gamma"
            );
        }
    ),
    owner_rule!(
        "arguments.arrival_pattern",
        ["arrival-pattern"],
        |_owner, plan| {
            let pattern = authored_phase_string(
                plan,
                PhaseRole::Profiling,
                |field| matches!(field, PhaseField::ArrivalPattern(_)),
                |field| match field {
                    PhaseField::ArrivalPattern(AuthoredValue::Explicit(pattern)) => {
                        Some(pattern.as_str())
                    }
                    _ => None,
                },
            );
            ensure!(
                pattern.is_none_or(|pattern| {
                    matches!(
                        pattern,
                        "poisson"
                            | "gamma"
                            | "constant"
                            | "concurrency_burst"
                            | "neyman_scott"
                            | "bartlett_lewis"
                            | "cox"
                    )
                }),
                "--arrival-pattern must be one of: poisson, gamma, constant, concurrency_burst, neyman_scott, bartlett_lewis, cox"
            );
        }
    ),
];

/// Evaluate the phase timing family over the operation stack. Test-only
/// wrapper: production replays each rule individually via `run_stack_rule`.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn check_timing_and_arrival(plan: &PartialCanonicalPlan) -> Result<()> {
    TIMING_AND_ARRIVAL_RULES
        .iter()
        .try_for_each(|rule| (rule.check)(&(), plan))
}

/// The highest-precedence authored operation for one dataset field on the
/// CLI's single dataset item. Derived operations never invent a user
/// spelling.
fn authored_dataset_field(
    plan: &PartialCanonicalPlan,
    field: impl Fn(
        &aiperf_workloads::resolve::options::canonical_options::dataset::DatasetField,
    ) -> bool,
) -> Option<&aiperf_workloads::resolve::options::canonical_plan::SelectedDatasetField> {
    use aiperf_workloads::resolve::options::canonical_plan::DatasetSelector;
    plan.sourced_operations()
        .filter(|(source, _)| source.spelling.is_authored())
        .filter_map(|(source, overlay)| match overlay {
            CanonicalOverlay::DatasetField(selected)
                if matches!(selected.selector, DatasetSelector::Only) && field(&selected.field) =>
            {
                Some((source, selected))
            }
            _ => None,
        })
        .max_by_key(|(source, _)| source.layer)
        .map(|(_, selected)| selected)
}

/// The authored string payload of one selected dataset-field operation.
fn authored_dataset_string<'a>(
    plan: &'a PartialCanonicalPlan,
    selects: impl Fn(
        &aiperf_workloads::resolve::options::canonical_options::dataset::DatasetField,
    ) -> bool,
    extract: impl Fn(
        &'a aiperf_workloads::resolve::options::canonical_options::dataset::DatasetField,
    ) -> Option<&'a str>,
) -> Option<&'a str> {
    authored_dataset_field(plan, selects).and_then(|selected| extract(&selected.field))
}

/// Single-option and conflict rules of the `ARGUMENT_DOMAINS` position that
/// read only the operation stack. The numeric sweeps and
/// the fragment-delegating `declared_validators` slots of the same position
/// keep their own dispatch (the declared validators run inside the rules
/// phase via the per-option grammar).
pub(super) static ARGUMENT_DOMAIN_STACK_RULES: &[StackRule] = &[
    owner_rule!(
        "arguments.arrival_smoothness_finite",
        ["arrival-smoothness"],
        |_owner, plan| {
            let smoothness = authored_profiling_phase_field(plan, |field| {
                matches!(field, PhaseField::Smoothness(_))
            })
            .and_then(|selected| match &selected.field {
                PhaseField::Smoothness(AuthoredValue::Explicit(value)) => Some(*value),
                _ => None,
            });
            ensure!(
                smoothness.is_none_or(f64::is_finite),
                "--arrival-smoothness / --vllm-burstiness (arrival_smoothness) requires a finite number"
            );
        }
    ),
    owner_rule!(
        "arguments.warmup_requests_per_lane",
        ["warmup-requests-per-lane"],
        |_owner, plan| {
            let requests = authored_profiling_phase_field(plan, |field| {
                matches!(field, PhaseField::WarmupRequestsPerLane(_))
            })
            .and_then(|selected| match &selected.field {
                PhaseField::WarmupRequestsPerLane(AuthoredValue::Explicit(value)) => Some(*value),
                _ => None,
            });
            ensure!(
                requests.is_none_or(|value| value > 0),
                "--warmup-requests-per-lane must be greater than 0"
            );
        }
    ),
    owner_rule!(
        "arguments.open_loop_strict",
        ["open-loop-strict"],
        |_owner, plan| {
            use aiperf_workloads::resolve::options::canonical_options::dataset::DatasetField;
            let strict = authored_dataset_field(plan, |field| {
                matches!(
                    field,
                    DatasetField::OpenLoopStrict(AuthoredValue::Explicit(true))
                )
            });
            let closed = authored_dataset_field(plan, |field| {
                matches!(
                    field,
                    DatasetField::OpenLoopReplay(AuthoredValue::Explicit(false))
                )
            });
            ensure!(
                !(strict.is_some() && closed.is_some()),
                "--open-loop-strict requires open-loop replay"
            );
        }
    ),
    owner_rule!(
        "arguments.prefix_pool_excludes_shared_context",
        [
            "prompt-prefix-pool-size",
            "prompt-prefix-length",
            "shared-system-prompt-length",
            "user-context-prompt-length",
        ],
        |_owner, plan| {
            use aiperf_workloads::resolve::options::canonical_options::dataset::DatasetField;
            let pool = authored_dataset_field(plan, |field| {
                matches!(
                    field,
                    DatasetField::PromptPrefixPoolSize(_) | DatasetField::PromptPrefixLength(_)
                )
            });
            let shared = authored_dataset_field(plan, |field| {
                matches!(
                    field,
                    DatasetField::PromptPrefixSharedSystemLength(_)
                        | DatasetField::PromptPrefixUserContextLength(_)
                )
            });
            ensure!(
                !(pool.is_some() && shared.is_some()),
                "prefix prompt pool options conflict with shared system/user context options"
            );
        }
    ),
];

/// Evaluate the `ARGUMENT_DOMAINS` stack-reading rules. Test-only wrapper:
/// production replays each rule individually via `run_stack_rule`.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn check_argument_domain_stack_rules(plan: &PartialCanonicalPlan) -> Result<()> {
    ARGUMENT_DOMAIN_STACK_RULES
        .iter()
        .try_for_each(|rule| (rule.check)(&(), plan))
}

/// One numeric sweep row's operation read: the authored f64 the overlay
/// carries for one established fragment field, when the overlay is that
/// field's operation. `AuthoredValue` arms other than `Explicit` carry no
/// number and read as absent.
type NumericOpRead = fn(&CanonicalOverlay) -> Option<f64>;

/// The highest-precedence authored value a numeric sweep row reads. The
/// `ProfileArgs` fragment held only the post-rewrite top layer, so a lower
/// layer's non-finite value overridden by a finite one is not a rejection;
/// derived operations never invent a user spelling.
///
/// Reads filter on payload before picking the highest layer: a higher op
/// whose payload reads absent (an `Auto` — which must not mask a lower
/// `Explicit`, matching the layer rule — or a wholesale fold overlay like a
/// non-`DryRun` `Transport`) lets an overridden lower non-finite value reach
/// the finiteness check. Latent while no field sees both an authored value
/// op and an absent-payload override op; the `Explicit(true)`-only matchers
/// (`fixed_schedule`/`auto_offset` reads) share the same edge. A fix picks
/// the highest-layer op of the row's field first and reads only it.
fn highest_authored_f64(plan: &PartialCanonicalPlan, read: NumericOpRead) -> Option<f64> {
    plan.sourced_operations()
        .filter(|(source, _)| source.spelling.is_authored())
        .filter_map(|(source, overlay)| read(overlay).map(|value| (source.layer, value)))
        .max_by_key(|(layer, _)| *layer)
        .map(|(_, value)| value)
}

/// The numeric finiteness sweep over the operation stack
/// (`arguments.numeric_finite`): one row per established
/// `ProfileArgs` fragment field, in the sweep's field order (the shared
/// diagnostic names no field, so row order is invisible; the order is kept
/// for audit against the fragment sweep). Nine fields whose declared
/// per-option validators are finite-total carry no row — the declared
/// validator is their single finiteness source: the dataset
/// `trace_session_sample_ratio`, `inter_turn_delay_cap_seconds`,
/// `max_idle_gap_cap_seconds`, `replay_speedup`, `prefix_reuse_fraction`,
/// `prefix_reuse_ratio` knobs and the benchmark `network_latency_mean`,
/// `network_latency_ping_interval`, `system_idle_gap_cap_seconds` knobs.
/// Multi-value list coordinates validate per coordinate in the
/// `sweep::CLI_LIST_AXES` axis grammar; the row reads the first (only)
/// authored value. The `lower_phase_item`/`lower_dataset_item` YAML twins
/// share byte-identical per-side messages. The dry-run
/// rows read the folded transport overlay: a `--dry-run-ttft-ms` authored
/// without `--dry-run` authors no operation and stays unswept (accepted dead
/// knob).
static NUMERIC_FINITE_OPS: &[NumericOpRead] = &[
    // dataset owner: synthetic/rankings/image/video/audio/session/synthesis/
    // trace/graph-tool numeric decls on the CLI's single dataset item.
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::DatasetField(SelectedDatasetField {
            selector: DatasetSelector::Only,
            field: DatasetField::SyntheticInputTokensMean(AuthoredValue::Explicit(value)),
            ..
        }) => Some(*value),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::DatasetField(SelectedDatasetField {
            selector: DatasetSelector::Only,
            field: DatasetField::SyntheticInputTokensStddev(AuthoredValue::Explicit(value)),
            ..
        }) => Some(*value),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::DatasetField(SelectedDatasetField {
            selector: DatasetSelector::Only,
            field: DatasetField::OutputTokensMean(AuthoredValue::Explicit(value)),
            ..
        }) => Some(*value),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::DatasetField(SelectedDatasetField {
            selector: DatasetSelector::Only,
            field: DatasetField::OutputTokensStddev(AuthoredValue::Explicit(value)),
            ..
        }) => Some(*value),
        _ => None,
    },
    // endpoint owner: the `--dry-run` fold's transport overlay carries the
    // authored TTFT/ITL floors (no per-option operation exists).
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::Transport(AuthoredValue::Explicit(Transport::DryRun(config))) => {
            config.ttft_ms
        }
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::Transport(AuthoredValue::Explicit(Transport::DryRun(config))) => {
            config.itl_ms
        }
        _ => None,
    },
    // endpoint owner: the hook-policy sections carry the authored timeouts.
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::Endpoint(EndpointOverlay::ResetKvCache(Some(config))) => {
            config.timeout_seconds
        }
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::Endpoint(EndpointOverlay::ServerProfiler(Some(config))) => {
            config.timeout_seconds
        }
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::DatasetField(SelectedDatasetField {
            selector: DatasetSelector::Only,
            field: DatasetField::AudioLengthMean(AuthoredValue::Explicit(value)),
            ..
        }) => Some(*value),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::DatasetField(SelectedDatasetField {
            selector: DatasetSelector::Only,
            field: DatasetField::AudioLengthStddev(AuthoredValue::Explicit(value)),
            ..
        }) => Some(*value),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::DatasetField(SelectedDatasetField {
            selector: DatasetSelector::Only,
            field: DatasetField::VideoDuration(AuthoredValue::Explicit(value)),
            ..
        }) => Some(*value),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::DatasetField(SelectedDatasetField {
            selector: DatasetSelector::Only,
            field: DatasetField::VideoAudioSampleRate(AuthoredValue::Explicit(value)),
            ..
        }) => Some(*value),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::DatasetField(SelectedDatasetField {
            selector: DatasetSelector::Only,
            field: DatasetField::RankingsPassagesMean(AuthoredValue::Explicit(value)),
            ..
        }) => Some(*value),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::DatasetField(SelectedDatasetField {
            selector: DatasetSelector::Only,
            field: DatasetField::RankingsPassagesStddev(AuthoredValue::Explicit(value)),
            ..
        }) => Some(*value),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::DatasetField(SelectedDatasetField {
            selector: DatasetSelector::Only,
            field: DatasetField::RankingsPassagesPromptTokenMean(AuthoredValue::Explicit(value)),
            ..
        }) => Some(*value),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::DatasetField(SelectedDatasetField {
            selector: DatasetSelector::Only,
            field: DatasetField::RankingsPassagesPromptTokenStddev(AuthoredValue::Explicit(value)),
            ..
        }) => Some(*value),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::DatasetField(SelectedDatasetField {
            selector: DatasetSelector::Only,
            field: DatasetField::RankingsQueryPromptTokenMean(AuthoredValue::Explicit(value)),
            ..
        }) => Some(*value),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::DatasetField(SelectedDatasetField {
            selector: DatasetSelector::Only,
            field: DatasetField::RankingsQueryPromptTokenStddev(AuthoredValue::Explicit(value)),
            ..
        }) => Some(*value),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::DatasetField(SelectedDatasetField {
            selector: DatasetSelector::Only,
            field: DatasetField::ImageWidthMean(AuthoredValue::Explicit(value)),
            ..
        }) => Some(*value),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::DatasetField(SelectedDatasetField {
            selector: DatasetSelector::Only,
            field: DatasetField::ImageWidthStddev(AuthoredValue::Explicit(value)),
            ..
        }) => Some(*value),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::DatasetField(SelectedDatasetField {
            selector: DatasetSelector::Only,
            field: DatasetField::ImageHeightMean(AuthoredValue::Explicit(value)),
            ..
        }) => Some(*value),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::DatasetField(SelectedDatasetField {
            selector: DatasetSelector::Only,
            field: DatasetField::ImageHeightStddev(AuthoredValue::Explicit(value)),
            ..
        }) => Some(*value),
        _ => None,
    },
    // phase owner: rate/duration/ramp/threshold numeric decls, by item role.
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::PhaseField(SelectedPhaseField {
            selector: PhaseSelector::Role(PhaseRole::Warmup),
            field: PhaseField::Rate(AuthoredValue::Explicit(value)),
            ..
        }) => Some(*value),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::PhaseField(SelectedPhaseField {
            selector: PhaseSelector::Role(PhaseRole::Profiling),
            field: PhaseField::UserCentricRate(AuthoredValue::Explicit(value)),
            ..
        }) => Some(*value),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::PhaseField(
            selected @ SelectedPhaseField {
                selector: PhaseSelector::Role(PhaseRole::Warmup),
                field: PhaseField::Duration(_),
                ..
            },
        ) => authored_seconds(&selected.field),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::PhaseField(
            selected @ SelectedPhaseField {
                selector: PhaseSelector::Role(PhaseRole::Profiling),
                field: PhaseField::ConcurrencyRamp(_),
                ..
            },
        ) => authored_seconds(&selected.field),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::PhaseField(
            selected @ SelectedPhaseField {
                selector: PhaseSelector::Role(PhaseRole::Profiling),
                field: PhaseField::PrefillRamp(_),
                ..
            },
        ) => authored_seconds(&selected.field),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::PhaseField(
            selected @ SelectedPhaseField {
                selector: PhaseSelector::Role(PhaseRole::Profiling),
                field: PhaseField::RateRamp(_),
                ..
            },
        ) => authored_seconds(&selected.field),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::PhaseField(
            selected @ SelectedPhaseField {
                selector: PhaseSelector::Role(PhaseRole::Warmup),
                field: PhaseField::ConcurrencyRamp(_),
                ..
            },
        ) => authored_seconds(&selected.field),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::PhaseField(
            selected @ SelectedPhaseField {
                selector: PhaseSelector::Role(PhaseRole::Warmup),
                field: PhaseField::PrefillRamp(_),
                ..
            },
        ) => authored_seconds(&selected.field),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::PhaseField(
            selected @ SelectedPhaseField {
                selector: PhaseSelector::Role(PhaseRole::Warmup),
                field: PhaseField::RateRamp(_),
                ..
            },
        ) => authored_seconds(&selected.field),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::PhaseField(SelectedPhaseField {
            selector: PhaseSelector::Role(PhaseRole::Profiling),
            field: PhaseField::FailedRequestThreshold(AuthoredValue::Explicit(value)),
            ..
        }) => Some(*value),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::PhaseField(
            selected @ SelectedPhaseField {
                selector: PhaseSelector::Role(PhaseRole::Profiling),
                field: PhaseField::AgenticCacheWarmupDuration(_),
                ..
            },
        ) => authored_seconds(&selected.field),
        _ => None,
    },
    // benchmark owner: the trajectory window bounds are plain-payload
    // variants.
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::Benchmark(BenchmarkOp::TrajectoryStartMinRatio(value)) => Some(*value),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::Benchmark(BenchmarkOp::TrajectoryStartMaxRatio(value)) => Some(*value),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::PhaseField(SelectedPhaseField {
            selector: PhaseSelector::Role(PhaseRole::Profiling),
            field: PhaseField::CancellationRate(AuthoredValue::Explicit(value)),
            ..
        }) => Some(*value),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::PhaseField(SelectedPhaseField {
            selector: PhaseSelector::Role(PhaseRole::Profiling),
            field: PhaseField::CancellationDelay(AuthoredValue::Explicit(value)),
            ..
        }) => Some(*value),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::DatasetField(SelectedDatasetField {
            selector: DatasetSelector::Only,
            field: DatasetField::SessionTurnsMean(AuthoredValue::Explicit(value)),
            ..
        }) => Some(*value),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::DatasetField(SelectedDatasetField {
            selector: DatasetSelector::Only,
            field: DatasetField::SessionTurnsStddev(AuthoredValue::Explicit(value)),
            ..
        }) => Some(*value),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::DatasetField(SelectedDatasetField {
            selector: DatasetSelector::Only,
            field: DatasetField::SessionTurnDelayMean(AuthoredValue::Explicit(value)),
            ..
        }) => Some(*value),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::DatasetField(SelectedDatasetField {
            selector: DatasetSelector::Only,
            field: DatasetField::SessionTurnDelayStddev(AuthoredValue::Explicit(value)),
            ..
        }) => Some(*value),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::DatasetField(SelectedDatasetField {
            selector: DatasetSelector::Only,
            field: DatasetField::SessionDelayRatio(AuthoredValue::Explicit(value)),
            ..
        }) => Some(*value),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::DatasetField(SelectedDatasetField {
            selector: DatasetSelector::Only,
            field: DatasetField::SynthesisSpeedupRatio(AuthoredValue::Explicit(value)),
            ..
        }) => Some(*value),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::DatasetField(SelectedDatasetField {
            selector: DatasetSelector::Only,
            field: DatasetField::SynthesisPrefixLenMultiplier(AuthoredValue::Explicit(value)),
            ..
        }) => Some(*value),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::DatasetField(SelectedDatasetField {
            selector: DatasetSelector::Only,
            field: DatasetField::SynthesisPromptLenMultiplier(AuthoredValue::Explicit(value)),
            ..
        }) => Some(*value),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::DatasetField(SelectedDatasetField {
            selector: DatasetSelector::Only,
            field: DatasetField::SynthesisOutputLenMultiplier(AuthoredValue::Explicit(value)),
            ..
        }) => Some(*value),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::DatasetField(SelectedDatasetField {
            selector: DatasetSelector::Only,
            field: DatasetField::TraceIdleGapCapSeconds(AuthoredValue::Explicit(value)),
            ..
        }) => Some(*value),
        _ => None,
    },
    // endpoint owner: plain field operations.
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::Endpoint(EndpointOverlay::Field(EndpointOp::TimeoutSeconds(
            AuthoredValue::Explicit(value),
        ))) => Some(*value),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::Endpoint(EndpointOverlay::Field(EndpointOp::WaitForModelTimeout(
            AuthoredValue::Explicit(value),
        ))) => Some(*value),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::Endpoint(EndpointOverlay::Field(EndpointOp::WaitForModelInterval(
            AuthoredValue::Explicit(value),
        ))) => Some(*value),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::DatasetField(SelectedDatasetField {
            selector: DatasetSelector::Only,
            field: DatasetField::GraphToolCommandTimeout(AuthoredValue::Explicit(value)),
            ..
        }) => Some(*value),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::DatasetField(SelectedDatasetField {
            selector: DatasetSelector::Only,
            field: DatasetField::GraphToolContainerStopTimeout(AuthoredValue::Explicit(value)),
            ..
        }) => Some(*value),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::DatasetField(SelectedDatasetField {
            selector: DatasetSelector::Only,
            field: DatasetField::GraphToolSessionCloseGrace(AuthoredValue::Explicit(value)),
            ..
        }) => Some(*value),
        _ => None,
    },
];

/// The rate/duration rows of `arguments.rate_and_duration_finite`: the
/// profiling item's rate and duration, first (only) authored value; genuine
/// multi-value lists are sweep coordinates validated per coordinate by the
/// axis grammar.
static RATE_AND_DURATION_OPS: &[NumericOpRead] = &[
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::PhaseField(SelectedPhaseField {
            selector: PhaseSelector::Role(PhaseRole::Profiling),
            field: PhaseField::Rate(AuthoredValue::Explicit(value)),
            ..
        }) => Some(*value),
        _ => None,
    },
    |overlay: &CanonicalOverlay| match overlay {
        CanonicalOverlay::PhaseField(
            selected @ SelectedPhaseField {
                selector: PhaseSelector::Role(PhaseRole::Profiling),
                field: PhaseField::Duration(_),
                ..
            },
        ) => authored_seconds(&selected.field),
        _ => None,
    },
];

/// The numeric finiteness family of the `ARGUMENT_DOMAINS` position (wired:
/// `compile_profile_inner` replays each rule via `run_stack_rule`).
pub(super) static NUMERIC_FINITE_RULES: &[StackRule] = &[
    owner_rule!("arguments.numeric_finite", [], |_owner, plan| {
        for read in NUMERIC_FINITE_OPS {
            ensure!(
                highest_authored_f64(plan, *read).is_none_or(f64::is_finite),
                "native profile numeric values requires a finite number"
            );
        }
    }),
    owner_rule!(
        "arguments.rate_and_duration_finite",
        ["request-rate", "benchmark-duration"],
        |_owner, plan| {
            for read in RATE_AND_DURATION_OPS {
                ensure!(
                    highest_authored_f64(plan, *read).is_none_or(f64::is_finite),
                    "native profile numeric values requires a finite number"
                );
            }
        }
    ),
];

/// Evaluate the numeric finiteness family over the operation stack. Test-only
/// wrapper: production replays each rule individually via `run_stack_rule`.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn check_numeric_finite(plan: &PartialCanonicalPlan) -> Result<()> {
    NUMERIC_FINITE_RULES
        .iter()
        .try_for_each(|rule| (rule.check)(&(), plan))
}

/// The authored scalar of one knob's operation on the profiling item.
/// CLI knobs pack their first value; a genuine multi-value list is taken by
/// the sweep axis and validated per coordinate by the axis grammar (the
/// `sweep::CLI_LIST_AXES` generator).
fn authored_profiling_value<T>(
    plan: &PartialCanonicalPlan,
    selects: impl Fn(&PhaseField) -> bool,
    extract: impl Fn(&PhaseField) -> Option<T>,
) -> Option<T> {
    authored_profiling_phase_field(plan, selects).and_then(|selected| extract(&selected.field))
}

/// List-valued knob domains of the `LIST_POSITIVE` position. The CLI list flags keep one operation when authored with a single
/// value; multi-value lists become sweep coordinates whose per-value domain
/// is the axis grammar's.
pub(super) static LIST_POSITIVE_RULES: &[StackRule] = &[
    owner_rule!(
        "arguments.prefill_concurrency_positive",
        ["prefill-concurrency"],
        |_owner, plan| {
            let value = authored_profiling_value(
                plan,
                |field| matches!(field, PhaseField::PrefillConcurrency(_)),
                |field| match field {
                    PhaseField::PrefillConcurrency(AuthoredValue::Explicit(value)) => Some(*value),
                    _ => None,
                },
            );
            ensure!(
                value.is_none_or(|value| value > 0),
                "--prefill-concurrency must contain positive values"
            );
        }
    ),
    owner_rule!(
        "arguments.num_conversations_positive",
        ["num-conversations"],
        |_owner, plan| {
            let value = authored_profiling_value(
                plan,
                |field| matches!(field, PhaseField::Sessions(_)),
                |field| match field {
                    PhaseField::Sessions(AuthoredValue::Explicit(value)) => Some(*value),
                    _ => None,
                },
            );
            ensure!(
                value
                    .and_then(aiperf_core::config::model::phase::PhaseSessions::count)
                    .is_none_or(|count| count > 0),
                "--num-conversations must contain positive values"
            );
        }
    ),
    owner_rule!(
        "arguments.num_users_positive",
        ["num-users"],
        |_owner, plan| {
            let value = authored_profiling_value(
                plan,
                |field| matches!(field, PhaseField::Users(_)),
                |field| match field {
                    PhaseField::Users(AuthoredValue::Explicit(value)) => Some(*value),
                    _ => None,
                },
            );
            ensure!(
                value.is_none_or(|value| value > 0),
                "--num-users must contain positive values"
            );
        }
    ),
    owner_rule!(
        "arguments.request_rate_positive",
        ["request-rate"],
        |_owner, plan| {
            // Name the offending value — the sweep-list wording "must
            // contain positive values" left a `--request-rate 0` author guessing
            // which value was rejected. Positive-form NaN rejection (a bare
            // `!(v > 0.0)` trips `clippy::neg_cmp_op_on_partial_ord`; the numeric
            // finiteness sweep still rejects NaN one layer earlier, as
            // `non_positive_request_rate_names_the_offending_value` pins).
            let offending = authored_profiling_value(
                plan,
                |field| matches!(field, PhaseField::Rate(_)),
                |field| match field {
                    PhaseField::Rate(AuthoredValue::Explicit(value)) => Some(*value),
                    _ => None,
                },
            )
            .filter(|value| !(value.is_finite() && *value > 0.0));
            if let Some(offending) = offending {
                bail!("--request-rate must be positive; got {offending}");
            }
        }
    ),
    owner_rule!(
        "arguments.benchmark_duration_positive",
        ["benchmark-duration"],
        |_owner, plan| {
            let value = authored_profiling_value(
                plan,
                |field| matches!(field, PhaseField::Duration(_)),
                |field| {
                    match field {
                    PhaseField::Duration(AuthoredValue::Explicit(
                        aiperf_workloads::resolve::options::canonical_options::phase::ConfigDuration::Seconds(
                            seconds,
                        ),
                    )) => Some(*seconds),
                    _ => None,
                }
                },
            );
            ensure!(
                value.is_none_or(|value| value > 0.0),
                "--benchmark-duration must contain positive values"
            );
        }
    ),
];

/// Evaluate the list-valued knob domains over the operation stack.
/// `compile_profile_inner` calls this whole-family evaluator directly at the
/// established `LIST_POSITIVE` position (unlike the other families, which are
/// replayed rule-by-rule via `run_stack_rule`).
pub(super) fn check_list_positive(plan: &PartialCanonicalPlan) -> Result<()> {
    LIST_POSITIVE_RULES
        .iter()
        .try_for_each(|rule| (rule.check)(&(), plan))
}

/// Dataset source-selection rules over the operation stack, in the established
/// `FIXED_SCHEDULE_AND_DATASET_SOURCE` order: every CLI
/// source knob lands as a typed `DatasetField` operation on the single CLI
/// dataset item. `dataset.think_time_excludes_ignore_delays` reads the
/// run-level overlays its hoisted knobs author. The `lower_dataset_item` YAML
/// twins sit as post-rules backstops. At the same position
/// `fixed_schedule.offsets_require_fixed_schedule`
/// runs after `dataset.think_time_excludes_ignore_delays` and before
/// `dataset.custom_type_not_moved`; the wiring assembles that order.
pub(super) static DATASET_SOURCE_RULES: &[StackRule] = &[
    owner_rule!(
        "dataset.file_format_requires_input_file",
        ["custom-dataset-type", "graph-format", "input-file"],
        |_owner, plan| {
            use aiperf_workloads::resolve::options::canonical_options::dataset::DatasetField;
            let format = authored_dataset_field(plan, |field| {
                matches!(
                    field,
                    DatasetField::GraphFormat(_) | DatasetField::CustomDatasetType(_)
                )
            });
            let input =
                authored_dataset_field(plan, |field| matches!(field, DatasetField::InputFile(_)));
            ensure!(
                format.is_none() || input.is_some(),
                "--custom-dataset-type and --graph-format require --input-file"
            );
        }
    ),
    owner_rule!(
        "dataset.graph_format_builtin",
        ["graph-format"],
        |_owner, plan| {
            use aiperf_workloads::resolve::options::canonical_options::dataset::DatasetField;
            let format = authored_dataset_string(
                plan,
                |field| matches!(field, DatasetField::GraphFormat(_)),
                |field| match field {
                    DatasetField::GraphFormat(AuthoredValue::Explicit(format)) => {
                        Some(format.as_str())
                    }
                    _ => None,
                },
            );
            ensure!(
                format
                    .is_none_or(aiperf_core::config::model::workload_kind::is_builtin_graph_format),
                "--graph-format must name a supported built-in graph format"
            );
        }
    ),
    owner_rule!(
        "dataset.input_file_excludes_public",
        [
            "input-file",
            "public-dataset",
            "hf-dataset",
            "hf-weka-dataset",
            "hf-mooncake-dataset",
        ],
        |_owner, plan| {
            use aiperf_workloads::resolve::options::canonical_options::dataset::DatasetField;
            let public = authored_dataset_field(plan, |field| {
                matches!(
                    field,
                    DatasetField::PublicDataset(_)
                        | DatasetField::HfDataset(_)
                        | DatasetField::HfWekaDataset(_)
                        | DatasetField::CliHfWekaDataset(_)
                        | DatasetField::HfMooncakeDataset(_)
                        | DatasetField::CliHfMooncakeDataset(_)
                )
            });
            let input =
                authored_dataset_field(plan, |field| matches!(field, DatasetField::InputFile(_)));
            ensure!(
                !(input.is_some() && public.is_some()),
                "--input-file conflicts with --public-dataset/--hf-dataset/--hf-weka-dataset/--hf-mooncake-dataset"
            );
        }
    ),
    owner_rule!(
        "dataset.hf_dataset_excludes_public",
        [
            "hf-dataset",
            "public-dataset",
            "hf-weka-dataset",
            "hf-mooncake-dataset"
        ],
        |_owner, plan| {
            use aiperf_workloads::resolve::options::canonical_options::dataset::DatasetField;
            let hf =
                authored_dataset_field(plan, |field| matches!(field, DatasetField::HfDataset(_)));
            let public = authored_dataset_field(plan, |field| {
                matches!(
                    field,
                    DatasetField::PublicDataset(_)
                        | DatasetField::HfWekaDataset(_)
                        | DatasetField::CliHfWekaDataset(_)
                        | DatasetField::HfMooncakeDataset(_)
                        | DatasetField::CliHfMooncakeDataset(_)
                )
            });
            ensure!(
                !(hf.is_some() && public.is_some()),
                "--hf-dataset conflicts with --public-dataset/--hf-weka-dataset/--hf-mooncake-dataset"
            );
        }
    ),
    owner_rule!(
        "dataset.hf_options_require_public",
        [
            "hf-subset",
            "hf-split",
            "hf-revision",
            "hf-text-column",
            "hf-output-column",
            "hf-output-len",
        ],
        |_owner, plan| {
            use aiperf_workloads::resolve::options::canonical_options::dataset::DatasetField;
            let public = authored_dataset_field(plan, |field| {
                matches!(
                    field,
                    DatasetField::PublicDataset(_)
                        | DatasetField::HfDataset(_)
                        | DatasetField::HfWekaDataset(_)
                        | DatasetField::CliHfWekaDataset(_)
                        | DatasetField::HfMooncakeDataset(_)
                        | DatasetField::CliHfMooncakeDataset(_)
                )
            });
            let options: [DatasetOptionGate; 6] = [
                (
                    |field| matches!(field, DatasetField::HfDatasetSubset(_)),
                    "--hf-subset requires a public dataset",
                ),
                (
                    |field| matches!(field, DatasetField::HfDatasetSplit(_)),
                    "--hf-split requires a public dataset",
                ),
                (
                    |field| matches!(field, DatasetField::HfDatasetRevision(_)),
                    "--hf-revision requires a public dataset",
                ),
                (
                    |field| matches!(field, DatasetField::HfTextColumn(_)),
                    "--hf-text-column requires a public dataset",
                ),
                (
                    |field| matches!(field, DatasetField::HfOutputColumn(_)),
                    "--hf-output-column requires a public dataset",
                ),
                (
                    |field| matches!(field, DatasetField::HfOutputLen(_)),
                    "--hf-output-len requires a public dataset",
                ),
            ];
            for (selects, message) in options {
                ensure!(
                    authored_dataset_field(plan, selects).is_none() || public.is_some(),
                    "{message}"
                );
            }
        }
    ),
    owner_rule!(
        "dataset.hf_format_requires_hf_dataset",
        ["hf-format", "hf-dataset"],
        |_owner, plan| {
            use aiperf_workloads::resolve::options::canonical_options::dataset::DatasetField;
            let format = authored_dataset_string(
                plan,
                |field| matches!(field, DatasetField::HfDatasetFormat(_)),
                |field| match field {
                    DatasetField::HfDatasetFormat(AuthoredValue::Explicit(format)) => {
                        Some(format.as_str())
                    }
                    _ => None,
                },
            );
            if let Some(format) = format {
                let hf = authored_dataset_field(plan, |field| {
                    matches!(field, DatasetField::HfDataset(_))
                });
                ensure!(
                    hf.is_some(),
                    "--hf-format {format} reaches one only with --hf-dataset"
                );
            }
        }
    ),
    owner_rule!(
        "dataset.filter_requires_public",
        ["dataset-filter"],
        |_owner, plan| {
            use aiperf_workloads::resolve::options::canonical_options::dataset::DatasetField;
            let filter = authored_dataset_field(plan, |field| {
                matches!(field, DatasetField::DatasetFilter(_))
            });
            let public = authored_dataset_field(plan, |field| {
                matches!(
                    field,
                    DatasetField::PublicDataset(_)
                        | DatasetField::HfDataset(_)
                        | DatasetField::HfWekaDataset(_)
                        | DatasetField::CliHfWekaDataset(_)
                        | DatasetField::HfMooncakeDataset(_)
                        | DatasetField::CliHfMooncakeDataset(_)
                )
            });
            // A file dataset has no other loader-option channel: the Config-v2
            // file grammar carries no options bag (the oracle's `FileDataset`
            // is `extra="forbid"`), so `--dataset-filter` is how a file
            // dataset's format-specific option — `hf_instruction_response`'s
            // `prompt_column`, `hf_conversation`'s `conversation_column` —
            // reaches its loader. Without this the two formats are registered
            // and shipped but cannot be driven from a local file.
            let file =
                authored_dataset_field(plan, |field| matches!(field, DatasetField::InputFile(_)));
            ensure!(
                filter.is_none() || public.is_some() || file.is_some(),
                "--dataset-filter requires a public dataset or a file dataset (--input-file)"
            );
        }
    ),
    owner_rule!(
        "dataset.hf_weka_requires_weka_hf",
        ["hf-weka-dataset", "public-dataset"],
        |_owner, plan| {
            use aiperf_workloads::resolve::options::canonical_options::dataset::DatasetField;
            let weka = authored_dataset_field(plan, |field| {
                matches!(
                    field,
                    DatasetField::HfWekaDataset(_) | DatasetField::CliHfWekaDataset(_)
                )
            });
            let public = authored_dataset_string(
                plan,
                |field| matches!(field, DatasetField::PublicDataset(_)),
                |field| match field {
                    DatasetField::PublicDataset(AuthoredValue::Explicit(name)) => {
                        Some(name.as_str())
                    }
                    _ => None,
                },
            );
            ensure!(
                weka.is_none()
                    || public.is_none_or(|name| {
                        aiperf_core::config::model::public_catalog::normalize_name(name)
                            == "weka_hf"
                    }),
                "--hf-weka-dataset requires --public-dataset weka_hf"
            );
        }
    ),
    owner_rule!(
        "dataset.hf_mooncake_requires_mooncake_hf",
        [
            "hf-mooncake-dataset",
            "hf-mooncake-split",
            "mooncake-trace-to-hf-mapping",
            "public-dataset",
        ],
        |_owner, plan| {
            use aiperf_workloads::resolve::options::canonical_options::dataset::DatasetField;
            let public = authored_dataset_string(
                plan,
                |field| matches!(field, DatasetField::PublicDataset(_)),
                |field| match field {
                    DatasetField::PublicDataset(AuthoredValue::Explicit(name)) => {
                        Some(name.as_str())
                    }
                    _ => None,
                },
            );
            let is_mooncake_hf = public.is_none_or(|name| {
                aiperf_core::config::model::public_catalog::normalize_name(name) == "mooncake_hf"
            });
            // `--hf-mooncake-dataset` alone selects `mooncake_hf`; the two
            // companion flags need that selection to exist. Every refusal
            // repeats the oracle's `_validate_hf_mooncake` wording verbatim.
            let selects_mooncake = is_mooncake_hf
                && (public.is_some()
                    || authored_dataset_field(plan, |field| {
                        matches!(field, DatasetField::CliHfMooncakeDataset(_))
                    })
                    .is_some());
            ensure!(
                authored_dataset_field(plan, |field| {
                    matches!(
                        field,
                        DatasetField::HfMooncakeDataset(_) | DatasetField::CliHfMooncakeDataset(_)
                    )
                })
                .is_none()
                    || is_mooncake_hf,
                "hf_mooncake_dataset (--hf-mooncake-dataset) can only be used with \
                 dataset mooncake_hf (--public-dataset mooncake_hf)"
            );
            ensure!(
                authored_dataset_field(plan, |field| {
                    matches!(
                        field,
                        DatasetField::HfMooncakeSplit(_) | DatasetField::CliHfMooncakeSplit(_)
                    )
                })
                .is_none()
                    || selects_mooncake,
                "hf_mooncake_split (--hf-mooncake-split) can only be used with \
                 dataset mooncake_hf (--public-dataset mooncake_hf)"
            );
            ensure!(
                authored_dataset_field(plan, |field| {
                    matches!(
                        field,
                        DatasetField::MooncakeTraceToHfMapping(_)
                            | DatasetField::CliMooncakeTraceToHfMapping(_)
                    )
                })
                .is_none()
                    || selects_mooncake,
                "mooncake_trace_to_hf_mapping (--mooncake-trace-to-hf-mapping) can only \
                 be used with dataset mooncake_hf (--public-dataset mooncake_hf)"
            );
        }
    ),
    owner_rule!(
        "dataset.think_time_excludes_ignore_delays",
        ["use-think-time-only", "ignore-trace-delays"],
        |_owner, plan| {
            use aiperf_workloads::resolve::options::canonical_options::dataset::DatasetField;
            let think = authored_dataset_field(plan, |field| {
                matches!(
                    field,
                    DatasetField::UseThinkTimeOnly(AuthoredValue::Explicit(true))
                )
            });
            let ignore = authored_dataset_field(plan, |field| {
                matches!(
                    field,
                    DatasetField::IgnoreTraceDelays(AuthoredValue::Explicit(true))
                )
            });
            ensure!(
                !(think.is_some() && ignore.is_some()),
                "--use-think-time-only and --ignore-trace-delays are mutually exclusive"
            );
        }
    ),
    owner_rule!(
        "dataset.custom_type_not_moved",
        ["custom-dataset-type"],
        |_owner, plan| {
            use aiperf_workloads::resolve::options::canonical_options::dataset::DatasetField;
            let kind = authored_dataset_string(
                plan,
                |field| matches!(field, DatasetField::CustomDatasetType(_)),
                |field| match field {
                    DatasetField::CustomDatasetType(AuthoredValue::Explicit(kind)) => {
                        Some(kind.as_str())
                    }
                    _ => None,
                },
            );
            if let Some(message) =
                kind.and_then(aiperf_core::config::model::speed_bench::moved_custom_format_message)
            {
                bail!("{message}");
            }
        }
    ),
    owner_rule!(
        "dataset.custom_type_native",
        ["custom-dataset-type"],
        |_owner, plan| {
            use aiperf_workloads::resolve::options::canonical_options::dataset::DatasetField;
            let kind = authored_dataset_string(
                plan,
                |field| matches!(field, DatasetField::CustomDatasetType(_)),
                |field| match field {
                    DatasetField::CustomDatasetType(AuthoredValue::Explicit(kind)) => {
                        Some(kind.as_str())
                    }
                    _ => None,
                },
            );
            let Some(kind) = kind else { return Ok(()) };
            if !is_native_custom_dataset_type(kind) {
                // Name every valid type and suggest the closest one
                // so a typo is actionable. Single-quote the authored
                // value and the suggestion, matching the endpoint-type message
                // and the oracle's Python repr style. The valid set unions the
                // non-graph types with the built-in graph inventory, and the
                // message names `--graph-format` because the two flags lower to
                // the same dataset `format` field.
                let valid = native_custom_dataset_types();
                let suggestion =
                    aiperf_core::fsio::text::closest_match(kind, valid.iter().copied())
                        .map_or_else(String::new, |candidate| {
                            format!("; did you mean '{candidate}'?")
                        });
                bail!(
                    "native profile does not support this --custom-dataset-type '{kind}'; graph input formats may also be given via --graph-format; valid types: {}{suggestion}",
                    valid.join(", ")
                );
            }
        }
    ),
];

/// Evaluate the dataset source-selection rules over the operation stack.
/// Test-only wrapper: production replays each rule individually via
/// `run_stack_rule`.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn check_dataset_source(plan: &PartialCanonicalPlan) -> Result<()> {
    DATASET_SOURCE_RULES
        .iter()
        .try_for_each(|rule| (rule.check)(&(), plan))
}

#[cfg(test)]
mod tests {
    fn all_rules() -> impl Iterator<Item = (&'static str, &'static [&'static str])> {
        super::FIXED_SCHEDULE
            .iter()
            .chain(super::TIMING_AND_ARRIVAL_RULES)
            .chain(super::ARGUMENT_DOMAIN_STACK_RULES)
            .chain(super::NUMERIC_FINITE_RULES)
            .chain(super::LIST_POSITIVE_RULES)
            .chain(super::DATASET_SOURCE_RULES)
            .map(|rule| (rule.id, rule.concerns))
            .chain(
                super::NETWORK_LATENCY
                    .iter()
                    .map(|rule| (rule.id, rule.concerns)),
            )
    }

    /// The stack-rule dispatch is by string id: pin both directions — every
    /// `run_stack_rule(FAMILY, "id", ...)` call site in `profile.rs` resolves
    /// against the named family, and every rule of a per-rule-dispatched
    /// family is invoked at least once. (`LIST_POSITIVE_RULES` runs wholesale
    /// through its `check_*` evaluator.)
    #[test]
    fn run_stack_rule_call_sites_cover_every_declared_rule() {
        let source = include_str!("../profile.rs");
        let families: &[(&str, &[super::OwnerRule<()>])] = &[
            ("FIXED_SCHEDULE", super::FIXED_SCHEDULE),
            ("TIMING_AND_ARRIVAL_RULES", super::TIMING_AND_ARRIVAL_RULES),
            (
                "ARGUMENT_DOMAIN_STACK_RULES",
                super::ARGUMENT_DOMAIN_STACK_RULES,
            ),
            ("NUMERIC_FINITE_RULES", super::NUMERIC_FINITE_RULES),
            ("DATASET_SOURCE_RULES", super::DATASET_SOURCE_RULES),
        ];
        let mut invoked: std::collections::BTreeMap<&str, std::collections::BTreeSet<&str>> =
            families
                .iter()
                .map(|(name, _)| (*name, std::collections::BTreeSet::new()))
                .collect();
        let mut rest = source;
        while let Some(at) = rest.find("run_stack_rule(") {
            rest = &rest[at + "run_stack_rule(".len()..];
            let mut args = rest.splitn(4, ',');
            let family = args
                .next()
                .unwrap_or("")
                .trim()
                .trim_start_matches("rules::");
            let family = family.trim_start_matches("crate::profile::rules::");
            let id = args.next().and_then(|arg| {
                arg.trim()
                    .strip_prefix('"')
                    .and_then(|s| s.split('"').next())
            });
            let Some(id) = id else {
                panic!("a `run_stack_rule` call site is missing its id literal");
            };
            let Some((_, rules)) = families.iter().find(|(name, _)| *name == family) else {
                panic!("a `run_stack_rule` call site names an unknown family `{family}`");
            };
            assert!(
                rules.iter().any(|rule| rule.id == id),
                "`run_stack_rule` call site names unknown rule id `{id}` in family `{family}`"
            );
            invoked
                .get_mut(family)
                .expect("every dispatched family is tracked")
                .insert(id);
        }
        for (name, rules) in families {
            let missing: Vec<_> = rules
                .iter()
                .map(|rule| rule.id)
                .filter(|id| !invoked[name].contains(id))
                .collect();
            assert!(
                missing.is_empty(),
                "family `{name}` has rules no `run_stack_rule` call site invokes: {missing:?}"
            );
        }
    }

    /// The network-latency family dispatches through `run_network_latency_rule`
    /// (its rules interleave with the mean/ping-interval domain validators, so
    /// no wholesale call site exists): pin that every literal id in
    /// `profile.rs` resolves and every rule is invoked at least once.
    #[test]
    fn run_network_latency_rule_call_sites_cover_every_declared_rule() {
        let source = include_str!("../profile.rs");
        let mut invoked: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
        let mut rest = source;
        while let Some(at) = rest.find("run_network_latency_rule(") {
            rest = &rest[at + "run_network_latency_rule(".len()..];
            let mut args = rest.splitn(3, ',');
            let _plan = args.next();
            let id = args.next().and_then(|arg| {
                arg.trim()
                    .strip_prefix('"')
                    .and_then(|s| s.split('"').next())
            });
            let Some(id) = id else {
                panic!("a `run_network_latency_rule` call site is missing its id literal");
            };
            assert!(
                super::NETWORK_LATENCY.iter().any(|rule| rule.id == id),
                "`run_network_latency_rule` call site names unknown rule id `{id}`"
            );
            invoked.insert(id);
        }
        let missing: Vec<_> = super::NETWORK_LATENCY
            .iter()
            .map(|rule| rule.id)
            .filter(|id| !invoked.contains(id))
            .collect();
        assert!(
            missing.is_empty(),
            "NETWORK_LATENCY has rules no `run_network_latency_rule` call site invokes: {missing:?}"
        );
    }

    #[test]
    fn network_latency_rules_use_materialized_values_and_authored_spellings() {
        use aiperf_core::config::authoring::source::OpSource;
        use aiperf_workloads::resolve::options::canonical_plan::{
            CanonicalOverlay, NetworkLatencyOverlay, PartialCanonicalPlan,
        };

        let mut plan = PartialCanonicalPlan::cli_only();
        plan.apply(
            OpSource::key("benchmark.rtt.automatic"),
            CanonicalOverlay::NetworkLatency(NetworkLatencyOverlay::Automatic(true)),
        );
        plan.apply(
            OpSource::key("benchmark.rtt.mean"),
            CanonicalOverlay::NetworkLatency(NetworkLatencyOverlay::MeanMs(1.0)),
        );
        assert_eq!(
            super::check_network_latency(&plan).unwrap_err().to_string(),
            "Cannot use both benchmark.rtt.automatic and benchmark.rtt.mean together. Automatic measures the RTT; mean sets it directly."
        );
    }

    #[test]
    fn network_latency_cli_automatic_clears_a_lower_layer_mean() {
        use aiperf_core::config::authoring::source::OpSource;
        use aiperf_workloads::resolve::options::canonical_plan::{
            CanonicalOverlay, NetworkLatencyOverlay, PartialCanonicalPlan,
        };

        let mut plan = PartialCanonicalPlan::cli_only();
        plan.apply(
            OpSource::key("benchmark.networkLatency.meanMs"),
            CanonicalOverlay::NetworkLatency(NetworkLatencyOverlay::MeanMs(1.0)),
        );
        plan.apply_flag(
            "--network-latency-automatic",
            CanonicalOverlay::NetworkLatency(NetworkLatencyOverlay::Automatic(true)),
        );
        plan.apply_flag(
            "--network-latency-ping-interval",
            CanonicalOverlay::NetworkLatency(NetworkLatencyOverlay::PingInterval(2.0)),
        );
        super::check_network_latency(&plan).expect("CLI automatic supersedes YAML fixed RTT");
        let owner = plan.materialized_network_latency();
        assert!(owner.enabled);
        assert!(owner.mean_ms.is_none());
        assert_eq!(owner.ping_interval, 2.0);
    }

    #[test]
    fn network_latency_interval_without_automatic_keeps_its_diagnostic() {
        use aiperf_workloads::resolve::options::canonical_plan::{
            CanonicalOverlay, NetworkLatencyOverlay, PartialCanonicalPlan,
        };

        let mut plan = PartialCanonicalPlan::cli_only();
        plan.apply_flag(
            "--network-latency-ping-interval",
            CanonicalOverlay::NetworkLatency(NetworkLatencyOverlay::PingInterval(2.0)),
        );
        assert_eq!(
            super::check_network_latency(&plan).unwrap_err().to_string(),
            "--network-latency-ping-interval only applies when --network-latency-automatic is set (or --network-latency-mean is provided)."
        );
    }

    #[test]
    fn network_latency_interval_with_fixed_mean_keeps_its_distinct_diagnostic() {
        use aiperf_workloads::resolve::options::canonical_plan::{
            CanonicalOverlay, NetworkLatencyOverlay, PartialCanonicalPlan,
        };

        let mut plan = PartialCanonicalPlan::cli_only();
        plan.apply_flag(
            "--network-latency-mean",
            CanonicalOverlay::NetworkLatency(NetworkLatencyOverlay::MeanMs(5.0)),
        );
        plan.apply_flag(
            "--network-latency-ping-interval",
            CanonicalOverlay::NetworkLatency(NetworkLatencyOverlay::PingInterval(2.0)),
        );
        assert_eq!(
            super::check_network_latency(&plan).unwrap_err().to_string(),
            "--network-latency-ping-interval only applies with --network-latency-automatic, not with --network-latency-mean."
        );
    }

    /// Push one authored profiling-phase field operation, as the generated
    /// CLI layer does.
    #[cfg(test)]
    fn apply_profiling_field(
        plan: &mut super::PartialCanonicalPlan,
        flag: &'static str,
        field: super::PhaseField,
    ) {
        plan.apply_flag(
            flag,
            super::CanonicalOverlay::PhaseField(super::SelectedPhaseField {
                selector: super::PhaseSelector::Role(super::PhaseRole::Profiling),
                field,
                spelling: flag,
            }),
        );
    }

    #[test]
    fn fixed_schedule_rejects_an_authored_rate_conflict() {
        use super::AuthoredValue;

        let mut plan = super::PartialCanonicalPlan::cli_only();
        apply_profiling_field(
            &mut plan,
            "--fixed-schedule",
            super::PhaseField::FixedSchedule(AuthoredValue::Explicit(true)),
        );
        apply_profiling_field(
            &mut plan,
            "--request-rate",
            super::PhaseField::Rate(AuthoredValue::Explicit(5.0)),
        );
        assert_eq!(
            super::check_fixed_schedule(&plan).unwrap_err().to_string(),
            "--request-rate cannot be combined with fixed-schedule profiling; use --warmup-request-rate for independent warmup pacing"
        );
    }

    #[test]
    fn fixed_schedule_rejects_out_of_order_offsets_without_the_flag() {
        use super::AuthoredValue;

        let mut plan = super::PartialCanonicalPlan::cli_only();
        apply_profiling_field(
            &mut plan,
            "--fixed-schedule-start-offset",
            super::PhaseField::StartOffset(AuthoredValue::Explicit(5)),
        );
        apply_profiling_field(
            &mut plan,
            "--fixed-schedule-end-offset",
            super::PhaseField::EndOffset(AuthoredValue::Explicit(3)),
        );
        assert_eq!(
            super::check_fixed_schedule(&plan).unwrap_err().to_string(),
            "fixed-schedule offsets must be non-negative with start <= end"
        );
    }

    #[test]
    fn fixed_schedule_offset_options_require_the_flag() {
        use super::AuthoredValue;

        let mut plan = super::PartialCanonicalPlan::cli_only();
        apply_profiling_field(
            &mut plan,
            "--fixed-schedule-start-offset",
            super::PhaseField::StartOffset(AuthoredValue::Explicit(5)),
        );
        assert_eq!(
            super::check_fixed_schedule(&plan).unwrap_err().to_string(),
            "fixed-schedule offset options require --fixed-schedule"
        );
        apply_profiling_field(
            &mut plan,
            "--fixed-schedule",
            super::PhaseField::FixedSchedule(AuthoredValue::Explicit(true)),
        );
        super::check_fixed_schedule(&plan).expect("the flag satisfies the offset options");
    }

    #[test]
    fn fixed_schedule_false_overrides_an_earlier_authored_true() {
        let mut plan = super::PartialCanonicalPlan::cli_only();
        for enabled in [true, false] {
            apply_profiling_field(
                &mut plan,
                "--fixed-schedule",
                super::PhaseField::FixedSchedule(super::AuthoredValue::Explicit(enabled)),
            );
        }
        apply_profiling_field(
            &mut plan,
            "--fixed-schedule-start-offset",
            super::PhaseField::StartOffset(super::AuthoredValue::Explicit(0)),
        );
        assert!(super::check_fixed_schedule(&plan).is_err());
    }

    #[test]
    fn fixed_schedule_auto_promotion_does_not_authorize_offsets() {
        use super::AuthoredValue;

        let mut plan = super::PartialCanonicalPlan::cli_only();
        plan.apply_derived(
            "trace timestamps promote fixed schedule",
            super::CanonicalOverlay::PhaseField(super::SelectedPhaseField {
                selector: super::PhaseSelector::Role(super::PhaseRole::Profiling),
                field: super::PhaseField::FixedSchedule(AuthoredValue::Explicit(true)),
                spelling: "--fixed-schedule",
            }),
        );
        apply_profiling_field(
            &mut plan,
            "--fixed-schedule-start-offset",
            super::PhaseField::StartOffset(AuthoredValue::Explicit(5)),
        );
        assert_eq!(
            super::check_fixed_schedule(&plan).unwrap_err().to_string(),
            "fixed-schedule offset options require --fixed-schedule"
        );
    }

    #[test]
    fn fixed_schedule_auto_offset_true_conflicts_with_start_offset() {
        use super::AuthoredValue;

        let mut plan = super::PartialCanonicalPlan::cli_only();
        apply_profiling_field(
            &mut plan,
            "--fixed-schedule-auto-offset",
            super::PhaseField::AutoOffset(AuthoredValue::Explicit(true)),
        );
        apply_profiling_field(
            &mut plan,
            "--fixed-schedule-start-offset",
            super::PhaseField::StartOffset(AuthoredValue::Explicit(5)),
        );
        assert_eq!(
            super::check_fixed_schedule(&plan).unwrap_err().to_string(),
            "--fixed-schedule-auto-offset true conflicts with --fixed-schedule-start-offset"
        );
    }

    #[test]
    fn fixed_schedule_accepts_plain_profiling() {
        use super::AuthoredValue;

        let mut plan = super::PartialCanonicalPlan::cli_only();
        apply_profiling_field(
            &mut plan,
            "--request-rate",
            super::PhaseField::Rate(AuthoredValue::Explicit(5.0)),
        );
        apply_profiling_field(
            &mut plan,
            "--no-fixed-schedule",
            super::PhaseField::FixedSchedule(AuthoredValue::Explicit(false)),
        );
        super::check_fixed_schedule(&plan).expect("no fixed-schedule, no conflict");
    }

    #[test]
    fn fixed_schedule_auto_promotion_rejects_an_authored_rate() {
        use super::AuthoredValue;

        // The fragment slots read the post-promotion fragment; on the stack
        // the auto-promotion is the Derived op the wiring records.
        let mut plan = super::PartialCanonicalPlan::cli_only();
        plan.apply_derived(
            "trace timestamps promote fixed schedule",
            super::CanonicalOverlay::PhaseField(super::SelectedPhaseField {
                selector: super::PhaseSelector::Role(super::PhaseRole::Profiling),
                field: super::PhaseField::FixedSchedule(AuthoredValue::Explicit(true)),
                spelling: "--fixed-schedule",
            }),
        );
        apply_profiling_field(
            &mut plan,
            "--request-rate",
            super::PhaseField::Rate(AuthoredValue::Explicit(5.0)),
        );
        assert_eq!(
            super::check_fixed_schedule(&plan).unwrap_err().to_string(),
            "--request-rate cannot be combined with fixed-schedule profiling; use --warmup-request-rate for independent warmup pacing"
        );
    }

    /// Push one authored warmup-phase field operation, as the generated CLI
    /// layer does.
    #[cfg(test)]
    fn apply_warmup_field(
        plan: &mut super::PartialCanonicalPlan,
        flag: &'static str,
        field: super::PhaseField,
    ) {
        plan.apply_flag(
            flag,
            super::CanonicalOverlay::PhaseField(super::SelectedPhaseField {
                selector: super::PhaseSelector::Role(super::PhaseRole::Warmup),
                field,
                spelling: flag,
            }),
        );
    }

    #[test]
    fn timing_rejects_grace_period_without_duration() {
        use super::AuthoredValue;
        use aiperf_workloads::resolve::options::canonical_options::phase::ConfigDuration;

        let mut plan = super::PartialCanonicalPlan::cli_only();
        apply_profiling_field(
            &mut plan,
            "--benchmark-grace-period",
            super::PhaseField::GracePeriod(AuthoredValue::Explicit(ConfigDuration::Seconds(1.0))),
        );
        assert_eq!(
            super::check_timing_and_arrival(&plan)
                .unwrap_err()
                .to_string(),
            "--benchmark-grace-period requires --benchmark-duration to be set. Grace period only applies after a duration-bounded run; drop --benchmark-grace-period or pass --benchmark-duration as well."
        );
    }

    #[test]
    fn timing_rejects_non_finite_grace_period_after_duration_checks_pass() {
        use super::AuthoredValue;
        use aiperf_workloads::resolve::options::canonical_options::phase::ConfigDuration;

        let mut plan = super::PartialCanonicalPlan::cli_only();
        apply_profiling_field(
            &mut plan,
            "--benchmark-duration",
            super::PhaseField::Duration(AuthoredValue::Explicit(ConfigDuration::Seconds(60.0))),
        );
        apply_profiling_field(
            &mut plan,
            "--benchmark-grace-period",
            super::PhaseField::GracePeriod(AuthoredValue::Explicit(ConfigDuration::Seconds(
                f64::INFINITY,
            ))),
        );
        assert_eq!(
            super::check_timing_and_arrival(&plan)
                .unwrap_err()
                .to_string(),
            "--benchmark-grace-period must be finite; native runs do not support infinite durations, use a large finite value"
        );
    }

    #[test]
    fn timing_rejects_non_positive_warmup_duration_first() {
        use super::AuthoredValue;
        use aiperf_workloads::resolve::options::canonical_options::phase::ConfigDuration;

        let mut plan = super::PartialCanonicalPlan::cli_only();
        apply_warmup_field(
            &mut plan,
            "--warmup-duration",
            super::PhaseField::Duration(AuthoredValue::Explicit(ConfigDuration::Seconds(0.0))),
        );
        assert_eq!(
            super::check_timing_and_arrival(&plan)
                .unwrap_err()
                .to_string(),
            "--warmup-duration must be positive"
        );
    }

    #[test]
    fn timing_rejects_user_centric_rate_without_users() {
        use super::AuthoredValue;

        let mut plan = super::PartialCanonicalPlan::cli_only();
        apply_profiling_field(
            &mut plan,
            "--user-centric-rate",
            super::PhaseField::UserCentricRate(AuthoredValue::Explicit(2.0)),
        );
        assert_eq!(
            super::check_timing_and_arrival(&plan)
                .unwrap_err()
                .to_string(),
            "--user-centric-rate and --num-users must be supplied together"
        );
    }

    #[test]
    fn timing_rejects_rate_and_rate_series_together() {
        use super::AuthoredValue;
        use aiperf_workloads::resolve::options::canonical_options::phase::ConfigRateSeries;

        let mut plan = super::PartialCanonicalPlan::cli_only();
        apply_profiling_field(
            &mut plan,
            "--request-rate",
            super::PhaseField::Rate(AuthoredValue::Explicit(5.0)),
        );
        apply_profiling_field(
            &mut plan,
            "--request-rate-series",
            super::PhaseField::RateSeries(AuthoredValue::Explicit(ConfigRateSeries::Path(
                std::path::PathBuf::from("series.json"),
            ))),
        );
        assert_eq!(
            super::check_timing_and_arrival(&plan)
                .unwrap_err()
                .to_string(),
            "--request-rate conflicts with --request-rate-series"
        );
    }

    #[test]
    fn timing_rejects_smoothness_with_a_non_gamma_pattern() {
        use super::AuthoredValue;

        let mut plan = super::PartialCanonicalPlan::cli_only();
        apply_profiling_field(
            &mut plan,
            "--arrival-smoothness",
            super::PhaseField::Smoothness(AuthoredValue::Explicit(2.0)),
        );
        apply_profiling_field(
            &mut plan,
            "--arrival-pattern",
            super::PhaseField::ArrivalPattern(AuthoredValue::Explicit("poisson".to_owned())),
        );
        assert_eq!(
            super::check_timing_and_arrival(&plan)
                .unwrap_err()
                .to_string(),
            "--arrival-smoothness requires --arrival-pattern gamma"
        );
    }

    #[test]
    fn timing_accepts_smoothness_without_an_authored_pattern() {
        use super::AuthoredValue;

        // The fragment slot reads `arrival_pattern.as_deref().is_none_or(gamma)`:
        // an unauthored pattern passes the requires-gamma gate (the phase
        // item's own pattern default applies at materialize).
        let mut plan = super::PartialCanonicalPlan::cli_only();
        apply_profiling_field(
            &mut plan,
            "--arrival-smoothness",
            super::PhaseField::Smoothness(AuthoredValue::Explicit(2.0)),
        );
        super::check_timing_and_arrival(&plan).expect("unauthored pattern passes the gamma gate");
    }

    #[test]
    fn timing_rejects_an_unknown_arrival_pattern() {
        use super::AuthoredValue;

        let mut plan = super::PartialCanonicalPlan::cli_only();
        apply_profiling_field(
            &mut plan,
            "--arrival-pattern",
            super::PhaseField::ArrivalPattern(AuthoredValue::Explicit("bogus".to_owned())),
        );
        assert_eq!(
            super::check_timing_and_arrival(&plan)
                .unwrap_err()
                .to_string(),
            "--arrival-pattern must be one of: poisson, gamma, constant, concurrency_burst, neyman_scott, bartlett_lewis, cox"
        );
    }

    /// Push one authored dataset field operation on the CLI's single item, as
    /// the generated CLI layer does.
    #[cfg(test)]
    fn apply_dataset_field(
        plan: &mut super::PartialCanonicalPlan,
        flag: &'static str,
        field: aiperf_workloads::resolve::options::canonical_options::dataset::DatasetField,
    ) {
        plan.apply_flag(
            flag,
            super::CanonicalOverlay::DatasetField(
                aiperf_workloads::resolve::options::canonical_plan::SelectedDatasetField {
                    selector:
                        aiperf_workloads::resolve::options::canonical_plan::DatasetSelector::Only,
                    field,
                    spelling: flag,
                },
            ),
        );
    }

    #[test]
    fn dataset_source_rejects_input_file_with_a_public_dataset() {
        use super::AuthoredValue;

        let mut plan = super::PartialCanonicalPlan::cli_only();
        apply_dataset_field(
            &mut plan,
            "--input-file",
            aiperf_workloads::resolve::options::canonical_options::dataset::DatasetField::InputFile(
                AuthoredValue::Explicit(std::path::PathBuf::from("trace.jsonl")),
            ),
        );
        apply_dataset_field(
            &mut plan,
            "--public-dataset",
            aiperf_workloads::resolve::options::canonical_options::dataset::DatasetField::PublicDataset(
                AuthoredValue::Explicit("sharegpt".to_owned()),
            ),
        );
        assert_eq!(
            super::check_dataset_source(&plan).unwrap_err().to_string(),
            "--input-file conflicts with \
             --public-dataset/--hf-dataset/--hf-weka-dataset/--hf-mooncake-dataset"
        );
    }

    #[test]
    fn dataset_source_requires_a_public_dataset_for_hf_options() {
        use super::AuthoredValue;

        let mut plan = super::PartialCanonicalPlan::cli_only();
        apply_dataset_field(
            &mut plan,
            "--hf-subset",
            aiperf_workloads::resolve::options::canonical_options::dataset::DatasetField::HfDatasetSubset(
                AuthoredValue::Explicit("sharegpt4o".to_owned()),
            ),
        );
        assert_eq!(
            super::check_dataset_source(&plan).unwrap_err().to_string(),
            "--hf-subset requires a public dataset"
        );
    }

    #[test]
    fn dataset_source_rejects_an_unknown_custom_type_with_a_suggestion() {
        use super::AuthoredValue;

        // The input-file op satisfies the earlier
        // `dataset.file_format_requires_input_file` rule so the suggestion
        // diagnostic is the first failure.
        let mut plan = super::PartialCanonicalPlan::cli_only();
        apply_dataset_field(
            &mut plan,
            "--input-file",
            aiperf_workloads::resolve::options::canonical_options::dataset::DatasetField::InputFile(
                AuthoredValue::Explicit(std::path::PathBuf::from("trace.jsonl")),
            ),
        );
        apply_dataset_field(
            &mut plan,
            "--custom-dataset-type",
            aiperf_workloads::resolve::options::canonical_options::dataset::DatasetField::CustomDatasetType(
                AuthoredValue::Explicit("singl_turn".to_owned()),
            ),
        );
        let message = super::check_dataset_source(&plan).unwrap_err().to_string();
        assert!(
            message.starts_with(
                "native profile does not support this --custom-dataset-type 'singl_turn'; graph input formats may also be given via --graph-format; valid types: "
            ),
            "unexpected message: {message}"
        );
        assert!(message.contains("did you mean 'single_turn'?"), "{message}");
    }

    #[test]
    fn dataset_source_accepts_every_builtin_graph_format_as_a_custom_type() {
        use super::AuthoredValue;

        // `--custom-dataset-type` and `--graph-format` are spellings of the
        // same dataset `format` field, so a built-in graph format must be
        // accepted through either, including `dynamo_trace`, `aiperf_trace`,
        // `agent_recording`, and `otel_genai`.
        for format in aiperf_core::config::model::workload_kind::builtin_graph_formats() {
            let mut plan = super::PartialCanonicalPlan::cli_only();
            apply_dataset_field(
                &mut plan,
                "--input-file",
                aiperf_workloads::resolve::options::canonical_options::dataset::DatasetField::InputFile(
                    AuthoredValue::Explicit(std::path::PathBuf::from("trace.jsonl")),
                ),
            );
            apply_dataset_field(
                &mut plan,
                "--custom-dataset-type",
                aiperf_workloads::resolve::options::canonical_options::dataset::DatasetField::CustomDatasetType(
                    AuthoredValue::Explicit((*format).to_owned()),
                ),
            );
            super::check_dataset_source(&plan)
                .unwrap_or_else(|error| panic!("{format} must be accepted: {error}"));
        }
    }

    #[test]
    fn dataset_source_accepts_every_local_file_public_format_as_a_custom_type() {
        use super::AuthoredValue;

        // These catalog formats load a local file through `load_public_rows`
        // (`jsonl_or_json_rows`) and declare `reads_parquet() == true`, so the
        // Config `format:` key already runs them from a file. Before this list
        // carried them, `--custom-dataset-type` refused the same corpus the
        // Config key accepted. `sharegpt` is the same case: a `.jsonl` path
        // takes its typed per-row decode (`load_sharegpt_jsonl`) and every
        // other source goes through `load_public_rows`.
        for format in [
            "accuracy",
            "mt_bench",
            "mmvu",
            "hf_asr",
            "exgentic",
            "exgentic_v2",
            "sharegpt",
        ] {
            let mut plan = super::PartialCanonicalPlan::cli_only();
            apply_dataset_field(
                &mut plan,
                "--input-file",
                aiperf_workloads::resolve::options::canonical_options::dataset::DatasetField::InputFile(
                    AuthoredValue::Explicit(std::path::PathBuf::from("rows.jsonl")),
                ),
            );
            apply_dataset_field(
                &mut plan,
                "--custom-dataset-type",
                aiperf_workloads::resolve::options::canonical_options::dataset::DatasetField::CustomDatasetType(
                    AuthoredValue::Explicit(format.to_owned()),
                ),
            );
            super::check_dataset_source(&plan)
                .unwrap_or_else(|error| panic!("{format} must be accepted: {error}"));
        }
    }

    #[test]
    fn open_loop_strict_rejects_authored_closed_loop_replay() {
        use super::AuthoredValue;

        let mut plan = super::PartialCanonicalPlan::cli_only();
        apply_dataset_field(
            &mut plan,
            "--open-loop-strict",
            aiperf_workloads::resolve::options::canonical_options::dataset::DatasetField::OpenLoopStrict(
                AuthoredValue::Explicit(true),
            ),
        );
        apply_dataset_field(
            &mut plan,
            "--no-open-loop-replay",
            aiperf_workloads::resolve::options::canonical_options::dataset::DatasetField::OpenLoopReplay(
                AuthoredValue::Explicit(false),
            ),
        );
        assert_eq!(
            super::check_argument_domain_stack_rules(&plan)
                .unwrap_err()
                .to_string(),
            "--open-loop-strict requires open-loop replay"
        );
    }

    #[test]
    fn arrival_smoothness_rejects_a_non_finite_value() {
        use super::AuthoredValue;

        let mut plan = super::PartialCanonicalPlan::cli_only();
        apply_profiling_field(
            &mut plan,
            "--arrival-smoothness",
            super::PhaseField::Smoothness(AuthoredValue::Explicit(f64::NAN)),
        );
        assert_eq!(
            super::check_argument_domain_stack_rules(&plan)
                .unwrap_err()
                .to_string(),
            "--arrival-smoothness / --vllm-burstiness (arrival_smoothness) requires a finite number"
        );
    }

    #[test]
    fn fixed_schedule_rejects_arrival_smoothness_with_the_plain_tail() {
        use super::AuthoredValue;

        let mut plan = super::PartialCanonicalPlan::cli_only();
        apply_profiling_field(
            &mut plan,
            "--fixed-schedule",
            super::PhaseField::FixedSchedule(AuthoredValue::Explicit(true)),
        );
        apply_profiling_field(
            &mut plan,
            "--arrival-smoothness",
            super::PhaseField::Smoothness(AuthoredValue::Explicit(2.0)),
        );
        assert_eq!(
            super::check_fixed_schedule(&plan).unwrap_err().to_string(),
            "--arrival-smoothness cannot be combined with --fixed-schedule: fixed replay uses authored timestamps, not arrival smoothness. Remove --arrival-smoothness to replay the trace, or remove --fixed-schedule and pass --no-fixed-schedule to keep your selected timing mode and ignore trace timestamps."
        );
    }

    #[test]
    fn trajectory_window_rejects_min_above_max_with_flag_spellings() {
        let mut plan = super::PartialCanonicalPlan::cli_only();
        plan.apply_flag(
            "--trajectory-start-min-ratio",
            super::CanonicalOverlay::Benchmark(
                aiperf_workloads::resolve::options::canonical_options::benchmark::BenchmarkOp::TrajectoryStartMinRatio(0.8),
            ),
        );
        plan.apply_flag(
            "--trajectory-start-max-ratio",
            super::CanonicalOverlay::Benchmark(
                aiperf_workloads::resolve::options::canonical_options::benchmark::BenchmarkOp::TrajectoryStartMaxRatio(0.2),
            ),
        );
        assert_eq!(
            super::check_timing_and_arrival(&plan)
                .unwrap_err()
                .to_string(),
            "--trajectory-start-min-ratio (0.8) must be <= --trajectory-start-max-ratio (0.2)"
        );
    }

    #[test]
    fn think_time_and_ignore_trace_delays_are_mutually_exclusive() {
        use super::AuthoredValue;

        let mut plan = super::PartialCanonicalPlan::cli_only();
        apply_dataset_field(
            &mut plan,
            "--use-think-time-only",
            aiperf_workloads::resolve::options::canonical_options::dataset::DatasetField::UseThinkTimeOnly(
                AuthoredValue::Explicit(true),
            ),
        );
        apply_dataset_field(
            &mut plan,
            "--ignore-trace-delays",
            aiperf_workloads::resolve::options::canonical_options::dataset::DatasetField::IgnoreTraceDelays(
                AuthoredValue::Explicit(true),
            ),
        );
        assert_eq!(
            super::check_dataset_source(&plan).unwrap_err().to_string(),
            "--use-think-time-only and --ignore-trace-delays are mutually exclusive"
        );
    }

    #[test]
    fn list_positive_rejects_a_zero_prefill_concurrency() {
        use super::AuthoredValue;

        let mut plan = super::PartialCanonicalPlan::cli_only();
        apply_profiling_field(
            &mut plan,
            "--prefill-concurrency",
            super::PhaseField::PrefillConcurrency(AuthoredValue::Explicit(0)),
        );
        assert_eq!(
            super::check_list_positive(&plan).unwrap_err().to_string(),
            "--prefill-concurrency must contain positive values"
        );
    }

    #[test]
    fn list_positive_names_the_offending_request_rate() {
        use super::AuthoredValue;

        let mut plan = super::PartialCanonicalPlan::cli_only();
        apply_profiling_field(
            &mut plan,
            "--request-rate",
            super::PhaseField::Rate(AuthoredValue::Explicit(0.0)),
        );
        assert_eq!(
            super::check_list_positive(&plan).unwrap_err().to_string(),
            "--request-rate must be positive; got 0"
        );
    }

    /// Push one authored benchmark operation, as the generated CLI layer does.
    #[cfg(test)]
    fn apply_benchmark_op(
        plan: &mut super::PartialCanonicalPlan,
        flag: &'static str,
        op: aiperf_workloads::resolve::options::canonical_options::benchmark::BenchmarkOp,
    ) {
        plan.apply_flag(flag, super::CanonicalOverlay::Benchmark(op));
    }

    const FINITE_MESSAGE: &str = "native profile numeric values requires a finite number";

    #[test]
    fn numeric_finite_rejects_a_non_finite_dataset_value() {
        use super::AuthoredValue;

        let mut plan = super::PartialCanonicalPlan::cli_only();
        apply_dataset_field(
            &mut plan,
            "--synthetic-input-tokens-mean",
            aiperf_workloads::resolve::options::canonical_options::dataset::DatasetField::SyntheticInputTokensMean(
                AuthoredValue::Explicit(f64::INFINITY),
            ),
        );
        assert_eq!(
            super::check_numeric_finite(&plan).unwrap_err().to_string(),
            FINITE_MESSAGE
        );
    }

    #[test]
    fn numeric_finite_rejects_a_non_finite_warmup_rate() {
        use super::AuthoredValue;

        let mut plan = super::PartialCanonicalPlan::cli_only();
        apply_warmup_field(
            &mut plan,
            "--warmup-request-rate",
            super::PhaseField::Rate(AuthoredValue::Explicit(f64::NAN)),
        );
        assert_eq!(
            super::check_numeric_finite(&plan).unwrap_err().to_string(),
            FINITE_MESSAGE
        );
    }

    #[test]
    fn numeric_finite_rejects_a_non_finite_ramp_seconds() {
        use super::AuthoredValue;

        let mut plan = super::PartialCanonicalPlan::cli_only();
        apply_profiling_field(
            &mut plan,
            "--request-rate-ramp-duration",
            super::PhaseField::RateRamp(AuthoredValue::Explicit(
                aiperf_workloads::resolve::options::canonical_options::phase::ConfigRamp::Number(
                    f64::INFINITY,
                ),
            )),
        );
        assert_eq!(
            super::check_numeric_finite(&plan).unwrap_err().to_string(),
            FINITE_MESSAGE
        );
    }

    #[test]
    fn numeric_finite_rejects_a_non_finite_trajectory_bound() {
        let mut plan = super::PartialCanonicalPlan::cli_only();
        apply_benchmark_op(
            &mut plan,
            "--trajectory-start-min-ratio",
            aiperf_workloads::resolve::options::canonical_options::benchmark::BenchmarkOp::TrajectoryStartMinRatio(
                f64::NAN,
            ),
        );
        assert_eq!(
            super::check_numeric_finite(&plan).unwrap_err().to_string(),
            FINITE_MESSAGE
        );
    }

    #[test]
    fn numeric_finite_reads_the_dry_run_fold() {
        use super::AuthoredValue;

        let mut plan = super::PartialCanonicalPlan::cli_only();
        plan.apply_flag(
            "--dry-run",
            super::CanonicalOverlay::Transport(AuthoredValue::Explicit(
                aiperf_core::config::model::transport::Transport::DryRun(Box::new(
                    aiperf_core::config::model::transport::DryRunConfig {
                        ttft_ms: Some(f64::INFINITY),
                        ..Default::default()
                    },
                )),
            )),
        );
        assert_eq!(
            super::check_numeric_finite(&plan).unwrap_err().to_string(),
            FINITE_MESSAGE
        );
    }

    #[test]
    fn numeric_finite_reads_the_hook_sections() {
        let mut plan = super::PartialCanonicalPlan::cli_only();
        plan.apply_flag(
            "--reset-kv-cache-timeout-seconds",
            super::CanonicalOverlay::Endpoint(super::EndpointOverlay::ResetKvCache(Some(
                aiperf_core::config::model::endpoint::ResetKvCacheConfig {
                    timeout_seconds: Some(f64::NAN),
                    ..Default::default()
                },
            ))),
        );
        assert_eq!(
            super::check_numeric_finite(&plan).unwrap_err().to_string(),
            FINITE_MESSAGE
        );
    }

    #[test]
    fn numeric_finite_lets_a_higher_layer_override_a_non_finite_lower_layer() {
        use super::AuthoredValue;

        // The fragment sweep sees only the post-rewrite top layer: a YAML-layer
        // non-finite value superseded by a CLI-authored finite one is not a
        // rejection.
        let mut plan = super::PartialCanonicalPlan::cli_only();
        plan.apply(
            super::OpSource::key("dataset.synthetic.inputTokens.mean"),
            super::CanonicalOverlay::DatasetField(aiperf_workloads::resolve::options::canonical_plan::SelectedDatasetField {
                selector: aiperf_workloads::resolve::options::canonical_plan::DatasetSelector::Only,
                field: aiperf_workloads::resolve::options::canonical_options::dataset::DatasetField::SyntheticInputTokensMean(
                    AuthoredValue::Explicit(f64::INFINITY),
                ),
                spelling: "dataset.synthetic.inputTokens.mean",
            }),
        );
        apply_dataset_field(
            &mut plan,
            "--synthetic-input-tokens-mean",
            aiperf_workloads::resolve::options::canonical_options::dataset::DatasetField::SyntheticInputTokensMean(
                AuthoredValue::Explicit(512.0),
            ),
        );
        super::check_numeric_finite(&plan).expect("the CLI layer supersedes");
    }

    #[test]
    fn numeric_finite_ignores_derived_operations() {
        use super::AuthoredValue;

        let mut plan = super::PartialCanonicalPlan::cli_only();
        plan.apply(
            super::OpSource::derived(
                aiperf_core::config::authoring::source::Layer::StaticCoordinate,
                "test",
            ),
            super::CanonicalOverlay::DatasetField(aiperf_workloads::resolve::options::canonical_plan::SelectedDatasetField {
                selector: aiperf_workloads::resolve::options::canonical_plan::DatasetSelector::Only,
                field: aiperf_workloads::resolve::options::canonical_options::dataset::DatasetField::OutputTokensMean(
                    AuthoredValue::Explicit(f64::INFINITY),
                ),
                spelling: "test",
            }),
        );
        super::check_numeric_finite(&plan).expect("derived operations invent no authored value");
    }

    #[test]
    fn numeric_finite_accepts_finite_values_across_shapes() {
        use super::AuthoredValue;

        let mut plan = super::PartialCanonicalPlan::cli_only();
        apply_dataset_field(
            &mut plan,
            "--synthetic-input-tokens-mean",
            aiperf_workloads::resolve::options::canonical_options::dataset::DatasetField::SyntheticInputTokensMean(
                AuthoredValue::Explicit(512.0),
            ),
        );
        apply_profiling_field(
            &mut plan,
            "--request-rate",
            super::PhaseField::Rate(AuthoredValue::Explicit(10.0)),
        );
        apply_warmup_field(
            &mut plan,
            "--warmup-duration",
            super::PhaseField::Duration(AuthoredValue::Explicit(
                aiperf_workloads::resolve::options::canonical_options::phase::ConfigDuration::Seconds(30.0),
            )),
        );
        apply_benchmark_op(
            &mut plan,
            "--trajectory-start-min-ratio",
            aiperf_workloads::resolve::options::canonical_options::benchmark::BenchmarkOp::TrajectoryStartMinRatio(
                0.25,
            ),
        );
        plan.apply_flag(
            "--request-timeout-seconds",
            super::CanonicalOverlay::Endpoint(super::EndpointOverlay::Field(
                super::EndpointOp::TimeoutSeconds(AuthoredValue::Explicit(60.0)),
            )),
        );
        super::check_numeric_finite(&plan).expect("finite values pass");
    }

    #[test]
    fn rate_and_duration_finite_rejects_a_non_finite_rate() {
        use super::AuthoredValue;

        let mut plan = super::PartialCanonicalPlan::cli_only();
        apply_profiling_field(
            &mut plan,
            "--request-rate",
            super::PhaseField::Rate(AuthoredValue::Explicit(f64::INFINITY)),
        );
        assert_eq!(
            super::check_numeric_finite(&plan).unwrap_err().to_string(),
            FINITE_MESSAGE
        );
    }

    #[test]
    fn rate_and_duration_finite_rejects_a_non_finite_duration() {
        use super::AuthoredValue;

        let mut plan = super::PartialCanonicalPlan::cli_only();
        apply_profiling_field(
            &mut plan,
            "--benchmark-duration",
            super::PhaseField::Duration(AuthoredValue::Explicit(
                aiperf_workloads::resolve::options::canonical_options::phase::ConfigDuration::Seconds(
                    f64::INFINITY,
                ),
            )),
        );
        assert_eq!(
            super::check_numeric_finite(&plan).unwrap_err().to_string(),
            FINITE_MESSAGE
        );
    }

    /// Rule ids are unique across every list.
    #[test]
    fn rule_ids_are_unique() {
        let mut seen = std::collections::BTreeSet::new();
        for (id, _) in all_rules() {
            assert!(seen.insert(id), "duplicate rule id {id}");
        }
    }

    /// Every rule concern names a declared option's CLI spelling.
    #[test]
    fn every_rule_concern_is_a_declared_option() {
        let inventory =
            aiperf_workloads::resolve::options::canonical_options::canonical_option_inventory();
        let declared = |long: &str| {
            inventory.iter().any(|descriptor| {
                descriptor
                    .cli
                    .iter()
                    .chain(descriptor.cli_more.iter())
                    .any(|cli| cli.long == long)
            })
        };
        for (id, concerns) in all_rules() {
            for concern in concerns {
                assert!(
                    declared(concern),
                    "rule {id} concerns undeclared --{concern}"
                );
            }
        }
    }
}
