// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Declared sweep axes.
//!
//! A sweep axis is a sweepable `OptionPath`. One table row per axis states
//! every spelling the sweep mechanisms accept (the artifact label path, the
//! bare search spelling, and the `--variant` keys), its value grammar, and
//! the typed operation each mechanism binds: static coordinates (magic lists,
//! variants, recipes) and adaptive suggestions. Every static mechanism
//! resolves its spelling through this table; none matches option paths by
//! hand. Adaptive search is the one surface whose path grammar is open: the
//! oracle accepts any dotted `BenchmarkConfig` path, so a path outside this
//! table lowers generically through `CanonicalOverlay::DynamicPath` instead
//! of binding a typed axis operation.

use aiperf_core::config::model::dataset::Distribution;
use aiperf_core::config::model::phase::{PhaseKind, PhaseRole, PhaseSessions};
use anyhow::{Context, Result, ensure};
use serde_json::Value;

use crate::resolve::options::canonical_plan::{
    CanonicalOverlay, DatasetOverlay, DatasetSelector, PhaseOverlay, PhaseSelector,
    SelectedDatasetOverlay, SelectedPhaseOverlay,
};

/// One multi-value CLI phase flag of the config-sweep generator: authored
/// with more than one value beside a Config v2 `sweep`, it is lifted into the
/// sweep's parameters at its profiling-phase path instead of competing as its
/// own static coordinate.
pub struct CliListAxis {
    /// The document sweep path the values bind (`phases.profiling.<field>`).
    pub path: &'static str,
    /// How many values the flag authored.
    pub len: fn(&crate::resolve::options::canonical_options::phase::CanonicalPhaseArgs) -> usize,
    /// Take the authored values out of the CLI fragment, as the sweep
    /// parameter's JSON list.
    pub take: fn(
        &mut crate::resolve::options::canonical_options::phase::CanonicalPhaseArgs,
    ) -> Option<Value>,
}

macro_rules! cli_list_axis {
    ($field:ident, $path:literal) => {
        CliListAxis {
            path: $path,
            len: |args| args.$field.as_ref().map_or(0, Vec::len),
            take: |args| args.$field.take().map(|values| Value::from(values)),
        }
    };
}

/// The config-sweep generator's multi-value CLI phase flags, in lift order.
pub static CLI_LIST_AXES: &[CliListAxis] = &[
    cli_list_axis!(concurrency, "phases.profiling.concurrency"),
    cli_list_axis!(benchmark_duration, "phases.profiling.duration"),
    cli_list_axis!(prefill_concurrency, "phases.profiling.prefill_concurrency"),
    cli_list_axis!(request_rate, "phases.profiling.rate"),
    cli_list_axis!(request_count, "phases.profiling.requests"),
    cli_list_axis!(num_conversations, "phases.profiling.sessions"),
    cli_list_axis!(num_users, "phases.profiling.users"),
];

/// One multi-value CLI **dataset** flag of the config-sweep generator: the
/// oracle's `_CLI_DATASET_MAGIC_LIST_PATHS` table. Authored with
/// more than one value beside a Config v2 `sweep`, it is lifted into the
/// sweep's parameters at its dataset path instead of competing as its own
/// static coordinate (pinned ai-dynamo/aiperf @ a56e9873).
pub struct CliDatasetListAxis {
    /// The document sweep path the values bind (`datasets.main.<field>`).
    pub path: &'static str,
    /// How many values the flag authored.
    pub len:
        fn(&crate::resolve::options::canonical_options::dataset::CanonicalDatasetArgs) -> usize,
    /// Take the authored values out of the CLI fragment, as the sweep
    /// parameter's JSON list.
    pub take: fn(
        &mut crate::resolve::options::canonical_options::dataset::CanonicalDatasetArgs,
    ) -> Option<Value>,
}

/// The oracle parses the mean-valued dataset magic lists with
/// `parse_int_or_int_list` and the stddev-valued ones with
/// `parse_float_or_float_list` (a56e9873), so a
/// mean sweep parameter is a JSON integer list and a stddev sweep parameter a
/// JSON float list. The distinction is observable: a coordinate's label and
/// artifact directory render the JSON scalar (`mean=128` vs `mean=128.0`).
macro_rules! cli_dataset_list_axis {
    ($field:ident, $path:literal, int) => {
        CliDatasetListAxis {
            path: $path,
            len: |args| args.$field.as_ref().map_or(0, Vec::len),
            take: |args| {
                args.$field.take().map(|values| {
                    Value::Array(
                        values
                            .into_iter()
                            // An integral spelling keeps the oracle's JSON
                            // integer identity; a non-integral one keeps its
                            // float identity rather than being truncated,
                            // matching the CLI-only path's binding.
                            .map(|value| {
                                if value.is_finite() && value >= 0.0 && value.fract() == 0.0 {
                                    Value::from(value as u64)
                                } else {
                                    Value::from(value)
                                }
                            })
                            .collect(),
                    )
                })
            },
        }
    };
    ($field:ident, $path:literal, real) => {
        CliDatasetListAxis {
            path: $path,
            len: |args| args.$field.as_ref().map_or(0, Vec::len),
            take: |args| args.$field.take().map(Value::from),
        }
    };
}

/// The config-sweep generator's multi-value CLI dataset flags, in the
/// oracle's table order.
pub static CLI_DATASET_LIST_AXES: &[CliDatasetListAxis] = &[
    cli_dataset_list_axis!(
        synthetic_input_tokens_mean,
        "datasets.main.prompts.isl.mean",
        int
    ),
    cli_dataset_list_axis!(
        synthetic_input_tokens_stddev,
        "datasets.main.prompts.isl.stddev",
        real
    ),
    cli_dataset_list_axis!(output_tokens_mean, "datasets.main.prompts.osl.mean", int),
    cli_dataset_list_axis!(
        output_tokens_stddev,
        "datasets.main.prompts.osl.stddev",
        real
    ),
    cli_dataset_list_axis!(session_turns_mean, "datasets.main.turns.mean", int),
];

/// One bound sweep value in its axis's grammar.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AxisValue {
    Count(u64),
    Real(f64),
}

impl AxisValue {
    /// The value as it appears in a coordinate label and cell directory
    /// name, an external artifact contract: the oracle formats the raw float
    /// into `{last_seg}_{value}`, so `5.0` lands as `rate_5.0`, never
    /// `rate_5`. Rust's f64
    /// Display drops a zero fraction; `float_str` renders CPython's
    /// `str(float)` exactly (pinned ai-dynamo/aiperf @ 62510dc2b).
    pub fn label_value(self) -> String {
        match self {
            Self::Count(value) => value.to_string(),
            Self::Real(value) => aiperf_core::cpython_compat::repr::float_str(value),
        }
    }

    pub fn as_json_value(self) -> Value {
        match self {
            Self::Count(value) => Value::from(value),
            Self::Real(value) => Value::from(value),
        }
    }

    pub fn count(self) -> u64 {
        match self {
            Self::Count(value) => value,
            Self::Real(value) => value as u64,
        }
    }

    pub fn real(self) -> f64 {
        match self {
            Self::Count(value) => value as f64,
            Self::Real(value) => value,
        }
    }
}

/// An axis's value grammar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AxisGrammar {
    /// A positive integer that fits `u32`.
    PositiveU32,
    /// A positive integer.
    PositiveU64,
    /// A positive finite number.
    PositiveReal,
    /// A non-negative finite number.
    NonNegativeReal,
}

impl AxisGrammar {
    /// Whether the axis takes integer values.
    pub fn is_integer(self) -> bool {
        matches!(self, Self::PositiveU32 | Self::PositiveU64)
    }

    /// Whether the axis requires values greater than zero.
    pub fn is_positive(self) -> bool {
        !matches!(self, Self::NonNegativeReal)
    }

    /// Parse one planner suggestion, refusing it with the planner's message
    /// for `noun`.
    fn planner_value(self, value: &Value, noun: &str) -> Result<AxisValue> {
        Ok(match self {
            Self::PositiveU32 => AxisValue::Count(
                u32::try_from(
                    value
                        .as_u64()
                        .filter(|value| *value > 0)
                        .with_context(|| format!("planner {noun} must be a positive integer"))?,
                )
                .with_context(|| format!("planner {noun} exceeds u32"))?
                .into(),
            ),
            Self::PositiveU64 => AxisValue::Count(
                value
                    .as_u64()
                    .filter(|value| *value > 0)
                    .with_context(|| format!("planner {noun} must be a positive integer"))?,
            ),
            Self::PositiveReal => AxisValue::Real(
                value
                    .as_f64()
                    .filter(|value| value.is_finite() && *value > 0.0)
                    .with_context(|| format!("planner {noun} must be positive and finite"))?,
            ),
            Self::NonNegativeReal => AxisValue::Real(
                value
                    .as_f64()
                    .filter(|value| value.is_finite() && *value >= 0.0)
                    .with_context(|| format!("planner {noun} must be nonnegative and finite"))?,
            ),
        })
    }

    /// Parse one `--variant` value, refusing it with `message`.
    fn variant_value(self, raw: &str, message: &'static str) -> Result<AxisValue> {
        let raw = raw.trim();
        Ok(match self {
            Self::PositiveU32 => AxisValue::Count(raw.parse::<u32>().context(message)?.into()),
            Self::PositiveU64 => AxisValue::Count(raw.parse::<u64>().context(message)?),
            Self::PositiveReal | Self::NonNegativeReal => {
                AxisValue::Real(raw.parse::<f64>().context(message)?)
            }
        })
    }
}

/// How an adaptive suggestion binds an axis.
#[derive(Clone, Copy, Debug)]
pub(crate) enum AdaptiveBinding {
    /// The axis's own field operation.
    Field,
    /// Validated here; `users` selects the profiling phase's kind and `rate`
    /// joins that kind or edits an existing rate-controlled phase in place.
    Kind,
}

/// One declared sweep axis.
#[derive(Debug)]
pub struct SweepAxis {
    /// The canonical `OptionPath`.
    pub(crate) path: &'static str,
    /// The spelling coordinate labels, variation values, cell directories,
    /// and adaptive dimensions carry (an artifact contract).
    pub(crate) label_path: &'static str,
    /// The bare adaptive-search spelling, when the axis has one.
    pub(crate) search_alias: Option<&'static str>,
    /// `--variant` keys (after `phases.profiling.` stripping and `-`→`_`)
    /// and the refusal message of a malformed value.
    pub(crate) variant_keys: &'static [&'static str],
    pub(crate) variant_message: &'static str,
    pub grammar: AxisGrammar,
    /// The planner's noun for this axis's value in refusals.
    pub(crate) planner_noun: &'static str,
    pub(crate) adaptive: AdaptiveBinding,
    /// The axis's typed field operation for one bound value.
    bind: fn(AxisValue) -> CanonicalOverlay,
}

impl SweepAxis {
    /// The typed field operation binding `value` to this axis.
    pub(crate) fn operation(&self, value: AxisValue) -> CanonicalOverlay {
        (self.bind)(value)
    }

    /// Whether the axis is the profiling concurrency (whose coordinate value
    /// is the cell's effective concurrency).
    pub(crate) fn is_concurrency(&self) -> bool {
        self.label_path == "phases.profiling.concurrency"
    }
}

fn profiling(overlay: PhaseOverlay) -> CanonicalOverlay {
    CanonicalOverlay::Phase(SelectedPhaseOverlay {
        selector: PhaseSelector::Role(PhaseRole::Profiling),
        overlay,
    })
}

fn dataset(overlay: DatasetOverlay) -> CanonicalOverlay {
    CanonicalOverlay::Dataset(SelectedDatasetOverlay {
        selector: DatasetSelector::Only,
        overlay,
    })
}

fn fixed_length(value: AxisValue) -> Distribution {
    Distribution {
        mean: Some(value.real()),
        stddev: Some(0.0),
        ..Distribution::default()
    }
}

/// Every declared sweep axis, in label-path order.
pub(crate) static SWEEP_AXES: &[SweepAxis] = &[
    SweepAxis {
        path: "benchmark.phases[@profiling].concurrency",
        label_path: "phases.profiling.concurrency",
        search_alias: Some("concurrency"),
        variant_keys: &["concurrency"],
        variant_message: "variant concurrency must be a positive integer",
        grammar: AxisGrammar::PositiveU32,
        planner_noun: "concurrency",
        adaptive: AdaptiveBinding::Field,
        bind: |value| profiling(PhaseOverlay::Concurrency(value.count() as u32)),
    },
    SweepAxis {
        path: "benchmark.phases[@profiling].duration",
        label_path: "phases.profiling.duration",
        search_alias: Some("duration"),
        variant_keys: &["benchmark_duration", "duration"],
        variant_message: "variant benchmark_duration must be a positive number",
        grammar: AxisGrammar::PositiveReal,
        planner_noun: "duration",
        adaptive: AdaptiveBinding::Field,
        bind: |value| profiling(PhaseOverlay::Duration(Some(value.real()))),
    },
    SweepAxis {
        path: "benchmark.phases[@profiling].grace_period",
        label_path: "phases.profiling.grace_period",
        search_alias: Some("grace_period"),
        variant_keys: &[],
        variant_message: "",
        grammar: AxisGrammar::NonNegativeReal,
        planner_noun: "grace period",
        adaptive: AdaptiveBinding::Field,
        bind: |value| profiling(PhaseOverlay::GracePeriod(Some(value.real()))),
    },
    SweepAxis {
        path: "benchmark.phases[@profiling].prefill_concurrency",
        label_path: "phases.profiling.prefill_concurrency",
        search_alias: Some("prefill_concurrency"),
        variant_keys: &["prefill_concurrency"],
        variant_message: "variant prefill_concurrency must be a positive integer",
        grammar: AxisGrammar::PositiveU32,
        planner_noun: "prefill concurrency",
        adaptive: AdaptiveBinding::Field,
        bind: |value| profiling(PhaseOverlay::PrefillConcurrency(Some(value.count() as u32))),
    },
    SweepAxis {
        path: "benchmark.phases[@profiling].rate",
        label_path: "phases.profiling.rate",
        search_alias: Some("rate"),
        variant_keys: &["request_rate", "rate"],
        variant_message: "variant request_rate must be a positive number",
        grammar: AxisGrammar::PositiveReal,
        planner_noun: "request rate",
        adaptive: AdaptiveBinding::Kind,
        bind: |value| profiling(PhaseOverlay::Rate(value.real())),
    },
    SweepAxis {
        path: "benchmark.phases[@profiling].requests",
        label_path: "phases.profiling.requests",
        search_alias: Some("requests"),
        variant_keys: &["request_count", "requests"],
        variant_message: "variant request_count must be a positive integer",
        grammar: AxisGrammar::PositiveU64,
        planner_noun: "request count",
        adaptive: AdaptiveBinding::Field,
        bind: |value| profiling(PhaseOverlay::Requests(Some(value.count()))),
    },
    SweepAxis {
        path: "benchmark.phases[@profiling].sessions",
        label_path: "phases.profiling.sessions",
        search_alias: Some("sessions"),
        variant_keys: &["num_conversations", "sessions"],
        variant_message: "variant num_conversations must be a positive integer",
        // The wire count is u64, but the variant grammar is u32: larger
        // spellings fail the variant parse.
        grammar: AxisGrammar::PositiveU32,
        planner_noun: "session count",
        adaptive: AdaptiveBinding::Field,
        bind: |value| {
            profiling(PhaseOverlay::Sessions(Some(PhaseSessions::Count(
                u64::from(value.count() as u32),
            ))))
        },
    },
    SweepAxis {
        path: "benchmark.phases[@profiling].smoothness",
        label_path: "phases.profiling.smoothness",
        search_alias: Some("smoothness"),
        variant_keys: &[],
        variant_message: "",
        grammar: AxisGrammar::PositiveReal,
        planner_noun: "arrival smoothness",
        adaptive: AdaptiveBinding::Field,
        bind: |value| profiling(PhaseOverlay::Smoothness(value.real())),
    },
    SweepAxis {
        path: "benchmark.phases[@profiling].users",
        label_path: "phases.profiling.users",
        search_alias: Some("users"),
        variant_keys: &["num_users", "users"],
        variant_message: "variant num_users must be a positive integer",
        grammar: AxisGrammar::PositiveU32,
        planner_noun: "user count",
        adaptive: AdaptiveBinding::Kind,
        bind: |value| profiling(PhaseOverlay::UserCount(value.count() as u32)),
    },
    SweepAxis {
        path: "benchmark.datasets[].prompts.isl.mean",
        label_path: "datasets.main.prompts.isl",
        search_alias: None,
        variant_keys: &[],
        variant_message: "",
        grammar: AxisGrammar::PositiveU32,
        planner_noun: "synthetic token length",
        adaptive: AdaptiveBinding::Field,
        bind: |value| dataset(DatasetOverlay::SyntheticInputLength(fixed_length(value))),
    },
    SweepAxis {
        path: "benchmark.datasets[].prompts.osl.mean",
        label_path: "datasets.main.prompts.osl",
        search_alias: None,
        variant_keys: &[],
        variant_message: "",
        grammar: AxisGrammar::PositiveU32,
        planner_noun: "synthetic token length",
        adaptive: AdaptiveBinding::Field,
        bind: |value| dataset(DatasetOverlay::OutputLength(Some(fixed_length(value)))),
    },
    // The five CLI dataset magic-list axes: the oracle's
    // `_CLI_DATASET_MAGIC_LIST_PATHS` table (a56e9873) promotes a
    // list-valued `--isl`/`--isl-stddev`/`--osl`/`--osl-stddev`/
    // `--conversation-turn-mean` onto exactly these dotted paths. Their label
    // paths carry the full dotted spelling because the oracle derives a
    // coordinate's directory name from the path's last segment
    // (`.../config/sweep/config.py`), so `--isl 128,512` produces
    // `mean_128`/`mean_512`. The recipe axes above keep the shorter
    // `datasets.main.prompts.isl`/`osl` spelling the oracle's search recipes
    // use (`plugin/plugins.yaml`), so the two do not collide.
    //
    // Each binds one field of the distribution: the oracle's promotion sets
    // only the listed path in `sweep.parameters`, so an authored
    // `--isl-stddev` must survive an `--isl` sweep (and vice versa). Binding
    // `fixed_length` here would force `stddev: 0.0` on every isl cell.
    SweepAxis {
        path: "benchmark.datasets[].prompts.isl.mean",
        label_path: "datasets.main.prompts.isl.mean",
        search_alias: None,
        variant_keys: &[],
        variant_message: "",
        grammar: AxisGrammar::PositiveU32,
        planner_noun: "synthetic input length",
        adaptive: AdaptiveBinding::Field,
        bind: |value| {
            dataset(DatasetOverlay::SyntheticInputLength(Distribution {
                mean: Some(value.real()),
                stddev: None,
                ..Distribution::default()
            }))
        },
    },
    SweepAxis {
        path: "benchmark.datasets[].prompts.isl.stddev",
        label_path: "datasets.main.prompts.isl.stddev",
        search_alias: None,
        variant_keys: &[],
        variant_message: "",
        grammar: AxisGrammar::NonNegativeReal,
        planner_noun: "synthetic input length stddev",
        adaptive: AdaptiveBinding::Field,
        bind: |value| {
            dataset(DatasetOverlay::SyntheticInputLength(Distribution {
                mean: None,
                stddev: Some(value.real()),
                ..Distribution::default()
            }))
        },
    },
    SweepAxis {
        path: "benchmark.datasets[].prompts.osl.mean",
        label_path: "datasets.main.prompts.osl.mean",
        search_alias: None,
        variant_keys: &[],
        variant_message: "",
        grammar: AxisGrammar::PositiveU32,
        planner_noun: "output length",
        adaptive: AdaptiveBinding::Field,
        bind: |value| {
            dataset(DatasetOverlay::OutputLength(Some(Distribution {
                mean: Some(value.real()),
                stddev: None,
                ..Distribution::default()
            })))
        },
    },
    SweepAxis {
        path: "benchmark.datasets[].prompts.osl.stddev",
        label_path: "datasets.main.prompts.osl.stddev",
        search_alias: None,
        variant_keys: &[],
        variant_message: "",
        grammar: AxisGrammar::NonNegativeReal,
        planner_noun: "output length stddev",
        adaptive: AdaptiveBinding::Field,
        bind: |value| {
            dataset(DatasetOverlay::OutputLength(Some(Distribution {
                mean: None,
                stddev: Some(value.real()),
                ..Distribution::default()
            })))
        },
    },
    SweepAxis {
        path: "benchmark.datasets[].turns.mean",
        label_path: "datasets.main.turns.mean",
        search_alias: None,
        variant_keys: &[],
        variant_message: "",
        grammar: AxisGrammar::PositiveU32,
        planner_noun: "conversation turn count",
        adaptive: AdaptiveBinding::Field,
        bind: |value| {
            dataset(DatasetOverlay::SyntheticTurns {
                mean: Some(value.real()),
                stddev: None,
            })
        },
    },
];

/// Bare adaptive-search spellings of phase knobs that are not declared
/// sweep axes: they normalize to their phase path, which the adaptive
/// lowering then writes generically (the oracle accepts any dotted
/// `BenchmarkConfig` path). They remain outside the axis table because no
/// static sweep mechanism or `--variant` key binds them.
const NON_AXIS_SEARCH_ALIASES: &[(&str, &str)] = &[
    ("concurrency_ramp", "phases.profiling.concurrency_ramp"),
    ("prefill_ramp", "phases.profiling.prefill_ramp"),
    ("rate_ramp", "phases.profiling.rate_ramp"),
    ("rate_series", "phases.profiling.rate_series"),
];

/// The axis a label path names.
pub fn axis(label_path: &str) -> Option<&'static SweepAxis> {
    SWEEP_AXES.iter().find(|axis| axis.label_path == label_path)
}

/// Resolve an adaptive-search spelling: a bare alias becomes its label path;
/// anything else passes through for the caller to validate.
pub fn normalize_search_path(path: &str) -> &str {
    SWEEP_AXES
        .iter()
        .find_map(|axis| (axis.search_alias == Some(path)).then_some(axis.label_path))
        .or_else(|| {
            NON_AXIS_SEARCH_ALIASES
                .iter()
                .find_map(|(alias, label)| (*alias == path).then_some(*label))
        })
        .unwrap_or(path)
}

/// The axis a `--variant` key names, with the parsed value.
pub fn variant_binding(
    key: &str,
    raw_value: &str,
) -> Option<Result<(&'static SweepAxis, AxisValue)>> {
    let axis = SWEEP_AXES
        .iter()
        .find(|axis| axis.variant_keys.contains(&key))?;
    Some(
        axis.grammar
            .variant_value(raw_value, axis.variant_message)
            .map(|value| (axis, value)),
    )
}

/// The typed operations one adaptive suggestion binds: each axis's field
/// operation, and the profiling phase's kind when `users` is sampled. A
/// rate-only suggestion edits the existing rate-controlled phase in place so
/// its arrival pattern, concurrency, smoothness, and users remain intact.
pub fn adaptive_operations(
    parameters: &std::collections::BTreeMap<String, Value>,
) -> Result<Vec<CanonicalOverlay>> {
    let mut operations = Vec::new();
    let sampled_rate = parameters
        .get("phases.profiling.rate")
        .and_then(Value::as_f64);
    let sampled_users = parameters
        .get("phases.profiling.users")
        .and_then(Value::as_u64)
        .and_then(|value| u32::try_from(value).ok());
    if let Some(users) = sampled_users {
        ensure!(users > 0, "planner users must be a positive u32");
        operations.push(profiling(PhaseOverlay::Kind(
            aiperf_core::config::authoring::value::AuthoredValue::Explicit(
                PhaseKind::UserCentric {
                    rate: sampled_rate.unwrap_or(1.0),
                    users,
                    concurrency: None,
                },
            ),
        )));
    } else if let Some(rate) = sampled_rate {
        ensure!(
            rate.is_finite() && rate > 0.0,
            "planner rate must be positive and finite"
        );
        operations.push(profiling(PhaseOverlay::AdaptiveRate(rate)));
    }
    for (path, value) in parameters {
        // The oracle's `SearchSpaceDimension.path` is any dotted
        // `BenchmarkConfig` path, lowered with `_set_nested_value` on the
        // dumped config (pinned ai-dynamo/aiperf @ 62510dc2b).
        // A declared axis binds a typed field operation (`users` also carries
        // the phase-kind switch); every other path is written generically and
        // re-validated by the typed decode.
        let Some(axis) = axis(path) else {
            operations.push(CanonicalOverlay::DynamicPath {
                path: path.clone(),
                value: value.clone(),
            });
            continue;
        };
        // A malformed profiling-concurrency suggestion fails with the
        // planner contract's positive-u32 refusal.
        let parsed = if axis.is_concurrency() {
            value
                .as_u64()
                .and_then(|value| u32::try_from(value).ok())
                .filter(|value| *value > 0)
                .map(|value| AxisValue::Count(value.into()))
                .context("planner concurrency must be a positive u32")?
        } else {
            axis.grammar.planner_value(value, axis.planner_noun)?
        };
        if matches!(axis.adaptive, AdaptiveBinding::Field) {
            operations.push(axis.operation(parsed));
        }
    }
    Ok(operations)
}

/// One declared axis bound to one value: a static coordinate's member.
#[derive(Clone, Copy, Debug)]
pub struct AxisBinding {
    pub axis: &'static SweepAxis,
    pub value: AxisValue,
}

impl AxisBinding {
    #[expect(
        clippy::panic,
        reason = "invariant: producers name axes by literal label path, checked by the axis-table tests"
    )]
    fn on(label_path: &str, value: AxisValue) -> Self {
        let axis = axis(label_path).unwrap_or_else(|| {
            // Producers name axes by literal label path; an unknown one is a
            // programming error caught by the axis-table tests.
            panic!("{label_path:?} is not a declared sweep axis")
        });
        Self { axis, value }
    }

    /// An integer value on the axis `label_path` names.
    pub fn count(label_path: &str, value: impl Into<u64>) -> Self {
        Self::on(label_path, AxisValue::Count(value.into()))
    }

    /// A real value on the axis `label_path` names.
    pub fn real(label_path: &str, value: f64) -> Self {
        Self::on(label_path, AxisValue::Real(value))
    }

    pub fn label_value(&self) -> String {
        self.value.label_value()
    }

    pub fn as_json_value(&self) -> Value {
        self.value.as_json_value()
    }

    /// The bound profiling concurrency, when this is that axis.
    pub fn concurrency(&self) -> Option<u32> {
        self.axis
            .is_concurrency()
            .then(|| self.value.count() as u32)
    }

    /// Push this binding's typed operation onto `plan`'s static-coordinate
    /// layer.
    pub fn apply(&self, plan: &mut crate::resolve::options::canonical_plan::PartialCanonicalPlan) {
        tracing::trace!(path = self.axis.path, value = ?self.value, "bind sweep axis");
        plan.apply_static_coordinate(self.axis.operation(self.value));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_axis_path_names_a_declared_option_path_shape() {
        for axis in SWEEP_AXES {
            assert!(axis.path.starts_with("benchmark."), "{}", axis.path);
            assert_eq!(
                super::axis(axis.label_path).map(|found| found.path),
                Some(axis.path)
            );
        }
        for alias in ["concurrency", "rate", "users", "grace_period"] {
            assert!(normalize_search_path(alias).starts_with("phases.profiling."));
        }
        assert_eq!(
            normalize_search_path("rate_series"),
            "phases.profiling.rate_series"
        );
        assert_eq!(
            normalize_search_path("datasets.main.prompts.isl"),
            "datasets.main.prompts.isl"
        );
    }

    #[test]
    fn adaptive_operations_lower_declared_axes_and_every_other_path_generically() {
        let parameters = std::collections::BTreeMap::from([
            (
                "phases.profiling.concurrency".to_owned(),
                serde_json::Value::from(8),
            ),
            (
                "phases.profiling.rate_ramp".to_owned(),
                serde_json::Value::from(0.5),
            ),
            (
                "phases.profiling.rate_ramp.duration".to_owned(),
                serde_json::Value::from(1.5),
            ),
        ]);
        let operations = adaptive_operations(&parameters).expect("both paths lower");
        assert!(
            matches!(
                operations.first(),
                Some(CanonicalOverlay::Phase(SelectedPhaseOverlay {
                    overlay: PhaseOverlay::Concurrency(8),
                    ..
                }))
            ),
            "{operations:?}"
        );
        assert!(
            matches!(
                operations.get(1),
                Some(CanonicalOverlay::DynamicPath { path, value })
                    if path == "phases.profiling.rate_ramp" && value == &serde_json::Value::from(0.5)
            ),
            "{operations:?}"
        );
        assert!(
            matches!(
                operations.get(2),
                Some(CanonicalOverlay::DynamicPath { path, value })
                    if path == "phases.profiling.rate_ramp.duration" && value == &serde_json::Value::from(1.5)
            ),
            "{operations:?}"
        );
    }

    #[test]
    fn adaptive_rate_only_edits_the_existing_phase_without_replacing_its_kind() {
        let parameters = std::collections::BTreeMap::from([(
            "phases.profiling.rate".to_owned(),
            serde_json::Value::from(2.5),
        )]);
        let operations = adaptive_operations(&parameters).expect("rate lowers");
        assert_eq!(operations.len(), 1, "{operations:?}");
        assert!(
            matches!(
                operations.first(),
                Some(CanonicalOverlay::Phase(SelectedPhaseOverlay {
                    overlay: PhaseOverlay::AdaptiveRate(rate),
                    ..
                })) if *rate == 2.5
            ),
            "{operations:?}"
        );
    }

    #[test]
    fn variant_sessions_keeps_the_u32_grammar() {
        // The wire count is u64, but the variant grammar is u32:
        // 5000000000 must fail the parse.
        let error = variant_binding("num_conversations", "5000000000")
            .expect("num_conversations is a variant key")
            .expect_err("u32-overflowing sessions refuse");
        assert!(
            error
                .to_string()
                .contains("variant num_conversations must be a positive integer"),
            "{error:#}"
        );
        let (axis, value) = variant_binding("num_conversations", "4000000000")
            .expect("num_conversations is a variant key")
            .expect("a u32 sessions value parses");
        assert_eq!(axis.label_path, "phases.profiling.sessions");
        assert_eq!(value, AxisValue::Count(4000000000));
    }

    #[test]
    fn dataset_magic_list_axes_bind_one_distribution_field_each() {
        // The oracle's five `_CLI_DATASET_MAGIC_LIST_PATHS` axes, and only
        // those, are declared with the fully dotted label path the oracle
        // renders a coordinate directory from.
        for label_path in [
            "datasets.main.prompts.isl.mean",
            "datasets.main.prompts.isl.stddev",
            "datasets.main.prompts.osl.mean",
            "datasets.main.prompts.osl.stddev",
            "datasets.main.turns.mean",
        ] {
            assert!(axis(label_path).is_some(), "{label_path} is not declared");
        }
        // Each binds one field of its distribution: an `--isl` sweep must not
        // force `stddev: 0.0` onto every cell, and an `--isl-stddev` sweep
        // must not invent a mean.
        let isl_mean = axis("datasets.main.prompts.isl.mean")
            .expect("isl mean axis")
            .operation(AxisValue::Count(128));
        assert!(
            matches!(
                &isl_mean,
                CanonicalOverlay::Dataset(SelectedDatasetOverlay {
                    overlay: DatasetOverlay::SyntheticInputLength(Distribution {
                        mean: Some(128.0),
                        stddev: None,
                        ..
                    }),
                    ..
                })
            ),
            "{isl_mean:?}"
        );
        let isl_stddev = axis("datasets.main.prompts.isl.stddev")
            .expect("isl stddev axis")
            .operation(AxisValue::Real(50.0));
        assert!(
            matches!(
                &isl_stddev,
                CanonicalOverlay::Dataset(SelectedDatasetOverlay {
                    overlay: DatasetOverlay::SyntheticInputLength(Distribution {
                        mean: None,
                        stddev: Some(50.0),
                        ..
                    }),
                    ..
                })
            ),
            "{isl_stddev:?}"
        );
        let turns_mean = axis("datasets.main.turns.mean")
            .expect("turns mean axis")
            .operation(AxisValue::Count(3));
        assert!(
            matches!(
                &turns_mean,
                CanonicalOverlay::Dataset(SelectedDatasetOverlay {
                    overlay: DatasetOverlay::SyntheticTurns {
                        mean: Some(3.0),
                        stddev: None,
                    },
                    ..
                })
            ),
            "{turns_mean:?}"
        );
    }

    #[test]
    fn label_values_render_the_oracle_float_spelling() {
        assert_eq!(
            AxisBinding::real("phases.profiling.rate", 5.0).label_value(),
            "5.0"
        );
        assert_eq!(
            AxisBinding::real("phases.profiling.rate", 5.5).label_value(),
            "5.5"
        );
        assert_eq!(
            AxisBinding::real("phases.profiling.duration", 0.0).label_value(),
            "0.0"
        );
        assert_eq!(
            AxisBinding::count("phases.profiling.concurrency", 5u32).label_value(),
            "5"
        );
    }
}
