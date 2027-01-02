// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Accuracy canonical option declarations.
//!
//! One `canonical_options!` block declares every mechanical surface of each
//! `benchmark.accuracy` option — the private Clap field, the closed Config-v2
//! decoder field, the generated `AccuracyOp` field operation, the
//! descriptor inventory entry, and the common-harness descriptor test cases.
//! The `decode_surface;` header additionally registers the generated YAML
//! fragment into the Config-v2 decode-surface registry, so the
//! option-surface parity gate's decode-tree walk sees the canonical keys.
//! Every accepted `benchmark.accuracy` key is now a declared canonical
//! option, including the one-or-many `tasks` spelling (a `deserialize_with`
//! scalar-or-list decode with per-entry CSV split and trim) and the
//! `enableCot` affirm/negation flag pair; the regular side of the two-stage
//! `ConfigAccuracyCapture` decode is empty and kept only for the `split_into`
//! parity-gate registration and the regular-first decode order.
//!
//! The accuracy overlay carries plain payloads, not `AuthoredValue<T>`, so
//! this owner registers `yaml_apply_authored: false` and
//! `cli_overlay_authored: false` in the macro's owner table. Defaults,
//! validation bodies, and materialization stay as the handwritten named
//! functions below.

use aiperf_core::canonical_options;
use aiperf_core::model::metrics::GraderEngine;
use serde::Deserialize;

canonical_options! {
    owner = accuracy;
    options_root = crate::resolve::options;
    decode_surface = crate::resolve::options::option_surface;
    generated_cases(module = crate::resolve::options::generated_cases, feature = "test-util");

    /// Accuracy benchmark id (contract `Accuracy.benchmark`). Required on
    /// both surfaces: the resolved model field is a plain `String`, and the
    /// hand-written finalizer turns omission into the same "must not be
    /// empty" failure the authored-empty case takes.
    #[option(
        cli(
            long = "accuracy-benchmark",
            help = "Accuracy benchmark to run (for example `mmlu`)",
            heading = "Advanced",
            validate = validate_accuracy_benchmark_cli
        ),
        yaml(canonical = "benchmark"),
        absence = required,
        validate = validate_accuracy_benchmark,
        auto = forbidden,
        samples(
            cli_valid = ["mmlu"],
            cli_invalid = ["auto", ""],
            yaml_valid = ["mmlu"],
            yaml_invalid = ["auto", "''"],
        ),
    )]
    benchmark: String;

    /// Grader id (contract `Accuracy.grader`).
    #[option(
        cli(
            long = "accuracy-grader",
            help = "Grader id for the accuracy benchmark",
            heading = "Advanced",
            validate = validate_accuracy_grader_cli
        ),
        yaml(canonical = "grader"),
        absence = default(default_accuracy_grader),
        validate = validate_accuracy_grader,
        auto = forbidden,
        samples(
            cli_valid = ["exact-match"],
            cli_invalid = ["auto"],
            yaml_valid = ["exact-match"],
            yaml_invalid = ["auto"],
        ),
    )]
    grader: Option<String>;

    /// Grading engine (contract `Accuracy.graderEngine`). The closed set is
    /// `python`, which runs Python AIPerf's vendored graders in the grade/v1
    /// process pool and is comparable with Python AIPerf for the recorded
    /// identity, and `native`, whose outputs carry the "not comparable with
    /// Python AIPerf" disclosure label. There is no `auto` spelling and no
    /// automatic fallback between engines. Declared `Option` (null
    /// default): absence selects the per-grader default — native where the
    /// Rust grader is proven equivalent to Python AIPerf's or the python
    /// engine cannot serve it (`code_execution`, extension graders),
    /// otherwise `python`.
    #[option(
        cli(
            long = "accuracy-grader-engine",
            help = "Accuracy grading engine: python (comparable with Python AIPerf) or native (not comparable with Python AIPerf); omitted selects per grader, native where the Rust grader is proven equivalent to Python AIPerf's or the python engine cannot serve it (code_execution, extension graders), otherwise python",
            heading = "Advanced"
        ),
        yaml(canonical = "graderEngine"),
        absence = default(default_accuracy_grader_engine),
        validate = accept_any_authored_value,
        auto = forbidden,
        enum_values = parse_grader_engine,
        samples(
            cli_valid = ["python", "native"],
            cli_invalid = ["auto", "not_an_engine"],
            yaml_valid = ["native"],
            yaml_invalid = ["auto", "not_an_engine"],
        ),
    )]
    grader_engine: Option<GraderEngine>;

    /// Few-shot example count (contract `Accuracy.nShots`). Both authoring
    /// surfaces enforce the oracle's inclusive 0-to-32 bound.
    #[option(
        cli(long = "accuracy-n-shots", help = "Few-shot examples prepended to each problem", heading = "Advanced", validate = validate_accuracy_n_shots_cli),
        yaml(canonical = "nShots"),
        absence = default(default_accuracy_n_shots),
        validate = validate_accuracy_n_shots,
        auto = forbidden,
        samples(
            cli_valid = ["0", "2", "32"],
            cli_invalid = ["bogus", "-1", "33", "100"],
            yaml_valid = ["0", "2", "32"],
            yaml_invalid = ["-1", "33", "100"],
        ),
    )]
    n_shots: Option<i64>;

    /// System prompt override (contract `Accuracy.systemPrompt`).
    #[option(
        cli(
            long = "accuracy-system-prompt",
            help = "System prompt prepended to every accuracy request",
            heading = "Advanced",
            validate = validate_accuracy_system_prompt_cli
        ),
        yaml(canonical = "systemPrompt"),
        absence = default(default_accuracy_system_prompt),
        validate = validate_accuracy_system_prompt,
        auto = forbidden,
        samples(
            cli_valid = ["grade strictly"],
            cli_invalid = ["auto"],
            yaml_valid = ["grade strictly"],
            yaml_invalid = ["auto"],
        ),
    )]
    system_prompt: Option<String>;

    /// Verbose grader output (contract `Accuracy.verbose`). The CLI flag is
    /// a valueless switch.
    #[option(
        cli(
            long = "accuracy-verbose",
            help = "Log every accuracy grading decision; the grader's reason and extracted answer stay in the per-record artifacts",
            heading = "Advanced",
            shape = "switch"
        ),
        yaml(canonical = "verbose"),
        absence = default(default_accuracy_verbose),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["true", "false"],
            yaml_invalid = ["bogus"],
        ),
    )]
    verbose: bool;

    /// Selected task ids (contract `Accuracy.tasks`). The CLI surface splits
    /// each occurrence on a comma delimiter; the YAML surface decodes through
    /// a `deserialize_with` one-or-many scalar-or-list function reproducing
    /// the hand-written per-entry CSV split and trim. Declared `Option` (null
    /// default): absence and an explicit `null` both select "every task".
    #[option(
        cli(
            long = "accuracy-tasks",
            help = "Accuracy task ids to run (comma-separated or repeated)",
            heading = "Advanced",
            value_delimiter = ',',
            validate = validate_accuracy_tasks_cli
        ),
        yaml(canonical = "tasks", deserialize_with = decode_accuracy_tasks),
        absence = default(default_accuracy_tasks),
        validate = validate_accuracy_tasks,
        auto = forbidden,
        samples(
            cli_valid = ["algebra"],
            cli_invalid = ["auto"],
            yaml_valid = ["[\"algebra\", \"anatomy\"]"],
            yaml_invalid = ["[\"auto\"]"],
        ),
    )]
    tasks: Option<Vec<String>>;

    /// Chain-of-thought toggle (contract `Accuracy.enableCot`). The CLI affirm
    /// flag is `--accuracy-enable-cot` with the `--accuracy-no-enable-cot`
    /// negation; the migration moves the hand-written ensure conflict onto the
    /// generated clap `conflicts_with` pair (deviation: the rejection message
    /// changes from the hand ensure text to clap's conflict text). Declared
    /// `Option` (null default).
    #[option(
        cli(
            long = "accuracy-enable-cot",
            help = "Enable chain-of-thought reasoning for the accuracy grader",
            heading = "Advanced",
            shape = "switch",
            negation = "accuracy-no-enable-cot"
        ),
        yaml(canonical = "enableCot"),
        absence = default(default_accuracy_enable_cot),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["true", "false"],
            yaml_invalid = ["bogus"],
        ),
    )]
    enable_cot: Option<bool>;
}

/// Whether `key` is an accepted Config-v2 spelling (canonical or alias) of
/// one of the accuracy owner's canonical option declarations.
///
/// Drives the two-stage decode split at the `benchmark.accuracy` boundary
/// (`ConfigAccuracyCapture::decode` in `crate::resolve::options::profile`): keyed off the
/// descriptor inventory, so it can never drift from the generated fragment's
/// serde surface.
pub fn is_canonical_yaml_key(key: &str) -> bool {
    ACCURACY_CANONICAL_OPTIONS.iter().any(|descriptor| {
        descriptor
            .yaml
            .is_some_and(|yaml| yaml.canonical == key || yaml.aliases.contains(&key))
    })
}

/// Accepted Config-v2 spellings of this owner's canonical options, for the
/// `benchmark.accuracy` unknown-key display hint (see
/// [`super::canonical_yaml_spellings_of`]).
pub fn canonical_yaml_spellings() -> Vec<&'static str> {
    super::canonical_yaml_spellings_of(ACCURACY_CANONICAL_OPTIONS)
}

/// Canonical default owner for the accuracy grader id: none. Referenced only
/// by the generated omission tests; the descriptor stores the policy name and
/// the generated apply assigns only on `Some`, so the merge owns omission.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_accuracy_grader() -> Option<String> {
    None
}

/// Canonical default owner for the accuracy grader engine: none. Omission
/// leaves the choice to the native evaluator's per-grader default (native
/// where the Rust grader is proven equivalent to the oracle or the python
/// engine cannot serve it, otherwise `python`).
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_accuracy_grader_engine() -> Option<GraderEngine> {
    None
}

/// Canonical default owner for the few-shot count: none. Referenced only by
/// the generated omission tests.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_accuracy_n_shots() -> Option<i64> {
    None
}

/// Canonical default owner for the accuracy system prompt: none. Referenced
/// only by the generated omission tests.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_accuracy_system_prompt() -> Option<String> {
    None
}

/// Canonical default owner for verbose grader output: quiet. Referenced only
/// by the generated omission tests.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_accuracy_verbose() -> bool {
    false
}

/// Canonical default owner for the selected task ids: none (every task).
/// Referenced only by the generated omission tests.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_accuracy_tasks() -> Option<Vec<String>> {
    None
}

/// Canonical default owner for the chain-of-thought toggle: none. Referenced
/// only by the generated omission tests.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_accuracy_enable_cot() -> Option<bool> {
    None
}

/// One authored `tasks` entry set: a scalar string or a flow list of strings.
/// Local to the generated fragment's `deserialize_with`; the hand-written
/// decoder's private `OneOrMany` in `crate::resolve::options::profile` is not reachable from
/// this module, and the greenfield port does not widen its visibility for one
/// decode helper.
#[derive(serde::Deserialize)]
#[serde(untagged)]
enum OneOrManyTasks {
    One(String),
    Many(Vec<String>),
}

/// `deserialize_with` for the `tasks` fragment field: reproduce the
/// hand-written one-or-many scalar-or-list decode with a per-entry CSV split
/// and trim. A present scalar or list decodes to `Some(Some(tasks))` with
/// each entry split on commas; a present `null` decodes to `None` (the
/// `Option`-declared leaf's null-as-omission); an absent key never reaches
/// this function (`serde(default)` fills `None`).
fn decode_accuracy_tasks<'de, D>(deserializer: D) -> Result<Option<Option<Vec<String>>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let authored = Option::<OneOrManyTasks>::deserialize(deserializer)?;
    Ok(authored.map(|one_or_many| {
        let entries = match one_or_many {
            OneOrManyTasks::One(value) => vec![value],
            OneOrManyTasks::Many(values) => values,
        };
        Some(
            entries
                .into_iter()
                .flat_map(|task| {
                    task.split(',')
                        .map(str::trim)
                        .map(str::to_owned)
                        .collect::<Vec<_>>()
                })
                .collect(),
        )
    }))
}

/// Shared `auto` rejection for the accuracy owner's free-form strings: the
/// accuracy grammar has no automatic detection, so the literal is reserved
/// rather than silently flowing through as a benchmark, grader, or prompt.
fn reject_auto_spelling(value: Option<&str>, key: &str) -> anyhow::Result<()> {
    anyhow::ensure!(
        value != Some("auto"),
        "{key} does not support automatic detection"
    );
    Ok(())
}

/// Canonical validator for the accuracy benchmark id: non-empty with no
/// surrounding whitespace trimming to nothing, matching the hand-written
/// `ConfigAccuracyCapture::into_accuracy` presence check verbatim.
fn validate_accuracy_benchmark(value: &str) -> anyhow::Result<()> {
    anyhow::ensure!(
        !value.trim().is_empty(),
        "benchmark.accuracy.benchmark must not be empty"
    );
    reject_auto_spelling(Some(value), "benchmark.accuracy.benchmark")
}

/// CLI-side validator for the accuracy benchmark id: the same rules, naming
/// the flag.
fn validate_accuracy_benchmark_cli(value: &str) -> anyhow::Result<()> {
    anyhow::ensure!(
        !value.trim().is_empty(),
        "--accuracy-benchmark must not be empty"
    );
    reject_auto_spelling(Some(value), "--accuracy-benchmark")
}

/// Canonical validator for the accuracy grader id.
fn validate_accuracy_grader(value: &Option<String>) -> anyhow::Result<()> {
    reject_auto_spelling(value.as_deref(), "benchmark.accuracy.grader")
}

/// Value parser for the accuracy grader engine on both surfaces: the closed
/// `python` / `native` set. `auto` and every other spelling is
/// rejected by the enum's own `FromStr` (consistent with
/// `reject_auto_spelling`).
fn parse_grader_engine(value: &str) -> anyhow::Result<GraderEngine> {
    value.parse::<GraderEngine>().map_err(anyhow::Error::from)
}

/// CLI-side validator for the accuracy grader id, naming the flag.
fn validate_accuracy_grader_cli(value: &Option<String>) -> anyhow::Result<()> {
    reject_auto_spelling(value.as_deref(), "--accuracy-grader")
}

/// Canonical validator for the few-shot count: the range rule the
/// hand-written `ConfigAccuracy::into_accuracy` ensured, verbatim.
fn validate_accuracy_n_shots(value: &Option<i64>) -> anyhow::Result<()> {
    if let Some(shots) = value {
        anyhow::ensure!(
            (0..=32).contains(shots),
            "benchmark.accuracy.nShots must be between 0 and 32"
        );
    }
    Ok(())
}

/// CLI-side few-shot validator, naming the flag at the authoring boundary.
fn validate_accuracy_n_shots_cli(value: &Option<i64>) -> anyhow::Result<()> {
    if let Some(shots) = value {
        anyhow::ensure!(
            (0..=32).contains(shots),
            "--accuracy-n-shots must be between 0 and 32"
        );
    }
    Ok(())
}

/// Canonical validator for the accuracy system prompt.
fn validate_accuracy_system_prompt(value: &Option<String>) -> anyhow::Result<()> {
    reject_auto_spelling(value.as_deref(), "benchmark.accuracy.systemPrompt")
}

/// CLI-side validator for the accuracy system prompt, naming the flag.
fn validate_accuracy_system_prompt_cli(value: &Option<String>) -> anyhow::Result<()> {
    reject_auto_spelling(value.as_deref(), "--accuracy-system-prompt")
}

/// Canonical validator for the selected task ids: the literal `auto` is
/// reserved per entry, matching the owner's free-form auto-forbidden pattern
/// at the canonical key.
fn validate_accuracy_tasks(value: &Option<Vec<String>>) -> anyhow::Result<()> {
    if let Some(tasks) = value {
        anyhow::ensure!(
            !tasks.iter().any(|task| task == "auto"),
            "benchmark.accuracy.tasks does not support automatic detection"
        );
    }
    Ok(())
}

/// CLI-side validator for the selected task ids, naming the flag. The CLI
/// fragment field collects occurrences into a `Vec`, so the validator
/// receives the collected entries directly.
fn validate_accuracy_tasks_cli(value: &[String]) -> anyhow::Result<()> {
    anyhow::ensure!(
        !value.iter().any(|task| task == "auto"),
        "--accuracy-tasks does not support automatic detection"
    );
    Ok(())
}

fn accept_any_authored_value<T>(_: &T) -> anyhow::Result<()> {
    Ok(())
}

impl AccuracyOp {
    /// The `AccuracyConfig` field this operation writes, for the
    /// orphaned-accuracy-field refusal. `Benchmark` is the enabling field, not
    /// a dependent one, so it maps to `None`.
    pub fn orphan_field_name(&self) -> Option<&'static str> {
        match self {
            Self::Benchmark(_) => None,
            Self::Grader(_) => Some("grader"),
            Self::GraderEngine(_) => Some("grader_engine"),
            Self::NShots(_) => Some("n_shots"),
            Self::SystemPrompt(_) => Some("system_prompt"),
            Self::Verbose(_) => Some("verbose"),
            Self::Tasks(_) => Some("tasks"),
            Self::EnableCot(_) => Some("enable_cot"),
        }
    }
}

/// Config-v2 accuracy keys whose explicit `null` still counts as authored for
/// the orphan predicate, as `(yaml key, field name)` pairs. The oracle counts
/// a nullable boolean by raw presence (`{"enable_cot","verbose"} &
/// model_fields_set`), but an `enableCot:
/// null` decodes to `None` and emits no field operation, so the document
/// surface takes that presence from the captured raw section map. `verbose`
/// is absent here on purpose: it is a plain non-nullable bool in the oracle
/// too, so its `null` fails decoding as a type error before the predicate
/// runs — only `enableCot` can reach the predicate as authored-null.
pub const NULL_AUTHORED_ACCURACY_KEYS: &[(&str, &str)] = &[("enableCot", "enable_cot")];

/// Canonical names of the linked accuracy benchmark descriptors, in sorted
/// order (empty in a build without the live engine). The oracle's message
/// lists its own registry's spellings; every one of those spellings is also
/// accepted natively through aliases, while the native list carries the
/// native canonical names.
pub fn available_accuracy_benchmarks() -> Vec<String> {
    use aiperf_core::registry::descriptor::{PLUGIN_DESCRIPTORS, PluginFamily};

    let mut names = PLUGIN_DESCRIPTORS
        .iter()
        .filter(|descriptor| descriptor.family == PluginFamily::Accuracy)
        .map(|descriptor| descriptor.name.to_owned())
        .collect::<Vec<_>>();
    names.sort_unstable();
    names
}

/// The orphaned-accuracy-field refusal, shared by the CLI-argument gate and
/// the Config-v2 section finalizer (both in `crate::resolve::options::profile`).
///
/// Oracle parity (pinned ai-dynamo/aiperf @ 62510dc2b): `AccuracyConfig._require_benchmark_when_accuracy_fields_set`
/// hard-errors when accuracy fields are authored while `benchmark` is unset,
/// because the oracle's accuracy pipeline keys `enabled` off
/// `benchmark is not None` and would otherwise silently ignore them. The
/// message names the authored flags (sorted by field name, flag-spelled) and
/// the available benchmarks. The sentence matches the oracle's template
/// exactly, modulo benchmark identifiers: the native list spells the
/// registry's canonical kebab names while the oracle lists its own
/// underscore spellings, which native keeps accepting as aliases. The native
/// typed model instead requires
/// `benchmark` inside the section, so the orphan state exists only at the
/// authoring surfaces, never on the wire. `grader_engine` is a native-only
/// field with no oracle counterpart; it joins the same refusal so
/// `--accuracy-grader-engine` alone is never silently dropped.
pub fn orphaned_accuracy_fields_message(
    field_names: &mut [&'static str],
    available: &[String],
) -> String {
    field_names.sort_unstable();
    let flags = field_names
        .iter()
        .map(|name| format!("--accuracy-{}", name.replace('_', "-")))
        .collect::<Vec<_>>()
        .join(", ");
    let available = if available.is_empty() {
        "(none)".to_owned()
    } else {
        available.join(", ")
    };
    format!(
        "Accuracy options {flags} were set but --accuracy-benchmark is not. \
         Accuracy mode requires --accuracy-benchmark to select a benchmark; \
         otherwise these flags are silently ignored. Available benchmarks: {available}."
    )
}
