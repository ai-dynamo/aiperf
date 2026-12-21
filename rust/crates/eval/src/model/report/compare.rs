// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The `aiperf.eval.compare/1` paired endpoint-profile comparison: tolerance
//! verdict, flips, seeded statistics from [`crate::model::report::statistics`], power table
//! and `repetitions_needed`.
//!
//! Pure and deterministic like [`crate::model::report::run_report`]: display ids only, the
//! reader pre-sorts rows by raw task id and pre-joins the arms, and every
//! seeded draw consumes the pinned streams. The process exit-code mapping (`within` 0, `outside` 3,
//! `inconclusive` 4) lives at the CLI boundary.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

use crate::model::report::run_report::{CAVEATS, FidelityPosture, fidelity_caveat_pair};
use crate::model::report::statistics::{
    PairedInterval, PairedTaskRows, TaskDelta, UniformU64Source, cr1_interval, mcnemar_exact_p,
    power_repetitions, sign_flip_permutation_p, variance_decomposition, wild_cluster_bootstrap_ci,
};
use crate::model::report::vocabulary::task_noun;

/// The comparison document's schema tag.
pub const COMPARE_SCHEMA: &str = "aiperf.eval.compare/1";

/// d0: the documented default tolerance, 0.03 absolute pass rate (the
/// reporter recorded no tolerance).
pub const DEFAULT_TOLERANCE: f64 = 0.03;

/// The asymmetric-coverage share above which no verdict but `inconclusive`
/// is honest: tasks excluded or unscored in exactly one arm, over the union
/// of compared and asymmetric tasks.
pub const ASYMMETRIC_SHARE_MAX: f64 = 0.10;

/// Where the effective tolerance came from. A one-comparison `--tolerance`
/// override uses `cli` and is never presented as d0.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToleranceSource {
    /// The reporter recorded the tolerance.
    Reporter,
    /// The documented default (0.03).
    Default,
    /// A `--tolerance` override for this comparison.
    Cli,
}

/// The comparison verdict.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// The primary interval lies inside ±tolerance.
    Within,
    /// The primary interval lies wholly outside ±tolerance.
    Outside,
    /// Neither: the evidence cannot resolve the tolerance.
    Inconclusive,
}

/// One joined task (input): its display id, repository cluster and per-arm
/// per-repetition pass outcomes (scored repetitions only).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PairedTask {
    /// The display id (a public id, or the private id's keyed hash under
    /// DIR_A's key).
    pub task: String,
    /// The repository cluster label.
    pub repo: String,
    /// The per-arm repetition outcomes.
    pub rows: PairedTaskRows,
}

/// A task covered asymmetrically: excluded, unscored, infrastructure-failed
/// or harness-faulted in exactly one arm (or absent from one arm's plan).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AsymmetricTask {
    /// The display id.
    pub task: String,
    /// The arm A coverage label (`scored`, `excluded:<reason>`,
    /// `unscored:<reason>`, `infrastructure_failed:<cause>`,
    /// `harness_fault:<code>` or `not_present`).
    pub arm_a: String,
    /// The arm B coverage label.
    pub arm_b: String,
}

/// The comparability note the document carries.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComparabilityNote {
    /// `same_run` (one directory) or `matched`; `waived` when every
    /// differing field was waived by `--allow-diff`.
    pub status: String,
    /// The fields `--allow-diff` waived, in the order passed.
    pub waived_fields: Vec<String>,
}

/// A task neither compared nor asymmetric: both arms share one non-scored
/// coverage label, so the task carried no measurable evidence either way.
/// The degenerate `within` rule reads these: only
/// `unscored` symmetric coverage is valid-but-unscorable evidence.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SymmetricTask {
    /// The display id.
    pub task: String,
    /// The shared coverage label (`unscored:<reason>`, `excluded:<reason>`,
    /// `ineligible`, `infrastructure_failed:<cause>` or
    /// `harness_fault:<code>`).
    pub label: String,
}

/// The reader's comparison input.
pub struct CompareInput {
    /// Arm A's endpoint profile id (a user-chosen shareable label).
    pub profile_a: String,
    /// Arm B's endpoint profile id.
    pub profile_b: String,
    /// The joined tasks, scored in both arms, in the reader's raw-id order.
    pub tasks: Vec<PairedTask>,
    /// The asymmetrically covered tasks, in the same order.
    pub asymmetric: Vec<AsymmetricTask>,
    /// The tasks sharing one non-scored coverage label in both arms, in the
    /// same order.
    pub symmetric_non_evidence: Vec<SymmetricTask>,
    /// The comparability outcome the reader computed.
    pub comparability: ComparabilityNote,
    /// Each arm's recorded verification posture (the fidelity caveat derives
    /// from them; a run predating the recorded fields carries `None`s).
    pub fidelity_a: FidelityPosture,
    /// Arm B's recorded verification posture.
    pub fidelity_b: FidelityPosture,
}

/// The comparison's knobs.
pub struct CompareOptions {
    /// A `--tolerance D` override (records `tolerance_source: cli`).
    pub tolerance: Option<f64>,
    /// d0: the bound default or the reporter's recorded tolerance.
    pub d0: f64,
    /// d0's source (`reporter` or `default`).
    pub d0_source: ToleranceSource,
    /// The permutation stream (seeded with
    /// [`crate::model::report::statistics::PERMUTATION_SEED`]).
    pub permutation_source: Box<dyn UniformU64Source>,
    /// The bootstrap stream (seeded with
    /// [`crate::model::report::statistics::BOOTSTRAP_SEED`]).
    pub bootstrap_source: Box<dyn UniformU64Source>,
}

/// One per-task flip between the arms on the per-task pass fraction at the
/// 0.5 threshold.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Flip {
    /// The display id.
    pub task: String,
    /// `pass_to_fail` or `fail_to_pass`.
    pub direction: String,
    /// Arm A's pass fraction.
    pub pass_fraction_a: f64,
    /// Arm B's pass fraction.
    pub pass_fraction_b: f64,
}

/// The significance test the comparison ran.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TestResult {
    /// `mcnemar_exact` (every task at one repetition per arm) or
    /// `sign_flip_permutation`; absent when no tasks were compared.
    pub method: Option<String>,
    /// The p-value, when a test ran.
    pub p_value: Option<f64>,
}

/// An interval as rendered in the document.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IntervalRow {
    /// The lower bound.
    pub low: f64,
    /// The upper bound.
    pub high: f64,
    /// The half-width.
    pub half_width: f64,
}

impl From<&PairedInterval> for IntervalRow {
    fn from(interval: &PairedInterval) -> Self {
        Self {
            low: interval.low,
            high: interval.high,
            half_width: interval.half_width(),
        }
    }
}

/// The power table: repetitions per task and arm needed for 80% power.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PowerTable {
    /// Repetitions for 80% power at 1 pass-rate point (`None`: unreachable
    /// at this task count).
    pub at_1pp: Option<u32>,
    /// At 2 points.
    pub at_2pp: Option<u32>,
    /// At 3 points.
    pub at_3pp: Option<u32>,
}

/// The whole comparison document.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompareDocument {
    /// Always [`COMPARE_SCHEMA`].
    pub schema: String,
    /// Arm A's endpoint profile id.
    pub profile_a: String,
    /// Arm B's endpoint profile id.
    pub profile_b: String,
    /// The comparability note.
    pub comparability: ComparabilityNote,
    /// The tasks scored in both arms.
    pub tasks_compared: usize,
    /// The paired difference estimate (arm B minus arm A).
    pub delta: f64,
    /// The verdict against the effective tolerance.
    pub verdict: Verdict,
    /// The effective tolerance.
    pub tolerance: f64,
    /// Its source.
    pub tolerance_source: ToleranceSource,
    /// d0, the bound default/reporter tolerance (printed beside a `cli`
    /// tolerance, never replaced by it).
    pub d0: f64,
    /// d0's source.
    pub d0_source: ToleranceSource,
    /// The resolution (the primary interval's half-width); 0 for a
    /// degenerate interval, `None` when no interval exists.
    pub resolution: Option<f64>,
    /// The primary interval (the seeded wild-cluster bootstrap by
    /// repository), when computable.
    pub primary_interval: Option<IntervalRow>,
    /// The CR1 cluster-robust interval, when computable.
    pub cr1_interval: Option<IntervalRow>,
    /// The significance test.
    pub test: TestResult,
    /// The power table.
    pub power: Option<PowerTable>,
    /// The additional repetitions per task and arm needed for 80% power at
    /// the effective tolerance (`None`: unreachable at this task count, or
    /// fewer than two tasks were compared).
    pub repetitions_needed: Option<u32>,
    /// The per-task flips.
    pub flips: Vec<Flip>,
    /// The asymmetrically covered tasks.
    pub asymmetric_tasks: Vec<AsymmetricTask>,
    /// The tasks sharing one non-scored coverage label in both arms.
    pub symmetric_non_evidence: Vec<SymmetricTask>,
    /// Why the verdict is `inconclusive`, when it is.
    pub inconclusive_reason: Option<String>,
    /// The pinned caveats.
    pub caveats: Vec<String>,
}

impl CompareDocument {
    /// The verdict's process exit code (fixed: 0 within,
    /// 3 outside, 4 inconclusive; 1 and 2 stay error and usage).
    pub fn exit_code(&self) -> i32 {
        match self.verdict {
            Verdict::Within => 0,
            Verdict::Outside => 3,
            Verdict::Inconclusive => 4,
        }
    }
}

/// Runs the comparison.
#[must_use]
pub fn compare(input: CompareInput, options: CompareOptions) -> CompareDocument {
    let (tolerance, tolerance_source) = match options.tolerance {
        Some(tolerance) => (tolerance, ToleranceSource::Cli),
        None => (options.d0, options.d0_source),
    };
    let rows: Vec<&PairedTaskRows> = input.tasks.iter().map(|task| &task.rows).collect();
    let deltas: Vec<TaskDelta<'_>> = input
        .tasks
        .iter()
        .map(|task| TaskDelta {
            delta: task.rows.delta(),
            cluster: task.repo.as_str(),
        })
        .collect();
    let delta = if deltas.is_empty() {
        0.0
    } else {
        deltas.iter().map(|task| task.delta).sum::<f64>() / deltas.len() as f64
    };

    // The significance test: exact McNemar when every compared task has one
    // repetition per arm, else the seeded sign-flip permutation.
    let at_k1 = !rows.is_empty()
        && rows
            .iter()
            .all(|row| row.passes_a.len() == 1 && row.passes_b.len() == 1);
    let test = if rows.is_empty() {
        TestResult {
            method: None,
            p_value: None,
        }
    } else if at_k1 {
        let mut pass_to_fail = 0u64;
        let mut fail_to_pass = 0u64;
        for row in &rows {
            match (row.passes_a[0], row.passes_b[0]) {
                (true, false) => pass_to_fail += 1,
                (false, true) => fail_to_pass += 1,
                _ => {}
            }
        }
        TestResult {
            method: Some("mcnemar_exact".to_owned()),
            p_value: Some(mcnemar_exact_p(pass_to_fail, fail_to_pass)),
        }
    } else {
        let plain: Vec<f64> = deltas.iter().map(|task| task.delta).collect();
        let mut source = options.permutation_source;
        TestResult {
            method: Some("sign_flip_permutation".to_owned()),
            p_value: Some(sign_flip_permutation_p(&plain, source.as_mut())),
        }
    };

    // The intervals: CR1 secondary, the seeded wild-cluster bootstrap
    // primary. A missing primary carries its cause out of the statistics
    // layer so the verdict printout names the actual degenerate condition.
    let cr1 = cr1_interval(&deltas).ok();
    let primary_result = {
        let mut source = options.bootstrap_source;
        wild_cluster_bootstrap_ci(&deltas, source.as_mut()).map(|interval| interval.interval)
    };
    let primary = primary_result.as_ref().ok();

    // Flips on the per-task pass fraction at the 0.5 threshold.
    let mut flips = Vec::new();
    for (task, row) in input.tasks.iter().zip(&rows) {
        let fraction_a = PairedTaskRows::pass_fraction(&row.passes_a);
        let fraction_b = PairedTaskRows::pass_fraction(&row.passes_b);
        let direction = if fraction_a >= 0.5 && fraction_b < 0.5 {
            Some("pass_to_fail")
        } else if fraction_a < 0.5 && fraction_b >= 0.5 {
            Some("fail_to_pass")
        } else {
            None
        };
        if let Some(direction) = direction {
            flips.push(Flip {
                task: task.task.clone(),
                direction: direction.to_owned(),
                pass_fraction_a: fraction_a,
                pass_fraction_b: fraction_b,
            });
        }
    }

    // The power table and repetitions_needed.
    let decomposition = variance_decomposition(rows.iter().copied());
    let power = decomposition.map(|decomposition| PowerTable {
        at_1pp: power_repetitions(
            rows.len(),
            decomposition.v_between,
            decomposition.v_within,
            0.01,
        ),
        at_2pp: power_repetitions(
            rows.len(),
            decomposition.v_between,
            decomposition.v_within,
            0.02,
        ),
        at_3pp: power_repetitions(
            rows.len(),
            decomposition.v_between,
            decomposition.v_within,
            0.03,
        ),
    });
    let repetitions_needed = decomposition.and_then(|decomposition| {
        power_repetitions(
            rows.len(),
            decomposition.v_between,
            decomposition.v_within,
            tolerance,
        )
        .map(|needed| needed.saturating_sub(decomposition.observed_repetitions))
    });

    // The verdict. The asymmetric share is over the union of compared and
    // asymmetric tasks.
    let asymmetric_share = if input.tasks.is_empty() && input.asymmetric.is_empty() {
        0.0
    } else {
        input.asymmetric.len() as f64 / (input.tasks.len() + input.asymmetric.len()) as f64
    };
    let (verdict, inconclusive_reason) = if input.tasks.is_empty() && input.asymmetric.is_empty() {
        // The degenerate rule (claim 3): nothing scored in either arm — with
        // symmetric coverage and a matched comparability key there is no
        // difference to detect. Any asymmetric coverage takes the share rule
        // below instead (with no paired tasks the share is 1.0). The rule
        // holds only when the emptiness reflects valid-but-unscorable
        // evidence: symmetric infrastructure failures, harness faults,
        // exclusions or ineligibility mean nothing measurable ran, and a
        // `within` there would let a release gate promote over a total
        // outage.
        let blocking: Vec<&SymmetricTask> = input
            .symmetric_non_evidence
            .iter()
            .filter(|task| !task.label.starts_with("unscored"))
            .collect();
        if blocking.is_empty() {
            (Verdict::Within, None)
        } else {
            let mut kinds: BTreeMap<&str, usize> = BTreeMap::new();
            for task in &blocking {
                let kind = task.label.split(':').next().unwrap_or(&task.label);
                *kinds.entry(kind).or_default() += 1;
            }
            let breakdown = kinds
                .iter()
                .map(|(kind, count)| format!("{count} {kind}"))
                .collect::<Vec<_>>()
                .join(", ");
            let count = blocking.len();
            (
                Verdict::Inconclusive,
                Some(format!(
                    "no task was scored in both arms and {count} {} {} symmetric non-evidence ({breakdown}): nothing measurable ran",
                    task_noun(count),
                    if count == 1 { "shares" } else { "share" },
                )),
            )
        }
    } else if asymmetric_share > ASYMMETRIC_SHARE_MAX {
        (
            Verdict::Inconclusive,
            Some(format!(
                "asymmetric coverage {asymmetric_share:.4} exceeds the declared share {ASYMMETRIC_SHARE_MAX}"
            )),
        )
    } else {
        match &primary_result {
            Err(cause) => (
                Verdict::Inconclusive,
                // The cause names the actual degenerate condition; the
                // message names the primary (bootstrap) interval
                // specifically, so it never denies a CR1 interval printed
                // beside it.
                Some(format!("no primary interval exists ({cause})")),
            ),
            Ok(interval) => {
                if interval.low >= -tolerance && interval.high <= tolerance {
                    (Verdict::Within, None)
                } else if interval.low > tolerance || interval.high < -tolerance {
                    (Verdict::Outside, None)
                } else {
                    (
                        Verdict::Inconclusive,
                        Some(format!(
                            "the primary interval [{:.4}, {:.4}] straddles ±{tolerance:.4}",
                            interval.low, interval.high
                        )),
                    )
                }
            }
        }
    };

    CompareDocument {
        schema: COMPARE_SCHEMA.to_owned(),
        profile_a: input.profile_a,
        profile_b: input.profile_b,
        comparability: input.comparability,
        tasks_compared: input.tasks.len(),
        delta,
        verdict,
        tolerance,
        tolerance_source,
        d0: options.d0,
        d0_source: options.d0_source,
        resolution: primary.map(|interval| interval.half_width()),
        primary_interval: primary.map(IntervalRow::from),
        cr1_interval: cr1.as_ref().map(IntervalRow::from),
        test,
        power,
        repetitions_needed,
        flips,
        asymmetric_tasks: input.asymmetric,
        symmetric_non_evidence: input.symmetric_non_evidence,
        inconclusive_reason,
        caveats: CAVEATS
            .iter()
            .map(|caveat| (*caveat).to_owned())
            .chain(std::iter::once(fidelity_caveat_pair(
                &input.fidelity_a,
                &input.fidelity_b,
            )))
            .collect(),
    }
}

/// Formats one signed pass-rate value for the text form (four decimals,
/// pinned).
fn fmt_delta(value: f64) -> String {
    format!("{value:+.4}")
}

/// The tolerance source's label.
fn source_label(source: ToleranceSource) -> &'static str {
    match source {
        ToleranceSource::Reporter => "reporter",
        ToleranceSource::Default => "default",
        ToleranceSource::Cli => "cli",
    }
}

/// Renders the comparison's text form (stdout default). Byte-deterministic
/// for a fixed document.
#[must_use]
pub fn render_text(document: &CompareDocument) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "eval compare: {} vs {} ({} {} compared)",
        document.profile_a,
        document.profile_b,
        document.tasks_compared,
        task_noun(document.tasks_compared)
    );
    let _ = writeln!(
        out,
        "verdict: {}",
        match document.verdict {
            Verdict::Within => "within",
            Verdict::Outside => "outside",
            Verdict::Inconclusive => "inconclusive",
        }
    );
    if let Some(reason) = &document.inconclusive_reason {
        let _ = writeln!(out, "inconclusive reason: {reason}");
    }
    let _ = writeln!(
        out,
        "delta: {} (arm B minus arm A)",
        fmt_delta(document.delta)
    );
    let _ = writeln!(
        out,
        "resolution: {}",
        document
            .resolution
            .map(|resolution| format!("±{resolution:.4}"))
            .unwrap_or_else(|| "unavailable".to_owned())
    );
    let _ = writeln!(
        out,
        "tolerance: {} (tolerance_source: {})",
        document.tolerance,
        source_label(document.tolerance_source)
    );
    let _ = writeln!(
        out,
        "d0: {} (d0_source: {})",
        document.d0,
        source_label(document.d0_source)
    );
    if let Some(primary) = &document.primary_interval {
        let _ = writeln!(
            out,
            "primary interval (wild-cluster bootstrap by repo): [{:.4}, {:.4}]",
            primary.low, primary.high
        );
    }
    if let Some(cr1) = &document.cr1_interval {
        let _ = writeln!(out, "CR1 interval: [{:.4}, {:.4}]", cr1.low, cr1.high);
    }
    if let (Some(method), Some(p)) = (&document.test.method, document.test.p_value) {
        let _ = writeln!(out, "test: {method} p = {p:.4}");
    }
    if let Some(power) = &document.power {
        let cell = |reps: Option<u32>| {
            reps.map(|reps| reps.to_string())
                .unwrap_or_else(|| "unreachable".to_owned())
        };
        let _ = writeln!(
            out,
            "power (repetitions for 80%): 1pp: {}, 2pp: {}, 3pp: {}",
            cell(power.at_1pp),
            cell(power.at_2pp),
            cell(power.at_3pp)
        );
    }
    if document.tasks_compared > 0 {
        let _ = writeln!(
            out,
            "repetitions_needed: {}",
            document
                .repetitions_needed
                .map(|needed| needed.to_string())
                .unwrap_or_else(|| "unreachable".to_owned())
        );
    }
    if !document.flips.is_empty() {
        let _ = writeln!(out, "flips:");
        for flip in &document.flips {
            let _ = writeln!(
                out,
                "- `{}`: {} ({:.4} → {:.4})",
                flip.task, flip.direction, flip.pass_fraction_a, flip.pass_fraction_b
            );
        }
    }
    if !document.asymmetric_tasks.is_empty() {
        let _ = writeln!(out, "asymmetric tasks:");
        for task in &document.asymmetric_tasks {
            let _ = writeln!(out, "- `{}`: A={} B={}", task.task, task.arm_a, task.arm_b);
        }
    }
    if !document.symmetric_non_evidence.is_empty() {
        let _ = writeln!(out, "symmetric non-evidence:");
        for task in &document.symmetric_non_evidence {
            let _ = writeln!(out, "- `{}`: {}", task.task, task.label);
        }
    }
    if !document.comparability.waived_fields.is_empty() {
        let _ = writeln!(
            out,
            "comparability: {} (waived: {})",
            document.comparability.status,
            document.comparability.waived_fields.join(", ")
        );
    }
    let _ = writeln!(out, "caveats:");
    for caveat in &document.caveats {
        let _ = writeln!(out, "- {caveat}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::report::statistics::test_support::{OraclePcg64, g1_rows};
    use crate::model::report::statistics::{BOOTSTRAP_SEED, PERMUTATION_SEED};

    fn options(tolerance: Option<f64>) -> CompareOptions {
        CompareOptions {
            tolerance,
            d0: DEFAULT_TOLERANCE,
            d0_source: ToleranceSource::Default,
            permutation_source: Box::new(OraclePcg64::from_seed_u64(PERMUTATION_SEED)),
            bootstrap_source: Box::new(OraclePcg64::from_seed_u64(BOOTSTRAP_SEED)),
        }
    }

    fn input(tasks: Vec<PairedTask>) -> CompareInput {
        CompareInput {
            profile_a: "bf16".to_owned(),
            profile_b: "fp8".to_owned(),
            tasks,
            asymmetric: Vec::new(),
            symmetric_non_evidence: Vec::new(),
            comparability: ComparabilityNote {
                status: "matched".to_owned(),
                waived_fields: Vec::new(),
            },
            fidelity_a: FidelityPosture::default(),
            fidelity_b: FidelityPosture::default(),
        }
    }

    fn task(name: &str, repo: &str, a: &[bool], b: &[bool]) -> PairedTask {
        PairedTask {
            task: name.to_owned(),
            repo: repo.to_owned(),
            rows: PairedTaskRows {
                passes_a: a.to_vec(),
                passes_b: b.to_vec(),
            },
        }
    }

    #[test]
    fn g1_compares_inconclusive_with_oracle_values() {
        // The claim-1 golden dataset G1 through the whole comparison.
        let tasks: Vec<PairedTask> = g1_rows()
            .into_iter()
            .enumerate()
            .map(|(index, (repo, rows))| task(&format!("task-{index}"), repo, &rows.0, &rows.1))
            .collect();
        let document = compare(input(tasks), options(None));
        assert_eq!(document.tasks_compared, 8);
        assert_eq!(document.delta, 0.125);
        assert_eq!(document.verdict, Verdict::Inconclusive);
        assert_eq!(document.tolerance, 0.03);
        assert_eq!(document.tolerance_source, ToleranceSource::Default);
        assert_eq!(document.d0, 0.03);
        assert_eq!(
            document.test.method.as_deref(),
            Some("sign_flip_permutation")
        );
        assert_eq!(document.test.p_value, Some(0.5733426657334266));
        let primary = document.primary_interval.expect("three clusters");
        assert_eq!(primary.low, -0.10261636700008148);
        assert_eq!(primary.high, 0.3526163670000815);
        let cr1 = document.cr1_interval.expect("three clusters");
        // Full-precision core t inversion; the independent df=2
        // closed-form oracle is documented in the CR1 statistics test.
        assert_eq!(cr1.low, -0.18308174723726994);
        assert_eq!(cr1.high, 0.43308174723726994);
        assert_eq!(
            document.resolution,
            Some((0.3526163670000815 + 0.10261636700008148) / 2.0)
        );
        // G1's flips: sympy__sympy-1 fail→pass, sympy__sympy-2 pass→fail.
        assert_eq!(document.flips.len(), 2);
        assert_eq!(document.flips[0].direction, "fail_to_pass");
        assert_eq!(document.flips[1].direction, "pass_to_fail");
        // Power: unreachable at N=8 for every pinned effect (oracle).
        assert_eq!(
            document.power,
            Some(PowerTable {
                at_1pp: None,
                at_2pp: None,
                at_3pp: None
            })
        );
        assert_eq!(document.repetitions_needed, None);
        assert_eq!(document.exit_code(), 4);
    }

    #[test]
    fn mcnemar_runs_at_k1() {
        // b=10 pass→fail, c=0 (hand-computed p = 2·2⁻¹⁰ = 0.001953125). All
        // deltas are −1 with zero variance, so both intervals collapse onto
        // −1 and the verdict is outside.
        let tasks: Vec<PairedTask> = (0..10)
            .map(|index| {
                task(
                    &format!("r{}-{}", if index < 5 { "a" } else { "b" }, index),
                    if index < 5 { "ra" } else { "rb" },
                    &[true],
                    &[false],
                )
            })
            .collect();
        let document = compare(input(tasks), options(None));
        assert_eq!(document.test.method.as_deref(), Some("mcnemar_exact"));
        assert_eq!(document.test.p_value, Some(0.001953125));
        assert_eq!(document.delta, -1.0);
        assert_eq!(document.resolution, Some(0.0));
        assert_eq!(document.verdict, Verdict::Outside);
        assert_eq!(document.exit_code(), 3);
    }

    #[test]
    fn mcnemar_p_value_matches_the_hand_computed_binomial() {
        // b=9 pass→fail, c=1 fail→pass: p = 22/1024 = 0.021484375 (the
        // verdict is inconclusive here: with G=2 clusters the t interval is
        // wider than the effect, which the cluster tests cover).
        let mut tasks = Vec::new();
        for index in 0..9 {
            tasks.push(task(
                &format!("ra-{index}"),
                if index < 5 { "ra" } else { "rb" },
                &[true],
                &[false],
            ));
        }
        tasks.push(task("rb-9", "rb", &[false], &[true]));
        let document = compare(input(tasks), options(None));
        assert_eq!(document.test.method.as_deref(), Some("mcnemar_exact"));
        assert_eq!(document.test.p_value, Some(0.021484375));
    }

    #[test]
    fn identical_arms_compare_within() {
        let tasks = vec![
            task("a", "ra", &[true, false], &[true, false]),
            task("b", "ra", &[false, true], &[false, true]),
            task("c", "rb", &[true, true], &[true, true]),
            task("d", "rb", &[false, false], &[false, false]),
        ];
        let document = compare(input(tasks), options(None));
        assert_eq!(document.delta, 0.0);
        // Zero variance collapses both intervals onto 0.
        assert_eq!(document.resolution, Some(0.0));
        assert_eq!(document.verdict, Verdict::Within);
        assert_eq!(document.exit_code(), 0);
        assert!(document.flips.is_empty());
    }

    #[test]
    fn empty_comparison_is_within_with_zero_tasks() {
        // Claim 3's rule: nothing scored in either arm, symmetric coverage.
        let document = compare(input(Vec::new()), options(None));
        assert_eq!(document.verdict, Verdict::Within);
        assert_eq!(document.tasks_compared, 0);
        assert_eq!(document.test.method, None);
        assert_eq!(document.resolution, None);
        assert_eq!(document.exit_code(), 0);
    }

    #[test]
    fn empty_comparison_with_asymmetric_coverage_is_inconclusive() {
        // Zero paired tasks with any
        // asymmetric coverage (share 1.0 > 0.10) never reads as within —
        // there is no paired evidence at all.
        let mut compare_input = input(Vec::new());
        compare_input.asymmetric = vec![AsymmetricTask {
            task: "alpha".to_owned(),
            arm_a: "scored".to_owned(),
            arm_b: "harness_fault:retire_accounting".to_owned(),
        }];
        let document = compare(compare_input, options(None));
        assert_eq!(document.verdict, Verdict::Inconclusive);
        assert_eq!(document.exit_code(), 4);
        assert!(
            document
                .inconclusive_reason
                .as_deref()
                .expect("a reason")
                .contains("asymmetric coverage")
        );
    }

    /// A task whose both arms share one non-scored coverage label.
    fn symmetric(task_name: &str, label: &str) -> SymmetricTask {
        SymmetricTask {
            task: task_name.to_owned(),
            label: label.to_owned(),
        }
    }

    #[test]
    fn symmetric_unscored_coverage_keeps_the_degenerate_within() {
        // The echo plumbing-check shape: valid but unscorable evidence in
        // both arms (no verifier input), symmetric coverage, matched key.
        let mut compare_input = input(Vec::new());
        compare_input.symmetric_non_evidence =
            vec![symmetric("instruction", "unscored:no_verifier_input")];
        let document = compare(compare_input, options(None));
        assert_eq!(document.verdict, Verdict::Within);
        assert_eq!(document.exit_code(), 0);
    }

    #[test]
    fn symmetric_total_failure_is_inconclusive() {
        // A run where nothing measurable ran in either arm
        // (never-run trials read as infrastructure_failed) must not exit 0.
        for label in [
            "infrastructure_failed:environment_open",
            "infrastructure_failed:container_lost",
            "harness_fault:retire_accounting",
            "excluded:no_verifier",
            "ineligible",
        ] {
            let mut compare_input = input(Vec::new());
            compare_input.symmetric_non_evidence = vec![
                symmetric("org__repo-1", label),
                symmetric("org__repo-2", label),
            ];
            let document = compare(compare_input, options(None));
            assert_eq!(
                document.verdict,
                Verdict::Inconclusive,
                "{label}: {:?}",
                render_text(&document)
            );
            assert_eq!(document.exit_code(), 4, "{label}");
            let reason = document.inconclusive_reason.as_deref().unwrap_or("");
            assert!(
                reason.contains("nothing measurable ran"),
                "{label}: {reason}"
            );
            let kind = label.split(':').next().unwrap();
            assert!(reason.contains(kind), "{label}: {reason}");
        }
    }

    /// A one-task comparison reads "1 task", never "1 tasks": both the
    /// stdout header and the degenerate-coverage reason agree with their
    /// count. A zero-task comparison keeps the plural ("0 tasks").
    #[test]
    fn single_task_counts_use_the_singular_noun() {
        let document = compare(
            input(vec![task("only", "r1", &[true], &[true])]),
            options(None),
        );
        assert_eq!(document.tasks_compared, 1);
        let text = render_text(&document);
        assert!(text.contains("(1 task compared)"), "{text}");
        assert!(!text.contains("1 tasks"), "{text}");

        let mut compare_input = input(Vec::new());
        compare_input.symmetric_non_evidence =
            vec![symmetric("other", "infrastructure_failed:container_lost")];
        let document = compare(compare_input, options(None));
        let reason = document.inconclusive_reason.as_deref().unwrap_or("");
        assert!(
            reason.contains("1 task shares symmetric non-evidence"),
            "{reason}"
        );
        assert!(!reason.contains("1 tasks"), "{reason}");

        let empty = render_text(&compare(input(Vec::new()), options(None)));
        assert!(empty.contains("(0 tasks compared)"), "{empty}");
    }

    /// Degenerate zero-width intervals on
    /// varying data must never produce a definitive verdict, and the
    /// printout must name the actual degenerate condition.
    fn assert_degenerate_inconclusive(name: &str, tasks: Vec<PairedTask>, cause: &str) {
        let document = compare(input(tasks), options(None));
        assert_eq!(
            document.verdict,
            Verdict::Inconclusive,
            "{name}: {:?}",
            render_text(&document)
        );
        assert_eq!(document.exit_code(), 4, "{name}");
        assert_eq!(document.primary_interval, None, "{name}");
        let reason = document.inconclusive_reason.as_deref().unwrap_or("");
        assert!(
            reason.contains(cause),
            "{name}: the reason must name the actual cause {cause:?}: {reason}"
        );
    }

    #[test]
    fn p1_balanced_flips_per_repo_have_no_interval() {
        // Every task flips, balanced inside each repo: CR1 V == 0 with
        // varying per-task deltas.
        assert_degenerate_inconclusive(
            "P1",
            vec![
                task("ra-0", "ra", &[true], &[false]),
                task("ra-1", "ra", &[false], &[true]),
                task("rb-0", "rb", &[true], &[false]),
                task("rb-1", "rb", &[false], &[true]),
            ],
            "degenerate cluster-robust variance",
        );
    }

    #[test]
    fn p2_one_flip_each_way_across_two_equal_clusters() {
        // The cluster residual sums are equal and opposite (se > 0), but
        // every surviving resample is all-same-sign with t* = 0.
        assert_degenerate_inconclusive(
            "P2",
            vec![
                task("ra-0", "ra", &[false], &[true]),
                task("ra-1", "ra", &[true], &[true]),
                task("rb-0", "rb", &[true], &[true]),
                task("rb-1", "rb", &[true], &[false]),
            ],
            "zero-width bootstrap percentile interval",
        );
    }

    #[test]
    fn p4_one_flip_total_across_two_equal_clusters() {
        // The kept resamples produce a zero-width bootstrap percentile
        // interval at [0.25, 0.25] with a nonzero standard error: a point
        // estimate must not read as a definitive verdict.
        assert_degenerate_inconclusive(
            "P4",
            vec![
                task("ra-0", "ra", &[false], &[true]),
                task("ra-1", "ra", &[true], &[true]),
                task("rb-0", "rb", &[true], &[true]),
                task("rb-1", "rb", &[true], &[true]),
            ],
            "zero-width bootstrap percentile interval",
        );
    }

    #[test]
    fn p7_sixteen_tasks_four_up_two_down() {
        // The kept resamples produce a zero-width bootstrap percentile
        // interval at [0.125, 0.125] with a nonzero standard error: a point
        // estimate must not read as a definitive verdict.
        assert_degenerate_inconclusive(
            "P7",
            vec![
                task("ra-0", "ra", &[false], &[true]),
                task("ra-1", "ra", &[false], &[true]),
                task("ra-2", "ra", &[false], &[true]),
                task("ra-3", "ra", &[true], &[false]),
                task("ra-4", "ra", &[true], &[true]),
                task("ra-5", "ra", &[true], &[true]),
                task("ra-6", "ra", &[false], &[false]),
                task("ra-7", "ra", &[false], &[false]),
                task("rb-0", "rb", &[false], &[true]),
                task("rb-1", "rb", &[true], &[false]),
                task("rb-2", "rb", &[true], &[true]),
                task("rb-3", "rb", &[true], &[true]),
                task("rb-4", "rb", &[false], &[false]),
                task("rb-5", "rb", &[false], &[false]),
                task("rb-6", "rb", &[true], &[true]),
                task("rb-7", "rb", &[false], &[false]),
            ],
            "zero-width bootstrap percentile interval",
        );
        // The secondary CR1 interval exists on this shape (its standard
        // error is nonzero), so the reason names the primary (bootstrap)
        // interval and never denies the printed CR1 line.
        let document = compare(
            input(vec![
                task("ra-0", "ra", &[false], &[true]),
                task("ra-1", "ra", &[false], &[true]),
                task("ra-2", "ra", &[false], &[true]),
                task("ra-3", "ra", &[true], &[false]),
                task("ra-4", "ra", &[true], &[true]),
                task("ra-5", "ra", &[true], &[true]),
                task("ra-6", "ra", &[false], &[false]),
                task("ra-7", "ra", &[false], &[false]),
                task("rb-0", "rb", &[false], &[true]),
                task("rb-1", "rb", &[true], &[false]),
                task("rb-2", "rb", &[true], &[true]),
                task("rb-3", "rb", &[true], &[true]),
                task("rb-4", "rb", &[false], &[false]),
                task("rb-5", "rb", &[false], &[false]),
                task("rb-6", "rb", &[true], &[true]),
                task("rb-7", "rb", &[false], &[false]),
            ]),
            options(None),
        );
        assert!(document.cr1_interval.is_some(), "P7 keeps its CR1 line");
        let reason = document.inconclusive_reason.as_deref().unwrap_or("");
        assert!(
            reason.starts_with("no primary interval exists ("),
            "P7: {reason}"
        );
    }

    #[test]
    fn p10_three_equal_clusters_four_down_one_up() {
        // Three clusters whose residual sums cancel: the degenerate
        // cluster-robust variance at [-0.25, -0.25] must not read as a
        // definitive verdict.
        assert_degenerate_inconclusive(
            "P10",
            vec![
                task("r0-0", "r0", &[true], &[false]),
                task("r0-1", "r0", &[true], &[true]),
                task("r0-2", "r0", &[true], &[true]),
                task("r0-3", "r0", &[true], &[true]),
                task("r1-0", "r1", &[true], &[true]),
                task("r1-1", "r1", &[true], &[true]),
                task("r1-2", "r1", &[true], &[true]),
                task("r1-3", "r1", &[true], &[false]),
                task("r2-0", "r2", &[true], &[true]),
                task("r2-1", "r2", &[true], &[false]),
                task("r2-2", "r2", &[true], &[false]),
                task("r2-3", "r2", &[false], &[true]),
            ],
            "degenerate cluster-robust variance",
        );
    }

    /// Cluster-balanced shapes
    /// whose mean delta is not a dyadic rational, so every cluster's
    /// residual sum cancels only in exact arithmetic and carries ~1e-17
    /// f64 noise, requiring a rounding-aware degeneracy guard.
    /// `cluster` builds one repository's rows: `ups` fail->pass flips,
    /// `downs` pass->fail flips, then `zeros` constant rows alternating
    /// pass/pass and fail/fail.
    fn float_cluster(repo: &str, ups: usize, downs: usize, zeros: usize) -> Vec<PairedTask> {
        let mut rows = Vec::new();
        for index in 0..ups {
            rows.push(task(&format!("{repo}-u{index}"), repo, &[false], &[true]));
        }
        for index in 0..downs {
            rows.push(task(&format!("{repo}-d{index}"), repo, &[true], &[false]));
        }
        for index in 0..zeros {
            let (a, b) = if index % 2 == 0 {
                (&[true][..], &[true][..])
            } else {
                (&[false][..], &[false][..])
            };
            rows.push(task(&format!("{repo}-z{index}"), repo, a, b));
        }
        rows
    }

    /// For this float shape, the degenerate cause is the near-zero
    /// cluster-robust variance (the residual sums cancel to float noise).
    fn assert_float_balanced_inconclusive(name: &str, clusters: Vec<Vec<PairedTask>>) {
        assert_degenerate_inconclusive(
            name,
            clusters.into_iter().flatten().collect(),
            "degenerate cluster-robust variance",
        );
    }

    #[test]
    fn e1_two_equal_five_task_clusters_float_balanced() {
        // Two equal five-task clusters, float-balanced: resolution ±0.0000
        // on a delta of 0.2 must not read as a definitive verdict.
        assert_float_balanced_inconclusive(
            "E1",
            vec![float_cluster("ra", 1, 0, 4), float_cluster("rb", 1, 0, 4)],
        );
    }

    #[test]
    fn e2_three_equal_three_task_clusters_float_balanced() {
        // Three equal three-task clusters, float-balanced: resolution
        // ±0.0000 on a delta of 1/3 must not read as a definitive verdict.
        assert_float_balanced_inconclusive(
            "E2",
            vec![
                float_cluster("ra", 1, 0, 2),
                float_cluster("rb", 1, 0, 2),
                float_cluster("rc", 1, 0, 2),
            ],
        );
    }

    #[test]
    fn e3_two_equal_fifty_task_clusters_float_balanced() {
        // Two equal fifty-task clusters, float-balanced (the release-gate
        // case): resolution ±0.0000 on a delta of 0.02 must not read as a
        // definitive verdict.
        assert_float_balanced_inconclusive(
            "E3",
            vec![float_cluster("ra", 1, 0, 49), float_cluster("rb", 1, 0, 49)],
        );
    }

    #[test]
    fn q2_unequal_clusters_float_balanced() {
        // Unequal clusters: 3+6 tasks, each repo's mean 1/3.
        assert_float_balanced_inconclusive(
            "Q2",
            vec![float_cluster("ra", 1, 0, 2), float_cluster("rb", 2, 0, 4)],
        );
    }

    #[test]
    fn q8_two_equal_clusters_mixed_flips_float_balanced() {
        // 6+6 tasks, each repo 2 up / 1 down (mean 1/6).
        assert_float_balanced_inconclusive(
            "Q8",
            vec![float_cluster("ra", 2, 1, 3), float_cluster("rb", 2, 1, 3)],
        );
    }

    #[test]
    fn q12_ten_equal_clusters_float_balanced() {
        // 10 repositories x 5 tasks, each repo 1 up (mean 0.2): the
        // degeneracy is not specific to two clusters.
        assert_float_balanced_inconclusive(
            "Q12",
            (0..10)
                .map(|g| float_cluster(&format!("r{g}"), 1, 0, 4))
                .collect(),
        );
    }

    /// SplitMix64 for the calibration sweep's own Bernoulli draws
    /// (independent of the pinned comparison streams, which `compare`
    /// seeds itself).
    struct SplitMix(u64);

    impl SplitMix {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn unit(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    #[test]
    fn calibration_smoke_no_zero_width_definitive_verdict_on_varying_deltas() {
        // Under the seeded A/A null (identical
        // per-task pass probability in both arms), no definitive verdict may
        // carry a zero-width primary interval while the per-task deltas
        // vary. Both shapes exercise rounding-aware degeneracy detection.
        for sizes in [[5usize, 5], [25, 25]] {
            let mut rng = SplitMix(0x005E_ED0F_F1A1);
            let mut varying_trials = 0usize;
            for _ in 0..200 {
                let mut tasks = Vec::new();
                let mut deltas = Vec::new();
                for (g, m) in sizes.iter().enumerate() {
                    let repo = format!("r{g}");
                    for i in 0..*m {
                        let p = rng.unit();
                        let a = &[rng.unit() < p][..];
                        let b = &[rng.unit() < p][..];
                        deltas.push(b[0] as i64 - a[0] as i64);
                        tasks.push(task(&format!("{repo}-{i}"), &repo, a, b));
                    }
                }
                if !deltas.iter().any(|d| *d != deltas[0]) {
                    continue;
                }
                varying_trials += 1;
                let document = compare(input(tasks), options(None));
                if document.verdict != Verdict::Inconclusive {
                    let resolution = document
                        .resolution
                        .expect("a definitive verdict carries a resolution");
                    assert!(
                        resolution > 1e-9,
                        "G=2 equal {sizes:?}: a definitive verdict at resolution \
                         {resolution} on varying deltas"
                    );
                }
            }
            assert!(
                varying_trials > 100,
                "the sweep must exercise varying deltas ({varying_trials})"
            );
        }
    }

    #[test]
    fn tolerance_override_records_cli_and_keeps_d0() {
        let tasks = vec![
            task("a", "ra", &[true], &[true]),
            task("b", "rb", &[true], &[true]),
        ];
        let document = compare(input(tasks), options(Some(0.5)));
        assert_eq!(document.tolerance, 0.5);
        assert_eq!(document.tolerance_source, ToleranceSource::Cli);
        assert_eq!(document.d0, 0.03);
        assert_eq!(document.d0_source, ToleranceSource::Default);
    }

    #[test]
    fn asymmetric_share_forces_inconclusive() {
        let mut tasks = Vec::new();
        for index in 0..4 {
            tasks.push(task(
                &format!("s-{index}"),
                if index < 2 { "ra" } else { "rb" },
                &[true],
                &[true],
            ));
        }
        let mut compare_input = input(tasks);
        compare_input.asymmetric = (0..4)
            .map(|index| AsymmetricTask {
                task: format!("x-{index}"),
                arm_a: "scored".to_owned(),
                arm_b: "excluded:cancelled".to_owned(),
            })
            .collect();
        let document = compare(compare_input, options(None));
        // share = 4 / (4 + 4) = 0.5 > 0.10.
        assert_eq!(document.verdict, Verdict::Inconclusive);
        assert!(
            document
                .inconclusive_reason
                .as_deref()
                .expect("a reason")
                .contains("asymmetric coverage")
        );
    }

    #[test]
    fn single_cluster_is_inconclusive_without_an_interval() {
        let tasks = vec![
            task("a", "ra", &[true], &[false]),
            task("b", "ra", &[false], &[true]),
        ];
        let document = compare(input(tasks), options(None));
        assert_eq!(document.verdict, Verdict::Inconclusive);
        assert_eq!(document.primary_interval, None);
        assert!(document.inconclusive_reason.unwrap().contains("cluster"));
    }
}
