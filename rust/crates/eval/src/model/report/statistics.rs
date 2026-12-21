// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Paired-comparison statistics for `aiperf eval compare`: an exact
//! McNemar test at one repetition per task, a seeded sign-flip permutation
//! test otherwise, a CR1 cluster-robust interval, and the primary seeded
//! wild-cluster bootstrap interval clustered by repository, plus the normal
//! power model behind `repetitions_needed`.
//!
//! Every randomized procedure draws from a caller-supplied
//! [`UniformU64Source`] seeded with the pinned constants below, so a
//! comparison's output is a pure function of its input rows. Draw order is
//! input order: the reader sorts comparison rows by raw task id ascending
//! before calling, and all draws consume tasks (or clusters, ascending) in
//! that order. The pinned constants, draw mappings and edge rules remain fixed.
//!
//! The golden values in the tests are computed by an independent Python
//! oracle that reproduces the pinned `Pcg64` stream from the
//! `rand_core`/`rand_pcg` crate sources and is validated against `rand_pcg`'s
//! own test vectors; the McNemar goldens are hand-computed binomials.

/// The stream of uniform `u64` draws the seeded procedures consume.
///
/// The production source adapts `aiperf_core::rng::RustRandomGenerator`
/// (`Pcg64::seed_from_u64`, bit-reproducible) with one of the pinned seeds;
/// tests may script arbitrary streams.
pub trait UniformU64Source {
    /// Draw the next uniform `u64`.
    fn next_u64(&mut self) -> u64;
}

/// Sign-flip permutation draws per comparison (10^4, seeded).
pub const PERMUTATION_DRAWS: u32 = 10_000;
/// Wild-cluster bootstrap resamples per comparison.
pub const BOOTSTRAP_DRAWS: u32 = 9_999;
/// The pinned permutation stream seed (never the run's seed).
pub const PERMUTATION_SEED: u64 = 0xA1FE_5EED_5EED_0001;
/// The pinned bootstrap stream seed (never the run's seed).
pub const BOOTSTRAP_SEED: u64 = 0xA1FE_5EED_5EED_0002;
/// The confidence level of every reported interval.
pub const CONFIDENCE: f64 = 0.95;
/// Two-sided level for verdicts and the power model.
pub const ALPHA: f64 = 0.05;
/// The degeneracy tolerance: a standard error or interval width at or below
/// this is f64 rounding noise, not evidence.
/// Per-task deltas are rationals with small denominators (pass counts over
/// repetitions), so a genuine nonzero standard error is many orders of
/// magnitude larger, while a residual sum that cancels only in exact
/// arithmetic comes out near ±1e-17. An exact `== 0.0` test would let the
/// rounding path print a zero-width interval on varying data.
const DEGENERATE_SE: f64 = 1e-12;
/// Whether any per-task delta differs from the mean beyond rounding noise.
fn deltas_vary(deltas: &[TaskDelta<'_>], mean: f64) -> bool {
    deltas
        .iter()
        .any(|task| (task.delta - mean).abs() > DEGENERATE_SE)
}
/// Why a comparison has no cluster-robust interval. The cause is carried
/// out of the interval functions so the verdict printout names the actual
/// degenerate condition instead of a generic disjunction; the text is the
/// printed reason.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoInterval {
    /// Fewer than two repository clusters (or no compared tasks): a
    /// cluster-robust interval needs at least two.
    TooFewClusters,
    /// Every cluster's residual sum cancels (to rounding noise) while the
    /// per-task deltas vary: the cluster-robust variance is degenerate and
    /// holds no evidence.
    DegenerateVariance,
    /// Every bootstrap resample degenerated: no kept draw yields a finite
    /// statistic (the observed data varies, so this is not the
    /// zero-variance collapse).
    NoFiniteResample,
    /// The kept resamples produce a zero-width percentile interval (to
    /// rounding noise) with a nonzero standard error — as with two
    /// equal-size clusters whose residual sums cancel under every mixed
    /// sign pattern: the bootstrap holds no evidence.
    ZeroWidthBootstrap,
}

impl std::fmt::Display for NoInterval {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::TooFewClusters => "fewer than two repository clusters",
            Self::DegenerateVariance => "a degenerate cluster-robust variance on varying deltas",
            Self::NoFiniteResample => "no finite bootstrap resample",
            Self::ZeroWidthBootstrap => {
                "a zero-width bootstrap percentile interval on varying deltas"
            }
        })
    }
}
/// `Φ⁻¹(1 − ALPHA/2)`: the two-sided normal critical value.
const Z_1_MINUS_ALPHA_OVER_2: f64 = 1.959_963_984_540_054;
/// `Φ⁻¹(TARGET_POWER)`.
const Z_POWER: f64 = 0.841_621_233_572_914_3;

/// A two-sided interval around a paired difference estimate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairedInterval {
    /// The point estimate (the mean per-task delta).
    pub estimate: f64,
    /// The standard error the interval was built from.
    pub standard_error: f64,
    /// The lower bound.
    pub low: f64,
    /// The upper bound.
    pub high: f64,
}

impl PairedInterval {
    /// The interval half-width (the comparison's resolution).
    pub fn half_width(&self) -> f64 {
        (self.high - self.low) / 2.0
    }
}

/// The wild-cluster bootstrap's interval plus its draw accounting.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BootstrapInterval {
    /// The interval.
    pub interval: PairedInterval,
    /// Resamples that produced a finite statistic (the rest are dropped).
    pub kept_draws: u32,
}

/// The two-sided exact McNemar p-value: `min(1, 2·P(X ≤ min(b, c)))` for
/// `X ~ Binomial(b + c, 0.5)`, where `b` is the pass→fail and `c` the
/// fail→pass discordant count at one repetition per task.
///
/// The series is evaluated in ascending `k` from `P(X = 0) = 2⁻ⁿ`; the order
/// is part of the golden contract.
#[must_use]
pub fn mcnemar_exact_p(pass_to_fail: u64, fail_to_pass: u64) -> f64 {
    let n = pass_to_fail + fail_to_pass;
    if n == 0 {
        return 1.0;
    }
    let m = pass_to_fail.min(fail_to_pass);
    let mut pmf = 0.5f64.powi(n as i32);
    let mut total = pmf;
    for k in 1..=m {
        pmf *= (n - k + 1) as f64 / k as f64;
        total += pmf;
    }
    (2.0 * total).min(1.0)
}

/// The seeded sign-flip permutation p-value for the paired per-task mean
/// deltas `deltas` (10^4 draws at k > 1): under the sharp null each
/// task's delta is negated independently, one [`UniformU64Source`] draw per
/// task in input order, sign `+1` on an even draw. The statistic is
/// `T = |Σ dᵢ|`; `p = (1 + #{T* ≥ T_obs}) / (1 + draws)` with exact `f64`
/// comparison in input summation order.
#[must_use]
pub fn sign_flip_permutation_p(deltas: &[f64], source: &mut dyn UniformU64Source) -> f64 {
    let t_obs: f64 = deltas.iter().copied().sum::<f64>().abs();
    let mut beat = 0u64;
    for _ in 0..PERMUTATION_DRAWS {
        let mut total = 0.0f64;
        for delta in deltas {
            let sign = if source.next_u64().is_multiple_of(2) {
                1.0
            } else {
                -1.0
            };
            total += sign * delta;
        }
        if total.abs() >= t_obs {
            beat += 1;
        }
    }
    (1 + beat) as f64 / (1 + PERMUTATION_DRAWS) as f64
}

/// One task's paired observation: the per-task mean delta (arm B minus arm A)
/// and its cluster (repository) label, in the reader's raw-id order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TaskDelta<'a> {
    /// `mean_B − mean_A` over the task's scored repetitions.
    pub delta: f64,
    /// The repository cluster label.
    pub cluster: &'a str,
}

/// The mean delta and per-cluster residual sums shared by the CR1 interval
/// and the bootstrap. Returns `None` when there are no tasks or fewer than
/// two clusters (a one-cluster comparison has no cluster-robust interval).
fn cluster_sums<'a>(deltas: &[TaskDelta<'a>]) -> Option<(f64, Vec<(&'a str, f64)>)> {
    if deltas.is_empty() {
        return None;
    }
    let n = deltas.len() as f64;
    let mean = deltas.iter().map(|task| task.delta).sum::<f64>() / n;
    let mut sums: std::collections::BTreeMap<&str, f64> = std::collections::BTreeMap::new();
    for task in deltas {
        *sums.entry(task.cluster).or_insert(0.0) += task.delta - mean;
    }
    let sums: Vec<(&str, f64)> = sums.into_iter().collect();
    if sums.len() < 2 {
        return None;
    }
    Some((mean, sums))
}

/// The CR1 cluster-robust sandwich factor: `G/(G−1)` (the `(N−1)/(N−p)`
/// degrees-of-freedom term is 1 for the intercept-only paired mean).
fn cr1_factor(clusters: usize) -> f64 {
    let g = clusters as f64;
    g / (g - 1.0)
}

/// The CR1 cluster-robust interval: `Δ ± t₀.₉₇₅(G−1)·√V` with
/// `V = (G/(G−1))·(1/N²)·Σ_g S_g²`, `S_g = Σ_{i∈g} (dᵢ − Δ)`, using
/// [`aiperf_core::model::report::statistics::student_t_critical`]. Returns
/// `Err(NoInterval::TooFewClusters)` with no tasks or fewer than two
/// clusters, and `Err(NoInterval::DegenerateVariance)` when every cluster's
/// residual sum vanishes (to rounding noise) while the per-task deltas
/// vary: the sandwich then holds no evidence, and a zero-width interval
/// would claim certainty the data does not support (the comparison verdicts
/// inconclusive).
pub fn cr1_interval(deltas: &[TaskDelta<'_>]) -> Result<PairedInterval, NoInterval> {
    let (mean, sums) = cluster_sums(deltas).ok_or(NoInterval::TooFewClusters)?;
    let n = deltas.len() as f64;
    let v = cr1_factor(sums.len()) * sums.iter().map(|(_, s)| s * s).sum::<f64>() / (n * n);
    let se = v.sqrt();
    if se <= DEGENERATE_SE && deltas_vary(deltas, mean) {
        // Every cluster's residual sum vanished while per-task deltas vary:
        // the sandwich holds no evidence, so there is no interval (the
        // comparison verdicts inconclusive). The zero-width interval is
        // honest only when every delta equals the mean. The tolerance
        // catches residual sums that cancel only in exact arithmetic: a
        // non-dyadic mean leaves ~1e-17 float noise, and an exact `se == 0`
        // test would miss it.
        return Err(NoInterval::DegenerateVariance);
    }
    #[expect(
        clippy::expect_used,
        reason = "invariant: cluster_sums guarantees at least two clusters and CONFIDENCE is a valid constant"
    )]
    let t = aiperf_core::model::report::statistics::student_t_critical(CONFIDENCE, sums.len() - 1)
        .expect("df >= 1 and a valid confidence level");
    Ok(PairedInterval {
        estimate: mean,
        standard_error: se,
        low: mean - t * se,
        high: mean + t * se,
    })
}

/// The primary interval: a seeded wild-cluster bootstrap-t by repository
/// (Rademacher weights, one draw per cluster in ascending label order per
/// resample). Each resample recomputes `t* = Δ*/√V*` from the resampled
/// residuals `d*ᵢ = w_g(i)·(dᵢ − Δ)` with the CR1 sandwich; a resample whose
/// variance is exactly zero yields no finite statistic and is dropped. The
/// interval is the percentile-t form
/// `[Δ − t*₀.₉₇₅·SE, Δ − t*₀.₀₂₅·SE]` with nearest-rank quantiles over the
/// kept draws. A zero standard error collapses the interval onto the point
/// estimate (resolution 0) only when every per-task delta equals Δ.
/// Returns `Err(NoInterval)` — with the cause carried for the verdict
/// printout — under the same conditions as [`cr1_interval`], when the
/// cluster residual sums cancel (to rounding noise) while the deltas vary,
/// when every resample degenerated (no kept draw yields a finite
/// statistic), and when the kept resamples produce a zero-width percentile
/// interval with `se > 0` (to rounding noise): the bootstrap then holds no
/// evidence, so there is no primary interval and the comparison verdicts
/// inconclusive.
pub fn wild_cluster_bootstrap_ci(
    deltas: &[TaskDelta<'_>],
    source: &mut dyn UniformU64Source,
) -> Result<BootstrapInterval, NoInterval> {
    let (mean, sums) = cluster_sums(deltas).ok_or(NoInterval::TooFewClusters)?;
    let n = deltas.len() as f64;
    let factor = cr1_factor(sums.len());
    let v = factor * sums.iter().map(|(_, s)| s * s).sum::<f64>() / (n * n);
    let se = v.sqrt();
    if se <= DEGENERATE_SE {
        if deltas_vary(deltas, mean) {
            // The cluster residual sums cancel but the per-task deltas vary:
            // the collapse would print the point estimate as certain. The
            // tolerance catches sums that cancel only in exact arithmetic.
            return Err(NoInterval::DegenerateVariance);
        }
        return Ok(BootstrapInterval {
            interval: PairedInterval {
                estimate: mean,
                standard_error: se,
                low: mean,
                high: mean,
            },
            kept_draws: 0,
        });
    }
    let names: Vec<&str> = sums.iter().map(|(name, _)| *name).collect();
    let residuals: Vec<(usize, f64)> = {
        // The cluster index of each task, in input order.
        let index: std::collections::BTreeMap<&str, usize> = names
            .iter()
            .enumerate()
            .map(|(index, name)| (*name, index))
            .collect();
        deltas
            .iter()
            .map(|task| (index[task.cluster], task.delta - mean))
            .collect()
    };
    let mut tstars: Vec<f64> = Vec::with_capacity(BOOTSTRAP_DRAWS as usize);
    // Both buffers are sized by the cluster count, not the draw count: reuse
    // them across draws instead of allocating per resample. Each draw still
    // consumes one `next_u64` per cluster, in ascending cluster order, so the
    // seeded stream is unchanged.
    let mut weights: Vec<f64> = vec![0.0; names.len()];
    let mut resampled_sums: Vec<f64> = vec![0.0; names.len()];
    for _ in 0..BOOTSTRAP_DRAWS {
        for weight in &mut weights {
            *weight = if source.next_u64().is_multiple_of(2) {
                1.0
            } else {
                -1.0
            };
        }
        let resampled_mean = residuals.iter().map(|(g, r)| weights[*g] * r).sum::<f64>() / n;
        resampled_sums.fill(0.0);
        for (g, r) in &residuals {
            resampled_sums[*g] += weights[*g] * r - resampled_mean;
        }
        let v_star = factor * resampled_sums.iter().map(|s| s * s).sum::<f64>() / (n * n);
        if v_star == 0.0 {
            continue;
        }
        tstars.push(resampled_mean / v_star.sqrt());
    }
    tstars.sort_by(f64::total_cmp);
    let kept = tstars.len();
    if kept > 0 && (tstars[kept - 1] - tstars[0]) * se <= DEGENERATE_SE {
        // Every kept resample produced (to rounding noise) the same
        // statistic: the percentile interval would be zero-width with
        // se > 0. The bootstrap holds no evidence, so there is no primary
        // interval. The width is scaled by se so the tolerance tracks the
        // printed interval, not the raw statistic. This extreme-statistic
        // spread check is deliberately redundant with the percentile-band
        // check below: it fires when ALL kept t* tie, while the band check
        // fires when the extreme t* differ but the 2.5%/97.5% quantiles
        // tie (a rigged sign distribution reaches the second without the
        // first; the band-width test kills a mutant with this
        // check removed).
        return Err(NoInterval::ZeroWidthBootstrap);
    }
    if kept == 0 {
        // No resample produced a finite statistic: the bootstrap holds no
        // evidence, so there is no primary interval (the comparison
        // verdicts inconclusive). This is not the near-zero `se` collapse:
        // the observed data varies, but every resample degenerated.
        return Err(NoInterval::NoFiniteResample);
    }
    let quantile = |q: f64| {
        let index = ((q * kept as f64).ceil() as usize).clamp(1, kept) - 1;
        tstars[index]
    };
    if (quantile(1.0 - ALPHA / 2.0) - quantile(ALPHA / 2.0)) * se <= DEGENERATE_SE {
        // The percentile interval itself is zero-width (to rounding noise)
        // even though the extreme statistics differ: the printed band would
        // be the point estimate. The bootstrap holds no evidence.
        return Err(NoInterval::ZeroWidthBootstrap);
    }
    Ok(BootstrapInterval {
        interval: PairedInterval {
            estimate: mean,
            standard_error: se,
            low: mean - quantile(1.0 - ALPHA / 2.0) * se,
            high: mean - quantile(ALPHA / 2.0) * se,
        },
        kept_draws: kept as u32,
    })
}

/// The repetition count per task and arm needed for 80% power at `effect`
/// (absolute pass-rate) with `tasks` compared tasks, using the pinned normal
/// model `Var(Δ̂) = (V_between + V_within/r)/N`:
/// `r = ⌈V_within / (N·(effect/(z₀.₉₇₅ + z₀.₈))² − V_between)⌉`.
///
/// Returns `None` when between-task variance alone defeats the effect at
/// this task count (more repetitions cannot help; more tasks can). A zero
/// within-task variance needs one repetition whenever the effect is
/// reachable.
#[must_use]
pub fn power_repetitions(tasks: usize, v_between: f64, v_within: f64, effect: f64) -> Option<u32> {
    if tasks == 0 || effect <= 0.0 || !effect.is_finite() {
        return None;
    }
    let z = Z_1_MINUS_ALPHA_OVER_2 + Z_POWER;
    let denom = tasks as f64 * (effect / z).powi(2) - v_between;
    if denom <= 0.0 {
        return None;
    }
    if v_within == 0.0 {
        return Some(1);
    }
    Some((v_within / denom).ceil().max(1.0) as u32)
}

/// One compared task's per-repetition pass outcomes in both arms (scored
/// repetitions only, repetition-index order). This is the comparison's
/// statistical observation; `compare` builds the full input row from it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PairedTaskRows {
    /// Arm A's per-repetition pass outcomes.
    pub passes_a: Vec<bool>,
    /// Arm B's per-repetition pass outcomes.
    pub passes_b: Vec<bool>,
}

impl PairedTaskRows {
    /// The arm's pass fraction over its scored repetitions.
    ///
    /// Callers guarantee at least one scored repetition (the comparison set
    /// is scored-in-both); an empty arm is a caller bug.
    #[must_use]
    pub fn pass_fraction(passes: &[bool]) -> f64 {
        passes.iter().filter(|pass| **pass).count() as f64 / passes.len() as f64
    }

    /// The task's paired delta: arm B's pass fraction minus arm A's.
    ///
    /// Callers guarantee both arms carry at least one scored repetition (the
    /// comparison set is scored-in-both); an empty arm is a caller bug.
    #[must_use]
    pub fn delta(&self) -> f64 {
        Self::pass_fraction(&self.passes_b) - Self::pass_fraction(&self.passes_a)
    }
}

/// The variance decomposition input of the power model, estimated from the
/// compared rows: `v_total` is the sample variance of the per-task deltas,
/// `v_within` the mean over tasks of the two arms' per-repetition sample
/// variances, and `v_between = max(0, v_total − v_within/r_obs)` with `r_obs`
/// the minimum paired scored-repetition depth across tasks (the conservative
/// direction: it attributes as much as possible to between-task variance,
/// which repetitions cannot reduce).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VarianceDecomposition {
    /// Between-task variance component.
    pub v_between: f64,
    /// Within-task (per-repetition) variance component.
    pub v_within: f64,
    /// The minimum paired scored-repetition depth the estimate used.
    pub observed_repetitions: u32,
}

/// Estimates the power model's variance components from per-task per-arm
/// per-repetition pass values. Returns `None` when fewer than two tasks are
/// compared (no between-task estimate exists).
#[must_use]
pub fn variance_decomposition<'a>(
    rows: impl IntoIterator<Item = &'a PairedTaskRows>,
) -> Option<VarianceDecomposition> {
    let rows: Vec<&PairedTaskRows> = rows.into_iter().collect();
    if rows.len() < 2 {
        return None;
    }
    let deltas: Vec<f64> = rows.iter().map(|row| row.delta()).collect();
    let n = deltas.len() as f64;
    let mean = deltas.iter().sum::<f64>() / n;
    let v_total = deltas.iter().map(|d| (d - mean) * (d - mean)).sum::<f64>() / (n - 1.0);
    let mut v_within = 0.0;
    let mut observed = u32::MAX;
    for row in &rows {
        // The accumulation order is part of the golden contract: arm A then
        // arm B, per task, in input order.
        v_within += arm_variance(&row.passes_a);
        v_within += arm_variance(&row.passes_b);
        observed = observed.min(row.passes_a.len().min(row.passes_b.len()) as u32);
    }
    let v_within = v_within / rows.len() as f64;
    let observed = observed.max(1);
    let v_between = (v_total - v_within / f64::from(observed)).max(0.0);
    Some(VarianceDecomposition {
        v_between,
        v_within,
        observed_repetitions: observed,
    })
}

/// The sample variance of one arm's per-repetition pass values (df = n−1);
/// zero for fewer than two repetitions.
fn arm_variance(passes: &[bool]) -> f64 {
    if passes.len() < 2 {
        return 0.0;
    }
    let n = passes.len() as f64;
    let mean = passes.iter().filter(|pass| **pass).count() as f64 / n;
    passes
        .iter()
        .map(|pass| (if *pass { 1.0 } else { 0.0 } - mean).powi(2))
        .sum::<f64>()
        / (n - 1.0)
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::UniformU64Source;

    /// A scripted draw source for unit tests.
    pub(crate) struct Scripted(pub(crate) std::collections::VecDeque<u64>);

    impl Scripted {
        pub(crate) fn repeating(value: u64, count: usize) -> Self {
            Self(std::iter::repeat_n(value, count).collect())
        }
    }

    impl UniformU64Source for Scripted {
        fn next_u64(&mut self) -> u64 {
            self.0.pop_front().expect("scripted stream ran dry")
        }
    }

    /// The production stream's mirror: a minimal re-implementation used ONLY
    /// to pin the golden constants in-tree (the production path draws from
    /// `aiperf_core::rng::RustRandomGenerator` through the reporting adapter, whose
    /// stream-parity test lives in `aiperf_eval::runs::reporting`). This mirrors
    /// `rand_pcg::Pcg64::seed_from_u64` from the crate sources and is
    /// validated against `rand_pcg`'s own published vectors.
    pub(crate) struct OraclePcg64 {
        state: u128,
        increment: u128,
    }

    impl OraclePcg64 {
        const MULTIPLIER: u128 = 0x2360_ED05_1FC6_5DA4_4385_DF64_9FCC_F645;

        pub(crate) fn from_seed_u64(seed: u64) -> Self {
            // rand_core 0.9.5 seed_from_u64: PCG32 fill of a 32-byte seed.
            const MUL: u64 = 6364136223846793005;
            const INC: u64 = 11634580027462260723;
            let mut state = seed;
            let mut bytes = [0u8; 32];
            for chunk in bytes.chunks_mut(4) {
                state = state.wrapping_mul(MUL).wrapping_add(INC);
                let xorshifted = (((state >> 18) ^ state) >> 27) as u32;
                chunk.copy_from_slice(&xorshifted.rotate_right((state >> 59) as u32).to_le_bytes());
            }
            let word = |index: usize| {
                u128::from(u64::from_le_bytes(
                    bytes[index * 8..(index + 1) * 8].try_into().unwrap(),
                ))
            };
            let mut pcg = Self {
                state: word(0) | (word(1) << 64),
                increment: (word(2) | (word(3) << 64)) | 1,
            };
            pcg.state = pcg.state.wrapping_add(pcg.increment);
            pcg.step();
            pcg
        }

        fn step(&mut self) {
            self.state = self
                .state
                .wrapping_mul(Self::MULTIPLIER)
                .wrapping_add(self.increment);
        }

        fn next(&mut self) -> u64 {
            self.step();
            let xsl = ((self.state >> 64) as u64) ^ (self.state as u64);
            xsl.rotate_right((self.state >> 122) as u32)
        }
    }

    impl UniformU64Source for OraclePcg64 {
        fn next_u64(&mut self) -> u64 {
            self.next()
        }
    }

    /// One G1 golden-dataset row: `(repo, (passes_a, passes_b))`.
    pub(crate) type G1Row = (&'static str, ([bool; 4], [bool; 4]));

    /// The claim-1 golden dataset G1: eight tasks over three repositories,
    /// four repetitions per arm, in raw-id-sorted order.
    pub(crate) fn g1_rows() -> Vec<G1Row> {
        vec![
            (
                "django__django",
                ([true, true, false, true], [true, true, true, true]),
            ),
            (
                "django__django",
                ([false, true, false, true], [true, true, true, false]),
            ),
            (
                "django__django",
                ([true, false, false, false], [false, true, false, false]),
            ),
            (
                "pallets__flask",
                ([false, true, false, false], [false, false, true, false]),
            ),
            (
                "pallets__flask",
                ([true, true, false, false], [true, true, true, true]),
            ),
            (
                "sympy__sympy",
                ([false, false, false, false], [true, false, true, true]),
            ),
            (
                "sympy__sympy",
                ([true, true, true, true], [false, true, false, false]),
            ),
            (
                "sympy__sympy",
                ([true, false, true, false], [true, false, true, false]),
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_support::{OraclePcg64, Scripted, g1_rows};

    #[test]
    fn oracle_pcg64_matches_rand_pcg_published_vectors() {
        // rand_pcg-0.9.0/tests/lcg128xsl64.rs: Pcg64::seed_from_u64(0).
        let mut rng = OraclePcg64::from_seed_u64(0);
        assert_eq!(rng.next_u64(), 2354861276966075475);
    }

    #[test]
    fn pinned_seed_streams_match_the_independent_oracle() {
        // Computed by the independent oracle, validated against the
        // rand_pcg vectors above before computing these.
        let mut permutation = OraclePcg64::from_seed_u64(PERMUTATION_SEED);
        let expected: [u64; 8] = [
            14592573955371347758,
            14547200062814599253,
            8715480329312436555,
            10440357430778724697,
            13261634828664108560,
            8535593344828698009,
            7496775772909069550,
            11054163243887614809,
        ];
        for want in expected {
            assert_eq!(permutation.next_u64(), want);
        }
        let mut bootstrap = OraclePcg64::from_seed_u64(BOOTSTRAP_SEED);
        let expected: [u64; 8] = [
            17935912194135991409,
            10652174888445181920,
            17221871080753795410,
            460858167141353485,
            3818282028895379525,
            16223707261806790830,
            12507076931853138189,
            13776363887799579845,
        ];
        for want in expected {
            assert_eq!(bootstrap.next_u64(), want);
        }
    }

    #[test]
    fn mcnemar_exact_matches_hand_computed_binomials() {
        // b=9, c=1: 2·(C(10,0)+C(10,1))/2^10 = 22/1024 = 0.021484375.
        assert_eq!(mcnemar_exact_p(9, 1), 0.021484375);
        // No discordance: p = 1.
        assert_eq!(mcnemar_exact_p(0, 0), 1.0);
        // b=2, c=8: 2·(1+10+45)/1024 = 112/1024 = 0.109375.
        assert_eq!(mcnemar_exact_p(2, 8), 0.109375);
        // Symmetric discordance: p = 1 (the doubled tail covers everything).
        assert_eq!(mcnemar_exact_p(5, 5), 1.0);
    }

    /// The claim-1 golden dataset G1 as per-task deltas.
    fn g1() -> Vec<TaskDelta<'static>> {
        g1_rows()
            .into_iter()
            .map(|(repo, (passes_a, passes_b))| TaskDelta {
                delta: PairedTaskRows {
                    passes_a: passes_a.to_vec(),
                    passes_b: passes_b.to_vec(),
                }
                .delta(),
                cluster: repo,
            })
            .collect()
    }

    #[test]
    fn permutation_matches_the_oracle_on_g1() {
        let deltas: Vec<f64> = g1().iter().map(|task| task.delta).collect();
        let mut source = OraclePcg64::from_seed_u64(PERMUTATION_SEED);
        assert_eq!(
            sign_flip_permutation_p(&deltas, &mut source),
            0.5733426657334266
        );
    }

    #[test]
    fn permutation_draws_once_per_task_per_draw() {
        // Exactly one u64 per task per draw: an even (sign +1) scripted
        // stream over two cancelling deltas gives T* = 0 >= T_obs = 0 every
        // draw, so p = 1; the source must end exactly exhausted.
        let mut source = Scripted::repeating(2, 2 * PERMUTATION_DRAWS as usize);
        assert_eq!(sign_flip_permutation_p(&[0.5, -0.5], &mut source), 1.0);
        assert!(source.0.is_empty(), "one draw per task per draw");
        // An odd (sign −1) stream: T* = |-0.5 + 0.5| = 0 >= 0 likewise.
        let mut source = Scripted::repeating(1, 2 * PERMUTATION_DRAWS as usize);
        assert_eq!(sign_flip_permutation_p(&[0.5, -0.5], &mut source), 1.0);
        // Alternating signs over unequal deltas never reach the observed
        // statistic: T_obs = |0.75 + 0.25| = 1, every T* = |0.75 - 0.25| =
        // 0.5 < 1, so p = 1/(1+draws).
        let mut source = Scripted(
            std::iter::repeat_n([2u64, 1u64], PERMUTATION_DRAWS as usize)
                .flatten()
                .collect(),
        );
        assert_eq!(
            sign_flip_permutation_p(&[0.75, 0.25], &mut source),
            1.0 / 10001.0
        );
    }

    #[test]
    fn cr1_interval_matches_the_oracle_on_g1() {
        let interval = cr1_interval(&g1()).expect("three clusters");
        assert_eq!(interval.estimate, 0.125);
        assert_eq!(interval.standard_error, 0.071602745233685);
        // G1 has Δ=1/8 and V=21/4096. Independently, at df=2 the exact
        // 95% critical value is 0.95*sqrt(2/(1-0.95²)), yielding bounds
        // ±0.3080817472372701777... around Δ (80-digit decimal oracle).
        // Pin the native CDF inversion's f64 result at df=2.
        assert_eq!(interval.low, -0.18308174723726994);
        assert_eq!(interval.high, 0.43308174723726994);
    }

    #[test]
    fn cr1_interval_refuses_a_single_cluster() {
        let rows = vec![
            TaskDelta {
                delta: 0.5,
                cluster: "only",
            },
            TaskDelta {
                delta: -0.5,
                cluster: "only",
            },
        ];
        assert_eq!(cr1_interval(&rows), Err(NoInterval::TooFewClusters));
        assert_eq!(cr1_interval(&[]), Err(NoInterval::TooFewClusters));
    }

    #[test]
    fn deltas_vary_tolerates_float_noise_on_equal_deltas() {
        // Equal but non-dyadic deltas: the computed mean differs from each
        // delta by ~1e-17 float noise; the guard must still see them as
        // equal so the honest zero-width interval survives (the tolerance's
        // other side).
        let d = 1.0 / 3.0;
        let rows: Vec<TaskDelta<'_>> = ["ra", "rb"]
            .into_iter()
            .flat_map(|cluster| {
                [
                    TaskDelta { delta: d, cluster },
                    TaskDelta { delta: d, cluster },
                ]
            })
            .collect();
        let mean = rows.iter().map(|task| task.delta).sum::<f64>() / rows.len() as f64;
        assert!(!deltas_vary(&rows, mean));
        let interval = cr1_interval(&rows).expect("two clusters of equal deltas");
        assert_eq!(interval.low, interval.high);
    }

    /// A rigged resample source: 98% of resamples take the all-plus sign
    /// pattern and 1% each take a mirrored outlier pair — the kept t*
    /// extremes differ (the spread check survives) while the 2.5%/97.5%
    /// quantiles tie (the band-width check fires). Kills the mutant with
    /// the band check removed.
    #[test]
    fn band_width_check_fires_when_quantiles_tie_but_extremes_differ() {
        struct Rigged {
            draw: u64,
        }
        impl UniformU64Source for Rigged {
            fn next_u64(&mut self) -> u64 {
                let resample = self.draw / 3;
                let cluster = self.draw % 3;
                self.draw += 1;
                let plus = match resample % 100 {
                    0 => cluster != 1,
                    50 => cluster == 1,
                    _ => true,
                };
                if plus { 2 } else { 1 }
            }
        }
        // Three clusters, mean 2/11 (non-dyadic), residual sums cancelling
        // to a genuine nonzero standard error, so the se guard passes and
        // the resample loop runs.
        let rows = vec![
            TaskDelta {
                delta: 1.0,
                cluster: "ra",
            },
            TaskDelta {
                delta: 0.0,
                cluster: "ra",
            },
            TaskDelta {
                delta: 0.0,
                cluster: "ra",
            },
            TaskDelta {
                delta: 0.0,
                cluster: "rb",
            },
            TaskDelta {
                delta: 0.0,
                cluster: "rb",
            },
            TaskDelta {
                delta: 0.0,
                cluster: "rb",
            },
            TaskDelta {
                delta: 0.0,
                cluster: "rb",
            },
            TaskDelta {
                delta: 1.0,
                cluster: "rb",
            },
            TaskDelta {
                delta: 1.0,
                cluster: "rb",
            },
            TaskDelta {
                delta: -1.0,
                cluster: "rc",
            },
            TaskDelta {
                delta: 0.0,
                cluster: "rc",
            },
        ];
        let result = wild_cluster_bootstrap_ci(&rows, &mut Rigged { draw: 0 });
        assert_eq!(result, Err(NoInterval::ZeroWidthBootstrap));
    }

    #[test]
    fn intervals_refuse_rounding_noise_on_varying_deltas() {
        // A cluster-balanced shape whose mean is not a dyadic rational
        // leaves residual sums of ~1e-17, not exact zero; the guards must
        // treat that as the degenerate case. Five
        // tasks per cluster (mean 0.2): each cluster carries one fail->pass
        // flip and otherwise constant rows, so every cluster's own mean
        // equals the overall mean while the per-task deltas vary.
        let rows: Vec<TaskDelta<'_>> = ["ra", "rb"]
            .into_iter()
            .flat_map(|cluster| {
                [
                    TaskDelta {
                        delta: 1.0,
                        cluster,
                    },
                    TaskDelta {
                        delta: 0.0,
                        cluster,
                    },
                    TaskDelta {
                        delta: 0.0,
                        cluster,
                    },
                    TaskDelta {
                        delta: 0.0,
                        cluster,
                    },
                    TaskDelta {
                        delta: 0.0,
                        cluster,
                    },
                ]
            })
            .collect();
        assert!(deltas_vary(&rows, 0.2));
        assert_eq!(cr1_interval(&rows), Err(NoInterval::DegenerateVariance));
        let mut source = OraclePcg64::from_seed_u64(BOOTSTRAP_SEED);
        assert_eq!(
            wild_cluster_bootstrap_ci(&rows, &mut source),
            Err(NoInterval::DegenerateVariance)
        );
    }

    #[test]
    fn wild_cluster_bootstrap_matches_the_oracle_on_g1() {
        let mut source = OraclePcg64::from_seed_u64(BOOTSTRAP_SEED);
        let interval = wild_cluster_bootstrap_ci(&g1(), &mut source).expect("three clusters");
        assert_eq!(interval.interval.estimate, 0.125);
        assert_eq!(interval.interval.standard_error, 0.071602745233685);
        assert_eq!(interval.interval.low, -0.10261636700008148);
        assert_eq!(interval.interval.high, 0.3526163670000815);
        assert_eq!(interval.kept_draws, BOOTSTRAP_DRAWS);
    }

    #[test]
    fn wild_cluster_bootstrap_collapses_on_zero_variance() {
        let rows = vec![
            TaskDelta {
                delta: 0.25,
                cluster: "r1",
            },
            TaskDelta {
                delta: 0.25,
                cluster: "r1",
            },
            TaskDelta {
                delta: 0.25,
                cluster: "r2",
            },
            TaskDelta {
                delta: 0.25,
                cluster: "r2",
            },
        ];
        let mut source = OraclePcg64::from_seed_u64(BOOTSTRAP_SEED);
        let interval = wild_cluster_bootstrap_ci(&rows, &mut source).expect("two clusters");
        assert_eq!(interval.interval.low, 0.25);
        assert_eq!(interval.interval.high, 0.25);
        assert_eq!(interval.interval.half_width(), 0.0);
    }

    #[test]
    fn variance_decomposition_recovers_the_oracle_inputs() {
        let rows: Vec<PairedTaskRows> = g1_rows()
            .into_iter()
            .map(|(_, (passes_a, passes_b))| PairedTaskRows {
                passes_a: passes_a.to_vec(),
                passes_b: passes_b.to_vec(),
            })
            .collect();
        let decomposition = variance_decomposition(&rows).expect("eight tasks");
        assert_eq!(decomposition.observed_repetitions, 4);
        assert_eq!(decomposition.v_within, 0.4166666666666667);
        assert_eq!(decomposition.v_between, 0.09226190476190475);
        assert_eq!(variance_decomposition(&rows[..1]), None);
    }

    #[test]
    fn paired_task_delta_is_b_minus_a() {
        let row = PairedTaskRows {
            passes_a: vec![true, false],
            passes_b: vec![true, true],
        };
        assert_eq!(row.delta(), 0.5);
    }

    #[test]
    fn power_repetitions_matches_the_oracle() {
        // G2 (40 tasks, v_within = 0.25, v_between = 0): 491 / 123 / 55.
        assert_eq!(power_repetitions(40, 0.0, 0.25, 0.01), Some(491));
        assert_eq!(power_repetitions(40, 0.0, 0.25, 0.02), Some(123));
        assert_eq!(power_repetitions(40, 0.0, 0.25, 0.03), Some(55));
        // G1's between-task variance defeats every pinned effect at N = 8.
        assert_eq!(
            power_repetitions(8, 0.09226190476190475, 0.4166666666666667, 0.03),
            None
        );
        // Zero within-task variance: one repetition suffices when reachable.
        assert_eq!(power_repetitions(40, 0.0, 0.0, 0.01), Some(1));
        assert_eq!(power_repetitions(0, 0.0, 0.25, 0.01), None);
    }
}
