// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The merge law every cross-worker-group quantity declares.
//!
//! A distributed run folds N worker groups into one report. A fold that is
//! associative only by accident produces a report whose values depend on
//! worker-group arrival order, which is not reproducible, so the merge law each
//! quantity obeys is declared rather than assumed.
//!
//! [`Fold`] makes the law part of the declaration. [`FoldClass`] separates the
//! two honest cases: quantities that reassociate bit-for-bit, and quantities
//! that reassociate only within a stated bound. Claiming the first where only
//! the second holds is the failure this forecloses — see [`FoldClass::Bounded`].

/// How exactly a quantity's merge reproduces the single-process result.
///
/// The class is part of a quantity's declaration, not a property callers infer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FoldClass {
    /// `(a⊕b)⊕c` equals `a⊕(b⊕c)` bit-for-bit, in every worker-group order.
    ///
    /// Counts, integer-valued sums, min, max, exact percentiles, and histograms.
    /// Integer addition and lattice meet/join are exactly associative, so these
    /// carry no error term.
    Strict,
    /// Associative and commutative only within `relative_epsilon`.
    ///
    /// Two distinct sources of inexactness live here, and conflating them
    /// would overstate the guarantee:
    ///
    /// - **Float sums and derived means.** IEEE-754 addition is not associative;
    ///   reordering shifts the last bits. Bounded by relative epsilon.
    /// - **t-digest percentiles.** [`TDigest::merge`] re-adds the other shard's
    ///   committed centroids through this digest's pending buffer (the crick
    ///   `tdigest_merge` port), and the K1 scale clustering depends on the
    ///   weights of the centroids already present. A different merge order
    ///   presents different pre-existing weights, so the cluster boundaries —
    ///   and hence the interpolated quantiles — differ. It is *deterministic at
    ///   a fixed topology* and only *approximately* associative across
    ///   topologies.
    ///
    /// [`TDigest::merge`]: aiperf_core::model::report::sketch::TDigest::merge
    Bounded {
        /// Maximum permitted relative deviation between two association orders.
        relative_epsilon: f64,
    },
}

/// Relative bound on float sums and derived means across association orders.
///
/// Matches the shard-merge tolerance the exact-fold path already enforces.
///
/// **Precondition: same-signed summands.** Reassociating a float sum is bounded
/// by `n·ulp` only when no catastrophic cancellation occurs. On mixed signs the
/// bound does not hold at all — `1e16 + 1.0 + -1e16` reassociates to either
/// `1.0` or `0.0`, a relative error of 1. Every quantity folded under this
/// constant is a latency, a count, a token total, or a throughput: all
/// non-negative, so the precondition holds by construction. A future signed
/// quantity must not adopt this bound without re-deriving it.
pub const SUM_REL_EPSILON: f64 = 1e-9;

/// Relative bound on t-digest percentiles across association orders.
///
/// **Measured, not derived, and much larger than it looks like it should be.**
/// `digest_quantile_bound_holds_across_association_orders` (`store.rs`) folds
/// three shards in all six orders across ten seeds and four decades of
/// log-uniform values, and takes the worst relative deviation at every reported
/// percentile. The measured spread at default compression 500 is
/// **7.3435e-3 at p50**; the compression-100 spread was **5.6e-2 at p50**.
/// This constant retains headroom over all named measurements.
///
/// The number is not a rounding artifact. `TDigest::merge` re-adds the other
/// shard's committed centroids through this digest's pending buffer (the crick
/// `tdigest_merge` port), and K1 scale clustering depends on the weights
/// already present, so shards of differing sizes merged in a different order
/// produce genuinely different cluster boundaries.
///
/// **Product consequence:** under `--sketch-metrics` the
/// final report's percentiles are digest-derived, so a distributed sketch run
/// can report a p50 that differs by several percent depending on the order
/// worker-group partitions happened to arrive. Counts and extrema stay exact;
/// sums and rates retain floating reduction-order sensitivity. Runs that need order-independent
/// percentiles must use the exact path, which is the default.
///
/// Raise it only with a re-run of that test showing the new worst case. Lowering
/// it below the measured spread makes the suite flaky, not stricter.
pub const DIGEST_QUANTILE_REL_EPSILON: f64 = 1e-1;

/// A quantity that combines across worker groups under a declared law.
///
/// Implementers must be associative and commutative *within their class*, with
/// [`identity`](Fold::identity) a true two-sided identity. The generic checks in
/// the crate-internal `laws` module assert exactly that and are the only place
/// those laws are enforced.
pub trait Fold: Sized {
    /// The exactness this quantity's merge guarantees.
    const CLASS: FoldClass;

    /// The two-sided identity: `a ⊕ identity() == a` and `identity() ⊕ a == a`.
    fn identity() -> Self;

    /// Folds `other` into `self`.
    fn fold(&mut self, other: &Self);

    /// Whether two fold results agree to within this quantity's class.
    ///
    /// [`FoldClass::Strict`] implementers compare exactly; [`FoldClass::Bounded`]
    /// implementers compare within their `relative_epsilon`. This is on the trait
    /// rather than a blanket `PartialEq` bound because a bounded quantity has no
    /// meaningful exact equality after a reassociation.
    fn agrees(&self, other: &Self) -> bool;
}

/// Whether two finite values agree to within `relative_epsilon`.
///
/// Falls back to an absolute comparison when the magnitudes straddle zero, so a
/// pair like `(0.0, 1e-300)` does not divide by a vanishing denominator. Two
/// non-finite values agree when they are identical (`NaN` never agrees, matching
/// the serialization boundary's finite-or-absent rule).
pub fn agrees_within(left: f64, right: f64, relative_epsilon: f64) -> bool {
    if !left.is_finite() || !right.is_finite() {
        return left == right;
    }
    let scale = left.abs().max(right.abs());
    if scale == 0.0 {
        return true;
    }
    (left - right).abs() / scale <= relative_epsilon
}

/// Generic property checks every [`Fold`] implementer must satisfy.
///
/// Generalizes `merge_is_associative_and_commutative_across_shards`
/// (`streaming_observability` in the workloads integration tests), which enumerated the six orders
/// of three shards for one subsystem.
///
/// Crate-internal and test-only, matching `ScalarSource` in `accumulator.rs`: no
/// module outside `metrics` asserts these laws today, and shipping
/// test scaffolding in the default public surface commits the crate to an API
/// nobody calls. If an out-of-crate implementer ever needs them, promote this
/// module behind a `test-support` Cargo feature rather than making it
/// unconditionally public.
#[cfg(test)]
pub(crate) mod laws {
    use super::Fold;

    /// Folds a slice left-to-right onto the identity.
    fn fold_all<T: Fold + Clone>(items: &[&T]) -> T {
        let mut accumulated = T::identity();
        for item in items {
            accumulated.fold(item);
        }
        accumulated
    }

    /// `a ⊕ identity == a` and `identity ⊕ a == a`.
    pub fn identity_holds<T: Fold + Clone>(a: &T) -> bool {
        let mut right = a.clone();
        right.fold(&T::identity());

        let mut left = T::identity();
        left.fold(a);

        right.agrees(a) && left.agrees(a)
    }

    /// `a ⊕ b == b ⊕ a`.
    pub fn commutativity_holds<T: Fold + Clone>(a: &T, b: &T) -> bool {
        fold_all(&[a, b]).agrees(&fold_all(&[b, a]))
    }

    /// `(a ⊕ b) ⊕ c == a ⊕ (b ⊕ c)`.
    pub fn associativity_holds<T: Fold + Clone>(a: &T, b: &T, c: &T) -> bool {
        let mut left = a.clone();
        left.fold(b);
        left.fold(c);

        let mut tail = b.clone();
        tail.fold(c);
        let mut right = a.clone();
        right.fold(&tail);

        left.agrees(&right)
    }

    /// Every one of the six orders of three items agrees with the first.
    ///
    /// Stronger than [`associativity_holds`] plus [`commutativity_holds`] taken
    /// separately: a worker-group fold is reached in whatever order partitions
    /// arrive, so the property that actually matters is order-independence of
    /// the whole reduction.
    ///
    /// Every order is compared against the *fixed* reference `orders[0]`, not
    /// pairwise. Under [`FoldClass::Bounded`], `agrees` is a tolerance
    /// comparison and therefore not transitive: chained pairwise comparisons
    /// would each stay inside epsilon while the ends drifted arbitrarily far
    /// apart. Do not "simplify" this into a pairwise sweep.
    pub fn all_orders_agree<T: Fold + Clone>(a: &T, b: &T, c: &T) -> bool {
        let orders = [
            [a, b, c],
            [a, c, b],
            [b, a, c],
            [b, c, a],
            [c, a, b],
            [c, b, a],
        ];
        let reference = fold_all(&orders[0]);
        orders[1..]
            .iter()
            .all(|order| fold_all(order).agrees(&reference))
    }

    /// Runs identity, commutativity, associativity, and all-orders together.
    ///
    /// Returns the name of the first law violated, so a failing assertion names
    /// the law rather than reporting a bare `false`.
    pub fn all_laws_hold<T: Fold + Clone>(a: &T, b: &T, c: &T) -> Result<(), &'static str> {
        if !identity_holds(a) {
            return Err("identity");
        }
        if !commutativity_holds(a, b) {
            return Err("commutativity");
        }
        if !associativity_holds(a, b, c) {
            return Err("associativity");
        }
        if !all_orders_agree(a, b, c) {
            return Err("all_orders");
        }
        Ok(())
    }
}

/// How one report quantity crosses the worker-group boundary.
///
/// Every quantity in a merged distributed report declares one of these. The
/// enum exists so "this is missing from the merged report" is a stated verdict
/// with a named rule rather than an unexplained gap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MergeRule {
    /// Not a fold. The controller holds the envelope and projects the value
    /// directly, so no worker group ships it.
    ControllerProjection,
    /// Exact keyed sum: `BTreeMap<key, count>` entries add by key. Order
    /// deterministic because the map iterates in key order.
    SumByKey,
    /// Keyed union that dedupes overlapping keys, followed by re-derivation of
    /// any rollup computed from the unioned set.
    UnionByDeviceKey,
    /// Applied to each worker group's own state before the fold, then carried
    /// across unchanged. Conflicting values across groups are an error, not a
    /// silent first-wins.
    ApplyLocallyThenConcat,
    /// Genuinely unmergeable: any fold would corrupt the value. Must be
    /// surfaced in the report rather than silently omitted.
    Unmergeable,
}

impl MergeRule {
    /// Whether this quantity can cross the boundary at all.
    #[inline]
    pub const fn is_mergeable(self) -> bool {
        !matches!(self, Self::Unmergeable)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A `Strict` quantity: integer count.
    #[derive(Clone, Debug)]
    struct Count(u64);

    impl Fold for Count {
        const CLASS: FoldClass = FoldClass::Strict;
        fn identity() -> Self {
            Self(0)
        }
        fn fold(&mut self, other: &Self) {
            self.0 += other.0;
        }
        fn agrees(&self, other: &Self) -> bool {
            self.0 == other.0
        }
    }

    /// A `Bounded` quantity: float sum.
    #[derive(Clone, Debug)]
    struct FloatSum(f64);

    impl Fold for FloatSum {
        const CLASS: FoldClass = FoldClass::Bounded {
            relative_epsilon: SUM_REL_EPSILON,
        };
        fn identity() -> Self {
            Self(0.0)
        }
        fn fold(&mut self, other: &Self) {
            self.0 += other.0;
        }
        fn agrees(&self, other: &Self) -> bool {
            agrees_within(self.0, other.0, SUM_REL_EPSILON)
        }
    }

    /// A deliberately broken fold, proving the laws reject rather than absorb.
    ///
    /// Subtraction has only a *right* identity (`0 - a == -a`), so this fails
    /// the identity law. Without a rejecting case, a bug that made every
    /// `agrees` return `true` would leave the whole module passing on any input.
    #[derive(Clone, Debug)]
    struct Broken(i64);

    impl Fold for Broken {
        const CLASS: FoldClass = FoldClass::Strict;
        fn identity() -> Self {
            Self(0)
        }
        fn fold(&mut self, other: &Self) {
            self.0 -= other.0;
        }
        fn agrees(&self, other: &Self) -> bool {
            self.0 == other.0
        }
    }

    /// Order-sensitive concatenation: a true identity and genuinely associative,
    /// but not commutative.
    ///
    /// This is the case that matters operationally. `ColumnStore::append_store`
    /// has exactly this shape, so "has an identity and reassociates" is *not*
    /// sufficient for a worker-group fold — the reduction must also be
    /// order-independent, which is what `all_orders_agree` adds.
    #[derive(Clone, Debug)]
    struct Concat(Vec<i64>);

    impl Fold for Concat {
        const CLASS: FoldClass = FoldClass::Strict;
        fn identity() -> Self {
            Self(Vec::new())
        }
        fn fold(&mut self, other: &Self) {
            self.0.extend_from_slice(&other.0);
        }
        fn agrees(&self, other: &Self) -> bool {
            self.0 == other.0
        }
    }

    #[test]
    fn strict_count_satisfies_every_law() {
        assert_eq!(
            laws::all_laws_hold(&Count(3), &Count(11), &Count(29)),
            Ok(())
        );
    }

    #[test]
    fn bounded_float_sum_satisfies_every_law_within_its_epsilon() {
        // Same-signed magnitudes spanning nine orders, which is the shape the
        // real quantities take (latencies in ns beside sub-millisecond gaps).
        // Reassociation genuinely perturbs the last bits here; it stays inside
        // the bound because nothing cancels.
        assert_eq!(
            laws::all_laws_hold(
                &FloatSum(1.234_567_89e9),
                &FloatSum(9.876_543_21e3),
                &FloatSum(4.2e-1),
            ),
            Ok(())
        );
    }

    /// The stated `SUM_REL_EPSILON` precondition is real, not decorative.
    ///
    /// Mixed-sign summands blow the bound completely. Pinning that here keeps
    /// the constant's doc comment honest: a future signed quantity that adopts
    /// this epsilon without re-deriving it is making an unsound claim.
    #[test]
    fn float_sum_leaves_its_bound_under_catastrophic_cancellation() {
        assert!(!laws::all_orders_agree(
            &FloatSum(1e16),
            &FloatSum(1.0),
            &FloatSum(-1e16),
        ));
    }

    #[test]
    fn the_laws_reject_a_fold_with_no_two_sided_identity() {
        // Subtraction has only a right identity, so identity fails first.
        assert_eq!(
            laws::all_laws_hold(&Broken(1), &Broken(2), &Broken(3)),
            Err("identity")
        );
        assert!(!laws::identity_holds(&Broken(1)));
    }

    #[test]
    fn the_laws_reject_an_order_sensitive_fold() {
        let a = Concat(vec![1]);
        let b = Concat(vec![2]);
        let c = Concat(vec![3]);

        // Concatenation has a real identity and really does reassociate...
        assert!(laws::identity_holds(&a));
        assert!(laws::associativity_holds(&a, &b, &c));

        // ...but the worker-group reduction still depends on arrival order,
        // which is what disqualifies it. Associativity alone is not the law.
        assert!(!laws::commutativity_holds(&a, &b));
        assert!(!laws::all_orders_agree(&a, &b, &c));
        assert_eq!(laws::all_laws_hold(&a, &b, &c), Err("commutativity"));
    }

    #[test]
    fn agrees_within_handles_zero_and_non_finite_without_dividing_by_zero() {
        assert!(agrees_within(0.0, 0.0, 1e-9));
        assert!(!agrees_within(0.0, 1.0, 1e-9));
        assert!(agrees_within(f64::INFINITY, f64::INFINITY, 1e-9));
        assert!(!agrees_within(f64::NAN, f64::NAN, 1e-9));
        assert!(!agrees_within(f64::INFINITY, 1.0, 1e-9));
    }

    #[test]
    fn unmergeable_is_the_only_rule_that_cannot_cross_the_boundary() {
        assert!(!MergeRule::Unmergeable.is_mergeable());
        for rule in [
            MergeRule::ControllerProjection,
            MergeRule::SumByKey,
            MergeRule::UnionByDeviceKey,
            MergeRule::ApplyLocallyThenConcat,
        ] {
            assert!(rule.is_mergeable(), "{rule:?} must be mergeable");
        }
    }
}

/// One report quantity's declared behaviour at the worker-group boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantityMerge {
    /// Stable name of the quantity as it appears in the merged report.
    pub quantity: &'static str,
    /// The rule that governs it.
    pub rule: MergeRule,
    /// Whether the rule is implemented on the distributed path today.
    ///
    /// A declared-but-unimplemented rule is a *named* gap: the merged report
    /// omits the quantity and this table says which rule would close it and
    /// what that rule needs.
    pub implemented: bool,
    /// What the rule still needs, when `implemented` is false.
    pub blocked_on: Option<&'static str>,
}

/// Every quantity that crosses -- or fails to cross -- the worker-group boundary.
///
/// This table is the declaration of record: a declaration-only inventory
/// with no code consumer. The seven quantities it declares are enforced by the
/// merged-report assembly in `aiperf_engine::distributed::controller` and
/// `aiperf_engine::distributed::shard`, whose merge code cites each
/// rule name inline; `declaration_tests` below pins the table's own internal
/// consistency (unique quantity names, `implemented`/`blocked_on` opposition).
pub static QUANTITY_MERGES: &[QuantityMerge] = &[
    QuantityMerge {
        quantity: "record_distributions",
        rule: MergeRule::SumByKey,
        implemented: true,
        blocked_on: None,
    },
    QuantityMerge {
        quantity: "coordinator_metadata",
        rule: MergeRule::ControllerProjection,
        implemented: true,
        blocked_on: None,
    },
    QuantityMerge {
        quantity: "grouped_error_detail",
        rule: MergeRule::SumByKey,
        implemented: true,
        blocked_on: None,
    },
    QuantityMerge {
        quantity: "server_metrics",
        rule: MergeRule::Unmergeable,
        implemented: true,
        blocked_on: None,
    },
    QuantityMerge {
        quantity: "gpu_telemetry",
        rule: MergeRule::UnionByDeviceKey,
        implemented: true,
        blocked_on: None,
    },
    QuantityMerge {
        quantity: "network_rtt_adjustment",
        rule: MergeRule::ApplyLocallyThenConcat,
        implemented: true,
        blocked_on: None,
    },
    QuantityMerge {
        quantity: "injected_scalars",
        rule: MergeRule::ApplyLocallyThenConcat,
        implemented: true,
        blocked_on: None,
    },
];

#[cfg(test)]
mod declaration_tests {
    use super::*;

    /// Every quantity has a declared merge or is declared unmergeable.
    #[test]
    fn every_declared_quantity_names_a_rule_and_its_blocker() {
        assert!(!QUANTITY_MERGES.is_empty());
        let mut seen = std::collections::BTreeSet::new();
        for entry in QUANTITY_MERGES {
            assert!(
                seen.insert(entry.quantity),
                "{} is declared twice",
                entry.quantity
            );
            // An unimplemented rule must say what it is waiting on, or the
            // table degrades into the unexplained gap it replaced.
            assert_eq!(
                entry.implemented,
                entry.blocked_on.is_none(),
                "{}: `implemented` and `blocked_on` must be exact opposites",
                entry.quantity
            );
        }
    }

    /// Server metrics are the only genuinely unmergeable quantity.
    ///
    /// Every worker group scrapes the same `/metrics` endpoint, so any fold
    /// double-counts or dilutes. The fix is scraper ownership, not a rule.
    #[test]
    fn server_metrics_is_the_sole_unmergeable_quantity() {
        let unmergeable: Vec<&str> = QUANTITY_MERGES
            .iter()
            .filter(|entry| !entry.rule.is_mergeable())
            .map(|entry| entry.quantity)
            .collect();
        assert_eq!(unmergeable, vec!["server_metrics"]);
    }
}
