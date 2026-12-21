// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Original-turn prefix-cache facts and terminal-record totals for scheduled replay.

use std::collections::BTreeMap;
use std::sync::Arc;

use aiperf_core::model::metrics::captured::CapturedRecord;
use aiperf_core::model::metrics::outcome::Outcome;
use aiperf_core::model::report::metric_tag::MetricTagId;
use aiperf_workloads::agentx::metrics::TheoreticalPrefixCacheAccumulator;
use anyhow::{Context, Result, ensure};
use {
    aiperf_core::model::metrics::AccumulatorSummary, aiperf_core::model::metrics::MetricResult,
    aiperf_core::model::metrics::Phase, aiperf_core::model::metrics::RecordIngest,
};

use {
    aiperf_workloads::scheduling::agentic_tree::OriginalTurnPrefixBlocks,
    aiperf_workloads::scheduling::agentic_tree::TreeSpec,
};

/// Read-only index into the existing shared canonical source facts.
/// Only member names and tree positions are indexed; block vectors are not copied.
#[derive(Debug)]
pub struct PrefixCacheLookup {
    trees: Arc<Vec<TreeSpec>>,
    tree_by_member: BTreeMap<String, usize>,
}

impl PrefixCacheLookup {
    /// Index the caller's original shared tree facts without copying block vectors.
    pub fn from_trees(trees: Arc<Vec<TreeSpec>>) -> Result<Option<Arc<Self>>> {
        if trees.is_empty() {
            return Ok(None);
        }
        let mut tree_by_member = BTreeMap::new();
        for (tree_index, tree) in trees.iter().enumerate() {
            for member in tree.prefix_cache_blocks_by_member.keys() {
                ensure!(
                    tree_by_member.insert(member.clone(), tree_index).is_none(),
                    "prefix-cache source member belongs to more than one tree"
                );
            }
        }
        Ok(Some(Arc::new(Self {
            trees,
            tree_by_member,
        })))
    }

    fn blocks(&self, record: &RecordIngest) -> Option<OriginalTurnPrefixBlocks> {
        let member = record.conversation_id.as_ref()?;
        let tree = self.trees.get(*self.tree_by_member.get(member)?)?;
        let turn_index = usize::try_from(record.turn_index).ok()?;
        tree.prefix_cache_blocks_by_member
            .get(member)?
            .get(turn_index)
            .copied()
    }

    pub fn record_into(&self, totals: &mut PrefixCacheTotals, record: &RecordIngest) -> Result<()> {
        // The producer has classified empty responses and request errors before
        // this seam. HTTP status alone does not establish metric eligibility.
        // A loop scenario's load request is not measured, so it adds no blocks.
        if record.context_overflow_skip
            || record.outside_slice
            || !Outcome::of_record(record).is_success()
        {
            return Ok(());
        }
        if let Some(blocks) = self.blocks(record) {
            totals.add(record.phase, record.phase_index, blocks)?;
        }
        Ok(())
    }

    /// Retained-mode projection: no capture state is changed by a repeated query.
    pub fn retained_totals(&self, records: &[CapturedRecord]) -> Result<PrefixCacheTotals> {
        let mut totals = PrefixCacheTotals::default();
        for record in records {
            self.record_into(&mut totals, &record.ingest)?;
        }
        Ok(totals)
    }
}

/// Coarse export sections and authored bundles have independent accumulator views.
/// Authored indices are not fake phase keys in the coarse accumulator.
#[derive(Debug, Default)]
pub struct PrefixCacheTotals {
    coarse: TheoreticalPrefixCacheAccumulator,
    authored: BTreeMap<usize, TheoreticalPrefixCacheAccumulator>,
}

fn phase_key(phase: Phase) -> &'static str {
    match phase {
        Phase::Warmup => "warmup",
        Phase::Profiling => "profiling",
    }
}

fn checked_total(
    accumulator: Option<&TheoreticalPrefixCacheAccumulator>,
    phase: &str,
    additional: i64,
) -> Result<()> {
    let current = accumulator
        .and_then(|acc| acc.block_counts(Some(phase)))
        .map_or(0, |(_, total)| total);
    current
        .checked_add(additional)
        .context("theoretical prefix-cache total blocks exceed i64 for an export scope")?;
    Ok(())
}

fn check_merge(
    destination: Option<&TheoreticalPrefixCacheAccumulator>,
    source: &TheoreticalPrefixCacheAccumulator,
) -> Result<()> {
    for phase in ["warmup", "profiling"] {
        if let Some((_, total)) = source.block_counts(Some(phase)) {
            checked_total(destination, phase, total)?;
        }
    }
    Ok(())
}

fn merge_accumulator(
    destination: &mut TheoreticalPrefixCacheAccumulator,
    source: &TheoreticalPrefixCacheAccumulator,
) {
    for phase in ["warmup", "profiling"] {
        if let Some((hits, total)) = source.block_counts(Some(phase)) {
            destination.merge_phase_totals(phase, hits, total);
        }
    }
}

impl PrefixCacheTotals {
    fn add(
        &mut self,
        phase: Phase,
        authored_index: Option<usize>,
        blocks: OriginalTurnPrefixBlocks,
    ) -> Result<()> {
        if blocks.total_blocks <= 0 {
            return Ok(());
        }
        let key = phase_key(phase);
        // Preflight every published view BEFORE either is changed. The existing
        // accumulator clamps each hit into [0,total], so bounded positive total
        // addition also bounds the hit addition without changing source rules.
        checked_total(Some(&self.coarse), key, blocks.total_blocks)?;
        if let Some(index) = authored_index {
            checked_total(self.authored.get(&index), key, blocks.total_blocks)?;
        }
        self.coarse.add(key, blocks.hit_blocks, blocks.total_blocks);
        if let Some(index) = authored_index {
            self.authored.entry(index).or_default().add(
                key,
                blocks.hit_blocks,
                blocks.total_blocks,
            );
        }
        Ok(())
    }

    /// Merge exactly one finished pipeline's integer totals, with atomic preflight.
    pub fn merge(&mut self, other: &Self) -> Result<()> {
        check_merge(Some(&self.coarse), &other.coarse)?;
        for (index, source) in &other.authored {
            check_merge(self.authored.get(index), source)?;
        }
        merge_accumulator(&mut self.coarse, &other.coarse);
        for (index, source) in &other.authored {
            merge_accumulator(self.authored.entry(*index).or_default(), source);
        }
        Ok(())
    }

    /// Non-consuming folded-mode view. Repeated publication never resets totals.
    pub fn snapshot(&self) -> Result<Self> {
        let mut copy = Self::default();
        copy.merge(self)?;
        Ok(copy)
    }

    /// Project the original coarse-phase totals into the supplied summary.
    pub fn inject_summary(&self, phase: Phase, summary: &mut AccumulatorSummary) {
        inject(&self.coarse, phase, summary);
    }

    /// Project the original authored-phase totals without changing accumulation.
    pub fn inject_authored(&self, index: usize, phase: Phase, summary: &mut AccumulatorSummary) {
        if let Some(accumulator) = self.authored.get(&index) {
            inject(accumulator, phase, summary);
        }
    }
}

fn inject(
    accumulator: &TheoreticalPrefixCacheAccumulator,
    phase: Phase,
    summary: &mut AccumulatorSummary,
) {
    if let Some((hits, total)) = accumulator.block_counts(Some(phase_key(phase)))
        && let Some(result) =
            MetricResult::ratio(MetricTagId::TheoreticalPrefixCacheHit, hits, total)
    {
        summary.insert_result(result);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_results::metrics::MetricsAccumulator;
    use {aiperf_core::model::metrics::ExportContext, aiperf_core::model::metrics::MetricsConfig};

    fn lookup() -> Arc<PrefixCacheLookup> {
        let mut tree = aiperf_workloads::scheduling::agentic_tree::build_tree_specs(
            &aiperf_workloads::scheduling::agentic_tree::test_support::source_fixture(),
        )
        .unwrap()
        .remove(0);
        tree.prefix_cache_blocks_by_member = BTreeMap::from([
            (
                tree.root.clone(),
                vec![
                    OriginalTurnPrefixBlocks {
                        hit_blocks: 1,
                        total_blocks: 2,
                    },
                    OriginalTurnPrefixBlocks {
                        hit_blocks: 90,
                        total_blocks: 100,
                    },
                ],
            ),
            (
                "child".into(),
                vec![OriginalTurnPrefixBlocks {
                    hit_blocks: 4,
                    total_blocks: 5,
                }],
            ),
        ]);
        PrefixCacheLookup::from_trees(Arc::new(vec![tree]))
            .unwrap()
            .unwrap()
    }

    fn record(
        lookup: &PrefixCacheLookup,
        turn: u32,
        phase: Phase,
        index: Option<usize>,
    ) -> RecordIngest {
        let mut record = RecordIngest::minimal(1, 10, phase);
        record.conversation_id = Some(lookup.trees[0].root.clone());
        record.turn_index = turn;
        record.phase_index = index;
        record.first_token_ns = Some(2);
        record.last_content_ns = Some(3);
        record
    }

    fn empty_summary() -> AccumulatorSummary {
        MetricsAccumulator::with_config(MetricsConfig::default())
            .export_results(&ExportContext::phase(Phase::Profiling))
    }

    fn counts(totals: &PrefixCacheTotals, phase: Phase) -> Option<(i64, i64)> {
        totals.coarse.block_counts(Some(phase_key(phase)))
    }

    #[test]
    fn weighted_totals_keep_coarse_and_authored_holes_separate() {
        let source = lookup();
        let mut totals = PrefixCacheTotals::default();
        source
            .record_into(&mut totals, &record(&source, 0, Phase::Warmup, None))
            .unwrap();
        source
            .record_into(&mut totals, &record(&source, 0, Phase::Profiling, Some(2)))
            .unwrap();
        source
            .record_into(&mut totals, &record(&source, 1, Phase::Profiling, Some(7)))
            .unwrap();
        assert_eq!(counts(&totals, Phase::Warmup), Some((1, 2)));
        assert_eq!(counts(&totals, Phase::Profiling), Some((91, 102)));
        assert_eq!(
            totals.authored.keys().copied().collect::<Vec<_>>(),
            vec![2, 7]
        );
        assert_eq!(
            totals.authored[&2].block_counts(Some("profiling")),
            Some((1, 2))
        );
        assert_eq!(
            totals.authored[&7].block_counts(Some("profiling")),
            Some((90, 100))
        );
        let mut summary = empty_summary();
        totals.inject_summary(Phase::Profiling, &mut summary);
        assert_eq!(
            summary.finite_value(MetricTagId::TheoreticalPrefixCacheHit),
            Some(100.0 * 91.0 / 102.0)
        );
        let mut phase = empty_summary();
        totals.inject_authored(7, Phase::Profiling, &mut phase);
        assert_eq!(
            phase.finite_value(MetricTagId::TheoreticalPrefixCacheHit),
            Some(90.0)
        );
        let mut missing = empty_summary();
        totals.inject_authored(0, Phase::Profiling, &mut missing);
        assert_eq!(
            missing.finite_value(MetricTagId::TheoreticalPrefixCacheHit),
            None
        );
    }

    #[test]
    fn repeated_original_turn_counts_again_without_copying_source_vectors() {
        let source = lookup();
        let original = source.trees.clone();
        let first = record(&source, 1, Phase::Profiling, Some(0));
        let mut second = first.clone();
        second.correlation_id = "a-different-runtime-request".into();
        let mut totals = PrefixCacheTotals::default();
        source.record_into(&mut totals, &first).unwrap();
        source.record_into(&mut totals, &second).unwrap();
        assert_eq!(counts(&totals, Phase::Profiling), Some((180, 200)));
        assert!(Arc::ptr_eq(&source.trees, &original));
    }

    #[test]
    fn missing_coordinates_empty_errors_cancellation_and_skip_do_not_contribute() {
        let source = lookup();
        let good = record(&source, 0, Phase::Profiling, Some(0));
        let mut invalid = Vec::new();
        let mut absent = good.clone();
        absent.conversation_id = None;
        invalid.push(absent);
        let mut unknown = good.clone();
        unknown.conversation_id = Some("runtime-uuid-not-template".into());
        invalid.push(unknown);
        let mut outside = good.clone();
        outside.turn_index = u32::MAX;
        invalid.push(outside);
        let mut failed = good.clone();
        failed.errored = true;
        invalid.push(failed);
        let mut canceled = good.clone();
        canceled.canceled = true;
        invalid.push(canceled);
        let mut skipped = good.clone();
        skipped.context_overflow_skip = true;
        invalid.push(skipped);
        let mut empty = good.clone();
        empty.first_token_ns = None;
        empty.last_content_ns = None;
        invalid.push(empty);
        // A loop scenario's load request is not measured.
        let mut load = good.clone();
        load.outside_slice = true;
        invalid.push(load);
        let mut totals = PrefixCacheTotals::default();
        for record in invalid {
            source.record_into(&mut totals, &record).unwrap();
        }
        assert_eq!(counts(&totals, Phase::Profiling), None);
        assert!(totals.authored.is_empty());
        assert!(
            PrefixCacheLookup::from_trees(Arc::new(Vec::new()))
                .unwrap()
                .is_none()
        );
    }

    /// A contentless reply to a one-token priming request is a valid answer,
    /// so it counts like any other successful warmup request.
    #[test]
    fn contentless_one_token_primer_contributes() {
        let source = lookup();
        let mut primer = record(&source, 0, Phase::Warmup, None);
        primer.first_token_ns = None;
        primer.last_content_ns = None;
        primer.asked_for_one_token = true;
        let mut totals = PrefixCacheTotals::default();
        source.record_into(&mut totals, &primer).unwrap();
        assert_eq!(counts(&totals, Phase::Warmup), Some((1, 2)));
    }

    #[test]
    fn source_pairs_clamp_before_summing_and_nonpositive_totals_stay_absent() {
        let mut totals = PrefixCacheTotals::default();
        for (hits, total) in [(-4, 2), (90, 3), (8, 0), (4, -2)] {
            totals
                .add(
                    Phase::Profiling,
                    Some(0),
                    OriginalTurnPrefixBlocks {
                        hit_blocks: hits,
                        total_blocks: total,
                    },
                )
                .unwrap();
        }
        assert_eq!(counts(&totals, Phase::Profiling), Some((3, 5)));
        assert_eq!(
            totals.authored[&0].block_counts(Some("profiling")),
            Some((3, 5))
        );
    }

    fn captured(ingest: RecordIngest, ordinal: usize) -> CapturedRecord {
        CapturedRecord {
            uuid: uuid::Uuid::from_u128(ordinal as u128 + 1),
            x_correlation_id: format!("runtime-session-{ordinal}"),
            output: Default::default(),
            raw: None,
            ingest,
        }
    }

    #[test]
    fn capture_queries_are_repeatable_and_fold_and_retained_do_not_double_count() {
        use crate::capture::execute::capture::RunCapture;
        use crate::capture::execute::capture_service::RunCapturePolicy;
        use aiperf_core::clock::SimClock;
        use std::rc::Rc;

        let source = lookup();
        let rows = [
            record(&source, 0, Phase::Warmup, None),
            record(&source, 0, Phase::Profiling, Some(2)),
            record(&source, 1, Phase::Profiling, Some(2)),
            record(&source, 0, Phase::Profiling, Some(7)),
        ];
        for folded in [false, true] {
            let capture = RunCapture::from_policy(
                Rc::new(SimClock::new()),
                0,
                MetricsConfig::default(),
                RunCapturePolicy {
                    is_raw_enabled: false,
                    needs_live_record: false,
                    needs_adaptive_record: false,
                    is_exact_fold: folded,
                    drops_agentic_overflow_records: false,
                },
                Rc::new(aiperf_core::model::distributed::issuance::DirectIssuanceAuthority::new()),
                Default::default(),
            )
            .with_prefix_cache_lookup(Some(source.clone()));
            let records = rows
                .iter()
                .cloned()
                .enumerate()
                .map(|(ordinal, ingest)| captured(ingest, ordinal))
                .collect::<Vec<_>>();
            if folded {
                for (ordinal, row) in records.iter().enumerate() {
                    capture
                        .fold_record(
                            row.ingest.clone(),
                            row.uuid,
                            &row.x_correlation_id,
                            row.ingest.phase,
                            row.ingest.phase_index,
                            None,
                            None,
                            None,
                            0,
                            None,
                            Some(ordinal),
                        )
                        .unwrap();
                }
            }
            for _ in 0..2 {
                // Deliberately pass the same full records even under fold: the
                // fold branch must never re-ingest these as retained successes.
                let result = capture.prefix_cache_totals(&records).unwrap();
                assert_eq!(counts(&result, Phase::Warmup), Some((1, 2)));
                assert_eq!(counts(&result, Phase::Profiling), Some((92, 104)));
                assert_eq!(
                    result.authored[&2].block_counts(Some("profiling")),
                    Some((91, 102))
                );
                assert_eq!(
                    result.authored[&7].block_counts(Some("profiling")),
                    Some((1, 2))
                );
            }
        }
    }

    #[test]
    fn add_and_merge_check_totals_before_any_published_view_mutates() {
        let mut totals = PrefixCacheTotals::default();
        totals
            .add(
                Phase::Profiling,
                Some(7),
                OriginalTurnPrefixBlocks {
                    hit_blocks: i64::MAX,
                    total_blocks: i64::MAX,
                },
            )
            .unwrap();
        assert!(
            totals
                .add(
                    Phase::Profiling,
                    Some(2),
                    OriginalTurnPrefixBlocks {
                        hit_blocks: 1,
                        total_blocks: 1
                    }
                )
                .is_err()
        );
        assert_eq!(
            counts(&totals, Phase::Profiling),
            Some((i64::MAX, i64::MAX))
        );
        assert!(!totals.authored.contains_key(&2));
        let mut additional = PrefixCacheTotals::default();
        additional
            .add(
                Phase::Warmup,
                None,
                OriginalTurnPrefixBlocks {
                    hit_blocks: 1,
                    total_blocks: 2,
                },
            )
            .unwrap();
        additional
            .add(
                Phase::Profiling,
                Some(2),
                OriginalTurnPrefixBlocks {
                    hit_blocks: 1,
                    total_blocks: 1,
                },
            )
            .unwrap();
        assert!(totals.merge(&additional).is_err());
        assert_eq!(counts(&totals, Phase::Warmup), None);
        assert!(!totals.authored.contains_key(&2));
        let snapshot = totals.snapshot().unwrap();
        assert_eq!(
            counts(&snapshot, Phase::Profiling),
            Some((i64::MAX, i64::MAX))
        );
    }

    #[test]
    fn actual_shard_outcome_merge_adds_integer_views_once() {
        use {
            crate::capture::execute::capture_service::processors::ScheduledShardOutcome,
            crate::capture::execute::capture_service::processors::ShardRecords,
        };
        let source = lookup();
        let rows = [
            captured(record(&source, 0, Phase::Profiling, Some(2)), 0),
            captured(record(&source, 1, Phase::Profiling, Some(7)), 1),
        ];
        let mut combined = ScheduledShardOutcome {
            prefix_cache_totals: source.retained_totals(&rows[..1]).unwrap(),
            records: ShardRecords::Retained(rows[..1].to_vec()),
            ..Default::default()
        };
        combined
            .absorb(ScheduledShardOutcome {
                prefix_cache_totals: source.retained_totals(&rows[1..]).unwrap(),
                records: ShardRecords::Retained(rows[1..].to_vec()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(
            counts(&combined.prefix_cache_totals, Phase::Profiling),
            Some((91, 102))
        );
        assert_eq!(
            combined.prefix_cache_totals.authored[&2].block_counts(Some("profiling")),
            Some((1, 2))
        );
        assert_eq!(
            combined.prefix_cache_totals.authored[&7].block_counts(Some("profiling")),
            Some((90, 100))
        );
    }
}
