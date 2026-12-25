// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Accuracy accumulation and analysis over the same phase and time windows as
//! performance metrics.

pub(crate) use crate::model::report::accuracy_output::AccuracyAnalysis;
pub(crate) use crate::model::report::accuracy_output::AccuracyAtLoad;
pub(crate) use crate::model::report::accuracy_output::AccuracyRollup;
pub(crate) use crate::model::report::accuracy_output::AccuracySummary;
pub(crate) use crate::model::report::accuracy_output::CorrelationId;
pub(crate) use crate::model::report::accuracy_output::TaskId;
pub(crate) use crate::model::report::accuracy_output::wilson_interval;

use crate::model::metrics::{AccumulatorSummary, ExportContext, Phase};
use crate::model::report::metric_tag::MetricTagId;
use petgraph::algo::toposort;
use petgraph::graphmap::DiGraphMap;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use std::any::Any;
use std::collections::{BTreeMap, BTreeSet};

/// The single threshold used when a grader reports a score instead of a boolean.
pub const LIGHTEVAL_CORRECTNESS_THRESHOLD: f64 = 0.5;

/// Full grading result retained for per-record export and aggregation.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct GradingResult {
    /// Whether the answer is correct under the shared accuracy policy.
    pub correct: bool,
    /// Whether the grader had to fall through to an unparsed/fallback path.
    pub unparsed: bool,
    /// Optional grader confidence.
    pub confidence: Option<f64>,
    /// Extracted answer text.
    pub extracted: Option<String>,
    /// Public ground-truth answer when the canonical evaluator elects to disclose it.
    pub ground_truth: Option<String>,
    /// Optional grader reasoning retained for per-record output.
    pub reasoning: Option<String>,
}

// Artifact JSON omits absent fields; positional binary custody must emit every slot.
impl serde::Serialize for GradingResult {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let human = serializer.is_human_readable();
        let omitted = usize::from(self.confidence.is_none())
            + usize::from(self.extracted.is_none())
            + usize::from(self.ground_truth.is_none())
            + usize::from(self.reasoning.is_none());
        let mut state =
            serializer.serialize_struct("GradingResult", if human { 6 - omitted } else { 6 })?;
        state.serialize_field("correct", &self.correct)?;
        state.serialize_field("unparsed", &self.unparsed)?;
        if !human || self.confidence.is_some() {
            state.serialize_field("confidence", &self.confidence)?;
        }
        if !human || self.extracted.is_some() {
            state.serialize_field("extracted", &self.extracted)?;
        }
        if !human || self.ground_truth.is_some() {
            state.serialize_field("ground_truth", &self.ground_truth)?;
        }
        if !human || self.reasoning.is_some() {
            state.serialize_field("reasoning", &self.reasoning)?;
        }
        state.end()
    }
}

impl GradingResult {
    /// Builds a grading result from a lighteval-style numeric score.
    pub fn from_score(score: f64, unparsed: bool, ground_truth: impl Into<String>) -> Self {
        Self {
            // A score must be strictly greater than 0.5 to count as correct.
            // Keeping that boundary here makes every native score consumer share
            // one policy.
            correct: score.is_finite() && score > LIGHTEVAL_CORRECTNESS_THRESHOLD,
            unparsed,
            confidence: score.is_finite().then_some(score),
            extracted: None,
            ground_truth: Some(ground_truth.into()),
            reasoning: None,
        }
    }
}

/// One graded response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AccuracyRecord {
    /// Real per-request correlation id from the scheduling/dataset seam.
    pub correlation_id: CorrelationId,
    /// Accuracy task id.
    pub task: TaskId,
    /// Warmup/profiling phase.
    pub phase: Phase,
    /// Request start timestamp in nanoseconds.
    pub start_ns: i64,
    /// Request end timestamp in nanoseconds.
    pub end_ns: i64,
    /// Full grading result.
    pub result: GradingResult,
}

/// Finalized grading custody shipped by one distributed worker group.
/// No evaluator handles or private grading truth cross this boundary.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AccuracyPartition {
    /// Graded response records, keyed by their globally unique request ids.
    pub records: Vec<AccuracyRecord>,
    /// Native accuracy artifact rows; absent for strict-wire evaluators.
    pub export_records: Option<Vec<crate::model::report::accuracy_output::AccuracyExportRecord>>,
    /// Loaded task universe, including tasks with no dispatched responses.
    pub tasks: BTreeSet<TaskId>,
    /// Canonical evaluator and immutable dataset provenance.
    pub evaluator: crate::model::report::report_output::EvaluatorReportInfo,
    /// UTC authority for rebasing worker-local record timestamps.
    pub run_origin_utc_ns: Option<i64>,
}

/// Rejected accuracy-record reasons.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum AccuracyRecordError {
    /// Correlation ids are required for typed request/evaluator association.
    #[error("accuracy correlation id must not be empty")]
    EmptyCorrelationId,
    /// Task ids are required for per-task rollups.
    #[error("accuracy task id must not be empty")]
    EmptyTaskId,
    /// The record's terminal timestamp precedes its start timestamp.
    #[error("accuracy record end_ns ({end_ns}) precedes start_ns ({start_ns})")]
    InvalidInterval {
        /// Request start timestamp.
        start_ns: i64,
        /// Request terminal timestamp.
        end_ns: i64,
    },
    /// A correlation id may identify exactly one graded response.
    #[error("duplicate accuracy correlation id {:?}", .0.as_str())]
    DuplicateCorrelationId(CorrelationId),
    /// Confidence values must be finite probabilities.
    #[error("accuracy confidence must be finite and within 0..=1, received {0}")]
    InvalidConfidence(f64),
}

#[derive(Debug, Default)]
struct AccuracyColumns {
    correlation_ids: Vec<CorrelationId>,
    phases: Vec<Phase>,
    start_ns: Vec<i64>,
    end_ns: Vec<i64>,
    correct: Vec<bool>,
    unparsed: Vec<bool>,
    confidence: Vec<Option<f64>>,
    extracted: Vec<Option<String>>,
    ground_truth: Vec<Option<String>>,
    reasoning: Vec<Option<String>>,
}

impl AccuracyColumns {
    fn len(&self) -> usize {
        self.correlation_ids.len()
    }

    fn push(&mut self, record: AccuracyRecord) -> usize {
        let index = self.len();
        self.correlation_ids.push(record.correlation_id);
        self.phases.push(record.phase);
        self.start_ns.push(record.start_ns);
        self.end_ns.push(record.end_ns);
        self.correct.push(record.result.correct);
        self.unparsed.push(record.result.unparsed);
        self.confidence.push(record.result.confidence);
        self.extracted.push(record.result.extracted);
        self.ground_truth.push(record.result.ground_truth);
        self.reasoning.push(record.result.reasoning);
        debug_assert!(self.columns_have_equal_length());
        index
    }

    fn columns_have_equal_length(&self) -> bool {
        let len = self.len();
        self.phases.len() == len
            && self.start_ns.len() == len
            && self.end_ns.len() == len
            && self.correct.len() == len
            && self.unparsed.len() == len
            && self.confidence.len() == len
            && self.extracted.len() == len
            && self.ground_truth.len() == len
            && self.reasoning.len() == len
    }

    fn record(&self, task: &TaskId, index: usize) -> AccuracyRecord {
        AccuracyRecord {
            correlation_id: self.correlation_ids[index].clone(),
            task: task.clone(),
            phase: self.phases[index],
            start_ns: self.start_ns[index],
            end_ns: self.end_ns[index],
            result: GradingResult {
                correct: self.correct[index],
                unparsed: self.unparsed[index],
                confidence: self.confidence[index],
                extracted: self.extracted[index].clone(),
                ground_truth: self.ground_truth[index].clone(),
                reasoning: self.reasoning[index].clone(),
            },
        }
    }
}

/// Columnar accuracy accumulator.
#[derive(Debug, Default)]
pub struct AccuracyAccumulator {
    tasks: BTreeMap<TaskId, AccuracyColumns>,
    insertion_order: Vec<(TaskId, usize)>,
    by_corr: FxHashMap<CorrelationId, (TaskId, usize)>,
    /// Resolved task universe: every task label the loaded benchmark dataset
    /// carries, registered before grading. Records still bucket by their own
    /// `task`; the universe only zero-fills a `per_task` rollup for a task with
    /// no records in scope, so a task starved by the sequential prefix take
    /// (e.g. `--num-requests` below a category-blocked benchmark's first block)
    /// stays visible as an explicit 0/0/N-A row instead of vanishing.
    /// Mirrors the pinned oracle's open fix ai-dynamo/aiperf#1357
    /// (`AccuracyAccumulator.on_dataset_configured` over
    /// `DatasetMetadata.conversations[].accuracy_task` + the `_build_summary`
    /// zero-fill), keyed on resolved labels rather than the raw
    /// `--accuracy-tasks` authoring.
    task_universe: BTreeSet<TaskId>,
}

impl AccuracyAccumulator {
    /// Builds an empty accumulator.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers the resolved task universe from the full (pre-dispatch)
    /// dataset. Callers pass the benchmark's per-problem labels, never the raw
    /// task filter, so aliased or sentinel (`all`) authoring cannot create
    /// phantom rows. Idempotent; later registrations union into the set.
    pub fn note_task_universe(&mut self, tasks: impl IntoIterator<Item = TaskId>) {
        self.task_universe.extend(tasks);
    }

    /// Number of accumulated responses.
    pub fn len(&self) -> usize {
        self.insertion_order.len()
    }

    /// Returns true when no responses have been accumulated.
    pub fn is_empty(&self) -> bool {
        self.insertion_order.is_empty()
    }

    /// Adds one validated graded response.
    pub fn process_record(&mut self, record: AccuracyRecord) -> Result<(), AccuracyRecordError> {
        validate_record(&record)?;
        if self.by_corr.contains_key(&record.correlation_id) {
            return Err(AccuracyRecordError::DuplicateCorrelationId(
                record.correlation_id,
            ));
        }
        let correlation_id = record.correlation_id.clone();
        let task = record.task.clone();
        let index = self.tasks.entry(task.clone()).or_default().push(record);
        self.by_corr.insert(correlation_id, (task.clone(), index));
        self.insertion_order.push((task, index));
        Ok(())
    }

    /// Returns a cloned record by correlation id.
    #[cfg(any(test, feature = "test-util"))]
    pub fn record_for(&self, correlation_id: &CorrelationId) -> Option<AccuracyRecord> {
        self.by_corr.get(correlation_id).and_then(|(task, index)| {
            self.tasks
                .get(task)
                .map(|columns| columns.record(task, *index))
        })
    }

    /// Returns all records in insertion order for typed per-record export.
    pub fn records(&self) -> Vec<AccuracyRecord> {
        self.insertion_order
            .iter()
            .map(|(task, index)| self.tasks[task].record(task, *index))
            .collect()
    }

    /// Merges another per-worker accumulator without partially mutating on a
    /// duplicate correlation id.
    #[cfg(any(test, feature = "test-util"))]
    pub fn try_merge(&mut self, other: Self) -> Result<(), AccuracyRecordError> {
        if let Some(duplicate) = other
            .by_corr
            .keys()
            .find(|correlation_id| self.by_corr.contains_key(*correlation_id))
        {
            return Err(AccuracyRecordError::DuplicateCorrelationId(
                duplicate.clone(),
            ));
        }
        for record in other.records() {
            self.process_record(record)?;
        }
        Ok(())
    }

    /// Builds the insertion-order mask for records whose projected request end
    /// (`end_ns`) falls in the half-open range `[start_ns, end_ns)`.
    ///
    /// The producer uses the last retained raw response, falling back to last
    /// content and then transport termination when that timing is absent.
    ///
    /// Matches Python `AccuracyAccumulator.query_time_range`, which filters a single
    /// `timestamp_ns` field populated from `metadata.request_end_ns` — i.e. the same
    /// completion instant as this record's `end_ns`. Only the completion timestamp is
    /// tested; the record's `start_ns` is irrelevant, and a record ending exactly at
    /// `end_ns` is excluded (half-open upper bound), consistent with every
    /// sibling accumulator's `query_time_range` (`MetricsAccumulator`,
    /// `GpuTelemetryAccumulator`, `ServerMetricsAccumulator`,
    /// `NetworkLatencyAccumulator`), which all filter a single timestamp with
    /// the same half-open semantics.
    pub fn query_time_range(&self, start_ns: i64, end_ns: i64) -> Vec<bool> {
        self.insertion_order
            .iter()
            .map(|(task, index)| {
                let columns = &self.tasks[task];
                let completed_ns = columns.end_ns[*index];
                completed_ns >= start_ns && completed_ns < end_ns
            })
            .collect()
    }

    /// Exports a summary for a phase/time context.
    pub fn export_results(&self, ctx: ExportContext) -> AccuracySummary {
        self.compute_results_for_context(ctx)
    }

    fn compute_results_for_context(&self, ctx: ExportContext) -> AccuracySummary {
        let mut overall = RollupBuilder::default();
        let mut per_task = BTreeMap::<TaskId, RollupBuilder>::new();
        for (task, columns) in &self.tasks {
            for index in 0..columns.len() {
                if !ctx.contains_completion(columns.phases[index], columns.end_ns[index]) {
                    continue;
                }
                overall.push_values(
                    columns.correct[index],
                    columns.unparsed[index],
                    columns.confidence[index],
                );
                per_task.entry(task.clone()).or_default().push_values(
                    columns.correct[index],
                    columns.unparsed[index],
                    columns.confidence[index],
                );
            }
        }
        // Zero-fill the registered task universe: an empty builder finishes as
        // a zero-count rollup with absent rates, which exporters render as
        // `N/A`/blank rather than a misleading 0%. The overall rollup is
        // computed from records only and never sees the universe.
        for task in &self.task_universe {
            per_task.entry(task.clone()).or_default();
        }
        AccuracySummary {
            overall: overall.finish(),
            per_task: per_task
                .into_iter()
                .map(|(task, builder)| (task, builder.finish()))
                .collect(),
        }
    }
}

fn validate_record(record: &AccuracyRecord) -> Result<(), AccuracyRecordError> {
    if record.correlation_id.as_str().trim().is_empty() {
        return Err(AccuracyRecordError::EmptyCorrelationId);
    }
    if record.task.as_str().trim().is_empty() {
        return Err(AccuracyRecordError::EmptyTaskId);
    }
    if record.end_ns < record.start_ns {
        return Err(AccuracyRecordError::InvalidInterval {
            start_ns: record.start_ns,
            end_ns: record.end_ns,
        });
    }
    if let Some(confidence) = record.result.confidence
        && (!confidence.is_finite() || !(0.0..=1.0).contains(&confidence))
    {
        return Err(AccuracyRecordError::InvalidConfidence(confidence));
    }
    Ok(())
}

#[derive(Debug, Default)]
struct RollupBuilder {
    n: usize,
    correct_count: usize,
    unparsed_count: usize,
    confidence_sum: f64,
    confidence_count: usize,
}

impl RollupBuilder {
    fn push_values(&mut self, correct: bool, unparsed: bool, confidence: Option<f64>) {
        self.n += 1;
        self.correct_count += usize::from(correct);
        self.unparsed_count += usize::from(unparsed);
        if let Some(confidence) = confidence {
            self.confidence_sum += confidence;
            self.confidence_count += 1;
        }
    }

    fn finish(self) -> AccuracyRollup {
        if self.n == 0 {
            return AccuracyRollup::default();
        }
        let accuracy = self.correct_count as f64 / self.n as f64;
        AccuracyRollup {
            n: self.n,
            correct_count: self.correct_count,
            unparsed_count: self.unparsed_count,
            accuracy: Some(accuracy),
            unparsed_rate: Some(self.unparsed_count as f64 / self.n as f64),
            mean_confidence: (self.confidence_count > 0)
                .then_some(self.confidence_sum / self.confidence_count as f64),
            ci: Some(wilson_interval(self.correct_count as u64, self.n as u64)),
        }
    }
}

/// Accumulator identities available to analyzers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum AccumulatorType {
    /// Accuracy accumulator output.
    Accuracy,
    /// Metrics accumulator output.
    MetricResults,
    /// GPU/energy telemetry output.
    GpuTelemetry,
}

/// Analyzer output identities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum AnalyzerType {
    /// Accuracy results analyzer.
    AccuracyResults,
}

/// Type-erased output context passed to analyzers.
#[derive(Default)]
pub struct SummaryContext {
    accumulator_outputs: FxHashMap<AccumulatorType, Box<dyn Any>>,
    analyzer_outputs: FxHashMap<AnalyzerType, Box<dyn Any>>,
}

impl SummaryContext {
    /// Builds an empty context.
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts an accumulator output.
    pub fn insert_accumulator<T: Any>(&mut self, kind: AccumulatorType, output: T) {
        self.accumulator_outputs.insert(kind, Box::new(output));
    }

    /// Inserts an analyzer output.
    pub fn insert_analyzer<T: Any>(&mut self, kind: AnalyzerType, output: T) {
        self.analyzer_outputs.insert(kind, Box::new(output));
    }

    /// Gets an accumulator output by type.
    pub fn get_accumulator<T: Any>(&self, kind: AccumulatorType) -> Option<&T> {
        self.accumulator_outputs
            .get(&kind)
            .and_then(|output| output.downcast_ref::<T>())
    }

    /// Gets an analyzer output by type.
    pub fn get_analyzer<T: Any>(&self, kind: AnalyzerType) -> Option<&T> {
        self.analyzer_outputs
            .get(&kind)
            .and_then(|output| output.downcast_ref::<T>())
    }

    fn has_accumulator(&self, kind: AccumulatorType) -> bool {
        self.accumulator_outputs.contains_key(&kind)
    }

    fn has_analyzer(&self, kind: AnalyzerType) -> bool {
        self.analyzer_outputs.contains_key(&kind)
    }
}

/// Analyzer trait with real dependency declarations.
pub trait Analyzer {
    /// Typed analyzer output.
    type Output: Clone + 'static;

    /// Analyzer identity.
    const TYPE: AnalyzerType;
    /// Required accumulator outputs.
    const REQUIRED: &'static [AccumulatorType];
    /// Optional accumulator outputs.
    const OPTIONAL: &'static [AccumulatorType];
    /// Required analyzer outputs.
    const REQUIRED_ANALYZERS: &'static [AnalyzerType] = &[];

    /// Summarizes from the context.
    fn summarize(&self, ctx: &SummaryContext) -> Option<Self::Output>;
}

trait ErasedAnalyzer {
    fn ty(&self) -> AnalyzerType;
    fn required_accumulators(&self) -> &'static [AccumulatorType];
    fn required_analyzers(&self) -> &'static [AnalyzerType];
    fn summarize_into(&self, ctx: &mut SummaryContext) -> bool;
}

impl<T> ErasedAnalyzer for T
where
    T: Analyzer,
{
    fn ty(&self) -> AnalyzerType {
        T::TYPE
    }

    fn required_accumulators(&self) -> &'static [AccumulatorType] {
        T::REQUIRED
    }

    fn required_analyzers(&self) -> &'static [AnalyzerType] {
        T::REQUIRED_ANALYZERS
    }

    fn summarize_into(&self, ctx: &mut SummaryContext) -> bool {
        if let Some(output) = self.summarize(ctx) {
            ctx.insert_analyzer(T::TYPE, output);
            true
        } else {
            false
        }
    }
}

/// Runs analyzers in dependency order, skipping missing required accumulators.
pub struct AnalyzerRunner {
    analyzers: Vec<Box<dyn ErasedAnalyzer>>,
}

impl AnalyzerRunner {
    /// Builds an empty analyzer runner.
    pub fn new() -> Self {
        Self {
            analyzers: Vec::new(),
        }
    }

    /// Adds an analyzer.
    pub fn push<A: Analyzer + 'static>(&mut self, analyzer: A) {
        self.analyzers.push(Box::new(analyzer));
    }

    /// Runs analyzers and returns the outputs in the context.
    pub fn run(&self, ctx: &mut SummaryContext) -> Result<Vec<AnalyzerType>, AnalyzerRunError> {
        let mut by_type = FxHashMap::<AnalyzerType, usize>::default();
        for (index, analyzer) in self.analyzers.iter().enumerate() {
            if by_type.insert(analyzer.ty(), index).is_some() {
                return Err(AnalyzerRunError::DuplicateAnalyzer {
                    analyzer: analyzer.ty(),
                });
            }
        }
        let mut graph = DiGraphMap::<AnalyzerType, ()>::new();
        for analyzer in &self.analyzers {
            graph.add_node(analyzer.ty());
            for dep in analyzer.required_analyzers() {
                if !by_type.contains_key(dep) {
                    return Err(AnalyzerRunError::MissingAnalyzerDependency {
                        analyzer: analyzer.ty(),
                        dependency: *dep,
                    });
                }
                graph.add_edge(*dep, analyzer.ty(), ());
            }
        }
        let order = toposort(&graph, None).map_err(|cycle| AnalyzerRunError::Cycle {
            analyzer: cycle.node_id(),
        })?;
        let mut ran = Vec::new();
        for analyzer_type in order {
            let analyzer = &self.analyzers[by_type[&analyzer_type]];
            if analyzer
                .required_accumulators()
                .iter()
                .all(|required| ctx.has_accumulator(*required))
                && analyzer
                    .required_analyzers()
                    .iter()
                    .all(|required| ctx.has_analyzer(*required))
                && analyzer.summarize_into(ctx)
            {
                ran.push(analyzer_type);
            }
        }
        Ok(ran)
    }
}

impl Default for AnalyzerRunner {
    fn default() -> Self {
        Self::new()
    }
}

/// Analyzer dependency execution errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum AnalyzerRunError {
    /// An analyzer identity was registered more than once.
    #[error("analyzer {analyzer:?} was registered more than once")]
    DuplicateAnalyzer {
        /// Duplicate analyzer identity.
        analyzer: AnalyzerType,
    },
    /// A required analyzer dependency is not registered.
    #[error("analyzer {analyzer:?} requires unregistered analyzer {dependency:?}")]
    MissingAnalyzerDependency {
        /// Analyzer that declared the dependency.
        analyzer: AnalyzerType,
        /// Missing dependency.
        dependency: AnalyzerType,
    },
    /// Analyzer dependency graph has a cycle.
    #[error("analyzer dependency cycle contains {analyzer:?}")]
    Cycle {
        /// Analyzer in the cycle.
        analyzer: AnalyzerType,
    },
}

/// Optional energy telemetry summary used for accuracy-per-energy joins.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnergyEfficiencySummary {
    /// Total energy in joules over the summary window.
    pub total_energy_j: f64,
}

/// Analyzer that turns an accuracy summary into report-ready analysis.
#[derive(Debug, Default)]
pub struct AccuracyResultsAnalyzer;

impl Analyzer for AccuracyResultsAnalyzer {
    type Output = AccuracyAnalysis;

    const TYPE: AnalyzerType = AnalyzerType::AccuracyResults;
    const REQUIRED: &'static [AccumulatorType] = &[AccumulatorType::Accuracy];
    const OPTIONAL: &'static [AccumulatorType] = &[
        AccumulatorType::MetricResults,
        AccumulatorType::GpuTelemetry,
    ];

    fn summarize(&self, ctx: &SummaryContext) -> Option<Self::Output> {
        let acc = ctx.get_accumulator::<AccuracySummary>(AccumulatorType::Accuracy)?;
        let metrics = ctx.get_accumulator::<AccumulatorSummary>(AccumulatorType::MetricResults);
        let energy = ctx.get_accumulator::<EnergyEfficiencySummary>(AccumulatorType::GpuTelemetry);
        Some(AccuracyAnalysis {
            summary: acc.clone(),
            accuracy_at_load: metrics.map(|summary| quality_vs_throughput(acc, summary)),
            correct_answers_per_kwh: energy.and_then(|summary| {
                safe_div(acc.correct_count() as f64, summary.total_energy_j / 3.6e6)
            }),
        })
    }
}

fn quality_vs_throughput(acc: &AccuracySummary, metrics: &AccumulatorSummary) -> AccuracyAtLoad {
    let goodput = metrics.finite_value(MetricTagId::Goodput);
    let request_throughput = metrics.finite_value(MetricTagId::RequestThroughput);
    let throughput = goodput.or(request_throughput);
    AccuracyAtLoad {
        accuracy: acc.overall.accuracy,
        goodput,
        request_throughput,
        correct_answers_per_second: acc
            .overall
            .accuracy
            .zip(throughput)
            .map(|(accuracy, tps)| accuracy * tps),
    }
}

fn safe_div(numerator: f64, denominator: f64) -> Option<f64> {
    (numerator.is_finite() && denominator.is_finite() && denominator > 0.0)
        .then_some(numerator / denominator)
}

#[cfg(test)]
mod tests {
    use super::{
        AccumulatorType, AccuracyAccumulator, AccuracyRecord, AccuracyRecordError,
        AccuracyResultsAnalyzer, AnalyzerRunError, AnalyzerRunner, AnalyzerType, CorrelationId,
        EnergyEfficiencySummary, GradingResult, LIGHTEVAL_CORRECTNESS_THRESHOLD, SummaryContext,
        TaskId,
    };
    use crate::model::metrics::{AccumulatorSummary, ExportContext, Phase};
    use crate::model::report::metric_tag::MetricTagId;

    fn record(
        id: &str,
        task: &str,
        phase: Phase,
        start_ns: i64,
        end_ns: i64,
        correct: bool,
        unparsed: bool,
    ) -> AccuracyRecord {
        AccuracyRecord {
            correlation_id: CorrelationId::from(id),
            task: TaskId::from(task),
            phase,
            start_ns,
            end_ns,
            result: GradingResult {
                correct,
                unparsed,
                confidence: Some(if correct { 0.9 } else { 0.25 }),
                extracted: Some("answer".to_string()),
                ground_truth: Some("answer".to_string()),
                reasoning: Some("checked".to_string()),
            },
        }
    }

    #[test]
    fn score_policy_has_single_threshold() {
        assert!(
            !GradingResult::from_score(LIGHTEVAL_CORRECTNESS_THRESHOLD - 0.01, false, "x").correct
        );
        assert!(!GradingResult::from_score(LIGHTEVAL_CORRECTNESS_THRESHOLD, false, "x").correct);
        assert!(
            GradingResult::from_score(LIGHTEVAL_CORRECTNESS_THRESHOLD + f64::EPSILON, false, "x")
                .correct
        );
    }

    #[test]
    fn accumulator_summarizes_overall_per_task_phase_and_time() {
        let mut acc = AccuracyAccumulator::new();
        acc.process_record(record("r1", "math", Phase::Warmup, 0, 10, true, false))
            .unwrap();
        acc.process_record(record("r2", "math", Phase::Profiling, 10, 20, false, true))
            .unwrap();
        acc.process_record(record("r3", "chem", Phase::Profiling, 20, 30, true, false))
            .unwrap();

        assert_eq!(
            acc.record_for(&CorrelationId::from("r2"))
                .unwrap()
                .task
                .as_str(),
            "math"
        );
        assert_eq!(acc.query_time_range(10, 31), vec![true, true, true]);
        assert_eq!(acc.query_time_range(10, 30), vec![true, true, false]);

        let profiling = acc.export_results(ExportContext::phase(Phase::Profiling));
        assert_eq!(profiling.overall.n, 2);
        assert_eq!(profiling.overall.correct_count, 1);
        assert_eq!(profiling.overall.unparsed_count, 1);
        assert_eq!(profiling.overall.accuracy, Some(0.5));
        assert_eq!(
            profiling.per_task[&TaskId::from("math")].unparsed_rate,
            Some(1.0)
        );
        assert!(profiling.overall.ci.unwrap().low >= 0.0);
        assert!(profiling.overall.ci.unwrap().high <= 1.0);
    }

    #[test]
    fn query_time_range_is_half_open_on_completion_timestamp() {
        // Matches Python `AccuracyAccumulator.query_time_range`, which filters a single
        // `timestamp_ns` (populated from `metadata.request_end_ns`, i.e. the
        // Rust record's projected response `end_ns`) with
        // `start_ns <= timestamp_ns < end_ns`.
        // Cross-checked against the real Python accumulator:
        //   uv run python -c "... query_time_range(10, 20) on
        //   timestamp_ns=[9, 15, 20] -> matches only 15"
        // i.e. a record ending exactly at the query's upper bound is
        // EXCLUDED (half-open), and the record's `start_ns` is irrelevant to
        // the filter, only its completion (`end_ns`) matters.
        let mut acc = AccuracyAccumulator::new();
        acc.process_record(record("r1", "math", Phase::Profiling, 0, 9, true, false))
            .unwrap();
        acc.process_record(record("r2", "math", Phase::Profiling, 5, 15, true, false))
            .unwrap();
        // Starts well before the queried window but ENDS inside it: Python
        // would still include it because only the completion timestamp is
        // tested, not the start.
        acc.process_record(record("r3", "math", Phase::Profiling, 1, 12, true, false))
            .unwrap();
        // Ends exactly at the upper bound: excluded under half-open semantics.
        acc.process_record(record("r4", "math", Phase::Profiling, 5, 20, true, false))
            .unwrap();
        assert_eq!(acc.query_time_range(10, 20), vec![false, true, true, false]);
    }

    #[test]
    fn time_window_summaries_filter_by_completion_timestamp() {
        let mut acc = AccuracyAccumulator::new();
        acc.process_record(record("r1", "math", Phase::Profiling, 9, 15, true, false))
            .unwrap();
        let summary = acc.export_results(ExportContext::time_range(10, 20));
        assert_eq!(summary.overall.n, 1);
    }

    #[test]
    fn accumulator_rejects_invalid_or_duplicate_records_and_merges_workers() {
        let mut first = AccuracyAccumulator::new();
        first
            .process_record(record("r1", "math", Phase::Profiling, 0, 10, true, false))
            .unwrap();
        assert!(matches!(
            first.process_record(record("r1", "math", Phase::Profiling, 10, 20, false, false,)),
            Err(AccuracyRecordError::DuplicateCorrelationId(_))
        ));

        let mut invalid = record("r-invalid", "math", Phase::Profiling, 20, 10, true, false);
        assert!(matches!(
            first.process_record(invalid.clone()),
            Err(AccuracyRecordError::InvalidInterval { .. })
        ));
        invalid.start_ns = 0;
        invalid.end_ns = 1;
        invalid.result.confidence = Some(f64::NAN);
        assert!(matches!(
            first.process_record(invalid),
            Err(AccuracyRecordError::InvalidConfidence(value)) if value.is_nan()
        ));

        let mut second = AccuracyAccumulator::new();
        second
            .process_record(record("r2", "chem", Phase::Profiling, 10, 20, false, true))
            .unwrap();
        first.try_merge(second).unwrap();
        assert_eq!(first.len(), 2);
        assert_eq!(first.records()[1].correlation_id.as_str(), "r2");
    }

    #[test]
    fn duplicate_merge_is_atomic() {
        let mut destination = AccuracyAccumulator::new();
        destination.note_task_universe([TaskId::from("math"), TaskId::from("destination")]);
        destination
            .process_record(record("r1", "math", Phase::Profiling, 0, 10, true, false))
            .unwrap();
        let before_records = destination.records();
        let before_universe = destination.task_universe.clone();

        let mut incoming = AccuracyAccumulator::new();
        incoming.note_task_universe([TaskId::from("chem"), TaskId::from("incoming")]);
        incoming
            .process_record(record("r1", "chem", Phase::Profiling, 10, 20, false, true))
            .unwrap();
        incoming
            .process_record(record("r2", "chem", Phase::Profiling, 20, 30, true, false))
            .unwrap();

        assert!(matches!(
            destination.try_merge(incoming),
            Err(AccuracyRecordError::DuplicateCorrelationId(_))
        ));
        assert_eq!(destination.records(), before_records);
        assert_eq!(destination.task_universe, before_universe);
    }

    #[test]
    fn registered_task_universe_zero_fills_undispatched_tasks() {
        // The universe comes from the loaded dataset's per-problem
        // labels; a task the sequential prefix never reached keeps an explicit
        // zero row with absent rates instead of vanishing (oracle PR
        // ai-dynamo/aiperf#1357 semantics).
        let mut acc = AccuracyAccumulator::new();
        acc.note_task_universe([
            TaskId::from("math"),
            TaskId::from("physics"),
            TaskId::from("computer science"),
        ]);
        acc.process_record(record("r1", "math", Phase::Profiling, 0, 10, true, false))
            .unwrap();

        let profiling = acc.export_results(ExportContext::phase(Phase::Profiling));
        // The overall rollup counts records only — zero rows never leak into it.
        assert_eq!(profiling.overall.n, 1);
        assert_eq!(profiling.overall.correct_count, 1);
        assert_eq!(
            profiling.per_task.keys().collect::<Vec<_>>(),
            [
                &TaskId::from("computer science"),
                &TaskId::from("math"),
                &TaskId::from("physics")
            ]
        );
        for starved in [TaskId::from("physics"), TaskId::from("computer science")] {
            let rollup = &profiling.per_task[&starved];
            assert_eq!(rollup.n, 0);
            assert_eq!(rollup.correct_count, 0);
            assert_eq!(rollup.unparsed_count, 0);
            assert_eq!(rollup.accuracy, None);
            assert_eq!(rollup.unparsed_rate, None);
            assert_eq!(rollup.mean_confidence, None);
            assert_eq!(rollup.ci, None);
        }
        // The per-record surface is untouched: only the dispatched record exists.
        assert_eq!(acc.len(), 1);
        assert_eq!(acc.records()[0].task.as_str(), "math");
    }

    #[test]
    fn unregistered_universe_keeps_records_only_summary() {
        // Backward compatibility: with no registered universe the summary is
        // built solely from records.
        let mut acc = AccuracyAccumulator::new();
        acc.process_record(record("r1", "math", Phase::Profiling, 0, 10, true, false))
            .unwrap();
        let profiling = acc.export_results(ExportContext::phase(Phase::Profiling));
        assert_eq!(
            profiling.per_task.keys().collect::<Vec<_>>(),
            [&TaskId::from("math")]
        );
    }

    #[test]
    fn registered_universe_with_zero_records_still_lists_tasks() {
        // Mirrors the oracle PR's
        // test_configured_tasks_with_zero_records_still_produce_a_summary: the
        // summary exists with zero-count rows even when nothing was graded.
        let mut acc = AccuracyAccumulator::new();
        acc.note_task_universe([TaskId::from("math"), TaskId::from("physics")]);
        let profiling = acc.export_results(ExportContext::phase(Phase::Profiling));
        assert_eq!(profiling.overall.n, 0);
        assert_eq!(profiling.overall.accuracy, None);
        assert_eq!(profiling.per_task.len(), 2);
        assert_eq!(profiling.per_task[&TaskId::from("math")].n, 0);
        assert_eq!(profiling.per_task[&TaskId::from("physics")].n, 0);
    }

    #[test]
    fn analyzer_gracefully_runs_with_only_accuracy() {
        let mut acc = AccuracyAccumulator::new();
        acc.process_record(record("r1", "math", Phase::Profiling, 0, 10, true, false))
            .unwrap();
        let summary = acc.export_results(ExportContext::all());
        let mut ctx = SummaryContext::new();
        ctx.insert_accumulator(AccumulatorType::Accuracy, summary);
        let mut runner = AnalyzerRunner::new();
        runner.push(AccuracyResultsAnalyzer);
        let ran = runner.run(&mut ctx).unwrap();
        assert_eq!(ran, vec![AnalyzerType::AccuracyResults]);
        let analysis = ctx
            .get_analyzer::<super::AccuracyAnalysis>(AnalyzerType::AccuracyResults)
            .unwrap();
        assert_eq!(analysis.summary.overall.accuracy, Some(1.0));
        assert_eq!(analysis.accuracy_at_load, None);
    }

    #[test]
    fn analyzer_skips_when_required_accuracy_is_missing() {
        let mut ctx = SummaryContext::new();
        let mut runner = AnalyzerRunner::new();
        runner.push(AccuracyResultsAnalyzer);
        let ran = runner.run(&mut ctx).unwrap();
        assert!(ran.is_empty());
        assert!(
            ctx.get_analyzer::<super::AccuracyAnalysis>(AnalyzerType::AccuracyResults)
                .is_none()
        );
    }

    #[test]
    fn analyzer_runner_rejects_duplicate_identities() {
        let mut ctx = SummaryContext::new();
        let mut runner = AnalyzerRunner::new();
        runner.push(AccuracyResultsAnalyzer);
        runner.push(AccuracyResultsAnalyzer);
        assert_eq!(
            runner.run(&mut ctx),
            Err(AnalyzerRunError::DuplicateAnalyzer {
                analyzer: AnalyzerType::AccuracyResults,
            })
        );
    }

    #[test]
    fn analyzer_adds_optional_metric_and_energy_joins() {
        let mut acc = AccuracyAccumulator::new();
        acc.process_record(record("r1", "math", Phase::Profiling, 0, 10, true, false))
            .unwrap();
        acc.process_record(record("r2", "math", Phase::Profiling, 10, 20, false, false))
            .unwrap();
        let summary = acc.export_results(ExportContext::all());
        let mut metrics = AccumulatorSummary::new();
        metrics.insert_finite(MetricTagId::Goodput, 100.0);
        metrics.insert_finite(MetricTagId::RequestThroughput, 120.0);
        let mut ctx = SummaryContext::new();
        ctx.insert_accumulator(AccumulatorType::Accuracy, summary);
        ctx.insert_accumulator(AccumulatorType::MetricResults, metrics);
        ctx.insert_accumulator(
            AccumulatorType::GpuTelemetry,
            EnergyEfficiencySummary {
                total_energy_j: 3.6e6,
            },
        );
        let mut runner = AnalyzerRunner::new();
        runner.push(AccuracyResultsAnalyzer);
        runner.run(&mut ctx).unwrap();
        let analysis = ctx
            .get_analyzer::<super::AccuracyAnalysis>(AnalyzerType::AccuracyResults)
            .unwrap();
        let at_load = analysis.accuracy_at_load.as_ref().unwrap();
        assert_eq!(at_load.goodput, Some(100.0));
        assert_eq!(at_load.correct_answers_per_second, Some(50.0));
        assert_eq!(analysis.correct_answers_per_kwh, Some(1.0));
    }
}
