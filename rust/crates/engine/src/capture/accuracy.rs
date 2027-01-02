// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Accuracy control-plane integration around the ordinary Rust inference path.
//!
//! Evaluators own benchmark preparation, prompts, and scoring. Native evaluators
//! retain full local results for artifact export; the optional Python/Lighteval
//! backend supplies strict worker-wire results without full artifact custody.
//! Requests use the ordinary scheduler, endpoint materializer, transport,
//! response parser, observer, and metrics pipeline.
//!
//! Report types and helpers belong to `aiperf_results::accuracy::report`. The runtime
//! uses `AccuracyEvaluation` and `AccuracyFailure`; `AccuracyRunReport` is used
//! only by strict-wire test fixtures. Production finalization joins authoritative
//! request metadata before grading in `execute::compose_sidecars`.

pub mod native;
#[cfg(test)]
mod parity_tests;
pub mod registry;
#[cfg(test)]
mod report_metadata_tests;

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use aiperf_core::clock::UtcMonotonicAnchor;
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
use aiperf_core::model::report::accuracy_output::AccuracyAnalysis;
use aiperf_core::model::report::accuracy_output::CorrelationId;
use aiperf_core::model::report::accuracy_output::TaskId;
use aiperf_core::model::report::metric_tag::MetricTagId;
use aiperf_core::rng::RngRoot;
use aiperf_core::segment_store::layered::LayeredSegmentBuilder;
use aiperf_workloads::dataset::model::ConversationContextMode;
use aiperf_workloads::dataset::public_formats::accuracy::AccuracyComposer;
use anyhow::Context;
use async_trait::async_trait;
use serde_json::json;
use {
    aiperf_core::model::metrics::AccumulatorSummary, aiperf_core::model::metrics::AccumulatorType,
    aiperf_core::model::metrics::AccuracyAccumulator, aiperf_core::model::metrics::AccuracyRecord,
    aiperf_core::model::metrics::AccuracyResultsAnalyzer,
    aiperf_core::model::metrics::AnalyzerRunner, aiperf_core::model::metrics::AnalyzerType,
    aiperf_core::model::metrics::EnergyEfficiencySummary,
    aiperf_core::model::metrics::ExportContext, aiperf_core::model::metrics::Phase,
    aiperf_core::model::metrics::SummaryContext,
};
use {
    aiperf_results::accuracy::AccuracyEvaluator, aiperf_results::accuracy::EvaluatorGrade,
    aiperf_results::accuracy::EvaluatorGradeItem, aiperf_results::accuracy::EvaluatorLoadConfig,
    aiperf_results::accuracy::EvaluatorLoadResult, aiperf_results::accuracy::EvaluatorMessage,
    aiperf_results::accuracy::EvaluatorProblem, aiperf_results::accuracy::ProblemId,
};
use {
    aiperf_workloads::dataset::Dataset, aiperf_workloads::dataset::RawRow,
    aiperf_workloads::dataset::RowOrigin,
};
use {
    aiperf_workloads::dataset::loaders::compose::ComposeConfig,
    aiperf_workloads::dataset::loaders::compose::Composer,
    aiperf_workloads::dataset::loaders::compose::SessionIdGenerator,
};

use aiperf_core::model::exchange::credit::IssuedCredit;
use aiperf_core::model::exchange::dispatch::TurnRecordProcessor;

// Shared report vocabulary is owned by the accuracy-core crate.
use {
    aiperf_results::accuracy::AccuracyEvaluation, aiperf_results::accuracy::AccuracyFailure,
    aiperf_results::accuracy::evaluator_report_info, aiperf_results::accuracy::grading_result,
};

const PROBLEM_PAGE_SIZE: usize = 256;
const GRADE_BATCH_SIZE: usize = 128;

#[derive(Debug, Clone)]
pub struct ProblemAssociation {
    problem_id: ProblemId,
    correlation_id: CorrelationId,
    task: TaskId,
}

/// One captured terminal response, carrying only opaque `Send` data (problem id,
/// task, timing, terminal status, response text). It holds no `Rc`/evaluator
/// handle, so a per-shard capture set crosses the thread-per-core spawn boundary
/// back to the coordinator, where the disjoint shard sets concatenate before the
/// single main-thread evaluator grades them (grading is keyed by `problem_id`, so
/// the merged set is order-independent).
#[derive(Debug, Clone)]
pub struct CapturedResponse {
    sequence: u64,
    problem_id: ProblemId,
    correlation_id: CorrelationId,
    task: TaskId,
    start_ns: i64,
    end_ns: i64,
    terminal: ReplayTerminalStatus,
    response_text: String,
    model_output: String,
    model_thinking: Option<String>,
    metadata: Option<AccuracyRequestMetadata>,
}

/// Finalized request identity retained independently of heavy metric records.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AccuracyRequestMetadata {
    session_num: u64,
    conversation_id: Option<String>,
    worker_id: String,
    /// Projected response end on the run-relative clock, not transport closure.
    response_end_monotonic_ns: i64,
}

impl AccuracyRequestMetadata {
    /// `session_num` here is the canonical run-global dispatch identity
    /// read from `global_dispatch_index`: the ingest's own
    /// `session_num` is the oracle's per-phase credit number.
    fn from_ingest(ingest: &aiperf_core::model::metrics::RecordIngest) -> Self {
        Self {
            session_num: ingest
                .global_dispatch_index
                .map_or(ingest.session_num, |global| global as u64),
            conversation_id: ingest.conversation_id.clone(),
            worker_id: aiperf_core::model::metrics::ingest::record_worker_id(ingest),
            response_end_monotonic_ns: ingest.last_response_end_ns(),
        }
    }

    fn epoch_timestamp_ns(
        &self,
        run_origin_anchor: Option<&UtcMonotonicAnchor>,
    ) -> anyhow::Result<i64> {
        run_origin_anchor
            .context("native accuracy export requires the run UTC anchor")?
            .utc_ns_at(self.response_end_monotonic_ns)
            .context("projecting the accuracy request end onto UTC")
    }
}

/// Refuse a real-clock native accuracy run before readiness/dispatch if its
/// captured UTC authority is missing. Strict-wire evaluators need no projection.
pub fn validate_accuracy_export_clock(
    evaluator: Option<&dyn AccuracyEvaluator>,
    is_virtual: bool,
    run_utc_anchor: Option<&UtcMonotonicAnchor>,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        is_virtual
            || !evaluator.is_some_and(AccuracyEvaluator::supports_native_grade_export)
            || run_utc_anchor.is_some(),
        "native accuracy export requires the run UTC anchor before dispatch"
    );
    Ok(())
}

/// Join full-record metadata by request UUID, never problem ID or vector slot.
pub fn join_accuracy_request_metadata(
    captures: &mut [CapturedResponse],
    records: &[aiperf_core::model::metrics::captured::CapturedRecord],
) -> anyhow::Result<()> {
    let mut by_uuid = BTreeMap::new();
    for record in records {
        anyhow::ensure!(
            by_uuid.insert(record.uuid, &record.ingest).is_none(),
            "duplicate finalized accuracy request UUID"
        );
    }
    for capture in captures {
        let uuid = uuid::Uuid::parse_str(capture.correlation_id.as_str())
            .context("invalid accuracy request UUID")?;
        if let Some(ingest) = by_uuid.get(&uuid) {
            anyhow::ensure!(
                ingest.phase == Phase::Profiling,
                "accuracy request is not profiling"
            );
            let metadata = AccuracyRequestMetadata::from_ingest(ingest);
            if let Some(retained) = &capture.metadata {
                anyhow::ensure!(
                    retained == &metadata,
                    "accuracy metadata custody disagrees with finalized record"
                );
            }
            capture.metadata = Some(metadata);
        }
        anyhow::ensure!(
            capture.metadata.is_some(),
            "accuracy request has no finalized metadata"
        );
    }
    Ok(())
}

/// Frozen evaluator-authored problems plus opaque response associations.
///
/// This is not a dispatch workload. The dataset is consumed by the same
/// [`ConversationSource`](aiperf_workloads::multiturn::ConversationSource) and normal
/// online runner as any other single-turn dataset.
#[derive(Clone)]
pub struct AccuracyDataset {
    dataset: Arc<Dataset>,
    associations: Arc<[ProblemAssociation]>,
}

impl std::fmt::Debug for AccuracyDataset {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AccuracyDataset")
            .field("dataset", &self.dataset)
            .field("associations", &self.associations.len())
            .finish()
    }
}

impl AccuracyDataset {
    /// Lower evaluator-authored prompts into the unified segment-backed dataset.
    pub fn from_evaluator_problems(
        model: &str,
        problems: Vec<EvaluatorProblem>,
        tokenizer: &dyn TextTokenizer,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            !problems.is_empty(),
            "accuracy evaluator returned no problems"
        );
        let mut problem_ids = BTreeSet::new();
        let mut segments = LayeredSegmentBuilder::new();
        let mut programs = aiperf_core::segment_store::program::ProgramBuilder::new();
        let rows = problems
            .into_iter()
            .enumerate()
            .map(|(index, problem)| {
                anyhow::ensure!(
                    problem_ids.insert(problem.problem_id.clone()),
                    "accuracy evaluator returned duplicate problem_id {:?}",
                    problem.problem_id.as_str()
                );
                evaluator_problem_row(index, problem)
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let compose_config = ComposeConfig::new(model, RngRoot::new(Some(0)));
        let mut session_ids = SessionIdGenerator::new("session");
        let conversations = AccuracyComposer.compose(
            rows,
            &compose_config,
            tokenizer,
            &mut segments,
            &mut programs,
            &mut session_ids,
        )?;
        let dataset = Arc::new(Dataset::new(
            conversations,
            Arc::new(segments.freeze()?),
            programs.finish(),
            "sequential",
            ConversationContextMode::MessageArrayWithResponses,
        )?);
        Self::from_dataset(dataset)
    }

    /// Validate opaque evaluator associations on an already-composed dataset.
    pub fn from_dataset(dataset: Arc<Dataset>) -> anyhow::Result<Self> {
        anyhow::ensure!(
            !dataset.conversations().is_empty(),
            "accuracy evaluator returned no conversations"
        );
        let mut associations = Vec::with_capacity(dataset.conversations().len());
        let mut problem_ids = BTreeSet::new();
        let mut correlation_ids = BTreeSet::new();
        for conversation in dataset.conversations() {
            anyhow::ensure!(
                conversation.turns.len() == 1,
                "accuracy conversation {:?} must contain exactly one turn, found {}",
                conversation.session_id.as_str(),
                conversation.turns.len()
            );
            let problem_id = ProblemId::new(conversation.session_id.as_str()).map_err(|error| {
                anyhow::anyhow!(
                    "invalid evaluator problem id {:?}: {error}",
                    conversation.session_id.as_str()
                )
            })?;
            anyhow::ensure!(
                problem_ids.insert(problem_id.clone()),
                "duplicate evaluator problem id {:?}",
                problem_id.as_str()
            );
            let association = conversation.accuracy.as_ref().ok_or_else(|| {
                anyhow::anyhow!(
                    "accuracy conversation {:?} has no evaluator association",
                    conversation.session_id.as_str()
                )
            })?;
            anyhow::ensure!(
                association.correlation_id.as_str() == problem_id.as_str(),
                "accuracy problem {:?} has mismatched correlation id {:?}",
                problem_id.as_str(),
                association.correlation_id.as_str()
            );
            anyhow::ensure!(
                !association.task.trim().is_empty(),
                "accuracy problem {:?} has an empty task",
                problem_id.as_str()
            );
            anyhow::ensure!(
                correlation_ids.insert(association.correlation_id.as_str().to_string()),
                "duplicate accuracy correlation id {:?}",
                association.correlation_id.as_str()
            );
            associations.push(ProblemAssociation {
                problem_id,
                correlation_id: CorrelationId::new(association.correlation_id.as_str()),
                task: TaskId::new(&*association.task),
            });
        }
        Ok(Self {
            dataset,
            associations: associations.into(),
        })
    }

    /// Borrow the immutable dataset sent through normal inference dispatch.
    pub fn dataset(&self) -> &Arc<Dataset> {
        &self.dataset
    }

    /// Content-free controller addressing facts over the frozen problem order.
    /// Credits name a problem index; each worker group retains its own evaluator
    /// and folds terminal captures during finalization.
    pub fn distributed_corpus_facts(
        &self,
    ) -> crate::kernel::distributed_hooks::DistributedCorpusFacts {
        crate::kernel::distributed_hooks::DistributedCorpusFacts {
            cache_bust: None,
            graph: None,
            agent_task_source: None,
            sampleable_capacity: self.len(),
            sampling_strategy: "sequential".to_owned(),
            turns_by_draw_position: Some(vec![1; self.len()]),
            sampler_root: RngRoot::new(Some(0)),
            fixed_schedules: Vec::new(),
            // Filled by the caller from the lowered plan's resolved phases:
            // this composition point holds only the frozen problem order.
            phase_identities: Vec::new(),
            recorded_replay_provenance: None,
            profile_metric_coverage: Default::default(),
            agentic: None,
            authored_phase_indices: Vec::new(),
            dataset_provenance: None,
        }
    }

    /// Number of evaluator-authored problems.
    pub fn len(&self) -> usize {
        self.associations.len()
    }

    /// Share the frozen read-only response associations.
    ///
    /// The associations are `Send + Sync` (an `Arc<[…]>` of opaque ids), so each
    /// thread-per-core shard clones this handle and builds its own capture
    /// [`AccuracyRecordProcessor`] over the SAME associations. Only the captured
    /// `Send` responses merge back to the coordinator; the evaluator never moves.
    pub fn associations(&self) -> Arc<[ProblemAssociation]> {
        self.associations.clone()
    }

    /// The resolved task universe: every loaded problem's task label,
    /// deduplicated. This covers the full composed pool regardless of how few
    /// requests the phases dispatch, and is the zero-fill set for per-task
    /// accuracy reporting. It is built from evaluator-authored
    /// problem labels — the benchmark's resolved, canonical tasks — never from
    /// the raw `--accuracy-tasks` authoring, so the `all` sentinel and alias
    /// spellings cannot create phantom rows (mirrors the pinned oracle's open
    /// fix ai-dynamo/aiperf#1357, which reads
    /// `DatasetMetadata.conversations[].accuracy_task`).
    pub fn task_universe(&self) -> BTreeSet<TaskId> {
        self.associations
            .iter()
            .map(|association| association.task.clone())
            .collect()
    }

    /// Whether the evaluator authored no problems.
    pub fn is_empty(&self) -> bool {
        self.associations.is_empty()
    }

    /// Build the normal terminal processor that captures response text only.
    pub fn record_processor(&self) -> AccuracyRecordProcessor {
        AccuracyRecordProcessor::new(self.associations.clone())
    }
}

fn evaluator_problem_row(index: usize, problem: EvaluatorProblem) -> anyhow::Result<RawRow> {
    let problem_id = problem.problem_id.as_str();
    anyhow::ensure!(
        !problem.task.trim().is_empty(),
        "accuracy problem {problem_id:?} has an empty task"
    );
    anyhow::ensure!(
        !problem.prompt.trim().is_empty(),
        "accuracy problem {problem_id:?} has an empty prompt"
    );
    anyhow::ensure!(
        !problem.messages.is_empty(),
        "accuracy problem {problem_id:?} has no messages"
    );
    let generation_size = u32::try_from(problem.generation.max_tokens).map_err(|_| {
        anyhow::anyhow!(
            "accuracy problem {problem_id:?} max_tokens {} exceeds u32",
            problem.generation.max_tokens
        )
    })?;
    anyhow::ensure!(
        generation_size > 0,
        "accuracy problem {problem_id:?} max_tokens must be positive"
    );
    if let Some(temperature) = problem.generation.temperature {
        anyhow::ensure!(
            temperature.is_finite() && temperature >= 0.0,
            "accuracy problem {problem_id:?} temperature must be finite and non-negative"
        );
    }
    if let Some(top_p) = problem.generation.top_p {
        anyhow::ensure!(
            top_p.is_finite() && (0.0..=1.0).contains(&top_p),
            "accuracy problem {problem_id:?} top_p must be in [0, 1]"
        );
    }
    // The authored message array is load-bearing only when it says something
    // the flat `prompt` text does not: a system turn, a multi-turn few-shot
    // history, structured content, or a content string that differs from
    // `prompt`. When it is exactly the default
    // `[{"role":"user","content":prompt}]` turn, the accuracy composer renders
    // that body byte-identically from the interned prompt text, and carrying
    // the wire anyway forces every resident lowering pass down the `Value`
    // path: the composer re-tokenizes the prompt to price the body,
    // `resolve_turn_for_preparation` parses the wire, `turn_has_tool_results`
    // parses it again, and the formatter clones and re-serializes each message.
    let messages = (!is_default_user_turn(&problem.prompt, &problem.messages))
        .then(|| serde_json::to_value(&problem.messages))
        .transpose()
        .context("serializing evaluator-authored messages")?;
    let mut extra_body = serde_json::Map::new();
    // Sampling pins are emitted only when the benchmark declares them. The
    // oracle's accuracy wire omits temperature/top_p entirely, and servers
    // treat an absent field differently from an explicit value (vLLM applies
    // the model generation-config or schema default — temperature 1.0 — when
    // the key is absent), so pinning 0.0/1.0 here would force greedy decoding
    // the oracle never requests.
    if let Some(temperature) = problem.generation.temperature {
        extra_body.insert("temperature".into(), json!(temperature));
    }
    if let Some(top_p) = problem.generation.top_p {
        extra_body.insert("top_p".into(), json!(top_p));
    }
    // Emit `stop` only when non-empty. OpenAI treats an empty stop array as
    // equivalent to no stop, but Dynamo's frontend rejects `stop: []` with
    // HTTP 400 ("Stop sequences array cannot be empty") before generation, so
    // stop-less benchmarks (math_500, aime, gpqa_diamond, mmlu_pro and gsm8k)
    // would fail every request in the native transport.
    if !problem.generation.stop.is_empty() {
        extra_body.insert("stop".into(), json!(problem.generation.stop));
    }
    let mut value = json!({
        "prompt": problem.prompt,
        "task": problem.task,
        "session_id": problem_id,
        "correlation_id": problem_id,
        "metadata": {"generation_size": generation_size},
        "extra_body": extra_body,
    });
    if let Some(messages) = messages {
        value["raw_messages"] = messages;
    }
    Ok(RawRow {
        source_scope: None,
        value,
        wire: None,
        session_id: None,
        group_key: None,
        typed: None,
        origin: RowOrigin::Inline { index },
    })
}

/// Whether `messages` is exactly the default single user turn the accuracy
/// composer renders from `prompt`.
///
/// The composer's default path builds `[{"role":"user","content":prompt}]` from
/// the interned prompt text, so an identical authored array carries nothing the
/// text path does not already have. Every other shape must keep its wire:
///
/// * a leading system turn (the benchmark's default or a configured system
///   prompt, which `RegisteredBenchmark::load_problems` inserts into `messages`
///   and prefixes onto `prompt`);
/// * a multi-turn few-shot history (MMLU with `n_shots > 0` splits each
///   demonstration pair into its own user/assistant turn);
/// * structured, non-string content;
/// * a lone user turn whose content differs from `prompt` (a benchmark that
///   inlines instructions into the message but not the flat prompt).
fn is_default_user_turn(prompt: &str, messages: &[EvaluatorMessage]) -> bool {
    let [message] = messages else {
        return false;
    };
    message.role == "user" && message.content.as_str() == Some(prompt)
}

/// Load all opaque problems from a canonical evaluator with strict pagination.
pub async fn load_evaluator_problems(
    evaluator: &mut dyn AccuracyEvaluator,
    benchmark: &str,
    config: &EvaluatorLoadConfig,
) -> anyhow::Result<(EvaluatorLoadResult, Vec<EvaluatorProblem>)> {
    load_evaluator_problems_with_grader(evaluator, benchmark, config, None).await
}

/// Load opaque evaluator problems with an optional Python grader override.
///
/// The override crosses the stdio control plane, while dataset loading, answer
/// extraction, and scoring remain inside the Python plugin.
pub async fn load_evaluator_problems_with_grader(
    evaluator: &mut dyn AccuracyEvaluator,
    benchmark: &str,
    config: &EvaluatorLoadConfig,
    grader: Option<&str>,
) -> anyhow::Result<(EvaluatorLoadResult, Vec<EvaluatorProblem>)> {
    let loaded = evaluator
        .load_with_grader(benchmark, config, grader)
        .await
        .with_context(|| format!("canonical evaluator failed to load {benchmark:?}"))?;
    validate_evaluator_load_identity(&loaded)?;
    anyhow::ensure!(
        loaded.problem_count > 0,
        "canonical evaluator loaded zero problems for {:?}",
        loaded.benchmark
    );
    let mut problems = Vec::with_capacity(loaded.problem_count);
    let mut ids = BTreeSet::new();
    let mut offset = 0;
    loop {
        let page = evaluator
            .next_problems(offset, PROBLEM_PAGE_SIZE)
            .await
            .with_context(|| format!("canonical evaluator problem page at offset {offset}"))?;
        anyhow::ensure!(
            !page.items.is_empty() || page.done,
            "canonical evaluator returned an empty non-terminal page at offset {offset}"
        );
        let expected_next = offset
            .checked_add(page.items.len())
            .ok_or_else(|| anyhow::anyhow!("accuracy problem offset overflow"))?;
        anyhow::ensure!(
            page.next_offset == expected_next,
            "canonical evaluator advanced offset {} to {}, expected {expected_next}",
            offset,
            page.next_offset
        );
        for problem in page.items {
            anyhow::ensure!(
                ids.insert(problem.problem_id.clone()),
                "canonical evaluator returned duplicate problem_id {:?}",
                problem.problem_id.as_str()
            );
            problems.push(problem);
        }
        anyhow::ensure!(
            problems.len() <= loaded.problem_count,
            "canonical evaluator returned more than declared {} problems",
            loaded.problem_count
        );
        offset = page.next_offset;
        if page.done {
            break;
        }
        anyhow::ensure!(
            problems.len() < loaded.problem_count,
            "canonical evaluator did not terminate after its declared problem count"
        );
    }
    anyhow::ensure!(
        problems.len() == loaded.problem_count,
        "canonical evaluator declared {} problems but returned {}",
        loaded.problem_count,
        problems.len()
    );
    Ok((loaded, problems))
}

fn validate_evaluator_load_identity(loaded: &EvaluatorLoadResult) -> anyhow::Result<()> {
    for (field, value) in [
        ("benchmark", loaded.benchmark.as_str()),
        ("grader", loaded.grader.as_str()),
        ("dataset.provider", loaded.dataset.provider.as_str()),
    ] {
        anyhow::ensure!(
            !value.trim().is_empty(),
            "canonical evaluator load identity field {field} was empty"
        );
    }
    let revision = loaded.dataset.revision.as_deref().ok_or_else(|| {
        anyhow::anyhow!("canonical evaluator did not report an immutable dataset revision")
    })?;
    anyhow::ensure!(
        !revision.trim().is_empty(),
        "canonical evaluator reported an empty dataset revision"
    );
    anyhow::ensure!(
        !loaded.dataset.evaluation_splits.is_empty(),
        "canonical evaluator reported no evaluation splits"
    );
    let mut splits = BTreeSet::new();
    for split in &loaded.dataset.evaluation_splits {
        anyhow::ensure!(
            !split.trim().is_empty(),
            "canonical evaluator reported an empty evaluation split"
        );
        anyhow::ensure!(
            splits.insert(split),
            "canonical evaluator reported duplicate evaluation split {split:?}"
        );
    }
    for (field, value) in [
        ("dataset.benchmark", loaded.dataset.benchmark.as_deref()),
        ("dataset.repository", loaded.dataset.repository.as_deref()),
        ("dataset.subset", loaded.dataset.subset.as_deref()),
    ] {
        if let Some(value) = value {
            anyhow::ensure!(
                !value.trim().is_empty(),
                "canonical evaluator load identity field {field} was empty"
            );
        }
    }
    Ok(())
}

/// Terminal response collector attached to the ordinary record-processing seam.
///
/// It cannot dispatch inference or grade answers. Canonical grading is invoked
/// in batches only after the Rust scheduler and transport have drained.
pub struct AccuracyRecordProcessor {
    associations: BTreeMap<String, ProblemAssociation>,
    captures: RefCell<Vec<CapturedResponse>>,
    pending_metadata: RefCell<HashMap<uuid::Uuid, AccuracyRequestMetadata>>,
}

impl AccuracyRecordProcessor {
    /// Build a fresh capture processor over the shared read-only associations.
    ///
    /// The single-thread path builds one; each thread-per-core shard builds its
    /// own from the same `Arc<[ProblemAssociation]>`, and the disjoint per-shard
    /// captures concatenate at the coordinator before grading.
    pub fn new(associations: Arc<[ProblemAssociation]>) -> Self {
        Self {
            associations: associations
                .iter()
                .cloned()
                .map(|association| (association.correlation_id.as_str().to_string(), association))
                .collect(),
            captures: RefCell::new(Vec::new()),
            pending_metadata: RefCell::new(HashMap::new()),
        }
    }

    /// Retain only finalized identity fields before sketch mode drops the record.
    pub fn stage_request_metadata(
        &self,
        uuid: uuid::Uuid,
        ingest: &aiperf_core::model::metrics::RecordIngest,
    ) -> anyhow::Result<()> {
        if ingest.phase == Phase::Profiling {
            let mut metadata = self.pending_metadata.borrow_mut();
            anyhow::ensure!(
                !metadata.contains_key(&uuid),
                "duplicate staged accuracy request metadata"
            );
            metadata.insert(uuid, AccuracyRequestMetadata::from_ingest(ingest));
        }
        Ok(())
    }

    /// Transfer finalized identities from a record-only processor at its seal.
    pub fn take_request_metadata(&self) -> HashMap<uuid::Uuid, AccuracyRequestMetadata> {
        std::mem::take(&mut *self.pending_metadata.borrow_mut())
    }

    /// Adopt sealed record identities on the owner of operation responses.
    /// Validate the entire partition first so rejection cannot partially transfer it.
    pub fn adopt_request_metadata(
        &self,
        incoming: HashMap<uuid::Uuid, AccuracyRequestMetadata>,
    ) -> anyhow::Result<()> {
        let mut metadata = self.pending_metadata.borrow_mut();
        anyhow::ensure!(
            incoming.keys().all(|uuid| !metadata.contains_key(uuid)),
            "duplicate sealed accuracy request metadata"
        );
        metadata.extend(incoming);
        Ok(())
    }

    /// Move this processor's captured responses out (draining it).
    ///
    /// Each thread-per-core shard drains its own processor at shard end and ships
    /// the `Send` captures to the coordinator, which concatenates the disjoint sets
    /// and hands them to [`grade_accuracy_captures`].
    pub fn take_captures(&self) -> anyhow::Result<Vec<CapturedResponse>> {
        // The operation response and finalized lightweight metadata may arrive
        // in either order. Join once at the report barrier, never by waiting on
        // ordinary reporting from an execution callback.
        let mut captures = self.captures.borrow_mut();
        let mut metadata = self.pending_metadata.borrow_mut();
        let mut identities = HashSet::with_capacity(captures.len());
        for capture in captures.iter() {
            let uuid = uuid::Uuid::parse_str(capture.correlation_id.as_str())
                .context("invalid accuracy request UUID")?;
            anyhow::ensure!(
                identities.insert(uuid),
                "duplicate captured accuracy request UUID"
            );
            if let (Some(retained), Some(finalized)) = (&capture.metadata, metadata.get(&uuid)) {
                anyhow::ensure!(
                    retained == finalized,
                    "accuracy metadata custody disagrees with finalized record"
                );
            }
        }
        anyhow::ensure!(
            metadata.keys().all(|uuid| identities.contains(uuid)),
            "finalized accuracy metadata has no captured response"
        );
        for capture in captures.iter_mut() {
            let uuid = uuid::Uuid::parse_str(capture.correlation_id.as_str())
                .context("invalid accuracy request UUID")?;
            if let Some(finalized) = metadata.remove(&uuid) {
                capture.metadata = Some(finalized);
            }
        }
        Ok(std::mem::take(&mut *captures))
    }
}

/// Order captured responses deterministically and validate uniqueness.
///
/// Called once on the full (merged) capture set — the single processor's captures
/// on the single-thread path, or the concatenation of the per-shard capture sets
/// on the thread-per-core path. The per-request `correlation_id` (a per-request
/// uuid) is globally unique and is the uniqueness guard against double-processing.
///
/// The issue `sequence` is the per-worker monotonic credit id, so it is unique
/// within a worker but COLLIDES across shards (each shard's issuer restarts at 0);
/// it is therefore used only as the primary sort key, with the globally-unique
/// `correlation_id` as the deterministic tiebreak. On the single-thread path this
/// preserves the exact issue order (sequences are already distinct); on the sharded
/// path the per-shard runs interleave by sequence with a stable correlation
/// tiebreak (aggregate-equivalent — grading is keyed by `problem_id`, so the tally
/// is order-independent).
pub fn validate_captures(
    mut captures: Vec<CapturedResponse>,
) -> anyhow::Result<Vec<CapturedResponse>> {
    anyhow::ensure!(
        !captures.is_empty(),
        "accuracy record pipeline captured no profiling responses"
    );
    captures.sort_by(|a, b| {
        a.sequence
            .cmp(&b.sequence)
            .then_with(|| a.correlation_id.as_str().cmp(b.correlation_id.as_str()))
    });
    let mut correlations = BTreeSet::new();
    for capture in &captures {
        anyhow::ensure!(
            correlations.insert(capture.correlation_id.as_str().to_string()),
            "accuracy record pipeline captured duplicate request correlation {:?}",
            capture.correlation_id.as_str()
        );
    }
    Ok(captures)
}

#[async_trait(?Send)]
impl TurnRecordProcessor for AccuracyRecordProcessor {
    async fn process(
        &self,
        credit: &IssuedCredit,
        outcome: &TurnDispatchOutcome,
    ) -> anyhow::Result<()> {
        let correlation_id = credit.request_correlation_id.as_str();
        let association = self.associations.get(correlation_id).ok_or_else(|| {
            anyhow::anyhow!(
                "terminal request has no accuracy association for correlation id {correlation_id:?}"
            )
        })?;
        let capture = CapturedResponse {
            sequence: credit.id,
            problem_id: association.problem_id.clone(),
            correlation_id: CorrelationId::new(credit.turn_uuid.to_string()),
            task: association.task.clone(),
            start_ns: outcome.start_ns,
            end_ns: outcome.last_response_end_ns(),
            terminal: outcome.terminal,
            response_text: grading_response_text(outcome),
            model_output: outcome
                .model_response
                .content
                .as_ref()
                .filter(|text| !text.is_empty())
                .or(outcome.model_response.reasoning.as_ref())
                .cloned()
                .unwrap_or_else(|| outcome.response_text.clone()),
            model_thinking: outcome
                .model_response
                .reasoning
                .clone()
                .filter(|text| !text.is_empty()),
            metadata: None,
        };
        self.captures.borrow_mut().push(capture);
        Ok(())
    }
}

/// Text passed to accuracy graders: nonempty visible content first, then the
/// oracle's reasoning fallback when content is absent or present but empty.
/// Present-but-empty channels do not fall through to the raw response text.
fn grading_response_text(outcome: &TurnDispatchOutcome) -> String {
    if let Some(content) = outcome
        .model_response
        .content
        .as_ref()
        .filter(|text| !text.is_empty())
    {
        return content.clone();
    }
    if let Some(reasoning) = outcome
        .model_response
        .reasoning
        .as_ref()
        .filter(|text| !text.is_empty())
    {
        return reasoning.clone();
    }
    if outcome.model_response.content.is_some() || outcome.model_response.reasoning.is_some() {
        return String::new();
    }
    outcome.response_text.clone()
}

/// Copy raw-clock captures onto the worker-group run timeline for shipment.
/// Local report records are deliberately left untouched.
#[cfg(any(feature = "distributed", test))]
pub fn run_relative_accuracy_records(
    records: &[AccuracyRecord],
    origin_ns: i64,
) -> anyhow::Result<Vec<AccuracyRecord>> {
    records
        .iter()
        .cloned()
        .map(|mut record| {
            record.start_ns = record
                .start_ns
                .checked_sub(origin_ns)
                .context("accuracy partition start timestamp overflow")?;
            record.end_ns = record
                .end_ns
                .checked_sub(origin_ns)
                .context("accuracy partition end timestamp overflow")?;
            Ok(record)
        })
        .collect()
}

/// Finalization authority and explicit idle-worker-group policy.
pub struct AccuracyFinalizeContext<'a> {
    pub run_origin_anchor: Option<&'a UtcMonotonicAnchor>,
    pub allows_empty_partition: bool,
}

/// Grade a pre-collected capture set through the canonical evaluator.
///
/// This is the merge point for the thread-per-core path: the coordinator
/// concatenates each shard's [`AccuracyRecordProcessor::take_captures`] output and
/// calls this once. Grading is keyed by `problem_id`, so the merged (order-
/// independent) set produces the same tally as any single-worker capture. The
/// single evaluator stays on the coordinator thread — only the `Send` capture data
/// crossed the shard boundary.
///
/// `task_universe` carries the full composed pool's resolved task labels
/// ([`AccuracyDataset::task_universe`]); the summary zero-fills a per-task row
/// for any universe task the capture set never covered.
pub async fn grade_accuracy_captures(
    captures: Vec<CapturedResponse>,
    evaluator: &mut dyn AccuracyEvaluator,
    loaded: &EvaluatorLoadResult,
    native_summary: &AccumulatorSummary,
    verbose: bool,
    task_universe: &BTreeSet<TaskId>,
    context: AccuracyFinalizeContext<'_>,
) -> anyhow::Result<AccuracyEvaluation> {
    let run_origin_anchor = context.run_origin_anchor;
    let captures = if captures.is_empty() && context.allows_empty_partition {
        captures
    } else {
        validate_captures(captures)?
    };

    let mut grades: Vec<Option<EvaluatorGrade>> = vec![None; captures.len()];
    let mut native_grades = vec![None; captures.len()];
    let submitted = captures
        .iter()
        .enumerate()
        .map(|(index, capture)| {
            (
                index,
                EvaluatorGradeItem {
                    problem_id: capture.problem_id.clone(),
                    response: capture.response_text.clone(),
                },
            )
        })
        .collect::<Vec<_>>();

    // Custody is a capability, including idle and entirely raised partitions.
    let has_native_export = evaluator.supports_native_grade_export();
    let mut raised_captures: BTreeSet<usize> = BTreeSet::new();
    for chunk in submitted.chunks(GRADE_BATCH_SIZE) {
        let items = chunk
            .iter()
            .map(|(_, item)| item.clone())
            .collect::<Vec<_>>();
        let result = evaluator
            .grade_batch(&items)
            .await
            .context("canonical evaluator grade_batch failed")?;
        // Raised items leave the accuracy population (the oracle record
        // processor's drop semantics): validate their batch-local
        // positions and identities before accepting the removal.
        let mut raised_positions: BTreeSet<usize> = BTreeSet::new();
        for raised in &result.raised {
            anyhow::ensure!(
                raised.index < chunk.len(),
                "canonical evaluator returned raised index {} outside the {}-item batch",
                raised.index,
                chunk.len()
            );
            anyhow::ensure!(
                raised_positions.insert(raised.index),
                "canonical evaluator returned duplicate raised index {}",
                raised.index
            );
            let (capture_index, submitted_item) = &chunk[raised.index];
            anyhow::ensure!(
                raised.problem_id == submitted_item.problem_id,
                "canonical evaluator returned raised problem_id {:?} for submitted {:?}",
                raised.problem_id.as_str(),
                submitted_item.problem_id.as_str()
            );
            anyhow::ensure!(
                raised.task == captures[*capture_index].task.as_str(),
                "canonical evaluator returned raised task {:?} for problem {:?}",
                raised.task,
                raised.problem_id.as_str()
            );
            raised_captures.insert(*capture_index);
        }
        anyhow::ensure!(
            result.items.len() + result.raised.len() == chunk.len(),
            "canonical evaluator returned {} grades + {} raised for {} submitted responses",
            result.items.len(),
            result.raised.len(),
            chunk.len()
        );
        let export = evaluator.take_native_grade_export();
        anyhow::ensure!(
            export.is_some() == has_native_export,
            "native export custody changed between batches"
        );
        if let Some(export) = &export {
            anyhow::ensure!(
                export.items.len() == result.items.len(),
                "native export batch length mismatch"
            );
        }
        let mut export_iter = export
            .as_ref()
            .map(|export| (export.grader_name, export.items.iter()));
        let mut grade_iter = result.items.iter();
        for (position, (index, submitted)) in chunk.iter().enumerate() {
            if raised_positions.contains(&position) {
                continue;
            }
            let grade = grade_iter.next().ok_or_else(|| {
                anyhow::anyhow!("canonical evaluator omitted a graded item mid-batch")
            })?;
            if let Some((grader_name, export_items)) = export_iter.as_mut() {
                let full = export_items.next().ok_or_else(|| {
                    anyhow::anyhow!("native export omitted a graded item mid-batch")
                })?;
                anyhow::ensure!(
                    full.problem_id == grade.problem_id
                        && full.task == grade.task
                        && full.result.correct == grade.correct
                        && full.result.unparsed == grade.unparsed
                        && full.result.confidence == Some(grade.confidence)
                        && full.result.reasoning.as_deref() == Some(grade.reasoning.as_str())
                        && full.result.extracted == grade.extracted_answer,
                    "native export result disagrees with canonical grade"
                );
                native_grades[*index] =
                    Some((*grader_name, full.result.clone(), full.grader_elapsed_ms));
            }
            anyhow::ensure!(
                grade.problem_id == submitted.problem_id,
                "canonical evaluator returned problem_id {:?} for submitted {:?}",
                grade.problem_id.as_str(),
                submitted.problem_id.as_str()
            );
            let capture = &captures[*index];
            anyhow::ensure!(
                grade.task == capture.task.as_str(),
                "canonical evaluator returned task {:?} for problem {:?}, expected {:?}",
                grade.task,
                grade.problem_id.as_str(),
                capture.task.as_str()
            );
            anyhow::ensure!(
                grade.confidence.is_finite() && (0.0..=1.0).contains(&grade.confidence),
                "canonical evaluator returned invalid confidence {} for problem {:?}",
                grade.confidence,
                grade.problem_id.as_str()
            );
            if verbose {
                let response_preview = capture
                    .response_text
                    .trim()
                    .replace('\n', "\\n")
                    .chars()
                    .take(200)
                    .collect::<String>();
                // Grader-authored text can contain private gold. Keep it in
                // authorized result custody, never in verbose diagnostics.
                tracing::info!(
                    sequence = capture.sequence,
                    problem_id = grade.problem_id.as_str(),
                    correct = grade.correct,
                    unparsed = grade.unparsed,
                    confidence = grade.confidence,
                    response_len = capture.response_text.len(),
                    response_preview,
                    "native accuracy grade"
                );
            }
            anyhow::ensure!(
                grades[*index].replace(grade.clone()).is_none(),
                "canonical evaluator returned a duplicate grade at index {index}"
            );
        }
        anyhow::ensure!(
            grade_iter.next().is_none(),
            "canonical evaluator returned more graded items than the batch's un-raised positions"
        );
    }

    let native_count = native_grades.iter().filter(|grade| grade.is_some()).count();
    anyhow::ensure!(
        native_count
            == if has_native_export {
                captures.len() - raised_captures.len()
            } else {
                0
            },
        "native export custody changed between batches"
    );
    // Per-record rows carry the engine name: both native-composition
    // engines report it, and rows exist only when one does.
    let export_engine = evaluator
        .grader_engine_report()
        .map(|report| report.engine)
        .filter(|_| native_count > 0);
    anyhow::ensure!(
        native_count == 0 || export_engine.is_some(),
        "native accuracy export requires the grading engine identity"
    );
    let mut export_records = has_native_export.then(|| Vec::with_capacity(captures.len()));
    let mut records = Vec::with_capacity(captures.len());
    let mut failures = Vec::new();
    for (index, capture) in captures.into_iter().enumerate() {
        if capture.terminal != ReplayTerminalStatus::Completed {
            // A transport failure stays a recorded failure even when the
            // grader also raised on its partial response.
            let message = format!("inference request ended {:?}", capture.terminal);
            failures.push(AccuracyFailure {
                problem_id: capture.problem_id.as_str().to_string(),
                correlation_id: capture.correlation_id.as_str().to_string(),
                message,
            });
        }
        if raised_captures.contains(&index) {
            // Oracle-raised: the record leaves the accuracy population (no
            // summary row, no per-record JSONL row); the evaluator counts and
            // reports raised items per grader.
            continue;
        }
        let grade = grades[index].take().ok_or_else(|| {
            anyhow::anyhow!(
                "canonical evaluator omitted grade for problem {:?}",
                capture.problem_id.as_str()
            )
        })?;
        if let Some((grader_name, full, grader_elapsed_ms)) = native_grades[index].take() {
            let metadata = capture
                .metadata
                .ok_or_else(|| anyhow::anyhow!("native accuracy export has no request metadata"))?;
            let timestamp_ns = metadata.epoch_timestamp_ns(run_origin_anchor)?;
            let row = aiperf_core::model::report::accuracy_output::AccuracyExportRecord {
                session_num: metadata.session_num,
                conversation_id: metadata.conversation_id,
                x_request_id: Some(capture.correlation_id.as_str().to_string()),
                worker_id: metadata.worker_id,
                benchmark_phase: "profiling".to_string(),
                timestamp_ns,
                task: Some(capture.task.as_str().to_string()),
                grader_name: grader_name.to_string(),
                grader_engine: export_engine.clone().ok_or_else(|| {
                    anyhow::anyhow!("native accuracy grades require the evaluator's grader engine")
                })?,
                grader_elapsed_ms,
                passed: full.correct,
                unparsed: full.unparsed,
                confidence: full
                    .confidence
                    .ok_or_else(|| anyhow::anyhow!("native accuracy export has no confidence"))?,
                expected: full
                    .ground_truth
                    .ok_or_else(|| anyhow::anyhow!("native accuracy export has no expected"))?,
                actual: full
                    .extracted
                    .ok_or_else(|| anyhow::anyhow!("native accuracy export has no actual"))?,
                explanation: full
                    .reasoning
                    .ok_or_else(|| anyhow::anyhow!("native accuracy export has no explanation"))?,
                model_output: capture.model_output,
                model_thinking: capture.model_thinking,
            };
            if let Some(rows) = &mut export_records {
                rows.push(row);
            }
        }
        records.push(AccuracyRecord {
            correlation_id: capture.correlation_id,
            task: capture.task,
            phase: Phase::Profiling,
            start_ns: capture.start_ns,
            end_ns: capture.end_ns,
            result: grading_result(grade),
        });
    }

    let mut accumulator = AccuracyAccumulator::new();
    // Register the full pool's resolved task universe before folding records so
    // the exported summary zero-fills tasks the dispatched prefix never reached
    // (oracle fix ai-dynamo/aiperf#1357 semantics).
    accumulator.note_task_universe(task_universe.iter().cloned());
    for record in records.iter().cloned() {
        accumulator.process_record(record)?;
    }
    let accuracy_summary = accumulator.export_results(ExportContext::phase(Phase::Profiling));
    let mut summary_context = SummaryContext::new();
    summary_context.insert_accumulator(AccumulatorType::Accuracy, accuracy_summary);
    summary_context.insert_accumulator(AccumulatorType::MetricResults, native_summary.clone());
    // Python owns total-GPU-energy production as an externally injected metric.
    // When the native telemetry sidecar has attached that same joule scalar to the metric
    // summary, expose it through the analyzer's existing optional energy seam;
    // accuracy must not scrape or independently recompute telemetry.
    if let Some(total_energy_j) = native_summary.finite_value(MetricTagId::TotalGpuEnergy) {
        summary_context.insert_accumulator(
            AccumulatorType::GpuTelemetry,
            EnergyEfficiencySummary { total_energy_j },
        );
    }
    let mut analyzers = AnalyzerRunner::new();
    analyzers.push(AccuracyResultsAnalyzer);
    analyzers.run(&mut summary_context)?;
    let accuracy = summary_context
        .get_analyzer::<AccuracyAnalysis>(AnalyzerType::AccuracyResults)
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("accuracy analyzer produced no output"))?;
    let evaluator_identity = evaluator.identity().clone();
    let evaluator_report = evaluator_report_info(evaluator, loaded);
    Ok(AccuracyEvaluation {
        evaluator: evaluator_identity,
        evaluator_load: loaded.clone(),
        accuracy,
        records,
        export_records,
        failures,
        evaluator_report,
    })
}

#[cfg(any(test, feature = "test-util"))]
#[path = "accuracy/evaluator_fixture.rs"]
#[expect(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "panic-lint ratchet: test-util module under cfg(any(test, ...)), which clippy does not treat as test code"
)]
pub mod fixture;

#[cfg(feature = "test-util")]
#[doc(hidden)]
pub mod integration_support;

#[cfg(test)]
mod tests;
