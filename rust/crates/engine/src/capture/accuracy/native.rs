// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native, in-process [`AccuracyEvaluator`] implementation.
//!
//! [`NativeEvaluator`] satisfies the runtime's canonical evaluator seam entirely
//! in Rust: it materializes benchmark problems from a [`DatasetResolver`] and
//! never spawns the supervised Python evaluator for a registered benchmark.
//! Grading runs on the engine selected for the run. An
//! authored engine wins; an omitted selection resolves per grader at `load`
//! (`default_engine_for`): native where the Rust grader is proven
//! equivalent to Python AIPerf, otherwise `python`. A grader the grade/v1 pool
//! cannot serve (`code_execution`, or a grader linked through the open
//! registry) defaults to native, the only engine that can grade it.
//!
//! - `python`: the vendored oracle grader classes execute
//!   in the private grade/v1 process pool ([`GraderPool`]), spawned at
//!   `load` so a missing or mismatched grading environment fails before
//!   readiness and dispatch. The pool returns the oracle's complete
//!   `GradingResult`, so oracle runs keep the full gold-bearing per-record
//!   export.
//! - `native`: the native [`Grader`] implementations grade;
//!   every output surface carries the not-comparable-with-Python-AIPerf disclosure label.
//!
//! LiveCodeBench's `code_execution` grader keeps its native-isolated route
//! under both engines; the report's `grader_engine` block records
//! that route per grader.

use std::collections::BTreeMap;
use std::collections::HashMap;
use std::rc::Rc;

use aiperf_core::model::metrics::GraderEngine;
use aiperf_core::model::report::report_output::GraderEngineReportInfo;
use aiperf_core::model::report::report_output::NativeEngineIdentityInfo;
use aiperf_core::model::report::report_output::PythonPoolIdentityInfo;
use async_trait::async_trait;
use serde_json::Value;
use {
    aiperf_results::accuracy::AccuracyEvaluator,
    aiperf_results::accuracy::EVALUATOR_PROTOCOL_VERSION,
    aiperf_results::accuracy::EvaluatorDatasetIdentity,
    aiperf_results::accuracy::EvaluatorGenerationConfig, aiperf_results::accuracy::EvaluatorGrade,
    aiperf_results::accuracy::EvaluatorGradeBatch, aiperf_results::accuracy::EvaluatorGradeItem,
    aiperf_results::accuracy::EvaluatorGradeRaised, aiperf_results::accuracy::EvaluatorIdentity,
    aiperf_results::accuracy::EvaluatorLoadConfig, aiperf_results::accuracy::EvaluatorLoadResult,
    aiperf_results::accuracy::EvaluatorMessage, aiperf_results::accuracy::EvaluatorProblem,
    aiperf_results::accuracy::EvaluatorProblemPage, aiperf_results::accuracy::EvaluatorWorkerError,
    aiperf_results::accuracy::ProblemId,
};
use {
    aiperf_results::accuracy::grade_protocol::GRADER_IDS,
    aiperf_results::accuracy::grade_protocol::GradeItem,
    aiperf_results::accuracy::grade_protocol::GradeResultItem,
    aiperf_results::accuracy::grade_protocol::GraderIdentity,
    aiperf_results::accuracy::grade_protocol::TIMEOUT_EXPOSED_THRESHOLD_MS,
};
use {
    aiperf_results::accuracy::grader_process::GraderPool,
    aiperf_results::accuracy::grader_process::GraderProcessError,
    aiperf_results::accuracy::grader_process::default_pool_size,
};
use {
    aiperf_results::accuracy::worker::NativeGradeExport,
    aiperf_results::accuracy::worker::NativeGradeExportItem,
};

use crate::capture::accuracy::registry::AccuracyRegistry;
use aiperf_results::accuracy::Grader;
use {
    aiperf_workloads::accuracy::benchmarks::BenchmarkConfig,
    aiperf_workloads::accuracy::benchmarks::BenchmarkProblem,
    aiperf_workloads::accuracy::benchmarks::DatasetResolver,
};

/// The grade/v1 id LiveCodeBench keeps on the native-isolated route.
const CODE_EXECUTION_GRADER_ID: &str = "code_execution";

/// One fully-loaded native benchmark: prepared problems, per-problem ground
/// truth, and the resolved grader.
struct Loaded {
    grader: Rc<dyn Grader>,
    problems: Vec<EvaluatorProblem>,
    /// `problem_id -> (task, ground_truth)`.
    truth: HashMap<String, (String, String)>,
}

/// Whether `load` starts the grade/v1 grader pool for the `python` engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraderPoolStart {
    /// Start the pool at load: the run path's pre-dispatch refusal — a
    /// missing or mismatched grading environment fails before readiness.
    AtLoad,
    /// Never start the pool. For loads that never grade (prepared-input
    /// archive creation, which reads problems and nothing else): precache
    /// behavior is unchanged by the pool, and a pool-less `python`-engine
    /// evaluator still refuses closed if grading is attempted.
    Never,
}

/// Resolve the engine for a run: the authored selection wins; an omitted one
/// takes the grader's documented per-grader default (native where the
/// Rust grader is proven equivalent to the oracle, otherwise `python`). A
/// grader the grade/v1 pool does not serve (`pool_served == false`) has no
/// Python route, so its omitted default is native.
fn resolve_engine(
    authored: Option<GraderEngine>,
    grader_id: &str,
    pool_served: bool,
) -> GraderEngine {
    authored.unwrap_or_else(|| {
        if pool_served {
            aiperf_core::model::metrics::default_engine_for(grader_id)
        } else {
            GraderEngine::Native
        }
    })
}

/// In-process native evaluator over the [`AccuracyRegistry`].
pub struct NativeEvaluator {
    registry: AccuracyRegistry,
    resolver: Rc<dyn DatasetResolver>,
    /// The authored engine selection; `None` means the author omitted it.
    authored_engine: Option<GraderEngine>,
    /// The engine resolved for the loaded grader; `None` until `load`.
    engine: Option<GraderEngine>,
    pool_start: GraderPoolStart,
    identity: EvaluatorIdentity,
    loaded: Option<Loaded>,
    grade_export: Option<NativeGradeExport>,
    pool: Option<GraderPool>,
    /// Pool-side disclosures accumulated across finalize batches.
    raised_count: u64,
    timeout_exposed_count: u64,
}

impl NativeEvaluator {
    /// Builds a native evaluator over the built-in benchmark registry, grading
    /// with the authored `engine` (`None` resolves per grader at load);
    /// `pool_start` controls whether the `python` engine's grade/v1 pool
    /// starts at load.
    pub fn new(
        resolver: Rc<dyn DatasetResolver>,
        engine: Option<GraderEngine>,
        pool_start: GraderPoolStart,
    ) -> Self {
        Self {
            registry: AccuracyRegistry::builtin(),
            resolver,
            authored_engine: engine,
            engine: None,
            pool_start,
            identity: native_identity(),
            loaded: None,
            grade_export: None,
            pool: None,
            raised_count: 0,
            timeout_exposed_count: 0,
        }
    }

    /// True when the built-in registry has a native implementation for `benchmark`.
    pub fn supports(benchmark: &str) -> bool {
        AccuracyRegistry::builtin().benchmark(benchmark).is_ok()
    }

    fn loaded(&self) -> Result<&Loaded, EvaluatorWorkerError> {
        self.loaded.as_ref().ok_or_else(|| {
            EvaluatorWorkerError::Protocol("native evaluator used before load".into())
        })
    }

    /// Drop everything an earlier load resolved — its grader, engine, pool,
    /// pool identity and pool disclosures — so a failed or differently
    /// resolved reload can never grade through a stale route.
    async fn retire_previous_load(&mut self) {
        self.loaded = None;
        self.engine = None;
        self.raised_count = 0;
        self.timeout_exposed_count = 0;
        // `shutdown` drops the pool but keeps the pool identity for the
        // closing report, so the identity resets whether or not a pool is
        // still live.
        self.identity = native_identity();
        if let Some(mut pool) = self.pool.take() {
            // The pool's `Drop` signals every member's process group, so an
            // unclean orderly shutdown still leaves nothing running; it must
            // not fail the new load.
            if let Err(error) = pool.shutdown().await {
                tracing::warn!(%error, "retiring the previous grader pool failed; members are killed on drop");
            }
        }
    }

    /// Start the grade/v1 grader pool and adopt its validated environment as
    /// the evaluator identity.
    async fn start_pool(&mut self, grader_id: &str) -> Result<GraderPool, EvaluatorWorkerError> {
        // Only the pins this grader actually uses are enforced, so a
        // pure-regex grader starts on a plain wheel install while a Lighteval
        // grader still fails closed without the accuracy extra.
        let pool = GraderPool::start(
            default_pool_size(),
            aiperf_results::accuracy::grade_protocol::ExpectedEnvironment::for_grader(grader_id),
        )
        .await
        .map_err(map_pool_startup_error)?;
        self.identity = pool_identity(pool.identity(), pool.interpreter());
        Ok(pool)
    }

    /// Grade one batch through the grade/v1 pool, projecting `graded` entries
    /// onto the canonical seam and removing `raised` items from the accuracy
    /// population (the oracle record processor's semantics).
    async fn grade_batch_oracle(
        &mut self,
        items: &[EvaluatorGradeItem],
    ) -> Result<EvaluatorGradeBatch, EvaluatorWorkerError> {
        let Self {
            loaded,
            pool,
            raised_count,
            timeout_exposed_count,
            grade_export,
            ..
        } = self;
        let loaded = loaded.as_ref().ok_or_else(|| {
            EvaluatorWorkerError::Protocol("native evaluator used before load".into())
        })?;
        let pool = pool.as_mut().ok_or_else(|| {
            EvaluatorWorkerError::Protocol("Python grader pool is not running".into())
        })?;
        let grader_id = loaded.grader.export_name();
        if !GRADER_IDS.contains(&grader_id) {
            return Err(EvaluatorWorkerError::Protocol(format!(
                "grader {grader_id:?} is not served by the Python grader pool"
            )));
        }

        let mut wire_items = Vec::with_capacity(items.len());
        for (index, item) in items.iter().enumerate() {
            let (_task, ground_truth) =
                loaded.truth.get(item.problem_id.as_str()).ok_or_else(|| {
                    EvaluatorWorkerError::Protocol(format!(
                        "grade for unknown problem_id {:?}",
                        item.problem_id.as_str()
                    ))
                })?;
            wire_items.push(GradeItem {
                index: index as u32,
                response: item.response.clone(),
                ground_truth: ground_truth.clone(),
            });
        }
        let results = pool
            .grade(grader_id, &wire_items)
            .await
            .map_err(map_pool_grading_error)?;
        if results.len() != items.len() {
            return Err(EvaluatorWorkerError::Protocol(format!(
                "Python grader pool returned {} outcomes for {} submitted items",
                results.len(),
                items.len()
            )));
        }

        let mut graded = Vec::with_capacity(items.len());
        let mut raised = Vec::new();
        let mut export_items = Vec::with_capacity(items.len());
        for (position, (item, outcome)) in items.iter().zip(results).enumerate() {
            let (task, _) = loaded.truth.get(item.problem_id.as_str()).ok_or_else(|| {
                EvaluatorWorkerError::Protocol(format!(
                    "grade for unknown problem_id {:?}",
                    item.problem_id.as_str()
                ))
            })?;
            match outcome {
                GradeResultItem::Graded(graded_item) => {
                    if graded_item.index as usize != position {
                        return Err(EvaluatorWorkerError::Protocol(
                            "Python grader pool returned an out-of-position result".into(),
                        ));
                    }
                    if graded_item.elapsed_ms >= TIMEOUT_EXPOSED_THRESHOLD_MS {
                        *timeout_exposed_count += 1;
                    }
                    graded.push(EvaluatorGrade {
                        problem_id: item.problem_id.clone(),
                        task: task.clone(),
                        correct: graded_item.correct,
                        unparsed: graded_item.unparsed,
                        confidence: graded_item.confidence,
                        reasoning: graded_item.reasoning.clone(),
                        extracted_answer: Some(graded_item.extracted_answer.clone()),
                    });
                    export_items.push(NativeGradeExportItem {
                        problem_id: item.problem_id.clone(),
                        task: task.clone(),
                        result: aiperf_core::model::metrics::accuracy::GradingResult {
                            correct: graded_item.correct,
                            unparsed: graded_item.unparsed,
                            confidence: Some(graded_item.confidence),
                            extracted: Some(graded_item.extracted_answer),
                            ground_truth: Some(graded_item.ground_truth),
                            reasoning: Some(graded_item.reasoning),
                        },
                        grader_elapsed_ms: Some(graded_item.elapsed_ms),
                    });
                }
                GradeResultItem::Raised(raised_item) => {
                    if raised_item.index as usize != position {
                        return Err(EvaluatorWorkerError::Protocol(
                            "Python grader pool returned an out-of-position raise".into(),
                        ));
                    }
                    *raised_count += 1;
                    raised.push(EvaluatorGradeRaised {
                        problem_id: item.problem_id.clone(),
                        task: task.clone(),
                        exception_type: raised_item.exception_type,
                        index: position,
                    });
                }
            }
        }
        *grade_export = Some(NativeGradeExport {
            // The oracle record processor writes the plugin registry id
            // (`grader_name=self._grader_name`), never the grader class name.
            grader_name: grader_id,
            items: export_items,
        });
        Ok(EvaluatorGradeBatch {
            items: graded,
            raised,
        })
    }
}

/// The synthetic identity a native-engine evaluator reports (no Python
/// runtime; never mistaken for an oracle identity).
///
/// The CLI's pre-backend placeholder reports this same value, so the two agree
/// while no backend has been chosen. Every reader observes the identity only
/// after load, so a Python backend replaces this value before anything reads it.
pub fn native_identity() -> EvaluatorIdentity {
    EvaluatorIdentity {
        protocol: EVALUATOR_PROTOCOL_VERSION,
        worker_version: concat!("aiperf-accuracy-native/", env!("CARGO_PKG_VERSION")).to_string(),
        python_version: "none".to_string(),
        python_executable: "none".to_string(),
        packages: Default::default(),
        worker_source_sha256: "native".to_string(),
        dependency_lock_sha256: None,
        container_digest: None,
        capabilities: vec![
            "load".to_string(),
            "next_problems".to_string(),
            "grade_batch".to_string(),
            "shutdown".to_string(),
        ],
    }
}

/// The evaluator-block identity for a pool-graded run: the validated pool
/// facts, so the block never claims a Python-free environment it did not use.
fn pool_identity(identity: &GraderIdentity, interpreter: &std::path::Path) -> EvaluatorIdentity {
    EvaluatorIdentity {
        protocol: EVALUATOR_PROTOCOL_VERSION,
        worker_version: identity.build_identity.clone(),
        python_version: identity.python.version.clone(),
        python_executable: interpreter.display().to_string(),
        packages: identity
            .packages
            .iter()
            .map(|(name, version)| (name.clone(), Some(version.clone())))
            .collect(),
        worker_source_sha256: identity.grader_source_sha256.clone(),
        dependency_lock_sha256: identity.lock_sha256.clone(),
        container_digest: None,
        capabilities: vec![
            "load".to_string(),
            "next_problems".to_string(),
            "grade_batch".to_string(),
            "shutdown".to_string(),
        ],
    }
}

/// Map a benchmark ([`aiperf_workloads::accuracy::AccuracyError`]) or grader
/// ([`aiperf_results::accuracy::GraderError`]) failure to the evaluator
/// infrastructure error channel.
fn infra(error: impl std::fmt::Display) -> EvaluatorWorkerError {
    EvaluatorWorkerError::Protocol(error.to_string())
}

/// The two remedies every fail-closed oracle startup diagnostic names (the
/// `python` engine is the default for the unproven oracle graders, so
/// the second remedy is selecting
/// the explicit `native` engine, which needs no grading environment).
const PYTHON_ENGINE_STARTUP_REMEDIES: &str = "install the accuracy extra \
     (pip install 'aiperf[accuracy]') or select the native engine \
     (--accuracy-grader-engine native) — native grading needs no grading \
     environment but is not comparable with Python AIPerf";

/// Startup failures are pre-dispatch refusals that name the mismatch and the
/// two remedies.
fn map_pool_startup_error(error: GraderProcessError) -> EvaluatorWorkerError {
    match &error {
        GraderProcessError::InterpreterUnavailable { .. }
        | GraderProcessError::InterpreterUnsupported(_)
        | GraderProcessError::PinMismatch(_)
        | GraderProcessError::DegradedMode(_)
        | GraderProcessError::PythonProgram(_)
        | GraderProcessError::IdentityInconsistent(_)
        | GraderProcessError::ProtocolMismatch(_)
        | GraderProcessError::Discovery => EvaluatorWorkerError::Protocol(format!(
            "python grading engine failed to start: {error}; remedies: {PYTHON_ENGINE_STARTUP_REMEDIES}"
        )),
        other => EvaluatorWorkerError::Protocol(format!(
            "python grading engine failed to start: {other}"
        )),
    }
}

/// A mid-run pool fault refuses truthfully: the accuracy evaluation fails
/// rather than scoring partial results.
fn map_pool_grading_error(error: GraderProcessError) -> EvaluatorWorkerError {
    EvaluatorWorkerError::Protocol(format!(
        "python grading engine faulted mid-run; the accuracy evaluation fails with no partial scoring: {error}"
    ))
}

/// Convert a native [`BenchmarkProblem`] into the wire [`EvaluatorProblem`],
/// returning the `(task, ground_truth)` retained for grading.
///
/// Crate-visible so tests can drive the exact production conversion from real
/// benchmark output into the evaluator row.
pub(crate) fn to_wire(
    problem: BenchmarkProblem,
) -> Result<(EvaluatorProblem, (String, String)), EvaluatorWorkerError> {
    let problem_id = ProblemId::new(problem.id.clone()).map_err(EvaluatorWorkerError::Protocol)?;
    let task = problem.task.as_str().to_string();
    let messages: Vec<EvaluatorMessage> = problem
        .messages
        .iter()
        .map(|message| EvaluatorMessage {
            role: message.role.clone(),
            content: Value::String(message.content.clone()),
        })
        .collect();
    // Plain-text prompt for token accounting / completions endpoints: the
    // benchmark's flat prompt (few-shot examples inline), with the resolved
    // system prompt already prefixed by `RegisteredBenchmark::load_problems`
    // — the same surface the canonical worker ships as its wire `prompt`.
    // It is not derivable from `messages`, which split few-shot pairs into
    // separate turns (MMLU) and never inline the system prompt.
    let prompt = problem.prompt;
    let wire = EvaluatorProblem {
        problem_id,
        task: task.clone(),
        prompt,
        messages,
        generation: EvaluatorGenerationConfig {
            max_tokens: problem.generation.max_tokens,
            temperature: problem.generation.temperature,
            top_p: problem.generation.top_p,
            stop: problem.generation.stop.clone(),
        },
    };
    Ok((wire, (task, problem.ground_truth)))
}

#[async_trait(?Send)]
impl AccuracyEvaluator for NativeEvaluator {
    fn supports_native_grade_export(&self) -> bool {
        true
    }

    fn identity(&self) -> &EvaluatorIdentity {
        &self.identity
    }

    async fn load(
        &mut self,
        benchmark: &str,
        config: &EvaluatorLoadConfig,
    ) -> Result<EvaluatorLoadResult, EvaluatorWorkerError> {
        self.load_with_grader(benchmark, config, None).await
    }

    async fn load_with_grader(
        &mut self,
        benchmark: &str,
        config: &EvaluatorLoadConfig,
        grader: Option<&str>,
    ) -> Result<EvaluatorLoadResult, EvaluatorWorkerError> {
        self.grade_export = None;
        // Every load resolves its own engine and environment: a pool started
        // for an earlier load was validated for that grader's pins only, and a
        // load that now resolves native must not keep routing grades to it.
        self.retire_previous_load().await;
        let registered = self.registry.benchmark(benchmark).map_err(infra)?;
        let meta = registered.metadata;

        let bench_config = BenchmarkConfig {
            tasks: config.tasks.clone().unwrap_or_default(),
            n_shots: config.n_shots.unwrap_or(meta.default_n_shots),
            enable_cot: config.enable_cot.unwrap_or(meta.default_enable_cot),
            max_problems: config.max_problems,
            max_tokens: config.max_tokens,
        };

        let resolved = self.resolver.resolve(meta.name).await.map_err(infra)?;
        let native_problems = registered
            .load_problems(
                resolved.source.as_ref(),
                &bench_config,
                config.system_prompt.as_deref(),
            )
            .map_err(infra)?;

        let grader_name = grader
            .map(str::to_string)
            .unwrap_or_else(|| meta.default_grader.to_string());
        let grader_impl = self.registry.grader(&grader_name).map_err(infra)?;

        // The authored selection wins; an omitted selection takes the
        // grader's documented default (native where the Rust grader is
        // proven equivalent to the oracle or the pool cannot serve it,
        // otherwise the oracle-backed Python engine). Resolution belongs here because the grader id is
        // only known after the benchmark default or the override resolves.
        //
        // The pool serves only the in-tree graders whose ids are in the closed
        // oracle set. An extension grader that reuses an oracle id as its
        // `export_name` is still the extension's code, so it is not pool
        // served: routing it to the pool would silently replace it with the
        // oracle class.
        let export_name = grader_impl.export_name();
        let pool_served =
            GRADER_IDS.contains(&export_name) && self.registry.grader_is_in_tree(&grader_name);
        let engine = resolve_engine(self.authored_engine, export_name, pool_served);
        self.engine = Some(engine);

        // The python engine starts its grader pool at load, before readiness
        // and dispatch: a missing or mismatched grading environment is an
        // immediate, pre-dispatch refusal. Loads that never
        // grade skip the start (GraderPoolStart::Never — the archive-creation
        // path, keeping precache behavior unchanged). LiveCodeBench's
        // code_execution grader keeps its native-isolated route and needs no
        // pool.
        if engine == GraderEngine::Python
            && self.pool_start == GraderPoolStart::AtLoad
            && export_name != CODE_EXECUTION_GRADER_ID
        {
            // A grader the pool does not serve (one linked through the open
            // registry, including one reusing an oracle id) has no Python
            // route, so an explicit `python` selection for it refuses before
            // any pool start or dispatch rather than starting an environment
            // that cannot grade it.
            if !pool_served {
                return Err(EvaluatorWorkerError::Protocol(format!(
                    "grader {grader_name:?} (export id {export_name:?}) is not served by the \
                     python grading engine, which runs only the vendored Python AIPerf graders; select \
                     the native grading engine for it"
                )));
            }
            self.pool = Some(self.start_pool(export_name).await?);
        }

        let mut problems = Vec::with_capacity(native_problems.len());
        let mut truth = HashMap::with_capacity(native_problems.len());
        for native in native_problems {
            let id = native.id.clone();
            let (wire, ground) = to_wire(native)?;
            truth.insert(id, ground);
            problems.push(wire);
        }

        let dataset = EvaluatorDatasetIdentity {
            provider: "aiperf-accuracy-native".to_string(),
            benchmark: Some(meta.name.to_string()),
            repository: Some(resolved.identity.repository),
            subset: resolved.identity.subset,
            revision: Some(resolved.identity.revision),
            evaluation_splits: resolved.identity.evaluation_splits,
            task_version: None,
        };

        let result = EvaluatorLoadResult {
            benchmark: meta.name.to_string(),
            problem_count: problems.len(),
            dataset,
            grader: grader_name,
        };

        self.loaded = Some(Loaded {
            grader: grader_impl,
            problems,
            truth,
        });
        Ok(result)
    }

    async fn next_problems(
        &mut self,
        offset: usize,
        limit: usize,
    ) -> Result<EvaluatorProblemPage, EvaluatorWorkerError> {
        let loaded = self.loaded()?;
        let total = loaded.problems.len();
        let start = offset.min(total);
        let end = start.saturating_add(limit).min(total);
        let items = loaded.problems[start..end].to_vec();
        Ok(EvaluatorProblemPage {
            items,
            next_offset: end,
            done: end >= total,
        })
    }

    async fn grade_batch(
        &mut self,
        items: &[EvaluatorGradeItem],
    ) -> Result<EvaluatorGradeBatch, EvaluatorWorkerError> {
        self.grade_export = None;
        // The resolved engine, not the mere presence of a pool, selects the
        // route: only a python-engine load grades through the pool.
        if self.engine == Some(GraderEngine::Python) && self.pool.is_some() {
            return self.grade_batch_oracle(items).await;
        }
        let loaded = self.loaded()?;
        // A pool-less `python`-engine evaluator exists only on a
        // never-grading load (GraderPoolStart::Never) — LiveCodeBench's
        // code_execution grader keeps its native-isolated route.
        // No other grader may silently grade natively under the python
        // engine.
        if self.engine == Some(GraderEngine::Python)
            && loaded.grader.export_name() != CODE_EXECUTION_GRADER_ID
        {
            return Err(EvaluatorWorkerError::Protocol(
                "Python grader pool is not running".into(),
            ));
        }
        let mut export = NativeGradeExport {
            grader_name: loaded.grader.export_name(),
            items: Vec::with_capacity(items.len()),
        };
        let mut graded = Vec::with_capacity(items.len());
        for item in items {
            let key = item.problem_id.as_str();
            let (task, ground_truth) = loaded.truth.get(key).ok_or_else(|| {
                EvaluatorWorkerError::Protocol(format!("grade for unknown problem_id {key:?}"))
            })?;
            let result = loaded
                .grader
                .grade(&item.response, ground_truth)
                .await
                .map_err(infra)?;
            let confidence = result
                .confidence
                .filter(|value| value.is_finite() && (0.0..=1.0).contains(value))
                .ok_or_else(|| {
                    EvaluatorWorkerError::Protocol(
                        "native grader returned missing or invalid confidence".to_string(),
                    )
                })?;
            let reasoning = result.reasoning.as_ref().ok_or_else(|| {
                EvaluatorWorkerError::Protocol(
                    "native grader returned missing explanation".to_string(),
                )
            })?;
            if result.ground_truth.is_none() || result.extracted.is_none() {
                return Err(EvaluatorWorkerError::Protocol(
                    "native grader returned missing expected or actual".to_string(),
                ));
            }
            graded.push(EvaluatorGrade {
                problem_id: item.problem_id.clone(),
                task: task.clone(),
                correct: result.correct,
                unparsed: result.unparsed,
                confidence,
                reasoning: reasoning.clone(),
                extracted_answer: result.extracted.clone(),
            });
            export.items.push(NativeGradeExportItem {
                problem_id: item.problem_id.clone(),
                task: task.clone(),
                result,
                // The native engine has no per-item oracle wall time.
                grader_elapsed_ms: None,
            });
        }
        self.grade_export = Some(export);
        Ok(EvaluatorGradeBatch {
            items: graded,
            raised: Vec::new(),
        })
    }

    fn take_native_grade_export(&mut self) -> Option<NativeGradeExport> {
        self.grade_export.take()
    }

    fn grader_engine_report(&self) -> Option<GraderEngineReportInfo> {
        // Before `load` resolves the per-grader default there is no engine to
        // report; the run has not graded.
        let engine = self.engine?;
        let mut grader_routes = BTreeMap::new();
        if self
            .loaded
            .as_ref()
            .is_some_and(|loaded| loaded.grader.export_name() == CODE_EXECUTION_GRADER_ID)
        {
            grader_routes.insert(
                CODE_EXECUTION_GRADER_ID.to_string(),
                "native-isolated".to_string(),
            );
        }
        match (engine, self.pool.as_ref()) {
            (GraderEngine::Python, Some(pool)) => {
                let identity = pool.identity();
                Some(GraderEngineReportInfo {
                    engine: engine.as_str().to_string(),
                    python_pool: Some(PythonPoolIdentityInfo {
                        build_identity: identity.build_identity.clone(),
                        oracle_revision: identity.oracle_revision.clone(),
                        grader_source_sha256: identity.grader_source_sha256.clone(),
                        python_implementation: identity.python.implementation.clone(),
                        python_version: identity.python.version.clone(),
                        python_unicode_version: identity.python.unicode_version.clone(),
                        packages: identity.packages.clone(),
                        optional_dependency_mode: identity.optional_dependency_mode.clone(),
                        graders: identity.graders.clone(),
                        hash_seed: identity.hash_seed.clone(),
                        lock_sha256: identity.lock_sha256.clone(),
                        reference_environment: identity.reference_environment,
                        pool_size: pool.size(),
                        raised: self.raised_count,
                        timeout_exposed: self.timeout_exposed_count,
                    }),
                    native: None,
                    grader_routes,
                })
            }
            // Python engine with no pool: the run's grader keeps the
            // native-isolated route (LiveCodeBench), so there is no pool
            // identity to report; the route is still disclosed.
            (GraderEngine::Python, None) if !grader_routes.is_empty() => {
                Some(GraderEngineReportInfo {
                    engine: engine.as_str().to_string(),
                    python_pool: None,
                    native: None,
                    grader_routes,
                })
            }
            (GraderEngine::Python, None) => None,
            (GraderEngine::Native, _) => Some(GraderEngineReportInfo {
                engine: engine.as_str().to_string(),
                python_pool: None,
                native: Some(NativeEngineIdentityInfo {
                    crate_version: env!("CARGO_PKG_VERSION").to_string(),
                    disclosure: aiperf_core::model::report::report_output::NATIVE_ENGINE_DISCLOSURE
                        .to_string(),
                }),
                grader_routes,
            }),
        }
    }

    async fn shutdown(&mut self) -> Result<(), EvaluatorWorkerError> {
        self.grade_export = None;
        if let Some(mut pool) = self.pool.take() {
            pool.shutdown()
                .await
                .map_err(|error| EvaluatorWorkerError::Protocol(error.to_string()))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every fail-closed oracle startup refusal names the two remedies —
    /// including the unusable-override case, which is raised before the pool's
    /// own discovery runs and must not fall through to the bare arm.
    #[test]
    fn startup_refusals_name_the_remedies() {
        for error in [
            GraderProcessError::PythonProgram(
                "AIPERF_ACCURACY_PYTHON names /nope, which is not an existing file".to_string(),
            ),
            GraderProcessError::Discovery,
            GraderProcessError::PinMismatch("lighteval 0.12.0".to_string()),
        ] {
            let message = map_pool_startup_error(error).to_string();
            assert!(
                message.contains(PYTHON_ENGINE_STARTUP_REMEDIES),
                "{message}"
            );
        }
    }

    /// An authored selection always wins; an omitted one resolves per grader,
    /// so the same benchmark can default to native or Python depending on the
    /// grader it actually uses.
    #[test]
    fn omitted_engine_resolves_per_grader() {
        assert_eq!(
            resolve_engine(Some(GraderEngine::Python), "exact_match", true),
            GraderEngine::Python,
            "an authored python selection overrides the native default"
        );
        assert_eq!(
            resolve_engine(Some(GraderEngine::Native), "math", true),
            GraderEngine::Native,
            "an authored native selection overrides the python default"
        );
        assert_eq!(
            resolve_engine(None, "exact_match", true),
            GraderEngine::Native,
            "the proven-equivalent grader defaults to native"
        );
        assert_eq!(
            resolve_engine(None, "math", true),
            GraderEngine::Python,
            "an unproven grader defaults to the oracle-backed engine"
        );
        assert_eq!(
            resolve_engine(None, "math", false),
            GraderEngine::Native,
            "a grader the pool does not serve (an extension reusing an oracle id) defaults native"
        );
    }

    /// Every pool-served oracle id defaults to `python` unless it is on the
    /// explicit proven-equivalent allowlist, so adding an id to `GRADER_IDS`
    /// without classifying it cannot silently default it native.
    #[test]
    fn every_pool_served_grader_defaults_python_unless_proven() {
        const PROVEN_EQUIVALENT: [&str; 1] = ["exact_match"];
        for grader in GRADER_IDS {
            let expected = if PROVEN_EQUIVALENT.contains(&grader) {
                GraderEngine::Native
            } else {
                GraderEngine::Python
            };
            assert_eq!(
                aiperf_core::model::metrics::default_engine_for(grader),
                expected,
                "{grader}"
            );
        }
    }

    /// Every spelling the registry accepts for an in-tree grader resolves to
    /// the same default engine as that grader's oracle id, so the public
    /// `default_engine_for` cannot fail open to native for an alias.
    #[test]
    fn every_in_tree_spelling_defaults_like_its_oracle_id() {
        let registry = AccuracyRegistry::builtin();
        for spelling in registry.grader_spellings() {
            let plugin_id = registry
                .grader_plugin_id(spelling)
                .expect("a registered spelling has a plugin id");
            // `code_execution` may be unavailable on this host (no sandbox);
            // where the grader constructs, its export id is the plugin id.
            if let Ok(grader) = registry.grader(spelling) {
                assert_eq!(grader.export_name(), plugin_id, "{spelling}");
            }
            for variant in [
                spelling.to_string(),
                spelling.to_uppercase(),
                spelling.replace('_', "-"),
            ] {
                assert_eq!(
                    aiperf_core::model::metrics::default_engine_for(&variant),
                    aiperf_core::model::metrics::default_engine_for(plugin_id),
                    "{variant:?} must resolve like {plugin_id}"
                );
            }
        }
    }

    /// Every in-tree grader that declares an oracle id is recognized as in
    /// tree, so the pool keeps serving the built-in oracle graders.
    #[test]
    fn in_tree_oracle_graders_are_pool_served() {
        let registry = AccuracyRegistry::builtin();
        let mut served = std::collections::BTreeSet::new();
        for name in registry.grader_names() {
            assert!(registry.grader_is_in_tree(name), "{name}");
            // `code_execution` may be unavailable on this host (no sandbox);
            // it is not an oracle pool id, so skipping it loses nothing.
            if let Ok(grader) = registry.grader(name)
                && GRADER_IDS.contains(&grader.export_name())
            {
                served.insert(grader.export_name());
            }
        }
        assert_eq!(
            served,
            GRADER_IDS.into_iter().collect(),
            "every oracle id has an in-tree grader"
        );
    }
}
