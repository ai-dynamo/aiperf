// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Third-party accuracy extension proof.
//!
//! This integration target is a crate *outside* `aiperf-workloads`, so it sees
//! exactly the surface a linked third-party extension crate sees. It declares
//! one accuracy benchmark and one accuracy grader against the public link-time
//! registration slices, then proves the native registry and the native
//! evaluator resolve and use them:
//!
//! - `AccuracyRegistry::builtin()` (what `NativeEvaluator` builds) resolves the
//!   declared benchmark and grader, including aliases.
//! - `NativeEvaluator::supports` reports the declared benchmark as natively
//!   supported, so `NativeFirstEvaluator` never spawns the Python fallback.
//! - `load_with_grader` + `next_problems` + `grade_batch` run the declared
//!   benchmark and grade through the declared grader.

use std::collections::BTreeMap;
use std::rc::Rc;

use aiperf_core::model::exchange::wire::OpenAiChatMessage;
use aiperf_core::model::metrics::GraderEngine;
use aiperf_core::model::metrics::accuracy::GradingResult;
use aiperf_core::model::report::accuracy_output::{CorrelationId, TaskId};
use aiperf_core::registry::declaration_origin::DeclarationOrigin;
use aiperf_engine::capture::accuracy::native::{GraderPoolStart, NativeEvaluator};
use aiperf_engine::capture::accuracy::registry::AccuracyRegistry;
use aiperf_results::accuracy::{
    AccuracyEvaluator, EvaluatorGradeItem, EvaluatorLoadConfig, Grader, GraderError,
    GraderRegistration,
};
use aiperf_workloads::accuracy::AccuracyError;
use aiperf_workloads::accuracy::benchmarks::{
    AccuracyBenchmark, BenchmarkConfig, BenchmarkMetadata, BenchmarkProblem, BenchmarkRegistration,
    DatasetIdentity, DatasetResolver, DatasetSource, DatasetSplit, GenerationConfig,
    InMemoryDatasetSource, ResolvedDataset,
};
use async_trait::async_trait;
use serde_json::{Value, json};

/// Third-party benchmark: one problem per test-split row.
struct ThirdPartyBenchmark;

impl AccuracyBenchmark for ThirdPartyBenchmark {
    fn name(&self) -> &'static str {
        "third-party-bench"
    }

    fn load_problems(
        &self,
        source: &dyn DatasetSource,
        _config: &BenchmarkConfig,
    ) -> Result<Vec<BenchmarkProblem>, AccuracyError> {
        let rows = source.load_rows(DatasetSplit::Test)?;
        Ok(rows
            .iter()
            .enumerate()
            .map(|(index, row)| {
                let prompt = row["prompt"].as_str().unwrap_or_default().to_string();
                BenchmarkProblem {
                    id: format!("third-party-{index}"),
                    correlation_id: CorrelationId::new(format!("third-party-{index}")),
                    task: TaskId::new("third-party-task"),
                    messages: vec![OpenAiChatMessage::user(prompt.clone())],
                    prompt,
                    ground_truth: row["answer"].as_str().unwrap_or_default().to_string(),
                    generation: GenerationConfig {
                        max_tokens: 8,
                        temperature: None,
                        top_p: None,
                        stop: Vec::new(),
                    },
                    metadata: BTreeMap::new(),
                }
            })
            .collect())
    }
}

/// Third-party grader: trimmed exact match.
struct ThirdPartyGrader;

#[async_trait(?Send)]
impl Grader for ThirdPartyGrader {
    fn name(&self) -> &'static str {
        "third-party-grader"
    }

    fn export_name(&self) -> &'static str {
        "third_party_grader"
    }

    async fn grade(
        &self,
        response_text: &str,
        ground_truth: &str,
    ) -> Result<GradingResult, GraderError> {
        // The native grading path requires every result to carry the extracted
        // answer and the expected answer alongside confidence and reasoning
        // (`aiperf_engine::capture::accuracy::native` refuses a result with
        // "missing expected or actual"), so the fixture honors the same
        // contract a real third-party grader must.
        Ok(GradingResult {
            correct: response_text.trim() == ground_truth.trim(),
            unparsed: false,
            confidence: Some(1.0),
            extracted: Some(response_text.trim().to_string()),
            ground_truth: Some(ground_truth.trim().to_string()),
            reasoning: Some("third-party grader".to_string()),
        })
    }
}

static THIRD_PARTY_METADATA: BenchmarkMetadata = BenchmarkMetadata {
    name: "third-party-bench",
    plugin_id: "third_party_bench",
    aliases: &["third_party_bench"],
    default_grader: "third-party-grader",
    default_n_shots: 0,
    default_enable_cot: false,
    default_system_prompt: None,
};

#[linkme::distributed_slice(aiperf_workloads::accuracy::benchmarks::BENCHMARK_REGISTRATIONS)]
static THIRD_PARTY_BENCHMARK_REGISTRATION: BenchmarkRegistration = BenchmarkRegistration {
    origin: DeclarationOrigin {
        module: module_path!(),
        line: line!(),
        column: column!(),
        implementation: "ThirdPartyBenchmark",
    },
    metadata: &THIRD_PARTY_METADATA,
    factory: || Box::new(ThirdPartyBenchmark),
};

#[linkme::distributed_slice(aiperf_results::accuracy::GRADER_REGISTRATIONS)]
static THIRD_PARTY_GRADER_REGISTRATION: GraderRegistration = GraderRegistration {
    origin: DeclarationOrigin {
        module: module_path!(),
        line: line!(),
        column: column!(),
        implementation: "ThirdPartyGrader",
    },
    name: "third-party-grader",
    plugin_id: "third_party_grader",
    aliases: &["third_party_grader"],
    factory: || Rc::new(ThirdPartyGrader),
};

/// An extension grader that reuses the oracle `math` id as its export name.
/// It is still the extension's code, so it must grade natively rather than be
/// silently replaced by the oracle class in the grade/v1 pool.
struct CollidingGrader;

#[async_trait(?Send)]
impl Grader for CollidingGrader {
    fn name(&self) -> &'static str {
        "colliding-grader"
    }

    fn export_name(&self) -> &'static str {
        "math"
    }

    async fn grade(
        &self,
        response_text: &str,
        ground_truth: &str,
    ) -> Result<GradingResult, GraderError> {
        Ok(GradingResult {
            correct: response_text.trim() == ground_truth.trim(),
            unparsed: false,
            confidence: Some(1.0),
            extracted: Some(response_text.trim().to_string()),
            ground_truth: Some(ground_truth.trim().to_string()),
            reasoning: Some("colliding extension grader".to_string()),
        })
    }
}

#[linkme::distributed_slice(aiperf_results::accuracy::GRADER_REGISTRATIONS)]
static COLLIDING_GRADER_REGISTRATION: GraderRegistration = GraderRegistration {
    origin: DeclarationOrigin {
        module: module_path!(),
        line: line!(),
        column: column!(),
        implementation: "CollidingGrader",
    },
    name: "colliding-grader",
    plugin_id: "colliding_grader",
    aliases: &[],
    factory: || Rc::new(CollidingGrader),
};

/// Resolver serving the third-party benchmark's rows in memory.
struct ThirdPartyResolver;

#[async_trait(?Send)]
impl DatasetResolver for ThirdPartyResolver {
    async fn resolve(&self, benchmark: &str) -> Result<ResolvedDataset, AccuracyError> {
        assert_eq!(benchmark, "third-party-bench");
        Ok(ResolvedDataset {
            source: Box::new(InMemoryDatasetSource::new(
                Vec::new(),
                vec![json!({"prompt": "What is 2 + 2?", "answer": "4"})],
            )),
            identity: DatasetIdentity {
                repository: "third-party/dataset".to_string(),
                subset: None,
                revision: "0000000000000000000000000000000000000000".to_string(),
                evaluation_splits: vec!["test".to_string()],
            },
        })
    }
}

fn problem_rows(source: &dyn DatasetSource) -> Vec<Value> {
    source.load_rows(DatasetSplit::Test).unwrap_or_default()
}

#[test]
fn third_party_declarations_resolve_through_the_native_registry() {
    let registry = AccuracyRegistry::builtin();

    let benchmark = registry
        .benchmark("third-party-bench")
        .expect("a linked third-party benchmark resolves by canonical name");
    assert_eq!(benchmark.metadata.name, "third-party-bench");
    assert_eq!(benchmark.benchmark.name(), "third-party-bench");
    assert!(
        registry.benchmark("third_party_bench").is_ok(),
        "the third-party benchmark alias resolves"
    );
    assert_eq!(
        registry.benchmark_plugin_id("third-party-bench"),
        Some("third_party_bench"),
        "the third-party benchmark resolves to its product plugin id"
    );

    let grader = registry
        .grader("third-party-grader")
        .expect("a linked third-party grader resolves by canonical name");
    assert_eq!(grader.name(), "third-party-grader");
    assert_eq!(grader.export_name(), "third_party_grader");
    assert!(
        registry.grader("third_party_grader").is_ok(),
        "the third-party grader alias resolves"
    );
    assert_eq!(
        registry.grader_plugin_id("third-party-grader"),
        Some("third_party_grader"),
        "the third-party grader resolves to its product plugin id"
    );

    assert!(
        NativeEvaluator::supports("third-party-bench"),
        "a linked third-party benchmark is natively supported, so no Python fallback is spawned"
    );

    // Additivity: the third-party declaration joins the shared link-time slice
    // rather than perturbing the built-in inventory.
    assert!(
        registry.benchmark("mmlu").is_ok(),
        "the built-in benchmark inventory still resolves in the same binary"
    );
    assert!(
        registry.grader("exact-match").is_ok(),
        "the built-in grader inventory still resolves in the same binary"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn third_party_benchmark_loads_and_grades_through_the_native_evaluator() {
    let mut evaluator = NativeEvaluator::new(
        Rc::new(ThirdPartyResolver),
        Some(GraderEngine::Native),
        GraderPoolStart::Never,
    );

    let loaded = evaluator
        .load_with_grader(
            "third-party-bench",
            &EvaluatorLoadConfig::default(),
            Some("third-party-grader"),
        )
        .await
        .expect("the third-party benchmark loads natively");
    assert_eq!(loaded.benchmark, "third-party-bench");
    assert_eq!(loaded.grader, "third-party-grader");
    assert_eq!(loaded.problem_count, 1);

    let page = evaluator
        .next_problems(0, 10)
        .await
        .expect("the third-party benchmark yields problems");
    assert_eq!(page.items.len(), 1);
    assert_eq!(page.items[0].prompt, "What is 2 + 2?");

    let batch = evaluator
        .grade_batch(&[EvaluatorGradeItem {
            problem_id: page.items[0].problem_id.clone(),
            response: " 4 ".to_string(),
        }])
        .await
        .expect("the third-party grader grades natively");
    assert_eq!(batch.items.len(), 1);
    assert!(batch.items[0].correct);
    assert_eq!(batch.items[0].task, "third-party-task");
}

#[test]
fn third_party_resolver_fixture_serves_the_declared_rows() {
    // Guard the fixture itself: an empty row set would make the evaluator test
    // vacuous rather than proving benchmark loading.
    let source = InMemoryDatasetSource::new(
        Vec::new(),
        vec![json!({"prompt": "What is 2 + 2?", "answer": "4"})],
    );
    let rows = problem_rows(&source);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["answer"], json!("4"));
}

#[tokio::test(flavor = "current_thread")]
async fn omitted_engine_resolves_an_extension_grader_native() {
    // The per-grader default must not route a grader linked through the open
    // registry to the Python pool, which serves only the closed oracle set:
    // with the pool starting at load, a Python resolution would refuse here.
    let mut evaluator =
        NativeEvaluator::new(Rc::new(ThirdPartyResolver), None, GraderPoolStart::AtLoad);
    evaluator
        .load_with_grader(
            "third-party-bench",
            &EvaluatorLoadConfig::default(),
            Some("third-party-grader"),
        )
        .await
        .expect("an omitted engine loads an extension grader natively with no pool");
    let page = evaluator.next_problems(0, 10).await.expect("problems");
    let batch = evaluator
        .grade_batch(&[EvaluatorGradeItem {
            problem_id: page.items[0].problem_id.clone(),
            response: " 4 ".to_string(),
        }])
        .await
        .expect("the extension grader grades natively");
    assert!(batch.items[0].correct);
    let report = evaluator
        .grader_engine_report()
        .expect("a loaded evaluator reports its engine");
    assert_eq!(report.engine, "native");
    assert!(report.python_pool.is_none());
}

#[tokio::test(flavor = "current_thread")]
async fn omitted_engine_keeps_an_extension_reusing_an_oracle_id_native() {
    // `default_engine_for("math")` is python, but this `math` is extension
    // code: an omitted engine must grade it natively with no pool, never hand
    // it to the oracle class.
    let mut evaluator =
        NativeEvaluator::new(Rc::new(ThirdPartyResolver), None, GraderPoolStart::AtLoad);
    evaluator
        .load_with_grader(
            "third-party-bench",
            &EvaluatorLoadConfig::default(),
            Some("colliding-grader"),
        )
        .await
        .expect("an omitted engine loads a colliding extension grader natively");
    let page = evaluator.next_problems(0, 10).await.expect("problems");
    let batch = evaluator
        .grade_batch(&[EvaluatorGradeItem {
            problem_id: page.items[0].problem_id.clone(),
            response: " 4 ".to_string(),
        }])
        .await
        .expect("the colliding extension grader grades natively");
    assert!(batch.items[0].correct);
    assert_eq!(batch.items[0].reasoning, "colliding extension grader");
    let report = evaluator
        .grader_engine_report()
        .expect("a loaded evaluator reports its engine");
    assert_eq!(report.engine, "native");
    assert!(report.python_pool.is_none());
}

#[tokio::test(flavor = "current_thread")]
async fn explicit_python_engine_refuses_an_extension_reusing_an_oracle_id() {
    let mut evaluator = NativeEvaluator::new(
        Rc::new(ThirdPartyResolver),
        Some(GraderEngine::Python),
        GraderPoolStart::AtLoad,
    );
    let error = evaluator
        .load_with_grader(
            "third-party-bench",
            &EvaluatorLoadConfig::default(),
            Some("colliding-grader"),
        )
        .await
        .expect_err("the python engine must not grade extension code with the oracle class");
    let message = error.to_string();
    assert!(
        message.contains("not served by the python grading engine"),
        "{message}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn explicit_python_engine_refuses_an_extension_grader_before_dispatch() {
    let mut evaluator = NativeEvaluator::new(
        Rc::new(ThirdPartyResolver),
        Some(GraderEngine::Python),
        GraderPoolStart::AtLoad,
    );
    let error = evaluator
        .load_with_grader(
            "third-party-bench",
            &EvaluatorLoadConfig::default(),
            Some("third-party-grader"),
        )
        .await
        .expect_err("the python engine has no route for an extension grader");
    let message = error.to_string();
    assert!(
        message.contains("not served by the python grading engine"),
        "{message}"
    );
}

/// A scripted grade/v1 pool member: answers `hello` with a valid identity and
/// logs beside itself every `hello` (with the number of pins it demanded),
/// every graded grader id and every orderly `shutdown`. It replies to `grade`
/// with a recognizable fixture verdict, or a raised outcome for the response
/// `raise`.
#[cfg(unix)]
fn install_scripted_pool(directory: &std::path::Path) -> std::path::PathBuf {
    use aiperf_results::accuracy::grade_protocol::{
        EXPECTED_PACKAGES, GRADER_IDS, GRADER_SHIM_BUILD_IDENTITY, ORACLE_REVISION,
        REFERENCE_UNICODE_VERSION,
    };
    use std::os::unix::fs::PermissionsExt;

    let identity = json!({
        "build_identity": GRADER_SHIM_BUILD_IDENTITY,
        "oracle_revision": ORACLE_REVISION,
        "grader_source_sha256": "b".repeat(64),
        "python": {
            "implementation": "cpython",
            "version": "3.13.12",
            "unicode_version": REFERENCE_UNICODE_VERSION,
        },
        "packages": EXPECTED_PACKAGES
            .iter()
            .map(|(name, pin)| ((*name).to_string(), json!(pin)))
            .collect::<serde_json::Map<_, _>>(),
        "optional_dependency_mode": "full",
        "graders": GRADER_IDS,
        "hash_seed": "0",
        "lock_sha256": null,
        "reference_environment": true,
    });
    let log = directory.join("pool-log.txt");
    let script = format!(
        r#"
import json, sys
IDENTITY = json.loads({identity:?})
LOG = {log:?}
for line in sys.stdin:
    request = json.loads(line)
    op = request.get("op")
    rid = request.get("request_id", "")
    if op == "hello":
        with open(LOG, "a") as handle:
            handle.write("hello " + str(len(request["expected"]["packages"])) + "\n")
        print(json.dumps({{"protocol_version": 1, "op": "ready", "request_id": rid, "identity": IDENTITY}}), flush=True)
    elif op == "grade":
        with open(LOG, "a") as handle:
            handle.write("grade " + request["grader"] + "\n")
        print(json.dumps({{"protocol_version": 1, "op": "grades", "request_id": rid, "items": [
            {{"index": item["index"], "outcome": "raised", "exception_type": "ValueError"}}
            if item["response"] == "raise" else
            {{"index": item["index"], "outcome": "graded", "correct": True, "unparsed": False,
              "confidence": 1.0, "reasoning": "scripted pool grade", "extracted_answer": "4",
              "ground_truth": item["ground_truth"], "elapsed_ms": 0.5}}
            for item in request["items"]]}}), flush=True)
    elif op == "shutdown":
        with open(LOG, "a") as handle:
            handle.write("shutdown\n")
        print(json.dumps({{"protocol_version": 1, "op": "acknowledged", "request_id": rid}}), flush=True)
        break
"#,
        identity = identity.to_string(),
        log = log.display().to_string(),
    );
    let helper = directory.join("pool_fixture.py");
    std::fs::write(&helper, script).expect("write pool fixture");
    let python = directory.join("python");
    std::fs::write(
        &python,
        format!("#!/bin/sh\nexec /usr/bin/python3 '{}'\n", helper.display()),
    )
    .expect("write pool interpreter wrapper");
    std::fs::set_permissions(&python, std::fs::Permissions::from_mode(0o755))
        .expect("make pool interpreter wrapper executable");
    python
}

/// Read the scripted pool's log beside the interpreter named by
/// `AIPERF_ACCURACY_PYTHON` (the isolated child's only handle on it).
#[cfg(unix)]
fn scripted_pool_log() -> Vec<String> {
    let python = std::env::var("AIPERF_ACCURACY_PYTHON").expect("isolated child environment");
    let log = std::path::Path::new(&python)
        .parent()
        .expect("wrapper directory")
        .join("pool-log.txt");
    std::fs::read_to_string(log)
        .unwrap_or_default()
        .lines()
        .map(str::to_string)
        .collect()
}

#[cfg(unix)]
async fn load_and_grade_once(evaluator: &mut NativeEvaluator, grader: &str) -> String {
    evaluator
        .load_with_grader(
            "third-party-bench",
            &EvaluatorLoadConfig::default(),
            Some(grader),
        )
        .await
        .unwrap_or_else(|error| panic!("{grader} loads: {error}"));
    let page = evaluator.next_problems(0, 10).await.expect("problems");
    let batch = evaluator
        .grade_batch(&[EvaluatorGradeItem {
            problem_id: page.items[0].problem_id.clone(),
            response: "4".to_string(),
        }])
        .await
        .unwrap_or_else(|error| panic!("{grader} grades: {error}"));
    assert!(batch.items[0].correct, "{grader}");
    batch.items[0].reasoning.clone()
}

/// Reloading one `NativeEvaluator` instance re-resolves its engine and
/// environment and never carries state from an earlier load:
///
/// - a failed reload leaves nothing gradeable (the old grader and pool are
///   not reused);
/// - a python-to-python reload reports only its own pool disclosures (the
///   earlier load's `raised` count is not carried over);
/// - a python-to-native reload, and a native load after `shutdown`, grade in
///   process and report the native identity, with nothing reaching a pool.
///
/// The stock composition builds a fresh evaluator per load, so this guards
/// the public evaluator contract rather than a reachable product path.
#[cfg(unix)]
#[test]
fn reload_re_resolves_the_engine_and_retires_the_pool() {
    let system_python = std::path::Path::new("/usr/bin/python3");
    if !system_python.is_file() {
        eprintln!("skipping: the scripted pool member needs /usr/bin/python3");
        return;
    }
    // The isolated child also writes a fixture here, but grades through the
    // parent's, which it inherits as `AIPERF_ACCURACY_PYTHON` (the parent
    // keeps its directory alive while it waits for the child).
    let directory = tempfile::tempdir().expect("pool fixture directory");
    let python = install_scripted_pool(directory.path());
    // A temporary directory mounted noexec cannot run the wrapper; skip
    // rather than report a fixture failure as an evaluator defect.
    match std::process::Command::new(&python)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .status()
    {
        Ok(status) if status.success() => {}
        outcome => {
            eprintln!("skipping: the scripted pool wrapper cannot run here: {outcome:?}");
            return;
        }
    }
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::reload_re_resolves_the_engine_and_retires_the_pool"
        ),
        &[(
            "AIPERF_ACCURACY_PYTHON",
            Some(&python.display().to_string()),
        )],
    ) {
        return;
    }
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    runtime.block_on(async {
        let mut evaluator =
            NativeEvaluator::new(Rc::new(ThirdPartyResolver), None, GraderPoolStart::AtLoad);
        let hellos = |log: &[String]| log.iter().filter(|line| line.starts_with("hello ")).count();
        let shutdowns = |log: &[String]| log.iter().filter(|line| *line == "shutdown").count();
        let grades = |log: &[String]| log.iter().filter(|line| line.starts_with("grade ")).count();

        // `math` defaults to python: the pool starts, grades, and records one
        // raised item in its disclosure.
        let reasoning = load_and_grade_once(&mut evaluator, "math").await;
        assert_eq!(reasoning, "scripted pool grade");
        let page = evaluator.next_problems(0, 10).await.expect("problems");
        let batch = evaluator
            .grade_batch(&[EvaluatorGradeItem {
                problem_id: page.items[0].problem_id.clone(),
                response: "raise".to_string(),
            }])
            .await
            .expect("a raised item is a disclosed outcome, not an error");
        assert_eq!(batch.raised.len(), 1);
        let report = evaluator.grader_engine_report().expect("report");
        assert_eq!(report.engine, "python");
        assert_eq!(report.python_pool.expect("pool identity").raised, 1);
        let log = scripted_pool_log();
        let first_pool = hellos(&log);
        assert!(first_pool > 0, "the python load starts the pool");
        // `math` demands the SymPy/LaTeX stack: three pins per member.
        assert!(
            log.iter()
                .filter(|line| line.starts_with("hello "))
                .all(|line| line == "hello 3"),
            "{log:?}"
        );

        // A failed reload leaves nothing gradeable: the old grader and pool
        // must not keep grading.
        let graded_before = grades(&scripted_pool_log());
        evaluator
            .load_with_grader(
                "third-party-bench",
                &EvaluatorLoadConfig::default(),
                Some("no-such-grader"),
            )
            .await
            .expect_err("an unknown grader refuses");
        evaluator
            .grade_batch(&[EvaluatorGradeItem {
                problem_id: page.items[0].problem_id.clone(),
                response: "4".to_string(),
            }])
            .await
            .expect_err("nothing is loaded after a failed reload");
        assert_eq!(grades(&scripted_pool_log()), graded_before);

        // `mmlu-pro` also defaults to python: its own pool, and none of the
        // earlier load's disclosures.
        let reasoning = load_and_grade_once(&mut evaluator, "mmlu-pro").await;
        assert_eq!(reasoning, "scripted pool grade");
        let log = scripted_pool_log();
        assert_eq!(hellos(&log), 2 * first_pool, "{log:?}");
        // The `math` pool shut down in order, and the new pool was validated
        // for `mmlu_pro`, which demands no pin.
        assert_eq!(shutdowns(&log), first_pool, "{log:?}");
        assert_eq!(
            log.iter().filter(|line| *line == "hello 0").count(),
            first_pool,
            "{log:?}"
        );
        assert!(log.iter().any(|line| line == "grade mmlu_pro"), "{log:?}");
        let report = evaluator.grader_engine_report().expect("report");
        assert_eq!(report.python_pool.expect("pool identity").raised, 0);

        // `exact-match` defaults to native: the live pool is retired and the
        // native grader grades in process under the native identity.
        let reasoning = load_and_grade_once(&mut evaluator, "exact-match").await;
        assert_ne!(reasoning, "scripted pool grade");
        let log = scripted_pool_log();
        assert!(
            !log.iter().any(|line| line.contains("exact_match")),
            "the native reload must not grade through the retired pool: {log:?}"
        );
        assert_eq!(hellos(&log), 2 * first_pool, "no pool starts for native");
        let report = evaluator.grader_engine_report().expect("report");
        assert_eq!(report.engine, "native");
        assert!(report.python_pool.is_none());
        assert_eq!(
            shutdowns(&log),
            2 * first_pool,
            "the mmlu_pro pool shut down in order"
        );
        assert_eq!(evaluator.identity().python_executable, "none");
        assert_eq!(evaluator.identity().python_version, "none");

        // After `shutdown` of a python load, a native load reports the native
        // identity, not the shut-down pool's.
        load_and_grade_once(&mut evaluator, "math").await;
        assert_ne!(evaluator.identity().python_executable, "none");
        evaluator.shutdown().await.expect("shutdown");
        let reasoning = load_and_grade_once(&mut evaluator, "exact-match").await;
        assert_ne!(reasoning, "scripted pool grade");
        assert_eq!(evaluator.identity().python_executable, "none");
        assert_eq!(evaluator.identity().python_version, "none");
        assert_eq!(
            evaluator.grader_engine_report().expect("report").engine,
            "native"
        );
        evaluator.shutdown().await.expect("shutdown");
    });
}
