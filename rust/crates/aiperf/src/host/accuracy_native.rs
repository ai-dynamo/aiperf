// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native-first static-accuracy evaluator wiring.
//!
//! The engine runtime does not bind an `aiperf_workloads::accuracy::dataset`
//! resolver itself, so the native evaluator is injected here, above the
//! runtime: this module supplies a [`StaticAccuracyEvaluatorFactory`] that grades
//! covered benchmarks entirely in-process with [`NativeEvaluator`] and falls back
//! to the supervised Python worker for anything the native registry does not
//! implement. [`NativeAIPerfRegistryFactory`] layers the (otherwise
//! unregistered) `static_accuracy` workload onto the stock registry with that
//! factory bound.

use std::ffi::OsStr;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;

use aiperf_core::config::model::BenchmarkRun;
use aiperf_core::model::exchange::catalog::WorkloadDescriptor;
#[cfg(feature = "declaration-retention-fixture")]
use aiperf_declaration_retention_fixture::RetentionFixtureEndpoints;
use aiperf_engine::capture::accuracy::native::NativeEvaluator;
use aiperf_engine::kernel::run_requirements::{
    ValidatedTransportConfig, ValidatedWorkloadConfig, WorkloadRequirements,
};
use aiperf_engine::runtime::extensions::{
    AIPerfRegistry, AIPerfRegistryFactory, BuiltinAIPerfRegistryFactory, ExtensionError,
};
use aiperf_engine::runtime::online_execution::StaticAccuracyWorkloadFactoryV2;
use aiperf_engine::runtime::registry::{PreparedRunnerOperation, RunContext, WorkloadFactory};
use aiperf_results::accuracy::{
    AccuracyEvaluator, EvaluatorGradeBatch, EvaluatorGradeItem, EvaluatorIdentity,
    EvaluatorLoadConfig, EvaluatorLoadResult, EvaluatorProblemPage, EvaluatorWorkerError,
    PythonEvaluator, WorkerProcessConfig,
};
use aiperf_workloads::accuracy::benchmarks::DatasetResolver;
use aiperf_workloads::accuracy::dataset::{CachedDatasetResolver, HfDatasetResolver};
use aiperf_workloads::input::online_tokenizer::HfHubOnlineTokenizerSourceResolver;
use serde_json::value::RawValue;
use {
    aiperf_engine::phase::execute::plan::StaticAccuracyEvaluatorFactory,
    aiperf_engine::phase::execute::plan::StaticAccuracyEvaluatorProcessSpec,
};

use crate::host::extensions::NativeStaticAccuracyWorkloads;
use aiperf_engine::runtime::extensions::declaration::WorkloadFactoryBindings;
use anyhow::Result;
use async_trait::async_trait;

/// Optional override selecting an offline dataset cache directory instead of the
/// default native Hugging Face fetch. Set for deterministic/air-gapped runs.
///
/// @env type: path
/// @env default: null
/// @env description: Optional override selecting an offline accuracy-dataset cache directory instead of the default native Hugging Face fetch, for deterministic/air-gapped runs. Presence-only: any set value (including empty) selects the cached resolver over the network resolver. Non-Unicode values pass through unchanged (read_raw_os, matching std::env::var_os).
const DATASET_CACHE_ENV: &str = "AIPERF_ACCURACY_DATASET_DIR";

/// Resolve the dataset cache root, if the offline override is set.
fn dataset_cache_root() -> Option<PathBuf> {
    aiperf_core::env::read_raw_os(DATASET_CACHE_ENV).map(PathBuf::from)
}

/// Pick the acquisition resolver: the offline cache when
/// `AIPERF_ACCURACY_DATASET_DIR` is set, otherwise the native python-free
/// Hugging Face fetch.
fn dataset_resolver(cache_root: &Option<PathBuf>) -> Rc<dyn DatasetResolver> {
    match cache_root {
        Some(dir) => Rc::new(CachedDatasetResolver::new(dir.clone())),
        None => Rc::new(HfDatasetResolver::new()),
    }
}

/// Lazily native-or-Python evaluator. The concrete backend is chosen at
/// `load`/`load_with_grader` time from the benchmark name, so no Python process
/// is spawned for a natively-supported benchmark.
pub struct NativeFirstEvaluator {
    cache_root: Option<PathBuf>,
    process: StaticAccuracyEvaluatorProcessSpec,
    fallback_identity: EvaluatorIdentity,
    backend: Option<Box<dyn AccuracyEvaluator>>,
}

impl NativeFirstEvaluator {
    fn new(cache_root: Option<PathBuf>, process: StaticAccuracyEvaluatorProcessSpec) -> Self {
        Self {
            cache_root,
            process,
            fallback_identity: aiperf_engine::capture::accuracy::native::native_identity(),
            backend: None,
        }
    }

    fn backend_mut(&mut self) -> Result<&mut Box<dyn AccuracyEvaluator>, EvaluatorWorkerError> {
        self.backend
            .as_mut()
            .ok_or_else(|| EvaluatorWorkerError::Protocol("evaluator used before load".into()))
    }

    /// Spawn the supervised Python evaluator for benchmarks with no native impl.
    ///
    /// The interpreter is `AIPERF_ACCURACY_PYTHON` when set, otherwise the
    /// policy's declared interpreter (the documented `python`-on-`PATH`
    /// fallback).
    async fn spawn_python(&self) -> Result<Box<dyn AccuracyEvaluator>, EvaluatorWorkerError> {
        let worker = WorkerProcessConfig::python_module_for(
            OsStr::new(&self.process.worker_module),
            self.process.python_executable.as_os_str(),
        )?;
        let evaluator = PythonEvaluator::spawn(worker).await?;
        Ok(Box::new(evaluator))
    }
}

#[async_trait(?Send)]
impl AccuracyEvaluator for NativeFirstEvaluator {
    fn identity(&self) -> &EvaluatorIdentity {
        match &self.backend {
            Some(backend) => backend.identity(),
            None => &self.fallback_identity,
        }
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
        let mut backend: Box<dyn AccuracyEvaluator> = if NativeEvaluator::supports(benchmark) {
            let resolver = dataset_resolver(&self.cache_root);
            Box::new(NativeEvaluator::new(
                resolver,
                self.process.grader_engine,
                self.process.grader_pool_start,
            ))
        } else {
            self.spawn_python().await?
        };
        let result = backend.load_with_grader(benchmark, config, grader).await?;
        self.backend = Some(backend);
        Ok(result)
    }

    async fn next_problems(
        &mut self,
        offset: usize,
        limit: usize,
    ) -> Result<EvaluatorProblemPage, EvaluatorWorkerError> {
        self.backend_mut()?.next_problems(offset, limit).await
    }

    async fn grade_batch(
        &mut self,
        items: &[EvaluatorGradeItem],
    ) -> Result<EvaluatorGradeBatch, EvaluatorWorkerError> {
        self.backend_mut()?.grade_batch(items).await
    }

    fn supports_native_grade_export(&self) -> bool {
        self.backend
            .as_ref()
            .is_some_and(|backend| backend.supports_native_grade_export())
    }

    fn take_native_grade_export(
        &mut self,
    ) -> Option<aiperf_results::accuracy::worker::NativeGradeExport> {
        self.backend.as_mut()?.take_native_grade_export()
    }

    fn grader_engine_report(
        &self,
    ) -> Option<aiperf_core::model::report::report_output::GraderEngineReportInfo> {
        // The engine identity is the selected backend's fact: dropping it here
        // would strip the label from every artifact surface.
        self.backend.as_ref()?.grader_engine_report()
    }

    async fn shutdown(&mut self) -> Result<(), EvaluatorWorkerError> {
        match self.backend.as_mut() {
            Some(backend) => backend.shutdown().await,
            None => Ok(()),
        }
    }
}

/// Native-first static-accuracy evaluator factory.
#[derive(Debug, Default)]
pub struct NativeFirstEvaluatorFactory {
    cache_root: Option<PathBuf>,
}

impl NativeFirstEvaluatorFactory {
    /// Builds the factory using the configured dataset cache root.
    pub fn new() -> Self {
        Self {
            cache_root: dataset_cache_root(),
        }
    }
}

#[async_trait(?Send)]
impl StaticAccuracyEvaluatorFactory for NativeFirstEvaluatorFactory {
    async fn spawn(
        &self,
        process: &StaticAccuracyEvaluatorProcessSpec,
    ) -> Result<Box<dyn AccuracyEvaluator>> {
        Ok(Box::new(NativeFirstEvaluator::new(
            self.cache_root.clone(),
            process.clone(),
        )))
    }
}

/// Engine-selected static-accuracy workload with native-first evaluator authority.
#[derive(Debug)]
struct NativeStaticAccuracyWorkloadFactory(StaticAccuracyWorkloadFactoryV2);

fn native_static_accuracy_workload_factory(
    bindings: &WorkloadFactoryBindings,
) -> Result<Arc<dyn WorkloadFactory>> {
    let evaluator = bindings
        .static_accuracy_evaluator()
        .ok_or_else(|| anyhow::anyhow!("static-accuracy evaluator authority is required"))?;
    Ok(Arc::new(NativeStaticAccuracyWorkloadFactory(
        StaticAccuracyWorkloadFactoryV2::new(bindings.tokenizers(), evaluator),
    )))
}

aiperf_engine::register_workload!(
    aiperf_engine::runtime::extensions::declaration::WorkloadRegistration {
        bundle_type_id: crate::host::extensions::native_static_accuracy_workloads_bundle_type_id,
        origin: aiperf_workloads::scheduling::extensions::declaration::DeclarationOrigin {
            package: env!("CARGO_PKG_NAME"),
            version: env!("CARGO_PKG_VERSION"),
            module: module_path!(),
            line: line!(),
            column: column!(),
            implementation: "NativeStaticAccuracyWorkloadFactory",
        },
        id: "static_accuracy",
        register: |registry, bindings| {
            aiperf_engine::runtime::extensions::declaration::register_declared_workload(
                registry,
                "static_accuracy",
                native_static_accuracy_workload_factory(bindings)?,
            )
        },
    }
);

impl WorkloadFactory for NativeStaticAccuracyWorkloadFactory {
    fn distributed_corpus_facts(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        transport: &dyn ValidatedTransportConfig,
        workload: &dyn ValidatedWorkloadConfig,
        transport_id: &str,
    ) -> Result<Option<aiperf_engine::kernel::distributed_hooks::DistributedCorpusFacts>> {
        self.0
            .distributed_corpus_facts(run, context, transport, workload, transport_id)
    }

    fn descriptor(&self) -> &'static WorkloadDescriptor {
        self.0.descriptor()
    }

    fn validate(&self, authored: &RawValue) -> Result<Box<dyn ValidatedWorkloadConfig>> {
        self.0.validate(authored)
    }

    fn requirements(&self, config: &dyn ValidatedWorkloadConfig) -> Result<WorkloadRequirements> {
        self.0.requirements(config)
    }

    fn validate_run(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        transport: &dyn ValidatedTransportConfig,
        workload: &dyn ValidatedWorkloadConfig,
        transport_id: &str,
    ) -> Result<()> {
        self.0
            .validate_run(run, context, transport, workload, transport_id)
    }

    fn prepare_with_context(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        transport: Box<dyn ValidatedTransportConfig>,
        workload: Box<dyn ValidatedWorkloadConfig>,
        transport_id: &str,
    ) -> Result<Box<dyn PreparedRunnerOperation>> {
        self.0
            .prepare_with_context(run, context, transport, workload, transport_id)
    }
}

/// Registry factory for the shipped `aiperf-engine` binary: layers the native-first
/// `static_accuracy` workload onto the stock in-tree registry.
#[derive(Debug, Default)]
pub struct NativeAIPerfRegistryFactory;

impl AIPerfRegistryFactory for NativeAIPerfRegistryFactory {
    fn build(&self) -> Result<AIPerfRegistry, ExtensionError> {
        let mut registry = BuiltinAIPerfRegistryFactory.build()?;
        NativeStaticAccuracyWorkloads::apply(
            &mut registry,
            &WorkloadFactoryBindings::new(Arc::new(HfHubOnlineTokenizerSourceResolver::default()))
                .with_static_accuracy_evaluator(Arc::new(NativeFirstEvaluatorFactory::new())),
        )
        .map_err(|error| {
            ExtensionError::Rejected(format!("static-accuracy workload: {error:#}"))
        })?;
        // The live-agent workload with the Docker environment source bound
        // (the runtime cannot name eval's Docker factory itself). A build
        // without `eval` binds none, so the workload refuses a Docker
        // environment at validation.
        let agent_bindings =
            WorkloadFactoryBindings::new(Arc::new(HfHubOnlineTokenizerSourceResolver::default()));
        #[cfg(feature = "eval")]
        let agent_bindings = agent_bindings.with_agent_environment(Arc::new(
            crate::host::agent_native::DockerAgentEnvironmentSource,
        ));
        crate::host::extensions::NativeAgentWorkloads::apply(&mut registry, &agent_bindings)
            .map_err(|error| ExtensionError::Rejected(format!("agent workload: {error:#}")))?;

        // The real once-per-process distributed-hooks registration path: idempotent
        // process-global set (`OnceLock`), fresh per-registry hook registration. Not
        // routed through `with_builtin_extensions`/`DistributedExtension::register`
        // (that path deliberately never sets the global — see its doc comment).
        #[cfg(feature = "distributed")]
        aiperf_engine::distributed::register_distributed(&mut registry)
            .map_err(|error| ExtensionError::Rejected(format!("distributed: {error:#}")))?;

        #[cfg(feature = "declaration-retention-fixture")]
        registry.extend_endpoints(|builder| {
            RetentionFixtureEndpoints::apply(builder, &Default::default())
        })?;

        Ok(registry)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct ReportEvaluator {
        identity: EvaluatorIdentity,
        report: aiperf_core::model::report::report_output::GraderEngineReportInfo,
    }

    #[async_trait(?Send)]
    impl AccuracyEvaluator for ReportEvaluator {
        fn identity(&self) -> &EvaluatorIdentity {
            &self.identity
        }

        async fn load(
            &mut self,
            _benchmark: &str,
            _config: &EvaluatorLoadConfig,
        ) -> Result<EvaluatorLoadResult, EvaluatorWorkerError> {
            panic!("report-forwarding stub is never loaded")
        }

        async fn next_problems(
            &mut self,
            _offset: usize,
            _limit: usize,
        ) -> Result<EvaluatorProblemPage, EvaluatorWorkerError> {
            panic!("report-forwarding stub has no problems")
        }

        async fn grade_batch(
            &mut self,
            _items: &[EvaluatorGradeItem],
        ) -> Result<EvaluatorGradeBatch, EvaluatorWorkerError> {
            panic!("report-forwarding stub never grades")
        }

        fn grader_engine_report(
            &self,
        ) -> Option<aiperf_core::model::report::report_output::GraderEngineReportInfo> {
            Some(self.report.clone())
        }

        async fn shutdown(&mut self) -> Result<(), EvaluatorWorkerError> {
            Ok(())
        }
    }

    #[test]
    fn native_first_export_capability_follows_selected_backend() {
        let mut evaluator = NativeFirstEvaluator::new(
            None,
            StaticAccuracyEvaluatorProcessSpec {
                python_executable: PathBuf::from("/unused/python"),
                worker_module: "unused_worker".into(),
                grader_engine: Some(aiperf_core::model::metrics::GraderEngine::Native),
                grader_pool_start:
                    aiperf_engine::capture::accuracy::native::GraderPoolStart::AtLoad,
            },
        );
        assert!(!evaluator.supports_native_grade_export());
        evaluator.backend = Some(Box::new(NativeEvaluator::new(
            Rc::new(CachedDatasetResolver::new(PathBuf::from("/unused/cache"))),
            Some(aiperf_core::model::metrics::GraderEngine::Native),
            aiperf_engine::capture::accuracy::native::GraderPoolStart::AtLoad,
        )));
        assert!(evaluator.supports_native_grade_export());
        evaluator.backend = None;
        assert!(!evaluator.supports_native_grade_export());
    }

    #[test]
    fn native_first_grader_engine_report_waits_for_backend_load() {
        let mut evaluator = NativeFirstEvaluator::new(
            None,
            StaticAccuracyEvaluatorProcessSpec {
                python_executable: PathBuf::from("/unused/python"),
                worker_module: "unused_worker".into(),
                grader_engine: Some(aiperf_core::model::metrics::GraderEngine::Native),
                grader_pool_start:
                    aiperf_engine::capture::accuracy::native::GraderPoolStart::AtLoad,
            },
        );
        assert!(evaluator.grader_engine_report().is_none());
        evaluator.backend = Some(Box::new(NativeEvaluator::new(
            Rc::new(CachedDatasetResolver::new(PathBuf::from("/unused/cache"))),
            Some(aiperf_core::model::metrics::GraderEngine::Native),
            aiperf_engine::capture::accuracy::native::GraderPoolStart::AtLoad,
        )));
        // An injected backend has not completed `load_with_grader`, so its
        // engine selection is not resolved and there is no run report yet.
        assert!(evaluator.grader_engine_report().is_none());
        evaluator.backend = None;
        assert!(evaluator.grader_engine_report().is_none());
    }

    #[test]
    fn native_first_grader_engine_report_forwards_loaded_backend_report() {
        let mut evaluator = NativeFirstEvaluator::new(
            None,
            StaticAccuracyEvaluatorProcessSpec {
                python_executable: PathBuf::from("/unused/python"),
                worker_module: "unused_worker".into(),
                grader_engine: Some(aiperf_core::model::metrics::GraderEngine::Native),
                grader_pool_start:
                    aiperf_engine::capture::accuracy::native::GraderPoolStart::AtLoad,
            },
        );
        evaluator.backend = Some(Box::new(ReportEvaluator {
            identity: aiperf_engine::capture::accuracy::native::native_identity(),
            report: aiperf_core::model::report::report_output::GraderEngineReportInfo {
                engine: "native".to_owned(),
                python_pool: None,
                native: Some(
                    aiperf_core::model::report::report_output::NativeEngineIdentityInfo {
                        crate_version: "test".to_owned(),
                        disclosure:
                            aiperf_core::model::report::report_output::NATIVE_ENGINE_DISCLOSURE
                                .to_owned(),
                    },
                ),
                grader_routes: Default::default(),
            },
        }));

        let report = evaluator
            .grader_engine_report()
            .expect("the backend's engine identity must be forwarded");
        assert_eq!(report.engine, "native");
        assert_eq!(
            report
                .native
                .as_ref()
                .map(|native| native.disclosure.as_str()),
            Some(aiperf_core::model::report::report_output::NATIVE_ENGINE_DISCLOSURE)
        );
    }

    /// Serializes tests that mutate `AIPERF_ACCURACY_DATASET_DIR`.
    static DATASET_CACHE_ENVIRONMENT: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn dataset_cache_root_is_none_when_unset() {
        let _guard = DATASET_CACHE_ENVIRONMENT
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // SAFETY: serialized by DATASET_CACHE_ENVIRONMENT above; restored below.
        unsafe {
            std::env::remove_var(DATASET_CACHE_ENV);
        }
        assert_eq!(dataset_cache_root(), None);
    }

    #[test]
    fn dataset_cache_root_uses_override_when_set() {
        let _guard = DATASET_CACHE_ENVIRONMENT
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // SAFETY: see above.
        unsafe {
            std::env::set_var(DATASET_CACHE_ENV, "/tmp/offline-datasets");
        }
        assert_eq!(
            dataset_cache_root(),
            Some(PathBuf::from("/tmp/offline-datasets"))
        );
        // SAFETY: see above.
        unsafe {
            std::env::remove_var(DATASET_CACHE_ENV);
        }
    }

    #[test]
    fn native_static_accuracy_bundle_requires_evaluator_authority() {
        let mut registry = AIPerfRegistry::empty_or_base();
        let error = NativeStaticAccuracyWorkloads::apply(
            &mut registry,
            &WorkloadFactoryBindings::default(),
        )
        .expect_err("static accuracy requires evaluator authority");

        assert!(
            error
                .to_string()
                .contains("static-accuracy evaluator authority")
        );
        assert!(registry.workload_descriptors().is_empty());
    }

    #[test]
    fn native_registry_selects_static_accuracy_workload() {
        let registry = NativeAIPerfRegistryFactory
            .build()
            .expect("native registry must compose");

        assert!(
            registry
                .workload_descriptors()
                .into_iter()
                .any(|descriptor| descriptor.id == "static_accuracy")
        );
    }

    /// Serializes the tests that mutate `AIPERF_ACCURACY_PYTHON`.
    ///
    /// An async mutex, because the guard is held across the spawn it protects.
    #[cfg(unix)]
    static ACCURACY_PYTHON_ENVIRONMENT: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    /// Owns the variable for the duration of one test and restores it.
    #[cfg(unix)]
    struct AccuracyPythonEnv(Option<std::ffi::OsString>);

    #[cfg(unix)]
    impl AccuracyPythonEnv {
        fn set(value: &str) -> Self {
            let previous = std::env::var_os("AIPERF_ACCURACY_PYTHON");
            // SAFETY: serialized by ACCURACY_PYTHON_ENVIRONMENT; restored on drop.
            unsafe { std::env::set_var("AIPERF_ACCURACY_PYTHON", value) };
            Self(previous)
        }

        fn unset() -> Self {
            let previous = std::env::var_os("AIPERF_ACCURACY_PYTHON");
            // SAFETY: see `set`.
            unsafe { std::env::remove_var("AIPERF_ACCURACY_PYTHON") };
            Self(previous)
        }
    }

    #[cfg(unix)]
    impl Drop for AccuracyPythonEnv {
        fn drop(&mut self) {
            match self.0.take() {
                // SAFETY: see `set`.
                Some(previous) => unsafe { std::env::set_var("AIPERF_ACCURACY_PYTHON", previous) },
                // SAFETY: see `set`.
                None => unsafe { std::env::remove_var("AIPERF_ACCURACY_PYTHON") },
            }
        }
    }

    #[cfg(unix)]
    async fn accuracy_python_guard() -> tokio::sync::MutexGuard<'static, ()> {
        ACCURACY_PYTHON_ENVIRONMENT.lock().await
    }

    #[cfg(unix)]
    fn process_spec(python_executable: &str) -> StaticAccuracyEvaluatorProcessSpec {
        StaticAccuracyEvaluatorProcessSpec {
            python_executable: PathBuf::from(python_executable),
            worker_module: "aiperf.rust_shims.accuracy_worker".into(),
            grader_engine: Some(aiperf_core::model::metrics::GraderEngine::Python),
            grader_pool_start: aiperf_engine::capture::accuracy::native::GraderPoolStart::AtLoad,
        }
    }

    /// Write a stand-in interpreter that records the exact path it was executed
    /// as, then exits without speaking the evaluator protocol.
    ///
    /// The recorded path is the proof of which executable the spawn used: the
    /// handshake failure that follows cannot complete until the child has
    /// exited, so the file is always written by the time `spawn_python`
    /// returns.
    #[cfg(unix)]
    fn recording_interpreter(dir: &std::path::Path, record: &std::path::Path) -> PathBuf {
        use std::os::unix::fs::PermissionsExt as _;
        let path = dir.join("venv-python");
        let script = format!(
            "#!/bin/sh\nprintf '%s' \"$0\" > '{}'\nexit 0\n",
            record.display()
        );
        std::fs::write(&path, script).expect("write the stand-in interpreter");
        let mut permissions = std::fs::metadata(&path).expect("metadata").permissions();
        permissions.set_mode(0o755);
        std::fs::set_permissions(&path, permissions).expect("chmod");
        path
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_set_accuracy_python_is_the_executable_the_worker_spawns() {
        let _guard = accuracy_python_guard().await;
        let dir = tempfile::tempdir().expect("tempdir");
        let record = dir.path().join("spawned");
        let interpreter = recording_interpreter(dir.path(), &record);
        let _env = AccuracyPythonEnv::set(&interpreter.to_string_lossy());

        let evaluator = NativeFirstEvaluator::new(None, process_spec("/unused/policy-python"));
        let error = match evaluator.spawn_python().await {
            Ok(_) => panic!("the stand-in is not an evaluator protocol worker"),
            Err(error) => error,
        };

        let spawned = std::fs::read_to_string(&record)
            .unwrap_or_else(|error| panic!("the stand-in interpreter never ran: {error}"));
        assert_eq!(spawned, interpreter.to_string_lossy());
        assert_ne!(spawned, "/unused/policy-python");
        // The failure is the protocol handshake, not a spawn failure.
        assert!(!matches!(
            error,
            EvaluatorWorkerError::Spawn { .. } | EvaluatorWorkerError::PythonProgram(_)
        ));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn an_unset_accuracy_python_spawns_the_declared_interpreter() {
        let _guard = accuracy_python_guard().await;
        let dir = tempfile::tempdir().expect("tempdir");
        let record = dir.path().join("spawned");
        let interpreter = recording_interpreter(dir.path(), &record);
        let _env = AccuracyPythonEnv::unset();

        let evaluator =
            NativeFirstEvaluator::new(None, process_spec(&interpreter.to_string_lossy()));
        let _ = evaluator.spawn_python().await;

        let spawned = std::fs::read_to_string(&record)
            .unwrap_or_else(|error| panic!("the stand-in interpreter never ran: {error}"));
        assert_eq!(spawned, interpreter.to_string_lossy());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn an_unusable_accuracy_python_refuses_by_name_without_spawning() {
        let _guard = accuracy_python_guard().await;
        let dir = tempfile::tempdir().expect("tempdir");
        let record = dir.path().join("spawned");
        let missing = dir.path().join("no-such-interpreter");
        let _env = AccuracyPythonEnv::set(&missing.to_string_lossy());

        let evaluator = NativeFirstEvaluator::new(None, process_spec("/unused/policy-python"));
        let error = match evaluator.spawn_python().await {
            Ok(_) => panic!("a missing interpreter must refuse"),
            Err(error) => error,
        };

        assert!(
            matches!(error, EvaluatorWorkerError::PythonProgram(_)),
            "{error:?}"
        );
        assert!(
            error.to_string().contains("AIPERF_ACCURACY_PYTHON"),
            "{error}"
        );
        assert!(
            !record.exists(),
            "a refused override must not spawn any process"
        );
    }
}
