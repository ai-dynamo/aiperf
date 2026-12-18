// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for the parent module.

use crate::phase::execute::plan::NativeWorkloadPlanExtension;
use crate::request::http_execution::graph_http_sink_config;
use std::{collections::BTreeSet, sync::Mutex};

#[test]
fn legacy_lowering_keeps_a_large_sampled_prefix_with_split_utf8() {
    use aiperf_core::model::exchange::TextTokenizer;
    use aiperf_workloads::agentx::corpus::CorpusTokenSynth;
    use aiperf_workloads::agentx::synth::TokenSynth;
    let tokenizer = aiperf_core::tokenizers::TiktokenTokenizer::builtin();
    let (corpus, seed) = super::legacy_weka_corpus(Some("coding"), &tokenizer, 42).unwrap();
    let mut synth = CorpusTokenSynth::new(corpus, 64, seed, "utf8-prefix", |_| String::new());
    // Coding windows can cut Unicode at a block boundary. Select a bounded,
    // deterministic failing window, rather than assuming an English sonnet
    // sample happens to contain a split code point.
    let hash = (0_i128..4096)
        .find(|hash| {
            tokenizer
                .decode(&synth.decode_block_tokens(&[*hash]))
                .is_err()
        })
        .expect("coding corpus has a split UTF-8 block");
    let hashes = vec![hash; 1024];
    let tokens = synth.decode_block_tokens(&hashes);
    assert_eq!(tokens.len(), 65536);
    assert!(
        tokenizer.decode(&tokens).is_err(),
        "fixture must trigger a strict decoder failure"
    );
    let expected_text = tokenizer.decode_lossy(&tokens).unwrap();
    let expected_count = tokenizer.encode(&expected_text).unwrap().len() as u64;
    assert!(
        expected_count > 60000,
        "replacement must retain the large prefix"
    );

    let mut run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
    run.random_seed = Some(42);
    run.cfg
        .runtime
        .get_or_insert_with(Default::default)
        .dispatch = Some(aiperf_core::config::model::DispatchMode::Centralized);
    run.cfg.trajectory_start_min_ratio = Some(0.0);
    run.cfg.trajectory_start_max_ratio = Some(0.0);
    let workload: GraphWorkloadConfigV2 = serde_json::from_value(serde_json::json!({
        "worker_count": 1, "replay_engine":"trajectory", "tokenizer":{"name":"builtin"},
        "dataset": {
            "type":"file", "format":"weka_trace", "sampling":"sequential",
            "prompts":{"corpus":"coding"},
            "records":{"id":"utf8-prefix", "models":["model"], "block_size":64,
                "hash_id_scope":"local", "requests":[
                    {"t":0,"type":"n","model":"model","in":65536,"out":1,
                     "hash_ids": hashes, "api_time":0.001}
                ]}
        },
        "phases":[{"type":"concurrency","name":"profiling","concurrency":1,"requests":1,
                   "seamless":false,"exclude_from_results":false}]
    }))
    .unwrap();
    let context = crate::runtime::graph_cycle_fixtures::context();
    assert!(
        !context
            .default_endpoint_profile()
            .unwrap()
            .config
            .use_server_token_count,
        "regression must exercise reconstructed client token counts"
    );
    let lowered =
        super::lower_legacy_agentic::<NativeStaticAccuracyPlan, NativeWorkloadPlanExtension>(
            &run,
            context.lowering_context(),
            &workload,
            &NativeOnlineTokenizerSourceResolver::default(),
        )
        .unwrap();
    let NativeDatasetPlan::PreparedLinear(input) = lowered.dataset else {
        panic!("legacy dataset")
    };
    assert_eq!(input.dataset.conversations().len(), 1);
    let turn = &input.dataset.conversations()[0].turns[0];
    assert_eq!(turn.input_tokens, Some(expected_count));

    let resolver = input
        .resident_endpoint_binding
        .as_ref()
        .unwrap()
        .resolver()
        .unwrap();
    let endpoint = resolver.resolve(turn.endpoint.as_deref()).unwrap();
    let mut session = aiperf_workloads::dataset::ConversationSession::new(
        input.dataset.clone(),
        input.dataset.conversations()[0].session_id.clone(),
    )
    .unwrap();
    session
        .bind_session_value(
            aiperf_workloads::dataset::program_bindings::session_value_key(0).unwrap(),
            bytes::Bytes::from_static(b"012345abcdef"),
        )
        .unwrap();
    session.advance_to(0).unwrap();
    let request = session
        .materialize_prepared(
            &aiperf_workloads::dataset::EndpointRequestMaterializer,
            endpoint.endpoint,
            "model",
            aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            &aiperf_core::model::exchange::endpoint::Overrides::new(),
            None,
        )
        .unwrap();
    let body: serde_json::Value = serde_json::from_slice(&request.body.to_wire().unwrap()).unwrap();
    let messages = body["messages"].as_array().unwrap();
    let first_user = messages
        .iter()
        .find(|message| message["role"] == "user")
        .unwrap()["content"]
        .as_str()
        .unwrap();
    assert!(
        first_user.ends_with(&expected_text),
        "the wire body must retain the replacement-decoded prefix after any runtime marker"
    );
}

#[test]
fn scheduled_lowering_hands_the_tokenizer_it_opened_to_execution() {
    use aiperf_workloads::input::dataset_input::BuiltinRunnerDatasetInputAdapterResolver;
    let directory = tempfile::tempdir().unwrap();
    let source = directory.path().join("source.jsonl");
    std::fs::write(&source, b"{\"texts\":[\"hello\"]}\n").unwrap();
    let run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
    let workload: ScheduledWorkloadConfigV2 = serde_json::from_value(serde_json::json!({
        "worker_count": 1, "dataset": {"type": "file", "path": source, "format": "", "entries": 1, "osl": {"value": 8.0}},
        "tokenizer": {"name": "builtin"}, "phases": [],
    })).unwrap();
    let context = plan_assembly_context_with_inputs(Arc::new(
        BuiltinRunnerDatasetInputAdapterResolver::new(),
    ));
    let tokenizers = NativeOnlineTokenizerSourceResolver::default();
    let plan = lower_scheduled::<NativeStaticAccuracyPlan, NativeWorkloadPlanExtension>(
        &run,
        context.lowering_context(),
        &workload,
        &tokenizers,
        Arc::new(NativeSyntheticMediaGeneratorFactory::default()),
    )
    .unwrap();
    assert!(
        plan.prepared_tokenizer.is_some(),
        "the scheduled lowering opened this run's tokenizer for composition and must \
         hand that instance to execution instead of making it load the vocabulary again"
    );
}

#[test]
fn distributed_scheduled_prepares_once_and_restores_without_source() {
    use aiperf_workloads::input::dataset_input::DatasetInputAdapterResolver;
    use std::sync::atomic::{AtomicUsize, Ordering};
    #[derive(Debug)]
    struct Inputs(Arc<AtomicUsize>);
    #[async_trait::async_trait(?Send)]
    impl DatasetInputAdapterResolver for Inputs {
        fn acquisition(&self) -> aiperf_workloads::dataset::loader::AcquisitionPolicy {
            aiperf_workloads::dataset::loader::AcquisitionPolicy::default()
        }

        async fn load(
            &self,
            raw: &RawValue,
            context: &DatasetInputContext<'_>,
        ) -> Result<aiperf_workloads::input::dataset_input::PreparedDatasetInput> {
            self.0.fetch_add(1, Ordering::SeqCst);
            aiperf_workloads::input::dataset_input::BuiltinRunnerDatasetInputAdapterResolver::new()
                .load(raw, context)
                .await
        }
    }
    let directory = tempfile::tempdir().unwrap();
    let source = directory.path().join("source.jsonl");
    let archive = directory.path().join("corpus.zst");
    std::fs::write(&source, b"{\"texts\":[\"hello\"]}\n").unwrap();
    let mut run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
    run.cfg
        .runtime
        .get_or_insert_with(Default::default)
        .prepared_corpus_base_url = Some("http://controller:9700/dataset".into());
    let workload: ScheduledWorkloadConfigV2 = serde_json::from_value(serde_json::json!({
        "worker_count": 1, "dataset": {"type": "file", "path": source, "format": "", "entries": 1, "osl": {"value": 8.0}},
        "tokenizer": {"name": "builtin"}, "phases": [],
    })).unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let context = plan_assembly_context_with_inputs(Arc::new(Inputs(calls.clone())));
    let factory = ScheduledWorkloadFactoryV2 {
        tokenizers: Arc::new(NativeOnlineTokenizerSourceResolver::default()),
    };
    let prepared = factory
        .prepare_distributed_corpus(&run, &context, &workload)
        .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(prepared.facts.as_ref().unwrap().sampleable_capacity, 1);
    publish_prepared_corpus_bytes(&archive, &prepared.snapshot.encode().unwrap()).unwrap();
    std::fs::remove_file(source).unwrap();
    assert!(
        lower_scheduled_with_published_corpus(
            &run,
            context.lowering_context(),
            &workload,
            factory.tokenizers.as_ref(),
            Arc::new(NativeSyntheticMediaGeneratorFactory::default()),
            None,
        )
        .is_err()
    );
    let mut overrides =
        aiperf_workloads::input::prepared_source::PreparedSourceOverrides::default();
    let snapshot = read_published_corpus(&archive).unwrap();
    overrides.attach_prepared_corpus(snapshot).unwrap();
    std::fs::remove_file(&archive).unwrap();
    let context = context.with_source_overrides(overrides);
    let restored = lower_scheduled_with_published_corpus(
        &run,
        context.lowering_context(),
        &workload,
        factory.tokenizers.as_ref(),
        Arc::new(NativeSyntheticMediaGeneratorFactory::default()),
        None,
    )
    .unwrap();
    assert!(matches!(
        restored.dataset,
        NativeDatasetPlan::PreparedLinear(_)
    ));
    assert!(
        restored.prepared_tokenizer.is_none(),
        "a restored corpus never opened the tokenizer, so execution must load it"
    );
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[test]
fn scheduled_corpus_restore_records_only_the_restore_it_ran() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::scheduled_corpus_restore_records_only_the_restore_it_ran"
        ),
        &[
            (PREPARED_CORPUS_PATH_ENV, None),
            (TIMING_ENV, Some("1")),
            (ALLOCATIONS_ENV, None),
        ],
    ) {
        return;
    }
    let directory = tempfile::tempdir().unwrap();
    let source = directory.path().join("source.jsonl");
    std::fs::write(&source, b"{\"texts\":[\"hello\"]}\n").unwrap();
    let mut run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
    run.artifact_dir = directory.path().join("artifacts");
    let workload: ScheduledWorkloadConfigV2 = serde_json::from_value(serde_json::json!({
        "worker_count": 1, "dataset": {"type": "file", "path": source, "format": "", "entries": 1, "osl": {"value": 8.0}},
        "tokenizer": {"name": "builtin"}, "phases": [],
    })).unwrap();
    let context = plan_assembly_context_with_inputs(Arc::new(
        aiperf_workloads::input::dataset_input::BuiltinRunnerDatasetInputAdapterResolver::new(),
    ));
    let factory = ScheduledWorkloadFactoryV2 {
        tokenizers: Arc::new(NativeOnlineTokenizerSourceResolver::default()),
    };
    let prepared = factory
        .prepare_distributed_corpus(&run, &context, &workload)
        .unwrap();
    let published = directory.path().join("prepared.bin");
    publish_prepared_corpus_bytes(&published, &prepared.snapshot.encode().unwrap()).unwrap();
    let mut overrides =
        aiperf_workloads::input::prepared_source::PreparedSourceOverrides::default();
    overrides
        .attach_prepared_corpus(read_published_corpus(&published).unwrap())
        .unwrap();
    std::fs::remove_file(&source).unwrap();
    let missing_context = context.clone();
    let context = context.with_source_overrides(overrides);
    let mut run = run;
    run.cfg
        .runtime
        .get_or_insert_with(Default::default)
        .prepared_corpus_base_url = Some("http://controller:9700/dataset".into());
    let assert_failed_read = |run: &BenchmarkRun| {
        let phases = published_load_record_phases(run).expect("failed read publishes one record");
        assert_eq!(phases, ["corpus_read"]);
    };
    let failed_timing = dataset_load_timing();
    let _ = std::fs::remove_file(run.artifact_dir.join(DATASET_LOAD_TIMINGS_FILE));
    assert!(
        lower_scheduled_with_published_corpus(
            &run,
            missing_context.lowering_context(),
            &workload,
            factory.tokenizers.as_ref(),
            Arc::new(NativeSyntheticMediaGeneratorFactory::default()),
            failed_timing.as_ref(),
        )
        .is_err(),
        "a URL restore without its snapshot fails before preparation"
    );
    write_dataset_load_timings(&run, &failed_timing.as_ref().unwrap().finish());
    assert_failed_read(&run);

    run.cfg.runtime.as_mut().unwrap().prepared_corpus_base_url = None;
    let missing = directory.path().join("missing.bin");
    // SAFETY: this test is isolated in a child; no preparation thread is active.
    unsafe {
        std::env::set_var(PREPARED_CORPUS_PATH_ENV, &missing);
    }
    let failed_timing = dataset_load_timing();
    let _ = std::fs::remove_file(run.artifact_dir.join(DATASET_LOAD_TIMINGS_FILE));
    assert!(
        lower_scheduled_with_published_corpus(
            &run,
            missing_context.lowering_context(),
            &workload,
            factory.tokenizers.as_ref(),
            Arc::new(NativeSyntheticMediaGeneratorFactory::default()),
            failed_timing.as_ref(),
        )
        .is_err(),
        "a path restore with a missing archive fails before preparation"
    );
    write_dataset_load_timings(&run, &failed_timing.as_ref().unwrap().finish());
    assert_failed_read(&run);
    // SAFETY: this test is isolated in a child; no preparation thread is active.
    unsafe {
        std::env::remove_var(PREPARED_CORPUS_PATH_ENV);
    }
    run.cfg.runtime.as_mut().unwrap().prepared_corpus_base_url =
        Some("http://controller:9700/dataset".into());

    // The caller owns the one recorder, as `prepare_with_context` does.
    let timing = dataset_load_timing();
    lower_scheduled_with_published_corpus(
        &run,
        context.lowering_context(),
        &workload,
        factory.tokenizers.as_ref(),
        Arc::new(NativeSyntheticMediaGeneratorFactory::default()),
        timing.as_ref(),
    )
    .unwrap();
    write_dataset_load_timings(&run, &timing.as_ref().unwrap().finish());
    let phases = published_load_record_phases(&run).expect("one record is published");
    let phase_index = |name: &str| {
        phases
            .iter()
            .position(|phase| phase == name)
            .unwrap_or_else(|| panic!("missing {name} from scheduled restore record: {phases:?}"))
    };
    let read = phase_index("corpus_read");
    let prepare = phase_index("endpoint_prepare");
    let restore = phase_index("corpus_restore");
    assert!(
        read < prepare && prepare < restore,
        "scheduled restore must read, prepare the endpoint, then restore: {phases:?}"
    );
    for phase in &phases {
        assert!(
            [
                "corpus_read",
                "corpus_restore",
                "endpoint_prepare",
                "resident_bind",
                // The resident bind prepares against a private draft before it
                // compiles, so the draft clone is a bind cost the record must
                // honestly report. It is not a dataset load.
                "dataset_clone",
            ]
            .contains(&phase.as_str())
                // The resident bind genuinely compiles, freezes and validates
                // programs, and records each of those passes under its own
                // name. None of them is a dataset load. The resident-bind
                // spans are named `rb_*` (`rb_delta_resolve`, `rb_loop_*`,
                // `rb_context_roots`, ...) in
                // the workloads crate's `runtime_dataset` delta programs
                // and its siblings; the older `compile_`/`freeze_`/`validate_`
                // prefixes stay admitted for the passes that still use them.
                || ["rb_", "compile_", "freeze_", "validate_"]
                    .iter()
                    .any(|prefix| phase.starts_with(prefix)),
            "a restore must not report a phase it did not run: {phases:?}"
        );
    }
    assert!(phases.iter().any(|phase| phase == "resident_bind"));
}

#[test]
fn scheduled_corpus_restore_without_a_requested_record_writes_nothing() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::scheduled_corpus_restore_without_a_requested_record_writes_nothing"
        ),
        &[
            (PREPARED_CORPUS_PATH_ENV, None),
            (TIMING_ENV, None),
            (ALLOCATIONS_ENV, None),
        ],
    ) {
        return;
    }
    assert!(
        dataset_load_timing().is_none(),
        "an unrequested record must cost no recorder"
    );
}

/// A scheduled dataset restored from a prepared-input archive announces the
/// native configuration narrative before its resident dataset binds, as a
/// fresh load does, even though its tokenizer was resolved by the caller.
#[test]
fn restored_scheduled_dataset_announces_configuration_before_binding() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::restored_scheduled_dataset_announces_configuration_before_binding"
        ),
        &[(PREPARED_CORPUS_PATH_ENV, None)],
    ) {
        return;
    }
    let directory = tempfile::tempdir().unwrap();
    let source = directory.path().join("source.jsonl");
    std::fs::write(&source, b"{\"texts\":[\"hello\"]}\n").unwrap();
    let run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
    let workload: ScheduledWorkloadConfigV2 = serde_json::from_value(serde_json::json!({
        "worker_count": 1,
        "dataset": {"type": "file", "path": source, "format": "", "entries": 1,
                    "random_seed": 73, "osl": {"value": 8.0}},
        "tokenizer": {"name": "builtin"}, "phases": [],
    }))
    .unwrap();
    let tokenizers = NativeOnlineTokenizerSourceResolver::default();
    let loaded = lower_scheduled_with_published_corpus(
        &run,
        plan_assembly_context().lowering_context(),
        &workload,
        &tokenizers,
        Arc::new(NativeSyntheticMediaGeneratorFactory::default()),
        None,
    )
    .unwrap();
    let request = scheduled_corpus_request(&run, &workload, &loaded.tokenizer).unwrap();
    let dataset = crate::phase::precache::RuntimePreparedInputSnapshot::from_scheduled_corpus_plan(
        &loaded, request,
    )
    .unwrap()
    .restore_scheduled_corpus(request)
    .unwrap();

    let context = plan_assembly_context().with_configuration_narrative();
    let (prepared_endpoint, endpoint_id, primary_model_name) =
        prepare_scheduled_endpoint(&run, context.lowering_context()).unwrap();
    let (plan, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
        bind_restored_scheduled_dataset::<NativeStaticAccuracyPlan, NativeWorkloadPlanExtension>(
            &run,
            context.lowering_context(),
            &workload,
            prepared_endpoint,
            endpoint_id,
            primary_model_name,
            loaded.tokenizer.clone(),
            dataset,
            None,
        )
    });
    plan.unwrap();
    let configuring = logs
        .find("AIPerf System is CONFIGURING")
        .unwrap_or_else(|| panic!("restoration announces configuration: {logs}"));
    let binding = logs
        .find("Preparing native resident dataset backing store")
        .unwrap_or_else(|| panic!("restoration binds the resident dataset: {logs}"));
    assert!(
        configuring < binding,
        "configuration precedes resident dataset binding: {logs}"
    );
}

#[test]
fn published_corpus_restores_resolved_metadata_without_the_authored_source() {
    use aiperf_workloads::input::dataset_input::DatasetInputAdapterResolver;
    use std::sync::atomic::{AtomicUsize, Ordering};
    #[derive(Debug)]
    struct CountedInputs(Arc<AtomicUsize>);
    #[async_trait::async_trait(?Send)]
    impl DatasetInputAdapterResolver for CountedInputs {
        fn acquisition(&self) -> aiperf_workloads::dataset::loader::AcquisitionPolicy {
            aiperf_workloads::dataset::loader::AcquisitionPolicy::default()
        }

        async fn load(
            &self,
            raw: &RawValue,
            context: &DatasetInputContext<'_>,
        ) -> Result<aiperf_workloads::input::dataset_input::PreparedDatasetInput> {
            self.0.fetch_add(1, Ordering::SeqCst);
            aiperf_workloads::input::dataset_input::BuiltinRunnerDatasetInputAdapterResolver::new()
                .load(raw, context)
                .await
        }
    }
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::published_corpus_restores_resolved_metadata_without_the_authored_source"
        ),
        &[(PREPARED_CORPUS_PATH_ENV, None)],
    ) {
        return;
    }
    let directory = tempfile::tempdir().unwrap();
    let source = directory.path().join("source.jsonl");
    let published = directory.path().join("prepared.bin");
    std::fs::write(&source, b"{\"texts\":[\"hello\"]}\n").unwrap();
    let run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
    let workload: ScheduledWorkloadConfigV2 = serde_json::from_value(serde_json::json!({
        "worker_count": 1,
        "dataset": {"type": "file", "path": source, "format": "", "entries": 1,
                    "random_seed": 73, "end_conversation_on_truncation": true,
                    "osl": {"value": 8.0}},
        "tokenizer": {"name": "builtin"}, "phases": [],
    }))
    .unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let context = plan_assembly_context_with_inputs(Arc::new(CountedInputs(calls.clone())));
    let tokenizers = NativeOnlineTokenizerSourceResolver::default();
    // Unset takes the original source-loading and binding path.
    let loaded = lower_scheduled_with_published_corpus(
        &run,
        context.lowering_context(),
        &workload,
        &tokenizers,
        Arc::new(NativeSyntheticMediaGeneratorFactory::default()),
        None,
    )
    .unwrap();
    let NativeDatasetPlan::PreparedLinear(input) = &loaded.dataset else {
        panic!("scheduled");
    };
    assert_eq!(input.detected_input_format.as_deref(), Some("single_turn"));
    assert_eq!(input.random_seed, Some(73));
    assert!(input.end_conversation_on_truncation);
    let request = scheduled_corpus_request(&run, &workload, &loaded.tokenizer).unwrap();
    let expected =
        crate::phase::precache::RuntimePreparedInputSnapshot::from_scheduled_corpus_plan(
            &loaded, request,
        )
        .unwrap()
        .encode()
        .unwrap();
    // The generic restore carries no preparation request, so it must refuse a
    // corpus artifact rather than restore it unbound. This is the guard that makes
    // the binding universal; without a test it could silently regress.
    let corpus_snapshot =
        crate::phase::precache::RuntimePreparedInputSnapshot::from_scheduled_corpus_plan(
            &loaded, request,
        )
        .unwrap();
    let factory: Arc<dyn StaticAccuracyEvaluatorFactory> = Arc::new(NeverEvaluatorFactory);
    let Err(refusal) = corpus_snapshot.restore(factory) else {
        panic!("a corpus artifact must not restore through the generic entry point");
    };
    assert!(
        refusal.to_string().contains("restore_scheduled_corpus"),
        "refusal must name the bound entry points: {refusal}"
    );
    // SAFETY: this test is isolated in a child; no preparation thread is active.
    unsafe {
        std::env::set_var(PREPARED_CORPUS_PATH_ENV, &published);
    }
    let stale_part = published.with_extension("part");
    std::fs::write(&stale_part, b"stale interrupted publication").unwrap();
    publish_prepared_corpus_if_requested(&loaded, request).unwrap();
    assert_eq!(
        std::fs::read(&stale_part).unwrap(),
        b"stale interrupted publication"
    );
    assert_eq!(
        aiperf_workloads::precache::decompress_delivery_snapshot(
            &std::fs::read(&published).unwrap()
        )
        .unwrap(),
        expected
    );
    std::fs::remove_file(&source).unwrap();
    let restored = lower_scheduled_with_published_corpus(
        &run,
        context.lowering_context(),
        &workload,
        &tokenizers,
        Arc::new(NativeSyntheticMediaGeneratorFactory::default()),
        None,
    )
    .unwrap();
    let NativeDatasetPlan::PreparedLinear(input) = &restored.dataset else {
        panic!("scheduled");
    };
    assert_eq!(restored.tokenizer.name, loaded.tokenizer.name);
    assert_eq!(restored.tokenizer.identity, loaded.tokenizer.identity);
    assert_eq!(
        restored.tokenizer.per_model_identity,
        loaded.tokenizer.per_model_identity
    );
    assert!(input.resident_endpoint_binding.is_some());
    let NativeDatasetPlan::PreparedLinear(original) = &loaded.dataset else {
        panic!("scheduled");
    };
    let metadata = |input: &aiperf_workloads::input::dataset_input::PreparedDatasetInput| {
        (
            input.random_seed,
            input.default_output_tokens,
            input.skip_inputs_json,
            input.detected_input_format.clone(),
            input.cache_bust_target,
            input.agentic_cache_bust_target,
            input.agentic_trees.as_ref().clone(),
            input.agentic_lanes.as_ref().clone(),
            input.end_conversation_on_truncation,
        )
    };
    assert_eq!(metadata(input), metadata(original));
    assert!(input.warmup_handoff.is::<()>());
    assert!(original.warmup_handoff.is::<()>());
    // Endpoint rebinding may append derived packed-store cache layers; those
    // physical archive bytes are not the source-conversation equality contract.
    assert_eq!(
        input.dataset.conversations(),
        original.dataset.conversations()
    );
    let factory = ScheduledWorkloadFactoryV2 {
        tokenizers: Arc::new(NativeOnlineTokenizerSourceResolver::default()),
    };
    let facts = factory
        .distributed_corpus_facts(
            &run,
            &context,
            &crate::runtime::registry::OnlineHttpTransportConfigV2::default(),
            &workload,
            "http",
        )
        .unwrap()
        .unwrap();
    assert_eq!(facts.sampleable_capacity, 1);
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "facts must use the published corpus"
    );
    let mut changed_run = run.clone();
    changed_run.random_seed = Some(991);
    let mismatch = lower_scheduled_with_published_corpus(
        &changed_run,
        context.lowering_context(),
        &workload,
        &tokenizers,
        Arc::new(NativeSyntheticMediaGeneratorFactory::default()),
        None,
    )
    .err()
    .expect("a valid corpus from another request must be refused");
    let message = format!("{mismatch:#}");
    assert!(
        message.contains("preparation request mismatch"),
        "a real setting mismatch must still be reported: {message}"
    );
    // The fingerprint is a one-way digest: the diagnostic may report both
    // fingerprints but must never assert which authored setting changed.
    assert!(
        !message.contains("a corpus-selecting setting changed"),
        "the diagnostic must not claim a setting changed: {message}"
    );
    assert!(
        message.contains(&blake3::Hash::from_bytes(request).to_hex().to_string()),
        "the diagnostic must report the archive's recorded fingerprint: {message}"
    );
    assert!(
        message.contains(
            &blake3::Hash::from_bytes(
                scheduled_corpus_request(&changed_run, &workload, &loaded.tokenizer).unwrap()
            )
            .to_hex()
            .to_string()
        ),
        "the diagnostic must report this run's expected fingerprint: {message}"
    );
    // Run identity is NOT corpus identity. `benchmark_id` is minted fresh on
    // every invocation and is not authorable from Config v2, so binding it
    // would make two invocations of one authored configuration unable to share
    // a corpus. The graph arm already excludes it; the scheduled arm must too.
    let mut other_invocation = run.clone();
    other_invocation.benchmark_id.push_str("-different-run");
    let restored_by_other_invocation = lower_scheduled_with_published_corpus(
        &other_invocation,
        context.lowering_context(),
        &workload,
        &tokenizers,
        Arc::new(NativeSyntheticMediaGeneratorFactory::default()),
        None,
    )
    .expect("a corpus from another invocation of the same authored configuration must restore");
    let NativeDatasetPlan::PreparedLinear(other_input) = &restored_by_other_invocation.dataset
    else {
        panic!("scheduled");
    };
    assert_eq!(
        other_input.dataset.conversations(),
        original.dataset.conversations(),
        "the restored corpus must be the published one, not a re-lowering"
    );
    for field in [
        "random_seed",
        "cache_bust_target",
        "agentic_cache_bust_target",
        "end_conversation_on_truncation",
    ] {
        let missing = snapshot_without_descriptor_field(&expected, field);
        publish_prepared_corpus_bytes(&published, &missing).unwrap();
        let error = read_published_scheduled_corpus(&published, request)
            .err()
            .unwrap();
        assert!(format!("{error:#}").contains(field), "{field}: {error:#}");
        assert!(
            factory
                .distributed_corpus_facts(
                    &run,
                    &context,
                    &crate::runtime::registry::OnlineHttpTransportConfigV2::default(),
                    &workload,
                    "http",
                )
                .is_err()
        );
    }
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "mismatch/refusal cannot reload source"
    );
    // An ordinary runtime cache is still byte-compatible and lacks the opt-in
    // loader record: it cannot silently be promoted to a published corpus.
    let ordinary = crate::phase::precache::RuntimePreparedInputSnapshot::from_plan(&loaded)
        .unwrap()
        .encode()
        .unwrap();
    assert!(
        !ordinary
            .windows(b"resolved_loader".len())
            .any(|window| window == b"resolved_loader")
    );
    for field in ["random_seed", "end_conversation_on_truncation"] {
        let compatible = snapshot_without_descriptor_field(&ordinary, field);
        assert!(
            crate::phase::precache::RuntimePreparedInputSnapshot::decode(&compatible).is_ok(),
            "ordinary archives retain absent-field defaults for {field}"
        );
    }
    publish_prepared_corpus_bytes(&published, &ordinary).unwrap();
    assert!(
        lower_scheduled_with_published_corpus(
            &run,
            context.lowering_context(),
            &workload,
            &tokenizers,
            Arc::new(NativeSyntheticMediaGeneratorFactory::default()),
            None
        )
        .is_err()
    );
    // Missing metadata (a bare dataset), corrupt metadata, a mixed dataset member,
    // and an absent publication are refusals, never calls to authored lowering.
    let bare = aiperf_workloads::dataset::snapshot::PreparedDatasetSnapshot::from_dataset(
        input.dataset.as_ref(),
    )
    .unwrap()
    .encode()
    .unwrap();
    publish_prepared_corpus_bytes(&published, &bare).unwrap();
    assert!(
        lower_scheduled_with_published_corpus(
            &run,
            context.lowering_context(),
            &workload,
            &tokenizers,
            Arc::new(NativeSyntheticMediaGeneratorFactory::default()),
            None
        )
        .is_err()
    );
    let mut corrupt_metadata = expected.clone();
    corrupt_metadata[32] ^= 1;
    publish_prepared_corpus_bytes(&published, &corrupt_metadata).unwrap();
    assert!(
        lower_scheduled_with_published_corpus(
            &run,
            context.lowering_context(),
            &workload,
            &tokenizers,
            Arc::new(NativeSyntheticMediaGeneratorFactory::default()),
            None
        )
        .is_err()
    );
    let mut unsupported_metadata = expected.clone();
    let version = unsupported_metadata
        .windows(b"\"version\":3".len())
        .position(|window| window == b"\"version\":3")
        .unwrap();
    unsupported_metadata[version + b"\"version\":".len()] = b'4';
    let footer = unsupported_metadata.len() - 32;
    let digest = *blake3::hash(&unsupported_metadata[..footer]).as_bytes();
    unsupported_metadata[footer..].copy_from_slice(&digest);
    publish_prepared_corpus_bytes(&published, &unsupported_metadata).unwrap();
    let error = read_published_scheduled_corpus(&published, request)
        .err()
        .unwrap();
    assert!(format!("{error:#}").contains("unsupported resolved loader metadata version"));
    let mut mismatched_dataset = expected.clone();
    let index = mismatched_dataset.len() - 65;
    mismatched_dataset[index] ^= 1;
    publish_prepared_corpus_bytes(&published, &mismatched_dataset).unwrap();
    assert!(
        lower_scheduled_with_published_corpus(
            &run,
            context.lowering_context(),
            &workload,
            &tokenizers,
            Arc::new(NativeSyntheticMediaGeneratorFactory::default()),
            None
        )
        .is_err()
    );
    std::fs::remove_file(&published).unwrap();
    assert!(
        lower_scheduled_with_published_corpus(
            &run,
            context.lowering_context(),
            &workload,
            &tokenizers,
            Arc::new(NativeSyntheticMediaGeneratorFactory::default()),
            None
        )
        .is_err()
    );
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "no source loads on any restore/refusal path"
    );
    // SAFETY: isolated child, no active preparation threads.
    unsafe {
        std::env::remove_var(PREPARED_CORPUS_PATH_ENV);
    }
    assert!(
        lower_scheduled_with_published_corpus(
            &run,
            context.lowering_context(),
            &workload,
            &tokenizers,
            Arc::new(NativeSyntheticMediaGeneratorFactory::default()),
            None
        )
        .is_err()
    );
    assert_eq!(
        calls.load(Ordering::SeqCst),
        2,
        "unset restores the ordinary authored load"
    );
}

/// Two independent invocations of one authored scheduled configuration must
/// publish byte-identical corpora, and each must restore the other's.
///
/// `benchmark_id` is minted fresh on every invocation, so a corpus identity
/// that binds it makes each publication unique to one process and unusable by
/// the next. This is the scheduled arm's counterpart to the graph arm's
/// byte-identical cross-process publication.
#[test]
fn scheduled_corpus_publications_of_one_config_are_byte_identical_and_mutually_restorable() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::scheduled_corpus_publications_of_one_config_are_byte_identical_and_mutually_restorable"
        ),
        &[(PREPARED_CORPUS_PATH_ENV, None)],
    ) {
        return;
    }
    let directory = tempfile::tempdir().unwrap();
    let source = directory.path().join("source.jsonl");
    let first = directory.path().join("first.bin");
    let second = directory.path().join("second.bin");
    std::fs::write(&source, b"{\"texts\":[\"hello\"]}\n").unwrap();
    let workload: ScheduledWorkloadConfigV2 = serde_json::from_value(serde_json::json!({
        "worker_count": 1,
        "dataset": {"type": "file", "path": source, "format": "", "entries": 1,
                    "random_seed": 73, "end_conversation_on_truncation": true,
                    "osl": {"value": 8.0}},
        "tokenizer": {"name": "builtin"}, "phases": [],
    }))
    .unwrap();
    let context = plan_assembly_context();
    let tokenizers = NativeOnlineTokenizerSourceResolver::default();
    // Two independent invocations of one authored configuration. Only the
    // per-invocation run identity differs, exactly as it does across processes.
    let first_run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
    let mut second_run = first_run.clone();
    second_run.benchmark_id.push_str("-second-invocation");
    assert_ne!(first_run.benchmark_id, second_run.benchmark_id);
    assert_eq!(
        scheduled_corpus_request(&first_run, &workload, &TokenizerSpec::default()).unwrap(),
        scheduled_corpus_request(&second_run, &workload, &TokenizerSpec::default()).unwrap(),
        "run identity is not corpus identity"
    );
    // Lower both while no publication path is configured, so each is an
    // ordinary authored lowering rather than a restore.
    let first_plan = lower_scheduled_with_published_corpus(
        &first_run,
        context.lowering_context(),
        &workload,
        &tokenizers,
        Arc::new(NativeSyntheticMediaGeneratorFactory::default()),
        None,
    )
    .unwrap();
    let second_plan = lower_scheduled_with_published_corpus(
        &second_run,
        context.lowering_context(),
        &workload,
        &tokenizers,
        Arc::new(NativeSyntheticMediaGeneratorFactory::default()),
        None,
    )
    .unwrap();
    let publish = |run: &BenchmarkRun, plan: &NativeWorkloadPlan, path: &std::path::Path| {
        // SAFETY: this test is isolated in a child; no preparation thread is active.
        unsafe {
            std::env::set_var(PREPARED_CORPUS_PATH_ENV, path);
        }
        publish_prepared_corpus_if_requested(
            plan,
            scheduled_corpus_request(run, &workload, &plan.tokenizer).unwrap(),
        )
        .unwrap();
        aiperf_workloads::precache::decompress_delivery_snapshot(&std::fs::read(path).unwrap())
            .unwrap()
    };
    let first_bytes = publish(&first_run, &first_plan, &first);
    let second_bytes = publish(&second_run, &second_plan, &second);
    assert_eq!(
        first_bytes, second_bytes,
        "two invocations of one authored configuration must publish identical corpora"
    );
    // Mutual restore: each invocation consumes the other's publication, with
    // the authored source gone so a silent re-lowering cannot pass.
    std::fs::remove_file(&source).unwrap();
    for (run, path) in [(&first_run, &second), (&second_run, &first)] {
        // SAFETY: this test is isolated in a child; no preparation thread is active.
        unsafe {
            std::env::set_var(PREPARED_CORPUS_PATH_ENV, path);
        }
        let restored = lower_scheduled_with_published_corpus(
            run,
            context.lowering_context(),
            &workload,
            &tokenizers,
            Arc::new(NativeSyntheticMediaGeneratorFactory::default()),
            None,
        )
        .expect("each publication must restore under the other invocation");
        let NativeDatasetPlan::PreparedLinear(input) = &restored.dataset else {
            panic!("scheduled");
        };
        assert_eq!(input.dataset.conversations().len(), 1);
    }
    // SAFETY: this test is isolated in a child; no preparation thread is active.
    unsafe {
        std::env::remove_var(PREPARED_CORPUS_PATH_ENV);
    }
}

#[test]
fn scheduled_agentic_corpus_publication_restores_replay_state() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::scheduled_agentic_corpus_publication_restores_replay_state"
        ),
        &[(PREPARED_CORPUS_PATH_ENV, None)],
    ) {
        return;
    }
    let directory = tempfile::tempdir().unwrap();
    let source = directory.path().join("mooncake.jsonl");
    let published = directory.path().join("prepared.bin");
    std::fs::write(
        &source,
        b"{\"session_id\":\"mooncake-session\",\"timestamp\":0,\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}],\"output_length\":1}\n{\"session_id\":\"mooncake-session\",\"delay\":1000,\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"},{\"role\":\"assistant\",\"content\":\"Hi\"},{\"role\":\"user\",\"content\":\"Continue\"}],\"output_length\":1}\n",
    )
    .unwrap();
    let phase = serde_json::json!({
        "name": "profiling", "type": "concurrency", "concurrency": 1,
        "requests": 2, "duration": 1.0, "exclude_from_results": false, "seamless": false
    });
    let mut run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
    run.artifact_dir = directory.path().join("artifacts");
    run.random_seed = Some(73);
    run.cfg.datasets = Some(
        serde_json::from_value(serde_json::json!([{
            "type": "file", "format": "mooncake_trace",
            "sampling": "sequential", "options": {}
        }]))
        .unwrap(),
    );
    run.cfg.system_idle_gap_cap_seconds = Some(10.0);
    run.cfg.trajectory_start_min_ratio = Some(0.5);
    run.cfg.trajectory_start_max_ratio = Some(0.5);
    let mut authored_phase = phase.clone();
    authored_phase["timing_mode"] = serde_json::json!("agentic_replay");
    run.cfg.phases = serde_json::from_value(serde_json::json!([authored_phase])).unwrap();
    let workload: ScheduledWorkloadConfigV2 = serde_json::from_value(serde_json::json!({
        "worker_count": 1,
        "dataset": {
            "type": "file", "path": source, "format": "mooncake_trace",
            "entries": 2, "random_seed": 73
        },
        "tokenizer": {"name": "builtin"},
        "phases": [phase],
    }))
    .unwrap();
    let context = plan_assembly_context();
    let tokenizers = NativeOnlineTokenizerSourceResolver::default();
    let loaded = lower_scheduled_with_published_corpus(
        &run,
        context.lowering_context(),
        &workload,
        &tokenizers,
        Arc::new(NativeSyntheticMediaGeneratorFactory::default()),
        None,
    )
    .unwrap();
    let NativeDatasetPlan::PreparedLinear(original) = &loaded.dataset else {
        panic!("scheduled Mooncake must produce a prepared linear dataset");
    };
    assert!(original.agentic_cache_bust_target.is_some());
    assert!(!original.agentic_lanes.lanes.is_empty());
    assert!(
        original
            .agentic_lanes
            .lanes
            .iter()
            .flat_map(|lane| &lane.members)
            .any(|member| member.next_turn_index > 0),
        "the delay-based t* must require a primer"
    );
    assert_eq!(loaded.phases.len(), 2, "warmup plus profiling");
    assert_eq!(loaded.authored_phase_indices, [None, Some(0)]);
    assert!(
        aiperf_workloads::phase_decision::agentic_replay::downcast_warmup_handoff_carrier(
            &original.warmup_handoff,
        )
        .is_some()
    );
    let request = scheduled_corpus_request(&run, &workload, &loaded.tokenizer).unwrap();
    // SAFETY: this test is isolated in a child; no preparation thread is active.
    unsafe {
        std::env::set_var(PREPARED_CORPUS_PATH_ENV, &published);
    }
    publish_prepared_corpus_if_requested(&loaded, request).unwrap();
    std::fs::remove_file(&source).unwrap();
    let restored = lower_scheduled_with_published_corpus(
        &run,
        context.lowering_context(),
        &workload,
        &tokenizers,
        Arc::new(NativeSyntheticMediaGeneratorFactory::default()),
        None,
    )
    .expect("a published scheduled AgenticReplay corpus must restore without its source");
    let NativeDatasetPlan::PreparedLinear(input) = &restored.dataset else {
        panic!("scheduled Mooncake must restore a prepared linear dataset");
    };
    let PhaseSpec::AgenticReplay {
        system_idle_gap_cap_seconds,
        ..
    } = &restored.phases[0]
    else {
        panic!("scheduled Mooncake must restore its AgenticReplay phase");
    };
    assert_eq!(*system_idle_gap_cap_seconds, Some(10.0));
    assert_eq!(restored.phases.len(), 2, "warmup plus profiling");
    assert_eq!(restored.authored_phase_indices, [None, Some(0)]);
    assert_eq!(
        input.dataset.conversations(),
        original.dataset.conversations()
    );
    assert_eq!(input.agentic_trees, original.agentic_trees);
    assert_eq!(input.agentic_lanes, original.agentic_lanes);
    assert_eq!(
        input.agentic_cache_bust_target,
        original.agentic_cache_bust_target
    );
    assert!(input.resident_endpoint_binding.is_some());
    assert!(
        aiperf_workloads::phase_decision::agentic_replay::downcast_warmup_handoff_carrier(
            &input.warmup_handoff,
        )
        .is_some()
    );
}

#[test]
fn scheduled_agentic_cache_bust_policy_preserves_explicit_none_and_wrap() {
    let workload: ScheduledWorkloadConfigV2 = serde_json::from_value(serde_json::json!({
        "worker_count": 1,
        "dataset": {
            "type": "file", "path": "/unused", "format": "mooncake_trace",
            "cache_bust": {"target": "none"},
            "options": {"allow_dataset_wrap": true}
        },
        "tokenizer": {"name": "builtin"}, "phases": [],
    }))
    .unwrap();
    let (target, allow_wrap) = super::scheduled_agentic_cache_bust_policy(&workload).unwrap();
    assert_eq!(
        target,
        aiperf_core::model::exchange::cache_bust::CacheBustTarget::None
    );
    assert!(allow_wrap);
    let fallback: ScheduledWorkloadConfigV2 = serde_json::from_value(serde_json::json!({
        "worker_count": 1,
        "dataset": {
            "type": "file", "path": "/unused", "format": "mooncake_trace",
            "synthesis": {"cache_bust_target": null},
            "cache_bust": {"target": "system_prefix"}
        },
        "tokenizer": {"name": "builtin"}, "phases": [],
    }))
    .unwrap();
    assert_eq!(
        super::scheduled_agentic_cache_bust_policy(&fallback)
            .unwrap()
            .0,
        aiperf_core::model::exchange::cache_bust::CacheBustTarget::SystemPrefix
    );
}

#[test]
fn scheduled_agentic_route_uses_normalized_engine_selector() {
    let mut run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
    run.cfg.datasets = Some(
        serde_json::from_value(serde_json::json!([{
            "type": "file", "sampling": "sequential", "options": {}
        }]))
        .unwrap(),
    );
    run.cfg.scenario = Some("inferencex-agentx-mvp".to_owned());
    run.cfg.phases = serde_json::from_value(serde_json::json!([{
        "name": "profiling", "type": "concurrency", "concurrency": 1,
        "requests": 1, "exclude_from_results": false, "seamless": false,
        "timing_mode": "agentic_replay"
    }]))
    .unwrap();
    for selector in ["graph", "Graph", " graph "] {
        run.cfg.replay_engine = Some(selector.to_owned());
        assert!(
            !super::scheduled_agentic_replay_requested(&run).unwrap(),
            "{selector:?}"
        );
    }
    run.cfg.replay_engine = Some("trajectory".to_owned());
    assert!(super::scheduled_agentic_replay_requested(&run).unwrap());
    run.cfg.replay_engine = Some("unknown".to_owned());
    assert!(super::scheduled_agentic_replay_requested(&run).is_err());
}

#[test]
fn scheduled_agentic_composition_rejects_noncentral_dispatch() {
    let phase = serde_json::json!({
        "name": "profiling", "type": "concurrency", "concurrency": 1,
        "requests": 1, "exclude_from_results": false, "seamless": false
    });
    let workload: ScheduledWorkloadConfigV2 = serde_json::from_value(serde_json::json!({
        "worker_count": 2,
        "dataset": {"type": "file", "path": "/unused", "format": "mooncake_trace"},
        "tokenizer": {"name": "builtin"}, "phases": [phase.clone()],
    }))
    .unwrap();
    let mut run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
    let mut authored = phase;
    authored["timing_mode"] = serde_json::json!("agentic_replay");
    run.cfg.phases = serde_json::from_value(serde_json::json!([authored])).unwrap();
    run.cfg
        .runtime
        .get_or_insert_with(Default::default)
        .dispatch = Some(aiperf_core::config::model::DispatchMode::Independent);
    let error = super::validate_scheduled_agentic_composition(&run, &workload).unwrap_err();
    assert!(error.to_string().contains("requires centralized dispatch"));
}

#[test]
fn scheduled_agentic_composition_rejects_finite_replay() {
    let phase = serde_json::json!({
        "name": "profiling", "type": "concurrency", "concurrency": 1,
        "requests": 1, "exclude_from_results": false, "seamless": false
    });
    let workload: ScheduledWorkloadConfigV2 = serde_json::from_value(serde_json::json!({
        "worker_count": 1,
        "dataset": {"type": "file", "path": "/unused", "format": "mooncake_trace"},
        "tokenizer": {"name": "builtin"}, "phases": [phase.clone()],
    }))
    .unwrap();
    let mut run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
    run.cfg.datasets = Some(
        serde_json::from_value(serde_json::json!([{
            "type": "file", "format": "mooncake_trace",
            "sampling": "sequential", "options": {}
        }]))
        .unwrap(),
    );
    let mut authored_phase = phase;
    authored_phase["timing_mode"] = serde_json::json!("agentic_replay");
    run.cfg.phases = serde_json::from_value(serde_json::json!([authored_phase])).unwrap();
    run.cfg.finite_replay = Some(true);
    run.cfg.replay_engine = Some("trajectory".to_owned());
    run.cfg
        .runtime
        .get_or_insert_with(Default::default)
        .dispatch = Some(aiperf_core::config::model::DispatchMode::Centralized);
    let error = super::validate_scheduled_agentic_composition(&run, &workload).unwrap_err();
    assert!(error.to_string().contains("finite_replay"), "{error}");
}

fn snapshot_without_descriptor_field(bytes: &[u8], field: &str) -> Vec<u8> {
    let descriptor_len = u64::from_le_bytes(bytes[12..20].try_into().unwrap()) as usize;
    let mut descriptor: Value = serde_json::from_slice(&bytes[28..28 + descriptor_len]).unwrap();
    assert!(
        descriptor.as_object_mut().unwrap().remove(field).is_some(),
        "{field}"
    );
    let descriptor = serde_json::to_vec(&descriptor).unwrap();
    let mut sealed = bytes[..12].to_vec();
    sealed.extend_from_slice(&(descriptor.len() as u64).to_le_bytes());
    sealed.extend_from_slice(&bytes[20..28]);
    sealed.extend_from_slice(&descriptor);
    sealed.extend_from_slice(&bytes[28 + descriptor_len..bytes.len() - 32]);
    let digest = *blake3::hash(&sealed).as_bytes();
    sealed.extend_from_slice(&digest);
    sealed
}

#[test]
fn published_graph_corpus_restores_without_authored_loads() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::published_graph_corpus_restores_without_authored_loads"
        ),
        &[
            (PREPARED_CORPUS_PATH_ENV, None),
            (TIMING_ENV, None),
            (ALLOCATIONS_ENV, None),
        ],
    ) {
        return;
    }
    assert_published_graph_corpus(false, false, false);
}

#[test]
fn published_graph_corpus_restore_publishes_one_load_record() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::published_graph_corpus_restore_publishes_one_load_record"
        ),
        &[
            (PREPARED_CORPUS_PATH_ENV, None),
            (TIMING_ENV, Some("1")),
            (ALLOCATIONS_ENV, None),
        ],
    ) {
        return;
    }
    assert_published_graph_corpus(false, false, true);
}

#[test]
fn published_legacy_corpus_restores_without_authored_loads() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::published_legacy_corpus_restores_without_authored_loads"
        ),
        &[
            (PREPARED_CORPUS_PATH_ENV, None),
            (TIMING_ENV, Some("1")),
            (ALLOCATIONS_ENV, None),
        ],
    ) {
        return;
    }
    assert_published_graph_corpus(true, false, true);
    assert_published_graph_corpus(true, true, true);
}

const TIMING_ENV: &str = aiperf_workloads::dataset::dataset_timing::DATASET_TIMING_ENV;
const ALLOCATIONS_ENV: &str = aiperf_workloads::dataset::dataset_timing::DATASET_ALLOCATIONS_ENV;

/// Read the published load record's phase names, or `None` when none exists.
fn published_load_record_phases(run: &BenchmarkRun) -> Option<Vec<String>> {
    let bytes = std::fs::read(run.artifact_dir.join(DATASET_LOAD_TIMINGS_FILE)).ok()?;
    let record: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    Some(
        record["spans"]
            .as_array()
            .unwrap()
            .iter()
            .map(|span| span["phase"].as_str().unwrap().to_owned())
            .collect(),
    )
}

fn assert_published_graph_corpus(legacy: bool, accelerated: bool, record: bool) {
    use aiperf_workloads::input::graph_input::{
        BuiltinRunnerGraphInputAdapterResolver, GraphInputAdapterResolver, PreparedRunnerGraphInput,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};
    #[derive(Debug)]
    struct CountedGraph(Arc<AtomicUsize>);
    #[async_trait::async_trait(?Send)]
    impl GraphInputAdapterResolver for CountedGraph {
        fn validate_identity(&self, raw: &RawValue) -> Result<()> {
            BuiltinRunnerGraphInputAdapterResolver::new().validate_identity(raw)
        }
        async fn load(
            &self,
            raw: &RawValue,
            context: &GraphInputContext<'_>,
        ) -> Result<PreparedRunnerGraphInput> {
            self.0.fetch_add(1, Ordering::SeqCst);
            BuiltinRunnerGraphInputAdapterResolver::new()
                .load(raw, context)
                .await
        }
    }
    let directory = tempfile::tempdir().unwrap();
    let source = directory.path().join("source.json");
    let published = directory.path().join("prepared.bin");
    std::fs::write(&source, r#"{"id":"policy-root","models":["model"],"block_size":8,"hash_id_scope":"local","requests":[{"t":0.0,"type":"n","model":"model","in":16,"out":1,"hash_ids":[1,2],"api_time":0.001},{"t":1.0,"type":"n","model":"model","in":24,"out":1,"hash_ids":[1,2,3],"api_time":0.001}]}"#).unwrap();
    let mut run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
    run.artifact_dir = directory.path().join("artifacts");
    run.random_seed = Some(73);
    run.cfg.trajectory_start_min_ratio = Some(0.5);
    run.cfg.trajectory_start_max_ratio = Some(0.5);
    run.cfg
        .runtime
        .get_or_insert_with(Default::default)
        .dispatch = Some(aiperf_core::config::model::DispatchMode::Centralized);
    let raw = serde_json::json!({
        "worker_count": 1, "replay_engine": if legacy { "trajectory" } else { "graph" },
        "tokenizer": {"name":"builtin"},
        "dataset": {"type":"file", "path":source, "format":"weka_trace", "sampling":"sequential",
            "prompts":{"corpus":"sonnet"},
            "synthesis":{"speedup_ratio":1.0,"prefix_len_multiplier":1.0,"prefix_root_multiplier":1,"prompt_len_multiplier":1.0,"output_len_multiplier":1.0}},
        "phases":[{"name":"profiling","type":"concurrency","concurrency":1,"requests":2,
            "exclude_from_results":false,"agentic_cache_warmup_duration":if accelerated { Some(0.25) } else { None }}]
    });
    let workload: GraphWorkloadConfigV2 = serde_json::from_value(raw.clone()).unwrap();
    let graph_calls = Arc::new(AtomicUsize::new(0));
    let context = plan_assembly_context_with_resolvers(
        Arc::new(
            aiperf_workloads::input::dataset_input::BuiltinRunnerDatasetInputAdapterResolver::new(),
        ),
        Arc::new(CountedGraph(graph_calls.clone())),
    );
    let tokenizers = NativeOnlineTokenizerSourceResolver::default();
    let before_legacy = LEGACY_SOURCE_LOADS.load(Ordering::SeqCst);
    let loaded =
        lower_graph_with_published_corpus(&run, context.lowering_context(), &workload, &tokenizers)
            .unwrap();
    let request = graph_corpus_request(&run, &workload, &loaded.tokenizer).unwrap();
    let snapshot = crate::phase::precache::RuntimePreparedInputSnapshot::from_graph_corpus_plan(
        &loaded, request,
    )
    .unwrap();
    let expected = snapshot.encode().unwrap();
    // SAFETY: isolated child; preparation threads have drained.
    unsafe {
        std::env::set_var(PREPARED_CORPUS_PATH_ENV, &published);
    }
    // Exercise the actual factory producer, not just the codec/write helper.
    let factory = graph_workload_factory(&WorkloadFactoryBindings::default()).unwrap();
    let authored = serde_json::value::to_raw_value(&raw).unwrap();
    factory
        .materialize_prepared_input(&run, &context, factory.validate(&authored).unwrap())
        .unwrap();
    assert_eq!(
        aiperf_workloads::precache::decompress_delivery_snapshot(
            &std::fs::read(&published).unwrap()
        )
        .unwrap(),
        expected
    );
    std::fs::remove_file(&source).unwrap();
    let restored =
        lower_graph_with_published_corpus(&run, context.lowering_context(), &workload, &tokenizers)
            .unwrap();
    let mut worker_run = serde_json::to_value(&run).unwrap();
    worker_run["cfg"]["runtime"]["worker_groups"] = serde_json::json!(9);
    worker_run["cfg"]["runtime"]["workers"] = serde_json::json!(2);
    let worker_run: BenchmarkRun = serde_json::from_value(worker_run).unwrap();
    assert_eq!(
        request,
        graph_corpus_request(&worker_run, &workload, &loaded.tokenizer).unwrap(),
        "topology is not corpus identity"
    );
    assert!(
        lower_graph_with_published_corpus(
            &worker_run,
            context.lowering_context(),
            &workload,
            &tokenizers
        )
        .is_ok()
    );
    let phase_facts = |plan: &NativeWorkloadPlan| {
        plan.phases
            .iter()
            .map(|phase| {
                let common = phase.common();
                let timing = match phase {
                    PhaseSpec::AgenticReplay {
                        start_min_ratio,
                        start_max_ratio,
                        idle_gap_cap_seconds,
                        system_idle_gap_cap_seconds,
                        burst_phase_starts,
                        finite_replay,
                        concurrency,
                        ..
                    } => {
                        serde_json::json!([
                            start_min_ratio,
                            start_max_ratio,
                            idle_gap_cap_seconds,
                            system_idle_gap_cap_seconds,
                            burst_phase_starts,
                            finite_replay,
                            concurrency
                        ])
                    }
                    _ => serde_json::json!([phase.concurrency(), phase.rate()]),
                };
                serde_json::json!({"name": common.name, "warmup": common.is_warmup(),
            "exclude": common.exclude_from_results, "requests": common.requests,
            "sessions": common.sessions, "duration": common.duration,
            "grace": common.grace_period, "seamless": common.seamless,
            "warmup_duration": common.agentic_cache_warmup_duration,
            "warmup_requests_per_lane": common.warmup_requests_per_lane,
            "warmup_grace": common.agentic_warmup_grace_period, "timing": timing})
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(phase_facts(&loaded), phase_facts(&restored));
    assert_eq!(
        loaded.authored_phase_indices,
        restored.authored_phase_indices
    );
    match (&loaded.dataset, &restored.dataset) {
        (NativeDatasetPlan::Graph(original), NativeDatasetPlan::Graph(input)) => {
            assert_eq!(
                crate::phase::precache::RuntimePreparedInputSnapshot::from_dataset_plan(
                    &loaded.dataset
                )
                .unwrap(),
                crate::phase::precache::RuntimePreparedInputSnapshot::from_dataset_plan(
                    &restored.dataset
                )
                .unwrap()
            );
            assert_eq!(original.input.metadata.format, input.input.metadata.format);
            validate_graph_endpoint_profile_references(&input.input, context.lowering_context())
                .unwrap();
        }
        (NativeDatasetPlan::PreparedLinear(original), NativeDatasetPlan::PreparedLinear(input)) => {
            assert_eq!(
                original.dataset.conversations(),
                input.dataset.conversations()
            );
            assert_eq!(original.agentic_trees, input.agentic_trees);
            assert_eq!(original.agentic_lanes, input.agentic_lanes);
            assert_eq!(original.random_seed, input.random_seed);
            assert_eq!(
                original.agentic_cache_bust_target,
                input.agentic_cache_bust_target
            );
            assert!(input.resident_endpoint_binding.is_some());
            let carrier =
                aiperf_workloads::phase_decision::agentic_replay::downcast_warmup_handoff_carrier(
                    &input.warmup_handoff,
                )
                .unwrap();
            assert!(carrier.lock().unwrap().is_none());
            let original_carrier =
                aiperf_workloads::phase_decision::agentic_replay::downcast_warmup_handoff_carrier(
                    &original.warmup_handoff,
                )
                .unwrap();
            assert!(!Arc::ptr_eq(&carrier, &original_carrier));
            *carrier.lock().unwrap() =
                Some(aiperf_workloads::agentx::handoff::WarmupHandoff::default());
            assert!(
                crate::phase::precache::RuntimePreparedInputSnapshot::from_graph_corpus_plan(
                    &restored, request
                )
                .is_err(),
                "live handoff must never be dropped"
            );
            *carrier.lock().unwrap() = None;
            let held = carrier.lock().unwrap();
            assert!(
                crate::phase::precache::RuntimePreparedInputSnapshot::from_graph_corpus_plan(
                    &restored, request
                )
                .is_err(),
                "borrowed carrier fails closed"
            );
            drop(held);
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _guard = carrier.lock().unwrap();
                panic!("poison publication carrier");
            }));
            assert!(
                crate::phase::precache::RuntimePreparedInputSnapshot::from_graph_corpus_plan(
                    &restored, request
                )
                .is_err(),
                "poisoned carrier fails closed"
            );
            assert_eq!(
                restored.phases[0].common().agentic_cache_warmup_duration,
                if accelerated { Some(0.25) } else { None }
            );
        }
        _ => panic!("incompatible restored arm"),
    }
    // Exercise the HTTP consuming arm with the exact decoded snapshot type.
    // Removing the archive proves execution does not reopen the verified path.
    let mut http_run = run.clone();
    http_run
        .cfg
        .runtime
        .as_mut()
        .unwrap()
        .prepared_corpus_base_url = Some("http://controller:9700/dataset".into());
    // Discard the records the earlier calls published, so the check below can
    // only see what this failing read collects.
    let _ = std::fs::remove_file(run.artifact_dir.join(DATASET_LOAD_TIMINGS_FILE));
    assert!(
        lower_graph_with_published_corpus(
            &http_run,
            context.lowering_context(),
            &workload,
            &tokenizers
        )
        .is_err()
    );
    // A corpus read that failed still spent the time it spent, so it publishes
    // the record it collected rather than returning silently. The failure is in
    // the read, so only its dedicated phase appears: no restore or bind ran.
    let assert_failed_read = |run: &BenchmarkRun| match (record, published_load_record_phases(run))
    {
        (false, None) => {}
        (false, Some(phases)) => {
            panic!("no record was requested, yet the failed read published {phases:?}")
        }
        (true, None) => panic!("a corpus read that failed published no load record"),
        (true, Some(phases)) => assert_eq!(phases, ["corpus_read"]),
    };
    assert_failed_read(&run);

    http_run
        .cfg
        .runtime
        .as_mut()
        .unwrap()
        .prepared_corpus_base_url = None;
    let missing = directory.path().join("missing.bin");
    // SAFETY: isolated child; preparation threads have drained.
    unsafe {
        std::env::set_var(PREPARED_CORPUS_PATH_ENV, &missing);
    }
    let _ = std::fs::remove_file(run.artifact_dir.join(DATASET_LOAD_TIMINGS_FILE));
    assert!(
        lower_graph_with_published_corpus(
            &http_run,
            context.lowering_context(),
            &workload,
            &tokenizers
        )
        .is_err(),
        "a path restore with a missing archive fails before tokenizer resolution"
    );
    assert_failed_read(&run);
    // SAFETY: isolated child; preparation threads have drained.
    unsafe {
        std::env::set_var(PREPARED_CORPUS_PATH_ENV, &published);
    }
    http_run
        .cfg
        .runtime
        .as_mut()
        .unwrap()
        .prepared_corpus_base_url = Some("http://controller:9700/dataset".into());
    let snapshot = read_published_corpus(&published).unwrap();
    // The value the HTTP arm consumes is the authored corpus, byte for byte.
    assert_eq!(snapshot.encode().unwrap(), expected);
    let mut overrides =
        aiperf_workloads::input::prepared_source::PreparedSourceOverrides::default();
    overrides.attach_prepared_corpus(snapshot).unwrap();
    std::fs::remove_file(&published).unwrap();
    let http_context = context.clone().with_source_overrides(overrides);
    // Discard whatever the source-loading calls above published, so the record
    // read below can only have come from the restore.
    let _ = std::fs::remove_file(run.artifact_dir.join(DATASET_LOAD_TIMINGS_FILE));
    let http_restored = lower_graph_with_published_corpus(
        &http_run,
        http_context.lowering_context(),
        &workload,
        &tokenizers,
    )
    .unwrap();
    match (record, published_load_record_phases(&run)) {
        (false, None) => {}
        (false, Some(phases)) => {
            panic!("no record was requested, yet the restore published {phases:?}")
        }
        (true, None) => panic!("a restore that was asked for a load record published none"),
        (true, Some(phases)) => {
            // Exactly the work the restore ran: no source read, parse, compile
            // or freeze phase may be reported for a load that never happened.
            // Snapshot acquisition and early validation form corpus_read.
            // Tokenizer identity is established before the request check, so its
            // real span precedes corpus_restore. Legacy WEKA adds resident_bind.
            let expected: &[&str] = if legacy {
                &["corpus_read", "corpus_restore", "resident_bind"]
            } else {
                &["corpus_read", "tokenizer_resolve", "corpus_restore"]
            };
            assert_eq!(phases, expected);
        }
    }
    assert_eq!(phase_facts(&loaded), phase_facts(&http_restored));
    let republished = crate::phase::precache::RuntimePreparedInputSnapshot::from_graph_corpus_plan(
        &http_restored,
        request,
    )
    .unwrap()
    .encode()
    .unwrap();
    if legacy {
        // A legacy corpus is restored and then rebound to the worker's endpoint,
        // and binding re-lowers it. Endpoint-bound request programs are never
        // published (only the authored program arena is), so rebinding rebuilds
        // them in a fresh program layer. That consumes one more layer ordinal and
        // advances the store's `SnapshotLayout::next_layer` high-water mark,
        // while every content layer, chunk and node is deduplicated against the
        // restored store and stays identical. Re-encoding the rebound plan is
        // therefore not byte-identical to the authored one; prove the corpus
        // itself is.
        let (NativeDatasetPlan::PreparedLinear(original), NativeDatasetPlan::PreparedLinear(input)) =
            (&loaded.dataset, &http_restored.dataset)
        else {
            panic!("legacy corpus must restore a prepared linear dataset");
        };
        assert_eq!(
            original.dataset.conversations(),
            input.dataset.conversations()
        );
        assert_eq!(original.agentic_trees, input.agentic_trees);
        assert_eq!(original.agentic_lanes, input.agentic_lanes);
        assert_eq!(original.random_seed, input.random_seed);
        assert_eq!(
            original.agentic_cache_bust_target,
            input.agentic_cache_bust_target
        );
        assert_eq!(
            serde_json::to_value(original.dataset.programs().as_ref()).unwrap(),
            serde_json::to_value(input.dataset.programs().as_ref()).unwrap(),
            "the published authored program arena is restored unchanged"
        );
        let authored = original.dataset.segments().as_ref();
        let rebound = input.dataset.segments().as_ref();
        assert_eq!(authored.len(), rebound.len(), "rebinding adds no content");
        let handles = authored.handles().collect::<Vec<_>>();
        assert_eq!(handles, rebound.handles().collect::<Vec<_>>());
        for handle in handles {
            let (left, right) = (
                authored.required_node(handle).unwrap(),
                rebound.required_node(handle).unwrap(),
            );
            assert_eq!(left, right, "{handle:?}");
            if let Some(view) = left.bytes {
                assert_eq!(
                    authored.bytes(view).unwrap(),
                    rebound.bytes(view).unwrap(),
                    "{handle:?}"
                );
            }
        }
        let (authored_layout, rebound_layout) =
            (authored.snapshot_layout(), rebound.snapshot_layout());
        assert_eq!(authored_layout.next_chunk, rebound_layout.next_chunk);
        // Rebinding allocates exactly one extra program layer, because the
        // endpoint-bound request programs are rebuilt rather than restored. Pin
        // the step so a rebind that leaked layers cannot pass as "never went
        // backwards".
        assert_eq!(
            rebound_layout.next_layer,
            authored_layout.next_layer + 1,
            "rebinding must allocate exactly one program layer: {authored_layout:?} -> \
             {rebound_layout:?}"
        );
    } else {
        // Graph restoration does not rebind the dataset through resident
        // lowering, so the restored plan republishes the authored bytes exactly.
        assert_eq!(republished, expected);
    }

    let ordinary = crate::phase::precache::RuntimePreparedInputSnapshot::from_plan(&loaded)
        .unwrap()
        .encode()
        .unwrap();
    publish_prepared_corpus_bytes(&published, &ordinary).unwrap();
    assert!(
        lower_graph_with_published_corpus(&run, context.lowering_context(), &workload, &tokenizers)
            .is_err()
    );
    for field in if legacy {
        &[
            "random_seed",
            "cache_bust_target",
            "agentic_cache_bust_target",
            "end_conversation_on_truncation",
        ][..]
    } else {
        &[
            "random_seed",
            "cache_bust_target",
            "system_prompt",
            "plan_fidelity_gate",
        ][..]
    } {
        let missing = snapshot_without_descriptor_field(&expected, field);
        publish_prepared_corpus_bytes(&published, &missing).unwrap();
        let error = read_published_corpus(&published).err().unwrap();
        assert!(format!("{error:#}").contains(field), "{field}: {error:#}");
    }
    // Re-seal invalid descriptors too: refusal must not rely only on checksum corruption.
    for change in ["missing", "version", "format"] {
        let descriptor_len = u64::from_le_bytes(expected[12..20].try_into().unwrap()) as usize;
        let mut descriptor: Value =
            serde_json::from_slice(&expected[28..28 + descriptor_len]).unwrap();
        match change {
            "missing" => {
                descriptor
                    .as_object_mut()
                    .unwrap()
                    .remove("resolved_loader");
            }
            "version" => descriptor["resolved_loader"]["version"] = serde_json::json!(2),
            "format" if !legacy => {
                descriptor["resolved_loader"]["detected_input_format"] =
                    serde_json::json!("wrong-format")
            }
            _ => {
                descriptor["resolved_loader"]["graph_request"] =
                    serde_json::to_value([0u8; 32]).unwrap()
            }
        }
        let descriptor = serde_json::to_vec(&descriptor).unwrap();
        let mut invalid = expected[..12].to_vec();
        invalid.extend_from_slice(&(descriptor.len() as u64).to_le_bytes());
        invalid.extend_from_slice(&expected[20..28]);
        invalid.extend_from_slice(&descriptor);
        invalid.extend_from_slice(&expected[28 + descriptor_len..expected.len() - 32]);
        let digest = *blake3::hash(&invalid).as_bytes();
        invalid.extend_from_slice(&digest);
        publish_prepared_corpus_bytes(&published, &invalid).unwrap();
        assert!(
            lower_graph_with_published_corpus(
                &run,
                context.lowering_context(),
                &workload,
                &tokenizers
            )
            .is_err(),
            "{change}"
        );
    }
    for index in [32, expected.len() - 65] {
        let mut corrupt = expected.clone();
        corrupt[index] ^= 1;
        publish_prepared_corpus_bytes(&published, &corrupt).unwrap();
        assert!(
            lower_graph_with_published_corpus(
                &run,
                context.lowering_context(),
                &workload,
                &tokenizers
            )
            .is_err()
        );
    }
    publish_prepared_corpus_bytes(&published, &expected).unwrap();
    let mut mismatched: GraphWorkloadConfigV2 = serde_json::from_value(raw).unwrap();
    mismatched.system_idle_gap_cap_seconds = Some(9.0);
    let error = lower_graph_with_published_corpus(
        &run,
        context.lowering_context(),
        &mismatched,
        &tokenizers,
    )
    .err()
    .unwrap();
    assert!(format!("{error:#}").contains("preparation request mismatch"));
    if legacy {
        let mut changed_run = run.clone();
        changed_run.cfg.ignore_trace_delays = true;
        assert!(
            lower_graph_with_published_corpus(
                &changed_run,
                context.lowering_context(),
                &workload,
                &tokenizers
            )
            .is_err()
        );
        changed_run.cfg.ignore_trace_delays = false;
        changed_run.cfg.burst_phase_starts = Some(true);
        assert!(
            lower_graph_with_published_corpus(
                &changed_run,
                context.lowering_context(),
                &workload,
                &tokenizers
            )
            .is_err()
        );
    }
    std::fs::remove_file(&published).unwrap();
    assert!(
        lower_graph_with_published_corpus(&run, context.lowering_context(), &workload, &tokenizers)
            .is_err()
    );
    assert_eq!(
        graph_calls.load(Ordering::SeqCst),
        if legacy { 0 } else { 2 }
    );
    assert_eq!(
        LEGACY_SOURCE_LOADS.load(Ordering::SeqCst) - before_legacy,
        if legacy { 2 } else { 0 }
    );
    // SAFETY: isolated child, no active preparation threads.
    unsafe {
        std::env::remove_var(PREPARED_CORPUS_PATH_ENV);
    }
    assert!(
        lower_graph_with_published_corpus(&run, context.lowering_context(), &workload, &tokenizers)
            .is_err()
    );
    assert_eq!(
        graph_calls.load(Ordering::SeqCst),
        if legacy { 0 } else { 3 }
    );
    assert_eq!(
        LEGACY_SOURCE_LOADS.load(Ordering::SeqCst) - before_legacy,
        if legacy { 3 } else { 0 }
    );
}

fn exact_factory_dataset(graph: bool) -> String {
    if graph {
        r#"{"type":"file","format":"weka_trace","sampling":"sequential","options":{},"osl":{"value":8.0},"records":[{"id":"root","models":["m"],"block_size":64,"hash_id_scope":"global","requests":[{"t":0.0,"type":"n","model":"m","in":128,"out":8,"hash_ids":[18446744073709551616,18446744073709551617]}]}]}"#.to_owned()
    } else {
        r#"{"type":"file","format":"random_pool","sampling":"sequential","options":{},"records":[{"texts":["hello"],"ids":[18446744073709551616,18446744073709551617]}]}"#.to_owned()
    }
}

fn raw_factory_workload(dataset: &str) -> Box<RawValue> {
    RawValue::from_string(format!(
        r#"{{"worker_count":1,"dataset":{dataset},"tokenizer":{{"name":"builtin"}},"phases":[{{"name":"profiling","type":"concurrency","concurrency":1,"requests":1,"exclude_from_results":false,"grace_period":0.125}}]}}"#
    )).expect("valid raw factory fixture")
}

#[tokio::test]
async fn graph_workload_factory_validation_preserves_exact_dataset_wire() {
    assert_workload_factory_keeps_exact_dataset(true).await;
}

#[tokio::test]
async fn scheduled_workload_factory_validation_preserves_exact_dataset_wire() {
    assert_workload_factory_keeps_exact_dataset(false).await;
}

async fn assert_workload_factory_keeps_exact_dataset(graph: bool) {
    use aiperf_workloads::input::graph_input::GraphInputAdapterResolver;

    let bindings = WorkloadFactoryBindings::default();
    let factory = if graph {
        graph_workload_factory(&bindings).unwrap()
    } else {
        scheduled_workload_factory(&bindings).unwrap()
    };
    let dataset = exact_factory_dataset(graph);
    let authored = raw_factory_workload(&dataset);
    let validated = factory
        .validate(&authored)
        .expect("actual factory validates");
    let config = workload_config::<aiperf_workloads::lowering::WorkloadConfigV2>(
        validated.as_ref(),
        "actual factory",
    )
    .unwrap();
    assert_eq!(
        config.dataset.get(),
        dataset,
        "graph={graph}: exact raw dataset after ACTUAL registered factory validation"
    );
    assert_eq!(config.phases[0].common().grace_period, Some(0.125));
    if graph {
        #[derive(serde::Deserialize)]
        struct DistributionProbe {
            osl: aiperf_workloads::input::dataset_input::DistributionSpec,
        }
        let probe: DistributionProbe = serde_json::from_str(config.dataset.get()).unwrap();
        assert!(
            matches!(probe.osl, aiperf_workloads::input::dataset_input::DistributionSpec::Fixed(spec) if spec.value == 8.0)
        );
        let resolver =
            aiperf_workloads::input::graph_input::BuiltinRunnerGraphInputAdapterResolver::new();
        let tokenizer = aiperf_core::tokenizers::TiktokenTokenizer::builtin();
        let prepared = resolver
            .load(
                &config.dataset,
                &aiperf_workloads::input::graph_input::GraphInputContext {
                    tokenizer: &tokenizer,
                    run_random_seed: Some(42),
                    load_timing: None,
                },
            )
            .await
            .expect("real downstream WEKA graph preparation");
        assert_eq!(prepared.bundle.metadata.root_count, 1);
        assert_eq!(prepared.bundle.metadata.node_count, 1);
    } else {
        use aiperf_workloads::dataset::DatasetLoader;
        #[derive(serde::Deserialize)]
        struct RecordsProbe {
            records: Box<RawValue>,
        }
        let probe: RecordsProbe = serde_json::from_str(config.dataset.get()).unwrap();
        let rows = aiperf_workloads::dataset::loaders::RandomPoolDatasetLoader
            .load(&aiperf_workloads::dataset::LoadConfig::new(
                aiperf_workloads::input::graph_input::recorded_inline_source(&probe.records),
            ))
            .await
            .expect("real downstream scheduled pool row loader");
        assert_eq!(rows.len(), 1);
        assert_eq!(
            rows[0].wire.as_deref().unwrap(),
            br#"{"texts":["hello"],"ids":[18446744073709551616,18446744073709551617]}"#
        );
    }
}

#[test]
fn workload_factory_validation_keeps_raw_last_winner_and_admission_guards() {
    let bindings = WorkloadFactoryBindings::default();
    for (graph, factory) in [
        (true, graph_workload_factory(&bindings).unwrap()),
        (false, scheduled_workload_factory(&bindings).unwrap()),
    ] {
        let dataset = exact_factory_dataset(graph);
        let valid = raw_factory_workload(&dataset);
        for loser in ["null", "false", "0", "[]", "[null]", "{}"] {
            let duplicate = valid.get().replacen(
                "\"dataset\":",
                &format!("\"dataset\":{loser},\"dataset\":"),
                1,
            );
            let raw = RawValue::from_string(duplicate).unwrap();
            let validated = factory
                .validate(&raw)
                .expect("losing dataset shape must not reject the winner");
            let config = workload_config::<aiperf_workloads::lowering::WorkloadConfigV2>(
                validated.as_ref(),
                "actual factory",
            )
            .unwrap();
            assert_eq!(config.dataset.get(), dataset, "graph={graph} loser={loser}");
        }
        let null_winner = valid.get().replacen(
            &format!("\"dataset\":{dataset}"),
            &format!("\"dataset\":{dataset},\"dataset\":null"),
            1,
        );
        assert!(
            factory
                .validate(&RawValue::from_string(null_winner).unwrap())
                .is_err()
        );
        let overflow_loser =
            valid
                .get()
                .replacen("\"dataset\":", "\"dataset\":1e400,\"dataset\":", 1);
        assert!(
            factory
                .validate(&RawValue::from_string(overflow_loser).unwrap())
                .is_err()
        );
        let deep_loser = format!("{}0{}", "[".repeat(160), "]".repeat(160));
        let too_deep = valid.get().replacen(
            "\"dataset\":",
            &format!("\"dataset\":{deep_loser},\"dataset\":"),
            1,
        );
        assert!(
            factory
                .validate(&RawValue::from_string(too_deep).unwrap())
                .is_err()
        );
        let unknown = format!("{{\"unknown\":true,{}", &valid.get()[1..]);
        assert!(
            factory
                .validate(&RawValue::from_string(unknown).unwrap())
                .is_err()
        );
        let invalid_phase = valid
            .get()
            .replacen("\"requests\":1", "\"requests\":\"invalid\"", 1);
        assert!(
            factory
                .validate(&RawValue::from_string(invalid_phase).unwrap())
                .is_err()
        );
        // Value can unwrap this reserved-token root into a valid config,
        // but the literal raw root has no dataset member. Refuse the
        // cross-view shape mismatch rather than attaching the wrong bytes.
        let encoded = serde_json::to_string(valid.get()).unwrap();
        let mismatch =
            RawValue::from_string(format!(r#"{{"$serde_json::private::RawValue":{encoded}}}"#))
                .unwrap();
        assert!(
            factory.validate(&mismatch).is_err(),
            "graph={graph}: literal and validated root shape must agree"
        );
    }
}

use aiperf_core::model::graph::driver::ReplayTraceMetadata;
use aiperf_core::model::graph::model::{
    GraphRecord, GraphTracePlan, GraphTraceProgram, TraceRecord,
};
use aiperf_core::protocol::protocol_dto::TokenizerBindingIdentity;
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_core::tokenizers::ClassPipeline;
use async_trait::async_trait;
use bytes::Bytes;

use super::*;

#[test]
fn weka_default_is_trajectory_without_rerouting_other_graph_formats() {
    let run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
    for source in ["file", "public"] {
        for format in aiperf_core::config::model::workload_kind::builtin_graph_formats() {
            let mut workload: GraphWorkloadConfigV2 = serde_json::from_value(serde_json::json!({
                "worker_count": 1,
                "dataset": {"type": source, "format": format, "name": "weka_alias"},
                "tokenizer": {"name": "builtin"},
                "phases": [],
            }))
            .expect("workload descriptor decodes");
            for selector in [None, Some(""), Some("  ")] {
                workload.replay_engine = selector.map(str::to_owned);
                assert_eq!(
                    selects_trajectory_weka_lowering(&run, &workload).unwrap(),
                    *format == "weka_trace"
                );
            }
            workload.replay_engine = Some("graph".to_owned());
            assert!(!selects_trajectory_weka_lowering(&run, &workload).unwrap());
            workload.replay_engine = Some("unknown".to_owned());
            assert!(selects_trajectory_weka_lowering(&run, &workload).is_err());
        }
    }
}

/// The routing table of a `dag_jsonl` run: format x agentic timing x
/// `replay_engine` x scenario resolves to exactly one route.
#[test]
fn dag_jsonl_routes_by_replay_engine_agentic_timing_and_scenario() {
    #[derive(Debug, PartialEq)]
    enum Route {
        Graph,
        GraphLoop,
        DagAgentic,
        RefusedOnGraph,
        RefusedOnTrajectory,
        RefusedNoProfilingPhase,
        RefusedByScenarioLock,
    }
    let workload = |engine: Option<&str>| -> GraphWorkloadConfigV2 {
        let mut workload: GraphWorkloadConfigV2 = serde_json::from_value(serde_json::json!({
            "worker_count": 1,
            "dataset": {"type": "file", "format": "dag_jsonl", "path": "unused.jsonl"},
            "tokenizer": {"name": "builtin"},
            "phases": [],
        }))
        .expect("workload descriptor decodes");
        workload.replay_engine = engine.map(str::to_owned);
        workload
    };
    let phase = |name: &str, kind: Option<&str>, authored_agentic: bool| {
        let mut phase = serde_json::json!({
            "name": name, "exclude_from_results": false,
            "seamless": false, "type": "concurrency", "concurrency": 1, "requests": 1
        });
        if let Some(kind) = kind {
            phase["kind"] = serde_json::json!(kind);
        }
        if authored_agentic {
            phase["timing_mode"] = serde_json::json!("agentic_replay");
        }
        serde_json::from_value(phase).unwrap()
    };
    let run_with = |phases: Vec<aiperf_core::config::model::phase::Phase>,
                    scenario: Option<&str>| {
        let mut run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
        run.cfg.phases = Some(phases);
        run.cfg.scenario = scenario.map(str::to_owned);
        run
    };
    let run = |authored_agentic: bool, scenario: Option<&str>| {
        run_with(
            vec![phase("profiling", Some("profiling"), authored_agentic)],
            scenario,
        )
    };
    let route = |run: &BenchmarkRun, workload: &GraphWorkloadConfigV2| -> Route {
        // Config validation and the scenario-lock validator run ahead of
        // routing in `config validate`, `profile` and direct validation. This
        // fixture is not otherwise a complete scenario run, so only the two
        // refusals a kindless phase can meet are classified here.
        if aiperf_core::config::validate::validate(&run.cfg).is_err_and(|error| {
            error
                .to_string()
                .contains("a 'profiling' phase is required")
        }) {
            return Route::RefusedNoProfilingPhase;
        }
        if crate::runtime::coordinator::validate_effective_scenario_locks(&run.cfg)
            .is_err_and(|error| error.to_string().contains("has no kind"))
        {
            return Route::RefusedByScenarioLock;
        }
        assert!(!selects_trajectory_weka_lowering(run, workload).unwrap());
        if dag_agentic::wants_dag_agentic(run, workload).unwrap() {
            return match dag_agentic::validate_dag_agentic_run(run, workload) {
                Err(error)
                    if error
                        .to_string()
                        .contains("--replay-engine trajectory replays") =>
                {
                    Route::RefusedOnTrajectory
                }
                _ => Route::DagAgentic,
            };
        }
        if validate_graph_engine_route(run, workload).is_err() {
            return Route::RefusedOnGraph;
        }
        if graph_loop_requested(run, workload).unwrap().is_some() {
            Route::GraphLoop
        } else {
            Route::Graph
        }
    };
    for (authored, scenario, engine, expected) in [
        (false, None, None, Route::Graph),
        (false, None, Some("graph"), Route::Graph),
        (false, None, Some("trajectory"), Route::RefusedOnTrajectory),
        (true, None, None, Route::DagAgentic),
        (true, None, Some("trajectory"), Route::DagAgentic),
        (true, None, Some("graph"), Route::RefusedOnGraph),
        // Planning stamps a scenario's agentic_replay lock onto the profiling
        // phase, so a planned scenario run authors agentic timing.
        (true, Some("agentx"), None, Route::DagAgentic),
        (true, Some("agentx"), Some("graph"), Route::RefusedOnGraph),
        (true, Some("agentperf-v2"), None, Route::DagAgentic),
        // A recognised profiling phase without the stamp (only reachable with
        // `unsafe_override`, which bypasses the timing lock) carries no
        // agentic timing, so the run resolves to the graph engine, as config
        // validation resolves it.
        (false, Some("agentperf-v2"), None, Route::GraphLoop),
        (false, Some("agentx"), None, Route::Graph),
        (
            true,
            Some("agentperf-v2"),
            Some("trajectory"),
            Route::DagAgentic,
        ),
        (false, Some("agentperf-v2"), Some("graph"), Route::GraphLoop),
        (true, Some("agentperf-v2"), Some("graph"), Route::GraphLoop),
    ] {
        assert_eq!(
            route(&run(authored, scenario), &workload(engine)),
            expected,
            "authored agentic {authored}, scenario {scenario:?}, engine {engine:?}"
        );
    }
    // An unrecognised kindless phase (the case-variant `Profiling`) executes
    // as profiling but is neither stamped nor lock-checked. Alone it is
    // refused for want of a recognised profiling phase; beside a
    // stamped one it would run without the scenario's timing_mode or
    // profiling locks, so the scenario-lock validator refuses it, on every
    // engine. These shapes are refused before the replay engine is read, so
    // one engine row suffices. Without a scenario nothing is stamped and
    // nothing changes.
    for scenario in ["agentperf-v2", "agentx"] {
        let engine: Option<&str> = None;
        for (phases, expected) in [
            (
                vec![phase("Profiling", None, false)],
                Route::RefusedNoProfilingPhase,
            ),
            (
                vec![
                    phase("main", Some("profiling"), true),
                    phase("Profiling", None, false),
                ],
                Route::RefusedByScenarioLock,
            ),
        ] {
            assert_eq!(
                route(&run_with(phases, Some(scenario)), &workload(engine)),
                expected,
                "scenario {scenario:?}, engine {engine:?}"
            );
        }
    }
    // An explicit kind makes the case-variant name a stamped profiling phase.
    assert_eq!(
        route(
            &run_with(
                vec![phase("Profiling", Some("profiling"), true)],
                Some("agentperf-v2")
            ),
            &workload(None)
        ),
        Route::DagAgentic
    );
    assert_eq!(
        route(
            &run_with(
                vec![
                    phase("main", Some("profiling"), false),
                    phase("Profiling", None, false)
                ],
                None
            ),
            &workload(None)
        ),
        Route::Graph
    );
    // A loop scenario on the graph engine runs only over dag_jsonl.
    let mut weka = workload(Some("graph"));
    weka.dataset = serde_json::value::to_raw_value(&serde_json::json!(
        {"type": "file", "format": "weka_trace", "path": "unused.json"}
    ))
    .unwrap();
    let error = validate_graph_engine_route(&run(false, Some("agentperf-v2")), &weka)
        .unwrap_err()
        .to_string();
    assert!(error.contains("on its loop"), "{error}");
}

/// The graph loop plan exists only in the process that lowers the authored
/// source, so every route that prepares a graph run without that lowering —
/// the cache-archive create and restore and a published corpus restore —
/// refuses the loop rather than replay an ordinary graph run under the loop
/// scenario's label. Hosted (embed) preparation lowers the authored source
/// itself, on both engines, so it admits the loop.
#[test]
fn graph_loop_refuses_every_route_that_drops_its_loop_plan() {
    let workload = |engine: &str| -> GraphWorkloadConfigV2 {
        let mut workload: GraphWorkloadConfigV2 = serde_json::from_value(serde_json::json!({
            "worker_count": 1,
            "dataset": {"type": "file", "format": "dag_jsonl", "path": "/not/opened.jsonl"},
            "tokenizer": {"name": "builtin"},
            "phases": [],
        }))
        .expect("workload descriptor decodes");
        workload.replay_engine = Some(engine.to_owned());
        workload
    };
    let mut run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
    run.cfg.phases = Some(vec![
        serde_json::from_value(serde_json::json!({
            "name": "profiling", "kind": "profiling", "exclude_from_results": false,
            "seamless": false, "type": "concurrency", "concurrency": 2, "duration": 60.0,
            // Planning stamps the scenario's agentic_replay lock.
            "timing_mode": "agentic_replay"
        }))
        .unwrap(),
    ]);
    run.cfg.scenario = Some("agentperf-v2".to_owned());
    let graph = workload("graph");
    assert!(graph_loop_requested(&run, &graph).unwrap().is_some());
    let context = crate::runtime::graph_cycle_fixtures::context();
    let tokenizers = NativeOnlineTokenizerSourceResolver::default();
    let assert_refused = |error: anyhow::Error, route: &str| {
        let message = format!("{error:#}");
        assert!(
            message.contains("scenario \"agentperf-v2\" on --replay-engine graph does not support")
                && message.contains(route),
            "{route}: {message}"
        );
    };

    // Restore: the archive (or published corpus) holds only the bundle.
    let restored_plan = aiperf_workloads::plan::GraphDatasetPlan {
        input: Arc::new(aiperf_core::model::graph::input::GraphInputBundle {
            programs: Vec::new(),
            segments: Arc::new(
                aiperf_core::segment_store::LayeredSegmentBuilder::new()
                    .freeze()
                    .unwrap(),
            ),
            metadata: aiperf_core::model::graph::input::GraphInputMetadata {
                format: "dag_jsonl".into(),
                root_count: 0,
                node_count: 0,
                warning_facts: Vec::new(),
            },
            concurrent_windows: None,
        }),
        remote_provenance: None,
        random_seed: Some(1),
        default_output_tokens: 1,
        bind_default_output_tokens: false,
        allow_dataset_wrap: false,
        t_star_window: Default::default(),
        cache_bust_target: aiperf_workloads::input::graph_input::CacheBustTarget::FirstTurnPrefix,
        cache_bust_media_uuids: false,
        system_prompt: None,
        ignore_trace_delays: false,
        system_idle_gap_cap_seconds: None,
        trace_idle_gap_cap_seconds: None,
        replay_resume: false,
        playback_output: None,
        plan_fidelity_gate: false,
        catalog: None,
        lazy_recipe: None,
        loop_plan: None,
    };
    assert!(restored_plan.remote_provenance.is_none());
    let restored = NativeDatasetPlan::Graph(Box::new(restored_plan));
    let Err(error) =
        bind_restored_graph_dataset::<NativeStaticAccuracyPlan, NativeWorkloadPlanExtension>(
            &run,
            context.lowering_context(),
            &graph,
            TokenizerSpec::default(),
            restored,
        )
    else {
        panic!("a restored graph loop run is refused");
    };
    assert_refused(error, "a restored prepared-input cache or published corpus");

    // Create: `aiperf cache create` never writes an archive for the loop.
    let factory = GraphWorkloadFactoryV2 {
        tokenizers: Arc::new(NativeOnlineTokenizerSourceResolver::default()),
    };
    let error = factory
        .materialize_prepared_input(&run, &context, Box::new(workload("graph")))
        .expect_err("caching a graph loop run is refused");
    assert_refused(error, "aiperf cache create");

    // Hosted (embed) preparation lowers the authored source on both engines
    // and carries the loop: neither entry refuses the loop scenario, so each
    // gets as far as loading its source and fails there (the fixture context
    // injects a cyclic graph source; the trajectory route opens the missing
    // file). The embed crate's tests run the loop.
    let assert_admitted = |error: anyhow::Error, route: &str, source_failure: &str| {
        let message = format!("{error:#}");
        assert!(
            !message.contains("does not support") && !message.contains("does not run"),
            "{route}: {message}"
        );
        assert!(
            message.contains(source_failure),
            "{route} must fail only on loading its source: {message}"
        );
    };
    assert_admitted(
        aiperf_workloads::lowering::graph::lower_hosted_graph(
            &run,
            context.lowering_context(),
            &graph,
            &tokenizers,
        )
        .err()
        .expect("the source does not lower"),
        "hosted graph preparation",
        "graph-cycle",
    );
    let trajectory = workload("trajectory");
    assert!(dag_agentic::wants_dag_agentic(&run, &trajectory).unwrap());
    assert_admitted(
        lower_hosted_trajectory(&run, context.lowering_context(), &trajectory, &tokenizers)
            .err()
            .expect("the source does not lower"),
        "hosted trajectory preparation",
        "opened.jsonl",
    );
    // The hosted graph entry still never lowers the trajectory engine's route.
    let message = format!(
        "{:#}",
        aiperf_workloads::lowering::graph::lower_hosted_graph(
            &run,
            context.lowering_context(),
            &trajectory,
            &tokenizers,
        )
        .err()
        .expect("hosted graph lowering refuses dag_jsonl agentic replay")
    );
    assert!(
        message.contains("hosted graph preparation does not run"),
        "{message}"
    );

    // A graph run without a loop scenario is not refused.
    run.cfg.scenario = None;
    refuse_graph_loop_route(&run, &graph, "any route").unwrap();
}

#[cfg(feature = "remote-datasets")]
#[test]
fn dag_agentic_forwards_remote_provenance_into_prepared_input() {
    const DAG: &[u8] = br#"{"session_id":"chain","context_mode":"message_array_with_responses","turns":[{"model":"gpt-4","messages":[{"role":"user","content":"remote hop"}],"max_tokens":4,"timestamp":0}]}
"#;
    let cache = tempfile::tempdir().unwrap();
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::dag_agentic_forwards_remote_provenance_into_prepared_input"
        ),
        &[
            ("AIPERF_DATASET_REMOTE_CACHE_DIR", cache.path().to_str()),
            ("AIPERF_DATASET_REMOTE_OFFLINE", None),
            ("HF_HUB_OFFLINE", None),
            ("TRANSFORMERS_OFFLINE", None),
        ],
    ) {
        return;
    }

    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/small.dag.jsonl", listener.local_addr().unwrap());
    let origin = std::thread::spawn(move || {
        for _ in 0..3 {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = [0_u8; 2048];
            let read = std::io::Read::read(&mut stream, &mut request).unwrap();
            let request = String::from_utf8_lossy(&request[..read]);
            let sidecar = request.contains(".aiperf.json");
            let head = request.starts_with("HEAD ");
            let (status, body) = if sidecar {
                ("404 Not Found", &b"not found"[..])
            } else {
                ("200 OK", DAG)
            };
            let response = format!(
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nETag: \"v1\"\r\nConnection: close\r\n\r\n",
                body.len()
            );
            std::io::Write::write_all(&mut stream, response.as_bytes()).unwrap();
            if !head {
                std::io::Write::write_all(&mut stream, body).unwrap();
            }
        }
    });

    let mut run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
    let phase = serde_json::json!({
        "name": "profiling", "kind": "profiling", "exclude_from_results": false,
        "seamless": false, "type": "concurrency", "concurrency": 1, "requests": 1,
        "timing_mode": "agentic_replay"
    });
    run.cfg.trajectory_start_min_ratio = Some(0.0);
    run.cfg.trajectory_start_max_ratio = Some(0.0);
    run.cfg.phases = Some(vec![serde_json::from_value(phase.clone()).unwrap()]);
    run.cfg.replay_engine = Some("trajectory".to_owned());
    let mut workload: GraphWorkloadConfigV2 = serde_json::from_value(serde_json::json!({
        "worker_count": 1,
        "dataset": {"type": "file", "format": "dag_jsonl", "path": url.clone()},
        "tokenizer": {"name": "builtin"},
        "phases": [{
            "type": "concurrency", "name": "profiling", "kind": "profiling",
            "exclude_from_results": false, "concurrency": 1, "requests": 1
        }],
    }))
    .unwrap();
    workload.replay_engine = Some("trajectory".to_owned());
    let context = crate::runtime::graph_cycle_fixtures::context();
    let tokenizers = NativeOnlineTokenizerSourceResolver::default();
    let plan = dag_agentic::lower_dag_agentic::<
        NativeStaticAccuracyPlan,
        NativeWorkloadPlanExtension,
    >(&run, context.lowering_context(), &workload, &tokenizers);
    if plan.as_ref().is_ok_and(|plan| {
        matches!(
            &plan.0.dataset,
            NativeDatasetPlan::PreparedLinear(input) if input.remote_provenance.is_some()
        )
    }) {
        origin
            .join()
            .expect("origin served HEAD, sidecar, and data GET");
    }
    let plan = plan.expect("remote dag_jsonl agentic preparation succeeds");
    let NativeDatasetPlan::PreparedLinear(input) = plan.0.dataset else {
        panic!("dag_jsonl agentic replay lowers to a prepared linear dataset");
    };
    let provenance = input
        .remote_provenance
        .expect("remote provenance is retained");
    assert_eq!(provenance["ref"], serde_json::json!(url));
    assert_eq!(
        provenance["resolved_version"],
        serde_json::json!("etag:\"v1\"")
    );
    assert_eq!(provenance["format"], serde_json::json!("dag_jsonl"));
    assert_eq!(provenance["source_type"], serde_json::json!("remote_file"));
    assert_eq!(
        provenance["files"][0]["sha256"],
        serde_json::json!(format!("{:x}", <sha2::Sha256 as sha2::Digest>::digest(DAG)))
    );
}

fn graph_warmup_config(
    format: &str,
    mut phases: Value,
) -> aiperf_core::config::model::BenchmarkConfig {
    for phase in phases.as_array_mut().unwrap() {
        phase
            .as_object_mut()
            .unwrap()
            .entry("seamless")
            .or_insert(Value::Bool(false));
    }
    serde_json::from_value(serde_json::json!({
        "datasets": [{"type":"file", "path":"/not/opened", "format":format,
            "sampling":"sequential", "options":{}}],
        "replay_engine":"graph",
        "phases":phases,
    }))
    .unwrap()
}

#[test]
fn weka_graph_synthesizes_unbound_warmup_and_keeps_profiling_intact() {
    let mut workload = graph_warmup_config(
        "weka_trace",
        serde_json::json!([{
            "name":"profiling", "type":"concurrency", "concurrency":4,
            "exclude_from_results":false, "requests":25, "duration":30.0,
            "seamless":true, "warmup_requests_per_lane":10,
            "agentic_warmup_grace_period":1800.0, "failed_request_threshold":0.5,
        }]),
    );
    let phases = aiperf_core::config::model::phase::resolve_weka_graph_phases(&workload)
        .unwrap()
        .into_owned();
    assert_eq!(phases.len(), 2);
    let warmup = &phases[0].common;
    assert_eq!(
        warmup.kind,
        Some(aiperf_core::config::model::phase::PhaseRole::Warmup)
    );
    assert_eq!(warmup.name, "warmup");
    assert!(warmup.exclude_from_results);
    assert!(matches!(
        &phases[0].kind,
        aiperf_core::config::model::phase::PhaseKind::Concurrency { concurrency: 4 }
    ));
    assert_eq!(warmup.warmup_requests_per_lane, Some(10));
    assert_eq!(warmup.grace_period, Some(1800.0));
    assert!(warmup.requests.is_none() && warmup.sessions.is_none() && warmup.duration.is_none());
    assert!(warmup.agentic_warmup_grace_period.is_none());
    assert!(warmup.failed_request_threshold.is_none());
    assert!(!warmup.seamless);
    assert!(aiperf_workloads::graph::phase::is_graph_warmup_directive(
        warmup
    ));
    let profiling = &phases[1].common;
    assert_eq!(profiling.requests, Some(25));
    assert_eq!(profiling.duration, Some(30.0));
    assert_eq!(profiling.agentic_warmup_grace_period, Some(1800.0));
    assert!(profiling.seamless);
    workload.phases = Some(phases);
    assert!(matches!(
        aiperf_core::config::model::phase::resolve_weka_graph_phases(&workload).unwrap(),
        std::borrow::Cow::Borrowed(_)
    ));
}

#[test]
fn weka_graph_preserves_every_authored_semantic_warmup() {
    for warmup in [
        serde_json::json!({"name":"preflight", "kind":"warmup", "exclude_from_results":false}),
        serde_json::json!({"name":"warmup", "exclude_from_results":false}),
        serde_json::json!({"name":"custom", "exclude_from_results":true}),
    ] {
        let mut authored = warmup;
        authored["type"] = serde_json::json!("concurrency");
        authored["concurrency"] = serde_json::json!(2);
        authored["requests"] = serde_json::json!(7);
        let workload = graph_warmup_config(
            "weka_trace",
            serde_json::json!([
                authored,
                {"name":"profiling", "type":"concurrency", "concurrency":1,
                    "exclude_from_results":false, "warmup_requests_per_lane":10}
            ]),
        );
        let phases =
            aiperf_core::config::model::phase::resolve_weka_graph_phases(&workload).unwrap();
        assert!(matches!(&phases, std::borrow::Cow::Borrowed(_)));
        assert_eq!(phases.len(), 2);
        assert_eq!(phases[0].common.requests, Some(7));
        assert_eq!(
            serde_json::to_value(phases.as_ref()).unwrap(),
            serde_json::to_value(workload.phases.as_ref().unwrap()).unwrap()
        );
    }
}

#[test]
fn weka_graph_warmup_does_not_trigger_on_grace_or_unrelated_formats() {
    for format in aiperf_core::config::model::workload_kind::builtin_graph_formats() {
        let workload = graph_warmup_config(
            format,
            serde_json::json!([{
                "name":"profiling", "type":"concurrency", "concurrency":1,
                "exclude_from_results":false, "warmup_requests_per_lane":10,
            }]),
        );
        let phases =
            aiperf_core::config::model::phase::resolve_weka_graph_phases(&workload).unwrap();
        assert_eq!(phases.len(), if *format == "weka_trace" { 2 } else { 1 });
    }
    let workload = graph_warmup_config(
        "weka_trace",
        serde_json::json!([{
            "name":"profiling", "type":"concurrency", "concurrency":1,
            "exclude_from_results":false, "agentic_warmup_grace_period":1800.0,
            "warmup_requests_per_lane":null, "agentic_cache_warmup_duration":null,
        }]),
    );
    assert!(matches!(
        aiperf_core::config::model::phase::resolve_weka_graph_phases(&workload).unwrap(),
        std::borrow::Cow::Borrowed(_)
    ));
}

#[test]
fn graph_http_binding_retains_http_only_client_policy() {
    let client = aiperf_core::transport_http_wire::config::ClientConfig {
        request_timeout_ns: Some(17),
        max_response_body_bytes: Some(31),
        http_version: aiperf_core::transport_http_wire::models::HttpVersion::Http2PriorKnowledge,
        keepalive_ns: Some(41),
        max_connections_per_origin: 3,
        use_dns_cache: false,
        dns_cache_ttl_ns: Some(43),
        collect_trace_chunks: true,
        uds_path: Some("/tmp/aiperf.sock".into()),
        ..Default::default()
    };
    let policy = crate::request::turn_execution::ExecutionTransportPolicy {
        total_timeout_ns: Some(19),
        ..Default::default()
    };

    let config = graph_http_sink_config(&policy, client, None);

    assert_eq!(config.client.request_timeout_ns, Some(17));
    assert_eq!(config.client.max_response_body_bytes, Some(31));
    assert_eq!(
        config.client.http_version,
        aiperf_core::transport_http_wire::models::HttpVersion::Http2PriorKnowledge
    );
    assert_eq!(config.client.keepalive_ns, Some(41));
    assert_eq!(config.client.max_connections_per_origin, 3);
    assert!(!config.client.use_dns_cache);
    assert_eq!(config.client.dns_cache_ttl_ns, Some(43));
    assert!(config.client.collect_trace_chunks);
    assert_eq!(config.client.uds_path.as_deref(), Some("/tmp/aiperf.sock"));
    assert_eq!(config.client.total_timeout_ns, Some(19));
}

/// Minimal preparation context for plan-assembly assertions.
///
/// `build_common_plan` reads the authored-seed provenance from the context, so
/// every direct caller needs one; these fixtures never normalize a run seed, so
/// the default `Unnormalized` provenance is what they exercise.
fn plan_assembly_context() -> RunContext {
    plan_assembly_context_with_inputs(Arc::new(
        aiperf_workloads::input::dataset_input::BuiltinRunnerDatasetInputAdapterResolver::new(),
    ))
}

fn plan_assembly_context_with_inputs(
    dataset_inputs: Arc<dyn aiperf_workloads::input::dataset_input::DatasetInputAdapterResolver>,
) -> RunContext {
    plan_assembly_context_with_resolvers(
        dataset_inputs,
        Arc::new(aiperf_workloads::input::graph_input::graph_cycle_test_support::CyclicResolver),
    )
}

fn plan_assembly_context_with_resolvers(
    dataset_inputs: Arc<dyn aiperf_workloads::input::dataset_input::DatasetInputAdapterResolver>,
    graph_inputs: Arc<dyn aiperf_workloads::input::graph_input::GraphInputAdapterResolver>,
) -> RunContext {
    use aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2;
    use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
    use aiperf_core::registry::registry_id::RegistryId;
    use aiperf_core::transport_http_wire::config::ClientConfig;

    RunContext::new(
        format!("blake3:{}", "a".repeat(64)),
        Arc::new(crate::runtime::extensions::AIPerfRegistry::builtin().expect("builtin registry")),
        crate::runtime::execution_factories::native_execution_factories(),
        graph_inputs,
        dataset_inputs,
        Arc::new(aiperf_core::protocol::sidecar_input::PreparedSidecarInputs::default()),
        vec![ValidatedEndpointProfileV2 {
            profile_id: "default".into(),
            endpoint_id: RegistryId::new("chat").expect("chat endpoint"),
            config: aiperf_core::endpoints::RawEndpointConfig::default(),
            connection_reuse: ConnectionReuseStrategy::default(),
            client: ClientConfig::default(),
            session_header: None,
        }],
    )
    .expect("plan assembly context")
}

/// [`plan_assembly_context`] with the stock graph-input adapters, for
/// lowering a real recorded source.
fn request_replay_context() -> RunContext {
    use aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2;
    use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
    use aiperf_core::registry::registry_id::RegistryId;
    use aiperf_core::transport_http_wire::config::ClientConfig;

    RunContext::new(
        format!("blake3:{}", "a".repeat(64)),
        Arc::new(crate::runtime::extensions::AIPerfRegistry::builtin().expect("builtin registry")),
        crate::runtime::execution_factories::native_execution_factories(),
        Arc::new(
            aiperf_workloads::input::graph_input::BuiltinRunnerGraphInputAdapterResolver::new(),
        ),
        Arc::new(
            aiperf_workloads::input::dataset_input::BuiltinRunnerDatasetInputAdapterResolver::new(),
        ),
        Arc::new(aiperf_core::protocol::sidecar_input::PreparedSidecarInputs::default()),
        vec![ValidatedEndpointProfileV2 {
            profile_id: "default".into(),
            endpoint_id: RegistryId::new("chat").expect("chat endpoint"),
            config: aiperf_core::endpoints::RawEndpointConfig::default(),
            connection_reuse: ConnectionReuseStrategy::default(),
            client: ClientConfig::default(),
            session_header: None,
        }],
    )
    .expect("request replay context")
}

/// One Hermès trace file with `call_count` recorded calls.
fn hermes_trace(task_id: &str, call_count: usize) -> serde_json::Value {
    let turns = (0..call_count)
        .map(|index| {
            serde_json::json!({
                "prompt_tokens": 3,
                "uncached_prompt_tokens": 3,
                "completion_tokens": 4,
                "input_messages": [{"role": "user", "content": format!("request-{index}")}],
                "output_message": {"role": "assistant", "content": format!("recorded-{index}")},
                "prefill_s": 0.125,
                "decode_s": 0.25
            })
        })
        .collect::<Vec<_>>();
    serde_json::json!({
        "config": "sanitized-config",
        "model": "sanitized-model",
        "hardware": "sanitized-hardware",
        "engine": "sanitized-engine",
        "harness": "sanitized-harness",
        "task_id": task_id,
        "trial": 1,
        "tools": [],
        "turns": turns,
        "totals": {
            "prompt_tokens_peak": 3,
            "uncached_prompt_tokens": 3 * call_count,
            "completion_tokens": 4 * call_count,
            "prefill_s": 0.125 * call_count as f64,
            "decode_s": 0.25 * call_count as f64,
            "total_s": 0.375 * call_count as f64
        }
    })
}

/// Lower a request-only Hermès directory under `phases` and policy overrides.
fn lower_request_replay(
    traces: &[(&str, usize)],
    phases: serde_json::Value,
    failure_policy: Option<&str>,
) -> anyhow::Result<NativeWorkloadPlan> {
    let temporary = tempfile::tempdir().expect("request-replay fixture directory");
    let directory = write_request_replay_traces(temporary.path(), traces);
    let workload = request_replay_workload(&directory, phases, failure_policy);
    lower_graph(
        &aiperf_workloads::input::graph_input::graph_cycle_test_support::run(),
        request_replay_context().lowering_context(),
        &workload,
        &NativeOnlineTokenizerSourceResolver::default(),
    )
}

fn write_request_replay_traces(root: &Path, traces: &[(&str, usize)]) -> PathBuf {
    let directory = root.join("traces");
    std::fs::create_dir(&directory).expect("trace directory");
    for (task_id, call_count) in traces {
        std::fs::write(
            directory.join(format!("{task_id}.json")),
            serde_json::to_vec(&hermes_trace(task_id, *call_count)).unwrap(),
        )
        .expect("request-replay fixture writes");
    }
    directory
}

fn request_replay_workload(
    directory: &Path,
    phases: serde_json::Value,
    failure_policy: Option<&str>,
) -> GraphWorkloadConfigV2 {
    let mut workload = serde_json::json!({
        "worker_count": 1,
        "dataset": {
            "type": "file",
            "format": "agent_recording",
            "path": directory,
            "sampling": "sequential",
            "options": {},
            "graph": {"execute_tools": false, "emit_warmup": false, "resume": false, "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0,
                "source_format": "hermes"
            }
        },
        "tokenizer": {"name": "builtin"},
        "phases": phases,
    });
    if let Some(policy) = failure_policy {
        workload["failure_policy"] = serde_json::json!(policy);
    }
    serde_json::from_value(workload).expect("request-replay workload decodes")
}

fn request_replay_exclusions(plan: &NativeWorkloadPlan) -> Vec<Option<String>> {
    let NativeDatasetPlan::Graph(graph) = &plan.dataset else {
        panic!("request-only replay lowers to a graph plan");
    };
    graph
        .input
        .programs
        .iter()
        .map(|program| {
            let Some(aiperf_core::model::graph::model::ExecutableGraphNode::Llm(node)) =
                program.profiling.graph.nodes.get("llm_0")
            else {
                panic!("request-only trace lacks its model call");
            };
            node.metadata
                .get(aiperf_core::model::graph::input::REQUEST_REPLAY_EXCLUSION_METADATA)
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned)
        })
        .collect()
}

#[test]
fn request_only_full_pass_retains_export_and_distributed_resolution() {
    let phases = serde_json::json!([{
        "type": "concurrency", "name": "profiling", "exclude_from_results": false,
        "concurrency": 1, "sessions": "all",
    }]);
    let mut plan = lower_request_replay(&[("a", 2), ("b", 1)], phases.clone(), None)
        .expect("request-only full pass lowers");
    let graph = match &plan.dataset {
        NativeDatasetPlan::Graph(graph) => graph,
        _ => panic!("request-only replay must lower to a graph plan"),
    };
    assert_eq!(graph.input.programs.len(), 3);
    assert!(
        plan.phases[0].common().sessions.is_none(),
        "the executed replay phase must not reapply the authored stop per call"
    );

    plan.export.genai_perf.enabled = true;
    plan.export.genai_perf.json = true;
    plan.export.genai_perf.envelope.profile_contract =
        aiperf_core::model::report::profile_contract::ProfileArtifactContract::AgentX1_0_12;
    plan.export.genai_perf.envelope.profile_summary_context = Some(
        aiperf_core::model::report::export_config::ProfileSummaryProjectionContext {
            public_datasets: BTreeMap::new(),
            phase_targets: vec![
                aiperf_core::model::report::export_config::ProfileSummaryPhaseTarget {
                    index: 0,
                    role:
                        aiperf_core::model::report::export_config::ProfileSummaryPhaseRole::Profiling,
                    resolved_sessions: None,
                    policies: BTreeSet::new(),
                },
            ],
            records_jsonl_enabled: false,
            raw_enabled: false,
        },
    );
    plan.export.genai_perf.envelope.input_config = Some(
        aiperf_core::model::report::export_config::ProjectedConfigView::new(
            serde_json::json!({
                "models": {"items": [{"name": "mock-model"}]},
                "endpoint": {"urls": ["http://localhost:8000"], "type": "chat"},
                "datasets": [{
                    "name": "request-replay",
                    "type": "file",
                    "path": "traces",
                    "format": "agent_recording",
                    "sampling": "sequential"
                }],
                "phases": phases
            }),
            Vec::new(),
            aiperf_core::model::report::export_config::PROJECTED_CONFIG_LIMITS,
        )
        .expect("authored request-replay export input"),
    );
    let resolved = crate::runtime::execute::entrypoints::resolved_sessions_for_plan(&plan)
        .expect("request-only full pass resolves from its shaped bundle");
    assert_eq!(resolved, BTreeMap::from([(0, 2)]));
    aiperf_core::model::report::export_config::apply_resolved_sessions(&mut plan.export, &resolved);
    assert_eq!(
        plan.export
            .genai_perf
            .envelope
            .profile_summary_context
            .as_ref()
            .unwrap()
            .phase_targets[0]
            .resolved_sessions,
        Some(2)
    );
    let error = aiperf_results::export::run_export::validate_selected_summary_export(&plan.export)
        .expect_err("AgentX 1.0.12 has no request-replay dataset projection");
    assert!(
        error
            .to_string()
            .contains("selected summary input_config shape is unsupported"),
        "{error:#}"
    );
    plan.export.genai_perf.envelope.profile_contract =
        aiperf_core::model::report::profile_contract::ProfileArtifactContract::Native;
    aiperf_results::export::run_export::validate_selected_summary_export(&plan.export)
        .expect("Native export accepts the resolved request-replay count");

    let run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
    let facts = graph_corpus_facts_from_plan(&run, &plan).expect("distributed replay facts");
    let graph = facts.graph.expect("graph corpus facts");
    assert_eq!(graph.full_pass_root_counts.get(&0), Some(&3));
    assert_eq!(graph.full_pass_export_session_counts.get(&0), Some(&2));
}

/// `--scenario` decodes onto `BenchmarkRun.cfg.scenario` and
/// `build_common_plan` (the terminal `NativeWorkloadPlan` assembly point shared
/// by every online lowering path) threads it verbatim onto
/// `NativeWorkloadPlan.scenario`, so a later fail-closed
/// `minimum_profile_metric_coverage_ratio` check can look the scenario up.
#[test]
fn build_common_plan_threads_scenario_onto_canonical_workload_plan() {
    let run: BenchmarkRun = serde_json::from_value(serde_json::json!({
        "benchmark_id": "scenario-thread-test",
        "artifact_dir": "/tmp/scenario-thread-test",
        "cli_command": null, "label": "scenario-thread-test", "random_seed": null,
        "planned_replay_traces": [], "sweep_id": null, "trial": 0,
        "variation": null, "variables": {},
        "cfg": {
            "models": {"strategy": "round_robin", "items": [{"name": "model"}]},
            "scenario": "inferencex-agentx-mvp",
        },
    }))
    .expect("minimal typed run with scenario decodes");

    let dataset = aiperf_workloads::dataset::Dataset::new(
        Vec::new(),
        Arc::new(
            LayeredSegmentBuilder::new()
                .freeze()
                .expect("seal empty test store"),
        ),
        Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
        "sequential",
        aiperf_workloads::dataset::model::ConversationContextMode::default(),
    )
    .expect("empty dataset constructs");
    let prepared = aiperf_workloads::input::dataset_input::PreparedDatasetInput {
        dataset: Arc::new(dataset),
        resident_endpoint_binding: None,
        detected_input_format: None,
        random_seed: None,
        default_output_tokens: 1,
        skip_inputs_json: false,
        cache_bust_target: None,
        cache_bust_media_uuids: false,
        agentic_cache_bust_target: None,
        agentic_trees: Arc::default(),
        agentic_lanes: Arc::default(),
        warmup_handoff: aiperf_workloads::scheduling::agentic_tree::empty_warmup_handoff_carrier(),
        remote_provenance: None,
        end_conversation_on_truncation: false,
    };

    let plan = build_common_plan::<NativeStaticAccuracyPlan, NativeWorkloadPlanExtension>(
        &run,
        1,
        NativeDatasetPlan::PreparedLinear(prepared),
        TokenizerSpec {
            name: "builtin".into(),
            apply_chat_template: false,
            server_url: None,
            per_model: Default::default(),
            identity: Default::default(),
            per_model_identity: Default::default(),
        },
        &[],
        aiperf_workloads::scheduling::endpoint_plan::CanonicalEndpointPlan::Prepared(Arc::new(
            Vec::new(),
        )),
        CanonicalSidecarPlan::Prepared(Arc::new(
            aiperf_core::protocol::sidecar_input::PreparedSidecarInputs::default(),
        )),
        None,
        plan_assembly_context().lowering_context(),
    )
    .expect("build_common_plan succeeds");

    assert_eq!(plan.scenario, Some("inferencex-agentx-mvp".to_string()));
    assert_eq!(
        plan.kind(),
        aiperf_workloads::plan::CanonicalWorkloadKind::Scheduled
    );
}

/// Live sweeps require the dashboard even when an API port is present.
/// `build_common_plan` is the terminal `NativeWorkloadPlan` assembly point
/// shared by every online lowering path, so this pins both sides of the wiring;
/// the predicate's own unit test cannot catch a bypass at this boundary.
#[test]
fn build_common_plan_live_sweeps_require_the_dashboard_even_with_an_api_port() {
    use aiperf_core::config::model::runtime::UiType;

    for (ui, expected) in [
        (UiType::None, false),
        (UiType::Simple, false),
        (UiType::Dashboard, true),
    ] {
        let run: BenchmarkRun = serde_json::from_value(serde_json::json!({
            "benchmark_id": "live-sweeps-api-port-test",
            "artifact_dir": "/tmp/live-sweeps-api-port-test",
            "cli_command": null, "label": "live-sweeps-api-port-test", "random_seed": null,
            "planned_replay_traces": [], "sweep_id": null, "trial": 0,
            "variation": null, "variables": {},
            "cfg": {
                "models": {"strategy": "round_robin", "items": [{"name": "model"}]},
                "runtime": {
                    "workers": 1, "workers_min": 1, "worker_groups": 1,
                    "ui": ui, "api_port": 8080,
                },
            },
        }))
        .expect("minimal typed run with an API port decodes");

        let dataset = aiperf_workloads::dataset::Dataset::new(
            Vec::new(),
            Arc::new(
                LayeredSegmentBuilder::new()
                    .freeze()
                    .expect("seal empty test store"),
            ),
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            aiperf_workloads::dataset::model::ConversationContextMode::default(),
        )
        .expect("empty dataset constructs");
        let prepared = aiperf_workloads::input::dataset_input::PreparedDatasetInput {
            dataset: Arc::new(dataset),
            resident_endpoint_binding: None,
            detected_input_format: None,
            random_seed: None,
            default_output_tokens: 1,
            skip_inputs_json: false,
            cache_bust_target: None,
            cache_bust_media_uuids: false,
            agentic_cache_bust_target: None,
            agentic_trees: Arc::default(),
            agentic_lanes: Arc::default(),
            warmup_handoff:
                aiperf_workloads::scheduling::agentic_tree::empty_warmup_handoff_carrier(),
            remote_provenance: None,
            end_conversation_on_truncation: false,
        };

        let plan = build_common_plan::<NativeStaticAccuracyPlan, NativeWorkloadPlanExtension>(
            &run,
            1,
            NativeDatasetPlan::PreparedLinear(prepared),
            TokenizerSpec {
                name: "builtin".into(),
                apply_chat_template: false,
                server_url: None,
                per_model: Default::default(),
                identity: Default::default(),
                per_model_identity: Default::default(),
            },
            &[],
            aiperf_workloads::scheduling::endpoint_plan::CanonicalEndpointPlan::Prepared(Arc::new(
                Vec::new(),
            )),
            CanonicalSidecarPlan::Prepared(Arc::new(
                aiperf_core::protocol::sidecar_input::PreparedSidecarInputs::default(),
            )),
            None,
            plan_assembly_context().lowering_context(),
        )
        .expect("build_common_plan succeeds");

        assert_eq!(plan.live_sweeps, expected, "ui={ui:?}");
    }
}

fn canonical_recorded_agent_bundle() -> aiperf_core::model::graph::input::GraphInputBundle {
    let fixture = aiperf_workloads::graph::recorded_agent::CanonicalReplayFixture::load()
        .expect("canonical fixture loads");
    let programs = fixture
        .manifest
        .tasks
        .iter()
        .enumerate()
        .map(|(ordinal, task)| {
            let key = format!("{}:{}", task.identity.adapter, task.identity.task_id);
            let source_digest = fixture
                .digest_index
                .recordings
                .get(&key)
                .expect("canonical digest exists")
                .clone();
            let mut program = GraphTraceProgram::static_graph(GraphTracePlan {
                graph: GraphRecord::default(),
                trace: TraceRecord {
                    id: format!("replay-{ordinal}"),
                    graph_ref: None,
                    initial_state: Default::default(),
                },
                arrival_offset_ns: None,
            });
            program.replay = Some(ReplayTraceMetadata {
                manifest_ordinal: ordinal,
                identity: task.identity.clone(),
                source_digest,
                normalization_target_digest: None,
                target_output_tokens: Vec::new(),
                expected_llm_node_count: 0,
                expected_tool_node_count: 0,
                request_profile_identity: "profile".to_string(),
                comparability_annotations: Default::default(),
            });
            program
        })
        .collect();
    aiperf_core::model::graph::input::GraphInputBundle {
        programs,
        segments: Arc::new(
            LayeredSegmentBuilder::new()
                .freeze()
                .expect("seal empty test store"),
        ),
        metadata: aiperf_core::model::graph::input::GraphInputMetadata {
            format: "agent_recording".to_string(),
            root_count: 8,
            node_count: 0,
            warning_facts: Vec::new(),
        },
        concurrent_windows: None,
    }
}

#[test]
fn burst_phase_starts_collapses_graph_phase_boundaries() {
    let delayed_graph = || {
        serde_json::from_value::<GraphRecord>(serde_json::json!({
            "nodes": {
                "a": {
                    "kind": "llm",
                    "output": "oa",
                    "min_start_delay_us": 9.0
                }
            },
            "edges": [{
                "edge_type": "static",
                "source": "START",
                "target": "a",
                "min_start_delay_us": 7.0
            }]
        }))
        .expect("delayed graph decodes")
    };
    let trace = TraceRecord {
        id: "burst-boundary".to_string(),
        graph_ref: None,
        initial_state: Default::default(),
    };
    let profiling = GraphTracePlan {
        graph: delayed_graph(),
        trace: trace.clone(),
        arrival_offset_ns: Some(11),
    };
    let warmup = GraphTracePlan {
        graph: delayed_graph(),
        trace,
        arrival_offset_ns: Some(13),
    };
    let mut program = GraphTraceProgram::static_graph(profiling);
    program.warmup = Some(warmup);
    let mut bundle = aiperf_core::model::graph::input::GraphInputBundle {
        programs: vec![program],
        segments: Arc::new(
            LayeredSegmentBuilder::new()
                .freeze()
                .expect("seal empty test store"),
        ),
        metadata: aiperf_core::model::graph::input::GraphInputMetadata {
            format: "test".to_string(),
            root_count: 1,
            node_count: 1,
            warning_facts: Vec::new(),
        },
        concurrent_windows: Some(vec![aiperf_core::model::graph::input::ConcurrentWindow {
            window_index: 0,
            segments: Arc::new(
                LayeredSegmentBuilder::new()
                    .freeze()
                    .expect("seal empty test store"),
            ),
            partial_graph: delayed_graph(),
        }]),
    };

    collapse_graph_bundle_phase_start_offsets(&mut bundle);

    let program = &bundle.programs[0];
    for phase in [
        &program.profiling,
        program.warmup.as_ref().expect("warmup remains present"),
    ] {
        assert_eq!(phase.arrival_offset_ns, Some(0));
        assert_eq!(phase.graph.edges[0].min_start_delay_us, Some(0.0));
        assert_eq!(
            phase
                .graph
                .nodes
                .get("a")
                .expect("node remains present")
                .as_llm()
                .expect("node remains LLM")
                .min_start_delay_us,
            Some(0.0)
        );
    }
    let window = &bundle
        .concurrent_windows
        .as_ref()
        .expect("window remains present")[0];
    assert_eq!(window.partial_graph.edges[0].min_start_delay_us, Some(0.0));
}

#[derive(Debug)]
struct CanonicalRecordedAgentResolver;

#[async_trait(?Send)]
impl aiperf_workloads::input::graph_input::GraphInputAdapterResolver
    for CanonicalRecordedAgentResolver
{
    fn validate_identity(&self, _raw: &RawValue) -> Result<()> {
        Ok(())
    }

    async fn load(
        &self,
        _raw: &RawValue,
        _context: &GraphInputContext<'_>,
    ) -> Result<aiperf_workloads::input::graph_input::PreparedRunnerGraphInput> {
        Ok(
            aiperf_workloads::input::graph_input::PreparedRunnerGraphInput {
                bundle: canonical_recorded_agent_bundle(),
                remote_provenance: None,
                random_seed: None,
                default_output_tokens: 1,
                allow_dataset_wrap: false,
                t_star_window: aiperf_workloads::graph::tstar::TStarWindow::default(),
                cache_bust_target:
                    aiperf_workloads::input::graph_input::CacheBustTarget::FirstTurnPrefix,
                cache_bust_media_uuids: false,
                // Corpus task order and recording digests are canonical, so
                // the preceding corpus admission succeeds. The full scenario
                // lock must still consume the adapter-provided manifest digest.
                recorded_agent_manifest_digest: Some("not-the-canonical-manifest".to_string()),
                catalog: None,
                lazy_recipe: None,
                refusal_set: aiperf_core::model::graph::input::GraphRefusalSet::Unchecked,
            },
        )
    }
}

#[derive(Debug)]
struct MismatchedCanonicalRecordedAgentResolver;

#[async_trait(?Send)]
impl aiperf_workloads::input::graph_input::GraphInputAdapterResolver
    for MismatchedCanonicalRecordedAgentResolver
{
    fn validate_identity(&self, _raw: &RawValue) -> Result<()> {
        Ok(())
    }

    async fn load(
        &self,
        _raw: &RawValue,
        _context: &GraphInputContext<'_>,
    ) -> Result<aiperf_workloads::input::graph_input::PreparedRunnerGraphInput> {
        let fixture = aiperf_workloads::graph::recorded_agent::CanonicalReplayFixture::load()
            .expect("canonical fixture loads");
        let mut bundle = canonical_recorded_agent_bundle();
        bundle.programs.swap(0, 1);
        bundle.programs[0]
            .replay
            .as_mut()
            .expect("canonical program carries replay metadata")
            .source_digest = "unsafe-corpus-digest-mismatch".to_owned();
        Ok(
            aiperf_workloads::input::graph_input::PreparedRunnerGraphInput {
                bundle,
                remote_provenance: None,
                random_seed: None,
                default_output_tokens: 1,
                allow_dataset_wrap: false,
                t_star_window: aiperf_workloads::graph::tstar::TStarWindow::default(),
                cache_bust_target:
                    aiperf_workloads::input::graph_input::CacheBustTarget::FirstTurnPrefix,
                cache_bust_media_uuids: false,
                recorded_agent_manifest_digest: Some(fixture.manifest_digest),
                catalog: None,
                lazy_recipe: None,
                refusal_set: aiperf_core::model::graph::input::GraphRefusalSet::Unchecked,
            },
        )
    }
}

#[test]
fn canonical_scenario_applies_full_runtime_locks_after_corpus_admission() {
    let mut run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
    run.cfg.scenario = Some("recorded-agent-default".to_string());
    run.cfg
        .endpoint
        .as_mut()
        .expect("test endpoint")
        .use_server_token_count = true;
    run.cfg.metadata = Some(aiperf_core::config::model::config::Metadata {
        hardware: Some("unknown".to_string()),
        endpoint_placement: "unknown".to_string(),
    });
    let workload: GraphWorkloadConfigV2 = serde_json::from_value(serde_json::json!({
        "worker_count": 2,
        "dataset": {"format": "custom"},
        "tokenizer": {"name": "builtin"},
        "phases": [{"type": "concurrency", "name": "profiling", "concurrency": 1,
            "requests": 8, "seamless": false, "exclude_from_results": false}],
        "recorded_agent_default": true,
    }))
    .expect("canonical graph workload decodes");
    let context = RunContext::new(
        format!("blake3:{}", "a".repeat(64)),
        Arc::new(crate::runtime::extensions::AIPerfRegistry::builtin().expect("builtin registry")),
        crate::runtime::execution_factories::native_execution_factories(),
        Arc::new(CanonicalRecordedAgentResolver),
        Arc::new(
            aiperf_workloads::input::dataset_input::BuiltinRunnerDatasetInputAdapterResolver::new(),
        ),
        Arc::new(aiperf_core::protocol::sidecar_input::PreparedSidecarInputs::default()),
        vec![
            aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2 {
                profile_id: "default".into(),
                endpoint_id: aiperf_core::registry::registry_id::RegistryId::new("chat")
                    .expect("chat endpoint"),
                config: aiperf_core::endpoints::RawEndpointConfig::default(),
                connection_reuse:
                    aiperf_core::model::exchange::measure::ConnectionReuseStrategy::default(),
                client: aiperf_core::transport_http_wire::config::ClientConfig::default(),
                session_header: None,
            },
        ],
    )
    .expect("canonical scenario context");

    let error = match lower_graph(
        &run,
        context.lowering_context(),
        &workload,
        &NativeOnlineTokenizerSourceResolver::default(),
    ) {
        Ok(_) => panic!("canonical scenario must reject a noncanonical worker count"),
        Err(error) => error,
    };

    let message = error.to_string();
    assert!(message.contains("runtime.workers"), "{message}");
    assert!(message.contains("dataset.manifest_digest"), "{message}");
}

#[test]
fn unsafe_canonical_scenario_carries_noncomparable_provenance_facts() {
    let mut run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
    run.cfg.scenario = Some("recorded-agent-default".to_string());
    run.cfg.unsafe_override = true;
    run.cfg
        .endpoint
        .as_mut()
        .expect("test endpoint")
        .use_server_token_count = true;
    run.cfg.metadata = Some(aiperf_core::config::model::config::Metadata {
        hardware: Some("unknown".to_string()),
        endpoint_placement: "unknown".to_string(),
    });
    let workload: GraphWorkloadConfigV2 = serde_json::from_value(serde_json::json!({
        "worker_count": 2,
        "dataset": {"format": "custom"},
        "tokenizer": {"name": "builtin"},
        "phases": [{"type": "concurrency", "name": "profiling", "concurrency": 1,
            "requests": 8, "seamless": false, "exclude_from_results": false}],
        "recorded_agent_default": true,
    }))
    .expect("canonical graph workload decodes");
    let context = RunContext::new(
        format!("blake3:{}", "a".repeat(64)),
        Arc::new(crate::runtime::extensions::AIPerfRegistry::builtin().expect("builtin registry")),
        crate::runtime::execution_factories::native_execution_factories(),
        Arc::new(CanonicalRecordedAgentResolver),
        Arc::new(
            aiperf_workloads::input::dataset_input::BuiltinRunnerDatasetInputAdapterResolver::new(),
        ),
        Arc::new(aiperf_core::protocol::sidecar_input::PreparedSidecarInputs::default()),
        vec![
            aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2 {
                profile_id: "default".into(),
                endpoint_id: aiperf_core::registry::registry_id::RegistryId::new("chat")
                    .expect("chat endpoint"),
                config: aiperf_core::endpoints::RawEndpointConfig::default(),
                connection_reuse:
                    aiperf_core::model::exchange::measure::ConnectionReuseStrategy::default(),
                client: aiperf_core::transport_http_wire::config::ClientConfig::default(),
                session_header: None,
            },
        ],
    )
    .expect("canonical scenario context");

    let plan = lower_graph(
        &run,
        context.lowering_context(),
        &workload,
        &NativeOnlineTokenizerSourceResolver::default(),
    )
    .expect("unsafe override admits the noncanonical corpus");

    let provenance = plan
        .recorded_replay_provenance
        .expect("scenario outcome survives lowering for final provenance");
    assert!(!provenance.submission_valid);
    assert_eq!(
        provenance.debug_overrides,
        vec![
            "unsafe_override",
            "non_comparable",
            "dataset.manifest_digest",
            "runtime.workers",
            "dataset.graph.execute_tools",
            "dataset.graph.pinch_image",
            "dataset.graph.emit_warmup",
        ]
    );
}

#[test]
fn unsafe_canonical_corpus_mismatch_reaches_noncomparable_provenance() {
    let mut run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
    run.cfg.scenario = Some("recorded-agent-default".to_string());
    run.cfg.unsafe_override = true;
    let endpoint = run.cfg.endpoint.as_mut().expect("test endpoint");
    endpoint.streaming = true;
    endpoint.use_server_token_count = true;
    run.cfg.metadata = Some(aiperf_core::config::model::config::Metadata {
        hardware: Some("unknown".to_string()),
        endpoint_placement: "unknown".to_string(),
    });
    let workload: GraphWorkloadConfigV2 = serde_json::from_value(serde_json::json!({
        "worker_count": 1,
        "dataset": {"format": "custom"},
        "tokenizer": {"name": "builtin"},
        "phases": [{"type": "concurrency", "name": "profiling", "concurrency": 1,
            "requests": 8, "seamless": false, "exclude_from_results": false}],
        "recorded_agent_default": true,
    }))
    .expect("canonical graph workload decodes");
    let context = RunContext::new(
        format!("blake3:{}", "a".repeat(64)),
        Arc::new(crate::runtime::extensions::AIPerfRegistry::builtin().expect("builtin registry")),
        crate::runtime::execution_factories::native_execution_factories(),
        Arc::new(MismatchedCanonicalRecordedAgentResolver),
        Arc::new(
            aiperf_workloads::input::dataset_input::BuiltinRunnerDatasetInputAdapterResolver::new(),
        ),
        Arc::new(aiperf_core::protocol::sidecar_input::PreparedSidecarInputs::default()),
        vec![
            aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2 {
                profile_id: "default".into(),
                endpoint_id: aiperf_core::registry::registry_id::RegistryId::new("chat")
                    .expect("chat endpoint"),
                config: aiperf_core::endpoints::RawEndpointConfig::default(),
                connection_reuse:
                    aiperf_core::model::exchange::measure::ConnectionReuseStrategy::default(),
                client: aiperf_core::transport_http_wire::config::ClientConfig::default(),
                session_header: None,
            },
        ],
    )
    .expect("canonical scenario context");

    let plan = lower_graph(
        &run,
        context.lowering_context(),
        &workload,
        &NativeOnlineTokenizerSourceResolver::default(),
    )
    .expect("unsafe override admits corpus order and digest violations");

    let provenance = plan
        .recorded_replay_provenance
        .expect("unsafe corpus outcome reaches final provenance");
    assert!(!provenance.submission_valid);
    assert_eq!(
        provenance.debug_overrides,
        vec![
            "unsafe_override",
            "non_comparable",
            "dataset.recording_digests",
            "dataset.task_order",
            "dataset.graph.execute_tools",
            "dataset.graph.pinch_image",
            "dataset.graph.emit_warmup",
        ]
    );
    assert_eq!(
        provenance
            .recording_digests
            .values()
            .find(|digest| digest.as_str() == "unsafe-corpus-digest-mismatch"),
        Some(&"unsafe-corpus-digest-mismatch".to_owned())
    );
}

#[tokio::test]
async fn conditional_authored_endpoint_is_checked_at_engine_admission() {
    let context = crate::runtime::graph_cycle_fixtures::context();
    for profile in ["default", "undeclared-profile"] {
        let source = format!(
            "graph:\n  state: {{out: {{}}}}\n  nodes:\n    ranked: {{prompt: [x], output: out, endpoint: {profile}}}\n  edges: [{{source: START, target: ranked}}]\ntraces: [{{id: endpoint-trace}}]\n"
        );
        let bundle = aiperf_workloads::graph::conditional::compile_conditional_graph_input(
            aiperf_workloads::dataset::graph_input_config::GraphInputConfig {
                load: aiperf_workloads::dataset::LoadConfig::new(
                    aiperf_workloads::dataset::DatasetSource::Bytes(source.into_bytes().into()),
                ),
                root_limit: None,
            },
            &aiperf_core::tokenizers::TiktokenTokenizer::builtin(),
            0,
        )
        .await
        .expect("the conditional document itself is valid");
        let admitted =
            validate_graph_endpoint_profile_references(&bundle, context.lowering_context());
        if profile == "default" {
            admitted.expect("a declared profile is admitted");
        } else {
            let error = admitted.expect_err("unknown authored selectors must fail before dispatch");
            let message = format!("{error:#}");
            for expected in [
                "endpoint-trace",
                "ranked",
                profile,
                "not defined",
                "default",
            ] {
                assert!(message.contains(expected), "missing {expected}: {message}");
            }
        }
    }
}

#[test]
fn online_graph_assembly_refuses_a_cycle_from_a_custom_resolver() {
    let run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
    let context = crate::runtime::graph_cycle_fixtures::context();
    let workload = crate::runtime::graph_cycle_fixtures::workload();
    let error = match lower_graph(
        &run,
        context.lowering_context(),
        &workload,
        &NativeOnlineTokenizerSourceResolver::default(),
    ) {
        Err(error) => error,
        Ok(_) => panic!("online assembly must reject a cyclic custom resolver bundle"),
    };

    assert_eq!(
        error.root_cause().to_string(),
        aiperf_workloads::input::graph_input::graph_cycle_test_support::CYCLE_ERROR
    );
}

/// Under a worker-local landed source override, `lower_graph` reads every
/// dataset-derived plan field from the preparation source: the canonical run
/// dataset re-encoded through `dataset_for_preparation` with only `path` and
/// `graph.replay_root` replaced. Each field must survive that typed round
/// trip, and the loader must see the landed source rather than the authored
/// one, or the plan silently diverges on the distributed path.
#[test]
fn landed_source_override_preserves_graph_plan_dataset_fields() {
    use aiperf_workloads::input::graph_input::{
        GraphInputAdapterResolver, PreparedRunnerGraphInput,
    };
    use aiperf_workloads::input::prepared_source::PreparedSourceOverrides;

    #[derive(Debug)]
    struct CapturingGraph(Arc<Mutex<Option<String>>>);
    #[async_trait::async_trait(?Send)]
    impl GraphInputAdapterResolver for CapturingGraph {
        fn validate_identity(&self, _raw: &RawValue) -> Result<()> {
            Ok(())
        }
        async fn load(
            &self,
            raw: &RawValue,
            _context: &GraphInputContext<'_>,
        ) -> Result<PreparedRunnerGraphInput> {
            *self.0.lock().expect("capture lock") = Some(raw.get().to_owned());
            Ok(PreparedRunnerGraphInput {
                bundle: aiperf_core::model::graph::input::GraphInputBundle {
                    programs: vec![GraphTraceProgram::static_graph(GraphTracePlan {
                        graph: GraphRecord::default(),
                        trace: TraceRecord {
                            id: "landed".to_string(),
                            graph_ref: None,
                            initial_state: Default::default(),
                        },
                        arrival_offset_ns: None,
                    })],
                    segments: Arc::new(
                        LayeredSegmentBuilder::new()
                            .freeze()
                            .expect("seal empty test store"),
                    ),
                    metadata: aiperf_core::model::graph::input::GraphInputMetadata {
                        format: "agent_recording".to_string(),
                        root_count: 1,
                        node_count: 0,
                        warning_facts: Vec::new(),
                    },
                    concurrent_windows: None,
                },
                remote_provenance: None,
                random_seed: None,
                default_output_tokens: 1,
                allow_dataset_wrap: false,
                t_star_window: aiperf_workloads::graph::tstar::TStarWindow::default(),
                cache_bust_target: aiperf_workloads::input::graph_input::CacheBustTarget::None,
                cache_bust_media_uuids: false,
                recorded_agent_manifest_digest: None,
                catalog: None,
                lazy_recipe: None,
                refusal_set: aiperf_core::model::graph::input::GraphRefusalSet::Unchecked,
            })
        }
    }

    let authored = serde_json::json!({
        "type": "file",
        "format": "agent_recording",
        "path": "/authored/source",
        "sampling": "sequential",
        "system_prompt": "landed system prompt",
        "options": {"plan_fidelity_gate": true},
        "synthesis": {"idle_gap_cap_seconds": 2.5},
        "graph": {
            "source_format": "hermes",
            "execute_tools": false,
            "emit_warmup": false,
            "resume": true,
            "container_stop_timeout_seconds": 5.0,
            "session_close_grace_seconds": 1.0,
            "playback_output": "/landed/playback"
        }
    });
    let mut run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
    run.cfg.datasets = Some(vec![
        serde_json::from_value::<aiperf_core::config::model::dataset::Dataset>(authored.clone())
            .expect("canonical file dataset decodes"),
    ]);
    let workload: GraphWorkloadConfigV2 = serde_json::from_value(serde_json::json!({
        "worker_count": 1,
        "dataset": authored,
        "tokenizer": {"name": "builtin"},
        "phases": [],
    }))
    .expect("graph workload decodes");
    let captured = Arc::new(Mutex::new(None));
    let overrides = PreparedSourceOverrides::landed_file(
        PathBuf::from("/landed/source"),
        Some(PathBuf::from("/landed/root")),
        (),
    )
    .expect("landed override");
    let context = plan_assembly_context_with_resolvers(
        Arc::new(
            aiperf_workloads::input::dataset_input::BuiltinRunnerDatasetInputAdapterResolver::new(),
        ),
        Arc::new(CapturingGraph(captured.clone())),
    )
    .with_source_overrides(overrides);

    let plan = lower_graph(
        &run,
        context.lowering_context(),
        &workload,
        &NativeOnlineTokenizerSourceResolver::default(),
    )
    .expect("graph lowers through the landed override");

    let loaded: serde_json::Value = serde_json::from_str(
        captured
            .lock()
            .expect("capture lock")
            .as_deref()
            .expect("the graph loader ran"),
    )
    .expect("loader input is JSON");
    assert_eq!(loaded["path"], "/landed/source", "{loaded}");
    assert_eq!(loaded["graph"]["replay_root"], "/landed/root", "{loaded}");
    let NativeDatasetPlan::Graph(graph) = &plan.dataset else {
        panic!("graph workload lowers to a graph plan");
    };
    assert_eq!(graph.system_prompt.as_deref(), Some("landed system prompt"));
    assert_eq!(graph.trace_idle_gap_cap_seconds, Some(2.5));
    assert!(graph.replay_resume);
    assert_eq!(
        graph.playback_output.as_deref(),
        Some(Path::new("/landed/playback"))
    );
    assert!(graph.plan_fidelity_gate);
}

/// A graph load that fails during *preparation* must not publish a measured
/// load.
///
/// `preparation_start` is recorded unconditionally before the fallible
/// preparation body, so every failure path leaves at least one span. None of
/// those spans is load evidence: the adapter was never reached. The record must
/// therefore report `timing_collected = false` and `total_ns = 0`, which is
/// the same as any other failure before the adapter is reached.
#[test]
fn a_graph_load_that_fails_during_preparation_reports_no_measured_load() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::a_graph_load_that_fails_during_preparation_reports_no_measured_load"
        ),
        &[
            (PREPARED_CORPUS_PATH_ENV, None),
            (TIMING_ENV, Some("1")),
            (ALLOCATIONS_ENV, None),
        ],
    ) {
        return;
    }
    let directory = tempfile::tempdir().unwrap();
    let mut run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
    run.artifact_dir = directory.path().join("artifacts");
    let context = crate::runtime::graph_cycle_fixtures::context();
    let mut workload = crate::runtime::graph_cycle_fixtures::workload();
    // `AuthoredTokenizerV2` denies unknown fields, so this fails at
    // `tokenizer_prepare`: after `preparation_start` and `endpoint_prepare`
    // are recorded, before `tokenizer_load` and before the adapter.
    workload.tokenizer = serde_json::value::to_raw_value(&serde_json::json!({
        "name": "builtin",
        "not_a_tokenizer_field": true,
    }))
    .expect("tokenizer fixture");
    let lowered = lower_graph(
        &run,
        context.lowering_context(),
        &workload,
        &NativeOnlineTokenizerSourceResolver::default(),
    );
    assert!(
        lowered.is_err(),
        "the refused tokenizer must fail the load at preparation"
    );

    let bytes = std::fs::read(run.artifact_dir.join(DATASET_LOAD_TIMINGS_FILE))
        .expect("a failed graph preparation still publishes a record");
    let record: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(record["load_outcome"], "failed");
    assert_eq!(
        record["timing_collected"], false,
        "preparation spans must not attest a measured load: {record}"
    );
    assert_eq!(record["total_ns"], 0);
    let phases: Vec<&str> = record["spans"]
        .as_array()
        .expect("spans")
        .iter()
        .map(|span| span["phase"].as_str().expect("phase"))
        .collect();
    assert!(
        phases.contains(&"preparation_start"),
        "the failure must still be recorded: {phases:?}"
    );
    assert!(
        !phases.contains(&"graph_load"),
        "the adapter must not have been reached: {phases:?}"
    );
}

/// A graph load whose execution policy cannot be built must not publish a
/// measured load.
///
/// `graph_input_execution_policy` is fallible via `source_paced_concurrency`:
/// two `source_paced` phases authoring different overrides. It is an argument
/// to the adapter call, so Rust evaluates it before the call — which means the
/// policy must be resolved *before* the `graph_load` guard opens. Otherwise the
/// guard drops on the error and records a near-zero `graph_load` for a load the
/// adapter never saw, the misclassification the preparation-span guard prevents.
#[test]
fn a_graph_load_that_fails_building_its_policy_reports_no_measured_load() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::a_graph_load_that_fails_building_its_policy_reports_no_measured_load"
        ),
        &[
            (PREPARED_CORPUS_PATH_ENV, None),
            (TIMING_ENV, Some("1")),
            (ALLOCATIONS_ENV, None),
        ],
    ) {
        return;
    }
    let directory = tempfile::tempdir().unwrap();
    let mut run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
    run.artifact_dir = directory.path().join("artifacts");
    let context = crate::runtime::graph_cycle_fixtures::context();
    let mut workload = crate::runtime::graph_cycle_fixtures::workload();
    // Two `source_paced` phases with different concurrency overrides. The
    // policy builder rejects the pair before the adapter is called; the
    // fixture's dataset and tokenizer prepare successfully, so this failure is
    // reached on the product path rather than at an earlier phase.
    workload.phases = serde_json::from_value(serde_json::json!([
        {
            "type": "source_paced",
            "name": "warmup",
            "kind": "warmup",
            "exclude_from_results": true,
            "concurrency": 2,
        },
        {
            "type": "source_paced",
            "name": "profiling",
            "kind": "profiling",
            "exclude_from_results": false,
            "concurrency": 3,
        },
    ]))
    .expect("source_paced phase fixture");
    let lowered = lower_graph(
        &run,
        context.lowering_context(),
        &workload,
        &NativeOnlineTokenizerSourceResolver::default(),
    );
    let error = match lowered {
        Err(error) => error,
        Ok(_) => panic!("conflicting source_paced concurrency must fail the load"),
    };
    assert!(
        format!("{error:#}").contains("different concurrency overrides"),
        "the failure must come from the policy builder: {error:#}"
    );

    let bytes = std::fs::read(run.artifact_dir.join(DATASET_LOAD_TIMINGS_FILE))
        .expect("a failed graph preparation still publishes a record");
    let record: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(record["load_outcome"], "failed");
    assert_eq!(
        record["timing_collected"], false,
        "a policy failure is preparation, not a measured load: {record}"
    );
    assert_eq!(record["total_ns"], 0);
    let phases: Vec<&str> = record["spans"]
        .as_array()
        .expect("spans")
        .iter()
        .map(|span| span["phase"].as_str().expect("phase"))
        .collect();
    assert!(
        !phases.contains(&"graph_load"),
        "the adapter must not have been reached: {phases:?}"
    );
}

/// Every span `lower_graph` records is either a classified preparation phase
/// or the load itself.
///
/// The dataset-timing test pins the classification of the phases it knows
/// about, but a span newly added to `lower_graph` is not in that hardcoded
/// list, so it would pass unnoticed. This scans `lower_graph`'s own source for
/// its `span("...")` literals, so an unclassified addition fails here.
///
/// It does not cover a span named by a constant (`span(CONST)`), a span
/// recorded inside a function `lower_graph` calls, or a `span(` call split
/// across lines; those still need the classification test or review.
#[test]
fn every_lower_graph_span_is_classified() {
    use aiperf_workloads::dataset::dataset_timing::NON_DATASET_PHASES;

    const SOURCE: &str = include_str!("../../../../workloads/src/lowering.rs");
    let start = SOURCE
        .find("pub fn lower_graph<")
        .expect("lower_graph must exist in the source");
    let body = &SOURCE[start..];
    let end = body
        .find("\npub fn ")
        .expect("a top-level function must follow lower_graph");
    let body = &body[..end];
    let phases: Vec<&str> = body
        .match_indices("span(\"")
        .map(|(index, marker)| {
            let rest = &body[index + marker.len()..];
            let close = rest.find('"').expect("a closing quote");
            &rest[..close]
        })
        .collect();
    assert!(
        !phases.is_empty(),
        "the scan must find lower_graph's spans; the source layout changed"
    );
    for phase in phases {
        assert!(
            NON_DATASET_PHASES.contains(&phase) || phase == "graph_load",
            "{phase} is recorded by lower_graph but is neither a classified \
             preparation phase nor the graph_load span"
        );
    }
}

/// A Hermès request-only source lowers to an ordinary graph plan: one
/// single-call trace per recorded call, reported as a request replay, with
/// its `sessions` budget applied in recorded traces and cleared from the
/// executed phase so the graph runtime does not count per-call traces.
#[test]
fn request_only_source_lowers_to_a_graph_plan_with_trace_sessions() {
    let plan = lower_request_replay(
        &[("a-task", 2), ("b-task", 1)],
        serde_json::json!([{"seamless": false,
            "type": "concurrency",
            "name": "profiling",
            "exclude_from_results": false,
            "concurrency": 1,
            "sessions": 1
        }]),
        None,
    )
    .expect("request-only lowering goes through the graph adapter");
    assert_eq!(
        plan.kind(),
        aiperf_workloads::plan::CanonicalWorkloadKind::Graph
    );
    let NativeDatasetPlan::Graph(graph) = &plan.dataset else {
        panic!("request-only replay lowers to a graph plan");
    };
    assert!(graph.input.is_request_replay());
    // `sessions: 1` keeps every call of the first recorded trace.
    assert_eq!(graph.input.programs.len(), 2);
    for (call_index, program) in graph.input.programs.iter().enumerate() {
        assert!(
            program
                .profiling
                .trace
                .id
                .ends_with(&format!(":{call_index}")),
            "{}",
            program.profiling.trace.id
        );
    }
    assert_eq!(plan.phases[0].common().sessions, None);
    assert_eq!(request_replay_exclusions(&plan), vec![None, None]);
}

/// Under a concurrency ramp the first `concurrency` calls in canonical
/// (admission) order are ramp samples and the next is the boundary sample,
/// across every recorded trace — not only the first trace's calls.
#[test]
fn request_only_ramp_excludes_the_first_admitted_calls_across_traces() {
    let plan = lower_request_replay(
        &[("a-task", 1), ("b-task", 1), ("c-task", 1), ("d-task", 2)],
        serde_json::json!([{
            "type": "concurrency",
            "name": "profiling",
            "exclude_from_results": false,
            "concurrency": 2,
            "concurrency_ramp": {"duration": 2.0, "strategy": "linear"}
        }]),
        None,
    )
    .expect("ramped request-only lowering");
    assert_eq!(
        request_replay_exclusions(&plan),
        vec![
            Some("ramp".to_owned()),
            Some("ramp".to_owned()),
            Some("boundary".to_owned()),
            None,
            None,
        ]
    );
}

/// A request-only replay corpus is not published: the publication request
/// digest does not bind the phase budgets the lowering rewrites, and a worker
/// group binds its own phases. (An `aiperf cache` archive is admitted; see
/// `request_only_replay_cache_archive_round_trips`.)
#[test]
fn request_only_replay_corpus_is_not_published() {
    let plan = lower_request_replay(
        &[("a-task", 2)],
        serde_json::json!([{
            "type": "concurrency", "name": "profiling", "exclude_from_results": false,
            "concurrency": 1, "sessions": 1
        }]),
        None,
    )
    .expect("request-only lowering");
    assert_request_only_fixture(&plan);
    let Err(error) = crate::phase::precache::RuntimePreparedInputSnapshot::from_graph_corpus_plan(
        &plan, [7; 32],
    ) else {
        panic!("request-only replay corpus publication is refused");
    };
    assert!(
        error.to_string().contains("request-only replay corpus"),
        "{error}"
    );
}

fn assert_request_only_fixture(plan: &NativeWorkloadPlan) {
    let NativeDatasetPlan::Graph(graph) = &plan.dataset else {
        panic!("request-only replay lowers to a graph plan");
    };
    assert!(
        graph.input.is_request_replay(),
        "fixture must be a request-only replay or the test is vacuous"
    );
}

/// A request-only replay archive round-trips: capture holds the bundle already
/// shaped by the sessions budget and ramp exclusions, and restore re-applies the
/// executed-phase work lowering does (clearing `sessions`, validating run policy)
/// under the restoring run's phases, which the archive's materialization digest
/// binds to the capturing run's.
#[test]
fn request_only_replay_cache_archive_round_trips() {
    let phases = serde_json::json!([{
        "type": "concurrency", "name": "profiling", "exclude_from_results": false,
        "concurrency": 1, "sessions": 2,
        "concurrency_ramp": {"duration": 2.0, "strategy": "linear"}
    }]);
    let temporary = tempfile::tempdir().expect("request-replay fixture directory");
    let directory = write_request_replay_traces(
        temporary.path(),
        &[("a-task", 1), ("b-task", 2), ("c-task", 1)],
    );
    let captured_workload = request_replay_workload(&directory, phases.clone(), None);
    let run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
    let context = request_replay_context();
    let tokenizers = NativeOnlineTokenizerSourceResolver::default();
    let lowered = lower_graph(
        &run,
        context.lowering_context(),
        &captured_workload,
        &tokenizers,
    )
    .expect("request-only lowering");
    assert_request_only_fixture(&lowered);
    assert_eq!(lowered.phases[0].common().sessions, None);
    let NativeDatasetPlan::Graph(lowered_graph) = &lowered.dataset else {
        panic!("request-only replay lowers to a graph plan");
    };
    // The two-session budget kept a-task and b-task (three calls); c-task is gone.
    assert_eq!(lowered_graph.input.programs.len(), 3);

    let snapshot = crate::phase::precache::RuntimePreparedInputSnapshot::from_plan(&lowered)
        .expect("request-only archive capture is admitted");
    let decoded = crate::phase::precache::RuntimePreparedInputSnapshot::decode(
        &snapshot.encode().expect("encode"),
    )
    .expect("decode");
    let restore = |workload: &GraphWorkloadConfigV2| {
        let factory: Arc<dyn StaticAccuracyEvaluatorFactory> = Arc::new(NeverEvaluatorFactory);
        let dataset = decoded.restore(factory).expect("restore dataset");
        bind_restored_graph_dataset::<NativeStaticAccuracyPlan, NativeWorkloadPlanExtension>(
            &run,
            context.lowering_context(),
            workload,
            lowered.tokenizer.clone(),
            dataset,
        )
    };

    // The restoring run authors the same phases (the provenance digest requires
    // it), so the authored phase still carries `sessions` before the binder.
    let restoring_workload = request_replay_workload(&directory, phases.clone(), None);
    assert_eq!(
        restoring_workload.phases[0].common().sessions,
        Some(aiperf_core::config::model::phase::PhaseSessions::Count(2))
    );
    let restored = restore(&restoring_workload).expect("request-only archive restores");
    assert_eq!(restored.tokenizer.name, lowered.tokenizer.name);
    assert_eq!(restored.tokenizer.identity, lowered.tokenizer.identity);
    assert_eq!(
        restored.tokenizer.per_model_identity,
        lowered.tokenizer.per_model_identity
    );
    assert_eq!(restored.phases[0].common().sessions, None);
    assert_eq!(
        request_replay_exclusions(&restored),
        request_replay_exclusions(&lowered)
    );
    assert_eq!(
        request_replay_exclusions(&restored),
        vec![Some("ramp".to_owned()), Some("boundary".to_owned()), None]
    );
    let NativeDatasetPlan::Graph(restored_graph) = &restored.dataset else {
        panic!("restored request-only replay is a graph plan");
    };
    assert!(restored_graph.input.is_request_replay());
    assert_eq!(restored_graph.input.programs.len(), 3);

    // Restore re-runs the three run-policy checks, so a tampered or stale
    // policy cannot restore under a plan lowering would have refused.
    let Err(error) = restore(&request_replay_workload(
        &directory,
        phases.clone(),
        Some("continue"),
    )) else {
        panic!("continue-on-failure is refused at restore");
    };
    assert!(
        format!("{error:#}").contains("failure_policy=continue"),
        "{error:#}"
    );
    let two_phases = serde_json::json!([
        {"type": "concurrency", "name": "profiling", "exclude_from_results": false, "concurrency": 1, "requests": 1},
        {"type": "concurrency", "name": "profiling-2", "exclude_from_results": false, "concurrency": 1, "requests": 1}
    ]);
    let Err(error) = restore(&request_replay_workload(&directory, two_phases, None)) else {
        panic!("two phases are refused at restore");
    };
    assert!(
        format!("{error:#}").contains("exactly one profiling phase"),
        "{error:#}"
    );
    let warmup_only = serde_json::json!([
        {"type": "concurrency", "name": "warmup", "kind": "warmup", "exclude_from_results": true, "concurrency": 1, "requests": 1}
    ]);
    let Err(error) = restore(&request_replay_workload(&directory, warmup_only, None)) else {
        panic!("a warmup-only phase is refused at restore");
    };
    assert!(
        format!("{error:#}").contains("requires a profiling phase"),
        "{error:#}"
    );
}

/// A request-only replay fails fast in one profiling phase; it refuses a
/// continue-on-failure policy, an empty phase program and a warmup phase.
#[test]
fn request_only_replay_refuses_policies_it_cannot_honor() {
    let profiling = serde_json::json!([{
        "type": "concurrency", "name": "profiling", "exclude_from_results": false,
        "concurrency": 1, "requests": 1
    }]);
    let Err(error) = lower_request_replay(&[("a-task", 1)], profiling, Some("continue")) else {
        panic!("continue-on-failure is refused");
    };
    assert!(
        format!("{error:#}").contains("failure_policy=continue"),
        "{error:#}"
    );
    for phases in [
        serde_json::json!([]),
        serde_json::json!([
            {"type": "concurrency", "name": "warmup", "kind": "warmup", "exclude_from_results": true, "concurrency": 1, "requests": 1},
            {"type": "concurrency", "name": "profiling", "kind": "profiling", "exclude_from_results": false, "concurrency": 1, "requests": 1}
        ]),
    ] {
        let Err(error) = lower_request_replay(&[("a-task", 1)], phases, None) else {
            panic!("unsupported phase program is refused");
        };
        assert!(
            format!("{error:#}").contains("exactly one profiling phase"),
            "{error:#}"
        );
    }
}

#[test]
fn public_recorded_agent_scenario_reaches_graph_input_execution_policy() {
    let mut run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
    run.cfg.scenario = Some("recorded-agent-default".to_string());
    let (workload_id, authored) =
        aiperf_workloads::input::execution_input::factory_workload_input(&run)
            .expect("workload projects");
    assert_eq!(workload_id.as_str(), "graph");
    let workload: GraphWorkloadConfigV2 =
        serde_json::from_str(authored.get()).expect("graph workload decodes");

    assert_eq!(
        graph_input_execution_policy(&workload, false, None).expect("policy"),
        GraphInputExecutionPolicy {
            suppress_preparation_timing: false,
            recorded_agent_default: true,
            source_paced_concurrency: None,
            has_warmup_phase: false,
            endpoint_requires_raw_token_ids: false,
            expected_recorded_corpus_digest: None,
        }
    );
}

/// The factory workload boundary accepts a scenario-stamped phase: the
/// producer drops `timing_mode` through the typed config→protocol projection,
/// and the engine's strict `GraphWorkloadConfigV2` consumer decodes the emitted
/// protocol phases.
#[test]
fn scenario_stamped_timing_mode_survives_the_factory_workload_boundary() {
    let mut run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
    run.cfg.scenario = Some("recorded-agent-default".to_string());
    run.cfg.phases = Some(vec![
        serde_json::from_value(serde_json::json!({
            "type": "concurrency", "name": "profiling",
            "exclude_from_results": false, "seamless": false, "concurrency": 1,
            "timing_mode": "agentic_replay",
        }))
        .expect("scenario-stamped phase"),
    ]);
    let (workload_id, authored) =
        aiperf_workloads::input::execution_input::factory_workload_input(&run)
            .expect("scenario-stamped workload projects");
    assert_eq!(workload_id.as_str(), "graph");
    let workload: GraphWorkloadConfigV2 =
        serde_json::from_str(authored.get()).expect("graph workload decodes");
    assert_eq!(workload.phases.len(), 1);
    assert_eq!(workload.phases[0].common().name, "profiling");
    assert!(!workload.phases[0].common().sessions_from_dataset);
}

/// A worker group's controller-planned corpus digest reaches the graph input
/// policy unchanged, so the request-only lowering verifies its acquisition.
#[test]
fn controller_planned_corpus_digest_reaches_graph_input_execution_policy() {
    let mut run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
    run.cfg.scenario = Some("recorded-agent-default".to_string());
    let (_, authored) = aiperf_workloads::input::execution_input::factory_workload_input(&run)
        .expect("workload projects");
    let workload: GraphWorkloadConfigV2 =
        serde_json::from_str(authored.get()).expect("graph workload decodes");
    let digest = aiperf_workloads::graph::recorded_agent::RecordedCorpusDigest::from_bytes([7; 32]);

    let policy = graph_input_execution_policy(&workload, false, Some(digest)).expect("policy");

    assert_eq!(policy.expected_recorded_corpus_digest, Some(digest));
}

struct NeverEvaluatorFactory;

#[async_trait(?Send)]
impl StaticAccuracyEvaluatorFactory for NeverEvaluatorFactory {
    async fn spawn(
        &self,
        _process: &StaticAccuracyEvaluatorProcessSpec,
    ) -> Result<Box<dyn aiperf_results::accuracy::AccuracyEvaluator>> {
        panic!("config lowering must retain, not invoke, the selected evaluator factory")
    }
}

// These fixtures inject in-memory fetchers, not a network client. Keep an
// ambient offline flag from bypassing those doubles, without changing the
// parent process or any neighboring test's offline policy.
fn pin_empty_hf_cache() {
    let cache = tempfile::tempdir().expect("empty Hugging Face cache");
    // SAFETY: called only in an isolated child process. The cache must outlive
    // the test, so retain it for that process's lifetime.
    unsafe { std::env::set_var("HF_HUB_CACHE", cache.path()) };
    std::mem::forget(cache);
}

fn ran_in_mock_hub_child(test: &str) -> bool {
    let ran = aiperf_test_support::isolation::ran_in_child(
        test,
        &[
            ("HF_HUB_OFFLINE", None),
            ("TRANSFORMERS_OFFLINE", None),
            ("HF_HUB_CACHE", None),
            ("HUGGINGFACE_HUB_CACHE", None),
            ("HF_HOME", None),
            ("AIPERF_CACHE_DIR", None),
            (
                aiperf_core::model::distributed::RESOLVED_TOKENIZERS_ENV,
                None,
            ),
            (
                aiperf_core::model::distributed::RESOLVED_TOKENIZER_NAME_OR_PATH_ENV,
                None,
            ),
        ],
    );
    if !ran {
        pin_empty_hf_cache();
    }
    ran
}

#[derive(Default)]
struct FixtureFetcher {
    urls: Mutex<Vec<String>>,
}

#[async_trait]
impl DatasetFetcher for FixtureFetcher {
    async fn fetch(
        &self,
        url: &str,
        _cache_key: &str,
        _bearer_token: Option<&str>,
    ) -> aiperf_workloads::dataset::Result<Bytes> {
        self.urls.lock().unwrap().push(url.to_owned());
        if url.contains("/api/models/") {
            return Ok(Bytes::from(
                serde_json::json!({"sha": "a".repeat(40)}).to_string(),
            ));
        }
        if url.ends_with("/tokenizer.json") {
            return Ok(Bytes::from_static(br#"{"version":"1.0"}"#));
        }
        // Every other file is absent upstream.
        Err(aiperf_workloads::dataset::DatasetError::HttpStatus {
            status: 404,
            message: String::new(),
            error_code: None,
            error_type: "HttpError".to_owned(),
            public_message: None,
        })
    }

    async fn fetch_uncached(
        &self,
        url: &str,
        bearer_token: Option<&str>,
        _max_response_body_bytes: Option<u64>,
    ) -> aiperf_workloads::dataset::Result<Bytes> {
        self.fetch(url, "", bearer_token).await
    }
}

#[test]
fn warmup_agentic_cache_duration_recovers_authored_value() {
    // The CLI stamps `--agentic-cache-warmup-duration` onto an authored
    // phase's common; the legacy path recovers it to thread onto its
    // synthesized WARMUP phase so `dataset_build` populates
    // `AgenticReplayConfig.cache_warmup_duration_s`.
    let phases: Vec<PhaseSpec> = serde_json::from_str(
        r#"[
            {
                "type": "concurrency",
                "name": "warmup",
                "exclude_from_results": true,
                "concurrency": 1,
                "agentic_cache_warmup_duration": 5.0
            },
            {
                "type": "concurrency",
                "name": "profiling",
                "exclude_from_results": false,
                "concurrency": 1
            }
        ]"#,
    )
    .unwrap();
    assert_eq!(warmup_agentic_cache_duration(&phases), Some(5.0));
}

#[test]
fn warmup_agentic_cache_duration_absent_when_unset() {
    let phases: Vec<PhaseSpec> = serde_json::from_str(
        r#"[
            {
                "type": "concurrency",
                "name": "profiling",
                "exclude_from_results": false,
                "concurrency": 1
            }
        ]"#,
    )
    .unwrap();
    assert_eq!(warmup_agentic_cache_duration(&phases), None);
}

#[test]
fn resolve_agentic_warmup_grace_prefers_explicit_then_cache_default() {
    let explicit: aiperf_core::protocol::protocol_dto::PhaseCommonSpec =
        serde_json::from_value(serde_json::json!({
            "name": "profiling",
            "exclude_from_results": false,
            "agentic_warmup_grace_period": 7.5,
            "agentic_cache_warmup_duration": 60.0,
            "grace_period": 1.0
        }))
        .unwrap();
    assert_eq!(resolve_agentic_warmup_grace(&explicit), Some(7.5));

    let cache_only: aiperf_core::protocol::protocol_dto::PhaseCommonSpec =
        serde_json::from_value(serde_json::json!({
            "name": "profiling",
            "exclude_from_results": false,
            "agentic_cache_warmup_duration": 60.0,
            "grace_period": 10.0
        }))
        .unwrap();
    // max(benchmark grace 10, min(cache 60, 300)) = 60
    assert_eq!(resolve_agentic_warmup_grace(&cache_only), Some(60.0));

    let plain: aiperf_core::protocol::protocol_dto::PhaseCommonSpec =
        serde_json::from_value(serde_json::json!({
            "name": "profiling",
            "exclude_from_results": false
        }))
        .unwrap();
    assert_eq!(resolve_agentic_warmup_grace(&plain), None);
}

#[test]
fn tokenizer_policy_accepts_trust_remote_code_with_a_warning() {
    // The native tokenizer never executes repository code, so
    // `trust_remote_code=true` cannot be honored; decode succeeds and warns
    // (never silently) so harnesses that pass the flag unconditionally
    // still run.
    let raw = RawValue::from_string(
        serde_json::json!({
            "name": "fixture/tokenizer",
            "revision": "locked",
            "trust_remote_code": true,
            "apply_chat_template": false
        })
        .to_string(),
    )
    .unwrap();
    let config = AuthoredTokenizerV2::decode(&raw).expect("trust_remote_code must be accepted");
    assert!(config.trust_remote_code);
    assert_eq!(config.name, "fixture/tokenizer");
}

#[test]
fn builtin_tokenizer_resolves_without_io() {
    // A built-in (tiktoken) encoding resolves to itself with no IO.
    let resolved = resolve_builtin_or_local("cl100k_base");
    assert_eq!(resolved.as_deref(), Some("cl100k_base"));
}

#[test]
fn builtin_tokenizer_routing_matches_the_oracle_case_sensitivity() {
    // The oracle routes on exact case-sensitive `TIKTOKEN_ENCODING_NAMES`
    // membership in the oracle's tokenizer module, so a
    // differently-cased or hyphenated spelling is a Hugging Face name there.
    // Short-circuiting it locally would silently pick a different tokenizer
    // and change every count derived from it.
    for name in [
        "CL100K-BASE",
        "CL100K_BASE",
        "Cl100k_Base",
        "cl100k-base",
        "BUILTIN",
        "Builtin",
        "O200K_BASE",
    ] {
        assert_eq!(
            resolve_builtin_or_local(name),
            None,
            "{name} must require the Hugging Face path, as the oracle does"
        );
    }
}

#[test]
fn local_path_tokenizer_resolves_without_io() {
    // An existing local filesystem path resolves to itself with no IO.
    let dir = std::env::temp_dir();
    let resolved = resolve_builtin_or_local(dir.to_str().unwrap());
    assert_eq!(resolved.as_deref(), dir.to_str());
}

#[test]
fn accuracy_verbose_reaches_execution_plan() {
    let raw = RawValue::from_string(
        serde_json::json!({
            "benchmark": "fixture",
            "python_executable": if cfg!(windows) { "C:\\python.exe" } else { "/usr/bin/python3" },
            "verbose": true
        })
        .to_string(),
    )
    .unwrap();
    let factory: Arc<dyn StaticAccuracyEvaluatorFactory> = Arc::new(NeverEvaluatorFactory);

    let plan = StaticAccuracyConfigV2::decode(&raw).unwrap().lower(factory);

    assert!(plan.verbose);
}

#[test]
fn static_accuracy_lowers_directly_with_selected_evaluator_factory() {
    let raw = RawValue::from_string(
        serde_json::json!({
            "benchmark": "fixture",
            "tasks": ["task-a"],
            "python_executable": if cfg!(windows) { "C:\\python.exe" } else { "/usr/bin/python3" },
            "worker_module": "fixture.worker"
        })
        .to_string(),
    )
    .unwrap();
    let factory: Arc<dyn StaticAccuracyEvaluatorFactory> = Arc::new(NeverEvaluatorFactory);

    let plan = StaticAccuracyConfigV2::decode(&raw)
        .unwrap()
        .lower(factory.clone());

    assert_eq!(plan.benchmark, "fixture");
    assert_eq!(plan.tasks.as_deref().unwrap(), ["task-a"]);
    assert_eq!(plan.process.worker_module, "fixture.worker");
    assert!(Arc::ptr_eq(&plan.evaluator_factory, &factory));
}

#[test]
fn registration_adds_only_real_online_workloads() {
    let mut registry = crate::runtime::extensions::AIPerfRegistry::builtin().unwrap();
    register_online_workloads(&mut registry).unwrap();
    register_http_static_accuracy_workload_with_factories(
        &mut registry,
        Arc::new(HfHubOnlineTokenizerSourceResolver::default()),
        Arc::new(NeverEvaluatorFactory),
    )
    .unwrap();
}

#[test]
fn remote_tokenizer_resolves_revision_to_commit_and_caches_local_source() {
    if ran_in_mock_hub_child(concat!(
        module_path!(),
        "::",
        stringify!(remote_tokenizer_resolves_revision_to_commit_and_caches_local_source)
    )) {
        return;
    }
    let fetcher = Arc::new(FixtureFetcher::default());
    let cache = tempfile::tempdir().unwrap();
    let resolver =
        NativeOnlineTokenizerSourceResolver::new(fetcher.clone(), cache.path().to_path_buf());
    let resolved = resolver
        .resolve("fixture/model", "locked-revision", false)
        .unwrap();
    assert!(Path::new(&resolved).join("tokenizer.json").is_file());
    let urls = fetcher.urls.lock().unwrap();
    assert!(
        urls.iter()
            .any(|url| url.ends_with("/api/models/fixture/model/revision/locked-revision"))
    );
    assert!(urls.iter().any(|url| url.ends_with(&format!(
        "/fixture/model/resolve/{}/tokenizer.json",
        "a".repeat(40)
    ))));
}

/// A repository whose only tokenizer artifact is a custom Python tokenizer
/// (no `tokenizer.json`). The metadata request resolves a commit, but the
/// `tokenizer.json` fetch fails, mirroring a Kimi-K2-class remote-code repo.
#[derive(Default)]
struct RemoteCodeOnlyFetcher {
    urls: Mutex<Vec<String>>,
}

#[async_trait]
impl DatasetFetcher for RemoteCodeOnlyFetcher {
    async fn fetch(
        &self,
        url: &str,
        _cache_key: &str,
        _bearer_token: Option<&str>,
    ) -> aiperf_workloads::dataset::Result<Bytes> {
        self.urls.lock().unwrap().push(url.to_owned());
        if url.contains("/api/models/") {
            return Ok(Bytes::from(
                serde_json::json!({"sha": "b".repeat(40)}).to_string(),
            ));
        }
        // No `tokenizer.json` or tiktoken vocab in the repository: the
        // native tokenizer cannot load a custom-code tokenizer, so every
        // artifact download 404s upstream.
        Err(aiperf_workloads::dataset::DatasetError::HttpStatus {
            status: 404,
            message: String::new(),
            error_code: None,
            error_type: "HttpError".to_owned(),
            public_message: None,
        })
    }

    async fn fetch_uncached(
        &self,
        url: &str,
        bearer_token: Option<&str>,
        _max_response_body_bytes: Option<u64>,
    ) -> aiperf_workloads::dataset::Result<Bytes> {
        self.fetch(url, "", bearer_token).await
    }
}

#[test]
fn remote_code_only_tokenizer_fails_with_actionable_error_not_silent_substitution() {
    if ran_in_mock_hub_child(concat!(
        module_path!(),
        "::",
        stringify!(remote_code_only_tokenizer_fails_with_actionable_error_not_silent_substitution)
    )) {
        return;
    }
    // Invariant: a Kimi-class repository that ships only a custom Python
    // tokenizer must NOT silently resolve to a substitute (builtin/gpt2/
    // cl100k) tokenizer. It must fail loudly with guidance that names the
    // `--use-server-token-count` escape hatch. Wrong token counts are the
    // worst failure mode for a benchmark tool.
    let fetcher = Arc::new(RemoteCodeOnlyFetcher::default());
    let cache = tempfile::tempdir().unwrap();
    let resolver =
        NativeOnlineTokenizerSourceResolver::new(fetcher.clone(), cache.path().to_path_buf());
    let error = resolver
        .resolve("moonshotai/Kimi-K2", "locked-revision", true)
        .expect_err("a custom-code-only tokenizer must not resolve to a substitute");
    let message = format!("{error:#}");
    // Names the model, explains why, and points to the honest escape hatch.
    assert!(message.contains("Kimi-K2"), "message: {message}");
    assert!(
        message.contains("--use-server-token-count"),
        "message: {message}"
    );
    assert!(
        message.contains("native tokenizer") && message.contains("tokenizer.json"),
        "message: {message}"
    );
    // Never leaked a substitute encoding name as a resolved source.
    assert!(!message.contains("cl100k") && !message.contains("gpt2"));
}

/// One scripted Hub answer.
#[derive(Clone)]
enum HubReply {
    Body(Vec<u8>),
    Status(u16),
    /// A transport failure (timeout, refused connection): no HTTP status.
    Transport,
}

/// Hub double answering by exact URL path; unrouted paths answer `404`.
/// Cached and uncached requests are logged separately.
struct RoutedHubFetcher {
    routes: Mutex<Vec<(String, HubReply)>>,
    urls: Mutex<Vec<String>>,
    uncached_urls: Mutex<Vec<String>>,
}

impl RoutedHubFetcher {
    fn new(routes: Vec<(String, Vec<u8>)>) -> Self {
        Self {
            routes: Mutex::new(
                routes
                    .into_iter()
                    .map(|(route, body)| (route, HubReply::Body(body)))
                    .collect(),
            ),
            urls: Mutex::new(Vec::new()),
            uncached_urls: Mutex::new(Vec::new()),
        }
    }

    fn set(&self, route: &str, reply: HubReply) {
        let mut routes = self.routes.lock().unwrap();
        routes.retain(|(existing, _)| existing != route);
        routes.push((route.to_owned(), reply));
    }

    fn requested(&self, fragment: &str) -> usize {
        self.urls
            .lock()
            .unwrap()
            .iter()
            .chain(self.uncached_urls.lock().unwrap().iter())
            .filter(|url| url.contains(fragment))
            .count()
    }

    fn requested_cached(&self, fragment: &str) -> usize {
        self.urls
            .lock()
            .unwrap()
            .iter()
            .filter(|url| url.contains(fragment))
            .count()
    }

    fn answer(&self, url: &str) -> aiperf_workloads::dataset::Result<Bytes> {
        let path = url.trim_start_matches("https://huggingface.co");
        let reply = self
            .routes
            .lock()
            .unwrap()
            .iter()
            .find(|(route, _)| route == path)
            .map(|(_, reply)| reply.clone());
        match reply {
            Some(HubReply::Body(body)) => Ok(Bytes::from(body)),
            Some(HubReply::Status(status)) => {
                Err(aiperf_workloads::dataset::DatasetError::HttpStatus {
                    status,
                    message: String::new(),
                    error_code: None,
                    error_type: "HttpError".to_owned(),
                    public_message: None,
                })
            }
            Some(HubReply::Transport) => Err(aiperf_workloads::dataset::DatasetError::Validation(
                "failed to download dataset: timed out".into(),
            )),
            None => Err(aiperf_workloads::dataset::DatasetError::HttpStatus {
                status: 404,
                message: String::new(),
                error_code: None,
                error_type: "HttpError".to_owned(),
                public_message: None,
            }),
        }
    }
}

#[async_trait]
impl DatasetFetcher for RoutedHubFetcher {
    async fn fetch(
        &self,
        url: &str,
        _cache_key: &str,
        _bearer_token: Option<&str>,
    ) -> aiperf_workloads::dataset::Result<Bytes> {
        self.urls.lock().unwrap().push(url.to_owned());
        self.answer(url)
    }

    async fn fetch_uncached(
        &self,
        url: &str,
        _bearer_token: Option<&str>,
        _max_response_body_bytes: Option<u64>,
    ) -> aiperf_workloads::dataset::Result<Bytes> {
        self.uncached_urls.lock().unwrap().push(url.to_owned());
        self.answer(url)
    }
}

/// The token-file fallback matches huggingface_hub's `get_token`
/// precedence: env (HF_TOKEN, then HUGGING_FACE_HUB_TOKEN), then
/// HF_TOKEN_PATH, then $HF_HOME/token, then $XDG_CACHE_HOME/huggingface/token,
/// then ~/.cache/huggingface/token, whitespace-trimmed. The precedence
/// is owned by `aiperf_core::hf_credentials`; this pins the call-site contract.
#[test]
fn hugging_face_token_prefers_env_then_reads_the_token_file() {
    use std::ffi::OsString;

    let env_token = aiperf_core::hf_credentials::resolve_hf_token_from(
        |name| (name == "HF_TOKEN").then(|| OsString::from("env-token")),
        |_| Some("file-token".to_owned()),
    );
    assert_eq!(env_token.as_deref(), Some("env-token"));

    let file_token = aiperf_core::hf_credentials::resolve_hf_token_from(
        |name| (name == "HOME").then(|| OsString::from("/home/test")),
        |path| {
            assert_eq!(path, Path::new("/home/test/.cache/huggingface/token"));
            Some("  file-token \n".to_owned())
        },
    );
    assert_eq!(file_token.as_deref(), Some("file-token"));

    // No env, no file: nothing.
    assert_eq!(
        aiperf_core::hf_credentials::resolve_hf_token_from(|_| None, |_| None),
        None
    );

    // HUGGING_FACE_HUB_TOKEN is the second env source.
    let alt_env = aiperf_core::hf_credentials::resolve_hf_token_from(
        |name| (name == "HUGGING_FACE_HUB_TOKEN").then(|| OsString::from("alt-env-token")),
        |_| None,
    );
    assert_eq!(alt_env.as_deref(), Some("alt-env-token"));

    // Both env vars set: HF_TOKEN wins over HUGGING_FACE_HUB_TOKEN.
    let both = aiperf_core::hf_credentials::resolve_hf_token_from(
        |name| match name {
            "HF_TOKEN" => Some(OsString::from("primary")),
            "HUGGING_FACE_HUB_TOKEN" => Some(OsString::from("secondary")),
            _ => None,
        },
        |_| None,
    );
    assert_eq!(both.as_deref(), Some("primary"));

    // HF_TOKEN_PATH names the file location directly.
    let via_path = aiperf_core::hf_credentials::resolve_hf_token_from(
        |name| (name == "HF_TOKEN_PATH").then(|| OsString::from("/tmp/x/token")),
        |path| (path == Path::new("/tmp/x/token")).then(|| "pathed".to_owned()),
    );
    assert_eq!(via_path.as_deref(), Some("pathed"));

    // An empty file is not a token.
    assert_eq!(
        aiperf_core::hf_credentials::resolve_hf_token_from(
            |name| (name == "HF_TOKEN_PATH").then(|| OsString::from("/tmp/x/token")),
            |_| Some("  \n".to_owned()),
        ),
        None
    );
}

fn revision_metadata(commit: &str, siblings: &[&str]) -> Vec<u8> {
    serde_json::json!({
        "sha": commit,
        "siblings": siblings.iter().map(|file| serde_json::json!({"rfilename": file})).collect::<Vec<_>>()
    })
    .to_string()
    .into_bytes()
}

fn alias_search_routes(commit: &str) -> Vec<(String, Vec<u8>)> {
    vec![
        (
            "/api/models?search=tokres-alias-model&limit=50".into(),
            br#"[{"id":"someone/tokres-alias-model-FP8","downloads":900},
                {"id":"fixture/TOKRES-alias-model","downloads":10}]"#
                .to_vec(),
        ),
        (
            "/api/models/fixture/TOKRES-alias-model/revision/locked".into(),
            revision_metadata(commit, &["tokenizer.json"]),
        ),
        (
            format!("/fixture/TOKRES-alias-model/resolve/{commit}/tokenizer.json"),
            br#"{"version":"1.0"}"#.to_vec(),
        ),
    ]
}

#[test]
fn unresolved_short_name_is_resolved_through_uncached_hub_alias_search() {
    if ran_in_mock_hub_child(concat!(
        module_path!(),
        "::",
        stringify!(unresolved_short_name_is_resolved_through_uncached_hub_alias_search)
    )) {
        return;
    }
    // Python `resolve_alias`: the revision-less direct lookup answers 404,
    // the Hub search finds a unique `/<name>` suffix match, and that
    // repository is fetched. Neither the lookup nor the search is cached,
    // and a second resolution asks the Hub again (Python calls
    // `model_info`/`list_models` fresh every time).
    let commit = "c".repeat(40);
    let fetcher = Arc::new(RoutedHubFetcher::new(alias_search_routes(&commit)));
    let cache = tempfile::tempdir().unwrap();
    let resolver =
        NativeOnlineTokenizerSourceResolver::new(fetcher.clone(), cache.path().to_path_buf());
    for _ in 0..2 {
        let resolved = resolver
            .resolve_source_with("tokres-alias-model", "locked", false, None)
            .expect("a unique suffix match must resolve");
        assert_eq!(
            resolved.repository.as_deref(),
            Some("fixture/TOKRES-alias-model")
        );
        assert!(Path::new(&resolved.source).join("tokenizer.json").is_file());
    }
    assert_eq!(fetcher.requested("/api/models/tokres-alias-model"), 2);
    assert_eq!(fetcher.requested("search=tokres-alias-model"), 2);
    assert_eq!(
        fetcher.requested_cached("/api/models/tokres-alias-model"),
        0
    );
    assert_eq!(fetcher.requested_cached("search="), 0);
}

#[test]
fn direct_lookup_transport_failure_keeps_the_name_without_searching() {
    if ran_in_mock_hub_child(concat!(
        module_path!(),
        "::",
        stringify!(direct_lookup_transport_failure_keeps_the_name_without_searching)
    )) {
        return;
    }
    // Python searches only on RepositoryNotFound/HfHubHTTPError and keeps
    // the name on any other failure, so a timeout never picks an alias.
    let commit = "c".repeat(40);
    let fetcher = Arc::new(RoutedHubFetcher::new(alias_search_routes(&commit)));
    fetcher.set("/api/models/tokres-alias-model", HubReply::Transport);
    let cache = tempfile::tempdir().unwrap();
    let resolver =
        NativeOnlineTokenizerSourceResolver::new(fetcher.clone(), cache.path().to_path_buf());
    let error = resolver
        .resolve_source_with("tokres-alias-model", "locked", false, None)
        .expect_err("the kept short name has no revision metadata");
    assert!(
        format!("{error:#}").contains("\"tokres-alias-model\"@\"locked\""),
        "{error:#}"
    );
    assert_eq!(fetcher.requested("search="), 0);
}

#[test]
fn controller_resolved_repository_is_fetched_verbatim_without_alias_resolution() {
    if ran_in_mock_hub_child(concat!(
        module_path!(),
        "::",
        stringify!(controller_resolved_repository_is_fetched_verbatim_without_alias_resolution)
    )) {
        return;
    }
    // A cross-host worker group fetches the repository the controller
    // resolved, never re-running the Hub lookup or search itself.
    let commit = "c".repeat(40);
    let fetcher = Arc::new(RoutedHubFetcher::new(alias_search_routes(&commit)));
    let cache = tempfile::tempdir().unwrap();
    let resolver =
        NativeOnlineTokenizerSourceResolver::new(fetcher.clone(), cache.path().to_path_buf());
    let resolved = resolver
        .resolve_source_with(
            "tokres-alias-model",
            "locked",
            false,
            Some("fixture/TOKRES-alias-model"),
        )
        .unwrap();
    assert_eq!(
        resolved.repository.as_deref(),
        Some("fixture/TOKRES-alias-model")
    );
    assert_eq!(fetcher.requested("/api/models/tokres-alias-model"), 0);
    assert_eq!(fetcher.requested("search="), 0);
    assert!(
        resolver
            .resolve_source_with("tokres-alias-model", "locked", false, Some("../escape"))
            .is_err(),
        "a malformed controller repository must be refused"
    );
}

#[test]
fn mirror_fallback_skips_only_confirmed_absent_files_and_never_marks_a_partial_cache() {
    if ran_in_mock_hub_child(concat!(
        module_path!(),
        "::",
        stringify!(
            mirror_fallback_skips_only_confirmed_absent_files_and_never_marks_a_partial_cache
        )
    )) {
        return;
    }
    // A mirror without `siblings`: a 404 means absent, but any other
    // failure fails the resolution before the completion marker is
    // written, so a retry refetches instead of adopting a partial cache.
    let commit = "f".repeat(40);
    let metadata_route = "/api/models/fixture/tokres-mirror/revision/locked".to_owned();
    let file = |name: &str| format!("/fixture/tokres-mirror/resolve/{commit}/{name}");
    let fetcher = Arc::new(RoutedHubFetcher::new(vec![
        (
            metadata_route,
            serde_json::json!({"sha": commit}).to_string().into_bytes(),
        ),
        (file("tokenizer_config.json"), b"{}".to_vec()),
    ]));
    fetcher.set(&file("tokenizer.json"), HubReply::Status(503));
    let cache = tempfile::tempdir().unwrap();
    let resolver =
        NativeOnlineTokenizerSourceResolver::new(fetcher.clone(), cache.path().to_path_buf());
    let error = resolver
        .resolve("fixture/tokres-mirror", "locked", false)
        .expect_err("a transient failure must not be treated as an absent file");
    assert!(format!("{error:#}").contains("503"), "{error:#}");
    assert_eq!(fetcher.requested("tiktoken.model"), 0);

    fetcher.set(&file("tokenizer.json"), HubReply::Transport);
    assert!(
        resolver
            .resolve("fixture/tokres-mirror", "locked", false)
            .is_err()
    );

    // Once the origin recovers, the retry refetches every artifact; the
    // absent (404) optional files are skipped.
    fetcher.set(
        &file("tokenizer.json"),
        HubReply::Body(br#"{"version":"1.0"}"#.to_vec()),
    );
    let resolved = resolver
        .resolve("fixture/tokres-mirror", "locked", false)
        .unwrap();
    let directory = Path::new(&resolved);
    assert!(directory.join("tokenizer.json").is_file());
    assert!(directory.join("tokenizer_config.json").is_file());
    assert!(directory.join(TOKENIZER_COMPLETE_MARKER).is_file());
    assert!(!directory.join("chat_template.jinja").exists());
}

#[test]
fn completed_pinned_revision_is_found_offline_without_the_hub() {
    if ran_in_mock_hub_child(concat!(
        module_path!(),
        "::",
        stringify!(completed_pinned_revision_is_found_offline_without_the_hub)
    )) {
        return;
    }
    // A pinned revision resolved online is recorded so an offline run of
    // the same revision finds its completed directory with no request.
    let commit = "c".repeat(40);
    let fetcher = Arc::new(RoutedHubFetcher::new(alias_search_routes(&commit)));
    let cache = tempfile::tempdir().unwrap();
    let resolver =
        NativeOnlineTokenizerSourceResolver::new(fetcher.clone(), cache.path().to_path_buf());
    // Resolved online from the short name, through the Hub search.
    let online = resolver
        .resolve_source_with("tokres-alias-model", "locked", false, None)
        .unwrap();
    let requests = fetcher.requested("");
    for authored in ["fixture/TOKRES-alias-model", "tokres-alias-model"] {
        let (repository, directory) = resolver
            .resolve_offline(authored, "locked", None)
            .expect("the completed pinned revision is available offline");
        assert_eq!(repository, "fixture/TOKRES-alias-model");
        assert_eq!(directory.to_str(), Some(online.source.as_str()));
    }
    assert_eq!(fetcher.requested(""), requests, "offline must not fetch");
    let miss = resolver
        .resolve_offline("tokres-never-seen", "locked", None)
        .unwrap_err();
    assert!(
        format!("{miss:#}").contains("\"tokres-never-seen\""),
        "the miss names the user's input: {miss:#}"
    );
    // Another revision was never resolved, so it is not available.
    assert!(
        resolver
            .cached_revision_directory("fixture/TOKRES-alias-model", "other")
            .is_none()
    );
}

#[cfg(unix)]
#[test]
fn cache_hit_needs_no_write_to_an_unchanged_revision_record() {
    if ran_in_mock_hub_child(concat!(
        module_path!(),
        "::",
        stringify!(cache_hit_needs_no_write_to_an_unchanged_revision_record)
    )) {
        return;
    }
    use std::os::unix::fs::PermissionsExt;
    let commit = "c".repeat(40);
    let fetcher = Arc::new(RoutedHubFetcher::new(alias_search_routes(&commit)));
    let cache = tempfile::tempdir().unwrap();
    let resolver =
        NativeOnlineTokenizerSourceResolver::new(fetcher.clone(), cache.path().to_path_buf());
    resolver
        .resolve_source_with("fixture/TOKRES-alias-model", "locked", false, None)
        .unwrap();
    let revisions = cache.path().join("revisions");
    std::fs::set_permissions(&revisions, std::fs::Permissions::from_mode(0o555)).unwrap();
    let hit = resolver.resolve_source_with("fixture/TOKRES-alias-model", "locked", false, None);
    // A new record that cannot be written is best-effort, not a failure.
    let alias = resolver.resolve_source_with("tokres-alias-model", "locked", false, None);
    std::fs::set_permissions(&revisions, std::fs::Permissions::from_mode(0o755)).unwrap();
    hit.expect("an unchanged record is not rewritten");
    alias.expect("an unwritable new record does not fail resolution");
}

#[test]
fn ambiguous_short_name_fails_with_ranked_suggestions() {
    if ran_in_mock_hub_child(concat!(
        module_path!(),
        "::",
        stringify!(ambiguous_short_name_fails_with_ranked_suggestions)
    )) {
        return;
    }
    let fetcher = Arc::new(RoutedHubFetcher::new(vec![(
        "/api/models?search=tokres-ambiguous&limit=50".into(),
        br#"[{"id":"a/tokres-ambiguous-7b","downloads":1},
            {"id":"b/tokres-ambiguous-70b","downloads":50},
            {"id":"c/tokres-ambiguous-chat","downloads":20},
            {"id":"d/tokres-ambiguous-base","downloads":5}]"#
            .to_vec(),
    )]));
    let cache = tempfile::tempdir().unwrap();
    let resolver =
        NativeOnlineTokenizerSourceResolver::new(fetcher.clone(), cache.path().to_path_buf());
    let error = resolver
        .resolve("tokres-ambiguous", "locked", false)
        .expect_err("an ambiguous name must not guess");
    assert_eq!(
        format!("{error:#}"),
        "'tokres-ambiguous' is ambiguous. Did you mean: b/tokres-ambiguous-70b, \
         c/tokres-ambiguous-chat, d/tokres-ambiguous-base?"
    );
    assert_eq!(fetcher.requested("/resolve/"), 0);
}

#[test]
fn pinned_revision_fetches_the_revision_complete_artifact_set() {
    if ran_in_mock_hub_child(concat!(
        module_path!(),
        "::",
        stringify!(pinned_revision_fetches_the_revision_complete_artifact_set)
    )) {
        return;
    }
    // A pinned revision downloads every tokenizer artifact the revision
    // lists (the same predicate as the `hf-hub` `main` path) — notably the
    // `chat_template.jinja` sidecar the chat-template formatter reads — and
    // never weights or unrelated files.
    let commit = "d".repeat(40);
    let files = [
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "additional_chat_templates/tool_use.jinja",
        "special_tokens_map.json",
        "config.json",
        "model.safetensors",
        "README.md",
    ];
    let mut routes = vec![(
        "/api/models/fixture/tokres-artifacts/revision/locked".to_owned(),
        revision_metadata(&commit, &files),
    )];
    for file in files {
        routes.push((
            format!("/fixture/tokres-artifacts/resolve/{commit}/{file}"),
            format!("contents of {file}").into_bytes(),
        ));
    }
    let fetcher = Arc::new(RoutedHubFetcher::new(routes));
    let cache = tempfile::tempdir().unwrap();
    let resolver =
        NativeOnlineTokenizerSourceResolver::new(fetcher.clone(), cache.path().to_path_buf());
    let resolved = resolver
        .resolve("fixture/tokres-artifacts", "locked", false)
        .unwrap();
    let directory = Path::new(&resolved);
    for present in [
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "additional_chat_templates/tool_use.jinja",
        "special_tokens_map.json",
        "config.json",
    ] {
        assert_eq!(
            std::fs::read_to_string(directory.join(present)).unwrap(),
            format!("contents of {present}")
        );
    }
    assert!(!directory.join("model.safetensors").exists());
    assert!(!directory.join("README.md").exists());
    assert_eq!(fetcher.requested("model.safetensors"), 0);

    // A completed directory is reused without refetching artifacts.
    let fetched = fetcher.requested("/resolve/");
    resolver
        .resolve("fixture/tokres-artifacts", "locked", false)
        .unwrap();
    assert_eq!(fetcher.requested("/resolve/"), fetched);
}

#[test]
fn listed_model_config_404_fails_without_marking_the_cache_complete() {
    if ran_in_mock_hub_child(concat!(
        module_path!(),
        "::",
        stringify!(listed_model_config_404_fails_without_marking_the_cache_complete)
    )) {
        return;
    }
    let commit = "a".repeat(40);
    let files = ["tokenizer.json", "config.json"];
    let fetcher = Arc::new(RoutedHubFetcher::new(vec![
        (
            "/api/models/fixture/tokres-required-config/revision/locked".into(),
            revision_metadata(&commit, &files),
        ),
        (
            format!("/fixture/tokres-required-config/resolve/{commit}/tokenizer.json"),
            br#"{"version":"1.0"}"#.to_vec(),
        ),
    ]));
    let cache = tempfile::tempdir().unwrap();
    let resolver = NativeOnlineTokenizerSourceResolver::new(fetcher, cache.path().to_path_buf());

    let error = resolver
        .resolve("fixture/tokres-required-config", "locked", false)
        .expect_err("an advertised config must not become optional after a 404");
    assert!(
        format!("{error:#}").contains("advertised tokenizer model config"),
        "{error:#}"
    );
    assert!(
        !resolver
            .commit_directory("fixture/tokres-required-config", &commit)
            .join(TOKENIZER_COMPLETE_MARKER)
            .exists()
    );
}

/// A dangling `config.json` symlink is a damaged entry: it neither reads as an
/// absent config nor lets an `absent` completion record pass, so the pinned
/// cache is reacquired instead of being reused.
#[cfg(unix)]
#[test]
fn dangling_pinned_model_config_symlink_is_not_an_absent_config() {
    let commit = "0123456789abcdef0123456789abcdef01234567";
    let directory = tempfile::tempdir().unwrap();
    std::fs::write(
        directory.path().join(TOKENIZER_COMPLETE_MARKER),
        format!("{commit} absent"),
    )
    .unwrap();
    assert!(super::pinned_cache_is_complete(directory.path(), commit));

    std::os::unix::fs::symlink(
        directory.path().join("missing-blob"),
        directory.path().join("config.json"),
    )
    .unwrap();
    assert!(!super::pinned_cache_is_complete(directory.path(), commit));
    let error = super::read_pinned_model_config(directory.path())
        .expect_err("a dangling config symlink must not read as absent");
    assert!(
        format!("{error:#}").contains("present but unreadable"),
        "{error:#}"
    );
}

#[test]
fn warm_required_config_loss_is_reacquired_online_and_rejected_offline() {
    if ran_in_mock_hub_child(concat!(
        module_path!(),
        "::",
        stringify!(warm_required_config_loss_is_reacquired_online_and_rejected_offline)
    )) {
        return;
    }
    let commit = "b".repeat(40);
    let files = ["tokenizer.json", "config.json"];
    let fetcher = Arc::new(RoutedHubFetcher::new(vec![
        (
            "/api/models/fixture/tokres-warm-config/revision/locked".into(),
            revision_metadata(&commit, &files),
        ),
        (
            format!("/fixture/tokres-warm-config/resolve/{commit}/tokenizer.json"),
            br#"{"version":"1.0"}"#.to_vec(),
        ),
        (
            format!("/fixture/tokres-warm-config/resolve/{commit}/config.json"),
            br#"{"model_type":"deepseek_v3"}"#.to_vec(),
        ),
    ]));
    let cache = tempfile::tempdir().unwrap();
    let resolver =
        NativeOnlineTokenizerSourceResolver::new(fetcher.clone(), cache.path().to_path_buf());
    let resolved = resolver
        .resolve("fixture/tokres-warm-config", "locked", false)
        .unwrap();
    let config = Path::new(&resolved).join("config.json");
    std::fs::remove_file(&config).unwrap();

    assert!(
        resolver
            .resolve_offline("fixture/tokres-warm-config", "locked", None)
            .is_err(),
        "offline reuse must reject a cache whose required config was lost"
    );
    resolver
        .resolve("fixture/tokres-warm-config", "locked", false)
        .expect("online reuse reacquires the incomplete cache");
    assert!(config.is_file());
    assert_eq!(fetcher.requested("config.json"), 2);
}

#[test]
fn hostile_sibling_name_fails_closed() {
    if ran_in_mock_hub_child(concat!(
        module_path!(),
        "::",
        stringify!(hostile_sibling_name_fails_closed)
    )) {
        return;
    }
    let commit = "e".repeat(40);
    let fetcher = Arc::new(RoutedHubFetcher::new(vec![(
        "/api/models/fixture/tokres-hostile/revision/locked".into(),
        revision_metadata(&commit, &["tokenizer.json", "../../escape/tokenizer.json"]),
    )]));
    let cache = tempfile::tempdir().unwrap();
    let resolver =
        NativeOnlineTokenizerSourceResolver::new(fetcher.clone(), cache.path().to_path_buf());
    let error = resolver
        .resolve("fixture/tokres-hostile", "locked", false)
        .expect_err("a traversal sibling name must be refused");
    assert!(format!("{error:#}").contains("unsafe tokenizer file name"));
    assert!(!cache.path().join("escape").exists());
}

#[test]
fn resolved_directory_without_tokenizer_json_is_rejected() {
    // The shared guard both online resolvers call: a resolved directory that
    // has no `tokenizer.json` (a custom-code repo whose config-only files
    // downloaded successfully) is rejected before it reaches `load_local_tokenizer`,
    // where it would otherwise surface a bare "No such file" error.
    let directory = tempfile::tempdir().unwrap();
    let error = ensure_native_tokenizer_loadable("moonshotai/Kimi-K2", directory.path())
        .expect_err("a directory without tokenizer.json must be rejected");
    let message = format!("{error:#}");
    assert!(message.contains("Kimi-K2"));
    assert!(message.contains("--use-server-token-count"));

    // A directory that DOES contain tokenizer.json passes the guard.
    std::fs::write(directory.path().join("tokenizer.json"), b"{}").unwrap();
    ensure_native_tokenizer_loadable("moonshotai/Kimi-K2", directory.path())
        .expect("a directory with tokenizer.json is natively loadable");
}

#[test]
fn resolved_directory_with_tiktoken_model_is_natively_loadable() {
    // A Kimi/Qwen-class repo ships a `tiktoken.model` BPE vocab instead of a
    // `tokenizer.json`. The guard must accept it so the native tiktoken loader
    // runs, rather than firing the actionable remote-code error.
    let directory = tempfile::tempdir().unwrap();
    std::fs::write(directory.path().join("tiktoken.model"), b"AAAA 0\n").unwrap();
    ensure_native_tokenizer_loadable("moonshotai/Kimi-K2", directory.path())
        .expect("a directory with tiktoken.model is natively loadable");

    // `tokenizer.model` (Llama-3 / some Qwen) and `*.tiktoken` (older Qwen)
    // are equally acceptable.
    let alt = tempfile::tempdir().unwrap();
    std::fs::write(alt.path().join("tokenizer.model"), b"AAAA 0\n").unwrap();
    ensure_native_tokenizer_loadable("Qwen/Qwen", alt.path()).unwrap();
}

/// A local directory that declares `auto_map.AutoTokenizer` custom code is
/// substituted by the native tokenizer exactly like a Hub repository is, so it
/// must warn too. Python executes the declared class for a local path as well
/// (`AutoTokenizer.from_pretrained(path, trust_remote_code=...)`), so staying
/// silent here would hide a token-count divergence.
#[test]
fn local_directory_declaring_custom_tokenizer_code_warns() {
    let directory = tempfile::tempdir().unwrap();
    std::fs::write(
        directory.path().join("tokenizer_config.json"),
        br#"{"auto_map":{"AutoTokenizer":["tokenization_kimi.TikTokenTokenizer",null]}}"#,
    )
    .unwrap();
    std::fs::write(directory.path().join("tokenizer.json"), b"{}").unwrap();
    let name = directory.path().to_str().unwrap().to_owned();

    let cache = tempfile::tempdir().unwrap();
    let resolver = NativeOnlineTokenizerSourceResolver::new(
        Arc::new(FixtureFetcher::default()),
        cache.path().to_path_buf(),
    );
    let (resolved, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
        resolver.resolve_source_with(&name, "main", true, None)
    });
    let resolved = resolved.expect("a local directory resolves without Hub IO");
    assert_eq!(resolved.source, name);
    assert!(resolved.repository.is_none());
    assert!(
        logs.contains("declares custom tokenizer code"),
        "logs: {logs}"
    );
    assert!(logs.contains("TikTokenTokenizer"), "logs: {logs}");
    assert!(logs.contains("trust_remote_code=true"), "logs: {logs}");

    // The controller-facing resolver short-circuits the same local path, so it
    // must warn identically.
    let (resolved, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
        HfHubOnlineTokenizerSourceResolver::default().resolve_source(&name, "main", false)
    });
    assert_eq!(resolved.expect("local dir resolves").source, name);
    assert!(
        logs.contains("declares custom tokenizer code"),
        "logs: {logs}"
    );
    assert!(
        logs.contains("Python implementation refuses"),
        "logs: {logs}"
    );
}

/// A local directory with no declared custom code must stay silent: the
/// warning is about a real substitution, not about local paths in general.
#[test]
fn local_directory_without_custom_code_emits_no_substitution_warning() {
    let directory = tempfile::tempdir().unwrap();
    std::fs::write(directory.path().join("tokenizer.json"), b"{}").unwrap();
    let name = directory.path().to_str().unwrap().to_owned();
    let cache = tempfile::tempdir().unwrap();
    let resolver = NativeOnlineTokenizerSourceResolver::new(
        Arc::new(FixtureFetcher::default()),
        cache.path().to_path_buf(),
    );
    let (resolved, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
        resolver.resolve_source_with(&name, "main", true, None)
    });
    resolved.expect("a local directory resolves without Hub IO");
    assert!(
        !logs.contains("declares custom tokenizer code"),
        "logs: {logs}"
    );
}

/// Run one `AIPERF_RESOLVED_TOKENIZERS`-sensitive assertion in a fresh
/// process. `resolve_from_controller` reads that process-global variable,
/// and these four tests each install a different value for it; on parallel
/// libtest threads they raced (a sibling's value was observed instead of
/// this test's), so the assertion runs in its own process with the variable
/// cleared first. Returns `true` in the parent, which then stops.
fn ran_in_resolved_tokenizers_child(test: &str) -> bool {
    crate::runtime::test_isolation::ran_in_child(
        test,
        &[(
            aiperf_core::model::distributed::RESOLVED_TOKENIZERS_ENV,
            None,
        )],
    )
}

#[test]
fn resolve_from_controller_returns_none_when_env_absent() {
    if ran_in_resolved_tokenizers_child(concat!(
        module_path!(),
        "::",
        stringify!(resolve_from_controller_returns_none_when_env_absent)
    )) {
        return;
    }
    // SAFETY: this test runs in its own child process (ran_in_child), so
    // the process-global environment is not shared with any other test.
    unsafe { std::env::remove_var("AIPERF_RESOLVED_TOKENIZERS") };
    assert!(resolve_from_controller("any/model").is_none());
}

#[test]
fn resolve_from_controller_returns_path_when_present() {
    if ran_in_resolved_tokenizers_child(concat!(
        module_path!(),
        "::",
        stringify!(resolve_from_controller_returns_path_when_present)
    )) {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("tokenizer.json"), b"{}").unwrap();
    let path_str = dir.path().to_str().unwrap().to_owned();
    let json = serde_json::json!({"some-org/some-model": &path_str}).to_string();
    // SAFETY: this test runs in its own child process (ran_in_child); the
    // process-global environment is not shared with any other test.
    unsafe {
        let prior = std::env::var("AIPERF_RESOLVED_TOKENIZERS").ok();
        std::env::set_var("AIPERF_RESOLVED_TOKENIZERS", json);
        let result = resolve_from_controller("some-org/some-model");
        assert_eq!(result.unwrap().unwrap(), path_str);
        match prior {
            Some(value) => std::env::set_var("AIPERF_RESOLVED_TOKENIZERS", value),
            None => std::env::remove_var("AIPERF_RESOLVED_TOKENIZERS"),
        }
    }
}

#[test]
fn resolve_from_controller_errors_when_path_does_not_exist() {
    if ran_in_resolved_tokenizers_child(concat!(
        module_path!(),
        "::",
        stringify!(resolve_from_controller_errors_when_path_does_not_exist)
    )) {
        return;
    }
    let json = r#"{"some-org/some-model":"/no/such/path"}"#;
    // SAFETY: this test runs in its own child process (ran_in_child); the
    // process-global environment is not shared with any other test.
    unsafe {
        let prior = std::env::var("AIPERF_RESOLVED_TOKENIZERS").ok();
        std::env::set_var("AIPERF_RESOLVED_TOKENIZERS", json);
        let result = resolve_from_controller("some-org/some-model");
        let err = result.unwrap().unwrap_err();
        assert!(
            err.to_string().contains("/no/such/path"),
            "error should name the missing path: {err}"
        );
        match prior {
            Some(value) => std::env::set_var("AIPERF_RESOLVED_TOKENIZERS", value),
            None => std::env::remove_var("AIPERF_RESOLVED_TOKENIZERS"),
        }
    }
}

#[test]
fn resolve_from_controller_returns_none_for_unknown_name() {
    if ran_in_resolved_tokenizers_child(concat!(
        module_path!(),
        "::",
        stringify!(resolve_from_controller_returns_none_for_unknown_name)
    )) {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("tokenizer.json"), b"{}").unwrap();
    let json = serde_json::json!({"some-org/some-model": dir.path().to_str().unwrap()}).to_string();
    // SAFETY: this test runs in its own child process (ran_in_child); the
    // process-global environment is not shared with any other test.
    unsafe {
        let prior = std::env::var("AIPERF_RESOLVED_TOKENIZERS").ok();
        std::env::set_var("AIPERF_RESOLVED_TOKENIZERS", json);
        assert!(resolve_from_controller("other-org/other-model").is_none());
        match prior {
            Some(value) => std::env::set_var("AIPERF_RESOLVED_TOKENIZERS", value),
            None => std::env::remove_var("AIPERF_RESOLVED_TOKENIZERS"),
        }
    }
}

/// A hooks double whose only meaningful seam is the controller-shipped
/// tokenizer directory. Every other method is the inert default a
/// non-distributed process would see.
///
/// Gated on `distributed` for the same reason the seam it exercises is:
/// `controller_shipped_directory` compiles to `None` without the feature, so a
/// build without it cannot satisfy the assertion.
#[cfg(feature = "distributed")]
#[derive(Debug, Default)]
struct ShippedTokenizerHooks {
    /// Authored tokenizer name to what the controller handed this worker
    /// group for it. Mutable so one child process (the hooks slot is
    /// process-global and set once) can walk several controller signals.
    bundles: std::sync::Mutex<BTreeMap<String, ShippedTokenizer>>,
}

/// One authored name's controller handoff in [`ShippedTokenizerHooks`].
#[cfg(feature = "distributed")]
#[derive(Clone, Debug, Default)]
struct ShippedTokenizer {
    /// The landed bundle directory.
    directory: Option<std::path::PathBuf>,
    /// The repository a tokenizer-ready signal's `bundles` named.
    repository: Option<String>,
    /// The signal's `name_or_path` decision; `None` is a frame without one.
    name_or_path: Option<Option<String>>,
}

#[cfg(feature = "distributed")]
impl ShippedTokenizerHooks {
    /// Install a fresh double as this process's distributed hooks and return
    /// a handle for staging controller signals.
    fn install() -> std::sync::Arc<Self> {
        let hooks = std::sync::Arc::new(Self::default());
        crate::kernel::distributed_hooks::set_global_distributed_hooks(hooks.clone());
        hooks
    }

    fn ship(&self, name: &str, tokenizer: ShippedTokenizer) {
        self.bundles
            .lock()
            .unwrap()
            .insert(name.to_owned(), tokenizer);
    }

    fn shipped(&self, name: &str) -> Option<ShippedTokenizer> {
        self.bundles.lock().unwrap().get(name).cloned()
    }
}

#[cfg(feature = "distributed")]
#[async_trait::async_trait(?Send)]
impl crate::kernel::distributed_hooks::DistributedExecutionHooks for ShippedTokenizerHooks {
    async fn ship_artifacts_if_enabled(
        &self,
        _worker_group_dir: &std::path::Path,
        _artifacts: &aiperf_core::protocol::protocol_dto::ArtifactSpec,
        _additional_relatives: &[std::path::PathBuf],
    ) -> anyhow::Result<()> {
        Ok(())
    }

    fn records_shipper_from_env(
        &self,
    ) -> anyhow::Result<Option<Box<dyn crate::kernel::distributed_hooks::DistributedRecordsShipper>>>
    {
        Ok(None)
    }

    fn worker_group_live_sink_from_env(
        &self,
        _benchmark_id: &str,
    ) -> anyhow::Result<
        Option<
            std::sync::Arc<dyn crate::kernel::distributed_hooks::DistributedWorkerGroupLiveSink>,
        >,
    > {
        Ok(None)
    }

    fn controller_resolved_tokenizer_repository(&self, name: &str) -> Option<String> {
        self.shipped(name)?.repository
    }

    fn controller_tokenizer_name_or_path(&self, name: &str) -> Option<Option<String>> {
        self.shipped(name)?.name_or_path
    }

    fn controller_shipped_tokenizer_directory(&self, name: &str) -> Option<String> {
        Some(self.shipped(name)?.directory?.to_str()?.to_owned())
    }

    async fn await_controller_phase_advance(&self, _phase: &str) -> anyhow::Result<()> {
        Ok(())
    }

    async fn send_controller_phase_signal(
        &self,
        _phase: &str,
        _signal: crate::kernel::distributed_hooks::WorkerGroupPhaseSignal,
    ) -> anyhow::Result<()> {
        Ok(())
    }

    #[cfg(feature = "distributed")]
    async fn connect_credit_work_source(
        &self,
        _worker_slots: u32,
    ) -> anyhow::Result<
        Option<std::rc::Rc<dyn aiperf_workloads::scheduling::credit_work::CreditWorkSource>>,
    > {
        Ok(None)
    }
}

/// A cross-host controller ships the resolved tokenizer files instead of a
/// path, so the worker group's resolver must load the landed directory rather
/// than reach the Hub. This is the seam that lets an air-gapped or gated-repo
/// worker pod tokenize at all.
#[cfg(feature = "distributed")]
#[test]
fn resolve_from_controller_uses_the_controller_shipped_tokenizer_directory() {
    if crate::runtime::test_isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(resolve_from_controller_uses_the_controller_shipped_tokenizer_directory)
        ),
        &[(
            aiperf_core::model::distributed::RESOLVED_TOKENIZERS_ENV,
            None,
        )],
    ) {
        return;
    }
    let directory = tempfile::tempdir().unwrap();
    std::fs::write(directory.path().join("tokenizer.json"), b"{}").unwrap();
    ShippedTokenizerHooks::install().ship(
        "some-org/some-model",
        ShippedTokenizer {
            directory: Some(directory.path().to_path_buf()),
            ..ShippedTokenizer::default()
        },
    );
    // No same-host env var: the shipped bundle is the only controller input.
    assert_eq!(
        resolve_from_controller("some-org/some-model")
            .expect("the shipped bundle resolves")
            .expect("the landed directory exists"),
        directory.path().to_str().unwrap()
    );
    // A name the controller shipped nothing for stays unresolved, so the
    // ordinary Hub path still applies to it.
    assert!(resolve_from_controller("other-org/other-model").is_none());
}

/// A window the user authored survives a locking scenario even when it
/// equals the phase default: `resolve` already honored the explicit pair
/// and folded 0.25/0.75 into `cfg`, so re-deriving "unauthored" from the
/// value replays the scenario's 0.0/1.0 and discards the flags.
#[test]
fn an_explicitly_authored_default_window_survives_a_locking_scenario() {
    let cfg = aiperf_core::config::model::config::BenchmarkConfig {
        scenario: Some("inferencex-agentx-mvp".to_string()),
        trajectory_start_min_ratio: Some(0.25),
        trajectory_start_max_ratio: Some(0.75),
        ..Default::default()
    };
    assert_eq!(
        super::materialized_trajectory_window(&cfg).expect("a valid window resolves"),
        (0.25, 0.75)
    );
}

/// The direct-request boundary requires both bounds non-null, and this
/// check is their out-of-range gate on the legacy arm: an out-of-range
/// bound must be refused, not turned into a `t*` past the end of the
/// trace.
#[test]
fn an_out_of_range_config_window_is_refused_on_the_legacy_arm() {
    let cfg = aiperf_core::config::model::config::BenchmarkConfig {
        trajectory_start_min_ratio: Some(5.0),
        ..Default::default()
    };
    let error = super::materialized_trajectory_window(&cfg).expect_err("5.0 must be refused");
    assert!(
        error.to_string().contains("trajectory_start_min_ratio"),
        "{error}"
    );
}

/// The legacy AgentX arm replays the materialized window verbatim and
/// refuses a run whose bounds never resolved (the materializer owns the
/// authored → scenario-lock → default resolution).
#[test]
fn materialized_trajectory_window_requires_materialized_bounds() {
    let cfg = aiperf_core::config::model::config::BenchmarkConfig {
        trajectory_start_min_ratio: Some(0.1),
        trajectory_start_max_ratio: None,
        ..Default::default()
    };
    let error = super::materialized_trajectory_window(&cfg)
        .expect_err("a half-materialized window must be refused");
    assert!(
        error.to_string().contains("trajectory_start_max_ratio"),
        "{error}"
    );
}

/// A transport whose native execution resolves to `None` and that has no
/// registered alternate execution must be rejected with fixed wording: the
/// message is asserted verbatim below, so a plugin without an alternate
/// execution reports a stable, user-visible rejection.
#[test]
fn missing_alternate_execution_rejects_with_named_transport() {
    let error = super::require_alternate_execution_error("test_plugin", "scheduled");
    assert_eq!(
        error.to_string(),
        "transport \"test_plugin\" does not support the scheduled workload"
    );
}

#[test]
fn oracle_public_weka_backfilled_entries_preserve_all_393_traces() {
    for (sentinel, max_conversations, expected) in [
        (Some(false), None, 393),
        (Some(true), None, 100),
        (None, None, 100),
        (Some(false), Some(150), 150),
    ] {
        let mut descriptor = serde_json::json!({
            "type": "public",
            "name": "semianalysis_cc_traces_weka_062126",
            "format": "weka_trace",
            "entries": 100,
            "source": {
                "type": "hugging_face",
                "dataset": "semianalysisai/cc-traces-weka-062126",
                "subset": "default",
                "split": "train"
            }
        });
        if let Some(explicit) = sentinel {
            descriptor["entries_explicit"] = serde_json::json!(explicit);
        }
        let (source, _) =
            super::legacy_weka_source(&serde_json::value::to_raw_value(&descriptor).unwrap())
                .unwrap();
        let super::LegacyWekaSource::HuggingFace { entries, .. } = source else {
            panic!("expected HF source");
        };
        // Feed the resolved descriptor cap through the same post-decode
        // selection used by HF, without network or tokenizer dependencies.
        let documents = (0..393).map(|index| {
            serde_json::value::to_raw_value(&serde_json::json!({
                "id": format!("trace-{index}"),
                "models": ["m"],
                "block_size": 4,
                "hash_id_scope": "local",
                "requests": [{"type": "n", "t": 0, "model": "m", "in": 4, "out": 1, "hash_ids": [1]}]
            })).unwrap()
        }).collect();
        let (traces, _) = aiperf_workloads::agentx::loader::load_weka_traces_from_documents(
            documents,
            "public WEKA regression fixture",
            entries.or(max_conversations),
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(traces.len(), expected, "entries_explicit={sentinel:?}");
        assert_eq!(traces.last().unwrap().0, format!("trace-{}", expected - 1));
    }
}

#[test]
fn legacy_weka_file_source_preserves_the_local_path() {
    let (source, prompt_corpus) = super::legacy_weka_source(
        &serde_json::value::to_raw_value(&serde_json::json!({
            "type": "file",
            "path": "/tmp/weka.json",
            "format": "weka_trace",
            "entries": 100,
            "sampling": "sequential"
        }))
        .unwrap(),
    )
    .expect("a local WEKA file descriptor is supported");

    assert!(matches!(
        source,
        super::LegacyWekaSource::File {
            path,
            records: None,
            entries: Some(100),
            ..
        } if path.as_deref() == Some(std::path::Path::new("/tmp/weka.json"))
    ));
    assert_eq!(prompt_corpus, None);
}

#[test]
fn legacy_weka_source_surfaces_the_authored_prompt_corpus() {
    let (file_source, file_corpus) = super::legacy_weka_source(
        &serde_json::value::to_raw_value(&serde_json::json!({
            "type": "file",
            "path": "/tmp/weka.json",
            "format": "weka_trace",
            "sampling": "sequential",
            "prompts": {"corpus": "sonnet"}
        }))
        .unwrap(),
    )
    .expect("a local WEKA file descriptor with an authored corpus is supported");
    assert!(matches!(file_source, super::LegacyWekaSource::File { .. }));
    assert_eq!(file_corpus.as_deref(), Some("sonnet"));

    let (public_source, public_corpus) = super::legacy_weka_source(
        &serde_json::value::to_raw_value(&serde_json::json!({
            "type": "public",
            "name": "weka_cc_traces_062126",
            "format": "weka_trace",
            "sampling": "sequential",
            "source": {
                "type": "hugging_face",
                "dataset": "semianalysisai/cc-traces-weka-062126",
                "subset": "default",
                "split": "train"
            },
            "prompts": {"corpus": "coding"}
        }))
        .unwrap(),
    )
    .expect("a public WEKA descriptor with an authored corpus is supported");
    assert!(matches!(
        public_source,
        super::LegacyWekaSource::HuggingFace { .. }
    ));
    assert_eq!(public_corpus.as_deref(), Some("coding"));
}

/// The absent/explicit coding default must stay byte-identical to the
/// unconditional build, and both spellings must derive the
/// oracle's coding hash-id RNG namespace seed (pinned ai-dynamo/aiperf @
/// 62510dc2b; oracle-confirmed
/// value at root seed 42).
#[test]
fn legacy_weka_corpus_defaults_to_the_coding_corpus() {
    let tokenizer = aiperf_core::tokenizers::TiktokenTokenizer::builtin();
    let (absent_corpus, absent_seed) = super::legacy_weka_corpus(None, &tokenizer, 42)
        .expect("an absent prompt corpus selects the coding default");
    let (coding_corpus, coding_seed) = super::legacy_weka_corpus(Some("coding"), &tokenizer, 42)
        .expect("an explicit coding corpus is supported");
    let direct = aiperf_workloads::dataset::synthesis::coding::build_coding_corpus(&tokenizer, 42)
        .expect("coding corpus");

    assert_eq!(absent_corpus, direct);
    assert_eq!(coding_corpus, direct);
    assert_eq!(absent_seed, 5261745454011363258);
    assert_eq!(coding_seed, absent_seed);
}

/// Oracle parity for the authored non-default corpus: the
/// sonnet selection must reproduce the pinned oracle's
/// `PromptGenerator._tokenized_corpus` and its `dataset.prompt.corpus`
/// hash-id RNG namespace seed, and `CorpusTokenSynth` block/tail draws over that
/// corpus must equal the oracle weka loader's `_decode_block_tokens`
/// and `sample_partial_tail_tokens` draws. Goldens captured from the
/// pinned oracle (ai-dynamo/aiperf @ 62510dc2b) at root seed 42 with the
/// builtin o200k tokenizer.
#[test]
fn legacy_weka_corpus_sonnet_matches_the_oracle() {
    use aiperf_workloads::agentx::synth::TokenSynth;
    use sha2::{Digest, Sha256};

    let tokenizer = aiperf_core::tokenizers::TiktokenTokenizer::builtin();
    let (corpus, hash_base_seed) = super::legacy_weka_corpus(Some("sonnet"), &tokenizer, 42)
        .expect("an authored sonnet corpus is supported");

    assert_eq!(hash_base_seed, 10558974911300946294);
    assert_eq!(corpus.len(), 1138441, "oracle sonnet corpus length");
    assert_eq!(
        &corpus[..40],
        &[
            27022, 83263, 28195, 50, 220, 16, 7217, 8119, 302, 43509, 581, 16414, 7064, 4569,
            42469, 4780, 1371, 23103, 3572, 3779, 1076, 3072, 472, 290, 428, 19629, 1757, 656,
            1058, 37275, 618, 7792, 33584, 77689, 3572, 16387, 1232, 8197, 3072, 65865
        ],
        "oracle sonnet corpus prefix"
    );
    assert_eq!(
        &corpus[100000..100020],
        &[
            7068, 357, 6284, 2891, 290, 6391, 75151, 1483, 9167, 1608, 2804, 4252, 6835, 481,
            44823, 132824, 7068, 7857, 316, 17886
        ],
        "oracle sonnet corpus mid"
    );
    assert_eq!(
        &corpus[corpus.len() - 20..],
        &[
            17, 80962, 1043, 4165, 316, 398, 3837, 365, 1919, 1043, 42300, 125152, 316, 7240, 627,
            20525, 326, 625, 413, 6177
        ],
        "oracle sonnet corpus tail"
    );
    let mut hasher = Sha256::new();
    for token in &corpus {
        hasher.update(token.to_le_bytes());
    }
    assert_eq!(
        format!("{:x}", hasher.finalize()),
        "f379b397de451dfcbb98f1a46edf6e16fc28e465494ec37b76f7717397730f90",
        "oracle sonnet corpus sha256 over little-endian u32 tokens"
    );

    let mut synth = aiperf_workloads::agentx::corpus::CorpusTokenSynth::new(
        corpus,
        64,
        hash_base_seed,
        "trace_golden",
        |_| String::new(),
    );
    assert_eq!(
        synth.decode_block_tokens(&[7, 1, 7, 3]),
        vec![
            2104, 326, 3006, 581, 402, 132267, 784, 178136, 6441, 41958, 61722, 623, 1058, 25707,
            4569, 738, 483, 5192, 8660, 1520, 765, 1761, 4614, 581, 8712, 2891, 581, 679, 326,
            1412, 581, 68368, 89059, 135659, 1043, 62827, 28032, 38871, 3072, 4454, 6626, 90880,
            2804, 96555, 18514, 168171, 1118, 14805, 290, 3656, 1771, 68, 2202, 132704, 15580,
            55390, 631, 415, 4290, 258, 1986, 35552, 290, 54483, 326, 123913, 4194, 261, 8473, 306,
            8851, 326, 7226, 1644, 3613, 2006, 6948, 261, 8473, 306, 6461, 454, 74901, 5124, 306,
            326, 123913, 4194, 35197, 9187, 355, 19044, 328, 35061, 382, 10542, 3518, 326, 722,
            290, 9510, 566, 2461, 4194, 37038, 51272, 63714, 1277, 1232, 62992, 3189, 326, 67628,
            869, 12240, 9187, 20499, 195328, 9187, 326, 195328, 20499, 54554, 146571, 621, 625,
            14360, 357, 2104, 326, 3006, 581, 402, 132267, 784, 178136, 6441, 41958, 61722, 623,
            1058, 25707, 4569, 738, 483, 5192, 8660, 1520, 765, 1761, 4614, 581, 8712, 2891, 581,
            679, 326, 1412, 581, 68368, 89059, 135659, 1043, 62827, 28032, 38871, 3072, 4454, 6626,
            90880, 2804, 96555, 18514, 168171, 1118, 14805, 290, 3656, 1771, 68, 2202, 132704,
            15580, 55390, 631, 415, 4290, 258, 1986, 35552, 290, 54483, 1632, 810, 634, 1803, 357,
            939, 190982, 39476, 23135, 336, 4368, 7918, 35595, 532, 105457, 65865, 11728, 302, 261,
            11531, 328, 665, 815, 4296, 2242, 357, 1921, 54979, 813, 3006, 1917, 336, 4368, 6178,
            1099, 54, 28741, 306, 634, 2615, 357, 2411, 12604, 481, 1921, 665, 815, 3006, 668,
            1917, 117773, 27724, 10069, 357, 679, 860, 945, 32884, 1572, 261, 12607, 503, 448,
            30633
        ],
        "oracle block draws over the sonnet corpus (hash_ids [7,1,7,3], block_size 64)"
    );
    assert_eq!(
        synth.sample_partial_tail_tokens(17, "seed-x"),
        vec![
            61862, 831, 3375, 13342, 91296, 1808, 3063, 498, 5792, 1934, 71037, 15273, 325, 8147,
            1032, 1511, 42085
        ],
        "oracle partial tail draw over the sonnet corpus"
    );
}

/// The oracle has no tokenized random corpus for weka reconstruction
/// (pinned ai-dynamo/aiperf @ 62510dc2b;
/// its loader then raises `ValueError: empty range for randrange()`), and it
/// rejects an unknown corpus name at config validation
/// — both fail closed at lowering here.
#[test]
fn legacy_weka_corpus_rejects_random_and_unknown_corpora() {
    let tokenizer = aiperf_core::tokenizers::TiktokenTokenizer::builtin();

    let random_error = super::legacy_weka_corpus(Some("random"), &tokenizer, 42)
        .expect_err("the random corpus has no tokenized content for weka synthesis");
    assert!(
        random_error
            .to_string()
            .contains("prompt corpus \"random\" is unsupported on weka agentic replay"),
        "{random_error}"
    );

    let unknown_error = super::legacy_weka_corpus(Some("bogus"), &tokenizer, 42)
        .expect_err("an unknown corpus name must fail closed");
    assert_eq!(
        unknown_error.to_string(),
        "unknown prompt corpus \"bogus\"; expected sonnet, coding, or random"
    );
}

#[test]
fn legacy_weka_raw_records_preserve_wide_hash_tokens() {
    let raw = serde_json::value::RawValue::from_string(
        r#"{"type":"file","format":"weka_trace","records":{"hash_ids":[18446744073709551616]}}"#
            .to_string(),
    )
    .expect("test JSON is valid");
    let records = super::legacy_weka_raw_records(&raw)
        .expect("records decode")
        .expect("records are present");
    assert!(records.get().contains("18446744073709551616"));
}

#[test]
fn legacy_weka_file_source_rejects_zero_entries_and_nonsequential_sampling() {
    for dataset in [
        serde_json::json!({
            "type": "file",
            "path": "/tmp/weka.json",
            "format": "weka_trace",
            "entries": 0
        }),
        serde_json::json!({
            "type": "file",
            "path": "/tmp/weka.json",
            "format": "weka_trace",
            "sampling": "random"
        }),
    ] {
        let raw = RawValue::from_string(dataset.to_string()).expect("valid raw fixture");
        assert!(
            super::legacy_weka_source(&raw).is_err(),
            "invalid legacy selection policy must be refused"
        );
    }
}

/// Capture the actual scheduled endpoint body, not an AgenticReplayConfig
/// projection: this witnesses lowering -> prepared metadata -> phase builder
/// -> warmup handoff -> resumed scheduler dispatch.
type TargetTurnBodies = Vec<(usize, Value)>;

struct TargetWireDispatcher {
    clock: std::rc::Rc<dyn aiperf_core::clock::Clock>,
    seen: std::cell::RefCell<TargetTurnBodies>,
}

#[async_trait(?Send)]
impl aiperf_workloads::scheduling::scheduled::TurnDispatcher for TargetWireDispatcher {
    async fn dispatch_turn(
        &self,
        turn: aiperf_core::dispatch::turn::TurnToSend,
        observer: &dyn aiperf_core::model::exchange::dispatch::RequestObserver,
        on_first_token: &dyn Fn(i64),
    ) -> Result<aiperf_core::model::exchange::measure::TurnDispatchOutcome> {
        use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
        let start_ns = self.clock.now_ns();
        let wire = turn
            .request_body
            .as_ref()
            .expect("prepared chat body")
            .to_wire()?;
        self.seen
            .borrow_mut()
            .push((turn.turn_index, serde_json::from_slice(&wire)?));
        observer.on_admit(turn.uuid, start_ns, 0);
        self.clock.clone().sleep(1_000_000).await;
        on_first_token(1_000_000);
        observer.on_token(turn.uuid, self.clock.now_ns());
        observer.on_terminal(turn.uuid, ReplayTerminalStatus::Completed);
        Ok(aiperf_core::model::exchange::measure::TurnDispatchOutcome {
            completion_error:
                aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
            chat_capture: None,
            start_ns,
            end_ns: self.clock.now_ns(),
            last_content_ns: Some(self.clock.now_ns()),
            terminal: ReplayTerminalStatus::Completed,
            response_text: "reply".into(),
            model_response: Default::default(),
            prompt_tokens: None,
            completion_tokens: None,
            http: Default::default(),
        })
    }
}

struct TargetPhaseObserver {
    capture: std::rc::Rc<TargetWireDispatcher>,
    completed: std::cell::RefCell<Vec<TargetTurnBodies>>,
}
impl aiperf_workloads::timing::PhaseObserver for TargetPhaseObserver {
    fn on_phase_start(
        &self,
        _: &aiperf_workloads::timing::PhaseConfig,
        _: aiperf_workloads::timing::PhaseStats,
    ) {
    }
    fn on_progress(&self, _: aiperf_workloads::timing::PhaseStats) {}
    fn on_sending_complete(&self, _: aiperf_workloads::timing::PhaseStats) {}
    fn on_phase_complete(
        &self,
        _: aiperf_workloads::timing::PhaseStats,
        _: Option<aiperf_workloads::timing::PhaseBranchStats>,
    ) {
        self.completed
            .borrow_mut()
            .push(std::mem::take(&mut *self.capture.seen.borrow_mut()));
    }
}

#[test]
fn legacy_lowering_refuses_an_authored_fixed_schedule() {
    // A protocol-v2 producer can author `fixed_schedule` directly, bypassing
    // the CLI promotion probe. The legacy lane engine must not silently
    // execute the recorded schedule as agentic lanes.
    let mut run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
    run.cfg
        .runtime
        .get_or_insert_with(Default::default)
        .dispatch = Some(aiperf_core::config::model::DispatchMode::Centralized);
    let context = crate::runtime::graph_cycle_fixtures::context();
    let workload: GraphWorkloadConfigV2 = serde_json::from_value(serde_json::json!({
        "worker_count": 1,
        "replay_engine": "trajectory",
        "tokenizer": {"name": "builtin"},
        "dataset": {
            "type": "file", "format": "weka_trace", "sampling": "sequential",
            "prompts": {"corpus": "sonnet"},
            "synthesis": {
                "speedup_ratio": 1.0, "prefix_len_multiplier": 1.0,
                "prefix_root_multiplier": 1, "prompt_len_multiplier": 1.0,
                "output_len_multiplier": 1.0
            },
            "records": {
                "id": "policy-root", "models": ["model"], "block_size": 8, "hash_id_scope": "local",
                "requests": [
                    {"t": 0.0, "type": "n", "model": "model", "in": 16, "out": 1, "hash_ids": [1,2], "api_time": 0.001}
                ]
            }
        },
        "phases": [{"type": "fixed_schedule", "name": "profiling", "kind": "profiling",
                    "exclude_from_results": false, "auto_offset": true}]
    }))
    .unwrap();
    let error = match lower_legacy_agentic::<NativeStaticAccuracyPlan, NativeWorkloadPlanExtension>(
        &run,
        context.lowering_context(),
        &workload,
        &NativeOnlineTokenizerSourceResolver::default(),
    ) {
        Ok(_) => panic!("legacy lowering must refuse an authored fixed schedule"),
        Err(error) => error,
    };
    assert!(
        error
            .to_string()
            .contains("cannot honor an authored fixed_schedule phase"),
        "{error}"
    );
}

#[test]
fn legacy_lowering_ignore_trace_delays_suppresses_turn_timing_and_uses_legacy_lanes() {
    // Direct protocol-v2 lowering must apply the same oracle policy as CLI
    // admission: every reconstructed turn loses all three timing fields, and
    // the timestamp-less corpus still produces its turn-count warmup/profile
    // lane instead of failing with an empty t* selection.
    let mut run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
    run.cfg
        .runtime
        .get_or_insert_with(Default::default)
        .dispatch = Some(aiperf_core::config::model::DispatchMode::Centralized);
    run.cfg.ignore_trace_delays = true;
    // Direct protocol-v2 inputs carry the materialized trajectory window.
    // Pin k=0 so the assertions witness turn 0 warming and turn 1 resuming.
    run.cfg.trajectory_start_min_ratio = Some(0.0);
    run.cfg.trajectory_start_max_ratio = Some(0.0);
    let context = crate::runtime::graph_cycle_fixtures::context();
    let workload: GraphWorkloadConfigV2 = serde_json::from_value(serde_json::json!({
        "worker_count": 1,
        "replay_engine": "trajectory",
        "tokenizer": {"name": "builtin"},
        "dataset": {
            "type": "file", "format": "weka_trace", "sampling": "sequential",
            "prompts": {"corpus": "sonnet"},
            "synthesis": {
                "speedup_ratio": 1.0, "prefix_len_multiplier": 1.0,
                "prefix_root_multiplier": 1, "prompt_len_multiplier": 1.0,
                "output_len_multiplier": 1.0
            },
            "records": {
                "id": "policy-root", "models": ["model"], "block_size": 8, "hash_id_scope": "local",
                "requests": [
                    {"t": 0.0, "type": "n", "model": "model", "in": 16, "out": 1, "hash_ids": [1,2], "api_time": 0.001},
                    {"t": 0.01, "type": "n", "model": "model", "in": 24, "out": 1, "hash_ids": [1,2,3], "api_time": 0.001},
                    {"t": 0.02, "type": "n", "model": "model", "in": 32, "out": 1, "hash_ids": [1,2,3,4], "api_time": 0.001}
                ]
            }
        },
        "phases": [{"seamless": false, "type":"concurrency", "name":"profiling", "kind":"profiling", "exclude_from_results":false, "concurrency":1, "requests":2, "duration":0.025, "grace_period":0.0, "warmup_requests_per_lane":1}]
    }))
    .unwrap();
    let plan = lower_legacy_agentic::<NativeStaticAccuracyPlan, NativeWorkloadPlanExtension>(
        &run,
        context.lowering_context(),
        &workload,
        &NativeOnlineTokenizerSourceResolver::default(),
    )
    .expect("ordinary trajectory lowering accepts ignore-delays");
    let NativeDatasetPlan::PreparedLinear(prepared) = &plan.dataset else {
        panic!("legacy lowering must produce a prepared linear dataset");
    };
    for conversation in prepared.dataset.conversations() {
        for turn in &conversation.turns {
            assert_eq!(turn.timestamp_ms, None);
            assert_eq!(turn.delay_ms, None);
            assert_eq!(
                turn.recorded_outcome
                    .and_then(|outcome| outcome.duration_e2e_ms),
                None
            );
        }
    }
    for interval in prepared
        .agentic_trees
        .iter()
        .flat_map(|tree| &tree.recorded_intervals)
    {
        assert_eq!(interval.timestamp_ms, None);
        assert_eq!(interval.delay_ms, None);
        assert_eq!(interval.api_time_ms, None);
    }
    assert_eq!(prepared.agentic_lanes.lanes.len(), 1);
    let member = &prepared.agentic_lanes.lanes[0].members[0];
    assert_eq!(member.template_id, "policy-root");
    assert_eq!(member.next_turn_index, 1, "turn 0 warms; turn 1 profiles");
    assert_eq!(member.next_dispatch_offset_ms, 0.0);
}

#[test]
fn legacy_lowering_propagates_cache_bust_target_to_warmup_and_resumed_wire() {
    use aiperf_core::clock::Clock;
    use aiperf_core::clock::SimClock;
    use aiperf_core::clock::drive_sim;
    use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
    use std::rc::Rc;
    use {
        crate::phase::execute::dataset_build::PreparedNativeConversationSourceFactory,
        crate::phase::execute::dataset_build::build_native_scheduled_phase_plan_with_source_factory,
        crate::phase::execute::plan::native_scheduled_resources,
    };

    // Execute every policy even in a mutation proof, rather than stopping
    // before the independent system-suffix placement can be observed.
    let mut failures = Vec::new();
    for (name, target) in [
        ("first_turn_prefix", CacheBustTarget::FirstTurnPrefix),
        ("first_turn_suffix", CacheBustTarget::FirstTurnSuffix),
        ("system_prefix", CacheBustTarget::SystemPrefix),
        ("system_suffix", CacheBustTarget::SystemSuffix),
        ("none", CacheBustTarget::None),
    ] {
        let result = std::panic::catch_unwind(|| {
            let mut run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
            run.random_seed = Some(42);
            run.cfg
                .runtime
                .get_or_insert_with(Default::default)
                .dispatch = Some(aiperf_core::config::model::DispatchMode::Centralized);
            run.cfg.trajectory_start_min_ratio = Some(0.0);
            run.cfg.trajectory_start_max_ratio = Some(0.0);
            let context = crate::runtime::graph_cycle_fixtures::context();
            let workload: GraphWorkloadConfigV2 = serde_json::from_value(serde_json::json!({
            "worker_count": 1,
            "replay_engine": "trajectory",
            "tokenizer": {"name": "builtin"},
            "dataset": {
                "type": "file", "format": "weka_trace", "sampling": "sequential",
                "prompts": {"corpus": "sonnet"},
                "synthesis": {
                    "speedup_ratio": 1.0, "prefix_len_multiplier": 1.0,
                    "prefix_root_multiplier": 1, "prompt_len_multiplier": 1.0,
                    "output_len_multiplier": 1.0, "cache_bust_target": name
                },
                "records": {
                    "id": "policy-root", "models": ["model"], "block_size": 8, "hash_id_scope": "local",
                    "requests": [
                        {"t": 0.0, "type": "n", "model": "model", "in": 16, "out": 1, "hash_ids": [1,2], "api_time": 0.001},
                        {"t": 0.01, "type": "n", "model": "model", "in": 24, "out": 1, "hash_ids": [1,2,3], "api_time": 0.001},
                        {"t": 0.02, "type": "n", "model": "model", "in": 32, "out": 1, "hash_ids": [1,2,3,4], "api_time": 0.001}
                    ]
                }
            },
            "phases": [{"seamless": false, "type":"concurrency", "name":"profiling", "kind":"profiling", "exclude_from_results":false, "concurrency":1, "requests":2, "duration":0.025, "grace_period":0.0, "warmup_requests_per_lane":1}]
        })).unwrap();
            let lowered =
                lower_legacy_agentic::<NativeStaticAccuracyPlan, NativeWorkloadPlanExtension>(
                    &run,
                    context.lowering_context(),
                    &workload,
                    &NativeOnlineTokenizerSourceResolver::default(),
                )
                .unwrap();
            let NativeDatasetPlan::PreparedLinear(input) = &lowered.dataset else {
                panic!("unexpected test case")
            };
            assert_eq!(input.marker_target(), Some(target));
            assert!(input.skip_inputs_json);
            assert!(input.resident_endpoint_binding.is_some());
            let samplers =
                aiperf_workloads::dataset::SamplerRegistry::with_builtin_strategies().unwrap();
            let factory = PreparedNativeConversationSourceFactory {
                endpoint_resolver: input
                    .resident_endpoint_binding
                    .as_ref()
                    .unwrap()
                    .resolver()
                    .unwrap(),
                samplers: &samplers,
                materializer: Arc::new(aiperf_workloads::dataset::EndpointRequestMaterializer),
                defer_grpc_operations: false,
                ignore_trace_delays: false,
                end_conversation_on_truncation: false,
                cache_bust_media_uuids: false,
                worker_group_partition: None,
                whole_corpus_positions: false,
                run_sampler: aiperf_workloads::multiturn::RunScopedSampler::new(),
            };
            let shared = native_scheduled_resources(&lowered.phases);
            let clock = Rc::new(SimClock::new());
            let mut plans = Vec::new();
            for (index, phase) in lowered.phases.iter().enumerate() {
                let build = |policy| {
                    build_native_scheduled_phase_plan_with_source_factory(
                        index,
                        (index > 0).then_some(0),
                        lowered.authored_phase_indices[index],
                        phase,
                        false,
                        &input.full_view(),
                        "model",
                        input.default_output_tokens,
                        RngRoot::new(Some(42)),
                        RngRoot::new(Some(42)),
                        RngRoot::new(Some(42)),
                        &factory,
                        Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin()),
                        clock.clone(),
                        0,
                        &run.benchmark_id,
                        Path::new("."),
                        &["http://127.0.0.1:9".into()],
                        &shared,
                        None,
                        OnFailure::Continue,
                        policy,
                        None,
                        input.agentic_trees.clone(),
                        input.agentic_lanes.clone(),
                        input.warmup_handoff.clone(),
                        false,
                        0,
                        None,
                        aiperf_core::model::distributed::ModuloWorkerGroupPartition::direct(),
                        aiperf_workloads::scheduling::user_centric::UserCentricPhaseScope::single(),
                    )
                };
                // Root-only old archives cannot be classified by tree specs;
                // authored phase semantics must reject missing policy explicitly.
                let error = build(None)
                    .err()
                    .expect("agentic policy must be explicit")
                    .to_string();
                assert!(error.contains("agentic_cache_bust_target"), "{error}");
                plans.push(build(input.marker_target()).unwrap());
            }
            let dispatcher = Rc::new(TargetWireDispatcher {
                clock: clock.clone(),
                seen: Default::default(),
            });
            let observer = Rc::new(TargetPhaseObserver {
                capture: dispatcher.clone(),
                completed: Default::default(),
            });
            let phase_capture = observer.clone();
            let clock_dyn: Rc<dyn Clock> = clock.clone();
            let outcome = drive_sim(clock, move |_| async move {
                aiperf_workloads::scheduled_phase::runtime::run_scheduled_phases(
                    plans,
                    clock_dyn,
                    dispatcher,
                    observer,
                    aiperf_results::metrics::native_report_observer_factory(),
                )
                .await
                .unwrap();
            });
            assert!(!outcome.deadlocked, "{name}: phase sequence deadlocked");
            let phase_bodies = phase_capture.completed.borrow();
            assert_eq!(phase_bodies.len(), 2);
            assert!(
                !phase_bodies[0].is_empty(),
                "{name}: pressure warmup dispatches"
            );
            assert!(
                phase_bodies[1].iter().any(|(turn, _)| *turn > 0),
                "{name}: profiling resumes beyond the warmup frontier"
            );
            for (_, body) in phase_bodies.iter().flatten() {
                let messages = body["messages"].as_array().unwrap();
                let first_user = messages
                    .iter()
                    .find(|message| message["role"] == "user")
                    .unwrap()["content"]
                    .as_str()
                    .unwrap();
                if target == CacheBustTarget::None {
                    assert!(!body.to_string().contains("[rid:"), "{name}: {body}");
                } else {
                    // This real WEKA composer emits no system-role message:
                    // system targets must preserve the first-user fallback.
                    assert_eq!(
                        body.to_string().matches("[rid:").count(),
                        1,
                        "{name}: {body}"
                    );
                    if matches!(
                        target,
                        CacheBustTarget::FirstTurnPrefix | CacheBustTarget::SystemPrefix
                    ) {
                        assert!(first_user.starts_with("[rid:"), "{name}: {body}");
                    } else {
                        assert!(first_user.ends_with(']'), "{name}: {body}");
                        assert!(!first_user.starts_with("[rid:"), "{name}: {body}");
                    }
                }
            }
        });
        if result.is_err() {
            failures.push(name);
        }
    }
    assert!(
        failures.is_empty(),
        "cache-bust placement failed for {failures:?}"
    );
}

#[test]
fn legacy_weka_replay_options_fail_closed_at_lowerer() {
    let error = super::legacy_weka_replay_options(&serde_json::json!({
        "type": "file", "options": {"max_conversations": 2}
    }))
    .err()
    .unwrap();
    assert!(error.to_string().contains("use entries instead"), "{error}");
    for (options, expected) in [
        (
            serde_json::json!({"inter_turn_delay_cap_seconds": "1"}),
            "invalid WEKA loader options",
        ),
        (
            serde_json::json!({"inter_turn_delay_cap_seconds": -1}),
            "finite non-negative range",
        ),
        (
            serde_json::json!({"unknown_cap": 1}),
            "invalid WEKA loader options",
        ),
        (
            serde_json::json!({"max_conversations": 0}),
            "max_conversations must be positive",
        ),
        (
            serde_json::json!({"max_conversations": null}),
            "max_conversations must be positive",
        ),
        // A Config-v2 `options:` bag is an untyped `Map<String, Value>`,
        // so a string `max_conversations` can reach the lowerer; the
        // legacy WEKA path must reject it rather than silently fall back
        // to `entries`.
        (
            serde_json::json!({"max_conversations": "5"}),
            "invalid WEKA loader options",
        ),
    ] {
        let error = super::legacy_weka_replay_options(&serde_json::json!({"options": options}))
            .err()
            .unwrap();
        assert!(format!("{error:#}").contains(expected), "{error:#}");
    }
    let options = super::legacy_weka_replay_options(&serde_json::json!({"options": {
        "max_conversations": 2, "inter_turn_delay_cap_seconds": 0,
    }}))
    .unwrap();
    assert_eq!(options.max_conversations, Some(2));
    assert_eq!(options.inter_turn_delay_cap_seconds, Some(0.0));
}

#[test]
fn local_legacy_weka_fixture_loads_through_the_shared_raw_source_path() {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/weka_traces/ab_harness_small.json")
        .canonicalize()
        .expect("the checked-in WEKA fixture must exist");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("building the test runtime must succeed");
    let traces = runtime
        .block_on(super::load_local_legacy_weka_traces(
            Some(path),
            None,
            Some(1),
            None,
            None,
            None,
        ))
        .expect("the legacy local source path must load and validate the fixture");

    assert_eq!(traces.len(), 1);
    assert_eq!(traces[0].0, "trace_simple");
    let aiperf_workloads::agentx::trace::WekaRequest::Normal(request) = &traces[0].1.requests[0]
    else {
        panic!("fixture must begin with a normal request");
    };
    assert_eq!(request.hash_ids, [1, 2, 3]);
}

#[test]
fn legacy_weka_file_source_rejects_relative_paths() {
    let error = super::legacy_weka_source(
        &serde_json::value::to_raw_value(&serde_json::json!({
            "type": "file",
            "path": "weka.json",
            "format": "weka_trace",
            "sampling": "sequential"
        }))
        .unwrap(),
    )
    .expect_err("the execute boundary must not resolve an authored relative path");
    assert!(error.to_string().contains("absolute"), "{error}");
}

#[test]
fn legacy_reconstruction_names_the_trace_that_failed() {
    let error = super::collect_legacy_reconstruction_results(
        ["root", "malformed-trace"],
        [Ok(vec!["root"]), Err("hash_id_scope global is unsupported")],
    )
    .expect_err("a selected legacy trace must not be dropped");

    assert!(error.to_string().contains("malformed-trace"));
    assert!(
        error
            .to_string()
            .contains("hash_id_scope global is unsupported")
    );
}

/// Serializes the `AIPERF_CACHE_DIR`-mutating tests.
static CACHE_DIR_ENV_GUARD: Mutex<()> = Mutex::new(());

fn clear_cache_dir_env() {
    unsafe { std::env::remove_var(TOKENIZER_CACHE_DIR_ENV) };
}

#[test]
fn tokenizer_cache_dir_missing_env_uses_default() {
    let _guard = CACHE_DIR_ENV_GUARD
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    clear_cache_dir_env();
    let resolver = NativeOnlineTokenizerSourceResolver::default();
    assert_eq!(
        resolver.cache_directory(),
        std::path::PathBuf::from(".cache/aiperf").join("tokenizers-rust")
    );
}

#[test]
fn tokenizer_cache_dir_env_overrides_the_default_and_still_appends_the_subdir() {
    let _guard = CACHE_DIR_ENV_GUARD
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    clear_cache_dir_env();
    unsafe { std::env::set_var(TOKENIZER_CACHE_DIR_ENV, "/tmp/custom-cache") };
    let resolver = NativeOnlineTokenizerSourceResolver::default();
    assert_eq!(
        resolver.cache_directory(),
        std::path::PathBuf::from("/tmp/custom-cache").join("tokenizers-rust")
    );
    clear_cache_dir_env();
}

/// The trajectory replay engine ignores `synthesis.dataset_sampling_strategy`; the
/// guard must refuse an unknown spelling (the same named error the
/// recorded-graph doors raise) and accept a known one without failing, so a
/// config-authored strategy is never silently dropped.
#[test]
fn legacy_weka_sampling_strategy_refuses_unknown_and_accepts_known() {
    use aiperf_workloads::graph::tstar::GraphSamplingStrategy;

    assert_eq!(
        legacy_weka_sampling_strategy(&serde_json::json!({})).unwrap(),
        GraphSamplingStrategy::Sequential,
        "an absent strategy defaults to sequential"
    );
    for (authored, expected) in [
        ("sequential", GraphSamplingStrategy::Sequential),
        ("Shuffle", GraphSamplingStrategy::Shuffle),
        ("random", GraphSamplingStrategy::Random),
    ] {
        assert_eq!(
            legacy_weka_sampling_strategy(&serde_json::json!({
                "synthesis": {"dataset_sampling_strategy": authored}
            }))
            .unwrap(),
            expected,
            "{authored}"
        );
    }

    let error = legacy_weka_sampling_strategy(&serde_json::json!({
        "synthesis": {"dataset_sampling_strategy": "round_robin"}
    }))
    .expect_err("an unknown legacy WEKA strategy must be refused");
    let message = error.to_string();
    assert!(
        message.contains("unknown dataset_sampling_strategy")
            && message.contains("round_robin")
            && message.contains("shuffle"),
        "the refusal must name the value and the accepted set: {message}"
    );
}

/// A known non-sequential strategy cannot be honored by the legacy engine,
/// so it must be disclosed through the same `recorded_replay_control_ignored`
/// warning the recorded-graph doors emit rather than dropped silently; a
/// `sequential` strategy is honored and stays quiet.
#[test]
fn legacy_weka_sampling_strategy_discloses_a_known_non_sequential_strategy() {
    let (result, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
        legacy_weka_sampling_strategy(&serde_json::json!({
            "synthesis": {"dataset_sampling_strategy": "shuffle"}
        }))
    });
    assert_eq!(
        result.expect("a known strategy is accepted, not refused"),
        aiperf_workloads::graph::tstar::GraphSamplingStrategy::Shuffle
    );
    assert!(
        logs.contains("recorded_replay_control_ignored")
            && logs.contains("synthesis.dataset_sampling_strategy")
            && logs.contains("shuffle"),
        "the ignored control must be disclosed: {logs}"
    );

    let (_, quiet) = aiperf_test_support::tracing_capture::capture_logs(|| {
        legacy_weka_sampling_strategy(&serde_json::json!({
            "synthesis": {"dataset_sampling_strategy": "sequential"}
        }))
    });
    assert!(
        !quiet.contains("recorded_replay_control_ignored"),
        "sequential is honored and must not be disclosed: {quiet}"
    );
}

/// The plan's exported config copies echo only the seed the user authored.
///
/// The coordinator resolves an unauthored root from entropy onto
/// `run.random_seed` before preparation, so lowering only ever sees the
/// normalized run. The plan export feeds the per-phase summaries, the MLflow
/// and W&B payloads, and the abort-path server metrics, while the coordinator's
/// report export feeds the run-level summary; both must agree about what the
/// user authored, so an unseeded run must not stamp the effective root into
/// `input_config` from either side.
#[test]
fn plan_export_echoes_only_the_authored_root_seed() {
    let effective = 0x5eed_1234_u64;
    let mut run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
    run.random_seed = Some(effective);

    let base_context = plan_assembly_context();

    let lower = |context: &RunContext| {
        let graph = GraphDatasetPlan {
            input: Arc::new(aiperf_core::model::graph::input::GraphInputBundle {
                programs: Vec::new(),
                segments: Arc::new(
                    aiperf_core::segment_store::LayeredSegmentBuilder::new()
                        .freeze()
                        .expect("freeze empty segment store"),
                ),
                metadata: aiperf_core::model::graph::input::GraphInputMetadata {
                    format: "fixture".into(),
                    root_count: 0,
                    node_count: 0,
                    warning_facts: Vec::new(),
                },
                concurrent_windows: None,
            }),
            remote_provenance: None,
            random_seed: None,
            default_output_tokens: 16,
            bind_default_output_tokens: false,
            allow_dataset_wrap: false,
            t_star_window: aiperf_workloads::graph::tstar::TStarWindow::default(),
            cache_bust_target: aiperf_workloads::input::graph_input::CacheBustTarget::None,
            cache_bust_media_uuids: false,
            system_prompt: None,
            ignore_trace_delays: false,
            system_idle_gap_cap_seconds: None,
            trace_idle_gap_cap_seconds: None,
            replay_resume: false,
            playback_output: None,
            plan_fidelity_gate: false,
            catalog: None,
            lazy_recipe: None,
            loop_plan: None,
        };
        build_common_plan::<NativeStaticAccuracyPlan, NativeWorkloadPlanExtension>(
            &run,
            1,
            NativeDatasetPlan::Graph(Box::new(graph)),
            TokenizerSpec::default(),
            &[],
            aiperf_workloads::scheduling::endpoint_plan::CanonicalEndpointPlan::Prepared(Arc::new(
                Vec::new(),
            )),
            CanonicalSidecarPlan::Prepared(Arc::new(
                aiperf_core::protocol::sidecar_input::PreparedSidecarInputs::default(),
            )),
            None,
            context.lowering_context(),
        )
        .expect("canonical plan")
    };

    // Unseeded: the effective root is published in `run_info`, never in an
    // exported `input_config`.
    let unseeded = lower(&base_context.clone().with_authored_random_seed(None));
    let envelope = &unseeded.export.genai_perf.envelope;
    assert_eq!(
        envelope.run_info.as_ref().expect("run info")["random_seed"],
        serde_json::json!(effective)
    );
    let unseeded_input = envelope.input_config.as_ref().expect("input config").view();
    assert!(
        unseeded_input.get("random_seed").is_none(),
        "the plan export must not echo a generated effective root"
    );
    if let Some(dataset) = unseeded_input["datasets"].get(0) {
        assert!(
            dataset.get("random_seed").is_none(),
            "the plan export must not echo the generated root per dataset: {dataset}"
        );
    }
    assert!(
        unseeded
            .export
            .timeslice
            .input_config
            .view()
            .get("random_seed")
            .is_none()
    );
    assert!(
        unseeded
            .export
            .server_metrics
            .input_config
            .view()
            .get("random_seed")
            .is_none()
    );

    // Seeded: the authored root is echoed everywhere, unchanged.
    let seeded = lower(&base_context.with_authored_random_seed(Some(effective)));
    assert_eq!(
        seeded
            .export
            .genai_perf
            .envelope
            .input_config
            .as_ref()
            .expect("input config")
            .view()["random_seed"],
        serde_json::json!(effective)
    );
}

/// Records every name the tokenizer resolver is asked for and answers with a
/// stable synthetic identity, so a test can prove which names were resolved
/// and how many times.
#[derive(Default)]
struct RecordingTokenizerResolver {
    calls: Mutex<Vec<String>>,
}

impl OnlineTokenizerSourceResolver for RecordingTokenizerResolver {
    fn resolve_with_identity(
        &self,
        name: &str,
        _revision: &str,
        _trust_remote_code: bool,
    ) -> Result<ResolvedTokenizerSource> {
        self.calls.lock().unwrap().push(name.to_owned());
        Ok(ResolvedTokenizerSource::by_path(format!("resolved:{name}")))
    }
}

/// A derived multi-model run resolves one tokenizer name per wire model
/// through the same alias policy as the run default, and a name shared by
/// several models resolves once.
#[test]
fn per_model_tokenizer_names_resolve_through_the_alias_policy() {
    let resolver = RecordingTokenizerResolver::default();
    let authored = RawValue::from_string(
        serde_json::json!({
            "name": "primary",
            "revision": "main",
            "trust_remote_code": false,
            "apply_chat_template": false,
            "per_model": {
                "model-a": "primary",
                "model-b": "secondary",
                "model-c": "secondary",
            },
        })
        .to_string(),
    )
    .expect("valid authored tokenizer policy");

    let spec = AuthoredTokenizerV2::decode(&authored)
        .and_then(|policy| policy.lower(&resolver))
        .expect("the policy lowers");
    assert_eq!(spec.name, "resolved:primary");
    assert_eq!(spec.per_model["model-a"], "resolved:primary");
    assert_eq!(spec.per_model["model-b"], "resolved:secondary");
    assert_eq!(spec.per_model["model-c"], "resolved:secondary");
    assert_eq!(
        *resolver.calls.lock().unwrap(),
        vec!["primary".to_owned(), "secondary".to_owned()],
        "the default seeds the cache, so each distinct name resolves exactly once"
    );
}

/// A per-model entry that is empty or padded is refused at decode rather than
/// producing a tokenizer name the loader would reject later.
#[test]
fn per_model_tokenizer_names_are_validated_at_decode() {
    for per_model in [
        serde_json::json!({"model-a": ""}),
        serde_json::json!({"model-a": " padded "}),
        serde_json::json!({"": "primary"}),
    ] {
        let authored = RawValue::from_string(
            serde_json::json!({
                "name": "primary",
                "revision": "main",
                "trust_remote_code": false,
                "apply_chat_template": false,
                "per_model": per_model,
            })
            .to_string(),
        )
        .expect("valid JSON");
        assert!(
            AuthoredTokenizerV2::decode(&authored).is_err(),
            "{per_model} must be refused"
        );
    }
}

/// Under server token counts the per-model table is dropped only for a
/// NON-synthetic default dataset, matching the oracle's
/// `use_server_token_count and not is_synthetic` skip
/// (`tokenizer_validator.py:252`). A synthetic dataset keeps every wire model's
/// tokenizer because its prompt budgets are token-exact.
#[test]
fn server_token_counts_keep_per_model_resolution_for_a_synthetic_dataset() {
    let authored = RawValue::from_string(
        serde_json::json!({
            "name": "primary",
            "revision": "main",
            "trust_remote_code": false,
            "apply_chat_template": false,
            "per_model": {"model-a": "primary", "model-b": "secondary"},
        })
        .to_string(),
    )
    .expect("valid authored tokenizer policy");
    let registry = aiperf_core::endpoints::EndpointRegistry::builtin().expect("builtin registry");
    let descriptor = registry
        .descriptors()
        .find(|descriptor| descriptor.id == "chat")
        .expect("chat descriptor");

    let resolver = RecordingTokenizerResolver::default();
    let spec = lower_tokenizer_for_endpoint(&authored, &resolver, descriptor, true, true)
        .expect("the synthetic policy lowers");
    assert_eq!(spec.per_model["model-a"], "resolved:primary");
    assert_eq!(spec.per_model["model-b"], "resolved:secondary");

    let resolver = RecordingTokenizerResolver::default();
    let spec = lower_tokenizer_for_endpoint(&authored, &resolver, descriptor, true, false)
        .expect("the non-synthetic policy lowers");
    assert!(
        spec.per_model.is_empty(),
        "server token counts drop the per-model table for a non-synthetic dataset"
    );
    assert_eq!(*resolver.calls.lock().unwrap(), vec!["primary".to_owned()]);
}

/// Records every name it is asked to resolve and answers with the name itself,
/// so an offline default still loads while a secondary Hub name is observable.
#[derive(Default)]
struct PassthroughRecordingResolver {
    calls: Mutex<Vec<String>>,
}

impl OnlineTokenizerSourceResolver for PassthroughRecordingResolver {
    fn resolve_with_identity(
        &self,
        name: &str,
        _revision: &str,
        _trust_remote_code: bool,
    ) -> Result<ResolvedTokenizerSource> {
        self.calls.lock().unwrap().push(name.to_owned());
        Ok(ResolvedTokenizerSource::by_path(name.to_owned()))
    }
}

/// Lower a real graph run whose tokenizer carries a primary + secondary
/// per-model table, under the given server-count mode and default dataset.
fn lower_graph_with_per_model_table(
    server_token_count: bool,
    synthetic_default_dataset: bool,
) -> (NativeWorkloadPlan, Vec<String>) {
    use aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2;
    use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
    use aiperf_core::registry::registry_id::RegistryId;
    use aiperf_core::transport_http_wire::config::ClientConfig;

    let temporary = tempfile::tempdir().expect("graph fixture directory");
    let directory = write_request_replay_traces(temporary.path(), &[("a", 1)]);
    let mut workload = request_replay_workload(
        &directory,
        serde_json::json!([{
            "type": "concurrency", "name": "profiling", "exclude_from_results": false,
            "concurrency": 1, "sessions": "all",
        }]),
        None,
    );
    workload.tokenizer = RawValue::from_string(
        serde_json::json!({
            "name": "cl100k_base",
            "revision": "main",
            "trust_remote_code": false,
            "apply_chat_template": false,
            "per_model": {"primary": "cl100k_base", "secondary": "org/secondary-hub-model"},
        })
        .to_string(),
    )
    .expect("valid authored tokenizer policy");
    let mut run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
    run.cfg.datasets = synthetic_default_dataset.then(|| {
        vec![
            serde_json::from_value::<aiperf_core::config::model::dataset::Dataset>(
                serde_json::json!({
                    "type": "synthetic", "entries": 1, "sampling": "sequential",
                    "turn_delay_ratio": 1.0,
                    "prompts": {"random_corpus_style": "vllm", "batch_size": 1,
                        "isl": {"mean": 1.0, "stddev": 0.0}},
                }),
            )
            .expect("synthetic dataset decodes"),
        ]
    });
    let context = RunContext::new(
        format!("blake3:{}", "a".repeat(64)),
        Arc::new(crate::runtime::extensions::AIPerfRegistry::builtin().expect("builtin registry")),
        crate::runtime::execution_factories::native_execution_factories(),
        Arc::new(
            aiperf_workloads::input::graph_input::BuiltinRunnerGraphInputAdapterResolver::new(),
        ),
        Arc::new(
            aiperf_workloads::input::dataset_input::BuiltinRunnerDatasetInputAdapterResolver::new(),
        ),
        Arc::new(aiperf_core::protocol::sidecar_input::PreparedSidecarInputs::default()),
        vec![ValidatedEndpointProfileV2 {
            profile_id: "default".into(),
            endpoint_id: RegistryId::new("chat").expect("chat endpoint"),
            config: aiperf_core::endpoints::RawEndpointConfig {
                use_server_token_count: server_token_count,
                ..aiperf_core::endpoints::RawEndpointConfig::default()
            },
            connection_reuse: ConnectionReuseStrategy::default(),
            client: ClientConfig::default(),
            session_header: None,
        }],
    )
    .expect("graph tokenizer gate context");
    let resolver = PassthroughRecordingResolver::default();
    let plan = lower_graph(&run, context.lowering_context(), &workload, &resolver)
        .expect("graph run lowers");
    let calls = resolver.calls.lock().unwrap().clone();
    (plan, calls)
}

/// The graph arm applies the oracle's per-model gate
/// (`tokenizer_validator.py:252`): server token counts on a NON-synthetic
/// default dataset build no per-model table, so the secondary model's Hub name
/// is never resolved, while the run default still is (no built-in
/// substitution). Without server counts, or with a synthetic default dataset,
/// the primary + secondary table resolves exactly as before.
#[test]
fn graph_per_model_tokenizer_table_follows_the_oracle_server_count_gate() {
    let secondary = "org/secondary-hub-model";

    let (plan, calls) = lower_graph_with_per_model_table(false, false);
    assert_eq!(calls, vec!["cl100k_base".to_owned(), secondary.to_owned()]);
    assert_eq!(plan.tokenizer.name, "cl100k_base");
    assert_eq!(plan.tokenizer.per_model["primary"], "cl100k_base");
    assert_eq!(plan.tokenizer.per_model["secondary"], secondary);

    let (plan, calls) = lower_graph_with_per_model_table(true, false);
    assert_eq!(
        calls,
        vec!["cl100k_base".to_owned()],
        "server counts on non-synthetic data resolve only the run default"
    );
    assert_eq!(plan.tokenizer.name, "cl100k_base");
    assert!(
        plan.tokenizer.per_model.is_empty(),
        "{:?}",
        plan.tokenizer.per_model
    );

    let (plan, calls) = lower_graph_with_per_model_table(true, true);
    assert_eq!(
        calls,
        vec!["cl100k_base".to_owned(), secondary.to_owned()],
        "a synthetic default dataset keeps the oracle's per-model resolution"
    );
    assert_eq!(plan.tokenizer.per_model["secondary"], secondary);
}

/// The shared predicate: a table is built only where some endpoint has token
/// metrics and server counts do not meet a non-synthetic default dataset.
#[test]
fn per_model_tokenizer_table_is_built_only_where_the_oracle_builds_one() {
    let registry = aiperf_core::endpoints::EndpointRegistry::builtin().expect("builtin registry");
    let descriptor = |id: &str| {
        registry
            .descriptors()
            .find(|descriptor| descriptor.id == id)
            .unwrap_or_else(|| panic!("{id} descriptor"))
    };
    assert!(endpoint_needs_tokenizer(descriptor("chat")));
    assert!(!endpoint_needs_tokenizer(descriptor("audio_transcription")));
    assert!(builds_per_model_tokenizer_table(true, false, false));
    assert!(builds_per_model_tokenizer_table(true, true, true));
    assert!(!builds_per_model_tokenizer_table(true, true, false));
    assert!(!builds_per_model_tokenizer_table(false, false, true));
}

/// A run context whose prepared endpoint profiles are `(profile_id,
/// endpoint_id, use_server_token_count)`.
fn context_with_endpoint_profiles(profiles: &[(&str, &str, bool)]) -> RunContext {
    use aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2;
    use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
    use aiperf_core::registry::registry_id::RegistryId;
    use aiperf_core::transport_http_wire::config::ClientConfig;

    RunContext::new(
        format!("blake3:{}", "a".repeat(64)),
        Arc::new(crate::runtime::extensions::AIPerfRegistry::builtin().expect("builtin registry")),
        crate::runtime::execution_factories::native_execution_factories(),
        Arc::new(
            aiperf_workloads::input::graph_input::BuiltinRunnerGraphInputAdapterResolver::new(),
        ),
        Arc::new(
            aiperf_workloads::input::dataset_input::BuiltinRunnerDatasetInputAdapterResolver::new(),
        ),
        Arc::new(aiperf_core::protocol::sidecar_input::PreparedSidecarInputs::default()),
        profiles
            .iter()
            .map(
                |&(profile_id, endpoint_id, use_server_token_count)| ValidatedEndpointProfileV2 {
                    profile_id: profile_id.into(),
                    endpoint_id: RegistryId::new(endpoint_id).expect("endpoint id"),
                    config: aiperf_core::endpoints::RawEndpointConfig {
                        use_server_token_count,
                        ..aiperf_core::endpoints::RawEndpointConfig::default()
                    },
                    connection_reuse: ConnectionReuseStrategy::default(),
                    client: ClientConfig::default(),
                    session_header: None,
                },
            )
            .collect(),
    )
    .expect("endpoint profile context")
}

/// The capability half of the gate: a run whose only endpoint has no token
/// metrics drops the table (the oracle builds none), while a run that can also
/// dispatch to a token-counting profile keeps it, because per-model accounting
/// applies to that profile's dispatches. The default is resolved either way.
#[test]
fn workload_tokenizer_table_follows_endpoint_profile_capability() {
    let authored = RawValue::from_string(
        serde_json::json!({
            "name": "builtin",
            "revision": "main",
            "trust_remote_code": false,
            "apply_chat_template": false,
            "per_model": {"primary": "builtin", "secondary": "org/secondary-hub-model"},
        })
        .to_string(),
    )
    .expect("valid authored tokenizer policy");
    let run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
    let lower = |profiles: &[(&str, &str, bool)]| {
        let resolver = PassthroughRecordingResolver::default();
        let context = context_with_endpoint_profiles(profiles);
        let spec = lower_workload_tokenizer(
            &run,
            context.lowering_context().endpoints(),
            context.lowering_context().endpoint_profiles_slice(),
            &authored,
            &resolver,
        )
        .expect("the policy lowers");
        let calls = resolver.calls.lock().unwrap().clone();
        (spec, calls)
    };

    let (spec, calls) = lower(&[("default", "audio_transcription", false)]);
    assert_eq!(calls, vec!["builtin".to_owned()]);
    assert_eq!(spec.name, "builtin");
    assert!(spec.per_model.is_empty(), "{:?}", spec.per_model);

    let (spec, calls) = lower(&[
        ("default", "audio_transcription", false),
        ("chat-profile", "chat", false),
    ]);
    assert_eq!(
        calls,
        vec!["builtin".to_owned(), "org/secondary-hub-model".to_owned()]
    );
    assert_eq!(spec.per_model["secondary"], "org/secondary-hub-model");

    // The server-count half reads the default profile, as execution does when
    // it decides whether to build per-model accounting.
    let (spec, calls) = lower(&[("default", "chat", true), ("chat-profile", "chat", false)]);
    assert_eq!(calls, vec!["builtin".to_owned()]);
    assert!(spec.per_model.is_empty(), "{:?}", spec.per_model);
}

fn agentic_phase(name: &str, kind: &str, finite_replay: bool) -> PhaseSpec {
    serde_json::from_value(serde_json::json!({
        "type": "agentic_replay",
        "name": name,
        "kind": kind,
        "exclude_from_results": kind == "warmup",
        "concurrency": 1,
        "finite_replay": finite_replay,
    }))
    .expect("valid agentic PhaseSpec wire")
}

#[test]
fn finite_replay_agreement_rejects_first_false_later_true() {
    let phases = [
        agentic_phase("profiling", "profiling", false),
        agentic_phase("profiling-2", "profiling", true),
    ];
    let error = agentic_finite_replay_agreement(&phases, false)
        .expect_err("a later finite phase must not be silently ignored");
    assert!(format!("{error:#}").contains("disagree"), "{error:#}");
}

#[test]
fn finite_replay_agreement_accepts_consistent_phases_and_ignores_warmup() {
    let all_off = [
        agentic_phase("profiling", "profiling", false),
        agentic_phase("profiling-2", "profiling", false),
    ];
    assert!(!agentic_finite_replay_agreement(&all_off, false).unwrap());

    let run_level_on = [
        agentic_phase("profiling", "profiling", false),
        agentic_phase("profiling-2", "profiling", false),
    ];
    assert!(agentic_finite_replay_agreement(&run_level_on, true).unwrap());

    let explicit_on = [
        agentic_phase("profiling", "profiling", true),
        agentic_phase("profiling-2", "profiling", true),
    ];
    assert!(agentic_finite_replay_agreement(&explicit_on, false).unwrap());

    // The synthesized warmup barrier is composed with finite off and never
    // participates in the shared profiling plan's agreement.
    let with_warmup = [
        agentic_phase("warmup", "warmup", true),
        agentic_phase("profiling", "profiling", false),
    ];
    assert!(!agentic_finite_replay_agreement(&with_warmup, false).unwrap());
}

#[test]
fn finite_replay_rejects_accelerated_warmup_knobs() {
    let mut phase = agentic_phase("profiling", "profiling", true);
    if let PhaseSpec::AgenticReplay { common, .. } = &mut phase {
        common.warmup_requests_per_lane = Some(1);
    }
    let error = agentic_finite_replay_agreement(&[phase], false)
        .expect_err("finite replay with accelerated warmup must fail closed");
    assert!(format!("{error:#}").contains("warmup"), "{error:#}");

    let phase = agentic_phase("profiling", "profiling", true);
    assert!(agentic_finite_replay_agreement(&[phase], false).is_ok());
}

#[test]
fn legacy_reconstruct_options_forward_the_authored_tool_shaping_control() {
    // The provenance path reports `dataset.options.tool_shaped_messages`; the
    // reconstruction must apply the same value or the artifact claims a shape
    // the run never emitted.
    let run_with = |option: Option<bool>| {
        let mut run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
        let mut dataset: aiperf_core::config::model::dataset::Dataset =
            serde_json::from_value(serde_json::json!({
                "type": "file", "format": "weka_trace", "sampling": "sequential",
                "options": {}
            }))
            .expect("weka dataset fixture");
        if let Some(option) = option {
            let aiperf_core::config::model::dataset::Dataset::File(file) = &mut dataset else {
                panic!("fixture is a file dataset");
            };
            file.options
                .insert("tool_shaped_messages".to_owned(), serde_json::json!(option));
        }
        run.cfg.datasets = Some(vec![dataset]);
        run
    };

    let enabled = legacy_reconstruct_options(&run_with(Some(true)), None, false, None, None)
        .expect("resolve reconstruction options");
    assert!(
        enabled.tool_shaped_messages,
        "an authored true must reach the reconstructor"
    );

    let disabled = legacy_reconstruct_options(&run_with(Some(false)), None, false, None, None)
        .expect("resolve reconstruction options");
    assert!(
        !disabled.tool_shaped_messages,
        "an authored false must keep the plain-user replay shape"
    );

    let absent = legacy_reconstruct_options(&run_with(None), None, false, None, None)
        .expect("resolve reconstruction options");
    assert!(
        !absent.tool_shaped_messages,
        "the oracle default is off when nothing is authored"
    );
}

#[test]
fn local_tokenizer_resolution_rejects_a_bare_tokenizer_file() {
    // The oracle accepts a local tokenizer source only as a directory, so an
    // existing `tokenizer.json` is not a resolvable local source.
    let directory = tempfile::tempdir().expect("temp dir");
    let file = directory.path().join("tokenizer.json");
    std::fs::write(&file, "{}").expect("write tokenizer file");
    assert_eq!(resolve_builtin_or_local(file.to_str().unwrap()), None);
    // The containing directory still resolves as a local source.
    assert_eq!(
        resolve_builtin_or_local(directory.path().to_str().unwrap()).as_deref(),
        directory.path().to_str()
    );
}

#[test]
fn local_tokenizer_path_error_matches_the_oracle_offline_and_online_contract() {
    // Offline the oracle raises OSError from `_resolve_local_snapshot`; the
    // wrapper text comes from the oracle's own source, so it is pinned.
    assert_eq!(
        local_tokenizer_path_error("/abs/missing", true),
        "Failed to load tokenizer '/abs/missing': OSError: Local tokenizer path \
         '/abs/missing' is not a directory."
    );
    assert_eq!(
        local_tokenizer_path_error("./missing", true),
        "Failed to load tokenizer './missing': OSError: Local tokenizer path './missing' is not \
         a directory."
    );
    // Online, transformers treats a non-directory as a repo id and
    // `huggingface_hub.validate_repo_id` rejects it with HFValidationError,
    // which transformers re-raises as OSError. The detail text is pinned to
    // `huggingface_hub` 1.16.1, the version locked by the oracle's `uv.lock`;
    // these are the exact strings the oracle emits.
    assert_eq!(
        local_tokenizer_path_error("/abs/missing", false),
        "Failed to load tokenizer '/abs/missing': OSError: Repo id must be in the form \
         'repo_name' or 'namespace/repo_name': '/abs/missing'. Use `repo_type` argument if \
         needed."
    );
    assert_eq!(
        local_tokenizer_path_error("./missing", false),
        "Failed to load tokenizer './missing': OSError: Repo id must use alphanumeric chars, \
         '-', '_' or '.'. The name cannot start or end with '-' or '.' and the maximum length \
         is 96: './missing'."
    );
}

#[test]
fn corpus_request_uses_the_public_dataset_identity() {
    let run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
    let tokenizer = TokenizerSpec::default();
    let workload = |path: &str| {
        serde_json::from_value::<ScheduledWorkloadConfigV2>(serde_json::json!({
            "worker_count": 1,
            "dataset": {"type": "file", "path": path, "format": "single_turn", "entries": 1},
            "tokenizer": {"name": "builtin"}, "phases": [],
        }))
        .unwrap()
    };
    let digest = "a".repeat(64);
    let raw =
        format!("https://user:password@bucket.test/data?X-Amz-Signature=secret#sha256={digest}");
    let public = "https://<redacted>@bucket.test/data?X-Amz-Signature=<redacted>#sha256=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    assert_eq!(
        scheduled_corpus_request(&run, &workload(&raw), &tokenizer).unwrap(),
        scheduled_corpus_request(&run, &workload(public), &tokenizer).unwrap(),
        "producer and landed worker must hash the same public corpus identity"
    );
    let graph_workload = |path: &str| {
        serde_json::from_value::<GraphWorkloadConfigV2>(serde_json::json!({
            "worker_count": 1, "replay_engine": "graph", "tokenizer": {"name": "builtin"},
            "dataset": {"type": "file", "path": path, "format": "weka_trace",
                "sampling": "sequential", "prompts": {"corpus": "sonnet"}},
            "phases": [],
        }))
        .unwrap()
    };
    assert_eq!(
        graph_corpus_request(&run, &graph_workload(&raw), &tokenizer).unwrap(),
        graph_corpus_request(&run, &graph_workload(public), &tokenizer).unwrap(),
        "graph producer and landed worker must share public corpus identity"
    );
    let projected = aiperf_core::model::exchange::redact::redact_dataset_path(&raw);
    assert!(!projected.contains("password"));
    assert!(!projected.contains("secret"));
    assert!(projected.contains(&digest));
}

#[test]
fn scheduled_corpus_request_binds_trace_window_and_the_authored_request_cap() {
    let workload: ScheduledWorkloadConfigV2 = serde_json::from_value(serde_json::json!({
        "worker_count": 1,
        "dataset": {"type": "file", "path": "/unused", "format": "", "entries": 1},
        "tokenizer": {"name": "builtin"}, "phases": [],
    }))
    .unwrap();
    let with_phases = |phases: serde_json::Value| {
        let mut run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
        run.cfg.phases = Some(serde_json::from_value(phases).unwrap());
        run
    };
    let trace = |end: u64| {
        serde_json::json!([{"name": "profiling", "type": "fixed_schedule", "end_offset": end,
            "exclude_from_results": false, "seamless": false, "auto_offset": true}])
    };
    let capped = |requests: u64| {
        serde_json::json!([{"name": "profiling", "type": "concurrency", "concurrency": 1,
            "requests": requests, "exclude_from_results": false, "seamless": false}])
    };
    let digest = |run: &BenchmarkRun| {
        scheduled_corpus_request(run, &workload, &TokenizerSpec::default()).unwrap()
    };
    assert_eq!(
        digest(&with_phases(trace(20))),
        digest(&with_phases(trace(20)))
    );
    assert_ne!(
        digest(&with_phases(trace(20))),
        digest(&with_phases(trace(30)))
    );
    // Two authored runs that differ only in the profiling request cap select
    // different corpus rows, so they must not share an identity: a stale
    // archive prepared under one cap must not satisfy a request under another.
    assert_eq!(
        digest(&with_phases(capped(5))),
        digest(&with_phases(capped(5)))
    );
    assert_ne!(
        digest(&with_phases(capped(5))),
        digest(&with_phases(capped(6)))
    );
    // A worker-group run binds the controller's AUTHORED cap, never its own
    // sliced `phases[].requests`: a run sliced to 3 that carries the authored 6
    // hashes exactly as the authored run does, and differently from a run
    // authored with 3.
    let mut sliced_worker = with_phases(capped(3));
    sliced_worker.authored_corpus_bounds = Some(aiperf_core::config::model::AuthoredCorpusBounds {
        profiling_request_cap: Some(6),
    });
    assert_eq!(digest(&sliced_worker), digest(&with_phases(capped(6))));
    assert_ne!(digest(&sliced_worker), digest(&with_phases(capped(3))));
    // An explicit uncapped carrier is distinct from a capped one.
    let mut uncapped_worker = with_phases(capped(3));
    uncapped_worker.authored_corpus_bounds =
        Some(aiperf_core::config::model::AuthoredCorpusBounds {
            profiling_request_cap: None,
        });
    assert_ne!(digest(&uncapped_worker), digest(&sliced_worker));
}

#[test]
fn graph_corpus_request_binds_warmup_phase_presence() {
    let run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
    let workload = |warmup: bool| -> GraphWorkloadConfigV2 {
        let mut phases = vec![
            serde_json::json!({"name": "profiling", "type": "concurrency",
            "concurrency": 1, "requests": 2, "exclude_from_results": false}),
        ];
        if warmup {
            phases.insert(
                0,
                serde_json::json!({"name": "warmup", "type": "concurrency",
                    "concurrency": 1, "requests": 1, "exclude_from_results": true}),
            );
        }
        serde_json::from_value(serde_json::json!({
            "worker_count": 1, "replay_engine": "graph", "tokenizer": {"name": "builtin"},
            "dataset": {"type": "file", "path": "/unused", "format": "weka_trace",
                "sampling": "sequential", "prompts": {"corpus": "sonnet"}},
            "phases": phases,
        }))
        .unwrap()
    };
    assert_eq!(
        graph_corpus_request(&run, &workload(true), &TokenizerSpec::default()).unwrap(),
        graph_corpus_request(&run, &workload(true), &TokenizerSpec::default()).unwrap()
    );
    assert_ne!(
        graph_corpus_request(&run, &workload(true), &TokenizerSpec::default()).unwrap(),
        graph_corpus_request(&run, &workload(false), &TokenizerSpec::default()).unwrap(),
        "a warmup phase changes the generated corpus"
    );
}

/// The endpoint `Tokenizer` capability the option rule projects must be the
/// same predicate this module uses to drop an authored tokenizer.
///
/// Invoking the real [`super::endpoint_needs_tokenizer`] is the point: a test
/// that restated `tokenizes_input || produces_tokens` would keep passing if the
/// runtime predicate changed underneath it, and the rule would then refuse
/// endpoints the runtime still tokenizes on (or accept ones it discards on).
#[test]
fn the_tokenizer_capability_is_the_runtime_drop_predicate() {
    use aiperf_core::registry::registry_option::Capability;
    let registry = aiperf_core::endpoints::EndpointRegistry::builtin().expect("built-ins register");
    let mut refused = Vec::new();
    for descriptor in registry.descriptors() {
        let projected = descriptor
            .option_capability_projection()
            .capabilities()
            .contains(&Capability::Tokenizer);
        assert_eq!(
            projected,
            super::endpoint_needs_tokenizer(descriptor),
            "endpoint {} disagrees with the runtime drop predicate",
            descriptor.id
        );
        if !projected {
            refused.push(descriptor.id);
        }
    }
    refused.sort_unstable();
    assert_eq!(
        refused,
        ["audio_transcription", "image_retrieval", "riva_asr"],
        "the set of endpoints that discard an authored tokenizer"
    );
}

#[test]
fn tokenizer_cache_persistence_skips_foreign_staged_names_and_publishes_whole_files() {
    use aiperf_core::fsio::staging_name::{force_ordinals_from, is_staging_name, staging_name};
    const START: u64 = 3_000;
    const COLLISIONS: u64 = 3;
    let directory = tempfile::tempdir().unwrap();
    let target = directory.path().join("nested").join("tokenizer.json");
    std::fs::create_dir_all(target.parent().unwrap()).unwrap();
    for ordinal in START..START + COLLISIONS {
        std::fs::write(
            target.parent().unwrap().join(staging_name(
                "tokenizer.json",
                std::process::id(),
                ordinal,
            )),
            b"foreign",
        )
        .unwrap();
    }
    let forced = force_ordinals_from(START);
    persist_tokenizer_file(&target, b"{\"version\":1}").unwrap();
    // Every occupied candidate was tried before a free one was claimed.
    assert_eq!(forced.next_ordinal(), START + COLLISIONS + 1);
    drop(forced);
    assert_eq!(std::fs::read(&target).unwrap(), b"{\"version\":1}");
    let staged = std::fs::read_dir(target.parent().unwrap())
        .unwrap()
        .map(|entry| entry.unwrap())
        .filter(|entry| is_staging_name(entry.file_name().to_str().unwrap(), "tokenizer.json"))
        .collect::<Vec<_>>();
    assert_eq!(
        staged.len() as u64,
        COLLISIONS,
        "the winner was renamed away"
    );
    for entry in staged {
        assert_eq!(std::fs::read(entry.path()).unwrap(), b"foreign");
    }
}

#[test]
fn tokenizer_cache_persistence_removes_its_staged_file_when_the_rename_fails() {
    let directory = tempfile::tempdir().unwrap();
    // A non-empty directory at the target makes the final rename fail after the
    // staged file was fully written.
    let target = directory.path().join("tokenizer.json");
    std::fs::create_dir_all(target.join("occupied")).unwrap();
    let error = persist_tokenizer_file(&target, b"{}").unwrap_err();
    assert!(
        format!("{error:#}").contains("tokenizer cache file"),
        "{error:#}"
    );
    let names = std::fs::read_dir(directory.path())
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect::<Vec<_>>();
    assert_eq!(names, vec![std::ffi::OsString::from("tokenizer.json")]);
}

#[test]
fn tokenizer_cache_persistence_reports_exhausted_staging_names() {
    use aiperf_core::fsio::staging_name::{
        MAX_STAGING_ATTEMPTS, force_ordinals_from, staging_name,
    };
    let directory = tempfile::tempdir().unwrap();
    let start = 20_000;
    for ordinal in start..start + u64::from(MAX_STAGING_ATTEMPTS) {
        std::fs::write(
            directory
                .path()
                .join(staging_name("tokenizer.json", std::process::id(), ordinal)),
            b"foreign",
        )
        .unwrap();
    }
    let _forced = force_ordinals_from(start);
    let target = directory.path().join("tokenizer.json");
    let error = persist_tokenizer_file(&target, b"{}").unwrap_err();
    assert!(
        format!("{error:#}").contains("no free staging name"),
        "{error:#}"
    );
    assert!(!target.exists());
}

// Concurrent renames onto one target are only specified on Unix; Windows can
// refuse a rename over a file another handle is replacing.
#[cfg(unix)]
#[test]
fn concurrent_tokenizer_cache_writers_never_publish_a_torn_file() {
    use std::sync::Barrier;
    const WRITERS: usize = 8;
    let directory = tempfile::tempdir().unwrap();
    let target = directory.path().join("tokenizer.json");
    let payload = vec![b'x'; 256 * 1024];
    let barrier = Barrier::new(WRITERS);
    std::thread::scope(|scope| {
        for _ in 0..WRITERS {
            scope.spawn(|| {
                barrier.wait();
                for _ in 0..8 {
                    persist_tokenizer_file(&target, &payload).unwrap();
                    assert_eq!(std::fs::read(&target).unwrap().len(), payload.len());
                }
            });
        }
    });
    let leftovers = std::fs::read_dir(directory.path())
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .filter(|name| name != "tokenizer.json")
        .collect::<Vec<_>>();
    assert!(leftovers.is_empty(), "{leftovers:?}");
}

/// Effective class-selection identity changes corpus compatibility, while
/// process-local resolved directories never do. Per-model identity is bound too.
#[test]
fn corpus_requests_bind_effective_identity_not_resolved_directories() {
    let run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
    let scheduled: ScheduledWorkloadConfigV2 = serde_json::from_value(serde_json::json!({
        "worker_count": 1,
        "dataset": {"type": "file", "path": "/unused", "format": "", "entries": 1},
        "tokenizer": {"name": "builtin"}, "phases": [],
    }))
    .unwrap();
    let graph: GraphWorkloadConfigV2 = serde_json::from_value(serde_json::json!({
        "worker_count": 1, "replay_engine": "graph", "tokenizer": {"name": "builtin"},
        "dataset": {"type": "file", "path": "/unused", "format": "weka_trace",
            "sampling": "sequential", "prompts": {"corpus": "sonnet"}},
        "phases": [{"name": "profiling", "type": "concurrency",
            "concurrency": 1, "requests": 2, "exclude_from_results": false}],
    }))
    .unwrap();
    let spec = |identity: Option<&str>, directory: &str| TokenizerSpec {
        name: directory.to_owned(),
        identity: TokenizerBindingIdentity {
            name_or_path: identity.map(str::to_owned),
            repository: identity.map(str::to_owned),
            class: Some(if identity.is_some() {
                ClassPipeline::FromFile
            } else {
                ClassPipeline::Llama {
                    add_prefix_space: true,
                    legacy: false,
                }
            }),
        },
        ..TokenizerSpec::default()
    };
    let online = spec(Some(DISTILL_LLAMA), "/controller/cache");
    let same_identity_elsewhere = spec(Some(DISTILL_LLAMA), "/worker/different-cache");
    let offline = spec(None, "/worker/different-cache");
    let online_scheduled = scheduled_corpus_request(&run, &scheduled, &online).unwrap();
    let same_scheduled =
        scheduled_corpus_request(&run, &scheduled, &same_identity_elsewhere).unwrap();
    let offline_scheduled = scheduled_corpus_request(&run, &scheduled, &offline).unwrap();
    assert_eq!(online_scheduled, same_scheduled);
    assert_ne!(online_scheduled, offline_scheduled);
    let online_graph = graph_corpus_request(&run, &graph, &online).unwrap();
    let same_graph = graph_corpus_request(&run, &graph, &same_identity_elsewhere).unwrap();
    let offline_graph = graph_corpus_request(&run, &graph, &offline).unwrap();
    assert_eq!(online_graph, same_graph);
    assert_ne!(online_graph, offline_graph);
    let per_model_changed = TokenizerSpec {
        per_model_identity: BTreeMap::from([(
            "qwen".to_owned(),
            TokenizerBindingIdentity {
                name_or_path: Some(DISTILL_QWEN.to_owned()),
                repository: Some(DISTILL_QWEN.to_owned()),
                class: Some(ClassPipeline::FromFile),
            },
        )]),
        ..online
    };
    assert_ne!(
        online_scheduled,
        scheduled_corpus_request(&run, &scheduled, &per_model_changed).unwrap()
    );
    assert_ne!(
        online_graph,
        graph_corpus_request(&run, &graph, &per_model_changed).unwrap()
    );
}

/// Only the public authored route binds the resolved dataset fallback into the
/// request body. A recorded public dataset decodes through the same `public`
/// discriminator, but its replay compiler already emits a per-node limit, so the
/// route — not the discriminator — decides, and the file route and an absent
/// `osl` keep their previous body behavior.
#[test]
fn dataset_output_fallback_binds_only_the_public_authored_route() {
    let public_osl =
        serde_json::json!({"type": "public", "format": "dag_jsonl", "osl": {"value": 7}});
    for authored in ["dag_jsonl", "conditional_graph"] {
        assert!(
            super::binds_public_authored_dataset_fallback(&public_osl, authored),
            "{authored} lowers an authored graph"
        );
    }
    for recorded in ["weka_trace", "dynamo_trace", "aiperf_trace", "tracelab"] {
        assert!(
            !super::binds_public_authored_dataset_fallback(&public_osl, recorded),
            "{recorded} replays a corpus that already authors a per-node limit"
        );
    }
    let file_osl = serde_json::json!({"type": "file", "format": "dag_jsonl", "osl": {"value": 7}});
    assert!(!super::binds_public_authored_dataset_fallback(
        &file_osl,
        "dag_jsonl"
    ));
    let public_without_osl = serde_json::json!({"type": "public", "format": "dag_jsonl"});
    assert!(!super::binds_public_authored_dataset_fallback(
        &public_without_osl,
        "dag_jsonl"
    ));
    let public_null_osl = serde_json::json!({"type": "public", "format": "dag_jsonl", "osl": null});
    assert!(!super::binds_public_authored_dataset_fallback(
        &public_null_osl,
        "dag_jsonl"
    ));
}

// Oracle `name_or_path` identity. The pinned oracle's `AutoTokenizer` selects
// the tokenizer class from the string passed to `from_pretrained`: online the
// alias-resolved repository id, offline the snapshot directory. Repository ids
// on `MODEL_IDS_TO_TOKENIZERS_BACKEND` load the raw `tokenizer.json`. The ids
// below were probed from the pinned oracle on this byte-level fixture (the
// fixture and ids are pinned by `aiperf-tokenizers`' own class tests).

const DISTILL_LLAMA: &str = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B";
const DISTILL_QWEN: &str = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B";
const LLAMA_FAST_CONFIG: &str = r#"{"tokenizer_class":"LlamaTokenizerFast","legacy":true}"#;
const LLAMA_MODEL_CONFIG: &str = r#"{"model_type":"llama"}"#;
const QWEN2_MODEL_CONFIG: &str = r#"{"model_type":"qwen2"}"#;
/// "Alpha Beta" through the raw pipeline keeps the byte-level space token 220.
const ALPHA_BETA_RAW: &[u32] = &[32, 75, 79, 71, 64, 220, 33, 68, 83, 64];
/// "Alpha Beta" through the oracle's `LlamaTokenizer` rebuild drops it.
const ALPHA_BETA_LLAMA: &[u32] = &[32, 75, 79, 71, 64, 33, 68, 83, 64];
/// "cafe\u{301} Alpha" through the raw pipeline keeps the decomposed accent.
const CAFE_ALPHA_RAW: &[u32] = &[66, 64, 69, 68, 136, 223, 220, 32, 75, 79, 71, 64];
/// "cafe\u{301} Alpha" through the oracle's `Qwen2Tokenizer` rebuild composes it.
const CAFE_ALPHA_QWEN2: &[u32] = &[66, 64, 69, 127, 102, 220, 32, 75, 79, 71, 64];

/// The GPT-2 byte-level alphabet in sorted order, as
/// `tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet` sorts it.
fn byte_level_alphabet() -> Vec<char> {
    let mut bytes: Vec<u32> = (u32::from(b'!')..=u32::from(b'~'))
        .chain(0xA1..=0xAC)
        .chain(0xAE..=0xFF)
        .collect();
    let mut chars = bytes.clone();
    let mut next = 0;
    for byte in 0..256 {
        if !bytes.contains(&byte) {
            bytes.push(byte);
            chars.push(256 + next);
            next += 1;
        }
    }
    let mut alphabet: Vec<char> = chars
        .into_iter()
        .map(|code| char::from_u32(code).unwrap())
        .collect();
    alphabet.sort_unstable();
    alphabet
}

/// The byte-level BPE `tokenizer.json` of `aiperf-tokenizers`'
/// `write_bytelevel_fixture`: the byte alphabet, three merged vocabulary
/// entries without merges, a `ByteLevel` pre-tokenizer and decoder, and one
/// added special token.
fn bytelevel_tokenizer_json() -> Vec<u8> {
    let mut vocab: BTreeMap<String, u32> = byte_level_alphabet()
        .into_iter()
        .enumerate()
        .map(|(id, ch)| (ch.to_string(), id as u32))
        .collect();
    for (index, [a, b]) in [["A", "l"], ["Al", "p"], ["Ġ", "Alpha"]].iter().enumerate() {
        vocab.insert(format!("{a}{b}"), 256 + index as u32);
    }
    serde_json::to_vec(&serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": 259, "content": "<特|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "normalizer": null,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
        "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null, "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "vocab": vocab, "merges": []}
    }))
    .unwrap()
}

/// Write a toy repository: the byte-level `tokenizer.json`, `model_config`
/// as `config.json`, and a `LlamaTokenizerFast` `tokenizer_config.json`, as
/// the DeepSeek distill repositories declare.
fn write_identity_fixture(directory: &Path, model_config: &str) {
    std::fs::write(directory.join("tokenizer.json"), bytelevel_tokenizer_json()).unwrap();
    std::fs::write(directory.join("config.json"), model_config).unwrap();
    std::fs::write(directory.join("tokenizer_config.json"), LLAMA_FAST_CONFIG).unwrap();
}

/// Load the run-default tokenizer of a lowered spec exactly as the runtime
/// preparation sites do.
fn load_lowered_default(
    spec: &TokenizerSpec,
) -> Arc<dyn aiperf_core::model::exchange::TextTokenizer> {
    crate::kernel::preparation::load_spec_tokenizer(spec).expect("the lowered tokenizer loads")
}

/// Each per-model binding's `name_or_path`, for the bindings that have one.
fn per_model_name_or_path(spec: &TokenizerSpec) -> BTreeMap<String, String> {
    spec.per_model_identity
        .iter()
        .filter_map(|(model, identity)| Some((model.clone(), identity.name_or_path.clone()?)))
        .collect()
}

/// Each per-model binding's repository, for the bindings that have one.
fn per_model_repository(spec: &TokenizerSpec) -> BTreeMap<String, String> {
    spec.per_model_identity
        .iter()
        .filter_map(|(model, identity)| Some((model.clone(), identity.repository.clone()?)))
        .collect()
}

/// A binding's class pipeline name, as its archive identity records it.
fn pipeline(class: Option<ClassPipeline>) -> serde_json::Value {
    serde_json::to_value(class).expect("the class serializes")["pipeline"].clone()
}

fn lower_authored_tokenizer(
    authored: serde_json::Value,
    resolver: &dyn OnlineTokenizerSourceResolver,
) -> TokenizerSpec {
    let raw = RawValue::from_string(authored.to_string()).expect("valid authored tokenizer");
    AuthoredTokenizerV2::decode(&raw)
        .and_then(|policy| policy.lower(resolver))
        .expect("the policy lowers")
}

#[test]
fn oracle_name_or_path_is_the_repository_only_online() {
    assert_eq!(
        oracle_name_or_path(Some(DISTILL_LLAMA.to_owned()), false).as_deref(),
        Some(DISTILL_LLAMA)
    );
    assert_eq!(
        oracle_name_or_path(Some(DISTILL_LLAMA.to_owned()), true),
        None
    );
    assert_eq!(oracle_name_or_path(None, false), None);
}

/// A resolver double answering from a fixed table, so lowering and loading can
/// be exercised without the Hub: each authored name maps to a local source and
/// the identity an online (`Some`) or offline/local (`None`) resolution
/// reports.
struct IdentityTableResolver(BTreeMap<String, (String, Option<String>)>);

impl OnlineTokenizerSourceResolver for IdentityTableResolver {
    fn resolve_with_identity(
        &self,
        name: &str,
        _revision: &str,
        _trust_remote_code: bool,
    ) -> Result<ResolvedTokenizerSource> {
        let (source, name_or_path) = self
            .0
            .get(name)
            .cloned()
            .ok_or_else(|| anyhow!("unexpected tokenizer {name:?}"))?;
        Ok(ResolvedTokenizerSource {
            repository: name_or_path.clone(),
            source,
            name_or_path,
        })
    }
}

/// Lowering records the oracle identity of the default and of every
/// per-model binding, and the spec-driven loads
/// (the runtime default and the per-model tokenizers) select each class from
/// it: online Distill ids load the raw pipeline, while the same files under a
/// local path, or the same repositories resolved offline, load by class.
#[test]
fn lowering_carries_repository_identity_to_default_and_per_model_loads() {
    use crate::phase::execute::ramp_adaptive::{build_model_tokenizers, build_tokenizer};
    let llama = tempfile::tempdir().unwrap();
    write_identity_fixture(llama.path(), LLAMA_MODEL_CONFIG);
    let qwen = tempfile::tempdir().unwrap();
    write_identity_fixture(qwen.path(), QWEN2_MODEL_CONFIG);
    let local_qwen = tempfile::tempdir().unwrap();
    write_identity_fixture(local_qwen.path(), QWEN2_MODEL_CONFIG);
    let llama_dir = llama.path().to_str().unwrap().to_owned();
    let qwen_dir = qwen.path().to_str().unwrap().to_owned();
    let local_dir = local_qwen.path().to_str().unwrap().to_owned();
    let authored = serde_json::json!({
        "name": DISTILL_LLAMA,
        "per_model": {
            "llama": DISTILL_LLAMA,
            "qwen": DISTILL_QWEN,
            "local": local_dir,
        },
    });

    for online in [true, false] {
        let identity = |repository: &str| online.then(|| repository.to_owned());
        let resolver = IdentityTableResolver(BTreeMap::from([
            (
                DISTILL_LLAMA.to_owned(),
                (llama_dir.clone(), identity(DISTILL_LLAMA)),
            ),
            (
                DISTILL_QWEN.to_owned(),
                (qwen_dir.clone(), identity(DISTILL_QWEN)),
            ),
            (local_dir.clone(), (local_dir.clone(), None)),
        ]));
        let spec = lower_authored_tokenizer(authored.clone(), &resolver);
        assert_eq!(spec.name, llama_dir);
        assert_eq!(spec.per_model["qwen"], qwen_dir);
        assert_eq!(spec.per_model["local"], local_dir);
        assert_eq!(
            spec.identity.name_or_path,
            identity(DISTILL_LLAMA),
            "online={online}"
        );
        let expected_per_model: BTreeMap<String, String> = if online {
            BTreeMap::from([
                ("llama".to_owned(), DISTILL_LLAMA.to_owned()),
                ("qwen".to_owned(), DISTILL_QWEN.to_owned()),
            ])
        } else {
            BTreeMap::new()
        };
        assert_eq!(
            per_model_name_or_path(&spec),
            expected_per_model,
            "online={online}"
        );
        assert_eq!(spec.identity.repository, identity(DISTILL_LLAMA));
        assert_eq!(per_model_repository(&spec), per_model_name_or_path(&spec));
        assert_eq!(
            pipeline(spec.identity.class),
            if online { "from_file" } else { "llama" }
        );
        assert_eq!(
            pipeline(spec.per_model_identity["qwen"].class),
            if online { "from_file" } else { "qwen2" }
        );
        assert_eq!(pipeline(spec.per_model_identity["local"].class), "qwen2");
        assert_eq!(spec.model_name_or_path("local"), None);

        let (alpha_beta, cafe_alpha) = if online {
            (ALPHA_BETA_RAW, CAFE_ALPHA_RAW)
        } else {
            (ALPHA_BETA_LLAMA, CAFE_ALPHA_QWEN2)
        };
        let default = load_lowered_default(&spec);
        assert_eq!(
            default.encode("Alpha Beta").unwrap(),
            alpha_beta,
            "runtime default, online={online}"
        );
        let built = build_tokenizer(&spec).unwrap();
        assert_eq!(
            built.encode("Alpha Beta").unwrap(),
            alpha_beta,
            "response tokenizer, online={online}"
        );
        let by_model = build_model_tokenizers(&spec, &built).unwrap();
        assert!(
            !by_model.contains_key("llama"),
            "the default's model reuses it"
        );
        assert_eq!(
            by_model["qwen"].encode("cafe\u{301} Alpha").unwrap(),
            cafe_alpha,
            "per-model Distill-Qwen, online={online}"
        );
        assert_eq!(
            by_model["local"].encode("cafe\u{301} Alpha").unwrap(),
            CAFE_ALPHA_QWEN2,
            "a local directory loads by class whatever the Hub state"
        );
    }
}

/// A server-side tokenizer and the built-in placeholder resolve nothing
/// locally, so they carry no identity.
#[test]
fn server_and_builtin_tokenizers_carry_no_identity() {
    let resolver = IdentityTableResolver(BTreeMap::new());
    let server = lower_authored_tokenizer(
        serde_json::json!({"name": DISTILL_LLAMA, "server_url": "http://127.0.0.1:1"}),
        &resolver,
    );
    assert_eq!(server.identity.name_or_path, None);
    assert!(server.per_model_identity.is_empty());
    let raw =
        RawValue::from_string(serde_json::json!({"name": DISTILL_LLAMA}).to_string()).unwrap();
    let builtin = AuthoredTokenizerV2::decode(&raw).unwrap().lower_builtin();
    assert_eq!(builtin.identity.name_or_path, None);
    assert!(builtin.per_model_identity.is_empty());
}

/// One snapshot directory bound twice in one run, once through its Hub
/// repository id and once through its explicit local path, keeps both
/// identities: the Hub binding loads the raw pipeline and the local binding
/// the `LlamaTokenizer` class, whichever of them is the run default. Sharing
/// a tokenizer by source alone would hand one binding the other's class.
#[test]
fn hub_and_local_bindings_of_one_snapshot_keep_distinct_identities() {
    use crate::phase::execute::ramp_adaptive::{build_model_tokenizers, build_tokenizer};
    let snapshot = tempfile::tempdir().unwrap();
    write_identity_fixture(snapshot.path(), LLAMA_MODEL_CONFIG);
    let directory = snapshot.path().to_str().unwrap().to_owned();
    let resolver = IdentityTableResolver(BTreeMap::from([
        (
            DISTILL_LLAMA.to_owned(),
            (directory.clone(), Some(DISTILL_LLAMA.to_owned())),
        ),
        (directory.clone(), (directory.clone(), None)),
    ]));
    for (default_name, default_ids, other_ids) in [
        (DISTILL_LLAMA, ALPHA_BETA_RAW, ALPHA_BETA_LLAMA),
        (directory.as_str(), ALPHA_BETA_LLAMA, ALPHA_BETA_RAW),
    ] {
        let spec = lower_authored_tokenizer(
            serde_json::json!({
                "name": default_name,
                "per_model": {"hub": DISTILL_LLAMA, "local": &directory},
            }),
            &resolver,
        );
        let case = format!("default {default_name}");
        assert_eq!(spec.name, directory, "{case}");
        assert_eq!(spec.per_model["hub"], directory, "{case}");
        assert_eq!(spec.per_model["local"], directory, "{case}");
        assert_eq!(
            spec.model_name_or_path("hub"),
            Some(DISTILL_LLAMA),
            "{case}"
        );
        assert_eq!(spec.model_name_or_path("local"), None, "{case}");

        assert_eq!(
            load_lowered_default(&spec).encode("Alpha Beta").unwrap(),
            default_ids,
            "runtime default, {case}"
        );
        let built = build_tokenizer(&spec).unwrap();
        assert_eq!(
            built.encode("Alpha Beta").unwrap(),
            default_ids,
            "response tokenizer, {case}"
        );
        let by_model = build_model_tokenizers(&spec, &built).unwrap();
        let other = if default_name == DISTILL_LLAMA {
            "local"
        } else {
            "hub"
        };
        assert_eq!(
            by_model.keys().map(String::as_str).collect::<Vec<_>>(),
            vec![other],
            "only the binding that differs from the default keeps an override, {case}"
        );
        assert_eq!(
            by_model[other].encode("Alpha Beta").unwrap(),
            other_ids,
            "{other} binding, {case}"
        );
    }
}

/// Hub routes serving the Distill-Llama toy repository at `commit`, reached
/// from the short alias `DeepSeek-R1-Distill-Llama-8B` through the Hub search
/// as the oracle's `_resolve_aliases` reaches it.
fn distill_llama_routes(commit: &str) -> Vec<(String, Vec<u8>)> {
    let files = ["tokenizer.json", "config.json", "tokenizer_config.json"];
    vec![
        (
            "/api/models?search=DeepSeek-R1-Distill-Llama-8B&limit=50".into(),
            serde_json::to_vec(&serde_json::json!([{"id": DISTILL_LLAMA, "downloads": 10}]))
                .unwrap(),
        ),
        (
            format!("/api/models/{DISTILL_LLAMA}/revision/locked"),
            revision_metadata(commit, &files),
        ),
        (
            format!("/{DISTILL_LLAMA}/resolve/{commit}/tokenizer.json"),
            bytelevel_tokenizer_json(),
        ),
        (
            format!("/{DISTILL_LLAMA}/resolve/{commit}/config.json"),
            LLAMA_MODEL_CONFIG.as_bytes().to_vec(),
        ),
        (
            format!("/{DISTILL_LLAMA}/resolve/{commit}/tokenizer_config.json"),
            LLAMA_FAST_CONFIG.as_bytes().to_vec(),
        ),
    ]
}

/// End to end through the native Hub resolver, lowering and the runtime
/// loader: an online resolution of the Distill-Llama alias loads under the
/// alias-resolved repository id (raw ids), and the same cached snapshot
/// resolved offline loads under its directory path (Llama ids). A local path
/// reports no identity.
#[test]
fn hub_resolution_loads_under_the_repository_online_and_the_snapshot_path_offline() {
    if ran_in_mock_hub_child(concat!(
        module_path!(),
        "::",
        stringify!(hub_resolution_loads_under_the_repository_online_and_the_snapshot_path_offline)
    )) {
        return;
    }
    let commit = "d".repeat(40);
    let fetcher = Arc::new(RoutedHubFetcher::new(distill_llama_routes(&commit)));
    let cache = tempfile::tempdir().unwrap();
    let resolver =
        NativeOnlineTokenizerSourceResolver::new(fetcher.clone(), cache.path().to_path_buf());
    let authored =
        serde_json::json!({"name": "DeepSeek-R1-Distill-Llama-8B", "revision": "locked"});

    let online = resolver
        .resolve_with_identity("DeepSeek-R1-Distill-Llama-8B", "locked", false)
        .unwrap();
    assert_eq!(online.repository.as_deref(), Some(DISTILL_LLAMA));
    assert_eq!(online.name_or_path.as_deref(), Some(DISTILL_LLAMA));
    let spec = lower_authored_tokenizer(authored.clone(), &resolver);
    assert_eq!(spec.name, online.source);
    assert_eq!(spec.identity.name_or_path.as_deref(), Some(DISTILL_LLAMA));
    assert_eq!(
        load_lowered_default(&spec).encode("Alpha Beta").unwrap(),
        ALPHA_BETA_RAW
    );

    // The snapshot directory itself, loaded by path, selects the class.
    let by_path = resolver
        .resolve_with_identity(&online.source, "locked", false)
        .unwrap();
    assert_eq!(by_path.source, online.source);
    assert_eq!(by_path.name_or_path, None);

    // SAFETY: this test runs in its own child process (ran_in_mock_hub_child);
    // the process-global environment is not shared with any other test.
    unsafe { std::env::set_var("HF_HUB_OFFLINE", "1") };
    let offline = resolver
        .resolve_with_identity("DeepSeek-R1-Distill-Llama-8B", "locked", false)
        .unwrap();
    assert_eq!(
        offline.source, online.source,
        "the offline run reuses the cache"
    );
    assert_eq!(offline.repository.as_deref(), Some(DISTILL_LLAMA));
    assert_eq!(offline.name_or_path, None);
    let spec = lower_authored_tokenizer(authored, &resolver);
    assert_eq!(spec.identity.name_or_path, None);
    assert_eq!(
        load_lowered_default(&spec).encode("Alpha Beta").unwrap(),
        ALPHA_BETA_LLAMA
    );
}

/// The authored binding of the controller-identity regressions: the
/// Distill-Llama default plus per-model Distill-Llama and Distill-Qwen.
fn controller_identity_authored() -> serde_json::Value {
    serde_json::json!({
        "name": DISTILL_LLAMA,
        "per_model": {"llama": DISTILL_LLAMA, "qwen": DISTILL_QWEN},
    })
}

/// Lower [`controller_identity_authored`] through the production Hub
/// resolver, which takes every directory from the controller, and assert what
/// the default and the per-model Distill-Qwen binding encode.
fn assert_controller_identity_loads(
    llama_dir: &str,
    qwen_dir: &str,
    expected_default: Option<&str>,
    expected_qwen: Option<&str>,
    context: &str,
) {
    use crate::phase::execute::ramp_adaptive::{build_model_tokenizers, build_tokenizer};
    let resolver = HfHubOnlineTokenizerSourceResolver::default();
    let spec = lower_authored_tokenizer(controller_identity_authored(), &resolver);
    assert_eq!(spec.name, llama_dir, "{context}");
    assert_eq!(spec.per_model["qwen"], qwen_dir, "{context}");
    assert_eq!(
        spec.identity.name_or_path.as_deref(),
        expected_default,
        "{context}"
    );
    assert_eq!(spec.model_name_or_path("qwen"), expected_qwen, "{context}");
    let alpha_beta = if expected_default.is_some() {
        ALPHA_BETA_RAW
    } else {
        ALPHA_BETA_LLAMA
    };
    let cafe_alpha = if expected_qwen.is_some() {
        CAFE_ALPHA_RAW
    } else {
        CAFE_ALPHA_QWEN2
    };
    assert_eq!(
        load_lowered_default(&spec).encode("Alpha Beta").unwrap(),
        alpha_beta,
        "runtime default, {context}"
    );
    let built = build_tokenizer(&spec).unwrap();
    assert_eq!(
        built.encode("Alpha Beta").unwrap(),
        alpha_beta,
        "response tokenizer, {context}"
    );
    assert_eq!(
        build_model_tokenizers(&spec, &built).unwrap()["qwen"]
            .encode("cafe\u{301} Alpha")
            .unwrap(),
        cafe_alpha,
        "per-model Distill-Qwen, {context}"
    );
}

/// Set or clear the worker group's own offline switch.
///
/// # Safety
///
/// Only from a test running in its own child process.
unsafe fn set_worker_offline(offline: bool) {
    // SAFETY: the caller's child process owns its environment.
    unsafe {
        if offline {
            std::env::set_var("HF_HUB_OFFLINE", "1");
        } else {
            std::env::remove_var("HF_HUB_OFFLINE");
        }
    }
}

/// A same-host worker group loads each controller directory under the
/// controller's own `name_or_path` decision from
/// `AIPERF_RESOLVED_TOKENIZER_NAME_OR_PATH`, per binding and whatever the
/// worker's own offline environment says: a controller that resolved online
/// makes an offline worker load under the repository, and a controller that
/// resolved offline makes an online worker load by path. Without a decision
/// (absent, malformed, or non-string entry) the directory loads by path.
#[test]
fn same_host_workers_follow_the_controller_name_or_path_decision() {
    use aiperf_core::model::distributed::{
        RESOLVED_TOKENIZER_NAME_OR_PATH_ENV, RESOLVED_TOKENIZER_REPOSITORY_ENV,
        RESOLVED_TOKENIZERS_ENV,
    };
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(same_host_workers_follow_the_controller_name_or_path_decision)
        ),
        &[
            ("HF_HUB_OFFLINE", None),
            ("TRANSFORMERS_OFFLINE", None),
            (RESOLVED_TOKENIZERS_ENV, None),
            (RESOLVED_TOKENIZER_NAME_OR_PATH_ENV, None),
            (RESOLVED_TOKENIZER_REPOSITORY_ENV, None),
        ],
    ) {
        return;
    }
    let llama = tempfile::tempdir().unwrap();
    write_identity_fixture(llama.path(), LLAMA_MODEL_CONFIG);
    let qwen = tempfile::tempdir().unwrap();
    write_identity_fixture(qwen.path(), QWEN2_MODEL_CONFIG);
    let llama_dir = llama.path().to_str().unwrap().to_owned();
    let qwen_dir = qwen.path().to_str().unwrap().to_owned();
    // SAFETY: this test runs in its own child process (ran_in_child); the
    // process-global environment is not shared with any other test.
    unsafe {
        std::env::set_var(
            RESOLVED_TOKENIZERS_ENV,
            serde_json::json!({ DISTILL_LLAMA: &llama_dir, DISTILL_QWEN: &qwen_dir }).to_string(),
        );
    }
    let decide = |decisions: Option<String>| {
        // SAFETY: as above.
        unsafe {
            match decisions {
                Some(json) => std::env::set_var(RESOLVED_TOKENIZER_NAME_OR_PATH_ENV, json),
                None => std::env::remove_var(RESOLVED_TOKENIZER_NAME_OR_PATH_ENV),
            }
        }
    };

    for worker_offline in [false, true] {
        // SAFETY: as above.
        unsafe { set_worker_offline(worker_offline) };
        let context =
            |controller: &str| format!("controller {controller}, worker offline={worker_offline}");

        decide(Some(
            serde_json::json!({ DISTILL_LLAMA: DISTILL_LLAMA, DISTILL_QWEN: DISTILL_QWEN })
                .to_string(),
        ));
        assert_controller_identity_loads(
            &llama_dir,
            &qwen_dir,
            Some(DISTILL_LLAMA),
            Some(DISTILL_QWEN),
            &context("online"),
        );

        decide(Some(
            serde_json::json!({ DISTILL_LLAMA: null, DISTILL_QWEN: null }).to_string(),
        ));
        assert_controller_identity_loads(&llama_dir, &qwen_dir, None, None, &context("offline"));

        decide(Some(
            serde_json::json!({ DISTILL_LLAMA: DISTILL_LLAMA, DISTILL_QWEN: null }).to_string(),
        ));
        assert_controller_identity_loads(
            &llama_dir,
            &qwen_dir,
            Some(DISTILL_LLAMA),
            None,
            &context("per binding"),
        );

        for (no_decision, label) in [
            (None, "without a decision map"),
            (Some("not json".to_owned()), "with a malformed map"),
            (
                Some(serde_json::json!({ DISTILL_LLAMA: 5 }).to_string()),
                "with a non-string entry",
            ),
        ] {
            decide(no_decision);
            assert_controller_identity_loads(&llama_dir, &qwen_dir, None, None, &context(label));
        }
    }

    // The resolver reports the decision, never a validation repository.
    decide(Some(
        serde_json::json!({ DISTILL_LLAMA: DISTILL_LLAMA }).to_string(),
    ));
    let resolved = HfHubOnlineTokenizerSourceResolver::default()
        .resolve_with_identity(DISTILL_LLAMA, "main", false)
        .unwrap();
    assert_eq!(resolved.source, llama_dir);
    assert_eq!(resolved.repository, None, "no validation summary is logged");
    assert_eq!(resolved.name_or_path.as_deref(), Some(DISTILL_LLAMA));
}

/// A cross-host worker group loads each shipped directory under the
/// `name_or_path` decision the authenticated tokenizer-ready signal carried,
/// per binding and whatever its own offline environment says. A frame with
/// no decision applies the compatibility rule: the signalled repository
/// while the worker is online, the directory path offline.
#[cfg(feature = "distributed")]
#[test]
fn cross_host_workers_follow_the_signalled_name_or_path_decision() {
    if crate::runtime::test_isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(cross_host_workers_follow_the_signalled_name_or_path_decision)
        ),
        &[
            ("HF_HUB_OFFLINE", None),
            ("TRANSFORMERS_OFFLINE", None),
            (
                aiperf_core::model::distributed::RESOLVED_TOKENIZERS_ENV,
                None,
            ),
            (
                aiperf_core::model::distributed::RESOLVED_TOKENIZER_NAME_OR_PATH_ENV,
                None,
            ),
        ],
    ) {
        return;
    }
    let llama = tempfile::tempdir().unwrap();
    write_identity_fixture(llama.path(), LLAMA_MODEL_CONFIG);
    let qwen = tempfile::tempdir().unwrap();
    write_identity_fixture(qwen.path(), QWEN2_MODEL_CONFIG);
    let llama_dir = llama.path().to_str().unwrap().to_owned();
    let qwen_dir = qwen.path().to_str().unwrap().to_owned();
    let hooks = ShippedTokenizerHooks::install();
    let signal = |llama_decision: Option<Option<&str>>, qwen_decision: Option<Option<&str>>| {
        for (name, directory, decision) in [
            (DISTILL_LLAMA, llama.path(), llama_decision),
            (DISTILL_QWEN, qwen.path(), qwen_decision),
        ] {
            hooks.ship(
                name,
                ShippedTokenizer {
                    directory: Some(directory.to_path_buf()),
                    repository: Some(name.to_owned()),
                    name_or_path: decision.map(|decision| decision.map(str::to_owned)),
                },
            );
        }
    };

    for worker_offline in [false, true] {
        // SAFETY: this test runs in its own child process (ran_in_child); the
        // process-global environment is not shared with any other test.
        unsafe { set_worker_offline(worker_offline) };
        let context =
            |controller: &str| format!("controller {controller}, worker offline={worker_offline}");

        signal(Some(Some(DISTILL_LLAMA)), Some(Some(DISTILL_QWEN)));
        assert_controller_identity_loads(
            &llama_dir,
            &qwen_dir,
            Some(DISTILL_LLAMA),
            Some(DISTILL_QWEN),
            &context("online"),
        );

        signal(Some(None), Some(None));
        assert_controller_identity_loads(&llama_dir, &qwen_dir, None, None, &context("offline"));

        signal(Some(Some(DISTILL_LLAMA)), Some(None));
        assert_controller_identity_loads(
            &llama_dir,
            &qwen_dir,
            Some(DISTILL_LLAMA),
            None,
            &context("per binding"),
        );

        // A frame without a decision: the repository alone, read under the
        // worker's own offline environment.
        signal(None, None);
        let undecided = |repository| (!worker_offline).then_some(repository);
        assert_controller_identity_loads(
            &llama_dir,
            &qwen_dir,
            undecided(DISTILL_LLAMA),
            undecided(DISTILL_QWEN),
            &context("undecided"),
        );
    }
}

/// With no shipped directory, the worker still resolves through its own online
/// or offline path, then applies the controller's three-state identity. In
/// particular an online worker downloads for an offline controller before the
/// by-path override, while an offline worker reuses that cache under the online
/// controller's repository identity. An absent decision keeps the worker-derived
/// identity.
#[test]
fn no_directory_pinned_fallback_applies_controller_decision_after_resolution() {
    use aiperf_core::model::distributed::{
        RESOLVED_TOKENIZER_NAME_OR_PATH_ENV, RESOLVED_TOKENIZER_REPOSITORY_ENV,
        RESOLVED_TOKENIZERS_ENV,
    };
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(no_directory_pinned_fallback_applies_controller_decision_after_resolution)
        ),
        &[
            ("HF_HUB_OFFLINE", None),
            ("TRANSFORMERS_OFFLINE", None),
            ("HF_HUB_CACHE", None),
            ("HUGGINGFACE_HUB_CACHE", None),
            ("HF_HOME", None),
            ("AIPERF_CACHE_DIR", None),
            (RESOLVED_TOKENIZERS_ENV, None),
            (RESOLVED_TOKENIZER_NAME_OR_PATH_ENV, None),
            (RESOLVED_TOKENIZER_REPOSITORY_ENV, None),
        ],
    ) {
        return;
    }
    pin_empty_hf_cache();
    const ALIAS: &str = "DeepSeek-R1-Distill-Llama-8B";
    let commit = "e".repeat(40);
    let fetcher = Arc::new(RoutedHubFetcher::new(distill_llama_routes(&commit)));
    let cache = tempfile::tempdir().unwrap();
    let resolver =
        NativeOnlineTokenizerSourceResolver::new(fetcher.clone(), cache.path().to_path_buf());
    let authored = serde_json::json!({"name": ALIAS, "revision": "locked"});
    // SAFETY: this child process owns its environment. The empty directory map
    // forces every resolution through the no-directory fallback.
    unsafe { std::env::set_var(RESOLVED_TOKENIZERS_ENV, "{}") };
    let decide = |decision: Option<serde_json::Value>| {
        // SAFETY: as above.
        unsafe {
            match decision {
                Some(json) => {
                    std::env::set_var(RESOLVED_TOKENIZER_NAME_OR_PATH_ENV, json.to_string())
                }
                None => std::env::remove_var(RESOLVED_TOKENIZER_NAME_OR_PATH_ENV),
            }
        }
    };

    // Cold cache, offline controller, online worker: the mock Hub artifacts
    // are really downloaded before the controller's by-path decision is applied.
    decide(Some(serde_json::json!({ALIAS: null})));
    unsafe { set_worker_offline(false) };
    let resolved = resolver
        .resolve_with_identity(ALIAS, "locked", false)
        .unwrap();
    assert_eq!(resolved.repository.as_deref(), Some(DISTILL_LLAMA));
    assert_eq!(resolved.name_or_path, None);
    assert!(
        fetcher.requested("/resolve/") > 0,
        "the online worker must reach the mock Hub before the by-path override"
    );
    let spec = lower_authored_tokenizer(authored.clone(), &resolver);
    assert_eq!(spec.identity.name_or_path, None);
    assert_eq!(
        load_lowered_default(&spec).encode("Alpha Beta").unwrap(),
        ALPHA_BETA_LLAMA
    );

    // The opposite offline split reuses that completed cache but retains the
    // online controller's repository identity through resolver and lowering.
    let requests_before_offline = fetcher.requested("");
    decide(Some(serde_json::json!({ALIAS: DISTILL_LLAMA})));
    unsafe { set_worker_offline(true) };
    let resolved = resolver
        .resolve_with_identity(ALIAS, "locked", false)
        .unwrap();
    assert_eq!(resolved.name_or_path.as_deref(), Some(DISTILL_LLAMA));
    let spec = lower_authored_tokenizer(authored.clone(), &resolver);
    assert_eq!(spec.identity.name_or_path.as_deref(), Some(DISTILL_LLAMA));
    assert_eq!(
        load_lowered_default(&spec).encode("Alpha Beta").unwrap(),
        ALPHA_BETA_RAW
    );
    assert_eq!(
        fetcher.requested(""),
        requests_before_offline,
        "an offline cache hit must not issue another Hub request"
    );

    // No controller decision keeps the worker-derived identity, not an
    // offline override.
    decide(None);
    unsafe { set_worker_offline(false) };
    assert_eq!(
        resolver
            .resolve_with_identity(ALIAS, "locked", false)
            .unwrap()
            .name_or_path
            .as_deref(),
        Some(DISTILL_LLAMA)
    );
    unsafe { set_worker_offline(true) };
    assert_eq!(
        resolver
            .resolve_with_identity(ALIAS, "locked", false)
            .unwrap()
            .name_or_path,
        None
    );

    // A cold offline cache fails closed; the controller decision never turns
    // the worker back into an online client.
    decide(Some(serde_json::json!({ALIAS: DISTILL_LLAMA})));
    let cold_cache = tempfile::tempdir().unwrap();
    let cold_resolver =
        NativeOnlineTokenizerSourceResolver::new(fetcher.clone(), cold_cache.path().to_path_buf());
    let requests_before_cold_miss = fetcher.requested("");
    assert!(
        cold_resolver
            .resolve_with_identity(ALIAS, "locked", false)
            .is_err()
    );
    assert_eq!(fetcher.requested(""), requests_before_cold_miss);
}

/// The main-revision no-directory fallback resolves through the worker's own
/// online or offline path before applying the controller's identity, including
/// an actual download for an offline controller with an online worker.
#[test]
fn no_directory_main_fallback_applies_controller_decision_after_resolution() {
    use aiperf_core::model::distributed::{
        RESOLVED_TOKENIZER_NAME_OR_PATH_ENV, RESOLVED_TOKENIZER_REPOSITORY_ENV,
        RESOLVED_TOKENIZERS_ENV,
    };
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(no_directory_main_fallback_applies_controller_decision_after_resolution)
        ),
        &[
            ("HF_HUB_OFFLINE", None),
            ("TRANSFORMERS_OFFLINE", None),
            ("HF_HUB_CACHE", None),
            ("HUGGINGFACE_HUB_CACHE", None),
            ("HF_HOME", None),
            ("AIPERF_CACHE_DIR", None),
            (RESOLVED_TOKENIZERS_ENV, None),
            (RESOLVED_TOKENIZER_NAME_OR_PATH_ENV, None),
            (RESOLVED_TOKENIZER_REPOSITORY_ENV, None),
        ],
    ) {
        return;
    }
    pin_empty_hf_cache();
    let commit = "f".repeat(40);
    let fetcher = Arc::new(RoutedHubFetcher::new(distill_llama_routes(&commit)));
    fetcher.set(
        &format!("/api/models/{DISTILL_LLAMA}/revision/main"),
        HubReply::Body(revision_metadata(
            &commit,
            &["tokenizer.json", "config.json", "tokenizer_config.json"],
        )),
    );
    let cache = tempfile::tempdir().unwrap();
    let resolver =
        NativeOnlineTokenizerSourceResolver::new(fetcher.clone(), cache.path().to_path_buf());
    let authored = serde_json::json!({"name": DISTILL_LLAMA});
    // SAFETY: this child process owns its environment. The empty directory map
    // forces every resolution through the no-directory fallback.
    unsafe { std::env::set_var(RESOLVED_TOKENIZERS_ENV, "{}") };
    let decide = |decision: Option<serde_json::Value>| {
        // SAFETY: as above.
        unsafe {
            match decision {
                Some(json) => {
                    std::env::set_var(RESOLVED_TOKENIZER_NAME_OR_PATH_ENV, json.to_string())
                }
                None => std::env::remove_var(RESOLVED_TOKENIZER_NAME_OR_PATH_ENV),
            }
        }
    };

    // Cold cache, offline controller, online worker: the main-revision files
    // are downloaded before the controller's by-path decision is applied.
    decide(Some(serde_json::json!({DISTILL_LLAMA: null})));
    unsafe { set_worker_offline(false) };
    let resolved = resolver
        .resolve_with_identity(DISTILL_LLAMA, "main", false)
        .unwrap();
    assert_eq!(resolved.name_or_path, None);
    assert!(fetcher.requested("/resolve/") > 0);
    let spec = lower_authored_tokenizer(authored.clone(), &resolver);
    assert_eq!(spec.identity.name_or_path, None);
    assert_eq!(
        load_lowered_default(&spec).encode("Alpha Beta").unwrap(),
        ALPHA_BETA_LLAMA
    );

    // An online controller with an offline worker reuses that cache under the
    // repository identity and issues no new Hub request.
    let requests_before_offline = fetcher.requested("");
    decide(Some(serde_json::json!({DISTILL_LLAMA: DISTILL_LLAMA})));
    unsafe { set_worker_offline(true) };
    let resolved = resolver
        .resolve_with_identity(DISTILL_LLAMA, "main", false)
        .unwrap();
    assert_eq!(resolved.name_or_path.as_deref(), Some(DISTILL_LLAMA));
    let spec = lower_authored_tokenizer(authored.clone(), &resolver);
    assert_eq!(spec.identity.name_or_path.as_deref(), Some(DISTILL_LLAMA));
    assert_eq!(
        load_lowered_default(&spec).encode("Alpha Beta").unwrap(),
        ALPHA_BETA_RAW
    );
    assert_eq!(fetcher.requested(""), requests_before_offline);

    // No decision preserves the worker-derived identity in both online
    // and offline modes.
    decide(None);
    unsafe { set_worker_offline(false) };
    assert_eq!(
        resolver
            .resolve_with_identity(DISTILL_LLAMA, "main", false)
            .unwrap()
            .name_or_path
            .as_deref(),
        Some(DISTILL_LLAMA)
    );
    unsafe { set_worker_offline(true) };
    assert_eq!(
        resolver
            .resolve_with_identity(DISTILL_LLAMA, "main", false)
            .unwrap()
            .name_or_path,
        None
    );

    let cold_cache = tempfile::tempdir().unwrap();
    let cold_resolver =
        NativeOnlineTokenizerSourceResolver::new(fetcher.clone(), cold_cache.path().to_path_buf());
    let requests_before_cold_miss = fetcher.requested("");
    assert!(
        cold_resolver
            .resolve_with_identity(DISTILL_LLAMA, "main", false)
            .is_err()
    );
    assert_eq!(fetcher.requested(""), requests_before_cold_miss);
}

/// A cross-host tokenizer-ready signal with no directory uses the same
/// fallback and carries its three-state decision into default and per-model
/// identities. The loaded classes prove this is not just a returned-field check.
#[cfg(feature = "distributed")]
#[test]
fn cross_host_no_directory_fallback_preserves_default_and_per_model_identity() {
    use aiperf_core::model::distributed::{
        RESOLVED_TOKENIZER_NAME_OR_PATH_ENV, RESOLVED_TOKENIZER_REPOSITORY_ENV,
        RESOLVED_TOKENIZERS_ENV,
    };
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(cross_host_no_directory_fallback_preserves_default_and_per_model_identity)
        ),
        &[
            ("HF_HUB_OFFLINE", None),
            ("TRANSFORMERS_OFFLINE", None),
            ("HF_HUB_CACHE", None),
            ("HUGGINGFACE_HUB_CACHE", None),
            ("HF_HOME", None),
            ("AIPERF_CACHE_DIR", None),
            (RESOLVED_TOKENIZERS_ENV, None),
            (RESOLVED_TOKENIZER_NAME_OR_PATH_ENV, None),
            (RESOLVED_TOKENIZER_REPOSITORY_ENV, None),
        ],
    ) {
        return;
    }
    pin_empty_hf_cache();
    let commit = "a".repeat(40);
    let fetcher = Arc::new(RoutedHubFetcher::new(distill_llama_routes(&commit)));
    fetcher.set(
        &format!("/api/models/{DISTILL_LLAMA}/revision/main"),
        HubReply::Body(revision_metadata(
            &commit,
            &["tokenizer.json", "config.json", "tokenizer_config.json"],
        )),
    );
    let cache = tempfile::tempdir().unwrap();
    let resolver =
        NativeOnlineTokenizerSourceResolver::new(fetcher.clone(), cache.path().to_path_buf());
    let authored = serde_json::json!({
        "name": DISTILL_LLAMA,
        "per_model": {"llama": DISTILL_LLAMA},
    });
    let hooks = ShippedTokenizerHooks::install();
    let assert_case =
        |decision: Option<Option<&str>>, worker_offline: bool, expected_identity: Option<&str>| {
            hooks.ship(
                DISTILL_LLAMA,
                ShippedTokenizer {
                    directory: None,
                    repository: Some(DISTILL_LLAMA.to_owned()),
                    name_or_path: decision.map(|decision| decision.map(str::to_owned)),
                },
            );
            assert!(
                resolve_from_controller(DISTILL_LLAMA).is_none(),
                "a cross-host signal without a directory enters the fallback"
            );
            // SAFETY: this test runs in its own child process.
            unsafe { set_worker_offline(worker_offline) };
            let resolved = resolver
                .resolve_with_identity(DISTILL_LLAMA, "main", false)
                .unwrap();
            assert_eq!(resolved.name_or_path.as_deref(), expected_identity);
            let spec = lower_authored_tokenizer(authored.clone(), &resolver);
            assert_eq!(spec.identity.name_or_path.as_deref(), expected_identity);
            let expected_per_model = expected_identity
                .map(|identity| BTreeMap::from([("llama".to_owned(), identity.to_owned())]))
                .unwrap_or_default();
            assert_eq!(per_model_name_or_path(&spec), expected_per_model);
            let expected_encoding = if expected_identity.is_some() {
                ALPHA_BETA_RAW
            } else {
                ALPHA_BETA_LLAMA
            };
            assert_eq!(
                load_lowered_default(&spec).encode("Alpha Beta").unwrap(),
                expected_encoding
            );
        };

    assert_case(Some(None), false, None);
    let requests_before_offline = fetcher.requested("");
    assert_case(Some(Some(DISTILL_LLAMA)), true, Some(DISTILL_LLAMA));
    assert_eq!(fetcher.requested(""), requests_before_offline);

    assert_case(None, false, Some(DISTILL_LLAMA));
    let requests_before_legacy_offline = fetcher.requested("");
    assert_case(None, true, None);
    assert_eq!(fetcher.requested(""), requests_before_legacy_offline);

    // The concrete hf-hub resolver follows the same cross-host decisions from
    // a completed cache, including per-model identity and loaded class choice.
    let hf_cache = tempfile::tempdir().unwrap();
    let model = hf_cache
        .path()
        .join("models--deepseek-ai--DeepSeek-R1-Distill-Llama-8B");
    let commit = "b".repeat(40);
    let snapshot = model.join("snapshots").join(&commit);
    std::fs::create_dir_all(model.join("refs")).unwrap();
    std::fs::create_dir_all(&snapshot).unwrap();
    std::fs::write(model.join("refs/main"), &commit).unwrap();
    write_identity_fixture(&snapshot, LLAMA_MODEL_CONFIG);
    // SAFETY: this child process owns its environment.
    unsafe { std::env::set_var("HF_HUB_CACHE", hf_cache.path()) };
    let hf_resolver = HfHubOnlineTokenizerSourceResolver::default();
    for (decision, expected_identity) in [
        (Some(Some(DISTILL_LLAMA)), Some(DISTILL_LLAMA)),
        (Some(None), None),
        (None, None),
    ] {
        hooks.ship(
            DISTILL_LLAMA,
            ShippedTokenizer {
                directory: None,
                repository: Some(DISTILL_LLAMA.to_owned()),
                name_or_path: decision.map(|decision| decision.map(str::to_owned)),
            },
        );
        // SAFETY: this test runs in its own child process.
        unsafe { set_worker_offline(true) };
        let resolved = hf_resolver
            .resolve_with_identity(DISTILL_LLAMA, "main", false)
            .unwrap();
        assert_eq!(resolved.name_or_path.as_deref(), expected_identity);
        let spec = lower_authored_tokenizer(authored.clone(), &hf_resolver);
        assert_eq!(spec.identity.name_or_path.as_deref(), expected_identity);
        let expected_per_model = expected_identity
            .map(|identity| BTreeMap::from([("llama".to_owned(), identity.to_owned())]))
            .unwrap_or_default();
        assert_eq!(per_model_name_or_path(&spec), expected_per_model);
        let expected_encoding = if expected_identity.is_some() {
            ALPHA_BETA_RAW
        } else {
            ALPHA_BETA_LLAMA
        };
        assert_eq!(
            load_lowered_default(&spec).encode("Alpha Beta").unwrap(),
            expected_encoding
        );
    }
}

/// A same-host worker restores under the controller's canonical repository,
/// not the authored alias, while an alias-sensitive mismatch still refuses.
#[test]
fn same_host_offline_alias_preserves_controller_repository_for_archive() {
    use aiperf_core::model::distributed::{
        RESOLVED_TOKENIZER_NAME_OR_PATH_ENV, RESOLVED_TOKENIZER_REPOSITORY_ENV,
        RESOLVED_TOKENIZERS_ENV,
    };
    const ALIAS: &str = "DeepSeek-R1-Distill-Llama-8B";
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(same_host_offline_alias_preserves_controller_repository_for_archive)
        ),
        &[
            ("HF_HUB_OFFLINE", None),
            ("TRANSFORMERS_OFFLINE", None),
            ("HF_HUB_CACHE", None),
            ("HUGGINGFACE_HUB_CACHE", None),
            ("HF_HOME", None),
            ("AIPERF_CACHE_DIR", None),
            (RESOLVED_TOKENIZERS_ENV, None),
            (RESOLVED_TOKENIZER_NAME_OR_PATH_ENV, None),
            (RESOLVED_TOKENIZER_REPOSITORY_ENV, None),
        ],
    ) {
        return;
    }
    let cache = tempfile::tempdir().unwrap();
    let model = cache
        .path()
        .join("models--deepseek-ai--DeepSeek-R1-Distill-Llama-8B");
    let commit = "c".repeat(40);
    let snapshot = model.join("snapshots").join(&commit);
    std::fs::create_dir_all(model.join("refs")).unwrap();
    std::fs::create_dir_all(&snapshot).unwrap();
    std::fs::write(model.join("refs/main"), &commit).unwrap();
    write_identity_fixture(&snapshot, LLAMA_MODEL_CONFIG);
    // SAFETY: this test runs in its own child process.
    unsafe {
        std::env::set_var("HF_HUB_CACHE", cache.path());
        std::env::set_var("HF_HOME", cache.path().join("home"));
        std::env::set_var("AIPERF_CACHE_DIR", cache.path().join("aiperf-cache"));
        set_worker_offline(true);
    }
    let resolver = HfHubOnlineTokenizerSourceResolver::default();
    let authored = serde_json::json!({"name": ALIAS});
    // The publisher has no RESOLVED_* variables at all: its concrete HF Hub
    // resolver must use the pinned cache, never the controller or AIPerf cache.
    let publisher = lower_authored_tokenizer(authored.clone(), &resolver);
    assert_eq!(publisher.identity.name_or_path, None);
    assert_eq!(
        publisher.identity.repository.as_deref(),
        Some(DISTILL_LLAMA)
    );
    assert_eq!(pipeline(publisher.identity.class), "llama");
    assert_eq!(
        load_lowered_default(&publisher)
            .encode("Alpha Beta")
            .unwrap(),
        ALPHA_BETA_LLAMA
    );

    let run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
    let scheduled: ScheduledWorkloadConfigV2 = serde_json::from_value(serde_json::json!({
        "worker_count": 1,
        "dataset": {"type": "file", "path": "/unused", "format": "", "entries": 1},
        "tokenizer": {"name": ALIAS}, "phases": [],
    }))
    .unwrap();
    let publisher_digest = scheduled_corpus_request(&run, &scheduled, &publisher).unwrap();
    let provenance = crate::phase::precache::build_archive_config_provenance(
        &run,
        "scheduled",
        "http",
        "Scheduled",
        Some(&publisher),
    );
    let source = snapshot.to_str().unwrap();
    // SAFETY: as above. The worker receives all three same-host maps.
    unsafe {
        std::env::set_var(
            RESOLVED_TOKENIZERS_ENV,
            serde_json::json!({ALIAS: source}).to_string(),
        );
        std::env::set_var(
            RESOLVED_TOKENIZER_NAME_OR_PATH_ENV,
            serde_json::json!({ALIAS: null}).to_string(),
        );
        std::env::set_var(
            RESOLVED_TOKENIZER_REPOSITORY_ENV,
            serde_json::json!({ALIAS: DISTILL_LLAMA}).to_string(),
        );
    }
    let worker = lower_authored_tokenizer(authored.clone(), &resolver);
    assert_eq!(worker.identity.name_or_path, None);
    assert_eq!(worker.identity.repository, publisher.identity.repository);
    assert_eq!(worker.identity.class, publisher.identity.class);
    assert_eq!(
        scheduled_corpus_request(&run, &scheduled, &worker).unwrap(),
        publisher_digest
    );
    crate::phase::precache::check_archive_provenance_compatible(
        &provenance,
        &run,
        "scheduled",
        "http",
        Some(&worker),
    )
    .expect("publisher and worker share canonical repository and class identity");
    let mut alias_sensitive = worker.clone();
    alias_sensitive.identity.repository = Some(ALIAS.to_owned());
    crate::phase::precache::check_archive_provenance_compatible(
        &provenance,
        &run,
        "scheduled",
        "http",
        Some(&alias_sensitive),
    )
    .expect_err("an alias-sensitive identity change must refuse the archive");

    // A cross-host worker gets only the shipped directory, canonical bundle
    // repository and offline decision, with no same-host environment maps.
    unsafe {
        std::env::remove_var(RESOLVED_TOKENIZERS_ENV);
        std::env::remove_var(RESOLVED_TOKENIZER_NAME_OR_PATH_ENV);
        std::env::remove_var(RESOLVED_TOKENIZER_REPOSITORY_ENV);
    }
    let hooks = ShippedTokenizerHooks::install();
    hooks.ship(
        ALIAS,
        ShippedTokenizer {
            directory: Some(snapshot),
            repository: Some(DISTILL_LLAMA.to_owned()),
            name_or_path: Some(None),
        },
    );
    let cross_host = lower_authored_tokenizer(authored, &resolver);
    assert_eq!(cross_host.identity.name_or_path, None);
    assert_eq!(
        cross_host.identity.repository,
        publisher.identity.repository
    );
    assert_eq!(cross_host.identity.class, publisher.identity.class);
    assert_eq!(
        scheduled_corpus_request(&run, &scheduled, &cross_host).unwrap(),
        publisher_digest
    );
    crate::phase::precache::check_archive_provenance_compatible(
        &provenance,
        &run,
        "scheduled",
        "http",
        Some(&cross_host),
    )
    .expect("the cross-host worker shares canonical repository and class identity");
    assert_eq!(
        load_lowered_default(&cross_host)
            .encode("Alpha Beta")
            .unwrap(),
        ALPHA_BETA_LLAMA
    );
}

/// The cache-only resolver reports the cached repository id online, as the
/// oracle's cache-warm load passes it, and nothing offline or for a local
/// path.
#[test]
fn cached_resolver_reports_the_repository_only_online() {
    if ran_in_mock_hub_child(concat!(
        module_path!(),
        "::",
        stringify!(cached_resolver_reports_the_repository_only_online)
    )) {
        return;
    }
    let cache = tempfile::tempdir().unwrap();
    let model = cache
        .path()
        .join("models--deepseek-ai--DeepSeek-R1-Distill-Llama-8B");
    let commit = "f".repeat(40);
    let snapshot = model.join("snapshots").join(&commit);
    std::fs::create_dir_all(model.join("refs")).unwrap();
    std::fs::create_dir_all(&snapshot).unwrap();
    std::fs::write(model.join("refs/main"), &commit).unwrap();
    write_identity_fixture(&snapshot, LLAMA_MODEL_CONFIG);
    let resolver = CachedOnlineTokenizerSourceResolver {
        cache_dir: Some(cache.path().to_path_buf()),
    };
    let online = resolver
        .resolve_with_identity(DISTILL_LLAMA, "main", false)
        .unwrap();
    assert_eq!(online.source, snapshot.to_str().unwrap());
    assert_eq!(online.name_or_path.as_deref(), Some(DISTILL_LLAMA));
    let spec = lower_authored_tokenizer(serde_json::json!({"name": DISTILL_LLAMA}), &resolver);
    assert_eq!(
        load_lowered_default(&spec).encode("Alpha Beta").unwrap(),
        ALPHA_BETA_RAW
    );
    let local = resolver
        .resolve_with_identity(snapshot.to_str().unwrap(), "main", false)
        .unwrap();
    assert_eq!(local.name_or_path, None);

    // SAFETY: this test runs in its own child process (ran_in_mock_hub_child);
    // the process-global environment is not shared with any other test.
    unsafe { std::env::set_var("TRANSFORMERS_OFFLINE", "1") };
    let offline = resolver
        .resolve_with_identity(DISTILL_LLAMA, "main", false)
        .unwrap();
    assert_eq!(offline.source, online.source);
    assert_eq!(offline.name_or_path, None);
    let spec = lower_authored_tokenizer(serde_json::json!({"name": DISTILL_LLAMA}), &resolver);
    assert_eq!(
        load_lowered_default(&spec).encode("Alpha Beta").unwrap(),
        ALPHA_BETA_LLAMA
    );
}

/// Runtime graph admission refuses a warmup fixed schedule over a real
/// `agent_recording` plan, whose recorded starts are not absolute, through the
/// gate it shares with the prepared-bundle seam. The runtime path already
/// checked warmup phases; this pins that it keeps doing so through the shared
/// gate. Request-only lowering admits exactly one profiling phase, so the
/// lowered plan's phases are replaced: `validate_graph_request` reads only the
/// phases and the graph input format. Control: the same plan with a
/// concurrency warmup is admitted, so the refusal is the fixed schedule's.
#[test]
fn runtime_graph_admission_refuses_warmup_fixed_schedule_without_absolute_starts() {
    let profiling = serde_json::json!({
        "type": "concurrency", "name": "profiling", "exclude_from_results": false,
        "concurrency": 1,
    });
    let mut plan = lower_request_replay(&[("a", 1)], serde_json::json!([profiling.clone()]), None)
        .expect("a single profiling phase lowers");
    let NativeDatasetPlan::Graph(graph) = &plan.dataset else {
        panic!("agent_recording lowers to a graph plan");
    };
    assert_eq!(graph.input.metadata.format, "agent_recording");
    let phase = |value: serde_json::Value| serde_json::from_value::<PhaseSpec>(value).unwrap();
    plan.phases = vec![
        phase(serde_json::json!({
            "type": "fixed_schedule", "name": "warmup", "kind": "warmup",
            "exclude_from_results": true, "auto_offset": true,
        })),
        phase(profiling.clone()),
    ];
    let error = crate::runtime::execute::entrypoints::validate_graph_request(&plan)
        .expect_err("a warmup fixed schedule cannot replay agent_recording starts");
    assert_eq!(
        error.to_string(),
        "graph fixed_schedule requires a format whose recorded starts are absolute \
         (weka_trace, tracelab, or a timestamped dag_jsonl); \"agent_recording\" cannot \
         honor a recorded timeline"
    );
    plan.phases = vec![
        phase(serde_json::json!({
            "type": "concurrency", "name": "warmup", "kind": "warmup",
            "exclude_from_results": true, "concurrency": 1,
        })),
        phase(profiling),
    ];
    crate::runtime::execute::entrypoints::validate_graph_request(&plan)
        .expect("the same plan with a concurrency warmup is admitted");
}
