// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Genuine shared-kernel reference work and original application publication.
//! Fake effects are not Docker/provider qualification or physical custody proof.

use super::*;
use std::collections::{HashMap, VecDeque};
use std::rc::Rc;

use crate::execution::task::harbor::{BoundHarborTask, OriginalHarborStep, OriginalHarborTask};
use crate::execution::task::source_identity::TaskSourceIdentity;
use crate::execution::task_runtime::{PreparedExternalDriverCommand, TaskRuntime};
use crate::model::wire::plan::BenchmarkStepPlan;
use crate::model::wire::task::runtime::OwnedTaskIdentity;
use crate::model::wire::trial::record::{StageFailure, VerifyRecord};
use crate::runs::trial::fake::{FakeContainerState, FakeScript};
use crate::runs::trial::{
    AgentPhaseOutcome, AgentStage, ClosedAgentForFreshVerify, ExternalDriverRequest,
    FreshVerifyPublicationError, HarborWorker, LifecycleStepDriver, LocalProvider,
    OracleProgramContext, OracleProgramPublication, ProviderEnvironmentOverride,
    QuiescedAgentCapture, StepDriveFactory, StepVerificationSelection, StepWorkKind, TrialPlan,
    TrialRecord, execute_step_program,
};
use crate::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};
use aiperf_core::clock::Clock;
use aiperf_core::clock::ClockDeadline;
use aiperf_core::clock::SimClock;
use aiperf_core::model::agent::cancel::CancelSource;
use aiperf_core::model::exchange::redact::PersistenceSecrets;
use aiperf_workloads::agent::api::cancel::CancelLatch;
use aiperf_workloads::agent::api::tool::ToolDispatcher;

use crate::runs::trial::eligibility::{
    EligibilityVerdict, KnownIssues, read_existing, write_document,
};

/// Imports and materializes one original selected program for genuine fake effects.
pub(crate) fn fixture(separate: bool) -> (tempfile::TempDir, BoundHarborTask) {
    fixture_source(separate, false)
}

fn fixture_source(separate: bool, is_fresh: bool) -> (tempfile::TempDir, BoundHarborTask) {
    let root = crate::runs::trial::eligibility::scratch::tempdir();
    for directory in [
        "environment",
        "tests",
        "steps/one/solution",
        "steps/two/solution",
        "steps/two/tests",
    ] {
        std::fs::create_dir_all(root.path().join(directory)).unwrap();
    }
    let verifier = if separate {
        "[verifier]\nenvironment_mode = 'separate'\n[verifier.environment]\ndocker_image = 'grader:fixture'\nworkdir = '/work'\nnetwork_mode = 'no-network'\n"
    } else {
        ""
    };
    let artifacts = if is_fresh {
        "['/work']"
    } else {
        "['/work/answer.txt']"
    };
    let manifest = format!(
        "schema_version = '1.0'\nmulti_step_reward_strategy = 'mean'\nartifacts = {artifacts}\n[environment]\nworkdir = '/work'\nnetwork_mode = 'no-network'\n{verifier}\n[[steps]]\nname = 'one'\n[steps.agent]\ntimeout_sec = 2\n[steps.verifier]\ntimeout_sec = 5\n[[steps]]\nname = 'two'\n[steps.agent]\ntimeout_sec = 3\n[steps.verifier]\ntimeout_sec = 6\n"
    );
    std::fs::write(root.path().join("task.toml"), manifest).unwrap();
    for (path, bytes) in [
        ("environment/Dockerfile", "FROM fixture\n"),
        (
            "environment/fake-image.json",
            r#"{"task":"oracle-genuine","workdir":"/work","files":{}}"#,
        ),
        ("tests/test.sh", "exit 0\n"),
        ("tests/fake-expect.json", r#"{"/work/answer.txt":"42"}"#),
        (
            "tests/fake-image.json",
            r#"{"task":"grader","workdir":"/work","files":{"/tests/test.sh":"bundled verifier","/tests/fake-expect.json":"{\"/work/answer.txt\":\"42\"}"}}"#,
        ),
        ("steps/one/instruction.md", "first"),
        ("steps/two/instruction.md", "second"),
        ("steps/one/solution/solve.sh", "write /work/answer.txt 42\n"),
        // The successor cannot pass unless the original mutable environment
        // retains the first solution's mutation. It never rewrites answer.txt.
        ("steps/two/solution/solve.sh", "write /work/marker.txt 43\n"),
        ("steps/two/tests/test.sh", "exit 0\n"),
        (
            "steps/two/tests/fake-expect.json",
            r#"{"/work/answer.txt":"42","/work/marker.txt":"43"}"#,
        ),
    ] {
        std::fs::write(root.path().join(path), bytes).unwrap();
    }
    if is_fresh {
        std::fs::create_dir_all(root.path().join("steps/one/workdir")).unwrap();
        // Exact valid-shell fixtures modeled by Lower's real-Git fake provider.
        std::fs::write(
            root.path().join("steps/one/workdir/setup.sh"),
            "count=0\nif [ -f /work/setup-count ]; then count=$(cat /work/setup-count); fi\nprintf '%s' \"$((count + 1))\" > /work/setup-count\n",
        )
        .unwrap();
        for path in ["tests", "steps/two/tests"] {
            std::fs::write(
                root.path().join(path).join("test.sh"),
                "printf '%s' grader > /work/grader-only\nexit 0\n",
            )
            .unwrap();
            std::fs::write(
                root.path().join(path).join("fake-expect.json"),
                r#"{"/work/answer.txt":"42","/work/setup-count":"1","/work/grader-only":"grader"}"#,
            )
            .unwrap();
        }
        // The successor genuinely changes nothing; its Fresh grader needs B2,
        // not D2 alone or the original image's empty tree.
        std::fs::write(root.path().join("steps/two/solution/solve.sh"), "").unwrap();
    }
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(root.path().to_string_lossy()).unwrap())
        .unwrap();
    let identity = TaskSourceIdentity::from_package(&imported, "oracle-genuine");
    let mut bindings = OriginalHarborTask::materialize(imported)
        .unwrap()
        .bind_step(identity, 0, None)
        .unwrap()
        .into_program_bindings()
        .unwrap();
    let config = serde_json::from_value(serde_json::json!({
        "schema":"aiperf.eval/1", "dataset":{"kind":"instruction", "instruction":"fixture"},
        "agent":{"kind":"native", "preset":"echo"}
    }))
    .unwrap();
    for binding in &mut bindings {
        binding.resolve_task_environment(&config, |_| None).unwrap();
    }
    (
        root,
        BoundHarborTask::from_prepared_bindings(bindings).unwrap(),
    )
}

fn prepare_verifier(
    root: &tempfile::TempDir,
    task: BoundHarborTask,
    services: &TrialServices<'_>,
) -> BoundHarborTask {
    if task.verifier.is_none() {
        return task;
    }
    let runtime = services.image_runtime.as_deref().unwrap();
    crate::execution::task_image::build_bound_task_image(
        runtime,
        &root.path().join("tests"),
        "grader:fixture",
        "none",
        &task.manifest.source_digest,
        None,
    )
    .unwrap();
    // Execution consumes the retained per-step bindings, not just the root tag.
    let mut bindings = task.prepared_program().unwrap().bindings().to_vec();
    for binding in &mut bindings {
        let image = crate::execution::task::image::prepare_verifier_image(runtime, binding, "")
            .unwrap()
            .unwrap();
        let verifier = binding.verifier.as_mut().unwrap();
        verifier.workdir = Some(image.workdir.clone());
        verifier.image = Some(image);
    }
    BoundHarborTask::from_prepared_bindings(bindings).unwrap()
}

fn input_and_key(task: &BoundHarborTask) -> (EligibilityInput<'_>, EligibilityKey) {
    let sandbox = serde_json::from_value(
        serde_json::json!({"verify":"authored", "verifier_egress":"authored"}),
    )
    .unwrap();
    let key = EligibilityKey::for_tasks(&sandbox, None, None, &[task]).unwrap();
    let timing = key.timing_for_tasks(&[task]).unwrap();
    let input = EligibilityInput {
        task,
        plans: crate::runs::trial::eligibility::reference_attempt_plans(
            &sandbox, &key, task, &timing[0],
        )
        .unwrap(),
        is_uv_unproven: false,
    };
    (input, key)
}

fn cache_copy_readback(
    document: &crate::runs::trial::eligibility::EligibilityDocument,
) -> crate::runs::trial::eligibility::EligibilityDocument {
    document.validate_program_evidence().unwrap();
    let first = crate::runs::trial::eligibility::scratch::tempdir();
    let path = first.path().join("eligibility.json");
    write_document(&path, document).unwrap();
    let loaded = read_existing(&path, &document.key).unwrap().unwrap();
    let copied = crate::runs::trial::eligibility::scratch::tempdir();
    let path = copied.path().join("eligibility.json");
    write_document(&path, &loaded).unwrap();
    let copied = read_existing(&path, &document.key).unwrap().unwrap();
    assert_eq!(&copied, document);
    copied
}

#[tokio::test(flavor = "current_thread")]
async fn full_vector_original_mutations_and_graders_survive_cache_copy_and_readback() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for separate in [false, true] {
                let (root, task) = fixture(separate);
                let state = FakeContainerState::new(FakeScript::default());
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let worker =
                    HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None)
                        .unwrap();
                let services = worker.services(&clock);
                let task = prepare_verifier(&root, task, &services);
                let (input, key) = input_and_key(&task);
                assert_eq!(input.plans.len(), 2);
                let inputs = [input];
                let document = crate::runs::trial::eligibility::run_eligibility(
                    &inputs,
                    key.clone(),
                    "genuine-fixture",
                    None,
                    &services,
                    &EligibilityCancellation::new(None),
                    |_| Ok(()),
                )
                .await
                .unwrap();
                assert_eq!(
                    document.tasks[0].verdict,
                    EligibilityVerdict::Eligible { reward: 1.0 },
                    "separate verifier: {separate}"
                );
                assert_eq!(
                    state
                        .log()
                        .iter()
                        .filter(|entry| entry.starts_with("verify:"))
                        .count(),
                    2
                );
                let copied = cache_copy_readback(&document);
                let stale_cache = tempfile::tempdir().unwrap();
                let path = stale_cache.path().join("eligibility.json");
                let mut provisional = serde_json::to_value(&document).unwrap();
                use sha2::Digest as _;
                let mut old = sha2::Sha256::new();
                old.update(b"aiperf:eval-eligibility-key-v5\0");
                old.update(serde_json::to_vec(&document.key).unwrap());
                provisional["key_sha256"] = serde_json::json!(format!("{:x}", old.finalize()));
                let original = serde_json::to_vec(&provisional).unwrap();
                std::fs::write(&path, &original).unwrap();
                assert!(matches!(read_existing(&path, &document.key), Err(crate::runs::trial::eligibility::EligibilityError::Invalid { reason, .. }) if reason.contains("digest")));
                assert_eq!(std::fs::read(&path).unwrap(), original);
                let binding = provisional["key"]["program_timing"].as_object_mut().unwrap();
                binding.remove("encoded_sha256");
                binding.remove("encoded_length");
                std::fs::write(&path, serde_json::to_vec(&provisional).unwrap()).unwrap();
                assert!(read_existing(&path, &document.key).is_err());
                let before = state.log();
                let reused = crate::runs::trial::eligibility::run_eligibility(
                    &inputs,
                    key,
                    "genuine-fixture",
                    Some(&copied),
                    &services,
                    &EligibilityCancellation::new(None),
                    |_| panic!("complete cache must not rerun"),
                )
                .await
                .unwrap();
                assert_eq!(state.log(), before);
                assert_eq!(reused.tasks, document.tasks);
                worker.close().await;
                assert_eq!(state.live_containers(), 0);
                assert!(worker.cleanup_errors().is_empty());
            }
        })
        .await;
}

// Inspect only the small generated fixture's raw output. Production acceptance
// still runs the owning semantic reader, never this test-only frame projection.
#[cfg(target_os = "linux")]
fn fixture_program_files(
    document: &crate::runs::trial::eligibility::EligibilityDocument,
) -> HashMap<String, Vec<u8>> {
    use std::os::unix::fs::FileExt as _;
    let reference = document.tasks[0].program.as_ref().unwrap();
    let source = document.program_files.file(reference).unwrap();
    let mut bytes = vec![0; usize::try_from(reference.length).unwrap()];
    source.read_exact_at(&mut bytes, 0).unwrap();
    let mut files = HashMap::new();
    let mut current: Option<(String, Vec<u8>)> = None;
    for line in bytes
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
    {
        let frame: serde_json::Value = serde_json::from_slice(line).unwrap();
        match frame["kind"].as_str().unwrap() {
            "opened" | "closed" => assert!(current.is_none()),
            "file" => {
                assert!(current.is_none());
                current = Some((frame["path"].as_str().unwrap().into(), Vec::new()));
            }
            "chunk" => current
                .as_mut()
                .unwrap()
                .1
                .extend(serde_json::from_value::<Vec<u8>>(frame["bytes"].clone()).unwrap()),
            "file_end" => {
                let (path, body) = current.take().unwrap();
                assert!(files.insert(path, body).is_none());
            }
            other => panic!("unexpected fixture frame: {other}"),
        }
    }
    assert!(current.is_none());
    files
}

// Reload only the three actual raw capture leaves through their owning codec;
// no task tree is extracted and these passive bytes confer no runtime authority.
#[cfg(target_os = "linux")]
fn assert_original_work_inventory(
    files: &HashMap<String, Vec<u8>>,
    step: &crate::model::wire::trial::identity::RunRelativePath,
    observation: &crate::runs::trial::eligibility::oracle_record::OracleStepObservation,
    binding: &BoundHarborTask,
) {
    use aiperf_core::fsio::artifact_file::create_private_directory_at;
    use aiperf_core::fsio::artifact_file::open_directory_no_follow;
    use aiperf_core::fsio::artifact_file::write_create_new_at;
    use std::io::Read as _;
    use std::path::Path;

    let scratch = tempfile::tempdir().unwrap();
    let held = open_directory_no_follow(scratch.path()).unwrap();
    let input = create_private_directory_at(&held, "verification-input").unwrap();
    let artifacts = create_private_directory_at(&input, "artifacts").unwrap();
    for leaf in ["descriptor.json", "payloads.bin", "names.bin"] {
        let path = step
            .join(&format!("verification-input/artifacts/{leaf}"))
            .unwrap();
        write_create_new_at(&artifacts, leaf, &files[path.as_str()]).unwrap();
    }
    let captures =
        crate::runs::trial::reload_raw_artifacts_at(&held, observation.capture.as_ref().unwrap())
            .unwrap();
    // Effective declarations also retain Harbor's conventional logs capture.
    crate::runs::trial::validate_captured_declarations(
        &captures,
        binding.inputs.declared_artifacts(),
    )
    .unwrap();
    let work = captures
        .iter()
        .filter(|capture| {
            capture.declaration.service() == "main" && capture.declaration.source() == "/work"
        })
        .collect::<Vec<_>>();
    assert_eq!(work.len(), 1, "exactly one original main work declaration");
    let work = work[0];
    assert_eq!(work.declaration.source(), "/work");
    assert!(
        work.declaration.exclude().is_empty(),
        "absence needs an unfiltered inventory"
    );
    let crate::runs::trial::ArtifactOutcome::Collected { payload } = &work.outcome else {
        panic!(
            "complete original work inventory was not collected: {:?}",
            work.outcome
        );
    };
    assert!(payload.is_directory());
    let paths = (0..payload.len())
        .map(|ordinal| (payload.path(ordinal).unwrap(), ordinal))
        .collect::<std::collections::BTreeMap<_, _>>();
    assert!(
        !paths.contains_key(Path::new("grader-only")),
        "Fresh grader must not mutate the original Agent"
    );
    for (path, expected) in [
        ("answer.txt", b"42".as_slice()),
        ("setup-count", b"1".as_slice()),
    ] {
        let ordinal = paths.get(Path::new(path)).unwrap();
        let mut actual = Vec::new();
        payload
            .member_reader(*ordinal)
            .unwrap()
            .read_to_end(&mut actual)
            .unwrap();
        assert_eq!(actual, expected, "original {path}");
    }
}

// Reframe corrupted copies with valid outer hashes. Original immutable
// observations, seals, journal, key and grades remain untouched.
#[cfg(target_os = "linux")]
fn corrupt_fresh_companion(
    directory: &std::path::Path,
    case: &str,
    files: &HashMap<String, Vec<u8>>,
) {
    use serde_json::{Value, json};
    use sha2::{Digest as _, Sha256};

    fn append_file(output: &mut Vec<Value>, mut header: Value, body: &[u8]) {
        header["length"] = json!(body.len());
        output.push(header);
        output.extend(
            body.chunks(64 * 1024)
                .map(|bytes| json!({"kind":"chunk", "bytes":bytes})),
        );
        output.push(json!({"kind":"file_end", "sha256":format!("{:x}", Sha256::digest(body))}));
    }
    let metadata = directory.join("eligibility.json");
    let mut document: Value = serde_json::from_slice(&std::fs::read(&metadata).unwrap()).unwrap();
    let original = document["tasks"][0]["program"]["sha256"].as_str().unwrap();
    let bytes = std::fs::read(
        directory
            .join("eligibility-programs")
            .join(format!("{original}.jsonl")),
    )
    .unwrap();
    let frames = bytes
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_slice::<Value>(line).unwrap())
        .collect::<Vec<_>>();
    let mut output = Vec::new();
    let mut at = 0;
    let mut count = 0;
    let mut changed = 0;
    while at < frames.len() {
        let mut header = frames[at].clone();
        at += 1;
        if header["kind"] != "file" {
            if header["kind"] == "closed" {
                header["files"] = json!(count);
            }
            output.push(header);
            continue;
        }
        let path = header["path"].as_str().unwrap().to_owned();
        let mut body = Vec::new();
        while frames[at]["kind"] == "chunk" {
            body.extend(serde_json::from_value::<Vec<u8>>(frames[at]["bytes"].clone()).unwrap());
            at += 1;
        }
        assert_eq!(frames[at]["kind"], "file_end");
        at += 1;
        let snapshot = path.ends_with("/fresh-replay/baseline.snapshot");
        let first = path.contains("/step-0/");
        if snapshot && first && case == "missing-snapshot" {
            changed += 1;
            continue;
        }
        if snapshot && case == "swapped-snapshots" {
            let other = if first {
                path.replace("/step-0/", "/step-1/")
            } else {
                path.replace("/step-1/", "/step-0/")
            };
            body = files[&other].clone();
            changed += 1;
        }
        if (snapshot && case == "changed-snapshot"
            || path.ends_with("/fresh-replay/descriptor.json") && case == "changed-descriptor")
            && first
        {
            *body.last_mut().unwrap() ^= 1;
            changed += 1;
        }
        append_file(&mut output, header.clone(), &body);
        count += 1;
        if snapshot && first && case == "extra-snapshot" {
            header["path"] = json!(path.replace("baseline.snapshot", "extra.snapshot"));
            append_file(&mut output, header, &body);
            count += 1;
            changed += 1;
        }
    }
    assert_eq!(changed, if case == "swapped-snapshots" { 2 } else { 1 });
    let mut bytes = Vec::new();
    for frame in output {
        serde_json::to_writer(&mut bytes, &frame).unwrap();
        bytes.push(b'\n');
    }
    let sha256 = format!("{:x}", Sha256::digest(&bytes));
    std::fs::write(
        directory
            .join("eligibility-programs")
            .join(format!("{sha256}.jsonl")),
        &bytes,
    )
    .unwrap();
    document["tasks"][0]["program"] = json!({"sha256":sha256,"length":bytes.len()});
    std::fs::write(metadata, serde_json::to_vec(&document).unwrap()).unwrap();
}

#[cfg(target_os = "linux")]
#[tokio::test(flavor = "current_thread")]
async fn genuine_fresh_original_empty_successor_replay_survives_cache_copy_and_readback() {
    use crate::model::wire::fresh_replay::FreshReplayDescriptor;
    use crate::runs::trial::eligibility::oracle_record::OracleStepObservation;
    use sha2::{Digest as _, Sha256};

    // Keep the full-vector execution futures off the default test-thread stack.
    tokio::task::LocalSet::new().run_until(Box::pin(async {
        let (_root, task) = fixture_source(false, true);
        let state = FakeContainerState::new(FakeScript::default());
        let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
        let worker = HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None).unwrap();
        let services = worker.services(&clock);
        let sandbox = serde_json::from_value(serde_json::json!({
            "verify":"fresh", "verifier_egress":"none"
        })).unwrap();
        let key = EligibilityKey::for_tasks(&sandbox, None, None, &[&task]).unwrap();
        let timing = key.timing_for_tasks(&[&task]).unwrap();
        let inputs = [EligibilityInput {
            task: &task,
            plans: crate::runs::trial::eligibility::reference_attempt_plans(&sandbox, &key, &task, &timing[0]).unwrap(),
            is_uv_unproven: false,
        }];
        assert_eq!(inputs[0].plans.len(), 2);
        let cancellation = EligibilityCancellation::new(None);
        eprintln!("Fresh Oracle control: begin original execution");
        let document = Box::pin(crate::runs::trial::eligibility::run_eligibility(
            &inputs, key.clone(), "genuine-fresh-fixture", None, &services,
            &cancellation, |_| Ok(()),
        )).await.unwrap();
        eprintln!("Fresh Oracle control: original execution returned");
        let files = fixture_program_files(&document);
        eprintln!("Fresh Oracle control: raw fixture projected");
        assert_eq!(document.tasks[0].verdict, EligibilityVerdict::Eligible { reward: 1.0 },
            "original fixture observations: {:#?}; fake operation log: {:#?}",
            files.iter().filter(|(path, _)| path.ends_with("/oracle-program.json") || path.ends_with("/outcome.json"))
                .map(|(path, body)| (path, serde_json::from_slice::<serde_json::Value>(body).unwrap()))
                .collect::<std::collections::BTreeMap<_, _>>(), state.log());
        eprintln!("Fresh Oracle control: begin semantic readback");
        document.validate_program_evidence().unwrap();
        eprintln!("Fresh Oracle control: semantic readback complete");
        let prefix = crate::runs::trial::eligibility::program_bundle::trial(task.manifest.ordinal).directory();
        let mut baselines = Vec::new();
        for ordinal in 0..2 {
            let step = prefix.join(&format!("step-{ordinal}")).unwrap();
            let leaf = |name: &str| files.get(step.join(name).unwrap().as_str()).unwrap();
            let observation: OracleStepObservation = serde_json::from_slice(leaf("outcome.json")).unwrap();
            assert!(matches!(&observation.verification, VerifyRecord::Verified { metrics, .. } if metrics.get("reward") == Some(&1.0)));
            assert!(observation.verifier_capture.is_some(), "original Fresh verifier artifacts must publish before witness ACK");
            let replay = observation.fresh_replay.as_ref().unwrap();
            let encoded = leaf("verification-input/fresh-replay/descriptor.json");
            assert_eq!(replay.descriptor.length, encoded.len() as u64);
            assert_eq!(replay.descriptor.sha256, <[u8; 32]>::from(Sha256::digest(encoded)));
            let descriptor: FreshReplayDescriptor = serde_json::from_slice(encoded).unwrap();
            assert_eq!(descriptor.step, observation.step);
            assert_eq!(Some(&descriptor.base_commit), observation.base_commit.as_ref());
            assert_eq!(Some(&descriptor.base_tree), observation.base_tree.as_ref());
            let patch = leaf("patch.diff");
            assert_eq!(descriptor.patch.length, patch.len() as u64);
            assert_eq!(descriptor.patch.sha256, <[u8; 32]>::from(Sha256::digest(patch)));
            assert_eq!(patch.is_empty(), ordinal == 1, "D2 must genuinely be empty");
            let snapshot = leaf("verification-input/fresh-replay/baseline.snapshot");
            assert_eq!(descriptor.baseline.length, snapshot.len() as u64);
            assert_eq!(descriptor.baseline.sha256, <[u8; 32]>::from(Sha256::digest(snapshot)));
            baselines.push(descriptor.base_tree);
            assert_original_work_inventory(
                &files, &step, &observation,
                &task.prepared_program().unwrap().bindings()[ordinal],
            );
        }
        assert_ne!(baselines[0], baselines[1], "B2 must retain the first original mutation");
        let log = state.log();
        assert_eq!(log.iter().filter(|entry| entry.starts_with("step-setup:")).count(), 1);
        assert_eq!(log.iter().filter(|entry| entry.starts_with("verify:")).count(), 2);
        let captures = log.iter().filter_map(|entry| entry.strip_prefix("fresh-baseline-captured:oracle-genuine:")).collect::<Vec<_>>();
        assert_eq!(captures.len(), 2);
        assert_eq!(captures[0], captures[1], "both windows belong to the same original Agent/cwd");
        let original = captures[0].strip_suffix(":/work").unwrap();
        let graders = log.iter().filter_map(|entry| entry.strip_prefix("fresh-baseline-restored:oracle-genuine:")).collect::<std::collections::BTreeSet<_>>();
        assert_eq!(graders.len(), 2);
        assert!(!graders.contains(original));
        eprintln!("Fresh Oracle control: begin cache copy/readback");
        let copied = cache_copy_readback(&document);
        eprintln!("Fresh Oracle control: cache copy/readback complete");
        assert_eq!(fixture_program_files(&copied), files);
        for case in ["missing-snapshot", "changed-snapshot", "swapped-snapshots", "extra-snapshot", "changed-descriptor"] {
            eprintln!("Fresh Oracle control: corrupt-copy readback {case}");
            let target = tempfile::tempdir().unwrap();
            let path = target.path().join("eligibility.json");
            write_document(&path, &copied).unwrap();
            corrupt_fresh_companion(target.path(), case, &files);
            assert!(matches!(
                read_existing(&path, &key),
                Err(crate::runs::trial::eligibility::EligibilityError::Invalid { reason, .. })
                    if reason == "original program evidence is unavailable or mismatched"
            ), "{case}");
        }
        eprintln!("Fresh Oracle control: begin full-cache reuse");
        let reused = Box::pin(crate::runs::trial::eligibility::run_eligibility(
            &inputs, key, "genuine-fresh-fixture", Some(&copied), &services,
            &cancellation, |_| panic!("complete Fresh cache must not rerun"),
        )).await.unwrap();
        assert_eq!(state.log(), log);
        assert_eq!(reused.tasks, document.tasks);
        worker.close().await;
        assert_eq!(state.live_containers(), 0);
        assert!(worker.cleanup_errors().is_empty());
    })).await;
}

#[tokio::test(flavor = "current_thread")]
async fn partial_singleton_only_and_empty_checkpoints_retain_the_one_independent_input_stream() {
    tokio::task::LocalSet::new().run_until(async {
        let (_program_source, program) = fixture(false);
        let source = tempfile::tempdir().unwrap();
        std::fs::create_dir(source.path().join("tests")).unwrap();
        std::fs::write(source.path().join("instruction.md"), "unsolved singleton").unwrap();
        std::fs::write(source.path().join("task.toml"), "schema_version='1.0'\n[environment]\ndocker_image='fixture:singleton'\nworkdir='/work'\n").unwrap();
        std::fs::write(source.path().join("tests/test.sh"), "exit 0\n").unwrap();
        let imported = HarborImporter::new(&NativeSourceAcquirer)
            .import(&HarborSource::local(source.path().to_string_lossy()).unwrap()).unwrap();
        let mut identity = TaskSourceIdentity::from_package(&imported, "unsolved-singleton");
        identity.ordinal = 17;
        let mut singleton = OriginalHarborTask::materialize(imported).unwrap().bind_step(identity, 0, None).unwrap();
        let config = serde_json::from_value(serde_json::json!({
            "schema":"aiperf.eval/1", "dataset":{"kind":"instruction", "instruction":"fixture"},
            "agent":{"kind":"native", "preset":"echo"}
        })).unwrap();
        singleton.resolve_task_environment(&config, |_| None).unwrap();
        let sandbox = serde_json::from_value(serde_json::json!({"verify":"authored", "verifier_egress":"authored"})).unwrap();
        let key = EligibilityKey::for_tasks(&sandbox, None, None, &[&singleton, &program]).unwrap();
        let timing = key.timing_for_tasks(&[&singleton, &program]).unwrap();
        let inputs = [&singleton, &program].into_iter().zip(timing).map(|(task, timing)| EligibilityInput {
            task, plans: crate::runs::trial::eligibility::reference_attempt_plans(&sandbox, &key, task, timing).unwrap(), is_uv_unproven: false,
        }).collect::<Vec<_>>();
        let state = FakeContainerState::new(FakeScript::default());
        let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
        let worker = HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None).unwrap();
        let services = worker.services(&clock);
        let mut checkpoints = Vec::new();
        let result = crate::runs::trial::eligibility::run_eligibility(&inputs, key.clone(), "partial-fixture", None, &services,
            &EligibilityCancellation::new(None), |document| {
                checkpoints.push(document.clone());
                if document.tasks.len() == 1 {
                    Err(crate::runs::trial::eligibility::EligibilityError::Invalid { path: Default::default(), reason: "controlled checkpoint interruption".into() })
                } else { Ok(()) }
            }).await;
        assert!(result.is_err());
        assert_eq!(checkpoints.len(), 2);
        assert!(checkpoints[0].tasks.is_empty());
        assert_eq!(checkpoints[1].tasks.len(), 1);
        assert!(checkpoints.iter().all(|document| document.tasks.iter().all(|row| row.program.is_none())));
        assert!(!state.log().iter().any(|entry| entry.starts_with("verify:")));
        for document in checkpoints {
            assert_eq!(document.program_references().unwrap().len(), 1);
            let copied = cache_copy_readback(&document);
            assert!(copied.program_files.file(&crate::runs::trial::eligibility::program_inputs::expected_reference(&key).unwrap()).is_ok());
            for field in ["domain", "encoded", "length"] {
                let mut foreign = copied.clone();
                let binding = foreign.key.program_timing.as_mut().unwrap();
                match field {
                    "domain" => binding.sha256 = "d".repeat(64),
                    "encoded" => binding.encoded_sha256 = "e".repeat(64),
                    "length" => binding.encoded_length += 1,
                    _ => panic!("unexpected test case"),
                }
                foreign.key_sha256 = foreign.key.digest().unwrap();
                assert!(foreign.validate_program_evidence().is_err(), "{field}");
            }
            let target = tempfile::tempdir().unwrap();
            let path = target.path().join("eligibility.json");
            write_document(&path, &copied).unwrap();
            let binding = key.program_timing.as_ref().unwrap();
            let companion = target.path().join("eligibility-programs").join(format!("{}.jsonl", binding.encoded_sha256));
            assert_eq!(std::fs::metadata(&companion).unwrap().len(), binding.encoded_length);
            std::fs::OpenOptions::new().write(true).open(&companion).unwrap().set_len(binding.encoded_length - 1).unwrap();
            assert!(read_existing(&path, &key).is_err());
        }
        worker.close().await;
        assert_eq!(state.live_containers(), 0);
    }).await;
}

/// Genuine publication decorator: forward the original successful durable ACK
/// first, then fire that exact originating latch before returning to the kernel.
struct ObservePublications<'a> {
    inner: &'a mut dyn OracleProgramPublication,
    cancellation: &'a CancelLatch,
    cancel_on_closed: bool,
    reward_fault: Option<(
        &'a std::sync::Arc<FakeContainerState>,
        crate::runs::trial::fake::FakeOperation,
    )>,
}
#[async_trait::async_trait(?Send)]
impl OracleProgramPublication for ObservePublications<'_> {
    async fn publish_completed(
        &mut self,
        successor: &BenchmarkStepPlan,
        record: &TrialRecord,
        original: &OriginalHarborStep,
        identity: &OwnedTaskIdentity,
    ) -> Result<(), StageFailure> {
        self.inner
            .publish_completed(successor, record, original, identity)
            .await?;
        if let Some((state, op)) = self.reward_fault {
            for task in ["grader", "oracle-genuine"] {
                state.arm_fault(crate::runs::trial::fake::FakeFault {
                    task: task.into(),
                    op,
                    times: 1,
                });
            }
        }
        Ok(())
    }
    async fn agent_closed(
        &mut self,
        step: &BenchmarkStepPlan,
        closed: ClosedAgentForFreshVerify<'_>,
    ) -> Result<(), FreshVerifyPublicationError> {
        self.inner.agent_closed(step, closed).await?;
        if self.cancel_on_closed {
            self.cancellation.fire(CancelSource::Operator);
        }
        Ok(())
    }
}

/// This is a shared-kernel fixture selection, NOT an Oracle-disable product knob.
/// Real ReferenceSolution work still uses the original lifecycle's staging,
/// terminal dispatcher, mutable environment, freeze, verifier and cleanup.
struct DisabledFinal<'a> {
    plans: &'a [TrialPlan],
    directories: &'a [File],
    ordinals: HashMap<*const BenchmarkStepPlan, usize>,
    publication: &'a mut dyn OracleProgramPublication,
}
impl DisabledFinal<'_> {
    fn ordinal(&self, step: &BenchmarkStepPlan) -> usize {
        self.ordinals[&std::ptr::from_ref(step)]
    }
}
impl StepDriveFactory for DisabledFinal<'_> {
    type Agent = ();
    fn work_kind(&mut self, _: &BenchmarkStepPlan) -> StepWorkKind {
        StepWorkKind::ReferenceSolution
    }
    fn step_plan(&mut self, step: &BenchmarkStepPlan) -> TrialPlan {
        self.plans[self.ordinal(step)]
    }
    fn verification_selection(&mut self, step: &BenchmarkStepPlan) -> StepVerificationSelection {
        if self.ordinal(step) + 1 == self.plans.len() {
            StepVerificationSelection::Disabled
        } else {
            StepVerificationSelection::Enabled
        }
    }
    fn step_custody(&mut self, step: &BenchmarkStepPlan) -> Result<File, StageFailure> {
        Ok(self.directories[self.ordinal(step)].try_clone().unwrap())
    }
    async fn run_initial(
        &mut self,
        _: &BenchmarkStepPlan,
        _: Rc<dyn ToolDispatcher>,
        _: Option<u64>,
        _: Option<ClockDeadline>,
        _: Option<String>,
        _: Option<PreparedExternalDriverCommand>,
        _: Rc<TaskRuntime>,
    ) -> AgentPhaseOutcome {
        panic!("reference fixture must not run a native Agent adapter")
    }
    async fn finish_initial(
        &mut self,
        _: &BenchmarkStepPlan,
        _: &mut AgentStage,
    ) -> Result<(), StageFailure> {
        Ok(())
    }
    async fn publish_completed(
        &mut self,
        step: &BenchmarkStepPlan,
        record: &TrialRecord,
        original: &OriginalHarborStep,
        identity: &OwnedTaskIdentity,
    ) -> Result<(), StageFailure> {
        self.publication
            .publish_completed(step, record, original, identity)
            .await
    }
    async fn prepare_agent(
        &mut self,
        _: &BenchmarkStepPlan,
        _: PersistenceSecrets,
    ) -> Result<
        (
            (),
            Option<ProviderEnvironmentOverride>,
            CancelLatch,
            Option<ExternalDriverRequest>,
        ),
        StageFailure,
    > {
        // Match reference work's inert successor state; run_agent remains forbidden.
        Ok(((), None, CancelLatch::new(), None))
    }
    async fn run_agent(
        &mut self,
        _: &BenchmarkStepPlan,
        _: &mut (),
        _: Rc<dyn ToolDispatcher>,
        _: Option<u64>,
        _: Option<ClockDeadline>,
        _: Option<String>,
        _: Option<PreparedExternalDriverCommand>,
        _: Rc<TaskRuntime>,
    ) -> AgentPhaseOutcome {
        panic!("reference fixture must not run a native Agent adapter")
    }
    async fn finish_agent(
        &mut self,
        _: &BenchmarkStepPlan,
        _: (),
        _: &mut AgentStage,
    ) -> Result<(), StageFailure> {
        Ok(())
    }
    async fn capture_quiesced(
        &mut self,
        _: &BenchmarkStepPlan,
        _: Option<&mut ()>,
        capture: QuiescedAgentCapture<'_>,
    ) -> Result<(), StageFailure> {
        assert!(capture.record().agent.is_none() && capture.record().agent_failure.is_none());
        Ok(())
    }
    async fn prepare_verification(
        &mut self,
        _: &BenchmarkStepPlan,
        _: StepVerificationSelection,
        record: &TrialRecord,
    ) -> Result<(), StageFailure> {
        assert!(record.agent.is_none());
        assert!(matches!(
            record.reference_solution,
            Some(
                ReferenceSolutionRecord::Terminated { .. }
                    | ReferenceSolutionRecord::AllowanceExpired { .. }
            )
        ));
        Ok(())
    }
    async fn agent_closed(
        &mut self,
        step: &BenchmarkStepPlan,
        closed: ClosedAgentForFreshVerify<'_>,
    ) -> Result<(), FreshVerifyPublicationError> {
        self.publication.agent_closed(step, closed).await
    }
}

#[tokio::test(flavor = "current_thread")]
async fn actual_final_publication_cancel_is_unqualified_but_genuine_disabled_mean_is_not() {
    tokio::task::LocalSet::new()
        .run_until(async {
            // These paired routes prove shared publication semantics. Disabled is an
            // explicit existing shared-kernel selection, never authored Oracle support.
            for mode in ["cancelled", "disabled", "no-reward", "empty-reward"] {
                let disabled = mode == "disabled";
                let (root, task) = fixture(true);
                let state = FakeContainerState::new(FakeScript::default());
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let worker =
                    HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None)
                        .unwrap();
                let trial = crate::runs::trial::eligibility::program_bundle::trial(task.manifest.ordinal);
                let execution = trial.execution_identity(0);
                let mut services = worker.services(&clock);
                services.execution = Some(&execution);
                let task = prepare_verifier(&root, task, &services);
                let (input, key) = input_and_key(&task);
                let scratch = crate::runs::trial::eligibility::scratch::tempdir();
                let directory =
                    aiperf_core::fsio::artifact_file::open_directory_no_follow(scratch.path()).unwrap();
                let mut files = ProgramEvidenceFiles::default();
                crate::runs::trial::eligibility::program_inputs::publish(
                    &directory,
                    std::slice::from_ref(&input),
                    &key,
                    &mut files,
                )
                .unwrap();
                let member =
                    aiperf_core::fsio::artifact_file::create_private_directory_at(&directory, "member")
                        .unwrap();
                let bindings = task.prepared_program().unwrap().bindings();
                let plan = task
                    .imported()
                    .unwrap()
                    .package
                    .live_execution_plan()
                    .unwrap();
                let digest = crate::execution::task::timing::program::execution_plan_sha256(&plan);
                let cancellation = EligibilityCancellation::new(None);
                let mut publications = OraclePublications::create(
                    &member,
                    &scratch.path().join("member"),
                    trial.clone(),
                    &digest,
                    bindings,
                    &services,
                    Some(cancellation.latch()),
                )
                .unwrap();
                let context = publications.program_context(&input.plans).unwrap();
                let run = if disabled {
                    let factory = DisabledFinal {
                        plans: context.plans,
                        directories: context.step_directories,
                        ordinals: plan
                            .steps()
                            .iter()
                            .enumerate()
                            .map(|(ordinal, step)| (std::ptr::from_ref(step), ordinal))
                            .collect(),
                        publication: context.lifecycle,
                    };
                    let mut driver = LifecycleStepDriver::new(
                        &services,
                        Some(cancellation.latch()),
                        None,
                        VecDeque::from(bindings.to_vec()),
                        factory,
                    );
                    let result = execute_step_program(
                        &plan,
                        &trial,
                        &digest,
                        context.verifier,
                        &mut driver,
                        context.freeze,
                        context.publisher,
                        context.sink,
                    )
                    .await;
                    assert!(result.is_ok(), "{result:?}");
                    drop(driver);
                    OracleRun::Program {
                        result,
                        completed_prefix: Vec::new(),
                    }
                } else {
                    let mut publication = ObservePublications {
                        inner: context.lifecycle,
                        cancellation: cancellation.latch(),
                        cancel_on_closed: mode == "cancelled",
                        reward_fault: match mode {
                            "no-reward" => Some((&state, crate::runs::trial::fake::FakeOperation::VerifierNoReward)),
                            "empty-reward" => Some((&state, crate::runs::trial::fake::FakeOperation::VerifierEmptyReward)),
                            _ => None,
                        },
                    };
                    let context = OracleProgramContext {
                        lifecycle: &mut publication,
                        ..context
                    };
                    run_oracle_attempt(
                        &task,
                        input.plans[0],
                        &services,
                        Some(cancellation.latch()),
                        Some(context),
                    )
                    .await
                };
                let OracleRun::Program {
                    result: Ok(outcome),
                    ..
                } = &run
                else {
                    panic!("actual program failed: {run:?}");
                };
                assert_eq!(outcome.steps.len(), 2);
                assert_eq!(outcome.steps[0].reward(), Some(1.0));
                if mode == "no-reward" {
                    assert!(matches!(
                        outcome.steps[1].verification,
                        VerifyRecord::NoReward { .. }
                    ));
                } else if mode == "empty-reward" {
                    assert!(matches!(&outcome.steps[1].verification, VerifyRecord::Verified { metrics, .. } if metrics.is_empty()));
                } else {
                    assert!(matches!(
                        outcome.steps[1].verification,
                        VerifyRecord::NotRun { .. }
                    ));
                }
                assert_eq!(outcome.reward.as_ref().unwrap().metrics["reward"], if mode == "empty-reward" { 0.5 } else { 1.0 });
                let row = publish_run(
                    &input,
                    0,
                    task.manifest.name.clone(),
                    &key,
                    &cancellation,
                    &publications,
                    &run,
                    &mut files,
                )
                .unwrap();
                let parent_file =
                    aiperf_core::fsio::artifact_file::open_directory_at(&member, "verify-0").unwrap();
                let parent_file = aiperf_core::fsio::artifact_file::open_regular_file_at(
                    &parent_file,
                    "program-aggregate.json",
                )
                .unwrap();
                let parent: crate::model::wire::step::result::ProgramAggregate =
                    serde_json::from_reader(parent_file).unwrap();
                assert_eq!(parent.settled, disabled || mode == "empty-reward");
                if mode == "empty-reward" {
                    assert_eq!(row.verdict, EligibilityVerdict::Excluded { reason: crate::runs::trial::eligibility::ExclusionReason::OracleFailed, reward: Some(0.5) });
                    assert_eq!(parent.reward.as_ref().unwrap().metrics["reward"], 0.5);
                    assert!(parent.diagnostic_reward.is_none());
                } else if disabled {
                    assert_eq!(row.verdict, EligibilityVerdict::Eligible { reward: 1.0 });
                    assert_eq!(parent.reward.as_ref().unwrap().metrics["reward"], 1.0);
                    assert!(parent.diagnostic_reward.is_none());
                } else {
                    if mode == "cancelled" {
                        assert!(matches!(
                            row.verdict,
                            EligibilityVerdict::InfrastructureFailed { .. }
                        ));
                    } else {
                        assert_eq!(
                            row.verdict,
                            EligibilityVerdict::Excluded {
                                reason: crate::runs::trial::eligibility::ExclusionReason::OracleFailed,
                                reward: None
                            }
                        );
                    }
                    assert!(parent.reward.is_none());
                    assert_eq!(
                        parent.diagnostic_reward.as_ref().unwrap().metrics["reward"],
                        1.0
                    );
                }
                assert_eq!(
                    state
                        .log()
                        .iter()
                        .filter(|entry| entry.starts_with("verify:"))
                        .count(),
                    if matches!(mode, "no-reward" | "empty-reward") { 2 } else { 1 }
                );
                let document = crate::runs::trial::eligibility::document(
                    &key,
                    &KnownIssues::pinned().unwrap(),
                    false,
                    vec![row],
                    Vec::new(),
                    Vec::new(),
                    &files,
                )
                .unwrap();
                let copied = cache_copy_readback(&document);
                assert_eq!(copied.tasks, document.tasks);
                if !disabled {
                    // All original companion hashes still match: diagnostics or
                    // a genuine sub-1 Mean cannot be promoted through bounded rows.
                    let mut promoted = copied.clone();
                    promoted.tasks[0].verdict = EligibilityVerdict::Eligible { reward: 1.0 };
                    promoted.counts = crate::runs::trial::eligibility::tally(&promoted.tasks);
                    promoted.complete = true;
                    assert!(promoted.validate_program_evidence().is_err());
                    let rejected = crate::runs::trial::eligibility::scratch::tempdir();
                    let output = rejected.path().join("eligibility.json");
                    assert!(write_document(&output, &promoted).is_err());
                    assert!(!output.exists());
                }
                worker.close().await;
                assert_eq!(state.live_containers(), 0);
            }
        })
        .await;
}
