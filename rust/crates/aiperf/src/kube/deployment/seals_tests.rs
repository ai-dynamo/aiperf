// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Raw protected-storage recovery and independent result/release cuts.

use super::*;
use crate::kube::deployment::contracts::{
    allocation::{AllocationSlot, SLOT_SCHEMA},
    deployment::{AIPerfEval, BOOTSTRAP_SCHEMA, EvalRole},
};
use aiperf_eval::model::report::generation::{
    GENERATION_SCHEMA, POINTER_SCHEMA, PROJECTOR, ProjectionIdentity, PublicMember,
    ReportGeneration,
};
use serde_json::json;
use std::collections::BTreeMap;
use std::fs;

fn bootstrap() -> EvalBootstrap {
    let mut resource = AIPerfEval::decode(include_bytes!(
        "../../../../../contracts/kubernetes/fixtures/aiperfeval-controller-only.json"
    ))
    .unwrap();
    // This fixture exercises ordinary controller custody, not DinD execution.
    resource.spec.runtime.dind_image = None;
    let slot: AllocationSlot = serde_json::from_value(json!({
        "schema":SLOT_SCHEMA,"name":"fixture-slot",
        "controlNamespace":{"name":"fixture-control","uid":"fixture-control-uid"},
        "workloadNamespace":{"name":"fixture-workload","uid":"fixture-workload-uid"},
        "pvc":resource.spec.storage.pvc,
        "controllerServiceAccount":"fixture-controller",
        "leaseName":"fixture-lease","progressName":"fixture-progress",
        "controllerImage":resource.spec.runtime.helper.image,"helper":resource.spec.runtime.helper,
        "taskCapacity":resource.spec.execution.task_capacity,"credentials":[],
        "results":{"url":"https://fixture-results.svc","audience":"fixture-results"}
    }))
    .unwrap();
    resource.spec.credentials.clear();
    resource.spec.runtime.slot.sha256 = slot.digest().unwrap();
    let bootstrap = EvalBootstrap {
        schema: BOOTSTRAP_SCHEMA.to_owned(),
        role: EvalRole::Controller,
        submission_namespace: "fixture-submission".to_owned(),
        eval: crate::kube::deployment::contracts::ObjectIdentity {
            name: "fixture-eval".to_owned(),
            uid: "fixture-eval-uid".to_owned(),
        },
        spec_sha256: resource.spec.semantic_digest().unwrap(),
        writer_epoch: 1,
        resume_epoch: 0,
        spec: resource.spec,
        slot,
    };
    bootstrap.validate().unwrap();
    bootstrap
}

fn blob(bytes: &[u8]) -> PublicBlob {
    PublicBlob {
        bytes: bytes.len() as u64,
        sha256: digest(bytes),
    }
}

// This is an already-sealed storage fixture, not a simulated live scheduler or
// writer-fencing proof. Prefix verification must not rerun the scheduler.
fn fixture() -> (tempfile::TempDir, EvalBootstrap, WriterIdentity, ResultSeal) {
    let root = tempfile::tempdir().unwrap();
    let bootstrap = bootstrap();
    let writer = WriterIdentity {
        epoch: 1,
        pod_uid: "original-controller-uid".to_owned(),
    };
    let plan = b"retained-protected-plan";
    let journal = b"{\"retained\":\"outcomes\"}\n";
    let custody_bytes = b"{\"retained\":\"custody\"}\n";
    fs::write(root.path().join("plan.json"), plan).unwrap();
    fs::write(root.path().join("journal.jsonl"), journal).unwrap();
    fs::write(root.path().join("task-custody.jsonl"), custody_bytes).unwrap();
    fs::create_dir_all(root.path().join("public/generations")).unwrap();
    fs::create_dir(root.path().join("public/blobs")).unwrap();
    let members = BTreeMap::from([
        (PublicMember::ReportJson, blob(b"{}")),
        (PublicMember::ReportMarkdown, blob(b"report")),
    ]);
    for bytes in [b"{}".as_slice(), b"report".as_slice()] {
        fs::write(root.path().join("public/blobs").join(digest(bytes)), bytes).unwrap();
    }
    let prefixes = vec![JournalPrefix {
        generation: 0,
        content: blob(journal),
    }];
    let manifest = ReportGeneration {
        schema: GENERATION_SCHEMA.to_owned(),
        generation: 0,
        projection: ProjectionIdentity {
            projector: PROJECTOR.to_owned(),
            rendering_version: "fixture".to_owned(),
            auxiliary_sha256: digest(b"auxiliary"),
            plan_sha256: digest(plan),
            journal_prefixes: prefixes.clone(),
            members,
        },
    };
    manifest.validate().unwrap();
    let bytes = encode(&manifest).unwrap();
    fs::write(root.path().join("public/generations/0.json"), &bytes).unwrap();
    let report = ReportPointer {
        schema: POINTER_SCHEMA.to_owned(),
        generation: 0,
        manifest_sha256: digest(&bytes),
    };
    let custody: KubernetesCustodySnapshot = serde_json::from_value(json!({
        "schema":"aiperf.eval.kubernetes-custody-snapshot/1", "runId":"a".repeat(32),
        "endpointFingerprint":digest(b"endpoint"), "namespace":"fixture-workload", "namespaceUid":"fixture-workload-uid",
        "providerWriterEpoch":1, "journal":{"records":1,"bytes":custody_bytes.len(),"sha256":digest(custody_bytes)},
        "resources":[{
            "intentName":"intent-1","execution":{"profile":"p","task":"a","repetition_index":0,"trial":0,"generation":0},
            "intentWriterEpoch":1,"intentSha256":digest(b"intent"),"resourceName":"task-1",
            "uid":null,"node":null,"containerId":null,"termination":null,"noCreate":null,
            "finalizerRemovalRequested":false,"finalizerRemoved":false,"released":false
        }]
    })).unwrap();
    custody.validate().unwrap();
    let seal = ResultSeal {
        schema: RESULT_SCHEMA.to_owned(),
        bootstrap: bootstrap.clone(),
        bootstrap_sha256: contract_digest(&bootstrap).unwrap(),
        writer: writer.clone(),
        report,
        journal_prefixes: prefixes,
        coverage: EvalCoverage {
            requested: 1,
            inflight: 0,
            terminal: 0,
            scored: 0,
            excluded: 0,
            no_terminal: 1,
        },
        disposition: ResultDisposition::Cancelled,
        custody,
        pause: Some(PauseFrontier {
            sequence: 3,
            excluded_ns: 900,
        }),
    };
    (root, bootstrap, writer, seal)
}

#[test]
fn result_recovery_preserves_original_frontier_and_coverage_without_current_or_reprojection() {
    let (root, bootstrap, writer, seal) = fixture();
    let lock = RunDirLock::acquire(root.path()).unwrap();
    let original = encode(&seal).unwrap();
    seal_store::persist(&lock, RESULT_FILE, &original).unwrap();
    // Later state must not replace the sealed cut, even when current is unusable.
    fs::write(root.path().join("public/current.json"), b"bad current").unwrap();
    fs::write(
        root.path().join("journal.jsonl"),
        b"{\"retained\":\"outcomes\"}\nnew-unsealed-tail\n",
    )
    .unwrap();
    let recovered = read_result(&lock, &bootstrap).unwrap().unwrap();
    let publisher = WriterIdentity {
        epoch: 1,
        pod_uid: "original-controller-uid".to_owned(),
    };
    let receipt = recovered.receipt(&publisher).unwrap();
    assert_eq!(receipt.binding.sealing_writer, writer);
    assert_eq!(receipt.binding.publishing_writer, publisher);
    assert_eq!(receipt.coverage.no_terminal, 1);
    assert_eq!(receipt.coverage.scored, 0);
    assert_eq!(receipt.cleanup_unresolved, 1);
    assert_eq!(
        recovered.pause_frontier(),
        Some(PauseFrontier {
            sequence: 3,
            excluded_ns: 900
        })
    );
    assert_eq!(
        seal_store::read(&lock, RESULT_FILE).unwrap().unwrap(),
        original
    );
    assert_eq!(
        fs::read(root.path().join("public/current.json")).unwrap(),
        b"bad current"
    );
    assert!(
        recovered
            .receipt(&WriterIdentity {
                epoch: 1,
                pod_uid: "wrong-uid".to_owned()
            })
            .is_err()
    );
}

#[test]
fn result_recovery_refuses_changed_prefix_plan_manifest_or_namespace() {
    let (root, bootstrap, _, seal) = fixture();
    let lock = RunDirLock::acquire(root.path()).unwrap();
    seal_store::persist(&lock, RESULT_FILE, &encode(&seal).unwrap()).unwrap();
    let path = root.path().join("journal.jsonl");
    let original = fs::read(&path).unwrap();
    fs::write(&path, b"changed-prefix\n").unwrap();
    assert!(read_result(&lock, &bootstrap).is_err());
    fs::write(&path, original).unwrap();
    let plan = fs::read(root.path().join("plan.json")).unwrap();
    fs::write(root.path().join("plan.json"), b"changed-plan").unwrap();
    assert!(read_result(&lock, &bootstrap).is_err());
    fs::write(root.path().join("plan.json"), plan).unwrap();
    let mut changed = bootstrap.clone();
    changed.eval.uid = "other-eval-uid".to_owned();
    assert!(read_result(&lock, &changed).is_err());
    fs::write(root.path().join("public/generations/0.json"), b"{}").unwrap();
    assert!(read_result(&lock, &bootstrap).is_err());
}

#[test]
fn release_is_a_separate_complete_cut_and_cannot_rewrite_result() {
    let (root, bootstrap, _, seal) = fixture();
    let lock = RunDirLock::acquire(root.path()).unwrap();
    let original = encode(&seal).unwrap();
    seal_store::persist(&lock, RESULT_FILE, &original).unwrap();
    let writer = WriterIdentity {
        epoch: 1,
        pod_uid: "original-controller-uid".to_owned(),
    };
    let mut custody = seal.custody.clone();
    custody.resources[0].released = true;
    assert!(seal_release(&lock, &bootstrap, &writer, custody.clone()).is_err());
    custody.resources[0].no_create =
        Some(aiperf_eval::kubernetes::evidence::NoCreateProof::ApiRefusal { status: 403 });
    assert!(seal_release(&lock, &bootstrap, &writer, custody.clone()).is_err());
    let path = root.path().join("task-custody.jsonl");
    let mut bytes = fs::read(&path).unwrap();
    bytes.extend_from_slice(b"{\"qualified\":\"refusal\"}\n");
    fs::write(path, &bytes).unwrap();
    custody.journal.records += 1;
    custody.journal.bytes = bytes.len() as u64;
    custody.journal.sha256 = digest(&bytes);
    let release = seal_release(&lock, &bootstrap, &writer, custody).unwrap();
    let receipt = release.receipt(&writer).unwrap();
    assert_eq!(receipt.released_resources, 1);
    assert_eq!(receipt.unresolved_resources, 0);
    assert_eq!(
        seal_store::read(&lock, RESULT_FILE).unwrap().unwrap(),
        original
    );
    assert_eq!(
        read_result(&lock, &bootstrap)
            .unwrap()
            .unwrap()
            .receipt(&writer)
            .unwrap()
            .cleanup_unresolved,
        1
    );
    assert_eq!(
        read_release(&lock, &bootstrap)
            .unwrap()
            .unwrap()
            .receipt(&writer)
            .unwrap(),
        receipt
    );
}

#[test]
fn immutable_store_recovers_pending_write_and_rejects_conflict_and_symlinks() {
    let (root, bootstrap, _, seal) = fixture();
    let lock = RunDirLock::acquire(root.path()).unwrap();
    assert!(read_result(&lock, &bootstrap).unwrap().is_none());
    fs::create_dir(root.path().join("detached")).unwrap();
    fs::write(
        root.path().join("detached/.result-seal.json.pending"),
        b"torn",
    )
    .unwrap();
    let bytes = encode(&seal).unwrap();
    seal_store::persist(&lock, RESULT_FILE, &bytes).unwrap();
    seal_store::persist(&lock, RESULT_FILE, &bytes).unwrap();
    assert!(matches!(
        seal_store::persist(&lock, RESULT_FILE, b"different"),
        Err(SealError::Conflict)
    ));
    assert!(read_result(&lock, &bootstrap).unwrap().is_some());
    fs::remove_file(root.path().join("detached/result-seal.json")).unwrap();
    std::os::unix::fs::symlink(
        root.path().join("plan.json"),
        root.path().join("detached/result-seal.json"),
    )
    .unwrap();
    assert!(read_result(&lock, &bootstrap).is_err());
    assert!(seal_store::persist(&lock, RESULT_FILE, &bytes).is_err());
}

struct UnclosedFixture {
    root: tempfile::TempDir,
    bootstrap: EvalBootstrap,
    writer: WriterIdentity,
    custody: KubernetesCustodySnapshot,
    before: Vec<u8>,
    requested: u64,
}

fn unclosed_fixture() -> UnclosedFixture {
    use aiperf_eval::model::wire::journal::{EvalJournalEvent, JOURNAL_SCHEMA};
    use aiperf_eval::model::wire::trial::identity::TrialKey;
    use aiperf_eval::runs::journal::EvalJournal;
    use aiperf_eval::runs::scheduler::plan::{EvalRunPlanDocument, PlannedTask};
    let (root, bootstrap, writer, mut seal) = fixture();
    fs::remove_dir_all(root.path().join("public")).unwrap();
    let config: aiperf_eval::capture::run_config::EvalRunConfig = serde_json::from_value(json!({
        "schema":"aiperf.eval/2",
        "dataset":{"kind":"harbor","lock":"/fixture/not-opened.json","max_source_bytes":1048576,"max_source_entries":1000,"tasks":["a"]},
        "endpoint_profiles":{"p":{"type":"chat","urls":["http://model.eval.svc:8000/v1"],"model":"m","streaming":true}},
        "agent":{"kind":"native","preset":"aiperf-shell-v1","limits":{"model_calls":8,"wall_time_seconds":600.0},"sampling":{"temperature":0.0,"max_output_tokens":64}},
        "sandbox":{"backend":"kubernetes","kubernetes":{"context":"fixture-cluster","namespace":bootstrap.slot.workload_namespace.name,"helper":bootstrap.slot.helper,"prepared_images":"/fixture/not-opened-images.json"}},
        "run":{}
    })).unwrap();
    config.validate().unwrap();
    let environment = aiperf_eval::runs::scheduler::plan::EnvironmentDisclosure {
        network: aiperf_eval::model::wire::policy::DisclosedNetwork::Public,
        verifier_network: None,
        unenforced_requests: Default::default(),
        emulation: None,
        verifier_emulation: None,
        verifier_compose_cache_observation: None,
        runtime: Some(aiperf_eval::model::wire::task::runtime::RuntimeDisclosure {
            backend: aiperf_eval::model::wire::task::runtime::TaskBackendClass::Kubernetes,
            helper_protocol_version: aiperf_eval::model::wire::task::protocol::VERSION,
            budgets: config.resolve_budgets(None).unwrap(),
            startup: Some(
                aiperf_eval::model::wire::task::runtime::TaskStartupDisclosure::kubernetes(),
            ),
        }),
    };
    assert!(environment.is_valid());
    let plan = EvalRunPlanDocument {
        schema: config.schema.clone(),
        kind: aiperf_eval::runs::run_plan::classification::SCHEDULED_PLAN_KIND.to_owned(),
        config,
        lock_sha256: digest(b"lock"),
        selection_sha256: digest(b"selection"),
        tasks: vec![PlannedTask {
            name: "a".to_owned(),
            ordinal: 0,
            harbor_sha256: digest(b"harbor"),
            source_digest: digest(b"source"),
            normalized_package_digest: digest(b"normalized"),
        }],
        agent_definition_digest: digest(b"agent"),
        aiperf: "fixture".to_owned(),
        verifier_version: Some("aiperf.eval.verify/0".to_owned()),
        image_ledger_sha256: None,
        comparability_key: digest(b"comparison"),
        token_source: None,
        timing_comparability_key: None,
        environment: Some(BTreeMap::from([("a".to_owned(), environment)])),
        report_hash_key: digest(b"private-id"),
        eligibility_task_timing: None,
        eligibility_program_timing: None,
    };
    fs::write(root.path().join("plan.json"), encode(&plan).unwrap()).unwrap();
    fs::remove_file(root.path().join("journal.jsonl")).unwrap();
    let mut journal = EvalJournal::create(
        &root.path().join("journal.jsonl"),
        std::rc::Rc::new(aiperf_core::clock::SimClock::new()),
        EvalJournalEvent::Opened {
            schema: JOURNAL_SCHEMA.to_owned(),
            generation: 0,
            plan_digest: plan.digest().unwrap(),
            comparability_key: digest(b"fixture"),
            aiperf: "fixture".to_owned(),
        },
    )
    .unwrap();
    let lock = RunDirLock::acquire(root.path()).unwrap();
    let initial = read_report_snapshot(lock.root()).unwrap();
    journal
        .append(EvalJournalEvent::TrialStarted {
            key: TrialKey {
                repetition: initial.order[0].clone(),
                trial_index: 0,
            },
            verify_only: false,
        })
        .unwrap();
    drop(journal);
    let before = fs::read(root.path().join("journal.jsonl")).unwrap();
    seal.custody.resources.clear();
    drop(lock);
    UnclosedFixture {
        root,
        bootstrap,
        writer,
        custody: seal.custody,
        before,
        requested: initial.order.len() as u64,
    }
}

#[test]
fn new_cut_publishes_an_unclosed_accepted_prefix_without_inventing_terminals() {
    let UnclosedFixture {
        root,
        bootstrap,
        writer,
        custody,
        before,
        requested,
    } = unclosed_fixture();
    let lock = RunDirLock::acquire(root.path()).unwrap();
    let pauses = crate::kube::deployment::pause::PauseWriter::new().unwrap();
    let reader = pauses.reader().unwrap();
    let result = seal_result(
        &lock,
        ResultCut {
            bootstrap: &bootstrap,
            writer: &writer,
            custody,
            pauses: &reader,
            disposition: ResultDisposition::Cancelled,
        },
    )
    .unwrap();
    let receipt = result.receipt(&writer).unwrap();
    assert_eq!(receipt.coverage.requested, requested);
    assert_eq!(receipt.coverage.no_terminal, receipt.coverage.requested);
    assert_eq!(receipt.coverage.terminal, 0);
    assert_eq!(receipt.coverage.scored, 0);
    assert_eq!(receipt.coverage.inflight, 0);
    let snapshot = read_report_snapshot(lock.root()).unwrap();
    assert_eq!(snapshot.progress.active_trials, 1);
    assert_eq!(snapshot.progress.complete, None);
    assert_eq!(snapshot.prefixes, receipt.journal_prefixes);
    assert_eq!(fs::read(root.path().join("journal.jsonl")).unwrap(), before);
    assert_eq!(
        read_result(&lock, &bootstrap)
            .unwrap()
            .unwrap()
            .receipt(&writer)
            .unwrap(),
        receipt
    );
}

#[test]
fn seal_retry_uses_stored_frontier_not_new_reader_or_custody() {
    let (root, bootstrap, writer, seal) = fixture();
    let lock = RunDirLock::acquire(root.path()).unwrap();
    seal_store::persist(&lock, RESULT_FILE, &encode(&seal).unwrap()).unwrap();
    let pauses = crate::kube::deployment::pause::PauseWriter::new().unwrap();
    let reader = pauses.reader().unwrap();
    assert_eq!(reader.frontier().unwrap().sequence, 0);
    let recovered = seal_result(
        &lock,
        ResultCut {
            bootstrap: &bootstrap,
            writer: &writer,
            custody: seal.custody.clone(),
            pauses: &reader,
            disposition: ResultDisposition::Failed,
        },
    )
    .unwrap();
    assert_eq!(recovered.pause_frontier(), seal.pause);
    assert_eq!(
        recovered.receipt(&writer).unwrap().disposition,
        ResultDisposition::Cancelled
    );
}

#[test]
fn result_without_a_controller_pause_frontier_is_rejected() {
    let (root, bootstrap, _, mut seal) = fixture();
    let lock = RunDirLock::acquire(root.path()).unwrap();
    seal.pause = None;
    seal_store::persist(&lock, RESULT_FILE, &encode(&seal).unwrap()).unwrap();
    assert!(read_result(&lock, &bootstrap).is_err());
}

#[test]
fn qualified_release_without_result_is_independent_and_never_mints_results() {
    let (root, bootstrap, _, seal) = fixture();
    let writer = WriterIdentity {
        epoch: 1,
        pod_uid: "original-controller-uid".into(),
    };
    let lock = RunDirLock::acquire(root.path()).unwrap();
    let mut custody = seal.custody;
    assert!(seal_release(&lock, &bootstrap, &writer, custody.clone()).is_err());
    custody.resources[0].released = true;
    assert!(seal_release(&lock, &bootstrap, &writer, custody.clone()).is_err());
    custody.resources[0].no_create =
        Some(aiperf_eval::kubernetes::evidence::NoCreateProof::ApiRefusal { status: 403 });
    let release = seal_release(&lock, &bootstrap, &writer, custody.clone()).unwrap();
    assert!(read_result(&lock, &bootstrap).unwrap().is_none());
    let raw: serde_json::Value =
        serde_json::from_slice(&seal_store::read(&lock, RELEASE_FILE).unwrap().unwrap()).unwrap();
    assert!(raw.get("resultSha256").is_none());
    let receipt = release.receipt(&writer).unwrap();
    assert_eq!(receipt.released_resources, 1);
    assert_eq!(receipt.unresolved_resources, 0);
    assert!(
        serde_json::to_value(&receipt)
            .unwrap()
            .get("resultSha256")
            .is_none()
    );
    assert_eq!(
        read_release(&lock, &bootstrap)
            .unwrap()
            .unwrap()
            .receipt(&writer)
            .unwrap(),
        receipt
    );
    fs::remove_file(root.path().join("task-custody.jsonl")).unwrap();
    assert!(read_release(&lock, &bootstrap).is_err());
}

#[test]
fn independent_release_rejects_empty_absent_or_mismatched_custody_prefix() {
    let (root, bootstrap, _, seal) = fixture();
    let writer = WriterIdentity {
        epoch: 1,
        pod_uid: "original-controller-uid".into(),
    };
    let lock = RunDirLock::acquire(root.path()).unwrap();
    let mut custody = seal.custody;
    custody.resources.clear();
    for field in 0..4 {
        let mut changed = custody.clone();
        match field {
            0 => changed.journal.bytes = 0,
            1 => changed.journal.records = 0,
            2 => changed.journal.sha256 = "f".repeat(64),
            3 => changed.namespace_uid = "replacement-namespace".into(),
            _ => panic!("unexpected test case"),
        }
        assert!(seal_release(&lock, &bootstrap, &writer, changed).is_err());
    }
    fs::remove_file(root.path().join("task-custody.jsonl")).unwrap();
    assert!(seal_release(&lock, &bootstrap, &writer, custody).is_err());
    assert!(seal_store::read(&lock, RELEASE_FILE).unwrap().is_none());
}

#[test]
fn release_with_result_still_requires_the_complete_original_intent_set() {
    let (root, bootstrap, _, seal) = fixture();
    let lock = RunDirLock::acquire(root.path()).unwrap();
    seal_store::persist(&lock, RESULT_FILE, &encode(&seal).unwrap()).unwrap();
    let writer = WriterIdentity {
        epoch: 1,
        pod_uid: "original-controller-uid".into(),
    };
    let mut custody = seal.custody;
    custody.resources.clear();
    assert!(seal_release(&lock, &bootstrap, &writer, custody).is_err());
}

#[test]
fn custody_prefix_verification_streams_beyond_the_old_arbitrary_source_ceiling() {
    use std::io::Write;
    let (root, _, _, mut seal) = fixture();
    let mut file = fs::File::create(root.path().join("task-custody.jsonl")).unwrap();
    let mut chunk = [b'x'; 64 * 1024];
    chunk[chunk.len() - 1] = b'\n';
    let mut hasher = Sha256::new();
    let chunks = 1025_u64;
    for _ in 0..chunks {
        file.write_all(&chunk).unwrap();
        hasher.update(chunk);
    }
    file.sync_all().unwrap();
    seal.custody.journal.bytes = chunks * chunk.len() as u64;
    seal.custody.journal.records = chunks;
    seal.custody.journal.sha256 = format!("{:x}", hasher.finalize());
    assert!(seal.custody.journal.bytes > 64 << 20);
    // This proves only exact prefix streaming, not provider replay provenance.
    verify_custody_prefix(root.path(), &seal.custody).unwrap();
}
