// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Direct-terminal execution, held-output custody and real Driver wall-budget proofs.

use crate::capture::run_config::EvalRunConfig;
use crate::model::wire::task::runtime::{TaskMechanismBackend, TaskMechanismFacts};
use crate::runs::external_agent::product::{
    PreparedTerminalRun, TerminalTaskInputs, association, description, prepare_terminal_run,
};
use crate::source::import::ImportedTask;
use aiperf_core::digest::artifact_digest::ArtifactDigest;

// The direct-terminal fixture stays in its owning package (`aiperf-eval-external-agent`,
// which also attaches it from `src/product.rs`); this suite reaches it by path.
#[path = "../../runs/support/product_fixture.rs"]
mod fixture;
use crate::execution::contracts::external_driver::test_support::{TERMINAL_TASK, terminal_fixture};
use fixture::*;

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn associated_terminal_executor_uses_original_inputs_and_held_output() {
    use crate::execution::contracts::adapter_protocol::{
        AdapterEnvelope, AdapterMessage, HostEnvelope, HostMessage, ProtocolCapability,
    };
    use crate::execution::contracts::terminal_identity::namespace::TerminalRunNonce;
    use crate::runs::trial::{
        LocalProvider,
        fake::{FakeContainerState, FakeScript},
    };
    use aiperf_core::clock::Clock;
    use aiperf_core::clock::SimClock;
    use aiperf_core::clock::cancellation::RunCancellation;
    use std::{collections::BTreeMap, rc::Rc};
    tokio::task::LocalSet::new().run_until(async {
        macro_rules! drop_ownership_after_busy_control {
            ($owner:ident, $moved:ident, $mode:ident) => {{
                let held_error = match crate::runs::reporting::write_report(&$moved) {
                    Err(error) => error,
                    Ok(_) => panic!("a live owner must hold the report writer lock"),
                };
                assert!(
                    format!("{held_error:#}").contains("another aiperf process holds the run directory"),
                    "{}: unexpected held-owner report error: {:#}", $mode, held_error
                );
                drop($owner);
            }};
        }
        for (expected_answer, mode) in [("42", "run"), ("wrong", "run"), ("42", "provider_changed"), ("42", "cancelled"), ("42", "agent_cancel"), ("42", "verifier_cancel"), ("42", "closure_collision")] {
            let (imported, _) = terminal_fixture(TERMINAL_TASK, b"associated-product-wire");
            let mut inputs = ledger_inputs(imported);
            let mut entry = inputs.prepared_images.as_ref().unwrap().entry().clone();
            let verifier = entry.verifier.as_mut().unwrap();
            verifier.architecture = "amd64".into();
            verifier.emulation = None;
            let reference = entry.image_id.clone();
            let verifier_reference = entry.verifier.as_ref().unwrap().image_id.clone();
            inputs.prepared_images = Some(crate::runs::trial::images::select_prepared_image_entry(
                inputs.source.clone(), crate::execution::task::selection::separate_verifier_metadata(&inputs.imported.package).unwrap(), entry, None).unwrap());
            let store = tempfile::tempdir().unwrap();
            let store_path = store.path().join("images.json");
            let images = BTreeMap::from([
                (reference.clone(), serde_json::json!(["agent", {"/logs/artifacts/answer.txt":"42"}])),
                (verifier_reference.clone(), serde_json::json!(["grader", {
                    "/tests/test.sh":"bundled verifier",
                    "/tests/fake-expect.json":serde_json::to_string(&serde_json::json!({"/logs/artifacts/answer.txt":expected_answer})).unwrap()
                }])),
            ]);
            std::fs::write(&store_path, serde_json::to_vec(&serde_json::json!({
                "images": images, "tags": {}, "workdirs": {reference.clone(): "/testbed", verifier_reference.clone(): "/"}
            })).unwrap()).unwrap();
            let state = FakeContainerState::new(FakeScript { image_store: Some(store_path), ..Default::default() });

            // A pure description supplies the transcript correlation without sealing
            // a Driver. The sole preparation below uses the actual configured provider.
            let provider = LocalProvider::Fake(state.clone());
            let mut config = config();
            config.dataset = serde_json::from_value(serde_json::json!({"kind":"harbor","lock":"never-reopened.lock","tasks":["locked-member"]})).unwrap();
            config.sandbox.as_mut().unwrap().image_ledger = Some("never-reopened.images.jsonl".into());
            config.sandbox.as_mut().unwrap().image = Some("operator:must-not-win".into());
            config.agent.env.insert("PRIVATE".into(), "${HOST}".into());
            let nonce = TerminalRunNonce::from_bytes([83;32]);
            let mut reads = 0;
            let preview = description::resolve_description(description::DescriptionInputs {
                config: &config, task: &inputs, mechanism: facts(), namespace: nonce.namespace(),
                has_opaque_environment: true, implementation_package_version: env!("CARGO_PKG_VERSION"),
            }).unwrap();
                    let mut stdout = serde_json::to_vec(&AdapterEnvelope::new(
                        preview.trial.trial_id().as_str(),
                        "startup",
                        0,
                        "hello",
                        AdapterMessage::Ready {
                            protocol_version: 1,
                            capabilities: vec![ProtocolCapability::Driver],
                            implementation_digest: ArtifactDigest::from_bytes(
                                b"external-driver-transaction",
                            ),
                        },
                    ))
                    .unwrap();
                    stdout.push(b'\n');
                    stdout.extend(
                        serde_json::to_vec(&AdapterEnvelope::new(
                            preview.trial.trial_id().as_str(),
                            "external-driver-terminal",
                            1,
                            "external-driver-terminal",
                            AdapterMessage::TrialTerminalCandidate {
                                output: serde_json::json!({"private":"discard-me", "score":99}),
                            },
                        ))
                        .unwrap(),
                    );
                    stdout.push(b'\n');
            if mode == "agent_cancel" {
                // Keep Ready but withhold the candidate, leaving actual Driver work pending.
                stdout.truncate(stdout.iter().position(|byte| *byte == b'\n').unwrap() + 1);
            }
            state.set_agent_protocol_transcript(vec!["/tools/driver.sh".into()], stdout);
            let prepared = prepare_terminal_run(&config, inputs, provider.ordinary_runtime_facts().unwrap(), endpoint(), nonce.namespace(), |name| {
                assert_eq!(name, "HOST"); reads += 1; Some("private-canary".into())
            }).unwrap();
            assert_eq!(reads, 1);
            assert_eq!(prepared.source().ordinal, 7);
            assert_eq!(prepared.trial().trial_id(), preview.trial.trial_id());
            let original_source = prepared.source().clone();
            let original_imported = prepared.trial().imported().clone();

            let (root, owner) = association_owner_fixture(&prepared);
            let associated = prepared.publish_terminal_association(nonce, &owner).unwrap();
            let trial_key = associated.association().trial_key.clone();
            let relative = trial_key.directory();
            let execution = associated.association().execution.clone();
            let relocation = tempfile::tempdir().unwrap();
            let moved = relocation.path().join("held-run");
            std::fs::rename(root.path(), &moved).unwrap();
            std::fs::create_dir(root.path()).unwrap();
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let cancellation = RunCancellation::new();
            if mode == "cancelled" { cancellation.cancel(); }
            let changed = FakeContainerState::new(FakeScript::default());
            let supplied = if mode == "provider_changed" { LocalProvider::Fake(changed.clone()) } else { provider };
            if mode == "closure_collision" {
                assert!(association::execution::before_closed_agent_publication_once(|directory| {
                    aiperf_core::fsio::artifact_file::write_create_new_at(
                        directory,
                        "agent-closed.json",
                        b"original-collision-control",
                    )?;
                    Ok(())
                }));
            }
            let verifier_started = (mode == "verifier_cancel").then(|| state.block_next_verifier());
            let result = if mode == "agent_cancel" || mode == "verifier_cancel" {
                let mut execution = Box::pin(associated.execute(&supplied, clock, &cancellation, None));
                tokio::time::timeout(std::time::Duration::from_secs(10), async {
                    if let Some(started) = verifier_started {
                        tokio::select! {
                            result = &mut execution => panic!("execution ended before verifier entry: {result:?}"),
                            started = started => started.unwrap(),
                        }
                    } else {
                        let requested = async {
                            loop {
                                let (_, _, input) = state.agent_protocol_observations();
                                let complete = input.split(|byte| *byte == b'\n').filter(|bytes| !bytes.is_empty()).any(|bytes| {
                                    serde_json::from_slice::<HostEnvelope>(bytes).is_ok_and(|frame| matches!(frame.message, HostMessage::RequestTrialTerminal { .. }))
                                });
                                if complete { break; }
                                tokio::task::yield_now().await;
                            }
                        };
                        tokio::select! {
                            result = &mut execution => panic!("execution ended before terminal request: {result:?}"),
                            () = requested => {},
                        }
                    }
                    cancellation.cancel();
                    execution.await
                }).await.expect("active terminal cancellation must settle")
            } else {
                associated.execute(&supplied, clock, &cancellation, None).await
            };
            assert_eq!(reads, 1, "execution cannot resolve the host environment again");
            assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 0, "replacement root is never execution authority");
            if mode == "provider_changed" || mode == "cancelled" {
                assert!(result.is_err());
                assert!(!moved.join("trials").exists());
                assert!(owner.open_trial_directory(&trial_key).is_err());
                assert!(!moved.join("trials").exists());
                assert!(state.log().is_empty());
                assert!(changed.log().is_empty());
                assert_eq!(state.agent_protocol_observations().0, 0);
                drop_ownership_after_busy_control!(owner, moved, mode);
                crate::runs::reporting::write_report(&moved).unwrap();
                continue;
            }
            let terminal_result = result.unwrap();
            let disposition = terminal_result.disposition;
            let summary = terminal_result.summary;
            let active_cancel = mode == "agent_cancel" || mode == "verifier_cancel";
            if active_cancel {
                assert!(summary.reward.is_none());
                assert!(matches!(summary.verification, Some(crate::model::wire::trial::record::VerifyRecord::NotRun {})));
            } else if mode == "closure_collision" {
                assert!(summary.reward.is_none());
                assert!(matches!(summary.verification, Some(crate::model::wire::trial::record::VerifyRecord::Failed(crate::model::wire::trial::record::StageFailure {stage: crate::model::wire::trial::stage::TrialStage::Freeze, ..}))));
            } else {
                assert_eq!(summary.reward, Some(if expected_answer == "42" {1.0} else {0.0}));
            }
            assert!(summary.stop.is_none());
            assert!(summary.counters.is_none());
            assert!(summary.ledger.is_none());
            assert!(summary.external.is_none());
            assert_eq!(summary.external_wall_time_ns.is_some(), mode != "agent_cancel");
            assert_eq!(summary.records_written, 0);
            assert_eq!(summary.external_capture.unwrap().capture, "missing");
            assert_eq!(summary.external_capture.unwrap().model_metrics, "absent");
            let trial = moved.join(relative.as_str());
            let raw = std::fs::read(trial.join("trial.json")).unwrap();
            let document: serde_json::Value = serde_json::from_slice(&raw).unwrap();
            let original: crate::execution::contracts::terminal_result::TerminalTrialRecord = serde_json::from_slice(&raw).unwrap();
            original.validate().unwrap();
            if mode == "closure_collision" {
                assert_eq!(disposition, crate::execution::contracts::terminal_result::TerminalCommandDisposition::InfrastructureFailed);
                assert_eq!(original.completion.as_ref().unwrap().disposition, disposition);
                assert_eq!(std::fs::read(trial.join("agent-closed.json")).unwrap(), b"original-collision-control");
                assert!(trial.join("agent-stage.json").is_file());
                assert!(!state.log().iter().any(|entry| entry.starts_with("verify:")));
                assert_eq!(state.live_containers(), 0);
                drop_ownership_after_busy_control!(owner, moved, mode);
                crate::runs::reporting::write_report(&moved).unwrap();
                continue;
            }
            let refused = tempfile::tempdir().unwrap();
            let refused_directory = std::fs::File::open(refused.path()).unwrap();
            let mut invalid = original.clone();
            invalid.completion = None;
            assert!(crate::runs::run_plan::write_terminal_trial_json_at(&refused_directory, &invalid).is_err());
            invalid = original.clone();
            invalid.verification = crate::model::wire::trial::record::VerifyRecord::Verified {
                metrics: std::collections::BTreeMap::from([("reward".into(), 0.0), ("invalid".into(), f64::NAN)]),
                exit_status: 0, apply: crate::model::wire::trial::record::PatchApply::Artifacts,
                reward_digest: "original-reward".into(), is_reward_json: true,
            };
            invalid.reward = Some(0.0);
            invalid.completion = Some(crate::execution::contracts::terminal_result::TerminalCompletionRecord::new(crate::execution::contracts::terminal_result::TerminalCommandDisposition::Completed));
            invalid.validate().unwrap();
            assert!(crate::runs::run_plan::write_terminal_trial_json_at(&refused_directory, &invalid).is_err(), "nonfinite verification cannot become a null raw result");
            assert_eq!(std::fs::read_dir(refused.path()).unwrap().count(), 0);
            let read_result = |max_bytes| association::result::read_terminal_result(
                association::TerminalAssociationReadContext {
                    config: &config, imported: &original_imported, source: &original_source,
                    mechanism: &facts(), has_opaque_environment: true,
                    implementation_package_version: env!("CARGO_PKG_VERSION"), nonce,
                }, &owner, max_bytes,
            );
            let read_closure = |max_bytes| association::closure::read_terminal_agent_closure(
                association::TerminalAssociationReadContext {
                    config: &config, imported: &original_imported, source: &original_source,
                    mechanism: &facts(), has_opaque_environment: true,
                    implementation_package_version: env!("CARGO_PKG_VERSION"), nonce,
                }, &owner, max_bytes,
            );
            let readback = read_result(u64::MAX).unwrap();
            assert_eq!(serde_json::to_value(readback.record()).unwrap(), document);
            assert!(readback.qualification().has_recorded_prepared_selection);
            assert_eq!(readback.qualification().capture_bytes_match_original_seal, mode != "agent_cancel");
            assert!(!readback.qualification().has_unrecorded_completion);
            let replayed = readback.into_original_result().unwrap();
            assert_eq!(replayed.disposition, disposition);
            assert_eq!(replayed.summary.reward, summary.reward);
            assert_eq!(replayed.summary.external_terminal, summary.external_terminal);
            let result_path = trial.join("trial.json");
            assert!(read_result(0).is_err());
            for pointer in ["/task_id", "/repetition_index", "/trial_index", "/sandbox/agent_network", "/image_id", "/selected_verifier_image_id", "/verifier_image_id"] {
                let mut foreign = document.clone();
                if let Some(field) = foreign.pointer_mut(pointer) {
                    *field = if field.is_number() { serde_json::json!(field.as_u64().unwrap() + 1) } else { serde_json::json!("foreign") };
                } else {
                    assert!(matches!(pointer, "/selected_verifier_image_id" | "/verifier_image_id"));
                    foreign.as_object_mut().unwrap().insert(pointer.trim_start_matches('/').into(), serde_json::json!("foreign"));
                }
                std::fs::write(&result_path, serde_json::to_vec(&foreign).unwrap()).unwrap();
                assert!(read_result(u64::MAX).is_err(), "{mode}: {pointer}");
            }
            let mut degraded = document.clone();
            let collected_entry = degraded["artifacts"].as_array_mut().unwrap().iter_mut().find(|entry| entry["status"] == "ok");
            assert!(mode != "run" || collected_entry.is_some(), "successful fixture must exercise the persistence downgrade");
            if let Some(entry) = collected_entry {
                entry["status"] = serde_json::json!("failed");
                entry.as_object_mut().unwrap().remove("inventory");
                std::fs::write(&result_path, serde_json::to_vec(&degraded).unwrap()).unwrap();
                assert!(read_result(u64::MAX).is_ok(), "diagnostic persistence can fail after successful sealed collection");
            }
            let mut markerless = document.clone();
            markerless.as_object_mut().unwrap().remove("completion");
            markerless.as_object_mut().unwrap().remove("clock");
            std::fs::write(&result_path, serde_json::to_vec(&markerless).unwrap()).unwrap();
            let unrecorded = read_result(u64::MAX).unwrap();
            assert!(unrecorded.qualification().has_unrecorded_completion);
            assert!(unrecorded.qualification().has_unrecorded_clock);
            assert!(unrecorded.into_original_result().is_none());
            {
                use sha2::{Digest, Sha256};
                let patch_path = trial.join("patch.diff");
                let patch_bytes = b"retained original patch";
                let mut with_patch = document.clone();
                with_patch["patch"] = serde_json::json!({"path":"patch.diff", "bytes":patch_bytes.len(), "sha256":format!("{:x}", Sha256::digest(patch_bytes))});
                std::fs::write(&patch_path, patch_bytes).unwrap();
                std::fs::write(&result_path, serde_json::to_vec(&with_patch).unwrap()).unwrap();
                assert!(read_result(u64::MAX).is_ok(), "original patches use SHA-256, not artifact BLAKE3");
                std::fs::write(&patch_path, vec![b'x'; patch_bytes.len()]).unwrap();
                assert!(read_result(u64::MAX).is_err());
                std::fs::remove_file(&patch_path).unwrap();
            }
            std::fs::remove_file(&result_path).unwrap();
            assert!(read_result(u64::MAX).is_err());
            std::os::unix::fs::symlink(trial.join("absent-result"), &result_path).unwrap();
            assert!(read_result(u64::MAX).is_err());
            std::fs::remove_file(&result_path).unwrap();
            std::fs::write(&result_path, &raw).unwrap();
            assert_eq!(read_result(u64::MAX).unwrap().record().reward, summary.reward);
            assert_eq!(reads, 1, "whole-result readback never resolves private values");
            assert_eq!(original.completion.as_ref().unwrap().disposition, disposition);
            assert_eq!(disposition, if active_cancel { crate::execution::contracts::terminal_result::TerminalCommandDisposition::Interrupted } else { crate::execution::contracts::terminal_result::TerminalCommandDisposition::Completed });
            assert_eq!(document["task_id"], trial_key.repetition.task_id);
            if mode == "agent_cancel" {
                assert!(summary.external_terminal.is_none());
                assert!(document.get("external_terminal").is_none());
                assert!(document.get("artifact_capture").is_none());
                assert!(!trial.join("agent-stage.json").exists());
                assert!(!trial.join("agent-closed.json").exists());
                assert!(read_closure(u64::MAX).unwrap().is_none());
            } else {
                use sha2::{Digest as _, Sha256};
                let closed: crate::model::wire::agent_stage::ClosedAgentStageRecord = serde_json::from_slice(&std::fs::read(trial.join("agent-closed.json")).unwrap()).unwrap();
                assert_eq!(closed.stage_sha256, <[u8;32]>::from(Sha256::digest(std::fs::read(trial.join("agent-stage.json")).unwrap())));
                assert_eq!(closed.association_sha256, <[u8;32]>::from(Sha256::digest(owner.read_terminal_association_bytes().unwrap())));
                assert_eq!(&closed.agent, original.external_terminal.as_ref().unwrap().identity());
                assert_eq!(Some(closed.verification_authority), original.verification_authority);
                assert_eq!(serde_json::to_value(closed.verifier_network).unwrap(), serde_json::json!(original.sandbox.verifier_network));
                let control: crate::model::wire::agent_stage::AgentStageRecord = serde_json::from_slice(&std::fs::read(trial.join("agent-stage.json")).unwrap()).unwrap();
                assert_eq!(control.execution, execution);
                assert_eq!(serde_json::to_value(&control.artifact_capture).unwrap(), document["artifact_capture"]);
                assert_eq!(serde_json::to_value(&control.image_id).unwrap(), document["image_id"]);
                assert_eq!(serde_json::to_value(&control.selected_verifier_image_id).unwrap(), document["selected_verifier_image_id"]);
                let effects = state.log();
                let checkpoint_path = trial.join("agent-closed.json");
                let checkpoint_bytes = std::fs::read(&checkpoint_path).unwrap();
                let stage_path = trial.join("agent-stage.json");
                let stage_bytes = std::fs::read(&stage_path).unwrap();
                let closure_bound = checkpoint_bytes.len().max(stage_bytes.len()) as u64;
                let retained = read_closure(closure_bound).unwrap().unwrap();
                assert_eq!(retained.checkpoint, closed);
                assert_eq!(retained.stage, control);
                assert_eq!(retained.artifacts.len() as u64, control.artifact_capture.artifact_count());
                assert!(retained.prepared_image_entry.is_some());
                assert!(read_closure(0).is_err());
                let checkpoint_value = serde_json::to_value(&closed).unwrap();
                for pointer in ["/association_sha256/0", "/stage_sha256/0", "/agent/image", "/verification_authority", "/verifier_network"] {
                    let mut foreign = checkpoint_value.clone();
                    let field = foreign.pointer_mut(pointer).unwrap();
                    *field = if field.is_number() { serde_json::json!(field.as_u64().unwrap() ^ 1) }
                        else if pointer == "/verification_authority" { serde_json::json!("frozen_patch") }
                        else if pointer == "/verifier_network" { serde_json::json!(if closed.verifier_network == crate::model::wire::policy::DisclosedNetwork::Public { "no-network" } else { "public" }) }
                        else { serde_json::json!("foreign-image") };
                    std::fs::write(&checkpoint_path, serde_json::to_vec(&foreign).unwrap()).unwrap();
                    assert!(read_closure(u64::MAX).is_err(), "{pointer}");
                }
                std::fs::write(&checkpoint_path, &checkpoint_bytes).unwrap();
                let mut foreign_stage = serde_json::to_value(&control).unwrap();
                foreign_stage["task"]["ordinal"] = serde_json::json!(control.task.ordinal + 1);
                let foreign_stage_bytes = serde_json::to_vec(&foreign_stage).unwrap();
                let mut matching_hash = closed.clone();
                matching_hash.stage_sha256 = Sha256::digest(&foreign_stage_bytes).into();
                std::fs::write(&stage_path, &foreign_stage_bytes).unwrap();
                std::fs::write(&checkpoint_path, serde_json::to_vec(&matching_hash).unwrap()).unwrap();
                assert!(read_closure(u64::MAX).is_err(), "matching rewritten hashes cannot substitute another acquired source");
                std::fs::write(&stage_path, &stage_bytes).unwrap();
                std::fs::write(&checkpoint_path, &checkpoint_bytes).unwrap();
                let payload_path = trial.join("verification-input/artifacts/payloads.bin");
                let original_payload = std::fs::read(&payload_path).unwrap();
                assert!(!original_payload.is_empty());
                let mut foreign_payload = original_payload.clone(); foreign_payload[0] ^= 1;
                std::fs::write(&payload_path, foreign_payload).unwrap();
                assert!(read_closure(u64::MAX).is_err());
                std::fs::write(&payload_path, &original_payload).unwrap();
                let missing_result = result_path.with_extension("retained");
                std::fs::rename(&result_path, &missing_result).unwrap();
                assert!(read_closure(u64::MAX).unwrap().is_some(), "closure readback does not require final command publication");
                std::fs::rename(&missing_result, &result_path).unwrap();
                let missing_stage = stage_path.with_extension("retained");
                std::fs::rename(&stage_path, &missing_stage).unwrap();
                assert!(read_closure(u64::MAX).is_err());
                std::fs::rename(&missing_stage, &stage_path).unwrap();
                let missing_checkpoint = checkpoint_path.with_extension("retained");
                std::fs::rename(&checkpoint_path, &missing_checkpoint).unwrap();
                assert!(read_closure(u64::MAX).unwrap().is_none());
                std::os::unix::fs::symlink(&missing_checkpoint, &checkpoint_path).unwrap();
                assert!(read_closure(u64::MAX).is_err());
                std::fs::remove_file(&checkpoint_path).unwrap();
                std::fs::rename(&missing_checkpoint, &checkpoint_path).unwrap();
                assert!(read_closure(u64::MAX).unwrap().is_some());
                assert_eq!(state.log(), effects);
                assert_eq!(reads, 1);
                let read_original = |max_bytes| association::stage::read_terminal_agent_stage(
                    association::TerminalAssociationReadContext {
                        config: &config, imported: &original_imported, source: &original_source,
                        mechanism: &facts(), has_opaque_environment: true,
                        implementation_package_version: env!("CARGO_PKG_VERSION"), nonce,
                    }, &owner, max_bytes,
                );
                let stage_path = trial.join("agent-stage.json");
                let stage_bytes = std::fs::read(&stage_path).unwrap();
                let bound = stage_bytes.len() as u64;
                let (correlation, retained) = read_original(bound).unwrap();
                assert_eq!(correlation.execution, execution);
                assert_eq!(retained.as_ref(), Some(&control));
                assert_eq!(read_original(u64::MAX).unwrap().1.as_ref(), Some(&control));
                assert!(read_original(bound - 1).is_err());
                let original_value = serde_json::to_value(&control).unwrap();
                for pointer in ["/task/name", "/task/ordinal", "/task/source_digest", "/task/normalized_package_digest", "/task/harbor_sha256", "/task/lock_sha256", "/task/selection_sha256", "/execution/profile", "/execution/task", "/execution/repetition_index", "/execution/trial", "/execution/generation"] {
                    let mut foreign = original_value.clone();
                    let field = foreign.pointer_mut(pointer).unwrap();
                    *field = if field.is_number() { serde_json::json!(field.as_u64().unwrap() + 1) } else { serde_json::json!("foreign") };
                    let changed = serde_json::to_vec(&foreign).unwrap();
                    std::fs::write(&stage_path, &changed).unwrap();
                    assert!(read_original(bound.max(changed.len() as u64)).is_err(), "{pointer}");
                }
                std::fs::remove_file(&stage_path).unwrap();
                assert!(read_original(bound).unwrap().1.is_none(), "missing is not an empty or completed stage");
                std::os::unix::fs::symlink(trial.join("trial.json"), &stage_path).unwrap();
                assert!(read_original(bound).is_err());
                std::fs::remove_file(&stage_path).unwrap();
                let held_trial = owner.open_trial_directory(&trial_key).unwrap();
                aiperf_core::fsio::artifact_file::write_create_new_at(&held_trial, "agent-stage.json", &stage_bytes).unwrap();
                assert_eq!(read_original(bound).unwrap().1.as_ref(), Some(&control));
                for derived in [trial.clone(), trial.parent().unwrap().to_path_buf()] {
                    let retained = derived.with_extension("retained");
                    std::fs::rename(&derived, &retained).unwrap();
                    std::os::unix::fs::symlink(&retained, &derived).unwrap();
                    assert!(read_original(bound).is_err(), "derived trial aliases are not authority");
                    std::fs::remove_file(&derived).unwrap();
                    std::fs::rename(&retained, &derived).unwrap();
                }
                assert_eq!(read_original(bound).unwrap().1.as_ref(), Some(&control));
                assert_eq!(reads, 1, "readback cannot resolve private values again");
                assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 0, "readback never adopts the replacement root");
                assert_eq!(document["external_terminal"], serde_json::to_value(summary.external_terminal.as_ref().unwrap()).unwrap());
            }
            if mode == "agent_cancel" { assert!(document["image_id"].is_null()); }
            else { assert_eq!(document["image_id"], reference); }
            if !active_cancel { assert_eq!(document["verifier_image_id"], verifier_reference); }
            if active_cancel {
                assert_eq!(document["verification"]["kind"], "not_run");
                assert!(document["reward"].is_null());
                assert!(!state.log().iter().any(|entry| entry == "verify:grader"));
            }
            assert_eq!(document["capture"], "missing");
            assert_eq!(document["model_metrics"], "absent");
            if mode != "agent_cancel" {
                assert!(document["artifacts"].as_array().unwrap().iter().any(|entry| entry["source"] == "/logs/artifacts" && entry["status"] == "ok"));
            }
            for field in ["stop", "counters", "ledger", "trajectory"] { assert_eq!(document.get(field), Some(&serde_json::Value::Null)); }
            let raw = String::from_utf8(raw).unwrap();
            assert!(!raw.contains("discard-me")); assert!(!raw.contains("private-canary"));
            let (starts, stops, input) = state.agent_protocol_observations();
            assert_eq!((starts, stops), (1, usize::from(mode == "agent_cancel")));
            let frames: Vec<HostEnvelope> = input.split(|byte| *byte == b'\n').filter(|bytes| !bytes.is_empty()).map(|bytes| serde_json::from_slice(bytes).unwrap()).collect();
            assert!(matches!(frames.as_slice(), [HostEnvelope { message: HostMessage::Hello { .. }, .. }, HostEnvelope { message: HostMessage::RequestTrialTerminal { .. }, .. }]));
            assert_eq!(document["teardown_errors"].as_array().unwrap().is_empty(), !active_cancel);
            assert_eq!(state.live_containers(), 0);
            drop_ownership_after_busy_control!(owner, moved, mode);
            let report = crate::runs::reporting::reader::read_run_dir(&moved).unwrap();
            assert_eq!(report.journal_complete, Some(!active_cancel));
            crate::runs::reporting::write_report(&moved).unwrap();
            let published: serde_json::Value = serde_json::from_slice(
                &std::fs::read(moved.join("report.json")).unwrap(),
            ).unwrap();
            let profile = &published["profiles"][&trial_key.repetition.endpoint_profile_id];
            assert_eq!(profile["complete"], !active_cancel, "{mode}");
            assert_eq!(profile["completion"], if active_cancel { "incomplete" } else { "complete" });
            if active_cancel {
                assert_eq!(profile["excluded"], 1);
                assert_eq!(profile["unscored"], 0);
            }
            let observed = &report.profiles[&trial_key.repetition.endpoint_profile_id].tasks[0].repetitions[0];
            assert_eq!(observed.reward, summary.reward);
            assert_eq!(observed.external_terminal, summary.external_terminal);
            assert!(observed.stop.is_none());
            assert!(observed.counters.is_none());
        }
    }).await;
}

/// The terminal driver's live observation seam (`--web`'s single-trial
/// live arm): the observer sees exactly the driver's own boundaries in
/// order — provisioning at admission, the agent stage and its delivered
/// wall budget when the Driver session opens, the freeze when the settled
/// terminal exchange proceeds to the patch capture, and verification when
/// the fresh verifier pass begins — and an exchange that never settles
/// (the Driver fails before a terminal candidate) reports no freeze and
/// no verification: a live view follows the actual lifecycle, never a
/// fabricated one.
#[cfg(unix)]
async fn terminal_stage_boundaries_for_settle_case(settled: bool) {
    use crate::execution::contracts::adapter_protocol::{
        AdapterEnvelope, AdapterMessage, HostEnvelope, HostMessage, ProtocolCapability,
    };
    use crate::execution::contracts::terminal_identity::namespace::TerminalRunNonce;
    use crate::model::wire::trial::stage::TrialStage;
    use crate::runs::trial::{
        LocalProvider,
        fake::{FakeContainerState, FakeScript},
    };
    use aiperf_core::clock::SimClock;
    use aiperf_core::clock::cancellation::RunCancellation;
    use std::future::{Future, poll_fn};
    use std::sync::{Arc, Mutex};
    use std::{collections::BTreeMap, rc::Rc};

    /// Records the reported boundaries in call order.
    #[derive(Default)]
    struct Recording {
        stages: Mutex<Vec<TrialStage>>,
        budgets: Mutex<Vec<Option<std::time::Duration>>>,
    }
    impl crate::runs::external_agent::run::TerminalRunObserver for Recording {
        fn stage(&self, stage: TrialStage) {
            self.stages.lock().unwrap().push(stage);
        }
        fn agent_session_opened(&self, wall_time: Option<std::time::Duration>) {
            self.budgets.lock().unwrap().push(wall_time);
        }
    }

    let clock = Rc::new(SimClock::new());
    tokio::task::LocalSet::new().run_until(async {
        let (imported, _) = terminal_fixture(TERMINAL_TASK, b"associated-live-observer");
        let mut inputs = ledger_inputs(imported);
        let mut entry = inputs.prepared_images.as_ref().unwrap().entry().clone();
        let verifier = entry.verifier.as_mut().unwrap();
        verifier.architecture = "amd64".into();
        verifier.emulation = None;
        let reference = entry.image_id.clone();
        let verifier_reference = entry.verifier.as_ref().unwrap().image_id.clone();
        inputs.prepared_images = Some(
            crate::runs::trial::images::select_prepared_image_entry(
                inputs.source.clone(),
                crate::execution::task::selection::separate_verifier_metadata(
                    &inputs.imported.package,
                )
                .unwrap(),
                entry,
                None,
            )
            .unwrap(),
        );
        let store = tempfile::tempdir().unwrap();
        let store_path = store.path().join("images.json");
        let images = BTreeMap::from([
            (
                reference.clone(),
                serde_json::json!(["agent", {"/logs/artifacts/answer.txt":"42"}]),
            ),
            (
                verifier_reference.clone(),
                serde_json::json!(["grader", {
                    "/tests/test.sh":"bundled verifier",
                    "/tests/fake-expect.json":serde_json::to_string(&serde_json::json!({"/logs/artifacts/answer.txt":"42"})).unwrap()
                }]),
            ),
        ]);
        std::fs::write(&store_path, serde_json::to_vec(&serde_json::json!({
            "images": images, "tags": {}, "workdirs": {reference.clone(): "/testbed", verifier_reference.clone(): "/"}
        })).unwrap()).unwrap();
        let state = FakeContainerState::new(FakeScript {
            image_store: Some(store_path),
            ..Default::default()
        });
        let provider = LocalProvider::Fake(state.clone());
        let mut config = config();
        config.dataset = serde_json::from_value(serde_json::json!({"kind":"harbor","lock":"never-reopened.lock","tasks":["locked-member"]})).unwrap();
        config.sandbox.as_mut().unwrap().image_ledger = Some("never-reopened.images.jsonl".into());
        config.sandbox.as_mut().unwrap().image = Some("operator:must-not-win".into());
        // Preserve the reported 10 s and 2 s wall budgets. The settled
        // in-memory exchange consumes no virtual time; the unsettled
        // transcript never supplies a candidate, so explicitly advance its
        // armed Driver deadline. Keep Tokio's reactor for artifact I/O wakes.
        config.agent.limits.wall_time_seconds = Some(if settled { 10.0 } else { 2.0 });
        let nonce = TerminalRunNonce::from_bytes([91; 32]);
        // A pure description supplies the transcript correlation
        // without sealing a Driver (the execution's own preparation
        // is the sole one).
        let preview = description::resolve_description(description::DescriptionInputs {
            config: &config,
            task: &inputs,
            mechanism: facts(),
            namespace: nonce.namespace(),
            has_opaque_environment: false,
            implementation_package_version: env!("CARGO_PKG_VERSION"),
        })
        .unwrap();
        let mut stdout = serde_json::to_vec(&AdapterEnvelope::new(
            preview.trial.trial_id().as_str(),
            "startup",
            0,
            "hello",
            AdapterMessage::Ready {
                protocol_version: 1,
                capabilities: vec![ProtocolCapability::Driver],
                implementation_digest: ArtifactDigest::from_bytes(b"external-driver-transaction"),
            },
        ))
        .unwrap();
        stdout.push(b'\n');
        if settled {
            stdout.extend(
                serde_json::to_vec(&AdapterEnvelope::new(
                    preview.trial.trial_id().as_str(),
                    "external-driver-terminal",
                    1,
                    "external-driver-terminal",
                    AdapterMessage::TrialTerminalCandidate {
                        output: serde_json::json!({"private":"discard-me", "score":99}),
                    },
                ))
                .unwrap(),
            );
            stdout.push(b'\n');
        }
        state.set_agent_protocol_transcript(vec!["/tools/driver.sh".into()], stdout);
        let prepared = prepare_terminal_run(
            &config,
            inputs,
            provider.ordinary_runtime_facts().unwrap(),
            endpoint(),
            nonce.namespace(),
            |_| panic!("no host input"),
        )
        .unwrap();
        let (_root, owner) = association_owner_fixture(&prepared);
        let associated = prepared
            .publish_terminal_association(nonce, &owner)
            .unwrap();
        let observer = Arc::new(Recording::default());
        let cancellation = RunCancellation::new();
        let execution = associated.execute(
            &provider,
            clock.clone(),
            &cancellation,
            Some(observer.as_ref() as &dyn crate::runs::external_agent::run::TerminalRunObserver),
        );
        tokio::pin!(execution);
        let mut has_expired = false;
        let result = poll_fn(|cx| {
            let result = execution.as_mut().poll(cx);
            if result.is_pending() && !settled && !has_expired {
                let (_, _, input) = state.agent_protocol_observations();
                let has_terminal_request = input
                    .split(|byte| *byte == b'\n')
                    .filter(|bytes| !bytes.is_empty())
                    .any(|bytes| {
                        serde_json::from_slice::<HostEnvelope>(bytes).is_ok_and(|frame| {
                            matches!(frame.message, HostMessage::RequestTrialTerminal { .. })
                        })
                    });
                // Agent stage and a wall timer also exist during startup.
                // This frame proves Ready negotiated and the withheld
                // terminal candidate is the exchange actually awaiting expiry.
                if has_terminal_request && clock.next_event_time() == Some(2_000_000_000) {
                    assert_eq!(clock.now_ns(), 0);
                    assert_eq!(
                        *observer.stages.lock().unwrap(),
                        [TrialStage::Provision, TrialStage::Agent],
                    );
                    clock.advance_to(1_999_999_999);
                    assert!(execution.as_mut().poll(cx).is_pending(), "not expired one ns early");
                    clock.advance_to(2_000_000_000);
                    has_expired = true;
                }
                // The timer can be armed by a local protocol task. Observe its
                // registration without advancing time or starving artifact I/O.
                cx.waker().wake_by_ref();
            }
            result
        }).await.unwrap();
        let stages = observer.stages.lock().unwrap().clone();
        let budgets = observer.budgets.lock().unwrap().clone();
        if settled {
            assert_eq!(clock.now_ns(), 0, "a settled exchange needs no virtual wait");
            assert_eq!(result.summary.reward, Some(1.0));
            assert_eq!(
                stages,
                [
                    TrialStage::Provision,
                    TrialStage::Agent,
                    TrialStage::Freeze,
                    TrialStage::Verify
                ],
                "the settled exchange reports every boundary in order"
            );
            // The session's reported budget is the trial's
            // configured agent wall budget — the test's 10 s override
            // (see above) — never the remaining allowance; the route
            // has no model-call ceiling, and no model-call fact is
            // ever reported.
            assert_eq!(
                budgets,
                [Some(std::time::Duration::from_secs(10))],
                "the session-opened observation carries the configured wall budget"
            );
        } else {
            assert_eq!(
                clock.now_ns(),
                2_000_000_000,
                "the unsettled Driver expires exactly at its wall deadline"
            );
            assert!(result.summary.reward.is_none());
            assert_eq!(
                stages,
                [TrialStage::Provision, TrialStage::Agent],
                "an exchange that never settles reports no freeze and no verification"
            );
            assert_eq!(
                budgets,
                [Some(std::time::Duration::from_secs(2))],
                "the unsettled exchange still reports its own configured wall budget"
            );
        }
        assert_eq!(state.live_containers(), 0);
    }).await;
}

/// The settled exchange reports every boundary in order.
#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn terminal_execution_reports_its_own_stage_boundaries_in_order() {
    terminal_stage_boundaries_for_settle_case(true).await;
}

/// An exchange that never settles reports no freeze and no verification.
#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn terminal_execution_reports_no_freeze_or_verification_when_the_exchange_never_settles() {
    terminal_stage_boundaries_for_settle_case(false).await;
}
