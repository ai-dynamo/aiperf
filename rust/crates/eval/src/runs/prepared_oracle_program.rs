// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Genuine prepared Oracle effects and coordinated descriptive-byte tampering controls.
//! These fixtures do not qualify real providers or turn decoded bytes into authority.

use std::path::Path;
use std::sync::Arc;

use crate::execution::task::harbor::{BoundHarborTask, OriginalHarborTask};
use crate::execution::task::source_identity::TaskSourceIdentity;
use crate::runs::trial::LocalProvider;
use crate::runs::trial::fake::{FakeContainerState, FakeScript};
use crate::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};
use serde_json::{Value, json};
use sha2::{Digest as _, Sha256};

/// Original source, actual prepared task and the provider that owns its images.
pub struct Fixture {
    /// Keep the original source directory alive through all effects.
    pub _source: tempfile::TempDir,
    /// Complete original ordinal bindings, with actual ledger images attached.
    pub task: BoundHarborTask,
    /// Original fake provider, not a synthesized execution result.
    pub provider: LocalProvider,
    /// Actual effect observations and narrow fault injection.
    pub state: Arc<FakeContainerState>,
}

/// Prepare genuine emulated Agent images and optional independent verifier images.
pub async fn prepared(separate: bool) -> Fixture {
    let source = aiperf_test_support::scratch::tempdir();
    for directory in [
        "environment",
        "tests",
        "steps/one/solution",
        "steps/two/solution",
        "steps/two/tests",
    ] {
        std::fs::create_dir_all(source.path().join(directory)).unwrap();
    }
    let verifier = if separate {
        "[verifier]\nenvironment_mode='separate'\n[verifier.environment]\nworkdir='/work'\nnetwork_mode='no-network'\n"
    } else {
        ""
    };
    std::fs::write(source.path().join("task.toml"), format!(
        "schema_version='1.0'\nmulti_step_reward_strategy='mean'\nartifacts=['/work/answer.txt']\n[environment]\nworkdir='/work'\nnetwork_mode='no-network'\n{verifier}[[steps]]\nname='one'\n[[steps]]\nname='two'\n"
    )).unwrap();
    for (path, content) in [
        (
            "environment/Dockerfile",
            "FROM swebench/sweb.eval.x86_64.fixture:latest\nWORKDIR /work\n",
        ),
        (
            "environment/fake-image.json",
            r#"{"task":"prepared-oracle","workdir":"/work","files":{}}"#,
        ),
        ("tests/Dockerfile", "FROM fixture\nWORKDIR /work\n"),
        (
            "tests/fake-image.json",
            r#"{"task":"prepared-grader","workdir":"/work","files":{"/tests/test.sh":"bundled verifier","/tests/fake-expect.json":"{\"/work/answer.txt\":\"42\"}"}}"#,
        ),
        ("tests/test.sh", "exit 0\n"),
        ("tests/fake-expect.json", r#"{"/work/answer.txt":"42"}"#),
        ("steps/one/instruction.md", "first"),
        ("steps/two/instruction.md", "second"),
        ("steps/one/solution/solve.sh", "write /work/answer.txt 42\n"),
        ("steps/two/solution/solve.sh", "write /work/marker.txt 43\n"),
        ("steps/two/tests/test.sh", "exit 0\n"),
        (
            "steps/two/tests/fake-expect.json",
            r#"{"/work/answer.txt":"42"}"#,
        ),
    ] {
        std::fs::write(source.path().join(path), content).unwrap();
    }
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(source.path().to_string_lossy()).unwrap())
        .unwrap();
    let identity = TaskSourceIdentity::from_package(&imported, "prepared-oracle");
    let mut bindings = OriginalHarborTask::materialize(imported)
        .unwrap()
        .bind_step(identity, 0, None)
        .unwrap()
        .into_program_bindings()
        .unwrap();
    let config = serde_json::from_value(json!({
        "schema":"aiperf.eval/1", "dataset":{"kind":"instruction", "instruction":"fixture"},
        "agent":{"kind":"native", "preset":"echo"}
    }))
    .unwrap();
    for task in &mut bindings {
        task.resolve_task_environment(&config, |_| None).unwrap();
    }
    let state = FakeContainerState::new(
        serde_json::from_value::<FakeScript>(json!({
            "platform":["linux", "arm64"]
        }))
        .unwrap(),
    );
    if separate {
        // The fake defaults every built image to amd64; the verifier build targets
        // the arm64 daemon, independently of the emulated Agent image.
        let bytes = std::fs::read(source.path().join("tests/fake-image.json")).unwrap();
        state.seed_resident_image_on(
            &format!("sha256:{:x}", Sha256::digest(&bytes)),
            1024,
            "linux",
            "arm64",
        );
    }
    let provider = LocalProvider::Fake(state.clone());
    let ledger = source.path().join("images.jsonl");
    let outcomes = crate::runs::trial::images::images_command(
        &bindings,
        crate::runs::trial::images::ImagesOptions {
            min_free_bytes: 0,
            concurrency: 1,
            ..Default::default()
        },
        &ledger,
        &provider,
    )
    .await
    .unwrap();
    assert_eq!(outcomes.len(), bindings.len());
    assert!(
        outcomes.iter().all(|outcome| matches!(
            outcome,
            crate::runs::trial::images::TaskImageOutcome::Prepared { .. }
        )),
        "fixture image preparation failed: {outcomes:?}"
    );
    let sandbox = serde_json::from_value(json!({"image_ledger":ledger})).unwrap();
    crate::runs::trial::images::attach_ledger_images(bindings.iter_mut(), &sandbox).unwrap();
    for task in &bindings {
        let crate::execution::task::image::TaskImage::Prepared(image) = &task.image else {
            panic!("original prepared image missing");
        };
        assert!(
            image.emulation.is_some(),
            "genuine emulation observation required"
        );
        if separate {
            assert!(task.verifier.as_ref().unwrap().image.is_some());
        }
    }
    Fixture {
        _source: source,
        task: BoundHarborTask::from_prepared_bindings(bindings).unwrap(),
        provider,
        state,
    }
}

/// Change only synthetic fixture observation files, updating their exact framing
/// digests and the outer descriptive reference. No witness, grade or key is forged.
pub fn omit_observation(directory: &Path, field: &str) {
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
    let mut changed = 0;
    while at < frames.len() {
        let mut header = frames[at].clone();
        if header["kind"] != "file" {
            serde_json::to_writer(&mut output, &header).unwrap();
            output.push(b'\n');
            at += 1;
            continue;
        }
        at += 1;
        let mut body = Vec::new();
        while frames[at]["kind"] == "chunk" {
            body.extend(serde_json::from_value::<Vec<u8>>(frames[at]["bytes"].clone()).unwrap());
            at += 1;
        }
        assert_eq!(frames[at]["kind"], "file_end");
        at += 1;
        let path = header["path"].as_str().unwrap();
        if path.ends_with("/outcome.json") || path.ends_with("/reference.json") {
            let mut observation: Value = serde_json::from_slice(&body).unwrap();
            assert!(
                !observation[field].is_null(),
                "fixture lacks expected {field}"
            );
            observation[field] = Value::Null;
            body = serde_json::to_vec(&observation).unwrap();
            changed += 1;
        }
        header["length"] = json!(body.len());
        serde_json::to_writer(&mut output, &header).unwrap();
        output.push(b'\n');
        for chunk in body.chunks(64 * 1024) {
            serde_json::to_writer(&mut output, &json!({"kind":"chunk", "bytes":chunk})).unwrap();
            output.push(b'\n');
        }
        serde_json::to_writer(
            &mut output,
            &json!({"kind":"file_end", "sha256":format!("{:x}", Sha256::digest(&body))}),
        )
        .unwrap();
        output.push(b'\n');
    }
    assert_eq!(
        changed, 4,
        "both original and returned observations for both steps"
    );
    let sha256 = format!("{:x}", Sha256::digest(&output));
    std::fs::write(
        directory
            .join("eligibility-programs")
            .join(format!("{sha256}.jsonl")),
        &output,
    )
    .unwrap();
    document["tasks"][0]["program"] = json!({"sha256":sha256, "length":output.len()});
    if field == "image_id" {
        document["tasks"][0]["image_id"] = Value::Null;
    }
    std::fs::write(metadata, serde_json::to_vec_pretty(&document).unwrap()).unwrap();
}
