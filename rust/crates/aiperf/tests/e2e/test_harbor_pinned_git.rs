// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Pinned conventional Harbor source ownership, independent of a CLI backend.

use std::cell::Cell;
use std::fs;
use std::path::Path;
use std::process::Command;

use aiperf_core::digest::artifact_digest::ArtifactDigest;
use aiperf_eval::execution::contracts::{
    EvalSandboxFactory, HarborAgentContract, HarborSandboxRecipe,
};
use aiperf_eval::execution::{HarborEvaluationCoordinator, LocalProcessSandbox, SandboxRole};
use aiperf_eval::model::wire::execution_error::{AgentCapability, EvalExecutionError};
use aiperf_eval::model::wire::verifier::{
    DeclaredArtifactTransfer, VerifierExecutionError, VerifierMode, VerifierSandboxFactory,
};
use aiperf_eval::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};

struct PreparingSandbox {
    opened: Cell<u32>,
}

impl EvalSandboxFactory for PreparingSandbox {
    fn capabilities(&self) -> &[AgentCapability] {
        &[]
    }

    fn open(&self, _: &HarborSandboxRecipe) -> Result<(), EvalExecutionError> {
        self.opened.set(self.opened.get() + 1);
        Ok(())
    }
}

struct PreparingVerifier;

impl VerifierSandboxFactory for PreparingVerifier {
    fn prepare(
        &self,
        _: VerifierMode,
        _: &[(String, ArtifactDigest)],
    ) -> Result<(), VerifierExecutionError> {
        Ok(())
    }
}

fn run_git<const N: usize>(repository: &Path, arguments: [&str; N]) {
    let status = Command::new("git")
        .arg("-c")
        .arg("commit.gpgsign=false")
        .arg("-C")
        .arg(repository)
        .args(arguments)
        .status()
        .unwrap();
    assert!(status.success());
}

fn git_output<const N: usize>(repository: &Path, arguments: [&str; N]) -> String {
    let output = Command::new("git")
        .arg("-C")
        .arg(repository)
        .args(arguments)
        .output()
        .unwrap();
    assert!(output.status.success());
    String::from_utf8(output.stdout).unwrap().trim().to_owned()
}

fn standard_repository(repository: &Path) -> std::path::PathBuf {
    let task = repository.join("standard");
    fs::create_dir_all(task.join("environment")).unwrap();
    fs::create_dir_all(task.join("tests")).unwrap();
    run_git(repository, ["init"]);
    run_git(repository, ["config", "user.email", "eval@example.invalid"]);
    run_git(repository, ["config", "user.name", "Native Eval"]);
    fs::write(
        task.join("task.toml"),
        "schema_version = \"1.0\"\n[task]\nname = \"example/pinned-standard\"\n",
    )
    .unwrap();
    fs::write(task.join("instruction.md"), "Fix the recorded task.\n").unwrap();
    fs::write(task.join("environment/Dockerfile"), "FROM scratch\n").unwrap();
    fs::write(task.join("tests/test.sh"), "#!/bin/sh\nexit 0\n").unwrap();
    run_git(repository, ["add", "standard"]);
    run_git(repository, ["commit", "-m", "standard task"]);
    task
}

#[test]
fn pinned_git_source_retains_the_recorded_revision_after_head_mutation_and_removal() {
    let temporary = tempfile::tempdir().unwrap();
    let repository = temporary.path().join("tasks");
    let task = standard_repository(&repository);
    let revision = git_output(&repository, ["rev-parse", "HEAD"]);
    assert_eq!(revision.len(), 40);
    let source =
        HarborSource::pinned_git(repository.to_string_lossy(), revision, "standard/task.toml")
            .unwrap();
    let importer = HarborImporter::new(&NativeSourceAcquirer);
    let first = importer.import(&source).unwrap();
    fs::write(task.join("instruction.md"), "Mutated instruction.\n").unwrap();
    run_git(&repository, ["add", "standard"]);
    run_git(&repository, ["commit", "-m", "later task"]);
    let second = importer.import(&source).unwrap();
    fs::remove_dir_all(&repository).unwrap();

    assert_eq!(first.task, second.task);
    assert_eq!(first.package.instruction(), "Fix the recorded task.\n");
    assert_eq!(second.package.instruction(), first.package.instruction());
    let recipe = HarborSandboxRecipe::for_standard_task(
        "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        None,
    )
    .unwrap();
    let materialized = LocalProcessSandbox::new()
        .materialize(&recipe, &first.package, SandboxRole::Agent)
        .unwrap();
    assert_eq!(
        fs::read_to_string(materialized.root().join("instruction.md")).unwrap(),
        "Fix the recorded task.\n"
    );
    assert_eq!(
        fs::read_to_string(materialized.root().join("tests/test.sh")).unwrap(),
        "#!/bin/sh\nexit 0\n"
    );
}

#[test]
fn coordinator_prepares_standard_task_from_pinned_git_tree() {
    let temporary = tempfile::tempdir().unwrap();
    let repository = temporary.path().join("tasks");
    standard_repository(&repository);
    let revision = git_output(&repository, ["rev-parse", "HEAD"]);
    let sandbox = PreparingSandbox {
        opened: Cell::new(0),
    };
    let verifier = PreparingVerifier;
    let coordinator = HarborEvaluationCoordinator::new(&NativeSourceAcquirer, &sandbox, &verifier);
    let imported = coordinator
        .prepare(
            &HarborSource::pinned_git(repository.to_string_lossy(), revision, "standard/task.toml")
                .unwrap(),
            &HarborSandboxRecipe::for_standard_task(
                "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                None,
            )
            .unwrap(),
            &HarborAgentContract::installed(vec![]),
            VerifierMode::Shared,
            &DeclaredArtifactTransfer::new(vec![]).unwrap(),
        )
        .expect("pinned standard task tree must survive coordinator preparation");

    assert_eq!(sandbox.opened.get(), 1);
    assert!(imported.package.is_standard_directory());
    assert_eq!(imported.task.id.as_str(), "example/pinned-standard");
    assert_eq!(imported.package.instruction(), "Fix the recorded task.\n");
    assert_eq!(
        imported.package.verifier_command(),
        ["/bin/sh", "tests/test.sh"]
    );
}
