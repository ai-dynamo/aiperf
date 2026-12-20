// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! The `prebuilt_images` capability gate is satisfiable by the Docker runtime.

use super::*;

/// Imports a Harbor task that pins `docker_image` (`prebuilt`) or ships only a
/// Dockerfile build context (`!prebuilt`).
fn imported_task(prebuilt: bool) -> (tempfile::TempDir, crate::source::import::ImportedTask) {
    let temporary = tempfile::tempdir().expect("create task fixture");
    let task_root = temporary.path().join("task");
    fs::create_dir_all(task_root.join("tests")).expect("create tests directory");
    fs::write(task_root.join("instruction.md"), "Do work.\n").expect("write instruction");
    fs::write(task_root.join("tests/test.sh"), "exit 0\n").expect("write verifier");
    let environment = if prebuilt {
        "[environment]\ndocker_image = \"registry.example/fixture:latest\"\n"
    } else {
        fs::create_dir_all(task_root.join("environment")).expect("create environment directory");
        fs::write(task_root.join("environment/Dockerfile"), "FROM scratch\n")
            .expect("write Dockerfile");
        ""
    };
    fs::write(
        task_root.join("task.toml"),
        format!(
            "schema_version = \"1.0\"\n\n[task]\nname = \"example/prebuilt-preflight\"\n\n{environment}"
        ),
    )
    .expect("write task manifest");
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).expect("local source"))
        .expect("import task fixture");
    (temporary, imported)
}

#[test]
fn docker_cli_runtime_capabilities_declare_prebuilt_images() {
    let runtime = DockerCliRuntime::agent_environment_runtime(
        crate::docker::frozen_clock::FrozenClock::new(),
    );
    let capabilities = runtime.capabilities();
    assert_eq!(
        capabilities,
        capabilities.with_prebuilt_images(),
        "the Docker runtime resolves authored prebuilt images"
    );
}

#[test]
fn prebuilt_image_task_passes_preflight_against_the_docker_runtime() {
    let (_temporary, imported) = imported_task(true);
    let plan = imported.package.execution_plan();
    assert!(
        plan.environment().image_source().reference().is_some(),
        "the fixture must exercise the prebuilt gate"
    );
    let runtime = DockerCliRuntime::agent_environment_runtime(
        crate::docker::frozen_clock::FrozenClock::new(),
    );
    preflight_docker(&runtime, plan).expect("a prebuilt-image task passes Docker preflight");
}

#[test]
fn runtime_without_prebuilt_images_still_refuses_a_prebuilt_task() {
    let (_temporary, prebuilt) = imported_task(true);
    // Same capability set as the Docker runtime minus `prebuilt_images`:
    // only the prebuilt gate may refuse.
    let refused = preflight_docker(
        &ImageBindingRuntime::default(),
        prebuilt.package.execution_plan(),
    );
    assert_eq!(
        refused,
        Err(EvalExecutionError::UnsupportedEnforcement(
            "prebuilt_images"
        ))
    );
    let (_temporary, built) = imported_task(false);
    assert!(
        built
            .package
            .execution_plan()
            .environment()
            .image_source()
            .reference()
            .is_none()
    );
    preflight_docker(
        &ImageBindingRuntime::default(),
        built.package.execution_plan(),
    )
    .expect("a build-context task does not require prebuilt_images");
}
