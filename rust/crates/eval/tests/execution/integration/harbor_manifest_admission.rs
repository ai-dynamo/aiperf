// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Import-boundary coverage for synthetic Harbor-shaped task manifests.

use std::{fs, process::Command, time::Duration};

use crate::model::wire::import::HarborImportError;
use crate::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};

fn import_manifest(
    manifest: &str,
) -> Result<crate::source::import::ImportedTask, HarborImportError> {
    import_manifest_with_files(manifest, &[])
}

fn import_manifest_with_files(
    manifest: &str,
    files: &[(&str, &str)],
) -> Result<crate::source::import::ImportedTask, HarborImportError> {
    import_fixture(
        manifest,
        "Solve the synthetic task.",
        "Solve the step.",
        files,
    )
}

fn import_instructions(
    manifest: &str,
    instruction: &str,
    step_instruction: &str,
) -> Result<crate::source::import::ImportedTask, HarborImportError> {
    import_fixture(manifest, instruction, step_instruction, &[])
}

fn import_fixture(
    manifest: &str,
    instruction: &str,
    step_instruction: &str,
    files: &[(&str, &str)],
) -> Result<crate::source::import::ImportedTask, HarborImportError> {
    let root = tempfile::tempdir().expect("task root");
    let task = root.path().join("task");
    fs::create_dir_all(task.join("environment")).expect("environment directory");
    fs::create_dir_all(task.join("tests")).expect("tests directory");
    fs::write(task.join("task.toml"), manifest).expect("write manifest");
    fs::write(task.join("instruction.md"), instruction).expect("write instruction");
    fs::write(task.join("environment/Dockerfile"), "FROM alpine:3.20\n").expect("write Dockerfile");
    fs::write(task.join("tests/test.sh"), "#!/bin/sh\nexit 0\n").expect("write test");
    if manifest.contains("[[steps]]") {
        fs::create_dir_all(task.join("steps/phase")).expect("step directory");
        fs::write(task.join("steps/phase/instruction.md"), step_instruction)
            .expect("write step instruction");
    }
    for (path, bytes) in files {
        let destination = task.join(path);
        fs::create_dir_all(destination.parent().expect("fixture file parent"))
            .expect("fixture parent directories");
        fs::write(destination, bytes).expect("fixture source bytes");
    }
    HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task.to_string_lossy().into_owned())?)
}

#[test]
fn artifact_host_targets_are_canonical_relative_views_without_changing_sources() {
    for (source, destination, expected) in [
        ("/var/log/x", None, "var/log/x"),
        ("/var/log/x", Some(""), "var/log/x"),
        ("/", None, "."),
        ("", None, "."),
        ("./out/report", Some("./host/out"), "host/out"),
        ("original", Some("/a/../b"), "a/b"),
        ("original", Some("../../"), "."),
    ] {
        let artifact = crate::model::wire::plan::ArtifactSpec::collected_for_service(
            source.to_owned(),
            destination.map(str::to_owned),
            Vec::new(),
            crate::model::wire::plan::ComposeServiceName::main(),
        );
        assert_eq!(artifact.source(), source);
        assert_eq!(artifact.destination(), destination);
        assert_eq!(artifact.host_target(), std::path::PathBuf::from(expected));
        assert!(!artifact.host_target().is_absolute());
    }
}

#[test]
fn harbor_string_and_dictionary_artifacts_both_describe_collections() {
    let string = import_manifest("artifacts = ['/work/tree']\n").unwrap();
    let dictionary = import_manifest("artifacts = [{source='/work/tree'}]\n").unwrap();
    let artifact = &string.package.execution_plan().artifacts()[0];
    assert!(!artifact.is_exact_file());
    assert_eq!(
        artifact.host_target(),
        std::path::PathBuf::from("work/tree")
    );
    assert_eq!(
        string.package.execution_plan().artifacts(),
        dictionary.package.execution_plan().artifacts()
    );
    assert_eq!(
        string.report.normalized_digest,
        dictionary.report.normalized_digest
    );
}

#[test]
fn artifact_service_presence_changes_manifest_identity_not_effective_routing() {
    let implicit = import_manifest("artifacts = [{source='/work/tree'}]\n").unwrap();
    let explicit =
        import_manifest("artifacts = [{source='/work/tree', service='main'}]\n").unwrap();
    let omitted = &implicit.package.execution_plan().artifacts()[0];
    let authored = &explicit.package.execution_plan().artifacts()[0];
    assert_eq!(omitted.service(), "main");
    assert_eq!(authored.service(), "main");
    assert_eq!(omitted.service_presence(), Some(false));
    assert_eq!(authored.service_presence(), Some(true));
    assert!(omitted.exclude().is_empty());
    assert!(authored.exclude().is_empty());
    assert_ne!(
        implicit.report.normalized_digest,
        explicit.report.normalized_digest
    );
    let unknown = authored.clone().with_service_presence(None).unwrap();
    assert_eq!(unknown.service(), "main");
    assert_eq!(unknown.service_presence(), None);
    let sidecar = crate::model::wire::plan::ArtifactSpec::collected_for_service(
        "/work/tree".into(),
        None,
        vec![],
        crate::model::wire::plan::ComposeServiceName::parse("sidecar").unwrap(),
    );
    assert!(sidecar.with_service_presence(Some(false)).is_err());
}

#[test]
fn environment_user_is_ignored_but_agent_user_keeps_its_authority() {
    for user in ["'unused'", "false", "{ anything = true }"] {
        let imported = import_manifest(&format!("[environment]\nuser = {user}\n[agent]\nuser = 'agent-user'\n[verifier.environment]\nuser = {user}\n")).unwrap();
        let plan = imported.package.execution_plan();
        assert!(plan.environment().user().is_none());
        assert_eq!(plan.steps()[0].agent().user(), Some("agent-user"));
        assert!(plan.steps()[0].verifier().environment().user().is_none());
    }
}

#[test]
fn artifact_sources_accept_root_and_verifier_paths_like_harbor() {
    for source in ["/", "/tests", "/tests/output", "/logs", "/logs/verifier"] {
        for verifier in [
            "",
            "[verifier]\nenvironment_mode = 'separate'\n[verifier.environment]\nworkdir = '/'\n",
        ] {
            let manifest = format!("artifacts = ['{source}']\n{verifier}");
            let imported = import_manifest(&manifest).expect("Harbor artifact source");
            assert_eq!(
                imported.package.execution_plan().artifacts()[0].source(),
                source
            );
        }
    }
}

#[test]
fn present_empty_instructions_match_harbor_single_and_multi_step_admission() {
    // Harbor357c5e74 requires the file,
    // not nonempty text; preserve even whitespace-only authored instructions.
    for instruction in ["", " \n\t"] {
        for steps in ["", "\n[[steps]]\nname = 'phase'\n"] {
            let manifest = format!("schema_version = '1.0'\n{steps}");
            let imported = import_instructions(&manifest, instruction, instruction)
                .expect("present instruction is admitted");
            assert_eq!(
                imported.package.execution_plan().steps()[0].instruction(),
                instruction
            );
        }
    }
}

#[test]
fn harbor_schema_labels_do_not_select_the_native_graph_extension() {
    // TaskConfig at Harbor357c5e74 accepts these labels without a graph.
    for version in ["1.0", "1.1", "1.2", "1.3", "1.4", "future"] {
        let manifest = format!("schema_version = '{version}'\n");
        let imported = import_manifest(&manifest).expect("ordinary Harbor schema label");
        assert_eq!(
            imported.package.execution_plan().steps()[0].instruction(),
            "Solve the synthetic task."
        );
    }
    for version in ["1.0", "1.4", "future"] {
        let manifest = format!(
            "schema_version = '{version}'\n[native_graph]\nprofile = 'native_graph'\nprogram = 'agent_graph.json'\nmodel_bindings = 'models.toml'\nadapter_manifest = 'adapters.toml'\n"
        );
        assert!(
            matches!(import_manifest(&manifest), Err(HarborImportError::InvalidPackage(reason)) if reason.contains("native_graph requires schema_version"))
        );
    }
}

fn fixture(name: &str) -> &'static str {
    match name {
        "swe" => include_str!("../fixtures/harbor_manifest_admission/swe-bench.task.toml"),
        "bfcl" => include_str!("../fixtures/harbor_manifest_admission/bfcl.task.toml"),
        "terminal" => {
            include_str!("../fixtures/harbor_manifest_admission/terminal-bench.task.toml")
        }
        _ => panic!("unknown fixture {name}"),
    }
}

#[test]
fn separate_verifier_image_precedence_is_level_by_level_not_image_first() {
    let root_image = "[verifier.environment]\ndocker_image = 'root:checker'\ncpus = 5";
    let step_image = "[steps.verifier.environment]\ndocker_image = 'step:checker'\ncpus = 7";
    let step_resources = "[steps.verifier.environment]\ncpus = 7";
    let compose = "services:\n  checker:\n    image: alpine:3.20\n";
    for (root, step, files, expected_root, expected_image, has_compose) in [
        (
            root_image,
            step_image,
            vec![("steps/phase/tests/Dockerfile", "FROM step-build\n")],
            Some("steps/phase/tests"),
            Some("step:checker"),
            false,
        ),
        (
            root_image,
            step_resources,
            vec![("steps/phase/tests/Dockerfile", "FROM step-build\n")],
            Some("steps/phase/tests"),
            None,
            false,
        ),
        (
            root_image,
            step_resources,
            vec![("steps/phase/tests/docker-compose.yaml", compose)],
            Some("steps/phase/tests"),
            None,
            true,
        ),
        (
            root_image,
            step_resources,
            vec![("tests/Dockerfile", "FROM root-build\n")],
            Some("tests"),
            Some("root:checker"),
            false,
        ),
        (
            "",
            step_resources,
            vec![("tests/Dockerfile", "FROM root-build\n")],
            Some("tests"),
            None,
            false,
        ),
        (
            "",
            step_resources,
            vec![("tests/docker-compose.yaml", compose)],
            Some("tests"),
            None,
            true,
        ),
        (
            "",
            step_resources,
            vec![],
            None,
            Some("agent:fixture"),
            false,
        ),
        (
            root_image,
            "[steps.verifier]\nenvironment_mode = 'shared'",
            vec![("steps/phase/tests/Dockerfile", "FROM unused\n")],
            None,
            Some("agent:fixture"),
            false,
        ),
    ] {
        let manifest = format!(
            "schema_version = '1.0'\n[environment]\ndocker_image = 'agent:fixture'\ncpus = 2\n{root}\n[[steps]]\nname = 'phase'\n{step}\n"
        );
        let imported = import_manifest_with_files(&manifest, &files).expect("selected definition");
        let plan = imported.package.execution_plan();
        let verifier = plan.steps()[0].verifier();
        assert_eq!(
            verifier.environment().image_source().reference(),
            expected_image
        );
        assert_eq!(
            verifier
                .definition()
                .map(|definition| definition.source_root()),
            expected_root,
        );
        assert_eq!(
            verifier
                .definition()
                .and_then(|definition| definition.compose())
                .is_some(),
            has_compose,
        );
        // A step's resource section does not suppress a root image definition.
        let expected_cpus = if step.contains("cpus = 7") { 7 } else { 2 };
        assert_eq!(
            verifier
                .environment()
                .resources()
                .and_then(|resources| resources.cpus()),
            Some(aiperf_core::host_probe::cpu::CpuLimit::try_from(expected_cpus as u64).unwrap()),
        );
        if let Some(definition) = verifier.definition() {
            assert!(definition.bundled_tests());
            if verifier.environment().image_source().reference().is_none() {
                assert_eq!(
                    definition.source_digest(),
                    verifier.environment().image_source().digest()
                );
            }
            assert!(verifier.environment().image_source().bundles_tests());
        } else {
            assert_eq!(
                verifier.environment().image_source(),
                plan.environment().image_source(),
            );
        }
    }
}

#[test]
fn private_verifier_compose_deadlines_follow_root_start_budget_not_resource_config() {
    for sections in [
        "[verifier]\nenvironment_mode = 'separate'\n",
        "[verifier.environment]\ncpus = 2\n",
        "[verifier.environment]\ncpus = 3\n[[steps]]\nname = 'phase'\n",
        "[verifier]\nenvironment_mode = 'separate'\n[[steps]]\nname = 'phase'\n[steps.verifier.environment]\ncpus = 2\n",
        "[verifier.environment]\ncpus = 3\n[[steps]]\nname = 'phase'\n[steps.verifier.environment]\ncpus = 2\n",
    ] {
        let manifest = format!(
            "schema_version = '1.0'\n[environment]\nbuild_timeout_sec = 41\nstartup_timeout_sec = 17\n{sections}"
        );
        let imported = import_manifest_with_files(
            &manifest,
            &[(
                "tests/docker-compose.yaml",
                "services:\n  checker:\n    image: alpine:3.20\n",
            )],
        )
        .expect("effective verifier environment with root-level image definition");
        let definition = imported
            .package
            .execution_plan()
            .verifier()
            .definition()
            .unwrap();
        assert_eq!(definition.source_root(), "tests");
        let compose = definition.compose().unwrap();
        assert_eq!(compose.build_timeout(), Duration::from_secs(41));
        // This explicit native extension tightens up/readiness, not the root
        // build budget, and never inherits from a verifier resource config.
        assert_eq!(compose.startup_timeout(), Some(Duration::from_secs(17)));
    }
}

#[test]
fn verifier_context_identity_is_independent_of_verifier_script_fallback() {
    let manifest = "schema_version = '1.0'\n[[steps]]\nname = 'phase'\n[steps.verifier]\nenvironment_mode = 'separate'\n";
    let import = |payload| {
        import_manifest_with_files(
            manifest,
            &[
                (
                    "steps/phase/tests/Dockerfile",
                    "FROM checker\nCOPY payload /checker\n",
                ),
                ("steps/phase/tests/payload", payload),
            ],
        )
        .expect("private step context with root script fallback")
    };
    let first = import("first private checker");
    let second = import("second private checker");
    let first_step = &first.package.execution_plan().steps()[0];
    let second_step = &second.package.execution_plan().steps()[0];
    assert_eq!(first_step.verifier_test_root(), "steps/phase/tests");
    let definition = first_step.verifier().definition().unwrap();
    let second_definition = second_step.verifier().definition().unwrap();
    assert_eq!(definition.source_root(), "steps/phase/tests");
    assert_ne!(
        definition.source_digest(),
        second_definition.source_digest()
    );
    assert_eq!(
        first.package.execution_plan().environment(),
        second.package.execution_plan().environment(),
    );
    assert_ne!(
        first.report.normalized_digest,
        second.report.normalized_digest
    );
    let archive = first
        .package
        .verifier_environment_archive(definition)
        .unwrap();
    let mut archive = tar::Archive::new(archive.as_slice());
    let entries = archive
        .entries()
        .unwrap()
        .map(|entry| {
            entry
                .unwrap()
                .path()
                .unwrap()
                .to_string_lossy()
                .into_owned()
        })
        .collect::<Vec<_>>();
    assert!(entries.iter().any(|path| path.ends_with("payload")));
    assert!(!entries.iter().any(|path| path.contains("environment")));
    assert!(
        first
            .package
            .verifier_environment_archive(second_definition)
            .is_err()
    );
}

#[test]
fn selected_invalid_verifier_compose_never_falls_back_to_root_image() {
    let manifest = "schema_version = '1.0'\n[verifier.environment]\ndocker_image = 'root:checker'\n[[steps]]\nname = 'phase'\n";
    assert!(
        import_manifest_with_files(
            manifest,
            &[(
                "steps/phase/tests/docker-compose.yaml",
                "services: [invalid]\n"
            )],
        )
        .is_err()
    );
}

#[test]
fn prebuilt_step_definition_binds_absent_context_and_shared_tasks_add_no_definition_material() {
    let manifest = "schema_version = '1.0'\n[[steps]]\nname = 'phase'\n[steps.verifier.environment]\ndocker_image = 'step:checker'\n";
    let imported = import_manifest(manifest).expect("bundled prebuilt verifier without step tests");
    let verifier = imported.package.execution_plan().steps()[0].verifier();
    let definition = verifier.definition().unwrap();
    assert_eq!(definition.source_root(), "steps/phase/tests");
    let archive = imported
        .package
        .verifier_environment_archive(definition)
        .unwrap();
    assert_eq!(
        tar::Archive::new(archive.as_slice())
            .entries()
            .unwrap()
            .count(),
        0,
    );
    for sections in ["", "[verifier]\nenvironment_mode = 'separate'\n"] {
        let imported = import_manifest(&format!("schema_version = '1.0'\n{sections}")).unwrap();
        let plan = imported.package.execution_plan();
        assert!(plan.verifier().definition().is_none());
        let mut identity = Vec::new();
        plan.append_identity_material(&mut identity);
        assert!(
            !identity
                .windows(b"verifier.definition".len())
                .any(|window| window == b"verifier.definition")
        );
    }
}

#[test]
fn harbor_task_agent_env_is_ignored_without_refusing_or_resolving_it() {
    // Pinned Harbor's task config has no agent.env field.
    for extension in [
        "env = 7",
        "env = ['ignored']",
        "env = { IGNORED = '${UNSET_REQUIRED}' }",
    ] {
        let imported = import_manifest(&format!(
            "schema_version = '1.0'\n[environment.env]\nBASE = 'baseline'\n[agent]\ntimeout_sec = 3\n{extension}\n[verifier]\ntimeout_sec = 3\n[verifier.env]\nVERIFY = 'verifier'\n"
        )).expect("unsupported task metadata is ignored, not refused");
        let plan = imported.package.execution_plan();
        assert!(plan.agent().env().is_empty());
        assert!(plan.environment().env().contains_key("BASE"));
        assert!(plan.verifier().phase().env().contains_key("VERIFY"));
    }
}

#[test]
fn harbor_shaped_descriptive_fields_survive_import_without_changing_execution_identity() {
    for name in ["swe", "bfcl", "terminal"] {
        let manifest = fixture(name);
        let imported = import_manifest(manifest).expect("admit supported synthetic manifest");
        let provenance = imported
            .package
            .provenance()
            .expect("typed task provenance");
        let (description, keywords) = match name {
            "swe" => (
                "Synthetic SWE-bench debugging task.",
                ["debugging", "swe-bench"],
            ),
            "bfcl" => (
                "Synthetic function-calling task.",
                ["function-calling", "bfcl"],
            ),
            _ => ("Synthetic terminal task.", ["terminal", "shell"]),
        };
        assert_eq!(provenance.description, description);
        assert_eq!(provenance.authors[0].name, "Fixture Author");
        assert_eq!(provenance.keywords, keywords);
        assert_eq!(
            provenance.version.as_deref(),
            (name == "swe").then_some("1.0.0")
        );
        assert_eq!(
            provenance.authors[0].email.as_deref(),
            (name == "swe").then_some("fixture@example.invalid")
        );
        assert_eq!(
            provenance
                .metadata
                .get("category")
                .and_then(toml::Value::as_str),
            Some(name)
        );
        assert_eq!(
            imported
                .package
                .execution_plan()
                .agent()
                .network()
                .is_public(),
            name != "terminal"
        );

        let changed = manifest.replace("Synthetic", "Illustrative");
        let other = import_manifest(&changed).expect("admit changed description");
        assert_ne!(imported.report.source_digest, other.report.source_digest);
        assert_eq!(
            imported.report.normalized_digest,
            other.report.normalized_digest
        );
        if name == "swe" {
            assert_eq!(
                provenance
                    .metadata
                    .get("tags")
                    .and_then(toml::Value::as_array)
                    .and_then(|tags| tags.first())
                    .and_then(toml::Value::as_str),
                Some("synthetic")
            );
            let metadata_changed =
                manifest.replace("difficulty = \"medium\"", "difficulty = \"hard\"");
            let other = import_manifest(&metadata_changed).expect("admit changed metadata");
            assert_ne!(imported.report.source_digest, other.report.source_digest);
            assert_eq!(
                imported.report.normalized_digest,
                other.report.normalized_digest
            );
        }
    }
}

#[test]
fn released_swe_shape_uses_source_name_and_legacy_memory_without_rewriting_bytes() {
    let manifest = r#"[metadata]
category = "debugging"

[agent]
timeout_sec = 3000

[verifier]
timeout_sec = 3000

[environment]
cpus = 1
memory = "4G"
"#;
    let imported = import_manifest(manifest).expect("admit supported SWE-shaped manifest");
    assert_eq!(imported.task.id.as_str(), "task");
    assert_eq!(imported.package.source_bytes(), manifest.as_bytes());
    let resources = imported.package.container_resources().expect("resources");
    assert_eq!(
        resources
            .cpus()
            .and_then(aiperf_core::host_probe::cpu::CpuLimit::whole_cpus),
        Some(1)
    );
    assert_eq!(resources.memory_mb(), Some(4096));
    assert!(
        imported
            .package
            .execution_plan()
            .environment()
            .network()
            .is_public()
    );
    assert_eq!(
        imported.package.execution_plan().verifier().mode(),
        crate::model::wire::verifier::VerifierMode::Shared
    );

    let explicit = manifest.replacen("[metadata]", "schema_version = \"1.0\"\n[metadata]", 1);
    let other = import_manifest(&explicit).expect("explicit standard schema remains valid");
    assert_eq!(
        imported.report.normalized_digest,
        other.report.normalized_digest
    );

    let released = format!("{manifest}storage = '10G'\nbuild_timeout_sec = 1800.0\n");
    let released = import_manifest(&released).expect("admit the pinned SWE-bench release shape");
    let advisory = released
        .package
        .provenance()
        .expect("typed task provenance")
        .advisory_environment;
    assert_eq!(advisory.storage_mb, Some(10_240));
    assert_eq!(advisory.build_timeout, Some(Duration::from_secs(1_800)));
    assert_eq!(advisory.startup_timeout, None);
    assert_eq!(
        imported.report.normalized_digest, released.report.normalized_digest,
        "unenforced requests must not change executable identity"
    );
    assert_eq!(
        imported.report.disposition,
        crate::model::core::ImportDisposition::LosslessNormalized
    );
    assert_eq!(
        released.report.disposition,
        crate::model::core::ImportDisposition::LossyNormalized,
        "unenforced requests are explicit information loss"
    );
}

#[test]
fn pinned_git_standard_tree_derives_name_from_task_directory() {
    let root = tempfile::tempdir().expect("repository root");
    let repository = root.path().join("repo");
    let task = repository.join("datasets/swebench-verified/django__django-15098");
    fs::create_dir_all(task.join("environment")).expect("environment directory");
    fs::create_dir_all(task.join("tests")).expect("tests directory");
    let manifest = "[environment]\ncpus = 1\nmemory = '4G'\n";
    fs::write(task.join("task.toml"), manifest).expect("manifest");
    fs::write(task.join("instruction.md"), "Fix the synthetic bug.").expect("instruction");
    fs::write(task.join("environment/Dockerfile"), "FROM alpine:3.20\n").expect("Dockerfile");
    fs::write(task.join("tests/test.sh"), "#!/bin/sh\nexit 0\n").expect("verifier");

    assert!(
        Command::new("git")
            .arg("init")
            .arg("--quiet")
            .arg(&repository)
            .status()
            .expect("git init")
            .success()
    );
    assert!(
        Command::new("git")
            .arg("-C")
            .arg(&repository)
            .args(["add", "datasets"])
            .status()
            .expect("git add")
            .success()
    );
    assert!(
        Command::new("git")
            .arg("-C")
            .arg(&repository)
            .args([
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=fixture@example.invalid",
                "commit",
                "--quiet",
                "-m",
                "fixture"
            ])
            .status()
            .expect("git commit")
            .success()
    );
    let revision = Command::new("git")
        .arg("-C")
        .arg(&repository)
        .args(["rev-parse", "HEAD"])
        .output()
        .expect("git revision");
    assert!(revision.status.success());
    let revision = String::from_utf8(revision.stdout).expect("revision UTF-8");
    let source = HarborSource::pinned_git(
        repository.to_string_lossy().into_owned(),
        revision.trim(),
        "datasets/swebench-verified/django__django-15098/task.toml",
    )
    .expect("pinned source");
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&source)
        .expect("pinned import");
    assert_eq!(imported.task.id.as_str(), "django__django-15098");
    assert_eq!(imported.package.source_bytes(), manifest.as_bytes());
    let resources = imported.package.container_resources().expect("resources");
    assert_eq!(
        resources
            .cpus()
            .and_then(aiperf_core::host_probe::cpu::CpuLimit::whole_cpus),
        Some(1)
    );
    assert_eq!(resources.memory_mb(), Some(4096));
}

#[test]
fn fractional_cpus_survive_root_and_verifier_normalization() {
    for value in ["0.5", "1.001", "0.0001"] {
        let imported = import_manifest(&format!("[environment]\ncpus = {value}\n")).unwrap();
        let cpu = imported
            .package
            .container_resources()
            .unwrap()
            .cpus()
            .unwrap();
        assert_eq!(cpu.to_string(), value);
    }
    let integer = import_manifest("[environment]\ncpus = 2\n").unwrap();
    let floating = import_manifest("[environment]\ncpus = 2.0\n").unwrap();
    assert_eq!(
        integer.report.normalized_digest,
        floating.report.normalized_digest
    );
    let fraction = import_manifest("[environment]\ncpus = 2.5\n").unwrap();
    assert_ne!(
        integer.report.normalized_digest,
        fraction.report.normalized_digest
    );
    let separate = import_manifest(
        "[verifier]\nenvironment_mode = 'separate'\n[verifier.environment]\ncpus = 0.5\n",
    )
    .unwrap();
    assert_eq!(
        separate
            .package
            .execution_plan()
            .verifier()
            .environment()
            .resources()
            .unwrap()
            .cpus()
            .unwrap()
            .to_string(),
        "0.5"
    );
}

#[test]
fn harbor_zero_cpu_is_unlimited_and_numeric_strings_are_normalized() {
    let baseline = import_manifest("").unwrap();
    for value in ["0", "0.0", "'0'", "'0.0'", "false"] {
        let imported = import_manifest(&format!("[environment]\ncpus = {value}\n")).unwrap();
        assert!(imported.package.container_resources().is_none());
        assert_eq!(
            imported.report.normalized_digest,
            baseline.report.normalized_digest
        );
    }
    for (value, expected) in [("'0.5'", "0.5"), ("' 1.001 '", "1.001"), ("true", "1")] {
        let imported = import_manifest(&format!("[environment]\ncpus = {value}\n")).unwrap();
        assert_eq!(
            imported
                .package
                .container_resources()
                .unwrap()
                .cpus()
                .unwrap()
                .to_string(),
            expected
        );
    }
}

#[test]
fn cpu_and_memory_author_independently() {
    // Harbor's task config defines the dimensions independently,
    // so neither dimension gates the other.
    let head = "[agent]\ntimeout_sec = 3\n[verifier]\ntimeout_sec = 3\n[environment]\n";
    for (authored, cpus, memory_mb) in [
        ("cpus = 2\n", Some(2), None),
        ("cpus = 2\nmemory = '0G'\n", Some(2), None),
        ("memory = '2G'\n", None, Some(2048)),
        ("cpus = 1\nmemory = '4G'\n", Some(1), Some(4096)),
    ] {
        let imported = import_manifest(&format!("{head}{authored}"))
            .unwrap_or_else(|error| panic!("{authored:?} must import: {error}"));
        let resources = imported
            .package
            .container_resources()
            .expect("one authored dimension still yields resources");
        assert_eq!(
            resources
                .cpus()
                .and_then(aiperf_core::host_probe::cpu::CpuLimit::whole_cpus),
            cpus,
            "{authored:?}"
        );
        assert_eq!(resources.memory_mb(), memory_mb, "{authored:?}");
    }
    // Negative CPU limits and invalid legacy memory sizes remain refused.
    for bad in ["cpus = -1\n", "cpus = 2\nmemory = 'NaNG'\n"] {
        assert!(
            import_manifest(&format!("{head}{bad}")).is_err(),
            "{bad:?} must be refused"
        );
    }
}

#[test]
fn local_dot_directory_derives_name_from_opened_root() {
    if std::env::var_os("AIPERF_EVAL_DOT_IMPORT_CHILD").is_some() {
        let source = HarborSource::local(".").expect("dot source");
        let imported = HarborImporter::new(&NativeSourceAcquirer)
            .import(&source)
            .expect("dot-directory import");
        assert_eq!(imported.task.id.as_str(), "dot-task");
        return;
    }

    let root = tempfile::tempdir().expect("task root");
    let task = root.path().join("dot-task");
    fs::create_dir_all(task.join("environment")).expect("environment directory");
    fs::create_dir_all(task.join("tests")).expect("tests directory");
    fs::write(
        task.join("task.toml"),
        "[environment]\ncpus = 1\nmemory = '4G'\n",
    )
    .expect("manifest");
    fs::write(task.join("instruction.md"), "Fix the synthetic bug.").expect("instruction");
    fs::write(task.join("environment/Dockerfile"), "FROM alpine:3.20\n").expect("Dockerfile");
    fs::write(task.join("tests/test.sh"), "#!/bin/sh\nexit 0\n").expect("verifier");
    let output = Command::new(std::env::current_exe().expect("test executable"))
        .args([
            "--exact",
            &format!(
                "{}::local_dot_directory_derives_name_from_opened_root",
                module_path!().split_once("::").unwrap().1
            ),
            "--nocapture",
        ])
        .env("AIPERF_EVAL_DOT_IMPORT_CHILD", "1")
        .current_dir(&task)
        .output()
        .expect("isolated dot import");
    assert!(
        output.status.success()
            && String::from_utf8_lossy(&output.stdout).contains("test result: ok. 1 passed;"),
        "dot-import child must execute exactly one passing test: {}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn parent_relative_local_tree_derives_name_from_resolved_directory() {
    let current = std::env::current_dir().expect("working directory");
    let root = tempfile::tempdir_in(&current).expect("relative test root");
    let task = root.path().join("parent-task");
    fs::create_dir_all(task.join("child")).expect("child directory");
    fs::create_dir_all(task.join("environment")).expect("environment directory");
    fs::create_dir_all(task.join("tests")).expect("tests directory");
    fs::write(
        task.join("task.toml"),
        "[environment]\ncpus = 1\nmemory = '4G'\n",
    )
    .expect("manifest");
    fs::write(task.join("instruction.md"), "Fix the synthetic bug.").expect("instruction");
    fs::write(task.join("environment/Dockerfile"), "FROM alpine:3.20\n").expect("Dockerfile");
    fs::write(task.join("tests/test.sh"), "#!/bin/sh\nexit 0\n").expect("verifier");
    let relative = task
        .strip_prefix(&current)
        .expect("relative task directory");
    let source = HarborSource::local(relative.join("child/..").to_string_lossy().into_owned())
        .expect("relative source");
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&source)
        .expect("parent-relative import");
    assert_eq!(imported.task.id.as_str(), "parent-task");
}

#[test]
fn harbor_memory_coercion_matches_pinned_resource_probes() {
    let base = "[agent]\ntimeout_sec = 3\n[verifier]\ntimeout_sec = 3\n[environment]\ncpus = 1\n";
    for (authored, expected) in [
        ("memory = '1.5G'", Some(1536)),
        ("memory = '1.9M'", Some(1)),
        ("memory = ' 1.5 g '", Some(1536)),
        ("memory = '1_024K'", Some(1)),
        ("memory = '1e1M'", Some(10)),
        ("memory = '1K'", None),
        ("memory = '0G'", None),
        ("memory_mb = 0", None),
        ("memory = 20", None),
        ("memory = true", None),
        ("memory_mb = '4'", Some(4)),
        ("memory_mb = '4.0'", Some(4)),
        ("memory_mb = '  +4.00 '", Some(4)),
        ("memory_mb = '1_0.0'", Some(10)),
        ("memory_mb = 4.0", Some(4)),
        ("memory_mb = true", Some(1)),
        ("memory = '1.5G'\nmemory_mb = 1536", Some(1536)),
        ("memory = 4\nmemory_mb = 8", Some(8)),
    ] {
        let imported = import_manifest(&format!("{base}{authored}\n")).expect(authored);
        assert_eq!(
            imported.package.container_resources().unwrap().memory_mb(),
            expected,
            "{authored}"
        );
    }
    for authored in [
        "memory_mb = '4e0'",
        "memory_mb = '4.'",
        "memory_mb = '.0'",
        "memory_mb = '_4'",
        "memory_mb = '4__0'",
        "memory_mb = 4.5",
        "memory = '4G'\nmemory_mb = '4096'",
    ] {
        assert!(
            import_manifest(&format!("{base}{authored}\n")).is_err(),
            "{authored}"
        );
    }
}

#[test]
fn harbor_storage_coercion_retains_signed_advisory_requests() {
    for (authored, expected) in [
        ("storage = '1.5G'", Some(1536)),
        ("storage = '1.9M'", Some(1)),
        ("storage = '1K'", Some(0)),
        ("storage_mb = 0", Some(0)),
        ("storage = '-1M'", Some(-1)),
        ("storage_mb = -1", Some(-1)),
        ("storage = 20", None),
        ("storage = true", None),
        ("storage_mb = '4.0'", Some(4)),
    ] {
        let imported = import_manifest(&format!("{}\n[environment]\n{authored}\n", fixture("swe")))
            .expect(authored);
        assert_eq!(
            imported
                .package
                .provenance()
                .unwrap()
                .advisory_environment
                .storage_mb,
            expected,
            "{authored}"
        );
    }
}

#[test]
fn malformed_legacy_memory_and_explicit_empty_task_name_are_rejected() {
    let base = "[agent]\ntimeout_sec = 3\n[verifier]\ntimeout_sec = 3\n[environment]\ncpus = 1\n";
    for memory in ["4GB", "4é", "NaNG", "infG", "18446744073709551616G"] {
        let manifest = format!("{base}memory = {memory:?}\n");
        assert!(
            matches!(import_manifest(&manifest), Err(HarborImportError::InvalidPackage(reason)) if reason.contains("environment.memory")),
            "{memory}"
        );
    }
    let nested_memory = format!(
        "{}\n[verifier.environment]\ncpus = 1\nmemory = '4GB'\n",
        fixture("swe").replace(
            "[verifier]\n",
            "[verifier]\nenvironment_mode = 'separate'\n"
        )
    );
    assert!(matches!(
        import_manifest(&nested_memory),
        Err(HarborImportError::InvalidPackage(reason)) if reason.contains("verifier.environment.memory")
    ));
    let step_memory = format!(
        "{}\n[[steps]]\nname = 'phase'\n[steps.verifier]\nenvironment_mode = 'separate'\n[steps.verifier.environment]\ncpus = 1\nmemory = '4GB'\n",
        fixture("bfcl")
    );
    assert!(matches!(
        import_manifest(&step_memory),
        Err(HarborImportError::InvalidPackage(reason)) if reason.contains("steps.verifier.environment.memory")
    ));

    let conflict = format!("{base}memory = \"4G\"\nmemory_mb = 2048\n");
    assert!(
        matches!(import_manifest(&conflict), Err(HarborImportError::InvalidPackage(reason)) if reason.contains("conflicts"))
    );
    let blank = format!("[task]\nname = \"  \"\n{base}memory = \"4G\"\n");
    assert!(
        matches!(import_manifest(&blank), Err(HarborImportError::InvalidPackage(reason)) if reason.contains("task.name"))
    );
}

#[test]
fn accelerators_are_retained_with_harbor_topology_and_execution_identity() {
    let plain = import_manifest("[environment]\n").unwrap();
    for count in [-1, 0, 2] {
        let imported = import_manifest(&format!(
            "[environment]\ngpus = {count}\ngpu_types = ['H100', 'A100']\n"
        ))
        .unwrap();
        let resources = &imported.package.execution_plan().environment().accelerators;
        assert_eq!(resources.gpus, Some(count));
        assert_eq!(
            resources.gpu_count(),
            if count > 0 { count as u64 } else { 0 }
        );
        assert_eq!(resources.gpu_types.as_ref().unwrap(), &["H100", "A100"]);
        assert_ne!(
            imported.report.normalized_digest,
            plain.report.normalized_digest
        );
    }
    assert!(import_manifest("[environment]\ngpu_types = []\n").is_ok());
    let imported =
        import_manifest("[environment.tpu]\ntype = 'trillium'\ntopology = ' 2x2x1 '\n").unwrap();
    let tpu = imported
        .package
        .execution_plan()
        .environment()
        .accelerators
        .tpu
        .as_ref()
        .unwrap();
    assert_eq!(tpu.accelerator_type, "trillium");
    assert_eq!(tpu.topology, "2x2x1");
    assert_eq!(tpu.chip_count(), Some(4));
    assert_ne!(
        imported.report.normalized_digest,
        plain.report.normalized_digest
    );
    for separator in 0x1c..=0x1f {
        let imported = import_manifest(&format!(
            "[environment.tpu]\ntype = 'v6e'\ntopology = \"\\u{separator:04X}2x2\\u{separator:04X}\"\n"
        )).unwrap();
        let tpu = imported
            .package
            .execution_plan()
            .environment()
            .accelerators
            .tpu
            .as_ref()
            .unwrap();
        assert_eq!(tpu.topology, "2x2");
        assert_eq!(tpu.chip_count(), Some(4));
    }
    for topology in ["2", "0x2", "2x0", "02x2", "2x02", "2x", "+2x2", "2x-1"] {
        assert!(
            import_manifest(&format!(
                "[environment.tpu]\ntype = 'v6e'\ntopology = '{topology}'\n"
            ))
            .is_err(),
            "{topology}"
        );
    }
}

#[test]
fn harbor_semantics_are_refused_at_import_with_typed_field_diagnostics() {
    let cases = [("os = \"windows\"", "environment.os")];
    for (line, field) in cases {
        let manifest = format!("{}\n[environment]\n{line}\n", fixture("swe"));
        let error = import_manifest(&manifest).expect_err(field);
        assert!(
            matches!(error, HarborImportError::UnsupportedManifestField { field: observed, .. } if observed == field),
            "{field}"
        );
    }
}

#[test]
fn mcp_servers_and_skills_dir_follow_harbor_root_registration() {
    // harbor-upstream `c3cc0d2` admits both fields on every environment
    // section; the trial layer registers only the root environment's values
    // with the agent.
    let plain = import_manifest(&format!("{}\n[environment]\n", fixture("swe"))).unwrap();
    let manifest = format!(
        "{}\n[environment]\nskills_dir = \"/skills\"\n\
         mcp_servers = [\n\
         {{ name = \"docs\", url = \"https://mcp.example/sse\" }},\n\
         {{ name = \"tools\", transport = \"http\", url = \"https://mcp.example/http\", \
         headers = {{ Authorization = \"Bearer ${{MCP_TOKEN}}\" }} }},\n\
         {{ name = \"local\", transport = \"stdio\", command = \"mcp-serve\", args = [\"--quiet\"] }},\n\
         ]\n",
        fixture("swe")
    );
    let imported = import_manifest(&manifest).expect("valid registrations are admitted");
    let environment = imported.package.execution_plan().environment();
    assert_eq!(environment.skills_dir(), Some("/skills"));
    let servers = environment.mcp_servers();
    assert_eq!(servers.len(), 3);
    // The transport defaults to `sse`; `http` normalizes to `streamable-http`.
    assert_eq!(servers[0].transport.as_str(), "sse");
    assert_eq!(servers[0].url.as_deref(), Some("https://mcp.example/sse"));
    assert_eq!(servers[1].transport.as_str(), "streamable-http");
    assert_eq!(
        servers[1].headers.get("Authorization").map(String::as_str),
        Some("Bearer ${MCP_TOKEN}")
    );
    assert_eq!(servers[2].command.as_deref(), Some("mcp-serve"));
    assert_eq!(servers[2].args, ["--quiet"]);
    // Registrations change the executable identity, so the unauthored
    // baseline keeps a different digest.
    assert_ne!(
        imported.package.identity_digest(),
        plain.package.identity_digest()
    );
    // A duplicate name keeps the last entry at the first-seen position
    // (`merge_mcp_servers`).
    let duplicate = import_manifest(&format!(
        "{}\n[environment]\nmcp_servers = [\n\
         {{ name = \"a\", url = \"https://first.example\" }},\n\
         {{ name = \"b\", url = \"https://other.example\" }},\n\
         {{ name = \"a\", url = \"https://second.example\" }},\n\
         ]\n",
        fixture("swe")
    ))
    .unwrap();
    let servers = duplicate
        .package
        .execution_plan()
        .environment()
        .mcp_servers();
    assert_eq!(servers.len(), 2);
    assert_eq!(servers[0].url.as_deref(), Some("https://second.example"));
    assert_eq!(servers[1].url.as_deref(), Some("https://other.example"));
    // Nested environment sections accept the same fields and the trial never
    // reads them: validated, then unused.
    let nested = format!(
        "{}\n[environment]\nskills_dir = \"/agent-skills\"\n\
         [verifier.environment]\n\
         skills_dir = \"/verifier-skills\"\n\
         mcp_servers = [{{ name = \"v\", url = \"https://verifier.example\" }}]\n",
        fixture("swe").replace(
            "[verifier]\n",
            "[verifier]\nenvironment_mode = 'separate'\n"
        )
    );
    let imported = import_manifest(&nested).expect("nested declarations are admitted");
    let plan = imported.package.execution_plan();
    assert_eq!(plan.environment().skills_dir(), Some("/agent-skills"));
    assert!(plan.verifier().environment().mcp_servers().is_empty());
    assert_eq!(plan.verifier().environment().skills_dir(), None);
}

#[test]
fn invalid_mcp_servers_fail_import_with_field_diagnostics() {
    let cases = [
        // harbor-upstream `c3cc0d2` `MCPServerConfig.validate_transport_fields`.
        (
            "mcp_servers = [{ name = \"m\" }]",
            "'url' is required for transport 'sse'",
        ),
        (
            "mcp_servers = [{ name = \"m\", transport = \"http\", url = \"\" }]",
            "'url' is required for transport 'streamable-http'",
        ),
        (
            "mcp_servers = [{ name = \"m\", transport = \"stdio\" }]",
            "'command' is required for transport 'stdio'",
        ),
        (
            "mcp_servers = [{ name = \"m\", transport = \"stdio\", command = \"x\", \
             headers = { Authorization = \"Bearer ${T}\" } }]",
            "'headers' is only supported for HTTP MCP transports",
        ),
        (
            "mcp_servers = [{ name = \"m\", transport = \"grpc\", url = \"https://x.example\" }]",
            "transport must be one of",
        ),
        // `validate_headers`: name pattern, newline values, template syntax,
        // and no literal credentials.
        (
            "mcp_servers = [{ name = \"m\", url = \"https://x.example\", \
             headers = { \"Bad Header\" = \"v\" } }]",
            "Invalid MCP HTTP header name",
        ),
        (
            "mcp_servers = [{ name = \"m\", url = \"https://x.example\", \
             headers = { Authorization = \"Bearer abc123\" } }]",
            "must reference credentials as ${VAR}",
        ),
        (
            "mcp_servers = [{ name = \"m\", url = \"https://x.example\", \
             headers = { X_Other = \"${API_KEY:-abc}\" } }]",
            "must reference credentials as ${VAR}",
        ),
        (
            "mcp_servers = [{ name = \"m\", url = \"https://x.example\", \
             headers = { X_Other = \"${\" } }]",
            "invalid environment variable template",
        ),
    ];
    for (line, reason) in cases {
        let manifest = format!("{}\n[environment]\n{line}\n", fixture("swe"));
        let error = import_manifest(&manifest).expect_err(reason);
        assert!(
            matches!(&error, HarborImportError::InvalidPackage(observed)
                if observed.contains("environment.mcp_servers[0]") && observed.contains(reason)),
            "{reason}: {error}"
        );
    }
    // Newline-bearing values need a TOML multi-line literal.
    let newline = format!(
        "{}\n[environment]\nmcp_servers = [{{ name = \"m\", url = \"https://x.example\", \
         headers = {{ X_Other = \"a\\nb\" }} }}]\n",
        fixture("swe")
    );
    let error = import_manifest(&newline).expect_err("newline");
    assert!(
        matches!(&error, HarborImportError::InvalidPackage(observed) if observed.contains("must not contain newlines")),
        "{error}"
    );
    // Nested sections validate their entries too (Harbor's EnvironmentConfig
    // validators run on nested sections at parse).
    let nested = format!(
        "{}\n[verifier.environment]\n\
         mcp_servers = [{{ name = \"m\" }}]\n",
        fixture("swe").replace(
            "[verifier]\n",
            "[verifier]\nenvironment_mode = 'separate'\n"
        )
    );
    let error = import_manifest(&nested).expect_err("nested invalid entry");
    assert!(
        matches!(&error, HarborImportError::InvalidPackage(observed)
            if observed.contains("verifier.environment.mcp_servers[0]")),
        "{error}"
    );
}

#[test]
fn authored_prebuilt_image_is_retained_verbatim_and_changes_execution_identity() {
    let source = |image: &str| {
        format!(
            "{}\n[environment]\ndocker_image = {image:?}\n",
            fixture("swe")
        )
    };
    let first = import_manifest(&source("registry.example/task:authored")).unwrap();
    let second = import_manifest(&source("registry.example/task:other")).unwrap();
    assert_eq!(
        first
            .package
            .execution_plan()
            .environment()
            .image_source()
            .reference(),
        Some("registry.example/task:authored")
    );
    assert_ne!(
        first.package.identity_digest(),
        second.package.identity_digest()
    );
}

#[test]
fn compose_main_authored_fields_are_not_reduced_to_dependency_metadata() {
    let root = tempfile::tempdir().unwrap();
    let task = root.path();
    fs::create_dir(task.join("environment")).unwrap();
    fs::create_dir(task.join("tests")).unwrap();
    fs::write(task.join("task.toml"), fixture("swe")).unwrap();
    fs::write(task.join("instruction.md"), "task").unwrap();
    fs::write(task.join("tests/test.sh"), "true\n").unwrap();
    let compose = b"services:\n  main:\n    image: registry.example/main:authored\n    command: [sleep, infinity]\n    environment:\n      VALUE: 'literal $VALUE'\n    user: '1000:1000'\n    working_dir: /authored\n    volumes: [state:/state]\n  db:\n    image: registry.example/db:authored\nvolumes:\n  state: {}\n";
    fs::write(task.join("environment/docker-compose.yaml"), compose).unwrap();
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task.to_string_lossy()).unwrap())
        .unwrap();
    let project = imported.package.execution_plan().compose().unwrap();
    assert!(
        project
            .services()
            .iter()
            .any(|service| service.as_str() == "db")
    );
    let materialized = imported.package.materialize_source().unwrap();
    assert_eq!(
        fs::read(materialized.root().join("environment/docker-compose.yaml")).unwrap(),
        compose
    );
    // Mutating the original checkout must not rewrite a pending startup payload.
    fs::write(
        task.join("environment/docker-compose.yaml"),
        "services: {}\n",
    )
    .unwrap();
    let payload = imported.package.environment_archive().unwrap();
    let mut archive = tar::Archive::new(std::io::Cursor::new(payload));
    let mut observed = false;
    for entry in archive.entries().unwrap() {
        let mut entry = entry.unwrap();
        let path = entry.path().unwrap().into_owned();
        assert!(!path.starts_with("tests"));
        if path == std::path::Path::new("docker-compose.yaml") {
            let mut bytes = Vec::new();
            std::io::Read::read_to_end(&mut entry, &mut bytes).unwrap();
            assert_eq!(bytes, compose);
            observed = true;
        }
    }
    assert!(observed);
}

#[test]
fn storage_timeouts_and_legacy_network_flag_are_admitted_without_claiming_enforcement() {
    let advisory = |lines: &str| {
        let manifest = format!("{}\n[environment]\n{lines}\n", fixture("swe"));
        import_manifest(&manifest).map(|imported| {
            let advisory = imported
                .package
                .provenance()
                .expect("typed task provenance")
                .advisory_environment;
            (imported, advisory)
        })
    };

    for lines in [
        "storage_mb = 10240",
        "storage = \"10G\"",
        "storage = \"10G\"\nstorage_mb = 10240",
    ] {
        let (_, advisory) = advisory(lines).expect(lines);
        assert_eq!(advisory.storage_mb, Some(10_240), "{lines}");
    }
    let (_, advisory_timeouts) =
        advisory("build_timeout_sec = 1800.0\nstartup_timeout_sec = 120.0").expect("timeouts");
    assert_eq!(
        advisory_timeouts.build_timeout,
        Some(Duration::from_secs(1_800))
    );
    assert_eq!(
        advisory_timeouts.startup_timeout,
        Some(Duration::from_secs(120))
    );

    let (public, _) = advisory("allow_internet = true").expect("allow_internet true");
    assert!(
        public
            .package
            .execution_plan()
            .environment()
            .network()
            .is_public()
    );
    let (isolated, _) = advisory("allow_internet = false").expect("allow_internet false");
    assert!(
        isolated
            .package
            .execution_plan()
            .environment()
            .network()
            .is_no_network()
    );

    for lines in [
        "storage = \"10G\"\nstorage_mb = 2048",
        "allow_internet = true\nnetwork = \"public\"",
        "build_timeout_sec = 0.0",
    ] {
        assert!(
            matches!(advisory(lines), Err(HarborImportError::InvalidPackage(_))),
            "{lines}"
        );
    }
}

#[test]
fn native_graph_packages_keep_refusing_requests_their_output_does_not_label() {
    let native = |environment: &str| {
        format!(
            "schema_version = \"1.1\"\n[task]\nname = \"example/native\"\n[native_graph]\nprofile = \"native_graph\"\nprogram = \"agent_graph.json\"\nmodel_bindings = \"models.toml\"\nadapter_manifest = \"adapters.toml\"\n[environment]\n{environment}\n"
        )
    };
    for (line, field) in [
        ("storage_mb = 10240", "environment.storage_mb"),
        ("storage = \"10G\"", "environment.storage"),
        ("allow_internet = true", "environment.allow_internet"),
        (
            "mcp_servers = [{ name = \"m\", transport = \"stdio\", command = \"true\" }]",
            "environment.mcp_servers",
        ),
        ("skills_dir = \"/skills\"", "environment.skills_dir"),
        ("gpus = 1", "environment.gpus"),
        ("gpu_types = ['H100']", "environment.gpu_types"),
        (
            "tpu = { type = 'v6e', topology = '2x2' }",
            "environment.tpu",
        ),
        (
            "build_timeout_sec = 1800.0",
            "environment.build_timeout_sec",
        ),
        (
            "startup_timeout_sec = 120.0",
            "environment.startup_timeout_sec",
        ),
    ] {
        assert!(
            matches!(import_manifest(&native(line)), Err(HarborImportError::UnsupportedManifestField { field: observed, .. }) if observed == field),
            "{field}"
        );
    }
    for (line, field) in [
        ("gpus = 1", "gpus"),
        ("gpu_types = ['H100']", "gpu_types"),
        ("tpu = { type = 'v6e', topology = '2x2' }", "tpu"),
    ] {
        let nested = native(&format!("[verifier.environment]\n{line}"));
        assert!(matches!(import_manifest(&nested),
            Err(HarborImportError::UnsupportedManifestField { field: observed, .. })
            if observed == format!("verifier.environment.{field}")));
    }
    for inert in ["gpus = 0", "gpus = -1", "gpu_types = []"] {
        assert!(!matches!(
            import_manifest(&native(inert)),
            Err(HarborImportError::UnsupportedManifestField { .. })
        ));
    }
    let control = import_manifest(&native("cpus = 1\nmemory_mb = 512"))
        .expect_err("the control package has no graph files");
    assert!(
        !matches!(control, HarborImportError::UnsupportedManifestField { .. })
            && control.to_string().contains("adapters.toml"),
        "an unrelated native_graph manifest must pass the new refusal and fail only on its missing adapter manifest: {control}"
    );
}

#[test]
fn harbor_solution_and_nested_environment_semantics_cannot_be_ignored() {
    let solution = format!("{}\n[solution]\ntimeout_sec = 60.0\n", fixture("bfcl"));
    assert!(
        matches!(import_manifest(&solution), Err(HarborImportError::UnsupportedManifestField { field, .. }) if field == "solution")
    );

    let nested = format!(
        "{}\n[verifier.environment]\ngpus = 1\n",
        fixture("terminal").replace("[verifier]", "[verifier]\nenvironment_mode = 'separate'")
    );
    assert!(
        import_manifest(&nested)
            .unwrap()
            .package
            .execution_plan()
            .verifier()
            .environment()
            .accelerators
            .gpu_count()
            == 1
    );

    let step = format!(
        "{}\n[[steps]]\nname = \"phase\"\n[steps.verifier]\nenvironment_mode = 'separate'\n[steps.verifier.environment]\ngpus = 1\n",
        fixture("bfcl")
    );
    assert!(
        import_manifest(&step)
            .unwrap()
            .package
            .execution_plan()
            .steps()[0]
            .verifier()
            .environment()
            .accelerators
            .gpu_count()
            == 1
    );

    // Pinned Harbor `StepConfig` semantics are admitted: a float `min_reward`
    // gates the scalar reward key and a step healthcheck normalizes like the
    // environment check (`_prepare_step`).
    let gated = format!(
        "{}\n[[steps]]\nname = \"phase\"\nmin_reward = 0.5\n[steps.healthcheck]\ncommand = \"true\"\n",
        fixture("bfcl")
    );
    let plan = import_manifest(&gated).unwrap();
    let step = &plan.package.execution_plan().steps()[0];
    assert_eq!(
        step.min_reward(),
        Some(&crate::model::wire::plan::StepMinReward::Reward(0.5))
    );
    assert_eq!(
        step.healthcheck().unwrap().command(),
        ["/bin/bash", "-c", "true"]
    );
    assert!(!step.has_workdir_overlay());

    let keyed = format!(
        "{}\n[[steps]]\nname = \"phase\"\n[steps.min_reward]\nreward = 0.5\ncost = 1\n",
        fixture("bfcl")
    );
    let plan = import_manifest(&keyed).unwrap();
    let Some(crate::model::wire::plan::StepMinReward::Metrics(thresholds)) =
        plan.package.execution_plan().steps()[0].min_reward()
    else {
        panic!("table min_reward gates each declared key");
    };
    assert_eq!(thresholds["reward"], 0.5);
    assert_eq!(thresholds["cost"], 1.0);

    for value in [
        "min_reward = \"high\"",
        "min_reward = nan",
        "min_reward = inf",
        "min_reward = -inf",
        "[steps.min_reward]\nreward = \"high\"",
        "[steps.min_reward]\nreward = nan",
        "[steps.min_reward]\nreward = inf",
        "[steps.min_reward]\nreward = -inf",
        "min_reward = { '' = 0.5 }",
        "min_reward = { ' ' = 0.5 }",
    ] {
        let step = format!(
            "{}\n[[steps]]\nname = \"phase\"\n{value}\n",
            fixture("bfcl")
        );
        assert!(
            matches!(
                import_manifest(&step),
                Err(HarborImportError::InvalidPackage(_))
            ),
            "{value} must refuse"
        );
    }
}

#[test]
fn authored_empty_min_reward_map_imports_as_an_explicit_noop_gate() {
    use std::collections::BTreeMap;

    use crate::model::wire::plan::StepMinReward;

    for declaration in ["min_reward = {}", "[steps.min_reward]"] {
        let manifest = format!(
            "multi_step_reward_strategy = 'mean'\n{}\n[[steps]]\nname = 'phase'\n{declaration}\n[[steps]]\nname = 'after'\n",
            fixture("bfcl"),
        );
        let imported = import_manifest_with_files(
            &manifest,
            &[(
                "steps/after/instruction.md",
                "Continue after the empty gate.",
            )],
        )
        .expect("an authored empty metric gate is valid Harbor input");
        let steps = imported.package.execution_plan().steps();
        assert_eq!(steps.len(), 2);
        assert_eq!(steps[0].name(), "phase");
        assert_eq!(steps[1].name(), "after");
        let gate = steps[0]
            .min_reward()
            .expect("explicit empty gate is retained");
        assert_eq!(gate, &StepMinReward::Metrics(BTreeMap::new()));
        assert!(
            steps[1].min_reward().is_none(),
            "omission is not an empty map"
        );
        let empty = BTreeMap::new();
        let below_scalar_threshold = BTreeMap::from([("reward".to_owned(), -42.0)]);
        let unrelated = BTreeMap::from([("other".to_owned(), 1.0)]);
        for rewards in [
            None,
            Some(&empty),
            Some(&below_scalar_threshold),
            Some(&unrelated),
        ] {
            assert_eq!(
                gate.failure(rewards),
                None,
                "{declaration}: an empty gate has no failing threshold"
            );
        }
    }
}

#[test]
fn authored_nonempty_min_reward_gates_still_stop_on_missing_or_low_metrics() {
    use std::collections::BTreeMap;

    for declaration in ["min_reward = 0.5", "min_reward = { reward = 0.5 }"] {
        let manifest = format!(
            "{}\n[[steps]]\nname = 'phase'\n{declaration}\n",
            fixture("bfcl")
        );
        let imported = import_manifest(&manifest).unwrap();
        let gate = imported.package.execution_plan().steps()[0]
            .min_reward()
            .unwrap();
        assert!(gate.failure(None).is_some());
        assert!(gate.failure(Some(&BTreeMap::new())).is_some());
        assert!(
            gate.failure(Some(&BTreeMap::from([("reward".to_owned(), 0.25)])))
                .is_some()
        );
        assert!(
            gate.failure(Some(&BTreeMap::from([("other".to_owned(), 1.0)])))
                .is_some()
        );
        assert_eq!(
            gate.failure(Some(&BTreeMap::from([("reward".to_owned(), 0.5)]))),
            None
        );
    }
}

#[test]
fn separate_verifier_storage_is_admitted_independently_of_root_image_fallback() {
    for (line, expected) in [
        ("storage_mb = -1", -1),
        ("storage_mb = 0", 0),
        ("storage_mb = 10240", 10240),
        ("storage = '10G'", 10240),
    ] {
        let manifest = format!("{}\n[verifier.environment]\n{line}\n", fixture("terminal"));
        let imported = import_manifest(&manifest).unwrap();
        let verifier = imported.package.execution_plan().verifier();
        assert_eq!(verifier.storage_mb(), Some(expected));
        assert!(
            verifier.definition().is_none(),
            "no image definition was invented"
        );
    }
    let manifest = format!(
        "{}\n[verifier.environment]\nstorage_mb = 64\n[[steps]]\nname = 'phase'\n[steps.verifier.environment]\nstorage_mb = 0\n",
        fixture("bfcl"),
    );
    let imported = import_manifest(&manifest).unwrap();
    let plan = imported.package.execution_plan();
    // The plan-level verifier is the effective first step, not the unbound
    // root config (normalize.rs projects first_step.verifier into the plan).
    assert_eq!(plan.verifier().storage_mb(), Some(0));
    assert_eq!(plan.steps()[0].verifier().storage_mb(), Some(0));
    let inherited =
        import_manifest(&manifest.replace("[steps.verifier.environment]\nstorage_mb = 0\n", ""))
            .unwrap();
    assert_eq!(
        inherited.package.execution_plan().verifier().storage_mb(),
        Some(64)
    );
    assert!(plan.steps()[0].verifier().definition().is_none());

    let imported = import_manifest_with_files(
        &manifest,
        &[
            (
                "tests/docker-compose.yaml",
                "services:\n  root-checker:\n    image: root\n",
            ),
            (
                "steps/phase/tests/docker-compose.yaml",
                "services:\n  step-checker:\n    image: step\n",
            ),
            ("steps/phase/tests/nested/data", "selected-subtree"),
        ],
    )
    .unwrap();
    let step = imported.package.execution_plan().steps()[0].verifier();
    assert_eq!(step.storage_mb(), Some(0));
    assert_eq!(
        step.definition().unwrap().source_root(),
        "steps/phase/tests"
    );
    assert!(step.environment().image_source().bundles_tests());
    assert!(step.definition().unwrap().compose().is_some());
}

#[test]
fn explicit_step_verifier_network_mode_overrides_public_root_and_rejects_conflicts() {
    let step = format!(
        "{}\n[[steps]]\nname = \"phase\"\n[steps.verifier]\nnetwork_mode = \"no-network\"\n",
        fixture("bfcl")
    );
    let baseline = import_manifest(fixture("bfcl")).expect("admit root network policy");
    assert!(
        baseline
            .package
            .execution_plan()
            .verifier()
            .phase()
            .network()
            .is_public()
    );
    let imported = import_manifest(&step).expect("admit step network policy");
    assert!(
        imported.package.execution_plan().steps()[0]
            .verifier()
            .phase()
            .network()
            .is_no_network()
    );

    let conflicting = step.replace(
        "network_mode = \"no-network\"",
        "network = \"public\"\nnetwork_mode = \"no-network\"",
    );
    assert!(
        matches!(import_manifest(&conflicting), Err(HarborImportError::InvalidPackage(reason)) if reason.contains("network and network_mode"))
    );
}

#[test]
fn harbor_ignored_manifest_fields_do_not_block_admission() {
    // TaskConfig at Harbor357c5e74 ignores extras in these authored sections.
    for manifest in [
        "unrecognized = 1\n",
        "[environment]\nunrecognized = 1\n",
        "[agent]\nunrecognized = 1\n",
        "[verifier]\nunrecognized = 1\n",
        "[task]\nname = 'example/task'\nunrecognized = 1\n",
        "[solution]\nunrecognized = 1\n",
        "[[artifacts]]\nsource = '/work/answer'\nunrecognized = 1\n",
        "[[verifier.collect]]\ncommand = 'true'\nunrecognized = 1\n",
        "[[steps]]\nname = 'phase'\nunrecognized = 1\n",
        "[environment.healthcheck]\ncommand = 'true'\nunrecognized = 1\n",
    ] {
        let imported = import_manifest(manifest).expect("Harbor ignores this field");
        assert_eq!(
            imported.package.execution_plan().steps()[0].instruction(),
            if manifest.contains("[[steps]]") {
                "Solve the step."
            } else {
                "Solve the synthetic task."
            }
        );
    }
    for manifest in [
        "[environment]\ncpus = 'invalid'\n",
        "[agent]\ntimeout_sec = 'invalid'\n",
        "[verifier]\ntimeout_sec = 'invalid'\n",
    ] {
        assert!(matches!(
            import_manifest(manifest),
            Err(HarborImportError::InvalidPackage(_))
        ));
    }
}

#[test]
fn harbor_shell_commands_preserve_the_authored_script_as_one_argument() {
    let script = "printf '%s' 'a b' | grep 'a b' && test -d /work";
    let manifest = format!(
        "[environment.healthcheck]\ncommand = {script:?}\n[[verifier.collect]]\ncommand = {script:?}\n"
    );
    let imported = import_manifest(&manifest).expect("Harbor shell command strings");
    let plan = imported.package.execution_plan();
    assert_eq!(
        plan.environment().healthcheck().unwrap().command(),
        ["/bin/bash", "-c", script]
    );
    assert_eq!(
        plan.steps()[0].collect_hooks()[0].command(),
        ["bash", "-c", script]
    );

    let argv = import_manifest(
        "[environment.healthcheck]\ncommand = ['true']\n[[verifier.collect]]\ncommand = ['true']\n",
    )
    .expect("existing explicit argv remains an authored option");
    let plan = argv.package.execution_plan();
    assert_eq!(
        plan.environment().healthcheck().unwrap().command(),
        ["true"]
    );
    assert_eq!(plan.steps()[0].collect_hooks()[0].command(), ["true"]);
}

#[test]
fn ambiguous_network_policy_remains_strict() {
    let conflicting = fixture("terminal").replace(
        "network_mode = \"no-network\"",
        "network = \"public\"\nnetwork_mode = \"no-network\"",
    );
    assert!(
        matches!(import_manifest(&conflicting), Err(HarborImportError::InvalidPackage(reason)) if reason.contains("network and network_mode"))
    );
}

#[test]
fn root_prebuilt_image_admits_no_environment_and_wins_over_dockerfile() {
    use crate::model::wire::image::ImageSourceKind;
    let root = tempfile::tempdir().unwrap();
    fs::create_dir(root.path().join("tests")).unwrap();
    fs::write(root.path().join("tests/test.sh"), "exit 0\n").unwrap();
    fs::write(root.path().join("instruction.md"), "Solve it.").unwrap();
    let import = |reference: &str| {
        fs::write(
            root.path().join("task.toml"),
            format!("[environment]\ndocker_image = {reference:?}\n"),
        )
        .unwrap();
        HarborImporter::new(&NativeSourceAcquirer)
            .import(&HarborSource::local(root.path().to_string_lossy()).unwrap())
            .unwrap()
    };
    let image_only = import("registry.example/task:one");
    let image = &image_only
        .package
        .execution_plan()
        .environment()
        .image_source;
    assert_eq!(image.kind(), ImageSourceKind::Prebuilt);
    assert_eq!(image.reference(), Some("registry.example/task:one"));
    assert_eq!(image.context_path(), None);
    assert!(!root.path().join("environment").exists());
    fs::create_dir(root.path().join("environment")).unwrap();
    fs::write(
        root.path().join("environment/Dockerfile"),
        "not a valid Dockerfile",
    )
    .unwrap();
    let both = import("registry.example/task:one");
    assert_eq!(
        both.package
            .execution_plan()
            .environment()
            .image_source
            .kind(),
        ImageSourceKind::Prebuilt
    );
    let changed = import("registry.example/task:two");
    assert_ne!(
        both.report.normalized_digest,
        changed.report.normalized_digest
    );
}

#[test]
fn separate_verifier_image_resources_and_workdir_are_resolved_independently() {
    use crate::model::wire::image::ImageSourceKind;
    let imported = import_manifest("[environment]\ndocker_image = 'agent:one'\ncpus = 8\nworkdir = '/agent'\n[verifier]\nuser = 1000\n[verifier.environment]\ndocker_image = 'grader:one'\ncpus = 0.5\nmemory_mb = 768\nworkdir = '/grader'\n").unwrap();
    let plan = imported.package.execution_plan();
    let verifier = plan.verifier();
    assert_eq!(
        verifier.mode(),
        crate::model::wire::verifier::VerifierMode::Separate
    );
    assert_eq!(
        verifier.environment().image_source.kind(),
        ImageSourceKind::Prebuilt
    );
    assert_eq!(
        verifier.environment().image_source.reference(),
        Some("grader:one")
    );
    assert!(verifier.environment().image_source.bundles_tests());
    assert_eq!(verifier.environment().workdir(), Some("/grader"));
    assert_eq!(
        verifier
            .environment()
            .resources
            .unwrap()
            .cpus()
            .unwrap()
            .as_f64(),
        0.5
    );
    assert_eq!(verifier.phase().user(), Some("1000"));
}

#[test]
fn explicit_shared_verifier_rejects_environment_in_root_and_step() {
    // Harbor357c5e74 rejects the conflict.
    for section in ["verifier", "steps.verifier"] {
        let steps = if section.starts_with("steps.") {
            "[[steps]]\nname = 'phase'\n"
        } else {
            ""
        };
        let conflict = format!(
            "{steps}[{section}]\nenvironment_mode = 'shared'\n[{section}.environment]\nworkdir = '/grader'\n"
        );
        assert!(matches!(
            import_manifest(&conflict),
            Err(HarborImportError::InvalidPackage(reason))
                if reason.contains("shared") && reason.contains("conflicts")
        ));
        for mode in ["", "environment_mode = 'separate'\n"] {
            let valid =
                format!("{steps}[{section}]\n{mode}[{section}.environment]\nworkdir = '/grader'\n");
            let imported = import_manifest(&valid).expect("independent verifier environment");
            let plan = imported.package.execution_plan();
            let verifier = if section.starts_with("steps.") {
                plan.steps()[0].verifier()
            } else {
                plan.verifier()
            };
            assert_eq!(
                verifier.mode(),
                crate::model::wire::verifier::VerifierMode::Separate
            );
            assert_eq!(verifier.environment().workdir(), Some("/grader"));
        }
    }
}

#[test]
fn independent_phase_timeouts_and_numeric_users_match_harbor() {
    for (section, seconds) in [("agent", 13), ("verifier", 17)] {
        let imported = import_manifest(&format!(
            "[{section}]\ntimeout_sec = {seconds}\nuser = 1000\n"
        ))
        .unwrap();
        let plan = imported.package.execution_plan();
        let phase = if section == "agent" {
            plan.agent()
        } else {
            plan.verifier().phase()
        };
        assert_eq!(phase.timeout(), Some(Duration::from_secs(seconds)));
        assert_eq!(phase.user(), Some("1000"));
    }
}

#[test]
fn step_timeout_numeric_coercions_preserve_precision_and_defaults() {
    for (value, expected) in [
        ("2", Duration::from_secs(2)),
        ("2.0", Duration::from_secs(2)),
        ("'2'", Duration::from_secs(2)),
        ("true", Duration::from_secs(1)),
        ("0.5", Duration::from_millis(500)),
        ("'0.5'", Duration::from_millis(500)),
        ("1e-9", Duration::from_nanos(1)),
    ] {
        let imported = import_manifest_with_files(
            &format!(
                "schema_version = '1.0'\n[[steps]]\nname = 'phase'\n[steps.agent]\ntimeout_sec = {value}\n[steps.verifier]\ntimeout_sec = {value}\n[[steps]]\nname = 'after'\n"
            ),
            &[("steps/after/instruction.md", "Continue the task.")],
        )
        .unwrap();
        let steps = imported.package.execution_plan().steps();
        assert_eq!(steps[0].agent().timeout(), Some(expected), "{value}");
        assert_eq!(
            steps[0].verifier().phase().timeout(),
            Some(expected),
            "{value}"
        );
        assert_eq!(steps[1].agent().timeout(), None);
        assert_eq!(
            steps[1].verifier().phase().timeout(),
            Some(Duration::from_secs(600))
        );
    }
}

#[test]
fn step_timeout_overrides_inherit_fractional_root_allowances() {
    let imported = import_manifest_with_files(
        "schema_version = '1.0'\n[agent]\ntimeout_sec = 7.25\n[verifier]\ntimeout_sec = 9.75\n[[steps]]\nname = 'phase'\n[steps.agent]\ntimeout_sec = 0.5\n[steps.verifier]\ntimeout_sec = 0.125\n[[steps]]\nname = 'after'\n",
        &[("steps/after/instruction.md", "Continue the task.")],
    )
    .unwrap();
    let steps = imported.package.execution_plan().steps();
    assert_eq!(steps[0].agent().timeout(), Some(Duration::from_millis(500)));
    assert_eq!(
        steps[0].verifier().phase().timeout(),
        Some(Duration::from_millis(125))
    );
    assert_eq!(
        steps[1].agent().timeout(),
        Some(Duration::from_millis(7250))
    );
    assert_eq!(
        steps[1].verifier().phase().timeout(),
        Some(Duration::from_millis(9750))
    );
}

#[test]
fn step_timeout_invalid_durations_remain_rejected() {
    for section in ["agent", "verifier"] {
        for value in [
            "0", "0.0", "'0'", "false", "-0.5", "nan", "inf", "'NaN'", "'inf'", "1e300", "1e-12",
        ] {
            let manifest = format!(
                "schema_version = '1.0'\n[agent]\ntimeout_sec = 5\n[verifier]\ntimeout_sec = 5\n[[steps]]\nname = 'phase'\n[steps.{section}]\ntimeout_sec = {value}\n"
            );
            assert!(import_manifest(&manifest).is_err(), "{section}: {value}");
        }
    }
}

#[test]
fn bundled_verifier_image_needs_no_host_tests_or_environment_directory() {
    let root = tempfile::tempdir().unwrap();
    fs::write(root.path().join("task.toml"), "[environment]\ndocker_image = 'agent:one'\n[verifier.environment]\ndocker_image = 'grader:one'\n").unwrap();
    fs::write(root.path().join("instruction.md"), "solve").unwrap();
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(root.path().to_string_lossy()).unwrap())
        .unwrap();
    assert!(
        imported
            .package
            .execution_plan()
            .verifier()
            .environment()
            .image_source
            .bundles_tests()
    );
    assert!(!root.path().join("environment").exists());
    assert!(!root.path().join("tests").exists());
}

#[test]
fn verifier_default_is_explicit_six_hundred_seconds_in_normalized_identity() {
    let default = import_manifest("").unwrap();
    let explicit = import_manifest("[verifier]\ntimeout_sec = 600\n").unwrap();
    let longer = import_manifest("[verifier]\ntimeout_sec = 601\n").unwrap();
    assert_eq!(
        default
            .package
            .execution_plan()
            .verifier()
            .phase()
            .timeout(),
        Some(Duration::from_secs(600))
    );
    assert_eq!(
        default.report.normalized_digest,
        explicit.report.normalized_digest
    );
    assert_ne!(
        default.report.normalized_digest,
        longer.report.normalized_digest
    );
    assert_eq!(default.package.execution_plan().agent().timeout(), None);
}

#[test]
fn positive_numeric_timeout_and_user_coercions_match_pinned_pydantic() {
    for (value, expected) in [
        ("1000", "1000"),
        ("1000.0", "1000"),
        ("true", "1"),
        ("false", "0"),
        ("'1000'", "1000"),
    ] {
        for section in ["agent", "verifier"] {
            let imported = import_manifest(&format!("[{section}]\nuser = {value}\n")).unwrap();
            let phase = if section == "agent" {
                imported.package.execution_plan().agent()
            } else {
                imported.package.execution_plan().verifier().phase()
            };
            assert_eq!(phase.user(), Some(expected));
        }
    }
    for value in ["1", "1.0", "true", "'1'"] {
        for section in ["agent", "verifier"] {
            let imported =
                import_manifest(&format!("[{section}]\ntimeout_sec = {value}\n")).unwrap();
            let phase = if section == "agent" {
                imported.package.execution_plan().agent()
            } else {
                imported.package.execution_plan().verifier().phase()
            };
            assert_eq!(phase.timeout(), Some(Duration::from_secs(1)));
        }
    }
    assert!(import_manifest("[verifier]\nuser = 1000.5\n").is_err());
}

#[test]
fn artifact_main_sources_and_tar_patterns_preserve_authored_syntax() {
    for source in ["out/report", "./out", "", "/work/data/"] {
        let text = format!(
            "artifacts = [{{source='{source}', destination='', exclude=['./cache', '.', '/literal', '', '../literal', '*.tmp']}}]\n"
        );
        let imported = import_manifest(&text).unwrap();
        let artifact = &imported.package.execution_plan().artifacts()[0];
        assert_eq!(artifact.source(), source);
        assert_eq!(artifact.destination(), None);
        assert_eq!(
            artifact.exclude(),
            ["./cache", ".", "/literal", "", "../literal", "*.tmp"]
        );
    }
    let imported =
        import_manifest("artifacts = [{source='./out', destination='./host/out'}]\n").unwrap();
    assert_eq!(
        imported.package.execution_plan().artifacts()[0].destination(),
        Some("./host/out")
    );
    for text in [
        "artifacts = [{source='../escape'}]\n",
        "artifacts = [{source='out', destination='../escape'}]\n",
        "artifacts = [{source='out', destination='manifest.json'}]\n",
    ] {
        assert!(import_manifest(text).is_err(), "{text}");
    }
}

#[test]
fn harbor_artifact_overlap_is_admitted_in_authored_order_without_basename_translation() {
    // Harbor357c5e74 warns on overlap; the artifact handler keeps the first
    // host-path claimant, while the same source may be collected again rather
    // than rejected.
    for declaration in [
        "artifacts = ['/work/data', '/work/data']\n",
        "artifacts = ['/work/data', '/work/data/child']\n",
        "artifacts = ['/work/a/result', '/work/b/result']\n",
        "artifacts = [{source='/work/first', destination='shared'}, {source='/work/second', destination='shared/child'}]\n",
        "artifacts = [{source='/work/first', destination='work/second'}, {source='/work/second'}]\n",
    ] {
        let imported = import_manifest(declaration).unwrap();
        let artifacts = imported.package.execution_plan().artifacts();
        assert_eq!(artifacts.len(), 2, "{declaration}");
        if declaration.contains("/work/a/result") {
            assert_eq!(artifacts[0].source(), "/work/a/result");
            assert_eq!(artifacts[1].source(), "/work/b/result");
        }
        if declaration.contains("/work/first") {
            assert_eq!(artifacts[0].source(), "/work/first");
            assert_eq!(artifacts[1].source(), "/work/second");
        }
        if declaration.contains("'/work/data', '/work/data'") {
            assert_eq!(artifacts[0].source(), artifacts[1].source());
        }
    }
    let forward = import_manifest("artifacts = [{source='/work/first', destination='shared'}, {source='/work/second', destination='shared'}]\n").unwrap();
    let reversed = import_manifest("artifacts = [{source='/work/second', destination='shared'}, {source='/work/first', destination='shared'}]\n").unwrap();
    assert_ne!(
        forward.report.normalized_digest, reversed.report.normalized_digest,
        "first-claim ordering remains identity-bound"
    );
}

#[test]
fn harbor_legacy_network_migration_applies_to_all_environment_scopes() {
    for (settings, public) in [
        ("allow_internet = false", false),
        ("allow_internet = true", true),
        ("allow_internet = false\nnetwork_mode = 'public'", true),
        ("allow_internet = true\nnetwork_mode = 'no-network'", false),
        ("allow_internet = false\nallowed_hosts = []", true),
    ] {
        for scope in [
            "environment",
            "verifier.environment",
            "steps.verifier.environment",
        ] {
            let steps = if scope.starts_with("steps.") {
                "[[steps]]\nname = 'phase'\n"
            } else {
                ""
            };
            let manifest = format!("schema_version = '1.0'\n{steps}[{scope}]\n{settings}\n");
            let imported = import_manifest(&manifest).unwrap();
            let plan = imported.package.execution_plan();
            let baseline = if scope == "environment" {
                plan.environment()
            } else {
                plan.steps()[0].verifier().environment()
            };
            assert_eq!(
                baseline.network().is_public(),
                public,
                "{scope}: {settings}"
            );
            assert_eq!(
                baseline.network().is_no_network(),
                !public,
                "{scope}: {settings}"
            );
            if scope != "environment" {
                assert_eq!(
                    plan.steps()[0].verifier().phase().network(),
                    baseline.network(),
                    "{scope}: {settings}"
                );
            }
        }
    }
}
