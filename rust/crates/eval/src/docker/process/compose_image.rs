// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Build-only Compose image preparation, with model loading outside host authority.

use super::*;
use crate::docker::MAX_DOCKER_COMMAND_OUTPUT_BYTES;
use crate::execution::contracts::execution::DockerComposeImageRequest;
use crate::model::wire::task::topology::{ComposeMainSource, render_compose_source_documents};
use serde_json::Value;
use std::fs::File;

const HELPER_SOURCE: &str = "/__aiperf_compose/source";
const HELPER_DOCUMENTS: &str = "/__aiperf_compose/documents";
const HELPER_CACHE: &str = "/tmp/aiperf-compose-cache";
// docker-library/docker d576eb69d7: Docker 29.8.2, Compose 5.5.1
// (Compose source 5f94fb0aa42a2cd1248c6e6c7fafb87546b9c8de), including
// CA roots, Git and OpenSSH for actual admitted public remote include loaders.
// Registry-observed index and linux child manifests, never inferred from a tag.
const HELPER_IMAGE: &str =
    "docker:29.8.2-cli@sha256:35cfcf893c20f2931f4909151b5407aaaeab711277de7ce8b8f521f095d54c32";
const HELPER_AMD64_MANIFEST: &str =
    "sha256:d329fa64f42e03248f9a6cb2e21b6d4aa4d76f5a80aa2ad7946d81fbf1860602";
const HELPER_ARM64_MANIFEST: &str =
    "sha256:ee4829f05142f283e277908a1cee1023e88163b596120566eb7c98f28fecb93d";

fn refused() -> EvalExecutionError {
    EvalExecutionError::UnsupportedEnforcement("Compose image preparation authority")
}

/// Maps one `docker compose build` outcome; `diagnostic` is the invocation's
/// bounded stderr tail (the builder's failure summary ends the stream).
///
/// A non-zero exit is the task's own build failing, so it takes the
/// plain-Dockerfile build path's failure handling
/// (`DockerCliRuntime::build_image_id_process`): a registry rate limit keeps
/// its typed retry hint, and any other failure carries the bounded redacted
/// stderr through `docker_build_failure_detail` into
/// `classify_docker_build_failure`, which records it as the trial's
/// task-private diagnostic under an `EnvironmentBuildFailed` cause.
/// `refused()` would instead claim the provider cannot enforce Compose
/// preparation at all, which reads as "aiperf does not support this task".
fn compose_build_exit(is_success: bool, diagnostic: &[u8]) -> Result<(), EvalExecutionError> {
    if is_success {
        return Ok(());
    }
    if let Some(error) = super::daemon_storage::registry_rate_limit(diagnostic) {
        return Err(error);
    }
    let detail = super::cli_runtime::docker_build_failure_detail(diagnostic);
    Err(super::classify_docker_build_failure(
        EvalExecutionError::ProcessFailure(detail),
    ))
}

/// Maps one `docker compose pull` outcome. A failed pull is not a build, so it
/// is never an environment-build failure; like the plain-Docker pull path
/// (`DockerCliRuntime::pull_image_bounded`), a registry rate limit keeps its
/// typed retry hint and any other failure is a content-free pull refusal.
fn compose_pull_exit(is_success: bool, diagnostic: &[u8]) -> Result<(), EvalExecutionError> {
    if is_success {
        return Ok(());
    }
    if let Some(error) = super::daemon_storage::registry_rate_limit(diagnostic) {
        return Err(error);
    }
    Err(EvalExecutionError::UnsupportedEnforcement(
        "Compose image pull failed",
    ))
}

/// One Compose invocation's exit status and bounded stderr tail.
type ComposeOutcome = (std::process::ExitStatus, Vec<u8>);

struct PreparationBudget<'a> {
    runtime: &'a DockerCliRuntime,
    deadline: Duration,
    started: i64,
}
impl<'a> PreparationBudget<'a> {
    fn new(runtime: &'a DockerCliRuntime, deadline: Duration) -> Self {
        Self {
            runtime,
            deadline,
            started: runtime.clock.now_ns(),
        }
    }
    fn remaining(&self) -> Result<Duration, EvalExecutionError> {
        if self
            .runtime
            .cancellation
            .as_ref()
            .is_some_and(RunCancellation::is_cancelled)
        {
            return Err(EvalExecutionError::Cancelled);
        }
        let elapsed = Duration::from_nanos(
            u64::try_from(self.runtime.clock.now_ns().saturating_sub(self.started)).unwrap_or(0),
        );
        let remaining = self.deadline.saturating_sub(elapsed);
        if remaining.is_zero() {
            Err(EvalExecutionError::Timeout {
                phase: EvalExecutionPhase::CollectionHook,
                timeout: self.deadline,
            })
        } else {
            Ok(remaining)
        }
    }
    fn output(
        &self,
        arguments: &[String],
        output: &mut impl Write,
    ) -> Result<(), EvalExecutionError> {
        let mut command = Command::new("docker");
        command.args(arguments).stdin(Stdio::null());
        let (status, _) = docker_output_command_bounded(
            self.runtime.clock.clone(),
            command,
            "Compose image preparation",
            EvalExecutionPhase::CollectionHook,
            self.remaining()?,
            output,
            usize::MAX,
            &mut std::io::sink(),
            usize::MAX,
            self.runtime.cancellation.as_ref(),
        )?;
        if status.success() {
            Ok(())
        } else {
            Err(refused())
        }
    }
}

struct BudgetReader<'a, 'r, R> {
    reader: R,
    budget: &'a PreparationBudget<'r>,
}
impl<R: Read> Read for BudgetReader<'_, '_, R> {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        self.budget
            .remaining()
            .map_err(|_| io::Error::from(io::ErrorKind::TimedOut))?;
        self.reader.read(bytes)
    }
}

fn budget_error(budget: &PreparationBudget<'_>) -> EvalExecutionError {
    budget.remaining().err().unwrap_or_else(refused)
}

fn own_environment(request: &DockerComposeImageRequest<'_>) -> BTreeMap<String, String> {
    request
        .readiness_environment
        .iter()
        .map(|(name, value)| (name.as_str().to_owned(), value.exposed().to_owned()))
        .collect()
}

fn helper_environment(
    request: &DockerComposeImageRequest<'_>,
    context: &str,
) -> Result<BTreeMap<String, String>, EvalExecutionError> {
    let mut environment = own_environment(request);
    environment.insert("CONTEXT_DIR".into(), context.into());
    environment.insert("MAIN_IMAGE_NAME".into(), request.tag.into());
    if let ComposeMainSource::PrebuiltAuthored(image) = source_selection(request)? {
        environment.insert("PREBUILT_IMAGE_NAME".into(), image);
    }
    if let Some(resources) = request.environment.resources() {
        if let Some(cpus) = resources.cpus() {
            environment.insert("CPUS".into(), cpus.to_string());
        }
        if let Some(memory) = resources.memory_mb() {
            environment.insert("MEMORY".into(), format!("{memory}M"));
        }
    }
    environment.insert(
        "DOCKER_CONFIG".into(),
        "/tmp/aiperf-empty-docker-config".into(),
    );
    environment
        .entry("HOME".into())
        .or_insert_with(|| "/tmp/aiperf-home".into());
    environment.insert("XDG_CACHE_HOME".into(), HELPER_CACHE.into());
    environment.insert(
        "PATH".into(),
        "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin".into(),
    );
    Ok(environment)
}

fn helper_script(environment: &BTreeMap<String, String>) -> Vec<u8> {
    let mut script = String::from("#!/bin/sh\nexec /usr/bin/env -i");
    for (name, value) in environment {
        // One literal shell word per environment pair; no task byte becomes
        // shell syntax. Values stay in the private archive, never host argv.
        script.push_str(" '");
        script.push_str(&format!("{name}={value}").replace('\'', "'\"'\"'"));
        script.push('\'');
    }
    script.push_str(" /usr/local/bin/docker compose \"$@\"\n");
    script.into_bytes()
}

fn source_selection(
    request: &DockerComposeImageRequest<'_>,
) -> Result<ComposeMainSource, EvalExecutionError> {
    if request.use_prebuilt {
        request
            .environment
            .image_source()
            .reference()
            .map(|image| ComposeMainSource::PrebuiltAuthored(image.into()))
            .ok_or_else(refused)
    } else {
        Ok(ComposeMainSource::Build)
    }
}

fn preparation_project(tag: &str) -> String {
    use sha2::{Digest, Sha256};
    format!("aiperf-prepare-{:x}", Sha256::digest(tag.as_bytes()))
}

fn helper_context(
    request: &DockerComposeImageRequest<'_>,
) -> Result<(PathBuf, PathBuf, String), EvalExecutionError> {
    let root = request.source_root.canonicalize().map_err(|_| refused())?;
    let context = request.context.canonicalize().map_err(|_| refused())?;
    let relative = context.strip_prefix(&root).map_err(|_| refused())?;
    let path = Path::new(HELPER_SOURCE)
        .join(relative)
        .to_str()
        .ok_or_else(refused)?
        .to_owned();
    Ok((root, context, path))
}

/// Resolve the main service's actual host-Compose image key.
pub fn host_main_image_reference(
    config: &Value,
    project: &str,
) -> Result<String, EvalExecutionError> {
    let main = config.pointer("/services/main").ok_or_else(refused)?;
    // The configuration helper may see authored compatibility settings. Host
    // effects deliberately do not: unnamed keys must use their own authority.
    super::compose_cache::image_key(project, "main", main).ok_or_else(refused)
}

fn compose_arguments(project: &str, context: &str, documents: &[String]) -> Vec<String> {
    let mut arguments = vec![
        "--project-name".into(),
        project.into(),
        "--project-directory".into(),
        context.into(),
    ];
    for document in documents {
        arguments.extend(["--file".into(), document.clone()]);
    }
    arguments
}

fn append_private_file(
    builder: &mut tar::Builder<&mut File>,
    path: &Path,
    bytes: &[u8],
) -> Result<(), EvalExecutionError> {
    let mut header = tar::Header::new_gnu();
    header.set_entry_type(tar::EntryType::Regular);
    header.set_size(bytes.len() as u64);
    header.set_uid(65532);
    header.set_gid(65532);
    header.set_mode(0o400);
    header.set_mtime(0);
    header.set_cksum();
    builder
        .append_data(&mut header, path, bytes)
        .map_err(|_| refused())
}

/// Source paths are archived without following links; the helper has no host
/// bind or credentials even if authored includes follow an escaping link there.
fn helper_archive(
    request: &DockerComposeImageRequest<'_>,
    source: &Path,
    budget: &PreparationBudget<'_>,
) -> Result<(NamedTempFile, Vec<String>), EvalExecutionError> {
    let mut archive = NamedTempFile::new().map_err(|_| refused())?;
    let environment = own_environment(request);
    let resources = request.environment.resources();
    let documents = render_compose_source_documents(
        &source_selection(request)?,
        Some(request.compose_document),
        &[],
        &environment,
        resources
            .and_then(|resources| resources.cpus())
            .map(|cpus| cpus.as_f64()),
        resources.and_then(|resources| resources.memory_mb()),
    );
    let mut paths = Vec::new();
    {
        let mut builder = tar::Builder::new(archive.as_file_mut());
        builder.follow_symlinks(false);
        // Append directory entries individually to retain explicit modes while
        // making the credential-free helper's private projection readable.
        let mut pending = vec![source.to_owned()];
        while let Some(path) = pending.pop() {
            budget.remaining()?;
            let metadata = fs::symlink_metadata(&path).map_err(|_| refused())?;
            let relative = path.strip_prefix(source).map_err(|_| refused())?;
            let target = Path::new(HELPER_SOURCE.trim_start_matches('/')).join(relative);
            let mut header = tar::Header::new_gnu();
            header.set_metadata(&metadata);
            header.set_uid(65532);
            header.set_gid(65532);
            header.set_mtime(0);
            if metadata.is_dir() {
                header.set_mode(header.mode().map_err(|_| refused())? | 0o500);
                header.set_entry_type(tar::EntryType::Directory);
                header.set_size(0);
                header.set_cksum();
                builder
                    .append_data(&mut header, &target, io::empty())
                    .map_err(|_| refused())?;
                let mut children = fs::read_dir(&path)
                    .map_err(|_| refused())?
                    .map(|entry| entry.map(|entry| entry.path()))
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|_| refused())?;
                children.sort();
                pending.extend(children.into_iter().rev());
            } else if metadata.is_file() {
                header.set_mode(header.mode().map_err(|_| refused())? | 0o400);
                header.set_cksum();
                use std::os::unix::fs::OpenOptionsExt;
                let file = fs::OpenOptions::new()
                    .read(true)
                    .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC)
                    .open(&path)
                    .map_err(|_| refused())?;
                if !file.metadata().map_err(|_| refused())?.is_file() {
                    return Err(refused());
                }
                builder
                    .append_data(
                        &mut header,
                        &target,
                        BudgetReader {
                            reader: file,
                            budget,
                        },
                    )
                    .map_err(|_| budget_error(budget))?;
            } else if metadata.file_type().is_symlink() {
                header.set_entry_type(tar::EntryType::Symlink);
                header.set_size(0);
                header.set_cksum();
                builder
                    .append_link(
                        &mut header,
                        &target,
                        fs::read_link(&path).map_err(|_| refused())?,
                    )
                    .map_err(|_| refused())?;
            } else {
                return Err(refused());
            }
        }
        let (_, _, context) = helper_context(request)?;
        append_private_file(
            &mut builder,
            &Path::new(HELPER_DOCUMENTS.trim_start_matches('/')).join("run-compose.sh"),
            &helper_script(&helper_environment(request, &context)?),
        )?;
        for document in documents {
            if document.target == "docker-compose.yaml" {
                // Keep authored paths relative to their original retained tree.
                paths.push(format!("{context}/docker-compose.yaml"));
            } else {
                let path =
                    Path::new(HELPER_DOCUMENTS.trim_start_matches('/')).join(&document.target);
                append_private_file(&mut builder, &path, &document.bytes)?;
                paths.push(format!("{HELPER_DOCUMENTS}/{}", document.target));
            }
        }
        builder.finish().map_err(|_| refused())?;
    }
    archive.as_file_mut().flush().map_err(|_| refused())?;
    Ok((archive, paths))
}

struct HelperCustody<'a> {
    runtime: &'a DockerCliRuntime,
    name: String,
    is_released: bool,
}
impl HelperCustody<'_> {
    fn release(&mut self) -> Result<(), EvalExecutionError> {
        self.runtime.inspect_fixed_json_uncancelled(
            &["rm".into(), "--force".into(), self.name.clone()],
            Duration::from_secs(30),
            4096,
            bounded_docker_labels!("Compose config helper cleanup"),
        )?;
        self.is_released = true;
        Ok(())
    }
}
impl Drop for HelperCustody<'_> {
    fn drop(&mut self) {
        if !self.is_released {
            let _ = self.release();
        }
    }
}

struct ConfigResolution {
    config: Value,
    reference: String,
    environment: BTreeMap<String, String>,
    refresh_after_ns: BTreeMap<String, i64>,
    remote: TempDir,
}

fn helper_config(
    budget: &PreparationBudget<'_>,
    name: &str,
    arguments: Vec<String>,
) -> Result<NamedTempFile, EvalExecutionError> {
    let mut invocation = vec![
        "exec".into(),
        name.into(),
        "/bin/sh".into(),
        format!("{HELPER_DOCUMENTS}/run-compose.sh"),
    ];
    invocation.extend(arguments);
    let mut output = NamedTempFile::new().map_err(|_| refused())?;
    budget.output(&invocation, output.as_file_mut())?;
    output.as_file_mut().flush().map_err(|_| refused())?;
    Ok(output)
}

fn install_helper_json(
    budget: &PreparationBudget<'_>,
    name: &str,
    path: &str,
    value: &Value,
) -> Result<(), EvalExecutionError> {
    let mut archive = NamedTempFile::new().map_err(|_| refused())?;
    {
        let mut builder = tar::Builder::new(archive.as_file_mut());
        append_private_file(
            &mut builder,
            Path::new(path.trim_start_matches('/')),
            &serde_json::to_vec(value).map_err(|_| refused())?,
        )?;
        builder.finish().map_err(|_| refused())?;
    }
    archive.as_file_mut().flush().map_err(|_| refused())?;
    budget.runtime.inspect_fixed_json_stdin(
        &[
            "cp".into(),
            "--archive".into(),
            "-".into(),
            format!("{name}:/"),
        ],
        archive.reopen().map_err(|_| refused())?,
        budget.remaining()?,
        4096,
        bounded_docker_labels!("Compose private model installation"),
    )?;
    Ok(())
}

fn export_environment_names(config: &Value) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    for section in ["secrets", "configs"] {
        if let Some(definitions) = config.get(section).and_then(Value::as_object) {
            for definition in definitions.values() {
                if let Some(name) = definition.get("environment").and_then(Value::as_str) {
                    names.insert(name.into());
                }
            }
        }
    }
    if let Some(services) = config.get("services").and_then(Value::as_object) {
        for service in services.values() {
            if let Some(arguments) = service.pointer("/build/args").and_then(Value::as_object) {
                names.extend(
                    arguments
                        .iter()
                        .filter(|(_, value)| value.is_null())
                        .map(|(name, _)| name.clone()),
                );
            }
        }
    }
    names
}

fn extract_helper_cache(
    archive: &NamedTempFile,
    budget: &PreparationBudget<'_>,
) -> Result<TempDir, EvalExecutionError> {
    let directory = tempfile::tempdir().map_err(|_| refused())?;
    let mut archive = tar::Archive::new(BudgetReader {
        reader: archive.reopen().map_err(|_| refused())?,
        budget,
    });
    for entry in archive.entries().map_err(|_| refused())? {
        let mut entry = entry.map_err(|_| refused())?;
        let path = entry.path().map_err(|_| refused())?;
        if path.components().any(|part| {
            matches!(
                part,
                std::path::Component::ParentDir
                    | std::path::Component::RootDir
                    | std::path::Component::Prefix(_)
            )
        }) {
            return Err(refused());
        }
        let kind = entry.header().entry_type();
        if !(kind.is_file()
            || kind.is_dir()
            || kind.is_symlink()
            || kind.is_hard_link()
            || kind.is_gnu_sparse())
        {
            return Err(refused());
        }
        if !entry.unpack_in(directory.path()).map_err(|_| refused())? {
            return Err(refused());
        }
    }
    Ok(directory)
}

fn run_config_helper(
    budget: &PreparationBudget<'_>,
    request: &DockerComposeImageRequest<'_>,
    helper: &str,
    archive: &NamedTempFile,
    project: &str,
    context: &str,
    documents: &[String],
) -> Result<ConfigResolution, EvalExecutionError> {
    // Helper custody force-removes this exact name, so its uniqueness is
    // independent OS entropy, never a pid, sequence or project coordinate.
    let name = format!(
        "aiperf-compose-config-{}",
        aiperf_core::rng::os_entropy::hex::<16>()
            .map_err(crate::execution::contracts::execution::resource_entropy_refusal)?
    );
    let mut custody = HelperCustody {
        runtime: budget.runtime,
        name: name.clone(),
        is_released: false,
    };
    let result = (|| {
        let mut arguments = vec![
            "create".into(),
            "--name".into(),
            name.clone(),
            "--pull=never".into(),
            // The loader owns a writable private rootfs for source installation;
            // it has no host bind, daemon socket or ambient credentials.
            "--cap-drop=ALL".into(),
            "--security-opt=no-new-privileges".into(),
            "--user".into(),
            "65532:65532".into(),
            "--network".into(),
            request.build_network.into(),
            "--tmpfs".into(),
            "/tmp:rw,nosuid,nodev,mode=1777".into(),
            "--workdir".into(),
            context.into(),
        ];
        if let Some(label) = &budget.runtime.run_label {
            arguments.extend([
                "--label".into(),
                format!(
                    "{}={label}",
                    crate::execution::contracts::execution::RUN_LABEL
                ),
            ]);
        }
        // This is a single private loader owner, never a task service. Its
        // configuration subprocess gets only the archived env-i wrapper.
        arguments.extend([
            "--entrypoint".into(),
            "/bin/sleep".into(),
            helper.into(),
            "infinity".into(),
        ]);
        budget.output(&arguments, &mut io::sink())?;
        budget.runtime.inspect_fixed_json_stdin(
            &[
                "cp".into(),
                "--archive".into(),
                "-".into(),
                format!("{name}:/"),
            ],
            archive.reopen().map_err(|_| refused())?,
            budget.remaining()?,
            4096,
            bounded_docker_labels!("Compose config source installation"),
        )?;
        budget.output(&["start".into(), name.clone()], &mut io::sink())?;
        budget.output(
            &[
                "exec".into(),
                name.clone(),
                "/bin/mkdir".into(),
                "-p".into(),
                HELPER_CACHE.into(),
            ],
            &mut io::sink(),
        )?;
        let mut invocation = compose_arguments(project, context, documents);
        invocation.extend(["config".into(), "--format".into(), "json".into()]);
        let output = helper_config(budget, &name, invocation)?;
        let config: Value = serde_json::from_reader(output.reopen().map_err(|_| refused())?)
            .map_err(|_| refused())?;
        let mut flattened = config.clone();
        escape_resolved_literals(&mut flattened);
        let flat_path = "/tmp/aiperf-compose-resolved.json";
        install_helper_json(budget, &name, flat_path, &flattened)?;
        let reference = host_main_image_reference(&config, project)?;
        let mut names = export_environment_names(&config);
        // Resolve the actual private project default through Compose, including
        // dotenv precedence and explicit empty/unset, never the host build shell.
        names.insert("DOCKER_DEFAULT_PLATFORM".into());
        let mut environment = BTreeMap::new();
        if !names.is_empty() {
            let services = config
                .get("services")
                .and_then(Value::as_object)
                .ok_or_else(refused)?;
            let mut export_service = String::from("aiperf-private-environment-export");
            while services.contains_key(&export_service) {
                export_service.push('x');
            }
            let export_map: serde_json::Map<String, Value> =
                names.into_iter().map(|name| (name, Value::Null)).collect();
            let overlay = serde_json::json!({"services": {(export_service.clone()): {"image": HELPER_IMAGE, "environment": export_map}}});
            let overlay_path = "/tmp/aiperf-compose-environment-export.json";
            install_helper_json(budget, &name, overlay_path, &overlay)?;
            let mut invocation =
                compose_arguments(project, context, &[flat_path.into(), overlay_path.into()]);
            invocation.extend(["config".into(), "--format".into(), "json".into()]);
            let output = helper_config(budget, &name, invocation)?;
            let exported: Value = serde_json::from_reader(output.reopen().map_err(|_| refused())?)
                .map_err(|_| refused())?;
            let exported = exported
                .get("services")
                .and_then(|services| services.get(&export_service))
                .and_then(|service| service.get("environment"))
                .and_then(Value::as_object)
                .ok_or_else(refused)?;
            for (name, value) in exported {
                if let Some(value) = value.as_str() {
                    environment.insert(name.clone(), value.to_owned());
                } else if !value.is_null() {
                    return Err(refused());
                }
            }
        }
        let mut refresh_overlay = serde_json::Map::new();
        for (service_name, service) in config
            .get("services")
            .and_then(Value::as_object)
            .ok_or_else(refused)?
        {
            if is_selected_image_pull_service(service_name, service, &reference)
                && let Some(delay) = refresh_duration_input(
                    service
                        .get("pull_policy")
                        .and_then(Value::as_str)
                        .unwrap_or(""),
                )
            {
                refresh_overlay.insert(
                    service_name.clone(),
                    serde_json::json!({
                        "stop_grace_period": delay.replace('$', "$$"),
                    }),
                );
            }
        }
        let mut refresh_after_ns = BTreeMap::new();
        if !refresh_overlay.is_empty() {
            // GetPullPolicy and Duration.DecodeMapstructure share str2duration
            // (compose-go v2.9.1 types/types.go:284-302, types/duration.go:35-46).
            // Private fields on existing same-image services normalize all their
            // refresh policies together: no new service, authored grammar or task mutation.
            let overlay = serde_json::json!({"services": refresh_overlay});
            let overlay_path = "/tmp/aiperf-compose-refresh-duration.json";
            install_helper_json(budget, &name, overlay_path, &overlay)?;
            let mut invocation =
                compose_arguments(project, context, &[flat_path.into(), overlay_path.into()]);
            invocation.extend(["config".into(), "--format".into(), "json".into()]);
            let output = helper_config(budget, &name, invocation)?;
            let normalized: Value =
                serde_json::from_reader(output.reopen().map_err(|_| refused())?)
                    .map_err(|_| refused())?;
            for service_name in refresh_overlay.keys() {
                let canonical = normalized
                    .get("services")
                    .and_then(|services| services.get(service_name))
                    .and_then(|service| service.get("stop_grace_period"))
                    .and_then(Value::as_str)
                    .ok_or_else(refused)?;
                refresh_after_ns.insert(service_name.clone(), canonical_duration_ns(canonical)?);
            }
        }
        // Export exactly the actual remote-loader cache before invalidating its
        // tmpfs. It is new acquired material, not an original-source attestation.
        let mut cache = NamedTempFile::new().map_err(|_| refused())?;
        budget.output(
            &["cp".into(), format!("{name}:{HELPER_CACHE}/."), "-".into()],
            cache.as_file_mut(),
        )?;
        cache.as_file_mut().flush().map_err(|_| refused())?;
        let remote = extract_helper_cache(&cache, budget)?;
        Ok(ConfigResolution {
            config,
            reference,
            environment,
            refresh_after_ns,
            remote,
        })
    })();
    if custody.release().is_err() {
        return Err(EvalExecutionError::TerminalUncertainty {
            phase: EvalExecutionPhase::CollectionHook,
            container: custody.name.clone(),
            reason: "Compose config helper cleanup is unproven".into(),
        });
    }
    result
}

fn remote_context(value: &str) -> bool {
    value.contains("://")
        || value.starts_with("git@")
        || value.starts_with("github.com/")
        || value.starts_with("service:")
        || value.starts_with("docker-image:")
        || value.starts_with("target:")
}

fn rewrite_local_path(
    value: &mut Value,
    base: &Path,
    source_root: &Path,
    remote_root: &Path,
) -> Result<(), EvalExecutionError> {
    let text = value.as_str().ok_or_else(refused)?;
    if remote_context(text) {
        return Ok(());
    }
    let candidate = Path::new(text);
    let translated = if let Ok(relative) = candidate.strip_prefix(HELPER_SOURCE) {
        source_root.join(relative)
    } else if let Ok(relative) = candidate.strip_prefix(HELPER_CACHE) {
        remote_root.join(relative)
    } else if candidate.is_absolute() {
        return Err(refused());
    } else {
        base.join(candidate)
    };
    // Missing optional/unused inputs are not a new rejection. Prove their
    // nearest existing parent's authority; the actual builder decides existence.
    let mut existing = translated.as_path();
    let mut missing = Vec::new();
    while fs::symlink_metadata(existing).is_err() {
        missing.push(existing.file_name().ok_or_else(refused)?.to_owned());
        existing = existing.parent().ok_or_else(refused)?;
    }
    let mut resolved = existing.canonicalize().map_err(|_| refused())?;
    for component in missing.into_iter().rev() {
        resolved.push(component);
    }
    // Canonicalizing a parent does not normalize missing /../ suffixes.
    let mut normalized = PathBuf::new();
    for part in resolved.components() {
        match part {
            std::path::Component::ParentDir => {
                if !normalized.pop() {
                    return Err(refused());
                }
            }
            std::path::Component::CurDir => {}
            part => normalized.push(part.as_os_str()),
        }
    }
    if !normalized.starts_with(source_root) && !normalized.starts_with(remote_root) {
        return Err(refused());
    }
    *value = Value::String(normalized.to_str().ok_or_else(refused)?.into());
    Ok(())
}

fn rewrite_config(
    config: &mut Value,
    source_root: &Path,
    context: &Path,
    remote_root: &Path,
    environment: &BTreeMap<String, String>,
) -> Result<(bool, Vec<NamedTempFile>), EvalExecutionError> {
    let object = config.as_object_mut().ok_or_else(refused)?;
    // Default actual config has resolved includes, extends and env_file. Inline
    // configs are deliberately omitted by its serializer and are runtime-only:
    // no service is started by this build-only projection.
    object.remove("include");
    object.remove("configs");
    let mut secret_files = Vec::new();
    if let Some(definitions) = object.get_mut("secrets").and_then(Value::as_object_mut) {
        for definition in definitions.values_mut() {
            let definition = definition.as_object_mut().ok_or_else(refused)?;
            if let Some(file) = definition.get_mut("file") {
                rewrite_local_path(file, context, source_root, remote_root)?;
            }
            if let Some(name) = definition.remove("environment") {
                let name = name.as_str().ok_or_else(refused)?;
                // Compose's toBakeSecrets uses project.Environment[name]; the
                // absent Go map lookup is empty, not the host's ambient value.
                let value = environment.get(name).map_or("", String::as_str);
                let mut file = NamedTempFile::new().map_err(|_| refused())?;
                file.write_all(value.as_bytes())
                    .and_then(|()| file.flush())
                    .map_err(|_| refused())?;
                definition.insert(
                    "file".into(),
                    Value::String(file.path().to_str().ok_or_else(refused)?.into()),
                );
                secret_files.push(file);
            }
        }
    }
    let services = object
        .get_mut("services")
        .and_then(Value::as_object_mut)
        .ok_or_else(refused)?;
    let mut main_build = false;
    for (name, service) in services {
        let service = service.as_object_mut().ok_or_else(refused)?;
        service.remove("extends");
        service.remove("env_file");
        service.remove("configs");
        // No unresolved passthrough may pick up a provider/client credential
        // when the already-resolved model is loaded on the host for build.
        if let Some(values) = service
            .get_mut("environment")
            .and_then(Value::as_object_mut)
        {
            values.retain(|_, value| !value.is_null());
        }
        if let Some(build) = service.get_mut("build").filter(|value| !value.is_null()) {
            let build = build.as_object_mut().ok_or_else(refused)?;
            main_build |= name == "main";
            if let Some(arguments) = build.get_mut("args").and_then(Value::as_object_mut) {
                arguments.retain(|name, value| {
                    if value.is_null() {
                        if let Some(resolved) = environment.get(name) {
                            *value = Value::String(resolved.clone());
                        } else {
                            return false;
                        }
                    }
                    true
                });
            }
            let build_context = build.get_mut("context").ok_or_else(refused)?;
            rewrite_local_path(build_context, context, source_root, remote_root)?;
            let build_context = build_context.as_str().ok_or_else(refused)?.to_owned();
            if let Some(file) = build.get_mut("dockerfile")
                && (!remote_context(&build_context)
                    || file
                        .as_str()
                        .is_some_and(|file| Path::new(file).is_absolute()))
            {
                rewrite_local_path(file, Path::new(&build_context), source_root, remote_root)?;
            }
            if let Some(contexts) = build
                .get_mut("additional_contexts")
                .and_then(Value::as_object_mut)
            {
                for additional in contexts.values_mut() {
                    rewrite_local_path(additional, context, source_root, remote_root)?;
                }
            }
            if let Some(ssh) = build.get_mut("ssh") {
                for entry in ssh.as_array_mut().ok_or_else(refused)? {
                    let text = entry.as_str().ok_or_else(refused)?;
                    let (name, path) = text.split_once('=').ok_or_else(refused)?;
                    let name = name.to_owned();
                    let mut path = Value::String(path.into());
                    rewrite_local_path(&mut path, context, source_root, remote_root)?;
                    *entry =
                        Value::String(format!("{name}={}", path.as_str().ok_or_else(refused)?));
                }
            }
        }
    }
    Ok((main_build, secret_files))
}

fn escape_resolved_literals(value: &mut Value) {
    let mut pending = vec![value];
    while let Some(value) = pending.pop() {
        match value {
            Value::String(text) => *text = text.replace('$', "$$"),
            Value::Array(values) => pending.extend(values.iter_mut()),
            Value::Object(values) => pending.extend(values.values_mut()),
            _ => {}
        }
    }
}

impl DockerCliRuntime {
    /// Observe through the actual cache query with its original preparation budget.
    #[cfg(any(test, feature = "test-util"))]
    #[doc(hidden)]
    pub fn observe_compose_cache_for_probe(
        &self,
        config: &Value,
        project: &str,
        context: &Path,
        environment: &BTreeMap<String, String>,
        deadline: Duration,
    ) -> Result<super::compose_cache::Observation, EvalExecutionError> {
        self.observe_compose_cache(
            config,
            project,
            context,
            environment,
            &PreparationBudget::new(self, deadline),
        )
    }

    fn observe_compose_cache(
        &self,
        config: &Value,
        project: &str,
        context: &Path,
        environment: &BTreeMap<String, String>,
        budget: &PreparationBudget<'_>,
    ) -> Result<super::compose_cache::Observation, EvalExecutionError> {
        use super::compose_cache::{self, Observation};
        let Some(mut query) = compose_cache::project(config, project, environment) else {
            return Ok(Observation::Unproven);
        };
        escape_resolved_literals(&mut query);
        let files = (|| -> io::Result<_> {
            let mut flattened = NamedTempFile::new()?;
            serde_json::to_writer(flattened.as_file_mut(), &query)?;
            flattened.as_file_mut().flush()?;
            Ok((flattened, NamedTempFile::new()?, NamedTempFile::new()?))
        })();
        let Ok((flattened, mut stdout, mut stderr)) = files else {
            return Ok(Observation::Unproven);
        };
        let command = compose_command(
            project,
            context,
            flattened.path(),
            environment,
            &[
                "--verbose".into(),
                "--ansi".into(),
                "never".into(),
                "--progress".into(),
                "json".into(),
                "pull".into(),
                "--policy".into(),
                "never".into(),
            ],
        );
        let output = docker_output_command_bounded(
            self.clock.clone(),
            command,
            "Compose cache observation",
            EvalExecutionPhase::CollectionHook,
            budget.remaining()?,
            stdout.as_file_mut(),
            MAX_DOCKER_COMMAND_OUTPUT_BYTES,
            stderr.as_file_mut(),
            MAX_DOCKER_COMMAND_OUTPUT_BYTES,
            self.cancellation.as_ref(),
        );
        match output {
            Err(
                error @ (EvalExecutionError::Cancelled
                | EvalExecutionError::TerminalUncertainty { .. }
                | EvalExecutionError::RuntimeContext(_)),
            ) => return Err(error),
            Ok((status, _)) if status.success() => {}
            _ => {
                budget.remaining()?;
                return Ok(Observation::Unproven);
            }
        }
        budget.remaining()?;
        if stdout.as_file_mut().flush().is_err() || stderr.as_file_mut().flush().is_err() {
            return Ok(Observation::Unproven);
        }
        let streams = (|| -> io::Result<_> {
            let mut out = Vec::new();
            let mut err = Vec::new();
            stdout
                .reopen()?
                .take((MAX_DOCKER_COMMAND_OUTPUT_BYTES + 1) as u64)
                .read_to_end(&mut out)?;
            stderr
                .reopen()?
                .take((MAX_DOCKER_COMMAND_OUTPUT_BYTES + 1) as u64)
                .read_to_end(&mut err)?;
            Ok((out, err))
        })();
        let Ok((stdout, stderr)) = streams else {
            return Ok(Observation::Unproven);
        };
        if stdout.len() > MAX_DOCKER_COMMAND_OUTPUT_BYTES
            || stderr.len() > MAX_DOCKER_COMMAND_OUTPUT_BYTES
        {
            return Ok(Observation::Unproven);
        }
        // Decode raw authored strings, not the dollar-escaped serialization copy.
        let Some(query) = compose_cache::project(config, project, environment) else {
            return Ok(Observation::Unproven);
        };
        Ok(compose_cache::decode(&query, &stdout, &stderr))
    }

    fn image_refresh_times(
        &self,
        reference: &str,
        budget: &PreparationBudget<'_>,
    ) -> Result<(i128, i128), EvalExecutionError> {
        #[derive(serde::Deserialize)]
        struct TagTime {
            seconds: i64,
            nanoseconds: u32,
        }
        let output = self.inspect_fixed_json(
            &[
                "image".into(), "inspect".into(), "--format".into(),
                r#"{"seconds":{{.Metadata.LastTagTime.Unix}},"nanoseconds":{{.Metadata.LastTagTime.Nanosecond}}}"#.into(),
                "--".into(), reference.into(),
            ],
            budget.remaining()?,
            256,
            bounded_docker_labels!("Compose image tag time inspection"),
        )?;
        let tagged: TagTime = serde_json::from_slice(&output).map_err(|_| refused())?;
        if tagged.nanoseconds >= 1_000_000_000 {
            return Err(refused());
        }
        let anchor = self
            .clock
            .capture_utc_anchor(None, i64::MAX)
            .map_err(|_| refused())?;
        let now = anchor
            .utc_ns_at(self.clock.now_ns())
            .map_err(|_| refused())?;
        let tagged_ns = i128::from(tagged.seconds) * 1_000_000_000 + i128::from(tagged.nanoseconds);
        Ok((i128::from(now), tagged_ns))
    }

    pub(super) fn prepare_compose_image(
        &self,
        request: &DockerComposeImageRequest<'_>,
    ) -> Result<crate::execution::contracts::execution::ComposeImagePreparation, EvalExecutionError>
    {
        let budget = PreparationBudget::new(self, request.project.build_timeout());
        budget.remaining()?;
        let (source_root, context, inside_context) = helper_context(request)?;
        let authored = context.join("docker-compose.yaml");
        if fs::read(&authored).map_err(|_| refused())? != request.compose_document {
            return Err(refused());
        }
        let (archive, documents) = helper_archive(request, &source_root, &budget)?;
        let local = self.lookup_local_image(HELPER_IMAGE, budget.remaining()?)?;
        let acquisition_attempted = local.is_none();
        let helper = match local {
            Some(identity) => identity,
            None if !request.allow_helper_pull => {
                return Err(EvalExecutionError::UnsupportedEnforcement(
                    "E-OFFLINE: pinned Compose configuration helper is unavailable locally; warm it online first",
                ));
            }
            None => self.resolve_prebuilt_image(HELPER_IMAGE, budget.remaining()?)?,
        };
        let child_manifest = match (helper.os(), helper.architecture()) {
            ("linux", "amd64") => HELPER_AMD64_MANIFEST,
            ("linux", "arm64") => HELPER_ARM64_MANIFEST,
            _ => "selected by pinned index",
        };
        tracing::info!(
            helper_image = HELPER_IMAGE,
            child_manifest,
            helper_id = helper.image_id(),
            os = helper.os(),
            architecture = helper.architecture(),
            acquisition_attempted,
            "using pinned Compose 5.5.1 configuration helper"
        );
        let project = preparation_project(request.tag);
        let ConfigResolution {
            mut config,
            reference,
            environment,
            refresh_after_ns,
            remote,
        } = run_config_helper(
            &budget,
            request,
            helper.image_id(),
            &archive,
            &project,
            &inside_context,
            &documents,
        )?;
        let remote_root = remote.path().canonicalize().map_err(|_| refused())?;
        let (_, _secret_files) = rewrite_config(
            &mut config,
            &source_root,
            &context,
            &remote_root,
            &environment,
        )?;
        // Runs one Compose invocation and returns its exit status with the
        // bounded stderr tail; each call site classifies its own failure
        // (`compose_build_exit` / `compose_pull_exit`), because a failed pull
        // is not a failed build.
        let compose = |arguments: &[String]| -> Result<ComposeOutcome, EvalExecutionError> {
            let mut build_config = config.clone();
            escape_resolved_literals(&mut build_config);
            let mut flattened = NamedTempFile::new().map_err(|_| refused())?;
            serde_json::to_writer(flattened.as_file_mut(), &build_config).map_err(|_| refused())?;
            flattened.as_file_mut().flush().map_err(|_| refused())?;
            let command = compose_command(
                &project,
                &context,
                flattened.path(),
                &environment,
                arguments,
            );
            super::commands::docker_output_command_bounded_retention(
                self.clock.clone(),
                command,
                "Compose image preparation",
                EvalExecutionPhase::CollectionHook,
                budget.remaining()?,
                &mut io::sink(),
                usize::MAX,
                &mut std::io::sink(),
                usize::MAX,
                self.cancellation.as_ref(),
                super::commands::DiagnosticRetention::Tail,
            )
        };
        let compose_build = |arguments: &[String]| -> Result<(), EvalExecutionError> {
            let (status, diagnostic) = compose(arguments)?;
            compose_build_exit(status.success(), &diagnostic)
        };
        let compose_pull = |service: &str| -> Result<(), EvalExecutionError> {
            let (status, diagnostic) = compose(&compose_pull_arguments(service))?;
            compose_pull_exit(status.success(), &diagnostic)
        };
        // Harbor's explicit !use_prebuilt build selects every buildable service,
        // even an unrelated sidecar or an image-only main (Compose v2.40.3
        // build.go:58-109). No main/dependency-only filter here.
        if !request.use_prebuilt {
            compose_build(&["build".into()])?;
        }
        let observation =
            self.observe_compose_cache(&config, &project, &context, &environment, &budget)?;
        let mut local = self.lookup_local_image(&reference, budget.remaining()?)?;
        let cache_observation = match observation {
            super::compose_cache::Observation::Invalidated(images) => {
                if images.contains(&reference) { local = None; }
                crate::execution::contracts::execution::ComposeCacheObservation::HostInvalidationObserved
            }
            super::compose_cache::Observation::Unproven => crate::execution::contracts::execution::ComposeCacheObservation::PhysicalExistenceFallbackUnproven,
        };
        // Actual up evaluates every service against one pre-pull image map.
        // Any exact same-image peer can require a pull before lazy building,
        // regardless of main's own policy. Resolve every selected refresh before
        // publication can replace the original tag with an immutable identity.
        let mut refresh_times = None;
        let pull_services = selected_image_pull_services(
            &config,
            &reference,
            local.is_some(),
            &refresh_after_ns,
            |delay_ns| {
                let (now, tagged) = match refresh_times {
                    Some(times) => times,
                    None => {
                        let times = self.image_refresh_times(&reference, &budget)?;
                        refresh_times = Some(times);
                        times
                    }
                };
                Ok(refresh_is_due(now, tagged, delay_ns))
            },
        )?;
        for service in pull_services {
            // Invoke each selected service separately: Compose's explicit pull
            // deduplicates identical image strings within one invocation even
            // when the services select different platforms. Actual up does not.
            match compose_pull(&service) {
                Ok(()) => local = self.lookup_local_image(&reference, budget.remaining()?)?,
                Err(error) => {
                    // Actual up suppresses pull failure only when this image has a
                    // retained Compose build producer, including a same-image peer
                    // (v2.40.3 pull.go:339-342,385-405). Never use plain Docker build.
                    if image_build_services(&config, &reference, false, &project).is_empty() {
                        return Err(error);
                    }
                    budget.remaining()?;
                }
            }
        }
        if request.use_prebuilt {
            // Lazy up skips cached images unless their own policy is build. Do
            // not force unrelated cached sidecars through a second explicit build.
            let services = image_build_services(&config, &reference, local.is_some(), &project);
            if !services.is_empty() {
                let mut arguments = vec!["build".into(), "--with-dependencies".into(), "--".into()];
                arguments.extend(services);
                compose_build(&arguments)?;
            }
        }
        // Peer pulls/builds may leave a different child as a tag's default.
        // Freeze only the real opaque handle, then let actual Docker select
        // MAIN's own requested platform and observe its image-native directory.
        let local = self.inspect_local_image(&reference, budget.remaining()?)?;
        let platform = main_platform_argument(&config, &environment)?;
        let selected =
            self.observe_selected_image(local.image_id(), platform, budget.remaining()?)?;
        budget.remaining()?;
        Ok(
            crate::execution::contracts::execution::ComposeImagePreparation {
                selection: selected,
                cache_observation,
            },
        )
    }
}

fn main_platform_argument<'a>(
    config: &'a Value,
    environment: &'a BTreeMap<String, String>,
) -> Result<&'a str, EvalExecutionError> {
    let main = config
        .get("services")
        .and_then(|services| services.get("main"))
        .and_then(Value::as_object)
        .ok_or_else(refused)?;
    match main.get("platform") {
        Some(Value::String(platform)) if !platform.is_empty() => Ok(platform),
        None | Some(Value::Null) | Some(Value::String(_)) => Ok(environment
            .get("DOCKER_DEFAULT_PLATFORM")
            .map(String::as_str)
            .unwrap_or("")),
        Some(_) => Err(refused()),
    }
}

fn compose_pull_arguments(service: &str) -> [String; 5] {
    [
        "pull".into(),
        "--policy".into(),
        "always".into(),
        "--".into(),
        service.into(),
    ]
}

fn compose_command(
    project: &str,
    context: &Path,
    flattened: &Path,
    environment: &BTreeMap<String, String>,
    arguments: &[String],
) -> Command {
    let mut command = Command::new("docker");
    command
        .args(["compose", "--project-name", project, "--project-directory"])
        .arg(context)
        .args(["--env-file", "/dev/null", "--file"])
        .arg(flattened)
        .args(arguments)
        .stdin(Stdio::null())
        .env_clear()
        .env("COMPOSE_DISABLE_ENV_FILE", "1");
    // Existing provider endpoint/authentication/tool custody only. Neither task
    // credentials nor the host's platform default fill unresolved Compose input.
    for name in [
        "PATH",
        "HOME",
        "USER",
        "DOCKER_CONFIG",
        "DOCKER_HOST",
        "DOCKER_CONTEXT",
        "DOCKER_TLS_VERIFY",
        "DOCKER_CERT_PATH",
        "DOCKER_API_VERSION",
        "DOCKER_CUSTOM_HEADERS",
        "DOCKER_BUILDKIT",
        "BUILDX_BUILDER",
        "BUILDX_CONFIG",
        "BUILDKIT_HOST",
        "COMPOSE_BAKE",
        "XDG_RUNTIME_DIR",
        "SSH_AUTH_SOCK",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "no_proxy",
    ] {
        if let Some(value) = std::env::var_os(name) {
            command.env(name, value);
        }
    }
    if let Some(platform) = environment.get("DOCKER_DEFAULT_PLATFORM") {
        command.env("DOCKER_DEFAULT_PLATFORM", platform);
    }
    command
}

fn shares_main_image(name: &str, service: &Value, reference: &str) -> bool {
    name == "main" || service.get("image").and_then(Value::as_str) == Some(reference)
}

fn is_selected_image_pull_service(name: &str, service: &Value, reference: &str) -> bool {
    shares_main_image(name, service, reference)
        && service
            .get("image")
            .and_then(Value::as_str)
            .is_some_and(|image| !image.is_empty())
        && service.get("provider").is_none_or(Value::is_null)
}

fn selected_image_pull_services(
    config: &Value,
    reference: &str,
    is_present: bool,
    refresh_after_ns: &BTreeMap<String, i64>,
    mut refresh_due: impl FnMut(i64) -> Result<bool, EvalExecutionError>,
) -> Result<Vec<String>, EvalExecutionError> {
    let services = config
        .get("services")
        .and_then(Value::as_object)
        .ok_or_else(refused)?;
    let mut selected = Vec::new();
    for (name, service) in services {
        if !is_selected_image_pull_service(name, service, reference) {
            continue;
        }
        let policy = service
            .get("pull_policy")
            .and_then(Value::as_str)
            .unwrap_or("");
        let required = if refresh_duration_input(policy).is_some() {
            let delay = refresh_after_ns.get(name).ok_or_else(refused)?;
            !is_present || refresh_due(*delay)?
        } else {
            needs_main_pull(policy, is_present)
        };
        // Do not short-circuit service validation after another peer selected a
        // pull: oracle pullRequiredImages resolves every service before effects.
        if required {
            selected.push(name.clone());
        }
    }
    selected.sort();
    Ok(selected)
}

fn refresh_duration_input(policy: &str) -> Option<&str> {
    match policy {
        "daily" => Some("24h"),
        "weekly" => Some("168h"),
        _ => policy.strip_prefix("every_"),
    }
}

// Only parses time.Duration.String JSON returned by actual Compose, never the
// authored str2duration language. Preserve exact signed nanoseconds; no floats,
// saturation or replacement of accepted zero/negative intervals.
fn canonical_duration_ns(mut text: &str) -> Result<i64, EvalExecutionError> {
    let sign = if let Some(rest) = text.strip_prefix('-') {
        text = rest;
        -1_i128
    } else {
        1_i128
    };
    if text.is_empty() {
        return Err(refused());
    }
    let mut total = 0_i128;
    let mut previous_unit = i128::MAX;
    while !text.is_empty() {
        let end = text
            .bytes()
            .take_while(|byte| byte.is_ascii_digit() || *byte == b'.')
            .count();
        let number = &text[..end];
        text = &text[end..];
        let (suffix, unit) = [
            ("ns", 1_i128),
            ("µs", 1_000),
            ("ms", 1_000_000),
            ("s", 1_000_000_000),
            ("m", 60_000_000_000),
            ("h", 3_600_000_000_000),
        ]
        .into_iter()
        .find(|(suffix, _)| text.starts_with(*suffix))
        .ok_or_else(refused)?;
        if unit >= previous_unit {
            return Err(refused());
        }
        previous_unit = unit;
        text = &text[suffix.len()..];
        let (whole, fraction) = number
            .split_once('.')
            .map_or((number, None), |(whole, fraction)| (whole, Some(fraction)));
        let mut value = whole
            .parse::<i128>()
            .map_err(|_| refused())?
            .checked_mul(unit)
            .ok_or_else(refused)?;
        if let Some(fraction) = fraction {
            if !text.is_empty()
                || fraction.is_empty()
                || fraction.len() > 9
                || unit >= 60_000_000_000
            {
                return Err(refused());
            }
            let denominator = 10_i128.pow(fraction.len() as u32);
            let numerator = fraction
                .parse::<i128>()
                .map_err(|_| refused())?
                .checked_mul(unit)
                .ok_or_else(refused)?;
            if numerator % denominator != 0 {
                return Err(refused());
            }
            value = value
                .checked_add(numerator / denominator)
                .ok_or_else(refused)?;
        }
        total = total.checked_add(value).ok_or_else(refused)?;
    }
    i64::try_from(total.checked_mul(sign).ok_or_else(refused)?).map_err(|_| refused())
}

fn refresh_is_due(now_ns: i128, tagged_ns: i128, delay_ns: i64) -> bool {
    // Compose v2.40.3 pull.go:373-378: strict After, not >=. A zero
    // LastTagTime is year one; keeping signed epoch seconds preserves that age.
    now_ns > tagged_ns + i128::from(delay_ns)
}

fn needs_main_pull(policy: &str, is_present: bool) -> bool {
    match policy {
        "always" => true,
        "never" | "build" => false,
        // GetPullPolicy defaults all other values to missing. Unlike the
        // separate `compose pull` command, up has no latest-tag exception.
        _ => !is_present,
    }
}

fn image_build_services(
    config: &Value,
    reference: &str,
    is_present: bool,
    project: &str,
) -> Vec<String> {
    let Some(services) = config.get("services").and_then(Value::as_object) else {
        return Vec::new();
    };
    let mut selected = Vec::new();
    for (name, service) in services {
        let owns_image = name == "main"
            || super::compose_cache::image_key(project, name, service).as_deref()
                == Some(reference);
        let has_build = service.get("build").is_some_and(Value::is_object);
        let forces_build = service.get("pull_policy").and_then(Value::as_str) == Some("build");
        if owns_image && has_build && (!is_present || forces_build) {
            selected.push(name.clone());
        }
    }
    selected.sort();
    selected
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_failed_compose_build_is_an_environment_build_failure_not_a_refusal() {
        // `docker compose build` exiting non-zero is the task's own build
        // failing. Reporting it as `UnsupportedEnforcement` (what `refused()`
        // produces) tells the operator aiperf cannot run Compose tasks at all
        // and leaves the trial with no `EnvironmentBuildFailed` cause.
        let stderr = b"Dockerfile:4 RUN make\nmake: *** [all] Error 2\n";
        compose_build_exit(true, stderr).expect("a successful compose build is not an error");
        let error = compose_build_exit(false, stderr).expect_err("a failed compose build errs");
        assert!(
            !matches!(error, EvalExecutionError::UnsupportedEnforcement(_)),
            "a failed task build is not an unsupported-enforcement refusal: {error}"
        );
        assert_eq!(
            error.classified_trial_cause(),
            Some(crate::model::report::vocabulary::CauseCode::EnvironmentBuildFailed),
            "a failed compose build must classify as an environment build failure"
        );
    }

    #[test]
    fn a_failed_compose_build_keeps_its_stderr_as_the_task_private_diagnostic() {
        // The classifier persists the detail it is handed as the trial's
        // task-private diagnostic. Handing it a constant label instead of the
        // bounded stderr capture writes a provision diagnostic with no
        // evidence in it, unlike the plain-Dockerfile build path.
        let stderr = b"step 3/5 failed: COMPOSE-BUILD-EVIDENCE missing header\n";
        let error = compose_build_exit(false, stderr).expect_err("a failed compose build errs");
        let EvalExecutionError::ClassifiedTrial(classified) = &error else {
            panic!("a failed compose build classifies as a typed trial failure: {error}");
        };
        let diagnostic = classified
            .task_private_diagnostic()
            .expect("the failed build's bounded stderr is retained");
        assert!(
            diagnostic.contains("COMPOSE-BUILD-EVIDENCE"),
            "the diagnostic carries the build's own stderr: {diagnostic}"
        );
        assert_ne!(diagnostic.trim(), "Compose image preparation");
    }

    /// The retained diagnostic is redacted over the whole capture and bounded,
    /// and an empty capture still yields a content-free build diagnostic rather
    /// than leaking or panicking.
    #[test]
    fn compose_build_diagnostic_is_private_redacted_and_bounded() {
        for diagnostic in [
            Vec::new(),
            format!(
                "Authorization: Bearer COMPOSE_PRIVATE_TOKEN\n{}",
                "x".repeat(5000)
            )
            .into_bytes(),
        ] {
            let error = compose_build_exit(false, &diagnostic).unwrap_err();
            assert!(!format!("{error:?}").contains("COMPOSE_PRIVATE_TOKEN"));
            let EvalExecutionError::ClassifiedTrial(failure) = error else {
                panic!("build must be classified");
            };
            let retained = failure
                .task_private_diagnostic()
                .expect("a failed build always carries a diagnostic");
            assert!(retained.len() <= 4096, "bounded: {retained:?}");
            assert!(!retained.contains("COMPOSE_PRIVATE_TOKEN"));
            if diagnostic.is_empty() {
                assert!(retained.contains("<empty>"), "{retained:?}");
            }
        }
    }

    #[test]
    fn a_failed_compose_pull_is_a_pull_refusal_not_an_environment_build_failure() {
        // `docker compose pull` shares the Compose invocation with the build,
        // but a failed pull ran no build: like the plain-Docker pull path it
        // is a content-free pull refusal, never "environment build failed".
        let stderr = b"Error response from daemon: manifest unknown\n";
        compose_pull_exit(true, stderr).expect("a successful compose pull is not an error");
        let error = compose_pull_exit(false, stderr).expect_err("a failed compose pull errs");
        assert_eq!(
            error,
            EvalExecutionError::UnsupportedEnforcement("Compose image pull failed")
        );
        assert_eq!(
            error.classified_trial_cause(),
            None,
            "a failed pull must not classify as an environment build failure"
        );
        // The refusal names the pull, never a build, and a registry rate limit
        // keeps its typed retry hint exactly as the plain-Docker pull path does.
        let error = compose_pull_exit(false, b"registry image not found").unwrap_err();
        assert!(error.to_string().contains("image pull failed"), "{error}");
        assert!(!error.to_string().contains("build failed"), "{error}");
        assert!(matches!(
            compose_pull_exit(
                false,
                b"Error response from daemon: toomanyrequests: registry pull rate limit"
            ),
            Err(EvalExecutionError::RegistryRateLimited { .. })
        ));
    }

    #[test]
    fn unnamed_main_reference_uses_host_authority_not_helper_compatibility_settings() {
        let mut config = serde_json::json!({"name":"authored-name", "services":{
            "main":{"build":{"context":"."}, "environment":{"COMPOSE_COMPATIBILITY":"1"}}
        }});
        let original = config.clone();
        assert_eq!(
            host_main_image_reference(&config, "fixture").unwrap(),
            "fixture-main"
        );
        assert_eq!(config, original);
        assert!(config["services"]["main"].get("image").is_none());
        config["services"]["main"]["image"] = "explicit_checker:fixed".into();
        assert_eq!(
            host_main_image_reference(&config, "fixture").unwrap(),
            "explicit_checker:fixed"
        );
        config["services"]["main"]["image"] = "${RESOLVED_LITERAL}".into();
        assert_eq!(
            host_main_image_reference(&config, "fixture").unwrap(),
            "${RESOLVED_LITERAL}"
        );
    }

    #[test]
    fn unnamed_build_peer_is_selected_by_the_actual_default_image_key_without_becoming_pullable() {
        let config = serde_json::json!({"services": {
            "main": {"image":"fixture-peer"},
            "peer": {"build":{"context":"."}}
        }});
        assert_eq!(
            image_build_services(&config, "fixture-peer", false, "fixture"),
            ["peer"]
        );
        assert!(image_build_services(&config, "fixture-peer", true, "fixture").is_empty());
        assert!(!is_selected_image_pull_service(
            "peer",
            &config["services"]["peer"],
            "fixture-peer"
        ));
    }

    #[test]
    fn selected_main_platform_uses_own_raw_authority_not_peer_or_host_default() {
        let mut config = serde_json::json!({"services": {
            "main": {"image":"checker", "platform":"linux/amd64"},
            "z-peer": {"image":"checker", "platform":"linux/arm64/v8"},
        }});
        let mut environment =
            BTreeMap::from([("DOCKER_DEFAULT_PLATFORM".into(), "aarch64".into())]);
        assert_eq!(
            main_platform_argument(&config, &environment).unwrap(),
            "linux/amd64"
        );
        config["services"]["main"]["platform"] = "".into();
        assert_eq!(
            main_platform_argument(&config, &environment).unwrap(),
            "aarch64",
            "raw alias belongs to actual Docker parser"
        );
        environment.insert("DOCKER_DEFAULT_PLATFORM".into(), "".into());
        assert_eq!(main_platform_argument(&config, &environment).unwrap(), "");
        environment.clear();
        assert_eq!(
            main_platform_argument(&config, &environment).unwrap(),
            "",
            "no ambient host fallback"
        );
        config["services"]["main"]["platform"] = 7.into();
        assert!(main_platform_argument(&config, &environment).is_err());
    }

    #[test]
    fn selected_peer_pulls_reach_distinct_real_command_boundaries() {
        let config = serde_json::json!({"services": {
            "main": {"image": "checker", "pull_policy": "always", "platform": "linux/amd64"},
            "z-peer": {"image": "checker", "pull_policy": "always", "platform": "linux/arm64/v8"},
        }});
        let selected = selected_image_pull_services(
            &config,
            "checker",
            true,
            &BTreeMap::new(),
            |_| -> Result<bool, EvalExecutionError> { panic!("not a refresh policy") },
        )
        .unwrap();
        for (service, expected_service) in selected.iter().zip(["main", "z-peer"]) {
            let arguments = compose_pull_arguments(service);
            let command = compose_command(
                "owned-project",
                Path::new("/owned/context"),
                Path::new("/private/flat.json"),
                &BTreeMap::from([("DOCKER_DEFAULT_PLATFORM".into(), "linux/arm64/v8".into())]),
                &arguments,
            );
            assert_eq!(command.get_program(), "docker");
            let argv: Vec<_> = command
                .get_args()
                .map(|value| value.to_str().unwrap())
                .collect();
            assert_eq!(
                argv,
                [
                    "compose",
                    "--project-name",
                    "owned-project",
                    "--project-directory",
                    "/owned/context",
                    "--env-file",
                    "/dev/null",
                    "--file",
                    "/private/flat.json",
                    "pull",
                    "--policy",
                    "always",
                    "--",
                    expected_service,
                ]
            );
            assert_eq!(
                command
                    .get_envs()
                    .find(|(name, _)| *name == "DOCKER_DEFAULT_PLATFORM")
                    .unwrap()
                    .1,
                Some(std::ffi::OsStr::new("linux/arm64/v8"))
            );
        }
        assert_eq!(selected.len(), 2, "not one coalesced multi-service pull");
        for value in [None, Some("")] {
            let environment = value.map_or_else(BTreeMap::new, |value| {
                BTreeMap::from([("DOCKER_DEFAULT_PLATFORM".into(), value.into())])
            });
            let command = compose_command(
                "owned-project",
                Path::new("/owned/context"),
                Path::new("/private/flat.json"),
                &environment,
                &compose_pull_arguments("main"),
            );
            assert_eq!(
                command
                    .get_envs()
                    .find(|(name, _)| *name == "DOCKER_DEFAULT_PLATFORM")
                    .and_then(|(_, value)| value)
                    .map(|value| value.to_str().unwrap()),
                value
            );
        }
    }

    #[test]
    fn flattened_main_policy_matches_up_not_explicit_pull_latest_rules() {
        for is_present in [false, true] {
            assert!(needs_main_pull("always", is_present));
            assert!(!needs_main_pull("never", is_present));
            assert!(!needs_main_pull("build", is_present));
            for policy in ["", "missing", "if_not_present", "refresh", "otherwise"] {
                assert_eq!(needs_main_pull(policy, is_present), !is_present, "{policy}");
                assert!(refresh_duration_input(policy).is_none());
            }
        }
        for policy in ["daily", "weekly", "every_1w2d3h4m5s"] {
            assert!(
                refresh_duration_input(policy).is_some(),
                "refresh age must be resolved before immutable promotion"
            );
        }
    }

    #[test]
    fn same_image_peer_policies_can_require_pull_before_selected_main_build() {
        let mut config = serde_json::json!({"services": {
            "main": {"image": "checker", "pull_policy": "never", "build": {"context": "."}},
            "peer": {"image": "checker", "pull_policy": "always"},
            "unrelated": {"image": "other", "pull_policy": "always"},
        }});
        let refresh = BTreeMap::new();
        let no_refresh = |_| -> Result<bool, EvalExecutionError> { panic!("no refresh service") };
        assert_eq!(
            selected_image_pull_services(&config, "checker", true, &refresh, no_refresh).unwrap(),
            ["peer"]
        );
        assert!(image_build_services(&config, "checker", true, "fixture").is_empty());
        config["services"]["peer"]["pull_policy"] = "missing".into();
        assert!(
            selected_image_pull_services(&config, "checker", true, &refresh, no_refresh)
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            selected_image_pull_services(&config, "checker", false, &refresh, no_refresh).unwrap(),
            ["peer"]
        );
        config["services"]["peer"]["pull_policy"] = "never".into();
        assert!(
            selected_image_pull_services(&config, "checker", false, &refresh, no_refresh)
                .unwrap()
                .is_empty()
        );
        config["services"]["peer"]["provider"] = serde_json::json!({"type": "external"});
        config["services"]["peer"]["pull_policy"] = "always".into();
        assert!(
            selected_image_pull_services(&config, "checker", true, &refresh, no_refresh)
                .unwrap()
                .is_empty()
        );
        config["services"]["peer"]
            .as_object_mut()
            .unwrap()
            .remove("provider");
        config["services"]["main"]["pull_policy"] = "always".into();
        config["services"]["main"]["platform"] = "linux/amd64".into();
        config["services"]["peer"]["platform"] = "linux/arm64/v8".into();
        assert_eq!(
            selected_image_pull_services(&config, "checker", true, &refresh, no_refresh).unwrap(),
            ["main", "peer"],
            "same reference with heterogeneous platform requests must not coalesce"
        );
    }

    #[test]
    fn same_image_refresh_peers_are_normalized_and_evaluated_before_any_pull() {
        let config = serde_json::json!({"services": {
            "main": {"image": "checker", "pull_policy": "never"},
            "peer": {"image": "checker", "pull_policy": "daily"},
            "weekly": {"image": "checker", "pull_policy": "weekly"},
        }});
        let refresh = BTreeMap::from([("peer".into(), 10), ("weekly".into(), 20)]);
        let mut seen = Vec::new();
        assert_eq!(
            selected_image_pull_services(&config, "checker", true, &refresh, |delay| {
                seen.push(delay);
                Ok(refresh_is_due(100, 85, delay))
            })
            .unwrap(),
            ["peer"]
        );
        assert_eq!(seen.len(), 2, "all peer policies evaluated before effects");
        assert!(
            selected_image_pull_services(&config, "checker", true, &refresh, |delay| Ok(
                refresh_is_due(90, 85, delay)
            ))
            .unwrap()
            .is_empty()
        );
        assert_eq!(
            selected_image_pull_services(&config, "checker", false, &refresh, |_| panic!(
                "absent image needs no timestamp query"
            ))
            .unwrap(),
            ["peer", "weekly"]
        );
        let mut forced = config;
        forced["services"]["main"]["pull_policy"] = "always".into();
        assert!(
            selected_image_pull_services(&forced, "checker", true, &refresh, |_| Err(refused()))
                .is_err()
        );
    }

    #[test]
    fn refresh_uses_actual_duration_wire_and_preserves_signed_nanoseconds() {
        // Oracle parser: compose-go v2.9.1 Duration.DecodeMapstructure and
        // GetPullPolicy both call str2duration v2.1.0. Supplemental daemon-free
        // Compose 5.5.1 config probe recorded these exact JSON wire values.
        for (wire, expected) in [
            ("0s", 0_i64),
            ("-1ns", -1),
            ("1.5µs", 1_500),
            ("-1.5µs", -1_500),
            ("1h30m0s", 5_400_000_000_000),
            ("219h4m5s", 788_645_000_000_000),
            ("2562047h47m16.854775807s", i64::MAX),
            ("-2562047h47m16.854775807s", -i64::MAX),
        ] {
            assert_eq!(canonical_duration_ns(wire).unwrap(), expected, "{wire}");
        }
        for not_canonical in [
            "1w",
            "+1s",
            "1.5h",
            "",
            "1s1h",
            "0.0000000001s",
            "2562047h47m16.854775808s",
        ] {
            assert!(
                canonical_duration_ns(not_canonical).is_err(),
                "{not_canonical}"
            );
        }
        assert_eq!(refresh_duration_input("daily"), Some("24h"));
        assert_eq!(refresh_duration_input("weekly"), Some("168h"));
        assert_eq!(
            refresh_duration_input("every_1w2d3h4m5s"),
            Some("1w2d3h4m5s")
        );
        assert_eq!(refresh_duration_input("every_-1ns"), Some("-1ns"));
        assert_eq!(
            refresh_duration_input("every_"),
            Some(""),
            "actual Compose owns authored parser errors"
        );
        assert!(
            refresh_duration_input("refresh").is_none(),
            "GetPullPolicy defaults this literal to missing"
        );
    }

    #[test]
    fn refresh_age_matches_strict_after_without_clamping_zero_or_negative() {
        // Compose v2.40.3 mustPull: absent image always pulls; present image
        // compares Now.After(LastTagTime.Add(duration)) with strict inequality.
        for (tag, delay, expected) in [
            (None, 20, true),
            (Some(80), 20, false),
            (Some(79), 20, true),
            (Some(99), 20, false),
            (Some(100), 0, false),
            (Some(99), 0, true),
            (Some(100), -1, true),
            (Some(101), -1, false),
            (Some(-62_135_596_800_000_000_000), i64::MAX, true),
        ] {
            let due = tag.is_none_or(|tag| refresh_is_due(100, tag, delay));
            assert_eq!(due, expected, "tag={tag:?} delay={delay}");
        }
        // No u64 conversion, saturation or overflow across signed time bounds.
        assert!(!refresh_is_due(
            i128::from(i64::MAX),
            i128::from(i64::MAX),
            i64::MAX
        ));
        assert!(refresh_is_due(
            i128::from(i64::MAX),
            i128::from(i64::MIN),
            i64::MAX
        ));
    }

    #[test]
    fn lazy_build_producers_retain_same_image_peers_but_skip_unrelated_cached_services() {
        let config = serde_json::json!({"services": {
            "main": {"image": "checker", "build": {"context": "."}},
            "same-image": {"image": "checker", "build": {"context": "peer"}},
            "unrelated": {"image": "sidecar", "build": {"context": "other"}},
        }});
        assert_eq!(
            image_build_services(&config, "checker", false, "fixture"),
            ["main", "same-image"]
        );
        assert!(image_build_services(&config, "checker", true, "fixture").is_empty());
        let mut forced = config.clone();
        forced["services"]["main"]["pull_policy"] = "build".into();
        assert_eq!(
            image_build_services(&forced, "checker", true, "fixture"),
            ["main"]
        );
        forced["services"]["main"]
            .as_object_mut()
            .unwrap()
            .remove("build");
        assert!(image_build_services(&forced, "checker", true, "fixture").is_empty());
        assert_eq!(
            image_build_services(&forced, "checker", false, "fixture"),
            ["same-image"]
        );
        forced["services"]
            .as_object_mut()
            .unwrap()
            .remove("same-image");
        assert!(
            image_build_services(&forced, "checker", false, "fixture").is_empty(),
            "build policy invents no Dockerfile context"
        );
    }

    #[test]
    fn flattened_build_inputs_keep_private_multiline_empty_and_unset_distinct() {
        let source = tempfile::tempdir().unwrap();
        let remote = tempfile::tempdir().unwrap();
        fs::create_dir(source.path().join("tests")).unwrap();
        fs::write(source.path().join("tests/Dockerfile"), "FROM scratch\n").unwrap();
        fs::write(remote.path().join("included.Dockerfile"), "FROM scratch\n").unwrap();
        let mut config = serde_json::json!({
            "services": {"main": {"image": "checker", "environment": {"UNSET": null}, "build": {
                "context": format!("{HELPER_SOURCE}/tests"), "dockerfile": "Dockerfile",
                "args": {"MULTILINE": null, "EMPTY": null, "UNSET": null},
                "additional_contexts": {"remote": HELPER_CACHE},
            }}},
            "secrets": {"private": {"environment": "MULTILINE"}, "empty": {"environment": "EMPTY"}},
        });
        let values = BTreeMap::from([
            ("MULTILINE".into(), "line one\nline two=$literal\n".into()),
            ("EMPTY".into(), String::new()),
        ]);
        assert_eq!(
            export_environment_names(&config),
            BTreeSet::from(["MULTILINE".into(), "EMPTY".into(), "UNSET".into(),])
        );
        let (has_build, files) = rewrite_config(
            &mut config,
            source.path(),
            &source.path().join("tests"),
            remote.path(),
            &values,
        )
        .unwrap();
        assert!(has_build);
        assert_eq!(
            config
                .pointer("/services/main/build/args/MULTILINE")
                .unwrap(),
            &Value::String(values["MULTILINE"].clone())
        );
        assert_eq!(
            config.pointer("/services/main/build/args/EMPTY").unwrap(),
            ""
        );
        assert!(config.pointer("/services/main/build/args/UNSET").is_none());
        assert!(config.pointer("/services/main/environment/UNSET").is_none());
        assert_eq!(
            config
                .pointer("/services/main/build/additional_contexts/remote")
                .unwrap(),
            remote.path().to_str().unwrap()
        );
        assert_eq!(files.len(), 2);
        let secret_path = config
            .pointer("/secrets/private/file")
            .unwrap()
            .as_str()
            .unwrap();
        assert_eq!(
            fs::read(secret_path).unwrap(),
            values["MULTILINE"].as_bytes()
        );
        assert!(
            !serde_json::to_string(&config)
                .unwrap()
                .contains("environment\":\"MULTILINE")
        );
    }

    #[test]
    fn local_build_inputs_cannot_escape_retained_or_exported_source() {
        let source = tempfile::tempdir().unwrap();
        let remote = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink(outside.path(), source.path().join("escape")).unwrap();
        for path in [
            "/etc/passwd".to_owned(),
            format!("{HELPER_SOURCE}/escape/private"),
            format!("{HELPER_SOURCE}/missing/../../outside"),
        ] {
            let mut value = Value::String(path);
            assert!(
                rewrite_local_path(&mut value, source.path(), source.path(), remote.path())
                    .is_err()
            );
        }
        let mut actual_cache = Value::String(format!("{HELPER_CACHE}/included.Dockerfile"));
        rewrite_local_path(
            &mut actual_cache,
            source.path(),
            source.path(),
            remote.path(),
        )
        .unwrap();
        assert_eq!(
            actual_cache.as_str().unwrap(),
            remote.path().join("included.Dockerfile").to_str().unwrap()
        );
        let mut public_remote = Value::String("https://example.invalid/context.git".into());
        rewrite_local_path(
            &mut public_remote,
            source.path(),
            source.path(),
            remote.path(),
        )
        .unwrap();
        assert_eq!(public_remote, "https://example.invalid/context.git");
    }

    #[test]
    fn resolved_literals_remain_literals_across_actual_compose_reload() {
        let mut resolved = serde_json::json!({"value": "first\n$not_interpolation\n", "empty": ""});
        escape_resolved_literals(&mut resolved);
        assert_eq!(resolved["value"], "first\n$$not_interpolation\n");
        assert_eq!(resolved["empty"], "");
        let script = helper_script(&BTreeMap::from([("VALUE".into(), "a'b\n$private".into())]));
        let script = String::from_utf8(script).unwrap();
        assert!(script.starts_with("#!/bin/sh\nexec /usr/bin/env -i"));
        assert!(script.contains("'VALUE=a'\"'\"'b\n$private'"));
        assert!(script.ends_with(" /usr/local/bin/docker compose \"$@\"\n"));
    }
}
