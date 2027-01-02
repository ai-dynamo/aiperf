// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! The Docker CLI runtime: trait implementations, spawners, and the fence reaper.

use crate::execution::contracts::adapter_supervision::{
    AdapterProcess, AdapterSpawnRequest, AdapterSpawnTransaction, AdapterSpawner,
    AdapterSupervisionError, NativeGraphAdapterAuthorization,
};

use super::*;
use crate::docker::MAX_DOCKER_COMMAND_OUTPUT_BYTES;
use crate::docker::networks::{
    PUBLIC_NETWORK_ENSURE_BOUND, PUBLIC_NETWORK_LEASE, ensure_public_network_with,
};
use crate::model::wire::plan::ProviderCapabilities;

pub struct DockerCliRuntime {
    pub(super) clock: Rc<dyn Clock>,
    pub(super) native_graph_model_secrets: Option<BTreeMap<ModelSecretId, super::super::EnvName>>,
    /// The image pool's operator-shutdown source, observed by this runtime's
    /// bounded synchronous pumps. Absent on every non-pool path: those
    /// behaviors are unchanged.
    pub(super) cancellation: Option<RunCancellation>,
    /// The owning worker's run label, stamped on helper containers (the
    /// daemon storage probe) so the run-label sweep backstops them. Absent
    /// when no sweep owns this runtime.
    pub(super) run_label: Option<String>,
}

impl DockerCliRuntime {
    /// Constructs the host Docker CLI provider for the agent environment
    /// factory. Agent environments never resolve model secrets, so the
    /// NativeGraph model-secret binding is absent by construction.
    pub fn agent_environment_runtime(clock: Rc<dyn Clock>) -> Self {
        Self {
            clock,
            native_graph_model_secrets: None,
            cancellation: None,
            run_label: None,
        }
    }

    /// Binds the pool's operator-shutdown source so this runtime's bounded
    /// pumps stop promptly instead of waiting out stage-length deadlines.
    pub fn with_cancellation(mut self, cancellation: Option<RunCancellation>) -> Self {
        self.cancellation = cancellation;
        self
    }

    /// Stamps the owning worker's run label on helper containers so the
    /// run-label sweep backstops them.
    pub fn with_run_label(mut self, run_label: Option<String>) -> Self {
        self.run_label = run_label;
        self
    }

    /// The actual `docker build --quiet` process behind
    /// [`DockerRuntime::build_image_id`], behind the per-tag singleflight.
    /// There is deliberately no tag-exists adoption: a local image behind the
    /// content-addressed tag proves nothing about provenance (a retagged or
    /// contaminated image would otherwise be frozen against the tag), and an
    /// identical-context `docker build` is already daemon-cache-fast.
    fn build_image_id_process(
        &self,
        arguments: &[String],
        request: &DockerBuildRequest,
    ) -> Result<String, EvalExecutionError> {
        let mut arguments = arguments.to_vec();
        arguments.insert(1, "--quiet".to_owned());
        // Every Harbor task build path binds the authored
        // `[environment].build_timeout_sec` or Harbor's default into the
        // request; the same Harbor default is
        // the backstop for a deadline-less request, not a wider fixed cap.
        let deadline = request
            .deadline()
            .unwrap_or(HarborTaskPackage::DEFAULT_ENVIRONMENT_BUILD_TIMEOUT);
        let mut output = Vec::new();
        // The build pump retains the TAIL of stderr: the builder's failure
        // summary ends the stream, and leading progress bytes are noise.
        let (status, diagnostic) = docker_output_stream_bounded_tail(
            self.clock.clone(),
            &arguments,
            "task environment build",
            EvalExecutionPhase::CollectionHook,
            deadline,
            &mut output,
            96,
            "docker",
            self.cancellation.as_ref(),
        )?;
        if !status.success() {
            if let Some(error) = super::daemon_storage::registry_rate_limit(&diagnostic) {
                return Err(error);
            }
            let detail = docker_build_failure_detail(&diagnostic);
            // The bounded redacted detail is task-private stderr: it rides the
            // typed error through the freeze boundary to the classification
            // seam, which re-bounds/re-redacts it into the task-private
            // diagnostic channel. Logs and shared records record the refusal
            // fact and the content-free reason, never the content.
            tracing::debug!("task environment build refused; detail rides the typed error");
            return Err(EvalExecutionError::ProcessFailure(detail));
        }
        parse_docker_quiet_build_id(&output)
    }
}

struct SelectedImageProbeCustody<'a> {
    runtime: &'a DockerCliRuntime,
    name: String,
    is_released: bool,
}

impl SelectedImageProbeCustody<'_> {
    fn release(&mut self) -> Result<(), EvalExecutionError> {
        // The existing late-create compensation observes settled absence and
        // removes anonymous image VOLUMEs too. Cancellation never skips custody.
        compensate_late_docker_create(
            self.runtime.clock.clone(),
            &self.name,
            Duration::from_secs(30),
        )?;
        self.is_released = true;
        Ok(())
    }
}

impl Drop for SelectedImageProbeCustody<'_> {
    fn drop(&mut self) {
        if !self.is_released {
            let _ = self.release();
        }
    }
}

fn selected_image_probe_arguments(name: &str, image: &str, platform: &str) -> Vec<String> {
    vec![
        "create".into(),
        "--name".into(),
        name.into(),
        "--pull=never".into(),
        "--network=none".into(),
        "--no-healthcheck".into(),
        "--cap-drop=ALL".into(),
        "--security-opt=no-new-privileges".into(),
        "--platform".into(),
        platform.into(),
        "--entrypoint".into(),
        "/__aiperf_metadata_probe_never_started__".into(),
        image.into(),
        "metadata-only".into(),
    ]
}

const SELECTED_IMAGE_INSPECT_FORMAT: &str = r#"{"Id":{{json .Id}},"Image":{{json .Image}},"State":{"Running":{{json .State.Running}},"Status":{{json .State.Status}}},"Config":{"WorkingDir":{{json .Config.WorkingDir}}}}"#;
/// The `docker image inspect --format` template behind every local image
/// identity read. `Variant` is requested explicitly: the daemon reports it,
/// and publication refuses a variant-bearing image before it pushes, so a
/// template that omits it would silently disable that guard.
const LOCAL_IMAGE_IDENTITY_FORMAT: &str = r#"{"Id":{{json .Id}},"Os":{{json .Os}},"Architecture":{{json .Architecture}},"Variant":{{json (index . "Variant")}}}"#;

const SELECTED_IMAGE_DESCRIPTOR_FORMAT: &str = r#"{{if .ImageManifestDescriptor}}{"digest":{{json .ImageManifestDescriptor.Digest}},"platform":{{with .ImageManifestDescriptor.Platform}}{"os":{{json .OS}},"architecture":{{json .Architecture}}{{if .Variant}},"variant":{{json .Variant}}{{end}}}{{else}}null{{end}}}{{else}}null{{end}}"#;

fn unavailable_selected_descriptor(diagnostic: &[u8], output: &[u8]) -> bool {
    // Only the CLI's exact missing optional template field is capability
    // absence. Missing containers, transport/auth failures, malformed metadata
    // and cancellation never pass through this exception.
    output.is_empty()
        && diagnostic.starts_with(b"template parsing error: template:")
        && diagnostic
            .windows(b"can't evaluate field ImageManifestDescriptor in type ".len())
            .any(|part| part == b"can't evaluate field ImageManifestDescriptor in type ")
}

fn observe_selected_image_with(
    clock: &dyn Clock,
    name: &str,
    image: &str,
    platform: &str,
    deadline: Duration,
    mut create: impl FnMut(Vec<String>, Duration) -> Result<Vec<u8>, EvalExecutionError>,
    mut inspect: impl FnMut(&str, Duration) -> Result<Vec<u8>, EvalExecutionError>,
) -> Result<crate::execution::contracts::execution::DockerImageSelection, EvalExecutionError> {
    let refused =
        || EvalExecutionError::UnsupportedEnforcement("Docker selected image observation");
    let started = clock.now_ns();
    let remaining = || {
        let elapsed = Duration::from_nanos(
            u64::try_from(clock.now_ns().saturating_sub(started)).unwrap_or(0),
        );
        let remaining = deadline.saturating_sub(elapsed);
        if remaining.is_zero() {
            Err(EvalExecutionError::Timeout {
                phase: EvalExecutionPhase::CollectionHook,
                timeout: deadline,
            })
        } else {
            Ok(remaining)
        }
    };
    let created = create(
        selected_image_probe_arguments(name, image, platform),
        remaining()?,
    )?;
    let created = std::str::from_utf8(&created).map_err(|_| refused())?.trim();
    if !crate::model::wire::image::is_sha256_hex(created) {
        return Err(refused());
    }
    let observed = inspect(created, remaining()?)?;
    if observed.len() > crate::model::wire::image::MAX_REGISTRY_METADATA_BYTES {
        return Err(refused());
    }
    let document: serde_json::Value = serde_json::from_slice(&observed).map_err(|_| refused())?;
    if document.get("Id").and_then(serde_json::Value::as_str) != Some(created) {
        return Err(refused());
    }
    let selected = crate::execution::contracts::execution::parse_docker_stopped_image_selection(
        image, platform, &observed,
    )?;
    remaining()?;
    Ok(selected)
}

impl DockerCliRuntime {
    fn selected_manifest_descriptor(
        &self,
        container: &str,
        deadline: Duration,
    ) -> Result<Option<serde_json::Value>, EvalExecutionError> {
        let labels = bounded_docker_labels!("selected image manifest observation");
        let mut output = Vec::new();
        let (status, diagnostic) = docker_output_stream_bounded(
            self.clock.clone(),
            &[
                "container".into(),
                "inspect".into(),
                "--format".into(),
                SELECTED_IMAGE_DESCRIPTOR_FORMAT.into(),
                container.into(),
            ],
            labels.base,
            EvalExecutionPhase::CollectionHook,
            deadline,
            &mut output,
            crate::model::wire::image::MAX_REGISTRY_METADATA_BYTES,
            "docker",
            self.cancellation.as_ref(),
        )?;
        if !status.success() && unavailable_selected_descriptor(&diagnostic, &output) {
            return Ok(None);
        }
        let output = labels.finish(Ok(status), output)?;
        let descriptor: serde_json::Value = serde_json::from_slice(&output).map_err(|_| {
            EvalExecutionError::UnsupportedEnforcement("Docker selected manifest observation")
        })?;
        if descriptor.is_null() {
            Ok(None)
        } else {
            Ok(Some(descriptor))
        }
    }
}

fn validate_image_selector(image: &str) -> Result<(), EvalExecutionError> {
    if image.is_empty()
        || image.starts_with('-')
        || image
            .chars()
            .any(|value| value.is_control() || value.is_whitespace())
    {
        return Err(EvalExecutionError::InvalidRecipe("Docker image selector"));
    }
    Ok(())
}

/// A pull platform is exactly one `os/architecture` pair in the lowercase
/// alphabet `freeze_docker_image_identity` admits for the same argument;
/// anything else is never passed to the CLI as a flag value.
fn validate_pull_platform(platform: &str) -> Result<(), EvalExecutionError> {
    let valid = platform.split_once('/').is_some_and(|(os, architecture)| {
        !os.is_empty()
            && !architecture.is_empty()
            && !architecture.contains('/')
            && os
                .bytes()
                .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit())
            && architecture
                .bytes()
                .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_')
    });
    if valid {
        Ok(())
    } else {
        Err(EvalExecutionError::UnsupportedEnforcement(
            "platform-explicit Docker image pull",
        ))
    }
}

pub(super) fn decode_image_lookup(
    success: bool,
    diagnostic: &[u8],
    image: &str,
    output: &[u8],
) -> Result<Option<DockerLocalImageIdentity>, EvalExecutionError> {
    if success {
        crate::execution::contracts::execution::parse_docker_local_image_inspect(output).map(Some)
    } else if is_exact_missing_image_diagnostic(diagnostic, image, output) {
        Ok(None)
    } else {
        Err(EvalExecutionError::UnsupportedEnforcement(
            "Docker image lookup failed",
        ))
    }
}

pub(super) fn parse_docker_quiet_build_id(output: &[u8]) -> Result<String, EvalExecutionError> {
    const REFUSED: &str = "Docker image build identity";
    let image = output
        .strip_suffix(b"\r\n")
        .or_else(|| output.strip_suffix(b"\n"))
        .ok_or(EvalExecutionError::UnsupportedEnforcement(REFUSED))?;
    let digest = image
        .strip_prefix(b"sha256:")
        .ok_or(EvalExecutionError::UnsupportedEnforcement(REFUSED))?;
    if !std::str::from_utf8(digest).is_ok_and(crate::model::wire::image::is_sha256_hex) {
        return Err(EvalExecutionError::UnsupportedEnforcement(REFUSED));
    }
    String::from_utf8(image.to_vec())
        .map_err(|_| EvalExecutionError::UnsupportedEnforcement(REFUSED))
}

fn resolve_prebuilt_image_with(
    clock: &dyn Clock,
    image: &str,
    deadline: Duration,
    mut lookup: impl FnMut(
        &str,
        Duration,
    ) -> Result<Option<DockerLocalImageIdentity>, EvalExecutionError>,
    mut pull: impl FnMut(&str, Duration) -> Result<(), EvalExecutionError>,
    mut inspect: impl FnMut(&str, Duration) -> Result<DockerLocalImageIdentity, EvalExecutionError>,
) -> Result<DockerLocalImageIdentity, EvalExecutionError> {
    let timeout = || EvalExecutionError::Timeout {
        phase: EvalExecutionPhase::CollectionHook,
        timeout: deadline,
    };
    if deadline.is_zero() {
        return Err(timeout());
    }
    validate_image_selector(image)?;
    let started = clock.now_ns();
    let remaining = || {
        let elapsed = u64::try_from(clock.now_ns().saturating_sub(started)).unwrap_or(0);
        let remaining = deadline.saturating_sub(Duration::from_nanos(elapsed));
        if remaining.is_zero() {
            Err(timeout())
        } else {
            Ok(remaining)
        }
    };
    // The provider's single lookup decoder owns confirmed absence. A daemon,
    // auth, cancellation or malformed-response error never becomes a pull.
    if let Some(identity) = lookup(image, remaining()?)? {
        return Ok(identity);
    }
    pull(image, remaining()?)?;
    // A pull acknowledgement is not an identity receipt. Reinspect under the
    // same aggregate allowance, without inventing another stage-length budget.
    inspect(image, remaining()?)
}

impl DockerCliRuntime {
    /// Exercise the original label-preserving command pump without changing its deadline or output owners.
    #[cfg(any(test, feature = "test-util"))]
    #[doc(hidden)]
    pub fn bounded_command_for_probe(
        &self,
        command: Command,
        labels: BoundedDockerLabels,
        deadline: Duration,
        max_bytes: usize,
        cancel: Option<&RunCancellation>,
    ) -> Result<Vec<u8>, EvalExecutionError> {
        self.bounded_command_fixed_labels(command, labels, deadline, max_bytes, cancel)
    }

    /// One bounded host command whose failures wear this boundary's
    /// per-class labels: the child must exit zero within `deadline` and
    /// write at most `max_bytes`. Taking the built `Command` — instead of
    /// binding the program — makes this pump-plus-label sequence the unit
    /// the real-pump tests drive.
    pub(super) fn bounded_command_fixed_labels(
        &self,
        command: Command,
        labels: BoundedDockerLabels,
        deadline: Duration,
        max_bytes: usize,
        cancel: Option<&RunCancellation>,
    ) -> Result<Vec<u8>, EvalExecutionError> {
        if deadline.is_zero() {
            return Err(EvalExecutionError::UnsupportedEnforcement(labels.timeout));
        }
        let mut output = Vec::new();
        let outcome = docker_output_command_bounded(
            self.clock.clone(),
            command,
            labels.base,
            EvalExecutionPhase::CollectionHook,
            deadline,
            &mut output,
            max_bytes,
            &mut std::io::sink(),
            usize::MAX,
            cancel,
        )
        .map(|(status, _)| status);
        labels.finish(outcome, output)
    }

    pub(super) fn inspect_fixed_json(
        &self,
        arguments: &[String],
        deadline: Duration,
        max_bytes: usize,
        labels: BoundedDockerLabels,
    ) -> Result<Vec<u8>, EvalExecutionError> {
        let mut command = Command::new("docker");
        command.args(arguments).stdin(Stdio::null());
        self.bounded_command_fixed_labels(
            command,
            labels,
            deadline,
            max_bytes,
            self.cancellation.as_ref(),
        )
    }

    /// Bounded inspection that never observes the cancellation slot: a
    /// compensating cleanup after a cancelled call must still run.
    pub(super) fn inspect_fixed_json_uncancelled(
        &self,
        arguments: &[String],
        deadline: Duration,
        max_bytes: usize,
        labels: BoundedDockerLabels,
    ) -> Result<Vec<u8>, EvalExecutionError> {
        let mut command = Command::new("docker");
        command.args(arguments).stdin(Stdio::null());
        self.bounded_command_fixed_labels(command, labels, deadline, max_bytes, None)
    }

    /// Same bounded Docker call with stdin fed from an already-written file.
    #[cfg(unix)]
    pub(super) fn inspect_fixed_json_stdin(
        &self,
        arguments: &[String],
        stdin: std::fs::File,
        deadline: Duration,
        max_bytes: usize,
        labels: BoundedDockerLabels,
    ) -> Result<Vec<u8>, EvalExecutionError> {
        let mut command = Command::new("docker");
        command.args(arguments).stdin(Stdio::from(stdin));
        self.bounded_command_fixed_labels(
            command,
            labels,
            deadline,
            max_bytes,
            self.cancellation.as_ref(),
        )
    }
}

/// Builds the normalized verifier test archive: the daemon extracts it at the
/// container root, so every entry lands under `tests/` with uid/gid 0, zeroed
/// mtimes, sorted parent-before-child ordering, and world-readable modes
/// (executables keep 0755). A plain `docker cp` of the staged tree preserves
/// host ownership and restrictive modes, which a capability-dropped task user
/// can neither read nor remove.
#[cfg(unix)]
pub(super) fn verifier_tests_archive(source: &Path) -> Result<Vec<u8>, EvalExecutionError> {
    use std::os::unix::fs::MetadataExt;

    const MAX_DEPTH: usize = 32;
    const MAX_ENTRIES: usize = 4096;
    const MAX_FILE_BYTES: u64 = 64 * 1024 * 1024;
    const MAX_TOTAL_BYTES: u64 = 256 * 1024 * 1024;

    fn refused_boundary() -> EvalExecutionError {
        EvalExecutionError::UnsupportedEnforcement("verifier test tree boundaries")
    }

    let root_metadata = fs::symlink_metadata(source).map_err(|_| refused_boundary())?;
    if !root_metadata.is_dir() {
        return Err(refused_boundary());
    }
    let mut entries: Vec<(PathBuf, String, fs::Metadata)> = Vec::new();
    let mut pending = vec![(source.to_owned(), "tests".to_owned(), 0_usize)];
    let mut total_bytes = 0_u64;
    while let Some((path, name, depth)) = pending.pop() {
        if entries.len() >= MAX_ENTRIES || depth > MAX_DEPTH {
            return Err(refused_boundary());
        }
        let metadata = fs::symlink_metadata(&path).map_err(|_| refused_boundary())?;
        let is_dir = metadata.is_dir();
        if !is_dir && !metadata.is_file() {
            // Symlinks and special files cannot escape the staged tree.
            return Err(refused_boundary());
        }
        if metadata.is_file() {
            if metadata.len() > MAX_FILE_BYTES {
                return Err(refused_boundary());
            }
            total_bytes = total_bytes
                .checked_add(metadata.len())
                .filter(|total| *total <= MAX_TOTAL_BYTES)
                .ok_or_else(refused_boundary)?;
        }
        if is_dir {
            let mut children = fs::read_dir(&path)
                .map_err(|_| refused_boundary())?
                .collect::<Result<Vec<_>, _>>()
                .map_err(|_| refused_boundary())?;
            children.sort_by_key(|entry| entry.file_name());
            for child in children.into_iter().rev() {
                let child_name = format!(
                    "{name}/{}",
                    child.file_name().to_str().ok_or_else(refused_boundary)?
                );
                pending.push((child.path(), child_name, depth + 1));
            }
        }
        entries.push((path, name, metadata));
    }

    let mut builder = tar::Builder::new(Vec::new());
    for (path, name, metadata) in &entries {
        let is_dir = metadata.is_dir();
        let mut header = tar::Header::new_gnu();
        header.set_entry_type(if is_dir {
            tar::EntryType::Directory
        } else {
            tar::EntryType::Regular
        });
        header.set_mode(if is_dir || metadata.mode() & 0o100 != 0 {
            0o755
        } else {
            0o644
        });
        header.set_uid(0);
        header.set_gid(0);
        header.set_mtime(0);
        header.set_size(if is_dir { 0 } else { metadata.len() });
        header.set_cksum();
        if is_dir {
            builder
                .append_data(&mut header, format!("{name}/"), io::empty())
                .map_err(|_| refused_boundary())?;
        } else {
            let file = fs::File::open(path).map_err(|_| refused_boundary())?;
            builder
                .append_data(&mut header, name, file)
                .map_err(|_| refused_boundary())?;
        }
    }
    builder.finish().map_err(|_| refused_boundary())?;
    builder.into_inner().map_err(|_| refused_boundary())
}

pub(super) fn adapter_ownership_arguments(request: &DockerAdapterSpawnerRequest) -> Vec<String> {
    let mut arguments = vec![
        "container".to_owned(),
        "ls".to_owned(),
        "--all".to_owned(),
        "--quiet".to_owned(),
        "--no-trunc".to_owned(),
        "--filter".to_owned(),
        format!("name=^/{}$", request.container()),
    ];
    for (name, value) in request.project().ownership_labels() {
        arguments.extend(["--filter".to_owned(), format!("label={name}={value}")]);
    }
    arguments
}

pub(super) fn parse_owned_adapter_container_id(
    output: &[u8],
) -> Result<String, AdapterSupervisionError> {
    let output = std::str::from_utf8(output).map_err(|_| {
        AdapterSupervisionError::Process(
            "Docker ownership lookup returned non-UTF-8 container identity".to_owned(),
        )
    })?;
    let mut identifiers = output.lines().filter(|line| !line.is_empty());
    let identifier = identifiers.next().ok_or_else(|| {
        AdapterSupervisionError::Process(
            "Docker ownership lookup found no run-owned adapter container".to_owned(),
        )
    })?;
    if identifiers.next().is_some() || !crate::model::wire::image::is_sha256_hex(identifier) {
        return Err(AdapterSupervisionError::Process(
            "Docker ownership lookup found an ambiguous or invalid adapter container".to_owned(),
        ));
    }
    Ok(identifier.to_owned())
}

fn resolve_owned_adapter_container(
    clock: Rc<dyn Clock>,
    request: &DockerAdapterSpawnerRequest,
    deadline: Duration,
) -> Result<String, AdapterSupervisionError> {
    let output = docker_output_bounded(
        clock,
        adapter_ownership_arguments(request),
        request.container(),
        EvalExecutionPhase::CollectionHook,
        Some(deadline),
    )
    .map_err(|_| {
        AdapterSupervisionError::Process(
            "Docker could not validate the run-owned adapter container".to_owned(),
        )
    })?;
    parse_owned_adapter_container_id(&output)
}

pub(super) struct DockerCliAdapterSpawner {
    pub(super) request: DockerAdapterSpawnerRequest,
    authorization: NativeGraphAdapterAuthorization,
    pub(super) clock: Rc<dyn Clock>,
}

pub(super) struct DockerCliExternalDriverSpawner {
    pub(super) request: DockerAdapterSpawnerRequest,
    pub(super) clock: Rc<dyn Clock>,
}

pub(super) struct DockerCliAdapterLease {
    pub(super) container_id: String,
    /// True when the adapter execs into the main task container (the captured
    /// Compose external Driver): the owning capture lease stops that exact
    /// container with generation proofs at the designed point, so the adapter
    /// lease must never docker-kill it — that would destroy the declared
    /// collection hooks' exec target. A hostile driver ignoring stdin EOF
    /// lingers only until that designed, bounded task stop.
    pub(super) shared_task_container: bool,
}

impl DockerCliAdapterLease {
    /// The remote kill command for a dedicated adapter container, or None when
    /// the container is shared with the task and owned by the capture lease.
    pub(super) fn remote_kill_command(&self) -> Option<Vec<String>> {
        if self.shared_task_container {
            None
        } else {
            Some(vec!["kill".to_owned(), self.container_id.clone()])
        }
    }
}

pub(super) struct DockerFenceReapRequest {
    pub(super) child: Child,
    completion: SyncSender<io::Result<std::process::ExitStatus>>,
}

static DOCKER_FENCE_REAPER: OnceLock<SyncSender<DockerFenceReapRequest>> = OnceLock::new();

fn docker_fence_reaper() -> io::Result<SyncSender<DockerFenceReapRequest>> {
    if let Some(sender) = DOCKER_FENCE_REAPER.get() {
        return Ok(sender.clone());
    }
    let (sender, receiver) = sync_channel::<DockerFenceReapRequest>(64);
    thread::Builder::new()
        .name("aiperf-docker-fence-reaper".to_owned())
        .spawn(move || {
            while let Ok(mut request) = receiver.recv() {
                let _ = request.completion.send(request.child.wait());
            }
        })?;
    let _ = DOCKER_FENCE_REAPER.set(sender.clone());
    Ok(DOCKER_FENCE_REAPER.get().cloned().unwrap_or(sender))
}

pub(super) fn reap_fenced_docker_client(
    child: Child,
) -> Result<Receiver<io::Result<std::process::ExitStatus>>, (Child, io::Error)> {
    let sender = match docker_fence_reaper() {
        Ok(sender) => sender,
        Err(error) => return Err((child, error)),
    };
    let (completion, result) = sync_channel(1);
    let request = DockerFenceReapRequest { child, completion };
    match sender.try_send(request) {
        Ok(()) => Ok(result),
        Err(TrySendError::Full(request)) | Err(TrySendError::Disconnected(request)) => Err((
            request.child,
            io::Error::other("Docker fence reaper is unavailable"),
        )),
    }
}

fn reap_unhanded_docker_client(mut child: Child) {
    // This fallback runs only when the bounded reaper cannot accept work. Kill
    // the local Docker client first so its synchronous reap cannot remain a
    // long-lived Drop path, then wait so the host never retains a zombie child.
    let _ = child.kill();
    let _ = child.wait();
}

#[async_trait(?Send)]
impl DockerAdapterLease for DockerCliAdapterLease {
    fn is_shared_task_container(&self) -> bool {
        self.shared_task_container
    }

    async fn terminate(&self, deadline: Duration) -> Result<(), AdapterSupervisionError> {
        let Some(kill) = self.remote_kill_command() else {
            return Ok(());
        };
        let mut command = TokioCommand::new("docker");
        // `docker kill` echoes the container id: keep it off the command's
        // own stdout (the suite JSON) and terminal.
        command
            .args(&kill)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        let status = tokio::time::timeout(deadline, command.status())
            .await
            .map_err(|_| {
                AdapterSupervisionError::Process(
                    "Docker adapter termination deadline elapsed".to_owned(),
                )
            })?
            .map_err(|error| {
                AdapterSupervisionError::Process(format!(
                    "cannot terminate adapter container: {error}"
                ))
            })?;
        if status.success() {
            Ok(())
        } else {
            Err(AdapterSupervisionError::Process(
                "Docker refused to terminate the task-owned adapter container".to_owned(),
            ))
        }
    }

    fn fence(&self) {
        let Some(kill) = self.remote_kill_command() else {
            return;
        };
        let child = Command::new("docker")
            .args(&kill)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn();
        if let Ok(child) = child
            && let Err((child, _)) = reap_fenced_docker_client(child)
        {
            reap_unhanded_docker_client(child);
        }
    }
}

impl AdapterSpawner for DockerCliAdapterSpawner {
    fn begin_spawn(
        &self,
        request: AdapterSpawnRequest,
    ) -> Result<Box<dyn AdapterSpawnTransaction>, AdapterSupervisionError> {
        let request = self.authorization.authorize_spawn_request(request)?;
        let container_id = resolve_owned_adapter_container(
            self.clock.clone(),
            &self.request,
            request.deadlines().startup(),
        )?;
        let mut command = TokioCommand::new("docker");
        command.args(["exec", "-i"]);
        for (name, value) in request.environment() {
            command.args(["--env", &format!("{name}={value}")]);
        }
        if let Some(user) = self.request.user() {
            command.args(["--user", user]);
        }
        if let Some(workdir) = self.request.workdir() {
            command.args(["--workdir", workdir]);
        }
        command
            .arg(&container_id)
            .args(request.argv())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        configure_adapter_process_group(&mut command);
        let client = spawn_adapter_child(command, request.max_stderr_bytes())?;
        let process = Box::new(DockerAdapterProcess::new(
            client,
            Rc::new(DockerCliAdapterLease {
                container_id,
                shared_task_container: false,
            }),
        ));
        Ok(Box::new(DockerAdapterSpawnTransaction {
            process: Some(process),
        }))
    }
}

/// Maps a bounded spawn-identity inspection failure to the supervision
/// error, keeping the failure's class label: a startup timeout must not
/// read as a refusal. The bounded call fails only as
/// `UnsupportedEnforcement`, whose label is already a redacted static
/// string; anything else keeps the unqualified boundary label.
pub(super) fn driver_identity_failure(error: EvalExecutionError) -> AdapterSupervisionError {
    match error {
        EvalExecutionError::UnsupportedEnforcement(label) => {
            AdapterSupervisionError::Process(label.to_owned())
        }
        _ => AdapterSupervisionError::Process("capture Driver spawn identity".to_owned()),
    }
}

impl ExternalDriverSpawnExecutor for DockerCliExternalDriverSpawner {
    fn begin_spawn(
        &self,
        request: AuthorizedExternalDriverSpawn,
    ) -> Result<Box<dyn AdapterSpawnTransaction>, AdapterSupervisionError> {
        let request = request.into_request();
        let container_id = resolve_owned_adapter_container(
            self.clock.clone(),
            &self.request,
            request.deadlines().startup(),
        )?;
        if let Some((expected_id, generation)) = self.request.admitted_driver() {
            let runtime = DockerCliRuntime {
                clock: self.clock.clone(),
                native_graph_model_secrets: None,
                cancellation: None,
                run_label: None,
            };
            let output = runtime
                .inspect_fixed_json(
                    &[
                        "container".to_owned(),
                        "inspect".to_owned(),
                        container_id.clone(),
                    ],
                    request.deadlines().startup(),
                    128 * 1024,
                    bounded_docker_labels!("capture Driver spawn identity"),
                )
                .map_err(driver_identity_failure)?;
            let values: Vec<serde_json::Value> = serde_json::from_slice(&output).map_err(|_| {
                AdapterSupervisionError::Process("capture Driver spawn refused".to_owned())
            })?;
            if container_id != *expected_id
                || values.len() != 1
                || values[0]["State"]["Running"] != serde_json::json!(true)
                || values[0]["State"]["StartedAt"].as_str() != Some(generation)
            {
                return Err(AdapterSupervisionError::Process(
                    "capture Driver generation changed".to_owned(),
                ));
            }
        }
        let mut command = TokioCommand::new("docker");
        command.args(["exec", "-i"]);
        for (name, value) in request.environment() {
            command.args(["--env", &format!("{name}={value}")]);
        }
        if let Some(user) = self.request.user() {
            command.args(["--user", user]);
        }
        if let Some(workdir) = self.request.workdir() {
            command.args(["--workdir", workdir]);
        }
        command
            .arg(&container_id)
            .args(request.argv())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        configure_adapter_process_group(&mut command);
        let client = spawn_adapter_child(command, request.max_stderr_bytes())?;
        let process = Box::new(DockerAdapterProcess::new(
            client,
            Rc::new(DockerCliAdapterLease {
                container_id,
                shared_task_container: self.request.shares_task_container(),
            }),
        ));
        Ok(Box::new(DockerAdapterSpawnTransaction {
            process: Some(process),
        }))
    }
}

/// Launch transaction retaining the Docker exec client until process ownership transfers.
pub(super) struct DockerAdapterSpawnTransaction {
    pub(super) process: Option<Box<dyn AdapterProcess>>,
}

#[async_trait(?Send)]
impl AdapterSpawnTransaction for DockerAdapterSpawnTransaction {
    async fn await_process(&mut self) -> Result<Box<dyn AdapterProcess>, AdapterSupervisionError> {
        self.process
            .take()
            .ok_or(AdapterSupervisionError::AlreadyReaped)
    }

    async fn abort(&mut self, deadline: Duration) -> Result<(), AdapterSupervisionError> {
        let Some(mut process) = self.process.take() else {
            return Ok(());
        };
        let cancel = process
            .cancel(
                crate::execution::contracts::adapter_supervision::CancelReason::HostShutdown,
                deadline,
            )
            .await;
        let reap = process.reap(deadline).await;
        match (cancel, reap) {
            (Ok(()), Ok(_)) => Ok(()),
            (Err(primary), Ok(_)) => Err(primary),
            (Ok(()), Err(recovery)) => {
                self.process = Some(process);
                Err(recovery)
            }
            (Err(primary), Err(recovery)) => {
                self.process = Some(process);
                Err(AdapterSupervisionError::Recovery {
                    primary: Box::new(primary),
                    recovery: Box::new(recovery),
                })
            }
        }
    }

    fn fence(&mut self) {
        if let Some(process) = self.process.as_deref_mut() {
            process.fence();
        }
    }
}

/// The single `--tag` value of a validated build request; a request with no
/// tag or several takes the plain build path (no singleflight).
fn build_request_tag(arguments: &[String]) -> Option<String> {
    let mut tags = arguments.windows(2).filter(|pair| pair[0] == "--tag");
    let tag = tags.next()?[1].clone();
    tags.next().is_none().then_some(tag)
}

/// One in-flight content-addressed build per tag, process-wide. Concurrent
/// same-tag callers await the first builder and adopt its exact result instead
/// of issuing N identical `docker build` processes against one daemon.
#[derive(Default)]
struct BuildFlight {
    outcome: std::sync::Mutex<Option<Result<String, EvalExecutionError>>>,
    finished: std::sync::Condvar,
}

static BUILD_FLIGHTS: std::sync::LazyLock<Mutex<BTreeMap<String, Arc<BuildFlight>>>> =
    std::sync::LazyLock::new(Default::default);

/// The leader's registration custody: dropping it without a published outcome
/// (an unwind) publishes a failure so no waiter parks forever, then unregisters
/// so the next caller starts a fresh flight.
struct BuildFlightLeader {
    tag: String,
    flight: Arc<BuildFlight>,
}

impl Drop for BuildFlightLeader {
    fn drop(&mut self) {
        {
            let mut outcome = self
                .flight
                .outcome
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if outcome.is_none() {
                *outcome = Some(Err(EvalExecutionError::ProcessFailure(
                    "Docker image build finished without a published result".to_owned(),
                )));
            }
        }
        self.flight.finished.notify_all();
        BUILD_FLIGHTS
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(&self.tag);
    }
}

/// Cancellation-observability slice for parked singleflight waiters: the
/// condvar is re-locked at most 20 times a second while the leader builds, so
/// a cancelled follower never parks past one slice.
const BUILD_FLIGHT_WAIT_SLICE: Duration = Duration::from_millis(50);

/// Runs `build` as the singleflight leader for `tag`, or awaits the in-flight
/// leader and adopts its exact result. Only outcomes are shared; every caller
/// still re-inspects the tag against the returned ID on its own freeze path.
///
/// A waiter parks in bounded `wait_timeout` slices against ITS OWN caller's
/// build allowance (`wait_allowance`, not the leader's) and observes the
/// pool's cancellation source within one slice. On allowance expiry the
/// follower returns its own [`EvalExecutionError::Timeout`] rather than
/// parking forever or starting a duplicate build: the allowance is already
/// spent, so a fresh build could not finish inside it, and the leader's own
/// build deadline guarantees the flight resolves. Cancellation returns
/// [`EvalExecutionError::Cancelled`].
pub fn build_image_id_singleflight(
    clock: &Rc<dyn Clock>,
    tag: &str,
    wait_allowance: Duration,
    cancel: Option<&RunCancellation>,
    build: impl FnOnce() -> Result<String, EvalExecutionError>,
) -> Result<String, EvalExecutionError> {
    enum Role {
        Leader(BuildFlightLeader),
        Waiter(Arc<BuildFlight>),
    }
    let role = {
        let mut flights = BUILD_FLIGHTS
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        match flights.entry(tag.to_owned()) {
            std::collections::btree_map::Entry::Vacant(slot) => {
                let flight = Arc::new(BuildFlight::default());
                slot.insert(flight.clone());
                Role::Leader(BuildFlightLeader {
                    tag: tag.to_owned(),
                    flight,
                })
            }
            std::collections::btree_map::Entry::Occupied(slot) => Role::Waiter(slot.get().clone()),
        }
    };
    match role {
        Role::Waiter(flight) => {
            let deadline_ns = provider_deadline_ns(clock, wait_allowance);
            let mut outcome = flight
                .outcome
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            loop {
                if let Some(result) = outcome.as_ref() {
                    return result.clone();
                }
                if cancel.is_some_and(RunCancellation::is_cancelled) {
                    return Err(EvalExecutionError::Cancelled);
                }
                let remaining_ns = deadline_ns.saturating_sub(clock.now_ns());
                if remaining_ns <= 0 {
                    return Err(EvalExecutionError::Timeout {
                        phase: EvalExecutionPhase::CollectionHook,
                        timeout: wait_allowance,
                    });
                }
                let (guard, _) = flight
                    .finished
                    .wait_timeout(
                        outcome,
                        Duration::from_nanos(remaining_ns as u64).min(BUILD_FLIGHT_WAIT_SLICE),
                    )
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                outcome = guard;
            }
        }
        Role::Leader(leader) => {
            let outcome = build();
            *leader
                .flight
                .outcome
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(outcome.clone());
            leader.flight.finished.notify_all();
            drop(leader);
            outcome
        }
    }
}

/// The failed build's bounded redacted diagnostic, following the commands.rs
/// `docker_command_failure` contract: redaction precedes truncation, the tail
/// is kept (the builder's error summary ends the stream), and the Dockerfile
/// step is surfaced when the builder identified one. The pump's tail capture
/// already redacted with the complete stream's context (and may already carry
/// the fixed overflow marker); this pass is idempotent defense in depth for
/// any `build_image_id` implementation whose diagnostic bypassed that pump.
pub(super) fn docker_build_failure_detail(diagnostic: &[u8]) -> String {
    const CAP: usize = 4096;
    const TRUNCATED: &str = "<truncated>\n";
    let redacted = aiperf_core::model::exchange::redact::redact_error_detail(
        &String::from_utf8_lossy(diagnostic),
    );
    let stderr = redacted.trim();
    let (marker, stderr) = if stderr.is_empty() {
        ("", "<empty>")
    } else if stderr.len() > CAP {
        // Redaction precedes truncation; reserve the marker's bytes so no
        // second trim can remove it or split a UTF-8 code point.
        let mut tail = stderr.len() - (CAP - TRUNCATED.len());
        while !stderr.is_char_boundary(tail) {
            tail += 1;
        }
        (TRUNCATED, &stderr[tail..])
    } else {
        ("", stderr)
    };
    match docker_build_failed_step(stderr) {
        Some(step) => {
            format!("Docker image build failed at {step}; stderr={marker}{stderr}")
        }
        None => format!("Docker image build failed; stderr={marker}{stderr}"),
    }
}

/// The builder's failing step line, when the diagnostic identifies one:
/// BuildKit's ` > [N/M] ...` summary line or the legacy builder's command
/// failure, capped to a single bounded preview.
fn docker_build_failed_step(redacted_stderr: &str) -> Option<String> {
    const STEP_CAP: usize = 160;
    let line = redacted_stderr
        .lines()
        .rev()
        .find(|line| line.starts_with(" > ["))
        .or_else(|| {
            redacted_stderr
                .lines()
                .rev()
                .find(|line| line.starts_with("The command '"))
        })?;
    let mut preview: String = line.chars().take(STEP_CAP).collect();
    if line.chars().count() > STEP_CAP {
        preview.push_str("...");
    }
    Some(preview)
}

impl DockerRuntime for DockerCliRuntime {
    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities::none()
            .with_docker()
            .with_image_source()
            .with_prebuilt_images()
            .with_resource_limits()
            .with_users()
            .with_phase_env()
            .with_workdir()
            .with_phase_timeouts()
            .with_separate_verifier()
            .with_healthchecks()
            .with_no_network()
            .with_public_network()
            .with_compose_project()
            .with_compose_config()
            .with_service_exec()
            .with_service_archive()
            .with_service_stop()
            .with_model_endpoint_isolation()
    }

    fn ensure_harbor_task_absent(
        &self,
        container: &str,
        remaining: Option<Duration>,
    ) -> Result<(), EvalExecutionError> {
        const LABELS: BoundedDockerLabels =
            bounded_docker_labels!("Harbor task absence inspection");
        let timeout = remaining
            .unwrap_or(Duration::from_secs(10))
            .min(Duration::from_secs(10));
        if timeout.is_zero() {
            return Err(EvalExecutionError::UnsupportedEnforcement(LABELS.timeout));
        }
        if container.is_empty()
            || container.len() > 255
            || !container
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.'))
        {
            return Err(EvalExecutionError::InvalidRecipe(
                "Harbor task container name",
            ));
        }
        let output = self.inspect_fixed_json(
            &[
                "container".to_owned(),
                "ls".to_owned(),
                "--all".to_owned(),
                "--quiet".to_owned(),
                "--no-trunc".to_owned(),
                "--filter".to_owned(),
                format!("name=^/{container}$"),
            ],
            timeout,
            1024,
            LABELS,
        )?;
        if !output.iter().all(u8::is_ascii_whitespace) {
            return Err(EvalExecutionError::UnsupportedEnforcement(LABELS.base));
        }
        Ok(())
    }

    fn resolve_harbor_model_host<'a>(
        &'a self,
        host: &'a str,
        deadline: Duration,
    ) -> std::pin::Pin<
        Box<
            dyn std::future::Future<Output = Result<Vec<std::net::IpAddr>, EvalExecutionError>>
                + 'a,
        >,
    > {
        Box::pin(async move {
            let refused =
                || EvalExecutionError::UnsupportedEnforcement("Harbor model host resolver");
            if deadline.is_zero() || deadline > Duration::from_secs(5) {
                return Err(refused());
            }
            let duration_ns = i64::try_from(deadline.as_nanos()).map_err(|_| refused())?;
            tokio::select! {
                result = tokio::net::lookup_host((host, 0)) => {
                    let addresses = result.map_err(|_| refused())?
                        .take(257).map(|address| address.ip()).collect::<Vec<_>>();
                    if addresses.is_empty() || addresses.len() > 256 {
                        return Err(refused());
                    }
                    Ok(addresses)
                }
                () = self.clock.clone().sleep(duration_ns) => Err(refused()),
            }
        })
    }

    fn compose_runtime(&self) -> Option<&dyn DockerComposeRuntime> {
        Some(self)
    }

    fn native_graph_provider_profile_for_plan(
        &self,
        _: &crate::model::wire::package::NativeGraphPackagePlan,
        plan: &BenchmarkExecutionPlan,
    ) -> Result<ProviderProfile, EvalExecutionError> {
        docker_cli_native_graph_no_egress_profile(plan)
    }

    fn native_graph_model_secret_environment(
        &self,
        _: &crate::model::wire::package::NativeGraphPackagePlan,
    ) -> Result<BTreeMap<ModelSecretId, super::super::EnvName>, EvalExecutionError> {
        self.native_graph_model_secrets
            .clone()
            .ok_or(EvalExecutionError::UnsupportedEnforcement(
                "native graph model secret environment",
            ))
    }

    fn adapter_spawner(
        &self,
        request: &DockerAdapterSpawnerRequest,
        authorization: &crate::execution::contracts::adapter_supervision::NativeGraphAdapterAuthorization,
    ) -> Result<Rc<dyn AdapterSpawner>, EvalExecutionError> {
        Ok(Rc::new(DockerCliAdapterSpawner {
            request: request.clone(),
            authorization: authorization.clone(),
            clock: self.clock.clone(),
        }))
    }

    fn external_driver_spawner(
        &self,
        request: &DockerAdapterSpawnerRequest,
    ) -> Result<ExternalDriverDockerSpawner, EvalExecutionError> {
        Ok(ExternalDriverDockerSpawner::new(
            request,
            Rc::new(DockerCliExternalDriverSpawner {
                request: request.clone(),
                clock: self.clock.clone(),
            }),
        ))
    }

    fn image_storage(
        &self,
        deadline: Duration,
        allow_helper_pull: bool,
    ) -> Result<crate::docker::DockerImageStorage, EvalExecutionError> {
        self.probe_image_storage(deadline, allow_helper_pull)
    }

    #[cfg(unix)]
    fn material_visibility(&self, deadline: Duration) -> Result<(), EvalExecutionError> {
        self.probe_material_visibility(deadline)
    }

    fn image_repo_digests(
        &self,
        image: &str,
        deadline: Duration,
    ) -> Result<Vec<String>, EvalExecutionError> {
        self.probe_image_repo_digests(image, deadline)
    }

    fn build_platform(&self) -> Result<(String, String), EvalExecutionError> {
        let output = self.inspect_fixed_json(
            &[
                "version".to_owned(),
                "--format".to_owned(),
                r#"{"Os":{{json .Server.Os}},"Arch":{{json .Server.Arch}}}"#.to_owned(),
            ],
            Duration::from_secs(30),
            128,
            bounded_docker_labels!("Docker build platform inspection"),
        )?;
        crate::execution::contracts::execution::parse_docker_build_platform(&output)
    }

    fn inspect_local_image(
        &self,
        tag: &str,
        deadline: Duration,
    ) -> Result<DockerLocalImageIdentity, EvalExecutionError> {
        validate_image_selector(tag)?;
        let output = self.inspect_fixed_json(
            &[
                "image".to_owned(),
                "inspect".to_owned(),
                "--format".to_owned(),
                LOCAL_IMAGE_IDENTITY_FORMAT.to_owned().to_owned(),
                "--".to_owned(),
                tag.to_owned(),
            ],
            deadline,
            256,
            bounded_docker_labels!("Docker image identity inspection"),
        )?;
        crate::execution::contracts::execution::parse_docker_local_image_inspect(&output)
    }

    fn observe_selected_image(
        &self,
        image: &str,
        platform: &str,
        deadline: Duration,
    ) -> Result<crate::execution::contracts::execution::DockerImageSelection, EvalExecutionError>
    {
        let refused =
            || EvalExecutionError::UnsupportedEnforcement("Docker selected image observation");
        if !crate::model::wire::image::is_sha256_digest(image) || platform.contains('\0') {
            return Err(refused());
        }
        let deadline_ns = provider_deadline_ns(&self.clock, deadline);
        let remaining =
            || remaining_provider_deadline(&self.clock, deadline_ns, "selected image observation");
        // The forced same-name removal below must only ever match this probe's
        // own container, so the name's uniqueness is independent OS entropy.
        let name = format!(
            "aiperf-image-observe-{}",
            aiperf_core::rng::os_entropy::hex::<16>()
                .map_err(crate::execution::contracts::execution::resource_entropy_refusal)?
        );
        self.ensure_harbor_task_absent(&name, Some(remaining()?))?;
        let mut custody = SelectedImageProbeCustody {
            runtime: self,
            name: name.clone(),
            is_released: false,
        };
        let result = observe_selected_image_with(
            self.clock.as_ref(),
            &name,
            image,
            platform,
            remaining()?,
            |mut arguments, remaining| {
                if let Some(label) = &self.run_label {
                    arguments.splice(
                        1..1,
                        [
                            "--label".into(),
                            format!(
                                "{}={label}",
                                crate::execution::contracts::execution::RUN_LABEL
                            ),
                        ],
                    );
                }
                self.inspect_fixed_json(
                    &arguments,
                    remaining,
                    4096,
                    bounded_docker_labels!("selected image stopped create"),
                )
            },
            |created, allowance| {
                // Never read image ENV, labels or unrelated full config fields.
                let output = self.inspect_fixed_json(
                    &[
                        "container".into(),
                        "inspect".into(),
                        "--format".into(),
                        SELECTED_IMAGE_INSPECT_FORMAT.into(),
                        created.into(),
                    ],
                    allowance,
                    crate::model::wire::image::MAX_REGISTRY_METADATA_BYTES,
                    bounded_docker_labels!("selected stopped image inspection"),
                )?;
                let mut observed: serde_json::Value =
                    serde_json::from_slice(&output).map_err(|_| refused())?;
                observed["ImageManifestDescriptor"] = self
                    .selected_manifest_descriptor(created, remaining()?)?
                    .unwrap_or(serde_json::Value::Null);
                serde_json::to_vec(&observed).map_err(|_| refused())
            },
        );
        let cleanup = custody.release();
        cleanup.map_err(|_| EvalExecutionError::ContainerTeardown {
            container: name,
            reason: "selected image observation cleanup is unproven".into(),
        })?;
        let selected = result?;
        if self
            .cancellation
            .as_ref()
            .is_some_and(RunCancellation::is_cancelled)
        {
            return Err(EvalExecutionError::Cancelled);
        }
        remaining()?;
        Ok(selected)
    }

    fn save_local_image_archive(
        &self,
        image_id: &str,
        output: &mut dyn Write,
        deadline: Duration,
    ) -> Result<crate::model::wire::artifact_capture::ArtifactCaptureFileIdentity, EvalExecutionError>
    {
        self.save_image_archive_data(image_id, output, deadline)
    }

    fn load_local_image_archive(
        &self,
        input: fs::File,
        output: &mut dyn Write,
        deadline: Duration,
    ) -> Result<(), EvalExecutionError> {
        self.load_image_archive_data(input, output, deadline)
    }

    fn image_archive_daemon_api_version(
        &self,
        deadline: Duration,
    ) -> Result<String, EvalExecutionError> {
        self.observe_image_archive_api(deadline)
    }

    fn observe_compose_image_instances(
        &self,
        project: &str,
        deadline: Duration,
    ) -> Result<
        Vec<
            crate::execution::contracts::compose_images::inventory::ComposeImageInstanceObservation,
        >,
        EvalExecutionError,
    > {
        self.observe_original_compose_instances(project, deadline)
    }

    fn resolve_prebuilt_image(
        &self,
        image: &str,
        deadline: Duration,
    ) -> Result<DockerLocalImageIdentity, EvalExecutionError> {
        resolve_prebuilt_image_with(
            self.clock.as_ref(),
            image,
            deadline,
            |image, remaining| self.lookup_local_image(image, remaining),
            |image, remaining| self.pull_image_bounded(image, remaining),
            |image, remaining| self.inspect_local_image(image, remaining),
        )
    }

    #[cfg(unix)]
    fn prepare_compose_main_image(
        &self,
        request: &crate::execution::contracts::execution::DockerComposeImageRequest<'_>,
    ) -> Result<crate::execution::contracts::execution::ComposeImagePreparation, EvalExecutionError>
    {
        self.prepare_compose_image(request)
    }

    fn lookup_local_image(
        &self,
        image: &str,
        deadline: Duration,
    ) -> Result<Option<DockerLocalImageIdentity>, EvalExecutionError> {
        validate_image_selector(image)?;
        let mut output = Vec::new();
        let (status, diagnostic) = docker_output_stream_bounded(
            self.clock.clone(),
            &[
                "image".to_owned(),
                "inspect".to_owned(),
                "--format".to_owned(),
                LOCAL_IMAGE_IDENTITY_FORMAT.to_owned().to_owned(),
                "--".to_owned(),
                image.to_owned(),
            ],
            "Docker image lookup",
            EvalExecutionPhase::CollectionHook,
            deadline,
            &mut output,
            256,
            "docker",
            self.cancellation.as_ref(),
        )?;
        decode_image_lookup(status.success(), &diagnostic, image, &output)
    }

    fn pull_image_bounded(
        &self,
        image: &str,
        deadline: Duration,
    ) -> Result<(), EvalExecutionError> {
        validate_image_selector(image)?;
        let (status, diagnostic) = docker_output_stream_bounded(
            self.clock.clone(),
            &[
                "pull".to_owned(),
                "--quiet".to_owned(),
                "--".to_owned(),
                image.to_owned(),
            ],
            "Docker image pull",
            EvalExecutionPhase::CollectionHook,
            deadline,
            &mut std::io::sink(),
            4096,
            "docker",
            self.cancellation.as_ref(),
        )?;
        if !status.success() {
            return Err(
                super::daemon_storage::registry_rate_limit(&diagnostic).unwrap_or(
                    EvalExecutionError::UnsupportedEnforcement("Docker image pull failed"),
                ),
            );
        }
        Ok(())
    }

    fn pull_image_bounded_for_platform(
        &self,
        image: &str,
        platform: &str,
        deadline: Duration,
    ) -> Result<(), EvalExecutionError> {
        validate_image_selector(image)?;
        validate_pull_platform(platform)?;
        let (status, diagnostic) = docker_output_stream_bounded(
            self.clock.clone(),
            &[
                "pull".to_owned(),
                "--quiet".to_owned(),
                "--platform".to_owned(),
                platform.to_owned(),
                "--".to_owned(),
                image.to_owned(),
            ],
            "Docker image pull",
            EvalExecutionPhase::CollectionHook,
            deadline,
            &mut std::io::sink(),
            4096,
            "docker",
            self.cancellation.as_ref(),
        )?;
        if !status.success() {
            return Err(
                super::daemon_storage::registry_rate_limit(&diagnostic).unwrap_or(
                    EvalExecutionError::UnsupportedEnforcement("Docker image pull failed"),
                ),
            );
        }
        Ok(())
    }

    fn image_workdir_bounded(
        &self,
        image: &str,
        deadline: Duration,
    ) -> Result<String, EvalExecutionError> {
        let output = self.inspect_fixed_json(
            &[
                "image".to_owned(),
                "inspect".to_owned(),
                "--format".to_owned(),
                "{{json .Config.WorkingDir}}".to_owned(),
                image.to_owned(),
            ],
            deadline,
            // Leave room for JSON escaping of a valid Linux container path.
            64 * 1024,
            bounded_docker_labels!("Docker image WORKDIR inspection"),
        )?;
        let workdir: String = serde_json::from_slice(&output).map_err(|_| {
            EvalExecutionError::UnsupportedEnforcement("Docker image WORKDIR inspection response")
        })?;
        Ok(if workdir.is_empty() {
            "/".to_owned()
        } else {
            workdir
        })
    }

    fn inspect_started_image(
        &self,
        container: &str,
        deadline: Duration,
    ) -> Result<String, EvalExecutionError> {
        let output = self.inspect_fixed_json(
            &[
                "container".to_owned(),
                "inspect".to_owned(),
                "--format".to_owned(),
                "{{json .Image}}".to_owned(),
                container.to_owned(),
            ],
            deadline,
            96,
            bounded_docker_labels!("started Docker container image inspection"),
        )?;
        crate::execution::contracts::execution::parse_docker_started_image(&output)
    }

    fn inspect_image_facts(
        &self,
        image: &str,
        deadline: Duration,
    ) -> Result<super::super::DockerImageFacts, EvalExecutionError> {
        const LABELS: BoundedDockerLabels = bounded_docker_labels!("Docker image facts inspection");
        if image.is_empty() || image.starts_with('-') {
            return Err(EvalExecutionError::UnsupportedEnforcement(LABELS.base));
        }
        let output = self.inspect_fixed_json(
            &[
                "image".to_owned(),
                "inspect".to_owned(),
                "--format".to_owned(),
                crate::execution::contracts::execution::image_facts_template(),
                image.to_owned(),
            ],
            deadline,
            16 * 1024,
            LABELS,
        )?;
        crate::execution::contracts::execution::parse_docker_image_facts(&output)
    }

    fn build_image_id(&self, request: &DockerBuildRequest) -> Result<String, EvalExecutionError> {
        let arguments = request.public_arguments().to_vec();
        if arguments.first().map(String::as_str) != Some("build") {
            return Err(EvalExecutionError::UnsupportedEnforcement(
                "Docker image build identity",
            ));
        }
        // The task tag is content-addressed (one per normalized package), so
        // concurrent same-tag builds collapse onto the first builder and every
        // caller shares its exact result. There is no tag-exists adoption: a
        // local image behind the tag proves nothing about provenance, and an
        // identical-context `docker build` is already daemon-cache-fast. The
        // binding stays fail-closed downstream: `freeze_docker_image_identity`
        // re-inspects the tag against the returned ID, and every create
        // re-proves the tag before use.
        if let Some(tag) = build_request_tag(&arguments) {
            // Same Harbor default backstop as `build_image_id_process`: the
            // follower's parking allowance never invents a wider budget than
            // the build deadline its caller bound (or Harbor's 600 s default).
            let allowance = request
                .deadline()
                .unwrap_or(HarborTaskPackage::DEFAULT_ENVIRONMENT_BUILD_TIMEOUT);
            return build_image_id_singleflight(
                &self.clock,
                &tag,
                allowance,
                self.cancellation.as_ref(),
                || self.build_image_id_process(&arguments, request),
            );
        }
        self.build_image_id_process(&arguments, request)
    }

    fn build(&self, request: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
        docker_command_bounded(
            self.clock.clone(),
            request.public_arguments().iter().cloned(),
            "task environment build",
            request.deadline(),
        )
    }

    /// Pushes a locally built image to its registry reference.
    ///
    /// The credential is an explicit `DOCKER_CONFIG` directory bound to the
    /// request, never an argument or an ambient default; a request without one
    /// is refused rather than falling back to the operator's own login.
    fn tag_image(&self, request: &DockerTagRequest) -> Result<(), EvalExecutionError> {
        let arguments = request.public_arguments().to_vec();
        if arguments.first().map(String::as_str) != Some("tag") {
            return Err(EvalExecutionError::UnsupportedEnforcement(
                "Docker image tag",
            ));
        }
        docker_command_bounded(
            self.clock.clone(),
            arguments,
            "task image publication",
            request.deadline(),
        )
    }

    fn push_image(&self, request: &DockerPushRequest) -> Result<(), EvalExecutionError> {
        let arguments = request.public_arguments().to_vec();
        if arguments.first().map(String::as_str) != Some("push") {
            return Err(EvalExecutionError::UnsupportedEnforcement(
                "Docker image push",
            ));
        }
        let Some(directory) = request.docker_config() else {
            return Err(EvalExecutionError::UnsupportedEnforcement(
                "Docker image push without an explicit credential directory",
            ));
        };
        docker_command_bounded_with_env(
            self.clock.clone(),
            arguments,
            "DOCKER_CONFIG",
            directory,
            "task image publication",
            request.deadline(),
        )
    }

    fn create(&self, request: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
        let deadline_ns = request
            .deadline()
            .map(|deadline| provider_deadline_ns(&self.clock, deadline));
        if request.network_lease() == Some(PUBLIC_NETWORK_LEASE) {
            let bound = match deadline_ns {
                Some(deadline_ns) => {
                    remaining_provider_deadline(&self.clock, deadline_ns, PUBLIC_NETWORK_LEASE)?
                }
                None => PUBLIC_NETWORK_ENSURE_BOUND,
            };
            ensure_public_network_bounded(self.clock.clone(), bound)?;
        }
        docker_command_bounded_for_phase(
            self.clock.clone(),
            request.public_arguments().iter().cloned(),
            request
                .creation_target()
                .unwrap_or("task container creation"),
            request
                .creation_phase()
                .unwrap_or(EvalExecutionPhase::CollectionHook),
            match deadline_ns {
                Some(deadline_ns) => Some(remaining_provider_deadline(
                    &self.clock,
                    deadline_ns,
                    PUBLIC_NETWORK_LEASE,
                )?),
                None => None,
            },
        )
    }

    fn compensate_create_timeout(
        &self,
        request: &DockerCreateRequest,
        cleanup_deadline: Duration,
    ) -> Result<(), EvalExecutionError> {
        let target =
            request
                .creation_target()
                .ok_or_else(|| EvalExecutionError::ContainerTeardown {
                    container: "unknown Docker create target".to_owned(),
                    reason: "bounded Docker create did not identify its cleanup target".to_owned(),
                })?;
        compensate_late_docker_create(self.clock.clone(), target, cleanup_deadline)
    }

    fn start(&self, request: &DockerStartRequest) -> Result<(), EvalExecutionError> {
        docker_command_bounded(
            self.clock.clone(),
            ["start".to_owned(), request.container().to_owned()],
            request.container(),
            request.deadline(),
        )
    }

    fn exec(&self, request: &DockerExecRequest) -> Result<(), EvalExecutionError> {
        if let Some(timeout) = request.deadline() {
            // Health probes run under the container's staged command authority
            // so a probe deadline stops the exact in-container process group
            // with proof instead of removing the task container and its
            // evidence (pinned Harbor preserves the environment on probe
            // timeout). Every other phase keeps the plain bounded exec.
            if request.phase() == EvalExecutionPhase::Healthcheck {
                return docker_exec_health_probe_bounded(
                    self.clock.clone(),
                    request,
                    "run planned Docker phase",
                    timeout,
                );
            }
            let arguments = docker_exec_arguments(request);
            let references = arguments.iter().map(String::as_str).collect::<Vec<_>>();
            return docker_exec_bounded(
                self.clock.clone(),
                request.container(),
                &references,
                "run planned Docker phase",
                request.phase(),
                timeout,
                request.secret_environment(),
            );
        }
        let arguments = docker_exec_arguments(request);
        let mut command = Command::new("docker");
        command.args(&arguments);
        run_docker_exec_without_deadline(
            self.clock.clone(),
            command,
            request.container(),
            request.phase(),
            request.secret_environment(),
        )
    }

    fn exec_verifier(&self, request: &DockerExecRequest) -> Result<i32, EvalExecutionError> {
        docker_exec_verifier_status(self.clock.clone(), request)
    }

    fn exec_captured(
        &self,
        request: &DockerExecRequest,
    ) -> Result<DockerExecOutput, EvalExecutionError> {
        if request.phase() == EvalExecutionPhase::Verifier {
            return Err(EvalExecutionError::UnsupportedEnforcement(
                "verifier-specific captured Docker execution",
            ));
        }
        docker_exec_captured(
            self.clock.clone(),
            request.container(),
            docker_exec_arguments(request),
            request.phase(),
            request.deadline(),
            request.secret_environment(),
            self.cancellation.as_ref(),
        )
    }

    fn exec_captured_async<'a>(
        &'a self,
        request: &'a DockerExecRequest,
        cleanup: &'a mut Option<DockerCommandCleanup>,
    ) -> std::pin::Pin<
        Box<dyn std::future::Future<Output = Result<DockerExecOutput, EvalExecutionError>> + 'a>,
    > {
        Box::pin(async move {
            if request.phase() == EvalExecutionPhase::Verifier {
                return Err(EvalExecutionError::UnsupportedEnforcement(
                    "verifier-specific captured Docker execution",
                ));
            }
            docker_exec_captured_async(
                self.clock.clone(),
                request.container(),
                docker_exec_arguments(request),
                request.phase(),
                request.deadline(),
                request.secret_environment(),
                cleanup,
            )
            .await
        })
    }

    fn exec_live_command_async<'a>(
        &'a self,
        request: &'a DockerExecRequest,
        is_command_deadline: bool,
        cleanup: &'a mut Option<DockerCommandCleanup>,
    ) -> std::pin::Pin<
        Box<dyn std::future::Future<Output = Result<DockerExecOutput, EvalExecutionError>> + 'a>,
    > {
        Box::pin(super::super::command_timeout::execute(
            self.clock.clone(),
            request,
            is_command_deadline,
            cleanup,
        ))
    }

    fn start_command_session_async<'a>(
        &'a self,
        request: &'a DockerExecRequest,
        cleanup: &'a mut Option<DockerCommandCleanup>,
    ) -> super::super::DockerCommandSessionStartFuture<'a> {
        Box::pin(super::super::command_timeout::start_session(
            self.clock.clone(),
            request,
            cleanup,
        ))
    }

    fn container_label_probe(
        &self,
        container: &str,
        label_key: &str,
        deadline: Duration,
    ) -> Result<super::ContainerLabelProbe, EvalExecutionError> {
        docker_container_label_probe(self.clock.clone(), container, label_key, deadline)
    }

    fn exec_verifier_captured(
        &self,
        request: &DockerExecRequest,
    ) -> Result<DockerExecOutput, EvalExecutionError> {
        if request.phase() != EvalExecutionPhase::Verifier {
            return Err(EvalExecutionError::InvalidRecipe("captured verifier phase"));
        }
        let output = docker_exec_verifier_output(self.clock.clone(), request, true)?;
        Ok(DockerExecOutput::new(
            output.exit_code(),
            redact_docker_output(output.stdout().to_vec(), request.secret_environment())?,
            redact_docker_output(output.stderr().to_vec(), request.secret_environment())?,
        ))
    }

    fn exec_verifier_retained(
        &self,
        request: &DockerExecRequest,
    ) -> Result<super::super::RetainedVerifierExec, EvalExecutionError> {
        if request.phase() != EvalExecutionPhase::Verifier {
            return Err(EvalExecutionError::InvalidRecipe("retained verifier phase"));
        }
        let (status, mut output) = docker_exec_verifier_retained(self.clock.clone(), request)?;
        redact_retained_output(&mut output.stdout, request.secret_environment());
        redact_retained_output(&mut output.stderr, request.secret_environment());
        Ok(super::super::RetainedVerifierExec::new(
            status,
            Some(output),
        ))
    }

    fn copy(&self, request: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
        docker_command_bounded(
            self.clock.clone(),
            request.public_arguments().iter().cloned(),
            "Docker file transfer",
            request.deadline(),
        )
    }

    #[cfg(unix)]
    fn install_verifier_tests(
        &self,
        container: &str,
        source: &Path,
        deadline: Option<Duration>,
    ) -> Result<(), EvalExecutionError> {
        let archive = verifier_tests_archive(source)?;
        let mut staging = tempfile::NamedTempFile::new()
            .map_err(|_| EvalExecutionError::Materialization("verifier test archive".to_owned()))?;
        staging
            .write_all(&archive)
            .and_then(|()| staging.flush())
            .map_err(|_| EvalExecutionError::Materialization("verifier test archive".to_owned()))?;
        let reopened = staging
            .reopen()
            .map_err(|_| EvalExecutionError::Materialization("verifier test archive".to_owned()))?;
        let arguments = vec!["cp".to_owned(), "-".to_owned(), format!("{container}:/")];
        let mut command = Command::new("docker");
        command
            .args(&arguments)
            .stdin(Stdio::from(reopened))
            .stdout(Stdio::null());
        // Installing verifier tests is verifier work, like its sibling setup
        // steps: a timeout here scores as `VerifierFailed`.
        let phase = EvalExecutionPhase::Verifier;
        let Some(deadline) = deadline else {
            return run_docker_exec_without_deadline(
                self.clock.clone(),
                command,
                container,
                phase,
                &BTreeMap::new(),
            );
        };
        let (status, diagnostic) = docker_output_command_bounded_retention(
            self.clock.clone(),
            command,
            container,
            phase,
            deadline,
            &mut std::io::sink(),
            usize::MAX,
            &mut std::io::sink(),
            usize::MAX,
            self.cancellation.as_ref(),
            DiagnosticRetention::Tail,
        )?;
        docker_command_status(status, &diagnostic, &arguments, container, phase)
    }

    fn container_workdir(&self, container: &str) -> Result<String, EvalExecutionError> {
        let output = docker(
            self.clock.clone(),
            [
                "container",
                "inspect",
                "--format",
                "{{.Config.WorkingDir}}",
                container,
            ],
            "inspect task container workdir",
        )?;
        let workdir = std::str::from_utf8(&output)
            .map_err(|error| EvalExecutionError::Materialization(error.to_string()))?
            .trim();
        Ok(if workdir.is_empty() {
            "/".to_owned()
        } else {
            workdir.to_owned()
        })
    }

    fn container_workdir_bounded(
        &self,
        container: &str,
        deadline: Duration,
    ) -> Result<String, EvalExecutionError> {
        let output = docker_output_bounded(
            self.clock.clone(),
            [
                "container".to_owned(),
                "inspect".to_owned(),
                "--format".to_owned(),
                "{{.Config.WorkingDir}}".to_owned(),
                container.to_owned(),
            ],
            container,
            EvalExecutionPhase::CollectionHook,
            Some(deadline),
        )?;
        let workdir = std::str::from_utf8(&output)
            .map_err(|error| EvalExecutionError::Materialization(error.to_string()))?
            .trim();
        Ok(if workdir.is_empty() {
            "/".to_owned()
        } else {
            workdir.to_owned()
        })
    }

    fn copy_archive(
        &self,
        container: &str,
        source: &str,
    ) -> Result<Box<dyn Read>, EvalExecutionError> {
        self.copy_archive_with_deadline(container, source, None)
    }

    fn copy_archive_bounded(
        &self,
        container: &str,
        source: &str,
        deadline: Duration,
    ) -> Result<Box<dyn Read>, EvalExecutionError> {
        self.copy_archive_to_file_bounded(
            container,
            source,
            EvalExecutionPhase::CollectionHook,
            deadline,
        )
    }

    fn remove(&self, request: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
        let deadline_ns = request
            .deadline()
            .map(|deadline| provider_deadline_ns(&self.clock, deadline));
        if let Some(trial_label) = request.owned_image_trial() {
            let tag = request
                .public_arguments()
                .last()
                .ok_or(EvalExecutionError::InvalidRecipe("owned image tag"))?;
            let deadline = deadline_ns.ok_or(EvalExecutionError::InvalidRecipe(
                "owned image inspection deadline",
            ))?;
            let mut label = Vec::new();
            // The complete raw capture serves both the exact absence match
            // and the reported failure, which redacts it whole before its
            // display cut; a raw prefix could orphan a credential at the cut.
            let (status, diagnostic) = docker_output_stream_bounded_complete(
                self.clock.clone(),
                &[
                    "image".to_owned(),
                    "inspect".to_owned(),
                    tag.clone(),
                    "--format".to_owned(),
                    r#"{{ index .Config.Labels "aiperf.eval.trial" }}"#.to_owned(),
                ],
                tag,
                EvalExecutionPhase::CollectionHook,
                remaining_provider_deadline(&self.clock, deadline, tag)?,
                &mut label,
                MAX_DOCKER_COMMAND_OUTPUT_BYTES,
                "docker",
                self.cancellation.as_ref(),
            )?;
            if status.success() {
                confirm_owned_image_label(tag, &label, trial_label)?;
            } else if is_exact_missing_image_diagnostic(&diagnostic, tag, &label) {
                return Ok(());
            } else {
                return Err(EvalExecutionError::ProcessFailure(docker_command_failure(
                    "docker image",
                    tag,
                    EvalExecutionPhase::CollectionHook,
                    &status.to_string(),
                    &String::from_utf8_lossy(&diagnostic),
                )));
            }
        }
        let remaining = deadline_ns
            .map(|deadline| {
                let target = request
                    .public_arguments()
                    .last()
                    .map_or("Docker lease", String::as_str);
                remaining_provider_deadline(&self.clock, deadline, target)
            })
            .transpose()?;
        let removal = if let Some(timeout) = remaining {
            docker_remove_bounded(
                self.clock.clone(),
                request
                    .public_arguments()
                    .iter()
                    .map(String::as_str)
                    .collect(),
                timeout,
            )
        } else {
            docker(
                self.clock.clone(),
                request.public_arguments().iter().map(String::as_str),
                "remove Docker lease",
            )
            .map(|_| ())
        };
        match removal {
            Ok(_) => Ok(()),
            Err(EvalExecutionError::ProcessFailure(error))
                if error
                    .strip_prefix("docker remove Docker lease: ")
                    .is_some_and(|diagnostic| {
                        request.public_arguments().last().is_some_and(|target| {
                            reports_absent_resource(
                                diagnostic.as_bytes(),
                                target,
                                request
                                    .public_arguments()
                                    .first()
                                    .is_some_and(|argument| argument == "image"),
                            )
                        })
                    }) =>
            {
                Ok(())
            }
            Err(error) => Err(error),
        }
    }
}

pub(super) fn docker_cli_native_graph_no_egress_profile(
    plan: &BenchmarkExecutionPlan,
) -> Result<ProviderProfile, EvalExecutionError> {
    if !plan.environment().network().is_no_network() || !plan.agent().network().is_no_network() {
        return Err(EvalExecutionError::UnsupportedEnforcement(
            "model endpoint isolation",
        ));
    }
    ProviderProfile::new(
        "docker-cli-native-graph-no-adapter-egress",
        vec![ProviderCapability::ModelEndpointIsolation],
    )
    .and_then(|profile| {
        profile.with_model_endpoint_isolation(ModelEndpointIsolationProof::NoAdapterEgress)
    })
    .map_err(|_| EvalExecutionError::UnsupportedEnforcement("model endpoint isolation"))
}

impl DockerComposeRuntime for DockerCliRuntime {
    fn compose_config(
        &self,
        request: &DockerComposeConfigRequest,
    ) -> Result<Vec<u8>, EvalExecutionError> {
        let generated = request
            .project_directory()
            .join("aiperf.generated.compose.yaml");
        fs::write(&generated, request.generated_definition())
            .map_err(|error| EvalExecutionError::Materialization(error.to_string()))?;
        let arguments = compose_arguments(
            request.project(),
            request.project_directory(),
            &generated,
            request.overlay_definition(),
        );
        compose_config_command_bounded(
            self.clock.clone(),
            arguments.into_iter().chain([
                "config".to_owned(),
                "--format".to_owned(),
                "json".to_owned(),
                "--no-interpolate".to_owned(),
            ]),
            request.project().as_str(),
            EvalExecutionPhase::Healthcheck,
            request.deadline(),
        )
    }

    fn compose_build(&self, request: &DockerComposeBuildRequest) -> Result<(), EvalExecutionError> {
        let arguments = compose_project_arguments(request.project(), request.project_directory())
            .into_iter()
            .chain(["build".to_owned()]);
        compose_command_bounded(
            self.clock.clone(),
            arguments,
            request.project().as_str(),
            EvalExecutionPhase::Healthcheck,
            request.deadline(),
        )
    }

    fn compose_up(&self, request: &DockerComposeUpRequest) -> Result<(), EvalExecutionError> {
        let arguments = compose_project_arguments(request.project(), request.project_directory())
            .into_iter()
            .chain(["up".to_owned(), "--detach".to_owned(), "--wait".to_owned()]);
        compose_command_bounded(
            self.clock.clone(),
            arguments,
            request.project().as_str(),
            EvalExecutionPhase::Healthcheck,
            request.deadline(),
        )
    }

    fn compose_exec(&self, request: &DockerComposeExecRequest) -> Result<(), EvalExecutionError> {
        let deadline_ns = request
            .deadline()
            .map(|deadline| provider_deadline_ns(&self.clock, deadline));
        let container = compose_service_container(
            self.clock.clone(),
            request.project(),
            request.service(),
            request.phase(),
            remaining_optional_provider_deadline(&self.clock, deadline_ns, request.project())?,
        )?;
        self.exec(
            &DockerExecRequest::new(
                container,
                request.public_arguments().iter().cloned(),
                request.public_environment().clone(),
                request.secret_environment().clone(),
            )
            .with_phase(
                request.phase(),
                request.user(),
                request.workdir(),
                "default",
                remaining_optional_provider_deadline(&self.clock, deadline_ns, request.project())?,
            ),
        )
    }

    fn compose_exec_verifier(
        &self,
        request: &DockerComposeExecRequest,
    ) -> Result<i32, EvalExecutionError> {
        let deadline_ns = request
            .deadline()
            .map(|deadline| provider_deadline_ns(&self.clock, deadline));
        let lookup_deadline =
            compose_verifier_lookup_deadline(&self.clock, deadline_ns, request.project())?;
        let container = compose_service_container(
            self.clock.clone(),
            request.project(),
            request.service(),
            request.phase(),
            Some(lookup_deadline),
        )?;
        self.exec_verifier(
            &DockerExecRequest::new(
                container,
                request.public_arguments().iter().cloned(),
                request.public_environment().clone(),
                request.secret_environment().clone(),
            )
            .with_phase(
                request.phase(),
                request.user(),
                request.workdir(),
                "default",
                remaining_optional_provider_deadline(&self.clock, deadline_ns, request.project())?,
            ),
        )
    }

    fn compose_adapter_spawner(
        &self,
        request: &DockerComposeAdapterSpawnerRequest,
        authorization: &crate::execution::contracts::adapter_supervision::NativeGraphAdapterAuthorization,
    ) -> Result<Rc<dyn AdapterSpawner>, EvalExecutionError> {
        let container = compose_service_container(
            self.clock.clone(),
            request.project(),
            request.service(),
            EvalExecutionPhase::CollectionHook,
            Some(request.deadline()),
        )?;
        self.adapter_spawner(
            &DockerAdapterSpawnerRequest::new(container, request.project().clone())?
                .with_user(request.user())
                .with_workdir(request.workdir()),
            authorization,
        )
    }

    fn compose_copy_archive(
        &self,
        request: &DockerComposeArchiveRequest,
    ) -> Result<Box<dyn Read>, EvalExecutionError> {
        let container = compose_service_container(
            self.clock.clone(),
            request.project(),
            request.service(),
            EvalExecutionPhase::CollectionHook,
            None,
        )?;
        self.copy_archive(&container, request.source())
    }

    fn compose_copy_archive_bounded(
        &self,
        request: &DockerComposeArchiveRequest,
        phase: EvalExecutionPhase,
        deadline: Duration,
    ) -> Result<Box<dyn Read>, EvalExecutionError> {
        let deadline_ns = provider_deadline_ns(&self.clock, deadline);
        let container = compose_service_container(
            self.clock.clone(),
            request.project(),
            request.service(),
            phase,
            Some(remaining_provider_deadline(
                &self.clock,
                deadline_ns,
                request.project().as_str(),
            )?),
        )?;
        self.copy_archive_to_file_bounded(
            &container,
            request.source(),
            phase,
            remaining_provider_deadline(&self.clock, deadline_ns, request.project().as_str())?,
        )
    }

    fn compose_copy_into(
        &self,
        request: &DockerComposeCopyRequest,
    ) -> Result<(), EvalExecutionError> {
        let deadline_ns = request
            .deadline()
            .map(|deadline| provider_deadline_ns(&self.clock, deadline));
        let container = compose_service_container(
            self.clock.clone(),
            request.project(),
            request.service(),
            EvalExecutionPhase::CollectionHook,
            remaining_optional_provider_deadline(&self.clock, deadline_ns, request.project())?,
        )?;
        let arguments = vec![
            "cp".to_owned(),
            request.source().to_owned(),
            format!("{container}:{}", request.destination()),
        ];
        docker_command_bounded(
            self.clock.clone(),
            arguments,
            request.project().as_str(),
            remaining_optional_provider_deadline(&self.clock, deadline_ns, request.project())?,
        )
    }

    fn compose_stop_service(
        &self,
        request: &DockerComposeStopRequest,
    ) -> Result<(), EvalExecutionError> {
        self.compose_stop_service_bounded(request)
    }

    fn compose_stop_service_bounded(
        &self,
        request: &DockerComposeStopRequest,
    ) -> Result<(), EvalExecutionError> {
        let deadline_ns = request
            .deadline()
            .map(|deadline| provider_deadline_ns(&self.clock, deadline));
        // Stopping the main service runs mid-collection, between the main
        // and non-main service hooks; it is not post-trial cleanup.
        let container = compose_service_container(
            self.clock.clone(),
            request.project(),
            request.service(),
            EvalExecutionPhase::CollectionHook,
            remaining_optional_provider_deadline(&self.clock, deadline_ns, request.project())?,
        )?;
        let deadline =
            remaining_optional_provider_deadline(&self.clock, deadline_ns, request.project())?;
        let arguments = compose_stop_arguments(&container, deadline);
        docker_command_bounded_for_phase(
            self.clock.clone(),
            arguments,
            request.project().as_str(),
            EvalExecutionPhase::CollectionHook,
            deadline,
        )
    }

    fn compose_down(&self, request: &DockerComposeDownRequest) -> Result<(), EvalExecutionError> {
        let mut arguments =
            compose_project_arguments(request.project(), request.project_directory());
        arguments.extend([
            "down".to_owned(),
            "--volumes".to_owned(),
            "--remove-orphans".to_owned(),
            "--timeout".to_owned(),
            request.container_grace().as_secs().to_string(),
        ]);
        compose_command_bounded(
            self.clock.clone(),
            arguments,
            request.project().as_str(),
            EvalExecutionPhase::Cleanup,
            request.deadline(),
        )
    }

    fn compose_owned_resources(
        &self,
        project: &ComposeProjectId,
        phase: EvalExecutionPhase,
        deadline: Duration,
    ) -> Result<super::super::OwnedComposeResources, EvalExecutionError> {
        let filters = compose_ownership_filters(project);
        let deadline_ns = self
            .clock
            .now_ns()
            .saturating_add(deadline.as_nanos().min(i64::MAX as u128) as i64);
        let resources = |kind: &str, extra: &[&str]| -> Result<Vec<String>, EvalExecutionError> {
            let is_volume = kind == "volume";
            let mut arguments = vec![kind.to_owned(), "ls".to_owned(), "-q".to_owned()];
            if !is_volume {
                arguments.push("--no-trunc".to_owned());
            }
            arguments.extend(extra.iter().map(|value| (*value).to_owned()));
            for filter in &filters {
                arguments.extend(["--filter".to_owned(), filter.clone()]);
            }
            let output = docker_output_bounded(
                self.clock.clone(),
                arguments,
                project.as_str(),
                phase,
                Some(remaining_provider_deadline(
                    &self.clock,
                    deadline_ns,
                    project.as_str(),
                )?),
            )?;
            let target = format!("Compose {kind} listing for {}", project.as_str());
            if is_volume {
                parse_compose_volume_names(&output, &target)
            } else {
                parse_exact_ids(&output, &target)
            }
        };
        Ok(super::super::OwnedComposeResources::new(
            resources("container", &["--all"])?,
            resources("network", &[])?,
            resources("volume", &[])?,
        ))
    }

    fn compose_owned_image_tags(
        &self,
        project: &ComposeProjectId,
        trial_label: &str,
        deadline: Duration,
    ) -> Result<Vec<String>, EvalExecutionError> {
        let output = docker_output_bounded(
            self.clock.clone(),
            vec![
                "image".to_owned(),
                "ls".to_owned(),
                "--format".to_owned(),
                "{{.Repository}}:{{.Tag}}".to_owned(),
                "--filter".to_owned(),
                format!("label=aiperf.eval.trial={trial_label}"),
            ],
            project.as_str(),
            EvalExecutionPhase::Cleanup,
            Some(deadline),
        )?;
        Ok(String::from_utf8_lossy(&output)
            .lines()
            .filter(|tag| !tag.is_empty() && !tag.contains("<none>"))
            .map(str::to_owned)
            .collect())
    }
}

impl DockerCliRuntime {
    fn copy_archive_with_deadline(
        &self,
        container: &str,
        source: &str,
        _: Option<Duration>,
    ) -> Result<Box<dyn Read>, EvalExecutionError> {
        // Stderr goes to an anonymous file, not a pipe: no reader thread or
        // pipe EOF can hold the archive reader's finish or drop after the CLI
        // exits, even when a descendant inherited the descriptor.
        let stderr = tempfile::tempfile().map_err(|_| {
            EvalExecutionError::ArtifactCollection(
                "could not allocate docker artifact archive diagnostics".to_owned(),
            )
        })?;
        let diagnostics = stderr.try_clone().map_err(|_| {
            EvalExecutionError::ArtifactCollection(
                "could not retain docker artifact archive diagnostics".to_owned(),
            )
        })?;
        let mut child = Command::new("docker")
            .args(["cp", &format!("{container}:{source}"), "-"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::from(stderr))
            .spawn()
            .map_err(|_| {
                EvalExecutionError::ProcessSpawn("docker collect artifact archive".to_owned())
            })?;
        let Some(stdout) = child.stdout.take() else {
            let _ = child.kill();
            let _ = child.wait();
            return Err(EvalExecutionError::ArtifactCollection(
                "docker collect artifact archive did not provide stdout".to_owned(),
            ));
        };
        Ok(Box::new(DockerArchiveReader {
            child,
            stdout,
            diagnostics,
            container: container.to_owned(),
            is_complete: false,
        }))
    }

    fn copy_archive_to_file_bounded(
        &self,
        container: &str,
        source: &str,
        phase: EvalExecutionPhase,
        deadline: Duration,
    ) -> Result<Box<dyn Read>, EvalExecutionError> {
        let mut archive = NamedTempFile::new().map_err(|error| {
            EvalExecutionError::ArtifactCollection(format!(
                "could not allocate bounded artifact archive: {error}"
            ))
        })?;
        // The complete raw capture serves both the exact missing-file match
        // and the reported failure, which redacts it whole before its display
        // cut; a raw prefix could orphan a credential at the cut.
        let (status, diagnostic) = docker_output_stream_bounded_complete(
            self.clock.clone(),
            &[
                "cp".to_owned(),
                format!("{container}:{source}"),
                "-".to_owned(),
            ],
            container,
            phase,
            deadline,
            archive.as_file_mut(),
            MAX_DOCKER_ARCHIVE_BYTES,
            "docker",
            self.cancellation.as_ref(),
        )?;
        if !status.success() {
            if is_exact_missing_reward_diagnostic(
                &diagnostic,
                source,
                container,
                archive
                    .as_file()
                    .metadata()
                    .is_ok_and(|metadata| metadata.len() == 0),
            ) {
                return Err(EvalExecutionError::ArtifactNotFound(source.to_owned()));
            }
            return Err(EvalExecutionError::ProcessFailure(docker_command_failure(
                "docker cp",
                container,
                phase,
                &status.to_string(),
                &String::from_utf8_lossy(&diagnostic),
            )));
        }
        archive
            .as_file_mut()
            .seek(SeekFrom::Start(0))
            .map_err(|error| EvalExecutionError::ArtifactCollection(error.to_string()))?;
        Ok(Box::new(BoundedArchiveReader { archive }))
    }
}

/// Ensures [`PUBLIC_NETWORK_LEASE`] exists as a routable bridge, creating it
/// on first use (a concurrent creator's network is adopted on re-inspect).
/// An existing network of that name that is not a non-internal `bridge` is
/// refused rather than silently adopted.
fn ensure_public_network_bounded(
    clock: Rc<dyn Clock>,
    deadline: Duration,
) -> Result<(), EvalExecutionError> {
    let deadline_ns = provider_deadline_ns(&clock, deadline);
    // This existing synchronous transport returns ready futures; the shared
    // policy also serves the async task mechanism without blocking its worker.
    futures::executor::block_on(ensure_public_network_with(|arguments| {
        std::future::ready((|| {
            let remaining = remaining_provider_deadline(&clock, deadline_ns, PUBLIC_NETWORK_LEASE)?;
            let is_inspect = arguments.get(1) == Some(&"inspect");
            let arguments = arguments.iter().map(|argument| (*argument).to_owned());
            if is_inspect {
                docker_output_bounded(
                    clock.clone(),
                    arguments,
                    PUBLIC_NETWORK_LEASE,
                    EvalExecutionPhase::CollectionHook,
                    Some(remaining),
                )
            } else {
                docker_command_bounded(
                    clock.clone(),
                    arguments,
                    PUBLIC_NETWORK_LEASE,
                    Some(remaining),
                )
                .map(|()| Vec::new())
            }
        })())
    }))
}

#[cfg(test)]
mod local_image_identity_format_tests {
    use super::LOCAL_IMAGE_IDENTITY_FORMAT;

    /// A local image to execute the template against: an explicitly named image,
    /// else a small image already in the daemon's store. `None` skips.
    fn probe_image() -> Option<String> {
        if let Ok(image) = std::env::var("AIPERF_L2_PROOF_IMAGE") {
            return Some(image);
        }
        // Any image the daemon already holds will do; the probe only needs one
        // whose inspect has no `Variant` key, which is every ordinary image.
        let listed = std::process::Command::new("docker")
            .args(["image", "ls", "--quiet", "--no-trunc"])
            .output()
            .ok()?;
        if !listed.status.success() {
            return None;
        }
        String::from_utf8(listed.stdout)
            .ok()?
            .lines()
            .map(str::trim)
            .find(|line| !line.is_empty())
            .map(str::to_owned)
    }

    /// Executes the template through the daemon rather than inspecting its
    /// literal. The literal pin above cannot see a Go-template error: a bare
    /// `.Variant` renders fine as text and exits 1 only when Docker evaluates
    /// it against an image whose inspect has no such key.
    #[test]
    fn the_template_executes_against_a_real_image_without_a_variant() {
        let Some(image) = probe_image() else {
            eprintln!("no local image to probe; skipping the daemon-executed template check");
            return;
        };
        let output = std::process::Command::new("docker")
            .args([
                "image",
                "inspect",
                "--format",
                LOCAL_IMAGE_IDENTITY_FORMAT,
                "--",
                &image,
            ])
            .output()
            .expect("run docker image inspect");
        assert!(
            output.status.success(),
            "the template must evaluate against {image}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let identity = crate::execution::contracts::execution::parse_docker_local_image_inspect(
            &output.stdout,
        )
        .unwrap_or_else(|error| {
            panic!(
                "the template's own output must parse: {error}; got {}",
                String::from_utf8_lossy(&output.stdout)
            )
        });
        // Cross-check against the image's own variant rather than assuming the
        // probe is variant-free: the daemon may hold any image, and the point is
        // that the template reports what the image declares, safely.
        let declared = std::process::Command::new("docker")
            .args([
                "image",
                "inspect",
                "--format",
                r#"{{json (index . "Variant")}}"#,
                "--",
                &image,
            ])
            .output()
            .expect("inspect the probe image's variant");
        let declared = String::from_utf8_lossy(&declared.stdout);
        let declared = declared.trim().trim_matches('"');
        let declared = (!declared.is_empty() && declared != "null").then_some(declared);
        assert_eq!(identity.variant(), declared);
        assert!(!identity.image_id().is_empty());
    }

    /// The guard that refuses a variant-bearing image before publication reads
    /// the daemon's `Variant`. A template that stops requesting it would leave
    /// the parser reporting `None` for every image and silently disable that
    /// guard, so the request is pinned here rather than left to review.
    ///
    /// The lookup must go through `index`: `{{json .Variant}}` exits 1 with
    /// `map has no entry for key "Variant"` on every image whose inspect has no
    /// such key — ordinary amd64 and locally built images included.
    #[test]
    fn the_local_image_inspect_template_requests_the_variant_safely() {
        assert!(
            LOCAL_IMAGE_IDENTITY_FORMAT.contains(r#""Variant":{{json (index . "Variant")}}"#),
            "the template must request .Variant through index: {LOCAL_IMAGE_IDENTITY_FORMAT}"
        );
        assert!(
            !LOCAL_IMAGE_IDENTITY_FORMAT.contains(r#"{{json .Variant}}"#),
            "a bare .Variant exits 1 when the key is absent: {LOCAL_IMAGE_IDENTITY_FORMAT}"
        );
        for field in [
            r#""Id":{{json .Id}}"#,
            r#""Os":{{json .Os}}"#,
            r#""Architecture":{{json .Architecture}}"#,
        ] {
            assert!(
                LOCAL_IMAGE_IDENTITY_FORMAT.contains(field),
                "the template must keep requesting {field}: {LOCAL_IMAGE_IDENTITY_FORMAT}"
            );
        }
    }
}

#[cfg(test)]
mod prebuilt_image_tests {
    use super::{
        SELECTED_IMAGE_DESCRIPTOR_FORMAT, SELECTED_IMAGE_INSPECT_FORMAT, decode_image_lookup,
        observe_selected_image_with, resolve_prebuilt_image_with, unavailable_selected_descriptor,
    };
    use crate::execution::contracts::execution::DockerLocalImageIdentity;
    use crate::model::wire::execution_error::EvalExecutionError;
    use aiperf_core::clock::SimClock;
    use std::{
        cell::{Cell, RefCell},
        time::Duration,
    };

    fn inspected() -> DockerLocalImageIdentity {
        DockerLocalImageIdentity::new(
            format!("sha256:{}", "a".repeat(64)),
            "linux".into(),
            "amd64".into(),
        )
    }

    #[test]
    fn optional_descriptor_absence_never_swallows_authority_or_identity_failures() {
        let unavailable = b"template parsing error: template: :1:5: executing \"\" at <.ImageManifestDescriptor>: can't evaluate field ImageManifestDescriptor in type types.ContainerJSON\n";
        assert!(unavailable_selected_descriptor(unavailable, b""));
        assert!(!unavailable_selected_descriptor(
            unavailable,
            b"partial output"
        ));
        for failure in [
            "Error response from daemon: No such container: private-probe",
            "Error response from daemon: authorization denied",
            "error during connect: TLS handshake failed",
            "template parsing error: template: :1: function InvalidFunction not defined",
            "Error response from daemon: template parsing error: template: can't evaluate field ImageManifestDescriptor in type forged",
        ] {
            assert!(
                !unavailable_selected_descriptor(failure.as_bytes(), b""),
                "not optional capability absence"
            );
        }
        assert!(SELECTED_IMAGE_INSPECT_FORMAT.contains(".Config.WorkingDir"));
        assert!(!SELECTED_IMAGE_INSPECT_FORMAT.contains(".Env"));
        assert!(!SELECTED_IMAGE_INSPECT_FORMAT.contains(".Labels"));
        assert!(!SELECTED_IMAGE_DESCRIPTOR_FORMAT.contains(".Annotations"));
    }

    #[test]
    fn stopped_probe_qualifies_real_selector_and_does_not_invent_old_api_platform() {
        for platform in ["", "linux/arm64/v8", "aarch64"] {
            let clock = SimClock::new();
            let calls = RefCell::new(Vec::new());
            let selector = format!("sha256:{}", "a".repeat(64));
            let created = "c".repeat(64);
            let selected = observe_selected_image_with(
                &clock, "private-probe", &selector, platform, Duration::from_secs(30),
                |arguments, remaining| {
                    calls.borrow_mut().push("create");
                    assert_eq!(remaining, Duration::from_secs(30));
                    assert_eq!(arguments, [
                        "create", "--name", "private-probe", "--pull=never", "--network=none", "--no-healthcheck",
                        "--cap-drop=ALL", "--security-opt=no-new-privileges", "--platform", platform,
                        "--entrypoint", "/__aiperf_metadata_probe_never_started__", &selector, "metadata-only",
                    ]);
                    clock.advance_to(10_000_000_000);
                    Ok(format!("{created}\n").into_bytes())
                },
                |container, remaining| {
                    calls.borrow_mut().push("inspect");
                    assert_eq!(container, created);
                    assert_eq!(remaining, Duration::from_secs(20));
                    Ok(serde_json::to_vec(&serde_json::json!({
                        "Id": created, "Image": selector,
                        "State": {"Running": false, "Status": "created"},
                        "Config": {"WorkingDir": "/selected-checker", "Env": ["PRIVATE=SELECTED_ENV_CANARY"]},
                    })).unwrap())
                },
            ).unwrap();
            assert_eq!(*calls.borrow(), ["create", "inspect"]);
            assert_eq!(selected.image_id(), selector);
            assert_eq!(selected.platform_argument(), platform);
            assert_eq!(selected.working_directory(), "/selected-checker");
            assert!(selected.observed_platform().is_none());
            assert!(selected.observed_manifest_digest().is_none());
            assert!(
                !serde_json::to_string(&selected)
                    .unwrap()
                    .contains("SELECTED_ENV_CANARY")
            );
        }
    }

    #[test]
    fn stopped_probe_rejects_a_different_container_incarnation() {
        let clock = SimClock::new();
        let selector = format!("sha256:{}", "a".repeat(64));
        let result = observe_selected_image_with(
            &clock,
            "private-probe",
            &selector,
            "linux/arm64/v8",
            Duration::from_secs(30),
            |_, _| Ok(format!("{}\n", "c".repeat(64)).into_bytes()),
            |_, _| {
                Ok(serde_json::to_vec(&serde_json::json!({
                    "Id": "d".repeat(64), "Image": selector,
                    "State": {"Running": false, "Status": "created"},
                    "Config": {"WorkingDir": "/wrong-incarnation"},
                }))
                .unwrap())
            },
        );
        assert!(result.is_err());
    }

    #[test]
    fn cached_prebuilt_is_inspected_without_a_pull() {
        let clock = SimClock::new();
        let calls = RefCell::new(Vec::new());
        let facts = resolve_prebuilt_image_with(
            &clock,
            "fixture:latest",
            Duration::from_secs(60),
            |image, deadline| {
                calls.borrow_mut().push((image.to_owned(), deadline));
                Ok(Some(inspected()))
            },
            |_, _| panic!("cached image cannot pull"),
            |_, _| panic!("lookup already supplies immutable facts"),
        )
        .unwrap();
        assert_eq!(facts, inspected());
        assert_eq!(
            *calls.borrow(),
            vec![("fixture:latest".into(), Duration::from_secs(60))]
        );
    }

    #[test]
    fn missing_prebuilt_pulls_then_freezes_inspected_id_under_one_budget() {
        let clock = SimClock::new();
        let calls = RefCell::new(Vec::new());
        let facts = resolve_prebuilt_image_with(
            &clock,
            "fixture:latest",
            Duration::from_secs(10),
            |image, deadline| {
                assert_eq!(image, "fixture:latest");
                calls.borrow_mut().push(("lookup", deadline.as_secs()));
                clock.advance_to(2_000_000_000);
                Ok(None)
            },
            |image, deadline| {
                assert_eq!(image, "fixture:latest");
                calls.borrow_mut().push(("pull", deadline.as_secs()));
                clock.advance_to(5_000_000_000);
                Ok(())
            },
            |image, deadline| {
                assert_eq!(image, "fixture:latest");
                calls.borrow_mut().push(("inspect", deadline.as_secs()));
                Ok(inspected())
            },
        )
        .unwrap();
        assert_eq!(facts, inspected());
        assert_eq!(
            *calls.borrow(),
            vec![("lookup", 10), ("pull", 8), ("inspect", 5)]
        );
    }

    #[test]
    fn inspection_failure_or_invalid_facts_never_authorize_a_pull() {
        for (success, diagnostic, output) in [
            (
                false,
                b"Cannot connect to daemon; fixture-secret".as_slice(),
                b"".as_slice(),
            ),
            (
                false,
                b"invalid reference format: No such image: fixture-secret".as_slice(),
                b"".as_slice(),
            ),
            (
                false,
                b"Error response from daemon: No such image: another:tag".as_slice(),
                b"".as_slice(),
            ),
            (true, b"".as_slice(), b"fixture-secret".as_slice()),
        ] {
            let clock = SimClock::new();
            let calls = Cell::new(0);
            let error = resolve_prebuilt_image_with(
                &clock,
                "fixture:latest",
                Duration::from_secs(10),
                |image, _| {
                    calls.set(calls.get() + 1);
                    decode_image_lookup(success, diagnostic, image, output)
                },
                |_, _| panic!("failed lookup grants no pull authority"),
                |_, _| panic!("failed lookup grants no next effect"),
            )
            .unwrap_err();
            assert_eq!(calls.get(), 1);
            assert!(!error.to_string().contains("fixture-secret"));
        }
    }

    #[test]
    fn zero_or_exhausted_budget_prevents_next_provider_effect() {
        let clock = SimClock::new();
        let error = resolve_prebuilt_image_with(
            &clock,
            "fixture:latest",
            Duration::ZERO,
            |_, _| panic!("zero must not look up"),
            |_, _| panic!("zero must not pull"),
            |_, _| panic!("zero must not inspect"),
        )
        .unwrap_err();
        assert!(matches!(error, EvalExecutionError::Timeout { timeout, .. } if timeout.is_zero()));
        for exhausted_after in [1, 2] {
            let clock = SimClock::new();
            let calls = Cell::new(0);
            let error = resolve_prebuilt_image_with(
                &clock,
                "fixture:latest",
                Duration::from_secs(10),
                |_, _| {
                    calls.set(1);
                    if exhausted_after == 1 {
                        clock.advance_to(10_000_000_000);
                    }
                    Ok(None)
                },
                |_, _| {
                    assert_eq!(exhausted_after, 2);
                    calls.set(2);
                    clock.advance_to(10_000_000_000);
                    Ok(())
                },
                |_, _| panic!("exhausted allowance prevents reinspection"),
            )
            .unwrap_err();
            assert!(matches!(error, EvalExecutionError::Timeout { .. }));
            assert_eq!(calls.get(), exhausted_after);
        }
    }

    #[test]
    fn cancellation_and_pull_failures_do_not_trigger_further_inspection() {
        for cancelled in [false, true] {
            let clock = SimClock::new();
            let calls = Cell::new(0);
            let error = resolve_prebuilt_image_with(
                &clock,
                "fixture:latest",
                Duration::from_secs(10),
                |_, _| {
                    calls.set(1);
                    Ok(None)
                },
                |_, _| {
                    calls.set(2);
                    Err(if cancelled {
                        EvalExecutionError::Cancelled
                    } else {
                        EvalExecutionError::UnsupportedEnforcement("Docker image pull failed")
                    })
                },
                |_, _| panic!("failed pull cannot inspect"),
            )
            .unwrap_err();
            assert_eq!(calls.get(), 2);
            assert!(!error.to_string().contains("fixture-secret"));
            if cancelled {
                assert!(matches!(error, EvalExecutionError::Cancelled));
            } else {
                assert!(matches!(
                    error,
                    EvalExecutionError::UnsupportedEnforcement(_)
                ));
            }
        }
    }
}

#[cfg(test)]
mod build_identity_tests {
    use super::{
        BuildFlight, BuildFlightLeader, build_image_id_singleflight, build_request_tag,
        docker_build_failed_step, docker_build_failure_detail, validate_pull_platform,
    };
    use crate::model::wire::execution_error::EvalExecutionError;
    use aiperf_core::clock::Clock;
    use std::rc::Rc;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    use std::time::Duration;

    /// A generous waiter allowance for tests whose leader finishes promptly.
    const TEST_WAIT_ALLOWANCE: Duration = Duration::from_secs(30);

    fn test_clock() -> Rc<dyn Clock> {
        crate::docker::frozen_clock::FrozenClock::new()
    }

    #[test]
    fn pull_platform_validation_admits_only_one_lowercase_os_architecture_pair() {
        for valid in ["linux/amd64", "linux/arm64", "linux/arm64_v8"] {
            assert!(validate_pull_platform(valid).is_ok(), "{valid}");
        }
        for invalid in [
            "",
            "linux",
            "/amd64",
            "linux/",
            "linux/amd64/extra",
            "Linux/amd64",
            "linux/AMD64",
            "--platform=linux/amd64",
            "linux/arm64;rm",
        ] {
            assert!(validate_pull_platform(invalid).is_err(), "{invalid}");
        }
    }

    #[test]
    fn build_request_tag_is_exactly_extracted() {
        let arguments = [
            "build".to_owned(),
            "--platform".to_owned(),
            "linux/arm64".to_owned(),
            "--network".to_owned(),
            "default".to_owned(),
            "--tag".to_owned(),
            "aiperf-eval-task:0123456789abcdef".to_owned(),
            "/context".to_owned(),
        ];
        assert_eq!(
            build_request_tag(&arguments).as_deref(),
            Some("aiperf-eval-task:0123456789abcdef")
        );
        // No tag or repeated tags take the plain build path.
        assert_eq!(build_request_tag(&arguments[..2]), None);
        let mut repeated = arguments.to_vec();
        repeated.extend(["--tag".to_owned(), "other:tag".to_owned()]);
        assert_eq!(build_request_tag(&repeated), None);
    }

    #[test]
    fn a_failed_leader_shares_its_exact_error_and_releases_the_tag() {
        let trials = Arc::new(AtomicUsize::new(0));
        let fail = || {
            build_image_id_singleflight(
                &test_clock(),
                "test-tag-singleflight-failure",
                TEST_WAIT_ALLOWANCE,
                None,
                || {
                    trials.fetch_add(1, Ordering::SeqCst);
                    Err(EvalExecutionError::ProcessFailure(
                        "Docker image build failed; stderr=refused".to_owned(),
                    ))
                },
            )
        };
        let first = fail();
        let second = fail();
        assert_eq!(trials.load(Ordering::SeqCst), 2, "failure is not memoized");
        assert_eq!(first, second);
        assert!(matches!(
            first,
            Err(EvalExecutionError::ProcessFailure(message)) if message.contains("refused")
        ));
    }

    #[test]
    fn an_unpublished_leader_drop_fails_its_waiters() {
        let flight = Arc::new(BuildFlight::default());
        let leader = BuildFlightLeader {
            tag: "test-tag-leader-drop".to_owned(),
            flight: flight.clone(),
        };
        drop(leader);
        let outcome = flight
            .outcome
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        assert!(matches!(
            outcome,
            Some(Err(EvalExecutionError::ProcessFailure(message))) if message.contains("without a published result")
        ));
    }

    #[test]
    fn build_failure_detail_is_bounded_redacted_and_names_the_step() {
        assert_eq!(
            docker_build_failure_detail(b""),
            "Docker image build failed; stderr=<empty>"
        );
        let buildkit = b"#9 1.2 compiling\n------\n > [4/6] RUN cargo build --release:\n0.4 error: boom\n------\nDockerfile:7\n";
        let detail = docker_build_failure_detail(buildkit);
        assert!(
            detail.starts_with("Docker image build failed at  > [4/6] RUN cargo build --release:"),
            "{detail}"
        );
        assert!(detail.contains("Dockerfile:7"), "{detail}");
        let legacy = b"Step 3/9 : RUN make\n ---> abc\nThe command '/bin/sh -c make' returned a non-zero code: 2\n";
        assert!(
            docker_build_failed_step(&String::from_utf8_lossy(legacy))
                .is_some_and(|step| step.starts_with("The command '"))
        );
        // The tail past the cap is dropped after redaction, with the marker kept.
        let long = vec![b'x'; 8192];
        let detail = docker_build_failure_detail(&long);
        assert!(detail.contains("<truncated>\n"));
        assert!(detail.len() <= 4096 + 128, "{} bytes", detail.len());
    }
}
