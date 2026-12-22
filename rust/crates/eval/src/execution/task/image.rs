// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The image a bound task's trials run ([`TaskImage`]): built per trial
//! from the member's `environment/` context alone and pinned by image ID
//! ([`build_task_image`] under [`task_image_tag`]), or the prepared ledger
//! image `aiperf eval images` recorded ([`PreparedImage`]), re-verified
//! against the daemon before any container is created from it.

use std::{borrow::Cow, time::Duration};

use crate::execution::contracts::execution::{DockerImageSelection, DockerRuntime};
use crate::execution::task_image::build_bound_task_image_for;
use crate::model::wire::execution_error::EvalExecutionError;
use crate::source::import::HarborTaskPackage;
use serde::{Deserialize, Serialize};

use crate::execution::task::harbor::BoundHarborTask;

/// The daemon-platform decision every task-image build or pull honors, shared
/// by the eager images pool and the lazy per-trial path.
pub mod platform;
/// Explicit registry publication manifests and whole-selection binding.
pub mod registry;
/// Authored and pinned-image working-directory resolution.
pub mod workdir;

pub use platform::{TaskPlatform, UnsupportedDaemonPlatform};

/// Registry image already published by separately authorized preparation.
/// Never inspected through Docker or interpreted as a Docker-local image ID.
#[derive(Clone, PartialEq, Eq)]
pub struct PreparedRegistryImage {
    /// Immutable registry manifest/config/platform tuple.
    pub identity: crate::model::wire::image::RegistryImageIdentity,
    /// Original platform manifest JSON, digest-verified during preparation.
    pub manifest_json: String,
    /// Original image config JSON, digest-verified during preparation.
    pub config_json: String,
    /// SHA-256 of the versioned prepared manifest entry (bare lowercase hex).
    pub entry_sha256: String,
    /// Whether explicitly prepared uv evidence is supported by the image ledger.
    pub uv_is_proven: bool,
}

impl std::fmt::Debug for PreparedRegistryImage {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PreparedRegistryImage")
            .field("identity", &self.identity)
            .field("manifest_bytes", &self.manifest_json.len())
            .field("config_bytes", &self.config_json.len())
            .field("entry_sha256", &self.entry_sha256)
            .field("uv_is_proven", &self.uv_is_proven)
            .finish()
    }
}

/// The image identity inspection bound before create.
pub(crate) const IMAGE_INSPECTION_TIMEOUT: Duration = Duration::from_secs(30);

/// The image a task's trials run.
#[derive(Clone, Debug, Default)]
pub enum TaskImage {
    /// Build the image from `environment/` at Provision (pinned by ID per
    /// trial) when no image ledger is supplied.
    #[default]
    Build,
    /// Run the image `aiperf eval images` prepared and recorded.
    Prepared(PreparedImage),
    /// Explicit registry-backed image; never a local build or Docker ID.
    Registry(PreparedRegistryImage),
}

/// Exact independent verifier image and directory, included in the parent image-ledger entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreparedVerifierImage {
    /// Original selected context identity, never an ambient path or image-script hash.
    pub source_digest: aiperf_core::digest::artifact_digest::ArtifactDigest,
    /// Complete parent ledger entry identity; empty only before ledger publication.
    pub entry_sha256: String,
    /// This verifier's own reviewed or absent uv observation.
    pub uv_is_proven: bool,
    /// Full immutable Docker-local image ID.
    pub image_id: String,
    /// Actual qualified Docker selection; absence stays unrecorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_selection: Option<DockerImageSelection>,
    /// Preparation method, not image/platform or Harbor cache-equivalence proof.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compose_cache_observation:
        Option<crate::execution::contracts::execution::ComposeCacheObservation>,
    /// Exact resolved absolute verifier command directory.
    pub workdir: String,
    /// Observed platform relation to this daemon.
    pub emulation: Option<ImageEmulation>,
}

impl PreparedVerifierImage {
    /// Reobserve the exact qualified selector without a Compose helper, tag
    /// resolution, pull, rebuild or task execution. Older optional observations
    /// remain unknown, not fabricated from an unqualified index inspection.
    pub fn verify(
        &self,
        runtime: &dyn DockerRuntime,
    ) -> Result<Option<DockerImageSelection>, EvalExecutionError> {
        if let Some(recorded) = &self.image_selection {
            recorded.validate()?;
            if recorded.image_id() != self.image_id {
                return Err(EvalExecutionError::InvalidRecipe(
                    "prepared verifier selection identity differs",
                ));
            }
            let current = runtime.observe_selected_image(
                &self.image_id,
                recorded.platform_argument(),
                IMAGE_INSPECTION_TIMEOUT,
            )?;
            current.validate()?;
            if current.image_id() != recorded.image_id()
                || current.platform_argument() != recorded.platform_argument()
                || current.working_directory() != recorded.working_directory()
                || recorded
                    .observed_platform()
                    .zip(current.observed_platform())
                    .is_some_and(|(recorded, current)| recorded != current)
                || recorded
                    .observed_manifest_digest()
                    .zip(current.observed_manifest_digest())
                    .is_some_and(|(recorded, current)| recorded != current)
            {
                return Err(EvalExecutionError::InvalidRecipe(
                    "prepared verifier selected image observation differs",
                ));
            }
            return Ok(Some(current));
        }
        // Unqualified records (no selection) retain their accepted native/emulation
        // bytes and verification semantics; no new qualifier is inferred.
        PreparedImage {
            image_id: self.image_id.clone(),
            entry_sha256: self.entry_sha256.clone(),
            uv_is_proven: self.uv_is_proven,
            emulation: self.emulation.clone(),
        }
        .verify(runtime)?;
        Ok(None)
    }
}

/// Resolve the original Separate source independently with force-build disabled.
/// Agent overrides never authorize reuse; prepared bindings are reverified instead.
pub fn prepare_verifier_image(
    runtime: &dyn DockerRuntime,
    task: &BoundHarborTask,
    _agent_image: &str,
) -> Result<Option<PreparedVerifierImage>, EvalExecutionError> {
    let Some(verifier) = task.verifier.as_ref() else {
        return Ok(None);
    };
    if verifier.registry_image.is_some() {
        return Err(EvalExecutionError::InvalidRecipe(
            "registry verifier is not a Docker-local image",
        ));
    }
    if let Some(image) = &verifier.image {
        if image.source_digest != verifier.source_digest {
            return Err(EvalExecutionError::InvalidRecipe(
                "prepared verifier source identity differs",
            ));
        }
        if matches!(&task.image, TaskImage::Registry(_))
            || matches!(&task.image, TaskImage::Prepared(agent) if agent.entry_sha256 != image.entry_sha256)
        {
            return Err(EvalExecutionError::InvalidRecipe(
                "prepared verifier image class or parent entry differs",
            ));
        }
        let current = image.verify(runtime)?;
        let mut image = image.clone();
        if let Some(current) = current {
            image.emulation = if current.observed_platform().is_some() {
                let daemon = runtime.build_platform()?;
                ImageEmulation::selected(&current, (&daemon.0, &daemon.1))
                    .unwrap_or(Some(ImageEmulation::Unrecorded))
            } else {
                Some(ImageEmulation::Unrecorded)
            };
            image.image_selection = Some(current);
        }
        return Ok(Some(image));
    }
    if !matches!(&task.image, TaskImage::Build) {
        return Err(EvalExecutionError::InvalidRecipe(
            "Separate verifier prepared binding is missing",
        ));
    }
    let timeout = match &verifier.definition {
        Some(definition) => definition
            .compose()
            .map_or(Duration::from_secs(600), |compose| compose.build_timeout()),
        None => task
            .environment_build_timeout()
            .or(task.advisory_environment.build_timeout)
            .unwrap_or(HarborTaskPackage::DEFAULT_ENVIRONMENT_BUILD_TIMEOUT),
    };
    if timeout.is_zero() {
        return Err(EvalExecutionError::Timeout {
            phase: crate::model::wire::execution_error::EvalExecutionPhase::Verifier,
            timeout,
        });
    }
    let mut image_selection = None;
    let mut compose_cache_observation = None;
    // Verifier image preparation builds or pulls like the task image; log its
    // start and completion so the phase is visible at the default level.
    let verifier_tag = format!("{}-verifier", task_image_tag(task));
    tracing::info!(
        image = %verifier_tag,
        task = %aiperf_core::fsio::text::strip_display_controls(task.manifest.name.as_str()),
        "preparing the verifier image"
    );
    let prepare_started = std::time::Instant::now();
    let image_id = if let Some(project) = task.verifier_compose_project() {
        if task.offline_images() {
            // Compose preparation pulls its helper and can build or pull
            // service images; it has no daemon-local reuse channel, so
            // offline refuses it rather than attempting the network.
            return Err(EvalExecutionError::ProcessFailure(format!(
                "the separate verifier Compose image for task {} cannot be \
                 prepared offline; prepare it while online (an online run or \
                 `aiperf eval images`) and retry",
                aiperf_core::fsio::text::strip_display_controls(task.manifest.name.as_str())
            )));
        }
        let context = task
            .verifier_compose_context()
            .ok_or(EvalExecutionError::InvalidRecipe(
                "verifier Compose context",
            ))?;
        let compose_document =
            task.verifier_compose_document()
                .ok_or(EvalExecutionError::InvalidRecipe(
                    "verifier Compose document",
                ))?;
        let environment = task
            .verifier_readiness()
            .ok_or(EvalExecutionError::InvalidRecipe(
                "verifier Compose baseline",
            ))?;
        let selected = runtime.prepare_compose_main_image(
            &crate::execution::contracts::execution::DockerComposeImageRequest {
                context: &context,
                source_root: task.image_preparation_source_root(),
                project: &project,
                compose_document,
                environment,
                readiness_environment: task.readiness_environment_values(true),
                tag: &verifier_tag,
                use_prebuilt: verifier.source.reference().is_some(),
                // Only unprepared online Build reaches this branch. Prepared
                // and registry/offline bindings return before helper acquisition.
                allow_helper_pull: true,
                build_network: "default",
            },
        )?;
        selected.selection.validate()?;
        let image_id = selected.selection.image_id().to_owned();
        compose_cache_observation = Some(selected.cache_observation);
        image_selection = Some(selected.selection);
        image_id
    } else if let Some(reference) = task
        .openlab_image_pin()
        .filter(|_| verifier.definition.is_none())
    {
        // A Separate verifier without its own definition inherits the task
        // environment, so the Open Lab descriptor pin governs it too.
        if task.offline_images() {
            offline_acquire_openlab_pin(runtime, reference, timeout, None)?
        } else {
            runtime
                .resolve_prebuilt_image(reference, timeout)?
                .image_id()
                .to_owned()
        }
    } else if let Some(reference) = verifier.source.reference() {
        if task.offline_images() {
            if task.openlab_image_pin().is_some() {
                offline_acquire_openlab_pin(runtime, reference, timeout, None)?
            } else {
                offline_acquire_local(runtime, reference, timeout, None)?
            }
        } else {
            runtime
                .resolve_prebuilt_image(reference, timeout)?
                .image_id()
                .to_owned()
        }
    } else {
        let (os, architecture) = runtime.build_platform()?;
        if task.offline_images() {
            // The content-addressed verifier tag must already name a local
            // image of the daemon's platform; a build could pull base layers.
            let expected_platform = Some((os.as_str(), architecture.as_str()));
            if task.openlab_image_pin().is_some() {
                offline_acquire_openlab_pin(
                    runtime,
                    &verifier_tag,
                    IMAGE_INSPECTION_TIMEOUT,
                    expected_platform,
                )?
            } else {
                offline_acquire_local(
                    runtime,
                    &verifier_tag,
                    IMAGE_INSPECTION_TIMEOUT,
                    expected_platform,
                )?
            }
        } else {
            let context = verifier
                .context
                .as_deref()
                .ok_or(EvalExecutionError::InvalidRecipe(
                    "verifier image build context",
                ))?;
            build_bound_task_image_for(
                runtime,
                context,
                &verifier_tag,
                "default",
                &verifier.source_digest,
                &os,
                &architecture,
                Some(timeout),
            )?
            .image_id_for_create(runtime, IMAGE_INSPECTION_TIMEOUT)?
            .to_owned()
        }
    };
    tracing::info!(
        image = %verifier_tag,
        elapsed = ?prepare_started.elapsed(),
        "verifier image ready"
    );
    let workdir = match (verifier.workdir.as_ref(), image_selection.as_ref()) {
        (Some(workdir), _) => workdir.clone(),
        (None, Some(selection)) => workdir::validate(selection.working_directory().to_owned())?,
        (None, None) => workdir::inspect(runtime, &image_id)?,
    };
    let emulation = match image_selection.as_ref() {
        Some(selection) if selection.observed_platform().is_none() => {
            Some(ImageEmulation::Unrecorded)
        }
        Some(selection) => {
            let daemon = runtime.build_platform()?;
            ImageEmulation::selected(selection, (&daemon.0, &daemon.1))
                .unwrap_or(Some(ImageEmulation::Unrecorded))
        }
        None => {
            let identity = runtime.inspect_local_image(&image_id, IMAGE_INSPECTION_TIMEOUT)?;
            let daemon = runtime.build_platform()?;
            ImageEmulation::between(
                (identity.os(), identity.architecture()),
                (&daemon.0, &daemon.1),
            )
            .map_err(EvalExecutionError::InvalidWorkspace)?
        }
    };
    Ok(Some(PreparedVerifierImage {
        source_digest: verifier.source_digest.clone(),
        entry_sha256: String::new(),
        uv_is_proven: false,
        image_id,
        image_selection,
        compose_cache_observation,
        workdir,
        emulation,
    }))
}

/// Separate verifier disclosure, not image admission or publication proof.
/// Missing/unclassifiable platform evidence is UNRECORDED; execution still
/// requires the owning registry/local image validation and selection boundaries.
pub fn verifier_emulation(
    task: &BoundHarborTask,
    sandbox: &crate::capture::run_config::SandboxConfig,
) -> Option<ImageEmulation> {
    let Some(verifier) = &task.verifier else {
        return None;
    };
    if let Some(image) = &verifier.image {
        return image.emulation.clone();
    }
    if let Some(image) = &verifier.registry_image {
        // Explicit registry metadata plus admitted native helper/DinD identity,
        // never a host or native-variant inference. This label grants no authority.
        return match &sandbox.kubernetes {
            Some(kube) => match ImageEmulation::between(
                (
                    &image.identity.platform.os,
                    &image.identity.platform.architecture,
                ),
                (
                    &kube.helper.image.platform.os,
                    &kube.helper.image.platform.architecture,
                ),
            ) {
                Ok(relation) => relation,
                Err(_) => Some(ImageEmulation::Unrecorded),
            },
            None => Some(ImageEmulation::Unrecorded),
        };
    }
    task.verifier_uses_compose()
        .then_some(ImageEmulation::Unrecorded)
}

/// One prepared ledger image a task runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreparedImage {
    /// The image ID trials are created from.
    pub image_id: String,
    /// The image ledger entry's digest
    /// (`crate::runs::trial::images::ledger::entry_digest`).
    pub entry_sha256: String,
    /// Whether the image's uv version (or its absence) is one the ledger
    /// records as proven (`crate::runs::trial::images::PROVEN_UV_VERSIONS`).
    pub uv_is_proven: bool,
    /// The emulation the daemon runs this image under, as the ledger records
    /// it; `None` when the daemon runs it natively.
    pub emulation: Option<ImageEmulation>,
}

/// Recorded platform relation, including explicitly unrecorded qualified selection.
///
/// Harbor builds task images with no `--platform`, so an arm64 daemon (Apple
/// silicon Docker Desktop, OrbStack, colima) runs the `linux/amd64`-only
/// SWE-bench bases under binfmt emulation (Rosetta or QEMU) without saying
/// so. AIPerf runs the same images under the same emulation, but builds them
/// for their own platform explicitly and records this label in the image
/// ledger, the run plan and the report. An image override of any other
/// platform runs however Docker can run it, labelled the same way; only
/// Docker's own failure to run it fails preparation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ImageEmulation {
    /// Actual qualified Docker selection lacks a selected-platform observation.
    /// Neither native execution nor emulation is established by this state.
    Unrecorded,
    /// A `linux/amd64` image on a `linux/arm64` daemon (`amd64_on_arm64`).
    Amd64OnArm64,
    /// Any other image platform on a daemon of another platform
    /// (`<os>/<architecture>_on_<os>/<architecture>`). Docker runs it under
    /// binfmt emulation or a native compatibility mode (`linux/386` on
    /// amd64); the label records only that the platforms differ.
    CrossPlatform {
        /// The image's `(os, architecture)`.
        image: (String, String),
        /// The daemon's `(os, architecture)`.
        daemon: (String, String),
    },
}

const AMD64_ON_ARM64: &str = "amd64_on_arm64";

/// Normalizes `uname` architecture spellings and admits only the platform
/// tokens Docker's image inspection admits (`[a-z0-9]` operating systems,
/// `[a-z0-9_]` architectures, 1-32 bytes each).
fn platform<'a>((os, architecture): (&'a str, &'a str)) -> Result<(&'a str, &'a str), String> {
    let architecture = match architecture {
        "x86_64" => "amd64",
        "aarch64" => "arm64",
        other => other,
    };
    let is_token = |text: &str, is_byte: fn(u8) -> bool| {
        (1..=32).contains(&text.len()) && text.bytes().all(is_byte)
    };
    if !is_token(os, |byte| {
        byte.is_ascii_lowercase() || byte.is_ascii_digit()
    }) || !is_token(architecture, |byte| {
        byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_'
    }) {
        return Err("an unrecognized image or daemon platform".to_owned());
    }
    Ok((os, architecture))
}

impl ImageEmulation {
    /// The emulation under which a `daemon` platform runs an `image` platform,
    /// each an `(os, architecture)` pair in Docker or `uname` spelling:
    /// `Ok(None)` when they match. `Err` only for a platform Docker's image
    /// inspection never reports, which no label could record truthfully.
    pub fn between(image: (&str, &str), daemon: (&str, &str)) -> Result<Option<Self>, String> {
        let image = platform(image)?;
        let daemon = platform(daemon)?;
        Ok(if image == daemon {
            None
        } else if image == ("linux", "amd64") && daemon == ("linux", "arm64") {
            Some(Self::Amd64OnArm64)
        } else {
            Some(Self::CrossPlatform {
                image: (image.0.to_owned(), image.1.to_owned()),
                daemon: (daemon.0.to_owned(), daemon.1.to_owned()),
            })
        })
    }

    /// Relation established by an actual selected-image observation. A request
    /// alone, including an explicit architecture, cannot establish execution.
    pub fn selected(
        selection: &DockerImageSelection,
        daemon: (&str, &str),
    ) -> Result<Option<Self>, String> {
        match selection.observed_platform() {
            Some(platform) => Self::between((&platform.os, &platform.architecture), daemon),
            None => Ok(Some(Self::Unrecorded)),
        }
    }

    /// The label the image ledger, run plans and reports record.
    pub fn label(&self) -> Cow<'static, str> {
        match self {
            Self::Unrecorded => Cow::Borrowed("unrecorded"),
            Self::Amd64OnArm64 => Cow::Borrowed(AMD64_ON_ARM64),
            Self::CrossPlatform { image, daemon } => Cow::Owned(format!(
                "{}/{}_on_{}/{}",
                image.0, image.1, daemon.0, daemon.1
            )),
        }
    }

    /// Parses a recorded [`Self::label`]: explicit `unrecorded`, or the exact
    /// canonical label [`Self::between`] produces for one known platform pair.
    pub fn from_label(label: &str) -> Option<Self> {
        if label == "unrecorded" {
            return Some(Self::Unrecorded);
        }
        if label == AMD64_ON_ARM64 {
            return Some(Self::Amd64OnArm64);
        }
        // An operating system contains neither `/` nor `_`, so the image's
        // ends at the first `/` and the daemon's starts after the last `_on_`.
        let (image_os, rest) = label.split_once('/')?;
        let (rest, daemon_architecture) = rest.rsplit_once('/')?;
        let (image_architecture, daemon_os) = rest.rsplit_once("_on_")?;
        let emulation = Self::between(
            (image_os, image_architecture),
            (daemon_os, daemon_architecture),
        )
        .ok()??;
        (emulation.label() == label).then_some(emulation)
    }

    /// Explicit build platform, absent when the selected platform is unrecorded.
    pub fn image_platform(&self) -> Option<(&str, &str)> {
        match self {
            Self::Unrecorded => None,
            Self::Amd64OnArm64 => Some(("linux", "amd64")),
            Self::CrossPlatform { image, .. } => Some((&image.0, &image.1)),
        }
    }

    /// The Shareable disclosure that reports and summaries print.
    pub fn disclosure(&self) -> Cow<'static, str> {
        match self {
            Self::Unrecorded => Cow::Borrowed(
                "selected image platform and emulation are UNRECORDED; neither native execution nor timing comparability is established",
            ),
            Self::Amd64OnArm64 => Cow::Borrowed(
                "linux/amd64 image emulated by a linux/arm64 Docker daemon (Rosetta or QEMU, as Harbor runs it on Apple silicon); timing is not comparable with native linux/amd64 runs",
            ),
            Self::CrossPlatform { image, daemon } => Cow::Owned(format!(
                "{}/{} image run by a {}/{} Docker daemon (binfmt emulation or a native compatibility mode); timing is not comparable with native {}/{} runs",
                image.0, image.1, daemon.0, daemon.1, image.0, image.1
            )),
        }
    }

    /// The operator remedy when the daemon has no handler for the image's
    /// binaries (`exec format error`).
    pub fn remedy(&self) -> Cow<'static, str> {
        match self {
            Self::Unrecorded => Cow::Borrowed(
                "the selected image platform is UNRECORDED; inspect Docker's actual platform support before choosing an execution handler",
            ),
            Self::Amd64OnArm64 => Cow::Borrowed(
                "this linux/arm64 Docker daemon cannot execute linux/amd64 binaries; enable its amd64 emulation (colima: `colima start --vz-rosetta`; a Linux host: register QEMU binfmt handlers for amd64, for example with the distribution's qemu-user-static package)",
            ),
            Self::CrossPlatform { image, daemon } => Cow::Owned(format!(
                "this {}/{} Docker daemon cannot execute {}/{} binaries; register a binfmt handler for {} (for example QEMU, from the distribution's qemu-user-static package)",
                daemon.0, daemon.1, image.0, image.1, image.1
            )),
        }
    }
}

impl Serialize for ImageEmulation {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.label())
    }
}

impl<'de> Deserialize<'de> for ImageEmulation {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let label = String::deserialize(deserializer)?;
        Self::from_label(&label)
            .ok_or_else(|| serde::de::Error::custom("unknown image emulation label"))
    }
}

impl PreparedImage {
    /// Confirms the image still exists with exactly its recorded ID and that
    /// this daemon runs it under exactly the recorded emulation.
    pub fn verify(&self, runtime: &dyn DockerRuntime) -> Result<(), EvalExecutionError> {
        let (os, architecture) = runtime.build_platform().map_err(|error| {
            self.refuse(format!(
                "cannot be matched to the daemon platform ({error})"
            ))
        })?;
        self.verify_on(runtime, (&os, &architecture))
    }

    /// [`Self::verify`] against an already observed daemon `(os, architecture)`.
    ///
    /// A ledger or image store moved to a daemon of another platform keeps the
    /// image ID but changes how it runs, so the recorded emulation is checked
    /// against the image's and the daemon's platforms, never assumed.
    pub fn verify_on(
        &self,
        runtime: &dyn DockerRuntime,
        daemon: (&str, &str),
    ) -> Result<(), EvalExecutionError> {
        let facts = runtime
            .inspect_local_image(&self.image_id, IMAGE_INSPECTION_TIMEOUT)
            .map_err(|error| self.refuse(format!("cannot be inspected ({error})")))?;
        if facts.image_id() != self.image_id {
            return Err(self.refuse(format!("resolves to another image, {}", facts.image_id())));
        }
        let emulation = ImageEmulation::between((facts.os(), facts.architecture()), daemon)
            .map_err(|reason| self.refuse(format!("cannot be labelled here: {reason}")))?;
        if emulation != self.emulation {
            let label = |emulation: &Option<ImageEmulation>| match emulation {
                None => Cow::Borrowed("native"),
                Some(ImageEmulation::Unrecorded) => Cow::Borrowed("UNRECORDED platform/emulation"),
                Some(emulation) => Cow::Owned(format!("{} emulation", emulation.label())),
            };
            return Err(self.refuse(format!(
                "is recorded as {} but this {}/{} daemon runs it as {}",
                label(&self.emulation),
                daemon.0,
                daemon.1,
                label(&emulation)
            )));
        }
        Ok(())
    }

    fn refuse(&self, what: String) -> EvalExecutionError {
        EvalExecutionError::ProcessFailure(format!(
            "the prepared task image {} {what}; re-run `aiperf eval images` to prepare it again",
            self.image_id
        ))
    }
}

/// The task image's tag: one per normalized package.
pub fn task_image_tag(task: &BoundHarborTask) -> String {
    format!(
        "aiperf-eval-task:{}",
        &task.manifest.normalized_package_digest.bare_hex()[..16]
    )
}

/// Offline image acquisition permits only daemon-local images: a confirmed
/// local miss is an offline-labeled infrastructure refusal, never a pull or a
/// build that could reach the network (the same guarantee the eager images
/// pool's `ImagesOptions.offline` enforces for the whole job, applied per
/// task acquisition).
fn offline_acquire_local(
    runtime: &dyn DockerRuntime,
    reference: &str,
    deadline: Duration,
    expected_platform: Option<(&str, &str)>,
) -> Result<String, EvalExecutionError> {
    offline_acquire_local_with_remedy(
        runtime,
        reference,
        deadline,
        expected_platform,
        "an online run or `aiperf eval images`",
    )
}

/// Open Lab has no `eval images` preparation route; its remedy is the exact pin.
fn offline_acquire_openlab_pin(
    runtime: &dyn DockerRuntime,
    reference: &str,
    deadline: Duration,
    expected_platform: Option<(&str, &str)>,
) -> Result<String, EvalExecutionError> {
    offline_acquire_local_with_remedy(
        runtime,
        reference,
        deadline,
        expected_platform,
        "an online run from the exact descriptor pin",
    )
}

fn offline_acquire_local_with_remedy(
    runtime: &dyn DockerRuntime,
    reference: &str,
    deadline: Duration,
    expected_platform: Option<(&str, &str)>,
    online_remedy: &str,
) -> Result<String, EvalExecutionError> {
    if deadline.is_zero() {
        return Err(EvalExecutionError::Timeout {
            phase: crate::model::wire::execution_error::EvalExecutionPhase::CollectionHook,
            timeout: deadline,
        });
    }
    let refusal = |reason: String| {
        EvalExecutionError::ProcessFailure(format!(
            "{reason}; offline mode never pulls or builds task images, so only \
             daemon-local images run: prepare the image while online ({online_remedy}) and retry"
        ))
    };
    match runtime.lookup_local_image(reference, deadline)? {
        Some(identity) => {
            if let Some((os, architecture)) = expected_platform
                && (identity.os() != os || identity.architecture() != architecture)
            {
                return Err(refusal(format!(
                    "the local task image {reference} is {}/{} but this run requires \
                     {os}/{architecture}",
                    identity.os(),
                    identity.architecture()
                )));
            }
            Ok(identity.image_id().to_owned())
        }
        None => Err(refusal(format!(
            "the task image {reference} is absent from the local Docker daemon"
        ))),
    }
}

/// The lazily built or acquired task image and the emulation its daemon runs
/// it under: the per-trial evidence label the eager pool's ledger row
/// records for a prepared image. `None` runs natively.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProvisionedTaskImage {
    /// The inspected immutable image ID every container is created from.
    pub image_id: String,
    /// The emulation the daemon applies to the image it actually has (an
    /// override or prebuilt resolution included), observed after acquisition.
    pub emulation: Option<ImageEmulation>,
}

/// Resolves an explicit local/Git image override or an authored prebuilt
/// image, otherwise builds `environment/` into the task tag, for the platform
/// [`TaskPlatform::decide`] decides on this daemon: an amd64-pinned task
/// builds for `linux/amd64` (natively on an amd64 daemon, under recorded
/// emulation on an arm64 daemon, refused on any other), every other task for
/// the daemon's native platform. Returns the inspected immutable image ID
/// used for every container.
pub fn build_task_image(
    runtime: &dyn DockerRuntime,
    task: &BoundHarborTask,
    tag: &str,
) -> Result<String, EvalExecutionError> {
    Ok(build_task_image_observed(runtime, task, tag)?.image_id)
}

/// [`build_task_image`] with the evidence label: the same platform decision
/// the eager images pool admits with ([`TaskPlatform::decide`], so an
/// unsupported daemon refuses identically and no amd64-pinned image builds
/// silently for the daemon's native platform), then the emulation the daemon
/// applies to the image it actually has, observed after the build or pull and
/// disclosed in the trial's evidence, as the eager pool's ledger row
/// records it.
pub fn build_task_image_observed(
    runtime: &dyn DockerRuntime,
    task: &BoundHarborTask,
    tag: &str,
) -> Result<ProvisionedTaskImage, EvalExecutionError> {
    // The zero-deadline gate precedes any daemon contact: an exhausted build
    // budget is the phase timeout, never a platform probe.
    let build_deadline = image_build_deadline(task)?;
    let daemon = runtime.build_platform()?;
    let platform = TaskPlatform::decide(task, &daemon.0, &daemon.1)
        .map_err(|error| EvalExecutionError::ProcessFailure(error.to_string()))?;
    let target = match &platform.emulation {
        Some(emulation) => emulation
            .image_platform()
            .ok_or(EvalExecutionError::InvalidRecipe(
                "unrecorded image selection does not declare a build platform",
            ))?,
        None => (daemon.0.as_str(), daemon.1.as_str()),
    };
    let image_id = acquire_task_image(runtime, task, tag, build_deadline, target.0, target.1)?;
    // Record the emulation the daemon applies to the image it actually has
    // (an override or prebuilt resolution included), not merely the platform
    // that was requested.
    let identity = runtime.inspect_local_image(&image_id, IMAGE_INSPECTION_TIMEOUT)?;
    let emulation = ImageEmulation::between(
        (identity.os(), identity.architecture()),
        (daemon.0.as_str(), daemon.1.as_str()),
    )
    .map_err(EvalExecutionError::InvalidWorkspace)?;
    if let Some(emulation) = &emulation {
        tracing::warn!(
            task = %aiperf_core::fsio::text::strip_display_controls(task.manifest.name.as_str()),
            emulation = %emulation.label(),
            disclosure = %emulation.disclosure(),
            "task image platform disclosure"
        );
    }
    Ok(ProvisionedTaskImage {
        image_id,
        emulation,
    })
}

/// The authored whole-environment-start umbrella enforced as the image build
/// and prebuilt acquisition deadline; an explicitly zero budget is the phase
/// timeout before any daemon contact.
fn image_build_deadline(task: &BoundHarborTask) -> Result<Duration, EvalExecutionError> {
    // Harbor bounds the whole environment start — build, container open and
    // upload — by `[environment].build_timeout_sec` as one umbrella (default
    // 600 s).
    // AIPerf enforces the authored value as the image build and prebuilt
    // acquisition deadline here (an explicitly scaled timeout-multiplier
    // override wins when bound); the base-image pre-pulls and the build share
    // one remaining budget, and the open/upload phases are bounded separately,
    // so the total environment start can exceed the authored umbrella by at
    // most those separately bounded phases; the authored value stays recorded
    // in the run's environment label.
    let build_deadline = task
        .environment_build_timeout()
        .or(task.advisory_environment.build_timeout)
        .unwrap_or(HarborTaskPackage::DEFAULT_ENVIRONMENT_BUILD_TIMEOUT);
    if build_deadline.is_zero() {
        return Err(EvalExecutionError::Timeout {
            phase: crate::model::wire::execution_error::EvalExecutionPhase::CollectionHook,
            timeout: std::time::Duration::ZERO,
        });
    }
    Ok(build_deadline)
}

/// [`build_task_image`] with an explicit `emulation`: the image is built for
/// the emulated image platform (`docker build --platform linux/amd64` on an
/// arm64 daemon), never labelled with the daemon's native one. An image
/// override is resolved as is.
pub fn build_task_image_for(
    runtime: &dyn DockerRuntime,
    task: &BoundHarborTask,
    tag: &str,
    emulation: Option<&ImageEmulation>,
) -> Result<String, EvalExecutionError> {
    let build_deadline = image_build_deadline(task)?;
    let native_platform;
    let (os, architecture) = match emulation {
        Some(emulation) => emulation
            .image_platform()
            .ok_or(EvalExecutionError::InvalidRecipe(
                "unrecorded image selection does not declare a build platform",
            ))?,
        None => {
            native_platform = runtime.build_platform()?;
            (native_platform.0.as_str(), native_platform.1.as_str())
        }
    };
    acquire_task_image(runtime, task, tag, build_deadline, os, architecture)
}

/// Acquires the task image for `os`/`architecture`: resolves an Open Lab pin or
/// authored prebuilt image with pull/offline policy, inspects an explicit
/// local/Git override without pulling, or builds `environment/` into the task
/// tag. Returns the inspected immutable image ID used for every container.
fn acquire_task_image(
    runtime: &dyn DockerRuntime,
    task: &BoundHarborTask,
    tag: &str,
    build_deadline: Duration,
    os: &str,
    architecture: &str,
) -> Result<String, EvalExecutionError> {
    if task.topology().is_some() {
        return Err(EvalExecutionError::UnsupportedEnforcement(
            "Compose images are built by the admitted task topology, not host Docker",
        ));
    }
    if let Some(image) = task.openlab_image_pin() {
        if task.offline_images() {
            return offline_acquire_openlab_pin(runtime, image, build_deadline, None);
        }
        return acquire_prebuilt_task_image(runtime, task, image, build_deadline);
    }
    if let Some(image) = task.inputs.image_override() {
        let identity = runtime.inspect_local_image(image, IMAGE_INSPECTION_TIMEOUT)?;
        return Ok(identity.image_id().to_owned());
    }
    if let Some(image) = task.authored_prebuilt_image() {
        return acquire_prebuilt_task_image(runtime, task, image, build_deadline);
    }
    if task.offline_images() {
        // A build can pull base layers, so offline runs no build: the task
        // tag (content-addressed by the normalized package digest) must
        // already name an image of the target platform on this daemon.
        return offline_acquire_local(
            runtime,
            tag,
            IMAGE_INSPECTION_TIMEOUT,
            Some((os, architecture)),
        );
    }
    // The build may fetch base layers and packages, as Harbor's image
    // build does; the containers get their phase networks at create. Base
    // pre-pulls and the build share the single authored build budget: each
    // step gets what remains, and an exhausted budget is the same phase
    // timeout an over-budget build is.
    let preparation_started = std::time::Instant::now();
    pull_missing_base_images(
        runtime,
        task,
        build_deadline,
        || preparation_started.elapsed(),
        os,
        architecture,
    )?;
    let remaining = build_deadline
        .checked_sub(preparation_started.elapsed())
        .filter(|remaining| !remaining.is_zero())
        .ok_or(EvalExecutionError::Timeout {
            phase: crate::model::wire::execution_error::EvalExecutionPhase::CollectionHook,
            timeout: build_deadline,
        })?;
    tracing::info!(
        image = tag,
        task = %aiperf_core::fsio::text::strip_display_controls(task.manifest.name.as_str()),
        "building the task image with docker"
    );
    let build_started = std::time::Instant::now();
    let binding = build_bound_task_image_for(
        runtime,
        task.inputs
            .environment_context()
            .ok_or(EvalExecutionError::InvalidRecipe(
                "task image build context",
            ))?,
        tag,
        "default",
        &task.manifest.source_digest,
        os,
        architecture,
        Some(remaining),
    )?;
    let image_id = binding.image_id_for_create(runtime, IMAGE_INSPECTION_TIMEOUT)?;
    tracing::info!(
        image = tag,
        image_id,
        elapsed = ?build_started.elapsed(),
        "task image ready"
    );
    Ok(image_id.to_owned())
}

/// Resolves a prebuilt image online, or proves its daemon-local presence offline.
fn acquire_prebuilt_task_image(
    runtime: &dyn DockerRuntime,
    task: &BoundHarborTask,
    image: &str,
    deadline: Duration,
) -> Result<String, EvalExecutionError> {
    if task.offline_images() {
        // A prebuilt resolution can pull; offline it is daemon-local only
        // and a confirmed miss is an offline-labeled refusal.
        return offline_acquire_local(runtime, image, deadline, None);
    }
    // A prebuilt resolution can pull; it is exactly the phase an operator
    // otherwise watches stall without a line.
    tracing::info!(
        image,
        task = %aiperf_core::fsio::text::strip_display_controls(task.manifest.name.as_str()),
        "pulling the prebuilt task image"
    );
    let started = std::time::Instant::now();
    let identity = runtime.resolve_prebuilt_image(image, deadline)?;
    tracing::info!(
        image,
        elapsed = ?started.elapsed(),
        "prebuilt task image ready"
    );
    Ok(identity.image_id().to_owned())
}

/// Pre-pulls each literal `FROM` base the build would otherwise fetch
/// silently, so a first-touch build's multi-minute registry download is
/// visible as its own start/finish pair instead of an indistinguishable hang.
///
/// The step never widens what the build itself would do:
///
/// * A base is skipped without a pull only on a CONFIRMED local presence for
///   the target platform: `lookup_local_image` reserves `Ok(None)` for a
///   confirmed absence, so a failed lookup is never mistaken for one.
/// * A base whose instruction carries a `--platform=` qualifier other than
///   the build's platform is skipped: the qualifier's value is never resolved
///   or passed anywhere, so a pull here could fetch the wrong variant while
///   the build still pulled the qualified one.
/// * Lookups and pulls draw from the same remaining `build_deadline` budget
///   the build then gets, checked before every daemon call; an exhausted
///   budget is the build phase's timeout.
/// * Cancellation, terminal custody uncertainty and timeouts propagate from
///   lookups and pulls alike — an unreaped inspection/pull child or an
///   operator shutdown is never forgotten mid-preparation. Only ordinary
///   lookup/pull failures/refusals fail open to the build, which pulls or
///   fails exactly as without this step, and the fallback is logged so every
///   pull start line is paired.
///
/// Dynamic `FROM` references are never inferred
/// ([`platform::qualified_base_references`]), so an unlisted reference can
/// still be pulled inside the build.
fn pull_missing_base_images(
    runtime: &dyn DockerRuntime,
    task: &BoundHarborTask,
    build_deadline: Duration,
    elapsed: impl Fn() -> Duration,
    os: &str,
    architecture: &str,
) -> Result<(), EvalExecutionError> {
    let platform = format!("{os}/{architecture}");
    let remaining_budget = |build_deadline: Duration| {
        build_deadline
            .checked_sub(elapsed())
            .filter(|remaining| !remaining.is_zero())
            .ok_or(EvalExecutionError::Timeout {
                phase: crate::model::wire::execution_error::EvalExecutionPhase::CollectionHook,
                timeout: build_deadline,
            })
    };
    for (reference, qualifier) in platform::qualified_base_references(task) {
        if qualifier
            .as_ref()
            .is_some_and(|qualifier| *qualifier != platform)
        {
            tracing::debug!(
                base_image = %reference,
                platform = %platform,
                "base image carries its own platform qualifier; the build resolves that pull itself"
            );
            continue;
        }
        let remaining = remaining_budget(build_deadline)?;
        let local_for_target = match runtime
            .lookup_local_image(&reference, remaining.min(IMAGE_INSPECTION_TIMEOUT))
        {
            Ok(Some(identity)) => identity.os() == os && identity.architecture() == architecture,
            Ok(None) => false,
            Err(
                error @ (EvalExecutionError::Cancelled
                | EvalExecutionError::TerminalUncertainty { .. }
                | EvalExecutionError::Timeout { .. }),
            ) => return Err(error),
            // An ordinary lookup refusal is not a cache miss; the pull below
            // (or the build after it) is authoritative for the base.
            Err(_) => false,
        };
        if local_for_target {
            continue;
        }
        let remaining = remaining_budget(build_deadline)?;
        tracing::info!(
            base_image = %reference,
            platform = %platform,
            task = %aiperf_core::fsio::text::strip_display_controls(task.manifest.name.as_str()),
            "pulling the task image's base image"
        );
        let pull_started = std::time::Instant::now();
        match runtime.pull_image_bounded_for_platform(&reference, &platform, remaining) {
            Ok(()) => tracing::info!(
                base_image = %reference,
                elapsed = ?pull_started.elapsed(),
                "base image ready for the task image build"
            ),
            Err(
                error @ (EvalExecutionError::Cancelled
                | EvalExecutionError::TerminalUncertainty { .. }
                | EvalExecutionError::Timeout { .. }),
            ) => return Err(error),
            Err(error) => tracing::info!(
                base_image = %reference,
                error = %error,
                "base image pre-pull unavailable; the build performs any needed pull itself"
            ),
        }
    }
    Ok(())
}

#[cfg(test)]
mod prebuilt_tests {
    use super::*;
    use crate::execution::contracts::execution::*;
    use crate::model::wire::plan::ProviderCapabilities;
    use std::cell::Cell;

    #[test]
    fn unrecorded_platform_is_neither_native_nor_an_invented_build_target() {
        let unrecorded = ImageEmulation::Unrecorded;
        assert_eq!(unrecorded.label(), "unrecorded");
        assert_eq!(
            ImageEmulation::from_label("unrecorded"),
            Some(unrecorded.clone())
        );
        assert_eq!(
            serde_json::to_value(&unrecorded).unwrap(),
            serde_json::json!("unrecorded")
        );
        assert_eq!(
            serde_json::from_value::<ImageEmulation>(serde_json::json!("unrecorded")).unwrap(),
            unrecorded
        );
        assert_eq!(unrecorded.image_platform(), None);
        assert!(unrecorded.disclosure().contains("UNRECORDED"));
        assert!(!unrecorded.remedy().contains("register a binfmt"));
        assert_eq!(
            ImageEmulation::between(("linux", "amd64"), ("linux", "amd64")).unwrap(),
            None
        );
    }

    struct Runtime {
        present: Cell<bool>,
        failed: bool,
        pulls: Cell<usize>,
    }
    impl DockerRuntime for Runtime {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::none().with_docker()
        }
        fn build_platform(&self) -> Result<(String, String), EvalExecutionError> {
            Ok(("linux".to_owned(), "amd64".to_owned()))
        }
        fn lookup_local_image(
            &self,
            _: &str,
            _: Duration,
        ) -> Result<Option<DockerLocalImageIdentity>, EvalExecutionError> {
            if self.failed {
                return Err(EvalExecutionError::UnsupportedEnforcement(
                    "fixture daemon error",
                ));
            }
            Ok(self.present.get().then(identity))
        }
        fn pull_image_bounded(&self, _: &str, _: Duration) -> Result<(), EvalExecutionError> {
            self.pulls.set(self.pulls.get() + 1);
            self.present.set(true);
            Ok(())
        }
        fn inspect_local_image(
            &self,
            _: &str,
            _: Duration,
        ) -> Result<DockerLocalImageIdentity, EvalExecutionError> {
            Ok(identity())
        }
        fn observe_selected_image(
            &self,
            image: &str,
            platform: &str,
            deadline: Duration,
        ) -> Result<DockerImageSelection, EvalExecutionError> {
            assert_eq!(image, identity().image_id());
            assert_eq!(platform, "linux/arm64/v8");
            assert_eq!(deadline, IMAGE_INSPECTION_TIMEOUT);
            DockerImageSelection::new(
                image.into(),
                platform.into(),
                "/selected".into(),
                None,
                None,
            )
        }
        fn build(&self, _: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
            panic!("prebuilt must not build")
        }
        fn create(&self, _: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn start(&self, _: &DockerStartRequest) -> Result<(), EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn exec(&self, _: &DockerExecRequest) -> Result<(), EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn copy(&self, _: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn remove(&self, _: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
            panic!("unexpected test case")
        }
    }
    fn identity() -> DockerLocalImageIdentity {
        DockerLocalImageIdentity::new(
            format!("sha256:{}", "a".repeat(64)),
            "linux".into(),
            "amd64".into(),
        )
    }
    #[test]
    fn prepared_qualified_verifier_reobserves_without_cache_fallback_or_acquisition() {
        let runtime = Runtime {
            present: Cell::new(false),
            failed: true,
            pulls: Cell::new(0),
        };
        let selected = DockerImageSelection::new(
            identity().image_id().into(),
            "linux/arm64/v8".into(),
            "/selected".into(),
            None,
            None,
        )
        .unwrap();
        let prepared = PreparedVerifierImage {
            source_digest: aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(
                b"checker",
            ),
            entry_sha256: "bound-parent-entry".into(),
            uv_is_proven: false,
            image_id: identity().image_id().into(),
            image_selection: Some(selected.clone()),
            compose_cache_observation: None,
            workdir: "/authored-command-directory".into(),
            emulation: Some(ImageEmulation::Unrecorded),
        };
        assert_eq!(prepared.verify(&runtime).unwrap(), Some(selected.clone()));
        assert_eq!(runtime.pulls.get(), 0);
        assert_eq!(
            ImageEmulation::selected(&selected, ("linux", "amd64")).unwrap(),
            Some(ImageEmulation::Unrecorded)
        );
        let known = DockerImageSelection::new(
            identity().image_id().into(),
            "linux/arm64/v8".into(),
            "/selected".into(),
            Some(crate::model::wire::image::ImagePlatform {
                os: "linux".into(),
                architecture: "arm64".into(),
                variant: Some("v8".into()),
            }),
            None,
        )
        .unwrap();
        assert_eq!(
            ImageEmulation::selected(&known, ("linux", "arm64")).unwrap(),
            None
        );
        assert!(matches!(
            ImageEmulation::selected(&known, ("linux", "amd64")).unwrap(),
            Some(ImageEmulation::CrossPlatform { .. })
        ));
    }

    #[test]
    fn prebuilt_acquisition_pulls_only_a_confirmed_miss_and_returns_full_id() {
        for (present, failed, pulls) in [(false, false, 1), (true, false, 0), (false, true, 0)] {
            let runtime = Runtime {
                present: Cell::new(present),
                failed,
                pulls: Cell::new(0),
            };
            let result = crate::execution::task_image::prepare_prebuilt_task_image(
                &runtime,
                "fixture:tag",
                &aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(b"source"),
            );
            if failed {
                assert!(result.is_err());
            } else {
                let binding = result.unwrap();
                assert_eq!(
                    binding
                        .image_id_for_create(&runtime, Duration::from_secs(1))
                        .unwrap(),
                    identity().image_id()
                );
            }
            assert_eq!(runtime.pulls.get(), pulls);
        }
    }

    /// A synthetic Build task under the shortcut `--offline` posture.
    fn offline_task() -> BoundHarborTask {
        use crate::execution::task::harbor::TaskManifest;
        use crate::model::wire::policy::PhaseNetwork;
        let digest =
            aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(b"offline-task");
        let mut task = BoundHarborTask::synthetic(
            TaskManifest {
                name: "offline-task".to_owned(),
                ordinal: 0,
                dataset_name: "dataset".to_owned(),
                lock_sha256: "1".repeat(64),
                selection_sha256: "2".repeat(64),
                harbor_sha256: "3".repeat(64),
                source_digest: digest.clone(),
                normalized_package_digest: digest,
                workdir: "/testbed".to_owned(),
                user: None,
                verifier_user: None,
                environment: std::collections::BTreeMap::new(),
                verifier_environment: std::collections::BTreeMap::new(),
                resources: None,
                agent_network: PhaseNetwork::Public,
                verifier_network: PhaseNetwork::Public,
                agent_timeout: None,
                verifier_timeout: None,
            },
            "Solve the task.",
            tempfile::tempdir().unwrap(),
        );
        task.set_offline_images(true);
        task
    }

    #[test]
    fn offline_prebuilt_resolution_never_pulls_and_a_miss_is_labeled_offline() {
        // A daemon-local prebuilt reference resolves with no pull.
        let runtime = Runtime {
            present: Cell::new(true),
            failed: false,
            pulls: Cell::new(0),
        };
        let image =
            offline_acquire_local(&runtime, "fixture:tag", Duration::from_secs(30), None).unwrap();
        assert_eq!(image, identity().image_id());
        assert_eq!(runtime.pulls.get(), 0);
        // A confirmed local miss refuses offline instead of pulling.
        let runtime = Runtime {
            present: Cell::new(false),
            failed: false,
            pulls: Cell::new(0),
        };
        let error = offline_acquire_local(&runtime, "fixture:tag", Duration::from_secs(30), None)
            .unwrap_err();
        assert!(error.to_string().contains("offline"), "{error}");
        assert!(error.to_string().contains("fixture:tag"), "{error}");
        assert_eq!(runtime.pulls.get(), 0);
        // A zero deadline stays a phase timeout, not an acquisition trial.
        let error =
            offline_acquire_local(&runtime, "fixture:tag", Duration::ZERO, None).unwrap_err();
        assert!(
            matches!(error, EvalExecutionError::Timeout { .. }),
            "{error}"
        );
    }

    #[test]
    fn offline_build_reuses_only_a_daemon_local_tag_of_the_target_platform() {
        let task = offline_task();
        let tag = task_image_tag(&task);
        // A local tag of the build platform is reused as the pinned image ID;
        // the build path (which would fail closed in this fixture) never runs.
        let runtime = Runtime {
            present: Cell::new(true),
            failed: false,
            pulls: Cell::new(0),
        };
        assert_eq!(
            build_task_image(&runtime, &task, &tag).unwrap(),
            identity().image_id()
        );
        assert_eq!(runtime.pulls.get(), 0);
        // A confirmed local miss refuses offline instead of building.
        let runtime = Runtime {
            present: Cell::new(false),
            failed: false,
            pulls: Cell::new(0),
        };
        let error = build_task_image(&runtime, &task, &tag).unwrap_err();
        assert!(error.to_string().contains("offline"), "{error}");
        assert!(error.to_string().contains(&tag), "{error}");
        assert_eq!(runtime.pulls.get(), 0);
        // A daemon error is never reclassified as a cache miss.
        let runtime = Runtime {
            present: Cell::new(false),
            failed: true,
            pulls: Cell::new(0),
        };
        let error = build_task_image(&runtime, &task, &tag).unwrap_err();
        assert!(
            error.to_string().contains("fixture daemon error"),
            "{error}"
        );
        // A local tag of another platform is not the image this run requires.
        let runtime = Runtime {
            present: Cell::new(true),
            failed: false,
            pulls: Cell::new(0),
        };
        let error = build_task_image_for(
            &runtime,
            &task,
            &tag,
            Some(&ImageEmulation::CrossPlatform {
                image: ("linux".to_owned(), "arm64".to_owned()),
                daemon: ("linux".to_owned(), "amd64".to_owned()),
            }),
        )
        .unwrap_err();
        assert!(error.to_string().contains("linux/arm64"), "{error}");
        assert_eq!(runtime.pulls.get(), 0);
    }
}

#[cfg(test)]
mod build_base_pull_tests {
    use super::*;
    use crate::execution::contracts::execution::*;
    use crate::model::wire::execution_error::EvalExecutionPhase;
    use crate::model::wire::plan::ProviderCapabilities;
    use crate::model::wire::policy::PhaseNetwork;
    use std::cell::{Cell, RefCell};
    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex};

    fn built_id() -> String {
        format!("sha256:{}", "b".repeat(64))
    }

    fn built_identity() -> DockerLocalImageIdentity {
        DockerLocalImageIdentity::new(built_id(), "linux".into(), "amd64".into())
    }

    /// An online Build task whose environment Dockerfile carries the given text.
    fn online_task(name: &str, dockerfile: &str) -> BoundHarborTask {
        use crate::execution::task::harbor::TaskManifest;
        let digest =
            aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(name.as_bytes());
        let task = BoundHarborTask::synthetic(
            TaskManifest {
                name: name.to_owned(),
                ordinal: 0,
                dataset_name: "dataset".to_owned(),
                lock_sha256: "1".repeat(64),
                selection_sha256: "2".repeat(64),
                harbor_sha256: "3".repeat(64),
                source_digest: digest.clone(),
                normalized_package_digest: digest,
                workdir: "/testbed".to_owned(),
                user: None,
                verifier_user: None,
                environment: std::collections::BTreeMap::new(),
                verifier_environment: std::collections::BTreeMap::new(),
                resources: None,
                agent_network: PhaseNetwork::Public,
                verifier_network: PhaseNetwork::Public,
                agent_timeout: None,
                verifier_timeout: None,
            },
            "Solve the task.",
            tempfile::tempdir().unwrap(),
        );
        let context = task.inputs.environment_context().unwrap();
        std::fs::create_dir_all(context).unwrap();
        std::fs::write(context.join("Dockerfile"), dockerfile).unwrap();
        task
    }

    #[derive(Clone)]
    struct Capture(Arc<Mutex<Vec<u8>>>);

    impl std::io::Write for Capture {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn captured_info_log() -> (Capture, tracing::subscriber::DefaultGuard) {
        let capture = Capture(Arc::new(Mutex::new(Vec::new())));
        let guard = tracing::subscriber::set_default(
            tracing_subscriber::fmt()
                .with_ansi(false)
                .with_max_level(tracing::Level::INFO)
                .with_writer({
                    let capture = capture.clone();
                    move || capture.clone()
                })
                .finish(),
        );
        (capture, guard)
    }

    /// Base references the fixture Dockerfiles use.
    const FIXTURE_BASES: [&str; 3] = ["alpine:3.21", "busybox:1.37", "ubuntu:24.04"];

    /// A daemon that builds through `build_image_id`, holds only
    /// `local_bases` for the build platform, and records platform pulls with
    /// scripted per-pull outcomes and an optional scripted lookup failure.
    struct BuildRuntime {
        local_bases: Vec<String>,
        lookups: Cell<usize>,
        lookup_error: Option<EvalExecutionError>,
        pulls: RefCell<Vec<(String, String)>>,
        pull_outcomes: RefCell<std::collections::VecDeque<Result<(), EvalExecutionError>>>,
        builds: Cell<usize>,
    }
    impl BuildRuntime {
        fn online() -> Self {
            Self {
                local_bases: Vec::new(),
                lookups: Cell::new(0),
                lookup_error: None,
                pulls: RefCell::new(Vec::new()),
                pull_outcomes: RefCell::new(VecDeque::new()),
                builds: Cell::new(0),
            }
        }
    }
    impl DockerRuntime for BuildRuntime {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::none().with_docker()
        }
        fn build_platform(&self) -> Result<(String, String), EvalExecutionError> {
            Ok(("linux".to_owned(), "amd64".to_owned()))
        }
        fn lookup_local_image(
            &self,
            image: &str,
            _: Duration,
        ) -> Result<Option<DockerLocalImageIdentity>, EvalExecutionError> {
            self.lookups.set(self.lookups.get() + 1);
            if let Some(error) = &self.lookup_error {
                return Err(error.clone());
            }
            // Only a fixture base's confirmed absence reads as absent.
            if FIXTURE_BASES.contains(&image) && !self.local_bases.iter().any(|b| b == image) {
                return Ok(None);
            }
            Ok(Some(built_identity()))
        }
        fn inspect_local_image(
            &self,
            reference: &str,
            _: Duration,
        ) -> Result<DockerLocalImageIdentity, EvalExecutionError> {
            if FIXTURE_BASES.contains(&reference)
                && !self.local_bases.iter().any(|b| b == reference)
            {
                return Err(EvalExecutionError::ProcessFailure("no such image".into()));
            }
            Ok(built_identity())
        }
        fn pull_image_bounded_for_platform(
            &self,
            image: &str,
            platform: &str,
            _: Duration,
        ) -> Result<(), EvalExecutionError> {
            self.pulls
                .borrow_mut()
                .push((image.to_owned(), platform.to_owned()));
            self.pull_outcomes
                .borrow_mut()
                .pop_front()
                .unwrap_or(Ok(()))
        }
        fn build_image_id(&self, _: &DockerBuildRequest) -> Result<String, EvalExecutionError> {
            self.builds.set(self.builds.get() + 1);
            Ok(built_id())
        }
        fn build(&self, _: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
            panic!("the binding builds through build_image_id")
        }
        fn create(&self, _: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn start(&self, _: &DockerStartRequest) -> Result<(), EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn exec(&self, _: &DockerExecRequest) -> Result<(), EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn copy(&self, _: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn remove(&self, _: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
            panic!("unexpected test case")
        }
    }

    /// A pull-capable-by-default runtime: the trait's fail-closed default is
    /// the "no pre-pull visibility" provider posture.
    struct NoPlatformPullRuntime(BuildRuntime);
    impl DockerRuntime for NoPlatformPullRuntime {
        fn capabilities(&self) -> ProviderCapabilities {
            self.0.capabilities()
        }
        fn build_platform(&self) -> Result<(String, String), EvalExecutionError> {
            self.0.build_platform()
        }
        fn inspect_local_image(
            &self,
            reference: &str,
            deadline: Duration,
        ) -> Result<DockerLocalImageIdentity, EvalExecutionError> {
            self.0.inspect_local_image(reference, deadline)
        }
        fn build_image_id(
            &self,
            request: &DockerBuildRequest,
        ) -> Result<String, EvalExecutionError> {
            self.0.build_image_id(request)
        }
        fn build(&self, _: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn create(&self, _: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn start(&self, _: &DockerStartRequest) -> Result<(), EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn exec(&self, _: &DockerExecRequest) -> Result<(), EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn copy(&self, _: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn remove(&self, _: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
            panic!("unexpected test case")
        }
    }

    #[test]
    fn a_first_touch_build_pulls_each_missing_base_with_a_logged_start_and_finish() {
        let task = online_task(
            "first-touch",
            "FROM alpine:3.21 AS builder\nFROM busybox:1.37\n",
        );
        let tag = task_image_tag(&task);
        let runtime = BuildRuntime::online();
        let (capture, _guard) = captured_info_log();
        assert_eq!(build_task_image(&runtime, &task, &tag).unwrap(), built_id());
        assert_eq!(
            *runtime.pulls.borrow(),
            [
                ("alpine:3.21".to_owned(), "linux/amd64".to_owned()),
                ("busybox:1.37".to_owned(), "linux/amd64".to_owned()),
            ]
        );
        assert_eq!(runtime.builds.get(), 1);
        let log = String::from_utf8(capture.0.lock().unwrap().clone()).unwrap();
        assert_eq!(
            log.matches("pulling the task image's base image").count(),
            2,
            "{log}"
        );
        assert_eq!(
            log.matches("base image ready for the task image build")
                .count(),
            2,
            "{log}"
        );
        assert!(log.contains("base_image=alpine:3.21"), "{log}");
        assert!(log.contains("base_image=busybox:1.37"), "{log}");
        assert!(log.contains("building the task image with docker"), "{log}");
        assert!(log.contains("task image ready"), "{log}");
    }

    #[test]
    fn daemon_local_bases_of_the_target_platform_are_not_repulled_or_logged() {
        let task = online_task("cached-bases", "FROM alpine:3.21\nFROM busybox:1.37\n");
        let tag = task_image_tag(&task);
        let runtime = BuildRuntime {
            local_bases: FIXTURE_BASES.map(str::to_owned).into(),
            ..BuildRuntime::online()
        };
        let (capture, _guard) = captured_info_log();
        assert_eq!(build_task_image(&runtime, &task, &tag).unwrap(), built_id());
        assert!(runtime.pulls.borrow().is_empty());
        assert_eq!(runtime.builds.get(), 1);
        let log = String::from_utf8(capture.0.lock().unwrap().clone()).unwrap();
        assert!(
            !log.contains("pulling the task image's base image"),
            "{log}"
        );
        assert!(log.contains("building the task image with docker"), "{log}");
    }

    #[test]
    fn a_provider_without_platform_pull_authority_still_builds() {
        let task = online_task("no-pull-authority", "FROM alpine:3.21\n");
        let tag = task_image_tag(&task);
        let runtime = NoPlatformPullRuntime(BuildRuntime::online());
        let (capture, _guard) = captured_info_log();
        assert_eq!(build_task_image(&runtime, &task, &tag).unwrap(), built_id());
        assert_eq!(runtime.0.builds.get(), 1);
        let log = String::from_utf8(capture.0.lock().unwrap().clone()).unwrap();
        // Every pull start line is paired: the provider's fail-closed refusal
        // is logged, and the build still runs and pulls as it always has.
        assert!(log.contains("pulling the task image's base image"), "{log}");
        assert!(
            log.contains(
                "base image pre-pull unavailable; the build performs any needed pull itself"
            ),
            "{log}"
        );
        assert!(
            !log.contains("base image ready for the task image build"),
            "{log}"
        );
        assert!(log.contains("building the task image with docker"), "{log}");
        assert!(log.contains("task image ready"), "{log}");
    }

    #[test]
    fn cancellation_and_terminal_uncertainty_propagate_without_a_build() {
        for expected in [
            EvalExecutionError::Cancelled,
            EvalExecutionError::TerminalUncertainty {
                phase: EvalExecutionPhase::CollectionHook,
                container: "alpine:3.21".to_owned(),
                reason: "bounded Docker child could not be reaped".to_owned(),
            },
            EvalExecutionError::Timeout {
                phase: EvalExecutionPhase::CollectionHook,
                timeout: Duration::from_secs(600),
            },
        ] {
            let task = online_task("must-propagate", "FROM alpine:3.21\nFROM busybox:1.37\n");
            let tag = task_image_tag(&task);
            let runtime = BuildRuntime {
                pull_outcomes: RefCell::new(VecDeque::from([Err(expected.clone())])),
                ..BuildRuntime::online()
            };
            let error = build_task_image(&runtime, &task, &tag).unwrap_err();
            assert_eq!(error, expected);
            // The failing first pull is the only one, and no build is attempted.
            assert_eq!(runtime.pulls.borrow().len(), 1);
            assert_eq!(runtime.builds.get(), 0);
        }
    }

    #[test]
    fn lookup_custody_failures_propagate_without_a_pull_or_build() {
        for expected in [
            EvalExecutionError::Cancelled,
            EvalExecutionError::TerminalUncertainty {
                phase: EvalExecutionPhase::CollectionHook,
                container: "alpine:3.21".to_owned(),
                reason: "bounded Docker child could not be reaped".to_owned(),
            },
        ] {
            let task = online_task("lookup-custody", "FROM alpine:3.21\n");
            let tag = task_image_tag(&task);
            let runtime = BuildRuntime {
                lookup_error: Some(expected.clone()),
                ..BuildRuntime::online()
            };
            let error = build_task_image(&runtime, &task, &tag).unwrap_err();
            assert_eq!(error, expected);
            // A custody failure is not a cache miss: no pull, no build.
            assert!(runtime.pulls.borrow().is_empty());
            assert_eq!(runtime.builds.get(), 0);
        }
    }

    #[test]
    fn an_exhausted_shared_budget_gates_even_confirmed_local_bases() {
        // Every base is daemon-local, yet the budget is checked before any
        // lookup: exhaustion is the build phase timeout with no daemon call.
        let task = online_task("exhausted-budget", "FROM alpine:3.21\nFROM busybox:1.37\n");
        for (budget, elapsed) in [
            (Duration::ZERO, Duration::ZERO),
            (Duration::from_secs(5), Duration::from_secs(5)),
            (Duration::from_secs(5), Duration::from_secs(6)),
        ] {
            let runtime = BuildRuntime {
                local_bases: FIXTURE_BASES.map(str::to_owned).into(),
                ..BuildRuntime::online()
            };
            let error =
                pull_missing_base_images(&runtime, &task, budget, || elapsed, "linux", "amd64")
                    .unwrap_err();
            assert!(
                matches!(
                    error,
                    EvalExecutionError::Timeout {
                        phase: EvalExecutionPhase::CollectionHook,
                        timeout,
                    } if timeout == budget
                ),
                "{error}"
            );
            assert_eq!(runtime.lookups.get(), 0);
            assert!(runtime.pulls.borrow().is_empty());
        }
    }

    #[test]
    fn a_base_with_a_different_platform_qualifier_is_never_pre_pulled() {
        let task = online_task(
            "qualified-bases",
            "FROM --platform=linux/arm64 ubuntu:24.04 AS builder\nFROM --platform=linux/amd64 alpine:3.21\nFROM busybox:1.37\n",
        );
        let tag = task_image_tag(&task);
        let runtime = BuildRuntime::online();
        let (capture, _guard) = captured_info_log();
        assert_eq!(build_task_image(&runtime, &task, &tag).unwrap(), built_id());
        // The unqualified and build-platform-qualified refs are pulled at the
        // build platform; the arm64-qualified ref is left for the build.
        assert_eq!(
            *runtime.pulls.borrow(),
            [
                ("alpine:3.21".to_owned(), "linux/amd64".to_owned()),
                ("busybox:1.37".to_owned(), "linux/amd64".to_owned()),
            ]
        );
        assert_eq!(runtime.builds.get(), 1);
        let log = String::from_utf8(capture.0.lock().unwrap().clone()).unwrap();
        assert!(!log.contains("ubuntu:24.04"), "{log}");
        // The qualifier-aware parse does not narrow the plain base list.
        assert_eq!(
            platform::base_references(&task),
            ["alpine:3.21", "busybox:1.37", "ubuntu:24.04"]
        );
    }
}
