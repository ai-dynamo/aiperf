// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Publish a task image to a registry and retain its exact identity.
//!
//! A Kubernetes eval consumes task images from a registry, by platform manifest
//! digest, with the original manifest and config bytes behind it. This module
//! produces exactly that: it takes an image the daemon already holds — the
//! authored `environment/` build, or a prebuilt or overridden image under its
//! own upstream name — attaches the content-addressed reference, pushes it, then
//! reads the registry's own two documents back and assembles a
//! [`PreparedRegistryImageEntry`].
//!
//! The tag is content-addressed from the task's normalized package digest, so a
//! re-publish of unchanged content targets the same reference — which is what
//! makes the existence check in [`publish_task_image`] a safe reuse rather than
//! a gamble on a mutable name.
//!
//! Publication is client-side: it needs a Docker daemon. The detached
//! controller runs in-cluster without one, so it never calls this.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::Duration;

use crate::execution::contracts::execution::{DockerPushRequest, DockerRuntime, DockerTagRequest};
use crate::execution::task::harbor::BoundHarborTask;
use crate::execution::task::image::registry::PREPARED_REGISTRY_IMAGES_SCHEMA;
use crate::execution::task::image::registry::PreparedRegistryImageEntry;
use crate::execution::task::image::registry::PreparedRegistryImages;
use crate::execution::task::image::{ImageEmulation, build_task_image_for, task_image_tag};
use crate::runs::trial::{HarborWorker, LocalProvider};
use aiperf_core::digest::artifact_digest::ArtifactDigest;

use super::registry_client::{RegistryClient, RegistryClientError, RegistryReference};

/// Bound on one task's tag, push or registry read.
const PUBLISH_DEADLINE: Duration = Duration::from_secs(3600);

/// Publication failed. No credential value is included.
#[derive(Debug, thiserror::Error)]
pub enum PublishError {
    /// The repository, tag or local image name is malformed.
    #[error("invalid publication request")]
    Request,
    /// The Docker worker that owns image acquisition could not be opened.
    #[error("publication needs a Docker image runtime")]
    Worker,
    /// The requested target platform is not one Docker can build for.
    #[error("publication target platform is not a buildable image platform")]
    Platform,
    /// The acquired image is not the platform this publication is for. A
    /// prebuilt or overridden image cannot be re-platformed by publication.
    #[error("the acquired image is not the platform this publication targets")]
    PlatformMismatch,
    /// The acquired image could not be inspected.
    #[error("the acquired image could not be inspected")]
    Acquire,
    /// Attaching the registry reference to the local image failed.
    #[error("task image tag failed")]
    Tag,
    /// The registry push failed.
    #[error("task image push failed")]
    Push,
    /// The registry could not be read back.
    #[error("registry read-back failed: {0}")]
    Registry(#[from] RegistryClientError),
    /// The registry returned an identity that does not match the pushed tag.
    #[error("published identity does not match the pushed reference")]
    Identity,
}

/// One task image to publish.
pub struct PublishRequest {
    /// Exact selected task name; the prepared entry binds it verbatim.
    pub task: String,
    /// Original imported source identity.
    pub source_digest: ArtifactDigest,
    /// Normalized task package identity; also the tag's content input.
    pub normalized_package_digest: ArtifactDigest,
    /// Registry host and repository path, without tag or scheme.
    pub repository: String,
    /// The `(os, architecture)` this publication is for, which the tag carries.
    pub platform: (String, String),
    /// The image the daemon already holds, under whatever name it arrived.
    pub local_image: String,
    /// Directory holding the explicit `config.json` the push authenticates with.
    pub docker_config: PathBuf,
}

impl PublishRequest {
    /// The content-addressed tag for this task's package identity and platform.
    ///
    /// Derived from the normalized package digest so identical content always
    /// targets the same reference, and from the platform so a publication for
    /// one platform can never be silently reused for another. Without the
    /// platform in the tag, a wrong-platform push would occupy the reference
    /// and every later run would read it back as a hit.
    pub fn tag(&self) -> String {
        let digest = self.normalized_package_digest.as_str();
        let hex = digest.strip_prefix("blake3:").unwrap_or(digest);
        format!(
            "pkg-{}-{}-{}",
            &hex[..hex.len().min(32)],
            self.platform.0,
            self.platform.1
        )
    }

    /// The full `<host>/<repository>:<tag>` reference to push and read back.
    pub fn reference(&self) -> String {
        format!("{}:{}", self.repository, self.tag())
    }
}

/// One published task image and whether the push was needed.
#[derive(Debug)]
pub struct PublishedTaskImage {
    /// The exact prepared-registry entry the manifest will carry.
    pub entry: PreparedRegistryImageEntry,
    /// True when the reference already resolved and nothing was pushed.
    pub reused: bool,
}

/// Tags, pushes and reads back one task image.
///
/// A reference that already resolves to a platform manifest is reused without
/// re-pushing, matching Harbor's `_image_exists` fast path. A refusal is an
/// error, never a miss: an authorization failure must not be read as "needs
/// publishing".
pub async fn publish_task_image(
    runtime: &Rc<dyn DockerRuntime>,
    client: &RegistryClient,
    request: &PublishRequest,
) -> Result<PublishedTaskImage, PublishError> {
    let reference =
        RegistryReference::parse(&request.reference()).map_err(|_| PublishError::Request)?;
    if request.local_image.is_empty() {
        return Err(PublishError::Request);
    }

    // The acquired image's own platform, checked before any registry effect.
    // An authored `environment/` build is already built for the target, but a
    // prebuilt or overridden image is acquired as it is: publication cannot
    // re-platform an image it did not build, so a mismatch is refused here
    // rather than pushed and left for Kubernetes admission to reject.
    //
    // The variant matters as much as the OS and architecture, and it is the
    // case a same-OS/architecture image reaches: `linux/arm64/v8` has the
    // target's OS and architecture but is refused by the prepared-registry
    // contract. Checking it only on read-back would push first and leave the
    // reference occupied, so every later run would reuse the refusal.
    let identity = runtime
        .inspect_local_image(&request.local_image, PUBLISH_DEADLINE)
        .map_err(|_| PublishError::Acquire)?;
    if identity.os() != request.platform.0
        || identity.architecture() != request.platform.1
        || identity.variant().is_some()
    {
        return Err(PublishError::PlatformMismatch);
    }

    let reused = client.manifest_exists(&reference).await?;
    if !reused {
        let tag = DockerTagRequest::new([
            "tag".to_owned(),
            request.local_image.clone(),
            request.reference(),
        ])
        .with_deadline(PUBLISH_DEADLINE);
        runtime.tag_image(&tag).map_err(|_| PublishError::Tag)?;

        let push = DockerPushRequest::new(["push".to_owned(), request.reference()])
            .with_docker_config(request.docker_config.clone())
            .with_deadline(PUBLISH_DEADLINE);
        runtime.push_image(&push).map_err(|_| PublishError::Push)?;
    }

    let manifest = client.manifest(&reference).await?;
    if manifest.identity.repository != request.repository {
        return Err(PublishError::Identity);
    }
    // The registry's own answer is the last word: a reference that resolved to
    // the wrong platform is refused, not recorded.
    if manifest.identity.platform.os != request.platform.0
        || manifest.identity.platform.architecture != request.platform.1
        || manifest.identity.platform.variant.is_some()
    {
        return Err(PublishError::PlatformMismatch);
    }
    Ok(PublishedTaskImage {
        reused,
        entry: PreparedRegistryImageEntry {
            task: request.task.clone(),
            source_digest: request.source_digest.clone(),
            normalized_package_digest: request.normalized_package_digest.clone(),
            image: manifest.identity,
            manifest_json: manifest.manifest_json,
            config_json: manifest.config_json,
            verifier: None,
            authored_step_ordinal: None,
        },
    })
}

/// Assembles the strict prepared-registry document from published entries.
pub fn prepared_images(entries: Vec<PreparedRegistryImageEntry>) -> PreparedRegistryImages {
    PreparedRegistryImages {
        schema: PREPARED_REGISTRY_IMAGES_SCHEMA.to_owned(),
        entries,
    }
}

/// Writes the prepared-registry manifest so a reader never sees a partial file.
///
/// The document is staged beside its destination and renamed into place, so an
/// interrupted write leaves the previous manifest intact rather than a
/// truncated one a later run would refuse.
pub fn write_prepared_images(
    path: &Path,
    manifest: &PreparedRegistryImages,
) -> Result<(), PublishError> {
    manifest.validate().map_err(|_| PublishError::Request)?;
    let bytes = serde_json::to_vec(manifest).map_err(|_| PublishError::Request)?;
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut staged = tempfile::NamedTempFile::new_in(parent).map_err(|_| PublishError::Request)?;
    std::io::Write::write_all(&mut staged, &bytes).map_err(|_| PublishError::Request)?;
    staged
        .as_file()
        .sync_all()
        .map_err(|_| PublishError::Request)?;
    staged.persist(path).map_err(|_| PublishError::Request)?;
    Ok(())
}

/// The emulation a publication builds under, from its target and the daemon's
/// own platform.
///
/// `Ok(None)` means the two agree, so the daemon's native build is already the
/// target. A target Docker's image inspection could never report is refused
/// rather than built under a label that would not be truthful.
fn publication_emulation(
    target: Option<&(String, String)>,
    daemon: &(String, String),
) -> Result<Option<ImageEmulation>, PublishError> {
    let Some((os, architecture)) = target else {
        return Ok(None);
    };
    ImageEmulation::between(
        (os.as_str(), architecture.as_str()),
        (daemon.0.as_str(), daemon.1.as_str()),
    )
    .map_err(|_| PublishError::Platform)
}

/// One task's publication outcome.
#[derive(Debug)]
pub enum PublishOutcome {
    /// The reference already resolved to a platform manifest; nothing was pushed.
    Reused(Box<PreparedRegistryImageEntry>),
    /// The image was tagged, pushed and read back.
    Published(Box<PreparedRegistryImageEntry>),
    /// This task failed; the remaining tasks are still attempted.
    Failed {
        /// The exact selected task name.
        task: String,
        /// Why publication failed, without a credential value.
        reason: String,
    },
}

impl PublishOutcome {
    /// The exact selected task name.
    pub fn task(&self) -> &str {
        match self {
            Self::Reused(entry) | Self::Published(entry) => &entry.task,
            Self::Failed { task, .. } => task,
        }
    }

    /// The retained entry, when this task published or reused one.
    pub fn entry(self) -> Option<PreparedRegistryImageEntry> {
        match self {
            Self::Reused(entry) | Self::Published(entry) => Some(*entry),
            Self::Failed { .. } => None,
        }
    }
}

/// Bounds on one publication command.
#[derive(Default)]
pub struct PublishOptions {
    /// Operator-shutdown source shared with the worker and each bounded Docker
    /// pump. `None` runs to completion.
    pub cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
    /// Clock construction for the worker; `None` uses the real clock.
    pub clock_factory:
        Option<std::sync::Arc<dyn Fn() -> Rc<dyn aiperf_core::clock::Clock> + Send + Sync>>,
    /// The `(os, architecture)` the published image must be built for.
    ///
    /// `None` builds for the client daemon's own platform, which is right for a
    /// Docker run. A Kubernetes run must name its target: admission requires the
    /// task image's platform to equal the helper's, so a client on another
    /// platform would otherwise build and push an image the run then refuses —
    /// after the push has already happened.
    pub target_platform: Option<(String, String)>,
}

/// Acquires each task image locally and publishes it to `repository`.
///
/// Sequential and resumable: a reference that already resolves is reused, so an
/// interrupted publication continues instead of re-pushing. A task that fails
/// does not stop the others — the caller decides whether the partial manifest
/// is usable, and every failure is reported by name.
pub async fn publish_command(
    tasks: &[BoundHarborTask],
    options: &PublishOptions,
    provider: &LocalProvider,
    client: &RegistryClient,
    repository: &str,
    docker_config: &Path,
) -> Result<Vec<PublishOutcome>, PublishError> {
    let clock: Rc<dyn aiperf_core::clock::Clock> = match &options.clock_factory {
        Some(factory) => factory(),
        None => aiperf_core::clock::RealClock::new(),
    };
    let worker = HarborWorker::open_on(provider, &clock, options.cancellation.clone())
        .map_err(|_| PublishError::Worker)?;
    let runtime = worker
        .services(&clock)
        .image_runtime
        .clone()
        .ok_or(PublishError::Worker)?;

    // Build for the run's target platform, not the client daemon's.
    let daemon = runtime
        .build_platform()
        .map_err(|_| PublishError::Platform)?;
    let emulation = publication_emulation(options.target_platform.as_ref(), &daemon)?;
    // The platform every entry is published for: the named target, or the
    // daemon's own when the run has no constraint.
    let platform = options
        .target_platform
        .clone()
        .unwrap_or_else(|| daemon.clone());

    let mut outcomes = Vec::with_capacity(tasks.len());
    for task in tasks {
        if options
            .cancellation
            .as_ref()
            .is_some_and(aiperf_core::clock::cancellation::RunCancellation::is_cancelled)
        {
            break;
        }
        let request = PublishRequest {
            task: task.manifest.name.clone(),
            source_digest: task.manifest.source_digest.clone(),
            normalized_package_digest: task.manifest.normalized_package_digest.clone(),
            repository: repository.to_owned(),
            platform: platform.clone(),
            local_image: String::new(),
            docker_config: docker_config.to_path_buf(),
        };
        // The task's own image: the authored `environment/` build, or the
        // prebuilt or overridden image under whatever name it arrived.
        let local_image = match build_task_image_for(
            runtime.as_ref(),
            task,
            &task_image_tag(task),
            emulation.as_ref(),
        ) {
            Ok(local_image) => local_image,
            Err(error) => {
                outcomes.push(PublishOutcome::Failed {
                    task: request.task,
                    reason: format!("image acquisition failed: {error}"),
                });
                continue;
            }
        };
        let request = PublishRequest {
            local_image,
            ..request
        };
        match publish_task_image(&runtime, client, &request).await {
            Ok(published) if published.reused => {
                outcomes.push(PublishOutcome::Reused(Box::new(published.entry)))
            }
            Ok(published) => outcomes.push(PublishOutcome::Published(Box::new(published.entry))),
            Err(error) => outcomes.push(PublishOutcome::Failed {
                task: request.task,
                reason: error.to_string(),
            }),
        }
    }
    worker.close().await;
    Ok(outcomes)
}

/// The Docker CLI environment a publication has to agree with.
///
/// The caller snapshots these from its own process environment (through the
/// env crate) and passes them in, so this crate never reads ambient globals and
/// tests inject every value. None of these is a credential source: they decide
/// only which config directory and context the operator's own CLI is using.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DockerCliEnvironment {
    /// `DOCKER_CONFIG`: the explicit config directory, when set.
    pub docker_config: Option<OsString>,
    /// `DOCKER_CONTEXT`: the explicit context selection, when set.
    pub docker_context: Option<String>,
    /// `HOME`: the fallback root of `~/.docker` when `DOCKER_CONFIG` is unset.
    pub home: Option<OsString>,
}

impl DockerCliEnvironment {
    /// The Docker config directory the operator's own CLI is using.
    ///
    /// This is the directory whose context selection publication has to
    /// preserve; it is never a credential source.
    pub fn config_directory(&self) -> Option<PathBuf> {
        if let Some(explicit) = &self.docker_config {
            let path = PathBuf::from(explicit);
            return path.is_dir().then_some(path);
        }
        let path = PathBuf::from(self.home.as_ref()?).join(".docker");
        path.is_dir().then_some(path)
    }

    /// The explicit `DOCKER_CONTEXT` selection, when it names a context.
    fn context_override(&self) -> Option<&str> {
        self.docker_context
            .as_deref()
            .filter(|context| !context.is_empty())
    }
}

/// Resolves the explicit credential directory a publication authenticates with.
///
/// The caller supplies a Docker `auths` document; this writes it into a private
/// directory and returns that directory, so the value never becomes an argument.
///
/// `ambient` is the operator's Docker CLI environment. Its config directory is
/// read for one thing only: the **context selection**. `DOCKER_CONFIG` decides
/// which daemon the CLI talks to as well as which credentials it reads, so an
/// auth-only directory would silently drop a named context and send the push to
/// `default` — a different daemon from the one `build` and `tag` used. The
/// selection and the context metadata it names are carried across; the ambient
/// file's credentials are not, because the caller's document is the only
/// credential source.
pub fn credential_directory(
    document: &[u8],
    parent: &Path,
    ambient: &DockerCliEnvironment,
) -> Result<PathBuf, PublishError> {
    let directory = parent.join("docker-config");
    std::fs::create_dir_all(&directory).map_err(|_| PublishError::Request)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(&directory, std::fs::Permissions::from_mode(0o700))
            .map_err(|_| PublishError::Request)?;
    }

    let mut config: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(document).map_err(|_| PublishError::Request)?;
    if let Some(ambient_directory) = ambient.config_directory() {
        // The selection comes from `DOCKER_CONTEXT` when it is set, because
        // that variable outranks `currentContext` in the CLI's own resolution
        // order. Reading only the file would carry a selection the operator's
        // CLI is not using.
        let selected = ambient.context_override().map(str::to_owned).or_else(|| {
            std::fs::read(ambient_directory.join("config.json"))
                .ok()
                .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
                .and_then(|parsed| {
                    parsed
                        .get("currentContext")
                        .and_then(|value| value.as_str())
                        .map(str::to_owned)
                })
        });
        if let Some(context) = selected {
            // The context's own metadata (endpoint, TLS material) has to
            // travel with the selection or the CLI cannot resolve it.
            let contexts = ambient_directory.join("contexts");
            if contexts.is_dir() {
                copy_context_tree(&contexts, &directory.join("contexts"))?;
            }
            config.insert(
                "currentContext".to_owned(),
                serde_json::Value::String(context),
            );
        }
    }

    let path = directory.join("config.json");
    let bytes = serde_json::to_vec(&serde_json::Value::Object(config))
        .map_err(|_| PublishError::Request)?;
    std::fs::write(&path, bytes).map_err(|_| PublishError::Request)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))
            .map_err(|_| PublishError::Request)?;
    }
    Ok(directory)
}

/// Copies the ambient Docker `contexts/` metadata tree into the private
/// credential directory.
///
/// Bounded and symlink-refusing: the tree is a small set of JSON documents and
/// TLS files, and an entry that is not a regular file or directory is skipped
/// rather than followed.
fn copy_context_tree(source: &Path, destination: &Path) -> Result<(), PublishError> {
    std::fs::create_dir_all(destination).map_err(|_| PublishError::Request)?;
    let entries = std::fs::read_dir(source).map_err(|_| PublishError::Request)?;
    for entry in entries {
        let entry = entry.map_err(|_| PublishError::Request)?;
        let kind = entry.file_type().map_err(|_| PublishError::Request)?;
        let target = destination.join(entry.file_name());
        if kind.is_dir() {
            copy_context_tree(&entry.path(), &target)?;
        } else if kind.is_file() {
            std::fs::copy(entry.path(), &target).map_err(|_| PublishError::Request)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::contracts::execution::{
        DockerBuildRequest, DockerCopyRequest, DockerCreateRequest, DockerExecRequest,
        DockerRemoveRequest, DockerStartRequest,
    };
    use crate::model::wire::execution_error::EvalExecutionError;
    use crate::model::wire::plan::ProviderCapabilities;

    fn request() -> PublishRequest {
        PublishRequest {
            task: "instance_example".to_owned(),
            source_digest: ArtifactDigest::parse(format!("blake3:{}", "a".repeat(64)))
                .expect("digest"),
            normalized_package_digest: ArtifactDigest::parse(format!("blake3:{}", "b".repeat(64)))
                .expect("digest"),
            repository: "registry.example/team/images".to_owned(),
            platform: ("linux".to_owned(), "amd64".to_owned()),
            local_image: "aiperf-eval-task:0123456789abcdef".to_owned(),
            docker_config: PathBuf::from("/nonexistent"),
        }
    }

    #[test]
    fn the_tag_is_content_addressed_from_the_package_digest_and_platform() {
        let request = request();
        assert_eq!(request.tag(), format!("pkg-{}-linux-amd64", "b".repeat(32)));
        assert_eq!(
            request.reference(),
            format!(
                "registry.example/team/images:pkg-{}-linux-amd64",
                "b".repeat(32)
            )
        );
    }

    #[test]
    fn different_package_digests_never_share_a_tag() {
        let mut other = request();
        other.normalized_package_digest =
            ArtifactDigest::parse(format!("blake3:{}", "c".repeat(64))).expect("digest");
        assert_ne!(request().tag(), other.tag());
    }

    #[test]
    fn the_same_package_for_another_platform_never_shares_a_tag() {
        // Without the platform in the tag, a wrong-platform push would occupy
        // the reference and every later run would read it back as a hit.
        let mut other = request();
        other.platform = ("linux".to_owned(), "arm64".to_owned());
        assert_ne!(request().tag(), other.tag());
    }

    #[test]
    fn publication_builds_for_the_target_platform_not_the_daemons() {
        let arm64 = ("linux".to_owned(), "arm64".to_owned());
        let amd64 = ("linux".to_owned(), "amd64".to_owned());
        let daemon = ("linux".to_owned(), "arm64".to_owned());

        // No target: the daemon's own platform, which is right for a Docker run.
        assert!(publication_emulation(None, &daemon).expect("ok").is_none());

        // A target that agrees with the daemon needs no emulation label.
        assert!(
            publication_emulation(Some(&arm64), &daemon)
                .expect("ok")
                .is_none()
        );

        // A target that differs builds for the target, so Kubernetes admission
        // sees the platform its helper declares rather than the client's.
        let emulation = publication_emulation(Some(&amd64), &daemon)
            .expect("ok")
            .expect("a cross-platform build");
        assert_eq!(emulation.image_platform(), Some(("linux", "amd64")));

        // A platform Docker's inspection could never report is refused. Note
        // `x86_64` is *accepted*: it is Docker's own spelling for `amd64` and
        // is normalized, so it is not a refusal case.
        assert_eq!(
            publication_emulation(Some(&("linux".to_owned(), "x86_64".to_owned())), &daemon)
                .expect("normalized, not refused")
                .and_then(|emulation| emulation
                    .image_platform()
                    .map(|(os, arch)| { (os.to_owned(), arch.to_owned()) })),
            Some(("linux".to_owned(), "amd64".to_owned()))
        );
        let nonsense = ("linux".to_owned(), "not-a-platform".to_owned());
        assert!(matches!(
            publication_emulation(Some(&nonsense), &daemon),
            Err(PublishError::Platform)
        ));
    }

    /// An injected CLI environment whose config directory is `directory`.
    fn ambient_at(directory: &Path) -> DockerCliEnvironment {
        DockerCliEnvironment {
            docker_config: Some(directory.as_os_str().to_owned()),
            ..DockerCliEnvironment::default()
        }
    }

    fn written_context(directory: &Path) -> Option<String> {
        let written: serde_json::Value =
            serde_json::from_slice(&std::fs::read(directory.join("config.json")).expect("read"))
                .expect("json");
        written
            .get("currentContext")
            .and_then(|v| v.as_str())
            .map(str::to_owned)
    }

    #[test]
    fn the_config_directory_prefers_docker_config_over_home() {
        let explicit = tempfile::tempdir().expect("explicit");
        let home = tempfile::tempdir().expect("home");
        std::fs::create_dir_all(home.path().join(".docker")).expect("home docker");
        let environment = DockerCliEnvironment {
            docker_config: Some(explicit.path().as_os_str().to_owned()),
            docker_context: None,
            home: Some(home.path().as_os_str().to_owned()),
        };
        assert_eq!(
            environment.config_directory(),
            Some(explicit.path().to_path_buf())
        );
    }

    #[test]
    fn the_config_directory_falls_back_to_home_and_requires_a_directory() {
        let home = tempfile::tempdir().expect("home");
        let environment = DockerCliEnvironment {
            home: Some(home.path().as_os_str().to_owned()),
            ..DockerCliEnvironment::default()
        };
        assert_eq!(environment.config_directory(), None, "no ~/.docker yet");
        std::fs::create_dir_all(home.path().join(".docker")).expect("home docker");
        assert_eq!(
            environment.config_directory(),
            Some(home.path().join(".docker"))
        );

        // An explicit DOCKER_CONFIG that is not a directory does not fall back.
        let missing = DockerCliEnvironment {
            docker_config: Some(home.path().join("absent").into_os_string()),
            home: Some(home.path().as_os_str().to_owned()),
            ..DockerCliEnvironment::default()
        };
        assert_eq!(missing.config_directory(), None);
        assert_eq!(DockerCliEnvironment::default().config_directory(), None);
    }

    #[test]
    fn an_explicit_docker_context_outranks_the_ambient_file() {
        let scratch = tempfile::tempdir().expect("scratch");
        let ambient = tempfile::tempdir().expect("ambient");
        std::fs::write(
            ambient.path().join("config.json"),
            br#"{"currentContext":"from-file"}"#,
        )
        .expect("ambient config");
        let document = br#"{"auths":{}}"#;

        let mut environment = ambient_at(ambient.path());
        environment.docker_context = Some("from-env".to_owned());
        let directory =
            credential_directory(document, scratch.path(), &environment).expect("written");
        assert_eq!(written_context(&directory).as_deref(), Some("from-env"));

        // An empty DOCKER_CONTEXT is unset, so the file's selection applies.
        environment.docker_context = Some(String::new());
        let directory =
            credential_directory(document, scratch.path(), &environment).expect("written");
        assert_eq!(written_context(&directory).as_deref(), Some("from-file"));
    }

    #[test]
    fn no_context_is_carried_without_an_ambient_config_directory() {
        let scratch = tempfile::tempdir().expect("scratch");
        let environment = DockerCliEnvironment {
            docker_context: Some("from-env".to_owned()),
            ..DockerCliEnvironment::default()
        };
        let directory = credential_directory(br#"{"auths":{}}"#, scratch.path(), &environment)
            .expect("written");
        assert_eq!(written_context(&directory), None);
    }

    #[test]
    fn the_credential_directory_carries_the_ambient_context_selection() {
        let scratch = tempfile::tempdir().expect("scratch");
        let ambient = tempfile::tempdir().expect("ambient");
        std::fs::write(
            ambient.path().join("config.json"),
            br#"{"auths":{"other.example":{"auth":"c2VjcmV0"}},"currentContext":"remote-builder"}"#,
        )
        .expect("ambient config");
        std::fs::create_dir_all(ambient.path().join("contexts/meta/abc")).expect("contexts");
        std::fs::write(
            ambient.path().join("contexts/meta/abc/meta.json"),
            b"{\"Name\":\"remote-builder\"}",
        )
        .expect("context metadata");

        let document = br#"{"auths":{"registry.example/team":{"auth":"dQ=="}}}"#;
        let directory = credential_directory(document, scratch.path(), &ambient_at(ambient.path()))
            .expect("written");

        let written: serde_json::Value =
            serde_json::from_slice(&std::fs::read(directory.join("config.json")).expect("read"))
                .expect("json");
        // The selection travels, so the push reaches the same daemon the build
        // and tag did; the ambient file's credentials do not.
        assert_eq!(
            written.get("currentContext").and_then(|v| v.as_str()),
            Some("remote-builder")
        );
        let auths = written
            .get("auths")
            .and_then(|v| v.as_object())
            .expect("auths");
        assert!(auths.contains_key("registry.example/team"));
        assert!(
            !auths.contains_key("other.example"),
            "the ambient file is not a credential source"
        );
        assert!(
            directory.join("contexts/meta/abc/meta.json").is_file(),
            "the context metadata travels with the selection"
        );
    }

    #[test]
    fn the_credential_directory_omits_a_context_when_the_ambient_config_has_none() {
        let scratch = tempfile::tempdir().expect("scratch");
        let ambient = tempfile::tempdir().expect("ambient");
        std::fs::write(ambient.path().join("config.json"), br#"{"auths":{}}"#)
            .expect("ambient config");
        let document = br#"{"auths":{"registry.example/team":{"auth":"dQ=="}}}"#;
        let directory = credential_directory(document, scratch.path(), &ambient_at(ambient.path()))
            .expect("written");
        let written: serde_json::Value =
            serde_json::from_slice(&std::fs::read(directory.join("config.json")).expect("read"))
                .expect("json");
        assert!(written.get("currentContext").is_none());
    }

    #[test]
    fn an_empty_local_image_is_refused_before_any_effect() {
        let runtime: Rc<dyn DockerRuntime> = Rc::new(RefusingRuntime);
        let client =
            RegistryClient::from_docker_auths(br#"{"auths":{"registry.example":{"auth":"dQ=="}}}"#)
                .expect("client");
        let runtime_handle = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        let mut request = request();
        request.local_image = String::new();
        let error = runtime_handle
            .block_on(publish_task_image(&runtime, &client, &request))
            .expect_err("refused");
        assert!(matches!(error, PublishError::Request));
    }

    /// A runtime whose daemon holds an image of another platform. This is the
    /// prebuilt and override case: the image arrives as it is, and publication
    /// cannot re-platform an image it did not build.
    #[derive(Debug)]
    struct WrongPlatformRuntime;

    impl DockerRuntime for WrongPlatformRuntime {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::none()
        }

        fn inspect_local_image(
            &self,
            _: &str,
            _: std::time::Duration,
        ) -> Result<
            crate::execution::contracts::execution::DockerLocalImageIdentity,
            EvalExecutionError,
        > {
            Ok(
                crate::execution::contracts::execution::DockerLocalImageIdentity::new(
                    "sha256:0".to_owned(),
                    "linux".to_owned(),
                    "arm64".to_owned(),
                ),
            )
        }

        fn build(&self, _: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
            refuse()
        }

        fn create(&self, _: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
            refuse()
        }

        fn start(&self, _: &DockerStartRequest) -> Result<(), EvalExecutionError> {
            refuse()
        }

        fn exec(&self, _: &DockerExecRequest) -> Result<(), EvalExecutionError> {
            refuse()
        }

        fn copy(&self, _: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
            refuse()
        }

        fn remove(&self, _: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
            refuse()
        }
    }

    #[test]
    fn an_image_of_another_platform_is_refused_before_any_registry_effect() {
        let runtime: Rc<dyn DockerRuntime> = Rc::new(WrongPlatformRuntime);
        let client =
            RegistryClient::from_docker_auths(br#"{"auths":{"registry.example":{"auth":"dQ=="}}}"#)
                .expect("client");
        let runtime_handle = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        // The request targets linux/amd64; the daemon holds linux/arm64.
        let error = runtime_handle
            .block_on(publish_task_image(&runtime, &client, &request()))
            .expect_err("refused");
        assert!(matches!(error, PublishError::PlatformMismatch));
    }

    /// A runtime whose daemon holds an image of the target OS and architecture
    /// but with a variant. This is the case a same-platform prebuilt reaches:
    /// the prepared-registry contract refuses a variant, so the push must not
    /// happen — a push that precedes the refusal occupies the reference.
    #[derive(Debug)]
    struct VariantRuntime;

    impl DockerRuntime for VariantRuntime {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::none()
        }

        fn inspect_local_image(
            &self,
            _: &str,
            _: std::time::Duration,
        ) -> Result<
            crate::execution::contracts::execution::DockerLocalImageIdentity,
            EvalExecutionError,
        > {
            Ok(
                crate::execution::contracts::execution::DockerLocalImageIdentity::new(
                    "sha256:0".to_owned(),
                    "linux".to_owned(),
                    "amd64".to_owned(),
                )
                .with_variant(Some("v8".to_owned())),
            )
        }

        fn build(&self, _: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
            refuse()
        }

        fn create(&self, _: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
            refuse()
        }

        fn start(&self, _: &DockerStartRequest) -> Result<(), EvalExecutionError> {
            refuse()
        }

        fn exec(&self, _: &DockerExecRequest) -> Result<(), EvalExecutionError> {
            refuse()
        }

        fn copy(&self, _: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
            refuse()
        }

        fn remove(&self, _: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
            refuse()
        }
    }

    #[test]
    fn a_variant_bearing_image_is_refused_before_any_registry_effect() {
        // The tag carries the platform, so the OS/architecture guard passes and
        // only the variant distinguishes this image. Refusing it on read-back
        // would push first and leave the reference occupied forever.
        let runtime: Rc<dyn DockerRuntime> = Rc::new(VariantRuntime);
        let client =
            RegistryClient::from_docker_auths(br#"{"auths":{"registry.example":{"auth":"dQ=="}}}"#)
                .expect("client");
        let runtime_handle = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        let error = runtime_handle
            .block_on(publish_task_image(&runtime, &client, &request()))
            .expect_err("refused");
        assert!(matches!(error, PublishError::PlatformMismatch));
    }

    /// A runtime that performs no Docker work. The trait's operation methods
    /// have no defaults, so each refuses explicitly; the test only needs
    /// `capabilities`, which the publish path never reaches.
    #[derive(Debug)]
    struct RefusingRuntime;

    fn refuse() -> Result<(), EvalExecutionError> {
        Err(EvalExecutionError::UnsupportedEnforcement("test runtime"))
    }

    impl DockerRuntime for RefusingRuntime {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::none()
        }

        fn build(&self, _: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
            refuse()
        }

        fn create(&self, _: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
            refuse()
        }

        fn start(&self, _: &DockerStartRequest) -> Result<(), EvalExecutionError> {
            refuse()
        }

        fn exec(&self, _: &DockerExecRequest) -> Result<(), EvalExecutionError> {
            refuse()
        }

        fn copy(&self, _: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
            refuse()
        }

        fn remove(&self, _: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
            refuse()
        }
    }
}
