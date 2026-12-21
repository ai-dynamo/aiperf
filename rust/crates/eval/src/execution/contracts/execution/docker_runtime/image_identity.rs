// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Local image identity, facts parsing, commit IDs, and unverified-native binding.

use super::*;

/// Local, non-curated image facts. This is not native-execution attestation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DockerLocalImageIdentity {
    pub(super) image_id: String,
    pub(super) os: String,
    pub(super) architecture: String,
    /// The image's OCI variant, when its config declares one. Publication has
    /// to know this before it pushes: a variant-bearing image is refused by the
    /// prepared-registry contract, and a push that precedes the refusal leaves
    /// the reference occupied.
    pub(super) variant: Option<String>,
}

impl DockerLocalImageIdentity {
    /// Constructs the provider-observed local image facts.
    pub fn new(image_id: String, os: String, architecture: String) -> Self {
        Self {
            image_id,
            os,
            architecture,
            variant: None,
        }
    }

    /// Binds the OCI variant the image's own config declares.
    #[must_use]
    pub fn with_variant(mut self, variant: Option<String>) -> Self {
        self.variant = variant;
        self
    }

    /// The image's OCI variant, when its config declares one.
    pub fn variant(&self) -> Option<&str> {
        self.variant.as_deref()
    }

    /// Returns the immutable local image identifier used for creation.
    pub fn image_id(&self) -> &str {
        &self.image_id
    }
    /// Returns the inspected operating system.
    pub fn os(&self) -> &str {
        &self.os
    }
    /// Returns the inspected architecture.
    pub fn architecture(&self) -> &str {
        &self.architecture
    }
}

/// Actual Docker selection and image-native directory observed without starting
/// the image. The local selector is opaque, never asserted to be a config digest.
/// Missing selected-platform/manifest observations remain explicitly unknown;
/// neither the request nor an unqualified index inspection fills those facts.
/// This is not registry publication proof and never retains raw config ENV.
#[derive(Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DockerImageSelection {
    image_id: String,
    /// Exact Docker argument; empty explicitly suppresses ambient CLI defaults.
    platform_argument: String,
    working_directory: String,
    #[serde(default)]
    observed_platform: Option<crate::model::wire::image::ImagePlatform>,
    #[serde(default)]
    observed_manifest_digest: Option<String>,
}

impl std::fmt::Debug for DockerImageSelection {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DockerImageSelection")
            .field("image_id", &self.image_id)
            .field("has_explicit_platform", &!self.platform_argument.is_empty())
            .field("has_observed_platform", &self.observed_platform.is_some())
            .field("observed_manifest_digest", &self.observed_manifest_digest)
            .finish_non_exhaustive()
    }
}

impl DockerImageSelection {
    /// Construct actual provider observations, not verified registry metadata.
    pub fn new(
        image_id: String,
        platform_argument: String,
        working_directory: String,
        observed_platform: Option<crate::model::wire::image::ImagePlatform>,
        observed_manifest_digest: Option<String>,
    ) -> Result<Self, EvalExecutionError> {
        let selection = Self {
            image_id,
            platform_argument,
            working_directory,
            observed_platform,
            observed_manifest_digest,
        };
        selection.validate()?;
        Ok(selection)
    }

    /// Shape admission only; an imported receipt must be reobserved through
    /// actual Docker selection before use. Unknown facts are never inferred.
    pub fn validate(&self) -> Result<(), EvalExecutionError> {
        if !valid_local_image_id(&self.image_id)
            || self.platform_argument.contains('\0')
            || self.working_directory.contains('\0')
            || self
                .observed_manifest_digest
                .as_deref()
                .is_some_and(|digest| !crate::model::wire::image::is_sha256_digest(digest))
            || self
                .observed_platform
                .as_ref()
                .is_some_and(|platform| platform.os.is_empty() || platform.architecture.is_empty())
        {
            return Err(EvalExecutionError::UnsupportedEnforcement(
                "Docker selected image observation",
            ));
        }
        Ok(())
    }

    /// The actual opaque local selector, never replaced with a metadata digest.
    pub fn image_id(&self) -> &str {
        &self.image_id
    }
    /// Exact selected Docker platform argument, including explicit empty.
    pub fn platform_argument(&self) -> &str {
        &self.platform_argument
    }
    /// Actual selected image-native directory; empty means Docker's unspecified.
    pub fn working_directory(&self) -> &str {
        &self.working_directory
    }
    /// Daemon-reported selected manifest platform, unknown on older APIs.
    pub fn observed_platform(&self) -> Option<&crate::model::wire::image::ImagePlatform> {
        self.observed_platform.as_ref()
    }
    /// Observed selected manifest digest, never a verified publication tuple.
    pub fn observed_manifest_digest(&self) -> Option<&str> {
        self.observed_manifest_digest.as_deref()
    }
}

/// Parse a full stopped-container inspection without retaining raw config ENV.
/// The provider owns create/cancellation/cleanup and must check the container
/// incarnation separately. No image-native fact comes from index inspection.
pub fn parse_docker_stopped_image_selection(
    image_id: &str,
    platform_argument: &str,
    bytes: &[u8],
) -> Result<DockerImageSelection, EvalExecutionError> {
    let refused =
        || EvalExecutionError::UnsupportedEnforcement("Docker selected image observation");
    if bytes.len() > crate::model::wire::image::MAX_REGISTRY_METADATA_BYTES {
        return Err(refused());
    }
    let document: serde_json::Value = serde_json::from_slice(bytes).map_err(|_| refused())?;
    if document.get("Image").and_then(serde_json::Value::as_str) != Some(image_id)
        || document
            .pointer("/State/Running")
            .and_then(serde_json::Value::as_bool)
            != Some(false)
        || document
            .pointer("/State/Status")
            .and_then(serde_json::Value::as_str)
            != Some("created")
    {
        return Err(refused());
    }
    let workdir = match document.pointer("/Config/WorkingDir") {
        Some(serde_json::Value::String(value)) => value.clone(),
        _ => return Err(refused()),
    };
    let descriptor = document
        .get("ImageManifestDescriptor")
        .filter(|value| !value.is_null());
    let observed_manifest_digest = descriptor
        .map(|descriptor| {
            descriptor
                .get("digest")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned)
                .ok_or_else(refused)
        })
        .transpose()?;
    let observed_platform = descriptor
        .and_then(|descriptor| descriptor.get("platform"))
        .filter(|value| !value.is_null())
        .map(|platform| {
            // OCI descriptors may also report os.version/os.features. Those
            // unconsumed observation fields do not become authoring DTO keys.
            let text = |key| {
                platform
                    .get(key)
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_owned)
                    .ok_or_else(refused)
            };
            let variant = match platform.get("variant") {
                None | Some(serde_json::Value::Null) => None,
                Some(serde_json::Value::String(value)) => Some(value.clone()),
                Some(_) => return Err(refused()),
            };
            Ok::<_, EvalExecutionError>(crate::model::wire::image::ImagePlatform {
                os: text("os")?,
                architecture: text("architecture")?,
                variant,
            })
        })
        .transpose()?;
    DockerImageSelection::new(
        image_id.into(),
        platform_argument.into(),
        workdir,
        observed_platform,
        observed_manifest_digest,
    )
}

/// Inspected identity and size of one local image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DockerImageFacts {
    pub(super) image_id: String,
    pub(super) size_bytes: u64,
}

impl DockerImageFacts {
    /// Constructs provider-observed image facts.
    pub fn new(image_id: String, size_bytes: u64) -> Self {
        Self {
            image_id,
            size_bytes,
        }
    }
    /// The immutable local image ID.
    pub fn image_id(&self) -> &str {
        &self.image_id
    }
    /// The size the daemon reports.
    pub fn size_bytes(&self) -> u64 {
        self.size_bytes
    }
}

/// Bound on one image facts inspection's output.
pub(super) const IMAGE_FACTS_MAX_BYTES: usize = 16 * 1024;

/// Fixed template containing only image identity and size.
pub fn image_facts_template() -> String {
    r#"{"Id":{{json .Id}},"Size":{{json .Size}}}"#.to_owned()
}

/// Parses bounded output of [`image_facts_template`] without echoing it.
pub fn parse_docker_image_facts(bytes: &[u8]) -> Result<DockerImageFacts, EvalExecutionError> {
    const REFUSED: &str = "Docker image facts inspection";
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Inspected {
        #[serde(rename = "Id")]
        id: String,
        #[serde(rename = "Size")]
        size: u64,
    }
    if bytes.len() > IMAGE_FACTS_MAX_BYTES {
        return Err(EvalExecutionError::UnsupportedEnforcement(REFUSED));
    }
    let inspected: Inspected = serde_json::from_slice(bytes)
        .map_err(|_| EvalExecutionError::UnsupportedEnforcement(REFUSED))?;
    if !valid_local_image_id(&inspected.id) {
        return Err(EvalExecutionError::UnsupportedEnforcement(REFUSED));
    }
    Ok(DockerImageFacts::new(inspected.id, inspected.size))
}

fn valid_local_image_id(value: &str) -> bool {
    crate::model::wire::image::is_sha256_digest(value)
}

/// Parses the bounded fixed-template Docker server platform without echoing provider output.
pub fn parse_docker_build_platform(bytes: &[u8]) -> Result<(String, String), EvalExecutionError> {
    const REFUSED: &str = "Docker build platform inspection";
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Platform {
        #[serde(rename = "Os")]
        os: String,
        #[serde(rename = "Arch")]
        architecture: String,
    }
    if bytes.len() > 128 {
        return Err(EvalExecutionError::UnsupportedEnforcement(REFUSED));
    }
    let platform: Platform = serde_json::from_slice(bytes)
        .map_err(|_| EvalExecutionError::UnsupportedEnforcement(REFUSED))?;
    if platform.os != "linux" || !matches!(platform.architecture.as_str(), "amd64" | "arm64") {
        return Err(EvalExecutionError::UnsupportedEnforcement(REFUSED));
    }
    Ok((platform.os, platform.architecture))
}

/// Parses bounded output of the provider's fixed `docker image inspect`
/// template: `Id`, `Os`, `Architecture`, and a missing-key-safe `Variant`.
/// Unknown fields, oversized output, and malformed identity data fail without
/// echoing bytes.
pub fn parse_docker_local_image_inspect(
    bytes: &[u8],
) -> Result<DockerLocalImageIdentity, EvalExecutionError> {
    const REFUSED: &str = "Docker image identity inspection";
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct InspectedImage {
        #[serde(rename = "Id")]
        id: String,
        #[serde(rename = "Os")]
        os: String,
        #[serde(rename = "Architecture")]
        architecture: String,
        #[serde(rename = "Variant")]
        variant: Option<String>,
    }
    if bytes.len() > 256 {
        return Err(EvalExecutionError::UnsupportedEnforcement(REFUSED));
    }
    let inspected: InspectedImage = serde_json::from_slice(bytes)
        .map_err(|_| EvalExecutionError::UnsupportedEnforcement(REFUSED))?;
    if !valid_local_image_id(&inspected.id)
        || inspected.os.is_empty()
        || inspected.os.len() > 32
        || !inspected
            .os
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit())
        || inspected.architecture.is_empty()
        || inspected.architecture.len() > 32
        || !inspected
            .architecture
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_')
    {
        return Err(EvalExecutionError::UnsupportedEnforcement(REFUSED));
    }
    let variant = inspected.variant.filter(|value| !value.is_empty());
    if variant.as_deref().is_some_and(|value| {
        value.len() > 32
            || !value
                .bytes()
                .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_')
    }) {
        return Err(EvalExecutionError::UnsupportedEnforcement(REFUSED));
    }
    Ok(
        DockerLocalImageIdentity::new(inspected.id, inspected.os, inspected.architecture)
            .with_variant(variant),
    )
}

/// Parses bounded JSON-string output of `docker container inspect --format '{{json .Image}}'`.
pub fn parse_docker_started_image(bytes: &[u8]) -> Result<String, EvalExecutionError> {
    const REFUSED: &str = "started Docker container image inspection";
    if bytes.len() > 96 {
        return Err(EvalExecutionError::UnsupportedEnforcement(REFUSED));
    }
    let image: String = serde_json::from_slice(bytes)
        .map_err(|_| EvalExecutionError::UnsupportedEnforcement(REFUSED))?;
    if !valid_local_image_id(&image) {
        return Err(EvalExecutionError::UnsupportedEnforcement(REFUSED));
    }
    Ok(image)
}

/// Inspected local image provenance, never an OCI manifest or native-execution attestation.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct DockerImageEvidence {
    pub(super) source_digest: ArtifactDigest,
    pub(super) image_id: String,
    pub(super) os: String,
    pub(super) architecture: String,
    pub(super) platform_admission: &'static str,
}

/// Evidence for a local ID binding, explicitly not an attestation of native execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DockerUnverifiedNativeBinding {
    pub(super) source_digest: ArtifactDigest,
    tag: String,
    pub(super) identity: DockerLocalImageIdentity,
}

/// Keeps a bounded call failure's own label at an image-binding seam: a
/// labelled refusal from the bounded call, the parse stage, or a fail-closed
/// provider default must not read as the boundary's identity refusal. Every
/// `UnsupportedEnforcement` a provider returns carries a redacted
/// compile-time static label — the bounded call's per-class labels, the
/// parse stage's base label, or a fail-closed trait default; anything else
/// keeps the unqualified refusal.
fn keep_inspection_failure_label(
    error: EvalExecutionError,
    refused: &'static str,
) -> EvalExecutionError {
    match error {
        EvalExecutionError::UnsupportedEnforcement(label) => {
            EvalExecutionError::UnsupportedEnforcement(label)
        }
        _ => EvalExecutionError::UnsupportedEnforcement(refused),
    }
}

impl DockerUnverifiedNativeBinding {
    /// Freeze inspected prebuilt-image facts without claiming a build-produced ID.
    pub fn prebuilt(
        reference: &str,
        source_digest: &ArtifactDigest,
        identity: DockerLocalImageIdentity,
    ) -> Result<Self, EvalExecutionError> {
        if reference.is_empty()
            || reference.starts_with('-')
            || reference.len() > 4096
            || reference
                .chars()
                .any(|ch| ch.is_control() || ch.is_whitespace())
            || !valid_local_image_id(&identity.image_id)
            || identity.os != "linux"
            || identity.architecture.is_empty()
            || identity.architecture.len() > 32
            || !identity
                .architecture
                .bytes()
                .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_')
        {
            return Err(EvalExecutionError::UnsupportedEnforcement(
                "prebuilt Docker image identity binding",
            ));
        }
        Ok(Self {
            source_digest: source_digest.clone(),
            tag: reference.to_owned(),
            identity,
        })
    }

    /// Returns the source digest that selected this build.
    pub fn source_digest(&self) -> &ArtifactDigest {
        &self.source_digest
    }
    /// Returns the inspected local image ID and platform.
    pub fn identity(&self) -> &DockerLocalImageIdentity {
        &self.identity
    }
    /// This evidence never asserts native execution or curated manifest admission.
    pub fn platform_admission(&self) -> &'static str {
        "unverified_native"
    }

    /// Projects only observed local facts into immutable trial output.
    pub fn evidence(&self) -> DockerImageEvidence {
        DockerImageEvidence {
            source_digest: self.source_digest.clone(),
            image_id: self.identity.image_id.clone(),
            os: self.identity.os.clone(),
            architecture: self.identity.architecture.clone(),
            platform_admission: self.platform_admission(),
        }
    }

    /// Checks the tag before one caller-owned create and returns the frozen image ID.
    ///
    /// Pass the returned ID to the existing container-create path; this method never
    /// creates a container or changes the caller's deadline/timeout compensation.
    /// Call again when creating the separate verifier after task collection.
    pub fn image_id_for_create(
        &self,
        provider: &dyn DockerRuntime,
        inspection_deadline: Duration,
    ) -> Result<&str, EvalExecutionError> {
        const REFUSED: &str = "Docker image identity binding";
        if inspection_deadline.is_zero() {
            // An already-exhausted caller budget is the bounded inspection's
            // timeout class, never the boundary's identity refusal: this is
            // the same label the real provider returns for a zero deadline
            // (pinned against DockerCliRuntime in bounded_labels.rs).
            return Err(EvalExecutionError::UnsupportedEnforcement(
                "Docker image identity inspection timed out",
            ));
        }
        let current = provider
            .inspect_local_image(&self.tag, inspection_deadline)
            .map_err(|error| keep_inspection_failure_label(error, REFUSED))?;
        if current != self.identity {
            return Err(EvalExecutionError::UnsupportedEnforcement(REFUSED));
        }
        Ok(&self.identity.image_id)
    }

    /// Confirms the caller-started container's actual `.Image` before any role work.
    /// The caller remains responsible for start deadlines and container teardown.
    pub fn verify_started(
        &self,
        provider: &dyn DockerRuntime,
        container: &str,
        inspection_deadline: Duration,
    ) -> Result<(), EvalExecutionError> {
        const REFUSED: &str = "Docker image identity binding";
        if container.is_empty() {
            return Err(EvalExecutionError::UnsupportedEnforcement(REFUSED));
        }
        if inspection_deadline.is_zero() {
            // Same exhausted-budget class as above: the bounded started-image
            // inspection's own timeout label, pinned in bounded_labels.rs.
            return Err(EvalExecutionError::UnsupportedEnforcement(
                "started Docker container image inspection timed out",
            ));
        }
        let actual = provider
            .inspect_started_image(container, inspection_deadline)
            .map_err(|error| keep_inspection_failure_label(error, REFUSED))?;
        if actual != self.identity.image_id {
            return Err(EvalExecutionError::UnsupportedEnforcement(REFUSED));
        }
        Ok(())
    }
}

/// Builds for an explicit platform and freezes the local image identity.
///
/// The caller retains ownership of trial-labelled tag cleanup, including on failure.
/// No image ID or external tag is ever removed by this helper. The returned binding
/// is used independently for the task and later verifier, never both at once.
pub fn freeze_docker_image_identity(
    provider: &dyn DockerRuntime,
    build: &DockerBuildRequest,
    tag: &str,
    source_digest: &ArtifactDigest,
    os: &str,
    architecture: &str,
) -> Result<DockerUnverifiedNativeBinding, EvalExecutionError> {
    const REFUSED: &str = "Docker image identity binding";
    if tag.is_empty()
        || os.is_empty()
        || architecture.is_empty()
        || !os
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit())
        || !architecture
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_')
        || build.public_arguments().first().map(String::as_str) != Some("build")
        || !build
            .public_arguments()
            .windows(2)
            .any(|args| args[0] == "--tag" && args[1] == tag)
        || build
            .public_arguments()
            .iter()
            .filter(|arg| arg.as_str() == "--tag")
            .count()
            != 1
        || build
            .public_arguments()
            .iter()
            .any(|arg| arg == "--platform" || arg.starts_with("--platform="))
        || build.deadline().is_some_and(|deadline| deadline.is_zero())
    {
        return Err(EvalExecutionError::UnsupportedEnforcement(REFUSED));
    }
    let mut explicit_build = build.clone();
    explicit_build.public_arguments.splice(
        1..1,
        ["--platform".to_owned(), format!("{os}/{architecture}")],
    );
    let built_image_id = provider.build_image_id(&explicit_build).map_err(|error| {
        // A failed build command keeps the ProcessFailure class — and its
        // bounded provider diagnostic — so it classifies downstream as
        // EnvironmentBuildFailed with the evidence still attached: the
        // classifier at the provider seam bounds and redacts the diagnostic
        // into a task-private artifact channel and keeps every public surface
        // content-free. A labelled bounded build-call refusal (the parse
        // stage's base label or a fail-closed trait default) keeps its own
        // class; anything else keeps the unqualified refusal.
        match error {
            process_failure @ EvalExecutionError::ProcessFailure(_) => process_failure,
            rate_limit @ EvalExecutionError::RegistryRateLimited { .. } => rate_limit,
            other => keep_inspection_failure_label(other, REFUSED),
        }
    })?;
    if !valid_local_image_id(&built_image_id) {
        return Err(EvalExecutionError::UnsupportedEnforcement(REFUSED));
    }
    let deadline = build.deadline().unwrap_or(Duration::from_secs(30));
    let identity = provider
        .inspect_local_image(tag, deadline)
        .map_err(|error| keep_inspection_failure_label(error, REFUSED))?;
    bind_built_docker_image(
        tag,
        source_digest,
        &built_image_id,
        identity,
        os,
        architecture,
    )
}

/// Binds the emitted build ID to read-only local facts from the same daemon.
/// The provider owns child reap, inspection authority, and tag cleanup.
pub fn bind_built_docker_image(
    tag: &str,
    source_digest: &ArtifactDigest,
    built_image_id: &str,
    identity: DockerLocalImageIdentity,
    os: &str,
    architecture: &str,
) -> Result<DockerUnverifiedNativeBinding, EvalExecutionError> {
    const REFUSED: &str = "Docker image identity binding";
    if tag.is_empty()
        || !valid_local_image_id(built_image_id)
        || !valid_local_image_id(&identity.image_id)
        || identity.image_id != built_image_id
        || identity.os != os
        || identity.architecture != architecture
    {
        return Err(EvalExecutionError::UnsupportedEnforcement(REFUSED));
    }
    Ok(DockerUnverifiedNativeBinding {
        source_digest: source_digest.clone(),
        tag: tag.to_owned(),
        identity,
    })
}

#[cfg(test)]
mod local_image_inspect_tests {
    use super::*;

    /// The exact shape every production `docker image inspect --format` template
    /// emits. Docker renders an absent variant as the empty string, not null,
    /// so the parser must treat `""` as no variant rather than as one.
    fn inspected(variant: &str) -> Vec<u8> {
        format!(
            r#"{{"Id":"sha256:{}","Os":"linux","Architecture":"arm64","Variant":"{variant}"}}"#,
            "a".repeat(64)
        )
        .into_bytes()
    }

    #[test]
    fn a_declared_variant_is_reported() {
        let identity = parse_docker_local_image_inspect(&inspected("v8")).expect("parsed");
        assert_eq!(identity.variant(), Some("v8"));
    }

    #[test]
    fn an_empty_variant_is_absent_not_empty() {
        // Docker emits `"Variant":""` for an image whose config declares none.
        let identity = parse_docker_local_image_inspect(&inspected("")).expect("parsed");
        assert_eq!(identity.variant(), None);
    }

    #[test]
    fn an_unbuildable_variant_is_refused() {
        assert!(parse_docker_local_image_inspect(&inspected("V8")).is_err());
        assert!(parse_docker_local_image_inspect(&inspected("not-a-variant")).is_err());
    }
}
