// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Immutable, host-independent execution plans for standard Harbor tasks,
//! including the container network policy vocabulary.
//!

use std::{
    collections::{BTreeMap, BTreeSet},
    net::{IpAddr, Ipv4Addr, Ipv6Addr},
    path::{Component, Path, PathBuf},
    time::Duration,
};

use crate::model::core::identity::append_identity_field;
use aiperf_core::digest::artifact_digest::ArtifactDigest;

use crate::model::wire::execution_error::EvalExecutionError;
use crate::model::wire::image::ImageSourceKind;
use crate::model::wire::package::NativeGraphPackagePlan;
use crate::model::wire::verifier::{RewardDocument, VerifierMode};

/// A network policy whose allowlist entries are normalized at import time.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NetworkPolicy(NetworkPolicyKind);

#[derive(Clone, Debug, PartialEq, Eq)]
enum NetworkPolicyKind {
    Public,
    NoNetwork,
    Allowlist(Vec<String>),
}

impl NetworkPolicy {
    /// Returns the provider-defined public benchmark network policy.
    pub const fn public() -> Self {
        Self(NetworkPolicyKind::Public)
    }

    /// Returns the no-outbound-network policy.
    pub const fn no_network() -> Self {
        Self(NetworkPolicyKind::NoNetwork)
    }

    /// Normalizes an allowlist without consulting DNS or the host environment.
    pub fn allowlist<I, S>(entries: I) -> Result<Self, String>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut normalized = BTreeSet::new();
        for entry in entries {
            let entry = normalize_allowlist_entry(entry.as_ref())?;
            if !normalized.insert(entry.clone()) {
                return Err(format!(
                    "allowed_hosts contains a duplicate entry {entry:?}"
                ));
            }
        }
        if normalized.is_empty() {
            return Err("allowed_hosts must not be empty for an allowlist network".to_owned());
        }
        Ok(Self(NetworkPolicyKind::Allowlist(
            normalized.into_iter().collect(),
        )))
    }

    /// Returns normalized allowlist entries, if this is an allowlist policy.
    pub fn allowed_hosts(&self) -> Option<&[String]> {
        match &self.0 {
            NetworkPolicyKind::Allowlist(hosts) => Some(hosts),
            NetworkPolicyKind::Public | NetworkPolicyKind::NoNetwork => None,
        }
    }

    /// Reports whether this policy isolates the environment from all networks.
    pub const fn is_no_network(&self) -> bool {
        matches!(self.0, NetworkPolicyKind::NoNetwork)
    }

    /// Reports whether this policy uses the provider's public network lease.
    pub const fn is_public(&self) -> bool {
        matches!(self.0, NetworkPolicyKind::Public)
    }

    fn required_capability(&self) -> &'static str {
        match self.0 {
            NetworkPolicyKind::Public => "public_network",
            NetworkPolicyKind::NoNetwork => "no_network",
            NetworkPolicyKind::Allowlist(_) => "allowlist_egress",
        }
    }
}

fn normalize_allowlist_entry(entry: &str) -> Result<String, String> {
    if entry.is_empty() || entry.trim() != entry {
        return Err(format!("allowed_hosts entry is invalid: {entry:?}"));
    }
    if entry.contains('/') {
        return normalize_cidr(entry);
    }
    if let Ok(address) = entry.parse::<IpAddr>() {
        return Ok(address.to_string());
    }
    let (wildcard, hostname) = entry
        .strip_prefix("*.")
        .map_or((false, entry), |hostname| (true, hostname));
    if !is_dns_name(hostname) {
        return Err(format!("allowed_hosts entry is invalid: {entry:?}"));
    }
    Ok(format!("{}{hostname}", if wildcard { "*." } else { "" }).to_ascii_lowercase())
}

fn is_dns_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 253
        && name.split('.').all(|label| {
            !label.is_empty()
                && label.len() <= 63
                && !label.starts_with('-')
                && !label.ends_with('-')
                && label
                    .bytes()
                    .all(|byte| matches!(byte, b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-'))
        })
}

fn normalize_cidr(entry: &str) -> Result<String, String> {
    let Some((address, prefix)) = entry.split_once('/') else {
        return Err(format!("allowed_hosts CIDR is invalid: {entry:?}"));
    };
    if prefix.contains('/') {
        return Err(format!("allowed_hosts CIDR is invalid: {entry:?}"));
    }
    let prefix = prefix
        .parse::<u8>()
        .map_err(|_| format!("allowed_hosts CIDR is invalid: {entry:?}"))?;
    match address.parse::<IpAddr>() {
        Ok(IpAddr::V4(address)) if prefix <= 32 => {
            let bits = u32::from(address);
            let mask = if prefix == 0 {
                0
            } else {
                u32::MAX << (32 - prefix)
            };
            Ok(format!("{}/{}", Ipv4Addr::from(bits & mask), prefix))
        }
        Ok(IpAddr::V6(address)) if prefix <= 128 => {
            let bits = u128::from(address);
            let mask = if prefix == 0 {
                0
            } else {
                u128::MAX << (128 - prefix)
            };
            Ok(format!("{}/{}", Ipv6Addr::from(bits & mask), prefix))
        }
        _ => Err(format!("allowed_hosts CIDR is invalid: {entry:?}")),
    }
}

/// A normalized environment variable binding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EnvBinding(EnvBindingValue);

#[derive(Clone, Debug, PartialEq, Eq)]
enum EnvBindingValue {
    Literal(String),
    SecretReference {
        name: String,
        default: Option<String>,
    },
}

impl EnvBinding {
    /// Parses Harbor's whole-value `${NAME}` and `${NAME:-default}` templates.
    /// Nonmatching strings, including embedded templates, remain literal.
    pub fn parse(value: &str) -> Result<Self, String> {
        let literal = || Self(EnvBindingValue::Literal(value.to_owned()));
        let Some(template) = value
            .strip_prefix("${")
            .and_then(|remainder| remainder.strip_suffix('}'))
        else {
            return Ok(literal());
        };
        let (name, default) = template
            .split_once(":-")
            .map_or((template, None), |(name, value)| (name, Some(value)));
        // Mirrors Harbor's fullmatch r"\$\{([^}:]+)(?::-(.*))?\}":
        // the reference name is not restricted to a shell identifier.
        if name.is_empty()
            || name.contains(['}', ':'])
            || default.is_some_and(|value| value.contains('\n'))
        {
            return Ok(literal());
        }
        Ok(Self(EnvBindingValue::SecretReference {
            name: name.to_owned(),
            default: default.map(str::to_owned),
        }))
    }

    /// Resolves only explicitly referenced names; set-empty does not select a default.
    /// Resolved values must remain on the private task environment boundary.
    pub fn resolve_with(
        &self,
        mut lookup: impl FnMut(&str) -> Option<String>,
    ) -> Result<String, String> {
        match &self.0 {
            EnvBindingValue::Literal(value) => Ok(value.clone()),
            EnvBindingValue::SecretReference { name, default } => lookup(name)
                .or_else(|| default.clone())
                .ok_or_else(|| format!("environment variable {name:?} is not available")),
        }
    }

    /// Whether this binding's resolved value needs persistence-only protection.
    /// A value actually read from the host/private environment remains private.
    /// Authored fallbacks follow literal sensitivity, not a presumed host read;
    /// public flags are not credentials merely because their value is `1`.
    pub fn needs_persistence_redaction(&self, key: &str, is_host_resolved: bool) -> bool {
        if is_host_resolved {
            return true;
        }
        self.literal()
            .or_else(|| self.default_value())
            .is_some_and(|value| {
                let flag = value
                    .trim_matches(|c: char| c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}'))
                    .to_lowercase();
                !value.is_empty()
                    && Self::is_sensitive_key(key)
                    && !matches!(flag.as_str(), "true" | "1" | "yes" | "false" | "0" | "no")
            })
    }

    /// Harbor's Unicode-insensitive sensitive environment-name classifier.
    pub fn is_sensitive_key(key: &str) -> bool {
        let key: String = key
            .chars()
            .map(|c| match c {
                '\u{130}' | '\u{131}' => 'I',
                '\u{17f}' => 'S',
                '\u{212a}' => 'K',
                c => c.to_ascii_uppercase(),
            })
            .collect();
        ["KEY", "SECRET", "PASSWORD", "CREDENTIAL", "AUTH"]
            .iter()
            .any(|part| key.contains(part))
            || key
                .match_indices("TOKEN")
                .any(|(at, _)| !key[at + 5..].starts_with('S'))
    }

    /// The authored fallback, used only when the referenced name is absent.
    pub fn default_value(&self) -> Option<&str> {
        match &self.0 {
            EnvBindingValue::Literal(_) => None,
            EnvBindingValue::SecretReference { default, .. } => default.as_deref(),
        }
    }

    /// Returns the secret name when this binding is a host-secret reference.
    pub fn secret_reference(&self) -> Option<&str> {
        match &self.0 {
            EnvBindingValue::Literal(_) => None,
            EnvBindingValue::SecretReference { name, .. } => Some(name),
        }
    }

    /// Returns the literal value when this binding is not secret-backed.
    pub fn literal(&self) -> Option<&str> {
        match &self.0 {
            EnvBindingValue::Literal(value) => Some(value),
            EnvBindingValue::SecretReference { .. } => None,
        }
    }
}

#[cfg(test)]
mod env_binding_tests {
    use super::EnvBinding;

    #[test]
    fn persistence_provenance_distinguishes_public_literals_and_private_bindings() {
        for (key, value, from_host, private) in [
            ("MODE", "safe", false, false),
            ("COUNT", "1", false, false),
            ("MAX_TOKENS", "1024", false, false),
            ("AUTH_FLAG", " true ", false, false),
            ("TOKEN", "task-canary", false, true),
            ("MODE", "${PRIVATE}", true, true),
            ("COUNT", "${PRIVATE:-1}", true, true),
            ("COUNT", "${PRIVATE:-1}", false, false),
            ("TOKEN", "${PRIVATE:-fallback-secret}", false, true),
            ("KEY", "private-value", false, true),
        ] {
            assert_eq!(
                EnvBinding::parse(value)
                    .unwrap()
                    .needs_persistence_redaction(key, from_host),
                private,
                "{key}"
            );
        }
    }

    #[test]
    fn harbor_whole_value_templates_preserve_literals_and_defaults() {
        for literal in [
            "plain",
            "prefix-${MODE}",
            "${}",
            "${MODE:other}",
            "${MODE:-a\nb}",
        ] {
            let binding = EnvBinding::parse(literal).unwrap();
            assert_eq!(binding.literal(), Some(literal));
            assert_eq!(
                binding.resolve_with(|_| panic!("literal lookup")).unwrap(),
                literal
            );
        }
        for (template, name, default) in [
            ("${MODE}", "MODE", None),
            ("${MODE:-safe}", "MODE", Some("safe")),
            ("${MODE:-}", "MODE", Some("")),
            ("${MODE:-${OTHER}}", "MODE", Some("${OTHER}")),
            ("${non-shell-name}", "non-shell-name", None),
        ] {
            let binding = EnvBinding::parse(template).unwrap();
            assert_eq!(binding.secret_reference(), Some(name));
            assert_eq!(binding.default_value(), default);
            assert_eq!(binding.literal(), None);
            assert_eq!(
                binding
                    .resolve_with(|requested| {
                        assert_eq!(requested, name);
                        Some("".to_owned())
                    })
                    .unwrap(),
                ""
            );
            match default {
                Some(default) => assert_eq!(binding.resolve_with(|_| None).unwrap(), default),
                None => assert!(binding.resolve_with(|_| None).is_err()),
            }
        }
    }

    #[test]
    fn a_template_resolves_once_and_does_not_expand_the_result() {
        let binding = EnvBinding::parse("${MODE:-safe}").unwrap();
        let mut calls = 0;
        let value = binding
            .resolve_with(|name| {
                calls += 1;
                assert_eq!(name, "MODE");
                Some("${OTHER}".to_owned())
            })
            .unwrap();
        assert_eq!(calls, 1);
        assert_eq!(value, "${OTHER}");
    }
}

/// The immutable image input for a standard task environment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageSource {
    kind: ImageSourceKind,
    digest: ArtifactDigest,
    reference: Option<String>,
    context_path: Option<String>,
    bundled_tests: bool,
}

/// One normalized service name in a generated-main Compose project.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ComposeServiceName(String);

impl ComposeServiceName {
    /// Parses one normalized Compose service name (`[a-z0-9][a-z0-9_.-]{0,62}`).
    pub fn parse(value: &str) -> Result<Self, String> {
        let trimmed = value.trim();
        if trimmed != value {
            return Err(format!(
                "Compose service name must not contain surrounding whitespace: {value:?}"
            ));
        }
        let value = trimmed;
        let mut bytes = value.bytes();
        if value.len() > 63
            || !matches!(bytes.next(), Some(b'a'..=b'z' | b'0'..=b'9'))
            || !bytes.all(|byte| matches!(byte, b'a'..=b'z' | b'0'..=b'9' | b'_' | b'.' | b'-'))
        {
            return Err(format!(
                "Compose service name must match [a-z0-9][a-z0-9_.-]{{0,62}}: {value:?}"
            ));
        }
        Ok(Self(value.to_owned()))
    }

    /// The generated main service name.
    pub fn main() -> Self {
        Self("main".to_owned())
    }

    /// Returns the normalized service name.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Immutable authored-sidecar metadata for one generated-main Compose project.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComposeProjectPlan {
    /// The definition path.
    pub definition_path: String,
    /// The services.
    pub services: BTreeSet<ComposeServiceName>,
    /// The build timeout.
    pub build_timeout: Duration,
    /// Optional native up/readiness cap within the whole-start build budget.
    pub startup_timeout: Option<Duration>,
}

impl ComposeProjectPlan {
    /// Include authored service names without reconstructing or subsetting the document.
    /// Generated main remains present for empty or volumes-only overlays.
    pub fn include_overlay_services(&mut self, bytes: &[u8]) -> Result<(), String> {
        let document: serde_yaml::Value =
            serde_yaml::from_slice(bytes).map_err(|_| "invalid Compose YAML".to_owned())?;
        if document.is_null() {
            return Ok(());
        }
        let mapping = document
            .as_mapping()
            .ok_or_else(|| "Compose document must be a mapping".to_owned())?;
        let Some(services) = mapping.get(serde_yaml::Value::String("services".into())) else {
            return Ok(());
        };
        if services.is_null() {
            return Ok(());
        }
        for (name, configuration) in services
            .as_mapping()
            .ok_or_else(|| "Compose services must be a mapping".to_owned())?
        {
            let name = name
                .as_str()
                .ok_or_else(|| "Compose service names must be strings".to_owned())?;
            if !configuration.is_mapping() && !configuration.is_null() {
                return Err("Compose service configuration must be a mapping".into());
            }
            self.services.insert(ComposeServiceName::parse(name)?);
        }
        Ok(())
    }

    /// Returns the exact owned Compose overlay path.
    pub fn definition_path(&self) -> &str {
        &self.definition_path
    }

    /// Returns the sorted normalized service set, including generated `main`.
    pub fn services(&self) -> &BTreeSet<ComposeServiceName> {
        &self.services
    }

    /// Returns the whole-start budget shared by build, up and readiness.
    pub const fn build_timeout(&self) -> Duration {
        self.build_timeout
    }

    /// Returns the explicit native up/readiness cap; absence adds no limit.
    pub const fn startup_timeout(&self) -> Option<Duration> {
        self.startup_timeout
    }
}

impl ImageSource {
    /// A task-local Dockerfile build input whose context digest pins the build tree.
    pub fn task_dockerfile(build_context_digest: ArtifactDigest) -> Self {
        Self {
            kind: ImageSourceKind::TaskDockerfile,
            digest: build_context_digest,
            reference: None,
            context_path: Some("environment".to_owned()),
            bundled_tests: false,
        }
    }

    /// A Dockerfile context retained at an actual package-relative path.
    pub fn task_dockerfile_at(digest: ArtifactDigest, context_path: String) -> Self {
        Self {
            context_path: Some(context_path),
            ..Self::task_dockerfile(digest)
        }
    }

    /// An authored selector is source identity, not an attestation of image contents.
    pub fn prebuilt(reference: String) -> Result<Self, String> {
        if reference.is_empty()
            || reference.starts_with('-')
            || reference.len() > 4096
            || reference
                .chars()
                .any(|ch| ch.is_control() || ch.is_whitespace())
        {
            return Err("invalid prebuilt Docker image selector".to_owned());
        }
        let mut material = b"aiperf-prebuilt-image-source-v1".to_vec();
        append_identity_field(&mut material, "reference", reference.as_bytes());
        Ok(Self {
            kind: ImageSourceKind::Prebuilt,
            digest: ArtifactDigest::from_bytes(&material),
            reference: Some(reference),
            context_path: None,
            bundled_tests: false,
        })
    }

    /// Select a verifier image that already owns its test script.
    pub fn with_bundled_tests(mut self) -> Self {
        self.bundled_tests = true;
        self
    }

    /// Whether `/tests/test.sh` belongs to the image rather than host staging.
    pub const fn bundles_tests(&self) -> bool {
        self.bundled_tests
    }

    /// Authored prebuilt selector, never a resolved immutable local image ID.
    pub fn reference(&self) -> Option<&str> {
        self.reference.as_deref()
    }

    /// Real package-relative build context, absent for image-only sources.
    pub fn context_path(&self) -> Option<&str> {
        self.context_path.as_deref()
    }

    /// A JSON task package's artifact image input, selected by content digest.
    pub fn legacy_artifact(digest: ArtifactDigest) -> Self {
        Self {
            kind: ImageSourceKind::LegacyArtifact,
            digest,
            reference: None,
            context_path: None,
            bundled_tests: false,
        }
    }

    /// Returns the source provenance without exposing construction internals.
    pub const fn kind(&self) -> ImageSourceKind {
        self.kind
    }

    /// Returns the immutable source digest.
    pub fn digest(&self) -> &ArtifactDigest {
        &self.digest
    }

    /// Returns the standard task's selected build-context identity.
    ///
    /// The digest binds every selected entry, including empty directories and file modes.
    pub fn dockerfile_digest(&self) -> Option<&ArtifactDigest> {
        (self.kind == ImageSourceKind::TaskDockerfile).then_some(&self.digest)
    }
}

/// CPU and memory limits, each independently optional (Harbor's
/// task config defines them independently).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContainerResources {
    /// The cpus.
    pub cpus: Option<aiperf_core::host_probe::cpu::CpuLimit>,
    /// The memory mb.
    pub memory_mb: Option<u64>,
}

impl ContainerResources {
    /// Returns the CPU limit, preserving fractional quantities when authored.
    pub const fn cpus(&self) -> Option<aiperf_core::host_probe::cpu::CpuLimit> {
        self.cpus
    }

    /// Returns the memory limit in MiB, when authored.
    pub const fn memory_mb(&self) -> Option<u64> {
        self.memory_mb
    }
}

/// Readiness behavior for an environment before its agent phase begins.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HealthcheckPlan {
    /// The readiness command argv.
    pub command: Vec<String>,
    /// The initial grace period.
    pub start_period: Option<Duration>,
    /// The initial poll interval.
    pub start_interval: Option<Duration>,
    /// The steady-state poll interval.
    pub interval: Option<Duration>,
    /// The per-probe timeout.
    pub timeout: Option<Duration>,
    /// The tolerated consecutive failure count.
    pub retries: Option<u32>,
}

impl HealthcheckPlan {
    /// Returns the readiness command argv.
    pub fn command(&self) -> &[String] {
        &self.command
    }

    /// Returns the initial grace period.
    pub const fn start_period(&self) -> Option<Duration> {
        self.start_period
    }

    /// Returns the initial poll interval.
    pub const fn start_interval(&self) -> Option<Duration> {
        self.start_interval
    }

    /// Returns the steady-state poll interval.
    pub const fn interval(&self) -> Option<Duration> {
        self.interval
    }

    /// Returns the per-trial readiness deadline.
    pub const fn timeout(&self) -> Option<Duration> {
        self.timeout
    }

    /// Returns allowed consecutive failures after the grace period.
    pub const fn retries(&self) -> Option<u32> {
        self.retries
    }
}

/// One immutable environment baseline.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EnvironmentPlan {
    /// The image source.
    pub image_source: ImageSource,
    /// The resources.
    pub resources: Option<ContainerResources>,
    /// Authored GPU/TPU requirements, lowered by the selected backend.
    pub accelerators: aiperf_core::model::agent::accelerator::AcceleratorRequest,
    /// Authored root-environment MCP server registrations
    /// (`environment.mcp_servers`), validated at import. Harbor reads only the
    /// root environment's list for the agent (harbor-upstream `c3cc0d2`);
    /// nested declarations are validated and otherwise unused, as upstream
    /// ignores them.
    pub mcp_servers: Vec<crate::model::wire::mcp::McpServerSpec>,
    /// Authored in-environment skills directory (`environment.skills_dir`),
    /// root environment only (harbor-upstream `c3cc0d2`).
    pub skills_dir: Option<String>,
    /// The workdir.
    pub workdir: Option<String>,
    /// The user.
    pub user: Option<String>,
    /// The env.
    pub env: BTreeMap<String, EnvBinding>,
    /// The network.
    pub network: NetworkPolicy,
    /// The healthcheck.
    pub healthcheck: Option<HealthcheckPlan>,
}

impl EnvironmentPlan {
    /// Returns the image input used to create this environment.
    pub fn image_source(&self) -> &ImageSource {
        &self.image_source
    }

    /// Returns authored resource limits.
    pub const fn resources(&self) -> Option<ContainerResources> {
        self.resources
    }

    /// Returns the authored MCP server registrations, in authored order.
    pub fn mcp_servers(&self) -> &[crate::model::wire::mcp::McpServerSpec] {
        &self.mcp_servers
    }

    /// Returns the authored in-environment skills directory, if any.
    pub fn skills_dir(&self) -> Option<&str> {
        self.skills_dir.as_deref()
    }

    /// Returns the authored absolute workdir, if any.
    pub fn workdir(&self) -> Option<&str> {
        self.workdir.as_deref()
    }

    /// Returns the authored effective user, if any.
    pub fn user(&self) -> Option<&str> {
        self.user.as_deref()
    }

    /// Returns baseline environment bindings ordered by variable name.
    pub fn env(&self) -> &BTreeMap<String, EnvBinding> {
        &self.env
    }

    /// Returns the baseline network policy.
    pub fn network(&self) -> &NetworkPolicy {
        &self.network
    }

    /// Returns optional readiness behavior.
    pub fn healthcheck(&self) -> Option<&HealthcheckPlan> {
        self.healthcheck.as_ref()
    }
}

/// Phase-specific execution settings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhasePlan {
    /// The user.
    pub user: Option<String>,
    /// The env.
    pub env: BTreeMap<String, EnvBinding>,
    /// The network.
    pub network: NetworkPolicy,
    /// The timeout.
    pub timeout: Option<Duration>,
}

impl PhasePlan {
    /// Returns the phase-specific user override, if any.
    pub fn user(&self) -> Option<&str> {
        self.user.as_deref()
    }

    /// Returns phase bindings that override baseline bindings by name.
    pub fn env(&self) -> &BTreeMap<String, EnvBinding> {
        &self.env
    }

    /// Returns the fully resolved phase network policy.
    pub fn network(&self) -> &NetworkPolicy {
        &self.network
    }

    /// Returns the optional phase deadline.
    pub const fn timeout(&self) -> Option<Duration> {
        self.timeout
    }
}

/// An independently selected verifier image context, never an agent input.
///
/// The environment's prebuilt reference selects an image when present; otherwise
/// this retained directory supplies its Dockerfile or Compose build definition.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifierEnvironmentDefinition {
    source_root: String,
    source_digest: ArtifactDigest,
    compose: Option<ComposeProjectPlan>,
}

impl VerifierEnvironmentDefinition {
    /// A verifier environment rooted at the given source root.
    pub fn new(
        source_root: String,
        source_digest: ArtifactDigest,
        compose: Option<ComposeProjectPlan>,
    ) -> Self {
        Self {
            source_root,
            source_digest,
            compose,
        }
    }

    /// Original task-relative tests directory selected by image precedence.
    pub fn source_root(&self) -> &str {
        &self.source_root
    }

    /// Identity of the complete selected context, or its proven absence.
    pub fn source_digest(&self) -> &ArtifactDigest {
        &self.source_digest
    }

    /// Authored Compose definition from this private context, without agent overlays.
    pub fn compose(&self) -> Option<&ComposeProjectPlan> {
        self.compose.as_ref()
    }

    /// Independent tests-directory definitions supply their own bundled tests.
    pub const fn bundled_tests(&self) -> bool {
        true
    }
}

/// The verifier topology and its immutable environment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifierPlan {
    /// The phase.
    pub phase: PhasePlan,
    /// The mode.
    pub mode: VerifierMode,
    /// The environment.
    pub environment: EnvironmentPlan,
    /// Effective signed MiB request, independent of image-directory selection.
    /// Recorded as advisory storage, never a claim of enforced disk quota.
    pub storage_mb: Option<i64>,
    /// Independent private image context; absent for shared or resolved root fallback.
    pub definition: Option<VerifierEnvironmentDefinition>,
}

/// The reward aggregation rule for a benchmark with explicit steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MultiStepRewardStrategy {
    /// Average every completed step reward.
    Mean,
    /// Use the final completed step reward.
    Final,
}

/// An authored per-step reward gate (Harbor `[[steps]].min_reward`): when the
/// step's verified rewards miss a threshold, remaining steps are skipped
/// without failing the trial.
#[derive(Clone, Debug, PartialEq)]
pub enum StepMinReward {
    /// Gate the scalar `reward` key (Harbor's 1D convention for a float).
    Reward(f64),
    /// Gate each declared metric key.
    Metrics(BTreeMap<String, f64>),
}

impl StepMinReward {
    /// Creates a scalar `reward`-key gate; the threshold must be finite.
    pub fn reward(value: f64) -> Result<Self, EvalExecutionError> {
        if !value.is_finite() {
            return Err(EvalExecutionError::InvalidRecipe("step min_reward"));
        }
        Ok(Self::Reward(value))
    }

    /// Creates a per-key gate; names must be nonblank and values finite.
    /// An empty map preserves an explicit authored gate that never stops a program.
    pub fn metrics(thresholds: BTreeMap<String, f64>) -> Result<Self, EvalExecutionError> {
        if thresholds
            .iter()
            .any(|(name, value)| name.trim().is_empty() || !value.is_finite())
        {
            return Err(EvalExecutionError::InvalidRecipe("step min_reward"));
        }
        Ok(Self::Metrics(thresholds))
    }

    /// Harbor `MultiStepTrial._min_reward_failure`: a missing gate key or a
    /// missing verifier result reads as `-inf`. Returns the failure reason,
    /// or `None` when every threshold is met.
    pub fn failure(&self, rewards: Option<&BTreeMap<String, f64>>) -> Option<String> {
        let thresholds: BTreeMap<&str, f64> = match self {
            Self::Reward(value) => BTreeMap::from([("reward", *value)]),
            Self::Metrics(map) => map
                .iter()
                .map(|(name, value)| (name.as_str(), *value))
                .collect(),
        };
        for (key, threshold) in thresholds {
            let actual = rewards
                .and_then(|rewards| rewards.get(key))
                .copied()
                .unwrap_or(f64::NEG_INFINITY);
            if actual < threshold {
                return Some(format!("{key}={actual} below min_reward {threshold}"));
            }
        }
        None
    }
}

impl MultiStepRewardStrategy {
    /// Selects the program reward under the pinned Harbor semantics
    /// (c3cc0d2e): `Final` is the last step's reward,
    /// present or absent; `Mean` averages the union of metric keys over the
    /// graded steps only — a step without a verifier result is excluded from
    /// the denominator and a key absent from a graded step contributes 0.0 —
    /// restoring a key's bitwise identical value when every graded step
    /// agrees on it and the key is present in the first graded step. No
    /// graded step, an empty key union and an empty program yield no reward;
    /// a non-finite mean is refused.
    pub fn select(
        &self,
        steps: &[Option<&RewardDocument>],
    ) -> Result<Option<RewardDocument>, EvalExecutionError> {
        match self {
            Self::Final => Ok(steps.last().and_then(|last| *last).cloned()),
            Self::Mean => {
                let graded = steps.iter().flatten().copied().collect::<Vec<_>>();
                if graded.is_empty() {
                    return Ok(None);
                }
                let mean = mean_over(&graded)?;
                if mean.metrics.is_empty() {
                    return Ok(None);
                }
                Ok(Some(mean))
            }
        }
    }
}

fn mean_over(steps: &[&RewardDocument]) -> Result<RewardDocument, EvalExecutionError> {
    let mut metrics = BTreeMap::new();
    for (index, step) in steps.iter().enumerate() {
        let divisor = (index + 1) as f64;
        let retained_weight = index as f64 / divisor;
        for value in metrics.values_mut() {
            *value *= retained_weight;
        }
        for (name, value) in &step.metrics {
            *metrics.entry(name.clone()).or_insert(0.0) += value / divisor;
        }
    }
    for (name, mean) in &mut metrics {
        let Some(value) = steps[0].metrics.get(name) else {
            continue;
        };
        if steps.iter().all(|step| {
            step.metrics
                .get(name)
                .is_some_and(|candidate| candidate.to_bits() == value.to_bits())
        }) {
            *mean = *value;
        }
    }
    RewardDocument::new(metrics)
        .map_err(|_| EvalExecutionError::InvalidRecipe("aggregated benchmark reward"))
}

#[cfg(test)]
mod multi_step_reward_strategy_tests {
    use std::collections::BTreeMap;

    use super::MultiStepRewardStrategy;
    use crate::model::wire::execution_error::EvalExecutionError;
    use crate::model::wire::verifier::RewardDocument;

    fn reward(entries: impl IntoIterator<Item = (&'static str, f64)>) -> RewardDocument {
        RewardDocument::new(
            entries
                .into_iter()
                .map(|(name, value)| (name.to_owned(), value))
                .collect(),
        )
        .unwrap()
    }

    fn select_all_graded(
        strategy: MultiStepRewardStrategy,
        documents: &[RewardDocument],
    ) -> Result<Option<RewardDocument>, EvalExecutionError> {
        select_rewards(
            strategy,
            &documents.iter().cloned().map(Some).collect::<Vec<_>>(),
        )
    }

    #[test]
    fn select_mean_averages_the_union_of_step_reward_metrics() {
        let documents = [
            reward([("accuracy", 1.0), ("cost", 2.0)]),
            reward([("accuracy", 0.5), ("latency", 4.0)]),
        ];

        assert_eq!(
            select_all_graded(MultiStepRewardStrategy::Mean, &documents).unwrap(),
            Some(reward([
                ("accuracy", 0.75),
                ("cost", 1.0),
                ("latency", 2.0)
            ]))
        );
    }

    #[test]
    fn select_mean_computes_extreme_finite_metrics_without_overflow() {
        let documents = [reward([("score", f64::MAX)]), reward([("score", f64::MAX)])];

        assert_eq!(
            select_all_graded(MultiStepRewardStrategy::Mean, &documents).unwrap(),
            Some(reward([("score", f64::MAX)]))
        );
    }

    #[test]
    fn select_mean_preserves_three_equal_extreme_metrics_exactly() {
        let documents = [
            reward([("score", f64::MAX)]),
            reward([("score", f64::MAX)]),
            reward([("score", f64::MAX)]),
        ];

        assert_eq!(
            select_all_graded(MultiStepRewardStrategy::Mean, &documents).unwrap(),
            Some(reward([("score", f64::MAX)]))
        );
    }

    #[test]
    fn select_final_with_all_steps_graded_returns_the_last_document() {
        let documents = [
            reward([("accuracy", 1.0), ("cost", 2.0)]),
            reward([("latency", 4.0)]),
        ];

        assert_eq!(
            select_all_graded(MultiStepRewardStrategy::Final, &documents).unwrap(),
            Some(reward([("latency", 4.0)]))
        );
    }

    fn select_rewards(
        strategy: MultiStepRewardStrategy,
        documents: &[Option<RewardDocument>],
    ) -> Result<Option<RewardDocument>, EvalExecutionError> {
        strategy.select(&documents.iter().map(Option::as_ref).collect::<Vec<_>>())
    }

    #[test]
    fn select_final_returns_the_last_step_reward_present_or_absent() {
        let documents = [Some(reward([("accuracy", 1.0)])), None];
        assert_eq!(
            select_rewards(MultiStepRewardStrategy::Final, &documents).unwrap(),
            None
        );
        let documents = [None, Some(reward([("latency", 4.0)]))];
        assert_eq!(
            select_rewards(MultiStepRewardStrategy::Final, &documents).unwrap(),
            Some(reward([("latency", 4.0)]))
        );
        // A present empty result stays distinct from an absent one.
        let documents = [Some(RewardDocument::new(BTreeMap::new()).unwrap())];
        assert_eq!(
            select_rewards(MultiStepRewardStrategy::Final, &documents).unwrap(),
            Some(RewardDocument::new(BTreeMap::new()).unwrap())
        );
    }

    #[test]
    fn select_mean_counts_an_empty_verified_result_in_the_denominator() {
        // Pinned Harbor c3cc0d2e: a present verifier result
        // with no metrics counts in the denominator and contributes no keys.
        let documents = [
            Some(RewardDocument::new(BTreeMap::new()).unwrap()),
            Some(reward([("reward", 1.0)])),
        ];
        assert_eq!(
            select_rewards(MultiStepRewardStrategy::Mean, &documents).unwrap(),
            Some(reward([("reward", 0.5)]))
        );
        // ...while an absent result is excluded entirely.
        let documents = [Some(reward([("reward", 1.0)])), None];
        assert_eq!(
            select_rewards(MultiStepRewardStrategy::Mean, &documents).unwrap(),
            Some(reward([("reward", 1.0)]))
        );
    }

    #[test]
    fn select_mean_excludes_ungraded_steps_from_the_denominator() {
        // Pinned Harbor c3cc0d2e: steps without a verifier
        // result are excluded from the denominator.
        let documents = [
            Some(reward([("accuracy", 1.0)])),
            None,
            Some(reward([("accuracy", 3.0)])),
        ];
        assert_eq!(
            select_rewards(MultiStepRewardStrategy::Mean, &documents).unwrap(),
            Some(reward([("accuracy", 2.0)]))
        );
    }

    #[test]
    fn select_mean_counts_missing_keys_as_zero_within_graded_steps() {
        let documents = [
            Some(reward([("accuracy", 1.0), ("cost", 2.0)])),
            Some(reward([("accuracy", 3.0)])),
        ];
        assert_eq!(
            select_rewards(MultiStepRewardStrategy::Mean, &documents).unwrap(),
            Some(reward([("accuracy", 2.0), ("cost", 1.0)]))
        );
    }

    #[test]
    fn select_mean_without_graded_steps_or_keys_yields_no_reward() {
        assert_eq!(
            select_rewards(MultiStepRewardStrategy::Mean, &[None, None]).unwrap(),
            None
        );
        let empty = RewardDocument::new(BTreeMap::new()).unwrap();
        assert_eq!(
            select_rewards(
                MultiStepRewardStrategy::Mean,
                &[Some(empty.clone()), Some(empty)]
            )
            .unwrap(),
            None
        );
        assert_eq!(
            select_rewards(MultiStepRewardStrategy::Mean, &[]).unwrap(),
            None
        );
        assert_eq!(
            select_rewards(MultiStepRewardStrategy::Final, &[]).unwrap(),
            None
        );
    }

    #[test]
    fn select_mean_restores_identical_values_across_graded_steps() {
        let documents = [
            Some(reward([("score", f64::MAX)])),
            None,
            Some(reward([("score", f64::MAX)])),
        ];
        assert_eq!(
            select_rewards(MultiStepRewardStrategy::Mean, &documents).unwrap(),
            Some(reward([("score", f64::MAX)]))
        );
    }

    #[test]
    fn mean_restores_identical_values_only_for_keys_present_in_the_first_step() {
        let documents = [
            RewardDocument::new(BTreeMap::new()).unwrap(),
            reward([("late", 3.0)]),
            reward([("late", 3.0)]),
        ];

        assert_eq!(
            select_all_graded(MultiStepRewardStrategy::Mean, &documents).unwrap(),
            Some(reward([("late", 2.0)]))
        );
    }
}

/// One fully resolved immutable benchmark step.
#[derive(Clone, Debug, PartialEq)]
pub struct BenchmarkStepPlan {
    name: String,
    instruction: String,
    verifier_test_root: String,
    agent: PhasePlan,
    verifier: VerifierPlan,
    artifacts: Vec<ArtifactSpec>,
    collect_hooks: Vec<VerifierCollectHook>,
    collection_timeout: Duration,
    min_reward: Option<StepMinReward>,
    healthcheck: Option<HealthcheckPlan>,
    workdir_overlay: bool,
}

impl BenchmarkStepPlan {
    /// Constructs one validated benchmark step plan.
    pub fn new(
        name: String,
        instruction: String,
        verifier_test_root: String,
        agent: PhasePlan,
        verifier: VerifierPlan,
        artifacts: Vec<ArtifactSpec>,
    ) -> Self {
        Self {
            name,
            instruction,
            verifier_test_root,
            agent,
            verifier,
            artifacts,
            collect_hooks: Vec::new(),
            collection_timeout: Duration::from_secs(120),
            min_reward: None,
            healthcheck: None,
            workdir_overlay: false,
        }
    }

    /// Attaches the declared verifier collection hooks and their timeout.
    pub fn with_collection(
        mut self,
        collect_hooks: Vec<VerifierCollectHook>,
        collection_timeout: Duration,
    ) -> Self {
        self.collect_hooks = collect_hooks;
        self.collection_timeout = collection_timeout;
        self
    }

    /// Binds the authored step gate, readiness check, and workdir-overlay
    /// declaration (Harbor `[[steps]].min_reward`, `steps.<name>.healthcheck`,
    /// and a present `steps/<name>/workdir/` tree).
    #[must_use]
    pub fn with_step_inputs(
        mut self,
        min_reward: Option<StepMinReward>,
        healthcheck: Option<HealthcheckPlan>,
        workdir_overlay: bool,
    ) -> Self {
        self.min_reward = min_reward;
        self.healthcheck = healthcheck;
        self.workdir_overlay = workdir_overlay;
        self
    }

    /// Returns the authored early-stop reward gate, when declared.
    pub const fn min_reward(&self) -> Option<&StepMinReward> {
        self.min_reward.as_ref()
    }

    /// Returns the step readiness check run after its setup and before its
    /// agent phase (Harbor `MultiStepTrial._run_step_healthcheck`).
    pub const fn healthcheck(&self) -> Option<&HealthcheckPlan> {
        self.healthcheck.as_ref()
    }

    /// True when the task authors a `steps/<name>/workdir/` overlay uploaded
    /// into the environment workdir before this step's agent phase.
    pub const fn has_workdir_overlay(&self) -> bool {
        self.workdir_overlay
    }

    /// Returns the authored step name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the step-specific agent instruction.
    pub fn instruction(&self) -> &str {
        &self.instruction
    }

    /// Returns the selected verifier test directory relative to the task root.
    pub fn verifier_test_root(&self) -> &str {
        &self.verifier_test_root
    }

    /// Returns fully resolved agent phase settings for this step.
    pub fn agent(&self) -> &PhasePlan {
        &self.agent
    }

    /// Returns fully resolved verifier settings for this step.
    pub fn verifier(&self) -> &VerifierPlan {
        &self.verifier
    }

    /// Returns effective artifact declarations in collection order.
    pub fn artifacts(&self) -> &[ArtifactSpec] {
        &self.artifacts
    }

    /// Returns effective collection hooks in root-then-step authored order.
    pub fn collect_hooks(&self) -> &[VerifierCollectHook] {
        &self.collect_hooks
    }

    /// Returns the deadline for all collection work in this step.
    pub const fn collection_timeout(&self) -> Duration {
        self.collection_timeout
    }
}

impl VerifierPlan {
    /// Returns phase-only verifier settings.
    pub fn phase(&self) -> &PhasePlan {
        &self.phase
    }

    /// Returns shared or separate verifier topology.
    pub const fn mode(&self) -> VerifierMode {
        self.mode
    }

    /// Returns the verifier's immutable baseline environment.
    pub fn environment(&self) -> &EnvironmentPlan {
        &self.environment
    }

    /// Effective advisory storage from the verifier's independent config inheritance.
    pub const fn storage_mb(&self) -> Option<i64> {
        self.storage_mb
    }

    /// Independent image definition, selected separately from resource inheritance.
    pub fn definition(&self) -> Option<&VerifierEnvironmentDefinition> {
        self.definition.as_ref()
    }
}

/// One declared benchmark artifact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArtifactSpec(ArtifactSpecKind, Option<bool>);

/// One exact argv hook executed against a task service before artifact collection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifierCollectHook {
    /// The service.
    pub service: ComposeServiceName,
    /// The command.
    pub command: Vec<String>,
    /// The timeout.
    pub timeout: Duration,
    /// The user.
    pub user: Option<String>,
}

impl VerifierCollectHook {
    /// Returns the target task service.
    pub fn service(&self) -> &ComposeServiceName {
        &self.service
    }

    /// Returns the exact command argv without an implicit shell.
    pub fn command(&self) -> &[String] {
        &self.command
    }

    /// Returns the hook deadline.
    pub const fn timeout(&self) -> Duration {
        self.timeout
    }

    /// Returns the optional container user.
    pub fn user(&self) -> Option<&str> {
        self.user.as_deref()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum ArtifactSpecKind {
    ExactFile {
        source: String,
        service: ComposeServiceName,
    },
    Collected {
        source: String,
        destination: Option<String>,
        exclude: Vec<String>,
        service: ComposeServiceName,
    },
}

impl ArtifactSpec {
    /// An exact-file artifact declaration routed to the generated main service.
    pub fn exact_file(source: String) -> Self {
        Self(
            ArtifactSpecKind::ExactFile {
                source,
                service: ComposeServiceName::main(),
            },
            Some(false),
        )
    }

    /// An exact-file artifact declaration routed to one named Compose service.
    pub fn exact_file_for_service(source: String, service: ComposeServiceName) -> Self {
        Self(ArtifactSpecKind::ExactFile { source, service }, Some(true))
    }

    /// Declare collection with an omitted service field (effective main).
    pub fn collected(source: String, destination: Option<String>, exclude: Vec<String>) -> Self {
        Self(
            ArtifactSpecKind::Collected {
                source,
                destination,
                exclude,
                service: ComposeServiceName::main(),
            },
            Some(false),
        )
    }

    /// Preserve a structured artifact declaration for its owning service.
    pub fn collected_for_service(
        source: String,
        destination: Option<String>,
        exclude: Vec<String>,
        service: ComposeServiceName,
    ) -> Self {
        Self(
            ArtifactSpecKind::Collected {
                source,
                destination,
                exclude,
                service,
            },
            Some(true),
        )
    }

    /// Whether the service field was authored, separately from effective routing.
    /// None means that a retained external capture did not record this provenance.
    pub fn service_presence(&self) -> Option<bool> {
        self.1
    }

    /// Retain observed declaration provenance without inventing it for old captures.
    pub fn with_service_presence(mut self, presence: Option<bool>) -> Result<Self, String> {
        if presence == Some(false) && self.service() != "main" {
            return Err("an absent artifact service cannot route to a sidecar".into());
        }
        self.1 = presence;
        Ok(self)
    }

    /// Returns the authored container source path; main-service paths may be relative.
    pub fn source(&self) -> &str {
        match &self.0 {
            ArtifactSpecKind::ExactFile { source, .. }
            | ArtifactSpecKind::Collected { source, .. } => source,
        }
    }

    /// Returns the normalized task service that owns the source path.
    pub fn service(&self) -> &str {
        match &self.0 {
            ArtifactSpecKind::ExactFile { service, .. }
            | ArtifactSpecKind::Collected { service, .. } => service.as_str(),
        }
    }

    /// The Compose service this artifact routes to (`main` when unrouted).
    pub fn service_name(&self) -> &ComposeServiceName {
        match &self.0 {
            ArtifactSpecKind::ExactFile { service, .. }
            | ArtifactSpecKind::Collected { service, .. } => service,
        }
    }

    /// Reports whether this declaration names exactly one regular file.
    pub const fn is_exact_file(&self) -> bool {
        matches!(self.0, ArtifactSpecKind::ExactFile { .. })
    }

    /// Returns the optional relative collection destination.
    pub fn destination(&self) -> Option<&str> {
        match &self.0 {
            ArtifactSpecKind::ExactFile { .. } => None,
            ArtifactSpecKind::Collected { destination, .. } => destination.as_deref(),
        }
    }

    /// Canonical relative host placement beneath the private artifacts directory.
    /// A nonempty destination wins; otherwise mirror the full source path. Drop
    /// anchors, current and parent components defensively without following links
    /// or changing the authored container source. An empty placement names `.`.
    pub fn host_target(&self) -> std::path::PathBuf {
        let authored = self
            .destination()
            .filter(|path| !path.is_empty())
            .unwrap_or(self.source());
        let relative: std::path::PathBuf = Path::new(authored)
            .components()
            .filter_map(|component| match component {
                std::path::Component::Normal(name) => Some(name),
                _ => None,
            })
            .collect();
        if relative.as_os_str().is_empty() {
            std::path::PathBuf::from(".")
        } else {
            relative
        }
    }

    /// Returns structured-declaration exclusion patterns in authored order.
    pub fn exclude(&self) -> &[String] {
        match &self.0 {
            ArtifactSpecKind::ExactFile { .. } => &[],
            ArtifactSpecKind::Collected { exclude, .. } => exclude,
        }
    }

    /// The verifier-visible output path for this artifact declaration.
    pub fn output_target(&self) -> String {
        self.destination().map(str::to_owned).unwrap_or_else(|| {
            Path::new(self.source())
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or_default()
                .to_owned()
        })
    }
}

/// Declarative guarantees supplied by an execution provider.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProviderCapabilities {
    docker: bool,
    image_source: bool,
    prebuilt_images: bool,
    resource_limits: bool,
    users: bool,
    phase_env: bool,
    workdir: bool,
    phase_timeouts: bool,
    separate_verifier: bool,
    healthchecks: bool,
    no_network: bool,
    public_network: bool,
    allowlist_egress: bool,
    compose_project: bool,
    compose_config: bool,
    service_exec: bool,
    service_archive: bool,
    service_stop: bool,
    model_endpoint_isolation: bool,
}

impl ProviderCapabilities {
    /// Returns a provider which guarantees no benchmark-execution properties.
    pub const fn none() -> Self {
        Self {
            docker: false,
            image_source: false,
            prebuilt_images: false,
            resource_limits: false,
            users: false,
            phase_env: false,
            workdir: false,
            phase_timeouts: false,
            separate_verifier: false,
            healthchecks: false,
            no_network: false,
            public_network: false,
            allowlist_egress: false,
            compose_project: false,
            compose_config: false,
            service_exec: false,
            service_archive: false,
            service_stop: false,
            model_endpoint_isolation: false,
        }
    }

    /// Declares Docker-backed execution support.
    pub const fn with_docker(mut self) -> Self {
        self.docker = true;
        self
    }

    /// Declares support for the normalized immutable image source.
    pub const fn with_image_source(mut self) -> Self {
        self.image_source = true;
        self
    }

    /// Declares faithful authored-prebuilt image resolution, distinct from build inputs.
    pub const fn with_prebuilt_images(mut self) -> Self {
        self.prebuilt_images = true;
        self
    }

    /// Declares resource-limit enforcement.
    pub const fn with_resource_limits(mut self) -> Self {
        self.resource_limits = true;
        self
    }

    /// Declares effective-user enforcement.
    pub const fn with_users(mut self) -> Self {
        self.users = true;
        self
    }

    /// Declares phase environment binding enforcement.
    pub const fn with_phase_env(mut self) -> Self {
        self.phase_env = true;
        self
    }

    /// Declares effective working-directory enforcement.
    pub const fn with_workdir(mut self) -> Self {
        self.workdir = true;
        self
    }

    /// Declares command-phase deadline enforcement.
    pub const fn with_phase_timeouts(mut self) -> Self {
        self.phase_timeouts = true;
        self
    }

    /// Declares isolated separate-verifier environment enforcement.
    pub const fn with_separate_verifier(mut self) -> Self {
        self.separate_verifier = true;
        self
    }

    /// Declares readiness healthcheck enforcement.
    pub const fn with_healthchecks(mut self) -> Self {
        self.healthchecks = true;
        self
    }

    /// Declares no-network enforcement.
    pub const fn with_no_network(mut self) -> Self {
        self.no_network = true;
        self
    }

    /// Declares provider-defined public networking.
    pub const fn with_public_network(mut self) -> Self {
        self.public_network = true;
        self
    }

    /// Declares mediated allowlist egress enforcement.
    pub const fn with_allowlist_egress(mut self) -> Self {
        self.allowlist_egress = true;
        self
    }

    /// Declares task-owned Docker Compose project support.
    pub const fn with_compose_project(mut self) -> Self {
        self.compose_project = true;
        self
    }

    /// Declares read-only Docker Compose configuration support.
    pub const fn with_compose_config(mut self) -> Self {
        self.compose_config = true;
        self
    }

    /// Declares service-targeted command execution support.
    pub const fn with_service_exec(mut self) -> Self {
        self.service_exec = true;
        self
    }

    /// Declares service-targeted archive collection support.
    pub const fn with_service_archive(mut self) -> Self {
        self.service_archive = true;
        self
    }

    /// Declares service-targeted stop support.
    pub const fn with_service_stop(mut self) -> Self {
        self.service_stop = true;
        self
    }

    /// Declares provider-enforced adapter isolation from model endpoint authorities.
    pub const fn with_model_endpoint_isolation(mut self) -> Self {
        self.model_endpoint_isolation = true;
        self
    }

    /// Reports whether this runtime can enforce typed model-endpoint isolation.
    pub const fn has_model_endpoint_isolation(self) -> bool {
        self.model_endpoint_isolation
    }

    fn supports(self, capability: &str) -> bool {
        match capability {
            "docker" => self.docker,
            "image_source" => self.image_source,
            "prebuilt_images" => self.prebuilt_images,
            "resource_limits" => self.resource_limits,
            "users" => self.users,
            "phase_env" => self.phase_env,
            "workdir" => self.workdir,
            "phase_timeouts" => self.phase_timeouts,
            "separate_verifier" => self.separate_verifier,
            "healthchecks" => self.healthchecks,
            "no_network" => self.no_network,
            "public_network" => self.public_network,
            "allowlist_egress" => self.allowlist_egress,
            "compose_project" => self.compose_project,
            "compose_config" => self.compose_config,
            "service_exec" => self.service_exec,
            "service_archive" => self.service_archive,
            "service_stop" => self.service_stop,
            "model_endpoint_isolation" => self.model_endpoint_isolation,
            _ => false,
        }
    }
}

/// Immutable execution intent compiled from one standard task manifest.
#[derive(Clone, Debug, PartialEq)]
pub struct BenchmarkExecutionPlan {
    /// The environment.
    pub environment: EnvironmentPlan,
    /// The agent.
    pub agent: PhasePlan,
    /// The verifier.
    pub verifier: VerifierPlan,
    /// The artifacts.
    pub artifacts: Vec<ArtifactSpec>,
    /// The compose.
    pub compose: Option<ComposeProjectPlan>,
    /// The steps.
    pub steps: Vec<BenchmarkStepPlan>,
    /// The has explicit steps.
    pub has_explicit_steps: bool,
    /// The multi step reward strategy.
    pub multi_step_reward_strategy: Option<MultiStepRewardStrategy>,
}

impl BenchmarkExecutionPlan {
    /// Returns the environment baseline used to build and start the task.
    pub fn environment(&self) -> &EnvironmentPlan {
        &self.environment
    }

    /// Returns agent phase settings.
    pub fn agent(&self) -> &PhasePlan {
        &self.agent
    }

    /// Returns verifier topology, phase settings, and environment.
    pub fn verifier(&self) -> &VerifierPlan {
        &self.verifier
    }

    /// Returns artifact declarations in authored order.
    pub fn artifacts(&self) -> &[ArtifactSpec] {
        &self.artifacts
    }

    /// Returns generated-main Compose metadata for a Compose-backed standard task.
    pub fn compose(&self) -> Option<&ComposeProjectPlan> {
        self.compose.as_ref()
    }

    /// Returns resolved benchmark steps in authored order.
    pub fn steps(&self) -> &[BenchmarkStepPlan] {
        &self.steps
    }

    /// Reports whether the package authored an explicit step layout.
    pub fn is_multi_step(&self) -> bool {
        self.has_explicit_steps
    }

    /// Tests the first resolved step against Harbor's unmediated public posture.
    ///
    /// This first-step convenience supports singleton provider selection, not
    /// whole-program admission. Selected-step binding checks its actual step with
    /// [`Self::runs_step_on_harbor_public_posture`] independently.
    pub fn runs_on_harbor_public_posture(&self) -> bool {
        self.steps()
            .first()
            .is_some_and(|step| self.runs_step_on_harbor_public_posture(step))
    }

    /// Applies the same posture rules to one selected phase pair and the root baseline.
    pub fn runs_step_on_harbor_public_posture(&self, step: &BenchmarkStepPlan) -> bool {
        let networks = [
            self.environment().network(),
            step.agent().network(),
            step.verifier().environment().network(),
            step.verifier().phase().network(),
        ];
        let has_public = networks.iter().any(|network| network.is_public());
        let has_allowlist = networks
            .iter()
            .any(|network| !network.is_public() && !network.is_no_network());
        let has_transition = step.agent().network() != self.environment().network()
            || step.verifier().phase().network() != step.verifier().environment().network();
        has_public && !has_allowlist && !has_transition
    }

    /// Whether the plan's verifier shares the agent's sandbox and network.
    pub fn uses_shared_verifier(&self) -> bool {
        self.steps
            .iter()
            .any(|step| step.verifier().mode() == VerifierMode::Shared)
    }

    /// Returns the authored reward aggregation rule for explicit multi-step tasks.
    pub const fn multi_step_reward_strategy(&self) -> Option<MultiStepRewardStrategy> {
        self.multi_step_reward_strategy
    }

    /// Appends every execution-relevant field to the plan's identity material.
    pub fn append_identity_material(&self, material: &mut Vec<u8>) {
        let mut encoder = IdentityEncoder { material };
        let has_compose = self.compose.is_some();
        encoder.field(
            "execution-plan.format",
            if has_compose { b"2" } else { b"1" },
        );
        append_environment_identity(&mut encoder, &self.environment);
        append_phase_identity(&mut encoder, &self.agent);
        append_verifier_identity(&mut encoder, &self.verifier);
        append_artifacts_identity(&mut encoder, &self.artifacts, has_compose);
        if has_compose {
            append_compose_identity(&mut encoder, self.compose.as_ref());
        }
        encoder.bool("execution-plan.has-explicit-steps", self.has_explicit_steps);
        encoder.field(
            "execution-plan.reward-strategy",
            match self.multi_step_reward_strategy {
                None => b"none",
                Some(MultiStepRewardStrategy::Mean) => b"mean",
                Some(MultiStepRewardStrategy::Final) => b"final",
            },
        );
        encoder.usize("execution-plan.step-count", self.steps.len());
        for step in &self.steps {
            encoder.field("step.name", step.name.as_bytes());
            encoder.field("step.instruction", step.instruction.as_bytes());
            encoder.field(
                "step.verifier-test-root",
                step.verifier_test_root.as_bytes(),
            );
            append_phase_identity(&mut encoder, &step.agent);
            append_verifier_identity(&mut encoder, &step.verifier);
            append_artifacts_identity(&mut encoder, &step.artifacts, has_compose);
            // Authored-step inputs are identity only for explicit-step plans;
            // synthesized single-step plans keep the single-step identity encoding.
            if self.has_explicit_steps {
                encoder.bool("step.workdir-overlay", step.workdir_overlay);
                encoder.bool("step.min-reward", step.min_reward.is_some());
                if let Some(min_reward) = &step.min_reward {
                    let thresholds: BTreeMap<&str, f64> = match min_reward {
                        StepMinReward::Reward(value) => BTreeMap::from([("reward", *value)]),
                        StepMinReward::Metrics(map) => map
                            .iter()
                            .map(|(key, value)| (key.as_str(), *value))
                            .collect(),
                    };
                    for (key, value) in thresholds {
                        encoder.field("step.min-reward.key", key.as_bytes());
                        encoder.field("step.min-reward.value", &value.to_bits().to_be_bytes());
                    }
                }
                encoder.bool("step.healthcheck", step.healthcheck.is_some());
                if let Some(healthcheck) = &step.healthcheck {
                    append_healthcheck_identity(&mut encoder, "step", healthcheck);
                }
            }
            if has_compose {
                append_collect_hooks_identity(&mut encoder, &step.collect_hooks);
                encoder.duration("step.collection-timeout", step.collection_timeout);
            }
        }
    }

    /// Refuses execution when a provider cannot enforce every authored guarantee.
    pub fn validate_for(
        &self,
        capabilities: ProviderCapabilities,
    ) -> Result<(), EvalExecutionError> {
        require(capabilities, "docker")?;
        require(capabilities, "image_source")?;
        if self.compose.is_some() {
            require(capabilities, "compose_project")?;
            require(capabilities, "compose_config")?;
            require(capabilities, "service_exec")?;
            require(capabilities, "service_archive")?;
            require(capabilities, "service_stop")?;
            require(capabilities, "public_network")?;
        }
        for environment in std::iter::once(&self.environment)
            .chain(self.steps.iter().map(|step| step.verifier.environment()))
        {
            if environment.image_source.reference().is_some() {
                require(capabilities, "prebuilt_images")?;
            }
            if environment.resources.is_some() {
                require(capabilities, "resource_limits")?;
            }
            if environment.user.is_some() {
                require(capabilities, "users")?;
            }
            if !environment.env.is_empty() {
                require(capabilities, "phase_env")?;
            }
            if environment.workdir.is_some() {
                require(capabilities, "workdir")?;
            }
            if environment.healthcheck.is_some() {
                require(capabilities, "healthchecks")?;
            }
        }
        for phase in self
            .steps
            .iter()
            .flat_map(|step| [step.agent(), step.verifier().phase()].into_iter())
        {
            if phase.user.is_some() {
                require(capabilities, "users")?;
            }
            if !phase.env.is_empty() {
                require(capabilities, "phase_env")?;
            }
            if phase.timeout.is_some() {
                require(capabilities, "phase_timeouts")?;
            }
        }
        if self
            .steps
            .iter()
            .any(|step| step.verifier().mode() == VerifierMode::Separate)
        {
            require(capabilities, "separate_verifier")?;
        }
        require_network(capabilities, &self.environment.network)?;
        for step in &self.steps {
            require_network(capabilities, step.agent().network())?;
            require_network(capabilities, step.verifier().environment().network())?;
            require_network(capabilities, step.verifier().phase().network())?;
        }
        Ok(())
    }
}

/// A borrowed, canonicalized view of one package's executable plan.
pub struct CanonicalPackagePlan<'a> {
    task_id: &'a str,
    agent_command: &'a [String],
    verifier_command: &'a [String],
    execution_plan: &'a BenchmarkExecutionPlan,
    native_graph: Option<&'a NativeGraphPackagePlan>,
}

impl<'a> CanonicalPackagePlan<'a> {
    /// Borrows one task's canonical plan view for identity material.
    pub fn new(
        task_id: &'a str,
        agent_command: &'a [String],
        verifier_command: &'a [String],
        execution_plan: &'a BenchmarkExecutionPlan,
        native_graph: Option<&'a NativeGraphPackagePlan>,
    ) -> Self {
        Self {
            task_id,
            agent_command,
            verifier_command,
            execution_plan,
            native_graph,
        }
    }

    /// The canonical plan identity over task, command and execution-plan material.
    pub fn digest(&self) -> ArtifactDigest {
        let mut material = Vec::new();
        {
            let mut encoder = IdentityEncoder {
                material: &mut material,
            };
            encoder.field("canonical-package-plan.format", b"2");
            encoder.field("canonical-package-plan.task-id", self.task_id.as_bytes());
            append_command_identity(
                &mut encoder,
                "canonical-package-plan.agent-command-count",
                "canonical-package-plan.agent-command-argument",
                self.agent_command,
            );
            append_command_identity(
                &mut encoder,
                "canonical-package-plan.verifier-command-count",
                "canonical-package-plan.verifier-command-argument",
                self.verifier_command,
            );
        }
        self.execution_plan.append_identity_material(&mut material);
        if let Some(native_graph) = self.native_graph {
            native_graph.append_identity_material(&mut material);
        }
        ArtifactDigest::from_bytes(&material)
    }
}

struct IdentityEncoder<'a> {
    material: &'a mut Vec<u8>,
}

impl IdentityEncoder<'_> {
    fn field(&mut self, tag: &str, value: &[u8]) {
        append_identity_field(self.material, tag, value);
    }

    fn bool(&mut self, tag: &str, value: bool) {
        self.field(tag, &[u8::from(value)]);
    }

    fn u32(&mut self, tag: &str, value: u32) {
        self.field(tag, &value.to_le_bytes());
    }

    fn u64(&mut self, tag: &str, value: u64) {
        self.field(tag, &value.to_le_bytes());
    }

    fn u128(&mut self, tag: &str, value: u128) {
        self.field(tag, &value.to_le_bytes());
    }

    fn usize(&mut self, tag: &str, value: usize) {
        self.u64(tag, value as u64);
    }

    fn optional_str(&mut self, tag: &str, value: Option<&str>) {
        self.bool(tag, value.is_some());
        if let Some(value) = value {
            self.field(tag, value.as_bytes());
        }
    }

    fn optional_duration(&mut self, tag: &str, value: Option<Duration>) {
        self.bool(tag, value.is_some());
        if let Some(value) = value {
            self.u64(tag, value.as_secs());
            self.u32(tag, value.subsec_nanos());
        }
    }

    fn duration(&mut self, tag: &str, value: Duration) {
        self.u128(tag, value.as_nanos());
    }

    fn optional_u32(&mut self, tag: &str, value: Option<u32>) {
        self.bool(tag, value.is_some());
        if let Some(value) = value {
            self.u32(tag, value);
        }
    }
}

fn append_environment_identity(encoder: &mut IdentityEncoder<'_>, environment: &EnvironmentPlan) {
    encoder.field(
        "environment.image-kind",
        match environment.image_source.kind {
            ImageSourceKind::TaskDockerfile => b"task-dockerfile",
            ImageSourceKind::Prebuilt => b"prebuilt",
            ImageSourceKind::LegacyArtifact => b"legacy-artifact",
        },
    );
    encoder.field(
        "environment.image-digest",
        environment.image_source.digest.as_str().as_bytes(),
    );
    if let Some(reference) = environment.image_source.reference() {
        encoder.field("environment.image-reference", reference.as_bytes());
    }
    if let Some(context) = environment
        .image_source
        .context_path()
        .filter(|path| *path != "environment")
    {
        encoder.field("environment.image-context", context.as_bytes());
    }
    if environment.image_source.bundles_tests() {
        encoder.bool("environment.bundled-tests", true);
    }
    encoder.bool("environment.resources", environment.resources.is_some());
    if let Some(resources) = environment.resources {
        // Each dimension is emitted only when authored: a task
        // with both keeps a byte-identical digest to the paired era.
        if let Some(cpus) = resources.cpus {
            if let Some(whole) = cpus.whole_cpus() {
                encoder.u64("environment.resources.cpus", whole);
            } else {
                encoder.u64("environment.resources.cpus-f64", cpus.as_f64().to_bits());
            }
        }
        if let Some(memory_mb) = resources.memory_mb {
            encoder.u64("environment.resources.memory-mb", memory_mb);
        }
    }
    if let Some(count) = environment.accelerators.gpus {
        encoder.field("environment.gpus", count.to_string().as_bytes());
    }
    if let Some(types) = &environment.accelerators.gpu_types {
        encoder.usize("environment.gpu-types.count", types.len());
        for gpu_type in types {
            encoder.field("environment.gpu-type", gpu_type.as_bytes());
        }
    }
    if let Some(tpu) = &environment.accelerators.tpu {
        encoder.field("environment.tpu.type", tpu.accelerator_type.as_bytes());
        encoder.field("environment.tpu.topology", tpu.topology.as_bytes());
    }
    // Authored agent registrations change what the agent can reach; each is
    // emitted only when present so an unauthored task keeps its paired-era
    // digest (the rule above).
    if !environment.mcp_servers.is_empty() {
        encoder.usize(
            "environment.mcp-servers.count",
            environment.mcp_servers.len(),
        );
        for server in &environment.mcp_servers {
            encoder.field("environment.mcp-server.name", server.name.as_bytes());
            encoder.field(
                "environment.mcp-server.transport",
                server.transport.as_str().as_bytes(),
            );
            encoder.optional_str("environment.mcp-server.url", server.url.as_deref());
            encoder.optional_str("environment.mcp-server.command", server.command.as_deref());
            encoder.usize("environment.mcp-server.args.count", server.args.len());
            for argument in &server.args {
                encoder.field("environment.mcp-server.arg", argument.as_bytes());
            }
            // Header values are authored `${VAR}` templates, never resolved
            // credentials, so they are identity-safe.
            encoder.usize("environment.mcp-server.headers.count", server.headers.len());
            for (name, template) in &server.headers {
                encoder.field("environment.mcp-server.header.name", name.as_bytes());
                encoder.field(
                    "environment.mcp-server.header.template",
                    template.as_bytes(),
                );
            }
        }
    }
    if let Some(skills_dir) = &environment.skills_dir {
        encoder.field("environment.skills-dir", skills_dir.as_bytes());
    }
    encoder.optional_str("environment.workdir", environment.workdir.as_deref());
    encoder.optional_str("environment.user", environment.user.as_deref());
    append_env_identity(encoder, &environment.env);
    append_network_identity(encoder, &environment.network);
    encoder.bool("environment.healthcheck", environment.healthcheck.is_some());
    if let Some(healthcheck) = &environment.healthcheck {
        append_healthcheck_identity(encoder, "", healthcheck);
    }
}

fn append_healthcheck_identity(
    encoder: &mut IdentityEncoder<'_>,
    prefix: &str,
    healthcheck: &HealthcheckPlan,
) {
    // The environment-level encoding predates per-step checks and keeps its
    // unprefixed field names; step checks encode under `step.`.
    let field = |suffix: &str| match prefix {
        "" => format!("healthcheck.{suffix}"),
        prefix => format!("{prefix}.healthcheck.{suffix}"),
    };
    encoder.usize(&field("command-count"), healthcheck.command.len());
    for part in &healthcheck.command {
        encoder.field(&field("command"), part.as_bytes());
    }
    encoder.optional_duration(&field("start-period"), healthcheck.start_period);
    encoder.optional_duration(&field("start-interval"), healthcheck.start_interval);
    encoder.optional_duration(&field("interval"), healthcheck.interval);
    encoder.optional_duration(&field("timeout"), healthcheck.timeout);
    encoder.optional_u32(&field("retries"), healthcheck.retries);
}

fn append_phase_identity(encoder: &mut IdentityEncoder<'_>, phase: &PhasePlan) {
    encoder.optional_str("phase.user", phase.user.as_deref());
    append_env_identity(encoder, &phase.env);
    append_network_identity(encoder, &phase.network);
    encoder.optional_duration("phase.timeout", phase.timeout);
}

fn append_verifier_identity(encoder: &mut IdentityEncoder<'_>, verifier: &VerifierPlan) {
    encoder.field(
        "verifier.mode",
        match verifier.mode {
            VerifierMode::Shared => b"shared",
            VerifierMode::Separate => b"separate",
        },
    );
    append_environment_identity(encoder, &verifier.environment);
    append_phase_identity(encoder, &verifier.phase);
    // Absent storage keeps existing source identities; a present zero still
    // has an explicit presence marker and differs from absence or any signed value.
    if let Some(storage_mb) = verifier.storage_mb {
        encoder.bool("verifier.storage-mb.present", true);
        encoder.field("verifier.storage-mb", &storage_mb.to_be_bytes());
    }
    // No marker for absence: shared tasks and root-environment fallbacks retain
    // their existing execution identity byte-for-byte.
    if let Some(definition) = &verifier.definition {
        encoder.field(
            "verifier.definition.root",
            definition.source_root.as_bytes(),
        );
        encoder.field(
            "verifier.definition.digest",
            definition.source_digest.as_str().as_bytes(),
        );
        encoder.bool(
            "verifier.definition.bundled-tests",
            definition.bundled_tests(),
        );
        append_compose_identity(encoder, definition.compose.as_ref());
    }
}

fn append_env_identity(encoder: &mut IdentityEncoder<'_>, bindings: &BTreeMap<String, EnvBinding>) {
    encoder.usize("environment-binding.count", bindings.len());
    for (name, binding) in bindings {
        encoder.field("environment-binding.name", name.as_bytes());
        match &binding.0 {
            EnvBindingValue::Literal(value) => {
                encoder.field("environment-binding.kind", b"literal");
                encoder.field("environment-binding.value", value.as_bytes());
            }
            EnvBindingValue::SecretReference { name, default } => {
                encoder.field("environment-binding.kind", b"secret-reference");
                encoder.field("environment-binding.value", name.as_bytes());
                if let Some(default) = default {
                    encoder.field("environment-binding.default", default.as_bytes());
                }
            }
        }
    }
}

fn append_network_identity(encoder: &mut IdentityEncoder<'_>, network: &NetworkPolicy) {
    match network.allowed_hosts() {
        None if network.is_public() => {
            encoder.field("network.kind", b"public");
            encoder.usize("network.allowed-host-count", 0);
        }
        None => {
            encoder.field("network.kind", b"no-network");
            encoder.usize("network.allowed-host-count", 0);
        }
        Some(hosts) => {
            encoder.field("network.kind", b"allowlist");
            encoder.usize("network.allowed-host-count", hosts.len());
            for host in hosts {
                encoder.field("network.allowed-host", host.as_bytes());
            }
        }
    }
}

fn append_artifacts_identity(
    encoder: &mut IdentityEncoder<'_>,
    artifacts: &[ArtifactSpec],
    has_service_identity: bool,
) {
    encoder.usize("artifact.count", artifacts.len());
    for artifact in artifacts {
        // Omitted/default main retains its existing identity. Explicit service
        // changes verifier-visible manifest bytes even when routing is main.
        match artifact.service_presence() {
            Some(true) if artifact.service() == "main" => {
                encoder.bool("artifact.service-explicit", true)
            }
            Some(_) => {}
            None => encoder.field("artifact.service-provenance", b"unavailable"),
        }
        match &artifact.0 {
            ArtifactSpecKind::ExactFile { source, service } => {
                encoder.field("artifact.kind", b"exact-file");
                if has_service_identity {
                    encoder.field("artifact.service", service.as_str().as_bytes());
                }
                encoder.field("artifact.source", source.as_bytes());
                encoder.bool("artifact.destination", false);
                encoder.usize("artifact.exclude-count", 0);
            }
            ArtifactSpecKind::Collected {
                source,
                destination,
                exclude,
                service,
            } => {
                encoder.field("artifact.kind", b"collected");
                if has_service_identity {
                    encoder.field("artifact.service", service.as_str().as_bytes());
                }
                encoder.field("artifact.source", source.as_bytes());
                encoder.optional_str("artifact.destination", destination.as_deref());
                encoder.usize("artifact.exclude-count", exclude.len());
                for pattern in exclude {
                    encoder.field("artifact.exclude", pattern.as_bytes());
                }
            }
        }
    }
}

fn append_compose_identity(
    encoder: &mut IdentityEncoder<'_>,
    compose: Option<&ComposeProjectPlan>,
) {
    encoder.bool("compose.present", compose.is_some());
    if let Some(compose) = compose {
        encoder.field(
            "compose.definition-path",
            compose.definition_path.as_bytes(),
        );
        encoder.usize("compose.service-count", compose.services.len());
        for service in &compose.services {
            encoder.field("compose.service", service.as_str().as_bytes());
        }
        encoder.duration("compose.build-timeout", compose.build_timeout);
        match compose.startup_timeout {
            Some(timeout) => encoder.duration("compose.startup-timeout", timeout),
            None => encoder.field("compose.startup-timeout", &[]),
        }
    }
}

fn append_collect_hooks_identity(encoder: &mut IdentityEncoder<'_>, hooks: &[VerifierCollectHook]) {
    encoder.usize("collect-hook.count", hooks.len());
    for hook in hooks {
        encoder.field("collect-hook.service", hook.service.as_str().as_bytes());
        encoder.usize("collect-hook.command-count", hook.command.len());
        for argument in &hook.command {
            encoder.field("collect-hook.command", argument.as_bytes());
        }
        encoder.duration("collect-hook.timeout", hook.timeout);
        encoder.optional_str("collect-hook.user", hook.user.as_deref());
    }
}

fn append_command_identity(
    encoder: &mut IdentityEncoder<'_>,
    count_tag: &str,
    argument_tag: &str,
    command: &[String],
) {
    encoder.usize(count_tag, command.len());
    for argument in command {
        encoder.field(argument_tag, argument.as_bytes());
    }
}

const RESERVED_VERIFIER_PATHS: [&str; 2] = ["/tests", "/logs/verifier"];

/// Whether a declared artifact target collides with the reserved verifier paths.
pub fn verifier_artifact_target_collision(
    workdir: &str,
    artifacts: &[ArtifactSpec],
) -> Result<Option<String>, String> {
    let workdir = normalize_absolute_container_path(workdir)?;
    for artifact in artifacts {
        let target = workdir.join(artifact.output_target());
        if path_overlaps_reserved_verifier_path(&target) {
            return Ok(Some(target.to_string_lossy().into_owned()));
        }
    }
    Ok(None)
}

/// Whether a shared workdir would shadow a reserved verifier path.
pub fn shared_workdir_conflicts_reserved_verifier_path(workdir: &str) -> Result<bool, String> {
    let workdir = normalize_absolute_container_path(workdir)?;
    Ok(RESERVED_VERIFIER_PATHS
        .iter()
        .any(|reserved| workdir.starts_with(Path::new(reserved))))
}

fn normalize_absolute_container_path(path: &str) -> Result<PathBuf, String> {
    let path = Path::new(path);
    if !path.is_absolute() {
        return Err(format!(
            "container workdir must be absolute: {}",
            path.display()
        ));
    }
    let mut normalized = PathBuf::from("/");
    for component in path.components() {
        match component {
            Component::RootDir => {}
            Component::Normal(component) => normalized.push(component),
            Component::CurDir | Component::ParentDir | Component::Prefix(_) => {
                return Err(format!(
                    "container workdir must be an isolated path: {}",
                    path.display()
                ));
            }
        }
    }
    Ok(normalized)
}

fn path_overlaps_reserved_verifier_path(path: &Path) -> bool {
    RESERVED_VERIFIER_PATHS.iter().any(|reserved| {
        let reserved = Path::new(reserved);
        path.starts_with(reserved) || reserved.starts_with(path)
    })
}

fn require(
    capabilities: ProviderCapabilities,
    capability: &'static str,
) -> Result<(), EvalExecutionError> {
    if capabilities.supports(capability) {
        Ok(())
    } else {
        Err(EvalExecutionError::UnsupportedEnforcement(capability))
    }
}

fn require_network(
    capabilities: ProviderCapabilities,
    network: &NetworkPolicy,
) -> Result<(), EvalExecutionError> {
    require(capabilities, network.required_capability())
}

/// Validates one environment variable name against the container env grammar.
pub fn validate_env_name(name: &str) -> Result<(), String> {
    if is_env_name(name) {
        Ok(())
    } else {
        Err(format!("environment variable name is invalid: {name:?}"))
    }
}

/// Validates one container user (`user` or `user:group`) spelling.
pub fn validate_user(user: &str) -> Result<(), String> {
    if user.is_empty() || user.contains(char::is_whitespace) {
        return Err("container user must not be empty or contain whitespace".to_owned());
    }
    let mut parts = user.split(':');
    let first = parts.next().unwrap_or_default();
    let second = parts.next();
    if parts.next().is_some()
        || !is_user_component(first)
        || second.is_some_and(|part| !is_user_component(part))
    {
        return Err(format!("container user is invalid: {user:?}"));
    }
    Ok(())
}

fn is_env_name(name: &str) -> bool {
    let mut bytes = name.bytes();
    matches!(bytes.next(), Some(b'A'..=b'Z' | b'a'..=b'z' | b'_'))
        && bytes.all(|byte| matches!(byte, b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_'))
}

fn is_user_component(component: &str) -> bool {
    !component.is_empty()
        && component
            .bytes()
            .all(|byte| matches!(byte, b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_' | b'-'))
}
