// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Schema-1.1 NativeGraph package values and immutable identity material: the
//! validated profile/binding/adapter vocabulary, strict manifest DTOs, and the
//! draft-to-plan projection. Reading those manifests out of an acquired source
//! snapshot stays in `aiperf-eval-execution`.
//!
//! Temporary model-tier host pending the planned `eval-model` fold.

use std::{
    collections::BTreeSet,
    num::NonZeroU64,
    path::{Component, Path},
    sync::Arc,
};

use serde::{Deserialize, Deserializer, Serialize};
#[cfg(any(test, feature = "test-util"))]
use serde_json::{Map, Value};
use url::Url;

use crate::model::core::identity::append_identity_field;
use aiperf_core::digest::artifact_digest::ArtifactDigest;
use aiperf_core::registry::registry_id::RegistryId as EndpointId;

use crate::model::wire::import::HarborImportError;

macro_rules! native_graph_id {
    ($name:ident, $description:literal) => {
        #[doc = $description]
        #[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
        pub struct $name(String);

        impl $name {
            /// Borrows the validated identifier.
            pub fn as_str(&self) -> &str {
                &self.0
            }

            fn parse(value: String) -> Result<Self, String> {
                if value.trim() != value
                    || value.is_empty()
                    || !value.bytes().enumerate().all(|(index, byte)| {
                        if index == 0 {
                            byte.is_ascii_lowercase()
                        } else {
                            byte.is_ascii_lowercase()
                                || byte.is_ascii_digit()
                                || matches!(byte, b'-' | b'_')
                        }
                    })
                {
                    return Err(format!("invalid {} {:?}", stringify!($name), value));
                }
                Ok(Self(value))
            }
        }

        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
            where
                D: Deserializer<'de>,
            {
                Self::parse(String::deserialize(deserializer)?).map_err(serde::de::Error::custom)
            }
        }
    };
}

native_graph_id!(
    AdapterId,
    "Identifier for one supervised NativeGraph adapter."
);
native_graph_id!(
    ModelBindingId,
    "Identifier for one Rust-owned NativeGraph model binding."
);
native_graph_id!(
    ModelSecretId,
    "Logical identifier for a NativeGraph model secret, never its value."
);

native_graph_id!(
    ExternalDriverFactoryId,
    "Canonical identifier for an externally driven NativeGraph external factory."
);

/// Exact execution profile selected by a schema-1.1 task.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum NativeGraphProfile {
    /// Rust owns graph traversal and every model request.
    NativeGraph,
    /// One supervised external driver owns trial decisions.
    ExternallyDriven,
}

impl NativeGraphProfile {
    fn as_str(self) -> &'static str {
        match self {
            Self::NativeGraph => "native_graph",
            Self::ExternallyDriven => "externally_driven",
        }
    }
}

/// A host-supplied, credential-free OpenAI-compatible endpoint for an external Driver.
#[derive(Clone, Eq, PartialEq)]
pub struct KeylessExternalDriverEndpoint(String);

impl KeylessExternalDriverEndpoint {
    /// Admits an absolute HTTP(S) URL without userinfo, query parameters, or fragments.
    pub fn parse(base_url: String) -> Result<Self, HarborImportError> {
        validate_http_url("external_driver_binding.base_url", base_url).map(Self)
    }

    /// Returns the validated public base URL for the task-local Driver environment.
    pub fn base_url(&self) -> &str {
        &self.0
    }
}

/// Declared responsibility of one supervised adapter.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AdapterRole {
    /// Executes a Rust-authorized tool operation.
    Tool,
    /// Supplies a bounded policy decision to the Rust graph controller.
    Policy,
    /// Resets or advances a declared external environment.
    Environment,
    /// Supplies a bounded heuristic result to the Rust graph controller.
    Heuristic,
    /// Owns the external-only externally driven trial protocol.
    Driver,
}

impl AdapterRole {
    fn as_str(self) -> &'static str {
        match self {
            Self::Tool => "tool",
            Self::Policy => "policy",
            Self::Environment => "environment",
            Self::Heuristic => "heuristic",
            Self::Driver => "driver",
        }
    }
}

/// Pinned tokenizer policy for a model binding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TokenizerBindingSpec {
    /// A registered local tokenizer identity and revision.
    Local {
        /// Local tokenizer name.
        name: String,
        /// Pinned tokenizer revision.
        revision: String,
        /// Whether tokenization applies the endpoint chat template.
        apply_chat_template: bool,
    },
    /// A pinned server tokenizer endpoint.
    Server {
        /// Server tokenizer origin.
        url: String,
        /// Whether tokenization applies the endpoint chat template.
        apply_chat_template: bool,
    },
}

/// Finite generation settings pinned by a model binding.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GenerationDefaults {
    /// Sampling temperature when the endpoint supports it.
    pub temperature: Option<f64>,
    /// Nucleus-sampling probability when the endpoint supports it.
    pub top_p: Option<f64>,
    /// Top-k sampling bound when the endpoint supports it.
    pub top_k: Option<u32>,
    /// Maximum generated tokens when the endpoint supports it.
    pub max_tokens: Option<u32>,
    /// Minimum generated tokens when the endpoint supports it.
    pub min_tokens: Option<u32>,
    /// Provider sampling seed when the endpoint supports it.
    pub seed: Option<u64>,
    /// Presence penalty when the endpoint supports it.
    pub presence_penalty: Option<f64>,
    /// Frequency penalty when the endpoint supports it.
    pub frequency_penalty: Option<f64>,
    /// Repetition penalty when the endpoint supports it.
    pub repetition_penalty: Option<f64>,
}

/// Projects generation extras without admission or validation; max tokens stay on the typed turn.
#[cfg(any(test, feature = "test-util"))]
pub fn generation_request_body(generation: &GenerationDefaults) -> Map<String, Value> {
    let mut body = Map::new();
    if let Some(value) = generation.min_tokens {
        body.insert("min_tokens".into(), Value::from(value));
    }
    if let Some(value) = generation.temperature {
        body.insert("temperature".into(), Value::from(value));
    }
    if let Some(value) = generation.top_p {
        body.insert("top_p".into(), Value::from(value));
    }
    if let Some(value) = generation.top_k {
        body.insert("top_k".into(), Value::from(value));
    }
    if let Some(value) = generation.seed {
        body.insert("seed".into(), Value::from(value));
    }
    if let Some(value) = generation.presence_penalty {
        body.insert("presence_penalty".into(), Value::from(value));
    }
    if let Some(value) = generation.frequency_penalty {
        body.insert("frequency_penalty".into(), Value::from(value));
    }
    if let Some(value) = generation.repetition_penalty {
        body.insert("repetition_penalty".into(), Value::from(value));
    }
    body
}

#[cfg(test)]
mod generation_projection_tests {
    use super::{GenerationDefaults, generation_request_body};
    use serde_json::{Value, json};

    #[test]
    fn generation_projection_preserves_all_extras_and_separate_max_tokens() {
        let generation = GenerationDefaults {
            min_tokens: Some(u32::MAX),
            max_tokens: Some(41),
            temperature: Some(-0.0),
            top_p: Some(0.75),
            top_k: Some(u32::MAX),
            seed: Some(u64::MAX),
            presence_penalty: Some(-1.0),
            frequency_penalty: Some(0.0),
            repetition_penalty: Some(1.25),
        };
        let body = generation_request_body(&generation);
        assert_eq!(
            Value::Object(body.clone()),
            json!({
                "min_tokens": u32::MAX, "temperature": -0.0, "top_p": 0.75,
                "top_k": u32::MAX, "seed": u64::MAX, "presence_penalty": -1.0,
                "frequency_penalty": 0.0, "repetition_penalty": 1.25,
            })
        );
        assert!(body["temperature"].as_f64().unwrap().is_sign_negative());
        assert_eq!(body["seed"].as_u64(), Some(u64::MAX));
        assert!(!body.contains_key("max_tokens"));
    }

    #[test]
    fn generation_projection_preserves_omission_and_explicit_zero() {
        assert!(generation_request_body(&GenerationDefaults::default()).is_empty());
        let generation = GenerationDefaults {
            min_tokens: Some(0),
            temperature: Some(0.0),
            top_p: Some(0.0),
            top_k: Some(0),
            seed: Some(0),
            presence_penalty: Some(0.0),
            frequency_penalty: Some(0.0),
            repetition_penalty: Some(0.0),
            ..GenerationDefaults::default()
        };
        let body = generation_request_body(&generation);
        assert_eq!(body.len(), 8);
        assert!(body.values().all(|value| value.as_f64() == Some(0.0)));
    }

    #[test]
    fn projection_does_not_add_runtime_finite_admission() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let body = generation_request_body(&GenerationDefaults {
                temperature: Some(value),
                top_p: Some(value),
                presence_penalty: Some(value),
                frequency_penalty: Some(value),
                repetition_penalty: Some(value),
                ..GenerationDefaults::default()
            });
            assert_eq!(body.len(), 5);
            assert!(body.values().all(Value::is_null));
        }
    }
}

/// Bounded raw-exchange capture policy for a model binding.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelCapturePolicy {
    /// Retain no raw model exchange.
    None,
    /// Retain only metadata derived by Rust.
    Metadata,
    /// Retain raw exchange only after configured redaction.
    RedactedRaw,
}

impl ModelCapturePolicy {
    fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Metadata => "metadata",
            Self::RedactedRaw => "redacted_raw",
        }
    }
}

/// One header whose runtime value is resolved from a logical secret identifier.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HeaderSecretRef {
    /// Canonical lowercase HTTP header name.
    pub header: String,
    /// Logical secret identifier; package bytes never include its value.
    pub secret: ModelSecretId,
}

/// Complete immutable selection for one Rust-owned model binding.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelBindingSpec {
    /// Binding identifier referenced by graph model nodes.
    pub id: ModelBindingId,
    /// Authored endpoint profile identifier.
    pub endpoint_profile_id: String,
    /// Registered endpoint factory identifier.
    pub endpoint_factory_id: EndpointId,
    /// Registered transport factory identifier.
    pub transport_factory_id: String,
    /// Provider-local model identifier.
    pub model: String,
    /// Ordered provider endpoint origins.
    pub urls: Vec<String>,
    /// Whether this binding requests streaming responses.
    pub streaming: bool,
    /// Pinned tokenizer policy.
    pub tokenizer: TokenizerBindingSpec,
    /// Header names paired with logical secret identifiers.
    pub authentication: Vec<HeaderSecretRef>,
    /// Finite generation defaults.
    pub generation: GenerationDefaults,
    /// Number of pre-send connection retries.
    pub max_connect_retries: u32,
    /// Positive request deadline in milliseconds.
    pub request_timeout_ms: NonZeroU64,
    /// Bounded raw-exchange capture policy.
    pub capture: ModelCapturePolicy,
}

impl ModelBindingSpec {
    /// Computes the immutable identity of every runtime-relevant binding field.
    pub fn identity_digest(&self) -> ArtifactDigest {
        let mut material = Vec::new();
        append_identity_field(
            &mut material,
            "native-graph-model-identity.domain",
            b"aiperf-native-graph-model-v1",
        );
        append_model_binding_identity(&mut material, self);
        ArtifactDigest::from_bytes(&material)
    }

    /// Borrows the registered endpoint factory identifier.
    pub fn endpoint_factory_id(&self) -> &EndpointId {
        &self.endpoint_factory_id
    }

    /// Borrows the registered transport factory identifier.
    pub fn transport_factory_id(&self) -> &str {
        &self.transport_factory_id
    }

    /// Borrows the logical authentication references.
    pub fn authentication(&self) -> &[HeaderSecretRef] {
        &self.authentication
    }
}

/// Exact supervised adapter manifest entry retained by a NativeGraph package.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AdapterSpec {
    /// Adapter identifier.
    pub id: AdapterId,
    /// Adapter responsibility.
    pub role: AdapterRole,
    /// Exact argv used to launch the adapter.
    pub argv: Vec<String>,
    /// Relative path to the adapter executable source.
    pub executable: String,
    /// Explicitly selected adapter configuration files.
    pub config: Vec<String>,
    /// Explicitly selected adapter policy files.
    pub policy: Vec<String>,
}

impl AdapterSpec {
    /// Derives the immutable image-resident launch argv from sealed source provenance.
    ///
    /// Package manifests retain source-relative paths for acquisition and identity. Docker
    /// adapters execute from the task image, where `environment/` is the image build root and
    /// all other selected package paths are rooted at `/`.
    pub fn container_argv(&self) -> Vec<String> {
        let mut argv = self.argv.clone();
        if let Some(first) = argv.first_mut() {
            *first = self.executable.strip_prefix("environment/").map_or_else(
                || format!("/{}", self.executable),
                |path| format!("/environment/{path}"),
            );
        }
        argv
    }
}

/// Immutable graph program bytes selected from the acquired package snapshot.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NativeGraphProgramSource {
    path: String,
    bytes: Arc<[u8]>,
    digest: ArtifactDigest,
}

impl NativeGraphProgramSource {
    /// Retains validated program bytes; the identity digest is computed from
    /// those bytes here, and the path must already be in canonical
    /// package-relative form, so the stored identity always matches the
    /// stored bytes.
    pub fn new(path: String, bytes: Arc<[u8]>) -> Result<Self, HarborImportError> {
        let path = canonical_relative_path("native_graph.program", path)?;
        Ok(Self {
            path,
            digest: ArtifactDigest::from_bytes(&bytes),
            bytes,
        })
    }

    /// Returns the canonical package-relative program path.
    pub fn path(&self) -> &str {
        &self.path
    }

    /// Returns the exact validated program bytes retained from the package snapshot.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Returns the digest of the retained program bytes.
    pub fn digest(&self) -> &ArtifactDigest {
        &self.digest
    }
}

/// Immutable schema-1.1 NativeGraph package plan.
#[derive(Clone, Debug, PartialEq)]
pub struct NativeGraphPackagePlan {
    profile: NativeGraphProfile,
    program: Option<NativeGraphProgramSource>,
    model_bindings: Vec<ModelBindingSpec>,
    adapters: Vec<AdapterSpec>,
    driver: Option<AdapterId>,
    external_driver_factory_id: Option<ExternalDriverFactoryId>,
    executable_source_digest: ArtifactDigest,
}

impl Eq for NativeGraphPackagePlan {}

impl NativeGraphPackagePlan {
    /// Returns the selected execution profile.
    pub const fn profile(&self) -> NativeGraphProfile {
        self.profile
    }

    /// Returns the graph program digest when Rust owns graph traversal.
    pub fn program(&self) -> Option<&ArtifactDigest> {
        self.program.as_ref().map(NativeGraphProgramSource::digest)
    }

    /// Returns the validated graph program snapshot when Rust owns graph traversal.
    pub fn program_source(&self) -> Option<&NativeGraphProgramSource> {
        self.program.as_ref()
    }

    /// Returns the complete ordered model-binding table.
    pub fn model_bindings(&self) -> &[ModelBindingSpec] {
        &self.model_bindings
    }

    /// Returns the complete ordered adapter table.
    pub fn adapters(&self) -> &[AdapterSpec] {
        &self.adapters
    }

    /// Returns the explicit external driver when selected.
    pub fn driver(&self) -> Option<&AdapterId> {
        self.driver.as_ref()
    }

    /// Returns the immutable adapter selected to drive an externally driven trial.
    pub fn driver_adapter(&self) -> Option<&AdapterSpec> {
        let driver = self.driver.as_ref()?;
        self.adapters.iter().find(|adapter| adapter.id == *driver)
    }

    /// Returns the exact external factory selected by an external package.
    pub fn external_driver_factory_id(&self) -> Option<&ExternalDriverFactoryId> {
        self.external_driver_factory_id.as_ref()
    }

    /// Returns the executable-source projection retained by the package.
    pub fn executable_source_digest(&self) -> &ArtifactDigest {
        &self.executable_source_digest
    }

    /// Appends every execution-relevant package field to the identity material.
    pub fn append_identity_material(&self, material: &mut Vec<u8>) {
        append_identity_field(
            material,
            "native-graph-package.profile",
            self.profile.as_str().as_bytes(),
        );
        append_optional_digest(
            material,
            "native-graph-package.program",
            self.program.as_ref().map(NativeGraphProgramSource::digest),
        );
        append_identity_field(
            material,
            "native-graph-package.model-binding-count",
            &(self.model_bindings.len() as u64).to_le_bytes(),
        );
        for binding in &self.model_bindings {
            append_model_binding_identity(material, binding);
        }
        append_identity_field(
            material,
            "native-graph-package.adapter-count",
            &(self.adapters.len() as u64).to_le_bytes(),
        );
        for adapter in &self.adapters {
            append_adapter_identity(material, adapter);
        }
        append_optional_id(
            material,
            "native-graph-package.driver",
            self.driver.as_ref().map(AdapterId::as_str),
        );
        if let Some(factory_id) = &self.external_driver_factory_id {
            append_identity_field(
                material,
                "native-graph-package.external-driver-factory-id",
                factory_id.as_str().as_bytes(),
            );
        }
        append_identity_field(
            material,
            "native-graph-package.executable-source-digest",
            self.executable_source_digest.as_str().as_bytes(),
        );
    }
}

/// Parsed NativeGraph package data awaiting its complete source projection.
pub struct NativeGraphPackageDraft {
    profile: NativeGraphProfile,
    program: Option<NativeGraphProgramSource>,
    model_bindings: Vec<ModelBindingSpec>,
    adapters: Vec<AdapterSpec>,
    driver: Option<AdapterId>,
    external_driver_factory_id: Option<ExternalDriverFactoryId>,
    executable_source_paths: BTreeSet<String>,
}

impl NativeGraphPackageDraft {
    /// Assembles a draft from resolved manifest parts and the selected
    /// executable source paths, enforcing the profile's structural contract:
    /// a native graph carries a program and at least one model binding and no
    /// external driver, while an externally driven package declares exactly
    /// one driver adapter with a factory and no program or bindings.
    pub fn from_resolved_parts(
        profile: NativeGraphProfile,
        program: Option<NativeGraphProgramSource>,
        model_bindings: Vec<ModelBindingSpec>,
        adapters: Vec<AdapterSpec>,
        driver: Option<AdapterId>,
        external_driver_factory_id: Option<ExternalDriverFactoryId>,
        executable_source_paths: BTreeSet<String>,
    ) -> Result<Self, HarborImportError> {
        // The pure adapter invariants the manifest resolver enforces: sealing
        // must not admit an adapter the resolver would have refused. The
        // acquired-file existence checks stay with the importer — they need
        // the source snapshot, which a pure constructor does not hold.
        let mut adapter_ids = BTreeSet::new();
        for adapter in &adapters {
            if !adapter_ids.insert(&adapter.id) {
                return invalid("adapter id is duplicated");
            }
            if adapter.argv.is_empty()
                || adapter
                    .argv
                    .iter()
                    .any(|argument| argument.trim().is_empty())
            {
                return invalid("adapter.argv must be a nonempty argv");
            }
            canonical_relative_path("adapter.executable", adapter.executable.clone())?;
            if adapter.argv.first() != Some(&adapter.executable) {
                return invalid("adapter.argv must start with adapter.executable");
            }
            for (field, paths) in [
                ("adapter.config", &adapter.config),
                ("adapter.policy", &adapter.policy),
            ] {
                let mut selected = BTreeSet::new();
                for path in paths {
                    canonical_relative_path(field, path.clone())?;
                    if !selected.insert(path) {
                        return invalid(&format!("{field} contains a duplicate path"));
                    }
                }
            }
        }
        match profile {
            NativeGraphProfile::NativeGraph => {
                if driver.is_some() || external_driver_factory_id.is_some() {
                    return invalid(
                        "native_graph profile must not declare an external driver or external driver factory",
                    );
                }
                if adapters
                    .iter()
                    .any(|adapter| adapter.role == AdapterRole::Driver)
                {
                    return invalid("native_graph profile must not declare a driver adapter");
                }
                if program.is_none() {
                    return invalid("native_graph profile requires a graph program");
                }
                if model_bindings.is_empty() {
                    return invalid("native_graph profile requires at least one model binding");
                }
            }
            NativeGraphProfile::ExternallyDriven => {
                if program.is_some() || !model_bindings.is_empty() {
                    return invalid(
                        "externally_driven profile must not declare a graph program or model bindings",
                    );
                }
                if driver.is_none() {
                    return invalid("externally_driven profile requires native_graph.driver");
                }
                if external_driver_factory_id.is_none() {
                    return invalid(
                        "externally_driven profile requires native_graph.external_driver_factory_id",
                    );
                }
                if adapters.len() != 1
                    || adapters[0].role != AdapterRole::Driver
                    || Some(&adapters[0].id) != driver.as_ref()
                {
                    return invalid(
                        "externally_driven profile requires exactly one declared driver adapter",
                    );
                }
            }
        }
        Ok(Self {
            profile,
            program,
            model_bindings,
            adapters,
            driver,
            external_driver_factory_id,
            executable_source_paths,
        })
    }

    /// Borrows every exact source path needed for NativeGraph execution.
    pub fn executable_source_paths(&self) -> impl Iterator<Item = &str> {
        self.executable_source_paths.iter().map(String::as_str)
    }

    /// Attaches the complete package executable projection after task planning.
    pub fn into_plan(self, executable_source_digest: ArtifactDigest) -> NativeGraphPackagePlan {
        NativeGraphPackagePlan {
            profile: self.profile,
            program: self.program,
            model_bindings: self.model_bindings,
            adapters: self.adapters,
            driver: self.driver,
            external_driver_factory_id: self.external_driver_factory_id,
            executable_source_digest,
        }
    }
}

/// Strict authored model-binding row; resolved by [`resolve_model_bindings`].
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelBindingDto {
    id: ModelBindingId,
    endpoint_profile_id: String,
    endpoint_factory_id: EndpointId,
    transport_factory_id: String,
    model: String,
    urls: Vec<String>,
    streaming: bool,
    tokenizer: TokenizerBindingDto,
    #[serde(default)]
    authentication: Vec<HeaderSecretRefDto>,
    generation: GenerationDefaultsDto,
    #[serde(default)]
    max_connect_retries: u32,
    request_timeout_ms: NonZeroU64,
    capture: ModelCapturePolicy,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct TokenizerBindingDto {
    #[serde(rename = "type")]
    kind: TokenizerKind,
    name: Option<String>,
    revision: Option<String>,
    url: Option<String>,
    #[serde(default)]
    apply_chat_template: bool,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum TokenizerKind {
    Local,
    Server,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct HeaderSecretRefDto {
    header: String,
    secret: ModelSecretId,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GenerationDefaultsDto {
    temperature: Option<f64>,
    top_p: Option<f64>,
    top_k: Option<u32>,
    max_tokens: Option<u32>,
    min_tokens: Option<u32>,
    seed: Option<u64>,
    presence_penalty: Option<f64>,
    frequency_penalty: Option<f64>,
    repetition_penalty: Option<f64>,
}

/// Resolves strict authored model-binding rows into immutable binding specs.
pub fn resolve_model_bindings(
    bindings: Vec<ModelBindingDto>,
) -> Result<Vec<ModelBindingSpec>, HarborImportError> {
    let mut ids = BTreeSet::new();
    let mut resolved = Vec::with_capacity(bindings.len());
    for binding in bindings {
        if !ids.insert(binding.id.clone()) {
            return invalid("model binding id is duplicated");
        }
        let endpoint_profile_id = required_text(
            "model_binding.endpoint_profile_id",
            binding.endpoint_profile_id,
        )?;
        let transport_factory_id = required_text(
            "model_binding.transport_factory_id",
            binding.transport_factory_id,
        )?;
        let model = required_text("model_binding.model", binding.model)?;
        if binding.urls.is_empty() {
            return invalid("model_binding.urls must not be empty");
        }
        let urls = binding
            .urls
            .into_iter()
            .map(|url| validate_http_url("model_binding.urls", url))
            .collect::<Result<Vec<_>, _>>()?;
        let tokenizer = resolve_tokenizer(binding.tokenizer)?;
        let authentication = resolve_authentication(binding.authentication)?;
        let generation = resolve_generation(binding.generation)?;
        resolved.push(ModelBindingSpec {
            id: binding.id,
            endpoint_profile_id,
            endpoint_factory_id: binding.endpoint_factory_id,
            transport_factory_id,
            model,
            urls,
            streaming: binding.streaming,
            tokenizer,
            authentication,
            generation,
            max_connect_retries: binding.max_connect_retries,
            request_timeout_ms: binding.request_timeout_ms,
            capture: binding.capture,
        });
    }
    Ok(resolved)
}

fn resolve_tokenizer(dto: TokenizerBindingDto) -> Result<TokenizerBindingSpec, HarborImportError> {
    match dto.kind {
        TokenizerKind::Local => {
            if dto.url.is_some() {
                return invalid("local tokenizer must not declare url");
            }
            Ok(TokenizerBindingSpec::Local {
                name: required_text(
                    "tokenizer.name",
                    dto.name.ok_or_else(|| missing("tokenizer.name"))?,
                )?,
                revision: required_text(
                    "tokenizer.revision",
                    dto.revision.ok_or_else(|| missing("tokenizer.revision"))?,
                )?,
                apply_chat_template: dto.apply_chat_template,
            })
        }
        TokenizerKind::Server => {
            if dto.name.is_some() || dto.revision.is_some() {
                return invalid("server tokenizer must not declare name or revision");
            }
            Ok(TokenizerBindingSpec::Server {
                url: validate_http_url(
                    "tokenizer.url",
                    dto.url.ok_or_else(|| missing("tokenizer.url"))?,
                )?,
                apply_chat_template: dto.apply_chat_template,
            })
        }
    }
}

fn resolve_authentication(
    authentication: Vec<HeaderSecretRefDto>,
) -> Result<Vec<HeaderSecretRef>, HarborImportError> {
    let mut headers = BTreeSet::new();
    let mut resolved = Vec::with_capacity(authentication.len());
    for reference in authentication {
        let header = normalize_header_name(&reference.header)?;
        if !headers.insert(header.clone()) {
            return invalid("model binding authentication header is duplicated");
        }
        resolved.push(HeaderSecretRef {
            header,
            secret: reference.secret,
        });
    }
    Ok(resolved)
}

fn resolve_generation(dto: GenerationDefaultsDto) -> Result<GenerationDefaults, HarborImportError> {
    for (field, value) in [
        ("generation.temperature", dto.temperature),
        ("generation.top_p", dto.top_p),
        ("generation.presence_penalty", dto.presence_penalty),
        ("generation.frequency_penalty", dto.frequency_penalty),
        ("generation.repetition_penalty", dto.repetition_penalty),
    ] {
        if value.is_some_and(|value| !value.is_finite()) {
            return invalid(&format!("{field} must be finite"));
        }
    }
    Ok(GenerationDefaults {
        temperature: dto.temperature,
        top_p: dto.top_p,
        top_k: dto.top_k,
        max_tokens: dto.max_tokens,
        min_tokens: dto.min_tokens,
        seed: dto.seed,
        presence_penalty: dto.presence_penalty,
        frequency_penalty: dto.frequency_penalty,
        repetition_penalty: dto.repetition_penalty,
    })
}

/// Requires a canonical package-relative path: nonempty, not absolute, every
/// segment a normal component, and already in normalized form.
pub fn canonical_relative_path(field: &str, value: String) -> Result<String, HarborImportError> {
    let path = Path::new(&value);
    if value.is_empty()
        || path.is_absolute()
        || path
            .components()
            .any(|component| !matches!(component, Component::Normal(_)))
    {
        return invalid(&format!("{field} must be a canonical relative path"));
    }
    let normalized = path
        .components()
        .filter_map(|component| match component {
            Component::Normal(segment) => Some(segment.to_string_lossy()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("/");
    if value != normalized {
        return invalid(&format!("{field} must be a canonical relative path"));
    }
    Ok(value)
}

fn required_text(field: &str, value: String) -> Result<String, HarborImportError> {
    if value.is_empty() || value.trim() != value {
        return invalid(&format!("{field} must be nonempty and trimmed"));
    }
    Ok(value)
}

fn validate_http_url(field: &str, value: String) -> Result<String, HarborImportError> {
    if value.is_empty() || value.trim() != value {
        return invalid(&format!("{field} must contain nonempty trimmed URLs"));
    }
    let parsed = Url::parse(&value)
        .map_err(|error| HarborImportError::InvalidPackage(format!("{field}: {error}")))?;
    if !matches!(parsed.scheme(), "http" | "https") || parsed.host_str().is_none() {
        return invalid(&format!("{field} must contain absolute HTTP URLs"));
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return invalid(&format!("{field} must not contain URL userinfo"));
    }
    if parsed.query().is_some() || parsed.fragment().is_some() {
        return invalid(&format!("{field} must not contain URL query or fragment"));
    }
    Ok(value)
}

fn normalize_header_name(value: &str) -> Result<String, HarborImportError> {
    if value.is_empty()
        || value.trim() != value
        || !value.bytes().all(|byte| {
            byte.is_ascii_alphanumeric()
                || matches!(
                    byte,
                    b'!' | b'#'
                        | b'$'
                        | b'%'
                        | b'&'
                        | b'\''
                        | b'*'
                        | b'+'
                        | b'-'
                        | b'.'
                        | b'^'
                        | b'_'
                        | b'`'
                        | b'|'
                        | b'~'
                )
        })
    {
        return invalid("authentication.header must be an HTTP token");
    }
    Ok(value.to_ascii_lowercase())
}

fn append_model_binding_identity(material: &mut Vec<u8>, binding: &ModelBindingSpec) {
    append_identity_field(
        material,
        "native-graph-model.id",
        binding.id.as_str().as_bytes(),
    );
    append_identity_field(
        material,
        "native-graph-model.endpoint-profile-id",
        binding.endpoint_profile_id.as_bytes(),
    );
    append_identity_field(
        material,
        "native-graph-model.endpoint-factory-id",
        binding.endpoint_factory_id.as_str().as_bytes(),
    );
    append_identity_field(
        material,
        "native-graph-model.transport-factory-id",
        binding.transport_factory_id.as_bytes(),
    );
    append_identity_field(
        material,
        "native-graph-model.model",
        binding.model.as_bytes(),
    );
    append_identity_field(
        material,
        "native-graph-model.url-count",
        &(binding.urls.len() as u64).to_le_bytes(),
    );
    for url in &binding.urls {
        append_identity_field(material, "native-graph-model.url", url.as_bytes());
    }
    append_identity_field(
        material,
        "native-graph-model.streaming",
        &[u8::from(binding.streaming)],
    );
    append_tokenizer_identity(material, &binding.tokenizer);
    append_identity_field(
        material,
        "native-graph-model.authentication-count",
        &(binding.authentication.len() as u64).to_le_bytes(),
    );
    for authentication in &binding.authentication {
        append_identity_field(
            material,
            "native-graph-model.authentication-header",
            authentication.header.as_bytes(),
        );
        append_identity_field(
            material,
            "native-graph-model.authentication-secret-id",
            authentication.secret.as_str().as_bytes(),
        );
    }
    append_generation_identity(material, &binding.generation);
    append_identity_field(
        material,
        "native-graph-model.max-connect-retries",
        &binding.max_connect_retries.to_le_bytes(),
    );
    append_identity_field(
        material,
        "native-graph-model.request-timeout-ms",
        &binding.request_timeout_ms.get().to_le_bytes(),
    );
    append_identity_field(
        material,
        "native-graph-model.capture",
        binding.capture.as_str().as_bytes(),
    );
}

fn append_tokenizer_identity(material: &mut Vec<u8>, tokenizer: &TokenizerBindingSpec) {
    match tokenizer {
        TokenizerBindingSpec::Local {
            name,
            revision,
            apply_chat_template,
        } => {
            append_identity_field(material, "native-graph-tokenizer.type", b"local");
            append_identity_field(material, "native-graph-tokenizer.name", name.as_bytes());
            append_identity_field(
                material,
                "native-graph-tokenizer.revision",
                revision.as_bytes(),
            );
            append_identity_field(
                material,
                "native-graph-tokenizer.apply-chat-template",
                &[u8::from(*apply_chat_template)],
            );
        }
        TokenizerBindingSpec::Server {
            url,
            apply_chat_template,
        } => {
            append_identity_field(material, "native-graph-tokenizer.type", b"server");
            append_identity_field(material, "native-graph-tokenizer.url", url.as_bytes());
            append_identity_field(
                material,
                "native-graph-tokenizer.apply-chat-template",
                &[u8::from(*apply_chat_template)],
            );
        }
    }
}

fn append_generation_identity(material: &mut Vec<u8>, generation: &GenerationDefaults) {
    append_optional_f64(
        material,
        "native-graph-generation.temperature",
        generation.temperature,
    );
    append_optional_f64(material, "native-graph-generation.top-p", generation.top_p);
    append_optional_u32(material, "native-graph-generation.top-k", generation.top_k);
    append_optional_u32(
        material,
        "native-graph-generation.max-tokens",
        generation.max_tokens,
    );
    append_optional_u32(
        material,
        "native-graph-generation.min-tokens",
        generation.min_tokens,
    );
    append_optional_u64(material, "native-graph-generation.seed", generation.seed);
    append_optional_f64(
        material,
        "native-graph-generation.presence-penalty",
        generation.presence_penalty,
    );
    append_optional_f64(
        material,
        "native-graph-generation.frequency-penalty",
        generation.frequency_penalty,
    );
    append_optional_f64(
        material,
        "native-graph-generation.repetition-penalty",
        generation.repetition_penalty,
    );
}

fn append_adapter_identity(material: &mut Vec<u8>, adapter: &AdapterSpec) {
    append_identity_field(
        material,
        "native-graph-adapter.id",
        adapter.id.as_str().as_bytes(),
    );
    append_identity_field(
        material,
        "native-graph-adapter.role",
        adapter.role.as_str().as_bytes(),
    );
    append_identity_field(
        material,
        "native-graph-adapter.argv-count",
        &(adapter.argv.len() as u64).to_le_bytes(),
    );
    for argument in &adapter.argv {
        append_identity_field(material, "native-graph-adapter.argv", argument.as_bytes());
    }
    append_identity_field(
        material,
        "native-graph-adapter.executable",
        adapter.executable.as_bytes(),
    );
    append_path_list_identity(material, "native-graph-adapter.config", &adapter.config);
    append_path_list_identity(material, "native-graph-adapter.policy", &adapter.policy);
}

fn append_path_list_identity(material: &mut Vec<u8>, field: &str, paths: &[String]) {
    append_identity_field(
        material,
        &format!("{field}-count"),
        &(paths.len() as u64).to_le_bytes(),
    );
    for path in paths {
        append_identity_field(material, field, path.as_bytes());
    }
}

fn append_optional_digest(material: &mut Vec<u8>, field: &str, digest: Option<&ArtifactDigest>) {
    append_identity_field(
        material,
        &format!("{field}-present"),
        &[u8::from(digest.is_some())],
    );
    if let Some(digest) = digest {
        append_identity_field(material, field, digest.as_str().as_bytes());
    }
}

fn append_optional_id(material: &mut Vec<u8>, field: &str, value: Option<&str>) {
    append_identity_field(
        material,
        &format!("{field}-present"),
        &[u8::from(value.is_some())],
    );
    if let Some(value) = value {
        append_identity_field(material, field, value.as_bytes());
    }
}

fn append_optional_f64(material: &mut Vec<u8>, field: &str, value: Option<f64>) {
    append_identity_field(
        material,
        &format!("{field}-present"),
        &[u8::from(value.is_some())],
    );
    if let Some(value) = value {
        append_identity_field(material, field, &value.to_bits().to_le_bytes());
    }
}

fn append_optional_u32(material: &mut Vec<u8>, field: &str, value: Option<u32>) {
    append_identity_field(
        material,
        &format!("{field}-present"),
        &[u8::from(value.is_some())],
    );
    if let Some(value) = value {
        append_identity_field(material, field, &value.to_le_bytes());
    }
}

fn append_optional_u64(material: &mut Vec<u8>, field: &str, value: Option<u64>) {
    append_identity_field(
        material,
        &format!("{field}-present"),
        &[u8::from(value.is_some())],
    );
    if let Some(value) = value {
        append_identity_field(material, field, &value.to_le_bytes());
    }
}

/// The invalid-package error for a missing required manifest field.
pub fn missing(field: &str) -> HarborImportError {
    HarborImportError::InvalidPackage(format!("{field} is required"))
}

/// The invalid-package refusal for a manifest rule violation.
pub fn invalid<T>(message: &str) -> Result<T, HarborImportError> {
    Err(HarborImportError::InvalidPackage(message.to_owned()))
}
