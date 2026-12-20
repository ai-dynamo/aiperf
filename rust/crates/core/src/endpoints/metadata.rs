// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Static endpoint capability metadata.

use serde::{Deserialize, Serialize};

use crate::registry::registry_option::CanonicalOptionId;
use crate::registry::registry_option::Capability;
use crate::registry::registry_option::CapabilityRequirement;
use crate::registry::registry_option::CapabilityValueId;
use crate::registry::registry_option::ConstraintSubject;
use crate::registry::registry_option::RegistryCapabilityProjection;
use crate::registry::registry_option::RegistryCategory;
use crate::registry::registry_option::RegistryComponentId;
use crate::registry::registry_option::RegistryConstraintSet;
use crate::registry::registry_option::RegistryProjectionError;
use crate::registry::registry_option::RegistryRuleId;
use crate::registry::registry_option::RegistrySubject;

/// Stable input/output modality advertised by an endpoint descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Modality {
    /// Natural-language text.
    Text,
    /// Token-stream output.
    Tokens,
    /// Image input or output.
    Image,
    /// Audio input or output.
    Audio,
    /// Video input or output.
    Video,
    /// Dense vector output.
    Embeddings,
    /// Ranked result output.
    Rankings,
}

/// How exact token IDs participate in a conversation's request context.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenContextPolicy {
    /// The endpoint does not impose a token-native context policy.
    None,
    /// Each request contains one independent authored token array.
    Independent,
    /// Each request replays authored IDs and captured assistant token IDs.
    CumulativeCaptured,
}

/// Declarative endpoint facts published by the runner capability catalog.
///
/// Conditional validation and request/response behavior deliberately remain on
/// [`crate::endpoints::EndpointFactory`] and [`crate::endpoints::PreparedEndpoint`]; this descriptor
/// is not a metadata-driven behavior language.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct EndpointDescriptor {
    /// Canonical open endpoint identifier.
    pub id: &'static str,
    /// Accepted compatibility spellings, never advertised as separate entries.
    pub aliases: &'static [&'static str],
    /// Concise human-readable description.
    pub description: &'static str,
    /// Default endpoint path, if any.
    pub endpoint_path: Option<&'static str>,
    /// Streaming endpoint path override, if any.
    pub streaming_path: Option<&'static str>,
    /// Whether streaming is supported.
    pub supports_streaming: bool,
    /// Whether output tokens are produced.
    pub produces_tokens: bool,
    /// Whether input tokenization is enabled.
    pub tokenizes_input: bool,
    /// Whether every dataset turn must carry validated exact input token IDs.
    ///
    /// This capability is consumed during dataset composition and validation;
    /// request formatters therefore receive typed IDs and never re-parse an
    /// arbitrary JSON array on the dispatch path.
    pub requires_raw_token_ids: bool,
    /// How token-native turns contribute to one request's input context.
    pub token_context_policy: TokenContextPolicy,
    /// Whether multipart form data is required.
    pub requires_form_data: bool,
    /// Whether submit/poll lifecycle is required.
    pub requires_polling: bool,
    /// Whether media must be inlined before dispatch.
    pub requires_inline_media: bool,
    /// Supported input modalities.
    pub input_modalities: &'static [Modality],
    /// Produced output modalities.
    pub output_modalities: &'static [Modality],
    /// Metrics group title.
    pub metrics_title: &'static str,
    /// Presentation service kind.
    pub service_kind: &'static str,
    /// Whether this endpoint carries a conversation-level system message.
    #[serde(skip)]
    pub consumes_system_message: bool,
    /// Whether this endpoint accepts cache-busting request mutation.
    #[serde(skip)]
    pub supports_cache_bust: bool,
    /// Whether this endpoint is a test-only fixture. Test-only endpoints stay
    /// registered and validatable, but the option-capability inventory
    /// excludes them from user-facing composed-provider listings (`--help`
    /// and the generated CLI options reference).
    #[serde(skip)]
    pub test_only: bool,
}

/// Protocol-v1 source-compatible name for the open endpoint-kind ID.
pub type EndpointType = crate::endpoints::type_id::EndpointTypeId;

impl EndpointDescriptor {
    /// Return the endpoint category's semantic option constraints exactly once.
    pub fn option_constraints() -> Result<RegistryConstraintSet, RegistryProjectionError> {
        endpoint_option_constraints()
    }

    /// Whether this endpoint emits a conversation-level system message on the wire.
    pub const fn consumes_system_message(self) -> bool {
        self.consumes_system_message
    }

    /// Project this descriptor's capability facts.
    ///
    /// Facts come only from this descriptor, so aliases and endpoint-ID
    /// allowlists cannot influence compatibility.
    #[expect(
        clippy::expect_used,
        reason = "invariant: frozen endpoint descriptor IDs are canonical literals checked by the registry unit tests"
    )]
    pub fn option_capability_projection(self) -> RegistryCapabilityProjection {
        let mut capabilities = Vec::new();
        if self.supports_cache_bust {
            capabilities.push(Capability::CacheBust);
        }
        if self.supports_streaming {
            capabilities.push(Capability::Streaming);
        }
        if self.consumes_system_message {
            capabilities.push(Capability::SystemMessage);
        }
        if self.requires_raw_token_ids {
            capabilities.push(Capability::RawTokenIds);
        }
        // The same two flags `endpoint_needs_tokenizer`
        // (`aiperf_engine::runtime::online_execution`) reads to decide
        // whether the authored tokenizer is resolved or replaced by the
        // built-in placeholder. Projecting them here keeps the option rule and
        // the runtime drop decision on one predicate.
        if self.tokenizes_input || self.produces_tokens {
            capabilities.push(Capability::Tokenizer);
        }
        capabilities.extend(
            self.input_modalities
                .iter()
                .copied()
                .map(|modality| Capability::InputModality(modality.capability_value())),
        );
        capabilities.extend(
            self.output_modalities
                .iter()
                .copied()
                .map(|modality| Capability::OutputModality(modality.capability_value())),
        );

        RegistryCapabilityProjection::new(
            RegistrySubject::new(
                RegistryCategory::Endpoint,
                RegistryComponentId::new(self.id)
                    .expect("frozen endpoint descriptor has a canonical ID"),
            ),
            capabilities,
        )
    }
}

/// Return the endpoint category's semantic option constraints exactly once.
pub fn endpoint_option_constraints() -> Result<RegistryConstraintSet, RegistryProjectionError> {
    let subject = ConstraintSubject::Selected(RegistryCategory::Endpoint);
    RegistryConstraintSet::new(
        RegistryCategory::Endpoint,
        vec![
            crate::registry::registry_option::OptionConstraint::requires_when_present(
                canonical_option("dataset.cache_bust"),
                subject,
                CapabilityRequirement::CacheBust,
                registry_rule("endpoint.cache_bust.v1"),
            ),
            crate::registry::registry_option::OptionConstraint::requires_when_present(
                canonical_option("dataset.system_prompt"),
                subject,
                CapabilityRequirement::SystemMessage,
                registry_rule("endpoint.system_message.v1"),
            ),
            // An authored `tokenizer:` block (or `--tokenizer*` flag) on an
            // endpoint that neither tokenizes input nor reports token counts
            // would be discarded by the runtime, so the run would silently
            // measure with the built-in placeholder instead of the authored
            // policy. The oracle refuses the same combination
            // (`reject_tokenizer_options_on_non_tokenizing_endpoint`).
            crate::registry::registry_option::OptionConstraint::requires_when_present(
                canonical_option("tokenizer.name"),
                subject,
                CapabilityRequirement::Tokenizer,
                registry_rule("endpoint.tokenizer.v1"),
            ),
            crate::registry::registry_option::OptionConstraint::requires_matching_value(
                canonical_option("dataset.input_modality"),
                subject,
                CapabilityRequirement::InputModality,
                registry_rule("endpoint.input_modality.v1"),
            ),
            crate::registry::registry_option::OptionConstraint::requires_matching_value(
                canonical_option("workload.output_modality"),
                subject,
                CapabilityRequirement::OutputModality,
                registry_rule("endpoint.output_modality.v1"),
            ),
        ],
    )
}

impl Modality {
    #[expect(
        clippy::expect_used,
        reason = "invariant: modality IDs are canonical literals"
    )]
    fn capability_value(self) -> CapabilityValueId {
        let value = match self {
            Self::Text => "text",
            Self::Tokens => "tokens",
            Self::Image => "image",
            Self::Audio => "audio",
            Self::Video => "video",
            Self::Embeddings => "embeddings",
            Self::Rankings => "rankings",
        };
        CapabilityValueId::new(value).expect("modality IDs are canonical")
    }
}

#[expect(
    clippy::expect_used,
    reason = "invariant: callers pass canonical endpoint option literals"
)]
fn canonical_option(value: &'static str) -> CanonicalOptionId {
    CanonicalOptionId::new(value).expect("endpoint option IDs are canonical")
}

#[expect(
    clippy::expect_used,
    reason = "invariant: callers pass canonical endpoint rule literals"
)]
fn registry_rule(value: &'static str) -> RegistryRuleId {
    RegistryRuleId::new(value).expect("endpoint rule IDs are canonical")
}

#[cfg(test)]
mod tests {
    use super::{EndpointDescriptor, EndpointType, TokenContextPolicy};
    use crate::registry::EndpointId;
    use crate::registry::registry_option::Capability;
    use crate::registry::registry_option::CapabilityRequirement;
    use crate::registry::registry_option::ConstraintPredicate;
    use crate::registry::registry_option::RegistryCategory;

    use crate::endpoints::{EndpointRegistry, RawEndpointConfig};

    #[test]
    fn token_context_policy_distinguishes_native_token_endpoints() {
        let registry = EndpointRegistry::builtin().expect("built-in endpoints register");
        let vllm = registry
            .prepare(
                &EndpointId::new("vllm_generate").expect("valid endpoint ID"),
                RawEndpointConfig::default(),
            )
            .expect("vLLM endpoint prepares");
        let chat = registry
            .prepare(
                &EndpointId::new("chat").expect("valid endpoint ID"),
                RawEndpointConfig::default(),
            )
            .expect("chat endpoint prepares");

        assert_eq!(
            vllm.descriptor().token_context_policy,
            TokenContextPolicy::Independent
        );
        assert_eq!(
            chat.descriptor().token_context_policy,
            TokenContextPolicy::None
        );
    }

    #[test]
    fn audio_transcription_is_a_registered_legacy_type() {
        assert_eq!(
            EndpointType::from_canonical_id("audio_transcription"),
            Some(EndpointType::AudioTranscription)
        );
    }

    #[test]
    fn endpoint_projection_is_rule_driven_and_uses_descriptor_capabilities() {
        let registry = EndpointRegistry::builtin().expect("built-in endpoints register");
        let chat = registry
            .descriptors()
            .find(|descriptor| descriptor.id == "chat")
            .expect("chat descriptor");
        let projection = chat.option_capability_projection();
        let constraints = EndpointDescriptor::option_constraints().unwrap();

        assert_eq!(projection.subject().category(), RegistryCategory::Endpoint);
        assert_eq!(projection.subject().component_id().as_str(), "chat");
        assert!(projection.capabilities().contains(&Capability::CacheBust));
        assert!(projection.capabilities().contains(&Capability::Streaming));
        assert!(
            projection
                .capabilities()
                .contains(&Capability::SystemMessage)
        );
        assert!(
            projection
                .capabilities()
                .contains(&Capability::InputModality("text".parse().unwrap()))
        );
        assert!(constraints.constraints().iter().any(|constraint| {
            constraint.requirement() == CapabilityRequirement::CacheBust
                && constraint.predicate() == ConstraintPredicate::OptionPresent
        }));
    }

    /// The tokenizer capability is projected from the two token flags, and the
    /// `tokenizer.name` option constraint is declared against it.
    ///
    /// The agreement with the runtime's own drop predicate is asserted where
    /// that predicate lives
    /// (`the_tokenizer_capability_is_the_runtime_drop_predicate`,
    /// the engine's `online_execution` tests); restating it here
    /// would keep passing if the runtime predicate changed.
    #[test]
    fn tokenizer_capability_is_projected_from_the_token_flags() {
        let registry = EndpointRegistry::builtin().expect("built-in endpoints register");
        let descriptor = |id: &str| {
            registry
                .descriptors()
                .find(|descriptor| descriptor.id == id)
                .unwrap_or_else(|| panic!("{id} descriptor"))
        };
        let projected = |id: &str| {
            descriptor(id)
                .option_capability_projection()
                .capabilities()
                .contains(&Capability::Tokenizer)
        };

        // Neither tokenizes input nor produces tokens.
        let image_retrieval = descriptor("image_retrieval");
        assert!(!image_retrieval.tokenizes_input && !image_retrieval.produces_tokens);
        assert!(!projected("image_retrieval"));

        // Tokenizes input only.
        let embeddings = descriptor("embeddings");
        assert!(embeddings.tokenizes_input && !embeddings.produces_tokens);
        assert!(projected("embeddings"));

        // Produces tokens only.
        let vllm_generate = descriptor("vllm_generate");
        assert!(!vllm_generate.tokenizes_input && vllm_generate.produces_tokens);
        assert!(projected("vllm_generate"));

        assert!(
            EndpointDescriptor::option_constraints()
                .unwrap()
                .constraints()
                .iter()
                .any(|constraint| {
                    constraint.option().as_str() == "tokenizer.name"
                        && constraint.requirement() == CapabilityRequirement::Tokenizer
                        && constraint.predicate() == ConstraintPredicate::OptionPresent
                })
        );
    }
}
