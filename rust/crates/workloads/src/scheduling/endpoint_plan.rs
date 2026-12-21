// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The canonical endpoint plan of one resolved run and its default-profile lookup.

use aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2;
use aiperf_core::model::metrics::capabilities::Capabilities;
use aiperf_core::protocol::protocol_dto::PhaseSpec;
use anyhow::{Result, anyhow};
use std::sync::Arc;

/// Endpoint preparation selected by the source protocol.
#[derive(Clone)]
pub enum CanonicalEndpointPlan {
    /// Protocol-v2 open endpoint profiles.
    Prepared(Arc<Vec<ValidatedEndpointProfileV2>>),
}

impl CanonicalEndpointPlan {
    pub fn default_urls(&self) -> Result<&[String]> {
        let Self::Prepared(profiles) = self;
        Ok(&default_prepared_endpoint_profile(profiles)?.config.urls)
    }

    /// Server-token-count policy of the primary (default) endpoint, used for
    /// run-level tokenizer-free input accounting. Uses the default endpoint's
    /// `use_server_token_count`; falls back to `false` when no
    /// default profile resolves.
    pub fn use_server_token_count(&self) -> bool {
        let Self::Prepared(profiles) = self;
        default_prepared_endpoint_profile(profiles)
            .map(|profile| profile.config.use_server_token_count)
            .unwrap_or(false)
    }

    /// Union run-level metric eligibility of every prepared endpoint profile.
    ///
    /// Metrics describing incremental token arrival -- TTFT, TTST, ITL,
    /// inter-chunk latency, decode duration -- require streaming. On a
    /// non-streaming run the observer sets a first-token timestamp on the
    /// single whole-response frame, so TTFT would report the full request
    /// latency under a name meaning something else.
    ///
    /// Record-level bits are omitted here; `Capabilities::of_record` supplies
    /// them per record.
    ///
    /// `is_fixed_schedule` names whether the run's phases include
    /// [`PhaseSpec::FixedSchedule`], the only workload that carries an offered
    /// absolute send timestamp to compare against actual send time
    /// (`replay_send_schedule_offset` and the derived `replay_sched_lag_*`
    /// family).
    pub fn run_capabilities(
        &self,
        is_fixed_schedule: bool,
        registry: &aiperf_core::endpoints::registry::EndpointRegistry,
    ) -> Result<Capabilities> {
        use aiperf_core::endpoints::Modality;
        let Self::Prepared(profiles) = self;
        default_prepared_endpoint_profile(profiles)?;
        let mut caps = Capabilities::empty();
        caps.set(Capabilities::FIXED_SCHEDULE, is_fixed_schedule);
        // Union eligibility for mixed-profile summaries. The dispatch callback
        // narrows client token accounting to each request's actual descriptor.
        for profile in profiles.iter() {
            let descriptor = registry.resolve_factory(&profile.endpoint_id)?.descriptor();
            if profile.config.streaming {
                caps |= Capabilities::STREAMING;
            }
            if descriptor.tokenizes_input || descriptor.requires_raw_token_ids {
                caps |= Capabilities::TOKENIZES_INPUT;
            }
            if descriptor.produces_tokens {
                caps |= Capabilities::OUTPUT_TOKENS | Capabilities::REASONING;
            }
            if descriptor.input_modalities.contains(&Modality::Audio) {
                caps |= Capabilities::AUDIO_INPUT;
            }
            if descriptor.input_modalities.contains(&Modality::Image) {
                caps |= Capabilities::IMAGE_INPUT;
            }
            if descriptor.output_modalities.contains(&Modality::Video) {
                caps |= Capabilities::VIDEO_OUTPUT;
            }
        }
        Ok(caps)
    }
}

/// Conventional profile selected when a workload does not name one explicitly.
pub const DEFAULT_ENDPOINT_PROFILE_ID: &str = "default";

/// Resolve one exact coordinator-validated profile retained by an adapter.
pub fn prepared_endpoint_profile<'a>(
    profiles: &'a [ValidatedEndpointProfileV2],
    profile_id: &str,
) -> Result<&'a ValidatedEndpointProfileV2> {
    profiles
        .iter()
        .find(|profile| profile.profile_id == profile_id)
        .ok_or_else(|| anyhow!("endpoint profile {profile_id:?} was not prepared"))
}

/// Resolve the conventional profile from the retained validated collection.
pub fn default_prepared_endpoint_profile(
    profiles: &[ValidatedEndpointProfileV2],
) -> Result<&ValidatedEndpointProfileV2> {
    prepared_endpoint_profile(profiles, DEFAULT_ENDPOINT_PROFILE_ID)
}

/// Whether any phase of this run is [`PhaseSpec::FixedSchedule`], the only
/// workload that carries an offered absolute send timestamp.
pub fn is_fixed_schedule(phases: &[PhaseSpec]) -> bool {
    phases
        .iter()
        .any(|phase| matches!(phase, PhaseSpec::FixedSchedule { .. }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn endpoint_metric_capabilities_are_descriptor_derived_and_fail_closed() {
        use aiperf_core::endpoints::RawEndpointConfig;
        use aiperf_core::registry::EndpointId;

        use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;

        let registry = aiperf_core::endpoints::registry::EndpointRegistry::builtin().unwrap();
        let profile = |name: &str, endpoint: &str| ValidatedEndpointProfileV2 {
            profile_id: name.into(),
            endpoint_id: EndpointId::new(endpoint).unwrap(),
            config: RawEndpointConfig::default(),
            connection_reuse: ConnectionReuseStrategy::Pooled,
            client: Default::default(),
            session_header: None,
        };
        for (endpoint, input, output, audio) in [
            ("audio_transcription", false, false, true),
            ("chat", true, true, false),
            ("vllm_generate", true, true, false),
            ("sglang_generate", true, true, false),
            ("sglang_runtime_v1_generate", true, true, false),
            ("image_generation", true, false, false),
            ("embeddings", true, false, false),
        ] {
            let plan =
                CanonicalEndpointPlan::Prepared(Arc::new(vec![profile("default", endpoint)]));
            let caps = plan.run_capabilities(false, &registry).unwrap();
            assert_eq!(caps.contains(Capabilities::TOKENIZES_INPUT), input);
            assert_eq!(caps.contains(Capabilities::OUTPUT_TOKENS), output);
            if audio {
                assert!(caps.contains(Capabilities::AUDIO_INPUT));
            }
            assert!(!caps.intersects(Capabilities::RECORD_LEVEL));
        }
        let mixed = CanonicalEndpointPlan::Prepared(Arc::new(vec![
            profile("default", "audio_transcription"),
            profile("text", "chat"),
        ]));
        assert!(mixed.run_capabilities(true, &registry).unwrap().contains(
            Capabilities::TOKENIZES_INPUT
                | Capabilities::OUTPUT_TOKENS
                | Capabilities::AUDIO_INPUT
                | Capabilities::FIXED_SCHEDULE
        ));
        let unknown =
            CanonicalEndpointPlan::Prepared(Arc::new(vec![profile("default", "unknown_endpoint")]));
        assert!(unknown.run_capabilities(false, &registry).is_err());
        let missing_default = CanonicalEndpointPlan::Prepared(Arc::new(vec![]));
        assert!(missing_default.run_capabilities(false, &registry).is_err());
    }
}
