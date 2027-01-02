// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! AIPerf-owned disclosure stamps, separate from opaque engine evidence.

use super::{
    CredentialSource, HostDisclosure, HostEnvironment, PreparationSummary, TokenizerPolicy,
};

pub(super) const DEADLINE_TIE_RULE: &str = "a workload deadline at instant T wins against client or engine work at T, unlike live transports, where the delivered terminal wins; poll due timers and halt first, then acknowledge cancellation at the same instant; transport starts and body-send completions each require a separate same-kind feedback round that parks before downstream facts, including newly armed zero-delay cancellations or overlap children; no artificial time increment is permitted; a batch violating these rules is refused as a host ContractViolation";

/// Stable, value-free report name for one ambient credential source.
///
/// The name identifies the source class, never a variable value, a token, a
/// file path or a profile.
fn credential_source_name(source: CredentialSource) -> &'static str {
    match source {
        CredentialSource::HuggingFaceTokenEnv => "hugging_face_token_env",
        CredentialSource::HuggingFaceTokenFile => "hugging_face_token_file",
        CredentialSource::AwsDefaultChain => "aws_default_chain",
    }
}

/// Build the value-free credential-policy block of a report stamp.
///
/// `allowed` names the sources the host explicitly permitted, never their
/// material. A cache-only preparation can send nothing, so it discloses an
/// empty list even when the host configured an allowlist; `acquisition_policy`
/// records why. An internal body that never ran preparation stores no block,
/// so its report does not claim a policy it did not apply.
fn credential_sources(env: &HostEnvironment) -> serde_json::Value {
    let (acquisition_policy, allowed): (&str, Vec<&'static str>) = if env.offline {
        ("cache-only", Vec::new())
    } else {
        (
            "network",
            env.allowed_credentials
                .iter()
                .copied()
                .map(credential_source_name)
                .collect(),
        )
    };
    serde_json::json!({
        "acquisition_policy": acquisition_policy,
        "allowed": allowed,
    })
}

#[derive(Clone, Default)]
pub(super) struct ReportStamp {
    preparation: Option<serde_json::Value>,
    /// Value-free credential sources the preparation policy allowed.
    credential_sources: Option<serde_json::Value>,
    /// The load overlay a fork applied over the authored load.
    pub(super) load_overlay: Option<serde_json::Value>,
    pub(super) superseded_cancels: u64,
    pub(super) truncated: bool,
    /// The host's own stop label, present only when the host halted the run.
    pub(super) halt: Option<String>,
    pub(super) aborted: bool,
    pub(super) reconciliation: &'static str,
    worker_drop_observed: u64,
    worker_drop_unavailable: u64,
}

use std::fmt::Write as _;

impl ReportStamp {
    pub(super) fn prepared(
        summary: &PreparationSummary,
        policy: &TokenizerPolicy,
        env: &HostEnvironment,
    ) -> Self {
        let mut weakened = Vec::new();
        let policy = match policy {
            TokenizerPolicy::AsAuthored => "AsAuthored",
            TokenizerPolicy::OfflineBuiltin { .. } => {
                weakened.push("OfflineBuiltin replaces authored tokenizer identities");
                "OfflineBuiltin"
            }
        };
        if summary.family == crate::hosted::WorkloadFamily::Graph {
            weakened.push(
                "Reply-spliced graph prompts are segment-composed; cross-reply BPE and live-count parity are not claimed",
            );
        }
        let mix = summary.prompt_identity;
        if mix.length_only_tokens != 0 || mix.length_only_blocks != 0 {
            weakened.push("LengthOnly prompt identity preserves geometry, not authored cross-request prefix identity");
        }
        Self {
            preparation: Some(serde_json::json!({
                "tokenizer_policy": policy,
                "tokenizer": summary.tokenizer,
                "prompt_identity": {
                    "authored_tokens": mix.authored_tokens,
                    "length_only_tokens": mix.length_only_tokens,
                    "authored_blocks": mix.authored_blocks,
                    "length_only_blocks": mix.length_only_blocks,
                },
                "ignored_conditions": summary.ignored_fields,
                // Preparation rejects unsupported conditions rather than
                // admitting them to a participant silently.
                "refused_conditions": [],
                "weakened_conditions": weakened,
                "provenance": {
                    "aiperf_revision": summary.provenance.aiperf_revision,
                    "dataset_revisions": summary.provenance.dataset_revisions,
                    "seed": summary.provenance.seed,
                },
            })),
            credential_sources: Some(credential_sources(env)),
            ..Self::default()
        }
    }

    pub(super) fn record_client_coverage(
        &mut self,
        records: &std::collections::BTreeMap<
            crate::hosted::RequestId,
            crate::hosted::executor::Record,
        >,
    ) {
        self.worker_drop_observed = records
            .values()
            .filter(|record| record.lifecycle.worker_drop_at.is_some())
            .count() as u64;
        self.worker_drop_unavailable = records.len() as u64 - self.worker_drop_observed;
    }

    pub(super) fn to_json(&self) -> serde_json::Value {
        let mut stamp = self.preparation.clone().unwrap_or_else(|| {
            serde_json::json!({
                "tokenizer_policy": "unavailable (internal body without preparation)",
                "tokenizer": null,
                "prompt_identity": null,
                "ignored_conditions": [], "refused_conditions": [],
                "weakened_conditions": ["preparation provenance unavailable"],
            })
        });
        if (self.worker_drop_unavailable != 0 || self.worker_drop_observed == 0)
            && let Some(weakened) = stamp["weakened_conditions"].as_array_mut()
        {
            weakened.push("source worker scheduling/drop unavailable for requests without an observed worker hop; no zero-cost assumption or CreditDropLatency is fabricated".into());
        }
        if let Some(weakened) = stamp["weakened_conditions"].as_array_mut() {
            weakened.push("native transport total and byte-idle default timeouts are unmodeled; positive authored limits are refused, explicit zero disables them; configured cancellation remains body-send anchored".into());
        }
        stamp["client_timing_coverage"] = serde_json::json!({
            "worker_drop_observed_requests": self.worker_drop_observed,
            "worker_drop_unavailable_requests": self.worker_drop_unavailable,
            "worker_drop": "source-owned observations only; logical readiness, transport start and engine admission cannot establish the hop",
            "model_inputs": "unavailable to AIPerf; model/profile identity, calibration status and omitted costs are host-reported disclosure in host.facts, not certified measurements",
            "connection_duration": "unavailable from start/sent/arrival alone; generic boundary differences do not identify connection time",
            "native_http_metrics": "unavailable without wire traces; no http_req_* family is synthesized",
            "timing_diagnostics": "simulation_timing is diagnostic; transport_to_terminal is raw terminal duration, not native content-bounded request latency",
        });
        stamp["deadline_tie_rule"] = DEADLINE_TIE_RULE.into();
        // Report-wide version stamps. They answer "which AIPerf and which
        // metric definitions produced this prediction" for a successful run
        // and a failed one alike, so two reports are comparable without
        // reading the binary that wrote them.
        stamp["aiperf_version"] = env!("CARGO_PKG_VERSION").into();
        stamp["embed_contract_version"] = crate::hosted::EMBED_CONTRACT_VERSION.into();
        stamp["metric_definitions_version"] =
            aiperf_core::model::metrics::METRIC_DEFINITIONS_VERSION.into();
        // Value-free credential policy. Names only: never a token, path or
        // profile. Absent for an internal body that never ran preparation.
        stamp["credential_sources"] = self
            .credential_sources
            .clone()
            .unwrap_or(serde_json::Value::Null);
        stamp["superseded_cancels"] = self.superseded_cancels.into();
        stamp["truncated"] = self.truncated.into();
        if let Some(halt) = &self.halt {
            stamp["halt"] = halt.clone().into();
        }
        stamp["aborted"] = self.aborted.into();
        stamp["reconciliation"] = self.reconciliation.into();
        // A fork never presents its changed load as the authored one. Absent
        // for a workload that was not forked.
        if let Some(load) = &self.load_overlay {
            stamp["load_overlay"] = load.clone();
        }
        stamp["chat_template_strftime_now"] =
            "live-only wall-clock value; unreachable on the hosted path".into();
        stamp
    }

    pub(super) fn render_text(&self, disclosure: Option<&HostDisclosure>) -> String {
        let stamp = self.to_json();
        let mut text = String::from("SIMULATED\n");
        if let Some(disclosure) = disclosure {
            text.push_str(&disclosure.label);
            text.push('\n');
            for (key, value) in &disclosure.facts {
                let _ = writeln!(text, "{key}: {value}");
            }
        } else {
            text.push_str("Host disclosure: unavailable\n");
        }
        // Versions render as plain values, not JSON strings, so a reader of
        // the text artifact can copy one without stripping quotes.
        text.push_str(&format!(
            "AIPerf version: {}\nEmbed contract version: {}\nMetric definitions version: {}\n",
            env!("CARGO_PKG_VERSION"),
            crate::hosted::EMBED_CONTRACT_VERSION,
            aiperf_core::model::metrics::METRIC_DEFINITIONS_VERSION,
        ));
        match &self.credential_sources {
            Some(sources) => {
                let _ = writeln!(text, "Credential sources: {sources}");
            }
            None => text
                .push_str("Credential sources: unavailable (internal body without preparation)\n"),
        }
        for (label, key) in [
            ("Tokenizer policy", "tokenizer_policy"),
            ("Tokenizer", "tokenizer"),
            ("Prompt identity", "prompt_identity"),
            ("Ignored conditions", "ignored_conditions"),
            ("Refused conditions", "refused_conditions"),
            ("Weakened conditions", "weakened_conditions"),
            ("Client timing coverage", "client_timing_coverage"),
            ("Truncated", "truncated"),
            ("Aborted", "aborted"),
            ("Reconciliation", "reconciliation"),
        ] {
            let _ = writeln!(text, "{label}: {}", stamp[key]);
        }
        if let Some(load) = &self.load_overlay {
            let _ = writeln!(text, "Load overlay: {load}");
        }
        if let Some(halt) = &self.halt {
            let _ = writeln!(text, "Halted by host: {halt}");
        }
        text.push_str(&format!("Deadline tie rule: {DEADLINE_TIE_RULE}\nSuperseded cancels: {}\nChat-template strftime_now: live-only wall-clock value; unreachable on the hosted path.\nEngine evidence (not benchmark): separate opaque artifact; not interpreted by AIPerf.\n", self.superseded_cancels));
        text
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hosted::{IdentityMix, Provenance, WorkloadFamily};
    use serde_json::json;
    use std::collections::BTreeSet;

    /// A minimal prepared inventory: the stamp only reads the prompt-identity
    /// mix, tokenizer and provenance, so no engine or acquisition is needed.
    fn summary() -> PreparationSummary {
        PreparationSummary {
            family: WorkloadFamily::Scheduled,
            replay_engine: None,
            loop_replay: None,
            phases: Vec::new(),
            sessions: 1,
            requests: Some(1),
            prompt_tokens: 4,
            requested_output_tokens: 2,
            prompt_identity: IdentityMix {
                authored_tokens: 4,
                length_only_tokens: 0,
                authored_blocks: 0,
                length_only_blocks: 0,
            },
            corpus_block_tokens: None,
            models: Vec::new(),
            media_kinds: Vec::new(),
            cache_salted_requests: 0,
            hints: Default::default(),
            tokenizer: "builtin".to_owned(),
            provenance: Provenance {
                aiperf_revision: "test".to_owned(),
                dataset_revisions: Vec::new(),
                seed: 0,
            },
            ignored_fields: Vec::new(),
        }
    }

    fn stamp(env: &HostEnvironment) -> serde_json::Value {
        ReportStamp::prepared(&summary(), &TokenizerPolicy::AsAuthored, env).to_json()
    }

    #[test]
    fn every_stamp_carries_the_report_versions() {
        let stamp = stamp(&HostEnvironment::default());
        assert_eq!(stamp["aiperf_version"], env!("CARGO_PKG_VERSION"));
        assert_eq!(stamp["embed_contract_version"], 1);
        assert_eq!(
            stamp["embed_contract_version"],
            crate::hosted::EMBED_CONTRACT_VERSION
        );
        assert_eq!(
            stamp["metric_definitions_version"],
            aiperf_core::model::metrics::METRIC_DEFINITIONS_VERSION
        );
    }

    #[test]
    fn cache_only_stamp_discloses_no_credential_source() {
        let stamp = stamp(&HostEnvironment::default());
        assert_eq!(
            stamp["credential_sources"]["acquisition_policy"],
            "cache-only"
        );
        assert_eq!(stamp["credential_sources"]["allowed"], json!([]));
    }

    #[test]
    fn network_stamp_names_allowed_credential_sources_only() {
        let env = HostEnvironment {
            offline: false,
            allowed_credentials: BTreeSet::from([
                CredentialSource::HuggingFaceTokenEnv,
                CredentialSource::HuggingFaceTokenFile,
                CredentialSource::AwsDefaultChain,
            ]),
            ..HostEnvironment::default()
        };
        let stamp = stamp(&env);
        assert_eq!(stamp["credential_sources"]["acquisition_policy"], "network");
        assert_eq!(
            stamp["credential_sources"]["allowed"],
            json!([
                "hugging_face_token_env",
                "hugging_face_token_file",
                "aws_default_chain",
            ])
        );
        // The disclosure names source classes, never material or variable values.
        let rendered = stamp.to_string();
        assert!(!rendered.contains("HF_TOKEN"), "{rendered}");
        assert!(!rendered.contains("AWS_ACCESS_KEY"), "{rendered}");
    }
}
