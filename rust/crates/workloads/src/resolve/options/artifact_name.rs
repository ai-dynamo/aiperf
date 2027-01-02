// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Oracle-compatible per-run artifact subdirectory naming.
//!
//! Ports the Python oracle's `ArtifactDirResolver._compute_artifact_name`:
//! when the user did not author
//! an artifact directory, every run's artifacts nest under a descriptive
//! subdirectory named from the run's model, endpoint, and stimulus — e.g.
//! `artifacts/llama-3-8b-openai-chat-concurrency10/`. The oracle computes the
//! name once from the first variation-resolved config and uses it as the base
//! directory for the whole layout matrix, so this module is pure string
//! composition over an already materialized view: no filesystem, clock, or
//! detection side effects.
//!
//! Byte parity notes:
//! - The oracle's `EndpointMetadata.service_kind` defaults to `"openai"` and no
//!   registered endpoint overrides it, so the endpoint fragment is always
//!   `openai-<canonical type>` for the 19 endpoint types the oracle can run.
//!   Native-only endpoint types fall back to the bare normalized type — the
//!   shape of the oracle's own registry-miss fallback (`str(endpoint.type)`).
//! - Rate fragments embed Python's `str(float)` (`request_rate10.0`, never
//!   `request_rate10`), via [`float_str`], which implements CPython's `repr`
//!   float formatting including its scientific-notation threshold and its
//!   round-half-even rule on exact decimal ties.

use std::sync::LazyLock;

use aiperf_core::cpython_compat::repr::float_str;
use aiperf_core::registry::registry_id::normalize_ident;

use aiperf_core::config::model::models::Models;
use aiperf_core::config::model::phase::{Phase, PhaseKind};
use aiperf_core::endpoints::{EndpointTypeId, EndpointTypeRegistry};

/// Compose the oracle's automatic artifact subdirectory name from the
/// materialized model list, endpoint type spelling, and phase list of the
/// first scheduled run. Returns `None` only when no fragments exist at all,
/// mirroring the oracle's `if subdir_name:` guard (in practice the endpoint
/// fragment is always present, so this is always `Some`).
pub(crate) fn compose_artifact_subdir(
    models: &Models,
    endpoint_type: &str,
    phases: &[Phase],
) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();

    // 1. First model name; `_multi` when several are configured; `/`→`_`.
    if let Some(first) = models.items.first() {
        let mut name = first.name.clone();
        if models.items.len() > 1 {
            name.push_str("_multi");
        }
        if name.contains('/') {
            name = name.replace('/', "_");
        }
        parts.push(name);
    }

    // 2. Service kind + endpoint type.
    parts.push(endpoint_part(endpoint_type));

    // 3. Stimulus from the first non-warmup phase.
    if let Some(stimulus) = phases
        .iter()
        .find(|phase| !phase.common.exclude_from_results)
        .map(describe_phase)
    {
        parts.push(stimulus);
    }

    if parts.is_empty() {
        None
    } else {
        Some(parts.join("-"))
    }
}

/// The `openai-<type>` fragment for the endpoint types the oracle registers
/// (its plugin metadata never overrides the `"openai"` service-kind default),
/// or the bare normalized type otherwise — the oracle's registry-miss
/// fallback shape. Lookup normalization mirrors the oracle's
/// `ExtensibleStrEnum` (lowercase, `-`→`_`) and the result is the canonical
/// spelling, so `Chat`, `chat_completions`, and `chat` all name identically.
fn endpoint_part(authored: &str) -> String {
    static BUILTIN: LazyLock<EndpointTypeRegistry> = LazyLock::new(EndpointTypeRegistry::builtin);
    let normalized = normalize_ident(authored);
    match EndpointTypeId::from_canonical_id(&normalized)
        .map(|id| id.canonical_id())
        .filter(|canonical| EndpointTypeId::resolve_in(&BUILTIN, canonical).is_some())
    {
        Some(canonical) => format!("openai-{canonical}"),
        None => normalized,
    }
}

/// One phase's stimulus fragment (`_describe_phase`).
fn describe_phase(phase: &Phase) -> String {
    match &phase.kind {
        PhaseKind::Concurrency { concurrency } => format!("concurrency{concurrency}"),
        PhaseKind::UserCentric { rate, users, .. } => {
            // Native requires both fields, so the oracle's `is not None`
            // guards always pass here.
            format!("user_centric-users{users}-qps{}", float_str(*rate))
        }
        PhaseKind::FixedSchedule { .. } => "fixed_schedule".to_owned(),
        // Native-only phase kind with no oracle counterpart: the graph source
        // sets the pace, so the fragment names the kind itself.
        PhaseKind::SourcePaced { .. } => "source_paced".to_owned(),
        PhaseKind::Poisson {
            rate, concurrency, ..
        }
        | PhaseKind::Gamma {
            rate, concurrency, ..
        }
        | PhaseKind::NeymanScott {
            rate, concurrency, ..
        }
        | PhaseKind::BartlettLewis {
            rate, concurrency, ..
        }
        | PhaseKind::Cox {
            rate, concurrency, ..
        }
        | PhaseKind::Constant {
            rate, concurrency, ..
        } => {
            // The CLI phase builder folds `rate_series.initial_qps` into the
            // kind's `rate` at authoring time, so `rate` is already the
            // oracle's `get_phase_rate` result.
            let mut parts: Vec<String> = Vec::new();
            if let Some(concurrency) = concurrency {
                parts.push(format!("concurrency{concurrency}"));
            }
            parts.push(format!("request_rate{}", float_str(*rate)));
            parts.join("-")
        }
    }
}

#[cfg(test)]
mod tests {
    use aiperf_core::config::model::models::{ModelItem, ModelStrategy};
    use aiperf_core::config::model::phase::PhaseCommon;

    use super::*;
    use crate::resolve::options::canonical_plan::default_phase;

    fn models(names: &[&str]) -> Models {
        Models {
            strategy: ModelStrategy::default(),
            items: names
                .iter()
                .map(|name| ModelItem {
                    name: (*name).to_owned(),
                    weight: None,
                    ..Default::default()
                })
                .collect(),
        }
    }

    fn phase(kind: PhaseKind) -> Phase {
        Phase {
            common: PhaseCommon {
                ..default_phase().common
            },
            kind,
        }
    }

    #[test]
    fn names_single_model_concurrency_run() {
        let name = compose_artifact_subdir(&models(&["llama-3-8b"]), "chat", &[default_phase()]);
        assert_eq!(name.as_deref(), Some("llama-3-8b-openai-chat-concurrency1"));
    }

    #[test]
    fn multi_model_suffixes_before_slash_replacement() {
        let name = compose_artifact_subdir(&models(&["org/a", "b"]), "chat", &[default_phase()]);
        assert_eq!(
            name.as_deref(),
            Some("org_a_multi-openai-chat-concurrency1")
        );
    }

    #[test]
    fn model_slashes_become_underscores() {
        let name = compose_artifact_subdir(
            &models(&["meta/llama-3-8b"]),
            "completions",
            &[default_phase()],
        );
        assert_eq!(
            name.as_deref(),
            Some("meta_llama-3-8b-openai-completions-concurrency1")
        );
    }

    #[test]
    fn empty_model_list_omits_the_model_part() {
        let name = compose_artifact_subdir(&models(&[]), "chat", &[default_phase()]);
        assert_eq!(name.as_deref(), Some("openai-chat-concurrency1"));
    }

    #[test]
    fn endpoint_spelling_normalizes_to_the_canonical_builtin() {
        for authored in [
            "chat",
            "Chat",
            "CHAT",
            "chat_completions",
            "chat-completions",
        ] {
            let name = compose_artifact_subdir(&models(&[]), authored, &[]);
            assert_eq!(name.as_deref(), Some("openai-chat"), "authored {authored}");
        }
    }

    #[test]
    fn unregistered_endpoint_falls_back_to_the_bare_normalized_type() {
        let name = compose_artifact_subdir(&models(&[]), "SageMaker", &[]);
        assert_eq!(name.as_deref(), Some("sagemaker"));
    }

    #[test]
    fn stimulus_skips_excluded_phases() {
        let mut warmup = phase(PhaseKind::Concurrency { concurrency: 100 });
        warmup.common.exclude_from_results = true;
        let profiling = phase(PhaseKind::Poisson {
            rate: 10.0,
            concurrency: None,
        });
        let name = compose_artifact_subdir(&models(&["m"]), "chat", &[warmup, profiling]);
        assert_eq!(name.as_deref(), Some("m-openai-chat-request_rate10.0"));
    }

    #[test]
    fn all_excluded_phases_omit_the_stimulus() {
        let mut warmup = default_phase();
        warmup.common.exclude_from_results = true;
        let name = compose_artifact_subdir(&models(&["m"]), "chat", &[warmup]);
        assert_eq!(name.as_deref(), Some("m-openai-chat"));
    }

    #[test]
    fn describes_every_phase_kind() {
        let cases: Vec<(PhaseKind, &str)> = vec![
            (PhaseKind::Concurrency { concurrency: 10 }, "concurrency10"),
            (
                PhaseKind::UserCentric {
                    rate: 2.5,
                    users: 4,
                    concurrency: None,
                },
                "user_centric-users4-qps2.5",
            ),
            (
                PhaseKind::FixedSchedule {
                    auto_offset: true,
                    start_offset: None,
                    end_offset: None,
                    concurrency: None,
                },
                "fixed_schedule",
            ),
            (
                PhaseKind::Poisson {
                    rate: 10.0,
                    concurrency: None,
                },
                "request_rate10.0",
            ),
            (
                PhaseKind::Poisson {
                    rate: 5.0,
                    concurrency: Some(3),
                },
                "concurrency3-request_rate5.0",
            ),
            (
                PhaseKind::Gamma {
                    rate: 0.5,
                    concurrency: None,
                    smoothness: Some(2.0),
                },
                "request_rate0.5",
            ),
            (
                PhaseKind::Constant {
                    rate: 7.25,
                    concurrency: Some(2),
                },
                "concurrency2-request_rate7.25",
            ),
        ];
        for (kind, expected) in cases {
            let name = compose_artifact_subdir(&models(&[]), "chat", &[phase(kind)]);
            assert_eq!(
                name.as_deref(),
                Some(format!("openai-chat-{expected}").as_str())
            );
        }
    }
}
