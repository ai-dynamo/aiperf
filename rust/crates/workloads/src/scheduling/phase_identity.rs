// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Concrete authored-phase identity for named multi-phase workflows.
//!
//! Aggregate warmup/profiling inclusion still uses [`crate::timing::Phase`].
//! Components that must distinguish two profiling phases (or two warmups) use
//! this identity instead of the binary phase enum alone.

use std::borrow::Cow;

use crate::timing::PhaseKind;
use aiperf_core::model::metrics::ingest::RecordPhaseIdentity;
use aiperf_core::protocol::protocol_dto::{PhaseRoleSpec, PhaseSpec};

/// Concrete identity of one authored workflow phase.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhaseIdentity {
    /// Execution position used by scheduling, control, and RNG namespaces.
    pub phase_index: usize,
    /// Original authored position for exports; absent on synthetic warmup.
    pub authored_phase_index: Option<usize>,
    /// Stable user-authored workflow phase name.
    pub phase_name: String,
    /// Semantic warmup or profiling role.
    pub phase_kind: PhaseKind,
    /// Dense zero-based position among profiling phases only.
    pub profiling_index: Option<usize>,
}

impl PhaseIdentity {
    /// The record columns this phase exports: a lowering-synthesized phase
    /// has no authored index, so it also exports no name.
    pub fn record_identity(&self) -> RecordPhaseIdentity {
        RecordPhaseIdentity {
            phase_index: self.authored_phase_index,
            phase_name: self.authored_phase_index.map(|_| self.phase_name.clone()),
            phase_kind: Some(Cow::Borrowed(match self.phase_kind {
                PhaseKind::Warmup => "warmup",
                PhaseKind::Profiling => "profiling",
            })),
            profiling_index: self.profiling_index,
        }
    }
}

/// Build a concrete phase identity from one resolved phase specification.
pub fn phase_identity_from_spec(
    spec: &PhaseSpec,
    phase_index: usize,
    authored_phase_index: Option<usize>,
    profiling_index: Option<usize>,
) -> PhaseIdentity {
    let common = spec.common();
    PhaseIdentity {
        phase_index,
        authored_phase_index,
        phase_name: common.name.clone(),
        phase_kind: match common.semantic_role() {
            PhaseRoleSpec::Warmup => PhaseKind::Warmup,
            PhaseRoleSpec::Profiling => PhaseKind::Profiling,
        },
        profiling_index,
    }
}

/// Build the concrete identity of every resolved phase, in execution order.
///
/// `authored_phase_indices` is the run's authored-origin map. An empty map
/// means every phase is authored in execution order (the graph and
/// request-replay entries), so each phase's authored origin is its execution
/// index; a `None` entry marks a lowering-synthesized phase, which has no
/// authored position.
///
/// `profiling_index` counts profiling-kind phases only, matching the oracle's
/// `get_profiling_phases()` filter (`config/loader/helpers.py`) and the meaning it gives `CreditPhaseStats.profiling_index` (pinned ai-dynamo/aiperf @ a56e9873).
pub fn phase_identities(
    phases: &[PhaseSpec],
    authored_phase_indices: &[Option<usize>],
) -> Vec<PhaseIdentity> {
    let mut profiling_index = 0usize;
    phases
        .iter()
        .enumerate()
        .map(|(phase_index, phase)| {
            let authored_phase_index = if authored_phase_indices.is_empty() {
                Some(phase_index)
            } else {
                authored_phase_indices.get(phase_index).copied().flatten()
            };
            let identity = phase_identity_from_spec(phase, phase_index, authored_phase_index, None);
            let profiling_index_for_phase =
                (identity.phase_kind == PhaseKind::Profiling).then(|| {
                    let index = profiling_index;
                    profiling_index += 1;
                    index
                });
            PhaseIdentity {
                profiling_index: profiling_index_for_phase,
                ..identity
            }
        })
        .collect()
}

/// Require matching namespaces where terminal error groups use exported record indices.
/// Local exports support nonidentity origins; only terminal shipping requires this check.
pub fn validate_terminal_phase_identity(
    phases: &[PhaseSpec],
    authored_phase_indices: &[Option<usize>],
) -> anyhow::Result<()> {
    anyhow::ensure!(
        phases.len() == authored_phase_indices.len(),
        "terminal phase shipping origin map length {} differs from execution phase count {}",
        authored_phase_indices.len(),
        phases.len()
    );
    for (execution_index, (phase, authored_index)) in
        phases.iter().zip(authored_phase_indices).enumerate()
    {
        anyhow::ensure!(
            *authored_index == Some(execution_index),
            "nonidentity terminal phase shipping is unsupported: phase {:?} at execution index {} has authored origin {:?}; expected Some({})",
            phase.common().name,
            execution_index,
            authored_index,
            execution_index
        );
    }
    Ok(())
}

/// Require a well-formed origin map for terminal shipping whose controller
/// re-keys exported phase artifacts by authored position.
///
/// Execution-ordered lifecycle facts and authored-keyed error groups may then
/// differ in namespace (a lowering-synthesized warmup barrier has no authored
/// origin), provided every authored origin is distinct and in execution order,
/// so the controller's re-keying is a bijection on the authored phases.
pub fn validate_terminal_phase_origins(
    phases: &[PhaseSpec],
    authored_phase_indices: &[Option<usize>],
) -> anyhow::Result<()> {
    anyhow::ensure!(
        phases.len() == authored_phase_indices.len(),
        "terminal phase shipping origin map length {} differs from execution phase count {}",
        authored_phase_indices.len(),
        phases.len()
    );
    let mut previous: Option<usize> = None;
    for (phase, authored_index) in phases.iter().zip(authored_phase_indices) {
        let Some(authored_index) = authored_index else {
            continue;
        };
        anyhow::ensure!(
            previous.is_none_or(|previous| previous < *authored_index),
            "terminal phase shipping requires authored origins in execution order: phase {:?} \
             has authored origin {} after {:?}",
            phase.common().name,
            authored_index,
            previous
        );
        previous = Some(*authored_index);
    }
    Ok(())
}

struct ExportPhaseStats<'a>(&'a crate::timing::PhaseStats);

impl serde::Serialize for ExportPhaseStats<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut value =
            serde_json::to_value(self.0).map_err(<S::Error as serde::ser::Error>::custom)?;
        let object = value.as_object_mut().ok_or_else(|| {
            <S::Error as serde::ser::Error>::custom("phase stats must serialize as an object")
        })?;
        object.remove("authored_phase_index");
        object.insert(
            "phase_index".into(),
            serde_json::json!(self.0.authored_phase_index),
        );
        if self.0.authored_phase_index.is_none() {
            object.insert("phase_id".into(), serde_json::Value::Null);
        }
        serde::Serialize::serialize(&value, serializer)
    }
}

/// Project report phases without altering internal snapshot/control serialization.
pub fn serialize_phase_stats<S: serde::Serializer>(
    phases: &[crate::timing::PhaseStats],
    serializer: S,
) -> Result<S::Ok, S::Error> {
    serde::Serialize::serialize(
        &phases.iter().map(ExportPhaseStats).collect::<Vec<_>>(),
        serializer,
    )
}

/// Project the optional lifecycle stats nested in one public scheduled report.
pub fn serialize_optional_phase_stats<S: serde::Serializer>(
    stats: &Option<crate::timing::PhaseStats>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    serde::Serialize::serialize(&stats.as_ref().map(ExportPhaseStats), serializer)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timing::PhaseKind;
    use aiperf_core::protocol::protocol_dto::PhaseSpec;

    fn named_concurrency_phase(name: &str) -> PhaseSpec {
        serde_json::from_value(serde_json::json!({
            "type": "concurrency",
            "name": name,
            "exclude_from_results": false,
            "concurrency": 1,
        }))
        .unwrap()
    }

    fn warmup_phase() -> PhaseSpec {
        serde_json::from_value(serde_json::json!({
            "type": "concurrency",
            "name": "warmup",
            "exclude_from_results": true,
            "concurrency": 1,
        }))
        .unwrap()
    }

    #[test]
    fn terminal_shipping_accepts_identity_origins_including_resolved_graph_warmup() {
        let phases = [warmup_phase(), named_concurrency_phase("profiling")];
        validate_terminal_phase_identity(&phases, &[Some(0), Some(1)]).unwrap();
        validate_terminal_phase_identity(&phases[1..], &[Some(0)]).unwrap();
        validate_terminal_phase_identity(&[], &[]).unwrap();
    }

    #[test]
    fn terminal_shipping_refuses_synthetic_origin_without_reinterpreting_it() {
        let phases = [warmup_phase(), named_concurrency_phase("profiling")];
        let error = validate_terminal_phase_identity(&phases, &[None, Some(0)])
            .unwrap_err()
            .to_string();
        assert!(error.contains("nonidentity terminal phase shipping is unsupported"));
        assert!(error.contains("phase \"warmup\" at execution index 0"));
        assert!(error.contains("authored origin None; expected Some(0)"));
    }

    #[test]
    fn terminal_shipping_refuses_nondense_shifted_and_reordered_origins() {
        let phases = [
            named_concurrency_phase("first"),
            named_concurrency_phase("second"),
        ];
        for (origins, execution_index, authored_index) in [
            ([Some(0), Some(3)], 1, 3),
            ([Some(1), Some(2)], 0, 1),
            ([Some(1), Some(0)], 0, 1),
        ] {
            let error = validate_terminal_phase_identity(&phases, &origins)
                .unwrap_err()
                .to_string();
            assert!(error.contains("nonidentity terminal phase shipping is unsupported"));
            assert!(error.contains(&format!("execution index {execution_index}")));
            assert!(error.contains(&format!("authored origin Some({authored_index})")));
        }
    }

    #[test]
    fn terminal_shipping_refuses_short_and_long_origin_maps() {
        let phases = [warmup_phase(), named_concurrency_phase("profiling")];
        for origins in [vec![Some(0)], vec![Some(0), Some(1), Some(2)]] {
            let error = validate_terminal_phase_identity(&phases, &origins)
                .unwrap_err()
                .to_string();
            assert_eq!(
                error,
                format!(
                    "terminal phase shipping origin map length {} differs from execution phase count 2",
                    origins.len()
                )
            );
        }
    }

    #[test]
    fn public_report_uses_authored_identity_while_internal_snapshots_keep_execution() {
        use crate::timing::{PhaseConfig, PhaseLifecycle, PhaseProgress, PhaseStats, StopConfig};
        let coordinates = [
            (0, None, PhaseKind::Warmup),
            (1, Some(1), PhaseKind::Warmup),
            (2, Some(3), PhaseKind::Profiling),
            (3, Some(5), PhaseKind::Profiling),
        ];
        let phases: Vec<_> = coordinates
            .iter()
            .map(|&(execution, authored, kind)| {
                let config =
                    PhaseConfig::new(format!("phase-{execution}"), kind, StopConfig::default())
                        .with_phase_index(execution)
                        .with_authored_phase_index(authored);
                let clock = std::rc::Rc::new(aiperf_core::clock::SimClock::new());
                let lifecycle = PhaseLifecycle::new(clock, &config);
                PhaseStats::snapshot(&config, &lifecycle, &PhaseProgress::new(config.stop))
            })
            .collect();
        let internal = serde_json::to_value(&phases).unwrap();
        let report = crate::scheduling::phase_report::PhasedScheduledRunReport {
            phases,
            reports: Vec::new(),
        };
        let public = serde_json::to_value(&report).unwrap();
        for (index, (execution, authored, _)) in coordinates.into_iter().enumerate() {
            assert_eq!(internal[index]["phase_index"], execution);
            assert_eq!(
                public["phases"][index]["phase_index"],
                serde_json::json!(authored)
            );
            assert!(
                public["phases"][index]
                    .get("authored_phase_index")
                    .is_none()
            );
            assert_eq!(
                public["phases"][index]["phase_id"].is_null(),
                authored.is_none()
            );
        }
    }

    #[test]
    fn nested_scheduled_report_projects_optional_stats_without_changing_internal_serde() {
        use crate::scheduling::phase_report::{PhasedScheduledRunReport, ScheduledPhaseReport};
        use crate::scheduling::scheduled::ScheduledRunReport;
        use crate::timing::{PhaseConfig, PhaseLifecycle, PhaseProgress, PhaseStats, StopConfig};

        for (execution, authored, kind) in [
            (7, None, PhaseKind::Warmup),
            (8, Some(0), PhaseKind::Profiling),
            (9, Some(3), PhaseKind::Warmup),
            (10, Some(5), PhaseKind::Profiling),
        ] {
            let config = PhaseConfig::new("authored-name", kind, StopConfig::default())
                .with_phase_index(execution)
                .with_authored_phase_index(authored);
            let clock = std::rc::Rc::new(aiperf_core::clock::SimClock::new());
            let lifecycle = PhaseLifecycle::new(clock, &config);
            let stats = PhaseStats::snapshot(&config, &lifecycle, &PhaseProgress::new(config.stop));
            let internal_before = serde_json::to_value(&stats).unwrap();
            let mut report = PhasedScheduledRunReport {
                phases: vec![stats.clone()],
                reports: vec![ScheduledPhaseReport {
                    phase_id: config.id.clone(),
                    kind,
                    stats: Some(stats.clone()),
                    report: ScheduledRunReport {
                        strategy: "serialization-witness".into(),
                        performance: aiperf_core::dispatch::collector::TraceCollector::default()
                            .finish(),
                        native_metrics: Default::default(),
                        schedule_timing: Default::default(),
                        turns: Vec::new(),
                        user_control: None,
                        branch_stats: None,
                        session_retire_errors: 0,
                    },
                }],
            };
            let public = serde_json::to_value(&report).unwrap();
            let nested = &public["reports"][0]["stats"];
            assert!(nested.is_object());
            assert_eq!(nested["phase_index"], serde_json::json!(authored));
            assert_ne!(nested["phase_index"], serde_json::json!(execution));
            assert_eq!(
                nested["phase_id"],
                serde_json::json!(authored.map(|_| "authored-name"))
            );
            assert_eq!(nested["kind"], serde_json::json!(kind));
            assert!(nested.get("authored_phase_index").is_none());
            assert!(nested.get("execution_phase_index").is_none());
            assert_eq!(nested, &public["phases"][0]);
            assert_eq!(internal_before["phase_index"], execution);
            assert_eq!(
                internal_before["authored_phase_index"],
                serde_json::json!(authored)
            );
            assert_eq!(internal_before["phase_id"], "authored-name");
            assert_eq!(serde_json::to_value(&stats).unwrap(), internal_before);

            report.reports[0].stats = None;
            let public_without_stats = serde_json::to_value(&report).unwrap();
            assert!(public_without_stats["reports"][0]["stats"].is_null());
            assert_eq!(public_without_stats["phases"][0], public["phases"][0]);
            assert_eq!(serde_json::to_value(&stats).unwrap(), internal_before);
        }
    }

    #[test]
    fn synthetic_warmup_does_not_renumber_authored_phases() {
        let spec = named_concurrency_phase("measured");
        let synthetic = phase_identity_from_spec(&warmup_phase(), 0, None, None);
        let first = phase_identity_from_spec(&spec, 1, Some(0), Some(0));
        assert_eq!(synthetic.authored_phase_index, None);
        assert_eq!(first.phase_index, 1);
        assert_eq!(first.authored_phase_index, Some(0));
        assert_eq!(first.profiling_index, Some(0));
    }

    #[test]
    fn authored_warmup_preserves_absolute_and_dense_measured_ordinals() {
        let spec = named_concurrency_phase("measured");
        for (execution, authored, profiling) in [(0, 0, None), (1, 1, Some(0)), (2, 2, Some(1))] {
            let phase = if profiling.is_none() {
                warmup_phase()
            } else {
                spec.clone()
            };
            let identity = phase_identity_from_spec(&phase, execution, Some(authored), profiling);
            assert_eq!(identity.phase_index, execution);
            assert_eq!(identity.authored_phase_index, Some(authored));
            assert_eq!(identity.profiling_index, profiling);
        }
    }

    #[test]
    fn phase_identities_densifies_profiling_and_drops_synthetic_authored_origin() {
        let phases = [
            warmup_phase(),
            named_concurrency_phase("first"),
            named_concurrency_phase("second"),
        ];
        let identities = phase_identities(&phases, &[None, Some(0), Some(1)]);
        assert_eq!(identities[0].phase_index, 0);
        assert_eq!(identities[0].authored_phase_index, None);
        assert_eq!(identities[0].profiling_index, None);
        assert_eq!(identities[0].phase_kind, PhaseKind::Warmup);
        assert_eq!(identities[1].authored_phase_index, Some(0));
        assert_eq!(identities[1].profiling_index, Some(0));
        assert_eq!(identities[2].authored_phase_index, Some(1));
        assert_eq!(identities[2].profiling_index, Some(1));
    }

    #[test]
    fn phase_identities_treat_an_empty_authored_map_as_identity() {
        let phases = [named_concurrency_phase("only")];
        let identities = phase_identities(&phases, &[]);
        assert_eq!(identities[0].phase_index, 0);
        assert_eq!(identities[0].authored_phase_index, Some(0));
        assert_eq!(identities[0].profiling_index, Some(0));
    }

    #[test]
    fn phase_identity_from_named_profiling_phase() {
        let spec = named_concurrency_phase("storm");
        let id = phase_identity_from_spec(&spec, 2, Some(2), Some(1));
        assert_eq!(id.phase_name, "storm");
        assert_eq!(id.phase_index, 2);
        assert_eq!(id.authored_phase_index, Some(2));
        assert_eq!(id.profiling_index, Some(1));
        assert!(matches!(id.phase_kind, PhaseKind::Profiling));
    }
}
