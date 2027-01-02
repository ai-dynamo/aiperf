// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The closed load overlay a prepared workload may be forked with.
//!
//! A fork reuses everything preparation produced: the token corpus, prompt
//! identities, hint inventory, request identities and the summary the host
//! validated its engine composition against. The overlay may therefore change
//! only how fast the same prepared requests are offered, never which requests
//! exist or what they contain. Anything else needs a fresh `prepare`.

use aiperf_core::protocol::protocol_dto::PhaseSpec;

use crate::hosted::{EmbedError, LoadOverlay};

/// Apply `overlay` to every profiling phase, or refuse the whole overlay.
///
/// Applied or refused, never ignored: a field that cannot change a profiling
/// phase fails the fork instead of being silently dropped. Each changed phase
/// is then checked by the scheduler's own phase-configuration builder, so a
/// fork cannot produce a phase the scheduler would refuse at `start`.
pub fn apply(overlay: &LoadOverlay, phases: &mut [PhaseSpec]) -> Result<(), EmbedError> {
    apply_inner(overlay, phases, false)
}

/// Apply graph phase policy using the graph runtime's own validator.
pub fn apply_graph(overlay: &LoadOverlay, phases: &mut [PhaseSpec]) -> Result<(), EmbedError> {
    apply_inner(overlay, phases, true)
}

pub fn apply_inner(
    overlay: &LoadOverlay,
    phases: &mut [PhaseSpec],
    graph: bool,
) -> Result<(), EmbedError> {
    if overlay.is_empty() {
        return Ok(());
    }
    if let Some(rate) = overlay.request_rate
        && !(rate.is_finite() && rate > 0.0)
    {
        return Err(refuse(
            "request_rate",
            format!("{rate} is not a finite positive request rate"),
        ));
    }
    let mut applied = 0usize;
    for index in 0..phases.len() {
        if phases[index].common().is_warmup() {
            continue;
        }
        let name = phases[index].common().name.clone();
        if let Some(target) = overlay.concurrency {
            let target = target.get();
            let spec = &mut phases[index];
            if spec
                .common()
                .prefill_concurrency
                .is_some_and(|prefill| prefill > target)
            {
                return Err(refuse(
                    "concurrency",
                    format!(
                        "profiling phase {name:?} authors a prefill concurrency above {target}"
                    ),
                ));
            }
            match spec {
                PhaseSpec::Concurrency { concurrency, .. } => *concurrency = target,
                PhaseSpec::Poisson { concurrency, .. }
                | PhaseSpec::NeymanScott { concurrency, .. }
                | PhaseSpec::BartlettLewis { concurrency, .. }
                | PhaseSpec::Cox { concurrency, .. }
                | PhaseSpec::Gamma { concurrency, .. }
                | PhaseSpec::Constant { concurrency, .. }
                | PhaseSpec::UserCentric { concurrency, .. }
                | PhaseSpec::FixedSchedule { concurrency, .. } => *concurrency = Some(target),
                // The AgentX lane plan is computed from this value during
                // preparation, and a source-paced source owns its own cap.
                PhaseSpec::AgenticReplay { .. } | PhaseSpec::SourcePaced { .. } => {
                    return Err(refuse(
                        "concurrency",
                        format!(
                            "profiling phase {name:?} derives its prepared lanes from concurrency"
                        ),
                    ));
                }
            }
            // For a document that AUTHORS `control.max`, a fork must refuse
            // exactly where re-preparing the document with this value authored
            // would refuse it. The adaptive bounds are the case the
            // phase-configuration builder does not cover: it accepts a
            // concurrency the controller would reject at `start`. A `control.max`
            // that preparation INFERRED from the old concurrency is not
            // re-derived here: the lowered spec keeps no "inferred" marker, so
            // the fork keeps (and is refused against) the old inferred maximum.
            // Known divergence.
            phases[index]
                .validate_adaptive_bounds()
                .map_err(|error| refuse("concurrency", format!("{name:?}: {error}")))?;
            validate_phase(phases, index, graph, "concurrency", &name)?;
        }
        if let Some(target) = overlay.request_rate {
            let spec = &mut phases[index];
            if spec.common().rate_series.is_some() {
                return Err(refuse(
                    "request_rate",
                    format!("profiling phase {name:?} authors a rate series"),
                ));
            }
            match spec {
                PhaseSpec::Poisson { rate, .. }
                | PhaseSpec::NeymanScott { rate, .. }
                | PhaseSpec::BartlettLewis { rate, .. }
                | PhaseSpec::Cox { rate, .. }
                | PhaseSpec::Gamma { rate, .. }
                | PhaseSpec::Constant { rate, .. } => *rate = target,
                _ => {
                    return Err(refuse(
                        "request_rate",
                        format!("profiling phase {name:?} is not a request-rate phase"),
                    ));
                }
            }
            validate_phase(phases, index, graph, "request_rate", &name)?;
        }
        applied += 1;
    }
    if applied == 0 {
        return Err(refuse(
            "phase",
            "the prepared workload has no profiling phase to load".to_owned(),
        ));
    }
    Ok(())
}

/// Re-validate one changed phase with the runtime that will execute it.
///
/// The failure is attributed to the knob just applied, because the phase was
/// valid before it: a validator error after `concurrency` is a concurrency
/// refusal, and one after `request_rate` is a rate refusal.
pub fn validate_phase(
    phases: &[PhaseSpec],
    index: usize,
    graph: bool,
    knob: &str,
    name: &str,
) -> Result<(), EmbedError> {
    if graph {
        crate::graph::phase_runtime::validate_graph_phases(phases)
            .map_err(|error| refuse(knob, format!("{name:?}: {error}")))
    } else {
        crate::scheduled_phase::policy::phase_config(
            &phases[index],
            crate::scheduled_phase::policy::phase_seamless_to_next(phases, index),
        )
        .map(|_| ())
        .map_err(|error| refuse(knob, format!("{name:?}: {error}")))
    }
}

pub fn refuse(field: &str, why: String) -> EmbedError {
    EmbedError::Unsupported {
        what: format!("load overlay {field}"),
        why,
    }
}

impl LoadOverlay {
    /// True when the overlay changes nothing.
    pub fn is_empty(&self) -> bool {
        self.concurrency.is_none() && self.request_rate.is_none()
    }

    /// Layer `next` over `self`: a field `next` sets replaces this one.
    pub fn then(&self, next: &LoadOverlay) -> LoadOverlay {
        LoadOverlay {
            concurrency: next.concurrency.or(self.concurrency),
            request_rate: next.request_rate.or(self.request_rate),
        }
    }

    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "concurrency": self.concurrency.map(std::num::NonZeroUsize::get),
            "request_rate": self.request_rate,
        })
    }
}
