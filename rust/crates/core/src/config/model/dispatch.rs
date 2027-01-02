// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Admission-strategy selector shared by the typed config model and runtime.
//!
//! `DispatchMode` is the `runtime.dispatch` selector for `workers>1` scheduled
//! execution. It is defined here in the leaf config crate so both the typed
//! Config-v2 model and `aiperf-engine` share one serde-stable enum without a
//! dependency cycle. [`resolve_dispatch`] is the single owner of what an
//! UNSET selector means; every consumer (runtime, dry-run transport,
//! distributed controller) resolves through it.
//!
//! `DispatchMode` is a closed set (no plugin tail), so it stays an enum, but
//! its serde goes through the shared [`normalize_ident`] seam: serialization
//! emits the canonical kebab-case spelling (wire-stable), while deserialization
//! accepts any case/separator variant that normalizes to it (`centralized` and
//! `CENTRALIZED` both decode to [`DispatchMode::Centralized`]). Whitespace is
//! preserved, so padded spellings are rejected.

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::registry::registry_id::normalize_ident;

use super::config::BenchmarkConfig;

/// Generate `normalize_ident`-based `Serialize`/`Deserialize` for a closed
/// discriminant enum. Serialization emits the canonical spelling verbatim;
/// deserialization matches `normalize_ident(input)` against the normalized
/// canonical of each variant, so spelling/case variants are accepted without
/// widening the emitted wire form.
macro_rules! normalized_wire_enum {
    ($name:ident { $($variant:ident => $wire:literal),+ $(,)? }) => {
        impl $name {
            /// Canonical wire spelling emitted on serialization.
            pub const fn as_wire(&self) -> &'static str {
                match self { $(Self::$variant => $wire),+ }
            }

            fn from_normalized(value: &str) -> Option<Self> {
                let normalized = normalize_ident(value);
                $(if normalized == normalize_ident($wire) {
                    return Some(Self::$variant);
                })+
                None
            }
        }

        impl Serialize for $name {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                serializer.serialize_str(self.as_wire())
            }
        }

        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                let value = String::deserialize(deserializer)?;
                Self::from_normalized(&value).ok_or_else(|| {
                    serde::de::Error::custom(format!(
                        concat!("unknown ", stringify!($name), " {:?}"),
                        value
                    ))
                })
            }
        }
    };
}

/// Admission strategy for `workers>1` scheduled execution.
///
/// There is no context-free default: an unset `runtime.dispatch` resolves
/// through [`resolve_dispatch`], which picks [`DispatchMode::Centralized`] (the
/// Python oracle's single-issuer `StickyCreditRouter` topology) wherever the
/// run can execute it.
///
/// The two modes trade throughput for fidelity to the authored load:
/// `Independent` partitions the load across worker threads, `Centralized`
/// issues it from one thread, so `Centralized` throughput is bounded by that
/// issuer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DispatchMode {
    /// Nothing is shared: request budget, concurrency, and rate are statically
    /// partitioned `1/workers`-ways up front, so each worker thread is an
    /// independent load generator. Fastest, and the aggregate is only
    /// approximate. Rate-paced phases stagger thread `k`'s schedule by
    /// `k * (thread-period / W)`, so a constant pattern's merged stream lands
    /// on the single-issuer `1/R` grid exactly; jittered patterns (Poisson/
    /// Gamma) de-burst from coincident batches into spread-apart copies of
    /// ONE renewal sequence — `W` identically-seeded (perfectly correlated)
    /// copies under an authored `random_seed`, merged CV near `√W`, since the
    /// arrival stream derives from the run root (a seedless run draws fresh
    /// entropy per thread instead).
    /// Neither is a byte-exact shared process: only
    /// [`DispatchMode::Centralized`]'s single issuer reproduces one renewal
    /// stream.
    Independent,
    /// One issuer stamps global order and ROUTES a credit to a worker without
    /// awaiting any individual request, after the Python `StickyCreditRouter`:
    /// the worker owns the whole round-trip and reports `FirstToken` /
    /// `CreditReturn` back out of band on one shared stream.
    ///
    /// A single issuer needs no cross-thread admission gate — it enforces the
    /// full worker-group-local cap directly — so aggregate concurrency and rate
    /// stay exact AND the authored inter-arrival distribution is reproduced,
    /// which `Independent`'s partitioned copies cannot do. Placement is
    /// deterministic: this is a router, not a shared queue workers pull from —
    /// the issuer picks a specific worker and routes to it via `send_credit`.
    ///
    /// The credit itself carries only identity — conversation, session, turn
    /// index — and the WORKER builds the request body, exactly as Python's
    /// `Credit` does. This applies to single-turn sessions; a continuation's
    /// body can splice the live model reply, which a worker replaying the
    /// dataset cannot reproduce, so multi-turn sessions keep issuer-side
    /// materialization and stay byte-identical.
    ///
    /// # It still does NOT reach `Independent`
    ///
    /// 95.6k requests/sec against `Independent`'s 276.8k, measured before
    /// processor-owned capture moved record joins, metric folds, and artifact
    /// writes off the issuer; the current ceiling is unmeasured. A profile of the
    /// pegged issuer thread attributed its per-request CPU to dataset sampling
    /// and body materialization (~29%), issuance accounting
    /// (~22%, of which routing and enqueue is only ~5%), and the credit-return
    /// drain with its capture bookkeeping and metric fold (~20%). What remains
    /// is per-request work a single issuer must do however requests reach
    /// workers; `Independent` is faster because its `W` loops each do a `1/W`
    /// share of it.
    ///
    /// Choose this mode for exact issuance order and arrival timing, not as a
    /// throughput mode. It is what an unset selector resolves to for a
    /// run (see [`resolve_dispatch`]).
    Centralized,
}

impl DispatchMode {
    /// Whether one issuer owns every credit of the worker group (the oracle's
    /// single-issuer topology), so run-level RNG streams such as request
    /// cancellation are drawn once rather than split per worker thread.
    pub const fn has_single_issuer(self) -> bool {
        matches!(self, Self::Centralized)
    }
}

normalized_wire_enum!(DispatchMode {
    Independent => "independent",
    Centralized => "centralized",
});

/// Resolve the effective dispatch mode of a run.
///
/// An authored `runtime.dispatch` always wins. An unset selector resolves to
/// [`DispatchMode::Centralized`] for every run, single-process and distributed
/// alike — the oracle's one-issuer topology, routing each credit to a worker
/// through the least-loaded sticky router. Centralized is always allowed to
/// run; there is no per-workload or per-topology fallback.
///
/// The one exception is a distributed (`worker_groups > 1`) run with a
/// `source_paced` phase, which resolves to [`DispatchMode::Independent`]: its
/// pace is a pure function of the graph source's seeded plan (stream slots and
/// global arrival offsets), so each worker group drives its own share of that
/// plan locally. The controller's issuer cannot reconstruct the source's pacing
/// and would force unpaced arrival on every group. An authored `centralized`
/// selector on such a run is refused by config validation instead of being
/// overridden here.
pub fn resolve_dispatch(cfg: &BenchmarkConfig) -> DispatchMode {
    let runtime = cfg.runtime.as_ref();
    if let Some(dispatch) = runtime.and_then(|runtime| runtime.dispatch) {
        return dispatch;
    }
    if is_distributed_source_paced(cfg) {
        return DispatchMode::Independent;
    }
    DispatchMode::Centralized
}

/// Whether any phase is `source_paced`, whatever the worker-group count.
///
/// The group-count precondition belongs to the dispatch decision, not to the
/// properties of a source-paced source: its plan is rooted in the profile's own
/// `seed` at any group count, so a derived run seed is inert for it and a graph
/// adapter may refuse one outright. The distributed controller's seed decision
/// uses this predicate; dispatch uses [`is_distributed_source_paced`].
pub fn has_source_paced_phase(cfg: &BenchmarkConfig) -> bool {
    cfg.phases.as_deref().is_some_and(|phases| {
        phases
            .iter()
            .any(|phase| matches!(phase.kind, super::phase::PhaseKind::SourcePaced { .. }))
    })
}

/// Whether `cfg` is a distributed run with any `source_paced` phase.
pub fn is_distributed_source_paced(cfg: &BenchmarkConfig) -> bool {
    cfg.runtime
        .as_ref()
        .is_some_and(|runtime| runtime.worker_groups > 1)
        && has_source_paced_phase(cfg)
}

#[cfg(test)]
mod tests {
    use super::DispatchMode;

    /// The wire spelling is what users type and what protocol-v2 round-trips.
    /// A rename here silently changes a public CLI surface, so pin both.
    #[test]
    fn every_mode_round_trips_its_wire_spelling() {
        for (mode, spelling) in [
            (DispatchMode::Independent, "\"independent\""),
            (DispatchMode::Centralized, "\"centralized\""),
        ] {
            let encoded = serde_json::to_string(&mode).expect("mode serializes");
            assert_eq!(encoded, spelling);
            let decoded: DispatchMode = serde_json::from_str(spelling).expect("mode deserializes");
            assert_eq!(decoded, mode);
        }
    }

    fn cfg(runtime: Option<serde_json::Value>) -> super::BenchmarkConfig {
        super::BenchmarkConfig {
            runtime: runtime.map(|mut runtime| {
                let object = runtime.as_object_mut().expect("runtime object");
                object.entry("workers").or_insert(serde_json::Value::Null);
                object
                    .entry("workers_min")
                    .or_insert(serde_json::Value::Null);
                object
                    .entry("worker_groups")
                    .or_insert(serde_json::json!(1));
                object.entry("ui").or_insert(serde_json::json!("none"));
                serde_json::from_value(runtime).expect("runtime decodes")
            }),
            ..Default::default()
        }
    }

    /// Unset dispatch is the oracle's single issuer for an ordinary
    /// single-process run; an authored mode always wins.
    #[test]
    fn unset_dispatch_resolves_to_centralized_for_a_single_process_run() {
        assert_eq!(
            super::resolve_dispatch(&cfg(None)),
            DispatchMode::Centralized
        );
        assert_eq!(
            super::resolve_dispatch(&cfg(Some(serde_json::json!({"workers": 4})))),
            DispatchMode::Centralized
        );
        for (spelling, mode) in [
            ("independent", DispatchMode::Independent),
            ("centralized", DispatchMode::Centralized),
        ] {
            assert_eq!(
                super::resolve_dispatch(&cfg(Some(serde_json::json!({
                    "dispatch": spelling, "worker_groups": 4
                })))),
                mode
            );
        }
    }

    #[test]
    fn unset_dispatch_resolves_to_centralized_for_distributed_runs() {
        assert_eq!(
            super::resolve_dispatch(&cfg(Some(serde_json::json!({"worker_groups": 2})))),
            DispatchMode::Centralized
        );
    }

    /// Centralized is always allowed to run: no workload or transport shape
    /// falls back to another mode.
    #[test]
    fn unset_dispatch_never_falls_back_for_single_process_runs() {
        let mut real_dry_run = cfg(None);
        real_dry_run.transport = Some(crate::config::model::transport::Transport::DryRun(
            Box::new(crate::config::model::transport::DryRunConfig {
                clock: Some("real".to_owned()),
                ..Default::default()
            }),
        ));
        assert_eq!(
            super::resolve_dispatch(&real_dry_run),
            DispatchMode::Centralized
        );
    }

    /// A distributed source_paced run paces each worker group's share of the
    /// source's plan locally, so an unset selector resolves autonomous; a
    /// single-process source_paced run and an authored selector are unchanged.
    #[test]
    fn unset_dispatch_resolves_independent_for_distributed_source_paced_runs() {
        let source_paced = |worker_groups: u32, dispatch: Option<&str>| {
            let mut runtime = serde_json::json!({"worker_groups": worker_groups});
            if let Some(dispatch) = dispatch {
                runtime["dispatch"] = serde_json::json!(dispatch);
            }
            let mut cfg = cfg(Some(runtime));
            cfg.phases = Some(vec![
                serde_json::from_value(serde_json::json!({
                    "name": "profiling", "type": "source_paced", "exclude_from_results": false,
                    "seamless": false
                }))
                .expect("source_paced phase decodes"),
            ]);
            cfg
        };
        assert_eq!(
            super::resolve_dispatch(&source_paced(2, None)),
            DispatchMode::Independent
        );
        assert!(super::is_distributed_source_paced(&source_paced(2, None)));
        assert_eq!(
            super::resolve_dispatch(&source_paced(1, None)),
            DispatchMode::Centralized
        );
        assert!(!super::is_distributed_source_paced(&source_paced(1, None)));
        assert_eq!(
            super::resolve_dispatch(&source_paced(2, Some("centralized"))),
            DispatchMode::Centralized
        );
    }

    #[test]
    fn spelling_variants_normalize_to_the_canonical_variant() {
        for spelling in ["centralized", "CENTRALIZED", "Centralized"] {
            let decoded: DispatchMode = serde_json::from_str(&format!("\"{spelling}\"")).unwrap();
            assert_eq!(decoded, DispatchMode::Centralized, "{spelling}");
        }
        for padded in ["  Centralized  ", " centralized", "centralized "] {
            assert!(
                serde_json::from_str::<DispatchMode>(&format!("\"{padded}\"")).is_err(),
                "{padded:?} must be rejected because normalization preserves whitespace"
            );
        }
    }

    #[test]
    fn unknown_variant_is_rejected() {
        assert!(serde_json::from_str::<DispatchMode>("\"bogus\"").is_err());
    }
}
