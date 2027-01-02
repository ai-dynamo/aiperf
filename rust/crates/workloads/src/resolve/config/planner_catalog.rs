// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! The accepted `adaptive_search.planner` vocabulary and its product copy.
//!
//! One owner for the names the config validator accepts and the names
//! `aiperf plugins search_planners` lists, so an accepted planner cannot be
//! undiscoverable and a listed planner cannot be unaccepted. The oracle
//! declares the same four planners under its `search_planner` plugin category
//! (`plugins.yaml`), so the descriptions
//! are a projection of that declaration rather than invented copy. Each is
//! whitespace-collapsed to one line because the native listing renders one row
//! per planner (pinned ai-dynamo/aiperf @ ea6756d171).

/// One planner `adaptive_search.planner` accepts.
pub struct SearchPlannerDescriptor {
    /// The `--search-planner` / `adaptiveSearch.planner` value.
    pub id: &'static str,
    /// The oracle's declaration text, whitespace-collapsed to one line.
    pub description: &'static str,
}

/// Every accepted planner, in the oracle's declaration order.
pub const SEARCH_PLANNERS: &[SearchPlannerDescriptor] = &[
    SearchPlannerDescriptor {
        id: "bayesian",
        description: "Curated adaptive-search preset. Subclass of OptunaSearchPlanner that uses the \
                      optional BoTorch sampler when available, selecting \
                      `optuna_acquisition=qlognei` (single-objective) or \
                      `optuna_acquisition=qlognehvi` (multi-objective) automatically. When the \
                      optional BoTorch stack is unavailable, the preset logs a warning and falls \
                      back to Optuna's core TPE sampler so adaptive search still works from the \
                      default install. Under `--search-planner=optuna`, the same fallback applies \
                      only when BoTorch was implicit; explicit BoTorch sampler requests raise when \
                      the optional stack is unavailable.",
    },
    SearchPlannerDescriptor {
        id: "monotonic_sla",
        description: "1D-optimized exponential-probe + bisection planner for SLA-saturation \
                      search. Mirrors perf_analyzer's `--binary-search`. O(log N) versus BO's O(N) \
                      on 1D feasibility-only problems. Requires exactly one integer search-space \
                      dimension and at least one SLA filter; rejects multi-dimensional or \
                      empty-filter configs at construction. No heavy dependencies.",
    },
    SearchPlannerDescriptor {
        id: "smooth_isotonic",
        description: "1D smooth-isotonic SLA-saturation planner. Composition: PAVA denoises noisy \
                      probe margins, PCHIP interpolates the denoised points, root-find recovers \
                      the saturation boundary. Strictly more accurate than monotonic_sla under \
                      noise. Cliff guard reports `boundary_type: cliff` for prefill-prioritizing \
                      servers where the curve is genuinely discontinuous. Python AIPerf's opt-in \
                      Phase-3 replicate phase (its `--sla-replicates`, bootstrap CI) is not \
                      implemented by the installed native product, which refuses a nonzero \
                      slaReplicates. Same dependency footprint as monotonic_sla — only scipy \
                      (already required).",
    },
    SearchPlannerDescriptor {
        id: "optuna",
        description: "Optuna-backed adaptive outer-loop planner with explicit sampler and \
                      acquisition selection. Default sampler is `TPESampler` (Optuna 3.0+ native \
                      constraints, ships with Optuna core). `GPSampler` is selectable via \
                      `--optuna-sampler gp` for native GP-EI semantics with native inequality \
                      constraints (Optuna 4.2+). `BoTorchSampler` is selectable via \
                      `--optuna-sampler botorch` for modern qLogNEI / qLogNEHVI acquisitions; when \
                      this sampler is chosen, the GP surrogate uses the Hvarfner-DSP Matern-5/2 \
                      kernel (arXiv:2402.02229) automatically. Power-user entry point; \
                      `--search-planner=bayesian` is the curated alternative for users who don't \
                      want to choose sampler/acquisition. Optuna core is installed by default; \
                      BoTorch requires the optional `botorch` extra.",
    },
];

/// Whether `planner` is an accepted `adaptive_search.planner` value.
pub fn is_search_planner(planner: &str) -> bool {
    SEARCH_PLANNERS
        .iter()
        .any(|descriptor| descriptor.id == planner)
}

/// The accepted ids as an English list (`a, b, c, or d`), for the refusal
/// messages the config validator and the `--search-planner` flag raise. Both
/// render the same catalog, so a message cannot name a planner the catalog
/// does not accept, or omit one it does.
pub fn accepted_planner_list() -> String {
    let ids = SEARCH_PLANNERS
        .iter()
        .map(|descriptor| descriptor.id)
        .collect::<Vec<_>>();
    match ids.split_last() {
        Some((last, rest)) if !rest.is_empty() => format!("{}, or {last}", rest.join(", ")),
        Some((last, _)) => (*last).to_owned(),
        None => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_matches_the_oracle_declaration() {
        let ids = SEARCH_PLANNERS
            .iter()
            .map(|descriptor| descriptor.id)
            .collect::<Vec<_>>();
        assert_eq!(
            ids,
            ["bayesian", "monotonic_sla", "smooth_isotonic", "optuna"],
            "the oracle's search_planner category declares exactly these four, in this order"
        );
    }

    #[test]
    fn every_descriptor_is_a_single_nonempty_line() {
        for descriptor in SEARCH_PLANNERS {
            assert!(
                !descriptor.description.is_empty(),
                "{} has no description",
                descriptor.id
            );
            assert!(
                !descriptor.description.contains('\n'),
                "{} renders as one table row, so its description must be one line",
                descriptor.id
            );
        }
    }

    #[test]
    fn membership_follows_the_catalog_exactly() {
        for descriptor in SEARCH_PLANNERS {
            assert!(is_search_planner(descriptor.id), "{}", descriptor.id);
        }
        // `multi_tier` is a helper-side wire name the oracle never accepts as an
        // authored planner, and a near miss is not an accepted name.
        for rejected in ["multi_tier", "Bayesian", "bayesian ", ""] {
            assert!(!is_search_planner(rejected), "{rejected:?}");
        }
    }

    #[test]
    fn accepted_list_names_every_planner_and_nothing_else() {
        assert_eq!(
            accepted_planner_list(),
            "bayesian, monotonic_sla, smooth_isotonic, or optuna"
        );
    }

    #[test]
    fn a_planner_description_does_not_promise_what_this_binary_refuses() {
        // the sibling `sweep` config module refuses a nonzero `slaReplicates`
        // for `smooth_isotonic` because the replicate phase is not
        // implemented, so the listing must say so rather than repeat the
        // oracle's unqualified promise of a bootstrap CI.
        let smooth = SEARCH_PLANNERS
            .iter()
            .find(|descriptor| descriptor.id == "smooth_isotonic")
            .expect("smooth_isotonic is declared");
        assert!(
            smooth.description.contains("not implemented"),
            "{}",
            smooth.description
        );
    }
}
