// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The compiled search-recipe catalog: the names `--search-recipe` accepts and
//! the descriptions the product declares for them.
//!
//! The oracle resolves a recipe name through its `search_recipe` plugin
//! category in `plugins.yaml`, so its introspection and
//! refusal surfaces read the same declaration. Native AIPerf compiles the
//! recipes into the binary, so this table is that declaration: it is the one
//! owner of the accepted name set, read by `--search-recipe` validation and by
//! `aiperf plugins` introspection.
//!
//! Name matching reproduces the oracle's `_normalize_name`
//! (`plugins.py` -> `extensible_enums._normalize_name`): Unicode-lowercased
//! with `-` folded to `_`, so `max-throughput-ttft-sla`, `MAX_THROUGHPUT_TTFT_SLA`
//! and `max_throughput_ttft_sla` all resolve to the same recipe. Lookup returns
//! the canonical descriptor, and callers use [`SearchRecipeDescriptor::name`]
//! for semantic selection — which expansion arm, which Pareto axes, which
//! scenario policy. Emitted identity is a separate concern: the sweep config's
//! `recipe_name` and `search_history.json` keep the spelling the user typed,
//! matching the oracle's projection of the raw CLI value.
//!
//! Adding a recipe means adding a row here, its expansion arm in the CLI host
//! (`aiperf::profile`), and — when it declares axes — its entry in
//! `aiperf::sweep::pareto::resolve_pareto_axes`.

/// One compiled search recipe.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SearchRecipeDescriptor {
    /// The name `--search-recipe` accepts.
    pub name: &'static str,
    /// The product description (oracle `plugins.yaml` `search_recipe`
    /// description, whitespace-collapsed to one line).
    pub description: &'static str,
}

/// Every compiled search recipe, in the oracle's declaration order.
pub const SEARCH_RECIPES: &[SearchRecipeDescriptor] = &[
    SearchRecipeDescriptor {
        name: "max-throughput-ttft-sla",
        description: "Maximize output_token_throughput at the highest concurrency where p95 \
                      TTFT stays under --ttft-sla-ms. Bayesian-optimized over concurrency.",
    },
    SearchRecipeDescriptor {
        name: "max-throughput-itl-sla",
        description: "Maximize output_token_throughput at the highest concurrency where p95 \
                      ITL stays under --itl-sla-ms. Bayesian-optimized over concurrency.",
    },
    SearchRecipeDescriptor {
        name: "concurrency-ramp",
        description: "Ramp concurrency log-spaced over [1, 1000] and detect the first \
                      concurrency where p99 request_latency degrades past baseline * (1 + \
                      --degradation-threshold).",
    },
    SearchRecipeDescriptor {
        name: "prefill-ttft-curve",
        description: "Sweep ISL log-spaced at concurrency=1; fit TTFT vs ISL with a linear \
                      regression (quadratic fallback when r^2 < 0.85).",
    },
    SearchRecipeDescriptor {
        name: "decode-itl-curve",
        description: "Sweep concurrency x OSL grid; fit ITL surface (axis-aligned grid with \
                      nulls for unmeasured cells) and emit decode_itl_surface.json.",
    },
    SearchRecipeDescriptor {
        name: "max-concurrency-under-sla",
        description: "Find the highest concurrency where all SLA filters pass. Default \
                      smooth-isotonic 1D SLA-saturation search; use --search-style \
                      {smooth_isotonic|monotonic|bo|optuna|grid}.",
    },
    SearchRecipeDescriptor {
        name: "pareto-sweep",
        description: "Sweep paired ISL/OSL workload shapes across a concurrency list; emit a \
                      Pareto frontier (request_latency p95 vs output_token_throughput avg).",
    },
    SearchRecipeDescriptor {
        name: "max-goodput-under-slo",
        description: "Maximize goodput at the highest concurrency where >=X% of requests \
                      satisfy simultaneous TTFT/TPOT/E2E per-request SLOs. Bayesian-optimized; \
                      canonical DistServe formulation. Requires --ttft-sla-ms, --tpot-sla-ms, \
                      --e2e-sla-ms; attainment fraction defaults to 0.95.",
    },
];

/// The oracle's plugin-name normalization: lowercase, `-` folded to `_`.
///
/// Deliberately no trimming — the oracle's `_normalize_name` does not trim
/// either, so a padded name stays unregistered in both products.
fn normalize(name: &str) -> String {
    aiperf_core::registry::registry_id::normalize_ident(name)
}

/// Look up a compiled recipe by name, matching the oracle's normalized form.
///
/// Returns the canonical descriptor, so callers can select on
/// [`SearchRecipeDescriptor::name`] without depending on the user's spelling.
#[must_use]
pub fn find(name: &str) -> Option<&'static SearchRecipeDescriptor> {
    let wanted = normalize(name);
    SEARCH_RECIPES
        .iter()
        .find(|recipe| normalize(recipe.name) == wanted)
}

/// Whether `name` resolves to a compiled recipe.
#[must_use]
pub fn is_registered(name: &str) -> bool {
    find(name).is_some()
}

/// The canonical spelling of `name`, if it resolves.
///
/// Use this for semantic decisions that must not depend on the user's
/// spelling; keep the raw spelling for emitted identity (the sweep config's
/// `recipe_name` and `search_history.json`), which the oracle also preserves.
#[must_use]
pub fn canonical(name: &str) -> Option<&'static str> {
    find(name).map(|recipe| recipe.name)
}

/// The accepted recipe names, sorted, for refusal diagnostics.
#[must_use]
pub fn sorted_names() -> Vec<&'static str> {
    let mut names: Vec<&'static str> = SEARCH_RECIPES.iter().map(|recipe| recipe.name).collect();
    names.sort_unstable();
    names
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_matches_the_oracle_declaration() {
        // Oracle `plugins.yaml` `search_recipe` category.
        assert_eq!(
            sorted_names(),
            vec![
                "concurrency-ramp",
                "decode-itl-curve",
                "max-concurrency-under-sla",
                "max-goodput-under-slo",
                "max-throughput-itl-sla",
                "max-throughput-ttft-sla",
                "pareto-sweep",
                "prefill-ttft-curve",
            ]
        );
    }

    #[test]
    fn every_descriptor_is_unique_and_described() {
        let mut seen = std::collections::BTreeSet::new();
        for recipe in SEARCH_RECIPES {
            assert!(seen.insert(recipe.name), "duplicate recipe {}", recipe.name);
            assert!(
                !recipe.description.trim().is_empty(),
                "recipe {} has no description",
                recipe.name
            );
            assert!(
                !recipe.description.contains('\n'),
                "recipe {} description must be one line",
                recipe.name
            );
        }
    }

    #[test]
    fn lookup_matches_the_oracle_normalization() {
        // Oracle `_normalize_name`: lowercase, dashes folded to underscores.
        assert!(is_registered("pareto-sweep"));
        assert!(is_registered("pareto_sweep"));
        assert!(is_registered("Pareto_Sweep"));
        assert!(is_registered("MAX-THROUGHPUT-TTFT-SLA"));
        assert_eq!(
            find("MAX_THROUGHPUT_TTFT_SLA").map(|recipe| recipe.name),
            Some("max-throughput-ttft-sla"),
            "lookup returns the canonical descriptor"
        );
        assert_eq!(canonical("PARETO_SWEEP"), Some("pareto-sweep"));
        assert_eq!(canonical("pareto-sweep"), Some("pareto-sweep"));
        assert_eq!(canonical("no-such-recipe"), None);
        assert!(!is_registered("no-such-recipe"));
        assert!(!is_registered(""));
        // The oracle does not trim, so a padded name stays unregistered.
        assert!(!is_registered(" pareto-sweep"));
    }
}
