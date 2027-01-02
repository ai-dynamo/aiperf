// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Trait-factory registry for native accuracy benchmarks and graders.

use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use aiperf_workloads::accuracy::AccuracyError;
use {
    aiperf_results::accuracy::Grader, aiperf_results::accuracy::GraderError,
    aiperf_results::accuracy::GraderRegistration, aiperf_results::accuracy::grader_declarations,
};
use {
    aiperf_workloads::accuracy::benchmarks::AccuracyBenchmark,
    aiperf_workloads::accuracy::benchmarks::BenchmarkConfig,
    aiperf_workloads::accuracy::benchmarks::BenchmarkMetadata,
    aiperf_workloads::accuracy::benchmarks::BenchmarkProblem,
    aiperf_workloads::accuracy::benchmarks::BenchmarkRegistration,
    aiperf_workloads::accuracy::benchmarks::DatasetSource,
    aiperf_workloads::accuracy::benchmarks::benchmark_declarations,
};
// The grader records that populate `aiperf_results::accuracy::GRADER_REGISTRATIONS`
// live in the same crate as the slice (`aiperf_results::accuracy::graders`), so
// linking `aiperf-results` links them; no link-only import is needed.
use aiperf_core::model::exchange::wire::OpenAiChatMessage;
use aiperf_core::registry::declaration_origin::DeclarationOrigin;
use aiperf_core::registry::registry_id::normalize_ident;

/// Registers one built-in benchmark's planning descriptor. Accuracy runs only
/// in a build that links the live engine, so every descriptor is `live_only`.
macro_rules! accuracy_descriptor {
    ($name:literal, $aliases:expr) => {
        aiperf_core::register_descriptor!(aiperf_core::registry::descriptor::PluginDescriptor {
            family: aiperf_core::registry::descriptor::PluginFamily::Accuracy,
            name: $name,
            aliases: $aliases,
            options: &[],
            live_only: true,
        });
    };
}

// One planning descriptor per entry of `AccuracyRegistry::builtin()`, so
// canonical planning lists and gates benchmarks without linking this crate.
// `accuracy_descriptors_match_the_builtin_registry` pins the two together.
accuracy_descriptor!("aime", &[]);
accuracy_descriptor!("aime24", &["aime-2024"]);
accuracy_descriptor!("aime25", &["aime-2025"]);
accuracy_descriptor!("bigbench", &["bbh", "bigbench-hard"]);
accuracy_descriptor!("gpqa-diamond", &["gpqa_diamond"]);
accuracy_descriptor!("gsm8k", &[]);
accuracy_descriptor!("hellaswag", &[]);
accuracy_descriptor!(
    "lcb-codegeneration",
    &["lcb_codegeneration", "lcb:codegeneration"]
);
accuracy_descriptor!("math-500", &["math_500"]);
accuracy_descriptor!("mmlu", &[]);
accuracy_descriptor!("mmlu-pro", &["mmlu_pro"]);

/// Selected benchmark plugin and its defaults.
pub struct RegisteredBenchmark {
    /// Plugin metadata.
    pub metadata: &'static BenchmarkMetadata,
    /// Fresh concrete trait implementation.
    pub benchmark: Box<dyn AccuracyBenchmark>,
}

impl RegisteredBenchmark {
    /// Materializes problems and injects the user/default system prompt uniformly.
    ///
    /// The system prompt lands on BOTH problem surfaces, mirroring the pinned
    /// oracle conversion (`_convert_to_conversations`)
    /// and the retained worker: a leading system chat message, and a
    /// `"{system}\n\n"` prefix on the flat prompt used by completions
    /// endpoints and token accounting. An explicit empty override suppresses
    /// injection (the oracle's falsy-check semantics); the registered default
    /// is not substituted back in that case.
    pub fn load_problems(
        &self,
        source: &dyn DatasetSource,
        config: &BenchmarkConfig,
        system_prompt: Option<&str>,
    ) -> Result<Vec<BenchmarkProblem>, AccuracyError> {
        let mut problems = self.benchmark.load_problems(source, config)?;
        if let Some(prompt) = system_prompt
            .or(self.metadata.default_system_prompt)
            .filter(|prompt| !prompt.is_empty())
        {
            for problem in &mut problems {
                problem
                    .messages
                    .insert(0, OpenAiChatMessage::system(prompt));
                problem.prompt = format!("{prompt}\n\n{}", problem.prompt);
            }
        }
        Ok(problems)
    }
}

/// Crate path whose `module_path!()` marks an in-tree grader declaration.
const IN_TREE_GRADER_CRATE: &str = "aiperf_results::accuracy::graders";

/// Lookup spelling shared by every registry resolution: Unicode case and
/// `-`/`_` are insignificant; surrounding whitespace is preserved.
fn normalized(name: &str) -> String {
    normalize_ident(name)
}

/// Insert one declared spelling under the same normalized key used by lookup.
/// Repeating a spelling within one declaration is harmless; a collision between
/// declarations withdraws the key so no registration can win by link order.
fn insert_normalized<T>(
    lookup: &mut BTreeMap<String, T>,
    ambiguous: &mut BTreeSet<String>,
    kind: &'static str,
    spelling: &'static str,
    origin: DeclarationOrigin,
    registration: T,
    existing_origin: impl Fn(&T) -> DeclarationOrigin,
) {
    let key = normalized(spelling);
    if ambiguous.contains(&key) {
        return;
    }
    if let Some(existing) = lookup.get(&key).map(existing_origin) {
        if existing == origin {
            return;
        }
        tracing::warn!(
            kind,
            normalized_name = %key,
            first_module = existing.module,
            first_line = existing.line,
            conflicting_module = origin.module,
            conflicting_line = origin.line,
            "accuracy registry normalized name/alias conflict; refusing ambiguous lookup"
        );
        lookup.remove(&key);
        ambiguous.insert(key);
        return;
    }
    lookup.insert(key, registration);
}

/// Extensible benchmark registry. Names resolve to factories, so each run gets
/// independent concrete state and runtime code never switches on benchmark kinds.
pub struct AccuracyRegistry {
    benchmarks: BTreeMap<String, BenchmarkRegistration>,
    ambiguous_benchmarks: BTreeSet<String>,
    benchmark_spellings: Vec<&'static str>,
    canonical_names: Vec<&'static str>,
    canonical_plugin_ids: Vec<&'static str>,
    graders: BTreeMap<String, GraderRegistration>,
    ambiguous_graders: BTreeSet<String>,
    grader_spellings: Vec<&'static str>,
    canonical_grader_names: Vec<&'static str>,
    canonical_grader_plugin_ids: Vec<&'static str>,
}

impl AccuracyRegistry {
    fn empty() -> Self {
        Self {
            benchmarks: BTreeMap::new(),
            ambiguous_benchmarks: BTreeSet::new(),
            benchmark_spellings: Vec::new(),
            canonical_names: Vec::new(),
            canonical_plugin_ids: Vec::new(),
            graders: BTreeMap::new(),
            ambiguous_graders: BTreeSet::new(),
            grader_spellings: Vec::new(),
            canonical_grader_names: Vec::new(),
            canonical_grader_plugin_ids: Vec::new(),
        }
    }

    /// Builds the complete native in-tree benchmark registry.
    pub fn builtin() -> Self {
        let mut registry = Self::empty();
        for registration in benchmark_declarations() {
            registry.register(*registration);
        }
        registry.canonical_names.sort_unstable();
        registry.canonical_plugin_ids.sort_unstable();
        registry.benchmark_spellings.sort_unstable();
        registry.benchmark_spellings.dedup();
        for registration in grader_declarations() {
            registry.register_grader(*registration);
        }
        registry.canonical_grader_names.sort_unstable();
        registry.canonical_grader_plugin_ids.sort_unstable();
        registry.grader_spellings.sort_unstable();
        registry.grader_spellings.dedup();
        registry
    }

    fn register_grader(&mut self, registration: GraderRegistration) {
        self.canonical_grader_names.push(registration.name);
        self.canonical_grader_plugin_ids
            .push(registration.plugin_id);
        for spelling in
            std::iter::once(registration.name).chain(registration.aliases.iter().copied())
        {
            self.grader_spellings.push(spelling);
            insert_normalized(
                &mut self.graders,
                &mut self.ambiguous_graders,
                "grader",
                spelling,
                registration.origin,
                registration,
                |existing| existing.origin,
            );
        }
    }

    fn register(&mut self, registration: BenchmarkRegistration) {
        self.canonical_names.push(registration.metadata.name);
        self.canonical_plugin_ids
            .push(registration.metadata.plugin_id);
        for spelling in std::iter::once(registration.metadata.name)
            .chain(registration.metadata.aliases.iter().copied())
        {
            self.benchmark_spellings.push(spelling);
            insert_normalized(
                &mut self.benchmarks,
                &mut self.ambiguous_benchmarks,
                "benchmark",
                spelling,
                registration.origin,
                registration,
                |existing| existing.origin,
            );
        }
    }

    /// True when `name` resolves to a registered benchmark (canonical name or alias).
    ///
    /// Name-only admission for static config validation: it never constructs
    /// the benchmark, so `config validate` can reject an unregistered id
    /// without paying for a plugin instantiation.
    pub fn has_benchmark(&self, name: &str) -> bool {
        self.benchmarks.contains_key(normalized(name).as_str())
    }

    /// True when `name` resolves to a registered grader (canonical name or alias).
    ///
    /// Name-only admission, like [`Self::has_benchmark`]: availability is a
    /// runtime capability question (`Grader::check_available`), not an
    /// authoring one.
    pub fn has_grader(&self, name: &str) -> bool {
        self.graders.contains_key(normalized(name).as_str())
    }

    /// Resolves a canonical name or alias.
    pub fn benchmark(&self, name: &str) -> Result<RegisteredBenchmark, AccuracyError> {
        let key = normalized(name);
        let registration =
            self.benchmarks
                .get(key.as_str())
                .ok_or_else(|| AccuracyError::UnknownBenchmark {
                    name: name.to_string(),
                    available: self
                        .canonical_names
                        .iter()
                        .map(|name| (*name).to_string())
                        .collect(),
                })?;
        Ok(RegisteredBenchmark {
            metadata: registration.metadata,
            benchmark: (registration.factory)(),
        })
    }

    /// Canonical benchmark names in deterministic order.
    pub fn benchmark_names(&self) -> impl ExactSizeIterator<Item = &'static str> + '_ {
        self.canonical_names.iter().copied()
    }

    /// Every benchmark spelling this registry declares — canonical names and
    /// aliases — in deterministic order.
    ///
    /// These are the raw declared spellings retained for inventory and schema
    /// enumeration. Lookup indexes their normalized forms, so
    /// [`Self::has_benchmark`] additionally admits Unicode-case and `-`/`_`
    /// variants. The published Config-v2 schema enum is pinned against this
    /// raw set rather than against the (unbounded) accepted spellings.
    pub fn benchmark_spellings(&self) -> impl ExactSizeIterator<Item = &'static str> + '_ {
        self.benchmark_spellings.iter().copied()
    }

    /// Product plugin ids for every benchmark, in deterministic order.
    ///
    /// The plugin id is the oracle's `plugins.yaml` key for the same capability
    /// and the id `aiperf plugins accuracy_benchmark` lists. It is not always
    /// the canonical name: the native canonical name uses hyphens and, for the
    /// four inherited lighteval graders, a different word entirely.
    pub fn benchmark_plugin_ids(&self) -> impl ExactSizeIterator<Item = &'static str> + '_ {
        self.canonical_plugin_ids.iter().copied()
    }

    /// Resolves a benchmark name or alias to its product plugin id.
    ///
    /// This is the id `aiperf plugins accuracy_benchmark` lists, so the detail
    /// form can find the row it just printed.
    pub fn benchmark_plugin_id(&self, name: &str) -> Option<&'static str> {
        let normalized = normalize_ident(name);
        self.benchmarks
            .get(normalized.as_str())
            .map(|registration| registration.metadata.plugin_id)
    }

    /// Resolves a benchmark name or alias to its canonical name without
    /// materializing the benchmark, so an introspection surface can report the
    /// canonical id for a spelling [`Self::benchmark`] would accept.
    pub fn benchmark_canonical_name(&self, name: &str) -> Option<&'static str> {
        let normalized = normalize_ident(name);
        self.benchmarks
            .get(normalized.as_str())
            .map(|registration| registration.metadata.name)
    }

    /// Resolves a grader name or alias to a fresh implementation.
    pub fn grader(&self, name: &str) -> Result<Rc<dyn Grader>, GraderError> {
        let key = normalized(name);
        let registration =
            self.graders
                .get(key.as_str())
                .ok_or_else(|| GraderError::UnknownGrader {
                    name: name.to_string(),
                    available: self
                        .canonical_grader_names
                        .iter()
                        .map(|name| (*name).to_string())
                        .collect(),
                })?;
        let grader = (registration.factory)();
        grader.check_available()?;
        Ok(grader)
    }

    /// Canonical grader names in deterministic order.
    pub fn grader_names(&self) -> impl ExactSizeIterator<Item = &'static str> + '_ {
        self.canonical_grader_names.iter().copied()
    }

    /// Every grader spelling this registry declares — canonical names and
    /// aliases — in deterministic order.
    ///
    /// Raw declared spellings, like [`Self::benchmark_spellings`]; lookup uses
    /// their normalized forms and accepts Unicode-case and `-`/`_` variants,
    /// but not padded spellings.
    pub fn grader_spellings(&self) -> impl ExactSizeIterator<Item = &'static str> + '_ {
        self.grader_spellings.iter().copied()
    }

    /// Product plugin ids for every grader, in deterministic order.
    ///
    /// See [`Self::benchmark_plugin_ids`] for why this is not [`Self::grader_names`].
    pub fn grader_plugin_ids(&self) -> impl ExactSizeIterator<Item = &'static str> + '_ {
        self.canonical_grader_plugin_ids.iter().copied()
    }

    /// Resolves a grader name or alias to its product plugin id.
    ///
    /// This is the id `aiperf plugins accuracy_grader` lists, so the detail
    /// form can find the row it just printed.
    pub fn grader_plugin_id(&self, name: &str) -> Option<&'static str> {
        let normalized = normalize_ident(name);
        self.graders
            .get(normalized.as_str())
            .map(|registration| registration.plugin_id)
    }

    /// True when `name` resolves to a grader declared by the in-tree grader
    /// crate (`aiperf_results::accuracy::graders`) rather than one linked through the
    /// open registry.
    ///
    /// Only in-tree graders mirror the vendored oracle classes the grade/v1
    /// pool runs, so an extension that reuses an oracle id as its
    /// `export_name` must not be routed to (and silently replaced by) the
    /// oracle implementation.
    pub fn grader_is_in_tree(&self, name: &str) -> bool {
        self.graders
            .get(normalized(name).as_str())
            .is_some_and(|registration| {
                let module = registration.origin.module;
                module == IN_TREE_GRADER_CRATE
                    || module
                        .strip_prefix(IN_TREE_GRADER_CRATE)
                        .is_some_and(|rest| rest.starts_with("::"))
            })
    }

    /// Resolves a grader name or alias to its canonical name without
    /// constructing the grader, so an introspection surface can report the
    /// canonical id for a spelling [`Self::grader`] would accept.
    pub fn grader_canonical_name(&self, name: &str) -> Option<&'static str> {
        let normalized = normalize_ident(name);
        self.graders
            .get(normalized.as_str())
            .map(|registration| registration.name)
    }
}

impl Default for AccuracyRegistry {
    fn default() -> Self {
        Self::builtin()
    }
}

#[cfg(test)]
mod tests {
    use std::rc::Rc;

    use crate::capture::accuracy::registry::AccuracyRegistry;

    #[test]
    fn builtin_declarations_preserve_inventory_aliases_metadata_and_fresh_factories() {
        let registry = AccuracyRegistry::builtin();
        let resolved = registry.benchmark("mmlu_pro").unwrap();
        assert_eq!(resolved.metadata.name, "mmlu-pro");
        assert_eq!(resolved.metadata.default_grader, "mmlu-pro");
        assert_eq!(resolved.metadata.default_n_shots, 5);
        assert!(resolved.metadata.default_enable_cot);
        assert_eq!(resolved.benchmark.name(), "mmlu-pro");
        assert_eq!(registry.benchmark_names().len(), 11);
        assert_eq!(
            registry.grader("multiple_choice").unwrap().name(),
            "multiple-choice"
        );
        assert_eq!(registry.grader_names().len(), 9);

        let first = registry.grader("math").unwrap();
        let second = registry.grader("math").unwrap();
        assert!(!Rc::ptr_eq(&first, &second));
    }

    #[test]
    fn every_declared_benchmark_spelling_resolves_through_both_lookup_paths() {
        let registry = AccuracyRegistry::builtin();
        for spelling in registry.benchmark_spellings() {
            assert!(registry.has_benchmark(spelling), "{spelling}");
            let resolved = registry
                .benchmark(spelling)
                .unwrap_or_else(|error| panic!("{spelling} must resolve: {error}"));
            assert_eq!(
                registry.benchmark_plugin_id(spelling),
                Some(resolved.metadata.plugin_id),
                "{spelling}"
            );
            for variant in [spelling.to_uppercase(), spelling.replace('_', "-")] {
                assert!(registry.has_benchmark(&variant), "{variant}");
                assert_eq!(
                    registry
                        .benchmark(&variant)
                        .unwrap_or_else(|error| panic!("{variant} must resolve: {error}"))
                        .metadata
                        .name,
                    resolved.metadata.name,
                    "{variant}"
                );
            }
        }
        for padded in [" mmlu", "mmlu ", " bigbench-hard "] {
            assert!(!registry.has_benchmark(padded), "{padded:?}");
            assert!(registry.benchmark(padded).is_err(), "{padded:?}");
        }
    }

    #[test]
    fn normalized_registration_collisions_fail_closed() {
        use aiperf_core::registry::declaration_origin::DeclarationOrigin;

        fn origin(module: &'static str) -> DeclarationOrigin {
            DeclarationOrigin {
                module,
                line: 1,
                column: 1,
                implementation: "test",
            }
        }

        let first = origin("first");
        let second = origin("second");
        let mut lookup = std::collections::BTreeMap::new();
        let mut ambiguous = std::collections::BTreeSet::new();
        for (spelling, registration) in [
            ("shared-name", first),
            ("SHARED_NAME", first),
            ("Shared-Name", second),
            ("shared_name", first),
        ] {
            super::insert_normalized(
                &mut lookup,
                &mut ambiguous,
                "benchmark",
                spelling,
                registration,
                registration,
                |existing| *existing,
            );
        }
        assert!(!lookup.contains_key("shared_name"));
        assert!(ambiguous.contains("shared_name"));
    }

    #[test]
    fn plugin_ids_are_the_oracle_yaml_keys() {
        // The oracle's `plugins.yaml` keys for the same capabilities. The four
        // inherited lighteval graders are renamed natively, so the plugin id is
        // not derivable from the canonical name.
        let registry = AccuracyRegistry::builtin();
        assert_eq!(
            registry.grader_plugin_ids().collect::<Vec<_>>(),
            vec![
                "code_execution",
                "exact_match",
                "lighteval_expr",
                "lighteval_gpqa",
                "lighteval_gsm8k",
                "lighteval_latex",
                "math",
                "mmlu_pro",
                "multiple_choice",
            ]
        );
        assert_eq!(
            registry.benchmark_plugin_ids().collect::<Vec<_>>(),
            vec![
                "aime",
                "aime24",
                "aime25",
                "bigbench",
                "gpqa_diamond",
                "gsm8k",
                "hellaswag",
                "lcb_codegeneration",
                "math_500",
                "mmlu",
                "mmlu_pro",
            ]
        );
    }
}

#[cfg(test)]
mod descriptor_tests {
    use aiperf_core::registry::descriptor::{PLUGIN_DESCRIPTORS, PluginFamily};

    use super::AccuracyRegistry;

    /// Every built-in benchmark has exactly one `live_only` accuracy
    /// descriptor with its canonical name and aliases, and no descriptor
    /// names a benchmark the registry lacks.
    #[test]
    fn accuracy_descriptors_match_the_builtin_registry() {
        let registry = AccuracyRegistry::builtin();
        let mut expected = registry
            .benchmark_names()
            .map(|name| {
                let registered = registry.benchmark(name).expect("registered benchmark");
                (name, registered.metadata.aliases.to_vec())
            })
            .collect::<Vec<_>>();
        expected.sort();
        let mut actual = PLUGIN_DESCRIPTORS
            .iter()
            .filter(|descriptor| descriptor.family == PluginFamily::Accuracy)
            .inspect(|descriptor| assert!(descriptor.live_only, "{}", descriptor.name))
            .map(|descriptor| (descriptor.name, descriptor.aliases.to_vec()))
            .collect::<Vec<_>>();
        actual.sort();
        assert_eq!(actual, expected);
    }
}
