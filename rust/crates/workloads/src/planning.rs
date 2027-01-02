// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Workload-owned hosted planning and pure registry-option validation.
//!
//! The validation implementation operates on a read-only catalog projection, so
//! live execution and hosted preparation can share its rules without sharing
//! live transport factories or results registries.

use std::collections::{BTreeMap, BTreeSet};

use aiperf_core::config::model::BenchmarkRun;
use aiperf_core::config::model::dataset::{CacheBustTarget, Dataset};
use aiperf_core::config::model::phase::PhaseKind;
use aiperf_core::config::model::transport::Transport;
use aiperf_core::config::model::workload_kind::workload_kind;
use aiperf_core::endpoints::EndpointRegistry;
use aiperf_core::model::exchange::catalog::{
    DRY_RUN_TRANSPORT_DESCRIPTOR, ONLINE_GRPC_TRANSPORT_DESCRIPTOR,
    ONLINE_HTTP_TRANSPORT_DESCRIPTOR, SAGEMAKER_TRANSPORT_DESCRIPTOR, TransportDescriptor,
    WEBSOCKET_TRANSPORT_DESCRIPTOR,
};
use aiperf_core::registry::registry_option::CanonicalOptionId;
use aiperf_core::registry::registry_option::Capability;
use aiperf_core::registry::registry_option::CapabilityRequirement;
use aiperf_core::registry::registry_option::CategoryLocalDeferral;
use aiperf_core::registry::registry_option::CategoryLocalRule;
use aiperf_core::registry::registry_option::ConstraintPredicate;
use aiperf_core::registry::registry_option::ConstraintRelation;
use aiperf_core::registry::registry_option::ConstraintSubject;
use aiperf_core::registry::registry_option::OptionConstraint;
use aiperf_core::registry::registry_option::RegistryCapabilityProjection;
use aiperf_core::registry::registry_option::RegistryCategory;
use aiperf_core::registry::registry_option::RegistryComponentId;
use aiperf_core::registry::registry_option::RegistryConstraintSet;
use aiperf_core::registry::registry_option::RegistryDiagnostic;
use aiperf_core::registry::registry_option::RegistryProjectionError;
use aiperf_core::registry::registry_option::RegistryRuleId;
use aiperf_core::registry::registry_option::RegistrySubject;
use anyhow::{Context, Result, anyhow};

use crate::dataset::SamplerRegistry;
use crate::dataset::loaders::LoaderRegistry;
use crate::resolve::options::canonical_plan::PlanningCatalog;

/// Read-only registry facts consumed by neutral resolved-run validation.
///
/// This is an internal cross-crate projection, not an extension point for
/// hosted callers. Implementations must return the exact frozen composition;
/// absent components fail closed during selection.
#[doc(hidden)]
pub trait RegistryValidationView {
    /// Registered dataset formats.
    fn dataset_formats(&self) -> &LoaderRegistry;
    /// Registered conversation samplers.
    fn samplers(&self) -> &SamplerRegistry;
    /// Registered endpoint descriptors and aliases.
    fn endpoints(&self) -> &EndpointRegistry;
    /// Static transport descriptors in deterministic ID order.
    fn transport_descriptors(&self) -> Vec<&'static TransportDescriptor>;
    /// Composed exporter identifiers.
    fn exporter_ids(&self) -> Vec<&str>;
    /// Composed workload identifiers.
    fn workload_ids(&self) -> Vec<&str>;
    /// Category-owned declarative constraints.
    fn option_constraint_sets(&self) -> &[RegistryConstraintSet];
    /// Selected-component capability facts.
    fn option_capability_projections(&self) -> &[RegistryCapabilityProjection];
    /// Explicit data-dependent validation deferrals.
    fn option_deferrals(&self) -> &[CategoryLocalDeferral];
    /// Pure category-local rules.
    fn category_local_rules(&self) -> &[CategoryLocalRule];
}

/// Descriptor-only builtin transport facts, in the same deterministic ID order
/// as the live registry. These are validation data, never factory instances.
static HOSTED_TRANSPORTS: [&TransportDescriptor; 5] = [
    &DRY_RUN_TRANSPORT_DESCRIPTOR,
    &ONLINE_GRPC_TRANSPORT_DESCRIPTOR,
    &ONLINE_HTTP_TRANSPORT_DESCRIPTOR,
    &SAGEMAKER_TRANSPORT_DESCRIPTOR,
    &WEBSOCKET_TRANSPORT_DESCRIPTOR,
];

struct HostedPlanningCatalog {
    endpoints: EndpointRegistry,
    dataset_formats: LoaderRegistry,
    samplers: SamplerRegistry,
    option_constraint_sets: Vec<RegistryConstraintSet>,
    option_capability_projections: Vec<RegistryCapabilityProjection>,
    option_deferrals: Vec<CategoryLocalDeferral>,
    category_local_rules: Vec<CategoryLocalRule>,
}

impl HostedPlanningCatalog {
    fn builtin() -> Result<Self> {
        let endpoints = EndpointRegistry::builtin()?;
        crate::dataset::link();
        let dataset_formats = LoaderRegistry::with_builtin_formats()?;
        let samplers = SamplerRegistry::with_builtin_strategies()?;

        let mut option_constraint_sets = vec![
            crate::dataset::loader::dataset_format_option_constraints()?,
            aiperf_core::endpoints::EndpointDescriptor::option_constraints()?,
            crate::dataset::sampler::sampler_option_constraints()?,
            transport_option_constraints()?,
        ];
        for constraint in option_constraint_sets
            .iter()
            .flat_map(RegistryConstraintSet::constraints)
        {
            validate_supported_constraint(constraint)?;
        }
        option_constraint_sets.sort();

        let mut option_capability_projections = endpoints
            .descriptors()
            .map(|descriptor| descriptor.option_capability_projection())
            .collect::<Vec<_>>();
        for name in dataset_formats.names() {
            option_capability_projections.push(
                dataset_formats
                    .option_capability_projection(name)
                    .with_context(|| {
                        format!("projecting dataset-format option capabilities for {name:?}")
                    })?,
            );
        }
        for name in samplers.names() {
            option_capability_projections.push(
                samplers
                    .option_capability_projection(name)
                    .with_context(|| {
                        format!("projecting sampler option capabilities for {name:?}")
                    })?,
            );
        }
        for descriptor in HOSTED_TRANSPORTS {
            option_capability_projections.push(transport_option_capability_projection(descriptor)?);
        }
        option_capability_projections.sort();

        let mut option_deferrals = builtin_endpoint_option_deferrals().to_vec();
        option_deferrals.sort();
        let mut category_local_rules = vec![
            category_local_rule(
                "dataset_format.selected.v1",
                "dataset.format",
                RegistryCategory::DatasetFormat,
                "selected dataset format must resolve in the composed loader registry",
            ),
            category_local_rule(
                "endpoint.selected.v1",
                "endpoint.type",
                RegistryCategory::Endpoint,
                "selected endpoint must resolve to one canonical composed descriptor",
            ),
            category_local_rule(
                "endpoint.default_profile.v1",
                "endpoint.profile",
                RegistryCategory::Endpoint,
                "resolved runs must contain a default endpoint profile",
            ),
            category_local_rule(
                "sampler.selected.v1",
                "dataset.sampling",
                RegistryCategory::Sampler,
                "selected sampler must resolve in the composed sampler registry",
            ),
            category_local_rule(
                "transport.selected.v1",
                "transport.type",
                RegistryCategory::Transport,
                "selected transport must resolve in the composed transport registry",
            ),
        ];
        category_local_rules.sort();

        let catalog = Self {
            endpoints,
            dataset_formats,
            samplers,
            option_constraint_sets,
            option_capability_projections,
            option_deferrals,
            category_local_rules,
        };
        // Validate completeness and uniqueness before publishing the static
        // catalog. No partial composition may become visible to preparation.
        RegistryOptionInventory::from_registry(&catalog)?;
        Ok(catalog)
    }
}

impl RegistryValidationView for HostedPlanningCatalog {
    fn dataset_formats(&self) -> &LoaderRegistry {
        &self.dataset_formats
    }

    fn samplers(&self) -> &SamplerRegistry {
        &self.samplers
    }

    fn endpoints(&self) -> &EndpointRegistry {
        &self.endpoints
    }

    fn transport_descriptors(&self) -> Vec<&'static TransportDescriptor> {
        HOSTED_TRANSPORTS.to_vec()
    }

    fn exporter_ids(&self) -> Vec<&str> {
        // Preparation owns no results registry. An authored results plugin is
        // therefore uncomposed and fails closed rather than passing silently.
        Vec::new()
    }

    fn workload_ids(&self) -> Vec<&str> {
        // Agent, static-accuracy, and shadow-replay workloads are refused before
        // canonical preparation; these are the only hosted execution kinds.
        vec!["graph", "scheduled"]
    }

    fn option_constraint_sets(&self) -> &[RegistryConstraintSet] {
        &self.option_constraint_sets
    }

    fn option_capability_projections(&self) -> &[RegistryCapabilityProjection] {
        &self.option_capability_projections
    }

    fn option_deferrals(&self) -> &[CategoryLocalDeferral] {
        &self.option_deferrals
    }

    fn category_local_rules(&self) -> &[CategoryLocalRule] {
        &self.category_local_rules
    }
}

impl aiperf_core::registry::registry_option::RegistryOptionValidation for HostedPlanningCatalog {
    fn validate_registry_options(
        &self,
        run: &BenchmarkRun,
    ) -> std::result::Result<(), RegistryDiagnostic> {
        RegistryOptionValidator::new(self)
            .map_err(|error| {
                RegistryDiagnostic::new(
                    canonical_option("registry.composition"),
                    RegistrySubject::new(
                        RegistryCategory::Endpoint,
                        registry_component("registry"),
                    ),
                    registry_rule("registry.composition.v1"),
                    error.to_string(),
                )
            })?
            .validate(run)
    }
}

fn catalog() -> Result<&'static HostedPlanningCatalog> {
    static CATALOG: std::sync::OnceLock<std::result::Result<HostedPlanningCatalog, String>> =
        std::sync::OnceLock::new();
    CATALOG
        .get_or_init(|| HostedPlanningCatalog::builtin().map_err(|error| format!("{error:#}")))
        .as_ref()
        .map_err(|error| anyhow!("compose the hosted planning catalog: {error}"))
}

/// Borrow the time-free builtin catalog used by canonical hosted preparation.
pub(super) fn planning_catalog() -> Result<PlanningCatalog<'static>> {
    let catalog = catalog()?;
    Ok(PlanningCatalog {
        endpoints: &catalog.endpoints,
        dataset_formats: &catalog.dataset_formats,
        registry_options: catalog,
    })
}

/// Select a builtin transport from URL scheme metadata without constructing it.
pub(super) fn transport_for_url(url: &str) -> Result<&'static str> {
    let scheme = url_scheme(url);
    HOSTED_TRANSPORTS
        .into_iter()
        .find(|descriptor| descriptor.url_schemes.contains(&scheme.as_str()))
        .map(|descriptor| descriptor.id)
        .ok_or_else(|| {
            anyhow!(
                "No transport found for URL scheme '{scheme}' in: {}",
                aiperf_core::model::exchange::redact::redact_url(url)
            )
        })
}

/// Lowercased scheme of `url`, defaulting to `http`.
///
/// Reproduces the oracle's `urlparse` handling in `detect_transport_from_url` (pinned ai-dynamo/aiperf @ 62510dc2b)
/// syntactically rather than semantically, because the two disagree on
/// degenerate inputs:
///
/// * the oracle re-reads the value as `http://{url}` whenever it parses a
///   scheme but no netloc, and a netloc requires a non-empty authority behind
///   `//`. So `localhost:8765` (scheme `localhost`, no authority), `ws:8000`
///   (no `//`), `unix:///path` (empty authority) and `http://` all resolve to
///   `http` — while `grpc://host:50051` resolves to `grpc`;
/// * a value with no scheme at all (`localhost`, `/path/to/file.sock`, the
///   empty string) defaults to `http`.
///
/// A `url::Url` parse would instead treat WHATWG *special* schemes as
/// carrying an authority without `//` (`ws:host` parses with host `host`), so
/// it would report `ws` where the oracle reports `http`.
///
/// The oracle's `urlsplit` also strips leading C0 controls and spaces and
/// removes every tab, carriage return and newline before parsing, so
/// `"\tftp://host"` is `ftp` there and not `http`.
#[must_use]
pub fn url_scheme(url: &str) -> String {
    let normalized = url
        .trim_start_matches(|ch: char| ch <= ' ')
        .replace(['\t', '\r', '\n'], "");
    let url = normalized.as_str();
    let Some((scheme, rest)) = url.split_once(':') else {
        return "http".to_owned();
    };
    let mut chars = scheme.chars();
    let is_scheme = chars
        .next()
        .is_some_and(|first| first.is_ascii_alphabetic())
        && chars.all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '+' | '-' | '.'));
    if !is_scheme {
        return "http".to_owned();
    }
    // The oracle's netloc is the authority between `//` and the next `/`, `?`
    // or `#`; an empty one makes it re-read the value as an http URL.
    let Some(after_slashes) = rest.strip_prefix("//") else {
        return "http".to_owned();
    };
    let authority = after_slashes
        .split(['/', '?', '#'])
        .next()
        .unwrap_or_default();
    if authority.is_empty() {
        return "http".to_owned();
    }
    scheme.to_ascii_lowercase()
}

/// One category rule together with the composed components that can satisfy it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RegistryOptionInventoryEntry {
    constraint: OptionConstraint,
    satisfying_component_ids: Vec<RegistryComponentId>,
}

impl RegistryOptionInventoryEntry {
    /// Return the typed category-owned constraint.
    pub fn constraint(&self) -> &OptionConstraint {
        &self.constraint
    }

    /// Return satisfying canonical component IDs in lexical order.
    pub fn satisfying_component_ids(&self) -> &[RegistryComponentId] {
        &self.satisfying_component_ids
    }
}

/// Deterministic option-capability inventory derived from a frozen registry.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RegistryOptionInventory {
    entries: Vec<RegistryOptionInventoryEntry>,
    projections: Vec<RegistryCapabilityProjection>,
    deferrals: Vec<CategoryLocalDeferral>,
    category_local_rules: Vec<CategoryLocalRule>,
    /// Endpoint components marked `test_only` in their descriptor. They stay
    /// registered and their projections remain complete for validation, but
    /// they are filtered out of every composed-provider enumeration.
    test_only_endpoint_ids: BTreeSet<RegistryComponentId>,
}

impl RegistryOptionInventory {
    /// Derive the exact inventory visible to validation and help projection.
    pub fn from_registry<R: RegistryValidationView + ?Sized>(registry: &R) -> Result<Self> {
        let projections = registry.option_capability_projections();
        validate_projection_completeness(registry, projections)?;
        let test_only_endpoint_ids = registry
            .endpoints()
            .descriptors()
            .filter(|descriptor| descriptor.test_only)
            .map(|descriptor| RegistryComponentId::new(descriptor.id))
            .collect::<Result<BTreeSet<_>, _>>()?;
        let mut entries = registry
            .option_constraint_sets()
            .iter()
            .flat_map(RegistryConstraintSet::constraints)
            .cloned()
            .map(|constraint| {
                let mut satisfying_component_ids = projections
                    .iter()
                    .filter(|projection| {
                        projection.subject().category() == constraint.subject().category()
                            && capability_satisfies(projection, constraint.requirement())
                            && !is_test_only_endpoint(&test_only_endpoint_ids, projection)
                    })
                    .map(|projection| projection.subject().component_id().clone())
                    .collect::<Vec<_>>();
                satisfying_component_ids.sort();
                satisfying_component_ids.dedup();
                RegistryOptionInventoryEntry {
                    constraint,
                    satisfying_component_ids,
                }
            })
            .collect::<Vec<_>>();
        entries.sort_by(|left, right| {
            (
                left.constraint.subject().category(),
                left.constraint.option(),
                left.constraint.rule_id(),
            )
                .cmp(&(
                    right.constraint.subject().category(),
                    right.constraint.option(),
                    right.constraint.rule_id(),
                ))
        });

        let mut rule_ids = BTreeSet::new();
        for entry in &entries {
            if !rule_ids.insert(entry.constraint.rule_id().clone()) {
                return Err(anyhow!(
                    "duplicate registry option rule ID {}",
                    entry.constraint.rule_id()
                ));
            }
        }

        let mut deferrals = registry.option_deferrals().to_vec();
        deferrals.sort();
        let mut category_local_rules = registry.category_local_rules().to_vec();
        category_local_rules.sort();

        Ok(Self {
            entries,
            projections: projections.to_vec(),
            deferrals,
            category_local_rules,
            test_only_endpoint_ids,
        })
    }

    /// Return registry constraints in deterministic category/option/rule order.
    pub fn entries(&self) -> &[RegistryOptionInventoryEntry] {
        &self.entries
    }

    /// Return the complete capability projections used by validation.
    pub fn projections(&self) -> &[RegistryCapabilityProjection] {
        &self.projections
    }

    /// Return explicit category-local pure-validation deferrals.
    pub fn deferrals(&self) -> &[CategoryLocalDeferral] {
        &self.deferrals
    }

    /// Return composed component IDs satisfying one typed requirement.
    pub fn satisfying_component_ids(
        &self,
        category: RegistryCategory,
        requirement: CapabilityRequirement,
    ) -> Vec<&RegistryComponentId> {
        self.projections
            .iter()
            .filter(|projection| {
                projection.subject().category() == category
                    && capability_satisfies(projection, requirement)
                    && !is_test_only_endpoint(&self.test_only_endpoint_ids, projection)
            })
            .map(|projection| projection.subject().component_id())
            .collect()
    }

    /// Return registered pure category-local rules.
    pub fn category_local_rules(&self) -> &[CategoryLocalRule] {
        &self.category_local_rules
    }
}

/// Whether a projection belongs to a `test_only` endpoint component. Only
/// endpoint-category subjects can match; the set is built from endpoint
/// descriptors, but a cross-category component-id collision must never leak
/// the filter into another category's listing.
fn is_test_only_endpoint(
    test_only_endpoint_ids: &BTreeSet<RegistryComponentId>,
    projection: &RegistryCapabilityProjection,
) -> bool {
    projection.subject().category() == RegistryCategory::Endpoint
        && test_only_endpoint_ids.contains(projection.subject().component_id())
}

fn capability_satisfies(
    projection: &RegistryCapabilityProjection,
    requirement: CapabilityRequirement,
) -> bool {
    projection
        .capabilities()
        .iter()
        .any(|capability| capability.requirement() == requirement)
}

fn validate_projection_completeness<R: RegistryValidationView + ?Sized>(
    registry: &R,
    projections: &[RegistryCapabilityProjection],
) -> Result<()> {
    let mut expected = BTreeMap::<RegistrySubject, RegistryCapabilityProjection>::new();
    for name in registry.dataset_formats().names() {
        let projection = registry
            .dataset_formats()
            .option_capability_projection(name)
            .with_context(|| {
                format!("projecting dataset-format option capabilities for {name:?}")
            })?;
        expected.insert(projection.subject().clone(), projection);
    }
    for name in registry.samplers().names() {
        let projection = registry
            .samplers()
            .option_capability_projection(name)
            .with_context(|| format!("projecting sampler option capabilities for {name:?}"))?;
        expected.insert(projection.subject().clone(), projection);
    }
    for descriptor in registry.endpoints().descriptors() {
        let projection = descriptor.option_capability_projection();
        expected.insert(projection.subject().clone(), projection);
    }
    for descriptor in registry.transport_descriptors() {
        let projection = transport_option_capability_projection(descriptor)?;
        expected.insert(projection.subject().clone(), projection);
    }

    let registered = projections
        .iter()
        .map(|projection| (projection.subject().clone(), projection))
        .collect::<BTreeMap<_, _>>();
    for (subject, expected_projection) in &expected {
        let Some(registered_projection) = registered.get(subject) else {
            return Err(anyhow!(
                "missing registry option capability projection for {} {}",
                subject.category(),
                subject.component_id(),
            ));
        };
        if *registered_projection != expected_projection {
            return Err(anyhow!(
                "registry option capability projection for {} {} does not match its composed descriptor",
                subject.category(),
                subject.component_id(),
            ));
        }
    }

    let exporters = registry.exporter_ids().into_iter().collect::<BTreeSet<_>>();
    let workloads = registry.workload_ids().into_iter().collect::<BTreeSet<_>>();
    for projection in projections {
        let subject = projection.subject();
        let exists = match subject.category() {
            RegistryCategory::DatasetFormat
            | RegistryCategory::Endpoint
            | RegistryCategory::Sampler
            | RegistryCategory::Transport => expected.contains_key(subject),
            RegistryCategory::Exporter => exporters.contains(subject.component_id().as_str()),
            RegistryCategory::Workload => workloads.contains(subject.component_id().as_str()),
        };
        if !exists {
            return Err(anyhow!(
                "registry option capability projection names uncomposed {} {}",
                subject.category(),
                subject.component_id(),
            ));
        }
    }
    Ok(())
}

/// Built-in endpoint checks whose facts exist only after dataset composition.
#[doc(hidden)]
#[expect(
    clippy::expect_used,
    reason = "invariant: the built-in deferral metadata is constant and valid"
)]
pub fn builtin_endpoint_option_deferrals() -> [CategoryLocalDeferral; 4] {
    [
        CategoryLocalDeferral::for_capability(
            registry_rule("endpoint.raw_token_ids.loaded_data.v1"),
            canonical_option("dataset.raw_token_ids"),
            RegistryCategory::Endpoint,
            CapabilityRequirement::RawTokenIds,
            "requires inspection of composed loaded turns",
            "crates/engine/src/runtime/registry_validation.rs",
        )
        .expect("built-in deferral metadata is valid"),
        CategoryLocalDeferral::new(
            registry_rule("endpoint.input_modality.loaded_data.v1"),
            canonical_option("dataset.input_modality"),
            RegistryCategory::Endpoint,
            "loaded-data modalities are known only after bounded dataset composition",
            "crates/engine/src/runtime/registry_validation.rs",
        )
        .expect("built-in deferral metadata is valid"),
        CategoryLocalDeferral::new(
            registry_rule("endpoint.turn_streaming.loaded_data.v1"),
            canonical_option("phase.turn_streaming"),
            RegistryCategory::Endpoint,
            "turn-level streaming topology is resolved by workload phase validation",
            "crates/engine/src/runtime/registry_validation.rs",
        )
        .expect("built-in deferral metadata is valid"),
        CategoryLocalDeferral::new(
            registry_rule("endpoint.graph_selector.loaded_data.v1"),
            canonical_option("graph.endpoint_selector"),
            RegistryCategory::Endpoint,
            "graph node endpoint selectors are resolved with the loaded graph",
            "crates/engine/src/runtime/registry_validation.rs",
        )
        .expect("built-in deferral metadata is valid"),
    ]
}

/// Reject declarative constraints for which no typed resolved-run evaluator exists.
#[doc(hidden)]
pub fn validate_supported_constraint(
    constraint: &OptionConstraint,
) -> std::result::Result<(), RegistryProjectionError> {
    let supported = matches!(
        (
            constraint.subject().category(),
            constraint.option().as_str(),
            constraint.predicate(),
            constraint.requirement(),
        ),
        (
            RegistryCategory::Endpoint,
            "dataset.cache_bust",
            ConstraintPredicate::OptionPresent,
            CapabilityRequirement::CacheBust,
        ) | (
            RegistryCategory::Endpoint,
            "dataset.system_prompt",
            ConstraintPredicate::OptionPresent,
            CapabilityRequirement::SystemMessage,
        ) | (
            RegistryCategory::Endpoint,
            "tokenizer.name",
            ConstraintPredicate::OptionPresent,
            CapabilityRequirement::Tokenizer,
        ) | (
            RegistryCategory::Endpoint,
            "dataset.input_modality",
            ConstraintPredicate::OptionValue,
            CapabilityRequirement::InputModality,
        ) | (
            RegistryCategory::Endpoint,
            "workload.output_modality",
            ConstraintPredicate::OptionValue,
            CapabilityRequirement::OutputModality,
        ) | (
            RegistryCategory::Transport,
            "endpoint.streaming",
            ConstraintPredicate::OptionEnabled,
            CapabilityRequirement::Streaming,
        ) | (
            RegistryCategory::Sampler,
            "phase.fixed_schedule",
            ConstraintPredicate::OptionPresent,
            CapabilityRequirement::StableSequentialReplay,
        ) | (
            RegistryCategory::DatasetFormat,
            "phase.user_centric",
            ConstraintPredicate::OptionPresent,
            CapabilityRequirement::MultiTurnDataset,
        )
    );
    if supported {
        return Ok(());
    }

    Err(RegistryProjectionError::UnsupportedConstraint {
        rule_id: constraint.rule_id().clone(),
        reason: format!(
            "{} {} {:?} {:?} has no typed resolved-run evaluator",
            constraint.subject().category(),
            constraint.option(),
            constraint.predicate(),
            constraint.requirement(),
        )
        .into(),
    })
}

/// Construct one built-in category-local selection rule.
#[doc(hidden)]
#[expect(
    clippy::expect_used,
    reason = "invariant: callers pass constant built-in rule metadata, which is valid"
)]
pub fn category_local_rule(
    rule: &'static str,
    option: &'static str,
    category: RegistryCategory,
    description: &'static str,
) -> CategoryLocalRule {
    CategoryLocalRule::new(
        registry_rule(rule),
        canonical_option(option),
        category,
        description,
    )
    .expect("built-in category-local rule metadata is valid")
}

/// Return transport-owned option constraints for the composed runner catalog.
pub fn transport_option_constraints()
-> std::result::Result<RegistryConstraintSet, RegistryProjectionError> {
    RegistryConstraintSet::new(
        RegistryCategory::Transport,
        vec![OptionConstraint::requires_when_enabled(
            canonical_option("endpoint.streaming"),
            ConstraintSubject::Selected(RegistryCategory::Transport),
            CapabilityRequirement::Streaming,
            registry_rule("transport.streaming.v1"),
        )],
    )
}

/// Project one transport descriptor's typed option capabilities.
pub fn transport_option_capability_projection(
    descriptor: &aiperf_core::model::exchange::catalog::TransportDescriptor,
) -> Result<RegistryCapabilityProjection> {
    let capabilities = descriptor
        .features
        .contains(&"response_streaming")
        .then_some(Capability::Streaming);
    Ok(RegistryCapabilityProjection::new(
        RegistrySubject::new(
            RegistryCategory::Transport,
            RegistryComponentId::new(descriptor.id)
                .with_context(|| format!("invalid transport registry ID {:?}", descriptor.id))?,
        ),
        capabilities,
    ))
}

/// Pure validator bound to one exact frozen registry composition.
pub struct RegistryOptionValidator<'a, R: RegistryValidationView + ?Sized> {
    registry: &'a R,
    inventory: RegistryOptionInventory,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct EndpointProfileOptionFacts {
    profile_id: String,
    endpoint_id: String,
    streaming: bool,
}

impl<'a, R: RegistryValidationView + ?Sized> RegistryOptionValidator<'a, R> {
    /// Construct a validator after checking category declarations.
    pub fn new(registry: &'a R) -> Result<Self> {
        Ok(Self {
            registry,
            inventory: RegistryOptionInventory::from_registry(registry)?,
        })
    }

    /// Return applicability metadata derived from the same frozen registry.
    pub fn inventory(&self) -> &RegistryOptionInventory {
        &self.inventory
    }

    /// Validate resolved run facts without preparation, I/O, mutation, or clocks.
    pub fn validate(&self, run: &BenchmarkRun) -> std::result::Result<(), RegistryDiagnostic> {
        self.validate_dataset_format(run)?;
        self.validate_endpoint_constraints(run)?;
        self.validate_exporters(run)?;
        self.validate_sampler(run)?;
        self.validate_transport_constraints(run)?;
        let workload_id = workload_kind(&run.cfg).workload_id();
        self.validate_selected_component(
            RegistryCategory::Workload,
            "workload.type",
            "workload.selected.v1",
            workload_id,
            self.registry.workload_ids(),
        )?;
        Ok(())
    }

    #[doc(hidden)]
    pub fn validate_endpoint_constraints(
        &self,
        run: &BenchmarkRun,
    ) -> std::result::Result<(), RegistryDiagnostic> {
        for profile in endpoint_profile_option_facts(run)? {
            self.validate_endpoint_profile_constraints(run, &profile)?;
        }
        Ok(())
    }

    fn validate_endpoint_profile_constraints(
        &self,
        run: &BenchmarkRun,
        profile: &EndpointProfileOptionFacts,
    ) -> std::result::Result<(), RegistryDiagnostic> {
        let authored_id = aiperf_core::registry::registry_id::RegistryId::new(&profile.endpoint_id)
            .map_err(|_| {
                diagnostic(
                    "endpoint.type",
                    RegistryCategory::Endpoint,
                    &profile.endpoint_id,
                    "endpoint.selected.v1",
                    "selected endpoint identifier is invalid",
                )
            })?;
        let canonical_id = self
            .registry
            .endpoints()
            .canonical_id(&authored_id)
            .map_err(|_| {
                // An unrecognized `--endpoint-type` names every
                // valid type, mirroring the oracle's pydantic enum error
                // for `EndpointConfig.type`; the closest-match suggestion
                // applies the oracle's envelope-key did-you-mean pattern,
                // which the oracle itself does not offer for endpoint types.
                let mut names: Vec<&str> = self
                    .registry
                    .endpoints()
                    .canonical_ids()
                    .map(aiperf_core::registry::registry_id::RegistryId::as_str)
                    .collect();
                names.sort_unstable();
                let suggestion = aiperf_core::fsio::text::closest_match(
                    authored_id.as_str(),
                    names.iter().copied(),
                )
                .map_or_else(String::new, |candidate| {
                    format!("; did you mean '{candidate}'?")
                });
                // Lead with the plain-language verdict; the
                // registry jargon ("not composed in this runner") is not
                // actionable, so the valid list follows it.
                diagnostic(
                    "endpoint.type",
                    RegistryCategory::Endpoint,
                    authored_id.as_str(),
                    "endpoint.selected.v1",
                    format!(
                        "unknown endpoint type '{}'; valid endpoint types: {}{suggestion}",
                        authored_id.as_str(),
                        names.join(", ")
                    ),
                )
            })?;
        let projection = self.selected_projection(
            RegistryCategory::Endpoint,
            canonical_id.as_str(),
            "endpoint.type",
            "endpoint.selected.v1",
        )?;

        for entry in self
            .inventory
            .entries
            .iter()
            .filter(|entry| entry.constraint.subject().category() == RegistryCategory::Endpoint)
        {
            let constraint = &entry.constraint;
            // Named profiles are checked for endpoint selection above; option
            // facts belong to the default profile. No endpoint-owned streaming
            // constraint exists: unsupported streaming is the endpoint's
            // warn-and-disable fallback (`extensions.rs` refuses that shape).
            if profile.profile_id != "default" {
                continue;
            }
            let requirement = constraint.requirement();
            let violated = match constraint.predicate() {
                ConstraintPredicate::OptionValue => {
                    let required_values = match requirement {
                        CapabilityRequirement::InputModality => synthetic_input_modalities(run),
                        CapabilityRequirement::OutputModality => synthetic_output_modalities(run),
                        _ => Vec::new(),
                    };
                    required_values.into_iter().any(|required| {
                        !constraint
                            .is_satisfied(true, projection.capabilities().contains(&required))
                    })
                }
                // Loaded raw-token facts remain an explicit inventory deferral.
                ConstraintPredicate::CapabilityPresent => false,
                ConstraintPredicate::OptionPresent => !constraint.is_satisfied(
                    option_triggered(run, constraint),
                    capability_satisfies(projection, requirement),
                ),
                ConstraintPredicate::OptionEnabled => !constraint.is_satisfied(
                    profile.streaming,
                    capability_satisfies(projection, requirement),
                ),
            };
            if violated {
                return Err(RegistryDiagnostic::new(
                    constraint.option().clone(),
                    projection.subject().clone(),
                    constraint.rule_id().clone(),
                    endpoint_constraint_message(run, constraint, profile, requirement),
                ));
            }
        }
        Ok(())
    }

    #[doc(hidden)]
    pub fn validate_transport_constraints(
        &self,
        run: &BenchmarkRun,
    ) -> std::result::Result<(), RegistryDiagnostic> {
        let transport_id = selected_transport_id(run).unwrap_or("missing");
        self.registry
            .transport_descriptors()
            .into_iter()
            .find(|descriptor| descriptor.id == transport_id)
            .ok_or_else(|| {
                diagnostic(
                    "transport.type",
                    RegistryCategory::Transport,
                    transport_id,
                    "transport.selected.v1",
                    "selected component is not composed in this runner",
                )
            })?;
        let projection = self.selected_projection(
            RegistryCategory::Transport,
            transport_id,
            "transport.type",
            "transport.selected.v1",
        )?;
        let streaming_enabled = endpoint_profile_option_facts(run)?
            .iter()
            .any(|profile| profile.streaming);
        for entry in
            self.inventory.entries.iter().filter(|entry| {
                entry.constraint.subject().category() == RegistryCategory::Transport
            })
        {
            let constraint = &entry.constraint;
            let triggered = match constraint.predicate() {
                ConstraintPredicate::OptionEnabled => streaming_enabled,
                ConstraintPredicate::OptionPresent => streaming_enabled,
                ConstraintPredicate::OptionValue | ConstraintPredicate::CapabilityPresent => false,
            };
            if !constraint.is_satisfied(
                triggered,
                capability_satisfies(projection, constraint.requirement()),
            ) {
                return Err(RegistryDiagnostic::new(
                    constraint.option().clone(),
                    projection.subject().clone(),
                    constraint.rule_id().clone(),
                    format!(
                        "resolved option {} transport capability {}",
                        relation_verb(constraint.relation()),
                        capability_name(constraint.requirement())
                    ),
                ));
            }
        }
        Ok(())
    }

    #[doc(hidden)]
    pub fn validate_dataset_format(
        &self,
        run: &BenchmarkRun,
    ) -> std::result::Result<(), RegistryDiagnostic> {
        let Some(dataset) = run.cfg.datasets.as_deref().and_then(|items| items.first()) else {
            return Ok(());
        };
        let format = match dataset {
            // Agent task corpora carry no loader format and no registry
            // option constraints.
            Dataset::Synthetic(_) | Dataset::AgentTasks(_) => return Ok(()),
            Dataset::File(file) => file.format.as_deref(),
            Dataset::Public(public) => Some(public.format.as_str()),
        };
        let Some(format) = format else {
            return Ok(());
        };
        // Graph-recorded-trace formats (weka_trace, dag_jsonl, agent_recording,
        // conditional_graph, dynamo_trace, aiperf_trace, ...) are compiled by
        // the direct-owner graph compiler modules
        // (`aiperf_workloads::graph::weka_trace`, `aiperf_workloads::graph::dynamo_trace`,
        // ...), not by a `LoaderRegistry` entry in
        // `dataset_formats()`; they carry no registry option constraints here.
        if aiperf_core::config::model::workload_kind::is_graph_format(Some(format)) {
            return Ok(());
        }
        let resolved_projection = self
            .registry
            .dataset_formats()
            .option_capability_projection(format)
            .map_err(|_| {
                diagnostic(
                    "dataset.format",
                    RegistryCategory::DatasetFormat,
                    format,
                    "dataset_format.selected.v1",
                    "selected dataset format is not composed in this runner",
                )
            })?;
        let projection = self.selected_projection(
            RegistryCategory::DatasetFormat,
            resolved_projection.subject().component_id().as_str(),
            "dataset.format",
            "dataset_format.selected.v1",
        )?;
        for entry in self.inventory.entries.iter().filter(|entry| {
            entry.constraint.subject().category() == RegistryCategory::DatasetFormat
        }) {
            let constraint = &entry.constraint;
            if !constraint.is_satisfied(
                option_triggered(run, constraint),
                capability_satisfies(projection, constraint.requirement()),
            ) {
                return Err(RegistryDiagnostic::new(
                    constraint.option().clone(),
                    projection.subject().clone(),
                    constraint.rule_id().clone(),
                    format!(
                        "resolved option {} dataset-format capability {}",
                        relation_verb(constraint.relation()),
                        capability_name(constraint.requirement())
                    ),
                ));
            }
        }
        Ok(())
    }

    #[doc(hidden)]
    pub fn validate_sampler(
        &self,
        run: &BenchmarkRun,
    ) -> std::result::Result<(), RegistryDiagnostic> {
        let Some(dataset) = run.cfg.datasets.as_deref().and_then(|items| items.first()) else {
            return Ok(());
        };
        let selected = match dataset {
            Dataset::Synthetic(dataset) => dataset.sampling.0.as_str(),
            Dataset::File(dataset) => dataset.sampling.0.as_str(),
            Dataset::Public(dataset) => dataset.sampling.0.as_str(),
            // Agent sessions draw tasks by position, through no sampler.
            Dataset::AgentTasks(_) => return Ok(()),
        };
        let resolved_projection = self
            .registry
            .samplers()
            .option_capability_projection(selected)
            .map_err(|_| {
                diagnostic(
                    "dataset.sampling",
                    RegistryCategory::Sampler,
                    selected,
                    "sampler.selected.v1",
                    "selected sampler is not composed in this runner",
                )
            })?;
        let projection = self.selected_projection(
            RegistryCategory::Sampler,
            resolved_projection.subject().component_id().as_str(),
            "dataset.sampling",
            "sampler.selected.v1",
        )?;
        for entry in self
            .inventory
            .entries
            .iter()
            .filter(|entry| entry.constraint.subject().category() == RegistryCategory::Sampler)
        {
            let constraint = &entry.constraint;
            if !constraint.is_satisfied(
                option_triggered(run, constraint),
                capability_satisfies(projection, constraint.requirement()),
            ) {
                return Err(RegistryDiagnostic::new(
                    constraint.option().clone(),
                    projection.subject().clone(),
                    constraint.rule_id().clone(),
                    format!(
                        "resolved option {} sampler capability {}",
                        relation_verb(constraint.relation()),
                        capability_name(constraint.requirement())
                    ),
                ));
            }
        }
        Ok(())
    }

    fn validate_exporters(
        &self,
        run: &BenchmarkRun,
    ) -> std::result::Result<(), RegistryDiagnostic> {
        let Some(export) = run.cfg.export.as_ref() else {
            return Ok(());
        };
        let available = self
            .registry
            .exporter_ids()
            .into_iter()
            .collect::<BTreeSet<_>>();
        for exporter in &export.plugin_exporters {
            if !available.contains(exporter.id.as_str()) {
                return Err(diagnostic(
                    "export.plugin_exporters",
                    RegistryCategory::Exporter,
                    &exporter.id,
                    "exporter.selected.v1",
                    "selected exporter is not composed in this runner",
                ));
            }
        }
        Ok(())
    }

    fn validate_selected_component<'b>(
        &self,
        category: RegistryCategory,
        option: &'static str,
        rule: &'static str,
        selected: &str,
        available: impl IntoIterator<Item = &'b str>,
    ) -> std::result::Result<(), RegistryDiagnostic> {
        if available.into_iter().any(|candidate| candidate == selected) {
            return Ok(());
        }
        Err(diagnostic(
            option,
            category,
            selected,
            rule,
            "selected component is not composed in this runner",
        ))
    }

    fn selected_projection(
        &self,
        category: RegistryCategory,
        component_id: &str,
        option: &'static str,
        rule: &'static str,
    ) -> std::result::Result<&RegistryCapabilityProjection, RegistryDiagnostic> {
        self.inventory
            .projections
            .iter()
            .find(|projection| {
                projection.subject().category() == category
                    && projection.subject().component_id().as_str() == component_id
            })
            .ok_or_else(|| {
                diagnostic(
                    option,
                    category,
                    component_id,
                    rule,
                    "selected component has no frozen capability projection",
                )
            })
    }
}

fn endpoint_profile_option_facts(
    run: &BenchmarkRun,
) -> std::result::Result<Vec<EndpointProfileOptionFacts>, RegistryDiagnostic> {
    let Some(default) = run.cfg.endpoint.as_ref() else {
        return Err(diagnostic(
            "endpoint.profile",
            RegistryCategory::Endpoint,
            "default",
            "endpoint.default_profile.v1",
            "the resolved run has no default endpoint profile",
        ));
    };
    let mut profiles = Vec::with_capacity(run.cfg.endpoint_profiles.len() + 1);
    profiles.push(EndpointProfileOptionFacts {
        profile_id: "default".to_owned(),
        endpoint_id: default.endpoint_type.0.clone(),
        streaming: default.streaming,
    });

    let additional = run.cfg.endpoint_profiles.iter().collect::<BTreeMap<_, _>>();
    for (profile_id, value) in additional {
        let object = value.as_object().ok_or_else(|| {
            diagnostic(
                "endpoint.profile",
                RegistryCategory::Endpoint,
                "invalid_component",
                "endpoint.selected.v1",
                "additional endpoint profile must be an object",
            )
        })?;
        let endpoint_id = object
            .get("type")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| {
                diagnostic(
                    "endpoint.type",
                    RegistryCategory::Endpoint,
                    "invalid_component",
                    "endpoint.selected.v1",
                    "additional endpoint profile type must be a string",
                )
            })?;
        // Malformed fields use the additional-profile shape diagnostic.
        let streaming = match object.get("streaming") {
            None => false,
            Some(value) => value.as_bool().ok_or_else(|| {
                diagnostic(
                    "endpoint.streaming",
                    RegistryCategory::Endpoint,
                    endpoint_id,
                    "endpoint.selected.v1",
                    "additional endpoint profile streaming must be boolean",
                )
            })?,
        };
        profiles.push(EndpointProfileOptionFacts {
            profile_id: profile_id.clone(),
            endpoint_id: endpoint_id.to_owned(),
            streaming,
        });
    }
    Ok(profiles)
}

fn cache_bust_enabled(run: &BenchmarkRun) -> bool {
    let target = run
        .cfg
        .datasets
        .as_deref()
        .and_then(|datasets| datasets.first())
        .and_then(|dataset| match dataset {
            Dataset::Synthetic(dataset) => dataset.prompts.cache_bust,
            Dataset::File(dataset) => dataset.cache_bust,
            Dataset::Public(dataset) => dataset.cache_bust,
            Dataset::AgentTasks(_) => None,
        })
        .map(|cache_bust| cache_bust.target)
        .unwrap_or_default();
    target != CacheBustTarget::None
}

#[doc(hidden)]
pub fn system_prompt_present(run: &BenchmarkRun) -> bool {
    run.cfg
        .datasets
        .as_deref()
        .and_then(|datasets| datasets.first())
        .and_then(|dataset| match dataset {
            Dataset::Synthetic(dataset) => dataset.system_prompt.as_ref(),
            Dataset::File(dataset) => dataset.system_prompt.as_ref(),
            Dataset::Public(dataset) => dataset.system_prompt.as_ref(),
            Dataset::AgentTasks(_) => None,
        })
        .is_some()
        || run
            .cfg
            .accuracy
            .as_ref()
            .and_then(|accuracy| accuracy.system_prompt.as_ref())
            .is_some()
}

fn synthetic_input_modalities(run: &BenchmarkRun) -> Vec<Capability> {
    let Some(Dataset::Synthetic(dataset)) = run
        .cfg
        .datasets
        .as_deref()
        .and_then(|datasets| datasets.first())
    else {
        return Vec::new();
    };
    let mut modalities = vec![capability_value(Capability::InputModality, "text")];
    if dataset.images.is_some() {
        modalities.push(capability_value(Capability::InputModality, "image"));
    }
    if dataset.audio.is_some() {
        modalities.push(capability_value(Capability::InputModality, "audio"));
    }
    if dataset.video.is_some() {
        modalities.push(capability_value(Capability::InputModality, "video"));
    }
    if dataset.rankings.is_some() {
        modalities.push(capability_value(Capability::InputModality, "rankings"));
    }
    modalities
}

fn synthetic_output_modalities(run: &BenchmarkRun) -> Vec<Capability> {
    let Some(Dataset::Synthetic(dataset)) = run
        .cfg
        .datasets
        .as_deref()
        .and_then(|datasets| datasets.first())
    else {
        return Vec::new();
    };
    if dataset.rankings.is_some() {
        vec![capability_value(Capability::OutputModality, "rankings")]
    } else {
        Vec::new()
    }
}

#[expect(
    clippy::expect_used,
    reason = "invariant: callers pass built-in modality literals, which are canonical capability values"
)]
fn capability_value(
    capability: fn(aiperf_core::registry::registry_option::CapabilityValueId) -> Capability,
    value: &'static str,
) -> Capability {
    capability(
        aiperf_core::registry::registry_option::CapabilityValueId::new(value)
            .expect("built-in modality is canonical"),
    )
}

/// The diagnostic body for a violated endpoint option constraint.
///
/// The generic body is registry jargon, which reads acceptably for a rule
/// inventory but not for a user who authored one option. The tokenizer rule
/// gets a plain-language body that names what was authored and the two ways
/// out, because its trigger is a whole config section the user may not
/// remember writing.
///
/// The consequence is scoped to the endpoint's measurement, not a runtime-wide
/// claim about discarding the authored tokenizer. See the workload-specific
/// rationale below and [`tokenizer_authored`].
fn endpoint_constraint_message(
    run: &BenchmarkRun,
    constraint: &OptionConstraint,
    profile: &EndpointProfileOptionFacts,
    requirement: CapabilityRequirement,
) -> String {
    if constraint.option().as_str() == "tokenizer.name" {
        // Scoped to what is true for every workload: the endpoint reports no
        // token counts, so no tokenizer setting can change the measurement.
        // Only the `scheduled` workload actually substitutes the placeholder
        // (`lower_tokenizer_for_endpoint`); the graph, `dag_jsonl`, agent,
        // trajectory-agentic and static-accuracy arms keep the authored default tokenizer
        // (`lower_workload_tokenizer` gates only their per-model table), so a
        // "would be discarded" claim would be false for them. See
        // [`tokenizer_authored`] for the escalated over-refusal.
        return format!(
            "endpoint type {:?} neither tokenizes its input nor reports token counts, so no \
             tokenizer setting can change what this endpoint measures; remove {} to run \
             against this endpoint",
            profile.endpoint_id,
            authored_tokenizer_settings(run).join(", "),
        );
    }
    format!(
        "endpoint profile {:?} resolved option {} endpoint capability {}",
        profile.profile_id,
        relation_verb(constraint.relation()),
        capability_name(requirement)
    )
}

/// The `tokenizer.*` provenance leaf spelling map: (provenance path, Config-v2
/// spelling, CLI flag).
///
/// A leaf is rendered as its Config-v2 spelling, with the CLI flag in
/// parentheses where one exists. The same section can be authored either way —
/// `tokenizer: {name: …}` in a config file or `--tokenizer …` on the command
/// line — and `cfg.input_config_fields` records the leaf without recording
/// which layer wrote it, so naming only the flag tells a YAML author to remove
/// something they never typed (and vice versa). `server_url` has no flag and
/// keeps its Config-v2 spelling alone.
const AUTHORED_TOKENIZER_SPELLINGS: [(&str, &str, Option<&str>); 5] = [
    ("tokenizer.name", "tokenizer.name", Some("--tokenizer")),
    (
        "tokenizer.revision",
        "tokenizer.revision",
        Some("--tokenizer-revision"),
    ),
    (
        "tokenizer.trust_remote_code",
        "tokenizer.trustRemoteCode",
        Some("--tokenizer-trust-remote-code"),
    ),
    (
        "tokenizer.apply_chat_template",
        "tokenizer.applyChatTemplate",
        Some("--apply-chat-template"),
    ),
    ("tokenizer.server_url", "tokenizer.serverUrl", None),
];

/// The `tokenizer.*` provenance leaves the user authored, in sorted order.
///
/// The bare section marker `"tokenizer."` is excluded: it is a converter
/// default, not something the user wrote. This is the single derivation for
/// both [`tokenizer_authored`] (does the rule fire?) and
/// [`authored_tokenizer_settings`] (what does the remedy name?), so a leaf
/// cannot trigger the rule without also having a spelling to render.
fn authored_tokenizer_leaves(run: &BenchmarkRun) -> Vec<&str> {
    let Some(fields) = run.cfg.input_config_fields.as_ref() else {
        return Vec::new();
    };
    fields
        .iter()
        .map(String::as_str)
        .filter(|field| field.starts_with("tokenizer.") && *field != "tokenizer.")
        .collect()
}

/// Render one authored leaf the way the user can act on it.
fn tokenizer_setting_spelling(path: &str) -> String {
    for (known, config_spelling, flag) in AUTHORED_TOKENIZER_SPELLINGS {
        if known == path {
            return match flag {
                Some(flag) => format!("{config_spelling} ({flag})"),
                None => config_spelling.to_owned(),
            };
        }
    }
    path.to_owned()
}

/// The authored `tokenizer.*` provenance leaves, sorted, rendered as their
/// Config-v2 spelling with the CLI flag beside it where one exists.
///
/// `input_config_fields` is a sorted set, so the rendered list is sorted.
///
/// This is the single diagnostic spelling map. The CLI e2e witness
/// `every_tokenizer_flag_is_named_exactly_in_the_refusal` binds every flag row
/// to the real clap parser and provenance collector, so an intentional long-name
/// rename cannot leave stale remediation after regenerating surface fixtures.
/// A leaf absent from the map renders its provenance path rather than an empty
/// string, so a newly collected member still produces a usable remedy.
fn authored_tokenizer_settings(run: &BenchmarkRun) -> Vec<String> {
    let mut settings = Vec::new();
    for path in authored_tokenizer_leaves(run) {
        settings.push(tokenizer_setting_spelling(path));
    }
    settings
}

fn capability_name(requirement: CapabilityRequirement) -> &'static str {
    match requirement {
        CapabilityRequirement::CacheBust => "cache_bust",
        CapabilityRequirement::Streaming => "streaming",
        CapabilityRequirement::SystemMessage => "system_message",
        CapabilityRequirement::RawTokenIds => "raw_token_ids",
        CapabilityRequirement::InputModality => "input_modality",
        CapabilityRequirement::OutputModality => "output_modality",
        CapabilityRequirement::StableSequentialReplay => "stable_sequential_replay",
        CapabilityRequirement::MultiTurnDataset => "multi_turn_dataset",
        CapabilityRequirement::Tokenizer => "tokenizer",
    }
}

fn relation_verb(relation: ConstraintRelation) -> &'static str {
    match relation {
        ConstraintRelation::Requires => "requires",
        ConstraintRelation::Forbids => "forbids",
    }
}

fn option_triggered(run: &BenchmarkRun, constraint: &OptionConstraint) -> bool {
    match constraint.option().as_str() {
        "dataset.cache_bust" => cache_bust_enabled(run),
        "dataset.system_prompt" => system_prompt_present(run),
        "endpoint.streaming" => run
            .cfg
            .endpoint
            .as_ref()
            .is_some_and(|endpoint| endpoint.streaming),
        "phase.fixed_schedule" => has_fixed_schedule_phase(run),
        "phase.user_centric" => has_user_centric_phase(run),
        "tokenizer.name" => tokenizer_authored(run),
        // Loaded-data and value-domain facts have dedicated typed evaluation
        // or explicit deferrals.
        _ => false,
    }
}

/// Whether the user explicitly authored any `tokenizer` policy.
///
/// # Known over-refusal in the Python AIPerf rule this mirrors
///
/// This rule is deliberately Python AIPerf's, including its scope: the endpoint's
/// two token flags plus explicit authorship, with no workload condition. Two
/// consequences are
/// believed to be oracle defects and are recorded rather than silently
/// narrowed, because narrowing would diverge from the documented product
/// behaviour without an operator decision (pinned ai-dynamo/aiperf @ a56e9873):
///
/// 1. **Graph media runs.** Only the `scheduled` workload substitutes the
///    built-in placeholder (`lower_tokenizer_for_endpoint`). The graph arm
///    resolves, loads and keeps the authored default tokenizer
///    (`lower_workload_tokenizer` in `lower_graph`, which drops only the
///    per-model table, then loads the default and carries it into the plan),
///    so a graph run against
///    `audio_transcription` / `image_retrieval` / `riva_asr` is refused even
///    though its tokenizer is used. Those runs also *need* an authored
///    tokenizer: with none, the materializer derives the primary model name and
///    the graph arm resolves it from the Hub.
/// 2. **`--tokenizer builtin` and explicit defaults.** `name: builtin`,
///    `revision: main`, `trust_remote_code: false` and
///    `apply_chat_template: false` are exactly what the runtime selects on
///    these endpoints (`AuthoredTokenizerV2::lower_builtin`), so
///    refusing them prevents no substitution at all — but a generic launcher
///    that emits explicit defaults is refused.
///
/// `run.cfg.tokenizer` is always materialized (`default_tokenizer` supplies
/// `name: "builtin"`, and an absent name derives from the primary model), so
/// its presence cannot answer this question. The typed run carries the
/// authored-field projection instead — `cfg.input_config_fields`, the
/// repository's analogue of pydantic's `model_fields_set`
/// (`aiperf_workloads::resolve::options::input_config_provenance`), which records
/// `tokenizer.name`, `tokenizer.revision`, `tokenizer.trust_remote_code`,
/// `tokenizer.apply_chat_template` and `tokenizer.server_url` from every
/// authoring layer.
///
/// The bare section marker `"tokenizer."` does **not** count. A CLI-only run
/// seeds `input_config_fields` from `cli_converter_authored_fields()`
/// (`aiperf_workloads::resolve::options::canonical_plan`), and the tokenizer
/// declaration's `converter_authors = "tokenizer."`
/// (`aiperf_workloads::resolve::options::canonical_options::benchmark`) puts that
/// marker in every CLI-only run whether or not the user passed
/// `--tokenizer`. Only a leaf below it is user authorship.
///
/// A run with no projection (a hand-built run, or a peer-produced one that
/// omitted it) is treated as unauthored: the rule then never refuses, which is
/// the safe direction for a provenance fact this rule does not own.
///
/// **Documented divergence:** a member authored as `null` is not recorded, so
/// this rule accepts it while the oracle refuses it (`name` is in
/// `model_fields_set` even when `None`, the oracle's `config.py`). Two layers produce
/// that: the Config-v2 decoder pushes a tokenizer yaml operation only for a
/// member that decodes to `Some` (`aiperf_workloads::resolve::config::normalize`),
/// and the shared collector additionally returns immediately for a null value
/// (`input_config_provenance.rs`). The collector feeds the exported
/// input-config artifact, so it is not narrowed here for one rule's benefit.
/// The collector's null-skip is pinned by
/// `a_null_member_records_the_section_but_no_leaf`
/// (`aiperf_workloads::resolve::options::input_config_provenance`); the product-level
/// acceptance is pinned by `a_null_authored_tokenizer_member_is_accepted`
/// (an `aiperf` end-to-end test).
fn tokenizer_authored(run: &BenchmarkRun) -> bool {
    !authored_tokenizer_leaves(run).is_empty()
}

fn has_fixed_schedule_phase(run: &BenchmarkRun) -> bool {
    run.cfg.phases.as_deref().is_some_and(|phases| {
        phases
            .iter()
            .any(|phase| matches!(phase.kind, PhaseKind::FixedSchedule { .. }))
    })
}

fn has_user_centric_phase(run: &BenchmarkRun) -> bool {
    run.cfg.phases.as_deref().is_some_and(|phases| {
        phases
            .iter()
            .any(|phase| matches!(phase.kind, PhaseKind::UserCentric { .. }))
    })
}

fn diagnostic(
    option: &'static str,
    category: RegistryCategory,
    component: &str,
    rule: &'static str,
    message: impl Into<Box<str>>,
) -> RegistryDiagnostic {
    RegistryDiagnostic::new(
        canonical_option(option),
        RegistrySubject::new(category, registry_component(component)),
        registry_rule(rule),
        message,
    )
}

#[doc(hidden)]
#[expect(
    clippy::expect_used,
    reason = "invariant: callers pass built-in option ID literals, which are canonical"
)]
pub fn canonical_option(value: &'static str) -> CanonicalOptionId {
    CanonicalOptionId::new(value).expect("runtime option ID is canonical")
}

#[doc(hidden)]
#[expect(
    clippy::expect_used,
    reason = "invariant: callers pass built-in rule ID literals, which are canonical"
)]
pub fn registry_rule(value: &'static str) -> RegistryRuleId {
    RegistryRuleId::new(value).expect("runtime rule ID is canonical")
}

#[expect(
    clippy::expect_used,
    reason = "invariant: the `invalid_component` fallback literal is a valid component ID"
)]
fn registry_component(value: &str) -> RegistryComponentId {
    RegistryComponentId::new(value).unwrap_or_else(|_| {
        RegistryComponentId::new("invalid_component").expect("fallback component ID is valid")
    })
}

fn selected_transport_id(run: &BenchmarkRun) -> Option<&str> {
    match run.cfg.transport.as_ref()? {
        Transport::Plugin { id, .. } => Some(id),
        transport => Some(transport.canonical_id()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_catalog_contains_real_registries_and_validation_metadata() {
        let catalog = catalog().expect("builtin hosted planning catalog composes");
        for format in ["synthetic", "sharegpt"] {
            assert!(
                catalog.dataset_formats.names().any(|name| name == format),
                "builtin loader {format:?} is missing"
            );
        }
        assert_eq!(
            catalog.samplers.names(),
            ["random", "sequential", "shuffle"]
        );
        assert_eq!(
            catalog
                .transport_descriptors()
                .into_iter()
                .map(|descriptor| descriptor.id)
                .collect::<Vec<_>>(),
            ["dry_run", "grpc", "http", "sagemaker", "websocket"]
        );
        assert!(!catalog.option_constraint_sets.is_empty());
        assert!(!catalog.option_capability_projections.is_empty());
        assert_eq!(catalog.option_deferrals.len(), 4);
        assert_eq!(catalog.category_local_rules.len(), 5);
    }

    #[test]
    fn url_detection_matches_builtin_scheme_and_default_behavior() {
        for (url, expected) in [
            ("localhost:8000", "http"),
            ("https://models.example/v1", "http"),
            ("grpc://models.example:50051", "grpc"),
            ("GRPCS://models.example:50051", "grpc"),
            ("ws://models.example/socket", "websocket"),
            ("wss://models.example/socket", "websocket"),
            ("ws:models.example", "http"),
            ("unix:///tmp/models.sock", "http"),
        ] {
            assert_eq!(transport_for_url(url).unwrap(), expected, "URL: {url}");
        }
    }

    #[test]
    fn unknown_url_scheme_fails_closed_and_redacts_credentials() {
        let error =
            transport_for_url("ftp://alice:hunter2@models.example/corpus?token=s3cret&api_key=k3y")
                .expect_err("an uncomposed URL scheme must fail");
        let rendered = format!("{error:#}");
        assert!(rendered.contains("ftp") && rendered.contains("models.example"));
        for secret in ["alice", "hunter2", "s3cret", "k3y"] {
            assert!(
                !rendered.contains(secret),
                "credential {secret:?} leaked into URL detection: {rendered}"
            );
        }
    }
}
