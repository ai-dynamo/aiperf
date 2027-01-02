// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed contracts for registry-owned canonical-option validation.

use std::collections::BTreeSet;
use std::fmt::{self, Display};
use std::str::FromStr;

use serde::{Deserialize, Deserializer, Serialize};

macro_rules! stable_id {
    ($name:ident, $label:literal) => {
        #[doc = concat!("Validated stable ", $label, ".")]
        #[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
        #[serde(transparent)]
        pub struct $name(Box<str>);

        impl $name {
            #[doc = concat!("Validate and construct a stable ", $label, ".")]
            pub fn new(value: impl AsRef<str>) -> Result<Self, StableIdError> {
                let value = value.as_ref();
                if is_stable_dotted_id(value) {
                    Ok(Self(value.into()))
                } else {
                    Err(StableIdError::new($label, value))
                }
            }

            #[doc = concat!("Borrow the stable ", $label, ".")]
            pub fn as_str(&self) -> &str {
                &self.0
            }
        }

        impl Display for $name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str(self.as_str())
            }
        }

        impl FromStr for $name {
            type Err = StableIdError;

            fn from_str(value: &str) -> Result<Self, Self::Err> {
                Self::new(value)
            }
        }

        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
            where
                D: Deserializer<'de>,
            {
                let value = String::deserialize(deserializer)?;
                Self::new(value).map_err(serde::de::Error::custom)
            }
        }
    };
}

stable_id!(CanonicalOptionId, "canonical option ID");
stable_id!(RegistryRuleId, "registry rule ID");
stable_id!(CapabilityValueId, "capability value ID");

/// Open normalized identifier of a selected registry component.
pub type RegistryComponentId = crate::registry::registry_id::RegistryId;

fn is_stable_dotted_id(value: &str) -> bool {
    !value.is_empty()
        && value.split('.').all(|segment| {
            !segment.is_empty()
                && segment
                    .bytes()
                    .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_')
                && segment
                    .as_bytes()
                    .first()
                    .is_some_and(u8::is_ascii_alphanumeric)
        })
}

/// A stable identifier did not use canonical lowercase dotted syntax.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
#[error("invalid {kind} {value:?}; expected lowercase dotted identifiers")]
pub struct StableIdError {
    kind: &'static str,
    value: String,
}

impl StableIdError {
    fn new(kind: &'static str, value: &str) -> Self {
        Self {
            kind,
            value: value.to_owned(),
        }
    }

    /// Return the rejected spelling.
    pub fn value(&self) -> &str {
        &self.value
    }
}

/// Registry category owning a selected component and its validation metadata.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RegistryCategory {
    /// Dataset-format loaders.
    DatasetFormat,
    /// Endpoint protocol implementations.
    Endpoint,
    /// Export sinks.
    Exporter,
    /// Dataset samplers.
    Sampler,
    /// Request transports.
    Transport,
    /// Workload implementations.
    Workload,
}

impl Display for RegistryCategory {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::DatasetFormat => "dataset_format",
            Self::Endpoint => "endpoint",
            Self::Exporter => "exporter",
            Self::Sampler => "sampler",
            Self::Transport => "transport",
            Self::Workload => "workload",
        })
    }
}

/// Typed selector used by a declaration before a concrete component is known.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case", tag = "selector", content = "category")]
pub enum ConstraintSubject {
    /// The component selected in the named registry category.
    Selected(RegistryCategory),
}

impl ConstraintSubject {
    /// Return the selected registry category.
    pub const fn category(self) -> RegistryCategory {
        match self {
            Self::Selected(category) => category,
        }
    }
}

/// Concrete selected registry component named by a diagnostic or capability fact.
#[derive(Clone, Debug, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
pub struct RegistrySubject {
    category: RegistryCategory,
    component_id: RegistryComponentId,
}

impl RegistrySubject {
    /// Construct a concrete registry subject.
    pub fn new(category: RegistryCategory, component_id: RegistryComponentId) -> Self {
        Self {
            category,
            component_id,
        }
    }

    /// Return the registry category.
    pub const fn category(&self) -> RegistryCategory {
        self.category
    }

    /// Return the canonical selected component ID.
    pub fn component_id(&self) -> &RegistryComponentId {
        &self.component_id
    }
}

/// Capability family required by a semantic option constraint.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CapabilityRequirement {
    /// Cache-busting request mutation.
    CacheBust,
    /// Streaming request/response semantics.
    Streaming,
    /// Conversation-level system messages.
    SystemMessage,
    /// Exact raw token IDs.
    RawTokenIds,
    /// An input modality matching the resolved option value.
    InputModality,
    /// An output modality matching the resolved option value.
    OutputModality,
    /// Stable insertion-order replay required by fixed schedules.
    StableSequentialReplay,
    /// Multi-turn conversation structure required by user-centric phases.
    MultiTurnDataset,
    /// Token accounting: the endpoint tokenizes its input or reports output
    /// token counts, so an authored tokenizer can affect the measurement.
    Tokenizer,
}

/// A concrete capability fact projected by a selected registry entry.
#[derive(Clone, Debug, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case", tag = "capability", content = "value")]
pub enum Capability {
    /// Cache-busting request mutation.
    CacheBust,
    /// Streaming request/response semantics.
    Streaming,
    /// Conversation-level system messages.
    SystemMessage,
    /// Exact raw token IDs are required by this component.
    RawTokenIds,
    /// Accepted input modality.
    InputModality(CapabilityValueId),
    /// Produced output modality.
    OutputModality(CapabilityValueId),
    /// Stable insertion-order replay.
    StableSequentialReplay,
    /// Multi-turn conversation structure.
    MultiTurnDataset,
    /// The component tokenizes input or reports output token counts.
    Tokenizer,
}

impl Capability {
    /// Return the requirement family satisfied by this fact.
    pub const fn requirement(&self) -> CapabilityRequirement {
        match self {
            Self::CacheBust => CapabilityRequirement::CacheBust,
            Self::Streaming => CapabilityRequirement::Streaming,
            Self::SystemMessage => CapabilityRequirement::SystemMessage,
            Self::RawTokenIds => CapabilityRequirement::RawTokenIds,
            Self::InputModality(_) => CapabilityRequirement::InputModality,
            Self::OutputModality(_) => CapabilityRequirement::OutputModality,
            Self::StableSequentialReplay => CapabilityRequirement::StableSequentialReplay,
            Self::MultiTurnDataset => CapabilityRequirement::MultiTurnDataset,
            Self::Tokenizer => CapabilityRequirement::Tokenizer,
        }
    }
}

/// Typed trigger deciding how a resolved option participates in a rule.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ConstraintPredicate {
    /// The option is present.
    OptionPresent,
    /// The option resolves to enabled.
    OptionEnabled,
    /// The option's typed value must match a capability value.
    OptionValue,
    /// Presence of the selected capability requires the option.
    CapabilityPresent,
}

/// Semantic relation between an option and a registry capability.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ConstraintRelation {
    /// The trigger requires the named capability or option.
    Requires,
    /// The trigger forbids the named capability or option.
    Forbids,
}

/// Deterministically ordered category-owned option constraint.
#[derive(Clone, Debug, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
pub struct OptionConstraint {
    subject: ConstraintSubject,
    option: CanonicalOptionId,
    rule_id: RegistryRuleId,
    predicate: ConstraintPredicate,
    relation: ConstraintRelation,
    requirement: CapabilityRequirement,
}

impl OptionConstraint {
    /// Construct one generic typed option relation.
    pub fn new(
        option: CanonicalOptionId,
        subject: ConstraintSubject,
        requirement: CapabilityRequirement,
        rule_id: RegistryRuleId,
        predicate: ConstraintPredicate,
        relation: ConstraintRelation,
    ) -> Self {
        Self {
            subject,
            option,
            rule_id,
            predicate,
            relation,
            requirement,
        }
    }

    /// Require a selected capability when an option is present.
    pub fn requires_when_present(
        option: CanonicalOptionId,
        subject: ConstraintSubject,
        requirement: CapabilityRequirement,
        rule_id: RegistryRuleId,
    ) -> Self {
        Self::new(
            option,
            subject,
            requirement,
            rule_id,
            ConstraintPredicate::OptionPresent,
            ConstraintRelation::Requires,
        )
    }

    /// Forbid a selected capability when an option is present.
    pub fn forbids_when_present(
        option: CanonicalOptionId,
        subject: ConstraintSubject,
        requirement: CapabilityRequirement,
        rule_id: RegistryRuleId,
    ) -> Self {
        Self::new(
            option,
            subject,
            requirement,
            rule_id,
            ConstraintPredicate::OptionPresent,
            ConstraintRelation::Forbids,
        )
    }

    /// Require a selected capability when a boolean option is enabled.
    pub fn requires_when_enabled(
        option: CanonicalOptionId,
        subject: ConstraintSubject,
        requirement: CapabilityRequirement,
        rule_id: RegistryRuleId,
    ) -> Self {
        Self::new(
            option,
            subject,
            requirement,
            rule_id,
            ConstraintPredicate::OptionEnabled,
            ConstraintRelation::Requires,
        )
    }

    /// Forbid a selected capability when a boolean option is enabled.
    pub fn forbids_when_enabled(
        option: CanonicalOptionId,
        subject: ConstraintSubject,
        requirement: CapabilityRequirement,
        rule_id: RegistryRuleId,
    ) -> Self {
        Self::new(
            option,
            subject,
            requirement,
            rule_id,
            ConstraintPredicate::OptionEnabled,
            ConstraintRelation::Forbids,
        )
    }

    /// Require a capability value matching the resolved option value.
    pub fn requires_matching_value(
        option: CanonicalOptionId,
        subject: ConstraintSubject,
        requirement: CapabilityRequirement,
        rule_id: RegistryRuleId,
    ) -> Self {
        Self::new(
            option,
            subject,
            requirement,
            rule_id,
            ConstraintPredicate::OptionValue,
            ConstraintRelation::Requires,
        )
    }

    /// Forbid a capability value matching the resolved option value.
    pub fn forbids_matching_value(
        option: CanonicalOptionId,
        subject: ConstraintSubject,
        requirement: CapabilityRequirement,
        rule_id: RegistryRuleId,
    ) -> Self {
        Self::new(
            option,
            subject,
            requirement,
            rule_id,
            ConstraintPredicate::OptionValue,
            ConstraintRelation::Forbids,
        )
    }

    /// Require an option when the selected component publishes a capability.
    pub fn requires_option_for_capability(
        option: CanonicalOptionId,
        subject: ConstraintSubject,
        requirement: CapabilityRequirement,
        rule_id: RegistryRuleId,
    ) -> Self {
        Self::new(
            option,
            subject,
            requirement,
            rule_id,
            ConstraintPredicate::CapabilityPresent,
            ConstraintRelation::Requires,
        )
    }

    /// Forbid an option when the selected component publishes a capability.
    pub fn forbids_option_for_capability(
        option: CanonicalOptionId,
        subject: ConstraintSubject,
        requirement: CapabilityRequirement,
        rule_id: RegistryRuleId,
    ) -> Self {
        Self::new(
            option,
            subject,
            requirement,
            rule_id,
            ConstraintPredicate::CapabilityPresent,
            ConstraintRelation::Forbids,
        )
    }

    /// Return the canonical option owner.
    pub fn option(&self) -> &CanonicalOptionId {
        &self.option
    }

    /// Return the category selector.
    pub const fn subject(&self) -> ConstraintSubject {
        self.subject
    }

    /// Return the stable rule ID.
    pub fn rule_id(&self) -> &RegistryRuleId {
        &self.rule_id
    }

    /// Return the typed trigger.
    pub const fn predicate(&self) -> ConstraintPredicate {
        self.predicate
    }

    /// Return the rule relation.
    pub const fn relation(&self) -> ConstraintRelation {
        self.relation
    }

    /// Return the required capability family.
    pub const fn requirement(&self) -> CapabilityRequirement {
        self.requirement
    }

    /// Evaluate the generic relation after the caller resolves typed facts.
    ///
    /// `triggered` means this rule's predicate matched the resolved option or
    /// selected capability. `related_fact_present` means the relation's target
    /// capability or option is present. An untriggered rule is always
    /// satisfied; a triggered `requires` rule needs the target, while a
    /// triggered `forbids` rule needs it absent.
    pub const fn is_satisfied(&self, triggered: bool, related_fact_present: bool) -> bool {
        if !triggered {
            return true;
        }
        match self.relation {
            ConstraintRelation::Requires => related_fact_present,
            ConstraintRelation::Forbids => !related_fact_present,
        }
    }
}

/// Deterministic semantic constraints contributed once by a registry category.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize)]
pub struct RegistryConstraintSet {
    category: RegistryCategory,
    constraints: Vec<OptionConstraint>,
}

impl RegistryConstraintSet {
    /// Construct a checked constraint set and normalize rule ordering.
    pub fn new(
        category: RegistryCategory,
        mut constraints: Vec<OptionConstraint>,
    ) -> Result<Self, RegistryProjectionError> {
        if let Some(constraint) = constraints
            .iter()
            .find(|constraint| constraint.subject.category() != category)
        {
            return Err(RegistryProjectionError::SubjectCategoryMismatch {
                set_category: category,
                rule_id: constraint.rule_id.clone(),
                subject_category: constraint.subject.category(),
            });
        }
        let mut rule_ids = BTreeSet::new();
        for constraint in &constraints {
            if !rule_ids.insert(constraint.rule_id.clone()) {
                return Err(RegistryProjectionError::DuplicateRuleId(
                    constraint.rule_id.clone(),
                ));
            }
        }
        constraints.sort();
        Ok(Self {
            category,
            constraints,
        })
    }

    /// Return the owning registry category.
    pub const fn category(&self) -> RegistryCategory {
        self.category
    }

    /// Return constraints in deterministic order.
    pub fn constraints(&self) -> &[OptionConstraint] {
        &self.constraints
    }
}

/// Deterministic capability facts contributed by one selected registry entry.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize)]
pub struct RegistryCapabilityProjection {
    subject: RegistrySubject,
    capabilities: BTreeSet<Capability>,
}

impl RegistryCapabilityProjection {
    /// Construct a projection and normalize capability ordering.
    pub fn new(
        subject: RegistrySubject,
        capabilities: impl IntoIterator<Item = Capability>,
    ) -> Self {
        Self {
            subject,
            capabilities: capabilities.into_iter().collect(),
        }
    }

    /// Return the selected component.
    pub fn subject(&self) -> &RegistrySubject {
        &self.subject
    }

    /// Return capability facts in deterministic order.
    pub fn capabilities(&self) -> &BTreeSet<Capability> {
        &self.capabilities
    }
}

/// Invalid registry-entry option metadata.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum RegistryProjectionError {
    /// The entry declared one stable rule ID more than once.
    #[error("duplicate registry option rule ID {0}")]
    DuplicateRuleId(RegistryRuleId),
    /// A category set contained a rule selecting a different category.
    #[error(
        "registry option rule {rule_id} selects {subject_category}, \
         but it was registered in the {set_category} category"
    )]
    SubjectCategoryMismatch {
        /// Category of the containing constraint set.
        set_category: RegistryCategory,
        /// Offending stable rule ID.
        rule_id: RegistryRuleId,
        /// Category selected by the offending rule.
        subject_category: RegistryCategory,
    },
    /// A frozen composition contributed capability facts for one subject twice.
    #[error("duplicate registry option capability projection for {category} {component_id}")]
    DuplicateCapabilitySubject {
        /// Category of the duplicated component.
        category: RegistryCategory,
        /// Canonical component identifier.
        component_id: RegistryComponentId,
    },
    /// A declarative rule used a trigger or option that the pure validator
    /// cannot evaluate from a resolved run.
    #[error("unsupported registry option constraint {rule_id}: {reason}")]
    UnsupportedConstraint {
        /// Stable identifier of the rejected rule.
        rule_id: RegistryRuleId,
        /// Bounded explanation of the unsupported declaration.
        reason: Box<str>,
    },
}

/// Typed deterministic registry-validation failure.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RegistryDiagnostic {
    option: CanonicalOptionId,
    subject: RegistrySubject,
    rule_id: RegistryRuleId,
    message: Box<str>,
}

impl RegistryDiagnostic {
    /// Construct a diagnostic from typed validation context.
    pub fn new(
        option: CanonicalOptionId,
        subject: RegistrySubject,
        rule_id: RegistryRuleId,
        message: impl Into<Box<str>>,
    ) -> Self {
        Self {
            option,
            subject,
            rule_id,
            message: message.into(),
        }
    }

    /// Return the canonical option.
    pub fn option(&self) -> &CanonicalOptionId {
        &self.option
    }

    /// Return the selected registry subject.
    pub fn subject(&self) -> &RegistrySubject {
        &self.subject
    }

    /// Return the stable rule ID.
    pub fn rule_id(&self) -> &RegistryRuleId {
        &self.rule_id
    }

    /// Return the actionable detail.
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl Display for RegistryDiagnostic {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} is incompatible with {} {} (rule {}): {}",
            self.option,
            self.subject.category,
            self.subject.component_id,
            self.rule_id,
            self.message
        )
    }
}

impl std::error::Error for RegistryDiagnostic {}

/// Explicit inventory entry for a pure category-local rule not yet declarative.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize)]
pub struct CategoryLocalDeferral {
    rule_id: RegistryRuleId,
    option: CanonicalOptionId,
    category: RegistryCategory,
    requirement: Option<CapabilityRequirement>,
    reason: Box<str>,
    migration_issue: Box<str>,
}

impl CategoryLocalDeferral {
    /// Construct a non-empty, reviewable deferral entry.
    pub fn new(
        rule_id: RegistryRuleId,
        option: CanonicalOptionId,
        category: RegistryCategory,
        reason: impl AsRef<str>,
        migration_issue: impl AsRef<str>,
    ) -> Result<Self, DeferralError> {
        let reason = reason.as_ref().trim();
        if reason.is_empty() {
            return Err(DeferralError::MissingReason);
        }
        let migration_issue = migration_issue.as_ref().trim();
        if migration_issue.is_empty() {
            return Err(DeferralError::MissingMigrationIssue);
        }
        Ok(Self {
            rule_id,
            option,
            category,
            requirement: None,
            reason: reason.into(),
            migration_issue: migration_issue.into(),
        })
    }

    /// Construct a deferral whose loaded-data check still has a typed
    /// capability requirement for discovery and help projection.
    pub fn for_capability(
        rule_id: RegistryRuleId,
        option: CanonicalOptionId,
        category: RegistryCategory,
        requirement: CapabilityRequirement,
        reason: impl AsRef<str>,
        migration_issue: impl AsRef<str>,
    ) -> Result<Self, DeferralError> {
        let mut deferral = Self::new(rule_id, option, category, reason, migration_issue)?;
        deferral.requirement = Some(requirement);
        Ok(deferral)
    }

    /// Return the stable rule ID of the retained category-local check.
    pub fn rule_id(&self) -> &RegistryRuleId {
        &self.rule_id
    }

    /// Return the canonical option.
    pub fn option(&self) -> &CanonicalOptionId {
        &self.option
    }

    /// Return the owning category.
    pub const fn category(&self) -> RegistryCategory {
        self.category
    }

    /// Return the capability family used by the retained loaded-data check.
    pub const fn requirement(&self) -> Option<CapabilityRequirement> {
        self.requirement
    }

    /// Return why this rule remains category-local.
    pub fn reason(&self) -> &str {
        &self.reason
    }

    /// Return the issue tracking declarative migration.
    pub fn migration_issue(&self) -> &str {
        &self.migration_issue
    }
}

/// Registered pure category-local rule that is not declarative metadata.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize)]
pub struct CategoryLocalRule {
    rule_id: RegistryRuleId,
    option: CanonicalOptionId,
    category: RegistryCategory,
    description: Box<str>,
}

impl CategoryLocalRule {
    /// Construct one reviewable category-local pure rule registration.
    pub fn new(
        rule_id: RegistryRuleId,
        option: CanonicalOptionId,
        category: RegistryCategory,
        description: impl AsRef<str>,
    ) -> Result<Self, CategoryLocalRuleError> {
        let description = description.as_ref().trim();
        if description.is_empty() {
            return Err(CategoryLocalRuleError::MissingDescription);
        }
        Ok(Self {
            rule_id,
            option,
            category,
            description: description.into(),
        })
    }

    /// Return the stable rule ID.
    pub fn rule_id(&self) -> &RegistryRuleId {
        &self.rule_id
    }

    /// Return the canonical option owned by the rule.
    pub fn option(&self) -> &CanonicalOptionId {
        &self.option
    }

    /// Return the registry category owning the validator.
    pub const fn category(&self) -> RegistryCategory {
        self.category
    }

    /// Return the bounded semantic description of the local rule.
    pub fn description(&self) -> &str {
        &self.description
    }
}

/// Invalid category-local rule registration metadata.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum CategoryLocalRuleError {
    /// No semantic description was supplied.
    #[error("category-local rule requires a non-empty description")]
    MissingDescription,
}

/// Invalid category-local deferral metadata.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum DeferralError {
    /// No actionable reason was supplied.
    #[error("category-local deferral requires a non-empty reason")]
    MissingReason,
    /// No migration issue was supplied.
    #[error("category-local deferral requires a non-empty migration issue")]
    MissingMigrationIssue,
}

/// Validation of a resolved run against one composed registry's option
/// constraints, capability projections and category-local rules.
///
/// The composing crate implements it for its frozen registry; canonical
/// planning, which sits below that registry, calls it through the planning
/// catalog its composition root hands in.
pub trait RegistryOptionValidation {
    /// Validate a resolved run solely from typed data and frozen registry facts.
    fn validate_registry_options(
        &self,
        run: &crate::config::model::BenchmarkRun,
    ) -> Result<(), RegistryDiagnostic>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stable_ids_accept_canonical_dotted_names_and_reject_alias_spellings() {
        assert_eq!(
            CanonicalOptionId::new("dataset.cache_bust")
                .unwrap()
                .as_str(),
            "dataset.cache_bust"
        );
        assert!(CanonicalOptionId::new("Dataset.CacheBust").is_err());
        assert!(CanonicalOptionId::new("dataset-cache-bust").is_err());
        assert!(CanonicalOptionId::new(" dataset.cache_bust").is_err());

        assert_eq!(
            RegistryRuleId::new("endpoint.cache_bust.v1")
                .unwrap()
                .as_str(),
            "endpoint.cache_bust.v1"
        );
        assert!(RegistryRuleId::new("endpoint..cache_bust").is_err());
    }

    #[test]
    fn constraints_sort_by_category_option_subject_and_rule() {
        let endpoint = ConstraintSubject::Selected(RegistryCategory::Endpoint);
        let transport = ConstraintSubject::Selected(RegistryCategory::Transport);
        let mut constraints = [
            OptionConstraint::requires_when_present(
                CanonicalOptionId::new("endpoint.streaming").unwrap(),
                transport,
                CapabilityRequirement::Streaming,
                RegistryRuleId::new("transport.streaming.v1").unwrap(),
            ),
            OptionConstraint::requires_when_present(
                CanonicalOptionId::new("dataset.cache_bust").unwrap(),
                endpoint,
                CapabilityRequirement::CacheBust,
                RegistryRuleId::new("endpoint.cache_bust.v1").unwrap(),
            ),
        ];

        constraints.sort();

        assert_eq!(constraints[0].rule_id().as_str(), "endpoint.cache_bust.v1");
        assert_eq!(constraints[1].rule_id().as_str(), "transport.streaming.v1");
    }

    #[test]
    fn generic_relation_semantics_cover_requires_and_forbids() {
        let subject = ConstraintSubject::Selected(RegistryCategory::Endpoint);
        let requires = OptionConstraint::requires_when_present(
            CanonicalOptionId::new("dataset.cache_bust").unwrap(),
            subject,
            CapabilityRequirement::CacheBust,
            RegistryRuleId::new("endpoint.cache_bust.v1").unwrap(),
        );
        let forbids = OptionConstraint::forbids_when_present(
            CanonicalOptionId::new("dataset.raw_payload").unwrap(),
            subject,
            CapabilityRequirement::RawTokenIds,
            RegistryRuleId::new("endpoint.raw_payload.v1").unwrap(),
        );

        assert!(requires.is_satisfied(false, false));
        assert!(!requires.is_satisfied(true, false));
        assert!(requires.is_satisfied(true, true));
        assert!(forbids.is_satisfied(false, true));
        assert!(forbids.is_satisfied(true, false));
        assert!(!forbids.is_satisfied(true, true));
        assert_eq!(forbids.relation(), ConstraintRelation::Forbids);
    }

    #[test]
    fn forbids_constructors_cover_every_predicate() {
        let option = || CanonicalOptionId::new("endpoint.option").unwrap();
        let rule = |suffix: &str| RegistryRuleId::new(format!("endpoint.{suffix}.v1")).unwrap();
        let subject = ConstraintSubject::Selected(RegistryCategory::Endpoint);
        let constraints = [
            OptionConstraint::forbids_when_present(
                option(),
                subject,
                CapabilityRequirement::CacheBust,
                rule("present"),
            ),
            OptionConstraint::forbids_when_enabled(
                option(),
                subject,
                CapabilityRequirement::Streaming,
                rule("enabled"),
            ),
            OptionConstraint::forbids_matching_value(
                option(),
                subject,
                CapabilityRequirement::InputModality,
                rule("value"),
            ),
            OptionConstraint::forbids_option_for_capability(
                option(),
                subject,
                CapabilityRequirement::RawTokenIds,
                rule("capability"),
            ),
        ];

        assert_eq!(
            constraints
                .iter()
                .map(OptionConstraint::predicate)
                .collect::<Vec<_>>(),
            vec![
                ConstraintPredicate::OptionPresent,
                ConstraintPredicate::OptionEnabled,
                ConstraintPredicate::OptionValue,
                ConstraintPredicate::CapabilityPresent,
            ]
        );
        assert!(
            constraints
                .iter()
                .all(|constraint| constraint.relation() == ConstraintRelation::Forbids)
        );
    }

    #[test]
    fn diagnostics_keep_typed_deterministic_context() {
        let diagnostic = RegistryDiagnostic::new(
            CanonicalOptionId::new("dataset.cache_bust").unwrap(),
            RegistrySubject::new(
                RegistryCategory::Endpoint,
                RegistryComponentId::new("chat").unwrap(),
            ),
            RegistryRuleId::new("endpoint.cache_bust.v1").unwrap(),
            "cache bust requires endpoint capability cache_bust",
        );

        assert_eq!(diagnostic.option().as_str(), "dataset.cache_bust");
        assert_eq!(diagnostic.subject().component_id().as_str(), "chat");
        assert_eq!(diagnostic.rule_id().as_str(), "endpoint.cache_bust.v1");
        assert_eq!(
            diagnostic.to_string(),
            "dataset.cache_bust is incompatible with endpoint chat \
             (rule endpoint.cache_bust.v1): cache bust requires endpoint capability cache_bust"
        );
    }

    #[test]
    fn category_local_deferrals_require_a_reason_and_issue() {
        assert!(
            CategoryLocalDeferral::new(
                RegistryRuleId::new("endpoint.raw_token_ids.loaded_data.v1").unwrap(),
                CanonicalOptionId::new("dataset.raw_token_ids").unwrap(),
                RegistryCategory::Endpoint,
                "",
                "AIPERF-123",
            )
            .is_err()
        );
        assert!(
            CategoryLocalDeferral::new(
                RegistryRuleId::new("endpoint.raw_token_ids.loaded_data.v1").unwrap(),
                CanonicalOptionId::new("dataset.raw_token_ids").unwrap(),
                RegistryCategory::Endpoint,
                "depends on materialized turn data",
                "",
            )
            .is_err()
        );
        let deferral = CategoryLocalDeferral::new(
            RegistryRuleId::new("endpoint.raw_token_ids.loaded_data.v1").unwrap(),
            CanonicalOptionId::new("dataset.raw_token_ids").unwrap(),
            RegistryCategory::Endpoint,
            "depends on materialized turn data",
            "AIPERF-123",
        )
        .unwrap();
        assert_eq!(
            deferral.rule_id().as_str(),
            "endpoint.raw_token_ids.loaded_data.v1"
        );
        assert_eq!(deferral.requirement(), None);
        assert_eq!(deferral.migration_issue(), "AIPERF-123");

        let typed = CategoryLocalDeferral::for_capability(
            RegistryRuleId::new("endpoint.raw_token_ids.typed.v1").unwrap(),
            CanonicalOptionId::new("dataset.raw_token_ids").unwrap(),
            RegistryCategory::Endpoint,
            CapabilityRequirement::RawTokenIds,
            "depends on materialized turn data",
            "AIPERF-123",
        )
        .unwrap();
        assert_eq!(
            typed.requirement(),
            Some(CapabilityRequirement::RawTokenIds)
        );
    }

    #[test]
    fn category_local_rules_require_a_description_and_keep_typed_identity() {
        let rule_id = RegistryRuleId::new("endpoint.extra.strict_decode.v1").unwrap();
        assert!(
            CategoryLocalRule::new(
                rule_id.clone(),
                CanonicalOptionId::new("endpoint.extra").unwrap(),
                RegistryCategory::Endpoint,
                "",
            )
            .is_err()
        );

        let rule = CategoryLocalRule::new(
            rule_id,
            CanonicalOptionId::new("endpoint.extra").unwrap(),
            RegistryCategory::Endpoint,
            "strictly decode endpoint-owned extra configuration",
        )
        .unwrap();
        assert_eq!(rule.rule_id().as_str(), "endpoint.extra.strict_decode.v1");
        assert_eq!(rule.option().as_str(), "endpoint.extra");
        assert_eq!(rule.category(), RegistryCategory::Endpoint);
    }

    #[test]
    fn component_ids_remain_open_and_projection_rejects_duplicate_rules() {
        assert_eq!(
            RegistryComponentId::new("Vendor:Model/Endpoint")
                .unwrap()
                .as_str(),
            "vendor:model/endpoint"
        );
        let rule = OptionConstraint::requires_when_present(
            CanonicalOptionId::new("dataset.cache_bust").unwrap(),
            ConstraintSubject::Selected(RegistryCategory::Endpoint),
            CapabilityRequirement::CacheBust,
            RegistryRuleId::new("endpoint.cache_bust.v1").unwrap(),
        );
        let error =
            RegistryConstraintSet::new(RegistryCategory::Endpoint, vec![rule.clone(), rule])
                .unwrap_err();

        assert!(matches!(error, RegistryProjectionError::DuplicateRuleId(_)));
    }
}
