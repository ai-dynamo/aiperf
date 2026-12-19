// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Immutable resolved-trial identity and canonical expansion data.

pub mod capacity;

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    num::NonZeroUsize,
    rc::Rc,
};

use crate::model::core::{EvalTaskRef, TrialDefinition, TrialId};
use crate::model::wire::package::{ModelBindingId, ModelBindingSpec};
use crate::source::import::{HarborTaskPackage, ImportedTask};
use aiperf_core::digest::artifact_digest::ArtifactDigest;

pub(crate) const MAX_FACTOR_TEXT_BYTES: usize = 256;

pub(crate) const MAX_EXPANDED_TRIALS: usize = 10_000;

/// Immutable caller-owned namespace for one append-only suite execution.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EvalRunId(ArtifactDigest);

impl EvalRunId {
    /// Creates one caller-owned run namespace from an immutable digest.
    pub fn new(digest: ArtifactDigest) -> Self {
        Self(digest)
    }

    /// Borrows the immutable run namespace digest.
    pub fn digest(&self) -> &ArtifactDigest {
        &self.0
    }
}

/// Stable identity for one expanded suite position across independently named runs.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RepetitionAssignmentId(ArtifactDigest);

impl RepetitionAssignmentId {
    /// Borrows the canonical assignment identity.
    pub fn as_str(&self) -> &str {
        self.0.as_str()
    }

    /// Borrows the canonical assignment digest.
    pub fn digest(&self) -> &ArtifactDigest {
        &self.0
    }
}

/// Immutable scheduler capacity namespace for one selected task model binding.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct ModelCapacityKey(ArtifactDigest);

impl ModelCapacityKey {
    /// Derives a capacity key from the imported task and every binding runtime field.
    pub fn from_task_binding(task: &EvalTaskRef, binding: &ModelBindingSpec) -> Self {
        let binding_identity = binding.identity_digest();
        let mut material = Vec::new();
        append_field(
            &mut material,
            "domain",
            b"aiperf-native-graph-model-capacity-v1",
        );
        append_field(&mut material, "task-id", task.id.as_str().as_bytes());
        append_field(
            &mut material,
            "task-digest",
            task.digest.as_str().as_bytes(),
        );
        append_field(
            &mut material,
            "binding-identity",
            binding_identity.as_str().as_bytes(),
        );
        Self(ArtifactDigest::from_bytes(&material))
    }

    /// Borrows the opaque immutable scheduler capacity identity.
    pub fn digest(&self) -> &ArtifactDigest {
        &self.0
    }
}

/// Full immutable selection for the binding an expanded trial will execute.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SelectedModelBinding {
    binding_id: ModelBindingId,
    identity_digest: ArtifactDigest,
    capacity_key: ModelCapacityKey,
}

impl SelectedModelBinding {
    pub(crate) fn from_task_binding(task: &EvalTaskRef, binding: &ModelBindingSpec) -> Self {
        Self {
            binding_id: binding.id.clone(),
            identity_digest: binding.identity_digest(),
            capacity_key: ModelCapacityKey::from_task_binding(task, binding),
        }
    }

    /// Borrows the identity covering every selected binding runtime field.
    pub fn identity_digest(&self) -> &ArtifactDigest {
        &self.identity_digest
    }

    /// Borrows the package-scoped scheduler capacity key.
    pub fn capacity_key(&self) -> &ModelCapacityKey {
        &self.capacity_key
    }
}

/// Resource units one resolved trial must lease before it can execute.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResourceLeaseRequest {
    cpu_units: u32,
    memory_bytes: u64,
    model_binding_units: BTreeMap<ModelCapacityKey, u32>,
}

impl ResourceLeaseRequest {
    /// Creates a finite positive resource request with nonzero model-binding weights.
    pub fn new(
        cpu_units: u32,
        memory_bytes: u64,
        model_binding_units: BTreeMap<ModelCapacityKey, u32>,
    ) -> Result<Self, SuiteResolutionError> {
        if cpu_units == 0 {
            return Err(SuiteResolutionError::ZeroResourceRequest("cpu_units"));
        }
        if memory_bytes == 0 {
            return Err(SuiteResolutionError::ZeroResourceRequest("memory_bytes"));
        }
        if model_binding_units.values().any(|units| *units == 0) {
            return Err(SuiteResolutionError::ZeroResourceRequest(
                "model_binding_units",
            ));
        }
        Ok(Self {
            cpu_units,
            memory_bytes,
            model_binding_units,
        })
    }

    /// Returns the CPU admission weight.
    #[cfg(any(test, feature = "test-util"))]
    pub const fn cpu_units(&self) -> u32 {
        self.cpu_units
    }

    /// Returns package-scoped per-model admission weights in deterministic key order.
    pub fn model_binding_units(&self) -> &BTreeMap<ModelCapacityKey, u32> {
        &self.model_binding_units
    }
}

/// One authored trial axis and its repetition count within a suite manifest.
#[derive(Clone, Debug, PartialEq)]
pub struct SuiteEntrySpec {
    imported: Rc<ImportedTask>,
    trial: TrialDefinition,
    repetitions: NonZeroUsize,
    resources: Rc<ResourceLeaseRequest>,
    paired_factors: Rc<BTreeMap<String, String>>,
    selected_model_binding: Option<SelectedModelBinding>,
}

impl SuiteEntrySpec {
    /// Combines an imported task snapshot with an exactly matching trial identity.
    pub fn from_imported(
        imported: ImportedTask,
        trial: TrialDefinition,
        repetitions: NonZeroUsize,
        resources: ResourceLeaseRequest,
    ) -> Result<Self, SuiteResolutionError> {
        Self::from_imported_with_factors(imported, trial, repetitions, resources, BTreeMap::new())
    }

    /// Combines an imported task snapshot with paired-comparison factor labels.
    pub fn from_imported_with_factors(
        imported: ImportedTask,
        trial: TrialDefinition,
        repetitions: NonZeroUsize,
        resources: ResourceLeaseRequest,
        paired_factors: BTreeMap<String, String>,
    ) -> Result<Self, SuiteResolutionError> {
        Self::from_snapshot_with_factors(
            Rc::new(imported),
            trial,
            repetitions,
            Rc::new(resources),
            Rc::new(paired_factors),
            None,
        )
    }

    pub(crate) fn from_snapshot_with_factors(
        imported: Rc<ImportedTask>,
        trial: TrialDefinition,
        repetitions: NonZeroUsize,
        resources: Rc<ResourceLeaseRequest>,
        paired_factors: Rc<BTreeMap<String, String>>,
        selected_model_binding: Option<SelectedModelBinding>,
    ) -> Result<Self, SuiteResolutionError> {
        let Some(native_graph) = imported.package.native_graph() else {
            return Err(SuiteResolutionError::NotNativeGraphTask);
        };
        if trial.task != imported.task {
            return Err(SuiteResolutionError::TrialTaskMismatch);
        }
        let declared_capacity_keys = native_graph
            .model_bindings()
            .iter()
            .map(|binding| ModelCapacityKey::from_task_binding(&imported.task, binding))
            .collect::<BTreeSet<_>>();
        if let Some(foreign_key) = resources
            .model_binding_units()
            .keys()
            .find(|key| !declared_capacity_keys.contains(*key))
        {
            return Err(SuiteResolutionError::ForeignResourceCapacityKey {
                key: foreign_key.digest().clone(),
            });
        }
        let selected_model_binding = match (native_graph.profile(), selected_model_binding) {
            (crate::model::wire::package::NativeGraphProfile::ExternallyDriven, None) => None,
            (crate::model::wire::package::NativeGraphProfile::ExternallyDriven, Some(_)) => {
                return Err(SuiteResolutionError::ExternalTrialModelBinding);
            }
            (crate::model::wire::package::NativeGraphProfile::NativeGraph, Some(binding)) => {
                Some(binding)
            }
            (crate::model::wire::package::NativeGraphProfile::NativeGraph, None) => Some(
                select_trial_model_binding(&imported.task, native_graph.model_bindings(), &trial)?,
            ),
        };
        Ok(Self {
            imported,
            trial,
            repetitions,
            resources,
            paired_factors,
            selected_model_binding,
        })
    }

    /// Borrows the importer-owned package snapshot used for every repetition.
    pub fn package(&self) -> &HarborTaskPackage {
        &self.imported.package
    }

    /// Borrows the complete immutable imported-task snapshot used by this trial.
    pub fn imported(&self) -> &ImportedTask {
        &self.imported
    }

    /// Borrows the content-addressed task identity derived during import.
    pub fn task(&self) -> &EvalTaskRef {
        &self.imported.task
    }

    /// Borrows the expanded immutable trial definition.
    pub fn trial(&self) -> &TrialDefinition {
        &self.trial
    }

    /// Returns the authored repetition count.
    pub const fn repetitions(&self) -> NonZeroUsize {
        self.repetitions
    }

    /// Borrows the resources required by every repetition.
    pub fn resources(&self) -> &ResourceLeaseRequest {
        &self.resources
    }

    /// Borrows paired-comparison factor labels in canonical key order.
    pub fn paired_factors(&self) -> &BTreeMap<String, String> {
        &self.paired_factors
    }

    /// Borrows the complete immutable model-binding selection for this trial axis.
    pub fn selected_model_binding(&self) -> Option<&SelectedModelBinding> {
        self.selected_model_binding.as_ref()
    }
    /// Shares the immutable scheduled resource request.
    #[cfg(any(test, feature = "test-util"))]
    pub fn resource_handle(&self) -> Rc<ResourceLeaseRequest> {
        self.resources.clone()
    }
}

/// Ordered NativeGraph suite definition retained before environment provisioning.
#[derive(Clone, Debug, PartialEq)]
pub struct NativeGraphSuiteManifest {
    trials: Vec<SuiteEntrySpec>,
}

impl NativeGraphSuiteManifest {
    /// Creates an ordered suite of independently acquired NativeGraph task references.
    pub fn new(trials: Vec<SuiteEntrySpec>) -> Result<Self, SuiteResolutionError> {
        if trials.is_empty() {
            return Err(SuiteResolutionError::EmptyManifest);
        }
        if trials.len() > MAX_EXPANDED_TRIALS {
            return Err(SuiteResolutionError::ManifestTrialLimitExceeded {
                requested: trials.len(),
                limit: MAX_EXPANDED_TRIALS,
            });
        }
        let external_trials = trials
            .iter()
            .filter(|trial| {
                trial.package().native_graph().is_some_and(|plan| {
                    plan.profile()
                        == crate::model::wire::package::NativeGraphProfile::ExternallyDriven
                })
            })
            .count();
        if external_trials != 0 && external_trials != trials.len() {
            return Err(SuiteResolutionError::MixedNativeGraphProfiles);
        }
        if external_trials > 1 {
            return Err(SuiteResolutionError::ExternalManifestTrialAxes {
                requested: external_trials,
            });
        }
        if external_trials == 1 && trials[0].repetitions().get() != 1 {
            return Err(SuiteResolutionError::ExternalTrialRepetitionCount {
                requested: trials[0].repetitions().get(),
            });
        }
        Ok(Self { trials })
    }

    /// Computes the immutable identity of this resolved suite definition.
    pub fn identity_digest(&self) -> ArtifactDigest {
        let mut material = Vec::new();
        append_field(&mut material, "domain", b"aiperf-native-graph-suite-v1");
        append_field(
            &mut material,
            "trial-count",
            self.trials.len().to_string().as_bytes(),
        );
        for (index, trial) in self.trials.iter().enumerate() {
            append_field(&mut material, "trial-index", index.to_string().as_bytes());
            append_field(
                &mut material,
                "task-id",
                trial.task().id.as_str().as_bytes(),
            );
            append_field(
                &mut material,
                "task-digest",
                trial.task().digest.as_str().as_bytes(),
            );
            append_field(
                &mut material,
                "package-digest",
                trial.package().identity_digest().as_str().as_bytes(),
            );
            append_field(
                &mut material,
                "trial-definition-digest",
                trial.trial.identity_digest().as_str().as_bytes(),
            );
            append_field(
                &mut material,
                "repetitions",
                trial.repetitions.get().to_string().as_bytes(),
            );
            if let Some(binding) = &trial.selected_model_binding {
                append_field(
                    &mut material,
                    "selected-model-binding-identity",
                    binding.identity_digest().as_str().as_bytes(),
                );
                append_field(
                    &mut material,
                    "selected-model-capacity-key",
                    binding.capacity_key().digest().as_str().as_bytes(),
                );
            } else {
                append_field(&mut material, "selected-model-binding-identity", b"none");
                append_field(&mut material, "selected-model-capacity-key", b"none");
            }
            append_resource_request(&mut material, trial.resources());
            append_paired_factors(&mut material, trial.paired_factors());
        }
        ArtifactDigest::from_bytes(&material)
    }

    /// Expands repetitions into deterministic resolved trials without executing them.
    ///
    /// Expansion is task-major in manifest order — every repetition of one task
    /// before the next — with no shuffle; the eval-scheduler lane's seeded
    /// interleaved order (`RunOrder::Interleaved`) does not apply to this
    /// NativeGraph lane, which has no endpoint profiles.
    pub fn resolve(
        &self,
        run_id: EvalRunId,
    ) -> Result<ResolvedNativeGraphSuite, SuiteResolutionError> {
        let manifest_digest = self.identity_digest();
        self.resolve_with_suite_digest(run_id, manifest_digest)
    }

    pub(crate) fn resolve_with_suite_digest(
        &self,
        run_id: EvalRunId,
        suite_digest: ArtifactDigest,
    ) -> Result<ResolvedNativeGraphSuite, SuiteResolutionError> {
        let manifest_digest = self.identity_digest();
        let total = self.trials.iter().try_fold(0usize, |total, trial| {
            total
                .checked_add(trial.repetitions.get())
                .ok_or(SuiteResolutionError::TrialExpansionOverflow)
        })?;
        if total > MAX_EXPANDED_TRIALS {
            return Err(SuiteResolutionError::TrialExpansionLimitExceeded {
                requested: total,
                limit: MAX_EXPANDED_TRIALS,
            });
        }
        let mut resolved = Vec::with_capacity(total);
        for (manifest_index, entry) in self.trials.iter().enumerate() {
            let trial_definition_digest = entry.trial.identity_digest();
            let specification = Rc::new(entry.clone());
            for repetition_index in 0..entry.repetitions.get() {
                let (resolved_digest, assignment_id, trial_id) = resolved_position_identity(
                    &run_id,
                    &suite_digest,
                    manifest_index,
                    repetition_index,
                    &trial_definition_digest,
                )?;
                resolved.push(ResolvedTrial {
                    manifest_index,
                    repetition_index,
                    specification: ResolvedTrialSpecification::Scheduled(specification.clone()),
                    trial_definition_digest: trial_definition_digest.clone(),
                    resolved_digest,
                    assignment_id,
                    trial_id,
                });
            }
        }
        Ok(ResolvedNativeGraphSuite {
            manifest_digest,
            suite_digest,
            trials: resolved,
        })
    }
}

/// Derives the shared expanded-position and run-scoped protocol identities.
fn resolved_position_identity(
    run_id: &EvalRunId,
    suite_digest: &ArtifactDigest,
    manifest_index: usize,
    repetition_index: usize,
    trial_definition_digest: &ArtifactDigest,
) -> Result<(ArtifactDigest, RepetitionAssignmentId, TrialId), SuiteResolutionError> {
    let resolved_digest = ArtifactDigest::from_bytes(
        format!(
            "suite={}\u{1f}trial={}\u{1f}repetition={}\u{1f}trial-definition-digest={}",
            suite_digest.as_str(),
            manifest_index,
            repetition_index,
            trial_definition_digest.as_str(),
        )
        .as_bytes(),
    );
    let assignment_id = RepetitionAssignmentId(resolved_digest.clone());
    let trial_id = TrialId::new(format!(
        "native-graph:{}:{}",
        run_id.digest().as_str(),
        assignment_id.as_str(),
    ))
    .map_err(|error| SuiteResolutionError::InvalidTrialId(error.to_string()))?;
    Ok((resolved_digest, assignment_id, trial_id))
}

/// Fully expanded immutable suite metadata with original repetition and trial identities.
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedNativeGraphSuite {
    manifest_digest: ArtifactDigest,
    suite_digest: ArtifactDigest,
    trials: Vec<ResolvedTrial>,
}

impl ResolvedNativeGraphSuite {
    /// Borrows the full resolved-suite identity used for trial assignment.
    pub fn suite_digest(&self) -> &ArtifactDigest {
        &self.suite_digest
    }

    /// Borrows the immutable manifest identity used to derive all trial identifiers.
    pub fn manifest_digest(&self) -> &ArtifactDigest {
        &self.manifest_digest
    }

    /// Borrows resolved trials in their stable manifest order.
    pub fn trials(&self) -> &[ResolvedTrial] {
        &self.trials
    }
}

#[derive(Clone, Debug, PartialEq)]
struct NoEvalRunAdmission;

#[derive(Clone, Debug, PartialEq)]
struct DirectExternalSpecification {
    imported: Rc<ImportedTask>,
    trial: TrialDefinition,
    driver_allowance: crate::model::wire::external_driver::ExternalDriverAllowance,
    admission: NoEvalRunAdmission,
}

#[derive(Clone, Debug, PartialEq)]
enum ResolvedTrialSpecification {
    Scheduled(Rc<SuiteEntrySpec>),
    DirectExternal(Rc<DirectExternalSpecification>),
}

/// One immutable, repetition-expanded trial ready for execution.
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedTrial {
    manifest_index: usize,
    repetition_index: usize,
    specification: ResolvedTrialSpecification,
    trial_definition_digest: ArtifactDigest,
    resolved_digest: ArtifactDigest,
    assignment_id: RepetitionAssignmentId,
    trial_id: TrialId,
}

impl ResolvedTrial {
    /// Resolves an external singleton without scheduler admission metadata.
    ///
    /// This validates immutable descriptor inputs, not product policy/runtime
    /// association or permission to execute. The run owner supplies the namespace.
    pub fn direct_external(
        imported: ImportedTask,
        trial: TrialDefinition,
        run_id: EvalRunId,
        driver_allowance: crate::model::wire::external_driver::ExternalDriverAllowance,
    ) -> Result<Self, SuiteResolutionError> {
        use crate::model::core::identity::{AgentVariantRef, ModelIdentity, RuntimeIdentity};
        let invalid = SuiteResolutionError::InvalidDirectExternalTrial;
        AgentVariantRef::new(trial.agent.as_str()).map_err(|_| invalid("agent identity"))?;
        ModelIdentity::new(trial.model.provider.clone(), trial.model.model.clone())
            .map_err(|_| invalid("model identity"))?;
        RuntimeIdentity::new(trial.runtime.as_str()).map_err(|_| invalid("runtime identity"))?;
        let package_task =
            EvalTaskRef::new(imported.package.id(), imported.package.identity_digest())
                .map_err(|_| invalid("task identity"))?;
        if trial.task != imported.task
            || imported.task != package_task
            || imported.report.normalized_digest != imported.package.identity_digest()
            || imported.report.source_digest != imported.package.source_digest()
            || !matches!(
                imported.report.disposition,
                crate::model::core::ImportDisposition::Native
                    | crate::model::core::ImportDisposition::LosslessNormalized
                    | crate::model::core::ImportDisposition::LossyNormalized
            )
        {
            return Err(invalid("import coherence"));
        }
        let _package_plan = imported
            .package
            .native_graph()
            .filter(|plan| {
                plan.profile() == crate::model::wire::package::NativeGraphProfile::ExternallyDriven
            })
            .ok_or(SuiteResolutionError::InvalidDirectExternalTrial(
                "external profile",
            ))?;
        let environment = ArtifactDigest::parse(imported.package.environment()).map_err(|_| {
            SuiteResolutionError::InvalidDirectExternalTrial("package component identity")
        })?;
        let verifier = ArtifactDigest::parse(imported.package.verifier()).map_err(|_| {
            SuiteResolutionError::InvalidDirectExternalTrial("package component identity")
        })?;
        if trial.environment != environment || trial.verifier != verifier {
            return Err(invalid("package component identity"));
        }
        let execution =
            crate::model::wire::budget::nonnegative_duration(trial.budget.execution_seconds)
                .map_err(|_| {
                    SuiteResolutionError::InvalidDirectExternalTrial("execution_seconds")
                })?;
        crate::model::wire::budget::nonnegative_duration(trial.budget.verifier_seconds)
            .map_err(|_| SuiteResolutionError::InvalidDirectExternalTrial("verifier_seconds"))?;
        if driver_allowance.resolve(
            execution,
            imported.package.execution_plan().agent().timeout(),
        ) != Some(execution)
        {
            return Err(invalid("authored Driver allowance"));
        }
        let trial_definition_digest = trial.identity_digest();
        let mut material = Vec::new();
        append_field(
            &mut material,
            "domain",
            b"aiperf-eval-direct-external-definition-v1",
        );
        append_field(&mut material, "admission", b"NoEvalRunAdmission");
        append_field(
            &mut material,
            "source",
            imported.report.source_digest.as_str().as_bytes(),
        );
        append_field(
            &mut material,
            "package",
            imported.package.identity_digest().as_str().as_bytes(),
        );
        append_field(
            &mut material,
            "task-id",
            imported.task.id.as_str().as_bytes(),
        );
        append_field(
            &mut material,
            "task-digest",
            imported.task.digest.as_str().as_bytes(),
        );
        append_field(
            &mut material,
            "trial",
            trial_definition_digest.as_str().as_bytes(),
        );
        if let crate::model::wire::external_driver::ExternalDriverAllowance::ResolvedAgent {
            allowance,
        } = driver_allowance
        {
            append_field(&mut material, "driver-budget-kind", b"resolved-agent");
            append_field(
                &mut material,
                "driver-allowance-nanos",
                &allowance.as_nanos().to_le_bytes(),
            );
        }
        let definition_digest = ArtifactDigest::from_bytes(&material);
        let (resolved_digest, assignment_id, trial_id) = resolved_position_identity(
            &run_id,
            &definition_digest,
            0,
            0,
            &trial_definition_digest,
        )?;
        Ok(Self {
            manifest_index: 0,
            repetition_index: 0,
            specification: ResolvedTrialSpecification::DirectExternal(Rc::new(
                DirectExternalSpecification {
                    imported: Rc::new(imported),
                    trial,
                    driver_allowance,
                    admission: NoEvalRunAdmission,
                },
            )),
            trial_definition_digest,
            resolved_digest,
            assignment_id,
            trial_id,
        })
    }

    /// Retained Driver timing interpretation; scheduled trials keep their original authored cap.
    pub fn driver_allowance(&self) -> crate::model::wire::external_driver::ExternalDriverAllowance {
        match &self.specification {
            ResolvedTrialSpecification::Scheduled(_) => {
                crate::model::wire::external_driver::ExternalDriverAllowance::AuthoredCapped
            }
            ResolvedTrialSpecification::DirectExternal(specification) => {
                specification.driver_allowance
            }
        }
    }

    /// Borrows scheduler metadata, refusing explicitly unscheduled direct trials.
    pub fn scheduled_specification(&self) -> Result<&SuiteEntrySpec, SuiteResolutionError> {
        match &self.specification {
            ResolvedTrialSpecification::Scheduled(specification) => Ok(specification),
            ResolvedTrialSpecification::DirectExternal(_) => {
                Err(SuiteResolutionError::NoEvalRunAdmission)
            }
        }
    }

    /// Returns the authored trial position within the suite manifest.
    pub const fn manifest_index(&self) -> usize {
        self.manifest_index
    }

    /// Returns the zero-based repetition within the authored trial axis.
    pub const fn repetition_index(&self) -> usize {
        self.repetition_index
    }

    /// Borrows the immutable resolved trial inputs.
    pub fn trial(&self) -> &TrialDefinition {
        match &self.specification {
            ResolvedTrialSpecification::Scheduled(specification) => specification.trial(),
            ResolvedTrialSpecification::DirectExternal(specification) => &specification.trial,
        }
    }

    /// Borrows the importer-owned task snapshot selected for this exact trial.
    pub fn imported(&self) -> &ImportedTask {
        match &self.specification {
            ResolvedTrialSpecification::Scheduled(specification) => specification.imported(),
            ResolvedTrialSpecification::DirectExternal(specification) => &specification.imported,
        }
    }

    /// Borrows the importer-owned package snapshot used for this trial.
    pub fn package(&self) -> &HarborTaskPackage {
        &self.imported().package
    }

    /// Borrows the immutable trial-definition content digest.
    pub fn trial_definition_digest(&self) -> &ArtifactDigest {
        &self.trial_definition_digest
    }

    /// Borrows the immutable identity of this expanded repetition.
    pub fn resolved_digest(&self) -> &ArtifactDigest {
        &self.resolved_digest
    }

    /// Borrows the stable expanded-position identity shared by all run trials.
    pub fn assignment_id(&self) -> &RepetitionAssignmentId {
        &self.assignment_id
    }

    /// Borrows this repetition's deterministic trial identifier.
    pub fn trial_id(&self) -> &TrialId {
        &self.trial_id
    }
}

fn select_trial_model_binding(
    task: &EvalTaskRef,
    bindings: &[ModelBindingSpec],
    trial: &TrialDefinition,
) -> Result<SelectedModelBinding, SuiteResolutionError> {
    let mut matches = bindings.iter().filter(|binding| {
        binding.endpoint_profile_id == trial.model.provider && binding.model == trial.model.model
    });
    let Some(binding) = matches.next() else {
        return Err(SuiteResolutionError::MissingTrialModelBinding);
    };
    if matches.next().is_some() {
        return Err(SuiteResolutionError::AmbiguousTrialModelBinding);
    }
    Ok(SelectedModelBinding::from_task_binding(task, binding))
}

/// Failed suite construction or pure expansion.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SuiteResolutionError {
    /// A direct external descriptor does not participate in suite admission.
    NoEvalRunAdmission,
    /// Direct immutable inputs failed semantic validation.
    InvalidDirectExternalTrial(&'static str),
    /// A manifest had no authored trial axis.
    EmptyManifest,
    /// An authored resource weight was zero.
    ZeroResourceRequest(&'static str),
    /// Repetition expansion exceeded addressable local memory.
    TrialExpansionOverflow,
    /// The resolved repetition count exceeded an authored or hard suite bound.
    TrialExpansionLimitExceeded {
        /// Number of expanded trials requested by the authored axes.
        requested: usize,
        /// Maximum expanded trials allowed for this suite.
        limit: usize,
    },
    /// The programmatic manifest contained too many authored trial axes.
    ManifestTrialLimitExceeded {
        /// Number of authored trial axes supplied by the caller.
        requested: usize,
        /// Maximum authored trial axes accepted by the suite metadata contract.
        limit: usize,
    },
    /// A strict suite manifest was larger than the parser input bound.
    DocumentTooLarge {
        /// Number of source bytes received.
        actual: usize,
        /// Largest supported strict suite manifest in bytes.
        limit: usize,
    },
    /// Strict TOML parsing rejected the authored suite document.
    InvalidToml(String),
    /// A strict suite document exceeded its task-reference limit.
    TaskLimitExceeded {
        /// Number of ordered task references requested.
        requested: usize,
        /// Maximum task references accepted.
        limit: usize,
    },
    /// An authored expansion limit was zero or exceeded the hard cap.
    InvalidExpansionLimit {
        /// Authored expansion cap.
        requested: usize,
        /// Hard expansion cap.
        limit: usize,
    },
    /// An axis was empty or exceeded its bounded cardinality.
    AxisLimitExceeded {
        /// Name of the rejected axis.
        axis: &'static str,
        /// Authored cardinality.
        requested: usize,
        /// Maximum supported cardinality.
        limit: usize,
    },
    /// An axis repeated an authored value.
    DuplicateAxisValue(&'static str),
    /// A seed schedule was empty or exceeded its bounded cardinality.
    SeedLimitExceeded {
        /// Ordered task-reference index.
        task_index: usize,
        /// Authored seed count.
        requested: usize,
        /// Maximum supported seed count.
        limit: usize,
    },
    /// A seed appeared more than once in one authored schedule.
    DuplicateSeed {
        /// Ordered task-reference index.
        task_index: usize,
    },
    /// An authored repetition count was zero.
    ZeroRepetitions {
        /// Ordered task-reference index.
        task_index: usize,
    },
    /// An authored repetition count exceeded its bounded cardinality.
    RepetitionLimitExceeded {
        /// Ordered task-reference index.
        task_index: usize,
        /// Authored repetition count.
        requested: usize,
        /// Maximum supported repetition count.
        limit: usize,
    },
    /// A task supplied too many paired-comparison factor labels.
    PairedFactorLimitExceeded {
        /// Ordered task-reference index.
        task_index: usize,
        /// Authored factor count.
        requested: usize,
        /// Maximum supported factor count.
        limit: usize,
    },
    /// A bounded manifest text field was empty or too long.
    InvalidBoundedText(&'static str),
    /// An authored task resource request was not finite and positive.
    InvalidTaskResources {
        /// Ordered task-reference index.
        task_index: usize,
    },
    /// A suite source could not be converted into a validated importer reference.
    InvalidSource(String),
    /// The importer could not acquire or normalize an authored suite task.
    TaskImport {
        /// Ordered task-reference index.
        task_index: usize,
        /// Source acquisition or normalization diagnostic.
        message: String,
    },
    /// An authored task reference was malformed.
    InvalidTaskReference(String),
    /// An imported snapshot did not match the exact authored task reference.
    TaskReferenceMismatch {
        /// Ordered task-reference index.
        task_index: usize,
        /// Immutable task reference authored in the suite.
        expected: EvalTaskRef,
        /// Immutable task reference derived from the importer-owned snapshot.
        actual: EvalTaskRef,
    },
    /// One authored model axis did not select a binding declared by its task snapshot.
    MissingModelAxisBinding {
        /// Ordered task-reference index.
        task_index: usize,
        /// Logical model binding identifier.
        binding: String,
    },
    /// Authored suites do not yet carry external lifecycle provenance.
    ExternalAuthoredSuiteUnsupported,
    /// One binding name would select conflicting package-scoped model runtimes.
    CrossTaskModelBindingAlias {
        /// Ambiguous textual model-binding identifier.
        binding: String,
    },
    /// A resource map referenced no binding declared by the resolved suite tasks.
    MissingResourceBinding {
        /// Authored resource map containing the missing binding.
        field: &'static str,
        /// Logical model binding identifier.
        binding: String,
    },
    /// A programmatic resource request named a capacity from another task snapshot.
    ForeignResourceCapacityKey {
        /// Immutable capacity key not declared by the imported task.
        key: ArtifactDigest,
    },
    /// An axis value failed its typed identity validation.
    InvalidAxis {
        /// Authored axis containing the value.
        axis: &'static str,
        /// Typed identity validation diagnostic.
        message: String,
    },
    /// The strict suite defaults carried an invalid execution or verifier budget.
    InvalidTrialBudget(String),
    /// The strict suite defaults carried an invalid runtime identity.
    InvalidRuntime(String),
    /// The strict suite limits could not construct finite authored resource capacities.
    InvalidLimits(String),
    /// An internally derived deterministic trial identifier was rejected.
    InvalidTrialId(String),
    /// An imported task did not select the strict NativeGraph profile.
    NotNativeGraphTask,
    /// A trial's task identity was not derived from the imported package snapshot.
    TrialTaskMismatch,
    /// A programmatic trial selected no binding in its imported package snapshot.
    MissingTrialModelBinding,
    /// An externally driven trial attempted to select a model binding.
    ExternalTrialModelBinding,
    /// An externally driven manifest requested more than its one admitted repetition.
    ExternalTrialRepetitionCount {
        /// Authored repetition count.
        requested: usize,
    },
    /// An externally driven manifest contained more than one authored trial axis.
    ExternalManifestTrialAxes {
        /// Authored externally driven axis count.
        requested: usize,
    },
    /// One manifest mixed native and externally driven profiles.
    MixedNativeGraphProfiles,
    /// A programmatic trial selected more than one binding in its imported package snapshot.
    AmbiguousTrialModelBinding,
}

impl fmt::Display for SuiteResolutionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoEvalRunAdmission => {
                formatter.write_str("direct external trial has no suite admission")
            }
            Self::InvalidDirectExternalTrial(field) => {
                write!(formatter, "invalid direct external trial: {field}")
            }
            Self::EmptyManifest => formatter.write_str("native graph suite must contain a trial"),
            Self::ZeroResourceRequest(field) => {
                write!(
                    formatter,
                    "native graph resource request {field} must be positive"
                )
            }
            Self::TrialExpansionOverflow => {
                formatter.write_str("native graph suite trial expansion overflowed")
            }
            Self::TrialExpansionLimitExceeded { requested, limit } => write!(
                formatter,
                "native graph suite expands to {requested} trials, above limit {limit}"
            ),
            Self::ManifestTrialLimitExceeded { requested, limit } => write!(
                formatter,
                "native graph suite contains {requested} authored trial axes, above limit {limit}"
            ),
            Self::DocumentTooLarge { actual, limit } => write!(
                formatter,
                "native graph suite document is {actual} bytes, above limit {limit}"
            ),
            Self::InvalidToml(error) => {
                write!(formatter, "invalid native graph suite TOML: {error}")
            }
            Self::TaskLimitExceeded { requested, limit } => write!(
                formatter,
                "native graph suite contains {requested} tasks, above limit {limit}"
            ),
            Self::InvalidExpansionLimit { requested, limit } => write!(
                formatter,
                "native graph suite expansion limit {requested} must be between 1 and {limit}"
            ),
            Self::AxisLimitExceeded {
                axis,
                requested,
                limit,
            } => write!(
                formatter,
                "native graph suite axis {axis} contains {requested} values, outside 1..={limit}"
            ),
            Self::DuplicateAxisValue(axis) => {
                write!(formatter, "native graph suite axis {axis} repeats a value")
            }
            Self::SeedLimitExceeded {
                task_index,
                requested,
                limit,
            } => write!(
                formatter,
                "native graph suite task {task_index} has {requested} seeds, outside 1..={limit}"
            ),
            Self::DuplicateSeed { task_index } => write!(
                formatter,
                "native graph suite task {task_index} repeats a seed"
            ),
            Self::ZeroRepetitions { task_index } => write!(
                formatter,
                "native graph suite task {task_index} repetitions must be positive"
            ),
            Self::RepetitionLimitExceeded {
                task_index,
                requested,
                limit,
            } => write!(
                formatter,
                "native graph suite task {task_index} has {requested} repetitions, above limit {limit}"
            ),
            Self::PairedFactorLimitExceeded {
                task_index,
                requested,
                limit,
            } => write!(
                formatter,
                "native graph suite task {task_index} has {requested} paired factors, above limit {limit}"
            ),
            Self::InvalidBoundedText(field) => write!(
                formatter,
                "native graph suite field {field} must be nonempty and at most {MAX_FACTOR_TEXT_BYTES} bytes"
            ),
            Self::InvalidTaskResources { task_index } => write!(
                formatter,
                "native graph suite task {task_index} resource weights must be positive"
            ),
            Self::InvalidSource(error) => {
                write!(formatter, "invalid native graph suite source: {error}")
            }
            Self::TaskImport {
                task_index,
                message,
            } => write!(
                formatter,
                "native graph suite task {task_index} could not be imported: {message}"
            ),
            Self::InvalidTaskReference(error) => {
                write!(
                    formatter,
                    "invalid native graph suite task reference: {error}"
                )
            }
            Self::TaskReferenceMismatch {
                task_index,
                expected,
                actual,
            } => write!(
                formatter,
                "native graph suite task {task_index} resolved to {}@{}, expected {}@{}",
                actual.id.as_str(),
                actual.digest.as_str(),
                expected.id.as_str(),
                expected.digest.as_str(),
            ),
            Self::MissingModelAxisBinding {
                task_index,
                binding,
            } => write!(
                formatter,
                "native graph suite task {task_index} does not declare model binding {binding:?}"
            ),
            Self::ExternalAuthoredSuiteUnsupported => formatter
                .write_str("externally driven NativeGraph --suite execution is not supported"),
            Self::CrossTaskModelBindingAlias { binding } => write!(
                formatter,
                "native graph suite model binding {binding:?} names conflicting task-scoped runtimes"
            ),
            Self::MissingResourceBinding { field, binding } => write!(
                formatter,
                "native graph suite {field} does not resolve model binding {binding:?}"
            ),
            Self::ForeignResourceCapacityKey { key } => write!(
                formatter,
                "native graph suite resource request references foreign model capacity key {}",
                key.as_str()
            ),
            Self::InvalidAxis { axis, message } => {
                write!(
                    formatter,
                    "invalid native graph suite {axis} value: {message}"
                )
            }
            Self::InvalidTrialBudget(error) => {
                write!(
                    formatter,
                    "invalid native graph suite trial budget: {error}"
                )
            }
            Self::InvalidRuntime(error) => {
                write!(formatter, "invalid native graph suite runtime: {error}")
            }
            Self::InvalidLimits(error) => {
                write!(formatter, "invalid native graph suite limits: {error}")
            }
            Self::InvalidTrialId(error) => {
                write!(formatter, "invalid derived native graph trial id: {error}")
            }
            Self::NotNativeGraphTask => {
                formatter.write_str("native graph suite task did not select a native graph package")
            }
            Self::TrialTaskMismatch => formatter.write_str(
                "native graph suite trial task identity does not match imported package snapshot",
            ),
            Self::MissingTrialModelBinding => formatter.write_str(
                "native graph suite trial model does not select an imported package binding",
            ),
            Self::ExternalTrialModelBinding => {
                formatter.write_str("externally driven trial must not select a model binding")
            }
            Self::ExternalTrialRepetitionCount { requested } => write!(
                formatter,
                "externally driven suite trial has {requested} repetitions; exactly one is required"
            ),
            Self::ExternalManifestTrialAxes { requested } => write!(
                formatter,
                "externally driven suite has {requested} trial axes; exactly one is required"
            ),
            Self::MixedNativeGraphProfiles => formatter
                .write_str("native graph suite must not mix native and externally driven profiles"),
            Self::AmbiguousTrialModelBinding => formatter.write_str(
                "native graph suite trial model selects multiple imported package bindings",
            ),
        }
    }
}

impl std::error::Error for SuiteResolutionError {}

fn append_resource_request(material: &mut Vec<u8>, request: &ResourceLeaseRequest) {
    append_field(
        material,
        "resource-cpu-units",
        request.cpu_units.to_string().as_bytes(),
    );
    append_field(
        material,
        "resource-memory-bytes",
        request.memory_bytes.to_string().as_bytes(),
    );
    append_field(
        material,
        "resource-model-count",
        request.model_binding_units.len().to_string().as_bytes(),
    );
    for (binding, units) in &request.model_binding_units {
        append_field(
            material,
            "resource-model-capacity-key",
            binding.digest().as_str().as_bytes(),
        );
        append_field(
            material,
            "resource-model-units",
            units.to_string().as_bytes(),
        );
    }
}

fn append_paired_factors(material: &mut Vec<u8>, paired_factors: &BTreeMap<String, String>) {
    append_field(
        material,
        "paired-factor-count",
        paired_factors.len().to_string().as_bytes(),
    );
    for (key, value) in paired_factors {
        append_field(material, "paired-factor-key", key.as_bytes());
        append_field(material, "paired-factor-value", value.as_bytes());
    }
}

pub(crate) fn append_field(material: &mut Vec<u8>, name: &str, value: &[u8]) {
    material.extend_from_slice(name.len().to_string().as_bytes());
    material.push(b':');
    material.extend_from_slice(name.as_bytes());
    material.push(b'=');
    material.extend_from_slice(value.len().to_string().as_bytes());
    material.push(b':');
    material.extend_from_slice(value);
    material.push(0x1f);
}

#[cfg(test)]
mod direct_tests {
    use super::*;
    #[test]
    fn direct_external_descriptor_preserves_zero_identity_and_refuses_scheduler_metadata() {
        use crate::execution::contracts::external_driver::test_support;
        let (imported, scheduled) =
            test_support::terminal_fixture(test_support::TERMINAL_TASK, b"terminal-protocol");
        let mut trial = scheduled.trial().clone();
        trial.environment = ArtifactDigest::parse(imported.package.environment()).unwrap();
        trial.verifier = ArtifactDigest::parse(imported.package.verifier()).unwrap();
        for (execution, verifier) in [
            (30.0, 30.0),
            (0.0, 30.0),
            (30.0, 0.0),
            (0.0, 0.0),
            (0.999e-9, 30.0),
        ] {
            trial.budget.execution_seconds = execution;
            trial.budget.verifier_seconds = verifier;
            let namespace = EvalRunId::new(ArtifactDigest::from_bytes(b"direct-a"));
            let direct = ResolvedTrial::direct_external(
                imported.clone(),
                trial.clone(),
                namespace.clone(),
                crate::model::wire::external_driver::ExternalDriverAllowance::AuthoredCapped,
            )
            .unwrap();
            let repeated = ResolvedTrial::direct_external(
                imported.clone(),
                trial.clone(),
                namespace,
                crate::model::wire::external_driver::ExternalDriverAllowance::AuthoredCapped,
            )
            .unwrap();
            let foreign = ResolvedTrial::direct_external(
                imported.clone(),
                trial.clone(),
                EvalRunId::new(ArtifactDigest::from_bytes(b"direct-b")),
                crate::model::wire::external_driver::ExternalDriverAllowance::AuthoredCapped,
            )
            .unwrap();
            assert_eq!(direct, repeated);
            assert_eq!(direct.trial(), &trial);
            assert_eq!(direct.imported(), &imported);
            assert_eq!((direct.manifest_index(), direct.repetition_index()), (0, 0));
            assert_eq!(
                direct.scheduled_specification().unwrap_err(),
                SuiteResolutionError::NoEvalRunAdmission
            );
            assert_eq!(direct.resolved_digest(), foreign.resolved_digest());
            assert_ne!(direct.trial_id(), foreign.trial_id());
            let matching_manifest = NativeGraphSuiteManifest::new(vec![
                SuiteEntrySpec::from_imported(
                    imported.clone(),
                    trial.clone(),
                    NonZeroUsize::new(1).unwrap(),
                    ResourceLeaseRequest::new(1, 64, BTreeMap::new()).unwrap(),
                )
                .unwrap(),
            ])
            .unwrap();
            let matching_scheduled = matching_manifest
                .resolve(EvalRunId::new(ArtifactDigest::from_bytes(b"direct-a")))
                .unwrap()
                .trials()[0]
                .clone();
            assert_eq!(direct.trial(), matching_scheduled.trial());
            assert_eq!(
                direct.trial_definition_digest(),
                matching_scheduled.trial_definition_digest()
            );
            assert_ne!(
                direct.resolved_digest(),
                matching_scheduled.resolved_digest()
            );
        }
        let specification = scheduled.scheduled_specification().unwrap();
        assert_eq!(specification.resources().cpu_units(), 1);
        assert_eq!(
            specification.resource_handle().as_ref(),
            specification.resources()
        );
        assert!(specification.selected_model_binding().is_none());
        assert!(specification.paired_factors().is_empty());
        let mut lossy = imported;
        lossy.report.disposition = crate::model::core::ImportDisposition::LossyNormalized;
        assert!(
            ResolvedTrial::direct_external(
                lossy,
                trial,
                EvalRunId::new(ArtifactDigest::from_bytes(b"lossy")),
                crate::model::wire::external_driver::ExternalDriverAllowance::AuthoredCapped
            )
            .is_ok()
        );
    }
    #[test]
    fn direct_external_descriptor_rejects_incoherent_or_invalid_inputs() {
        use crate::execution::contracts::external_driver::test_support;
        let (imported, scheduled) =
            test_support::terminal_fixture(test_support::TERMINAL_TASK, b"terminal-protocol");
        let mut trial = scheduled.trial().clone();
        trial.environment = ArtifactDigest::parse(imported.package.environment()).unwrap();
        trial.verifier = ArtifactDigest::parse(imported.package.verifier()).unwrap();
        for case in 0..17 {
            let mut imported = imported.clone();
            let mut trial = trial.clone();
            match case {
                0 => trial.agent = serde_json::from_str("\" \"").unwrap(),
                1 => trial.runtime = serde_json::from_str("\" \"").unwrap(),
                2 => trial.model.provider.clear(),
                3 => trial.task.digest = ArtifactDigest::from_bytes(b"foreign task"),
                4 => {
                    imported.report.normalized_digest =
                        ArtifactDigest::from_bytes(b"foreign normalized")
                }
                5 => imported.report.source_digest = ArtifactDigest::from_bytes(b"foreign source"),
                6 => trial.environment = ArtifactDigest::from_bytes(b"foreign environment"),
                7 => trial.verifier = ArtifactDigest::from_bytes(b"foreign verifier"),
                8 => trial.budget.execution_seconds = -0.0,
                9 => trial.budget.execution_seconds = -1.0,
                10 => trial.budget.execution_seconds = f64::NAN,
                11 => trial.budget.verifier_seconds = f64::INFINITY,
                12 => trial.budget.execution_seconds = f64::MAX,
                13 => trial.budget.execution_seconds = 1e-20,
                14 => trial.budget.execution_seconds = 91.0,
                15 => {
                    imported.report.disposition = crate::model::core::ImportDisposition::Unsupported
                }
                16 => trial.budget.execution_seconds = 0.499e-9,
                _ => panic!("unexpected test case"),
            }
            assert!(
                ResolvedTrial::direct_external(
                    imported,
                    trial,
                    EvalRunId::new(ArtifactDigest::from_bytes(b"refused")),
                    crate::model::wire::external_driver::ExternalDriverAllowance::AuthoredCapped
                )
                .is_err(),
                "case {case}"
            );
        }
    }
}
