// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Effect-free image, workdir and original capture-declaration selection.

use crate::model::wire::import::HarborImportError;
use crate::model::wire::plan::{ArtifactSpec, ImageSource};
use crate::source::import::HarborTaskPackage;
use aiperf_core::digest::artifact_digest::ArtifactDigest;

/// Retains original ordered declarations, including Harbor's conventional logs capture.
/// Service omission remains distinct from an explicitly authored main service.
pub fn effective_declared_artifacts(authored: &[ArtifactSpec]) -> Vec<ArtifactSpec> {
    let mut declared_artifacts = authored.to_vec();
    if !declared_artifacts.iter().any(|artifact| {
        artifact.service() == "main" && artifact.source().trim_end_matches('/') == "/logs/artifacts"
    }) {
        declared_artifacts.insert(
            0,
            ArtifactSpec::collected("/logs/artifacts".into(), None, Vec::new()),
        );
    }
    declared_artifacts
}

/// Selected package image input; no materialized path or observed image ID is implied.
#[derive(Clone, Copy, Debug)]
pub enum SelectedPackageImage<'a> {
    /// Unchanged authored image source.
    Authored(&'a ImageSource),
    /// Force-build selected the package's retained root Dockerfile.
    RetainedDockerfile,
}

impl<'a> SelectedPackageImage<'a> {
    /// Authored prebuilt selector only when retained-context build was not selected.
    pub fn reference(self) -> Option<&'a str> {
        match self {
            Self::Authored(source) => source.reference(),
            Self::RetainedDockerfile => None,
        }
    }
    /// Package-relative build path; joining it belongs to later materialization.
    pub fn context_path(self) -> Option<&'a str> {
        match self {
            Self::Authored(source) => source.context_path(),
            Self::RetainedDockerfile => Some("environment"),
        }
    }
}

/// Selects package input independently of a later operator image override.
pub fn select_package_image(
    authored: &ImageSource,
    force_build: bool,
    has_environment_dockerfile: bool,
) -> SelectedPackageImage<'_> {
    if force_build && has_environment_dockerfile {
        SelectedPackageImage::RetainedDockerfile
    } else {
        SelectedPackageImage::Authored(authored)
    }
}

/// Computes the actual selected immutable package source before materialization.
pub fn selected_agent_image_source(
    package: &HarborTaskPackage,
    force_build: bool,
) -> Result<ImageSource, HarborImportError> {
    match select_package_image(
        package.execution_plan().environment().image_source(),
        force_build,
        package.has_environment_dockerfile(),
    ) {
        SelectedPackageImage::Authored(source) => Ok(source.clone()),
        SelectedPackageImage::RetainedDockerfile => Ok(ImageSource::task_dockerfile(
            package.environment_context_digest()?,
        )),
    }
}

/// Private directory value and provenance; image default remains unresolved.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SelectedWorkdir<'a> {
    /// Explicit operator override, even when equal to authored text.
    Operator(&'a str),
    /// Immutable package-authored value.
    Authored(&'a str),
    /// Exact image default must be observed later.
    ImageDefault,
}

impl<'a> SelectedWorkdir<'a> {
    /// Retained directory, absent until image-default observation.
    pub fn value(self) -> Option<&'a str> {
        match self {
            Self::Operator(value) | Self::Authored(value) => Some(value),
            Self::ImageDefault => None,
        }
    }
    /// Whether no operator or package directory has been selected.
    pub fn is_image_default(self) -> bool {
        matches!(self, Self::ImageDefault)
    }
}

/// Preserves operator, authored, then unresolved image-default precedence.
pub fn select_workdir<'a>(
    workdir_override: Option<&'a str>,
    authored_workdir: Option<&'a str>,
) -> SelectedWorkdir<'a> {
    let image_workdir_pending = workdir_override.is_none() && authored_workdir.is_none();
    let workdir = workdir_override.or(authored_workdir).unwrap_or("");
    if image_workdir_pending {
        SelectedWorkdir::ImageDefault
    } else if workdir_override.is_some() {
        SelectedWorkdir::Operator(workdir)
    } else {
        SelectedWorkdir::Authored(workdir)
    }
}

/// Explicit program image key; singleton artifacts record no ordinal.
pub fn prepared_image_step_ordinal(
    task: &crate::execution::task::harbor::BoundHarborTask,
) -> Option<usize> {
    task.imported()
        .filter(|imported| imported.package.execution_plan().steps().len() > 1)
        .map(|_| task.original_step().ordinal())
}

/// Complete dense original binding groups, before image preparation or attachment effects.
pub fn has_complete_image_binding_order(
    tasks: &[&crate::execution::task::harbor::BoundHarborTask],
) -> bool {
    if tasks.iter().any(|task| !has_original_verifier_source(task)) {
        return false;
    }
    let mut start = 0;
    while let Some(first) = tasks.get(start) {
        let count = first.imported().map_or(1, |imported| {
            imported.package.execution_plan().steps().len()
        });
        let Some(group) = tasks.get(start..start.saturating_add(count)) else {
            return false;
        };
        if count == 0
            || first.original_step().ordinal() != 0
            || group
                .windows(2)
                .any(|pair| !pair[0].original_step().is_followed_by(pair[1]))
        {
            return false;
        }
        start += count;
    }
    true
}

/// Checks the actual selected image source against the retained immutable ordinal.
/// A resolved image-default directory is allowed; an authored directory is exact.
pub fn has_original_verifier_source(
    task: &crate::execution::task::harbor::BoundHarborTask,
) -> bool {
    let Some(imported) = task.imported() else {
        return true;
    };
    let Some(step) = imported
        .package
        .execution_plan()
        .steps()
        .get(task.original_step().ordinal())
    else {
        return false;
    };
    let Ok(expected) = selected_verifier_metadata(&imported.package, step.verifier()) else {
        return false;
    };
    match (expected, &task.verifier) {
        (None, None) => true,
        (Some(expected), Some(binding)) => {
            expected.source == binding.source
                && expected.source_digest == binding.source_digest
                && expected
                    .workdir
                    .as_ref()
                    .is_none_or(|workdir| binding.workdir.as_ref() == Some(workdir))
        }
        _ => false,
    }
}

/// Whether one package-wide first-step image pair can describe every original
/// image source. Context digests alone do not distinguish image-only selectors.
/// Build paths may differ when complete captured contexts are byte-equivalent.
pub fn has_equivalent_program_verifier_sources(
    task: &crate::execution::task::harbor::BoundHarborTask,
) -> bool {
    let Some(imported) = task.imported() else {
        return true;
    };
    let steps = imported.package.execution_plan().steps();
    let Some(first) = steps.first() else {
        return false;
    };
    steps.iter().all(|step| {
        let first = first.verifier();
        let next = step.verifier();
        if first.mode() != next.mode() {
            return false;
        }
        if first.mode() == crate::model::wire::verifier::VerifierMode::Shared {
            return true;
        }
        let first = first.environment().image_source();
        let next = next.environment().image_source();
        first.kind() == next.kind()
            && first.digest() == next.digest()
            && first.bundles_tests() == next.bundles_tests()
    })
}

/// Pure Separate verifier image matching inputs, without source materialization.
#[derive(Clone, PartialEq, Eq)]
pub struct SeparateVerifierMetadata {
    /// Original image selector/build source, distinct from captured context bytes.
    pub source: ImageSource,
    /// Exact independent verifier context identity.
    pub source_digest: ArtifactDigest,
    /// Authored directory, absent until qualified image observation.
    pub workdir: Option<String>,
}

impl SeparateVerifierMetadata {
    /// Copies the original source and directory from an already bound verifier.
    pub fn from_bound(binding: &crate::execution::task::harbor::BoundVerifierEnvironment) -> Self {
        Self {
            source: binding.source.clone(),
            source_digest: binding.source_digest.clone(),
            workdir: binding.workdir.clone(),
        }
    }
}

/// Selects the independent definition or original root fallback before image effects.
pub fn separate_verifier_metadata(
    package: &HarborTaskPackage,
) -> Result<Option<SeparateVerifierMetadata>, HarborImportError> {
    selected_verifier_metadata(package, package.execution_plan().verifier())
}

/// Selects definition identity and workdir for one original verifier before image effects.
pub fn selected_verifier_metadata(
    package: &HarborTaskPackage,
    verifier: &crate::model::wire::plan::VerifierPlan,
) -> Result<Option<SeparateVerifierMetadata>, HarborImportError> {
    if verifier.mode() != crate::model::wire::verifier::VerifierMode::Separate {
        return Ok(None);
    }
    let definition = verifier.definition().cloned();
    let source_digest = match &definition {
        Some(definition) => definition.source_digest().clone(),
        None => package.environment_context_digest()?,
    };
    Ok(Some(SeparateVerifierMetadata {
        source: verifier.environment().image_source().clone(),
        source_digest,
        workdir: crate::execution::task::selection::select_workdir(
            None,
            verifier.environment().workdir(),
        )
        .value()
        .map(str::to_owned),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn workdir_selection_retains_operator_provenance_and_unresolved_default() {
        for (operator, authored, value, is_default) in [
            (None, None, None, true),
            (None, Some("/authored"), Some("/authored"), false),
            (Some("/private"), Some("/authored"), Some("/private"), false),
            (Some("/same"), Some("/same"), Some("/same"), false),
            (Some(""), Some("/authored"), Some(""), false),
        ] {
            let selected = select_workdir(operator, authored);
            assert_eq!(selected.value(), value);
            assert_eq!(selected.is_image_default(), is_default);
            assert_eq!(
                matches!(selected, SelectedWorkdir::Operator(_)),
                operator.is_some()
            );
            let verifier = select_workdir(None, authored);
            assert_eq!(verifier.value(), authored);
            assert!(!matches!(verifier, SelectedWorkdir::Operator(_)));
        }
    }

    #[test]
    fn effective_capture_declarations_preserve_order_service_presence_and_logs_injection() {
        use crate::model::wire::plan::ComposeServiceName;
        let answer = ArtifactSpec::collected(
            "/work/answer".into(),
            Some("answer".into()),
            vec!["*.tmp".into()],
        );
        let effective = effective_declared_artifacts(std::slice::from_ref(&answer));
        assert_eq!(
            effective[0],
            ArtifactSpec::collected("/logs/artifacts".into(), None, Vec::new())
        );
        assert_eq!(effective[1], answer);
        let logs = ArtifactSpec::collected("/logs/artifacts///".into(), None, Vec::new());
        let authored = vec![answer.clone(), logs.clone()];
        assert_eq!(effective_declared_artifacts(&authored), authored);
        let explicit = ArtifactSpec::collected_for_service(
            "/logs/artifacts".into(),
            None,
            Vec::new(),
            ComposeServiceName::main(),
        );
        assert_ne!(explicit.service_presence(), logs.service_presence());
        assert_eq!(
            effective_declared_artifacts(std::slice::from_ref(&explicit)),
            vec![explicit]
        );
        let sidecar = ArtifactSpec::collected_for_service(
            "/logs/artifacts".into(),
            None,
            Vec::new(),
            ComposeServiceName::parse("sidecar").unwrap(),
        );
        let effective = effective_declared_artifacts(std::slice::from_ref(&sidecar));
        assert_eq!(effective.len(), 2);
        assert_eq!(effective[1], sidecar);
        assert_eq!(effective_declared_artifacts(&[]).len(), 1);
    }
}
