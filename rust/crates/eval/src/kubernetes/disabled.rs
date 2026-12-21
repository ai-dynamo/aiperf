// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Kubernetes task source for a build without the `kubernetes` feature.
//!
//! The composition root keeps its provider-selection code in every build, so
//! the source's entry points exist here too. They construct nothing: each
//! refuses with [`KubernetesTaskError::FeatureDisabled`], and the source type is
//! uninhabited, so no mechanism, custody or empty observation can exist.

use std::rc::Rc;

use crate::execution::task_runtime::{TaskMechanism, TaskMechanismSource};
use crate::model::wire::image::HelperImageIdentity;
use crate::model::wire::task::runtime::TaskRuntimeError;
use aiperf_core::clock::Clock;

use crate::kubernetes::{KubernetesPreparedImage, KubernetesTaskError};

/// Kubernetes task source in a build that omits the Kubernetes client.
///
/// No value of this type can be constructed: every constructor (for example
/// [`Self::from_client_factory`]) refuses, naming the missing `kubernetes`
/// feature.
#[derive(Debug)]
pub enum KubernetesTaskMechanismSource {}

impl KubernetesTaskMechanismSource {
    /// Refuse provider selection: this build has no Kubernetes client.
    ///
    /// `config` is the composition root's resolved cluster configuration; it is
    /// accepted by any type only because this build cannot name the client's
    /// configuration type, and it is dropped without use.
    #[cfg(any(test, feature = "test-util"))]
    pub fn from_config<Config>(
        _config: Config,
        _context: String,
        _namespace: String,
        _helper: HelperImageIdentity,
        _images: Vec<KubernetesPreparedImage>,
        _dind: Option<KubernetesPreparedImage>,
    ) -> Result<Self, KubernetesTaskError> {
        Err(KubernetesTaskError::FeatureDisabled)
    }

    /// Refuse deferred provider selection without the Kubernetes feature.
    pub fn from_client_factory<Factory>(
        _endpoint: String,
        _build: Factory,
        _context: String,
        _namespace: String,
        _helper: HelperImageIdentity,
        _images: Vec<KubernetesPreparedImage>,
        _dind: Option<KubernetesPreparedImage>,
    ) -> Result<Self, KubernetesTaskError> {
        Err(KubernetesTaskError::FeatureDisabled)
    }

    /// Select namespace-local kubelet pull credentials; unreachable without a source.
    pub fn with_image_pull_secrets(self, _names: Vec<String>) -> Result<Self, KubernetesTaskError> {
        match self {}
    }
}

impl TaskMechanismSource for KubernetesTaskMechanismSource {
    fn build(
        &self,
        _worker_id: &str,
        _clock: &Rc<dyn Clock>,
    ) -> Result<Rc<dyn TaskMechanism>, TaskRuntimeError> {
        match *self {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::model::wire::image::{ImagePlatform, REGISTRY_IMAGE_SCHEMA, RegistryImageIdentity};

    fn helper() -> HelperImageIdentity {
        HelperImageIdentity {
            image: RegistryImageIdentity {
                schema: REGISTRY_IMAGE_SCHEMA.into(),
                repository: "registry.example/helper".into(),
                manifest_digest: format!("sha256:{}", "b".repeat(64)),
                config_digest: format!("sha256:{}", "c".repeat(64)),
                platform: ImagePlatform {
                    os: "linux".into(),
                    architecture: "amd64".into(),
                    variant: None,
                },
            },
            binary_sha256: "d".repeat(64),
        }
    }

    #[test]
    fn selection_refuses_and_names_the_feature() {
        let error = KubernetesTaskMechanismSource::from_config(
            (),
            "context".into(),
            "namespace".into(),
            helper(),
            Vec::new(),
            None,
        )
        .unwrap_err();
        assert!(matches!(error, KubernetesTaskError::FeatureDisabled));
        assert!(error.to_string().contains("`kubernetes` feature"));
    }

    #[test]
    fn accelerator_validation_refuses_and_names_the_feature() {
        let error =
            crate::kubernetes::validate_accelerators(&Default::default(), false).unwrap_err();
        assert!(matches!(error, KubernetesTaskError::FeatureDisabled));
        assert!(error.to_string().contains("`kubernetes` feature"));
    }
}
