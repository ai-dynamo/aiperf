// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Resolve an unauthored command directory from the exact prepared image.

use crate::execution::contracts::execution::DockerRuntime;
use crate::model::wire::execution_error::EvalExecutionError;
use crate::model::wire::image::verify_registry_metadata;
use serde::Deserialize;

use super::{IMAGE_INSPECTION_TIMEOUT, TaskImage, build_task_image, task_image_tag};
use crate::execution::task::harbor::BoundHarborTask;

/// Bind an image default before eligibility or planning. Authored workdirs do
/// not inspect images. Registry metadata never requires a Docker runtime.
pub fn resolve(
    task: &mut BoundHarborTask,
    runtime: Option<&dyn DockerRuntime>,
) -> Result<(), EvalExecutionError> {
    if !task.image_workdir_pending {
        return resolve_verifier(task, runtime);
    }
    tracing::debug!(
        task = task.manifest.name.as_str(),
        "resolving the task image workdir"
    );
    let (workdir, built_image) = match &task.image {
        TaskImage::Registry(image) => {
            verify_registry_metadata(
                &image.identity,
                image.manifest_json.as_bytes(),
                image.config_json.as_bytes(),
            )
            .map_err(|_| invalid("registry image configuration identity"))?;
            (registry_workdir(&image.config_json)?, None)
        }
        TaskImage::Prepared(image) => {
            let runtime =
                runtime.ok_or_else(|| invalid("prepared image inspection unavailable"))?;
            image.verify(runtime)?;
            (
                runtime.image_workdir_bounded(&image.image_id, IMAGE_INSPECTION_TIMEOUT)?,
                None,
            )
        }
        TaskImage::Build => {
            let runtime = runtime.ok_or_else(|| invalid("task image inspection unavailable"))?;
            let image = build_task_image(runtime, task, &task_image_tag(task))?;
            let workdir = runtime.image_workdir_bounded(&image, IMAGE_INSPECTION_TIMEOUT)?;
            (workdir, Some(image))
        }
    };
    let workdir = validate(workdir)?;
    tracing::debug!(
        task = task.manifest.name.as_str(),
        workdir = %workdir,
        "task image workdir resolved"
    );
    task.manifest.workdir = workdir;
    if let Some(image) = built_image {
        task.set_image_override(Some(image));
    }
    task.image_workdir_pending = false;
    resolve_verifier(task, runtime)
}

fn resolve_verifier(
    task: &mut BoundHarborTask,
    runtime: Option<&dyn DockerRuntime>,
) -> Result<(), EvalExecutionError> {
    let Some(verifier) = task.verifier.as_ref() else {
        return Ok(());
    };
    if let Some(image) = &verifier.image {
        if verifier.registry_image.is_some() || image.source_digest != verifier.source_digest {
            return Err(invalid("verifier image class or source identity differs"));
        }
        let runtime =
            runtime.ok_or_else(|| invalid("prepared verifier image inspection unavailable"))?;
        let current = super::prepare_verifier_image(runtime, task, "")?
            .ok_or_else(|| invalid("prepared verifier image disappeared"))?;
        if validate(image.workdir.clone())? != image.workdir
            || verifier
                .workdir
                .as_ref()
                .is_some_and(|workdir| workdir != &image.workdir)
        {
            return Err(invalid("prepared verifier workdir differs"));
        }
        let workdir = image.workdir.clone();
        let verifier = task
            .verifier
            .as_mut()
            .ok_or_else(|| invalid("verifier binding disappeared"))?;
        verifier.workdir = Some(workdir);
        verifier.image = Some(current);
        return Ok(());
    }
    if let Some(verifier) = task.verifier.as_mut()
        && let Some(image) = verifier.registry_image.as_ref()
    {
        verify_registry_metadata(
            &image.identity,
            image.manifest_json.as_bytes(),
            image.config_json.as_bytes(),
        )
        .map_err(|_| invalid("registry verifier image configuration identity"))?;
        if verifier.workdir.is_none() {
            verifier.workdir = Some(validate(registry_workdir(&image.config_json)?)?);
        }
        return Ok(());
    }
    let runtime =
        runtime.ok_or_else(|| invalid("separate verifier image preparation unavailable"))?;
    let agent_image = match &task.image {
        TaskImage::Prepared(_) => {
            return Err(invalid(
                "separate verifier requires its complete prepared ledger binding",
            ));
        }
        TaskImage::Build => build_task_image(runtime, task, &task_image_tag(task))?,
        TaskImage::Registry(_) => {
            return Err(invalid(
                "separate verifier requires explicit prepared registry binding",
            ));
        }
    };
    let image = super::prepare_verifier_image(runtime, task, &agent_image)?;
    if let (Some(verifier), Some(image)) = (task.verifier.as_mut(), image) {
        verifier.workdir = Some(image.workdir.clone());
        verifier.image = Some(image);
    }
    task.set_image_override(Some(agent_image));
    Ok(())
}

/// Inspect an already-built immutable image for preparation probes without rebuilding it.
pub fn inspect(runtime: &dyn DockerRuntime, image_id: &str) -> Result<String, EvalExecutionError> {
    validate(runtime.image_workdir_bounded(image_id, IMAGE_INSPECTION_TIMEOUT)?)
}

/// Resolve a workdir left pending past planning: an authored or operator
/// workdir returns untouched, and an unauthored one is observed from the
/// exact provisioned image — its configured WORKDIR, `/` when the image sets
/// none. This is Harbor's container-start rule (Harbor observes `pwd` in the
/// started environment, falling back to `/`) through
/// the honest equivalent available once the image exists: the immutable
/// image's own configuration. Unlike [`resolve`], nothing is bound into the
/// task — the caller applies the observed directory to the trial's
/// environment and records it in the trial's evidence.
///
/// A Compose topology's images build inside the admitted task open, so no
/// provisioned image exists to inspect here; deferring one is an error, and
/// planning refuses such tasks instead.
pub fn resolve_deferred(
    task: &BoundHarborTask,
    runtime: Option<&dyn DockerRuntime>,
    provisioned_image: &str,
) -> Result<String, EvalExecutionError> {
    if !task.image_workdir_pending {
        return Ok(task.manifest.workdir.clone());
    }
    match &task.image {
        TaskImage::Registry(image) => {
            verify_registry_metadata(
                &image.identity,
                image.manifest_json.as_bytes(),
                image.config_json.as_bytes(),
            )
            .map_err(|_| invalid("registry image configuration identity"))?;
            registry_workdir(&image.config_json)
        }
        TaskImage::Prepared(_) | TaskImage::Build => {
            if task.topology().is_some() {
                return Err(invalid(
                    "a Compose topology's image default is observable only inside the admitted \
                     task open; resolve it before planning",
                ));
            }
            let runtime =
                runtime.ok_or_else(|| invalid("provisioned image inspection unavailable"))?;
            inspect(runtime, provisioned_image)
        }
    }
}

/// Validate an image's container WORKDIR, interpreting an empty value as `/`.
///
/// Nonempty values must be absolute and contain neither NUL nor `.` or `..`
/// components. Accepted nonempty paths are returned unchanged. This checks path
/// syntax only; it does not inspect an image, resolve host paths, or bind a task.
pub fn validate(workdir: String) -> Result<String, EvalExecutionError> {
    let workdir = if workdir.is_empty() {
        "/".to_owned()
    } else {
        workdir
    };
    if !workdir.starts_with('/')
        || workdir.contains('\0')
        || workdir.split('/').any(|part| part == "." || part == "..")
    {
        return Err(invalid("image WORKDIR must be an absolute container path"));
    }
    Ok(workdir)
}

pub(crate) fn registry_workdir(bytes: &str) -> Result<String, EvalExecutionError> {
    #[derive(Deserialize)]
    struct Image {
        #[serde(default)]
        config: Option<Config>,
    }
    #[derive(Default, Deserialize)]
    struct Config {
        #[serde(default, rename = "WorkingDir")]
        workdir: String,
    }
    let image: Image =
        serde_json::from_str(bytes).map_err(|_| invalid("registry image WORKDIR configuration"))?;
    validate(image.config.unwrap_or_default().workdir)
}

fn invalid(reason: &str) -> EvalExecutionError {
    EvalExecutionError::ProcessFailure(format!("resolving task image workdir: {reason}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::contracts::execution::{
        DockerBuildRequest, DockerCreateRequest, DockerExecRequest, DockerStartRequest,
    };
    use crate::execution::contracts::{DockerCopyRequest, DockerRemoveRequest};
    use crate::model::wire::plan::ProviderCapabilities;
    use crate::model::wire::policy::PhaseNetwork;
    use std::cell::RefCell;
    use std::time::Duration;

    /// A bounded-observation stub: only the image WORKDIR inspect answers.
    struct StubRuntime {
        workdir: &'static str,
        inspected: RefCell<Vec<String>>,
    }

    impl DockerRuntime for StubRuntime {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::none().with_docker()
        }
        fn build(&self, _: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
            panic!("the deferred observation never builds")
        }
        fn create(&self, _: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn start(&self, _: &DockerStartRequest) -> Result<(), EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn exec(&self, _: &DockerExecRequest) -> Result<(), EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn copy(&self, _: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn remove(&self, _: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn image_workdir_bounded(
            &self,
            image: &str,
            _: Duration,
        ) -> Result<String, EvalExecutionError> {
            self.inspected.borrow_mut().push(image.to_owned());
            Ok(self.workdir.to_owned())
        }
    }

    fn task(workdir: &str) -> BoundHarborTask {
        let root = tempfile::tempdir().expect("tempdir");
        std::fs::create_dir(root.path().join("environment")).expect("environment");
        std::fs::create_dir(root.path().join("tests")).expect("tests");
        let digest = crate::execution::task::ArtifactDigest::from_bytes(b"deferred-fixture");
        BoundHarborTask::synthetic(
            crate::execution::task::harbor::TaskManifest {
                name: "deferred".to_owned(),
                ordinal: 0,
                dataset_name: "dataset".to_owned(),
                lock_sha256: "1".repeat(64),
                selection_sha256: "2".repeat(64),
                harbor_sha256: "3".repeat(64),
                source_digest: digest.clone(),
                normalized_package_digest: digest,
                workdir: workdir.to_owned(),
                user: None,
                verifier_user: None,
                environment: std::collections::BTreeMap::new(),
                verifier_environment: std::collections::BTreeMap::new(),
                resources: None,
                agent_network: PhaseNetwork::NoNetwork,
                verifier_network: PhaseNetwork::NoNetwork,
                agent_timeout: None,
                verifier_timeout: None,
            },
            "fix it",
            root,
        )
    }

    #[test]
    fn validation_preserves_absolute_container_paths_and_floors_empty_at_root() {
        assert_eq!(validate(String::new()).unwrap(), "/");
        for workdir in ["/", "/testbed", "/test bed/深い", "/testbed//", "/name.."] {
            assert_eq!(validate(workdir.to_owned()).unwrap(), workdir);
        }
    }

    #[test]
    fn validation_rejects_relative_nul_and_dot_component_paths() {
        for workdir in [
            "relative",
            ".",
            "..",
            "/./",
            "/testbed/..",
            "/testbed/../child",
            "/test\0bed",
        ] {
            assert!(validate(workdir.to_owned()).is_err(), "{workdir:?}");
        }
    }

    #[test]
    fn authored_workdir_never_inspects_the_provisioned_image() {
        let task = task("/authored");
        let runtime = StubRuntime {
            workdir: "/image",
            inspected: RefCell::new(Vec::new()),
        };
        // No runtime is even required: the authored value is returned as is.
        assert_eq!(
            resolve_deferred(&task, None, "sha256:built").expect("authored"),
            "/authored"
        );
        assert_eq!(
            resolve_deferred(&task, Some(&runtime), "sha256:built").expect("authored"),
            "/authored"
        );
        assert!(runtime.inspected.borrow().is_empty());
    }

    #[test]
    fn unauthored_workdir_is_observed_from_the_provisioned_image_without_binding() {
        let mut task = task("");
        task.image_workdir_pending = true;
        let runtime = StubRuntime {
            workdir: "/image/dir",
            inspected: RefCell::new(Vec::new()),
        };
        let image_id = format!("sha256:{}", "a".repeat(64));
        assert_eq!(
            resolve_deferred(&task, Some(&runtime), &image_id).expect("observed"),
            "/image/dir"
        );
        assert_eq!(*runtime.inspected.borrow(), vec![image_id]);
        // The observation never binds into the shared task: the plan and every
        // other trial keep the deferred state.
        assert!(task.manifest.workdir.is_empty());
        assert!(task.image_workdir_pending);
    }

    #[test]
    fn an_image_without_a_configured_workdir_floors_at_root() {
        let mut task = task("");
        task.image_workdir_pending = true;
        let runtime = StubRuntime {
            workdir: "",
            inspected: RefCell::new(Vec::new()),
        };
        assert_eq!(
            resolve_deferred(&task, Some(&runtime), "sha256:built").expect("floored"),
            "/"
        );
    }

    #[test]
    fn unauthored_build_workdir_requires_an_image_runtime() {
        let mut task = task("");
        task.image_workdir_pending = true;
        assert!(resolve_deferred(&task, None, "sha256:built").is_err());
    }

    #[test]
    fn registry_workdir_reads_the_pinned_configuration_without_a_runtime() {
        use crate::model::wire::image::ImagePlatform;
        use crate::model::wire::image::REGISTRY_IMAGE_SCHEMA;
        use crate::model::wire::image::RegistryImageIdentity;
        use sha2::Digest as _;
        let mut task = task("");
        task.image_workdir_pending = true;
        let config_json =
            r#"{"os":"linux","architecture":"amd64","config":{"WorkingDir":"/pinned"}}"#.to_owned();
        let config_digest = format!("sha256:{:x}", sha2::Sha256::digest(config_json.as_bytes()));
        let manifest_json = serde_json::json!({
            "schemaVersion": 2,
            "mediaType": "application/vnd.oci.image.manifest.v1+json",
            "config": {
                "mediaType": "application/vnd.oci.image.config.v1+json",
                "digest": config_digest,
                "size": config_json.len()
            },
            "layers": []
        })
        .to_string();
        task.image = TaskImage::Registry(crate::execution::task::image::PreparedRegistryImage {
            identity: RegistryImageIdentity {
                schema: REGISTRY_IMAGE_SCHEMA.into(),
                repository: "registry.example/tasks/deferred".into(),
                manifest_digest: format!(
                    "sha256:{:x}",
                    sha2::Sha256::digest(manifest_json.as_bytes())
                ),
                config_digest,
                platform: ImagePlatform {
                    os: "linux".into(),
                    architecture: "amd64".into(),
                    variant: None,
                },
            },
            manifest_json,
            config_json,
            entry_sha256: "a".repeat(64),
            uv_is_proven: false,
        });
        assert_eq!(
            resolve_deferred(&task, None, "registry.example/tasks/deferred@sha256:unused")
                .expect("registry config"),
            "/pinned"
        );
    }
}
