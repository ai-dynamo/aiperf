// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::execution::contracts::{
    DockerCopyRequest, DockerLocalImageIdentity, DockerRemoveRequest,
    compose_images::inventory::{ComposeImageInstanceObservation, ComposeImageSourceRole},
    execution::{DockerBuildRequest, DockerCreateRequest, DockerExecRequest, DockerStartRequest},
};
use crate::model::wire::plan::ProviderCapabilities;
use aiperf_core::clock::SimClock;
use std::{cell::RefCell, rc::Rc, time::Duration};

#[derive(Default)]
struct OriginalRuntime {
    instances: Vec<ComposeImageInstanceObservation>,
    cache: BTreeMap<String, String>,
    calls: RefCell<Vec<String>>,
    fail_observation: bool,
    fail_lookup: bool,
    clock: Option<Rc<SimClock>>,
}

impl DockerRuntime for OriginalRuntime {
    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities::none().with_docker()
    }
    fn build(&self, _: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
        panic!("observation must not build")
    }
    fn create(&self, _: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
        panic!("observation must not create a stopped or live probe")
    }
    fn start(&self, _: &DockerStartRequest) -> Result<(), EvalExecutionError> {
        panic!("observation must not start a service")
    }
    fn exec(&self, _: &DockerExecRequest) -> Result<(), EvalExecutionError> {
        panic!("unexpected test case")
    }
    fn copy(&self, _: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
        panic!("unexpected test case")
    }
    fn remove(&self, _: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
        panic!("observation grants no cleanup authority")
    }
    fn observe_compose_image_instances(
        &self,
        project: &str,
        _: Duration,
    ) -> Result<Vec<ComposeImageInstanceObservation>, EvalExecutionError> {
        self.calls.borrow_mut().push(format!("observe:{project}"));
        if let Some(clock) = &self.clock {
            clock.advance_to(1_000_000_000);
        }
        if self.fail_observation {
            return Err(EvalExecutionError::Cancelled);
        }
        Ok(self.instances.clone())
    }
    fn image_archive_daemon_api_version(&self, _: Duration) -> Result<String, EvalExecutionError> {
        self.calls.borrow_mut().push("api".into());
        Ok("1.48".into())
    }
    fn lookup_local_image(
        &self,
        reference: &str,
        _: Duration,
    ) -> Result<Option<DockerLocalImageIdentity>, EvalExecutionError> {
        self.calls.borrow_mut().push(format!("lookup:{reference}"));
        if self.fail_lookup {
            return Err(EvalExecutionError::ProcessFailure(
                "injected lookup failure".into(),
            ));
        }
        Ok(self
            .cache
            .get(reference)
            .map(|id| DockerLocalImageIdentity::new(id.clone(), "linux".into(), "amd64".into())))
    }
}

fn deadline() -> Deadline {
    Deadline::from_timeout(Rc::new(SimClock::new()), Duration::from_secs(30))
}

fn image(character: char) -> String {
    format!("sha256:{}", character.to_string().repeat(64))
}

fn instance(
    service: &str,
    container: char,
    selected: char,
    state: &str,
) -> ComposeImageInstanceObservation {
    ComposeImageInstanceObservation {
        service: service.into(),
        container_id: container.to_string().repeat(64),
        image_id: image(selected),
        state: state.into(),
    }
}

fn context(
    service: &str,
    reference: Option<&str>,
    platform: Option<&str>,
) -> ComposeServiceImageContext {
    context_with_role(
        service,
        ComposeImageSourceRole::Service,
        reference,
        platform,
    )
}

fn context_with_role(
    service: &str,
    role: ComposeImageSourceRole,
    reference: Option<&str>,
    platform: Option<&str>,
) -> ComposeServiceImageContext {
    ComposeServiceImageContext {
        service: service.into(),
        role,
        source_reference: reference.map(str::to_owned),
        requested_platform: platform.map(str::to_owned),
    }
}

#[test]
fn original_inventory_preserves_order_replicas_exited_and_distinct_cache_values() {
    let runtime = OriginalRuntime {
        instances: vec![
            instance("main", 'b', '2', "running"),
            instance("init", 'c', '4', "exited"),
            instance("main", 'a', '1', "running"),
        ],
        cache: BTreeMap::from([("sample:main".into(), image('3'))]),
        ..Default::default()
    };
    let contexts = [
        context("init", None, None),
        context("main", Some("sample:main"), Some("")),
    ];
    let inventory =
        observe_original_compose_image_inputs(&runtime, "original-dind", &contexts, &deadline())
            .expect("inventory");
    assert_eq!(inventory.project, "original-dind");
    assert_eq!(inventory.services[0].context, contexts[0]);
    assert_eq!(inventory.services[0].instances[0].state, "exited");
    let main = &inventory.services[1];
    assert_eq!(main.context, contexts[1]);
    assert_eq!(
        main.instances,
        vec![
            instance("main", 'a', '1', "running"),
            instance("main", 'b', '2', "running")
        ]
    );
    assert_eq!(
        main.acquired
            .iter()
            .map(|value| value.image_id.clone())
            .collect::<Vec<_>>(),
        vec![image('1'), image('2'), image('3')]
    );
    assert!(
        main.acquired
            .iter()
            .all(|value| value.requested_platform == Some("".into())
                && value.daemon_api_version.as_deref() == Some("1.48"))
    );
    assert_eq!(
        *runtime.calls.borrow(),
        ["observe:original-dind", "api", "lookup:sample:main"]
    );
}

#[test]
fn absent_cache_provider_only_and_unbound_instances_remain_explicit() {
    let runtime = OriginalRuntime {
        instances: vec![
            instance("not-selected", 'b', '2', "created"),
            instance("", 'a', '1', "exited"),
        ],
        cache: BTreeMap::from([("acme-provider".into(), image('9'))]),
        ..Default::default()
    };
    let contexts = [
        context("zero-scale", Some("missing:local"), None),
        // A provider-backed source reference naming an existing local image
        // must never mint a cache acquisition for that role.
        context_with_role(
            "provider-role",
            ComposeImageSourceRole::ProviderBacked,
            Some("acme-provider"),
            Some("linux/arm64"),
        ),
        context_with_role(
            "image-volume",
            ComposeImageSourceRole::ImageVolume,
            None,
            None,
        ),
    ];
    let inventory =
        observe_original_compose_image_inputs(&runtime, "original", &contexts, &deadline())
            .expect("inventory");
    assert!(
        inventory
            .services
            .iter()
            .all(|value| value.acquired.is_empty() && value.instances.is_empty())
    );
    assert_eq!(inventory.services[1].context, contexts[1]);
    assert_eq!(inventory.services[2].context, contexts[2]);
    assert_eq!(
        inventory.unbound_instances,
        vec![
            instance("", 'a', '1', "exited"),
            instance("not-selected", 'b', '2', "created")
        ]
    );
    assert_eq!(
        *runtime.calls.borrow(),
        ["observe:original", "api", "lookup:missing:local"]
    );
}

#[test]
fn duplicate_and_malformed_binding_data_never_become_missing_observations() {
    let duplicate = context("main", None, None);
    let runtime = OriginalRuntime::default();
    assert!(
        observe_original_compose_image_inputs(
            &runtime,
            "original",
            &[duplicate.clone(), duplicate],
            &deadline()
        )
        .is_err()
    );
    assert!(runtime.calls.borrow().is_empty());
    for bad in [
        context("", None, None),
        context("main", Some("bad\0reference"), None),
        context("main", None, Some("bad\0platform")),
    ] {
        assert!(
            observe_original_compose_image_inputs(&runtime, "original", &[bad], &deadline())
                .is_err()
        );
    }
    assert!(runtime.calls.borrow().is_empty());
    let valid = instance("main", 'a', '1', "running");
    let mut malformed = valid.clone();
    malformed.image_id = "private-malformed-image".into();
    for instances in [vec![valid.clone(), valid], vec![malformed]] {
        let runtime = OriginalRuntime {
            instances,
            ..Default::default()
        };
        let error = observe_original_compose_image_inputs(
            &runtime,
            "original",
            &[context("main", None, None)],
            &deadline(),
        )
        .expect_err("invalid");
        assert!(!error.to_string().contains("private-malformed-image"));
        assert_eq!(*runtime.calls.borrow(), ["observe:original"]);
    }
    let runtime = OriginalRuntime {
        cache: BTreeMap::from([("main:local".into(), "bad-image".into())]),
        ..Default::default()
    };
    assert!(
        observe_original_compose_image_inputs(
            &runtime,
            "original",
            &[context("main", Some("main:local"), None)],
            &deadline()
        )
        .is_err()
    );
}

#[test]
fn original_observation_errors_and_deadlines_do_not_fall_back_or_acquire() {
    let contexts = [context("main", Some("main:local"), None)];
    let runtime = OriginalRuntime {
        fail_observation: true,
        ..Default::default()
    };
    assert!(matches!(
        observe_original_compose_image_inputs(&runtime, "original", &contexts, &deadline()),
        Err(EvalExecutionError::Cancelled)
    ));
    assert_eq!(*runtime.calls.borrow(), ["observe:original"]);
    let clock = Rc::new(SimClock::new());
    let expired_deadline = Deadline::from_timeout(clock.clone(), Duration::from_secs(1));
    let runtime = OriginalRuntime {
        clock: Some(clock),
        ..Default::default()
    };
    assert!(matches!(
        observe_original_compose_image_inputs(&runtime, "original", &contexts, &expired_deadline),
        Err(EvalExecutionError::Timeout { .. })
    ));
    assert_eq!(*runtime.calls.borrow(), ["observe:original"]);
    let runtime = OriginalRuntime {
        fail_lookup: true,
        ..Default::default()
    };
    assert!(matches!(
        observe_original_compose_image_inputs(&runtime, "original", &contexts, &deadline()),
        Err(EvalExecutionError::ProcessFailure(_))
    ));
}
