// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

use crate::model::wire::plan::{ComposeServiceName, ProviderCapabilities};
use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, BTreeSet},
    io::Read,
    rc::Rc,
    time::Duration,
};

use super::*;
use crate::execution::{
    compose::project::ComposeProjectLease,
    task_environment::{ServiceArchiveRequest, TaskEnvironmentLease},
};
use crate::model::wire::plan::ComposeProjectPlan;
use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;

struct Runtime {
    events: Rc<RefCell<Vec<String>>>,
    down_graces: Rc<RefCell<Vec<Duration>>>,
    advance_after_up: Option<(Rc<SimClock>, i64)>,
    timing: Option<Rc<StartupTiming>>,
}

struct StartupTiming {
    clock: Rc<SimClock>,
    build: Duration,
    up: Duration,
    deadlines: RefCell<Vec<(String, Duration)>>,
}

fn reserve<'a>(
    runtime: &'a dyn DockerComposeRuntime,
    clock: Rc<dyn Clock>,
    plan: &ComposeProjectPlan,
    source_digest: &str,
    project_directory: &str,
    main_image: &str,
) -> ComposeProjectLease<'a> {
    let deadline = crate::execution::Deadline::from_phase_timeout(
        clock.clone(),
        EvalExecutionPhase::Healthcheck,
        plan.build_timeout(),
    );
    ComposeProjectLease::reserve_with_clock(
        runtime,
        clock,
        plan,
        source_digest,
        project_directory,
        main_image,
        deadline,
    )
    .unwrap()
}

#[test]
fn captured_openlab_command_preserves_exit_and_streams() {
    let runtime = Runtime {
        events: Rc::new(RefCell::new(Vec::new())),
        down_graces: Rc::new(RefCell::new(Vec::new())),
        advance_after_up: None,
        timing: None,
    };
    let output = runtime
        .exec_captured(
            &DockerExecRequest::new(
                "task-container",
                ["sh", "-c", "exit 7"],
                BTreeMap::new(),
                BTreeMap::new(),
            )
            .with_phase(
                EvalExecutionPhase::Agent,
                Some("agent"),
                Some("/work"),
                "none",
                Some(Duration::from_secs(7)),
            ),
        )
        .expect("captured command is admitted by the runtime");

    assert_eq!(output.exit_code(), 7);
    assert_eq!(output.stdout(), b"standard output");
    assert_eq!(output.stderr(), b"standard error");

    let verifier = DockerExecRequest::new(
        "task-container",
        ["sh", "-c", "exit 7"],
        BTreeMap::new(),
        BTreeMap::new(),
    )
    .with_phase(EvalExecutionPhase::Verifier, None, None, "none", None);
    assert!(matches!(
        runtime.exec_verifier_captured(&verifier),
        Err(EvalExecutionError::UnsupportedEnforcement(_))
    ));
}

#[test]
fn terminal_failure_teardown_forces_compose_containers_without_grace() {
    let request = DockerComposeDownRequest::new(
        ComposeProjectId::new("aiperf-fixture").unwrap(),
        "/tmp/aiperf-fixture",
    )
    .with_terminal_failure()
    .with_deadline(Duration::from_secs(60));

    assert_eq!(request.container_grace(), Duration::ZERO);
    assert_eq!(request.deadline(), Some(Duration::from_secs(60)));
}

impl DockerRuntime for Runtime {
    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities::none()
    }
    fn build(&self, _: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
        Ok(())
    }
    fn create(&self, _: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
        Ok(())
    }
    fn start(&self, _: &DockerStartRequest) -> Result<(), EvalExecutionError> {
        Ok(())
    }
    fn exec(&self, _: &DockerExecRequest) -> Result<(), EvalExecutionError> {
        Ok(())
    }
    fn exec_captured(
        &self,
        request: &DockerExecRequest,
    ) -> Result<DockerExecOutput, EvalExecutionError> {
        assert_eq!(request.container(), "task-container");
        assert_eq!(request.public_arguments(), ["sh", "-c", "exit 7"]);
        Ok(DockerExecOutput::new(
            7,
            b"standard output".to_vec(),
            b"standard error".to_vec(),
        ))
    }
    fn copy(&self, _: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
        Ok(())
    }
    fn remove(&self, request: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
        if request
            .public_arguments()
            .first()
            .is_some_and(|arg| arg == "image")
        {
            assert_eq!(request.public_arguments()[2], "--no-prune");
            let tag = request.public_arguments().last().expect("image tag");
            self.events.borrow_mut().push(format!("image:{tag}"));
            if tag == "failure:image" {
                return Err(EvalExecutionError::ProcessFailure(
                    "image removal denied".to_owned(),
                ));
            }
        }
        Ok(())
    }
}

impl DockerComposeRuntime for Runtime {
    fn compose_config(
        &self,
        _: &DockerComposeConfigRequest,
    ) -> Result<Vec<u8>, EvalExecutionError> {
        Ok(Vec::new())
    }
    fn compose_build(&self, request: &DockerComposeBuildRequest) -> Result<(), EvalExecutionError> {
        assert_eq!(
            request.labels().get("aiperf.project"),
            Some(&request.project().as_str().to_owned())
        );
        assert_ne!(
            request.labels().get("aiperf.project"),
            request.labels().get("aiperf.run")
        );
        assert!(request.deadline().is_some_and(|deadline| {
            !deadline.is_zero()
                && deadline <= Duration::from_secs(if self.timing.is_some() { 600 } else { 1 })
        }));
        if let Some(timing) = &self.timing {
            timing
                .deadlines
                .borrow_mut()
                .push(("build".into(), request.deadline().unwrap()));
            timing
                .clock
                .advance_to(timing.clock.now_ns() + timing.build.as_nanos() as i64);
        }
        self.events
            .borrow_mut()
            .push(format!("build:{}", request.project().as_str()));
        Ok(())
    }
    fn compose_up(&self, request: &DockerComposeUpRequest) -> Result<(), EvalExecutionError> {
        assert!(request.detached());
        assert!(request.wait_for_readiness());
        assert_ne!(
            request.labels().get("aiperf.project"),
            request.labels().get("aiperf.run")
        );
        self.events
            .borrow_mut()
            .push(format!("up:{}", request.project().as_str()));
        if let Some((clock, time_ns)) = &self.advance_after_up {
            clock.advance_to(*time_ns);
        }
        if let Some(timing) = &self.timing {
            timing
                .deadlines
                .borrow_mut()
                .push(("up".into(), request.deadline().unwrap()));
            timing
                .clock
                .advance_to(timing.clock.now_ns() + timing.up.as_nanos() as i64);
        }
        Ok(())
    }
    fn compose_exec(&self, _: &DockerComposeExecRequest) -> Result<(), EvalExecutionError> {
        Ok(())
    }
    fn compose_copy_archive(
        &self,
        _: &DockerComposeArchiveRequest,
    ) -> Result<Box<dyn Read>, EvalExecutionError> {
        panic!("unexpected test case")
    }
    fn compose_copy_archive_bounded(
        &self,
        request: &DockerComposeArchiveRequest,
        _: EvalExecutionPhase,
        deadline: Duration,
    ) -> Result<Box<dyn Read>, EvalExecutionError> {
        assert!(!deadline.is_zero());
        self.events.borrow_mut().push(format!(
            "archive:{}:{}",
            request.service().as_str(),
            deadline.as_nanos()
        ));
        Ok(Box::new(std::io::Cursor::new(Vec::new())))
    }
    fn compose_copy_into(
        &self,
        request: &DockerComposeCopyRequest,
    ) -> Result<(), EvalExecutionError> {
        self.events.borrow_mut().push(format!(
            "copy:{}:{}",
            request.service().as_str(),
            request.destination()
        ));
        Ok(())
    }
    fn compose_stop_service(&self, _: &DockerComposeStopRequest) -> Result<(), EvalExecutionError> {
        Ok(())
    }
    fn compose_stop_service_bounded(
        &self,
        request: &DockerComposeStopRequest,
    ) -> Result<(), EvalExecutionError> {
        assert!(
            request
                .deadline()
                .is_some_and(|deadline| !deadline.is_zero())
        );
        self.events
            .borrow_mut()
            .push(format!("stop:{}", request.service().as_str()));
        Ok(())
    }
    fn compose_down(&self, request: &DockerComposeDownRequest) -> Result<(), EvalExecutionError> {
        self.down_graces
            .borrow_mut()
            .push(request.container_grace());
        assert!(request.removes_volumes());
        assert!(request.removes_orphans());
        assert!(request.deadline().is_some_and(|deadline| {
            !deadline.is_zero() && deadline <= std::time::Duration::from_secs(60)
        }));
        self.events
            .borrow_mut()
            .push(format!("down:{}", request.project().as_str()));
        Ok(())
    }
    fn compose_owned_resources(
        &self,
        _: &ComposeProjectId,
        _: EvalExecutionPhase,
        _: Duration,
    ) -> Result<OwnedComposeResources, EvalExecutionError> {
        if self
            .events
            .borrow()
            .iter()
            .any(|event| event.starts_with("down:"))
        {
            Ok(OwnedComposeResources::default())
        } else {
            Ok(OwnedComposeResources::new(
                vec!["main-id".to_owned(), "api-id".to_owned()],
                Vec::new(),
                Vec::new(),
            ))
        }
    }
    fn compose_owned_image_tags(
        &self,
        project: &ComposeProjectId,
        _: &str,
        _: Duration,
    ) -> Result<Vec<String>, EvalExecutionError> {
        self.events.borrow_mut().push("image-inventory".to_owned());
        Ok(vec![
            format!("{}-api:latest", project.as_str()),
            "external:latest".to_owned(),
        ])
    }
}

fn is_incarnation(value: &str) -> bool {
    value.len() == 32
        && value
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

#[test]
fn compose_project_ownership_separates_stable_project_and_unique_run_labels() {
    let project = ComposeProjectId::new("aiperf-fixture").unwrap();
    let sibling = ComposeProjectId::new("aiperf-fixture").unwrap();
    let labels = project.ownership_labels();

    assert_eq!(
        labels.get("aiperf.project"),
        Some(&"aiperf-fixture".to_owned())
    );
    assert_ne!(labels.get("aiperf.project"), labels.get("aiperf.run"));
    // One project value never shares run ownership: label selection by one
    // identifier cannot match resources the other created.
    let run = &labels["aiperf.run"];
    assert!(is_incarnation(run), "{run:?}");
    assert_ne!(&sibling.ownership_labels()["aiperf.run"], run);
    assert_ne!(project, sibling);
}

/// `compose down` and label discovery act on the project name, so two leases
/// for one source digest share only its operator-readable prefix.
#[test]
fn compose_leases_for_one_source_digest_never_share_a_project() {
    let runtime: Rc<dyn DockerComposeRuntime> = Rc::new(Runtime {
        events: Rc::new(RefCell::new(Vec::new())),
        down_graces: Rc::new(RefCell::new(Vec::new())),
        advance_after_up: None,
        timing: None,
    });
    let plan = ComposeProjectPlan {
        definition_path: "environment/docker-compose.yaml".to_owned(),
        services: BTreeSet::from([ComposeServiceName::main()]),
        build_timeout: std::time::Duration::from_secs(1),
        startup_timeout: Some(std::time::Duration::from_secs(1)),
    };
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let first = reserve(
        runtime.as_ref(),
        clock.clone(),
        &plan,
        "abcdef0123456789",
        "/tmp",
        "main:image",
    );
    let second = reserve(
        runtime.as_ref(),
        clock,
        &plan,
        "abcdef0123456789",
        "/tmp",
        "main:image",
    );
    assert_ne!(first.project().as_str(), second.project().as_str());
    for lease in [&first, &second] {
        let incarnation = lease
            .project()
            .as_str()
            .strip_prefix("aiperf-abcdef012345-")
            .unwrap();
        assert!(is_incarnation(incarnation), "{incarnation:?}");
    }
    assert_ne!(
        first.project().ownership_labels()["aiperf.run"],
        second.project().ownership_labels()["aiperf.run"]
    );
}

#[test]
fn compose_lease_builds_and_starts_exact_reserved_project_once() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let runtime: Rc<dyn DockerComposeRuntime> = Rc::new(Runtime {
        events: Rc::clone(&events),
        down_graces: Rc::new(RefCell::new(Vec::new())),
        advance_after_up: None,
        timing: None,
    });
    let plan = ComposeProjectPlan {
        definition_path: "environment/docker-compose.yaml".to_owned(),
        services: BTreeSet::from([
            ComposeServiceName::main(),
            ComposeServiceName::parse("api").unwrap(),
        ]),
        build_timeout: std::time::Duration::from_secs(1),
        startup_timeout: Some(std::time::Duration::from_secs(1)),
    };
    let mut lease = reserve(
        runtime.as_ref(),
        Rc::new(SimClock::new()),
        &plan,
        "abcdef0123456789",
        "/tmp",
        "main:image",
    );
    assert!(lease.project().as_str().starts_with("aiperf-abcdef012345"));
    lease.start().unwrap();
    assert_eq!(
        &*events.borrow(),
        &[
            format!("build:{}", lease.project().as_str()),
            format!("up:{}", lease.project().as_str())
        ]
    );
    lease.register_verifier_container("pending-verifier");
    lease.teardown().unwrap();
    assert!(
        lease.cleanup_images(Duration::from_secs(10)).is_err(),
        "unconfirmed separate verifier retains its image"
    );
    lease.confirm_verifier_container_absent("pending-verifier");
    assert!(
        !events
            .borrow()
            .iter()
            .any(|event| event.starts_with("image:")),
        "early Compose teardown retains the verifier image"
    );
    lease.cleanup_images(Duration::from_secs(10)).unwrap();
    let events = events.borrow();
    let down = events
        .iter()
        .position(|event| event.starts_with("down:"))
        .unwrap();
    let inventory = events
        .iter()
        .position(|event| event == "image-inventory")
        .unwrap();
    let image = events
        .iter()
        .position(|event| event == "image:main:image")
        .unwrap();
    assert!(
        down < inventory && inventory < image,
        "image removal follows confirmed Compose down"
    );
    assert!(
        events
            .iter()
            .any(|event| event == &format!("image:{}-api:latest", lease.project().as_str()))
    );
    assert!(!events.iter().any(|event| event == "image:external:latest"));
}

#[test]
fn compose_preparation_failure_reports_image_cleanup_failure() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let runtime = Runtime {
        events: Rc::clone(&events),
        down_graces: Rc::new(RefCell::new(Vec::new())),
        advance_after_up: None,
        timing: None,
    };
    let plan = ComposeProjectPlan {
        definition_path: "environment/docker-compose.yaml".to_owned(),
        services: BTreeSet::from([ComposeServiceName::main()]),
        build_timeout: Duration::from_secs(1),
        startup_timeout: Some(Duration::from_secs(1)),
    };
    let mut lease = reserve(
        &runtime,
        Rc::new(SimClock::new()),
        &plan,
        "abcdef0123456789",
        "/tmp",
        "failure:image",
    );
    lease.start().unwrap();
    let error = lease.cleanup_after_preparation_failure(EvalExecutionError::ProcessFailure(
        "healthcheck rejected".to_owned(),
    ));
    let EvalExecutionError::ContainerTeardown { reason, .. } = error else {
        panic!("healthcheck and image cleanup failures must be reported together: {error}");
    };
    assert!(reason.contains("healthcheck rejected"), "{reason}");
    assert!(reason.contains("image removal denied"), "{reason}");
    let events = events.borrow();
    let down = events
        .iter()
        .position(|event| event.starts_with("down:"))
        .unwrap();
    let image = events
        .iter()
        .position(|event| event == "image:failure:image")
        .unwrap();
    assert!(
        down < image,
        "image removal follows confirmed container absence"
    );
}

#[test]
fn compose_whole_start_budget_covers_long_build_and_up_without_reset() {
    for (up_seconds, cap, succeeds, expected_up, remaining) in [
        (200, None, true, 400, 200),
        (401, None, false, 400, 0),
        (121, Some(Duration::from_secs(120)), false, 120, 0),
        (100, Some(Duration::from_secs(120)), true, 120, 20),
    ] {
        let clock = Rc::new(SimClock::new());
        let timing = Rc::new(StartupTiming {
            clock: clock.clone(),
            build: Duration::from_secs(200),
            up: Duration::from_secs(up_seconds),
            deadlines: RefCell::new(Vec::new()),
        });
        let events = Rc::new(RefCell::new(Vec::new()));
        let down_graces = Rc::new(RefCell::new(Vec::new()));
        let runtime = Runtime {
            events: events.clone(),
            down_graces: down_graces.clone(),
            advance_after_up: None,
            timing: Some(timing.clone()),
        };
        let plan = ComposeProjectPlan {
            definition_path: "environment/docker-compose.yaml".into(),
            services: BTreeSet::from([ComposeServiceName::main()]),
            build_timeout: Duration::from_secs(600),
            startup_timeout: cap,
        };
        let deadline = crate::execution::Deadline::from_phase_timeout(
            clock.clone(),
            EvalExecutionPhase::Healthcheck,
            plan.build_timeout(),
        );
        let mut lease = ComposeProjectLease::reserve_with_clock(
            &runtime,
            clock,
            &plan,
            "abcdef0123456789",
            "/tmp",
            "main:image",
            deadline,
        )
        .unwrap();
        let result = lease.start();
        assert_eq!(result.is_ok(), succeeds, "up={up_seconds} cap={cap:?}");
        assert_eq!(
            &*timing.deadlines.borrow(),
            &[
                ("build".into(), Duration::from_secs(600)),
                ("up".into(), Duration::from_secs(expected_up))
            ],
        );
        if succeeds {
            assert_eq!(
                lease.start_deadline().remaining().unwrap(),
                Duration::from_secs(remaining)
            );
            assert!(down_graces.borrow().is_empty());
        } else {
            assert!(matches!(
                result,
                Err(EvalExecutionError::Timeout {
                    phase: EvalExecutionPhase::Healthcheck,
                    ..
                })
            ));
            assert_eq!(&*down_graces.borrow(), &[Duration::ZERO]);
            assert!(
                events
                    .borrow()
                    .iter()
                    .any(|event| event.starts_with("down:"))
            );
        }
    }
}

#[test]
fn compose_lease_up_that_returns_after_startup_deadline_uses_terminal_cleanup() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let down_graces = Rc::new(RefCell::new(Vec::new()));
    let clock = Rc::new(SimClock::new());
    let runtime = Runtime {
        events: Rc::clone(&events),
        down_graces: Rc::clone(&down_graces),
        advance_after_up: Some((clock.clone(), Duration::from_secs(1).as_nanos() as i64)),
        timing: None,
    };
    let plan = ComposeProjectPlan {
        definition_path: "environment/docker-compose.yaml".to_owned(),
        services: BTreeSet::from([ComposeServiceName::main()]),
        build_timeout: Duration::from_secs(1),
        startup_timeout: Some(Duration::from_secs(1)),
    };
    let deadline = crate::execution::Deadline::from_phase_timeout(
        clock.clone(),
        EvalExecutionPhase::Healthcheck,
        plan.build_timeout(),
    );
    let mut lease = ComposeProjectLease::reserve_with_clock(
        &runtime,
        clock,
        &plan,
        "abcdef0123456789",
        "/tmp",
        "main:image",
        deadline,
    )
    .unwrap();

    assert!(matches!(
        lease.start(),
        Err(EvalExecutionError::Timeout {
            phase: EvalExecutionPhase::Healthcheck,
            ..
        })
    ));
    assert!(
        events
            .borrow()
            .iter()
            .any(|event| event.starts_with("down:"))
    );
    assert_eq!(&*down_graces.borrow(), &[Duration::ZERO]);
}

#[test]
fn compose_leases_with_the_same_step_input_keep_project_cleanup_disjoint() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let runtime: Rc<dyn DockerComposeRuntime> = Rc::new(Runtime {
        events: Rc::clone(&events),
        down_graces: Rc::new(RefCell::new(Vec::new())),
        advance_after_up: None,
        timing: None,
    });
    let plan = ComposeProjectPlan {
        definition_path: "environment/docker-compose.yaml".to_owned(),
        services: BTreeSet::from([ComposeServiceName::main()]),
        build_timeout: Duration::from_secs(1),
        startup_timeout: Some(Duration::from_secs(1)),
    };
    let mut first = reserve(
        runtime.as_ref(),
        Rc::new(SimClock::new()),
        &plan,
        "abcdef0123456789",
        "/tmp",
        "main:image",
    );
    let mut second = reserve(
        runtime.as_ref(),
        Rc::new(SimClock::new()),
        &plan,
        "abcdef0123456789",
        "/tmp",
        "main:image",
    );
    assert_ne!(first.project(), second.project());
    first.start().unwrap();
    second.start().unwrap();
    let first_project = first.project().as_str().to_owned();
    let second_project = second.project().as_str().to_owned();
    first.teardown().unwrap();
    second.teardown().unwrap();
    assert_eq!(
        events
            .borrow()
            .iter()
            .filter(|event| event.as_str() == format!("down:{first_project}"))
            .count(),
        1
    );
    assert_eq!(
        events
            .borrow()
            .iter()
            .filter(|event| event.as_str() == format!("down:{second_project}"))
            .count(),
        1
    );
}

#[test]
fn compose_lease_uses_explicit_bounded_service_operations() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let runtime: Rc<dyn DockerComposeRuntime> = Rc::new(Runtime {
        events: Rc::clone(&events),
        down_graces: Rc::new(RefCell::new(Vec::new())),
        advance_after_up: None,
        timing: None,
    });
    let plan = ComposeProjectPlan {
        definition_path: "environment/docker-compose.yaml".to_owned(),
        services: BTreeSet::from([ComposeServiceName::main()]),
        build_timeout: Duration::from_secs(1),
        startup_timeout: Some(Duration::from_secs(1)),
    };
    let mut lease = reserve(
        runtime.as_ref(),
        Rc::new(SimClock::new()),
        &plan,
        "abcdef0123456789",
        "/tmp",
        "main:image",
    );
    lease.start().unwrap();
    let main = ComposeServiceName::main();
    let archive = lease.archive(ServiceArchiveRequest {
        service: &main,
        source: "/evidence/result.json",
        deadline: Duration::from_secs(2),
        phase: EvalExecutionPhase::CollectionHook,
    });
    assert!(archive.is_ok());
    lease.stop_main(Duration::from_secs(3)).unwrap();

    assert!(
        events
            .borrow()
            .iter()
            .any(|event| event.starts_with("archive:main:"))
    );
    assert!(events.borrow().iter().any(|event| event == "stop:main"));
}

/// Discovery and removal each consume one millisecond on the shared timeline.
struct CleanupRuntime {
    clock: Rc<SimClock>,
    fail_up: bool,
    down_failures: Cell<usize>,
    down_clears_resources: bool,
    remove_failures: Cell<usize>,
    resources: RefCell<OwnedComposeResources>,
    removals: RefCell<Vec<String>>,
    removal_deadlines: RefCell<Vec<Duration>>,
    discovery_deadlines: RefCell<Vec<Duration>>,
    down_requests: RefCell<Vec<(Duration, Duration)>>,
}

impl DockerRuntime for CleanupRuntime {
    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities::none()
    }
    fn build(&self, _: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
        Ok(())
    }
    fn create(&self, _: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
        Ok(())
    }
    fn start(&self, _: &DockerStartRequest) -> Result<(), EvalExecutionError> {
        Ok(())
    }
    fn exec(&self, _: &DockerExecRequest) -> Result<(), EvalExecutionError> {
        Ok(())
    }
    fn copy(&self, _: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
        Ok(())
    }
    fn remove(&self, request: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
        self.removal_deadlines
            .borrow_mut()
            .push(request.deadline().unwrap_or_default());
        self.removals.borrow_mut().push(
            request
                .public_arguments()
                .last()
                .cloned()
                .unwrap_or_default(),
        );
        assert!(
            request
                .deadline()
                .is_some_and(|deadline| !deadline.is_zero())
        );
        self.clock.advance_to(self.clock.now_ns() + 1_000_000);
        if self.remove_failures.get() > 0 {
            self.remove_failures.set(self.remove_failures.get() - 1);
            Err(EvalExecutionError::ProcessFailure("remove".to_owned()))
        } else {
            Ok(())
        }
    }
}

impl DockerComposeRuntime for CleanupRuntime {
    fn compose_config(
        &self,
        _: &DockerComposeConfigRequest,
    ) -> Result<Vec<u8>, EvalExecutionError> {
        Ok(Vec::new())
    }
    fn compose_build(&self, _: &DockerComposeBuildRequest) -> Result<(), EvalExecutionError> {
        Ok(())
    }
    fn compose_up(&self, _: &DockerComposeUpRequest) -> Result<(), EvalExecutionError> {
        if self.fail_up {
            Err(EvalExecutionError::ProcessFailure("up".to_owned()))
        } else {
            Ok(())
        }
    }
    fn compose_exec(&self, _: &DockerComposeExecRequest) -> Result<(), EvalExecutionError> {
        Ok(())
    }
    fn compose_copy_archive(
        &self,
        _: &DockerComposeArchiveRequest,
    ) -> Result<Box<dyn Read>, EvalExecutionError> {
        panic!("unexpected test case")
    }
    fn compose_copy_archive_bounded(
        &self,
        _: &DockerComposeArchiveRequest,
        _: EvalExecutionPhase,
        _: Duration,
    ) -> Result<Box<dyn Read>, EvalExecutionError> {
        Ok(Box::new(std::io::Cursor::new(Vec::new())))
    }
    fn compose_copy_into(&self, _: &DockerComposeCopyRequest) -> Result<(), EvalExecutionError> {
        Ok(())
    }
    fn compose_stop_service(&self, _: &DockerComposeStopRequest) -> Result<(), EvalExecutionError> {
        Ok(())
    }
    fn compose_stop_service_bounded(
        &self,
        request: &DockerComposeStopRequest,
    ) -> Result<(), EvalExecutionError> {
        assert!(
            request
                .deadline()
                .is_some_and(|deadline| !deadline.is_zero())
        );
        Ok(())
    }
    fn compose_down(&self, request: &DockerComposeDownRequest) -> Result<(), EvalExecutionError> {
        self.down_requests.borrow_mut().push((
            request.container_grace(),
            request.deadline().unwrap_or_default(),
        ));
        if self.down_failures.get() > 0 {
            self.down_failures.set(self.down_failures.get() - 1);
            Err(EvalExecutionError::ProcessFailure("down".to_owned()))
        } else {
            if self.down_clears_resources {
                *self.resources.borrow_mut() = OwnedComposeResources::default();
            }
            Ok(())
        }
    }
    fn compose_owned_resources(
        &self,
        _: &ComposeProjectId,
        _: EvalExecutionPhase,
        deadline: Duration,
    ) -> Result<OwnedComposeResources, EvalExecutionError> {
        self.discovery_deadlines.borrow_mut().push(deadline);
        self.clock.advance_to(self.clock.now_ns() + 1_000_000);
        Ok(self.resources.borrow().clone())
    }
    fn compose_owned_image_tags(
        &self,
        _: &ComposeProjectId,
        _: &str,
        _: Duration,
    ) -> Result<Vec<String>, EvalExecutionError> {
        Ok(Vec::new())
    }
}

fn cleanup_plan() -> ComposeProjectPlan {
    ComposeProjectPlan {
        definition_path: "environment/docker-compose.yaml".to_owned(),
        services: BTreeSet::from([ComposeServiceName::main()]),
        build_timeout: std::time::Duration::from_secs(1),
        startup_timeout: Some(std::time::Duration::from_secs(30)),
    }
}

#[test]
fn compose_lease_start_failure_cleans_owned_resources_without_caller_teardown() {
    let runtime = Rc::new(CleanupRuntime {
        clock: Rc::new(SimClock::new()),
        fail_up: true,
        down_failures: Cell::new(0),
        down_clears_resources: true,
        remove_failures: Cell::new(0),
        resources: RefCell::new(OwnedComposeResources::new(
            vec!["partial".to_owned()],
            Vec::new(),
            Vec::new(),
        )),
        removals: RefCell::new(Vec::new()),
        removal_deadlines: RefCell::new(Vec::new()),
        discovery_deadlines: RefCell::new(Vec::new()),
        down_requests: RefCell::new(Vec::new()),
    });
    let mut lease = reserve(
        runtime.as_ref(),
        runtime.clock.clone(),
        &cleanup_plan(),
        "abcdef",
        "/tmp",
        "main",
    );
    assert!(lease.start().is_err());
    assert_eq!(
        *runtime.resources.borrow(),
        OwnedComposeResources::default()
    );
    let requests = runtime.down_requests.borrow();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].0, Duration::ZERO);
    assert!(requests[0].1 <= crate::execution::compose::project::TERMINAL_COMPOSE_CLEANUP_DEADLINE);
    assert!(runtime.discovery_deadlines.borrow().iter().all(|deadline| {
        *deadline <= crate::execution::compose::project::TERMINAL_COMPOSE_CLEANUP_DEADLINE
    }));
}

#[test]
fn compose_lease_drop_retries_failed_start_cleanup_before_releasing_ownership() {
    let runtime = Rc::new(CleanupRuntime {
        clock: Rc::new(SimClock::new()),
        fail_up: true,
        down_failures: Cell::new(1),
        down_clears_resources: true,
        remove_failures: Cell::new(0),
        resources: RefCell::new(OwnedComposeResources::new(
            vec!["partial".to_owned()],
            Vec::new(),
            Vec::new(),
        )),
        removals: RefCell::new(Vec::new()),
        removal_deadlines: RefCell::new(Vec::new()),
        discovery_deadlines: RefCell::new(Vec::new()),
        down_requests: RefCell::new(Vec::new()),
    });
    {
        let mut lease = reserve(
            runtime.as_ref(),
            runtime.clock.clone(),
            &cleanup_plan(),
            "abcdef",
            "/tmp",
            "main",
        );
        assert!(lease.start().is_err());
    }
    assert_eq!(
        *runtime.resources.borrow(),
        OwnedComposeResources::default()
    );
}

#[test]
fn compose_lease_failed_down_is_retryable_and_does_not_mark_down() {
    let runtime = Rc::new(CleanupRuntime {
        clock: Rc::new(SimClock::new()),
        fail_up: false,
        down_failures: Cell::new(1),
        down_clears_resources: true,
        remove_failures: Cell::new(0),
        resources: RefCell::new(OwnedComposeResources::default()),
        removals: RefCell::new(Vec::new()),
        removal_deadlines: RefCell::new(Vec::new()),
        discovery_deadlines: RefCell::new(Vec::new()),
        down_requests: RefCell::new(Vec::new()),
    });
    let mut lease = reserve(
        runtime.as_ref(),
        runtime.clock.clone(),
        &cleanup_plan(),
        "abcdef",
        "/tmp",
        "main",
    );
    lease.start().unwrap();
    assert!(lease.teardown().is_err());
    lease.teardown().unwrap();
}

#[test]
fn compose_lease_drop_retries_terminal_down_without_grace() {
    let runtime = Rc::new(CleanupRuntime {
        clock: Rc::new(SimClock::new()),
        fail_up: false,
        down_failures: Cell::new(1),
        down_clears_resources: true,
        remove_failures: Cell::new(0),
        resources: RefCell::new(OwnedComposeResources::default()),
        removals: RefCell::new(Vec::new()),
        removal_deadlines: RefCell::new(Vec::new()),
        discovery_deadlines: RefCell::new(Vec::new()),
        down_requests: RefCell::new(Vec::new()),
    });
    {
        let mut lease = reserve(
            runtime.as_ref(),
            runtime.clock.clone(),
            &cleanup_plan(),
            "abcdef",
            "/tmp",
            "main",
        );
        lease.start().unwrap();
        assert!(
            lease
                .teardown_after_terminal_failure(Duration::from_secs(3))
                .is_err()
        );
    }
    let requests = runtime.down_requests.borrow();
    assert_eq!(requests.len(), 2);
    assert!(requests.iter().all(|(grace, deadline)| {
        *grace == Duration::ZERO && !deadline.is_zero() && *deadline <= Duration::from_secs(3)
    }));
}

#[test]
fn compose_lease_attempts_every_exact_resource_when_one_forced_remove_fails() {
    let runtime = Rc::new(CleanupRuntime {
        clock: Rc::new(SimClock::new()),
        fail_up: false,
        down_failures: Cell::new(0),
        down_clears_resources: false,
        remove_failures: Cell::new(1),
        resources: RefCell::new(OwnedComposeResources::new(
            vec!["one".to_owned(), "two".to_owned()],
            vec!["network".to_owned()],
            vec!["volume".to_owned()],
        )),
        removals: RefCell::new(Vec::new()),
        removal_deadlines: RefCell::new(Vec::new()),
        discovery_deadlines: RefCell::new(Vec::new()),
        down_requests: RefCell::new(Vec::new()),
    });
    let mut lease = reserve(
        runtime.as_ref(),
        runtime.clock.clone(),
        &cleanup_plan(),
        "abcdef",
        "/tmp",
        "main",
    );
    lease.start().unwrap();
    assert!(lease.teardown().is_err());
    assert_eq!(
        &*runtime.removals.borrow(),
        &["one", "two", "network", "volume"]
    );
}

#[test]
fn compose_lease_terminal_cleanup_consumes_one_deadline_across_removals() {
    let runtime = Rc::new(CleanupRuntime {
        clock: Rc::new(SimClock::new()),
        fail_up: false,
        down_failures: Cell::new(0),
        down_clears_resources: false,
        remove_failures: Cell::new(0),
        resources: RefCell::new(OwnedComposeResources::new(
            vec!["one".to_owned(), "two".to_owned()],
            Vec::new(),
            Vec::new(),
        )),
        removals: RefCell::new(Vec::new()),
        removal_deadlines: RefCell::new(Vec::new()),
        discovery_deadlines: RefCell::new(Vec::new()),
        down_requests: RefCell::new(Vec::new()),
    });
    let mut lease = reserve(
        runtime.as_ref(),
        runtime.clock.clone(),
        &cleanup_plan(),
        "abcdef",
        "/tmp",
        "main",
    );
    lease.start().unwrap();
    assert!(
        lease
            .teardown_after_terminal_failure(Duration::from_secs(3))
            .is_err()
    );
    let deadlines = runtime.removal_deadlines.borrow();
    assert_eq!(
        &*deadlines,
        &[Duration::from_millis(2999), Duration::from_millis(2998)]
    );
    let discoveries = runtime.discovery_deadlines.borrow();
    assert!(discoveries.len() >= 3);
    assert_eq!(
        &discoveries[discoveries.len() - 2..],
        &[Duration::from_secs(3), Duration::from_millis(2997)]
    );
}
