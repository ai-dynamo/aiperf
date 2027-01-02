// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use std::cell::{Cell, RefCell};

const ID: &str = "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const SWAPPED: &str = "sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

#[test]
fn selected_stopped_image_keeps_opaque_id_requested_platform_and_unknown_facts_distinct() {
    let mut inspected = serde_json::json!({
        "Image": ID,
        "State": {"Running": false, "Status": "created"},
        "Config": {"WorkingDir": "/checker", "Env": ["PRIVATE=CONFIG_ENV_CANARY"]},
    });
    for platform_argument in ["", "linux/arm64/v8", "aarch64"] {
        let selected = parse_docker_stopped_image_selection(
            ID,
            platform_argument,
            &serde_json::to_vec(&inspected).unwrap(),
        )
        .unwrap();
        assert_eq!(selected.image_id(), ID);
        assert_eq!(selected.platform_argument(), platform_argument);
        assert_eq!(selected.working_directory(), "/checker");
        assert!(
            selected.observed_platform().is_none(),
            "older API is UNKNOWN, not native or inferred from request"
        );
        assert!(selected.observed_manifest_digest().is_none());
        let encoded = serde_json::to_vec(&selected).unwrap();
        assert!(!String::from_utf8_lossy(&encoded).contains("CONFIG_ENV_CANARY"));
        assert!(!format!("{selected:?}").contains("CONFIG_ENV_CANARY"));
        let raw: serde_json::Value = serde_json::from_slice(&encoded).unwrap();
        assert!(raw["observed_platform"].is_null());
        assert!(raw["observed_manifest_digest"].is_null());
        assert_eq!(
            serde_json::from_slice::<DockerImageSelection>(&encoded).unwrap(),
            selected
        );
    }
    inspected["ImageManifestDescriptor"] = serde_json::json!({
        "digest": SWAPPED,
        "platform": {"os": "linux", "architecture": "arm64", "variant": "v8", "os.features": []},
    });
    let selected = parse_docker_stopped_image_selection(
        ID,
        "linux/arm64/v8",
        &serde_json::to_vec(&inspected).unwrap(),
    )
    .unwrap();
    assert_eq!(
        selected.image_id(),
        ID,
        "manifest observation never replaces opaque selector"
    );
    assert_eq!(selected.observed_manifest_digest(), Some(SWAPPED));
    assert_eq!(selected.observed_platform().unwrap().architecture, "arm64");
    assert!(
        parse_docker_stopped_image_selection(
            SWAPPED,
            "linux/arm64/v8",
            &serde_json::to_vec(&inspected).unwrap()
        )
        .is_err()
    );
    inspected["State"]["Running"] = true.into();
    let error =
        parse_docker_stopped_image_selection(ID, "", &serde_json::to_vec(&inspected).unwrap())
            .unwrap_err();
    assert!(!error.to_string().contains("CONFIG_ENV_CANARY"));
}

#[derive(Default)]
struct Fake {
    calls: RefCell<Vec<String>>,
    inspect_count: Cell<usize>,
    swap_after_build: bool,
    swap_after_task: bool,
    swap_before_task: bool,
    local_image_override: Option<&'static str>,
    inspection_error: bool,
    inspection_refusal: Option<(usize, &'static str)>,
    started_refusal: Option<&'static str>,
    wrong_started_image: bool,
    wrong_platform: bool,
    build_error: Option<FakeBuildError>,
}

/// Failure shapes the bounded build call can take at the build seam.
#[derive(Clone, Copy)]
enum FakeBuildError {
    /// A labelled refusal, like the parse stage's base label or a
    /// provider's fail-closed trait default.
    Refusal(&'static str),
    /// A real build-command failure, classifying downstream as
    /// EnvironmentBuildFailed.
    ProcessFailure,
    /// A host-side child-machinery failure carrying no class label.
    Spawn,
}

impl DockerRuntime for Fake {
    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities::none()
    }
    fn build(&self, request: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
        self.calls
            .borrow_mut()
            .push(format!("build:{:?}", request.public_arguments()));
        Ok(())
    }
    fn build_image_id(&self, request: &DockerBuildRequest) -> Result<String, EvalExecutionError> {
        self.build(request)?;
        match self.build_error {
            Some(FakeBuildError::Refusal(label)) => {
                Err(EvalExecutionError::UnsupportedEnforcement(label))
            }
            Some(FakeBuildError::ProcessFailure) => Err(EvalExecutionError::ProcessFailure(
                "docker: dockerfile parse error; token=do-not-disclose".to_owned(),
            )),
            Some(FakeBuildError::Spawn) => Err(EvalExecutionError::ProcessSpawn(
                "bounded Docker output".to_owned(),
            )),
            None => Ok(ID.to_owned()),
        }
    }
    fn create(&self, request: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
        let name = request.public_arguments()[2].as_str();
        if name == "task" {
            assert_eq!(request.deadline(), None);
            assert_eq!(request.creation_target(), None);
        } else {
            assert_eq!(name, "verifier");
            assert_eq!(request.deadline(), Some(Duration::from_secs(12)));
            assert_eq!(request.creation_target(), Some("verifier"));
            assert_eq!(request.creation_phase(), Some(EvalExecutionPhase::Verifier));
        }
        self.calls
            .borrow_mut()
            .push(format!("create:{:?}", request.public_arguments()));
        Ok(())
    }
    fn start(&self, request: &DockerStartRequest) -> Result<(), EvalExecutionError> {
        self.calls
            .borrow_mut()
            .push(format!("start:{}", request.container()));
        Ok(())
    }
    fn exec(&self, _: &DockerExecRequest) -> Result<(), EvalExecutionError> {
        panic!("unexpected test case")
    }
    fn copy(&self, _: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
        panic!("unexpected test case")
    }
    fn remove(&self, _: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
        panic!("binding never removes images or containers")
    }

    fn inspect_local_image(
        &self,
        tag: &str,
        deadline: Duration,
    ) -> Result<DockerLocalImageIdentity, EvalExecutionError> {
        assert!(!deadline.is_zero());
        self.calls.borrow_mut().push(format!("inspect-tag:{tag}"));
        let count = self.inspect_count.get();
        self.inspect_count.set(count + 1);
        if self.inspection_error && count == 1 {
            return Err(EvalExecutionError::ProcessFailure(
                "secret=do-not-disclose".to_owned(),
            ));
        }
        if let Some((at, label)) = self.inspection_refusal
            && count == at
        {
            return Err(EvalExecutionError::UnsupportedEnforcement(label));
        }
        let image = if self.swap_after_build && count == 0
            || self.swap_before_task && count >= 1
            || self.swap_after_task && count >= 2
        {
            SWAPPED
        } else {
            self.local_image_override.unwrap_or(ID)
        };
        Ok(DockerLocalImageIdentity::new(
            image.to_owned(),
            "linux".to_owned(),
            if self.wrong_platform {
                "arm64"
            } else {
                "amd64"
            }
            .to_owned(),
        ))
    }
    fn inspect_started_image(
        &self,
        container: &str,
        deadline: Duration,
    ) -> Result<String, EvalExecutionError> {
        assert!(!deadline.is_zero());
        self.calls
            .borrow_mut()
            .push(format!("inspect-started:{container}"));
        if let Some(label) = self.started_refusal {
            return Err(EvalExecutionError::UnsupportedEnforcement(label));
        }
        Ok(if self.wrong_started_image {
            SWAPPED
        } else {
            ID
        }
        .to_owned())
    }
}

#[tokio::test]
async fn continuing_session_default_refuses_without_hard_kill_fallback() {
    let fake = Fake::default();
    let request = DockerExecRequest::new(
        "task",
        ["/bin/sh", "-lc", "sleep 600"],
        Default::default(),
        Default::default(),
    );
    let mut cleanup = None;
    assert!(matches!(
        fake.start_command_session_async(&request, &mut cleanup)
            .await,
        Err(EvalExecutionError::UnsupportedEnforcement(
            "continuing Docker command sessions"
        ))
    ));
    assert!(fake.calls.borrow().is_empty());
    assert!(cleanup.is_none());
}

fn run_role(
    fake: &Fake,
    evidence: &DockerUnverifiedNativeBinding,
    name: &str,
    create_deadline: Option<Duration>,
) -> Result<(), EvalExecutionError> {
    let image = evidence.image_id_for_create(fake, Duration::from_secs(5))?;
    let mut request =
        DockerCreateRequest::new(["create", "--name", name, image, "sleep", "infinity"]);
    if let Some(deadline) = create_deadline {
        request = request
            .with_deadline(deadline)
            .with_creation_identity(name, EvalExecutionPhase::Verifier);
    }
    fake.create(&request)?;
    fake.start(&DockerStartRequest::new(name))?;
    evidence.verify_started(fake, name, Duration::from_secs(5))
}

fn freeze(fake: &impl DockerRuntime) -> Result<DockerUnverifiedNativeBinding, EvalExecutionError> {
    freeze_docker_image_identity(
        fake,
        &DockerBuildRequest::new(["build", "--tag", "trial:tag", "/source"]),
        "trial:tag",
        &ArtifactDigest::from_bytes(b"source"),
        "linux",
        "amd64",
    )
}

#[test]
fn frozen_id_binds_both_creates_and_started_containers_in_exact_order() {
    let fake = Fake::default();
    let evidence = freeze(&fake).unwrap();
    run_role(&fake, &evidence, "task", None).unwrap();
    fake.calls
        .borrow_mut()
        .push("agent-and-collection-gap".to_owned());
    run_role(&fake, &evidence, "verifier", Some(Duration::from_secs(12))).unwrap();
    assert_eq!(
        evidence.source_digest(),
        &ArtifactDigest::from_bytes(b"source")
    );
    assert_eq!(evidence.identity().image_id(), ID);
    assert_eq!(evidence.platform_admission(), "unverified_native");
    assert_eq!(
        serde_json::to_value(evidence.evidence()).unwrap(),
        serde_json::json!({
            "source_digest": ArtifactDigest::from_bytes(b"source").as_str(),
            "image_id": ID,
            "os": "linux",
            "architecture": "amd64",
            "platform_admission": "unverified_native",
        })
    );
    assert_eq!(&*fake.calls.borrow(), &[
            "build:[\"build\", \"--platform\", \"linux/amd64\", \"--tag\", \"trial:tag\", \"/source\"]".to_owned(),
            "inspect-tag:trial:tag".to_owned(),
            "inspect-tag:trial:tag".to_owned(),
            format!("create:[\"create\", \"--name\", \"task\", \"{ID}\", \"sleep\", \"infinity\"]"),
            "start:task".to_owned(),
            "inspect-started:task".to_owned(),
            "agent-and-collection-gap".to_owned(),
            "inspect-tag:trial:tag".to_owned(),
            format!("create:[\"create\", \"--name\", \"verifier\", \"{ID}\", \"sleep\", \"infinity\"]"),
            "start:verifier".to_owned(),
            "inspect-started:verifier".to_owned(),
        ]);
}

#[test]
fn swapped_tag_between_build_and_first_inspection_refuses_before_create() {
    let fake = Fake {
        swap_after_build: true,
        ..Fake::default()
    };
    assert!(matches!(
        freeze(&fake),
        Err(EvalExecutionError::UnsupportedEnforcement(
            "Docker image identity binding"
        ))
    ));
    assert_eq!(fake.calls.borrow().len(), 2, "only build and inspection");
    assert_eq!(fake.calls.borrow().last().unwrap(), "inspect-tag:trial:tag");
}

#[test]
fn swapped_tag_refuses_verifier_before_create() {
    let fake = Fake {
        swap_after_task: true,
        ..Fake::default()
    };
    let evidence = freeze(&fake).unwrap();
    run_role(&fake, &evidence, "task", None).unwrap();
    fake.calls
        .borrow_mut()
        .push("agent-and-collection-gap".to_owned());
    assert!(matches!(
        run_role(&fake, &evidence, "verifier", Some(Duration::from_secs(12))),
        Err(EvalExecutionError::UnsupportedEnforcement(
            "Docker image identity binding"
        ))
    ));
    assert_eq!(fake.calls.borrow().last().unwrap(), "inspect-tag:trial:tag");
    assert!(
        !fake
            .calls
            .borrow()
            .iter()
            .any(|call| call.contains("create:[\"create\", \"--name\", \"verifier\""))
    );
}

#[test]
fn daemon_build_platform_requires_bounded_supported_tuple() {
    for arch in ["amd64", "arm64"] {
        let output = format!("{{\"Os\":\"linux\",\"Arch\":\"{arch}\"}}");
        assert_eq!(
            parse_docker_build_platform(output.as_bytes()).unwrap(),
            ("linux".to_owned(), arch.to_owned())
        );
    }
    for invalid in [
        "{}".to_owned(),
        "{\"Os\":\"linux\",\"Arch\":\"x86_64\"}".to_owned(),
        "{\"Os\":\"linux\",\"Arch\":\"amd64\",\"extra\":1}".to_owned(),
        "{\"Os\":\"windows\",\"Arch\":\"amd64\"}".to_owned(),
        "secret=do-not-disclose".to_owned(),
        "x".repeat(129),
    ] {
        let error = parse_docker_build_platform(invalid.as_bytes()).unwrap_err();
        assert!(matches!(
            error,
            EvalExecutionError::UnsupportedEnforcement(_)
        ));
        assert!(!error.to_string().contains("do-not-disclose"));
    }
}

#[test]
fn bounded_inspection_parsers_reject_malformed_oversized_and_secret_output() {
    let valid = format!("{{\"Id\":\"{ID}\",\"Os\":\"linux\",\"Architecture\":\"amd64\"}}");
    let identity = parse_docker_local_image_inspect(valid.as_bytes()).unwrap();
    assert_eq!(identity.image_id(), ID);
    assert_eq!(identity.os(), "linux");
    assert_eq!(identity.architecture(), "amd64");
    assert_eq!(
        parse_docker_started_image(format!("\"{ID}\"").as_bytes()).unwrap(),
        ID
    );

    for invalid in [
        "{}".to_owned(),
        valid.replace("\"Id\"", "\"Unknown\""),
        valid.replace("\"amd64\"", "\"amd64\",\"Secret\":\"do-not-disclose\""),
        format!(
            "{{\"Id\":\"{}\",\"Os\":\"linux\",\"Architecture\":\"amd64\"}}",
            "a".repeat(300)
        ),
    ] {
        let error = parse_docker_local_image_inspect(invalid.as_bytes()).unwrap_err();
        assert!(!error.to_string().contains("do-not-disclose"));
    }
    for invalid in [
        "null".to_owned(),
        "\"secret=do-not-disclose\"".to_owned(),
        format!("\"{}\"", "a".repeat(300)),
    ] {
        let error = parse_docker_started_image(invalid.as_bytes()).unwrap_err();
        assert!(!error.to_string().contains("do-not-disclose"));
    }
}

#[test]
fn malformed_or_missing_local_image_id_refuses_before_create() {
    for image in [
        "",
        "sha256:",
        "sha256:1234",
        "sha256:zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz",
        "blake3:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    ] {
        let fake = Fake {
            local_image_override: Some(image),
            ..Fake::default()
        };
        assert!(
            matches!(
                freeze(&fake),
                Err(EvalExecutionError::UnsupportedEnforcement(
                    "Docker image identity binding"
                ))
            ),
            "invalid image ID must fail closed"
        );
        assert_eq!(fake.calls.borrow().len(), 2, "only build and inspection");
    }
}

#[test]
fn swapped_tag_refuses_task_before_create() {
    let fake = Fake {
        swap_before_task: true,
        ..Fake::default()
    };
    let evidence = freeze(&fake).unwrap();
    assert!(matches!(
        run_role(&fake, &evidence, "task", None),
        Err(EvalExecutionError::UnsupportedEnforcement(
            "Docker image identity binding"
        ))
    ));
    assert_eq!(fake.calls.borrow().len(), 3, "no create after tag swap");
    assert_eq!(fake.calls.borrow().last().unwrap(), "inspect-tag:trial:tag");
}

#[test]
fn inspection_diagnostic_is_redacted_before_create() {
    let fake = Fake {
        inspection_error: true,
        ..Fake::default()
    };
    let evidence = freeze(&fake).unwrap();
    let error = run_role(&fake, &evidence, "task", None).unwrap_err();
    // A failure that is not the bounded call's refusal variant keeps the
    // unqualified boundary refusal; the provider's message never leaks.
    assert!(matches!(
        error,
        EvalExecutionError::UnsupportedEnforcement("Docker image identity binding")
    ));
    assert!(!error.to_string().contains("do-not-disclose"));
    assert_eq!(
        fake.calls.borrow().len(),
        3,
        "no create after inspection error"
    );
}

#[test]
fn tag_inspection_failure_keeps_its_class_label_before_create() {
    // Every bounded-call failure class on the tag re-inspection wears its
    // own label, never the bare identity-binding refusal.
    for label in [
        "Docker image identity inspection timed out",
        "Docker image identity inspection exited nonzero",
        "Docker image identity inspection exceeded its output bound",
        "Docker image identity inspection could not be spawned, read, or reaped",
    ] {
        let fake = Fake {
            inspection_refusal: Some((1, label)),
            ..Fake::default()
        };
        let evidence = freeze(&fake).unwrap();
        let error = run_role(&fake, &evidence, "task", None).unwrap_err();
        assert!(
            matches!(
                error,
                EvalExecutionError::UnsupportedEnforcement(seen) if seen == label
            ),
            "the {label} class must survive the binding seam"
        );
        assert_eq!(
            fake.calls.borrow().len(),
            3,
            "no create after inspection failure"
        );
        assert_eq!(fake.calls.borrow().last().unwrap(), "inspect-tag:trial:tag");
    }
}

#[test]
fn tag_inspection_failure_keeps_its_class_label_at_freeze() {
    // The build-and-bind path forwards the spawn/reap class label from
    // the first local inspection instead of flattening it.
    let fake = Fake {
        inspection_refusal: Some((
            0,
            "Docker image identity inspection could not be spawned, read, or reaped",
        )),
        ..Fake::default()
    };
    let error = freeze(&fake).unwrap_err();
    assert!(matches!(
        error,
        EvalExecutionError::UnsupportedEnforcement(
            "Docker image identity inspection could not be spawned, read, or reaped"
        )
    ));
    assert_eq!(fake.calls.borrow().len(), 2, "only build and inspection");
}

#[test]
fn started_image_inspection_failure_keeps_its_class_label() {
    // A daemon timeout inspecting the started container reaches the
    // caller as its own class, not as an identity refusal.
    let fake = Fake {
        started_refusal: Some("started Docker container image inspection timed out"),
        ..Fake::default()
    };
    let evidence = freeze(&fake).unwrap();
    let error = run_role(&fake, &evidence, "task", None).unwrap_err();
    assert!(matches!(
        error,
        EvalExecutionError::UnsupportedEnforcement(
            "started Docker container image inspection timed out"
        )
    ));
    assert_eq!(fake.calls.borrow().last().unwrap(), "inspect-started:task");
}

#[test]
fn parse_stage_refusal_keeps_its_boundary_label_before_create() {
    // Well-formed daemon output that the real provider's parse stage
    // refuses (here: an invalid image ID) is an inspection refusal, not
    // an identity mismatch; the seam forwards the parse boundary's base
    // label produced by the real parser.
    let parse_error = parse_docker_local_image_inspect(
        br#"{"Id":"sha256:short","Os":"linux","Architecture":"amd64"}"#,
    )
    .unwrap_err();
    let EvalExecutionError::UnsupportedEnforcement(label) = parse_error else {
        panic!("parse refusals are UnsupportedEnforcement");
    };
    let fake = Fake {
        inspection_refusal: Some((1, label)),
        ..Fake::default()
    };
    let evidence = freeze(&fake).unwrap();
    let error = run_role(&fake, &evidence, "task", None).unwrap_err();
    assert!(matches!(
        error,
        EvalExecutionError::UnsupportedEnforcement("Docker image identity inspection")
    ));
    assert_eq!(fake.calls.borrow().last().unwrap(), "inspect-tag:trial:tag");
}

#[test]
fn started_image_parse_refusal_keeps_its_boundary_label() {
    // Same forwarding for the started-container seam: the real parser's
    // base-label refusal reaches the caller instead of the bare refusal.
    let parse_error = parse_docker_started_image(br#""sha256:short""#).unwrap_err();
    let EvalExecutionError::UnsupportedEnforcement(label) = parse_error else {
        panic!("parse refusals are UnsupportedEnforcement");
    };
    let fake = Fake {
        started_refusal: Some(label),
        ..Fake::default()
    };
    let evidence = freeze(&fake).unwrap();
    let error = run_role(&fake, &evidence, "task", None).unwrap_err();
    assert!(matches!(
        error,
        EvalExecutionError::UnsupportedEnforcement("started Docker container image inspection")
    ));
    assert_eq!(fake.calls.borrow().last().unwrap(), "inspect-started:task");
}

#[test]
fn build_call_refusal_keeps_its_class_label_at_the_build_seam() {
    // A labelled bounded build-call refusal — the parse stage's base
    // label or a provider's fail-closed trait default — reaches the
    // caller as its own class, never the bare identity-binding refusal.
    for label in ["Docker image build identity", "Docker build image ID"] {
        let fake = Fake {
            build_error: Some(FakeBuildError::Refusal(label)),
            ..Fake::default()
        };
        let error = freeze(&fake).unwrap_err();
        assert!(
            matches!(
                error,
                EvalExecutionError::UnsupportedEnforcement(seen) if seen == label
            ),
            "the {label} class must survive the build seam"
        );
        assert_eq!(
            fake.calls.borrow().len(),
            1,
            "no inspection after a failed build"
        );
    }
}

#[test]
fn build_command_failure_keeps_the_build_failure_class_and_diagnostic() {
    // A failed build command stays ProcessFailure so it classifies downstream
    // as EnvironmentBuildFailed, and its bounded provider diagnostic rides the
    // typed error to the provider's classification seam — the classifier owns
    // bounding/redaction into the task-private channel; dropping the evidence
    // here leaves a failed build with no diagnosable record anywhere.
    let fake = Fake {
        build_error: Some(FakeBuildError::ProcessFailure),
        ..Fake::default()
    };
    let error = freeze(&fake).unwrap_err();
    assert!(matches!(
        &error,
        EvalExecutionError::ProcessFailure(message)
            if message.contains("dockerfile parse error")
    ));
    assert_eq!(
        fake.calls.borrow().len(),
        1,
        "no inspection after a failed build"
    );
}

#[test]
fn unlabelled_build_failure_keeps_the_flat_binding_refusal() {
    // A bounded build-call failure outside the labelled refusal classes
    // (host-side spawn/read/reap machinery, an exhausted mid-build
    // deadline, an oversized output) keeps the unqualified boundary
    // refusal.
    let fake = Fake {
        build_error: Some(FakeBuildError::Spawn),
        ..Fake::default()
    };
    assert!(matches!(
        freeze(&fake),
        Err(EvalExecutionError::UnsupportedEnforcement(
            "Docker image identity binding"
        ))
    ));
    assert_eq!(
        fake.calls.borrow().len(),
        1,
        "no inspection after a failed build"
    );
}

#[test]
fn exhausted_inspection_budget_wears_the_timeout_label_before_create() {
    // A caller budget that is already exhausted reports the bounded
    // inspection's own timeout class — the same label the real provider
    // returns for a zero deadline — never the identity refusal, and the
    // provider is not even called.
    let fake = Fake::default();
    let evidence = freeze(&fake).unwrap();
    let calls_before = fake.calls.borrow().len();
    let error = evidence
        .image_id_for_create(&fake, Duration::ZERO)
        .unwrap_err();
    assert!(matches!(
        error,
        EvalExecutionError::UnsupportedEnforcement("Docker image identity inspection timed out")
    ));
    assert_eq!(fake.calls.borrow().len(), calls_before, "no inspection ran");
}

#[test]
fn exhausted_started_budget_wears_the_timeout_label() {
    // Same exhausted-budget class at the started-container seam.
    let fake = Fake::default();
    let evidence = freeze(&fake).unwrap();
    let calls_before = fake.calls.borrow().len();
    let error = evidence
        .verify_started(&fake, "task", Duration::ZERO)
        .unwrap_err();
    assert!(matches!(
        error,
        EvalExecutionError::UnsupportedEnforcement(
            "started Docker container image inspection timed out"
        )
    ));
    assert_eq!(fake.calls.borrow().len(), calls_before, "no inspection ran");
}

#[test]
fn empty_started_container_keeps_the_binding_refusal() {
    // The request-refusal arm of the guard keeps its shape: an empty
    // container name is the boundary refusal, not a budget signal.
    let fake = Fake::default();
    let evidence = freeze(&fake).unwrap();
    let calls_before = fake.calls.borrow().len();
    let error = evidence
        .verify_started(&fake, "", Duration::from_secs(5))
        .unwrap_err();
    assert!(matches!(
        error,
        EvalExecutionError::UnsupportedEnforcement("Docker image identity binding")
    ));
    assert_eq!(fake.calls.borrow().len(), calls_before, "no inspection ran");
}

#[test]
fn started_image_mismatch_refuses_before_verifier_or_work() {
    let fake = Fake {
        wrong_started_image: true,
        ..Fake::default()
    };
    let evidence = freeze(&fake).unwrap();
    assert!(matches!(
        run_role(&fake, &evidence, "task", None),
        Err(EvalExecutionError::UnsupportedEnforcement(
            "Docker image identity binding"
        ))
    ));
    assert_eq!(fake.calls.borrow().last().unwrap(), "inspect-started:task");
}

#[test]
fn inspected_platform_mismatch_refuses_before_create() {
    let fake = Fake {
        wrong_platform: true,
        ..Fake::default()
    };
    assert!(matches!(
        freeze(&fake),
        Err(EvalExecutionError::UnsupportedEnforcement(
            "Docker image identity binding"
        ))
    ));
    assert_eq!(fake.calls.borrow().last().unwrap(), "inspect-tag:trial:tag");
}

#[test]
fn mismatched_build_tag_refuses_before_build() {
    let fake = Fake::default();
    let result = freeze_docker_image_identity(
        &fake,
        &DockerBuildRequest::new(["build", "--tag", "external:tag", "/source"]),
        "trial:tag",
        &ArtifactDigest::from_bytes(b"source"),
        "linux",
        "amd64",
    );
    assert!(matches!(
        result,
        Err(EvalExecutionError::UnsupportedEnforcement(
            "Docker image identity binding"
        ))
    ));
    assert!(fake.calls.borrow().is_empty());
}

#[test]
fn unimplemented_inspection_fails_closed_after_build() {
    struct NoInspection(Fake);
    impl DockerRuntime for NoInspection {
        fn capabilities(&self) -> ProviderCapabilities {
            self.0.capabilities()
        }
        fn build(&self, request: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
            self.0.build(request)
        }
        fn build_image_id(
            &self,
            request: &DockerBuildRequest,
        ) -> Result<String, EvalExecutionError> {
            self.0.build_image_id(request)
        }
        fn create(&self, _: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
            panic!("no create without inspection")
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
    }
    let provider = NoInspection(Fake::default());
    let result = freeze(&provider);
    // A provider that leaves the inspection at its trait default fails
    // closed with that default's own static label, which the binding seam
    // forwards like any other UnsupportedEnforcement class label.
    assert!(matches!(
        result,
        Err(EvalExecutionError::UnsupportedEnforcement(
            "local Docker image identity inspection"
        ))
    ));
    assert_eq!(provider.0.calls.borrow().len(), 1);
}
