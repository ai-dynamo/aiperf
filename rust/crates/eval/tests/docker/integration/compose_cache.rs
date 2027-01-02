// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Production query entrypoint over one bounded local executable, without a daemon.

use crate::model::wire::execution_error::EvalExecutionError;
use aiperf_core::clock::cancellation::RunCancellation;
use aiperf_eval::docker::{
    DockerCliRuntime,
    process_probe::{Observation, host_main_image_reference},
};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::PathBuf,
    time::Duration,
};

/// Drive the full production preparation entrypoint, including the private
/// config helper and the build/pull closure, against an isolated Docker shim.
#[test]
fn compose_preparation_preserves_build_diagnostics_and_names_pull_failures() {
    use crate::execution::contracts::execution::{DockerComposeImageRequest, DockerRuntime};
    use crate::model::report::vocabulary::CauseCode;
    use crate::model::wire::plan::{
        ComposeProjectPlan, ComposeServiceName, EnvironmentPlan, ImageSource, NetworkPolicy,
    };

    let temporary = tempfile::tempdir().unwrap();
    let docker = temporary.path().join("docker");
    fs::write(
        &docker,
        r#"#!/bin/sh
printf '%s\n' "$*" >> "$0.calls"
case "$1" in
  image)
    printf '%s\n' '{"Id":"sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","Os":"linux","Architecture":"amd64","Variant":null}'
    ;;
  create|start|rm) exit 0 ;;
  cp)
    case "$2" in
      --archive) /bin/cat > /dev/null ;;
      *) /bin/cat "$0.tar" ;;
    esac
    ;;
  exec)
    case " $* " in
      *' /bin/mkdir '*) exit 0 ;;
      *aiperf-compose-environment-export.json*)
        printf '%s\n' '{"services":{"aiperf-private-environment-export":{"environment":{}}}}'
        ;;
      *) /bin/cat "$0.config" ;;
    esac
    ;;
  compose)
    case " $* " in
      *' --policy never '*) exit 0 ;;
      *' build '*) /bin/cat "$0.stderr" >&2; exit 17 ;;
      *' pull '*) printf '%s\n' 'registry image not found' >&2; exit 18 ;;
      *) exit 95 ;;
    esac
    ;;
  *) exit 96 ;;
esac
"#,
    )
    .unwrap();
    fs::set_permissions(&docker, fs::Permissions::from_mode(0o700)).unwrap();
    let path = temporary.path().to_str().unwrap();
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(compose_preparation_preserves_build_diagnostics_and_names_pull_failures)
        ),
        &[
            ("PATH", Some(path)),
            ("AIPERF_COMPOSE_PREPARATION_ROOT", Some(path)),
        ],
    ) {
        return;
    }
    let root = PathBuf::from(std::env::var_os("AIPERF_COMPOSE_PREPARATION_ROOT").unwrap());
    let context = root.join("source/environment");
    fs::create_dir_all(&context).unwrap();
    let document = b"services: {main: {image: fixture-main}}\n";
    fs::write(context.join("docker-compose.yaml"), document).unwrap();
    fs::write(context.join("Dockerfile"), "FROM scratch\nRUN false\n").unwrap();
    // Empty valid tar: the helper acquired no remote include material.
    fs::write(root.join("docker.tar"), [0_u8; 1024]).unwrap();
    // Long progress output followed by the failure summary: the build path
    // must keep the TAIL, so a head-only capture would retain only progress and
    // lose the failure evidence entirely.
    let mut stderr = String::new();
    for line in 0..400 {
        stderr.push_str(&format!("progress line {line}: still building\n"));
    }
    stderr.push_str("Dockerfile line 7 failed\nAuthorization: Bearer COMPOSE_PRIVATE_TOKEN\n");
    fs::write(root.join("docker.stderr"), stderr).unwrap();
    let project = ComposeProjectPlan {
        definition_path: "environment/docker-compose.yaml".into(),
        services: BTreeSet::from([ComposeServiceName::main()]),
        build_timeout: Duration::from_secs(30),
        startup_timeout: None,
    };
    let environment = EnvironmentPlan {
        image_source: ImageSource::prebuilt("fixture-main".into()).unwrap(),
        resources: None,
        accelerators: Default::default(),
        mcp_servers: vec![],
        skills_dir: None,
        workdir: None,
        user: None,
        env: BTreeMap::new(),
        network: NetworkPolicy::no_network(),
        healthcheck: None,
    };
    let runtime = DockerCliRuntime::agent_environment_runtime(aiperf_core::clock::RealClock::new());
    for use_prebuilt in [false, true] {
        let mut config = serde_json::json!({"services":{"main":{
            "image":"fixture-main", "pull_policy":"always"
        }}});
        if !use_prebuilt {
            config["services"]["main"]["build"] = serde_json::json!({
                "context":"/__aiperf_compose/source/environment"
            });
        }
        fs::write(
            root.join("docker.config"),
            serde_json::to_vec(&config).unwrap(),
        )
        .unwrap();
        let result = runtime.prepare_compose_main_image(&DockerComposeImageRequest {
            context: &context,
            source_root: &root.join("source"),
            project: &project,
            compose_document: document,
            environment: &environment,
            readiness_environment: &BTreeMap::new(),
            tag: "fixture-main",
            use_prebuilt,
            allow_helper_pull: false,
            build_network: "none",
        });
        let error = match result {
            Ok(_) => panic!("the failing compose command must not prepare an image"),
            Err(error) => error,
        };
        if use_prebuilt {
            assert!(error.to_string().contains("image pull failed"), "{error}");
            assert!(!error.to_string().contains("build failed"), "{error}");
        } else {
            assert_eq!(
                error.classified_trial_cause(),
                Some(CauseCode::EnvironmentBuildFailed)
            );
            assert!(!format!("{error:?}").contains("Dockerfile line 7"));
            let EvalExecutionError::ClassifiedTrial(failure) = error else {
                panic!("build must produce a classified failure");
            };
            let diagnostic = failure.task_private_diagnostic().expect("retained stderr");
            assert!(
                diagnostic.contains("Dockerfile line 7 failed"),
                "{diagnostic}"
            );
            assert!(
                diagnostic.starts_with("<truncated>"),
                "a long build stream must be tail-cut: {diagnostic}"
            );
            assert!(
                !diagnostic.contains("progress line 0:"),
                "the failure summary must displace the leading progress: {diagnostic}"
            );
            assert!(
                !diagnostic.contains("COMPOSE_PRIVATE_TOKEN"),
                "{diagnostic}"
            );
            assert!(diagnostic.len() <= 4096);
        }
    }
    let calls = fs::read_to_string(root.join("docker.calls")).unwrap();
    assert!(
        calls.lines().any(|line| line.ends_with(" build")),
        "{calls}"
    );
    assert!(
        calls
            .lines()
            .any(|line| line.ends_with(" pull --policy always -- main")),
        "{calls}"
    );
}

const MAX_DOCKER_COMMAND_OUTPUT_BYTES: usize = 1024 * 1024;
use std::os::unix::fs::PermissionsExt;

#[test]
fn real_cache_query_keeps_full_private_streams_argv_projection_and_control_failures() {
    let temporary = tempfile::tempdir().unwrap();
    let docker = temporary.path().join("docker");
    fs::write(
        &docker,
        r#"#!/bin/sh
printf 'spawn\n' >> "$0.calls"
printf '%s\n' "$@" > "$0.argv"
printf '%s\n' "${DOCKER_DEFAULT_PLATFORM-unset}" "${COMPOSE_COMPATIBILITY-unset}" > "$0.environment"
previous=''
for arg do
  if [ "$previous" = '--file' ]; then /bin/cp "$arg" "$0.input" || exit 93; fi
  previous="$arg"
done
/bin/cat "$0.stderr" >&2
case "$(/bin/cat "$0.mode")" in nonzero) exit 17 ;; esac
"#,
    )
    .unwrap();
    fs::set_permissions(&docker, fs::Permissions::from_mode(0o700)).unwrap();
    let path = temporary.path().to_str().unwrap();
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(
                real_cache_query_keeps_full_private_streams_argv_projection_and_control_failures
            )
        ),
        &[
            ("PATH", Some(path)),
            ("AIPERF_CACHE_QUERY_ROOT", Some(path)),
            ("COMPOSE_COMPATIBILITY", Some("1")),
        ],
    ) {
        return;
    }
    let root = PathBuf::from(std::env::var_os("AIPERF_CACHE_QUERY_ROOT").unwrap());
    let runtime = DockerCliRuntime::agent_environment_runtime(aiperf_core::clock::RealClock::new());
    let config = serde_json::json!({"name":"helper-authored-name", "services":{
        "main":{"build":{"context":"."},"platform":"linux/amd64/v2","labels":{"private":"$literal"},"environment":{"COMPOSE_COMPATIBILITY":"1"}},
        "peer":{"image":"fixture-main"}
    }});
    let original = config.clone();
    let environment = BTreeMap::from([
        ("DOCKER_DEFAULT_PLATFORM".into(), "linux/arm64".into()),
        ("COMPOSE_COMPATIBILITY".into(), "1".into()),
    ]);
    let reference = host_main_image_reference(&config, "fixture").unwrap();
    assert_eq!(reference, "fixture-main");
    assert_ne!(reference, "fixture_main");
    let prefix = "{\"id\":\"main\",\"text\":\"Skipped\"}\n".repeat(200);
    let valid = format!(
        "{prefix}{}\n",
        serde_json::json!({
            "level":"debug", "msg":"local image fixture-main doesn't match expected platform linux/amd64/v2", "time":"2026-10-20T00:00:00Z"
        })
    );
    assert!(
        valid.len() > 4096,
        "diagnostic prefix cannot contain this observation"
    );
    fs::write(root.join("docker.mode"), "success").unwrap();
    fs::write(root.join("docker.stderr"), valid.as_bytes()).unwrap();
    let observation = runtime
        .observe_compose_cache_for_probe(
            &config,
            "fixture",
            &root,
            &environment,
            Duration::from_secs(5),
        )
        .unwrap();
    let Observation::Invalidated(keys) = observation else {
        panic!("complete private stderr was not decoded");
    };
    assert_eq!(keys, BTreeSet::from([reference.clone()]));
    assert_eq!(config, original);
    let argv = fs::read_to_string(root.join("docker.argv")).unwrap();
    assert!(argv.starts_with("compose\n--project-name\nfixture\n"));
    assert!(argv.ends_with("--verbose\n--ansi\nnever\n--progress\njson\npull\n--policy\nnever\n"));
    assert!(!argv.contains("--compatibility"));
    assert_eq!(
        fs::read_to_string(root.join("docker.environment")).unwrap(),
        "linux/arm64\nunset\n"
    );
    let projected: Value =
        serde_json::from_slice(&fs::read(root.join("docker.input")).unwrap()).unwrap();
    assert_eq!(projected["services"]["main"]["image"], "fixture-main");
    assert_eq!(
        projected["services"]["main"]["labels"]["private"],
        "$$literal"
    );
    assert!(projected["services"]["peer"].get("platform").is_none());
    for (mode, stderr) in [
        ("nonzero", valid.into_bytes()),
        ("success", b"malformed private diagnostic\n".to_vec()),
        ("success", vec![b'x'; MAX_DOCKER_COMMAND_OUTPUT_BYTES + 1]),
    ] {
        fs::write(root.join("docker.mode"), mode).unwrap();
        fs::write(root.join("docker.stderr"), stderr).unwrap();
        assert!(matches!(
            runtime
                .observe_compose_cache_for_probe(
                    &config,
                    "fixture",
                    &root,
                    &environment,
                    Duration::from_secs(5)
                )
                .unwrap(),
            Observation::Unproven
        ));
    }
    let before = fs::read(root.join("docker.calls")).unwrap();
    assert_eq!(before, b"spawn\nspawn\nspawn\nspawn\n");
    assert!(matches!(
        runtime.observe_compose_cache_for_probe(
            &config,
            "fixture",
            &root,
            &environment,
            Duration::ZERO,
        ),
        Err(EvalExecutionError::Timeout { .. })
    ));
    assert_eq!(
        fs::read(root.join("docker.calls")).unwrap(),
        before,
        "expired budget must not spawn or refresh"
    );
    let cancellation = RunCancellation::new();
    cancellation.cancel();
    let cancelled = runtime.with_cancellation(Some(cancellation));
    assert!(matches!(
        cancelled.observe_compose_cache_for_probe(
            &config,
            "fixture",
            &root,
            &environment,
            Duration::from_secs(5)
        ),
        Err(EvalExecutionError::Cancelled)
    ));
    assert_eq!(
        fs::read(root.join("docker.calls")).unwrap(),
        before,
        "cancelled query must not spawn"
    );
}
