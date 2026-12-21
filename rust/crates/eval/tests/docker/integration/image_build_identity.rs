// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Build-identity tests against a shimmed Docker CLI on PATH.

use crate::execution::contracts::execution::{DockerBuildRequest, DockerRuntime};
use aiperf_core::clock::RealClock;
use aiperf_eval::docker::DockerCliRuntime;
use std::time::Duration;

use crate::docker_integration::process_fixture::write_executable_shim;

/// The shimmed CLI answers `image inspect` with a same-platform local
/// identity (a tag that "already exists") and `build --quiet` with a
/// DIFFERENT built ID, logging every subcommand to `$AIPERF_TEST_SHIM_LOG`.
#[cfg(unix)]
const BUILD_SHIM: &str = "#!/bin/sh
printf '%s\\n' \"$1\" >> \"$AIPERF_TEST_SHIM_LOG\"
if [ \"$1\" = \"build\" ]; then
  printf 'sha256:%s\\n' 'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb'
  exit 0
fi
if [ \"$1\" = \"image\" ]; then
  printf '%s\\n' '{\"Id\":\"sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\",\"Os\":\"linux\",\"Architecture\":\"amd64\"}'
  exit 0
fi
exit 1
";

/// A pre-existing local image behind the content-addressed tag is NEVER
/// adopted: provenance comes from building, so the build must run and its
/// real result must be returned even though `image inspect` would have
/// answered a matching-platform identity.
#[cfg(unix)]
#[test]
fn a_pre_existing_local_tag_never_skips_the_content_build() {
    // The PATH override is process-global, so the build runs in a child. The
    // shim dir PREPENDS the inherited PATH so the shim publisher's own `cat`
    // still resolves when the child re-enters this body.
    let temporary = tempfile::tempdir().expect("create shim root");
    let bin = temporary.path().join("bin");
    std::fs::create_dir(&bin).expect("create shim bin");
    write_executable_shim(&bin.join("docker"), BUILD_SHIM);
    let log = temporary.path().join("invocations");
    let inherited = std::env::var_os("PATH").unwrap_or_default();
    let child_path = format!("{}:{}", bin.display(), inherited.to_string_lossy());
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(a_pre_existing_local_tag_never_skips_the_content_build)
        ),
        &[
            ("PATH", Some(child_path.as_str())),
            ("AIPERF_TEST_SHIM_LOG", log.to_str()),
        ],
    ) {
        let invocations = std::fs::read_to_string(&log).expect("shim invocation log");
        assert!(
            invocations.lines().any(|line| line == "build"),
            "the content-addressed build must run even with the tag present: {invocations:?}"
        );
        return;
    }
    let runtime = DockerCliRuntime::agent_environment_runtime(RealClock::new());
    let request = DockerBuildRequest::new([
        "build".to_owned(),
        "--platform".to_owned(),
        "linux/amd64".to_owned(),
        "--tag".to_owned(),
        format!("aiperf-eval-task:{}", "1".repeat(64)),
        "/context".to_owned(),
    ])
    .with_deadline(Duration::from_secs(30));
    let built = runtime
        .build_image_id(&request)
        .expect("shimmed build succeeds");
    assert_eq!(
        built,
        format!("sha256:{}", "b".repeat(64)),
        "the real build result is returned, not the pre-existing tag's image"
    );
}
