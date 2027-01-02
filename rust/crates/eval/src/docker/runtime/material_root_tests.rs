// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use std::os::unix::fs::PermissionsExt;

#[test]
fn default_tempdir_ignores_the_override_contract() {
    let directory = trial_tempdir_in(None, "aiperf-test-").unwrap();
    assert!(directory.path().is_dir());
}

#[test]
fn valid_override_root_hosts_the_attempt_directory() {
    let parent = tempfile::tempdir().unwrap();
    let root = parent.path().join("material");
    std::fs::create_dir(&root).unwrap();
    std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700)).unwrap();
    let directory = trial_tempdir_in(Some(&root), "aiperf-test-").unwrap();
    assert_eq!(
        directory.path().parent(),
        Some(std::fs::canonicalize(&root).unwrap().as_path())
    );
}

#[test]
fn trial_directories_are_symlink_free_for_bind_source_checks() {
    let directory = trial_tempdir_in(None, "aiperf-test-").unwrap();
    assert_eq!(
        std::fs::canonicalize(directory.path()).unwrap(),
        directory.path()
    );
    // A symlinked ancestor (macOS `/var`, `/tmp`) resolves; the root itself
    // must still be a real directory.
    let parent = tempfile::tempdir().unwrap();
    let real = parent.path().join("real");
    std::fs::create_dir(&real).unwrap();
    let root = real.join("material");
    std::fs::create_dir(&root).unwrap();
    std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700)).unwrap();
    let link = parent.path().join("link");
    std::os::unix::fs::symlink(&real, &link).unwrap();
    let directory = trial_tempdir_in(Some(&link.join("material")), "aiperf-test-").unwrap();
    assert_eq!(
        directory.path().parent(),
        Some(std::fs::canonicalize(&root).unwrap().as_path())
    );
}

#[test]
fn override_root_validation_is_fail_closed() {
    let parent = tempfile::tempdir().unwrap();

    let relative = Path::new("relative-material-root");
    assert!(trial_tempdir_in(Some(relative), "aiperf-test-").is_err());

    let missing = parent.path().join("missing");
    assert!(trial_tempdir_in(Some(&missing), "aiperf-test-").is_err());

    let real = parent.path().join("real");
    std::fs::create_dir(&real).unwrap();
    std::fs::set_permissions(&real, std::fs::Permissions::from_mode(0o700)).unwrap();
    let link = parent.path().join("link");
    std::os::unix::fs::symlink(&real, &link).unwrap();
    assert!(trial_tempdir_in(Some(&link), "aiperf-test-").is_err());

    let shared = parent.path().join("shared");
    std::fs::create_dir(&shared).unwrap();
    std::fs::set_permissions(&shared, std::fs::Permissions::from_mode(0o750)).unwrap();
    assert!(trial_tempdir_in(Some(&shared), "aiperf-test-").is_err());
}

#[test]
fn invisible_bind_source_refusal_names_the_material_root() {
    let daemon = "Error response from daemon: invalid mount \
                      config for type \"bind\": bind source path does not exist: /tmp/.tmpX/work";
    let classified =
        classify_invisible_bind_source(EvalExecutionError::ProcessFailure(daemon.to_owned()));
    let EvalExecutionError::Materialization(reason) = classified else {
        panic!("an invisible bind source is a materialization failure: {classified:?}");
    };
    assert!(reason.contains(MATERIAL_ROOT_ENV), "{reason}");
    assert!(reason.contains("/tmp/.tmpX/work"), "{reason}");

    for unrelated in [
        EvalExecutionError::ProcessFailure("docker create: no such image".to_owned()),
        EvalExecutionError::UnsupportedEnforcement("immutable command authority staging"),
    ] {
        let expected = unrelated.to_string();
        assert_eq!(
            classify_invisible_bind_source(unrelated).to_string(),
            expected
        );
    }
}

#[test]
fn daemon_bind_sources_translate_only_docker_desktop_vm_paths_on_macos() {
    let host = Path::new("/private/var/folders/x/T/trial");
    assert!(daemon_bind_source_is(
        Some("/private/var/folders/x/T/trial"),
        host
    ));
    assert!(!daemon_bind_source_is(None, host));
    assert!(!daemon_bind_source_is(
        Some("/private/var/folders/x/T/other"),
        host
    ));
    // Docker Desktop for Mac reports sources under its `/host_mnt` VM share;
    // no other host translates them.
    assert_eq!(
        daemon_bind_source_is(Some("/host_mnt/private/var/folders/x/T/trial"), host),
        cfg!(target_os = "macos")
    );
    // A lookalike component and the bare share root never translate.
    for unchanged in ["/host_mntx/trial", "/host_mnt", "/data/host_mnt/trial"] {
        assert_eq!(
            daemon_bind_source_host_path(Path::new(unchanged)),
            Path::new(unchanged)
        );
    }
}
