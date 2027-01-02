// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exercise the same source inventory used by the `aiperf` build script that
//! stamps the distributed-join executable identity.

#[path = "../../build_support.rs"]
mod build_support;

/// The stamp this package's build script generated for this exact Cargo invocation.
mod generated {
    include!(concat!(env!("OUT_DIR"), "/aiperf_build_identity.rs"));
}

fn owning_fixture() -> (tempfile::TempDir, std::path::PathBuf) {
    let root = tempfile::Builder::new()
        .prefix("owning source with spaces ")
        .tempdir_in(std::env::temp_dir().canonicalize().expect("temporary base"))
        .expect("source tree");
    let caller = root.path().join("crates/aiperf");
    std::fs::create_dir_all(&caller).expect("caller");
    std::fs::create_dir(root.path().join("contracts")).expect("contracts");
    std::fs::write(
        root.path().join("Cargo.toml"),
        "[workspace]\nmembers = [\"crates/aiperf\"]\n",
    )
    .expect("workspace manifest");
    std::fs::write(root.path().join("Cargo.lock"), "version = 4\n").expect("lock");
    std::fs::write(caller.join("Cargo.toml"), "[package]\nname = \"aiperf\"\n")
        .expect("caller manifest");
    (root, caller)
}

fn validate(
    root: &std::path::Path,
    caller: &std::path::Path,
) -> std::io::Result<std::path::PathBuf> {
    build_support::owning_source_root(root.as_os_str(), caller)
}

#[test]
fn explicit_owning_root_accepts_gitless_relocation_and_spaces() {
    for _ in 0..2 {
        let (root, caller) = owning_fixture();
        assert_eq!(
            validate(root.path(), &caller).expect("owning root"),
            root.path().canonicalize().expect("root")
        );
    }
}

#[test]
fn absent_root_selects_unavailable_stamps_without_discovery() {
    let (_root, caller) = owning_fixture();
    let stamps = build_support::source_stamps(None, &caller).expect("absent root is not an error");
    assert_eq!(stamps.source, [0; 32]);
    assert_eq!(stamps.lockfile, [0; 32]);
    assert_eq!(stamps.provenance, "unavailable");
    assert_eq!(stamps.warnings.len(), 1);
    assert!(stamps.watched.is_empty());
}

#[test]
fn supplied_root_errors_never_become_unavailable_stamps() {
    let (root, caller) = owning_fixture();
    for invalid in [std::ffi::OsStr::new(""), std::ffi::OsStr::new(".")] {
        assert!(build_support::source_stamps(Some(invalid), &caller).is_err());
    }
    let missing = root.path().join("missing");
    assert!(build_support::source_stamps(Some(missing.as_os_str()), &caller).is_err());
    let (foreign, _) = owning_fixture();
    assert!(build_support::source_stamps(Some(foreign.path().as_os_str()), &caller).is_err());
}

#[test]
fn owning_root_selects_recognized_stamps_and_watches() {
    let (root, caller) = owning_fixture();
    let stamps =
        build_support::source_stamps(Some(root.path().as_os_str()), &caller).expect("owning root");
    assert_eq!(stamps.provenance, "workspace_source_inventory_v1");
    assert_ne!(stamps.source, [0; 32]);
    assert_ne!(stamps.lockfile, [0; 32]);
    assert!(stamps.warnings.is_empty());
    let canonical = root.path().canonicalize().expect("root");
    let packages =
        build_support::shipped_packages(&canonical, std::path::Path::new("crates/aiperf"))
            .expect("shipped closure");
    assert_eq!(packages, [std::path::PathBuf::from("crates/aiperf")]);
    let inventory = build_support::inventory(&canonical, std::path::Path::new("crates/aiperf"))
        .expect("inventory");
    assert_eq!(
        stamps.watched,
        build_support::watched_paths(&canonical, &inventory.watched)
    );
}

#[test]
fn malformed_and_foreign_roots_fail_without_discovery() {
    let (root, caller) = owning_fixture();
    for invalid in [
        "",
        ".",
        "../tree",
        "missing\nroot",
        "missing\rroot",
        "missing\0root",
        "missing\troot",
    ] {
        let error = validate(std::path::Path::new(invalid), &caller).expect_err("invalid root");
        assert!(!error.to_string().chars().any(char::is_control));
    }
    for invalid in [
        "missing\nroot",
        "missing\rroot",
        "missing\0root",
        "missing\troot",
    ] {
        let error = validate(&root.path().join(invalid), &caller).expect_err("control character");
        assert!(!error.to_string().chars().any(char::is_control));
    }
    assert!(validate(&root.path().join("missing"), &caller).is_err());
    assert!(validate(&root.path().join("crates/../"), &caller).is_err());
    let (foreign, foreign_caller) = owning_fixture();
    assert!(validate(foreign.path(), &caller).is_err());
    assert!(validate(root.path(), &foreign_caller).is_err());
    // A nested workspace cannot cause an ancestor search to recover the root.
    std::fs::write(caller.join("Cargo.toml"), "[workspace]\n").expect("nested workspace");
    assert!(validate(&caller, &caller).is_err());
}

#[test]
fn exact_package_membership_is_required() {
    let invalid = [
        "# [workspace]\n",
        "[workspace\n",
        "[workspace]\nmembers = []\n",
        "[workspace]\nmembers = [\"crates/*\"]\n",
        "[workspace]\nmembers = [\"crates/other\"]\n",
        "[workspace]\nmembers = [\"crates/../crates/aiperf\"]\n",
        "[workspace]\nmembers = [\"/crates/aiperf\"]\n",
        "[workspace]\nmembers = [\"crates/aiperf/\"]\n",
    ];
    for manifest in invalid {
        let (root, caller) = owning_fixture();
        std::fs::write(root.path().join("Cargo.toml"), manifest).expect("invalid manifest");
        assert!(validate(root.path(), &caller).is_err(), "{manifest}");
    }
    let (root, caller) = owning_fixture();
    std::fs::write(caller.join("Cargo.toml"), "[package]\nname = \"foreign\"\n")
        .expect("wrong package");
    assert!(validate(root.path(), &caller).is_err());
}

#[test]
fn required_entries_must_exist_with_the_exact_kind() {
    for entry in [
        "Cargo.toml",
        "Cargo.lock",
        "crates",
        "contracts",
        "crates/aiperf/Cargo.toml",
    ] {
        for wrong_kind in [false, true] {
            let (root, caller) = owning_fixture();
            let path = root.path().join(entry);
            if path.is_dir() {
                std::fs::remove_dir_all(&path).expect("remove directory");
                if wrong_kind {
                    std::fs::write(&path, "not a directory").expect("wrong kind");
                }
            } else {
                std::fs::remove_file(&path).expect("remove file");
                if wrong_kind {
                    std::fs::create_dir(&path).expect("wrong kind");
                }
            }
            assert!(
                validate(root.path(), &caller).is_err(),
                "{entry}, wrong kind: {wrong_kind}"
            );
        }
    }
}

#[cfg(unix)]
#[test]
fn root_required_entry_and_caller_symlink_routes_are_rejected() {
    use std::os::unix::fs::symlink;
    let (root, caller) = owning_fixture();
    let aliases = tempfile::tempdir().expect("aliases");
    let alias = aliases.path().join("root");
    symlink(root.path(), &alias).expect("root alias");
    assert!(validate(&alias, &caller).is_err());
    assert!(validate(root.path(), &alias.join("crates/aiperf")).is_err());
    for entry in [
        "Cargo.toml",
        "Cargo.lock",
        "crates",
        "contracts",
        "crates/aiperf",
        "crates/aiperf/Cargo.toml",
    ] {
        let (root, caller) = owning_fixture();
        let path = root.path().join(entry);
        let target = aliases.path().join(entry.replace('/', "-"));
        std::fs::rename(&path, &target).expect("move target");
        symlink(&target, &path).expect("entry alias");
        assert!(validate(root.path(), &caller).is_err(), "{entry}");
    }
}

#[cfg(unix)]
#[test]
fn non_utf8_roots_and_source_paths_cannot_be_recognized() {
    use std::os::unix::ffi::OsStrExt;
    let (root, caller) = owning_fixture();
    let name = std::ffi::OsStr::from_bytes(b"invalid-\xff.rs");
    std::fs::write(caller.join(name), "source").expect("non UTF-8 source");
    assert!(build_support::inventory(root.path(), std::path::Path::new("crates/aiperf")).is_err());
    assert!(validate(&root.path().join(name), &caller).is_err());
}

/// The real workspace's stamped set: every package the `aiperf` binary can link
/// (each optional dependency included), and none that only its tests use.
#[test]
fn real_workspace_stamps_exactly_the_shipped_closure() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root");
    let packages = build_support::shipped_packages(&root, std::path::Path::new("crates/aiperf"))
        .expect("shipped closure");
    let packages: Vec<String> = packages
        .iter()
        .map(|package| package.to_str().expect("UTF-8").replace('\\', "/"))
        .collect();
    assert_eq!(
        packages,
        [
            "crates/aiperf",
            "crates/core",
            "crates/engine",
            "crates/eval",
            "crates/kube",
            "crates/macros",
            "crates/results",
            "crates/workloads",
            "tests/fixtures/declaration-extension",
        ]
    );
    // The real workspace gets a normal identity: no shipped source or target
    // root reaches the two dev-only packages, which are left out of the walk.
    let inventory = build_support::inventory(&root, std::path::Path::new("crates/aiperf"))
        .expect("real workspace inventory");
    assert_eq!(
        inventory.dev_only,
        [
            std::path::PathBuf::from("crates/mock-server"),
            std::path::PathBuf::from("crates/test-support"),
        ]
    );
    assert_ne!(inventory.source, [0; 32]);
}

#[test]
fn embedded_identity_matches_the_actual_cargo_feature_configuration() {
    // These cfgs come from this package's resolved Cargo invocation, not a
    // hand-authored mock profile. Cross-invocation admission is a separate proof.
    // The list is every `aiperf` feature; optional dependencies are all named
    // through `dep:`, so Cargo creates no implicit feature for them.
    let features = [
        (cfg!(feature = "alloc-probe"), "ALLOC_PROBE"),
        (cfg!(feature = "amdsmi"), "AMDSMI"),
        (cfg!(feature = "bench-support"), "BENCH_SUPPORT"),
        (
            cfg!(feature = "declaration-retention-fixture"),
            "DECLARATION_RETENTION_FIXTURE",
        ),
        (cfg!(feature = "default"), "DEFAULT"),
        (cfg!(feature = "distributed"), "DISTRIBUTED"),
        (cfg!(feature = "eval"), "EVAL"),
        (cfg!(feature = "eval-kubernetes"), "EVAL_KUBERNETES"),
        (
            cfg!(feature = "fake-container-runtime"),
            "FAKE_CONTAINER_RUNTIME",
        ),
        (cfg!(feature = "full"), "FULL"),
        (cfg!(feature = "grpc"), "GRPC"),
        (cfg!(feature = "kube"), "KUBE"),
        (cfg!(feature = "nvml"), "NVML"),
        (cfg!(feature = "remote-datasets"), "REMOTE_DATASETS"),
        (
            cfg!(feature = "server-metrics-storage"),
            "SERVER_METRICS_STORAGE",
        ),
        (cfg!(feature = "streaming"), "STREAMING"),
        (cfg!(feature = "streaming-s3"), "STREAMING_S3"),
        (cfg!(feature = "test-util"), "TEST_UTIL"),
        (cfg!(feature = "websocket"), "WEBSOCKET"),
    ]
    .into_iter()
    .filter(|(enabled, _)| *enabled)
    .map(|(_, name)| name.to_owned())
    .collect();
    assert_eq!(
        generated::BUILD_FEATURES,
        build_support::feature_identity(env!("CARGO_PKG_VERSION"), features)
    );
    assert_eq!(
        generated::BUILD_SOURCE_PROVENANCE,
        "workspace_source_inventory_v1"
    );
    assert_ne!(generated::BUILD_SOURCE_TREE, [0; 32]);
    assert_ne!(generated::BUILD_LOCKFILE, [0; 32]);
}

#[test]
fn every_aiperf_feature_is_covered_by_the_feature_identity_proof() {
    let manifest: toml::Value =
        std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml"))
            .expect("aiperf manifest")
            .parse()
            .expect("aiperf manifest TOML");
    let source = include_str!("build_identity.rs");
    for name in manifest["features"].as_table().expect("features").keys() {
        assert!(
            source.contains(&format!("cfg!(feature = \"{name}\")")),
            "feature identity proof omits `{name}`"
        );
    }
}
