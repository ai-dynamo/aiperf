// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Contract tests for the pinned Inspect AI terminal_v1 task package.

use std::{fs, path::Path};

use aiperf_eval::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};

fn fixture() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/inspect_terminal_v1"
    ))
}

#[test]
fn inspect_adapter_package_pins_real_inspect_and_terminal_v1() {
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(fixture().to_string_lossy()).expect("fixture path"))
        .expect("import versioned Inspect task");
    let native = imported.package.native_graph().expect("schema-1.1 task");
    assert_eq!(
        native.profile(),
        aiperf_eval::model::wire::package::NativeGraphProfile::ExternallyDriven
    );
    assert_eq!(
        native
            .external_driver_factory_id()
            .expect("factory")
            .as_str(),
        "terminal_v1"
    );
    let driver = native.driver_adapter().expect("single Driver");
    assert_eq!(driver.argv, ["environment/driver.py"]);
    assert!(
        driver
            .config
            .iter()
            .any(|path| path == "tools/inspect-version.txt")
    );
    assert!(
        fs::read_to_string(fixture().join("tools/inspect-version.txt"))
            .expect("pin file")
            .contains("inspect-ai==0.3.297")
    );
    assert!(
        fs::read_to_string(fixture().join("environment/Dockerfile"))
            .expect("pinned Dockerfile")
            .contains("inspect-ai==0.3.297")
    );
    let temporary = tempfile::tempdir().expect("temporary adapter package");
    copy_fixture(fixture(), temporary.path());
    fs::write(
        temporary.path().join("tools/inspect-version.txt"),
        "adapter-version=2\n",
    )
    .expect("mutate selected adapter version");
    let changed = HarborImporter::new(&NativeSourceAcquirer)
        .import(
            &HarborSource::local(temporary.path().to_string_lossy()).expect("changed fixture path"),
        )
        .expect("import changed adapter package");
    assert_ne!(
        native.executable_source_digest(),
        changed
            .package
            .native_graph()
            .expect("changed schema-1.1 task")
            .executable_source_digest(),
        "a version change in selected adapter config must change the executable identity"
    );
}

fn copy_fixture(source: &Path, destination: &Path) {
    fs::create_dir_all(destination).expect("create fixture directory");
    for entry in fs::read_dir(source).expect("read fixture directory") {
        let entry = entry.expect("fixture entry");
        let target = destination.join(entry.file_name());
        if entry.file_type().expect("fixture type").is_dir() {
            copy_fixture(&entry.path(), &target);
        } else {
            fs::copy(entry.path(), target).expect("copy fixture file");
        }
    }
}
