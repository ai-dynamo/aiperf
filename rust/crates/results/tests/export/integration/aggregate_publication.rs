// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
#[cfg(windows)]
use std::process::Command;

use aiperf_core::model::report::aggregate_output::{CollatedAggregate, ConfidenceAggregate};
use aiperf_results::export::aggregate_collated::write_confidence_pair_with_collated;
use aiperf_results::export::aggregate_confidence::{
    render_confidence_csv, render_confidence_json, write_confidence_pair,
};

fn confidence() -> ConfidenceAggregate {
    ConfidenceAggregate {
        dataset_provenance: None,
        submission: None,
        num_runs: 1,
        num_successful_runs: 1,
        failed_runs: Vec::new(),
        confidence_level: 0.95,
        run_labels: vec!["run_0001".to_owned()],
        single_run: true,
        cooldown_seconds: 0.0,
        metrics: BTreeMap::new(),
    }
}

fn collated() -> CollatedAggregate {
    CollatedAggregate::from_runs(
        1,
        Vec::new(),
        0.0,
        vec![(
            "run_0001".to_owned(),
            BTreeMap::from([("latency".to_owned(), vec![1.0, 3.0])]),
        )],
    )
}

fn assert_no_staging_leftovers(root: &Path) {
    let staging_leftovers = fs::read_dir(root)
        .expect("list artifact root")
        .map(|entry| entry.expect("read artifact entry").file_name())
        .filter(|name| name.to_string_lossy().starts_with(".aggregate.staging-"))
        .collect::<Vec<_>>();
    assert!(staging_leftovers.is_empty(), "{staging_leftovers:?}");
}

#[cfg(windows)]
fn assert_confidence_pair_publication_through_junction() {
    let root = tempfile::tempdir().expect("temporary artifact root");
    let actual = root.path().join("actual");
    fs::create_dir(&actual).expect("create actual artifact root");
    let alias = root.path().join("alias");
    let output = Command::new("cmd")
        .args(["/C", "mklink", "/J"])
        .arg(&alias)
        .arg(&actual)
        .output()
        .expect("run mklink for artifact-root junction");
    assert!(
        output.status.success(),
        "create artifact-root junction: status={} stdout={} stderr={}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let aggregate = confidence();

    let paths = write_confidence_pair(&alias, &aggregate).expect("publish through junction");

    assert_eq!(paths.directory, alias.join("aggregate"));
    assert_eq!(
        fs::read(paths.json).expect("read published JSON through junction"),
        render_confidence_json(&aggregate).expect("render expected JSON")
    );
    assert!(actual.join("aggregate").is_dir());
    assert_no_staging_leftovers(&actual);
    fs::remove_dir(&alias).expect("remove artifact-root junction");
}

#[test]
fn confidence_pair_publication_publishes_bytes_and_cleans_staging() {
    let root = tempfile::tempdir().expect("temporary artifact root");
    let aggregate = confidence();

    let paths = write_confidence_pair(root.path(), &aggregate).expect("publish pair");

    assert_eq!(
        fs::read(paths.json).expect("read published JSON"),
        render_confidence_json(&aggregate).expect("render expected JSON")
    );
    assert_eq!(
        fs::read(paths.csv).expect("read published CSV"),
        render_confidence_csv(&aggregate).expect("render expected CSV")
    );
    assert_no_staging_leftovers(root.path());
    #[cfg(windows)]
    assert_confidence_pair_publication_through_junction();
}

#[test]
fn collated_publication_publishes_all_three_files() {
    let root = tempfile::tempdir().expect("temporary artifact root");

    let paths = write_confidence_pair_with_collated(root.path(), &confidence(), &collated())
        .expect("publish trio");

    assert_eq!(paths.directory, root.path().join("aggregate"));
    assert!(paths.json.is_file());
    assert!(paths.csv.is_file());
    let collated_path = paths.collated.expect("collated artifact path");
    let rendered: serde_json::Value =
        serde_json::from_slice(&fs::read(collated_path).expect("read collated JSON"))
            .expect("valid collated JSON");
    assert_eq!(rendered["schema_version"], "1.0.0");
    assert_eq!(rendered["metrics"]["latency"]["combined"]["count"], 2);
    assert_no_staging_leftovers(root.path());

    let second = write_confidence_pair_with_collated(root.path(), &confidence(), &collated())
        .expect_err("no overwrite");
    assert!(second.to_string().contains("refuse to replace"));
}
