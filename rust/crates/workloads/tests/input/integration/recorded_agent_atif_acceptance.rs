// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Acceptance census harness for the Harbor ATIF importer.
//!
//! The acceptance bar is per pinned agent: at least 95% of that agent's W0-10
//! trajectories must import exactly under the default refuse policy, where
//! "exactly" means the document parses AND lowers into a replay program.
//! Lossy (reconstructed) imports never count toward the bar; this harness runs
//! the default policy only.
//!
//! The census is mechanical once a license-cleared corpus exists.
//! Point the harness at a corpus root with one
//! subdirectory per agent, each holding that agent's `.json` trajectories
//! (flat or `<trial>/agent/trajectory.json` layout):
//!
//! ```text
//! AIPERF_ATIF_ACCEPTANCE_CORPUS=/path/to/corpus \
//!   cargo test -p aiperf-workloads --features test-util --test integration recorded_agent_atif_acceptance:: -- --ignored --nocapture
//! ```
//!
//! Layout: `<corpus>/<agent>/...` where `<agent>` is `terminus2`,
//! `mini_swe_agent`, `openhands`, or a reporter/agent directory name. The
//! harness never mutates the corpus.

use std::path::{Path, PathBuf};

use aiperf_core::config::model::dataset::{AtifAggregatedStepPolicy, RecordedAgentSourceFormat};
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::graph::recorded_agent::{
    BuiltinReplayRequestProfileResolver, ImportedAgentSelectionRequest,
    lower_imported_agent_sessions, parse_imported_agent_sessions,
};

const CORPUS_ENV: &str = "AIPERF_ATIF_ACCEPTANCE_CORPUS";
const ACCEPTANCE_BAR: f64 = 0.95;

#[derive(Default)]
struct AgentCensus {
    trajectories: usize,
    exact: usize,
    skipped_non_trajectories: usize,
    refusals: Vec<(String, String)>,
    lowering_failures: Vec<(String, String)>,
}

/// A census candidate is a trial-layout `agent/trajectory.json` member or any
/// `.json` document carrying the ATIF schema marker; other JSON artifacts in a
/// trial directory (config.json, result.json, lock.json) are not trajectories
/// and never enter the census.
fn is_trajectory_candidate(path: &Path) -> bool {
    if path.file_name().and_then(|name| name.to_str()) == Some("trajectory.json") {
        return true;
    }
    let Ok(bytes) = std::fs::read(path) else {
        return false;
    };
    let Ok(value) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return false;
    };
    value
        .get("schema_version")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|version| version.starts_with("ATIF-"))
}

fn enumerate_agent_documents(agent_dir: &Path) -> (Vec<PathBuf>, usize) {
    let mut documents = Vec::new();
    let mut skipped = 0_usize;
    let mut stack = vec![agent_dir.to_path_buf()];
    while let Some(directory) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&directory) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(metadata) = std::fs::symlink_metadata(&path) else {
                continue;
            };
            if metadata.is_dir() {
                stack.push(path);
            } else if metadata.is_file()
                && path
                    .extension()
                    .is_some_and(|extension| extension == "json")
            {
                if is_trajectory_candidate(&path) {
                    documents.push(path);
                } else {
                    skipped += 1;
                }
            }
        }
    }
    documents.sort();
    (documents, skipped)
}

fn census_agent(agent_dir: &Path) -> AgentCensus {
    let mut census = AgentCensus::default();
    let (documents, skipped) = enumerate_agent_documents(agent_dir);
    census.skipped_non_trajectories = skipped;
    for document in documents {
        census.trajectories += 1;
        let outcome = ImportedAgentSelectionRequest::new(
            document.clone(),
            None,
            RecordedAgentSourceFormat::HarborAtif,
            None,
        )
        .and_then(|request| request.acquire())
        .and_then(|selection| {
            parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
        });
        let sessions = match outcome {
            Ok(sessions) => sessions,
            Err(error) => {
                census
                    .refusals
                    .push((document.display().to_string(), error.to_string()));
                continue;
            }
        };
        // Parsing alone cannot catch a history no chat request can carry
        // (e.g. an empty post-boundary window caught at graph build), so the
        // census lowers every parsed document too. Lowering still does not
        // prove a strict endpoint validator accepts the wire shape.
        match lower_imported_agent_sessions(
            &sessions,
            &BuiltinReplayRequestProfileResolver::default(),
            &TiktokenTokenizer::builtin(),
            &mut LayeredSegmentBuilder::new(),
        ) {
            Ok(_) => census.exact += 1,
            Err(error) => census
                .lowering_failures
                .push((document.display().to_string(), error.to_string())),
        }
    }
    census
}

#[test]
#[ignore = "requires the license-cleared ATIF acceptance corpus"]
fn atif_acceptance_census_meets_the_per_agent_exact_import_bar() {
    let Some(root) = std::env::var_os(CORPUS_ENV).map(PathBuf::from) else {
        // Never pass vacuously: a green run without the corpus would read as
        // acceptance. The test is #[ignore]d, so CI never runs this arm.
        panic!(
            "{CORPUS_ENV} is unset; the acceptance corpus is not staged \
             and no acceptance claim exists"
        );
    };
    let mut failures = Vec::new();
    let mut any_agent = false;
    let mut agents = std::fs::read_dir(&root)
        .expect("read acceptance corpus root")
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .collect::<Vec<_>>();
    agents.sort();
    for agent_dir in agents {
        let agent = agent_dir
            .file_name()
            .and_then(|name| name.to_str())
            .expect("agent directory name")
            .to_owned();
        let census = census_agent(&agent_dir);
        if census.trajectories == 0 {
            continue;
        }
        any_agent = true;
        let share = census.exact as f64 / census.trajectories as f64;
        println!(
            "agent={agent} trajectories={} exact={} share={share:.4} skipped_non_trajectories={} lowering_failures={}",
            census.trajectories,
            census.exact,
            census.skipped_non_trajectories,
            census.lowering_failures.len()
        );
        for (path, error) in &census.refusals {
            println!("  refused {path}: {error}");
        }
        for (path, error) in &census.lowering_failures {
            println!("  lowering-failed {path}: {error}");
        }
        if share < ACCEPTANCE_BAR {
            failures.push(format!(
                "{agent}: exact-import share {share:.4} < {ACCEPTANCE_BAR} ({} of {})",
                census.exact, census.trajectories
            ));
        }
    }
    assert!(
        any_agent,
        "corpus root {} holds no agent trajectories",
        root.display()
    );
    assert!(
        failures.is_empty(),
        "CP9 per-agent exact-import bar missed:\n{}",
        failures.join("\n")
    );
}
