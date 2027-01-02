// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Passive generated-agent lazy-source and catalog lifecycle proof.

use crate::hosted::scheduled_tests::zero_delay_host;
use crate::hosted::*;
use serde_json::json;

const PROFILE: &str = r#"schema_version = 5
seed = 7
[load]
concurrent_sessions = 1
startup_interval_ms = 0
duration_minutes = 0.001
[trajectory]
turns = { kind = "fixed", value = 1 }
think_time_ms = { kind = "fixed", value = 0 }
output_tokens = { kind = "fixed", value = 1 }
[tokens]
block_size = 4
system_prefix_tokens = { kind = "fixed", value = 8 }
tool_catalog_tokens = { kind = "fixed", value = 8 }
repository_tokens = { kind = "fixed", value = 8 }
session_tokens = { kind = "fixed", value = 8 }
user_tokens = { kind = "fixed", value = 8 }
tool_result_tokens = { kind = "fixed", value = 8 }
context_window_tokens = 4096
[behavior]
tool_probability = 0.0
parallel_tool_probability = 0.0
subagent_probability = 0.0
swarm_probability = 0.0
completion_probability = 1.0
"#;

const NO_FILES_CHILD: &str = "AIPERF_NO_FILES_CHILD";

fn assert_no_unstamped_files(root: &std::path::Path) {
    assert!(!root.join("must-not-be-published").exists());
    assert_eq!(
        std::fs::read_dir(root).unwrap().count(),
        1,
        "only the authored profile may exist; neither tree may publish an unstamped artifact"
    );
    if std::env::var_os(NO_FILES_CHILD).is_some() {
        assert_eq!(
            std::fs::read_dir(std::env::current_dir().unwrap())
                .unwrap()
                .count(),
            0,
            "neither tree may publish into the participant's CWD"
        );
    }
}

fn prepare_lazy(root: &std::path::Path) -> PreparedWorkload {
    let profile = root.join("profile.toml");
    std::fs::write(&profile, PROFILE).unwrap();
    let doc = json!({"schemaVersion":"2.0", "benchmark": {
        "model":"mock-model", "endpoint":{"type":"chat","url":"http://127.0.0.1:9"},
        "tokenizer":{"name":"builtin"},
        "artifacts":{"dir":root.join("must-not-be-published")},
        "dataset":{"type":"file","format":"generated_agent","path":profile,"sampling":"sequential"},
        "phases":{"type":"source_paced","sessions":2,"concurrency":1}
    }})
    .to_string();
    let prepared = prepare(
        AuthoredRun {
            config: ConfigSource::Text(&doc),
            overrides: Default::default(),
        },
        &HostEnvironment::default(),
    )
    .unwrap();
    assert_eq!(prepared.summary().family, WorkloadFamily::Graph);
    assert!(
        prepared.resolved_run().run.random_seed.is_none(),
        "the profile owns its seed; do not inject a run seed"
    );
    prepared
}

#[test]
fn source_paced_start_never_parks_without_a_host_visible_effect_or_wakeup() {
    let root = tempfile::tempdir().unwrap();
    let mut host = prepare_lazy(root.path())
        .participant(HostDisclosure {
            label: "lazy source".into(),
            facts: Default::default(),
        })
        .unwrap();
    let now = SimInstant::from_nanos(700);
    let first = host
        .start(
            now,
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap();
    let first = zero_delay_host(first, &mut host);
    assert!(
        !first.submits.is_empty() || first.next_wakeup.is_some(),
        "pending lazy planning must not depend on OS scheduling to wake the host"
    );
    assert!(first.next_wakeup.is_none_or(|at| at > now));
    assert_eq!(
        first.submits.len(),
        1,
        "this profile authors one zero-offset stream: a retry wakeup must not hide an undriven planning task"
    );
}

#[test]
fn source_paced_pins_each_generated_tree_until_terminal_and_reconciles() {
    let root = tempfile::tempdir().unwrap();
    let mut host = prepare_lazy(root.path())
        .participant(HostDisclosure {
            label: "catalog fake".into(),
            facts: Default::default(),
        })
        .unwrap();
    let mut now = SimInstant::from_nanos(700);
    let frame = host
        .start(
            now,
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap();
    let mut frame = zero_delay_host(frame, &mut host);
    assert_no_unstamped_files(root.path());
    let mut pending = Vec::new();
    let mut ledger = LedgerDigestBuilder::new();
    let mut raw = Vec::new();
    for _ in 0..128 {
        assert!(frame.cancels.is_empty());
        for request in frame.submits {
            assert!(
                !request.prompt.ids.is_empty(),
                "a catalog snapshot must resolve this tree's prompt"
            );
            assert_eq!(request.max_output_tokens, 1);
            raw.push(json!({"at_ns":now.as_nanos(),"id":format!("{:?}",request.id),"input_tokens":request.prompt.ids.len(),"output_tokens":request.max_output_tokens}));
            pending.push((
                request.id,
                now,
                request.prompt.ids.len() as u32,
                SimInstant::from_nanos(now.as_nanos() + 1),
            ));
        }
        if host.is_finished() {
            assert!(pending.is_empty());
            assert_eq!(raw.len(), 2, "two generations must both reach the engine");
            let report = host
                .finish(
                    ledger.finish(),
                    EngineEvidence {
                        format: "scripted".into(),
                        body: json!({}),
                    },
                )
                .unwrap_or_else(|failure| panic!("{:?}", failure.cause));
            assert_eq!(report.ledger().by_status, [2, 0, 0, 0]);
            assert_eq!(report.to_json()["records"].as_array().unwrap().len(), 2);
            assert_ne!(raw[0]["id"], raw[1]["id"]);
            assert!(raw[1]["at_ns"].as_i64().unwrap() > raw[0]["at_ns"].as_i64().unwrap());
            assert_no_unstamped_files(root.path());
            return;
        }
        let at = frame
            .next_wakeup
            .into_iter()
            .chain(pending.iter().map(|p| p.3))
            .min()
            .expect("unfinished host must have physical work or a follower event");
        let mut facts = Vec::new();
        pending.retain(|&(id, arrival, tokens, terminal)| {
            if terminal != at {
                return true;
            }
            facts.push(Observation::Token {
                id,
                at,
                token_id: 91,
            });
            facts.push(Observation::Terminal {
                id,
                at,
                status: TerminalStatus::Completed,
                echo: TerminalEcho {
                    arrival,
                    input_tokens: tokens,
                },
                usage: Usage::default(),
                cause: None,
            });
            ledger.record(id, TerminalStatus::Completed, at, 1).unwrap();
            false
        });
        now = at;
        frame = host
            .step(StepInput {
                now,
                observations: &facts,
                halt: None,
            })
            .unwrap();
        frame = zero_delay_host(frame, &mut host);
        assert!(frame.next_wakeup.is_none_or(|wake| wake > now));
        // Check after each tree's terminal, not only after the final report:
        // a transient first-tree write must not be hidden by later cleanup.
        assert_no_unstamped_files(root.path());
    }
    panic!("lazy source did not drain: {raw:?}");
}

#[test]
fn source_paced_produces_no_unstamped_files_in_the_current_directory() {
    if std::env::var_os(NO_FILES_CHILD).is_some() {
        source_paced_pins_each_generated_tree_until_terminal_and_reconciles();
        assert_eq!(
            std::fs::read_dir(std::env::current_dir().unwrap())
                .unwrap()
                .count(),
            0,
            "the follower runtime must not create an unstamped artifact set in its CWD"
        );
        return;
    }
    // Isolate CWD instead of mutating process-global state in the test harness.
    let cwd = tempfile::tempdir().unwrap();
    // The exact filter must name the test's real module path. A stale filter
    // makes libtest exit 0 having run nothing, which would silently turn this
    // into an empty-directory assertion with no child coverage. libtest names
    // are crate-relative, while `module_path!()` also names the crate.
    let exact = format!(
        "{}::source_paced_produces_no_unstamped_files_in_the_current_directory",
        module_path!().split_once("::").unwrap().1
    );
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", &exact, "--nocapture"])
        .env(NO_FILES_CHILD, "1")
        .current_dir(cwd.path())
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "child stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("1 passed"),
        "the child must run exactly this test, not zero: {stdout}"
    );
    assert_eq!(std::fs::read_dir(cwd.path()).unwrap().count(), 0);
}
