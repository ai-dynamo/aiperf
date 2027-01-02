// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! External contracts for native Open Lab overlay suite descriptors.

use std::{fs, path::Path};

use crate::model::wire::openlab::{OpenLabLiveActionEncoderV1, OpenLabLivePolicyV1};
use aiperf_eval::execution::openlab::{
    AcquiredOpenLabSuiteV1, OpenLabOverlayMode, OpenLabOverlaySuiteV1, OpenLabPreflightError,
    OpenLabSuiteError,
};
use tempfile::tempdir;

const DIGEST: &str = "blake3:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const OCI_DIGEST: &str = "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

fn suite_toml() -> String {
    format!(
        r#"
schema_version = "1"
id = "cleared-openlab-v1"

[source]
producer = "open_lab"
producer_revision = "deadbeef"
bundle_digest = "{DIGEST}"
license_and_redistribution = "cleared-fixture-only"

[measurement]
cache_isolation = "fixed_shape_first_message"
first_message_prefix_digits = 32
streaming_required = true
maximum_attempts = 1

[comparison]
allow_exploratory_comparison = false

[[tasks]]
id = "replay-task"
recording = "recordings/replay.json"
source_format = "mini_swe_agent"
mode = "live_agent_evaluation"
harbor_package = "tasks/replay-task"

[tasks.environment]
class = "guarded_docker"
workspace = "workspaces/replay-task"
image_reference = "registry.example/openlab/replay"
image_digest = "{OCI_DIGEST}"
requested_platform = "linux/amd64"
resolved_image_platform = "linux/amd64"
execution_platform = "linux/amd64"
network_policy = "none"

[tasks.source_expectations]
requires_tool_calls = true
requires_terminal = true

[tasks.action_policy]
capabilities = [{{ kind = "general_shell_v1", max_command_bytes = 64, max_timeout_ms = 500 }}]

[tasks.verifier]
id = "replay-task-verifier"
path = "verifiers/replay-task"
digest = "{DIGEST}"

[[tasks]]
id = "live-task"
recording = "recordings/live.json"
source_format = "mini_swe_agent"
mode = "live_agent_evaluation"
harbor_package = "tasks/live-task"

[tasks.environment]
class = "guarded_docker"
workspace = "workspaces/live-task"
image_reference = "registry.example/openlab/live"
image_digest = "{OCI_DIGEST}"
requested_platform = "linux/amd64"
resolved_image_platform = "linux/amd64"
execution_platform = "linux/amd64"
network_policy = "none"

[tasks.source_expectations]
requires_tool_calls = true
requires_terminal = true

[tasks.action_policy]
capabilities = [{{ kind = "general_shell_v1", max_command_bytes = 64, max_timeout_ms = 500 }}]

[tasks.verifier]
id = "live-task-verifier"
path = "verifiers/live-task"
digest = "{DIGEST}"
"#
    )
}

#[test]
fn descriptor_parses_and_has_a_stable_identity() {
    let suite = OpenLabOverlaySuiteV1::parse_toml(&suite_toml()).expect("valid descriptor");
    let reparsed = OpenLabOverlaySuiteV1::parse_toml(&suite_toml()).expect("valid descriptor");

    assert_eq!(suite.id, "cleared-openlab-v1");
    assert_eq!(suite.tasks.len(), 2);
    assert_eq!(suite.tasks[0].mode, OpenLabOverlayMode::LiveAgentEvaluation);
    assert_eq!(suite.tasks[1].mode, OpenLabOverlayMode::LiveAgentEvaluation);
    assert_eq!(suite.identity_digest(), reparsed.identity_digest());
}

#[test]
fn omitted_and_explicit_default_live_controls_share_an_identity() {
    let omitted =
        OpenLabOverlaySuiteV1::parse_toml(&suite_toml()).expect("descriptor without live controls");
    let explicit = suite_toml().replace(
        "[tasks.verifier]",
        "[tasks.live]\naction_encoder = \"openlab_turn_v1\"\nmax_turns = 16\ncommand_timeout_ms = 30000\nmax_transcript_bytes = 262144\non_budget_exhaustion = \"verify\"\n\n[tasks.verifier]",
    );
    let explicit = OpenLabOverlaySuiteV1::parse_toml(&explicit).expect("explicit defaults");
    assert_eq!(omitted.identity_digest(), explicit.identity_digest());

    let changed = suite_toml().replace(
        "[tasks.verifier]",
        "[tasks.live]\nmax_turns = 100\n\n[tasks.verifier]",
    );
    let changed = OpenLabOverlaySuiteV1::parse_toml(&changed).expect("custom limits");
    assert_ne!(omitted.identity_digest(), changed.identity_digest());
}

#[test]
fn chat_tool_calls_policy_is_explicit_and_changes_suite_identity() {
    let default = OpenLabOverlaySuiteV1::parse_toml(&suite_toml()).unwrap();
    let selected = suite_toml().replace(
        "[tasks.verifier]",
        "[tasks.live]\naction_encoder = \"chat_tool_calls_v1\"\n\n[tasks.verifier]",
    );
    let selected = OpenLabOverlaySuiteV1::parse_toml(&selected).unwrap();
    assert_ne!(default.identity_digest(), selected.identity_digest());
    let policy =
        OpenLabLivePolicyV1::parse_toml("action_encoder = \"chat_tool_calls_v1\"\n").unwrap();
    assert_eq!(
        policy.action_encoder,
        OpenLabLiveActionEncoderV1::ChatToolCallsV1
    );
    assert_eq!(
        OpenLabLivePolicyV1::default().action_encoder,
        OpenLabLiveActionEncoderV1::OpenlabTurnV1
    );
    assert_eq!(
        serde_json::to_value(policy).unwrap()["action_encoder"],
        "chat_tool_calls_v1"
    );
}

#[test]
fn authored_policy_parse_errors_do_not_echo_sensitive_values() {
    let canary = "private-policy-secret-value";
    let standalone = format!("api_key = \"{canary}\"\n");
    let error = OpenLabLivePolicyV1::parse_toml(&standalone).expect_err("unknown policy field");
    assert!(!error.to_string().contains(canary));
    let descriptor = suite_toml().replace(
        "[tasks.verifier]",
        &format!("[tasks.live]\napi_key = \"{canary}\"\n\n[tasks.verifier]"),
    );
    let error = OpenLabOverlaySuiteV1::parse_toml(&descriptor).expect_err("unknown suite field");
    assert!(!error.to_string().contains(canary));
    let replay = suite_toml()
        .replace("id = \"replay-task\"", &format!("id = \"{canary}\""))
        .replacen(
            "mode = \"live_agent_evaluation\"",
            "mode = \"deterministic_replay\"",
            1,
        );
    let error = OpenLabOverlaySuiteV1::parse_toml(&replay)
        .expect_err("an unsupported suite mode must fail without echoing task id");
    assert!(!error.to_string().contains(canary));
}

#[test]
fn live_budget_exhaustion_defaults_to_verify() {
    use crate::model::wire::openlab::OpenLabBudgetExhaustionV1;
    assert_eq!(
        OpenLabLivePolicyV1::parse_toml("")
            .unwrap()
            .on_budget_exhaustion,
        OpenLabBudgetExhaustionV1::Verify
    );
    let field = "on_budget_exhaustion = \"verify\"";
    assert_eq!(
        OpenLabLivePolicyV1::parse_toml(field)
            .unwrap()
            .on_budget_exhaustion,
        OpenLabBudgetExhaustionV1::Verify
    );
    let descriptor = suite_toml().replace(
        "[tasks.verifier]",
        &format!("[tasks.live]\n{field}\n\n[tasks.verifier]"),
    );
    OpenLabOverlaySuiteV1::parse_toml(&descriptor).unwrap();
}

#[test]
fn live_controls_reject_bounds_unknown_fields_and_replay_attachment() {
    for (key, bad_values) in [
        ("max_turns", ["0", "513"]),
        ("command_timeout_ms", ["0", "3600001"]),
        ("max_transcript_bytes", ["1", "4194305"]),
    ] {
        for value in bad_values {
            let descriptor = suite_toml().replace(
                "[tasks.verifier]",
                &format!("[tasks.live]\n{key} = {value}\n\n[tasks.verifier]"),
            );
            assert!(
                OpenLabOverlaySuiteV1::parse_toml(&descriptor).is_err(),
                "{key}={value}"
            );
            assert!(OpenLabLivePolicyV1::parse_toml(&format!("{key} = {value}")).is_err());
        }
    }
    for field in [
        "unexpected = true",
        "action_encoder = \"unknown\"",
        "on_budget_exhaustion = \"unknown\"",
    ] {
        let descriptor = suite_toml().replace(
            "[tasks.verifier]",
            &format!("[tasks.live]\n{field}\n\n[tasks.verifier]"),
        );
        assert!(
            OpenLabOverlaySuiteV1::parse_toml(&descriptor).is_err(),
            "{field}"
        );
        assert!(OpenLabLivePolicyV1::parse_toml(field).is_err(), "{field}");
    }
    // Live controls attached to a descriptor naming any other mode still
    // fail: the mode itself is an unknown variant, not the live controls.
    let replay = suite_toml()
        .replacen(
            "mode = \"live_agent_evaluation\"",
            "mode = \"deterministic_replay\"",
            1,
        )
        .replace(
            "[tasks.environment]",
            "[tasks.live]\nmax_turns = 100\n\n[tasks.environment]",
        );
    assert!(OpenLabOverlaySuiteV1::parse_toml(&replay).is_err());
}

#[test]
fn live_agent_evaluation_requires_its_independent_verifier_binding() {
    let without_verifier = suite_toml().replace(
        "\n[tasks.verifier]\nid = \"live-task-verifier\"\npath = \"verifiers/live-task\"\ndigest = \"blake3:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"\n",
        "\n",
    );

    let error = OpenLabOverlaySuiteV1::parse_toml(&without_verifier)
        .expect_err("live-agent evaluation cannot omit its independent verifier binding");

    assert!(matches!(
        error,
        OpenLabSuiteError::InvalidDescriptor(message)
            if message.contains("requires an independent verifier")
    ));
}

#[test]
fn descriptor_refuses_invalid_schema_and_unknown_fields() {
    let unsupported = suite_toml().replace("schema_version = \"1\"", "schema_version = \"2\"");
    let error = OpenLabOverlaySuiteV1::parse_toml(&unsupported).unwrap_err();
    assert!(matches!(
        error,
        OpenLabSuiteError::UnsupportedSchemaVersion(_)
    ));

    let unknown = suite_toml().replace(
        "id = \"cleared-openlab-v1\"",
        "id = \"cleared-openlab-v1\"\nunrecognized = true",
    );
    let error = OpenLabOverlaySuiteV1::parse_toml(&unknown).unwrap_err();
    assert!(matches!(error, OpenLabSuiteError::InvalidDescriptor(_)));
}

#[test]
fn descriptor_refuses_empty_duplicate_and_unsafe_task_references() {
    let empty = suite_toml().replace(
        "[[tasks]]\nid = \"replay-task\"",
        "# removed first task\n# id = \"replay-task\"",
    );
    let error = OpenLabOverlaySuiteV1::parse_toml(&empty).unwrap_err();
    assert!(matches!(error, OpenLabSuiteError::InvalidDescriptor(_)));

    let duplicate_id = suite_toml().replace("id = \"live-task\"", "id = \"replay-task\"");
    let error = OpenLabOverlaySuiteV1::parse_toml(&duplicate_id).unwrap_err();
    assert!(matches!(error, OpenLabSuiteError::DuplicateTaskId(_)));

    let duplicate_recording = suite_toml().replace(
        "recording = \"recordings/live.json\"",
        "recording = \"recordings/replay.json\"",
    );
    let error = OpenLabOverlaySuiteV1::parse_toml(&duplicate_recording).unwrap_err();
    assert!(matches!(error, OpenLabSuiteError::DuplicateRecording(_)));

    let unsafe_path = suite_toml().replace(
        "recording = \"recordings/replay.json\"",
        "recording = \"../recordings/replay.json\"",
    );
    let error = OpenLabOverlaySuiteV1::parse_toml(&unsafe_path).unwrap_err();
    assert!(matches!(error, OpenLabSuiteError::UnsafeReference { .. }));
}

#[test]
fn descriptor_refuses_hybrid_and_non_strict_source_modes() {
    let hybrid = suite_toml().replacen("mode = \"live_agent_evaluation\"", "mode = \"hybrid\"", 1);
    let error = OpenLabOverlaySuiteV1::parse_toml(&hybrid).unwrap_err();
    assert!(matches!(error, OpenLabSuiteError::InvalidDescriptor(_)));

    let non_strict = suite_toml().replace(
        "source_format = \"mini_swe_agent\"",
        "source_format = \"codex\"",
    );
    let error = OpenLabOverlaySuiteV1::parse_toml(&non_strict).unwrap_err();
    assert!(matches!(error, OpenLabSuiteError::InvalidDescriptor(_)));
}

#[test]
fn descriptor_refuses_a_non_live_mode_as_unknown() {
    // Only live_agent_evaluation is an accepted mode; a descriptor naming any
    // other mode fails acquisition as an unknown variant (whole-system replay
    // lives in `aiperf eval replay`).
    let retired = suite_toml().replacen(
        "mode = \"live_agent_evaluation\"",
        "mode = \"deterministic_replay\"",
        1,
    );
    let error = OpenLabOverlaySuiteV1::parse_toml(&retired).unwrap_err();
    assert!(matches!(error, OpenLabSuiteError::InvalidDescriptor(_)));
}

#[test]
fn acquisition_retains_references_after_the_source_tree_changes() {
    let source = tempdir().expect("temporary suite root");
    write_overlay_tree(source.path(), &suite_toml());

    let acquired = AcquiredOpenLabSuiteV1::from_root(source.path()).expect("acquire suite");
    fs::write(source.path().join("recordings/replay.json"), "changed").expect("mutate source");

    assert_eq!(acquired.suite().id, "cleared-openlab-v1");
    assert_eq!(
        acquired
            .read("recordings/replay.json")
            .expect("retained recording"),
        b"recording: recordings/replay.json"
    );
    assert!(acquired.task("replay-task").is_some());
}

#[test]
fn acquisition_materializes_only_retained_snapshot_bytes() {
    let source = tempdir().expect("temporary suite root");
    write_overlay_tree(source.path(), &suite_toml());

    let acquired = AcquiredOpenLabSuiteV1::from_root(source.path()).expect("acquire suite");
    fs::write(source.path().join("recordings/replay.json"), "changed").expect("mutate source");
    let destination = tempdir().expect("temporary replay root");

    acquired
        .materialize_into(destination.path())
        .expect("materialize retained suite snapshot");

    assert_eq!(
        fs::read(destination.path().join("recordings/replay.json"))
            .expect("materialized retained recording"),
        b"recording: recordings/replay.json"
    );
}

#[test]
fn preflight_refuses_an_environment_without_guarded_docker_containment() {
    let source = tempdir().expect("temporary suite root");
    let unguarded = suite_toml().replace("class = \"guarded_docker\"", "class = \"docker\"");
    write_overlay_tree(source.path(), &unguarded);
    let acquired = AcquiredOpenLabSuiteV1::from_root(source.path()).expect("acquire suite");

    let error = acquired.preflight_task("replay-task").unwrap_err();
    assert!(matches!(
        error,
        OpenLabPreflightError::EnvironmentMismatch { .. }
    ));
}

#[test]
fn acquisition_refuses_symlinked_references_and_preflight_refuses_platform_mismatch() {
    let source = tempdir().expect("temporary suite root");
    write_overlay_tree(source.path(), &suite_toml());
    let outside = tempdir().expect("outside source");
    fs::write(outside.path().join("recording.json"), "outside").expect("outside recording");
    fs::remove_file(source.path().join("recordings/replay.json")).expect("remove recording");
    #[cfg(unix)]
    std::os::unix::fs::symlink(
        outside.path().join("recording.json"),
        source.path().join("recordings/replay.json"),
    )
    .expect("create recording symlink");

    let error = AcquiredOpenLabSuiteV1::from_root(source.path()).unwrap_err();
    assert!(matches!(error, OpenLabSuiteError::Acquisition(_)));

    let valid_source = tempdir().expect("second temporary suite root");
    let mismatched = suite_toml().replace(
        "execution_platform = \"linux/amd64\"",
        "execution_platform = \"linux/arm64\"",
    );
    write_overlay_tree(valid_source.path(), &mismatched);
    let acquired = AcquiredOpenLabSuiteV1::from_root(valid_source.path()).expect("acquire suite");

    let error = acquired.preflight_task("replay-task").unwrap_err();
    assert!(matches!(
        error,
        OpenLabPreflightError::PlatformMismatch { .. }
    ));
}

#[test]
fn live_descriptor_requires_an_explicit_action_policy() {
    let missing = suite_toml().replace(
        "[tasks.action_policy]\ncapabilities = [{ kind = \"general_shell_v1\", max_command_bytes = 64, max_timeout_ms = 500 }]\n\n",
        "",
    );

    let error = OpenLabOverlaySuiteV1::parse_toml(&missing).unwrap_err();
    assert!(matches!(error, OpenLabSuiteError::InvalidDescriptor(_)));
}

#[test]
fn action_policy_rejects_unknown_fields() {
    let unknown = suite_toml().replace(
        "max_timeout_ms = 500 }]",
        "max_timeout_ms = 500, unsupported = true }]",
    );

    let error = OpenLabOverlaySuiteV1::parse_toml(&unknown).unwrap_err();
    assert!(matches!(error, OpenLabSuiteError::InvalidDescriptor(_)));
}

fn write_overlay_tree(root: &Path, descriptor: &str) {
    fs::write(root.join("overlay.toml"), descriptor).expect("write descriptor");
    for path in [
        "recordings/replay.json",
        "recordings/live.json",
        "tasks/replay-task/package.json",
        "tasks/live-task/package.json",
        "workspaces/replay-task/workspace.txt",
        "workspaces/live-task/workspace.txt",
        "verifiers/replay-task/verifier.txt",
        "verifiers/live-task/verifier.txt",
    ] {
        let target = root.join(path);
        fs::create_dir_all(target.parent().expect("reference parent")).expect("create parent");
        fs::write(&target, format!("recording: {path}")).expect("write reference");
    }
}
