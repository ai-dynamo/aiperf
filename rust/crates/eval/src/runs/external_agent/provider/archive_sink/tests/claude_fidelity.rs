// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Sink/projection fixtures, not CLI, retirement, SDK or continuation proof.
//! Pinned Harbor c3cc0d2 selects the first result's
//! total_cost_usd; it uses terminal type/is_error/subtype for exit evidence.
//! These assertions require provider-scoped fidelity, not a weaker generic
//! projector, arbitrary field exemption or public-projection restore authority.

use super::*;
use serde_json::{Value, json};

/// One structural secret collision. Each secret is an independent fixture: its
/// own private RAW, its own tempdir/sink, disjoint assertions, and no shared
/// mutable state, so the harness can run the six cases in parallel.
///
/// Fixed fixture membership, not a workload/schema/string/depth ceiling.
async fn claude_full_tee_keeps_native_result_cost_and_order_for_structural_secret(secret: &str) {
    let mut raw = Vec::new();
    for ordinal in 0..16 {
        let event = json!({
            "type":"assistant", "seq":ordinal,
            "message":{"role":"assistant", "content":"x".repeat(128 * 1024)},
            "session_id":secret,
            "unknown_extension":{"type":secret, "credential":secret},
        });
        serde_json::to_writer(&mut raw, &event).unwrap();
        raw.push(b'\n');
    }
    // Mixed stderr-like diagnostic text is not mislabeled native JSON. It
    // may be redacted/withheld explicitly, never discard later valid rows.
    raw.extend_from_slice(format!("stderr diagnostic {secret}\n").as_bytes());
    let dynamic_key = serde_json::to_string(&format!("private-{secret}")).unwrap();
    let private_value = serde_json::to_string(secret).unwrap();
    let result = format!(
        "{{\"type\":\"result\",\"type\":\"result\",\"seq\":16,\"subtype\":\"success\",\"is_error\":false,\"total_cost_usd\":0.625,\"total_cost_usd\":0.7500,\"result\":{private_value},\"session_id\":{private_value},\"unknown_extension\":{{\"type\":{private_value},\"credential\":{private_value}}},{dynamic_key}:{private_value}}}\n"
    );
    raw.extend_from_slice(result.as_bytes());
    // The owning cost reader picks the FIRST result. A later one must not
    // replace it, and duplicate fields/number lexemes stay in source order.
    raw.extend_from_slice(b"{\"type\":\"result\",\"seq\":17,\"subtype\":\"success\",\"is_error\":false,\"total_cost_usd\":9.0}\n");
    assert!(raw.len() > 2 * 1024 * 1024);
    let source = private(&raw);
    let source_digest: [u8; 32] = Sha256::digest(&raw).into();
    let root = tempfile::tempdir().unwrap();
    let label = root.path().join("output");
    std::fs::create_dir(&label).unwrap();
    let held = aiperf_core::fsio::artifact_file::open_directory_no_follow(&label).unwrap();
    let original = root.path().join("original-output");
    std::fs::rename(&label, &original).unwrap();
    std::fs::create_dir(&label).unwrap();
    let mut sink = ProviderArtifactArchive::new(&held, SecretValues::new([secret.into()]));
    sink.stage
        .output(
            PublicOutputKind::ClaudeStreamJson,
            "claude-code.txt",
            &source,
            raw.len() as u64,
            source_digest,
            &sink.secrets,
        )
        .unwrap();
    let observations = ProviderArchiveObservations {
        output: Some(ProviderOutputObservation {
            name: "claude-code.txt",
            bytes: raw.len() as u64,
            includes_stderr: true,
            loss: Default::default(),
        }),
        ..Default::default()
    };
    sink.finish(&observations).await.unwrap();
    assert_eq!(
        contents(&source, raw.len() as u64),
        raw,
        "original private RAW never changes"
    );
    assert!(
        !label.join("claude-code.txt").exists(),
        "replacement label is not destination custody"
    );
    assert!(!label.join(MANIFEST).exists());
    let public = std::fs::read(original.join("claude-code.txt")).unwrap();
    let rows = public
        .split(|byte| *byte == b'\n')
        .filter_map(|line| serde_json::from_slice::<Value>(line).ok())
        .collect::<Vec<_>>();
    assert_eq!(
        rows.len(),
        18,
        "all valid native records, including late results, must remain"
    );
    for (ordinal, event) in rows.iter().enumerate() {
        assert_eq!(event["seq"], ordinal);
        if ordinal < 16 {
            assert_eq!(
                event["type"], "assistant",
                "structural event tags are owning provider syntax"
            );
            assert_eq!(event["message"]["role"], "assistant");
            assert_eq!(
                event["message"]["content"].as_str().unwrap().len(),
                128 * 1024
            );
            assert_ne!(event["session_id"], secret);
            assert!(
                event["unknown_extension"]
                    .as_object()
                    .unwrap()
                    .values()
                    .all(|value| value.as_str() != Some(secret)),
                "unknown nested fields never acquire structural exemptions"
            );
        }
    }
    let terminal = rows
        .iter()
        .find(|event| event["type"] == "result")
        .expect("the actual native public result selector remains usable");
    assert_eq!(terminal["seq"], 16);
    assert_eq!(terminal["total_cost_usd"].as_f64(), Some(0.75));
    assert_eq!(terminal["subtype"], "success");
    assert_eq!(terminal["is_error"], false);
    assert_ne!(
        terminal["result"]
            .as_str()
            .expect("native result text field remains a string"),
        secret,
        "dynamic result text still receives full credential handling"
    );
    assert_ne!(terminal["session_id"], secret);
    let dynamic = terminal
        .as_object()
        .unwrap()
        .iter()
        .filter(|(key, _)| key.starts_with("private-"))
        .collect::<Vec<_>>();
    assert_eq!(
        dynamic.len(),
        1,
        "unknown dynamic fields remain represented, not schema-rejected"
    );
    assert!(
        dynamic
            .iter()
            .all(|(key, value)| !key.contains(secret) && value.as_str() != Some(secret))
    );
    assert!(
        terminal["unknown_extension"]
            .as_object()
            .unwrap()
            .values()
            .all(|value| value.as_str() != Some(secret))
    );
    let terminal_line = public
        .split(|byte| *byte == b'\n')
        .find(|line| {
            serde_json::from_slice::<Value>(line)
                .ok()
                .is_some_and(|event| event["seq"] == 16)
        })
        .unwrap();
    let terminal_text = std::str::from_utf8(terminal_line).unwrap();
    assert!(
        terminal_text.starts_with("{\"type\":\"result\",\"type\":\"result\",\"seq\":16,"),
        "duplicate native occurrences stay present and ordered"
    );
    assert_eq!(terminal_text.matches("\"total_cost_usd\":").count(), 2);
    assert!(terminal_text.contains("0.625,\"total_cost_usd\":0.7500"));
    let manifest = std::fs::read(original.join(MANIFEST)).unwrap();
    let document: Value = serde_json::from_slice(&manifest).unwrap();
    let published = document["files"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["file"] == "claude-code.txt")
        .unwrap();
    assert_eq!(published["projection_policy"], "claude_stream_json");
    assert_eq!(published["result_observation"]["total_cost_usd"], 0.75);
    assert_eq!(published["result_observation"]["is_error"], false);
    assert_eq!(published["structural_loss"]["normalized_error_subtypes"], 0);
    assert_eq!(published["structural_loss"]["conflicting_root_tags"], 0);
    assert_eq!(document["continuation_authority"], false);
    assert_eq!(document["original_output"]["bytes"], raw.len() as u64);
    assert_eq!(document["original_output"]["includes_stderr"], true);
    assert!(!String::from_utf8_lossy(&manifest).contains("original_sha256"));
    let original_hash = format!("{:x}", Sha256::digest(&raw));
    assert!(!String::from_utf8_lossy(&manifest).contains(&original_hash));
}

#[tokio::test]
async fn claude_full_tee_keeps_native_result_cost_and_order_with_structural_secret_collision_token()
{
    claude_full_tee_keeps_native_result_cost_and_order_for_structural_secret("token").await;
}

#[tokio::test]
async fn claude_full_tee_keeps_native_result_cost_and_order_with_structural_secret_collision_type()
{
    claude_full_tee_keeps_native_result_cost_and_order_for_structural_secret("type").await;
}

#[tokio::test]
async fn claude_full_tee_keeps_native_result_cost_and_order_with_structural_secret_collision_result()
 {
    claude_full_tee_keeps_native_result_cost_and_order_for_structural_secret("result").await;
}

#[tokio::test]
async fn claude_full_tee_keeps_native_result_cost_and_order_with_structural_secret_collision_total_cost_usd()
 {
    claude_full_tee_keeps_native_result_cost_and_order_for_structural_secret("total_cost_usd")
        .await;
}

#[tokio::test]
async fn claude_full_tee_keeps_native_result_cost_and_order_with_structural_secret_collision_assistant()
 {
    claude_full_tee_keeps_native_result_cost_and_order_for_structural_secret("assistant").await;
}

#[tokio::test]
async fn claude_full_tee_keeps_native_result_cost_and_order_with_structural_secret_collision_message()
 {
    claude_full_tee_keeps_native_result_cost_and_order_for_structural_secret("message").await;
}

#[tokio::test]
async fn explicit_kind_and_actual_public_bytes_own_result_and_loss_observations() {
    for (kind, secret, raw, cost, normalized) in [
        (PublicOutputKind::Generic, "result", br#"{"type":"result","total_cost_usd":0.75}"#.as_slice(), None, 0),
        (PublicOutputKind::ClaudeStreamJson, "private", br#"{"type":"result","subtype":"error-private","is_error":true,"total_cost_usd":0.75,"result":"private"}"#.as_slice(), Some(0.75), 1),
        (PublicOutputKind::ClaudeStreamJson, "123456", b"{\"type\":\"result\",\"total_cost_usd\":0.5,\"total_cost_usd\":\"123456\"}\n{\"type\":\"result\",\"total_cost_usd\":9}\n".as_slice(), None, 0),
    ] {
        let root = tempfile::tempdir().unwrap();
        let held = aiperf_core::fsio::artifact_file::open_directory_no_follow(root.path()).unwrap();
        let source = private(raw);
        let mut sink = ProviderArtifactArchive::new(&held, SecretValues::new([secret.into()]));
        sink.stage.output(kind, "claude-code.txt", &source, raw.len() as u64, Sha256::digest(raw).into(), &sink.secrets).unwrap();
        let observations = ProviderArchiveObservations {
            output: Some(ProviderOutputObservation {
                name: "claude-code.txt", bytes: raw.len() as u64,
                includes_stderr: true, loss: Default::default(),
            }),
            ..Default::default()
        };
        sink.finish(&observations).await.unwrap();
        let public = std::fs::read(root.path().join("claude-code.txt")).unwrap();
        let manifest: Value = serde_json::from_slice(&std::fs::read(root.path().join(MANIFEST)).unwrap()).unwrap();
        let output = &manifest["files"][0];
        assert_eq!(output["result_observation"]["total_cost_usd"].as_f64(), cost);
        assert_eq!(output["structural_loss"]["normalized_error_subtypes"], normalized);
        assert_eq!(output["structural_loss"]["conflicting_root_tags"], 0);
        assert!(manifest["failed_result_observations"].as_array().unwrap().is_empty());
        assert!(manifest["unavailable_result_observations"].as_array().unwrap().is_empty());
        if kind == PublicOutputKind::Generic {
            assert_eq!(output["projection_policy"], "generic");
            let event: Value = serde_json::from_slice(&public).unwrap();
            assert_ne!(event["type"], "result", "filename cannot select Claude semantics");
            assert!(output["result_observation"].is_null());
        } else {
            assert_eq!(output["projection_policy"], "claude_stream_json");
            assert!(!std::str::from_utf8(&public).unwrap().contains(secret));
        }
        assert_eq!(contents(&source, raw.len() as u64), raw);
    }
}
