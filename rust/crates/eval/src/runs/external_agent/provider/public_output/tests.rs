// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Projection/readback unit controls, not CLI, sink custody or SDK qualification.

use super::*;
use serde_json::{Value, json};
use std::io::Read;

fn held(bytes: &[u8]) -> File {
    let mut file = tempfile::tempfile().unwrap();
    file.write_all(bytes).unwrap();
    file.rewind().unwrap();
    file
}
fn projected(raw: &[u8], secrets: &[&str]) -> (Vec<u8>, PublicOutputProjection) {
    let mut output = held(b"");
    let observed = project(
        PublicOutputKind::ClaudeStreamJson,
        &held(raw),
        0,
        raw.len() as u64,
        &mut output,
        &SecretValues::new(secrets.iter().map(|value| (*value).to_owned())),
        &mut tempfile::tempfile,
    )
    .unwrap();
    let mut bytes = Vec::new();
    output.read_to_end(&mut bytes).unwrap();
    (bytes, observed)
}
fn escaped_json_string(value: &str) -> String {
    assert!(value.is_ascii());
    let escaped = format!(
        "\"{}\"",
        value
            .chars()
            .map(|character| format!("\\u{:04x}", u32::from(character)))
            .collect::<String>()
    );
    assert!(
        escaped.contains("\\u"),
        "fixture must contain actual JSON escapes"
    );
    assert_eq!(serde_json::from_str::<String>(&escaped).unwrap(), value);
    escaped
}

fn result(raw: &[u8]) -> Option<ClaudeResultObservation> {
    read_result(
        PublicOutputKind::ClaudeStreamJson,
        &held(raw),
        0,
        raw.len() as u64,
        &mut tempfile::tempfile,
    )
    .unwrap()
}

#[test]
fn explicit_generic_is_exact_existing_detect_bytes_and_observations() {
    let raw = b"diagnostic private\n{\"type\":\"result\",\"total_cost_usd\":0.7500,\"text\":\"private\"}\n";
    let input = held(raw);
    let secrets = SecretValues::new(["private".into()]);
    let mut generic = held(b"");
    let mut selected = held(b"");
    let left = project_member(
        &input,
        0,
        raw.len() as u64,
        &mut generic,
        &secrets,
        ProjectionFormat::Detect,
        &mut tempfile::tempfile,
    )
    .unwrap();
    let right = project(
        PublicOutputKind::Generic,
        &input,
        0,
        raw.len() as u64,
        &mut selected,
        &secrets,
        &mut tempfile::tempfile,
    )
    .unwrap();
    assert_eq!(left, right.observation);
    assert_eq!(right.structural_loss, Default::default());
    let mut a = Vec::new();
    generic.read_to_end(&mut a).unwrap();
    let mut b = Vec::new();
    selected.read_to_end(&mut b).unwrap();
    assert_eq!(a, b);
    assert!(
        read_result(
            PublicOutputKind::Generic,
            &selected,
            0,
            b.len() as u64,
            &mut tempfile::tempfile
        )
        .unwrap()
        .is_none()
    );
}

/// One structural secret collision. Each secret is an independent fixture: its
/// own held file, its own projection output, disjoint assertions, and no shared
/// mutable state, so the harness can run the six cases in parallel.
fn full_tee_late_result_cost_and_duplicate_lexemes_for_structural_secret(secret: &str) {
    let mut raw = Vec::new();
    for ordinal in 0..16 {
        serde_json::to_writer(
            &mut raw,
            &json!({"type":"assistant", "seq":ordinal,
            "message":{"role":"assistant","content":"x".repeat(128*1024)},
            "session_id":secret,"extension":{"type":secret,"credential":secret}}),
        )
        .unwrap();
        raw.push(b'\n');
    }
    raw.extend_from_slice(format!("stderr {secret}\n").as_bytes());
    let value = serde_json::to_string(secret).unwrap();
    let key = serde_json::to_string(&format!("private-{secret}")).unwrap();
    raw.extend_from_slice(format!("{{\"type\":\"result\",\"type\":\"result\",\"seq\":16,\"subtype\":\"success\",\"is_error\":false,\"total_cost_usd\":0.625,\"total_cost_usd\":0.7500,\"result\":{value},\"session_id\":{value},{key}:{value},\"extension\":{{\"type\":{value},\"credential\":{value}}}}}\n").as_bytes());
    raw.extend_from_slice(b"{\"type\":\"result\",\"seq\":17,\"total_cost_usd\":9}\n");
    assert!(raw.len() > 2 * 1024 * 1024);
    let original = held(&raw);
    let mut output = held(b"");
    let observed = project(
        PublicOutputKind::ClaudeStreamJson,
        &original,
        0,
        raw.len() as u64,
        &mut output,
        &SecretValues::new([secret.into()]),
        &mut tempfile::tempfile,
    )
    .unwrap();
    assert_eq!(observed.observation.json_documents, 18);
    assert_eq!(observed.structural_loss, Default::default());
    let public_result = read_result(
        PublicOutputKind::ClaudeStreamJson,
        &output,
        0,
        output.metadata().unwrap().len(),
        &mut tempfile::tempfile,
    )
    .unwrap()
    .unwrap();
    assert_eq!(public_result.total_cost_usd, Some(0.75));
    assert_eq!(public_result.is_error, Some(false));
    assert!(!public_result.has_error_subtype);
    let mut public = Vec::new();
    output.read_to_end(&mut public).unwrap();
    let rows = public
        .split(|byte| *byte == b'\n')
        .filter_map(|line| serde_json::from_slice::<Value>(line).ok())
        .collect::<Vec<_>>();
    assert_eq!(rows.len(), 18);
    for (ordinal, row) in rows.iter().enumerate() {
        assert_eq!(row["seq"], ordinal);
        if ordinal < 16 {
            assert_eq!(row["type"], "assistant");
            assert_eq!(row["message"]["role"], "assistant");
            assert_eq!(
                row["message"]["content"].as_str().unwrap().len(),
                128 * 1024
            );
        }
        if ordinal < 17 {
            assert_ne!(row["session_id"], secret);
            assert!(
                row["extension"]
                    .as_object()
                    .unwrap()
                    .values()
                    .all(|value| value.as_str() != Some(secret))
            );
        }
    }
    assert_ne!(rows[16]["result"], secret);
    let dynamic = rows[16]
        .as_object()
        .unwrap()
        .iter()
        .filter(|(key, _)| key.starts_with("private-"))
        .collect::<Vec<_>>();
    assert_eq!(dynamic.len(), 1);
    assert!(!dynamic[0].0.contains(secret));
    assert_ne!(dynamic[0].1.as_str(), Some(secret));
    let line = public
        .split(|byte| *byte == b'\n')
        .find(|line| line.starts_with(b"{\"type\":\"result\",\"type\":\"result\""))
        .unwrap();
    assert!(
        std::str::from_utf8(line)
            .unwrap()
            .contains("0.625,\"total_cost_usd\":0.7500")
    );
    let mut unchanged = Vec::new();
    original
        .try_clone()
        .unwrap()
        .read_to_end(&mut unchanged)
        .unwrap();
    assert_eq!(unchanged, raw);
}

#[test]
fn full_tee_late_result_cost_and_duplicate_lexemes_survive_structural_collision_token() {
    full_tee_late_result_cost_and_duplicate_lexemes_for_structural_secret("token");
}

#[test]
fn full_tee_late_result_cost_and_duplicate_lexemes_survive_structural_collision_type() {
    full_tee_late_result_cost_and_duplicate_lexemes_for_structural_secret("type");
}

#[test]
fn full_tee_late_result_cost_and_duplicate_lexemes_survive_structural_collision_result() {
    full_tee_late_result_cost_and_duplicate_lexemes_for_structural_secret("result");
}

#[test]
fn full_tee_late_result_cost_and_duplicate_lexemes_survive_structural_collision_total_cost_usd() {
    full_tee_late_result_cost_and_duplicate_lexemes_for_structural_secret("total_cost_usd");
}

#[test]
fn full_tee_late_result_cost_and_duplicate_lexemes_survive_structural_collision_assistant() {
    full_tee_late_result_cost_and_duplicate_lexemes_for_structural_secret("assistant");
}

#[test]
fn full_tee_late_result_cost_and_duplicate_lexemes_survive_structural_collision_message() {
    full_tee_late_result_cost_and_duplicate_lexemes_for_structural_secret("message");
}

#[test]
fn consumed_nested_paths_keep_only_actual_block_roles_and_not_tool_arguments() {
    let raw = br#"{"type":"assistant","message":{"role":"assistant","content":[{"type":"tool_use","id":"secret","name":"bash","input":{"type":"tool_use","credential":"secret"}},{"type":"foreign","text":"secret"}]},"extension":{"message":{"content":[{"type":"tool_use","text":"secret"}]}}}"#;
    let (bytes, _) = projected(raw, &["type", "tool_use", "secret"]);
    let value: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(value["message"]["content"][0]["type"], "tool_use");
    assert_ne!(value["message"]["content"][0]["id"], "secret");
    assert!(
        value["message"]["content"][0]["input"]
            .get("type")
            .is_none()
    );
    assert!(value["message"]["content"][1].get("type").is_none());
    assert!(
        value["extension"]["message"]["content"][0]
            .get("type")
            .is_none()
    );
    assert!(!std::str::from_utf8(&bytes).unwrap().contains("secret"));
}

#[test]
fn conflicting_or_nonstring_root_tags_gain_no_structural_exemptions() {
    for raw in [
        br#"{"type":"foreign","type":"result","result":"secret","total_cost_usd":1}"#.as_slice(),
        br#"{"type":"result","type":{},"result":"secret","total_cost_usd":1}"#.as_slice(),
        br#"{"type":7,"result":"secret","total_cost_usd":1}"#.as_slice(),
    ] {
        let (bytes, _) = projected(raw, &["type", "result", "total_cost_usd", "secret"]);
        let value: Value = serde_json::from_slice(&bytes).unwrap();
        assert!(value.get("type").is_none());
        assert!(value.get("result").is_none());
        assert!(value.get("total_cost_usd").is_none());
        assert!(!std::str::from_utf8(&bytes).unwrap().contains("secret"));
    }
    // The informational reader independently honors actual last duplicate tags.
    assert_eq!(
        result(br#"{"type":"foreign","type":"result","total_cost_usd":0.5}"#)
            .unwrap()
            .total_cost_usd,
        Some(0.5)
    );
}

#[test]
fn dynamic_error_subtype_suffix_is_masked_and_normalization_explicit() {
    let raw = br#"{"type":"result","subtype":"error-private-secret","is_error":false,"total_cost_usd":0.75,"result":"private-secret"}"#;
    let (bytes, observed) = projected(raw, &["private-secret", "error", "subtype"]);
    let value: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(value["subtype"], "error");
    assert_eq!(value["is_error"], false);
    assert_eq!(observed.structural_loss.normalized_error_subtypes, 1);
    assert!(
        !std::str::from_utf8(&bytes)
            .unwrap()
            .contains("private-secret")
    );
    assert!(result(&bytes).unwrap().has_error_subtype);
}

#[test]
fn first_result_does_not_fall_through_missing_invalid_or_nonfinite_last_cost() {
    for fields in [
        "",
        ",\"total_cost_usd\":null",
        ",\"total_cost_usd\":\"bad\"",
        ",\"total_cost_usd\":true",
        ",\"total_cost_usd\":1e99999",
        ",\"total_cost_usd\":\"NaN\"",
        ",\"total_cost_usd\":1,\"total_cost_usd\":{}",
    ] {
        let raw = format!(
            "{{\"type\":\"result\"{fields}}}\n{{\"type\":\"result\",\"total_cost_usd\":9}}\n"
        );
        assert_eq!(
            result(raw.as_bytes()).unwrap().total_cost_usd,
            None,
            "{fields}"
        );
    }
    assert!(result(b"stderr only\n").is_none());
    assert_eq!(
        result(br#"{"type":"result","total_cost_usd":0.5,"total_cost_usd":0.7500}"#)
            .unwrap()
            .total_cost_usd,
        Some(0.75)
    );
    assert_eq!(
        result(br#"{"type":"result","total_cost_usd":" +0.7500 "}"#)
            .unwrap()
            .total_cost_usd,
        Some(0.75)
    );
}

#[test]
fn cost_strings_mask_registered_numeric_credentials_in_raw_and_escaped_spellings() {
    for secret in ["123456", "0.7500", "+0.7500", "1e-3", "1_000", " 0.7500 "] {
        for escaped in [false, true] {
            let value = if escaped {
                escaped_json_string(secret)
            } else {
                serde_json::to_string(secret).unwrap()
            };
            let raw = format!(
                "{{\"type\":\"result\",\"total_cost_usd\":{value}}}\n{{\"type\":\"result\",\"total_cost_usd\":9}}\n"
            );
            let (public, observed) = projected(raw.as_bytes(), &[secret]);
            assert!(observed.observation.strings_changed);
            let first: Value =
                serde_json::from_slice(public.split(|byte| *byte == b'\n').next().unwrap())
                    .unwrap();
            assert!(
                first["total_cost_usd"].is_string(),
                "redaction never coerces a string to a public primitive"
            );
            assert_ne!(first["total_cost_usd"].as_str(), Some(secret));
            assert!(!std::str::from_utf8(&public).unwrap().contains(secret));
            assert_eq!(
                result(&public).unwrap().total_cost_usd,
                None,
                "masked first cost cannot use private prediction or the later result"
            );
        }
    }
}

#[test]
fn masked_last_duplicate_cost_cannot_reuse_an_earlier_unmasked_value() {
    let raw = format!(
        "{{\"type\":\"result\",\"total_cost_usd\":0.5,\"total_cost_usd\":{}}}\n{{\"type\":\"result\",\"total_cost_usd\":9}}\n",
        escaped_json_string("123456")
    );
    let (public, observed) = projected(raw.as_bytes(), &["123456"]);
    assert!(observed.observation.strings_changed);
    let first = std::str::from_utf8(&public)
        .unwrap()
        .lines()
        .next()
        .unwrap();
    assert_eq!(first.matches("\"total_cost_usd\":").count(), 2);
    assert!(first.contains("\"total_cost_usd\":0.5"));
    assert_eq!(result(&public).unwrap().total_cost_usd, None);
}

#[test]
fn nonsecret_cost_strings_and_giant_numeric_fields_retain_original_spelling() {
    for raw in [
        br#"{"type":"result","total_cost_usd":" +0.7500 "}"#.to_vec(),
        format!(
            "{{\"type\":\"result\",\"total_cost_usd\":{}}}",
            escaped_json_string("0.75")
        )
        .into_bytes(),
        format!(
            "{{\"type\":\"result\",\"total_cost_usd\":\"1{}e-10000\"}}",
            "0".repeat(10000)
        )
        .into_bytes(),
        format!(
            "{{\"type\":\"result\",\"total_cost_usd\":1{}e-10000}}",
            "0".repeat(10000)
        )
        .into_bytes(),
    ] {
        let original = result(&raw).unwrap().total_cost_usd;
        assert!(original.is_some());
        let (public, observed) = projected(&raw, &["unrelated-private-credential"]);
        assert_eq!(
            public, raw,
            "generic matching retains untouched string spelling and primitive numeric lexemes"
        );
        assert!(!observed.observation.changed);
        assert_eq!(result(&public).unwrap().total_cost_usd, original);
    }
}

#[test]
fn finite_decimal_precision_is_not_a_field_size_or_exponent_cap() {
    for text in [
        "0.75".to_owned(),
        "-0".into(),
        "1e-324".into(),
        "2.4703282292062327e-324".into(),
        "1.7976931348623157e308".into(),
        format!("{}75e-2", "0".repeat(10000)),
        format!("1{}e-10000", "0".repeat(10000)),
        format!("1.{}1", "0".repeat(10000)),
    ] {
        assert_eq!(
            number::finite_decimal(text.as_bytes()).unwrap(),
            text.parse::<f64>().ok().filter(|value| value.is_finite())
        );
    }
    assert_eq!(
        number::finite_decimal(format!("0e{}", "9".repeat(10000)).as_bytes()).unwrap(),
        Some(0.0)
    );
    assert_eq!(
        number::finite_decimal(format!("1e{}", "9".repeat(10000)).as_bytes()).unwrap(),
        None
    );
    assert_eq!(
        number::finite_decimal(format!("1e-{}", "9".repeat(10000)).as_bytes()).unwrap(),
        Some(0.0)
    );
    for invalid in [
        "",
        ".",
        "1e",
        "1e+",
        "1__0",
        "1._0",
        "NaN",
        "Infinity",
        "1 garbage",
    ] {
        assert_eq!(number::finite_decimal(invalid.as_bytes()).unwrap(), None);
    }
}

#[test]
fn index_setup_error_never_reports_private_factory_text_or_changes_output() {
    let raw = br#"{"type":"result"}"#;
    let mut output = held(b"");
    let error = project(
        PublicOutputKind::ClaudeStreamJson,
        &held(raw),
        0,
        raw.len() as u64,
        &mut output,
        &SecretValues::default(),
        &mut || Err(io::Error::other("private-factory-value")),
    )
    .err()
    .unwrap();
    assert!(!error.to_string().contains("private-factory-value"));
    assert_eq!(output.metadata().unwrap().len(), 0);
}
