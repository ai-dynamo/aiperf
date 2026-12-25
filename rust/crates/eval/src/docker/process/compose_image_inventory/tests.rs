// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[test]
fn instance_projection_is_project_scoped_read_only_and_has_no_environment() {
    assert_eq!(
        list_arguments("sample-original").expect("arguments"),
        [
            "container",
            "ls",
            "--all",
            "--quiet",
            "--no-trunc",
            "--filter",
            "label=com.docker.compose.project=sample-original"
        ]
    );
    assert!(INSPECT.contains("json .Image"));
    assert!(INSPECT.contains("json .State.Status"));
    assert!(!INSPECT.contains(".Env"));
    assert!(!INSPECT.contains(".Health"));
    assert!(!INSPECT.contains(".Config.Image"));
    for project in ["", "sample\0other"] {
        assert!(list_arguments(project).is_err());
    }
}

#[test]
fn instance_ids_require_complete_untruncated_records_and_actual_eof() {
    let first = "a".repeat(64);
    let second = "b".repeat(64);
    let bytes = format!("{first}\n{second}");
    let mut input = bytes.as_bytes();
    assert_eq!(next_id(&mut input).expect("first"), Some(first));
    assert_eq!(next_id(&mut input).expect("second"), Some(second));
    assert_eq!(next_id(&mut input).expect("eof"), None);
    assert_eq!(next_id(&mut &b""[..]).expect("empty inventory"), None);
    for bad in [
        "\n".into(),
        "a".repeat(12),
        "A".repeat(64),
        format!("{}x\n", "a".repeat(64)),
        format!("{}\r\n", "a".repeat(64)),
    ] {
        assert!(next_id(&mut bad.as_bytes()).is_err());
    }
}

fn observation(service: &str, state: &str) -> serde_json::Value {
    serde_json::json!({
        "container_id": "a".repeat(64),
        "image_id": format!("sha256:{}", "b".repeat(64)),
        "project": "original",
        "service": service,
        "state": state,
    })
}

#[test]
fn exited_and_unbound_instances_remain_plain_observations() {
    for (service, state) in [("init", "exited"), ("", "created"), ("main", "running")] {
        let bytes = serde_json::to_vec(&observation(service, state)).expect("json");
        let value =
            parse_observation(bytes.as_slice(), "original", &"a".repeat(64)).expect("observation");
        assert_eq!(value.service, service);
        assert_eq!(value.state, state);
        assert_eq!(value.image_id, format!("sha256:{}", "b".repeat(64)));
    }
}

#[test]
fn mismatched_malformed_and_extended_inspect_data_are_redacted_errors() {
    for field in ["container_id", "image_id", "project", "state", "extra"] {
        let mut value = observation("main", "running");
        value[field] = "private-mismatched-value".into();
        if field == "state" {
            value[field] = "".into();
        }
        let bytes = serde_json::to_vec(&value).expect("json");
        let error =
            parse_observation(bytes.as_slice(), "original", &"a".repeat(64)).expect_err("invalid");
        assert!(!error.to_string().contains("private-mismatched-value"));
    }
    let mut bytes = serde_json::to_vec(&observation("main", "running")).expect("json");
    bytes.extend_from_slice(b" {}");
    assert!(parse_observation(bytes.as_slice(), "original", &"a".repeat(64)).is_err());
}

#[test]
fn observation_reader_checks_custody_and_does_not_launder_io_failure() {
    let mut input = CheckedRead {
        input: &b"private-data"[..],
        checkpoint: || Err(EvalExecutionError::Cancelled),
    };
    let mut byte = [0_u8];
    let error = input.read(&mut byte).expect_err("cancelled checkpoint");
    assert_eq!(byte, [0]);
    assert!(!error.to_string().contains("private-data"));
    assert!(next_id(&mut input).is_err());
    assert!(parse_observation(input, "original", &"a".repeat(64)).is_err());
}
