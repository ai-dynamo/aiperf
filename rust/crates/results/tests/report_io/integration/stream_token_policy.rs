// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Generic opt-in token policy; no provider schema or execution authority.

use std::fs::File;
use std::io::{self, Read, Seek, Write};

use aiperf_core::fsio::raw_json::JsonTokenKind;
use aiperf_core::model::exchange::redact::SecretValues;
use aiperf_results::report::io::redact_stream::policy::{
    JsonProjectionToken, JsonTokenAction, JsonTokenPolicy,
};
use aiperf_results::report::io::redact_stream::{
    ProjectionFormat, project_member, project_member_with_policy,
};

fn held(bytes: &[u8]) -> File {
    let mut file = tempfile::tempfile().unwrap();
    file.write_all(bytes).unwrap();
    file.rewind().unwrap();
    file
}

#[derive(Default)]
struct RootPolicy {
    kind: Option<bool>,
    conflicting: bool,
    primitives: Vec<JsonTokenKind>,
    nested_role_seen: bool,
}

impl JsonTokenPolicy for RootPolicy {
    fn begin(&mut self) -> io::Result<()> {
        self.kind = None;
        self.conflicting = false;
        Ok(())
    }
    fn inspect(&mut self, token: &JsonProjectionToken<'_>) -> io::Result<()> {
        if !token.is_key
            && token.depth == 0
            && token
                .value_key
                .as_ref()
                .is_some_and(|key| key.matches("kind").unwrap())
        {
            let matched = token.kind == JsonTokenKind::String && token.value.matches("summary")?;
            if self.kind.is_some_and(|prior| prior != matched) {
                self.conflicting = true;
            }
            self.kind = Some(matched);
        }
        if token.kind != JsonTokenKind::String {
            self.primitives.push(token.kind);
        }
        if token.depth == 1
            && token.parent == Some(token.root)
            && token
                .container_key
                .as_ref()
                .is_some_and(|key| key.matches("extension").unwrap())
            && token
                .value_key
                .as_ref()
                .is_some_and(|key| key.matches("secret").unwrap())
        {
            self.nested_role_seen = true;
        }
        Ok(())
    }
    fn action(&mut self, token: &JsonProjectionToken<'_>) -> io::Result<JsonTokenAction> {
        if self.kind != Some(true) || self.conflicting || token.depth != 0 {
            return Ok(JsonTokenAction::Redact);
        }
        let preserve = if token.is_key {
            token.value.matches("kind")? || token.value.matches("count")?
        } else {
            token
                .value_key
                .as_ref()
                .is_some_and(|key| key.matches("kind").unwrap())
                && token.value.matches("summary")?
        };
        Ok(if preserve {
            JsonTokenAction::Keep
        } else {
            JsonTokenAction::Redact
        })
    }
}

#[test]
fn opt_in_scopes_syntax_to_inspected_root_roles_and_keeps_duplicates() {
    let raw = br#"{"kind":"summary","kind":"summary","count":0.7500,"extension":{"secret":"kind","kind":"summary"},"dynamic-kind":"summary","flag":true,"nothing":null}"#;
    let input = held(raw);
    let mut output = held(b"");
    let mut policy = RootPolicy::default();
    project_member_with_policy(
        &input,
        0,
        raw.len() as u64,
        &mut output,
        &SecretValues::new(["kind".into(), "summary".into()]),
        ProjectionFormat::Json,
        &mut tempfile::tempfile,
        &mut policy,
    )
    .unwrap();
    let mut bytes = Vec::new();
    output.read_to_end(&mut bytes).unwrap();
    let text = std::str::from_utf8(&bytes).unwrap();
    assert!(text.starts_with("{\"kind\":\"summary\",\"kind\":\"summary\",\"count\":0.7500,"));
    let decoded: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_ne!(decoded["extension"]["secret"], "kind");
    assert!(
        decoded["extension"]
            .as_object()
            .unwrap()
            .values()
            .all(|value| value.as_str() != Some("summary"))
    );
    assert!(
        decoded
            .as_object()
            .unwrap()
            .iter()
            .filter(|(key, _)| key.starts_with("dynamic-"))
            .all(|(key, value)| !key.contains("kind") && value.as_str() != Some("summary"))
    );
    assert!(policy.nested_role_seen);
    assert_eq!(
        policy.primitives,
        vec![
            JsonTokenKind::Number,
            JsonTokenKind::Boolean,
            JsonTokenKind::Null
        ]
    );
    let mut original = Vec::new();
    input
        .try_clone()
        .unwrap()
        .read_to_end(&mut original)
        .unwrap();
    assert_eq!(original, raw);
}

struct PathPolicy;
impl JsonTokenPolicy for PathPolicy {
    fn inspect(&mut self, _: &JsonProjectionToken<'_>) -> io::Result<()> {
        Ok(())
    }
    fn action(&mut self, token: &JsonProjectionToken<'_>) -> io::Result<JsonTokenAction> {
        if token.object.is_some() && token.matches_path(&[Some("outer"), Some("rows"), None])? {
            if token.is_key && token.value.matches("tag")? {
                return Ok(JsonTokenAction::Keep);
            }
            if !token.is_key
                && token
                    .value_key
                    .as_ref()
                    .is_some_and(|key| key.matches("tag").unwrap())
                && token.value.starts_with("error")?
            {
                return Ok(JsonTokenAction::ReplaceStatic("error"));
            }
        }
        Ok(JsonTokenAction::Redact)
    }
}

#[test]
fn complete_disk_ancestor_path_scopes_static_value_without_private_suffix() {
    let raw = br#"{"outer":{"rows":[{"tag":"error-private","text":"private"}]},"extension":{"outer":{"rows":[{"tag":"error-private"}]}}}"#;
    let mut output = held(b"");
    let observed = project_member_with_policy(
        &held(raw),
        0,
        raw.len() as u64,
        &mut output,
        &SecretValues::new(["tag".into(), "private".into()]),
        ProjectionFormat::Json,
        &mut tempfile::tempfile,
        &mut PathPolicy,
    )
    .unwrap();
    let mut bytes = Vec::new();
    output.read_to_end(&mut bytes).unwrap();
    assert!(observed.strings_changed);
    let text = std::str::from_utf8(&bytes).unwrap();
    assert!(
        text.contains(r#""tag":"error""#),
        "original structural key escape spelling stays intact"
    );
    let decoded: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(decoded["outer"]["rows"][0]["tag"], "error");
    assert!(!text.contains("private"));
    assert!(
        decoded["extension"]["outer"]["rows"][0]
            .get("tag")
            .is_none()
    );
}

#[test]
fn static_key_replacement_fails_closed_without_bypassing_name_reservation() {
    struct KeyReplacement;
    impl JsonTokenPolicy for KeyReplacement {
        fn inspect(&mut self, _: &JsonProjectionToken<'_>) -> io::Result<()> {
            Ok(())
        }
        fn action(&mut self, _: &JsonProjectionToken<'_>) -> io::Result<JsonTokenAction> {
            Ok(JsonTokenAction::ReplaceStatic("structural"))
        }
    }
    let raw = br#"{"private":"value"}"#;
    let mut output = held(b"");
    assert!(
        project_member_with_policy(
            &held(raw),
            0,
            raw.len() as u64,
            &mut output,
            &SecretValues::default(),
            ProjectionFormat::Json,
            &mut tempfile::tempfile,
            &mut KeyReplacement
        )
        .is_err()
    );
    assert_eq!(output.metadata().unwrap().len(), 0);
}

struct NoPreservation;
impl JsonTokenPolicy for NoPreservation {
    fn inspect(&mut self, _: &JsonProjectionToken<'_>) -> io::Result<()> {
        Ok(())
    }
    fn action(&mut self, _: &JsonProjectionToken<'_>) -> io::Result<JsonTokenAction> {
        Ok(JsonTokenAction::Redact)
    }
}

#[test]
fn explicit_noop_matches_generic_bytes_observations_and_errors() {
    for (format, raw) in [
        (ProjectionFormat::Bytes, b"opaque secret".as_slice()),
        (
            ProjectionFormat::Json,
            br#"{"secret":"secret","n":1.2500,"secret":"later"}"#.as_slice(),
        ),
        (
            ProjectionFormat::JsonLines,
            b"{\"secret\":\"secret\"}\n{\"n\":2}\n".as_slice(),
        ),
        (
            ProjectionFormat::Detect,
            b"diagnostic secret\n{\"secret\":\"secret\"}\n".as_slice(),
        ),
        (ProjectionFormat::Json, b"{\"secret\": broken}".as_slice()),
    ] {
        let input = held(raw);
        let secrets = SecretValues::new(["secret".into()]);
        let mut generic = held(b"");
        let mut scoped = held(b"");
        let left = project_member(
            &input,
            0,
            raw.len() as u64,
            &mut generic,
            &secrets,
            format,
            &mut tempfile::tempfile,
        );
        let right = project_member_with_policy(
            &input,
            0,
            raw.len() as u64,
            &mut scoped,
            &secrets,
            format,
            &mut tempfile::tempfile,
            &mut NoPreservation,
        );
        match (left, right) {
            (Ok(left), Ok(right)) => assert_eq!(left, right),
            (Err(left), Err(right)) => {
                assert_eq!(left.kind(), right.kind());
                assert_eq!(left.to_string(), right.to_string());
            }
            other => panic!("generic/scoped boundary differs: {other:?}"),
        }
        let mut left = Vec::new();
        generic.read_to_end(&mut left).unwrap();
        let mut right = Vec::new();
        scoped.read_to_end(&mut right).unwrap();
        assert_eq!(left, right);
    }
}

#[test]
fn conflicting_root_tags_do_not_exempt_unknown_or_nested_text() {
    for raw in [
        br#"{"kind":"summary","kind":"foreign","count":1,"text":"summary"}"#.as_slice(),
        br#"{"kind":"foreign","extension":{"kind":"summary"},"text":"summary"}"#.as_slice(),
    ] {
        let mut output = held(b"");
        project_member_with_policy(
            &held(raw),
            0,
            raw.len() as u64,
            &mut output,
            &SecretValues::new(["kind".into(), "summary".into()]),
            ProjectionFormat::Json,
            &mut tempfile::tempfile,
            &mut RootPolicy::default(),
        )
        .unwrap();
        let mut bytes = String::new();
        output.read_to_string(&mut bytes).unwrap();
        assert!(!bytes.contains("summary"));
        assert!(!bytes.contains("\"kind\""));
    }
}

#[test]
fn policy_failure_is_content_free_and_truncates_output() {
    struct Failure;
    impl JsonTokenPolicy for Failure {
        fn inspect(&mut self, _: &JsonProjectionToken<'_>) -> io::Result<()> {
            Err(io::Error::other("private-source-value"))
        }
        fn action(&mut self, _: &JsonProjectionToken<'_>) -> io::Result<JsonTokenAction> {
            Ok(JsonTokenAction::Keep)
        }
    }
    let raw = b"{\"field\":\"private-source-value\"}";
    let mut output = held(b"");
    let error = project_member_with_policy(
        &held(raw),
        0,
        raw.len() as u64,
        &mut output,
        &SecretValues::default(),
        ProjectionFormat::Json,
        &mut tempfile::tempfile,
        &mut Failure,
    )
    .unwrap_err();
    assert!(!error.to_string().contains("private-source-value"));
    assert_eq!(output.metadata().unwrap().len(), 0);
    assert_eq!(output.stream_position().unwrap(), 0);
}
