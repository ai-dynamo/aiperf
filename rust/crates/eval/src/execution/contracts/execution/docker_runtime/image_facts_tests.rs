// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

use super::*;

const ID: &str = "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

#[test]
fn facts_template_contains_only_identity_and_size() {
    assert_eq!(
        image_facts_template(),
        r#"{"Id":{{json .Id}},"Size":{{json .Size}}}"#
    );
}

#[test]
fn facts_parse_strictly() {
    let facts =
        parse_docker_image_facts(format!(r#"{{"Id":"{ID}","Size":42}}"#).as_bytes()).unwrap();
    assert_eq!(facts.image_id(), ID);
    assert_eq!(facts.size_bytes(), 42);
    for bad in [
        r#"{"Id":"sha256:short","Size":1}"#.to_owned(),
        format!(r#"{{"Id":"{ID}","Size":1,"Extra":1}}"#),
        format!(r#"{{"Id":"{ID}","Size":-1}}"#),
        "x".repeat(IMAGE_FACTS_MAX_BYTES + 1),
    ] {
        assert!(parse_docker_image_facts(bad.as_bytes()).is_err(), "{bad}");
    }
}
