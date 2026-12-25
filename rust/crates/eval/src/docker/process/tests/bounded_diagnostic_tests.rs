// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure bounded diagnostic retention and secret-boundary controls.

#[test]
fn docker_archive_diagnostic_prefix_is_bounded() {
    let diagnostic = vec![b'x'; crate::docker::MAX_DOCKER_COMMAND_OUTPUT_BYTES + 1];
    let mut prefix = Vec::new();
    super::retain_diagnostic_prefix(&mut prefix, &diagnostic);
    assert_eq!(prefix.len(), 4096);
}

#[test]
fn docker_diagnostic_tail_redacts_the_complete_capture_then_bounds_the_tail() {
    let mut retained = Vec::new();
    // Capture retains the WHOLE raw stream (up to the raw budget) with no
    // marker; redaction runs at finalize with the full context intact, so a
    // credential value can never be orphaned from its field name across reads.
    // A `token=` whose value arrives in a LATER read is still masked.
    let mut overflowed = false;
    super::retain_diagnostic_tail(&mut retained, b"token=", &mut overflowed);
    super::retain_diagnostic_tail(&mut retained, b"SECRET-CANARY\n", &mut overflowed);
    // `status:` is a recognized benign field name, so the credential mask
    // ends at the line boundary and the following line survives whole.
    super::retain_diagnostic_tail(
        &mut retained,
        b"status: failed to solve: boom\n",
        &mut overflowed,
    );
    assert!(!overflowed);
    assert_eq!(
        retained,
        b"token=SECRET-CANARY\nstatus: failed to solve: boom\n"
    );
    let diagnostic = super::finalize_tail_diagnostic(retained, false);
    let text = String::from_utf8_lossy(&diagnostic);
    assert!(!text.contains("SECRET-CANARY"));
    assert!(text.contains("token="));
    assert!(text.ends_with("status: failed to solve: boom\n"));

    // The tail bound applies to the REDACTED text, on a char boundary.
    let mut retained = Vec::new();
    let mut overflowed = false;
    let noise = "n".repeat(6000);
    super::retain_diagnostic_tail(
        &mut retained,
        format!("{noise}\nlate-failure-line\n").as_bytes(),
        &mut overflowed,
    );
    let diagnostic = super::finalize_tail_diagnostic(retained, false);
    assert!(diagnostic.len() <= 4096, "{} bytes", diagnostic.len());
    assert!(diagnostic.starts_with(b"<truncated>\n"));
    assert!(diagnostic.ends_with(b"late-failure-line\n"));
    // A stream within the public bound is kept whole with no marker, so exact
    // absence matchers still see their complete diagnostic.
    let mut short = Vec::new();
    let mut short_overflowed = false;
    super::retain_diagnostic_tail(&mut short, b"error: boom\n", &mut short_overflowed);
    assert_eq!(
        super::finalize_tail_diagnostic(short, short_overflowed),
        b"error: boom\n"
    );
}

#[test]
fn docker_diagnostic_tail_overflow_collapses_to_a_fixed_content_free_marker() {
    let mut retained = Vec::new();
    let mut overflowed = false;
    let chunk = vec![b'x'; 1 << 20];
    super::retain_diagnostic_tail(&mut retained, &chunk, &mut overflowed);
    assert!(
        !overflowed,
        "a stream exactly at the raw budget is kept whole"
    );
    assert_eq!(retained.len(), 1 << 20);
    super::retain_diagnostic_tail(&mut retained, b"PRIVATE-CANARY\n", &mut overflowed);
    assert!(overflowed);
    assert_eq!(
        retained,
        b"<truncated: stderr exceeded the diagnostic capture budget>\n"
    );
    // Later reads cannot append content after the overflow marker.
    super::retain_diagnostic_tail(&mut retained, b"late-failure-line\n", &mut overflowed);
    assert_eq!(
        retained,
        b"<truncated: stderr exceeded the diagnostic capture budget>\n"
    );
    let diagnostic = super::finalize_tail_diagnostic(retained, true);
    assert!(!String::from_utf8_lossy(&diagnostic).contains("PRIVATE-CANARY"));
}

/// A stream whose raw 4096-byte cut ends inside URL userinfo, before `@host`.
fn credential_straddling_the_raw_cut() -> Vec<u8> {
    let credential_prefix = "https://user:PRIVATE-CANARY";
    let mut stream = "x".repeat(4096 - credential_prefix.len()).into_bytes();
    stream.extend_from_slice(b"https://user:PRIVATE-CANARY@example.invalid\n");
    stream
}

#[test]
fn complete_capture_redacts_a_credential_straddling_the_raw_cut_before_display() {
    let stream = credential_straddling_the_raw_cut();

    // Control: the raw 4 KiB prefix orphans the password from its `@host`,
    // so redacting after that cut cannot recognize it. This is the ordering
    // a displayed diagnostic must never use.
    let mut prefix = Vec::new();
    super::retain_diagnostic_prefix(&mut prefix, &stream);
    assert!(prefix.ends_with(b"https://user:PRIVATE-CANARY"));
    assert!(
        aiperf_core::model::exchange::redact::redact_error_detail(&String::from_utf8_lossy(
            &prefix
        ))
        .contains("PRIVATE-CANARY"),
        "the control must show the cut-then-redact disclosure"
    );

    // The complete capture keeps the raw stream whole for exact matching,
    // across read boundaries.
    let mut complete = Vec::new();
    let mut has_overflowed = false;
    for chunk in stream.chunks(1000) {
        super::retain_diagnostic_tail(&mut complete, chunk, &mut has_overflowed);
    }
    assert!(!has_overflowed);
    assert_eq!(complete, stream, "raw evidence is retained unredacted");

    // The reported failure redacts the complete capture, then cuts.
    let message = super::docker_command_failure(
        "docker cp",
        "archive-fixture",
        super::EvalExecutionPhase::CollectionHook,
        "exit status: 23",
        &String::from_utf8_lossy(&complete),
    );
    assert!(!message.contains("PRIVATE-CANARY"), "{message}");
    assert!(message.contains("<redacted>@example.invalid"), "{message}");
}

#[test]
fn bounded_redacted_diagnostic_cuts_its_tail_only_after_redaction() {
    // The 4084-byte tail cut of the RAW stream would start inside the
    // password and keep its suffix; redacting the complete stream first masks
    // it entirely, whatever the redacted text's length.
    let credential = "https://user:PRIVATE-CANARY@example.invalid\n";
    let stream = format!("{credential}{}", "y".repeat(4062));
    let raw_tail = &stream[stream.len() - 4084..];
    assert!(raw_tail.starts_with("ANARY@"), "{raw_tail:.40}");

    let diagnostic = super::bounded_redacted_diagnostic(&stream);
    assert!(diagnostic.len() <= 4096, "{} bytes", diagnostic.len());
    assert!(!diagnostic.contains("ANARY"), "{diagnostic:.80}");
    assert!(diagnostic.ends_with('y'));

    // A diagnostic within the bound is kept whole, without a marker.
    assert_eq!(
        super::bounded_redacted_diagnostic(
            "Error response from daemon: No such image: aiperf-eval:trial\n"
        ),
        "Error response from daemon: No such image: aiperf-eval:trial"
    );
}

#[test]
fn file_backed_diagnostic_capture_is_complete_or_withheld() {
    use std::io::Read;

    let budget = crate::docker::MAX_DOCKER_COMMAND_OUTPUT_BYTES;
    let exact = super::read_complete_diagnostic(std::io::repeat(b'x').take(budget as u64))
        .expect("an in-memory capture reads");
    assert_eq!(exact.len(), budget, "a capture at the budget is kept whole");

    let over = super::read_complete_diagnostic(std::io::repeat(b'x').take(budget as u64 + 1))
        .expect("an in-memory capture reads");
    assert_eq!(over, super::WITHHELD_DOCKER_DIAGNOSTIC.as_bytes());
}

#[test]
fn failed_bounded_removal_reports_its_redacted_diagnostic() {
    let stream = credential_straddling_the_raw_cut();
    let error = super::classify_bounded_remove_result(
        "removal-fixture",
        Err(super::EvalExecutionError::ProcessFailure(
            "docker exec exited with exit status: 23".to_owned(),
        )),
        &stream,
        super::DockerRemovalKind::Other,
    )
    .expect_err("a failed removal client is a teardown failure");
    let super::EvalExecutionError::ContainerTeardown { container, reason } = &error else {
        panic!("expected ContainerTeardown, got {error:?}");
    };
    assert_eq!(container, "removal-fixture");
    assert!(reason.contains("docker remove (cleanup"), "{reason}");
    assert!(reason.contains("status=exit status: 23;"), "{reason}");
    assert!(reason.contains("<redacted>@example.invalid"), "{reason}");
    assert!(!reason.contains("PRIVATE-CANARY"), "{reason}");

    // Exact absence still reads the raw diagnostic.
    assert_eq!(
        super::classify_bounded_remove_result(
            "removal-fixture",
            Err(super::EvalExecutionError::ProcessFailure(
                "docker exec exited with exit status: 1".to_owned(),
            )),
            b"Error response from daemon: No such container: removal-fixture\n",
            super::DockerRemovalKind::Other,
        ),
        Ok(super::DockerRemoveStatus::Absent)
    );
}
