// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Mooncake JSONL validation for `aiperf validate mooncake-trace`.

use aiperf_workloads::dataset::DatasetError;
use aiperf_workloads::dataset::loaders::trace::validate_mooncake_record;
use serde_json::Value;

/// Validate one authored JSONL record.
///
/// Row rules come from the loader's own decoding
/// ([`validate_mooncake_record`]), so this validator cannot pass a record the
/// streaming loader rejects; `first_record_pending` lets it consume
/// a leading `_format` header record exactly as the loader's first record does.
/// On top of that the CLI keeps the oracle's message-`role` requirement: the
/// oracle's `validate_chat_messages` refuses a role-less entry, while the
/// native loader validates array shape only — a recorded divergence it does not
/// close.
///
/// Returns `Ok(true)` when the record was a consumed `_format` header (metadata,
/// not a data row) and `Ok(false)` when it was a validated data row.
fn validate_row(line: &[u8], origin: &str, first_record_pending: bool) -> Result<bool, String> {
    // `&origin` keeps the `Display` argument sized: `&str` alone would bind
    // `impl Display` to the unsized `str`.
    let consumed_header = match validate_mooncake_record(line, &origin, first_record_pending) {
        Ok(consumed) => consumed,
        // `DatasetError::Validation`'s `Display` prepends an
        // `invalid dataset: ` prefix that is off-domain for a file
        // validator; the reason already names its source line, so render it
        // bare like the role refusal below.
        Err(DatasetError::Validation(reason)) => return Err(reason),
        Err(other) => return Err(other.to_string()),
    };
    if consumed_header {
        return Ok(true);
    }
    // The record already decoded as a mooncake row, so it is a JSON object; a
    // re-parse failure here cannot be a syntax error.
    let Ok(value) = serde_json::from_slice::<Value>(line) else {
        return Ok(false);
    };
    let Some(messages) = value.get("messages").filter(|value| !value.is_null()) else {
        return Ok(false);
    };
    let Some(messages) = messages.as_array() else {
        return Ok(false);
    };
    for (index, message) in messages.iter().enumerate() {
        if !message
            .as_object()
            .is_some_and(|object| object.contains_key("role"))
        {
            return Err(format!(
                "{origin}: Each message must have a 'role' key, but message at index {index} does not"
            ));
        }
    }
    Ok(false)
}

fn validate_mooncake(path: &std::path::Path) -> anyhow::Result<(usize, Vec<String>)> {
    const MAX_ERRORS: usize = 10;
    // Read through the loader's own streaming source rather than re-deriving
    // its rules here. `mooncake_trace` loads a magic-sniffed gzip corpus and
    // frames universal newlines (`\n`, `\r\n`, lone `\r`). Reusing
    // `JsonlLines` gives the validator gzip member decoding, universal-newline
    // framing, the Python-`str.strip` padding set, and the decoded-byte
    // ceiling — all by construction, from the same code the loader runs,
    // instead of a parallel implementation that can drift from it.
    //
    // The `DatasetError` stays in the chain as the `source` rather than being
    // inlined through `Display`: `DatasetError::Io`'s `Display` is the class
    // label only, so inlining it printed "failed to read <path>: dataset I/O
    // error" and dropped the cause, e.g. a corrupt gzip member's decoder
    // framing. The CLI renders every cause on its own `caused by:` line.
    let read_error = |error: DatasetError| {
        anyhow::Error::new(error).context(format!("failed to read {}", path.display()))
    };
    let mut lines =
        aiperf_workloads::dataset::loader::file::JsonlLines::open(path).map_err(read_error)?;
    let mut buffer = Vec::new();
    let mut line_count = 0;
    let mut errors = Vec::new();
    let mut first_record_pending = true;
    while let Some(line_num) = lines.next_line(&mut buffer).map_err(read_error)? {
        // `next_line` already skipped blank records and trimmed framing; this
        // trim shares the loader's Python-`str.strip` padding set.
        let line = aiperf_workloads::dataset::loader::trim_jsonl_line(&buffer);
        // The origin prefixes every reason, loader messages included, so the
        // report names the source line exactly once.
        let origin = format!("Line {line_num}");
        let result = validate_row(line, &origin, first_record_pending);
        // Only the first non-empty record can be a `_format` header, mirroring
        // the streaming loader's first-record state.
        first_record_pending = false;
        match result {
            // A consumed `_format` header is metadata, not a data row.
            Ok(true) => {}
            Ok(false) => line_count += 1,
            Err(reason) => {
                errors.push(reason);
                if errors.len() >= MAX_ERRORS {
                    break;
                }
            }
        }
    }
    Ok((line_count, errors))
}

/// Validate a Mooncake JSONL file and return its row count and up to ten errors.
pub fn validate_mooncake_public(path: &std::path::Path) -> anyhow::Result<(usize, Vec<String>)> {
    validate_mooncake(path)
}

/// Run `aiperf validate mooncake-trace [--input] <path>` over its parsed
/// surface.
pub fn run(args: crate::tools::canonical_options::CanonicalValidateArgs) -> anyhow::Result<i32> {
    let target = args.target;
    let input = args.input;
    let positional_input = args.path;
    match target.as_deref() {
        Some("mooncake-trace") => {}
        Some(t) => {
            return Err(aiperf_core::terminal::output::usage_error(format!(
                "unknown validate target {t:?} (expected mooncake-trace)"
            )));
        }
        None => {
            return Err(aiperf_core::terminal::output::usage_error(
                "validate requires a target (mooncake-trace)",
            ));
        }
    }
    if input.is_some() && positional_input.is_some() {
        return Err(aiperf_core::terminal::output::usage_error(
            "validate takes the trace file once: either positional or --input, not both",
        ));
    }
    let input = input.or(positional_input).ok_or_else(|| {
        aiperf_core::terminal::output::usage_error(
            "validate requires a trace file (positional or --input)",
        )
    })?;
    if !input.is_file() {
        aiperf_core::terminal::output::emit(&format!(
            "Validation failed: {} is not a file.\n",
            input.display()
        ))?;
        return Ok(1);
    }

    let (line_count, errors) = validate_mooncake(&input)?;
    if !errors.is_empty() {
        let mut out = format!("Validation failed with {} error(s):\n", errors.len());
        for err in &errors {
            out.push_str(&format!("  {err}\n"));
        }
        aiperf_core::terminal::output::emit(&out)?;
        return Ok(1);
    }
    aiperf_core::terminal::output::emit(&format!(
        "Validation passed: {line_count} rows are Mooncake-compatible.\n"
    ))?;
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::canonical_options::CanonicalValidateArgs;

    #[test]
    fn rejects_rows_the_mooncake_loader_rejects() {
        // The loader refuses these rows, so the validator must too:
        // an invalid `assistant_responses` value, the renamed `message_mode`
        // key, and a non-object `tools` element among them.
        for (line, expected) in [
            (
                r#"{"messages":[{"role":"user"}],"assistant_responses":"bogus"}"#,
                "must be the string 'recorded' or 'live'",
            ),
            (
                r#"{"assistant_responses":"live","text_input":"x","output_length":4}"#,
                "only supported with 'messages'",
            ),
            (
                r#"{"messages":[{"role":"user"}],"message_mode":"live"}"#,
                "renamed to 'assistant_responses'",
            ),
            (
                r#"{"messages":[{"role":"user"}],"tools":[1]}"#,
                "non-empty array of objects",
            ),
            (
                r#"{"messages":[{"role":"user"}],"tools":[]}"#,
                "non-empty array of objects",
            ),
            (
                r#"{"text_input":"x","tools":[{"type":"function"}]}"#,
                "tools require messages",
            ),
            (
                r#"{"input_length":0,"output_length":4}"#,
                "greater than zero",
            ),
            (
                r#"{"delay":-1,"input_length":4,"output_length":4}"#,
                "must be finite and non-negative",
            ),
            (
                r#"{"input_length":4,"output_length":4,"type":"single_turn"}"#,
                "incompatible with the mooncake_trace loader",
            ),
        ] {
            let error = validate_row(line.as_bytes(), "Line 1", false).expect_err(line);
            assert!(error.contains(expected), "{line}: {error}");
        }
    }

    #[test]
    fn accepts_a_valid_row() {
        for line in [
            r#"{"timestamp":0,"input_length":128,"output_length":32}"#,
            r#"{"timestamp":2000,"text_input":"hi","output_length":16}"#,
            r#"{"timestamp":3000,"messages":[{"role":"user","content":"hi"}],"output_length":8,"session_id":"s-1"}"#,
            r#"{"messages":[{"role":"user"}],"tools":[{"type":"function"}],"output_length":8}"#,
            r#"{"delay":500,"payload":{"model":"m","prompt":"p"},"output_length":4}"#,
            r#"{"messages":[{"role":"user"}],"assistant_responses":"live","output_length":8}"#,
            r#"{"messages":[{"role":"user"}],"assistant_responses":"RECORDED","output_length":8}"#,
        ] {
            validate_row(line.as_bytes(), "Line 1", false)
                .unwrap_or_else(|error| panic!("{line}: {error}"));
        }
    }

    #[test]
    fn trims_record_padding_like_the_loader() {
        // Python `str.strip` — and the loader's `trim_jsonl_line` — also strip
        // U+001C..U+001F, which Unicode does not classify as whitespace, so
        // `str::trim` keeps them. A corpus padded with those bytes runs under
        // `aiperf profile`; the validator must accept the same bytes instead
        // of reporting invalid JSON or counting a padding-only line as a row.
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("control_padded.jsonl");
        let content = concat!(
            "\u{1c}{\"timestamp\":0,\"input_length\":8,\"output_length\":1}\u{1f}\n",
            "\u{1f}\n",
            "{\"timestamp\":1,\"input_length\":8,\"output_length\":1}\n",
        );
        std::fs::write(&path, content.as_bytes()).expect("write");
        let (rows, errors) = validate_mooncake(&path).expect("validate");
        assert!(errors.is_empty(), "{errors:?}");
        // The U+001F-only line is padding, not a record.
        assert_eq!(rows, 2);
    }

    #[test]
    fn keeps_the_oracle_message_role_requirement() {
        // The CLI keeps the oracle's refusal of role-less entries rather
        // than widening to the loader's array-shape check.
        let error = validate_row(
            br#"{"messages":[{"content":"x"}],"output_length":8}"#,
            "Line 1",
            false,
        )
        .expect_err("a role-less message must be rejected");
        assert!(error.contains("must have a 'role' key"), "{error}");
    }

    #[test]
    fn consumes_a_leading_format_header_like_the_loader() {
        // The loader loads a trace whose first record is a `_format`
        // header; the validator must accept the same file rather than refuse
        // the header line as a mode-less row.
        validate_row(
            br#"{"_format":{"id":"mooncake_trace","format_version":1}}"#,
            "Line 1",
            true,
        )
        .expect("a leading header is consumed");
        // The header is only special as the first record.
        let error = validate_row(
            br#"{"_format":{"id":"mooncake_trace","format_version":1}}"#,
            "Line 1",
            false,
        )
        .expect_err("a header shape is not a data row");
        assert!(error.contains("exactly one of"), "{error}");
    }

    #[test]
    fn rejects_positional_and_flag_input_together() {
        let error = run(CanonicalValidateArgs {
            target: Some("mooncake-trace".to_owned()),
            path: Some("a.csv".into()),
            input: Some("b.csv".into()),
        })
        .expect_err("double input must be rejected");
        assert!(
            error
                .to_string()
                .contains("either positional or --input, not both"),
            "{error}"
        );
    }

    #[test]
    fn missing_input_names_both_forms() {
        let error = run(CanonicalValidateArgs {
            target: Some("mooncake-trace".to_owned()),
            ..CanonicalValidateArgs::default()
        })
        .expect_err("missing input must be rejected");
        assert!(
            error
                .to_string()
                .contains("requires a trace file (positional or --input)"),
            "{error}"
        );
    }

    #[test]
    fn unknown_target_is_rejected() {
        let error = run(CanonicalValidateArgs {
            target: Some("bogus-target".to_owned()),
            ..CanonicalValidateArgs::default()
        })
        .expect_err("unknown target must fail");
        assert!(
            error.to_string().contains("unknown validate target"),
            "{error}"
        );
    }

    #[test]
    fn validates_a_gzip_corpus_the_loader_accepts() {
        // The `mooncake_trace` loader reads a magic-sniffed gzip corpus through
        // `JsonlLines`; the validator decoded the file as text and refused it
        // with "stream did not contain valid UTF-8". Both forms must report the
        // same rows.
        //
        // The gzip member below is `content` at mtime 0 (a fixed, checked-in
        // byte sequence, so the test needs no compression dependency).
        const CONTENT: &str = "{\"timestamp\":0,\"input_length\":128,\"output_length\":32}\n\
                               {\"timestamp\":1000,\"input_length\":64,\"output_length\":16}\n";
        const GZIPPED: &[u8] = &[
            0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x03, 0xab, 0x56, 0x2a, 0xc9,
            0xcc, 0x4d, 0x2d, 0x2e, 0x49, 0xcc, 0x2d, 0x50, 0xb2, 0x32, 0xd0, 0x51, 0xca, 0xcc,
            0x2b, 0x28, 0x2d, 0x89, 0xcf, 0x49, 0xcd, 0x4b, 0x2f, 0xc9, 0x50, 0xb2, 0x32, 0x34,
            0xb2, 0xd0, 0x51, 0xca, 0x2f, 0x2d, 0x41, 0x16, 0x33, 0x36, 0xaa, 0xe5, 0xaa, 0x46,
            0xd6, 0x65, 0x68, 0x60, 0x80, 0xa1, 0xd1, 0xcc, 0x04, 0x43, 0x9f, 0xa1, 0x59, 0x2d,
            0x17, 0x00, 0x5e, 0xc6, 0xa7, 0xff, 0x6e, 0x00, 0x00, 0x00,
        ];

        let directory = tempfile::tempdir().unwrap();
        let plain = directory.path().join("trace.jsonl");
        std::fs::write(&plain, CONTENT).unwrap();
        let gzipped = directory.path().join("trace.jsonl.gz");
        std::fs::write(&gzipped, GZIPPED).unwrap();

        assert_eq!(validate_mooncake(&plain).unwrap(), (2, Vec::new()));
        assert_eq!(validate_mooncake(&gzipped).unwrap(), (2, Vec::new()));
    }

    #[test]
    fn a_corrupt_gzip_corpus_reports_the_decoder_cause() {
        // `AIPERF_DATASET_MAX_DECODED_BYTES` is process-global and read by
        // `JsonlLines::open`; the child runs with it unset so an ambient value
        // can neither refuse this corpus first nor stand in for the decode
        // failure under test.
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(a_corrupt_gzip_corpus_reports_the_decoder_cause)
            ),
            &[("AIPERF_DATASET_MAX_DECODED_BYTES", None)],
        ) {
            return;
        }

        // gzip magic and deflate method with reserved flag bits set: the
        // magic sniff selects the gzip decoder, which rejects the header.
        let directory = tempfile::tempdir().unwrap();
        let gzipped = directory.path().join("trace.jsonl.gz");
        std::fs::write(&gzipped, [0x1f_u8, 0x8b, 0x08, 0xe0, 0, 0, 0, 0, 0, 0xff]).unwrap();

        let error = validate_mooncake(&gzipped).expect_err("a corrupt gzip corpus must fail");
        // The whole chain, as the CLI renders it. Inlining the `DatasetError`
        // through `Display` printed only "dataset I/O error" after the path.
        let message = format!("{error:#}");
        assert!(
            message.contains("failed to read") && message.contains("trace.jsonl.gz"),
            "{message}"
        );
        assert!(
            message.contains("could not be decoded"),
            "the gzip decoder framing must reach the rendered chain: {message}"
        );
        assert!(
            message.contains("invalid gzip header"),
            "the decoder's own cause must reach the rendered chain: {message}"
        );
    }

    #[test]
    fn refuses_a_malformed_decoded_ceiling_on_a_plain_corpus() {
        // `AIPERF_DATASET_MAX_DECODED_BYTES` is process-global, so the body
        // runs in a fresh child process: a parallel test in this binary would
        // otherwise observe the malformed value. The parent spawns that child
        // and returns here.
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(refuses_a_malformed_decoded_ceiling_on_a_plain_corpus)
            ),
            &[("AIPERF_DATASET_MAX_DECODED_BYTES", Some("invalid"))],
        ) {
            return;
        }

        let directory = tempfile::tempdir().unwrap();
        let plain = directory.path().join("trace.jsonl");
        std::fs::write(
            &plain,
            "{\"timestamp\":0,\"input_length\":128,\"output_length\":32}\n",
        )
        .unwrap();

        // The corpus is otherwise valid, so only the malformed ceiling can
        // refuse it. `JsonlLines::open` validates the variable for plain and
        // gzip inputs alike, and the error must name it.
        let error = validate_mooncake(&plain).expect_err("a malformed ceiling must be refused");
        // The whole chain, as the CLI renders it: the read failure is the
        // context and the `DatasetError` naming the variable is its cause.
        let message = format!("{error:#}");
        assert!(
            message.contains("AIPERF_DATASET_MAX_DECODED_BYTES"),
            "{message}"
        );
    }

    #[test]
    fn reports_invalid_utf8_as_a_row_diagnostic() {
        // A plain corpus whose second record is not valid UTF-8. Reading the
        // file as text failed the whole file (`stream did not contain valid
        // UTF-8`); the streaming source hands the bytes to the row decoder, so
        // the failure is a row diagnostic naming the line, like every other
        // bad row.
        let directory = tempfile::tempdir().unwrap();
        let plain = directory.path().join("trace.jsonl");
        let mut bytes = b"{\"timestamp\":0,\"input_length\":128,\"output_length\":32}\n".to_vec();
        bytes.extend_from_slice(b"{\"text_input\":\"\xff\"}\n");
        std::fs::write(&plain, &bytes).unwrap();

        let (rows, errors) =
            validate_mooncake(&plain).expect("a row-level failure is not a read error");
        assert_eq!(rows, 1);
        assert_eq!(errors.len(), 1, "{errors:?}");
        assert!(errors[0].starts_with("Line 2:"), "{}", errors[0]);
        assert!(errors[0].contains("invalid JSON"), "{}", errors[0]);
    }
}
