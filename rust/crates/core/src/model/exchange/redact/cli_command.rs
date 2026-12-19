// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Credential-safe CLI command text for the strict runner process boundary,
//! export metadata, and eval adapter diagnostics.
//!
//! Factory errors may include authored URLs or serialized header fragments.
//! Every typed terminal/validation diagnostic passes through this module before
//! crossing stdout; redaction is independent of the local subprocess writer.

use std::sync::LazyLock;

use regex::Regex;

use super::redact_diagnostic;

const REDACTED: &str = "<redacted>";

static CLI_SECRET_OPTION: LazyLock<Regex> = LazyLock::new(|| {
    crate::literal_regex::literal_regex(
        r#"(?i)(--(?:api[-_]?key|access[-_]?token|auth[-_]?token|bearer[-_]?token|token|secret|password)(?:\s+|=))('[^']*'|"[^"]*"|[^\s]+)"#,
    )
});

/// Remove credential values from a protocol-supplied CLI command.
///
/// Command options frequently use a whitespace value rather than the
/// assignment syntax diagnostics already recognize. Reuse the diagnostic
/// redaction first for URLs and headers, then cover those option forms.
/// The `--extra-inputs` window redacts request-body extras the same way:
/// the MLflow/W&B `cli_command` params derive from this output.
pub fn redact_cli_command(value: impl AsRef<str>) -> String {
    let diagnostic = redact_diagnostic(value);
    let options = CLI_SECRET_OPTION
        .replace_all(&diagnostic, |capture: &regex::Captures<'_>| {
            // The CLI producer quotes its public marker. Preserve that exact
            // metadata so a quote-only change cannot invent an execution slot.
            // Only shell separators end a quoted value; other Unicode
            // whitespace can join a suffix to the same credential token.
            let is_complete_value = capture.get(2).is_some_and(|value| {
                diagnostic[value.end()..]
                    .chars()
                    .next()
                    .is_none_or(|ch| matches!(ch, ' ' | '\t' | '\n'))
            });
            if is_complete_value
                && matches!(
                    &capture[2],
                    "<redacted>" | "'<redacted>'" | "\"<redacted>\""
                )
            {
                capture[0].to_owned()
            } else {
                format!("{}{REDACTED}", &capture[1])
            }
        })
        .into_owned();
    let extras = super::redact_cli_extra_inputs(&options);
    redact_cli_query_parameters(&extras)
}

/// Redact credential-bearing query values without normalizing the command.
///
/// The command is not parsed as shell input because that would change its
/// representation in MLflow. Instead, query names are decoded only for
/// classification, while raw names, benign values, parameter ordering, and
/// fragments remain byte-for-byte intact.
fn redact_cli_query_parameters(command: &str) -> String {
    let mut redacted = String::with_capacity(command.len());
    let mut cursor = 0;

    while let Some(offset) = command[cursor..].find('?') {
        let query_start = cursor + offset;
        redacted.push_str(&command[cursor..=query_start]);

        let query_end = query_end(command, query_start + 1);
        redact_query(&mut redacted, &command[query_start + 1..query_end]);

        if command.as_bytes().get(query_end) == Some(&b'#') {
            let fragment_end = token_end(command, query_end + 1);
            redacted.push_str(&command[query_end..fragment_end]);
            cursor = fragment_end;
        } else {
            cursor = query_end;
        }
    }

    redacted.push_str(&command[cursor..]);
    redacted
}

fn query_end(value: &str, start: usize) -> usize {
    value[start..]
        .bytes()
        .position(|byte| byte == b'#' || is_cli_token_boundary(byte))
        .map_or(value.len(), |offset| start + offset)
}

fn token_end(value: &str, start: usize) -> usize {
    value[start..]
        .bytes()
        .position(is_cli_token_boundary)
        .map_or(value.len(), |offset| start + offset)
}

fn is_cli_token_boundary(byte: u8) -> bool {
    byte.is_ascii_whitespace() || matches!(byte, b'\'' | b'"')
}

fn redact_query(redacted: &mut String, query: &str) {
    for (index, parameter) in query.split('&').enumerate() {
        if index > 0 {
            redacted.push('&');
        }
        match parameter.split_once('=') {
            Some((name, _)) if is_sensitive_query_parameter_name(name) => {
                redacted.push_str(name);
                redacted.push('=');
                redacted.push_str(REDACTED);
            }
            _ => redacted.push_str(parameter),
        }
    }
}

/// One matcher for every surface (the `crate::model::exchange::redact` contract), so
/// the boundary cannot disagree with the artifact writers.
fn is_sensitive_query_parameter_name(name: &str) -> bool {
    super::is_sensitive_query_parameter_name(name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redacts_cli_secret_options_without_corrupting_benign_options() {
        let command = concat!(
            "aiperf profile --api-key api-secret --auth-token=auth-secret ",
            "--token 'token-secret' --header \"Authorization: Bearer header-secret\" ",
            "--header X-Api-Key:key-secret --tokenizer builtin --token-count 64"
        );

        let redacted = redact_cli_command(command);

        for secret in [
            "api-secret",
            "auth-secret",
            "token-secret",
            "header-secret",
            "key-secret",
        ] {
            assert!(!redacted.contains(secret), "leaked {secret:?}: {redacted}");
        }
        assert!(redacted.contains("--tokenizer builtin"));
        assert!(redacted.contains("--token-count 64"));
        assert_eq!(redact_cli_command(&redacted), redacted);
    }

    #[test]
    fn public_cli_secret_markers_preserve_their_original_quoting() {
        for option in ["--api-key ", "--api-key=", "--api_key ", "--AUTH-TOKEN="] {
            for value in ["<redacted>", "'<redacted>'", "\"<redacted>\""] {
                let command =
                    format!("aiperf profile {option}{value} --tokenizer builtin --token-count 64");
                assert_eq!(redact_cli_command(&command), command);
            }
        }
    }

    #[test]
    fn only_exact_public_cli_secret_markers_are_preserved() {
        for (value, expected) in [
            ("<redacted>credential-canary", "<redacted>"),
            ("'<redacted> credential-canary'", "'<redacted>'"),
            ("\"credential-canary <redacted>\"", "\"<redacted>\""),
            ("'[REDACTED:env-sourced] credential-canary'", "'<redacted>'"),
            (
                "'<aiperf-local-secret-v1> credential-canary'",
                "'<redacted>'",
            ),
        ] {
            let command = format!("aiperf profile --api-key {value} --tokenizer builtin");
            let redacted = redact_cli_command(&command);
            assert!(!redacted.contains("credential-canary"), "{redacted}");
            assert_eq!(
                redacted,
                format!("aiperf profile --api-key {expected} --tokenizer builtin")
            );
            assert_eq!(redact_cli_command(&redacted), redacted);
        }
    }

    #[test]
    fn quoted_real_cli_credentials_retain_diagnostic_redaction_framing() {
        // The diagnostic prepass already replaces real credentials with a
        // quote-framed public marker. Privacy stays unchanged; retaining that
        // framing is intentional, not byte-for-byte old CLI rendering.
        for option in ["--api-key ", "--api-key="] {
            for (value, expected) in [
                ("'credential-canary'", "'<redacted>'"),
                ("\"credential-canary\"", "\"<redacted>\""),
            ] {
                let command = format!("aiperf profile {option}{value} --tokenizer builtin");
                let redacted = redact_cli_command(&command);
                assert!(!redacted.contains("credential-canary"), "{redacted}");
                assert_eq!(
                    redacted,
                    format!("aiperf profile {option}{expected} --tokenizer builtin")
                );
                assert_eq!(redact_cli_command(&redacted), redacted);
            }
        }
    }

    #[test]
    fn quoted_public_marker_prefixes_are_not_redaction_fixed_points() {
        for option in ["--api-key ", "--api-key="] {
            for value in [
                "'<redacted>'credential-canary",
                "\"<redacted>\"credential-canary",
                "'<redacted>'<aiperf-local-secret-v1>",
                "\"<redacted>\"[REDACTED:env-sourced]",
            ] {
                let command = format!("aiperf profile {option}{value}");
                assert_ne!(redact_cli_command(&command), command);
            }
        }
    }

    #[test]
    fn shell_separators_complete_quoted_public_cli_markers() {
        for option in ["--token ", "--token=", "--api-key ", "--api-key="] {
            for value in ["'<redacted>'", "\"<redacted>\""] {
                for separator in [' ', '\t', '\n'] {
                    let command =
                        format!("aiperf profile {option}{value}{separator}--tokenizer builtin");
                    assert_eq!(redact_cli_command(&command), command);
                }
            }
        }
    }

    #[test]
    fn non_shell_whitespace_cannot_complete_quoted_public_cli_markers() {
        for option in ["--token ", "--token=", "--api-key ", "--api-key="] {
            for value in ["'<redacted>'", "\"<redacted>\""] {
                for separator in ['\r', '\u{b}', '\u{c}', '\u{a0}', '\u{2000}'] {
                    for suffix in [
                        "credential-canary",
                        "<aiperf-local-secret-v1>",
                        "[REDACTED:env-sourced]",
                    ] {
                        let command = format!("aiperf profile {option}{value}{separator}{suffix}");
                        assert_ne!(
                            redact_cli_command(&command),
                            command,
                            "non-shell separator {separator:?} joined to a credential suffix"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn redacts_extra_inputs_credentials_in_window_and_inline_forms() {
        // The command string persisted in the MLflow/W&B params must
        // not carry request-body extra credentials in any authored form.
        let command = concat!(
            "aiperf profile --extra-inputs 'api_key:secret-extra-1' ",
            "--extra-inputs ignore_eos:true min_tokens:secret-extra-2 ",
            "--extra-inputs='{\"token\": \"secret-extra-3\", \"keep\": 1}' ",
            "--model 'mock' --concurrency 2"
        );

        let redacted = redact_cli_command(command);

        for secret in ["secret-extra-1", "secret-extra-2", "secret-extra-3"] {
            assert!(!redacted.contains(secret), "leaked {secret:?}: {redacted}");
        }
        for expected in [
            "--extra-inputs 'api_key:<redacted>'",
            "--extra-inputs ignore_eos:true min_tokens:<redacted>",
            // The diagnostic pass redacts a simple top-level JSON key first,
            // preserving the token's spacing; the serde walk re-serializes
            // only when it owns the redaction (nested keys).
            "--extra-inputs='{\"token\": \"<redacted>\", \"keep\": 1}'",
            "--model 'mock' --concurrency 2",
        ] {
            assert!(redacted.contains(expected), "lost {expected}: {redacted}");
        }
        assert_eq!(redact_cli_command(&redacted), redacted);
    }

    #[test]
    fn redacts_signed_url_query_values_without_normalizing_cli_commands() {
        let command = concat!(
            "aiperf profile --url 'https://bucket.test/input?",
            "X-Amz-Signature=raw-case-secret&keep=one#preserved-fragment' ",
            "--url \"https://bucket.test/second?",
            "x-AmZ-sIgNaTuRe=mixed-case-secret&",
            "X%2dAmz%2dSignature=encoded%2Dvalue&region=us-west#second-fragment\" ",
            "--tokenizer builtin --token-count 64"
        );

        let redacted = redact_cli_command(command);

        for secret in ["raw-case-secret", "mixed-case-secret", "encoded%2Dvalue"] {
            assert!(!redacted.contains(secret), "leaked {secret:?}: {redacted}");
        }
        assert_eq!(
            redacted,
            concat!(
                "aiperf profile --url 'https://bucket.test/input?",
                "X-Amz-Signature=<redacted>&keep=one#preserved-fragment' ",
                "--url \"https://bucket.test/second?",
                "x-AmZ-sIgNaTuRe=<redacted>&",
                "X%2dAmz%2dSignature=<redacted>&region=us-west#second-fragment\" ",
                "--tokenizer builtin --token-count 64"
            )
        );
        assert_eq!(redact_cli_command(&redacted), redacted);
    }
}
