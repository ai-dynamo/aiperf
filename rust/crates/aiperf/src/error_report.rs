// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Colorized rendering for top-level CLI failures.
//!
//! Every public command surfaces an `anyhow::Error` at its process boundary
//! through this formatter, so uncaught failures share one look regardless of
//! which command produced them.
//!
//! This boundary also owns credential redaction: it is the layer where
//! commands that route their failures through it are covered, so a command
//! that echoes an operator-supplied URL into its message does not leak the
//! URL's userinfo. Coverage is by construction of the call site, not a global
//! guarantee: a renderer that bypasses this module (for example an
//! interactive loop printing its own diagnostic) must redact through
//! [`redact_rendered`] itself.

use std::fmt::Write as _;

/// Redact credentials from a fully rendered top-level CLI failure.
///
/// A command may echo an operator-supplied URL into an error message — for
/// example `chat`'s `bad url {url}` — and such a URL can carry userinfo
/// (`http://user:pass@host`) or a credential-bearing query. Redacting here,
/// rather than at each call site, closes the whole class: the next command to
/// format a URL into a message is covered without its own redaction call.
///
/// `redact_cli_diagnostic` is a textual, idempotent transform, so applying it
/// to the already-rendered string is correct even when a call site has itself
/// formatted the message, and it composes with the per-subsystem redaction
/// layers (for example `aiperf_core::model::exchange::redact::redact_diagnostic` in the
/// distributed controller) instead of replacing them.
///
/// It differs from `redact_diagnostic` in one way that matters at this
/// boundary: its credential-assignment scan requires an explicit `:`/`=`, so
/// operator-facing prose that merely *names* a header is left alone. The
/// separator-free grammar would otherwise rewrite the oracle's own refusal
/// (`Cannot combine AUTHORIZATION header with AUTH argument or credentials
/// encoded in URL`) into `Cannot combine AUTHORIZATION <redacted>`. The
/// space-separated header form (`Authorization Bearer x`) and `--flag VALUE`
/// still redact, because each is gated on a credential-shaped separator — an
/// auth scheme keyword, or the end of the text / the next option.
pub fn redact_rendered(rendered: String) -> String {
    aiperf_core::model::exchange::redact::redact_cli_diagnostic(rendered)
}

#[cfg(feature = "kube")]
fn api_status_message(status: &kube::core::ErrorResponse) -> String {
    let heading = format!("Kubernetes API {} {}", status.code, status.reason);
    match aiperf_kube::client::api_status_text(status) {
        Some(message) => format!("{heading}: {message}"),
        None => heading,
    }
}

/// The remote Kubernetes Status a cause carries, whether the SDK wrapped it.
#[cfg(feature = "kube")]
fn remote_status<'a>(
    cause: &'a (dyn std::error::Error + 'static),
) -> Option<&'a kube::core::ErrorResponse> {
    match cause.downcast_ref::<kube::Error>() {
        Some(kube::Error::Api(status)) => Some(status),
        _ => cause.downcast_ref::<kube::core::ErrorResponse>(),
    }
}

/// Render native contexts without the SDK's duplicate debug copy of a Status.
pub(crate) fn failure_chain(error: &anyhow::Error) -> String {
    let mut parts = Vec::new();
    for cause in error.chain() {
        #[cfg(feature = "kube")]
        if let Some(status) = remote_status(cause) {
            parts.push(api_status_message(status));
            break;
        }
        parts.push(cause.to_string());
    }
    parts.join(": ")
}

/// Render a dispatch failure with local line framing and remote-API display safety.
///
/// Local diagnostics retain their multiline layout. Kubernetes error chains may
/// contain a remote Status message, so escape that whole redacted chain without
/// replacing the typed error used by exit-code and retry decisions.
pub fn format_dispatch_error(error: &anyhow::Error) -> String {
    let rendered = format!("aiperf: {}", failure_chain(error));
    #[cfg(feature = "kube")]
    if error
        .chain()
        .any(|cause| cause.is::<kube::Error>() || remote_status(cause).is_some())
    {
        return remote_diagnostic_line(rendered);
    }
    format!("{}\n", redact_rendered(rendered))
}

/// Frame a diagnostic that carries remote text as one terminal line.
///
/// Strict redaction runs before terminal escaping, so escaping cannot hide a
/// credential boundary from the redactor; the newline is added last.
#[cfg(feature = "kube")]
pub(crate) fn remote_diagnostic_line(rendered: String) -> String {
    let redacted = aiperf_core::model::exchange::redact::redact_diagnostic(rendered);
    format!("{}\n", aiperf_core::fsio::text::terminal_safe(&redacted))
}

/// Render a top-level CLI error for `eprintln!`: a bold red `aiperf: error`
/// label followed by the message, then each wrapped cause on its own dimmed
/// line. Color follows the shared `aiperf_core::terminal::color` policy, which
/// mirrors anstream's automatic choice (`NO_COLOR` outranking
/// `CLICOLOR_FORCE`, then `CLICOLOR`/`TERM`/`CI` and the TTY) — the same
/// policy the config-validation and comparison-report diagnostics use. Rich
/// console logging owns a separate policy. The rendered text is redacted at
/// this process boundary before it reaches stderr.
pub fn format_error(error: &anyhow::Error) -> String {
    render_error(error, aiperf_core::terminal::color::stderr_color_enabled())
}

/// [`format_error`] with an explicit color choice.
fn render_error(error: &anyhow::Error, color: bool) -> String {
    let mut out = String::new();
    for (index, cause) in error_lines(error).into_iter().enumerate() {
        match (index, color) {
            (0, true) => {
                let _ = write!(out, "\x1b[1;31maiperf: error\x1b[0m: {cause}");
            }
            (0, false) => {
                let _ = write!(out, "aiperf: error: {cause}");
            }
            (_, true) => {
                let _ = write!(out, "\n  \x1b[2mcaused by:\x1b[0m {cause}");
            }
            (_, false) => {
                let _ = write!(out, "\n  caused by: {cause}");
            }
        }
    }
    redact_rendered(out)
}

/// One display line per cause, ending at the first Kubernetes Status.
///
/// The SDK's API error renders the remote Status again through Debug, which
/// can hide credential boundaries from the redactor, so a Status cause is
/// rendered once from its structured fields, strictly redacted and
/// terminal-escaped, and its SDK sources are not repeated.
fn error_lines(error: &anyhow::Error) -> Vec<String> {
    let mut lines = Vec::new();
    for cause in error.chain() {
        #[cfg(feature = "kube")]
        if let Some(status) = remote_status(cause) {
            let redacted =
                aiperf_core::model::exchange::redact::redact_diagnostic(api_status_message(status));
            lines.push(aiperf_core::fsio::text::terminal_safe(&redacted));
            break;
        }
        lines.push(cause.to_string());
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispatch_keeps_local_multiline_layout() {
        let error = anyhow::anyhow!("first line\nsecond line");
        assert_eq!(
            format_dispatch_error(&error),
            "aiperf: first line\nsecond line\n"
        );
    }

    #[cfg(feature = "kube")]
    #[test]
    fn dispatch_escapes_redacted_remote_causes_and_keeps_the_typed_error() {
        for sdk_wrapped in [false, true] {
            let status = kube::core::ErrorResponse {
                status: "Failure".to_owned(),
                message: "filename \u{202e}\u{2028}\x1b[2J\napi_key=diagnostic-secret".to_owned(),
                reason: "Forbidden".to_owned(),
                code: 403,
            };
            let error = if sdk_wrapped {
                anyhow::Error::new(kube::Error::Api(status))
            } else {
                anyhow::Error::new(status)
            }
            .context("fetch artifact");
            assert_eq!(
                failure_chain(&error).matches("diagnostic-secret").count(),
                1
            );
            let rendered = format_dispatch_error(&error);
            assert!(rendered.starts_with("aiperf: fetch artifact: "));
            assert_eq!(rendered.matches('\n').count(), 1);
            assert!(rendered.ends_with('\n'));
            assert!(!rendered.contains(['\u{202e}', '\u{2028}', '\x1b']));
            assert!(!rendered.contains("diagnostic-secret"));
            if sdk_wrapped {
                assert!(error.downcast_ref::<kube::Error>().is_some());
            } else {
                assert!(error.downcast_ref::<kube::core::ErrorResponse>().is_some());
            }
        }
    }

    #[cfg(feature = "kube")]
    #[test]
    fn dispatch_redacts_separator_free_remote_header_values() {
        for message in [
            "X-API-Key diagnostic-secret",
            "Cookie session=diagnostic-secret",
            "ocp-apim-subscription-key diagnostic-secret",
        ] {
            for sdk_wrapped in [false, true] {
                let status = kube::core::ErrorResponse {
                    status: "Failure".to_owned(),
                    message: message.to_owned(),
                    reason: "Forbidden".to_owned(),
                    code: 403,
                };
                let error = if sdk_wrapped {
                    anyhow::Error::new(kube::Error::Api(status))
                } else {
                    anyhow::Error::new(status)
                };
                let rendered = format_dispatch_error(&error);
                assert!(!rendered.contains("diagnostic-secret"), "{rendered:?}");
                assert!(rendered.contains("<redacted>"), "{rendered:?}");
            }
        }
    }

    #[test]
    fn dispatch_keeps_local_header_guidance_as_prose() {
        let message =
            "Cannot combine AUTHORIZATION header with AUTH argument or credentials encoded in URL";
        assert_eq!(
            format_dispatch_error(&anyhow::anyhow!(message)),
            format!("aiperf: {message}\n")
        );
    }

    #[cfg(feature = "kube")]
    #[test]
    fn dispatch_omits_sdk_synthesized_debug_body_text() {
        let body = "gateway failure\napi_key=unparsed-secret";
        let status = kube::core::ErrorResponse {
            status: "502 Bad Gateway".to_owned(),
            message: format!("{body:?}"),
            reason: "Failed to parse error data".to_owned(),
            code: 502,
        };
        let error = anyhow::Error::new(kube::Error::Api(status));
        let rendered = format_dispatch_error(&error);
        assert!(rendered.contains("Kubernetes API 502 Failed to parse error data"));
        assert!(rendered.contains("body omitted"));
        assert!(!rendered.contains("unparsed-secret"));
        assert!(!rendered.contains("gateway failure"));
        assert!(error.downcast_ref::<kube::Error>().is_some());
    }

    #[cfg(feature = "kube")]
    #[test]
    fn dispatch_omits_the_separator_for_a_status_without_a_message() {
        let status = kube::core::ErrorResponse {
            status: "Failure".to_owned(),
            message: String::new(),
            reason: "NotFound".to_owned(),
            code: 404,
        };
        let error = anyhow::Error::new(kube::Error::Api(status)).context("read sweep");
        assert_eq!(
            format_dispatch_error(&error),
            "aiperf: read sweep: Kubernetes API 404 NotFound\n"
        );
    }

    /// The direct and sweep-child create refusals keep the typed SDK error
    /// beneath their native context, so remote Status text is redacted and
    /// escaped here rather than passing through the local branch.
    #[cfg(feature = "kube")]
    #[test]
    fn dispatch_sanitizes_create_refusal_status_text_under_native_context() {
        let status = kube::core::ErrorResponse {
            status: "Failure".to_owned(),
            message: "denied \u{202e}\u{1b}[2J\nX-API-Key probe-secret\n".to_owned(),
            reason: "Invalid".to_owned(),
            code: 422,
        };
        let error = anyhow::Error::new(kube::Error::Api(status))
            .context("create direct JobSet in namespace bench");
        let rendered = format_dispatch_error(&error);
        assert!(
            rendered.starts_with("aiperf: create direct JobSet in namespace bench: Kubernetes API 422 Invalid: denied"),
            "{rendered:?}"
        );
        assert!(!rendered.contains("probe-secret"), "{rendered:?}");
        assert!(!rendered.contains(['\u{202e}', '\x1b']), "{rendered:?}");
        assert_eq!(rendered.matches('\n').count(), 1, "{rendered:?}");

        let gateway = kube::core::ErrorResponse {
            status: "502 Bad Gateway".to_owned(),
            message: format!("{:?}", "gateway failure\napi_key=probe-gateway-secret"),
            reason: "Failed to parse error data".to_owned(),
            code: 502,
        };
        let error = anyhow::Error::new(kube::Error::Api(gateway))
            .context("create sweep child JobSet tuning-0 in namespace bench failed");
        let rendered = format_dispatch_error(&error);
        assert!(!rendered.contains("probe-gateway-secret"), "{rendered:?}");
        assert!(rendered.contains("body omitted"), "{rendered:?}");
    }

    /// The private sweep controller exits through `format_error`. A typed
    /// create refusal must render its Status once, without the SDK's Debug
    /// copy, whose escaped newline hides the credential boundary.
    #[cfg(feature = "kube")]
    #[test]
    fn final_error_renders_a_remote_status_once_without_the_sdk_debug_copy() {
        let credential = kube::core::ErrorResponse {
            status: "Failure".to_owned(),
            message: "denied\napi_key=s3cret \u{202e}\u{1b}[2J".to_owned(),
            reason: "Invalid".to_owned(),
            code: 422,
        };
        let gateway = kube::core::ErrorResponse {
            status: "502 Bad Gateway".to_owned(),
            message: format!("{:?}", "gateway failure\napi_key=gateway-s3cret"),
            reason: "Failed to parse error data".to_owned(),
            code: 502,
        };
        for status in [credential, gateway] {
            let error = anyhow::Error::new(kube::Error::Api(status))
                .context("create sweep child JobSet tuning-0 in namespace bench failed")
                .context("reconcile sweep tuning");
            // Both color choices, independent of the test's terminal: with
            // color on, only the formatter's own SGR sequences may carry ESC.
            let colored = render_error(&error, true);
            let rendered = render_error(&error, false);
            assert_eq!(
                colored
                    .replace("\x1b[1;31m", "")
                    .replace("\x1b[2m", "")
                    .replace("\x1b[0m", ""),
                rendered,
                "{colored:?}"
            );
            assert!(rendered.contains("reconcile sweep tuning"), "{rendered:?}");
            assert!(
                rendered.contains("caused by: Kubernetes API"),
                "{rendered:?}"
            );
            assert_eq!(
                rendered.matches("Kubernetes API").count(),
                1,
                "{rendered:?}"
            );
            assert!(!rendered.contains("s3cret"), "{rendered:?}");
            assert!(!rendered.contains("ErrorResponse"), "{rendered:?}");
            assert!(!rendered.contains(['\u{202e}', '\x1b']), "{rendered:?}");
            assert_eq!(rendered.matches('\n').count(), 2, "{rendered:?}");
        }
    }

    #[test]
    fn plain_error_has_no_escapes_when_color_is_disabled() {
        // stderr_color_enabled() reads the environment/TTY at call time, so this
        // test only exercises the cause-chain formatting shape, not color itself.
        let error = anyhow::anyhow!("root cause").context("outer context");
        let rendered = format_error(&error);
        assert!(rendered.contains("outer context"));
        assert!(rendered.contains("root cause"));
    }

    #[test]
    fn rendered_error_redacts_url_userinfo() {
        // The boundary redacts a credential a command echoed into
        // its message, without disturbing the surrounding diagnostic.
        let error = anyhow::anyhow!("invalid uri character")
            .context("bad url http://user:pa55word@ho st/v1/chat/completions");
        let rendered = format_error(&error);
        assert!(
            !rendered.contains("pa55word"),
            "credential leaked: {rendered}"
        );
        assert!(
            rendered.contains("http://<redacted>@ho st/v1/chat/completions"),
            "the URL stays legible with only the userinfo redacted: {rendered}"
        );
        assert!(rendered.contains("invalid uri character"));
    }

    #[test]
    fn rendered_error_preserves_bracketed_message_text() {
        // The oracle escapes exception text before substituting it into a Rich
        // markup template (the oracle's `cli_utils` escape at its pinned
        // revision) so square brackets in a message survive rendering: a raw
        // `Panel` would parse `[accuracy]` as a style tag and silently drop
        // it, corrupting the missing-lighteval hint from `aiperf[accuracy]` to
        // `aiperf`. The native boundary emits plain text, which has no markup
        // grammar to strip, so the same text must survive verbatim. This pins
        // that equivalence rather than leaving it to be inferred from the
        // absence of a renderer.
        let error = anyhow::anyhow!("Install with: uv pip install 'aiperf[accuracy]'.")
            .context("restart_turn_range[0] must be an integer (got \"x\")");
        let rendered = format_error(&error);
        assert!(
            rendered.contains("aiperf[accuracy]"),
            "the bracketed extra was stripped: {rendered}"
        );
        assert!(
            rendered.contains("restart_turn_range[0]"),
            "the bracketed index was stripped: {rendered}"
        );
    }

    #[test]
    fn rendered_error_leaves_header_naming_prose_intact() {
        // The boundary must not rewrite operator-facing prose that
        // merely names a header. The oracle's own endpoint refusal reads this
        // way, and the separator-free grammar would truncate it.
        let error = anyhow::anyhow!(
            "Cannot combine AUTHORIZATION header with AUTH argument or credentials encoded in URL"
        );
        let rendered = format_error(&error);
        assert!(
            rendered.contains("Cannot combine AUTHORIZATION header with AUTH argument"),
            "the boundary truncated the refusal: {rendered}"
        );
        assert!(!rendered.contains("<redacted>"), "{rendered}");
    }
}
