// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! URL-userinfo credential extraction for HTTP endpoint URLs.
//!
//! Ports the pinned oracle's exact pipeline — yarl 1.24.5 `split_netloc`,
//! the incremental-UTF8 `UNQUOTER`, and aiohttp 3.14.3's request-path
//! derivation (`strip_auth_from_url` → `_basic_auth_no_warn` →
//! `BasicAuth.encode` → `encode_basic_auth`), all re-probed live against
//! the pinned venv (oracle 62510dc2b) with a raw loopback capture:
//!
//! - No `@`, or a bare `@` with empty userinfo and no colon: NO Authorization.
//! - `user@` → `user:`; `user:@` → `user:`; `:@` → `:`; `:pass@` → `:pass`.
//! - Valid `%XX` escapes decode as UTF-8 (multi-byte sequences included);
//!   a byte that fails UTF-8 decoding is preserved as its literal `%XX` text;
//!   a literal byte flushes a pending incomplete run, emitting the run's
//!   source text before the literal.
//! - The decoded LOGIN must not contain `:` (the password may); a violation
//!   fails closed pre-wire with the oracle's RFC 7617 message.
//! - Credentials encode latin-1 (one byte per char); a decoded char above
//!   U+00FF (e.g. `€` from `%E2%82%AC`) fails closed pre-wire, matching the
//!   oracle's `UnicodeEncodeError` at request construction.
//!
//! Detection is textual because the `url` crate's parser discards the fully
//! empty `:@` marker (`Url::parse("http://:@h")` reserializes to
//! `http://h`), so a parsed `Url` cannot distinguish "explicitly empty" from
//! "absent".
//!
//! This crate owns the derivation because every transport seam needs it: the
//! endpoint binding (inference requests), readiness probes, the WebSocket
//! upgrade, and the polling content download all derive per the URL each one
//! actually dials — the oracle's per-request `strip_auth_from_url`.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;

use crate::model::exchange::measure::ErrorDetails;

/// The `Authorization` header value derived from a raw URL's userinfo.
///
/// The authority span runs from after the scheme (or the string start when
/// scheme-less, matching the wire layer's `http://` default) to the first
/// `/`, `?`, or `#`; userinfo ends at its LAST `@` — a host cannot contain a
/// literal `@`, so the last one separates credentials.
///
/// `Ok(None)` is the oracle's no-auth outcome: no `@` marker, or a bare `@`
/// whose userinfo is empty with no colon (yarl's `raw_user`/`raw_password`
/// are both None there). `Err` is a pre-wire failure (decoded colon in the
/// login, or a decoded character outside latin-1), raised at preparation the
/// way the oracle raises at request construction.
pub fn raw_url_userinfo_basic(raw: &str) -> Result<Option<String>, ErrorDetails> {
    let after_scheme = match raw.find("://") {
        Some(index) => &raw[index + 3..],
        None => raw,
    };
    let authority_end = after_scheme
        .find(['/', '?', '#'])
        .unwrap_or(after_scheme.len());
    let authority = &after_scheme[..authority_end];
    let Some(at) = authority.rfind('@') else {
        return Ok(None);
    };
    let userinfo = &authority[..at];
    // yarl split_netloc: user/password partition at the FIRST colon; an empty
    // user becomes None; the password is None unless a colon was present.
    let (raw_user, raw_password) = match userinfo.split_once(':') {
        Some((user, password)) => ((!user.is_empty()).then_some(user), Some(password)),
        None => ((!userinfo.is_empty()).then_some(userinfo), None),
    };
    // aiohttp BasicAuth.from_url: no auth iff both raw parts are None — no
    // `@`, or the bare-`@` empty-no-colon shape. `:@` derives because the
    // empty password is present.
    if raw_user.is_none() && raw_password.is_none() {
        return Ok(None);
    }
    let user = raw_user.map(yarl_unquote).unwrap_or_default();
    let password = raw_password.map(yarl_unquote).unwrap_or_default();
    if user.contains(':') {
        return Err(ErrorDetails::other(
            r#"A ":" is not allowed in login (RFC 7617#section-2)"#,
        ));
    }
    // latin-1: one byte per char; anything above U+00FF fails closed the way
    // the oracle's `UnicodeEncodeError` fires at request construction.
    let mut bytes = Vec::with_capacity(user.len() + 1 + password.len());
    for ch in user
        .chars()
        .chain(std::iter::once(':'))
        .chain(password.chars())
    {
        let point = ch as u32;
        if point > 0xFF {
            // The offending character is part of the credential: the
            // diagnostic names the failure, never the character or its code
            // point, because this error reaches stderr, logs and scrape
            // records that carry no secret provenance for it.
            return Err(ErrorDetails::other(
                "a URL credential character is outside the latin-1 range the endpoint's \
                 Basic auth encoding uses (Python AIPerf raises UnicodeEncodeError before the wire)",
            ));
        }
        bytes.push(point as u8);
    }
    Ok(Some(format!("Basic {}", STANDARD.encode(bytes))))
}

/// Port of yarl 1.24.5 `_Unquoter` (the plain `UNQUOTER`: no qs, no plus).
///
/// Consecutive `%XX` escapes accumulate decoded bytes; each new byte trials
/// to complete the pending UTF-8 sequence. On success the character is
/// emitted. On an invalid sequence the pending escapes' SOURCE text is
/// emitted literally, the current byte is retried alone, and if it is also
/// invalid its own `%XX` text is emitted literally. A literal byte flushes a
/// pending run the same way (emit source, then copy the literal). A bare `%`
/// or truncated escape passes through untouched, and raw text between escapes
/// (including multi-byte characters) copies through unchanged.
fn yarl_unquote(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(bytes.len());
    // Bytes of the in-progress multi-byte character, plus the input offset of
    // the '%' that started the run (so the run's source can be emitted).
    let mut pending: Vec<u8> = Vec::new();
    let mut pending_start = 0_usize;
    let mut index = 0_usize;
    while index < bytes.len() {
        let escaped = bytes[index] == b'%'
            && index + 2 < bytes.len()
            && bytes[index + 1].is_ascii_hexdigit()
            && bytes[index + 2].is_ascii_hexdigit();
        if !escaped {
            // yarl flushes a pending incomplete escape run at ANY literal byte:
            // the run's SOURCE text is emitted
            // literally, then the literal copies through. Without the flush a
            // pending `%C3` would merge across the literal with a later escape
            // (`%C3x%A9` → `xé`); the oracle preserves `%C3x%A9` — live-probed
            // on the wire as `Basic dSVDM3glQTk6cA==`.
            if !pending.is_empty() {
                out.push_str(&input[pending_start..index]);
                pending.clear();
            }
            let Some(ch) = input[index..].chars().next() else {
                break;
            };
            out.push(ch);
            index += ch.len_utf8();
            continue;
        }
        // Both digits were checked as ASCII hex above.
        let byte = (hex_digit_value(bytes[index + 1]) << 4) | hex_digit_value(bytes[index + 2]);
        if pending.is_empty() {
            pending_start = index;
        }
        pending.push(byte);
        index += 3;
        match std::str::from_utf8(&pending) {
            Ok(valid) => {
                out.push_str(valid);
                pending.clear();
            }
            Err(error) if error.error_len().is_none() => {
                // Incomplete sequence: accumulate the next escape's byte.
            }
            Err(_) => {
                // Emit the pending run's SOURCE minus the current escape
                // literally, then retry the current byte alone.
                // The current escape's byte was pushed just above.
                let Some(last) = pending.pop() else {
                    continue;
                };
                if !pending.is_empty() {
                    out.push_str(&input[pending_start..index - 3]);
                    pending.clear();
                }
                match std::str::from_utf8(&[last]) {
                    Ok(valid) => out.push_str(valid),
                    Err(error) if error.error_len().is_none() => {
                        // A lone starter byte: keep it pending so it can
                        // complete against the NEXT escape (yarl's buffered
                        // decoder does exactly this).
                        pending.push(last);
                        pending_start = index - 3;
                    }
                    Err(_) => {
                        out.push_str(&input[index - 3..index]);
                    }
                }
            }
        }
    }
    // A pending incomplete sequence at end of input is emitted as its source.
    if !pending.is_empty() {
        out.push_str(&input[pending_start..]);
    }
    out
}

/// The value of one ASCII hex digit (`0` for any other byte).
fn hex_digit_value(digit: u8) -> u8 {
    match digit {
        b'0'..=b'9' => digit - b'0',
        b'a'..=b'f' => digit - b'a' + 10,
        b'A'..=b'F' => digit - b'A' + 10,
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn userinfo_derives_basic_exactly_like_the_oracle() {
        // Every row re-probed against the pinned oracle's wire (aiohttp
        // 3.14.3, raw loopback capture; the interleaving rows match the
        // delta receipt 964f73fa).
        let cases = [
            ("http://user:pass@h:8000/v1", "Basic dXNlcjpwYXNz"),
            ("http://user@h:8000", "Basic dXNlcjo="),
            ("http://user:@h:8000", "Basic dXNlcjo="),
            ("http://:pass@h:8000", "Basic OnBhc3M="),
            ("http://:@h:8000/", "Basic Og=="),
            (
                "http://user%40corp:p%3Ass@h:8000/",
                "Basic dXNlckBjb3JwOnA6c3M=",
            ),
            ("user:pass@host:8000", "Basic dXNlcjpwYXNz"),
            ("https://u:p@[::1]:443/v1", "Basic dTpw"),
            ("http://u:p@h/path?x=@y", "Basic dTpw"),
            // Latin-1 derivation: é as ONE byte.
            ("http://us%C3%A9r:p@h/", "Basic dXPpcjpw"),
            ("http://usér:p@h/", "Basic dXPpcjpw"),
            // Colon in the password is legal.
            ("http://u:p%3Aq@h/", "Basic dTpwOnE="),
            // Malformed escapes preserve their literal source text.
            ("http://u%FFx:p@h/", "Basic dSVGRng6cA=="),
            ("http://u%:p@h/", "Basic dSU6cA=="),
            // A literal byte flushes a pending incomplete escape run: yarl
            // emits the run's source before the literal, so these preserve
            // their escapes verbatim (all four re-probed on the oracle's
            // wire for the delta rechecks).
            ("http://u%C3x%A9:p@h/", "Basic dSVDM3glQTk6cA=="),
            ("http://u%C3%20%A9:p@h/", "Basic dSVDMyAlQTk6cA=="),
            ("http://x%C3%A9y:p@h/", "Basic eOl5OnA="),
            ("http://u%E2%82x%AC:p@h/", "Basic dSVFMiU4MnglQUM6cA=="),
            // The flush also repairs the latin-1 boundary's false rejections:
            // without it the pending %E2 would merge across the literal x with
            // %82%AC into a phantom € that fails the >U+00FF check pre-wire;
            // the oracle accepts the literal text.
            ("http://u%E2x%82%AC:p@h/", "Basic dSVFMnglODIlQUM6cA=="),
            ("http://u%C3x:p@h/", "Basic dSVDM3g6cA=="),
            // Control bytes in raw userinfo derive AS AUTHORED (the base64
            // output is well-formed regardless) — a labeled divergence from
            // the oracle, which strips tabs/newlines from userinfo
            // (no wire witness on either side; pinned as native behavior).
            ("http://u\tser:p@h/", "Basic dQlzZXI6cA=="),
            ("http://us\ner:p@h/", "Basic dXMKZXI6cA=="),
        ];
        for (raw, expected) in cases {
            assert_eq!(
                raw_url_userinfo_basic(raw).unwrap().as_deref(),
                Some(expected),
                "{raw}"
            );
        }
    }

    #[test]
    fn oracle_no_auth_shapes_yield_none() {
        for raw in [
            "http://h:8000/v1",
            "http://@h/",
            "http://h",
            "https://[::1]/",
            "",
        ] {
            assert_eq!(raw_url_userinfo_basic(raw).unwrap(), None, "{raw}");
        }
    }

    #[test]
    fn oracle_pre_wire_failures_fail_closed() {
        // Colon in the DECODED login: the oracle's RFC 7617 ValueError.
        let error = raw_url_userinfo_basic("http://u%3Ax:p@h/").unwrap_err();
        assert!(
            error
                .message
                .contains(r#"A ":" is not allowed in login (RFC 7617#section-2)"#),
            "{error:?}"
        );
        // A decoded char outside latin-1 (€): the oracle's UnicodeEncodeError.
        assert!(raw_url_userinfo_basic("http://u%E2%82%AC:p@h/").is_err());
    }

    #[test]
    fn latin1_failure_never_discloses_the_offending_credential_character() {
        // The offending character sits in the login, in the password, and as
        // raw (unescaped) text; none of it, its escape, or its code point may
        // reach the diagnostic.
        for raw in [
            "http://u%E2%82%AC:p@h/",
            "http://u:p%E2%82%AC@h/",
            "http://u:pa\u{20ac}ss@h/",
            "http://u:p%F0%9F%94%91@h/",
        ] {
            let error = raw_url_userinfo_basic(raw).unwrap_err();
            let serialized = serde_json::to_string(&error).unwrap();
            for disclosed in [
                serialized.as_str(),
                error.message.as_str(),
                &format!("{error:?}"),
            ] {
                assert!(
                    disclosed.contains("outside the latin-1 range"),
                    "{disclosed}"
                );
                for private in [
                    "\u{20ac}",
                    "\u{1f511}",
                    "%E2",
                    "%F0",
                    "20ac",
                    "20AC",
                    "1f511",
                    "1F511",
                    // Decimal code points.
                    "8364",
                    "128273",
                ] {
                    assert!(
                        !disclosed.contains(private),
                        "{raw}: {private:?} leaked into {disclosed}"
                    );
                }
            }
        }
    }

    #[test]
    fn yarl_unquote_matches_the_incremental_decoder() {
        let cases = [
            ("%C3%A9", "é"),
            ("%FF", "%FF"),
            ("%C3%FF", "%C3%FF"),
            ("%C3%FF%A9", "%C3%FF%A9"),
            ("a%2Fb", "a/b"),
            ("a%zb", "a%zb"),
            ("trailing%", "trailing%"),
            ("%41", "A"),
            ("plain", "plain"),
            ("%E2%82%AC", "€"),
            ("usér", "usér"),
            // Flush-on-literal: a pending incomplete run emits its SOURCE at
            // any literal byte, then the literal copies (yarl; wire-probed
            // above).
            ("%C3x%A9", "%C3x%A9"),
            ("%C3x", "%C3x"),
            ("x%C3%A9y", "xéy"),
            ("%C3%20%A9", "%C3 %A9"),
            ("%E2%82x%AC", "%E2%82x%AC"),
            ("%E2x%82%AC", "%E2x%82%AC"),
        ];
        for (source, expected) in cases {
            assert_eq!(yarl_unquote(source), expected, "{source}");
        }
    }
}
