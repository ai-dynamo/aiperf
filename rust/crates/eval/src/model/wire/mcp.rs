// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Harbor `environment.mcp_servers` contract: the validated server
//! registration and the `${VAR}` header-template semantics of harbor-upstream
//! `c3cc0d2`.
//!
//! Header values are authored templates, never credentials: a
//! credential-carrying header must reference variables as `${VAR}` without a
//! literal default, and resolution happens at run time on the private
//! environment boundary, so a plan or artifact never holds the value.

use std::collections::BTreeMap;

/// The MCP transport spellings Harbor admits (`MCPTransport`): `sse` is the
/// authored default and `http` is an accepted alias of `streamable-http`
/// (`MCPServerConfig.normalize_transport`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum McpTransport {
    /// A local server the agent launches (`command` + `args`).
    Stdio,
    /// Server-sent events HTTP endpoint (`url`).
    Sse,
    /// Streamable HTTP endpoint (`url`); the authored `http` alias normalizes
    /// here.
    StreamableHttp,
}

impl McpTransport {
    /// Harbor's normalized spelling.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Stdio => "stdio",
            Self::Sse => "sse",
            Self::StreamableHttp => "streamable-http",
        }
    }
}

/// One validated authored MCP server registration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct McpServerSpec {
    /// Registration key; a duplicate name keeps the last entry
    /// (`merge_mcp_servers` replaces by name).
    pub name: String,
    /// Normalized transport.
    pub transport: McpTransport,
    /// HTTP endpoint; present and nonempty for `sse`/`streamable-http`.
    pub url: Option<String>,
    /// Stdio command; present and nonempty for `stdio`.
    pub command: Option<String>,
    /// Stdio arguments.
    pub args: Vec<String>,
    /// HTTP request headers as authored `${VAR}` templates (HTTP transports
    /// only); credential-carrying headers never hold a literal value.
    pub headers: BTreeMap<String, String>,
}

/// One `${NAME}` or `${NAME:-default}` template embedded in a header value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmbeddedTemplate {
    /// The referenced environment variable.
    pub name: String,
    /// The authored fallback; `Some("")` is the explicit empty default.
    pub default: Option<String>,
}

const INVALID_TEMPLATE: &str = "invalid environment variable template";

/// Scans `value` for embedded templates, returning each with its byte span.
/// Every `${` must open a complete `${NAME}` or `${NAME:-default}` template
/// and no default may itself contain `${` — exactly the malformed-input
/// behavior of Harbor's `resolve_embedded_env_vars`.
fn scan_embedded_templates(value: &str) -> Result<Vec<(usize, usize, EmbeddedTemplate)>, String> {
    let bytes = value.as_bytes();
    let mut templates = Vec::new();
    let mut i = 0;
    while i + 1 < bytes.len() {
        if bytes[i] == b'$' && bytes[i + 1] == b'{' {
            let mut j = i + 2;
            if j >= bytes.len() || !(bytes[j].is_ascii_alphabetic() || bytes[j] == b'_') {
                return Err(INVALID_TEMPLATE.to_owned());
            }
            let name_start = j;
            j += 1;
            while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
                j += 1;
            }
            let name = &value[name_start..j];
            let default = if bytes[j..].starts_with(b":-") {
                let default_start = j + 2;
                let Some(close) = value[default_start..].find('}') else {
                    return Err(INVALID_TEMPLATE.to_owned());
                };
                let default = &value[default_start..default_start + close];
                if default.contains("${") {
                    return Err(INVALID_TEMPLATE.to_owned());
                }
                j = default_start + close;
                Some(default)
            } else {
                None
            };
            if bytes.get(j) != Some(&b'}') {
                return Err(INVALID_TEMPLATE.to_owned());
            }
            templates.push((
                i,
                j + 1,
                EmbeddedTemplate {
                    name: name.to_owned(),
                    default: default.map(str::to_owned),
                },
            ));
            i = j + 1;
        } else {
            i += 1;
        }
    }
    Ok(templates)
}

/// Validates the embedded-template syntax of an authored header value, as
/// Harbor's config validator does with a blank lookup.
pub fn validate_embedded_templates(value: &str) -> Result<(), String> {
    scan_embedded_templates(value).map(|_| ())
}

/// The `(name, default)` pairs embedded in `value`, in authored order.
pub fn embedded_templates(value: &str) -> Result<Vec<EmbeddedTemplate>, String> {
    Ok(scan_embedded_templates(value)?
        .into_iter()
        .map(|(_, _, template)| template)
        .collect())
}

/// Expands every embedded template against `lookup`: a referenced variable
/// that is unset and has no default fails; no shell ever evaluates the value.
pub fn resolve_embedded_templates(
    value: &str,
    lookup: &dyn Fn(&str) -> Option<String>,
) -> Result<String, String> {
    let templates = scan_embedded_templates(value)?;
    let mut resolved = String::with_capacity(value.len());
    let mut written = 0;
    for (start, end, template) in templates {
        resolved.push_str(&value[written..start]);
        match lookup(&template.name) {
            Some(value) => resolved.push_str(&value),
            None => match template.default {
                Some(default) => resolved.push_str(&default),
                None => {
                    return Err(format!(
                        "environment variable {:?} is not set",
                        template.name
                    ));
                }
            },
        }
        written = end;
    }
    resolved.push_str(&value[written..]);
    Ok(resolved)
}

/// Harbor's sensitive environment-variable name rule:
/// `KEY`, `SECRET`, `PASSWORD`,
/// `CREDENTIAL`, `AUTH`, or `TOKEN` not immediately followed by `S`, each
/// case-insensitive.
pub fn is_sensitive_env_key(key: &str) -> bool {
    let upper = key.to_ascii_uppercase();
    for needle in ["KEY", "SECRET", "PASSWORD", "CREDENTIAL", "AUTH"] {
        if upper.contains(needle) {
            return true;
        }
    }
    let bytes = upper.as_bytes();
    let mut from = 0;
    while let Some(relative) = upper.get(from..).and_then(|rest| rest.find("TOKEN")) {
        let at = from + relative;
        if bytes.get(at + "TOKEN".len()) != Some(&b'S') {
            return true;
        }
        from = at + "TOKEN".len();
    }
    false
}

/// Whether an HTTP header carries credentials.
pub fn is_sensitive_header_name(name: &str) -> bool {
    is_sensitive_env_key(name)
        || matches!(name.to_ascii_lowercase().as_str(), "cookie" | "set-cookie")
}

/// Harbor's MCP HTTP header name pattern.
pub fn is_valid_mcp_header_name(name: &str) -> bool {
    !name.is_empty()
        && name.bytes().all(|byte| {
            matches!(byte,
                b'!' | b'#' | b'$' | b'%' | b'&' | b'\'' | b'*' | b'+' | b'.' | b'^' | b'_'
                | b'`' | b'|' | b'~' | b'-' | b'0'..=b'9' | b'A'..=b'Z' | b'a'..=b'z')
        })
}

/// One credential-shape atom: `${NAME}` or `${NAME:-}` (an explicit empty
/// default), returning the consumed byte length.
fn credential_atom(value: &str) -> Option<usize> {
    let rest = value.strip_prefix("${")?;
    let bytes = rest.as_bytes();
    if bytes.is_empty() || !(bytes[0].is_ascii_alphabetic() || bytes[0] == b'_') {
        return None;
    }
    let mut i = 1;
    while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
        i += 1;
    }
    let len = 2 + i;
    let rest = &rest[i..];
    if let Some(rest) = rest.strip_prefix(":-") {
        return rest.strip_prefix('}').map(|_| len + 3);
    }
    rest.strip_prefix('}').map(|_| len + 1)
}

/// Harbor's `_TEMPLATED_CREDENTIAL_RE` fullmatch: optional auth scheme, then
/// one or more no-default `${VAR}` templates joined by whitespace, `:` or `-`.
fn is_templated_credential(value: &str) -> bool {
    let mut rest = value.trim_start_matches(char::is_whitespace);
    // `(?:[A-Za-z]+\s+)?` — an auth scheme only when letters are followed by
    // whitespace; otherwise the group matches empty and the atom must follow.
    let letters = rest.len()
        - rest
            .trim_start_matches(|ch: char| ch.is_ascii_alphabetic())
            .len();
    if letters > 0 {
        let after = &rest[letters..];
        let trimmed = after.trim_start_matches(char::is_whitespace);
        if trimmed.len() < after.len() {
            rest = trimmed;
        }
    }
    let Some(consumed) = credential_atom(rest) else {
        return false;
    };
    rest = &rest[consumed..];
    loop {
        let separator_len = rest.len()
            - rest
                .trim_start_matches(|c: char| c.is_whitespace() || c == ':' || c == '-')
                .len();
        let after = &rest[separator_len..];
        match credential_atom(after) {
            Some(consumed) => rest = &after[consumed..],
            // A trailing separator without a following atom is not consumed.
            None => break,
        }
    }
    rest.trim_matches(char::is_whitespace).is_empty()
}

/// Whether a header value holds a credential outside `${VAR}` references.
/// Call only after [`validate_embedded_templates`] accepted the value.
pub fn has_literal_header_credential(name: &str, value: &str) -> bool {
    let sensitive_header = is_sensitive_header_name(name);
    let templates = scan_embedded_templates(value).unwrap_or_default();
    if templates.iter().any(|(_, _, template)| {
        template
            .default
            .as_deref()
            .is_some_and(|default| !default.is_empty())
            && (sensitive_header || is_sensitive_env_key(&template.name))
    }) {
        return true;
    }
    sensitive_header && !value.trim().is_empty() && !is_templated_credential(value)
}

/// Harbor's boolean-literal rule; the trial scrubber drops such literals
/// from the retained secret set so a flag or numeral never becomes a global
/// redaction needle.
pub fn is_bool_env_value(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "true" | "1" | "yes" | "false" | "0" | "no"
    )
}

/// Harbor's `sensitive_header_secrets`: a resolved
/// credential header's stripped value and, after an auth scheme, the bare
/// credential atom — both spellings are retained so neither can leak into
/// diagnostics. Separators left by empty variables carry no secret.
pub fn sensitive_header_secrets(resolved_value: &str) -> Vec<String> {
    let value = resolved_value.trim();
    let lstripped = resolved_value.trim_start();
    let (scheme, separator, credential) = match lstripped.find(' ') {
        Some(index) => (&lstripped[..index], true, &lstripped[index + 1..]),
        None => (lstripped, false, ""),
    };
    let is_scheme = !scheme.is_empty() && scheme.bytes().all(|byte| byte.is_ascii_alphabetic());
    if separator && is_scheme {
        let credential = credential.trim();
        if credential.trim_matches([' ', ':', '-']).is_empty() {
            Vec::new()
        } else {
            vec![value.to_owned(), credential.to_owned()]
        }
    } else if value.trim_matches([' ', ':', '-']).is_empty() {
        Vec::new()
    } else {
        vec![value.to_owned()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_templates_match_harbor_pattern() {
        let templates = embedded_templates("Bearer ${TOKEN} and ${ID:-x:y}").unwrap();
        assert_eq!(
            templates,
            [
                EmbeddedTemplate {
                    name: "TOKEN".to_owned(),
                    default: None,
                },
                EmbeddedTemplate {
                    name: "ID".to_owned(),
                    default: Some("x:y".to_owned()),
                },
            ]
        );
        assert_eq!(embedded_templates("$ ${A}").unwrap().len(), 1);
        for invalid in ["${}", "${1A}", "${A", "${A:}", "${A:-${B}}", "tail ${"] {
            assert!(embedded_templates(invalid).is_err(), "{invalid}");
        }
    }

    #[test]
    fn resolution_uses_lookup_then_default() {
        let lookup = |name: &str| (name == "SET").then(|| "value".to_owned());
        assert_eq!(
            resolve_embedded_templates("Bearer ${SET}-${MISSING:-d}", &lookup).unwrap(),
            "Bearer value-d"
        );
        assert_eq!(
            resolve_embedded_templates("${MISSING}", &lookup).unwrap_err(),
            "environment variable \"MISSING\" is not set"
        );
        // Harbor's lookup distinguishes unset from set-empty.
        let set_empty = |name: &str| (name == "E").then(String::new);
        assert_eq!(
            resolve_embedded_templates("${E:-d}", &set_empty).unwrap(),
            ""
        );
    }

    #[test]
    fn sensitive_key_rule_matches_harbor_regex() {
        for key in [
            "API_KEY",
            "token",
            "Auth_Header",
            "mySecret",
            "password1",
            "credential",
            "X-Api-Token",
            "AUTHORIZATION",
            "monkey-see",
        ] {
            assert!(is_sensitive_env_key(key), "{key}");
        }
        // "TOKENS" escapes only the `TOKEN(?!S)` alternative; "authoritys"
        // still matches the bare `AUTH` alternative.
        for key in ["TOKENS", "plain"] {
            assert!(!is_sensitive_env_key(key), "{key}");
        }
    }

    #[test]
    fn header_name_pattern_is_harbor_token_charset() {
        assert!(is_valid_mcp_header_name("X-Custom_1.~`|^!#$%&'*+"));
        for invalid in ["", "Bad Header", "bad:header", "badéheader"] {
            assert!(!is_valid_mcp_header_name(invalid), "{invalid}");
        }
    }

    #[test]
    fn literal_credential_rule_matches_harbor() {
        // Templated credentials on sensitive headers are accepted.
        assert!(!has_literal_header_credential(
            "Authorization",
            "Bearer ${TOKEN}"
        ));
        assert!(!has_literal_header_credential(
            "Authorization",
            "Token ${KEY_ID}:${SECRET}"
        ));
        assert!(!has_literal_header_credential(
            "Authorization",
            "  ${TOKEN:-}  "
        ));
        // A literal value on a sensitive header is a credential.
        assert!(has_literal_header_credential(
            "Authorization",
            "Bearer abc123"
        ));
        assert!(has_literal_header_credential("Cookie", "session=abc"));
        // A nonempty default on a sensitive header or sensitive variable name.
        assert!(has_literal_header_credential(
            "Authorization",
            "Bearer ${TOKEN:-abc}"
        ));
        assert!(has_literal_header_credential("X-Other", "${API_KEY:-abc}"));
        // Non-sensitive headers may hold any literal text.
        assert!(!has_literal_header_credential("X-Trace", "trace-123"));
        assert!(!has_literal_header_credential("X-Empty", ""));
        assert!(!has_literal_header_credential(
            "X-Other",
            "${UNSET:-literal}"
        ));
    }

    #[test]
    fn bool_literals_match_harbor_rule() {
        for value in ["true", "TRUE", " 1 ", "yes", "false", "0", "No"] {
            assert!(is_bool_env_value(value), "{value}");
        }
        for value in ["", "2", "truthy", "enable", "-1"] {
            assert!(!is_bool_env_value(value), "{value}");
        }
    }

    #[test]
    fn sensitive_header_secrets_match_harbor() {
        // A scheme-prefixed credential retains both spellings.
        assert_eq!(
            sensitive_header_secrets("Bearer abc123"),
            ["Bearer abc123".to_owned(), "abc123".to_owned()]
        );
        // No scheme: the whole stripped value is the only spelling.
        assert_eq!(sensitive_header_secrets(" abc123 "), ["abc123".to_owned()]);
        // A non-alpha first token is not an auth scheme.
        assert_eq!(sensitive_header_secrets("v2 abc"), ["v2 abc".to_owned()]);
        // Separators left by empty variables carry no secret (the input here
        // is the already-resolved value, as Harbor calls it).
        assert!(sensitive_header_secrets("Bearer ").is_empty());
        assert!(sensitive_header_secrets("Bearer -").is_empty());
        assert!(sensitive_header_secrets(" :- ").is_empty());
    }
}
