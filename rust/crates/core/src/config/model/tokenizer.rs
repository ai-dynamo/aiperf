// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Typed tokenizer acquisition policy.
//!
//! When unspecified, the tokenizer name comes from the primary model, or is
//! `"builtin"` for a synthetic model name.

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use url::Url;

/// The typed `tokenizer` acquisition policy.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tokenizer {
    /// Tokenizer identity (a HF model id, a path, or `"builtin"`).
    ///
    /// The direct producer may omit it when only another policy field was
    /// authored. The runtime derives the primary model at the native boundary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Resolved model revision / git ref, supplied by the materializer.
    pub revision: String,
    /// Whether remote tokenizer code may execute.
    pub trust_remote_code: bool,
    /// Whether tokenization applies the chat template.
    pub apply_chat_template: bool,
    /// Opt-in server-side tokenizer origin (e.g. `http://host:8000`). Userinfo
    /// and query strings are refused; server-tokenizer authentication is not
    /// supported.
    ///
    /// When set, token counting is offloaded to the inference server's
    /// `/tokenize` and `/detokenize` endpoints and `name` is used only as the
    /// model selector forwarded to the server. Absent by default, keeping the
    /// local built-in / Hugging Face tokenizer in force.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub server_url: Option<String>,
    /// Per-wire-model tokenizer names, keyed by the wire model name.
    ///
    /// Populated by the materializer only when no tokenizer name is authored:
    /// each model then tokenizes with its own alias-resolved tokenizer, the
    /// oracle's `TokenizerConfig.get_tokenizer_name_for_model` /
    /// `InferenceResultParser` behaviour. A placeholder model name maps to
    /// `builtin`, matching the oracle's `fake_to_builtin` partition. An
    /// explicitly authored `name` wins for every model and leaves this empty,
    /// matching the oracle's `{model: resolved[name] for model in model_names}`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub per_model: BTreeMap<String, String>,
}

/// Validate a server-tokenizer origin without including its value in errors.
///
/// The server tokenizer has no header-authentication option. Refuse URL
/// userinfo and query strings rather than accepting credentials that every
/// configuration, transport, and diagnostic owner would then need to redact.
pub fn validate_server_url(raw: &str) -> Result<()> {
    // `url::ParseError` messages are fixed strings that never echo the input,
    // so appending the reason cannot leak a credential-bearing value.
    let parsed = Url::parse(raw).map_err(|error| {
        anyhow::anyhow!("tokenizer.server_url must be a valid absolute HTTP(S) URL: {error}")
    })?;
    ensure!(
        matches!(parsed.scheme(), "http" | "https") && parsed.host().is_some(),
        "server tokenizer supports only http/https origins with a host"
    );
    let authority_has_userinfo = raw.split_once("://").is_some_and(|(_, suffix)| {
        suffix
            .split(['/', '?', '#'])
            .next()
            .is_some_and(|authority| authority.contains('@'))
    });
    ensure!(
        parsed.username().is_empty() && parsed.password().is_none() && !authority_has_userinfo,
        "tokenizer.server_url must not include userinfo; server-tokenizer authentication is unsupported"
    );
    ensure!(
        parsed.query().is_none(),
        "tokenizer.server_url must not include a query"
    );
    Ok(())
}

/// Port of the oracle's `is_fake_model_name`: detect LLM-hallucinated
/// placeholder model names so tokenizer derivation can fall back to the
/// builtin tokenizer with a warning instead of failing an offline
/// HuggingFace lookup. Detection rule, kept byte-equivalent with the
/// oracle:
/// 1. Path-like input is never flagged: names containing `/` or `\`, or
///    starting with `.` or `~`, may name a local directory OR a Hub
///    repository id (`Qwen/Qwen3-0.6B`) — either way they are treated as
///    real. The predicate only classifies the spelling; it performs no
///    resolution itself.
/// 2. Lowercase, and replace `_` with `-`.
/// 3. Match against the exact-name set or the substring set (each
///    substring marker requires a `-` separator so e.g. "contestant"
///    does not match).
pub fn is_placeholder_model_name(name: &str) -> bool {
    /// Exact-match set: bare placeholder words used as the entire model
    /// name (oracle `_FAKE_MODEL_EXACT`).
    const EXACT: &[&str] = &[
        "test",
        "mock",
        "fake",
        "dummy",
        "example",
        "sample",
        "placeholder",
    ];
    /// Substring set: compound markers (oracle `_FAKE_MODEL_SUBSTRINGS`).
    const SUBSTRINGS: &[&str] = &[
        "mock-",
        "-mock",
        "fake-",
        "-fake",
        "test-model",
        "-test-model",
        "your-model",
        "my-model",
        "model-name",
        "model-id",
    ];
    if name.is_empty()
        || name.contains('/')
        || name.contains('\\')
        || name.starts_with('.')
        || name.starts_with('~')
    {
        return false;
    }
    let normalized = name.to_lowercase().replace('_', "-");
    EXACT.contains(&normalized.as_str())
        || SUBSTRINGS.iter().any(|token| normalized.contains(token))
}

#[cfg(test)]
mod tests {
    use super::{Tokenizer, is_placeholder_model_name, validate_server_url};

    #[test]
    fn tokenizer_wire_requires_materialized_values_and_one_spelling() {
        let value = serde_json::json!({
            "revision": "main", "trust_remote_code": false, "apply_chat_template": false
        });
        serde_json::from_value::<Tokenizer>(value.clone()).expect("resolved tokenizer");
        for field in ["revision", "trust_remote_code", "apply_chat_template"] {
            let mut missing = value.clone();
            missing.as_object_mut().unwrap().remove(field);
            let error = serde_json::from_value::<Tokenizer>(missing).unwrap_err();
            assert!(error.to_string().contains(field), "{error}");
        }
        for (field, alias) in [
            ("trust_remote_code", "trustRemoteCode"),
            ("apply_chat_template", "applyChatTemplate"),
        ] {
            let mut aliased = value.clone();
            let field = aliased.as_object_mut().unwrap().remove(field).unwrap();
            aliased[alias] = field;
            let error = serde_json::from_value::<Tokenizer>(aliased).unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains(&format!("unknown field `{alias}`")),
                "{error}"
            );
        }
        let mut aliased = value;
        aliased["serverUrl"] = serde_json::json!("http://localhost:8000");
        assert!(serde_json::from_value::<Tokenizer>(aliased).is_err());
    }

    #[test]
    fn server_url_refuses_credentials_without_echoing_them() {
        for (raw, secret) in [
            ("https://user:url-password@example.test", "url-password"),
            ("https://example.test?api_key=query-secret", "query-secret"),
        ] {
            let error = validate_server_url(raw).expect_err("credentials must be refused");
            assert!(!error.to_string().contains(secret), "{error}");
        }
        assert!(validate_server_url("http://@example.test").is_err());
        assert!(validate_server_url("https://example.test:8443/v1").is_ok());
    }

    #[test]
    fn server_url_parse_failure_names_the_reason_without_echoing_the_input() {
        let error = validate_server_url("https://host-secret:bad").expect_err("bad port");
        let message = error.to_string();
        assert!(message.contains("invalid port number"), "{message}");
        assert!(!message.contains("host-secret"), "{message}");
    }

    #[test]
    fn is_placeholder_model_name_matches_the_oracle_rule() {
        // Oracle doctests.
        assert!(is_placeholder_model_name("mock-llama"));
        assert!(is_placeholder_model_name("Test_Model_v2"));
        assert!(!is_placeholder_model_name("Qwen/Qwen3-0.6B"));
        assert!(!is_placeholder_model_name("./local-model"));
        // Exact-match set after normalization (oracle :18-29).
        for name in [
            "test",
            "MOCK",
            "fake",
            "dummy",
            "example",
            "sample",
            "placeholder",
        ] {
            assert!(
                is_placeholder_model_name(name),
                "{name} must read as a placeholder"
            );
        }
        // Substring markers (oracle :33-44), including the separator
        // requirement: "contestant" never matches.
        for name in [
            "llama-mock",
            "fake-7b",
            "my-fake",
            "test-model",
            "x-test-model",
            "your-model",
            "my-model",
            "model-name",
            "model-id",
        ] {
            assert!(
                is_placeholder_model_name(name),
                "{name} must read as a placeholder"
            );
        }
        assert!(!is_placeholder_model_name("contestant"));
        // Path-like input is never a placeholder (oracle :68-69).
        assert!(!is_placeholder_model_name(""));
        assert!(!is_placeholder_model_name("~/models/mock-model"));
        assert!(!is_placeholder_model_name(".hidden"));
        assert!(!is_placeholder_model_name("C:\\models\\fake"));
        // Underscores normalize to dashes before matching.
        assert!(is_placeholder_model_name("my_model"));
    }
}
