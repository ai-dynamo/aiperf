// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! URL-credential composition policy for endpoint configurations.
//!
//! The derivation itself — the pinned oracle's exact yarl/aiohttp pipeline —
//! lives in `crate::transport_sdk::url_auth`, the lower-level owner every
//! transport seam shares (the endpoint binding, readiness, the WebSocket
//! upgrade, and the polling content download each derive from the URL they
//! actually dial). This module owns the endpoint-level composition rules
//! built on that derivation: preparation-time validation and the
//! authored-`Authorization` conflict refusal at every merge seam.

use crate::endpoints::models::{EndpointError, EndpointResult};

/// Derive one URL's userinfo under the oracle's rules, mapping the transport
/// policy's failure into the endpoint config error with the message intact.
fn derive(raw: &str) -> EndpointResult<Option<String>> {
    crate::transport_sdk::url_auth::raw_url_userinfo_basic(raw)
        .map_err(|error| EndpointError::InvalidConfig(error.message))
}

/// Validate one endpoint's URL-credential composition at preparation, the way
/// the oracle's client refuses at request construction.
///
/// Authorization attaches PER REQUEST from the URL actually selected (the
/// oracle's `strip_auth_from_url` per request); this function
/// does not insert a shared header — it proves the composition is
/// buildable and fails closed on every ambiguous or conflicting shape:
///
/// - a URL whose userinfo fails the oracle's rules (decoded colon in the
///   login, a decoded character outside latin-1) errors the build;
/// - URL credentials combined with an authored `Authorization` header or an
///   api-key bearer source → the oracle's `ValueError: Cannot combine
///   AUTHORIZATION header with AUTH argument or credentials encoded in URL`.
///
/// Base URLs carrying DIFFERENT credentials are accepted: derivation binds
/// each request's header to the URL it selects, so `[u:p@A, v:q@B]` sends
/// each origin exactly its own credentials — the oracle's per-request
/// behavior. Refusing them would be a bidirectional-parity failure with no
/// concrete risk once derivation binds per URL.
pub fn validate_url_credentials(
    headers: &crate::model::exchange::headers::HeaderList,
    urls: &[String],
    other_authorization_present: bool,
) -> EndpointResult<()> {
    // Derivation runs for EVERY URL — malformed userinfo fails the build even
    // on a URL no request may select — but only presence matters here: each
    // request's header derives from its own selected URL at dispatch.
    let any_credentials = urls
        .iter()
        .map(|raw| derive(raw))
        .collect::<EndpointResult<Vec<_>>>()?
        .iter()
        .any(Option::is_some);
    if !any_credentials {
        return Ok(());
    }
    let authored_authorization = headers
        .keys()
        .any(|key| key.eq_ignore_ascii_case("authorization"));
    if authored_authorization || other_authorization_present {
        return Err(EndpointError::InvalidConfig(
            "Cannot combine AUTHORIZATION header with AUTH argument or credentials encoded in URL"
                .into(),
        ));
    }
    Ok(())
}

/// Whether any base URL carries credentials that derive to a request
/// `Authorization` header — the mixed-list leak boundary: a credential-free
/// URL's requests must carry none.
pub fn urls_carry_credentials(urls: &[String]) -> EndpointResult<bool> {
    Ok(urls
        .iter()
        .map(|raw| derive(raw))
        .collect::<EndpointResult<Vec<_>>>()?
        .iter()
        .any(Option::is_some))
}

/// Refuse an authored `Authorization` header arriving from ANY source (config
/// `headers`, dataset `extra_headers`, or a per-request map) when the
/// endpoint's URLs carry credentials — the oracle's `ValueError: Cannot
/// combine AUTHORIZATION header with AUTH argument or credentials encoded in
/// URL`, applied at every merge seam (the probe proved the dataset
/// extra_headers path bypassed the check).
pub fn refuse_authored_authorization_over_url_credentials(
    authored: &crate::model::exchange::headers::HeaderList,
    urls: &[String],
) -> EndpointResult<()> {
    let carries_authorization = authored
        .keys()
        .any(|key| key.eq_ignore_ascii_case("authorization"));
    if carries_authorization && urls_carry_credentials(urls)? {
        return Err(EndpointError::InvalidConfig(
            "Cannot combine AUTHORIZATION header with AUTH argument or credentials encoded in URL"
                .into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_url_credentials_validates_and_detects_conflicts() {
        // Derivation validity is proven for every URL at build time.
        let headers = crate::model::exchange::headers::HeaderList::new();
        validate_url_credentials(&headers, &["http://user:pass@h:8000".into()], false).unwrap();

        // Malformed userinfo fails the build (the oracle's pre-wire errors).
        assert!(
            validate_url_credentials(&headers, &["http://u%3Ax:p@h:8000".into()], false).is_err()
        );
        assert!(
            validate_url_credentials(&headers, &["http://u%E2%82%AC:p@h:8000".into()], false)
                .is_err()
        );

        // Nothing is inserted: the header attaches per request at dispatch.
        validate_url_credentials(&headers, &["http://u:p@h:8000".into()], false).unwrap();
        assert!(headers.is_empty());

        // Same credentials on every URL is fine.
        validate_url_credentials(
            &headers,
            &["http://u:p@a:1".into(), "https://u:p@b:2/x".into()],
            false,
        )
        .unwrap();

        // Divergent credentials across URLs are ACCEPTED: derivation binds
        // each request's header to the URL it actually selects, so
        // [u:p@A, v:q@B] sends each origin exactly its own credentials — the
        // oracle's per-request behavior; the
        // binding-level per-index pin lives in endpoint_binding.rs's tests.
        validate_url_credentials(
            &headers,
            &["http://u:p@a:1".into(), "http://v:q@b:2".into()],
            false,
        )
        .unwrap();

        // Mixed presence/absence is per-URL business — allowed here, resolved
        // at dispatch (ruling A).
        validate_url_credentials(
            &headers,
            &["http://u:p@a:1".into(), "http://b:2".into()],
            false,
        )
        .unwrap();

        // Authored Authorization + URL credentials: the oracle's conflict.
        let headers = crate::model::exchange::headers::HeaderList::from([(
            "authorization".to_string(),
            "Bearer x".to_string(),
        )]);
        let error =
            validate_url_credentials(&headers, &["http://u:p@a:1".into()], false).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("Cannot combine AUTHORIZATION header"),
            "{error}"
        );

        // An api_key-bearer source conflicts the same way (caller's flag).
        let headers = crate::model::exchange::headers::HeaderList::new();
        assert!(validate_url_credentials(&headers, &["http://u:p@a:1".into()], true).is_err());
    }

    #[test]
    fn authored_authorization_conflict_covers_every_merge_seam() {
        // extra_headers carrying Authorization + a credentialed URL: refuse.
        let extra = crate::model::exchange::headers::HeaderList::from([(
            "Authorization".to_string(),
            "Bearer x".to_string(),
        )]);
        assert!(
            refuse_authored_authorization_over_url_credentials(&extra, &["http://u:p@a:1".into()],)
                .is_err()
        );
        // Case-insensitive key match.
        let extra = crate::model::exchange::headers::HeaderList::from([(
            "authorization".to_string(),
            "Bearer x".to_string(),
        )]);
        assert!(
            refuse_authored_authorization_over_url_credentials(&extra, &["http://u:p@a:1".into()])
                .is_err()
        );
        // extra_headers Authorization WITHOUT URL credentials is fine.
        refuse_authored_authorization_over_url_credentials(&extra, &["http://b:2".into()]).unwrap();
        // URL credentials without extra_headers auth are fine.
        let empty = crate::model::exchange::headers::HeaderList::new();
        refuse_authored_authorization_over_url_credentials(&empty, &["http://u:p@a:1".into()])
            .unwrap();
        // A bare-@ URL carries no credentials (no conflict possible).
        refuse_authored_authorization_over_url_credentials(&extra, &["http://@a:1".into()])
            .unwrap();
    }
}
