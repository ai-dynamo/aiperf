// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Personal-key exchange and in-memory token refresh, without changing Harbor's login file.

use std::time::{Duration, Instant};

use base64::{Engine, engine::general_purpose};
use reqwest::Method;
use serde_json::{Value, json};

use crate::source::hub::{
    Bearer, HubClient, HubError,
    config::KeySource,
    transport::{HubRequest, HubTransport},
};

/// An authentication failure for the upload/auth preflight. Never carries
/// key or token material.
#[derive(Debug)]
pub enum AuthError {
    /// No personal credential is configured (neither `HARBOR_API_KEY` nor the
    /// stored `harbor auth login` file).
    NotAuthenticated,
    /// The key exchange definitively rejected the key (HTTP 401/403 — never
    /// retried). A *file-sourced* login is retained, never deleted: Harbor's
    /// login writes via atomic `os.replace`, so no client-side
    /// read-compare-delete is race-safe against a concurrent fresh login —
    /// the oracle's unconditional unlink is deliberately not reproduced (the
    /// spec's retain-and-report tradeoff). The stored file's path is
    /// carried for the re-login remedy.
    Rejected(Option<std::path::PathBuf>),
    /// The exchange returned a malformed access token — a server-side
    /// problem, not a login issue.
    MalformedToken,
    /// Transport or protocol failure from the exchange.
    Hub(HubError),
}

impl std::fmt::Display for AuthError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotAuthenticated => f.write_str("not logged in to Harbor Hub"),
            Self::Rejected(None) => {
                f.write_str("the Harbor API key was rejected (revoked or expired)")
            }
            Self::Rejected(Some(path)) => write!(
                f,
                "the stored Harbor login at {} was rejected (API key revoked or expired); \
                 the file was retained",
                path.display()
            ),
            Self::MalformedToken => {
                f.write_str("the API-key exchange returned a malformed access token")
            }
            Self::Hub(error) => write!(f, "{error}"),
        }
    }
}
impl std::error::Error for AuthError {}

impl From<HubError> for AuthError {
    fn from(error: HubError) -> Self {
        Self::Hub(error)
    }
}

/// Decodes the JWT `sub` (user id) without verifying the signature. This is
/// safe only as a client-side preflight on a token this client just exchanged
/// — never an authorization decision; the server verifies the signature on
/// every request.
fn sub_from_access_token(token: &str) -> Result<String, AuthError> {
    let payload = token.split('.').nth(1).ok_or(AuthError::MalformedToken)?;
    let decoded = general_purpose::URL_SAFE_NO_PAD
        .decode(payload)
        .or_else(|_| general_purpose::URL_SAFE.decode(payload))
        .map_err(|_| AuthError::MalformedToken)?;
    let value: Value = serde_json::from_slice(&decoded).map_err(|_| AuthError::MalformedToken)?;
    value
        .get("sub")
        .and_then(Value::as_str)
        .filter(|sub| !sub.is_empty())
        .map(str::to_owned)
        .ok_or(AuthError::MalformedToken)
}

impl<T: HubTransport> HubClient<T> {
    /// The authenticated user id for the upload preflight:
    /// resolves the personal credential, exchanges it (cached), and decodes
    /// the JWT `sub` without signature verification.
    pub fn user_id(&self) -> Result<String, AuthError> {
        let source = self.config.personal_key_with_source()?;
        let Some((_key, source)) = source else {
            return Err(AuthError::NotAuthenticated);
        };
        let token = match self.token() {
            Ok(Some(token)) => token,
            Ok(None) => return Err(AuthError::NotAuthenticated),
            Err(HubError::Http(401 | 403)) => {
                return Err(AuthError::Rejected(match source {
                    KeySource::Env => None,
                    KeySource::File(path) => Some(path),
                }));
            }
            Err(error) => return Err(AuthError::Hub(error)),
        };
        sub_from_access_token(&token)
    }
}

impl<T: HubTransport> HubClient<T> {
    pub(crate) fn token(&self) -> Result<Option<String>, HubError> {
        // Single-flight: the bearer guard is held across the exchange, so
        // concurrent workers block here and then observe the fresh token in the
        // validity re-check instead of stampeding the key-exchange endpoint.
        let mut bearer = self.bearer_lock();
        if let Some(token) = bearer.as_ref()
            && token.expires.saturating_duration_since(Instant::now()) > Duration::from_secs(20)
        {
            return Ok(Some(token.value.clone()));
        }
        let Some(key) = self.config.personal_key()? else {
            return Ok(None);
        };
        // Never log the token or key material: the event and its expiry only.
        let refresh = bearer.is_some();
        let service = &self.config.packages;
        let url = service
            .url
            .join("functions/v1/api-key-exchange")
            .map_err(|_| HubError::Protocol("key-exchange service path"))?;
        let body = serde_json::to_vec(&json!({"api_key": key}))
            .map_err(|_| HubError::Protocol("key-exchange request"))?;
        for attempt in 0..3_u32 {
            let response = self.transport.send(HubRequest {
                method: Method::POST,
                url: url.clone(),
                headers: vec![
                    ("apikey".into(), service.publishable_key.clone()),
                    ("Content-Type".into(), "application/json".into()),
                ],
                body: body.clone(),
                max_bytes: 65_536,
                timeout: Duration::from_secs(30),
            });
            match response {
                Ok(response) if response.status == 200 => {
                    let value: Value = serde_json::from_slice(&response.body)
                        .map_err(|_| HubError::Protocol("key-exchange response"))?;
                    let token = value
                        .get("access_token")
                        .and_then(Value::as_str)
                        .filter(|token| !token.is_empty())
                        .ok_or(HubError::Protocol("key exchange returned no access token"))?;
                    let seconds = value
                        .get("expires_in")
                        .and_then(|value| {
                            value
                                .as_f64()
                                .or_else(|| value.as_str().and_then(|value| value.parse().ok()))
                        })
                        .unwrap_or(0.0);
                    let lifetime = if seconds.is_finite() && seconds > 0.0 {
                        Duration::try_from_secs_f64(seconds).ok()
                    } else {
                        None
                    };
                    let now = Instant::now();
                    let expires = lifetime
                        .and_then(|lifetime| now.checked_add(lifetime))
                        .unwrap_or(now);
                    *bearer = Some(Bearer {
                        value: token.to_owned(),
                        expires,
                    });
                    tracing::info!(
                        refresh,
                        expires_in_secs = ?lifetime.map(|lifetime| lifetime.as_secs()),
                        "hub bearer token acquired"
                    );
                    return Ok(Some(token.to_owned()));
                }
                Ok(response) if matches!(response.status, 401 | 403) => {
                    return Err(HubError::Http(response.status));
                }
                Ok(response) if attempt == 2 => return Err(HubError::Http(response.status)),
                Err(error) if attempt == 2 => return Err(error),
                Err(HubError::ResponseTooLarge) => return Err(HubError::ResponseTooLarge),
                Ok(response) => {
                    let delay = self.retry_backoff(attempt, response.retry_after);
                    tracing::info!(
                        attempt = attempt + 1,
                        max_attempts = 3_u32,
                        status = response.status,
                        reason = "key-exchange retryable status",
                        retry_after_ms = response.retry_after.map(|d| d.as_millis()),
                        backoff_ms = delay.as_millis(),
                        "hub key-exchange retrying"
                    );
                    self.transport.retry_delay(delay);
                }
                Err(_) => {
                    let delay = self.retry_backoff(attempt, None);
                    tracing::info!(
                        attempt = attempt + 1,
                        max_attempts = 3_u32,
                        reason = "key-exchange transport failure",
                        backoff_ms = delay.as_millis(),
                        "hub key-exchange retrying"
                    );
                    self.transport.retry_delay(delay);
                }
            }
        }
        Err(HubError::Protocol("key-exchange retry state exhausted"))
    }
}
