// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Verified-TLS registry requests and streamed descriptor checks.

use std::{cell::RefCell, collections::BTreeMap, io::Write, time::Duration};

use reqwest::{
    Client, Method, Response, StatusCode,
    header::{ACCEPT, AUTHORIZATION, HeaderValue, LOCATION},
};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use url::Url;

use crate::oci::{
    BlobRequest, RegistryCredentials, RegistryError,
    auth::{self, Challenge},
    valid_digest, valid_repository,
};

const MAX_TOKEN_BYTES: u64 = 128 * 1024;
const MAX_REDIRECTS: usize = 4;

/// OCI Distribution client for one explicit registry origin.
/// Reads never upload; publication requires a separate explicit method call.
pub struct RegistryClient {
    pub(crate) origin: Url,
    http: Client,
    direct_http: Client,
    credentials: Option<RegistryCredentials>,
    authorization: RefCell<BTreeMap<String, HeaderValue>>,
}

impl std::fmt::Debug for RegistryClient {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("RegistryClient(<origin-scoped>)")
    }
}

impl RegistryClient {
    /// Configure verified TLS and an explicit real transport-operation timeout.
    /// No ambient Docker, model or Kubernetes credentials are inspected.
    /// An additional PEM root bundle is explicit trusted caller authority, never
    /// derived from registry responses or untrusted artifact contents.
    pub fn new(
        origin: &str,
        credentials: Option<RegistryCredentials>,
        timeout: Duration,
        additional_roots_pem: Option<&[u8]>,
    ) -> Result<Self, RegistryError> {
        let origin = auth::parse_origin(origin)?;
        if timeout.is_zero() || timeout > Duration::from_secs(24 * 60 * 60) {
            return Err(RegistryError::Request);
        }
        if credentials
            .as_ref()
            .is_some_and(|credentials| !auth::same_origin(&credentials.registry, &origin))
        {
            return Err(RegistryError::CredentialOrigin);
        }
        let roots = match additional_roots_pem {
            Some(bytes) if !bytes.is_empty() && bytes.len() <= 256 * 1024 => {
                let roots = reqwest::Certificate::from_pem_bundle(bytes)
                    .map_err(|_| RegistryError::Request)?;
                if roots.is_empty() || roots.len() > 64 {
                    return Err(RegistryError::Request);
                }
                roots
            }
            Some(_) => return Err(RegistryError::Request),
            None => Vec::new(),
        };
        let http = http_client(timeout, &roots, false)?;
        let direct_http = http_client(timeout, &roots, true)?;
        Ok(Self {
            origin,
            http,
            direct_http,
            credentials,
            authorization: RefCell::new(BTreeMap::new()),
        })
    }

    /// Fetch exact digest-pinned manifest bytes under an independently admitted bound.
    /// The artifact owner validates media type, layout and descriptors after this returns.
    pub async fn manifest(
        &self,
        repository: &str,
        digest: &str,
        maximum: u64,
        accept: &str,
    ) -> Result<Vec<u8>, RegistryError> {
        if maximum == 0 || maximum > usize::MAX as u64 {
            return Err(RegistryError::Request);
        }
        let url = self.url(repository, "manifests", digest)?;
        let response = self.registry_get(repository, url, accept).await?;
        require_success(&response)?;
        let bytes = bounded_bytes(response, maximum).await?;
        if sha256(&bytes) != digest {
            return Err(RegistryError::Integrity);
        }
        Ok(bytes)
    }

    /// Stream one exact blob to caller-owned private staging.
    /// On failure partial output is untrusted; callers must not publish or consume it.
    /// CDN redirects are bounded HTTPS GETs, never credential forwarding to other origins.
    pub async fn blob_to(
        &self,
        repository: &str,
        blob: BlobRequest<'_>,
        output: &mut impl Write,
    ) -> Result<(), RegistryError> {
        if blob.size == 0 || blob.size > blob.maximum || blob.maximum > i64::MAX as u64 {
            return Err(RegistryError::Request);
        }
        let url = self.url(repository, "blobs", blob.digest)?;
        let mut response = self
            .registry_get(repository, url, "application/octet-stream")
            .await?;
        for hop in 0..=MAX_REDIRECTS {
            if !is_redirect(response.status()) {
                break;
            }
            if hop == MAX_REDIRECTS {
                return Err(RegistryError::Transport);
            }
            let location = response
                .headers()
                .get(LOCATION)
                .ok_or(RegistryError::Transport)?;
            if location.as_bytes().len() > 8192 {
                return Err(RegistryError::Transport);
            }
            let location = location.to_str().map_err(|_| RegistryError::Transport)?;
            let target = response
                .url()
                .join(location)
                .map_err(|_| RegistryError::Transport)?;
            auth::validate_https(&target).map_err(|_| RegistryError::Transport)?;
            response = if auth::same_origin(&self.origin, &target) {
                self.registry_get(repository, target, "application/octet-stream")
                    .await?
            } else {
                // No default Authorization header, cookie jar or per-request credentials.
                self.http_for(&target)
                    .get(target)
                    .send()
                    .await
                    .map_err(|_| RegistryError::Transport)?
            };
        }
        require_success(&response)?;
        if response
            .content_length()
            .is_some_and(|size| size != blob.size)
        {
            return Err(RegistryError::Integrity);
        }
        let mut received = 0_u64;
        let mut hash = Sha256::new();
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|_| RegistryError::Transport)?
        {
            received = received
                .checked_add(chunk.len() as u64)
                .ok_or(RegistryError::Integrity)?;
            if received > blob.size {
                return Err(RegistryError::Integrity);
            }
            hash.update(&chunk);
            output
                .write_all(&chunk)
                .map_err(|_| RegistryError::Staging)?;
        }
        if received != blob.size || format!("sha256:{:x}", hash.finalize()) != blob.digest {
            return Err(RegistryError::Integrity);
        }
        Ok(())
    }

    fn url(&self, repository: &str, operation: &str, digest: &str) -> Result<Url, RegistryError> {
        if !valid_repository(repository) || !valid_digest(digest) {
            return Err(RegistryError::Request);
        }
        let mut url = self.origin.clone();
        url.path_segments_mut()
            .map_err(|_| RegistryError::Request)?
            .pop_if_empty()
            .push("v2")
            .extend(repository.split('/'))
            .push(operation)
            .push(digest);
        Ok(url)
    }

    async fn registry_get(
        &self,
        repository: &str,
        url: Url,
        accept: &str,
    ) -> Result<Response, RegistryError> {
        self.registry_request(
            repository,
            RegistryRequest {
                url,
                method: Method::GET,
                media_type: accept,
                body: None,
                push: false,
            },
        )
        .await
    }

    pub(crate) async fn registry_request(
        &self,
        repository: &str,
        request: RegistryRequest<'_>,
    ) -> Result<Response, RegistryError> {
        if !auth::same_origin(&self.origin, &request.url) || !valid_repository(repository) {
            return Err(RegistryError::CredentialOrigin);
        }
        let key = format!(
            "{repository}:{}",
            if request.push { "pull,push" } else { "pull" }
        );
        let cached = self.authorization.borrow().get(&key).cloned();
        let response = self.send_request(&request, cached.as_ref()).await?;
        if response.status() != StatusCode::UNAUTHORIZED {
            return Ok(response);
        }
        let authorization = match auth::challenge(response.headers())? {
            Challenge::Basic => self
                .credentials
                .as_ref()
                .map(|credentials| credentials.basic.clone())
                .ok_or(RegistryError::Authentication)?,
            Challenge::Bearer { realm, service } => {
                self.token(repository, realm, service, request.push).await?
            }
        };
        if self.authorization.borrow().len() >= 256 {
            self.authorization.borrow_mut().clear();
        }
        self.authorization
            .borrow_mut()
            .insert(key, authorization.clone());
        let response = self.send_request(&request, Some(&authorization)).await?;
        if response.status() == StatusCode::UNAUTHORIZED {
            return Err(RegistryError::Authentication);
        }
        Ok(response)
    }

    async fn send_request(
        &self,
        specification: &RegistryRequest<'_>,
        authorization: Option<&HeaderValue>,
    ) -> Result<Response, RegistryError> {
        let media_type =
            HeaderValue::from_str(specification.media_type).map_err(|_| RegistryError::Request)?;
        let mut request = self
            .http_for(&specification.url)
            .request(specification.method.clone(), specification.url.clone())
            .header(ACCEPT, media_type.clone());
        if let Some(body) = specification.body {
            request = request
                .header(reqwest::header::CONTENT_TYPE, media_type)
                .body(body.to_vec());
        }
        if let Some(authorization) = authorization {
            request = request.header(AUTHORIZATION, authorization.clone());
        }
        request.send().await.map_err(|_| RegistryError::Transport)
    }

    async fn send(
        &self,
        url: Url,
        accept: &HeaderValue,
        authorization: Option<&HeaderValue>,
    ) -> Result<Response, RegistryError> {
        let mut request = self.http_for(&url).get(url).header(ACCEPT, accept.clone());
        if let Some(authorization) = authorization {
            request = request.header(AUTHORIZATION, authorization.clone());
        }
        request.send().await.map_err(|_| RegistryError::Transport)
    }

    fn http_for(&self, url: &Url) -> &Client {
        if is_loopback(url) {
            &self.direct_http
        } else {
            &self.http
        }
    }

    async fn token(
        &self,
        repository: &str,
        mut realm: Url,
        service: Option<String>,
        push: bool,
    ) -> Result<HeaderValue, RegistryError> {
        let credentials = match self.credentials.as_ref() {
            Some(credentials) if credentials.authorizes_token(&realm) => Some(&credentials.basic),
            Some(_) => return Err(RegistryError::CredentialOrigin),
            None => None,
        };
        let retained = realm
            .query_pairs()
            .filter(|(key, _)| key != "scope" && key != "service")
            .map(|(key, value)| (key.into_owned(), value.into_owned()))
            .collect::<Vec<_>>();
        realm.set_query(None);
        {
            let mut query = realm.query_pairs_mut();
            query.extend_pairs(retained);
            if let Some(service) = service {
                query.append_pair("service", &service);
            }
            // Scope comes from the explicit operation, never the server challenge.
            let actions = if push { "pull,push" } else { "pull" };
            query.append_pair("scope", &format!("repository:{repository}:{actions}"));
        }
        let response = self
            .send(
                realm,
                &HeaderValue::from_static("application/json"),
                credentials,
            )
            .await?;
        require_success(&response)?;
        let bytes = bounded_bytes(response, MAX_TOKEN_BYTES).await?;
        let token: Token =
            serde_json::from_slice(&bytes).map_err(|_| RegistryError::Authentication)?;
        let value = match (token.token, token.access_token) {
            (Some(token), Some(access)) if token != access => {
                return Err(RegistryError::Authentication);
            }
            (Some(token), _) | (_, Some(token)) => token,
            _ => return Err(RegistryError::Authentication),
        };
        if value.is_empty()
            || value.len() > 64 * 1024
            || value
                .bytes()
                .any(|byte| byte.is_ascii_whitespace() || byte.is_ascii_control())
        {
            return Err(RegistryError::Authentication);
        }
        let mut authorization = HeaderValue::from_str(&format!("Bearer {value}"))
            .map_err(|_| RegistryError::Authentication)?;
        authorization.set_sensitive(true);
        Ok(authorization)
    }
}

pub(crate) struct RegistryRequest<'a> {
    pub url: Url,
    pub method: Method,
    pub media_type: &'a str,
    pub body: Option<&'a [u8]>,
    pub push: bool,
}

fn http_client(
    timeout: Duration,
    roots: &[reqwest::Certificate],
    bypass_proxy: bool,
) -> Result<Client, RegistryError> {
    let mut builder = Client::builder()
        .https_only(true)
        .redirect(reqwest::redirect::Policy::none())
        .no_gzip()
        .no_brotli()
        .no_deflate()
        .no_zstd()
        .timeout(timeout);
    for root in roots {
        builder = builder.add_root_certificate(root.clone());
    }
    if bypass_proxy {
        builder = builder.no_proxy();
    }
    builder.build().map_err(|_| RegistryError::Transport)
}

#[derive(Deserialize)]
struct Token {
    token: Option<String>,
    access_token: Option<String>,
}

async fn bounded_bytes(mut response: Response, maximum: u64) -> Result<Vec<u8>, RegistryError> {
    if response.content_length().is_some_and(|size| size > maximum) {
        return Err(RegistryError::Integrity);
    }
    let mut bytes = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|_| RegistryError::Transport)?
    {
        if (bytes.len() as u64).saturating_add(chunk.len() as u64) > maximum {
            return Err(RegistryError::Integrity);
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(bytes)
}

fn require_success(response: &Response) -> Result<(), RegistryError> {
    if response.status() != StatusCode::OK {
        return Err(RegistryError::Http(response.status().as_u16()));
    }
    Ok(())
}
fn is_redirect(status: StatusCode) -> bool {
    matches!(status.as_u16(), 301 | 302 | 303 | 307 | 308)
}
pub(crate) fn sha256(bytes: &[u8]) -> String {
    format!("sha256:{:x}", Sha256::digest(bytes))
}
fn is_loopback(url: &Url) -> bool {
    match url.host() {
        Some(url::Host::Ipv4(ip)) => ip.is_loopback(),
        Some(url::Host::Ipv6(ip)) => ip.is_loopback(),
        Some(url::Host::Domain(host)) => host.eq_ignore_ascii_case("localhost"),
        None => false,
    }
}

#[cfg(test)]
#[path = "client_tests.rs"]
mod tests;
