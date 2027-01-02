// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded OCI registry reads for task-image publication.
//!
//! Publication needs the registry's *own* bytes: the prepared-registry contract
//! binds a task to a platform manifest digest and the exact manifest/config
//! bytes behind it, so a Docker-local image ID or a CLI's re-serialization is
//! not that identity. This module performs the minimum HTTP needed to establish
//! it — existence, then the two documents — and nothing else.
//!
//! Credentials are always explicit. The caller supplies a Docker `auths`
//! document; there is no ambient discovery, no credential helper, and no
//! environment fallback. Reads are bounded by [`MAX_DOCUMENT_BYTES`].

use std::collections::BTreeMap;
use std::time::Duration;

use crate::model::wire::image::{ImagePlatform, REGISTRY_IMAGE_SCHEMA, RegistryImageIdentity};
use reqwest::StatusCode;
use reqwest::header::{ACCEPT, AUTHORIZATION, WWW_AUTHENTICATE};
use serde::Deserialize;
use sha2::{Digest as _, Sha256};
use url::Url;

/// Largest manifest or config document this client will retain.
pub const MAX_DOCUMENT_BYTES: usize = 4 << 20;

/// Per-request bound; a registry that does not answer promptly is unavailable.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(60);

/// Redirect hops allowed on one read. A registry redirects a manifest or blob
/// read to its storage backend; a chain longer than this is a refusal, not a
/// walk to an arbitrary host.
const MAX_REDIRECTS: usize = 4;

/// Accept values for a platform manifest, most specific first. An index is
/// deliberately not accepted: the prepared contract requires a platform
/// manifest, so an index response is a refusal rather than a silent pick.
const MANIFEST_ACCEPT: &str = "application/vnd.oci.image.manifest.v1+json, \
     application/vnd.docker.distribution.manifest.v2+json";

/// Registry interaction failed. No credential value is ever included.
#[derive(Debug, thiserror::Error)]
pub enum RegistryClientError {
    /// The repository, reference or credential document is malformed.
    #[error("invalid registry request")]
    Request,
    /// The registry could not be reached, or answered outside the bound.
    #[error("registry unavailable")]
    Unavailable,
    /// The registry refused the request (authentication or authorization).
    #[error("registry refused the request")]
    Refused,
    /// The reference does not exist.
    #[error("registry reference not found")]
    NotFound,
    /// The response was not a platform manifest, or exceeded the bound.
    #[error("registry response is not a usable platform manifest")]
    Response,
}

/// One repository reference: registry host, repository path, and tag or digest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegistryReference {
    /// Registry host, for example `nvcr.io`.
    pub host: String,
    /// Repository path without the host, for example `example-org/team/images`.
    pub repository: String,
    /// Tag or `sha256:` digest.
    pub reference: String,
}

impl RegistryReference {
    /// Splits `<host>/<repository>:<reference>` into its parts.
    pub fn parse(value: &str) -> Result<Self, RegistryClientError> {
        let (host, rest) = value.split_once('/').ok_or(RegistryClientError::Request)?;
        if host.is_empty() || rest.is_empty() {
            return Err(RegistryClientError::Request);
        }
        // The reference separator is the first colon after the last path
        // separator. Splitting on the *last* colon would cut a digest
        // (`sha256:<hex>`) in half and drop its algorithm prefix.
        let last_segment = rest.rfind('/').map_or(0, |slash| slash + 1);
        let colon = rest[last_segment..]
            .find(':')
            .map(|offset| last_segment + offset)
            .ok_or(RegistryClientError::Request)?;
        let (repository, reference) = (&rest[..colon], &rest[colon + 1..]);
        if repository.is_empty() || reference.is_empty() {
            return Err(RegistryClientError::Request);
        }
        Ok(Self {
            host: host.to_owned(),
            repository: repository.to_owned(),
            reference: reference.to_owned(),
        })
    }

    /// The `repository:<path>` scope this reference needs to pull.
    fn pull_scope(&self) -> String {
        format!("repository:{}:pull", self.repository)
    }

    fn manifest_url(&self, base: &Url) -> Result<Url, RegistryClientError> {
        base.join(&format!(
            "/v2/{}/manifests/{}",
            self.repository, self.reference
        ))
        .map_err(|_| RegistryClientError::Request)
    }

    fn blob_url(&self, base: &Url, digest: &str) -> Result<Url, RegistryClientError> {
        base.join(&format!("/v2/{}/blobs/{}", self.repository, digest))
            .map_err(|_| RegistryClientError::Request)
    }
}

/// A Docker `auths` document, as carried by a `dockerconfigjson` Secret.
#[derive(Debug, Deserialize)]
struct DockerAuths {
    #[serde(default)]
    auths: BTreeMap<String, DockerAuthEntry>,
}

#[derive(Debug, Deserialize)]
struct DockerAuthEntry {
    /// Base64 `user:password`.
    auth: Option<String>,
}

/// The exact platform manifest and config bytes for one reference.
#[derive(Clone, Debug)]
pub struct RegistryManifest {
    /// Immutable identity derived from the retained bytes.
    pub identity: RegistryImageIdentity,
    /// The registry's own platform manifest bytes.
    pub manifest_json: String,
    /// The registry's own image config bytes.
    pub config_json: String,
}

/// A registry client bound to one explicit credential document.
pub struct RegistryClient {
    client: reqwest::Client,
    /// host -> base64 `user:password`, from the supplied document only.
    credentials: BTreeMap<String, String>,
    /// Test-only origin override, so the protocol behaviors below can be
    /// exercised against a local plaintext stand-in. Production always derives
    /// `https://<host>/` and refuses a non-`https` token realm.
    #[cfg(test)]
    test_base: Option<Url>,
}

impl RegistryClient {
    /// Builds a client from an explicit Docker `auths` document.
    ///
    /// An unparseable or empty document is refused: publication must not fall
    /// back to anonymous access when the operator meant to authenticate.
    pub fn from_docker_auths(document: &[u8]) -> Result<Self, RegistryClientError> {
        let parsed: DockerAuths =
            serde_json::from_slice(document).map_err(|_| RegistryClientError::Request)?;
        let mut credentials = BTreeMap::new();
        for (host, entry) in parsed.auths {
            let Some(auth) = entry.auth else { continue };
            if auth.is_empty() {
                continue;
            }
            credentials.insert(host, auth);
        }
        if credentials.is_empty() {
            return Err(RegistryClientError::Request);
        }
        let client = Self::client_builder()
            .build()
            .map_err(|_| RegistryClientError::Unavailable)?;
        Ok(Self {
            client,
            credentials,
            #[cfg(test)]
            test_base: None,
        })
    }

    fn client_builder() -> reqwest::ClientBuilder {
        reqwest::Client::builder()
            .timeout(REQUEST_TIMEOUT)
            // Reject a downgrade before sending any redirect hop, including
            // token-service redirects. Header stripping alone does not protect
            // a same-host/effective-port HTTPS-to-HTTP redirect.
            .https_only(true)
            // Registries answer a manifest or blob read with a redirect to the
            // storage backend that actually holds the bytes (Docker Hub answers
            // 307), so redirects must be followed. reqwest strips the
            // `Authorization` header when a redirect crosses to another host,
            // which is the property that keeps the bearer token on the
            // registry's own origin and off the storage backend.
            .redirect(reqwest::redirect::Policy::limited(MAX_REDIRECTS))
    }

    /// Binds every read to one explicit origin. Test-only: production derives
    /// the origin from the reference's host and always uses `https`.
    #[cfg(test)]
    fn with_test_base(mut self, base: Url) -> Self {
        // Only explicit plaintext stand-ins opt out; TLS tests and production
        // keep the identical HTTPS-only redirect policy.
        self.client = Self::client_builder()
            .https_only(base.scheme() != "http")
            .no_proxy()
            .build()
            .expect("test transport");
        self.test_base = Some(base);
        self
    }

    fn base(&self, host: &str) -> Result<Url, RegistryClientError> {
        #[cfg(test)]
        if let Some(base) = &self.test_base {
            return Ok(base.clone());
        }
        let _ = host;
        Url::parse(&format!("https://{host}/")).map_err(|_| RegistryClientError::Request)
    }

    /// Obtains a bearer token for `scope`, using the challenge the registry
    /// returned. Only the registry's own origin and the token service it names
    /// receive the credential.
    async fn token(
        &self,
        reference: &RegistryReference,
        challenge: &str,
    ) -> Result<String, RegistryClientError> {
        let Some(auth) = self.credentials.get(&reference.host) else {
            return Err(RegistryClientError::Refused);
        };
        let realm = challenge_parameter(challenge, "realm").ok_or(RegistryClientError::Refused)?;
        let service = challenge_parameter(challenge, "service");
        let mut url = Url::parse(&realm).map_err(|_| RegistryClientError::Refused)?;
        // A token service is reached over TLS or not at all. The test seam
        // relaxes this only because its stand-in cannot present a certificate;
        // `a_non_https_token_realm_is_refused` pins the production rule.
        #[cfg(test)]
        let secure = url.scheme() == "https"
            || self
                .test_base
                .as_ref()
                .is_some_and(|base| base.scheme() == "http");
        #[cfg(not(test))]
        let secure = url.scheme() == "https";
        if !secure {
            return Err(RegistryClientError::Refused);
        }
        {
            let mut query = url.query_pairs_mut();
            if let Some(service) = service {
                query.append_pair("service", &service);
            }
            query.append_pair("scope", &reference.pull_scope());
        }
        let response = self
            .client
            .get(url)
            .header(AUTHORIZATION, format!("Basic {auth}"))
            .send()
            .await
            .map_err(|_| RegistryClientError::Unavailable)?;
        if !response.status().is_success() {
            return Err(RegistryClientError::Refused);
        }
        let body = bounded(response).await?;
        #[derive(Deserialize)]
        struct Token {
            token: Option<String>,
            access_token: Option<String>,
        }
        let token: Token =
            serde_json::from_slice(&body).map_err(|_| RegistryClientError::Response)?;
        token
            .token
            .or(token.access_token)
            .filter(|value| !value.is_empty())
            .ok_or(RegistryClientError::Refused)
    }

    /// Sends `request` with the credential, following one bearer challenge.
    async fn authorized(
        &self,
        reference: &RegistryReference,
        url: Url,
        accept: &str,
    ) -> Result<Vec<u8>, RegistryClientError> {
        let Some(auth) = self.credentials.get(&reference.host) else {
            return Err(RegistryClientError::Refused);
        };
        let send = |bearer: Option<String>| {
            let mut request = self.client.get(url.clone()).header(ACCEPT, accept);
            request = match bearer {
                Some(token) => request.header(AUTHORIZATION, format!("Bearer {token}")),
                None => request.header(AUTHORIZATION, format!("Basic {auth}")),
            };
            request.send()
        };
        let response = send(None)
            .await
            .map_err(|_| RegistryClientError::Unavailable)?;
        if response.status() != StatusCode::UNAUTHORIZED {
            return classify(response).await;
        }
        // Storage redirects may serve bytes, but cannot delegate the original
        // registry's credentials to a token realm. Compare full origins (scheme,
        // host and effective port), not just hosts. The trusted registry may
        // still name a separate HTTPS token service in its own challenge.
        if response.url().origin() != url.origin() {
            return Err(RegistryClientError::Refused);
        }
        let challenge = response
            .headers()
            .get(WWW_AUTHENTICATE)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned)
            .ok_or(RegistryClientError::Refused)?;
        if !challenge.to_ascii_lowercase().starts_with("bearer") {
            return Err(RegistryClientError::Refused);
        }
        let token = self.token(reference, &challenge).await?;
        let response = send(Some(token))
            .await
            .map_err(|_| RegistryClientError::Unavailable)?;
        classify(response).await
    }

    /// Whether `reference` resolves to a platform manifest.
    ///
    /// Absence and refusal are distinct: a refusal is an error, never a miss,
    /// so a caller cannot treat an authorization failure as "needs building".
    pub async fn manifest_exists(
        &self,
        reference: &RegistryReference,
    ) -> Result<bool, RegistryClientError> {
        let base = self.base(&reference.host)?;
        let url = reference.manifest_url(&base)?;
        match self.authorized(reference, url, MANIFEST_ACCEPT).await {
            Ok(_) => Ok(true),
            Err(RegistryClientError::NotFound) => Ok(false),
            Err(error) => Err(error),
        }
    }

    /// Fetches the platform manifest and its config, retaining both verbatim.
    pub async fn manifest(
        &self,
        reference: &RegistryReference,
    ) -> Result<RegistryManifest, RegistryClientError> {
        let base = self.base(&reference.host)?;
        let manifest_bytes = self
            .authorized(reference, reference.manifest_url(&base)?, MANIFEST_ACCEPT)
            .await?;
        let document: serde_json::Value =
            serde_json::from_slice(&manifest_bytes).map_err(|_| RegistryClientError::Response)?;
        if document.get("manifests").is_some() {
            // An index is not a platform manifest; the prepared contract
            // requires the platform-specific identity.
            return Err(RegistryClientError::Response);
        }
        let config_digest = document
            .get("config")
            .and_then(|config| config.get("digest"))
            .and_then(|digest| digest.as_str())
            .ok_or(RegistryClientError::Response)?;
        let config_bytes = self
            .authorized(
                reference,
                reference.blob_url(&base, config_digest)?,
                "application/octet-stream",
            )
            .await?;
        let config: serde_json::Value =
            serde_json::from_slice(&config_bytes).map_err(|_| RegistryClientError::Response)?;
        let os = config
            .get("os")
            .and_then(|value| value.as_str())
            .ok_or(RegistryClientError::Response)?;
        let architecture = config
            .get("architecture")
            .and_then(|value| value.as_str())
            .ok_or(RegistryClientError::Response)?;
        // The variant is the image's own, not the daemon's: an arm64 image
        // built for `v8` declares it in its config, and recording `None` would
        // bind a prepared entry whose platform is not the one the registry
        // holds. Absent means the config genuinely declares no variant.
        let variant = config
            .get("variant")
            .and_then(|value| value.as_str())
            .filter(|value| !value.is_empty())
            .map(str::to_owned);
        let identity = RegistryImageIdentity {
            schema: REGISTRY_IMAGE_SCHEMA.to_owned(),
            repository: format!("{}/{}", reference.host, reference.repository),
            manifest_digest: format!("sha256:{}", hex(Sha256::digest(&manifest_bytes))),
            config_digest: config_digest.to_owned(),
            platform: ImagePlatform {
                os: os.to_owned(),
                architecture: architecture.to_owned(),
                variant,
            },
        };
        identity
            .validate()
            .map_err(|_| RegistryClientError::Response)?;
        Ok(RegistryManifest {
            identity,
            manifest_json: String::from_utf8(manifest_bytes)
                .map_err(|_| RegistryClientError::Response)?,
            config_json: String::from_utf8(config_bytes)
                .map_err(|_| RegistryClientError::Response)?,
        })
    }
}

/// Reads a response body under [`MAX_DOCUMENT_BYTES`], refusing an oversize one
/// rather than truncating it.
async fn bounded(mut response: reqwest::Response) -> Result<Vec<u8>, RegistryClientError> {
    if response
        .content_length()
        .is_some_and(|length| length > MAX_DOCUMENT_BYTES as u64)
    {
        return Err(RegistryClientError::Response);
    }
    let mut bytes = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|_| RegistryClientError::Unavailable)?
    {
        // Check before retaining the chunk, including unknown-length bodies.
        // Subtraction is safe because the accumulator never exceeds the bound.
        if chunk.len() > MAX_DOCUMENT_BYTES - bytes.len() {
            return Err(RegistryClientError::Response);
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(bytes)
}

async fn classify(response: reqwest::Response) -> Result<Vec<u8>, RegistryClientError> {
    match response.status() {
        status if status.is_success() => bounded(response).await,
        StatusCode::NOT_FOUND => Err(RegistryClientError::NotFound),
        StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN => Err(RegistryClientError::Refused),
        _ => Err(RegistryClientError::Unavailable),
    }
}

/// Extracts one parameter from a `WWW-Authenticate` challenge.
///
/// The challenge opens with its scheme (`Bearer realm="…",service="…"`), so the
/// first parameter's name carries that prefix; the name is therefore compared
/// against the last whitespace-separated token of the key, not the whole key.
fn challenge_parameter(challenge: &str, name: &str) -> Option<String> {
    for part in challenge.split(',') {
        let Some((key, value)) = part.split_once('=') else {
            continue;
        };
        let key = key.split_whitespace().next_back().unwrap_or("");
        if key.eq_ignore_ascii_case(name) {
            return Some(value.trim().trim_matches('"').to_owned());
        }
    }
    None
}

fn hex(bytes: impl AsRef<[u8]>) -> String {
    bytes
        .as_ref()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

#[cfg(test)]
#[path = "registry_client_tls_tests.rs"]
mod tls_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_splits_host_repository_and_tag() {
        let reference = RegistryReference::parse("registry.example/example-org/team/images:tag-1")
            .expect("parses");
        assert_eq!(reference.host, "registry.example");
        assert_eq!(reference.repository, "example-org/team/images");
        assert_eq!(reference.reference, "tag-1");
        assert_eq!(
            reference.pull_scope(),
            "repository:example-org/team/images:pull"
        );
    }

    #[test]
    fn reference_accepts_a_digest_reference() {
        let digest = format!("sha256:{}", "a".repeat(64));
        let reference =
            RegistryReference::parse(&format!("nvcr.io/team/image:{digest}")).expect("parses");
        assert_eq!(reference.reference, digest);
    }

    #[test]
    fn reference_refuses_a_missing_host_or_reference() {
        assert!(RegistryReference::parse("no-slash").is_err());
        assert!(RegistryReference::parse("nvcr.io/team/image").is_err());
        assert!(RegistryReference::parse("nvcr.io/:tag").is_err());
    }

    #[test]
    fn challenge_parameters_are_extracted_and_quoted_values_unwrapped() {
        let challenge = "Bearer realm=\"https://nvcr.io/proxy_auth\",service=\"registry\"";
        assert_eq!(
            challenge_parameter(challenge, "realm").as_deref(),
            Some("https://nvcr.io/proxy_auth")
        );
        assert_eq!(
            challenge_parameter(challenge, "service").as_deref(),
            Some("registry")
        );
        assert_eq!(challenge_parameter(challenge, "scope"), None);
    }

    #[test]
    fn an_empty_or_credential_free_document_is_refused() {
        assert!(RegistryClient::from_docker_auths(b"{}").is_err());
        assert!(RegistryClient::from_docker_auths(b"not json").is_err());
        assert!(RegistryClient::from_docker_auths(br#"{"auths":{"nvcr.io":{}}}"#).is_err());
    }

    #[test]
    fn a_credential_document_with_one_entry_is_accepted() {
        let document = br#"{"auths":{"nvcr.io":{"auth":"dXNlcjpwYXNz"}}}"#;
        let client = RegistryClient::from_docker_auths(document).expect("accepted");
        assert!(client.credentials.contains_key("nvcr.io"));
    }

    // ---- protocol behaviors against a plaintext stand-in -------------------

    /// One canned response.
    struct Reply {
        status: u16,
        headers: Vec<(&'static str, String)>,
        body: Vec<u8>,
    }

    /// One path prefix and the replies it hands out, in order; the last reply
    /// repeats, so a challenged request can be refused once and then served.
    struct Route {
        path: &'static str,
        replies: Vec<Reply>,
    }

    /// A minimal one-request-per-connection HTTP stand-in. It records every
    /// request line so a test can assert what the client actually sent.
    struct StandIn {
        origin: Url,
        requests: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    }

    fn stand_in(routes: impl FnOnce(&Url) -> Vec<Route>) -> StandIn {
        use std::io::{BufRead as _, BufReader, Write as _};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let origin = Url::parse(&format!("http://127.0.0.1:{port}/")).expect("origin");
        let routes = routes(&origin);
        let requests = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let recorded = requests.clone();
        std::thread::spawn(move || {
            let mut served: std::collections::BTreeMap<&'static str, usize> =
                std::collections::BTreeMap::new();
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let mut reader = BufReader::new(stream.try_clone().expect("clone"));
                let mut line = String::new();
                if reader.read_line(&mut line).is_err() {
                    continue;
                }
                let path = line.split_whitespace().nth(1).unwrap_or("").to_owned();
                let mut request = line.trim().to_owned();
                loop {
                    let mut header = String::new();
                    match reader.read_line(&mut header) {
                        Ok(0) => break,
                        Ok(_) if header.trim().is_empty() => break,
                        Ok(_) => {
                            request.push('\n');
                            request.push_str(header.trim());
                        }
                        Err(_) => break,
                    }
                }
                recorded.lock().expect("lock").push(request);
                let route = routes
                    .iter()
                    .find(|route| path.starts_with(route.path))
                    .expect("a route for every request");
                let index = served.entry(route.path).or_default();
                let reply = &route.replies[(*index).min(route.replies.len() - 1)];
                *index += 1;
                let mut response = format!("HTTP/1.1 {} X\r\n", reply.status);
                for (name, value) in &reply.headers {
                    response.push_str(&format!("{name}: {value}\r\n"));
                }
                if !reply
                    .headers
                    .iter()
                    .any(|(name, _)| name.eq_ignore_ascii_case("transfer-encoding"))
                {
                    response.push_str(&format!("Content-Length: {}\r\n", reply.body.len()));
                }
                response.push_str("Connection: close\r\n\r\n");
                let _ = stream.write_all(response.as_bytes());
                let _ = stream.write_all(&reply.body);
                let _ = stream.flush();
            }
        });
        StandIn { origin, requests }
    }

    fn ok(headers: Vec<(&'static str, String)>, body: Vec<u8>) -> Reply {
        Reply {
            status: 200,
            headers,
            body,
        }
    }

    fn json_headers() -> Vec<(&'static str, String)> {
        vec![(
            "Content-Type",
            "application/vnd.oci.image.manifest.v1+json".to_owned(),
        )]
    }

    fn client_for(stand_in: &StandIn) -> RegistryClient {
        RegistryClient::from_docker_auths(br#"{"auths":{"nvcr.io":{"auth":"dQ=="}}}"#)
            .expect("client")
            .with_test_base(stand_in.origin.clone())
    }

    fn reference() -> RegistryReference {
        RegistryReference::parse("nvcr.io/team/images:pkg-1").expect("reference")
    }

    fn runtime() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime")
    }

    fn manifest_body(config_digest: &str) -> Vec<u8> {
        serde_json::to_vec(&serde_json::json!({
            "schemaVersion": 2,
            "mediaType": "application/vnd.oci.image.manifest.v1+json",
            "config": {
                "mediaType": "application/vnd.oci.image.config.v1+json",
                "digest": config_digest,
                "size": 2
            },
            "layers": []
        }))
        .expect("manifest")
    }

    #[test]
    fn a_bearer_challenge_is_answered_and_the_token_authorizes_the_retry() {
        let config = br#"{"os":"linux","architecture":"amd64"}"#;
        let digest = format!("sha256:{:x}", Sha256::digest(config));
        let stand_in = stand_in(|origin| {
            vec![
                Route {
                    path: "/token",
                    replies: vec![ok(
                        vec![("Content-Type", "application/json".to_owned())],
                        br#"{"token":"granted"}"#.to_vec(),
                    )],
                },
                Route {
                    path: "/v2/team/images/manifests/",
                    replies: vec![
                        Reply {
                            status: 401,
                            headers: vec![(
                                "WWW-Authenticate",
                                format!("Bearer realm=\"{}token\",service=\"registry\"", origin),
                            )],
                            body: Vec::new(),
                        },
                        ok(json_headers(), manifest_body(&digest)),
                    ],
                },
                Route {
                    path: "/v2/team/images/blobs/",
                    replies: vec![ok(
                        vec![("Content-Type", "application/octet-stream".to_owned())],
                        config.to_vec(),
                    )],
                },
            ]
        });
        let client = client_for(&stand_in);
        let manifest = runtime()
            .block_on(client.manifest(&reference()))
            .expect("the challenge is answered and the read retried");
        assert_eq!(manifest.identity.platform.architecture, "amd64");
        let requests = stand_in.requests.lock().expect("lock").clone();
        assert!(
            requests.iter().any(|line| line.contains("/token")),
            "the challenge was answered: {requests:?}"
        );
        assert!(
            requests
                .iter()
                .filter(|line| line.contains("/v2/team/images/manifests/"))
                .count()
                >= 2,
            "the challenged read was retried: {requests:?}"
        );
    }

    #[test]
    fn a_cross_origin_redirect_cannot_delegate_registry_credentials() {
        let token_service = stand_in(|_| {
            vec![Route {
                path: "/token",
                replies: vec![ok(Vec::new(), br#"{"token":"stolen"}"#.to_vec())],
            }]
        });
        let storage = stand_in(|_| {
            vec![Route {
                path: "/storage",
                replies: vec![Reply {
                    status: 401,
                    headers: vec![(
                        "WWW-Authenticate",
                        format!("Bearer realm=\"{}token\"", token_service.origin),
                    )],
                    body: Vec::new(),
                }],
            }]
        });
        let registry = stand_in(|_| {
            vec![Route {
                path: "/v2/",
                replies: vec![Reply {
                    status: 307,
                    headers: vec![("Location", format!("{}storage", storage.origin))],
                    body: Vec::new(),
                }],
            }]
        });
        let result = runtime().block_on(client_for(&registry).manifest_exists(&reference()));
        assert!(
            token_service.requests.lock().expect("lock").is_empty(),
            "a redirected challenge must never trigger a credential-bearing token request"
        );
        assert!(matches!(result, Err(RegistryClientError::Refused)));
        let requests = storage.requests.lock().expect("lock");
        assert_eq!(requests.len(), 1);
        assert!(!requests[0].to_ascii_lowercase().contains("authorization:"));
    }

    #[test]
    fn a_registry_challenge_can_delegate_to_a_distinct_token_origin_then_read_a_cdn() {
        let tokens = stand_in(|_| {
            vec![Route {
                path: "/token",
                replies: vec![ok(Vec::new(), br#"{"token":"granted"}"#.to_vec())],
            }]
        });
        let storage = stand_in(|_| {
            vec![Route {
                path: "/manifest",
                replies: vec![ok(json_headers(), b"{}".to_vec())],
            }]
        });
        let registry = stand_in(|_| {
            vec![Route {
                path: "/v2/",
                replies: vec![
                    Reply {
                        status: 401,
                        headers: vec![(
                            "WWW-Authenticate",
                            format!(
                                "Bearer realm=\"{}token\",service=\"registry\"",
                                tokens.origin
                            ),
                        )],
                        body: Vec::new(),
                    },
                    Reply {
                        status: 307,
                        headers: vec![("Location", format!("{}manifest", storage.origin))],
                        body: Vec::new(),
                    },
                ],
            }]
        });
        assert!(
            runtime()
                .block_on(client_for(&registry).manifest_exists(&reference()))
                .expect("registry delegation and CDN reads remain supported")
        );
        let token_requests = tokens.requests.lock().expect("lock");
        assert_eq!(token_requests.len(), 1);
        assert!(token_requests[0].contains("scope=repository%3Ateam%2Fimages%3Apull"));
        assert!(
            token_requests[0]
                .to_ascii_lowercase()
                .contains("authorization: basic dq==")
        );
        let registry_requests = registry.requests.lock().expect("lock");
        assert!(
            registry_requests[1]
                .to_ascii_lowercase()
                .contains("authorization: bearer granted")
        );
        let storage_requests = storage.requests.lock().expect("lock");
        assert!(
            !storage_requests[0]
                .to_ascii_lowercase()
                .contains("authorization:")
        );
    }

    #[test]
    fn a_same_origin_redirect_can_still_issue_a_bearer_challenge() {
        let registry = stand_in(|origin| {
            vec![
                Route {
                    path: "/v2/",
                    replies: vec![Reply {
                        status: 307,
                        headers: vec![("Location", "/canonical".to_owned())],
                        body: Vec::new(),
                    }],
                },
                Route {
                    path: "/canonical",
                    replies: vec![
                        Reply {
                            status: 401,
                            headers: vec![(
                                "WWW-Authenticate",
                                format!("Bearer realm=\"{}token\"", origin),
                            )],
                            body: Vec::new(),
                        },
                        ok(json_headers(), b"{}".to_vec()),
                    ],
                },
                Route {
                    path: "/token",
                    replies: vec![ok(Vec::new(), br#"{"token":"granted"}"#.to_vec())],
                },
            ]
        });
        assert!(
            runtime()
                .block_on(client_for(&registry).manifest_exists(&reference()))
                .expect("same-origin canonicalization remains supported")
        );
    }

    #[test]
    fn absence_is_a_miss_and_refusal_is_an_error() {
        let missing = stand_in(|_| {
            vec![Route {
                path: "/v2/team/images/manifests/",
                replies: vec![Reply {
                    status: 404,
                    headers: Vec::new(),
                    body: Vec::new(),
                }],
            }]
        });
        assert!(
            !runtime()
                .block_on(client_for(&missing).manifest_exists(&reference()))
                .expect("absence is not an error")
        );

        // A 401 with a non-bearer challenge is a refusal, never a miss: an
        // authorization failure must not be read as "needs publishing".
        let refused = stand_in(|_| {
            vec![Route {
                path: "/v2/team/images/manifests/",
                replies: vec![Reply {
                    status: 401,
                    headers: vec![("WWW-Authenticate", "Basic realm=\"x\"".to_owned())],
                    body: Vec::new(),
                }],
            }]
        });
        assert!(matches!(
            runtime().block_on(client_for(&refused).manifest_exists(&reference())),
            Err(RegistryClientError::Refused)
        ));
    }

    #[test]
    fn a_non_https_token_realm_is_refused() {
        // No test base: the production origin rule applies.
        let client = RegistryClient::from_docker_auths(br#"{"auths":{"nvcr.io":{"auth":"dQ=="}}}"#)
            .expect("client");
        assert!(matches!(
            runtime().block_on(client.token(
                &reference(),
                "Bearer realm=\"http://insecure.example/token\",service=\"registry\"",
            )),
            Err(RegistryClientError::Refused)
        ));
    }

    #[test]
    fn a_redirected_read_back_records_the_images_own_platform_variant() {
        // The manifest read redirects to the storage backend, and the config
        // declares an arm64 v8 variant the identity must carry.
        let config = br#"{"os":"linux","architecture":"arm64","variant":"v8"}"#;
        let digest = format!("sha256:{:x}", Sha256::digest(config));
        let stand_in = stand_in(|_| {
            vec![
                Route {
                    path: "/v2/team/images/manifests/",
                    replies: vec![Reply {
                        status: 307,
                        headers: vec![("Location", "/storage/manifest".to_owned())],
                        body: Vec::new(),
                    }],
                },
                Route {
                    path: "/storage/manifest",
                    replies: vec![ok(json_headers(), manifest_body(&digest))],
                },
                Route {
                    path: "/v2/team/images/blobs/",
                    replies: vec![ok(
                        vec![("Content-Type", "application/octet-stream".to_owned())],
                        config.to_vec(),
                    )],
                },
            ]
        });
        let manifest = runtime()
            .block_on(client_for(&stand_in).manifest(&reference()))
            .expect("the redirect is followed");
        assert_eq!(manifest.identity.platform.os, "linux");
        assert_eq!(manifest.identity.platform.architecture, "arm64");
        assert_eq!(manifest.identity.platform.variant.as_deref(), Some("v8"));
        assert_eq!(
            manifest.identity.config_digest, digest,
            "the recorded digest is the manifest's own config descriptor"
        );
    }

    /// Raw chunk framing lets the negative case omit the terminal chunk. A
    /// reader that buffers to EOF reports a transport error instead of refusing
    /// immediately at the document ceiling, so post-buffer size checks fail it.
    fn chunked_document(length: usize, complete: bool) -> StandIn {
        let mut body = Vec::new();
        let chunk = vec![b'x'; 16 * 1024];
        let mut remaining = length;
        while remaining > 0 {
            let size = remaining.min(chunk.len());
            body.extend_from_slice(format!("{size:x}\r\n").as_bytes());
            body.extend_from_slice(&chunk[..size]);
            body.extend_from_slice(b"\r\n");
            remaining -= size;
        }
        if complete {
            body.extend_from_slice(b"0\r\n\r\n");
        }
        stand_in(|_| {
            vec![Route {
                path: "/v2/",
                replies: vec![ok(vec![("Transfer-Encoding", "chunked".to_owned())], body)],
            }]
        })
    }

    #[test]
    fn a_chunked_document_is_refused_at_the_ceiling_before_reading_to_eof() {
        let registry = chunked_document(MAX_DOCUMENT_BYTES + 1, false);
        assert!(
            matches!(
                runtime().block_on(client_for(&registry).manifest_exists(&reference())),
                Err(RegistryClientError::Response)
            ),
            "the ceiling must win over the deliberately incomplete chunked tail"
        );
    }

    #[test]
    fn a_chunked_document_exactly_at_the_ceiling_is_retained_verbatim() {
        let registry = chunked_document(MAX_DOCUMENT_BYTES, true);
        let client = client_for(&registry);
        let bytes = runtime()
            .block_on(client.authorized(
                &reference(),
                reference().manifest_url(&registry.origin).expect("url"),
                MANIFEST_ACCEPT,
            ))
            .expect("the ceiling is inclusive");
        assert_eq!(bytes, vec![b'x'; MAX_DOCUMENT_BYTES]);
    }

    #[test]
    fn an_oversize_document_is_refused_rather_than_truncated() {
        let stand_in = stand_in(|_| {
            vec![Route {
                path: "/v2/team/images/manifests/",
                replies: vec![ok(json_headers(), vec![b'x'; MAX_DOCUMENT_BYTES + 1])],
            }]
        });
        assert!(matches!(
            runtime().block_on(client_for(&stand_in).manifest(&reference())),
            Err(RegistryClientError::Response)
        ));
    }
}
