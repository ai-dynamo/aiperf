// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Runtime-only AWS Signature Version 4 materialization and HTTP signing.
//!
//! The AWS SDK credential chain itself is deliberately not linked here:
//! `aws-config` and its `aws-smithy-runtime`/`aws-sdk-sts` subtree would sit
//! on the workspace build's critical path ahead of every transport consumer.
//! The one SDK touchpoint — resolving the default or profile-named chain —
//! is installed process-wide by the owning composition crate
//! (`sigv4_aws`, behind the `sigv4` feature the `aiperf` command host enables) through
//! [`install_sigv4_chain_loader`]. Signing in a binary that never installed a
//! loader fails closed with a linkage diagnostic, never the oracle's
//! missing-credentials message.

use std::error::Error;
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::OnceLock;
use std::time::{Duration, SystemTime};

use crate::clock::UtcMonotonicAnchor;
use aws_credential_types::Credentials;
use aws_credential_types::provider::SharedCredentialsProvider;
use aws_sigv4::http_request::{
    PercentEncodingMode, SignableBody, SignableRequest, SigningParams, SigningSettings,
    UriPathNormalizationMode, sign,
};
use aws_sigv4::sign::v4;
use http::{HeaderName, HeaderValue, Method};

use crate::transport_http_wire::client::wire_headers::{WireHeaders, WireName, known};
use url::Url;

const CREDENTIAL_EXPIRY_SKEW: Duration = Duration::from_secs(30);
// Mirrored by the endpoint.auth_type "sigv4" validation in
// crate::endpoints::config — the two lists must change together.
const RESERVED_HEADERS: [&str; 3] = ["authorization", "x-amz-date", "x-amz-security-token"];

/// The `request_signer` plugin-category entry this module implements.
///
/// The oracle declares `sigv4` under its `request_signer` category
/// (`plugins.yaml` at the pinned oracle @ ea6756d171); `aiperf plugins`
/// projects this descriptor so the signer the binary can execute is
/// discoverable by the name the product documents. The oracle's copy names the
/// Python `botocore` credential chain, which this implementation does not use,
/// so the description names the chain actually installed here (see the module
/// documentation).
pub const REQUEST_SIGNER_ID: &str = "sigv4";

/// One-line product description of [`REQUEST_SIGNER_ID`].
pub const REQUEST_SIGNER_DESCRIPTION: &str = "AWS SigV4 request signing for SageMaker, Bedrock, \
                                              API Gateway, and any SigV4-protected endpoint. Uses \
                                              the AWS SDK credential chain.";

/// Endpoint-owned request intent. It contains no credential material.
///
/// Signing intent comes only
/// from authored endpoint configuration (the SageMaker transport's
/// derivation authors it explicitly), and the request URL's host never
/// overrides the authored scope.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SigV4Request {
    /// Explicit signing intent from endpoint configuration.
    ///
    /// The authored region and signing name are authoritative: the request
    /// URL's host never overrides them, and no SDK region fallback applies.
    /// `profile` selects a named AWS credentials profile at the transport
    /// boundary; unset uses the SDK's default credential chain.
    Explicit {
        /// AWS region of the credential scope.
        region: String,
        /// SigV4 signing name — the credential scope, which is not always
        /// the API id (the `sagemaker-runtime` API signs as `sagemaker`).
        service: String,
        /// Optional named AWS credentials profile.
        profile: Option<String>,
    },
    /// An S3 object read: the same explicit credential scope, signed under
    /// S3's canonical-request rules.
    ///
    /// S3 is the one service whose canonical request takes the request path
    /// as already URI-encoded exactly once and refuses RFC 3986 path
    /// normalization, so the generic signing style produces a signature S3
    /// rejects for any key that needs encoding. The signing name is always
    /// `s3`; only the region and an optional credentials profile are
    /// authored.
    S3 {
        /// AWS region of the credential scope.
        region: String,
        /// Optional named AWS credentials profile.
        profile: Option<String>,
    },
}

impl SigV4Request {
    /// Select explicit signing from authored endpoint configuration.
    ///
    /// Region and service must be valid non-empty credential-scope
    /// components; a profile, when given, must be non-empty. The signing name
    /// itself is not restricted to a known set — configuration validation
    /// requires only that it is non-empty, and this layer rejects a token that
    /// could not form a legal credential scope.
    pub fn explicit(
        region: impl Into<String>,
        service: impl Into<String>,
        profile: Option<String>,
    ) -> Result<Self, SigV4Error> {
        let region = region.into();
        let service = service.into();
        validate_scope_component(&region, "region")?;
        validate_scope_component(&service, "service")?;
        if profile
            .as_deref()
            .is_some_and(|name| name.trim().is_empty())
        {
            return Err(SigV4Error::new("AWS profile name is empty"));
        }
        Ok(Self::Explicit {
            region,
            service,
            profile,
        })
    }

    /// Select S3 signing for one object read.
    ///
    /// The region must be a valid non-empty credential-scope component and a
    /// profile, when given, must be non-empty. The signing name is owned
    /// here: S3 signs as `s3`.
    pub fn s3(region: impl Into<String>, profile: Option<String>) -> Result<Self, SigV4Error> {
        let region = region.into();
        validate_scope_component(&region, "region")?;
        if profile
            .as_deref()
            .is_some_and(|name| name.trim().is_empty())
        {
            return Err(SigV4Error::new("AWS profile name is empty"));
        }
        Ok(Self::S3 { region, profile })
    }

    /// The named AWS credentials profile selected by explicit intent.
    pub fn aws_profile(&self) -> Option<&str> {
        match self {
            Self::Explicit { profile, .. } | Self::S3 { profile, .. } => profile.as_deref(),
        }
    }

    /// Resolve the signing scope. Explicit intent is authoritative, so the
    /// request URL plays no part: the authored region and signing name
    /// resolve directly.
    pub fn resolve_scope(&self) -> Result<SigV4Scope, SigV4Error> {
        match self {
            Self::Explicit {
                region, service, ..
            } => SigV4Scope::new(region.clone(), service.clone()),
            Self::S3 { region, .. } => SigV4Scope::s3(region.clone()),
        }
    }
}

/// The service family whose canonical-request rules a signature follows.
///
/// Only S3 departs from the generic rules: it takes the request path as
/// already encoded once and rejects normalized paths.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SigV4SigningStyle {
    /// Generic AWS services: re-encode `%` in the path and normalize it.
    Generic,
    /// Leave the once-encoded path as-is and do not normalize it.
    S3,
}

/// Non-secret service and region inputs for one SigV4 operation.
///
/// The scope also carries the [signing style](SigV4SigningStyle), because the
/// style is a property of the service being signed for, not of the caller:
/// `s3` always signs under S3's canonical-request rules.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SigV4Scope {
    region: String,
    service: String,
    style: SigV4SigningStyle,
}

impl SigV4Scope {
    /// Validate one explicit signing scope under the generic rules.
    pub fn new(region: impl Into<String>, service: impl Into<String>) -> Result<Self, SigV4Error> {
        let region = region.into();
        let service = service.into();
        validate_scope_component(&region, "region")?;
        validate_scope_component(&service, "service")?;
        Ok(Self {
            region,
            service,
            style: SigV4SigningStyle::Generic,
        })
    }

    /// Validate an S3 object-read scope: signing name `s3`, S3's rules.
    pub fn s3(region: impl Into<String>) -> Result<Self, SigV4Error> {
        let region = region.into();
        validate_scope_component(&region, "region")?;
        Ok(Self {
            region,
            service: "s3".to_owned(),
            style: SigV4SigningStyle::S3,
        })
    }

    /// AWS region used in the credential scope.
    pub fn region(&self) -> &str {
        &self.region
    }

    /// AWS service used in the credential scope.
    pub fn service(&self) -> &str {
        &self.service
    }

    /// The canonical-request rules this scope signs under.
    pub fn style(&self) -> SigV4SigningStyle {
        self.style
    }
}

/// Runtime credential material that never enters protocol-v2 state.
#[derive(Clone)]
pub struct SigV4Credentials {
    credentials: Credentials,
}

impl SigV4Credentials {
    /// Construct credentials received from a runtime provider.
    pub fn new(
        access_key_id: impl Into<String>,
        secret_access_key: impl Into<String>,
        session_token: Option<String>,
        expires_after: Option<SystemTime>,
    ) -> Result<Self, SigV4Error> {
        let access_key_id = access_key_id.into();
        let secret_access_key = secret_access_key.into();
        if access_key_id.is_empty() {
            return Err(SigV4Error::new("AWS access key ID is empty"));
        }
        if secret_access_key.is_empty() {
            return Err(SigV4Error::new("AWS secret access key is empty"));
        }
        if session_token.as_deref().is_some_and(str::is_empty) {
            return Err(SigV4Error::new("AWS session token is empty"));
        }
        Ok(Self {
            credentials: Credentials::new(
                access_key_id,
                secret_access_key,
                session_token,
                expires_after,
                "aiperf-runtime",
            ),
        })
    }

    /// Wrap credentials returned by the AWS SDK's runtime provider chain.
    pub fn from_provider(credentials: Credentials) -> Result<Self, SigV4Error> {
        if credentials.access_key_id().is_empty() {
            return Err(SigV4Error::new(
                "AWS credential provider returned an empty access key ID",
            ));
        }
        if credentials.secret_access_key().is_empty() {
            return Err(SigV4Error::new(
                "AWS credential provider returned an empty secret access key",
            ));
        }
        if credentials.session_token().is_some_and(str::is_empty) {
            return Err(SigV4Error::new(
                "AWS credential provider returned an empty session token",
            ));
        }
        Ok(Self { credentials })
    }

    /// The freshness gate the per-profile credential cache consults before
    /// each signing: credentials expiring within the skew window are stale.
    pub(crate) fn ensure_fresh(&self, signing_time: SystemTime) -> Result<(), SigV4Error> {
        let Some(expiry) = self.credentials.expiry() else {
            return Ok(());
        };
        let refresh_deadline = signing_time
            .checked_add(CREDENTIAL_EXPIRY_SKEW)
            .ok_or_else(|| SigV4Error::new("AWS signing time is out of range"))?;
        if expiry <= refresh_deadline {
            return Err(SigV4Error::new(
                "AWS credentials are expired or too close to expiry",
            ));
        }
        Ok(())
    }
}

impl fmt::Debug for SigV4Credentials {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SigV4Credentials")
            .field("credential_material", &"<redacted>")
            .field("temporary", &self.credentials.session_token().is_some())
            .field("has_expiry", &self.credentials.expiry().is_some())
            .finish()
    }
}

/// A redacted signing or materialization failure.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SigV4Error {
    message: String,
}

impl SigV4Error {
    pub(crate) fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

/// The AWS SDK runtime configuration for one credential chain: the resolved
/// shared provider, or `None` when the chain has no credential source.
///
/// Only the installed [`SigV4ChainLoader`] constructs this; the transport
/// consumes the provider without naming an SDK type of its own.
#[derive(Clone)]
pub struct SigV4RuntimeConfig {
    pub(crate) credentials_provider: Option<SharedCredentialsProvider>,
}

impl SigV4RuntimeConfig {
    /// Wrap the credential-provider chain an installed loader resolved.
    pub fn from_chain(credentials_provider: Option<SharedCredentialsProvider>) -> Self {
        Self {
            credentials_provider,
        }
    }
}

/// The installed AWS SDK credential-chain loader: resolves one profile's
/// chain (`None` is the default chain) into its runtime configuration.
///
/// A plain `fn` pointer, not a trait object: the loader is a stateless pure
/// function of the process environment, so installation is idempotent and
/// order-free.
pub type SigV4ChainLoader =
    fn(Option<&str>) -> Pin<Box<dyn Future<Output = SigV4RuntimeConfig> + Send + '_>>;

static SIGV4_CHAIN_LOADER: OnceLock<SigV4ChainLoader> = OnceLock::new();

/// Install the process-wide AWS credential-chain loader.
///
/// Idempotent: the first install wins and repeats are ignored, so test
/// binaries sharing one process can each call it. The `aiperf` command host
/// installs the `sigv4_aws` loader at startup, before any command
/// dispatch.
pub fn install_sigv4_chain_loader(loader: SigV4ChainLoader) {
    let _ = SIGV4_CHAIN_LOADER.set(loader);
}

/// Load the AWS SDK's runtime configuration for one credential chain through
/// the installed loader.
///
/// Fails closed when no loader is linked in: a binary that never installed
/// the AWS SDK chain has a linkage/configuration defect, which must not
/// masquerade as the oracle's missing-credentials diagnostic.
pub(crate) async fn load_sigv4_runtime_config(
    profile: Option<&str>,
) -> Result<SigV4RuntimeConfig, SigV4Error> {
    let Some(loader) = SIGV4_CHAIN_LOADER.get() else {
        return Err(SigV4Error::new(
            "AWS SigV4 signing is unavailable in this binary: no credential-chain loader was \
             installed at startup (the aiperf command host installs the sigv4_aws loader)",
        ));
    };
    Ok(loader(profile).await)
}

impl fmt::Display for SigV4Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl Error for SigV4Error {}

/// Sign final URL, headers, and body bytes in place.
///
/// The signing headers join the request's [`WireHeaders`] in botocore's
/// `SigV4Auth` spellings (`Authorization`, `X-Amz-Date`,
/// `X-Amz-Security-Token`), appended after the composed headers as the
/// oracle's signer adds them to its header dict.
///
/// The canonical-request rules come from the scope's
/// [`style`](SigV4Scope::style). [`SigV4SigningStyle::S3`] leaves the
/// once-encoded path untouched and disables RFC 3986 normalization, matching
/// botocore's `S3SigV4Auth`, whose canonical URI is the URL path verbatim.
/// A caller signing for S3 must therefore pass a URL whose path is already
/// percent-encoded exactly once.
pub fn sign_request(
    method: &Method,
    url: &Url,
    headers: &mut WireHeaders,
    body: &[u8],
    scope: &SigV4Scope,
    credentials: &SigV4Credentials,
    signing_time: SystemTime,
) -> Result<(), SigV4Error> {
    for name in RESERVED_HEADERS {
        if headers.contains(&HeaderName::from_static(name)) {
            return Err(SigV4Error::new(format!(
                "request already contains reserved signing header {name}"
            )));
        }
    }
    if let Some(host) = headers.get(&http::header::HOST) {
        let expected = url_authority(url)?;
        if host.as_bytes() != expected.as_bytes() {
            return Err(SigV4Error::new(
                "request Host header does not match the signing URL authority",
            ));
        }
    }
    credentials.ensure_fresh(signing_time)?;

    let identity = credentials.credentials.clone().into();
    let mut settings = SigningSettings::default();
    if scope.style() == SigV4SigningStyle::S3 {
        settings.percent_encoding_mode = PercentEncodingMode::Single;
        settings.uri_path_normalization_mode = UriPathNormalizationMode::Disabled;
    }
    let params: SigningParams<'_> = v4::SigningParams::builder()
        .identity(&identity)
        .region(scope.region())
        .name(scope.service())
        .time(signing_time)
        .settings(settings)
        .build()
        .map_err(|_| SigV4Error::new("invalid AWS signing parameters"))?
        .into();
    let header_pairs = headers
        .iter()
        .map(|(name, value)| {
            value
                .to_str()
                .map(|value| (name.as_str(), value))
                .map_err(|_| SigV4Error::new("request contains a non-ASCII header value"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let signable = SignableRequest::new(
        method.as_str(),
        url.as_str(),
        header_pairs.into_iter(),
        SignableBody::Bytes(body),
    )
    .map_err(|_| SigV4Error::new("request URL cannot be canonicalized for AWS signing"))?;
    let (instructions, _) = sign(signable, &params)
        .map_err(|_| SigV4Error::new("AWS request signing failed"))?
        .into_parts();
    let (signed_headers, signed_query) = instructions.into_parts();
    if !signed_query.is_empty() {
        return Err(SigV4Error::new(
            "header-based AWS signing unexpectedly produced query parameters",
        ));
    }
    for header in signed_headers {
        let name = HeaderName::from_bytes(header.name().as_bytes())
            .map_err(|_| SigV4Error::new("AWS signer produced an invalid header name"))?;
        let mut value = HeaderValue::from_str(header.value())
            .map_err(|_| SigV4Error::new("AWS signer produced an invalid header value"))?;
        value.set_sensitive(
            header.sensitive()
                || name == http::header::AUTHORIZATION
                || name.as_str() == "x-amz-security-token",
        );
        let name = known::spelling_of(&name).unwrap_or_else(|| WireName::from(name));
        headers.insert(name, value);
    }
    Ok(())
}

/// Project one injected monotonic clock reading onto the SigV4 wall-clock domain.
pub fn signing_time(
    anchor: UtcMonotonicAnchor,
    monotonic_now_ns: i64,
) -> Result<SystemTime, SigV4Error> {
    let utc_ns = anchor
        .utc_ns_at(monotonic_now_ns)
        .map_err(|_| SigV4Error::new("cannot project the request clock onto UTC"))?;
    let utc_ns = u64::try_from(utc_ns)
        .map_err(|_| SigV4Error::new("request UTC time is before the Unix epoch"))?;
    Ok(SystemTime::UNIX_EPOCH + Duration::from_nanos(utc_ns))
}

fn validate_scope_component(value: &str, label: &str) -> Result<(), SigV4Error> {
    if value.is_empty()
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
    {
        return Err(SigV4Error::new(format!(
            "AWS signing {label} contains invalid characters"
        )));
    }
    Ok(())
}

fn url_authority(url: &Url) -> Result<String, SigV4Error> {
    let host = url
        .host_str()
        .ok_or_else(|| SigV4Error::new("AWS signing URL has no host"))?;
    Ok(match url.port() {
        Some(port) => format!("{host}:{port}"),
        None => host.to_owned(),
    })
}
