// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Remote dataset references (`hf://`, `s3://`, `https://`) for `--input-file`.
//!
//! Parsing is the parse stage of the remote-source pipeline: it decides the
//! scheme, decomposes the reference into the pieces each resolver needs, and
//! refuses anything the product does not support. Every diagnostic carries the
//! redacted form of the reference, never the raw one, because a presigned URL's
//! query string is a credential.

use std::fmt;

use aiperf_core::model::exchange::redact::{
    hex_value, is_decoded_sensitive_query_parameter_name, redact_url,
};

/// Schemes `--input-file` accepts as a remote reference.
pub const SUPPORTED_SCHEMES: [&str; 4] = ["hf", "s3", "https", "http"];

/// The transport a reference names.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Scheme {
    /// A Hugging Face dataset repository, optionally pinned to a revision.
    HuggingFace,
    /// An S3 bucket object or prefix.
    S3,
    /// A single `https://` URL.
    Https,
    /// A single `http://` URL.
    Http,
}

impl Scheme {
    /// The scheme's spelling without `://`.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::HuggingFace => "hf",
            Self::S3 => "s3",
            Self::Https => "https",
            Self::Http => "http",
        }
    }
}

/// One downloaded data file's portable provenance, independent of the resolver
/// that produced it or the transport it used.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResolvedFile {
    /// URL file name or repository-relative path.
    pub path: String,
    /// Lowercase hex SHA-256 of the downloaded bytes.
    pub sha256: String,
    /// Downloaded byte length.
    pub size_bytes: u64,
}

/// Scheme-specific decomposition of a remote reference.
#[derive(Clone, Eq, PartialEq)]
pub struct ParsedRef {
    /// The transport the reference names.
    pub scheme: Scheme,
    /// HF repo id (`org/repo`), S3 bucket, or the full URL for http(s).
    pub location: String,
    /// Path inside the repo or bucket; `None` for a repo/bucket root or an
    /// http(s) URL.
    pub path: Option<String>,
    /// HF revision (percent-decoded) or S3 `versionId`.
    pub revision: Option<String>,
    /// S3 ETag or prefix-listing pin, distinct from a real `versionId`.
    pub list_pin: Option<String>,
    /// Required lowercase SHA-256 from an HTTP(S) `#sha256=` content pin.
    pub content_sha256: Option<String>,
    /// True when the syntax alone says this names a repo or prefix rather than
    /// one object.
    pub is_container: bool,
}

/// A dataset location on Hugging Face, S3, or an HTTP(S) server.
#[derive(Clone, Eq, PartialEq)]
pub struct RemoteRef {
    raw: String,
    parsed: ParsedRef,
}

/// Why a remote reference could not be parsed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RefParseError {
    /// The offending reference with credentials redacted.
    pub display: String,
    /// What is wrong, as a complete sentence fragment.
    pub what: String,
}

impl fmt::Display for RefParseError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.what)
    }
}

impl std::error::Error for RefParseError {}

/// Return true for strings of the form `<scheme>://...`.
#[must_use]
pub fn is_remote_ref(value: &str) -> bool {
    scheme_prefix(value).is_some()
}

/// Whether an HF revision is an immutable 40-lowercase-hex commit identity.
#[must_use]
pub fn is_immutable_hf_revision(revision: &str) -> bool {
    revision.len() == 40
        && revision
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// The lowercase scheme of `value`, or `None` when it carries no `scheme://`.
fn scheme_prefix(value: &str) -> Option<&str> {
    let (scheme, _) = value.split_once("://")?;
    if scheme.is_empty()
        || !scheme.starts_with(|character: char| character.is_ascii_alphabetic())
        || !scheme.chars().all(|character| {
            character.is_ascii_alphanumeric() || matches!(character, '+' | '-' | '.')
        })
    {
        return None;
    }
    Some(scheme)
}

impl RemoteRef {
    /// Parse a remote reference, refusing unsupported schemes and malformed forms.
    ///
    /// # Errors
    ///
    /// Returns [`RefParseError`] for an unsupported scheme or a reference that
    /// does not name a repo, bucket, or host.
    pub fn parse(value: &str) -> Result<Self, RefParseError> {
        let display = redact_url(value);
        let Some(scheme) = scheme_prefix(value) else {
            let what = format!("'{display}' is not a remote reference");
            return Err(RefParseError { display, what });
        };
        let rest = &value[scheme.len() + 3..];
        let parsed = match scheme.to_ascii_lowercase().as_str() {
            "hf" => parse_hugging_face(value, rest)?,
            "s3" => parse_s3(value, rest)?,
            "https" => parse_http(value, Scheme::Https)?,
            "http" => parse_http(value, Scheme::Http)?,
            other => {
                let supported = SUPPORTED_SCHEMES
                    .iter()
                    .map(|scheme| format!("{scheme}://"))
                    .collect::<Vec<_>>()
                    .join(", ");
                return Err(RefParseError {
                    display: display.clone(),
                    what: format!(
                        "Unsupported dataset reference scheme '{other}://' in '{display}'. \
                         Supported schemes: {supported}."
                    ),
                });
            }
        };
        Ok(Self {
            raw: value.to_owned(),
            parsed,
        })
    }

    /// The reference exactly as the user authored it. Never log this directly:
    /// it may hold a credential.
    #[must_use]
    pub fn raw(&self) -> &str {
        &self.raw
    }

    /// The scheme-specific decomposition.
    #[must_use]
    pub fn parsed(&self) -> &ParsedRef {
        &self.parsed
    }

    /// The transport this reference names.
    #[must_use]
    pub fn scheme(&self) -> Scheme {
        self.parsed.scheme
    }

    /// The reference with credentials redacted; safe for logs and artifacts.
    #[must_use]
    pub fn display(&self) -> String {
        redact_url(&self.raw)
    }

    /// Normalized identity used for cache keys and dedupe (never a credential).
    #[must_use]
    pub fn canonical(&self) -> String {
        match self.parsed.scheme {
            Scheme::HuggingFace => {
                let revision = self
                    .parsed
                    .revision
                    .as_ref()
                    .map(|revision| format!("@{}", percent_encode(revision)))
                    .unwrap_or_default();
                let path = self
                    .parsed
                    .path
                    .as_ref()
                    .map(|path| format!("/{path}"))
                    .unwrap_or_default();
                format!("hf://datasets/{}{revision}{path}", self.parsed.location)
            }
            Scheme::S3 => {
                // Version and listing pins select an exact cache entry below
                // this stable object identity; they must not move the entry or
                // its latest pointer into a different namespace when an
                // emitted pinned reference is resolved again.
                format!(
                    "s3://{}/{}",
                    self.parsed.location,
                    self.parsed.path.as_deref().unwrap_or_default()
                )
            }
            Scheme::Https | Scheme::Http => {
                // Userinfo is always a credential. Strip signing-envelope
                // parameters only with presigning evidence; unsigned parameters
                // remain part of the object's identity and offline cache key.
                let Ok(mut url) = url::Url::parse(&self.raw) else {
                    return redact_url(&self.raw);
                };
                let presigned = url
                    .query_pairs()
                    .any(|(name, _)| is_decoded_sensitive_query_parameter_name(&name));
                let retained = url
                    .query_pairs()
                    .filter(|(name, _)| !presigned || !is_signing_parameter(name))
                    .map(|(name, value)| (name.into_owned(), value.into_owned()))
                    .collect::<Vec<_>>();
                url.set_query(None);
                if !retained.is_empty() {
                    url.query_pairs_mut().extend_pairs(retained);
                }
                url.set_fragment(None);
                let _ = url.set_password(None);
                let _ = url.set_username("");
                let canonical = url.to_string();
                match self.parsed.content_sha256.as_ref() {
                    Some(digest) => format!("{canonical}#sha256={digest}"),
                    None => canonical,
                }
            }
        }
    }
    /// Location for a sibling sidecar with a compatible data-object identity.
    /// Signing parameters and fragments are removed; userinfo is preserved for
    /// same-origin authentication. Any other query prevents sidecar lookup.
    #[cfg(feature = "remote-datasets")]
    pub(crate) fn sidecar_location(&self) -> Option<String> {
        let Ok(mut url) = url::Url::parse(&self.raw) else {
            return None;
        };
        if url
            .query_pairs()
            .any(|(name, _)| !is_signing_parameter(&name))
        {
            return None;
        }
        url.set_query(None);
        url.set_fragment(None);
        Some(url.to_string())
    }
}

impl fmt::Display for RemoteRef {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.display())
    }
}

impl fmt::Debug for ParsedRef {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ParsedRef")
            .field("scheme", &self.scheme)
            .field("location", &redact_url(&self.location))
            .field("path", &self.path)
            .field("revision", &self.revision)
            .field("list_pin", &self.list_pin)
            .field("content_sha256", &self.content_sha256)
            .field("is_container", &self.is_container)
            .finish()
    }
}

impl fmt::Debug for RemoteRef {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RemoteRef")
            .field("raw", &self.display())
            .field("parsed", &self.parsed)
            .finish()
    }
}

fn parse_hugging_face(value: &str, rest: &str) -> Result<ParsedRef, RefParseError> {
    let display = redact_url(value);
    let rest = rest.strip_prefix("datasets/").unwrap_or(rest);
    if rest.starts_with("models/") || rest.starts_with("spaces/") {
        return Err(RefParseError {
            display,
            what: format!(
                "'{}': only Hugging Face dataset repos are supported \
                 (hf://datasets/<org>/<repo> or hf://<org>/<repo>)",
                redact_url(value)
            ),
        });
    }
    if rest.contains('?') || rest.contains('#') {
        return Err(RefParseError {
            display,
            what: format!(
                "'{}': a Hugging Face reference cannot carry a query string or fragment",
                redact_url(value.split_once('#').map_or(value, |(head, _)| head))
            ),
        });
    }
    let segments: Vec<&str> = rest.split('/').filter(|part| !part.is_empty()).collect();
    if segments.len() < 2 {
        return Err(RefParseError {
            display,
            what: format!(
                "'{}': a Hugging Face reference must name <org>/<repo>",
                redact_url(value)
            ),
        });
    }
    let org = segments[0];
    let (repo, revision) = match segments[1].split_once('@') {
        Some((repo, revision)) => (repo, Some(revision)),
        None => (segments[1], None),
    };
    if repo.is_empty() || revision.is_some_and(str::is_empty) {
        return Err(RefParseError {
            display,
            what: format!("'{}': empty repo name or revision", redact_url(value)),
        });
    }
    let path = segments[2..].join("/");
    Ok(ParsedRef {
        scheme: Scheme::HuggingFace,
        location: format!("{org}/{repo}"),
        path: (!path.is_empty()).then_some(path),
        revision: revision.map(percent_decode),
        list_pin: None,
        content_sha256: None,
        is_container: segments.len() == 2,
    })
}

fn parse_s3(value: &str, rest: &str) -> Result<ParsedRef, RefParseError> {
    let (rest, list_pin) = rest
        .split_once('#')
        .map_or((rest, None), |(head, pin)| (head, Some(pin)));
    let list_pin = list_pin
        .map(|pin| {
            if pin.is_empty() {
                return Err(RefParseError {
                    display: redact_url(value),
                    what: "an S3 ETag/listing pin cannot be empty".to_owned(),
                });
            }
            let decoded = percent_decode(pin);
            let valid_list = decoded.strip_prefix("list:").is_some_and(|digest| {
                digest.len() == 32
                    && digest
                        .bytes()
                        .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
            });
            let valid_etag = decoded
                .strip_prefix("etag:")
                .is_some_and(|etag| !etag.is_empty());
            if !valid_list && !valid_etag {
                return Err(RefParseError {
                    display: redact_url(value),
                    what: "an S3 listing pin must be list:<32 lowercase hex> or etag:<nonempty>"
                        .to_owned(),
                });
            }
            Ok(decoded)
        })
        .transpose()?;
    let (head, query) = match rest.split_once('?') {
        Some((head, query)) => (head, Some(query)),
        None => (rest, None),
    };
    let (bucket, key) = match head.split_once('/') {
        Some((bucket, key)) => (bucket, key),
        None => (head, ""),
    };
    if bucket.is_empty() {
        return Err(RefParseError {
            display: redact_url(value),
            what: format!(
                "'{}': an S3 reference must name a bucket",
                redact_url(value)
            ),
        });
    }
    if !is_valid_bucket(bucket) {
        return Err(RefParseError {
            display: redact_url(value),
            what: format!(
                "'{}': not a valid S3 bucket name (3-63 lowercase letters, digits, '.' or '-')",
                redact_url(value)
            ),
        });
    }
    let mut version = None;
    if let Some(query) = query.filter(|query| !query.is_empty()) {
        let mut unknown = Vec::new();
        for pair in query.split('&') {
            let name = pair.split('=').next().unwrap_or_default();
            match name {
                "versionId" => {
                    let value = pair.split_once('=').map(|(_, value)| value).unwrap_or("");
                    version = (!value.is_empty()).then(|| percent_decode(value));
                }
                other => unknown.push(other.to_owned()),
            }
        }
        if !unknown.is_empty() {
            unknown.sort();
            unknown.dedup();
            return Err(RefParseError {
                display: redact_url(value),
                what: format!(
                    "'{}': unsupported S3 query parameter(s) {}; only versionId is allowed",
                    redact_url(value),
                    unknown.join(", ")
                ),
            });
        }
    }
    if version.is_some() && list_pin.is_some() {
        return Err(RefParseError {
            display: redact_url(value),
            what: "an S3 reference cannot carry both versionId and an ETag/listing fragment"
                .to_owned(),
        });
    }
    Ok(ParsedRef {
        scheme: Scheme::S3,
        location: bucket.to_owned(),
        path: (!key.is_empty()).then(|| key.to_owned()),
        revision: version,
        list_pin,
        content_sha256: None,
        is_container: key.is_empty() || key.ends_with('/'),
    })
}

fn parse_http(value: &str, scheme: Scheme) -> Result<ParsedRef, RefParseError> {
    let display = redact_url(value);
    let Ok(url) = url::Url::parse(value) else {
        return Err(RefParseError {
            display: display.clone(),
            what: format!("'{display}': URL is not valid"),
        });
    };
    // WHATWG parsing collapses `https:///traces/x` to the host `traces`, while
    // the oracle's `urlparse` sees an empty netloc and refuses the value. Read
    // the raw authority so both sides refuse a URL that names no host.
    let authority = value
        .split_once("://")
        .map(|(_, rest)| rest)
        .unwrap_or_default()
        .split(['/', '?', '#'])
        .next()
        .unwrap_or_default();
    if authority.is_empty() || url.host_str().is_none_or(str::is_empty) {
        return Err(RefParseError {
            display: display.clone(),
            what: format!("'{display}': URL has no host"),
        });
    }
    let (location, fragment) = value
        .split_once('#')
        .map_or((value, None), |(location, fragment)| {
            (location, Some(fragment))
        });
    let content_sha256 = match fragment {
        None => None,
        Some(fragment) => {
            let valid = fragment.strip_prefix("sha256=").is_some_and(|digest| {
                digest.len() == 64 && digest.bytes().all(|byte| byte.is_ascii_hexdigit())
            });
            if !valid {
                return Err(RefParseError {
                    display: redact_url(location),
                    what: "an HTTP(S) reference fragment must be #sha256=<64 hex>".to_owned(),
                });
            }
            fragment
                .strip_prefix("sha256=")
                .map(|digest| digest.to_ascii_lowercase())
        }
    };
    Ok(ParsedRef {
        scheme,
        location: location.to_owned(),
        path: None,
        revision: None,
        list_pin: None,
        content_sha256,
        is_container: false,
    })
}

/// S3 bucket naming rules: 3-63 characters, lowercase letters, digits, `.` and
/// `-`, starting and ending with an alphanumeric, and never a `..` sequence.
fn is_valid_bucket(bucket: &str) -> bool {
    let bytes = bucket.as_bytes();
    if !(3..=63).contains(&bytes.len()) || bucket.contains("..") {
        return false;
    }
    let alphanumeric = |byte: u8| byte.is_ascii_lowercase() || byte.is_ascii_digit();
    alphanumeric(bytes[0])
        && alphanumeric(bytes[bytes.len() - 1])
        && bytes
            .iter()
            .all(|byte| alphanumeric(*byte) || matches!(byte, b'.' | b'-'))
}

/// Presigned-URL parameters that change on every signing without naming a
/// different object. Credential-bearing names are matched separately by
/// [`is_decoded_sensitive_query_parameter_name`].
const SIGNING_ENVELOPE_NAMES: [&str; 16] = [
    "expires",
    "se",
    "st",
    "sp",
    "sv",
    "sr",
    "spr",
    "sig",
    "skoid",
    "sktid",
    "skt",
    "ske",
    "sks",
    "skv",
    "x-amz-signature",
    "x-goog-signature",
];

/// Whether a query parameter is part of a signing envelope rather than part of
/// the object's identity.
pub(crate) fn is_signing_parameter(name: &str) -> bool {
    if is_decoded_sensitive_query_parameter_name(name) {
        return true;
    }
    let lowered = name.to_ascii_lowercase();
    SIGNING_ENVELOPE_NAMES.contains(&lowered.as_str())
        || lowered.starts_with("x-amz-")
        || lowered.starts_with("x-goog-")
}

/// Percent-encode everything outside the unreserved set, so a `/` inside an HF
/// revision cannot merge with the path.
pub(crate) fn percent_encode(value: &str) -> String {
    let mut encoded = String::with_capacity(value.len());
    for byte in value.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => {
                encoded.push(char::from(byte));
            }
            other => encoded.push_str(&format!("%{other:02X}")),
        }
    }
    encoded
}

/// Decode `%XX` escapes; invalid escapes are kept verbatim.
fn percent_decode(value: &str) -> String {
    let bytes = value.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%'
            && index + 2 < bytes.len()
            && let (Some(high), Some(low)) =
                (hex_value(bytes[index + 1]), hex_value(bytes[index + 2]))
        {
            decoded.push(high << 4 | low);
            index += 3;
            continue;
        }
        decoded.push(bytes[index]);
        index += 1;
    }
    String::from_utf8_lossy(&decoded).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hf_reference_decomposes_into_repo_revision_and_path() {
        let parsed = RemoteRef::parse("hf://datasets/org/repo@abc123/data/chat.jsonl.gz").unwrap();
        assert_eq!(parsed.scheme(), Scheme::HuggingFace);
        assert_eq!(parsed.parsed().location, "org/repo");
        assert_eq!(parsed.parsed().revision.as_deref(), Some("abc123"));
        assert_eq!(parsed.parsed().path.as_deref(), Some("data/chat.jsonl.gz"));
        assert!(!parsed.parsed().is_container);
    }

    #[test]
    fn hf_reference_without_the_datasets_prefix_is_a_container_at_the_repo_root() {
        let parsed = RemoteRef::parse("hf://org/repo").unwrap();
        assert_eq!(parsed.parsed().location, "org/repo");
        assert!(parsed.parsed().path.is_none());
        assert!(parsed.parsed().is_container);
    }

    #[test]
    fn hf_revision_is_percent_decoded_and_re_encoded_in_the_canonical_form() {
        let parsed = RemoteRef::parse("hf://org/repo@refs%2Fpr%2F1/data.jsonl").unwrap();
        assert_eq!(parsed.parsed().revision.as_deref(), Some("refs/pr/1"));
        assert_eq!(
            parsed.canonical(),
            "hf://datasets/org/repo@refs%2Fpr%2F1/data.jsonl"
        );
    }

    #[test]
    fn hf_model_repos_are_refused_with_the_dataset_only_remedy() {
        let error = RemoteRef::parse("hf://models/org/repo").unwrap_err();
        assert!(
            error
                .what
                .contains("only Hugging Face dataset repos are supported")
        );
    }

    #[test]
    fn hf_reference_without_a_repo_is_refused() {
        let error = RemoteRef::parse("hf://org").unwrap_err();
        assert!(error.what.contains("must name <org>/<repo>"));
    }

    #[test]
    fn hf_reference_with_a_query_is_refused() {
        let error = RemoteRef::parse("hf://org/repo?revision=main").unwrap_err();
        assert!(
            error
                .what
                .contains("cannot carry a query string or fragment")
        );
    }

    #[test]
    fn s3_reference_decomposes_into_bucket_key_and_version() {
        let parsed = RemoteRef::parse("s3://my-traces/chat/2026-08/?versionId=v1").unwrap();
        assert_eq!(parsed.scheme(), Scheme::S3);
        assert_eq!(parsed.parsed().location, "my-traces");
        assert_eq!(parsed.parsed().path.as_deref(), Some("chat/2026-08/"));
        assert_eq!(parsed.parsed().revision.as_deref(), Some("v1"));
        assert!(parsed.parsed().is_container);
    }

    #[test]
    fn s3_object_version_and_listing_pins_share_stable_cache_identity() {
        let version = RemoteRef::parse("s3://my-traces/chat.jsonl?versionId=release%2F1").unwrap();
        assert_eq!(version.parsed().revision.as_deref(), Some("release/1"));
        assert_eq!(version.parsed().list_pin, None);
        assert_eq!(version.canonical(), "s3://my-traces/chat.jsonl");
        assert_eq!(
            RemoteRef::parse(version.raw()).unwrap().parsed(),
            version.parsed()
        );

        for pin in [
            "etag%3A%22object%22",
            "list%3A0123456789abcdef0123456789abcdef",
        ] {
            let parsed = RemoteRef::parse(&format!("s3://my-traces/chat/#{pin}")).unwrap();
            assert_eq!(parsed.parsed().revision, None);
            assert_eq!(
                parsed.parsed().list_pin.as_deref(),
                Some(match pin {
                    "etag%3A%22object%22" => "etag:\"object\"",
                    _ => "list:0123456789abcdef0123456789abcdef",
                })
            );
            assert_eq!(parsed.canonical(), "s3://my-traces/chat/");
            assert_eq!(
                RemoteRef::parse(parsed.raw()).unwrap().parsed(),
                parsed.parsed()
            );
        }
    }

    #[test]
    fn s3_refuses_empty_or_competing_pin_forms() {
        for value in [
            "s3://my-traces/chat#",
            "s3://my-traces/chat?versionId=v1#etag%3Aobject",
            "s3://my-traces/chat#list%3Aabc",
            "s3://my-traces/chat#etag%3A",
        ] {
            RemoteRef::parse(value).unwrap_err();
        }
    }

    #[test]
    fn s3_bucket_root_is_a_container() {
        let parsed = RemoteRef::parse("s3://my-traces").unwrap();
        assert!(parsed.parsed().path.is_none());
        assert!(parsed.parsed().is_container);
    }

    #[test]
    fn s3_unknown_query_parameters_are_refused() {
        let error = RemoteRef::parse("s3://bucket/key?versionId=v1&foo=bar").unwrap_err();
        assert!(
            error.what.contains("only versionId is allowed"),
            "{}",
            error.what
        );
    }

    #[test]
    fn s3_invalid_bucket_names_are_refused() {
        for bucket in ["AB", "Bucket", "bad..name", "a"] {
            let error = RemoteRef::parse(&format!("s3://{bucket}/key")).unwrap_err();
            assert!(
                error.what.contains("not a valid S3 bucket name"),
                "{bucket}: {}",
                error.what
            );
        }
    }

    #[test]
    fn https_reference_keeps_the_whole_url_as_its_location() {
        let parsed = RemoteRef::parse("https://example.com/traces/chat.jsonl.gz").unwrap();
        assert_eq!(parsed.scheme(), Scheme::Https);
        assert_eq!(
            parsed.parsed().location,
            "https://example.com/traces/chat.jsonl.gz"
        );
        assert!(!parsed.parsed().is_container);
    }

    #[test]
    fn http_reference_is_a_distinct_scheme() {
        assert_eq!(
            RemoteRef::parse("http://127.0.0.1:8099/t.jsonl")
                .unwrap()
                .scheme(),
            Scheme::Http
        );
    }

    #[test]
    fn url_without_a_host_is_refused() {
        let error = RemoteRef::parse("https:///traces/chat.jsonl").unwrap_err();
        assert!(error.what.contains("URL has no host"), "{}", error.what);
    }

    #[test]
    fn unsupported_scheme_lists_every_supported_scheme() {
        let error = RemoteRef::parse("gs://bucket/key").unwrap_err();
        assert!(
            error
                .what
                .contains("Unsupported dataset reference scheme 'gs://'")
        );
        assert!(error.what.contains("hf://, s3://, https://, http://"));
    }

    #[test]
    fn a_local_path_is_not_a_remote_reference() {
        assert!(!is_remote_ref("/tmp/traces/chat.jsonl"));
        assert!(!is_remote_ref("C:/traces/chat.jsonl"));
        assert!(RemoteRef::parse("/tmp/traces/chat.jsonl").is_err());
    }

    #[test]
    fn http_content_pin_is_validated_and_keys_its_own_cache_entry() {
        let digest = "A".repeat(64);
        let reference = RemoteRef::parse(&format!(
            "https://example.com/trace.jsonl?version=1#sha256={digest}"
        ))
        .unwrap();
        assert_eq!(
            reference.parsed().location,
            "https://example.com/trace.jsonl?version=1"
        );
        assert_eq!(
            reference.canonical(),
            format!(
                "https://example.com/trace.jsonl?version=1#sha256={}",
                digest.to_ascii_lowercase()
            )
        );
        assert_eq!(
            reference.parsed().content_sha256.as_deref(),
            Some(digest.to_ascii_lowercase().as_str())
        );
        let other = RemoteRef::parse(&format!(
            "https://example.com/trace.jsonl?version=1#sha256={}",
            "b".repeat(64)
        ))
        .unwrap();
        assert_ne!(reference.canonical(), other.canonical());
    }

    #[test]
    fn http_rejects_unknown_or_malformed_content_pin_fragments() {
        for fragment in ["other", "sha256=abc", "sha256=not-a-digest"] {
            let error = RemoteRef::parse(&format!("https://example.com/trace.jsonl#{fragment}"))
                .unwrap_err();
            assert!(error.what.contains("#sha256=<64 hex>"), "{error}");
        }
        let error = RemoteRef::parse("https://example.com/trace.jsonl#private=fragment-secret")
            .unwrap_err();
        assert!(!error.display.contains("fragment-secret"));
    }

    #[test]
    fn display_redacts_a_presigned_signature_but_canonical_drops_it() {
        let reference =
            RemoteRef::parse("https://bucket.s3.amazonaws.com/chat.jsonl?X-Amz-Signature=secret")
                .unwrap();
        assert!(!reference.display().contains("secret"));
        assert!(!reference.canonical().contains("secret"));
    }

    #[test]
    fn canonical_drops_userinfo_credentials() {
        let reference = RemoteRef::parse("https://user:pass@example.com/t.jsonl").unwrap();
        assert!(!reference.canonical().contains("pass"));
    }

    #[cfg(all(test, feature = "remote-datasets"))]
    #[test]
    fn sidecar_location_strips_signing_envelope_but_preserves_userinfo() {
        let signed = RemoteRef::parse(
            "https://user:pass@bucket.test/data.jsonl?X-Amz-Signature=canary&X-Amz-Expires=60",
        )
        .unwrap();
        assert_eq!(
            signed.sidecar_location().as_deref(),
            Some("https://user:pass@bucket.test/data.jsonl")
        );
        for reference in [
            "https://bucket.test/data.jsonl?versionId=v1",
            "https://bucket.test/data.jsonl?X-Amz-Signature=canary&versionId=v1",
        ] {
            let reference = RemoteRef::parse(reference).unwrap();
            assert_eq!(reference.sidecar_location(), None);
        }
    }

    #[test]
    fn unsigned_envelope_parameters_remain_distinct_cache_identities() {
        let first = RemoteRef::parse("https://example.com/t.jsonl?expires=one&sv=a").unwrap();
        let second = RemoteRef::parse("https://example.com/t.jsonl?expires=two&sv=b").unwrap();
        assert!(first.canonical().contains("expires=one"));
        assert!(first.canonical().contains("sv=a"));
        assert!(second.canonical().contains("expires=two"));
        assert!(second.canonical().contains("sv=b"));
        assert_ne!(first.canonical(), second.canonical());
    }

    #[test]
    fn double_encoded_signature_names_do_not_enable_presigned_filtering() {
        let first = RemoteRef::parse(
            "https://example.com/t.jsonl?X-Amz%252DSignature=not-signed&expires=one",
        )
        .unwrap();
        let second = RemoteRef::parse(
            "https://example.com/t.jsonl?X-Amz%252DSignature=not-signed&expires=two",
        )
        .unwrap();
        assert!(first.canonical().contains("expires=one"));
        assert!(second.canonical().contains("expires=two"));
        assert_ne!(first.canonical(), second.canonical());
    }

    #[test]
    fn debug_redacts_userinfo_and_presigned_queries_on_both_reference_layers() {
        let reference = RemoteRef::parse(
            "https://fake-user:fake-password@example.com/t.jsonl?X-Amz-Signature=fake-signature",
        )
        .unwrap();
        for debug in [
            format!("{reference:?}"),
            format!("{:?}", reference.parsed()),
        ] {
            assert!(!debug.contains("fake-user"), "{debug}");
            assert!(!debug.contains("fake-password"), "{debug}");
            assert!(!debug.contains("fake-signature"), "{debug}");
            assert!(debug.contains("<redacted>"), "{debug}");
        }
    }
}
