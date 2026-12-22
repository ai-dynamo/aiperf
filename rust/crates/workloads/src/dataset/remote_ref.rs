// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Remote dataset references: `hf://`, `s3://`, and `http(s)://`.
//!
//! A file dataset's `path` may name a remote object instead of a local file.
//! The reference is parsed and normalized here, then resolved into a local
//! cache entry before any loader reads it, so a remote dataset replays exactly
//! like the same file on disk.
//!
//! This module owns the scheme-agnostic contract:
//!
//! * [`RemoteRef`] — the authored reference plus the exact version a resolution
//!   pinned. It is redacted for display and serialization, and its
//!   [`canonical`](RemoteRef::canonical) form is the credential-free identity
//!   used for cache keys and dedupe.
//! * [`parse_remote_ref`] — the scheme grammars, mirroring the oracle's
//!   `remote_ref.py` grammar.
//! * [`cache`] / [`index`] — the version-keyed cache layout and index.
//! * [`offline`] — cache-only embedding validation for that index.
//!
//! Online resolution for every scheme belongs to `crate::dataset::remote`.
//! Refusing an unknown scheme is deliberate: a reference that cannot be
//! resolved must never be silently read as a local path.

pub mod cache;
pub mod index;
pub mod offline;

use std::fmt;
use std::path::Path;

use aiperf_core::model::exchange::redact::{is_sensitive_query_parameter_name, redact_url};
use percent_encoding::{AsciiSet, NON_ALPHANUMERIC, percent_decode_str, utf8_percent_encode};

use crate::dataset::error::{DatasetError, Result};

/// Every scheme a dataset reference may use, in the order the oracle lists them.
pub const SUPPORTED_SCHEMES: [&str; 4] = ["hf", "s3", "https", "http"];

/// Query-parameter prefixes that vary on every presigned-URL signing without
/// naming a different object.
const SIGNING_ENVELOPE_PREFIXES: [&str; 2] = ["x-amz-", "x-goog-"];

/// Presigned-URL envelope parameters that are not credential-bearing by name.
const SIGNING_ENVELOPE_NAMES: [&str; 14] = [
    "expires", "se", "st", "sp", "sv", "sr", "spr", "sig", "skoid", "sktid", "skt", "ske", "sks",
    "skv",
];

/// Percent-encoding set matching Python's `quote(value, safe="")`: everything
/// except the RFC 3986 unreserved characters is escaped.
const QUOTE_UNRESERVED: AsciiSet = NON_ALPHANUMERIC
    .remove(b'_')
    .remove(b'.')
    .remove(b'-')
    .remove(b'~');

/// The scheme of a remote dataset reference.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum RemoteScheme {
    /// Hugging Face dataset repository.
    Hf,
    /// Amazon S3 (or an S3-compatible store).
    S3,
    /// Plain HTTP.
    Http,
    /// HTTPS.
    Https,
}

impl RemoteScheme {
    /// The lowercase spelling used in references, cache paths, and diagnostics.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Hf => "hf",
            Self::S3 => "s3",
            Self::Http => "http",
            Self::Https => "https",
        }
    }

    /// Parse a scheme name case-insensitively.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.to_ascii_lowercase().as_str() {
            "hf" => Some(Self::Hf),
            "s3" => Some(Self::S3),
            "http" => Some(Self::Http),
            "https" => Some(Self::Https),
            _ => None,
        }
    }

    /// Whether the scheme names a single HTTP(S) object.
    pub fn is_http(self) -> bool {
        matches!(self, Self::Http | Self::Https)
    }
}

impl fmt::Display for RemoteScheme {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Scheme-specific decomposition of a remote reference.
#[derive(Clone, Eq, PartialEq)]
pub struct ParsedRemoteRef {
    scheme: RemoteScheme,
    location: String,
    path: Option<String>,
    revision: Option<String>,
    list_pin: Option<String>,
    is_container: bool,
}

impl ParsedRemoteRef {
    /// Lowercase scheme.
    pub fn scheme(&self) -> RemoteScheme {
        self.scheme
    }

    /// HF repo id, S3 bucket, or the full URL for http(s).
    pub fn location(&self) -> &str {
        &self.location
    }

    /// Path inside the repo or bucket; `None` for a repo/bucket root or an
    /// http(s) URL.
    pub fn path(&self) -> Option<&str> {
        self.path.as_deref()
    }

    /// HF revision (percent-decoded) or S3 `versionId`.
    pub fn revision(&self) -> Option<&str> {
        self.revision.as_deref()
    }

    /// S3 ETag or prefix-listing pin, distinct from a real `versionId`.
    pub fn list_pin(&self) -> Option<&str> {
        self.list_pin.as_deref()
    }

    /// Whether the syntax alone says this names a repo or prefix rather than
    /// one object.
    pub fn is_container(&self) -> bool {
        self.is_container
    }
}

/// Whether `value` has the shape `<scheme>://...`.
pub fn is_remote_ref(value: &str) -> bool {
    split_scheme(value).is_some()
}

/// Whether a path-typed option holds a remote reference.
///
/// `--input-file` is path-typed, so a remote reference arrives as a [`Path`]
/// whose whole string is the reference.
pub fn is_remote_ref_path(path: &Path) -> bool {
    path.to_str().is_some_and(is_remote_ref)
}

/// Parse a remote reference, failing with an actionable message.
///
/// Every message interpolates the redacted form of `value`, never the raw one:
/// a presigned URL carries its credential in the query string.
pub fn parse_remote_ref(value: &str) -> Result<ParsedRemoteRef> {
    let Some((scheme_raw, rest)) = split_scheme(value) else {
        return Err(invalid(value, "is not a remote reference"));
    };
    let Some(scheme) = RemoteScheme::parse(scheme_raw) else {
        let supported = SUPPORTED_SCHEMES
            .iter()
            .map(|scheme| format!("{scheme}://"))
            .collect::<Vec<_>>()
            .join(", ");
        return Err(invalid(
            value,
            &format!(
                "uses unsupported scheme '{}://'; supported schemes: {supported}",
                scheme_raw.to_ascii_lowercase()
            ),
        ));
    };
    match scheme {
        RemoteScheme::Hf => parse_hf(value, rest),
        RemoteScheme::S3 => parse_s3(value, rest),
        RemoteScheme::Http | RemoteScheme::Https => parse_http(value, scheme),
    }
}

/// Split `<scheme>://<rest>` under the oracle's scheme grammar
/// (`^([a-zA-Z][a-zA-Z0-9+.-]*)://`).
fn split_scheme(value: &str) -> Option<(&str, &str)> {
    let (prefix, rest) = value.split_once("://")?;
    let mut characters = prefix.chars();
    let first = characters.next()?;
    if !first.is_ascii_alphabetic() {
        return None;
    }
    if !characters
        .all(|character| character.is_ascii_alphanumeric() || matches!(character, '+' | '.' | '-'))
    {
        return None;
    }
    Some((prefix, rest))
}

fn parse_hf(value: &str, rest: &str) -> Result<ParsedRemoteRef> {
    let rest = rest.strip_prefix("datasets/").unwrap_or(rest);
    if rest.starts_with("models/") || rest.starts_with("spaces/") {
        return Err(invalid(
            value,
            "only Hugging Face dataset repos are supported \
             (hf://datasets/<org>/<repo> or hf://<org>/<repo>)",
        ));
    }
    if rest.contains('?') || rest.contains('#') {
        return Err(invalid(
            &without_fragment(value),
            "a Hugging Face reference cannot carry a query string or fragment",
        ));
    }
    let segments: Vec<&str> = rest
        .split('/')
        .filter(|segment| !segment.is_empty())
        .collect();
    if segments.len() < 2 {
        return Err(invalid(
            value,
            "a Hugging Face reference must name <org>/<repo>",
        ));
    }
    let org = segments[0];
    let (repo, revision) = match segments[1].split_once('@') {
        Some((repo, revision)) => {
            if repo.is_empty() || revision.is_empty() {
                return Err(invalid(value, "has an empty repo name or revision"));
            }
            (repo, Some(revision))
        }
        None => (segments[1], None),
    };
    let path = if segments.len() > 2 {
        Some(segments[2..].join("/"))
    } else {
        None
    };
    Ok(ParsedRemoteRef {
        scheme: RemoteScheme::Hf,
        location: format!("{org}/{repo}"),
        is_container: path.is_none(),
        path,
        revision: revision.map(|revision| {
            percent_decode_str(revision)
                .decode_utf8_lossy()
                .into_owned()
        }),
        list_pin: None,
    })
}

fn parse_s3(value: &str, rest: &str) -> Result<ParsedRemoteRef> {
    let (rest, list_pin) = rest
        .split_once('#')
        .map_or((rest, None), |(head, pin)| (head, Some(pin)));
    let list_pin = list_pin
        .map(|pin| {
            if pin.is_empty() {
                return Err(invalid(value, "an S3 ETag/listing pin cannot be empty"));
            }
            Ok(percent_decode_str(pin).decode_utf8_lossy().into_owned())
        })
        .transpose()?;
    // The query ends the reference, so split it off before looking for the key.
    let (head, query) = match rest.split_once('?') {
        Some((head, query)) => (head, Some(query)),
        None => (rest, None),
    };
    let (bucket, key) = match head.split_once('/') {
        Some((bucket, key)) => (bucket, key),
        None => (head, ""),
    };
    if bucket.is_empty() {
        return Err(invalid(value, "an S3 reference must name a bucket"));
    }
    if !is_valid_bucket_name(bucket) {
        return Err(invalid(
            value,
            "not a valid S3 bucket name (3-63 lowercase letters, digits, '.' or '-')",
        ));
    }
    let revision = match query {
        None => None,
        Some(query) => s3_version_id(value, query)?,
    };
    if revision.is_some() && list_pin.is_some() {
        return Err(invalid(
            value,
            "an S3 reference cannot carry both versionId and an ETag/listing fragment",
        ));
    }
    Ok(ParsedRemoteRef {
        scheme: RemoteScheme::S3,
        location: bucket.to_owned(),
        path: if key.is_empty() {
            None
        } else {
            Some(key.to_owned())
        },
        revision,
        list_pin,
        is_container: key.is_empty() || key.ends_with('/'),
    })
}

/// The `versionId` an S3 query names, refusing every other parameter.
fn s3_version_id(value: &str, query: &str) -> Result<Option<String>> {
    let mut version = None;
    let mut unknown = Vec::new();
    for pair in query.split('&').filter(|pair| !pair.is_empty()) {
        let (name, parameter) = match pair.split_once('=') {
            Some((name, parameter)) => (name, parameter),
            None => (pair, ""),
        };
        let name = percent_decode_str(name).decode_utf8_lossy().into_owned();
        if name != "versionId" {
            unknown.push(name);
            continue;
        }
        let parameter = percent_decode_str(parameter)
            .decode_utf8_lossy()
            .into_owned();
        if !parameter.is_empty() {
            version = Some(parameter);
        }
    }
    if !unknown.is_empty() {
        unknown.sort();
        unknown.dedup();
        return Err(invalid(
            value,
            &format!(
                "uses unsupported S3 query parameter(s) {}; only versionId is allowed",
                unknown.join(", ")
            ),
        ));
    }
    Ok(version)
}

fn parse_http(value: &str, scheme: RemoteScheme) -> Result<ParsedRemoteRef> {
    if http_parts(value).is_none_or(|parts| parts.netloc.is_empty()) {
        return Err(invalid(value, "URL has no host"));
    }
    Ok(ParsedRemoteRef {
        scheme,
        location: value.to_owned(),
        path: None,
        revision: None,
        list_pin: None,
        is_container: false,
    })
}

/// The oracle's bucket-name rule: 3-63 characters of `[a-z0-9.-]`, starting and
/// ending alphanumeric, with no `..`.
fn is_valid_bucket_name(bucket: &str) -> bool {
    let bytes = bucket.as_bytes();
    if !(3..=63).contains(&bytes.len()) || bucket.contains("..") {
        return false;
    }
    let alphanumeric = |byte: u8| byte.is_ascii_lowercase() || byte.is_ascii_digit();
    alphanumeric(bytes[0])
        && alphanumeric(bytes[bytes.len() - 1])
        && bytes
            .iter()
            .all(|byte| alphanumeric(*byte) || *byte == b'.' || *byte == b'-')
}

/// `value` with any fragment dropped and credentials redacted.
fn without_fragment(value: &str) -> String {
    let head = value.split('#').next().unwrap_or(value);
    redact_url(head)
}

/// Reject a reference with an actionable, redacted message.
fn invalid(value: &str, reason: &str) -> DatasetError {
    DatasetError::Validation(format!(
        "invalid remote dataset reference '{}': {reason}",
        redact_url(value)
    ))
}

/// A dataset location on Hugging Face, S3, or an HTTP(S) server.
///
/// The raw reference is held in full in memory — it may carry a presigned
/// signature — and is redacted by [`Display`](fmt::Display) and [`Debug`].
#[derive(Clone, Eq, PartialEq)]
pub struct RemoteRef {
    raw: String,
    parsed: ParsedRemoteRef,
    resolved_version: Option<String>,
}

impl RemoteRef {
    /// Parse and validate a reference.
    pub fn new(raw: impl Into<String>) -> Result<Self> {
        let raw = raw.into();
        let parsed = parse_remote_ref(&raw)?;
        Ok(Self {
            raw,
            parsed,
            resolved_version: None,
        })
    }

    /// The reference as authored, credentials included.
    ///
    /// Only the resolver may use this: it is what a request is issued against.
    pub fn raw(&self) -> &str {
        &self.raw
    }

    /// The scheme-specific decomposition.
    pub fn parsed(&self) -> &ParsedRemoteRef {
        &self.parsed
    }

    /// The scheme.
    pub fn scheme(&self) -> RemoteScheme {
        self.parsed.scheme
    }

    /// The exact version a resolution pinned, if one has.
    pub fn resolved_version(&self) -> Option<&str> {
        self.resolved_version.as_deref()
    }

    /// The reference with credentials redacted; safe for logs and artifacts.
    pub fn display(&self) -> String {
        redact_url(&self.raw)
    }

    /// Normalized identity used for dedupe and cache keys, with no credentials.
    ///
    /// A reference read back from a run config is redacted, so keeping the
    /// credential in the identity would give the same dataset two cache keys.
    pub fn canonical(&self) -> String {
        match self.parsed.scheme {
            RemoteScheme::Hf => {
                let revision = self
                    .parsed
                    .revision
                    .as_deref()
                    .map(|revision| format!("@{}", quote(revision)))
                    .unwrap_or_default();
                let path = self
                    .parsed
                    .path
                    .as_deref()
                    .map(|path| format!("/{path}"))
                    .unwrap_or_default();
                format!("hf://datasets/{}{revision}{path}", self.parsed.location)
            }
            RemoteScheme::S3 => {
                format!(
                    "s3://{}/{}",
                    self.parsed.location,
                    self.parsed.path.as_deref().unwrap_or("")
                )
            }
            RemoteScheme::Http | RemoteScheme::Https => self.canonical_http(),
        }
    }

    /// The HTTP(S) canonical form: no fragment, no userinfo, and — for a
    /// presigned URL — no signing parameters.
    fn canonical_http(&self) -> String {
        let Some(parts) = http_parts(&self.raw) else {
            // `new` validated the reference, so this is unreachable in
            // practice; returning the redacted form keeps the function total
            // without inventing a URL.
            return self.display();
        };
        let query = if is_presigned(&self.raw) {
            parts
                .query
                .split('&')
                .filter(|pair| !pair.is_empty() && !is_signing_parameter(pair))
                .collect::<Vec<_>>()
                .join("&")
        } else {
            parts.query.to_owned()
        };
        let authority = parts
            .netloc
            .rsplit_once('@')
            .map_or(parts.netloc, |(_userinfo, authority)| authority);
        let mut canonical = format!("{}://{authority}{}", parts.scheme, parts.path);
        if !query.is_empty() {
            canonical.push('?');
            canonical.push_str(&query);
        }
        canonical
    }

    /// A copy pinned to `version`.
    pub fn with_version(&self, version: impl Into<String>) -> Self {
        Self {
            raw: self.raw.clone(),
            parsed: self.parsed.clone(),
            resolved_version: Some(version.into()),
        }
    }
}

impl fmt::Debug for ParsedRemoteRef {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ParsedRemoteRef")
            .field("scheme", &self.scheme)
            .field("location", &redact_url(&self.location))
            .field("path", &self.path)
            .field("revision", &self.revision)
            .field("list_pin", &self.list_pin)
            .field("is_container", &self.is_container)
            .finish()
    }
}

impl fmt::Display for RemoteRef {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.display())
    }
}

impl fmt::Debug for RemoteRef {
    /// Redacted: the derived `Debug` would print the raw reference, and a
    /// presigned signature must never reach a log or a traceback.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RemoteRef")
            .field("ref", &self.display())
            .field("resolved_version", &self.resolved_version)
            .finish()
    }
}

/// Percent-encode `value` the way Python's `quote(value, safe="")` does.
fn quote(value: &str) -> String {
    utf8_percent_encode(value, &QUOTE_UNRESERVED).to_string()
}

/// Whether the URL carries a credential in its query string.
pub fn is_presigned(value: &str) -> bool {
    let Some(parts) = http_parts(value) else {
        return false;
    };
    parts
        .query
        .split('&')
        .filter(|pair| !pair.is_empty())
        .any(|pair| is_sensitive_query_parameter_name(pair.split('=').next().unwrap_or(pair)))
}

/// Whether a raw `name=value` query pair varies per signing without naming a
/// different object.
fn is_signing_parameter(pair: &str) -> bool {
    let name = pair.split('=').next().unwrap_or(pair);
    if is_sensitive_query_parameter_name(name) {
        return true;
    }
    let lowered = percent_decode_str(name).decode_utf8_lossy().to_lowercase();
    SIGNING_ENVELOPE_NAMES.contains(&lowered.as_str())
        || SIGNING_ENVELOPE_PREFIXES
            .iter()
            .any(|prefix| lowered.starts_with(prefix))
}

/// The pieces of a URL, split the way Python's `urlsplit` splits them.
#[derive(Debug)]
struct HttpParts<'a> {
    scheme: String,
    netloc: &'a str,
    path: &'a str,
    query: &'a str,
}

/// Split a URL without normalizing it.
///
/// A URL parser would also lowercase the host and re-encode the path, changing
/// the identity of references that carry no credentials at all.
fn http_parts(value: &str) -> Option<HttpParts<'_>> {
    let (scheme, rest) = split_scheme(value)?;
    let rest = rest.split('#').next().unwrap_or(rest);
    let (authority, remainder) = match rest.find(['/', '?']) {
        Some(index) => (&rest[..index], &rest[index..]),
        None => (rest, ""),
    };
    let (path, query) = match remainder.split_once('?') {
        Some((path, query)) => (path, query),
        None => (remainder, ""),
    };
    Some(HttpParts {
        scheme: scheme.to_ascii_lowercase(),
        netloc: authority,
        path,
        query,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parsed(value: &str) -> ParsedRemoteRef {
        parse_remote_ref(value).expect("reference parses")
    }

    #[test]
    fn schemes_are_recognized_case_insensitively() {
        assert!(is_remote_ref("HF://org/repo"));
        assert!(is_remote_ref("s3://bucket/key"));
        assert!(is_remote_ref("https://example.test/data.jsonl"));
        assert!(!is_remote_ref("./data.jsonl"));
        assert!(!is_remote_ref("data.jsonl"));
        // A scheme must start with a letter and carry `://`.
        assert!(!is_remote_ref("1http://example.test/x"));
        assert!(!is_remote_ref("http:/example.test/x"));
    }

    #[test]
    fn an_unsupported_scheme_names_the_supported_set() {
        let error = parse_remote_ref("ftp://example.test/x").unwrap_err();
        let message = error.to_string();
        assert!(message.contains("unsupported scheme 'ftp://'"), "{message}");
        assert!(
            message.contains("hf://, s3://, https://, http://"),
            "{message}"
        );
    }

    #[test]
    fn a_hugging_face_reference_splits_org_repo_revision_and_path() {
        let reference = parsed("hf://datasets/nvidia/agent-traces@v1/traces/run.jsonl");
        assert_eq!(reference.scheme(), RemoteScheme::Hf);
        assert_eq!(reference.location(), "nvidia/agent-traces");
        assert_eq!(reference.revision(), Some("v1"));
        assert_eq!(reference.path(), Some("traces/run.jsonl"));
        assert!(!reference.is_container());
    }

    #[test]
    fn a_hugging_face_repo_root_is_a_container() {
        let reference = parsed("hf://nvidia/agent-traces");
        assert_eq!(reference.path(), None);
        assert!(reference.is_container());
    }

    #[test]
    fn a_hugging_face_revision_is_percent_decoded() {
        assert_eq!(
            parsed("hf://org/repo@feature%2Fbranch").revision(),
            Some("feature/branch")
        );
    }

    #[test]
    fn hugging_face_refuses_other_repo_types_and_query_strings() {
        assert!(
            parse_remote_ref("hf://models/org/repo")
                .unwrap_err()
                .to_string()
                .contains("only Hugging Face dataset repos")
        );
        assert!(
            parse_remote_ref("hf://org/repo?x=1")
                .unwrap_err()
                .to_string()
                .contains("cannot carry a query string or fragment")
        );
        assert!(
            parse_remote_ref("hf://org")
                .unwrap_err()
                .to_string()
                .contains("must name <org>/<repo>")
        );
        assert!(
            parse_remote_ref("hf://org/repo@")
                .unwrap_err()
                .to_string()
                .contains("empty repo name or revision")
        );
    }

    #[test]
    fn an_s3_reference_splits_bucket_key_and_version() {
        let reference = parsed("s3://my-bucket/traces/run.jsonl?versionId=abc123");
        assert_eq!(reference.scheme(), RemoteScheme::S3);
        assert_eq!(reference.location(), "my-bucket");
        assert_eq!(reference.path(), Some("traces/run.jsonl"));
        assert_eq!(reference.revision(), Some("abc123"));
        assert!(!reference.is_container());
    }

    #[test]
    fn an_s3_prefix_is_a_container() {
        assert!(parsed("s3://my-bucket/traces/").is_container());
        assert!(parsed("s3://my-bucket").is_container());
    }

    #[test]
    fn s3_refuses_unknown_query_parameters_and_bad_buckets() {
        assert!(
            parse_remote_ref("s3://my-bucket/key?foo=1")
                .unwrap_err()
                .to_string()
                .contains("only versionId is allowed")
        );
        assert!(
            parse_remote_ref("s3://Bad_Bucket/key")
                .unwrap_err()
                .to_string()
                .contains("not a valid S3 bucket name")
        );
        assert!(
            parse_remote_ref("s3://my-bucket/key#")
                .unwrap_err()
                .to_string()
                .contains("cannot be empty")
        );
        assert!(
            parse_remote_ref("s3://my-bucket/key?versionId=v1#etag%3Aobject")
                .unwrap_err()
                .to_string()
                .contains("cannot carry both")
        );
    }

    #[test]
    fn an_http_reference_requires_a_host() {
        assert!(
            parse_remote_ref("https:///data.jsonl")
                .unwrap_err()
                .to_string()
                .contains("URL has no host")
        );
        assert_eq!(
            parsed("https://example.test/data.jsonl").scheme(),
            RemoteScheme::Https
        );
    }

    #[test]
    fn canonical_identity_drops_credentials_and_fragments() {
        let reference =
            RemoteRef::new("https://user:pass@example.test/data.jsonl?version=1#frag").unwrap();
        assert_eq!(
            reference.canonical(),
            "https://example.test/data.jsonl?version=1"
        );
    }

    #[test]
    fn canonical_identity_drops_presigned_signing_parameters() {
        let reference = RemoteRef::new(
            "https://bucket.example.test/data.jsonl?X-Amz-Signature=abc\
             &X-Amz-Credential=key&X-Amz-Expires=60&select=row",
        )
        .unwrap();
        assert_eq!(
            reference.canonical(),
            "https://bucket.example.test/data.jsonl?select=row"
        );
    }

    #[test]
    fn canonical_identity_re_encodes_a_hugging_face_revision() {
        let reference = RemoteRef::new("hf://org/repo@feature%2Fbranch/data.jsonl").unwrap();
        assert_eq!(
            reference.canonical(),
            "hf://datasets/org/repo@feature%2Fbranch/data.jsonl"
        );
    }

    #[test]
    fn canonical_identity_keeps_s3_pins_out_of_the_stable_cache_namespace() {
        let reference = RemoteRef::new("s3://my-bucket/key?versionId=a%2Fb").unwrap();
        assert_eq!(reference.canonical(), "s3://my-bucket/key");
        assert_eq!(
            RemoteRef::new(reference.raw()).unwrap().parsed(),
            reference.parsed()
        );
    }

    #[test]
    fn s3_listing_pins_retain_their_authored_identity() {
        for pin in ["etag%3A%22object%22", "list%3A0123%2Fabcd"] {
            let raw = format!("s3://my-bucket/key#{pin}");
            let reference = RemoteRef::new(&raw).unwrap();
            assert_eq!(reference.canonical(), "s3://my-bucket/key");
            assert_eq!(
                reference.parsed().list_pin(),
                Some(match pin {
                    "etag%3A%22object%22" => "etag:\"object\"",
                    _ => "list:0123/abcd",
                })
            );
            assert_eq!(
                RemoteRef::new(reference.raw()).unwrap().parsed(),
                reference.parsed()
            );
        }
    }

    #[test]
    fn display_and_debug_redact_a_presigned_signature() {
        let reference =
            RemoteRef::new("https://bucket.test/data.jsonl?X-Amz-Signature=secret").unwrap();
        let display = reference.display();
        assert!(!display.contains("secret"), "{display}");
        let debug = format!("{reference:?}");
        assert!(!debug.contains("secret"), "{debug}");
        assert!(debug.contains("<redacted>"), "{debug}");
    }

    #[test]
    fn parsed_debug_redacts_userinfo_and_presigned_queries() {
        let reference = parsed(
            "https://fake-user:fake-password@example.test/data.jsonl?X-Amz-Signature=fake-signature",
        );
        let debug = format!("{reference:?}");
        assert!(!debug.contains("fake-user"), "{debug}");
        assert!(!debug.contains("fake-password"), "{debug}");
        assert!(!debug.contains("fake-signature"), "{debug}");
        assert!(debug.contains("<redacted>"), "{debug}");
    }

    #[test]
    fn a_pinned_copy_keeps_the_authored_reference() {
        let reference = RemoteRef::new("https://example.test/data.jsonl").unwrap();
        let pinned = reference.with_version("etag:abc");
        assert_eq!(pinned.raw(), reference.raw());
        assert_eq!(pinned.resolved_version(), Some("etag:abc"));
        assert_eq!(reference.resolved_version(), None);
    }

    #[test]
    fn a_path_typed_option_is_recognized_as_a_reference() {
        assert!(is_remote_ref_path(Path::new(
            "https://example.test/data.jsonl"
        )));
        assert!(!is_remote_ref_path(Path::new("./data.jsonl")));
    }
}
