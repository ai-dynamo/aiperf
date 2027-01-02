// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The per-request header plan: every header with its exact wire spelling.
//!
//! The oracle builds request headers in two steps, modelled here as two types:
//!
//! 1. [`HeaderDict`] — `BaseTransport.build_headers` composes a Python `dict`
//!    keyed by the *exact* name: assigning an existing spelling keeps its
//!    position, a new spelling (even a case variant) appends, and the derived
//!    session headers first strip every case variant
//!    (`_remove_headers_case_insensitive`).
//! 2. [`WireHeaders`] — aiohttp folds that dict into a case-insensitive
//!    multidict (`ClientSession._prepare_headers`): each header keeps the
//!    position of its *first* case-insensitive occurrence and takes the
//!    spelling and value of its *last*. Probed on the oracle's aiohttp wire:
//!    `{"Accept": "x", "X-A": "1", "accept": "y"}` sends `accept: y` then
//!    `X-A: 1`.
//!
//! The spelling is part of each entry, so it belongs to one request and is
//! never shared with, or inferred from, any other request.

use crate::model::exchange::headers::HeaderList;
use crate::model::exchange::measure::ErrorDetails;
use bytes::Bytes;
use http::{HeaderMap, HeaderName, HeaderValue};
use std::fmt;

/// A header name together with the exact spelling written on the wire.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WireName {
    name: HeaderName,
    spelling: Bytes,
}

impl WireName {
    /// The name exactly as authored (a `-H` name, a per-turn header, the
    /// configured session header).
    pub fn parse(spelling: &str) -> Result<Self, ErrorDetails> {
        let name = HeaderName::from_bytes(spelling.as_bytes()).map_err(|error| {
            ErrorDetails::other(format!("invalid request header name {spelling:?}: {error}"))
                .caused_by("http::header::InvalidHeaderName", &error)
        })?;
        Ok(Self {
            name,
            spelling: Bytes::copy_from_slice(spelling.as_bytes()),
        })
    }

    /// A name AIPerf writes itself, in the oracle's spelling. `name` is
    /// `spelling` lowercased (checked by the `known` table test).
    pub const fn known(name: HeaderName, spelling: &'static str) -> Self {
        Self {
            name,
            spelling: Bytes::from_static(spelling.as_bytes()),
        }
    }

    /// The case-insensitive identity.
    pub fn name(&self) -> &HeaderName {
        &self.name
    }

    /// The exact bytes written on HTTP/1.1.
    pub fn spelling(&self) -> &Bytes {
        &self.spelling
    }

    /// Whether the spelling differs from `http`'s lowercase form, so the
    /// HTTP/1 encoder needs it spelled out.
    pub(crate) fn is_cased(&self) -> bool {
        self.spelling.as_ref() != self.name.as_str().as_bytes()
    }
}

impl From<HeaderName> for WireName {
    /// A name spelled as `http` stores it: lowercase.
    fn from(name: HeaderName) -> Self {
        let spelling = Bytes::copy_from_slice(name.as_str().as_bytes());
        Self { name, spelling }
    }
}

/// The names AIPerf composes itself, in the oracle's spellings.
pub mod known {
    use super::WireName;
    use http::{HeaderName, header};

    pub const HOST: WireName = WireName::known(header::HOST, "Host");
    pub const USER_AGENT: WireName = WireName::known(header::USER_AGENT, "User-Agent");
    pub const ACCEPT: WireName = WireName::known(header::ACCEPT, "Accept");
    pub const ACCEPT_ENCODING: WireName =
        WireName::known(header::ACCEPT_ENCODING, "Accept-Encoding");
    pub const CONTENT_TYPE: WireName = WireName::known(header::CONTENT_TYPE, "Content-Type");
    pub const CONTENT_LENGTH: WireName = WireName::known(header::CONTENT_LENGTH, "Content-Length");
    pub const AUTHORIZATION: WireName = WireName::known(header::AUTHORIZATION, "Authorization");
    pub const X_REQUEST_ID: WireName =
        WireName::known(HeaderName::from_static("x-request-id"), "X-Request-ID");
    pub const X_CORRELATION_ID: WireName = WireName::known(
        HeaderName::from_static("x-correlation-id"),
        "X-Correlation-ID",
    );
    pub const X_SESSION_ID: WireName =
        WireName::known(HeaderName::from_static("x-session-id"), "X-Session-ID");
    pub const X_SESSION_AFFINITY: WireName = WireName::known(
        HeaderName::from_static("x-session-affinity"),
        "X-Session-Affinity",
    );
    pub const X_SMG_ROUTING_KEY: WireName = WireName::known(
        HeaderName::from_static("x-smg-routing-key"),
        "X-SMG-Routing-Key",
    );
    pub const X_DYNAMO_SESSION_ID: WireName = WireName::known(
        HeaderName::from_static("x-dynamo-session-id"),
        "X-Dynamo-Session-ID",
    );
    pub const X_DYNAMO_PARENT_SESSION_ID: WireName = WireName::known(
        HeaderName::from_static("x-dynamo-parent-session-id"),
        "X-Dynamo-Parent-Session-ID",
    );
    pub const X_AMZN_SAGEMAKER_ACCEPT: WireName = WireName::known(
        HeaderName::from_static("x-amzn-sagemaker-accept"),
        "X-Amzn-SageMaker-Accept",
    );
    pub const X_AMZN_SAGEMAKER_INFERENCE_COMPONENT: WireName = WireName::known(
        HeaderName::from_static("x-amzn-sagemaker-inference-component"),
        "X-Amzn-SageMaker-Inference-Component",
    );
    pub const X_AMZN_SAGEMAKER_TARGET_VARIANT: WireName = WireName::known(
        HeaderName::from_static("x-amzn-sagemaker-target-variant"),
        "X-Amzn-SageMaker-Target-Variant",
    );
    pub const X_AMZN_SAGEMAKER_TARGET_MODEL: WireName = WireName::known(
        HeaderName::from_static("x-amzn-sagemaker-target-model"),
        "X-Amzn-SageMaker-Target-Model",
    );
    pub const X_AMZN_SAGEMAKER_INFERENCE_ID: WireName = WireName::known(
        HeaderName::from_static("x-amzn-sagemaker-inference-id"),
        "X-Amzn-SageMaker-Inference-Id",
    );
    // botocore's `SigV4Auth` spellings (the oracle's SigV4 signer).
    pub const X_AMZ_DATE: WireName =
        WireName::known(HeaderName::from_static("x-amz-date"), "X-Amz-Date");
    pub const X_AMZ_SECURITY_TOKEN: WireName = WireName::known(
        HeaderName::from_static("x-amz-security-token"),
        "X-Amz-Security-Token",
    );

    /// Every entry above, for the spelling-table test and signer lookups.
    /// (A function: `Bytes` is interior-mutable, so a `const` slice of
    /// these cannot be borrowed for `'static`.)
    pub fn all() -> [WireName; 21] {
        [
            HOST,
            USER_AGENT,
            ACCEPT,
            ACCEPT_ENCODING,
            CONTENT_TYPE,
            CONTENT_LENGTH,
            AUTHORIZATION,
            X_REQUEST_ID,
            X_CORRELATION_ID,
            X_SESSION_ID,
            X_SESSION_AFFINITY,
            X_SMG_ROUTING_KEY,
            X_DYNAMO_SESSION_ID,
            X_DYNAMO_PARENT_SESSION_ID,
            X_AMZN_SAGEMAKER_ACCEPT,
            X_AMZN_SAGEMAKER_INFERENCE_COMPONENT,
            X_AMZN_SAGEMAKER_TARGET_VARIANT,
            X_AMZN_SAGEMAKER_TARGET_MODEL,
            X_AMZN_SAGEMAKER_INFERENCE_ID,
            X_AMZ_DATE,
            X_AMZ_SECURITY_TOKEN,
        ]
    }

    /// The oracle spelling of `name` when AIPerf composes it itself.
    pub fn spelling_of(name: &HeaderName) -> Option<WireName> {
        all().into_iter().find(|known| known.name() == name)
    }
}

/// Parse a header value, naming the header in the error.
pub fn header_value(value: &str, name: &str) -> Result<HeaderValue, ErrorDetails> {
    HeaderValue::try_from(value).map_err(|error| {
        ErrorDetails::other(format!("invalid request header value for {name}: {error}"))
            .caused_by("http::header::InvalidHeaderValue", &error)
    })
}

/// Composition stage: a Python `dict` keyed by the exact header spelling.
#[derive(Clone, Default)]
pub struct HeaderDict(Vec<(WireName, HeaderValue)>);

impl fmt::Debug for HeaderDict {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_list()
            .entries(self.0.iter().map(|(name, _)| name.spelling()))
            .finish()
    }
}

impl HeaderDict {
    /// An empty dict.
    pub const fn new() -> Self {
        Self(Vec::new())
    }

    /// An empty dict with room for `capacity` entries.
    pub fn with_capacity(capacity: usize) -> Self {
        Self(Vec::with_capacity(capacity))
    }

    /// Authored headers, validated once, in authored order.
    pub fn from_header_list(headers: &HeaderList) -> Result<Self, ErrorDetails> {
        let mut dict = Self::with_capacity(headers.len());
        for (name, value) in headers {
            dict.set(WireName::parse(name)?, header_value(value, name)?);
        }
        Ok(dict)
    }

    /// `dict[name] = value`: an entry with exactly this spelling keeps its
    /// position; anything else, including a case variant, appends.
    pub fn set(&mut self, name: WireName, value: HeaderValue) {
        match self
            .0
            .iter_mut()
            .find(|(existing, _)| existing.spelling == name.spelling)
        {
            Some((_, slot)) => *slot = value,
            None => self.0.push((name, value)),
        }
    }

    /// `dict.update(other)`.
    pub fn update(&mut self, other: &HeaderDict) {
        for (name, value) in &other.0 {
            self.set(name.clone(), value.clone());
        }
    }

    /// The oracle's `_remove_headers_case_insensitive`: drop every spelling
    /// of `name`, keeping the order of the rest.
    pub fn remove_ignore_case(&mut self, name: &HeaderName) {
        self.0.retain(|(existing, _)| existing.name != *name);
    }

    /// Entries in dict order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (&WireName, &HeaderValue)> {
        self.0.iter().map(|(name, value)| (name, value))
    }

    /// Number of entries.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether the dict is empty.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// aiohttp's fold into the request's case-insensitive header set: first
    /// position, last spelling and value.
    ///
    /// Folds in place: the dict's own buffer becomes the wire set, so one
    /// request never allocates a second header vector. Entries are only
    /// reordered within the buffer; the `WireName`/`HeaderValue` handles are
    /// cheap refcounted clones.
    pub fn collapse(mut self) -> WireHeaders {
        let mut written = 0;
        for read in 0..self.0.len() {
            let (name, value) = self.0[read].clone();
            match self.0[..written]
                .iter()
                .position(|(existing, _)| existing.name == name.name)
            {
                // An earlier spelling keeps its position and takes this later
                // spelling and value.
                Some(position) => self.0[position] = (name, value),
                None => {
                    self.0[written] = (name, value);
                    written += 1;
                }
            }
        }
        self.0.truncate(written);
        WireHeaders(self.0)
    }
}

/// The final header set of one request, in wire order: one entry per
/// case-insensitive name, each with its spelling.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct WireHeaders(Vec<(WireName, HeaderValue)>);

impl fmt::Debug for WireHeaders {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_list()
            .entries(self.0.iter().map(|(name, _)| name.spelling()))
            .finish()
    }
}

impl WireHeaders {
    /// An empty header set.
    pub const fn new() -> Self {
        Self(Vec::new())
    }

    /// Authored headers as a final set: dict composition then aiohttp's fold.
    pub fn from_header_list(headers: &HeaderList) -> Result<Self, ErrorDetails> {
        Ok(HeaderDict::from_header_list(headers)?.collapse())
    }

    /// Case-insensitive update, as aiohttp applies one more header to a
    /// folded set: an existing name takes the new spelling and value in
    /// place; a new name appends. Returns the replaced value.
    pub fn insert(&mut self, name: WireName, value: HeaderValue) -> Option<HeaderValue> {
        match self
            .0
            .iter_mut()
            .find(|(existing, _)| existing.name == name.name)
        {
            Some(slot) => Some(std::mem::replace(slot, (name, value)).1),
            None => {
                self.0.push((name, value));
                None
            }
        }
    }

    /// Append `name` only when no spelling of it is present (aiohttp's
    /// automatic `DEFAULT_HEADERS`).
    pub fn insert_if_absent(&mut self, name: WireName, value: HeaderValue) {
        if !self.contains(&name.name) {
            self.0.push((name, value));
        }
    }

    /// The value of `name`, case-insensitively.
    pub fn get(&self, name: &HeaderName) -> Option<&HeaderValue> {
        self.0
            .iter()
            .find(|(existing, _)| existing.name == *name)
            .map(|(_, value)| value)
    }

    /// Whether any spelling of `name` is present.
    pub fn contains(&self, name: &HeaderName) -> bool {
        self.get(name).is_some()
    }

    /// Remove `name`, keeping the order of the rest.
    pub fn remove(&mut self, name: &HeaderName) -> Option<HeaderValue> {
        let index = self
            .0
            .iter()
            .position(|(existing, _)| existing.name == *name)?;
        Some(self.0.remove(index).1)
    }

    /// Remove every header.
    pub fn clear(&mut self) {
        self.0.clear();
    }

    /// Number of headers.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether there are no headers.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// `(name, value)` pairs in wire order.
    pub fn iter(&self) -> impl Iterator<Item = (&HeaderName, &HeaderValue)> {
        self.0.iter().map(|(name, value)| (&name.name, value))
    }

    /// `(name, value)` pairs in wire order with mutable values.
    pub fn iter_mut(&mut self) -> impl Iterator<Item = (&HeaderName, &mut HeaderValue)> {
        self.0.iter_mut().map(|(name, value)| (&name.name, value))
    }

    /// Entries with their spellings, in wire order.
    pub fn entries(&self) -> impl Iterator<Item = (&WireName, &HeaderValue)> {
        self.0.iter().map(|(name, value)| (name, value))
    }

    /// The set as an `http` map in wire order (names are unique, so every
    /// insertion appends).
    pub fn to_header_map(&self) -> HeaderMap {
        let mut map = HeaderMap::with_capacity(self.0.len());
        for (name, value) in &self.0 {
            map.append(name.name.clone(), value.clone());
        }
        map
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wire(headers: &WireHeaders) -> Vec<String> {
        headers
            .entries()
            .map(|(name, value)| {
                format!(
                    "{}: {}",
                    String::from_utf8_lossy(name.spelling()),
                    value.to_str().unwrap()
                )
            })
            .collect()
    }

    fn dict(entries: &[(&str, &str)]) -> HeaderDict {
        let mut dict = HeaderDict::new();
        for (name, value) in entries {
            dict.set(
                WireName::parse(name).unwrap(),
                HeaderValue::from_str(value).unwrap(),
            );
        }
        dict
    }

    #[test]
    fn header_dict_debug_lists_names_without_values() {
        let headers = dict(&[("X-Tenant", "fake-canary")]);
        let debug = format!("{headers:?}");
        assert!(debug.contains("X-Tenant"), "{debug}");
        assert!(!debug.contains("fake-canary"), "{debug}");
    }

    #[test]
    fn wire_headers_debug_lists_names_without_authorization_values() {
        let headers = WireHeaders::from_header_list(&HeaderList::from([
            ("Authorization", "Bearer fake-canary"),
            ("X-Tenant", "fake-tenant-secret"),
        ]))
        .unwrap();
        let debug = format!("{headers:?}");
        assert!(debug.contains("Authorization"), "{debug}");
        assert!(debug.contains("X-Tenant"), "{debug}");
        assert!(!debug.contains("fake-canary"), "{debug}");
        assert!(!debug.contains("fake-tenant-secret"), "{debug}");
    }

    #[test]
    fn known_spellings_lowercase_to_their_names() {
        for known in known::all() {
            assert!(
                known
                    .spelling()
                    .eq_ignore_ascii_case(known.name().as_str().as_bytes()),
                "{known:?}"
            );
        }
    }

    /// The three raw-wire probes of the oracle's aiohttp (3.14.3 under the
    /// pinned venv): a case-insensitive repeat stays at the first position
    /// and takes the spelling and value of the last occurrence.
    #[test]
    fn collapse_matches_the_aiohttp_wire_probe() {
        assert_eq!(
            wire(
                &dict(&[
                    ("User-Agent", "ua"),
                    ("accept", "custom"),
                    ("X-A", "1"),
                    ("Accept", "text/event-stream"),
                    ("Content-Type", "application/json"),
                ])
                .collapse()
            ),
            [
                "User-Agent: ua",
                "Accept: text/event-stream",
                "X-A: 1",
                "Content-Type: application/json"
            ]
        );
        assert_eq!(
            wire(&dict(&[("Accept", "x"), ("X-A", "1"), ("accept", "y")]).collapse()),
            ["accept: y", "X-A: 1"]
        );
        assert_eq!(
            wire(
                &dict(&[
                    ("content-type", "a"),
                    ("X-B", "b"),
                    ("CONTENT-TYPE", "c"),
                    ("Content-Type", "d"),
                ])
                .collapse()
            ),
            ["Content-Type: d", "X-B: b"]
        );
    }

    /// Dict composition happens on exact spellings *before* the fold, so a
    /// later exact assignment does not reclaim the fold: `Accept`, then
    /// `accept`, then `Accept` again leaves `accept` last in dict order.
    #[test]
    fn exact_dict_assignment_precedes_the_case_insensitive_fold() {
        let mut composed = dict(&[("Accept", "x"), ("accept", "y")]);
        composed.set(known::ACCEPT, HeaderValue::from_static("text/event-stream"));
        assert_eq!(wire(&composed.collapse()), ["accept: y"]);
    }

    #[test]
    fn remove_ignore_case_drops_every_variant_and_keeps_order() {
        let mut composed = dict(&[("x-session-id", "a"), ("X-B", "b"), ("X-SESSION-ID", "c")]);
        composed.remove_ignore_case(known::X_SESSION_ID.name());
        composed.set(known::X_SESSION_ID, HeaderValue::from_static("s"));
        assert_eq!(wire(&composed.collapse()), ["X-B: b", "X-Session-ID: s"]);
    }

    #[test]
    fn wire_insert_and_remove_keep_positions() {
        let mut headers = dict(&[("X-B", "1"), ("X-A", "2"), ("X-C", "3")]).collapse();
        headers.insert(
            WireName::parse("x-b").unwrap(),
            HeaderValue::from_static("4"),
        );
        headers.insert_if_absent(known::ACCEPT, HeaderValue::from_static("*/*"));
        headers.insert_if_absent(
            WireName::parse("ACCEPT").unwrap(),
            HeaderValue::from_static("ignored"),
        );
        headers.remove(&HeaderName::from_static("x-a"));
        assert_eq!(wire(&headers), ["x-b: 4", "X-C: 3", "Accept: */*"]);
        let map = headers.to_header_map();
        assert_eq!(
            map.keys().map(HeaderName::as_str).collect::<Vec<_>>(),
            ["x-b", "x-c", "accept"]
        );
    }

    #[test]
    fn invalid_authored_names_fail_closed() {
        let headers = HeaderList::from([("bad name", "v")]);
        let error = WireHeaders::from_header_list(&headers).unwrap_err();
        assert!(
            error.message.contains("invalid request header name"),
            "{error:?}"
        );
    }
}
