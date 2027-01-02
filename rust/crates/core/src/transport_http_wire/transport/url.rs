// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! HTTP URL construction and query merging.

use std::borrow::Cow;

use crate::model::exchange::query::QueryParams;
use url::Url;

/// Whether `u` already carries an `http`/`https` scheme, ignoring ASCII case.
///
/// Compares the prefix in place: lowercasing the whole string first would
/// allocate one throwaway `String` per call, and this runs on every request
/// that reaches [`build_url`].
fn has_http_scheme(u: &str) -> bool {
    u.get(..7)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("http://"))
        || u.get(..8)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("https://"))
}

/// Whether `haystack` ends with `/<needle>`.
///
/// Equivalent to `haystack.ends_with(&format!("/{needle}"))` without building
/// the throwaway `String` that runs on every request.
fn ends_with_slash_segment(haystack: &str, needle: &str) -> bool {
    haystack.len() > needle.len()
        && haystack.as_bytes()[haystack.len() - needle.len() - 1] == b'/'
        && haystack.ends_with(needle)
}

/// Join `base_path` and `sub_path`, collapsing tail/head overlap.
pub fn dedup_path_overlap(base_path: &str, sub_path: &str) -> String {
    if sub_path.is_empty() {
        return base_path.to_string();
    }
    if ends_with_slash_segment(base_path, sub_path) {
        return base_path.to_string();
    }
    let sub_path = match sub_path.strip_prefix("v1/") {
        Some(rest) if base_path.ends_with("/v1") => rest,
        _ => sub_path,
    };
    format!("{base_path}/{sub_path}")
}

/// Split a URL into its query-less prefix and its query string.
///
/// A fragment is dropped: it is never sent on the wire, so re-attaching it
/// would put it in the request target. Endpoint code that appends a path to an
/// operator-authored base uses this so the operator's query survives the
/// append instead of being buried in it.
pub fn split_url_query(url: &str) -> (&str, Option<&str>) {
    let without_fragment = url.find('#').map_or(url, |index| &url[..index]);
    match without_fragment.split_once('?') {
        Some((base, query)) => (base, Some(query)),
        None => (without_fragment, None),
    }
}

/// Re-attach `query` to a query-less URL.
pub fn attach_url_query(base: &str, query: Option<&str>) -> String {
    match query {
        Some(query) => format!("{base}?{query}"),
        None => base.to_string(),
    }
}

/// Append `suffix` to a URL's path, keeping the query after the path.
///
/// `suffix` is the endpoint's own path policy (`/metrics`,
/// `/v1/chat/completions`, …) and stays at the call site; this owns only the
/// mechanics of putting it in the path rather than in the query. A path that
/// already ends with `suffix` is left alone, so normalization is idempotent.
/// A fragment is dropped (see [`split_url_query`]).
pub fn append_url_path_suffix(url: &str, suffix: &str) -> String {
    let (base, query) = split_url_query(url);
    attach_url_query(&push_path_suffix(base, suffix), query)
}

/// Replace a trailing `suffix` on a URL's path with `replacement`, keeping the
/// query after the path.
///
/// Used to swap one endpoint path for a compatible alternative
/// (`/metrics` → `/prometheus/metrics`) without touching the operator's query.
pub fn replace_url_path_suffix(url: &str, suffix: &str, replacement: &str) -> String {
    let (base, query) = split_url_query(url);
    let path = base.trim_end_matches('/');
    let path = path.strip_suffix(suffix).unwrap_or(path);
    attach_url_query(&push_path_suffix(path, replacement), query)
}

/// Trim a trailing `/` and append `suffix` unless the path already ends there.
fn push_path_suffix(base: &str, suffix: &str) -> String {
    let mut path = base.trim_end_matches('/').to_string();
    if !suffix.is_empty() && !path.ends_with(suffix) {
        path.push_str(suffix);
    }
    path
}

/// Build a full URL from a base, an endpoint sub-path, and endpoint query params
/// in authored order.
///
/// Returns `Err` (rather than panicking) when `base` is not a parseable URL.
pub fn build_url(
    base: &str,
    sub_path: &str,
    params: &QueryParams,
) -> Result<String, url::ParseError> {
    build_url_parsed(base, sub_path, params).map(Into::into)
}

/// [`build_url`] returning the parsed URL instead of its serialized text.
///
/// The transport dispatches a parsed [`Url`], so serializing here only to parse
/// the identical text again would duplicate the whole construction on every
/// request that builds its URL.
pub fn build_url_parsed(
    base: &str,
    sub_path: &str,
    params: &QueryParams,
) -> Result<Url, url::ParseError> {
    let mut parsed = parse_http_base(base)?;
    join_url_path(&mut parsed, sub_path);

    merge_query_params(&mut parsed, params);
    Ok(parsed)
}

/// Merge endpoint parameters into a parsed URL using dispatch wire semantics.
///
/// Ordered `parse_qsl` pairs keep every base value, including repeats and
/// blanks. Endpoint params remove every base pair with the same key and append
/// in authored order, then the non-empty result is re-encoded with Python's
/// `urlencode(doseq=True)`. The caller retains scheme, path, and fragment
/// policy; this owns only the query.
pub fn merge_query_params(parsed: &mut Url, params: &QueryParams) {
    let mut merged: Vec<(String, String)> = parsed
        .query_pairs()
        .map(|(key, value)| (key.into_owned(), value.into_owned()))
        .collect();
    merged.retain(|(key, _)| !params.contains_key(key));
    merged.extend(
        params
            .into_iter()
            .map(|(key, value)| (key.clone(), value.clone())),
    );
    if !merged.is_empty() {
        // One pre-sized buffer, written in place: the pair list is never
        // materialized as a `Vec<String>` and joined, and no percent-escape
        // allocates a throwaway `String`.
        let mut query = String::with_capacity(
            merged
                .iter()
                .map(|(key, value)| key.len() + value.len() + 2)
                .sum(),
        );
        for (index, (key, value)) in merged.iter().enumerate() {
            if index > 0 {
                query.push('&');
            }
            push_quote_plus(&mut query, key);
            query.push('=');
            push_quote_plus(&mut query, value);
        }
        parsed.set_query(Some(&query));
    }
}

fn parse_http_base(base: &str) -> Result<Url, url::ParseError> {
    let raw: Cow<'_, str> = if has_http_scheme(base) {
        Cow::Borrowed(base)
    } else {
        Cow::Owned(format!("http://{base}"))
    };
    Url::parse(&raw)
}

fn join_url_path(parsed: &mut Url, sub_path: &str) {
    // An endpoint path may carry its own query (`/deploy/x?api-version=1`).
    // `set_path` would percent-encode that `?` into the path, so split it off
    // and append it to the base query, where `merge_query_params` treats it
    // like any other base pair.
    let (sub_path, sub_query) = split_url_query(sub_path);
    // The overlap rule only reads the base path, so borrow it and let the
    // joined result own its bytes.
    let new_path = dedup_path_overlap(
        parsed.path().trim_end_matches('/'),
        sub_path.trim_start_matches('/'),
    );
    parsed.set_path(&new_path);
    if let Some(sub_query) = sub_query.filter(|query| !query.is_empty()) {
        // The endpoint path is the more specific authority, so a key it sets
        // replaces the same key on the base (`api-version` on an Azure base).
        // Keys the endpoint path does not set stay where they were.
        let sub_pairs: Vec<(String, String)> = url::form_urlencoded::parse(sub_query.as_bytes())
            .map(|(key, value)| (key.into_owned(), value.into_owned()))
            .collect();
        let mut query = String::new();
        let kept = parsed
            .query_pairs()
            .filter(|(key, _)| !sub_pairs.iter().any(|(sub_key, _)| sub_key == key))
            .map(|(key, value)| (key.into_owned(), value.into_owned()));
        for (key, value) in kept.chain(sub_pairs.iter().cloned()) {
            if !query.is_empty() {
                query.push('&');
            }
            push_quote_plus(&mut query, &key);
            query.push('=');
            push_quote_plus(&mut query, &value);
        }
        parsed.set_query(Some(&query));
    }
}

/// Uppercase hex digits, the spelling Python's `%XX` escapes use.
const HEX_UPPER: &[u8; 16] = b"0123456789ABCDEF";

/// Append one `%XX` percent-escape for a byte.
fn push_percent_escape(out: &mut String, byte: u8) {
    out.push('%');
    out.push(HEX_UPPER[usize::from(byte >> 4)] as char);
    out.push(HEX_UPPER[usize::from(byte & 0x0f)] as char);
}

/// Python's `urllib.parse.quote_plus` (the `urlencode` default): bytes in
/// `A-Za-z0-9_.-~` stay, space becomes `+`, everything else is `%XX`.
fn push_quote_plus(out: &mut String, value: &str) {
    for &byte in value.as_bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_' | b'.' | b'-' | b'~' => {
                out.push(byte as char)
            }
            b' ' => out.push('+'),
            other => push_percent_escape(out, other),
        }
    }
}

/// Substitute `{model_name}` into an endpoint path template as path data.
///
/// Only the template's own `?` starts a query. `?` and `#` inside the model
/// name are percent-encoded so they stay in the path, as `set_path` used to
/// leave them, while `/` is kept so `org/model` still spans two segments.
pub fn expand_model_name(template: &str, model_name: &str) -> String {
    if !model_name.contains(['?', '#']) {
        return template.replace("{model_name}", model_name);
    }
    let encoded = model_name.replace('?', "%3F").replace('#', "%23");
    template.replace("{model_name}", &encoded)
}

/// Resolve an inference endpoint path with the final HTTP dispatch semantics.
///
/// Expand the model placeholder before joining, preserve the base URL's query
/// and path-overlap rules, then normalize the joined URL's trailing slash as
/// the request transport does. Joining and final normalization are distinct:
/// trimming the endpoint path before joining can change overlap resolution.
/// Benchmark dispatch and native token-generator readiness share this function;
/// oracle-defined readiness probes build their paths separately.
pub fn build_inference_url(
    base: &str,
    endpoint_path: &str,
    model_name: &str,
) -> Result<String, url::ParseError> {
    let path = expand_model_name(endpoint_path, model_name);
    let params = QueryParams::new();
    let joined = build_url(base, &path, &params)?;
    build_url(&joined, "", &params)
}

/// Quote a path segment the way Python's `urllib.parse.quote(safe="")` does:
/// every byte outside `A-Za-z0-9_.-~` percent-encodes as uppercase `%XX`
/// (UTF-8 for non-ASCII text). Used for the SageMaker endpoint name, which
/// the oracle quotes this way.
pub fn quote_path_segment(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for &byte in value.as_bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_' | b'.' | b'-' | b'~' => {
                out.push(byte as char)
            }
            other => push_percent_escape(&mut out, other),
        }
    }
    out
}

/// Drop a trailing `/endpoints/{name}/invocations[-response-stream]` from a
/// pasted base path (the oracle's `_strip_invocations_suffix`):
/// a URL pasted out of the console carries whichever
/// operation the console displayed, which need not be the one the run's
/// streaming mode selects. The stream variant is tested first so the longer
/// match is preferred. `name` is the already-quoted endpoint name.
pub fn strip_invocations_suffix(base_path: &str, name: &str) -> String {
    for operation in ["invocations-response-stream", "invocations"] {
        let suffix = format!("/endpoints/{name}/{operation}");
        if let Some(stripped) = base_path.strip_suffix(&suffix) {
            return stripped.to_owned();
        }
    }
    base_path.to_owned()
}

/// Build the SageMaker invocations URL (the oracle's
/// `SageMakerTransport.get_url`).
///
/// The endpoint type's own path (`/v1/chat/completions` and friends) is never
/// used: SageMaker routes on the request body, and every endpoint type is
/// invoked through `/endpoints/{name}/invocations`. A scheme-less base gets
/// `https://` (the SageMaker transport's default, unlike the plain HTTP
/// transport's `http://`). `custom_path` is the `--endpoint` escape hatch,
/// used verbatim with leading `/` stripped; `None` means unset (an empty
/// string means "append nothing"). Query and fragment are preserved.
pub fn sagemaker_url(
    base: &str,
    endpoint_name: Option<&str>,
    custom_path: Option<&str>,
    streaming: bool,
) -> Result<String, url::ParseError> {
    let raw = if has_http_scheme(base) {
        base.to_owned()
    } else {
        format!("https://{base}")
    };
    let mut parsed = Url::parse(&raw)?;
    let base_path = parsed.path().trim_end_matches('/').to_string();
    let (base_path, sub_path) = match custom_path {
        Some(path) => (base_path, path.trim_start_matches('/').to_owned()),
        None => {
            let name = quote_path_segment(endpoint_name.unwrap_or(""));
            let operation = if streaming {
                "invocations-response-stream"
            } else {
                "invocations"
            };
            let stripped = strip_invocations_suffix(&base_path, &name);
            (stripped, format!("endpoints/{name}/{operation}"))
        }
    };
    // Collapse an overlap so a full pasted invocations URL does not double
    // the route (the inherited `_dedup_path_overlap`).
    parsed.set_path(&dedup_path_overlap(&base_path, &sub_path));
    Ok(parsed.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn no_params() -> QueryParams {
        QueryParams::new()
    }

    #[test]
    fn inference_url_matches_final_dispatch_normalization() {
        for (base, path, expected) in [
            (
                "http://h/proxy/?tenant=blue",
                "/q8-custom",
                "http://h/proxy/q8-custom?tenant=blue",
            ),
            ("http://h", "/q8-custom/", "http://h/q8-custom"),
            (
                "http://h",
                "/models/{model_name}/chat",
                "http://h/models/fixture-model/chat",
            ),
            (
                "http://h/v1/",
                "/v1/chat/completions/",
                "http://h/v1/chat/completions",
            ),
            ("http://h/q8-custom", "/q8-custom", "http://h/q8-custom"),
            (
                "http://h/q8-custom",
                "/q8-custom/",
                "http://h/q8-custom/q8-custom",
            ),
        ] {
            assert_eq!(
                build_inference_url(base, path, "fixture-model").unwrap(),
                expected
            );
        }
    }

    #[test]
    fn adds_scheme_when_missing() {
        assert_eq!(
            build_url("localhost:8000", "v1/chat/completions", &no_params()).unwrap(),
            "http://localhost:8000/v1/chat/completions"
        );
    }

    #[test]
    fn dedups_v1_prefix() {
        assert_eq!(
            dedup_path_overlap("/v1", "v1/chat/completions"),
            "/v1/chat/completions"
        );
    }

    #[test]
    fn dedups_full_suffix_already_present() {
        assert_eq!(
            dedup_path_overlap("/v1/chat/completions", "v1/chat/completions"),
            "/v1/chat/completions"
        );
    }

    #[test]
    fn empty_sub_path_returns_base() {
        assert_eq!(dedup_path_overlap("/foo", ""), "/foo");
    }

    #[test]
    fn split_url_query_drops_the_fragment() {
        assert_eq!(
            split_url_query("http://h/base?a=1#frag"),
            ("http://h/base", Some("a=1"))
        );
        assert_eq!(
            split_url_query("http://h/base#frag"),
            ("http://h/base", None)
        );
        assert_eq!(split_url_query("http://h/base"), ("http://h/base", None));
        assert_eq!(
            split_url_query("http://h/base?"),
            ("http://h/base", Some(""))
        );
    }

    #[test]
    fn append_url_path_suffix_keeps_the_query_after_the_path() {
        // The endpoint path goes in the path, never inside the query.
        assert_eq!(
            append_url_path_suffix("http://h/?api-version=2024-01-01", "/metrics"),
            "http://h/metrics?api-version=2024-01-01"
        );
        assert_eq!(
            append_url_path_suffix("http://h/v1?tenant=blue", "/metrics"),
            "http://h/v1/metrics?tenant=blue"
        );
        // Idempotent: an already-correct path is unchanged.
        assert_eq!(
            append_url_path_suffix("http://h/metrics?tenant=blue", "/metrics"),
            "http://h/metrics?tenant=blue"
        );
        // A fragment is never sent, so it is dropped rather than re-attached.
        assert_eq!(
            append_url_path_suffix("http://h/?api-version=1#frag", "/metrics"),
            "http://h/metrics?api-version=1"
        );
        // An empty suffix only re-attaches the query.
        assert_eq!(
            append_url_path_suffix("http://h/base/?a=1", ""),
            "http://h/base?a=1"
        );
    }

    #[test]
    fn replace_url_path_suffix_swaps_the_path_and_keeps_the_query() {
        assert_eq!(
            replace_url_path_suffix(
                "http://h/metrics?tenant=blue",
                "/metrics",
                "/prometheus/metrics"
            ),
            "http://h/prometheus/metrics?tenant=blue"
        );
        assert_eq!(
            replace_url_path_suffix("http://h/v1/metrics", "/metrics", "/prometheus/metrics"),
            "http://h/v1/prometheus/metrics"
        );
        // A URL that does not carry the suffix keeps its path.
        assert_eq!(
            replace_url_path_suffix("http://h/other?x=1", "/metrics", "/prometheus/metrics"),
            "http://h/other/prometheus/metrics?x=1"
        );
    }

    #[test]
    fn endpoint_params_replace_all_base_values_and_append() {
        let p = QueryParams::from([("a", "9"), ("b", "2 *~")]);
        // `a` is removed from its base position and appended with `b` after
        // the surviving base pairs, then everything is urlencoded.
        assert_eq!(
            build_url("http://h/base?z=1&a=1&a=3", "sub", &p).unwrap(),
            "http://h/base/sub?z=1&a=9&b=2+%2A~"
        );
    }

    /// Endpoint parameters keep their authored order, and an overridden base
    /// key moves behind all surviving base pairs instead of keeping its slot.
    #[test]
    fn new_query_params_append_in_authored_order() {
        assert_eq!(
            build_url(
                "http://h/v1",
                "chat/completions",
                &QueryParams::from([("z", "1"), ("a", "2")])
            )
            .unwrap(),
            "http://h/v1/chat/completions?z=1&a=2"
        );
        assert_eq!(
            build_url(
                "http://h/v1?m=0",
                "",
                &QueryParams::from([("z", "1"), ("m", "5"), ("a", "2")])
            )
            .unwrap(),
            "http://h/v1?z=1&m=5&a=2"
        );
    }

    #[test]
    fn preserves_repeated_and_blank_base_query_pairs() {
        let base = "http://h/v1/chat/completions?tag=first&mode=strict&tag=&tag=last";
        for (params, expected_query) in [
            (no_params(), "tag=first&mode=strict&tag=&tag=last"),
            (
                QueryParams::from([("tag", "replacement")]),
                "mode=strict&tag=replacement",
            ),
            (
                QueryParams::from([("other", "value")]),
                "tag=first&mode=strict&tag=&tag=last&other=value",
            ),
        ] {
            let url = build_url(base, "", &params).unwrap();
            assert_eq!(Url::parse(&url).unwrap().query(), Some(expected_query));
        }
    }

    #[test]
    fn inference_url_retains_dispatch_query_normalization() {
        assert_eq!(
            build_inference_url(
                "http://h/proxy/?prefix=%2Fraw/&tag=first&tag=last",
                "/q8-custom/",
                "fixture-model",
            )
            .unwrap(),
            "http://h/proxy/q8-custom?prefix=%2Fraw%2F&tag=first&tag=last"
        );
    }

    #[test]
    fn keeps_an_endpoint_path_query_in_the_query() {
        assert_eq!(
            build_url(
                "http://h/v1",
                "/deploy/x/chat/completions?api-version=2024-01&mode=a%20b",
                &no_params()
            )
            .unwrap(),
            "http://h/v1/deploy/x/chat/completions?api-version=2024-01&mode=a+b"
        );
        assert_eq!(
            build_url("http://h/v1?tag=base", "chat?mode=x", &no_params()).unwrap(),
            "http://h/v1/chat?tag=base&mode=x"
        );
        assert_eq!(
            build_inference_url("http://h", "/v1/{model_name}?mode=profile", "m").unwrap(),
            "http://h/v1/m?mode=profile"
        );
    }

    #[test]
    fn model_name_query_and_fragment_chars_stay_in_the_path() {
        assert_eq!(
            build_inference_url("http://h", "/v1/models/{model_name}/infer", "org/model#v2")
                .unwrap(),
            "http://h/v1/models/org/model%23v2/infer"
        );
        assert_eq!(
            build_inference_url("http://h", "/v1/models/{model_name}/infer", "m?rev=1").unwrap(),
            "http://h/v1/models/m%3Frev=1/infer"
        );
        // The template's own query still splits off.
        assert_eq!(
            build_inference_url("http://h", "/v1/{model_name}?mode=x", "m?a").unwrap(),
            "http://h/v1/m%3Fa?mode=x"
        );
    }

    #[test]
    fn endpoint_path_query_wins_over_the_same_base_key() {
        assert_eq!(
            build_url(
                "https://x.openai.azure.com/openai?api-version=2023-05-15&tenant=blue",
                "/deployments/d/chat/completions?api-version=2024-02-01",
                &no_params()
            )
            .unwrap(),
            "https://x.openai.azure.com/openai/deployments/d/chat/completions?tenant=blue&api-version=2024-02-01"
        );
    }

    #[test]
    fn re_encodes_a_base_query_without_endpoint_params() {
        assert_eq!(
            build_url("http://h/v1?q=a%20b", "chat/completions", &no_params()).unwrap(),
            "http://h/v1/chat/completions?q=a+b"
        );
        assert_eq!(
            build_url("http://h/v1", "chat/completions", &no_params()).unwrap(),
            "http://h/v1/chat/completions"
        );
    }

    #[test]
    fn quote_path_segment_matches_python_quote_safe_empty() {
        // Python: quote("a/b c% d~e_f-g.h", safe="") == "a%2Fb%20c%25%20d~e_f-g.h"
        assert_eq!(
            quote_path_segment("a/b c% d~e_f-g.h"),
            "a%2Fb%20c%25%20d~e_f-g.h"
        );
        assert_eq!(quote_path_segment("plain"), "plain");
        // Non-ASCII encodes as UTF-8 octets (Python: quote("é") == "%C3%A9").
        assert_eq!(quote_path_segment("é"), "%C3%A9");
    }

    #[test]
    fn sagemaker_url_builds_the_invocations_path() {
        assert_eq!(
            sagemaker_url(
                "https://runtime.sagemaker.us-west-2.amazonaws.com",
                Some("my-endpoint"),
                None,
                false
            )
            .unwrap(),
            "https://runtime.sagemaker.us-west-2.amazonaws.com/endpoints/my-endpoint/invocations"
        );
        assert_eq!(
            sagemaker_url(
                "https://runtime.sagemaker.us-west-2.amazonaws.com",
                Some("my-endpoint"),
                None,
                true
            )
            .unwrap(),
            "https://runtime.sagemaker.us-west-2.amazonaws.com/endpoints/my-endpoint/invocations-response-stream"
        );
        // Scheme-less bases take https:// (the SageMaker transport default).
        assert_eq!(
            sagemaker_url(
                "runtime.sagemaker.us-west-2.amazonaws.com",
                Some("ep"),
                None,
                false
            )
            .unwrap(),
            "https://runtime.sagemaker.us-west-2.amazonaws.com/endpoints/ep/invocations"
        );
    }

    #[test]
    fn sagemaker_url_strips_pasted_invocations_suffixes_cross_variant() {
        // A console-pasted URL carries whichever operation was displayed; the
        // run's streaming mode wins either way.
        assert_eq!(
            sagemaker_url("https://h/endpoints/ep/invocations", Some("ep"), None, true,).unwrap(),
            "https://h/endpoints/ep/invocations-response-stream"
        );
        assert_eq!(
            sagemaker_url(
                "https://h/endpoints/ep/invocations-response-stream",
                Some("ep"),
                None,
                false,
            )
            .unwrap(),
            "https://h/endpoints/ep/invocations"
        );
        // The quoted name is what matches in the pasted path.
        assert_eq!(
            sagemaker_url(
                "https://h/endpoints/a%2Fb/invocations",
                Some("a/b"),
                None,
                false
            )
            .unwrap(),
            "https://h/endpoints/a%2Fb/invocations"
        );
    }

    #[test]
    fn sagemaker_url_quotes_endpoint_names_and_honors_the_custom_path() {
        assert_eq!(
            sagemaker_url("https://h", Some("a/b"), None, false).unwrap(),
            "https://h/endpoints/a%2Fb/invocations"
        );
        assert_eq!(
            sagemaker_url("https://h", Some("a%b"), None, false).unwrap(),
            "https://h/endpoints/a%25b/invocations"
        );
        assert_eq!(
            sagemaker_url("https://h", Some("a b"), None, false).unwrap(),
            "https://h/endpoints/a%20b/invocations"
        );
        // --endpoint is verbatim (leading slash stripped), never the
        // endpoint-type path; an empty string appends nothing.
        assert_eq!(
            sagemaker_url("https://h/base", Some("ep"), Some("/custom/run"), false).unwrap(),
            "https://h/base/custom/run"
        );
        assert_eq!(
            sagemaker_url("https://h/base", Some("ep"), Some(""), false).unwrap(),
            "https://h/base"
        );
    }

    #[test]
    fn sagemaker_url_preserves_query_and_fragment() {
        assert_eq!(
            sagemaker_url("https://h/base?x=1#frag", Some("ep"), None, false).unwrap(),
            "https://h/base/endpoints/ep/invocations?x=1#frag"
        );
    }
}
