// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Network literal normalization shared by the getaddrinfo boundaries, and a
//! shared exact-loopback URL host predicate used by the cleartext-HTTP
//! admission gates that route through it.

/// Strip the RFC 3986 IP-literal brackets a URL host keeps for IPv6
/// (`[::1]`): getaddrinfo rejects the bracketed literal, while the oracle's
/// URL layer strips brackets for resolution (yarl's `URL.host` returns the
/// unbracketed literal and re-adds brackets only for authority rendering), so
/// both engines resolve `::1`. The strip fires only when the host is exactly
/// one bracket pair around a string that parses as an [`std::net::Ipv6Addr`]
/// — nested pairs (`[[::1]]`), unpaired or empty brackets, scoped literals
/// (`[fe80::1%eth0]`, which `Ipv6Addr` rejects), and bracketed names pass
/// through unchanged and keep their own refusal at getaddrinfo, so the
/// normalization is idempotent across the cache and lookup seams.
///
/// Canonical home of the exact rule applied at every `lookup_host` boundary
/// (the resolver seam in `aiperf-transport-sdk` and the audited
/// call sites).
#[must_use]
pub fn strip_ip_literal_brackets(host: &str) -> &str {
    match host
        .strip_prefix('[')
        .and_then(|inner| inner.strip_suffix(']'))
    {
        Some(inner) if inner.parse::<std::net::Ipv6Addr>().is_ok() => inner,
        _ => host,
    }
}

/// Whether a parsed URL host is exactly loopback: an IPv4 address in
/// `127.0.0.0/8`, the IPv6 address `::1`, or the domain `localhost` (ASCII
/// case-insensitive, since non-special schemes keep the authored spelling).
///
/// This is a shared rule behind the "cleartext HTTP only for loopback" gates
/// that route through it; `eval-hub` and `oci` keep their own local predicates,
/// and W&B deliberately keeps its distinct IP-only rule. Unspecified addresses
/// (`0.0.0.0`, `::`) and IPv4-mapped IPv6 forms are deliberately not loopback
/// here.
#[must_use]
pub fn is_loopback_host(host: url::Host<&str>) -> bool {
    match host {
        url::Host::Ipv4(address) => address.is_loopback(),
        url::Host::Ipv6(address) => address.is_loopback(),
        url::Host::Domain(domain) => domain.eq_ignore_ascii_case("localhost"),
    }
}

/// [`is_loopback_host`] over a URL; a URL without a host is not loopback.
#[must_use]
pub fn is_loopback_url(url: &url::Url) -> bool {
    url.host().is_some_and(is_loopback_host)
}

/// SigV4's cleartext local-test exception. In addition to exact loopback, AWS
/// clients accept IPv4-mapped IPv6 loopback. Keep that compatibility scoped to
/// signed requests; proxy and generic cleartext policy retain the stricter
/// [`is_loopback_url`] classifier.
#[must_use]
pub fn is_sigv4_cleartext_loopback_url(url: &url::Url) -> bool {
    url.host().is_some_and(|host| match host {
        url::Host::Ipv6(address) => {
            address.is_loopback()
                || address
                    .to_ipv4_mapped()
                    .is_some_and(|mapped| mapped.is_loopback())
        }
        other => is_loopback_host(other),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loopback_url_is_exact_and_case_insensitive_for_localhost() {
        for loopback in [
            "http://127.0.0.1/",
            "http://127.9.9.9:80/",
            "http://[::1]/",
            "http://localhost/",
            "http://LOCALHOST:8080/",
            "grpc://LocalHost/",
        ] {
            assert!(
                is_loopback_url(&url::Url::parse(loopback).unwrap()),
                "{loopback}"
            );
        }
        for other in [
            "http://0.0.0.0/",
            "http://[::]/",
            "http://[::ffff:127.0.0.1]/",
            "http://localhost.example/",
            "http://example.com/",
            "mailto:a@b",
        ] {
            assert!(
                !is_loopback_url(&url::Url::parse(other).unwrap()),
                "{other}"
            );
        }
    }

    #[test]
    fn sigv4_loopback_exception_accepts_only_mapped_loopback() {
        let mapped = url::Url::parse("http://[::ffff:127.0.0.1]:8080/").unwrap();
        assert!(is_sigv4_cleartext_loopback_url(&mapped));
        assert!(!is_loopback_url(&mapped));
        let remote = url::Url::parse("http://[::ffff:10.0.0.1]:8080/").unwrap();
        assert!(!is_sigv4_cleartext_loopback_url(&remote));
    }

    #[test]
    fn strips_only_one_exact_ipv6_bracket_pair() {
        // The well-formed literal strips.
        assert_eq!(strip_ip_literal_brackets("[::1]"), "::1");
        assert_eq!(strip_ip_literal_brackets("[2001:db8::1]"), "2001:db8::1");
        // Bare hosts and bare literals pass through.
        assert_eq!(strip_ip_literal_brackets("example.com"), "example.com");
        assert_eq!(strip_ip_literal_brackets("::1"), "::1");
        assert_eq!(strip_ip_literal_brackets("127.0.0.1"), "127.0.0.1");
        // Malformed and non-literal bracketed forms pass through unchanged so
        // getaddrinfo keeps its own refusal (fail-closed).
        for host in [
            "[::1",           // unpaired
            "::1]",           // unpaired
            "[]",             // empty
            "[[::1]]",        // nested
            "[example.com]",  // bracketed name
            "[127.0.0.1]",    // bracketed IPv4 (not an RFC 3986 IP-literal case)
            "[fe80::1%eth0]", // scoped literal: Ipv6Addr rejects the zone
        ] {
            assert_eq!(strip_ip_literal_brackets(host), host, "{host}");
        }
    }
}
