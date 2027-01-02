// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! URI → dial-target conversion for the hand-rolled `hyper::Uri` clients.
//!
//! A URI names two different hosts for two different consumers, and mixing
//! them is a real defect rather than a style question:
//!
//! - the **`Host` header** needs the authority form, which keeps an IPv6
//!   literal's brackets (`[::1]:8080`);
//! - **`getaddrinfo` and TLS SNI** need the bare literal (`::1`), because
//!   `getaddrinfo("[::1]")` fails with `EAI_NONAME` and rustls'
//!   `ServerName` rejects the bracketed spelling.
//!
//! `hyper::Uri::host()` reports the bracketed form
//! (`http-1.5.0/src/uri/authority.rs:440` returns `&host_port[0..i + 1]`, so
//! the closing bracket is included), so every consumer that passed it
//! straight into tuple-based TCP resolution could not reach an IPv6 literal
//! endpoint. [`uri_dial_target`] is the one conversion that keeps both forms
//! apart, and the bracket strip itself is the shared
//! [`crate::fsio::net::strip_ip_literal_brackets`] rule the DNS resolver
//! applies at its own lookup seam.

use crate::fsio::net::strip_ip_literal_brackets;

/// The dial target a `hyper::Uri` names, in both spellings a client needs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UriDialTarget {
    /// Host to hand to `getaddrinfo` and to rustls' `ServerName`: an IPv6
    /// literal without its brackets, everything else unchanged.
    pub dial_host: String,
    /// The URI's explicit port, or the caller's scheme default when absent.
    pub port: u16,
    /// `host:port` in authority form, an IPv6 literal's brackets preserved —
    /// the `Host` header value.
    pub authority: String,
}

/// Convert `uri` into its dial target, using `default_port` when the URI does
/// not carry an explicit one (80 for `http`, 443 for `https`).
///
/// Returns `None` when the URI has no host, which each caller reports in its
/// own error vocabulary. Scheme policy stays with the caller: `chat` refuses
/// a foreign scheme before dialing and the one-shot exporter client has its
/// own `https` admission rule, so this conversion never reinterprets a
/// scheme.
#[must_use]
pub fn uri_dial_target(uri: &hyper::Uri, default_port: u16) -> Option<UriDialTarget> {
    let host = uri.host()?;
    let port = uri.port_u16().unwrap_or(default_port);
    Some(UriDialTarget {
        dial_host: strip_ip_literal_brackets(host).to_owned(),
        port,
        authority: format!("{host}:{port}"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target(url: &str, default_port: u16) -> UriDialTarget {
        let uri: hyper::Uri = url.parse().expect("test URL parses");
        uri_dial_target(&uri, default_port).expect("test URL has a host")
    }

    /// The conversion is deterministic and needs no socket: these assertions
    /// run on any host, including one with IPv6 disabled, which is what makes
    /// the IPv6 guard non-vacuous.
    #[test]
    fn ipv6_literals_dial_bare_and_render_bracketed() {
        let explicit = target("http://[::1]:8080/v1/chat/completions", 80);
        assert_eq!(explicit.dial_host, "::1");
        assert_eq!(explicit.port, 8080);
        assert_eq!(explicit.authority, "[::1]:8080");

        let defaulted = target("https://[2001:db8::1]/v1", 443);
        assert_eq!(defaulted.dial_host, "2001:db8::1");
        assert_eq!(defaulted.port, 443);
        assert_eq!(defaulted.authority, "[2001:db8::1]:443");
    }

    #[test]
    fn ipv4_addresses_pass_through_unchanged() {
        let explicit = target("http://127.0.0.1:9000/x", 80);
        assert_eq!(explicit.dial_host, "127.0.0.1");
        assert_eq!(explicit.port, 9000);
        assert_eq!(explicit.authority, "127.0.0.1:9000");

        let defaulted = target("https://127.0.0.1/", 443);
        assert_eq!(defaulted.dial_host, "127.0.0.1");
        assert_eq!(defaulted.port, 443);
        assert_eq!(defaulted.authority, "127.0.0.1:443");
    }

    #[test]
    fn hostnames_pass_through_unchanged() {
        let explicit = target("http://example.com:8080/v1", 80);
        assert_eq!(explicit.dial_host, "example.com");
        assert_eq!(explicit.port, 8080);
        assert_eq!(explicit.authority, "example.com:8080");

        let defaulted = target("https://inference.example.com/v1", 443);
        assert_eq!(defaulted.dial_host, "inference.example.com");
        assert_eq!(defaulted.port, 443);
        assert_eq!(defaulted.authority, "inference.example.com:443");
    }

    /// The two spellings are exactly the ones their consumers accept: the
    /// dial host parses as an address / is a valid TLS server name, and the
    /// bracketed authority is not a valid TLS server name — which is why the
    /// bracket strip must happen before the handshake.
    #[test]
    fn dial_host_is_the_form_getaddrinfo_and_tls_accept() {
        let ipv6 = target("http://[::1]:8080/v1", 80);
        assert_eq!(
            ipv6.dial_host.parse::<std::net::Ipv6Addr>().ok(),
            Some(std::net::Ipv6Addr::LOCALHOST)
        );
        assert!(
            rustls::pki_types::ServerName::try_from(ipv6.dial_host.clone()).is_ok(),
            "bare literal is a valid TLS server name"
        );
        assert!(
            rustls::pki_types::ServerName::try_from("[::1]".to_owned()).is_err(),
            "the bracketed spelling rustls rejects is what the strip removes"
        );
    }

    /// Handing `Uri::host()` straight to tuple-based
    /// resolution is unresolvable on every host, which is the defect this
    /// conversion closes, asserted without a socket and without needing an
    /// IPv6 interface. `Uri::host()` keeps the closing bracket
    /// (`http-1.5.0/src/uri/authority.rs:440` returns `&host_port[0..i + 1]`),
    /// and `getaddrinfo` rejects a bracketed name with `EAI_NONAME`.
    #[test]
    fn the_bracketed_host_is_not_dialable() {
        use std::net::ToSocketAddrs as _;

        let uri: hyper::Uri = "http://[::1]:8080/v1".parse().expect("test URL parses");
        let bracketed = uri.host().expect("test URL has a host");
        assert_eq!(bracketed, "[::1]", "Uri::host() keeps the brackets");
        assert!(
            (bracketed, 8080_u16).to_socket_addrs().is_err(),
            "the bracketed host does not resolve"
        );
        assert_eq!(
            uri_dial_target(&uri, 80)
                .expect("test URL has a host")
                .dial_host,
            "::1",
            "the conversion replaces exactly the unresolvable spelling"
        );
    }

    #[test]
    fn a_uri_without_a_host_has_no_target() {
        let uri: hyper::Uri = "/v1/chat/completions"
            .parse()
            .expect("path-only URI parses");
        assert_eq!(uri_dial_target(&uri, 80), None);
    }
}
