// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Probe-target identity edges for network latency calibration: how endpoint
//! URLs (IPv6 literals in particular) become the deduplicated `host:port`
//! targets and the `target_host` an artifact reports.

use aiperf_engine::capture::network_latency::model::NetworkLatencyTarget;

fn target(url: &str) -> NetworkLatencyTarget {
    NetworkLatencyTarget::from_endpoint_url(url)
        .expect("valid endpoint")
        .expect("a TCP target")
}

/// Different spellings of one IPv6 literal are one probe target, so the
/// endpoint is probed once and never double counted in the RTT mean.
#[test]
fn equivalent_ipv6_spellings_share_one_target_key() {
    let compressed = target("http://[::1]:8000/v1");
    for spelling in [
        "http://[0:0:0:0:0:0:0:1]:8000/v1",
        "http://[0000:0000:0000:0000:0000:0000:0000:0001]:8000",
        "[::1]:8000",
    ] {
        assert_eq!(
            target(spelling).key(),
            compressed.key(),
            "{spelling} must dedupe with the compressed literal"
        );
    }
}

/// The target key joins host and port, so an IPv6 literal must keep its
/// brackets in the key or `::1` + port `80` would read as host `::` + port
/// `1:80`; the key stays unambiguous and port-distinct.
#[test]
fn ipv6_target_keys_stay_unambiguous_across_ports() {
    let a = target("http://[::1]:80");
    let b = target("http://[::1]:8000");
    let c = target("http://[::1:80]:80");
    let keys = [a.key(), b.key(), c.key()];
    assert_eq!(keys[0], "[::1]:80");
    assert_eq!(
        keys.iter().collect::<std::collections::BTreeSet<_>>().len(),
        3,
        "distinct host/port pairs must never share a key: {keys:?}"
    );
}

/// The artifact's `target_host` names a host, not a URL authority: the oracle
/// reports the bare IPv6 address (`urlparse(...).hostname`), so a consumer can
/// parse it as an address. The bracketed form is only the RFC 3986 authority
/// spelling and belongs in the redacted `target_url`.
#[test]
fn ipv6_target_host_is_the_bare_address_while_the_url_keeps_its_brackets() {
    let target = target("http://user:secret@[::1]:8000/v1");
    assert_eq!(
        target.target_host, "::1",
        "target_host must be an address, not a bracketed authority"
    );
    assert!(
        target.target_url.contains("[::1]:8000"),
        "the redacted URL keeps the authority spelling: {}",
        target.target_url
    );
    assert!(!target.target_url.contains("secret"));
    assert_eq!(target.target_port, 8000);
}
