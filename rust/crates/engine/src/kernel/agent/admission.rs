// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Live endpoint probes for agent admission.

use std::rc::Rc;

use aiperf_core::clock::Clock;
use aiperf_workloads::agent::admission::AdmissionProbe;

/// The production bound on one probe: a probe that has not answered within
/// 10 s on the injected clock fails.
///
/// The production probes race real I/O (a TCP connect, the Docker CLI)
/// against this bound, so they presume a real clock: on a virtual clock the
/// bound elapses as soon as the pump idles and the probe reports unhealthy.
pub const PROBE_TIMEOUT_NS: i64 = 10_000_000_000;

/// The endpoint probe both admission consumers use: `host:port` accepts a TCP
/// connection within [`PROBE_TIMEOUT_NS`]. It proves reachability only, never
/// the endpoint's health or authority, and sends no bytes.
pub fn tcp_connect_probe(clock: Rc<dyn Clock>, host: String, port: u16) -> AdmissionProbe {
    Box::new(move || {
        let clock = clock.clone();
        let host = host.clone();
        Box::pin(async move {
            tokio::select! {
                result = tokio::net::TcpStream::connect((host.as_str(), port)) => result.is_ok(),
                () = clock.sleep(PROBE_TIMEOUT_NS) => false,
            }
        })
    })
}

/// One [`tcp_connect_probe`] per distinct `host:port` among `urls`, in sorted
/// order. A URL that does not parse or names no host or port contributes no
/// probe: endpoint validation owns URL refusal, not the breaker.
pub fn endpoint_probes<'a>(
    clock: &Rc<dyn Clock>,
    urls: impl IntoIterator<Item = &'a str>,
) -> Vec<AdmissionProbe> {
    let mut targets = std::collections::BTreeSet::new();
    for url in urls {
        if let Ok(url) = url::Url::parse(url)
            && let (Some(host), Some(port)) = (url.host_str(), url.port_or_known_default())
        {
            targets.insert((host.trim_matches(['[', ']']).to_owned(), port));
        }
    }
    targets
        .into_iter()
        .map(|(host, port)| tcp_connect_probe(clock.clone(), host, port))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::clock::SimClock;

    #[test]
    fn endpoint_probes_dedupe_host_ports_and_skip_unparsable_urls() {
        let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
        let probes = endpoint_probes(
            &clock,
            [
                "http://127.0.0.1:8000/v1/chat/completions",
                "http://127.0.0.1:8000/v1/completions",
                "https://[::1]/v1",
                "not a url",
            ],
        );
        assert_eq!(probes.len(), 2, "one per distinct host:port");
    }
}
