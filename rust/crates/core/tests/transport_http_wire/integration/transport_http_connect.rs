// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::transport_http_wire_integration::transport_http::{MockServer, run_local};

use std::rc::Rc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::model::exchange::measure::TraceData;
use aiperf_core::transport_http_wire::client::connection::establish;
use aiperf_core::transport_http_wire::config::ClientConfig;

#[test]
fn establishes_h1_connection_to_mock_and_records_socket_info() {
    run_local(async {
        let Some(mock) = MockServer::spawn(&[]).await else {
            return;
        };
        let clock: Rc<dyn Clock> = RealClock::new();
        let url = url::Url::parse(&mock.base_url).unwrap();
        let mut trace = TraceData::default();
        let cfg = ClientConfig::default();
        let (sender, sock) = establish(&url, &cfg, clock, &mut trace)
            .await
            .expect("connect");
        let _ = sender.is_ready();
        assert_eq!(sock.remote.ip().to_string(), "127.0.0.1");
        assert!(trace.tcp_connect_start_ns.is_some());
        assert!(trace.tcp_connect_end_ns >= trace.tcp_connect_start_ns);
        assert!(trace.local_port.is_some());
        assert_eq!(trace.dns_lookup_start_ns, None);
        assert_eq!(trace.dns_lookup_end_ns, None);
        assert_eq!(trace.dns_cache_miss_ns, None);
        assert_eq!(trace.dns_cache_hit_ns, None);
        assert_eq!(trace.dns_lookup(), Some(0));
        assert_eq!(trace.dns_lookup_for_export(), None);
    });
}
