// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::transport_http_wire_integration::transport_http::{MockServer, run_local};

#[test]
fn mock_server_spawns_or_skips() {
    run_local(async {
        match MockServer::spawn(&[]).await {
            Some(s) => assert!(s.base_url.starts_with("http://127.0.0.1:")),
            None => eprintln!("mock unavailable — smoke skipped"),
        }
    });
}
