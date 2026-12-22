// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites share one explicitly registered test executable.

#[path = "integration/address_family.rs"]
mod address_family;
#[path = "integration/bad_url_redaction.rs"]
mod bad_url_redaction;
#[path = "../../examples/transport_http_wire/bench_receive_buffer.rs"]
mod bench_receive_buffer_example;
#[path = "integration/bench_receive_buffer_json.rs"]
mod bench_receive_buffer_json;
#[path = "integration/binary_responses.rs"]
mod binary_responses;
#[path = "integration/body_wire_equivalence.rs"]
mod body_wire_equivalence;
#[path = "integration/content_type_framing.rs"]
mod content_type_framing;
#[path = "integration/dataset_accept_encoding.rs"]
mod dataset_accept_encoding;
#[path = "integration/dataset_proxy_redirect.rs"]
mod dataset_proxy_redirect;
#[path = "integration/error_responses.rs"]
mod error_responses;
#[path = "integration/h2_request_body_views.rs"]
mod h2_request_body_views;
#[path = "integration/interrupted_capture.rs"]
mod interrupted_capture;
#[path = "integration/metrics_userinfo.rs"]
mod metrics_userinfo;
#[path = "integration/native_connect.rs"]
mod native_connect;
#[path = "integration/native_no_redirects.rs"]
mod native_no_redirects;
#[path = "integration/native_polling.rs"]
mod native_polling;
#[path = "integration/native_projected_body.rs"]
mod native_projected_body;
#[path = "integration/pool_reuse.rs"]
mod pool_reuse;
#[path = "integration/read_idle_deadline.rs"]
mod read_idle_deadline;
#[path = "integration/redirect.rs"]
mod redirect;
#[path = "integration/response_head_timeout.rs"]
mod response_head_timeout;
#[path = "integration/send_timeout.rs"]
mod send_timeout;
#[path = "integration/session_affinity.rs"]
mod session_affinity;
#[path = "integration/sigv4.rs"]
mod sigv4;
#[path = "integration/socket_read_batches.rs"]
mod socket_read_batches;
#[path = "integration/sse_conformance.rs"]
mod sse_conformance;
#[path = "integration/wire_heads.rs"]
mod wire_heads;

#[path = "support/connect_resolver.rs"]
mod connect_resolver;

#[path = "support/sync_request.rs"]
mod sync_request;

#[path = "support/transport_http.rs"]
mod transport_http;

#[path = "integration/transport_http_cancel.rs"]
mod transport_http_cancel;

#[path = "integration/transport_body_eof.rs"]
mod transport_body_eof;

#[path = "integration/transport_start_boundary.rs"]
mod transport_start_boundary;

#[path = "integration/transport_http_connect.rs"]
mod transport_http_connect;

#[path = "integration/transport_http_facade.rs"]
mod transport_http_facade;

#[path = "integration/transport_http_h2c.rs"]
mod transport_http_h2c;

#[path = "integration/transport_http_mock_smoke.rs"]
mod transport_http_mock_smoke;

#[path = "integration/transport_http_no_direct_time.rs"]
mod transport_http_no_direct_time;

#[path = "integration/transport_http_pool.rs"]
mod transport_http_pool;

#[path = "integration/transport_http_request.rs"]
mod transport_http_request;

#[path = "integration/transport_http_response_body_limits.rs"]
mod transport_http_response_body_limits;

#[path = "integration/transport_http_reuse.rs"]
mod transport_http_reuse;
