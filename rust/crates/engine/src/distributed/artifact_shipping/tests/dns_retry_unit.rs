// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure DNS exhaustion and unpolled-body invariants on virtual time.

use super::*;
use std::time::Duration;

#[tokio::test(start_paused = true)]
async fn dns_errors_and_empty_answers_exhaust_one_deadline_without_polling_body() {
    for empty in [false, true] {
        let mut client = unreachable_test_client();
        client.dns_recovery_budget = Some(DnsRecoveryBudget::new(Duration::from_millis(60)));
        client.resolver = Arc::new(move |_| {
            Box::pin(async move {
                if empty {
                    Ok(Vec::new())
                } else {
                    Err(io::Error::other("secret-canary"))
                }
            })
        });
        let body = http_body_util::StreamBody::new(futures::stream::poll_fn(
            |_| -> std::task::Poll<Option<Result<hyper::body::Frame<Bytes>, io::Error>>> {
                panic!("DNS retries must never poll the HTTP body")
            },
        ));
        let request = client
            .request("POST", "/worker-group/0/done", body)
            .unwrap();
        let error = client
            .connect_and_send(request, "artifact")
            .await
            .unwrap_err();
        assert_eq!(
            error.to_string(),
            "artifact server DNS recovery budget exhausted"
        );
        assert!(!format!("{error:#}").contains("secret-canary"));
    }
}
