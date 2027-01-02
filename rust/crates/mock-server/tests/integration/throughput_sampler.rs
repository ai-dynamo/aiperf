// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native sampler callback proof.

use aiperf_mock_server::throughput::Throughput;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::{sync::Arc, time::Duration};

#[tokio::test(start_paused = true)]
async fn callback_fires_via_sampler() {
    let tp = Arc::new(Throughput::new());
    let counter = Arc::new(AtomicUsize::new(0));
    let counter_clone = counter.clone();
    tp.register_callback(
        Arc::new(move |_load: f64| {
            counter_clone.fetch_add(1, Ordering::SeqCst);
        }),
        10,
        1.0,
    );
    tp.record_tokens(5);
    // The sampler is Send and owns a Tokio interval rather than an injected
    // !Send Clock. Step that actual timer on a paused runtime.
    tokio::task::yield_now().await;
    assert_eq!(counter.load(Ordering::SeqCst), 1, "immediate first tick");
    for expected in 2..=4 {
        tokio::time::advance(Duration::from_millis(9)).await;
        tokio::task::yield_now().await;
        assert_eq!(counter.load(Ordering::SeqCst), expected - 1);
        tokio::time::advance(Duration::from_millis(1)).await;
        tokio::task::yield_now().await;
        assert_eq!(counter.load(Ordering::SeqCst), expected);
    }
}
