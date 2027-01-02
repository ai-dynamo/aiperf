// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exercise the exact synthetic fetcher used by the load-speed calibration.

#[path = "../../../benches/dataset_huggingface/support/page_fetcher.rs"]
mod page_fetcher;

use std::sync::Arc;

use aiperf_workloads::dataset::huggingface::load_public_rows;
use aiperf_workloads::dataset::loader::{DatasetSource, LoadConfig};
use page_fetcher::{DATASET, PageFetcher, SPLIT, SUBSET};

#[tokio::test]
async fn synthetic_calibration_starts_cold_and_counts_repeat_hits() {
    let fetcher = Arc::new(PageFetcher::new(250, std::time::Duration::ZERO));
    let mut config = LoadConfig::new(DatasetSource::HuggingFace {
        dataset: DATASET.into(),
        config: SUBSET.into(),
        split: SPLIT.into(),
        max_rows: Some(250),
        revision: None,
    });
    config.fetcher = fetcher.clone();
    let cold = load_public_rows(&config).await.unwrap();
    assert_eq!(cold.len(), 250);
    assert_eq!(fetcher.counts(), (3, 0), "no page may be pre-seeded");
    let warm = load_public_rows(&config).await.unwrap();
    assert_eq!(fetcher.counts(), (4, 2), "only page 0 is refetched");
    for (cold, warm) in cold.iter().zip(&warm) {
        assert_eq!(cold.origin, warm.origin);
        assert_eq!(cold.value, warm.value);
    }
    assert_eq!(warm.len(), cold.len());
}
