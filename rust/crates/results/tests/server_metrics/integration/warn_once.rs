// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Isolated subscriber capture for per-parser warning limits.

use std::io::Write;
use std::sync::{Arc, Mutex};

use aiperf_results::server_metrics::{MetricsTextParser, PrometheusTextParser};

#[derive(Clone)]
struct Capture(Arc<Mutex<Vec<u8>>>);

impl Write for Capture {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[test]
fn warnings_are_once_per_family_per_parser_and_bounded() {
    const MAX_WARNED: usize = 256;
    const MAX_NAME_BYTES: usize = 128;
    let capture = Capture(Arc::new(Mutex::new(Vec::new())));
    {
        let _guard = tracing::subscriber::set_default(
            tracing_subscriber::fmt()
                .with_ansi(false)
                .with_max_level(tracing::Level::WARN)
                .with_writer({
                    let capture = capture.clone();
                    move || capture.clone()
                })
                .finish(),
        );
        let body = "# TYPE nan_probe_requests_total counter\nnan_probe_requests_total NaN\nnan_probe_requests_total{model=\"b\"} +Inf\n# TYPE nan_probe_latency histogram\nnan_probe_latency_bucket{le=\"1\"} Inf\nnan_probe_latency_count 3\n";
        let parser = PrometheusTextParser::default();
        for _ in 0..3 {
            assert!(parser.parse_classic(body).unwrap().is_empty());
        }
        assert!(
            PrometheusTextParser::default()
                .parse_classic(body)
                .unwrap()
                .is_empty()
        );
        let parser = PrometheusTextParser::default();
        for index in 0..MAX_WARNED + 3 {
            parser
                .parse_classic(&format!("metric_{index} NaN"))
                .unwrap();
        }
        parser
            .parse_classic(&format!("{} NaN", "a".repeat(MAX_NAME_BYTES + 1)))
            .unwrap();
    }
    let log = String::from_utf8(capture.0.lock().unwrap().clone()).unwrap();
    assert_eq!(
        log.matches("additional non-finite server metric names omitted")
            .count(),
        1,
        "{log}"
    );
    assert_eq!(
        log.matches("metric=nan_probe_requests dropped_count=2")
            .count(),
        2
    );
    assert_eq!(
        log.matches("metric=nan_probe_latency dropped_count=1")
            .count(),
        2
    );
    assert_eq!(log.matches("metric=metric_").count(), MAX_WARNED);
    assert_eq!(
        log.matches("count_scope=\"this_scrape\"").count(),
        MAX_WARNED + 4
    );
    assert_eq!(
        log.matches("further_occurrences_suppressed=true").count(),
        MAX_WARNED + 4
    );
    assert!(log.contains("count is for this scrape"));
    assert!(log.contains("further occurrences for this metric on this source will not be logged"));
}
