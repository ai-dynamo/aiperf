// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Source-scoped diagnostics for dropped Prometheus samples.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::io::Write;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::model::exchange::measure::RequestRecord;
use aiperf_core::model::exchange::measure::Response;
use aiperf_core::model::exchange::measure::TextResponse;
use aiperf_results::server_metrics::{
    MetricsFetcher, PrometheusHttpSource, ServerMetricsScrapeMode, ServerMetricsScrapeOutcome,
    ServerMetricsSource,
};
use async_trait::async_trait;

const DROPPED_BODY: &str =
    "# TYPE lost_total counter\nlost_total NaN\n# TYPE healthy gauge\nhealthy 1\n";

struct Fixture {
    url: &'static str,
    content_type: &'static str,
    body: &'static str,
}

struct FixtureFetcher(RefCell<VecDeque<Fixture>>);

#[async_trait(?Send)]
impl MetricsFetcher for FixtureFetcher {
    async fn fetch(&self, url: &str) -> RequestRecord {
        let fixture = self.0.borrow_mut().pop_front().expect("unexpected scrape");
        assert_eq!(url, fixture.url);
        let mut record = RequestRecord::started(0);
        record.status = Some(200);
        record.recv_start_ns = Some(1);
        record.end_ns = Some(2);
        record
            .response_headers
            .insert("content-type".to_string(), fixture.content_type.to_string());
        record.responses.push(Response::Text(TextResponse {
            perf_ns: 1,
            text: fixture.body.to_string(),
            body: Default::default(),
            content_type: Some(fixture.content_type.to_string()),
        }));
        record
    }
}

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

#[tokio::test(flavor = "current_thread")]
async fn dropped_sample_warnings_name_redacted_source_including_fallback() {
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

        let first_url = "https://user:secret@alpha.example/api-key-secret/metrics";
        let fallback_url = "https://user:secret@alpha.example/api-key-secret/prometheus/metrics";
        let second_url = "https://bob:secret@alpha.example/model-b/metrics";
        let first_fetcher: Rc<dyn MetricsFetcher> = Rc::new(FixtureFetcher(RefCell::new(
            vec![
                Fixture {
                    url: first_url,
                    content_type: "application/json",
                    body: "{}",
                },
                Fixture {
                    url: fallback_url,
                    content_type: "text/plain",
                    body: DROPPED_BODY,
                },
                Fixture {
                    url: fallback_url,
                    content_type: "text/plain",
                    body: DROPPED_BODY,
                },
            ]
            .into(),
        )));
        let second_fetcher: Rc<dyn MetricsFetcher> = Rc::new(FixtureFetcher(RefCell::new(
            vec![
                Fixture {
                    url: second_url,
                    content_type: "text/plain",
                    body: DROPPED_BODY,
                },
                Fixture {
                    url: second_url,
                    content_type: "text/plain",
                    body: DROPPED_BODY,
                },
            ]
            .into(),
        )));
        let clock: Rc<dyn Clock> = RealClock::new();
        let first = PrometheusHttpSource::new(clock.clone(), first_fetcher, first_url);
        let second = PrometheusHttpSource::new(clock, second_fetcher, second_url);
        for source in [&first, &second] {
            for _ in 0..2 {
                assert!(matches!(
                    source
                        .scrape(ServerMetricsScrapeMode::Boundary)
                        .await
                        .unwrap(),
                    ServerMetricsScrapeOutcome::Record(_)
                ));
            }
        }
    }

    let log = String::from_utf8(capture.0.lock().unwrap().clone()).unwrap();
    let warnings = log
        .lines()
        .filter(|line| line.contains("dropping non-finite server metric samples"))
        .collect::<Vec<_>>();
    assert_eq!(warnings.len(), 2, "{log}");
    assert!(
        warnings[0].contains("source=https://alpha.example"),
        "{log}"
    );
    assert!(
        warnings[1].contains("source=https://alpha.example"),
        "{log}"
    );
    let source_id = |line: &str| {
        line.split_whitespace()
            .find_map(|field| field.strip_prefix("source_id="))
            .unwrap()
            .parse::<u64>()
            .unwrap()
    };
    assert_ne!(source_id(warnings[0]), source_id(warnings[1]));
    assert!(source_id(warnings[0]) > 0 && source_id(warnings[1]) > 0);
    assert!(
        !log.contains("secret")
            && !log.contains("model-b")
            && !log.contains("user:")
            && !log.contains("bob:")
            && !log.contains("/prometheus/metrics"),
        "{log}"
    );
}
