// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared synthetic report/configuration fixture.

use aiperf_core::model::metrics::{AccumulatorSummary, NativeReport};
use aiperf_core::model::report::export_config::ConsoleMetricMeta;
use aiperf_core::model::report::export_config::ConsoleTxtExportConfig;
use aiperf_core::model::report::export_config::ExportConfig;
use aiperf_core::model::report::export_config::WandbExportConfig;
use aiperf_core::model::report::metric_tag::MetricTagId;

/// Build the established synthetic report and typed export settings.
pub(crate) fn fixture() -> (NativeReport, ExportConfig) {
    let mut summary = AccumulatorSummary::new();
    summary.insert_finite(MetricTagId::RequestThroughput, 42.125);
    let mut cfg = ExportConfig {
        wandb: WandbExportConfig {
            project: Some("sample".into()),
            entity: Some("team".into()),
            online: true,
            benchmark_id: Some("example123".into()),
            config_json: Some(r#"{"secret":"[REDACTED]"}"#.into()),
            ..Default::default()
        },
        ..Default::default()
    };
    cfg.console_txt = ConsoleTxtExportConfig::default();
    cfg.console_txt.metrics.insert(
        "request_throughput".into(),
        ConsoleMetricMeta {
            header: "Throughput".into(),
            group: "default".into(),
            display_order: Some(0),
            internal: false,
            experimental: false,
            error_only: false,
            cache_hint: false,
            http_trace: false,
        },
    );
    (NativeReport::new(&summary, None), cfg)
}
