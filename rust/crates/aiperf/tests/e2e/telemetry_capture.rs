// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The OTLP telemetry capability's registration and its no-side-channel invariant.
//!
//! Native OTLP is a live streaming service, not a post-report sink: the frozen
//! application inventory exposes it as an `otel_live` live-service factory that
//! execution composition resolves, and the post-report `otel` exporter is
//! deliberately unregistered so no route admits a run through it. The live service also owns
//! no exporter-specific per-record accumulator, so a reintroduced side channel —
//! which would make the exported telemetry disagree with the report — is a
//! regression this file names directly.

use std::path::PathBuf;

use aiperf_engine::runtime::extensions::{AIPerfRegistryFactory, BuiltinAIPerfRegistryFactory};

#[test]
fn otel_live_service_is_registered_and_the_post_report_exporter_is_not() {
    let registry = BuiltinAIPerfRegistryFactory
        .build()
        .expect("stock registry composes");
    assert!(
        registry
            .otel_live_service(aiperf_results::export::otel::OTEL_LIVE_SERVICE_ID)
            .is_some(),
        "the `otel_live` live-service factory must be registered in an `otel`-feature build"
    );
    let names: Vec<&str> = registry.exporters().names().collect();
    assert!(
        !names.contains(&"otel"),
        "the post-report `otel` exporter must stay unregistered, got {names:?}"
    );
}

#[test]
fn production_otel_source_has_no_per_record_accumulator() {
    let src_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("the crates/ directory")
        .join("results")
        .join("src")
        .join("export")
        .join("otel.rs");

    let source = std::fs::read_to_string(&src_dir).expect("results/src/export/otel.rs must exist");
    // A per-record callback driving OTel-specific accumulation would let the
    // exported telemetry diverge from the committed report.
    assert!(
        !source.contains("OtelAccumulator"),
        "{} reintroduces an OTel-specific per-record accumulator",
        src_dir.display()
    );
    assert!(
        !source.contains("otel_record_callback"),
        "{} reintroduces an OTel-specific per-record callback",
        src_dir.display()
    );
}
