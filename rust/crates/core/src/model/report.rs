// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The report-model vocabulary: the export configuration, the report and
//! aggregate projections, the metric and histogram vocabulary, the estimators,
//! and the oracle log events. Every module is a pure value or trait; the
//! exporter trait and its registration slice belong to
//! `aiperf_results::report::model::exporter`, and the file I/O that commits a
//! finalized report to `aiperf_results::report::io`.
//!
//! - [`agentx_provenance`] — the typed run-local AgentX provenance and the
//!   corpus-pinned AgentX scenario names.
//! - [`accuracy_output`] — the accuracy task identity and result projections.
//! - [`aggregate_output`] — the aggregate (multi-run) report projection.
//! - [`capture`] — the schema-tagged capture projections an exporter requires.
//! - [`console_group`] — the stable console group ordering.
//! - [`export_config`] — the export configuration and its secret redaction.
//! - [`histogram`] — the one GenAI histogram vocabulary every exporter shares.
//! - [`metric_tag`] — the typed metric tag and its stable report name.
//! - [`mod@oracle_log`] — typed log events for the Python oracle's console lines.
//! - [`profile_contract`] — the profile artifact contract vocabulary.
//! - [`report_output`] — the run-info and report-run projections.
//! - [`report_view`] — the report view a consumer reads without the writer.
//! - [`sketch`] — the t-digest sketch and its byte-exact oracle parity.
//! - [`statistics`] — the percentile and summary statistics vocabulary.
//! - [`units`] — the unit vocabulary and its conversions.

// `missing_docs` is not enabled for these modules.

pub mod accuracy_output;
pub mod accuracy_rows;
pub mod agentx_provenance;
pub mod aggregate_output;
pub mod capture;
pub mod console_group;
pub mod export_config;
pub mod export_prefix;
pub mod export_sdk;
pub mod histogram;
pub mod input_config;
pub mod metric_tag;
pub mod oracle_log;
pub mod profile_contract;
pub mod report_output;
pub mod report_view;
pub mod run_export;
pub mod sketch;
pub mod statistics;
pub mod units;
