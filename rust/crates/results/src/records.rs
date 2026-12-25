// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Per-request record artifacts and streaming lane.
//!
//! This module provides the record artifact writers (JSONL, raw JSONL, CSV,
//! Parquet, inputs.json, outputs.json) and the streaming per-record artifact
//! lane used by the exact-fold execution path.

pub mod record_lane;

pub mod native_outputs;
pub mod request_checkpoint;
mod sample_reader;
pub mod selected_outputs;
pub mod writers;

pub use record_lane::{EvalNodeRecordArtifact, RecordArtifactLane};

pub use writers::worker_label;

pub use native_outputs::merge_outputs_json;
pub use sample_reader::{
    SampleReadError, SampleReadLimits, read_all_metric_samples, read_metric_samples,
};
#[cfg(any(test, feature = "test-util"))]
pub use writers::inject_inputs_publish_failure;
pub use writers::{
    INPUTS_PREFIX, InputsCommitStateError, InputsDocumentWriter, OUTPUTS_SCHEMA_VERSION, OutputRow,
    OutputsArtifact, OutputsWallClock, RawRecordRow, RecordArtifact, RecordRow,
    create_export_writer, group_record_errors, group_record_errors_by_phase,
    outputs_entry_indented, publish_inputs_json, record_csv_header, record_csv_row,
    record_json_value, tolerate_unconfirmed_inputs_publication, write_inputs_json,
    write_outputs_json, write_raw_record_jsonl_row, write_raw_records_jsonl,
    write_record_jsonl_row, write_record_jsonl_row_with_values, write_records_csv,
    write_records_jsonl, write_suite_record_jsonl_row,
};

pub mod parquet_util;
pub mod per_record_parquet;
pub use writers::{per_record_parquet_row, write_records_parquet};
