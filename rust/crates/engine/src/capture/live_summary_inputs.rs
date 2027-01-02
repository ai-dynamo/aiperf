// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Successful streaming ingest fixture shared by pure folds and native workers.

use aiperf_core::model::metrics::RecordIngest;

/// A streaming record the metrics fold counts as a successful request.
pub fn successful_test_ingest(start_ns: i64, end_ns: i64) -> RecordIngest {
    let mut record = RecordIngest::minimal(
        start_ns,
        end_ns,
        aiperf_core::model::metrics::Phase::Profiling,
    );
    record.admit_ns = Some(start_ns);
    record.first_token_ns = Some(start_ns + (end_ns - start_ns) / 4);
    record.second_token_ns = Some(start_ns + (end_ns - start_ns) / 2);
    record.first_output_token_ns = record.first_token_ns;
    record.set_token_arrivals(&[
        start_ns + (end_ns - start_ns) / 4,
        start_ns + (end_ns - start_ns) / 2,
        end_ns,
    ]);
    record.tokens = aiperf_core::model::metrics::TokenCounts {
        input: Some(100),
        client_input: Some(100),
        output: Some(9),
        reasoning: None,
        requested_output: Some(10),
        first_content_chunk_tokens: None,
        output_token_ids_count: None,
        server_error_input: None,
        uses_server_counts: false,
        first_content_chunk_explicit_empty: false,
    };
    record
}
