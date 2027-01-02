// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Sorter/component controls; these do not replace actual endpoint-producer proof.

use super::*;
use aiperf_core::clock::UtcMonotonicAnchor;
use aiperf_core::model::metrics::MetricsStorageMode;
use aiperf_core::model::metrics::RecordIngest;
use aiperf_core::model::metrics::capabilities::Capabilities;
use aiperf_core::model::metrics::captured::CapturedModelOutput;
use serde_json::Value;

fn spool(fragment: FragmentPresence) -> SelectedOutputsSpool {
    SelectedOutputsSpool::new(
        SelectedOutputsScratch::new(
            tempfile::tempfile().unwrap(),
            tempfile::tempfile().unwrap(),
            tempfile::tempfile().unwrap(),
        )
        .unwrap(),
        fragment,
    )
}

fn captured(session: u64, turn: u32, id: u128) -> CapturedRecord {
    let mut ingest = RecordIngest::minimal(1_000_000, 20_000_000, Phase::Profiling);
    ingest.session_num = session;
    ingest.turn_index = turn;
    ingest.conversation_id = Some("conversation".into());
    CapturedRecord {
        uuid: Uuid::from_u128(id),
        x_correlation_id: "identity".into(),
        output: CapturedModelOutput::default(),
        raw: None,
        ingest,
    }
}

fn config() -> MetricsConfig {
    MetricsConfig {
        run_capabilities: Capabilities::STREAMING
            | Capabilities::OUTPUT_TOKENS
            | Capabilities::TOKENIZES_INPUT
            | Capabilities::REASONING,
        ..MetricsConfig::default()
    }
}

fn rendered(mut row: CapturedRecord) -> Value {
    let mut output = spool(FragmentPresence::Present);
    output.append_record(&mut row, &config(), None).unwrap();
    let mut bytes = Vec::new();
    output.finish(&mut bytes).unwrap();
    serde_json::from_slice::<Value>(&bytes).unwrap()["data"][0].clone()
}

#[test]
fn original_flat_text_is_moved_before_native_snapshot_and_spooling() {
    let text = "R1C1R2C2🙂\n\"\\é";
    let mut row = captured(3, 2, 7);
    row.output = CapturedModelOutput::from_parts(text, Some("R1R2"));
    let native = row.output.clone();
    assert!(native.selected_response_text().is_none());
    row.output.retain_selected_response_text(text);
    let snapshot = row.output.take_selected_capture();
    assert_eq!(row.output, native);
    row.output = snapshot;
    let mut output = spool(FragmentPresence::Present);
    output.append_record(&mut row, &config(), None).unwrap();
    assert_eq!(row.output, native);
    let mut bytes = Vec::new();
    output.finish(&mut bytes).unwrap();
    let document: Value = serde_json::from_slice(&bytes).unwrap();
    let row = &document["data"][0];
    assert_eq!(row["response_text"], text);
    assert_eq!(
        row.as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        [
            "session_num",
            "conversation_id",
            "turn_index",
            "x_request_id",
            "request_start_ns",
            "request_end_ns",
            "metrics",
            "response_text"
        ]
    );
    assert_eq!(row["x_request_id"], Uuid::from_u128(7).to_string());
}

#[test]
fn integer_counts_are_exact_above_float_precision_and_near_u64_max() {
    let terminal = || {
        let mut row = captured(0, 0, 1);
        // Outcome::of_record (the core crate's `outcome` metric module) requires
        // observed content timing independently of the reconciled token counts.
        row.ingest.set_token_arrivals(&[2_000_000, 8_000_000]);
        row.ingest.last_content_ns = Some(8_000_000);
        row.output = CapturedModelOutput::from_parts("content", None);
        row.output.retain_selected_response_text("content");
        row.output = row.output.take_selected_capture();
        row
    };
    for count in [
        0,
        9_007_199_254_740_991,
        9_007_199_254_740_992,
        9_007_199_254_740_993,
        18_446_744_073_709_551_614,
    ] {
        let mut row = terminal();
        row.ingest.tokens.input = Some(count);
        row.ingest.tokens.output = Some(count);
        row.ingest.tokens.reasoning = Some(0);
        if count == 0 {
            assert_eq!(row.ingest.tokens.output, Some(0));
        }
        let output = rendered(row);
        assert!(output["metrics"]["request_latency"].is_number());
        for name in ["input_sequence_length", "output_sequence_length"] {
            assert_eq!(
                output["metrics"][name].as_u64(),
                Some(count),
                "{name}: {output}"
            );
        }
        // Pinned e4bb2f83: `output_token_count` omits zero;
        // `output_sequence_length_metric` retains it.
        // The shared native domain is `ColumnStore::populate_raw_metrics` in
        // the results crate's metrics store module.
        if count == 0 {
            assert!(output["metrics"].get("output_token_count").is_none());
        } else {
            assert_eq!(
                output["metrics"]["output_token_count"].as_u64(),
                Some(count)
            );
        }
    }
    let row = terminal();
    assert_eq!(row.ingest.tokens.input, None);
    assert_eq!(row.ingest.tokens.output, None);
    assert_eq!(row.ingest.tokens.reasoning, None);
    let output = rendered(row);
    assert!(output["metrics"]["request_latency"].is_number());
    for name in [
        "input_sequence_length",
        "output_token_count",
        "output_sequence_length",
    ] {
        assert!(output["metrics"].get(name).is_none());
    }
    assert_eq!(output["response_text"], "content");

    let empty = rendered(captured(0, 0, 1));
    assert!(empty["metrics"].as_object().unwrap().is_empty());
    assert!(empty["response_text"].is_null());
}

/// Sketch-admission row control: the selected row kernel runs the
/// run-resolved `MetricsConfig`; under sketch storage the single-record fold
/// summary is exact (count/sum/min/max and one-centroid quantiles), so the
/// allowlisted row metrics equal the exact-retention projection. The fixture
/// supplies content timing: `Outcome::Empty` requires both first-token and
/// last-content timing to be absent (the core crate's `outcome` metric module).
/// This proves the row projection only; the actual storage-policy fold feed
/// is covered by the runtime capture-level sketch control.
#[test]
fn sketch_storage_mode_preserves_selected_row_metrics() {
    let row = || {
        let mut row = captured(1, 0, 9);
        row.ingest.first_token_ns = Some(5_000_000);
        row.ingest.tokens.input = Some(7);
        row.ingest.tokens.output = Some(5);
        row.ingest.tokens.reasoning = Some(2);
        row.output = CapturedModelOutput::from_parts("R1C1", Some("R1"));
        row.output.retain_selected_response_text("R1C1");
        let snapshot = row.output.take_selected_capture();
        row.output = snapshot;
        row
    };
    let exact = rendered(row());
    let sketch = {
        let mut output = spool(FragmentPresence::Present);
        output
            .append_record(
                &mut row(),
                &MetricsConfig {
                    storage_mode: MetricsStorageMode::Sketch { compression: 100.0 },
                    ..config()
                },
                None,
            )
            .unwrap();
        let mut bytes = Vec::new();
        output.finish(&mut bytes).unwrap();
        serde_json::from_slice::<Value>(&bytes).unwrap()["data"][0].clone()
    };
    assert!(
        exact["metrics"]["request_latency"].is_number(),
        "the fixture record must produce the latency row metric: {exact}"
    );
    assert_eq!(exact["metrics"], sketch["metrics"]);
}

#[test]
fn token_sum_overflow_fails_before_entering_native_metric_kernel() {
    let mut output = spool(FragmentPresence::Present);
    let mut row = captured(0, 0, 1);
    row.ingest.tokens.output = Some(u64::MAX);
    row.ingest.tokens.reasoning = Some(1);
    assert!(output.append_record(&mut row, &config(), None).is_err());
    assert!(output.stop_processor().is_err());
    assert!(output.finish(&mut Vec::new()).is_err());
}

#[test]
fn component_end_time_follows_raw_response_not_content_or_transport_terminal() {
    // This is a typed terminal-join control, not proof of parser event production.
    let epoch = 1_700_000_000_000_000_000;
    let anchor = UtcMonotonicAnchor::new(epoch, 0, 0).unwrap();
    let clock = OutputsWallClock::at_run_origin(&anchor, 0).unwrap();
    let mut row = captured(0, 0, 1);
    row.ingest.last_content_ns = Some(8_000_000);
    row.ingest.http.last_response_ns = Some(11_000_000);
    let mut output = spool(FragmentPresence::Present);
    output
        .append_record(&mut row, &config(), Some(&clock))
        .unwrap();
    let mut bytes = Vec::new();
    output.finish(&mut bytes).unwrap();
    let document: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(document["data"][0]["request_start_ns"], epoch + 1_000_000);
    assert_eq!(document["data"][0]["request_end_ns"], epoch + 12_000_000);
    assert_eq!(document["data"][0]["metrics"]["request_latency"], 7.0);
    let unknown = rendered(captured(0, 0, 1));
    assert_eq!(unknown["request_start_ns"], 0);
    assert_eq!(unknown["request_end_ns"], 0);
}

#[test]
fn selected_end_uses_reference_observation_without_changing_native_output() {
    let epoch = 1_700_000_000_000_000_000;
    let anchor = UtcMonotonicAnchor::new(epoch, 0, 0).unwrap();
    let clock = OutputsWallClock::at_run_origin(&anchor, 0).unwrap();
    for (offset, raw_offset, native_end, selected_end) in [
        (None, None, 20_000_000, Some(20_000_000)),
        (Some(0), None, 20_000_000, Some(1_000_000)),
        (
            Some(11_000_000),
            Some(11_000_000),
            12_000_000,
            Some(12_000_000),
        ),
        (Some(i64::MAX), None, 20_000_000, None),
    ] {
        let mut row = captured(0, 0, 1);
        row.ingest.errored = true;
        row.ingest.http.last_response_ns = raw_offset;
        row.ingest.http.agentx_metadata_end_offset_ns = offset;
        let (_, native_before) =
            crate::records::writers::outputs_entry_indented(&row, &config(), &clock).unwrap();
        let native: Value = serde_json::from_str(&native_before).unwrap();
        assert_eq!(native["request_end_ns"], epoch + native_end);
        let mut output = spool(FragmentPresence::Present);
        output
            .append_record(&mut row, &config(), Some(&clock))
            .unwrap();
        let mut bytes = Vec::new();
        output.finish(&mut bytes).unwrap();
        let selected: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            selected["data"][0]["request_end_ns"],
            selected_end.map(|end| epoch + end).unwrap_or(0)
        );
        assert_eq!(
            crate::records::writers::outputs_entry_indented(&row, &config(), &clock)
                .unwrap()
                .1,
            native_before
        );
    }
}

#[test]
fn fragment_presence_distinguishes_before_stop_after_stop_and_no_processor() {
    let mut bytes = Vec::new();
    spool(FragmentPresence::Present).finish(&mut bytes).unwrap();
    assert_eq!(
        bytes,
        b"{\n  \"schema_version\": \"1.0\",\n  \"data\": []\n}"
    );
    assert_eq!(bytes.len(), 43);
    assert!(
        spool(FragmentPresence::Absent)
            .finish(&mut Vec::new())
            .is_err()
    );
    for warmup in [false, true] {
        let mut output = spool(FragmentPresence::Present);
        if warmup {
            let mut row = captured(0, 0, 1);
            row.ingest.phase = Phase::Warmup;
            row.output.retain_selected_response_text("private warmup");
            output.append_record(&mut row, &config(), None).unwrap();
            assert!(row.output.selected_response_text().is_none());
        }
        output.stop_processor().unwrap();
        assert!(!output.has_fragment());
        assert!(output.finish(&mut Vec::new()).is_err());
    }
}

#[test]
fn missing_original_flat_text_poison_is_not_hidden_by_native_visible_text() {
    let mut output = spool(FragmentPresence::Present);
    let mut row = captured(0, 0, 1);
    row.output = CapturedModelOutput::from_parts("R1C1R2C2", Some("R1R2"));
    assert!(output.append_record(&mut row, &config(), None).is_err());
    row.output.retain_selected_response_text("R1C1R2C2");
    assert!(output.append_record(&mut row, &config(), None).is_err());
    assert!(row.output.selected_response_text().is_none());
    assert!(output.finish(&mut Vec::new()).is_err());
}

// Seed one bounded tiny JSON payload directly into the private sort fixture.
// This deliberately avoids 270k metric-kernel calls; it proves sorting/copying,
// NOT producer eligibility or selected-row schema projection.
fn seed(output: &mut SelectedOutputsSpool, session: u64, turn: u32, uuid: u128, ordinal: u64) {
    let bytes = format!("    {{\"ordinal\":{ordinal}}}");
    let entry = Entry {
        key: Key {
            session,
            turn,
            uuid: *Uuid::from_u128(uuid).as_bytes(),
            sequence: output.rows,
        },
        offset: output.payload_bytes,
        length: bytes.len() as u64,
        digest: *blake3::hash(bytes.as_bytes()).as_bytes(),
    };
    output.scratch.payload.write_all(bytes.as_bytes()).unwrap();
    output.scratch.indices[0]
        .write_all(&entry.encode())
        .unwrap();
    output.rows += 1;
    output.payload_bytes += bytes.len() as u64;
    output.fragment = FragmentPresence::Present;
}

#[test]
fn duplicate_coordinates_use_uuid_then_stable_append_order_across_shards() {
    let mut coordinator = spool(FragmentPresence::Absent);
    seed(&mut coordinator, 1, 0, 2, 20);
    seed(&mut coordinator, 1, 0, 1, 10);
    let mut shard = spool(FragmentPresence::Present);
    seed(&mut shard, 1, 0, 1, 11);
    seed(&mut shard, 0, 2, 8, 2);
    shard.stop_processor().unwrap();
    coordinator.absorb(shard).unwrap();
    coordinator.stop_processor().unwrap();
    let mut bytes = Vec::new();
    let high = coordinator.finish(&mut bytes).unwrap();
    let document: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(
        document["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| row["ordinal"].as_u64().unwrap())
            .collect::<Vec<_>>(),
        [2, 10, 11, 20]
    );
    assert_eq!(high.scratch_handles, 6);
    assert_eq!(high.copy_buffer_bytes, COPY_BUFFER_BYTES);
}

struct OrderedSink {
    next: u64,
    lines: Vec<u8>,
}

impl Write for OrderedSink {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        // Only one tiny row/prefix/suffix is retained, never the complete output.
        for byte in bytes {
            self.lines.push(*byte);
            if *byte == b'\n' {
                let line = std::mem::take(&mut self.lines);
                let line = String::from_utf8(line).map_err(std::io::Error::other)?;
                if line.trim_start().starts_with("{\"ordinal\":") {
                    let row: Value = serde_json::from_str(line.trim().trim_end_matches(','))
                        .map_err(std::io::Error::other)?;
                    assert_eq!(row["ordinal"].as_u64(), Some(self.next));
                    self.next += 1;
                }
            }
        }
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[test]
fn chunk_boundary_and_multi_pass_merge_keep_local_high_water_bounded() {
    for rows in [
        SORT_CHUNK_ROWS as u64,
        SORT_CHUNK_ROWS as u64 + 1,
        (SORT_CHUNK_ROWS * (MERGE_FAN_IN + 1) + 1) as u64,
    ] {
        let mut output = spool(FragmentPresence::Present);
        for ordinal in (0..rows).rev() {
            seed(&mut output, ordinal, 0, 1, ordinal);
        }
        let mut writer = OrderedSink {
            next: 0,
            lines: Vec::new(),
        };
        let high = output.finish(&mut writer).unwrap();
        assert_eq!(writer.next, rows);
        assert_eq!(high.chunk_rows, SORT_CHUNK_ROWS);
        assert!(high.merge_heads <= MERGE_FAN_IN);
        assert_eq!(
            high.merge_heads,
            if rows == SORT_CHUNK_ROWS as u64 {
                0
            } else if rows == SORT_CHUNK_ROWS as u64 + 1 {
                2
            } else {
                MERGE_FAN_IN
            }
        );
        assert_eq!(high.copy_buffer_bytes, COPY_BUFFER_BYTES);
        assert_eq!(high.scratch_handles, 3);
    }
}

#[test]
fn index_payload_truncation_corruption_and_checked_ranges_fail_closed() {
    for case in 0..6 {
        let mut output = spool(FragmentPresence::Present);
        seed(&mut output, 0, 0, 1, 0);
        match case {
            0 => output.scratch.indices[0]
                .set_len((INDEX_BYTES - 1) as u64)
                .unwrap(),
            1 => {
                output.scratch.indices[0].seek(SeekFrom::Start(0)).unwrap();
                output.scratch.indices[0].write_all(&[0xff]).unwrap();
            }
            2 => output
                .scratch
                .payload
                .set_len(output.payload_bytes - 1)
                .unwrap(),
            3 => {
                output.scratch.payload.seek(SeekFrom::Start(0)).unwrap();
                output.scratch.payload.write_all(b"!").unwrap();
            }
            4 | 5 => {
                let mut entry = read_entry(
                    &mut output.scratch.indices[0],
                    0,
                    output.rows,
                    output.payload_bytes,
                )
                .unwrap();
                if case == 4 {
                    entry.offset = u64::MAX;
                    entry.length = 2;
                } else {
                    entry.key.sequence = output.rows;
                }
                output.scratch.indices[0].seek(SeekFrom::Start(0)).unwrap();
                output.scratch.indices[0]
                    .write_all(&entry.encode())
                    .unwrap();
            }
            _ => panic!("unexpected test case"),
        }
        assert!(output.finish(&mut std::io::sink()).is_err(), "case={case}");
    }
    assert!(index_offset(u64::MAX).is_err());
}

#[test]
fn rejected_stopped_destination_still_counts_intake_capabilities() {
    let mut coordinator = spool(FragmentPresence::Present);
    seed(&mut coordinator, 0, 0, 1, 0);
    coordinator.stop_processor().unwrap();
    let mut source = spool(FragmentPresence::Absent);
    source.stop_processor().unwrap();
    assert!(coordinator.absorb(source).is_err());
    // The destination remains finishable after rejecting before poisoning, but
    // both owners' three capabilities were already live when the call began.
    let high = coordinator.finish(&mut std::io::sink()).unwrap();
    assert_eq!(high.scratch_handles, 6);
}

#[test]
fn unstopped_shard_is_rejected_and_poisoned_coordinator_cannot_publish() {
    let mut coordinator = spool(FragmentPresence::Present);
    let source = spool(FragmentPresence::Absent);
    let error = coordinator.absorb(source).unwrap_err();
    assert!(error.to_string().contains("shard processor is not stopped"));
    assert!(coordinator.finish(&mut Vec::new()).is_err());
}

#[test]
fn corrupt_shard_poisons_coordinator_instead_of_allowing_partial_publication() {
    let mut coordinator = spool(FragmentPresence::Present);
    seed(&mut coordinator, 0, 0, 1, 0);
    let mut shard = spool(FragmentPresence::Present);
    seed(&mut shard, 1, 0, 1, 1);
    shard.stop_processor().unwrap();
    shard.scratch.payload.set_len(0).unwrap();
    assert!(coordinator.absorb(shard).is_err());
    assert!(coordinator.stop_processor().is_err());
    assert!(coordinator.finish(&mut Vec::new()).is_err());
}

#[test]
fn scratch_capabilities_must_be_empty_regular_and_distinct() {
    let mut payload = tempfile::tempfile().unwrap();
    payload.write_all(b"not empty").unwrap();
    assert!(
        SelectedOutputsScratch::new(
            payload,
            tempfile::tempfile().unwrap(),
            tempfile::tempfile().unwrap()
        )
        .is_err()
    );
    #[cfg(any(unix, windows))]
    {
        let payload = tempfile::tempfile().unwrap();
        let alias = payload.try_clone().unwrap();
        assert!(
            SelectedOutputsScratch::new(payload, alias, tempfile::tempfile().unwrap()).is_err()
        );
    }
}
