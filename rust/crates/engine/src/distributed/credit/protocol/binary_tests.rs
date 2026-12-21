// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Binary framing, hostile-length and eager splitting contract tests.

use super::eager::*;
use super::*;

fn budget() -> EagerBudget {
    EagerBudget::new(256, 32, 1).unwrap()
}

#[test]
fn no_request_v5_carries_explicit_phase_and_slot_and_rejects_v4() {
    let worker = worker_group_worker_id(2);
    let frame = WorkerGroupCreditFrame::new(
        2,
        9,
        WorkerGroupCreditEvent::NoRequest(SlotNoRequestEvent {
            phase: u32::MAX - 1,
            slot: u32::MAX,
            event: NoRequestEvent {
                worker: worker.clone(),
                at: Tick(u64::MAX),
            },
        }),
    );
    let bytes = frame.encode().unwrap();
    let fields = 20 + 4 + worker.as_str().len();
    assert_eq!(&bytes[..7], b"ACRD\x0c\x00\x02");
    assert_eq!(&bytes[fields..fields + 4], &(u32::MAX - 1).to_le_bytes());
    assert_eq!(&bytes[fields + 4..fields + 8], &u32::MAX.to_le_bytes());
    assert_eq!(decode_worker_group_frame(&bytes).unwrap(), frame);
    // A numeric slot is grammar, not permission to allocate a slot table.
    // The admitted session's independent range policy must validate it first.
    let mut previous_version = bytes;
    previous_version[4..6].copy_from_slice(&4_u16.to_le_bytes());
    assert_eq!(
        decode_worker_group_frame(&previous_version),
        Err(CreditProtocolError::Version { declared: 4 })
    );
}

fn dispatch(correlation: String) -> ControllerCreditCommand {
    ControllerCreditCommand::Credit(Box::new(CreditDispatch {
        execution_phase: 0,
        profiling: true,
        cache_bust: None,
        credit: CreditId(u64::MAX),
        x_correlation_id: correlation.into(),
        parent_correlation_id: Some(CorrelationId::from("parent-\u{1f642}")),
        conversation_index: u64::MAX - 1,
        turn_index: u32::MAX,
        is_final_turn: true,
        has_forks: true,
        dispatch_ordinal: u64::MAX - 2,
        phase_credit_index: u64::MAX - 3,
        dispatched_at: Tick(u64::MAX - 4),
        dispatched_utc_ns: Some(i64::MAX - 5),
        agentic: None,
        graph_loop: None,
    }))
}

#[test]
fn credit_v12_preserves_execution_phase_and_strict_profiling_discriminator() {
    for execution_phase in [0, 7, u32::MAX] {
        for profiling in [false, true] {
            let ControllerCreditCommand::Credit(mut value) = dispatch("phase".into()) else {
                panic!("unexpected test case")
            };
            value.execution_phase = execution_phase;
            value.profiling = profiling;
            let frame = ControllerCreditFrame::new(3, 9, ControllerCreditCommand::Credit(value));
            let bytes = frame.encode().unwrap();
            assert_eq!(decode_controller_frame(&bytes).unwrap(), frame);
            assert_eq!(&bytes[20..24], &execution_phase.to_le_bytes());
            assert_eq!(bytes[24], u8::from(profiling));
            let mut invalid_tag = bytes.clone();
            invalid_tag[24] = 2;
            assert!(decode_controller_frame(&invalid_tag).is_err());
            let mut previous = bytes;
            previous[4..6].copy_from_slice(&11_u16.to_le_bytes());
            assert!(matches!(
                decode_controller_frame(&previous),
                Err(CreditProtocolError::Version { declared: 11 })
            ));
        }
    }
}

#[test]
fn credit_v12_minimum_record_width_matches_actual_grammar_before_grant_allocation() {
    let ControllerCreditCommand::Credit(mut record) = dispatch(String::new()) else {
        panic!("unexpected test case")
    };
    record.parent_correlation_id = None;
    record.dispatched_utc_ns = None;
    let frame = ControllerCreditFrame::new(3, 0, ControllerCreditCommand::Credit(record.clone()));
    let credit_bytes = frame.encode().unwrap();
    let record_width = credit_bytes.len() - binary::FRAME_HEADER_BYTES;
    assert_eq!(
        record_width, 60,
        "execution phase and profiling plus absent extension fields form a valid minimal record"
    );
    assert_eq!(decode_controller_frame(&credit_bytes).unwrap(), frame);
    let grant = ControllerCreditFrame::new(
        3,
        1,
        ControllerCreditCommand::Grant {
            lease: crate::distributed::credit::lease::LeaseId {
                epoch: 1,
                member: 3,
                ordinal: 1,
            },
            phase: 0,
            expires_in_ns: None,
            concurrency_cap: 1,
            prefill_budget: None,
            max_retained_bytes: 1 << 20,
            records: vec![*record],
        },
    );
    let valid_grant = grant.encode().unwrap();
    assert_eq!(decode_controller_frame(&valid_grant).unwrap(), grant);
    let mut impossible_count = valid_grant;
    let count_offset = impossible_count.len() - record_width - 4;
    impossible_count[count_offset..count_offset + 4].copy_from_slice(&2_u32.to_le_bytes());
    assert!(
        decode_controller_frame(&impossible_count).is_err(),
        "two minimum records cannot fit in one record's byte budget"
    );
}

#[test]
fn grant_v12_phase_role_version_and_negative_matrix() {
    let make = |execution_phase, profiling| {
        let ControllerCreditCommand::Credit(mut record) = dispatch("grant-phase".into()) else {
            panic!("unexpected test case")
        };
        record.execution_phase = execution_phase;
        record.profiling = profiling;
        ControllerCreditFrame::new(
            3,
            9,
            ControllerCreditCommand::Grant {
                lease: crate::distributed::credit::lease::LeaseId {
                    epoch: 1,
                    member: 3,
                    ordinal: 7,
                },
                phase: execution_phase,
                expires_in_ns: None,
                concurrency_cap: 2,
                prefill_budget: None,
                max_retained_bytes: 1 << 20,
                records: vec![*record],
            },
        )
    };
    for execution_phase in [0, 7, u32::MAX] {
        for profiling in [false, true] {
            let frame = make(execution_phase, profiling);
            let bytes = frame.encode().unwrap();
            assert_eq!(&bytes[4..6], &12_u16.to_le_bytes());
            assert_eq!(bytes[19], 9, "control must exercise Grant grammar");
            assert_eq!(decode_controller_frame(&bytes).unwrap(), frame);
            let ControllerCreditCommand::Grant { records, .. } = &frame.command else {
                panic!("unexpected test case")
            };
            let record_width = ControllerCreditFrame::new(
                3,
                0,
                ControllerCreditCommand::Credit(Box::new(records[0].clone())),
            )
            .encode()
            .unwrap()
            .len()
                - binary::FRAME_HEADER_BYTES;
            let record_start = bytes.len() - record_width;
            assert_eq!(
                &bytes[record_start..record_start + 4],
                &execution_phase.to_le_bytes()
            );
            assert_eq!(bytes[record_start + 4], u8::from(profiling));
            let mut bad_role = bytes.clone();
            bad_role[record_start + 4] = 2;
            assert!(decode_controller_frame(&bad_role).is_err());
            let mut wrong_phase = bytes.clone();
            wrong_phase[record_start..record_start + 4]
                .copy_from_slice(&execution_phase.wrapping_add(1).to_le_bytes());
            assert!(matches!(
                decode_controller_frame(&wrong_phase),
                Err(CreditProtocolError::LeaseControl(_))
            ));
            for declared in [0_u16, 11, 13, u16::MAX] {
                let mut wrong_version = bytes.clone();
                wrong_version[4..6].copy_from_slice(&declared.to_le_bytes());
                assert_eq!(
                    decode_controller_frame(&wrong_version),
                    Err(CreditProtocolError::Version { declared })
                );
            }
            for end in record_start..bytes.len() {
                assert!(
                    decode_controller_frame(&bytes[..end]).is_err(),
                    "truncated Grant at {end} decoded"
                );
            }
            let mut trailing = bytes;
            trailing.push(0);
            assert!(decode_controller_frame(&trailing).is_err());
        }
    }
    for invalid in 0..6 {
        let mut frame = make(7, true);
        let ControllerCreditCommand::Grant {
            records,
            concurrency_cap,
            prefill_budget,
            max_retained_bytes,
            ..
        } = &mut frame.command
        else {
            panic!("unexpected test case")
        };
        match invalid {
            0 => records.clear(),
            1 => records.push(records[0].clone()),
            2 => records[0].execution_phase = 8,
            3 => *concurrency_cap = 0,
            4 => *prefill_budget = Some(0),
            5 => *max_retained_bytes = 0,
            _ => panic!("unexpected test case"),
        }
        assert!(frame.encode().is_err());
        // The raw helper bypasses producer validation to exercise receiver checks.
        let raw = binary::encode_controller(&frame).unwrap();
        assert!(matches!(
            decode_controller_frame(&raw),
            Err(CreditProtocolError::LeaseControl(_))
        ));
    }
    let mut foreign = make(7, true);
    let ControllerCreditCommand::Grant { lease, .. } = &mut foreign.command else {
        panic!("unexpected test case")
    };
    lease.member = 4;
    // Member is implicit in the wire frame's group, so this is an outgoing
    // authority check; no nonexistent independent member scalar is forged.
    assert!(foreign.encode().is_err());
}

fn marker_commands(
    marker: Option<aiperf_core::model::exchange::cache_bust::CacheBustMarker>,
) -> Vec<ControllerCreditCommand> {
    let ControllerCreditCommand::Credit(mut value) = dispatch("marker-source".into()) else {
        panic!("unexpected test case")
    };
    value.cache_bust = marker;
    vec![
        ControllerCreditCommand::Credit(value.clone()),
        ControllerCreditCommand::Grant {
            lease: crate::distributed::credit::lease::LeaseId {
                epoch: 1,
                member: 3,
                ordinal: 7,
            },
            phase: 0,
            expires_in_ns: None,
            concurrency_cap: 1,
            prefill_budget: None,
            max_retained_bytes: 1 << 20,
            records: vec![*value],
        },
    ]
}

#[test]
fn resolved_markers_survive_credit_grant_and_batch_for_every_target() {
    use aiperf_core::model::exchange::cache_bust::CacheBustMarker;
    use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
    let targets = [
        CacheBustTarget::None,
        CacheBustTarget::SystemPrefix,
        CacheBustTarget::SystemSuffix,
        CacheBustTarget::FirstTurnPrefix,
        CacheBustTarget::FirstTurnSuffix,
        CacheBustTarget::WarmupIsolationSystem,
        CacheBustTarget::WarmupIsolationFirstTurn,
    ];
    let markers = std::iter::once(None).chain(targets.into_iter().map(|target| {
        Some(CacheBustMarker {
            target,
            text: "\n\n[rid:012345abcdef]\t\u{1f642}\0".into(),
        })
    }));
    for marker in markers {
        let frames = marker_commands(marker)
            .into_iter()
            .enumerate()
            .map(|(sequence, command)| ControllerCreditFrame::new(3, sequence as u64, command))
            .collect::<Vec<_>>();
        for frame in &frames {
            let bytes = frame.encode().unwrap();
            assert_eq!(binary::command_len(frame).unwrap(), bytes.len());
            assert_eq!(decode_controller_frame(&bytes).unwrap(), *frame);
        }
        let restored = encode_controller_batches(&frames, budget())
            .unwrap()
            .into_iter()
            .flat_map(|bytes| decode_controller_batch(&bytes).unwrap())
            .collect::<Vec<_>>();
        assert_eq!(restored, frames);
    }
}

#[test]
fn resolved_marker_tags_lengths_utf8_and_truncations_fail_closed() {
    use aiperf_core::model::exchange::cache_bust::CacheBustMarker;
    use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
    for (unmarked, marked) in
        marker_commands(None)
            .into_iter()
            .zip(marker_commands(Some(CacheBustMarker {
                target: CacheBustTarget::SystemPrefix,
                text: "[rid:012345abcdef]\n\n".into(),
            })))
    {
        let unmarked = ControllerCreditFrame::new(3, 0, unmarked).encode().unwrap();
        let marked = ControllerCreditFrame::new(3, 0, marked).encode().unwrap();
        let option = unmarked.len() - 1;
        let mut invalid_option = unmarked;
        invalid_option[option] = 2;
        assert!(decode_controller_frame(&invalid_option).is_err());
        let mut invalid_target = marked.clone();
        invalid_target[option + 1] = 255;
        assert!(decode_controller_frame(&invalid_target).is_err());
        let mut invalid_length = marked.clone();
        invalid_length[option + 2..option + 6].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(decode_controller_frame(&invalid_length).is_err());
        let mut invalid_utf8 = marked.clone();
        invalid_utf8[option + 6] = 255;
        assert!(decode_controller_frame(&invalid_utf8).is_err());
        for end in 0..marked.len() {
            assert!(decode_controller_frame(&marked[..end]).is_err());
        }
        let mut trailing = marked;
        trailing.push(0);
        assert!(decode_controller_frame(&trailing).is_err());
    }
}

#[test]
fn marker_bytes_are_charged_to_eager_and_lease_custody_limits() {
    use aiperf_core::model::exchange::cache_bust::CacheBustMarker;
    use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
    let marker = CacheBustMarker {
        target: CacheBustTarget::SystemPrefix,
        text: "[rid:012345abcdef]\n\n".into(),
    };
    let unmarked = marker_commands(None);
    let marked = marker_commands(Some(marker.clone()));
    let ControllerCreditCommand::Credit(before) = &unmarked[0] else {
        panic!("unexpected test case")
    };
    let ControllerCreditCommand::Credit(after) = &marked[0] else {
        panic!("unexpected test case")
    };
    assert_eq!(
        crate::distributed::credit::lease::retained_entry_bytes(after)
            - crate::distributed::credit::lease::retained_entry_bytes(before),
        marker.text.len()
    );
    for (before, after) in unmarked.into_iter().zip(marked) {
        let before = ControllerCreditFrame::new(3, 0, before);
        let after = ControllerCreditFrame::new(3, 0, after);
        let size = binary::command_len(&after).unwrap();
        assert_eq!(
            size - binary::command_len(&before).unwrap(),
            5 + marker.text.len()
        );
        let batch_size = size + binary::BATCH_HEADER_BYTES + 4;
        let fits = EagerBudget::with_ceiling(batch_size, 0, 0, 1).unwrap();
        assert_eq!(
            encode_controller_batches(std::slice::from_ref(&after), fits).unwrap()[0].len(),
            batch_size
        );
        let too_small = EagerBudget::with_ceiling(batch_size - 1, 0, 0, 1).unwrap();
        assert!(encode_controller_batches(std::slice::from_ref(&after), too_small).is_err());
        assert!(encode_controller_batches(std::slice::from_ref(&before), too_small).is_ok());
    }
    let huge = marker_commands(Some(CacheBustMarker {
        target: CacheBustTarget::SystemPrefix,
        text: "x".repeat(MAX_CREDIT_FRAME_BYTES).into(),
    }));
    for command in huge {
        assert!(ControllerCreditFrame::new(3, 0, command).encode().is_err());
    }
}

fn sample(index: usize) -> AdaptiveRequestSample {
    AdaptiveRequestSample {
        request_latency_ns: index as i64,
        ttft_ns: (index & 1 != 0).then_some(index as i64),
        inter_token_latency_ns: (index & 2 != 0).then_some(index as f64 / 2.0),
        output_sequence_length: (index & 4 != 0).then_some(index as u32),
    }
}

fn report(count: usize) -> AdaptiveWindowReport {
    AdaptiveWindowReport {
        worker: worker_group_worker_id(2),
        phase: u32::MAX,
        successful_requests: (0..count).map(sample).collect(),
        errors: u32::MAX,
        cancelled: u32::MAX - 1,
        start_ns: i64::MIN,
        end_ns: i64::MAX,
    }
}

#[test]
fn every_dispatch_field_and_optional_flag_survives_fixed_width_wire() {
    for parent in [false, true] {
        for final_turn in [false, true] {
            for forks in [false, true] {
                let ControllerCreditCommand::Credit(mut value) =
                    dispatch("session-\u{0}-\u{1f642}".into())
                else {
                    panic!("unexpected test case")
                };
                if !parent {
                    value.parent_correlation_id = None;
                }
                value.is_final_turn = final_turn;
                value.has_forks = forks;
                let frame = ControllerCreditFrame::new(
                    u32::MAX,
                    u64::MAX,
                    ControllerCreditCommand::Credit(value),
                );
                let encoded = frame.encode().unwrap();
                assert_eq!(&encoded[..7], b"ACRD\x0c\x00\x01");
                assert_eq!(&encoded[7..11], &u32::MAX.to_le_bytes());
                assert_eq!(&encoded[11..19], &u64::MAX.to_le_bytes());
                assert_eq!(decode_controller_frame(&encoded).unwrap(), frame);
            }
        }
    }
    let frame = WorkerGroupCreditFrame::new(
        2,
        u64::MAX,
        WorkerGroupCreditEvent::AdaptiveWindow(Box::new(report(8))),
    );
    assert_eq!(
        decode_worker_group_frame(&frame.encode().unwrap()).unwrap(),
        frame
    );
}

#[test]
fn all_variants_reject_every_truncation_and_trailing_byte() {
    for command in tests::commands() {
        let frame = ControllerCreditFrame::new(3, 0, command);
        let bytes = frame.encode().unwrap();
        for end in 0..bytes.len() {
            assert!(
                decode_controller_frame(&bytes[..end]).is_err(),
                "controller prefix {end}"
            );
        }
        let mut trailing = bytes;
        trailing.push(0);
        assert!(decode_controller_frame(&trailing).is_err());
    }
    for event in tests::events() {
        let frame = WorkerGroupCreditFrame::new(2, 0, event);
        let bytes = frame.encode().unwrap();
        for end in 0..bytes.len() {
            assert!(
                decode_worker_group_frame(&bytes[..end]).is_err(),
                "event prefix {end}"
            );
        }
        let mut trailing = bytes;
        trailing.push(0);
        assert!(decode_worker_group_frame(&trailing).is_err());
    }
}

#[test]
fn unknown_version_direction_variant_and_nested_tags_are_rejected() {
    let command = ControllerCreditFrame::new(0, 0, dispatch("x".into()))
        .encode()
        .unwrap();
    for declared in [0_u16, 1, 2, 3, 4, 5, 6, u16::MAX] {
        let mut bytes = command[..6].to_vec();
        bytes[4..6].copy_from_slice(&declared.to_le_bytes());
        assert_eq!(
            decode_controller_frame(&bytes),
            Err(CreditProtocolError::Version { declared })
        );
    }
    for position in [0, 6, 19] {
        let mut bytes = command.clone();
        bytes[position] = 255;
        assert!(decode_controller_frame(&bytes).is_err());
    }
    let mut boolean = command.clone();
    // Parent option tag follows credit id + correlation length + one byte.
    boolean[20 + 4 + 1 + 8 + 4 + 1] = 2;
    assert!(decode_controller_frame(&boolean).is_err());
    let mut shutdown = ControllerCreditFrame::new(
        0,
        0,
        ControllerCreditCommand::Shutdown {
            reason: ShutdownReason::Cancelled,
        },
    )
    .encode()
    .unwrap();
    shutdown[20] = 255;
    assert!(decode_controller_frame(&shutdown).is_err());
    for event in tests::events() {
        let mut bytes = WorkerGroupCreditFrame::new(2, 0, event).encode().unwrap();
        bytes[19] = 255;
        assert!(decode_worker_group_frame(&bytes).is_err());
    }
    let mut returned = WorkerGroupCreditFrame::new(
        2,
        0,
        WorkerGroupCreditEvent::Return(aiperf_workloads::routing::events::CreditReturnEvent {
            worker: worker_group_worker_id(2),
            credit: CreditId(1),
            kind: aiperf_workloads::routing::events::CreditReturnKind::Normal,
            at: Tick(2),
            context_overflow: false,
            completion_error: aiperf_workloads::routing::events::CompletionEvidence::Unreported,
            end_conversation_on_truncation: false,
        }),
    )
    .encode()
    .unwrap();
    returned[20 + 4 + worker_group_worker_id(2).as_str().len() + 8] = 255;
    assert!(decode_worker_group_frame(&returned).is_err());
    let mut optional = WorkerGroupCreditFrame::new(
        2,
        0,
        WorkerGroupCreditEvent::AdaptiveWindow(Box::new(report(1))),
    )
    .encode()
    .unwrap();
    let sample_start = 20 + 4 + worker_group_worker_id(2).as_str().len() + 32;
    optional[sample_start + 8] = 2;
    assert!(decode_worker_group_frame(&optional).is_err());
}

#[test]
fn hostile_string_vector_and_sample_lengths_are_rejected_before_reserve() {
    let mut command = ControllerCreditFrame::new(0, 0, dispatch("x".into()))
        .encode()
        .unwrap();
    // Header20 + execution_phase4 + profiling1 + credit8 precede the string.
    assert_eq!(&command[33..37], &1_u32.to_le_bytes());
    command[33..37].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(decode_controller_frame(&command).is_err());
    let mut utf8 = ControllerCreditFrame::new(0, 0, dispatch("x".into()))
        .encode()
        .unwrap();
    assert_eq!(utf8[37], b'x');
    utf8[37] = 255;
    assert!(decode_controller_frame(&utf8).is_err());
    let mut cancel = ControllerCreditFrame::new(
        0,
        0,
        ControllerCreditCommand::Cancel {
            credits: vec![],
            at: Tick(0),
        },
    )
    .encode()
    .unwrap();
    cancel[28..32].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(decode_controller_frame(&cancel).is_err());
    let mut event = WorkerGroupCreditFrame::new(
        2,
        0,
        WorkerGroupCreditEvent::AdaptiveWindow(Box::new(report(1))),
    )
    .encode()
    .unwrap();
    event[20..24].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(decode_worker_group_frame(&event).is_err());
    let mut samples = WorkerGroupCreditFrame::new(
        2,
        0,
        WorkerGroupCreditEvent::AdaptiveWindow(Box::new(report(1))),
    )
    .encode()
    .unwrap();
    let count_offset = 20 + 4 + worker_group_worker_id(2).as_str().len() + 28;
    samples[count_offset..count_offset + 4].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(decode_worker_group_frame(&samples).is_err());
    // A claimed sample count can fit the input-byte lower bound but still exceed
    // the established logical cap. It is rejected before Vec::with_capacity.
    let mut capped = WorkerGroupCreditFrame::new(
        2,
        0,
        WorkerGroupCreditEvent::AdaptiveWindow(Box::new(report(0))),
    )
    .encode()
    .unwrap();
    capped[count_offset..count_offset + 4]
        .copy_from_slice(&((MAX_ADAPTIVE_WINDOW_SAMPLES + 1) as u32).to_le_bytes());
    capped.resize(capped.len() + (MAX_ADAPTIVE_WINDOW_SAMPLES + 1) * 11, 0);
    assert!(matches!(
        decode_worker_group_frame(&capped),
        Err(CreditProtocolError::AdaptiveWindow(_))
    ));
}

#[test]
fn thirty_three_thousand_cancel_ids_split_without_empty_or_reordered_chunks() {
    let credits = (0..33_000).map(CreditId).collect::<Vec<_>>();
    let command = ControllerCreditCommand::Cancel {
        credits: credits.clone(),
        at: Tick(u64::MAX),
    };
    assert!(
        ControllerCreditFrame::new(2, 0, command.clone())
            .encode()
            .is_err()
    );
    for budget in [budget(), EagerBudget::new(4096, 64, 2).unwrap()] {
        let split = split_controller_command(&command, budget).unwrap();
        assert!(split.len() > 1);
        let mut restored = Vec::new();
        for piece in split {
            let ControllerCreditCommand::Cancel { credits, at } = piece else {
                panic!("not cancel")
            };
            assert!(!credits.is_empty());
            assert_eq!(at, Tick(u64::MAX));
            restored.extend(credits);
        }
        assert_eq!(restored, credits);
        let frames = split_controller_command(&command, budget)
            .unwrap()
            .into_iter()
            .enumerate()
            .map(|(seq, command)| ControllerCreditFrame::new(3, seq as u64, command))
            .collect::<Vec<_>>();
        let mut decoded = Vec::new();
        for bytes in encode_controller_batches(&frames, budget).unwrap() {
            assert!(bytes.len() <= budget.payload_limit());
            decoded.extend(decode_controller_batch(&bytes).unwrap());
        }
        assert_eq!(decoded, frames);
    }
    let all = ControllerCreditCommand::Cancel {
        credits: vec![],
        at: Tick(3),
    };
    assert_eq!(split_controller_command(&all, budget()).unwrap(), vec![all]);
}

#[test]
fn variable_optional_samples_preserve_order_windows_and_counts_exactly_once() {
    for count in [0, 1, 8, MAX_ADAPTIVE_WINDOW_SAMPLES] {
        let original = report(count);
        for budget in [budget(), EagerBudget::with_ceiling(256, 16, 32, 1).unwrap()] {
            let split = split_worker_group_event(
                &WorkerGroupCreditEvent::AdaptiveWindow(Box::new(original.clone())),
                budget,
            )
            .unwrap();
            assert!(!split.is_empty());
            let mut restored = Vec::new();
            for (index, event) in split.iter().enumerate() {
                let WorkerGroupCreditEvent::AdaptiveWindow(chunk) = event else {
                    panic!("not report")
                };
                assert_eq!(chunk.worker, original.worker);
                assert_eq!(chunk.phase, original.phase);
                assert_eq!(chunk.start_ns, original.start_ns);
                assert_eq!(chunk.end_ns, original.end_ns);
                assert_eq!(chunk.errors, if index == 0 { original.errors } else { 0 });
                assert_eq!(
                    chunk.cancelled,
                    if index == 0 { original.cancelled } else { 0 }
                );
                if count != 0 {
                    assert!(!chunk.successful_requests.is_empty());
                }
                restored.extend_from_slice(&chunk.successful_requests);
            }
            assert_eq!(restored, original.successful_requests);
            let frames = split
                .into_iter()
                .enumerate()
                .map(|(seq, event)| WorkerGroupCreditFrame::new(2, seq as u64, event))
                .collect::<Vec<_>>();
            let mut restored = Vec::new();
            for bytes in encode_worker_group_batches(&frames, budget).unwrap() {
                assert!(bytes.len() <= budget.payload_limit());
                restored.extend(decode_worker_group_batch(&bytes).unwrap());
            }
            assert_eq!(restored, frames);
        }
    }
}

#[test]
fn every_unsplit_variant_and_mixed_batch_survives_coalescing() {
    let commands = tests::commands();
    for command in &commands {
        assert_eq!(
            split_controller_command(command, budget()).unwrap(),
            vec![command.clone()]
        );
    }
    let frames = commands
        .into_iter()
        .enumerate()
        .map(|(seq, command)| ControllerCreditFrame::new(3, seq as u64, command))
        .collect::<Vec<_>>();
    let batches = encode_controller_batches(&frames, budget()).unwrap();
    assert_eq!(batches.len(), 1);
    assert_eq!(decode_controller_batch(&batches[0]).unwrap(), frames);
    let events = tests::events();
    for event in &events {
        assert_eq!(
            split_worker_group_event(event, budget()).unwrap(),
            vec![event.clone()]
        );
    }
    let frames = events
        .into_iter()
        .enumerate()
        .map(|(seq, event)| WorkerGroupCreditFrame::new(2, seq as u64, event))
        .collect::<Vec<_>>();
    let batches = encode_worker_group_batches(&frames, budget()).unwrap();
    assert_eq!(batches.len(), 1);
    assert_eq!(decode_worker_group_batch(&batches[0]).unwrap(), frames);
}

#[test]
fn exact_complete_message_boundary_and_signed_expansion_are_accounted() {
    // A command batch containing two cancel ids is 11+4+20+8+4+16 = 63 bytes.
    let budget = EagerBudget::with_ceiling(63 + 9 + 32, 9, 32, 1).unwrap();
    let command = ControllerCreditCommand::Cancel {
        credits: vec![CreditId(1), CreditId(2)],
        at: Tick(3),
    };
    let pieces = split_controller_command(&command, budget).unwrap();
    assert_eq!(pieces.len(), 1);
    let frames = vec![ControllerCreditFrame::new(0, 0, pieces[0].clone())];
    let bytes = encode_controller_batches(&frames, budget)
        .unwrap()
        .remove(0);
    assert_eq!(bytes.len(), budget.payload_limit());
    assert_eq!(bytes.len() + 9 + 32, 104);
    let tighter = EagerBudget::with_ceiling(103, 9, 32, 1).unwrap();
    assert_eq!(
        split_controller_command(&command, tighter).unwrap().len(),
        2
    );
    let signed = EagerBudget::with_ceiling(63 * 2 + 9 + 32, 9, 32, 2).unwrap();
    assert_eq!(signed.payload_limit(), 63);
    assert_eq!(
        encode_controller_batches(&frames, signed).unwrap()[0].len() * 2 + 9 + 32,
        167
    );
    for args in [(usize::MAX, 0, 1), (1, usize::MAX, 1), (0, 0, 0)] {
        assert!(EagerBudget::new(args.0, args.1, args.2).is_err());
    }
    assert!(EagerBudget::with_ceiling(CREDIT_EAGER_CEILING + 1, 0, 0, 1).is_err());
}

#[test]
fn exact_adaptive_and_coalesced_mixed_batch_boundaries_are_enforced() {
    let event = WorkerGroupCreditEvent::AdaptiveWindow(Box::new(report(2)));
    let frame = WorkerGroupCreditFrame::new(2, 0, event.clone());
    let payload_bytes = frame.encode().unwrap().len() + binary::BATCH_HEADER_BYTES + 4;
    let exact = EagerBudget::with_ceiling(payload_bytes, 0, 0, 1).unwrap();
    assert_eq!(
        split_worker_group_event(&event, exact).unwrap(),
        vec![event.clone()]
    );
    assert_eq!(
        encode_worker_group_batches(&[frame], exact).unwrap()[0].len(),
        payload_bytes
    );
    let tighter = EagerBudget::with_ceiling(payload_bytes - 1, 0, 0, 1).unwrap();
    assert_eq!(split_worker_group_event(&event, tighter).unwrap().len(), 2);
    let commands = vec![
        ControllerCreditFrame::new(2, 10, ControllerCreditCommand::Ping { at: Tick(7) }),
        ControllerCreditFrame::new(2, 11, ControllerCreditCommand::PhaseComplete { phase: 8 }),
    ];
    let payload_bytes = binary::BATCH_HEADER_BYTES
        + commands
            .iter()
            .map(|frame| 4 + frame.encode().unwrap().len())
            .sum::<usize>();
    let exact = EagerBudget::with_ceiling(payload_bytes, 0, 0, 1).unwrap();
    let bytes = encode_controller_batches(&commands, exact).unwrap();
    assert_eq!(bytes.len(), 1);
    assert_eq!(bytes[0].len(), payload_bytes);
    assert_eq!(decode_controller_batch(&bytes[0]).unwrap(), commands);
    let tighter = EagerBudget::with_ceiling(payload_bytes - 1, 0, 0, 1).unwrap();
    assert_eq!(
        encode_controller_batches(&commands, tighter).unwrap().len(),
        2
    );
}

#[test]
fn correlation_strings_use_the_exact_eager_budget_not_an_arbitrary_string_cap() {
    let mut command = dispatch(String::new());
    let base = binary::command_len(&ControllerCreditFrame::new(0, 0, command.clone())).unwrap();
    let budget = EagerBudget::new(0, 0, 1).unwrap();
    let correlation_len = budget.payload_limit() - binary::BATCH_HEADER_BYTES - 4 - base;
    let ControllerCreditCommand::Credit(value) = &mut command else {
        panic!("unexpected test case")
    };
    value.x_correlation_id = "x".repeat(correlation_len).into();
    let pieces = split_controller_command(&command, budget).unwrap();
    let encoded = encode_controller_batches(
        &[ControllerCreditFrame::new(0, 0, pieces[0].clone())],
        budget,
    )
    .unwrap();
    assert_eq!(encoded[0].len(), budget.payload_limit());
    let ControllerCreditCommand::Credit(value) = &mut command else {
        panic!("unexpected test case")
    };
    value.x_correlation_id = "x".repeat(correlation_len + 1).into();
    assert!(split_controller_command(&command, budget).is_err());
    let ControllerCreditCommand::Credit(value) = &mut command else {
        panic!("unexpected test case")
    };
    value.parent_correlation_id = Some("p".repeat(MAX_CREDIT_FRAME_BYTES).into());
    assert!(ControllerCreditFrame::new(0, 0, command).encode().is_err());
}

#[test]
fn malformed_late_batch_items_never_return_a_valid_partial_prefix() {
    let commands = tests::commands()
        .into_iter()
        .enumerate()
        .map(|(seq, command)| ControllerCreditFrame::new(3, seq as u64, command))
        .collect::<Vec<_>>();
    let valid = encode_controller_batches(&commands, budget())
        .unwrap()
        .remove(0);
    for end in 0..valid.len() {
        assert!(decode_controller_batch(&valid[..end]).is_err());
    }
    let mut late = valid.clone();
    let first_len = commands[0].encode().unwrap().len();
    let second_start = binary::BATCH_HEADER_BYTES + 4 + first_len + 4;
    late[second_start + 19] = 255;
    assert!(decode_controller_batch(&late).is_err());
    let mut late_version = valid.clone();
    late_version[second_start + 4] = 255;
    assert!(decode_controller_batch(&late_version).is_err());
    let mut mixed_target = valid.clone();
    mixed_target[second_start + 7] = 4;
    assert!(decode_controller_batch(&mixed_target).is_err());
    let mut gap = valid.clone();
    gap[second_start + 11] = 3;
    assert!(decode_controller_batch(&gap).is_err());
    let mut trailing = valid.clone();
    trailing.push(0);
    assert!(decode_controller_batch(&trailing).is_err());
    let mut count = valid.clone();
    count[7..11].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(decode_controller_batch(&count).is_err());
    let mut length = valid;
    length[11..15].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(decode_controller_batch(&length).is_err());
    let events = tests::events()
        .into_iter()
        .enumerate()
        .map(|(seq, event)| WorkerGroupCreditFrame::new(2, seq as u64, event))
        .collect::<Vec<_>>();
    let valid = encode_worker_group_batches(&events, budget())
        .unwrap()
        .remove(0);
    for end in 0..valid.len() {
        assert!(decode_worker_group_batch(&valid[..end]).is_err());
    }
    let mut late = valid.clone();
    let second_start = binary::BATCH_HEADER_BYTES + 4 + events[0].encode().unwrap().len() + 4;
    late[second_start + 19] = 255;
    assert!(decode_worker_group_batch(&late).is_err());
    let mut trailing = valid;
    trailing.push(0);
    assert!(decode_worker_group_batch(&trailing).is_err());
}

#[test]
fn batch_encode_rejects_mixed_targets_gaps_invalid_late_frame_and_empty_decode() {
    let first = ControllerCreditFrame::new(0, 0, ControllerCreditCommand::Ping { at: Tick(1) });
    for second in [
        ControllerCreditFrame::new(1, 1, ControllerCreditCommand::Ping { at: Tick(1) }),
        ControllerCreditFrame::new(0, 2, ControllerCreditCommand::Ping { at: Tick(1) }),
        ControllerCreditFrame::new(
            0,
            1,
            ControllerCreditCommand::GraphPrefillTarget {
                phase: 0,
                generation: 1,
                limit: 0,
            },
        ),
    ] {
        assert!(encode_controller_batches(&[first.clone(), second], budget()).is_err());
    }
    let max =
        ControllerCreditFrame::new(0, u64::MAX, ControllerCreditCommand::Ping { at: Tick(1) });
    assert!(encode_controller_batches(&[max, first], budget()).is_err());
    assert!(encode_controller_batches(&[], budget()).unwrap().is_empty());
    assert!(
        encode_worker_group_batches(&[], budget())
            .unwrap()
            .is_empty()
    );
    assert!(decode_controller_batch(b"ACRD\x03\x00\x03\x00\x00\x00\x00").is_err());
    assert!(decode_worker_group_batch(b"ACRD\x03\x00\x04\x00\x00\x00\x00").is_err());
}

fn agentic_node() -> aiperf_workloads::scheduling::credit_work::agentic::AgenticTurnIdentity {
    aiperf_workloads::scheduling::credit_work::agentic::AgenticTurnIdentity {
        request_uuid: uuid::Uuid::from_u128(0x0123_4567_89ab_cdef_0123_4567_89ab_cdef),
        template_id: "trace-\u{1f642}::agent-1".into(),
        session_id: "session-1".into(),
        request_correlation_id: "request-1".into(),
        turn_index: 2,
        num_turns: 5,
        max_output_tokens: 1,
        input_length: 4_096,
        session_values: vec![(1, b"0123456789ab".to_vec()), (9, Vec::new())],
        agent_depth: 2,
        is_spawn: true,
        parent_correlation_id: Some("parent-session".into()),
        root_correlation_id: Some("root-instance".into()),
        cache_bust_marker: Some("\n\n[rid:012345abcdef]".into()),
        cache_bust_target: Some("system_prefix".into()),
        phase_index: 3,
        body_digest: [0xab; 32],
        outside_slice: false,
        slice_lane: Some(7),
        output_token_limit_override: std::num::NonZeroU32::new(1),
    }
}

#[test]
fn an_agentic_node_credit_round_trips_every_identity_field() {
    let ControllerCreditCommand::Credit(mut value) = dispatch("node-routing-key".into()) else {
        panic!("unexpected test case")
    };
    value.agentic = Some(Box::new(agentic_node()));
    let frame = ControllerCreditFrame::new(3, 11, ControllerCreditCommand::Credit(value));
    let bytes = frame.encode().unwrap();
    assert_eq!(decode_controller_frame(&bytes).unwrap(), frame);
    // A scheduled credit decodes with no node identity: the absent tag is
    // explicit, so nothing defaults a scheduled credit into an agentic one.
    let scheduled = ControllerCreditFrame::new(3, 12, dispatch("scheduled".into()));
    let decoded = decode_controller_frame(&scheduled.encode().unwrap()).unwrap();
    let ControllerCreditCommand::Credit(decoded) = decoded.command else {
        panic!("unexpected test case")
    };
    assert!(decoded.agentic.is_none());
}

/// Version 10: the loop-slice marks and the generation limit override cross
/// the wire in every combination the controller's driver can stamp, each
/// decoding to exactly what was encoded (the absent tags are explicit, so an
/// unmarked node never decodes as a measured or primed one).
#[test]
fn agentic_node_loop_slice_marks_and_primer_override_round_trip() {
    let one = std::num::NonZeroU32::new(1);
    let cases = [
        (false, None, None),
        (true, None, None),
        (false, Some(0), None),
        (false, Some(u32::MAX), None),
        (false, None, one),
        (false, None, std::num::NonZeroU32::new(u32::MAX)),
        (true, None, one),
    ];
    for (outside_slice, slice_lane, output_token_limit_override) in cases {
        let ControllerCreditCommand::Credit(mut value) = dispatch("loop-node".into()) else {
            panic!("unexpected test case")
        };
        let node = aiperf_workloads::scheduling::credit_work::agentic::AgenticTurnIdentity {
            outside_slice,
            slice_lane,
            output_token_limit_override,
            ..agentic_node()
        };
        value.agentic = Some(Box::new(node.clone()));
        let frame = ControllerCreditFrame::new(3, 21, ControllerCreditCommand::Credit(value));
        let decoded = decode_controller_frame(&frame.encode().unwrap()).unwrap();
        assert_eq!(decoded, frame);
        let ControllerCreditCommand::Credit(decoded) = decoded.command else {
            panic!("unexpected test case")
        };
        let decoded = decoded.agentic.expect("node identity");
        assert_eq!(
            (
                decoded.outside_slice,
                decoded.slice_lane,
                decoded.output_token_limit_override
            ),
            (outside_slice, slice_lane, output_token_limit_override)
        );
    }
}

/// The node's version-10 tail is positional and strict: a zero override, an
/// unknown boolean/optional tag, or a truncated tail is refused, and so is a
/// node whose marks contradict each other.
#[test]
fn a_malformed_loop_slice_tail_is_refused_by_the_decoder() {
    let encode = |node| {
        let ControllerCreditCommand::Credit(mut value) = dispatch("loop-node".into()) else {
            panic!("unexpected test case")
        };
        value.agentic = Some(Box::new(node));
        ControllerCreditFrame::new(3, 22, ControllerCreditCommand::Credit(value))
            .encode()
            .unwrap()
    };
    // The tail is the last bytes of the node: outside_slice (1),
    // slice_lane (1 + 4) and the override (1 + 4), followed by the frame's
    // version-11 absent graph loop tag (1).
    let valid = encode(agentic_node());
    let tail = valid.len() - 12;
    assert_eq!(&valid[tail..], &[0, 1, 7, 0, 0, 0, 1, 1, 0, 0, 0, 0]);
    let mut zero_override = valid.clone();
    zero_override[valid.len() - 5] = 0;
    assert!(decode_controller_frame(&zero_override).is_err());
    let mut bad_bool = valid.clone();
    bad_bool[tail] = 2;
    assert!(decode_controller_frame(&bad_bool).is_err());
    let mut bad_tag = valid.clone();
    bad_tag[tail + 1] = 2;
    assert!(decode_controller_frame(&bad_tag).is_err());
    // A v9-shaped node (no tail) under a v10 header is truncated, not
    // defaulted to an unmarked node.
    assert!(decode_controller_frame(&valid[..tail]).is_err());
    let contradictory = encode(
        aiperf_workloads::scheduling::credit_work::agentic::AgenticTurnIdentity {
            outside_slice: true,
            slice_lane: Some(1),
            ..agentic_node()
        },
    );
    assert!(decode_controller_frame(&contradictory).is_err());
}

#[test]
fn an_agentic_node_that_violates_its_static_bounds_is_refused_by_the_decoder() {
    for node in [
        // Turn outside its template.
        aiperf_workloads::scheduling::credit_work::agentic::AgenticTurnIdentity {
            turn_index: 5,
            ..agentic_node()
        },
        // Session values out of key order.
        aiperf_workloads::scheduling::credit_work::agentic::AgenticTurnIdentity {
            session_values: vec![(9, Vec::new()), (1, Vec::new())],
            ..agentic_node()
        },
        // More session values than one node may rebind.
        aiperf_workloads::scheduling::credit_work::agentic::AgenticTurnIdentity {
            session_values: (0
                ..=aiperf_workloads::scheduling::credit_work::agentic::MAX_AGENTIC_SESSION_VALUES
                    as u32)
                .map(|key| (key, Vec::new()))
                .collect(),
            ..agentic_node()
        },
    ] {
        let ControllerCreditCommand::Credit(mut value) = dispatch("hostile".into()) else {
            panic!("unexpected test case")
        };
        value.agentic = Some(Box::new(node));
        // The encoder is not the gate: write the frame, then prove the strict
        // decoder refuses it before any worker could rebuild from it.
        let bytes = ControllerCreditFrame::new(3, 13, ControllerCreditCommand::Credit(value))
            .encode()
            .unwrap();
        assert!(decode_controller_frame(&bytes).is_err());
    }
}

#[test]
fn a_return_carries_its_terminal_detail() {
    for context_overflow in [false, true] {
        for end_conversation_on_truncation in [false, true] {
            let frame = WorkerGroupCreditFrame::new(
                1,
                4,
                WorkerGroupCreditEvent::Return(
                    aiperf_workloads::routing::events::CreditReturnEvent {
                        worker: worker_group_worker_id(1),
                        credit: CreditId(42),
                        kind: aiperf_workloads::routing::events::CreditReturnKind::Failed,
                        at: Tick(9),
                        context_overflow,
                        completion_error: if context_overflow {
                            aiperf_workloads::routing::events::CompletionEvidence::Present
                        } else {
                            aiperf_workloads::routing::events::CompletionEvidence::Unknown
                        },
                        end_conversation_on_truncation,
                    },
                ),
            );
            let decoded = decode_worker_group_frame(&frame.encode().unwrap()).unwrap();
            assert_eq!(decoded, frame);
        }
    }
}

fn graph_loop_instance(
    kind: aiperf_workloads::scheduling::credit_work::graph_loop::GraphLoopInstanceKind,
) -> aiperf_workloads::scheduling::credit_work::graph_loop::GraphLoopInstance {
    aiperf_workloads::scheduling::credit_work::graph_loop::GraphLoopInstance {
        lane: 5,
        kind,
        loop_digest: [0xcd; 32],
    }
}

/// Version 11: every shape of graph loop lane instance the controller's lane
/// driver names crosses the wire unchanged, and an ordinary graph credit
/// decodes with none (the absent tag is explicit).
#[test]
fn a_graph_loop_lane_instance_round_trips_every_kind() {
    use aiperf_workloads::scheduling::credit_work::graph_loop::GraphLoopInstanceKind;
    for kind in [
        GraphLoopInstanceKind::Primer,
        GraphLoopInstanceKind::Replay {
            advances: 0,
            continues_primer: Some(u64::MAX),
        },
        GraphLoopInstanceKind::Replay {
            advances: 0,
            continues_primer: None,
        },
        GraphLoopInstanceKind::Replay {
            advances: u64::MAX,
            continues_primer: None,
        },
    ] {
        let ControllerCreditCommand::Credit(mut value) = dispatch("graph-loop-lane".into()) else {
            panic!("unexpected test case")
        };
        value.graph_loop = Some(graph_loop_instance(kind));
        let frame = ControllerCreditFrame::new(1, 31, ControllerCreditCommand::Credit(value));
        let decoded = decode_controller_frame(&frame.encode().unwrap()).unwrap();
        assert_eq!(decoded, frame);
        let ControllerCreditCommand::Credit(decoded) = decoded.command else {
            panic!("unexpected test case")
        };
        assert_eq!(decoded.graph_loop, Some(graph_loop_instance(kind)));
    }
    let ordinary = ControllerCreditFrame::new(1, 32, dispatch("graph".into()));
    let ControllerCreditCommand::Credit(decoded) =
        decode_controller_frame(&ordinary.encode().unwrap())
            .unwrap()
            .command
    else {
        panic!("unexpected test case")
    };
    assert!(decoded.graph_loop.is_none());
}

/// The instance is positional and strict: an unknown kind tag, a later replay
/// that claims to continue a primer, or a truncated digest is refused rather
/// than decoded as some other lane instance.
#[test]
fn a_malformed_graph_loop_lane_instance_is_refused_by_the_decoder() {
    use aiperf_workloads::scheduling::credit_work::graph_loop::GraphLoopInstanceKind;
    let encode = |instance| {
        let ControllerCreditCommand::Credit(mut value) = dispatch("graph-loop-lane".into()) else {
            panic!("unexpected test case")
        };
        value.graph_loop = Some(instance);
        ControllerCreditFrame::new(1, 33, ControllerCreditCommand::Credit(value))
            .encode()
            .unwrap()
    };
    // The instance closes the frame: present tag (1), lane (4), kind (1),
    // then the 32-byte digest.
    let valid = encode(graph_loop_instance(GraphLoopInstanceKind::Primer));
    let kind = valid.len() - 33;
    assert_eq!(&valid[kind - 5..kind], &[1, 5, 0, 0, 0]);
    assert_eq!(valid[kind], 0);
    let mut unknown = valid.clone();
    unknown[kind] = 2;
    assert!(decode_controller_frame(&unknown).is_err());
    assert!(decode_controller_frame(&valid[..valid.len() - 1]).is_err());
    let mut contradictory = graph_loop_instance(GraphLoopInstanceKind::Replay {
        advances: 3,
        continues_primer: Some(0),
    });
    assert!(decode_controller_frame(&encode(contradictory)).is_err());
    contradictory.kind = GraphLoopInstanceKind::Replay {
        advances: 0,
        continues_primer: Some(0),
    };
    assert!(decode_controller_frame(&encode(contradictory)).is_ok());
}

/// The loop finish command and the slice report round-trip, and a report
/// framed for another worker group's identity is refused.
#[test]
fn graph_loop_finish_and_slice_report_round_trip() {
    let finish = ControllerCreditFrame::new(
        2,
        41,
        ControllerCreditCommand::FinishGraphLoop { phase: u32::MAX },
    );
    let bytes = finish.encode().unwrap();
    assert_eq!(&bytes[..7], b"ACRD\x0c\x00\x01");
    assert_eq!(decode_controller_frame(&bytes).unwrap(), finish);

    let report = WorkerGroupCreditFrame::new(
        2,
        42,
        WorkerGroupCreditEvent::GraphLoopSlicePassed {
            worker: worker_group_worker_id(2),
            phase: 7,
            lane: u32::MAX,
            at: Tick(u64::MAX),
        },
    );
    assert_eq!(
        decode_worker_group_frame(&report.encode().unwrap()).unwrap(),
        report
    );
    let mut foreign = report.clone();
    foreign.worker_group_id = 3;
    assert!(decode_worker_group_frame(&binary::encode_worker(&foreign).unwrap()).is_err());
}
