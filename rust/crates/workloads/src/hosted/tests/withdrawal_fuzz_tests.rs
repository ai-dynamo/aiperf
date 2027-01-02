// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Seeded batches exercise real future-drop withdrawal before any engine admission.

use crate::hosted::*;
use std::{
    collections::{BTreeMap, BTreeSet},
    future::Future,
    sync::Arc,
    task::Poll,
};

fn request(id: RequestId, seed: u64) -> SubmitRequest {
    SubmitRequest {
        ready_at: SimInstant::from_nanos(0),
        id,
        model: ModelKey::new("model"),
        prompt: PromptProgram {
            ids: Arc::from([11, 12]),
            provenance: PromptProvenance {
                identity: PromptIdentity::Authored,
                authored_prefix_tokens: 2,
                source: PromptSource::Synthetic { seed },
            },
        },
        max_output_tokens: 0,
        is_prewarm: false,
        output_plan: None,
        media: Arc::from([]),
        session: None,
        cache_salt: None,
        hints: RequestHints::default(),
    }
}

fn terminal(id: RequestId, arrival: i64, now: i64, status: TerminalStatus) -> Observation {
    Observation::Terminal {
        id,
        at: SimInstant::from_nanos(now),
        status,
        echo: TerminalEcho {
            arrival: SimInstant::from_nanos(arrival),
            input_tokens: 2,
        },
        usage: Usage {
            cached_tokens: Some(1),
        },
        cause: (status == TerminalStatus::Rejected).then_some(RejectionCause::KvCapacity),
    }
}

#[derive(Clone, Copy, Debug)]
enum TerminalFault {
    ConflictingCauseAndCache,
    TokenAfterTerminal,
    AdmissionAfterTerminal,
}

#[test]
fn withdrawal_fuzz_never_admits_a_withdrawn_id() {
    for seed in 1_u64..=64 {
        run_batches(seed, None);
    }
}

#[test]
fn withdrawal_fuzz_rejects_second_terminal_and_conflicting_cause_and_cache() {
    for seed in 1_u64..=16 {
        run_batches(seed, Some(TerminalFault::ConflictingCauseAndCache));
    }
}

#[test]
fn withdrawal_fuzz_rejects_token_after_terminal() {
    for seed in 1_u64..=16 {
        run_batches(seed, Some(TerminalFault::TokenAfterTerminal));
    }
}

#[test]
fn withdrawal_fuzz_rejects_admission_after_terminal() {
    for seed in 1_u64..=16 {
        run_batches(seed, Some(TerminalFault::AdmissionAfterTerminal));
    }
}

fn run_batches(seed: u64, fault: Option<TerminalFault>) {
    // Explicit algorithm, not an implementation-dependent std hash/RNG.
    let mut state = seed;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let batches: Vec<Vec<(RequestId, bool)>> = (0..8)
        .map(|batch| {
            (0..(next() % 24 + 2))
                .map(|slot| {
                    let id = RequestId::from_uuid_bytes(
                        ((batch * 256 + slot + 1) as u128).to_be_bytes(),
                    );
                    (id, next() & 1 == 0)
                })
                .collect()
        })
        .collect();
    let withdrawn: BTreeSet<_> = batches
        .iter()
        .flatten()
        .filter(|(_, drop)| *drop)
        .map(|(id, _)| *id)
        .collect();
    let mut expected: BTreeSet<_> = batches
        .iter()
        .flatten()
        .filter(|(_, drop)| !*drop)
        .map(|(id, _)| *id)
        .collect();
    assert!(!withdrawn.is_empty() && !expected.is_empty(), "seed={seed}");
    let carry_ids: Vec<_> = (0_u128..8)
        .map(|batch| RequestId::from_uuid_bytes((batch * 256 + 250).to_be_bytes()))
        .collect();
    expected.extend(carry_ids.iter().copied());
    let count = batches.iter().map(Vec::len).sum::<usize>() + carry_ids.len();
    let mut work = HostedWorkload::scripted(
        crate::hosted::reactor::BodyFactory::once(move |clock, executor| {
            Box::pin(async move {
                for (carry_id, batch) in carry_ids.into_iter().zip(batches) {
                    // Cross a park with a live engine obligation, then drop
                    // it in the SAME batch as fresh submits and local withdrawals.
                    let mut carry = Box::pin(executor.execute(request(carry_id, seed)));
                    std::future::poll_fn(|cx| {
                        assert!(carry.as_mut().poll(cx).is_pending(), "seed={seed}");
                        Poll::Ready(())
                    })
                    .await;
                    aiperf_core::clock::Clock::sleep(clock.clone(), 10).await;
                    drop(carry);
                    let mut retained = Vec::new();
                    for (id, withdraw) in batch {
                        let mut future = Box::pin(executor.execute(request(id, seed)));
                        std::future::poll_fn(|cx| {
                            assert!(future.as_mut().poll(cx).is_pending(), "seed={seed}");
                            Poll::Ready(())
                        })
                        .await;
                        if withdraw {
                            drop(future);
                        } else {
                            retained.push(future);
                        }
                    }
                    for future in retained {
                        future.await?;
                    }
                }
                Ok(())
            })
        }),
        HostDisclosure {
            label: format!("withdrawal fuzz seed {seed}"),
            facts: BTreeMap::new(),
        },
    );
    let mut output = work
        .start(
            SimInstant::from_nanos(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap_or_else(|e| panic!("seed={seed}: {e:?}"));
    let mut ledger = LedgerDigestBuilder::new();
    let mut admitted = BTreeSet::new();
    let mut live = BTreeMap::new();
    let mut mixed_batches = 0;
    let mut now = 0;
    for _ in 0..100 {
        output = super::scripted_engine::zero_delay_host(output, &mut work);
        let cancels: BTreeSet<_> = output.cancels.iter().copied().collect();
        assert!(
            output.submits.iter().all(|s| !cancels.contains(&s.id)),
            "seed={seed}: overlapping cancels and submits"
        );
        mixed_batches += usize::from(!cancels.is_empty() && !output.submits.is_empty());
        let mut observations = Vec::new();
        for id in output.cancels {
            assert!(
                !withdrawn.contains(&id),
                "seed={seed}: local withdrawal leaked a cancel"
            );
            let arrival = live
                .remove(&id)
                .unwrap_or_else(|| panic!("seed={seed}: cancel for id never admitted"));
            ledger
                .record(id, TerminalStatus::Canceled, SimInstant::from_nanos(now), 0)
                .unwrap();
            observations.push(terminal(id, arrival, now, TerminalStatus::Canceled));
        }
        for request in output.submits {
            // This is the engine boundary, not an inference from the report.
            assert!(
                !withdrawn.contains(&request.id),
                "seed={seed}: withdrawn id {:?} reached fake engine",
                request.id
            );
            assert!(
                admitted.insert(request.id),
                "seed={seed}: duplicate engine admission"
            );
            if request.id.as_uuid_bytes()[15] == 250 {
                assert!(live.insert(request.id, now).is_none(), "seed={seed}");
            } else {
                ledger
                    .record(
                        request.id,
                        TerminalStatus::Rejected,
                        SimInstant::from_nanos(now),
                        0,
                    )
                    .unwrap();
                observations.push(terminal(request.id, now, now, TerminalStatus::Rejected));
            }
        }
        if let Some(fault) = fault {
            // Cause and cache usage are fields of Terminal, not independent
            // seam facts. A second (conflicting) pair is a second terminal.
            if let Some(original @ Observation::Terminal { id, .. }) =
                observations.iter().find(|fact| {
                    matches!(
                        fact,
                        Observation::Terminal {
                            cause: Some(_),
                            usage: Usage {
                                cached_tokens: Some(_)
                            },
                            ..
                        }
                    )
                })
            {
                let id = *id;
                let extra = match fault {
                    TerminalFault::ConflictingCauseAndCache => {
                        let mut extra = original.clone();
                        if let Observation::Terminal { cause, usage, .. } = &mut extra {
                            *cause = Some(RejectionCause::ContextOverflow);
                            usage.cached_tokens = Some(2);
                        }
                        extra
                    }
                    TerminalFault::TokenAfterTerminal => Observation::Token {
                        id,
                        at: SimInstant::from_nanos(now),
                        token_id: 99,
                    },
                    TerminalFault::AdmissionAfterTerminal => Observation::Admitted {
                        id,
                        at: SimInstant::from_nanos(now),
                        reused_tokens: 2,
                    },
                };
                observations.push(extra);
                let error = work
                    .step(StepInput {
                        now: SimInstant::from_nanos(now),
                        observations: &observations,
                        halt: None,
                    })
                    .err()
                    .expect("per-id terminal guard must reject the extra fact");
                match (fault, error) {
                    (
                        TerminalFault::ConflictingCauseAndCache,
                        EmbedError::Contract(ContractViolation::DuplicateTerminal(actual)),
                    )
                    | (
                        TerminalFault::TokenAfterTerminal | TerminalFault::AdmissionAfterTerminal,
                        EmbedError::Contract(ContractViolation::AfterTerminal(actual)),
                    ) => assert_eq!(actual, id, "seed={seed}"),
                    (_, error) => panic!("seed={seed} fault={fault:?}: {error:?}"),
                }
                let failed = work
                    .finish(
                        ledger.finish(),
                        EngineEvidence {
                            format: "fuzz".into(),
                            body: serde_json::json!({"seed":seed}),
                        },
                    )
                    .err()
                    .expect("a poisoned race must not publish success");
                assert!(
                    matches!(failed.cause, FailureCause::Aborted(AbortCause::Contract(_))),
                    "seed={seed}: {:?}",
                    failed.cause
                );
                return;
            }
        }
        if observations.is_empty() {
            if work.is_finished() {
                break;
            }
            now = output
                .next_wakeup
                .unwrap_or_else(|| panic!("seed={seed}: stalled"))
                .as_nanos();
        }
        output = work
            .step(StepInput {
                now: SimInstant::from_nanos(now),
                observations: &observations,
                halt: None,
            })
            .unwrap_or_else(|e| panic!("seed={seed}: {e:?}"));
    }
    assert!(
        fault.is_none(),
        "seed={seed}: fault injection never reached a cause/cache-bearing terminal"
    );
    assert!(work.is_finished(), "seed={seed}: did not retire");
    assert!(live.is_empty(), "seed={seed}: orphaned engine obligation");
    assert!(
        mixed_batches > 0,
        "seed={seed}: disjointness was only checked against empty cancels"
    );
    assert_eq!(
        admitted, expected,
        "seed={seed}: missing/non-authored engine admission"
    );
    let report = work
        .finish(
            ledger.finish(),
            EngineEvidence {
                format: "fuzz".into(),
                body: serde_json::json!({"seed": seed}),
            },
        )
        .unwrap_or_else(|e| panic!("seed={seed}: {:?}", e.cause));
    assert_eq!(
        report.ledger().withdrawn,
        withdrawn.len() as u64,
        "seed={seed}"
    );
    assert_eq!(report.ledger().submitted, count as u64, "seed={seed}");
}
