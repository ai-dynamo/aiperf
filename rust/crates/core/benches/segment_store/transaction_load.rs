// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Whole-load transaction receipt:
//! `cargo bench -p aiperf-core --bench transaction_load`.
//!
//! The measured region is the whole interning/composition load a streaming
//! coordinator drives through the public writers: every authored turn is
//! interned and composed into its conversation's program inside one paired
//! content/program transaction, and the run publishes its windows with
//! `freeze_with_programs` and ends in `finish_with_programs`, so nothing inside
//! the load is skipped. The `wide` and `narrow` cases publish only at the
//! terminal finish, which is the shape of the wide streaming replay (no session
//! closes before the run ends, so the live tail carries every turn); the
//! `windowed` case publishes every few rounds, as `FreezeScheduler` does.
//!
//! Two legs run in ONE binary and alternate per iteration:
//!
//! * `baseline` — the comparison arm, which saves a full `clone()` of both
//!   writers before the body and restores it on failure;
//! * `bounded` — the shipped bounded rollback, which records the published
//!   layer owners plus the live-tail lengths.
//!
//! Both legs run the identical production path and must emit byte-identical
//! content and program transcripts, which every measured iteration checks. A
//! separate unmeasured pass rejects the last turn and requires both legs to
//! agree on the rolled-back result, so the error path is proven too.
//!
//! Primary instrument: allocation count and allocated bytes from the shared
//! counting global allocator. Wall-clock is the median of the per-iteration
//! samples, and the legs alternate order each iteration so a monotonic drift
//! cannot favour one of them.
//!
//! ```text
//! {"case":"wide","iteration":0,"leg":"baseline","allocation_count":..,
//!  "allocated_bytes":..,"nanoseconds":..,"checksum":".."}
//! {"case":"wide","summary":true,"iterations":N,"baseline":{..},"bounded":{..}}
//! ```

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use std::hint::black_box;
use std::time::Instant;

use aiperf_core::host_probe::allocation_probe::AllocationProbe;
use aiperf_core::host_probe::test_util::ThreadLocalCountingAllocator;
use aiperf_core::model::exchange::endpoint::Handle;
use aiperf_core::segment_store::layered::StoreProgramSnapshot;
use aiperf_core::segment_store::program::{
    ByteView, ProgramBuilder, ProgramId, PromptItem, TranscriptVisitor, visit_transcript,
};
use aiperf_core::segment_store::segment::{ContentKind, ContentMetadata, SegmentStore};
use aiperf_core::segment_store::{LayeredSegmentBuilder, LayeredSegmentStore};
use bytes::Bytes;

#[global_allocator]
static ALLOCATOR: ThreadLocalCountingAllocator = ThreadLocalCountingAllocator::new();

/// Live conversations in the wide case, mirroring a concurrent replay.
const WIDE_SESSIONS: usize = 64;
/// Turns per conversation.
const TURNS: usize = 16;
/// Literal prompt size per authored turn, in bytes.
const TURN_BYTES: usize = 256;
/// Rounds per published window in the `windowed` case.
const WINDOW_ROUNDS: usize = 4;
/// Interleaved iterations; each leg is sampled half of them.
const ITERATIONS: usize = 21;

/// Which transaction mechanism a leg uses.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Leg {
    /// Full `clone()` of both writers, restored on failure.
    Baseline,
    /// Shipped bounded rollback.
    Bounded,
}

impl Leg {
    const fn name(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::Bounded => "bounded",
        }
    }
}

/// One authored turn, built once outside every measured region.
struct Turn {
    wire: Bytes,
    tokens: Vec<u32>,
}

/// Deterministic fixture: `sessions` conversations of `turns` turns each.
fn fixture(sessions: usize, turns: usize) -> Vec<Vec<Turn>> {
    let mut state = 0x2545_F491_4F6C_DD1D_u64;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as u32
    };
    (0..turns)
        .map(|turn| {
            (0..sessions)
                .map(|session| {
                    let mut wire = Vec::with_capacity(TURN_BYTES + 40);
                    wire.extend_from_slice(br#"{"role":"user","content":""#);
                    let offset = next() % 26;
                    for index in 0..TURN_BYTES {
                        wire.push(b'a' + ((offset as usize + index + session) % 26) as u8);
                    }
                    wire.extend_from_slice(b"\"}");
                    let tokens = (0..(TURN_BYTES as u32 / 4 + 1))
                        .map(|index| (turn as u32) * 7 + (session as u32) * 13 + index + 3)
                        .collect();
                    Turn {
                        wire: Bytes::from(wire),
                        tokens,
                    }
                })
                .collect()
        })
        .collect()
}

/// Run one paired transaction under the selected mechanism.
fn run_transaction<T, E>(
    leg: Leg,
    builder: &mut LayeredSegmentBuilder,
    programs: &mut ProgramBuilder,
    operation: impl FnOnce(&mut LayeredSegmentBuilder, &mut ProgramBuilder) -> std::result::Result<T, E>,
) -> std::result::Result<T, E> {
    match leg {
        Leg::Bounded => builder.try_transaction(|builder| {
            programs.try_transaction(|programs| operation(builder, programs))
        }),
        Leg::Baseline => {
            let saved_builder = builder.clone();
            let saved_programs = programs.clone();
            match operation(builder, programs) {
                Ok(value) => Ok(value),
                Err(error) => {
                    *builder = saved_builder;
                    *programs = saved_programs;
                    Err(error)
                }
            }
        }
    }
}

/// Drive the whole load, optionally rejecting the final turn.
///
/// `window == 0` publishes only at the terminal finish, which is the shape the
/// wide streaming replay has: no session closes before the run ends, so the
/// live tail carries every turn and the transaction's saved state is at its
/// largest. A positive `window` publishes a window every that many rounds, as
/// `FreezeScheduler` does.
fn drive(
    fixture: &[Vec<Turn>],
    sessions: usize,
    window: usize,
    leg: Leg,
    reject_last: bool,
) -> (StoreProgramSnapshot, Vec<ProgramId>) {
    let mut builder = LayeredSegmentBuilder::new();
    let mut programs = ProgramBuilder::new();
    let mut roots = vec![ProgramId::EMPTY; sessions];
    let last_round = fixture.len().saturating_sub(1);
    for (round, turns) in fixture.iter().enumerate() {
        for (session, turn) in turns.iter().enumerate() {
            let prefix = roots[session];
            let reject = reject_last && round == last_round && session + 1 == sessions;
            let result = run_transaction(
                leg,
                &mut builder,
                &mut programs,
                |builder, programs| -> std::result::Result<ProgramId, &'static str> {
                    let content = builder
                        .intern_message("user", &turn.wire, &turn.tokens)
                        .map_err(|_| "intern rejected")?;
                    let root = programs
                        .node(
                            Some(prefix),
                            &[PromptItem::Transcript(content)],
                            0,
                            0,
                            builder,
                        )
                        .map_err(|_| "compose rejected")?;
                    if reject {
                        return Err("the body rejected its turn");
                    }
                    Ok(root)
                },
            );
            match result {
                Ok(root) => roots[session] = root,
                Err(error) => assert!(reject, "the load never rejects a transaction: {error}"),
            }
        }
        // Publish a window outside the transaction, as `FreezeScheduler` does.
        if window != 0 && (round + 1).is_multiple_of(window) {
            builder
                .freeze_with_programs(&mut programs)
                .expect("publish the window");
        }
    }
    let snapshot = builder
        .finish_with_programs(programs)
        .expect("finish the load");
    (snapshot, roots)
}

/// Fold every content node and every conversation transcript into one digest.
fn checksum(snapshot: &StoreProgramSnapshot, roots: &[ProgramId]) -> String {
    let mut hash = blake3::Hasher::new();
    hash.update(&(snapshot.store.len() as u64).to_le_bytes());
    for handle in snapshot.store.handles() {
        fold_node(&mut hash, &snapshot.store, handle);
    }
    for &root in roots {
        let mut wires = Wires(Vec::new(), snapshot.store.as_ref());
        visit_transcript(
            &snapshot.programs,
            root,
            snapshot.store.as_ref(),
            &mut wires,
        )
        .expect("transcript");
        hash.update(&(wires.0.len() as u64).to_le_bytes());
        hash.update(&wires.0);
    }
    hash.finalize().to_hex().to_string()
}

fn fold_node(hash: &mut blake3::Hasher, store: &LayeredSegmentStore, handle: Handle) {
    let node = store.required_node(handle).expect("node");
    hash.update(&handle.layer().to_le_bytes());
    hash.update(&handle.local().to_le_bytes());
    hash.update(node.kind_name().as_bytes());
    if let Some(role) = node.role() {
        hash.update(role.as_bytes());
    }
    if let Some(ids) = node.token_ids() {
        hash.update(&(ids.len() as u64).to_le_bytes());
        for id in ids {
            hash.update(&id.to_le_bytes());
        }
    }
    if let ContentMetadata::TraceHashIds {
        hash_ids,
        block_size,
    } = node.metadata
    {
        hash.update(&(block_size as u64).to_le_bytes());
        for id in hash_ids {
            hash.update(&id.to_le_bytes());
        }
    }
    if let Some(view) = node.bytes {
        let bytes = store.bytes(view).expect("bytes");
        hash.update(&(bytes.len() as u64).to_le_bytes());
        hash.update(bytes);
    }
}

/// Transcript visitor that concatenates every emitted wire in order.
struct Wires<'a>(Vec<u8>, &'a LayeredSegmentStore);

impl TranscriptVisitor for Wires<'_> {
    fn wire(
        &mut self,
        _: ContentKind,
        view: ByteView,
    ) -> aiperf_core::segment_store::error::SegmentResult<()> {
        self.0.extend_from_slice(self.1.bytes(view)?);
        Ok(())
    }
    fn trace_hash_ids(
        &mut self,
        _: &[i64],
        _: usize,
    ) -> aiperf_core::segment_store::error::SegmentResult<()> {
        Ok(())
    }
}

fn median(mut values: Vec<u128>) -> u128 {
    values.sort_unstable();
    let middle = values.len() / 2;
    if values.len().is_multiple_of(2) {
        (values[middle - 1] + values[middle]) / 2
    } else {
        values[middle]
    }
}

fn main() {
    let iterations: usize = std::env::var("TRANSACTION_LOAD_ITERATIONS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(ITERATIONS);

    for (case, sessions, window) in [
        ("wide", WIDE_SESSIONS, 0),
        ("narrow", 1, 0),
        ("windowed", WIDE_SESSIONS, WINDOW_ROUNDS),
    ] {
        let fixture = fixture(sessions, TURNS);
        // Warm up both legs outside the measured region.
        let (warm, warm_roots) = drive(&fixture, sessions, window, Leg::Bounded, false);
        let expected = checksum(&warm, &warm_roots);
        drop(warm);
        let (warm, _) = drive(&fixture, sessions, window, Leg::Baseline, false);
        drop(warm);

        // The error path must agree too: reject the final turn in both legs and
        // require the rolled-back result to be byte-identical.
        let (rejected, rejected_roots) = drive(&fixture, sessions, window, Leg::Bounded, true);
        let rejected_bounded = checksum(&rejected, &rejected_roots);
        drop(rejected);
        let (rejected, rejected_roots) = drive(&fixture, sessions, window, Leg::Baseline, true);
        let rejected_baseline = checksum(&rejected, &rejected_roots);
        drop(rejected);
        assert_eq!(
            rejected_bounded, rejected_baseline,
            "{case}: the legs disagree after a rejected transaction"
        );
        assert_ne!(
            rejected_bounded, expected,
            "{case}: the rejection did not change the load"
        );

        let mut samples: [Vec<u128>; 2] = [Vec::new(), Vec::new()];
        let mut allocation_count = [0_u64; 2];
        let mut allocated_bytes = [0_u64; 2];
        for iteration in 0..iterations {
            // Alternate order so a monotonic drift cannot favour one leg.
            let order = if iteration.is_multiple_of(2) {
                [Leg::Baseline, Leg::Bounded]
            } else {
                [Leg::Bounded, Leg::Baseline]
            };
            for leg in order {
                let probe = AllocationProbe::start();
                let started = Instant::now();
                let (snapshot, roots) = drive(&fixture, sessions, window, leg, false);
                let elapsed = started.elapsed();
                let sample = probe.finish();
                let digest = checksum(&snapshot, &roots);
                drop(snapshot);
                assert_eq!(digest, expected, "{case}: {} drifted", leg.name());
                let slot = match leg {
                    Leg::Baseline => 0,
                    Leg::Bounded => 1,
                };
                allocation_count[slot] = sample.allocation_count;
                allocated_bytes[slot] = sample.allocated_bytes;
                samples[slot].push(elapsed.as_nanos());
                println!(
                    "{{\"case\":\"{case}\",\"iteration\":{iteration},\"leg\":\"{}\",\
                     \"allocation_count\":{},\"allocated_bytes\":{},\"nanoseconds\":{},\
                     \"checksum\":\"{digest}\"}}",
                    leg.name(),
                    sample.allocation_count,
                    sample.allocated_bytes,
                    elapsed.as_nanos()
                );
            }
        }
        let baseline_median = median(samples[0].clone());
        let bounded_median = median(samples[1].clone());
        println!(
            "{{\"case\":\"{case}\",\"summary\":true,\"sessions\":{sessions},\"turns\":{TURNS},\
             \"window_rounds\":{window},\"iterations\":{iterations},\
             \"baseline\":{{\"allocation_count\":{},\"allocated_bytes\":{},\"median_nanoseconds\":{baseline_median}}},\
             \"bounded\":{{\"allocation_count\":{},\"allocated_bytes\":{},\"median_nanoseconds\":{bounded_median}}},\
             \"allocation_count_delta\":{:.1},\"allocated_bytes_delta\":{:.1},\
             \"median_nanoseconds_delta\":{:.1},\"checksum\":\"{expected}\",\
             \"rejected_checksum\":\"{rejected_bounded}\"}}",
            allocation_count[0],
            allocated_bytes[0],
            allocation_count[1],
            allocated_bytes[1],
            percent_delta(allocation_count[0], allocation_count[1]),
            percent_delta(allocated_bytes[0], allocated_bytes[1]),
            percent_delta(
                u64::try_from(baseline_median).unwrap_or(u64::MAX),
                u64::try_from(bounded_median).unwrap_or(u64::MAX),
            ),
        );
        black_box(allocation_count);
        black_box(allocated_bytes);
    }
}

/// Percentage change from `before` to `after`, negative meaning a reduction.
fn percent_delta(before: u64, after: u64) -> f64 {
    if before == 0 {
        return 0.0;
    }
    100.0 * (after as f64 - before as f64) / before as f64
}
