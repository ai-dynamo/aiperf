// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Controller-owned lanes of the graph engine's AgentPerf v2 loop.
//!
//! # Shape
//!
//! A loop lane instance (a priming trace, a lane's chopped first replay, or
//! the next root of its loop) is one whole graph trace, so it travels as a
//! whole-trace graph credit. What only the controller knows is *which*
//! instance: the lane, how far its cursor has moved along the loop, and which
//! primer a first replay continues. [`GraphLoopInstance`] carries exactly that.
//! The executing worker group rebuilds the instance from its own lowering of
//! the same authored source (`GraphLoopPlan`), stamps slice membership on its
//! nodes exactly as the single-process lane driver does, and reports the first
//! return of a node recorded past the lane's slice back to the controller
//! ([`super::WorkerCreditEvent::GraphLoopSlicePassed`]). The controller retires
//! lanes and, once every lane has passed its slice, tells every worker group
//! to finish the loop ([`super::ControllerWorkCommand::FinishGraphLoop`]).
//!
//! # Fail-closed rebuild
//!
//! Both sides digest the loop's structure ([`graph_loop_digest`]): the layout
//! (roots in loop order, timeline, slices and every lane's entry) and which
//! lanes prime. Every instance carries the controller's digest, and a worker
//! group whose own lowering produced a different loop refuses the instance
//! rather than replaying a different lane under the controller's identity.
//!
//! The digest covers the loop's *structure* only, not the lowered node
//! content (prompts, token counts, per-node limits). It relies on every
//! process lowering the same authored `dag_jsonl` source with the same
//! tokenizer and options, which distributed admission already requires of
//! every worker group; two processes that lowered the same source to
//! different node content with an identical loop structure would pass it.

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

use crate::agentx::loop_layout::LoopLayout;

/// Most loop lanes one run may lay out; one lane per concurrency slot.
pub const MAX_GRAPH_LOOP_LANES: u32 = 1 << 20;

/// One controller-scheduled lane instance of the graph engine's loop.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GraphLoopInstance {
    /// The loop lane this instance belongs to.
    pub lane: u32,
    /// What the lane runs.
    pub kind: GraphLoopInstanceKind,
    /// [`graph_loop_digest`] of the controller's loop.
    pub loop_digest: [u8; 32],
}

/// Which instance of a lane a credit names.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum GraphLoopInstanceKind {
    /// The lane's priming requests (one-token, warmup metric phase).
    Primer,
    /// The lane's root at its cursor after `advances` loop advances from its
    /// entry: `0` is the lane's chopped first replay, every later value the
    /// full root the cursor reached.
    Replay {
        /// Loop advances of the lane's cursor since its entry.
        advances: u64,
        /// The phase-local credit index of the lane's primer, which a first
        /// replay (`advances == 0`) continues so it carries the primer's
        /// cache-bust marker and session identity. `None` for a lane that
        /// primed nothing and for every later replay.
        continues_primer: Option<u64>,
    },
}

impl GraphLoopInstance {
    /// Enforce the static bounds a strict decoder applies to an inbound instance.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.lane < MAX_GRAPH_LOOP_LANES,
            "graph loop instance names lane {} (limit {MAX_GRAPH_LOOP_LANES})",
            self.lane
        );
        if let GraphLoopInstanceKind::Replay {
            advances,
            continues_primer: Some(_),
        } = self.kind
        {
            ensure!(
                advances == 0,
                "graph loop replay {advances} of lane {} continues a primer; only a lane's \
                 first replay does",
                self.lane
            );
        }
        Ok(())
    }
}

/// The structural identity of one run's loop: its layout and which lanes prime.
///
/// Serialized through the layout's own serde shape, which is the same on every
/// process that lowered the same authored source with the same rules and
/// concurrency. Its integers (`total_roots`, each lane's `root_index` and
/// `laps`) serialize as decimal text, so a `usize` field digests the same on
/// 32- and 64-bit hosts as long as it fits in `u32`, which every loop's root
/// and lane counts do; its floats serialize through `serde_json`'s
/// shortest-round-trip formatting. A golden test pins the digest so drift in
/// either (or in the layout arithmetic) fails CI on that platform instead of
/// refusing every distributed lane instance at run time.
pub fn graph_loop_digest(layout: &LoopLayout, primed_lanes: &[bool]) -> Result<[u8; 32]> {
    ensure!(
        layout.lanes().len() == primed_lanes.len(),
        "graph loop digest: {} lanes but {} primer flags",
        layout.lanes().len(),
        primed_lanes.len()
    );
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"aiperf.graph-loop.v1\0");
    hasher.update(&serde_json::to_vec(layout)?);
    hasher.update(&[0]);
    for primed in primed_lanes {
        hasher.update(&[u8::from(*primed)]);
    }
    Ok(*hasher.finalize().as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `cf0d7390…44772`, produced on linux-amd64.
    const PINNED: [u8; 32] = [
        0xcf, 0x0d, 0x73, 0x90, 0x98, 0xd9, 0xff, 0x30, 0xc8, 0x54, 0x1e, 0x3e, 0x0f, 0x0c, 0xe7,
        0xc6, 0x89, 0xf5, 0xe8, 0x23, 0xe2, 0xaf, 0xfd, 0x73, 0x8e, 0xa8, 0xc4, 0xf3, 0x03, 0x34,
        0x47, 0x72,
    ];

    fn instance(kind: GraphLoopInstanceKind) -> GraphLoopInstance {
        GraphLoopInstance {
            lane: 3,
            kind,
            loop_digest: [7; 32],
        }
    }

    /// A pinned digest of a fixed layout built through the loop arithmetic:
    /// roots `a` (0..20 s) and `b` (30..45 s), 7 s burn-in, 10 s ramp, three
    /// lanes (fractional slice and entry instants). Any change to the layout
    /// arithmetic, its serialization or the digest framing changes it, so
    /// every platform must agree on it bit for bit.
    #[test]
    fn the_loop_digest_of_a_fixed_layout_is_pinned() {
        use crate::agentx::loop_layout::{LoopLayoutError, LoopRootBounds};
        let rules = crate::agentx::scenario::LoopRules::new(7.0, 10.0, vec![1.0], 30.0).unwrap();
        let roots = [
            LoopRootBounds {
                id: "a",
                start_ms: 0.0,
                end_ms: 20_000.0,
            },
            LoopRootBounds {
                id: "b",
                start_ms: 30_000.0,
                end_ms: 45_000.0,
            },
        ];
        let (layout, _) =
            LoopLayout::build_timeline(roots, &rules, 3, |_, _| Ok::<_, LoopLayoutError>(Some(())))
                .unwrap();
        let digest = graph_loop_digest(&layout, &[true, false, true]).unwrap();
        assert_eq!(
            digest,
            PINNED,
            "{}",
            digest
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>()
        );
        // The primer flags are part of the identity.
        assert_ne!(
            graph_loop_digest(&layout, &[true, true, true]).unwrap(),
            digest
        );
        assert!(graph_loop_digest(&layout, &[true]).is_err());
    }

    #[test]
    fn only_a_first_replay_continues_a_primer() {
        assert!(instance(GraphLoopInstanceKind::Primer).validate().is_ok());
        assert!(
            instance(GraphLoopInstanceKind::Replay {
                advances: 0,
                continues_primer: Some(4),
            })
            .validate()
            .is_ok()
        );
        assert!(
            instance(GraphLoopInstanceKind::Replay {
                advances: 9,
                continues_primer: None,
            })
            .validate()
            .is_ok()
        );
        let error = instance(GraphLoopInstanceKind::Replay {
            advances: 1,
            continues_primer: Some(4),
        })
        .validate()
        .unwrap_err();
        assert!(error.to_string().contains("continues a primer"), "{error}");
        let mut far = instance(GraphLoopInstanceKind::Primer);
        far.lane = MAX_GRAPH_LOOP_LANES;
        assert!(far.validate().is_err());
    }
}
