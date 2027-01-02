// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Content fingerprints shared by the calibration and its integration regressions.

use aiperf_workloads::graph::dag_source::DagJsonlProgram;

/// Stable 64-bit FNV-1a fold. This is a fingerprint, not a collision-free proof.
pub(crate) struct Digest(pub(crate) u64);

impl Digest {
    pub(crate) fn start() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    pub(crate) fn bytes(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    pub(crate) fn u64(&mut self, value: u64) {
        self.bytes(&value.to_le_bytes());
    }

    pub(crate) fn sized_bytes(&mut self, value: &[u8]) {
        self.u64(value.len() as u64);
        self.bytes(value);
    }
}

/// Fingerprint the compiled program and the canonical content behind every
/// segment handle. Serialized programs alone contain coordinates and handles,
/// not their bytes; equal-sized different bodies must still change the receipt.
pub(crate) fn bundle_checksum(bundle: &aiperf_core::model::graph::input::GraphInputBundle) -> u64 {
    let mut digest = Digest::start();
    let wire = serde_json::to_vec(&bundle.programs).expect("bundle programs serialize");
    digest.sized_bytes(&wire);
    digest.sized_bytes(bundle.metadata.format.as_bytes());
    digest.u64(bundle.metadata.root_count as u64);
    digest.u64(bundle.metadata.node_count as u64);
    digest.u64(bundle.segments.len() as u64);
    for handle in bundle.segments.handles() {
        let identity = bundle
            .segments
            .canonical_id(handle)
            .expect("compiled segment content must be readable");
        digest.bytes(identity.as_bytes());
    }
    digest.0
}

/// Folds one optional byte string, distinguishing `None` from `Some("")`.
///
/// A bare length fold cannot: it maps both to `0`, and it cannot tell two
/// different wires of equal length apart. The presence tag and the length
/// prefix keep the fold unambiguous, and the bytes themselves make the digest
/// a content identity rather than a shape identity.
fn option_bytes(digest: &mut Digest, value: Option<&[u8]>) {
    match value {
        Some(bytes) => {
            digest.u64(1);
            digest.sized_bytes(bytes);
        }
        None => digest.u64(0),
    }
}

/// Folds one optional scalar, distinguishing `None` from `Some(0)`.
fn option_scalar(digest: &mut Digest, value: Option<u64>) {
    match value {
        Some(value) => {
            digest.u64(1);
            digest.u64(value);
        }
        None => digest.u64(0),
    }
}

/// Stable content fingerprint of the validated program the `load` phase
/// hands to lowering. Variable-length fields are framed before hashing;
/// like any 64-bit digest, this is not a collision-free identity proof.
pub(crate) fn program_checksum(program: &DagJsonlProgram) -> u64 {
    let mut digest = Digest::start();
    digest.u64(program.conversations.len() as u64);
    for conversation in &program.conversations {
        // Source coordinate too: two programs that differ only in where a row
        // came from are still different work products.
        digest.sized_bytes(conversation.origin.to_string().as_bytes());
        digest.sized_bytes(conversation.session_id.as_bytes());
        digest.u64(conversation.pre_session_spawns.len() as u64);
        for spawn in &conversation.pre_session_spawns {
            digest.sized_bytes(spawn.as_bytes());
        }
        digest.u64(conversation.turns.len() as u64);
        for turn in &conversation.turns {
            digest.sized_bytes(&turn.messages);
            option_bytes(&mut digest, turn.model.as_deref().map(str::as_bytes));
            option_bytes(&mut digest, turn.endpoint.as_deref().map(str::as_bytes));
            option_scalar(&mut digest, turn.streaming.map(u64::from));
            option_scalar(&mut digest, turn.max_tokens.map(u64::from));
            option_bytes(&mut digest, turn.tools.as_deref());
            option_bytes(&mut digest, turn.raw_system.as_deref());
            option_bytes(&mut digest, turn.extra.as_deref());
            option_bytes(&mut digest, turn.extra_headers.as_deref());
            option_bytes(&mut digest, turn.request_parameters.as_deref());
            digest.u64(turn.forks.len() as u64);
            for fork in &turn.forks {
                digest.sized_bytes(fork.child.as_bytes());
                digest.u64(u64::from(fork.background));
            }
            digest.u64(turn.spawns.len() as u64);
            for spawn in &turn.spawns {
                digest.u64(spawn.children.len() as u64);
                for child in &spawn.children {
                    digest.sized_bytes(child.as_bytes());
                }
                option_scalar(&mut digest, spawn.join_at.map(|index| index as u64));
            }
            digest.u64(turn.delay_ms.to_bits());
            digest.u64(u64::from(turn.has_system));
        }
    }
    digest.0
}
