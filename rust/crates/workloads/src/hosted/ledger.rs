// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Canonical hosted-ledger reconciliation shared by both sides of the seam.
//!
//! AIPerf settles every request exactly once and AISim records its own view;
//! both sides build the digest with this builder so an identical run hashes
//! identically. Any format change is a contract change, versioned by
//! [`crate::hosted::EMBED_CONTRACT_VERSION`].

use std::collections::BTreeMap;

use super::value::{EngineLedgerDigest, RequestId, SimInstant, TerminalStatus};
use crate::hosted::EMBED_CONTRACT_VERSION;

/// Deterministic, duplicate-rejecting builder for engine terminal records.
#[derive(Default)]
pub struct LedgerDigestBuilder {
    records: BTreeMap<RequestId, (TerminalStatus, SimInstant, u32)>,
}

impl LedgerDigestBuilder {
    /// Start an empty ledger.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add one terminal record; a duplicate leaves the first record intact.
    pub fn record(
        &mut self,
        id: RequestId,
        status: TerminalStatus,
        end: SimInstant,
        output_tokens: u32,
    ) -> Result<(), DigestError> {
        if self.records.contains_key(&id) {
            return Err(DigestError(id));
        }
        self.records.insert(id, (status, end, output_tokens));
        Ok(())
    }

    /// Consume the ledger and compute its canonical digest.
    pub fn finish(self) -> EngineLedgerDigest {
        self.finish_version(EMBED_CONTRACT_VERSION)
    }

    fn finish_version(self, version: u32) -> EngineLedgerDigest {
        // Format v1: each field is framed by a u64 little-endian byte length.
        // Integer payloads are little-endian; ids are UUID/network-order bytes.
        // Header: domain, contract version, record count. Each record is itself
        // framed and contains id, explicit status tag, end_ns, output_tokens.
        // Unique ids make BTreeMap order identical to sorting the full tuple.
        let mut hash = blake3::Hasher::new();
        frame(&mut hash, b"aiperf-embed/ledger");
        frame(&mut hash, &version.to_le_bytes());
        let terminals = self.records.len() as u64;
        frame(&mut hash, &terminals.to_le_bytes());
        let mut by_status = [0; 4];
        let mut total_output_tokens = 0;
        for (id, (status, end, output_tokens)) in self.records {
            let status = match status {
                TerminalStatus::Completed => 0_u8,
                TerminalStatus::Rejected => 1,
                TerminalStatus::Canceled => 2,
                TerminalStatus::Failed => 3,
            };
            by_status[usize::from(status)] += 1;
            total_output_tokens += u64::from(output_tokens);
            // Four u64 length prefixes plus payload widths 16 + 1 + 8 + 4.
            hash.update(&61_u64.to_le_bytes());
            frame(&mut hash, &id.as_uuid_bytes());
            frame(&mut hash, &[status]);
            frame(&mut hash, &end.as_nanos().to_le_bytes());
            frame(&mut hash, &output_tokens.to_le_bytes());
        }
        EngineLedgerDigest {
            terminals,
            by_status,
            output_tokens: total_output_tokens,
            per_request_hash: *hash.finalize().as_bytes(),
        }
    }
}

fn frame(hash: &mut blake3::Hasher, payload: &[u8]) {
    hash.update(&(payload.len() as u64).to_le_bytes());
    hash.update(payload);
}

/// An engine attempted to settle one request more than once.
#[derive(Debug, thiserror::Error)]
#[error("duplicate engine record for {0:?}")]
pub struct DigestError(
    /// Request id whose terminal record was already present in the ledger.
    pub RequestId,
);

#[cfg(test)]
mod tests {
    use super::*;

    type Record = (RequestId, TerminalStatus, SimInstant, u32);

    fn records() -> [Record; 4] {
        [
            (
                RequestId::from_uuid_bytes([1; 16]),
                TerminalStatus::Completed,
                SimInstant::from_nanos(-1),
                7,
            ),
            (
                RequestId::from_uuid_bytes([2; 16]),
                TerminalStatus::Rejected,
                SimInstant::from_nanos(12),
                0,
            ),
            (
                RequestId::from_uuid_bytes([3; 16]),
                TerminalStatus::Canceled,
                SimInstant::from_nanos(13),
                2,
            ),
            (
                RequestId::from_uuid_bytes([4; 16]),
                TerminalStatus::Failed,
                SimInstant::from_nanos(i64::MAX),
                1,
            ),
        ]
    }

    fn builder(records: impl IntoIterator<Item = Record>) -> LedgerDigestBuilder {
        let mut builder = LedgerDigestBuilder::new();
        for (id, status, end, output_tokens) in records {
            builder.record(id, status, end, output_tokens).unwrap();
        }
        builder
    }

    #[test]
    fn digest_counts_and_is_order_insensitive() {
        let forward = builder(records()).finish();
        assert_eq!(forward.terminals, 4);
        assert_eq!(forward.by_status, [1; 4]);
        assert_eq!(forward.output_tokens, 10);
        assert_eq!(forward, builder(records().into_iter().rev()).finish());
    }

    #[test]
    fn digest_is_sensitive_to_every_field() {
        let original = records()[0];
        let expected = builder([original]).finish().per_request_hash;
        for changed in [
            (
                RequestId::from_uuid_bytes([9; 16]),
                original.1,
                original.2,
                original.3,
            ),
            (original.0, TerminalStatus::Failed, original.2, original.3),
            (
                original.0,
                original.1,
                SimInstant::from_nanos(0),
                original.3,
            ),
            (original.0, original.1, original.2, original.3 + 1),
        ] {
            assert_ne!(expected, builder([changed]).finish().per_request_hash);
        }
    }

    #[test]
    fn digest_version_is_part_of_hash() {
        assert_ne!(
            builder(records()).finish_version(1).per_request_hash,
            builder(records()).finish_version(2).per_request_hash,
        );
    }

    #[test]
    fn digest_matches_current_contract_golden() {
        let digest = builder(records()).finish();
        let hex: String = digest
            .per_request_hash
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        assert_eq!(
            hex,
            "d6de54f815ac9eb568739ae30919a9a15ea32de286d70dbff2863a434bc121bd"
        );
        assert_eq!(EMBED_CONTRACT_VERSION, 1);
    }

    #[test]
    fn duplicate_id_is_an_error_without_overwriting_original() {
        let record = records()[0];
        let mut ledger = builder([record]);
        assert_eq!(
            ledger
                .record(record.0, TerminalStatus::Failed, record.2, 99)
                .unwrap_err()
                .0,
            record.0
        );
        assert_eq!(ledger.finish(), builder([record]).finish());
    }
}
