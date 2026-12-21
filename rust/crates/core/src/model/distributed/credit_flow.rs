// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Passive credit resource contracts shared by admission and execution.
//!
//! Construction never establishes negotiation or enforcement. Wire owners add
//! their actual framing limits; execution owners conserve these quantities.

use serde::{Deserialize, Serialize};

/// Invalid passive resource quantities, independent of any transport's framing.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum CreditFlowError {
    /// A direction cannot carry an empty maximum-sized message.
    #[error("credit maximum message byte count must be positive")]
    EmptyMessage,
    /// A batch must be able to contain at least one decoded item.
    #[error("credit maximum batch item count must be positive")]
    EmptyBatch,
    /// Ordinary and reserved inventories must each hold their largest message.
    #[error("credit window cannot admit its declared maximum message")]
    WindowTooSmall,
    /// Accepted ping obligations need capacity.
    #[error("credit operation budgets must be nonzero")]
    EmptyOperations,
    /// A receipt cannot identify a nonempty contiguous batch in one live session.
    #[error("credit receipt has invalid session, sequence range, or resource counts")]
    InvalidReceipt,
}

/// One conserved resource window; bytes include actual sealed batch framing.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WindowBudget {
    /// Complete queued/accepted decoded items.
    pub items: u32,
    /// Sealed bytes retained across preparation, send and receive ownership.
    pub bytes: u64,
    /// Submitted or accepted active messages, including waiting handlers.
    pub messages: u32,
}

/// Explicit one-direction ordinary and reserved transport inventories.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DirectionBudget {
    /// Data capacity, never the active HTTP-work count.
    pub ordinary: WindowBudget,
    /// Cancellation/finalization capacity, never permission to overtake work.
    pub reserved: WindowBudget,
    /// Actual maximum sealed message size for this admitted target.
    pub max_message_bytes: u32,
    /// Maximum decoded items in one admitted batch.
    pub max_batch_items: u32,
}

impl DirectionBudget {
    /// Validate each inventory's units and ability to hold its largest message.
    /// The wire owner additionally validates its actual sealed-message ceiling.
    pub fn validate(&self) -> Result<(), CreditFlowError> {
        if self.max_message_bytes == 0 {
            return Err(CreditFlowError::EmptyMessage);
        }
        if self.max_batch_items == 0 {
            return Err(CreditFlowError::EmptyBatch);
        }
        for window in [self.ordinary, self.reserved] {
            if window.messages == 0
                || window.items < self.max_batch_items
                || window.bytes < u64::from(self.max_message_bytes)
            {
                return Err(CreditFlowError::WindowTooSmall);
            }
        }
        Ok(())
    }
}

/// Accepted ping obligations retained beyond transport queue dequeue.
/// Graph acknowledgements use fixed per-member coordinator state; cancellation
/// and shutdown retain the separate directional reserved windows.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OperationBudget {
    /// Exact peer + ping_at obligations, released only by matching Pong.
    pub ping: u32,
}

impl OperationBudget {
    /// Refuse a contract with no capacity for ping obligations.
    pub fn validate(&self) -> Result<(), CreditFlowError> {
        if self.ping == 0 {
            return Err(CreditFlowError::EmptyOperations);
        }
        Ok(())
    }
}

/// The credited transport direction, independent of HTTP execution lifetime.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FlowDirection {
    /// Controller-to-worker command ownership.
    Commands,
    /// Worker-to-controller event ownership.
    Events,
}

/// Whether ingress actually transferred every item to its next owner.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReceiptStatus {
    /// Every item was explicitly dequeued or transferred to bounded latest storage.
    Dequeued,
    /// A receiver or queued item was dropped. This never replenishes capacity.
    Aborted,
}

/// Fixed-size transport acknowledgement, not a fourteenth credit event.
/// The owning directional session guard authenticates the actual response peer.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CreditBatchReceipt {
    /// Exact admitted process/session incarnation.
    pub session_id: [u8; 16],
    /// Exact planned member whose batch was consumed.
    pub worker_group_id: u32,
    /// The request direction being acknowledged, not the response direction.
    pub direction: FlowDirection,
    /// First sequenced item in the one submitted batch.
    pub first_sequence: u64,
    /// Last sequenced item, inclusive.
    pub last_sequence: u64,
    /// All decoded items, including bounded latest-value ownership transfers.
    pub items: u32,
    /// Exact sealed request bytes, including application authentication framing.
    pub sealed_bytes: u64,
    /// BLAKE3 digest of the complete raw credit batch before authentication framing.
    pub body_digest: [u8; 32],
    /// Successful transfer is distinct from receiver teardown.
    pub status: ReceiptStatus,
}

impl CreditBatchReceipt {
    /// Exact binary receipt size, independent of batch contents or serde formats.
    pub const WIRE_BYTES: usize = 88;

    /// Encode one fixed-width transport receipt, not a command or event frame.
    pub fn encode(&self) -> Result<[u8; Self::WIRE_BYTES], CreditFlowError> {
        self.validate()?;
        let mut wire = [0; Self::WIRE_BYTES];
        wire[..6].copy_from_slice(b"CRCP\x01\x00");
        wire[6..22].copy_from_slice(&self.session_id);
        wire[22..26].copy_from_slice(&self.worker_group_id.to_le_bytes());
        wire[26] = match self.direction {
            FlowDirection::Commands => 0,
            FlowDirection::Events => 1,
        };
        wire[27..35].copy_from_slice(&self.first_sequence.to_le_bytes());
        wire[35..43].copy_from_slice(&self.last_sequence.to_le_bytes());
        wire[43..47].copy_from_slice(&self.items.to_le_bytes());
        wire[47..55].copy_from_slice(&self.sealed_bytes.to_le_bytes());
        wire[55..87].copy_from_slice(&self.body_digest);
        wire[87] = match self.status {
            ReceiptStatus::Dequeued => 0,
            ReceiptStatus::Aborted => 1,
        };
        Ok(wire)
    }

    /// Reject unknown versions/tags, truncated or extra bytes before allocation.
    pub fn decode(wire: &[u8]) -> Result<Self, CreditFlowError> {
        let wire: &[u8; Self::WIRE_BYTES] = wire
            .try_into()
            .map_err(|_| CreditFlowError::InvalidReceipt)?;
        if &wire[..6] != b"CRCP\x01\x00" {
            return Err(CreditFlowError::InvalidReceipt);
        }
        fn fixed<const N: usize>(bytes: &[u8]) -> Result<[u8; N], CreditFlowError> {
            bytes
                .try_into()
                .map_err(|_| CreditFlowError::InvalidReceipt)
        }
        let receipt = Self {
            session_id: fixed(&wire[6..22])?,
            worker_group_id: u32::from_le_bytes(fixed(&wire[22..26])?),
            direction: match wire[26] {
                0 => FlowDirection::Commands,
                1 => FlowDirection::Events,
                _ => return Err(CreditFlowError::InvalidReceipt),
            },
            first_sequence: u64::from_le_bytes(fixed(&wire[27..35])?),
            last_sequence: u64::from_le_bytes(fixed(&wire[35..43])?),
            items: u32::from_le_bytes(fixed(&wire[43..47])?),
            sealed_bytes: u64::from_le_bytes(fixed(&wire[47..55])?),
            body_digest: fixed(&wire[55..87])?,
            status: match wire[87] {
                0 => ReceiptStatus::Dequeued,
                1 => ReceiptStatus::Aborted,
                _ => return Err(CreditFlowError::InvalidReceipt),
            },
        };
        receipt.validate()?;
        Ok(receipt)
    }

    /// Validate fixed scalar shape without allocating any remote-selected inventory.
    pub fn validate(&self) -> Result<(), CreditFlowError> {
        let count = self
            .last_sequence
            .checked_sub(self.first_sequence)
            .and_then(|count| count.checked_add(1));
        if self.session_id == [0; 16]
            || self.items == 0
            || self.sealed_bytes == 0
            || count != Some(u64::from(self.items))
        {
            return Err(CreditFlowError::InvalidReceipt);
        }
        Ok(())
    }

    /// Match exact pending ownership; status never changes the batch identity.
    pub fn same_batch(&self, other: &Self) -> bool {
        Self {
            status: other.status,
            ..*self
        } == *other
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn receipt() -> CreditBatchReceipt {
        CreditBatchReceipt {
            session_id: [1; 16],
            worker_group_id: 7,
            direction: FlowDirection::Events,
            first_sequence: 41,
            last_sequence: 42,
            items: 2,
            sealed_bytes: 1234,
            body_digest: [9; 32],
            status: ReceiptStatus::Dequeued,
        }
    }

    #[test]
    fn receipt_wire_is_fixed_strict_and_separate_from_credit_events() {
        for status in [ReceiptStatus::Dequeued, ReceiptStatus::Aborted] {
            for direction in [FlowDirection::Commands, FlowDirection::Events] {
                let receipt = CreditBatchReceipt {
                    status,
                    direction,
                    ..receipt()
                };
                let wire = receipt.encode().unwrap();
                assert_eq!(wire.len(), 88);
                assert_eq!(CreditBatchReceipt::decode(&wire).unwrap(), receipt);
                for end in 0..wire.len() {
                    assert!(CreditBatchReceipt::decode(&wire[..end]).is_err());
                }
                let mut extra = wire.to_vec();
                extra.push(0);
                assert!(CreditBatchReceipt::decode(&extra).is_err());
                for index in [0, 4, 5, 26, 87] {
                    let mut bad = wire;
                    bad[index] = 255;
                    assert!(CreditBatchReceipt::decode(&bad).is_err());
                }
            }
        }
    }

    #[test]
    fn receipt_counts_and_identity_are_exact() {
        let expected = receipt();
        assert!(expected.same_batch(&CreditBatchReceipt {
            status: ReceiptStatus::Aborted,
            ..expected
        }));
        assert!(!expected.same_batch(&CreditBatchReceipt {
            body_digest: [8; 32],
            ..expected
        }));
        for bad in [
            CreditBatchReceipt {
                session_id: [0; 16],
                ..expected
            },
            CreditBatchReceipt {
                items: 0,
                ..expected
            },
            CreditBatchReceipt {
                items: 3,
                ..expected
            },
            CreditBatchReceipt {
                sealed_bytes: 0,
                ..expected
            },
            CreditBatchReceipt {
                first_sequence: 43,
                ..expected
            },
            CreditBatchReceipt {
                first_sequence: 0,
                last_sequence: u64::MAX,
                ..expected
            },
        ] {
            assert_eq!(bad.validate(), Err(CreditFlowError::InvalidReceipt));
            assert!(bad.encode().is_err());
        }
    }

    fn direction() -> DirectionBudget {
        DirectionBudget {
            ordinary: WindowBudget {
                items: 2,
                bytes: 4096,
                messages: 1,
            },
            reserved: WindowBudget {
                items: 2,
                bytes: 4096,
                messages: 1,
            },
            max_message_bytes: 4096,
            max_batch_items: 2,
        }
    }

    #[test]
    fn each_inventory_holds_its_declared_maximum_in_all_units() {
        direction().validate().unwrap();
        let mut budget = direction();
        budget.reserved.bytes -= 1;
        assert_eq!(budget.validate(), Err(CreditFlowError::WindowTooSmall));
        budget = direction();
        budget.ordinary.items -= 1;
        assert_eq!(budget.validate(), Err(CreditFlowError::WindowTooSmall));
        budget = direction();
        budget.reserved.messages = 0;
        assert_eq!(budget.validate(), Err(CreditFlowError::WindowTooSmall));
        budget = direction();
        budget.max_message_bytes = 0;
        assert_eq!(budget.validate(), Err(CreditFlowError::EmptyMessage));
        budget = direction();
        budget.max_batch_items = 0;
        assert_eq!(budget.validate(), Err(CreditFlowError::EmptyBatch));
    }

    #[test]
    fn operation_budget_has_no_implicit_default_or_unknown_fields() {
        let budget = OperationBudget { ping: 2 };
        budget.validate().unwrap();
        assert_eq!(
            OperationBudget { ping: 0 }.validate(),
            Err(CreditFlowError::EmptyOperations)
        );
        for unknown in ["lifecycle", "reserved", "implicit"] {
            let map = std::collections::BTreeMap::from([("ping", 2_u32), (unknown, 4)]);
            let wire = rmp_serde::to_vec_named(&map).unwrap();
            assert!(rmp_serde::from_slice::<OperationBudget>(&wire).is_err());
        }
        assert_eq!(
            rmp_serde::from_slice::<OperationBudget>(&rmp_serde::to_vec_named(&budget).unwrap())
                .unwrap(),
            budget
        );
    }
}
