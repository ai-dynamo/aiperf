// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fixed registration transcript binding, not transport identity attestation.

use serde::{Deserialize, Serialize};

use super::{JoinRejection, constant_time_eq};

/// Maximum canonical worker-address bytes per messenger peer.
pub const MAX_PEER_ADDRESS_BYTES: usize = 4096;

/// Role-ordered connection peers and the optional artifact-capability digest.
/// Contains no bearer or executable credential. The server MUST recompute this
/// from connection-attributed, verbatim retained messenger peers, never from a
/// payload's asserted PeerInfo. Dialed/announced variants normalize to inner id.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct RegistrationBinding([u8; 32]);
impl RegistrationBinding {
    /// Bind the same verbatim peer records advertised by each end's hello.
    /// Artifact input is already a capability digest, never the secret bearer.
    pub fn new(
        worker_id: &[u8; 16],
        worker_address: &[u8],
        controller_id: &[u8; 16],
        controller_address: &[u8],
        artifact_capability_digest: Option<[u8; 32]>,
    ) -> Result<Self, JoinRejection> {
        if worker_address.len() > MAX_PEER_ADDRESS_BYTES
            || controller_address.len() > MAX_PEER_ADDRESS_BYTES
        {
            return Err(JoinRejection::Limit);
        }
        if worker_id == &[0; 16]
            || controller_id == &[0; 16]
            || worker_address.is_empty()
            || controller_address.is_empty()
        {
            return Err(JoinRejection::InvalidData);
        }
        let mut hash = blake3::Hasher::new();
        hash.update(b"aiperf.join.registration-binding.v1\0");
        for (role, id, address) in [
            (b"worker".as_slice(), worker_id, worker_address),
            (b"controller".as_slice(), controller_id, controller_address),
        ] {
            hash.update(&(role.len() as u64).to_le_bytes());
            hash.update(role);
            hash.update(&(id.len() as u64).to_le_bytes());
            hash.update(id);
            hash.update(&(address.len() as u64).to_le_bytes());
            hash.update(address);
        }
        match artifact_capability_digest {
            Some(digest) => {
                hash.update(&[1]);
                hash.update(&digest);
            }
            None => {
                hash.update(&[0]);
            }
        }
        Ok(Self(*hash.finalize().as_bytes()))
    }

    /// Compare the PSK-bound claim with the independently observed connection.
    pub fn check(self, observed: Self) -> Result<(), JoinRejection> {
        self.validate()?;
        observed.validate()?;
        if !constant_time_eq(&self.0, &observed.0) {
            return Err(JoinRejection::Authentication);
        }
        Ok(())
    }
    pub(super) fn validate(self) -> Result<(), JoinRejection> {
        if self.0 == [0; 32] {
            return Err(JoinRejection::InvalidData);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn binding_fences_role_address_instance_and_optional_artifact_retargeting() {
        let new = RegistrationBinding::new;
        let good = new(&[1; 16], b"worker", &[2; 16], b"controller", Some([3; 32])).unwrap();
        for other in [
            new(&[2; 16], b"controller", &[1; 16], b"worker", Some([3; 32])),
            new(&[9; 16], b"worker", &[2; 16], b"controller", Some([3; 32])),
            new(&[1; 16], b"other", &[2; 16], b"controller", Some([3; 32])),
            new(&[1; 16], b"worker", &[2; 16], b"other", Some([3; 32])),
            new(&[1; 16], b"worker", &[2; 16], b"controller", Some([4; 32])),
            new(&[1; 16], b"worker", &[2; 16], b"controller", None),
        ] {
            assert_eq!(
                good.check(other.unwrap()),
                Err(JoinRejection::Authentication)
            );
        }
        assert_ne!(
            new(&[1; 16], b"worker", &[2; 16], b"controller", None).unwrap(),
            new(&[1; 16], b"worker", &[2; 16], b"controller", Some([0; 32])).unwrap()
        );
        assert!(new(&[0; 16], b"worker", &[2; 16], b"controller", None).is_err());
        assert!(new(&[1; 16], b"", &[2; 16], b"controller", None).is_err());
        assert!(matches!(
            new(
                &[1; 16],
                &vec![0; MAX_PEER_ADDRESS_BYTES + 1],
                &[2; 16],
                b"controller",
                None
            ),
            Err(JoinRejection::Limit)
        ));
    }
}
