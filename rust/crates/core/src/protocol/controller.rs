// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure controller contracts shared by the distributed engine and the
//! Kubernetes control plane.
//!
//! - [`PrivateBootstrapMaterial`]: the bounded private launcher handoff shared
//!   by local, SLURM and Kubernetes roles. These bytes are never a locator, run
//!   envelope, diagnostic response or argv. The controller descriptor is
//!   deliberately absent: the executing controller freezes it after planning
//!   and serves authenticated metadata on its Velo host.
//! - [`ArtifactTlsIdentity`]: the per-run artifact-channel TLS identity whose
//!   certificate pin and controller-only key travel in that handoff.
//! - [`encode_controller_projection`]/[`decode_controller_projection`]: the
//!   versioned secret-free controller input a public ConfigMap carries.
//! - [`join`]: the admission vocabulary (trust mode, rejection reasons, run
//!   token) and the secret-free run projection these contracts are built from.
//!
//! Acquiring the handoff (environment, private files, inherited descriptors)
//! and every network seam stay with the distributed engine.

pub mod join;

use std::fmt;
use std::sync::Arc;

use anyhow::Context as _;
use rand::TryRngCore;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};

use self::join::projection::{LocalSecretSlots, MAX_RUN_BYTES, SecretFreeRun};
use self::join::{JoinRejection, RunToken, TrustMode};

const MAGIC: &[u8; 8] = b"AIPRFJ01";
const VERSION: u8 = 1;
/// Conservative per-value environment bound below Linux's per-string limit.
/// Larger material must use the automatic private FD/file/Secret transport.
pub const MAX_PRIVATE_BOOTSTRAP_ENV_BYTES: usize = 64 * 1024;
const MAX_CERTIFICATE_BYTES: usize = 16 * 1024;
const MAX_PRIVATE_KEY_BYTES: usize = 16 * 1024;
/// Bytes before the first length-prefixed field: magic, version, run id, trust
/// mode, and the 16-byte token. The one owner of the header boundary that both
/// [`PrivateBootstrapMaterial::decode_private`] and [`raw_execution_slots`] slice at.
const HEADER_BYTES: usize = 8 + 1 + 16 + 1 + 16;
const FIXED_BYTES: usize = HEADER_BYTES + 4 + 4 + 4;
/// Maximum private material size, checked before allocation and decoding.
pub const MAX_PRIVATE_BOOTSTRAP_BYTES: usize =
    FIXED_BYTES + MAX_RUN_BYTES + MAX_CERTIFICATE_BYTES + MAX_PRIVATE_KEY_BYTES;

/// Per-run bootstrap material, independently delivered before any network join.
/// No derived Debug or Serialize implementation can accidentally expose it.
#[derive(Clone)]
pub struct PrivateBootstrapMaterial {
    run_id: [u8; 16],
    trust: TrustMode,
    token: RunToken,
    execution_slots: LocalSecretSlots,
    artifact_certificate: Vec<u8>,
    artifact_private_key: Vec<u8>,
}

impl fmt::Debug for PrivateBootstrapMaterial {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PrivateBootstrapMaterial")
            .field("trust", &self.trust)
            .field("execution_slots", &self.execution_slots)
            .field(
                "has_artifact_identity",
                &!self.artifact_certificate.is_empty(),
            )
            .finish_non_exhaustive()
    }
}

impl PrivateBootstrapMaterial {
    /// Mint independent OS-random public run identity and private 128-bit PSK.
    /// TLS material, when needed, is attached before the handoff is published.
    pub fn generate(
        trust: TrustMode,
        execution_slots: LocalSecretSlots,
    ) -> Result<Self, JoinRejection> {
        let mut run_id = [0; 16];
        rand::rngs::OsRng
            .try_fill_bytes(&mut run_id)
            .map_err(|_| JoinRejection::Authentication)?;
        Self::new(run_id, trust, RunToken::generate()?, execution_slots)
    }

    /// Construct independently supplied per-run material. Zero run ids refuse.
    pub fn new(
        run_id: [u8; 16],
        trust: TrustMode,
        token: RunToken,
        execution_slots: LocalSecretSlots,
    ) -> Result<Self, JoinRejection> {
        if run_id == [0; 16] {
            return Err(JoinRejection::InvalidData);
        }
        execution_slots.encode_private()?;
        Ok(Self {
            run_id,
            trust,
            token,
            execution_slots,
            artifact_certificate: Vec::new(),
            artifact_private_key: Vec::new(),
        })
    }

    /// Attach the independently distributed TLS pin and controller-only key of
    /// a validated identity; the key bytes never leave this module otherwise.
    pub fn with_artifact_identity(
        mut self,
        identity: &ArtifactTlsIdentity,
    ) -> Result<Self, JoinRejection> {
        if identity.certificate_der.is_empty()
            || identity.certificate_der.len() > MAX_CERTIFICATE_BYTES
            || identity.private_key_der.len() > MAX_PRIVATE_KEY_BYTES
        {
            return Err(JoinRejection::Limit);
        }
        self.artifact_certificate = identity.certificate_der.clone();
        self.artifact_private_key = identity.private_key_der.clone();
        Ok(self)
    }

    /// Worker handoff keeps the independently provisioned pin, never the TLS key.
    /// Re-extracted partition slots preserve exact authored execution credentials.
    pub fn for_worker(&self, execution_slots: LocalSecretSlots) -> Result<Self, JoinRejection> {
        execution_slots.encode_private()?;
        Ok(Self {
            run_id: self.run_id,
            trust: self.trust,
            token: self.token.clone(),
            execution_slots,
            artifact_certificate: self.artifact_certificate.clone(),
            artifact_private_key: Vec::new(),
        })
    }

    /// Independent public run identity. Suitable for locator fencing only.
    pub fn run_id(&self) -> [u8; 16] {
        self.run_id
    }

    /// Fixed-width public identity for all launcher ranks and locator scopes.
    pub fn public_run_id(&self) -> String {
        encode_hex(&self.run_id)
    }

    /// Exact selected mode; a missing/mismatched mode must not downgrade.
    pub fn trust(&self) -> TrustMode {
        self.trust
    }

    /// Admission PSK, retained privately for the process-lifetime session.
    pub fn token(&self) -> &RunToken {
        &self.token
    }

    /// Independently delivered execution values, never envelope data.
    pub fn execution_slots(&self) -> &LocalSecretSlots {
        &self.execution_slots
    }

    /// Independently provisioned artifact pin, not learned after token disclosure.
    pub fn artifact_certificate(&self) -> &[u8] {
        &self.artifact_certificate
    }

    /// Controller-only TLS private key. Worker acquisition must reject this field.
    pub fn artifact_private_key(&self) -> &[u8] {
        &self.artifact_private_key
    }

    /// Validate a worker handoff before any network activity.
    pub fn validate_worker(&self) -> Result<(), JoinRejection> {
        if !self.artifact_private_key.is_empty() {
            return Err(JoinRejection::InvalidData);
        }
        Ok(())
    }

    /// Encode only for inherited FD, private job environment or projected Secret.
    pub fn encode_private(&self) -> Result<Vec<u8>, JoinRejection> {
        let slots = self.execution_slots.encode_private()?;
        let mut bytes = Vec::with_capacity(
            FIXED_BYTES
                + slots.len()
                + self.artifact_certificate.len()
                + self.artifact_private_key.len(),
        );
        bytes.extend_from_slice(MAGIC);
        bytes.push(VERSION);
        bytes.extend_from_slice(&self.run_id);
        bytes.push(match self.trust {
            TrustMode::Token => 0,
            TrustMode::Mac => 1,
        });
        // Explicit private serialization is the only PSK exposure here.
        let token = self.token.expose_private();
        bytes.extend_from_slice(&decode_hex(&token)?);
        for value in [
            &slots,
            &self.artifact_certificate,
            &self.artifact_private_key,
        ] {
            bytes.extend_from_slice(&(value.len() as u32).to_le_bytes());
            bytes.extend_from_slice(value);
        }
        if bytes.len() > MAX_PRIVATE_BOOTSTRAP_BYTES {
            return Err(JoinRejection::Limit);
        }
        Ok(bytes)
    }

    /// Strict bounded framing: no trailing fields, implicit mode or partial reads.
    pub fn decode_private(bytes: &[u8]) -> Result<Self, JoinRejection> {
        if bytes.len() > MAX_PRIVATE_BOOTSTRAP_BYTES {
            return Err(JoinRejection::Limit);
        }
        if bytes.len() < FIXED_BYTES || &bytes[..8] != MAGIC || bytes[8] != VERSION {
            return Err(JoinRejection::InvalidData);
        }
        let run_id = bytes[9..25]
            .try_into()
            .map_err(|_| JoinRejection::InvalidData)?;
        let trust = match bytes[25] {
            0 => TrustMode::Token,
            1 => TrustMode::Mac,
            _ => return Err(JoinRejection::InvalidTrust),
        };
        let token = RunToken::parse(&encode_hex(&bytes[26..42]))?;
        let mut remaining = &bytes[HEADER_BYTES..];
        let slots = take_field(&mut remaining, MAX_RUN_BYTES)?;
        let certificate = take_field(&mut remaining, MAX_CERTIFICATE_BYTES)?;
        let key = take_field(&mut remaining, MAX_PRIVATE_KEY_BYTES)?;
        if !remaining.is_empty() || (!key.is_empty() && certificate.is_empty()) {
            return Err(JoinRejection::InvalidData);
        }
        let mut material = Self::new(
            run_id,
            trust,
            token,
            LocalSecretSlots::decode_private(slots)?,
        )?;
        material.artifact_certificate = certificate.to_vec();
        material.artifact_private_key = key.to_vec();
        Ok(material)
    }

    /// Check the public trust and run-id environment values a launcher also
    /// exported against this private material. Absent values keep the private
    /// selection; a present value must match exactly.
    pub fn validate_public_values(
        &self,
        trust: Option<&std::ffi::OsStr>,
        run_id: Option<&std::ffi::OsStr>,
    ) -> Result<(), JoinRejection> {
        // Absence retains the privately selected mode/id. In particular a
        // missing public trust variable must not downgrade private MAC to token.
        if let Some(trust) = trust {
            let value = trust.to_str().ok_or(JoinRejection::InvalidTrust)?;
            if TrustMode::parse(Some(value))? != self.trust {
                return Err(JoinRejection::TrustMismatch);
            }
        }
        if let Some(run_id) = run_id {
            let value = run_id.to_str().ok_or(JoinRejection::RunMismatch)?;
            if value.len() != 32 {
                return Err(JoinRejection::RunMismatch);
            }
            let bytes = decode_hex(value).map_err(|_| JoinRejection::RunMismatch)?;
            if bytes.as_slice() != self.run_id {
                return Err(JoinRejection::RunMismatch);
            }
        }
        Ok(())
    }

    /// ASCII private-environment transport of the same versioned bytes.
    pub fn encode_private_environment(&self) -> Result<String, JoinRejection> {
        let bytes = self.encode_private()?;
        if bytes.len() > MAX_PRIVATE_BOOTSTRAP_ENV_BYTES / 2 {
            return Err(JoinRejection::Limit);
        }
        Ok(encode_hex(&bytes))
    }

    /// Decode private environment without reflecting input in an error.
    pub fn decode_private_environment(value: &str) -> Result<Self, JoinRejection> {
        if value.len() > MAX_PRIVATE_BOOTSTRAP_ENV_BYTES {
            return Err(JoinRejection::Limit);
        }
        Self::decode_private(&decode_hex(value)?)
    }
}

/// The raw framed execution-slot field from an encoded private bootstrap blob.
///
/// A borrowed view over the caller's bytes rather than a retained copy: the
/// 409 re-verification compares the stored slot framing against the requested
/// bytes, and `PrivateBootstrapMaterial` parses its slots into a map on decode,
/// so re-encoding them would compare canonical bytes against raw ones and
/// accept a Secret whose framing differs only in whitespace or key order.
///
/// Returns the field exactly as it was framed, with no normalization.
pub fn raw_execution_slots(bytes: &[u8]) -> Result<&[u8], JoinRejection> {
    if bytes.len() > MAX_PRIVATE_BOOTSTRAP_BYTES
        || bytes.len() < FIXED_BYTES
        || &bytes[..8] != MAGIC
        || bytes[8] != VERSION
    {
        return Err(JoinRejection::InvalidData);
    }
    let mut remaining = &bytes[HEADER_BYTES..];
    take_field(&mut remaining, MAX_RUN_BYTES)
}

fn take_field<'a>(remaining: &mut &'a [u8], limit: usize) -> Result<&'a [u8], JoinRejection> {
    let length = remaining.get(..4).ok_or(JoinRejection::InvalidData)?;
    let length =
        u32::from_le_bytes(length.try_into().map_err(|_| JoinRejection::InvalidData)?) as usize;
    if length > limit {
        return Err(JoinRejection::Limit);
    }
    let value = remaining
        .get(4..4 + length)
        .ok_or(JoinRejection::InvalidData)?;
    *remaining = &remaining[4 + length..];
    Ok(value)
}

fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        output.push(HEX[(byte >> 4) as usize] as char);
        output.push(HEX[(byte & 15) as usize] as char);
    }
    output
}

fn decode_hex(value: &str) -> Result<Vec<u8>, JoinRejection> {
    if !value.len().is_multiple_of(2) || !value.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(JoinRejection::InvalidData);
    }
    let digit = |byte: u8| {
        if byte <= b'9' {
            byte - b'0'
        } else {
            byte.to_ascii_lowercase() - b'a' + 10
        }
    };
    Ok(value
        .as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| digit(pair[0]) * 16 + digit(pair[1]))
        .collect())
}

/// TLS server name the artifact channel's self-signed certificate is issued
/// for and every worker verifies against the independently delivered pin.
pub const ARTIFACT_TLS_SERVER_NAME: &str = "aiperf-distributed-artifact.invalid";

/// Per-run artifact identity generated before private launcher delivery.
/// Workers receive only the certificate; the controller retains the private key.
pub struct ArtifactTlsIdentity {
    certificate_der: Vec<u8>,
    private_key_der: Vec<u8>,
    server_config: Arc<rustls::ServerConfig>,
}

impl fmt::Debug for ArtifactTlsIdentity {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("ArtifactTlsIdentity(<redacted>)")
    }
}

impl ArtifactTlsIdentity {
    /// Generate a fresh identity once per run, before workers are launched.
    pub fn generate() -> anyhow::Result<Self> {
        let rcgen::CertifiedKey { cert, key_pair } =
            rcgen::generate_simple_self_signed(vec![ARTIFACT_TLS_SERVER_NAME.to_owned()])
                .map_err(|_| anyhow::anyhow!("generating per-run artifact TLS identity"))?;
        Self::from_private(cert.der().as_ref(), &key_pair.serialize_der())
    }

    /// Validate bounded DER and the certificate/key pairing before any listener.
    /// Errors never expose supplied certificate or private-key material.
    pub fn from_private(certificate_der: &[u8], private_key_der: &[u8]) -> anyhow::Result<Self> {
        anyhow::ensure!(
            !certificate_der.is_empty()
                && certificate_der.len() <= MAX_CERTIFICATE_BYTES
                && !private_key_der.is_empty()
                && private_key_der.len() <= MAX_PRIVATE_KEY_BYTES,
            "invalid artifact TLS identity size"
        );
        let certificate = CertificateDer::from(certificate_der.to_vec());
        let private_key = PrivateKeyDer::try_from(private_key_der.to_vec())
            .map_err(|_| anyhow::anyhow!("invalid artifact TLS private key"))?;
        let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
        let server_config = rustls::ServerConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .map_err(|_| anyhow::anyhow!("artifact TLS protocols unavailable"))?
            .with_no_client_auth()
            .with_single_cert(vec![certificate], private_key)
            .map_err(|_| anyhow::anyhow!("invalid artifact TLS certificate/key pairing"))?;
        Ok(Self {
            certificate_der: certificate_der.to_vec(),
            private_key_der: private_key_der.to_vec(),
            server_config: Arc::new(server_config),
        })
    }

    /// Public pin independently delivered before plaintext token admission.
    pub fn certificate_der(&self) -> &[u8] {
        &self.certificate_der
    }

    /// The validated server configuration the artifact listener accepts with.
    /// Shared, so the listener never needs the private key bytes.
    pub fn server_config(&self) -> Arc<rustls::ServerConfig> {
        Arc::clone(&self.server_config)
    }
}

/// Discriminator for generated controller inputs; bare BenchmarkRun remains an external input.
pub const CONTROLLER_PROJECTION_KIND: &str = "aiperf.controller-projection";

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ControllerProjectionWire {
    kind: String,
    version: u16,
    // The validated projection bytes are the exact carrier: a nested Value
    // would normalize raw records text in both directions.
    projection: Box<serde_json::value::RawValue>,
}

/// Encode only a secret-free, versioned controller input for a public ConfigMap.
pub fn encode_controller_projection(projection: &SecretFreeRun) -> anyhow::Result<String> {
    let bytes = projection.encode()?;
    let text = std::str::from_utf8(&bytes).context("projection encoding is not UTF-8")?;
    let raw = serde_json::value::RawValue::from_string(text.to_owned())
        .context("projection encoding is not valid JSON")?;
    let encoded = serde_json::to_string(&ControllerProjectionWire {
        kind: CONTROLLER_PROJECTION_KIND.to_owned(),
        version: 1,
        projection: raw,
    })?;
    anyhow::ensure!(
        encoded.len() <= MAX_RUN_BYTES,
        "controller projection exceeds its byte bound"
    );
    Ok(encoded)
}

/// Decode one explicitly selected projection. Unknown versions or fields never downgrade.
pub fn decode_controller_projection(bytes: &[u8]) -> anyhow::Result<SecretFreeRun> {
    anyhow::ensure!(
        bytes.len() <= MAX_RUN_BYTES,
        "controller projection exceeds its byte bound"
    );
    let text = std::str::from_utf8(bytes)
        .map_err(|_| anyhow::anyhow!("invalid controller projection encoding"))?;
    anyhow::ensure!(
        !crate::model::exchange::redact::json_has_duplicate_keys(text),
        "duplicate controller projection field"
    );
    let wire: ControllerProjectionWire = serde_json::from_slice(bytes)
        .map_err(|_| anyhow::anyhow!("invalid controller projection framing"))?;
    anyhow::ensure!(
        wire.kind == CONTROLLER_PROJECTION_KIND && wire.version == 1,
        "unknown controller projection kind or version"
    );
    SecretFreeRun::decode(wire.projection.get().as_bytes()).map_err(anyhow::Error::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn material(trust: TrustMode) -> PrivateBootstrapMaterial {
        let mut material = PrivateBootstrapMaterial::new(
            [7; 16],
            trust,
            RunToken::parse("000102030405060708090a0b0c0d0e0f").unwrap(),
            LocalSecretSlots::decode_private(
                br#"{"/cfg/endpoint/api_key":"private-execution-value"}"#,
            )
            .unwrap(),
        )
        .unwrap();
        // Handcrafted bytes: the codec frames the pin and key without parsing
        // DER, so the byte pins stay readable.
        material.artifact_certificate = vec![1, 2, 3];
        material.artifact_private_key = vec![4, 5, 6];
        material
    }

    #[test]
    fn explicit_public_policy_must_match_private_and_absence_never_downgrades() {
        use std::ffi::OsStr;
        let private = material(TrustMode::Mac);
        assert!(private.validate_public_values(None, None).is_ok());
        assert_eq!(private.trust(), TrustMode::Mac);
        assert!(
            private
                .validate_public_values(
                    Some(OsStr::new("mac")),
                    Some(OsStr::new(&private.public_run_id().to_uppercase()))
                )
                .is_ok()
        );
        assert_eq!(
            private.validate_public_values(Some(OsStr::new("token")), None),
            Err(JoinRejection::TrustMismatch)
        );
        assert_eq!(
            private.validate_public_values(Some(OsStr::new("MAC")), None),
            Err(JoinRejection::InvalidTrust)
        );
        assert_eq!(
            private
                .validate_public_values(None, Some(OsStr::new("00000000000000000000000000000000"))),
            Err(JoinRejection::RunMismatch)
        );
        assert_eq!(
            private.validate_public_values(None, Some(OsStr::new(""))),
            Err(JoinRejection::RunMismatch)
        );
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStringExt;
            let invalid = std::ffi::OsString::from_vec(vec![0xff]);
            assert_eq!(
                private.validate_public_values(Some(&invalid), None),
                Err(JoinRejection::InvalidTrust)
            );
            assert_eq!(
                private.validate_public_values(None, Some(&invalid)),
                Err(JoinRejection::RunMismatch)
            );
        }
    }

    #[test]
    fn default_mint_is_token_with_independent_fresh_run_and_psk() {
        let first =
            PrivateBootstrapMaterial::generate(TrustMode::default(), LocalSecretSlots::default())
                .unwrap();
        let second =
            PrivateBootstrapMaterial::generate(TrustMode::default(), LocalSecretSlots::default())
                .unwrap();
        assert_eq!(first.trust(), TrustMode::Token);
        assert_ne!(first.run_id(), second.run_id());
        assert_ne!(
            first.token().expose_private(),
            second.token().expose_private()
        );
        assert_ne!(first.public_run_id(), first.token().expose_private());
    }

    /// The token-mode controller framing of [`material`]: magic, version, run
    /// id, trust byte, PSK, then the length-prefixed slots, certificate and key.
    const CONTROLLER_TOKEN_GOLDEN: &str = "41495052464a3031010707070707070707070707070707070700000102030405060708090a0b0c0d0e0f330000007b222f6366672f656e64706f696e742f6170695f6b6579223a22707269766174652d657865637574696f6e2d76616c7565227d0300000001020303000000040506";
    /// The same material in MAC mode: only the trust byte differs.
    const CONTROLLER_MAC_GOLDEN: &str = "41495052464a3031010707070707070707070707070707070701000102030405060708090a0b0c0d0e0f330000007b222f6366672f656e64706f696e742f6170695f6b6579223a22707269766174652d657865637574696f6e2d76616c7565227d0300000001020303000000040506";
    /// The MAC-mode worker handoff: the certificate pin stays, the key field is empty.
    const WORKER_MAC_GOLDEN: &str = "41495052464a3031010707070707070707070707070707070701000102030405060708090a0b0c0d0e0f330000007b222f6366672f656e64706f696e742f6170695f6b6579223a22707269766174652d657865637574696f6e2d76616c7565227d0300000001020300000000";

    #[test]
    fn private_framing_is_byte_pinned() {
        for (trust, golden) in [
            (TrustMode::Token, CONTROLLER_TOKEN_GOLDEN),
            (TrustMode::Mac, CONTROLLER_MAC_GOLDEN),
        ] {
            let controller = material(trust);
            let bytes = decode_hex(golden).unwrap();
            assert_eq!(controller.encode_private().unwrap(), bytes);
            assert_eq!(controller.encode_private_environment().unwrap(), golden);
            let decoded = PrivateBootstrapMaterial::decode_private(&bytes).unwrap();
            assert_eq!(decoded.encode_private().unwrap(), bytes);
            assert_eq!(decoded.run_id(), [7; 16]);
            assert_eq!(decoded.trust(), trust);
            assert_eq!(
                decoded.token().expose_private(),
                "000102030405060708090a0b0c0d0e0f"
            );
            assert_eq!(decoded.artifact_certificate(), [1, 2, 3]);
            assert_eq!(decoded.artifact_private_key(), [4, 5, 6]);
            assert_eq!(
                raw_execution_slots(&bytes).unwrap(),
                br#"{"/cfg/endpoint/api_key":"private-execution-value"}"#
            );
        }
        let worker = material(TrustMode::Mac)
            .for_worker(material(TrustMode::Mac).execution_slots().clone())
            .unwrap();
        assert_eq!(
            worker.encode_private().unwrap(),
            decode_hex(WORKER_MAC_GOLDEN).unwrap()
        );
        assert_eq!(
            PrivateBootstrapMaterial::decode_private(&decode_hex(WORKER_MAC_GOLDEN).unwrap())
                .unwrap()
                .encode_private()
                .unwrap(),
            decode_hex(WORKER_MAC_GOLDEN).unwrap()
        );
    }

    #[test]
    fn private_roundtrip_and_worker_key_separation() {
        for trust in [TrustMode::Token, TrustMode::Mac] {
            let controller = material(trust);
            let encoded = controller.encode_private().unwrap();
            let decoded = PrivateBootstrapMaterial::decode_private(&encoded).unwrap();
            assert_eq!(decoded.encode_private().unwrap(), encoded);
            assert!(decoded.validate_worker().is_err());
            let worker = controller
                .for_worker(controller.execution_slots().clone())
                .unwrap();
            assert!(worker.validate_worker().is_ok());
            assert_eq!(
                worker.artifact_certificate(),
                controller.artifact_certificate()
            );
            assert!(worker.artifact_private_key().is_empty());
            assert_eq!(worker.public_run_id(), "07070707070707070707070707070707");
            assert_ne!(worker.public_run_id(), worker.token().expose_private());
            assert_eq!(
                PrivateBootstrapMaterial::decode_private_environment(
                    &worker.encode_private_environment().unwrap()
                )
                .unwrap()
                .encode_private()
                .unwrap(),
                worker.encode_private().unwrap()
            );
        }
    }

    #[test]
    fn environment_size_refuses_before_exec_while_private_file_codec_stays_available() {
        let value = "x".repeat(MAX_PRIVATE_BOOTSTRAP_ENV_BYTES);
        let slots = LocalSecretSlots::decode_private(
            &serde_json::to_vec(&std::collections::BTreeMap::from([(
                "/cfg/endpoint/api_key",
                value,
            )]))
            .unwrap(),
        )
        .unwrap();
        let material = PrivateBootstrapMaterial::generate(TrustMode::Token, slots).unwrap();
        assert_eq!(
            material.encode_private_environment().unwrap_err(),
            JoinRejection::Limit
        );
        let bytes = material.encode_private().unwrap();
        assert!(PrivateBootstrapMaterial::decode_private(&bytes).is_ok());
        assert_eq!(
            PrivateBootstrapMaterial::decode_private_environment(
                &"0".repeat(MAX_PRIVATE_BOOTSTRAP_ENV_BYTES + 2)
            )
            .unwrap_err(),
            JoinRejection::Limit
        );
    }

    #[test]
    fn malformed_private_material_is_bounded_and_redacted() {
        let valid = material(TrustMode::Token).encode_private().unwrap();
        for length in 0..valid.len() {
            assert!(PrivateBootstrapMaterial::decode_private(&valid[..length]).is_err());
        }
        let mut trailing = valid.clone();
        trailing.push(0);
        assert!(PrivateBootstrapMaterial::decode_private(&trailing).is_err());
        let mut oversized = valid.clone();
        oversized[42..46].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(
            PrivateBootstrapMaterial::decode_private(&oversized).unwrap_err(),
            JoinRejection::Limit
        );
        assert!(PrivateBootstrapMaterial::decode_private_environment("secret-not-hex").is_err());
        let debug = format!("{:?}", material(TrustMode::Mac));
        assert!(!debug.contains("private-execution-value"));
        assert!(!debug.contains("0001020304050607"));
    }

    #[test]
    fn prepared_tls_identity_validates_pairing_and_redacts_private_material() {
        let identity = ArtifactTlsIdentity::generate().unwrap();
        let restored = ArtifactTlsIdentity::from_private(
            identity.certificate_der(),
            &identity.private_key_der,
        )
        .unwrap();
        assert_eq!(restored.certificate_der(), identity.certificate_der());
        assert_eq!(format!("{identity:?}"), "ArtifactTlsIdentity(<redacted>)");
        let other = ArtifactTlsIdentity::generate().unwrap();
        assert!(
            ArtifactTlsIdentity::from_private(identity.certificate_der(), &other.private_key_der)
                .is_err()
        );
        assert!(ArtifactTlsIdentity::from_private(&[], &identity.private_key_der).is_err());
        assert!(
            ArtifactTlsIdentity::from_private(&vec![0; 16 * 1024 + 1], &identity.private_key_der)
                .is_err()
        );
        for error in [
            ArtifactTlsIdentity::from_private(identity.certificate_der(), &other.private_key_der)
                .unwrap_err(),
            ArtifactTlsIdentity::from_private(identity.certificate_der(), &[0x30, 0x03, 1, 2, 3])
                .unwrap_err(),
        ] {
            let rendered = format!("{error:#} {error:?}");
            assert!(!rendered.contains("0x30"), "{rendered}");
            assert!(!rendered.contains("[48, 3"), "{rendered}");
        }
    }

    #[test]
    fn attached_artifact_identity_frames_the_identity_bytes_exactly() {
        let identity = ArtifactTlsIdentity::generate().unwrap();
        let attached = material(TrustMode::Mac)
            .with_artifact_identity(&identity)
            .unwrap();
        let mut handcrafted = material(TrustMode::Mac);
        handcrafted.artifact_certificate = identity.certificate_der.clone();
        handcrafted.artifact_private_key = identity.private_key_der.clone();
        assert_eq!(
            attached.encode_private().unwrap(),
            handcrafted.encode_private().unwrap()
        );
        let decoded =
            PrivateBootstrapMaterial::decode_private(&attached.encode_private().unwrap()).unwrap();
        assert_eq!(decoded.artifact_certificate(), identity.certificate_der());
        assert_eq!(decoded.artifact_private_key(), identity.private_key_der);
        assert!(
            ArtifactTlsIdentity::from_private(
                decoded.artifact_certificate(),
                decoded.artifact_private_key()
            )
            .is_ok()
        );
    }

    fn run() -> crate::config::model::run::BenchmarkRun {
        crate::config::model::run::BenchmarkRun {
            benchmark_id: "credential-boundary".into(),
            artifact_dir: "/tmp/artifacts".into(),
            cfg: crate::config::model::BenchmarkConfig {
                endpoint: Some(crate::config::model::endpoint::Endpoint::materialized(
                    "chat",
                    vec!["http://llm.test:8000".to_owned()],
                )),
                ..Default::default()
            },
            cli_command: None,
            label: String::new(),
            random_seed: Some(42),
            planned_replay_traces: Default::default(),
            authored_corpus_bounds: None,
            sweep_id: None,
            trial: 0,
            variation: None,
            variables: Default::default(),
        }
    }

    /// The public ConfigMap encoding of [`run`]'s secret-free projection.
    const CONTROLLER_PROJECTION_GOLDEN: &str = r#"{"kind":"aiperf.controller-projection","version":1,"projection":{"run":{"benchmark_id":"credential-boundary","artifact_dir":"/tmp/artifacts","cfg":{"endpoint":{"urls":["http://llm.test:8000"],"url_strategy":"round_robin","type":"chat","streaming":false,"allow_empty_content":false,"use_legacy_max_tokens":false,"use_server_token_count":false,"per_chunk_usage":false,"timeout_seconds":21600.0,"read_idle_timeout":0.0,"connection_reuse":"pooled","ssl_verify":true,"connection_limit":2500,"keepalive_timeout":300.0,"max_connect_retries":0,"connect_retry_backoff_seconds":0.0,"download_video_content":false,"polling_interval_seconds":0.1,"extra":{},"headers":{},"http2":false,"wait_for_model_timeout":0.0,"wait_for_model_interval":5.0,"wait_for_model_mode":"inference","proxy_from_env":false},"logging":{"level":"INFO"},"accuracy":null,"agent":null,"endpoint_profiles":{},"scenario":null,"replay_engine":null,"ignore_trace_delays":false,"unsafe_override":false},"cli_command":null,"label":"","random_seed":42,"planned_replay_traces":[],"sweep_id":null,"trial":0,"variation":null,"variables":{}},"slots":[]}}"#;

    #[test]
    fn controller_projection_encoding_is_byte_pinned() {
        let (projection, _) = SecretFreeRun::extract(&run()).unwrap();
        let public = encode_controller_projection(&projection).unwrap();
        assert_eq!(public, CONTROLLER_PROJECTION_GOLDEN);
        let decoded =
            decode_controller_projection(CONTROLLER_PROJECTION_GOLDEN.as_bytes()).unwrap();
        assert_eq!(
            encode_controller_projection(&decoded).unwrap(),
            CONTROLLER_PROJECTION_GOLDEN
        );
    }

    #[test]
    fn controller_projection_refuses_unknown_duplicate_and_malformed_framing() {
        let (projection, _) = SecretFreeRun::extract(&run()).unwrap();
        let public = encode_controller_projection(&projection).unwrap();
        for altered in [
            public.replacen("\"version\":1", "\"version\":2", 1),
            public.replacen("\"version\":1", "\"version\":1,\"version\":1", 1),
            public.replacen("\"version\":1", "\"version\":1,\"unknown\":true", 1),
            "{\"kind\":\"aiperf.controller-projection\"}".into(),
        ] {
            assert!(decode_controller_projection(altered.as_bytes()).is_err());
        }
    }
}
