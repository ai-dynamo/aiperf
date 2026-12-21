// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed, reversible run projection; export redaction is not a transport codec.
//!
//! The run stays a strict `BenchmarkRun`, but is never exposed for execution
//! until every declared local slot is restored. Recursive credential-name and
//! URL scanning covers the default endpoint, endpoint profiles, telemetry,
//! exporters, dataset/plugin bags, variables and nested request extras. Unknown
//! non-string credential shapes and duplicate map keys are refused, not erased.
//! Ambient credentials (including SigV4's environment chain) remain local and
//! are never synthesized into an unauthored slot.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io::{self, Write};
use std::sync::LazyLock;

use crate::config::model::dataset::Dataset;
use crate::config::model::run::BenchmarkRun;
use crate::config::redact::credential_field;
#[cfg(test)]
use crate::config::redact::{contains_credential_value, endpoint_template_contains_credentials};
use crate::config::redact::{
    endpoint_template_text_contains_credentials, is_bag, is_benign_template_generation_key,
};
use crate::fsio::raw_json::DuplicatePolicy;
use crate::fsio::raw_json::KeyToken;
use crate::fsio::raw_json::RawJsonError;
use crate::fsio::raw_json::RawJsonLimits;
use crate::fsio::raw_json::Span;
use crate::fsio::raw_json::Visitor;
use crate::fsio::raw_json::overlay_strings;
use crate::fsio::raw_json::visit;
use crate::model::exchange::redact::ENV_REDACTED_VALUE;
use crate::model::exchange::redact::LOCAL_SECRET_VALUE;
use crate::model::exchange::redact::REDACTED_VALUE;
use crate::model::exchange::redact::SecretValues;
use crate::model::exchange::redact::is_sensitive_header_name;
use crate::model::exchange::redact::is_sensitive_query_parameter_name;
use crate::model::exchange::redact::json_has_duplicate_keys;
use crate::model::exchange::redact::redact_cli_command;
use crate::model::exchange::redact::redact_url;
use crate::model::report::metric_tag::MetricTagId;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use serde_json::value::RawValue;

use super::JoinRejection;

#[cfg(test)]
mod tests;

/// Maximum secret-free envelope or private credential-bundle byte size.
pub const MAX_RUN_BYTES: usize = 8 * 1024 * 1024;
/// Maximum encoded credit peer plan (the join reply's separately-bounded plan
/// section), independent of the partition budget.
pub const MAX_PLAN_BYTES: usize = 4 * 1024 * 1024;
/// Maximum credential slots per run; bounds restoration and slot metadata.
pub const MAX_SECRET_SLOTS: usize = 4096;
const MAX_PATH_BYTES: usize = 2048;
const MAX_DEPTH: usize = 96;
/// The slot substitution marker — the shared redaction constant, so the join
/// projection and the admission credential-parity check never drift on its
/// spelling.
const PLACEHOLDER: &str = LOCAL_SECRET_VALUE;

/// One authored string credential slot, addressed by an escaped JSON pointer.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SecretSlot {
    path: String,
    // Binds public URL topology without revealing userinfo or signed query values.
    public_url: Option<String>,
}
/// JSON pointer for one endpoint header's exact credential slot.
pub fn endpoint_header_slot_path(name: &str) -> String {
    pointer("/cfg/endpoint/headers", name)
}

impl SecretSlot {
    /// Stable pointer used by private per-process credential delivery.
    pub fn path(&self) -> &str {
        &self.path
    }

    /// The redacted public form binding this slot's URL topology, when the
    /// slot was captured from a URL-shaped value. It carries no userinfo or
    /// signed query value, so it is safe to compare against an injected URL's
    /// credential-free canonical reference.
    pub fn public_url(&self) -> Option<&str> {
        self.public_url.as_deref()
    }
}

/// Non-serializable-by-default, redacted process-local credential material.
#[derive(Clone, Default)]
pub struct LocalSecretSlots(BTreeMap<String, String>);
impl fmt::Debug for LocalSecretSlots {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LocalSecretSlots")
            .field("count", &self.0.len())
            .finish_non_exhaustive()
    }
}

/// Whether a JSON pointer selects an authored dataset path whose credentials
/// may be restored from a private execution slot.
pub fn is_dataset_path_slot(path: &str) -> bool {
    matches!(
        path.split('/').collect::<Vec<_>>().as_slice(),
        ["", "cfg", "datasets" | "input_config_datasets", _, "path"]
    ) || path == "/cfg/dataset/path"
}

impl LocalSecretSlots {
    /// Preserve private-slot provenance through execution diagnostics and raw
    /// exports, including bearer and raw/decoded URL credential components.
    pub fn secret_values(&self) -> SecretValues {
        secret_inventory(self)
    }

    /// Encode only redaction inventory values for a private inherited execution
    /// FD. This is not a restoration bundle: slot paths never cross this seam.
    /// Includes the same bearer and URL components as `secret_values`.
    pub fn encode_execution_inventory_private(&self) -> Result<Vec<u8>, JoinRejection> {
        bounded_json(&secret_inventory_values(self))
    }

    /// Whether this exact declared slot path carries a value.
    pub fn contains_path(&self, path: &str) -> bool {
        self.0.contains_key(path)
    }

    /// Whether any dataset or authored-provenance path carries a credential.
    pub fn has_dataset_credentials(&self) -> bool {
        self.0.keys().any(|path| is_dataset_path_slot(path))
    }

    /// Add provenance for an independently restored value without rescanning
    /// the whole run. Generic values are accepted: this is not a substring
    /// admission check, so a one-character or boolean-looking secret cannot
    /// make an otherwise healthy run fail decoding. Empty values add nothing.
    /// The path need not belong to a projection: after such a merge the bundle
    /// is redaction inventory, not a projection-restoration bundle.
    pub fn insert_provenance(&mut self, path: &str, value: String) -> Result<(), JoinRejection> {
        if value.is_empty() {
            return Ok(());
        }
        if !path.starts_with('/') || path.len() > MAX_PATH_BYTES {
            return Err(JoinRejection::Limit);
        }
        if let Some(existing) = self.0.get(path) {
            return if existing == &value {
                Ok(())
            } else {
                Err(JoinRejection::SecretSlots)
            };
        }
        let retained_bytes: usize = self
            .0
            .iter()
            .map(|(key, value)| key.len() + value.len())
            .sum();
        if self.0.len() >= MAX_SECRET_SLOTS
            || path.len().saturating_add(value.len()) > MAX_RUN_BYTES.saturating_sub(retained_bytes)
        {
            return Err(JoinRejection::Limit);
        }
        self.0.insert(path.to_owned(), value);
        Ok(())
    }

    /// Supply one authored slot from an independently private local transport.
    /// This cannot add a credential to an endpoint that authored none.
    pub fn insert(&mut self, slot: &SecretSlot, value: String) -> Result<(), JoinRejection> {
        let retained_bytes: usize = self
            .0
            .iter()
            .map(|(key, value)| key.len() + value.len())
            .sum();
        if self.0.len() >= MAX_SECRET_SLOTS
            || slot.path.len() > MAX_PATH_BYTES
            || !slot.path.starts_with('/')
            || slot.path.len().saturating_add(value.len())
                > MAX_RUN_BYTES.saturating_sub(retained_bytes)
        {
            return Err(JoinRejection::Limit);
        }
        if self.0.contains_key(slot.path()) {
            tracing::debug!(path = slot.path(), "duplicate secret slot path");
            return Err(JoinRejection::SecretSlots);
        }
        self.0.insert(slot.path.clone(), value);
        Ok(())
    }
    /// Remove dataset URL slots from a worker's private bootstrap material.
    ///
    /// Controllers receive the complete bundle. Worker groups receive only
    /// non-dataset credentials plus the public/pinned dataset identity and
    /// landed bytes, so they cannot restore a presigned URL locally.
    #[must_use]
    pub fn without_dataset_credentials(&self) -> Self {
        Self(
            self.0
                .iter()
                .filter(|(path, _)| !is_dataset_path_slot(path))
                .map(|(path, value)| (path.clone(), value.clone()))
                .collect(),
        )
    }

    /// Merge another independently delivered slot bundle without overwriting
    /// existing values. Callers filter dataset paths before this union.
    #[must_use]
    pub fn union(&self, other: &Self) -> Self {
        let mut values = self.0.clone();
        for (path, value) in &other.0 {
            values.entry(path.clone()).or_insert_with(|| value.clone());
        }
        Self(values)
    }

    /// Encode exclusively for a private inherited FD or narrowly projected Secret.
    /// Never send these bytes in a run envelope or store them in a ConfigMap.
    pub fn encode_private(&self) -> Result<Vec<u8>, JoinRejection> {
        bounded_json(&self.0)
    }
    /// Read an independently delivered private bundle; values never enter errors.
    pub fn decode_private(bytes: &[u8]) -> Result<Self, JoinRejection> {
        if bytes.len() > MAX_RUN_BYTES {
            return Err(JoinRejection::Limit);
        }
        let text = std::str::from_utf8(bytes).map_err(|_| JoinRejection::InvalidData)?;
        if json_has_duplicate_keys(text) {
            return Err(JoinRejection::SecretSlots);
        }
        let values: BTreeMap<String, String> =
            serde_json::from_slice(bytes).map_err(|_| JoinRejection::InvalidData)?;
        if values.len() > MAX_SECRET_SLOTS
            || values
                .keys()
                .any(|key| key.len() > MAX_PATH_BYTES || !key.starts_with('/'))
        {
            return Err(JoinRejection::Limit);
        }
        Ok(Self(values))
    }
}

/// Strict transport projection with explicit slots; not an executable run.
#[derive(Clone, Serialize)]
pub struct SecretFreeRun {
    run: BenchmarkRun,
    slots: Vec<SecretSlot>,
}
impl fmt::Debug for SecretFreeRun {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SecretFreeRun")
            .field("secret_slots", &self.slots.len())
            .finish_non_exhaustive()
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RunWire {
    run: BenchmarkRun,
    slots: Vec<SecretSlot>,
}
impl SecretFreeRun {
    /// Extract every recognized authored credential, retaining authored absence.
    /// Unsupported shapes fail before any envelope is returned.
    pub fn extract(run: &BenchmarkRun) -> Result<(Self, LocalSecretSlots), JoinRejection> {
        Self::extract_with_inventory(run, &SecretValues::default())
    }

    /// Also extract provenance-known secrets in otherwise benign fields (for
    /// example environment-sourced X-Tenant headers). Producers must pass their
    /// complete known secret inventory; no name heuristic can infer provenance.
    pub fn extract_with_inventory(
        run: &BenchmarkRun,
        inventory: &SecretValues,
    ) -> Result<(Self, LocalSecretSlots), JoinRejection> {
        Self::extract_inner(run, inventory, false, &BTreeSet::new(), &[])
    }

    /// Project platform-authored redacted credential slots before private pod
    /// material is available. Unresolved values are omitted from the private
    /// bundle; they must be independently supplied before restoration/execution.
    /// Ordinary `extract` remains strict about all unresolved markers.
    pub fn extract_platform(run: &BenchmarkRun) -> Result<(Self, LocalSecretSlots), JoinRejection> {
        Self::extract_platform_with_inventory(run, &SecretValues::default(), &BTreeSet::new())
    }

    /// Combine literal secret provenance with existing redacted default/named
    /// endpoint header slots. The producer must validate independent Secret-backed
    /// delivery for the exact paths; marker values are never an inventory seed.
    pub fn extract_platform_with_inventory(
        run: &BenchmarkRun,
        inventory: &SecretValues,
        paths: &BTreeSet<String>,
    ) -> Result<(Self, LocalSecretSlots), JoinRejection> {
        Self::extract_inner(run, inventory, true, paths, &[])
    }

    fn extract_inner(
        run: &BenchmarkRun,
        inventory: &SecretValues,
        platform: bool,
        paths: &BTreeSet<String>,
        landed_dataset_slots: &[SecretSlot],
    ) -> Result<(Self, LocalSecretSlots), JoinRejection> {
        // The decoded view below is inspection and ordinary-content authority;
        // records members keep their authored bytes through the records-local
        // codec, with exactly the declared credential token spans substituted.
        let backing = collect_records(run);
        let mut value = typed_value(run)?;
        // Landed workers keep the authenticated public dataset identities. Seeding
        // only those public slot descriptors lets the ordinary round-trip
        // proof preserve them without treating them as unresolved credentials.
        let mut slots = landed_dataset_slots.to_vec();
        let mut secrets = LocalSecretSlots::default();
        for path in paths {
            let parts: Vec<_> = path.split('/').collect();
            let is_header_path = matches!(parts.as_slice(),
                ["", "cfg", "endpoint", "headers", name] if !name.is_empty()
            ) || matches!(parts.as_slice(),
                ["", "cfg", "endpoint_profiles", profile, "headers", name] if !profile.is_empty() && !name.is_empty()
            );
            let target = value.pointer_mut(path).ok_or(JoinRejection::SecretSlots)?;
            if !platform
                || !is_header_path
                || !target
                    .as_str()
                    .is_some_and(|text| text.contains(REDACTED_VALUE))
            {
                return Err(JoinRejection::SecretSlots);
            }
            add_slot(target, path, &mut slots, &mut secrets, true)?;
        }
        extract_walk(&mut value, "", false, 0, &mut slots, &mut secrets, platform)?;
        // Seeded credentials appearing again under benign keys must not leak.
        let known = secret_inventory(&secrets);
        extract_repeated(&mut value, "", 0, &known, &mut slots, &mut secrets)?;
        extract_repeated(&mut value, "", 0, inventory, &mut slots, &mut secrets)?;
        slots.sort_by(|a, b| a.path.cmp(&b.path));
        let placeholders: BTreeMap<String, String> = projected_slot_values(&slots);
        reject_raw_record_inventory(&backing, &known, &placeholders)?;
        reject_raw_record_inventory(&backing, inventory, &placeholders)?;
        let mut projected: BenchmarkRun = serde_json::from_value(value).map_err(|_| {
            tracing::debug!("typed secret-free run decode failed");
            JoinRejection::UnsupportedSecret
        })?;
        // Restore the authored records bytes, substituting exactly the
        // declared credential token spans with each slot's projected value.
        reattach_records(&mut projected, backing, &placeholders)?;
        let projection = Self {
            run: projected,
            slots,
        };
        projection.validate()?;
        // Retain substring refusal for authored/open-map names and values.
        // Only path-qualified static-schema vocabulary is exempt; structured
        // provenance and slot paths apply the same boundary.
        let projected_value = typed_value(&projection.run)?;
        let slot_values =
            serde_json::to_value(&projection.slots).map_err(|_| JoinRejection::InvalidData)?;
        let masks = [PLACEHOLDER, REDACTED_VALUE, ENV_REDACTED_VALUE];
        reject_inventory_values(&projected_value, "", &known, &masks)?;
        reject_inventory_values(&projected_value, "", inventory, &masks)?;
        reject_inventory_values(&slot_values, "/slots", &known, &masks)?;
        reject_inventory_values(&slot_values, "/slots", inventory, &masks)?;
        Ok((projection, secrets))
    }

    /// Non-executable inspection input for the engine's credential validation.
    pub fn inspection_run(&self) -> &BenchmarkRun {
        &self.run
    }

    /// Slot requirements for independent local delivery; never contains values.
    pub fn secret_slots(&self) -> &[SecretSlot] {
        &self.slots
    }

    /// Validate only dataset URL/pin restoration, leaving endpoint failures
    /// outside the dataset-manager termination contract.
    pub fn validate_dataset_restoration(
        &self,
        local: &LocalSecretSlots,
    ) -> Result<(), JoinRejection> {
        for slot in &self.slots {
            if !is_dataset_path_slot(slot.path()) {
                continue;
            }
            let secret = local.0.get(slot.path()).ok_or(JoinRejection::SecretSlots)?;
            let Some(public) = &slot.public_url else {
                continue;
            };
            crate::model::exchange::redact::restore_url_with_public_pin(secret, public)
                .ok_or(JoinRejection::SecretSlots)?;
        }
        Ok(())
    }

    /// Capture independently delivered local credentials without exposing an
    /// unresolved run for execution. The callback must fill declared slots only;
    /// exact wire equality rejects public changes, extra credentials and reorders.
    /// This does not authenticate the projection: use the engine's
    /// `restore_checked` after
    /// checking its controller binding before execution.
    pub fn capture_endpoint_slots(
        &self,
        restore: impl FnOnce(&mut BenchmarkRun) -> Result<(), JoinRejection>,
    ) -> Result<LocalSecretSlots, JoinRejection> {
        self.validate()?;
        let mut run = self.run.clone();
        restore(&mut run)?;
        let value = typed_value(&run)?;
        let mut local = LocalSecretSlots::default();
        for slot in &self.slots {
            let text = value
                .pointer(slot.path())
                .and_then(Value::as_str)
                .ok_or(JoinRejection::SecretSlots)?;
            if is_unresolved(text) {
                return Err(JoinRejection::SecretSlots);
            }
            local.insert(slot, text.to_owned())?;
        }
        let (roundtrip, extracted) = Self::extract_with_inventory(&run, &secret_inventory(&local))?;
        if roundtrip.encode()? != self.encode()? {
            return Err(JoinRejection::SecretSlots);
        }
        Ok(extracted)
    }

    /// Capture only non-dataset credentials for a landed worker.
    ///
    /// Dataset placeholders may remain unresolved because the worker consumes
    /// controller-materialized bytes. Every other slot and every public byte
    /// still round-trips exactly through the authenticated projection.
    pub fn capture_landed_endpoint_slots(
        &self,
        restore: impl FnOnce(&mut BenchmarkRun) -> Result<(), JoinRejection>,
    ) -> Result<LocalSecretSlots, JoinRejection> {
        self.validate()?;
        let mut run = self.run.clone();
        restore(&mut run)?;
        let value = typed_value(&run)?;
        let mut local = LocalSecretSlots::default();
        for slot in &self.slots {
            if is_dataset_path_slot(slot.path()) {
                continue;
            }
            let text = value
                .pointer(slot.path())
                .and_then(Value::as_str)
                .ok_or(JoinRejection::SecretSlots)?;
            if is_unresolved(text) {
                return Err(JoinRejection::SecretSlots);
            }
            local.insert(slot, text.to_owned())?;
        }
        let landed_dataset_slots: Vec<_> = self
            .slots
            .iter()
            .filter(|slot| is_dataset_path_slot(slot.path()))
            .cloned()
            .collect();
        let (roundtrip, extracted) = Self::extract_inner(
            &run,
            &secret_inventory(&local),
            false,
            &BTreeSet::new(),
            &landed_dataset_slots,
        )?;
        if roundtrip.encode()? != self.encode()? {
            return Err(JoinRejection::SecretSlots);
        }
        Ok(extracted)
    }

    /// Encode the validated typed projection, not an export-redacted open bag.
    pub fn encode(&self) -> Result<Vec<u8>, JoinRejection> {
        self.validate()?;
        bounded_json(self)
    }
    /// Enforce the byte bound before decoding and validate every placeholder.
    pub fn decode(bytes: &[u8]) -> Result<Self, JoinRejection> {
        if bytes.len() > MAX_RUN_BYTES {
            return Err(JoinRejection::Limit);
        }
        let text = std::str::from_utf8(bytes).map_err(|_| JoinRejection::InvalidData)?;
        if json_has_duplicate_keys(text) {
            return Err(JoinRejection::UnsupportedSecret);
        }
        let wire: RunWire =
            serde_json::from_slice(bytes).map_err(|_| JoinRejection::InvalidData)?;
        let projection = Self {
            run: wire.run,
            slots: wire.slots,
        };
        projection.validate()?;
        Ok(projection)
    }

    /// Hash canonical secret-free unpartitioned input. No worker-local overrides
    /// are excluded implicitly; controllers construct this before partitioning.
    pub fn global_digest(&self) -> Result<[u8; 32], JoinRejection> {
        self.validate()?;
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"aiperf.join.config.v1");
        hasher.update(&canonical_bytes(self)?);
        Ok(*hasher.finalize().as_bytes())
    }

    /// Restore only non-dataset credentials for a landed worker. Dataset
    /// placeholders and their public pin topology remain byte-identical.
    pub fn restore_landed(&self, local: &LocalSecretSlots) -> Result<BenchmarkRun, JoinRejection> {
        self.validate()?;
        if local.0.keys().any(|path| is_dataset_path_slot(path)) {
            return Err(JoinRejection::SecretSlots);
        }
        let expected = self
            .slots
            .iter()
            .filter(|slot| !is_dataset_path_slot(slot.path()))
            .count();
        if local.0.len() != expected {
            return Err(JoinRejection::SecretSlots);
        }
        let canonical = canonical_bytes(self)?;
        let backing = collect_records(&self.run);
        let mut fills = BTreeMap::new();
        let mut value = typed_value(&self.run)?;
        for slot in &self.slots {
            if is_dataset_path_slot(slot.path()) {
                continue;
            }
            let secret = local.0.get(slot.path()).ok_or(JoinRejection::SecretSlots)?;
            if is_unresolved(secret) {
                return Err(JoinRejection::SecretSlots);
            }
            let restored = if let Some(public) = &slot.public_url {
                crate::model::exchange::redact::restore_url_with_public_pin(secret, public)
                    .ok_or(JoinRejection::SecretSlots)?
            } else {
                secret.clone()
            };
            let target = value
                .pointer_mut(slot.path())
                .ok_or(JoinRejection::SecretSlots)?;
            *target = Value::String(restored.clone());
            fills.insert(slot.path.clone(), restored);
        }
        let mut run: BenchmarkRun =
            serde_json::from_value(value).map_err(|_| JoinRejection::SecretSlots)?;
        reattach_records(&mut run, backing, &fills)?;
        let inventory = secret_inventory(local);
        let landed_dataset_slots: Vec<_> = self
            .slots
            .iter()
            .filter(|slot| is_dataset_path_slot(slot.path()))
            .cloned()
            .collect();
        let (roundtrip, _) = Self::extract_inner(
            &run,
            &inventory,
            false,
            &BTreeSet::new(),
            &landed_dataset_slots,
        )?;
        if canonical_bytes(&roundtrip)? != canonical {
            return Err(JoinRejection::SecretSlots);
        }
        Ok(run)
    }

    /// Restore exact authored slots. Callers must first authenticate the envelope
    /// and check its binding to the controller baseline (the engine's
    /// `restore_checked`).
    pub fn restore(&self, local: &LocalSecretSlots) -> Result<BenchmarkRun, JoinRejection> {
        self.validate()?;
        if local.0.len() != self.slots.len() {
            return Err(JoinRejection::SecretSlots);
        }
        // Reject an over-cap projection before filling slots and scanning every
        // public field against the local inventory during re-extraction. Retain
        // the canonical input for the unchanged-public-input proof below.
        let canonical = canonical_bytes(self)?;
        let backing = collect_records(&self.run);
        let mut fills = BTreeMap::new();
        let mut value = typed_value(&self.run)?;
        for slot in &self.slots {
            let secret = local.0.get(slot.path()).ok_or(JoinRejection::SecretSlots)?;
            if is_unresolved(secret) {
                return Err(JoinRejection::SecretSlots);
            }
            let restored = if let Some(public) = &slot.public_url {
                crate::model::exchange::redact::restore_url_with_public_pin(secret, public)
                    .ok_or(JoinRejection::SecretSlots)?
            } else {
                secret.clone()
            };
            let target = value
                .pointer_mut(slot.path())
                .ok_or(JoinRejection::SecretSlots)?;
            *target = Value::String(restored.clone());
            fills.insert(slot.path.clone(), restored);
        }
        let mut run: BenchmarkRun =
            serde_json::from_value(value).map_err(|_| JoinRejection::SecretSlots)?;
        // Restoration changes only declared credential token spans; the
        // projected records bytes are otherwise carried untouched. The
        // original escape spelling of a substituted token is not recovered.
        reattach_records(&mut run, backing, &fills)?;
        // Prove that restoration changed only credential values, not public input.
        let inventory = secret_inventory(local);
        let (roundtrip, _) = Self::extract_with_inventory(&run, &inventory)?;
        if canonical_bytes(&roundtrip)? != canonical {
            return Err(JoinRejection::SecretSlots);
        }
        Ok(run)
    }

    fn validate(&self) -> Result<(), JoinRejection> {
        if self.slots.len() > MAX_SECRET_SLOTS {
            return Err(JoinRejection::Limit);
        }
        let value = typed_value(&self.run)?;
        let mut paths = BTreeSet::new();
        for slot in &self.slots {
            if slot.path.len() > MAX_PATH_BYTES || !paths.insert(slot.path.clone()) {
                tracing::debug!(
                    path = slot.path(),
                    "secret slot path is invalid or duplicated"
                );
                return Err(JoinRejection::SecretSlots);
            }
            if value.pointer(slot.path()).and_then(Value::as_str)
                != Some(projected_slot_value(slot))
            {
                tracing::debug!(path = slot.path(), "secret slot pointer has no placeholder");
                return Err(JoinRejection::SecretSlots);
            }
            if let Some(public) = &slot.public_url
                && (public.len() > MAX_RUN_BYTES
                    || redact_url(public) != *public
                    || public.contains(PLACEHOLDER))
            {
                tracing::debug!(path = slot.path(), "secret slot public URL is invalid");
                return Err(JoinRejection::SecretSlots);
            }
        }
        if self
            .slots
            .windows(2)
            .any(|pair| pair[0].path >= pair[1].path)
        {
            tracing::debug!("secret slots are not strictly ordered");
            return Err(JoinRejection::SecretSlots);
        }
        validate_walk(
            &value,
            "",
            false,
            0,
            &paths,
            &projected_slot_values(&self.slots),
        )
    }
}

/// Original records text by typed dataset index.
struct RunRecordsBacking(Vec<(usize, String)>);

/// Retain each original records RawValue at its typed dataset index.
fn collect_records(run: &BenchmarkRun) -> RunRecordsBacking {
    let mut backing = Vec::new();
    if let Some(datasets) = &run.cfg.datasets {
        for (index, dataset) in datasets.iter().enumerate() {
            if let Dataset::File(file) = dataset
                && let Some(records) = &file.records
            {
                backing.push((index, records.get().to_owned()));
            }
        }
    }
    RunRecordsBacking(backing)
}

/// Inspect original records primitive spellings without normalizing or
/// replacing their authored bytes. Declared secret-string slots are skipped
/// because overlay_strings substitutes exactly those values before publication.
fn reject_raw_record_inventory(
    backing: &RunRecordsBacking,
    known: &SecretValues,
    captured: &BTreeMap<String, String>,
) -> Result<(), JoinRejection> {
    struct Scanner<'a> {
        text: &'a str,
        known: &'a SecretValues,
        captured: &'a BTreeMap<String, String>,
        dataset_index: usize,
        matched: bool,
    }
    impl Scanner<'_> {
        fn token(&self, span: Span) -> Result<&str, RawJsonError> {
            self.text
                .get(span.0..span.1)
                .ok_or(RawJsonError::InvalidData)
        }

        fn is_captured(&self, path: &[String]) -> bool {
            let mut full = format!("/cfg/datasets/{}/records", self.dataset_index);
            for segment in path {
                full = pointer(&full, segment);
            }
            self.captured.contains_key(&full)
        }

        fn matches(&self, raw: &str, decoded: &str) -> bool {
            self.known.contains_text(raw) || self.known.contains_text(decoded)
        }
    }
    impl Visitor for Scanner<'_> {
        fn value(
            &mut self,
            path: &[String],
            span: Span,
            string: Option<&str>,
        ) -> Result<(), RawJsonError> {
            let token = self.token(span)?;
            if let Some(decoded) = string {
                if !self.is_captured(path) && self.matches(token, decoded) {
                    self.matched = true;
                }
            } else if token
                .as_bytes()
                .first()
                .is_some_and(|byte| matches!(*byte, b'-' | b'0'..=b'9'))
                && self.matches(token, token)
            {
                self.matched = true;
            }
            Ok(())
        }

        fn object_keys(&mut self, _span: Span, keys: &[KeyToken]) -> Result<(), RawJsonError> {
            for key in keys {
                let token = self.token(key.span)?;
                if self.matches(token, &key.decoded) {
                    self.matched = true;
                }
            }
            Ok(())
        }
    }
    for (index, raw) in &backing.0 {
        let mut scanner = Scanner {
            text: raw,
            known,
            captured,
            dataset_index: *index,
            matched: false,
        };
        visit(
            raw,
            RawJsonLimits {
                max_bytes: MAX_RUN_BYTES,
                max_depth: MAX_DEPTH,
            },
            DuplicatePolicy::Refuse,
            &mut scanner,
        )
        .map_err(raw_json_rejection)?;
        if scanner.matched {
            tracing::debug!(
                dataset_index = index,
                "credential inventory remains in raw records primitive text"
            );
            return Err(JoinRejection::UnsupportedSecret);
        }
    }
    Ok(())
}

/// Reattach retained records into a `Value`-round-tripped run. `replacements`
/// maps a full run pointer (for example `/cfg/datasets/0/records/0/api_key`)
/// to the decoded string the token at that pointer must carry in the output.
/// A records member with no declared replacement is reattached byte-for-byte;
/// otherwise exactly the declared token spans are substituted and every other
/// byte is preserved. Structural disagreement fails closed.
fn reattach_records(
    run: &mut BenchmarkRun,
    backing: RunRecordsBacking,
    replacements: &BTreeMap<String, String>,
) -> Result<(), JoinRejection> {
    if backing.0.is_empty() {
        return Ok(());
    }
    let datasets = run
        .cfg
        .datasets
        .as_mut()
        .ok_or(JoinRejection::InvalidData)?;
    for (index, raw) in backing.0 {
        let prefix = format!("/cfg/datasets/{index}/records");
        let mut local = BTreeMap::new();
        for (path, value) in replacements {
            if let Some(rest) = path.strip_prefix(&prefix) {
                // The empty rest addresses the whole records member (valid only
                // for a bare string token; the locator enforces that). Anything
                // neither at the root nor below a '/' is malformed.
                if !rest.is_empty() && !rest.starts_with('/') {
                    return Err(JoinRejection::SecretSlots);
                }
                local.insert(rest.to_owned(), value.clone());
            }
        }
        let Some(Dataset::File(file)) = datasets.get_mut(index) else {
            return Err(JoinRejection::InvalidData);
        };
        let text = if local.is_empty() {
            raw
        } else {
            overlay_strings(
                &raw,
                &local,
                RawJsonLimits {
                    max_bytes: MAX_RUN_BYTES,
                    max_depth: MAX_DEPTH,
                },
            )
            .map_err(raw_json_rejection)?
        };
        let records = RawValue::from_string(text).map_err(|_| JoinRejection::InvalidData)?;
        if json_has_duplicate_keys(records.get()) {
            return Err(JoinRejection::UnsupportedSecret);
        }
        file.records = Some(records);
    }
    Ok(())
}

fn raw_json_rejection(error: RawJsonError) -> JoinRejection {
    match error {
        RawJsonError::Limit => JoinRejection::Limit,
        RawJsonError::InvalidData => JoinRejection::InvalidData,
        RawJsonError::SlotMismatch => JoinRejection::SecretSlots,
        RawJsonError::DuplicateKeys => JoinRejection::UnsupportedSecret,
    }
}

fn pointer(parent: &str, key: &str) -> String {
    format!("{parent}/{}", key.replace('~', "~0").replace('/', "~1"))
}
fn is_endpoint_template_path(path: &str) -> bool {
    if matches!(
        path,
        "/cfg/endpoint/template" | "/cfg/endpoint/extra/payload_template"
    ) {
        return true;
    }
    let Some(rest) = path.strip_prefix("/cfg/endpoint_profiles/") else {
        return false;
    };
    let mut segments = rest.split('/');
    match (
        segments.next(),
        segments.next(),
        segments.next(),
        segments.next(),
    ) {
        (Some(profile), Some("template"), None, None) => !profile.is_empty(),
        (Some(profile), Some("extra"), Some("payload_template"), None) => !profile.is_empty(),
        _ => false,
    }
}

fn is_input_config_field_path(path: &str) -> bool {
    path.starts_with("/cfg/input_config_fields/")
}

const CONSOLE_METRICS_SCHEMA_PATH: [&str; 3] = ["export", "console_txt", "metrics"];

#[expect(
    clippy::expect_used,
    reason = "invariant: the benchmark-run schema is a checked-in contract embedded at compile time and parsed by the schema gate"
)]
static BENCHMARK_RUN_SCHEMA: LazyLock<Value> = LazyLock::new(|| {
    serde_json::from_str(include_str!(
        "../../../../../../contracts/runner/v2/benchmark-run.schema.json"
    ))
    .expect("benchmark-run schema must remain valid JSON")
});

fn schema_definition(name: &str) -> &Value {
    &BENCHMARK_RUN_SCHEMA["$defs"][name]
}

fn resolve_schema(mut schema: &Value, mut depth: usize) -> Option<&Value> {
    while let Some(reference) = schema.get("$ref").and_then(Value::as_str) {
        if depth > MAX_DEPTH {
            return None;
        }
        let name = reference.strip_prefix("#/$defs/")?;
        schema = schema_definition(name);
        depth += 1;
    }
    Some(schema)
}

fn schema_property(schema: &Value, name: &str, depth: usize) -> Option<Value> {
    if depth > MAX_DEPTH {
        return None;
    }
    let schema = resolve_schema(schema, depth)?;
    if let Some(property) = schema
        .get("properties")
        .and_then(Value::as_object)
        .and_then(|properties| properties.get(name))
    {
        return Some(property.clone());
    }
    for combinator in ["allOf", "anyOf", "oneOf"] {
        if let Some(branches) = schema.get(combinator).and_then(Value::as_array) {
            for branch in branches {
                if let Some(property) = schema_property(branch, name, depth + 1) {
                    return Some(property);
                }
            }
        }
    }
    None
}

fn schema_items(schema: &Value, depth: usize) -> Option<Value> {
    if depth > MAX_DEPTH {
        return None;
    }
    let schema = resolve_schema(schema, depth)?;
    if let Some(items) = schema.get("items") {
        return Some(items.clone());
    }
    for combinator in ["allOf", "anyOf", "oneOf"] {
        if let Some(branches) = schema.get(combinator).and_then(Value::as_array) {
            for branch in branches {
                if let Some(items) = schema_items(branch, depth + 1) {
                    return Some(items);
                }
            }
        }
    }
    None
}

fn schema_is_array(schema: &Value, depth: usize) -> bool {
    if depth > MAX_DEPTH {
        return false;
    }
    let Some(schema) = resolve_schema(schema, depth) else {
        return false;
    };
    if schema.get("type").and_then(Value::as_str) == Some("array") {
        return true;
    }
    ["allOf", "anyOf", "oneOf"]
        .iter()
        .filter_map(|combinator| schema.get(combinator).and_then(Value::as_array))
        .flatten()
        .any(|branch| schema_is_array(branch, depth + 1))
}

fn schema_allows_additional(schema: &Value, depth: usize) -> bool {
    if depth > MAX_DEPTH {
        return false;
    }
    let Some(schema) = resolve_schema(schema, depth) else {
        return false;
    };
    match schema.get("additionalProperties") {
        Some(Value::Bool(allow)) => *allow,
        Some(Value::Object(_)) => true,
        _ => ["allOf", "anyOf", "oneOf"]
            .iter()
            .filter_map(|combinator| schema.get(combinator).and_then(Value::as_array))
            .flatten()
            .any(|branch| schema_allows_additional(branch, depth + 1)),
    }
}

fn schema_child(schema: &Value, path: &[String], segment: &str, depth: usize) -> Option<Value> {
    if depth > MAX_DEPTH || segment.is_empty() {
        return None;
    }
    if schema_is_array(schema, depth) {
        return if segment == "*" {
            schema_items(schema, depth)
        } else {
            None
        };
    }
    if let Some(property) = schema_property(schema, segment, depth) {
        return Some(property);
    }
    if path == CONSOLE_METRICS_SCHEMA_PATH
        && schema_allows_additional(schema, depth)
        && MetricTagId::resolve(segment).is_some()
    {
        return Some(schema_definition("ConsoleMetricMeta").clone());
    }
    None
}

fn walk_schema_path(schema: &Value, segments: &[String]) -> Option<Value> {
    fn walk(schema: &Value, path: &mut Vec<String>, segments: &[String]) -> Option<Value> {
        if segments.is_empty() {
            return Some(schema.clone());
        }
        let (segment, remaining) = segments.split_first()?;
        let next = schema_child(schema, path, segment, 0)?;
        path.push(segment.clone());
        let result = walk(&next, path, remaining);
        path.pop();
        result
    }
    if segments.is_empty() {
        return Some(schema.clone());
    }
    walk(schema, &mut Vec::with_capacity(segments.len()), segments)
}

fn schema_at_path(segments: &[String]) -> Option<Value> {
    walk_schema_path(schema_definition("CanonicalBenchmarkConfig"), segments)
}

fn has_static_schema_path(segments: &[String]) -> bool {
    schema_at_path(segments).is_some()
}

fn parse_provenance_segments(text: &str) -> Vec<String> {
    let mut segments = Vec::new();
    let mut current = String::new();
    let mut characters = text.chars().peekable();
    while let Some(character) = characters.next() {
        if character == '.' {
            segments.push(std::mem::take(&mut current));
        } else if character == '\\'
            && characters
                .peek()
                .is_some_and(|next| matches!(next, '.' | '\\'))
        {
            if let Some(escaped) = characters.next() {
                current.push(escaped);
            }
        } else {
            current.push(character);
        }
    }
    segments.push(current);
    segments
}

#[derive(Clone, Copy)]
enum PointerRoot {
    BenchmarkRun,
    CanonicalBenchmarkConfig,
}

fn pointer_segments(path: &str) -> Option<(PointerRoot, Vec<String>)> {
    if path == "/cfg" {
        return Some((PointerRoot::CanonicalBenchmarkConfig, Vec::new()));
    }
    if let Some(path) = path.strip_prefix("/cfg/") {
        return Some((
            PointerRoot::CanonicalBenchmarkConfig,
            path.split('/')
                .map(|segment| segment.replace("~1", "/").replace("~0", "~"))
                .collect(),
        ));
    }
    if path.is_empty() || path.starts_with('/') {
        return Some((
            PointerRoot::BenchmarkRun,
            path.trim_start_matches('/')
                .split('/')
                .filter(|segment| !segment.is_empty())
                .map(|segment| segment.replace("~1", "/").replace("~0", "~"))
                .collect(),
        ));
    }
    None
}

fn schema_at_pointer(root: PointerRoot, segments: &[String]) -> Option<Value> {
    let definition = match root {
        PointerRoot::BenchmarkRun => "BenchmarkRun",
        PointerRoot::CanonicalBenchmarkConfig => "CanonicalBenchmarkConfig",
    };
    walk_schema_path(schema_definition(definition), segments)
}

fn has_static_schema_provenance_path(text: &str) -> bool {
    has_static_schema_path(&parse_provenance_segments(text))
}

fn has_static_schema_pointer_path(text: &str) -> bool {
    pointer_segments(text)
        .is_some_and(|(root, segments)| schema_at_pointer(root, &segments).is_some())
}

/// Whether a schema node is restricted to primitive JSON values rather than
/// arbitrary JSON content. Optional primitive unions are allowed; freeform
/// parameters, source/synthesis/environment values, and records are not.
fn schema_is_closed_primitive(schema: &Value, value: &Value) -> bool {
    let Some(schema) = resolve_schema(schema, 0) else {
        return false;
    };
    if schema.get("const") == Some(value)
        || schema
            .get("enum")
            .and_then(Value::as_array)
            .is_some_and(|values| values.contains(value))
    {
        return true;
    }
    if match schema.get("type").and_then(Value::as_str) {
        Some("integer") => value.is_i64() || value.is_u64(),
        Some("number") => value.is_number(),
        Some("boolean") => value.is_boolean(),
        Some("null") => value.is_null(),
        _ => false,
    } {
        return true;
    }
    if let Some(branches) = schema.get("allOf").and_then(Value::as_array) {
        return !branches.is_empty()
            && branches
                .iter()
                .all(|schema| schema_is_closed_primitive(schema, value));
    }
    for combinator in ["anyOf", "oneOf"] {
        if let Some(branches) = schema.get(combinator).and_then(Value::as_array) {
            // Classify the actual non-string primitive, not every possible
            // union arm: optional strings still have a typed null absence.
            return branches
                .iter()
                .any(|schema| schema_is_closed_primitive(schema, value));
        }
    }
    false
}

/// Resolve a primitive's typed schema path, treating numeric array indices as
/// array wildcards. Open-map numeric and empty keys do not qualify: arbitrary
/// options/parameters/start_body/variables/records content remains fail-closed.
fn has_static_typed_primitive_path(text: &str, value: &Value) -> bool {
    // Slot descriptors are generated typed metadata, outside BenchmarkRun's
    // schema. A non-URL credential has an absent public URL, never string "null".
    if value.is_null()
        && text
            .strip_suffix("/public_url")
            .is_some_and(is_secret_slot_parent)
    {
        return true;
    }
    let segments = if text == "/cfg" {
        (PointerRoot::CanonicalBenchmarkConfig, Vec::new())
    } else if let Some(path) = text.strip_prefix("/cfg/") {
        (
            PointerRoot::CanonicalBenchmarkConfig,
            path.split('/')
                .map(|segment| segment.replace("~1", "/").replace("~0", "~"))
                .collect::<Vec<_>>(),
        )
    } else if text.is_empty() || text.starts_with('/') {
        (
            PointerRoot::BenchmarkRun,
            text.trim_start_matches('/')
                .split('/')
                .map(|segment| segment.replace("~1", "/").replace("~0", "~"))
                .collect::<Vec<_>>(),
        )
    } else {
        return false;
    };
    let (root, segments) = segments;
    let segments: Vec<String> = segments
        .into_iter()
        .map(|segment| {
            if !segment.is_empty() && segment.bytes().all(|byte| byte.is_ascii_digit()) {
                "*".to_owned()
            } else {
                segment
            }
        })
        .collect();
    schema_at_pointer(root, &segments)
        .is_some_and(|schema| schema_is_closed_primitive(&schema, value))
}

fn is_secret_slot_parent(path: &str) -> bool {
    path.strip_prefix("/slots/")
        .is_some_and(|index| !index.is_empty() && index.bytes().all(|byte| byte.is_ascii_digit()))
}

fn inventory_matches_map_key(path: &str, key: &str, known: &SecretValues) -> bool {
    let is_static = if is_secret_slot_parent(path) && matches!(key, "path" | "public_url") {
        true
    } else {
        pointer_segments(path)
            .and_then(|(root, path)| {
                let schema = schema_at_pointer(root, &path)?;
                schema_child(&schema, &path, key, 0)
            })
            .is_some()
    };
    let masks: &[&str] = if is_static { &[key] } else { &[] };
    known.contains_exact_text(key) || known.contains_text_outside_spans(key, masks)
}

fn inventory_matches_provenance(text: &str, known: &SecretValues) -> bool {
    let masks: &[&str] = if has_static_schema_provenance_path(text) {
        &[text]
    } else {
        &[]
    };
    known.contains_exact_text(text) || known.contains_text_outside_spans(text, masks)
}

fn rejects_provenance_string(path: &str, text: &str) -> bool {
    redact_url(text) != text || rejects_unresolved(path, text)
}

/// Whether a JSON pointer addresses an origin-relative endpoint control path.
/// These slots restore directly from exact values, never from URL topology.
fn is_endpoint_control_path_slot(path: &str) -> bool {
    let mut segments = path.split('/').skip(1);
    let Some(root) = segments.next() else {
        return false;
    };
    if root != "cfg" {
        return false;
    }
    let fields: Vec<&str> = match segments.next() {
        Some("endpoint") => segments.collect(),
        Some("endpoint_profiles") => segments.skip(1).collect(),
        _ => return false,
    };
    match fields.as_slice() {
        ["path"] | ["readiness_path"] | ["readinessPath"] => true,
        ["reset_kv_cache", "path"] | ["resetKvCache", "path"] => true,
        ["server_profiler", field] | ["serverProfiler", field] => {
            matches!(
                *field,
                "start_path" | "startPath" | "stop_path" | "stopPath"
            )
        }
        _ => false,
    }
}

fn add_slot(
    value: &mut Value,
    path: &str,
    slots: &mut Vec<SecretSlot>,
    secrets: &mut LocalSecretSlots,
    platform: bool,
) -> Result<(), JoinRejection> {
    let text = value.as_str().ok_or_else(|| {
        tracing::debug!(path, "credential-shaped field is not a string");
        JoinRejection::UnsupportedSecret
    })?;
    if slots
        .iter()
        .find(|slot| slot.path == path)
        .is_some_and(|slot| text == projected_slot_value(slot))
    {
        return Ok(());
    }
    if slots.len() >= MAX_SECRET_SLOTS || path.len() > MAX_PATH_BYTES {
        return Err(JoinRejection::Limit);
    }
    let unresolved = platform && text.contains(REDACTED_VALUE);
    if is_unresolved(text)
        && (!unresolved || text.contains(PLACEHOLDER) || text.contains(ENV_REDACTED_VALUE))
    {
        tracing::debug!(path, "unresolved marker rejected for secret slot");
        return Err(JoinRejection::SecretSlots);
    }
    let public = redact_url(text);
    let public_url = ((public != text || platform_redacted_url(text))
        && !is_endpoint_control_path_slot(path))
    .then_some(public);
    let projected = if is_dataset_path_slot(path) {
        public_url.as_deref().unwrap_or(PLACEHOLDER).to_owned()
    } else {
        PLACEHOLDER.to_owned()
    };
    slots.push(SecretSlot {
        path: path.to_owned(),
        public_url,
    });
    if !unresolved {
        secrets.0.insert(path.to_owned(), text.to_owned());
    }
    *value = Value::String(projected);
    Ok(())
}

// Public variable names use the same exact operational-key vocabulary as
// authoring templates. Suppress only the open-bag substring heuristic at these
// positions; nested content, exact credentials and repeated-secret capture still
// pass through the ordinary transport guards.
fn projection_credential_field(path: &str, key: &str, value: &Value, bag: bool) -> bool {
    let variable_name = match path {
        "/variables" | "/variation/values/variables" => Some(key),
        "/variation/values" => key.strip_prefix("variables."),
        _ => None,
    };
    let operational = variable_name.is_some_and(is_benign_template_generation_key);
    credential_field(key, value, bag && !operational)
}

fn extract_walk(
    value: &mut Value,
    path: &str,
    bag: bool,
    depth: usize,
    slots: &mut Vec<SecretSlot>,
    secrets: &mut LocalSecretSlots,
    platform: bool,
) -> Result<(), JoinRejection> {
    if depth > MAX_DEPTH {
        return Err(JoinRejection::Limit);
    }
    match value {
        Value::Object(map) => {
            let at_endpoint_profiles = path == "/cfg/endpoint_profiles";
            for (key, value) in map {
                let child = pointer(path, key);
                let is_header =
                    path.ends_with("/headers") && is_sensitive_header_name(&key.to_lowercase());
                if !value.is_null()
                    && !(at_endpoint_profiles && value.is_object())
                    && (projection_credential_field(path, key, value, bag) || is_header)
                {
                    add_slot(value, &child, slots, secrets, platform)?;
                } else {
                    extract_walk(
                        value,
                        &child,
                        bag || is_bag(key),
                        depth + 1,
                        slots,
                        secrets,
                        platform,
                    )?;
                }
            }
        }
        Value::Array(values) => {
            for (index, value) in values.iter_mut().enumerate() {
                extract_walk(
                    value,
                    &pointer(path, &index.to_string()),
                    bag,
                    depth + 1,
                    slots,
                    secrets,
                    platform,
                )?;
            }
        }
        Value::String(text)
            if is_endpoint_template_path(path)
                && text == PLACEHOLDER
                && slots.iter().any(|slot| slot.path == path) => {}
        Value::String(text)
            if is_endpoint_template_path(path) && platform && text == REDACTED_VALUE =>
        {
            add_slot(value, path, slots, secrets, true)?;
        }
        Value::String(text) if is_endpoint_template_path(path) => {
            if rejects_unresolved(path, text) {
                return Err(JoinRejection::SecretSlots);
            }
            if serde_json::from_str::<Value>(text).is_ok() && json_has_duplicate_keys(text) {
                return Err(JoinRejection::UnsupportedSecret);
            }
            let has_credentials = endpoint_template_text_contains_credentials(text);
            if has_credentials {
                add_slot(value, path, slots, secrets, platform)?;
            }
        }
        Value::String(text)
            if is_dataset_path_slot(path)
                && slots
                    .iter()
                    .find(|slot| slot.path == path)
                    .is_some_and(|slot| text == projected_slot_value(slot)) => {}
        Value::String(text)
            if is_input_config_field_path(path) && rejects_provenance_string(path, text) =>
        {
            return Err(JoinRejection::SecretSlots);
        }
        Value::String(_) if is_input_config_field_path(path) => {}
        Value::String(text)
            if text == PLACEHOLDER && slots.iter().any(|slot| slot.path == path) => {}
        Value::String(text)
            if platform
                && (platform_redacted_url(text)
                    || (is_endpoint_control_path_slot(path)
                        && [REDACTED_VALUE, ENV_REDACTED_VALUE, LOCAL_SECRET_VALUE]
                            .iter()
                            .any(|marker| text.contains(marker))))
                && !is_public_user_file_content(path) =>
        {
            add_slot(value, path, slots, secrets, true)?;
        }
        Value::String(text) if path != "/cli_command" && rejects_unresolved(path, text) => {
            return Err(JoinRejection::SecretSlots);
        }
        Value::String(text)
            if redact_url(text) != *text
                || (path == "/cli_command" && redact_cli_command(text.as_str()) != *text) =>
        {
            add_slot(value, path, slots, secrets, platform)?;
        }
        Value::String(text) if text.contains(PLACEHOLDER) => {
            return Err(JoinRejection::SecretSlots);
        }
        _ => {}
    }
    Ok(())
}
fn extract_repeated(
    value: &mut Value,
    path: &str,
    depth: usize,
    known: &SecretValues,
    slots: &mut Vec<SecretSlot>,
    secrets: &mut LocalSecretSlots,
) -> Result<(), JoinRejection> {
    if depth > MAX_DEPTH {
        return Err(JoinRejection::Limit);
    }
    match value {
        Value::Object(map) => {
            for (key, value) in map {
                if inventory_matches_map_key(path, key, known) || redact_url(key) != *key {
                    tracing::debug!(
                        path,
                        key_len = key.len(),
                        key_hash = %blake3::hash(key.as_bytes()),
                        "credential-bearing map key rejected during extraction"
                    );
                    return Err(JoinRejection::UnsupportedSecret);
                }
                extract_repeated(value, &pointer(path, key), depth + 1, known, slots, secrets)?;
            }
        }
        Value::Array(values) => {
            for (index, value) in values.iter_mut().enumerate() {
                extract_repeated(
                    value,
                    &pointer(path, &index.to_string()),
                    depth + 1,
                    known,
                    slots,
                    secrets,
                )?;
            }
        }
        Value::String(text)
            if is_input_config_field_path(path) && inventory_matches_provenance(text, known) =>
        {
            tracing::debug!(path, "credential inventory remains in dynamic provenance");
            return Err(JoinRejection::UnsupportedSecret);
        }
        Value::String(_) if is_input_config_field_path(path) => {}
        Value::String(text) if text != PLACEHOLDER && known.contains_text(text) => {
            add_slot(value, path, slots, secrets, false)?
        }
        _ => {}
    }
    Ok(())
}
fn is_slot_path(path: &str) -> bool {
    path.starts_with("/slots/") && path.ends_with("/path")
}

fn inventory_matches_slot_path(text: &str, known: &SecretValues) -> bool {
    if !text.starts_with('/') {
        return true;
    }
    let decoded = text.replace("~1", "/").replace("~0", "~");
    [text, decoded.as_str()].iter().any(|candidate| {
        let masks: &[&str] = if has_static_schema_pointer_path(candidate) {
            &[*candidate]
        } else {
            &[]
        };
        known.contains_exact_text(candidate) || known.contains_text_outside_spans(candidate, masks)
    })
}

fn reject_inventory_values(
    value: &Value,
    path: &str,
    known: &SecretValues,
    masks: &[&str],
) -> Result<(), JoinRejection> {
    match value {
        Value::Object(map) => {
            for (key, value) in map {
                if inventory_matches_map_key(path, key, known) || redact_url(key) != *key {
                    tracing::debug!(
                        path,
                        "credential-bearing map key rejected during validation"
                    );
                    return Err(JoinRejection::UnsupportedSecret);
                }
                reject_inventory_values(value, &pointer(path, key), known, masks)?;
            }
        }
        Value::Array(values) => {
            for (index, value) in values.iter().enumerate() {
                reject_inventory_values(value, &pointer(path, &index.to_string()), known, masks)?;
            }
        }
        Value::String(text) if is_slot_path(path) && inventory_matches_slot_path(text, known) => {
            tracing::debug!(path, "secret inventory remains in a slot path");
            return Err(JoinRejection::UnsupportedSecret);
        }
        Value::String(_) if is_slot_path(path) => {}
        Value::String(text)
            if text != PLACEHOLDER
                && if is_input_config_field_path(path) {
                    inventory_matches_provenance(text, known)
                } else {
                    known.contains_text_outside_spans(text, masks)
                } =>
        {
            tracing::debug!(path, "credential inventory remains in a string value");
            return Err(JoinRejection::UnsupportedSecret);
        }
        // Typed configuration primitives are not credential containers. Every
        // unrecognized schema path remains fail-closed, including arbitrary
        // options, parameters, start_body, variables, and original records.
        Value::Number(number)
            if known.contains_text(&number.to_string())
                && !has_static_typed_primitive_path(path, value) =>
        {
            tracing::debug!(path, "credential inventory remains in a numeric value");
            return Err(JoinRejection::UnsupportedSecret);
        }
        Value::Bool(boolean)
            if known.contains_text(&boolean.to_string())
                && !has_static_typed_primitive_path(path, value) =>
        {
            tracing::debug!(path, "credential inventory remains in a boolean value");
            return Err(JoinRejection::UnsupportedSecret);
        }
        Value::Null
            if known.contains_text("null") && !has_static_typed_primitive_path(path, value) =>
        {
            tracing::debug!(path, "credential inventory remains in a null value");
            return Err(JoinRejection::UnsupportedSecret);
        }
        _ => {}
    }
    Ok(())
}

fn validate_walk(
    value: &Value,
    path: &str,
    bag: bool,
    depth: usize,
    paths: &BTreeSet<String>,
    expected_values: &BTreeMap<String, String>,
) -> Result<(), JoinRejection> {
    if depth > MAX_DEPTH {
        return Err(JoinRejection::Limit);
    }
    match value {
        Value::Object(map) => {
            for (key, value) in map {
                let child = pointer(path, key);
                if redact_url(key) != *key {
                    tracing::debug!(
                        path,
                        "credential-bearing map key rejected during validation"
                    );
                    return Err(JoinRejection::UnsupportedSecret);
                }
                let sensitive = !(path == "/cfg/endpoint_profiles" && value.is_object())
                    && (projection_credential_field(path, key, value, bag)
                        || (path.ends_with("/headers")
                            && is_sensitive_header_name(&key.to_lowercase())));
                if sensitive && !value.is_null() && !paths.contains(&child) {
                    tracing::debug!(path = child, "sensitive field has no declared secret slot");
                    return Err(JoinRejection::UnsupportedSecret);
                }
                validate_walk(
                    value,
                    &child,
                    bag || is_bag(key),
                    depth + 1,
                    paths,
                    expected_values,
                )?;
            }
        }
        Value::Array(values) => {
            for (index, value) in values.iter().enumerate() {
                validate_walk(
                    value,
                    &pointer(path, &index.to_string()),
                    bag,
                    depth + 1,
                    paths,
                    expected_values,
                )?;
            }
        }
        Value::String(text)
            if is_endpoint_template_path(path) && text == PLACEHOLDER && paths.contains(path) => {}
        Value::String(text) if is_endpoint_template_path(path) => {
            if rejects_unresolved(path, text) {
                return Err(JoinRejection::UnsupportedSecret);
            }
            if serde_json::from_str::<Value>(text).is_ok() && json_has_duplicate_keys(text) {
                return Err(JoinRejection::UnsupportedSecret);
            }
            let has_credentials = endpoint_template_text_contains_credentials(text);
            if has_credentials && !paths.contains(path) {
                return Err(JoinRejection::UnsupportedSecret);
            }
        }
        Value::String(text)
            if is_input_config_field_path(path) && rejects_provenance_string(path, text) =>
        {
            tracing::debug!(
                path,
                "credential-shaped provenance rejected during validation"
            );
            return Err(JoinRejection::UnsupportedSecret);
        }
        Value::String(text) => {
            let projected = expected_values.get(path);
            let wrong_slot_value = projected.is_some_and(|expected| text != expected);
            let unexpected_placeholder = projected.is_none() && text == PLACEHOLDER;
            let unresolved = projected.is_none()
                && text != PLACEHOLDER
                && (if path == "/cli_command" {
                    redact_cli_command(text.as_str()) != *text
                } else {
                    rejects_unresolved(path, text)
                });
            if wrong_slot_value
                || unexpected_placeholder
                || (text != PLACEHOLDER && text.contains(PLACEHOLDER))
                || redact_url(text) != *text
                || unresolved
            {
                tracing::debug!(
                    path,
                    "secret-bearing string rejected during projection validation"
                );
                return Err(JoinRejection::UnsupportedSecret);
            }
        }
        _ => {}
    }
    Ok(())
}
fn platform_redacted_url(text: &str) -> bool {
    if !text.contains(REDACTED_VALUE) {
        return false;
    }
    // Origin-relative control paths can carry the shared marker in a path
    // segment, which URL-only credential-position matching cannot recognize.
    if text.starts_with('/') {
        return true;
    }
    // Every other source marker must occupy a recognized URL credential
    // component, not a public path/query value. Redaction must erase the probe.
    let probe = text.replace(REDACTED_VALUE, "aiperf-platform-slot-probe");
    redact_url(&probe) == redact_url(text) && redact_url(&probe) != probe
}

fn is_unresolved(text: &str) -> bool {
    [PLACEHOLDER, REDACTED_VALUE, ENV_REDACTED_VALUE]
        .iter()
        .any(|marker| text.contains(marker))
}

/// Already-public rendered user-file content: exactly
/// `/cfg/artifacts/user_files/<decimal index>/content`. Only there may the
/// platform's public `<redacted>` marker stand verbatim — it IS the public
/// form of a redacted credential (for example a credentialed URL rendered as
/// `https://<redacted>@host`), never an unresolved slot the controller could
/// restore. The private placeholder and the env-sourced marker still reject
/// there, and real secret values are still captured (the URL redaction arm
/// and `extract_repeated`).
fn is_public_user_file_content(path: &str) -> bool {
    matches!(
        path.split('/').collect::<Vec<_>>().as_slice(),
        ["", "cfg", "artifacts", "user_files", index, "content"]
            if !index.is_empty() && index.bytes().all(|byte| byte.is_ascii_digit())
    )
}

/// The unresolved-marker rejection, narrowed only at already-public user-file
/// content paths: there the public `<redacted>` marker is content, while the
/// private placeholder and the env-sourced marker still reject.
fn rejects_unresolved(path: &str, text: &str) -> bool {
    if is_public_user_file_content(path) {
        [PLACEHOLDER, ENV_REDACTED_VALUE]
            .iter()
            .any(|marker| text.contains(marker))
    } else {
        is_unresolved(text)
    }
}

fn secret_inventory(local: &LocalSecretSlots) -> SecretValues {
    SecretValues::new(secret_inventory_values(local))
}

fn secret_inventory_values(local: &LocalSecretSlots) -> BTreeSet<String> {
    let mut values: BTreeSet<String> = local.0.values().cloned().collect();
    for text in local.0.values() {
        // A copied bearer or URL component must not survive under a benign key
        // merely because its enclosing header/URL was extracted as one slot.
        if let Some((scheme, credential)) = text.split_once(' ')
            && scheme.eq_ignore_ascii_case("bearer")
        {
            values.insert(credential.to_owned());
        }
        if redact_url(text) == *text {
            continue;
        }
        let authority = text
            .split_once("://")
            .map_or(text.as_str(), |(_, tail)| tail);
        let authority = authority.split(['/', '?', '#']).next().unwrap_or("");
        if let Some((userinfo, _)) = authority.rsplit_once('@') {
            for component in userinfo.splitn(2, ':') {
                values.insert(component.to_owned());
                values.insert(
                    percent_encoding::percent_decode_str(component)
                        .decode_utf8_lossy()
                        .into_owned(),
                );
            }
        }
        if let Some((_, query)) = text.split_once('?') {
            for parameter in query.split('#').next().unwrap_or("").split('&') {
                if let Some((name, value)) = parameter.split_once('=')
                    && is_sensitive_query_parameter_name(name)
                {
                    values.insert(value.to_owned());
                    values.insert(
                        percent_encoding::percent_decode_str(&value.replace('+', " "))
                            .decode_utf8_lossy()
                            .into_owned(),
                    );
                }
            }
        }
    }
    values
}

fn typed_value(run: &BenchmarkRun) -> Result<Value, JoinRejection> {
    let bytes = bounded_json(run)?;
    let text = std::str::from_utf8(&bytes).map_err(|_| JoinRejection::InvalidData)?;
    // JSON Value cannot retain duplicate keys from a custom map serializer.
    // Refuse rather than silently change semantics while projecting the run.
    if json_has_duplicate_keys(text) {
        return Err(JoinRejection::UnsupportedSecret);
    }
    serde_json::from_slice(&bytes).map_err(|_| JoinRejection::InvalidData)
}
fn projected_slot_value(slot: &SecretSlot) -> &str {
    if is_dataset_path_slot(&slot.path) {
        slot.public_url.as_deref().unwrap_or(PLACEHOLDER)
    } else {
        PLACEHOLDER
    }
}

fn projected_slot_values(slots: &[SecretSlot]) -> BTreeMap<String, String> {
    slots
        .iter()
        .map(|slot| (slot.path.clone(), projected_slot_value(slot).to_owned()))
        .collect()
}

/// Decoded inspection view of a run; never the records serialization
/// authority. Callers run guard/admission checks on this view only.
pub fn run_inspection_view(run: &BenchmarkRun) -> Result<Value, JoinRejection> {
    typed_value(run)
}

/// Fill declared string slots without normalizing untouched records bytes.
/// `fills` are full run pointers to decoded replacement strings; the caller
/// must prove each pointer is a declared slot before calling.
pub fn fill_run_slots_preserving_records(
    run: &mut BenchmarkRun,
    fills: &[(String, String)],
) -> Result<(), JoinRejection> {
    let backing = collect_records(run);
    let mut value = typed_value(run)?;
    for (path, secret) in fills {
        let target = value.pointer_mut(path).ok_or(JoinRejection::SecretSlots)?;
        *target = Value::String(secret.clone());
    }
    *run = serde_json::from_value(value).map_err(|_| JoinRejection::SecretSlots)?;
    let replacements: BTreeMap<String, String> = fills.iter().cloned().collect();
    reattach_records(run, backing, &replacements)
}

/// Canonical digest input: the ordinary canonical view with each present
/// records member nulled, followed by one explicit frame per present records
/// member (9-byte NUL marker, u64 index, u64 length, raw bytes). Records bind
/// their full raw bytes — whitespace, escape spelling, key order and numeric
/// lexemes are all distinct inputs — while ordinary non-records JSON keeps its
/// existing map sorting and numeric normalization.
///
/// Bounds: the digest/restore proof may precede encode(), so the 8 MiB wire
/// precheck runs first. With W wire bytes, N present records and R raw bytes,
/// the typed file-dataset envelope forces W >= R + 39N; the nulled ordinary
/// view is B <= W - R + 4N (which may exceed the wire cap for many short
/// records, and ignores that re-serialization can EXPAND short numeric
/// lexemes, e.g. 9e9 -> 9000000000.0: a contrived input could then exceed the
/// scratch bound while its wire fits — the writer still fails closed with
/// Limit, strictly more permissive than the 1x-capped canonical input);
/// frames add exactly 25N bytes. The framed total
/// T = B + R + 25N <= W + 29N <= W + 29W/39 = 68W/39 (~1.744W) stays under
/// 2 * MAX_RUN_BYTES, charged to one explicitly checked scratch writer —
/// never to the wire budget and never to an unbounded buffer.
fn canonical_bytes(projection: &SecretFreeRun) -> Result<Vec<u8>, JoinRejection> {
    // Wire-size precheck: digest/restore must not accept what encode refuses.
    let wire = bounded_json(projection)?;
    let mut value: Value = serde_json::from_slice(&wire).map_err(|_| JoinRejection::InvalidData)?;
    let mut frames: Vec<(u64, &[u8])> = Vec::new();
    if let Some(datasets) = &projection.run.cfg.datasets {
        let view = value
            .pointer_mut("/run/cfg/datasets")
            .and_then(Value::as_array_mut)
            .ok_or(JoinRejection::InvalidData)?;
        for (index, dataset) in datasets.iter().enumerate() {
            let Dataset::File(file) = dataset else {
                continue;
            };
            let Some(records) = &file.records else {
                continue;
            };
            let member = view
                .get_mut(index)
                .and_then(Value::as_object_mut)
                .ok_or(JoinRejection::InvalidData)?;
            if !member.contains_key("records") {
                return Err(JoinRejection::InvalidData);
            }
            member.insert("records".to_owned(), Value::Null);
            frames.push((index as u64, records.get().as_bytes()));
        }
    }
    fn sort(value: &mut Value) {
        match value {
            Value::Object(map) => {
                map.sort_keys();
                for value in map.values_mut() {
                    sort(value);
                }
            }
            Value::Array(values) => {
                for value in values {
                    sort(value);
                }
            }
            _ => {}
        }
    }
    sort(&mut value);
    struct Checked(Vec<u8>);
    impl Write for Checked {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if bytes.len() > (2 * MAX_RUN_BYTES).saturating_sub(self.0.len()) {
                return Err(io::ErrorKind::FileTooLarge.into());
            }
            self.0.extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let mut out = Checked(Vec::new());
    serde_json::to_writer(&mut out, &value).map_err(|_| JoinRejection::Limit)?;
    for (index, raw) in frames {
        out.write_all(b"\x00records\x00")
            .and_then(|()| out.write_all(&index.to_le_bytes()))
            .and_then(|()| out.write_all(&(raw.len() as u64).to_le_bytes()))
            .and_then(|()| out.write_all(raw))
            .map_err(|_| JoinRejection::Limit)?;
    }
    Ok(out.0)
}
fn bounded_json<T: Serialize>(value: &T) -> Result<Vec<u8>, JoinRejection> {
    struct Bounded(Vec<u8>);
    impl Write for Bounded {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if bytes.len() > MAX_RUN_BYTES.saturating_sub(self.0.len()) {
                return Err(io::ErrorKind::FileTooLarge.into());
            }
            self.0.extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let mut writer = Bounded(Vec::new());
    serde_json::to_writer(&mut writer, value).map_err(|_| JoinRejection::Limit)?;
    Ok(writer.0)
}
