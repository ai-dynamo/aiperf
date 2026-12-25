// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Strict, metadata-only Harbor registry lock values: the pinned release
//! metadata lock, its members and metric configuration, the canonical-JSON
//! digest machinery, and the Git URL/commit/path validators. Resolution of a
//! registry into a lock (which retains invocation-private transport authority)
//! stays in `aiperf-eval-execution`.
//!
//! Temporary model-tier host pending the planned `eval-model` fold.

use std::{borrow::Cow, collections::BTreeMap, fmt};

use serde::{Deserialize, Serialize, de};
use serde_json::value::RawValue;
use sha2::{Digest, Sha256};

use super::source_transport::HarborGitTransport;

const SCHEMA: &str = "harbor-dataset-metadata-lock-v1";
const DOMAIN: &[u8] = b"aiperf:harbor-dataset-metadata-lock-v1\0";

/// A refusal at the immutable registry metadata boundary.
#[derive(Debug, PartialEq, Eq)]
pub enum HarborRegistryLockError {
    /// The registry JSON is malformed or fails Harbor `DatasetSpec` validation
    /// (for example an unknown metric type).
    InvalidRegistryJson,
    /// The lock JSON is malformed or contains unrecognized fields.
    InvalidLockJson,
    /// A named structural or identity invariant failed.
    Invalid(&'static str),
    /// The requested release does not exist in these registry bytes.
    ReleaseNotFound,
    /// The lock contents differ from their recorded digest.
    DigestMismatch,
}

impl fmt::Display for HarborRegistryLockError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRegistryJson => f.write_str("invalid Git registry JSON"),
            Self::InvalidLockJson => f.write_str("invalid metadata lock JSON"),
            Self::Invalid(reason) => write!(f, "invalid registry metadata: {reason}"),
            Self::ReleaseNotFound => f.write_str("requested registry release not found"),
            Self::DigestMismatch => f.write_str("metadata lock digest mismatch"),
        }
    }
}

impl std::error::Error for HarborRegistryLockError {}

/// Harbor dataset-level metric kind (the oracle's).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum HarborMetricType {
    /// Sum over trial rewards.
    #[serde(rename = "sum")]
    Sum,
    /// Minimum trial reward.
    #[serde(rename = "min")]
    Min,
    /// Maximum trial reward.
    #[serde(rename = "max")]
    Max,
    /// Mean trial reward; the oracle's default when `type` is absent.
    #[default]
    #[serde(rename = "mean")]
    Mean,
    /// A dataset-shipped script computing the metric (the oracle's).
    #[serde(rename = "uv-script")]
    UvScript,
}

impl HarborMetricType {
    fn as_str(self) -> &'static str {
        match self {
            Self::Sum => "sum",
            Self::Min => "min",
            Self::Max => "max",
            Self::Mean => "mean",
            Self::UvScript => "uv-script",
        }
    }
}

/// Locked Harbor dataset-level metric configuration. Authoring follows the
/// oracle's defaults and ignored extra fields; persisted configurations are strict.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HarborMetricConfig {
    /// Metric kind; defaults to `mean` exactly like the oracle.
    #[serde(rename = "type", default)]
    pub metric_type: HarborMetricType,
    /// Constructor kwargs as canonical JSON, with arbitrary integer tokens retained
    /// exactly rather than converted to floating point. Object keys at every depth
    /// are sorted independently of serde_json's unified `preserve_order` feature.
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        deserialize_with = "deserialize_metric_kwargs"
    )]
    pub kwargs: BTreeMap<String, Box<RawValue>>,
}

impl PartialEq for HarborMetricConfig {
    fn eq(&self, other: &Self) -> bool {
        self.metric_type == other.metric_type
            && self.kwargs.len() == other.kwargs.len()
            && self.kwargs.iter().zip(&other.kwargs).all(
                |((key, value), (other_key, other_value))| {
                    key == other_key && value.get() == other_value.get()
                },
            )
    }
}

impl Eq for HarborMetricConfig {}

/// One ordered registry member; task contents and their hashes have not been acquired.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HarborRegistryMember {
    ordinal: u32,
    name: String,
    git_url: String,
    git_commit_id: String,
    path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) root_default_task_name: Option<String>,
    harbor_publisher_sha256: NotAcquired,
    source_digest: NotAcquired,
    normalized_package_digest: NotAcquired,
}

impl HarborRegistryMember {
    /// One pinned member whose task contents have not been acquired.
    pub fn not_acquired(
        ordinal: u32,
        name: String,
        git_url: String,
        git_commit_id: String,
        path: String,
        root_default_task_name: Option<String>,
    ) -> Self {
        Self {
            ordinal,
            name,
            git_url,
            git_commit_id,
            path,
            root_default_task_name,
            harbor_publisher_sha256: NotAcquired::NotAcquired,
            source_digest: NotAcquired::NotAcquired,
            normalized_package_digest: NotAcquired::NotAcquired,
        }
    }

    /// Zero-based ordinal in the upstream release array.
    pub fn ordinal(&self) -> u32 {
        self.ordinal
    }

    /// Exact upstream task name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Upstream Git identity with HTTP userinfo redacted and SSH username preserved.
    /// This public form keys repository mappings and digests, never a secret URL.
    pub fn git_url(&self) -> &str {
        &self.git_url
    }

    /// Exact task-tree commit (40- or 64-digit hex, case preserved as authored).
    pub fn git_commit_id(&self) -> &str {
        &self.git_commit_id
    }

    /// Repository-relative task directory, normalized like the oracle's
    /// `normalize_git_task_path`: `.` dropped and `..` resolved without escaping.
    pub fn path(&self) -> &str {
        &self.path
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum NotAcquired {
    NotAcquired,
}

/// Ordered, offline-reopenable release metadata; not a task-content or executable dataset lock.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HarborDatasetMetadataLockV1 {
    schema: String,
    registry_git_url: String,
    registry_git_commit: String,
    registry_sha256: String,
    name: String,
    version: String,
    // Omit empty metrics to preserve existing metrics-less locks for identical
    // registry bytes. Absent and explicit-empty authored metrics resolve alike,
    // but their different registry bytes remain distinct provenance.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    metrics: Vec<HarborMetricConfig>,
    members: Vec<HarborRegistryMember>,
    digest_sha256: String,
}

impl HarborDatasetMetadataLockV1 {
    /// Assembles and seals a metadata lock from resolved, redacted registry fields.
    pub fn from_registry_fields(
        registry_git_url: String,
        registry_git_commit: String,
        registry_sha256: String,
        name: String,
        version: String,
        metrics: Vec<HarborMetricConfig>,
        members: Vec<HarborRegistryMember>,
    ) -> Result<Self, HarborRegistryLockError> {
        let mut lock = Self {
            schema: SCHEMA.to_owned(),
            registry_git_url,
            registry_git_commit,
            registry_sha256,
            name,
            version,
            metrics,
            members,
            digest_sha256: String::new(),
        };
        lock.validate_fields()?;
        lock.digest_sha256 = lock.compute_digest()?;
        Ok(lock)
    }

    /// Reopen and verify a metadata lock offline, without consulting the registry or task trees.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, HarborRegistryLockError> {
        let lock: Self =
            serde_json::from_slice(bytes).map_err(|_| HarborRegistryLockError::InvalidLockJson)?;
        lock.validate_fields()?;
        if lock.digest_sha256 != lock.compute_digest()? {
            return Err(HarborRegistryLockError::DigestMismatch);
        }
        Ok(lock)
    }

    /// Serialize the validated lock for durable offline reopening.
    pub fn to_json_bytes(&self) -> Result<Vec<u8>, HarborRegistryLockError> {
        self.validate_fields()?;
        if self.digest_sha256 != self.compute_digest()? {
            return Err(HarborRegistryLockError::DigestMismatch);
        }
        serde_json::to_vec_pretty(self).map_err(|_| HarborRegistryLockError::InvalidLockJson)
    }

    /// Original registry blob SHA-256; reopening does not claim to possess those bytes.
    pub fn registry_sha256(&self) -> &str {
        &self.registry_sha256
    }

    /// Domain-separated canonical SHA-256 over the typed ordered metadata.
    pub fn digest_sha256(&self) -> &str {
        &self.digest_sha256
    }

    /// Exact upstream registry repository URL identity, credential-redacted.
    pub fn registry_git_url(&self) -> &str {
        &self.registry_git_url
    }

    /// Exact registry Git commit (distinct from the release version).
    pub fn registry_git_commit(&self) -> &str {
        &self.registry_git_commit
    }

    /// Release name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Release version.
    pub fn version(&self) -> &str {
        &self.version
    }

    /// Harbor dataset-level metrics authored on the release row
    /// (`DatasetSpec.metrics`), in authored order. Empty when the release authors
    /// none; executable metric resolution forwards each entry's type and kwargs.
    pub fn metrics(&self) -> &[HarborMetricConfig] {
        &self.metrics
    }

    /// Members in original upstream order.
    pub fn members(&self) -> &[HarborRegistryMember] {
        &self.members
    }

    fn validate_fields(&self) -> Result<(), HarborRegistryLockError> {
        if self.schema != SCHEMA {
            return Err(HarborRegistryLockError::Invalid("metadata lock schema"));
        }
        // Reopening validates stored forms without mutating them: a credential-
        // bearing URL or unnormalized path in a lock is tampering, not input to
        // re-redact.
        if redact_git_url(&self.registry_git_url)? != self.registry_git_url {
            return Err(HarborRegistryLockError::Invalid("Git URL"));
        }
        validate_commit(&self.registry_git_commit)?;
        validate_sha256(&self.registry_sha256)?;
        if !self.digest_sha256.is_empty() {
            validate_sha256(&self.digest_sha256)?;
        }
        for (index, member) in self.members.iter().enumerate() {
            if member.ordinal as usize != index {
                return Err(HarborRegistryLockError::Invalid("member ordinal"));
            }
            if redact_git_url(&member.git_url)? != member.git_url {
                return Err(HarborRegistryLockError::Invalid("Git URL"));
            }
            validate_commit(&member.git_commit_id)?;
            if normalize_task_path(&member.path)? != member.path {
                return Err(HarborRegistryLockError::Invalid("task path"));
            }
            if let Some(context) = &member.root_default_task_name {
                const ALPHABET: &[u8] =
                    b"23456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
                if member.path != "."
                    || context.len() != 22
                    || !context.bytes().all(|byte| ALPHABET.contains(&byte))
                {
                    return Err(HarborRegistryLockError::Invalid("root source name context"));
                }
            }
        }
        Ok(())
    }

    fn compute_digest(&self) -> Result<String, HarborRegistryLockError> {
        let mut hash = Sha256::new();
        hash.update(DOMAIN);
        for value in [
            self.schema.as_str(),
            &self.registry_git_url,
            &self.registry_git_commit,
            &self.registry_sha256,
            &self.name,
            &self.version,
        ] {
            frame(&mut hash, value.as_bytes());
        }
        // Empty metrics frame nothing, preserving old metrics-less locks. The
        // exact registry blob hash above still distinguishes authoring bytes.
        if !self.metrics.is_empty() {
            hash.update((self.metrics.len() as u64).to_be_bytes());
            for metric in &self.metrics {
                frame(&mut hash, metric.metric_type.as_str().as_bytes());
                hash.update((metric.kwargs.len() as u64).to_be_bytes());
                for (key, value) in &metric.kwargs {
                    frame(&mut hash, key.as_bytes());
                    let encoded = canonical_json(value, DuplicateKeys::Reject)
                        .map_err(|_| HarborRegistryLockError::Invalid("metric kwargs"))?;
                    frame(&mut hash, encoded.get().as_bytes());
                }
            }
        }
        hash.update((self.members.len() as u64).to_be_bytes());
        for member in &self.members {
            hash.update(member.ordinal.to_be_bytes());
            for value in [
                &member.name,
                &member.git_url,
                &member.git_commit_id,
                &member.path,
            ] {
                frame(&mut hash, value.as_bytes());
            }
            for _ in 0..3 {
                frame(&mut hash, b"not_acquired");
            }
            if let Some(context) = &member.root_default_task_name {
                frame(&mut hash, b"root-default-task-name");
                frame(&mut hash, context.as_bytes());
            }
        }
        Ok(format!("{:x}", hash.finalize()))
    }
}

/// Duplicate-key handling for canonical JSON emission.
#[derive(Clone, Copy)]
pub enum DuplicateKeys {
    /// The last duplicate object key wins, matching the designated JSON backend.
    LastWins,
    /// A duplicate object key is refused.
    Reject,
}

// Children are arena indices, never nested Rust values: both traversal and drop
// remain stack-safe for deeply nested authored JSON, including overwritten values.
enum JsonNode<'a> {
    Scalar(Cow<'a, str>),
    Array(Vec<usize>),
    Object {
        entries: BTreeMap<String, usize>,
        pending_key: Option<String>,
    },
}

enum JsonEmission<'a> {
    Node(usize),
    Token(&'static str),
    Key(&'a str),
}

/// Emits canonical JSON: object keys sorted at every depth, numbers preserved
/// as exact authored slices, strings re-encoded through serde's scalar decoder.
///
/// RawValue has already validated the complete JSON syntax iteratively. Each
/// token is scanned once rather than re-parsing each container's complete
/// subtree. Only string tokens go through serde's scalar decoder; numeric
/// tokens remain exact slices.
pub fn canonical_json(
    value: &RawValue,
    duplicate_keys: DuplicateKeys,
) -> Result<Box<RawValue>, serde_json::Error> {
    let text = value.get();
    let bytes = text.as_bytes();
    let mut nodes = Vec::<JsonNode<'_>>::new();
    let mut containers = Vec::<usize>::new();
    let mut root = None;
    let mut position = 0;
    while let Some(&byte) = bytes.get(position) {
        let (node, is_container) = match byte {
            b'{' => {
                position += 1;
                (
                    JsonNode::Object {
                        entries: BTreeMap::new(),
                        pending_key: None,
                    },
                    true,
                )
            }
            b'[' => {
                position += 1;
                (JsonNode::Array(Vec::new()), true)
            }
            b'}' | b']' => {
                containers.pop().ok_or_else(invalid_json_structure)?;
                position += 1;
                continue;
            }
            b',' | b':' | b' ' | b'\n' | b'\r' | b'\t' => {
                position += 1;
                continue;
            }
            b'"' => {
                let end = json_string_end(bytes, position)?;
                let decoded: String = serde_json::from_str(&text[position..end])?;
                position = end;
                if let Some(&parent) = containers.last()
                    && let JsonNode::Object { pending_key, .. } = &mut nodes[parent]
                    && pending_key.is_none()
                {
                    *pending_key = Some(decoded);
                    continue;
                }
                (
                    JsonNode::Scalar(Cow::Owned(serde_json::to_string(&decoded)?)),
                    false,
                )
            }
            _ => {
                let start = position;
                while bytes.get(position).is_some_and(|byte| {
                    !matches!(*byte, b',' | b']' | b'}') && !byte.is_ascii_whitespace()
                }) {
                    position += 1;
                }
                (
                    JsonNode::Scalar(Cow::Borrowed(&text[start..position])),
                    false,
                )
            }
        };
        let index = nodes.len();
        nodes.push(node);
        // Every index comes from this arena immediately before a container push.
        if let Some(&parent) = containers.last() {
            match &mut nodes[parent] {
                JsonNode::Array(children) => children.push(index),
                JsonNode::Object {
                    entries,
                    pending_key,
                } => {
                    let key = pending_key.take().ok_or_else(invalid_json_structure)?;
                    if matches!(duplicate_keys, DuplicateKeys::Reject) && entries.contains_key(&key)
                    {
                        return Err(de::Error::custom("duplicate JSON object key"));
                    }
                    entries.insert(key, index);
                }
                JsonNode::Scalar(_) => return Err(invalid_json_structure()),
            }
        } else if root.replace(index).is_some() {
            return Err(invalid_json_structure());
        }
        if is_container {
            containers.push(index);
        }
    }
    if !containers.is_empty() {
        return Err(invalid_json_structure());
    }
    let root = root.ok_or_else(invalid_json_structure)?;
    let mut output = String::with_capacity(text.len());
    let mut pending = vec![JsonEmission::Node(root)];
    while let Some(next) = pending.pop() {
        match next {
            JsonEmission::Token(token) => output.push_str(token),
            JsonEmission::Key(key) => output.push_str(&serde_json::to_string(key)?),
            JsonEmission::Node(index) => match &nodes[index] {
                JsonNode::Scalar(json) => output.push_str(json),
                JsonNode::Array(children) => {
                    output.push('[');
                    pending.push(JsonEmission::Token("]"));
                    for (position, &child) in children.iter().enumerate().rev() {
                        pending.push(JsonEmission::Node(child));
                        if position != 0 {
                            pending.push(JsonEmission::Token(","));
                        }
                    }
                }
                JsonNode::Object { entries, .. } => {
                    output.push('{');
                    pending.push(JsonEmission::Token("}"));
                    for (position, (key, &child)) in entries.iter().enumerate().rev() {
                        pending.push(JsonEmission::Node(child));
                        pending.push(JsonEmission::Token(":"));
                        pending.push(JsonEmission::Key(key));
                        if position != 0 {
                            pending.push(JsonEmission::Token(","));
                        }
                    }
                }
            },
        }
    }
    RawValue::from_string(output)
}

fn json_string_end(bytes: &[u8], start: usize) -> Result<usize, serde_json::Error> {
    let mut position = start + 1;
    while let Some(&byte) = bytes.get(position) {
        match byte {
            b'"' => return Ok(position + 1),
            b'\\' => position += 2,
            _ => position += 1,
        }
    }
    Err(invalid_json_structure())
}

fn invalid_json_structure() -> serde_json::Error {
    de::Error::custom("invalid JSON structure")
}

fn deserialize_metric_kwargs<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<BTreeMap<String, Box<RawValue>>, D::Error> {
    let value = Box::<RawValue>::deserialize(deserializer)?;
    let canonical = canonical_json(&value, DuplicateKeys::Reject).map_err(de::Error::custom)?;
    serde_json::from_str(canonical.get()).map_err(de::Error::custom)
}

fn frame(hash: &mut Sha256, value: &[u8]) {
    hash.update((value.len() as u64).to_be_bytes());
    hash.update(value);
}

/// Full Git object ids accepted by the oracle (its `_GIT_COMMIT_RE`):
/// 40- or 64-digit hex, either case, stored as authored.
pub fn validate_commit(value: &str) -> Result<(), HarborRegistryLockError> {
    if !matches!(value.len(), 40 | 64) || !value.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(HarborRegistryLockError::Invalid("Git commit"));
    }
    Ok(())
}

fn validate_sha256(value: &str) -> Result<(), HarborRegistryLockError> {
    if !crate::model::wire::image::is_sha256_hex(value) {
        return Err(HarborRegistryLockError::Invalid("SHA-256 digest"));
    }
    Ok(())
}

/// Normalizes a Harbor registry task path like the oracle's
/// `normalize_git_task_path`: the path must be
/// repository-relative, empty and `.` segments are dropped, and `..` is resolved
/// lexically and refused when it would escape the repository. Every other authored
/// character (spaces, non-ASCII, `%`, `?`) is literal Git path content. A path that
/// normalizes to the repository root (`"."`, `""`, `"foo/.."`) names the root as
/// the task directory and is stored as `"."`, exactly the oracle's `Path` result.
pub fn normalize_task_path(value: &str) -> Result<String, HarborRegistryLockError> {
    if value.starts_with('/') || value.contains('\0') {
        return Err(HarborRegistryLockError::Invalid("task path"));
    }
    let mut segments = Vec::new();
    for segment in value.split('/') {
        match segment {
            "" | "." => {}
            ".." => {
                if segments.pop().is_none() {
                    return Err(HarborRegistryLockError::Invalid("task path"));
                }
            }
            segment => segments.push(segment),
        }
    }
    if segments.is_empty() {
        return Ok(".".to_owned());
    }
    Ok(segments.join("/"))
}

/// Uses the shared transport parser: HTTP userinfo is private, SSH usernames are identity.
pub fn redact_git_url(value: &str) -> Result<String, HarborRegistryLockError> {
    HarborGitTransport::parse(value).map(|transport| transport.public_url().to_owned())
}
