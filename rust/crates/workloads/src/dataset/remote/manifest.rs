// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The `aiperf.json` manifest a publisher ships with a trace, and its checks.
//!
//! A reference to a repo, folder, or prefix is only usable when its root holds
//! this manifest: it names the data file and the loader that reads it. A single
//! file may also carry a `<file>.aiperf.json` sidecar, which supplies the same
//! defaults without naming a path. Both forms are validated here, before any
//! data is downloaded.

use serde_json::Map;
use serde_json::Value;

use crate::dataset::remote::error::RemoteError;
use crate::dataset::remote::error::RemoteErrorKind;
use crate::dataset::remote::error::RemoteStage;

/// Manifest schema version this build understands.
pub const SUPPORTED_MANIFEST_VERSION: u64 = 1;

/// File name of the manifest at a repo or prefix root.
pub const ROOT_MANIFEST_NAME: &str = "aiperf.json";

/// Suffix of the sidecar manifest beside a single data file.
pub const SIDECAR_SUFFIX: &str = ".aiperf.json";

/// Largest manifest this reader accepts, matching the oracle's 1 MiB bound.
pub const MAX_MANIFEST_BYTES: usize = 1 << 20;

const SCHEMA_HINT: &str =
    "See docs/benchmark-datasets.md (Remote Published Traces) for the aiperf.json schema";

/// Which manifest form is being parsed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ManifestKind {
    /// The `aiperf.json` at a repo or prefix root; it must name a `path`.
    Root,
    /// The `<file>.aiperf.json` beside one data file; it must not name a `path`.
    Sidecar,
}

impl ManifestKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::Root => "root",
            Self::Sidecar => "sidecar",
        }
    }
}

/// Conditions a run must meet to replay the trace.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ManifestRequires {
    /// PEP 440 version specifier the installed AIPerf must satisfy.
    pub aiperf: Option<String>,
    /// Allowed `--endpoint-type` values.
    pub endpoint_types: Option<Vec<String>>,
    /// Peak recorded input+output tokens of any request in the trace.
    pub max_context_tokens: Option<u64>,
}

/// Publisher-declared metadata for a remote dataset.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Manifest {
    /// Manifest schema version.
    pub aiperf_manifest_version: u64,
    /// Custom dataset loader name, e.g. `mooncake_trace`.
    pub format: Option<String>,
    /// Data file or subdirectory, relative to the repo/prefix root.
    pub path: Option<String>,
    /// Lowercase hex sha256 of the single data file.
    pub sha256: Option<String>,
    /// Hash block size the trace was recorded with.
    pub block_size: Option<u64>,
    /// Compatibility requirements.
    pub requires: ManifestRequires,
    /// Free-text description.
    pub description: Option<String>,
    /// SPDX license identifier.
    pub license: Option<String>,
    /// Tokenizer the trace was recorded with (informational).
    pub tokenizer: Option<String>,
}

fn invalid(reference: &str, what: impl Into<String>) -> RemoteError {
    RemoteError::new(
        reference,
        RemoteErrorKind::ManifestInvalid,
        RemoteStage::Access,
        what,
        SCHEMA_HINT,
    )
}

impl Manifest {
    /// Parse and validate a manifest.
    ///
    /// # Errors
    ///
    /// `MANIFEST_INVALID` for malformed content or a shape the form forbids,
    /// and `INCOMPATIBLE` for a manifest version newer than this build supports.
    pub fn parse(raw: &[u8], kind: ManifestKind, reference: &str) -> Result<Self, RemoteError> {
        if raw.len() > MAX_MANIFEST_BYTES {
            return Err(invalid(
                reference,
                format!("its {} manifest is larger than 1 MiB", kind.as_str()),
            ));
        }
        let data: Value = serde_json::from_slice(raw).map_err(|error| {
            invalid(
                reference,
                format!("its {} manifest is not valid JSON ({error})", kind.as_str()),
            )
        })?;
        let Value::Object(object) = data else {
            return Err(invalid(
                reference,
                format!("its {} manifest is not a JSON object", kind.as_str()),
            ));
        };
        if let Some(version) = object.get("aiperf_manifest_version")
            && let Some(version) = version.as_u64()
            && version > SUPPORTED_MANIFEST_VERSION
        {
            return Err(RemoteError::new(
                reference,
                RemoteErrorKind::Incompatible,
                RemoteStage::Access,
                format!(
                    "its manifest uses aiperf_manifest_version {version}, newer than this \
                     AIPerf supports ({SUPPORTED_MANIFEST_VERSION})"
                ),
                "Upgrade AIPerf",
            ));
        }
        let manifest = Self::from_object(&object, reference)?;
        manifest.check_shape(kind, reference)?;
        manifest.warn_unknown_fields(&object, reference);
        Ok(manifest)
    }

    fn from_object(object: &Map<String, Value>, reference: &str) -> Result<Self, RemoteError> {
        let version = match object.get("aiperf_manifest_version") {
            None => {
                return Err(field_invalid(
                    reference,
                    "aiperf_manifest_version",
                    "Field required",
                ));
            }
            Some(value) => positive_integer(value, "aiperf_manifest_version", reference)?,
        };
        let requires = match object.get("requires") {
            None => ManifestRequires::default(),
            Some(Value::Object(requires)) => ManifestRequires {
                aiperf: optional_string(requires.get("aiperf"), "requires.aiperf", reference)?,
                endpoint_types: match requires.get("endpoint_types") {
                    None | Some(Value::Null) => None,
                    Some(Value::Array(values)) => Some(
                        values
                            .iter()
                            .enumerate()
                            .map(|(index, value)| {
                                value.as_str().map(str::to_owned).ok_or_else(|| {
                                    field_invalid(
                                        reference,
                                        &format!("requires.endpoint_types.{index}"),
                                        "Input should be a valid string",
                                    )
                                })
                            })
                            .collect::<Result<Vec<_>, _>>()?,
                    ),
                    Some(_) => {
                        return Err(field_invalid(
                            reference,
                            "requires.endpoint_types",
                            "Input should be a valid list",
                        ));
                    }
                },
                max_context_tokens: match requires.get("max_context_tokens") {
                    None | Some(Value::Null) => None,
                    Some(value) => Some(positive_integer(
                        value,
                        "requires.max_context_tokens",
                        reference,
                    )?),
                },
            },
            Some(_) => {
                return Err(field_invalid(
                    reference,
                    "requires",
                    "Input should be a valid dictionary",
                ));
            }
        };
        let sha256 = optional_string(object.get("sha256"), "sha256", reference)?;
        if let Some(sha256) = &sha256
            && !is_lowercase_hex_digest(sha256)
        {
            return Err(field_invalid(
                reference,
                "sha256",
                "String should match pattern '^[0-9a-f]{64}$'",
            ));
        }
        Ok(Self {
            aiperf_manifest_version: version,
            format: optional_string(object.get("format"), "format", reference)?,
            path: optional_string(object.get("path"), "path", reference)?,
            sha256,
            block_size: match object.get("block_size") {
                None | Some(Value::Null) => None,
                Some(value) => Some(positive_integer(value, "block_size", reference)?),
            },
            requires,
            description: optional_string(object.get("description"), "description", reference)?,
            license: optional_string(object.get("license"), "license", reference)?,
            tokenizer: optional_string(object.get("tokenizer"), "tokenizer", reference)?,
        })
    }

    fn check_shape(&self, kind: ManifestKind, reference: &str) -> Result<(), RemoteError> {
        match kind {
            ManifestKind::Root => {
                if self.format.is_none() {
                    return Err(invalid(
                        reference,
                        "its aiperf.json does not declare `format`",
                    ));
                }
                if self.path.is_none() {
                    return Err(invalid(
                        reference,
                        "its aiperf.json does not declare `path`",
                    ));
                }
            }
            ManifestKind::Sidecar => {
                if self.path.is_some() {
                    return Err(invalid(reference, "a sidecar manifest must not set `path`"));
                }
            }
        }
        if let Some(path) = &self.path {
            check_contained(path, reference)?;
        }
        Ok(())
    }

    fn warn_unknown_fields(&self, object: &Map<String, Value>, reference: &str) {
        for key in object.keys() {
            if !KNOWN_FIELDS.contains(&key.as_str()) {
                tracing::warn!(
                    reference,
                    field = key.as_str(),
                    "ignoring unknown aiperf.json manifest field"
                );
            }
        }
        if let Some(Value::Object(requires)) = object.get("requires") {
            for key in requires.keys() {
                if !KNOWN_REQUIRES_FIELDS.contains(&key.as_str()) {
                    tracing::warn!(
                        reference,
                        field = key.as_str(),
                        "ignoring unknown aiperf.json requires field"
                    );
                }
            }
        }
    }

    /// Check the manifest's requirements against this run.
    ///
    /// # Errors
    ///
    /// `INCOMPATIBLE` when the AIPerf version or endpoint type does not satisfy
    /// the manifest. A context-length shortfall only logs a warning.
    pub fn check_compatibility(
        &self,
        reference: &str,
        endpoint_type: &str,
        max_context_length: Option<u64>,
        aiperf_version: &str,
    ) -> Result<(), RemoteError> {
        if let Some(specifier) = &self.requires.aiperf {
            let requirement = parse_specifier(specifier).ok_or_else(|| {
                invalid(
                    reference,
                    format!("requires.aiperf '{specifier}' is not a valid version specifier"),
                )
            })?;
            match parse_version(aiperf_version) {
                Some(installed) if !requirement.matches(&installed) => {
                    return Err(RemoteError::new(
                        reference,
                        RemoteErrorKind::Incompatible,
                        RemoteStage::Access,
                        format!(
                            "it requires AIPerf {specifier}, but {aiperf_version} is installed"
                        ),
                        "Upgrade AIPerf",
                    ));
                }
                Some(_) => {}
                None => tracing::warn!(
                    reference,
                    specifier = specifier.as_str(),
                    installed = aiperf_version,
                    "cannot check requires.aiperf because the installed AIPerf version is not a \
                     dotted numeric version"
                ),
            }
        }
        if let Some(types) = self
            .requires
            .endpoint_types
            .as_ref()
            .filter(|types| !types.is_empty())
            && !types.iter().any(|allowed| allowed == endpoint_type)
        {
            return Err(RemoteError::new(
                reference,
                RemoteErrorKind::Incompatible,
                RemoteStage::Access,
                format!(
                    "it supports --endpoint-type {} only, not {endpoint_type}",
                    types.join(", ")
                ),
                "Pass a supported --endpoint-type",
            ));
        }
        if let (Some(required), Some(available)) =
            (self.requires.max_context_tokens, max_context_length)
            && required > available
        {
            tracing::warn!(
                reference,
                peak_tokens = required,
                max_context_length = available,
                "the trace peaks above --max-context-length; longer requests or traces will be \
                 filtered or rejected"
            );
        }
        Ok(())
    }
}

const KNOWN_FIELDS: [&str; 9] = [
    "aiperf_manifest_version",
    "format",
    "path",
    "sha256",
    "block_size",
    "requires",
    "description",
    "license",
    "tokenizer",
];

const KNOWN_REQUIRES_FIELDS: [&str; 3] = ["aiperf", "endpoint_types", "max_context_tokens"];

fn field_invalid(reference: &str, field: &str, message: &str) -> RemoteError {
    invalid(
        reference,
        format!("its manifest field '{field}' is invalid: {message}"),
    )
}

fn optional_string(
    value: Option<&Value>,
    field: &str,
    reference: &str,
) -> Result<Option<String>, RemoteError> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value)) => Ok(Some(value.clone())),
        Some(_) => Err(field_invalid(
            reference,
            field,
            "Input should be a valid string",
        )),
    }
}

fn positive_integer(value: &Value, field: &str, reference: &str) -> Result<u64, RemoteError> {
    match value.as_u64() {
        Some(0) | None => Err(field_invalid(
            reference,
            field,
            "Input should be a valid integer greater than or equal to 1",
        )),
        Some(value) => Ok(value),
    }
}

fn is_lowercase_hex_digest(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// A manifest `path` must stay inside the repo or prefix it belongs to.
fn check_contained(path: &str, reference: &str) -> Result<(), RemoteError> {
    let trimmed = path.trim();
    let has_windows_drive = trimmed.as_bytes().get(1).is_some_and(|byte| *byte == b':')
        && trimmed
            .as_bytes()
            .first()
            .is_some_and(u8::is_ascii_alphabetic);
    // Lexical containment only: the path is relative to a repo or bucket root,
    // never resolved against the local filesystem.
    let escapes = trimmed.split('/').any(|component| component == "..");
    if trimmed.is_empty()
        || trimmed == "."
        || trimmed.contains('\\')
        || trimmed.starts_with('/')
        || has_windows_drive
        || escapes
    {
        return Err(invalid(
            reference,
            format!(
                "its manifest `path` '{path}' must be a relative path inside the repo or prefix"
            ),
        ));
    }
    Ok(())
}

/// A dotted numeric version, as PEP 440 spells one (`0.14`, `1.2.3`).
#[derive(Clone, Debug, Eq)]
pub struct Version {
    release: Vec<u64>,
}

impl PartialEq for Version {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == std::cmp::Ordering::Equal
    }
}

impl Ord for Version {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        let length = self.release.len().max(other.release.len());
        for index in 0..length {
            let left = self.release.get(index).copied().unwrap_or(0);
            let right = other.release.get(index).copied().unwrap_or(0);
            match left.cmp(&right) {
                std::cmp::Ordering::Equal => {}
                ordering => return ordering,
            }
        }
        std::cmp::Ordering::Equal
    }
}

impl PartialOrd for Version {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Parse a dotted numeric version, ignoring a trailing pre-release or local
/// segment the way a comparison against the release tuple does.
#[must_use]
pub fn parse_version(value: &str) -> Option<Version> {
    let value = value.trim();
    let release = value.split(['-', '+']).next().unwrap_or_default();
    let mut parts = Vec::new();
    for part in release.split('.') {
        if part.is_empty() {
            return None;
        }
        parts.push(part.parse::<u64>().ok()?);
    }
    (!parts.is_empty()).then_some(Version { release: parts })
}

/// One clause of a PEP 440 specifier set.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Operator {
    Equal,
    NotEqual,
    Greater,
    GreaterOrEqual,
    Less,
    LessOrEqual,
    Compatible,
}

/// A conjunction of version clauses.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SpecifierSet {
    clauses: Vec<(Operator, Version)>,
}

impl SpecifierSet {
    /// Whether `installed` satisfies every clause.
    #[must_use]
    pub fn matches(&self, installed: &Version) -> bool {
        self.clauses.iter().all(|(operator, bound)| match operator {
            Operator::Equal => installed == bound,
            Operator::NotEqual => installed != bound,
            Operator::Greater => installed > bound,
            Operator::GreaterOrEqual => installed >= bound,
            Operator::Less => installed < bound,
            Operator::LessOrEqual => installed <= bound,
            Operator::Compatible => {
                // `~=X.Y` is `>=X.Y` with the last named component fixed:
                // `~=0.14` allows `<1`, `~=0.14.1` allows `<0.15`.
                if installed < bound {
                    return false;
                }
                let mut upper = bound.release.clone();
                if upper.len() < 2 {
                    return true;
                }
                upper.truncate(upper.len() - 1);
                let last = upper.len() - 1;
                upper[last] += 1;
                *installed < (Version { release: upper })
            }
        })
    }
}

/// Parse a PEP 440 specifier set over the operators publishers use.
///
/// Returns `None` for an operator or version this reader does not support, so
/// the caller can fail closed instead of silently skipping the requirement.
#[must_use]
pub fn parse_specifier(value: &str) -> Option<SpecifierSet> {
    let mut clauses = Vec::new();
    for clause in value.split(',') {
        let clause = clause.trim();
        if clause.is_empty() {
            continue;
        }
        let (operator, rest) = [
            ("~=", Operator::Compatible),
            ("==", Operator::Equal),
            ("!=", Operator::NotEqual),
            (">=", Operator::GreaterOrEqual),
            ("<=", Operator::LessOrEqual),
            (">", Operator::Greater),
            ("<", Operator::Less),
        ]
        .into_iter()
        .find_map(|(prefix, operator)| {
            clause
                .strip_prefix(prefix)
                .map(|rest| (operator, rest.trim()))
        })?;
        if rest.contains('*') {
            return None;
        }
        let version = parse_version(rest)?;
        // PEP 440 requires at least two release components for `~=`; `~=1`
        // would otherwise accept every future major version.
        if operator == Operator::Compatible && version.release.len() < 2 {
            return None;
        }
        clauses.push((operator, version));
    }
    (!clauses.is_empty()).then_some(SpecifierSet { clauses })
}

#[cfg(test)]
mod tests {
    use super::*;

    const REF: &str = "hf://org/repo";

    fn root(body: &str) -> Result<Manifest, RemoteError> {
        Manifest::parse(body.as_bytes(), ManifestKind::Root, REF)
    }

    #[test]
    fn a_root_manifest_names_the_format_and_the_data_path() {
        let manifest = root(
            r#"{"aiperf_manifest_version":1,"format":"mooncake_trace","path":"data/chat.jsonl"}"#,
        )
        .unwrap();
        assert_eq!(manifest.aiperf_manifest_version, 1);
        assert_eq!(manifest.format.as_deref(), Some("mooncake_trace"));
        assert_eq!(manifest.path.as_deref(), Some("data/chat.jsonl"));
    }

    #[test]
    fn a_root_manifest_without_a_format_is_refused() {
        let error = root(r#"{"aiperf_manifest_version":1,"path":"data/chat.jsonl"}"#).unwrap_err();
        assert_eq!(error.kind, RemoteErrorKind::ManifestInvalid);
        assert!(error.what.contains("does not declare `format`"), "{error}");
    }

    #[test]
    fn a_root_manifest_without_a_path_is_refused() {
        let error = root(r#"{"aiperf_manifest_version":1,"format":"mooncake_trace"}"#).unwrap_err();
        assert!(error.what.contains("does not declare `path`"), "{error}");
    }

    #[test]
    fn a_sidecar_manifest_must_not_set_a_path() {
        let error = Manifest::parse(
            br#"{"aiperf_manifest_version":1,"format":"mooncake_trace","path":"x.jsonl"}"#,
            ManifestKind::Sidecar,
            REF,
        )
        .unwrap_err();
        assert!(error.what.contains("must not set `path`"), "{error}");
    }

    #[test]
    fn a_sidecar_manifest_supplies_a_format_without_a_path() {
        let manifest = Manifest::parse(
            br#"{"aiperf_manifest_version":1,"format":"mooncake_trace"}"#,
            ManifestKind::Sidecar,
            REF,
        )
        .unwrap();
        assert_eq!(manifest.format.as_deref(), Some("mooncake_trace"));
    }

    #[test]
    fn a_newer_manifest_version_is_incompatible_not_invalid() {
        let error = root(r#"{"aiperf_manifest_version":2,"format":"x","path":"y"}"#).unwrap_err();
        assert_eq!(error.kind, RemoteErrorKind::Incompatible);
        assert!(error.hint.contains("Upgrade AIPerf"), "{error}");
    }

    #[test]
    fn malformed_json_is_refused_with_the_parser_reason() {
        let error = root("{").unwrap_err();
        assert!(error.what.contains("is not valid JSON"), "{error}");
    }

    #[test]
    fn a_non_object_manifest_is_refused() {
        let error = root("[]").unwrap_err();
        assert!(error.what.contains("is not a JSON object"), "{error}");
    }

    #[test]
    fn a_path_that_escapes_the_prefix_is_refused() {
        for path in ["../secret.jsonl", "/etc/passwd", "a\\b", "C:/x", ".", ""] {
            let body = serde_json::json!({
                "aiperf_manifest_version": 1,
                "format": "mooncake_trace",
                "path": path,
            })
            .to_string();
            let error = root(&body).unwrap_err();
            assert!(
                error
                    .what
                    .contains("must be a relative path inside the repo or prefix"),
                "{path}: {error}"
            );
        }
    }

    #[test]
    fn a_malformed_sha256_is_refused_with_its_pattern() {
        let error = root(r#"{"aiperf_manifest_version":1,"format":"x","path":"y","sha256":"ABC"}"#)
            .unwrap_err();
        assert!(error.what.contains("pattern"), "{error}");
    }

    #[test]
    fn a_well_formed_sha256_is_accepted() {
        let digest = "a".repeat(64);
        let body = format!(
            r#"{{"aiperf_manifest_version":1,"format":"x","path":"y","sha256":"{digest}"}}"#
        );
        assert_eq!(
            root(&body).unwrap().sha256.as_deref(),
            Some(digest.as_str())
        );
    }

    #[test]
    fn requires_endpoint_types_are_enforced() {
        let manifest = root(
            r#"{"aiperf_manifest_version":1,"format":"x","path":"y",
                "requires":{"endpoint_types":["chat","completions"]}}"#,
        )
        .unwrap();
        manifest
            .check_compatibility(REF, "chat", None, "0.14.0")
            .unwrap();
        let error = manifest
            .check_compatibility(REF, "embeddings", None, "0.14.0")
            .unwrap_err();
        assert_eq!(error.kind, RemoteErrorKind::Incompatible);
        assert!(error.what.contains("chat, completions"), "{error}");
    }

    #[test]
    fn requires_aiperf_is_enforced_against_the_installed_version() {
        let manifest = root(
            r#"{"aiperf_manifest_version":1,"format":"x","path":"y",
                "requires":{"aiperf":">=0.14"}}"#,
        )
        .unwrap();
        manifest
            .check_compatibility(REF, "chat", None, "0.14.2")
            .unwrap();
        let error = manifest
            .check_compatibility(REF, "chat", None, "0.13.9")
            .unwrap_err();
        assert!(error.what.contains("it requires AIPerf >=0.14"), "{error}");
    }

    #[test]
    fn an_unparseable_requires_aiperf_fails_closed() {
        let manifest = root(
            r#"{"aiperf_manifest_version":1,"format":"x","path":"y",
                "requires":{"aiperf":"~=not-a-version"}}"#,
        )
        .unwrap();
        let error = manifest
            .check_compatibility(REF, "chat", None, "0.14.0")
            .unwrap_err();
        assert!(
            error.what.contains("is not a valid version specifier"),
            "{error}"
        );
    }

    #[test]
    fn compatible_release_operator_fixes_the_last_named_component() {
        let specifier = parse_specifier("~=0.14.1").unwrap();
        assert!(specifier.matches(&parse_version("0.14.1").unwrap()));
        assert!(specifier.matches(&parse_version("0.14.9").unwrap()));
        assert!(!specifier.matches(&parse_version("0.15.0").unwrap()));
        assert!(!specifier.matches(&parse_version("0.14.0").unwrap()));
    }

    #[test]
    fn versions_compare_by_release_tuple_with_missing_components_as_zero() {
        assert_eq!(parse_version("0.14"), parse_version("0.14.0"));
        assert!(parse_version("0.14.1").unwrap() > parse_version("0.14").unwrap());
    }
}
