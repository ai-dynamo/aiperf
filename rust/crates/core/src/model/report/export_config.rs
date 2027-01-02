// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed export policy decoded from the wire `cfg.export` block.
//!
//! Every config struct lives here so plugin exporters can decode the policy
//! without depending on `aiperf-engine`.

use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

use serde_json::Value;
use serde_json::value::RawValue;

use crate::fsio::raw_json::{
    RawJsonError, RawJsonLimits, Substitution, apply_substitutions, bounded_json, inspect_finite,
    overlay_values,
};

/// Admission budget for authored profile configuration (the native execute
/// boundary admits at most 64 MiB). Independent distributed limits stay smaller.
pub const PROJECTED_CONFIG_LIMITS: RawJsonLimits = RawJsonLimits {
    max_bytes: 64 * 1024 * 1024,
    max_depth: 128,
};

/// Producer-attested selection coverage of a raw records member.
/// The carrier stores this provenance; it cannot verify authoring selection.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RecordsCoverage {
    /// The entire authored member was selected without filtering its children.
    WholeMember,
    /// The raw text is the exact selected subtree, not the unfiltered source.
    ProjectedSubtree,
}

/// Raw records associated with explicit source and projected dataset indices.
/// Construct this before the first decoded-value conversion. The producer must
/// establish coverage and source identity from authorship, never from rounded
/// decoded equality. The carrier only checks identity uniqueness and path presence.
#[derive(Clone)]
pub struct RecordsBacking {
    source_index: usize,
    path: Vec<String>,
    coverage: RecordsCoverage,
    raw: Box<RawValue>,
    substitutions: Vec<Substitution>,
}

impl std::fmt::Debug for RecordsBacking {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RecordsBacking")
            .field("source_index", &self.source_index)
            .field("coverage", &self.coverage)
            .field("raw_bytes", &self.raw.get().len())
            .field("substitutions", &self.substitutions.len())
            .finish_non_exhaustive()
    }
}

impl RecordsBacking {
    /// Attest an explicit source-to-projection mapping and its selection coverage.
    /// A present parent path alone is not coverage. Partial selectors require
    /// `ProjectedSubtree` bytes produced without a lossy decoded round trip.
    pub fn new(
        source_index: usize,
        projected_index: usize,
        coverage: RecordsCoverage,
        raw: Box<RawValue>,
    ) -> Self {
        Self {
            source_index,
            path: vec![
                "datasets".to_owned(),
                projected_index.to_string(),
                "records".to_owned(),
            ],
            coverage,
            raw,
            substitutions: Vec::new(),
        }
    }

    fn text(&self, limits: RawJsonLimits) -> Result<String, RawJsonError> {
        apply_substitutions(self.raw.get(), &self.substitutions, limits)
    }
}

/// Process-local display projection with records-local byte authority.
/// Ordinary consumers use the decoded view; JSON emitters must use the explicit
/// text methods. The local Serialize implementation emits checked raw JSON;
/// this is not an authorable wire DTO and has no Deserialize implementation.
#[derive(Clone)]
pub struct ProjectedConfigView {
    view: Value,
    records: Vec<RecordsBacking>,
    limits: RawJsonLimits,
}

impl std::fmt::Debug for ProjectedConfigView {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProjectedConfigView")
            .field("records", &self.records.len())
            .finish_non_exhaustive()
    }
}

impl Default for ProjectedConfigView {
    fn default() -> Self {
        Self {
            view: Value::Null,
            records: Vec::new(),
            limits: PROJECTED_CONFIG_LIMITS,
        }
    }
}

impl serde::Serialize for ProjectedConfigView {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let text = self
            .to_json_text(false)
            .map_err(<S::Error as serde::ser::Error>::custom)?;
        let raw = RawValue::from_string(text).map_err(|_| {
            <S::Error as serde::ser::Error>::custom("invalid projected config JSON")
        })?;
        serde::Serialize::serialize(&raw, serializer)
    }
}

impl ProjectedConfigView {
    /// Associate only producer-proven, actually selected records members.
    /// Missing members and duplicate source/projected identities fail closed;
    /// omitted members must not be supplied. No decoded equality authorizes raw
    /// reattachment. Bounds cover the decoded view and total raw backing each.
    pub fn new(
        view: Value,
        records: Vec<RecordsBacking>,
        limits: RawJsonLimits,
    ) -> Result<Self, RawJsonError> {
        let mut sources = std::collections::BTreeSet::new();
        let mut paths = std::collections::BTreeSet::new();
        let mut raw_bytes = 0usize;
        for backing in &records {
            if !sources.insert(backing.source_index)
                || !paths.insert(&backing.path)
                || at_path(&view, &backing.path).is_none()
            {
                return Err(RawJsonError::InvalidData);
            }
            raw_bytes = raw_bytes
                .checked_add(backing.raw.get().len())
                .filter(|bytes| *bytes <= limits.max_bytes)
                .ok_or(RawJsonError::Limit)?;
            inspect_finite(
                backing.raw.get(),
                RawJsonLimits {
                    max_bytes: limits.max_bytes,
                    max_depth: limits.max_depth.saturating_sub(backing.path.len()),
                },
            )?;
        }
        validate_view_depth(&view, 0, limits)?;
        bounded_json(&view, false, limits.max_bytes)?;
        Ok(Self {
            view,
            records,
            limits,
        })
    }

    /// Ordinary decoded inspection view; not the records serialization authority.
    pub fn view(&self) -> &Value {
        &self.view
    }

    /// Mutate ordinary display fields (for example replay-scope metadata).
    /// Backed-record edits are unsupported: semantic divergence refuses emission
    /// and poisons a subsequent nonempty inventory pass. Use
    /// `redact_secret_values` for privacy edits. Equal rounded assignments cannot
    /// reveal lexical intent; this guard never establishes raw identity/coverage.
    pub fn view_mut(&mut self) -> &mut Value {
        &mut self.view
    }

    /// Serialize ordinary fields with serde and restore selected raw members.
    /// The emitted size is at most the bounded view plus bounded raw backing.
    pub fn to_json_text(&self, pretty: bool) -> Result<String, RawJsonError> {
        // This path admits the view itself, so it restores into the document
        // through the validated body: `overlay_in_json_text` re-runs
        // `check_backed_views` for its own callers, and repeating it here would
        // re-parse every raw records member a second time for one emission.
        self.check_backed_views()?;
        let text = bounded_json(&self.view, pretty, self.limits.max_bytes)?;
        let max_bytes = self
            .limits
            .max_bytes
            .checked_mul(2)
            .ok_or(RawJsonError::Limit)?;
        self.overlay_checked(&text, &[], max_bytes)
    }

    /// Restore records into a sink's already serialized document at `prefix`.
    /// Sinks retain their own root layout, formatting and whole-document budget.
    /// No backing preserves document bytes after view admission and budget checks succeed; missing paths fail closed.
    pub fn overlay_in_json_text(
        &self,
        document: &str,
        prefix: &[String],
        max_bytes: usize,
    ) -> Result<String, RawJsonError> {
        if document.len() > max_bytes {
            return Err(RawJsonError::Limit);
        }
        self.check_backed_views()?;
        self.overlay_checked(document, prefix, max_bytes)
    }

    /// Restore backed records into a document the caller has already bounded to
    /// `max_bytes` and validated with [`Self::check_backed_views`].
    fn overlay_checked(
        &self,
        document: &str,
        prefix: &[String],
        max_bytes: usize,
    ) -> Result<String, RawJsonError> {
        if self.records.is_empty() {
            return Ok(document.to_owned());
        }
        let mut replacements = BTreeMap::new();
        let mut raw_bytes = 0usize;
        for backing in &self.records {
            let raw = backing.text(self.limits)?;
            raw_bytes = raw_bytes
                .checked_add(raw.len())
                .filter(|bytes| *bytes <= self.limits.max_bytes)
                .ok_or(RawJsonError::Limit)?;
            let mut path = prefix.to_vec();
            path.extend(backing.path.iter().cloned());
            replacements.insert(path, raw);
        }
        overlay_values(
            document,
            &replacements,
            RawJsonLimits {
                max_bytes,
                max_depth: self
                    .limits
                    .max_depth
                    .checked_add(prefix.len())
                    .ok_or(RawJsonError::Limit)?,
            },
        )
    }

    /// Apply existing inventory policy to every raw key/string occurrence and
    /// the ordinary decoded view. Repeated passes retain previous edits. Any
    /// failure poisons the carrier to a marker before returning a content-free
    /// error, so a caller cannot accidentally emit the original after failure.
    pub fn redact_secret_values(
        &mut self,
        secrets: &crate::model::exchange::redact::SecretValues,
    ) -> Result<(), RawJsonError> {
        if secrets.is_empty() {
            return Ok(());
        }
        let result = self.redacted(secrets);
        match result {
            Ok(next) => {
                *self = next;
                Ok(())
            }
            Err(error) => {
                self.view =
                    Value::String(crate::model::exchange::redact::ENV_REDACTED_VALUE.to_owned());
                self.records.clear();
                Err(error)
            }
        }
    }

    // Decoded comparison is a semantic-drift REJECTION only. It neither chooses
    // backing nor proves lexical equivalence: distinct wide IDs may compare equal.
    fn check_backed_views(&self) -> Result<(), RawJsonError> {
        validate_view_depth(&self.view, 0, self.limits)?;
        bounded_json(&self.view, false, self.limits.max_bytes)?;
        let mut raw_bytes = 0usize;
        for backing in &self.records {
            let member = at_path(&self.view, &backing.path).ok_or(RawJsonError::SlotMismatch)?;
            let raw = backing.text(self.limits)?;
            raw_bytes = raw_bytes
                .checked_add(raw.len())
                .filter(|bytes| *bytes <= self.limits.max_bytes)
                .ok_or(RawJsonError::Limit)?;
            let decoded = inspect_finite(
                &raw,
                RawJsonLimits {
                    max_bytes: self.limits.max_bytes,
                    max_depth: self.limits.max_depth.saturating_sub(backing.path.len()),
                },
            )?;
            if member != &decoded {
                return Err(RawJsonError::InvalidData);
            }
        }
        Ok(())
    }

    fn redacted(
        &self,
        secrets: &crate::model::exchange::redact::SecretValues,
    ) -> Result<Self, RawJsonError> {
        self.check_backed_views()?;
        let mut next = self.clone();
        // Redact ordinary content before installing independently once-redacted
        // raw records. Newly generated collision suffixes must not be redacted twice.
        secrets.redact_json(&mut next.view);
        let mut raw_bytes = 0usize;
        for backing in &mut next.records {
            // Fold previous edits into the current raw authority before taking
            // new coordinates. Untouched lexemes are never decoded/re-encoded.
            let current = RawValue::from_string(backing.text(self.limits)?)
                .map_err(|_| RawJsonError::InvalidData)?;
            let edits = crate::model::exchange::redact::redact_raw_records(
                current.get(),
                secrets,
                self.limits,
            )?;
            let text = apply_substitutions(current.get(), &edits, self.limits)?;
            raw_bytes = raw_bytes
                .checked_add(text.len())
                .filter(|bytes| *bytes <= self.limits.max_bytes)
                .ok_or(RawJsonError::Limit)?;
            let decoded = inspect_finite(&text, self.limits)?;
            let renamed_path = redacted_path(&self.view, &backing.path, secrets)?;
            *at_path_mut(&mut next.view, &renamed_path).ok_or(RawJsonError::InvalidData)? = decoded;
            backing.path = renamed_path;
            backing.raw = current;
            backing.substitutions = edits;
        }
        next.check_backed_views()?;
        Ok(next)
    }
}

fn at_path<'a>(value: &'a Value, path: &[String]) -> Option<&'a Value> {
    path.iter().try_fold(value, |value, segment| match value {
        Value::Object(map) => map.get(segment),
        Value::Array(items) => items.get(segment.parse::<usize>().ok()?),
        _ => None,
    })
}

fn at_path_mut<'a>(value: &'a mut Value, path: &[String]) -> Option<&'a mut Value> {
    path.iter().try_fold(value, |value, segment| match value {
        Value::Object(map) => map.get_mut(segment),
        Value::Array(items) => items.get_mut(segment.parse::<usize>().ok()?),
        _ => None,
    })
}

fn validate_view_depth(
    value: &Value,
    depth: usize,
    limits: RawJsonLimits,
) -> Result<(), RawJsonError> {
    match value {
        Value::Object(map) => {
            if depth >= limits.max_depth {
                return Err(RawJsonError::Limit);
            }
            for child in map.values() {
                validate_view_depth(child, depth + 1, limits)?;
            }
        }
        Value::Array(items) => {
            if depth >= limits.max_depth {
                return Err(RawJsonError::Limit);
            }
            for child in items {
                validate_view_depth(child, depth + 1, limits)?;
            }
        }
        _ => {}
    }
    Ok(())
}

// Follow the existing redact_json key-collision policy along the backing path.
// Structural names have no inventory exemption and may themselves be private.
// Keep reservation/order/suffix behavior aligned with redact_json and the raw
// key visitor; collision/structural-path tests compare against the existing policy.
fn redacted_path(
    value: &Value,
    path: &[String],
    secrets: &crate::model::exchange::redact::SecretValues,
) -> Result<Vec<String>, RawJsonError> {
    let mut current = value;
    let mut out = Vec::new();
    for segment in path {
        match current {
            Value::Object(map) => {
                let reserved: std::collections::BTreeSet<_> =
                    map.keys().map(String::as_str).collect();
                let mut assigned = std::collections::BTreeSet::new();
                let mut renamed = None;
                for key in map.keys() {
                    let mut sanitized = secrets.redact_text(key);
                    if sanitized != *key {
                        let base = sanitized.clone();
                        let mut index = 0usize;
                        while reserved.contains(sanitized.as_str()) || assigned.contains(&sanitized)
                        {
                            index += 1;
                            sanitized = format!("{base}#{index}");
                        }
                    }
                    assigned.insert(sanitized.clone());
                    if key == segment {
                        renamed = Some(sanitized);
                        break;
                    }
                }
                out.push(renamed.ok_or(RawJsonError::InvalidData)?);
                current = map.get(segment).ok_or(RawJsonError::InvalidData)?;
            }
            Value::Array(items) => {
                out.push(segment.clone());
                current = items
                    .get(
                        segment
                            .parse::<usize>()
                            .map_err(|_| RawJsonError::InvalidData)?,
                    )
                    .ok_or(RawJsonError::InvalidData)?;
            }
            _ => return Err(RawJsonError::InvalidData),
        }
    }
    Ok(out)
}

#[cfg(test)]
mod projected_config_tests {
    use super::*;
    use crate::model::exchange::redact::{ENV_REDACTED_VALUE, SecretValues};
    use serde_json::json;

    const LIMITS: RawJsonLimits = RawJsonLimits {
        max_bytes: 16 * 1024,
        max_depth: 32,
    };
    const RECORDS_A: &str =
        r#"[ { "id":18446744073709551616, "n":1e2, "escaped\u006b":"a\u0062\/c", "utf8":"é😀" } ]"#;
    const RECORDS_B: &str =
        r#"[ { "id":18446744073709551617, "n":1e2, "escaped\u006b":"a\u0062\/c", "utf8":"é😀" } ]"#;

    fn carrier(raw: &str) -> ProjectedConfigView {
        let decoded: Value = serde_json::from_str(raw).unwrap();
        ProjectedConfigView::new(
            json!({"datasets": [{"name": "main", "records": decoded}], "keep": 3}),
            vec![RecordsBacking::new(
                0,
                0,
                RecordsCoverage::WholeMember,
                RawValue::from_string(raw.to_owned()).unwrap(),
            )],
            LIMITS,
        )
        .unwrap()
    }

    #[test]
    fn projected_records_preserve_adjacent_wide_ids_and_every_untouched_lexeme() {
        let a = carrier(RECORDS_A);
        let b = carrier(RECORDS_B);
        // This demonstrates why decoded equality is never reattachment proof.
        assert_eq!(a.view(), b.view());
        for pretty in [false, true] {
            let text_a = a.to_json_text(pretty).unwrap();
            let text_b = b.to_json_text(pretty).unwrap();
            assert!(text_a.contains(RECORDS_A));
            assert!(text_b.contains(RECORDS_B));
            assert_ne!(text_a, text_b);
        }
    }

    #[test]
    fn projected_records_allow_ordinary_metadata_edits_and_prefixed_emission() {
        let mut config = carrier(RECORDS_B);
        config.view_mut()["random_seed_replay_scope"] = json!("worker-count-dependent");
        let document =
            serde_json::to_string_pretty(&json!({"input_config": config.view(), "metric": 1}))
                .unwrap();
        let rendered = config
            .overlay_in_json_text(&document, &["input_config".to_owned()], 32 * 1024)
            .unwrap();
        assert!(rendered.contains(RECORDS_B));
        let decoded: Value = serde_json::from_str(&rendered).unwrap();
        assert_eq!(
            decoded["input_config"]["random_seed_replay_scope"],
            "worker-count-dependent"
        );
        config.view_mut()["datasets"][0]
            .as_object_mut()
            .unwrap()
            .remove("records");
        assert_eq!(config.to_json_text(false), Err(RawJsonError::SlotMismatch));
    }

    #[test]
    fn projected_backed_record_edits_refuse_both_emission_entrypoints() {
        let raw = r#"{"private":"local-mutation-canary","items":["one","two"]}"#;
        for edit in 0..5 {
            let mut config = carrier(raw);
            // Even a sink document created before mutation cannot bypass refusal.
            let document = serde_json::to_string(&json!({"input_config": config.view()})).unwrap();
            let records = &mut config.view_mut()["datasets"][0]["records"];
            match edit {
                0 => records["private"] = json!(ENV_REDACTED_VALUE),
                1 => {
                    let value = records.as_object_mut().unwrap().remove("private").unwrap();
                    records["renamed"] = value;
                }
                2 => records["items"].as_array_mut().unwrap().swap(0, 1),
                3 => *records = Value::Null,
                _ => records["items"] = json!({"changed": true}),
            }
            for pretty in [false, true] {
                let error = config.to_json_text(pretty).unwrap_err();
                assert_eq!(error, RawJsonError::InvalidData);
                assert!(!error.to_string().contains("local-mutation-canary"));
            }
            let error = config
                .overlay_in_json_text(&document, &["input_config".to_owned()], 32 * 1024)
                .unwrap_err();
            assert_eq!(error, RawJsonError::InvalidData);
            assert!(!error.to_string().contains("local-mutation-canary"));
        }
    }

    #[test]
    fn projected_inventory_refuses_prior_decoded_record_drift_and_poisons() {
        let raw = r#"{"private":"local-poison-canary","items":["one","two"]}"#;
        for edit in 0..4 {
            let mut config = carrier(raw);
            let records = &mut config.view_mut()["datasets"][0]["records"];
            match edit {
                0 => records["private"] = json!(ENV_REDACTED_VALUE),
                1 => {
                    records.as_object_mut().unwrap().remove("private");
                }
                2 => records["items"].as_array_mut().unwrap().swap(0, 1),
                _ => *records = json!([]),
            }
            let error = config
                .redact_secret_values(&SecretValues::new(["unrelated-inventory".to_owned()]))
                .unwrap_err();
            assert_eq!(error, RawJsonError::InvalidData);
            assert!(!error.to_string().contains("local-poison-canary"));
            assert_eq!(config.view(), &json!(ENV_REDACTED_VALUE));
            assert!(config.records.is_empty());
            let emitted = config.to_json_text(false).unwrap();
            assert_eq!(emitted, serde_json::to_string(ENV_REDACTED_VALUE).unwrap());
            assert!(!emitted.contains("local-poison-canary"));
            assert_eq!(
                config.overlay_in_json_text(&emitted, &[], 1024).unwrap(),
                emitted
            );
        }
    }

    #[test]
    fn projected_metadata_edits_keep_original_exact_raw_authority() {
        let mut a = carrier(RECORDS_A);
        let mut b = carrier(RECORDS_B);
        assert_eq!(a.view(), b.view());
        for (config, expected) in [(&mut a, RECORDS_A), (&mut b, RECORDS_B)] {
            config.view_mut()["random_seed_replay_scope"] = json!("worker-count-dependent");
            config.view_mut()["ordinary"] = json!({"changed": true});
            let document = serde_json::to_string(&json!({"input_config": config.view()})).unwrap();
            assert!(config.to_json_text(false).unwrap().contains(expected));
            assert!(
                config
                    .overlay_in_json_text(&document, &["input_config".to_owned()], 32 * 1024)
                    .unwrap()
                    .contains(expected)
            );
            config
                .redact_secret_values(&SecretValues::new(["unrelated-inventory".to_owned()]))
                .unwrap();
            assert!(config.to_json_text(false).unwrap().contains(expected));
            assert_eq!(config.view()["ordinary"], json!({"changed": true}));
        }
        // Equal decoded views cannot select or swap their distinct raw sources.
        assert_eq!(a.view(), b.view());
        assert_ne!(
            a.to_json_text(false).unwrap(),
            b.to_json_text(false).unwrap()
        );
    }

    #[test]
    fn projected_raw_collision_suffix_is_not_redacted_twice_in_one_pass() {
        let raw = format!(r#"{{"{ENV_REDACTED_VALUE}":0,"1":2}}"#);
        let mut config = carrier(&raw);
        let secrets = SecretValues::new(["1".to_owned()]);
        let mut oracle: Value = serde_json::from_str(&raw).unwrap();
        secrets.redact_json(&mut oracle);
        config.redact_secret_values(&secrets).unwrap();
        let emitted = config.to_json_text(false).unwrap();
        let expected = format!(r#"{{"{ENV_REDACTED_VALUE}":0,"{ENV_REDACTED_VALUE}#1":2}}"#);
        assert!(emitted.contains(&expected));
        assert_eq!(config.view()["datasets"][0]["records"], oracle);
        assert_eq!(
            serde_json::from_str::<Value>(&emitted).unwrap(),
            *config.view()
        );
        let before = config.view().clone();
        config
            .redact_secret_values(&SecretValues::new(["unrelated-inventory".to_owned()]))
            .unwrap();
        assert_eq!(config.view(), &before);
        assert_eq!(config.to_json_text(false).unwrap(), emitted);
    }

    #[test]
    fn projected_duplicate_collision_and_structural_paths_apply_policy_once() {
        let raw = format!(r#"{{"{ENV_REDACTED_VALUE}":0,"1":2,"\u0031":3}}"#);
        let secrets =
            SecretValues::new(["1".to_owned(), "datasets".to_owned(), "records".to_owned()]);
        let mut config = carrier(&raw);
        // Force ordinary ancestor collision suffixes too; no structural exemption.
        config.view_mut()[ENV_REDACTED_VALUE] = json!("reserved");
        let mut oracle = config.view().clone();
        secrets.redact_json(&mut oracle);
        config.redact_secret_values(&secrets).unwrap();
        let emitted = config.to_json_text(false).unwrap();
        let expected = format!(
            r#"{{"{ENV_REDACTED_VALUE}":0,"{ENV_REDACTED_VALUE}#1":2,"{ENV_REDACTED_VALUE}#1":3}}"#
        );
        assert!(emitted.contains(&expected));
        assert!(!emitted.contains("datasets"));
        assert!(!emitted.contains("records"));
        assert_eq!(
            emitted
                .matches(&format!(r#""{ENV_REDACTED_VALUE}#1":2"#))
                .count(),
            1
        );
        assert_eq!(
            emitted
                .matches(&format!(r#""{ENV_REDACTED_VALUE}#1":3"#))
                .count(),
            1
        );
        assert_eq!(config.view(), &oracle);
        assert_eq!(
            serde_json::from_str::<Value>(&emitted).unwrap(),
            *config.view()
        );
        let before = config.view().clone();
        config
            .redact_secret_values(&SecretValues::new(["unrelated-inventory".to_owned()]))
            .unwrap();
        assert_eq!(config.view(), &before);
        assert_eq!(config.to_json_text(false).unwrap(), emitted);
    }

    #[test]
    fn projected_mutated_view_limits_are_checked_before_emission_and_inventory() {
        let original = carrier(RECORDS_A);
        let document = serde_json::to_string(&json!({"input_config": original.view()})).unwrap();
        for oversized in [false, true] {
            let mut config = original.clone();
            config.view_mut()["ordinary"] = if oversized {
                json!("x".repeat(LIMITS.max_bytes + 1))
            } else {
                (0..LIMITS.max_depth).fold(Value::Null, |child, _| json!([child]))
            };
            assert_eq!(config.to_json_text(false), Err(RawJsonError::Limit));
            assert_eq!(
                config.overlay_in_json_text(&document, &["input_config".to_owned()], 32 * 1024),
                Err(RawJsonError::Limit)
            );
            assert_eq!(
                config.redact_secret_values(&SecretValues::new(["unrelated-inventory".to_owned()])),
                Err(RawJsonError::Limit)
            );
            assert!(config.records.is_empty());
            assert_eq!(config.view(), &json!(ENV_REDACTED_VALUE));
        }
    }

    #[test]
    fn projected_records_require_explicit_present_source_and_selection_mapping() {
        let raw = || RawValue::from_string(RECORDS_A.to_owned()).unwrap();
        let backing = || RecordsBacking::new(7, 1, RecordsCoverage::WholeMember, raw());
        let view = json!({"datasets": [{"name":"omitted"}, {"records": serde_json::from_str::<Value>(RECORDS_A).unwrap()}]});
        let config = ProjectedConfigView::new(view.clone(), vec![backing()], LIMITS).unwrap();
        assert!(config.to_json_text(false).unwrap().contains(RECORDS_A));
        assert!(ProjectedConfigView::new(json!({"endpoint":{}}), vec![backing()], LIMITS).is_err());
        assert!(
            ProjectedConfigView::new(view.clone(), vec![backing(), backing()], LIMITS).is_err()
        );
        assert!(
            ProjectedConfigView::new(
                view,
                vec![
                    backing(),
                    RecordsBacking::new(8, 1, RecordsCoverage::WholeMember, raw())
                ],
                LIMITS
            )
            .is_err()
        );
        let omitted = ProjectedConfigView::new(json!({"endpoint":{}}), Vec::new(), LIMITS).unwrap();
        assert_eq!(omitted.to_json_text(false).unwrap(), r#"{"endpoint":{}}"#);
    }

    #[test]
    fn projected_subtree_backing_does_not_resurrect_unselected_children() {
        let selected = r#"[ { "id":18446744073709551617 } ]"#;
        let config = ProjectedConfigView::new(
            json!({"datasets":[{"records":serde_json::from_str::<Value>(selected).unwrap()}]}),
            vec![RecordsBacking::new(
                3,
                0,
                RecordsCoverage::ProjectedSubtree,
                RawValue::from_string(selected.to_owned()).unwrap(),
            )],
            LIMITS,
        )
        .unwrap();
        assert_eq!(
            config.to_json_text(false).unwrap(),
            format!(r#"{{"datasets":[{{"records":{selected}}}]}}"#)
        );
        // Producer-side authored partial-selector construction remains a separate
        // integration obligation; the carrier never invents omitted source bytes.
    }

    #[test]
    fn projected_raw_inventory_redacts_escaped_values_keys_and_shadowed_duplicates() {
        let raw = r#"[ { "shadow":"\u0068idden-canary", "shadow":"safe", "\u0068idden-canary":"x hidden-canary y", "number":18446744073709551617, "n":1e2, "keep":"a\u0062\/c" } ]"#;
        let mut config = carrier(raw);
        config
            .redact_secret_values(&SecretValues::new(["hidden-canary".to_owned()]))
            .unwrap();
        let text = config.to_json_text(false).unwrap();
        let expected = raw
            .replace(r"\u0068idden-canary", ENV_REDACTED_VALUE)
            .replace("hidden-canary", ENV_REDACTED_VALUE);
        assert!(text.contains(&expected));
        assert!(!text.contains("hidden-canary"));
        assert!(!text.contains(r"\u0068idden-canary"));
        assert_eq!(
            serde_json::from_str::<Value>(&text).unwrap(),
            *config.view()
        );
    }

    #[test]
    fn projected_raw_key_collisions_match_existing_policy_without_losing_duplicates() {
        let raw = format!(
            r#"{{"{ENV_REDACTED_VALUE}":0,"{ENV_REDACTED_VALUE}#1":1,"secret-a":2,"secret-b":3,"secret-a":4,"\u0073ecret-b":5}}"#
        );
        let mut config = carrier(&raw);
        let secrets = SecretValues::new(["secret-a".to_owned(), "secret-b".to_owned()]);
        config.redact_secret_values(&secrets).unwrap();
        let text = config.to_json_text(false).unwrap();
        let expected = raw
            .replace("secret-a", &format!("{ENV_REDACTED_VALUE}#2"))
            .replace("secret-b", &format!("{ENV_REDACTED_VALUE}#3"))
            .replace(r"\u0073ecret-b", &format!("{ENV_REDACTED_VALUE}#3"));
        assert!(text.contains(&expected));
        assert_eq!(text.matches(&format!("{ENV_REDACTED_VALUE}#2")).count(), 2);
        assert_eq!(text.matches(&format!("{ENV_REDACTED_VALUE}#3")).count(), 2);
        let mut oracle = serde_json::from_str::<Value>(&raw).unwrap();
        secrets.redact_json(&mut oracle);
        assert_eq!(config.view()["datasets"][0]["records"], oracle);
    }

    #[test]
    fn projected_inventory_tracks_redacted_structural_paths_without_key_exemptions() {
        let mut config = carrier(RECORDS_B);
        config.view_mut()[ENV_REDACTED_VALUE] = json!("reserved");
        config
            .redact_secret_values(&SecretValues::new([
                "datasets".to_owned(),
                "records".to_owned(),
            ]))
            .unwrap();
        let text = config.to_json_text(false).unwrap();
        assert!(text.contains(RECORDS_B));
        assert!(!text.contains("datasets"));
        assert!(!text.contains("records"));
        assert_eq!(
            serde_json::from_str::<Value>(&text).unwrap(),
            *config.view()
        );
    }

    #[test]
    fn projected_inventory_is_cumulative_and_unrelated_passes_are_byte_identical() {
        let raw =
            r#"[ {"a":"first-canary", "b":"second-canary", "id":18446744073709551617, "n":1e2} ]"#;
        let mut config = carrier(raw);
        let unrelated = SecretValues::new(["unrelated-canary".to_owned()]);
        let before = config.to_json_text(false).unwrap();
        config.redact_secret_values(&unrelated).unwrap();
        assert_eq!(before, config.to_json_text(false).unwrap());
        for secret in ["first-canary", "second-canary"] {
            config
                .redact_secret_values(&SecretValues::new([secret.to_owned()]))
                .unwrap();
        }
        let expected = raw
            .replace("first-canary", ENV_REDACTED_VALUE)
            .replace("second-canary", ENV_REDACTED_VALUE);
        let text = config.to_json_text(false).unwrap();
        assert!(text.contains(&expected));
        config
            .redact_secret_values(&SecretValues::new([
                "first-canary".to_owned(),
                "second-canary".to_owned(),
            ]))
            .unwrap();
        assert_eq!(text, config.to_json_text(false).unwrap());
    }

    #[test]
    fn projected_inventory_handles_bare_strings_arrays_and_nonheuristic_names() {
        for raw in [
            r#""private-canary""#,
            r#"["private-canary", ["private-canary"]]"#,
        ] {
            let mut config = carrier(raw);
            config
                .redact_secret_values(&SecretValues::new(["private-canary".to_owned()]))
                .unwrap();
            assert!(
                !config
                    .to_json_text(false)
                    .unwrap()
                    .contains("private-canary")
            );
        }
        let raw = r#"{"api_key":"not-in-inventory", "token_count":17}"#;
        let mut config = carrier(raw);
        config
            .redact_secret_values(&SecretValues::new(["unrelated".to_owned()]))
            .unwrap();
        assert!(config.to_json_text(false).unwrap().contains(raw));
    }

    #[test]
    fn projected_records_reject_nonfinite_depth_and_total_raw_budget() {
        for raw in ["1e400", r#"{"a":1e400,"a":1}"#, "[[[[0]]]]"] {
            let backing = RecordsBacking::new(
                0,
                0,
                RecordsCoverage::WholeMember,
                RawValue::from_string(raw.to_owned()).unwrap(),
            );
            assert!(
                ProjectedConfigView::new(
                    json!({"datasets":[{"records":null}]}),
                    vec![backing],
                    RawJsonLimits {
                        max_bytes: 256,
                        max_depth: 3
                    }
                )
                .is_err()
            );
        }
        let raw = RawValue::from_string(format!("\"{}\"", "a".repeat(128))).unwrap();
        let records = vec![
            RecordsBacking::new(0, 0, RecordsCoverage::WholeMember, raw.clone()),
            RecordsBacking::new(1, 1, RecordsCoverage::WholeMember, raw),
        ];
        assert!(
            ProjectedConfigView::new(
                json!({"datasets":[{"records":null},{"records":null}]}),
                records,
                RawJsonLimits {
                    max_bytes: 200,
                    max_depth: 8
                }
            )
            .is_err()
        );
    }

    #[test]
    fn projected_inventory_failure_poisons_the_carrier_without_echoing_source() {
        let raw = r#"["x","x","x","x","x","x"]"#;
        let mut config = carrier(raw);
        config.limits.max_bytes = 64;
        assert_eq!(
            config.redact_secret_values(&SecretValues::new(["x".to_owned()])),
            Err(RawJsonError::Limit)
        );
        assert_eq!(
            config.to_json_text(false).unwrap(),
            serde_json::to_string(ENV_REDACTED_VALUE).unwrap()
        );
        assert!(config.records.is_empty());
        let debug = format!(
            "{:?} {:?}",
            carrier(r#""private-canary""#),
            RecordsBacking::new(
                0,
                0,
                RecordsCoverage::WholeMember,
                RawValue::from_string(r#""private-canary""#.to_owned()).unwrap()
            )
        );
        assert!(!debug.contains("private-canary"));
        assert!(!RawJsonError::InvalidData.to_string().contains(raw));
    }

    #[test]
    fn projected_local_serde_emission_preserves_raw_and_rejects_mutated_records() {
        let mut config = carrier(RECORDS_B);
        let text = serde_json::to_string(&config).unwrap();
        assert!(text.contains(RECORDS_B));
        assert_eq!(text, config.to_json_text(false).unwrap());
        let option_text = serde_json::to_string(&Some(config.clone())).unwrap();
        assert_eq!(option_text, text);
        config.view_mut()["datasets"][0]["records"] = Value::Null;
        assert!(serde_json::to_string(&config).is_err());
    }

    #[test]
    fn projected_no_backing_emission_preserves_existing_serde_formatting() {
        let view = json!({"a": [1,2], "keep": "é"});
        let config = ProjectedConfigView::new(view.clone(), Vec::new(), LIMITS).unwrap();
        assert_eq!(
            config.to_json_text(false).unwrap(),
            serde_json::to_string(&view).unwrap()
        );
        assert_eq!(
            config.to_json_text(true).unwrap(),
            serde_json::to_string_pretty(&view).unwrap()
        );
        let document = " { \"input_config\" : {} } \n";
        assert_eq!(
            config.overlay_in_json_text(document, &[], 1024).unwrap(),
            document
        );
        assert_eq!(
            config.overlay_in_json_text(document, &[], 1),
            Err(RawJsonError::Limit)
        );
    }
}

/// Developer-gated visibility for internal and experimental metrics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MetricVisibility {
    /// Developer mode must be enabled for either opt-in to take effect.
    pub dev_mode: bool,
    /// Include internal metrics when developer mode is enabled.
    pub show_internal_metrics: bool,
    /// Include experimental metrics when developer mode is enabled.
    pub show_experimental_metrics: bool,
}

impl MetricVisibility {
    /// Whether a metric with the internal flag may appear in an artifact.
    pub fn allows_internal(self) -> bool {
        self.dev_mode && self.show_internal_metrics
    }

    /// Whether a metric with the experimental flag may appear in an artifact.
    pub fn allows_experimental(self) -> bool {
        self.dev_mode && self.show_experimental_metrics
    }
}

/// AIPerf v1 summary-export policy.
#[derive(Debug, Clone, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GenaiPerfExportConfig {
    /// Emit the v1 summary artifacts at all (either format selected).
    pub enabled: bool,
    /// Emit the JSON summary (`profile_export_aiperf.json`, or `<stem>.json`
    /// under an authored stem).
    pub json: bool,
    /// Emit the CSV summary (`profile_export_aiperf.csv`, or `<stem>.csv`
    /// under an authored stem).
    pub csv: bool,
    /// Filename stem. `None` writes the built-in `profile_export_aiperf.*`;
    /// `Some(stem)` writes `<stem>.*` — an authored stem renames even when it
    /// equals the built-in default, matching the oracle
    /// `ArtifactsConfig._base()`.
    pub stem: Option<String>,
    /// Frontend-owned top-level JSON envelope values.
    pub envelope: GenaiPerfEnvelope,
}

impl Default for GenaiPerfExportConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            json: true,
            csv: true,
            stem: None,
            envelope: GenaiPerfEnvelope::default(),
        }
    }
}

/// Caller-supplied top-level fields that the report cannot reconstruct.
#[derive(Debug, Clone, Default, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GenaiPerfEnvelope {
    /// Runtime-derived artifact contract; never a second cfg.export selector.
    #[serde(skip)]
    pub profile_contract: crate::model::report::profile_contract::ProfileArtifactContract,
    /// Runtime-owned identity/scope/policy; projected only at final rendering.
    #[serde(skip)]
    pub profile_summary_context: Option<ProfileSummaryProjectionContext>,
    /// AIPerf package version.
    pub aiperf_version: Option<String>,
    /// Unique benchmark-run identifier.
    pub benchmark_id: Option<Value>,
    /// The authored `BenchmarkConfig` dump.
    #[serde(skip)]
    pub input_config: Option<ProjectedConfigView>,
    /// The per-run reproducibility block.
    pub run_info: Option<Value>,
    /// Runtime validation failures, emitted on every single-run export.
    pub runtime_submission_invalid_reasons: Vec<String>,
    /// Ordered public dataset, duration coverage and scenario verdict metadata.
    pub metadata: serde_json::Map<String, Value>,
    /// Static scenario verdict; runtime checks fold into it at export.
    pub submission: Option<crate::model::report::aggregate_output::ScenarioSubmission>,
}

/// Runtime-owned inputs needed to express the selected authoring contract.
///
/// These facts come from the resolved typed run and effective artifact policy,
/// never an authored display name or the presence of an authoring path. The
/// final public authoring value is read separately at rendering time.
#[derive(Debug, Clone, Default)]
pub struct ProfileSummaryProjectionContext {
    /// Actual public catalog identities keyed by their authored dataset index.
    pub public_datasets: BTreeMap<usize, String>,
    /// Every authored phase exactly once, with its resolved role and the
    /// source-supported per-policy relocation mask (which may be empty).
    /// Synthetic execution phases never receive authored indices here.
    pub phase_targets: Vec<ProfileSummaryPhaseTarget>,
    /// Whether the final artifact policy enables JSONL request records.
    pub records_jsonl_enabled: bool,
    /// Whether the final artifact policy enables raw request/response capture.
    pub raw_enabled: bool,
}

/// One source-owned authored phase and the root policies applicable to it.
#[derive(Debug, Clone)]
pub struct ProfileSummaryPhaseTarget {
    /// Index in the authored public phase array, not the execution sequence.
    pub index: usize,
    /// Resolved semantic role of the authored phase.
    pub role: ProfileSummaryPhaseRole,
    /// Runtime-resolved session bound for the typed selected projection.
    /// `None` means the phase has no session stop or has not been normalized.
    pub resolved_sessions: Option<u64>,
    /// Root policy values whose placement at this phase is source-supported.
    pub policies: std::collections::BTreeSet<ProfileSummaryPolicy>,
}

/// Semantic phase role supplied by the runtime's owning typed resolver.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProfileSummaryPhaseRole {
    /// Authored warmup phase; never an inferred synthetic execution index.
    Warmup,
    /// Authored profiling phase.
    Profiling,
}

impl ProfileSummaryPhaseRole {
    /// Canonical public role spelling.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Warmup => "warmup",
            Self::Profiling => "profiling",
        }
    }
}

/// Native root policy with a source-supported phase-level external home.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ProfileSummaryPolicy {
    /// Aggregate replay idle cap, in seconds; not the per-trace idle cap.
    SystemIdleGapCapSeconds,
    /// Lower trajectory-start bound.
    TrajectoryStartMinRatio,
    /// Upper trajectory-start bound.
    TrajectoryStartMaxRatio,
}

impl ProfileSummaryPolicy {
    /// Shared source/target field spelling; no unit conversion is performed.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SystemIdleGapCapSeconds => "system_idle_gap_cap_seconds",
            Self::TrajectoryStartMinRatio => "trajectory_start_min_ratio",
            Self::TrajectoryStartMaxRatio => "trajectory_start_max_ratio",
        }
    }
}

/// Accuracy CSV export policy.
#[derive(Debug, Clone, Default, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AccuracyCsvExportConfig {
    /// Emit `accuracy_results.csv`.
    pub enabled: bool,
}

/// Accuracy per-record JSONL export policy, independent of ordinary record level.
#[derive(Debug, Clone, Default, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AccuracyJsonlExportConfig {
    /// Emit native per-record accuracy output when the mode is selected.
    pub enabled: bool,
    /// Explicit export prefix, using `<stem>_accuracy.jsonl` when present.
    pub stem: Option<String>,
}

/// The console title base: the oracle's title when no endpoint metadata
/// applies, extended to `NVIDIA AIPerf | <metrics title>` for an endpoint.
pub const DEFAULT_CONSOLE_TITLE: &str = "NVIDIA AIPerf";

/// Console-artifact export policy.
#[derive(Debug, Clone, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ConsoleTxtExportConfig {
    /// Emit `profile_export_console.txt` (`<stem>_console.txt` under an
    /// authored stem).
    pub enabled: bool,
    /// Authored filename stem; `Some(stem)` writes `<stem>_console.txt`,
    /// `None` keeps the built-in `profile_export_console.txt`.
    #[serde(default)]
    pub stem: Option<String>,
    /// Fixed render width; defaults to 140.
    pub width: u16,
    /// Base metrics title.
    pub title: String,
    /// Console metadata keyed by metric tag.
    #[serde(default)]
    pub metrics: BTreeMap<String, ConsoleMetricMeta>,
    /// Configured model names used to select model-labeled server metrics.
    #[serde(default)]
    pub model_names: Vec<String>,
    /// Render the dedicated HTTP trace-timing table (oracle
    /// `HttpTraceConsoleExporter`, gated on the resolved trace fold).
    #[serde(default)]
    pub trace_timing: bool,
    /// Render the GPU vendor disclaimer and per-GPU telemetry tables (oracle
    /// `ConsoleGpuVendorDisclaimerExporter` + `GPUTelemetryConsoleExporter`,
    /// gated on resolved `gpu_telemetry.enabled`).
    #[serde(default)]
    pub gpu_telemetry: bool,
    /// Percent threshold for the usage-discrepancy warning. Must mirror
    /// `crate::model::metrics::MetricsConfig::default().usage_diff_threshold_pct`;
    /// this crate depends on no workspace crate, so the value cannot be shared.
    #[serde(default = "default_usage_diff_threshold_pct")]
    pub usage_diff_threshold_pct: f64,
    /// Percent threshold for the OSL-mismatch warning. Must mirror
    /// `crate::model::metrics::MetricsConfig::default().osl_mismatch_threshold_pct`.
    #[serde(default = "default_osl_mismatch_threshold_pct")]
    pub osl_mismatch_threshold_pct: f64,
    /// Absolute token cap for the OSL-mismatch warning. Must mirror
    /// `crate::model::metrics::MetricsConfig::default().osl_mismatch_max_tokens`.
    #[serde(default = "default_osl_mismatch_max_tokens")]
    pub osl_mismatch_max_tokens: f64,
    /// Replace the OSL-mismatch panel's `ignore_eos` recommendation with the
    /// truncation-aware anti-recommendation. Runtime-derived from the dataset.
    #[serde(default)]
    pub end_conversation_on_truncation: bool,
    /// `ignore_eos` is already set on the endpoint extras. Runtime-derived.
    /// The OSL panel drops the `ignore_eos:true` tip only when this is set and
    /// every mismatch reached the requested length.
    #[serde(default)]
    pub ignore_eos: bool,
}

fn default_usage_diff_threshold_pct() -> f64 {
    10.0
}

fn default_osl_mismatch_threshold_pct() -> f64 {
    5.0
}

fn default_osl_mismatch_max_tokens() -> f64 {
    50.0
}

impl Default for ConsoleTxtExportConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            stem: None,
            width: 140,
            title: DEFAULT_CONSOLE_TITLE.to_string(),
            metrics: BTreeMap::new(),
            model_names: Vec::new(),
            trace_timing: false,
            gpu_telemetry: false,
            usage_diff_threshold_pct: default_usage_diff_threshold_pct(),
            osl_mismatch_threshold_pct: default_osl_mismatch_threshold_pct(),
            osl_mismatch_max_tokens: default_osl_mismatch_max_tokens(),
            end_conversation_on_truncation: false,
            ignore_eos: false,
        }
    }
}

/// Per-tag display and filtering metadata for the console exporter.
#[derive(Debug, Clone, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConsoleMetricMeta {
    /// Display header.
    pub header: String,
    /// Console group, such as `usage` or `default`.
    pub group: String,
    /// Display order; absent values sort last.
    #[serde(default)]
    pub display_order: Option<u32>,
    /// Whether the metric is internal.
    #[serde(default)]
    pub internal: bool,
    /// Whether the metric is experimental.
    #[serde(default)]
    pub experimental: bool,
    /// Whether the metric is error-only.
    #[serde(default)]
    pub error_only: bool,
    /// Whether this metric is a cache hint.
    #[serde(default)]
    pub cache_hint: bool,
    /// Whether this metric is HTTP-trace output.
    #[serde(default)]
    pub http_trace: bool,
}

/// Timeslice export policy.
#[derive(Debug, Clone, Default, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TimesliceExportConfig {
    /// Emit `profile_export_aiperf_timeslices.json`.
    pub json: bool,
    /// Emit `profile_export_aiperf_timeslices.csv`.
    pub csv: bool,
    /// Filename stem (before the `_timeslices` suffix).
    pub stem: Option<String>,
    /// Input configuration inserted after `timeslices`.
    #[serde(skip)]
    pub input_config: ProjectedConfigView,
}

/// Server-metrics summary export policy.
#[derive(Debug, Clone, Default, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ServerMetricsExportConfig {
    /// Emit `server_metrics_export.json` (`<stem>_server_metrics.json` under a
    /// custom stem).
    pub json: bool,
    /// Emit `server_metrics_export.csv` (`<stem>_server_metrics.csv` under a
    /// custom stem).
    pub csv: bool,
    /// Custom filename stem; absent → the built-in `server_metrics_export.*`
    /// names.
    #[serde(default)]
    pub stem: Option<String>,
    /// AIPerf package version supplied by the caller.
    #[serde(default)]
    pub aiperf_version: Option<String>,
    /// Benchmark run identity.
    #[serde(default)]
    pub benchmark_id: Option<String>,
    /// The head profiling phase's concurrency, pre-rendered the way the
    /// reference exporter spells it (`str(getattr(phase, "concurrency", None))`,
    /// so a phase with no cap is the literal `"None"`). `None` here means the
    /// run had no phase at all, which is a different fact from a phase without
    /// a cap.
    #[serde(skip)]
    pub concurrency: Option<String>,
    /// The head profiling phase's configured request rate, pre-rendered with
    /// Python's `str(float)` spelling. Present only for a rate-paced phase
    /// (`poisson`/`gamma`/`constant`/`user_centric`); a concurrency- or
    /// fixed-schedule-paced phase has no rate, and the key is then absent
    /// rather than zero.
    #[serde(skip)]
    pub request_rate: Option<String>,
    /// User configuration emitted verbatim as the JSON `input_config` object.
    #[serde(skip)]
    pub input_config: ProjectedConfigView,
    /// The run's configured model names, in authored order — injected by the
    /// producer from `run.cfg.models.items`, never authored here.
    ///
    /// This is deliberately separate from `console_txt.model_names`. That one
    /// is a *display filter* for model-labeled server metrics and is
    /// independently configurable, so it can name a different model than the
    /// one the run measured. Provenance must come from the run, not from a
    /// rendering preference.
    #[serde(skip)]
    pub model_names: Vec<String>,
}

/// Name a stem-aware export artifact: `<stem><suffix>` when a custom stem is
/// set, else the built-in `default_name`.
#[must_use]
pub fn stemmed_export_name(stem: Option<&str>, default_name: &str, suffix: &str) -> String {
    match stem {
        Some(stem) => format!("{stem}{suffix}"),
        None => default_name.to_owned(),
    }
}

/// The authoritative native report's file name while no export stem is
/// authored.
pub const DEFAULT_REPORT_NAME: &str = "aiperf-v2.json";

/// The native report's stem-relative suffix: an authored stem names the report
/// `<stem>_aiperf-v2.json`, the export family's `_`-joined word-suffix shape
/// rather than the summary's replacing `<stem>.json`.
pub const REPORT_NAME_SUFFIX: &str = "_aiperf-v2.json";

/// Name the authoritative native report artifact: `<stem>_aiperf-v2.json`
/// under an authored export stem, else [`DEFAULT_REPORT_NAME`]. The report is
/// the run's committed authority, so its name is derived from the same stem as
/// the export family.
#[must_use]
pub fn report_name(stem: Option<&str>) -> String {
    stemmed_export_name(stem, DEFAULT_REPORT_NAME, REPORT_NAME_SUFFIX)
}

/// Join a stemmed export `name` onto the run's artifact directory, rejecting
/// anything but a bare filename so a hostile stem cannot escape it.
///
/// The component check alone is platform dependent: `Path::components`
/// classifies `C:foo` as a Windows prefix only when compiled for Windows, and
/// treats `\` as a separator only on Windows, so on Unix the same name is one
/// `Normal` component and would pass. Rust's `PathBuf::push` replaces the
/// accumulated path when the appended path carries a prefix (even without a
/// root), so on Windows `artifact_dir.join("C:foo")` resolves against drive
/// `C`'s current directory. Reject `/`, `\`, `:`, and control characters from
/// the name on every platform, then require exactly one `Normal` component.
pub fn export_artifact_path(artifact_dir: &Path, name: &str) -> anyhow::Result<PathBuf> {
    anyhow::ensure!(
        !name.contains(['/', '\\', ':']) && !name.chars().any(char::is_control),
        "refusing to write export artifact with unsafe name {name:?}"
    );
    let mut components = Path::new(name).components();
    anyhow::ensure!(
        matches!(components.next(), Some(Component::Normal(_))) && components.next().is_none(),
        "refusing to write export artifact with unsafe name {name:?}"
    );
    Ok(artifact_dir.join(name))
}

/// OpenTelemetry OTLP/HTTP export policy.
#[derive(Debug, Clone, Default, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OtelExportConfig {
    /// Emit OTLP metrics to the configured endpoint.
    pub enabled: bool,
    /// Normalized OTLP/HTTP metrics endpoint (`http(s)://host[:port]/v1/metrics`).
    pub endpoint: Option<String>,
    /// Optional GenAI provider-name override (`gen_ai.provider.name`); `_OTHER`
    /// when absent.
    pub provider: Option<String>,
    /// Resource attributes forwarded with every push.
    #[serde(default)]
    pub resource_attributes: BTreeMap<String, String>,
    /// Whether terminal request metric records reach the LIVE OTLP sink.
    ///
    /// Carried here only so this strict DTO accepts the authored `otel` block
    /// whole: the live stream is driven from the sidecar spec
    /// (`crate::protocol::sidecar_input`'s `OtelSpec`), which is where the
    /// runtime actually reads this switch. The post-run exporter never consults
    /// it, so the `false` this field takes when absent carries no meaning —
    /// do not read it as "live metrics are off".
    pub stream_metrics_enabled: bool,
    /// Whether phase lifecycle and progress records reach the LIVE OTLP sink.
    /// Same standing as [`Self::stream_metrics_enabled`]: accepted here, read
    /// from the sidecar spec.
    pub stream_timing_enabled: bool,
    /// Bounded native OTLP queue capacity; consumed during runtime sidecar
    /// preparation rather than by the post-run exporter.
    pub buffer_capacity: Option<usize>,
    /// Maximum completed records in one native OTLP export batch.
    pub max_batch_records: Option<usize>,
    /// Maximum interval between native OTLP exports in seconds.
    pub flush_interval_seconds: Option<f64>,
}

/// MLflow run tracker export policy.
#[derive(Debug, Clone, Default, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MlflowExportConfig {
    /// Upload metrics to an MLflow tracking server.
    pub enabled: bool,
    /// MLflow tracking URI (`file://…` or `http(s)://…`).
    pub tracking_uri: Option<String>,
    /// Experiment name; defaults to `"aiperf"`.
    pub experiment: Option<String>,
    /// Optional run name.
    pub run_name: Option<String>,
    /// Optional parent run id.
    pub parent_run_id: Option<String>,
    /// User tags to attach to the run.
    #[serde(default)]
    pub tags: BTreeMap<String, String>,
    /// Artifact globs to upload, relative to the artifact dir. When empty, the
    /// built-in artifact globs are used.
    #[serde(default)]
    pub artifact_globs: Vec<String>,
    /// Benchmark identity used for the `benchmark_id` tag and default run name.
    pub benchmark_id: Option<String>,
    /// AIPerf package version for the `aiperf.version` tag; takes precedence over
    /// the report version.
    pub aiperf_version: Option<String>,
    /// Pre-built, redacted parameter payload forwarded verbatim.
    #[serde(default)]
    pub params: BTreeMap<String, String>,
    /// Total expected requests when unavailable from the report.
    pub total_expected_requests: Option<f64>,
    /// Overall REST timeout override in seconds.
    pub export_timeout_seconds: Option<u64>,
}

/// Weights & Biases export policy.
#[derive(Debug, Clone, Default, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct WandbExportConfig {
    /// W&B project (enables the sink when present).
    pub project: Option<String>,
    /// Optional entity/team.
    pub entity: Option<String>,
    /// Optional run name; defaults to `aiperf-<benchmark_id[:8]>`.
    pub run_name: Option<String>,
    /// User tags (the `aiperf-<version>`/`benchmark-<id8>` tags are derived).
    #[serde(default)]
    pub tags: Vec<String>,
    /// Benchmark id used for the default run name and `benchmark-<id8>` tag.
    pub benchmark_id: Option<String>,
    /// AIPerf package version for the `aiperf-<version>` tag; takes precedence
    /// over the report version.
    pub aiperf_version: Option<String>,
    /// Full redacted config object serialized as a JSON object string.
    pub config_json: Option<String>,
    /// Redacted CLI command recorded under the config key `aiperf.cli_command`.
    pub cli_command: Option<String>,
    /// Explicit opt-in to online W&B upload; offline export is the default.
    pub online: bool,
    /// Optional AIPerf datastore receiver URL. The offline file remains canonical.
    pub sync_url: Option<String>,
}

/// Server-metrics Parquet export policy.
///
/// Defined here so the wire `cfg.export.parquet` block always decodes. Parquet
/// is an unconditional dependency, so every build consumes this policy.
#[derive(Debug, Clone, Default, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ParquetExportConfig {
    /// Emit `server_metrics_export.parquet` (`<stem>_server_metrics.parquet`
    /// under a custom stem).
    pub enabled: bool,
    /// Custom filename stem; absent → the built-in
    /// `server_metrics_export.parquet` name.
    #[serde(default)]
    pub stem: Option<String>,
    /// Preserve the private worker-owned wire for controller concatenation.
    /// Runtime-only state: distributed workers set this, while controller and
    /// local exports retain the normal consume-and-remove behavior.
    #[serde(skip)]
    pub preserve_wire: bool,
}

/// Typed export policy decoded from the wire `cfg.export` block.
///
/// Each sub-config is independently gated; an absent block decodes to
/// all-disabled defaults so the base path emits only the native-v2 report.
#[derive(Debug, Clone, Default, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ExportConfig {
    /// Resolved developer metric-visibility policy shared by local sinks.
    pub visibility: MetricVisibility,
    /// aiperf v1 summary sink.
    pub genai_perf: GenaiPerfExportConfig,
    /// OpenTelemetry OTLP/HTTP metrics emitter.
    pub otel: OtelExportConfig,
    /// MLflow run tracker.
    pub mlflow: MlflowExportConfig,
    /// Server-metrics summary sink.
    pub server_metrics: ServerMetricsExportConfig,
    /// Timeslice sink.
    pub timeslice: TimesliceExportConfig,
    /// Accuracy sink.
    pub accuracy_csv: AccuracyCsvExportConfig,
    /// Native per-record accuracy JSONL sink.
    pub accuracy_jsonl: AccuracyJsonlExportConfig,
    /// Fixed-width console artifact + warning/insight sink.
    pub console_txt: ConsoleTxtExportConfig,
    /// Weights & Biases sink.
    pub wandb: WandbExportConfig,
    /// Server-metrics Parquet sink.
    pub parquet: ParquetExportConfig,
}

impl ExportConfig {
    /// Redact exact known secret values across every config copy this export
    /// carries.
    ///
    /// Name-based redaction (`crate::config::redact::redact_input_config`)
    /// cannot see a benign-named header or variable whose VALUE came from an
    /// environment indirection; this inventory pass redacts every matching key
    /// and value (existing `SecretValues::redact_json`: exact and JSON-escaped
    /// spellings, deterministic collision-free key markers) so no exported copy
    /// can leak it. Only the exported copies change — the dispatch run keeps
    /// its credentials.
    pub fn redact_secret_values(&mut self, secrets: &crate::model::exchange::redact::SecretValues) {
        if secrets.is_empty() {
            return;
        }
        if let Some(input_config) = self.genai_perf.envelope.input_config.as_mut() {
            let _ = input_config.redact_secret_values(secrets);
        }
        if let Some(run_info) = self.genai_perf.envelope.run_info.as_mut() {
            secrets.redact_json(run_info);
        }
        for value in self.genai_perf.envelope.metadata.values_mut() {
            secrets.redact_json(value);
        }
        // Each failing carrier poisons itself. Continue every sibling privacy
        // pass rather than returning early with another unredacted config copy.
        let _ = self.timeslice.input_config.redact_secret_values(secrets);
        let _ = self
            .server_metrics
            .input_config
            .redact_secret_values(secrets);
        // The independent W&B string remains its own raw authority. Inspect
        // every key/string occurrence without normalizing untouched records or
        // blindly overwriting this copy from an unrelated sibling carrier.
        if let Some(config_json) = self.wandb.config_json.as_mut() {
            *config_json = crate::model::exchange::redact::redact_raw_json_text(
                config_json,
                secrets,
                RawJsonLimits {
                    // Producer emission admits the view plus its raw backing.
                    max_bytes: 2 * PROJECTED_CONFIG_LIMITS.max_bytes,
                    ..PROJECTED_CONFIG_LIMITS
                },
            )
            .unwrap_or_else(|_| crate::model::exchange::redact::ENV_REDACTED_VALUE.to_owned());
        }
        for value in self.mlflow.params.values_mut() {
            *value = secrets.redact_text(value);
        }
    }
}

/// Return authored phase indices whose original public stop was `sessions: "all"`.
///
/// Request-only replay deliberately clears the executed phase's session stop
/// after bounding its bundle. The final public input retains that authored stop
/// even though the runtime phase does not carry it, so export and distributed
/// admission can resolve the count from the shaped replay bundle.
pub fn authored_full_pass_phase_indices(
    export: &ExportConfig,
) -> std::collections::BTreeSet<usize> {
    export
        .genai_perf
        .envelope
        .input_config
        .as_ref()
        .and_then(|input| input.view().get("phases"))
        .and_then(Value::as_array)
        .map(|phases| {
            phases
                .iter()
                .enumerate()
                .filter_map(|(index, phase)| {
                    (phase.get("sessions").and_then(Value::as_str) == Some("all")).then_some(index)
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Collect numeric session bounds after runtime normalization.
///
/// `authored_phase_indices` maps each executed phase to its authored phase
/// index; synthesized phases map to `None` and are skipped. An empty slice
/// means executed and authored indices coincide.
pub fn resolved_sessions_from_phases(
    phases: &[crate::protocol::protocol_dto::PhaseSpec],
    authored_phase_indices: &[Option<usize>],
) -> BTreeMap<usize, u64> {
    phases
        .iter()
        .enumerate()
        .filter_map(|(execution_index, phase)| {
            let authored_index = if authored_phase_indices.is_empty() {
                Some(execution_index)
            } else {
                authored_phase_indices
                    .get(execution_index)
                    .copied()
                    .flatten()
            }?;
            phase
                .common()
                .sessions
                .and_then(crate::config::model::phase::PhaseSessions::count)
                .map(|count| (authored_index, count))
        })
        .collect()
}

/// Apply executed session bounds to the actual export copy used by a renderer.
pub fn apply_resolved_sessions(export: &mut ExportConfig, resolved: &BTreeMap<usize, u64>) {
    let Some(context) = export.genai_perf.envelope.profile_summary_context.as_mut() else {
        return;
    };
    for target in &mut context.phase_targets {
        if let Some(count) = resolved.get(&target.index) {
            target.resolved_sessions = Some(*count);
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn decoded_config(value: Value) -> ProjectedConfigView {
        ProjectedConfigView::new(value, Vec::new(), PROJECTED_CONFIG_LIMITS).unwrap()
    }

    /// A Windows drive/volume prefix must be refused on every platform, not
    /// only where `Path::components` classifies `C:foo` as a prefix.
    #[test]
    fn export_artifact_path_refuses_drive_prefixes_and_unsafe_names() {
        let dir = Path::new("/tmp/artifacts");
        for name in [
            "C:foo.json",
            "C:",
            "c:bench_aiperf-v2.json",
            "foo:bar.json",
            "../escape.json",
            "a/b.json",
            "a\\b.json",
            "a\0b.json",
            "a\nb.json",
            "",
        ] {
            assert!(
                export_artifact_path(dir, name).is_err(),
                "{name:?} must be refused"
            );
        }
        assert_eq!(
            export_artifact_path(dir, "foo_aiperf-v2.json").unwrap(),
            dir.join("foo_aiperf-v2.json")
        );
        assert_eq!(
            export_artifact_path(dir, "my bench.json").unwrap(),
            dir.join("my bench.json")
        );
    }

    /// The report is named from the same stem as the export family, in the
    /// family's `_`-suffixed group: an authored stem never produces a bare
    /// `<stem>.json` report, which would collide with the summary export.
    #[test]
    fn report_name_is_stem_relative_and_never_collides_with_the_summary() {
        assert_eq!(report_name(None), "aiperf-v2.json");
        assert_eq!(report_name(Some("foo")), "foo_aiperf-v2.json");
        assert_eq!(report_name(Some("my bench")), "my bench_aiperf-v2.json");
        assert_ne!(report_name(Some("foo")), "foo.json");
    }

    /// A benign-named header whose value came from the environment is invisible
    /// to name-based redaction, so the inventory pass must redact it in every
    /// exported config copy — envelope, run_info, metadata, timeslice,
    /// server-metrics, and the serialized W&B config — without touching benign
    /// values.
    #[test]
    fn redact_secret_values_covers_every_exported_config_copy() {
        let secret = "env-sourced-tenant-canary-4c1d";
        let input_config = json!({
            "endpoint": {"headers": {"X-Tenant": secret, "X-Tracking": "trace-safe"}},
        });
        let mut export = ExportConfig::default();
        export.genai_perf.envelope.input_config = Some(decoded_config(input_config.clone()));
        export.genai_perf.envelope.run_info = Some(json!({"variables": {"tenant": secret}}));
        export
            .genai_perf
            .envelope
            .metadata
            .insert("dataset".into(), json!({"path": secret}));
        export.timeslice.input_config = decoded_config(input_config.clone());
        export.server_metrics.input_config = decoded_config(input_config.clone());
        export.wandb.config_json = Some(input_config.to_string());
        export
            .mlflow
            .params
            .insert("tenant".into(), secret.to_owned());

        let secrets = crate::model::exchange::redact::SecretValues::new([secret.to_owned()]);
        export.redact_secret_values(&secrets);

        let marker = crate::model::exchange::redact::ENV_REDACTED_VALUE;
        for copy in [
            export.genai_perf.envelope.input_config.as_ref().unwrap(),
            &export.timeslice.input_config,
            &export.server_metrics.input_config,
        ] {
            let headers = &copy.view()["endpoint"]["headers"];
            assert_eq!(headers["X-Tenant"], marker, "input_config header leaked");
            assert_eq!(headers["X-Tracking"], "trace-safe", "benign value changed");
        }
        assert_eq!(
            export.genai_perf.envelope.run_info.as_ref().unwrap()["variables"]["tenant"],
            marker,
            "run_info variable leaked"
        );
        assert_eq!(
            export.genai_perf.envelope.metadata["dataset"]["path"], marker,
            "metadata value leaked"
        );
        assert!(
            !export
                .wandb
                .config_json
                .as_deref()
                .unwrap()
                .contains(secret),
            "serialized W&B config leaked"
        );
        assert_eq!(
            export.mlflow.params["tenant"], marker,
            "mlflow param leaked"
        );
    }

    /// A secret used as a JSON key is replaced by the marker like any value.
    #[test]
    fn redact_secret_values_covers_secret_keys() {
        let secret = "env-sourced-key-canary-9e02";
        let mut export = ExportConfig::default();
        export.genai_perf.envelope.input_config = Some(decoded_config(json!({
            "endpoint": {"extra": {secret: "benign", "X-Tracking": "trace-safe"}},
        })));
        let secrets = crate::model::exchange::redact::SecretValues::new([secret.to_owned()]);
        export.redact_secret_values(&secrets);
        let extra = &export
            .genai_perf
            .envelope
            .input_config
            .as_ref()
            .unwrap()
            .view()["endpoint"]["extra"];
        assert_eq!(
            extra[crate::model::exchange::redact::ENV_REDACTED_VALUE],
            "benign",
            "secret key not redacted"
        );
        assert_eq!(extra["X-Tracking"], "trace-safe", "benign key changed");
        assert!(extra.get(secret).is_none(), "secret key still present");
    }

    /// The serialized W&B config is redacted structurally: a secret that spells
    /// a JSON literal cannot corrupt a real boolean/number, an escaped spelling
    /// redacts exactly, and malformed input fails closed without echoing.
    #[test]
    fn redact_secret_values_serialized_config_is_structural_and_fail_closed() {
        let mut export = ExportConfig::default();
        export.wandb.config_json = Some(
            json!({"enabled": true, "password": "true", "nested": {"token": "1", "port": 1}})
                .to_string(),
        );
        let secrets =
            crate::model::exchange::redact::SecretValues::new(["true".to_owned(), "1".to_owned()]);
        export.redact_secret_values(&secrets);
        let parsed: Value =
            serde_json::from_str(export.wandb.config_json.as_deref().unwrap()).unwrap();
        assert_eq!(parsed["enabled"], true, "structural literal corrupted");
        assert_eq!(parsed["nested"]["port"], 1, "structural number corrupted");
        assert_eq!(
            parsed["password"],
            crate::model::exchange::redact::ENV_REDACTED_VALUE,
            "string secret leaked"
        );
        assert_eq!(
            parsed["nested"]["token"],
            crate::model::exchange::redact::ENV_REDACTED_VALUE,
            "numeric-spelling string secret leaked"
        );

        let mut export = ExportConfig::default();
        export.wandb.config_json =
            Some(json!({"note": "prefix \"quoted-secret\" suffix"}).to_string());
        let secrets =
            crate::model::exchange::redact::SecretValues::new(["quoted-secret".to_owned()]);
        export.redact_secret_values(&secrets);
        assert!(
            !export
                .wandb
                .config_json
                .as_deref()
                .unwrap()
                .contains("quoted-secret"),
            "escaped spelling leaked"
        );

        let mut export = ExportConfig::default();
        export.wandb.config_json = Some("{not json: secret-xyz}".to_owned());
        let secrets = crate::model::exchange::redact::SecretValues::new(["secret-xyz".to_owned()]);
        export.redact_secret_values(&secrets);
        assert_eq!(
            export.wandb.config_json.as_deref().unwrap(),
            crate::model::exchange::redact::ENV_REDACTED_VALUE,
            "malformed config echoed its contents"
        );
    }

    #[test]
    fn wandb_exact_raw_config_survives_inventory_without_producer_conversion() {
        let raw = r#" { "datasets": [{"records":[ {"id":18446744073709551617,"n":1e2,"keep":"a\u0062"} ]}], "enabled":true } "#;
        let mut export = ExportConfig::default();
        export.wandb.config_json = Some(raw.to_owned());
        export.redact_secret_values(&crate::model::exchange::redact::SecretValues::new([
            "unrelated-inventory".to_owned(),
        ]));
        assert_eq!(export.wandb.config_json.as_deref(), Some(raw));
        // No sibling config exists: standalone W&B authority must not be overwritten.
        assert!(export.genai_perf.envelope.input_config.is_none());
        let raw = r#"{"records":{"note":"private-wandb-canary","note":"safe","\u0070rivate-wandb-canary":18446744073709551617}}"#;
        export.wandb.config_json = Some(raw.to_owned());
        export.redact_secret_values(&crate::model::exchange::redact::SecretValues::new([
            "private-wandb-canary".to_owned(),
        ]));
        let text = export.wandb.config_json.unwrap();
        assert!(!text.contains("private-wandb-canary"));
        assert!(!text.contains(r"\u0070rivate-wandb-canary"));
        assert!(text.contains("18446744073709551617"));
        assert_eq!(text.matches(r#""note":"#).count(), 2);
    }

    #[test]
    fn projected_config_cannot_be_supplied_through_export_policy_deserialization() {
        assert!(
            serde_json::from_value::<TimesliceExportConfig>(
                json!({"input_config":{"untrusted":true}})
            )
            .is_err()
        );
        assert!(
            serde_json::from_value::<ServerMetricsExportConfig>(
                json!({"input_config":{"untrusted":true}})
            )
            .is_err()
        );
        assert!(
            serde_json::from_value::<GenaiPerfEnvelope>(json!({"input_config":{"untrusted":true}}))
                .is_err()
        );
    }

    /// An empty inventory changes nothing.
    #[test]
    fn redact_secret_values_without_inventory_is_a_noop() {
        let mut export = ExportConfig::default();
        export.genai_perf.envelope.input_config =
            Some(decoded_config(json!({"endpoint": {"api_key": "k"}})));
        let before = serde_json::to_string(&export.genai_perf.envelope.input_config).unwrap();
        export.redact_secret_values(&crate::model::exchange::redact::SecretValues::default());
        assert_eq!(
            serde_json::to_string(&export.genai_perf.envelope.input_config).unwrap(),
            before
        );
    }
}
