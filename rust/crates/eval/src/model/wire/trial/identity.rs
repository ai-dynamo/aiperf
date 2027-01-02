// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared repetition/trial identity and validated run-relative artifact paths.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::model::wire::task::identity::is_safe_task_name;

/// One intended statistical observation: a task under one endpoint profile
/// at one repetition.
///
/// Both ids name run-directory segments, so a decoded key (a journal line)
/// must hold single safe path segments, exactly as configuration validation
/// requires of the ids it was planned from.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "RepetitionKeyWire")]
pub struct RepetitionKey {
    /// The endpoint profile (A/B arm) id.
    pub endpoint_profile_id: String,
    /// The member's execution id: its locked name, qualified with its
    /// original registry ordinal when the selection repeats a name
    /// ([`execution_task_ids`](crate::model::wire::task::identity::execution_task_ids)), or the
    /// direct singleton's content-addressed storage id
    /// ([`direct_execution_task_id`](crate::model::wire::task::identity::direct_execution_task_id)).
    /// Raw authored task identity remains separate and unchanged.
    pub task_id: String,
    /// The zero-based repetition.
    pub repetition_index: u32,
}

impl RepetitionKey {
    /// Revalidates mutable identity components with the original wire-admission rules.
    pub fn validate(&self) -> Result<(), String> {
        if !crate::model::wire::trial::identity::is_safe_path_segment(&self.endpoint_profile_id) {
            return Err("endpoint_profile_id is not a single safe profile segment".to_owned());
        }
        if !is_safe_task_name(&self.task_id) {
            return Err("task_id is not a single safe task path component".to_owned());
        }
        Ok(())
    }
}

/// The undecoded wire form of a [`RepetitionKey`].
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RepetitionKeyWire {
    endpoint_profile_id: String,
    task_id: String,
    repetition_index: u32,
}

impl TryFrom<RepetitionKeyWire> for RepetitionKey {
    type Error = String;

    fn try_from(wire: RepetitionKeyWire) -> Result<Self, Self::Error> {
        let key = Self {
            endpoint_profile_id: wire.endpoint_profile_id,
            task_id: wire.task_id,
            repetition_index: wire.repetition_index,
        };
        key.validate()?;
        Ok(key)
    }
}

/// One execution trying to obtain a repetition's observation. A verify-only
/// retry reuses its key; a full rerun takes the next `trial_index`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrialKey {
    /// The repetition this trial serves.
    pub repetition: RepetitionKey,
    /// The zero-based trial ordinal within the repetition.
    pub trial_index: u32,
}

impl TrialKey {
    /// The trial's directory relative to the run directory:
    /// `trials/<profile>/<task>/rep-<n>/trial-<m>`.
    pub fn directory(&self) -> RunRelativePath {
        RunRelativePath(format!(
            "trials/{}/{}/rep-{}/trial-{}",
            self.repetition.endpoint_profile_id,
            self.repetition.task_id,
            self.repetition.repetition_index,
            self.trial_index
        ))
    }
}

impl fmt::Display for TrialKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{}/{}/rep-{}/trial-{}",
            self.repetition.endpoint_profile_id,
            self.repetition.task_id,
            self.repetition.repetition_index,
            self.trial_index
        )
    }
}

/// A validated path relative to the run directory: `/`-separated safe
/// segments, never absolute, never `.`/`..`. Validated on deserialization
/// too, so a journal line cannot point a reader outside the run directory.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct RunRelativePath(String);

impl RunRelativePath {
    /// Validates `path`.
    pub fn new(path: impl Into<String>) -> Result<Self, InvalidRunRelativePath> {
        let path = path.into();
        if path.is_empty() || path.split('/').any(|segment| !is_safe_task_name(segment)) {
            return Err(InvalidRunRelativePath);
        }
        Ok(Self(path))
    }

    /// Appends one safe segment.
    pub fn join(&self, segment: &str) -> Result<Self, InvalidRunRelativePath> {
        Self::new(format!("{}/{segment}", self.0))
    }

    /// The path text.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for RunRelativePath {
    type Error = InvalidRunRelativePath;

    fn try_from(path: String) -> Result<Self, Self::Error> {
        Self::new(path)
    }
}

impl From<RunRelativePath> for String {
    fn from(path: RunRelativePath) -> Self {
        path.0
    }
}

/// A run-relative path that is absolute, empty or escapes the run directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("not a safe run-relative path (single task path components; '.' and '..' refused)")]
pub struct InvalidRunRelativePath;

/// The run directory places artifacts under the profile id verbatim
/// (`trials/<id>/…`, `records/<id>.jsonl`); the id must be a single safe
/// path segment — no separators, never absolute, never `.`/`..` — so an
/// authored id cannot relocate the classified layout outside the run
/// directory (`Path::join` drops the base for absolute segments, and `..`
/// climbs out).
pub fn is_safe_path_segment(id: &str) -> bool {
    !id.is_empty()
        && id != "."
        && id != ".."
        && id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decoded_trial_keys_refuse_unsafe_segments() {
        for (profile, task) in [("..", "t"), ("p", "../etc"), ("p/q", "t"), ("p", "")] {
            let wire = serde_json::json!({
                "endpoint_profile_id": profile, "task_id": task, "repetition_index": 0
            });
            assert!(
                serde_json::from_value::<RepetitionKey>(wire).is_err(),
                "{profile:?}/{task:?} must be refused"
            );
        }
        let key: RepetitionKey = serde_json::from_value(serde_json::json!({
            "endpoint_profile_id": "bf16", "task_id": "django__django-11099", "repetition_index": 2
        }))
        .unwrap();
        assert_eq!(key.task_id, "django__django-11099");
        for task in ["vue.$destroy", "任务", "a b", "a=b+@"] {
            let key: RepetitionKey = serde_json::from_value(serde_json::json!({
                "endpoint_profile_id": "bf16", "task_id": task, "repetition_index": 0
            }))
            .unwrap();
            let trial = TrialKey {
                repetition: key,
                trial_index: 0,
            };
            let path = trial.directory();
            assert!(RunRelativePath::new(path.as_str()).is_ok());
            assert!(
                serde_json::from_value::<RunRelativePath>(serde_json::json!(path.as_str())).is_ok()
            );
        }
    }

    #[test]
    fn run_relative_paths_refuse_escapes_on_construction_and_decode() {
        for bad in [
            "", "/abs", "a/../b", "a//b", "a/./b", "..", "a/b:c", "a/b\nc",
        ] {
            assert!(RunRelativePath::new(bad).is_err(), "{bad:?}");
            assert!(
                serde_json::from_value::<RunRelativePath>(serde_json::json!(bad)).is_err(),
                "{bad:?} must not decode"
            );
        }
        let key = TrialKey {
            repetition: RepetitionKey {
                endpoint_profile_id: "bf16".to_owned(),
                task_id: "django__django-1".to_owned(),
                repetition_index: 3,
            },
            trial_index: 1,
        };
        assert_eq!(
            key.directory().as_str(),
            "trials/bf16/django__django-1/rep-3/trial-1"
        );
        let record = key.directory().join("trial.json").expect("safe");
        assert_eq!(
            serde_json::from_value::<RunRelativePath>(serde_json::json!(record.as_str()))
                .expect("decodes"),
            record
        );
    }
}
