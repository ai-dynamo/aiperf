// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Diagnostics for ignored members of user-authored dataset rows.

use serde_json::Value;

use crate::dataset::error::{DatasetError, Result};
use crate::dataset::loader::single_turn::SINGLE_TURN_FIELDS;
use crate::dataset::loader::{RawRow, RowOrigin, TypedRowPayload};

pub(super) const POOL_FIELDS: &[&str] = &[
    "type", "text", "texts", "image", "images", "audio", "audios", "video", "videos",
];
pub(super) const MULTI_TURN_FIELDS: &[&str] = &["type", "session_id", "turns"];

/// Validate after format detection, so a typo receives a field diagnostic
/// rather than an unrelated failure to auto-detect a recognized format.
pub(super) fn validate(rows: &[RawRow], format: &str) -> Result<()> {
    if !matches!(format, "single_turn" | "multi_turn" | "random_pool") {
        return Ok(());
    }
    for row in rows {
        let origin = AuthoredOrigin {
            row: &row.origin,
            turn: None,
        };
        if format == "single_turn" {
            if let Some(TypedRowPayload::SingleTurn(turn)) = &row.typed {
                reject_keys(
                    turn.ignored_fields.iter().map(String::as_str),
                    SINGLE_TURN_FIELDS,
                    &origin,
                )?;
            } else {
                check_object(&row.value, SINGLE_TURN_FIELDS, &origin)?;
            }
        } else if format == "multi_turn" {
            check_object(&row.value, MULTI_TURN_FIELDS, &origin)?;
            if let Some(turns) = row.value.get("turns").and_then(Value::as_array) {
                for (index, turn) in turns.iter().enumerate() {
                    check_object(
                        turn,
                        SINGLE_TURN_FIELDS,
                        &AuthoredOrigin {
                            row: &row.origin,
                            turn: Some(index + 1),
                        },
                    )?;
                }
            }
        } else if format == "random_pool" {
            check_object(&row.value, POOL_FIELDS, &origin)?;
        }
    }
    Ok(())
}

fn check_object(value: &Value, allowed: &[&str], origin: &impl std::fmt::Display) -> Result<()> {
    if let Some(object) = value.as_object() {
        reject_keys(object.keys().map(String::as_str), allowed, origin)?;
    }
    Ok(())
}

fn reject_keys<'a>(
    keys: impl Iterator<Item = &'a str>,
    allowed: &[&str],
    origin: &impl std::fmt::Display,
) -> Result<()> {
    let mut unknown: Vec<_> = keys.filter(|key| !allowed.contains(key)).collect();
    if unknown.is_empty() {
        return Ok(());
    }
    unknown.sort_unstable();
    let hint = if !unknown.contains(&"max_tokens") {
        ""
    } else if allowed.contains(&"output_length") {
        " Use output_length for an output token cap."
    } else {
        " Use --osl for a global output token cap."
    };
    let names = unknown
        .iter()
        .map(|key| format!("'{}'", key.escape_debug()))
        .collect::<Vec<_>>()
        .join(", ");
    Err(DatasetError::Validation(format!(
        "{origin}: unknown dataset row field(s): {names}.{hint}"
    )))
}

// Keep authored-row coordinates readable without changing other formats' or
// artifacts' established RowOrigin representation. Format lazily on errors.
struct AuthoredOrigin<'a> {
    row: &'a RowOrigin,
    turn: Option<usize>,
}

impl std::fmt::Display for AuthoredOrigin<'_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.row {
            RowOrigin::FileLine { path, line } => {
                write!(formatter, "{}, line {line}", path.display())?;
            }
            RowOrigin::Inline { index } => {
                write!(formatter, "<inline>, record {}", index + 1)?;
            }
            origin => write!(formatter, "{origin}")?,
        }
        if let Some(turn) = self.turn {
            write!(formatter, ", turn {turn}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::loader::{DatasetLoader, DatasetSource, LoadConfig};
    use crate::dataset::loaders::{
        MultiTurnDatasetLoader, RandomPoolDatasetLoader, SingleTurnDatasetLoader,
    };
    use serde_json::json;

    #[tokio::test]
    async fn authored_fields_are_checked_by_direct_validation() {
        for (format, record) in [
            ("single_turn", json!({"text":"hello", "max_tokens":5})),
            (
                "multi_turn",
                json!({"turns":[{"text":"hello"}], "typo":true}),
            ),
            (
                "multi_turn",
                json!({"turns":[{"text":"hello"}], "max_tokens":5}),
            ),
            (
                "multi_turn",
                json!({"turns":[{"text":"hello", "max_tokens":5}]}),
            ),
            ("random_pool", json!({"text":"hello", "max_tokens":5})),
        ] {
            let loader: Box<dyn DatasetLoader> = match format {
                "single_turn" => Box::new(SingleTurnDatasetLoader),
                "multi_turn" => Box::new(MultiTurnDatasetLoader),
                _ => Box::new(RandomPoolDatasetLoader),
            };
            let rows = loader
                .load(&LoadConfig::new(DatasetSource::Inline(json!([record]))))
                .await
                .unwrap();
            let error = validate(&rows, format).expect_err("ignored members must be diagnosed");
            let text = error.to_string();
            assert!(text.contains("unknown dataset row field"), "{text}");
            assert!(
                text.contains("max_tokens") || text.contains("typo"),
                "{text}"
            );
            if format == "multi_turn" && record.get("max_tokens").is_some() {
                assert!(
                    text.contains("--osl") && !text.contains("random_pool"),
                    "{text}"
                );
            }
            if record
                .get("turns")
                .and_then(|turns| turns.get(0))
                .and_then(|turn| turn.get("max_tokens"))
                .is_some()
            {
                assert!(text.contains("turn 1"), "{text}");
            }
        }
    }

    #[tokio::test]
    async fn authored_fields_keep_known_aliases_and_open_dispatch_maps() {
        for record in [
            json!({"type":"single_turn", "text":"hello", "extra":{"max_tokens":5,"vendor":{"anything":true}}}),
            json!({"token_ids":[1,2], "extra_headers":{"vendor":"value"}}),
            json!({"text":"hello", "model":"row-model", "endpoint":"/custom", "streaming":false}),
        ] {
            let rows = SingleTurnDatasetLoader
                .load(&LoadConfig::new(DatasetSource::Inline(json!([record]))))
                .await
                .unwrap();
            validate(&rows, "single_turn").unwrap();
        }
    }
}
