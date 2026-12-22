// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Source preparation precedes strict WEKA admission and corpus selection.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

use crate::dataset::huggingface::jsonl_source::{JsonRepresentation, JsonlFile, JsonlSource};
use rayon::prelude::*;
use serde_json::value::RawValue;

use super::fields::QuotedJsonOrigin;
use super::schema::{self, BatchPlan, Feature, FrozenFeatures, Part, Path};
use crate::agentx::hf_numeric::{self, Number};
use crate::agentx::trace::{TimingFieldPath, WekaTrace};

struct Batch {
    documents: Vec<Box<RawValue>>,
    outer_prepasses: usize,
    allow_struct_scan: bool,
    can_reencode_lines: bool,
    is_recovered: bool,
    is_array: bool,
    arrow_literals: super::arrow::Literals,
    file: Arc<JsonlFile>,
}

#[derive(Debug)]
enum Scalar {
    Null,
    Bool(bool),
    Number(Number),
    String(String),
}

fn scalar(raw: &str) -> Result<Scalar, String> {
    match raw {
        "null" => Ok(Scalar::Null),
        "true" => Ok(Scalar::Bool(true)),
        "false" => Ok(Scalar::Bool(false)),
        _ if raw.starts_with('"') => serde_json::from_str(raw)
            .map(Scalar::String)
            .map_err(|error| error.to_string()),
        _ if raw.starts_with('{') || raw.starts_with('[') => {
            Err("container cannot be cast to a timing scalar".to_owned())
        }
        _ => arrow_number(raw).map(Scalar::Number),
    }
}

fn arrow_number(token: &str) -> Result<Number, String> {
    if !token.contains(['.', 'e', 'E']) {
        if let Ok(value) = token.parse::<i64>() {
            return Ok(Number::Signed(value));
        }
        if let Ok(value) = token.parse::<u64>() {
            return Ok(Number::Unsigned(value));
        }
    }
    token
        .parse::<f64>()
        .map(Number::Float)
        .map_err(|_| "invalid Arrow numeric scalar".to_owned())
}

fn numeric_token(
    token: &str,
    prepasses: usize,
    literals: &super::arrow::Literals,
) -> Result<String, String> {
    let mut token = token.to_owned();
    for index in 0..prepasses {
        let number = if index == 0
            && let Some(spelling) = literals.get(&token)
        {
            hf_numeric::decode_encoded_number(spelling)
        } else {
            hf_numeric::decode(&token)
        };
        token = hf_numeric::encode(number.map_err(|error| error.to_string())?);
    }
    Ok(token)
}

fn is_number(raw: &str) -> bool {
    matches!(raw.as_bytes().first(), Some(b'-' | b'0'..=b'9'))
}

fn number_float(number: Number) -> Option<f64> {
    match number {
        Number::Signed(value) => Some(value as f64),
        Number::Unsigned(value) => Some(value as f64),
        Number::Float(value) => Some(value),
        Number::Null => None,
    }
}

fn dump_scalar(value: Scalar) -> Result<String, String> {
    match value {
        Scalar::Null => Ok("null".to_owned()),
        Scalar::Bool(value) => Ok(value.to_string()),
        Scalar::Number(value) => Ok(hf_numeric::encode(value)),
        Scalar::String(value) => serde_json::to_string(&value).map_err(|error| error.to_string()),
    }
}

fn encoded_leaf(raw: &str, outer_prepasses: usize, plan: &BatchPlan) -> Result<Scalar, String> {
    if raw == "null" {
        return Ok(Scalar::Null);
    }
    if raw.starts_with('"') {
        let text: String = serde_json::from_str(raw).map_err(|error| error.to_string())?;
        return if schema::is_encoded_json(&text) {
            Ok(Scalar::String(text))
        } else {
            // json_encode_field only preserves strings already containing JSON.
            // A cast back to a numeric frozen feature must see the quote bytes.
            Ok(Scalar::String(dump_scalar(Scalar::String(text))?))
        };
    }
    if is_number(raw) {
        return Ok(Scalar::String(numeric_token(
            raw,
            outer_prepasses + 1,
            &plan.arrow_literals,
        )?));
    }
    Ok(Scalar::String(dump_scalar(scalar(raw)?)?))
}

fn cast_scalar(value: Scalar, target: &Feature) -> Result<Scalar, String> {
    if matches!(value, Scalar::Null | Scalar::Number(Number::Null)) {
        return Ok(Scalar::Null);
    }
    match target {
        Feature::Float => match value {
            Scalar::Number(number) => {
                let safe = match number {
                    Number::Signed(value) => {
                        (-9_007_199_254_740_992..=9_007_199_254_740_992).contains(&value)
                    }
                    Number::Unsigned(value) => value <= 9_007_199_254_740_992,
                    _ => true,
                };
                if !safe {
                    return Err(
                        "HF integer-to-float cast exceeds Arrow's exact integer range".to_owned(),
                    );
                }
                Ok(Scalar::Number(Number::Float(
                    number_float(number).ok_or("null numeric cast")?,
                )))
            }
            Scalar::Bool(value) => Ok(Scalar::Number(Number::Float(f64::from(u8::from(value))))),
            Scalar::String(text) => text
                .parse::<f64>()
                .map(|value| Scalar::Number(Number::Float(value)))
                .map_err(|_| "HF frozen float field cannot parse its string value".to_owned()),
            Scalar::Null => Ok(Scalar::Null),
        },
        Feature::Integer => {
            let integer = match value {
                Scalar::Number(Number::Signed(value)) => value,
                Scalar::Number(Number::Unsigned(value)) => {
                    i64::try_from(value).map_err(|_| "HF frozen integer field exceeds int64")?
                }
                Scalar::Number(Number::Float(value))
                    if value.is_finite()
                        && value.fract() == 0.0
                        && value >= i64::MIN as f64
                        && value < -(i64::MIN as f64) =>
                {
                    value as i64
                }
                Scalar::Bool(value) => i64::from(value),
                Scalar::String(text) => text
                    .parse::<i64>()
                    .map_err(|_| "HF frozen integer field cannot parse its string value")?,
                _ => return Err("HF frozen integer field would truncate its value".to_owned()),
            };
            Ok(Scalar::Number(Number::Signed(integer)))
        }
        Feature::Bool => {
            let value = match value {
                Scalar::Bool(value) => value,
                Scalar::Number(number) => number_float(number).ok_or("null bool cast")? != 0.0,
                Scalar::String(text) => match text.to_ascii_lowercase().as_str() {
                    "true" | "1" => true,
                    "false" | "0" => false,
                    _ => {
                        return Err(
                            "HF frozen boolean field cannot parse its string value".to_owned()
                        );
                    }
                },
                Scalar::Null => return Ok(Scalar::Null),
            };
            Ok(Scalar::Bool(value))
        }
        Feature::String => Ok(Scalar::String(match value {
            Scalar::String(text) => text,
            Scalar::Bool(value) => value.to_string(),
            Scalar::Number(Number::Signed(value)) => value.to_string(),
            Scalar::Number(Number::Unsigned(value)) => value.to_string(),
            Scalar::Number(Number::Float(value)) => super::arrow::float_string(value)?,
            _ => return Ok(Scalar::Null),
        })),
        Feature::Null => Err("HF frozen null field contains a non-null scalar".to_owned()),
        _ => Err("HF scalar cannot be cast to a container feature".to_owned()),
    }
}

fn input_scalar(
    raw: &str,
    path: &Path,
    plan: &BatchPlan,
    outer_prepasses: usize,
) -> Result<Scalar, String> {
    if plan.encoding_paths.contains(path) {
        return encoded_leaf(raw, outer_prepasses, plan);
    }
    if is_number(raw) {
        let count = outer_prepasses + usize::from(!plan.encoding_paths.is_empty());
        let value = if count == 0
            && let Some(spelling) = plan.arrow_literals.get(raw)
        {
            Scalar::Number(Number::Float(super::arrow::literal_value(spelling)))
        } else {
            scalar(&numeric_token(raw, count, &plan.arrow_literals)?)?
        };
        return Ok(
            match (value, schema::field_feature(&plan.source_shape, path)) {
                (Scalar::Number(Number::Signed(value)), Some(Feature::Float)) => {
                    Scalar::Number(Number::Float(value as f64))
                }
                (Scalar::Number(Number::Unsigned(value)), Some(Feature::Float)) => {
                    Scalar::Number(Number::Float(value as f64))
                }
                (value, _) => value,
            },
        );
    }
    scalar(raw)
}

fn validate_values(
    raw: &RawValue,
    path: &mut Path,
    frozen: &Feature,
    plan: &BatchPlan,
    outer_prepasses: usize,
) -> Result<(), String> {
    if raw.get() == "null" {
        return Ok(());
    }
    if plan.encoding_paths.contains(path) {
        if *frozen != Feature::String {
            cast_scalar(
                input_scalar(raw.get(), path, plan, outer_prepasses)?,
                frozen,
            )?;
        }
        return Ok(());
    }
    match frozen {
        Feature::Struct(fields) => {
            let values: BTreeMap<String, &RawValue> =
                serde_json::from_str(raw.get()).map_err(|error| error.to_string())?;
            for (field, value) in values {
                let target = fields
                    .get(&field)
                    .ok_or("HF frozen struct has an extra field")?;
                path.push(Part::Field(field));
                validate_values(value, path, target, plan, outer_prepasses)?;
                path.pop();
            }
        }
        Feature::List(feature) => {
            let values: Vec<&RawValue> =
                serde_json::from_str(raw.get()).map_err(|error| error.to_string())?;
            path.push(Part::Item);
            for value in values {
                validate_values(value, path, feature, plan, outer_prepasses)?;
            }
            path.pop();
        }
        _ => {
            cast_scalar(
                input_scalar(raw.get(), path, plan, outer_prepasses)?,
                frozen,
            )?;
        }
    }
    Ok(())
}

fn timing_path(location: TimingFieldPath) -> Path {
    let mut path = vec![Part::Field("requests".to_owned()), Part::Item];
    if location.inner_index.is_some() {
        path.extend([Part::Field("requests".to_owned()), Part::Item]);
    }
    path.push(Part::Field(location.field.to_owned()));
    path
}

fn model_float(value: Scalar) -> Result<Option<f64>, String> {
    match value {
        Scalar::Null => Ok(None),
        Scalar::Bool(value) => Ok(Some(f64::from(u8::from(value)))),
        Scalar::Number(number) => Ok(number_float(number)),
        Scalar::String(value) => {
            let quoted = serde_json::to_string(&value).map_err(|error| error.to_string())?;
            crate::agentx::trace::parse_authored_timing(&quoted)
                .map(Some)
                .map_err(str::to_owned)
        }
    }
}

fn json_scalar(raw: &str) -> Result<Scalar, String> {
    let raw = raw.trim_matches([' ', '\t', '\r', '\n']);
    if is_number(raw) || matches!(raw, "null" | "NaN" | "Infinity") {
        return hf_numeric::decode_encoded_number(raw)
            .map(Scalar::Number)
            .map_err(|error| error.to_string());
    }
    scalar(raw)
}

fn resolve_timing(
    raw: &str,
    location: TimingFieldPath,
    frozen: &FrozenFeatures,
    plan: &BatchPlan,
    outer_prepasses: usize,
    origins: &[QuotedJsonOrigin],
) -> Result<Option<f64>, String> {
    let path = timing_path(location);
    let indices = [location.outer_index, location.inner_index.unwrap_or(0)];
    let indices = &indices[..1 + usize::from(location.inner_index.is_some())];
    let quoted = origins
        .iter()
        .any(|origin| path.starts_with(&origin.path) && indices.starts_with(&origin.indices));
    if let Some(json_path) = frozen
        .json_paths
        .iter()
        .find(|ancestor| path.starts_with(ancestor))
    {
        if json_path == &path {
            return match encoded_leaf(raw, outer_prepasses, plan)? {
                Scalar::String(text) => model_float(json_scalar(&text)?),
                value => model_float(value),
            };
        }
        let value = if is_number(raw) {
            json_scalar(&numeric_token(
                raw,
                if quoted { 0 } else { outer_prepasses + 1 },
                &plan.arrow_literals,
            )?)?
        } else {
            scalar(raw)?
        };
        return model_float(value);
    }
    let target = schema::field_feature(&frozen.shape, &path)
        .ok_or("HF frozen features do not contain the timing field")?;
    model_float(cast_scalar(
        input_scalar(raw, &path, plan, outer_prepasses)?,
        target,
    )?)
}

fn request_field(path: &[Part]) -> Option<&str> {
    match path {
        [Part::Field(requests), Part::Item, Part::Field(field)] if requests == "requests" => {
            Some(field)
        }
        [
            Part::Field(requests),
            Part::Item,
            Part::Field(nested),
            Part::Item,
            Part::Field(field),
        ] if requests == "requests" && nested == "requests" => Some(field),
        _ => None,
    }
}

fn integer_field(path: &Path) -> Option<bool> {
    if matches!(path.as_slice(), [Part::Field(field)] if matches!(field.as_str(), "block_size" | "tool_tokens" | "system_tokens"))
    {
        return Some(false);
    }
    if request_field(path).is_some_and(|field| {
        matches!(
            field,
            "in" | "input_length"
                | "out"
                | "output_length"
                | "tool_tokens"
                | "system_tokens"
                | "duration_ms"
                | "total_tokens"
                | "tool_use_count"
        )
    }) {
        return Some(false);
    }
    match path.split_last() {
        Some((Part::Item, parent)) if request_field(parent) == Some("hash_ids") => Some(true),
        _ => None,
    }
}

fn model_integer(value: Scalar, wide: bool) -> Result<String, String> {
    let text = match value {
        Scalar::Null | Scalar::Number(Number::Null) => return Ok("null".to_owned()),
        Scalar::Bool(value) => u8::from(value).to_string(),
        Scalar::Number(Number::Signed(value)) => value.to_string(),
        Scalar::Number(Number::Unsigned(value)) => value.to_string(),
        Scalar::Number(Number::Float(value)) if value.is_finite() && value.fract() == 0.0 => {
            format!("{value:.0}")
        }
        Scalar::Number(Number::Float(_)) => {
            return Err("WEKA integer field requires a finite integral value".to_owned());
        }
        Scalar::String(text) => {
            let text = text.trim();
            let integer = if let Some((integer, fraction)) = text.split_once('.') {
                if fraction.is_empty() || !fraction.bytes().all(|byte| byte == b'0') {
                    return Err("invalid WEKA integer string fraction".to_owned());
                }
                integer
            } else {
                text
            };
            let digits = integer
                .strip_prefix('+')
                .or_else(|| integer.strip_prefix('-'))
                .unwrap_or(integer)
                .as_bytes();
            if digits.is_empty()
                || !digits[0].is_ascii_digit()
                || !digits[digits.len() - 1].is_ascii_digit()
            {
                return Err("invalid WEKA integer string".to_owned());
            }
            for (index, byte) in digits.iter().copied().enumerate() {
                if !byte.is_ascii_digit()
                    && !(byte == b'_'
                        && index > 0
                        && digits[index - 1].is_ascii_digit()
                        && digits.get(index + 1).is_some_and(u8::is_ascii_digit))
                {
                    return Err("invalid WEKA integer string".to_owned());
                }
            }
            integer.replace('_', "")
        }
    };
    let value = text
        .parse::<i128>()
        .map_err(|_| "WEKA integer field exceeds its native range")?;
    if !wide {
        i64::try_from(value).map_err(|_| "WEKA integer field exceeds int64")?;
    }
    Ok(value.to_string())
}

fn project_scalar(
    raw: &RawValue,
    target: Option<&Feature>,
    path: &Path,
    frozen: &FrozenFeatures,
    plan: &BatchPlan,
    outer_prepasses: usize,
    quoted: bool,
) -> Result<Option<Box<RawValue>>, String> {
    if request_field(path)
        .is_some_and(|field| matches!(field, "t" | "api_time" | "think_time" | "ttft"))
    {
        return Ok(None);
    }
    let json_path = frozen
        .json_paths
        .iter()
        .find(|ancestor| path.starts_with(ancestor));
    let integer_token = is_number(raw.get()) && !raw.get().contains(['.', 'e', 'E']);
    // Pinned numeric loads preserve machine-range integers, but can admit and
    // wrap larger positive accumulators. Those lexemes must take the real load.
    if integer_token
        && (raw.get().parse::<i64>().is_ok() || raw.get().parse::<u64>().is_ok())
        && (json_path.is_some()
            || (target == Some(&Feature::Integer)
                && schema::field_feature(&plan.source_shape, path) != Some(&Feature::Float)))
    {
        return Ok(None);
    }
    let value = if let Some(json_path) = json_path {
        if json_path == path {
            match encoded_leaf(raw.get(), outer_prepasses, plan)? {
                Scalar::String(text) => json_scalar(&text)?,
                value => value,
            }
        } else if is_number(raw.get()) {
            json_scalar(&numeric_token(
                raw.get(),
                if quoted { 0 } else { outer_prepasses + 1 },
                &plan.arrow_literals,
            )?)?
        } else {
            scalar(raw.get())?
        }
    } else if let Some(target) = target {
        cast_scalar(
            input_scalar(raw.get(), path, plan, outer_prepasses)?,
            target,
        )?
    } else {
        return Ok(None);
    };
    let text = if let Some(wide) = integer_field(path) {
        model_integer(value, wide)?
    } else {
        match value {
            Scalar::Number(Number::Float(value)) => {
                serde_json::to_string(&value).map_err(|error| error.to_string())?
            }
            value => dump_scalar(value)?,
        }
    };
    if text == raw.get() {
        Ok(None)
    } else {
        RawValue::from_string(text)
            .map(Some)
            .map_err(|error| error.to_string())
    }
}

fn recover_file(file: Arc<JsonlFile>) -> Result<Batch, String> {
    let original = file
        .batches
        .iter()
        .flat_map(|batch| batch.bytes.iter().copied())
        .collect::<Vec<_>>();
    let documents =
        super::pandas::recover(&original).map_err(|error| format!("{}: {error}", file.label))?;
    Ok(Batch {
        documents,
        outer_prepasses: 0,
        allow_struct_scan: false,
        can_reencode_lines: false,
        is_recovered: true,
        is_array: false,
        arrow_literals: super::arrow::Literals::new(),
        file,
    })
}

fn validate_arrow_numbers(
    raw: &RawValue,
    path: &mut Path,
    plan: &BatchPlan,
    prepasses: usize,
) -> Result<bool, String> {
    if plan.encoding_paths.contains(path) {
        return Ok(true);
    }
    match raw.get().as_bytes()[0] {
        b'{' => {
            for (field, value) in super::fields::object_fields(raw)? {
                path.push(Part::Field(field));
                if !validate_arrow_numbers(value, path, plan, prepasses)? {
                    return Ok(false);
                }
                path.pop();
            }
        }
        b'[' => {
            let values: Vec<&RawValue> =
                serde_json::from_str(raw.get()).map_err(|error| error.to_string())?;
            path.push(Part::Item);
            for value in values {
                if !validate_arrow_numbers(value, path, plan, prepasses)? {
                    return Ok(false);
                }
            }
            path.pop();
        }
        b'-' | b'0'..=b'9' => {
            let count = prepasses + usize::from(!plan.encoding_paths.is_empty());
            if count == 0 && plan.arrow_literals.contains_key(raw.get()) {
                return Ok(true);
            }
            let text = numeric_token(raw.get(), count, &plan.arrow_literals)?;
            if text != "null" {
                return Ok(super::arrow::validate_number(&text).is_ok());
            }
        }
        _ => {}
    }
    Ok(true)
}

fn needs_arrow_recovery(batch: &Batch, plan: &BatchPlan) -> Result<bool, String> {
    if !batch.is_recovered {
        for row in &batch.documents {
            if !validate_arrow_numbers(row, &mut Vec::new(), plan, batch.outer_prepasses)? {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

fn physical_batches(source: JsonlSource) -> Result<Vec<Batch>, String> {
    let mut batches = Vec::new();
    'files: for file in source.files {
        let file = Arc::new(file);
        for batch in &file.batches {
            let bytes = &batch.bytes[batch.stripped_bom_bytes..];
            let unstripped_bom = bytes.starts_with(b"\xef\xbb\xbf");
            let bytes = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(bytes);
            let text = match std::str::from_utf8(bytes) {
                Ok(text) => text,
                Err(_) => {
                    batches.push(recover_file(Arc::clone(&file))?);
                    continue 'files;
                }
            };
            let (normalized, mut arrow_literals) = super::arrow::normalize(text);
            let bytes = normalized.as_bytes();
            let mut allow_struct_scan =
                file.shard_index == 0 && batch.batch_index == 0 && !unstripped_bom;
            let mut can_reencode_lines = true;
            let documents = if batch.representation == JsonRepresentation::Array {
                // The full-read branch loads and dumps rows before Arrow sees
                // either their scalar values or their storage types.
                let normalized = super::json::normalize(text)?;
                let rows: Vec<&RawValue> = serde_json::from_str(&normalized)
                    .map_err(|error| format!("{}: {error}", file.label))?;
                let is_objects = text.as_bytes()[..text.len().min(100)]
                    .split(|byte| *byte == b'"')
                    .next()
                    .is_some_and(|prefix| prefix.contains(&b'{'));
                arrow_literals.clear();
                rows.into_iter()
                    .map(|row| {
                        let dumped = super::json::dump_loaded(row)?;
                        let dumped = if is_objects {
                            dumped
                        } else {
                            format!("{{\"text\":{dumped}}}")
                        };
                        RawValue::from_string(dumped).map_err(|error| error.to_string())
                    })
                    .collect::<Result<Vec<_>, String>>()?
            } else {
                let mut documents = Vec::new();
                for line in bytes.split_inclusive(|byte| *byte == b'\n') {
                    if line.iter().all(u8::is_ascii_whitespace) {
                        can_reencode_lines = false;
                        continue;
                    }
                    match serde_json::from_slice(line) {
                        Ok(document) => documents.push(document),
                        Err(_) => {
                            // Arrow accepts records spanning lines, but a later
                            // encoder retry still parses the original lines.
                            can_reencode_lines = false;
                            match serde_json::Deserializer::from_slice(bytes)
                                .into_iter::<Box<RawValue>>()
                                .collect::<Result<Vec<_>, _>>()
                            {
                                Ok(records) => documents = records,
                                Err(_) => {
                                    // Eligible Arrow parse failure rereads the original
                                    // physical file, not the failed chunk or its suffix.
                                    batches.push(recover_file(Arc::clone(&file))?);
                                    continue 'files;
                                }
                            }
                            break;
                        }
                    }
                }
                documents
            };
            allow_struct_scan &= can_reencode_lines
                && arrow_literals
                    .values()
                    .all(|spelling| hf_numeric::decode_encoded_number(spelling).is_ok());
            batches.push(Batch {
                documents,
                outer_prepasses: 0,
                allow_struct_scan,
                can_reencode_lines,
                is_recovered: false,
                is_array: batch.representation == JsonRepresentation::Array,
                arrow_literals,
                file: Arc::clone(&file),
            });
        }
    }
    Ok(batches)
}

pub(super) fn decode(source: JsonlSource, name: &str) -> Result<Vec<(String, WekaTrace)>, String> {
    let max_rows = source.max_rows;
    let mut batches = VecDeque::from(physical_batches(source)?);
    let Some(first) = batches.front() else {
        return Ok(Vec::new());
    };
    let references = first.documents.iter().map(Box::as_ref).collect::<Vec<_>>();
    let mut has_builder_features = !first.is_recovered && !first.is_array;
    // Full-read arrays leave builder features absent too. Their emitted table
    // can still carry Json features; pandas recovery supplies no Json paths.
    let mut frozen = if !first.is_recovered {
        schema::freeze(&references, first.allow_struct_scan)?
    } else {
        FrozenFeatures {
            shape: schema::arrow_shape(&references)?,
            json_paths: Vec::new(),
        }
    };
    let first_plan = BatchPlan {
        encoding_paths: frozen.json_paths.clone(),
        source_shape: frozen.shape.clone(),
        arrow_literals: first.arrow_literals.clone(),
    };
    if needs_arrow_recovery(first, &first_plan)? {
        let file = Arc::clone(&first.file);
        let recovered = recover_file(Arc::clone(&file))?;
        let references = recovered
            .documents
            .iter()
            .map(Box::as_ref)
            .collect::<Vec<_>>();
        frozen = FrozenFeatures {
            shape: schema::arrow_shape(&references)?,
            json_paths: Vec::new(),
        };
        has_builder_features = false;
        batches.retain(|batch| !Arc::ptr_eq(&batch.file, &file));
        batches.push_front(recovered);
    }
    let mut encoding = frozen.json_paths.clone();
    let mut prepared = Vec::with_capacity(batches.len());
    let mut buffered_shape = None;
    let mut buffered_rows = 0;
    // Finish every source cast before any strict WEKA model validation.
    while let Some(batch) = batches.pop_front() {
        let batch_index = prepared.len();
        let references = batch.documents.iter().map(Box::as_ref).collect::<Vec<_>>();
        let mut plan = if batch.is_recovered {
            if !encoding.is_empty() {
                return Err(
                    "HF JSON encoder retry cannot decode an original physical line".to_owned(),
                );
            }
            BatchPlan {
                encoding_paths: Vec::new(),
                source_shape: schema::arrow_shape(&references)?,
                arrow_literals: super::arrow::Literals::new(),
            }
        } else if batch_index == 0 {
            // `freeze` already inferred this batch's shape from the same
            // encoding, and nothing has mutated `encoding` since: `freeze`
            // returns the encoding it converged on, and the `scan_mixed_structs`
            // arm below is skipped for the first batch. Re-running `plan_batch`
            // here would repeat a full `infer_batch` walk over the batch.
            BatchPlan {
                encoding_paths: encoding.clone(),
                source_shape: frozen.shape.clone(),
                arrow_literals: super::arrow::Literals::new(),
            }
        } else {
            let mut rows_validated = false;
            if !has_builder_features && batch.allow_struct_scan {
                rows_validated = schema::scan_mixed_structs(&references, &mut encoding)?;
            }
            schema::plan_batch(&references, &mut encoding, rows_validated)?
        };
        plan.arrow_literals = batch.arrow_literals.clone();
        if !plan.encoding_paths.is_empty() || batch.outer_prepasses != 0 {
            for spelling in plan.arrow_literals.values() {
                hf_numeric::decode_encoded_number(spelling).map_err(|error| error.to_string())?;
            }
        }
        if !batch.can_reencode_lines && !plan.encoding_paths.is_empty() {
            return Err("HF JSON encoder retry cannot decode an original physical line".to_owned());
        }
        // The first batch's arrow-number verdict was already decided before the
        // loop with the same plan, so this walk would repeat identical work.
        if batch_index != 0 && needs_arrow_recovery(&batch, &plan)? {
            let file = Arc::clone(&batch.file);
            let recovered = recover_file(Arc::clone(&file))?;
            batches.retain(|pending| !Arc::ptr_eq(&pending.file, &file));
            batches.push_front(recovered);
            continue;
        }
        schema::validate_cast_shape(&plan.source_shape, &frozen.shape)?;
        if !has_builder_features && batch.documents.len() == 1 {
            // The writer concatenates one-row tables before its frozen-schema
            // cast. Differing buffered schemas cannot be repaired by that cast.
            let field_order = super::fields::field_order(&references)?;
            if buffered_shape
                .as_ref()
                .is_some_and(|(shape, order)| shape != &plan.source_shape || order != &field_order)
            {
                return Err(
                    "HF writer cannot concatenate differing buffered table schemas".to_owned(),
                );
            }
            buffered_shape.get_or_insert_with(|| (plan.source_shape.clone(), field_order));
            buffered_rows += 1;
            if buffered_rows == 1000 {
                buffered_shape = None;
                buffered_rows = 0;
            }
        } else {
            buffered_shape = None;
            buffered_rows = 0;
        }
        // Each document validates against the same frozen shape and plan with
        // its own path stack, so the rows are independent. Collecting the
        // results in source order and then taking the first error keeps the
        // diagnostic identical to the serial walk: the earliest failing row in
        // this batch still wins.
        let outer_prepasses = batch.outer_prepasses;
        let validated = batch
            .documents
            .par_iter()
            .map(|document| {
                validate_values(
                    document,
                    &mut Vec::new(),
                    &frozen.shape,
                    &plan,
                    outer_prepasses,
                )
            })
            .collect::<Vec<_>>();
        for result in validated {
            result?;
        }
        // Only pending batches need original file bytes for recovery.
        prepared.push(((batch.documents, batch.outer_prepasses), plan));
    }
    let (batches, plans): (Vec<_>, Vec<_>) = prepared.into_iter().unzip();
    // Selection order and the row cap are part of the result: batches in
    // source order, documents in batch order, stopping at `max_rows`. Build
    // that exact ordered slice first, so parallel projection cannot change
    // which rows are kept or which projection error is reported.
    let mut selected = Vec::new();
    'select: for ((batch_documents, outer_prepasses), plan) in batches.into_iter().zip(&plans) {
        for document in batch_documents {
            if max_rows.is_some_and(|cap| selected.len() >= cap) {
                break 'select;
            }
            selected.push((document, plan, outer_prepasses));
        }
    }
    // Projection is per-document: each row gets its own path stack and the
    // projector state is local to the call. Collect in order, then surface the
    // first error so the diagnostic matches the serial walk.
    let projected = selected
        .into_par_iter()
        .map(|(document, plan, outer_prepasses)| {
            super::fields::project(
                &document,
                Some(&frozen.shape),
                &mut Vec::new(),
                &frozen,
                &|raw, target, path, quoted| {
                    project_scalar(raw, target, path, &frozen, plan, outer_prepasses, quoted)
                },
            )
            .map(|projected| {
                (
                    projected.document.unwrap_or(document),
                    plan,
                    outer_prepasses,
                    projected.quoted_origins,
                )
            })
        })
        .collect::<Vec<_>>();
    let documents = projected.into_iter().collect::<Result<Vec<_>, String>>()?;
    documents
        .into_par_iter()
        .enumerate()
        .map(|(index, (document, plan, outer_prepasses, origins))| {
            WekaTrace::from_json_bytes_with_timing(
                document.get().as_bytes(),
                &mut |location, raw| {
                    resolve_timing(raw, location, &frozen, plan, outer_prepasses, &origins)
                },
            )
            .map(|trace| (trace.id.clone(), trace))
            .map_err(|error| format!("row {index} of {name} failed WekaTrace validation: {error}"))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::fmt::Write as _;

    use crate::dataset::huggingface::jsonl_source::{
        JsonRepresentation, JsonlBatch, JsonlFile, JsonlSource,
    };

    use super::*;

    /// One authored WEKA trace with `requests` normal calls.
    fn trace_json(id: &str, requests: usize) -> String {
        trace_json_with_id(Some(id), requests)
    }

    /// The same trace with the `id` field omitted, which the projection fills
    /// with `null` and the typed parse then rejects.
    fn trace_json_without_id(requests: usize) -> String {
        trace_json_with_id(None, requests)
    }

    fn trace_json_with_id(id: Option<&str>, requests: usize) -> String {
        let mut out = String::from("{");
        if let Some(id) = id {
            write!(out, "\"id\":\"{id}\",").expect("write into a String");
        }
        out.push_str(
            "\"models\":[\"m\"],\"block_size\":16,\"hash_id_scope\":\"local\",\"requests\":[",
        );
        for index in 0..requests {
            if index > 0 {
                out.push(',');
            }
            write!(
                out,
                "{{\"t\":{index}.0,\"type\":\"n\",\"model\":\"m\",\"in\":{},\"out\":{},\
                 \"hash_ids\":[{index},{},{}]}}",
                10 + index,
                5 + index,
                index + 1,
                index + 2,
            )
            .expect("write into a String");
        }
        out.push_str("]}");
        out
    }

    /// Frame the rows as one physical file, one batch per inner vector.
    fn source(batches: Vec<Vec<String>>) -> JsonlSource {
        let mut offset = 0_u64;
        let batches = batches
            .into_iter()
            .enumerate()
            .map(|(batch_index, rows)| {
                let mut bytes = String::new();
                for row in rows {
                    bytes.push_str(&row);
                    bytes.push('\n');
                }
                let len = bytes.len() as u64;
                let range = offset..offset + len;
                offset += len;
                JsonlBatch {
                    bytes: bytes.into(),
                    source_byte_range: range,
                    batch_index,
                    stripped_bom_bytes: 0,
                    representation: JsonRepresentation::Lines,
                }
            })
            .collect();
        JsonlSource {
            files: vec![JsonlFile {
                label: "prepare-test".to_owned(),
                shard_index: 0,
                batches,
            }],
            max_rows: None,
        }
    }

    fn ids(traces: &[(String, WekaTrace)]) -> Vec<&str> {
        traces.iter().map(|(id, _)| id.as_str()).collect()
    }

    fn request_counts(traces: &[(String, WekaTrace)]) -> Vec<usize> {
        traces
            .iter()
            .map(|(_, trace)| trace.requests.len())
            .collect()
    }

    #[test]
    fn parallel_decode_matches_single_thread_decode() {
        let rows = (0..12)
            .map(|index| trace_json(&format!("t{index:02}"), 8 + index))
            .collect::<Vec<_>>();
        let single = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("build a one-worker pool")
            .install(|| decode(source(vec![rows.clone()]), "prepare-test"))
            .expect("single-thread decode");
        let multi = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("build a four-worker pool")
            .install(|| decode(source(vec![rows]), "prepare-test"))
            .expect("multi-thread decode");
        assert_eq!(ids(&single), ids(&multi));
        assert_eq!(request_counts(&single), request_counts(&multi));
        assert_eq!(
            ids(&single),
            (0..12).map(|i| format!("t{i:02}")).collect::<Vec<_>>()
        );
    }

    #[test]
    fn row_cap_selects_the_first_rows_in_source_order() {
        let first = (0..3)
            .map(|index| trace_json(&format!("a{index}"), 4))
            .collect::<Vec<_>>();
        let second = vec![trace_json("b0", 4), trace_json_without_id(4)];

        let mut capped = source(vec![first.clone(), second.clone()]);
        capped.max_rows = Some(4);
        let traces = decode(capped, "prepare-test").expect("the cap excludes the invalid row");
        assert_eq!(ids(&traces), ["a0", "a1", "a2", "b0"]);

        // The same fixture without the cap reaches the typed parse for the
        // fifth row, whose projected `id: null` is rejected. The projection
        // must not run past the cap, or the capped decode above would fail too.
        let mut uncapped = source(vec![first, second]);
        uncapped.max_rows = None;
        let error = decode(uncapped, "prepare-test").expect_err("the invalid row must fail");
        assert!(
            error.contains("row 4 of prepare-test failed WekaTrace validation"),
            "unexpected error: {error}"
        );
    }
}
