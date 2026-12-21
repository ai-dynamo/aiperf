// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Frozen JSON feature shapes and ordered per-batch encoding paths.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use serde_json::value::RawValue;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Part {
    Field(String),
    Item,
}

pub(super) type Path = Vec<Part>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Feature {
    Null,
    Bool,
    Integer,
    Float,
    String,
    List(Box<Feature>),
    Struct(BTreeMap<String, Feature>),
}

#[derive(Clone, Debug)]
pub(super) struct FrozenFeatures {
    pub shape: Feature,
    pub json_paths: Vec<Path>,
}

#[derive(Clone, Debug)]
pub(super) struct BatchPlan {
    pub encoding_paths: Vec<Path>,
    pub source_shape: Feature,
    pub arrow_literals: super::arrow::Literals,
}

fn object(raw: &RawValue) -> Result<BTreeMap<String, &RawValue>, String> {
    serde_json::from_str(raw.get()).map_err(|error| error.to_string())
}

fn array(raw: &RawValue) -> Result<Vec<&RawValue>, String> {
    serde_json::from_str(raw.get()).map_err(|error| error.to_string())
}

fn is_null(raw: &RawValue) -> bool {
    raw.get() == "null"
}

fn kind(raw: &RawValue) -> u8 {
    raw.get().as_bytes()[0]
}

/// The pre-scan decodes every number even when its resulting shape is unused.
/// Its numeric failure skips mixed-struct discovery, rather than selecting Json.
pub(super) fn validate_ujson(raw: &RawValue) -> Result<(), String> {
    match kind(raw) {
        b'{' => {
            for child in object(raw)?.values() {
                validate_ujson(child)?;
            }
        }
        b'[' => {
            for child in array(raw)? {
                validate_ujson(child)?;
            }
        }
        b'-' | b'0'..=b'9' => {
            crate::agentx::hf_numeric::decode(raw.get()).map_err(|error| error.to_string())?;
        }
        _ => {}
    }
    Ok(())
}

pub(super) fn is_encoded_json(text: &str) -> bool {
    super::json::normalize(text).is_ok()
}

fn mixed_struct_paths(rows: &[&RawValue]) -> Result<Vec<Path>, String> {
    let mut queue = VecDeque::from([(Vec::new(), rows.to_vec())]);
    let mut result = Vec::new();
    while let Some((path, values)) = queue.pop_front() {
        let values = values
            .into_iter()
            .filter(|value| !is_null(value))
            .collect::<Vec<_>>();
        if values.is_empty() {
            continue;
        }
        if values.iter().all(|value| kind(value) == b'{') {
            let objects = values
                .iter()
                .map(|value| object(value))
                .collect::<Result<Vec<_>, _>>()?;
            let first_keys = objects[0].keys().collect::<BTreeSet<_>>();
            if !path.is_empty()
                && (first_keys.is_empty()
                    || objects
                        .iter()
                        .any(|value| value.keys().collect::<BTreeSet<_>>() != first_keys))
            {
                result.push(path);
                continue;
            }
            let fields = objects
                .iter()
                .flat_map(|value| value.keys().cloned())
                .collect::<BTreeSet<_>>();
            for field in fields {
                let children = objects
                    .iter()
                    .filter_map(|value| value.get(&field).copied())
                    .filter(|value| !is_null(value))
                    .collect::<Vec<_>>();
                let mut child_path = path.clone();
                child_path.push(Part::Field(field));
                queue.push_back((child_path, children));
            }
        } else if values.iter().all(|value| kind(value) == b'[') {
            let mut children = Vec::new();
            for value in values {
                children.extend(array(value)?.into_iter().filter(|value| !is_null(value)));
            }
            let mut child_path = path;
            child_path.push(Part::Item);
            queue.push_back((child_path, children));
        } else if values
            .iter()
            .any(|value| matches!(kind(value), b'{' | b'['))
        {
            result.push(path);
        }
    }
    Ok(result)
}

/// Match the source's first-descendant replacement, not set normalization.
fn insert_path(paths: &mut Vec<Path>, path: Path) {
    if let Some(existing) = paths
        .iter_mut()
        .find(|existing| existing.starts_with(&path))
    {
        *existing = path;
    } else {
        paths.push(path);
    }
}

fn merge(left: Feature, right: Feature, path: &Path) -> Result<Feature, Path> {
    match (left, right) {
        (Feature::Null, other) | (other, Feature::Null) => Ok(other),
        (Feature::Integer, Feature::Float) | (Feature::Float, Feature::Integer) => {
            Ok(Feature::Float)
        }
        (Feature::List(left), Feature::List(right)) => {
            let mut child_path = path.clone();
            child_path.push(Part::Item);
            merge(*left, *right, &child_path).map(|feature| Feature::List(Box::new(feature)))
        }
        (Feature::Struct(mut left), Feature::Struct(right)) => {
            for (field, value) in right {
                let mut child_path = path.clone();
                child_path.push(Part::Field(field.clone()));
                let merged = merge(
                    left.remove(&field).unwrap_or(Feature::Null),
                    value,
                    &child_path,
                )?;
                left.insert(field, merged);
            }
            Ok(Feature::Struct(left))
        }
        (left, right) if left == right => Ok(left),
        _ => Err(path.clone()),
    }
}

fn infer(raw: &RawValue, path: &Path, encoding: &[Path]) -> Result<Feature, Path> {
    if is_null(raw) {
        return Ok(Feature::Null);
    }
    if encoding.contains(path) {
        return Ok(Feature::String);
    }
    match kind(raw) {
        b'{' => {
            let values = object(raw).map_err(|_| path.clone())?;
            let mut fields = BTreeMap::new();
            for (field, value) in values {
                let mut child_path = path.clone();
                child_path.push(Part::Field(field.clone()));
                fields.insert(field, infer(value, &child_path, encoding)?);
            }
            Ok(Feature::Struct(fields))
        }
        b'[' => {
            let mut child_path = path.clone();
            child_path.push(Part::Item);
            let mut shape = Feature::Null;
            for child in array(raw).map_err(|_| path.clone())? {
                shape = merge(shape, infer(child, &child_path, encoding)?, &child_path)?;
            }
            Ok(Feature::List(Box::new(shape)))
        }
        b'"' => Ok(Feature::String),
        b't' | b'f' => Ok(Feature::Bool),
        _ if !encoding.is_empty() => {
            use crate::agentx::hf_numeric::Number;
            match crate::agentx::hf_numeric::decode(raw.get()).map_err(|_| path.clone())? {
                Number::Null => Ok(Feature::Null),
                Number::Float(value) if !value.is_finite() => Ok(Feature::Null),
                Number::Float(_) => Ok(Feature::Float),
                Number::Unsigned(value) if value > i64::MAX as u64 => Ok(Feature::Float),
                _ => Ok(Feature::Integer),
            }
        }
        _ if raw.get().parse::<i64>().is_ok() => Ok(Feature::Integer),
        _ => Ok(Feature::Float),
    }
}

fn infer_batch(rows: &[&RawValue], encoding: &[Path]) -> Result<Feature, Path> {
    if rows.is_empty() {
        return Ok(Feature::Struct(BTreeMap::new()));
    }
    let mut shape = Feature::Null;
    for row in rows {
        shape = merge(shape, infer(row, &Vec::new(), encoding)?, &Vec::new())?;
    }
    Ok(shape)
}

/// `rows_validated` states that [`validate_ujson`] already accepted every row.
/// `validate_ujson` is a pure function of the row bytes, so re-running it over
/// the same rows cannot change the outcome; callers that just walked the rows
/// pass `true` to avoid a second full traversal.
fn prepare_batch(
    rows: &[&RawValue],
    encoding: &mut Vec<Path>,
    rows_validated: bool,
) -> Result<Feature, String> {
    loop {
        if !encoding.is_empty() {
            if !rows_validated {
                for row in rows {
                    validate_ujson(row)?;
                }
            }
            for (index, parent) in encoding.iter().enumerate() {
                if encoding[index + 1..]
                    .iter()
                    .any(|child| child.starts_with(parent))
                {
                    return Err(
                        "HF JSON encoding path descends through an encoded value".to_owned()
                    );
                }
            }
        }
        match infer_batch(rows, encoding) {
            Ok(shape) => return Ok(shape),
            Err(path) => {
                if path.is_empty() || encoding.contains(&path) {
                    return Err("HF JSON column type conflict could not be encoded".to_owned());
                }
                insert_path(encoding, path);
            }
        }
    }
}

pub(super) fn arrow_shape(rows: &[&RawValue]) -> Result<Feature, String> {
    infer_batch(rows, &[])
        .map_err(|_| "HF recovered table has incompatible column types".to_owned())
}

/// Returns whether [`validate_ujson`] accepted every row, so the caller can
/// tell [`plan_batch`] that the batch needs no second validation walk.
pub(super) fn scan_mixed_structs(
    rows: &[&RawValue],
    paths: &mut Vec<Path>,
) -> Result<bool, String> {
    if rows.iter().all(|row| validate_ujson(row).is_ok()) {
        paths.extend(mixed_struct_paths(rows)?);
        Ok(true)
    } else {
        Ok(false)
    }
}

pub(super) fn freeze(
    rows: &[&RawValue],
    allow_struct_scan: bool,
) -> Result<FrozenFeatures, String> {
    // `allow_struct_scan` short-circuits the validation walk; when it is off
    // the encoding stays empty, so `prepare_batch` would not validate anyway.
    let rows_validated = allow_struct_scan && rows.iter().all(|row| validate_ujson(row).is_ok());
    let mut paths = if rows_validated {
        mixed_struct_paths(rows)?
    } else {
        Vec::new()
    };
    let shape = prepare_batch(rows, &mut paths, rows_validated)?;
    Ok(FrozenFeatures {
        shape,
        json_paths: paths,
    })
}

pub(super) fn plan_batch(
    rows: &[&RawValue],
    encoding: &mut Vec<Path>,
    rows_validated: bool,
) -> Result<BatchPlan, String> {
    let shape = prepare_batch(rows, encoding, rows_validated)?;
    Ok(BatchPlan {
        encoding_paths: encoding.clone(),
        source_shape: shape,
        arrow_literals: super::arrow::Literals::new(),
    })
}

pub(super) fn validate_cast_shape(actual: &Feature, frozen: &Feature) -> Result<(), String> {
    match (actual, frozen) {
        (Feature::Null, _) => Ok(()),
        (Feature::Struct(actual), Feature::Struct(frozen)) => {
            for (field, shape) in actual {
                let target = frozen
                    .get(field)
                    .ok_or_else(|| format!("HF frozen struct does not contain field {field:?}"))?;
                validate_cast_shape(shape, target)?;
            }
            Ok(())
        }
        (Feature::List(actual), Feature::List(frozen)) => validate_cast_shape(actual, frozen),
        (left, right) if left == right => Ok(()),
        (_, Feature::Null) => Err("HF frozen null field cannot contain non-null values".to_owned()),
        (Feature::Struct(_) | Feature::List(_), _) | (_, Feature::Struct(_) | Feature::List(_)) => {
            Err("HF frozen feature has an incompatible container type".to_owned())
        }
        _ => Ok(()),
    }
}

pub(super) fn field_feature<'a>(frozen: &'a Feature, path: &[Part]) -> Option<&'a Feature> {
    if path.is_empty() {
        return Some(frozen);
    }
    match (&path[0], frozen) {
        (Part::Field(field), Feature::Struct(fields)) => {
            field_feature(fields.get(field)?, &path[1..])
        }
        (Part::Item, Feature::List(feature)) => field_feature(feature, &path[1..]),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insertion_replaces_only_the_first_descendant() {
        let parent = vec![Part::Field("requests".to_owned()), Part::Item];
        let mut first = parent.clone();
        first.push(Part::Field("t".to_owned()));
        let mut second = parent.clone();
        second.push(Part::Field("ttft".to_owned()));
        let mut paths = vec![first, second.clone()];
        insert_path(&mut paths, parent.clone());
        assert_eq!(paths, [parent, second]);
    }
}
