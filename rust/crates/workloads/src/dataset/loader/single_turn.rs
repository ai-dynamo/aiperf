// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The authored `single_turn` row and its two decoders.
//!
//! [`SingleTurnRow`] is the typed view of one canonical single-turn JSONL
//! record. It lives here, beside the other loader/composer row contracts
//! ([`super::RawPayloadRow`], [`super::MooncakeRow`]), because the paired
//! `single_turn` loader and composer live in `crate::dataset::loaders` and hand
//! the row across that module boundary through [`super::TypedRowPayload`].
//!
//! There are two decoders and they must agree:
//!
//! - [`SingleTurnRow::parse`] / [`SingleTurnRow::parse_ref`] decode from a
//!   `serde_json::Value`, which is the acceptance boundary the pinned oracle's
//!   pydantic validation established.
//! - [`SingleTurnRow::decode_streamed`] decodes a record's bytes directly,
//!   without materializing a `Value` tree, for the plain path a large corpus
//!   actually takes.
//!
//! The streaming decoder is deliberately conservative: it returns `None` for
//! every record whose acceptance rules it does not reproduce exactly — an
//! unknown key, the `type` literal, a media batch, a dispatch map, a non-object
//! top level, or any decode error — and the caller then takes the `Value` path.
//! A record it does accept contains only the scalar fields below, and for those
//! a streaming decode is the same decode `Value` performs: the same
//! `deserialize_with` lax scalars, the same `Option` null handling, and
//! last-value-wins for a repeated key (a `Value` map cannot hold a duplicate
//! key, so the `Value` path also keeps the last one).

use serde::Deserialize;
use serde_json::{Map, Value};

use super::{BorrowedKey, ValidatedSkip};
use crate::dataset::error::{DatasetError, Result};

/// Authored turn members, including the discriminator and token-ID alias.
pub(crate) const SINGLE_TURN_FIELDS: &[&str] = &[
    "type",
    "model",
    "endpoint",
    "streaming",
    "text",
    "texts",
    "image",
    "images",
    "image_uuids",
    "audio",
    "audios",
    "video",
    "videos",
    "timestamp",
    "delay",
    "role",
    "session_id",
    "output_length",
    "audio_duration_seconds",
    "raw_token_ids",
    "token_ids",
    "extra",
    "extra_headers",
    "request_parameters",
];

/// One named or unnamed authored media group.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct AuthoredGroup {
    /// Group name; empty for the unnamed single-group form.
    #[serde(default)]
    pub name: String,
    /// Group contents, in authored order.
    pub contents: Vec<String>,
    /// Cache UUIDs aligned 1:1 with `contents`.
    #[serde(default, rename = "uuids", alias = "image_uuids")]
    pub image_uuids: Option<Vec<String>>,
}

// Normalize during field decoding as well as row finalization: nested multi-turn
// rows deserialize directly and must retain the same cache-only image semantics.
fn deserialize_images<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<AuthoredBatch>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    fn present_contents<'de, D>(
        deserializer: D,
    ) -> std::result::Result<Option<Vec<String>>, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        Vec::<String>::deserialize(deserializer).map(Some)
    }

    #[derive(Deserialize)]
    struct ImageGroup {
        #[serde(default)]
        name: String,
        // An explicit null is still invalid; only omission has UUID semantics.
        #[serde(default, deserialize_with = "present_contents")]
        contents: Option<Vec<String>>,
        #[serde(default, rename = "uuids", alias = "image_uuids")]
        image_uuids: Option<Vec<String>>,
    }
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Images {
        Strings(Vec<String>),
        Groups(Vec<ImageGroup>),
    }

    match Option::<Images>::deserialize(deserializer)? {
        None => Ok(None),
        Some(Images::Strings(strings)) => Ok(Some(AuthoredBatch::Strings(strings))),
        Some(Images::Groups(groups)) => {
            let mut groups = groups
                .into_iter()
                .map(|group| {
                    let contents = match group.contents {
                        Some(contents) => contents,
                        None if group
                            .image_uuids
                            .as_ref()
                            .is_some_and(|ids| !ids.is_empty()) =>
                        {
                            Vec::new()
                        }
                        None => return Err(serde::de::Error::custom("missing field `contents`")),
                    };
                    Ok(AuthoredGroup {
                        name: group.name,
                        contents,
                        image_uuids: group.image_uuids,
                    })
                })
                .collect::<std::result::Result<Vec<_>, D::Error>>()?;
            normalize_image_groups(&mut groups).map_err(serde::de::Error::custom)?;
            Ok(Some(AuthoredBatch::Groups(groups)))
        }
    }
}

fn normalize_image_groups(groups: &mut [AuthoredGroup]) -> std::result::Result<(), String> {
    for group in groups {
        let Some(uuids) = &group.image_uuids else {
            continue;
        };
        if uuids.is_empty() {
            continue;
        }
        if group.contents.is_empty() {
            group.contents.resize(uuids.len(), String::new());
        }
        if uuids.len() != group.contents.len() {
            return Err(format!(
                "grouped image_uuids length ({}) must match contents length ({})",
                uuids.len(),
                group.contents.len()
            ));
        }
        if uuids.iter().any(String::is_empty) {
            return Err("grouped image_uuids must not contain empty strings".into());
        }
    }
    Ok(())
}

/// An authored plural media field: either bare strings or named groups.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(untagged)]
pub enum AuthoredBatch {
    /// `["a", "b"]`
    Strings(Vec<String>),
    /// `[{"name": "n", "contents": ["a"]}]`
    Groups(Vec<AuthoredGroup>),
}

/// One authored `single_turn` row.
///
/// Field names and defaults match the oracle's pydantic model; the
/// `deserialize_with` attributes reproduce its lax scalar coercion.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
pub struct SingleTurnRow {
    /// Authored per-row model override.
    #[serde(default)]
    pub model: Option<String>,
    /// Authored per-row endpoint override.
    #[serde(default)]
    pub endpoint: Option<String>,
    /// Authored per-row streaming override.
    #[serde(default)]
    pub streaming: Option<bool>,
    /// Singular text content.
    #[serde(default)]
    pub text: Option<String>,
    /// Plural text content.
    #[serde(default)]
    pub texts: Option<AuthoredBatch>,
    /// Singular image reference.
    #[serde(default)]
    pub image: Option<String>,
    /// Plural image references.
    #[serde(default, deserialize_with = "deserialize_images")]
    pub images: Option<AuthoredBatch>,
    /// Cache UUIDs aligned 1:1 with string-form `images`. Only supported
    /// when `images` is `AuthoredBatch::Strings`; for grouped batches, use
    /// per-group content directly. The singular `image` field is not
    /// supported. vLLM-extension only: opaque IDs that let the server reuse
    /// cached image embeddings across requests. See `Media::uuids`.
    #[serde(default)]
    pub image_uuids: Option<Vec<String>>,
    /// Singular audio reference.
    #[serde(default)]
    pub audio: Option<String>,
    /// Plural audio references.
    #[serde(default)]
    pub audios: Option<AuthoredBatch>,
    /// Singular video reference.
    #[serde(default)]
    pub video: Option<String>,
    /// Plural video references.
    #[serde(default)]
    pub videos: Option<AuthoredBatch>,
    /// Authored absolute timestamp in milliseconds.
    #[serde(
        default,
        deserialize_with = "crate::dataset::pydantic_lax::lax_option_f64"
    )]
    pub timestamp: Option<f64>,
    /// Authored inter-turn delay in milliseconds.
    #[serde(
        default,
        deserialize_with = "crate::dataset::pydantic_lax::lax_option_f64"
    )]
    pub delay: Option<f64>,
    /// Authored message role.
    #[serde(default)]
    pub role: Option<String>,
    /// Authored session identifier.
    #[serde(default)]
    pub session_id: Option<String>,
    /// Oracle-lax `int | None`, like the sibling
    /// timestamp/delay fields; the `gt=0` bound stays at row validation.
    #[serde(
        default,
        deserialize_with = "crate::dataset::pydantic_lax::lax_option_u32"
    )]
    pub output_length: Option<u32>,
    /// Self-reported duration of the single authored audio clip, in seconds.
    #[serde(
        default,
        deserialize_with = "crate::dataset::pydantic_lax::lax_option_plain_f64"
    )]
    pub audio_duration_seconds: Option<f64>,
    /// Authored exact input token ids (`token_ids` is the oracle alias).
    #[serde(default, alias = "token_ids")]
    pub raw_token_ids: Option<Vec<u32>>,
    /// Unrecognized row members retained for diagnostics at the load boundary.
    #[serde(skip)]
    pub(crate) ignored_fields: Vec<String>,
    /// Extra request-body fields.
    #[serde(default)]
    pub extra: Option<Map<String, Value>>,
    /// Extra request headers.
    #[serde(default)]
    pub extra_headers: Option<Map<String, Value>>,
    /// Extra request parameters.
    #[serde(default)]
    pub request_parameters: Option<Map<String, Value>>,
}

/// Positional JSON-array rows are refused, matching the pinned
/// oracle's pydantic boundary (`model_validate` requires a dict) and
/// mirroring the random_pool guard.
pub fn refuse_positional_row(
    value: &Value,
    origin: &impl std::fmt::Display,
    kind: &str,
) -> Result<()> {
    if !value.is_object() {
        return Err(DatasetError::Validation(format!(
            "{origin}: {kind} row must be a JSON object"
        )));
    }
    Ok(())
}

/// Positional named groups (arrays in place of `{name, contents}` objects)
/// are refused in all four plural media fields, mirroring the
/// random_pool guard.
pub fn refuse_positional_groups(
    value: &Value,
    origin: &impl std::fmt::Display,
    kind: &str,
) -> Result<()> {
    for field in ["texts", "images", "audios", "videos"] {
        if value
            .get(field)
            .and_then(Value::as_array)
            .is_some_and(|groups| {
                groups
                    .iter()
                    .any(|group| !group.is_string() && !group.is_object())
            })
        {
            return Err(DatasetError::Validation(format!(
                "{origin}: {kind} {field} entries must be strings or JSON objects"
            )));
        }
    }
    Ok(())
}

impl SingleTurnRow {
    /// Decode one owned row value.
    pub fn parse(value: Value, origin: &impl std::fmt::Display) -> Result<Self> {
        Self::check_shape(&value, origin)?;
        let ignored_fields = Self::ignored_field_names(&value);
        let mut row: Self = serde_json::from_value(value).map_err(|error| {
            DatasetError::Validation(format!("{origin}: invalid single_turn row: {error}"))
        })?;
        row.ignored_fields = ignored_fields;
        row.finish(origin)?;
        Ok(row)
    }

    /// [`Self::parse`] over a borrowed row value.
    ///
    /// The load pass validates every row and then hands the owned `Value` on to
    /// the composer, so it must not pay for a deep copy of the row just to
    /// type-check it: `Value::clone` on an object-backed row allocates a fresh
    /// map, every key, and every value, and the copy is discarded immediately.
    /// Deserializing from `&Value` yields the same row without that copy.
    pub fn parse_ref(value: &Value, origin: &impl std::fmt::Display) -> Result<Self> {
        Self::check_shape(value, origin)?;
        let ignored_fields = Self::ignored_field_names(value);
        let mut row: Self = Self::deserialize(value).map_err(|error| {
            DatasetError::Validation(format!("{origin}: invalid single_turn row: {error}"))
        })?;
        row.ignored_fields = ignored_fields;
        row.finish(origin)?;
        Ok(row)
    }

    // The fallback already has a Value tree; retain only unknown names before
    // the typed channel releases it. Known scalar JSONL rows bypass this path.
    fn ignored_field_names(value: &Value) -> Vec<String> {
        value
            .as_object()
            .into_iter()
            .flat_map(|object| object.keys())
            .filter(|key| !SINGLE_TURN_FIELDS.contains(&key.as_str()))
            .cloned()
            .collect()
    }

    /// Decode one framed record's bytes without materializing a `Value` tree.
    ///
    /// Returns `Ok` only for a record this decoder reproduces exactly: a JSON
    /// object whose keys are all scalar fields this row models. Every other
    /// record — an unknown key, `type`, a media batch, a dispatch map, a
    /// non-object top level, invalid UTF-8, or any decode error — returns
    /// `Err(StreamedDeferral)`, and the caller must decode it through
    /// [`Self::parse_ref`] so its acceptance rules and error text stay
    /// byte-identical to the `Value` path.
    ///
    /// The returned row has not run [`Self::finish`]; the caller runs it so a
    /// validation error is reported exactly as the `Value` path reports it.
    pub fn decode_streamed(line: &[u8]) -> std::result::Result<Self, StreamedDeferral> {
        let text = std::str::from_utf8(line).map_err(|_| StreamedDeferral)?;
        match serde_json::from_str::<StreamedRow>(text) {
            Ok(StreamedRow(result)) => result,
            Err(_) => Err(StreamedDeferral),
        }
    }

    /// Row-shape rules the oracle applies before the typed decode.
    pub fn check_shape(value: &Value, origin: &impl std::fmt::Display) -> Result<()> {
        super::refuse_mismatched_row_type(value, origin, "single_turn")?;
        refuse_positional_row(value, origin, "single_turn")?;
        refuse_positional_groups(value, origin, "single_turn")
    }

    /// Post-decode checks shared by the owned, borrowed, and streaming parses.
    pub fn finish(&mut self, origin: &impl std::fmt::Display) -> Result<()> {
        self.normalize_image_uuids(origin)?;
        self.validate(origin)?;
        Ok(())
    }

    /// Normalize UUID-only images and reject ambiguous UUID mappings.
    ///
    /// Ports Python's `SingleTurn.validate_image_uuids_alignment`.
    fn normalize_image_uuids(&mut self, origin: &impl std::fmt::Display) -> Result<()> {
        if let Some(AuthoredBatch::Groups(groups)) = &mut self.images {
            if self.image_uuids.is_some() {
                return Err(DatasetError::Validation(format!(
                    "{origin}: row-level image_uuids cannot be combined with grouped images"
                )));
            }
            return normalize_image_groups(groups)
                .map_err(|error| DatasetError::Validation(format!("{origin}: {error}")));
        }
        let Some(uuids) = &self.image_uuids else {
            return Ok(());
        };
        if self.image.is_some() {
            return Err(DatasetError::Validation(format!(
                "{origin}: image_uuids cannot be used with the singular image field"
            )));
        }
        // Grouped images returned above, so absent or empty images are filled
        // with one empty content per UUID.
        let images_len = match &self.images {
            Some(AuthoredBatch::Strings(contents)) if !contents.is_empty() => contents.len(),
            _ => {
                self.images = Some(AuthoredBatch::Strings(vec![String::new(); uuids.len()]));
                uuids.len()
            }
        };
        if uuids.len() != images_len {
            return Err(DatasetError::Validation(format!(
                "{origin}: image_uuids length ({}) must match images length ({})",
                uuids.len(),
                images_len
            )));
        }
        if uuids.iter().any(String::is_empty) {
            return Err(DatasetError::Validation(format!(
                "{origin}: image_uuids must not contain empty strings"
            )));
        }
        Ok(())
    }

    /// The oracle's row-level validation.
    pub fn validate(&self, origin: &impl std::fmt::Display) -> Result<()> {
        let extra_has_token_ids = self.extra.as_ref().is_some_and(|extra| {
            extra.contains_key("raw_token_ids") || extra.contains_key("token_ids")
        });
        // The oracle's model validator tests truthiness, not presence
        // (`validate_mutually_exclusive_fields`: `if self.text and
        // self.texts`, `if self.timestamp and self.delay`), so a falsy
        // operand — an empty string, an empty list, or a zero timing value —
        // suppresses the error. NaN is truthy, matching Python.
        for (singular, plural, names) in [
            (
                self.text.as_ref().is_some_and(|value| !value.is_empty()),
                batch_is_truthy(&self.texts),
                "text and texts",
            ),
            (
                self.image.as_ref().is_some_and(|value| !value.is_empty()),
                batch_is_truthy(&self.images),
                "image and images",
            ),
            (
                self.audio.as_ref().is_some_and(|value| !value.is_empty()),
                batch_is_truthy(&self.audios),
                "audio and audios",
            ),
            (
                self.video.as_ref().is_some_and(|value| !value.is_empty()),
                batch_is_truthy(&self.videos),
                "video and videos",
            ),
        ] {
            if singular && plural {
                return Err(DatasetError::Validation(format!(
                    "{origin}: {names} cannot be set together"
                )));
            }
        }
        if self.timestamp.is_some_and(|value| value != 0.0)
            && self.delay.is_some_and(|value| value != 0.0)
        {
            return Err(DatasetError::Validation(format!(
                "{origin}: timestamp and delay cannot be set together"
            )));
        }
        if self.output_length == Some(0) {
            return Err(DatasetError::Validation(format!(
                "{origin}: output_length must be greater than zero"
            )));
        }
        if self
            .audio_duration_seconds
            .is_some_and(|duration| !duration.is_finite())
        {
            return Err(DatasetError::Validation(format!(
                "{origin}: audio_duration_seconds must be finite"
            )));
        }
        if self
            .audio_duration_seconds
            .is_some_and(|duration| duration <= 0.0)
        {
            return Err(DatasetError::Validation(format!(
                "{origin}: audio_duration_seconds must be greater than zero"
            )));
        }
        if self.raw_token_ids.as_ref().is_some_and(Vec::is_empty) {
            return Err(DatasetError::Validation(format!(
                "{origin}: raw_token_ids must be a non-empty list of unsigned 32-bit integers"
            )));
        }
        for (field, value) in [("model", &self.model), ("endpoint", &self.endpoint)] {
            if value.as_ref().is_some_and(|value| value.trim().is_empty()) {
                return Err(DatasetError::Validation(format!(
                    "{origin}: {field} must be non-empty when configured"
                )));
            }
        }
        for (field, values) in [
            ("extra_headers", self.extra_headers.as_ref()),
            ("request_parameters", self.request_parameters.as_ref()),
        ] {
            if values.is_some_and(|values| values.values().any(|value| !value.is_string())) {
                return Err(DatasetError::Validation(format!(
                    "{origin}: {field} values must be strings"
                )));
            }
        }
        if self
            .delay
            .is_some_and(|delay| !delay.is_finite() || delay < 0.0)
        {
            return Err(DatasetError::Validation(format!(
                "{origin}: delay must be finite and non-negative"
            )));
        }
        if self
            .timestamp
            .is_some_and(|timestamp| !timestamp.is_finite())
        {
            return Err(DatasetError::Validation(format!(
                "{origin}: timestamp must be finite"
            )));
        }
        let has_image_uuid_refs = self
            .image_uuids
            .as_ref()
            .is_some_and(|uuids| !uuids.is_empty())
            || matches!(&self.images, Some(AuthoredBatch::Groups(groups)) if groups.iter().any(|group| group.image_uuids.as_ref().is_some_and(|uuids| !uuids.is_empty())));
        let populated = [
            self.raw_token_ids.is_some(),
            extra_has_token_ids,
            self.text.as_ref().is_some_and(|value| !value.is_empty()),
            batch_has_content(self.texts.as_ref()),
            self.image.as_ref().is_some_and(|value| !value.is_empty()),
            batch_has_content(self.images.as_ref()),
            self.audio.as_ref().is_some_and(|value| !value.is_empty()),
            batch_has_content(self.audios.as_ref()),
            self.video.as_ref().is_some_and(|value| !value.is_empty()),
            batch_has_content(self.videos.as_ref()),
            has_image_uuid_refs,
        ]
        .into_iter()
        .any(|value| value);
        if self.raw_token_ids.is_some()
            && [
                self.text.as_ref().is_some_and(|value| !value.is_empty()),
                batch_has_content(self.texts.as_ref()),
                self.image.as_ref().is_some_and(|value| !value.is_empty()),
                batch_has_content(self.images.as_ref()),
                self.audio.as_ref().is_some_and(|value| !value.is_empty()),
                batch_has_content(self.audios.as_ref()),
                self.video.as_ref().is_some_and(|value| !value.is_empty()),
                batch_has_content(self.videos.as_ref()),
                has_image_uuid_refs,
            ]
            .into_iter()
            .any(|value| value)
        {
            return Err(DatasetError::Validation(format!(
                "{origin}: raw_token_ids cannot be combined with text or media fields"
            )));
        }
        if extra_has_token_ids
            && [
                self.text.as_ref().is_some_and(|value| !value.is_empty()),
                batch_has_content(self.texts.as_ref()),
                self.image.as_ref().is_some_and(|value| !value.is_empty()),
                batch_has_content(self.images.as_ref()),
                self.audio.as_ref().is_some_and(|value| !value.is_empty()),
                batch_has_content(self.audios.as_ref()),
                self.video.as_ref().is_some_and(|value| !value.is_empty()),
                batch_has_content(self.videos.as_ref()),
                has_image_uuid_refs,
            ]
            .into_iter()
            .any(|value| value)
        {
            return Err(DatasetError::Validation(format!(
                "{origin}: extra token_ids cannot be combined with text or media fields"
            )));
        }
        if self.audio_duration_seconds.is_some() {
            // The oracle counts every string in `audios`, including an empty
            // string, but counts a group's actual `contents` entries. An empty
            // first group therefore does not hide a later single clip.
            let mut clip_count =
                usize::from(self.audio.as_ref().is_some_and(|audio| !audio.is_empty()));
            if let Some(audios) = &self.audios {
                clip_count += match audios {
                    AuthoredBatch::Strings(values) => values.len(),
                    AuthoredBatch::Groups(groups) => groups
                        .iter()
                        .map(|group| group.contents.len())
                        .sum::<usize>(),
                };
            }
            // Native deliberately rejects all-empty modality content below.
            // Use the oracle's truthiness here as well so an explicitly present
            // empty audio group still gets the new field's more useful error.
            let oracle_has_modality = self.text.as_ref().is_some_and(|v| !v.is_empty())
                || batch_is_truthy(&self.texts)
                || self.image.as_ref().is_some_and(|v| !v.is_empty())
                || batch_is_truthy(&self.images)
                || self.audio.as_ref().is_some_and(|v| !v.is_empty())
                || batch_is_truthy(&self.audios)
                || self.video.as_ref().is_some_and(|v| !v.is_empty())
                || batch_is_truthy(&self.videos);
            if clip_count == 0 && (populated || oracle_has_modality) {
                return Err(DatasetError::Validation(format!(
                    "{origin}: audio_duration_seconds requires audio or audios to be set"
                )));
            }
            if clip_count > 1 {
                return Err(DatasetError::Validation(format!(
                    "{origin}: audio_duration_seconds describes a single audio clip, but \
                     {clip_count} were given. Only the first is sent, so the duration would not \
                     match the request. Split these into one entry per clip."
                )));
            }
        }
        if !populated {
            return Err(DatasetError::Validation(format!(
                "{origin}: at least one modality must be provided"
            )));
        }
        Ok(())
    }
}

/// Whether any authored content in `batch` is non-empty.
pub fn batch_has_content(batch: Option<&AuthoredBatch>) -> bool {
    match batch {
        Some(AuthoredBatch::Strings(values)) => values.iter().any(|value| !value.is_empty()),
        Some(AuthoredBatch::Groups(groups)) => groups
            .iter()
            .any(|group| group.contents.iter().any(|value| !value.is_empty())),
        None => false,
    }
}

/// Python truthiness for an optional plural field: a present batch is truthy
/// when its list is non-empty, regardless of item contents (`[""]` is truthy
/// upstream, `[]` is falsy).
pub fn batch_is_truthy(batch: &Option<AuthoredBatch>) -> bool {
    match batch {
        Some(AuthoredBatch::Strings(values)) => !values.is_empty(),
        Some(AuthoredBatch::Groups(groups)) => !groups.is_empty(),
        None => false,
    }
}

/// Why the streaming decode deferred a record to the `Value` path.
///
/// A record is deferred when it carries a field whose `Value` acceptance rules
/// the streaming decode does not reproduce, or when it cannot be decoded at
/// all. Both cases mean "decode this record through `Value`", so the reason
/// carries no data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamedDeferral;

/// The streaming decode's result, as the visitor returns it.
///
/// A newtype over `Result` rather than an enum with a `Typed` and a `Value`
/// arm: the row is large and the deferral is empty, so an enum would either
/// trip `clippy::large_enum_variant` or force a `Box` allocation on every
/// decoded row — the one cost this fast path exists to avoid.
struct StreamedRow(std::result::Result<SingleTurnRow, StreamedDeferral>);

impl<'de> Deserialize<'de> for StreamedRow {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        deserializer.deserialize_map(StreamedRowVisitor)
    }
}

/// Streaming counterpart of the derived `SingleTurnRow` decode.
///
/// Every field it accepts is decoded with the same type and the same
/// `deserialize_with` function the derived decode uses, so the two agree for a
/// record made only of these fields. Any other key — including the ones the
/// derived decode would accept — defers instead of guessing, and the caller
/// re-decodes the record through `Value`.
struct StreamedRowVisitor;

impl<'de> serde::de::Visitor<'de> for StreamedRowVisitor {
    type Value = StreamedRow;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a single_turn row object")
    }

    fn visit_map<A: serde::de::MapAccess<'de>>(
        self,
        mut map: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        let mut row = SingleTurnRow::default();
        let mut needs_value = false;
        while let Some(key) = map.next_key::<BorrowedKey<'de>>()? {
            match key.as_str() {
                "model" => row.model = map.next_value()?,
                "endpoint" => row.endpoint = map.next_value()?,
                "streaming" => row.streaming = map.next_value()?,
                "text" => row.text = map.next_value()?,
                "image" => row.image = map.next_value()?,
                "image_uuids" => row.image_uuids = map.next_value()?,
                "audio" => row.audio = map.next_value()?,
                "video" => row.video = map.next_value()?,
                "timestamp" => row.timestamp = map.next_value::<LaxOptionF64>()?.0,
                "delay" => row.delay = map.next_value::<LaxOptionF64>()?.0,
                "role" => row.role = map.next_value()?,
                "session_id" => row.session_id = map.next_value()?,
                "output_length" => row.output_length = map.next_value::<LaxOptionU32>()?.0,
                "audio_duration_seconds" => {
                    row.audio_duration_seconds = map.next_value::<LaxOptionPlainF64>()?.0
                }
                "raw_token_ids" | "token_ids" => row.raw_token_ids = map.next_value()?,
                // `type`, the four media batches, and the three dispatch maps
                // have acceptance rules (row-type literal, positional-group
                // refusal, untagged batch decoding, string-valued map checks)
                // that this streaming visitor does not reproduce, and an
                // unknown key has no rule here at all. Consume the value with
                // `Value`-equivalent validation and hand the whole record to
                // the `Value` path.
                _ => {
                    map.next_value::<ValidatedSkip>()?;
                    needs_value = true;
                }
            }
        }
        Ok(StreamedRow(if needs_value {
            Err(StreamedDeferral)
        } else {
            Ok(row)
        }))
    }
}

/// [`crate::dataset::pydantic_lax::lax_option_f64`] as a type, for `MapAccess::next_value`.
struct LaxOptionF64(Option<f64>);

impl<'de> Deserialize<'de> for LaxOptionF64 {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        Ok(Self(crate::dataset::pydantic_lax::lax_option_f64(
            deserializer,
        )?))
    }
}

/// [`crate::dataset::pydantic_lax::lax_option_plain_f64`] as a type, for `MapAccess::next_value`.
struct LaxOptionPlainF64(Option<f64>);

impl<'de> Deserialize<'de> for LaxOptionPlainF64 {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        Ok(Self(crate::dataset::pydantic_lax::lax_option_plain_f64(
            deserializer,
        )?))
    }
}

/// [`crate::dataset::pydantic_lax::lax_option_u32`] as a type, for `MapAccess::next_value`.
struct LaxOptionU32(Option<u32>);

impl<'de> Deserialize<'de> for LaxOptionU32 {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        Ok(Self(crate::dataset::pydantic_lax::lax_option_u32(
            deserializer,
        )?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn authored_names_match_serde_fields_and_aliases() {
        // The shape check admits this discriminator before typed decoding.
        crate::dataset::loader::assert_authored_fields_match_serde::<SingleTurnRow>(
            SINGLE_TURN_FIELDS,
            &["type"],
        );
    }

    #[test]
    fn value_fallback_retains_only_unknown_names() {
        let value = serde_json::json!({
            "type": "single_turn", "texts": ["hello"],
            "extra": {"vendor": {"anything": true}},
            "zeta": {"nested": [1, 2, 3]}, "alpha": false,
        });
        let owned = SingleTurnRow::parse(value.clone(), &"row").unwrap();
        let borrowed = SingleTurnRow::parse_ref(&value, &"row").unwrap();
        assert_eq!(owned, borrowed);
        assert_eq!(owned.ignored_fields, ["zeta", "alpha"]);
        assert!(SingleTurnRow::decode_streamed(value.to_string().as_bytes()).is_err());
        let scalar = SingleTurnRow::decode_streamed(br#"{"text":"hello"}"#).unwrap();
        assert!(scalar.ignored_fields.is_empty());
    }

    /// The `Value` path's result for one record, with the same origin.
    fn value_path(line: &str) -> Result<SingleTurnRow> {
        let value: Value = serde_json::from_str(line).expect("fixture is valid JSON");
        SingleTurnRow::parse_ref(&value, &"row")
    }

    /// The streaming path's result, or `None` when it defers to `Value`.
    fn streamed(line: &str) -> Option<Result<SingleTurnRow>> {
        let mut row = SingleTurnRow::decode_streamed(line.as_bytes()).ok()?;
        Some(row.finish(&"row").map(|()| row))
    }

    /// Every modeled field decodes to exactly what the `Value` decode produces.
    ///
    /// If the streaming visitor ever diverged — a field decoded with a
    /// different type or a different lax coercion — this fails on the field's
    /// own row, so the fast path cannot quietly narrow behaviour. A row that is
    /// valid JSON but fails row validation must fail with the same message on
    /// both paths, so the comparison covers errors as well as rows.
    #[test]
    fn streamed_decode_matches_the_value_decode_for_every_modeled_field() {
        for line in [
            r#"{"session_id":"s","text":"t","output_length":8,"timestamp":1.5}"#,
            r#"{"text":"only text"}"#,
            r#"{"model":"m","endpoint":"/v1/x","streaming":true,"text":"t"}"#,
            r#"{"image":"img.png","text":"t"}"#,
            r#"{"image_uuids":["u"],"text":"t"}"#,
            r#"{"audio":"a.wav","text":"t"}"#,
            r#"{"audio":"a.wav","audio_duration_seconds":"10.5"}"#,
            r#"{"audio":"a.wav","audio_duration_seconds":"nan"}"#,
            r#"{"video":"v.mp4","text":"t"}"#,
            r#"{"delay":2.5,"text":"t"}"#,
            r#"{"role":"system","text":"t"}"#,
            r#"{"output_length":"16","text":"t"}"#,
            r#"{"output_length":16.0,"text":"t"}"#,
            r#"{"timestamp":"3","text":"t"}"#,
            r#"{"raw_token_ids":[1,2,3]}"#,
            r#"{"token_ids":[1,2,3]}"#,
            r#"{"text":null,"output_length":null,"timestamp":null}"#,
            r#"{"text":"t","timestamp":0}"#,
            r#"{"text":"t","output_length":0}"#,
        ] {
            let streamed =
                streamed(line).unwrap_or_else(|| panic!("{line} must take the streaming path"));
            let value = value_path(line);
            match (streamed, value) {
                (Ok(streamed), Ok(value)) => assert_eq!(streamed, value, "{line}"),
                (Err(streamed), Err(value)) => {
                    assert_eq!(streamed.to_string(), value.to_string(), "{line}");
                }
                (streamed, value) => panic!(
                    "{line}: streaming={} value={}",
                    streamed.is_ok(),
                    value.is_ok()
                ),
            }
        }
    }

    #[test]
    fn grouped_image_uuids_and_empty_contents_normalize_to_cache_references() {
        // Each line names the content its normalized group (if any) keeps.
        for (line, expected_content) in [
            (
                r#"{"images":[{"contents":["cached.png"],"uuids":["u"]}]}"#,
                "cached.png",
            ),
            (r#"{"images":[{"uuids":["u"]}]}"#, ""),
            (r#"{"images":[{"contents":[],"uuids":["u"]}]}"#, ""),
            (r#"{"images":[],"image_uuids":["u"]}"#, ""),
        ] {
            let row = value_path(line)
                .unwrap_or_else(|error| panic!("{line} must normalize cache references: {error}"));
            let expected_uuids = Some(vec!["u".to_owned()]);
            match row.images {
                Some(AuthoredBatch::Groups(groups)) => {
                    assert_eq!(groups.len(), 1, "{line}");
                    assert_eq!(groups[0].contents, vec![expected_content], "{line}");
                    assert_eq!(groups[0].image_uuids, expected_uuids, "{line}");
                }
                Some(AuthoredBatch::Strings(contents)) => {
                    assert_eq!(contents, vec![expected_content], "{line}");
                    assert_eq!(row.image_uuids, expected_uuids, "{line}");
                }
                None => panic!("{line} must retain its image cache reference"),
            }
        }
    }

    #[test]
    fn nested_image_groups_normalize_and_validate_during_deserialization() {
        let row: SingleTurnRow = serde_json::from_str(
            r#"{"images":[{"uuids":["u"]},{"contents":["kept.png"],"uuids":[]}]}"#,
        )
        .expect("nested turns deserialize directly without calling finish");
        let Some(AuthoredBatch::Groups(groups)) = row.images else {
            panic!("image groups must be retained");
        };
        assert_eq!(groups[0].contents, [""]);
        assert_eq!(groups[0].image_uuids, Some(vec!["u".to_owned()]));
        assert_eq!(groups[1].contents, ["kept.png"]);
        for line in [
            r#"{"images":[{"contents":["x"],"uuids":["u","v"]}]}"#,
            r#"{"images":[{"uuids":[""]}]}"#,
        ] {
            assert!(
                serde_json::from_str::<SingleTurnRow>(line).is_err(),
                "{line}"
            );
        }
    }

    #[test]
    fn missing_group_contents_are_only_legal_for_image_uuid_references() {
        for field in ["texts", "images", "audios", "videos"] {
            for group in [
                serde_json::json!({"name":"missing"}),
                serde_json::json!({"name":"empty-ids", "uuids":[]}),
                serde_json::json!({"name":"null", "contents":null, "uuids":["u"]}),
            ] {
                let row = serde_json::json!({"text":"ok", field:[group]});
                assert!(SingleTurnRow::parse_ref(&row, &"fixture").is_err(), "{row}");
                assert!(
                    serde_json::from_value::<SingleTurnRow>(row.clone()).is_err(),
                    "{row}"
                );
            }
            let row = serde_json::json!({"text":"ok", field:[{"name":"cached", "uuids":["u"]}]});
            let parsed = SingleTurnRow::parse_ref(&row, &"fixture");
            let nested = serde_json::from_value::<SingleTurnRow>(row.clone());
            assert_eq!(parsed.is_ok(), field == "images", "{row}");
            assert_eq!(nested.is_ok(), field == "images", "{row}");
        }
    }

    #[test]
    fn audio_duration_defaults_to_none_and_accepts_one_clip() {
        assert_eq!(
            value_path(r#"{"text":"hello"}"#)
                .expect("duration is optional")
                .audio_duration_seconds,
            None
        );
        assert_eq!(
            value_path(r#"{"audio":"a.wav","audio_duration_seconds":null}"#)
                .expect("an explicit null is also absent")
                .audio_duration_seconds,
            None
        );
        for (line, expected) in [
            (r#"{"audio":"a.wav","audio_duration_seconds":30}"#, 30.0),
            (r#"{"audios":["a.wav"],"audio_duration_seconds":30}"#, 30.0),
            (
                r#"{"audios":[{"name":"clip","contents":["a.wav"]}],"audio_duration_seconds":12.5}"#,
                12.5,
            ),
            (
                r#"{"audios":[{"name":"empty","contents":[]},{"name":"clip","contents":["a.wav"]}],"audio_duration_seconds":7.5}"#,
                7.5,
            ),
            (r#"{"audio":"a.wav","audio_duration_seconds":"2.5"}"#, 2.5),
            (r#"{"audio":"a.wav","audio_duration_seconds":"1_5"}"#, 15.0),
        ] {
            assert_eq!(
                value_path(line)
                    .unwrap_or_else(|error| panic!("{line} must be accepted: {error}"))
                    .audio_duration_seconds,
                Some(expected),
                "{line}"
            );
        }
    }

    #[test]
    fn audio_duration_rejects_non_positive_and_non_finite_values() {
        for (literal, expected) in [
            ("0", "greater than zero"),
            ("-1", "greater than zero"),
            (r#""inf""#, "must be finite"),
            (r#""-Inf""#, "must be finite"),
            (r#""NaN""#, "must be finite"),
            (r#"" 1_5 ""#, "unable to parse string as a number"),
            (r#""1_5 ""#, "unable to parse string as a number"),
        ] {
            let line = format!(r#"{{"audio":"a.wav","audio_duration_seconds":{literal}}}"#);
            let error = value_path(&line).expect_err("invalid duration must be rejected");
            assert!(
                error.to_string().contains(expected),
                "{line}: {error} must contain {expected:?}"
            );
        }
    }

    #[test]
    fn audio_duration_requires_exactly_one_clip() {
        for (line, expected) in [
            (
                r#"{"audios":["a.wav","b.wav"],"audio_duration_seconds":45}"#,
                "single audio clip, but 2 were given",
            ),
            (
                r#"{"audios":[{"name":"batch","contents":["a.wav","b.wav"]}],"audio_duration_seconds":45}"#,
                "single audio clip, but 2 were given",
            ),
            (
                r#"{"text":"hello","audio_duration_seconds":30}"#,
                "audio_duration_seconds requires audio or audios to be set",
            ),
            (
                r#"{"audios":[{"name":"empty","contents":[]}],"audio_duration_seconds":30}"#,
                "audio_duration_seconds requires audio or audios to be set",
            ),
        ] {
            let error = value_path(line).expect_err("ambiguous duration must be rejected");
            assert!(
                error.to_string().contains(expected),
                "{line}: {error} must contain {expected:?}"
            );
        }
        for line in [
            r#"{"audio_duration_seconds":30}"#,
            r#"{"audios":[],"audio_duration_seconds":30}"#,
        ] {
            let error = value_path(line).expect_err("a modality is still required");
            assert!(
                error.to_string().contains("at least one modality"),
                "{line}: {error}"
            );
        }
    }

    /// A repeated key keeps the last value, which is what a `Value` map does.
    #[test]
    fn streamed_decode_keeps_the_last_repeated_value() {
        let line = r#"{"text":"first","text":"second","output_length":1,"output_length":2}"#;
        let streamed = streamed(line).expect("plain fields").expect("valid");
        let value = value_path(line).expect("valid");
        assert_eq!(streamed.text.as_deref(), Some("second"));
        assert_eq!(streamed.output_length, Some(2));
        assert_eq!(streamed, value);
    }

    /// The streaming path accepts escaped member names without deferring.
    ///
    /// `BorrowedKey` owns an escaped key, including escaped `text` and
    /// `session_id` spellings, and borrows unescaped keys.
    #[test]
    fn streamed_decode_accepts_escaped_member_names() {
        let line = r#"{"\u0074ext":"t","session_\u0069d":"s"}"#;
        let row = streamed(line)
            .expect("an escaped key must not defer")
            .expect("the row decodes");
        assert_eq!(row.text.as_deref(), Some("t"));
        assert_eq!(row.session_id.as_deref(), Some("s"));
        assert_eq!(
            value_path(line)
                .expect("the Value path accepts the same row")
                .text
                .as_deref(),
            Some("t")
        );

        let plain: BorrowedKey<'_> =
            serde_json::from_str(r#""text""#).expect("a plain key decodes");
        assert!(plain.is_borrowed(), "an unescaped key must still borrow");
        let escaped: BorrowedKey<'_> =
            serde_json::from_str(r#""te\u0078t""#).expect("an escaped key decodes");
        assert!(!escaped.is_borrowed(), "an escaped key must be owned");
        assert_eq!(escaped.as_str(), "text");
    }

    /// Records whose acceptance rules the streaming decode does not reproduce
    /// must defer to the `Value` path rather than guess.
    ///
    /// This is the mutant guard for the fast path: if a field were added to the
    /// visitor without its `Value` acceptance rule, the record would stop
    /// deferring and this test would fail.
    #[test]
    fn streamed_decode_defers_every_record_it_does_not_reproduce() {
        for line in [
            r#"{"type":"single_turn","text":"t"}"#,
            r#"{"type":"multi_turn","text":"t"}"#,
            r#"{"texts":["a","b"]}"#,
            r#"{"texts":[{"name":"n","contents":["a"]}]}"#,
            r#"{"images":["i.png"]}"#,
            r#"{"audios":["a.wav"]}"#,
            r#"{"videos":["v.mp4"]}"#,
            r#"{"extra":{"a":1},"text":"t"}"#,
            r#"{"extra_headers":{"a":"b"},"text":"t"}"#,
            r#"{"request_parameters":{"a":"b"},"text":"t"}"#,
            r#"{"unknown_field":1,"text":"t"}"#,
            r#"{"unknown_field":"\u0000","text":"t"}"#,
            r#"{"audio":"a.wav","audio_duration_seconds":" 1_5 "}"#,
            r#"{"audio":"a.wav","audio_duration_seconds":"1_5 "}"#,
            r#"[]"#,
            r#""text""#,
            r#"null"#,
            r#"{"text":"t""#,
            r#"{"text":"t"} trailing"#,
        ] {
            assert!(
                streamed(line).is_none(),
                "{line} must defer to the Value path"
            );
        }
        assert!(
            SingleTurnRow::decode_streamed(b"{\"text\":\"\xff\"}").is_err(),
            "a record that is not valid UTF-8 must defer to the Value path"
        );
    }

    /// The deferring records still produce the acceptance and error text the
    /// loader has always reported, because the loader hands them to the
    /// `Value` path unchanged.
    #[test]
    fn deferred_records_keep_the_value_path_outcome() {
        for (line, expected) in [
            (r#"{"type":"multi_turn","text":"t"}"#, "incompatible"),
            (
                r#"{"texts":[[1]]}"#,
                "single_turn texts entries must be strings or JSON objects",
            ),
            (r#"[]"#, "single_turn row must be a JSON object"),
            (r#"{"unknown_field":1}"#, "at least one modality"),
            (
                r#"{"audio":"a.wav","audio_duration_seconds":" 1_5 "}"#,
                "unable to parse string as a number",
            ),
            (
                r#"{"audio":"a.wav","audio_duration_seconds":"1_5 "}"#,
                "unable to parse string as a number",
            ),
        ] {
            assert!(streamed(line).is_none(), "{line} must defer");
            let error = value_path(line).expect_err("fixture must be rejected");
            assert!(
                error.to_string().contains(expected),
                "{line}: {error} must contain {expected:?}"
            );
        }
        // An unknown field is accepted, exactly as the `Value` reader accepted
        // it; the deferral is about reproducing that acceptance, not rejecting.
        assert!(streamed(r#"{"unknown_field":1,"text":"t"}"#).is_none());
        assert_eq!(
            value_path(r#"{"unknown_field":1,"text":"t"}"#)
                .expect("unknown fields are accepted")
                .text
                .as_deref(),
            Some("t")
        );
    }
}
