// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Generates both public-dataset catalogs from the ONE hand-edited manifest,
//! the public-datasets v1 `catalog.yaml` manifest:
//!
//! - `native` prints the embedded `public_datasets.yaml` resource, the
//!   catalog embedded into the native binary and deserialized into
//!   `aiperf_core::config::model::public_catalog::PublicMeta`.
//! - `oracle` prints the `public_dataset_loader` registry block of the pinned
//!   Python oracle's plugin registry manifest, byte-compared in CI
//!   against the checked-in `oracle-registry-snapshot.yaml` next to the
//!   manifest.
//!
//! The manifest is validated fail-closed before anything is emitted: schema
//! version, duplicate keys, normalized entry names (the native catalog's
//! startup invariant), exactly-once section and oracle-order coverage, and
//! shared-key coordinate equality (`hf_dataset_name`/`hf_split`/`hf_subset`
//! against the native `source`). After committing manifest changes, run
//! `make generate-public-dataset-catalogs` and commit the result;
//! `make check-public-dataset-catalogs` verifies freshness without writing.

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use serde::de::{self, MapAccess, Visitor};

const SCHEMA: &str = "aiperf.public-datasets/v1";
const DEFAULT_MANIFEST: &str = "contracts/public-datasets/v1/catalog.yaml";

/// Header of the generated native catalog, including the generated-file
/// marker (the one intentional addition over a hand-maintained
/// file) and the two blank lines before the first section header.
const NATIVE_HEADER: &str = r#"# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# =============================================================================
# AIPerf public-dataset catalog
# =============================================================================
#
# GENERATED FILE — do not edit. Source of truth:
# contracts/public-datasets/v1/catalog.yaml; regenerate with
# `make generate-public-dataset-catalogs` (CI checks freshness).
#
# Curated `--public-dataset <name>` shortcuts over the native dataset loaders.
# Each entry is pure data (no code) deserialized into `PublicMeta`
# (crates/core/src/config/model/public_catalog.rs); an arbitrary dataset not
# listed here can still be benchmarked directly with `--hf-dataset <id>`.
#
# Fields per entry:
#   format         registered loader id (see register_builtin_formats), or a
#                  graph-input format id resolved by engine/graph_input.rs
#   source         {type: hugging_face, dataset, subset, split[, revision]},
#                  {type: hugging_face_file, dataset, path_template[, revision]}
#                  (one repository file; --hf-subset fills `{subset}`),
#                  or {type: url, url}
#   options        loader-specific options (e.g. prompt_column, conversation_column)
#   streaming      true caps rows at the request count; false loads the full split
#   entries_first  true prefers --num-dataset-entries for the row cap
#   has_timing     true when the loader's records always carry timing data
#                  (Python AIPerf's has_timing_data); gates fixed_schedule phases
#                  at config resolution. Absent means false.
#   session_planned  true when the loader plans its own selection per session
#                  from a manifest (h_cua_perf): no max_conversations or row
#                  cap is derived for it. Absent means false.
#   end_conversation_on_truncation  true when the loader's default for the
#                  dataset's end_conversation_on_truncation option is on
#                  (Python AIPerf's loader metadata of the same name). Absent
#                  means false.
#   full_pass_by_default  true when the loader defaults to one full pass over
#                  every conversation when the user authors no stop condition
#                  (Python AIPerf's loader metadata of the same name); the CLI
#                  resolves the implicit bound to `sessions: all` for these.
#                  Absent means false.
# =============================================================================


"#;

/// A YAML mapping deserialized as ordered pairs so emission preserves document
/// order and duplicate keys fail closed at parse time instead of being
/// silently collapsed (serde_yaml's `Mapping` would keep only the last).
struct OrderedMap<T>(Vec<(String, T)>);

impl<T> OrderedMap<T> {
    fn get(&self, key: &str) -> Option<&T> {
        self.0.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }
}

impl<'de, T: Deserialize<'de>> Deserialize<'de> for OrderedMap<T> {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct PairVisitor<T>(std::marker::PhantomData<T>);
        impl<'de, T: Deserialize<'de>> Visitor<'de> for PairVisitor<T> {
            type Value = OrderedMap<T>;

            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("a mapping with unique keys")
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut out = Vec::new();
                while let Some((key, value)) = map.next_entry::<String, T>()? {
                    if out
                        .iter()
                        .any(|(existing, _): &(String, T)| *existing == key)
                    {
                        return Err(de::Error::custom(format!("duplicate key `{key}`")));
                    }
                    out.push((key, value));
                }
                Ok(OrderedMap(out))
            }
        }
        deserializer.deserialize_map(PairVisitor(std::marker::PhantomData))
    }
}

/// One oracle `metadata` scalar. The pinned registry uses only strings,
/// booleans, and integers; anything else is a manifest authoring error.
enum MetaValue {
    Text(String),
    Bool(bool),
    Int(i64),
}

impl<'de> Deserialize<'de> for MetaValue {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        match serde_yaml::Value::deserialize(deserializer)? {
            serde_yaml::Value::String(text) => Ok(Self::Text(text)),
            serde_yaml::Value::Bool(flag) => Ok(Self::Bool(flag)),
            serde_yaml::Value::Number(number) => match number.as_i64() {
                Some(value) => Ok(Self::Int(value)),
                None => Err(de::Error::custom(
                    "oracle metadata numbers must be integers",
                )),
            },
            other => Err(de::Error::custom(format!(
                "oracle metadata values must be strings, booleans, or integers, got {other:?}"
            ))),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    schema: String,
    oracle: OracleSpec,
    sections: Vec<Section>,
    entries: OrderedMap<Entry>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OracleSpec {
    pin: String,
    order: Vec<String>,
    #[serde(default)]
    banners: Vec<Banner>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Banner {
    before: String,
    lines: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Section {
    header: Vec<String>,
    keys: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    #[serde(default)]
    comment: Vec<String>,
    #[serde(default)]
    leading_comment: Vec<String>,
    /// `false` marks an oracle-only entry (`weka_hf`); absent means native.
    native: Option<bool>,
    /// `true` packs the entry against the previous one (no blank separator),
    /// the SPEED-Bench throughput matrix's house style. Absent means false.
    packed: Option<bool>,
    format: Option<String>,
    source: Option<Source>,
    options: Option<OrderedMap<String>>,
    streaming: Option<bool>,
    entries_first: Option<bool>,
    has_timing: Option<bool>,
    /// `true` marks a loader that plans its own selection (per session, from
    /// a manifest): no `max_conversations` or row cap may be derived for it
    /// (`PublicMeta::session_planned`). Absent means false.
    session_planned: Option<bool>,
    /// `true` when the loader's default for the dataset's
    /// `end_conversation_on_truncation` option is on
    /// (`PublicMeta::end_conversation_on_truncation`). Absent means false.
    end_conversation_on_truncation: Option<bool>,
    /// `true` when the loader defaults to one full pass over every loaded
    /// conversation when the user authors no stop condition
    /// (`PublicMeta::full_pass_by_default`). Absent means false.
    full_pass_by_default: Option<bool>,
    oracle: Option<OracleProjection>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Source {
    #[serde(rename = "type")]
    kind: String,
    dataset: Option<String>,
    subset: Option<String>,
    split: Option<String>,
    revision: Option<String>,
    url: Option<String>,
    path_template: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OracleProjection {
    class: String,
    description: String,
    metadata: Option<OrderedMap<MetaValue>>,
}

impl Entry {
    fn is_native(&self) -> bool {
        self.native.unwrap_or(true)
    }
}

impl Manifest {
    fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading manifest {}", path.display()))?;
        let manifest: Self = serde_yaml::from_str(&text)
            .with_context(|| format!("parsing manifest {}", path.display()))?;
        manifest.validate()?;
        Ok(manifest)
    }

    fn entry(&self, key: &str) -> Result<&Entry> {
        self.entries
            .get(key)
            .with_context(|| format!("unknown entry key `{key}`"))
    }

    fn validate(&self) -> Result<()> {
        if self.schema != SCHEMA {
            bail!("manifest schema must be {SCHEMA:?}, got {:?}", self.schema);
        }
        if self.oracle.pin.len() != 40
            || !self
                .oracle
                .pin
                .chars()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
        {
            bail!(
                "oracle.pin must be a 40-character lowercase hex revision, got {:?}",
                self.oracle.pin
            );
        }
        for (key, entry) in &self.entries.0 {
            let normalized = key.to_lowercase().replace('-', "_");
            if *key != normalized {
                bail!(
                    "entry key `{key}` is not in normal form (lowercase, `-` -> `_`); \
                     the native catalog asserts this at startup"
                );
            }
            if entry.is_native() {
                for (field, present) in [
                    ("format", entry.format.is_some()),
                    ("source", entry.source.is_some()),
                    ("options", entry.options.is_some()),
                    ("streaming", entry.streaming.is_some()),
                    ("entries_first", entry.entries_first.is_some()),
                ] {
                    if !present {
                        bail!("entry `{key}` is missing required native field `{field}`");
                    }
                }
                if entry.has_timing == Some(false) {
                    bail!("entry `{key}`: `has_timing: false` is the default; omit the field");
                }
                if entry.session_planned == Some(false) {
                    bail!("entry `{key}`: `session_planned: false` is the default; omit the field");
                }
                if entry.end_conversation_on_truncation == Some(false) {
                    bail!(
                        "entry `{key}`: `end_conversation_on_truncation: false` is the default; omit the field"
                    );
                }
                if entry.full_pass_by_default == Some(false) {
                    bail!(
                        "entry `{key}`: `full_pass_by_default: false` is the default; omit the field"
                    );
                }
                if entry.packed == Some(false) {
                    bail!("entry `{key}`: `packed: false` is the default; omit the field");
                }
                if entry.packed == Some(true) && !entry.leading_comment.is_empty() {
                    bail!(
                        "entry `{key}`: `packed` contradicts `leading_comment` (a comment block is a separator)"
                    );
                }
                if let Some(source) = &entry.source {
                    source.validate(key)?;
                }
            } else {
                for (field, present) in [
                    ("format", entry.format.is_some()),
                    ("source", entry.source.is_some()),
                    ("options", entry.options.is_some()),
                    ("streaming", entry.streaming.is_some()),
                    ("entries_first", entry.entries_first.is_some()),
                    ("has_timing", entry.has_timing.is_some()),
                    ("session_planned", entry.session_planned.is_some()),
                    (
                        "end_conversation_on_truncation",
                        entry.end_conversation_on_truncation.is_some(),
                    ),
                    ("full_pass_by_default", entry.full_pass_by_default.is_some()),
                    ("packed", entry.packed.is_some()),
                    ("comment", !entry.comment.is_empty()),
                    ("leading_comment", !entry.leading_comment.is_empty()),
                ] {
                    if present {
                        bail!(
                            "entry `{key}` is `native: false` but carries native field `{field}`"
                        );
                    }
                }
                if entry.oracle.is_none() {
                    bail!(
                        "entry `{key}` is `native: false` and carries no oracle projection; it would be unreachable on both engines"
                    );
                }
            }
            self.validate_coordinates(key, entry)?;
        }
        // Sections cover every native entry exactly once. Section order, not
        // manifest entries order, defines the native emission layout.
        let mut sectioned: Vec<&str> = Vec::new();
        for (index, section) in self.sections.iter().enumerate() {
            for (position, key) in section.keys.iter().enumerate() {
                let entry = self
                    .entry(key)
                    .with_context(|| format!("sections[{index}]"))?;
                if !entry.is_native() {
                    bail!("sections[{index}] lists `native: false` entry `{key}`");
                }
                if position == 0 && entry.packed == Some(true) {
                    bail!("sections[{index}]: first key `{key}` cannot be `packed`");
                }
                if sectioned.contains(&key.as_str()) {
                    bail!("native entry `{key}` is listed in more than one section");
                }
                sectioned.push(key.as_str());
            }
        }
        for (key, entry) in &self.entries.0 {
            if entry.is_native() && !sectioned.contains(&key.as_str()) {
                bail!("native entry `{key}` is missing from every section");
            }
        }
        // The oracle order covers every oracle-carrying entry exactly once;
        // it is the oracle block's emission order, independent of the native
        // layout.
        for key in &self.oracle.order {
            match self.entries.get(key) {
                None => bail!("oracle.order lists unknown entry `{key}`"),
                Some(entry) if entry.oracle.is_none() => {
                    bail!("oracle.order lists `{key}`, which carries no oracle projection")
                }
                _ => {}
            }
        }
        let mut ordered: Vec<&str> = self.oracle.order.iter().map(String::as_str).collect();
        if let Some(duplicate) = ordered
            .iter()
            .find(|key| ordered.iter().filter(|k| k == key).count() > 1)
        {
            bail!("oracle.order lists `{duplicate}` more than once");
        }
        ordered.sort_unstable();
        let mut oracle_keys: Vec<&str> = self
            .entries
            .0
            .iter()
            .filter(|(_, e)| e.oracle.is_some())
            .map(|(k, _)| k.as_str())
            .collect();
        oracle_keys.sort_unstable();
        if ordered != oracle_keys {
            for key in &oracle_keys {
                if !self.oracle.order.iter().any(|k| k == key) {
                    bail!("oracle projection `{key}` is missing from oracle.order");
                }
            }
            bail!("oracle.order does not cover the manifest's oracle projections");
        }
        for banner in &self.oracle.banners {
            if !self.oracle.order.iter().any(|k| k == &banner.before) {
                bail!(
                    "oracle banner anchored before unknown oracle entry `{}`",
                    banner.before
                );
            }
        }
        let mut anchored: Vec<&str> = self
            .oracle
            .banners
            .iter()
            .map(|b| b.before.as_str())
            .collect();
        anchored.sort_unstable();
        anchored.dedup();
        if anchored.len() != self.oracle.banners.len() {
            bail!("duplicate oracle banner anchor");
        }
        Ok(())
    }

    /// Shared-key coordinate equality: where the oracle metadata carries
    /// HuggingFace coordinates they must equal the native source, so a
    /// manifest edit cannot silently split the two catalogs.
    fn validate_coordinates(&self, key: &str, entry: &Entry) -> Result<()> {
        let (Some(source), Some(oracle)) = (&entry.source, &entry.oracle) else {
            return Ok(());
        };
        if source.kind != "hugging_face" {
            return Ok(());
        }
        let Some(metadata) = &oracle.metadata else {
            return Ok(());
        };
        for (field, expected) in [
            ("hf_dataset_name", source.dataset.as_deref()),
            ("hf_split", source.split.as_deref()),
            ("hf_subset", source.subset.as_deref()),
        ] {
            let (Some(MetaValue::Text(actual)), Some(expected)) = (metadata.get(field), expected)
            else {
                continue;
            };
            if actual != expected {
                bail!(
                    "entry `{key}`: oracle metadata `{field}` is {actual:?} but the native source says {expected:?}"
                );
            }
        }
        Ok(())
    }
}

impl Source {
    fn validate(&self, key: &str) -> Result<()> {
        match self.kind.as_str() {
            "hugging_face" => {
                for (field, present) in [
                    ("dataset", self.dataset.is_some()),
                    ("subset", self.subset.is_some()),
                    ("split", self.split.is_some()),
                ] {
                    if !present {
                        bail!("entry `{key}`: hugging_face source is missing `{field}`");
                    }
                }
                for (field, present) in [
                    ("url", self.url.is_some()),
                    ("path_template", self.path_template.is_some()),
                ] {
                    if present {
                        bail!("entry `{key}`: hugging_face source must not carry `{field}`");
                    }
                }
            }
            "hugging_face_file" => {
                if self.dataset.is_none() {
                    bail!("entry `{key}`: hugging_face_file source is missing `dataset`");
                }
                let Some(template) = &self.path_template else {
                    bail!("entry `{key}`: hugging_face_file source is missing `path_template`");
                };
                if template.matches("{subset}").count() != 1 {
                    bail!(
                        "entry `{key}`: hugging_face_file `path_template` must contain exactly \
                         one `{{subset}}` placeholder"
                    );
                }
                for (field, present) in [
                    ("subset", self.subset.is_some()),
                    ("split", self.split.is_some()),
                    ("url", self.url.is_some()),
                ] {
                    if present {
                        bail!("entry `{key}`: hugging_face_file source must not carry `{field}`");
                    }
                }
            }
            "url" => {
                if self.url.is_none() {
                    bail!("entry `{key}`: url source is missing `url`");
                }
                for (field, present) in [
                    ("dataset", self.dataset.is_some()),
                    ("subset", self.subset.is_some()),
                    ("split", self.split.is_some()),
                    ("revision", self.revision.is_some()),
                    ("path_template", self.path_template.is_some()),
                ] {
                    if present {
                        bail!("entry `{key}`: url source must not carry `{field}`");
                    }
                }
            }
            other => bail!("entry `{key}`: unknown source type {other:?}"),
        }
        Ok(())
    }
}

/// Double-quote a string for YAML, escaping everything the generated files
/// ever carry. Multi-line values stay on one source line with `\n` escapes:
/// that is the oracle's own style for these scalars, and it is parse-exact,
/// unlike a hand-folded form.
fn double_quoted(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\x{:02x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// A scalar may be emitted plain (the oracle registry's house style) only
/// when YAML round-trips it back to the identical string AND the spelling is
/// safe under YAML 1.1: the oracle parses this block with PyYAML, which
/// resolves words like `yes`/`on` and forms like `1_000` or `90:00` to
/// non-strings where serde_yaml (1.2) keeps them strings. Anything else is
/// double-quoted. This keeps emission byte-faithful to the pinned snapshot
/// without hand-maintained escape tables.
fn plain_safe(value: &str) -> bool {
    const YAML_11_WORDS: &[&str] = &[
        "y", "n", "yes", "no", "true", "false", "on", "off", "null", "~",
    ];
    !value.is_empty()
        && matches!(
            serde_yaml::from_str::<serde_yaml::Value>(value),
            Ok(serde_yaml::Value::String(round)) if round == value
        )
        && value
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic())
        && value
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "._/:@+-".contains(c))
        && !YAML_11_WORDS.contains(&value.to_ascii_lowercase().as_str())
}

fn oracle_scalar(value: &MetaValue) -> String {
    match value {
        MetaValue::Text(text) if plain_safe(text) => text.clone(),
        MetaValue::Text(text) => double_quoted(text),
        MetaValue::Bool(flag) => flag.to_string(),
        MetaValue::Int(number) => number.to_string(),
    }
}

fn push_comment_line(out: &mut String, indent: &str, line: &str) {
    if line.is_empty() {
        out.push_str(indent);
        out.push('#');
    } else {
        out.push_str(indent);
        out.push_str("# ");
        out.push_str(line);
    }
    out.push('\n');
}

/// Emit the native embedded catalog (`public_datasets.yaml` resource).
///
/// The manifest was validated first, so a section key without an entry is a
/// validation gap reported as an error rather than emitted.
fn emit_native(manifest: &Manifest) -> Result<String> {
    let mut out = String::from(NATIVE_HEADER);
    for (index, section) in manifest.sections.iter().enumerate() {
        if index > 0 {
            out.push('\n');
        }
        for line in &section.header {
            push_comment_line(&mut out, "", line);
        }
        out.push('\n');
        for (position, key) in section.keys.iter().enumerate() {
            let entry = manifest.entry(key)?;
            if position > 0 && entry.packed != Some(true) {
                out.push('\n');
            }
            for line in &entry.leading_comment {
                push_comment_line(&mut out, "", line);
            }
            emit_native_entry(&mut out, key, entry)?;
        }
    }
    Ok(out)
}

fn emit_native_entry(out: &mut String, key: &str, entry: &Entry) -> Result<()> {
    out.push_str(key);
    out.push_str(":\n");
    for line in &entry.comment {
        push_comment_line(out, "  ", line);
    }
    let format = entry
        .format
        .as_deref()
        .with_context(|| format!("native entry `{key}` carries no format"))?;
    out.push_str(&format!("  format: {}\n", double_quoted(format)));
    out.push_str("  source:\n");
    let source = entry
        .source
        .as_ref()
        .with_context(|| format!("native entry `{key}` carries no source"))?;
    match source.kind.as_str() {
        "hugging_face" => {
            out.push_str("    type: \"hugging_face\"\n");
            for (field, value) in [
                ("dataset", &source.dataset),
                ("subset", &source.subset),
                ("split", &source.split),
            ] {
                if let Some(value) = value {
                    out.push_str(&format!("    {field}: {}\n", double_quoted(value)));
                }
            }
            if let Some(revision) = &source.revision {
                out.push_str(&format!("    revision: {}\n", double_quoted(revision)));
            }
        }
        "hugging_face_file" => {
            out.push_str("    type: \"hugging_face_file\"\n");
            for (field, value) in [
                ("dataset", &source.dataset),
                ("path_template", &source.path_template),
                ("revision", &source.revision),
            ] {
                if let Some(value) = value {
                    out.push_str(&format!("    {field}: {}\n", double_quoted(value)));
                }
            }
        }
        "url" => {
            out.push_str("    type: \"url\"\n");
            if let Some(url) = &source.url {
                out.push_str(&format!("    url: {}\n", double_quoted(url)));
            }
        }
        other => bail!("native entry `{key}` has unsupported source type `{other}`"),
    }
    let options = entry
        .options
        .as_ref()
        .with_context(|| format!("native entry `{key}` carries no options"))?;
    if options.0.is_empty() {
        out.push_str("  options: {}\n");
    } else {
        out.push_str("  options:\n");
        for (name, value) in &options.0 {
            out.push_str(&format!("    {name}: {}\n", double_quoted(value)));
        }
    }
    out.push_str(&format!(
        "  streaming: {}\n",
        entry.streaming.unwrap_or_default()
    ));
    out.push_str(&format!(
        "  entries_first: {}\n",
        entry.entries_first.unwrap_or_default()
    ));
    if entry.has_timing == Some(true) {
        out.push_str("  has_timing: true\n");
    }
    if entry.session_planned == Some(true) {
        out.push_str("  session_planned: true\n");
    }
    if entry.end_conversation_on_truncation == Some(true) {
        out.push_str("  end_conversation_on_truncation: true\n");
    }
    if entry.full_pass_by_default == Some(true) {
        out.push_str("  full_pass_by_default: true\n");
    }
    Ok(())
}

/// Emit the oracle `public_dataset_loader` registry block, byte-compared in
/// CI against the pinned `oracle-registry-snapshot.yaml`.
fn emit_oracle(manifest: &Manifest) -> Result<String> {
    let mut out = String::from("public_dataset_loader:\n");
    for (position, key) in manifest.oracle.order.iter().enumerate() {
        if position > 0 {
            out.push('\n');
        }
        for banner in manifest.oracle.banners.iter().filter(|b| b.before == *key) {
            for line in &banner.lines {
                push_comment_line(&mut out, "  ", line);
            }
        }
        let projection =
            manifest.entry(key)?.oracle.as_ref().with_context(|| {
                format!("oracle.order entry `{key}` carries no oracle projection")
            })?;
        out.push_str(&format!("  {key}:\n"));
        out.push_str(&format!("    class: {}\n", oracle_class(&projection.class)));
        out.push_str("    description: |\n");
        for line in projection
            .description
            .strip_suffix('\n')
            .unwrap_or(&projection.description)
            .split('\n')
        {
            if line.is_empty() {
                out.push('\n');
            } else {
                out.push_str(&format!("      {line}\n"));
            }
        }
        if let Some(metadata) = &projection.metadata {
            out.push_str("    metadata:\n");
            for (name, value) in &metadata.0 {
                out.push_str(&format!("      {name}: {}\n", oracle_scalar(value)));
            }
        }
    }
    Ok(out)
}

/// Oracle `class` values are plain scalars in the pinned snapshot (the `:`
/// they carry is never followed by a space); quote only if one ever stops
/// round-tripping plain.
fn oracle_class(class: &str) -> String {
    if plain_safe(class) {
        class.to_string()
    } else {
        double_quoted(class)
    }
}

fn parse_args() -> Result<(bool, PathBuf)> {
    let mut mode = None;
    let mut manifest = PathBuf::from(DEFAULT_MANIFEST);
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "native" | "oracle" if mode.is_none() => mode = Some(arg == "native"),
            "--manifest" => {
                manifest =
                    PathBuf::from(args.next().context("--manifest requires a path argument")?);
            }
            other => bail!(
                "unexpected argument {other:?}; usage: generate_public_dataset_catalogs <native|oracle> [--manifest PATH]"
            ),
        }
    }
    let native = mode.context(
        "missing mode; usage: generate_public_dataset_catalogs <native|oracle> [--manifest PATH]",
    )?;
    Ok((native, manifest))
}

fn run() -> Result<()> {
    let (native, manifest_path) = parse_args()?;
    let manifest = Manifest::load(&manifest_path)?;
    let rendered = if native {
        emit_native(&manifest)?
    } else {
        emit_oracle(&manifest)?
    };
    std::io::stdout()
        .write_all(rendered.as_bytes())
        .context("writing generated catalog to stdout")?;
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("generate_public_dataset_catalogs: {error:#}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .canonicalize()
            .expect("workspace root")
    }

    fn load_repo_manifest() -> Manifest {
        Manifest::load(&repo_root().join(DEFAULT_MANIFEST)).expect("repository manifest is valid")
    }

    #[test]
    fn double_quoted_round_trips() {
        for value in [
            "plain",
            "with \"quotes\"",
            "with \\backslash",
            "multi\nline\n\nvalue",
            "unicode — em-dash",
            "tab\ttab",
        ] {
            let emitted = double_quoted(value);
            let parsed: String = serde_yaml::from_str(&emitted).expect("double-quoted parses");
            assert_eq!(parsed, value, "double-quoted emission must round-trip");
        }
    }

    #[test]
    fn plain_safe_classification() {
        assert!(plain_safe("train"));
        assert!(plain_safe("nvidia/SPEED-Bench"));
        assert!(plain_safe("aiperf.dataset.loader.x:Y"));
        assert!(!plain_safe("64"));
        assert!(!plain_safe("true"));
        assert!(!plain_safe("has: space"));
        assert!(!plain_safe("multi\nline"));
        assert!(!plain_safe(""));
        // YAML 1.1-only spellings: PyYAML (the oracle's parser) re-types
        // these where serde_yaml (1.2) keeps them strings.
        assert!(!plain_safe("yes"));
        assert!(!plain_safe("On"));
        assert!(!plain_safe("1_000"));
        assert!(!plain_safe("90:00"));
    }

    #[test]
    fn duplicate_entry_keys_fail_closed() {
        let text = r#"
schema: "aiperf.public-datasets/v1"
oracle:
  pin: "62510dc2b2d86a2d7a07be1a4eacdefb03369f89"
  order: ["demo"]
sections:
  - header: ["--- demo"]
    keys: ["demo"]
entries:
  demo:
    format: "hf_instruction_response"
    source: {type: "hugging_face", dataset: "a/b", subset: "default", split: "train"}
    options: {}
    streaming: false
    entries_first: false
    oracle: {class: "c:d", description: "d\n"}
  demo:
    format: "hf_instruction_response"
    source: {type: "hugging_face", dataset: "a/b", subset: "default", split: "train"}
    options: {}
    streaming: false
    entries_first: false
    oracle: {class: "c:d", description: "d\n"}
"#;
        // `let-else`, not `expect_err`: `Manifest` deliberately has no `Debug`.
        let Err(error) = serde_yaml::from_str::<Manifest>(text) else {
            panic!("duplicate key must fail");
        };
        assert!(
            error.to_string().contains("duplicate key `demo`"),
            "{error}"
        );
    }

    #[test]
    fn validation_failures_name_the_problem() {
        let base = || {
            r#"
schema: "aiperf.public-datasets/v1"
oracle:
  pin: "62510dc2b2d86a2d7a07be1a4eacdefb03369f89"
  order: ["demo"]
sections:
  - header: ["--- demo"]
    keys: ["demo"]
entries:
  demo:
    format: "hf_instruction_response"
    source: {type: "hugging_face", dataset: "a/b", subset: "default", split: "train"}
    options: {}
    streaming: false
    entries_first: false
    oracle:
      class: "c:d"
      description: "d\n"
      metadata: {hf_dataset_name: "a/b", hf_split: "train"}
"#
            .to_string()
        };
        let cases: Vec<(String, &str)> = vec![
            (
                base().replace("aiperf.public-datasets/v1", "other"),
                "schema",
            ),
            (
                base().replace("62510dc2b2d86a2d7a07be1a4eacdefb03369f89", "abc"),
                "oracle.pin",
            ),
            (
                base().replace("  demo:\n    format", "  Demo:\n    format"),
                "normal form",
            ),
            (
                base().replace("hf_split: \"train\"", "hf_split: \"test\""),
                "hf_split",
            ),
            (
                base().replace("    keys: [\"demo\"]", "    keys: []"),
                "missing from every section",
            ),
            (
                base().replace("  order: [\"demo\"]", "  order: []"),
                "missing from oracle.order",
            ),
            (
                base().replace("    entries_first: false\n", ""),
                "entries_first",
            ),
        ];
        for (text, needle) in cases {
            let manifest: Manifest =
                serde_yaml::from_str(&text).expect("manifest parses structurally");
            let error = manifest.validate().expect_err("validation must fail");
            assert!(
                format!("{error:#}").contains(needle),
                "expected {needle:?} in {error:#}"
            );
        }
    }

    #[test]
    fn hub_file_sources_validate_and_emit_their_template() {
        let base = || {
            r#"
schema: "aiperf.public-datasets/v1"
oracle:
  pin: "62510dc2b2d86a2d7a07be1a4eacdefb03369f89"
  order: []
sections:
  - header: ["--- demo"]
    keys: ["demo"]
entries:
  demo:
    format: "dag_jsonl"
    source: {type: "hugging_face_file", dataset: "a/b", path_template: "{subset}.dag.jsonl"}
    options: {}
    streaming: false
    entries_first: false
"#
            .to_string()
        };
        let manifest: Manifest = serde_yaml::from_str(&base()).expect("manifest parses");
        manifest.validate().expect("a hub-file source validates");
        let emitted = emit_native(&manifest).expect("native catalog emits");
        assert!(
            emitted.contains(
                "  source:\n    type: \"hugging_face_file\"\n    dataset: \"a/b\"\n    \
                 path_template: \"{subset}.dag.jsonl\"\n"
            ),
            "{emitted}"
        );
        let cases: Vec<(String, &str)> = vec![
            (
                base().replace(
                    "path_template: \"{subset}.dag.jsonl\"",
                    "path_template: \"x\"",
                ),
                "exactly one `{subset}` placeholder",
            ),
            (
                base().replace(", path_template: \"{subset}.dag.jsonl\"", ""),
                "missing `path_template`",
            ),
            (
                base().replace("dataset: \"a/b\", ", ""),
                "missing `dataset`",
            ),
            (
                base().replace("dataset: \"a/b\"", "dataset: \"a/b\", split: \"train\""),
                "must not carry `split`",
            ),
            (
                base().replace("hugging_face_file", "hugging_face"),
                "hugging_face source is missing `subset`",
            ),
        ];
        for (text, needle) in cases {
            let manifest: Manifest =
                serde_yaml::from_str(&text).expect("manifest parses structurally");
            let error = manifest.validate().expect_err("validation must fail");
            assert!(
                format!("{error:#}").contains(needle),
                "expected {needle:?} in {error:#}"
            );
        }
    }

    #[test]
    fn native_emission_matches_committed_catalog() {
        let manifest = load_repo_manifest();
        let committed =
            std::fs::read_to_string(repo_root().join("crates/core/resources/public_datasets.yaml"))
                .expect("committed native catalog");
        assert_eq!(
            emit_native(&manifest).expect("native catalog emits"),
            committed,
            "native catalog is stale; run `make generate-public-dataset-catalogs`"
        );
    }

    #[test]
    fn oracle_emission_matches_pinned_snapshot() {
        let manifest = load_repo_manifest();
        let snapshot = std::fs::read_to_string(
            repo_root().join("contracts/public-datasets/v1/oracle-registry-snapshot.yaml"),
        )
        .expect("pinned oracle snapshot");
        // The snapshot carries a provenance header of `#` lines + one blank;
        // the registry block itself is what the generator emits. The body
        // contains blank lines between entries, so split only once.
        let (header, body) = snapshot
            .split_once("\n\n")
            .expect("snapshot header/body separator");
        assert_eq!(
            emit_oracle(&manifest).expect("oracle block emits"),
            body,
            "oracle projection drifted from the pinned snapshot; see contracts/public-datasets/v1/README.md"
        );
        let pin_line = header
            .lines()
            .find(|line| line.starts_with("# Pin: "))
            .expect("snapshot header records the pin");
        assert_eq!(
            pin_line.trim_start_matches("# Pin: "),
            manifest.oracle.pin,
            "snapshot pin and manifest oracle.pin disagree"
        );
    }

    /// Drift guard for the loader-default metadata: `is_trace` /
    /// `default_block_size` /
    /// `default_prompt_corpus` have no `PublicMeta` home because native
    /// loader behavior already equals the oracle's registered defaults —
    /// the weka prompt corpus is hardcoded to the coding corpus
    /// (`aiperf_engine::runtime::online_execution` `lower_legacy_agentic`), and
    /// every published weka corpus declares `"block_size": 64`, so the
    /// oracle's catalog-injected 64 equals the trace-declared value the
    /// native AgentX loader reads directly (`aiperf_workloads::agentx::loader`).
    /// That equality holds only while the pinned defaults stay 64 / coding
    /// and stay confined to the weka family; a pin bump or manifest edit
    /// that moves them must be re-evaluated, not slip through.
    #[test]
    fn oracle_loader_defaults_match_native_weka_assumptions() {
        let manifest = load_repo_manifest();
        for (key, entry) in &manifest.entries.0 {
            let metadata = entry
                .oracle
                .as_ref()
                .and_then(|oracle| oracle.metadata.as_ref());
            let is_trace = metadata.and_then(|m| m.get("is_trace"));
            let block_size = metadata.and_then(|m| m.get("default_block_size"));
            let corpus = metadata.and_then(|m| m.get("default_prompt_corpus"));
            // The oracle carries the three loader-default keys exactly for
            // the weka trace family: the native `weka_trace` entries that
            // have an oracle projection, plus the oracle-only `weka_hf`
            // pairing entry. Native-only entries (no oracle projection)
            // have no oracle defaults to guard. `h_cua_perf` carries
            // `is_trace` alone — it has no loader-default metadata to port
            // (no block size or prompt corpus defaults), so the guard only
            // pins that nothing grows there.
            let is_weka_family = key == "weka_hf"
                || (entry.format.as_deref() == Some("weka_trace") && entry.oracle.is_some());
            if key == "h_cua_perf" {
                assert!(
                    matches!(is_trace, Some(MetaValue::Bool(true)))
                        && block_size.is_none()
                        && corpus.is_none(),
                    "entry `h_cua_perf`: the oracle carries `is_trace` alone; new \
                     loader-default metadata would need a native home"
                );
            } else if is_weka_family {
                assert!(
                    matches!(is_trace, Some(MetaValue::Bool(true))),
                    "entry `{key}`: oracle `is_trace` must stay `true`, as the \
                     native weka loader assumes"
                );
                assert!(
                    matches!(block_size, Some(MetaValue::Int(64))),
                    "entry `{key}`: oracle `default_block_size` must stay 64, the \
                     block size every published weka corpus declares and the \
                     native AgentX path reads from the trace"
                );
                assert!(
                    matches!(corpus, Some(MetaValue::Text(text)) if text == "coding"),
                    "entry `{key}`: oracle `default_prompt_corpus` must stay `coding`, \
                     the corpus native `lower_legacy_agentic` hardcodes"
                );
            } else {
                assert!(
                    is_trace.is_none() && block_size.is_none() && corpus.is_none(),
                    "entry `{key}`: oracle loader-default metadata (`is_trace`, \
                     `default_block_size`, `default_prompt_corpus`) outside the weka \
                     family breaks the native loader's assumptions; re-evaluate it"
                );
            }
        }
    }
}
