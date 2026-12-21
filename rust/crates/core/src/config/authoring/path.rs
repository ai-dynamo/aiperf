// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `OptionPath`: the canonical typed address of one declared option.
//!
//! This vocabulary currently supports declaration-catalog checks and tests;
//! production sweep, variant, and provenance paths still use their own string
//! representations. It accepts canonical declaration patterns such as
//! `benchmark.endpoint.timeout_seconds`, `benchmark.phases[@profiling].requests`,
//! `benchmark.datasets[main].prompts.isl.mean`, `benchmark.datasets[].entries`.
//!
//! Parsing is total and strict against a [`PathCatalog`] of declared paths:
//! an unknown segment or undeclared option is an error naming the nearest
//! declared path, and a selector on a non-list owner or a list owner without
//! a selector is an error. Existing user-facing spellings are declared
//! aliases.

use std::fmt;
use std::sync::Arc;

use crate::config::model::phase::PhaseRole;

/// One list-item selector.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ItemSelector {
    /// The item whose materialized role matches (`phases[@profiling]`).
    Role(PhaseRole),
    /// The item with this stable name (`phases[ramp-up]`, `datasets[main]`).
    Name(Arc<str>),
    /// The only item, when exactly one exists (`datasets[]`).
    Only,
}

impl fmt::Display for ItemSelector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Role(role) => write!(f, "[@{role}]"),
            Self::Name(name) => write!(f, "[{name}]"),
            Self::Only => f.write_str("[]"),
        }
    }
}

/// One segment of an [`OptionPath`].
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Segment {
    /// A canonical snake_case key.
    Field(&'static str),
    /// A list item; only valid directly after a list owner's field.
    Item(ItemSelector),
}

/// Canonical typed address of one declared option.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct OptionPath {
    segments: Arc<[Segment]>,
}

impl OptionPath {
    /// Build a path from its segments. Declarations construct their own
    /// paths; text goes through [`PathCatalog::parse`].
    pub fn new(segments: impl Into<Arc<[Segment]>>) -> Self {
        Self {
            segments: segments.into(),
        }
    }

    /// A static dotted spelling, optionally selecting the only item with `[]`.
    ///
    /// # Panics
    /// Panics for an invalid field or a selector other than `[]`. Dynamic text
    /// and named or role selectors belong in [`PathCatalog::parse`].
    pub fn fields(dotted: &'static str) -> Self {
        let mut segments = Vec::new();
        for part in dotted.split('.') {
            let (field, only) = match part.strip_suffix("[]") {
                Some(field) => (field, true),
                None => (part, false),
            };
            assert!(
                !field.is_empty()
                    && field.bytes().all(|byte| byte.is_ascii_lowercase()
                        || byte.is_ascii_digit()
                        || byte == b'_'),
                "invalid static option field"
            );
            segments.push(Segment::Field(field));
            if only {
                segments.push(Segment::Item(ItemSelector::Only));
            }
        }
        Self::new(segments)
    }

    /// The path's segments, outermost first.
    pub fn segments(&self) -> &[Segment] {
        &self.segments
    }

    /// This path with `selector` replacing the item selector that follows
    /// field `list` (or appended after it when absent).
    pub fn with_selector(&self, list: &str, selector: ItemSelector) -> Self {
        let mut segments = Vec::with_capacity(self.segments.len() + 1);
        let mut iter = self.segments.iter().peekable();
        while let Some(segment) = iter.next() {
            segments.push(segment.clone());
            if matches!(segment, Segment::Field(field) if *field == list) {
                if matches!(iter.peek(), Some(Segment::Item(_))) {
                    iter.next();
                }
                segments.push(Segment::Item(selector.clone()));
            }
        }
        Self::new(segments)
    }

    /// The declaration pattern this path addresses: every selector erased to
    /// `[]` (`benchmark.phases[].requests`).
    pub fn pattern(&self) -> String {
        render(&self.segments, true)
    }

    /// The first item selector, if any.
    pub fn selector(&self) -> Option<&ItemSelector> {
        self.segments.iter().find_map(|segment| match segment {
            Segment::Item(selector) => Some(selector),
            Segment::Field(_) => None,
        })
    }

    /// The final field name.
    pub fn leaf(&self) -> &'static str {
        self.segments
            .iter()
            .rev()
            .find_map(|segment| match segment {
                Segment::Field(field) => Some(*field),
                Segment::Item(_) => None,
            })
            .unwrap_or("")
    }
}

fn render(segments: &[Segment], erase: bool) -> String {
    let mut text = String::new();
    for segment in segments {
        match segment {
            Segment::Field(field) => {
                if !text.is_empty() {
                    text.push('.');
                }
                text.push_str(field);
            }
            Segment::Item(_) if erase => text.push_str("[]"),
            Segment::Item(selector) => text.push_str(&selector.to_string()),
        }
    }
    text
}

impl fmt::Display for OptionPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&render(&self.segments, false))
    }
}

/// Why a path spelling was rejected.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum PathError {
    /// The spelling is not well-formed path text.
    #[error("malformed option path `{text}`: {reason}")]
    Malformed {
        /// The rejected spelling.
        text: String,
        /// What is wrong with it.
        reason: &'static str,
    },
    /// No declaration has this shape.
    #[error("unknown option path `{text}`{}", nearest_hint(.nearest))]
    Unknown {
        /// The rejected spelling.
        text: String,
        /// The nearest declared path, when one is close.
        nearest: Option<String>,
    },
    /// A selector follows a field that is not a list owner.
    #[error("option path `{text}` selects an item of `{field}`, which is not a list owner")]
    SelectorOnScalar {
        /// The rejected spelling.
        text: String,
        /// The non-list field.
        field: String,
    },
    /// A list owner's field is not followed by a selector.
    #[error(
        "option path `{text}` needs an item selector after list owner `{field}` (for example `{field}[@profiling]`, `{field}[name]`, or `{field}[]`)"
    )]
    MissingSelector {
        /// The rejected spelling.
        text: String,
        /// The list field.
        field: String,
    },
    /// The selector's role is not a declared phase role.
    #[error(
        "option path `{text}` names unknown role `@{role}`; expected `@warmup` or `@profiling`"
    )]
    UnknownRole {
        /// The rejected spelling.
        text: String,
        /// The rejected role.
        role: String,
    },
}

fn nearest_hint(nearest: &Option<String>) -> String {
    nearest
        .as_ref()
        .map(|path| format!("; did you mean `{path}`?"))
        .unwrap_or_default()
}

/// One parsed path-text segment before catalog resolution.
struct RawSegment<'a> {
    field: &'a str,
    selector: Option<&'a str>,
}

fn tokenize(text: &str) -> Result<Vec<RawSegment<'_>>, PathError> {
    let malformed = |reason| PathError::Malformed {
        text: text.to_owned(),
        reason,
    };
    let mut segments = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        let end = rest.find(['.', '[']).unwrap_or(rest.len());
        let field = &rest[..end];
        if field.is_empty() {
            return Err(malformed("empty field segment"));
        }
        if !field
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_')
        {
            return Err(malformed("field segments are snake_case"));
        }
        rest = &rest[end..];
        let mut selector = None;
        if let Some(after) = rest.strip_prefix('[') {
            let close = after.find(']').ok_or_else(|| malformed("unclosed `[`"))?;
            selector = Some(&after[..close]);
            rest = &after[close + 1..];
        }
        segments.push(RawSegment { field, selector });
        match rest.strip_prefix('.') {
            Some("") => return Err(malformed("trailing `.`")),
            Some(after) => rest = after,
            None if rest.is_empty() => {}
            None => return Err(malformed("expected `.` after an item selector")),
        }
    }
    if segments.is_empty() {
        return Err(malformed("empty path"));
    }
    Ok(segments)
}

/// One declared path shape: `benchmark.phases[].requests`.
#[derive(Clone, Debug)]
struct DeclaredPath {
    text: &'static str,
    fields: Vec<&'static str>,
    lists: Vec<bool>,
}

impl DeclaredPath {
    fn new(text: &'static str) -> Self {
        let mut fields = Vec::new();
        let mut lists = Vec::new();
        for part in text.split('.') {
            match part.strip_suffix("[]") {
                Some(field) => {
                    fields.push(field);
                    lists.push(true);
                }
                None => {
                    fields.push(part);
                    lists.push(false);
                }
            }
        }
        Self {
            text,
            fields,
            lists,
        }
    }
}

/// The declared paths and aliases one parse resolves against.
#[derive(Clone, Debug, Default)]
pub struct PathCatalog {
    paths: Vec<DeclaredPath>,
    aliases: Vec<(&'static str, &'static str)>,
}

impl PathCatalog {
    /// A catalog of declared path patterns (`benchmark.phases[].requests`).
    pub fn new(patterns: impl IntoIterator<Item = &'static str>) -> Self {
        Self {
            paths: patterns.into_iter().map(DeclaredPath::new).collect(),
            aliases: Vec::new(),
        }
    }

    /// Declare user-facing alias spellings, each resolving to canonical path
    /// text that itself parses against this catalog.
    #[cfg(any(test, feature = "test-util"))]
    pub fn with_aliases(
        mut self,
        aliases: impl IntoIterator<Item = (&'static str, &'static str)>,
    ) -> Self {
        self.aliases.extend(aliases);
        self
    }

    /// Resolve `text` (canonical or a declared alias) to its typed path.
    pub fn parse(&self, text: &str) -> Result<OptionPath, PathError> {
        let canonical = self
            .aliases
            .iter()
            .find_map(|(alias, canonical)| (*alias == text).then_some(*canonical))
            .unwrap_or(text);
        self.parse_canonical(canonical)
            .map_err(|error| match error {
                PathError::Unknown { nearest, .. } => PathError::Unknown {
                    text: text.to_owned(),
                    nearest,
                },
                other => other,
            })
    }

    fn parse_canonical(&self, text: &str) -> Result<OptionPath, PathError> {
        let raw = tokenize(text)?;
        let candidates: Vec<&DeclaredPath> = self
            .paths
            .iter()
            .filter(|path| {
                path.fields.len() == raw.len()
                    && path
                        .fields
                        .iter()
                        .zip(&raw)
                        .all(|(field, segment)| *field == segment.field)
            })
            .collect();
        let Some(declared) = candidates.first() else {
            return Err(PathError::Unknown {
                text: text.to_owned(),
                nearest: self.nearest(text),
            });
        };
        let mut segments = Vec::with_capacity(raw.len() + 1);
        for ((field, is_list), segment) in declared.fields.iter().zip(&declared.lists).zip(&raw) {
            segments.push(Segment::Field(field));
            match (is_list, segment.selector) {
                (true, Some(selector)) => {
                    segments.push(Segment::Item(parse_selector(text, selector)?));
                }
                (true, None) => {
                    return Err(PathError::MissingSelector {
                        text: text.to_owned(),
                        field: (*field).to_owned(),
                    });
                }
                (false, Some(_)) => {
                    return Err(PathError::SelectorOnScalar {
                        text: text.to_owned(),
                        field: (*field).to_owned(),
                    });
                }
                (false, None) => {}
            }
        }
        Ok(OptionPath::new(segments))
    }

    fn nearest(&self, text: &str) -> Option<String> {
        let erased = erase_selectors(text);
        self.paths
            .iter()
            .map(|path| (edit_distance(&erased, path.text), path.text))
            .filter(|(distance, path)| *distance <= path.len().max(erased.len()) / 3 + 1)
            .min()
            .map(|(_, path)| path.to_owned())
    }
}

fn parse_selector(text: &str, selector: &str) -> Result<ItemSelector, PathError> {
    if selector.is_empty() {
        return Ok(ItemSelector::Only);
    }
    if selector
        .chars()
        .any(|ch| ch.is_whitespace() || matches!(ch, '[' | ']'))
    {
        return Err(PathError::Malformed {
            text: text.to_owned(),
            reason: "item selectors cannot contain whitespace or brackets",
        });
    }
    if let Some(role) = selector.strip_prefix('@') {
        return match role {
            "warmup" => Ok(ItemSelector::Role(PhaseRole::Warmup)),
            "profiling" => Ok(ItemSelector::Role(PhaseRole::Profiling)),
            _ => Err(PathError::UnknownRole {
                text: text.to_owned(),
                role: role.to_owned(),
            }),
        };
    }
    Ok(ItemSelector::Name(Arc::from(selector)))
}

fn erase_selectors(text: &str) -> String {
    let mut erased = String::with_capacity(text.len());
    let mut depth = 0usize;
    for character in text.chars() {
        match character {
            '[' => {
                depth += 1;
                erased.push('[');
            }
            ']' => {
                depth = depth.saturating_sub(1);
                erased.push(']');
            }
            _ if depth > 0 => {}
            _ => erased.push(character),
        }
    }
    erased
}

fn edit_distance(left: &str, right: &str) -> usize {
    let right: Vec<char> = right.chars().collect();
    let mut row: Vec<usize> = (0..=right.len()).collect();
    for (i, lc) in left.chars().enumerate() {
        let mut previous = row[0];
        row[0] = i + 1;
        for (j, rc) in right.iter().enumerate() {
            let substitution = previous + usize::from(lc != *rc);
            previous = row[j + 1];
            row[j + 1] = substitution.min(row[j] + 1).min(previous + 1);
        }
    }
    row[right.len()]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn catalog() -> PathCatalog {
        PathCatalog::new([
            "benchmark.endpoint.timeout_seconds",
            "benchmark.phases[].requests",
            "benchmark.phases[].concurrency",
            "benchmark.datasets[].prompts.isl.mean",
        ])
        .with_aliases([
            ("concurrency", "benchmark.phases[@profiling].concurrency"),
            (
                "phases.profiling.concurrency",
                "benchmark.phases[@profiling].concurrency",
            ),
        ])
    }

    #[test]
    fn canonical_text_round_trips() {
        let catalog = catalog();
        for text in [
            "benchmark.endpoint.timeout_seconds",
            "benchmark.phases[@profiling].requests",
            "benchmark.phases[@warmup].requests",
            "benchmark.phases[ramp-up].concurrency",
            "benchmark.datasets[main].prompts.isl.mean",
            "benchmark.datasets[].prompts.isl.mean",
        ] {
            let path = catalog.parse(text).expect(text);
            assert_eq!(path.to_string(), text);
        }
        assert_eq!(
            catalog
                .parse("benchmark.phases[@warmup].requests")
                .expect("parse")
                .pattern(),
            "benchmark.phases[].requests"
        );
    }

    #[test]
    fn static_list_fields_round_trip() {
        let path = OptionPath::fields("benchmark.datasets[].prompts.isl.mean");
        assert_eq!(
            catalog()
                .parse(&path.to_string())
                .expect("static list pattern"),
            path
        );
        let path = OptionPath::fields("a[]");
        assert_eq!(
            PathCatalog::new(["a[]"])
                .parse(&path.to_string())
                .expect("only item"),
            path
        );
    }

    #[test]
    fn whitespace_selectors_are_rejected() {
        for selector in [" ", "\t", "main name", " main", "main "] {
            assert!(
                catalog()
                    .parse(&format!("benchmark.datasets[{selector}].prompts.isl.mean"))
                    .is_err(),
                "{selector:?}"
            );
        }
    }

    #[test]
    fn selectors_are_typed() {
        let path = catalog()
            .parse("benchmark.phases[@profiling].requests")
            .expect("parse");
        assert_eq!(
            path.selector(),
            Some(&ItemSelector::Role(PhaseRole::Profiling))
        );
        assert_eq!(path.leaf(), "requests");
        let named = catalog()
            .parse("benchmark.datasets[a.b].prompts.isl.mean")
            .expect("dotted names stay inside the selector");
        assert_eq!(
            named.selector(),
            Some(&ItemSelector::Name(Arc::from("a.b")))
        );
    }

    #[test]
    fn aliases_resolve_to_canonical_paths() {
        let catalog = catalog();
        for alias in ["concurrency", "phases.profiling.concurrency"] {
            assert_eq!(
                catalog.parse(alias).expect(alias).to_string(),
                "benchmark.phases[@profiling].concurrency"
            );
        }
    }

    #[test]
    fn strict_parse_rejects_and_names_the_nearest_path() {
        let catalog = catalog();
        let unknown = catalog
            .parse("benchmark.endpoint.timeout_secs")
            .expect_err("unknown leaf");
        assert_eq!(
            unknown.to_string(),
            "unknown option path `benchmark.endpoint.timeout_secs`; did you mean `benchmark.endpoint.timeout_seconds`?"
        );
        assert!(matches!(
            catalog.parse("benchmark.phases.requests"),
            Err(PathError::MissingSelector { .. })
        ));
        assert!(matches!(
            catalog.parse("benchmark.phases[@cooldown].requests"),
            Err(PathError::UnknownRole { .. })
        ));
        for malformed in ["", "a..b", "a.", "Phases.x", "a[x", "a[x]b"] {
            assert!(
                matches!(catalog.parse(malformed), Err(PathError::Malformed { .. })),
                "{malformed}"
            );
        }
    }

    #[test]
    fn selector_on_a_scalar_owner_is_rejected() {
        let catalog = PathCatalog::new(["benchmark.endpoint.timeout_seconds"]);
        assert!(matches!(
            catalog.parse("benchmark[x].endpoint.timeout_seconds"),
            Err(PathError::SelectorOnScalar { .. })
        ));
    }

    #[test]
    fn with_selector_rebinds_the_list_item() {
        let path = catalog()
            .parse("benchmark.phases[@profiling].requests")
            .expect("parse");
        assert_eq!(
            path.with_selector("phases", ItemSelector::Role(PhaseRole::Warmup))
                .to_string(),
            "benchmark.phases[@warmup].requests"
        );
    }
}
