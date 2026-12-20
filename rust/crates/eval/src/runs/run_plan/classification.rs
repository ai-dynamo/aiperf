// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Original-byte plan routing; classification never grants execution or recovery authority.

use crate::capture::run_config::{EVAL_SCHEMA_ID, EVAL_SCHEMA_V2_ID};
use serde::Deserialize;

use crate::runs::run_plan::terminal::TERMINAL_PLAN_SCHEMA;

/// The `kind` tag of a scheduled run's materialized `plan.json`.
pub const SCHEDULED_PLAN_KIND: &str = "scheduled";

/// Original-byte routing fields; strict owning readers still validate the full selected document.
#[derive(Deserialize)]
pub struct PlanDiscriminator {
    /// Original authoring or terminal artifact schema.
    pub schema: Option<String>,
    /// Original optional direct/scheduled discriminator.
    pub kind: Option<String>,
}

/// Closed plan routing, not proof of a valid plan or an executable run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanArtifactKind {
    /// Native or ordinary external direct plan.
    Direct,
    /// Scheduled run plan, validated by its scheduler owner.
    Scheduled,
    /// Original package-terminal direct plan.
    Terminal,
}

/// The routing pairs this build reads: one row per accepted `(schema, kind)`.
///
/// The single owner of both the routing decision and the refusal's accepted
/// list, so a route cannot be added without the diagnostic naming it (nor
/// named without being routed). Rows sharing a schema stay adjacent, so the
/// rendered list groups them under that schema.
const ROUTES: [(&str, Option<&str>, PlanArtifactKind); 5] = [
    (EVAL_SCHEMA_ID, None, PlanArtifactKind::Direct),
    (
        EVAL_SCHEMA_ID,
        Some(SCHEDULED_PLAN_KIND),
        PlanArtifactKind::Scheduled,
    ),
    (EVAL_SCHEMA_V2_ID, None, PlanArtifactKind::Direct),
    (
        EVAL_SCHEMA_V2_ID,
        Some(SCHEDULED_PLAN_KIND),
        PlanArtifactKind::Scheduled,
    ),
    (TERMINAL_PLAN_SCHEMA, None, PlanArtifactKind::Terminal),
];

/// Refusal of ambiguous or unknown original routing bytes.
///
/// The three arms have different fixes: restore a `plan.json` that is not
/// JSON, repair one whose routing header has the wrong shape, or stop pointing
/// this release at a run authored under a schema it does not route.
///
/// The message names `plan.json` (the only file this classifier ever sees) and
/// the schema/kind pair it found, but echoes **no other field**: the routing
/// tags are version markers, not payload. A tag is quoted with Rust's debug
/// escaping, so a control sequence cannot reach a terminal, and bounded, so a
/// multi-megabyte field cannot become the diagnostic. The classifier never sees
/// a path; a caller that holds the run directory names it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlanClassificationError {
    /// The bytes do not parse as JSON.
    ///
    /// serde_json classifies a numeric literal it cannot represent (`1e400`)
    /// as a *syntax* error rather than a data error, so a well-formed document
    /// carrying one lands here too. The message therefore says the bytes do
    /// not parse instead of claiming a syntax error the operator may not have.
    NotJson,
    /// Valid JSON whose routing header has the wrong shape: a root that is not
    /// an object, a `schema` or `kind` that is not a string, or a repeated
    /// routing field.
    NotADiscriminator,
    /// The document carries a routing pair this release does not read.
    UnknownDiscriminator {
        /// The schema tag as found, quoted and bounded.
        schema: String,
        /// The kind tag as found, quoted and bounded.
        kind: String,
    },
}

impl std::fmt::Display for PlanClassificationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotJson => formatter.write_str(
                "plan.json does not parse as JSON (an incomplete or truncated document, a \
                 syntax error, trailing characters, a nesting depth over the parser's limit, \
                 or a number outside the representable range)",
            ),
            Self::NotADiscriminator => formatter.write_str(
                "plan.json is JSON but not a plan routing header (a root that is not an \
                 object, a schema or kind that is not a string, or a repeated schema or kind \
                 field)",
            ),
            Self::UnknownDiscriminator { schema, kind } => {
                write!(
                    formatter,
                    "plan.json carries schema {schema} with kind {kind}; this build reads "
                )?;
                write_accepted_routes(formatter)
            }
        }
    }
}

impl std::error::Error for PlanClassificationError {}

/// Renders [`ROUTES`] as `schema (no kind, or kind "k"), ...`, one group per
/// schema in table order.
fn write_accepted_routes(formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    let mut previous: Option<&str> = None;
    for (schema, kind, _) in ROUTES {
        if previous == Some(schema) {
            formatter.write_str(", or ")?;
        } else {
            if previous.is_some() {
                formatter.write_str("), ")?;
            }
            write!(formatter, "{schema} (")?;
        }
        match kind {
            None => formatter.write_str("no kind")?,
            Some(kind) => write!(formatter, "kind {kind:?}")?,
        }
        previous = Some(schema);
    }
    if previous.is_some() {
        formatter.write_str(")")?;
    }
    Ok(())
}

/// Longest routing tag echoed into a diagnostic; a tag longer than this is not
/// a schema or kind name.
const MAX_ECHOED_TAG_BYTES: usize = 64;

/// Renders one routing tag for a terminal: absent, quoted and bounded.
fn quoted_tag(tag: Option<&str>) -> String {
    let Some(tag) = tag else {
        return "none".to_owned();
    };
    if tag.len() <= MAX_ECHOED_TAG_BYTES {
        return format!("{tag:?}");
    }
    let mut end = MAX_ECHOED_TAG_BYTES;
    while !tag.is_char_boundary(end) {
        end -= 1;
    }
    format!("{:?}...", &tag[..end])
}

/// Classifies original bytes without collapsing duplicate fields through a Value.
pub fn classify_plan(bytes: &[u8]) -> Result<PlanArtifactKind, PlanClassificationError> {
    let header: PlanDiscriminator = serde_json::from_slice(bytes).map_err(|error| {
        // Syntax and EOF are malformed JSON; everything else from a slice is
        // a data error: well-formed JSON of the wrong shape or type, or a
        // duplicate routing field.
        if error.is_syntax() || error.is_eof() {
            PlanClassificationError::NotJson
        } else {
            PlanClassificationError::NotADiscriminator
        }
    })?;
    let (schema, kind) = (header.schema.as_deref(), header.kind.as_deref());
    ROUTES
        .iter()
        .find(|route| schema == Some(route.0) && kind == route.1)
        .map(|route| route.2)
        .ok_or_else(|| PlanClassificationError::UnknownDiscriminator {
            schema: quoted_tag(schema),
            kind: quoted_tag(kind),
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routing_is_closed_and_duplicate_original_fields_are_not_collapsed() {
        for (bytes, expected) in [
            (
                br#"{"schema":"aiperf.eval/1"}"#.as_slice(),
                PlanArtifactKind::Direct,
            ),
            (
                br#"{"schema":"aiperf.eval/2","kind":"scheduled"}"#.as_slice(),
                PlanArtifactKind::Scheduled,
            ),
            (
                br#"{"schema":"aiperf.eval.direct-terminal-plan/1"}"#.as_slice(),
                PlanArtifactKind::Terminal,
            ),
        ] {
            assert_eq!(classify_plan(bytes).unwrap(), expected);
        }
        for bytes in [
            br#"{}"#.as_slice(),
            br#"[]"#.as_slice(),
            br#"{"schema":"foreign"}"#.as_slice(),
            br#"{"schema":"aiperf.eval/1","kind":"foreign"}"#.as_slice(),
            br#"{"schema":"aiperf.eval.direct-terminal-plan/1","kind":"scheduled"}"#.as_slice(),
            br#"{"schema":"aiperf.eval.direct-terminal-plan/1","schema":"aiperf.eval/1"}"#
                .as_slice(),
            br#"{"schema":"aiperf.eval/1","kind":null,"kind":"scheduled"}"#.as_slice(),
        ] {
            assert!(classify_plan(bytes).is_err());
        }
    }

    /// The accepted list every `UnknownDiscriminator` refusal ends with.
    const ACCEPTED: &str = "aiperf.eval/1 (no kind, or kind \"scheduled\"), aiperf.eval/2 (no \
                            kind, or kind \"scheduled\"), aiperf.eval.direct-terminal-plan/1 (no \
                            kind)";

    /// The routing refusals have different fixes, so they must not share a
    /// message, and each names the file and what it found.
    ///
    /// Exact strings, not substrings: the CLI renders this `Display` verbatim
    /// (`main.rs` prints `aiperf: {error:#}`; a child refusal is printed as
    /// `aiperf: {message}`), so a substring assertion would pass on a message
    /// that had drifted back towards one collapsed sentence.
    #[test]
    fn routing_refusals_name_the_file_and_the_discriminator_they_found() {
        assert_eq!(
            classify_plan(br#"{"schema":"aiperf.eval/99","kind":"scheduled"}"#)
                .unwrap_err()
                .to_string(),
            format!(
                "plan.json carries schema \"aiperf.eval/99\" with kind \"scheduled\"; this \
                 build reads {ACCEPTED}"
            )
        );
        assert_eq!(
            classify_plan(b"{not json").unwrap_err().to_string(),
            "plan.json does not parse as JSON (an incomplete or truncated document, a \
             syntax error, trailing characters, a nesting depth over the parser's limit, \
             or a number outside the representable range)"
        );
        assert_eq!(
            classify_plan(b"[]").unwrap_err().to_string(),
            "plan.json is JSON but not a plan routing header (a root that is not an object, a \
             schema or kind that is not a string, or a repeated schema or kind field)"
        );
        // A tag that is absent is named as absent rather than rendered as `""`.
        assert_eq!(
            classify_plan(b"{}").unwrap_err().to_string(),
            format!("plan.json carries schema none with kind none; this build reads {ACCEPTED}")
        );
        // The causes never render the same sentence.
        let rendered = [
            br#"{"schema":"aiperf.eval/99"}"#.as_slice(),
            b"not json".as_slice(),
            br#"{"schema":5}"#.as_slice(),
        ]
        .map(|bytes| classify_plan(bytes).unwrap_err().to_string());
        assert_ne!(rendered[0], rendered[1]);
        assert_ne!(rendered[0], rendered[2]);
        assert_ne!(rendered[1], rendered[2]);
    }

    /// A number serde_json cannot represent is reported by serde_json as a
    /// *syntax* error, so a well-formed document carrying one takes the
    /// malformed arm. The arm's message says the bytes do not parse instead of
    /// asserting a syntax error the operator does not have.
    #[test]
    fn an_unrepresentable_number_is_not_reported_as_a_syntax_error() {
        let error = classify_plan(br#"{"schema":1e400}"#).unwrap_err();
        assert_eq!(error, PlanClassificationError::NotJson);
        assert_eq!(
            error.to_string(),
            "plan.json does not parse as JSON (an incomplete or truncated document, a \
             syntax error, trailing characters, a nesting depth over the parser's limit, \
             or a number outside the representable range)"
        );
    }

    /// Well-formed JSON of the wrong shape is not reported as invalid JSON:
    /// the operator would chase a syntax error that does not exist.
    #[test]
    fn wrong_shape_json_is_not_reported_as_invalid_json() {
        for bytes in [
            b"{not json".as_slice(),
            b"".as_slice(),
            br#"{"schema":"aiperf.eval/1""#.as_slice(),
            br#"{"schema":"aiperf.eval/1"} trailing"#.as_slice(),
        ] {
            assert_eq!(
                classify_plan(bytes),
                Err(PlanClassificationError::NotJson),
                "{}",
                String::from_utf8_lossy(bytes)
            );
        }
        for bytes in [
            b"[]".as_slice(),
            br#""text""#.as_slice(),
            b"5".as_slice(),
            br#"{"schema":5}"#.as_slice(),
            br#"{"schema":"aiperf.eval/1","kind":["scheduled"]}"#.as_slice(),
            br#"{"schema":"aiperf.eval/1","schema":"aiperf.eval/1"}"#.as_slice(),
        ] {
            assert_eq!(
                classify_plan(bytes),
                Err(PlanClassificationError::NotADiscriminator),
                "{}",
                String::from_utf8_lossy(bytes)
            );
        }
    }

    /// The accepted list is rendered from the routing table, so every route
    /// this build takes is named, under the kind it requires, exactly once.
    #[test]
    fn the_refusal_names_every_route_this_build_reads() {
        let message = classify_plan(br#"{"schema":"foreign"}"#)
            .unwrap_err()
            .to_string();
        let (_, accepted) = message
            .split_once("; this build reads ")
            .expect("the refusal lists the accepted routes");
        for (schema, kind, artifact) in ROUTES {
            let document = match kind {
                None => serde_json::json!({ "schema": schema }),
                Some(kind) => serde_json::json!({ "schema": schema, "kind": kind }),
            };
            assert_eq!(
                classify_plan(document.to_string().as_bytes()),
                Ok(artifact),
                "{document}"
            );
            assert_eq!(
                accepted.matches(&format!("{schema} (")).count(),
                1,
                "{schema} is named once, as one group: {accepted}"
            );
            let group = accepted
                .split_once(&format!("{schema} ("))
                .and_then(|(_, rest)| rest.split_once(')'))
                .map(|(group, _)| group)
                .unwrap_or_default();
            let named = match kind {
                None => "no kind".to_owned(),
                Some(kind) => format!("kind {kind:?}"),
            };
            assert!(
                group.split(", or ").any(|entry| entry == named),
                "{schema} is listed with {named}: {accepted}"
            );
        }
    }

    /// A terminal plan that also states a kind is refused because of the
    /// kind, so the accepted list must not present the terminal schema as
    /// accepted unqualified.
    #[test]
    fn a_terminal_schema_with_a_kind_is_told_the_terminal_route_takes_no_kind() {
        let plan = br#"{"schema":"aiperf.eval.direct-terminal-plan/1","kind":"scheduled"}"#;
        let message = classify_plan(plan).unwrap_err().to_string();
        assert!(
            message.ends_with("aiperf.eval.direct-terminal-plan/1 (no kind)"),
            "{message}"
        );
    }

    /// A routing tag is quoted with debug escaping and bounded, so neither a
    /// control sequence nor a multi-megabyte field can become the diagnostic.
    #[test]
    fn echoed_routing_tags_are_escaped_and_bounded() {
        let message = classify_plan(b"{\"schema\":\"\\u001b[31mred\"}")
            .unwrap_err()
            .to_string();
        assert!(
            !message.contains('\u{1b}'),
            "a control sequence reached the diagnostic: {message:?}"
        );
        assert!(
            message.contains("\\u{1b}[31mred"),
            "the tag is quoted with debug escaping: {message}"
        );

        let long = format!(r#"{{"schema":"{}"}}"#, "s".repeat(4096));
        let message = classify_plan(long.as_bytes()).unwrap_err().to_string();
        assert!(
            message.len() < 512,
            "a long tag must be bounded, got {} bytes: {message}",
            message.len()
        );
        assert!(
            message.contains("..."),
            "the truncation is visible: {message}"
        );

        // A multibyte character straddling the bound backs off to the last
        // whole character rather than splitting it.
        let kept = "a".repeat(MAX_ECHOED_TAG_BYTES - 1);
        let straddling = format!("{kept}\u{e9}");
        assert!(!straddling.is_char_boundary(MAX_ECHOED_TAG_BYTES));
        let plan = format!(r#"{{"schema":"{straddling}"}}"#);
        let message = classify_plan(plan.as_bytes()).unwrap_err().to_string();
        assert!(
            message.contains(&format!("schema \"{kept}\"... with kind")),
            "{message}"
        );
        assert!(!message.contains('\u{e9}'), "{message}");
    }
}
