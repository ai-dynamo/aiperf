// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Bounded event-level YAML anchor policy before owned deserialization.
//!
//! Two policies share one libyaml event pass:
//!
//! - [`guard_yaml_source`] refuses every anchor and alias. `aiperf kube show`
//!   keeps this documented guard for user-provided AIPerfJob YAML.
//! - [`guard_config_v2_yaml_source`] matches the pinned Python Config-v2
//!   loader. PyYAML resolves anchors and aliases, but AIPerf's strict mapping
//!   constructor plus `_detect_cycles_or_depth` accept only the scalar form:
//!   an alias whose target is a mapping or sequence is refused as a cyclic
//!   alias, and the implicit `merge`/`value` tags have no constructor, so a
//!   plain `<<` or `=` is refused wherever it appears.
//!
//! Both policies run before `serde_yaml` owns the tree, so the accepted
//! scalar aliases are resolved by `serde_yaml`'s own alias machinery under the
//! expansion budget below.

use std::collections::HashMap;
use std::ffi::CStr;
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use unsafe_libyaml::{
    YAML_ALIAS_EVENT, YAML_DOCUMENT_START_EVENT, YAML_MAPPING_START_EVENT, YAML_NO_EVENT,
    YAML_PLAIN_SCALAR_STYLE, YAML_SCALAR_EVENT, YAML_SEQUENCE_START_EVENT, YAML_STREAM_END_EVENT,
    YAML_UTF8_ENCODING, yaml_event_delete, yaml_event_t, yaml_parser_delete,
    yaml_parser_initialize, yaml_parser_parse, yaml_parser_set_encoding,
    yaml_parser_set_input_string, yaml_parser_t,
};

const MAX_YAML_BYTES: usize = aiperf_core::protocol::execute::MAX_EXECUTE_REQUEST_BYTES;
const MAX_YAML_EVENTS: usize = 1_000_000;
const MAX_SCAN_TIME: Duration = Duration::from_secs(60);
/// Total bytes an accepted alias may re-materialize.
///
/// PyYAML shares one object per alias, so the oracle pays nothing for a
/// repeated scalar; `serde_yaml` re-deserializes the anchored event for each
/// alias, so a small anchored scalar repeated across a large document could
/// otherwise allocate far more than the bounded source it came from. The
/// budget mirrors [`MAX_YAML_BYTES`]: an accepted document never expands past
/// the size the source was already allowed to be. A zero-length anchored
/// scalar charges nothing here; that case is bounded by [`MAX_YAML_EVENTS`]
/// and by `serde_yaml`'s own repetition limit instead.
const MAX_ALIAS_EXPANSION_BYTES: u64 = MAX_YAML_BYTES as u64;

/// How the event pass treats anchors and aliases.
#[derive(Copy, Clone, PartialEq, Eq)]
enum AnchorPolicy {
    /// Refuse every anchor and alias event.
    RejectAll,
    /// Match the pinned Python Config-v2 loader: scalar anchors and aliases
    /// resolve; container aliases, duplicate anchor names and the implicit
    /// `merge`/`value` tags are refused.
    OracleConfigV2,
}

/// One anchor definition seen in the event stream.
struct AnchorRecord {
    /// Whether the anchor names a mapping or sequence. The oracle rejects any
    /// alias whose target is a container — `_detect_cycles_or_depth` treats
    /// the repeated container identity as a cyclic alias — so the guard needs
    /// the target's shape, not its content.
    is_container: bool,
    /// The anchored scalar's byte length, charged against the expansion budget
    /// for every alias that re-materializes it.
    scalar_bytes: u64,
}

struct EventParser<'input> {
    parser: Box<MaybeUninit<yaml_parser_t>>,
    _input: PhantomData<&'input str>,
}

impl<'input> EventParser<'input> {
    fn new(input: &'input str) -> Result<Self> {
        let mut parser = Box::new(MaybeUninit::<yaml_parser_t>::uninit());
        // SAFETY: the boxed parser has a stable address; initialization precedes
        // every other parser operation, and the input borrow outlives its Drop.
        unsafe {
            ensure!(
                !yaml_parser_initialize(parser.as_mut_ptr()).fail,
                "initialize YAML event parser"
            );
            yaml_parser_set_encoding(parser.as_mut_ptr(), YAML_UTF8_ENCODING);
            yaml_parser_set_input_string(parser.as_mut_ptr(), input.as_ptr(), input.len() as u64);
        }
        Ok(Self {
            parser,
            _input: PhantomData,
        })
    }

    fn next(&mut self) -> Result<ParsedEvent> {
        let mut event = MaybeUninit::<yaml_event_t>::uninit();
        // SAFETY: the parser was initialized, its borrowed input is still live,
        // and parse initializes the event on success; ParsedEvent owns its cleanup.
        unsafe {
            if yaml_parser_parse(self.parser.as_mut_ptr(), event.as_mut_ptr()).fail {
                // Surface libyaml's problem text and 1-based
                // line/column instead of a bare "scan failed" — a syntax
                // error must name where the document broke.
                let parser = self.parser.assume_init_ref();
                let problem = if parser.problem.is_null() {
                    "invalid YAML".to_owned()
                } else {
                    // unsafe-libyaml 0.2.11 declares `problem` through its own
                    // libc shim with a hardcoded `c_char = i8` (src/lib.rs),
                    // while `CStr::from_ptr` takes the platform `c_char` —
                    // `u8` on aarch64-linux, where the uncasted pointer is an
                    // E0308. The cast is a signedness no-op on the bytes.
                    std::ffi::CStr::from_ptr(parser.problem as *const std::ffi::c_char)
                        .to_string_lossy()
                        .into_owned()
                };
                bail!(
                    "scan YAML events before deserialization: {problem} at line {} column {}",
                    parser.problem_mark.line + 1,
                    parser.problem_mark.column + 1,
                );
            }
            Ok(ParsedEvent(event.assume_init()))
        }
    }
}

impl Drop for EventParser<'_> {
    fn drop(&mut self) {
        // SAFETY: new initialized this stable boxed parser exactly once; Drop
        // runs before the input it borrows can be released.
        unsafe { yaml_parser_delete(self.parser.as_mut_ptr()) };
    }
}

struct ParsedEvent(yaml_event_t);

/// The anchor-relevant shape of one parsed event.
///
/// `Other` covers stream/document boundaries and collection ends, which carry
/// no anchor and no alias.
enum EventFacts<'event> {
    Other,
    Scalar {
        anchor: Option<&'event CStr>,
        /// The scalar's resolved tag, absent when it is implicit.
        tag: Option<&'event CStr>,
        value: &'event [u8],
        /// The scalar is written in plain style with no explicit tag, which is
        /// the only form PyYAML's implicit resolver can tag as `merge`/`value`.
        is_implicit_plain: bool,
    },
    ContainerStart {
        anchor: Option<&'event CStr>,
        /// The collection's resolved tag, absent when it is implicit.
        tag: Option<&'event CStr>,
    },
    Alias {
        /// libyaml always names an alias; the option keeps a malformed event
        /// fail-closed instead of dereferencing a null pointer.
        anchor: Option<&'event CStr>,
    },
}

/// Borrow an event's optional anchor name.
///
/// # Safety
///
/// `anchor` must be null or a NUL-terminated string owned by an event that
/// outlives the returned borrow.
unsafe fn optional_anchor<'event>(anchor: *mut u8) -> Option<&'event CStr> {
    if anchor.is_null() {
        None
    } else {
        // SAFETY: the caller guarantees a NUL-terminated event-owned string.
        // The cast is the same signedness no-op documented in
        // `EventParser::next`.
        Some(unsafe { CStr::from_ptr(anchor as *const std::ffi::c_char) })
    }
}

impl ParsedEvent {
    fn facts(&self) -> EventFacts<'_> {
        // SAFETY: the event type identifies the active union member; the
        // returned borrows live for `&self`, and the event's buffers are freed
        // only when the event is dropped. For a scalar event libyaml
        // guarantees `value` is non-null and valid for `length` bytes whenever
        // `length > 0`; the empty case is short-circuited rather than relying
        // on `from_raw_parts` tolerating a zero-length read.
        unsafe {
            match self.0.type_ {
                YAML_ALIAS_EVENT => EventFacts::Alias {
                    anchor: optional_anchor(self.0.data.alias.anchor),
                },
                YAML_SCALAR_EVENT => {
                    let scalar = &self.0.data.scalar;
                    EventFacts::Scalar {
                        anchor: optional_anchor(scalar.anchor),
                        tag: optional_anchor(scalar.tag),
                        value: if scalar.length == 0 {
                            &[]
                        } else {
                            std::slice::from_raw_parts(scalar.value, scalar.length as usize)
                        },
                        is_implicit_plain: scalar.plain_implicit
                            && scalar.tag.is_null()
                            && scalar.style == YAML_PLAIN_SCALAR_STYLE,
                    }
                }
                YAML_SEQUENCE_START_EVENT => EventFacts::ContainerStart {
                    anchor: optional_anchor(self.0.data.sequence_start.anchor),
                    tag: optional_anchor(self.0.data.sequence_start.tag),
                },
                YAML_MAPPING_START_EVENT => EventFacts::ContainerStart {
                    anchor: optional_anchor(self.0.data.mapping_start.anchor),
                    tag: optional_anchor(self.0.data.mapping_start.tag),
                },
                _ => EventFacts::Other,
            }
        }
    }
}

impl Drop for ParsedEvent {
    fn drop(&mut self) {
        // SAFETY: yaml_parser_parse initialized this event on success and this
        // wrapper uniquely owns its buffers until they are freed exactly once.
        unsafe { yaml_event_delete(&raw mut self.0) };
    }
}

/// Record one anchor definition, refusing a repeated name.
///
/// PyYAML's composer refuses a second definition of the same anchor name
/// (`found duplicate anchor`); `serde_yaml` silently keeps the last one, so
/// the guard has to own this rule for the Config-v2 policy.
fn define_anchor(
    anchors: &mut HashMap<String, AnchorRecord>,
    anchor: &CStr,
    is_container: bool,
    scalar_bytes: u64,
    owner: &str,
    position: (u64, u64),
) -> Result<()> {
    let name = anchor.to_string_lossy().into_owned();
    ensure!(
        !anchors.contains_key(&name),
        "{owner} YAML anchor '{name}' is defined more than once at line {} column {}",
        position.0,
        position.1
    );
    anchors.insert(
        name,
        AnchorRecord {
            is_container,
            scalar_bytes,
        },
    );
    Ok(())
}

/// The implicit `merge` tag PyYAML resolves a plain `<<` to.
const MERGE_TAG: &[u8] = b"tag:yaml.org,2002:merge";
/// The implicit `value` tag PyYAML resolves a plain `=` to.
const VALUE_TAG: &[u8] = b"tag:yaml.org,2002:value";

/// Whether an event carries `expected` as its resolved tag.
fn is_merge_or_value_tag(tag: Option<&CStr>, expected: &[u8]) -> bool {
    tag.is_some_and(|tag| tag.to_bytes() == expected)
}

/// Apply one event's anchor policy.
///
/// `position` is the event's 1-based line and column, used to make a refusal
/// locatable in a large config.
fn check_anchors(
    facts: EventFacts<'_>,
    policy: AnchorPolicy,
    reject_value_tags: bool,
    anchors: &mut HashMap<String, AnchorRecord>,
    expanded_bytes: &mut u64,
    owner: &str,
    position: (u64, u64),
) -> Result<()> {
    if policy == AnchorPolicy::RejectAll {
        let found = match facts {
            EventFacts::Other => false,
            EventFacts::Alias { .. } => true,
            EventFacts::Scalar { anchor, .. } | EventFacts::ContainerStart { anchor, .. } => {
                anchor.is_some()
            }
        };
        ensure!(!found, "{owner} YAML anchors and aliases are not supported");
        return Ok(());
    }
    match facts {
        EventFacts::Other => Ok(()),
        EventFacts::Alias { anchor } => {
            let Some(anchor) = anchor else {
                return Ok(());
            };
            let name = anchor.to_string_lossy();
            let Some(record) = anchors.get(name.as_ref()) else {
                // An undefined alias is a resolution error, not a policy one:
                // `serde_yaml` reports it as an unknown anchor with its own
                // position.
                return Ok(());
            };
            ensure!(
                !record.is_container,
                "{owner} YAML aliases to mappings or sequences are not supported at line {} column {}",
                position.0,
                position.1
            );
            *expanded_bytes = expanded_bytes.saturating_add(record.scalar_bytes);
            ensure!(
                *expanded_bytes <= MAX_ALIAS_EXPANSION_BYTES,
                "{owner} YAML alias expansion exceeds the {} MiB limit at line {} column {}",
                MAX_ALIAS_EXPANSION_BYTES / (1024 * 1024),
                position.0,
                position.1
            );
            Ok(())
        }
        EventFacts::Scalar {
            anchor,
            tag,
            value,
            is_implicit_plain,
        } => {
            if let Some(anchor) = anchor {
                define_anchor(anchors, anchor, false, value.len() as u64, owner, position)?;
            }
            // PyYAML resolves a plain `<<` to the `merge` tag and a plain `=`
            // to the `value` tag; an explicit `!!merge`/`!!value` tag names the
            // same tag directly. AIPerf's strict mapping constructor registers
            // no constructor for either, so both are refused wherever they
            // appear — as a key, a value, or a sequence item. The check is
            // skipped for text this process re-emitted: `serde_yaml::to_string`
            // writes a `"="` or `"<<"` string in plain style, which libyaml
            // re-tags the same way, so re-applying it would refuse a value the
            // authored source quoted.
            if reject_value_tags {
                let names_merge = is_merge_or_value_tag(tag, MERGE_TAG)
                    || (is_implicit_plain && value == b"<<".as_slice());
                let names_value = is_merge_or_value_tag(tag, VALUE_TAG)
                    || (is_implicit_plain && value == b"=".as_slice());
                ensure!(
                    !names_merge,
                    "{owner} YAML merge tag '<<' is not supported at line {} column {}",
                    position.0,
                    position.1
                );
                ensure!(
                    !names_value,
                    "{owner} YAML value tag '=' is not supported at line {} column {}",
                    position.0,
                    position.1
                );
            }
            Ok(())
        }
        EventFacts::ContainerStart { anchor, tag } => {
            // A collection can carry the same `merge`/`value` tag explicitly
            // (`!!merge {..}`, `!<tag:yaml.org,2002:value> [..]`); the oracle
            // has no constructor for the tag on any node kind, so it is
            // refused here too.
            if reject_value_tags {
                ensure!(
                    !is_merge_or_value_tag(tag, MERGE_TAG),
                    "{owner} YAML merge tag '<<' is not supported at line {} column {}",
                    position.0,
                    position.1
                );
                ensure!(
                    !is_merge_or_value_tag(tag, VALUE_TAG),
                    "{owner} YAML value tag '=' is not supported at line {} column {}",
                    position.0,
                    position.1
                );
            }
            if let Some(anchor) = anchor {
                define_anchor(anchors, anchor, true, 0, owner, position)?;
            }
            Ok(())
        }
    }
}

fn scan_yaml_source<'a>(
    text: &'a str,
    owner: &str,
    policy: AnchorPolicy,
    reject_value_tags: bool,
) -> Result<&'a str> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    ensure!(
        text.len() <= MAX_YAML_BYTES,
        "{owner} YAML exceeds the {MAX_YAML_BYTES} byte limit"
    );
    let mut parser = EventParser::new(text)?;
    let mut anchors = HashMap::new();
    let mut expanded_bytes = 0u64;
    let started = Instant::now();
    for _ in 0..MAX_YAML_EVENTS {
        ensure!(
            started.elapsed() <= MAX_SCAN_TIME,
            "{owner} YAML event scan exceeded its time limit"
        );
        let event = parser
            .next()
            .with_context(|| format!("scan {owner} YAML before deserialization"))?;
        ensure!(
            started.elapsed() <= MAX_SCAN_TIME,
            "{owner} YAML event scan exceeded its time limit"
        );
        // Anchors are per document: PyYAML's composer resets its anchor map at
        // each document boundary, so a name reused by a later document is not a
        // duplicate. Without this reset a multi-document source reports
        // "defined more than once" instead of the parser's single-document
        // error.
        if event.0.type_ == YAML_DOCUMENT_START_EVENT {
            anchors.clear();
        }
        check_anchors(
            event.facts(),
            policy,
            reject_value_tags,
            &mut anchors,
            &mut expanded_bytes,
            owner,
            (event.0.start_mark.line + 1, event.0.start_mark.column + 1),
        )?;
        if event.0.type_ == YAML_STREAM_END_EVENT {
            return Ok(text);
        }
        ensure!(
            event.0.type_ != YAML_NO_EVENT,
            "{owner} YAML event scan ended without a stream end"
        );
    }
    bail!("{owner} YAML event scan exceeded the {MAX_YAML_EVENTS} event limit")
}

/// Refuse every YAML anchor and alias.
///
/// Used where the product contract keeps the strict guard, notably
/// `aiperf kube show` user-provided AIPerfJob YAML.
pub fn guard_yaml_source<'a>(text: &'a str, owner: &str) -> Result<&'a str> {
    scan_yaml_source(text, owner, AnchorPolicy::RejectAll, true)
}

/// Apply the pinned Python Config-v2 anchor and alias policy.
///
/// Accepted documents are returned unchanged: `serde_yaml` resolves the
/// scalar aliases this pass admits.
pub fn guard_config_v2_yaml_source(text: &str) -> Result<&str> {
    scan_yaml_source(text, "Config-v2", AnchorPolicy::OracleConfigV2, true)
}

/// Apply the Config-v2 anchor policy to text this process re-emitted.
///
/// The merge/value tag check is skipped. `serde_yaml::to_string` writes a
/// `"="` or `"<<"` string in plain style, which libyaml re-tags as the YAML 1.1
/// value/merge tag, so re-applying the authored-source check to our own
/// round-trip would refuse a value the authored source quoted.
pub fn guard_config_v2_rendered_yaml_source(text: &str) -> Result<&str> {
    scan_yaml_source(text, "Config-v2", AnchorPolicy::OracleConfigV2, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config_v2(text: &str) -> Result<&str> {
        guard_config_v2_yaml_source(text)
    }

    #[test]
    fn config_v2_policy_accepts_scalar_anchors_and_aliases() {
        // Oracle: PyYAML resolves these and `_detect_cycles_or_depth` only
        // tracks container identity, so a scalar alias is accepted.
        for source in [
            "benchmark:\n  model: &m gpt-4\n  endpoint:\n    model: *m\n",
            "phases: [&p 1, *p]\n",
            "&k name: v\nother: *k\n",
            "a: &q \"hello\"\nb: *q\n",
            // An anchored container that is never aliased appears once, so the
            // oracle's identity walk never sees it twice.
            "benchmark:\n  endpoint: &e\n    model: gpt-4\n",
            // Quoted markers are not implicit plain scalars.
            "a: '<<'\n",
            "a: \"=\"\n",
            "a: <<<\n",
        ] {
            assert!(config_v2(source).is_ok(), "{source:?}");
        }
    }

    #[test]
    fn config_v2_policy_refuses_container_aliases() {
        // Oracle: any alias whose target is a mapping or sequence duplicates a
        // container identity, which `_detect_cycles_or_depth` reports as a
        // cyclic alias — acyclic or not.
        for source in [
            "a: &c [1, 2]\nb: *c\n",
            "a: &c {x: 1}\nb: [*c]\n",
            "a: &a\n  b: *a\n",
        ] {
            let error = config_v2(source).expect_err("reject a container alias");
            assert!(
                error
                    .to_string()
                    .contains("aliases to mappings or sequences are not supported"),
                "{source:?}: {error:#}"
            );
        }
    }

    #[test]
    fn config_v2_policy_refuses_duplicate_anchor_names() {
        let error = config_v2("a: &x one\nb: &x two\n").expect_err("reject a duplicate anchor");
        let rendered = error.to_string();
        assert!(
            rendered.contains("anchor 'x' is defined more than once"),
            "{rendered}"
        );
        // The refusal names where the second definition is, matching the
        // oracle's own line/column report.
        assert!(rendered.contains("at line 2 column "), "{rendered}");
    }

    #[test]
    fn config_v2_policy_refuses_merge_and_value_plain_scalars() {
        // Oracle: PyYAML resolves a plain `<<` to the `merge` tag and a plain
        // `=` to the `value` tag; the strict mapping constructor registers no
        // constructor for either, so both fail wherever they appear.
        for source in ["a: <<\n", "a: [<<]\n", "benchmark:\n  <<: {x: 1}\n"] {
            let error = config_v2(source).expect_err("reject a merge key");
            assert!(
                error
                    .to_string()
                    .contains("merge tag '<<' is not supported"),
                "{source:?}: {error:#}"
            );
        }
        for source in ["a: =\n", "a: [=]\n"] {
            let error = config_v2(source).expect_err("reject a value key");
            assert!(
                error.to_string().contains("value tag '=' is not supported"),
                "{source:?}: {error:#}"
            );
        }
        // An explicit `!!merge`/`!!value` tag names the same tag PyYAML's
        // resolver would have produced, and the oracle refuses those too
        // because the tag has no constructor either way.
        for source in ["a: !!merge <<\n", "a: !<tag:yaml.org,2002:merge> x\n"] {
            let error = config_v2(source).expect_err("reject an explicit merge tag");
            assert!(
                error
                    .to_string()
                    .contains("merge tag '<<' is not supported"),
                "{source:?}: {error:#}"
            );
        }
        for source in ["a: !!value =\n", "a: !<tag:yaml.org,2002:value> x\n"] {
            let error = config_v2(source).expect_err("reject an explicit value tag");
            assert!(
                error.to_string().contains("value tag '=' is not supported"),
                "{source:?}: {error:#}"
            );
        }
        // A collection can carry the same tag; the oracle has no constructor
        // for the tag on any node kind.
        for source in ["a: !!merge {x: 1}\n", "a: !<tag:yaml.org,2002:merge> [1]\n"] {
            let error = config_v2(source).expect_err("reject a merge-tagged collection");
            assert!(
                error
                    .to_string()
                    .contains("merge tag '<<' is not supported"),
                "{source:?}: {error:#}"
            );
        }
        for source in ["a: !!value [1]\n", "a: !<tag:yaml.org,2002:value> {x: 1}\n"] {
            let error = config_v2(source).expect_err("reject a value-tagged collection");
            assert!(
                error.to_string().contains("value tag '=' is not supported"),
                "{source:?}: {error:#}"
            );
        }
    }

    #[test]
    fn config_v2_policy_bounds_alias_expansion() {
        // `serde_yaml` re-materializes the anchored scalar for every alias, so
        // a small anchor repeated across a large document must not expand past
        // the source budget. The source here stays far below the limit while
        // the expansion charge does not.
        let scalar = "x".repeat(1024);
        let mut source = format!("a: &a {scalar}\n");
        for index in 0..70_000 {
            source.push_str(&format!("b{index}: *a\n"));
        }
        assert!(source.len() < MAX_YAML_BYTES);
        let error = config_v2(&source).expect_err("reject unbounded alias expansion");
        let rendered = error.to_string();
        assert!(rendered.contains("alias expansion exceeds"), "{rendered}");
        assert!(rendered.contains("at line "), "{rendered}");
    }

    #[test]
    fn strict_guard_still_refuses_every_anchor_and_alias() {
        for source in [
            "a: &s one\n",
            "a: *s\n",
            "a: &c [1]\n",
            "a: &s one\nb: *s\n",
        ] {
            let error =
                guard_yaml_source(source, "AIPerfJob").expect_err("reject every anchor and alias");
            assert!(
                error
                    .to_string()
                    .contains("anchors and aliases are not supported"),
                "{source:?}: {error:#}"
            );
        }
    }
}
