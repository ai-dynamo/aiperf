// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Private skill-metadata projection under PyYAML 6.0.3 scalar resolution.
//!
//! Events retain quoting, explicit tags and anchor identity before resolution;
//! serde_yaml's YAML 1.2 values cannot recover those facts. This is not a public
//! YAML loader. Only name/description text and Python-falsey metadata are exposed.
//! Resolver order and merge precedence follow PyYAML at Harbor c3cc's
//! locked PyYAML 6.0.3 dependency.

use std::{collections::BTreeMap, ffi::CStr, marker::PhantomData, mem::MaybeUninit};

use unsafe_libyaml::{
    YAML_ALIAS_EVENT, YAML_DOCUMENT_END_EVENT, YAML_DOCUMENT_START_EVENT, YAML_MAPPING_END_EVENT,
    YAML_MAPPING_START_EVENT, YAML_SCALAR_EVENT, YAML_SEQUENCE_END_EVENT,
    YAML_SEQUENCE_START_EVENT, YAML_STREAM_END_EVENT, YAML_STREAM_START_EVENT, YAML_UTF8_ENCODING,
    yaml_event_delete, yaml_event_t, yaml_parser_delete, yaml_parser_initialize, yaml_parser_parse,
    yaml_parser_set_encoding, yaml_parser_set_input_string, yaml_parser_t,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tag {
    Str,
    Null,
    Bool,
    Int,
    Float,
    Timestamp,
    Binary,
    Seq,
    Map,
    Set,
    Omap,
    Pairs,
    Merge,
    Value,
    Unknown,
}

impl Tag {
    fn scalar(self) -> bool {
        matches!(
            self,
            Self::Str
                | Self::Null
                | Self::Bool
                | Self::Int
                | Self::Float
                | Self::Timestamp
                | Self::Binary
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Failure {
    // A yaml.YAMLError is caught by Terminus-2 and makes this file non-discoverable.
    Yaml,
    // Constructor/serialization failures outside yaml.YAMLError fail the trial.
    Metadata,
}

type Parsed<T> = Result<T, Failure>;

enum Event {
    Stream,
    Document,
    EndDocument,
    EndStream,
    Scalar {
        anchor: Option<String>,
        tag: Tag,
        text: String,
    },
    Sequence {
        anchor: Option<String>,
        tag: Tag,
    },
    Mapping {
        anchor: Option<String>,
        tag: Tag,
    },
    EndSequence,
    EndMapping,
    Alias(String),
}

struct Parser<'input> {
    raw: Box<MaybeUninit<yaml_parser_t>>,
    _input: PhantomData<&'input str>,
}

impl<'input> Parser<'input> {
    fn new(input: &'input str) -> Parsed<Self> {
        let mut raw = Box::new(MaybeUninit::<yaml_parser_t>::uninit());
        // SAFETY: the parser address is stable, initialization precedes use,
        // and its input borrow outlives every parser operation and Drop.
        unsafe {
            if yaml_parser_initialize(raw.as_mut_ptr()).fail {
                return Err(Failure::Yaml);
            }
            yaml_parser_set_encoding(raw.as_mut_ptr(), YAML_UTF8_ENCODING);
            yaml_parser_set_input_string(raw.as_mut_ptr(), input.as_ptr(), input.len() as u64);
        }
        Ok(Self {
            raw,
            _input: PhantomData,
        })
    }

    fn next(&mut self) -> Parsed<Event> {
        let mut raw = MaybeUninit::<yaml_event_t>::uninit();
        // SAFETY: parser and input remain live. A successful parse initializes
        // exactly one event, whose allocated buffers EventOwner releases once.
        unsafe {
            if yaml_parser_parse(self.raw.as_mut_ptr(), raw.as_mut_ptr()).fail {
                return Err(Failure::Yaml);
            }
            let event = EventOwner(raw.assume_init());
            Ok(match event.0.type_ {
                YAML_STREAM_START_EVENT => Event::Stream,
                YAML_DOCUMENT_START_EVENT => Event::Document,
                YAML_DOCUMENT_END_EVENT => Event::EndDocument,
                YAML_STREAM_END_EVENT => Event::EndStream,
                YAML_ALIAS_EVENT => {
                    Event::Alias(c_string(event.0.data.alias.anchor)?.ok_or(Failure::Yaml)?)
                }
                YAML_SCALAR_EVENT => {
                    let scalar = event.0.data.scalar;
                    let length = usize::try_from(scalar.length).map_err(|_| Failure::Yaml)?;
                    let bytes = if length == 0 {
                        &[]
                    } else {
                        std::slice::from_raw_parts(scalar.value, length)
                    };
                    let text = std::str::from_utf8(bytes)
                        .map_err(|_| Failure::Yaml)?
                        .to_owned();
                    let explicit = c_string(scalar.tag)?;
                    Event::Scalar {
                        anchor: c_string(scalar.anchor)?,
                        tag: scalar_tag(&text, explicit.as_deref(), scalar.plain_implicit),
                        text,
                    }
                }
                YAML_SEQUENCE_START_EVENT => {
                    let start = event.0.data.sequence_start;
                    Event::Sequence {
                        anchor: c_string(start.anchor)?,
                        tag: collection_tag(c_string(start.tag)?.as_deref(), Tag::Seq),
                    }
                }
                YAML_MAPPING_START_EVENT => {
                    let start = event.0.data.mapping_start;
                    Event::Mapping {
                        anchor: c_string(start.anchor)?,
                        tag: collection_tag(c_string(start.tag)?.as_deref(), Tag::Map),
                    }
                }
                YAML_SEQUENCE_END_EVENT => Event::EndSequence,
                YAML_MAPPING_END_EVENT => Event::EndMapping,
                _ => return Err(Failure::Yaml),
            })
        }
    }
}

// SAFETY: callers pass only the null or nul-terminated live string pointers
// belonging to the active libyaml event, and copy them before its owner drops.
unsafe fn c_string(pointer: *const u8) -> Parsed<Option<String>> {
    if pointer.is_null() {
        return Ok(None);
    }
    // SAFETY: upheld by this function's callers as documented above; the cast
    // handles unsafe-libyaml's c_char convention on both x86 and aarch64.
    let value = unsafe { CStr::from_ptr(pointer.cast()) };
    Ok(Some(value.to_str().map_err(|_| Failure::Yaml)?.to_owned()))
}

impl Drop for Parser<'_> {
    fn drop(&mut self) {
        // SAFETY: new initialized this parser once at its stable boxed address.
        unsafe { yaml_parser_delete(self.raw.as_mut_ptr()) };
    }
}

struct EventOwner(yaml_event_t);
impl Drop for EventOwner {
    fn drop(&mut self) {
        // SAFETY: this uniquely owned successful event is released exactly once.
        unsafe { yaml_event_delete(&raw mut self.0) };
    }
}

enum Kind {
    Scalar(String),
    Sequence(Vec<usize>),
    Mapping(Vec<(usize, usize)>),
}

struct Node {
    tag: Tag,
    kind: Kind,
}

struct Frame {
    node: usize,
    key: Option<usize>,
}

struct Document {
    nodes: Vec<Node>,
    root: usize,
    // PyYAML caches constructed objects by node identity. Preserve scalar
    // results before a later mapping-key normalization can retag aliases.
    scalars: Vec<Option<Option<String>>>,
    flattened: Vec<bool>,
}

impl Document {
    fn parse(input: &str) -> Parsed<Self> {
        let mut parser = Parser::new(input)?;
        let mut nodes: Vec<Node> = Vec::new();
        let mut anchors: BTreeMap<String, usize> = BTreeMap::new();
        let mut stack: Vec<Frame> = Vec::new();
        let mut root = None;
        let mut documents = 0;
        let mut ended = false;
        loop {
            let event = parser.next()?;
            let (kind, tag, anchor, opens) = match event {
                Event::Stream => continue,
                Event::Document => {
                    documents += 1;
                    if documents != 1 {
                        return Err(Failure::Yaml);
                    }
                    continue;
                }
                Event::EndDocument => {
                    if !stack.is_empty() {
                        return Err(Failure::Yaml);
                    }
                    ended = true;
                    continue;
                }
                Event::EndStream => break,
                Event::EndSequence | Event::EndMapping => {
                    let frame = stack.pop().ok_or(Failure::Yaml)?;
                    if frame.key.is_some() {
                        return Err(Failure::Yaml);
                    }
                    let matches = matches!(
                        (&nodes[frame.node].kind, &event),
                        (Kind::Sequence(_), Event::EndSequence)
                            | (Kind::Mapping(_), Event::EndMapping)
                    );
                    if !matches {
                        return Err(Failure::Yaml);
                    }
                    continue;
                }
                Event::Alias(anchor) => {
                    let id = *anchors.get(&anchor).ok_or(Failure::Yaml)?;
                    attach(&mut nodes, &mut stack, &mut root, id)?;
                    continue;
                }
                Event::Scalar { anchor, tag, text } => (Kind::Scalar(text), tag, anchor, false),
                Event::Sequence { anchor, tag } => (Kind::Sequence(Vec::new()), tag, anchor, true),
                Event::Mapping { anchor, tag } => (Kind::Mapping(Vec::new()), tag, anchor, true),
            };
            if ended {
                return Err(Failure::Yaml);
            }
            let id = nodes.len();
            nodes.push(Node { tag, kind });
            if let Some(anchor) = anchor
                && anchors.insert(anchor, id).is_some()
            {
                return Err(Failure::Yaml);
            }
            attach(&mut nodes, &mut stack, &mut root, id)?;
            if opens {
                stack.push(Frame {
                    node: id,
                    key: None,
                });
            }
        }
        if documents != 1 || !ended {
            return Err(Failure::Yaml);
        }
        Ok(Self {
            scalars: vec![None; nodes.len()],
            flattened: vec![false; nodes.len()],
            nodes,
            root: root.ok_or(Failure::Yaml)?,
        })
    }

    fn validate(&mut self) -> Parsed<()> {
        enum Work {
            Construct(usize),
            Resume(usize),
            Hashable(usize),
        }
        let mut seen = vec![false; self.nodes.len()];
        let mut work = vec![Work::Construct(self.root)];
        let mut generators = Vec::new();
        loop {
            let Some(next) = work.pop() else {
                if generators.is_empty() {
                    break;
                }
                // construct_document resumes one whole generator batch before
                // newly yielded collection bodies, preserving alias retag order.
                for id in std::mem::take(&mut generators).into_iter().rev() {
                    work.push(Work::Resume(id));
                }
                continue;
            };
            let id = match next {
                Work::Hashable(id) => {
                    if !self.nodes[id].tag.scalar() {
                        return Err(Failure::Yaml);
                    }
                    continue;
                }
                Work::Construct(id) => {
                    if seen[id] {
                        continue;
                    }
                    seen[id] = true;
                    let tag = self.nodes[id].tag;
                    if tag.scalar() {
                        // construct_scalar's mapping '=' shortcut follows raw
                        // nodes, not construct_object: do not resolve their tags.
                        let value = scalar_text(self.raw_scalar(id)?, tag)?;
                        self.scalars[id] = Some(value);
                    } else if matches!(tag, Tag::Seq | Tag::Map | Tag::Set | Tag::Omap | Tag::Pairs)
                    {
                        generators.push(id);
                    } else {
                        return Err(Failure::Yaml);
                    }
                    continue;
                }
                Work::Resume(id) => id,
            };
            let pairs = match (&self.nodes[id].kind, self.nodes[id].tag) {
                (Kind::Sequence(items), Tag::Seq) => {
                    for child in items.iter().rev() {
                        work.push(Work::Construct(*child));
                    }
                    continue;
                }
                (Kind::Mapping(_), Tag::Map | Tag::Set) => self.flattened_pairs(id)?,
                (Kind::Sequence(items), Tag::Omap | Tag::Pairs) => {
                    let mut pairs = Vec::new();
                    for child in items {
                        let Kind::Mapping(entries) = &self.nodes[*child].kind else {
                            return Err(Failure::Yaml);
                        };
                        if entries.len() != 1 {
                            return Err(Failure::Yaml);
                        }
                        pairs.push(entries[0]);
                    }
                    for (key, value) in pairs.into_iter().rev() {
                        work.push(Work::Construct(value));
                        work.push(Work::Construct(key));
                    }
                    continue;
                }
                _ => return Err(Failure::Yaml),
            };
            for (key, value) in pairs.into_iter().rev() {
                work.push(Work::Construct(value));
                work.push(Work::Hashable(key));
                work.push(Work::Construct(key));
            }
        }
        Ok(())
    }

    fn raw_scalar(&self, mut id: usize) -> Parsed<&str> {
        let mut seen = std::collections::BTreeSet::new();
        loop {
            if !seen.insert(id) {
                return Err(Failure::Metadata);
            }
            match &self.nodes[id].kind {
                Kind::Scalar(text) => return Ok(text),
                Kind::Mapping(pairs) => {
                    id = pairs
                        .iter()
                        .find(|(key, _)| self.nodes[*key].tag == Tag::Value)
                        .map(|(_, value)| *value)
                        .ok_or(Failure::Yaml)?;
                }
                _ => return Err(Failure::Yaml),
            }
        }
    }

    // Constructor validation visits merged pair references, not the merge
    // source object itself (whose explicit tag flatten_mapping ignores).
    fn flattened_pairs(&mut self, root: usize) -> Parsed<Vec<(usize, usize)>> {
        let mut pairs = Vec::new();
        let mut seen = vec![false; self.nodes.len()];
        let mut pending = vec![(root, false)];
        while let Some((id, finish)) = pending.pop() {
            let Kind::Mapping(entries) = &self.nodes[id].kind else {
                return Err(Failure::Yaml);
            };
            if finish {
                pairs.extend(
                    entries
                        .iter()
                        .filter(|(key, _)| self.nodes[*key].tag != Tag::Merge)
                        .copied(),
                );
                continue;
            }
            if seen[id] {
                continue;
            }
            seen[id] = true;
            self.flattened[id] = true;
            let entries = entries.clone();
            let mut dependencies = Vec::new();
            for (key, value) in entries {
                if self.nodes[key].tag == Tag::Value {
                    self.nodes[key].tag = Tag::Str;
                }
                if self.nodes[key].tag != Tag::Merge {
                    continue;
                }
                match &self.nodes[value].kind {
                    Kind::Mapping(_) => dependencies.push(value),
                    Kind::Sequence(items) => {
                        for child in items.iter().rev() {
                            if !matches!(self.nodes[*child].kind, Kind::Mapping(_)) {
                                return Err(Failure::Yaml);
                            }
                            dependencies.push(*child);
                        }
                    }
                    _ => return Err(Failure::Yaml),
                }
            }
            pending.push((id, true));
            for child in dependencies.into_iter().rev() {
                pending.push((child, false));
            }
        }
        Ok(pairs)
    }

    // Project just two selected fields and map emptiness. Alias/merge references
    // are never expanded into a second tree or an exponentially copied pair list.
    fn mappings(&self) -> Parsed<Vec<Option<Projection>>> {
        let mut maps = Vec::with_capacity(self.nodes.len());
        for (id, node) in self.nodes.iter().enumerate() {
            if !self.flattened[id] {
                maps.push(None);
                continue;
            }
            let Kind::Mapping(pairs) = &node.kind else {
                maps.push(None);
                continue;
            };
            let mut state = MapState::default();
            for (key, value) in pairs {
                if self.nodes[*key].tag == Tag::Merge {
                    state.remaining.push(*value);
                    continue;
                }
                state.value.nonempty = true;
                // A !!str mapping can itself construct a hashable string key.
                // Use its cached constructed text, not the raw node shape.
                if let Some(Some(name)) = &self.scalars[*key] {
                    match name.as_str() {
                        "name" => state.value.name = Some(*value),
                        "description" => state.value.description = Some(*value),
                        _ => {}
                    }
                }
            }
            maps.push(Some(state));
        }
        for root in 0..maps.len() {
            if maps[root].is_none() {
                continue;
            }
            let mut work = vec![FlattenFrame::new(root)];
            while !work.is_empty() {
                let index = work.len() - 1;
                let id = work[index].node;
                if let Some(pending) = &mut work[index].pending {
                    if let Some(child) = pending.children.get(pending.next).copied() {
                        pending.next += 1;
                        work.push(FlattenFrame::new(child));
                    } else {
                        // PyYAML flattens sequence children in authored order,
                        // snapshots each result, then reverses their pair lists.
                        let mut merged = Projection::default();
                        for snapshot in pending.snapshots.iter().rev() {
                            merged.merge(*snapshot);
                        }
                        work[index].merged.merge(merged);
                        work[index].pending = None;
                    }
                    continue;
                }
                let state = maps[id].as_mut().ok_or(Failure::Yaml)?;
                if let Some(source) = state.remaining.get(state.next).copied() {
                    // PyYAML deletes this merge pair before
                    // descending. The shared cursor makes self/mutual aliases
                    // see that removal instead of reporting a spurious cycle.
                    state.next += 1;
                    let children = match &self.nodes[source].kind {
                        Kind::Mapping(_) => vec![source],
                        Kind::Sequence(items) => {
                            if items
                                .iter()
                                .any(|child| !matches!(self.nodes[*child].kind, Kind::Mapping(_)))
                            {
                                return Err(Failure::Yaml);
                            }
                            items.clone()
                        }
                        _ => return Err(Failure::Yaml),
                    };
                    work[index].pending = Some(PendingMerge {
                        children,
                        next: 0,
                        snapshots: Vec::new(),
                    });
                    continue;
                }
                let mut value = work[index].merged;
                // A recursive call may already have changed this same map's
                // non-merge prefix. Preserve that CURRENT value, not its initial
                // explicit pairs, when publishing the outer flatten's result.
                value.merge(state.value);
                state.value = value;
                work.pop();
                if let Some(parent) = work.last_mut() {
                    parent
                        .pending
                        .as_mut()
                        .ok_or(Failure::Yaml)?
                        .snapshots
                        .push(value);
                }
            }
        }
        Ok(maps
            .into_iter()
            .map(|state| state.map(|state| state.value))
            .collect())
    }

    fn text(&self, id: usize, maps: &[Option<Projection>]) -> Parsed<String> {
        if let Some(value) = &self.scalars[id] {
            return value.clone().ok_or(Failure::Metadata);
        }
        let node = &self.nodes[id];
        match &node.kind {
            Kind::Scalar(value) => scalar_text(value, node.tag)?.ok_or(Failure::Metadata),
            Kind::Sequence(items) if items.is_empty() => Ok(String::new()),
            Kind::Mapping(_) if !maps[id].ok_or(Failure::Metadata)?.nonempty => Ok(String::new()),
            _ => Err(Failure::Metadata),
        }
    }
}

fn attach(
    nodes: &mut [Node],
    stack: &mut [Frame],
    root: &mut Option<usize>,
    id: usize,
) -> Parsed<()> {
    match stack.last_mut() {
        None => {
            if root.replace(id).is_some() {
                return Err(Failure::Yaml);
            }
        }
        Some(frame) => match &mut nodes[frame.node].kind {
            Kind::Sequence(items) => items.push(id),
            Kind::Mapping(pairs) => match frame.key.take() {
                Some(key) => pairs.push((key, id)),
                None => frame.key = Some(id),
            },
            Kind::Scalar(_) => return Err(Failure::Yaml),
        },
    }
    Ok(())
}

#[derive(Default)]
struct MapState {
    // Advancing this cursor is the logical deletion of a source merge pair.
    remaining: Vec<usize>,
    next: usize,
    value: Projection,
}

struct FlattenFrame {
    node: usize,
    merged: Projection,
    pending: Option<PendingMerge>,
}
impl FlattenFrame {
    fn new(node: usize) -> Self {
        Self {
            node,
            merged: Projection::default(),
            pending: None,
        }
    }
}
struct PendingMerge {
    children: Vec<usize>,
    next: usize,
    snapshots: Vec<Projection>,
}

#[derive(Clone, Copy, Default)]
struct Projection {
    name: Option<usize>,
    description: Option<usize>,
    nonempty: bool,
}
impl Projection {
    fn merge(&mut self, other: Self) {
        if other.name.is_some() {
            self.name = other.name;
        }
        if other.description.is_some() {
            self.description = other.description;
        }
        self.nonempty |= other.nonempty;
    }
}

/// Missing/invalid frontmatter is skipped. A constructed truthy non-string
/// selected field fails the trial instead of being silently omitted.
pub(super) fn metadata(input: &str) -> Result<Option<(String, String)>, &'static str> {
    let project = || -> Parsed<Option<(String, String)>> {
        let mut document = Document::parse(input)?;
        document.validate()?;
        let maps = document.mappings()?;
        if document.nodes[document.root].tag != Tag::Map {
            return Ok(None);
        }
        let fields = maps[document.root].ok_or(Failure::Yaml)?;
        let (Some(name), Some(description)) = (fields.name, fields.description) else {
            return Ok(None);
        };
        Ok(Some((
            document.text(name, &maps)?,
            document.text(description, &maps)?,
        )))
    };
    match project() {
        Ok(fields) => Ok(fields),
        Err(Failure::Yaml) => Ok(None),
        Err(Failure::Metadata) => {
            Err("native skill name or description is not serializable as XML text")
        }
    }
}

fn explicit_tag(tag: &str) -> Tag {
    let Some(tag) = tag.strip_prefix("tag:yaml.org,2002:") else {
        return Tag::Unknown;
    };
    match tag {
        "str" => Tag::Str,
        "null" => Tag::Null,
        "bool" => Tag::Bool,
        "int" => Tag::Int,
        "float" => Tag::Float,
        "timestamp" => Tag::Timestamp,
        "binary" => Tag::Binary,
        "seq" => Tag::Seq,
        "map" => Tag::Map,
        "set" => Tag::Set,
        "omap" => Tag::Omap,
        "pairs" => Tag::Pairs,
        "merge" => Tag::Merge,
        "value" => Tag::Value,
        _ => Tag::Unknown,
    }
}

fn collection_tag(explicit: Option<&str>, default: Tag) -> Tag {
    match explicit {
        None | Some("!") => default,
        Some(tag) => explicit_tag(tag),
    }
}

fn scalar_tag(value: &str, explicit: Option<&str>, plain_implicit: bool) -> Tag {
    if let Some(tag) = explicit.filter(|tag| *tag != "!") {
        return explicit_tag(tag);
    }
    if !plain_implicit {
        return Tag::Str;
    }
    if matches!(
        value,
        "yes"
            | "Yes"
            | "YES"
            | "no"
            | "No"
            | "NO"
            | "true"
            | "True"
            | "TRUE"
            | "false"
            | "False"
            | "FALSE"
            | "on"
            | "On"
            | "ON"
            | "off"
            | "Off"
            | "OFF"
    ) {
        Tag::Bool
    } else if is_float(value) {
        Tag::Float
    } else if is_int(value) {
        Tag::Int
    } else if value == "<<" {
        Tag::Merge
    } else if matches!(value, "" | "~" | "null" | "Null" | "NULL") {
        Tag::Null
    } else if is_timestamp(value) {
        Tag::Timestamp
    } else if value == "=" {
        Tag::Value
    } else {
        Tag::Str
    }
}

fn unsigned(value: &str) -> &str {
    value.strip_prefix(['+', '-']).unwrap_or(value)
}
fn digits(value: &str, underscore: bool) -> bool {
    !value.is_empty()
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (underscore && byte == b'_'))
}
fn decimal_head(value: &str, nonzero: bool) -> bool {
    let Some(first) = value.as_bytes().first() else {
        return false;
    };
    first.is_ascii_digit() && (!nonzero || *first != b'0') && digits(value, true)
}
fn sexagesimal(value: &str, nonzero: bool) -> bool {
    let mut parts = value.split(':');
    let Some(head) = parts.next() else {
        return false;
    };
    if !decimal_head(head, nonzero) {
        return false;
    }
    let mut count = 0;
    for part in parts {
        let bytes = part.as_bytes();
        if !digits(part, false) || bytes.len() > 2 || (bytes.len() == 2 && bytes[0] > b'5') {
            return false;
        }
        count += 1;
    }
    count != 0
}
fn is_int(value: &str) -> bool {
    let value = unsigned(value);
    if let Some(digits) = value.strip_prefix("0b") {
        return !digits.is_empty()
            && digits
                .bytes()
                .all(|byte| matches!(byte, b'0' | b'1' | b'_'));
    }
    if let Some(digits) = value.strip_prefix("0x") {
        return !digits.is_empty()
            && digits
                .bytes()
                .all(|byte| byte.is_ascii_hexdigit() || byte == b'_');
    }
    (value.starts_with('0')
        && value.len() > 1
        && value.as_bytes()[1..]
            .iter()
            .all(|byte| matches!(byte, b'0'..=b'7' | b'_')))
        || value == "0"
        || decimal_head(value, true)
        || sexagesimal(value, true)
}
fn float_tail(value: &str) -> bool {
    let (fraction, exponent) = match value.find(['e', 'E']) {
        Some(index) => (&value[..index], Some(&value[index + 1..])),
        None => (value, None),
    };
    if !fraction
        .bytes()
        .all(|byte| byte.is_ascii_digit() || byte == b'_')
    {
        return false;
    }
    exponent.is_none_or(|value| value.starts_with(['+', '-']) && digits(&value[1..], false))
}
fn is_float(value: &str) -> bool {
    if matches!(unsigned(value), ".inf" | ".Inf" | ".INF")
        || matches!(value, ".nan" | ".NaN" | ".NAN")
    {
        return true;
    }
    let stripped = unsigned(value);
    if let Some((head, tail)) = stripped.split_once('.') {
        if decimal_head(head, false) && float_tail(tail) {
            return true;
        }
        if sexagesimal(head, false)
            && tail
                .bytes()
                .all(|byte| byte.is_ascii_digit() || byte == b'_')
        {
            return true;
        }
    }
    value.strip_prefix('.').is_some_and(|tail| {
        tail.as_bytes().first().is_some_and(u8::is_ascii_digit) && float_tail(tail)
    })
}

fn take_digits(value: &mut &str, minimum: usize, maximum: usize) -> bool {
    let length = value.bytes().take_while(u8::is_ascii_digit).count();
    if length < minimum || length > maximum {
        return false;
    }
    *value = &value[length..];
    true
}
fn take(value: &mut &str, character: char) -> bool {
    match value.strip_prefix(character) {
        Some(rest) => {
            *value = rest;
            true
        }
        None => false,
    }
}
fn is_timestamp(value: &str) -> bool {
    let mut rest = value;
    if !take_digits(&mut rest, 4, 4) || !take(&mut rest, '-') {
        return false;
    }
    let month = rest.bytes().take_while(u8::is_ascii_digit).count();
    if !take_digits(&mut rest, 1, 2) || !take(&mut rest, '-') {
        return false;
    }
    let day = rest.bytes().take_while(u8::is_ascii_digit).count();
    if !take_digits(&mut rest, 1, 2) {
        return false;
    }
    if rest.is_empty() {
        return month == 2 && day == 2;
    }
    if rest.starts_with(['T', 't']) {
        rest = &rest[1..];
    } else {
        let trim = rest.trim_start_matches([' ', '\t']);
        if trim.len() == rest.len() {
            return false;
        }
        rest = trim;
    }
    if !take_digits(&mut rest, 1, 2)
        || !take(&mut rest, ':')
        || !take_digits(&mut rest, 2, 2)
        || !take(&mut rest, ':')
        || !take_digits(&mut rest, 2, 2)
    {
        return false;
    }
    if take(&mut rest, '.') {
        rest = rest.trim_start_matches(|ch: char| ch.is_ascii_digit());
    }
    if rest.is_empty() {
        return true;
    }
    rest = rest.trim_start_matches([' ', '\t']);
    if rest == "Z" {
        return true;
    }
    if !rest.starts_with(['+', '-']) {
        return false;
    }
    rest = &rest[1..];
    if !take_digits(&mut rest, 1, 2) {
        return false;
    }
    if take(&mut rest, ':') && !take_digits(&mut rest, 2, 2) {
        return false;
    }
    rest.is_empty()
}

// SafeConstructor.construct_yaml_timestamp calls date/datetime/timezone, whose
// invalid ranges raise outside yaml.YAMLError even in an unrelated extra field.
fn validate_timestamp(value: &str) -> Parsed<()> {
    fn component(rest: &mut &str, minimum: usize, maximum: usize) -> Parsed<u32> {
        let length = rest.bytes().take_while(u8::is_ascii_digit).count();
        if length < minimum || length > maximum {
            return Err(Failure::Metadata);
        }
        let value = rest[..length].parse().map_err(|_| Failure::Metadata)?;
        *rest = &rest[length..];
        Ok(value)
    }
    fn separator(rest: &mut &str, character: char) -> Parsed<()> {
        if !take(rest, character) {
            return Err(Failure::Metadata);
        }
        Ok(())
    }
    let mut rest = value.strip_suffix('\n').unwrap_or(value);
    let year = component(&mut rest, 4, 4)?;
    separator(&mut rest, '-')?;
    let month = component(&mut rest, 1, 2)?;
    separator(&mut rest, '-')?;
    let day = component(&mut rest, 1, 2)?;
    if year == 0 || !(1..=12).contains(&month) {
        return Err(Failure::Metadata);
    }
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let days = match month {
        2 => {
            if leap {
                29
            } else {
                28
            }
        }
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    };
    if day == 0 || day > days {
        return Err(Failure::Metadata);
    }
    if rest.is_empty() {
        return Ok(());
    }
    if rest.starts_with(['T', 't']) {
        rest = &rest[1..];
    } else {
        let trimmed = rest.trim_start_matches([' ', '\t']);
        if trimmed.len() == rest.len() {
            return Err(Failure::Metadata);
        }
        rest = trimmed;
    }
    let hour = component(&mut rest, 1, 2)?;
    separator(&mut rest, ':')?;
    let minute = component(&mut rest, 2, 2)?;
    separator(&mut rest, ':')?;
    let second = component(&mut rest, 2, 2)?;
    if hour > 23 || minute > 59 || second > 59 {
        return Err(Failure::Metadata);
    }
    if take(&mut rest, '.') {
        rest = rest.trim_start_matches(|ch: char| ch.is_ascii_digit());
    }
    if rest.is_empty() {
        return Ok(());
    }
    rest = rest.trim_start_matches([' ', '\t']);
    if rest == "Z" {
        return Ok(());
    }
    if !rest.starts_with(['+', '-']) {
        return Err(Failure::Metadata);
    }
    rest = &rest[1..];
    let hours = component(&mut rest, 1, 2)?;
    let minutes = if take(&mut rest, ':') {
        component(&mut rest, 2, 2)?
    } else {
        0
    };
    if !rest.is_empty() || hours * 60 + minutes >= 24 * 60 {
        return Err(Failure::Metadata);
    }
    Ok(())
}

fn scalar_text(value: &str, tag: Tag) -> Parsed<Option<String>> {
    match tag {
        Tag::Str => Ok(Some(value.to_owned())),
        Tag::Null => Ok(Some(String::new())),
        Tag::Bool => match value.to_ascii_lowercase().as_str() {
            "false" | "no" | "off" => Ok(Some(String::new())),
            "true" | "yes" | "on" => Ok(None),
            _ => Err(Failure::Metadata),
        },
        Tag::Int => Ok(integer_zero(value)?.then(String::new)),
        Tag::Float => Ok(float_zero(value)?.then(String::new)),
        Tag::Timestamp => {
            validate_timestamp(value)?;
            Ok(None)
        }
        Tag::Binary => Ok(binary_empty(value)?.then(String::new)),
        _ => Err(Failure::Yaml),
    }
}

// Only validity/emptiness is needed: selected nonempty bytes are not XML text.
// decodebytes uses non-strict a2b_base64: discard non-alphabet bytes and stop at
// a completed padding group instead of counting ignored trailing input.
fn binary_empty(value: &str) -> Parsed<bool> {
    if !value.is_ascii() {
        return Err(Failure::Yaml);
    }
    let mut position = 0;
    let mut padding = 0;
    let mut empty = true;
    for byte in value.bytes() {
        if byte == b'=' {
            if position >= 2 {
                padding += 1;
                if position + padding >= 4 {
                    return Ok(empty);
                }
            }
        } else if byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'/') {
            padding = 0;
            if position != 0 {
                empty = false;
            }
            position = (position + 1) % 4;
        }
    }
    if position != 0 {
        return Err(Failure::Yaml);
    }
    Ok(empty)
}

fn integer_zero(value: &str) -> Parsed<bool> {
    let value = value.replace('_', "");
    let value = unsigned(&value);
    if value.contains(':') {
        // Only zero/nonzero is needed, but integer construction must not lose
        // cancellation to f64 rounding. Signed decimal coefficients retain the
        // exact base-60 sum without a bounded machine-integer representation.
        let mut sum: Vec<i32> = Vec::new();
        for part in value.split(':') {
            let part = part.trim();
            let sign = if part.starts_with('-') { -1 } else { 1 };
            let part = unsigned(part);
            if !digits(part, false) {
                return Err(Failure::Metadata);
            }
            for digit in &mut sum {
                *digit *= 60;
            }
            sum.resize(sum.len().max(part.len()) + 1, 0);
            for (index, digit) in part.bytes().rev().enumerate() {
                sum[index] += sign * i32::from(digit - b'0');
            }
            let mut index = 0;
            while index < sum.len() {
                let carry = sum[index] / 10;
                sum[index] %= 10;
                if carry != 0 {
                    if index + 1 == sum.len() {
                        sum.push(0);
                    }
                    sum[index + 1] += carry;
                }
                index += 1;
            }
            while sum.last() == Some(&0) {
                sum.pop();
            }
        }
        return Ok(sum.iter().all(|digit| *digit == 0));
    }
    let (value, radix) = if let Some(value) = value.strip_prefix("0b") {
        (value, 2)
    } else if let Some(value) = value.strip_prefix("0x") {
        (value, 16)
    } else if value.starts_with('0') && value != "0" {
        (
            value
                .strip_prefix("0o")
                .or_else(|| value.strip_prefix("0O"))
                .unwrap_or(value),
            8,
        )
    } else {
        (value, 10)
    };
    let value = unsigned(value.trim());
    if value.is_empty() || !value.chars().all(|ch| ch.is_ascii() && ch.is_digit(radix)) {
        return Err(Failure::Metadata);
    }
    Ok(value.bytes().all(|byte| byte == b'0'))
}
fn float_zero(value: &str) -> Parsed<bool> {
    let value = value.replace('_', "").to_ascii_lowercase();
    let value = unsigned(&value);
    if matches!(value, ".inf" | ".nan" | "inf" | "infinity" | "nan") {
        return Ok(false);
    }
    if !value.contains(':') {
        return value
            .trim()
            .parse::<f64>()
            .map(|value| value == 0.0)
            .map_err(|_| Failure::Metadata);
    }
    // Match PyYAML's REVERSE weighted sum, not Horner's
    // differently rounded forward evaluation. Python keeps base as an integer;
    // exact decimal digits preserve its conversion to f64 without a size cap.
    let mut base = vec![1_u8];
    let mut total = 0.0;
    for part in value.split(':').rev() {
        let digit = part.trim().parse::<f64>().map_err(|_| Failure::Metadata)?;
        let text: String = base
            .iter()
            .rev()
            .map(|digit| char::from(b'0' + *digit))
            .collect();
        let factor = text.parse::<f64>().map_err(|_| Failure::Metadata)?;
        if !factor.is_finite() {
            return Err(Failure::Metadata);
        }
        total += digit * factor;
        let mut carry = 0_u16;
        for digit in &mut base {
            let value = u16::from(*digit) * 60 + carry;
            *digit = (value % 10) as u8;
            carry = value / 10;
        }
        while carry != 0 {
            base.push((carry % 10) as u8);
            carry /= 10;
        }
    }
    Ok(total == 0.0)
}
