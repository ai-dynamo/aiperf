// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Explicit provider-owned public output policy and informational result readback.
//! Selection belongs to trusted registration/invocation, never a filename, source
//! payload tag, privacy scope or step ordinal. Public bytes cannot restore RAW.
//!
//! Consumed paths are grounded in Harbor
//! c3cc0d2ec06970486d80a574aa80d2a71289d762: terminal tags, first result/last
//! duplicate cost, content-block tags/fields, message usage, assistant message,
//! and user/tool results. Unknown extensions remain represented under generic
//! masking; these consumed roles are not a strict or complete SDK schema.

use std::fs::File;
use std::io::{self, Seek, SeekFrom, Write};

use aiperf_core::fsio::artifact_file::read_held_at;
use aiperf_core::fsio::raw_json::JsonTokenKind;
use aiperf_core::model::exchange::redact::SecretValues;
use aiperf_results::report::io::redact_stream::policy::{
    JsonProjectionToken, JsonTokenAction, JsonTokenPolicy, JsonTokenText,
};
use aiperf_results::report::io::redact_stream::{
    ProjectionFormat, ProjectionObservation, project_member, project_member_with_policy,
};

mod number;
#[cfg(test)]
mod tests;

/// Descriptive projection selection supplied by the owning trusted invocation.
/// This value itself grants no process, credential, provider or restore authority.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PublicOutputKind {
    /// Existing generic Detect projection, with no structural exemptions.
    #[default]
    Generic,
    /// Consumed Claude stream-json output roles, not native session loadability.
    ClaudeStreamJson,
}

/// Explicit structural loss, additional to generic byte/key/string observations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct StructuralProjectionLoss {
    /// Dynamic error subtype suffixes replaced by the consumed static error tag.
    pub normalized_error_subtypes: u64,
    /// Conflicting root type occurrences denied every structural exemption.
    pub conflicting_root_tags: u64,
}

/// Actual public projection observations, never grading or continuation evidence.
pub struct PublicOutputProjection {
    /// The existing generic byte/syntax observations, including withholding.
    pub observation: ProjectionObservation,
    /// No invented detailed subtype is substituted for source information loss.
    pub structural_loss: StructuralProjectionLoss,
}

/// Informational observations of the first actual public result record.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct ClaudeResultObservation {
    /// Finite decimal cost only; missing, invalid or unsupported values stay absent.
    pub total_cost_usd: Option<f64>,
    /// Actual last boolean occurrence, not a coerced missing/invalid false value.
    pub is_error: Option<bool>,
    /// Whether the actual last subtype string begins with the consumed error tag.
    pub has_error_subtype: bool,
}

/// Project the full held output with explicitly selected owning semantics.
/// Spill descriptors must be private, empty and independent, as in Core's API.
/// Errors and mandatory output cleanup retain the content-free Core boundary.
pub fn project(
    kind: PublicOutputKind,
    input: &File,
    offset: u64,
    length: u64,
    output: &mut File,
    secrets: &SecretValues,
    private_spill: &mut impl FnMut() -> io::Result<File>,
) -> io::Result<PublicOutputProjection> {
    if kind == PublicOutputKind::Generic {
        return project_member(
            input,
            offset,
            length,
            output,
            secrets,
            ProjectionFormat::Detect,
            private_spill,
        )
        .map(|observation| PublicOutputProjection {
            observation,
            structural_loss: Default::default(),
        });
    }
    if output.metadata()?.len() != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "projection output must be empty",
        ));
    }
    // Index setup precedes all output mutation; Core owns cleanup once projection
    // starts. Preserve only raw OS errors, never a spill factory's private text.
    let mut policy = prepare_policy(private_spill)?;
    let observation = project_member_with_policy(
        input,
        offset,
        length,
        output,
        secrets,
        ProjectionFormat::Detect,
        private_spill,
        &mut policy,
    )?;
    Ok(PublicOutputProjection {
        observation,
        structural_loss: policy.loss,
    })
}

/// Read ACTUAL public full-tee bytes, not a private source-derived prediction or
/// diagnostic prefix. Reuses Core's shared streaming grammar with no secrets and
/// an anonymous discarded projection. No provider/runtime/grade authority flows
/// from this informational readback, and Generic has no provider result reader.
pub fn read_result(
    kind: PublicOutputKind,
    input: &File,
    offset: u64,
    length: u64,
    private_spill: &mut impl FnMut() -> io::Result<File>,
) -> io::Result<Option<ClaudeResultObservation>> {
    if kind == PublicOutputKind::Generic {
        return Ok(None);
    }
    let mut discard = private_spill().map_err(setup_error)?;
    let mut policy = prepare_policy(private_spill)?;
    project_member_with_policy(
        input,
        offset,
        length,
        &mut discard,
        &SecretValues::default(),
        ProjectionFormat::Detect,
        private_spill,
        &mut policy,
    )?;
    Ok(policy.first_result)
}

fn setup_error(error: io::Error) -> io::Error {
    error.raw_os_error().map_or_else(
        || io::Error::other("public output index setup failed"),
        io::Error::from_raw_os_error,
    )
}
fn prepare_policy(spill: &mut impl FnMut() -> io::Result<File>) -> io::Result<ClaudePolicy> {
    (|| ClaudePolicy::new(spill()?, spill()?))().map_err(setup_error)
}

fn invalid() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "public output policy unavailable",
    )
}

const UNKNOWN: u8 = 0;
const ASSISTANT: u8 = 1;
const USER: u8 = 2;
const RESULT: u8 = 3;
const ERROR: u8 = 4;
const TEXT: u8 = 5;
const THINKING: u8 = 6;
const REASONING: u8 = 7;
const ANALYSIS: u8 = 8;
const REDACTED_THINKING: u8 = 9;
const CODE: u8 = 10;
const TOOL_USE: u8 = 11;
const TOOL_RESULT: u8 = 12;

#[derive(Clone, Copy, Default)]
struct Facts {
    tag: u8,
    stable_tag: u8,
    has_tag: bool,
    has_duplicate: bool,
    has_conflict: bool,
    cost: Option<f64>,
    is_error: Option<bool>,
    has_error_subtype: bool,
}
impl Facts {
    fn start_tag(&mut self) {
        if self.has_tag {
            if !self.has_duplicate {
                self.stable_tag = self.tag;
            } else if self.stable_tag != self.tag {
                self.has_conflict = true;
            }
            self.has_duplicate = true;
        }
        self.has_tag = true;
        self.tag = UNKNOWN;
    }
    fn is_conflicting(self) -> bool {
        self.has_conflict || (self.has_duplicate && self.stable_tag != self.tag)
    }
    fn qualified_tag(self) -> u8 {
        if self.is_conflicting() {
            UNKNOWN
        } else {
            self.tag
        }
    }
}

/// One fixed-width private descriptor per index, never one descriptor per record
/// or in-memory maps proportional to a tee/string/depth. Block offsets are sparse
/// file indices; all arithmetic and short reads fail closed. No workload ceiling.
struct Rows {
    file: File,
}
impl Rows {
    const WIDTH: u64 = 16;
    fn new(file: File) -> io::Result<Self> {
        if file.metadata()?.len() != 0 {
            return Err(invalid());
        }
        Ok(Self { file })
    }
    fn clear(&mut self) -> io::Result<()> {
        self.file.set_len(0)
    }
    fn read(&self, index: u64) -> io::Result<Facts> {
        let start = index.checked_mul(Self::WIDTH).ok_or_else(invalid)?;
        if start >= self.file.metadata()?.len() {
            return Ok(Facts::default());
        }
        let mut bytes = [0; Self::WIDTH as usize];
        let mut cursor = 0;
        while cursor < bytes.len() {
            let count = read_held_at(&self.file, &mut bytes[cursor..], start + cursor as u64)?;
            if count == 0 {
                return Err(invalid());
            }
            cursor += count;
        }
        let mut cost = [0; 8];
        cost.copy_from_slice(&bytes[8..16]);
        Ok(Facts {
            tag: bytes[0],
            stable_tag: bytes[1],
            has_tag: bytes[2] & 1 != 0,
            has_duplicate: bytes[2] & 2 != 0,
            has_conflict: bytes[2] & 4 != 0,
            cost: (bytes[3] != 0).then(|| f64::from_le_bytes(cost)),
            is_error: match bytes[4] {
                1 => Some(false),
                2 => Some(true),
                _ => None,
            },
            has_error_subtype: bytes[5] != 0,
        })
    }
    fn write(&mut self, index: u64, facts: Facts) -> io::Result<()> {
        let start = index.checked_mul(Self::WIDTH).ok_or_else(invalid)?;
        let mut bytes = [0; Self::WIDTH as usize];
        bytes[0] = facts.tag;
        bytes[1] = facts.stable_tag;
        bytes[2] = u8::from(facts.has_tag)
            | (u8::from(facts.has_duplicate) << 1)
            | (u8::from(facts.has_conflict) << 2);
        bytes[3] = u8::from(facts.cost.is_some());
        bytes[4] = match facts.is_error {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        };
        bytes[5] = u8::from(facts.has_error_subtype);
        bytes[8..16].copy_from_slice(&facts.cost.unwrap_or(0.0).to_le_bytes());
        self.file.seek(SeekFrom::Start(start))?;
        self.file.write_all(&bytes)
    }
}

struct ClaudePolicy {
    roots: Rows,
    blocks: Rows,
    documents: u64,
    first_result: Option<ClaudeResultObservation>,
    loss: StructuralProjectionLoss,
}
impl ClaudePolicy {
    fn new(roots: File, blocks: File) -> io::Result<Self> {
        Ok(Self {
            roots: Rows::new(roots)?,
            blocks: Rows::new(blocks)?,
            documents: 0,
            first_result: None,
            loss: Default::default(),
        })
    }
}

fn matches(text: Option<&JsonTokenText<'_>>, name: &str) -> io::Result<bool> {
    text.map_or(Ok(false), |text| text.matches(name))
}
fn one_of(text: &JsonTokenText<'_>, names: &[&str]) -> io::Result<bool> {
    for name in names {
        if text.matches(name)? {
            return Ok(true);
        }
    }
    Ok(false)
}
fn field(token: &JsonProjectionToken<'_>, name: &str) -> io::Result<bool> {
    matches(token.value_key.as_ref(), name)
}
fn is_root(token: &JsonProjectionToken<'_>) -> bool {
    token.depth == 0 && token.object == Some(token.root)
}
fn is_block(token: &JsonProjectionToken<'_>) -> io::Result<bool> {
    Ok(token.object.is_some() && token.matches_path(&[Some("message"), Some("content"), None])?)
}
fn tag(value: &JsonTokenText<'_>, block: bool) -> io::Result<u8> {
    let names: &[(u8, &str)] = if block {
        &[
            (TEXT, "text"),
            (THINKING, "thinking"),
            (REASONING, "reasoning"),
            (ANALYSIS, "analysis"),
            (REDACTED_THINKING, "redacted_thinking"),
            (CODE, "code"),
            (TOOL_USE, "tool_use"),
            (TOOL_RESULT, "tool_result"),
        ]
    } else {
        &[
            (ASSISTANT, "assistant"),
            (USER, "user"),
            (RESULT, "result"),
            (ERROR, "error"),
        ]
    };
    for (tag, name) in names {
        if value.matches(name)? {
            return Ok(*tag);
        }
    }
    Ok(UNKNOWN)
}

impl JsonTokenPolicy for ClaudePolicy {
    fn begin(&mut self) -> io::Result<()> {
        // Detect can retry after syntax inapplicability; discard partial segment
        // facts. Only finish commits whole-tee first-result/loss observations.
        self.roots.clear()?;
        self.blocks.clear()?;
        self.documents = 0;
        Ok(())
    }
    fn inspect(&mut self, token: &JsonProjectionToken<'_>) -> io::Result<()> {
        self.documents = self.documents.max(token.document);
        if is_root(token) {
            let mut facts = self.roots.read(token.document)?;
            if token.is_key {
                if token.value.matches("type")? {
                    facts.start_tag();
                } else if token.value.matches("total_cost_usd")? {
                    facts.cost = None;
                } else if token.value.matches("is_error")? {
                    facts.is_error = None;
                } else if token.value.matches("subtype")? {
                    facts.has_error_subtype = false;
                }
            } else if field(token, "type")? {
                facts.tag = if token.kind == JsonTokenKind::String {
                    tag(&token.value, false)?
                } else {
                    UNKNOWN
                };
            } else if field(token, "total_cost_usd")? {
                facts.cost = if matches!(token.kind, JsonTokenKind::String | JsonTokenKind::Number)
                {
                    number::finite_decimal(token.value.reader()?)?
                } else {
                    None
                };
            } else if field(token, "is_error")? {
                facts.is_error = if token.kind == JsonTokenKind::Boolean {
                    Some(token.value.matches("true")?)
                } else {
                    None
                };
            } else if field(token, "subtype")? {
                facts.has_error_subtype =
                    token.kind == JsonTokenKind::String && token.value.starts_with("error")?;
            }
            self.roots.write(token.document, facts)?;
        } else if is_block(token)? {
            let index = token.object.ok_or_else(invalid)?;
            if token.is_key && token.value.matches("type")? {
                let mut facts = self.blocks.read(index)?;
                facts.start_tag();
                self.blocks.write(index, facts)?;
            } else if !token.is_key && field(token, "type")? {
                let mut facts = self.blocks.read(index)?;
                facts.tag = if token.kind == JsonTokenKind::String {
                    tag(&token.value, true)?
                } else {
                    UNKNOWN
                };
                self.blocks.write(index, facts)?;
            }
        }
        Ok(())
    }
    fn finish(&mut self) -> io::Result<()> {
        for document in 1..=self.documents {
            let facts = self.roots.read(document)?;
            if facts.is_conflicting() {
                self.loss.conflicting_root_tags = self
                    .loss
                    .conflicting_root_tags
                    .checked_add(1)
                    .ok_or_else(invalid)?;
            }
            // Readback obeys actual decoded last-duplicate semantics, even when
            // the privacy policy would conservatively deny an exemption.
            if self.first_result.is_none() && facts.tag == RESULT {
                self.first_result = Some(ClaudeResultObservation {
                    total_cost_usd: facts.cost,
                    is_error: facts.is_error,
                    has_error_subtype: facts.has_error_subtype,
                });
            }
        }
        Ok(())
    }
    fn action(&mut self, token: &JsonProjectionToken<'_>) -> io::Result<JsonTokenAction> {
        use JsonTokenAction::{Keep, Redact, ReplaceStatic};
        let root = self.roots.read(token.document)?.qualified_tag();
        if root == UNKNOWN {
            return Ok(Redact);
        }
        if is_root(token) {
            if token.is_key {
                let keys: &[&str] = match root {
                    RESULT => &["type", "result", "total_cost_usd", "subtype", "is_error"],
                    ASSISTANT | USER => &[
                        "type",
                        "message",
                        "timestamp",
                        "id",
                        "cwd",
                        "userType",
                        "agentId",
                        "isSidechain",
                    ],
                    ERROR => &["type"],
                    _ => &[],
                };
                return Ok(if one_of(&token.value, keys)? {
                    Keep
                } else {
                    Redact
                });
            }
            if field(token, "type")? && tag(&token.value, false)? == root {
                return Ok(Keep);
            }
            if root == RESULT && field(token, "subtype")? {
                if token.value.matches("success")? || token.value.matches("error")? {
                    return Ok(Keep);
                }
                if token.value.starts_with("error")? {
                    self.loss.normalized_error_subtypes = self
                        .loss
                        .normalized_error_subtypes
                        .checked_add(1)
                        .ok_or_else(invalid)?;
                    return Ok(ReplaceStatic("error"));
                }
            }
            // A numeric-looking cost string is still dynamic private text.
            // Only JSON primitives inherit generic grammar preservation; the
            // informational reader interprets actual projected bytes afterward.
            return Ok(Redact);
        }
        if !matches!(root, ASSISTANT | USER) {
            return Ok(Redact);
        }
        if token.object.is_some() && token.matches_path(&[Some("message")])? {
            let keys: &[&str] = if root == ASSISTANT {
                &[
                    "role",
                    "content",
                    "id",
                    "usage",
                    "model",
                    "stop_reason",
                    "stop_sequence",
                    "requestId",
                ]
            } else {
                &["role", "content"]
            };
            if token.is_key && one_of(&token.value, keys)? {
                return Ok(Keep);
            }
            if !token.is_key
                && field(token, "role")?
                && ((root == ASSISTANT && token.value.matches("assistant")?)
                    || (root == USER && token.value.matches("user")?))
            {
                return Ok(Keep);
            }
        }
        if root == ASSISTANT
            && token.is_key
            && token.object.is_some()
            && token.matches_path(&[Some("message"), Some("usage")])?
            && one_of(
                &token.value,
                &[
                    "input_tokens",
                    "output_tokens",
                    "cache_read_input_tokens",
                    "cache_creation_input_tokens",
                ],
            )?
        {
            return Ok(Keep);
        }
        if is_block(token)? {
            let block = self
                .blocks
                .read(token.object.ok_or_else(invalid)?)?
                .qualified_tag();
            if block == UNKNOWN
                || (root == USER && !matches!(block, TEXT | TOOL_RESULT))
                || (root == ASSISTANT && block == TOOL_RESULT)
            {
                return Ok(Redact);
            }
            if token.is_key {
                let keys: &[&str] = match block {
                    TEXT => &["type", "text"],
                    THINKING | REASONING | ANALYSIS => &["type", "text", "thinking"],
                    REDACTED_THINKING => &["type", "data"],
                    CODE => &["type", "code"],
                    TOOL_USE => &[
                        "type",
                        "id",
                        "tool_use_id",
                        "name",
                        "input",
                        "status",
                        "is_error",
                    ],
                    TOOL_RESULT => &[
                        "type",
                        "id",
                        "tool_use_id",
                        "name",
                        "tool_name",
                        "content",
                        "is_error",
                    ],
                    _ => &[],
                };
                if one_of(&token.value, keys)? {
                    return Ok(Keep);
                }
            } else if field(token, "type")? && tag(&token.value, true)? == block {
                return Ok(Keep);
            }
        }
        Ok(Redact)
    }
}
