// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Capability advertisement and metric coverage.
//!
//! Every run advertises what this observation surface can truthfully show,
//! with a bounded typed reason when it cannot. A capability flag never turns
//! absent samples into zero; [`Coverage`] counts the unknown explicitly.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::model::observe::bounds;

/// A fact class the observation surface may or may not provide for a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Capability {
    /// Durable lifecycle from the suite journal.
    CommittedLifecycle,
    /// Durable lifecycle on a journal-less route (the direct-terminal run):
    /// admission via the exclusively created trial directory, terminal and
    /// close via the validated closure — never the suite journal and never
    /// journal-repairable (a loss is a typed gap; the retained re-read is
    /// the recovery).
    ClosureLifecycle,
    /// Settled model calls, including issued failures.
    SettledModelCalls,
    /// Live model-start and tool execution spans.
    LiveModelToolSpans,
    /// Per-call token deltas as they stream.
    TokenDeltas,
    /// The finalized, authoritative report.
    FinalReport,
    /// The validated final trajectory evidence.
    FinalTrajectory,
    /// Established resource-release facts.
    ResourceRelease,
}

/// A bounded machine-readable reason code for a non-available capability.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasonCode {
    /// The producing component is not wired to this observation surface.
    ProducerNotAttached,
    /// This agent kind does not produce the fact (e.g. an external agent's
    /// capture is finalized after the agent phase).
    AgentKindUnsupported,
    /// The fact is sensitive and requires the evidence permission.
    PermissionRequired,
    /// The run was not configured to produce the fact.
    NotConfigured,
    /// This deployment form does not offer the fact.
    DeploymentUnsupported,
    /// A reason not otherwise classified; `detail` carries the bounded text.
    Other,
}

/// A bounded typed reason. Free text is truncated at
/// [`bounds::MAX_REASON_CHARS`] on construction AND on decode (a
/// non-conforming producer's oversized detail is bounded, never trusted);
/// truncation is explicit.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TypedReason {
    /// The machine-readable code.
    pub code: ReasonCode,
    /// Bounded human-readable detail.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "bounded_detail"
    )]
    pub detail: Option<String>,
}

/// Decode-side bound matching [`TypedReason::new`]: truncate over-long detail
/// with an explicit marker.
fn bounded_detail<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let detail: Option<String> = serde::Deserialize::deserialize(deserializer)?;
    Ok(detail.map(|text| {
        if text.chars().count() > bounds::MAX_REASON_CHARS {
            let mut shortened: String = text.chars().take(bounds::MAX_REASON_CHARS).collect();
            shortened.push('…');
            shortened
        } else {
            text
        }
    }))
}

impl TypedReason {
    /// Builds a reason, truncating `detail` to the documented bound.
    pub fn new(code: ReasonCode, detail: Option<&str>) -> Self {
        let detail = detail.map(|text| {
            let mut shortened: String = text.chars().take(bounds::MAX_REASON_CHARS).collect();
            if text.chars().count() > bounds::MAX_REASON_CHARS {
                shortened.push('…');
            }
            shortened
        });
        Self { code, detail }
    }
}

/// Whether the surface provides a capability for this run.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
pub enum CapabilityStatus {
    /// Provided for this run.
    Available,
    /// Not yet provided; expected to become available.
    Pending {
        /// Why it is pending.
        reason: TypedReason,
    },
    /// This run cannot provide it (agent kind, deployment form).
    Unsupported {
        /// Why it is unsupported.
        reason: TypedReason,
    },
    /// Expected but currently not provided (producer down, evidence missing).
    Unavailable {
        /// Why it is unavailable.
        reason: TypedReason,
    },
}

/// The run's advertised capabilities, in stable key order.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct CapabilityMap {
    /// Status by capability; absent entries read as unavailable with
    /// `ReasonCode::NotConfigured` by consumers, never as available.
    pub capabilities: BTreeMap<Capability, CapabilityStatus>,
}

impl CapabilityMap {
    /// The advertised status of `capability`.
    pub fn get(&self, capability: Capability) -> Option<&CapabilityStatus> {
        self.capabilities.get(&capability)
    }

    /// Advertises `status` for `capability`.
    pub fn set(&mut self, capability: Capability, status: CapabilityStatus) {
        self.capabilities.insert(capability, status);
    }
}

/// Known/unknown coverage of one metric population. `known + unknown` is the
/// full population; a display reads "known total, N unknown calls" and never
/// silently fills the unknown with zero.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Coverage {
    /// Samples with known values.
    pub known: u64,
    /// Samples whose values are unknown (missing telemetry, unsupported
    /// capture), never folded into `known`.
    pub unknown: u64,
}
