// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exact, validated route identity for one eval run's public generations.
//!
//! Path segments are untrusted input: every constructor rejects anything that
//! is not a bounded Kubernetes name/UID or a canonical generation ordinal, so a
//! validated key can be turned into storage path segments without escaping the
//! eval results root.

use crate::kube::deployment::contracts::{is_uid, is_workload_namespace};
use aiperf_eval::model::report::generation::PublicMember;

/// Writer-epoch claim header required on uploads; the server binds it to the
/// live canonical `status.writer.epoch`/`status.writerEpoch`, never to storage.
pub const WRITER_EPOCH_HEADER: &str = "x-aiperf-eval-writer-epoch";

/// State label header on served public generation bytes and status documents.
pub const GENERATION_STATE_HEADER: &str = "x-aiperf-eval-generation-state";

/// Kubernetes DNS subdomain (RFC 1123) syntax for CR names.
fn is_dns_subdomain(value: &str) -> bool {
    let bytes = value.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= 253
        && bytes[0].is_ascii_alphanumeric()
        && bytes[bytes.len() - 1].is_ascii_alphanumeric()
        && bytes.iter().all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(byte, b'-' | b'.')
        })
}

/// Reason a route identity segment is not admissible; content-free by design.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum KeyError {
    /// Namespace, name, UID or generation segment failed validation.
    #[error("invalid eval results route identity")]
    Identity,
}

/// One namespaced AIPerfEval custom resource, pinned by immutable UID.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvalKey {
    /// CR namespace; never a protected namespace.
    pub namespace: String,
    /// Exact CR name.
    pub name: String,
    /// Exact immutable CR UID; a deleted/recreated namesake never matches.
    pub uid: String,
}

impl EvalKey {
    /// Validates route-supplied identity segments without consulting live state.
    pub fn new(namespace: &str, name: &str, uid: &str) -> Result<Self, KeyError> {
        if !is_workload_namespace(namespace) || !is_dns_subdomain(name) || !is_uid(uid) {
            return Err(KeyError::Identity);
        }
        Ok(Self {
            namespace: namespace.to_owned(),
            name: name.to_owned(),
            uid: uid.to_owned(),
        })
    }

    /// One immutable generation of this run's public report.
    pub fn generation(&self, generation: u64) -> GenerationKey {
        GenerationKey {
            eval: self.clone(),
            generation,
        }
    }
}

/// A fully qualified immutable public report generation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GenerationKey {
    /// Owning eval run.
    pub eval: EvalKey,
    /// Immutable generation ordinal from the validated manifest.
    pub generation: u64,
}

/// Parses a canonical generation ordinal; leading-zero or oversized spellings
/// are rejected so route text and stored layout have exactly one form.
pub fn parse_generation(segment: &str) -> Result<u64, KeyError> {
    let generation = segment.parse::<u64>().map_err(|_| KeyError::Identity)?;
    if segment != generation.to_string() {
        return Err(KeyError::Identity);
    }
    Ok(generation)
}

/// Maps a route filename onto the closed public-member allowlist.
pub fn member_from_filename(filename: &str) -> Option<PublicMember> {
    [PublicMember::ReportJson, PublicMember::ReportMarkdown]
        .into_iter()
        .find(|member| member.filename() == filename)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_identity_rejects_escape_and_noncanonical_segments() {
        assert!(EvalKey::new("evals-a", "run-1.example", &"a".repeat(36)).is_ok());
        for (namespace, name, uid) in [
            ("default", "run", "uid"),
            ("kube-system", "run", "uid"),
            ("evals", "../run", "uid"),
            ("evals", "run", "../uid"),
            ("evals", "run", "uid/../x"),
            ("evals", "Run", "uid"),
            ("evals", "run", ""),
        ] {
            assert!(EvalKey::new(namespace, name, uid).is_err());
        }
        assert_eq!(parse_generation("0"), Ok(0));
        assert_eq!(parse_generation("42"), Ok(42));
        for segment in ["", "01", "-1", "1.0", "18446744073709551616", "gen"] {
            assert!(parse_generation(segment).is_err());
        }
    }

    #[test]
    fn member_filename_allowlist_is_closed() {
        assert_eq!(
            member_from_filename("report.json"),
            Some(PublicMember::ReportJson)
        );
        assert_eq!(
            member_from_filename("report.md"),
            Some(PublicMember::ReportMarkdown)
        );
        for name in [
            "REPORT.JSON",
            "report.json/extra",
            "../report.json",
            "manifest.json",
            "records.jsonl",
            "",
        ] {
            assert_eq!(member_from_filename(name), None);
        }
    }
}
