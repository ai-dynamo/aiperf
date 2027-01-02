// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! RBAC review and image-reference helpers for operator preflight.
//!
//! Ports the Python AIPerf operator's `preflight._utils`.

use k8s_openapi::api::authorization::v1::{
    ResourceAttributes, SelfSubjectAccessReview, SelfSubjectAccessReviewSpec,
};
use kube::api::PostParams;

use crate::operator::handlers::preflight::error::PreflightError;

/// Check if the operator's service account has a specific RBAC permission.
///
/// Submits a `SelfSubjectAccessReview` to the API server.
///
/// Returns `true` when the review allows the access, `false` when it
/// explicitly denies it (`status.allowed` is `false` or absent).
///
/// # Errors
///
/// Returns [`PreflightError::AccessReviewWithoutStatus`] when the review
/// response has no `status` block — the request did not successfully complete
/// review, which is distinct from an explicit `allowed: false`. The caller
/// treats that as a transient apiserver error (WARN), never as a denial.
/// Kubernetes client failures surface as [`PreflightError::Client`].
pub async fn check_rbac_access(
    client: &kube::Client,
    verb: &str,
    resource: &str,
    group: &str,
    namespace: &str,
) -> Result<bool, PreflightError> {
    let review = SelfSubjectAccessReview {
        spec: SelfSubjectAccessReviewSpec {
            resource_attributes: Some(ResourceAttributes {
                verb: Some(verb.to_owned()),
                resource: Some(resource.to_owned()),
                namespace: Some(namespace.to_owned()),
                // The group field is present only when non-empty
                // (`group=group or None`).
                group: (!group.is_empty()).then(|| group.to_owned()),
                ..Default::default()
            }),
            ..Default::default()
        },
        ..Default::default()
    };
    let api = kube::Api::<SelfSubjectAccessReview>::all(client.clone());
    let review = api.create(&PostParams::default(), &review).await?;
    let status = review
        .status
        .ok_or_else(|| PreflightError::AccessReviewWithoutStatus {
            verb: verb.to_owned(),
            resource: resource.to_owned(),
        })?;
    Ok(status.allowed)
}

/// Parse a container image reference into `(registry, repository, tag,
/// digest)`.
///
/// Ports `parse_image_ref`. A reference may carry a tag
/// (`image:1.0`), a digest (`image@sha256:...`), or both; the digest is
/// always returned in its own slot. Empty strings mean the field was absent,
/// so callers distinguish `digest == ""` (tag, possibly implicit `latest`)
/// from `digest == "sha256:..."` (immutable reference, no implicit-`latest`
/// warning). The registry defaults to `"docker.io"` for short names.
#[must_use]
pub fn parse_image_ref(image: &str) -> (String, String, String, String) {
    let mut digest = "";
    let mut tag = "";
    let mut remainder = image;
    if let Some((head, parsed)) = remainder.rsplit_once('@') {
        remainder = head;
        digest = parsed;
    }
    // A `:` in the last path segment introduces a tag; a `:` before the
    // first `/` is a registry port.
    let last_segment = remainder.rsplit('/').next().unwrap_or(remainder);
    if last_segment.contains(':')
        && let Some((head, parsed)) = remainder.rsplit_once(':')
    {
        remainder = head;
        tag = parsed;
    }

    let mut parts = remainder.split('/');
    let first = parts.next().unwrap_or("");
    let rest: Vec<&str> = parts.collect();
    if rest.is_empty() || (!first.contains('.') && !first.contains(':')) {
        return (
            "docker.io".to_owned(),
            remainder.to_owned(),
            tag.to_owned(),
            digest.to_owned(),
        );
    }
    (
        first.to_owned(),
        rest.join("/"),
        tag.to_owned(),
        digest.to_owned(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The full parametrized `TestParseImageRef` table, verbatim.
    #[test]
    fn parse_image_ref_table() {
        /// One case: the input and the four fields the parser must recover.
        type Case = (
            &'static str,
            (&'static str, &'static str, &'static str, &'static str),
        );
        let cases: [Case; 9] = [
            (
                "nvcr.io/nvidia/tritonserver:24.01",
                ("nvcr.io", "nvidia/tritonserver", "24.01", ""),
            ),
            ("python:3.10", ("docker.io", "python", "3.10", "")),
            (
                "nvcr.io/nvidia/aiperf",
                ("nvcr.io", "nvidia/aiperf", "", ""),
            ),
            (
                "repo/img@sha256:abc123",
                ("docker.io", "repo/img", "", "sha256:abc123"),
            ),
            (
                "nvcr.io/org/img:1.0@sha256:deadbeef",
                ("nvcr.io", "org/img", "1.0", "sha256:deadbeef"),
            ),
            ("nginx", ("docker.io", "nginx", "", "")),
            ("nginx:latest", ("docker.io", "nginx", "latest", "")),
            (
                "gcr.io/project/team/img:v1",
                ("gcr.io", "project/team/img", "v1", ""),
            ),
            (
                "localhost:5000/myimage:v1",
                ("localhost:5000", "myimage", "v1", ""),
            ),
        ];
        for (image, expected) in cases {
            let parsed = parse_image_ref(image);
            assert_eq!(
                (
                    parsed.0.as_str(),
                    parsed.1.as_str(),
                    parsed.2.as_str(),
                    parsed.3.as_str()
                ),
                (expected.0, expected.1, expected.2, expected.3),
                "image {image:?}"
            );
        }
    }
}
