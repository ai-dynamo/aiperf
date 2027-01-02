// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure pod-bound TokenReview admission decisions for generation uploads.
//!
//! The Kubernetes calls that produce these inputs (TokenReview create, CR and
//! slot-descriptor reads) belong to the caller; this module only decides. An
//! upload is admitted exactly when the reviewed token is authenticated for the
//! slot's results-service audience, its ServiceAccount is the admitted
//! controller account for the run's current writer role, its
//! pod-bound identity equals the canonical `status.writer.podUid`, and the
//! claimed epoch equals `status.writerEpoch`. Every refusal is content-free:
//! a denied caller learns that it was denied, nothing about why in detail.

/// Closed current-writer role vocabulary from canonical AIPerfEval status.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WriterRole {
    /// The suite-owning controller writer.
    Controller,
}

impl WriterRole {
    /// Parses canonical `status.writer.role`; anything else is not a writer.
    pub fn from_status(value: &str) -> Option<Self> {
        match value {
            "controller" => Some(Self::Controller),
            _ => None,
        }
    }
}

/// Maximum accepted bearer-token bytes; projected ServiceAccount tokens are
/// far smaller, and an oversized header value is refused before review.
pub const MAX_TOKEN_BYTES: usize = 16 * 1024;

/// Whether a bearer token is well formed enough to submit to TokenReview:
/// nonempty, bounded, ASCII, and free of whitespace or control characters.
/// Token bytes are never trimmed: the projected file is read exactly.
pub fn well_formed_token(token: &str) -> bool {
    !token.is_empty()
        && token.len() <= MAX_TOKEN_BYTES
        && token.is_ascii()
        && !token
            .bytes()
            .any(|byte| byte.is_ascii_whitespace() || byte.is_ascii_control())
}

/// The admitted upload identity, resolved by the caller from live canonical
/// AIPerfEval status and the immutable slot descriptor. Fields here are
/// authority; the request supplies only claims to compare against them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WriterAdmission {
    /// Slot control namespace hosting the writer ServiceAccounts.
    pub control_namespace: String,
    /// Slot ServiceAccount for the current writer's role.
    pub service_account: String,
    /// Projected token audience restricted to this results service.
    pub audience: String,
    /// Canonical `status.writer.podUid` for the current epoch.
    pub pod_uid: String,
    /// Canonical `status.writer.epoch`, always equal to `status.writerEpoch`.
    pub epoch: u64,
}

/// The identity a TokenReview established for a presented token.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReviewedToken {
    /// `status.authenticated`; everything else is meaningless when false.
    pub authenticated: bool,
    /// `status.user.username`, e.g. `system:serviceaccount:{ns}:{name}`.
    pub username: String,
    /// Pod UID from the bound-token `user.extra` claims, when the API server
    /// attested one. Absence is not neutral: this design requires pod-bound.
    pub pod_uid: Option<String>,
    /// `status.audiences`: the audiences this token is actually valid for.
    pub audiences: Vec<String>,
}

/// Content-free upload refusal classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum UploadAuthError {
    /// TokenReview did not authenticate the token.
    #[error("upload token is not authenticated")]
    Unauthenticated,
    /// The token is not valid for the slot's results-service audience.
    #[error("upload token audience is not admitted")]
    WrongAudience,
    /// The token identity is not the current writer's ServiceAccount or Pod.
    #[error("upload identity is not the admitted eval writer")]
    WrongIdentity,
    /// The token carries no pod-bound identity, which this design requires.
    #[error("upload token is not pod-bound")]
    NotPodBound,
    /// The claimed epoch is not the canonical current writer epoch.
    #[error("upload writer epoch is stale")]
    StaleEpoch,
}

/// Admits an upload only when every claim binds the exact current writer.
pub fn authorize_upload(
    admission: &WriterAdmission,
    claimed_epoch: u64,
    token: &ReviewedToken,
) -> Result<(), UploadAuthError> {
    if !token.authenticated {
        return Err(UploadAuthError::Unauthenticated);
    }
    if !token.audiences.contains(&admission.audience) {
        return Err(UploadAuthError::WrongAudience);
    }
    let expected_username = format!(
        "system:serviceaccount:{}:{}",
        admission.control_namespace, admission.service_account
    );
    if token.username != expected_username {
        return Err(UploadAuthError::WrongIdentity);
    }
    match &token.pod_uid {
        None => return Err(UploadAuthError::NotPodBound),
        Some(pod_uid) if *pod_uid != admission.pod_uid => {
            return Err(UploadAuthError::WrongIdentity);
        }
        Some(_) => {}
    }
    if claimed_epoch != admission.epoch {
        return Err(UploadAuthError::StaleEpoch);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn admission() -> WriterAdmission {
        WriterAdmission {
            control_namespace: "eval-slot-7-control".to_owned(),
            service_account: "eval-controller".to_owned(),
            audience: "aiperf-results".to_owned(),
            pod_uid: "b".repeat(36),
            epoch: 3,
        }
    }

    fn token() -> ReviewedToken {
        ReviewedToken {
            authenticated: true,
            username: "system:serviceaccount:eval-slot-7-control:eval-controller".to_owned(),
            pod_uid: Some("b".repeat(36)),
            audiences: vec!["aiperf-results".to_owned()],
        }
    }

    #[test]
    fn only_controller_status_is_an_upload_writer_role() {
        assert_eq!(
            WriterRole::from_status("controller"),
            Some(WriterRole::Controller)
        );
        assert_eq!(WriterRole::from_status("custodian"), None);
        assert_eq!(WriterRole::from_status("unknown"), None);
    }

    #[test]
    fn exact_current_writer_is_admitted() {
        assert!(authorize_upload(&admission(), 3, &token()).is_ok());
    }

    #[test]
    fn every_binding_failure_is_refused_independently() {
        let admission = admission();
        let mut unauthenticated = token();
        unauthenticated.authenticated = false;
        assert_eq!(
            authorize_upload(&admission, 3, &unauthenticated),
            Err(UploadAuthError::Unauthenticated)
        );
        let mut wrong_audience = token();
        wrong_audience.audiences = vec!["kubernetes.default".to_owned()];
        assert_eq!(
            authorize_upload(&admission, 3, &wrong_audience),
            Err(UploadAuthError::WrongAudience)
        );
        let mut custodian_sa = token();
        custodian_sa.username =
            "system:serviceaccount:eval-slot-7-control:eval-custodian".to_owned();
        assert_eq!(
            authorize_upload(&admission, 3, &custodian_sa),
            Err(UploadAuthError::WrongIdentity)
        );
        let mut unbound = token();
        unbound.pod_uid = None;
        assert_eq!(
            authorize_upload(&admission, 3, &unbound),
            Err(UploadAuthError::NotPodBound)
        );
        let mut wrong_pod = token();
        wrong_pod.pod_uid = Some("c".repeat(36));
        assert_eq!(
            authorize_upload(&admission, 3, &wrong_pod),
            Err(UploadAuthError::WrongIdentity)
        );
        assert_eq!(
            authorize_upload(&admission, 2, &token()),
            Err(UploadAuthError::StaleEpoch)
        );
    }

    #[test]
    fn token_shape_is_bounded_exact_and_never_trimmed() {
        assert!(well_formed_token("header.payload.signature"));
        for token in [
            "",
            "has space",
            "trailing\n",
            "\tleading",
            "snowman-\u{2603}",
            &"a".repeat(MAX_TOKEN_BYTES + 1),
        ] {
            assert!(!well_formed_token(token));
        }
        assert!(well_formed_token(&"a".repeat(MAX_TOKEN_BYTES)));
    }
}
