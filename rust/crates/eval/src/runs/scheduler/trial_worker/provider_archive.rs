// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Original Session native capture and root settlement before collection/freeze.

use std::fs::File;

use crate::model::wire::task::runtime::TaskRuntimeError;
use crate::model::wire::trial::record::StageFailure;
use crate::model::wire::trial::stage::TrialStage;
use crate::runs::external_agent::provider::archive_sink::ProviderArtifactArchive;
use crate::runs::external_agent::provider::invocation::archive::{
    ProviderArchiveError, ProviderArchiveFailure,
};

use super::ExternalSession;

fn failure(reason: &str) -> StageFailure {
    StageFailure {
        stage: TrialStage::Freeze,
        reason: reason.to_owned(),
        admission: None,
    }
}

pub(super) async fn settle(
    session: &mut ExternalSession,
    quiesced: &crate::runs::trial::QuiescedAgentCapture<'_>,
    output: Option<&File>,
) -> Result<(), StageFailure> {
    let Some(invocation) = session.prepared_invocation.as_mut() else {
        // Early original quiescence may precede the application callback. A live
        // bound runtime without its Invocation is different: do not reconstruct it.
        return if session.runtime.is_none() && session.invocation.is_some() {
            Ok(())
        } else {
            Err(failure(
                "original bound provider Invocation custody unavailable",
            ))
        };
    };
    let readiness = (|| {
        let runtime = session
            .runtime
            .as_ref()
            .ok_or(ProviderArchiveError::Source(TaskRuntimeError::Admission))?;
        if &runtime.identity() != quiesced.identity() {
            return Err(ProviderArchiveError::Source(TaskRuntimeError::Identity));
        }
        let secrets = runtime
            .capture_redactions()
            .map_err(ProviderArchiveError::Source)?;
        let output = output.ok_or(ProviderArchiveError::Persistence)?;
        Ok((output, secrets))
    })();
    // Initialization cannot bypass retirement. A missing original destination or
    // private inventory explicitly refuses publication, never uses empty masking
    // or a manufactured directory as substitute authority.
    let initialization_error = readiness.as_ref().err().copied();
    let mut sink = ProviderArtifactArchive::from_readiness(readiness);
    #[cfg(test)]
    if session.fail_provider_publication {
        sink.fail_publication_for_test();
    }
    let result = invocation
        .settle_quiesced_resources(&mut sink, &session.clock)
        .await;
    let result = match (result, initialization_error) {
        (Ok(observations), Some(capture)) => Err(ProviderArchiveFailure {
            capture: Some(capture),
            retirement: None,
            observations: Box::new(observations),
        }),
        (Err(mut failure), Some(capture)) => {
            if failure
                .capture
                .is_none_or(ProviderArchiveError::is_optional_public_loss)
            {
                failure.capture = Some(capture);
            }
            Err(failure)
        }
        (result, _) => result,
    };
    let (observations, capture_error, retirement_error) = match &result {
        Ok(observations) => (observations, None, None),
        Err(failure) => (
            &*failure.observations,
            failure.capture.map(|error| error.to_string()),
            failure.retirement.map(|error| error.to_string()),
        ),
    };
    let publication = (|| -> Result<(), ProviderArchiveError> {
        let payload = serde_json::to_vec(&serde_json::json!({
        "schema": "aiperf.eval.provider-native-settlement/1",
        "original_task_id": quiesced.identity().task_id,
        "original_task_generation": quiesced.identity().generation,
        "agent_outcome_observed": quiesced.record().agent.is_some(),
        "settlement_succeeded": result.is_ok(),
        "capture_error": capture_error, "retirement_error": retirement_error,
        "observed_selections": observations.selections.len(),
        "original_member_count": observations.selections.iter().map(|selection| selection.members).collect::<Vec<_>>(),
        "original_output_observed": observations.output.is_some(),
        "unavailable_sources": observations.unavailable_sources,
        "public_artifact_failures": observations.public_artifact_failures,
        "continuation_authority": false,
    })).map_err(|_| ProviderArchiveError::PublicArtifact)?;
        #[cfg(unix)]
        {
            let directory = output.ok_or(ProviderArchiveError::Persistence)?;
            #[cfg(test)]
            if session.fail_provider_observation {
                return Err(
                    crate::runs::external_agent::provider::archive_sink::classify_publication(
                        &std::io::Error::from(std::io::ErrorKind::PermissionDenied).into(),
                    ),
                );
            }
            aiperf_core::fsio::artifact_file::write_create_new_at(
                directory,
                "provider-native-settlement.json",
                &payload,
            )
            .map_err(|error| {
                crate::runs::external_agent::provider::archive_sink::classify_publication(&error)
            })?;
            directory.sync_all().map_err(|error| {
                crate::runs::external_agent::provider::archive_sink::classify_publication(
                    &error.into(),
                )
            })?;
            Ok(())
        }
        #[cfg(not(unix))]
        {
            let _ = payload;
            Err(ProviderArchiveError::PublicArtifact)
        }
    })();
    let result = match result {
        Ok(_) => Ok(()),
        Err(error) if error.is_optional_public_loss() => {
            tracing::debug!(
                "optional provider native capture unavailable after original root settlement"
            );
            Ok(())
        }
        Err(_) => Err(failure(
            "original provider archive boundary or credential-root retirement failed",
        )),
    };
    let publication = match publication {
        Err(error) if error.is_optional_public_loss() => {
            tracing::debug!("optional provider settlement observation unavailable");
            Ok(())
        }
        Err(_) => Err(failure("publishing original provider settlement failed")),
        Ok(()) => Ok(()),
    };
    result.and(publication)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runs::external_agent::provider::invocation::archive::ProviderArchiveObservations;

    #[tokio::test]
    async fn independent_capture_boundary_runs_after_primary_native_failure() {
        let observed = std::cell::Cell::new(false);
        let result = super::super::capture_boundaries(Err(failure("native primary")), async {
            tokio::task::yield_now().await;
            observed.set(true);
            Err(failure("listener integrity"))
        })
        .await
        .unwrap_err();
        assert!(observed.get());
        assert!(result.reason.starts_with("native primary"));
        assert!(result.reason.contains("listener integrity"));
    }

    #[test]
    fn optional_capture_never_erases_retirement_or_authority_failure() {
        let mut observed = ProviderArchiveFailure {
            capture: Some(ProviderArchiveError::Unavailable),
            retirement: None,
            observations: Box::new(ProviderArchiveObservations::default()),
        };
        assert!(observed.is_optional_public_loss());
        observed.retirement = Some(TaskRuntimeError::Uncertain);
        assert!(!observed.is_optional_public_loss());
        observed.retirement = None;
        observed.capture = Some(ProviderArchiveError::Persistence);
        assert!(!observed.is_optional_public_loss());
        observed.capture = Some(ProviderArchiveError::Source(TaskRuntimeError::Identity));
        assert!(!observed.is_optional_public_loss());
    }
}
