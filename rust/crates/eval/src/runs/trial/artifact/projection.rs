// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Derive verifier uploads from one anchored final host view of sealed captures.
//! Acquisition outcomes remain unchanged. Recollected and skipped declarations
//! observe the same final inodes, while raw archive history never becomes upload
//! authority. This module does not extract archives into the host filesystem.

use crate::model::wire::artifact_transfer::{ArtifactTransferCause, ArtifactTransferIssue};
use crate::model::wire::plan::ArtifactSpec;
#[cfg(unix)]
use crate::runs::trial::ArtifactOutcome;
use crate::runs::trial::CollectedArtifact;
use crate::runs::trial::artifact::spool::ArtifactSpool;
#[cfg(unix)]
use sha2::{Digest, Sha256};
#[cfg(unix)]
use std::{
    io::{self, Write},
    path::Path,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HostApplication {
    #[cfg(unix)]
    NotCollected,
    #[cfg(unix)]
    PreparedDestination,
    #[cfg(unix)]
    Applied,
    FailedPrefix,
}

/// Private, already-materialized upload bytes; not a wire or Install contract.
pub(crate) struct VerifierArtifactUpload {
    pub(crate) declaration: ArtifactSpec,
    pub(crate) ordinal: usize,
    pub(crate) is_directory: bool,
    pub(crate) archive: ArtifactSpool,
    pub(crate) sha256: [u8; 32],
    pub(crate) length: u64,
}

#[cfg(unix)]
struct HashedWriter<W> {
    output: W,
    digest: Sha256,
    length: u64,
}
#[cfg(unix)]
impl<W: Write> Write for HashedWriter<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        crate::runs::trial::artifact::io::checkpoint().map_err(io::Error::other)?;
        let count = self.output.write(bytes)?;
        self.digest.update(&bytes[..count]);
        self.length = self
            .length
            .checked_add(count as u64)
            .ok_or_else(|| io::Error::other("final artifact length overflow"))?;
        Ok(count)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.output.flush()
    }
}

pub(crate) struct ProjectedArtifacts {
    pub(crate) uploads: Vec<VerifierArtifactUpload>,
    pub(crate) applications: Vec<HostApplication>,
    pub(crate) issues: Vec<ArtifactTransferIssue>,
}

#[cfg(unix)]
fn kind_conflict(error: &io::Error) -> bool {
    matches!(error.raw_os_error(), Some(libc::ENOTDIR | libc::EISDIR))
}

/// The caller passes only owned artifact data into the reaper-tracked blocking
/// owner. Runtime handles and the whole trial record never cross that seam.
pub(crate) fn prepare_verifier_artifacts(
    artifacts: &[CollectedArtifact],
) -> Result<ProjectedArtifacts, String> {
    #[cfg(not(unix))]
    {
        let _ = artifacts;
        Err("private artifact projection requires descriptor-relative host support".into())
    }
    #[cfg(unix)]
    {
        use crate::runs::trial::artifact::tree::unix::{Tree, TreeKind};
        let directory = tempfile::tempdir().map_err(|_| "creating private artifact projection")?;
        let mut tree = Tree::create(directory.path(), TreeKind::Projection)
            .map_err(|_| "opening anchored artifact projection")?;
        let mut applications = Vec::new();
        applications
            .try_reserve_exact(artifacts.len())
            .map_err(|_| "allocating artifact projection outcomes")?;
        applications.resize(artifacts.len(), HostApplication::NotCollected);
        let mut issues = Vec::new();
        for (ordinal, artifact) in artifacts.iter().enumerate() {
            if artifact.declaration.service_presence().is_none() {
                issues
                    .try_reserve(1)
                    .map_err(|_| "allocating provenance observations")?;
                issues.push(ArtifactTransferIssue::Unavailable {
                    ordinal,
                    cause: ArtifactTransferCause::DeclarationProvenanceUnavailable,
                });
            }
            if let ArtifactOutcome::Collected { payload } = &artifact.outcome
                && (0..payload.len()).any(|ordinal| {
                    payload
                        .member(ordinal)
                        .is_none_or(|member| member.mtime.is_none())
                })
            {
                issues
                    .try_reserve(1)
                    .map_err(|_| "allocating timestamp observations")?;
                issues.push(ArtifactTransferIssue::Unavailable {
                    ordinal,
                    cause: ArtifactTransferCause::TimestampProvenanceUnavailable,
                });
            }
            if artifact.selected_kind().is_none() {
                issues
                    .try_reserve(1)
                    .map_err(|_| "allocating collection kind observations")?;
                issues.push(ArtifactTransferIssue::Unavailable {
                    ordinal,
                    cause: ArtifactTransferCause::CollectionKindProvenanceUnavailable,
                });
            }
        }
        if !issues.is_empty() {
            return Ok(ProjectedArtifacts {
                applications,
                issues,
                uploads: Vec::new(),
            });
        }
        // Harbor writes after the main pass and again after the sidecar pass.
        // All sidecars in that second call share a single manifest append.
        for main in [true, false] {
            let mut manifest = Vec::new();
            let mut ordinals = Vec::new();
            for (ordinal, artifact) in artifacts
                .iter()
                .enumerate()
                .filter(|(_, artifact)| (artifact.declaration.service() == "main") == main)
            {
                crate::runs::trial::artifact::io::checkpoint()?;
                let destination = artifact.destination();
                let target = Path::new(&destination);
                let application = match &artifact.outcome {
                    ArtifactOutcome::Collected { .. } => match tree.materialize(artifact, target) {
                        Ok(_) => HostApplication::Applied,
                        Err(error)
                            if kind_conflict(&error)
                                || crate::runs::trial::artifact::payload::mtime::is_conversion_failure(
                                    &error,
                                ) =>
                        {
                            HostApplication::FailedPrefix
                        }
                        Err(_) => return Err("materializing sealed artifact projection".into()),
                    },
                    ArtifactOutcome::Missing | ArtifactOutcome::Unavailable
                        if artifact.collection_kind.is_some() =>
                    {
                        // Harbor creates the directory target, or only a file's
                        // parent, before attempting the selected download route.
                        let kind = artifact.collection_kind.ok_or("missing collection kind")?;
                        match tree.prepare_failed_collection(target, kind) {
                            Ok(()) => HostApplication::PreparedDestination,
                            Err(error) if kind_conflict(&error) => HostApplication::FailedPrefix,
                            Err(_) => return Err("preparing failed artifact destination".into()),
                        }
                    }
                    _ => HostApplication::NotCollected,
                };
                applications[ordinal] = application;
                let mut entry = crate::runs::trial::artifact::manifest::Entry::captured(artifact)
                    .map_err(str::to_owned)?;
                if application == HostApplication::FailedPrefix {
                    entry.status = crate::runs::trial::artifact::manifest::Status::Failed;
                }
                manifest
                    .try_reserve(1)
                    .map_err(|_| "allocating manifest entries")?;
                ordinals
                    .try_reserve(1)
                    .map_err(|_| "allocating manifest observations")?;
                manifest.push(entry);
                ordinals.push(ordinal);
            }
            if ordinals.is_empty() {
                continue;
            }
            use crate::runs::trial::artifact::tree::unix::ManifestEffect;
            let effect = tree
                .append_manifest(&manifest)
                .map_err(|_| "applying contained host manifest side effect")?;
            let cause = match effect {
                ManifestEffect::AuthorityBoundary => {
                    Some(ArtifactTransferCause::ManifestHostAuthorityBoundary)
                }
                ManifestEffect::WriteFailed => Some(ArtifactTransferCause::ManifestWriteFailed),
                _ => None,
            };
            if let Some(cause) = cause {
                issues
                    .try_reserve(ordinals.len())
                    .map_err(|_| "allocating manifest observations")?;
                issues.extend(
                    ordinals
                        .into_iter()
                        .map(|ordinal| ArtifactTransferIssue::Omitted { ordinal, cause }),
                );
            }
        }
        let mut uploads = Vec::new();
        uploads
            .try_reserve_exact(artifacts.len())
            .map_err(|_| "allocating verifier artifact uploads")?;
        for (ordinal, artifact) in artifacts.iter().enumerate() {
            crate::runs::trial::artifact::io::checkpoint()?;
            let destination = artifact.destination();
            let mut archive =
                tempfile::NamedTempFile::new().map_err(|_| "creating final artifact spool")?;
            let source = Path::new(artifact.declaration.source().trim_start_matches('/'));
            let mut output = HashedWriter {
                output: archive.as_file_mut(),
                digest: Sha256::new(),
                length: 0,
            };
            let is_directory =
                match tree.write_final_archive(Path::new(&destination), source, &mut output) {
                    Ok(is_directory) => is_directory,
                    Err(error)
                        if crate::runs::trial::artifact::tree::unix::is_host_authority_boundary(
                            &error,
                        ) =>
                    {
                        issues
                            .try_reserve(1)
                            .map_err(|_| "allocating artifact transfer evidence")?;
                        issues.push(ArtifactTransferIssue::Unavailable {
                            ordinal,
                            cause: ArtifactTransferCause::HostAuthorityBoundary,
                        });
                        continue;
                    }
                    Err(_) => return Err("serializing contained final artifact state".into()),
                };
            let length = output.length;
            let sha256 = output.digest.finalize().into();
            if let Some(is_directory) = is_directory {
                archive
                    .as_file()
                    .sync_all()
                    .map_err(|_| "syncing final artifact spool")?;
                uploads.push(VerifierArtifactUpload {
                    declaration: artifact.declaration.clone(),
                    ordinal,
                    is_directory,
                    archive: ArtifactSpool::Temporary(archive),
                    sha256,
                    length,
                });
            }
        }
        Ok(ProjectedArtifacts {
            uploads,
            applications,
            issues,
        })
    }
}

#[derive(Debug)]
pub(crate) enum ArtifactRestoreError {
    ControlBoundary,
    Failed(String),
}
impl std::fmt::Display for ArtifactRestoreError {
    fn fmt(&self, output: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ControlBoundary => {
                output.write_str("artifact restore reached protected task control authority")
            }
            Self::Failed(reason) => output.write_str(reason),
        }
    }
}
impl std::error::Error for ArtifactRestoreError {}

/// Stream one derived final view into the actual verifier-owned Harness context.
/// An observed successful exit includes delivered StdinEof; settlement alone
/// cannot authorize transfer success or waive truncated/failed streamed input.
pub(crate) async fn restore_verifier_artifact(
    task: &crate::execution::task_runtime::TaskRuntime,
    context: &crate::model::wire::task::runtime::TaskCommandContext,
    clock: &std::rc::Rc<dyn aiperf_core::clock::Clock>,
    upload: &VerifierArtifactUpload,
) -> Result<Vec<ArtifactTransferIssue>, ArtifactRestoreError> {
    use crate::execution::Deadline;
    use crate::model::wire::task::protocol::CommandPurpose;
    use crate::model::wire::task::runtime::CommandState;
    use std::time::Duration;
    let failed = |reason: &str| ArtifactRestoreError::Failed(reason.to_owned());
    let protections = task
        .path_protections()
        .map_err(|_| failed("verifier path protections are unavailable"))?;
    let helper = protections
        .command_authority
        .as_ref()
        .and_then(|path| path.to_str())
        .ok_or_else(|| failed("verifier command authority is unavailable"))?;
    let host = upload.declaration.host_target();
    let basename = host
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("root");
    let mut argv = vec![
        helper.to_owned(),
        "artifact-restore-v1".into(),
        upload.declaration.source().to_owned(),
        if upload.is_directory {
            "directory".into()
        } else {
            "file".into()
        },
        basename.to_owned(),
        upload
            .sha256
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect(),
        upload.length.to_string(),
    ];
    for (flag, paths) in [
        ("--subtree", &protections.protected_subtrees),
        ("--leaf", &protections.protected_leaves),
    ] {
        for path in paths {
            let path = path
                .to_str()
                .ok_or_else(|| failed("invalid verifier control path encoding"))?;
            argv.push(flag.to_owned());
            argv.push(path.to_owned());
        }
    }
    let reader = upload
        .archive
        .reader()
        .map_err(|_| failed("opening held final artifact spool"))?;
    if reader
        .length()
        .map_err(|_| failed("measuring held final artifact spool"))?
        != upload.length
    {
        return Err(failed("final artifact spool length changed"));
    }
    let deadline =
        Deadline::from_timeout(clock.clone(), crate::runs::trial::HARNESS_COMMAND_TIMEOUT);
    let mut command = crate::runs::trial::commands::command(context, CommandPurpose::Harness, argv);
    command.lifetime = Some(crate::runs::trial::HARNESS_COMMAND_TIMEOUT);
    let identity = task.identity().clone();
    let mut session = task
        .start_harness_with_stdin(command, Box::new(reader), &deadline)
        .await
        .map_err(|_| failed("starting supervised artifact restore"))?;
    loop {
        let observation = session
            .observe(Duration::from_secs(60))
            .await
            .map_err(|_| failed("artifact restore transport or input completion failed"))?;
        let code = match observation.state {
            CommandState::Running => {
                if deadline.remaining().is_err() {
                    session
                        .settle(Duration::from_secs(60))
                        .await
                        .map_err(|_| failed("artifact restore settlement is uncertain"))?;
                    return Err(failed("artifact restore deadline exhausted"));
                }
                continue;
            }
            CommandState::Exited { exit_code } => exit_code,
            CommandState::Settled { .. } => {
                return Err(failed(
                    "artifact restore terminated before normal completion",
                ));
            }
        };
        let settlement = session
            .settle(Duration::from_secs(60))
            .await
            .map_err(|_| failed("artifact restore terminal custody is uncertain"))?;
        if settlement.identity() != &identity
            || settlement.command_id() != session.command_id()
            || settlement.state() != observation.state
        {
            return Err(failed("artifact restore terminal identity changed"));
        }
        if code == 83 {
            return Err(ArtifactRestoreError::ControlBoundary);
        }
        if code != 0 {
            return Err(failed("artifact extraction did not exit successfully"));
        }
        if observation.is_truncated {
            return Err(failed("artifact restore receipt was truncated"));
        }
        let receipt = std::str::from_utf8(&observation.stdout)
            .map_err(|_| failed("invalid artifact restore receipt"))?;
        let fields: Vec<_> = receipt.split_ascii_whitespace().collect();
        let ["artifact-restore-v1", omitted, cleanup, mountpoints] = fields.as_slice() else {
            return Err(failed("artifact restore receipt is absent or invalid"));
        };
        let parse = |value: &str| {
            value
                .parse::<u64>()
                .map_err(|_| failed("invalid artifact restore count"))
        };
        let (omitted, errors, mountpoints) =
            (parse(omitted)?, parse(cleanup)?, parse(mountpoints)?);
        if mountpoints > errors {
            return Err(failed("inconsistent artifact cleanup receipt"));
        }
        let mut issues = Vec::new();
        if omitted != 0 {
            issues.push(ArtifactTransferIssue::Omitted {
                ordinal: upload.ordinal,
                cause: ArtifactTransferCause::MechanismOwnedPaths,
            });
        }
        if errors != 0 {
            issues.push(ArtifactTransferIssue::CleanupTolerated {
                ordinal: upload.ordinal,
                errors,
                mountpoints,
            });
        }
        return Ok(issues);
    }
}

#[cfg(all(test, unix))]
#[expect(
    clippy::unwrap_used,
    clippy::unreachable,
    reason = "panic-lint ratchet: test code under cfg(all(test, ...)), which clippy does not treat as test code"
)]
mod tests {
    use super::*;
    use crate::model::wire::plan::ComposeServiceName;
    use crate::runs::trial::artifact::tree::tests::{Entry, artifact};
    use std::io::Read;

    #[test]
    fn artifact_digest_tracks_only_accepted_stream_bytes() {
        struct ShortWriter(Vec<u8>);
        impl Write for ShortWriter {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                let count = bytes.len().min(3);
                self.0.extend_from_slice(&bytes[..count]);
                Ok(count)
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        for payload in [b"".as_slice(), b"streamed artifact bytes"] {
            let mut writer = HashedWriter {
                output: ShortWriter(Vec::new()),
                digest: Sha256::new(),
                length: 0,
            };
            writer.write_all(payload).unwrap();
            writer.flush().unwrap();
            assert_eq!(writer.output.0, payload);
            assert_eq!(writer.length, payload.len() as u64);
            assert_eq!(writer.digest.finalize(), Sha256::digest(payload));
        }
    }

    fn captured(
        source: &str,
        destination: &str,
        entries: &[Entry<'_>],
        directory: bool,
        filtered: bool,
    ) -> CollectedArtifact {
        let mut capture = artifact(entries, directory, filtered, destination);
        capture.declaration = ArtifactSpec::collected_for_service(
            source.into(),
            Some(destination.into()),
            if filtered {
                vec!["never-match-this-pattern".into()]
            } else {
                vec![]
            },
            ComposeServiceName::main(),
        );
        capture
    }

    fn diagnostic(source: &str, destination: &str, outcome: ArtifactOutcome) -> CollectedArtifact {
        CollectedArtifact {
            declaration: ArtifactSpec::collected_for_service(
                source.into(),
                Some(destination.into()),
                vec![],
                ComposeServiceName::main(),
            ),
            collection_kind: if matches!(&outcome, ArtifactOutcome::Collision) {
                None
            } else {
                Some(crate::runs::trial::ArtifactKind::File)
            },
            outcome,
        }
    }

    type Member = (Vec<u8>, u8, Option<Vec<u8>>, Vec<u8>);
    fn members(upload: &VerifierArtifactUpload) -> Vec<Member> {
        let mut archive = tar::Archive::new(upload.archive.reader().unwrap());
        archive
            .entries()
            .unwrap()
            .map(|entry| {
                let mut entry = entry.unwrap();
                let mut bytes = Vec::new();
                entry.read_to_end(&mut bytes).unwrap();
                (
                    entry.path_bytes().into_owned(),
                    entry.header().entry_type().as_byte(),
                    entry.link_name_bytes().map(|name| name.into_owned()),
                    bytes,
                )
            })
            .collect()
    }
    fn file_bytes(upload: &VerifierArtifactUpload) -> Vec<u8> {
        members(upload)
            .into_iter()
            .flat_map(|(_, _, _, bytes)| bytes)
            .collect()
    }

    #[test]
    fn skipped_and_unavailable_targets_observe_final_bytes_at_original_sources() {
        let artifacts = [
            captured(
                "/a",
                "shared",
                &[(b"file", b'0', 0o640, b"A")],
                false,
                false,
            ),
            diagnostic("/b", "shared", ArtifactOutcome::Collision),
            diagnostic("/a", "shared", ArtifactOutcome::Unavailable),
            diagnostic("/missing", "absent", ArtifactOutcome::Unavailable),
        ];
        let projected = prepare_verifier_artifacts(&artifacts).unwrap();
        assert_eq!(projected.uploads.len(), 3);
        for (upload, source) in projected.uploads.iter().zip(["/a", "/b", "/a"]) {
            assert_eq!(upload.declaration.source(), source);
            assert!(!upload.is_directory);
            assert_eq!(members(upload)[0].0, source.as_bytes()[1..]);
            assert_eq!(file_bytes(upload), b"A");
        }
    }

    #[test]
    fn repeated_directory_downloads_overlay_and_sealed_retry_has_identical_final_view() {
        let artifacts = [
            captured(
                "/data",
                "shared",
                &[
                    (b".", b'5', 0o755, b""),
                    (b"b", b'0', 0o640, b"B"),
                    (b"same", b'0', 0o640, b"old"),
                ],
                true,
                true,
            ),
            captured(
                "/data",
                "shared",
                &[
                    (b".", b'5', 0o755, b""),
                    (b"a", b'0', 0o640, b"A"),
                    (b"same", b'0', 0o640, b"new"),
                ],
                true,
                true,
            ),
        ];
        let projected = prepare_verifier_artifacts(&artifacts).unwrap();
        assert_eq!(projected.uploads.len(), 2);
        for upload in &projected.uploads {
            assert_eq!(file_bytes(upload), b"ABnew");
        }
        let directory = tempfile::tempdir().unwrap();
        let seal = crate::runs::trial::persist_raw_artifacts(directory.path(), &artifacts).unwrap();
        let restored = crate::runs::trial::reload_raw_artifacts(directory.path(), &seal).unwrap();
        let retry = prepare_verifier_artifacts(&restored).unwrap();
        for (before, after) in projected.uploads.iter().zip(&retry.uploads) {
            assert_eq!(members(before), members(after));
        }
    }

    #[test]
    fn missing_prepares_only_host_parents_and_collision_can_upload_that_tree() {
        let artifacts = [
            diagnostic("/missing", "shared/sub/f", ArtifactOutcome::Missing),
            diagnostic("/parent", "shared", ArtifactOutcome::Collision),
            diagnostic("/other", "absent", ArtifactOutcome::Missing),
        ];
        let projected = prepare_verifier_artifacts(&artifacts).unwrap();
        assert_eq!(
            projected.applications,
            [
                HostApplication::PreparedDestination,
                HostApplication::NotCollected,
                HostApplication::PreparedDestination
            ]
        );
        assert_eq!(projected.uploads.len(), 1);
        assert_eq!(projected.uploads[0].declaration.source(), "/parent");
        let entries = members(&projected.uploads[0]);
        assert_eq!(
            entries
                .iter()
                .map(|entry| entry.0.as_slice())
                .collect::<Vec<_>>(),
            [b"parent".as_slice(), b"parent/sub"]
        );
        assert!(file_bytes(&projected.uploads[0]).is_empty());
    }

    #[test]
    fn completed_failure_preserves_selected_file_and_directory_creation_effects() {
        let mut directory = diagnostic(
            "/folder.txt",
            "failed-directory",
            ArtifactOutcome::Unavailable,
        );
        directory.collection_kind = Some(crate::runs::trial::ArtifactKind::Directory);
        let artifacts = [
            diagnostic("/file", "shared/sub/file", ArtifactOutcome::Unavailable),
            diagnostic("/parent", "shared", ArtifactOutcome::Collision),
            directory,
        ];
        let projected = prepare_verifier_artifacts(&artifacts).unwrap();
        assert_eq!(
            projected.applications,
            [
                HostApplication::PreparedDestination,
                HostApplication::NotCollected,
                HostApplication::PreparedDestination,
            ]
        );
        assert_eq!(projected.uploads.len(), 2);
        assert_eq!(projected.uploads[0].declaration.source(), "/parent");
        assert_eq!(
            members(&projected.uploads[0])
                .iter()
                .map(|entry| entry.0.clone())
                .collect::<Vec<_>>(),
            [b"parent".to_vec(), b"parent/sub".to_vec()]
        );
        assert_eq!(projected.uploads[1].declaration.source(), "/folder.txt");
        assert!(projected.uploads[1].is_directory);
        assert_eq!(members(&projected.uploads[1])[0].0, b"folder.txt");
        assert!(file_bytes(&projected.uploads[1]).is_empty());
        let mut unknown = diagnostic("/unknown", "unproved/tree", ArtifactOutcome::Unavailable);
        unknown.collection_kind = None;
        let projected = prepare_verifier_artifacts(&[unknown]).unwrap();
        assert_eq!(projected.applications, [HostApplication::NotCollected]);
        assert!(projected.uploads.is_empty());
        assert_eq!(
            projected.issues,
            [ArtifactTransferIssue::Unavailable {
                ordinal: 0,
                cause: ArtifactTransferCause::CollectionKindProvenanceUnavailable,
            }]
        );
    }

    #[test]
    fn directory_file_kind_races_keep_prior_state_and_file_source_basename() {
        let artifacts = [
            captured(
                "/data",
                "shared",
                &[(b".", b'5', 0o755, b""), (b"kept", b'0', 0o640, b"A")],
                true,
                false,
            ),
            captured(
                "/data",
                "shared",
                &[(b"file", b'0', 0o640, b"B")],
                false,
                false,
            ),
        ];
        let projected = prepare_verifier_artifacts(&artifacts).unwrap();
        assert_eq!(
            projected.applications,
            [HostApplication::Applied, HostApplication::Applied]
        );
        for upload in &projected.uploads {
            assert_eq!(file_bytes(upload), b"BA");
        }
        let artifacts = [
            captured(
                "/data",
                "shared",
                &[(b"file", b'0', 0o640, b"old")],
                false,
                false,
            ),
            captured(
                "/data",
                "shared",
                &[(b".", b'5', 0o755, b""), (b"child", b'0', 0o640, b"new")],
                true,
                false,
            ),
        ];
        let projected = prepare_verifier_artifacts(&artifacts).unwrap();
        assert_eq!(
            projected.applications,
            [HostApplication::Applied, HostApplication::FailedPrefix]
        );
        for upload in &projected.uploads {
            assert_eq!(file_bytes(upload), b"old");
        }
    }

    #[test]
    fn final_inode_view_preserves_copy_and_data_hardlink_overwrite_difference() {
        for filtered in [false, true] {
            let artifacts = [captured(
                "/data",
                "tree",
                &[
                    (b".", b'5', 0o755, b""),
                    (b"file", b'0', 0o640, b"old"),
                    (b"alias", b'1', 0o640, b"file"),
                    (b"file", b'0', 0o640, b"new"),
                    (b"raw-\xff", b'2', 0o777, b"file"),
                ],
                true,
                filtered,
            )];
            let projected = prepare_verifier_artifacts(&artifacts).unwrap();
            let entries = members(&projected.uploads[0]);
            let alias = entries
                .iter()
                .find(|entry| entry.0 == b"data/alias")
                .unwrap();
            assert_eq!(alias.3, if filtered { b"new" } else { b"old" });
            let file = entries
                .iter()
                .find(|entry| entry.0 == b"data/file")
                .unwrap();
            if filtered {
                assert_eq!(file.1, b'1');
                assert_eq!(file.2.as_deref(), Some(b"data/alias".as_slice()));
            } else {
                assert_eq!(file.3, b"new");
            }
            let raw = entries
                .iter()
                .find(|entry| entry.0 == b"data/raw-\xff")
                .unwrap();
            assert_eq!(raw.1, b'2');
            assert_eq!(raw.2.as_deref(), Some(b"file".as_slice()));
        }
    }

    #[test]
    fn root_upload_contains_canonical_manifest_and_sealed_source_remains_unchanged() {
        let artifacts = [captured(
            "/",
            ".",
            &[
                (b".", b'5', 0o755, b""),
                (b"manifest.json", b'0', 0o640, b"invalid old manifest"),
                (b"file", b'0', 0o640, b"data"),
            ],
            true,
            false,
        )];
        let trial = tempfile::tempdir().unwrap();
        let seal = crate::runs::trial::persist_raw_artifacts(trial.path(), &artifacts).unwrap();
        let descriptor = std::fs::read(
            trial
                .path()
                .join("verification-input/artifacts/descriptor.json"),
        )
        .unwrap();
        let projected = prepare_verifier_artifacts(&artifacts).unwrap();
        assert!(projected.issues.is_empty());
        let entries = members(&projected.uploads[0]);
        let manifest = entries
            .iter()
            .find(|entry| entry.0 == b"manifest.json")
            .unwrap();
        let parsed: serde_json::Value = serde_json::from_slice(&manifest.3).unwrap();
        assert_eq!(parsed[0]["source"], "/");
        assert_eq!(parsed[0]["destination"], "artifacts");
        assert_eq!(parsed[0]["service"], "main");
        assert!(parsed[0].get("trust").is_none());
        assert!(!manifest.3.ends_with(b"\n"));
        assert_eq!(
            std::fs::read(
                trial
                    .path()
                    .join("verification-input/artifacts/descriptor.json")
            )
            .unwrap(),
            descriptor
        );
        let restored = crate::runs::trial::reload_raw_artifacts(trial.path(), &seal).unwrap();
        let ArtifactOutcome::Collected { payload } = &restored[0].outcome else {
            unreachable!()
        };
        let mut bytes = Vec::new();
        payload
            .member_reader(1)
            .unwrap()
            .read_to_end(&mut bytes)
            .unwrap();
        assert_eq!(bytes, b"invalid old manifest");
    }

    #[test]
    fn file_at_dot_lands_in_existing_root_and_manifest_directory_failure_is_tolerated() {
        let artifacts = [captured(
            "/source-file",
            ".",
            &[(b"file", b'0', 0o640, b"data")],
            false,
            false,
        )];
        let projected = prepare_verifier_artifacts(&artifacts).unwrap();
        assert!(projected.uploads[0].is_directory);
        assert!(
            members(&projected.uploads[0])
                .iter()
                .any(|entry| entry.0 == b"source-file/source-file")
        );
        let artifacts = [captured(
            "/data",
            "manifest.json",
            &[(b".", b'5', 0o755, b""), (b"file", b'0', 0o640, b"data")],
            true,
            false,
        )];
        let projected = prepare_verifier_artifacts(&artifacts).unwrap();
        assert!(projected.issues.iter().any(|issue| matches!(
            issue,
            ArtifactTransferIssue::Omitted {
                cause: ArtifactTransferCause::ManifestWriteFailed,
                ..
            }
        )));
        assert_eq!(file_bytes(&projected.uploads[0]), b"data");
    }

    #[test]
    fn manifest_appends_between_main_and_sidecar_passes_not_per_artifact() {
        let mut artifacts = [
            captured(
                "/main",
                "first",
                &[(b"file", b'0', 0o640, b"A")],
                false,
                false,
            ),
            captured("/side", ".", &[(b".", b'5', 0o755, b"")], true, false),
        ];
        artifacts[1].declaration = ArtifactSpec::collected_for_service(
            "/side".into(),
            Some(".".into()),
            vec![],
            ComposeServiceName::parse("sidecar").unwrap(),
        );
        let projected = prepare_verifier_artifacts(&artifacts).unwrap();
        let entries = members(&projected.uploads[1]);
        let manifest = entries
            .iter()
            .find(|entry| entry.0 == b"side/manifest.json")
            .unwrap();
        let parsed: serde_json::Value = serde_json::from_slice(&manifest.3).unwrap();
        assert_eq!(parsed.as_array().unwrap().len(), 2);
        assert_eq!(parsed[0]["source"], "/main");
        assert_eq!(parsed[1]["service"], "sidecar");
    }

    #[test]
    fn unknown_declaration_provenance_blocks_exact_regeneration_without_corruption_claim() {
        let mut capture = captured(
            "/data",
            "data",
            &[(b"file", b'0', 0o640, b"retained")],
            false,
            false,
        );
        capture.declaration = capture.declaration.with_service_presence(None).unwrap();
        let projected = prepare_verifier_artifacts(&[capture]).unwrap();
        assert!(projected.uploads.is_empty());
        assert_eq!(
            projected.issues,
            [ArtifactTransferIssue::Unavailable {
                ordinal: 0,
                cause: ArtifactTransferCause::DeclarationProvenanceUnavailable
            }]
        );
    }

    #[test]
    fn final_tar_preserves_raw_symlink_components_and_gnu_long_targets() {
        use crate::model::wire::task::protocol::{MemberKind, TransferMember};
        for target in [
            b"./real//".to_vec(),
            b"/absolute//target".to_vec(),
            b"a/../b".to_vec(),
            [vec![b'x'; 120], b"//tail".to_vec()].concat(),
        ] {
            let mut spool = tempfile::NamedTempFile::new().unwrap();
            spool.write_all(&target).unwrap();
            let payload = crate::runs::trial::ArtifactPayload::fixture(
                std::rc::Rc::new(spool),
                vec![
                    TransferMember {
                        path: "".into(),
                        kind: MemberKind::Dir,
                        mode: 0o755,
                        length: 0,
                        sha256: [0; 32],
                    },
                    TransferMember {
                        path: "link".into(),
                        kind: MemberKind::Symlink,
                        mode: 0o777,
                        length: target.len() as u64,
                        sha256: Sha256::digest(&target).into(),
                    },
                ],
            );
            let artifacts = [CollectedArtifact {
                declaration: ArtifactSpec::collected("/data".into(), Some("tree".into()), vec![]),
                collection_kind: Some(crate::runs::trial::ArtifactKind::Directory),
                outcome: ArtifactOutcome::Collected {
                    payload: std::sync::Arc::new(payload),
                },
            }];
            let projected = prepare_verifier_artifacts(&artifacts).unwrap();
            let entries = members(&projected.uploads[0]);
            let link = entries
                .iter()
                .find(|entry| entry.0 == b"data/link")
                .unwrap();
            assert_eq!(link.1, b'2');
            assert_eq!(link.2.as_deref(), Some(target.as_slice()));
        }
    }

    #[test]
    fn dangling_selected_link_skips_upload_without_erasing_its_sealed_capture() {
        let artifacts = [captured(
            "/link",
            "link",
            &[(b"link", b'2', 0o777, b"missing")],
            false,
            false,
        )];
        let projected = prepare_verifier_artifacts(&artifacts).unwrap();
        assert_eq!(projected.applications, [HostApplication::Applied]);
        assert!(projected.uploads.is_empty());
        let ArtifactOutcome::Collected { payload } = &artifacts[0].outcome else {
            unreachable!()
        };
        assert_eq!(payload.link_target(0).unwrap().unwrap(), b"missing");
    }
}
