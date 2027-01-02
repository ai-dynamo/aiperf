// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Original-venue Docker image DATA effects, not source or Fresh admission.

use sha2::{Digest, Sha256};

use super::*;
use crate::model::wire::artifact_capture::ArtifactCaptureFileIdentity;

struct HashedOutput<'a> {
    output: &'a mut dyn Write,
    hash: Sha256,
    length: u64,
}

impl Write for HashedOutput<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let count = self.output.write(bytes)?;
        let written = bytes
            .get(..count)
            .ok_or_else(|| io::Error::other("image archive sink count differs"))?;
        self.length = self
            .length
            .checked_add(count as u64)
            .ok_or_else(|| io::Error::other("image archive length overflow"))?;
        self.hash.update(written);
        Ok(count)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.output.flush()
    }
}

fn save_with(
    image_id: &str,
    output: &mut dyn Write,
    run: impl FnOnce(&[String], &mut dyn Write) -> Result<(), EvalExecutionError>,
) -> Result<ArtifactCaptureFileIdentity, EvalExecutionError> {
    if !crate::model::wire::image::is_sha256_digest(image_id) {
        return Err(EvalExecutionError::InvalidRecipe(
            "Docker image archive selector",
        ));
    }
    let arguments = ["image".into(), "save".into(), "--".into(), image_id.into()];
    let mut output = HashedOutput {
        output,
        hash: Sha256::new(),
        length: 0,
    };
    run(&arguments, &mut output)?;
    output.flush().map_err(|_| {
        EvalExecutionError::UnsupportedEnforcement("Docker image archive sink flush")
    })?;
    if output.length == 0 {
        return Err(EvalExecutionError::UnsupportedEnforcement(
            "Docker image archive is empty",
        ));
    }
    Ok(ArtifactCaptureFileIdentity {
        length: output.length,
        sha256: output.hash.finalize().into(),
    })
}

fn load_with(
    mut input: fs::File,
    run: impl FnOnce(&[String], fs::File) -> Result<(), EvalExecutionError>,
) -> Result<(), EvalExecutionError> {
    let refused = || EvalExecutionError::InvalidRecipe("Docker image archive input");
    let metadata = input.metadata().map_err(|_| refused())?;
    if !metadata.is_file()
        || metadata.len() == 0
        || input.stream_position().map_err(|_| refused())? != 0
    {
        return Err(refused());
    }
    // No --input -: Docker interprets it as a literal filename. The already-held
    // independent input is consumed by stdin without reopening a host pathname.
    run(&["image".into(), "load".into()], input)
}

fn parse_api_version(bytes: &[u8]) -> Result<String, EvalExecutionError> {
    let refused =
        || EvalExecutionError::UnsupportedEnforcement("Docker image archive API observation");
    let value: String = serde_json::from_slice(bytes).map_err(|_| refused())?;
    let Some((major, minor)) = value.split_once('.') else {
        return Err(refused());
    };
    if major.is_empty()
        || minor.is_empty()
        || !major
            .bytes()
            .chain(minor.bytes())
            .all(|byte| byte.is_ascii_digit())
    {
        return Err(refused());
    }
    Ok(value)
}

impl DockerCliRuntime {
    pub(super) fn save_image_archive_data(
        &self,
        image_id: &str,
        output: &mut dyn Write,
        deadline: Duration,
    ) -> Result<ArtifactCaptureFileIdentity, EvalExecutionError> {
        save_with(image_id, output, |arguments, mut output| {
            let labels = bounded_docker_labels!("Docker image archive save");
            let result = docker_output_stream_bounded(
                self.clock.clone(),
                arguments,
                labels.base,
                EvalExecutionPhase::CollectionHook,
                deadline,
                &mut output,
                usize::MAX,
                "docker",
                self.cancellation.as_ref(),
            )
            .map(|(status, _)| status);
            labels.finish(result, Vec::new()).map(|_| ())
        })
    }

    pub(super) fn load_image_archive_data(
        &self,
        input: fs::File,
        mut output: &mut dyn Write,
        deadline: Duration,
    ) -> Result<(), EvalExecutionError> {
        load_with(input, |arguments, input| {
            let labels = bounded_docker_labels!("Docker image archive load");
            let mut command = Command::new("docker");
            command.args(arguments).stdin(Stdio::from(input));
            let result = docker_output_command_bounded(
                self.clock.clone(),
                command,
                labels.base,
                EvalExecutionPhase::CollectionHook,
                deadline,
                &mut output,
                usize::MAX,
                &mut io::sink(),
                usize::MAX,
                self.cancellation.as_ref(),
            )
            .map(|(status, _)| status);
            labels.finish(result, Vec::new())?;
            output.flush().map_err(|_| {
                EvalExecutionError::UnsupportedEnforcement(
                    "Docker image import observation sink flush",
                )
            })
        })
    }

    pub(super) fn observe_image_archive_api(
        &self,
        deadline: Duration,
    ) -> Result<String, EvalExecutionError> {
        let bytes = self.inspect_fixed_json(
            &[
                "version".into(),
                "--format".into(),
                "{{json .Server.APIVersion}}".into(),
            ],
            deadline,
            crate::docker::MAX_DOCKER_COMMAND_OUTPUT_BYTES,
            bounded_docker_labels!("Docker image archive API observation"),
        )?;
        parse_api_version(&bytes)
    }
}

#[cfg(test)]
mod tests;
