// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Read-only actual project/container image observations in the original venue.

use crate::execution::contracts::compose_images::inventory::ComposeImageInstanceObservation;
use serde::Deserialize;

use super::*;

const INSPECT: &str = r#"{"container_id":{{json .Id}},"image_id":{{json .Image}},"project":{{json (index .Config.Labels "com.docker.compose.project")}},"service":{{json (index .Config.Labels "com.docker.compose.service")}},"state":{{json .State.Status}}}"#;

fn invalid() -> EvalExecutionError {
    EvalExecutionError::UnsupportedEnforcement(
        "original Compose image instance observation differs",
    )
}

fn list_arguments(project: &str) -> Result<Vec<String>, EvalExecutionError> {
    if project.is_empty() || project.contains('\0') {
        return Err(invalid());
    }
    Ok(vec![
        "container".into(),
        "ls".into(),
        "--all".into(),
        "--quiet".into(),
        "--no-trunc".into(),
        "--filter".into(),
        format!("label=com.docker.compose.project={project}"),
    ])
}

struct CheckedRead<R, F> {
    input: R,
    checkpoint: F,
}

impl<R: Read, F: FnMut() -> Result<(), EvalExecutionError>> Read for CheckedRead<R, F> {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        (self.checkpoint)()
            .map_err(|_| io::Error::other("original image observation interrupted"))?;
        self.input.read(bytes)
    }
}

fn read_byte(input: &mut impl Read, output: &mut [u8; 1]) -> Result<usize, EvalExecutionError> {
    loop {
        match input.read(output) {
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            result => return result.map_err(|_| invalid()),
        }
    }
}

fn next_id(input: &mut impl Read) -> Result<Option<String>, EvalExecutionError> {
    let mut first = [0_u8];
    if read_byte(input, &mut first)? == 0 {
        return Ok(None);
    }
    let mut id = [0_u8; 64];
    id[0] = first[0];
    input.read_exact(&mut id[1..]).map_err(|_| invalid())?;
    let mut separator = [0_u8];
    let count = read_byte(input, &mut separator)?;
    if count != 0 && separator[0] != b'\n' {
        return Err(invalid());
    }
    let id = std::str::from_utf8(&id).map_err(|_| invalid())?;
    if !crate::model::wire::image::is_sha256_hex(id) {
        return Err(invalid());
    }
    Ok(Some(id.to_owned()))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawObservation {
    container_id: String,
    image_id: String,
    project: String,
    service: String,
    state: String,
}

fn parse_observation(
    input: impl Read,
    project: &str,
    container_id: &str,
) -> Result<ComposeImageInstanceObservation, EvalExecutionError> {
    let raw: RawObservation = serde_json::from_reader(input).map_err(|_| invalid())?;
    if raw.project != project
        || raw.container_id != container_id
        || !crate::model::wire::image::is_sha256_hex(&raw.container_id)
        || !crate::model::wire::image::is_sha256_digest(&raw.image_id)
        || raw.state.is_empty()
    {
        return Err(invalid());
    }
    Ok(ComposeImageInstanceObservation {
        service: raw.service,
        container_id: raw.container_id,
        image_id: raw.image_id,
        state: raw.state,
    })
}

impl DockerCliRuntime {
    pub(super) fn observe_original_compose_instances(
        &self,
        project: &str,
        deadline: Duration,
    ) -> Result<Vec<ComposeImageInstanceObservation>, EvalExecutionError> {
        let arguments = list_arguments(project)?;
        let deadline_ns = provider_deadline_ns(&self.clock, deadline);
        let remaining = || {
            if self
                .cancellation
                .as_ref()
                .is_some_and(RunCancellation::is_cancelled)
            {
                return Err(EvalExecutionError::Cancelled);
            }
            remaining_provider_deadline(
                &self.clock,
                deadline_ns,
                "original Compose image instances",
            )
        };
        let mut ids = tempfile::tempfile().map_err(|_| invalid())?;
        let labels = bounded_docker_labels!("original Compose image instance list");
        let result = docker_output_stream_bounded(
            self.clock.clone(),
            &arguments,
            labels.base,
            EvalExecutionPhase::CollectionHook,
            remaining()?,
            &mut ids,
            usize::MAX,
            "docker",
            self.cancellation.as_ref(),
        )
        .map(|(status, _)| status);
        labels.finish(result, Vec::new())?;
        ids.flush().map_err(|_| invalid())?;
        ids.rewind().map_err(|_| invalid())?;
        let mut ids = io::BufReader::new(CheckedRead {
            input: ids,
            checkpoint: || remaining().map(|_| ()),
        });
        let mut observed = Vec::new();
        let mut seen = BTreeSet::new();
        loop {
            let next = next_id(&mut ids);
            remaining()?;
            let Some(id) = next? else {
                break;
            };
            if !seen.insert(id.clone()) {
                return Err(invalid());
            }
            let mut output = tempfile::tempfile().map_err(|_| invalid())?;
            let labels = bounded_docker_labels!("original Compose image instance inspect");
            let result = docker_output_stream_bounded(
                self.clock.clone(),
                &[
                    "container".into(),
                    "inspect".into(),
                    "--format".into(),
                    INSPECT.into(),
                    "--".into(),
                    id.clone(),
                ],
                labels.base,
                EvalExecutionPhase::CollectionHook,
                remaining()?,
                &mut output,
                usize::MAX,
                "docker",
                self.cancellation.as_ref(),
            )
            .map(|(status, _)| status);
            labels.finish(result, Vec::new())?;
            output.flush().map_err(|_| invalid())?;
            output.rewind().map_err(|_| invalid())?;
            remaining()?;
            let observation = parse_observation(
                io::BufReader::new(CheckedRead {
                    input: output,
                    checkpoint: || remaining().map(|_| ()),
                }),
                project,
                &id,
            );
            remaining()?;
            observed.push(observation?);
        }
        remaining()?;
        observed.sort_by(|a, b| (&a.service, &a.container_id).cmp(&(&b.service, &b.container_id)));
        Ok(observed)
    }
}

#[cfg(test)]
mod tests;
