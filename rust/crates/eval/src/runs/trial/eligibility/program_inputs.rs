// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One shared canonical input companion for the complete selected program cohort.
//! Independent key verification precedes decoding; no decoded row becomes live authority.

#[cfg(test)]
mod tests;

use std::fs::File;
use std::io::{self, BufReader, Read, Write};

use super::program_evidence::{
    ProgramEvidenceFiles, ProgramEvidenceReference, publish_physical_stream,
};
use super::{EligibilityInput, EligibilityKey};
use crate::execution::task::timing::program::{
    ReferenceProgramBindingHasher, ReferenceProgramStepBinding, execution_plan_sha256,
};
use crate::model::wire::budget::ReferenceTaskTiming;
use aiperf_core::fsio::artifact_file::read_held_at;

struct CanonicalInputWriter<W> {
    output: W,
    binding: ReferenceProgramBindingHasher,
}

impl<W: Write> Write for CanonicalInputWriter<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let count = self.output.write(bytes)?;
        self.binding.write_all(&bytes[..count])?;
        Ok(count)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.output.flush()
    }
}

/// Describes the shared input file from the independently held key, not a path
/// or a file lease. Actual custody must be retained or explicitly reacquired.
pub(super) fn expected_reference(key: &EligibilityKey) -> Option<ProgramEvidenceReference> {
    key.program_timing
        .as_ref()
        .map(|binding| ProgramEvidenceReference {
            sha256: binding.encoded_sha256.clone(),
            length: binding.encoded_length,
        })
}

/// Writes each actual original row exactly once. Per-task bundles reference this
/// same companion, including partial sweeps; they never repeat the whole cohort.
pub(super) fn publish(
    directory: &File,
    inputs: &[EligibilityInput<'_>],
    key: &EligibilityKey,
    files: &mut ProgramEvidenceFiles,
) -> anyhow::Result<Option<ProgramEvidenceReference>> {
    let Some(expected) = key.program_timing.as_ref() else {
        return Ok(None);
    };
    // The published physical companion is `inputs-{sha256}.jsonl`, named by the
    // bytes it holds; rows stream into a private process-unique stage first.
    let name = publish_physical_stream(directory, "inputs", |staged| {
        write_rows(staged, inputs, expected)
    })?;
    let reference = files.retain(directory, &name)?;
    verify(files, &reference, key)?;
    Ok(Some(reference))
}

/// Streams every actual original row to the staged file and checks the canonical
/// binding against the independently held key before any publication.
fn write_rows(
    original: &File,
    inputs: &[EligibilityInput<'_>],
    expected: &crate::model::wire::budget::ReferenceProgramTimingBinding,
) -> anyhow::Result<()> {
    let mut output = CanonicalInputWriter {
        output: io::BufWriter::new(original),
        binding: ReferenceProgramBindingHasher::default(),
    };
    let mut programs = 0;
    for (selection_index, input) in inputs.iter().enumerate() {
        let Some(prepared) = input.task.prepared_program() else {
            continue;
        };
        let imported = input
            .task
            .imported()
            .ok_or_else(|| anyhow::anyhow!("original program input source unavailable"))?;
        let plan = imported.package.live_execution_plan()?;
        let plan_sha256 = execution_plan_sha256(&plan);
        let strategy = plan
            .multi_step_reward_strategy()
            .ok_or_else(|| anyhow::anyhow!("original program input strategy unavailable"))?;
        anyhow::ensure!(
            plan.steps().len() == prepared.bindings().len()
                && input.plans.len() == prepared.bindings().len(),
            "original program input coverage differs"
        );
        programs += 1;
        for (ordinal, ((task, step), selected)) in prepared
            .bindings()
            .iter()
            .zip(plan.steps())
            .zip(&input.plans)
            .enumerate()
        {
            let timing = ReferenceTaskTiming {
                name: task.manifest.name.clone(),
                ordinal: task.manifest.ordinal,
                agent_allowance: selected.agent_budget.map(Into::into),
                verifier_allowance: crate::execution::task::timing::verifier_allowance(
                    task.verifier_timeout(),
                )
                .into(),
            };
            let row = ReferenceProgramStepBinding::from_binding(
                selection_index,
                ordinal,
                timing,
                task,
                step,
                strategy,
                &plan_sha256,
            );
            row.write_canonical(&mut output)?;
        }
    }
    let CanonicalInputWriter {
        mut output,
        binding,
    } = output;
    anyhow::ensure!(
        binding
            .finish(programs, expected.agent_multiplier_bits)
            .as_ref()
            == Some(expected),
        "original program inputs differ from the independent key"
    );
    output.flush()?;
    let original = output.into_inner().map_err(|error| error.into_error())?;
    original.sync_all()?;
    Ok(())
}

/// Verifies against the independently expected canonical input hash BEFORE any
/// JSON decoding/allocation. A self-claimed companion digest is insufficient.
pub(super) fn verify(
    files: &ProgramEvidenceFiles,
    reference: &ProgramEvidenceReference,
    key: &EligibilityKey,
) -> anyhow::Result<()> {
    let expected = key
        .program_timing
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("unexpected original program input companion"))?;
    expected.validate(key.task_timing.as_ref().map_or(0, Vec::len))?;
    anyhow::ensure!(
        reference.sha256 == expected.encoded_sha256 && reference.length == expected.encoded_length,
        "original program input reference differs from the independent key"
    );
    let file = files.file(reference)?;
    let mut reader = HeldReader::new(file, reference.length)?;
    let mut binding = ReferenceProgramBindingHasher::default();
    let mut buffer = [0; 64 * 1024];
    loop {
        let count = reader.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        binding.update_encoded(&buffer[..count])?;
    }
    anyhow::ensure!(
        binding
            .finish(expected.programs, expected.agent_multiplier_bits)
            .as_ref()
            == Some(expected),
        "original program input bytes differ from the independent key"
    );
    Ok(())
}

/// Lends one member at a time, after authenticating the entire canonical source
/// against the independent key. This is reporting/copy validation, never rebinding.
pub(super) fn read_programs(
    files: &ProgramEvidenceFiles,
    reference: &ProgramEvidenceReference,
    key: &EligibilityKey,
    mut consume: impl FnMut(usize, &[ReferenceProgramStepBinding]) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    verify(files, reference, key)?;
    let expected = key
        .program_timing
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("missing original program binding"))?;
    let timing = key
        .task_timing
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("missing original cohort timing"))?;
    let reader = HeldReader::new(files.file(reference)?, reference.length)?;
    let rows = serde_json::Deserializer::from_reader(BufReader::new(reader))
        .into_iter::<ReferenceProgramStepBinding>();
    let mut binding = ReferenceProgramBindingHasher::default();
    let mut current = Vec::<ReferenceProgramStepBinding>::new();
    let mut programs = 0;
    for row in rows {
        let row = row.map_err(|_| anyhow::anyhow!("invalid original program input row"))?;
        let member = timing
            .get(row.selection_index)
            .ok_or_else(|| anyhow::anyhow!("foreign original program selection position"))?;
        anyhow::ensure!(
            row.timing.name == member.name && row.timing.ordinal == member.ordinal,
            "original program member identity differs"
        );
        if let Some(previous) = current.last()
            && row.selection_index != previous.selection_index
        {
            anyhow::ensure!(
                row.selection_index > previous.selection_index && current.len() > 1,
                "original program input order or coverage differs"
            );
            consume(previous.selection_index, &current)?;
            programs += 1;
            current.clear();
        }
        anyhow::ensure!(
            row.step_ordinal == current.len(),
            "original program ordinal is not dense"
        );
        if current.is_empty() {
            anyhow::ensure!(
                &row.timing == member,
                "original program first timing differs"
            );
        } else {
            let first = &current[0];
            anyhow::ensure!(
                row.source_digest == first.source_digest
                    && row.normalized_package_digest == first.normalized_package_digest
                    && row.harbor_sha256 == first.harbor_sha256
                    && row.selection_sha256 == first.selection_sha256
                    && row.plan_sha256 == first.plan_sha256
                    && row.strategy == first.strategy,
                "original program source/plan/strategy lineage differs"
            );
        }
        binding.push(&row)?;
        current.push(row);
    }
    if let Some(first) = current.first() {
        anyhow::ensure!(
            current.len() > 1,
            "original program input coverage is incomplete"
        );
        consume(first.selection_index, &current)?;
        programs += 1;
    }
    anyhow::ensure!(
        binding
            .finish(programs, expected.agent_multiplier_bits)
            .as_ref()
            == Some(expected),
        "decoded original program input binding differs"
    );
    verify(files, reference, key)
}

/// Positional bounded-by-observation reads; cloned file cursors are never changed.
pub(super) struct HeldReader<'a> {
    file: &'a File,
    length: u64,
    position: u64,
}

impl<'a> HeldReader<'a> {
    pub(super) fn new(file: &'a File, length: u64) -> io::Result<Self> {
        if file.metadata()?.len() != length {
            return Err(io::ErrorKind::InvalidData.into());
        }
        Ok(Self {
            file,
            length,
            position: 0,
        })
    }
}

impl Read for HeldReader<'_> {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        if output.is_empty() {
            return Ok(0);
        }
        if self.position == self.length {
            if read_held_at(self.file, &mut [0], self.length)? != 0
                || self.file.metadata()?.len() != self.length
            {
                return Err(io::ErrorKind::InvalidData.into());
            }
            return Ok(0);
        }
        let bound = (self.length - self.position).min(output.len() as u64) as usize;
        let count = read_held_at(self.file, &mut output[..bound], self.position)?;
        if count == 0 {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        self.position += count as u64;
        Ok(count)
    }
}
