// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Synthetic bound Harbor task fixture for the Docker provider's unit and
//! integration proofs. The fixture does not construct a live agent or
//! authorize product execution.

use crate::model::wire::plan::BenchmarkExecutionPlan;
use crate::source::import::ImportedTask;

#[derive(Clone)]
pub(crate) struct EgressTaskFixture {
    imported: ImportedTask,
}

impl EgressTaskFixture {
    pub(crate) fn new(imported: ImportedTask) -> Self {
        Self { imported }
    }

    pub(crate) fn execution_plan(&self) -> &BenchmarkExecutionPlan {
        self.imported.package.execution_plan()
    }
}
