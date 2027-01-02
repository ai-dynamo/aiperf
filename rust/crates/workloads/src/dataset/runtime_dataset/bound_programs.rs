// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compile each selected dialect's history without cloning conversation rows.

use std::collections::BTreeSet;

use super::request_programs::CompileContext;
use super::{Dataset, TurnEndpointLookup};
use crate::dataset::dataset_timing::DatasetLoadTimingRecorder;
use crate::dataset::error::{DatasetError, Result};

impl Dataset {
    pub(super) fn compile_bound_programs(
        &mut self,
        endpoints: &(impl TurnEndpointLookup + ?Sized),
        model: &str,
        context: &mut CompileContext,
        timing: Option<&DatasetLoadTimingRecorder>,
    ) -> Result<()> {
        let endpoint = endpoints.endpoint_for(None).ok_or_else(|| {
            DatasetError::Validation("default endpoint is unavailable for program lowering".into())
        })?;
        {
            let _span = timing.map(|timing| timing.span("compile_message_programs"));
            self.compile_message_programs(endpoint, model, None, context, timing)?;
        }
        if endpoint.precomputable_body() {
            {
                let _span = timing.map(|timing| timing.span("compile_delta_programs"));
                self.compile_delta_programs(endpoint, model, None, context, timing)?;
            }
            {
                let _span = timing.map(|timing| timing.span("compile_snapshot_programs"));
                self.compile_snapshot_programs(endpoint, model, context, None, timing)?;
            }
        }
        let names = self
            .conversations
            .iter()
            .flat_map(|conversation| &conversation.turns)
            .filter_map(|turn| turn.endpoint.clone())
            .collect::<BTreeSet<_>>();
        {
            let _span = timing.map(|timing| timing.span("compile_named_endpoint_programs"));
            for name in names {
                let Some(endpoint) = endpoints
                    .endpoint_for(Some(&name))
                    .filter(|endpoint| endpoint.precomputable_body())
                else {
                    continue;
                };
                self.compile_message_programs(endpoint, model, Some(&name), context, timing)?;
                self.compile_delta_programs(endpoint, model, Some(&name), context, timing)?;
                self.compile_snapshot_programs(endpoint, model, context, Some(&name), timing)?;
            }
        }
        {
            let _span = timing.map(|timing| timing.span("validate_bound_programs"));
            for (position, conversation) in self.conversations.iter().enumerate() {
                for (index, turn) in conversation.turns.iter().enumerate() {
                    if turn.message_program.is_some() && context.profile[position][index].is_none()
                    {
                        return Err(DatasetError::Validation(
                            "source message program has no supported endpoint binding".into(),
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "bound_programs_tests.rs"]
mod tests;
