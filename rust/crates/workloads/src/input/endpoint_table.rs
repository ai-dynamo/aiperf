// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Worker-local endpoint tables retained from validated input.

use crate::scheduling::endpoint_plan::DEFAULT_ENDPOINT_PROFILE_ID;
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::endpoint_models::EndpointKey;
use anyhow::{Context, Result, anyhow};
use std::{rc::Rc, sync::Arc};
use {
    crate::multiturn::PreparedEndpointTableResolver, crate::multiturn::PreparedTurnEndpointResolver,
};
use {
    aiperf_core::endpoints::EndpointRegistry, aiperf_core::endpoints::PreparedEndpointTable,
    aiperf_core::endpoints::PreparedEndpointTableFactory,
    aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2,
};

/// Worker-local prepared endpoint table factory. The thread-per-core sharded
/// runtime retains the concrete `Arc` in its shared
/// bundle and builds one coordinator resolver per worker thread (the resolver is
/// `Rc`/`!Send`, so it cannot be shared — only rebuilt per thread from this
/// `Send + Sync` factory).
#[derive(Clone)]
pub struct NativePreparedEndpointTableFactory {
    pub registry: EndpointRegistry,
    pub profiles: Arc<Vec<ValidatedEndpointProfileV2>>,
}

impl NativePreparedEndpointTableFactory {
    /// Retain the caller's exact endpoint registry and validated profile population.
    pub fn new(registry: EndpointRegistry, profiles: Arc<Vec<ValidatedEndpointProfileV2>>) -> Self {
        Self { registry, profiles }
    }

    /// Prepare the original profiles in their retained dense-key order.
    pub fn prepare_table(&self) -> Result<PreparedEndpointTable> {
        let mut table = PreparedEndpointTable::new();
        for profile in self.profiles.iter() {
            let endpoint = self
                .registry
                .prepare(&profile.endpoint_id, profile.config.clone())
                .with_context(|| format!("preparing endpoint profile {:?}", profile.profile_id))?;
            table.push(endpoint)?;
        }
        Ok(table)
    }

    /// Resolve an original profile identity to its exact prepared table key.
    pub fn reference(&self, profile_id: &str) -> Result<PreparedEndpointReference> {
        let index = self
            .profiles
            .iter()
            .position(|profile| profile.profile_id == profile_id)
            .ok_or_else(|| anyhow!("endpoint profile {profile_id:?} was not prepared"))?;
        let index = u32::try_from(index).context("prepared endpoint profile index exceeds u32")?;
        Ok(PreparedEndpointReference {
            key: EndpointKey::from_index(index),
            endpoint_id: self.profiles[index as usize].endpoint_id.clone(),
        })
    }

    pub fn coordinator_resolver(&self) -> Result<Rc<dyn PreparedTurnEndpointResolver>> {
        self.resolver_over(self.prepare_table()?)
    }

    /// Wrap one already-prepared table in the same default-endpoint resolver
    /// [`Self::coordinator_resolver`] builds.
    ///
    /// A worker that materializes its own credits needs a resolver over the
    /// dense-key table it was handed, and a resolver is `Rc` so it cannot be
    /// built once and shared across threads.
    pub fn resolver_over(
        &self,
        table: PreparedEndpointTable,
    ) -> Result<Rc<dyn PreparedTurnEndpointResolver>> {
        let default = self.reference(DEFAULT_ENDPOINT_PROFILE_ID)?;
        Ok(Rc::new(PreparedEndpointTableResolver::single(
            std::rc::Rc::new(table),
            default,
        )?))
    }
}

impl PreparedEndpointTableFactory for NativePreparedEndpointTableFactory {
    fn prepare_worker(&self) -> Result<PreparedEndpointTable> {
        self.prepare_table()
    }
}
