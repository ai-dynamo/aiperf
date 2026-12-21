// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Original suite service fixture with caller-owned clock and unchanged provider dispatch.

use super::{
    DriverSelection, EvalRunHooks, EvalRunServices, HostCapacity, ProviderSelection,
    ScriptedSessions,
};
use aiperf_core::clock::Clock;
use aiperf_eval::runs::trial::fake::FakeContainerState;
use aiperf_workloads::agent::admission::{AdmissionPolicy, AdmissionProbe};
use std::{collections::BTreeMap, rc::Rc, sync::Arc};

pub(crate) fn services_with_clock(
    state: &Arc<FakeContainerState>,
    sessions: &Arc<ScriptedSessions>,
    hooks: EvalRunHooks,
    policy: AdmissionPolicy,
    clock: Rc<dyn Clock>,
) -> EvalRunServices {
    let probe_state = state.clone();
    let probe: AdmissionProbe = Box::new(move || {
        let state = probe_state.clone();
        Box::pin(async move { state.is_healthy() })
    });
    EvalRunServices {
        capture_playback: false,
        node_records: None,
        provider: ProviderSelection::Fake(state.clone()),
        driver: DriverSelection::Injected(sessions.clone()),
        probes: vec![probe],
        breaker: policy,
        host: HostCapacity {
            cpu_millis: 64_000,
            memory_bytes: 1 << 40,
            max_trial_slots: None,
        },
        sweeper: None,
        clock,
        admission: None,
        budget_pauses: None,
        endpoint_secrets: None,
        hooks,
        progress: None,
        live: None,
    }
}

pub(crate) fn policy() -> AdmissionPolicy {
    AdmissionPolicy {
        failure_threshold: 1000,
        window_ns: 60_000_000_000,
        probe_interval_ns: 20_000_000,
    }
}

pub(crate) fn sessions(commands: &[(&str, &str)]) -> Arc<ScriptedSessions> {
    Arc::new(ScriptedSessions {
        commands: commands
            .iter()
            .map(|(task, command)| ((*task).to_owned(), vec![(*command).to_owned()]))
            .collect(),
        stops: BTreeMap::new(),
    })
}

pub(crate) async fn local<T>(future: impl std::future::Future<Output = T>) -> T {
    tokio::task::LocalSet::new().run_until(future).await
}
