// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Centralized (credit-routing) execution at every worker count.
//!
//! The Rust analogue of Python's `StickyCreditRouter`. Unlike
//! [`DispatchMode::Independent`] — which spawns `W`
//! independent per-thread scheduling loops, each running its own
//! `super::execute::execute_scheduled_shard` over a
//! `1/W` partition — this mode runs ONE scheduling loop. That loop stamps global
//! order and ROUTES a credit to a specific worker, then returns to scheduling;
//! the worker owns the whole request and returns the credit out of band on a
//! single shared stream the same loop drains.
//!
//! One issuer is what buys exact arrival-pattern statistics for jittered rate
//! phases: it is a renewal process, matching Python's, where `Independent`'s
//! `W` loops replay correlated copies of one sliced stream.
//!
//! # Exact admission without a cross-thread gate
//!
//! A single issuer is driven with the FULL (un-thread-sliced)
//! worker-group-level concurrency cap and rate through the ordinary local
//! [`native_scheduled_resources`](super::execute::native_scheduled_resources)
//! `SlotPool` and the local per-phase rate grid. One loop holding the full cap
//! IS the global cap, so aggregate concurrency and rate are exact without any
//! cross-thread admission gate.
//!
//! # Deterministic placement
//!
//! This is a router, not a queue workers pull from: the least-loaded sticky
//! router chooses one specific worker (an existing sticky binding, else the
//! shallowest worker) and the credit goes there. Every credit is routed once
//! and returned once.
//!
//! Real-clock backends with multiple actual execution workers pair each worker
//! with a sibling record processor. The coordinator freezes issue identity and
//! forwards terminal dispositions; processors join reports, capture artifacts
//! and fold metrics locally. Retained outcomes sort by global dispatch ordinal,
//! while exact outcomes merge into their assigned absolute slots. Residual
//! records that never reached an execution worker remain coordinator-owned.
//!
//! Virtual clocks, co-located backends and a single actual execution worker keep
//! coordinator capture. All paths preserve the single issuer's global identity
//! order independently of transport completion order.
//!
//! # Thin credits
//!
//! A routed credit carries only identity -- conversation, session, turn index --
//! and the WORKER builds the request body, exactly as Python's `Credit` does.
//! The issuer's `sampler.next()` still stamps global order. This applies to
//! single-turn sessions: a continuation's body can splice the live model reply,
//! which a worker replaying `build_turn_at` over the dataset cannot reproduce,
//! so multi-turn sessions keep issuer-side materialization and stay
//! byte-identical.
//!
//! # Performance boundary
//!
//! Processor ownership removes record joins, metric folds and artifact writes
//! from the multi-worker coordinator, not issuance or routing. Independent mode
//! still partitions scheduling work across its worker loops. Performance claims
//! require measurements of the complete selected topology.
//!
//! [`DispatchMode::Independent`]: aiperf_core::config::model::DispatchMode::Independent

use std::rc::Rc;
use std::sync::Arc;

use anyhow::{Result, ensure};

use aiperf_core::clock::Clock;
use aiperf_core::protocol::protocol_dto::PhaseSpec;
use aiperf_workloads::scheduled_phase::runtime::PhaseSidecarSets;
use {
    crate::request::turn_execution::CreditMaterializerFactory,
    crate::request::turn_execution::ExecutionBackendConfig,
    aiperf_core::endpoints::PreparedEndpointTableFactory,
};
use {
    aiperf_workloads::multiturn::CreditMaterializer,
    aiperf_workloads::multiturn::WorkerMaterializationRecipe,
};

use crate::capture::execute::capture_service::processors::ScheduledShardOutcome;
use {
    crate::phase::execute::sharding::ShardedShared,
    crate::phase::execute::sharding::execute_scheduled_pipeline,
};

/// Hands every worker its own materializer over the one shared recipe.
///
/// Its resolver is rebuilt locally from the same immutable endpoint binding the
/// coordinator used for resident lowering. Transport endpoint preparation remains
/// worker-local and does not participate in credit materialization.
struct NativeCreditMaterializerFactory {
    recipe: WorkerMaterializationRecipe,
    binding: aiperf_workloads::input::dataset_input::ResidentDatasetEndpointBinding,
}

/// Retains the production resident endpoint binding for native worker integration proof.
#[cfg(feature = "test-util")]
#[doc(hidden)]
pub struct NativeMaterializerBindingProbe {
    binding: aiperf_workloads::input::dataset_input::ResidentDatasetEndpointBinding,
}

#[cfg(feature = "test-util")]
impl NativeMaterializerBindingProbe {
    /// Bind the exact immutable endpoint table and default reference used for lowering.
    pub fn new(
        table: std::sync::Arc<aiperf_core::endpoints::PreparedEndpointTable>,
        default: aiperf_core::model::exchange::credit::PreparedEndpointReference,
    ) -> Self {
        Self {
            binding: aiperf_workloads::input::dataset_input::ResidentDatasetEndpointBinding::new(
                table, default,
            ),
        }
    }

    /// Resolve the same resident binding used by worker-side materialization.
    pub fn resolver(
        &self,
    ) -> Result<Rc<dyn aiperf_workloads::multiturn::PreparedTurnEndpointResolver>> {
        self.binding.resolver()
    }

    /// Construct the actual native worker materializer owner over the supplied recipe.
    pub fn factory(
        self,
        recipe: WorkerMaterializationRecipe,
    ) -> std::sync::Arc<dyn CreditMaterializerFactory> {
        std::sync::Arc::new(NativeCreditMaterializerFactory {
            recipe,
            binding: self.binding,
        })
    }
}

#[allow(clippy::too_many_arguments)]
pub fn native_credit_materializer_factory(
    dataset: aiperf_workloads::dataset::ResidentDatasetView,
    primary_model: String,
    request_materializer: std::sync::Arc<dyn aiperf_workloads::dataset::RequestMaterializer>,
    tokenizer: std::sync::Arc<dyn aiperf_core::model::exchange::TextTokenizer>,
    default_output_tokens: usize,
    cache_bust_media_uuids: bool,
    resident_binding: Option<
        aiperf_workloads::input::dataset_input::ResidentDatasetEndpointBinding,
    >,
    table_factory: &aiperf_workloads::input::endpoint_table::NativePreparedEndpointTableFactory,
) -> Result<std::sync::Arc<dyn CreditMaterializerFactory>> {
    let binding = match resident_binding {
        Some(binding) => binding,
        None => aiperf_workloads::input::dataset_input::ResidentDatasetEndpointBinding::new(
            std::sync::Arc::new(table_factory.prepare_table()?),
            table_factory.reference(
                aiperf_workloads::scheduling::endpoint_plan::DEFAULT_ENDPOINT_PROFILE_ID,
            )?,
        ),
    };
    let recipe = WorkerMaterializationRecipe::from_resident_view(
        dataset,
        primary_model,
        request_materializer,
        tokenizer,
        default_output_tokens,
    )
    .with_cache_bust_media_uuids(cache_bust_media_uuids);
    Ok(std::sync::Arc::new(NativeCreditMaterializerFactory {
        recipe,
        binding,
    }))
}

fn centralized_materializer_resolver(
    binding: &aiperf_workloads::input::dataset_input::ResidentDatasetEndpointBinding,
) -> Result<Rc<dyn aiperf_workloads::multiturn::PreparedTurnEndpointResolver>> {
    binding.resolver()
}

impl CreditMaterializerFactory for NativeCreditMaterializerFactory {
    fn build_worker(&self) -> Result<Box<dyn CreditMaterializer>> {
        Ok(Box::new(
            self.recipe
                .build(centralized_materializer_resolver(&self.binding)?),
        ))
    }
}

/// Where a routed credit's request body is built.
///
/// After Python's `Credit`, which carries ids and lets the worker build the
/// request: when the run has more than one worker and a resident endpoint
/// binding a worker can rebuild bodies over, single-turn credits route
/// identity-only and each worker materializes them. A run without one — static
/// accuracy grades a resident evaluator view, agent sessions author their own
/// turns — has the issuer materialize every body and ship it in the credit,
/// exactly as multi-turn continuations always do. A byte-native gRPC endpoint
/// additionally needs a
/// worker-side materializer for its endpoint-owned operation at any width,
/// over the run's binding when it has one and over the default prepared
/// endpoint otherwise.
pub struct CreditBodyPlan {
    worker_materializer: Option<Arc<dyn CreditMaterializerFactory>>,
    defers_single_turn: bool,
}

impl CreditBodyPlan {
    /// Every body built on the issuer; no worker materializer.
    const fn issuer() -> Self {
        Self {
            worker_materializer: None,
            defers_single_turn: false,
        }
    }

    /// The plan `shared` supports at its execution width.
    fn select(shared: &ShardedShared) -> Result<Self> {
        let defers_single_turn = shared.workers > 1 && shared.resident_endpoint_binding.is_some();
        let needs_worker_materializer = defers_single_turn
            || shared
                .transport_factory
                .requires_grpc_operation_materializer();
        if !needs_worker_materializer {
            return Ok(Self::issuer());
        }
        Ok(Self {
            worker_materializer: Some(native_credit_materializer_factory(
                shared.dataset.clone(),
                shared.primary_model.clone(),
                shared.request_materializer.clone(),
                shared.tokenizer.clone(),
                shared.default_output_tokens,
                shared.cache_bust_media_uuids,
                shared.resident_endpoint_binding.clone(),
                shared.table_factory.as_ref(),
            )?),
            defers_single_turn,
        })
    }

    /// Whether single-turn credits route identity-only for the worker to
    /// materialize.
    const fn defers_single_turn(&self) -> bool {
        self.defers_single_turn
    }
}

/// How a scheduled pipeline's issuer places admitted turns, chosen by the
/// pipeline's owner rather than re-derived from the dispatch mode below it.
pub enum ShardDispatch {
    /// One awaited future per request (`independent` shards).
    Awaited,
    /// The centralized single issuer: every turn routes as a credit, with
    /// bodies built where `CreditBodyPlan` says.
    Credits(CreditBodyPlan),
}

impl ShardDispatch {
    /// Whether turns route as credits.
    pub const fn routes_credits(&self) -> bool {
        matches!(self, Self::Credits(_))
    }

    /// Whether single-turn credits route identity-only.
    pub const fn defers_single_turn(&self) -> bool {
        match self {
            Self::Awaited => false,
            Self::Credits(bodies) => bodies.defers_single_turn(),
        }
    }
}

/// Run the whole worker group's schedule from ONE issuer, routing each issued
/// turn to a worker thread as a credit returned out of band.
///
/// The execution entrypoint selects this issuer by `dispatch_mode`; unlike
/// the sharded runner, it receives phase sidecar sets for centralized boundaries.
/// `credit_source` is `Some` only when this process is a worker group of a real
/// distributed run under **controller-owned** routing. It is a separate
/// parameter rather than a field on [`ShardedShared`] because it is `!Send`:
/// `ShardedShared` crosses the worker-thread spawn boundary on the sharded
/// paths and must stay `Send + Sync`, while this handle is bound to the
/// execution reactor for the whole run. `None` is the single-process local
/// `centralized` run, where this issuer is the only source of credits.
pub struct PreparedCentralized {
    backend: Rc<dyn aiperf_core::request_execution::dispatch::RequestExecutor>,
    bodies: CreditBodyPlan,
}

impl PreparedCentralized {
    /// Roll back admitted execution workers before any capture processor starts.
    pub async fn shutdown(self) -> Result<()> {
        let sealed = self.backend.seal_reports().await;
        let shutdown = self.backend.shutdown().await;
        crate::kernel::shutdown::finish_with_shutdown(
            sealed,
            shutdown,
            "centralized admission backend",
        )
    }

    /// Actual capture owners, not the requested transport width. Virtual and
    /// co-located backends retain their single coordinator capture.
    pub fn output_width(&self, clock: &dyn Clock) -> usize {
        if clock.is_virtual() {
            1
        } else {
            self.backend.execution_workers().len().max(1)
        }
    }
}

/// Admit the real backend before sizing live partitions and output census.
pub fn prepare_centralized(
    shared: &ShardedShared,
    coordinator_clock: Rc<dyn Clock>,
) -> Result<PreparedCentralized> {
    let workers = shared.workers as usize;
    ensure!(
        workers >= 1,
        "centralized execution requires at least one worker"
    );

    let bodies = CreditBodyPlan::select(shared)?;

    // The single issuer loop runs on the caller's reactor, so it uses the
    // injected `coordinator_clock` directly — the reactor-local clock the caller
    // already built and drives. Honoring the injected clock (rather than
    // reconstructing a `RealClock` from the anchor) keeps the issuer on whichever
    // timeline the run selected: a `SimClock` for a virtual-clock `workers == 1`
    // run drives the same object the pump advances, instead of a live `RealClock`
    // that would silently ignore virtual time. The backend still hands each
    // worker thread its own reactor-local `RealClock` from
    // `shared.real_clock_anchor` (a `!Send` clock cannot cross the thread
    // boundary); only this issuer loop follows the injected clock.
    let clock = coordinator_clock.clone();

    // One record identity per worker thread, at the same `(worker_group × thread)` grid
    // coordinates the shard path labels with, so an id is unique across the whole
    // run and both paths spell it the same way. Here the id names the worker the
    // issuer PLACED the request on; it carries none of the shard path's
    // dataset-ownership meaning, because this pipeline owns the whole worker
    // group's partition (see the module docs).
    let worker_labels: Arc<[Arc<str>]> = (0..workers)
        .map(|thread_id| {
            crate::kernel::worker_group_origin::two_level_partition(
                shared.worker_group_id,
                shared.worker_groups,
                thread_id,
                workers as u32,
            )
            .map(aiperf_results::records::worker_label)
        })
        .collect::<Result<Vec<Arc<str>>>>()?
        .into();

    // `workers > 1` builds the cross-thread `ThreadPerCoreExecutor` that routes
    // credits; `workers == 1` builds a co-located sink, whose credits the
    // dispatcher hosts on this reactor through the same credit protocol.
    let prepared_endpoints: Arc<dyn PreparedEndpointTableFactory> = shared.table_factory.clone();
    let execution_backend = shared.transport_factory.build(ExecutionBackendConfig {
        workers,
        coordinator_clock: clock.clone(),
        real_clock_anchor: shared.real_clock_anchor,
        base_urls: shared.endpoint_urls.clone(),
        model: shared.primary_model.clone(),
        transport: shared.transport_config.clone(),
        prepared_endpoints: Some(prepared_endpoints),
        credit_materializer: bodies.worker_materializer.clone(),
        virtual_worker_width: None,
        worker_labels: Some(worker_labels.clone()),
        // See the matching comment in `sharding.rs`: under
        // `use_server_token_count` the client-tokenized counts are computed
        // and then discarded by `into_record`, so withholding the accounting
        // here lets the sink's `Option` guard skip that work.
        token_accounting: (!shared.metrics_config.use_server_token_count)
            .then(|| shared.token_accounting.clone()),
        content_server_base: shared.content_server_base.clone(),
    })?;

    Ok(PreparedCentralized {
        backend: execution_backend,
        bodies,
    })
}

/// Run the single issuer over an already admitted backend.
pub async fn run_centralized(
    shared: Arc<ShardedShared>,
    prepared: PreparedCentralized,
    phase_sidecars: PhaseSidecarSets,
    clock: Rc<dyn Clock>,
    credit_source: Option<Rc<dyn aiperf_workloads::scheduling::credit_work::CreditWorkSource>>,
) -> Result<ScheduledShardOutcome> {
    let workers = shared.workers as usize;
    let partition = crate::kernel::worker_group_origin::two_level_partition(
        shared.worker_group_id,
        shared.worker_groups,
        0,
        1,
    )?;
    let sliced_phases: Vec<PhaseSpec> = shared
        .phases
        .iter()
        .map(|phase| {
            crate::phase::sharded_scheduled::slice_phase_for_thread(
                phase,
                0,
                1,
                shared.dispatch_mode,
            )
        })
        .collect();
    let worker_label = if workers == 1 {
        Some(aiperf_results::records::worker_label(partition))
    } else {
        None
    };
    execute_scheduled_pipeline(
        &shared,
        0,
        partition,
        sliced_phases,
        clock,
        prepared.backend,
        worker_label,
        &ShardDispatch::Credits(prepared.bodies),
        credit_source,
        // Each phase attaches its own sidecars, so the phase runtime drives
        // every per-phase hook at every phase transition.
        phase_sidecars,
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn centralized_materializer_resolver_reuses_resident_binding() {
        let registry = aiperf_core::endpoints::EndpointRegistry::builtin().unwrap();
        let endpoint_id = aiperf_core::registry::registry_id::RegistryId::new("chat").unwrap();
        let endpoint = registry
            .prepare(
                &endpoint_id,
                aiperf_core::endpoints::RawEndpointConfig {
                    streaming: true,
                    ..aiperf_core::endpoints::RawEndpointConfig::default()
                },
            )
            .unwrap();
        let mut table = aiperf_core::endpoints::PreparedEndpointTable::new();
        let key = table.push(endpoint).unwrap();
        let expected = aiperf_core::model::exchange::credit::PreparedEndpointReference {
            key,
            endpoint_id: endpoint_id.clone(),
        };
        let binding = aiperf_workloads::input::dataset_input::ResidentDatasetEndpointBinding::new(
            Arc::new(table),
            expected.clone(),
        );

        let resolver = centralized_materializer_resolver(&binding).unwrap();
        let resolved = aiperf_workloads::multiturn::PreparedTurnEndpointResolver::resolve(
            resolver.as_ref(),
            None,
        )
        .unwrap();
        assert_eq!(resolved.reference.key.index(), expected.key.index());
        assert_eq!(
            resolved.reference.endpoint_id.as_str(),
            expected.endpoint_id.as_str()
        );
    }
}
