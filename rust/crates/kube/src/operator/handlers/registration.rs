// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The operator's handler registration — the port of the Python AIPerf
//! operator's decorator list.
//!
//! Every `@kopf.on.*` decorator in the Python AIPerf operator becomes one
//! call here. The Python keeps its decorators in one module and its handler
//! bodies in decorator-free modules; this file is the same split, and it is the
//! only place that knows which handler answers which cause.
//!
//! # The `when=` gate
//!
//! Every handler in the Python operator carries `when=owns_namespace`, which
//! asks the namespace claim whether this operator reconciles the object's
//! namespace. It is not decoration: a scoped operator must not touch a
//! namespace another operator holds, and the global operator must not touch one
//! a scoped operator has claimed. The gate is installed on every registration
//! here for the same reason.
//!
//! # Order
//!
//! AIPerfJob registrations follow Python's order, including phase, subPhase,
//! then controllerFailure. The engine runs one changing handler per cycle
//! (retry count first, registration order for ties); the next cycle observes
//! applied writes. Reading `args.body` therefore does not make these watches
//! independent of registration order.

use std::rc::Rc;

use crate::operator::engine::{
    handler::{Handle, handler_fn},
    namespace_claim::NamespaceClaim,
    registry::{Filters, HandlerRegistry, ResourceSelector, TimerTiming, ValueFilter},
};

use crate::operator::handlers::context::HandlerContext;

/// The annotation the controller patches to signal that results were exported.
///
/// Its update watch is what lets a completed benchmark bypass the monitor poll
/// cycle. The key is an external contract — the controller writes it.
pub const BENCHMARK_COMPLETE_ANNOTATION: &str = "aiperf.nvidia.com/benchmark-complete";

/// The label the JobSet controller stamps on every pod it creates.
pub const JOBSET_NAME_LABEL: &str = "jobset.sigs.k8s.io/jobset-name";

/// Register every handler the operator runs.
///
/// `claims` supplies the `when=owns_namespace` gate; `ctx` is captured by each
/// closure, which is how a handler reaches the apiserver client, the clock, the
/// configuration and the runs index.
pub fn register_all(
    registry: &mut HandlerRegistry,
    ctx: &HandlerContext,
    claims: &Rc<NamespaceClaim>,
) {
    let owns = claims.owns_namespace_filter();
    // Beyond gating each handler, ownership gates the engine's own finalizer
    // writes: an operator that lost the namespace must leave the finalizer for
    // the new holder rather than release it without running `on_delete`.
    registry.set_authority(owns.clone(), claims.namespace_authority_retry());
    let gated = || Filters {
        labels: Vec::new(),
        annotations: Vec::new(),
        when: Some(owns.clone()),
    };

    register_aiperf_job(registry, ctx, &gated);
    register_aiperf_sweep(registry, ctx, &gated);
    register_aiperf_eval(registry, ctx, &gated);
    register_watched_resources(registry, ctx, &gated);
    register_timers(registry, ctx, &gated);
}

/// AIPerfJob lifecycle and controller-pushed field watches.
fn register_aiperf_job(
    registry: &mut HandlerRegistry,
    ctx: &HandlerContext,
    gated: &impl Fn() -> Filters,
) {
    let jobs = ResourceSelector::aiperf_jobs;

    registry.on_create(
        jobs(),
        "on_create",
        gated(),
        bind(ctx, |ctx, args| {
            Box::pin(crate::operator::handlers::create::on_create(ctx, args))
        }),
    );

    registry.on_delete(
        jobs(),
        "on_delete",
        // Not optional: the finalizer must be installed, because `on_delete`
        // is what reaps the JobSet and cleans the index.
        false,
        gated(),
        bind(ctx, |ctx, args| {
            Box::pin(crate::operator::handlers::lifecycle::on_delete(ctx, args))
        }),
    );

    // `@kopf.on.update(field="spec.cancel")`. Fires on every change of the
    // field and no-ops unless the value is truthy and the job is not already
    // terminal — the handler owns that gate, not the registration.
    registry.on_update(
        jobs(),
        &scoped_id("on_cancel", "spec.cancel"),
        Some(vec!["spec".to_owned(), "cancel".to_owned()]),
        gated(),
        bind(ctx, |ctx, args| {
            Box::pin(crate::operator::handlers::lifecycle::on_cancel(ctx, args))
        }),
    );

    // `@kopf.on.update(field="spec.timeoutSeconds")` — only stamps
    // `status.observedGeneration`; the timeout itself is enforced by the
    // heartbeat watchdog.
    registry.on_update(
        jobs(),
        &scoped_id("on_timeout_update", "spec.timeoutSeconds"),
        Some(vec!["spec".to_owned(), "timeoutSeconds".to_owned()]),
        gated(),
        bind(ctx, |ctx, args| {
            Box::pin(crate::operator::handlers::lifecycle::acknowledge_timeout_update(ctx, args))
        }),
    );

    // `@kopf.on.update(annotations={BENCHMARK_COMPLETE: "true"})`. The
    // controller patches this after exporting results, which is what makes
    // completion event-driven rather than poll-driven.
    registry.on_update(
        jobs(),
        "on_benchmark_complete",
        None,
        Filters {
            labels: Vec::new(),
            annotations: vec![(
                BENCHMARK_COMPLETE_ANNOTATION.to_owned(),
                ValueFilter::Eq(serde_json::json!("true")),
            )],
            when: gated().when,
        },
        bind(ctx, |ctx, args| {
            Box::pin(crate::operator::handlers::lifecycle::on_benchmark_complete(
                ctx, args,
            ))
        }),
    );

    // Prefer disk hydration before an initial UPDATE's phase mirror, but the
    // scheduler may let a fresh mirror overtake a retrying recovery. The disk
    // resolver can enrich a cause-less stub later; order is not authority.
    registry.on_resume(
        jobs(),
        "resume_job_results_index",
        gated(),
        bind(ctx, |ctx, args| {
            Box::pin(crate::operator::handlers::lifecycle::recover_terminal_results(ctx, args))
        }),
    );

    // The phase-transition indexer. It also repairs a Completed/Failed patch
    // that lost a race to an accepted cancellation back to Cancelled.
    registry.on_field(
        jobs(),
        &scoped_id("on_aiperfjob_phase_transition", "status.phase"),
        field("status.phase"),
        gated(),
        bind(ctx, |ctx, args| {
            Box::pin(crate::operator::handlers::lifecycle::record_phase_transition(ctx, args))
        }),
    );

    // The controller writes these status fields itself; the operator
    // watches them rather than polling.
    registry.on_field(
        jobs(),
        &scoped_id("on_controller_subphase", "status.subPhase"),
        field("status.subPhase"),
        gated(),
        bind(ctx, |ctx, args| {
            Box::pin(
                crate::operator::handlers::monitor::handle_controller_subphase_event(ctx, args),
            )
        }),
    );
    registry.on_resume(
        jobs(),
        "resume_controller_failure",
        gated(),
        bind(ctx, |ctx, args| {
            Box::pin(crate::operator::handlers::monitor::handle_controller_failure_event(ctx, args))
        }),
    );
    registry.on_field(
        jobs(),
        &scoped_id("on_controller_failure", "status.controllerFailure"),
        field("status.controllerFailure"),
        gated(),
        bind(ctx, |ctx, args| {
            Box::pin(crate::operator::handlers::monitor::handle_controller_failure_event(ctx, args))
        }),
    );
}

/// AIPerfSweep lifecycle, TTL reaping and aggregation harvest.
fn register_aiperf_sweep(
    registry: &mut HandlerRegistry,
    ctx: &HandlerContext,
    gated: &impl Fn() -> Filters,
) {
    let sweeps = ResourceSelector::aiperf_sweeps;

    registry.on_create(
        sweeps(),
        "on_aiperfsweep_create",
        gated(),
        bind(ctx, |ctx, args| {
            Box::pin(crate::operator::handlers::sweep::on_create(ctx, args))
        }),
    );

    registry.on_update(
        sweeps(),
        &scoped_id("on_aiperfsweep_cancel", "spec.cancel"),
        Some(vec!["spec".to_owned(), "cancel".to_owned()]),
        gated(),
        bind(ctx, |ctx, args| {
            Box::pin(crate::operator::handlers::sweep::on_cancel(ctx, args))
        }),
    );

    registry.on_update(
        sweeps(),
        &scoped_id("on_aiperfsweep_ttl_update", "spec.ttlSecondsAfterFinished"),
        Some(vec![
            "spec".to_owned(),
            "ttlSecondsAfterFinished".to_owned(),
        ]),
        gated(),
        bind(ctx, |ctx, args| {
            Box::pin(crate::operator::handlers::sweep::acknowledge_ttl_update(
                ctx, args,
            ))
        }),
    );

    // Already-terminal sweeps need not carry aggregation.phase=Complete.
    // Recover before the unrelated resume hooks: one changing handler runs per
    // cycle, and a cache repair must not wait for URL healing or harvest retries.
    registry.on_resume(
        sweeps(),
        "resume_sweep_results_index",
        gated(),
        bind(ctx, |ctx, args| {
            Box::pin(crate::operator::handlers::sweep::recover_terminal_results(
                ctx, args,
            ))
        }),
    );

    // A sweep created under an older chart keeps a stale `status.apiUrl` until
    // something rewrites it. The operator's base URL changes only with an
    // operator restart, so the repair runs on the resume of a live sweep.
    registry.on_resume(
        sweeps(),
        "on_aiperfsweep_api_url_heal",
        gated(),
        bind(ctx, |ctx, args| {
            Box::pin(crate::operator::handlers::sweep::heal_api_url(ctx, args))
        }),
    );

    // Aggregation completion is reachable two ways, and both are registered:
    // a resume for an object first seen in an initial listing, and a field
    // watch for the phase transition that happens while the operator is up.
    registry.on_resume(
        sweeps(),
        "on_aiperfsweep_aggregation_complete",
        gated(),
        bind(ctx, |ctx, args| {
            Box::pin(crate::operator::handlers::sweep::on_aggregation_complete(
                ctx, args,
            ))
        }),
    );
    registry.on_field(
        sweeps(),
        &scoped_id(
            "on_aiperfsweep_aggregation_complete",
            "status.aggregation.phase",
        ),
        // `new="Complete"`. Without the filter this fires
        // on EVERY aggregation-phase transition rather than only the one that
        // means the harvest is finished.
        field_when("status.aggregation.phase", "Complete"),
        gated(),
        bind(ctx, |ctx, args| {
            Box::pin(crate::operator::handlers::sweep::on_aggregation_complete(
                ctx, args,
            ))
        }),
    );

    registry.on_delete(
        sweeps(),
        "on_aiperfsweep_delete",
        false,
        gated(),
        bind(ctx, |ctx, args| {
            Box::pin(crate::operator::handlers::sweep::on_delete(ctx, args))
        }),
    );
}

/// AIPerfEval reconciliation, cancellation, resumption and observation.
fn register_aiperf_eval(
    registry: &mut HandlerRegistry,
    ctx: &HandlerContext,
    gated: &impl Fn() -> Filters,
) {
    let evals = ResourceSelector::aiperf_evals;

    registry.on_create(
        evals(),
        "on_aiperfeval_reconcile",
        gated(),
        bind(ctx, |ctx, args| {
            Box::pin(crate::operator::handlers::eval::reconcile(ctx, args))
        }),
    );
    registry.on_resume(
        evals(),
        "on_aiperfeval_reconcile",
        gated(),
        bind(ctx, |ctx, args| {
            Box::pin(crate::operator::handlers::eval::reconcile(ctx, args))
        }),
    );

    registry.on_update(
        evals(),
        &scoped_id("on_aiperfeval_cancel", "spec.cancel"),
        Some(vec!["spec".to_owned(), "cancel".to_owned()]),
        gated(),
        bind(ctx, |ctx, args| {
            Box::pin(crate::operator::handlers::eval::on_cancel(ctx, args))
        }),
    );

    // Admission cannot cost an equality rule over unbounded task environment
    // names. Validate every spec edit through the native semantic contract.
    registry.on_update(
        evals(),
        &scoped_id("on_aiperfeval_spec_update", "spec"),
        Some(vec!["spec".to_owned()]),
        gated(),
        bind(ctx, |ctx, args| {
            Box::pin(crate::operator::handlers::eval::on_spec_update(ctx, args))
        }),
    );

    // The current CRD fixes resumeEpoch at zero; this handler also refuses
    // unsupported requests observed from older or bypassed admission.
    registry.on_update(
        evals(),
        &scoped_id("on_aiperfeval_resume", "spec.resumeEpoch"),
        Some(vec!["spec".to_owned(), "resumeEpoch".to_owned()]),
        gated(),
        bind(ctx, |ctx, args| {
            Box::pin(crate::operator::handlers::eval::on_resume(ctx, args))
        }),
    );

    registry.on_delete(
        evals(),
        "on_aiperfeval_delete",
        false,
        gated(),
        bind(ctx, |ctx, args| {
            Box::pin(crate::operator::handlers::eval::on_delete(ctx, args))
        }),
    );
}

/// The JobSet and Pod watches.
fn register_watched_resources(
    registry: &mut HandlerRegistry,
    ctx: &HandlerContext,
    gated: &impl Fn() -> Filters,
) {
    // `@kopf.on.event` on Pods, not `@kopf.on.field`. Deliberate: a field
    // watcher would write the diff-base annotation onto every Pod, and the
    // operator's RBAC grants no `pods: patch` for it. The event watch also
    // skips DELETED events, which the handler does.
    //
    // One Pod event feeds two independent concerns — the deduped restart
    // warning and the startup-issue / terminated-controller recovery path —
    // and `HandlerArgs` is consumed by value, so the two run behind a single
    // entry point rather than two registrations. The entry point owns the
    // order: the restart warning first, then the recovery path.
    registry.on_event(
        ResourceSelector::pods(),
        "on_pod_container_status_change",
        Filters {
            labels: vec![(JOBSET_NAME_LABEL.to_owned(), ValueFilter::Present)],
            annotations: Vec::new(),
            when: gated().when,
        },
        bind(ctx, |ctx, args| {
            Box::pin(crate::operator::handlers::pod_restarts::handle_pod_event(
                ctx, args,
            ))
        }),
    );

    // Edge-triggered on the transition to `type=Failed status=True`; the
    // handler reconstructs the edge from `old`/`new`.
    registry.on_field(
        ResourceSelector::jobsets(),
        &scoped_id("on_jobset_conditions", "status.conditions"),
        field("status.conditions"),
        gated(),
        bind(ctx, |ctx, args| {
            Box::pin(
                crate::operator::handlers::jobset_terminal::handle_jobset_conditions(ctx, args),
            )
        }),
    );
    registry.on_field(
        ResourceSelector::jobsets(),
        &scoped_id(
            "on_jobset_replicated_jobs_status",
            "status.replicatedJobsStatus",
        ),
        field("status.replicatedJobsStatus"),
        gated(),
        bind(ctx, |ctx, args| {
            Box::pin(crate::operator::handlers::jobset_terminal::handle_jobset_progress(ctx, args))
        }),
    );
}

/// The five bounded timers.
///
/// There is deliberately **no unconditional monitor timer**: completion is
/// event- and annotation-driven, and `heartbeat_watchdog` is the only path into
/// `monitor_progress`, gated on a stale controller heartbeat (no native
/// producer refreshes the annotation, so freshness falls back to
/// `creationTimestamp` and the gate opens at the
/// expiry), a due `spec.timeoutSeconds`, or an orphaned completion claim. A
/// per-tick poll would re-open the races the event-driven rewrite closed.
fn register_timers(
    registry: &mut HandlerRegistry,
    ctx: &HandlerContext,
    gated: &impl Fn() -> Filters,
) {
    let config = ctx.config();
    let monitor = TimerTiming {
        interval: Some(std::time::Duration::from_secs_f64(config.monitor.interval)),
        initial_delay: Some(std::time::Duration::from_secs_f64(
            config.monitor.initial_delay,
        )),
        idle: None,
    };

    registry.on_timer(
        ResourceSelector::aiperf_evals(),
        "observe_aiperfeval",
        monitor,
        gated(),
        bind(ctx, |ctx, args| {
            Box::pin(crate::operator::handlers::eval::observe(ctx, args))
        }),
    );
    registry.on_timer(
        ResourceSelector::aiperf_sweeps(),
        "cleanup_old_sweeps",
        monitor,
        gated(),
        bind(ctx, |ctx, args| {
            Box::pin(crate::operator::handlers::sweep::maybe_reap_finished(
                ctx, args,
            ))
        }),
    );
    registry.on_timer(
        ResourceSelector::aiperf_jobs(),
        "startup_issue_deadline",
        monitor,
        gated(),
        bind(ctx, |ctx, args| {
            Box::pin(crate::operator::handlers::monitor::startup_issue_deadline(
                ctx, args,
            ))
        }),
    );
    registry.on_timer(
        ResourceSelector::aiperf_jobs(),
        "heartbeat_watchdog",
        monitor,
        gated(),
        bind(ctx, |ctx, args| {
            Box::pin(crate::operator::handlers::monitor::heartbeat_watchdog(
                ctx, args,
            ))
        }),
    );

    // The results TTL reaper is the one timer with its own cadence, and the
    // only one with an `idle` gate: it must not run while the object is being
    // actively reconciled.
    registry.on_timer(
        ResourceSelector::aiperf_jobs(),
        "cleanup_old_results",
        TimerTiming {
            interval: Some(std::time::Duration::from_secs_f64(
                config.results.cleanup_interval_seconds,
            )),
            initial_delay: Some(std::time::Duration::from_secs_f64(
                config.results.cleanup_initial_delay_seconds,
            )),
            idle: Some(std::time::Duration::from_secs_f64(
                config.results.cleanup_idle_seconds,
            )),
        },
        gated(),
        bind(ctx, |ctx, args| {
            Box::pin(crate::operator::handlers::cleanup::cleanup_old_results(
                ctx, args,
            ))
        }),
    );
}

/// kopf's handler id for a field-scoped registration.
///
/// `@kopf.on.field` and a field-scoped `@kopf.on.update` get
/// `'<function>/<field.dotted>'` (kopf's field-scoped handler id), not the
/// bare function name. The id is not cosmetic: it is the key under which
/// kopf — and the engine — persist per-handler retry state and deliver results,
/// so two registrations sharing one id share that state, and a registration
/// whose id differs from Python's starts from a different place on a mixed
/// rollout.
fn scoped_id(base: &str, field: &str) -> String {
    crate::operator::engine::registry::HandlerRegistry::field_handler_id(
        base,
        &field.split('.').map(str::to_owned).collect::<Vec<_>>(),
    )
}

/// The engine's field path for a dotted field name.
fn field(path: &str) -> crate::operator::engine::registry::FieldWatch {
    crate::operator::engine::registry::FieldWatch {
        field: path.split('.').map(str::to_owned).collect(),
        old: None,
        new: None,
    }
}

/// A field watch that fires only when the new value equals `expected`.
///
/// kopf's `@kopf.on.field(..., new=...)`. The filter is what keeps an edge
/// watch an edge watch: without it the handler runs on every transition of the
/// field rather than on the one the handler is written for.
fn field_when(path: &str, expected: &str) -> crate::operator::engine::registry::FieldWatch {
    crate::operator::engine::registry::FieldWatch {
        field: path.split('.').map(str::to_owned).collect(),
        old: None,
        new: Some(crate::operator::engine::registry::ValueFilter::Eq(
            serde_json::json!(expected),
        )),
    }
}

/// A domain handler, erased to a function pointer.
///
/// The lifetime is the crux: an `async fn` taking `&HandlerContext` returns a
/// future that **borrows** the context, so the future's type depends on the
/// borrow. A generic `F: Fn(&HandlerContext, HandlerArgs) -> Fut` cannot express
/// that — `Fut` is one type parameter and cannot vary with the borrow — which is
/// why this is a `for<'a>` function pointer returning a future tied to `'a`
/// rather than a generic closure bound.
type DomainHandler = for<'a> fn(
    &'a HandlerContext,
    crate::operator::engine::handler::HandlerArgs,
) -> std::pin::Pin<
    Box<dyn std::future::Future<Output = crate::operator::engine::handler::HandlerOutcome> + 'a>,
>;

/// Bind a domain handler to the context it runs against.
///
/// The engine hands a handler only its per-invocation [`HandlerArgs`]; the
/// ambient services come from here. The context is cloned into the async block,
/// which **owns** it, so the borrow the handler takes is internal to the block
/// and the block's own future is `'static` as the engine requires.
///
/// A call site therefore reads:
///
/// ```ignore
/// bind(ctx, |ctx, args| Box::pin(crate::operator::handlers::create::on_create(ctx, args)))
/// ```
///
/// The closure captures nothing, so it coerces to the function pointer. A
/// generic closure bound would not work here: `handler_fn` needs a reusable
/// `Fn`, and an inner `async move` would move the captured handler out on every
/// invocation.
///
/// [`HandlerArgs`]: crate::operator::engine::handler::HandlerArgs
fn bind(ctx: &HandlerContext, handler: DomainHandler) -> Rc<dyn Handle> {
    let ctx = ctx.clone();
    handler_fn(move |args| {
        let ctx = ctx.clone();
        Box::pin(async move { handler(&ctx, args).await })
    })
}
