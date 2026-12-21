// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pressure instance keys are public correlation evidence, not operational labels.

use super::*;
use aiperf_core::dispatch::identity::IdentityScope;

fn scope(seed: u64, phase: &str) -> IdentityScope {
    IdentityScope {
        seed,
        phase: phase.into(),
        lane: 0,
        mint: Default::default(),
    }
}

#[test]
fn equal_pressure_coordinates_in_independent_runs_have_equal_ids() {
    let first = pressure_instance_id(&scope(7, "0:warmup:pressure"), "tree", 4, 3, 3).unwrap();
    let second = pressure_instance_id(&scope(7, "0:warmup:pressure"), "tree", 4, 3, 3).unwrap();
    assert_eq!(first, second);
    assert!(first.ends_with("::instance-3"));
}

#[test]
fn changing_one_pressure_coordinate_changes_the_id() {
    let id = pressure_instance_id(&scope(7, "0:warmup:pressure"), "tree", 4, 3, 3).unwrap();
    for changed in [
        pressure_instance_id(&scope(8, "0:warmup:pressure"), "tree", 4, 3, 3).unwrap(),
        pressure_instance_id(&scope(7, "1:warmup:pressure"), "tree", 4, 3, 3).unwrap(),
        pressure_instance_id(&scope(7, "0:warmup:pressure"), "other-tree", 4, 3, 3).unwrap(),
        pressure_instance_id(&scope(7, "0:warmup:pressure"), "tree", 5, 3, 3).unwrap(),
        pressure_instance_id(&scope(7, "0:warmup:pressure"), "tree", 4, 4, 4).unwrap(),
    ] {
        assert_ne!(id, changed);
    }
}

#[test]
fn repeated_pressure_coordinate_fails_the_shared_admission_check() {
    let scope = scope(7, "0:warmup:pressure");
    pressure_instance_id(&scope, "tree", 4, 3, 3).unwrap();
    let error = pressure_instance_id(&scope, "tree", 4, 3, 3)
        .expect_err("same instance cannot be admitted twice");
    assert!(error.to_string().contains("duplicate identity"), "{error}");
    assert_eq!(scope.mint.borrow().len(), 1);
}

#[test]
fn pressure_mint_uses_lane_generation_and_zero_member_occurrence() {
    let first_scope = scope(7, "0:warmup:pressure");
    let actual = pressure_instance_id(&first_scope, "tree", 4, 3, 16).unwrap();
    let independent = scope(7, "0:warmup:pressure");
    let mut coordinate = independent.coordinate("tree", 3, 0, 0, 0);
    coordinate.lane = 4;
    let expected = independent
        .mint
        .borrow_mut()
        .mint(
            aiperf_core::dispatch::identity::IdentityKind::Session,
            coordinate,
        )
        .unwrap();
    assert_eq!(actual, format!("tree::{}::instance-16", expected.simple()));
}

#[test]
fn pressure_groups_separate_equal_local_lane_generations() {
    let first = scope(7, "0:warmup:pressure");
    let mut second = scope(7, "0:warmup:pressure");
    second.lane = aiperf_core::dispatch::identity::absolute_lane(1, 0);
    let a = pressure_instance_id(&first, "tree", 0, 1, 2).unwrap();
    let b = pressure_instance_id(&second, "tree", 0, 1, 3).unwrap();
    assert_ne!(a.split("::").nth(1), b.split("::").nth(1));
    assert!(pressure_instance_id(&first, "tree", u64::from(u32::MAX) + 1, 0, 0).is_err());
}

// --- lane driver decisions -------------------------------------------------

use aiperf_core::model::graph::model::{GraphRecord, GraphTracePlan, TraceRecord};

fn empty_template(id: &str) -> PressureTemplate {
    let plan = GraphTracePlan {
        graph: GraphRecord::default(),
        trace: TraceRecord {
            id: id.to_owned(),
            graph_ref: None,
            initial_state: Default::default(),
        },
        arrival_offset_ns: None,
    };
    PressureTemplate {
        plan: plan.clone(),
        template_id: id.to_owned(),
        template_occurrence: 0,
        t_star_us: 0.0,
        duration_us: 0.0,
        original_plan: plan,
    }
}

fn prepared(requests_per_lane: Option<u32>, lane_target: usize) -> PreparedPressureRecycle {
    PreparedPressureRecycle {
        identity_scope: IdentityScope::local_declared("graph-pressure-test"),
        templates: Rc::new(vec![empty_template("a"), empty_template("b")]),
        duration_ns: 0,
        lane_target,
        session_limit: None,
        recycle_bounded: false,
        t_star: TStarWindow::default(),
        prime_once: false,
        requests_per_lane,
        trace_instances: GraphTraceInstanceSequence::default(),
    }
}

/// Build a lane driver directly, bypassing pass-0 spawnability selection so a
/// test can drive a template whose graph is deliberately empty.
fn lane_driver(prepared: &PreparedPressureRecycle, start_template: usize) -> PressureLaneDriver {
    let draw = Rc::new(PressureDraw::from_window(prepared.t_star));
    PressureLaneDriver::new(
        0,
        start_template,
        prepared.templates.clone(),
        draw,
        prepared.t_star,
        prepared.prime_once,
        prepared.requests_per_lane,
        prepared.trace_instances.clone(),
        prepared.identity_scope.clone(),
        Rc::new(Cell::new(0)),
        Rc::new(RefCell::new(HashMap::new())),
        None,
    )
}

#[test]
fn quota_plan_resolves_one_driver_per_lane_and_advances_the_cursor() {
    let set = plan_pressure_lanes(&prepared(Some(2), 3))
        .expect("the lane set resolves")
        .expect("two templates produce a lane set");
    assert_eq!(set.drivers.len(), 2, "lanes clamp to the spawnable corpus");
    assert_eq!(set.corpus_cursor, 2);
    assert_eq!(
        set.drivers
            .iter()
            .map(PressureLaneDriver::lane)
            .collect::<Vec<_>>(),
        vec![0, 1]
    );
}

#[test]
fn an_empty_quota_lane_stops_instead_of_drawing_again() {
    let set = plan_pressure_lanes(&prepared(Some(2), 2))
        .expect("the lane set resolves")
        .expect("two templates produce a lane set");
    let cursor = set.corpus_cursor;
    let mut driver = set.drivers.into_iter().next().expect("one lane");
    assert!(matches!(
        driver.next_step(false).expect("a lane decision"),
        PressureLaneStep::Finished
    ));
    assert_eq!(driver.corpus_cursor(), cursor);
    assert!(driver.is_finished());
}

#[test]
fn an_empty_recycling_lane_advances_the_shared_cursor_and_retries() {
    let prepared = prepared(None, 1);
    let mut driver = lane_driver(&prepared, 0);
    let cursor = driver.corpus_cursor();
    assert!(matches!(
        driver.next_step(false).expect("a lane decision"),
        PressureLaneStep::Retry
    ));
    assert_eq!(driver.corpus_cursor(), cursor + 1);
    assert!(matches!(
        driver.next_step(false).expect("a lane decision"),
        PressureLaneStep::Retry
    ));
    assert_eq!(driver.corpus_cursor(), cursor + 2);
}

#[test]
fn cancellation_stops_the_lane_before_any_draw() {
    let set = plan_pressure_lanes(&prepared(Some(2), 2))
        .expect("the lane set resolves")
        .expect("two templates produce a lane set");
    let mut driver = set.drivers.into_iter().next().expect("one lane");
    assert!(matches!(
        driver.next_step(true).expect("a lane decision"),
        PressureLaneStep::Finished
    ));
}

#[test]
fn a_recycling_lane_stops_at_its_deadline_and_after_one_lane_prime_pass() {
    let base = prepared(None, 1);
    let mut driver = lane_driver(&base, 0);
    let outcome = driver.observe_result(PressureLaneReturn::Completed, 1, 10, 10, false);
    assert!(outcome.finished, "the sampling budget is spent");
    assert!(outcome.backoff_ns.is_none());

    let mut priming = prepared(None, 1);
    priming.prime_once = true;
    let mut driver = lane_driver(&priming, 0);
    let outcome = driver.observe_result(PressureLaneReturn::Completed, 1, 0, 10, false);
    assert!(outcome.finished, "a lane-prime lane runs one instance");
}

#[test]
fn a_failed_instance_backs_off_before_the_next_draw() {
    let prepared = prepared(None, 1);
    let mut driver = lane_driver(&prepared, 0);
    let first = driver.observe_result(PressureLaneReturn::Failed, 1, 0, 10, false);
    assert!(!first.finished);
    assert_eq!(first.backoff_ns, Some(500_000_000));
    let second = driver.observe_result(PressureLaneReturn::Failed, 1, 0, 10, false);
    assert_eq!(second.backoff_ns, Some(1_000_000_000));
    let completed = driver.observe_result(PressureLaneReturn::Completed, 1, 0, 10, false);
    assert!(completed.backoff_ns.is_none(), "success clears the backoff");
    assert!(driver.should_stop_after_backoff(10, 10, false));
    assert!(!driver.should_stop_after_backoff(9, 10, false));
}
