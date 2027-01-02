// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exercise the embedding contract from a downstream crate context.

use aiperf_workloads::hosted::{
    AuthoredRun, ConfigSource, EmbedError, HostEnvironment, PreparedWorkload, RunOverrides,
    StepOutput, prepare,
};
use aiperf_workloads::hosted::{RequestId, SimDuration, SimInstant};

#[test]
fn uuid_conversion_is_network_order_and_lossless() {
    let bytes = std::array::from_fn(|index| index as u8);
    assert_eq!(RequestId::from_uuid_bytes(bytes).as_uuid_bytes(), bytes);
    assert!(RequestId::from_uuid_bytes([0; 16]) < RequestId::from_uuid_bytes([1; 16]));
}

#[test]
fn integer_time_checks_both_overflow_directions() {
    for nanos in [i64::MIN, -1, 0, 1, i64::MAX] {
        assert_eq!(SimInstant::from_nanos(nanos).as_nanos(), nanos);
        assert_eq!(SimDuration::from_nanos(nanos).as_nanos(), nanos);
    }
    assert_eq!(
        SimInstant::from_nanos(i64::MAX).checked_add(SimDuration::from_nanos(1)),
        None
    );
    assert_eq!(
        SimInstant::from_nanos(i64::MIN).checked_add(SimDuration::from_nanos(-1)),
        None
    );
    assert_eq!(
        SimInstant::from_nanos(-1).checked_add(SimDuration::from_nanos(2)),
        Some(SimInstant::from_nanos(1))
    );
}

#[test]
fn unresolvable_preparation_returns_a_typed_authoring_error() {
    let env = HostEnvironment::default();
    assert!(env.offline);
    let result = prepare(
        AuthoredRun {
            config: ConfigSource::Text("{}"),
            overrides: RunOverrides::default(),
        },
        &env,
    );
    // An empty document has no dataset or model to resolve; preparation
    // refuses it at the authoring boundary rather than pretending a later
    // stage was unreachable.
    match result {
        Err(EmbedError::Authoring(_)) => {}
        Err(other) => panic!("expected a typed authoring error, got {other:?}"),
        Ok(_) => panic!("expected a typed authoring error, got a prepared workload"),
    }
}

#[test]
fn downstream_send_bounds_hold() {
    fn prepared<T: Send + 'static>() {}
    fn output<T: Send>() {}
    prepared::<PreparedWorkload>();
    output::<StepOutput>();
}
