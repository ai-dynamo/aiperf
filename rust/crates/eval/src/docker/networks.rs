// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Task network leases, including the public bridge adoption proof.

use std::time::Duration;

use crate::execution::contracts::execution::DockerRuntime;
use crate::model::wire::execution_error::EvalExecutionError;
use crate::model::wire::plan::NetworkPolicy;

pub(crate) fn installed_task_network(
    runtime: &dyn DockerRuntime,
    container: &str,
    network: &NetworkPolicy,
) -> Result<String, EvalExecutionError> {
    runtime
        .task_network_lease(container)
        .map(Ok)
        .unwrap_or_else(|| network_lease(network).map(ToOwned::to_owned))
}

pub(crate) fn network_lease(network: &NetworkPolicy) -> Result<&'static str, EvalExecutionError> {
    if network.is_no_network() {
        return Ok("none");
    }
    if network.is_public() {
        return Ok(PUBLIC_NETWORK_LEASE);
    }
    Err(EvalExecutionError::UnsupportedEnforcement(
        "allowlist_egress",
    ))
}

pub(crate) fn build_network_lease(
    network: &NetworkPolicy,
) -> Result<&'static str, EvalExecutionError> {
    if network.is_public() {
        return Ok("default");
    }
    network_lease(network)
}

/// The provider-managed user-defined bridge every `public` task container
/// joins; `DockerCliRuntime::create` creates it on first use.
pub const PUBLIC_NETWORK_LEASE: &str = "aiperf-eval-public";

/// The bound on ensuring the public network for a create request that
/// carries no deadline of its own.
pub(crate) const PUBLIC_NETWORK_ENSURE_BOUND: Duration = Duration::from_secs(30);

// There is deliberately no process-wide "ensured" memo for the managed
// public bridge. Re-qualifying a memo hit costs the same single
// `network inspect` a fresh ensure runs first, so a memo would save nothing
// on the happy path — while a stale memo could bless a bridge that was
// deleted and recreated INTERNAL under the same name by someone else. Every
// ensure therefore re-qualifies the network against the contract, and a
// failed create against the lease needs no invalidation: the next create
// re-proves the network as a matter of course.

/// The single managed-public-network policy, over a caller-owned bounded
/// transport. Both Docker paths retain the same create argv and qualification;
/// only their sync/async process transport differs. Called on every container
/// create: the qualification inspect runs each time, so a replaced or removed
/// bridge is caught instead of trusted from process state.
pub(crate) async fn ensure_public_network_with<C, F>(command: C) -> Result<(), EvalExecutionError>
where
    C: Fn(&'static [&'static str]) -> F,
    F: std::future::Future<Output = Result<Vec<u8>, EvalExecutionError>>,
{
    ensure_network_exists_async(
        || async {
            match command(&[
                "network",
                "inspect",
                "--format",
                "{{.Driver}} {{.Internal}}",
                PUBLIC_NETWORK_LEASE,
            ])
            .await
            {
                Ok(output) => public_network_is_routable_bridge(&output),
                Err(EvalExecutionError::ProcessFailure(_)) => Ok(false),
                Err(error) => Err(error),
            }
        },
        || async {
            command(&["network", "create", PUBLIC_NETWORK_LEASE])
                .await
                .map(|_| ())
        },
    )
    .await
}

/// Accepts an inspected public network only as Docker's routable default
/// shape (`{{.Driver}} {{.Internal}}` = `bridge false`).
fn public_network_is_routable_bridge(inspected: &[u8]) -> Result<bool, EvalExecutionError> {
    if String::from_utf8_lossy(inspected).trim() == "bridge false" {
        Ok(true)
    } else {
        Err(EvalExecutionError::UnsupportedEnforcement(
            "the existing `aiperf-eval-public` Docker network is not a routable (non-internal) \
             bridge; remove or rename it so eval can create its own",
        ))
    }
}

#[cfg(test)]
fn ensure_network_exists<I, C>(mut inspect: I, create: C) -> Result<(), EvalExecutionError>
where
    I: FnMut() -> Result<bool, EvalExecutionError>,
    C: FnOnce() -> Result<(), EvalExecutionError>,
{
    futures::executor::block_on(ensure_network_exists_async(
        || std::future::ready(inspect()),
        || std::future::ready(create()),
    ))
}

async fn ensure_network_exists_async<I, IF, C, CF>(
    mut inspect: I,
    create: C,
) -> Result<(), EvalExecutionError>
where
    I: FnMut() -> IF,
    IF: std::future::Future<Output = Result<bool, EvalExecutionError>>,
    C: FnOnce() -> CF,
    CF: std::future::Future<Output = Result<(), EvalExecutionError>>,
{
    if inspect().await? {
        return Ok(());
    }
    let create_error = create().await;
    if create_error.is_ok() || inspect().await? {
        Ok(())
    } else {
        create_error
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn public_network_ensure_requalifies_the_bridge_on_every_call() {
        // No ensured memo: the only cheap re-qualification is the same inspect a
        // fresh ensure runs first, so a memo would save nothing while trusting
        // stale state. Every ensure re-inspects the bridge.
        let calls = Cell::new(0usize);
        let ensure = || {
            futures::executor::block_on(ensure_public_network_with(|_| {
                calls.set(calls.get() + 1);
                std::future::ready(Ok(b"bridge false\n".to_vec()))
            }))
        };
        ensure().unwrap();
        ensure().unwrap();
        assert_eq!(calls.get(), 2, "every ensure re-inspects the bridge");
    }

    #[test]
    fn a_public_network_replaced_as_internal_fails_closed_on_the_next_ensure() {
        // The bridge was ensured, then deleted and recreated INTERNAL under the
        // same name by someone else: the next ensure must refuse the replacement,
        // never adopt it and never create over it.
        let calls = Cell::new(0usize);
        let ensure = || {
            futures::executor::block_on(ensure_public_network_with(|arguments| {
                calls.set(calls.get() + 1);
                let inspected = if arguments.get(1) == Some(&"inspect") {
                    if calls.get() == 1 {
                        Ok(b"bridge false\n".to_vec())
                    } else {
                        Ok(b"bridge true\n".to_vec())
                    }
                } else {
                    Ok(Vec::new())
                };
                std::future::ready(inspected)
            }))
        };
        ensure().unwrap();
        let error = ensure().expect_err("a same-name internal replacement must fail closed");
        assert!(matches!(
            error,
            EvalExecutionError::UnsupportedEnforcement(_)
        ));
        assert_eq!(
            calls.get(),
            2,
            "only inspects ran: the replacement is refused, never created over"
        );
    }

    #[test]
    fn a_public_network_deleted_after_a_prior_ensure_is_recreated() {
        // The bridge was ensured, then removed out of band: the next ensure
        // re-proves absence and creates it again rather than trusting state.
        let inspections = Cell::new(0usize);
        let creates = Cell::new(0usize);
        let ensure = || {
            futures::executor::block_on(ensure_public_network_with(|arguments| {
                if arguments.get(1) == Some(&"inspect") {
                    inspections.set(inspections.get() + 1);
                    std::future::ready(if inspections.get() == 1 {
                        Ok(b"bridge false\n".to_vec())
                    } else {
                        Err(EvalExecutionError::ProcessFailure(
                            "no such network".to_owned(),
                        ))
                    })
                } else {
                    creates.set(creates.get() + 1);
                    std::future::ready(Ok(Vec::new()))
                }
            }))
        };
        ensure().unwrap();
        ensure().unwrap();
        assert_eq!(
            (inspections.get(), creates.get()),
            (2, 1),
            "the replacement create runs only after re-qualification finds the network gone"
        );
    }

    #[test]
    fn a_failed_public_network_ensure_retries_in_full() {
        let calls = Cell::new(0usize);
        let attempt = || {
            futures::executor::block_on(ensure_public_network_with(|_| {
                calls.set(calls.get() + 1);
                std::future::ready(Err(EvalExecutionError::ProcessFailure(
                    "daemon unreachable".to_owned(),
                )))
            }))
        };
        assert!(attempt().is_err());
        assert!(attempt().is_err());
        // inspect, create, re-inspect per attempt; no memo short-circuits a retry.
        assert_eq!(calls.get(), 6);
    }

    #[test]
    fn network_create_race_succeeds_when_reinspect_finds_the_network() {
        let inspections = Cell::new(0);
        let result = ensure_network_exists(
            || {
                inspections.set(inspections.get() + 1);
                Ok(inspections.get() == 2)
            },
            || {
                Err(EvalExecutionError::ProcessFailure(
                    "already exists".to_owned(),
                ))
            },
        );

        assert_eq!(result, Ok(()));
        assert_eq!(inspections.get(), 2);
    }

    #[test]
    fn the_public_network_is_adopted_only_as_a_routable_bridge() {
        assert_eq!(
            public_network_is_routable_bridge(b"bridge false\n"),
            Ok(true)
        );
        for foreign in [
            &b"bridge true\n"[..],
            b"overlay false\n",
            b"macvlan false",
            b"",
        ] {
            assert!(
                matches!(
                    public_network_is_routable_bridge(foreign),
                    Err(EvalExecutionError::UnsupportedEnforcement(_))
                ),
                "{}",
                String::from_utf8_lossy(foreign)
            );
        }
        // A foreign network found on the re-inspect after a lost create race
        // is refused too, not adopted.
        let inspections = Cell::new(0);
        let result = ensure_network_exists(
            || {
                inspections.set(inspections.get() + 1);
                if inspections.get() == 1 {
                    Ok(false)
                } else {
                    public_network_is_routable_bridge(b"bridge true")
                }
            },
            || {
                Err(EvalExecutionError::ProcessFailure(
                    "already exists".to_owned(),
                ))
            },
        );
        assert!(matches!(
            result,
            Err(EvalExecutionError::UnsupportedEnforcement(_))
        ));
    }
}
