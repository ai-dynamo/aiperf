// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Controller-side ownership of the actual SLURM hub listener and publication.

use std::net::{SocketAddr, TcpListener};
use std::path::Path;

use aiperf_core::model::distributed::hub_locator::{
    EndpointFile, HubBinding, PublicHubRecord, SLURM_HUB_DIRECTORY_ENV, SlurmHubPlan, SlurmRunScope,
};
use aiperf_core::model::distributed::slurm_topology::SlurmTopology;
use anyhow::{Context, Result, ensure};

use crate::distributed::run_bootstrap::RUN_ID_ENV;
use crate::distributed::transport::connect::BindSpec;

/// Deferred public publication. Call only after the Velo listener is ready.
pub(crate) struct SlurmHubPublication {
    file: EndpointFile,
    bound_port: u16,
}

impl SlurmHubPublication {
    /// The caller supplies its wall-clock timestamp; no admission secret is read.
    pub(crate) fn publish(self, unix_ms: u64) -> Result<()> {
        self.file
            .publish(self.bound_port, unix_ms)
            .context("publishing the bound SLURM hub endpoint")
    }
}

/// Bind rank zero's explicit/reserved port, or its actual ephemeral listener.
/// Workers never reach this path and no default port is inferred for SLURM.
pub(crate) fn prepare_controller_binding(
    inherited: Option<TcpListener>,
) -> Result<(BindSpec, String, Option<SlurmHubPublication>)> {
    let topology = SlurmTopology::from_env().context("resolving SLURM controller topology")?;
    ensure!(
        topology.is_controller(),
        "SLURM hub bind requires controller rank zero"
    );
    let job_id = required_environment("SLURM_JOB_ID")?;
    let step_id = required_environment("SLURM_STEP_ID")?;
    let run_id = required_environment(RUN_ID_ENV)?;
    let directory = required_environment(SLURM_HUB_DIRECTORY_ENV)?;
    let scope = SlurmRunScope::new(&job_id, &step_id, &run_id)?;
    let plan = SlurmHubPlan::from_env(&topology, Path::new(&directory), scope.clone())?;
    let SlurmHubPlan::Bind(binding) = plan else {
        anyhow::bail!("SLURM worker location plan cannot bind a controller listener");
    };
    bind(&topology, scope, binding, inherited)
}

fn bind(
    topology: &SlurmTopology,
    scope: SlurmRunScope,
    binding: HubBinding,
    inherited: Option<TcpListener>,
) -> Result<(BindSpec, String, Option<SlurmHubPublication>)> {
    let requested_port = match &binding {
        HubBinding::Port(port) => *port,
        HubBinding::Ephemeral(_) => 0,
    };
    let listener = match inherited {
        Some(listener) => {
            ensure!(
                requested_port == 0 || listener.local_addr()?.port() == requested_port,
                "inherited SLURM hub listener does not match its planned port"
            );
            listener
        }
        None => crate::distributed::transport::connect::bind_wildcard_listener(SocketAddr::from((
            [0, 0, 0, 0],
            requested_port,
        )))
        .context("binding the planned SLURM hub listener")?,
    };
    let bound_port = listener
        .local_addr()
        .context("reading SLURM hub listener address")?
        .port();
    let coordinate =
        PublicHubRecord::new(scope, topology.controller_host(), bound_port, 0)?.coordinate();
    let publication = match binding {
        HubBinding::Port(_) => None,
        HubBinding::Ephemeral(file) => Some(SlurmHubPublication { file, bound_port }),
    };
    Ok((BindSpec::TcpListener(listener), coordinate, publication))
}

fn required_environment(name: &'static str) -> Result<String> {
    std::env::var(name)
        .ok()
        .filter(|value| !value.is_empty())
        .ok_or_else(|| anyhow::anyhow!("missing or invalid SLURM hub environment {name}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ephemeral_coordinate_uses_retained_listener_not_a_guessed_port() {
        let directory = tempfile::tempdir().unwrap();
        let topology = SlurmTopology::new(0, 2, "controller-node").unwrap();
        let scope = SlurmRunScope::new("100", "3", "fresh-run").unwrap();
        let file =
            EndpointFile::new(directory.path(), scope.clone(), topology.controller_host()).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let actual_port = listener.local_addr().unwrap().port();
        let (binding, coordinate, publication) = bind(
            &topology,
            scope,
            HubBinding::Ephemeral(file.clone()),
            Some(listener),
        )
        .unwrap();
        assert_eq!(coordinate, format!("tcp://controller-node:{actual_port}"));
        assert!(
            !file.path().exists(),
            "binding must not advertise readiness before Velo starts"
        );
        let BindSpec::TcpListener(listener) = binding else {
            panic!("retained listener");
        };
        assert_eq!(listener.local_addr().unwrap().port(), actual_port);
        assert_eq!(publication.unwrap().bound_port, actual_port);
    }

    #[cfg(target_os = "linux")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn endpoint_publication_resolves_the_actual_live_velo_listener() {
        use aiperf_core::model::distributed::hub_locator::RecordFreshness;

        use crate::distributed::transport::connect::{
            build_velo, connect_controller, listener_is_dual_stack,
        };

        let directory = tempfile::tempdir().unwrap();
        let topology = SlurmTopology::new(0, 2, "127.0.0.1").unwrap();
        let scope = SlurmRunScope::new("100", "3", "live-run").unwrap();
        let file =
            EndpointFile::new(directory.path(), scope.clone(), topology.controller_host()).unwrap();
        let (binding, coordinate, publication) =
            bind(&topology, scope, HubBinding::Ephemeral(file.clone()), None).unwrap();
        assert!(!file.path().exists());
        let BindSpec::TcpListener(listener) = binding else {
            panic!("the SLURM hub must bind a listener, not a fixed address");
        };
        let bound = listener.local_addr().unwrap();
        // The documented policy retains a v6-only listener on a host with no
        // non-loopback IPv4 and explicitly does not promise IPv4 loopback there.
        // Gate the IPv4 assertions on the family this socket actually serves
        // instead of assuming an IPv4 loopback fallback.
        let dual_stack = listener_is_dual_stack(&listener);
        let serves_ipv4 = bound.is_ipv4() || dual_stack;
        let server = build_velo(BindSpec::TcpListener(listener)).await.unwrap();
        publication.unwrap().publish(42).unwrap();
        let published = file
            .read_once(RecordFreshness {
                not_before_unix_ms: 42,
                now_unix_ms: 42,
            })
            .unwrap()
            .unwrap();
        assert_eq!(published, coordinate);
        // Publication resolves the live listener's port, and the topology still
        // names the IPv4 loopback the policy stops promising on a v6-only host.
        assert_eq!(published, format!("tcp://127.0.0.1:{}", bound.port()));
        if serves_ipv4 {
            let client = build_velo(BindSpec::TcpLoopback).await.unwrap();
            let peer = connect_controller(&client, &published).await.unwrap();
            assert_eq!(peer.instance_id(), server.instance_id());
        } else {
            // Deterministic control for the retained-v6-only policy: the
            // published IPv4 loopback is exactly the address this PR stops
            // promising, so the socket must refuse it rather than silently
            // accept it. An IPv4 loopback fallback never reaches this branch.
            assert!(bound.is_ipv6());
            assert!(!dual_stack);
            assert!(
                std::net::TcpStream::connect_timeout(
                    &SocketAddr::from(([127, 0, 0, 1], bound.port())),
                    std::time::Duration::from_millis(250),
                )
                .is_err(),
                "a retained v6-only hub listener must not accept the IPv4 loopback \
                 address the published coordinate names"
            );
        }
    }

    /// The published coordinate carries the rank-zero **hostname**
    /// (`PublicHubRecord::new`), so the listener must serve whichever address
    /// family that name resolves to. An IPv4-any bind would serve only the A
    /// records; on a dual-stack host whose name resolves to an AAAA record first
    /// every worker would be refused and the run would die at the registration timeout.
    ///
    /// Three assertions, each behind its own independently probed platform
    /// capability, so nothing here is skipped for a reason the test could have
    /// checked:
    ///
    /// 1. an IPv4 worker reaches the hub whenever the retained listener serves
    ///    IPv4 — the pre-PR fallback guarantee, which the documented v6-only
    ///    policy on a host with no non-loopback IPv4 deliberately drops;
    /// 2. when this host's `[::]` listener is dual-stack, the hub listener is an
    ///    **IPv6** socket — the family the AAAA records live in. This is the
    ///    mutation-proofable assertion: a `0.0.0.0` bind reports an
    ///    IPv4 `local_addr`;
    /// 3. when this host also has a usable `::1`, the IPv6 loopback connect
    ///    actually succeeds.
    ///
    /// Assertion 2 exists because assertion 3 needs an assigned `::1`, which a
    /// container with `net.ipv6.conf.*.disable_ipv6=1` does not have even though
    /// its `[::]` listener binds and is dual-stack.
    #[test]
    fn hub_listener_serves_the_address_family_the_published_hostname_resolves_to() {
        use std::net::TcpStream;
        use std::time::Duration;

        fn connect(address: SocketAddr) -> bool {
            TcpStream::connect_timeout(&address, Duration::from_millis(250)).is_ok()
        }

        let listener = crate::distributed::transport::connect::bind_wildcard_listener(
            SocketAddr::from(([0, 0, 0, 0], 0)),
        )
        .unwrap();
        let bound = listener.local_addr().unwrap();

        // A retained v6-only listener means discovery established no non-loopback
        // IPv4 address; IPv4 loopback is not promised in that case.
        if bound.is_ipv4()
            || crate::distributed::transport::connect::listener_is_dual_stack(&listener)
        {
            assert!(
                connect(SocketAddr::from(([127, 0, 0, 1], bound.port()))),
                "the hub listener must accept an IPv4 loopback connection"
            );
        }

        // Whether a `[::]` listener is dual-stack is a platform fact: Linux
        // defaults to dual-stack, macOS and Windows default to `IPV6_V6ONLY`.
        // Probe it independently of the code under test.
        let dual_stack = TcpListener::bind(SocketAddr::from(([0_u16; 8], 0)))
            .map(|probe| crate::distributed::transport::connect::listener_is_dual_stack(&probe))
            .unwrap_or(false);
        if !dual_stack {
            eprintln!(
                "SKIPPED assertions 2-3: this host's `[::]` listener is not dual-stack \
                 (no IPv6, or bindv6only=1); the explicit v6-only policy is tested \
                 separately by the shared wildcard helper"
            );
            return;
        }

        // 2. The listener must be an IPv6 socket, i.e. it serves the family the
        //    published hostname's AAAA records live in.
        assert!(
            bound.is_ipv6(),
            "a dual-stack host must bind the hub listener on the IPv6 family, got {bound}"
        );

        // 3. When `::1` is actually assigned, the IPv6 loopback address the name
        //    can resolve to first must be reachable.
        let ipv6_loopback_assigned =
            TcpListener::bind(SocketAddr::from(([0, 0, 0, 0, 0, 0, 0, 1], 0))).is_ok();
        if !ipv6_loopback_assigned {
            eprintln!(
                "SKIPPED assertion 3: `::1` is not assigned on this host \
                 (disable_ipv6=1), so the IPv6 loopback connect is unexercised"
            );
            return;
        }
        assert!(
            connect(SocketAddr::from(([0, 0, 0, 0, 0, 0, 0, 1], bound.port()))),
            "a dual-stack host must serve the IPv6 loopback address the published \
             rank-zero hostname can resolve to first"
        );
    }

    /// A registered peer dials the hub's **advertised** endpoint list for every
    /// message after `_hello`: velo's `TcpTransport::register` caches
    /// `select_best_endpoint` over the peer's advertised endpoints, and
    /// `create_connection` dials that cached address. Advertising a loopback
    /// address therefore makes every remote worker dial its **own** loopback and
    /// fail, however the published hostname resolved.
    ///
    /// velo derives the advertised list from the bind address's family
    /// (`resolve_advertise_endpoints`). A `[::]` bind on a host whose only IPv6
    /// address is the link-local `fe80::` that discovery skips falls back to
    /// advertising `::1`. On such hosts the dual-stack listener must substitute
    /// IPv4, while hosts with non-loopback IPv6 retain IPv6-only advertisements.
    ///
    /// The guarantee is only *reachable* where the host has a non-loopback
    /// interface of a family the bound listener serves: `discover_interfaces`
    /// returns an empty set on every non-Linux target and on a loopback-only
    /// Linux host, and `resolve_advertise_endpoints` then advertises loopback by
    /// design. The precondition is therefore checked first and the test skips
    /// (rather than fails) where it cannot hold, so the assertion stays exact
    /// wherever it is meaningful.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn hub_never_advertises_a_loopback_endpoint() {
        use velo::transports::utils::interfaces::parse_endpoints;

        let listener = crate::distributed::transport::connect::bind_wildcard_listener(
            SocketAddr::from(([0, 0, 0, 0], 0)),
        )
        .unwrap();
        let bound = listener.local_addr().unwrap();
        if !bound_listener_serves_a_family_with_a_non_loopback_interface(bound) {
            eprintln!(
                "SKIPPED: velo discovers no non-loopback interface of a family the listener \
                 bound at {bound} serves, so `resolve_advertise_endpoints` advertises loopback \
                 by design"
            );
            return;
        }
        let velo =
            crate::distributed::transport::connect::build_velo(BindSpec::TcpListener(listener))
                .await
                .unwrap();
        let peer_info = velo.peer_info();
        let raw = peer_info
            .worker_address()
            .get_entry("tcp")
            .expect("the hub address decodes")
            .expect("the hub address carries a tcp endpoint list");
        let endpoints = parse_endpoints(&raw).expect("the advertised list decodes");
        assert!(
            !endpoints.is_empty(),
            "the hub must advertise at least one endpoint"
        );
        for endpoint in &endpoints {
            let ip: std::net::IpAddr = endpoint.ip.parse().unwrap_or_else(|_| {
                panic!("advertised endpoint ip {:?} is not an IP", endpoint.ip)
            });
            assert!(
                !ip.is_loopback(),
                "the hub bound at {bound} advertises the loopback endpoint {endpoint:?}; a \
                 registered peer dials this list, so every remote worker would dial its own \
                 loopback"
            );
        }
    }

    /// Whether velo can discover a non-loopback endpoint for a family the bound
    /// wildcard listener serves, i.e. whether a non-loopback advertisement is
    /// reachable at all on this host.
    ///
    /// A dual-stack `[::]` listener retains IPv6 when available and otherwise
    /// substitutes IPv4; an IPv4 `0.0.0.0` fallback advertises IPv4 only.
    /// `resolve_advertise_endpoints` substitutes loopback when
    /// discovery is empty, so the loopback entries it returns are filtered out.
    fn bound_listener_serves_a_family_with_a_non_loopback_interface(bound: SocketAddr) -> bool {
        use velo::transports::InterfaceFilter;
        use velo::transports::utils::interfaces::resolve_advertise_endpoints;

        let discovers_non_loopback = |wildcard: SocketAddr| {
            resolve_advertise_endpoints(wildcard, &InterfaceFilter::All)
                .unwrap_or_default()
                .iter()
                .filter_map(|endpoint| endpoint.ip.parse::<std::net::IpAddr>().ok())
                .any(|ip| !ip.is_loopback())
        };
        let port = bound.port();
        let ipv4 = discovers_non_loopback(SocketAddr::from(([0, 0, 0, 0], port)));
        if bound.is_ipv6() {
            ipv4 || discovers_non_loopback(SocketAddr::from(([0_u16; 8], port)))
        } else {
            ipv4
        }
    }

    #[test]
    fn inherited_fixed_listener_cannot_silently_change_the_planned_port() {
        let topology = SlurmTopology::new(0, 2, "controller-node").unwrap();
        let scope = SlurmRunScope::new("100", "3", "fresh-run").unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let actual_port = listener.local_addr().unwrap().port();
        let other_port = if actual_port == 65535 {
            65534
        } else {
            actual_port + 1
        };
        assert!(
            bind(
                &topology,
                scope,
                HubBinding::Port(other_port),
                Some(listener)
            )
            .is_err()
        );
    }
}
