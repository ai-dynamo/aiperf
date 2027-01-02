// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Discovery-free connection seam for the velo worker group transport.
//!
//! A worker group reaches the controller with **`velo.connect(Endpoint)`** — velo's
//! address-first bootstrap handshake (upstream `ai-dynamo/velo`):
//! it dials the controller's operator/launcher-injected endpoint and learns the
//! controller-presented `PeerInfo` via the unauthenticated `_hello` handshake. The
//! worker group retains the first fully advertised hello's exact bytes and the resolved dial target until the
//! launcher-provisioned run PSK authenticates admission to that controller. The
//! address-first exchange itself grants no application authority. The network locator is
//! the endpoint (`AIPERF_DISTRIBUTED_CONTROLLER_ADDR`, `tcp://HOST:PORT`; also `uds://PATH`
//! for a pure-local run without HTTP artifact shipping).
//!
//! The coordinate stays a `tcp://HOST:PORT` string in every shipping deployment so
//! the HTTP artifact plane (`engine::artifact_shipping`, which derives its
//! authority by swapping the port on the same coordinate) keeps working.

use std::net::SocketAddr;
#[cfg(unix)]
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
#[cfg(unix)]
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use velo::streaming::tcp_transport::TCP_STREAM_KEY;
use velo::transports::tcp::TcpTransportBuilder;
use velo::{Endpoint, PeerInfo, Transport, Velo};

use super::WorkerGroupTransportError;

/// Consume a launcher-inherited TCP listener named by `env_name`.
///
/// The environment value carries only a decimal descriptor. It is removed before
/// acquisition, making descriptor ownership one-shot; the returned listener is
/// marked close-on-exec before the controller can launch any other process.
pub(crate) fn take_inherited_tcp_listener(
    env_name: &'static str,
) -> Result<Option<std::net::TcpListener>> {
    let value = take_inherited_descriptor_value(env_name);
    let Some(value) = value else {
        return Ok(None);
    };
    #[cfg(unix)]
    {
        let fd = value
            .to_str()
            .ok_or_else(|| anyhow::anyhow!("{env_name} must be a decimal file descriptor"))?
            .parse::<i32>()
            .map_err(|_| anyhow::anyhow!("{env_name} must be a decimal file descriptor"))?;
        if fd < 0 {
            anyhow::bail!("{env_name} must be a non-negative file descriptor");
        }
        validate_tcp_listener(env_name, fd)?;
        let owned = unsafe { OwnedFd::from_raw_fd(fd) };
        set_close_on_exec(env_name, &owned)?;
        let listener = std::net::TcpListener::from(owned);
        listener
            .local_addr()
            .with_context(|| format!("reading inherited {env_name} local address"))?;
        Ok(Some(listener))
    }
    #[cfg(not(unix))]
    {
        let _ = value;
        anyhow::bail!("{env_name} inherited listeners are unsupported on this platform")
    }
}

/// Consume a launcher-inherited pipe reader named by `env_name`.
///
/// The descriptor is a test/deployment lifetime gate, not a channel carrying
/// sensitive material. It must be a pipe endpoint and is made close-on-exec
/// before it becomes controller-owned.
pub(crate) fn take_inherited_pipe_reader(env_name: &'static str) -> Result<Option<std::fs::File>> {
    let value = take_inherited_descriptor_value(env_name);
    let Some(value) = value else {
        return Ok(None);
    };
    #[cfg(unix)]
    {
        let fd = parse_inherited_fd(env_name, value)?;
        validate_pipe_reader(env_name, fd)?;
        let owned = unsafe { OwnedFd::from_raw_fd(fd) };
        set_close_on_exec(env_name, &owned)?;
        set_nonblocking(env_name, &owned)?;
        Ok(Some(std::fs::File::from(owned)))
    }
    #[cfg(not(unix))]
    {
        let _ = value;
        anyhow::bail!("{env_name} inherited pipe readers are unsupported on this platform")
    }
}

/// Wait for the inherited scratch-lifetime gate to reach EOF.
///
/// Reading is readiness-driven and never occupies a Tokio worker thread.
#[cfg(unix)]
pub async fn wait_for_pipe_eof(reader: std::fs::File) -> Result<()> {
    // SAFETY: the owned pipe keeps its descriptor open and stable for the
    // entire `AsyncFd` registration lifetime.
    let reader = unsafe { tokio::io::unix::AsyncFd::register(reader) }
        .context("registering inherited scratch hold pipe with Tokio")?;
    let mut byte = [0_u8; 1];
    loop {
        let mut readiness = reader
            .readable()
            .await
            .context("waiting for inherited scratch hold pipe")?;
        match readiness.try_io(|inner| {
            // SAFETY: the owned pipe descriptor and one-byte output buffer remain valid.
            let count = unsafe {
                libc::read(
                    inner.get_ref().as_raw_fd(),
                    byte.as_mut_ptr().cast(),
                    byte.len(),
                )
            };
            if count < 0 {
                Err(std::io::Error::last_os_error())
            } else {
                Ok(count)
            }
        }) {
            Ok(Ok(0)) => return Ok(()),
            Ok(Ok(_)) => anyhow::bail!("inherited scratch hold pipe unexpectedly carried data"),
            Ok(Err(error)) => return Err(error).context("reading inherited scratch hold pipe"),
            Err(_) => continue,
        }
    }
}

#[cfg(not(unix))]
pub async fn wait_for_pipe_eof(_reader: std::fs::File) -> Result<()> {
    anyhow::bail!("inherited scratch hold pipes are unsupported on this platform")
}

fn take_inherited_descriptor_value(env_name: &'static str) -> Option<std::ffi::OsString> {
    let value = std::env::var_os(env_name);
    // SAFETY: controller bootstrap runs before the Tokio runtime or worker threads.
    unsafe { std::env::remove_var(env_name) };
    value
}

#[cfg(unix)]
fn parse_inherited_fd(env_name: &'static str, value: std::ffi::OsString) -> Result<i32> {
    let fd = value
        .to_str()
        .ok_or_else(|| anyhow::anyhow!("{env_name} must be a decimal file descriptor"))?
        .parse::<i32>()
        .map_err(|_| anyhow::anyhow!("{env_name} must be a decimal file descriptor"))?;
    if fd < 0 {
        anyhow::bail!("{env_name} must be a non-negative file descriptor");
    }
    Ok(fd)
}

#[cfg(unix)]
fn validate_tcp_listener(env_name: &'static str, fd: i32) -> Result<()> {
    if unsafe { libc::fcntl(fd, libc::F_GETFD) } < 0 {
        return Err(std::io::Error::last_os_error())
            .with_context(|| format!("opening inherited {env_name}"));
    }
    let mut kind: libc::c_int = 0;
    let mut kind_len = std::mem::size_of_val(&kind) as libc::socklen_t;
    // SAFETY: fd is a validated borrowed descriptor; output is initialized local storage.
    let result = unsafe {
        libc::getsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_TYPE,
            &mut kind as *mut _ as *mut _,
            &mut kind_len,
        )
    };
    if result != 0 || kind != libc::SOCK_STREAM {
        anyhow::bail!("{env_name} is not a TCP stream listener");
    }
    let mut accepting: libc::c_int = 0;
    let mut accepting_len = std::mem::size_of_val(&accepting) as libc::socklen_t;
    // SAFETY: fd is a validated borrowed descriptor; SO_ACCEPTCONN distinguishes a listener.
    let result = unsafe {
        libc::getsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_ACCEPTCONN,
            &mut accepting as *mut _ as *mut _,
            &mut accepting_len,
        )
    };
    if result != 0 || accepting != 1 {
        anyhow::bail!("{env_name} is not a TCP stream listener");
    }
    Ok(())
}

#[cfg(unix)]
fn validate_pipe_reader(env_name: &'static str, fd: i32) -> Result<()> {
    let mut status = std::mem::MaybeUninit::<libc::stat>::uninit();
    // SAFETY: `status` is initialized by fstat on success.
    if unsafe { libc::fstat(fd, status.as_mut_ptr()) } != 0 {
        return Err(std::io::Error::last_os_error())
            .with_context(|| format!("inspecting inherited {env_name}"));
    }
    // SAFETY: fstat succeeded above.
    let status = unsafe { status.assume_init() };
    if status.st_mode & libc::S_IFMT != libc::S_IFIFO {
        anyhow::bail!("{env_name} is not a pipe reader");
    }
    // SAFETY: fcntl only reads flags on the validated borrowed descriptor.
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    if flags < 0 {
        return Err(std::io::Error::last_os_error())
            .with_context(|| format!("reading inherited {env_name} status flags"));
    }
    if flags & libc::O_ACCMODE != libc::O_RDONLY {
        anyhow::bail!("{env_name} is not a pipe reader");
    }
    Ok(())
}

#[cfg(unix)]
fn set_close_on_exec(env_name: &'static str, fd: &OwnedFd) -> Result<()> {
    // SAFETY: fcntl only reads/updates flags on the owned descriptor.
    let flags = unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_GETFD) };
    if flags < 0 {
        return Err(std::io::Error::last_os_error())
            .with_context(|| format!("reading inherited {env_name} descriptor flags"));
    }
    // SAFETY: as above, update only FD_CLOEXEC.
    if unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_SETFD, flags | libc::FD_CLOEXEC) } < 0 {
        return Err(std::io::Error::last_os_error())
            .with_context(|| format!("setting close-on-exec on inherited {env_name}"));
    }
    Ok(())
}

#[cfg(unix)]
fn set_nonblocking(env_name: &'static str, fd: &OwnedFd) -> Result<()> {
    // SAFETY: fcntl only reads/updates flags on the owned descriptor.
    let flags = unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_GETFL) };
    if flags < 0 {
        return Err(std::io::Error::last_os_error())
            .with_context(|| format!("reading inherited {env_name} status flags"));
    }
    // SAFETY: as above, update only O_NONBLOCK.
    if unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_SETFL, flags | libc::O_NONBLOCK) } < 0 {
        return Err(std::io::Error::last_os_error())
            .with_context(|| format!("setting nonblocking on inherited {env_name}"));
    }
    Ok(())
}

/// Fixed connect bound for `connect_controller`: dead-peer detection for the worker
/// group's post-registration channels, which only dial a controller that has already
/// answered this process's `_hello`. Controller startup (a pod that starts before the
/// controller binds its listener) is absorbed by the fetch path's two-phase connect
/// phase (`AIPERF_DISTRIBUTED_CONNECT_TIMEOUT_SECS`), not by this bound.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(60);

/// One retry interval for `connect`.
const CONNECT_RETRY_INTERVAL: Duration = Duration::from_millis(200);

const HANDLER_READY_RETRY_INTERVAL: Duration = Duration::from_millis(10);

/// Controller identity returned by Velo's answered endpoint handshake.
#[derive(Clone)]
pub(crate) struct ConnectedController {
    peer: PeerInfo,
    pub(crate) startup: crate::distributed::startup::ConnectionStartup,
}

impl ConnectedController {
    pub(crate) fn peer(&self) -> &PeerInfo {
        &self.peer
    }
}

/// Absolute bound for one worker-group registration phase. The CONNECT phase
/// (endpoint resolution once, then the dial and `_hello` handshake retried
/// every 200ms) runs under the connect bound; the registration window
/// (handler readiness, the registration transaction, reply verification, and
/// one post-registration deadline check) opens only when `velo.connect`
/// returns — the answered `_hello` — so controller startup does not
/// consume the registration window. Dataset landing and
/// preflight run after that check, bounded by the controller's separate
/// preflight wait, not by this window.
#[derive(Clone, Copy)]
pub(crate) struct RegistrationDeadline(tokio::time::Instant);

impl RegistrationDeadline {
    pub(crate) fn after(duration: Duration) -> Self {
        Self(tokio::time::Instant::now() + duration)
    }

    pub(crate) fn instant(self) -> tokio::time::Instant {
        self.0
    }

    pub(crate) fn is_elapsed(self) -> bool {
        tokio::time::Instant::now() >= self.0
    }

    /// The registration window, opened at the answered `_hello` (env
    /// `AIPERF_DISTRIBUTED_REGISTER_TIMEOUT_SECS`, default 300 seconds).
    pub(crate) fn for_registration() -> Self {
        let seconds = std::env::var("AIPERF_DISTRIBUTED_REGISTER_TIMEOUT_SECS")
            .ok()
            .and_then(|value| value.parse::<u64>().ok())
            .unwrap_or(300);
        Self::after(Duration::from_secs(seconds))
    }

    /// The connect-phase bound (env `AIPERF_DISTRIBUTED_CONNECT_TIMEOUT_SECS`,
    /// default 300 seconds — parity with the registration default, so a dead
    /// or never-answering controller costs exactly the launch-anchored
    /// window; no new dead-controller failure latency by default). The phase retries the dial every 200ms against
    /// this bound, so a refused dial's `last connection error` suffix keeps
    /// the latest evidence while a hung `_hello` (a supervisor or pre-bound
    /// listener that accepts early) is cut by velo's handshake timeout per
    /// trial.
    pub(crate) fn for_connect_phase() -> Self {
        let seconds = std::env::var("AIPERF_DISTRIBUTED_CONNECT_TIMEOUT_SECS")
            .ok()
            .and_then(|value| value.parse::<u64>().ok())
            .unwrap_or(300);
        Self::after(Duration::from_secs(seconds))
    }
}

/// How the controller or a worker group binds its velo messaging transport.
pub enum BindSpec {
    /// Unix domain socket at this path (pure-local unix run without HTTP artifact
    /// shipping — the coordinate is then `uds://PATH`).
    #[cfg(unix)]
    UdsPath(PathBuf),
    /// TCP on an OS-assigned loopback port.
    TcpLoopback,
    /// TCP bound to a fixed address (including a worker group's IPv4 wildcard).
    TcpBind(SocketAddr),
    /// TCP over a caller-provided, already-bound listener — lets the caller read the
    /// OS-assigned port back (for the endpoint string) before handing it to velo.
    TcpListener(std::net::TcpListener),
}

/// Build a velo instance bound per `bind`. The distributed control plane is off the
/// per-request hot path, so a single messaging transport is sufficient.
pub async fn build_velo(bind: BindSpec) -> Result<Arc<Velo>> {
    build_velo_with_discovery(bind, None).await
}

/// Install the admitted-roster discovery source before starting the one host.
/// Workers bootstrap by endpoint and do not require a separate discovery table.
pub(crate) async fn build_velo_with_discovery(
    bind: BindSpec,
    discovery: Option<Arc<dyn velo_ext::PeerDiscovery>>,
) -> Result<Arc<Velo>> {
    let transport: Arc<dyn Transport> = match bind {
        #[cfg(unix)]
        BindSpec::UdsPath(path) => Arc::new(
            velo::transports::uds::UdsTransportBuilder::new()
                .socket_path(path)
                .build()
                .context("build uds transport")?,
        ),
        BindSpec::TcpLoopback => build_tcp_transport("127.0.0.1:0")?,
        BindSpec::TcpBind(addr) => build_tcp_transport(addr)?,
        BindSpec::TcpListener(listener) => {
            let mut builder = TcpTransportBuilder::new();
            if let Some(filter) = advertise_filter_for_wildcard_listener(&listener) {
                builder = builder.interface_filter(filter);
            }
            Arc::new(
                builder
                    .from_listener(listener)
                    .context("velo tcp from_listener")?
                    .build()
                    .context("build velo tcp transport")?,
            )
        }
    };
    // Application handlers admit peers before decoding. Bare rendezvous routes
    // and transparent pre-handler pulls would bypass that boundary, so every
    // TCP/UDS host uses eager frames with the transport's finite size ceiling.
    let mut builder = Velo::builder()
        .add_transport(transport)
        .install_rendezvous_handlers(false)
        .large_payload_staging(velo::TransparentStaging::Disabled);
    if let Some(discovery) = discovery {
        builder = builder.discovery(discovery);
    }
    builder.build().await.context("build velo instance")
}

fn build_tcp_transport(addr: impl std::net::ToSocketAddrs) -> Result<Arc<dyn Transport>> {
    let listener = std::net::TcpListener::bind(addr).context("bind velo tcp listener")?;
    Ok(Arc::new(
        TcpTransportBuilder::new()
            .from_listener(listener)
            .context("velo tcp from_listener")?
            .build()
            .context("build velo tcp transport")?,
    ))
}

/// Bind the Kubernetes controller or SLURM hub wildcard for its published hostname.
/// Inspect this socket's `IPV6_V6ONLY`, never a connection to a shared port. Keep
/// a v6-only listener only when Linux interface discovery establishes that no
/// non-loopback IPv4 address exists; discovery errors and other targets retain
/// the IPv4 fallback. This does not promise IPv4 loopback on an IPv6-only host.
///
/// Registered peers dial the controller's advertised endpoints after `_hello`.
/// The `TcpListener` arm therefore installs `advertise_filter_for_wildcard_listener`
/// to replace a dual-stack listener's loopback-only IPv6 advertisement with IPv4.
/// Usable IPv6 advertisements stay IPv6-only; mixed-family-only peers are not
/// supported by that single-destination policy. Worker and HTTP binds are separate.
/// A v6-only host with IPv4 addresses still falls back to IPv4: serving both
/// families there would require two listeners, which `BindSpec` cannot express.
pub(crate) fn bind_wildcard_listener(addr: SocketAddr) -> std::io::Result<std::net::TcpListener> {
    bind_wildcard_listener_with(
        addr,
        std::net::TcpListener::bind,
        std::net::TcpListener::bind,
        host_has_ipv4_address,
    )
}

/// Apply the hub family policy with a backlog set on the very first listen.
/// Windows does not guarantee that re-listening changes an existing backlog.
pub(crate) fn bind_wildcard_listener_with_backlog(
    addr: SocketAddr,
    backlog: i32,
) -> std::io::Result<std::net::TcpListener> {
    let bind = |address: SocketAddr| {
        let socket = socket2::Socket::new(
            socket2::Domain::for_address(address),
            socket2::Type::STREAM,
            Some(socket2::Protocol::TCP),
        )?;
        // Match std listener restart semantics on Unix; never enable Windows'
        // port-sharing interpretation of SO_REUSEADDR.
        #[cfg(unix)]
        socket.set_reuse_address(true)?;
        socket.bind(&address.into())?;
        socket.listen(backlog)?;
        Ok(socket.into())
    };
    bind_wildcard_listener_with(addr, bind, bind, host_has_ipv4_address)
}

fn bind_wildcard_listener_with(
    addr: SocketAddr,
    bind_ipv6: impl FnOnce(SocketAddr) -> std::io::Result<std::net::TcpListener>,
    bind_requested: impl FnOnce(SocketAddr) -> std::io::Result<std::net::TcpListener>,
    has_ipv4: impl FnOnce() -> bool,
) -> std::io::Result<std::net::TcpListener> {
    let mut candidate = None;
    let mut host_has_ipv4 = None;
    if addr.ip().is_unspecified() && addr.is_ipv4() {
        candidate = bind_ipv6(SocketAddr::from(([0_u16; 8], addr.port()))).ok();
        if let Some(listener) = candidate.take() {
            let dual_stack = listener_is_dual_stack(&listener);
            // Discovery is unnecessary for a socket already serving both families.
            host_has_ipv4 = (!dual_stack).then(has_ipv4);
            if dual_stack || host_has_ipv4 == Some(false) {
                tracing::info!(
                    bind = %listener.local_addr()?,
                    family = "ipv6",
                    dual_stack,
                    ?host_has_ipv4,
                    "bound published-hostname listener"
                );
                return Ok(listener);
            }
            candidate = Some(listener);
        }
    }
    // Keep a rejected v6-only candidate alive until the disjoint IPv4 bind succeeds.
    // There is no release/reacquire window on the candidate's port.
    let listener = bind_requested(addr)?;
    drop(candidate);
    tracing::info!(
        bind = %listener.local_addr()?,
        family = if addr.is_ipv4() { "ipv4" } else { "ipv6" },
        dual_stack = listener_is_dual_stack(&listener),
        ?host_has_ipv4,
        "bound published-hostname listener"
    );
    Ok(listener)
}

/// Inspect UP, non-loopback IPv4 addresses without velo's advertisement fallback
/// warning or per-interface NUMA sysfs reads. Errors conservatively preserve IPv4.
#[cfg(target_os = "linux")]
fn host_has_ipv4_address() -> bool {
    let mut addresses = std::ptr::null_mut();
    // SAFETY: getifaddrs initializes this out-pointer on success. The guard owns
    // the returned list until every borrowed entry has been inspected.
    if unsafe { libc::getifaddrs(&mut addresses) } != 0 {
        return true;
    }
    struct Addresses(*mut libc::ifaddrs);
    impl Drop for Addresses {
        fn drop(&mut self) {
            // SAFETY: this is the list returned by the successful getifaddrs call.
            unsafe { libc::freeifaddrs(self.0) };
        }
    }
    let _addresses = Addresses(addresses);
    let mut current = addresses;
    while !current.is_null() {
        // SAFETY: current is an entry in the live getifaddrs list.
        let entry = unsafe { &*current };
        if entry.ifa_flags & libc::IFF_UP as u32 != 0
            && entry.ifa_flags & libc::IFF_LOOPBACK as u32 == 0
            && !entry.ifa_addr.is_null()
            // SAFETY: getifaddrs supplies a valid sockaddr for this entry.
            && unsafe { (*entry.ifa_addr).sa_family as i32 } == libc::AF_INET
        {
            // SAFETY: AF_INET above establishes the sockaddr_in layout.
            let address = unsafe { &*entry.ifa_addr.cast::<libc::sockaddr_in>() };
            let ip = std::net::Ipv4Addr::from(address.sin_addr.s_addr.to_ne_bytes());
            if !ip.is_loopback() && !ip.is_unspecified() {
                return true;
            }
        }
        current = entry.ifa_next;
    }
    false
}

/// Interface discovery is not implemented here off Linux; preserve IPv4 peers.
#[cfg(not(target_os = "linux"))]
fn host_has_ipv4_address() -> bool {
    true
}

/// Canonical advertisements for a dual-stack wildcard listener.
///
/// Velo selects and caches ONE destination, not a fallback list. Keep usable
/// IPv6 advertisements IPv6-only: adding IPv4 could replace a working IPv6
/// route with an unreachable management address. Only replace the IPv6
/// loopback-only default with IPv4 when no non-loopback IPv6 address exists.
fn advertise_filter_for_wildcard_listener(
    listener: &std::net::TcpListener,
) -> Option<velo::transports::InterfaceFilter> {
    use velo::transports::InterfaceFilter;
    use velo::transports::utils::interfaces::resolve_advertise_endpoints;

    let address = listener.local_addr().ok()?;
    if !address.ip().is_unspecified() || !listener_is_dual_stack(listener) {
        return None;
    }
    let ipv6 = resolve_advertise_endpoints(address, &InterfaceFilter::All).ok()?;
    let mut endpoints = canonical_listener_endpoints(ipv6, vec![]);
    // A usable IPv6 advertisement wins by policy. Do not discover IPv4 only to
    // discard it (and emit velo's loopback-fallback warning on IPv6-only hosts).
    if endpoints.is_empty() {
        let ipv4 = resolve_advertise_endpoints(
            SocketAddr::from(([0, 0, 0, 0], address.port())),
            &InterfaceFilter::All,
        )
        .unwrap_or_default();
        endpoints = canonical_listener_endpoints(vec![], ipv4);
    }
    (!endpoints.is_empty()).then_some(InterfaceFilter::Explicit(endpoints))
}

fn canonical_listener_endpoints(
    ipv6: Vec<velo::transports::InterfaceEndpoint>,
    ipv4: Vec<velo::transports::InterfaceEndpoint>,
) -> Vec<velo::transports::InterfaceEndpoint> {
    use std::net::IpAddr;

    // Sort every routing/serialized field before deduplication. Numeric IP order
    // avoids textual IPv6 spelling affecting either routing or duplicate choice.
    let canonicalize = |endpoints: Vec<velo::transports::InterfaceEndpoint>| {
        let mut endpoints: Vec<_> = endpoints
            .into_iter()
            .filter_map(|mut endpoint| {
                let ip = endpoint.ip.parse::<IpAddr>().ok()?;
                if ip.is_loopback() || ip.is_unspecified() {
                    return None;
                }
                if let IpAddr::V6(ip) = ip
                    && (ip.segments()[0] & 0xffc0) == 0xfe80
                {
                    return None;
                }
                endpoint.ip = ip.to_string();
                Some((ip, endpoint))
            })
            .collect();
        endpoints.sort_by(|(a_ip, a), (b_ip, b)| {
            (a_ip, a.port, a.prefix_len, &a.name, a.numa_node).cmp(&(
                b_ip,
                b.port,
                b.prefix_len,
                &b.name,
                b.numa_node,
            ))
        });
        endpoints.dedup_by(|a, b| a.0 == b.0 && a.1.port == b.1.port);
        endpoints
            .into_iter()
            .map(|(_, endpoint)| endpoint)
            .collect::<Vec<_>>()
    };
    let ipv6 = canonicalize(ipv6);
    if ipv6.is_empty() {
        canonicalize(ipv4)
    } else {
        ipv6
    }
}

/// Inspect this socket, not another listener that happens to share its port.
pub(crate) fn listener_is_dual_stack(listener: &std::net::TcpListener) -> bool {
    listener.local_addr().is_ok_and(|address| address.is_ipv6())
        && socket2::SockRef::from(listener)
            .only_v6()
            .is_ok_and(|only_v6| !only_v6)
}

/// Parse a controller endpoint coordinate into a velo [`Endpoint`]: `tcp://HOST:PORT`
/// or `uds://PATH` (unix, pure-local).
async fn parse_endpoint_until(
    coordinate: &str,
    deadline: RegistrationDeadline,
) -> Result<Endpoint, WorkerGroupTransportError> {
    if let Some(addr) = coordinate.strip_prefix("tcp://") {
        if deadline.is_elapsed() {
            return Err(connection_deadline_error(None));
        }
        return resolve_tcp_endpoint_until(deadline, || async move {
            tokio::net::lookup_host(addr)
                .await
                .map(|mut addresses| addresses.next())
        })
        .await;
    }
    if let Some(path) = coordinate.strip_prefix("uds://") {
        #[cfg(unix)]
        {
            return Ok(Endpoint::Uds(PathBuf::from(path)));
        }
        #[cfg(not(unix))]
        {
            let _ = path;
            return Err(WorkerGroupTransportError::Io(
                "uds controller endpoints are unix-only".to_owned(),
            ));
        }
    }
    Err(WorkerGroupTransportError::Io(
        "unrecognized controller endpoint; expected tcp://HOST:PORT or uds://PATH".to_owned(),
    ))
}

async fn resolve_tcp_endpoint_until<R, F>(
    deadline: RegistrationDeadline,
    mut resolve: R,
) -> Result<Endpoint, WorkerGroupTransportError>
where
    R: FnMut() -> F,
    F: std::future::Future<Output = std::io::Result<Option<SocketAddr>>>,
{
    let mut last_error = None;
    loop {
        if deadline.is_elapsed() {
            return Err(connection_deadline_error(last_error.as_deref()));
        }
        match tokio::time::timeout_at(deadline.instant(), resolve()).await {
            Ok(Ok(Some(socket))) => return Ok(Endpoint::Tcp(socket)),
            Ok(Ok(None)) => {
                last_error = Some("controller endpoint resolved to no addresses".to_owned());
            }
            Ok(Err(error)) if error.kind() == std::io::ErrorKind::InvalidInput => {
                return Err(WorkerGroupTransportError::Io(
                    "invalid TCP controller endpoint; expected HOST:PORT".to_owned(),
                ));
            }
            Ok(Err(error)) => {
                last_error = Some(aiperf_core::model::exchange::redact::redact_error_detail(
                    &error.to_string(),
                ));
            }
            Err(_) => return Err(connection_deadline_error(last_error.as_deref())),
        }
        if tokio::time::timeout_at(
            deadline.instant(),
            tokio::time::sleep(CONNECT_RETRY_INTERVAL),
        )
        .await
        .is_err()
        {
            return Err(connection_deadline_error(last_error.as_deref()));
        }
    }
}

fn connection_deadline_error(last_error: Option<&str>) -> WorkerGroupTransportError {
    match last_error {
        Some(error) => WorkerGroupTransportError::Io(format!(
            "controller connection deadline elapsed; last connection error: {error}"
        )),
        None => WorkerGroupTransportError::Io("controller connection deadline elapsed".to_owned()),
    }
}

/// Connect to the controller at `coordinate`, retrying until it is reachable or
/// `CONNECT_TIMEOUT` elapses, and return its `PeerInfo`. Wraps `velo.connect`.
///
/// The fixed 60 s bound is dead-peer detection, not startup absorption. The
/// worker registration path uses the two-phase env scheme
/// (`connect_controller_until` with `RegistrationDeadline::for_connect_phase`)
/// because the controller's startup consumed its launch-anchored window
/// Every production caller of this helper connects only after that
/// path has completed: `execute_mode` runs `fetch_worker_group_run` to a
/// finished registration before any post-registration channel connects — the
/// control receiver, artifact and report shipping, the finalize signal, and
/// the other in-run channels (dataset fan-out, the phase hooks, the credit
/// lane, the live-snapshot channel) — so the controller has already answered
/// this process's `_hello`. The hub discovery caller is test-only.
pub async fn connect_controller(velo: &Velo, coordinate: &str) -> Result<PeerInfo> {
    connect_controller_until(
        velo,
        coordinate,
        RegistrationDeadline::after(CONNECT_TIMEOUT),
    )
    .await
    .map(|controller| controller.peer)
    .map_err(anyhow::Error::new)
}

/// Connect to one resolved controller address before the connect-phase
/// deadline; the returned [`ConnectedController`] is the first fully advertised
/// `_hello` the caller's registration window then anchors on.
pub(crate) async fn connect_controller_until(
    velo: &Velo,
    coordinate: &str,
    deadline: RegistrationDeadline,
) -> Result<ConnectedController, WorkerGroupTransportError> {
    let started = std::time::Instant::now();
    let endpoint = parse_endpoint_until(coordinate, deadline).await?;
    let resolve_ns = coordinate
        .starts_with("tcp://")
        .then(|| crate::distributed::startup::elapsed_ns(started));
    let mut controller =
        connect_complete_controller_until(velo, deadline, || velo.connect(endpoint.clone()))
            .await?;
    controller.startup.resolve_ns = resolve_ns;
    Ok(controller)
}

async fn connect_complete_controller_until<C, F>(
    velo: &Velo,
    deadline: RegistrationDeadline,
    mut handshake: C,
) -> Result<ConnectedController, WorkerGroupTransportError>
where
    C: FnMut() -> F,
    F: std::future::Future<Output = anyhow::Result<PeerInfo>>,
{
    let started = std::time::Instant::now();
    let mut last_error = None;
    loop {
        if deadline.is_elapsed() {
            return Err(connection_deadline_error(last_error.as_deref()));
        }
        match tokio::time::timeout_at(deadline.instant(), handshake()).await {
            Ok(Ok(peer)) => {
                // All AIPerf hosts use Velo's per-stream TCP listener. `_hello`
                // can answer before Velo publishes its merged descriptor; do not
                // pin those provisional bytes into the authenticated binding.
                let complete = peer
                    .worker_address()
                    .get_entry(TCP_STREAM_KEY)
                    .map_err(|_| {
                        WorkerGroupTransportError::Io("invalid controller descriptor".into())
                    })?
                    .is_some();
                if complete {
                    return Ok(ConnectedController {
                        peer,
                        startup: crate::distributed::startup::ConnectionStartup {
                            resolve_ns: None,
                            hello_ns: Some(crate::distributed::startup::elapsed_ns(started)),
                        },
                    });
                }
                tracing::debug!(peer = %peer.instance_id(), "discarding provisional controller descriptor before admission");
                velo.unregister_peer(peer.instance_id());
                last_error = Some("controller descriptor is not fully advertised".into());
            }
            Ok(Err(error)) => last_error = Some(error.to_string()),
            Err(_) => {
                return Err(connection_deadline_error(last_error.as_deref()));
            }
        }
        if tokio::time::timeout_at(
            deadline.instant(),
            tokio::time::sleep(CONNECT_RETRY_INTERVAL),
        )
        .await
        .is_err()
        {
            return Err(connection_deadline_error(last_error.as_deref()));
        }
    }
}

/// Wait for a named controller handler using Velo's typed handler inventory.
pub(crate) async fn await_handler_until(
    velo: &Velo,
    controller: &ConnectedController,
    handler: &'static str,
    deadline: RegistrationDeadline,
    refresh_attempts: &mut u64,
    refresh_ns: &mut Option<u64>,
) -> Result<(), WorkerGroupTransportError> {
    if tokio::time::Instant::now() >= deadline.instant() {
        return Err(WorkerGroupTransportError::ReadinessTimeout { handler });
    }
    // A handler persists for its peer instance; cached presence needs no hello.
    let handlers = tokio::time::timeout_at(
        deadline.instant(),
        velo.available_handlers(controller.peer.instance_id()),
    )
    .await
    .map_err(|_| WorkerGroupTransportError::ReadinessTimeout { handler })?
    .map_err(|error| WorkerGroupTransportError::Io(error.to_string()))?;
    if handlers.iter().any(|candidate| candidate == handler) {
        return Ok(());
    }
    loop {
        *refresh_attempts = refresh_attempts.saturating_add(1);
        let started = std::time::Instant::now();
        let refreshed = tokio::time::timeout_at(
            deadline.instant(),
            velo.refresh_handlers(controller.peer.instance_id()),
        )
        .await;
        *refresh_ns = Some(
            refresh_ns
                .unwrap_or(0)
                .saturating_add(crate::distributed::startup::elapsed_ns(started)),
        );
        refreshed
            .map_err(|_| WorkerGroupTransportError::ReadinessTimeout { handler })?
            .map_err(|error| WorkerGroupTransportError::Io(error.to_string()))?;
        let handlers = tokio::time::timeout_at(
            deadline.instant(),
            velo.available_handlers(controller.peer.instance_id()),
        )
        .await
        .map_err(|_| WorkerGroupTransportError::ReadinessTimeout { handler })?
        .map_err(|error| WorkerGroupTransportError::Io(error.to_string()))?;
        if handlers.iter().any(|candidate| candidate == handler) {
            return Ok(());
        }
        tokio::time::timeout_at(
            deadline.instant(),
            tokio::time::sleep(HANDLER_READY_RETRY_INTERVAL),
        )
        .await
        .map_err(|_| WorkerGroupTransportError::ReadinessTimeout { handler })?;
    }
}

/// Opaque access to the actual bounded connect/readiness path for socket proofs.
#[cfg(feature = "test-util")]
#[doc(hidden)]
pub mod probe {
    use super::*;

    /// One production absolute registration deadline, with no test-side timer.
    #[derive(Clone, Copy)]
    pub struct RegistrationDeadline(pub(crate) super::RegistrationDeadline);

    impl RegistrationDeadline {
        /// Anchor the same absolute deadline used by the production connection path.
        pub fn after(duration: Duration) -> Self {
            Self(super::RegistrationDeadline::after(duration))
        }

        /// Anchor the production registration window, including its existing environment policy.
        pub fn for_registration() -> Self {
            Self(super::RegistrationDeadline::for_registration())
        }

        /// Observe the production absolute bound for authored integration retries.
        pub fn instant(self) -> tokio::time::Instant {
            self.0.instant()
        }

        /// Observe expiry on the production bound without resetting its origin.
        pub fn is_elapsed(self) -> bool {
            self.0.is_elapsed()
        }
    }

    /// Answered controller identity from the real endpoint handshake.
    pub struct ConnectedController(pub(crate) super::ConnectedController);

    impl ConnectedController {
        /// Observe the actual answered peer, not a synthesized registration identity.
        pub fn peer(&self) -> &PeerInfo {
            self.0.peer()
        }
    }

    /// Consume the inherited descriptor through the production reader validation boundary.
    #[cfg(unix)]
    pub fn take_inherited_pipe_reader(env_name: &'static str) -> Result<Option<std::fs::File>> {
        super::take_inherited_pipe_reader(env_name)
    }

    /// Connect through the production dial, handshake and original absolute bound.
    pub async fn connect_controller_until(
        velo: &Velo,
        coordinate: &str,
        deadline: RegistrationDeadline,
    ) -> Result<ConnectedController, WorkerGroupTransportError> {
        super::connect_controller_until(velo, coordinate, deadline.0)
            .await
            .map(ConnectedController)
    }

    /// Await real typed handler readiness while retaining production refresh diagnostics.
    pub async fn await_handler_until(
        velo: &Velo,
        connected: &ConnectedController,
        handler: &'static str,
        deadline: RegistrationDeadline,
        refresh_attempts: &mut u64,
        refresh_ns: &mut Option<u64>,
    ) -> Result<(), WorkerGroupTransportError> {
        super::await_handler_until(
            velo,
            &connected.0,
            handler,
            deadline.0,
            refresh_attempts,
            refresh_ns,
        )
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn artifact_backlog_listener_keeps_unix_restart_semantics() {
        let listener =
            bind_wildcard_listener_with_backlog("127.0.0.1:0".parse().unwrap(), 1024).unwrap();
        assert!(socket2::SockRef::from(&listener).reuse_address().unwrap());
    }

    mod bootstrap_descriptor;

    fn advertised_endpoint(ip: &str, name: &str) -> velo::transports::InterfaceEndpoint {
        velo::transports::InterfaceEndpoint {
            name: name.into(),
            ip: ip.into(),
            port: 9500,
            prefix_len: if ip.contains(':') { 64 } else { 24 },
            numa_node: None,
        }
    }

    #[test]
    fn advertisement_preserves_ipv6_destination_instead_of_adding_ipv4() {
        use velo::transports::utils::interfaces::select_best_endpoint;

        let ipv6 = advertised_endpoint("2001:db8::1", "eth0");
        let management = advertised_endpoint("192.0.2.1", "management");
        let endpoints = canonical_listener_endpoints(vec![ipv6.clone()], vec![management.clone()]);
        assert_eq!(endpoints, vec![ipv6.clone()]);
        // A peer with no matching subnet must retain the IPv6 destination.
        assert_eq!(
            select_best_endpoint(&endpoints, &[], None),
            ipv6.socket_addr()
        );
        // Even a matching management subnet must not redirect IPv6 traffic.
        assert_eq!(
            select_best_endpoint(&endpoints, &[management], None),
            ipv6.socket_addr()
        );
    }

    #[test]
    fn advertisement_order_and_duplicate_metadata_are_canonical() {
        let high = advertised_endpoint("2001:db8::10", "z");
        let low = advertised_endpoint("2001:db8::2", "z");
        let duplicate = advertised_endpoint("2001:0db8:0:0:0:0:0:2", "a");
        let expected = vec![advertised_endpoint("2001:db8::2", "a"), high.clone()];
        for input in [
            vec![high.clone(), low.clone(), duplicate.clone()],
            vec![duplicate.clone(), high.clone(), low.clone()],
            vec![low, duplicate, high],
        ] {
            assert_eq!(canonical_listener_endpoints(input, vec![]), expected);
        }
        let ipv4_low = advertised_endpoint("192.0.2.2", "a");
        let ipv4_high = advertised_endpoint("192.0.2.10", "b");
        assert_eq!(
            canonical_listener_endpoints(
                vec![
                    advertised_endpoint("::1", "lo"),
                    advertised_endpoint("fe80::1", "eth0")
                ],
                vec![ipv4_high.clone(), ipv4_low.clone(), ipv4_low.clone()],
            ),
            vec![ipv4_low, ipv4_high]
        );
    }

    #[test]
    fn dual_stack_classification_uses_the_supplied_listener() {
        use socket2::{Domain, Protocol, Socket, Type};

        let socket = match Socket::new(Domain::IPV6, Type::STREAM, Some(Protocol::TCP)) {
            Ok(socket) => socket,
            Err(error) => {
                eprintln!("SKIPPED: IPv6 socket unavailable: {error}");
                return;
            }
        };
        socket.set_only_v6(true).expect("set IPV6_V6ONLY");
        socket
            .bind(&SocketAddr::from(([0_u16; 8], 0)).into())
            .expect("bind IPv6");
        socket.listen(16).expect("listen IPv6");
        let listener: std::net::TcpListener = socket.into();
        let port = listener.local_addr().expect("local address").port();
        let independent_ipv4 =
            std::net::TcpListener::bind(std::net::SocketAddr::from(([127, 0, 0, 1], port)))
                .expect("independent IPv4 listener on same port");
        let _connection = std::net::TcpStream::connect(independent_ipv4.local_addr().unwrap())
            .expect("a plain connect probe would succeed");
        assert!(!listener_is_dual_stack(&listener));
        assert!(!listener_is_dual_stack(&independent_ipv4));
        assert!(advertise_filter_for_wildcard_listener(&listener).is_none());

        let socket = Socket::new(Domain::IPV6, Type::STREAM, Some(Protocol::TCP)).unwrap();
        socket.set_only_v6(false).expect("enable dual stack");
        socket
            .bind(&SocketAddr::from(([0_u16; 8], 0)).into())
            .unwrap();
        socket.listen(16).unwrap();
        assert!(listener_is_dual_stack(&socket.into()));
    }

    #[cfg(unix)]
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::sync::{Mutex, OnceLock};

    static INHERITED_DESCRIPTOR_ENV_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

    fn inherited_descriptor_env_lock() -> std::sync::MutexGuard<'static, ()> {
        INHERITED_DESCRIPTOR_ENV_LOCK
            .get_or_init(|| Mutex::new(()))
            .lock()
            .expect("inherited descriptor environment lock")
    }

    #[cfg(unix)]
    fn cloexec_pipe() -> std::io::Result<[i32; 2]> {
        let mut fds = [0; 2];
        #[cfg(target_os = "linux")]
        let result = unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) };
        #[cfg(not(target_os = "linux"))]
        let result = unsafe { libc::pipe(fds.as_mut_ptr()) };
        if result == -1 {
            return Err(std::io::Error::last_os_error());
        }

        #[cfg(not(target_os = "linux"))]
        for fd in fds {
            if unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) } == -1 {
                let error = std::io::Error::last_os_error();
                for owned_fd in fds {
                    unsafe {
                        libc::close(owned_fd);
                    }
                }
                return Err(error);
            }
        }

        Ok(fds)
    }

    #[cfg(unix)]
    #[test]
    fn inherited_listener_is_one_shot_stream_listener_with_close_on_exec() {
        let _guard = inherited_descriptor_env_lock();
        let source = std::net::TcpListener::bind("127.0.0.1:0").expect("listener");
        // SAFETY: the duplicate is transferred to the one-shot test environment.
        let duplicate = unsafe { libc::dup(source.as_raw_fd()) };
        assert!(duplicate >= 0, "duplicate listener");
        unsafe { std::env::set_var("AIPERF_TEST_INHERITED_LISTENER", duplicate.to_string()) };
        let listener = take_inherited_tcp_listener("AIPERF_TEST_INHERITED_LISTENER")
            .expect("consume listener")
            .expect("listener supplied");
        assert!(std::env::var_os("AIPERF_TEST_INHERITED_LISTENER").is_none());
        assert!(
            take_inherited_tcp_listener("AIPERF_TEST_INHERITED_LISTENER")
                .expect("second consumption")
                .is_none()
        );
        // SAFETY: fcntl only reads the returned listener's descriptor flags.
        let flags = unsafe { libc::fcntl(listener.as_raw_fd(), libc::F_GETFD) };
        assert_ne!(flags & libc::FD_CLOEXEC, 0);
        assert!(listener.local_addr().is_ok());
    }

    #[cfg(unix)]
    #[test]
    fn inherited_listener_rejects_non_socket_descriptor_and_clears_env() {
        let _guard = inherited_descriptor_env_lock();
        let fds = cloexec_pipe().expect("create non-socket descriptor fixture");
        unsafe { std::env::set_var("AIPERF_TEST_INHERITED_LISTENER", fds[0].to_string()) };
        let error = take_inherited_tcp_listener("AIPERF_TEST_INHERITED_LISTENER")
            .expect_err("pipe must not be accepted as listener");
        assert!(error.to_string().contains("TCP stream listener"));
        assert!(std::env::var_os("AIPERF_TEST_INHERITED_LISTENER").is_none());
        // Prevalidation borrows rejected descriptors; the launcher retains ownership.
        unsafe {
            libc::close(fds[0]);
            libc::close(fds[1]);
        }
    }

    #[cfg(unix)]
    #[test]
    fn rejected_reused_fd_does_not_close_the_replacement() {
        let _guard = inherited_descriptor_env_lock();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let replacement_source = std::fs::File::open("/dev/null").unwrap();
        let minimum_target = replacement_source.as_raw_fd().saturating_add(1).max(64);
        let stale =
            unsafe { libc::fcntl(listener.as_raw_fd(), libc::F_DUPFD_CLOEXEC, minimum_target) };
        assert!(stale >= 64, "create deterministic stale descriptor slot");
        assert_ne!(stale, replacement_source.as_raw_fd());
        assert!(
            unsafe { libc::fcntl(stale, libc::F_GETFD) } >= 0,
            "the target slot must remain owned until atomic replacement"
        );
        assert_eq!(
            unsafe { libc::dup2(replacement_source.as_raw_fd(), stale) },
            stale,
            "install deterministic replacement descriptor"
        );
        let replacement = unsafe { OwnedFd::from_raw_fd(stale) };
        unsafe { std::env::set_var("AIPERF_TEST_INHERITED_LISTENER", stale.to_string()) };
        assert!(take_inherited_tcp_listener("AIPERF_TEST_INHERITED_LISTENER").is_err());
        assert!(
            unsafe { libc::fcntl(replacement.as_raw_fd(), libc::F_GETFD) } >= 0,
            "rejected stale fd must not close replacement"
        );
    }

    // Catches DNS resolution happening before the caller's connect-phase deadline.
    #[tokio::test]
    async fn expired_connect_deadline_prevents_tcp_resolution() {
        let worker_group = build_velo(BindSpec::TcpLoopback)
            .await
            .expect("worker group velo");
        let error = match connect_controller_until(
            &worker_group,
            "tcp://not a socket address",
            RegistrationDeadline::after(Duration::ZERO),
        )
        .await
        {
            Ok(_) => panic!("an expired deadline must prevent resolution"),
            Err(error) => error,
        };

        assert_eq!(
            error,
            WorkerGroupTransportError::Io("controller connection deadline elapsed".to_owned())
        );
    }

    // The connect-phase bound reads ONLY AIPERF_DISTRIBUTED_CONNECT_TIMEOUT_SECS
    // and the registration window ONLY AIPERF_DISTRIBUTED_REGISTER_TIMEOUT_SECS
    // (phase split). This pins the CROSS-READ (each constructor to
    // its own env, values far apart so a mix-up is unambiguous) AND the
    // unset-CONNECT expectation (no fallback to the registration value: the
    // default is 300s). The full no-fallback guard is covered by the distributed end-to-end suite.
    #[tokio::test(start_paused = true)]
    async fn connect_and_registration_deadlines_read_only_their_own_env() {
        use crate::distributed::env_guard::EnvVarRestore;
        let _environment = inherited_descriptor_env_lock();
        let _connect = EnvVarRestore::set("AIPERF_DISTRIBUTED_CONNECT_TIMEOUT_SECS", "17");
        let _register = EnvVarRestore::set("AIPERF_DISTRIBUTED_REGISTER_TIMEOUT_SECS", "933");
        let timeline = crate::distributed::paused_clock::PausedClock::new();
        let start = timeline.epoch();
        let connect_span = RegistrationDeadline::for_connect_phase().instant() - start;
        let registration_span = RegistrationDeadline::for_registration().instant() - start;
        assert!(
            Duration::from_secs(17) <= connect_span && connect_span <= Duration::from_secs(18),
            "connect reads the connect env: {connect_span:?}"
        );
        assert!(
            Duration::from_secs(933) <= registration_span
                && registration_span <= Duration::from_secs(934),
            "registration reads the registration env: {registration_span:?}"
        );
        // Unset CONNECT must yield the 300s default, never a fallback to
        // REGISTER's value (Q6).
        let _connect_cleared = EnvVarRestore::unset("AIPERF_DISTRIBUTED_CONNECT_TIMEOUT_SECS");
        let defaulted = RegistrationDeadline::for_connect_phase().instant() - timeline.epoch();
        assert!(
            defaulted > Duration::from_secs(299) && defaulted <= Duration::from_secs(300),
            "unset CONNECT must default to 300s, never fall back to REGISTER: {defaulted:?}"
        );
        let _remote_budget = EnvVarRestore::set("AIPERF_DISTRIBUTED_CONNECT_TIMEOUT_SECS", "3900");
        let extended = RegistrationDeadline::for_connect_phase().instant() - timeline.epoch();
        assert!(
            extended > Duration::from_secs(3600) && extended <= Duration::from_secs(3900),
            "remote-dataset CONNECT budget must exceed the original 300s ceiling: {extended:?}"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn controller_dns_retries_until_the_endpoint_is_published() {
        let attempts = std::cell::Cell::new(0);
        let socket = "127.0.0.1:9500".parse().unwrap();
        let deadline = RegistrationDeadline::after(Duration::from_secs(1));
        let endpoint = resolve_tcp_endpoint_until(deadline, || {
            let attempt = attempts.get();
            attempts.set(attempt + 1);
            std::future::ready(if attempt < 2 {
                Err(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    "controller DNS not published yet",
                ))
            } else {
                Ok(Some(socket))
            })
        })
        .await
        .expect("DNS becomes available within the original connect budget");
        assert!(matches!(endpoint, Endpoint::Tcp(address) if address == socket));
        assert_eq!(attempts.get(), 3);
        assert!(!deadline.is_elapsed());
    }

    #[tokio::test(start_paused = true)]
    async fn controller_dns_failure_keeps_the_original_deadline_and_last_error() {
        let timeline = crate::distributed::paused_clock::PausedClock::new();
        let budget = Duration::from_millis(450);
        let error = resolve_tcp_endpoint_until(RegistrationDeadline::after(budget), || {
            std::future::ready(Err(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "controller DNS not published yet",
            )))
        })
        .await
        .expect_err("permanent DNS failure must expire");
        assert_eq!(timeline.elapsed(), budget);
        assert!(error.to_string().contains("connection deadline elapsed"));
        assert!(
            error
                .to_string()
                .contains("controller DNS not published yet")
        );
    }

    #[tokio::test(start_paused = true)]
    async fn controller_dns_rejects_invalid_coordinates_without_retry() {
        let timeline = crate::distributed::paused_clock::PausedClock::new();
        let attempts = std::cell::Cell::new(0);
        let error = resolve_tcp_endpoint_until(
            RegistrationDeadline::after(Duration::from_secs(300)),
            || {
                attempts.set(attempts.get() + 1);
                std::future::ready(Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "invalid coordinate",
                )))
            },
        )
        .await
        .expect_err("invalid syntax must not consume the startup budget");
        assert!(error.to_string().contains("expected HOST:PORT"));
        assert_eq!(attempts.get(), 1);
        assert_eq!(timeline.elapsed(), Duration::ZERO);
    }

    #[tokio::test]
    async fn parse_recognizes_tcp_and_uds_endpoints() {
        let deadline = RegistrationDeadline::after(Duration::from_secs(1));
        assert!(matches!(
            parse_endpoint_until("tcp://127.0.0.1:9500", deadline)
                .await
                .unwrap(),
            Endpoint::Tcp(_)
        ));
        assert!(parse_endpoint_until("http://nope", deadline).await.is_err());
        assert!(
            parse_endpoint_until("tcp://not-an-addr", deadline)
                .await
                .is_err()
        );
        // `localhost` stands in for the DNS name supplied by Kubernetes.
        assert!(matches!(
            parse_endpoint_until("tcp://localhost:9500", deadline)
                .await
                .unwrap(),
            Endpoint::Tcp(_)
        ));
        #[cfg(unix)]
        assert!(matches!(
            parse_endpoint_until("uds:///tmp/controller.sock", deadline)
                .await
                .unwrap(),
            Endpoint::Uds(_)
        ));
    }

    /// Inspect an independent listener, not a connection to a shared port.
    fn host_ipv6_wildcard_is_dual_stack() -> bool {
        std::net::TcpListener::bind(SocketAddr::from(([0_u16; 8], 0)))
            .is_ok_and(|listener| listener_is_dual_stack(&listener))
    }

    /// Whether `::1` is assigned on this host, so an IPv6 loopback peer can
    /// actually reach a dual-stack listener.
    fn ipv6_loopback_is_assigned() -> bool {
        std::net::TcpListener::bind(SocketAddr::from(([0_u16, 0, 0, 0, 0, 0, 0, 1], 0))).is_ok()
    }

    /// Exercise real v6-only sockets independent of the host's default setting.
    /// A squatter answering IPv4 must not classify our socket as dual-stack.
    #[test]
    fn wildcard_binding_inspects_its_socket_and_keeps_ipv6_only_without_ipv4() {
        use socket2::{Domain, Protocol, Socket, Type};

        let socket = match Socket::new(Domain::IPV6, Type::STREAM, Some(Protocol::TCP)) {
            Ok(socket) => socket,
            Err(error) => {
                eprintln!("SKIPPED: IPv6 socket unavailable: {error}");
                return;
            }
        };
        socket.set_only_v6(true).unwrap();
        socket
            .bind(&SocketAddr::from(([0_u16; 8], 0)).into())
            .unwrap();
        socket.listen(16).unwrap();
        let candidate: std::net::TcpListener = socket.into();
        let port = candidate.local_addr().unwrap().port();
        let squatter = std::net::TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], port)))
            .expect("IPv4 squatter on the v6-only port");
        let error = bind_wildcard_listener_with(
            SocketAddr::from(([0, 0, 0, 0], port)),
            |_| Ok(candidate),
            std::net::TcpListener::bind,
            || true,
        )
        .expect_err("a squatter must make the IPv4 fallback fail, not accept v6-only");
        assert_eq!(error.kind(), std::io::ErrorKind::AddrInUse);
        drop(squatter);

        let socket = Socket::new(Domain::IPV6, Type::STREAM, Some(Protocol::TCP)).unwrap();
        socket.set_only_v6(true).unwrap();
        socket
            .bind(&SocketAddr::from(([0_u16; 8], 0)).into())
            .unwrap();
        socket.listen(16).unwrap();
        let candidate: std::net::TcpListener = socket.into();
        let bound = candidate.local_addr().unwrap();
        let listener = bind_wildcard_listener_with(
            SocketAddr::from(([0, 0, 0, 0], bound.port())),
            |_| Ok(candidate),
            std::net::TcpListener::bind,
            || false,
        )
        .expect("retain IPv6-only on a host without non-loopback IPv4");
        assert_eq!(listener.local_addr().unwrap(), bound);
        assert!(!listener_is_dual_stack(&listener));
    }

    #[test]
    fn dual_stack_binding_does_not_discover_ipv4_interfaces() {
        use socket2::{Domain, Protocol, Socket, Type};

        let socket = match Socket::new(Domain::IPV6, Type::STREAM, Some(Protocol::TCP)) {
            Ok(socket) => socket,
            Err(error) => {
                eprintln!("SKIPPED: IPv6 socket unavailable: {error}");
                return;
            }
        };
        if let Err(error) = socket.set_only_v6(false) {
            eprintln!("SKIPPED: dual-stack sockets unavailable: {error}");
            return;
        }
        socket
            .bind(&SocketAddr::from(([0_u16; 8], 0)).into())
            .unwrap();
        socket.listen(16).unwrap();
        let candidate: std::net::TcpListener = socket.into();
        let listener = bind_wildcard_listener_with(
            SocketAddr::from(([0, 0, 0, 0], 0)),
            |_| Ok(candidate),
            std::net::TcpListener::bind,
            || panic!("dual-stack binding must not enumerate interfaces"),
        )
        .unwrap();
        assert!(listener_is_dual_stack(&listener));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn ipv4_presence_matches_velo_interface_discovery() {
        use velo::transports::InterfaceFilter;
        use velo::transports::utils::interfaces::resolve_advertise_endpoints;

        // The resolver is an independent oracle here, not the production probe:
        // only this test may emit its loopback-fallback warning on IPv6-only hosts.
        let expected =
            resolve_advertise_endpoints(SocketAddr::from(([0, 0, 0, 0], 0)), &InterfaceFilter::All)
                .map(|endpoints| {
                    endpoints.iter().any(|endpoint| {
                        endpoint.socket_addr().is_some_and(|address| {
                            address.is_ipv4()
                                && !address.ip().is_loopback()
                                && !address.ip().is_unspecified()
                        })
                    })
                })
                .unwrap_or(true);
        assert_eq!(host_has_ipv4_address(), expected);
    }

    #[test]
    fn wildcard_binding_falls_back_when_ipv6_is_unavailable() {
        let listener = bind_wildcard_listener_with(
            SocketAddr::from(([0, 0, 0, 0], 0)),
            |_| Err(std::io::Error::other("IPv6 unavailable")),
            std::net::TcpListener::bind,
            || panic!("no IPv6 candidate needs no interface discovery"),
        )
        .unwrap();
        assert!(listener.local_addr().unwrap().is_ipv4());
    }

    /// The `0.0.0.0` wildcard the cross-host controller binds is IPv4-only,
    /// while the operator publishes a **DNS name** for it. On a host whose IPv6
    /// wildcard accepts IPv4 peers the bind must therefore produce a dual-stack
    /// listener, so the family that name resolves to first is actually served.
    ///
    /// The capability probes are independent of the code under test, and each
    /// assertion is gated on the capability it needs: assertion 2 needs only a
    /// dual-stack `[::]`, assertion 3 also needs an assigned `::1`. On macOS and
    /// Windows, where `IPV6_V6ONLY` defaults on, the widening is not exercised
    /// and the test says so instead of passing silently.
    #[test]
    fn an_all_interfaces_bind_serves_every_family_the_published_name_resolves_to() {
        let listener = bind_wildcard_listener(SocketAddr::from(([0, 0, 0, 0], 0)))
            .expect("bind all interfaces");
        let bound = listener.local_addr().expect("local_addr");

        // 1. The fallback guarantee: when this host has an IPv4 address, an IPv4
        //    loopback peer always connects. A host with no IPv4 address at all is
        //    the IPv6-only case, where the v6-only listener is kept on purpose
        //    and there is no IPv4 peer to serve.
        if host_has_ipv4_address() {
            assert!(
                std::net::TcpStream::connect(SocketAddr::from(([127, 0, 0, 1], bound.port())))
                    .is_ok(),
                "an all-interfaces bind must serve IPv4 loopback on a host with an IPv4 \
                 address, got {bound}"
            );
        }

        // 2. The family the published name can resolve to first.
        if !host_ipv6_wildcard_is_dual_stack() {
            eprintln!(
                "SKIPPED: this host's [::] listener is IPV6_V6ONLY, so the dual-stack \
                 widening is not exercised (bound {bound})"
            );
            return;
        }
        assert!(
            bound.is_ipv6(),
            "a dual-stack host must bind the all-interfaces listener on the IPv6 family, \
             got {bound}"
        );

        // 3. When `::1` is assigned, an IPv6 loopback peer actually reaches it.
        if !ipv6_loopback_is_assigned() {
            return;
        }
        std::net::TcpStream::connect_timeout(
            &SocketAddr::from(([0_u16, 0, 0, 0, 0, 0, 0, 1], bound.port())),
            Duration::from_millis(250),
        )
        .expect("an IPv6 loopback peer reaches the dual-stack listener");
    }
}
