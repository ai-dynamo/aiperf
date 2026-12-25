// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Low-latency streaming socket options, shared by every transport that dials
//! a TCP socket itself.
//!
//! Owned here rather than by a wire crate because more than one transport
//! applies them to the socket it just dialed, and a dialed socket is not an
//! HTTP concept.
//!
//! The defaults are the oracle's `SocketDefaults.apply_to_socket`
//! (in the oracle's HTTP transport defaults) with its `Environment.HTTP`
//! defaults: `TCP_NODELAY` and `SO_KEEPALIVE` everywhere, `TCP_KEEPIDLE=60`,
//! `TCP_KEEPINTVL=30`, `TCP_KEEPCNT=1`, `TCP_QUICKACK=1` and
//! `TCP_USER_TIMEOUT=30000 ms` on Linux, and 10 MiB `SO_SNDBUF` off Windows.
//! `SocketConfig::from_read` resolves the keepalive, user-timeout, and buffer
//! overrides with fail-closed bounded parsing. `SO_RCVBUF` is **not** requested by default
//! (`ReceiveBufferPolicy::Auto`): the kernel autotunes it, because the oracle's
//! 10 MiB request is clamped to `net.core.rmem_max` and setting it disables
//! autotuning; an explicit environment value selects `Explicit(size)`. Each knob is gated
//! exactly where the oracle's own feature test
//! (`hasattr(socket, ...)`, `not IS_WINDOWS`) would apply it, so a target
//! without the option never requests it. The keepalive-timing block is applied
//! on Linux and Windows, where the oracle's `hasattr(socket, "TCP_KEEPIDLE")`
//! probe passes; macOS exposes `TCP_KEEPALIVE` instead of `TCP_KEEPIDLE`
//! (`socket2` maps `with_time` to `TCP_KEEPALIVE` for the same reason), so
//! macOS runs on both sides keep the OS default probe timing. Windows applies
//! the idle time and interval through `SIO_KEEPALIVE_VALS` and the probe count
//! through the winsock `TCP_KEEPCNT` option, which `socket2` does not expose.
//!
//! The options are applied to the socket `dial_tcp` has already connected.
//! That is equivalent for the TCP knobs, and for the buffers it differs from
//! the oracle, which sizes the socket before connecting: Linux derives the
//! SYN-time window scale from the buffer in effect then, so a post-connect
//! raise cannot widen an already-negotiated scale. This is a known residual.

#[cfg(unix)]
use std::io;
#[cfg(target_os = "linux")]
use std::os::fd::AsRawFd;
#[cfg(windows)]
use std::os::windows::io::AsRawSocket;

/// Oracle `Environment.HTTP.SO_RCVBUF` default: 10 MiB.
const RECV_BUFFER_BYTES: usize = 10 * 1024 * 1024;

/// Oracle `MIN_SOCKET_BUFFER_FALLBACK_BYTES`: the floor of the `ENOBUFS`
/// halving loop.
#[cfg(unix)]
const MIN_SOCKET_BUFFER_BYTES: usize = 1024;

/// Linux rejects keepalive times above 32767 seconds; other platforms retain
/// the oracle's broader parsing bound even where the knob is not applied.
const KEEPALIVE_TIME_MAX_SECS: u32 = if cfg!(target_os = "linux") {
    32_767
} else {
    100_000
};

/// Apply resolved low-latency streaming socket options without taking
/// ownership of the file descriptor.
pub fn apply_socket_opts_with(
    sock: &socket2::SockRef<'_>,
    config: &SocketConfig,
) -> std::io::Result<()> {
    apply_socket_options_with(sock, config)
}

/// The socket-option surface these helpers drive.
///
/// A trait rather than a concrete `SockRef` so a test can assert which options
/// are applied, and which failures are fatal versus best-effort, without a
/// real file descriptor.
///
/// The `cfg` gates mirror the oracle's own feature tests: the buffer knobs are
/// skipped on Windows (`IS_WINDOWS`), and the keepalive-timing, quick-ACK and
/// user-timeout knobs exist only where the oracle's `hasattr(socket, ...)`
/// probe would pass.
pub trait SocketOptions {
    /// Disable Nagle's algorithm.
    fn set_nodelay(&self, nodelay: bool) -> std::io::Result<()>;
    /// Enable TCP keepalive probes.
    fn set_keepalive(&self, keepalive: bool) -> std::io::Result<()>;
    /// Allow rebinding an address in `TIME_WAIT`.
    fn set_reuse_address(&self, reuse: bool) -> std::io::Result<()>;
    /// Request a receive buffer size; best-effort.
    #[cfg(unix)]
    fn set_recv_buffer_size(&self, size: usize) -> std::io::Result<()>;
    /// Request a send buffer size; best-effort.
    #[cfg(unix)]
    fn set_send_buffer_size(&self, size: usize) -> std::io::Result<()>;
    /// Read back the receive buffer size the kernel actually holds.
    #[cfg(unix)]
    fn recv_buffer_size(&self) -> std::io::Result<usize>;
    /// Read back the send buffer size the kernel actually holds.
    #[cfg(unix)]
    fn send_buffer_size(&self) -> std::io::Result<usize>;
    /// Set the keepalive idle time, probe interval, and probe count.
    ///
    /// All three are applied on Linux and Windows; the platforms that expose
    /// no probe-count option are gated out of this method entirely.
    #[cfg(any(target_os = "linux", windows))]
    fn set_keepalive_timings(
        &self,
        idle_secs: i32,
        interval_secs: i32,
        retries: i32,
    ) -> std::io::Result<()>;
    /// Toggle quick-ACK mode.
    #[cfg(target_os = "linux")]
    fn set_quick_ack(&self, enabled: bool) -> std::io::Result<()>;
    /// Bound how long unacknowledged data may stay outstanding.
    #[cfg(target_os = "linux")]
    fn set_user_timeout_ms(&self, millis: u32) -> std::io::Result<()>;
}

impl SocketOptions for socket2::SockRef<'_> {
    fn set_nodelay(&self, nodelay: bool) -> std::io::Result<()> {
        (**self).set_nodelay(nodelay)
    }

    fn set_keepalive(&self, keepalive: bool) -> std::io::Result<()> {
        (**self).set_keepalive(keepalive)
    }

    fn set_reuse_address(&self, reuse: bool) -> std::io::Result<()> {
        (**self).set_reuse_address(reuse)
    }

    #[cfg(unix)]
    fn set_recv_buffer_size(&self, size: usize) -> std::io::Result<()> {
        (**self).set_recv_buffer_size(size)
    }

    #[cfg(unix)]
    fn set_send_buffer_size(&self, size: usize) -> std::io::Result<()> {
        (**self).set_send_buffer_size(size)
    }

    #[cfg(unix)]
    fn recv_buffer_size(&self) -> std::io::Result<usize> {
        (**self).recv_buffer_size()
    }

    #[cfg(unix)]
    fn send_buffer_size(&self) -> std::io::Result<usize> {
        (**self).send_buffer_size()
    }

    #[cfg(target_os = "linux")]
    fn set_keepalive_timings(
        &self,
        idle_secs: i32,
        interval_secs: i32,
        retries: i32,
    ) -> std::io::Result<()> {
        let fd = (**self).as_raw_fd();
        set_int_option(fd, libc::TCP_KEEPIDLE, idle_secs)?;
        set_int_option(fd, libc::TCP_KEEPINTVL, interval_secs)?;
        set_int_option(fd, libc::TCP_KEEPCNT, retries)
    }

    #[cfg(windows)]
    fn set_keepalive_timings(
        &self,
        idle_secs: i32,
        interval_secs: i32,
        retries: i32,
    ) -> std::io::Result<()> {
        // `SIO_KEEPALIVE_VALS` carries the idle time and interval; the probe
        // count is a separate winsock option.
        let keepalive = socket2::TcpKeepalive::new()
            .with_time(std::time::Duration::from_secs(idle_secs.max(1) as u64))
            .with_interval(std::time::Duration::from_secs(interval_secs.max(1) as u64));
        (**self).set_tcp_keepalive(&keepalive)?;
        set_winsock_int_option(
            (**self).as_raw_socket(),
            windows_sys::Win32::Networking::WinSock::TCP_KEEPCNT,
            retries,
        )
    }

    #[cfg(target_os = "linux")]
    fn set_quick_ack(&self, enabled: bool) -> std::io::Result<()> {
        set_int_option((**self).as_raw_fd(), libc::TCP_QUICKACK, i32::from(enabled))
    }

    #[cfg(target_os = "linux")]
    fn set_user_timeout_ms(&self, millis: u32) -> std::io::Result<()> {
        set_uint_option((**self).as_raw_fd(), libc::TCP_USER_TIMEOUT, millis)
    }
}

/// How the receive buffer is sized on a dialed socket.
///
/// Setting `SO_RCVBUF` disables Linux's automatic receive-buffer growth. On a
/// host whose `net.core.rmem_max` is below [`RECV_BUFFER_BYTES`], the oracle's
/// 10 MiB request is clamped to that sysctl and the socket is then pinned
/// there, so a bulk transfer runs at a fraction of the link (measured 14 MB/s
/// against 123 MB/s autotuned on a host with `rmem_max = 212992`).
///
/// [`Self::Auto`] is the default: the kernel sizes the buffer to the link.
/// [`Self::Oracle`] reproduces the oracle's exact 10 MiB request and is an
/// explicit opt-in for a parity-sensitive comparison.
///
/// The send buffer keeps the oracle's 10 MiB request in both policies, subject
/// to the host's clamp and ENOBUFS fallback. On Linux setting `SO_SNDBUF`
/// disables send-side autotuning. Multimodal request bodies can be large, so
/// uploads can still be send-buffer-limited; changing the receive policy does
/// not improve or unpin the send direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReceiveBufferPolicy {
    /// Leave `SO_RCVBUF` unset so the kernel autotunes up to `tcp_rmem[2]`.
    #[default]
    Auto,
    /// Request the oracle's 10 MiB `SO_RCVBUF`, clamped by the kernel.
    Oracle,
    /// Request an explicit environment-resolved size, clamped by the kernel.
    Explicit(usize),
}

/// Validated socket tuning shared by benchmark HTTP connections.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SocketConfig {
    /// Receive-buffer policy; unset preserves kernel autotuning.
    pub receive_buffer: ReceiveBufferPolicy,
    /// Send-buffer request in bytes (not applied on Windows).
    pub send_buffer_bytes: usize,
    /// Idle seconds before TCP keepalive probes start.
    pub keepalive_idle_secs: i32,
    /// Seconds between TCP keepalive probes.
    pub keepalive_interval_secs: i32,
    /// Keepalive probes before the connection is considered dead.
    pub keepalive_retries: i32,
    /// Maximum milliseconds of unacknowledged data on Linux before the kernel
    /// aborts the connection; other platforms retain their OS behavior.
    pub user_timeout_millis: u32,
}

impl Default for SocketConfig {
    fn default() -> Self {
        Self {
            receive_buffer: ReceiveBufferPolicy::Auto,
            send_buffer_bytes: DEFAULT_SEND_BUFFER_BYTES,
            keepalive_idle_secs: DEFAULT_KEEPALIVE_IDLE_SECONDS,
            keepalive_interval_secs: DEFAULT_KEEPALIVE_INTERVAL_SECONDS,
            keepalive_retries: DEFAULT_KEEPALIVE_RETRIES,
            user_timeout_millis: DEFAULT_USER_TIMEOUT_MILLIS,
        }
    }
}

/// @env type: integer (1024..=2147483647)
/// @env default: kernel autotuning
/// @env description: Pin the benchmark socket receive buffer to this many bytes. Unset leaves SO_RCVBUF unrequested so the kernel autotunes it; setting any value opts out of autotuning. Invalid values fail configuration. Not applied on Windows.
const SO_RCVBUF_ENV: &str = "AIPERF_HTTP_SO_RCVBUF";
/// @env type: integer (1024..=2147483647)
/// @env default: const
/// @env description: Benchmark socket send-buffer size in bytes, with Python AIPerf's ENOBUFS halving fallback. Invalid values fail configuration. Not applied on Windows.
const SO_SNDBUF_ENV: &str = "AIPERF_HTTP_SO_SNDBUF";
const DEFAULT_SEND_BUFFER_BYTES: usize = 10_485_760;
/// @env type: integer seconds (1..=32767 on Linux, 1..=100000 elsewhere)
/// @env default: const
/// @env description: Idle seconds before benchmark TCP keepalive probes start. Values above Linux's 32767-second kernel maximum fail configuration instead of being dropped.
const TCP_KEEPIDLE_ENV: &str = "AIPERF_HTTP_TCP_KEEPIDLE";
const DEFAULT_KEEPALIVE_IDLE_SECONDS: i32 = 60;
/// @env type: integer seconds (1..=32767 on Linux, 1..=100000 elsewhere)
/// @env default: const
/// @env description: Seconds between benchmark TCP keepalive probes. Values above Linux's 32767-second kernel maximum fail configuration instead of being dropped.
const TCP_KEEPINTVL_ENV: &str = "AIPERF_HTTP_TCP_KEEPINTVL";
const DEFAULT_KEEPALIVE_INTERVAL_SECONDS: i32 = 30;
/// @env type: integer probes (1..=100)
/// @env default: const
/// @env description: Keepalive probes before a benchmark connection is considered dead. Invalid or out-of-range values fail configuration.
const TCP_KEEPCNT_ENV: &str = "AIPERF_HTTP_TCP_KEEPCNT";
const DEFAULT_KEEPALIVE_RETRIES: i32 = 1;
/// @env type: integer milliseconds (1..=1000000)
/// @env default: const
/// @env description: Maximum milliseconds of unacknowledged data before a Linux HTTP benchmark connection is aborted. Invalid or out-of-range values fail configuration. Other platforms retain their OS behavior.
const TCP_USER_TIMEOUT_ENV: &str = "AIPERF_HTTP_TCP_USER_TIMEOUT";
const DEFAULT_USER_TIMEOUT_MILLIS: u32 = 30_000;

impl SocketConfig {
    /// Resolve socket tuning through a caller-provided environment read.
    pub fn from_read(
        read: impl FnMut(&'static str) -> Result<Option<String>, crate::env::EnvError>,
    ) -> Result<Self, crate::env::EnvError> {
        Self::default().with_read(read)
    }

    /// Overlay only present environment values on this socket policy.
    pub fn with_read(
        mut self,
        mut read: impl FnMut(&'static str) -> Result<Option<String>, crate::env::EnvError>,
    ) -> Result<Self, crate::env::EnvError> {
        let receive_raw = read(SO_RCVBUF_ENV)?;
        if receive_raw.is_some() {
            let size = crate::env::parse_bounded_u32(
                receive_raw.as_deref(),
                SO_RCVBUF_ENV,
                RECV_BUFFER_BYTES as u32,
                1024,
                i32::MAX as u32,
            )?;
            self.receive_buffer = ReceiveBufferPolicy::Explicit(size as usize);
        }
        let send_raw = read(SO_SNDBUF_ENV)?;
        if send_raw.is_some() {
            self.send_buffer_bytes = crate::env::parse_bounded_u32(
                send_raw.as_deref(),
                SO_SNDBUF_ENV,
                DEFAULT_SEND_BUFFER_BYTES as u32,
                1024,
                i32::MAX as u32,
            )? as usize;
        }
        let idle_raw = read(TCP_KEEPIDLE_ENV)?;
        if idle_raw.is_some() {
            self.keepalive_idle_secs = crate::env::parse_bounded_u32(
                idle_raw.as_deref(),
                TCP_KEEPIDLE_ENV,
                DEFAULT_KEEPALIVE_IDLE_SECONDS as u32,
                1,
                KEEPALIVE_TIME_MAX_SECS,
            )? as i32;
        }
        let interval_raw = read(TCP_KEEPINTVL_ENV)?;
        if interval_raw.is_some() {
            self.keepalive_interval_secs = crate::env::parse_bounded_u32(
                interval_raw.as_deref(),
                TCP_KEEPINTVL_ENV,
                DEFAULT_KEEPALIVE_INTERVAL_SECONDS as u32,
                1,
                KEEPALIVE_TIME_MAX_SECS,
            )? as i32;
        }
        let retries_raw = read(TCP_KEEPCNT_ENV)?;
        if retries_raw.is_some() {
            self.keepalive_retries = crate::env::parse_bounded_u32(
                retries_raw.as_deref(),
                TCP_KEEPCNT_ENV,
                DEFAULT_KEEPALIVE_RETRIES as u32,
                1,
                100,
            )? as i32;
        }
        let user_timeout_raw = read(TCP_USER_TIMEOUT_ENV)?;
        if user_timeout_raw.is_some() {
            self.user_timeout_millis = crate::env::parse_bounded_u32(
                user_timeout_raw.as_deref(),
                TCP_USER_TIMEOUT_ENV,
                DEFAULT_USER_TIMEOUT_MILLIS,
                1,
                1_000_000,
            )?;
        }
        Ok(self)
    }
}

/// Apply the options to anything implementing [`SocketOptions`], with an
/// explicit receive-buffer policy.
///
/// `nodelay` and `keepalive` are required; address reuse, buffer sizing, and
/// the Linux tuning knobs are best-effort, because a platform or kernel
/// refusing them is not a connection failure. The oracle lets those failures
/// propagate out of `socket_factory`; tolerating them is the native choice.
pub fn apply_socket_options_with<O: SocketOptions + ?Sized>(
    sock: &O,
    config: &SocketConfig,
) -> std::io::Result<()> {
    // Buffer setters exist only on Unix; Windows still consumes the resolved
    // keepalive timings below.
    sock.set_nodelay(true)?;
    sock.set_keepalive(true)?;
    let _ = sock.set_reuse_address(true);
    #[cfg(unix)]
    {
        let receive_buffer = match config.receive_buffer {
            ReceiveBufferPolicy::Auto => None,
            ReceiveBufferPolicy::Oracle => Some(RECV_BUFFER_BYTES),
            ReceiveBufferPolicy::Explicit(size) => Some(size),
        };
        if let Some(requested) = receive_buffer {
            apply_buffer(
                sock,
                "SO_RCVBUF",
                requested,
                SocketOptions::set_recv_buffer_size,
                SocketOptions::recv_buffer_size,
            );
        }
        apply_buffer(
            sock,
            "SO_SNDBUF",
            config.send_buffer_bytes,
            SocketOptions::set_send_buffer_size,
            SocketOptions::send_buffer_size,
        );
    }
    #[cfg(any(target_os = "linux", windows))]
    {
        let _ = sock.set_keepalive_timings(
            config.keepalive_idle_secs,
            config.keepalive_interval_secs,
            config.keepalive_retries,
        );
    }
    #[cfg(target_os = "linux")]
    {
        let _ = sock.set_quick_ack(true);
        let _ = sock.set_user_timeout_ms(config.user_timeout_millis);
    }
    Ok(())
}

/// Request a socket buffer, halving on `ENOBUFS` exactly as the oracle's
/// `_set_socket_buffer` does.
///
/// Linux clamps an over-large request to `rmem_max`/`wmem_max` instead of
/// failing, so the halving loop is reachable only on platforms that reject the
/// size outright (macOS). Every other failure is ignored: the buffer size is
/// tuning, not a connection precondition.
#[cfg(unix)]
fn apply_buffer<O: SocketOptions + ?Sized>(
    sock: &O,
    option: &'static str,
    requested: usize,
    set: fn(&O, usize) -> io::Result<()>,
    readback: fn(&O) -> io::Result<usize>,
) {
    let mut candidate = requested;
    loop {
        match set(sock, candidate) {
            Ok(()) => {
                if candidate != requested {
                    warn_buffer_fallback(option, requested, candidate);
                } else if let Ok(applied) = readback(sock) {
                    // Linux clamps an over-large request to `rmem_max`/`wmem_max`
                    // instead of failing, and setting `SO_RCVBUF` also disables
                    // automatic receive-buffer growth. A clamped request can
                    // therefore pin the buffer *below* what the kernel would
                    // otherwise have grown to, quietly slowing a streaming run
                    // that still reports success. Surface it once.
                    warn_buffer_clamped(option, requested, applied);
                }
                return;
            }
            Err(error)
                if error.raw_os_error() == Some(libc::ENOBUFS)
                    && candidate > MIN_SOCKET_BUFFER_BYTES =>
            {
                candidate = (candidate / 2).max(MIN_SOCKET_BUFFER_BYTES);
            }
            Err(_) => return,
        }
    }
}

/// The `(option, requested, applied)` buffer reductions already reported.
#[cfg(unix)]
type LoggedBufferFallbacks =
    std::sync::Mutex<std::collections::BTreeSet<(&'static str, usize, usize)>>;

/// Report a reduced socket buffer once per `(option, requested, applied)`
/// triple, matching the oracle's `_logged_buffer_fallbacks` dedup.
///
/// A reduced buffer changes how a run compares to one on a machine that
/// accepted the full size, so it is a warning rather than a debug detail; the
/// dedup keeps it from repeating on every connection.
#[cfg(unix)]
fn warn_buffer_fallback(option: &'static str, requested: usize, applied: usize) {
    static LOGGED: std::sync::OnceLock<LoggedBufferFallbacks> = std::sync::OnceLock::new();
    let logged = LOGGED.get_or_init(|| std::sync::Mutex::new(std::collections::BTreeSet::new()));
    let is_first = match logged.lock() {
        Ok(mut set) => set.insert((option, requested, applied)),
        // A poisoned lock must not suppress the diagnostic.
        Err(_) => true,
    };
    if is_first {
        tracing::warn!(
            option,
            requested,
            applied,
            "socket buffer rejected with ENOBUFS; using the reduced size"
        );
    }
}

/// Report a request the kernel accepted but clamped below the requested size,
/// once per `(option, requested, applied)` triple.
///
/// Linux caps `SO_RCVBUF`/`SO_SNDBUF` at the matching `net.core` sysctl and
/// reports the clamped value from `getsockopt` (doubled for the receive
/// buffer). Setting `SO_RCVBUF` also turns off automatic receive-buffer
/// growth, so a clamped request can leave a high-bandwidth run with a smaller
/// window than the kernel would otherwise have chosen. That is a silent
/// throughput regression, so it is a warning rather than a debug detail.
#[cfg(unix)]
fn warn_buffer_clamped(option: &'static str, requested: usize, applied: usize) {
    if applied >= requested {
        return;
    }
    static LOGGED: std::sync::OnceLock<LoggedBufferFallbacks> = std::sync::OnceLock::new();
    let logged = LOGGED.get_or_init(|| std::sync::Mutex::new(std::collections::BTreeSet::new()));
    let is_first = match logged.lock() {
        Ok(mut set) => set.insert((option, requested, applied)),
        // A poisoned lock must not suppress the diagnostic.
        Err(_) => true,
    };
    if is_first {
        tracing::warn!(
            option,
            requested,
            applied,
            "socket buffer clamped below the requested size; the run may be slower \
             than on a host that accepts it"
        );
    }
}

/// Set one `IPPROTO_TCP` integer option on a live descriptor.
#[cfg(target_os = "linux")]
fn set_int_option(
    fd: std::os::fd::RawFd,
    name: libc::c_int,
    value: libc::c_int,
) -> std::io::Result<()> {
    set_option(fd, name, value)
}

/// Set one `IPPROTO_TCP` unsigned-integer option on a live descriptor.
#[cfg(target_os = "linux")]
fn set_uint_option(
    fd: std::os::fd::RawFd,
    name: libc::c_int,
    value: libc::c_uint,
) -> std::io::Result<()> {
    set_option(fd, name, value)
}

/// `setsockopt` for a `Copy` option value.
#[cfg(target_os = "linux")]
fn set_option<T: Copy>(fd: std::os::fd::RawFd, name: libc::c_int, value: T) -> std::io::Result<()> {
    let len = std::mem::size_of::<T>() as libc::socklen_t;
    // SAFETY: `fd` is a live socket descriptor owned by the caller's `SockRef`
    // for the duration of this call, and `value` outlives the call.
    let result = unsafe {
        libc::setsockopt(
            fd,
            libc::IPPROTO_TCP,
            name,
            std::ptr::from_ref(&value).cast(),
            len,
        )
    };
    if result == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

/// Set one `IPPROTO_TCP` integer option through winsock.
#[cfg(windows)]
fn set_winsock_int_option(
    socket: std::os::windows::io::RawSocket,
    name: i32,
    value: i32,
) -> std::io::Result<()> {
    use windows_sys::Win32::Networking::WinSock::{IPPROTO_TCP, SOCKET, setsockopt};

    let len = std::mem::size_of_val(&value) as i32;
    // SAFETY: `socket` is a live socket descriptor owned by the caller's
    // `SockRef` for the duration of this call, and `value` outlives the call.
    let result = unsafe {
        setsockopt(
            socket as SOCKET,
            IPPROTO_TCP,
            name,
            std::ptr::from_ref(&value).cast(),
            len,
        )
    };
    if result == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(test)]
mod tests {
    use super::SocketOptions;
    use std::cell::RefCell;

    /// Every option request the policy makes, in call order.
    #[derive(Default)]
    struct Recorded {
        nodelay: Vec<bool>,
        keepalive: Vec<bool>,
        reuse_address: Vec<bool>,
        #[cfg(unix)]
        recv_buffer: Vec<usize>,
        #[cfg(unix)]
        send_buffer: Vec<usize>,
        #[cfg(any(target_os = "linux", windows))]
        keepalive_timings: Vec<(i32, i32, i32)>,
        #[cfg(target_os = "linux")]
        quick_ack: Vec<bool>,
        #[cfg(target_os = "linux")]
        user_timeout: Vec<u32>,
    }

    struct FakeSocketOptions {
        recorded: RefCell<Recorded>,
        nodelay_error: Option<&'static str>,
        has_optional_tuning_error: bool,
        /// Sizes above this reject with `ENOBUFS`, exercising the oracle's
        /// halving loop.
        #[cfg(unix)]
        enobufs_above: Option<usize>,
    }

    impl FakeSocketOptions {
        fn recording() -> Self {
            Self {
                recorded: RefCell::new(Recorded::default()),
                nodelay_error: None,
                has_optional_tuning_error: false,
                #[cfg(unix)]
                enobufs_above: None,
            }
        }

        fn fail_nodelay(message: &'static str) -> Self {
            Self {
                nodelay_error: Some(message),
                ..Self::recording()
            }
        }

        fn fail_optional_tuning() -> Self {
            Self {
                has_optional_tuning_error: true,
                ..Self::recording()
            }
        }

        fn optional_result(&self) -> std::io::Result<()> {
            if self.has_optional_tuning_error {
                Err(std::io::Error::other("synthetic optional tuning failure"))
            } else {
                Ok(())
            }
        }

        #[cfg(unix)]
        fn buffer_result(&self, size: usize) -> std::io::Result<()> {
            match self.enobufs_above {
                Some(limit) if size > limit => {
                    Err(std::io::Error::from_raw_os_error(libc::ENOBUFS))
                }
                _ => self.optional_result(),
            }
        }
    }

    impl SocketOptions for FakeSocketOptions {
        fn set_nodelay(&self, nodelay: bool) -> std::io::Result<()> {
            self.recorded.borrow_mut().nodelay.push(nodelay);
            match self.nodelay_error {
                Some(message) => Err(std::io::Error::other(message)),
                None => Ok(()),
            }
        }

        fn set_keepalive(&self, keepalive: bool) -> std::io::Result<()> {
            self.recorded.borrow_mut().keepalive.push(keepalive);
            Ok(())
        }

        fn set_reuse_address(&self, reuse: bool) -> std::io::Result<()> {
            self.recorded.borrow_mut().reuse_address.push(reuse);
            self.optional_result()
        }

        #[cfg(unix)]
        fn set_recv_buffer_size(&self, size: usize) -> std::io::Result<()> {
            self.recorded.borrow_mut().recv_buffer.push(size);
            self.buffer_result(size)
        }

        #[cfg(unix)]
        fn set_send_buffer_size(&self, size: usize) -> std::io::Result<()> {
            self.recorded.borrow_mut().send_buffer.push(size);
            self.buffer_result(size)
        }

        #[cfg(unix)]
        fn recv_buffer_size(&self) -> std::io::Result<usize> {
            Ok(self
                .recorded
                .borrow()
                .recv_buffer
                .last()
                .copied()
                .unwrap_or_default())
        }

        #[cfg(unix)]
        fn send_buffer_size(&self) -> std::io::Result<usize> {
            Ok(self
                .recorded
                .borrow()
                .send_buffer
                .last()
                .copied()
                .unwrap_or_default())
        }

        #[cfg(any(target_os = "linux", windows))]
        fn set_keepalive_timings(
            &self,
            idle_secs: i32,
            interval_secs: i32,
            retries: i32,
        ) -> std::io::Result<()> {
            self.recorded
                .borrow_mut()
                .keepalive_timings
                .push((idle_secs, interval_secs, retries));
            self.optional_result()
        }

        #[cfg(target_os = "linux")]
        fn set_quick_ack(&self, enabled: bool) -> std::io::Result<()> {
            self.recorded.borrow_mut().quick_ack.push(enabled);
            self.optional_result()
        }

        #[cfg(target_os = "linux")]
        fn set_user_timeout_ms(&self, millis: u32) -> std::io::Result<()> {
            self.recorded.borrow_mut().user_timeout.push(millis);
            self.optional_result()
        }
    }

    /// A required option failing must abort the dial, so nothing is sent over
    /// a socket that is not configured for streaming.
    #[test]
    fn required_socket_option_failure_is_reported() {
        let options = FakeSocketOptions::fail_nodelay("synthetic TCP_NODELAY failure");
        let error = super::apply_socket_options_with(&options, &super::SocketConfig::default())
            .expect_err("required setup must fail");
        assert!(error.to_string().contains("TCP_NODELAY"));
    }

    /// Address reuse, buffer sizing, and the Linux tuning knobs are
    /// best-effort: a platform refusing them is not a connection failure.
    #[test]
    fn optional_socket_tuning_failure_is_tolerated() {
        let options = FakeSocketOptions::fail_optional_tuning();
        super::apply_socket_options_with(&options, &super::SocketConfig::default())
            .expect("optional tuning failures are ignored");
    }

    /// The explicit `Oracle` policy requests the oracle's documented option
    /// set and values. It is not the default; it is the parity opt-in.
    #[test]
    fn applies_the_oracle_option_set_when_requested() {
        let options = FakeSocketOptions::recording();
        super::apply_socket_options_with(
            &options,
            &super::SocketConfig {
                receive_buffer: super::ReceiveBufferPolicy::Oracle,
                ..super::SocketConfig::default()
            },
        )
        .expect("required options apply");

        let recorded = options.recorded.borrow();
        assert_eq!(recorded.nodelay, vec![true]);
        assert_eq!(recorded.keepalive, vec![true]);
        assert_eq!(recorded.reuse_address, vec![true]);
        #[cfg(unix)]
        {
            assert_eq!(recorded.recv_buffer, vec![10 * 1024 * 1024]);
            assert_eq!(recorded.send_buffer, vec![10 * 1024 * 1024]);
        }
        #[cfg(any(target_os = "linux", windows))]
        {
            assert_eq!(recorded.keepalive_timings, vec![(60, 30, 1)]);
        }
        #[cfg(target_os = "linux")]
        {
            assert_eq!(recorded.quick_ack, vec![true]);
            assert_eq!(recorded.user_timeout, vec![30_000]);
        }
    }

    /// The default policy must be `Auto`: explicitly passing that default
    /// leaves `SO_RCVBUF` unset so the kernel autotunes it.
    #[cfg(unix)]
    #[test]
    fn default_receive_buffer_policy_is_auto() {
        assert_eq!(
            super::ReceiveBufferPolicy::default(),
            super::ReceiveBufferPolicy::Auto
        );
        let options = FakeSocketOptions::recording();
        super::apply_socket_options_with(&options, &super::SocketConfig::default())
            .expect("required options apply");
        assert_eq!(
            options.recorded.borrow().recv_buffer,
            Vec::<usize>::new(),
            "the default policy must not pin SO_RCVBUF"
        );
    }

    /// `Auto` leaves `SO_RCVBUF` unset so the kernel autotunes it, while still
    /// applying every other oracle option.
    #[cfg(unix)]
    #[test]
    fn auto_receive_buffer_policy_skips_only_the_receive_buffer() {
        let options = FakeSocketOptions::recording();
        super::apply_socket_options_with(&options, &super::SocketConfig::default())
            .expect("required options apply");

        let recorded = options.recorded.borrow();
        assert_eq!(
            recorded.recv_buffer,
            Vec::<usize>::new(),
            "Auto must not set SO_RCVBUF; setting it disables kernel autotuning"
        );
        assert_eq!(
            recorded.send_buffer,
            vec![10 * 1024 * 1024],
            "the send buffer keeps the oracle default"
        );
        assert_eq!(recorded.nodelay, vec![true]);
        assert_eq!(recorded.keepalive, vec![true]);
    }

    /// The oracle halves an `ENOBUFS`-rejected buffer down to its 1 KiB floor.
    #[cfg(unix)]
    #[test]
    fn buffer_tuning_halves_on_enobufs() {
        let options = FakeSocketOptions {
            enobufs_above: Some(2 * 1024 * 1024),
            ..FakeSocketOptions::recording()
        };
        super::apply_socket_options_with(
            &options,
            &super::SocketConfig {
                receive_buffer: super::ReceiveBufferPolicy::Oracle,
                ..super::SocketConfig::default()
            },
        )
        .expect("buffer tuning is best-effort");

        let recorded = options.recorded.borrow();
        // 10 MiB -> 5 MiB -> 2.5 MiB -> 1.25 MiB, the first size under the
        // synthetic limit.
        assert_eq!(
            recorded.recv_buffer,
            vec![10_485_760, 5_242_880, 2_621_440, 1_310_720]
        );
        assert_eq!(
            recorded.send_buffer,
            vec![10_485_760, 5_242_880, 2_621_440, 1_310_720]
        );
    }

    /// A kernel that rejects even the 1 KiB floor must not fail the dial: the
    /// oracle raises here, and tolerating it is the recorded native choice.
    #[cfg(unix)]
    #[test]
    fn buffer_tuning_stops_at_the_floor_without_failing_the_dial() {
        let options = FakeSocketOptions {
            enobufs_above: Some(0),
            ..FakeSocketOptions::recording()
        };
        super::apply_socket_options_with(
            &options,
            &super::SocketConfig {
                receive_buffer: super::ReceiveBufferPolicy::Oracle,
                ..super::SocketConfig::default()
            },
        )
        .expect("buffer tuning is best-effort");

        let recorded = options.recorded.borrow();
        assert_eq!(
            recorded.recv_buffer.last().copied(),
            Some(1024),
            "halving must terminate at the 1 KiB floor"
        );
        assert_eq!(recorded.send_buffer.last().copied(), Some(1024));
    }
    #[test]
    fn environment_overrides_and_defaults_resolve_with_bounded_validation() {
        let defaults = super::SocketConfig::from_read(|_| Ok(None)).unwrap();
        assert_eq!(defaults.receive_buffer, super::ReceiveBufferPolicy::Auto);
        assert_eq!(defaults.send_buffer_bytes, 10 * 1024 * 1024);
        assert_eq!(
            defaults.user_timeout_millis,
            super::DEFAULT_USER_TIMEOUT_MILLIS
        );

        let mut env = std::collections::BTreeMap::new();
        for (name, value) in [
            (super::SO_RCVBUF_ENV, "2048"),
            (super::SO_SNDBUF_ENV, "4096"),
            (super::TCP_KEEPIDLE_ENV, "5"),
            (super::TCP_KEEPINTVL_ENV, "6"),
            (super::TCP_KEEPCNT_ENV, "7"),
            (super::TCP_USER_TIMEOUT_ENV, "900000"),
        ] {
            env.insert(name.to_owned(), value.to_owned());
        }
        let config = super::SocketConfig::from_read(|name| Ok(env.get(name).cloned())).unwrap();
        assert_eq!(
            config.receive_buffer,
            super::ReceiveBufferPolicy::Explicit(2048)
        );
        assert_eq!(config.send_buffer_bytes, 4096);
        assert_eq!(config.keepalive_idle_secs, 5);
        assert_eq!(config.keepalive_interval_secs, 6);
        assert_eq!(config.keepalive_retries, 7);
        assert_eq!(config.user_timeout_millis, 900_000);

        for (name, values) in [
            (super::SO_RCVBUF_ENV, &["1023", "2147483648", "bogus"][..]),
            (super::SO_SNDBUF_ENV, &["1023", "2147483648", "-1"][..]),
            (super::TCP_KEEPIDLE_ENV, &["0", "100001"][..]),
            (super::TCP_KEEPINTVL_ENV, &["0", "100001"][..]),
            (super::TCP_KEEPCNT_ENV, &["0", "101"][..]),
            (super::TCP_USER_TIMEOUT_ENV, &["0", "1000001", "bogus"][..]),
        ] {
            for value in values {
                env.insert(name.to_owned(), (*value).to_owned());
                let error = super::SocketConfig::from_read(|key| Ok(env.get(key).cloned()))
                    .expect_err(name);
                assert_eq!(error.var(), name, "{name}={value:?}");
            }
            env.remove(name);
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn keepalive_values_above_linux_kernel_max_fail_validation() {
        for name in [super::TCP_KEEPIDLE_ENV, super::TCP_KEEPINTVL_ENV] {
            let error =
                super::SocketConfig::from_read(|key| Ok((key == name).then(|| "40000".to_owned())))
                    .expect_err("40000 exceeds the Linux setsockopt limit");
            assert_eq!(error.var(), name);
        }
    }

    /// The SocketOptions trait exposes no buffer methods on Windows, so this
    /// control cannot compile a buffer call; parsed buffer values are inert.
    #[cfg(windows)]
    #[test]
    fn windows_skips_environment_buffer_options() {
        let mut env = std::collections::BTreeMap::new();
        env.insert(super::SO_RCVBUF_ENV.to_owned(), "2048".to_owned());
        env.insert(super::SO_SNDBUF_ENV.to_owned(), "4096".to_owned());
        let config = super::SocketConfig::from_read(|name| Ok(env.get(name).cloned())).unwrap();
        let options = FakeSocketOptions::recording();
        super::apply_socket_options_with(&options, &config).unwrap();
        assert_eq!(options.recorded.borrow().nodelay, vec![true]);
        assert_eq!(options.recorded.borrow().keepalive, vec![true]);
    }
}

/// Proof that the option requests reach a real kernel socket.
///
/// The trait tests above assert what the policy *requests*; this module reads
/// the values back with `getsockopt` on a live loopback connection, so a
/// silently dropped `setsockopt` fails here.
#[cfg(all(test, target_os = "linux"))]
mod kernel_readback {
    use std::net::{TcpListener, TcpStream};
    use std::os::fd::AsRawFd;

    use super::{
        DEFAULT_KEEPALIVE_IDLE_SECONDS, DEFAULT_KEEPALIVE_INTERVAL_SECONDS,
        DEFAULT_KEEPALIVE_RETRIES, DEFAULT_USER_TIMEOUT_MILLIS,
    };

    fn int_option(stream: &TcpStream, level: libc::c_int, name: libc::c_int) -> libc::c_int {
        let mut value: libc::c_int = 0;
        let mut len = std::mem::size_of_val(&value) as libc::socklen_t;
        // SAFETY: `stream` owns a live socket descriptor for the whole call,
        // and `value`/`len` describe a `c_int` option buffer.
        let result = unsafe {
            libc::getsockopt(
                stream.as_raw_fd(),
                level,
                name,
                std::ptr::from_mut(&mut value).cast(),
                &mut len,
            )
        };
        assert_eq!(
            result,
            0,
            "getsockopt({name}) failed: {}",
            std::io::Error::last_os_error()
        );
        value
    }

    #[test]
    fn applied_options_are_visible_on_a_live_socket() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind a loopback listener");
        let address = listener.local_addr().expect("read the listener address");
        let client = TcpStream::connect(address).expect("connect to the loopback listener");
        let (_server, _) = listener.accept().expect("accept the loopback connection");

        super::apply_socket_options_with(
            &socket2::SockRef::from(&client),
            &super::SocketConfig {
                receive_buffer: super::ReceiveBufferPolicy::Oracle,
                ..super::SocketConfig::default()
            },
        )
        .expect("apply the socket options");

        assert_eq!(int_option(&client, libc::IPPROTO_TCP, libc::TCP_NODELAY), 1);
        assert_eq!(int_option(&client, libc::SOL_SOCKET, libc::SO_KEEPALIVE), 1);
        assert_eq!(
            int_option(&client, libc::IPPROTO_TCP, libc::TCP_KEEPIDLE),
            DEFAULT_KEEPALIVE_IDLE_SECONDS
        );
        assert_eq!(
            int_option(&client, libc::IPPROTO_TCP, libc::TCP_KEEPINTVL),
            DEFAULT_KEEPALIVE_INTERVAL_SECONDS
        );
        assert_eq!(
            int_option(&client, libc::IPPROTO_TCP, libc::TCP_KEEPCNT),
            DEFAULT_KEEPALIVE_RETRIES
        );
        assert_eq!(
            int_option(&client, libc::IPPROTO_TCP, libc::TCP_USER_TIMEOUT),
            DEFAULT_USER_TIMEOUT_MILLIS as libc::c_int
        );
        assert_eq!(
            int_option(&client, libc::IPPROTO_TCP, libc::TCP_QUICKACK),
            1
        );
        // The kernel clamps an over-large request to `rmem_max`/`wmem_max`
        // instead of failing, so the readback is the clamped value, not the
        // requested 10 MiB. On a host whose sysctl is smaller than the socket's
        // auto-tuned default this request *reduces* the buffer, which is why the
        // assertion is the clamped value rather than "it grew".
        let recv_after = int_option(&client, libc::SOL_SOCKET, libc::SO_RCVBUF);
        let send_after = int_option(&client, libc::SOL_SOCKET, libc::SO_SNDBUF);
        let (Some(rmem_max), Some(wmem_max)) = (
            kernel_buffer_limit("rmem_max"),
            kernel_buffer_limit("wmem_max"),
        ) else {
            // Without the sysctls the clamped value is unknowable, and
            // "changed from the default" is not a valid substitute: a host
            // whose default already equals the clamped request would fail
            // spuriously. The TCP knobs above are still asserted exactly.
            return;
        };
        assert_clamped_readback("SO_RCVBUF", recv_after, super::RECV_BUFFER_BYTES, rmem_max);
        assert_clamped_readback(
            "SO_SNDBUF",
            send_after,
            super::DEFAULT_SEND_BUFFER_BYTES,
            wmem_max,
        );
    }

    #[test]
    fn environment_overrides_are_visible_on_a_live_socket() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind a loopback listener");
        let address = listener.local_addr().expect("read the listener address");
        let client = TcpStream::connect(address).expect("connect to the loopback listener");
        let (_server, _) = listener.accept().expect("accept the loopback connection");
        let mut env = std::collections::BTreeMap::new();
        for (name, value) in [
            (super::SO_RCVBUF_ENV, "2048"),
            (super::SO_SNDBUF_ENV, "4096"),
            (super::TCP_KEEPIDLE_ENV, "5"),
            (super::TCP_KEEPINTVL_ENV, "6"),
            (super::TCP_KEEPCNT_ENV, "7"),
            (super::TCP_USER_TIMEOUT_ENV, "900000"),
        ] {
            env.insert(name.to_owned(), value.to_owned());
        }
        let config = super::SocketConfig::from_read(|name| Ok(env.get(name).cloned())).unwrap();
        super::apply_socket_options_with(&socket2::SockRef::from(&client), &config).unwrap();

        assert_eq!(
            int_option(&client, libc::IPPROTO_TCP, libc::TCP_KEEPIDLE),
            5
        );
        assert_eq!(
            int_option(&client, libc::IPPROTO_TCP, libc::TCP_KEEPINTVL),
            6
        );
        assert_eq!(int_option(&client, libc::IPPROTO_TCP, libc::TCP_KEEPCNT), 7);
        assert_eq!(
            int_option(&client, libc::IPPROTO_TCP, libc::TCP_USER_TIMEOUT),
            900_000
        );
        assert!(int_option(&client, libc::SOL_SOCKET, libc::SO_RCVBUF) >= 2048);
        assert!(int_option(&client, libc::SOL_SOCKET, libc::SO_SNDBUF) >= 4096);
    }

    #[test]
    fn linux_kernel_max_keepalive_values_are_visible_on_a_live_socket() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind a loopback listener");
        let address = listener.local_addr().expect("read the listener address");
        let client = TcpStream::connect(address).expect("connect to the loopback listener");
        let (_server, _) = listener.accept().expect("accept the loopback connection");
        let config = super::SocketConfig {
            keepalive_idle_secs: 32_767,
            keepalive_interval_secs: 32_767,
            ..super::SocketConfig::default()
        };
        super::apply_socket_options_with(&socket2::SockRef::from(&client), &config).unwrap();

        assert_eq!(
            int_option(&client, libc::IPPROTO_TCP, libc::TCP_KEEPIDLE),
            32_767
        );
        assert_eq!(
            int_option(&client, libc::IPPROTO_TCP, libc::TCP_KEEPINTVL),
            32_767
        );
    }

    /// A `getsockopt(SO_RCVBUF)`/`SO_SNDBUF` readback must be the request
    /// clamped to the matching sysctl. Linux stores `min(requested, sysctl)`
    /// and some versions report it doubled, so both spellings are accepted.
    fn assert_clamped_readback(option: &str, readback: i32, requested: usize, sysctl_max: usize) {
        let limit = requested.min(sysctl_max);
        assert!(
            readback as usize == limit || readback as usize == limit * 2,
            "{option} readback {readback} is neither {limit} nor {}",
            limit * 2
        );
    }

    /// One `net.core` sysctl, in bytes.
    fn kernel_buffer_limit(sysctl: &str) -> Option<usize> {
        std::fs::read_to_string(format!("/proc/sys/net/core/{sysctl}"))
            .ok()?
            .trim()
            .parse()
            .ok()
    }
}
