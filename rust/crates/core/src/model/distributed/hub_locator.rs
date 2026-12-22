// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Public hub discovery, separate from admission and endpoint credentials.
//!
//! The controller binds before publishing; readers never infer an ephemeral
//! port. File reads are one-shot: the caller owns polling and its connect
//! deadline, and supplies freshness times — the launcher's launch instant and
//! its own `now`. A run identifier must identify a fresh launcher incarnation,
//! not a reusable benchmark name.

use std::path::{Path, PathBuf};

use crate::model::distributed::slurm_topology::{
    CONTROLLER_PORT_ENV, SlurmTopology, parse_controller_port,
};

#[cfg(target_os = "linux")]
mod filesystem;
#[cfg(test)]
mod tests;

/// SLURM's step-scoped, rank-ordered reserved ports.
pub const RESERVED_PORTS_ENV: &str = "SLURM_STEP_RESV_PORTS";
/// Private shared directory for public SLURM endpoint publication (never key bytes).
pub const SLURM_HUB_DIRECTORY_ENV: &str = "AIPERF_SLURM_HUB_DIRECTORY";
/// Common launcher timestamp used as the endpoint record's freshness lower bound.
pub const SLURM_LAUNCH_UNIX_MS_ENV: &str = "AIPERF_SLURM_LAUNCH_UNIX_MS";
/// Maximum public locator record size, including its framing.
pub const MAX_RECORD_BYTES: usize = 4096;
/// Largest cross-host wall-clock skew the record's freshness bounds tolerate.
///
/// The launch timestamp comes from the launcher's clock, the publication
/// timestamp from the controller's, and `now` from the reader's. Allow for
/// cross-host skew of hundreds of milliseconds to seconds. The bound applies in
/// both directions, because a clock can lead or lag:
///
/// - publication ahead of the reader's `now` by at most this much is
///   [`HubLocatorError::ClockBehind`] (transient — it self-heals as the reader's
///   clock advances); a larger lead is [`HubLocatorError::Stale`] (terminal);
/// - publication behind the launcher's `not_before` by at most this much is
///   accepted outright (launcher clock ahead of the controller's), and only a
///   larger lag is [`HubLocatorError::Stale`].
///
/// It is deliberately well below the default 300 s worker connect deadline.
pub const MAX_CLOCK_SKEW_MS: u64 = 60_000;

/// Invalid public discovery input or a failed safe filesystem operation.
#[derive(Debug, thiserror::Error)]
pub enum HubLocatorError {
    /// Invalid input; diagnostics intentionally do not echo untrusted values.
    #[error("invalid hub locator {0}")]
    Invalid(&'static str),
    /// The record belongs to another launcher incarnation or host.
    #[error("hub locator record does not match this job, step, run, or controller host")]
    WrongScope,
    /// Publication predates this launch by more than [`MAX_CLOCK_SKEW_MS`], or is
    /// future-dated by more than it. A publication before launch cannot self-heal
    /// because endpoint files are never replaced, so it is refused rather than
    /// waited out; a lag within the skew bound is launcher/controller clock skew
    /// and is accepted. Excessive future leads are rejected by policy rather than
    /// waited out.
    #[error("hub locator record is stale or future-dated beyond the tolerated clock skew")]
    Stale,
    /// The record's publication timestamp is ahead of the reader's clock, by at
    /// most [`MAX_CLOCK_SKEW_MS`]. This leg compares `published` against the
    /// reader's `now` only — the launch instant is not consulted here. Transient:
    /// the unchanged record becomes acceptable once the reader's clock catches up,
    /// so poll it under the caller's connect deadline (see
    /// [`HubLocatorError::is_transient`]).
    #[error("hub locator record is not yet current on this host's clock (cross-host clock skew)")]
    ClockBehind,
    /// Safe endpoint-file operations failed; no path or record contents are echoed.
    #[error("hub locator filesystem operation failed: {0}")]
    Io(#[from] std::io::Error),
    /// The filesystem implementation is deliberately not weakened on other platforms.
    #[error("safe SLURM endpoint files require Linux")]
    UnsupportedPlatform,
}

impl HubLocatorError {
    /// Whether the caller should retry this locator under its connect deadline.
    /// Only [`HubLocatorError::ClockBehind`] qualifies; every other error is terminal.
    pub fn is_transient(&self) -> bool {
        matches!(self, Self::ClockBehind)
    }
}

/// Public identity fence. None of these fields is an admission token.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlurmRunScope {
    job_id: String,
    step_id: String,
    run_id: String,
}

impl SlurmRunScope {
    /// Construct a job/step/run fence from public launcher identifiers.
    pub fn new(job_id: &str, step_id: &str, run_id: &str) -> Result<Self, HubLocatorError> {
        for value in [job_id, step_id, run_id] {
            if value.is_empty()
                || value.len() > 64
                || !value
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"_-.+".contains(&b))
                || matches!(value, "." | "..")
            {
                return Err(HubLocatorError::Invalid("job/step/run identity"));
            }
        }
        Ok(Self {
            job_id: job_id.to_owned(),
            step_id: step_id.to_owned(),
            run_id: run_id.to_owned(),
        })
    }

    /// Collision-free filename even if identifiers themselves contain separators.
    pub fn file_name(&self) -> String {
        format!(
            "aiperf-hub-j{}-{}-s{}-{}-r{}-{}.endpoint",
            self.job_id.len(),
            self.job_id,
            self.step_id.len(),
            self.step_id,
            self.run_id.len(),
            self.run_id,
        )
    }
}

/// Freshness bounds for a public endpoint record, inclusive at both ends.
///
/// The two timestamps come from different hosts' clocks, so each bound tolerates
/// [`MAX_CLOCK_SKEW_MS`] of cross-host skew: `not_before` is the launcher's
/// launch instant and `now` is the reader's clock, while the record's own
/// `published` timestamp is the controller's clock.
#[derive(Clone, Copy, Debug)]
pub struct RecordFreshness {
    /// The launcher's launch instant, on the LAUNCHER's clock. A publication
    /// behind it by at most [`MAX_CLOCK_SKEW_MS`] is accepted as launcher/
    /// controller skew; the earliest accepted publication is therefore
    /// `not_before_unix_ms - MAX_CLOCK_SKEW_MS`.
    pub not_before_unix_ms: u64,
    /// Current caller-clock timestamp. A record future-dated within
    /// [`MAX_CLOCK_SKEW_MS`] is transient; beyond it, the record is refused.
    pub now_unix_ms: u64,
}

/// Public endpoint record, with no credential fields or extensible payload map.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PublicHubRecord {
    scope: SlurmRunScope,
    host: String,
    port: u16,
    published_unix_ms: u64,
}

impl PublicHubRecord {
    /// Create a record only after the controller has successfully bound `port`.
    pub fn new(
        scope: SlurmRunScope,
        host: &str,
        port: u16,
        published_unix_ms: u64,
    ) -> Result<Self, HubLocatorError> {
        validate_host(host)?;
        if port == 0 {
            return Err(HubLocatorError::Invalid("published port"));
        }
        Ok(Self {
            scope,
            host: host.to_owned(),
            port,
            published_unix_ms,
        })
    }

    /// The credential-free coordinate to pass to the existing transport parser.
    pub fn coordinate(&self) -> String {
        tcp_coordinate(&self.host, self.port)
    }

    /// Encode the bounded, strict v1 public format.
    pub fn encode(&self) -> Vec<u8> {
        format!(
            "AIPERF_HUB_LOCATOR_V1\n{}\n{}\n{}\n{}\n{}\n{}\n",
            self.scope.job_id,
            self.scope.step_id,
            self.scope.run_id,
            self.host,
            self.port,
            self.published_unix_ms,
        )
        .into_bytes()
    }

    /// Decode, fence and freshness-check one complete record. Extra fields fail closed.
    pub fn decode(
        bytes: &[u8],
        expected_scope: &SlurmRunScope,
        expected_host: &str,
        freshness: RecordFreshness,
    ) -> Result<Self, HubLocatorError> {
        if bytes.len() > MAX_RECORD_BYTES {
            return Err(HubLocatorError::Invalid("record size"));
        }
        let text =
            std::str::from_utf8(bytes).map_err(|_| HubLocatorError::Invalid("record encoding"))?;
        let fields: Vec<_> = text.split('\n').collect();
        if fields.len() != 8 || fields[0] != "AIPERF_HUB_LOCATOR_V1" || !fields[7].is_empty() {
            return Err(HubLocatorError::Invalid("record framing/version"));
        }
        let scope = SlurmRunScope::new(fields[1], fields[2], fields[3])?;
        let record = Self::new(
            scope,
            fields[4],
            parse_port(fields[5])?,
            parse_decimal(fields[6]).ok_or(HubLocatorError::Invalid("publication timestamp"))?,
        )?;
        if &record.scope != expected_scope || record.host != expected_host {
            return Err(HubLocatorError::WrongScope);
        }
        // Freshness lower bound. `not_before` is read from the LAUNCHER's clock
        // and `published` from the CONTROLLER's, so cross-host skew applies here
        // in the direction the upper bound below does not cover: a launcher
        // clock ahead of the controller's makes a freshly published record look
        // like it predates the launch. Absorb that within the same
        // [`MAX_CLOCK_SKEW_MS`] bound rather than failing the run. This leg
        // cannot be transient — both timestamps are fixed, so polling never
        // makes the record fresh — so a within-bound lag is accepted outright.
        // Beyond the bound the lag is not plausibly this launch's launcher/
        // controller skew, so the publication is refused as `Stale`. This is a
        // plausibility bound, not an incarnation test: another run's record is
        // already rejected by the scope/host fence above (and normally lives in a
        // different file), and endpoint files are never replaced, so a refusal
        // here cannot self-heal.
        match freshness
            .not_before_unix_ms
            .checked_sub(record.published_unix_ms)
        {
            Some(lag) if lag > MAX_CLOCK_SKEW_MS => return Err(HubLocatorError::Stale),
            // `published >= not_before` (the ordinary case), or a lag within the
            // tolerated launcher/controller skew.
            _ => {}
        }
        // Skew leg: a publication ahead of the reader's clock by at most the bound
        // self-heals as that clock advances; a larger lead is refused outright.
        match record.published_unix_ms.checked_sub(freshness.now_unix_ms) {
            None | Some(0) => Ok(record),
            Some(lead) if lead <= MAX_CLOCK_SKEW_MS => Err(HubLocatorError::ClockBehind),
            Some(_) => Err(HubLocatorError::Stale),
        }
    }
}

/// A public endpoint file below a pre-existing, launcher-owned shared job directory.
/// The directory must be absolute, owned by the effective user and not writable
/// by group/other. Every directory component and the file are opened no-follow.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EndpointFile {
    directory: PathBuf,
    scope: SlurmRunScope,
    host: String,
}

impl EndpointFile {
    /// Describe a locator; this does no filesystem I/O and creates no directories.
    pub fn new(
        directory: &Path,
        scope: SlurmRunScope,
        host: &str,
    ) -> Result<Self, HubLocatorError> {
        validate_host(host)?;
        if !directory.is_absolute()
            || directory.components().any(|c| {
                !matches!(
                    c,
                    std::path::Component::RootDir | std::path::Component::Normal(_)
                )
            })
        {
            return Err(HubLocatorError::Invalid("shared job directory"));
        }
        Ok(Self {
            directory: directory.to_owned(),
            scope,
            host: host.to_owned(),
        })
    }

    /// Public path, useful for launcher diagnostics; it contains no secrets.
    pub fn path(&self) -> PathBuf {
        self.directory.join(self.scope.file_name())
    }

    /// Atomically publish a complete record without replacing any existing entry.
    /// The caller retains the listening socket. Existing/stale files are never removed.
    /// An I/O error after linking can leave a complete destination; do not retry by
    /// overwriting it. Use a fresh run incarnation for a new launch.
    pub fn publish(&self, bound_port: u16, published_unix_ms: u64) -> Result<(), HubLocatorError> {
        let record = PublicHubRecord::new(
            self.scope.clone(),
            &self.host,
            bound_port,
            published_unix_ms,
        )?;
        #[cfg(target_os = "linux")]
        {
            filesystem::publish(self, &record.encode())
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = record;
            Err(HubLocatorError::UnsupportedPlatform)
        }
    }

    /// Read at most one bounded regular file. `None` means only that it is not
    /// published yet. Poll `None` and [`HubLocatorError::is_transient`] errors
    /// (bounded cross-host clock skew) under the caller's connect deadline; every
    /// other error (including wrong scope/stale data) is terminal, not a reason
    /// to downgrade.
    /// O_NONBLOCK prevents FIFO opens from waiting for a writer. As with any
    /// synchronous filesystem operation, a stalled network filesystem can still
    /// delay a syscall; callers needing runtime isolation should use their I/O pool.
    pub fn read_once(&self, freshness: RecordFreshness) -> Result<Option<String>, HubLocatorError> {
        #[cfg(target_os = "linux")]
        {
            filesystem::read_once(self)?
                .map(|bytes| {
                    PublicHubRecord::decode(&bytes, &self.scope, &self.host, freshness)
                        .map(|record| record.coordinate())
                })
                .transpose()
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = freshness;
            Err(HubLocatorError::UnsupportedPlatform)
        }
    }
}

/// A worker's location source; no variant contains a bind request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HubLocator {
    /// Existing explicit local/Kubernetes coordinate, unchanged after validation.
    Explicit(String),
    /// SLURM controller publishes its actual ephemeral port here after binding.
    EndpointFile(EndpointFile),
}

impl HubLocator {
    /// Preserve a public `tcp://HOST:PORT` or `uds://PATH` coordinate unchanged.
    pub fn explicit(coordinate: &str) -> Result<Self, HubLocatorError> {
        validate_coordinate(coordinate)?;
        Ok(Self::Explicit(coordinate.to_owned()))
    }

    /// Resolve once, without clocks, sleeps or runtime dependencies.
    pub fn read_once(&self, freshness: RecordFreshness) -> Result<Option<String>, HubLocatorError> {
        match self {
            Self::Explicit(coordinate) => Ok(Some(coordinate.clone())),
            Self::EndpointFile(file) => file.read_once(freshness),
        }
    }
}

/// Controller-only bind selection. Never use this to construct a worker port.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HubBinding {
    /// Explicit or SLURM-reserved port. A failed bind must fail the launch.
    Port(u16),
    /// Bind port zero, keep the listener alive, then publish its actual port.
    Ephemeral(EndpointFile),
}

/// This task's SLURM decision: only rank zero receives a bind request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SlurmHubPlan {
    /// Rank zero binds before accepting workers or publishing an endpoint file.
    Bind(HubBinding),
    /// Worker ranks locate the listener; they never choose an ephemeral port.
    Locate(HubLocator),
}

impl SlurmHubPlan {
    /// Select explicit port, then the first SLURM-reserved port, then port-zero
    /// publication. Present malformed/empty overrides or reservations fail closed.
    /// `topology` retains the existing rank-zero host and nodelist precedence.
    pub fn new(
        topology: &SlurmTopology,
        explicit_port: Option<&str>,
        reserved_ports: Option<&str>,
        shared_job_directory: &Path,
        scope: SlurmRunScope,
    ) -> Result<Self, HubLocatorError> {
        validate_host(topology.controller_host())?;
        let port = match explicit_port {
            Some(raw) => Some(parse_port(raw.trim())?),
            None => reserved_ports.map(reserved_controller_port).transpose()?,
        };
        match (topology.is_controller(), port) {
            (true, Some(port)) => Ok(Self::Bind(HubBinding::Port(port))),
            (false, Some(port)) => Ok(Self::Locate(HubLocator::explicit(&tcp_coordinate(
                topology.controller_host(),
                port,
            ))?)),
            (is_controller, None) => {
                let file =
                    EndpointFile::new(shared_job_directory, scope, topology.controller_host())?;
                if is_controller {
                    Ok(Self::Bind(HubBinding::Ephemeral(file)))
                } else {
                    Ok(Self::Locate(HubLocator::EndpointFile(file)))
                }
            }
        }
    }

    /// Environment adapter; non-Unicode values fail instead of acting absent.
    pub fn from_env(
        topology: &SlurmTopology,
        shared_job_directory: &Path,
        scope: SlurmRunScope,
    ) -> Result<Self, HubLocatorError> {
        let get = |name| match std::env::var(name) {
            Ok(value) => Ok(Some(value)),
            Err(std::env::VarError::NotPresent) => Ok(None),
            Err(_) => Err(HubLocatorError::Invalid("environment encoding")),
        };
        let explicit = get(CONTROLLER_PORT_ENV)?;
        let reserved = get(RESERVED_PORTS_ENV)?;
        Self::new(
            topology,
            explicit.as_deref(),
            reserved.as_deref(),
            shared_job_directory,
            scope,
        )
    }
}

/// Validate SLURM's comma-separated decimal ports and inclusive ranges, and use
/// its first listed port for rank zero. Unknown syntax, overlap, zero, overflow,
/// descending ranges and trailing separators are rejected, even after port one.
pub fn reserved_controller_port(raw: &str) -> Result<u16, HubLocatorError> {
    let raw = raw.trim();
    if raw.is_empty() || raw.len() > 65_536 {
        return Err(HubLocatorError::Invalid("reserved ports"));
    }
    let mut seen = std::collections::BTreeSet::new();
    let mut first = None;
    for item in raw.split(',') {
        let (lo, hi) = match item.split_once('-') {
            Some((lo, hi)) => (parse_port(lo)?, parse_port(hi)?),
            None => {
                let port = parse_port(item)?;
                (port, port)
            }
        };
        if lo > hi {
            return Err(HubLocatorError::Invalid("reserved port range"));
        }
        first.get_or_insert(lo);
        for port in lo..=hi {
            if !seen.insert(port) {
                return Err(HubLocatorError::Invalid("duplicate reserved port"));
            }
        }
    }
    first.ok_or(HubLocatorError::Invalid("reserved ports"))
}

fn parse_decimal<T: std::str::FromStr>(raw: &str) -> Option<T> {
    if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    raw.parse().ok()
}

fn parse_port(raw: &str) -> Result<u16, HubLocatorError> {
    // Delegate to the shared `AIPERF_CONTROLLER_PORT` grammar owner so the SLURM
    // and Kubernetes reads of the variable cannot drift apart.
    parse_controller_port(raw).map_err(|_| HubLocatorError::Invalid("port"))
}

fn validate_host(host: &str) -> Result<(), HubLocatorError> {
    let is_ipv6 = host.parse::<std::net::Ipv6Addr>().is_ok();
    let is_hostname = !host.is_empty()
        && host.len() <= 253
        && host
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-._".contains(&b))
        && host.bytes().any(|b| b.is_ascii_alphanumeric());
    if is_ipv6 || is_hostname {
        Ok(())
    } else {
        Err(HubLocatorError::Invalid("controller host"))
    }
}

fn tcp_coordinate(host: &str, port: u16) -> String {
    if host.contains(':') {
        format!("tcp://[{host}]:{port}")
    } else {
        format!("tcp://{host}:{port}")
    }
}

fn validate_coordinate(coordinate: &str) -> Result<(), HubLocatorError> {
    if coordinate.len() > MAX_RECORD_BYTES || coordinate.bytes().any(|b| b.is_ascii_control()) {
        return Err(HubLocatorError::Invalid("explicit coordinate"));
    }
    if let Some(path) = coordinate.strip_prefix("uds://") {
        return if !path.is_empty() {
            Ok(())
        } else {
            Err(HubLocatorError::Invalid("UDS coordinate"))
        };
    }
    let address = coordinate
        .strip_prefix("tcp://")
        .ok_or(HubLocatorError::Invalid("coordinate scheme"))?;
    let (host, port) = address
        .rsplit_once(':')
        .ok_or(HubLocatorError::Invalid("TCP coordinate"))?;
    let host = if let Some(host) = host.strip_prefix('[').and_then(|h| h.strip_suffix(']')) {
        host.parse::<std::net::Ipv6Addr>()
            .map_err(|_| HubLocatorError::Invalid("IPv6 coordinate"))?;
        host
    } else {
        if host.contains(':') {
            return Err(HubLocatorError::Invalid("unbracketed IPv6 coordinate"));
        }
        host
    };
    validate_host(host)?;
    parse_port(port)?;
    Ok(())
}
