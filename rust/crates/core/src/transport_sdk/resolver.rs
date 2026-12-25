// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Clock-injected DNS resolution and caching.
//!
//! Hostname cache hits skip lookup timing; misses record both the cache event
//! and resolver bracket. IP literals bypass hostname lookup and caching without
//! adding DNS trace events, while retaining address-family validation.
//!
//! The resolver also owns the oracle's address-family policy
//! ([`IpVersion`], `AIPERF_HTTP_IP_VERSION`): the family is applied to a
//! hostname's resolved addresses before they are cached or dialed, which is
//! where the oracle's `aiohttp.TCPConnector(family=...)` applies it.

use std::cell::RefCell;
use std::collections::HashMap;
use std::net::SocketAddr;
use std::rc::Rc;

use crate::clock::Clock;
use crate::env::EnvError;
use async_trait::async_trait;

use crate::model::exchange::measure::ErrorDetails;
use crate::model::exchange::measure::ErrorKind;
use crate::model::exchange::measure::FailureClass;
use crate::model::exchange::measure::TraceData;

// The exact IP-literal bracket strip is owned by `crate::fsio::net` (shared
// with the audited call sites); the seam applies it unchanged.
use crate::fsio::net::strip_ip_literal_brackets;

/// Name of the `AIPERF_HTTP_IP_VERSION` env var.
///
/// @env type: enum
/// @env default: 4
/// @env description: Address family for HTTP/WebSocket inference connections, mirroring Python AIPerf's `Environment.HTTP.IP_VERSION` (`family=` on its aiohttp connector). `4` keeps only IPv4 results (the default, `AF_INET`), `6` keeps only IPv6 (`AF_INET6`), `auto` keeps both (`AF_UNSPEC`). Applied to a hostname's resolved addresses before they are cached or dialed. An IP-literal host is dialed as written under the unset default: Python AIPerf instead drops a literal outside the selected family and fails with an internal `AssertionError`, which native deliberately does not reproduce. An authored `4`/`6` that contradicts the literal is reported instead of silently ignored. Only the exact spellings `4`/`6`/`auto` are accepted; an invalid or non-Unicode value fails every resolution and is rejected at CLI startup (Python AIPerf's settings model rejects it at import) rather than silently reverting to the default. Read when a transport builds its resolver and per standalone connection establishment, not per pooled request. Applied to the proxy host a WebSocket `CONNECT` tunnel dials (the proxy resolves the origin, so the origin is not resolved locally). Not applied to gRPC, or to the Hugging Face tokenizer download.
const IP_VERSION_ENV: &str = "AIPERF_HTTP_IP_VERSION";

/// The address family forced on inference connections.
///
/// The oracle's `Environment.HTTP.IP_VERSION` setting, which it maps to the
/// `family=` argument of every `aiohttp.TCPConnector` it creates
/// (built by the oracle's HTTP transport defaults). The family is
/// applied to a hostname's resolved addresses, which is where the oracle's
/// family-scoped `getaddrinfo` applies it.
///
/// # Deliberate divergence: IP-literal hosts
///
/// The oracle filters a literal too, and the result is a crash rather than a
/// connection error: `_resolve_host` returns the literal stamped with
/// `family`, then `_convert_hosts_to_addr_infos` recomputes the family from
/// the literal and drops the mismatch (`aiohttp/connector.py`),
/// leaving an empty address list that trips `assert last_exc is not None`
/// there. Under the oracle's default `4`, a `[::1]` endpoint
/// therefore raises `AssertionError`. Native dials the literal as written
/// instead of reproducing that crash: the setting selects the family for
/// *hostname* resolution, which is what a user choosing `4`/`6`/`auto` is
/// asking for, and a literal already states its own family.
///
/// An **authored** `4`/`6` that contradicts the literal is different: silently
/// dialing the other family is the kind of ignore this setting exists to
/// prevent, so it is reported. Only the unset default keeps the literal, where
/// there is no authored intent to contradict.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum IpVersion {
    /// IPv4 only (`AF_INET`), the oracle's default.
    #[default]
    V4,
    /// IPv6 only (`AF_INET6`).
    V6,
    /// The system chooses (`AF_UNSPEC`).
    Auto,
}

impl IpVersion {
    /// Parse the oracle's exact accepted spellings.
    ///
    /// The oracle declares `IP_VERSION: Literal["4", "6", "auto"]`, so any
    /// other spelling — including `AUTO` or `IPv4` — is a settings-validation
    /// failure rather than a value the connector accepts.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "4" => Some(Self::V4),
            "6" => Some(Self::V6),
            "auto" => Some(Self::Auto),
            _ => None,
        }
    }

    /// Read `AIPERF_HTTP_IP_VERSION` from this process's environment.
    ///
    /// Unset keeps the oracle default; a set-but-invalid or non-Unicode value
    /// is an error, never a silent fallback.
    pub fn from_env() -> Result<Self, EnvError> {
        Self::from_env_with_origin().map(|(family, _authored)| family)
    }

    /// Read `AIPERF_HTTP_IP_VERSION` and report whether it was authored.
    ///
    /// [`from_env`](Self::from_env) alone cannot tell the unset default (`4`)
    /// from an explicit `4`, and the two behave differently for an IP-literal
    /// host: the default keeps the literal (the oracle would crash on it),
    /// while an authored family that contradicts the literal is a silent-ignore
    /// the operator asked us not to perform.
    pub fn from_env_with_origin() -> Result<(Self, bool), EnvError> {
        match crate::env::read_raw(IP_VERSION_ENV)? {
            None => Ok((Self::default(), false)),
            Some(value) => Self::parse(&value)
                .map(|family| (family, true))
                .ok_or_else(|| {
                    EnvError::new(
                        IP_VERSION_ENV,
                        "expected one of 4, 6, auto (Python AIPerf's IP_VERSION literal)",
                    )
                }),
        }
    }

    /// Whether `address` belongs to this family. `Auto` keeps everything.
    #[must_use]
    pub fn keeps(self, address: &SocketAddr) -> bool {
        match self {
            Self::V4 => address.is_ipv4(),
            Self::V6 => address.is_ipv6(),
            Self::Auto => true,
        }
    }

    /// The oracle's spelling of this family (`4`, `6`, `auto`).
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::V4 => "4",
            Self::V6 => "6",
            Self::Auto => "auto",
        }
    }
}

/// Raw hostname lookup seam beneath transport-owned cache policy.
#[async_trait(?Send)]
pub trait HostLookup {
    /// Resolve `host:port` and return all addresses in system preference order.
    async fn lookup(&self, host: &str, port: u16) -> Result<Vec<SocketAddr>, ErrorDetails>;
}

/// Tokio reactor-backed system hostname lookup.
#[derive(Debug, Default)]
pub struct TokioHostLookup;

#[async_trait(?Send)]
impl HostLookup for TokioHostLookup {
    async fn lookup(&self, host: &str, port: u16) -> Result<Vec<SocketAddr>, ErrorDetails> {
        let addrs = tokio::net::lookup_host((strip_ip_literal_brackets(host), port))
            .await
            .map_err(|error| {
                ErrorDetails {
                    kind: ErrorKind::Connect,
                    code: None,
                    message: format!("dns: {error}"),
                    cause: None,
                    cause_chain: None,
                    response_observation: None,
                    timeout_deadline: None,
                    report_type_override: None,
                }
                .caused_by("std::io::Error", &error)
                .classified(FailureClass::Dns)
            })?;
        let addresses: Vec<_> = addrs.collect();
        if addresses.is_empty() {
            Err(ErrorDetails::other(format!("no address for {host}")).classified(FailureClass::Dns))
        } else {
            Ok(addresses)
        }
    }
}

/// DNS policy seam used by connection establishment.
#[async_trait(?Send)]
pub trait DnsResolver {
    /// Resolve one endpoint while adding cache/lookup facts to `trace`.
    ///
    /// `dns_cache_ttl_ns` is the caller's cache policy: `None` disables
    /// caching. Taken directly rather than as a transport's config struct, so
    /// every transport can share one resolver.
    async fn resolve(
        &self,
        host: &str,
        port: u16,
        dns_cache_ttl_ns: Option<i64>,
        clock: &Rc<dyn Clock>,
        trace: &mut TraceData,
    ) -> Result<Vec<SocketAddr>, ErrorDetails>;
}

#[derive(Debug, Clone)]
struct CachedAddress {
    addresses: Vec<SocketAddr>,
    cached_at_ns: i64,
}

/// Per-transport DNS cache over an injected hostname lookup implementation.
pub struct CachingDnsResolver {
    lookup: Rc<dyn HostLookup>,
    family: IpVersion,
    /// Whether `family` came from an authored value rather than the default.
    ///
    /// An IP-literal host keeps its own family either way, but an authored
    /// family that contradicts the literal is reported instead of silently
    /// ignored.
    family_explicit: bool,
    /// A rejected `AIPERF_HTTP_IP_VERSION`, retained so every resolution fails
    /// instead of proceeding under a family the operator did not author.
    env_error: Option<String>,
    entries: RefCell<HashMap<(String, u16), CachedAddress>>,
}

impl CachingDnsResolver {
    /// Build a cache over `lookup` with the oracle's default address family.
    ///
    /// Production transports build through [`Self::default`], which reads
    /// `AIPERF_HTTP_IP_VERSION`; this constructor is for callers that want the
    /// oracle default without the environment, and for tests that then set an
    /// explicit family with [`Self::with_family`].
    pub fn new(lookup: Rc<dyn HostLookup>) -> Self {
        Self::build(lookup, IpVersion::default(), false)
    }

    /// Build a cache over `lookup` forcing `family`.
    ///
    /// A forced family counts as authored, so an IP-literal host in the other
    /// family is reported rather than silently dialed.
    pub fn with_family(lookup: Rc<dyn HostLookup>, family: IpVersion) -> Self {
        Self::build(lookup, family, true)
    }

    fn build(lookup: Rc<dyn HostLookup>, family: IpVersion, family_explicit: bool) -> Self {
        Self {
            lookup,
            family,
            family_explicit,
            env_error: None,
            entries: RefCell::new(HashMap::new()),
        }
    }

    /// The family this resolver enforces.
    ///
    /// The introspection point for the effective policy: the environment
    /// tests use it to observe that [`Self::default`] wired the variable
    /// through, and a caller that wants to report the policy it is running
    /// under reads it here rather than re-reading the environment.
    #[must_use]
    pub fn family(&self) -> IpVersion {
        self.family
    }

    /// Apply the family to one hostname's resolved addresses.
    ///
    /// An IP-literal host is returned unchanged; see [`IpVersion`] for why
    /// native deliberately does not reproduce the oracle's literal filter,
    /// which turns a mismatched-family literal into an `AssertionError`. A
    /// filter that removes every address fails the resolution as a
    /// connect-phase DNS failure, which is what the oracle's family-scoped
    /// `getaddrinfo` reports for a host with no address in the requested
    /// family.
    fn apply_family(
        &self,
        host: &str,
        port: u16,
        addresses: Vec<SocketAddr>,
    ) -> Result<Vec<SocketAddr>, ErrorDetails> {
        if let Ok(literal) = host.parse::<std::net::IpAddr>() {
            // An authored family that contradicts the literal is a
            // silent-ignore, so report it. The unset default keeps the literal
            // (the oracle would crash on it), which is the documented
            // divergence in [`IpVersion`].
            if self.family_explicit {
                let address = SocketAddr::new(literal, port);
                if !self.family.keeps(&address) {
                    return Err(ErrorDetails {
                        kind: ErrorKind::Connect,
                        code: None,
                        message: format!(
                            "{IP_VERSION_ENV}={} was authored but {host} is an IPv{} literal; \
                             a literal already states its own family",
                            self.family.as_str(),
                            if literal.is_ipv4() { 4 } else { 6 },
                        ),
                        cause: None,
                        cause_chain: None,
                        response_observation: None,
                        timeout_deadline: None,
                        report_type_override: None,
                    }
                    .classified(FailureClass::Dns));
                }
            }
            return Ok(addresses);
        }
        let kept: Vec<SocketAddr> = addresses
            .into_iter()
            .filter(|address| self.family.keeps(address))
            .collect();
        if kept.is_empty() {
            // A connect-phase failure like a real lookup miss, so the shared
            // retry policy treats both alike; the exported type stays the
            // oracle's DNS class.
            return Err(ErrorDetails {
                kind: ErrorKind::Connect,
                code: None,
                message: format!(
                    "no address in IP family {} for {host}:{port}; set {IP_VERSION_ENV} to 4, 6, or auto",
                    self.family.as_str()
                ),
                cause: None,
                cause_chain: None,
                response_observation: None,
                timeout_deadline: None,
                report_type_override: None,
            }
            .classified(FailureClass::Dns));
        }
        Ok(kept)
    }

    fn cached(
        &self,
        key: &(String, u16),
        now_ns: i64,
        ttl_ns: Option<i64>,
    ) -> Option<Vec<SocketAddr>> {
        {
            let entries = self.entries.borrow();
            let cached = entries.get(key)?;
            let expired = ttl_ns
                .filter(|ttl| *ttl >= 0)
                .is_some_and(|ttl| now_ns.saturating_sub(cached.cached_at_ns) >= ttl);
            if !expired {
                return Some(cached.addresses.clone());
            }
        }
        self.entries.borrow_mut().remove(key);
        None
    }
}

impl Default for CachingDnsResolver {
    /// Build the production resolver: the system lookup under the address
    /// family `AIPERF_HTTP_IP_VERSION` names.
    ///
    /// A rejected value is retained rather than defaulted away, so every
    /// resolution fails with the variable's diagnostic. The oracle's settings
    /// model rejects such a value at startup; a native library embedding that
    /// skips that check still never runs under a family nobody authored.
    fn default() -> Self {
        match IpVersion::from_env_with_origin() {
            Ok((family, family_explicit)) => {
                Self::build(Rc::new(TokioHostLookup), family, family_explicit)
            }
            Err(error) => Self {
                lookup: Rc::new(TokioHostLookup),
                family: IpVersion::default(),
                family_explicit: false,
                env_error: Some(error.to_string()),
                entries: RefCell::new(HashMap::new()),
            },
        }
    }
}

#[async_trait(?Send)]
impl DnsResolver for CachingDnsResolver {
    async fn resolve(
        &self,
        host: &str,
        port: u16,
        dns_cache_ttl_ns: Option<i64>,
        clock: &Rc<dyn Clock>,
        trace: &mut TraceData,
    ) -> Result<Vec<SocketAddr>, ErrorDetails> {
        // URL authorities retain IPv6 brackets; literal handling consumes the
        // bare address. Invalid bracket spellings keep the lookup's refusal.
        let host = strip_ip_literal_brackets(host);
        if let Some(message) = &self.env_error {
            // A rejected address-family setting fails the resolution before any
            // lookup, so no request proceeds under an unauthored family.
            return Err(ErrorDetails::other(message.clone()));
        }
        if let Ok(literal) = host.parse::<std::net::IpAddr>() {
            // Literal parsing is not DNS work. Keep the authored-family guard,
            // but do not call the lookup/cache seam or add DNS trace events.
            return self.apply_family(host, port, vec![SocketAddr::new(literal, port)]);
        }
        let key = (host.to_ascii_lowercase(), port);
        let now_ns = clock.now_ns();
        // `None` is the caller saying "do not cache", which subsumes both a
        // disabled cache and an absent TTL.
        if dns_cache_ttl_ns.is_some()
            && let Some(address) = self.cached(&key, now_ns, dns_cache_ttl_ns)
        {
            trace.dns_cache_hit_ns = Some(now_ns);
            return Ok(address);
        }

        trace.dns_cache_miss_ns = Some(now_ns);
        trace.dns_lookup_start_ns = Some(clock.now_ns());
        let address = self.lookup.lookup(host, port).await?;
        trace.dns_lookup_end_ns = Some(clock.now_ns());
        // The family is applied before caching, exactly as the oracle's
        // family-scoped `getaddrinfo` returns an already-filtered list that
        // its DNS cache then stores.
        let address = self.apply_family(host, port, address)?;
        if dns_cache_ttl_ns.is_some() {
            self.entries.borrow_mut().insert(
                key,
                CachedAddress {
                    addresses: address.clone(),
                    cached_at_ns: clock.now_ns(),
                },
            );
        }
        Ok(address)
    }
}

/// The transport default DNS cache lifetime, matching `ClientConfig`'s.
pub const DEFAULT_DNS_CACHE_TTL_NS: Option<i64> = Some(300_000_000_000);

/// Resolve through a request-local cache using the default cache policy.
pub async fn resolve(
    host: &str,
    port: u16,
    clock: &Rc<dyn Clock>,
    trace: &mut TraceData,
) -> Result<Vec<SocketAddr>, ErrorDetails> {
    resolve_with_ttl(host, port, DEFAULT_DNS_CACHE_TTL_NS, clock, trace).await
}

/// Resolve through a request-local cache using an explicit cache policy.
///
/// Long-lived callers should inject one [`CachingDnsResolver`] through the
/// connection manager so later connections can observe cache hits.
pub async fn resolve_with_ttl(
    host: &str,
    port: u16,
    dns_cache_ttl_ns: Option<i64>,
    clock: &Rc<dyn Clock>,
    trace: &mut TraceData,
) -> Result<Vec<SocketAddr>, ErrorDetails> {
    CachingDnsResolver::default()
        .resolve(host, port, dns_cache_ttl_ns, clock, trace)
        .await
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use crate::clock::SimClock;

    use super::*;

    struct CountingLookup {
        calls: Cell<usize>,
        addresses: Vec<SocketAddr>,
    }

    #[async_trait(?Send)]
    impl HostLookup for CountingLookup {
        async fn lookup(&self, _host: &str, _port: u16) -> Result<Vec<SocketAddr>, ErrorDetails> {
            self.calls.set(self.calls.get() + 1);
            Ok(self.addresses.clone())
        }
    }

    struct RecordingLookup {
        hosts: RefCell<Vec<String>>,
        addresses: Vec<SocketAddr>,
    }

    #[async_trait(?Send)]
    impl HostLookup for RecordingLookup {
        async fn lookup(&self, host: &str, _port: u16) -> Result<Vec<SocketAddr>, ErrorDetails> {
            self.hosts.borrow_mut().push(host.to_owned());
            Ok(self.addresses.clone())
        }
    }

    #[test]
    fn literal_ip_resolution_has_no_dns_lookup_or_cache_trace() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        for (host, address, family) in [
            ("127.0.0.1", "127.0.0.1:8080", None),
            ("::1", "[::1]:8080", None),
            ("[::1]", "[::1]:8080", None),
            ("127.0.0.1", "127.0.0.1:8080", Some(IpVersion::V4)),
            ("::1", "[::1]:8080", Some(IpVersion::V6)),
            ("[::1]", "[::1]:8080", Some(IpVersion::V6)),
            ("127.0.0.1", "127.0.0.1:8080", Some(IpVersion::Auto)),
            ("::1", "[::1]:8080", Some(IpVersion::Auto)),
            ("[::1]", "[::1]:8080", Some(IpVersion::Auto)),
        ] {
            for ttl_ns in [None, Some(10)] {
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let address: SocketAddr = address.parse().unwrap();
                let lookup = Rc::new(CountingLookup {
                    calls: Cell::new(0),
                    addresses: vec![address],
                });
                let resolver = match family {
                    Some(family) => CachingDnsResolver::with_family(lookup.clone(), family),
                    None => CachingDnsResolver::new(lookup.clone()),
                };
                for _ in 0..2 {
                    let mut trace = TraceData::default();
                    let addresses = runtime
                        .block_on(resolver.resolve(host, 8080, ttl_ns, &clock, &mut trace))
                        .unwrap();
                    assert_eq!(
                        trace.dns_lookup_start_ns, None,
                        "IP literal {host} must not produce a DNS lookup event"
                    );
                    assert_eq!(trace.dns_lookup_end_ns, None);
                    assert_eq!(trace.dns_cache_hit_ns, None);
                    assert_eq!(trace.dns_cache_miss_ns, None);
                    assert_eq!(trace.dns_lookup(), Some(0));
                    assert_eq!(trace.dns_lookup_for_export(), None);
                    assert_eq!(addresses, vec![address]);
                    assert_eq!(lookup.calls.get(), 0);
                    assert!(resolver.entries.borrow().is_empty());
                }
            }
        }
    }

    #[test]
    fn literal_ip_resolution_preserves_prior_dns_trace_facts() {
        let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
        let lookup = Rc::new(CountingLookup {
            calls: Cell::new(0),
            addresses: Vec::new(),
        });
        let resolver = CachingDnsResolver::new(lookup.clone());
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let mut trace = TraceData {
            dns_cache_miss_ns: Some(5),
            dns_lookup_start_ns: Some(10),
            dns_lookup_end_ns: Some(25),
            ..TraceData::default()
        };
        let addresses = runtime
            .block_on(resolver.resolve("127.0.0.1", 8080, Some(10), &clock, &mut trace))
            .unwrap();
        assert_eq!(addresses, vec!["127.0.0.1:8080".parse().unwrap()]);
        assert_eq!(lookup.calls.get(), 0);
        assert_eq!(trace.dns_cache_miss_ns, Some(5));
        assert_eq!(trace.dns_lookup_start_ns, Some(10));
        assert_eq!(trace.dns_lookup_end_ns, Some(25));
        assert_eq!(trace.dns_lookup(), Some(15));
        assert_eq!(trace.dns_lookup_for_export(), Some(15));
    }

    #[test]
    fn sim_clock_dns_cache_records_miss_hit_and_ttl_expiry() {
        let clock = Rc::new(SimClock::new());
        let clock_dyn: Rc<dyn Clock> = clock.clone();
        let lookup = Rc::new(CountingLookup {
            calls: Cell::new(0),
            addresses: vec![
                "[::1]:8080".parse().unwrap(),
                "127.0.0.1:8080".parse().unwrap(),
            ],
        });
        // `Auto` keeps both families, so this pins the cache/trace behavior
        // independently of the address-family policy.
        let resolver = CachingDnsResolver::with_family(lookup.clone(), IpVersion::Auto);
        let ttl_ns = Some(10);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();

        let mut first = TraceData::default();
        let first_addresses = runtime
            .block_on(resolver.resolve("example.test", 8080, ttl_ns, &clock_dyn, &mut first))
            .unwrap();
        assert_eq!(first_addresses, lookup.addresses);
        assert_eq!(lookup.calls.get(), 1);
        assert_eq!(first.dns_cache_miss_ns, Some(0));
        assert_eq!(first.dns_cache_hit_ns, None);
        assert_eq!(first.dns_lookup_start_ns, Some(0));

        clock.advance_to(9);
        let mut second = TraceData::default();
        let cached_addresses = runtime
            .block_on(resolver.resolve("example.test", 8080, ttl_ns, &clock_dyn, &mut second))
            .unwrap();
        assert_eq!(cached_addresses, first_addresses);
        assert_eq!(lookup.calls.get(), 1);
        assert_eq!(second.dns_cache_hit_ns, Some(9));
        assert_eq!(second.dns_lookup_start_ns, None);

        clock.advance_to(10);
        let mut third = TraceData::default();
        runtime
            .block_on(resolver.resolve("example.test", 8080, ttl_ns, &clock_dyn, &mut third))
            .unwrap();
        assert_eq!(lookup.calls.get(), 2);
        assert_eq!(third.dns_cache_miss_ns, Some(10));
        assert_eq!(third.dns_cache_hit_ns, None);
    }

    /// URL authorities retain IPv6 brackets; both spellings resolve directly
    /// to the same socket address without entering DNS or its cache.
    #[test]
    fn bracketed_and_bare_ipv6_literals_bypass_dns_with_the_same_address() {
        let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
        let lookup = Rc::new(RecordingLookup {
            hosts: RefCell::new(Vec::new()),
            addresses: vec!["[::1]:8080".parse().unwrap()],
        });
        let resolver = CachingDnsResolver::new(lookup.clone());
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();

        let mut first = TraceData::default();
        let first_addresses = runtime
            .block_on(resolver.resolve("[::1]", 8080, Some(60), &clock, &mut first))
            .unwrap();
        assert_eq!(first_addresses, lookup.addresses);
        assert!(lookup.hosts.borrow().is_empty());
        assert_eq!(first.dns_cache_miss_ns, None);

        let mut second = TraceData::default();
        let second_addresses = runtime
            .block_on(resolver.resolve("::1", 8080, Some(60), &clock, &mut second))
            .unwrap();
        assert_eq!(second_addresses, first_addresses);
        assert!(lookup.hosts.borrow().is_empty());
        assert_eq!(second.dns_cache_hit_ns, None);
    }

    /// Bare hostnames and malformed bracket spellings pass to the lookup
    /// unchanged: the strip applies only to a single outer bracket pair around
    /// a string that parses as an IPv6 literal, and anything else keeps its
    /// own refusal at getaddrinfo. This uses a fake lookup, so it pins the
    /// seam's rewriting decision, not the system resolver's refusal behavior.
    #[test]
    fn non_literal_hosts_pass_through_unrewritten() {
        let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
        let lookup = Rc::new(RecordingLookup {
            hosts: RefCell::new(Vec::new()),
            addresses: vec!["127.0.0.1:8080".parse().unwrap()],
        });
        let resolver = CachingDnsResolver::new(lookup.clone());
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();

        for host in [
            "Example.TEST",
            "[::1",
            "[example.com]",
            "[[]]",
            "[[::1]]",
            "[fe80::1%eth0]",
        ] {
            let mut trace = TraceData::default();
            runtime
                .block_on(resolver.resolve(host, 8080, None, &clock, &mut trace))
                .unwrap();
        }
        assert_eq!(
            lookup.hosts.borrow().as_slice(),
            &[
                "Example.TEST".to_owned(),
                "[::1".to_owned(),
                "[example.com]".to_owned(),
                "[[]]".to_owned(),
                "[[::1]]".to_owned(),
                "[fe80::1%eth0]".to_owned(),
            ],
            "only a single bracket pair around a valid IPv6 literal is rewritten"
        );
    }

    /// The default resolver constructs literal socket addresses without DNS
    /// or a socket, so this control does not require an IPv6-capable target.
    /// The separate ignored socket witness exercises actual IPv6 dialing.
    #[test]
    fn default_resolver_resolves_bracketed_ipv6_literal_without_getaddrinfo() {
        let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
        let resolver = CachingDnsResolver::default();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        let mut trace = TraceData::default();
        let addresses = runtime
            .block_on(resolver.resolve("[::1]", 12345, Some(60), &clock, &mut trace))
            .expect("the bracketed literal strips to a parseable IPv6 address");
        assert!(
            addresses.iter().any(|address| address.ip().is_loopback()),
            "the bracketed literal resolves to loopback: {addresses:?}"
        );
        assert_eq!(trace.dns_lookup(), Some(0));
        assert_eq!(trace.dns_lookup_for_export(), None);
        assert_eq!(trace.dns_cache_miss_ns, None);
    }

    /// Exercise the raw Tokio lookup seam directly: its bracket normalization
    /// remains valid for callers that do not use the caching resolver's literal
    /// bypass. This only resolves an address; it does not bind an IPv6 socket.
    #[test]
    fn tokio_host_lookup_resolves_bracketed_ipv6_loopback() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let addresses = runtime
            .block_on(TokioHostLookup.lookup("[::1]", 12345))
            .expect("bracketed IPv6 loopback resolves where IPv6 loopback works");
        assert!(
            addresses.iter().any(|address| address.ip().is_loopback()),
            "the bracketed literal resolves to loopback: {addresses:?}"
        );
    }

    #[test]
    fn disabling_cache_forces_lookup_and_miss_facts() {
        let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
        let lookup = Rc::new(CountingLookup {
            calls: Cell::new(0),
            addresses: vec![
                "[::1]:8080".parse().unwrap(),
                "127.0.0.1:8080".parse().unwrap(),
            ],
        });
        let resolver = CachingDnsResolver::new(lookup.clone());
        let ttl_ns = None;
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();

        for _ in 0..2 {
            let mut trace = TraceData::default();
            runtime
                .block_on(resolver.resolve("example.test", 8080, ttl_ns, &clock, &mut trace))
                .unwrap();
            assert_eq!(trace.dns_cache_miss_ns, Some(0));
            assert_eq!(trace.dns_cache_hit_ns, None);
        }
        assert_eq!(lookup.calls.get(), 2);
    }

    /// The oracle declares `IP_VERSION: Literal["4", "6", "auto"]`, so only
    /// those exact spellings are settings values; a case variant such as
    /// `AUTO` is a validation failure, not an accepted alias.
    #[test]
    fn ip_version_parse_accepts_only_the_oracle_spellings() {
        assert_eq!(IpVersion::parse("4"), Some(IpVersion::V4));
        assert_eq!(IpVersion::parse("6"), Some(IpVersion::V6));
        assert_eq!(IpVersion::parse("auto"), Some(IpVersion::Auto));
        for rejected in ["", "AUTO", "Auto", "IPv4", "ipv4", "5", " 4", "4 "] {
            assert_eq!(IpVersion::parse(rejected), None, "must reject {rejected:?}");
        }
        assert_eq!(IpVersion::default(), IpVersion::V4, "the oracle default");
        assert_eq!(IpVersion::V4.as_str(), "4");
        assert_eq!(IpVersion::V6.as_str(), "6");
        assert_eq!(IpVersion::Auto.as_str(), "auto");
    }

    fn both_families() -> Rc<CountingLookup> {
        Rc::new(CountingLookup {
            calls: Cell::new(0),
            addresses: vec![
                "[::1]:8080".parse().unwrap(),
                "127.0.0.1:8080".parse().unwrap(),
            ],
        })
    }

    fn resolve_once(
        resolver: &CachingDnsResolver,
        host: &str,
    ) -> Result<Vec<SocketAddr>, ErrorDetails> {
        let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let mut trace = TraceData::default();
        runtime.block_on(resolver.resolve(host, 8080, None, &clock, &mut trace))
    }

    /// The family is applied to a hostname's resolved addresses: `4` keeps the
    /// IPv4 result, `6` the IPv6 result, and `auto` both — the oracle's
    /// `family=AF_INET/AF_INET6/AF_UNSPEC` on its aiohttp connector.
    #[test]
    fn hostname_resolution_keeps_only_the_selected_family() {
        let v4 = resolve_once(
            &CachingDnsResolver::with_family(both_families(), IpVersion::V4),
            "example.test",
        )
        .expect("the IPv4 result survives");
        assert_eq!(v4.len(), 1);
        assert!(v4[0].is_ipv4(), "{v4:?}");

        let v6 = resolve_once(
            &CachingDnsResolver::with_family(both_families(), IpVersion::V6),
            "example.test",
        )
        .expect("the IPv6 result survives");
        assert_eq!(v6.len(), 1);
        assert!(v6[0].is_ipv6(), "{v6:?}");

        let auto = resolve_once(
            &CachingDnsResolver::with_family(both_families(), IpVersion::Auto),
            "example.test",
        )
        .expect("auto keeps both results");
        assert_eq!(auto.len(), 2, "{auto:?}");
    }

    /// A host with no address in the requested family fails resolution as a
    /// connect-phase DNS failure, mirroring the oracle's family-scoped
    /// `getaddrinfo` (`ClientConnectorDNSError`), and the diagnostic names the
    /// knob so a user on an IPv6-only target can find the override.
    #[test]
    fn hostname_without_an_address_in_the_family_fails_as_dns() {
        let lookup = Rc::new(CountingLookup {
            calls: Cell::new(0),
            addresses: vec!["127.0.0.1:8080".parse().unwrap()],
        });
        let error = resolve_once(
            &CachingDnsResolver::with_family(lookup, IpVersion::V6),
            "example.test",
        )
        .expect_err("no IPv6 address exists for this host");
        assert_eq!(
            error.report_type_override,
            Some(crate::model::exchange::measure::ReportTypeOverride::Class(
                FailureClass::Dns
            ))
        );
        assert_eq!(
            error.kind,
            ErrorKind::Connect,
            "a family-exhausted lookup is a connect-phase failure like a real DNS miss"
        );
        assert!(
            error.message.contains("IP family 6"),
            "the diagnostic names the family: {}",
            error.message
        );
        assert!(
            error.message.contains(IP_VERSION_ENV),
            "the diagnostic names the override: {}",
            error.message
        );
    }

    /// An IP-literal host bypasses the family filter. This is a deliberate
    /// native divergence, not oracle parity: the oracle filters the literal
    /// and crashes with `AssertionError` (see [`IpVersion`]).
    #[test]
    fn ip_literal_hosts_bypass_the_family_filter() {
        // The unset default keeps the literal; the oracle would crash on it.
        let lookup = Rc::new(CountingLookup {
            calls: Cell::new(0),
            addresses: vec!["[::1]:8080".parse().unwrap()],
        });
        let addresses = resolve_once(&CachingDnsResolver::new(lookup), "[::1]")
            .expect("the IPv6 literal is kept under the default family");
        assert_eq!(addresses, vec!["[::1]:8080".parse().unwrap()]);
    }

    /// An authored family that contradicts the literal is reported, not
    /// silently ignored.
    #[test]
    fn an_authored_family_rejects_a_contradicting_ip_literal() {
        for (host, family) in [
            ("127.0.0.1", IpVersion::V6),
            ("::1", IpVersion::V4),
            ("[::1]", IpVersion::V4),
        ] {
            let lookup = Rc::new(CountingLookup {
                calls: Cell::new(0),
                addresses: Vec::new(),
            });
            let error = resolve_once(
                &CachingDnsResolver::with_family(lookup.clone(), family),
                host,
            )
            .expect_err("an authored family must not silently dial a conflicting literal");
            assert!(
                error.message.contains(&format!(
                    "AIPERF_HTTP_IP_VERSION={} was authored",
                    family.as_str()
                )),
                "{}",
                error.message
            );
            assert_eq!(lookup.calls.get(), 0);
        }
    }

    /// The production resolver reads `AIPERF_HTTP_IP_VERSION`.
    #[test]
    fn default_resolver_reads_ip_version_from_the_environment() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::default_resolver_reads_ip_version_from_the_environment"
            ),
            &[(IP_VERSION_ENV, Some("6"))],
        ) {
            return;
        }
        assert_eq!(IpVersion::from_env().unwrap(), IpVersion::V6);
        assert_eq!(CachingDnsResolver::default().family(), IpVersion::V6);
    }

    /// A value outside the oracle's `Literal["4", "6", "auto"]` fails every
    /// resolution instead of silently reverting to the default family.
    #[test]
    fn invalid_ip_version_fails_resolution_instead_of_defaulting() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::invalid_ip_version_fails_resolution_instead_of_defaulting"
            ),
            &[(IP_VERSION_ENV, Some("AUTO"))],
        ) {
            return;
        }
        let error = IpVersion::from_env().expect_err("a case variant is not a settings value");
        assert_eq!(error.var(), IP_VERSION_ENV);

        let resolver = CachingDnsResolver::default();
        for host in ["example.test", "127.0.0.1", "[::1]"] {
            let error = resolve_once(&resolver, host)
                .expect_err("a rejected setting must not resolve even an IP literal");
            assert!(
                error.message.contains(IP_VERSION_ENV),
                "the diagnostic names the variable: {}",
                error.message
            );
        }
    }
}
