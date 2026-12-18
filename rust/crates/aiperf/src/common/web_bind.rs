// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Where a local web surface binds, and which `Host`/`Origin` authorities that
//! bind admits.
//!
//! Both local servers (the `profile`/sweep dashboard and the eval viewer)
//! bind exactly the caller's host and
//! port and then validate the request's `Host` header against the authorities
//! that bind admits. One owner for that rule keeps the two from drifting: a
//! second implementation of the admission set is a security bug waiting for the
//! day one of them is tightened.

/// The host a caller passes for the default loopback bind. A server never
/// infers a host: this constant is the caller's default, not the server's.
pub const DEFAULT_HOST: &str = "127.0.0.1";

/// The canonical loopback spellings. They name the same interface, so a bind on
/// one of them — or a wildcard bind — admits them all.
const LOOPBACK_SPELLINGS: [&str; 3] = ["127.0.0.1", "localhost", "[::1]"];

/// The port every client omits from an authority, because it is HTTP's default.
const DEFAULT_HTTP_PORT: u16 = 80;

/// Where a local web surface binds.
///
/// A caller-supplied host is an explicit exposure choice: these surfaces serve
/// run evidence with no TLS, authentication, or tenant isolation, so a
/// non-loopback bind is reported rather than silently accepted.
///
/// A `WebBind` is built with the port the caller **asked for** — often `0`, an
/// ephemeral request — and a server resolves it through [`Self::with_port`]
/// immediately after binding, before it admits anything. Every method below
/// therefore reads the port the listener **holds**, so the authority rule and
/// the served URL can never disagree with the socket.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WebBind {
    /// The interface address to bind.
    pub host: String,
    /// The port the listener holds; zero asks the OS for an ephemeral one.
    pub port: u16,
}

impl Default for WebBind {
    fn default() -> Self {
        Self {
            host: DEFAULT_HOST.to_owned(),
            port: 0,
        }
    }
}

impl WebBind {
    /// The same bind with the port the listener actually holds, which an
    /// ephemeral request resolves to.
    #[must_use]
    pub fn with_port(self, port: u16) -> Self {
        Self { port, ..self }
    }

    /// The bind's host spelled for a URL authority.
    pub fn display_host(&self) -> String {
        display_host(&self.host)
    }

    /// Whether the bind is reachable only from this host, so it is not an
    /// exposure choice.
    ///
    /// This is the address's own property, not a spelling list: `127.0.0.2` is
    /// loopback as much as `127.0.0.1` is, and warning about it would be a
    /// false claim about exposure.
    pub fn is_loopback(&self) -> bool {
        self.host == "localhost"
            || self
                .host
                .parse::<std::net::IpAddr>()
                .is_ok_and(|address| address.is_loopback())
    }

    /// Whether the bind is the wildcard address, which exposes the surface on
    /// every interface. The wildcard is not itself a browser address; the
    /// addresses that reach it are, and [`Self::admits_authority`] admits them.
    pub fn is_unspecified(&self) -> bool {
        self.host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|address| address.is_unspecified())
    }

    /// The `Host` header values that can be *named* for this bind: the bound
    /// address, plus the canonical loopback spellings when the bind is one of
    /// them or a wildcard (they name the same interface).
    ///
    /// A wildcard bind names nothing else here because it has no single
    /// address: the rest of what it admits is a rule, not a list — see
    /// [`Self::admits_authority`].
    pub fn admitted_hosts(&self) -> Vec<String> {
        let mut hosts = if self.is_unspecified() {
            Vec::new()
        } else {
            vec![format!("{}:{}", self.display_host(), self.port)]
        };
        // The canonical loopback spellings all name the same interface, so a
        // bind on one of them — or a wildcard bind — admits them all. A
        // loopback address outside them (`127.0.0.2`) names no other spelling:
        // `localhost` resolves to `127.0.0.1`, which does not reach it.
        if matches!(self.host.as_str(), "127.0.0.1" | "::1" | "localhost") || self.is_unspecified()
        {
            for spelling in LOOPBACK_SPELLINGS {
                let candidate = format!("{spelling}:{}", self.port);
                if !hosts.contains(&candidate) {
                    hosts.push(candidate);
                }
            }
        }
        // Every client omits HTTP's default port from the authority it sends, so
        // a viewer on port 80 is reached by `Host: 127.0.0.1`, not
        // `Host: 127.0.0.1:80`. Without these, every request on that port would
        // be refused as a foreign host.
        if self.port == DEFAULT_HTTP_PORT {
            for host in hosts
                .iter()
                .filter_map(|host| host.strip_suffix(":80").map(str::to_owned))
                .collect::<Vec<_>>()
            {
                if !hosts.contains(&host) {
                    hosts.push(host);
                }
            }
        }
        hosts
    }

    /// Whether the request authority `host:port` is one this bind admits.
    ///
    /// A bind to one address admits exactly that address (and the loopback
    /// spellings when it is a loopback one). A **wildcard** bind answers on
    /// every interface, so the address the browser used is not knowable at
    /// bind time: it admits any *literal address* at the bound port, and never
    /// a name. That is what keeps DNS rebinding refused — an attacker's page
    /// resolves its own domain to this host, and the browser then sends that
    /// domain, not an address, as `Host`.
    pub fn admits_authority(&self, authority: &str) -> bool {
        self.names(authority)
            || (self.is_unspecified() && literal_ip_authority(authority, self.port))
    }

    /// Whether `authority` is one of the spellings this bind names, compared
    /// without building [`Self::admitted_hosts`]: this runs once per HTTP
    /// request, and the spellings are a fixed, tiny set.
    fn names(&self, authority: &str) -> bool {
        let (host, port) = match authority.rsplit_once(':') {
            Some(split) => split,
            // See `admitted_hosts`: HTTP's default port is never sent.
            None if self.port == DEFAULT_HTTP_PORT => (authority, "80"),
            None => return false,
        };
        if port.parse::<u16>() != Ok(self.port) {
            return false;
        }
        if self.is_unspecified() {
            return LOOPBACK_SPELLINGS.contains(&host);
        }
        // The bind's own address, bracketed when it is an IPv6 literal.
        let bracketed = host.len() == self.host.len() + 2
            && host.starts_with('[')
            && host.ends_with(']')
            && &host[1..host.len() - 1] == self.host.as_str();
        if host == self.host.as_str() || bracketed {
            return true;
        }
        matches!(self.host.as_str(), "127.0.0.1" | "::1" | "localhost")
            && LOOPBACK_SPELLINGS.contains(&host)
    }

    /// Whether the WebSocket `Origin` `origin` (`http://host:port`) is one this
    /// bind admits, given the request's own `Host` value.
    ///
    /// A bind to one address admits the origins it named. A **wildcard** bind
    /// cannot name them, and there `Origin` is the only defence — WebSockets
    /// are not subject to CORS — so it admits exactly one: the authority the
    /// page was served from, which is the request's own `Host`. Admitting any
    /// literal address instead would let a page served from a *foreign* IP
    /// literal open the observation stream: the attacker picks the port, so
    /// `Origin: http://203.0.113.5:<port>` would match a rule written for the
    /// operator's own addresses.
    pub fn admits_origin(&self, origin: &str, request_host: &str) -> bool {
        let Some(authority) = origin.strip_prefix("http://") else {
            return false;
        };
        if self.is_unspecified() {
            return authority == request_host;
        }
        self.admits_authority(authority)
    }
}

/// Whether `authority` (`host:port`) is a literal IP at exactly `bound_port`.
///
/// Brackets are the only way an IPv6 literal can carry a port, so the parse is
/// strict: a bracketed host must be IPv6, and an unbracketed one must be IPv4.
/// A bare `2001:db8::1:8080` is therefore not an authority, rather than being
/// read as `2001:db8::1` on port `8080`.
fn literal_ip_authority(authority: &str, bound_port: u16) -> bool {
    let (host, port) = match authority.rsplit_once(':') {
        Some(split) => split,
        None if bound_port == DEFAULT_HTTP_PORT => (authority, "80"),
        None => return false,
    };
    if port.parse::<u16>() != Ok(bound_port) {
        return false;
    }
    match host.strip_prefix('[') {
        Some(host) => host
            .strip_suffix(']')
            .is_some_and(|host| host.parse::<std::net::Ipv6Addr>().is_ok()),
        None => host.parse::<std::net::Ipv4Addr>().is_ok(),
    }
}

/// `host` spelled for a URL authority: an IPv6 literal is bracketed.
fn display_host(host: &str) -> String {
    if host.parse::<std::net::Ipv6Addr>().is_ok() {
        format!("[{host}]")
    } else {
        host.to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A bind at `host`, resolved to `port` as a listener would resolve it.
    fn bind(host: &str, port: u16) -> WebBind {
        WebBind {
            host: host.to_owned(),
            port,
        }
    }

    #[test]
    fn the_default_bind_is_an_ephemeral_loopback_port() {
        let bind = WebBind::default();
        assert_eq!(bind.host, "127.0.0.1");
        assert_eq!(bind.port, 0);
        assert!(bind.is_loopback());
        assert!(!bind.is_unspecified());
    }

    #[test]
    fn an_ephemeral_bind_resolves_through_with_port() {
        assert_eq!(WebBind::default().with_port(41234).port, 41234);
        assert_eq!(
            WebBind::default().with_port(41234).admitted_hosts(),
            ["127.0.0.1:41234", "localhost:41234", "[::1]:41234"]
        );
    }

    #[test]
    fn a_loopback_bind_admits_every_loopback_spelling() {
        assert_eq!(
            bind("127.0.0.1", 8080).admitted_hosts(),
            ["127.0.0.1:8080", "localhost:8080", "[::1]:8080"]
        );
    }

    #[test]
    fn a_non_loopback_bind_admits_only_itself() {
        let bind = bind("192.0.2.10", 8080);
        assert_eq!(bind.admitted_hosts(), ["192.0.2.10:8080"]);
        assert!(!bind.is_unspecified());
        assert!(!bind.is_loopback());
        assert!(bind.admits_authority("192.0.2.10:8080"));
        assert!(!bind.admits_authority("192.0.2.11:8080"));
        // A name is never admitted on a specific bind, whatever it resolves to.
        assert!(!bind.admits_authority("evil.example:8080"));
    }

    #[test]
    fn a_wildcard_bind_admits_any_literal_address_but_no_name() {
        let bind = bind("0.0.0.0", 8080);
        assert!(bind.is_unspecified());
        // The loopback spellings are named, so local access works.
        assert_eq!(
            bind.admitted_hosts(),
            ["127.0.0.1:8080", "localhost:8080", "[::1]:8080"]
        );
        // Any literal address of this host is admitted, over either family.
        for authority in [
            "192.0.2.10:8080",
            "[2001:db8::1]:8080",
            "0.0.0.0:8080",
            "127.0.0.1:8080",
        ] {
            assert!(bind.admits_authority(authority), "{authority}");
        }
        // A name is not: this is the DNS-rebinding refusal.
        for authority in ["evil.example:8080", "localhost:8080.evil.example:8080"] {
            assert!(!bind.admits_authority(authority), "{authority}");
        }
        // A different port is not this server.
        assert!(!bind.admits_authority("192.0.2.10:8081"));
        // Nor is a malformed authority: brackets are the only way an IPv6
        // literal carries a port, and an unbracketed host must be IPv4.
        for authority in ["2001:db8::1", "2001:db8::1:8080", "[192.0.2.10]:8080"] {
            assert!(!bind.admits_authority(authority), "{authority}");
        }
    }

    #[test]
    fn a_wildcard_bind_admits_only_the_origin_it_served() {
        let bind = bind("0.0.0.0", 8080);
        // The page the server served is same-origin with its own Host.
        for host in ["192.0.2.10:8080", "127.0.0.1:8080", "[2001:db8::1]:8080"] {
            assert!(
                bind.admits_origin(&format!("http://{host}"), host),
                "{host}"
            );
        }
        // A foreign IP literal is not this server's origin, however literal it
        // is: WebSockets are not subject to CORS, so `Origin` is the defence.
        assert!(!bind.admits_origin("http://203.0.113.5:8080", "127.0.0.1:8080"));
        assert!(!bind.admits_origin("http://evil.example:8080", "127.0.0.1:8080"));
        assert!(!bind.admits_origin("http://127.0.0.1:8081", "127.0.0.1:8080"));
        assert!(!bind.admits_origin("https://127.0.0.1:8080", "127.0.0.1:8080"));
        assert!(!bind.admits_origin("127.0.0.1:8080", "127.0.0.1:8080"));
    }

    #[test]
    fn a_specific_bind_admits_its_named_origins() {
        let bind = bind("127.0.0.1", 8080);
        assert!(bind.admits_origin("http://127.0.0.1:8080", "127.0.0.1:8080"));
        assert!(bind.admits_origin("http://localhost:8080", "127.0.0.1:8080"));
        assert!(!bind.admits_origin("http://evil.example:8080", "127.0.0.1:8080"));
    }

    #[test]
    fn the_default_http_port_is_admitted_without_its_port() {
        // Every client omits port 80 from the authority it sends, so a viewer
        // bound there is reached by `Host: 127.0.0.1`, not `Host: 127.0.0.1:80`.
        let default_port = bind("127.0.0.1", 80);
        for authority in ["127.0.0.1", "localhost", "127.0.0.1:80", "localhost:80"] {
            assert!(default_port.admits_authority(authority), "{authority}");
        }
        assert!(default_port.admits_origin("http://127.0.0.1", "127.0.0.1"));
        // A wildcard bind on that port admits a portless literal address too.
        let wildcard = bind("0.0.0.0", 80);
        for authority in ["192.0.2.10", "192.0.2.10:80", "127.0.0.1"] {
            assert!(wildcard.admits_authority(authority), "{authority}");
        }
        assert!(!wildcard.admits_authority("evil.example"));
        // Off the default port the portless spelling is not an authority at all.
        let other = bind("127.0.0.1", 8080);
        assert!(!other.admits_authority("127.0.0.1"));
        assert!(other.admits_authority("127.0.0.1:8080"));
    }

    #[test]
    fn a_loopback_address_outside_the_canonical_spelling_is_still_loopback() {
        // `127.0.0.2` is loopback: warning about it as an exposure choice would
        // be a false claim, even though it admits no other spelling.
        let bind = bind("127.0.0.2", 8080);
        assert!(bind.is_loopback());
        assert!(!bind.is_unspecified());
        assert_eq!(bind.admitted_hosts(), ["127.0.0.2:8080"]);
    }

    #[test]
    fn an_ipv6_host_is_bracketed_for_a_url_authority() {
        assert_eq!(bind("::1", 0).display_host(), "[::1]");
        assert_eq!(display_host("example.invalid"), "example.invalid");
    }
}
