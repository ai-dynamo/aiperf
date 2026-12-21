// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! HTTP `CONNECT`-tunnel proxy support for the Clock-injected connector.
//!
//! Dataset/tokenizer downloads opt in from the proxy environment; benchmark
//! traffic opts in explicitly through the config-v2 keys
//! `endpoint.proxy`/`endpoint.proxy_from_env` (both land in
//! `aiperf-transport-http-wire`'s `ClientConfig::proxy`), and a run that opts
//! into neither keeps a byte-identical proxy-free connect. Tunnelling happens
//! before any request bytes, so the injected clock is unaffected. Ambient
//! (environment-derived) proxying excludes loopback and unspecified targets, preserving
//! the rule that local inference traffic never traverses an ambient proxy.
//! Only `http://` forward proxies are supported: the tunnel is a cleartext
//! HTTP `CONNECT`, so an `https://` (TLS-to-proxy) or `socks*://` proxy URL is
//! rejected instead of being dialled as if it were `http://`.
//! `wss`/`grpcs` use the HTTPS proxy family; `ws`/`grpc` use HTTP, including
//! ALL_PROXY fallback. WS_PROXY/WSS_PROXY/GRPC_PROXY/GRPCS_PROXY (and lowercase)
//! are deliberately unread. Unlike aiohttp's scheme-specific variables, native
//! upgrade and HTTP fallback share one route policy (see the proxy-scope and
//! loopback specification). Selection is not delegated to reqwest or hyper-util.

use std::fmt;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use url::Url;

use crate::model::exchange::measure::ErrorDetails;
use crate::model::exchange::measure::ErrorKind;
use crate::model::exchange::measure::FailureClass;

/// A resolved forward proxy for one target.
#[derive(Clone, PartialEq, Eq)]
pub struct ProxyConfig {
    /// Proxy host (IP or name); the proxy performs origin DNS on our behalf.
    pub host: String,
    /// Proxy port.
    pub port: u16,
    /// Full `Proxy-Authorization` header value (`Basic <b64>`), when the proxy
    /// URL carried credentials.
    pub auth_header: Option<String>,
}

impl fmt::Debug for ProxyConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ProxyConfig")
            .field("host", &self.host)
            .field("port", &self.port)
            .field("has_auth_header", &self.auth_header.is_some())
            .finish()
    }
}

impl ProxyConfig {
    /// Resolve the proxy that applies to `target`, from the standard proxy
    /// environment (`HTTPS_PROXY`/`HTTP_PROXY`/`ALL_PROXY`, case-insensitive),
    /// honoring `NO_PROXY`.
    ///
    /// `Ok(None)` means no proxy applies — the target is loopback or
    /// unspecified, `NO_PROXY` matches it, or no ambient variable is set. That
    /// is an intentional direct decision. `Err` means an ambient proxy *does*
    /// apply to this target but cannot be honoured (unparseable URL, or a
    /// scheme other than `http://`). Returning `Ok(None)` for that case would
    /// be a silent fail-open: the hop would go direct and bypass the configured
    /// intermediary and any egress inspection it represents.
    pub fn from_env_for(target: &Url) -> Result<Option<Self>, String> {
        match env_proxy_value(target)? {
            Some(raw) => parse_authored(&raw).map(Some),
            None => Ok(None),
        }
    }

    /// Parse an `http://[user:pass@]host:port` proxy URL.
    ///
    /// Only the plaintext `http` forward-proxy scheme is supported: the
    /// connector speaks cleartext HTTP `CONNECT`, so an `https://` (or
    /// `socks*://`) proxy URL cannot be honoured as authored. Such a URL is
    /// rejected here rather than dialled as if it were `http://`, which would
    /// silently downgrade an authored TLS-to-proxy intent to a cleartext
    /// `CONNECT`.
    pub fn parse(raw: &str) -> Option<Self> {
        let url = Url::parse(raw).ok()?;
        if url.scheme() != SUPPORTED_PROXY_SCHEME {
            return None;
        }
        let host = url.host_str()?.to_string();
        let port = url.port_or_known_default()?;
        let auth_header = (!url.username().is_empty()).then(|| {
            let user = percent_decode(url.username());
            let pass = url.password().map(percent_decode).unwrap_or_default();
            format!("Basic {}", STANDARD.encode(format!("{user}:{pass}")))
        });
        Some(Self {
            host,
            port,
            auth_header,
        })
    }
}

/// The one forward-proxy scheme this connector can speak.
const SUPPORTED_PROXY_SCHEME: &str = "http";

/// The raw ambient proxy value that applies to `target`, before parsing.
///
/// Loopback and unspecified targets are never ambient-proxied, and `NO_PROXY`
/// is honored before the scheme-specific variable is consulted.
///
/// `Err` means a proxy-related variable is set to a value that is not valid
/// Unicode, so its content cannot be inspected at all. Treating that as
/// "unset" would silently install a direct route while an operator-visible
/// proxy variable is present, which is the same fail-open this module refuses
/// for an unparseable or unsupported value.
fn env_proxy_value(target: &Url) -> Result<Option<String>, String> {
    let Some(host) = target.host_str() else {
        return Ok(None);
    };
    if is_loopback_or_unspecified_host(host) {
        return Ok(None);
    }
    if host_matches_no_proxy(host, &env_any(&["NO_PROXY", "no_proxy"])?) {
        return Ok(None);
    }
    match target.scheme() {
        "https" | "wss" | "grpcs" => {
            env_any(&["HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"])
        }
        _ => env_any(&["HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"]),
    }
}

/// Parse one authored or environment-derived proxy value, distinguishing an
/// unparseable URL from a well-formed URL whose scheme this connector cannot
/// speak. The returned reason never embeds the URL, so a caller can surface it
/// without leaking authored credentials.
fn parse_authored(raw: &str) -> Result<ProxyConfig, String> {
    let url = Url::parse(raw).map_err(|_| "invalid proxy URL".to_owned())?;
    if url.scheme() != SUPPORTED_PROXY_SCHEME {
        return Err(format!(
            "unsupported proxy scheme {:?}: only {SUPPORTED_PROXY_SCHEME}:// forward proxies are \
             supported (TLS-to-proxy is not implemented)",
            url.scheme()
        ));
    }
    ProxyConfig::parse(raw).ok_or_else(|| "invalid proxy URL".to_owned())
}

/// Resolve a benchmark-path proxy. An explicit URL wins and is applied as
/// authored (the user asked for it); otherwise `from_env` opts into the ambient
/// proxy environment for `target` (`NO_PROXY` honored; loopback/unspecified excluded).
///
/// Returns `Err` when the applicable proxy URL is unparseable or names a scheme
/// this connector cannot speak. An unsupported ambient scheme is an error rather
/// than a silent fall-through to a direct connection, so an operator who set
/// `HTTPS_PROXY=https://…` is told the proxy cannot be honoured instead of
/// having benchmark traffic quietly bypass it.
pub fn resolve(
    explicit: Option<&str>,
    from_env: bool,
    target: Option<&Url>,
) -> Result<Option<ProxyConfig>, String> {
    if let Some(raw) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        return parse_authored(raw).map(Some);
    }
    if from_env {
        return match target {
            Some(target) => ProxyConfig::from_env_for(target),
            // No target means no origin to decide against, so no ambient
            // proxy can be shown to apply.
            None => Ok(None),
        };
    }
    Ok(None)
}

/// The transport error for a proxy decision that cannot be honoured.
///
/// Classified as a proxy-connection failure: the run never reaches the origin,
/// because the configured intermediary could not be used. `reason` comes from
/// [`resolve`]/[`ProxyConfig::from_env_for`], which never embed the proxy URL.
pub fn refusal_error(reason: String) -> ErrorDetails {
    ErrorDetails {
        kind: ErrorKind::Connect,
        code: None,
        message: reason,
        cause: None,
        cause_chain: None,
        response_observation: None,
        timeout_deadline: None,
        report_type_override: None,
    }
    .classified(FailureClass::ProxyConnection)
}

/// Open a TCP tunnel to `origin_host:origin_port` through `proxy` using HTTP
/// `CONNECT`, returning the tunnelled stream ready for TLS. The proxy resolves
/// the origin, so the caller must not resolve it locally.
///
/// `proxy_addrs` is the caller's already-resolved address list for the *proxy*
/// host, dialed in order instead of the OS's own resolution. A caller that
/// applies the `AIPERF_HTTP_IP_VERSION` family policy resolves the proxy host
/// through its family-filtered resolver and passes the result here, which is
/// where the oracle's connector applies `family` to the proxy-host lookup
/// (`_create_proxy_connection` → `_create_direct_connection`). Empty leaves
/// resolution to the OS.
pub async fn connect_via_proxy(
    proxy: &ProxyConfig,
    origin_host: &str,
    origin_port: u16,
    proxy_addrs: &[std::net::SocketAddr],
) -> Result<TcpStream, ErrorDetails> {
    let mut stream = match proxy_addrs {
        [] => TcpStream::connect((proxy.host.as_str(), proxy.port)).await,
        addrs => TcpStream::connect(addrs).await,
    }
    .map_err(|e| connect_err(format!("proxy connect {}:{}: {e}", proxy.host, proxy.port)))?;

    let request = connect_request(origin_host, origin_port, proxy.auth_header.as_deref());
    stream
        .write_all(request.as_bytes())
        .await
        .map_err(|e| connect_err(format!("proxy CONNECT write: {e}")))?;

    // Read until the end of the response headers (CRLFCRLF). The response can
    // arrive across reads, and the tunnelled body must not be consumed here, so
    // any byte landing past the terminator is an error rather than buffered data.
    let mut buf = Vec::with_capacity(256);
    let mut chunk = [0u8; 256];
    loop {
        let n = stream
            .read(&mut chunk)
            .await
            .map_err(|e| connect_err(format!("proxy CONNECT read: {e}")))?;
        if n == 0 {
            return Err(if buf.is_empty() {
                connect_err("proxy closed the connection during CONNECT".to_string())
            } else {
                protocol_err("proxy CONNECT response ended before complete headers".to_string())
            });
        }
        buf.extend_from_slice(&chunk[..n]);
        if buf.len() > 8192 {
            return Err(protocol_err(
                "proxy CONNECT response headers too large".to_string(),
            ));
        }
        if let Some(pos) = find_header_end(&buf) {
            // A well-behaved proxy sends nothing after the 200 headers until we
            // start the TLS ClientHello, so there should be no trailing bytes;
            // guard anyway rather than silently drop tunnelled data.
            if pos != buf.len() {
                return Err(protocol_err(
                    "proxy sent unexpected data after CONNECT response".to_string(),
                ));
            }
            break;
        }
    }

    let status = connect_response_status(&buf)
        .ok_or_else(|| protocol_err("proxy CONNECT response head was malformed".to_string()))?;
    if status != 200 {
        return Err(proxy_status_err(
            status,
            format!("proxy CONNECT to {origin_host}:{origin_port} returned HTTP {status}"),
        ));
    }
    Ok(stream)
}

/// Build the raw `CONNECT` request line + headers.
fn connect_request(host: &str, port: u16, auth_header: Option<&str>) -> String {
    // Callers use the bare IPv6 literal for TCP and TLS. Restore brackets only
    // when rendering its authority, without doubling an already bracketed one.
    let authority = if host.parse::<std::net::Ipv6Addr>().is_ok() {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    };
    let mut request = format!("CONNECT {authority} HTTP/1.1\r\nHost: {authority}\r\n");
    if let Some(auth) = auth_header {
        request.push_str(&format!("Proxy-Authorization: {auth}\r\n"));
    }
    request.push_str("Proxy-Connection: keep-alive\r\n\r\n");
    request
}

/// Byte offset just past the CRLFCRLF that ends the response headers.
fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n").map(|p| p + 4)
}

/// Parse a complete HTTP/1.x response head and return its numeric status.
fn connect_response_status(buf: &[u8]) -> Option<u16> {
    let header_end = find_header_end(buf)?;
    let mut lines = buf[..header_end.checked_sub(2)?].split(|byte| *byte == b'\n');
    let status_line = lines.next()?.strip_suffix(b"\r")?;
    let line = std::str::from_utf8(status_line).ok()?;
    let mut fields = line.split_whitespace();
    if !matches!(fields.next()?, "HTTP/1.0" | "HTTP/1.1") {
        return None;
    }
    let status = fields.next()?;
    if status.len() != 3 || !status.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    for raw_line in lines {
        if raw_line.is_empty() {
            continue;
        }
        let header = raw_line.strip_suffix(b"\r")?;
        let colon = header.iter().position(|byte| *byte == b':')?;
        http::HeaderName::from_bytes(&header[..colon]).ok()?;
        http::HeaderValue::from_bytes(&header[colon + 1..]).ok()?;
    }
    status.parse().ok()
}

/// `host` with the two spelling variants the URL layer produces folded away:
/// `url::Url::host_str` keeps IPv6 brackets (`[::1]`), and DNS allows a
/// trailing root dot (`localhost.`). Loopback classification must apply to
/// every spelling of the same machine, so both are stripped before compare —
/// root dot first, since it also follows the bracket in `[::1].`.
fn bare_host(host: &str) -> &str {
    let undotted = host.strip_suffix('.').unwrap_or(host);
    undotted
        .strip_prefix('[')
        .and_then(|inner| inner.strip_suffix(']'))
        .unwrap_or(undotted)
}

fn is_loopback_or_unspecified_host(host: &str) -> bool {
    let bare = bare_host(host);
    if bare.eq_ignore_ascii_case("localhost") {
        return true;
    }
    if let Ok(address) = bare.parse::<std::net::Ipv6Addr>() {
        return address.is_loopback()
            || address.is_unspecified()
            || address
                .to_ipv4_mapped()
                .is_some_and(|ipv4| ipv4.is_loopback() || ipv4.is_unspecified());
    }
    // Non-special schemes (grpc/grpcs) retain opaque IPv4 host spellings.
    // Reuse the URL crate's WHATWG parser only for classification, never to
    // rewrite the destination or NO_PROXY entries. This also validates 127.*
    // rather than treating a DNS name such as 127.example.test as loopback.
    matches!(url::Host::parse(bare), Ok(url::Host::Ipv4(address)) if address.is_loopback() || address.is_unspecified())
}

/// Minimal `NO_PROXY` matching: `*` disables proxying entirely; otherwise an
/// entry matches an exact host or any subdomain of it (`example.com` and
/// `.example.com` both match `sub.example.com`). Ports in entries are ignored:
/// bracketed `[v6]:port` drops `:port`, `name:port` drops `:port`, and a bare
/// IPv6 literal (which carries no port) keeps its colons. Brackets and a
/// trailing root dot are folded on both sides so `[::1]`, `::1`, and
/// `localhost.` name the hosts the URL layer actually returns.
fn host_matches_no_proxy(host: &str, no_proxy: &Option<String>) -> bool {
    let Some(list) = no_proxy else { return false };
    let host = bare_host(host).to_ascii_lowercase();
    for entry in list.split(',') {
        let entry = entry.trim();
        if entry == "*" {
            return true;
        }
        let entry_host = if let Some(rest) = entry.strip_prefix('[') {
            match rest.find(']') {
                Some(end) => &rest[..end],
                None => entry,
            }
        } else if entry.matches(':').count() == 1 {
            entry.split(':').next().unwrap_or(entry)
        } else {
            entry
        };
        let bare = bare_host(entry_host)
            .trim_start_matches('.')
            .to_ascii_lowercase();
        if bare.is_empty() {
            continue;
        }
        if host == bare || host.ends_with(&format!(".{bare}")) {
            return true;
        }
    }
    false
}

/// The first non-empty value among `keys`, or `None` when every one is absent
/// or empty.
///
/// An absent variable and an unreadable one are deliberately distinguished. On
/// Unix a variable can hold bytes that are not valid Unicode; `std::env::var`
/// reports `NotUnicode` for it, and collapsing that into `None` would report
/// "no proxy configured" for a proxy the operator did set. The error names only
/// the variable key — a fixed literal from `keys` — never its value, so no
/// credential can escape through it.
fn env_any(keys: &[&str]) -> Result<Option<String>, String> {
    for key in keys {
        match std::env::var(key) {
            Ok(value) => {
                if !value.trim().is_empty() {
                    return Ok(Some(value));
                }
            }
            Err(std::env::VarError::NotPresent) => {}
            Err(std::env::VarError::NotUnicode(_)) => {
                return Err(format!(
                    "proxy environment variable {key} is not valid Unicode and cannot be inspected"
                ));
            }
        }
    }
    Ok(None)
}

fn percent_decode(s: &str) -> String {
    percent_encoding::percent_decode_str(s)
        .decode_utf8_lossy()
        .into_owned()
}

fn connect_err(message: String) -> ErrorDetails {
    ErrorDetails {
        kind: ErrorKind::Connect,
        code: None,
        message,
        cause: None,
        cause_chain: None,
        response_observation: None,
        timeout_deadline: None,
        report_type_override: None,
    }
    .classified(FailureClass::ProxyConnection)
}

fn protocol_err(message: String) -> ErrorDetails {
    ErrorDetails {
        kind: ErrorKind::Protocol,
        code: None,
        message,
        cause: None,
        cause_chain: None,
        response_observation: None,
        timeout_deadline: None,
        report_type_override: None,
    }
}

fn proxy_status_err(status: u16, message: String) -> ErrorDetails {
    ErrorDetails {
        kind: ErrorKind::Http,
        code: Some(status),
        message,
        cause: None,
        cause_chain: None,
        response_observation: None,
        timeout_deadline: None,
        report_type_override: None,
    }
    .classified(FailureClass::HttpProxy)
}

#[cfg(test)]
mod tests {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    use super::*;

    async fn connect_response_error(response: Vec<u8>) -> ErrorDetails {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("test proxy binds");
        let address = listener.local_addr().expect("test proxy has an address");
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.expect("test proxy accepts");
            let mut request = [0_u8; 512];
            let _ = stream
                .read(&mut request)
                .await
                .expect("CONNECT request reads");
            stream
                .write_all(&response)
                .await
                .expect("CONNECT response writes");
        });
        let proxy = ProxyConfig {
            host: address.ip().to_string(),
            port: address.port(),
            auth_header: None,
        };
        let error = connect_via_proxy(&proxy, "origin.test", 443, &[])
            .await
            .expect_err("invalid CONNECT response must fail");
        server.await.expect("test proxy exits");
        error
    }

    #[test]
    fn connect_request_includes_host_and_auth() {
        let req = connect_request("huggingface.co", 443, Some("Basic Zm9vOmJhcg=="));
        assert!(req.starts_with("CONNECT huggingface.co:443 HTTP/1.1\r\n"));
        assert!(req.contains("Host: huggingface.co:443\r\n"));
        assert!(req.contains("Proxy-Authorization: Basic Zm9vOmJhcg==\r\n"));
        assert!(req.ends_with("\r\n\r\n"));
    }

    #[test]
    fn connect_request_brackets_only_bare_ipv6_literals() {
        for host in ["::1", "[::1]"] {
            let request = connect_request(host, 50051, None);
            assert!(request.starts_with("CONNECT [::1]:50051 HTTP/1.1\r\n"));
            assert!(request.contains("Host: [::1]:50051\r\n"));
        }
    }

    #[test]
    fn connect_request_omits_auth_when_absent() {
        let req = connect_request("example.com", 443, None);
        assert!(!req.contains("Proxy-Authorization"));
    }

    #[test]
    fn status_and_header_end_parsing() {
        let ok = b"HTTP/1.1 200 Connection established\r\nX: y\r\n\r\n";
        assert_eq!(find_header_end(ok), Some(ok.len()));
        assert_eq!(connect_response_status(ok), Some(200));
        assert_eq!(
            connect_response_status(b"HTTP/1.1 407 Proxy Auth\r\n\r\n"),
            Some(407)
        );
        let error = proxy_status_err(407, "authentication required".to_owned());
        assert_eq!(error.kind, ErrorKind::Http);
        assert_eq!(error.code, Some(407));
    }

    #[tokio::test]
    async fn malformed_connect_responses_are_protocol_errors() {
        for response in [
            b"HTTP/1.1 nope Invalid\r\n\r\n".to_vec(),
            b"Proxy-Agent: test\r\n\r\n".to_vec(),
            b"HTTP/1.1 200 OK\r\nnot-a-header\r\n\r\n".to_vec(),
            b"HTTP/1.1 200 OK\r\n\r\nunexpected".to_vec(),
        ] {
            let error = connect_response_error(response).await;
            assert_eq!(error.kind, ErrorKind::Protocol);
            assert_eq!(error.code, None);
        }
    }

    #[tokio::test]
    async fn oversized_connect_response_is_a_protocol_error() {
        let error = connect_response_error(vec![b'x'; 8193]).await;
        assert_eq!(error.kind, ErrorKind::Protocol);
        assert_eq!(error.code, None);
    }

    #[test]
    fn no_proxy_matches_host_and_subdomains_and_star() {
        let list = Some("example.com, .internal, localhost".to_string());
        assert!(host_matches_no_proxy("example.com", &list));
        assert!(host_matches_no_proxy("api.example.com", &list));
        assert!(host_matches_no_proxy("svc.internal", &list));
        assert!(!host_matches_no_proxy("example.org", &list));
        assert!(host_matches_no_proxy("anything", &Some("*".to_string())));
        assert!(!host_matches_no_proxy("example.com", &None));
    }

    #[test]
    fn loopback_is_never_proxied() {
        assert!(is_loopback_or_unspecified_host("localhost"));
        assert!(is_loopback_or_unspecified_host("127.0.0.1"));
        assert!(is_loopback_or_unspecified_host("127.5.5.5"));
        assert!(!is_loopback_or_unspecified_host("huggingface.co"));
    }

    #[test]
    fn loopback_classification_covers_the_url_layers_ipv6_and_root_dot_forms() {
        // `url::Url::host_str` keeps IPv6 brackets; DNS allows a trailing root
        // dot. Both forms of every loopback spelling must bypass the ambient
        // proxy (the proxy policy calls the rule
        // "never to be relaxed").
        assert!(
            is_loopback_or_unspecified_host("[::1]"),
            "bracketed IPv6 loopback"
        );
        assert!(is_loopback_or_unspecified_host("::1"), "bare IPv6 loopback");
        assert!(
            is_loopback_or_unspecified_host("localhost."),
            "root-dot localhost"
        );
        assert!(
            is_loopback_or_unspecified_host("[::1]."),
            "bracketed IPv6 with root dot"
        );
        assert!(
            is_loopback_or_unspecified_host("127.0.0.1."),
            "root-dot IPv4 loopback"
        );
        assert!(
            !is_loopback_or_unspecified_host("[::2]"),
            "a non-loopback IPv6 literal"
        );
        assert!(
            !is_loopback_or_unspecified_host("localhost.evil.test"),
            "dot-suffix is not loopback"
        );
    }

    #[test]
    fn no_proxy_entries_cover_bracketed_and_bare_ipv6_and_ports() {
        // `NO_PROXY=::1,[::1],...`: a colon-split
        // entry parser breaks every one of these; the bracket-aware parser
        // must not.
        let list = Some("::1,[::1],[::1]:8080,example.com:443,127.0.0.1:80".to_string());
        assert!(host_matches_no_proxy("::1", &list));
        assert!(host_matches_no_proxy("[::1]", &list));
        assert!(host_matches_no_proxy("example.com", &list));
        assert!(host_matches_no_proxy("api.example.com", &list));
        assert!(host_matches_no_proxy("127.0.0.1", &list));
        assert!(!host_matches_no_proxy("[::2]", &list));
        assert!(!host_matches_no_proxy("example.com.evil.test", &list));
    }

    /// Serializes the ambient-proxy env-mutating tests.
    static PROXY_ENV_GUARD: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn ambient_proxy_resolution_bypasses_ipv6_loopback() {
        // The executed witness: with an ambient proxy set, a target whose
        // `host_str` is `[::1]` must resolve to no proxy.
        let _guard = PROXY_ENV_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        unsafe {
            std::env::set_var("ALL_PROXY", "http://127.0.0.1:9");
            std::env::remove_var("NO_PROXY");
        }
        let target = Url::parse("http://[::1]:8000/v1").unwrap();
        let resolved = ProxyConfig::from_env_for(&target);
        unsafe { std::env::remove_var("ALL_PROXY") };
        assert_eq!(resolved, Ok(None), "[::1] must never be proxied");
    }

    #[test]
    fn ambient_proxy_resolution_bypasses_root_dot_localhost() {
        let _guard = PROXY_ENV_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        unsafe {
            std::env::set_var("ALL_PROXY", "http://127.0.0.1:9");
            std::env::remove_var("NO_PROXY");
        }
        let target = Url::parse("http://localhost.:8000/v1").unwrap();
        let resolved = ProxyConfig::from_env_for(&target);
        unsafe { std::env::remove_var("ALL_PROXY") };
        assert_eq!(resolved, Ok(None), "localhost. must never be proxied");
    }

    #[test]
    fn ambient_proxy_resolution_honors_ipv6_no_proxy_entries() {
        // A non-loopback IPv6 literal keeps `NO_PROXY` as the deciding factor
        // (the loopback carve-out would fire first on `::1`).
        let _guard = PROXY_ENV_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        unsafe {
            std::env::set_var("ALL_PROXY", "http://127.0.0.1:9");
            std::env::set_var("NO_PROXY", "2001:db8::1");
        }
        let target = Url::parse("http://[2001:db8::1]:8000/v1").unwrap();
        let resolved = ProxyConfig::from_env_for(&target);
        unsafe {
            std::env::remove_var("ALL_PROXY");
            std::env::remove_var("NO_PROXY");
        }
        assert_eq!(resolved, Ok(None), "NO_PROXY must cover IPv6 entries");
    }

    #[test]
    fn websocket_proxy_sources_match_their_http_family() {
        // Subprocess isolation avoids mutating ambient state in the test runner.
        for (name, variables, http, https) in [
            (
                "upper",
                vec![
                    ("HTTP_PROXY", "http://user:pass@http.test:81"),
                    ("HTTPS_PROXY", "http://secure.test:82"),
                ],
                Some("http://user:pass@http.test:81"),
                Some("http://secure.test:82"),
            ),
            (
                "lower",
                vec![
                    ("http_proxy", "http://http.test:81"),
                    ("https_proxy", "http://secure.test:82"),
                ],
                Some("http://http.test:81"),
                Some("http://secure.test:82"),
            ),
            (
                "http-only",
                vec![("HTTP_PROXY", "http://http.test:81")],
                Some("http://http.test:81"),
                None,
            ),
            (
                "https-only",
                vec![("HTTPS_PROXY", "http://secure.test:82")],
                None,
                Some("http://secure.test:82"),
            ),
            (
                "all",
                vec![("ALL_PROXY", "http://all.test:83")],
                Some("http://all.test:83"),
                Some("http://all.test:83"),
            ),
            (
                "ws-specific-ignored",
                vec![
                    ("WS_PROXY", "http://ws.test:84"),
                    ("WSS_PROXY", "http://wss.test:85"),
                ],
                None,
                None,
            ),
            (
                "no-proxy",
                vec![
                    ("ALL_PROXY", "http://all.test:83"),
                    ("NO_PROXY", ".example.test"),
                ],
                None,
                None,
            ),
        ] {
            let mut command = std::process::Command::new(std::env::current_exe().unwrap());
            let module = module_path!().split_once("::").unwrap().1;
            let child_test = format!("{module}::websocket_proxy_source_child");
            command.args(["--exact", &child_test, "--nocapture"]);
            for key in [
                "HTTP_PROXY",
                "http_proxy",
                "HTTPS_PROXY",
                "https_proxy",
                "ALL_PROXY",
                "all_proxy",
                "NO_PROXY",
                "no_proxy",
                "WS_PROXY",
                "ws_proxy",
                "WSS_PROXY",
                "wss_proxy",
            ] {
                command.env_remove(key);
            }
            let output = command
                .envs(variables)
                .env("AIPERF_PROXY_SOURCE_CHILD", "1")
                .env("AIPERF_EXPECT_HTTP_PROXY", http.unwrap_or(""))
                .env("AIPERF_EXPECT_HTTPS_PROXY", https.unwrap_or(""))
                .output()
                .unwrap();
            assert!(
                output.status.success()
                    && String::from_utf8_lossy(&output.stdout)
                        .contains("test result: ok. 1 passed;"),
                "{name}: child must execute exactly one passing test: {} {}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
    }

    #[test]
    fn websocket_proxy_source_child() {
        if std::env::var_os("AIPERF_PROXY_SOURCE_CHILD").is_none() {
            return;
        }
        for (scheme, expected_key) in [
            ("http", "AIPERF_EXPECT_HTTP_PROXY"),
            ("ws", "AIPERF_EXPECT_HTTP_PROXY"),
            ("https", "AIPERF_EXPECT_HTTPS_PROXY"),
            ("wss", "AIPERF_EXPECT_HTTPS_PROXY"),
        ] {
            let expected = std::env::var(expected_key).unwrap();
            let target = Url::parse(&format!("{scheme}://api.example.test/path")).unwrap();
            assert_eq!(
                ProxyConfig::from_env_for(&target).unwrap(),
                ProxyConfig::parse(&expected),
                "{scheme}"
            );
            for host in ["localhost", "localhost.", "127.0.0.1", "[::1]"] {
                let target = Url::parse(&format!("{scheme}://{host}/path")).unwrap();
                assert_eq!(
                    ProxyConfig::from_env_for(&target).unwrap(),
                    None,
                    "{scheme}/{host}"
                );
            }
        }
    }

    #[test]
    fn grpc_proxy_family_executed_cells() {
        const CHILD: &str = "AIPERF_GRPC_PROXY_CELL";
        const TEST: &str = "transport_sdk::proxy::tests::grpc_proxy_family_executed_cells";
        if let Ok(cell) = std::env::var(CHILD) {
            let expected_tls = match cell.as_str() {
                "https" | "both" => Some("secure.test"),
                "http" => None,
                "all" => Some("fallback.test"),
                _ => panic!("unknown proxy cell"),
            };
            let expected_plain = match cell.as_str() {
                "http" | "both" => Some("plain.test"),
                "https" => None,
                "all" => Some("fallback.test"),
                _ => panic!("unexpected test case"),
            };
            for (scheme, expected) in [("grpcs", expected_tls), ("grpc", expected_plain)] {
                let target = Url::parse(&format!("{scheme}://inference.test:443")).unwrap();
                let resolved = resolve(None, true, Some(&target)).unwrap();
                assert_eq!(resolved.as_ref().map(|proxy| proxy.host.as_str()), expected);
            }
            return;
        }
        for cell in ["https", "http", "both", "all"] {
            let mut child = std::process::Command::new(std::env::current_exe().unwrap());
            child.args(["--exact", TEST, "--nocapture"]);
            // Isolate all ambient routing inputs without mutating this process.
            for key in [
                "HTTPS_PROXY",
                "https_proxy",
                "HTTP_PROXY",
                "http_proxy",
                "ALL_PROXY",
                "all_proxy",
                "NO_PROXY",
                "no_proxy",
            ] {
                child.env_remove(key);
            }
            child.env(CHILD, cell);
            if matches!(cell, "https" | "both") {
                child.env("HTTPS_PROXY", "http://secure.test:3128");
            }
            if matches!(cell, "http" | "both") {
                child.env("HTTP_PROXY", "http://plain.test:3128");
            }
            if cell == "all" {
                child.env("ALL_PROXY", "http://fallback.test:3128");
            }
            let output = child.output().expect("proxy cell child executes");
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success(),
                "cell {cell}: {stdout}\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(
                stdout.contains("1 passed; 0 failed"),
                "cell {cell} did not execute: {stdout}"
            );
        }
    }

    #[test]
    fn loopback_spelling_executed_cells() {
        const CHILD: &str = "AIPERF_LOOPBACK_SPELLING_CELL";
        if std::env::var_os(CHILD).is_some() {
            for scheme in ["grpc", "grpcs", "http", "https", "ws", "wss"] {
                for host in [
                    "0.0.0.0",
                    "0",
                    "0x0.0.0.0",
                    "00.0.0.0",
                    "0x0",
                    "000",
                    "0.0",
                    "0.0.0.0.",
                    "[::]",
                    "[0:0:0:0:0:0:0:0]",
                    "[::ffff:0.0.0.0]",
                    "[::ffff:0:0]",
                    "0x7f.0.0.1",
                    "0X7F000001",
                    "2130706433",
                    "0177.0.0.1",
                    "017700000001",
                    "0x7f.1",
                    "127.1",
                    "127.0x0.01",
                    "0x7f.1.",
                    "[::ffff:127.0.0.1]",
                    "[::ffff:7f00:1]",
                    "[0:0:0:0:0:0:0:1]",
                ] {
                    let target = Url::parse(&format!("{scheme}://{host}:8000/v1")).unwrap();
                    let original = target.as_str().to_owned();
                    assert_eq!(
                        resolve(None, true, Some(&target)).unwrap(),
                        None,
                        "{scheme}/{host}"
                    );
                    assert_eq!(
                        target.as_str(),
                        original,
                        "classification must not rewrite the URL"
                    );
                    assert!(
                        resolve(Some("http://explicit.test:3128"), true, Some(&target))
                            .unwrap()
                            .is_some(),
                        "explicit proxy retains authority"
                    );
                    println!("excluded {scheme}/{host}");
                }
                for host in [
                    "0.0.0.1",
                    "0x1",
                    "[::ffff:0.0.0.1]",
                    "0.example.test",
                    "128.1",
                    "0x80000001",
                    "[::ffff:128.0.0.1]",
                    "127.example.test",
                    "localhost.evil.test",
                ] {
                    let target = Url::parse(&format!("{scheme}://{host}:8000/v1")).unwrap();
                    assert_eq!(
                        resolve(None, true, Some(&target)).unwrap().unwrap().host,
                        "ambient.test",
                        "{scheme}/{host}"
                    );
                }
            }
            for host in [
                "127.0.0.999",
                "0x7f.0.0.256",
                "0178.0.0.1",
                "4294967296",
                "127.0.0.1.evil.test",
                "[::127.0.0.1]",
            ] {
                assert!(
                    !is_loopback_or_unspecified_host(host),
                    "not a supported loopback spelling: {host}"
                );
            }
            return;
        }
        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        let module = module_path!().split_once("::").unwrap().1;
        child.args([
            "--exact",
            &format!("{module}::loopback_spelling_executed_cells"),
            "--nocapture",
        ]);
        for key in [
            "HTTP_PROXY",
            "http_proxy",
            "HTTPS_PROXY",
            "https_proxy",
            "ALL_PROXY",
            "all_proxy",
            "NO_PROXY",
            "no_proxy",
        ] {
            child.env_remove(key);
        }
        let output = child
            .env(CHILD, "1")
            .env("ALL_PROXY", "http://ambient.test:3128")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed; 0 failed"),
            "{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        print!("{stdout}");
    }

    #[test]
    fn parses_proxy_url_with_credentials() {
        let p = ProxyConfig::parse("http://user:pass@10.0.0.1:3128").unwrap();
        assert_eq!(p.host, "10.0.0.1");
        assert_eq!(p.port, 3128);
        assert_eq!(p.auth_header.as_deref(), Some("Basic dXNlcjpwYXNz"));
    }

    #[test]
    fn proxy_config_debug_omits_authorization_without_changing_policy() {
        let proxy = ProxyConfig::parse("http://proxy-user:proxy-pass@proxy.example:3128").unwrap();
        let auth_header = proxy.auth_header.clone();
        assert_eq!(
            auth_header.as_deref(),
            Some("Basic cHJveHktdXNlcjpwcm94eS1wYXNz")
        );

        let rendered = format!("{proxy:?}");

        assert!(rendered.contains("proxy.example"), "{rendered}");
        assert!(rendered.contains("3128"), "{rendered}");
        assert!(rendered.contains("has_auth_header: true"), "{rendered}");
        for credential in [
            "Basic cHJveHktdXNlcjpwcm94eS1wYXNz",
            "proxy-user",
            "proxy-pass",
        ] {
            assert!(
                !rendered.contains(credential),
                "proxy Debug exposed {credential}: {rendered}"
            );
        }
        assert_eq!(proxy.auth_header, auth_header);
    }

    #[test]
    fn parse_rejects_proxy_schemes_the_connector_cannot_speak() {
        // The tunnel is a cleartext HTTP `CONNECT`. Parsing `https://` (or a
        // SOCKS scheme) as if it were `http://` would silently downgrade an
        // authored TLS-to-proxy intent, so every non-`http` scheme is refused.
        for raw in [
            "https://proxy.example:3128",
            "socks5://proxy.example:1080",
            "socks4://proxy.example:1080",
            "ftp://proxy.example:21",
        ] {
            assert_eq!(ProxyConfig::parse(raw), None, "{raw} must not parse");
        }
        assert!(ProxyConfig::parse("http://proxy.example:3128").is_some());
    }

    #[test]
    fn resolve_rejects_an_authored_https_proxy_instead_of_downgrading_it() {
        let target = Url::parse("http://origin.test:8000/v1").unwrap();
        let error = resolve(Some("https://proxy.example:3128"), false, Some(&target))
            .expect_err("an https:// proxy cannot be honored");
        assert!(
            error.contains("unsupported proxy scheme") && error.contains("https"),
            "the reason must name the unsupported scheme: {error}"
        );
        // The reason must never embed the authored URL or its credentials.
        assert!(!error.contains("proxy.example"), "{error}");
    }

    #[test]
    fn resolve_rejects_an_unparseable_authored_proxy() {
        let target = Url::parse("http://origin.test:8000/v1").unwrap();
        let error = resolve(Some("not a url"), false, Some(&target))
            .expect_err("an unparseable proxy URL is an error");
        assert_eq!(error, "invalid proxy URL");
    }

    /// An ambient proxy variable that names a scheme this connector cannot
    /// speak is an error, not a direct connection: falling through to `None`
    /// would silently bypass the configured intermediary and whatever egress
    /// inspection or routing policy it represents.
    ///
    /// `from_env_for` reads the process environment, so this runs in a fresh
    /// child with every uppercase and lowercase proxy variable explicitly
    /// controlled — an inherited `no_proxy` would otherwise make the resolver
    /// correctly answer `Ok(None)` and the assertion would prove nothing.
    #[test]
    fn resolve_rejects_an_ambient_https_proxy_instead_of_going_direct() {
        const CHILD: &str = "AIPERF_AMBIENT_HTTPS_PROXY_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let mut child = std::process::Command::new(std::env::current_exe().unwrap());
            let module = module_path!().split_once("::").unwrap().1;
            child.args([
                "--exact",
                &format!(
                    "{module}::resolve_rejects_an_ambient_https_proxy_instead_of_going_direct"
                ),
                "--nocapture",
            ]);
            for key in [
                "HTTP_PROXY",
                "http_proxy",
                "HTTPS_PROXY",
                "https_proxy",
                "ALL_PROXY",
                "all_proxy",
                "NO_PROXY",
                "no_proxy",
            ] {
                child.env_remove(key);
            }
            let output = child
                .env(CHILD, "1")
                .env("HTTPS_PROXY", "https://proxy.example:3128")
                .output()
                .expect("ambient proxy child executes");
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("1 passed; 0 failed"),
                "{stdout}\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
            print!("{stdout}");
            return;
        }

        let target = Url::parse("https://origin.test/v1").unwrap();
        // Both the benchmark-path resolver and the per-hop dataset resolver
        // refuse; neither may report "no proxy applies".
        for resolved in [
            resolve(None, true, Some(&target)),
            ProxyConfig::from_env_for(&target),
        ] {
            let error = resolved.expect_err("an ambient https:// proxy cannot be honored");
            assert!(
                error.contains("unsupported proxy scheme"),
                "the reason must name the unsupported scheme: {error}"
            );
            assert!(!error.contains("proxy.example"), "{error}");
        }
        // A target the ambient proxy does not apply to stays an intentional
        // direct decision rather than an error.
        let loopback = Url::parse("https://127.0.0.1:8000/v1").unwrap();
        assert_eq!(ProxyConfig::from_env_for(&loopback), Ok(None));
    }

    /// A proxy variable holding bytes that are not valid Unicode is *present*,
    /// not absent. `std::env::var` reports `NotUnicode` for it; folding that
    /// into `None` reports "no proxy configured" and installs a direct route
    /// while the operator's proxy variable is set — the same fail-open this
    /// module refuses for an unparseable or unsupported value.
    ///
    /// Unix-only: only Unix environments can carry non-UTF-8 values.
    #[cfg(unix)]
    #[test]
    fn from_env_for_refuses_a_non_unicode_ambient_proxy_instead_of_going_direct() {
        const CHILD: &str = "AIPERF_NON_UNICODE_PROXY_CHILD";
        if std::env::var_os(CHILD).is_none() {
            use std::os::unix::ffi::OsStrExt;
            let mut child = std::process::Command::new(std::env::current_exe().unwrap());
            let module = module_path!().split_once("::").unwrap().1;
            child.args([
                "--exact",
                &format!(
                    "{module}::from_env_for_refuses_a_non_unicode_ambient_proxy_instead_of_going_direct"
                ),
                "--nocapture",
            ]);
            for key in [
                "HTTP_PROXY",
                "http_proxy",
                "HTTPS_PROXY",
                "https_proxy",
                "ALL_PROXY",
                "all_proxy",
                "NO_PROXY",
                "no_proxy",
            ] {
                child.env_remove(key);
            }
            // `\xff` is not valid UTF-8, so `std::env::var` reports `NotUnicode`.
            let unreadable = std::ffi::OsStr::from_bytes(b"http://proxy.example:3128/\xff");
            let output = child
                .env(CHILD, "1")
                .env("HTTP_PROXY", unreadable)
                .output()
                .expect("non-unicode proxy child executes");
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("1 passed; 0 failed"),
                "{stdout}\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
            print!("{stdout}");
            return;
        }

        let target = Url::parse("http://origin.test:8000/v1").unwrap();
        // Both the benchmark-path resolver and the per-hop dataset resolver
        // refuse; neither may report "no proxy applies".
        for resolved in [
            resolve(None, true, Some(&target)),
            ProxyConfig::from_env_for(&target),
        ] {
            let error = resolved.expect_err("an unreadable ambient proxy cannot be honoured");
            assert!(
                error.contains("HTTP_PROXY") && error.contains("not valid Unicode"),
                "the reason must name the variable and the defect: {error}"
            );
            // The reason must never embed the value, which may hold credentials.
            assert!(!error.contains("proxy.example"), "{error}");
        }
        // A target the ambient proxy does not apply to stays an intentional
        // direct decision rather than an error.
        let loopback = Url::parse("http://127.0.0.1:8000/v1").unwrap();
        assert_eq!(ProxyConfig::from_env_for(&loopback), Ok(None));
    }
}
