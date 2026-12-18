// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! TLS/HTTPS termination for the mock server's HTTP and gRPC listeners.
//!
//! The optional rustls frontend supports AIPerf's HTTPS and `grpcs` transports:
//! the runner's HTTP client
//! (`rustls_config`) negotiates
//! ALPN `h2` then `http/1.1` and, with `endpoint.ssl_verify=false`, installs a
//! `NoCertificateVerification` verifier — so a self-signed cert is accepted and
//! the server side only needs to advertise the same two ALPN protocols. The
//! tonic `grpcs` client (`aiperf_engine::grpc_wire::transport`) negotiates `h2`.
//!
//! Rustls cannot infer a process-global
//! crypto provider when both `aws-lc-rs` and `ring` are linked (the full runner
//! links both), so every `ServerConfig` is built with an explicit
//! `aws_lc_rs::default_provider()` — the same provider the client's
//! `rustls_config` selects.

use std::io::BufReader;
use std::path::Path;
use std::sync::Arc;

use anyhow::Context;
use hyper_util::rt::{TokioExecutor, TokioIo};
use hyper_util::server::conn::auto::Builder as ConnBuilder;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use tokio_rustls::TlsAcceptor;
use tower::Service;

use crate::config::MockServerConfig;

/// ALPN protocols advertised by every TLS listener, in server-preference order.
/// `h2` first (HTTP/2 over TLS, and the only protocol tonic `grpcs` clients
/// negotiate) then `http/1.1`, matching the runner client's
/// `alpn_protocols = vec![b"h2", b"http/1.1"]`.
const ALPN_PROTOCOLS: &[&[u8]] = &[b"h2", b"http/1.1"];

/// Subject-alternative names baked into a `--tls-self-signed` certificate.
/// Both loopback forms the runner may dial (`https://127.0.0.1:...` and
/// `https://localhost:...`).
const SELF_SIGNED_SANS: &[&str] = &["127.0.0.1", "localhost"];

/// Build the TLS acceptor implied by `config`, or `None` for cleartext.
///
/// Precedence: an explicit `--tls-cert`/`--tls-key` pair wins; otherwise
/// `--tls-self-signed` mints an in-memory cert. Supplying only one of
/// cert/key is a configuration error. Returns `Ok(None)` when no TLS flag is set.
pub fn build_acceptor(config: &MockServerConfig) -> anyhow::Result<Option<TlsAcceptor>> {
    match (&config.tls_cert, &config.tls_key) {
        (Some(cert), Some(key)) => Ok(Some(acceptor_from_files(cert, key)?)),
        (Some(_), None) | (None, Some(_)) => {
            anyhow::bail!("--tls-cert and --tls-key must be provided together")
        }
        (None, None) if config.tls_self_signed => Ok(Some(self_signed_acceptor()?)),
        (None, None) => Ok(None),
    }
}

/// Build a [`TlsAcceptor`] with an in-memory certificate for loopback clients.
pub fn self_signed_acceptor() -> anyhow::Result<TlsAcceptor> {
    let (certs, key) = self_signed_material()?;
    acceptor_from_material(certs, key)
}

/// A [`TlsAcceptor`] built from PEM cert-chain and private-key files.
pub fn acceptor_from_files(cert_path: &str, key_path: &str) -> anyhow::Result<TlsAcceptor> {
    let (certs, key) = load_pem(Path::new(cert_path), Path::new(key_path))?;
    acceptor_from_material(certs, key)
}

/// Generate a self-signed cert + PKCS#8 key for [`SELF_SIGNED_SANS`].
fn self_signed_material() -> anyhow::Result<(Vec<CertificateDer<'static>>, PrivateKeyDer<'static>)>
{
    let sans: Vec<String> = SELF_SIGNED_SANS.iter().map(|s| s.to_string()).collect();
    let generated =
        rcgen::generate_simple_self_signed(sans).context("generate self-signed certificate")?;
    let cert = generated.cert.der().clone();
    let key = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(generated.key_pair.serialize_der()));
    Ok((vec![cert], key))
}

/// Parse a PEM cert-chain file and a PEM private-key file (PKCS#8, RSA/PKCS#1,
/// or SEC1) into DER material.
fn load_pem(
    cert_path: &Path,
    key_path: &Path,
) -> anyhow::Result<(Vec<CertificateDer<'static>>, PrivateKeyDer<'static>)> {
    let cert_pem = std::fs::read(cert_path)
        .with_context(|| format!("read TLS cert {}", cert_path.display()))?;
    let certs = rustls_pemfile::certs(&mut BufReader::new(&cert_pem[..]))
        .collect::<Result<Vec<_>, _>>()
        .with_context(|| format!("parse TLS cert PEM {}", cert_path.display()))?;
    if certs.is_empty() {
        anyhow::bail!("no certificates found in {}", cert_path.display());
    }

    let key_pem =
        std::fs::read(key_path).with_context(|| format!("read TLS key {}", key_path.display()))?;
    let key = rustls_pemfile::private_key(&mut BufReader::new(&key_pem[..]))
        .with_context(|| format!("parse TLS key PEM {}", key_path.display()))?
        .with_context(|| format!("no private key found in {}", key_path.display()))?;
    Ok((certs, key))
}

/// Assemble a rustls [`ServerConfig`] (ALPN `h2`+`http/1.1`, no client auth,
/// explicit aws-lc-rs provider) and wrap it as a [`TlsAcceptor`].
fn acceptor_from_material(
    certs: Vec<CertificateDer<'static>>,
    key: PrivateKeyDer<'static>,
) -> anyhow::Result<TlsAcceptor> {
    // Both providers may be linked, so rustls requires an explicit choice.
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let mut server_config = rustls::ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .context("aws-lc supports rustls safe default protocol versions")?
        .with_no_client_auth()
        .with_single_cert(certs, key)
        .context("install TLS certificate + key")?;
    server_config.alpn_protocols = ALPN_PROTOCOLS.iter().map(|p| p.to_vec()).collect();
    Ok(TlsAcceptor::from(Arc::new(server_config)))
}

/// HTTP/2 connection-level receive window advertised by the mock.
///
/// Hyper's default is 1 MiB. A recorded-trace request body can be several
/// hundred KiB, so at the default only about one body per connection can be in
/// flight and every further stream waits on window replenishment.
///
/// Adaptive flow control is deliberately NOT enabled. `adaptive_window(true)`
/// overrides both window sizes back to the 65,535-byte spec default and grows
/// them only by BDP probing, which would leave a connection starting *smaller*
/// than hyper's own default. See `hyper::server::conn::http2::Builder`:
/// "Enabling this will override the limits set in `initial_stream_window_size`
/// and `initial_connection_window_size`."
const H2_CONNECTION_WINDOW_BYTES: u32 = 16 * 1024 * 1024;
/// Per-stream receive window, raised with the connection window so a single
/// large body is not the limiting factor either.
const H2_STREAM_WINDOW_BYTES: u32 = 4 * 1024 * 1024;
/// Unaccepted-then-reset streams tolerated before HTTP/2 sends a
/// connection-level ENHANCE_YOUR_CALM GOAWAY. h2's default is 20, which a
/// cancellation burst on a healthy connection can reach.
const H2_MAX_PENDING_ACCEPT_RESETS: usize = 1024;

/// Serve HTTP/1.1 and HTTP/2 with optional TLS termination.
///
/// A positive `max_concurrent_streams` overrides Hyper's HTTP/2 setting; zero
/// preserves Hyper's default and does not affect HTTP/1.1.
pub async fn serve_http(
    listener: tokio::net::TcpListener,
    router: axum::Router,
    acceptor: Option<TlsAcceptor>,
    max_concurrent_streams: u32,
) -> anyhow::Result<()> {
    let make_service = router.into_make_service();
    loop {
        let (stream, peer) = match listener.accept().await {
            Ok(v) => v,
            Err(e) => {
                tracing::warn!(error = %e, "accept error");
                continue;
            }
        };
        // Nagle delays small streaming frames.
        let _ = stream.set_nodelay(true);

        let tower_service = match make_service.clone().call(peer).await {
            Ok(svc) => svc,
            Err(e) => {
                tracing::warn!(error = %e, "make_service error");
                continue;
            }
        };
        let acceptor = acceptor.clone();

        tokio::spawn(async move {
            let hyper_service =
                hyper::service::service_fn(move |req: hyper::Request<hyper::body::Incoming>| {
                    tower_service.clone().call(req)
                });
            let mut builder = ConnBuilder::new(TokioExecutor::new());
            {
                // Hyper's server defaults are a 1 MiB connection window and
                // adaptive flow control off. A benchmark request body can be
                // hundreds of KiB, so at the default only about one body per
                // connection can be in flight: every further stream waits on
                // window replenishment, and because HTTP/2 assigns connection
                // window first-come-first-served with no fairness, extra
                // streams add queue depth rather than throughput. Raising the
                // connection window lets many large bodies travel at once;
                // the stream window is raised with it so a single body is not
                // the limit either.
                //
                // `adaptive_window` is not set: it would reset both sizes to
                // the 65,535-byte spec default, and the sizes below are the
                // whole point.
                let mut h2 = builder.http2();
                h2.initial_connection_window_size(H2_CONNECTION_WINDOW_BYTES)
                    .initial_stream_window_size(H2_STREAM_WINDOW_BYTES)
                    // h2's default is 20 unaccepted-then-reset streams, after
                    // which it sends a connection-level ENHANCE_YOUR_CALM
                    // GOAWAY that kills every stream on the connection. A
                    // client cancelling a burst of queued streams would trip
                    // that on a healthy connection.
                    .max_pending_accept_reset_streams(H2_MAX_PENDING_ACCEPT_RESETS);
                if max_concurrent_streams > 0 {
                    h2.max_concurrent_streams(max_concurrent_streams);
                }
            }
            match acceptor {
                Some(acceptor) => {
                    let tls_stream = match acceptor.accept(stream).await {
                        Ok(s) => s,
                        Err(e) => {
                            tracing::warn!(%peer, "TLS handshake error: {e}");
                            return;
                        }
                    };
                    let io = TokioIo::new(tls_stream);
                    if let Err(e) = builder
                        .serve_connection_with_upgrades(io, hyper_service)
                        .await
                    {
                        tracing::warn!(%peer, "connection error: {e}");
                    }
                }
                None => {
                    let io = TokioIo::new(stream);
                    if let Err(e) = builder
                        .serve_connection_with_upgrades(io, hyper_service)
                        .await
                    {
                        tracing::warn!(%peer, "connection error: {e}");
                    }
                }
            }
        });
    }
}

/// Build a listener bound to `addr` with the same tuning as the cleartext path,
/// without `SO_REUSEPORT`. Convenience for tests that pair [`serve_http`] with
/// a fresh listener.
pub fn bind(addr: std::net::SocketAddr) -> anyhow::Result<tokio::net::TcpListener> {
    crate::listener::build_listener(addr, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn self_signed_material_yields_one_cert_and_key() {
        let (certs, _key) = self_signed_material().expect("generate self-signed");
        assert_eq!(certs.len(), 1, "one leaf certificate");
    }

    #[test]
    fn self_signed_acceptor_builds() {
        self_signed_acceptor().expect("build self-signed acceptor");
    }

    #[test]
    fn build_acceptor_none_without_tls_flags() {
        let cfg = MockServerConfig::default();
        assert!(build_acceptor(&cfg).expect("no-tls").is_none());
    }

    #[test]
    fn build_acceptor_self_signed() {
        let cfg = MockServerConfig {
            tls_self_signed: true,
            ..MockServerConfig::default()
        };
        assert!(build_acceptor(&cfg).expect("self-signed").is_some());
    }

    #[test]
    fn build_acceptor_rejects_half_pair() {
        let cfg = MockServerConfig {
            tls_cert: Some("/tmp/cert.pem".to_string()),
            ..MockServerConfig::default()
        };
        assert!(build_acceptor(&cfg).is_err());
    }
}
