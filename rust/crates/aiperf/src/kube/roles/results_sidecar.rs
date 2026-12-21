// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native controller-pod results sidecar (`aiperf --kube-results-sidecar`).
//!
//! Serves the controller pod's shared `/results` volume so the operator can
//! recover artifacts after the controller container exits. The router is
//! deliberately minimal and separate from the results-server router: exactly
//! `GET /healthz`, `GET /api/results/list` and
//! `GET /api/results/files/{filename}`. It holds no Kubernetes client, eval
//! registry, archive, dashboard or management surface, so a request can never
//! reach one. Listing and download reuse the direct-mode bounded, no-follow,
//! streaming helpers; readiness gating (checkpoints before the ready marker,
//! everything after) is the same fail-closed policy.
//!
//! Settings keep the removed Python sidecar's names and tolerance: a malformed
//! port (parsed like Python's `int`) or log level falls back to its default
//! with a warning rather than crash-looping the container that exists to
//! preserve artifacts. SIGTERM and SIGINT drain in-flight responses for a
//! bounded time and exit 0. A blocking read already in progress on the volume
//! cannot be cancelled by the OS, so after the drain the runtime does not wait
//! for it: it is abandoned and the process exit reclaims it.

use std::{convert::Infallible, path::PathBuf, sync::Arc};

use aiperf_core::env::read_raw;
use aiperf_core::kubernetes_contracts::vocabulary::ports::{
    DEFAULT_RESULTS_SIDECAR_PORT, RESULTS_SIDECAR_PORT_ENV,
};
use anyhow::{Context, Result};
use bytes::Bytes;
use hyper::{Request, Response, StatusCode, service::service_fn};
use hyper_util::rt::TokioIo;
use tracing::level_filters::LevelFilter;

use super::{method_not_allowed_for, role_runtime};
use crate::local_results::{
    BuiltResponse, ResultFileCompression, ResultsBody, full_body, json_response,
    offload_archive_response, results_dir, sidecar_result_download_response,
    sidecar_result_listing,
};

/// The operator's `K8sEnvironment.RESULTS_SIDECAR_LOG_LEVEL` default.
const DEFAULT_LOG_LEVEL: &str = "info";
const DEFAULT_RESULTS_DIR: &str = "/results";
const FILES_PREFIX: &str = "/api/results/files/";

/// Documentation entry for the `AIPERF_RESULTS_SIDECAR_LOG_LEVEL` read.
///
/// @env type: trace, debug, info, warning, error or critical
/// @env default: info
/// @env description: Log level of the native controller-pod results sidecar (--kube-results-sidecar), case-insensitive after trimming; critical maps to error and warning to WARN. It replaces AIPERF_LOG for this role. An unset value silently uses the default; a non-Unicode or unrecognized value falls back with a warning.
pub const AIPERF_RESULTS_SIDECAR_LOG_LEVEL_ENV: &str = "AIPERF_RESULTS_SIDECAR_LOG_LEVEL";

/// Settings resolved from the environment, with any fallback explained.
struct SidecarSettings {
    port: u16,
    level: LevelFilter,
    warnings: Vec<String>,
}

/// What a request needs to serve one volume: the root plus the download
/// compression knobs, validated once at startup so no request parses the
/// environment.
struct Served {
    root: PathBuf,
    compression: ResultFileCompression,
}

/// Validate the `AIPERF_COMPRESSION_*` knobs the removed sidecar honored
/// (`Environment.COMPRESSION`). The Python app built `Environment` at import,
/// so an invalid value refused startup instead of quietly serving defaults;
/// the same refusal applies here, before the listener binds. The gzip level is
/// read by the shared download path, so it is validated here for the same
/// eager refusal.
fn resolve_compression() -> Result<ResultFileCompression> {
    super::compression_gzip_level()?;
    let zstd_level =
        aiperf_core::env::compression_zstd_level().map_err(|error| anyhow::anyhow!("{error}"))?;
    let chunk_size =
        aiperf_core::env::compression_chunk_size().map_err(|error| anyhow::anyhow!("{error}"))?;
    Ok(ResultFileCompression {
        zstd_level,
        chunk_size: usize::try_from(chunk_size)?,
    })
}

fn resolve_port(raw: Option<&str>, warnings: &mut Vec<String>) -> u16 {
    let Some(raw) = raw else {
        return DEFAULT_RESULTS_SIDECAR_PORT;
    };
    parse_port(raw).unwrap_or_else(|| {
        warnings.push(format!(
            "Ignoring invalid AIPERF_RESULTS_SIDECAR_PORT={raw:?}; falling back to {DEFAULT_RESULTS_SIDECAR_PORT}"
        ));
        DEFAULT_RESULTS_SIDECAR_PORT
    })
}

/// The removed sidecar parsed the port with Python's `int(...)`: surrounding
/// whitespace, one optional `+`, and single underscores between digits are
/// accepted; the result must then be a valid TCP port (1..=65535). Only ASCII
/// digits are taken, so the operator's rendered decimal always round-trips.
fn parse_port(raw: &str) -> Option<u16> {
    let text = raw.trim();
    let digits = text.strip_prefix('+').unwrap_or(text);
    if digits.starts_with('_') || digits.ends_with('_') || digits.contains("__") {
        return None;
    }
    let plain: String = digits
        .chars()
        .filter(|&character| character != '_')
        .collect();
    if plain.is_empty() || !plain.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    plain.parse::<u16>().ok().filter(|port| *port >= 1)
}

fn resolve_level(raw: Option<&str>, warnings: &mut Vec<String>) -> LevelFilter {
    let default = LevelFilter::INFO;
    let Some(raw) = raw else {
        return default;
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "trace" => LevelFilter::TRACE,
        "debug" => LevelFilter::DEBUG,
        "info" => LevelFilter::INFO,
        "warning" => LevelFilter::WARN,
        "error" | "critical" => LevelFilter::ERROR,
        _ => {
            warnings.push(format!(
                "Ignoring invalid AIPERF_RESULTS_SIDECAR_LOG_LEVEL={raw:?}; falling back to {DEFAULT_LOG_LEVEL:?}"
            ));
            default
        }
    }
}

fn read_setting(name: &'static str, warnings: &mut Vec<String>) -> Option<String> {
    match read_raw(name) {
        Ok(value) => value,
        Err(_) => {
            // A non-Unicode value can be neither a port nor a level; keep the
            // default, and say so without echoing bytes into the log.
            warnings.push(format!("Ignoring non-Unicode {name}; using its default"));
            None
        }
    }
}

fn resolve_settings() -> SidecarSettings {
    let mut warnings = Vec::new();
    let port = read_setting(RESULTS_SIDECAR_PORT_ENV, &mut warnings);
    let port = resolve_port(port.as_deref(), &mut warnings);
    let level = read_setting(AIPERF_RESULTS_SIDECAR_LOG_LEVEL_ENV, &mut warnings);
    let level = resolve_level(level.as_deref(), &mut warnings);
    SidecarSettings {
        port,
        level,
        warnings,
    }
}

/// Run the sidecar until the process is terminated.
///
/// Dispatch skips the ordinary bootstrap subscriber for this role (see
/// `should_initialize_logging`), so the level resolved here is the one that
/// applies from the first event.
pub(super) fn run_results_sidecar() -> Result<()> {
    // Refuse invalid compression knobs before anything else, like the oracle's
    // import-time `Environment`; the error reaches stderr through dispatch.
    let compression = resolve_compression()?;
    let settings = resolve_settings();
    tracing_subscriber::fmt()
        .with_max_level(settings.level)
        .with_writer(std::io::stderr)
        .with_ansi(false)
        .try_init()
        .map_err(|error| anyhow::anyhow!("install results sidecar log subscriber: {error}"))?;
    for warning in &settings.warnings {
        tracing::warn!("{warning}");
    }
    let served = Served {
        root: results_dir(DEFAULT_RESULTS_DIR),
        compression,
    };
    let runtime = role_runtime()?;
    let result = runtime.block_on(serve(served, settings.port));
    // Dropping a runtime waits for every already-running `spawn_blocking`
    // task, and an OS read cannot be cancelled, so a stalled volume read would
    // outlive the bounded drain. The sidecar has no blocking writes: abandoning
    // read-only I/O is safe, and the process exits as soon as this returns.
    runtime.shutdown_timeout(std::time::Duration::ZERO);
    result
}

/// How long in-flight responses may finish after a shutdown signal. Idle
/// keep-alive connections close at once; this bounds a slow large download so
/// the container still stops inside Kubernetes' default grace period.
const SHUTDOWN_DRAIN: std::time::Duration = std::time::Duration::from_secs(10);

/// Shutdown signals this role owns. As a container's PID 1 the process gets no
/// default action for SIGTERM, so without a registered handler `kubelet` could
/// only reach it with SIGKILL after the grace period; uvicorn, which this
/// replaces, drained and exited on SIGTERM/SIGINT. Other roles are unchanged.
#[cfg(unix)]
struct ShutdownSignal {
    terminate: tokio::signal::unix::Signal,
    interrupt: tokio::signal::unix::Signal,
}

#[cfg(unix)]
impl ShutdownSignal {
    fn register() -> Result<Self> {
        use tokio::signal::unix::{SignalKind, signal};
        Ok(Self {
            terminate: signal(SignalKind::terminate())
                .context("register results sidecar SIGTERM handler")?,
            interrupt: signal(SignalKind::interrupt())
                .context("register results sidecar SIGINT handler")?,
        })
    }

    async fn recv(&mut self) -> &'static str {
        tokio::select! {
            _ = self.terminate.recv() => "SIGTERM",
            _ = self.interrupt.recv() => "SIGINT",
        }
    }
}

#[cfg(not(unix))]
struct ShutdownSignal;

#[cfg(not(unix))]
impl ShutdownSignal {
    fn register() -> Result<Self> {
        Ok(Self)
    }

    async fn recv(&mut self) -> &'static str {
        if tokio::signal::ctrl_c().await.is_err() {
            // No console to interrupt: serve until the process is killed.
            std::future::pending::<()>().await;
        }
        "CTRL_C"
    }
}

async fn serve(served: Served, port: u16) -> Result<()> {
    let mut shutdown = ShutdownSignal::register()?;
    let listener = tokio::net::TcpListener::bind((std::net::Ipv4Addr::UNSPECIFIED, port))
        .await
        .with_context(|| format!("bind native results sidecar on port {port}"))?;
    tracing::info!(port, results_dir = ?served.root, "results sidecar listening");
    let served = Arc::new(served);
    let (drain, _) = tokio::sync::watch::channel(false);
    let mut connections = tokio::task::JoinSet::new();
    let signal = loop {
        let accepted = tokio::select! {
            signal = shutdown.recv() => break signal,
            accepted = listener.accept() => accepted,
            // Reap finished connections so the set stays bounded.
            Some(_) = connections.join_next(), if !connections.is_empty() => continue,
        };
        let stream = match accepted {
            Ok((stream, _)) => stream,
            Err(error) => {
                // A transient accept failure (descriptor pressure, an aborted
                // handshake) must not end the server that preserves artifacts.
                tracing::warn!(%error, "results sidecar accept failed");
                tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                continue;
            }
        };
        let served = served.clone();
        let mut draining = drain.subscribe();
        connections.spawn(async move {
            let service = service_fn(move |request: Request<hyper::body::Incoming>| {
                let served = served.clone();
                async move {
                    let method = request.method().clone();
                    let path = request.uri().path().to_owned();
                    let query = request.uri().query().map(str::to_owned);
                    let response =
                        respond(&served, &method, &path, query.as_deref(), request.headers())
                            .await;
                    tracing::debug!(%method, path = ?path, status = response.status().as_u16(), "results sidecar request");
                    Ok::<_, Infallible>(response)
                }
            });
            let connection = hyper::server::conn::http1::Builder::new()
                .serve_connection(TokioIo::new(stream), service);
            tokio::pin!(connection);
            tokio::select! {
                _ = connection.as_mut() => {}
                _ = draining.changed() => {
                    // Finish an in-flight response, then close; an idle
                    // keep-alive connection closes immediately.
                    connection.as_mut().graceful_shutdown();
                    let _ = connection.as_mut().await;
                }
            }
        });
    };
    tracing::info!(signal, "results sidecar shutting down");
    drop(listener);
    let _ = drain.send(true);
    let drained = tokio::time::timeout(SHUTDOWN_DRAIN, async {
        while connections.join_next().await.is_some() {}
    })
    .await;
    if drained.is_err() {
        tracing::warn!("results sidecar abandoned in-flight responses after the drain bound");
    }
    Ok(())
}

enum Route<'a> {
    Health,
    List,
    File(&'a str),
    Unknown,
}

fn route(path: &str) -> Route<'_> {
    match path {
        "/healthz" => Route::Health,
        "/api/results/list" => Route::List,
        _ => path
            .strip_prefix(FILES_PREFIX)
            .map_or(Route::Unknown, Route::File),
    }
}

fn not_found() -> Response<ResultsBody> {
    Response::builder()
        .status(StatusCode::NOT_FOUND)
        .header(hyper::header::CONTENT_TYPE, "application/json")
        .body(full_body(Bytes::from_static(br#"{"detail":"Not Found"}"#)))
        .or_internal_error("static sidecar response")
}

/// The route a request with no matching path is redirected to, mirroring
/// Starlette's `redirect_slashes`: a path ending in `/` retries without its
/// trailing slashes, any other path retries with one added, and the redirect
/// happens only when that alternative is a real route (for any method).
///
/// The target is always one of three fixed paths (`/healthz`,
/// `/api/results/list`, `/api/results/files/`), never request text, so the
/// redirect cannot be steered off-site.
fn redirect_target(path: &str) -> Option<&'static str> {
    if path.is_empty() || path == "/" {
        return None;
    }
    let alternative = if path.ends_with('/') {
        path.trim_end_matches('/').to_owned()
    } else {
        format!("{path}/")
    };
    match route(&alternative) {
        Route::Health => Some("/healthz"),
        Route::List => Some("/api/results/list"),
        Route::File("") => Some("/api/results/files/"),
        Route::File(_) | Route::Unknown => None,
    }
}

/// `307` to `target`, retaining the query string. Starlette builds an absolute
/// `Location` from the request's `Host` header; a relative one reaches the same
/// resource without trusting that header.
fn redirect_response(target: &str, query: Option<&str>) -> Response<ResultsBody> {
    let location = match query {
        Some(query) if !query.is_empty() => format!("{target}?{query}"),
        _ => target.to_owned(),
    };
    Response::builder()
        .status(StatusCode::TEMPORARY_REDIRECT)
        .header(hyper::header::LOCATION, location)
        .header(hyper::header::CONTENT_LENGTH, "0")
        .body(full_body(Bytes::new()))
        .unwrap_or_else(|_| not_found())
}

/// Answer one request. Only `GET` is served, matching the removed FastAPI
/// app's `@app.get` routes. FastAPI's `APIRoute.__init__` assigns
/// `route.methods` directly from the decorator's methods and does not call
/// Starlette's `Route.__init__`, so it never gains that class's automatic
/// `HEAD` registration: `HEAD` on a `@app.get` route is `405` with
/// `Allow: GET`. A known path with another method is `405`, a path that
/// differs from a route only by a trailing slash is a `307`, and anything
/// else is `404`.
async fn respond(
    served: &Arc<Served>,
    method: &hyper::Method,
    path: &str,
    query: Option<&str>,
    headers: &hyper::HeaderMap,
) -> Response<ResultsBody> {
    let route = route(path);
    if matches!(route, Route::Unknown) {
        return redirect_target(path)
            .map_or_else(not_found, |target| redirect_response(target, query));
    }
    if method != hyper::Method::GET {
        return method_not_allowed_for("GET");
    }
    match route {
        Route::Health => json_response(StatusCode::OK, serde_json::json!({"status": "ok"})),
        Route::List => {
            let served = served.clone();
            offload_archive_response(move || match sidecar_result_listing(&served.root) {
                Ok(listing) => json_response(StatusCode::OK, listing),
                Err(error) => {
                    // A listing that failed for any reason other than an entry
                    // vanishing must not read as an empty, unready volume.
                    tracing::warn!(%error, "results sidecar listing failed");
                    json_response(
                        StatusCode::SERVICE_UNAVAILABLE,
                        serde_json::json!({"detail": "results listing is unavailable"}),
                    )
                }
            })
            .await
        }
        // The removed app's `{filename:path}` accepted an empty name, which
        // resolved to the volume root and was never a file.
        Route::File("") => json_response(
            StatusCode::NOT_FOUND,
            serde_json::json!({"detail": "Result file not found: "}),
        ),
        Route::File(encoded) => {
            let served = served.clone();
            let encoded = encoded.to_owned();
            let headers = headers.clone();
            offload_archive_response(move || {
                sidecar_result_download_response(
                    served.root.as_path(),
                    &encoded,
                    &headers,
                    served.compression,
                )
            })
            .await
        }
        Route::Unknown => not_found(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn port_falls_back_on_every_malformed_value() {
        for raw in ["abc", "0", "65536", "-1", "", "9091.5"] {
            let mut warnings = Vec::new();
            assert_eq!(
                resolve_port(Some(raw), &mut warnings),
                DEFAULT_RESULTS_SIDECAR_PORT,
                "{raw}"
            );
            assert_eq!(warnings.len(), 1, "{raw}");
        }
        let mut warnings = Vec::new();
        for (raw, expected) in [
            (" 9191 ", 9191),
            ("+9191", 9191),
            ("9_191", 9191),
            ("009191", 9191),
            ("65535", 65535),
            ("1", 1),
        ] {
            assert_eq!(resolve_port(Some(raw), &mut warnings), expected, "{raw}");
        }
        for raw in ["_9191", "9191_", "91__91", "+_91", "++91", "٩١٩١"] {
            let mut rejected = Vec::new();
            assert_eq!(
                resolve_port(Some(raw), &mut rejected),
                DEFAULT_RESULTS_SIDECAR_PORT,
                "{raw}"
            );
            assert_eq!(rejected.len(), 1, "{raw}");
        }
        assert_eq!(
            resolve_port(None, &mut warnings),
            DEFAULT_RESULTS_SIDECAR_PORT
        );
        assert!(warnings.is_empty());
    }

    #[test]
    fn level_accepts_the_operator_domain_and_falls_back_otherwise() {
        let mut warnings = Vec::new();
        for (raw, expected) in [
            ("trace", LevelFilter::TRACE),
            ("DEBUG", LevelFilter::DEBUG),
            (" info ", LevelFilter::INFO),
            ("warning", LevelFilter::WARN),
            ("error", LevelFilter::ERROR),
            ("critical", LevelFilter::ERROR),
        ] {
            assert_eq!(resolve_level(Some(raw), &mut warnings), expected, "{raw}");
        }
        assert!(warnings.is_empty());
        assert_eq!(
            resolve_level(Some("warn"), &mut warnings),
            LevelFilter::INFO
        );
        assert_eq!(warnings.len(), 1);
    }

    #[test]
    fn trailing_slash_redirects_target_only_fixed_routes() {
        for (path, target) in [
            ("/healthz/", Some("/healthz")),
            ("/healthz//", Some("/healthz")),
            ("/api/results/list/", Some("/api/results/list")),
            ("/api/results/files", Some("/api/results/files/")),
            ("/nope", None),
            ("/nope/", None),
            ("/", None),
            ("", None),
            ("//evil.example//", None),
            ("//evil.example", None),
            ("/api/v1/jobs/", None),
        ] {
            assert_eq!(redirect_target(path), target, "{path}");
        }
        let response = redirect_response("/api/results/list", Some("a=1&b=%2f"));
        assert_eq!(response.status(), StatusCode::TEMPORARY_REDIRECT);
        assert_eq!(
            response.headers()[hyper::header::LOCATION],
            "/api/results/list?a=1&b=%2f"
        );
    }

    #[test]
    fn router_is_exactly_the_three_sidecar_routes() {
        assert!(matches!(route("/healthz"), Route::Health));
        assert!(matches!(route("/api/results/list"), Route::List));
        assert!(matches!(
            route("/api/results/files/a/b.json"),
            Route::File("a/b.json")
        ));
        for path in [
            "/health",
            "/",
            "/api/v1/jobs",
            "/api/v1/results",
            "/admin/index/rebuild",
            "/api/v1/evals/x",
            "/eval/x",
            "/api/results/list/",
            "/api/results/files",
        ] {
            assert!(matches!(route(path), Route::Unknown), "{path}");
        }
    }
}
