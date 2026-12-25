// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf-mock-server` process entry point.

use std::net::SocketAddr;

// mimalloc as the non-Windows global allocator: the request hot path is allocation-heavy
// across all worker threads, and mimalloc's per-thread heaps avoid the arena
// lock contention that made glibc malloc ~28% of server CPU under load.
#[global_allocator]
#[cfg(not(windows))]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use aiperf_mock_server::listener::{announce_listening, build_listener};
use aiperf_mock_server::{LogLevel, MockServerConfig, balancer, build_router, tls};
use anyhow::Context;
use clap::Parser;
use tracing_subscriber::EnvFilter;
use tracing_subscriber::filter::LevelFilter;

fn main() -> anyhow::Result<()> {
    let config = load_config()?;

    init_tracing(config.log_level);

    if config.codex_bridge {
        anyhow::ensure!(
            !config.blocking
                && !config.uring
                && !config.ludicrous_speed
                && config.processes == 1
                && config.grpc_port.is_none()
                && config.uds.is_none()
                && config.record_requests.is_none()
                && !config.reuse_port,
            "Codex bridge requires the single-process HTTP engine without recording or --reuse-port"
        );
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()?;
        return runtime.block_on(aiperf_mock_server::codex_bridge::serve(&config));
    }

    if config.ludicrous_speed {
        return aiperf_mock_server::fastmock::run(&config);
    }

    if config.blocking {
        return aiperf_mock_server::blocking::run(&config);
    }

    if config.uring {
        #[cfg(all(feature = "uring", target_os = "linux"))]
        {
            return aiperf_mock_server::uring::run(&config);
        }
        #[cfg(not(all(feature = "uring", target_os = "linux")))]
        {
            anyhow::bail!(
                "--uring requires Linux and a build with `--features uring` (io_uring/monoio engine)"
            );
        }
    }

    // `0` selects one child per available CPU; `1` serves directly.
    let processes = if config.processes == 0 {
        num_cpus::get().max(1)
    } else {
        config.processes
    };
    if processes > 1 {
        // The HTTP-only balancer cannot splice the separate gRPC or UDS listeners.
        if config.grpc_port.is_some() {
            tracing::warn!(
                "--grpc-port is ignored with --processes > 1 (the balancer is HTTP-only); \
                 gRPC is not served in multi-process mode"
            );
        }
        if config.uds.is_some() {
            tracing::warn!(
                "--uds is ignored with --processes > 1 (the balancer is TCP-only); \
                 the Unix-domain socket listener is not served in multi-process mode"
            );
        }
        return balancer::run(config, processes);
    }

    let worker_threads = if config.workers > 0 {
        config.workers
    } else {
        num_cpus::get()
    };
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .worker_threads(worker_threads)
        .max_blocking_threads(1024)
        .thread_name("aiperf-mock")
        .build()?;

    runtime.block_on(async move { serve(config, worker_threads).await })
}

async fn serve(config: MockServerConfig, worker_threads: usize) -> anyhow::Result<()> {
    tracing::info!(
        host = %config.host,
        port = config.port,
        fast = config.fast,
        workers = worker_threads,
        "Starting AIPerf Mock Server (Rust)"
    );

    if !config.no_tokenizer {
        aiperf_mock_server::tokens::load_corpus();
    }

    // `--record-requests`: load the configured tokenizer and open
    // the JSONL recorder before the state so request handlers can record.
    let request_recorder = match &config.record_requests {
        Some(path) => Some(open_request_recorder(&config, path).await?),
        None => None,
    };

    let host: std::net::IpAddr = config
        .host
        .parse()
        .unwrap_or(std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST));
    let addr = SocketAddr::new(host, config.port);
    let state = aiperf_mock_server::app::build_state_with_recorder(
        config.clone(),
        request_recorder.clone(),
    )?;

    // HTTP and gRPC share the certificate and ALPN policy.
    let acceptor = tls::build_acceptor(&config)?;
    if acceptor.is_some() {
        let mode = if config.tls_self_signed && config.tls_cert.is_none() {
            "self-signed"
        } else {
            "cert/key"
        };
        tracing::info!(%addr, tls = mode, "TLS enabled (ALPN h2 + http/1.1)");
    }

    // The gRPC listener shares state and TLS configuration with HTTP.
    if let Some(grpc_port) = config.grpc_port {
        let grpc_addr = SocketAddr::new(host, grpc_port);
        let grpc_state = state.clone();
        let grpc_acceptor = acceptor.clone();
        let reuse_port = config.reuse_port;
        tokio::spawn(async move {
            if let Err(error) = aiperf_mock_server::grpc::serve_grpc_with_tls(
                grpc_addr,
                grpc_state,
                grpc_acceptor,
                reuse_port,
            )
            .await
            {
                tracing::error!(%grpc_addr, "gRPC server exited: {error}");
            }
        });
    }

    let router = build_router(state);

    // The UDS transport requires HTTP/1.1.
    #[cfg(unix)]
    if let Some(uds_path) = config.uds.clone() {
        let uds_router = router.clone();
        tokio::spawn(async move {
            if let Err(error) =
                aiperf_mock_server::listener::serve_router_uds(uds_router, &uds_path).await
            {
                tracing::error!(%uds_path, "UDS server exited: {error}");
            }
        });
    }

    // Bind before announcing: with `--port 0` the kernel picks the port, so a
    // caller that reads this line to learn it must be handed the bound one.
    let listener = build_listener(addr, config.reuse_port)?;
    announce_listening(listener.local_addr()?);

    let shutdown = shutdown_signal()?;
    let server = tls::serve_http(listener, router, acceptor, config.max_concurrent_streams);
    tokio::select! {
        result = server => result?,
        () = shutdown => {
            // SIGTERM/SIGINT flush the `--record-requests` distribution
            // summary, mirroring the oracle's shutdown hook.
            if let Some(recorder) = &request_recorder {
                recorder.close();
            }
        }
    }
    Ok(())
}

/// The recorder tokenizes with the configured `--tokenizer` (the flag law
/// guarantees `--no-tokenizer` is off). `"builtin"` selects the bundled
/// o200k_base tiktoken encoding, matching the oracle's default; anything else
/// resolves as a HuggingFace repository id.
async fn open_request_recorder(
    config: &MockServerConfig,
    path: &str,
) -> anyhow::Result<std::sync::Arc<aiperf_mock_server::request::recorder::RequestRecorder>> {
    let tokenizer: std::sync::Arc<dyn aiperf_core::model::exchange::TextTokenizer> =
        match config.tokenizer.as_str() {
            "builtin" | "o200k_base" => {
                std::sync::Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin())
            }
            _ => {
                let directory =
                    aiperf_core::tokenizers::download_hugging_face_tokenizer(&config.tokenizer)
                        .await?;
                std::sync::Arc::new(
                    aiperf_core::tokenizers::HuggingFaceTokenizer::from_directory(&directory)?,
                )
            }
        };
    if config.record_request_bodies {
        tracing::warn!("request body recording enabled: payloads may contain secrets");
    }
    if config.record_request_headers {
        tracing::warn!(
            "request header recording enabled: credential-bearing headers are written as \
             [REDACTED], other headers may still contain secrets"
        );
    }
    let recorder = aiperf_mock_server::request::recorder::RequestRecorder::open(
        path,
        tokenizer,
        config.record_request_bodies,
    )
    .with_context(|| {
        if config.record_request_bodies {
            format!("opening request recording {path} with private sidecar {path}.bodies.jsonl")
        } else {
            format!("opening request recording {path}")
        }
    })?;
    Ok(std::sync::Arc::new(recorder))
}

/// Register the shutdown signals and return a future that resolves on the
/// first SIGINT (Ctrl-C) or, on Unix, SIGTERM. Registration happens before the
/// HTTP accept loop starts, so a process that cannot install a SIGTERM handler
/// fails before serving HTTP; auxiliary gRPC/UDS tasks may already be serving.
fn shutdown_signal() -> anyhow::Result<impl std::future::Future<Output = ()>> {
    #[cfg(unix)]
    let mut terminate = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        .context("registering the SIGTERM handler")?;
    Ok(async move {
        let ctrl_c = tokio::signal::ctrl_c();
        #[cfg(unix)]
        tokio::select! {
            _ = ctrl_c => {}
            _ = terminate.recv() => {}
        }
        #[cfg(not(unix))]
        {
            let _ = ctrl_c.await;
        }
    })
}

/// Load CLI configuration or the fully resolved child-process configuration.
fn load_config() -> anyhow::Result<MockServerConfig> {
    if let Ok(json) = std::env::var(balancer::CONFIG_JSON_ENV) {
        let config: MockServerConfig = serde_json::from_str(&json)
            .map_err(|e| anyhow::anyhow!("invalid {}: {e}", balancer::CONFIG_JSON_ENV))?;
        return config.resolve();
    }
    MockServerConfig::parse().resolve()
}

fn init_tracing(level: LogLevel) {
    let filter = EnvFilter::builder()
        .with_default_directive(level_to_filter(level).into())
        .with_env_var("AIPERF_MOCK_LOG")
        .from_env_lossy();
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        // The fmt writer is stdout. Its probe feeds the shared policy's
        // NO_COLOR/CLICOLOR_FORCE/CLICOLOR/TERM/CI rules.
        // CLICOLOR=0/TERM=dumb regressions are lib-level, not binary PTY proof.
        .with_ansi(aiperf_mock_server::terminal::stdout_is_ansi_enabled())
        .try_init();
}

fn level_to_filter(level: LogLevel) -> LevelFilter {
    match level {
        LogLevel::Trace => LevelFilter::TRACE,
        LogLevel::Debug => LevelFilter::DEBUG,
        LogLevel::Info => LevelFilter::INFO,
        LogLevel::Warning => LevelFilter::WARN,
        LogLevel::Error | LogLevel::Critical => LevelFilter::ERROR,
    }
}
