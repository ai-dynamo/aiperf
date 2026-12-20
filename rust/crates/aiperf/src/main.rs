// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! `aiperf` process entry point.
//!
//! `aiperf` owns its public command surface and isolates hidden protocol-v2,
//! worker-role, aggregation, and capability modes before public argv parsing.

use aiperf::{dispatch, execute_mode};

#[cfg(not(windows))]
mod alloc;

/// This executable's distributed-join identity, stamped by `build_identity.rs`.
#[cfg(feature = "distributed")]
mod build_identity {
    include!(concat!(env!("OUT_DIR"), "/aiperf_build_identity.rs"));

    /// Install the stamp into the engine before any role can join or admit.
    ///
    /// Runs once at the top of `main`, before any dispatch. Every role (engine
    /// child, controller, worker group, Kubernetes roles) starts as an `aiperf`
    /// process and installs its own executable's stamp here; on other hosts that
    /// may be a different copy, which join admission detects by comparing stamps.
    pub(crate) fn install() {
        let identity = aiperf_engine::distributed::join::BuildIdentity {
            source_tree: BUILD_SOURCE_TREE,
            lockfile: BUILD_LOCKFILE,
            features: BUILD_FEATURES,
        };
        // An unavailable stamp still installs; join admission refuses it.
        if aiperf_engine::distributed::join::BuildIdentity::install(
            identity,
            BUILD_SOURCE_PROVENANCE,
        )
        .is_err()
        {
            let _ = aiperf_core::terminal::output::emit_err(
                "aiperf: conflicting distributed build identity already installed\n",
            );
            std::process::exit(1);
        }
    }
}

// On non-Windows targets, mimalloc is linked statically into this binary. Set
// MIMALLOC_ARENA_EAGER_COMMIT=0 in the environment to suppress eager arena
// commit; no per-binary preinit hook is needed, because there are no cdylibs
// that would have to agree on one allocator across an ownership transfer.
//
// The `alloc-probe` build feature swaps in the same allocator plus opt-in
// allocation counting, which is how a measured build can report allocation
// counts and bytes for a load. Counting stays off until a probe interval
// starts, so this is a measurement-only build, never a default one.
#[global_allocator]
#[cfg(all(not(windows), not(feature = "alloc-probe")))]
static GLOBAL: alloc::MiMalloc = alloc::MiMalloc;

#[global_allocator]
#[cfg(all(not(windows), feature = "alloc-probe"))]
static GLOBAL: alloc::CountingAllocator = alloc::CountingAllocator;

fn main() {
    // Measurement-only: an `alloc-probe` build with `AIPERF_ALLOC_RECEIPT_DIR`
    // set opens one whole-process allocation interval and writes its totals at
    // exit. No-op otherwise. Installed before the process anchor below, so the
    // receipt covers the whole process including the anchor's one `OnceLock`
    // allocation; that is deliberate, and the interval is refused outright when
    // `AIPERF_DATASET_ALLOCATIONS` also asks for an interval (they may not
    // nest).
    #[cfg(all(not(windows), feature = "alloc-probe"))]
    alloc::install_receipt();
    // The process-wide monotonic origin, taken before any dispatch so later
    // timing records can be placed on one wall-clock line from process start.
    // Idempotent: the engine child, which is this same binary, re-enters here.
    let _process_anchor = aiperf_core::clock::process_anchor();
    // The dependency graph compiles both rustls providers (`aws-lc-rs` via the
    // workspace pin, `ring` via rcgen/rustls defaults) into this binary, so
    // rustls cannot auto-determine the process-level provider. Without this
    // install, every `rustls::ClientConfig::builder()` consumer panics: the
    // kube client (`kube::Client::try_from`, the witness) plus the
    // process-default users OTLP export over TLS
    // (`aiperf_results::export::otel`) and one-shot HTTPS
    // (`aiperf_core::transport_sdk::one_shot_http`). `chat` over HTTPS
    // is not in this list: it reaches `builder_with_provider` through
    // `aiperf_core::transport_sdk::tls::client_config`, which passes the provider
    // explicitly. The install selects the
    // same provider their peers already pass explicitly; it can only
    // remove the panic, never change cipher/provider selection. Installed
    // before any runtime or library code runs; a prior install (tests) is
    // not an error.
    let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();

    // Install the AWS SDK SigV4 credential-chain loader before any dispatch:
    // every role that can sign (engine self-spawn, distributed
    // controller/worker-group, kube workload roles) re-enters this same
    // binary, and signing without the loader fails closed. Idempotent and
    // side-effect-free beyond registering a function pointer.
    aiperf_core::transport_http_wire::sigv4_aws::install();
    // Pin the runtime's transport and workload registrations into this
    // composition root.
    aiperf_engine::runtime::link();
    #[cfg(feature = "distributed")]
    build_identity::install();

    let fd_table_reservation_error = match aiperf::raise_fd_limit() {
        Ok(reservation_error) => reservation_error,
        Err(error) => {
            // Top-level reports are best-effort: a closed stderr pipe must not
            // turn the classified exit code into a 101 panic.
            let _ = aiperf_core::terminal::output::emit_err(&format!(
                "aiperf: unable to raise open-file limit: {error}\n"
            ));
            std::process::exit(1);
        }
    };

    let argv: Vec<String> = std::env::args().skip(1).collect();
    // A version flag is answered wherever it appears in argv, before the
    // private role, execution-mode, and `profile` fast paths below, exactly
    // as the oracle's cyclopts root app intercepts it (cyclopts/core.py:
    // 1679-1686); a help flag ahead of the first `--` suppresses that answer,
    // as it does there (1663-1678, 2801-2815). `dispatch::run` repeats both
    // steps for its own callers.
    let argv = dispatch::route_argv(&argv);
    if dispatch::is_version_requested(&argv) {
        std::process::exit(dispatch::print_version().unwrap_or_else(|error| {
            let _ = aiperf_core::terminal::output::emit_err(&format!("{error}\n"));
            1
        }));
    }
    // SAFETY: this fresh native process has not initialized logging, runtimes or
    // background threads. An engine descriptor is exclusively inherited from
    // its native PID1 parent; adoption validates its seals and restores CLOEXEC.
    #[cfg(feature = "kube")]
    let eval_input = match unsafe { aiperf::kube::roles::adopt_eval_input(&argv) } {
        Ok(input) => input,
        Err(error) => {
            let _ = aiperf_core::terminal::output::emit_err(&format!("{error}\n"));
            std::process::exit(1);
        }
    };
    // A build without `kube` refuses its private role flags by name before
    // any logging, runtime or public parsing.
    #[cfg(not(feature = "kube"))]
    if let Some(error) = dispatch::refuse_unavailable_kube_role(&argv) {
        let _ = aiperf_core::terminal::output::emit_err(&format!("aiperf: {error}\n"));
        std::process::exit(1);
    }
    // Private operator response roles keep stderr bounded protocol-only, even
    // when the operator environment asks for DEBUG/TRACE dependency logging.
    #[cfg(feature = "kube")]
    let should_initialize_logging = aiperf::kube::roles::should_initialize_logging(&argv);
    #[cfg(not(feature = "kube"))]
    let should_initialize_logging = true;
    if should_initialize_logging {
        aiperf::logging::init(&argv);
        if let Some(error) = fd_table_reservation_error {
            tracing::debug!(%error, "unable to reserve Linux descriptor-table capacity");
        }
    }
    // Windows floors every timer wait at the OS timer-interrupt period
    // (15.625 ms by default), which would clump the sub-15 ms credit intervals
    // the scheduler issues above 60 QPS. Ask for 1 ms before any timed work
    // starts; every native role re-enters this binary, so one call covers the
    // same entrypoints the oracle calls it from
    // (`bootstrap.py`). A rejection is logged and the
    // run proceeds.
    aiperf_core::clock::timer_resolution::request_high_resolution_timer();

    #[cfg(feature = "kube")]
    if let Some(result) = aiperf::kube::roles::dispatch(&argv, eval_input) {
        let code = result.unwrap_or_else(|error| {
            let _ = aiperf_core::terminal::output::emit_err(&format!(
                "{}\n",
                aiperf::error_report::format_error(&error)
            ));
            1
        });
        std::process::exit(code);
    }
    // Execution modes always use a bare internal flag and must be intercepted
    // before public command parsing so their stdio protocol remains private.
    let is_execute_mode = execute_mode::is_execution_mode(&argv);
    // Block before diagnostics starts its SIGUSR1 waiter: every direct-mode
    // thread must inherit the shutdown mask so the direct run owner is the
    // only SIGINT/SIGTERM consumer. Non-execute commands unblock immediately
    // after diagnostics because they do not install that owner.
    aiperf::signals::block_shutdown_signals();
    aiperf::diagnostics::register_sigusr1_faulthandler();
    if !is_execute_mode {
        aiperf::signals::unblock_shutdown_signals();
    } else {
        execute_mode::dispatch(&argv);
    }

    if argv.first().is_some_and(|arg| arg == "profile") {
        let code = aiperf::profile::run(&argv[1..]).unwrap_or_else(|error| {
            // An early error exit precedes the logging handoff: drain deferred
            // bootstrap diagnostics (e.g. the dashboard-start fallback) before
            // the fatal line so they are not lost with the run.
            aiperf::logging::bootstrap::flush_deferred();
            let _ = aiperf_core::terminal::output::emit_err(&format!(
                "{}\n",
                aiperf::error_report::format_error(&error)
            ));
            // Usage-marked refusals (argv syntax/conversion) exit 2 per
            // the exit-code policy; semantic and content failures exit 1.
            dispatch::error_exit_code(&error)
        });
        std::process::exit(code);
    }

    let code = dispatch::run(&argv).unwrap_or_else(|error| {
        // Keep local line framing separate from remote-originated diagnostics.
        let _ = aiperf_core::terminal::output::emit_err(
            &aiperf::error_report::format_dispatch_error(&error),
        );
        dispatch::error_exit_code(&error)
    });
    std::process::exit(code);
}
