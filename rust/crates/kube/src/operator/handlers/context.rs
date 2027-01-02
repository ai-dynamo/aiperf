// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The shared state every domain handler receives.
//!
//! kopf injects per-invocation arguments and lets handlers reach the rest of
//! the process through module-level singletons (`client_cache`, `runs_index`,
//! `OperatorEnvironment`). The Rust port makes that state explicit: a handler
//! takes the engine's per-invocation [`HandlerArgs`] plus a shared
//! [`HandlerContext`].
//!
//! [`HandlerArgs`]: crate::operator::engine::handler::HandlerArgs
//!
//! # Ownership
//!
//! This type is the shared contract between every handler module. It is
//! deliberately small: it carries only the ambient services (apiserver client,
//! clock, configuration, results root, runs index) and nothing that a handler
//! could derive from its own arguments. A handler that needs another ambient
//! service reports it rather than editing this file — several handler modules
//! share it, so an edit here is a cross-module break.

use std::{
    path::{Path, PathBuf},
    rc::Rc,
    sync::Arc,
};

use crate::operator::config::OperatorConfig;
use crate::operator::engine::clock::EngineClock;
use crate::operator::engine::native_binary::{NativeBinaryNotFoundError, resolve_native_binary};
use crate::operator::objects::environment::ManifestEnvironment;
use crate::runs_index::RunsIndex;

use crate::operator::engine::cancellation::CancellationRegistry;

/// The ambient services a domain handler runs against.
///
/// Cheap to clone: every field is a handle, not a value.
#[derive(Clone)]
pub struct HandlerContext {
    client: kube::Client,
    clock: EngineClock,
    config: Arc<OperatorConfig>,
    manifest: Arc<ManifestEnvironment>,
    results_dir: PathBuf,
    index: Arc<RunsIndex>,
    cancellation: Rc<CancellationRegistry>,
    native_binary: Option<PathBuf>,
}

impl HandlerContext {
    /// Build a context over the operator's ambient services.
    ///
    /// `manifest` is resolved once, at startup, rather than re-read from the
    /// environment on each reconcile: re-resolving mid-run would let a
    /// manifest-affecting setting change under a job that is already being
    /// created, and it is a per-object cost on a hot path.
    ///
    /// `native_binary` is the native `aiperf` execution binary, or `None` to
    /// resolve it on each use. The operator passes `None`, because Python
    /// resolves the binary inside each handler body, never from a
    /// `@kopf.on.startup` handler — so a missing binary must not stop the
    /// operator before it reconciles anything. A caller that has already
    /// resolved one, such as the test rigs
    /// that drive the role boundary with a fixture script, passes it here.
    ///
    /// The argument list is one parameter per ambient service, kept flat rather
    /// than bundled into a params struct because each is a distinct service a
    /// handler reaches for by name, and a struct would add a level of naming
    /// without adding a constraint.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn new(
        client: kube::Client,
        clock: EngineClock,
        config: Arc<OperatorConfig>,
        manifest: Arc<ManifestEnvironment>,
        results_dir: PathBuf,
        index: Arc<RunsIndex>,
        cancellation: Rc<CancellationRegistry>,
        native_binary: Option<PathBuf>,
    ) -> Self {
        Self {
            client,
            clock,
            config,
            manifest,
            results_dir,
            index,
            cancellation,
            native_binary,
        }
    }

    /// The apiserver client.
    #[must_use]
    pub fn client(&self) -> &kube::Client {
        &self.client
    }

    /// The injected clock. Every timestamp and every delay goes through it.
    #[must_use]
    pub fn clock(&self) -> &EngineClock {
        &self.clock
    }

    /// The operator's resolved environment configuration.
    #[must_use]
    pub fn config(&self) -> &OperatorConfig {
        &self.config
    }

    /// The manifest-affecting `AIPERF_K8S_*` settings, resolved once at startup.
    ///
    /// `operator::objects` takes this by value when rendering a JobSet,
    /// a sweep controller JobSet, or a results sidecar.
    #[must_use]
    pub fn manifest(&self) -> &ManifestEnvironment {
        &self.manifest
    }

    /// The results volume root (`AIPERF_RESULTS_DIR`, default `/data`).
    ///
    /// This is the `base` argument of every `aiperf_results::results_layout` free
    /// function; the layout crate owns the path grammar, not this one.
    #[must_use]
    pub fn results_dir(&self) -> &Path {
        &self.results_dir
    }

    /// The runs index. The operator is its sole writer.
    #[must_use]
    pub fn index(&self) -> &RunsIndex {
        &self.index
    }

    /// A shareable handle to the runs index.
    ///
    /// The index is synchronous SQLite whose writer waits up to five seconds on
    /// a busy lock, so a handler must not call it on the engine's single
    /// thread: take this handle and run the write — together with the disk work
    /// it belongs to, which shares the same transaction boundary — inside
    /// `tokio::task::spawn_blocking`. The Python operator does the same thing
    /// by awaiting a thread offload.
    #[must_use]
    pub fn index_handle(&self) -> Arc<RunsIndex> {
        Arc::clone(&self.index)
    }

    /// The process-wide cancellation registry.
    #[must_use]
    pub fn cancellation(&self) -> &CancellationRegistry {
        &self.cancellation
    }

    /// A shareable handle to the cancellation registry.
    ///
    /// `Rc`, not `Arc`: the registry is single-threaded `RefCell` state, and an
    /// `Arc` would promise cross-thread sharing this type cannot provide. The
    /// engine runs handlers on one `tokio::task::LocalSet`, matching kopf's
    /// single asyncio loop, so `Rc` is the honest handle.
    #[must_use]
    pub fn cancellation_handle(&self) -> Rc<CancellationRegistry> {
        Rc::clone(&self.cancellation)
    }

    /// The native `aiperf` execution binary for this call.
    ///
    /// The operator re-enters its own executable to run the private in-cluster
    /// roles (`--kube-materialize-job`, `--kube-validate-job`, and the sweep
    /// and eval equivalents). With no explicit binary this resolves through
    /// [`resolve_native_binary`] on every call, exactly as the Python oracle
    /// does inside each handler body: a binary that appears after startup is
    /// picked up. Each handler classifies a missing binary at its Python catch
    /// boundary: job creation terminalizes it permanently, while sweep creation
    /// lets it reach kopf's default retry backoff. Resolving at startup would
    /// refuse to bring the operator up at all, including for reconcile work that
    /// never touches this binary.
    ///
    /// # Errors
    ///
    /// [`NativeBinaryNotFoundError`] when no tier resolves an executable.
    pub fn native_binary(&self) -> Result<PathBuf, NativeBinaryNotFoundError> {
        match &self.native_binary {
            Some(binary) => Ok(binary.clone()),
            None => resolve_native_binary(None),
        }
    }
}
