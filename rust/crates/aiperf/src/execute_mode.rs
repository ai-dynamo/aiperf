// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Internal execution modes for one benchmark run over stdio.
//!
//! The native parent and protocol test harnesses start a fresh executable image
//! for each run, probe, or worker group. That child enters [`dispatch`],
//! preserving process, signal, and panic isolation.
//!
//! The child reads the entire request from stdin, runs it through
//! `Application::handle_v2`, and writes exactly one JSONL envelope to stdout
//! (stdout is the protocol channel; all diagnostics go to stderr). It accepts
//! protocol v2 only; a panic anywhere in
//! prepare/execute is caught and converted to a typed v2 failure envelope so the
//! parent sees a clean failure instead of a crashed subprocess.
//!
//! The direct stdin payload is the closed [`RunRequestV2`]. The requested
//! operation is selected by the private argv mode, never by a wire field.
//!
//! Modes (selected by the first argument, set by the caller):
//! `--execute-v2` (direct single-process run), `--validate-v2` (direct static validation),
//! `--worker-group` (one worker group of a multi-worker-group run; reads no stdin
//! request), and `--capabilities` (prints the linked distribution's catalog as JSON and
//! exits; reads no stdin).

use aiperf_core::protocol::execute::MAX_EXECUTE_REQUEST_BYTES;
use std::collections::BTreeMap;
use std::io::{self, BufReader, Read, Write};
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::signals::DirectCancellation;
use aiperf_core::clock::Clock;
use aiperf_core::clock::real_clock::RealClock;
use aiperf_core::clock::real_clock::RealClockAnchor;
use aiperf_core::endpoints::profile_validation::normalize_streaming;
#[cfg(feature = "distributed")]
use aiperf_core::endpoints::profile_validation::validate_endpoint_profiles_v2;
use aiperf_core::model::exchange::redact::redact_diagnostic;
#[cfg(feature = "distributed")]
use aiperf_core::protocol::runner_v2::RunDiagnosticArtifactV2;
use aiperf_core::protocol::runner_v2::event::{RunEventKindV2, RunEventV2, RunStartedV2};
use aiperf_core::protocol::runner_v2::{
    DiagnosticV2, FailureStageV2, PROTOCOL_V2, RunOutcomeV2, RunRequestV2, RunTerminalV2,
    RunValidationV2, ValidationCompletenessV2, decode_run_request_v2,
};
use aiperf_engine::capture::execute::live_publisher::LivePublisherInputs;
#[cfg(feature = "distributed")]
use aiperf_engine::distributed::kind::DistributedRunKind;
use aiperf_engine::endpoint_control::{
    EndpointControlClientPolicy, EndpointControlHttpProviderFactory,
    NativeEndpointControlHttpProviderFactory,
};
use aiperf_engine::kernel::control_reader::{ControlAuthority, LiveGpuTelemetry};
use aiperf_engine::kernel::event_writer::Sequencer;
use aiperf_engine::kernel::{control_reader, event_writer};
use aiperf_engine::runtime::application::{Application, EnvelopeV2, OperationV2};
use aiperf_engine::runtime::coordinator::ResponseV2;
use aiperf_results::report::io::distribution_identity::DistributionIdentity;
use aiperf_workloads::static_validation::RunRole;

/// Process exit status for a caught internal panic, distinct from argv usage.
pub(crate) const INTERNAL_PANIC_EXIT_CODE: i32 = 70;
use anyhow::Context;
use {
    aiperf_engine::capture::control_hooks::preflight_control_hook_sigv4,
    aiperf_engine::capture::control_hooks::prepare_endpoint_control_hooks_from_profile_value,
    aiperf_engine::capture::control_hooks::run_reset_kv_cache,
};

/// The direct protocol-v2 flag: reads one closed [`RunRequestV2`] and executes it.
pub const EXECUTE_V2_FLAG: &str = "--execute-v2";
/// The direct protocol-v2 flag: reads one closed [`RunRequestV2`] and validates it.
pub const VALIDATE_V2_FLAG: &str = "--validate-v2";
/// `aiperf-engine --worker-group` runs this process as one worker group of a multi-worker-group run (velo).
pub const WORKER_GROUP_FLAG: &str = "--worker-group";
/// `aiperf-engine --capabilities` prints this linked distribution's catalog
/// (`capabilities_catalog`) as one JSON document to stdout and exits 0. This
/// is the sole argv-reachable way to read the catalog: Python's config-load
/// path (`resolve_config`) uses it to validate authored endpoint ids against
/// what this exact compiled binary supports, rather than duplicating that
/// inventory as a hand-maintained Python enum.
pub const CAPABILITIES_FLAG: &str = "--capabilities";

/// The direct eval flag: reads one closed
/// [`EvalRunRequestV2`](aiperf_eval::model::wire::eval_run::request::EvalRunRequestV2)
/// and runs the eval engine for it.
///
/// Deliberately **not** [`EXECUTE_V2_FLAG`], whose request is exactly
/// `RunRequestV2 { protocol_version: 2, run: BenchmarkRun }`, and deliberately
/// not `--kube-eval-engine`, whose PID1 parent check, inherited pause
/// descriptor and bootstrap digest are Kubernetes topology requirements with no
/// local analogue. The eval request is a sibling in the protocol-v2 family with
/// its own strict envelope, its own session frames and its own terminal.
pub const EXECUTE_EVAL_V2_FLAG: &str = "--execute-eval-v2";

/// Out-of-band argv token that selects portable prepared-input archive
/// restoration for one `--execute-v2` direct run. Followed by exactly one
/// path argument. Never appears in the serialized `RunRequestV2`: this
/// mirrors the existing `PreparedSourceOverrides` precedent of keeping
/// worker-local, non-serializable state off the wire request.
pub const DATASET_CACHE_ARCHIVE_FLAG: &str = "--dataset-cache-archive";

/// Out-of-band argv token carrying the native parent's PID-reuse-safe identity
/// as `<pid>:<start_ticks>` to one `--execute-v2` direct run. Followed by
/// exactly one value argument.
///
/// Never appears in the serialized `RunRequestV2`: the anchor names a live
/// process instance, so a serialized copy would outlive what it names and could
/// resolve against an unrelated process after PID reuse. Mirrors the
/// `DATASET_CACHE_ARCHIVE_FLAG` precedent for non-serializable state.
///
/// The value is untrusted at this boundary. It is parsed strictly and the
/// claimed root must then pass
/// [`aiperf_core::host_probe::process_memory::ProcessMemoryScope::owned_tree_rooted_at`],
/// which proves it is this process or a genuine ancestor of it. A malformed or
/// refused anchor is rejected *as an anchor*: the run continues and the census
/// falls back to the current process, never claiming an owned tree.
pub const OWNED_TREE_ANCHOR_FLAG: &str = "--owned-tree-anchor";

/// Out-of-band argv token carrying the resolved tokenizer name to one
/// `--execute-v2` direct run. Followed by exactly one value argument.
///
/// The child starts the named built-in encoding's one-time table build before
/// it reads the run request, so the build overlaps request decode and
/// preparation instead of blocking them. The name is not on the wire request
/// because the prewarm must start *before* the request is decoded, not because
/// the request lacks a name: `cfg.tokenizer.name` is authoritative when it is
/// authored, but it is absent for a derived-tokenizer run, where the parent
/// resolves the name through the same derivation the load path uses
/// (`aiperf_workloads::input::execution_input::resolved_tokenizer_name`). It mirrors
/// the [`OWNED_TREE_ANCHOR_FLAG`] precedent — a value the parent resolves and
/// the child would otherwise have to guess. It is deliberately *not* a public
/// option: [`DATASET_CACHE_ARCHIVE_FLAG`] is one, so it is the wrong precedent
/// for a private channel.
///
/// The value is untrusted at this boundary, but it can only ever select one of
/// the fixed built-in encodings: the prewarm parses it strictly and declines
/// anything else (a Hugging Face model id, a path, an unknown spelling), so a
/// forged value warms at most one built-in table and changes no result.
pub const TOKENIZER_PREWARM_FLAG: &str = "--tokenizer-prewarm-name";

/// Return whether the arguments select an internal execution mode.
///
/// A mode flag stands alone; nothing else is an internal mode, so a public
/// command that happens to share a prefix still reaches the normal CLI parser.
/// Only a direct `--execute-v2` run additionally takes out-of-band option
/// pairs, each of which is a known flag followed by exactly one value and
/// appears at most once: `--dataset-cache-archive <path>`,
/// `--owned-tree-anchor <pid>:<start_ticks>`, and
/// `--tokenizer-prewarm-name <name>`, in any order. An unknown flag, a
/// duplicated flag, or an odd trailing token is not a mode.
///
/// `--execute-eval-v2` is a bare mode like `--validate-v2`: its request carries
/// every execution input, its private values travel through the inherited
/// private handoff rather than argv, and its run location is a private binding
/// reference rather than an argv path. Offering it an out-of-band pair is
/// therefore not a mode.
pub fn is_execution_mode(args: &[String]) -> bool {
    let Some((flag, rest)) = args.split_first() else {
        return false;
    };
    if !matches!(
        flag.as_str(),
        EXECUTE_V2_FLAG
            | VALIDATE_V2_FLAG
            | WORKER_GROUP_FLAG
            | CAPABILITIES_FLAG
            | EXECUTE_EVAL_V2_FLAG
    ) {
        return false;
    }
    if flag == EXECUTE_EVAL_V2_FLAG {
        return rest.is_empty();
    }
    let mut seen_archive = false;
    let mut seen_anchor = false;
    let mut seen_tokenizer = false;
    for pair in rest.chunks(2) {
        let [option, _value] = pair else {
            return false;
        };
        match option.as_str() {
            DATASET_CACHE_ARCHIVE_FLAG if flag == EXECUTE_V2_FLAG && !seen_archive => {
                seen_archive = true;
            }
            OWNED_TREE_ANCHOR_FLAG if flag == EXECUTE_V2_FLAG && !seen_anchor => {
                seen_anchor = true;
            }
            TOKENIZER_PREWARM_FLAG if flag == EXECUTE_V2_FLAG && !seen_tokenizer => {
                seen_tokenizer = true;
            }
            _ => return false,
        }
    }
    true
}

/// Render one owned-tree anchor as the value of [`OWNED_TREE_ANCHOR_FLAG`].
///
/// The single renderer for every launcher that hands its own identity to an
/// `--execute-v2` child, so the producing side and
/// `parse_owned_tree_anchor` cannot drift. `None` for a scope that cannot
/// anchor a tree: only `OwnedTree` names a process instance, and `Session` is
/// the proof-harness vocabulary, never a launcher anchor.
#[must_use]
pub fn owned_tree_anchor_token(
    scope: aiperf_core::host_probe::process_memory::ProcessMemoryScope,
) -> Option<String> {
    match scope {
        aiperf_core::host_probe::process_memory::ProcessMemoryScope::OwnedTree {
            root_pid,
            root_start_ticks,
        } => Some(format!("{root_pid}:{root_start_ticks}")),
        _ => None,
    }
}

/// Capture this process's own owned-tree anchor, or `None` with a bounded
/// reason.
///
/// Every launcher that spawns an `--execute-v2` child calls this so the child
/// can publish a tree rooted at its actual parent. A failure is not an error:
/// the child then publishes an explicit current-process fallback rather than a
/// wrong tree, because residency is optional evidence.
#[must_use]
pub fn capture_owned_tree_anchor()
-> Option<aiperf_core::host_probe::process_memory::ProcessMemoryScope> {
    match aiperf_core::host_probe::process_memory::ProcessMemoryScope::for_current_tree() {
        Ok(scope) => Some(scope),
        Err(error) => {
            // Bounded: the constructor's reasons are fixed strings.
            tracing::debug!(
                reason = %error,
                "no owned-tree anchor for this run; the census will report a current-process fallback"
            );
            None
        }
    }
}

/// Whether `value` is a non-empty run of ASCII decimal digits.
///
/// Rust's unsigned `FromStr` accepts a leading `+`, so a bare `parse` is not the
/// token grammar: the digit check has to be explicit or a `+`-prefixed token
/// would be admitted.
fn is_ascii_decimal(value: &str) -> bool {
    !value.is_empty() && value.bytes().all(|byte| byte.is_ascii_digit())
}

/// Parse the resolved tokenizer name the parent passed for the prewarm.
///
/// Returns `None` when the option is absent or carries an empty value. The
/// caller then prewarms nothing: an absent name means the parent had no name to
/// pass, and guessing `builtin` would build a table the run may never use. The
/// value is not validated here: it is untrusted, and the only consumer
/// (`prewarm_builtin_tokenizer`) parses it strictly and declines every name
/// that is not an exact built-in encoding.
fn tokenizer_prewarm_name(args: &[String]) -> Option<&str> {
    args.get(1..)
        .unwrap_or_default()
        .chunks(2)
        .find_map(|pair| match pair {
            [option, value] if option == TOKENIZER_PREWARM_FLAG && !value.is_empty() => {
                Some(value.as_str())
            }
            _ => None,
        })
}

/// The prewarm name `dispatch` acts on, factored out so the decision is
/// testable.
///
/// `dispatch` returns `!` and cannot be called from a test, so the choice
/// between "prewarm this name" and "prewarm nothing" lives here. It must stay a
/// pure pass-through of [`tokenizer_prewarm_name`]: restoring a
/// `unwrap_or("builtin")` fallback here would reintroduce the unconditional
/// guess this channel exists to remove, and
/// `prewarm_name_for_dispatch_has_no_builtin_fallback` is what fails when it
/// does.
fn prewarm_name_for_dispatch(args: &[String]) -> Option<&str> {
    tokenizer_prewarm_name(args)
}

/// The `--tokenizer-prewarm-name <name>` pair for one `--execute-v2` child.
///
/// The name is the run's resolved tokenizer: an authored `cfg.tokenizer.name`,
/// else the same primary-model derivation the load path applies
/// ([`aiperf_workloads::input::execution_input::resolved_tokenizer_name`]). A
/// derived run is therefore prewarmed with the encoding it will actually build,
/// not with a guess. Returns `None` when the run has no resolvable name, in
/// which case the child prewarms nothing.
///
/// Both launchers — the `profile` parent and the distributed controller — emit
/// the pair through this function, so the channel has one spelling.
pub fn tokenizer_prewarm_option(
    run: &aiperf_core::config::model::BenchmarkRun,
) -> Option<[String; 2]> {
    let name = aiperf_workloads::input::execution_input::resolved_tokenizer_name(run).ok()?;
    if name.is_empty() {
        return None;
    }
    Some([TOKENIZER_PREWARM_FLAG.to_owned(), name])
}

/// Parse and validate the private owned-tree anchor token from one direct
/// mode's argv.
///
/// The token is untrusted input: it is parsed strictly and the claimed root
/// must then pass the ancestry constructor. Every rejection path returns `None`
/// with a bounded diagnostic rather than failing the run — residency is
/// optional evidence, and an unavailable anchor must degrade to an explicit
/// current-process fallback, never to a wrong tree and never to a failed
/// benchmark.
fn parse_owned_tree_anchor(
    args: &[String],
) -> Option<aiperf_core::host_probe::process_memory::ProcessMemoryScope> {
    let value = args
        .get(1..)
        .unwrap_or_default()
        .chunks(2)
        .find_map(|pair| match pair {
            [option, value] if option == OWNED_TREE_ANCHOR_FLAG => Some(value.as_str()),
            _ => None,
        })?;
    // Exactly one `:` and two non-empty decimal runs: no sign, no whitespace, no
    // extra separator, no radix prefix.
    let Some((pid, start_ticks)) = value.split_once(':') else {
        tracing::warn!(
            "owned-tree anchor is not `<pid>:<start_ticks>`; residency falls back to the current process"
        );
        return None;
    };
    if !is_ascii_decimal(pid) || !is_ascii_decimal(start_ticks) {
        tracing::warn!(
            "owned-tree anchor is not two decimal runs; residency falls back to the current process"
        );
        return None;
    }
    let Some((pid, start_ticks)) = pid.parse::<u32>().ok().zip(start_ticks.parse::<u64>().ok())
    else {
        // Both runs are digits, so this is a range overflow only.
        tracing::warn!(
            "owned-tree anchor component is out of range; residency falls back to the current process"
        );
        return None;
    };
    match aiperf_core::host_probe::process_memory::ProcessMemoryScope::owned_tree_rooted_at(
        pid,
        start_ticks,
    ) {
        Ok(scope) => Some(scope),
        Err(error) => {
            // The constructor's reasons are fixed strings naming the pid only,
            // so this stays bounded and redaction-safe.
            tracing::warn!(
                reason = %error,
                "owned-tree anchor refused; residency falls back to the current process"
            );
            None
        }
    }
}

/// Compose the stock application and return its capabilities catalog.
///
/// The catalog reports the linked distribution's plugins.yaml-shaped inventory.
pub fn capabilities_catalog() -> anyhow::Result<aiperf_core::protocol::protocol_dto::Catalog> {
    let application = compose_stock_application();
    Ok(application.catalog())
}

/// Enter the requested execution mode and drive one run to its terminal envelope.
/// Always terminates the process (`-> !`); callers do not return from here.
pub fn dispatch(args: &[String]) -> ! {
    crate::diagnostics::register_sigusr1_faulthandler();
    let flag = args.first().map(String::as_str).unwrap_or("");
    // Start the run's resolved built-in encoding's one-time table build here,
    // before the run request is read, so it overlaps request decode and
    // preparation instead of blocking them. `cfg.tokenizer.name` is not known
    // until the request is decoded, so the parent passes the resolved name out
    // of band ([`TOKENIZER_PREWARM_FLAG`]); warming the resolved encoding is
    // what keeps a `builtin` run's build off the load path without making a run
    // that uses a different encoding pay for an unused o200k table.
    //
    // With no name there is no prewarm. That covers a direct or test invocation
    // of this mode, and any run the parent could not name. It is the safe
    // choice: a `builtin` run then starts its build after decode rather than
    // before, which costs one table build on the load path and nothing else —
    // strictly better than warming a table the run may never use. A name that
    // is not an exact built-in encoding (a Hugging Face model id, a path) also
    // warms nothing: `prewarm_builtin_tokenizer` declines rather than guessing.
    if flag == EXECUTE_V2_FLAG {
        let prewarm_name = prewarm_name_for_dispatch(args);
        let _ = aiperf_engine::kernel::preparation::prewarm_builtin_tokenizer(prewarm_name);
    }
    // All out-of-band options are located by flag, not by position, so any
    // order is accepted and none can shadow another. These scans assume
    // `is_execution_mode` already accepted `args`: it is the gate that rejects
    // an unknown flag, a duplicate, an odd trailing token, and a pair offered
    // to a mode that takes none, so a pair reaching here is a known flag with
    // exactly one value.
    let dataset_cache_archive: Option<&std::path::Path> = args
        .get(1..)
        .unwrap_or_default()
        .chunks(2)
        .find_map(|pair| match pair {
            [option, value] if option == DATASET_CACHE_ARCHIVE_FLAG => {
                Some(std::path::Path::new(value))
            }
            _ => None,
        });
    // Parsed and ancestry-validated here, in the child: a malformed or refused
    // anchor is dropped rather than failing the run.
    let owned_tree_anchor = parse_owned_tree_anchor(args);

    if flag == CAPABILITIES_FLAG {
        match capabilities_catalog() {
            Ok(catalog) => write_json_line(&catalog, 0),
            Err(error) => {
                tracing::error!(error = %error, "failed to build capabilities catalog");
                std::process::exit(1);
            }
        }
    }

    // The eval execution mode is deliberately separate from the benchmark
    // direct modes: it never rides `operation_for_direct_mode`/`OperationV2`,
    // which is the profile operation vocabulary, and its request is the eval
    // family's own strict envelope.
    #[cfg(feature = "eval")]
    if flag == EXECUTE_EVAL_V2_FLAG {
        run_eval_child();
    }
    // Only an `eval` build spawns this child; a lean build refuses it by name.
    #[cfg(not(feature = "eval"))]
    if flag == EXECUTE_EVAL_V2_FLAG {
        let error = crate::dispatch::unavailable_in_this_build("eval", "eval");
        let _ = aiperf_core::terminal::output::emit_err(&format!("aiperf: {error}\n"));
        std::process::exit(2);
    }

    if let Some(operation) = operation_for_direct_mode(flag) {
        // One sequencer for this process's single direct run: every
        // write_v2_* terminal/validation envelope this branch can emit shares
        // it, so `RunTerminalV2::sequence` stays monotonic across whatever
        // this process writes. `Arc`-wrapped so the Execute operation's
        // control-reader thread can share it with the main thread
        // (`&sequencer` deref-coerces from `&Arc<Sequencer>`).
        let sequencer = Arc::new(Sequencer::new());
        // Arm direct-mode cancellation before waiting for stdin. The request
        // producer owns the write end while it frames the initial request, so a
        // default signal exit here would violate the one-terminal-envelope
        // protocol before the run can be decoded.
        let cancellation = match crate::signals::install_direct_cancellation() {
            Ok(cancellation) => cancellation,
            Err(error) => write_v2_protocol_failure(
                &sequencer,
                Some(operation),
                String::new(),
                None,
                "cancellation_setup_failed",
                format!("failed to install direct cancellation owner: {error}"),
            ),
        };
        let frame = match read_direct_request(&cancellation) {
            Ok(frame) => frame,
            Err(DirectRequestReadError::Cancelled) => {
                write_v2_cancellation(&sequencer, operation, None, cancellation.exit_code());
            }
            Err(DirectRequestReadError::Read(error)) => {
                let _terminalization =
                    direct_terminalization_guard(&sequencer, &cancellation, operation, None);
                write_v2_protocol_failure(
                    &sequencer,
                    Some(operation),
                    String::new(),
                    None,
                    "invalid_request",
                    format!("invalid protocol-v2 request: {error}"),
                );
            }
        };
        let mut request = match decode_run_request_v2(&frame.request) {
            Ok(request) => request,
            Err(error) => {
                let _terminalization =
                    direct_terminalization_guard(&sequencer, &cancellation, operation, None);
                write_v2_protocol_failure(
                    &sequencer,
                    Some(operation),
                    String::new(),
                    None,
                    "invalid_request",
                    format!("invalid protocol-v2 request: {error}"),
                );
            }
        };
        // Direct producers need not have a profile/controller parent to resolve
        // logging. An inherited explicit directive still outranks the typed run.
        crate::logging::apply_run_level(request.run.cfg.logging.level);
        let benchmark_id = Some(request.run.benchmark_id.clone());
        if cancellation.is_cancelled() {
            write_v2_cancellation(
                &sequencer,
                operation,
                benchmark_id,
                cancellation.exit_code(),
            );
        }
        // Static validation is deliberately before controller promotion.  A
        // malformed/unsupported distributed request must not create scratch,
        // bind a listener, acquire a source, or launch a worker group.
        let application = compose_stock_application().with_cancellation(cancellation.source());
        resolve_distribution_id_or_exit(&application);
        // Direct protocol callers bypass the profile/config/role command
        // preambles. Apply the same fail-closed process-environment admission
        // before credentials, ledger adoption, static selection, preparation,
        // artifacts, or endpoint contact.
        if let Err(error) =
            aiperf_core::transport_http_wire::config::defaults::validate_http_environment()
        {
            let _terminalization = direct_terminalization_guard(
                &sequencer,
                &cancellation,
                operation,
                benchmark_id.clone(),
            );
            write_v2_static_validation_failure(
                &sequencer,
                operation,
                application.distribution_id().to_owned(),
                benchmark_id,
                format!("invalid HTTP environment: {error}"),
            );
        }
        #[cfg(unix)]
        let application = match crate::execution_credentials::execution_credentials() {
            Ok(credentials) => application
                .with_secret_values(credentials.values)
                .with_independently_injected_slots(credentials.launcher_slots),
            Err(error) => write_v2_protocol_failure(
                &sequencer,
                Some(operation),
                String::new(),
                benchmark_id.clone(),
                "invalid_private_credentials",
                format!("invalid private execution credential handoff: {error:#}"),
            ),
        };
        // Direct protocol producers are not required to pass through canonical
        // authoring. Normalize the typed run before static validation, controller
        // promotion, or export so fallback policy cannot disagree with execution.
        normalize_streaming(&mut request.run, application.product_registry().endpoints());
        if operation == OperationV2::Execute
            && let Err(error) =
                crate::disposition_ledger::adopt_engine_handoff(&request.run.benchmark_id)
        {
            write_v2_protocol_failure(
                &sequencer,
                Some(operation),
                String::new(),
                benchmark_id.clone(),
                "invalid_private_disposition_ledger",
                format!("refused the private disposition ledger handoff: {error:#}"),
            );
        }
        // The reserved discovery spelling is resolved during planning and never
        // reaches execution. A request that still names it would benchmark a
        // model literally called `auto`, which no surface may do — and this
        // boundary is reachable without going through plan materialization.
        if aiperf_workloads::resolve::options::canonical_plan::names_reserved_model(&request.run) {
            let _terminalization = direct_terminalization_guard(
                &sequencer,
                &cancellation,
                operation,
                benchmark_id.clone(),
            );
            write_v2_static_validation_failure(
                &sequencer,
                operation,
                application.distribution_id().to_owned(),
                benchmark_id,
                format!(
                    "`{}` is the reserved spelling for adopting the endpoint's served model, \
                     and it reached execution unresolved; pass --model <name>",
                    aiperf_workloads::resolve::options::canonical_options::benchmark::RESERVED_AUTO_MODEL
                ),
            );
        }
        if let Err(error) = application.validate_run_static(&request.run, RunRole::InitialPython) {
            let _terminalization = direct_terminalization_guard(
                &sequencer,
                &cancellation,
                operation,
                benchmark_id.clone(),
            );
            write_v2_static_validation_failure(
                &sequencer,
                operation,
                application.distribution_id().to_owned(),
                benchmark_id,
                format!("{error:#}"),
            );
        }
        // Execution-time backstop for the Kubernetes credential transport: a
        // redaction placeholder still present at the execution boundary never
        // got its Secret-injected values (the controller fills them before
        // RunRequestV2). Refuse rather than authenticate with the literal
        // `<redacted>`.
        if operation == OperationV2::Execute
            && let Err(error) =
                aiperf_core::config::validate::refuse_unresolved_run_endpoint_credentials(
                    &request.run.cfg,
                )
                .and_then(|()| {
                    aiperf_core::config::validate::refuse_unresolved_run_dataset_credentials(
                        &request.run.cfg,
                    )
                })
        {
            let _terminalization = direct_terminalization_guard(
                &sequencer,
                &cancellation,
                operation,
                benchmark_id.clone(),
            );
            write_v2_static_validation_failure(
                &sequencer,
                operation,
                application.distribution_id().to_owned(),
                benchmark_id,
                format!("{error:#}"),
            );
        }
        if cancellation.is_cancelled() {
            write_v2_cancellation(
                &sequencer,
                operation,
                Some(request.run.benchmark_id.clone()),
                cancellation.exit_code(),
            );
        }
        // `AIPERF_WORKER_GROUP_ID` and the phase ordinal bases are launch wiring a
        // controller injects into `--worker-group` children only. The direct boundary
        // has no issuer for them: the ambient environment is the only possible source,
        // and honoring a forged identity would skip controller promotion and execute a
        // degenerate solo worker-group slice — a partial corpus with no merge whose
        // report is indistinguishable from a complete run. Fail closed; only the
        // identity partition under the explicit solo-debug opt-in is admitted.
        if let Err(message) = direct_worker_group_wiring_admission(operation) {
            let _terminalization = direct_terminalization_guard(
                &sequencer,
                &cancellation,
                operation,
                benchmark_id.clone(),
            );
            write_v2_static_validation_failure(
                &sequencer,
                operation,
                application.distribution_id().to_owned(),
                benchmark_id,
                message,
            );
        }
        // Keep the owner alive through controller promotion and phase driving;
        // `Application` carries a clone of its source to cooperative runtime
        // cancellation while this owner remains the sole process signal waiter.
        if operation == OperationV2::Execute
            && std::env::var(aiperf_core::model::distributed::WORKER_GROUP_ID_ENV).is_err()
        {
            let worker_groups =
                aiperf_engine::kernel::worker_group_launcher::worker_group_count_for_run(
                    &request.run,
                );
            if worker_groups > 1
                || (worker_groups >= 1
                    && aiperf_engine::kernel::worker_group_launcher::is_cross_host_launcher())
            {
                if dataset_cache_archive.is_some() {
                    write_v2_static_validation_failure(
                        &sequencer,
                        operation,
                        application.distribution_id().to_owned(),
                        benchmark_id.clone(),
                        "prepared-input archive execution is single-process only; distributed controller promotion cannot carry the archive".to_owned(),
                    );
                }
                if crate::disposition_ledger::has_engine_ledger() {
                    write_v2_protocol_failure(
                        &sequencer,
                        Some(operation),
                        String::new(),
                        benchmark_id.clone(),
                        "invalid_private_disposition_ledger",
                        "the private disposition ledger attests single-process local execution \
                         only"
                            .to_owned(),
                    );
                }
                run_controller(
                    &sequencer,
                    &request.run,
                    &application,
                    &cancellation,
                    frame.leftover,
                    owned_tree_anchor,
                );
            }
        }
        run_v2_direct(
            &sequencer,
            request,
            operation,
            DirectRunArgs {
                application: &application,
                cancellation: &cancellation,
                stdin_leftover: frame.leftover,
                dataset_cache_archive,
                owned_tree_anchor,
            },
        );
    }

    // Direct protocol modes install their own blocked-signal consumer so they can
    // emit a typed cancellation envelope. Internal distributed roles have no
    // direct JSONL cancellation contract. Workers still own graceful shutdown
    // through bootstrap and execution so private tokenizer staging is reclaimed.
    match flag {
        WORKER_GROUP_FLAG => run_worker_group(),
        _ => {
            crate::signals::unblock_shutdown_signals();
            std::process::exit(2)
        }
    }
}

fn operation_for_direct_mode(flag: &str) -> Option<OperationV2> {
    match flag {
        EXECUTE_V2_FLAG => Some(OperationV2::Execute),
        VALIDATE_V2_FLAG => Some(OperationV2::Validate),
        _ => None,
    }
}

/// The admission verdict for launcher-only worker-group wiring on the direct boundary.
enum WorkerGroupWiringAdmission {
    /// Nothing to refuse: no identity wiring is present. (A bare
    /// `AIPERF_WORKER_GROUP_COUNT` without an id is the SLURM controller rank's shape —
    /// it selects no partition, does not suppress promotion, and stays admissible.)
    Admit,
    /// The explicit solo-debug opt-in over the exact identity partition. The caller
    /// must warn loudly: this shape never publishes the complete-results marker and its
    /// report is not comparable to a full run.
    AdmitSoloDebug,
    /// Everything else fails closed, naming the offending variables.
    Refuse(String),
}

/// Decide whether the launcher-only worker-group wiring found in the environment may
/// cross the direct (`--execute-v2`) execution boundary. Pure decision over the observed
/// variable values so the policy is unit-testable without mutating process state.
fn solo_wiring_admission(
    worker_group_id: Option<&str>,
    worker_group_count: Option<&str>,
    phase_ordinal_bases: Option<&str>,
    phase_draw_bases: Option<&str>,
    solo_debug_opt_in: Option<&str>,
) -> WorkerGroupWiringAdmission {
    let present: Vec<&str> = [
        (
            aiperf_core::model::distributed::WORKER_GROUP_ID_ENV,
            &worker_group_id,
        ),
        (
            aiperf_core::model::distributed::WORKER_GROUP_COUNT_ENV,
            &worker_group_count,
        ),
        (
            aiperf_core::model::distributed::WORKER_GROUP_PHASE_ORDINAL_BASES_ENV,
            &phase_ordinal_bases,
        ),
        (
            aiperf_core::model::distributed::WORKER_GROUP_PHASE_DRAW_BASES_ENV,
            &phase_draw_bases,
        ),
    ]
    .into_iter()
    .filter_map(|(name, value)| value.as_ref().map(|_| name))
    .collect();
    // The id, ordinal bases and draw bases carry authority: the id suppresses
    // controller promotion and (with a count) selects a corpus partition, while
    // the maps shift issuance and sampler positions. A bare count selects
    // nothing without an id — it is how the SLURM controller rank carries its
    // allocation width.
    if worker_group_id.is_none() && phase_ordinal_bases.is_none() && phase_draw_bases.is_none() {
        return WorkerGroupWiringAdmission::Admit;
    }
    let identity_partition = worker_group_id.and_then(|value| value.parse::<u32>().ok()) == Some(0)
        && worker_group_count.and_then(|value| value.parse::<u32>().ok()) == Some(1)
        && phase_ordinal_bases.is_none()
        && phase_draw_bases.is_none();
    if identity_partition && solo_debug_opt_in.is_some_and(|value| value == "1") {
        return WorkerGroupWiringAdmission::AdmitSoloDebug;
    }
    WorkerGroupWiringAdmission::Refuse(format!(
        "{} is internal controller-to-worker-group launch wiring with no issuer on the \
         direct execution path: a process carrying it without a launcher-issued \
         `--worker-group` identity would skip controller promotion and run a degenerate \
         solo worker-group slice (partial corpus, no merge) while reporting a normal \
         complete run. Unset the AIPERF_WORKER_GROUP_* variables; real worker groups \
         receive them from their launcher. To deliberately exercise the solo \
         identity-partition shape for debugging, set \
         AIPERF_WORKER_GROUP_SOLO_DEBUG=1 with AIPERF_WORKER_GROUP_ID=0 and \
         AIPERF_WORKER_GROUP_COUNT=1; that shape never publishes the complete-results \
         marker and its report is not comparable to a full run",
        present.join("/")
    ))
}

/// Read the environment and apply [`solo_wiring_admission`] at the direct execution
/// boundary. Only the Execute operation consumes the wiring (Validate never promotes or
/// partitions), so only Execute is gated.
fn direct_worker_group_wiring_admission(operation: OperationV2) -> Result<(), String> {
    if operation != OperationV2::Execute {
        return Ok(());
    }
    match solo_wiring_admission(
        std::env::var(aiperf_core::model::distributed::WORKER_GROUP_ID_ENV)
            .ok()
            .as_deref(),
        std::env::var(aiperf_core::model::distributed::WORKER_GROUP_COUNT_ENV)
            .ok()
            .as_deref(),
        std::env::var(aiperf_core::model::distributed::WORKER_GROUP_PHASE_ORDINAL_BASES_ENV)
            .ok()
            .as_deref(),
        std::env::var(aiperf_core::model::distributed::WORKER_GROUP_PHASE_DRAW_BASES_ENV)
            .ok()
            .as_deref(),
        std::env::var(aiperf_engine::kernel::worker_group_launcher::WORKER_GROUP_SOLO_DEBUG_ENV)
            .ok()
            .as_deref(),
    ) {
        WorkerGroupWiringAdmission::Admit => Ok(()),
        WorkerGroupWiringAdmission::AdmitSoloDebug => {
            tracing::warn!(
                "AIPERF_WORKER_GROUP_SOLO_DEBUG=1: running the solo worker-group identity \
                 partition (group 0 of 1) without a controller; this debug shape skips \
                 controller promotion, ships no records, merges nothing, and never \
                 publishes the complete-results marker — its report is NOT comparable \
                 to a full run"
            );
            Ok(())
        }
        WorkerGroupWiringAdmission::Refuse(message) => Err(message),
    }
}

/// Enter the private eval execution mode and drive one session to its terminal.
///
/// The request is read with the same bounded framing discipline as every other
/// direct mode — polled against the cancellation wake descriptor and bounded by
/// [`MAX_EXECUTE_REQUEST_BYTES`] — and then strictly decoded as the eval
/// family's own envelope. The private values travel through the inherited
/// handoff, never through the request.
///
/// A failure **before** the request decodes cannot produce a valid terminal:
/// the terminal's `session_id` is echoed from the request and a synthesized one
/// would be a fabricated invocation identity. The child therefore writes no
/// frame at all, reports on stderr and exits non-zero, and the parent's own
/// boundary diagnosis is what turns that into a public status — exactly the
/// documented rule that a crash or partial frame may prevent a terminal and
/// that EOF or exit zero alone is not success.
#[cfg(feature = "eval")]
fn run_eval_child() -> ! {
    let cancellation = match crate::signals::install_direct_cancellation() {
        Ok(cancellation) => cancellation,
        Err(error) => {
            tracing::error!(error = %error, "failed to install the eval child cancellation owner");
            std::process::exit(2);
        }
    };
    let frame = match read_direct_request(&cancellation) {
        Ok(frame) => frame,
        Err(DirectRequestReadError::Cancelled) => std::process::exit(cancellation.exit_code()),
        Err(DirectRequestReadError::Read(error)) => {
            eval_child_pre_session_failure(eval_read_failure_class(&error));
        }
    };
    let request = match aiperf_eval::model::wire::eval_run::request::decode_eval_run_request(
        &frame.request,
    ) {
        Ok(request) => request,
        Err(error) => {
            eval_child_pre_session_failure(eval_decode_failure_class(&error));
        }
    };
    let private = match crate::eval::handoff::adopt_eval_private_handoff() {
        Ok(private) => private,
        Err(error) => {
            let message = format!("{error:#}");
            let code = if error
                .downcast_ref::<crate::eval::handoff::HandoffUnsupportedPlatform>()
                .is_some()
            {
                crate::eval::child::fail_platform(&request, message)
            } else {
                crate::eval::child::fail_handoff(&request, message)
            };
            std::process::exit(code);
        }
    };
    std::process::exit(crate::eval::child::run_session(
        &request,
        private,
        &cancellation,
    ));
}

/// Report a failure that occurred before any session identity existed.
///
/// Nothing reaches stdout: a terminal without the request's own `session_id`
/// would be a fabricated invocation identity, and the protocol's rule is that a
/// missing terminal is the parent's boundary diagnosis rather than a claim the
/// child emitted one.
///
/// Stderr is bounded and redacted. The request is untrusted input at this
/// boundary and has not been admitted, so its content is never echoed: the
/// diagnostic names the failure **class** only, and the raw decoder text — which
/// can carry an authored operation tag or variable name, bounded only by the
/// 64 MiB request bound — stays out of the process's log stream. The class
/// vocabulary is fixed, so the message is bounded by construction; it is still
/// passed through the shared diagnostic redaction as defence in depth.
#[cfg(feature = "eval")]
fn eval_child_pre_session_failure(class: &str) -> ! {
    let message = aiperf_core::model::exchange::redact::redact_diagnostic(format!(
        "aiperf: invalid eval run request ({class})"
    ));
    let _ = aiperf_core::terminal::output::emit_err(&format!("{message}\n"));
    std::process::exit(2);
}

/// A bounded, content-free classification of one request-read failure.
#[cfg(feature = "eval")]
fn eval_read_failure_class(error: &anyhow::Error) -> &'static str {
    match error.downcast_ref::<RequestReadError>() {
        Some(RequestReadError::OverLimit) => "over the request byte bound",
        Some(RequestReadError::TrailingData) => "trailing data after the request",
        #[cfg(any(not(unix), test))]
        Some(RequestReadError::Io(_)) => "unreadable stdin",
        None => "unreadable stdin",
    }
}

/// A bounded, content-free classification of one strict-decode failure.
///
/// Every arm names the violated rule rather than the offending value: the
/// decoder's own `Display` echoes authored strings for several variants (an
/// unknown operation tag, a variable name, a reference identity), and none of
/// them may reach the log stream from an unadmitted request.
#[cfg(feature = "eval")]
fn eval_decode_failure_class(
    error: &aiperf_eval::model::wire::eval_run::request::EvalRunRequestError,
) -> &'static str {
    use aiperf_eval::model::wire::eval_run::request::EvalRunRequestError as Error;
    match error {
        Error::Oversize { .. } => "over the request byte bound",
        Error::Malformed(_) => "malformed envelope",
        Error::UnsupportedVersion { .. } => "unsupported protocol version",
        Error::MissingOperation => "missing intent operation",
        Error::UnknownOperation { .. } => "unknown intent operation",
        Error::InvalidPath { .. } => "invalid path-like field",
        Error::InvalidName { .. } => "invalid name-like field",
        Error::InvalidText { .. } => "invalid free-text field",
        Error::InvalidDigest { .. } => "invalid digest",
        Error::InvalidNumber { .. } => "invalid numeric field",
        Error::TooManyPrivateInputs { .. } => "too many private inputs",
        Error::DuplicatePrivateInput { .. } => "duplicate private input",
        Error::UnresolvedPrivateInput { .. } => "unresolved private input",
        Error::MissingPrivateInput { .. } => "missing private input",
        Error::TooManyEndpointProfiles { .. } => "too many endpoint profiles",
        Error::InvalidToken => "invalid token",
        Error::CredentialWithoutProfile { .. } => "credential without a profile",
        Error::ProfileOnNonCredential { .. } => "profile on a non-credential binding",
    }
}

enum DirectRequestReadError {
    Cancelled,
    Read(anyhow::Error),
}

/// The complete initial JSON text, excluding its framing LF, plus bytes already
/// read beyond that LF. Internal newlines are retained; the duplex Execute path
/// hands `leftover` to the control-reader thread as the head of its own stdin
/// stream instead of losing bytes the frontend already wrote.
struct DirectRequestFrame {
    request: Vec<u8>,
    leftover: Vec<u8>,
}

#[derive(Default)]
enum InitialRequestRoot {
    #[default]
    Waiting,
    Structured,
    OpaqueLine,
    Complete,
}

/// Locate the initial JSON text's framing LF without parsing or rewriting it.
/// State survives reads, including split string escapes; each byte is examined
/// once with constant auxiliary space. Strict decoding still owns JSON syntax,
/// UTF-8, duplicate-member policy, and the complete request DTO contract.
#[derive(Default)]
struct InitialRequestFrameScanner {
    root: InitialRequestRoot,
    depth: usize,
    in_string: bool,
    escaped: bool,
    bytes_seen: usize,
}

impl InitialRequestFrameScanner {
    fn scan(&mut self, chunk: &[u8]) -> Result<Option<usize>, RequestReadError> {
        for (offset, &byte) in chunk.iter().enumerate() {
            self.bytes_seen += 1;
            if self.bytes_seen > MAX_EXECUTE_REQUEST_BYTES {
                return Err(RequestReadError::OverLimit);
            }
            match self.root {
                InitialRequestRoot::Waiting => match byte {
                    b' ' | b'\t' | b'\r' => {}
                    // Do not skip an empty first physical line and adopt a
                    // subsequent request/control as the initial request.
                    b'\n' => return Ok(Some(offset)),
                    b'{' | b'[' => {
                        self.root = InitialRequestRoot::Structured;
                        self.depth = 1;
                    }
                    b'"' => {
                        self.root = InitialRequestRoot::Structured;
                        self.in_string = true;
                    }
                    // Non-container/string roots cannot be request DTOs. Keep
                    // their existing bounded single-line/EOF delivery to the
                    // strict decoder rather than inventing a second parser.
                    _ => self.root = InitialRequestRoot::OpaqueLine,
                },
                InitialRequestRoot::OpaqueLine => {
                    if byte == b'\n' {
                        return Ok(Some(offset));
                    }
                }
                InitialRequestRoot::Complete => match byte {
                    b'\n' => return Ok(Some(offset)),
                    b' ' | b'\t' | b'\r' => {}
                    _ => return Err(RequestReadError::TrailingData),
                },
                InitialRequestRoot::Structured => {
                    if self.in_string {
                        if self.escaped {
                            self.escaped = false;
                        } else if byte == b'\\' {
                            self.escaped = true;
                        } else if byte == b'"' {
                            self.in_string = false;
                            if self.depth == 0 {
                                self.root = InitialRequestRoot::Complete;
                            }
                        }
                    } else {
                        match byte {
                            b'"' => self.in_string = true,
                            b'{' | b'[' => self.depth += 1,
                            b'}' | b']' => {
                                // Structured outside a string always has a
                                // positive depth. Delimiter types and syntax
                                // remain the strict decoder's responsibility.
                                self.depth -= 1;
                                if self.depth == 0 {
                                    self.root = InitialRequestRoot::Complete;
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        Ok(None)
    }
}

/// Poll stdin and the cancellation wake descriptor until the complete initial
/// JSON text and its framing LF arrive or a direct-run shutdown signal arrives.
///
/// Literal newlines inside the JSON text are retained. Stop at its framing LF,
/// not EOF: a duplex Execute session keeps stdin open for later `ControlV2`
/// commands, and any overread belongs to the control-reader handoff. A final
/// EOF-terminated frame still decodes under the existing close-after-write rule.
#[cfg(unix)]
fn read_direct_request(
    cancellation: &DirectCancellation,
) -> Result<DirectRequestFrame, DirectRequestReadError> {
    let mut input = Vec::new();
    let mut buffer = [0_u8; 8 * 1024];
    let mut scanner = InitialRequestFrameScanner::default();
    loop {
        if cancellation.is_cancelled() {
            return Err(DirectRequestReadError::Cancelled);
        }
        let remaining = MAX_EXECUTE_REQUEST_BYTES + 1 - input.len();
        // Defensive bound bookkeeping; the scanner already refuses MAX+1 inline.
        if remaining == 0 {
            return Err(DirectRequestReadError::Read(
                RequestReadError::OverLimit.into(),
            ));
        }
        let mut poll_fds = [
            libc::pollfd {
                fd: libc::STDIN_FILENO,
                events: libc::POLLIN | libc::POLLHUP,
                revents: 0,
            },
            libc::pollfd {
                fd: cancellation.wake_fd(),
                events: libc::POLLIN,
                revents: 0,
            },
        ];
        // SAFETY: both descriptors remain open for this function's lifetime,
        // and `poll_fds` is a valid mutable array of poll descriptors.
        let polled = unsafe { libc::poll(poll_fds.as_mut_ptr(), poll_fds.len() as _, -1) };
        if polled < 0 {
            let error = std::io::Error::last_os_error();
            if error.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(DirectRequestReadError::Read(error.into()));
        }
        if poll_fds[1].revents != 0 || cancellation.is_cancelled() {
            return Err(DirectRequestReadError::Cancelled);
        }
        if poll_fds[0].revents & (libc::POLLERR | libc::POLLNVAL) != 0 {
            return Err(DirectRequestReadError::Read(anyhow::anyhow!(
                "direct request stdin became unavailable"
            )));
        }
        // SAFETY: `poll` reported stdin readable or hung up, the descriptor is
        // open for the direct process, and the target buffer is valid.
        let read = unsafe {
            libc::read(
                libc::STDIN_FILENO,
                buffer.as_mut_ptr().cast(),
                buffer.len().min(remaining),
            )
        };
        if read == 0 {
            return Ok(DirectRequestFrame {
                request: input,
                leftover: Vec::new(),
            });
        }
        if read < 0 {
            let error = std::io::Error::last_os_error();
            if error.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(DirectRequestReadError::Read(error.into()));
        }
        let read = read as usize;
        let chunk_start = input.len();
        input.extend_from_slice(&buffer[..read]);
        if let Some(newline_offset) = scanner
            .scan(&buffer[..read])
            .map_err(|error| DirectRequestReadError::Read(error.into()))?
        {
            let split_at = chunk_start + newline_offset + 1;
            let leftover = input.split_off(split_at);
            input.pop(); // drop the trailing newline itself from the request frame
            return Ok(DirectRequestFrame {
                request: input,
                leftover,
            });
        }
    }
}

#[cfg(not(unix))]
fn read_direct_request(
    cancellation: &DirectCancellation,
) -> Result<DirectRequestFrame, DirectRequestReadError> {
    if cancellation.is_cancelled() {
        return Err(DirectRequestReadError::Cancelled);
    }
    read_direct_request_frame(io::stdin().lock())
        .map_err(|error| DirectRequestReadError::Read(error.into()))
}

/// Bounded incremental read of the initial JSON-text request frame, shared by
/// the non-Unix stdin reader and its tests.
///
/// Uses the Unix `read_direct_request` scanner: retains internal JSON newlines,
/// then stops at the framing LF without waiting for EOF — the duplex
/// contract holds
/// stdin open for post-request `ControlV2` frames on every shipped target —
/// preserves bytes past the newline as `leftover` for the control reader,
/// accepts a final EOF-terminated frame with no trailing newline, and
/// refuses a completed frame longer than [`MAX_EXECUTE_REQUEST_BYTES`]
/// including its terminating newline. Unlike the Unix reader this blocks in
/// `read` and observes cancellation only before the first byte, matching the
/// pre-existing non-Unix interruption granularity.
#[cfg(any(not(unix), test))]
fn read_direct_request_frame(
    mut reader: impl Read,
) -> Result<DirectRequestFrame, RequestReadError> {
    let mut input = Vec::new();
    let mut buffer = [0_u8; 8 * 1024];
    let mut scanner = InitialRequestFrameScanner::default();
    loop {
        let remaining = MAX_EXECUTE_REQUEST_BYTES + 1 - input.len();
        // Defensive bound bookkeeping; the scanner already refuses MAX+1 inline.
        if remaining == 0 {
            return Err(RequestReadError::OverLimit);
        }
        // The bound is computed before the mutable borrow of `buffer`.
        let bound = buffer.len().min(remaining);
        let read = match reader.read(&mut buffer[..bound]) {
            Ok(read) => read,
            // `Read` impls may report an interrupted call instead of
            // retrying it; mirror `read_to_end`'s baseline retry so one
            // EINTR cannot fail a run.
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(RequestReadError::Io(error)),
        };
        if read == 0 {
            // EOF: the whole stream is the final frame with no trailing
            // newline, matching the Unix reader's EOF decode and the
            // pre-duplex close-after-write contract.
            return Ok(DirectRequestFrame {
                request: input,
                leftover: Vec::new(),
            });
        }
        let chunk_start = input.len();
        input.extend_from_slice(&buffer[..read]);
        if let Some(newline_offset) = scanner.scan(&buffer[..read])? {
            let split_at = chunk_start + newline_offset + 1;
            let leftover = input.split_off(split_at);
            input.pop(); // drop the trailing newline itself from the request frame
            return Ok(DirectRequestFrame {
                request: input,
                leftover,
            });
        }
    }
}

/// A failure reading one bounded stdin request payload.
#[derive(Debug)]
enum RequestReadError {
    /// The underlying read failed. Only the portable frame reader reports
    /// it; the Unix reader classifies read failures itself.
    #[cfg(any(not(unix), test))]
    Io(io::Error),
    /// The payload exceeded [`MAX_EXECUTE_REQUEST_BYTES`].
    OverLimit,
    /// A completed initial JSON root was followed by non-whitespace data.
    TrailingData,
}

impl std::fmt::Display for RequestReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            #[cfg(any(not(unix), test))]
            Self::Io(error) => write!(f, "{error}"),
            Self::TrailingData => {
                write!(f, "run request contains non-whitespace after its JSON text")
            }
            Self::OverLimit => write!(
                f,
                "run request exceeds the {} MiB limit",
                MAX_EXECUTE_REQUEST_BYTES / (1024 * 1024)
            ),
        }
    }
}

// Deliberately no `source()` override: `Display` already renders the wrapped
// `io::Error`'s text, so returning it from `source()` as well would print it
// twice in anyhow's alternate/chain output. Callers that need the structured
// `io::Error` match the typed variant at the read seam, before the anyhow
// conversion at the CLI boundary. This mirrors `framing.rs`'s `FrameError`.
impl std::error::Error for RequestReadError {}

/// Run one worker group using the launcher-provided `AIPERF_WORKER_GROUP_*`/`AIPERF_DISTRIBUTED_*`
/// environment.
#[cfg(feature = "distributed")]
fn run_worker_group() -> ! {
    // Bootstrap owns no tokenizer staging yet. Keep ordinary signal delivery
    // during its bounded synchronous descriptor read; re-block before threads.
    crate::signals::unblock_shutdown_signals();
    let worker_group_id = match std::env::var(aiperf_core::model::distributed::WORKER_GROUP_ID_ENV)
        .ok()
        .and_then(|value| value.parse::<u32>().ok())
    {
        Some(worker_group_id) => worker_group_id,
        None => {
            tracing::error!("worker group has no valid AIPERF_WORKER_GROUP_ID");
            exit_worker_group(2);
        }
    };
    if let Err(error) =
        aiperf_engine::distributed::worker_group::acquire_worker_group_bootstrap(worker_group_id)
    {
        tracing::error!(error = %error, worker_group_id, "worker group bootstrap acquisition failed");
        exit_worker_group(2);
    }
    crate::signals::block_shutdown_signals();
    #[cfg(unix)]
    let shutdown = match crate::signals::install_direct_cancellation() {
        Ok(shutdown) => shutdown,
        Err(error) => {
            tracing::error!(%error, "failed to install worker shutdown owner");
            exit_worker_group(2);
        }
    };
    #[cfg(unix)]
    let cancellation = shutdown.source();
    #[cfg(not(unix))]
    let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
    #[cfg(unix)]
    let transfer_shutdown = shutdown.signal_source();
    #[cfg(not(unix))]
    let transfer_shutdown = aiperf_core::clock::cancellation::RunCancellation::new();
    if let Err(error) =
        aiperf_engine::distributed::worker_group::install_worker_group_shutdown(transfer_shutdown)
    {
        tracing::error!(%error, "failed to install worker transfer shutdown");
        exit_worker_group(2);
    }
    // Drop the fetch runtime before execution creates its thread-per-core runtime.
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            tracing::error!(error = %error, "failed to build worker group fetch runtime");
            exit_worker_group(2);
        }
    };
    let application = compose_stock_application();
    resolve_distribution_id_or_exit(&application);
    let fetched = runtime.block_on(worker_startup_stage(
        &cancellation,
        aiperf_engine::distributed::worker_group::fetch_worker_group_run(&application),
    ));
    let worker_group_run = match fetched {
        None => {
            // Drain cancelled blocking writers before process exit; their scoped
            // landing owners perform cleanup after the final filesystem access.
            drop(runtime);
            #[cfg(unix)]
            exit_worker_group(shutdown.exit_code());
            #[cfg(not(unix))]
            exit_worker_group(130);
        }
        Some(Ok(envelope)) => envelope,
        Some(Err(error)) => {
            if error.downcast_ref::<aiperf_engine::distributed::worker_group::FinalizationOnlyRecoveryComplete>().is_some() {
                drop(runtime);
                exit_worker_group(0);
            }
            tracing::error!(
                error = format!("{error:#}"),
                "worker group failed to fetch its controller-authored run"
            );
            drop(runtime);
            #[cfg(unix)]
            if let Some(code) = shutdown.received_signal_exit_code() {
                exit_worker_group(code);
            }
            exit_worker_group(2);
        }
    };
    let (run, source_overrides) = worker_group_run.into_execution_parts();
    // Bootstrap has no run yet. Once fetched, worker execution uses the same
    // authored threshold as direct execution unless env/argv explicitly wins.
    crate::logging::apply_run_level(run.cfg.logging.level);
    // A prepared corpus the controller published must verify before this worker
    // does any work. Fail closed: a worker that cannot verify the corpus must not
    // quietly lower the dataset itself, which would hide a distribution fault
    // behind exactly the per-worker rebuild this path exists to remove.
    if !run
        .cfg
        .runtime
        .as_ref()
        .is_some_and(|runtime| runtime.prepared_corpus_base_url.is_some())
        && let Some(path) = aiperf_core::env::read_raw_os(PREPARED_CORPUS_PATH_ENV)
        && let Err(error) = verify_published_corpus(std::path::Path::new(path.as_os_str()))
    {
        tracing::error!(
            error = format!("{error:#}"),
            "worker group prepared-corpus verification failed"
        );
        drop(runtime);
        exit_worker_group(2);
    }
    // Fan-out can block on remote HTTP too, so it shares acquisition's signal
    // cancellation funnel rather than making shutdown wait for response headers.
    match runtime.block_on(worker_startup_stage(
        &cancellation,
        aiperf_engine::distributed::worker_group::verify_dataset_fanout(),
    )) {
        None => {
            drop(runtime);
            #[cfg(unix)]
            exit_worker_group(shutdown.exit_code());
            #[cfg(not(unix))]
            exit_worker_group(130);
        }
        Some(Err(error)) => {
            tracing::error!(
                error = format!("{error:#}"),
                "worker group dataset fan-out failed"
            );
            drop(runtime);
            exit_worker_group(2);
        }
        Some(Ok(())) => {}
    }
    drop(runtime);
    let control_receiver =
        match aiperf_engine::distributed::worker_group::start_worker_group_control_receiver(
            run.benchmark_id.clone(),
            cancellation,
        ) {
            Ok(receiver) => receiver,
            Err(error) => {
                tracing::error!(
                    error = format!("{error:#}"),
                    "worker group control receiver startup failed"
                );
                exit_worker_group(2);
            }
        };
    let application = application.with_cancellation(control_receiver.cancellation());
    // One sequencer for this worker-group process's single run, mirroring the
    // direct-mode sequencer created in `dispatch`'s execute/validate branch.
    let sequencer = Sequencer::new();
    run_v2_with_source_overrides(
        &sequencer,
        run,
        source_overrides,
        OperationV2::Execute,
        &application,
        |exit_code, interruption_only| {
            #[cfg(unix)]
            let interrupted =
                interruption_only && shutdown.received_signal_exit_code() == Some(143);
            #[cfg(not(unix))]
            let interrupted = {
                let _ = interruption_only;
                false
            };
            let finalized_exit_code = if interrupted { 143 } else { exit_code };
            // The engine has produced its terminal result: every write this
            // process will ever make into its artifact dir has landed. Signal
            // process-terminal completion so a controller whose private scratch
            // hosts that dir releases the scratch only after this process's
            // last write into it. Best-effort: the run's own terminal status is
            // already decided, so a signalling failure is logged, never fatal.
            // The exit status also tells the signal whether to keep this
            // process resident for the controller's terminal seal. A failed
            // run must not linger: the local controller watches process exits
            // during collection, and the authenticated finalization frame
            // carries later report/export failures on every launcher.
            if let Err(error) =
                aiperf_engine::distributed::worker_group::signal_worker_group_finalized(
                    finalized_exit_code,
                    interrupted,
                )
            {
                tracing::warn!(
                    error = format!("{error:#}"),
                    "worker group process-terminal finalize signal failed"
                );
            }
            // Nothing reads the controller-shipped tokenizer bundles after the
            // terminal result, so release them here rather than leaving one
            // bundle set per worker process on a shared `/tmp`.
            aiperf_engine::distributed::worker_group::cleanup_shipped_tokenizer_bundles();
            #[cfg(unix)]
            if let Some(signal_code) = shutdown.received_signal_exit_code() {
                std::process::exit(signal_code);
            }
        },
    );
}

/// Acquisition and fan-out both remain interruptible before control registration.
#[cfg(feature = "distributed")]
async fn worker_startup_stage<T>(
    cancellation: &aiperf_core::clock::cancellation::RunCancellation,
    stage: impl std::future::Future<Output = anyhow::Result<T>>,
) -> Option<anyhow::Result<T>> {
    tokio::select! {
        biased;
        _ = cancellation.cancelled() => None,
        result = stage => Some(result),
    }
}

#[cfg(all(test, feature = "distributed"))]
#[tokio::test]
async fn worker_startup_cancels_a_stage_that_never_answers() {
    let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
    let signal_source = cancellation.clone();
    let signal = tokio::spawn(async move {
        signal_source.cancel();
    });
    assert!(
        worker_startup_stage(&cancellation, std::future::pending::<anyhow::Result<()>>())
            .await
            .is_none()
    );
    signal.await.unwrap();
}

/// Early failures bypass the normal terminal callback but still own landed bundles.
#[cfg(feature = "distributed")]
fn exit_worker_group(code: i32) -> ! {
    aiperf_engine::distributed::worker_group::cleanup_shipped_tokenizer_bundles();
    std::process::exit(code);
}

#[cfg(not(feature = "distributed"))]
fn run_worker_group() -> ! {
    tracing::error!(
        "aiperf was built without the `distributed` feature; `--worker-group` (multi-worker-group runs) requires it"
    );
    std::process::exit(2);
}

#[cfg(not(feature = "distributed"))]
fn run_controller(
    sequencer: &Sequencer,
    run: &aiperf_core::config::model::BenchmarkRun,
    _application: &Application,
    _cancellation: &DirectCancellation,
    _stdin_leftover: Vec<u8>,
    _owned_tree_anchor: Option<aiperf_core::host_probe::process_memory::ProcessMemoryScope>,
) -> ! {
    let benchmark_id = Some(run.benchmark_id.clone());
    emit_distributed_failure(
        sequencer,
        benchmark_id,
        "velo_feature_required",
        "aiperf was built without the `distributed` feature; multi-worker-group runs (worker_groups>1) require it"
            .to_owned(),
        None,
    );
}

/// Once the controller owns stdout, this is its only terminal exit path.
///
/// The argument count is inherent rather than incidental: this is the single
/// point where the controller's independent teardown handles must all be
/// consumed together — the event writer, its sequencer, and its join handle;
/// the control authority and its cancellation token; the control-failure
/// latch; and the terminal outcome with its exit code. Grouping them into a
/// struct would thread the same eight values through twelve call sites without
/// changing what any of them does, so the count is allowed here deliberately.
#[cfg(feature = "distributed")]
#[allow(clippy::too_many_arguments)]
fn finish_controller(
    events: &event_writer::EventWriterHandle,
    sequencer: &Sequencer,
    writer_join: &mut Option<std::thread::JoinHandle<event_writer::WriterOutcome>>,
    authority: &ControlAuthority,
    cancellation: &DirectCancellation,
    terminal: RunTerminalV2,
    exit_code: i32,
    control_failed: &std::sync::Mutex<ControlFailureState>,
) -> ! {
    finish_controller_with_readiness(
        events,
        sequencer,
        writer_join,
        authority,
        cancellation,
        terminal,
        exit_code,
        control_failed,
        |_, _| {},
    )
}

/// Settle the control outcome before the supplied complete-readiness publisher.
/// The publisher runs under the same terminal cutoff as the terminal frame, so
/// a control failure cannot turn `Succeeded` into `Failed` after its marker.
#[cfg(feature = "distributed")]
#[allow(clippy::too_many_arguments)]
fn finish_controller_with_readiness(
    events: &event_writer::EventWriterHandle,
    sequencer: &Sequencer,
    writer_join: &mut Option<std::thread::JoinHandle<event_writer::WriterOutcome>>,
    authority: &ControlAuthority,
    cancellation: &DirectCancellation,
    mut terminal: RunTerminalV2,
    exit_code: i32,
    control_failed: &std::sync::Mutex<ControlFailureState>,
    publish_readiness: impl FnOnce(&mut RunTerminalV2, &mut i32),
) -> ! {
    crate::logging::native_teardown("controller terminalization lock begin");
    let _terminalization = cancellation.terminalization_guard();
    crate::logging::native_teardown("controller terminalization lock acquired");
    authority.begin_terminal();
    // The controller's report snapshot owns cancellation disposition. A signal
    // after that cutoff cannot relabel its immutable report as cancelled.
    let mut exit_code = if terminal.outcome == RunOutcomeV2::Cancelled {
        cancellation.exit_code()
    } else {
        exit_code
    };
    exit_code = apply_control_failure(&mut terminal, exit_code, control_failed);
    publish_readiness(&mut terminal, &mut exit_code);
    crate::logging::native_teardown("controller events finish begin");
    let outcome = events.finish(sequencer, terminal);
    crate::logging::native_teardown("controller events finish complete");
    if let Some(join) = writer_join.take() {
        crate::logging::native_teardown("controller writer join begin");
        let _ = join.join();
        crate::logging::native_teardown("controller writer join complete");
    }
    crate::logging::native_teardown("controller process exit");
    std::process::exit(
        if matches!(outcome, event_writer::WriterOutcome::Completed) {
            exit_code
        } else {
            2
        },
    );
}

#[cfg(feature = "distributed")]
fn controller_cancellation_terminal(
    sequencer: &Sequencer,
    benchmark_id: Option<String>,
    diagnostic_artifacts: Vec<RunDiagnosticArtifactV2>,
) -> RunTerminalV2 {
    let (mut terminal, _) = build_v2_terminal_failure(
        sequencer,
        benchmark_id,
        FailureStageV2::Execution,
        "cancelled",
        "direct engine cancelled".to_owned(),
        130,
    );
    terminal.diagnostic_artifacts = diagnostic_artifacts;
    terminal
}

/// The controller's terminal for a cancellation that stopped the run before it
/// dispatched any work.
///
/// No profiling record can exist and no report or summary is produced, so the
/// public parent's no-results guard cannot infer zero records from a summary.
/// Mark the terminal explicitly; the parent then exits the oracle's reporting
/// failure's 1 instead of the forwarded signal's 130. A cancellation after
/// dispatch keeps the ordinary [`controller_cancellation_terminal`], including
/// the drain-failure arm that never committed a report.
#[cfg(feature = "distributed")]
fn controller_pre_dispatch_cancellation_terminal(
    sequencer: &Sequencer,
    benchmark_id: Option<String>,
) -> RunTerminalV2 {
    let mut terminal = controller_cancellation_terminal(sequencer, benchmark_id, Vec::new());
    terminal.run_metadata.insert(
        aiperf_core::protocol::runner_v2::NO_PROFILE_RESULTS_METADATA.to_owned(),
        "true".to_owned(),
    );
    terminal
}

#[cfg(feature = "distributed")]
fn controller_partial_raw_diagnostic(
    run: &aiperf_core::config::model::BenchmarkRun,
) -> Option<RunDiagnosticArtifactV2> {
    let relative = std::path::Path::new(run.cfg.artifacts.as_ref()?.raw_path.as_deref()?);
    controller_hash_diagnostic(&run.artifact_dir, relative)
}

#[cfg(all(feature = "distributed", unix))]
const MAX_PARTIAL_RAW_DIAGNOSTIC_BYTES: u64 = 16 * 1024 * 1024;

#[cfg(all(feature = "distributed", unix))]
fn controller_hash_diagnostic(
    artifact_dir: &std::path::Path,
    relative: &std::path::Path,
) -> Option<RunDiagnosticArtifactV2> {
    use std::ffi::CString;
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::OpenOptionsExt;
    use std::path::Component;

    let mut components = relative
        .components()
        .map(|component| match component {
            Component::Normal(name) => Some(name),
            _ => None,
        })
        .collect::<Option<Vec<_>>>()?;
    let file_name = components.pop()?;
    let mut root = std::fs::OpenOptions::new();
    root.read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC);
    let mut directory = root.open(artifact_dir).ok()?;
    for component in components {
        let name = CString::new(component.as_bytes()).ok()?;
        // SAFETY: the pinned parent descriptor and component remain live; the
        // successful openat descriptor is owned by the File below exactly once.
        let fd = unsafe {
            libc::openat(
                directory.as_raw_fd(),
                name.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            return None;
        }
        // SAFETY: openat returned a uniquely owned nonnegative descriptor.
        directory = unsafe { std::fs::File::from_raw_fd(fd) };
    }
    let name = CString::new(file_name.as_bytes()).ok()?;
    // SAFETY: same descriptor ownership as the directory loop; O_NONBLOCK
    // prevents a hostile FIFO from blocking before metadata rejects it.
    let fd = unsafe {
        libc::openat(
            directory.as_raw_fd(),
            name.as_ptr(),
            libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
        )
    };
    if fd < 0 {
        return None;
    }
    // SAFETY: openat returned a uniquely owned nonnegative descriptor.
    let file = unsafe { std::fs::File::from_raw_fd(fd) };
    let metadata = file.metadata().ok()?;
    if !metadata.is_file()
        || metadata.len() == 0
        || metadata.len() > MAX_PARTIAL_RAW_DIAGNOSTIC_BYTES
    {
        return None;
    }
    let mut hasher = blake3::Hasher::new();
    let copied = std::io::copy(&mut file.take(metadata.len() + 1), &mut hasher).ok()?;
    if copied != metadata.len() {
        return None;
    }
    Some(RunDiagnosticArtifactV2 {
        kind: "partial_raw_records".to_owned(),
        relative_path: relative.to_path_buf(),
        content_hash: format!("blake3:{}", hasher.finalize().to_hex()),
    })
}

#[cfg(all(feature = "distributed", not(unix)))]
fn controller_hash_diagnostic(
    _artifact_dir: &std::path::Path,
    _relative: &std::path::Path,
) -> Option<RunDiagnosticArtifactV2> {
    None
}

/// Terminal classification of a completed distributed run's export plane.
///
/// Any primary (load-bearing local) exporter failure is a FAILED run, whether
/// or not the controller already published the partial-ready marker: the
/// marker claims partial artifacts exist for readers, while the terminal
/// carries the run's authoritative outcome to the parent CLI and
/// orchestrators. The marker is single-writer, so this CLI publishes it only
/// when the controller did not.
#[cfg(feature = "distributed")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DistributedExportTerminal {
    /// Every primary exporter succeeded; the run may complete successfully.
    Clean,
    /// A primary exporter failed and the controller did not publish the
    /// partial-ready marker; this CLI publishes it, then fails the run.
    FailedPublishMarker,
    /// A primary exporter failed and the controller already published the
    /// partial-ready marker; the run fails without re-publication.
    FailedMarkerPublished,
}

#[cfg(feature = "distributed")]
fn distributed_export_terminal(
    failed_exporters: &[String],
    partial_marker_published: bool,
) -> DistributedExportTerminal {
    if failed_exporters.is_empty() {
        DistributedExportTerminal::Clean
    } else if partial_marker_published {
        DistributedExportTerminal::FailedMarkerPublished
    } else {
        DistributedExportTerminal::FailedPublishMarker
    }
}

/// Publish a complete marker from an already-settled terminal. Only directory
/// sync degradation may retain the terminal with a diagnostic; integrity and
/// pre-install failures remain fatal to readiness.
fn commit_settled_terminal_marker(
    results_root: &aiperf_core::fsio::results_root::PreparedResultsRoot,
    terminal: &RunTerminalV2,
) -> anyhow::Result<Option<DiagnosticV2>> {
    let terminal_error = if terminal.outcome == RunOutcomeV2::Failed {
        Some(
            terminal
                .errors
                .first()
                .map_or("run failed", |error| error.message.as_str()),
        )
    } else {
        None
    };
    match results_root.commit_ready_marker(
        aiperf_core::fsio::results_root::ResultsReadyAttestation {
            outcome: terminal.outcome,
            terminal_error,
            failed_exporters: &[],
        },
    ) {
        Ok(_) => Ok(None),
        Err(error)
            if error
                .downcast_ref::<aiperf_core::fsio::results_root::ResultsArtifactDurabilityError>()
                .is_some() =>
        {
            Ok(Some(diagnostic(
                "results_ready_marker_degraded",
                format!(
                    "complete results marker was installed for {:?}, but directory sync failed; \
                     retaining the settled terminal with degraded readiness durability: {error:#}",
                    terminal.outcome
                ),
            )))
        }
        Err(error) => Err(error),
    }
}

/// Publish through the coordinator's pinned handoff, or do nothing when the
/// coordinator retained publication or explicitly withheld it from a worker
/// partition. This function deliberately accepts no artifact path to re-resolve.
fn commit_deferred_terminal_marker(
    complete_readiness: &std::sync::OnceLock<
        aiperf_engine::capture::execute::live_publisher::CompleteReadinessHandoff,
    >,
    terminal: &RunTerminalV2,
) -> Option<anyhow::Result<Option<DiagnosticV2>>> {
    complete_readiness
        .get()
        .filter(|handoff| handoff.caller_owns)
        .map(|handoff| commit_settled_terminal_marker(&handoff.results_root, terminal))
}

/// Commit the settled terminal before retiring its recovery alias. Checkpoint
/// cleanup errors remain explicit without contradicting the committed marker.
#[cfg(feature = "distributed")]
fn publish_distributed_terminal_readiness(
    results_root: &aiperf_core::fsio::results_root::PreparedResultsRoot,
    request_checkpoint: Option<&aiperf_core::fsio::results_root::LiveRequestCheckpointReceipt>,
    terminal: &RunTerminalV2,
) -> anyhow::Result<Option<DiagnosticV2>> {
    let mut readiness_diagnostic = commit_settled_terminal_marker(results_root, terminal)?;
    if let Some(receipt) = request_checkpoint
        && let Err(error) = receipt.retire()
    {
        readiness_diagnostic = Some(diagnostic(
            "request_checkpoint_retire_degraded",
            format!(
                "complete readiness committed, but the live request checkpoint alias could not \
                 be retired; retaining the recovery alias and settled terminal: {error:#}"
            ),
        ));
    }
    Ok(readiness_diagnostic)
}

/// The failed terminal for a panic caught around the distributed controller.
/// The `--execute-v2` parent validates the controller rank's exit against its
/// terminal, and an `internal_panic` diagnostic pairs with
/// [`INTERNAL_PANIC_EXIT_CODE`].
#[cfg(feature = "distributed")]
fn controller_panic_terminal(
    sequencer: &Sequencer,
    benchmark_id: Option<String>,
    panic_message: String,
) -> (RunTerminalV2, i32) {
    (
        controller_failure_terminal(
            sequencer,
            benchmark_id,
            "internal_panic",
            panic_message,
            None,
        ),
        INTERNAL_PANIC_EXIT_CODE,
    )
}

#[cfg(feature = "distributed")]
fn controller_failure_terminal(
    sequencer: &Sequencer,
    benchmark_id: Option<String>,
    code: &str,
    message: String,
    report_path: Option<std::path::PathBuf>,
) -> RunTerminalV2 {
    let stage = if report_path.is_some() {
        FailureStageV2::Reporting
    } else {
        FailureStageV2::Execution
    };
    controller_terminal_with_diagnostic(
        sequencer,
        benchmark_id,
        stage,
        diagnostic(code, message),
        report_path,
    )
}

#[cfg(feature = "distributed")]
fn controller_outcome_failure_terminal(
    sequencer: &Sequencer,
    benchmark_id: Option<String>,
    failure: &aiperf_core::model::report::report_view::RequestOutcomeFailure,
    summary_observation: Option<
        aiperf_core::model::report::aggregate_output::RunSummaryObservation,
    >,
    report_path: Option<std::path::PathBuf>,
    failed_exporters: &[String],
) -> RunTerminalV2 {
    let mut terminal = controller_terminal_with_diagnostic(
        sequencer,
        benchmark_id,
        FailureStageV2::Execution,
        DiagnosticV2 {
            code: "distributed_run_failed".to_owned(),
            message: failure.message().to_owned(),
            path: None,
        },
        report_path,
    );
    // The committed merged summary is typed evidence, not presentation prose:
    // the public parent renders the contracted primary ERROR record from its
    // counts instead of parsing the reason text.
    terminal.summary_observation = summary_observation;
    // Retain the distributed envelope and the typed request verdict separately.
    // Consumers must not recover semantic identity by parsing human prose.
    terminal.errors.push(DiagnosticV2 {
        code: failure.code.to_owned(),
        message: failure.message().to_owned(),
        path: None,
    });
    if !failed_exporters.is_empty() {
        terminal.errors.push(DiagnosticV2 {
            code: "export_failed".to_owned(),
            message: format!(
                "primary exporter(s) also failed: {}",
                failed_exporters.join(", ")
            ),
            path: None,
        });
    }
    terminal
}

#[cfg(feature = "distributed")]
fn controller_terminal_with_diagnostic(
    sequencer: &Sequencer,
    benchmark_id: Option<String>,
    stage: FailureStageV2,
    diagnostic: DiagnosticV2,
    report_path: Option<std::path::PathBuf>,
) -> RunTerminalV2 {
    tracing::error!(error = %diagnostic.message, "distributed run failed");
    let (mut terminal, _) =
        build_v2_terminal_failure_diagnostic(sequencer, benchmark_id, stage, diagnostic, 1);
    terminal.report_path = report_path;
    terminal
}

/// Refuse a centralized run whose authored rate series controller-owned
/// routing cannot run.
///
/// The engine's own admission rule, which needs no corpus facts, so
/// `run_controller` can refuse before it prepares the results root.
#[cfg(feature = "distributed")]
fn admit_centralized_rate_series(
    run: &aiperf_core::config::model::BenchmarkRun,
) -> anyhow::Result<()> {
    aiperf_engine::distributed::credit::activation::admit_controller_rate_series(run)
        .context("admitting controller-owned routing")
}

/// Drive distributed execution through the controller-owned duplex session.
///
/// `owned_tree_anchor` is the validated native-parent anchor this controller
/// inherited from its own `--execute-v2` argv. The controller rank is a child
/// of that parent, so the anchored tree covers this rank's **local** process
/// tree only: cross-host worker ranks are separate launcher steps and are not
/// descendants, so they are never counted here.
#[cfg(feature = "distributed")]
fn run_controller(
    sequencer: &Arc<Sequencer>,
    run: &aiperf_core::config::model::BenchmarkRun,
    application: &Application,
    cancellation: &DirectCancellation,
    stdin_leftover: Vec<u8>,
    owned_tree_anchor: Option<aiperf_core::host_probe::process_memory::ProcessMemoryScope>,
) -> ! {
    warn_if_ssl_verify_disabled(run);
    let benchmark_id = Some(run.benchmark_id.clone());
    let (events, writer_join) = event_writer::spawn(
        io::stdout(),
        aiperf_core::clock::SimClock::new(),
        event_write_deadline(),
    );
    let mut writer_join = Some(writer_join);
    // Worker groups ship live GPU tables only when the run is live from the
    // start (they cannot be switched on mid-run), so the controller's switch is
    // on from the start or unavailable.
    let live_gpu_telemetry = if run.is_gpu_telemetry_live_from_start() {
        live_gpu_telemetry_switch(run)
    } else {
        LiveGpuTelemetry::unavailable()
    };
    // The controller rank runs no census producer: without a trigger cell the
    // authority rejects `capture_memory_inventory` as unavailable rather than
    // accepting a request nothing would observe (worker-group forwarding is
    // the distributed lane's seam).
    let authority = ControlAuthority::new(cancellation.source(), live_gpu_telemetry.clone());
    let started = |sequence| {
        RunEventV2::RunStarted(RunStartedV2 {
            protocol_version: PROTOCOL_V2,
            event: RunEventKindV2::RunStarted,
            sequence,
            benchmark_id: run.benchmark_id.clone(),
            started_at_ns: wall_clock_now_ns(),
        })
    };
    if let Err(outcome) = events.enqueue_reliable_with(sequencer, started) {
        tracing::error!(?outcome, "failed to enqueue distributed run_started");
        std::process::exit(2);
    }
    let reader = BufReader::new(io::Cursor::new(stdin_leftover).chain(io::stdin()));
    let control_join = control_reader::spawn(
        reader,
        authority.clone(),
        events.clone(),
        Arc::clone(sequencer),
        run.benchmark_id.clone(),
    );
    let control_failed = watch_control_reader(control_join, cancellation.source());
    // This controller rank's live-publisher identity. It carries the anchor it
    // inherited from the CLI parent, so the census's owned-tree row describes
    // this rank's local tree only — cross-host worker ranks are separate
    // launcher steps and are not descendants. The controller runs no census
    // producer, so it carries no census request cell.
    let live_publisher = LivePublisherInputs {
        events: events.clone(),
        sequencer: Arc::clone(sequencer),
        live_gpu_telemetry: live_gpu_telemetry.clone(),
        owned_tree: owned_tree_anchor,
        memory_census_trigger: None,
        defer_complete_readiness_to_caller: false,
        complete_readiness: std::sync::Arc::new(std::sync::OnceLock::new()),
    };
    if cancellation.is_cancelled() {
        let terminal = controller_pre_dispatch_cancellation_terminal(sequencer, benchmark_id);
        finish_controller(
            &events,
            sequencer,
            &mut writer_join,
            &authority,
            cancellation,
            terminal,
            1,
            &control_failed,
        );
    }
    // The engine refuses an invalid centralized rate series at controller-owned
    // routing admission, but only after this rank has prepared the results
    // root. Apply the same pure series rule first so a refused run leaves no
    // artifact directory; the engine's admission stays the backstop for direct
    // engine callers and still builds the pinned plan.
    if let Err(error) = admit_centralized_rate_series(run) {
        let terminal = controller_failure_terminal(
            sequencer,
            benchmark_id.clone(),
            "distributed_run_failed",
            format!("{error:#}"),
            None,
        );
        finish_controller(
            &events,
            sequencer,
            &mut writer_join,
            &authority,
            cancellation,
            terminal,
            1,
            &control_failed,
        );
    }
    let results_root =
        match aiperf_core::fsio::results_root::PreparedResultsRoot::prepare(&run.artifact_dir) {
            Ok(root) => root,
            Err(error) => {
                let terminal = controller_failure_terminal(
                    sequencer,
                    benchmark_id,
                    "distributed_preparation_failed",
                    format!("results artifact root preflight failed: {error:#}"),
                    None,
                );
                finish_controller(
                    &events,
                    sequencer,
                    &mut writer_join,
                    &authority,
                    cancellation,
                    terminal,
                    1,
                    &control_failed,
                );
            }
        };
    let mut canonical_run = run.clone();
    canonical_run.artifact_dir = results_root.path().to_path_buf();
    let run = &canonical_run;
    // Guard the report join: the name is derived from the authored export stem,
    // and a bare `Path::join` would let a Windows drive/volume prefix replace
    // the artifact directory and write outside it.
    let report_path = match aiperf_core::config::model::artifacts::report_artifact_path(
        &run.artifact_dir,
        run.cfg.artifacts.as_ref(),
    ) {
        Ok(path) => path,
        Err(error) => {
            let terminal = controller_terminal_with_diagnostic(
                sequencer,
                benchmark_id.clone(),
                FailureStageV2::Validation,
                DiagnosticV2 {
                    code: "invalid_export".to_owned(),
                    message: format!("{error:#}"),
                    path: None,
                },
                None,
            );
            finish_controller(
                &events,
                sequencer,
                &mut writer_join,
                &authority,
                cancellation,
                terminal,
                1,
                &control_failed,
            );
        }
    };
    let worker_group_count =
        aiperf_engine::kernel::worker_group_launcher::worker_group_count_for_run(run);
    // A scheduled controller composes its own copy of the corpus with the
    // SAME seed every worker group's envelope will carry: the authored one, or
    // the shared one derived for a seedless run, because its per-conversation
    // turn counts must describe the corpus the worker groups execute. An
    // agentic replay controller lowers the corpus it drives node by node and
    // every worker group rebuilds those nodes byte for byte from its own
    // lowering, so it needs the same seed too (a seedless run
    // lowered with seed 0 on the controller and the derived seed on worker
    // groups, and the first node was refused). A graph run's facts are
    // seed-independent counts plus the recorded-replay provenance its
    // admission establishes from the run as authored, so it is lowered from
    // that run unchanged.
    let corpus_run = {
        let mut corpus_run = run.clone();
        if run
            .cfg
            .runtime
            .as_ref()
            .is_some_and(|runtime| runtime.prepared_corpus_base_url.is_some())
            || matches!(
                aiperf_engine::distributed::kind::DistributedRunKind::detect_run(run),
                aiperf_engine::distributed::kind::DistributedRunKind::Scheduled
                    | aiperf_engine::distributed::kind::DistributedRunKind::AgenticReplay
            )
        {
            corpus_run.random_seed = run
                .random_seed
                .or_else(|| aiperf_engine::distributed::controller::resolve_distributed_seed(run));
        }
        corpus_run
    };
    let preparation = if run
        .cfg
        .runtime
        .as_ref()
        .is_some_and(|runtime| runtime.prepared_corpus_base_url.is_some())
    {
        let started = std::time::Instant::now();
        // Preparation prints nothing else until it finishes, and it can run for
        // minutes on a large corpus, so its start is announced rather than
        // letting the run look stalled.
        tracing::info!("preparing one corpus on the controller before any worker starts");
        application.prepare_distributed_corpus(&corpus_run).and_then(|prepared| {
            // Lowering, snapshot capture and encoding finish here. The tail is
            // the archive build: a full decode and validation of the payload,
            // its compression, and the digest. They are timed separately rather
            // than hidden inside one total.
            let lowered = std::time::Instant::now();
            let archive = aiperf_engine::distributed::prepared_corpus::PreparedCorpusArchive::from_prepared_input(&prepared.snapshot)?;
            tracing::info!(byte_len = archive.identity().byte_len(), prepare_seconds = lowered.duration_since(started).as_secs_f64(),
                archive_seconds = lowered.elapsed().as_secs_f64(),
                total_seconds = started.elapsed().as_secs_f64(),
                "controller prepared one corpus for HTTP delivery");
            Ok((prepared.facts, Some(archive)))
        })
    } else {
        application
            .distributed_corpus_facts(&corpus_run)
            .map(|facts| (facts, None))
    };
    let (corpus_facts, prepared_corpus) = match preparation {
        Ok(prepared) => prepared,
        Err(error) => {
            let terminal = controller_failure_terminal(
                sequencer,
                benchmark_id,
                "distributed_preparation_failed",
                format!("{error:#}"),
                None,
            );
            finish_controller(
                &events,
                sequencer,
                &mut writer_join,
                &authority,
                cancellation,
                terminal,
                1,
                &control_failed,
            );
        }
    };
    let exporters = application.product_registry().exporters();
    // Coordinator metadata (distribution_id / workload / alias-resolved endpoint_profiles /
    // extensions) is a `ControllerProjection`: no worker group ships it, and none
    // should -- it names the run, not anything a worker group measured. The controller
    // holds the raw envelope but not a resolved run context, so it re-runs the same
    // selection/endpoint-profile resolution `Coordinator::handle` performs before it would
    // reach this run, against this application's frozen registries. A resolution failure
    // here means the envelope that already passed distributed dispatch is inconsistent with
    // this process's registry, which is a real bug, not a runtime condition -- so it fails
    // the run exactly like a single-process `invalid_report_metadata` failure would.
    let (run_metadata, report_secret_values) =
        match resolve_distributed_report_run_metadata(run, application) {
            Ok(resolved) => resolved,
            Err(error) => {
                let terminal = controller_failure_terminal(
                    sequencer,
                    benchmark_id,
                    "invalid_report_metadata",
                    format!("{error:#}"),
                    None,
                );
                finish_controller(
                    &events,
                    sequencer,
                    &mut writer_join,
                    &authority,
                    cancellation,
                    terminal,
                    1,
                    &control_failed,
                );
            }
        };
    // A `generated_agent` run's profile is validated and its startup artifacts
    // built here, before any endpoint side effect, exactly as the single-process
    // path does. The controller publishes them once, after its own
    // `endpoint.reset_kv_cache` and before START; worker groups never do.
    let startup_artifacts =
        match crate::generated_agent_plan::prepare_startup_artifacts(run, worker_group_count) {
            Ok(artifacts) => artifacts,
            Err(error) => {
                let terminal = controller_failure_terminal(
                    sequencer,
                    benchmark_id,
                    "generated_agent_plan_artifacts_failed",
                    format!(
                        "preparing the generated_agent plan artifacts before sending: {error:#}"
                    ),
                    None,
                );
                finish_controller(
                    &events,
                    sequencer,
                    &mut writer_join,
                    &authority,
                    cancellation,
                    terminal,
                    1,
                    &control_failed,
                );
            }
        };
    if cancellation.is_cancelled() {
        let terminal = controller_pre_dispatch_cancellation_terminal(sequencer, benchmark_id);
        finish_controller(
            &events,
            sequencer,
            &mut writer_join,
            &authority,
            cancellation,
            terminal,
            1,
            &control_failed,
        );
    }
    let mut admission = aiperf_engine::distributed::controller::DistributedRunAdmission::new(
        worker_group_count,
        corpus_facts.clone(),
    )
    .with_secret_values(application.secret_values().clone())
    .with_report_secret_values(report_secret_values)
    .with_independently_injected_slots(application.independently_injected_slots().clone());
    if let Some(archive) = prepared_corpus {
        admission = admission.with_prepared_corpus(archive);
    }
    if let Some(artifacts) = startup_artifacts {
        admission = admission.with_pre_start_publication(Box::new(move || artifacts.publish()));
    }
    // Catch panics across merge, serialization, and export so the parent always
    // receives a typed terminal envelope.
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        aiperf_engine::distributed::controller::run_distributed(
            run,
            admission,
            &report_path,
            exporters,
            run_metadata,
            cancellation.source(),
            live_publisher,
            authority.clone(),
        )
    }));
    match outcome {
        Ok(Ok(aiperf_engine::distributed::controller::DistributedRunCompletion {
            outcome,
            request_checkpoint,
        })) => {
            // Any primary exporter failure fails the run; see DistributedExportTerminal.
            let export_terminal = distributed_export_terminal(
                &outcome.failed_exporters,
                outcome.partial_marker_published,
            );
            if export_terminal != DistributedExportTerminal::Clean {
                if export_terminal == DistributedExportTerminal::FailedPublishMarker
                    && let Err(error) = results_root.commit_partial_ready_marker(
                        &outcome.failed_exporters,
                        outcome.was_cancelled,
                    )
                {
                    let mut terminal = controller_failure_terminal(
                        sequencer,
                        benchmark_id,
                        "results_ready_marker_failed",
                        format!(
                            "primary exporter(s) failed ({}) and partial results marker \
                             publication failed: {error:#}",
                            outcome.failed_exporters.join(", ")
                        ),
                        Some(outcome.report_path.clone()),
                    );
                    attach_distributed_runtime_metadata(&mut terminal, &outcome);
                    finish_controller(
                        &events,
                        sequencer,
                        &mut writer_join,
                        &authority,
                        cancellation,
                        terminal,
                        1,
                        &control_failed,
                    );
                }
                if export_terminal == DistributedExportTerminal::FailedPublishMarker
                    && let Some(receipt) = &request_checkpoint
                    && let Err(error) = receipt.retire()
                {
                    let mut terminal = controller_failure_terminal(
                        sequencer,
                        benchmark_id,
                        "request_checkpoint_retire_failed",
                        format!(
                            "request checkpoint retirement after partial readiness failed: {error:#}"
                        ),
                        Some(outcome.report_path.clone()),
                    );
                    attach_distributed_runtime_metadata(&mut terminal, &outcome);
                    finish_controller(
                        &events,
                        sequencer,
                        &mut writer_join,
                        &authority,
                        cancellation,
                        terminal,
                        1,
                        &control_failed,
                    );
                }
                let mut terminal = controller_failure_terminal(
                    sequencer,
                    benchmark_id,
                    "export_failed",
                    format!(
                        "primary exporter(s) failed: {}",
                        outcome.failed_exporters.join(", ")
                    ),
                    Some(outcome.report_path.clone()),
                );
                attach_distributed_runtime_metadata(&mut terminal, &outcome);
                finish_controller(
                    &events,
                    sequencer,
                    &mut writer_join,
                    &authority,
                    cancellation,
                    terminal,
                    1,
                    &control_failed,
                );
            }
            let mut terminal_metadata = distributed_terminal_metadata(
                run,
                outcome.worker_group_count,
                outcome.record_count,
            );
            aiperf_core::protocol::runner_v2::record_summary_metadata(
                outcome.run_origin_utc_ns,
                outcome.incomplete_reason.as_deref(),
                &mut terminal_metadata,
            );
            let terminal = RunTerminalV2 {
                protocol_version: PROTOCOL_V2,
                event: RunEventKindV2::RunTerminal,
                sequence: sequencer.next(),
                benchmark_id,
                outcome: RunOutcomeV2::Succeeded,
                success: true,
                report_path: Some(outcome.report_path.clone()),
                summary_observation: Some(outcome.summary_observation),
                stage: None,
                errors: Vec::new(),
                diagnostic_artifacts: Vec::new(),
                run_metadata: terminal_metadata,
            };
            // Only this outer execution owner publishes complete distributed
            // readiness, after the terminal cutoff settles control failures.
            finish_controller_with_readiness(
                &events,
                sequencer,
                &mut writer_join,
                &authority,
                cancellation,
                terminal,
                0,
                &control_failed,
                |terminal, exit_code| match publish_distributed_terminal_readiness(
                    &results_root,
                    request_checkpoint.as_ref(),
                    terminal,
                ) {
                    Ok(Some(diagnostic)) => terminal.errors.push(diagnostic),
                    Ok(None) => {}
                    Err(error) => {
                        terminal.outcome = RunOutcomeV2::Failed;
                        terminal.success = false;
                        terminal.stage = Some(FailureStageV2::Reporting);
                        terminal.errors.push(diagnostic(
                            "results_ready_marker_failed",
                            format!("complete results marker publication failed: {error:#}"),
                        ));
                        *exit_code = 1;
                    }
                },
            );
        }
        Ok(Err(error)) => {
            if let Some(cancelled) = error
                .downcast_ref::<aiperf_engine::distributed::controller::DistributedRunCancelled>(
            ) {
                let mut terminal = controller_cancellation_terminal(
                    sequencer,
                    benchmark_id,
                    cancelled
                        .report_path
                        .as_ref()
                        .and_then(|_| controller_partial_raw_diagnostic(run))
                        .into_iter()
                        .collect(),
                );
                terminal.report_path = cancelled.report_path.clone();
                terminal.summary_observation = cancelled.summary_observation.clone();
                aiperf_core::protocol::runner_v2::record_summary_metadata(
                    cancelled.run_origin_utc_ns,
                    cancelled.incomplete_reason.as_deref(),
                    &mut terminal.run_metadata,
                );
                if let Some(failure) =
                    error.downcast_ref::<aiperf_engine::distributed::controller::CancelledMarkerFailure>()
                {
                    terminal.errors.push(DiagnosticV2 {
                        code: "results_ready_marker_failed".to_owned(),
                        message: failure.to_string(),
                        path: None,
                    });
                }
                terminal
                    .errors
                    .extend(distributed_exporter_failure_diagnostic(&error));
                finish_controller(
                    &events,
                    sequencer,
                    &mut writer_join,
                    &authority,
                    cancellation,
                    terminal,
                    130,
                    &control_failed,
                );
            }
            let report_path = committed_distributed_report_path(&error);
            let request_tally_outcome = distributed_request_tally_outcome(&error);
            let request_tally_failure = distributed_request_tally_failure(&error);
            // Exportable request-tally verdicts retain committed-result
            // readiness. The oracle's zero-success export guard and an
            // already-published cancelled/partial disposition suppress a
            // second non-partial marker.
            let ready_marker_failure = request_tally_outcome
                .and_then(|tally| commit_distributed_tally_ready_marker(&results_root, tally));
            let checkpoint_retire_failure = ready_marker_failure
                .is_none()
                .then(|| request_tally_outcome.and_then(retire_distributed_tally_checkpoint))
                .flatten();
            let mut terminal = if let Some(error) = ready_marker_failure {
                controller_failure_terminal(
                    sequencer,
                    benchmark_id,
                    "results_ready_marker_failed",
                    format!("complete results marker publication failed: {error:#}"),
                    report_path,
                )
            } else if let Some(error) = checkpoint_retire_failure {
                controller_failure_terminal(
                    sequencer,
                    benchmark_id,
                    "request_checkpoint_retire_failed",
                    format!("request checkpoint retirement after readiness failed: {error:#}"),
                    report_path,
                )
            } else if let Some((failure, summary_observation)) = request_tally_failure {
                // Trust only the typed core-owned composition, never a string
                // suffix supplied by an error body or an anyhow context. The
                // committed merged summary travels with the verdict so the
                // terminal can project the contracted all-failed record from
                // typed counts instead of scanning its reason prose.
                controller_outcome_failure_terminal(
                    sequencer,
                    benchmark_id,
                    failure,
                    summary_observation.cloned(),
                    report_path,
                    request_tally_outcome.map_or(&[], |tally| tally.failed_exporters.as_slice()),
                )
            } else {
                controller_failure_terminal(
                    sequencer,
                    benchmark_id,
                    if error
                        .downcast_ref::<aiperf_engine::distributed::controller::IncompleteControllerTeardown>()
                        .is_some()
                    {
                        "incomplete_teardown"
                    } else {
                        "distributed_run_failed"
                    },
                    format!("{error:#}"),
                    report_path,
                )
            };
            terminal
                .errors
                .extend(distributed_exporter_failure_diagnostic(&error));
            let (run_origin_utc_ns, incomplete_reason) = distributed_committed_metadata(&error);
            aiperf_core::protocol::runner_v2::record_summary_metadata(
                run_origin_utc_ns,
                incomplete_reason.as_deref(),
                &mut terminal.run_metadata,
            );
            finish_controller(
                &events,
                sequencer,
                &mut writer_join,
                &authority,
                cancellation,
                terminal,
                1,
                &control_failed,
            );
        }
        Err(payload) => {
            let (terminal, exit_code) = controller_panic_terminal(
                sequencer,
                benchmark_id,
                panic_payload_message(payload.as_ref()),
            );
            finish_controller(
                &events,
                sequencer,
                &mut writer_join,
                &authority,
                cancellation,
                terminal,
                exit_code,
                &control_failed,
            );
        }
    }
}

#[cfg(feature = "distributed")]
fn committed_distributed_report_path(error: &anyhow::Error) -> Option<std::path::PathBuf> {
    error
        .downcast_ref::<aiperf_engine::distributed::controller::DistributedReportCommittedError>()
        .map(|error| error.report_path.clone())
}

/// Locate the typed request-tally verdict and, when present, the committed
/// merged summary that classified it.
///
/// A completed run's tally failure is wrapped in
/// [`aiperf_engine::distributed::controller::DistributedReportCommittedError`], whose
/// typed `source` is not reachable through `anyhow::Error::chain` links (an
/// `anyhow::Error` source reports its own source, not itself). The wrapper is
/// therefore unwrapped explicitly. The summary is optional: a verdict reached
/// without it keeps the complete typed-cause record rather than inventing a
/// count.
#[cfg(feature = "distributed")]
fn distributed_committed_source(error: &anyhow::Error) -> Option<&anyhow::Error> {
    error
        .downcast_ref::<aiperf_engine::distributed::controller::DistributedReportCommittedError>()
        .map(|committed| &committed.source)
}

/// Retain named exporter diagnostics whether cancellation remains authoritative
/// or an accepted worker failure supersedes it after the report commit.
#[cfg(feature = "distributed")]
fn distributed_exporter_failure_diagnostic(error: &anyhow::Error) -> Option<DiagnosticV2> {
    use aiperf_engine::distributed::controller::DistributedExporterFailures;
    let failures = error
        .downcast_ref::<DistributedExporterFailures>()
        .or_else(|| {
            distributed_committed_source(error)
                .and_then(|source| source.downcast_ref::<DistributedExporterFailures>())
        })?;
    Some(DiagnosticV2 {
        code: "export_failed".to_owned(),
        message: format!("primary exporter(s) also failed: {}", failures.0.join(", ")),
        path: None,
    })
}

#[cfg(feature = "distributed")]
fn distributed_request_tally_outcome(
    error: &anyhow::Error,
) -> Option<&aiperf_engine::distributed::controller::DistributedRequestTallyFailure> {
    error
        .downcast_ref::<aiperf_engine::distributed::controller::DistributedRequestTallyFailure>()
        .or_else(|| {
            distributed_committed_source(error).and_then(|source| {
                source
                    .downcast_ref::<aiperf_engine::distributed::controller::DistributedRequestTallyFailure>(
                    )
            })
        })
}

/// Recover runtime metadata from any committed distributed report failure,
/// including generic worker-eviction and cancellation paths.
#[cfg(feature = "distributed")]
pub(crate) fn distributed_committed_metadata(
    error: &anyhow::Error,
) -> (Option<i64>, Option<String>) {
    if let Some(tally) = distributed_request_tally_outcome(error) {
        return (tally.run_origin_utc_ns, tally.incomplete_reason.clone());
    }
    if let Some(cancelled) = error
        .downcast_ref::<aiperf_engine::distributed::controller::DistributedRunCancelled>()
        .or_else(|| {
            distributed_committed_source(error).and_then(|source| {
                source.downcast_ref::<aiperf_engine::distributed::controller::DistributedRunCancelled>()
            })
        })
    {
        return (
            cancelled.run_origin_utc_ns,
            cancelled.incomplete_reason.clone(),
        );
    }
    if let Some(committed) = error
        .downcast_ref::<aiperf_engine::distributed::controller::DistributedReportCommittedError>(
    ) {
        return (
            committed.run_origin_utc_ns,
            committed.incomplete_reason.clone(),
        );
    }
    (None, None)
}

#[cfg(feature = "distributed")]
fn distributed_request_tally_failure(
    error: &anyhow::Error,
) -> Option<(
    &aiperf_core::model::report::report_view::RequestOutcomeFailure,
    Option<&aiperf_core::model::report::aggregate_output::RunSummaryObservation>,
)> {
    if let Some(tally) = distributed_request_tally_outcome(error) {
        return Some((&tally.failure, Some(&tally.summary_observation)));
    }
    error
        .downcast_ref::<aiperf_core::model::report::report_view::RequestOutcomeFailure>()
        .or_else(|| {
            distributed_committed_source(error).and_then(|source| {
                source
                    .downcast_ref::<aiperf_core::model::report::report_view::RequestOutcomeFailure>(
                    )
            })
        })
        .map(|failure| (failure, None))
}

#[cfg(not(feature = "distributed"))]
fn emit_distributed_failure(
    sequencer: &Sequencer,
    benchmark_id: Option<String>,
    code: &'static str,
    message: String,
    report_path: Option<std::path::PathBuf>,
) -> ! {
    tracing::error!(error = %message, "distributed run failed");
    write_json_line(
        &RunTerminalV2 {
            protocol_version: PROTOCOL_V2,
            event: RunEventKindV2::RunTerminal,
            sequence: sequencer.next(),
            benchmark_id,
            outcome: RunOutcomeV2::Failed,
            success: false,
            stage: Some(if report_path.is_some() {
                FailureStageV2::Reporting
            } else {
                FailureStageV2::Execution
            }),
            report_path,
            summary_observation: None,
            errors: vec![diagnostic(code, message)],
            diagnostic_artifacts: Vec::new(),
            run_metadata: BTreeMap::new(),
        },
        1,
    );
}

/// Attach runtime-only summary facts that the serialized native report omits.
#[cfg(feature = "distributed")]
fn attach_distributed_runtime_metadata(
    terminal: &mut RunTerminalV2,
    outcome: &aiperf_engine::distributed::controller::DistributedRunOutcome,
) {
    aiperf_core::protocol::runner_v2::record_summary_metadata(
        outcome.run_origin_utc_ns,
        outcome.incomplete_reason.as_deref(),
        &mut terminal.run_metadata,
    );
}

/// Publish complete readiness for an exportable committed request-tally
/// failure. The oracle's no-results/zero-success guard withholds readiness;
/// other verdicts change the terminal outcome, not the report's existence.
#[cfg(feature = "distributed")]
fn commit_distributed_tally_ready_marker(
    results_root: &aiperf_core::fsio::results_root::PreparedResultsRoot,
    tally: &aiperf_engine::distributed::controller::DistributedRequestTallyFailure,
) -> Option<anyhow::Error> {
    if tally.readiness_published || tally.failure.skips_oracle_result_export() {
        return None;
    }
    results_root
        .commit_ready_marker(aiperf_core::fsio::results_root::ResultsReadyAttestation {
            outcome: RunOutcomeV2::Failed,
            terminal_error: Some(tally.failure.message()),
            failed_exporters: &tally.failed_exporters,
        })
        .err()
}

/// Retire an exportable tally's live alias only after complete readiness commits.
/// Zero-success exports keep both the alias and the no-results disposition.
#[cfg(feature = "distributed")]
fn retire_distributed_tally_checkpoint(
    tally: &aiperf_engine::distributed::controller::DistributedRequestTallyFailure,
) -> Option<anyhow::Error> {
    if tally.failure.skips_oracle_result_export() {
        return None;
    }
    tally
        .request_checkpoint
        .as_ref()
        .and_then(|receipt| receipt.retire().err())
}

/// Execution facts for a successfully merged distributed terminal.
#[cfg(feature = "distributed")]
fn distributed_terminal_metadata(
    run: &aiperf_core::config::model::BenchmarkRun,
    worker_group_count: u32,
    record_count: usize,
) -> BTreeMap<String, String> {
    // validate_distributed_run_shape admits only HTTP/gRPC (or implicit HTTP),
    // whose worker-group executors use real clocks. No authored dry-run clock
    // can reach this successful merged-terminal producer.
    BTreeMap::from([
        ("clock".to_owned(), "real".to_owned()),
        (
            "transport".to_owned(),
            run.cfg.transport.as_ref().map_or_else(
                || "http".to_owned(),
                |transport| transport.canonical_id().to_owned(),
            ),
        ),
        (
            "workload".to_owned(),
            DistributedRunKind::detect_run(run)
                .workload_label()
                .to_owned(),
        ),
        ("worker_groups".to_owned(), worker_group_count.to_string()),
        ("record_count".to_owned(), record_count.to_string()),
    ])
}

/// Resolve the four coordinator-owned identity fields a merged distributed
/// report cannot get from any worker group: `distribution_id`, the resolved
/// transport/workload selection, and alias-resolved `endpoint_profiles` /
/// `extensions`.
///
/// Mirrors the resolution `Coordinator::handle` runs before a single-process
/// report is finalized (`validate_selection_for_run`,
/// `validate_endpoint_profiles_v2`, `report_run_metadata`), against this
/// application's already-frozen registries rather than reopening authored
/// JSON. `native_graph_context` supplies an empty sidecar bundle: this
/// projection needs no sidecar resolution.
///
/// Also returns the union of every validated endpoint profile's configured
/// secrets (API key, sensitive header values, restored values), the same set
/// the single-process coordinator adds to its report redaction inventory.
#[cfg(feature = "distributed")]
fn resolve_distributed_report_run_metadata(
    run: &aiperf_core::config::model::BenchmarkRun,
    application: &Application,
) -> anyhow::Result<(
    aiperf_core::model::report::report_output::ReportRunMetadata,
    aiperf_core::model::exchange::redact::SecretValues,
)> {
    let selection = application
        .product_registry()
        .validate_selection_for_run(run)?;
    let endpoint_profiles =
        validate_endpoint_profiles_v2(run, application.product_registry().endpoints())?;
    let profile_secret_values = endpoint_profiles.iter().fold(
        aiperf_core::model::exchange::redact::SecretValues::default(),
        |secrets, profile| secrets.union(&profile.config.secret_values()),
    );
    let context = application.native_graph_context(endpoint_profiles)?;
    let run_metadata = context.report_run_metadata(
        application.distribution_id(),
        selection.transport_id(),
        selection.workload_id(),
    )?;
    Ok((run_metadata, profile_secret_values))
}

/// Admit a resolved parent-side run through static and direct-wire validation.
///
/// Profile execution and config validation/expansion use this single pair.
/// Call inside the caller's substitution secret scope. Warning presentation is
/// caller-owned so quiet previews do not acquire profile-only side effects.
pub(crate) fn admit_run_request(
    application: &Application,
    request: &RunRequestV2,
) -> anyhow::Result<()> {
    application
        .validate_run_static(&request.run, RunRole::InitialPython)
        .context("static validation of the resolved run")?;
    aiperf_core::protocol::runner_v2::validate_run_request_v2(request)
        .context("validate the resolved run against the direct wire contract")
}

/// Compose this process's application with the native-first accuracy evaluator,
/// so in-tree benchmarks (GSM8K, MMLU, etc.) grade entirely in-process without
/// a supervised Python worker.
///
/// The distribution identity is deferred: composition and static validation
/// never read it, so they never hash the executable image. Execution entry
/// points call [`resolve_distribution_id_or_exit`] before doing any work.
pub(crate) fn compose_stock_application() -> Application {
    match try_compose_stock_application() {
        Ok(application) => application,
        Err(error) => {
            tracing::error!(
                error = format!("{error:#}"),
                "failed to compose executing aiperf image"
            );
            std::process::exit(2);
        }
    }
}

/// Compose for callers that report startup failures through the CLI error path
/// instead of exiting inside composition. `profile --show-env` uses it so a
/// composition failure keeps its scrubbed diagnostic and exits 1.
pub(crate) fn try_compose_stock_application() -> anyhow::Result<Application> {
    Application::new(
        DistributionIdentity::current_image(),
        &crate::host::accuracy_native::NativeAIPerfRegistryFactory,
        aiperf_engine::runtime::execution_factories::native_execution_factories(),
        std::sync::Arc::new(
            aiperf_workloads::input::graph_input::BuiltinRunnerGraphInputAdapterResolver::new(),
        ),
        std::sync::Arc::new(
            aiperf_workloads::input::dataset_input::BuiltinRunnerDatasetInputAdapterResolver::new(),
        ),
        std::sync::Arc::new(
            aiperf_core::protocol::sidecar_input::BuiltinRunnerSidecarInputAdapterResolver::new(),
        ),
    )
}

/// Resolve this process's executable identity before execution begins.
///
/// Composition defers the identity so validation-only paths never hash the
/// image; an execution entry point resolves it here so a process that cannot
/// identify itself exits 2 before doing any work, as it always has.
fn resolve_distribution_id_or_exit(application: &Application) {
    if let Err(error) = application.resolve_distribution_id() {
        tracing::error!(error = %error, "failed to identify executing aiperf image");
        std::process::exit(2);
    }
}

/// Select a direct terminal envelope before a shutdown signal can become observable.
fn direct_terminalization_guard<'a>(
    sequencer: &Sequencer,
    cancellation: &'a DirectCancellation,
    operation: OperationV2,
    benchmark_id: Option<String>,
) -> std::sync::MutexGuard<'a, ()> {
    let terminalization = cancellation.terminalization_guard();
    if cancellation.is_cancelled() {
        write_v2_cancellation(sequencer, operation, benchmark_id, cancellation.exit_code());
    }
    terminalization
}

/// Shared tail arguments for the direct execute-v2 entry paths: the
/// process-side handles, any pipelined stdin bytes, and the run's optional
/// cache archive and owned-tree anchor.
struct DirectRunArgs<'a> {
    application: &'a Application,
    cancellation: &'a DirectCancellation,
    stdin_leftover: Vec<u8>,
    dataset_cache_archive: Option<&'a std::path::Path>,
    owned_tree_anchor: Option<aiperf_core::host_probe::process_memory::ProcessMemoryScope>,
}

/// Drive one already strict-decoded direct request.
///
/// `Validate` is synchronous, one-shot, and has no control lifecycle.
/// `Execute` spawns the duplex session (`run_v2_direct_execute`):
/// event-writer thread over stdout, control-reader thread over the remaining
/// stdin bytes (`stdin_leftover`, anything already read past the request
/// frame's newline).
fn run_v2_direct(
    sequencer: &Arc<Sequencer>,
    request: RunRequestV2,
    operation: OperationV2,
    args: DirectRunArgs<'_>,
) -> ! {
    let DirectRunArgs {
        application,
        cancellation,
        stdin_leftover,
        dataset_cache_archive,
        owned_tree_anchor,
    } = args;
    let benchmark_id = Some(request.run.benchmark_id.clone());
    let distribution_id = application.distribution_id().to_owned();
    let envelope = EnvelopeV2 {
        protocol_version: request.protocol_version,
        operation,
        run: request.run,
    };
    match operation {
        OperationV2::Validate => {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                // Validate has no duplex stdout session to feed a live
                // publisher from.
                application.handle_v2(envelope, sequencer, None)
            }));
            // The signal owner changes its cooperative source under this same
            // gate. Once a terminal result exists, select exactly one
            // terminal outcome before a shutdown signal becomes observable
            // to the direct protocol.
            let _terminalization = direct_terminalization_guard(
                sequencer,
                cancellation,
                operation,
                benchmark_id.clone(),
            );
            match result {
                Ok(result) => write_json_line(&result.response, result.exit_code),
                Err(payload) => write_v2_internal_panic(
                    sequencer,
                    operation,
                    distribution_id,
                    benchmark_id,
                    panic_payload_message(payload.as_ref()),
                ),
            }
        }
        OperationV2::Execute => run_v2_direct_execute(
            sequencer,
            envelope,
            benchmark_id,
            DirectRunArgs {
                application,
                cancellation,
                stdin_leftover,
                dataset_cache_archive,
                owned_tree_anchor,
            },
        ),
    }
}

/// Emit `aiperf_workloads::resolve::options::config::env::SSL_VERIFY_DISABLED_WARNING` when
/// `run` disables endpoint TLS certificate verification. Called where the
/// engine takes ownership of the typed run (single-process execute and the
/// distributed controller), so every launch path (local, SLURM, distributed,
/// Kubernetes) warns exactly once; the local `profile` parent forwards this
/// stderr. Standalone `chat` emits the same constant for its own session.
fn warn_if_ssl_verify_disabled(run: &aiperf_core::config::model::BenchmarkRun) {
    if is_ssl_verify_disabled(run) {
        tracing::warn!(
            "{}",
            aiperf_workloads::resolve::options::config::env::SSL_VERIFY_DISABLED_WARNING
        );
    }
}

/// Whether the typed run disables endpoint TLS certificate verification.
fn is_ssl_verify_disabled(run: &aiperf_core::config::model::BenchmarkRun) -> bool {
    run.cfg
        .endpoint
        .as_ref()
        .is_some_and(|endpoint| !endpoint.ssl_verify)
}

/// Test-only override for [`event_writer::EVENT_WRITE_DEADLINE`], read once
/// per process at writer-spawn time via `AIPERF_TEST_EVENT_WRITE_DEADLINE_MS`
/// (milliseconds). This exists solely so the `protocol_v2_duplex` integration
/// suite can force a fast, deterministic deadline trip against a genuinely
/// stalled stdout pipe without waiting out the real 5-second production
/// deadline. Unset, empty, or unparseable always falls back to the real
/// [`event_writer::EVENT_WRITE_DEADLINE`] constant — production behavior is
/// unchanged.
fn event_write_deadline() -> Duration {
    std::env::var("AIPERF_TEST_EVENT_WRITE_DEADLINE_MS")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .map(Duration::from_millis)
        .unwrap_or(event_writer::EVENT_WRITE_DEADLINE)
}

/// The run's live GPU telemetry switch: available when GPU telemetry is
/// collected, and on from the start when
/// [`BenchmarkRun::is_gpu_telemetry_live_from_start`](aiperf_core::config::model::BenchmarkRun::is_gpu_telemetry_live_from_start).
fn live_gpu_telemetry_switch(
    run: &aiperf_core::config::model::BenchmarkRun,
) -> Arc<LiveGpuTelemetry> {
    let is_collected = run
        .cfg
        .gpu_telemetry
        .as_ref()
        .is_some_and(|policy| policy.enabled);
    LiveGpuTelemetry::new(
        is_collected,
        is_collected && run.is_gpu_telemetry_live_from_start(),
    )
}

/// Drive the Execute operation's duplex session: spawn the event-writer and
/// control-reader threads, emit `run_started`, run the benchmark to
/// completion on this thread, then route the terminal envelope through the
/// event writer's reserved terminal slot instead of a direct stdout write.
///
/// stdout is owned exclusively by the event-writer thread from the moment it
/// is spawned: every terminal/failure construction below is handed to
/// `events.finish` rather than written directly, so no other code path can
/// interleave bytes onto the same pipe.
fn run_v2_direct_execute(
    sequencer: &Arc<Sequencer>,
    envelope: EnvelopeV2,
    benchmark_id: Option<String>,
    args: DirectRunArgs<'_>,
) -> ! {
    let DirectRunArgs {
        application,
        cancellation,
        stdin_leftover,
        dataset_cache_archive,
        owned_tree_anchor,
    } = args;
    warn_if_ssl_verify_disabled(&envelope.run);
    // Start the resolved encoding's one-time table build now, on a second core,
    // so it overlaps the rest of startup instead of blocking dataset
    // preparation. A built-in encoding is built once per process behind a
    // `LazyLock`; the load path either finds it published here or waits on the
    // same lock, so this changes when the work happens and never what it
    // produces. Joined after the run below.
    //
    // `dispatch` already started the same encoding's build before the request
    // was read. On that path this call either finds the table published or
    // waits on the build already in progress: on a machine with at least
    // `PREWARM_MIN_CORES` usable cores it still spawns a thread that waits on
    // the same lock and is joined below, and on a smaller one it is a no-op. It
    // is retained for the flagless path — a direct or test invocation of this
    // mode — where the decoded request is the first place the resolved name
    // appears.
    let prewarm_name =
        aiperf_workloads::input::execution_input::resolved_tokenizer_name(&envelope.run).ok();
    let tokenizer_prewarm =
        aiperf_engine::kernel::preparation::prewarm_builtin_tokenizer(prewarm_name.as_deref());
    // The writer thread's `Clock` parameter is unused (see `event_writer`'s
    // doc comment: `EVENT_WRITE_DEADLINE` is a real I/O deadline enforced
    // with real wall-clock `recv_timeout`, not a simulated measurement), so
    // any concrete `Clock` satisfies its bound; `event_writer`'s own tests
    // use `SimClock` for exactly this reason.
    let (events, writer_join) = event_writer::spawn(
        io::stdout(),
        aiperf_core::clock::SimClock::new(),
        event_write_deadline(),
    );

    // `ControlAuthority` and `DirectCancellation` share exactly one
    // `RunCancellation`: a `cancel` control command, the first forwarded
    // SIGINT/SIGTERM, and a frontend EOF all drive the same cooperative
    // source `application.handle_v2` already observes.
    let live_gpu_telemetry = live_gpu_telemetry_switch(&envelope.run);
    // One census request cell shared by the control authority and the live
    // publisher. The cell is created unarmed; the graph phase runtime arms it
    // when it installs the census observer, and the authority rejects the
    // command on an unarmed cell, so no workload can accept a census that
    // nothing would observe.
    let memory_census_trigger =
        Arc::new(aiperf_workloads::scheduling::memory_inventory::MemoryCensusTrigger::default());
    let authority = ControlAuthority::new(cancellation.source(), live_gpu_telemetry.clone())
        .with_memory_census_trigger(memory_census_trigger.clone());

    // `run_started` must be the first stdout event, full stop. Build and
    // enqueue it on this thread, synchronously, *before* the control-reader
    // thread is spawned below: `stdin_leftover` can already hold a complete
    // pipelined `ControlV2` frame (a frontend that writes the request and an
    // immediate `cancel` back to back, as this suite's own duplex tests do),
    // in which case the control-reader thread would need no I/O wait at all
    // and could otherwise win the race to `events.enqueue_reliable` for its
    // own `control_result` -- the writer delivers reliable events in raw
    // channel-arrival order, not sequence-sorted order, so that race would
    // both violate the run_started-is-first invariant and desync the
    // sequence numbering the frontend relies on.
    let started = |sequence| {
        RunEventV2::RunStarted(RunStartedV2 {
            protocol_version: PROTOCOL_V2,
            event: RunEventKindV2::RunStarted,
            sequence,
            benchmark_id: benchmark_id.clone().unwrap_or_default(),
            started_at_ns: wall_clock_now_ns(),
        })
    };
    if let Err(writer_outcome) = events.enqueue_reliable_with(sequencer, started) {
        // The writer thread already stopped accepting reliable input before
        // the run even started (e.g. an immediate stdout I/O failure).
        // Nothing further can be written without risking a second writer on
        // the same pipe; fail closed.
        tracing::error!(?writer_outcome, "failed to enqueue run_started event");
        std::process::exit(2);
    }

    let control_reader_benchmark_id = benchmark_id.clone().unwrap_or_default();
    let control_reader = BufReader::new(io::Cursor::new(stdin_leftover).chain(io::stdin()));
    let control_join = control_reader::spawn(
        control_reader,
        authority.clone(),
        events.clone(),
        Arc::clone(sequencer),
        control_reader_benchmark_id,
    );
    let control_failed = watch_control_reader(control_join, cancellation.source());

    // This session's live-publisher identity: the same `events` handle and
    // process-wide `Arc<Sequencer>` already spawned/shared above, so
    // `metrics_snapshot` frames interleave correctly with `run_started`/
    // `control_result`/`run_terminal` on the one shared sequence counter. It
    // also carries this session's validated native-parent anchor, or `None`
    // when the argv token was absent or refused — the census then falls back to
    // the current process and claims no owned tree.
    let live_publisher = LivePublisherInputs {
        events: events.clone(),
        sequencer: Arc::clone(sequencer),
        live_gpu_telemetry: live_gpu_telemetry.clone(),
        owned_tree: owned_tree_anchor,
        memory_census_trigger: Some(memory_census_trigger),
        defer_complete_readiness_to_caller: true,
        complete_readiness: std::sync::Arc::new(std::sync::OnceLock::new()),
    };
    // Validate the `generated_agent` profile and build its startup artifacts
    // before any endpoint side effect. A profile that fails to read, parse or
    // resolve must be refused without having reset the endpoint's cache on its
    // way there; nothing is published until the reset has succeeded.
    let startup_artifacts =
        match crate::generated_agent_plan::prepare_startup_artifacts(&envelope.run, 1) {
            Ok(artifacts) => artifacts,
            Err(error) => {
                let (terminal, exit_code) = build_v2_terminal_failure(
                    sequencer,
                    benchmark_id,
                    FailureStageV2::Preparation,
                    "generated_agent_plan_artifacts_failed",
                    format!(
                        "preparing the generated_agent plan artifacts before sending: {error:#}"
                    ),
                    1,
                );
                finish_direct_execute(&events, sequencer, writer_join, terminal, exit_code);
            }
        };
    if let Err(error) = run_single_process_reset_kv_cache(&envelope.run) {
        let (mut terminal, exit_code) = build_v2_terminal_failure(
            sequencer,
            benchmark_id,
            FailureStageV2::Preparation,
            "reset_kv_cache_failed",
            format!("executing endpoint.reset_kv_cache before workload preparation: {error:#}"),
            1,
        );
        let _terminalization = cancellation.terminalization_guard();
        authority.begin_terminal();
        let exit_code = apply_control_failure(&mut terminal, exit_code, &control_failed);
        finish_direct_execute(&events, sequencer, writer_join, terminal, exit_code);
    }
    // `generated_agent` runs publish the profile plan summary and its context
    // before any request is sent; every other source is untouched.
    let published = match startup_artifacts {
        Some(artifacts) => artifacts.publish(),
        None => Ok(()),
    };
    if let Err(error) = published {
        let (terminal, exit_code) = build_v2_terminal_failure(
            sequencer,
            benchmark_id,
            FailureStageV2::Preparation,
            "generated_agent_plan_artifacts_failed",
            format!("writing the generated_agent plan artifacts before sending: {error:#}"),
            1,
        );
        finish_direct_execute(&events, sequencer, writer_join, terminal, exit_code);
    }
    let complete_readiness = live_publisher.complete_readiness.clone();
    // Without an adopted private disposition ledger this is exactly the
    // execution call; with one, scheduled phases attach to it and its bounded
    // close never changes this result.
    let result = crate::disposition_ledger::run_with_engine_ledger(|| {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(
            || match dataset_cache_archive {
                Some(archive_path) => application.handle_v2_with_restored_dataset(
                    envelope,
                    archive_path,
                    sequencer,
                    Some(live_publisher),
                ),
                None => application.handle_v2(envelope, sequencer, Some(live_publisher)),
            },
        ))
    });
    // The prewarm thread only publishes a process-wide `LazyLock` and exits, so
    // by now it is long finished; joining keeps it from outliving a run that
    // ended early.
    if let Some(handle) = tokenizer_prewarm {
        let _ = handle.join();
    }

    // Mirrors `direct_terminalization_guard`'s serialization against the
    // signal owner, but a duplex Execute run must never fall through to
    // `write_v2_cancellation`'s direct `write_json_line` -- stdout belongs to
    // the event-writer thread now, so cancellation observed under this gate
    // is built and handed to `events.finish` like every other outcome below.
    let _terminalization = cancellation.terminalization_guard();
    authority.begin_terminal();
    let (mut terminal, mut exit_code) = {
        match result {
            Ok(result) => match result.response {
                ResponseV2::Terminal(terminal) => (*terminal, result.exit_code),
                ResponseV2::Validation(_) => {
                    execute_validation_breach_terminal(sequencer, benchmark_id)
                }
            },
            Err(payload) => execute_panic_terminal(
                sequencer,
                benchmark_id,
                &panic_payload_message(payload.as_ref()),
            ),
        }
    };

    // Cancellation disposition was frozen with the authoritative report.
    // Only the signal-specific exit identity is supplied at this fence.
    if terminal.outcome == RunOutcomeV2::Cancelled {
        exit_code = cancellation.exit_code();
    }
    let deferred_complete_readiness =
        terminal.outcome == RunOutcomeV2::Succeeded && terminal.report_path.is_some();
    exit_code = apply_control_failure(&mut terminal, exit_code, &control_failed);
    if deferred_complete_readiness {
        // Only the coordinator can delegate complete readiness, and only its
        // pinned root is eligible. A worker partition (including solo-debug)
        // sets `caller_owns = false`, so it never reaches a marker write.
        let published = commit_deferred_terminal_marker(&complete_readiness, &terminal);
        match published {
            Some(Ok(Some(diagnostic))) => terminal.errors.push(diagnostic),
            Some(Ok(None)) | None => {}
            Some(Err(error)) => {
                terminal.outcome = RunOutcomeV2::Failed;
                terminal.success = false;
                terminal.stage = Some(FailureStageV2::Reporting);
                terminal.errors.push(diagnostic(
                    "results_ready_marker_failed",
                    format!("complete results marker publication failed: {error:#}"),
                ));
                if exit_code == 0 {
                    exit_code = 1;
                }
            }
        }
    }
    finish_direct_execute(&events, sequencer, writer_join, terminal, exit_code);
}

/// Hands a single-process execution's terminal frame to the writer, waits for
/// the writer thread and exits.
///
/// Only the shared tail: the caller decides beforehand whether the terminal
/// is serialized against the signal owner and whether control refusal relabels
/// it, because those differ between a preparation failure and a run outcome.
fn finish_direct_execute(
    events: &event_writer::EventWriterHandle,
    sequencer: &Sequencer,
    writer_join: std::thread::JoinHandle<event_writer::WriterOutcome>,
    terminal: RunTerminalV2,
    exit_code: i32,
) -> ! {
    let exit_code = match events.finish(sequencer, terminal) {
        event_writer::WriterOutcome::Completed => exit_code,
        // A stalled write means the terminal frame's delivery could not be
        // confirmed; report the failure via exit code alone rather than risk a
        // second, possibly interleaved, write trial.
        event_writer::WriterOutcome::Timeout | event_writer::WriterOutcome::Io(_) => 2,
    };
    // `events.finish` already waited for the writer thread's terminal ack;
    // this bounds the small remaining window before it actually returns
    // (shutting down its I/O actor) without risking a hang, since the writer
    // thread is guaranteed idle by the time `finish` acked.
    let _ = writer_join.join();
    std::process::exit(exit_code);
}

/// Serializes control refusal with the terminal cutoff. Input arriving after
/// this cutoff cannot retroactively relabel an already committed terminal.
#[derive(Default)]
struct ControlFailureState {
    failed: bool,
    terminal_started: bool,
}

/// Observe control refusal without exiting from a background thread. Cancellation
/// lets the execution owner flush records/exporters before it emits its terminal.
fn watch_control_reader(
    join: std::thread::JoinHandle<control_reader::ControlReaderOutcome>,
    cancellation: aiperf_core::clock::cancellation::RunCancellation,
) -> Arc<std::sync::Mutex<ControlFailureState>> {
    let state = Arc::new(std::sync::Mutex::new(ControlFailureState::default()));
    let watched = Arc::clone(&state);
    std::thread::spawn(move || {
        let rejected = !matches!(join.join(), Ok(control_reader::ControlReaderOutcome::Eof));
        let mut state = watched
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.terminal_started {
            return;
        }
        if rejected {
            // Never echo unadmitted control bytes or synthesize a command_id.
            tracing::error!(
                "control channel rejected; cancelling before protocol failure terminal"
            );
            state.failed = true;
        }
        cancellation.cancel();
    });
    state
}

fn apply_control_failure(
    terminal: &mut RunTerminalV2,
    exit_code: i32,
    state: &std::sync::Mutex<ControlFailureState>,
) -> i32 {
    let mut state = state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    state.terminal_started = true;
    if !state.failed {
        return exit_code;
    }
    terminal.success = false;
    terminal.outcome = RunOutcomeV2::Failed;
    terminal.stage = Some(FailureStageV2::Protocol);
    terminal.errors.push(diagnostic(
        "invalid_control",
        "control channel rejected; execution cooperatively stopped".to_owned(),
    ));
    2
}

/// Run the controller-owned reset hook for one single-process execution.
///
/// Distributed requests leave this path before [`run_v2_direct_execute`] and
/// execute their one reset on the distributed controller. Keeping the local
/// lifecycle here gives direct protocol callers and the public `profile`
/// command the same pre-workload guarantee without teaching worker processes
/// to perform an endpoint-global mutation.
fn run_single_process_reset_kv_cache(
    run: &aiperf_core::config::model::BenchmarkRun,
) -> anyhow::Result<()> {
    let Some(endpoint) = run.cfg.endpoint.as_ref() else {
        return Ok(());
    };
    if endpoint.reset_kv_cache.is_none() {
        return Ok(());
    }
    let endpoint_profile =
        serde_json::to_value(endpoint).context("serializing typed endpoint control profile")?;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("building endpoint reset runtime")?;
    let local = tokio::task::LocalSet::new();
    local.block_on(&runtime, async move {
        // Resolve signing credentials before the hook's first request: the
        // engine's startup preflight has not run yet, and the hook's
        // retryable transport class would otherwise spend the 60 s retry
        // budget on an unresolvable-credential failure.
        preflight_control_hook_sigv4(run)
            .await
            .context("resolving AWS credentials for endpoint.reset_kv_cache")?;
        let clock: Rc<dyn Clock> = RealClock::from_anchor(RealClockAnchor::now());
        let provider = NativeEndpointControlHttpProviderFactory::default()
            .prepare(clock.clone(), EndpointControlClientPolicy::default());
        let hooks = prepare_endpoint_control_hooks_from_profile_value(
            clock,
            provider.as_ref(),
            &endpoint_profile,
        )
        .context("preparing endpoint.reset_kv_cache")?;
        let reset = hooks
            .reset_kv_cache
            .as_ref()
            .context("endpoint.reset_kv_cache was configured but not prepared")?;
        run_reset_kv_cache(reset)
            .await
            .context("executing endpoint.reset_kv_cache")?;
        Ok(())
    })
}

/// Wall-clock epoch nanoseconds for a wire timestamp field. `RunStartedV2`
/// reports when this process observed the run starting, not a simulated
/// measurement, so it reads real wall-clock time directly rather than
/// through the injected `Clock`.
fn wall_clock_now_ns() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos() as i64)
        .unwrap_or(0)
}

#[cfg(feature = "distributed")]
fn run_v2_with_source_overrides(
    sequencer: &Sequencer,
    run: aiperf_core::config::model::BenchmarkRun,
    source_overrides: aiperf_workloads::input::prepared_source::PreparedSourceOverrides,
    operation: OperationV2,
    application: &Application,
    before_exit: impl FnOnce(i32, bool),
) -> ! {
    let distribution_id = application.distribution_id().to_owned();
    let benchmark_id = Some(run.benchmark_id.clone());
    let envelope = EnvelopeV2 {
        protocol_version: PROTOCOL_V2,
        operation,
        run,
    };
    let result = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        application.handle_v2_with_source_overrides(envelope, source_overrides, sequencer)
    })) {
        Ok(result) => result,
        Err(payload) => {
            before_exit(INTERNAL_PANIC_EXIT_CODE, false);
            write_v2_internal_panic(
                sequencer,
                operation,
                distribution_id,
                benchmark_id,
                panic_payload_message(payload.as_ref()),
            )
        }
    };
    // A signal-aware worker callback can exit before its normal protocol write.
    // Keep an explicit, bounded diagnostic probe for trusted local fault tests;
    // this must not change the result, finalization receipt, or process exit.
    #[cfg(debug_assertions)]
    if aiperf_core::env::read_raw_os("AIPERF_E2E_FAULTS").as_deref()
        == Some(std::ffi::OsStr::new("1"))
        && let ResponseV2::Terminal(terminal) = &result.response
    {
        for diagnostic in terminal.errors.iter().take(8) {
            let message: String = redact_diagnostic(&diagnostic.message)
                .chars()
                .take(4096)
                .collect();
            tracing::error!(
                exit_code = result.exit_code,
                error_code = %diagnostic.code,
                diagnostic = %message,
                omitted_diagnostics = terminal.errors.len().saturating_sub(8),
                "trusted-test worker terminal diagnostic before exit callback"
            );
        }
    }
    let interruption_only = matches!(&result.response, ResponseV2::Terminal(terminal)
        if worker_has_only_interruption_diagnostics(terminal.errors.iter().map(|error| error.code.as_str())));
    before_exit(result.exit_code, interruption_only);
    write_json_line(&result.response, result.exit_code);
}

#[cfg(feature = "distributed")]
fn worker_has_only_interruption_diagnostics<'a>(codes: impl Iterator<Item = &'a str>) -> bool {
    let mut codes = codes.peekable();
    codes.peek().is_some() && codes.all(|code| matches!(code, "worker_interrupted" | "cancelled"))
}

#[cfg(all(test, feature = "distributed"))]
#[test]
fn worker_interruption_does_not_supersede_real_terminal_failures() {
    assert!(!worker_has_only_interruption_diagnostics([].into_iter()));
    assert!(worker_has_only_interruption_diagnostics(
        ["worker_interrupted"].into_iter()
    ));
    assert!(worker_has_only_interruption_diagnostics(
        ["cancelled"].into_iter()
    ));
    for failure in [
        "execution_failed",
        "export_failed",
        "reporting_failed",
        "results_ready_marker_failed",
    ] {
        assert!(!worker_has_only_interruption_diagnostics(
            ["worker_interrupted", failure].into_iter()
        ));
        assert!(!worker_has_only_interruption_diagnostics(
            [failure, "cancelled"].into_iter()
        ));
    }
}

fn panic_payload_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_owned()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "aiperf execution panicked with a non-string payload".to_owned()
    }
}

fn write_v2_internal_panic(
    sequencer: &Sequencer,
    operation: OperationV2,
    distribution_id: String,
    benchmark_id: Option<String>,
    message: String,
) -> ! {
    let message = format!("aiperf internal panic: {message}");
    match operation {
        OperationV2::Validate => write_json_line(
            &RunValidationV2 {
                protocol_version: PROTOCOL_V2,
                event: "run_validation",
                benchmark_id,
                success: false,
                completeness: ValidationCompletenessV2::Static,
                deferred_checks: Vec::new(),
                errors: vec![diagnostic("internal_panic", message)],
            },
            INTERNAL_PANIC_EXIT_CODE,
        ),
        OperationV2::Execute => write_v2_terminal_failure(
            sequencer,
            distribution_id,
            benchmark_id,
            FailureStageV2::Execution,
            "internal_panic",
            message,
            INTERNAL_PANIC_EXIT_CODE,
        ),
    }
}

fn write_v2_protocol_failure(
    sequencer: &Sequencer,
    operation: Option<OperationV2>,
    distribution_id: String,
    benchmark_id: Option<String>,
    code: &str,
    message: String,
) -> ! {
    match operation {
        Some(OperationV2::Validate) => write_json_line(
            &RunValidationV2 {
                protocol_version: PROTOCOL_V2,
                event: "run_validation",
                benchmark_id,
                success: false,
                completeness: ValidationCompletenessV2::Static,
                deferred_checks: Vec::new(),
                errors: vec![diagnostic(code, message)],
            },
            2,
        ),
        Some(OperationV2::Execute) | None => write_v2_terminal_failure(
            sequencer,
            distribution_id,
            benchmark_id,
            FailureStageV2::Protocol,
            code,
            message,
            2,
        ),
    }
}

/// Emit cancellation before report preparation. Validation retains its failure
/// status; execution uses the operator's signal-specific cancellation status.
fn write_v2_cancellation(
    sequencer: &Sequencer,
    operation: OperationV2,
    benchmark_id: Option<String>,
    exit_code: i32,
) -> ! {
    match operation {
        OperationV2::Validate => write_json_line(
            &RunValidationV2 {
                protocol_version: PROTOCOL_V2,
                event: "run_validation",
                benchmark_id,
                success: false,
                completeness: ValidationCompletenessV2::Static,
                deferred_checks: Vec::new(),
                errors: vec![diagnostic(
                    "cancelled",
                    "direct engine cancelled".to_owned(),
                )],
            },
            1,
        ),
        OperationV2::Execute => {
            // Every caller is a pre-execution cancellation check: the run was
            // stopped before any work was dispatched, so no report or summary
            // exists. Mark it for the public parent's no-results guard, which
            // cannot infer zero records from an absent summary; without the
            // marker the parent would keep the forwarded signal's 130 instead
            // of the oracle's reporting failure's 1.
            let (mut terminal, exit_code) = build_v2_terminal_failure(
                sequencer,
                benchmark_id,
                FailureStageV2::Execution,
                "cancelled",
                "direct engine cancelled".to_owned(),
                exit_code,
            );
            terminal.run_metadata.insert(
                aiperf_core::protocol::runner_v2::NO_PROFILE_RESULTS_METADATA.to_owned(),
                "true".to_owned(),
            );
            write_json_line(&terminal, exit_code)
        }
    }
}

/// Emit a normal validation failure for a run that strict-decoded correctly
/// but was refused before any controller or preparation effect.
fn write_v2_static_validation_failure(
    sequencer: &Sequencer,
    operation: OperationV2,
    distribution_id: String,
    benchmark_id: Option<String>,
    message: String,
) -> ! {
    match operation {
        OperationV2::Validate => write_json_line(
            &RunValidationV2 {
                protocol_version: PROTOCOL_V2,
                event: "run_validation",
                benchmark_id,
                success: false,
                completeness: ValidationCompletenessV2::Static,
                deferred_checks: Vec::new(),
                errors: vec![diagnostic("invalid_run", message)],
            },
            1,
        ),
        OperationV2::Execute => write_v2_terminal_failure(
            sequencer,
            distribution_id,
            benchmark_id,
            FailureStageV2::Validation,
            "invalid_run",
            message,
            1,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn write_v2_terminal_failure(
    sequencer: &Sequencer,
    _distribution_id: String,
    benchmark_id: Option<String>,
    stage: FailureStageV2,
    code: &str,
    message: String,
    exit_code: i32,
) -> ! {
    let (terminal, exit_code) =
        build_v2_terminal_failure(sequencer, benchmark_id, stage, code, message, exit_code);
    write_json_line(&terminal, exit_code)
}

/// Build a `run_terminal` failure envelope without writing or exiting.
///
/// Shared by [`write_v2_terminal_failure`] (writes it directly, for every
/// pre-Execute-duplex failure path, where stdout is still this thread's to
/// use) and `run_v2_direct_execute`'s Execute duplex path (hands it to the
/// event writer's reserved terminal slot instead, since stdout belongs to
/// that thread once it is spawned).
fn build_v2_terminal_failure(
    sequencer: &Sequencer,
    benchmark_id: Option<String>,
    stage: FailureStageV2,
    code: &str,
    message: String,
    exit_code: i32,
) -> (RunTerminalV2, i32) {
    build_v2_terminal_failure_diagnostic(
        sequencer,
        benchmark_id,
        stage,
        diagnostic(code, message),
        exit_code,
    )
}

/// The failed terminal for an Execute request the engine answered with a
/// Validation response. That is an engine contract breach, so the run fails
/// closed with a terminal instead of exiting without one. Its exit is the
/// ordinary execution-failure exit (1) the parent derives for a failed,
/// non-protocol, non-panic terminal.
fn execute_validation_breach_terminal(
    sequencer: &Sequencer,
    benchmark_id: Option<String>,
) -> (RunTerminalV2, i32) {
    build_v2_terminal_failure(
        sequencer,
        benchmark_id,
        FailureStageV2::Execution,
        "internal_error",
        "aiperf internal error: the Execute operation returned a Validation response \
         instead of a Terminal response"
            .to_owned(),
        1,
    )
}

/// The failed terminal for a panic caught around the Execute operation. An
/// `internal_panic` diagnostic pairs with [`INTERNAL_PANIC_EXIT_CODE`], the
/// exit the parent derives for it.
fn execute_panic_terminal(
    sequencer: &Sequencer,
    benchmark_id: Option<String>,
    panic_message: &str,
) -> (RunTerminalV2, i32) {
    build_v2_terminal_failure(
        sequencer,
        benchmark_id,
        FailureStageV2::Execution,
        "internal_panic",
        format!("aiperf internal panic: {panic_message}"),
        INTERNAL_PANIC_EXIT_CODE,
    )
}

fn build_v2_terminal_failure_diagnostic(
    sequencer: &Sequencer,
    benchmark_id: Option<String>,
    stage: FailureStageV2,
    diagnostic: DiagnosticV2,
    exit_code: i32,
) -> (RunTerminalV2, i32) {
    let outcome = if diagnostic.code == "cancelled" {
        // A cancelled terminal is paired with the forwarding runner's signal
        // identity, not with a failure code: the parent accepts only `130`
        // (SIGINT) or `143` (SIGTERM) for a cancelled run. Keep the caller's
        // signal code and refuse any other pairing here, rather than publishing
        // a terminal the parent will discard.
        debug_assert!(
            exit_code == 130 || exit_code == 143,
            "a cancelled terminal carries a signal exit identity, got {exit_code}"
        );
        RunOutcomeV2::Cancelled
    } else {
        RunOutcomeV2::Failed
    };
    (
        RunTerminalV2 {
            protocol_version: PROTOCOL_V2,
            event: RunEventKindV2::RunTerminal,
            sequence: sequencer.next(),
            benchmark_id,
            outcome,
            success: false,
            report_path: None,
            summary_observation: None,
            stage: Some(stage),
            errors: vec![diagnostic],
            diagnostic_artifacts: Vec::new(),
            run_metadata: BTreeMap::new(),
        },
        exit_code,
    )
}

fn diagnostic(code: &str, message: String) -> DiagnosticV2 {
    DiagnosticV2 {
        code: code.to_owned(),
        message: redact_diagnostic(message),
        path: None,
    }
}

fn write_json_line(value: &impl serde::Serialize, exit_code: i32) -> ! {
    let mut stdout = io::stdout().lock();
    if serde_json::to_writer(&mut stdout, value).is_err()
        || stdout.write_all(b"\n").is_err()
        || stdout.flush().is_err()
    {
        std::process::exit(2);
    }
    std::process::exit(exit_code);
}

#[cfg(test)]
mod tests {
    /// The exit a failed Execute terminal carries is the exit the parent
    /// derives from that terminal, so `validate_native_terminal_exit` accepts it.
    fn assert_parent_agrees(terminal: &super::RunTerminalV2, exit_code: i32) {
        let event = serde_json::to_value(terminal).expect("terminal serializes");
        let outcome = event["outcome"].as_str().expect("terminal outcome");
        let success = event["success"].as_bool().expect("terminal success");
        let expected = crate::profile::native_terminal_expected_exit_code(outcome, success, &event)
            .expect("parent derives an expected exit");
        assert_eq!(exit_code, expected, "{event}");
    }

    #[test]
    fn validation_breach_terminal_exit_matches_the_parent_derivation() {
        let (terminal, exit_code) = super::execute_validation_breach_terminal(
            &aiperf_engine::kernel::event_writer::Sequencer::new(),
            Some("bm-1".to_owned()),
        );
        assert_eq!(exit_code, 1);
        assert_parent_agrees(&terminal, exit_code);
    }

    #[cfg(feature = "distributed")]
    #[test]
    fn controller_panic_terminal_exit_matches_the_parent_derivation() {
        let (terminal, exit_code) = super::controller_panic_terminal(
            &aiperf_engine::kernel::event_writer::Sequencer::new(),
            Some("bm-1".to_owned()),
            "boom".to_owned(),
        );
        assert_eq!(exit_code, super::INTERNAL_PANIC_EXIT_CODE);
        assert_parent_agrees(&terminal, exit_code);
    }

    #[test]
    fn execute_panic_terminal_exit_matches_the_parent_derivation() {
        let (terminal, exit_code) = super::execute_panic_terminal(
            &aiperf_engine::kernel::event_writer::Sequencer::new(),
            Some("bm-1".to_owned()),
            "boom",
        );
        assert_eq!(exit_code, super::INTERNAL_PANIC_EXIT_CODE);
        assert_parent_agrees(&terminal, exit_code);
    }

    use std::io::{self, ErrorKind, Read};
    #[cfg(feature = "distributed")]
    use std::path::Path;

    #[cfg(target_os = "linux")]
    use super::owned_tree_anchor_token;
    use super::{
        DATASET_CACHE_ARCHIVE_FLAG, EXECUTE_EVAL_V2_FLAG, EXECUTE_V2_FLAG,
        MAX_EXECUTE_REQUEST_BYTES, OWNED_TREE_ANCHOR_FLAG, RequestReadError,
        TOKENIZER_PREWARM_FLAG, VALIDATE_V2_FLAG, WORKER_GROUP_FLAG, is_execution_mode,
        operation_for_direct_mode, parse_owned_tree_anchor, prewarm_name_for_dispatch,
        read_direct_request_frame, tokenizer_prewarm_name, tokenizer_prewarm_option,
    };
    use aiperf_engine::runtime::application::OperationV2;

    #[cfg(feature = "distributed")]
    #[test]
    fn distributed_terminal_metadata_reports_real_clock_for_admitted_transports() {
        use aiperf_core::config::model::transport::Transport;

        let mut run =
            aiperf_workloads::resolve::config::materialize::materialize_config_v2_resolved_source(
                r#"schemaVersion: "2.0"
benchmark:
  model: m
  endpoint: {url: http://127.0.0.1:8000}
  dataset: {type: synthetic, entries: 2, prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, concurrency: 1, requests: 2}
"#,
            )
            .expect("metadata fixture materializes")
            .run;
        for transport in [None, Some(Transport::Http), Some(Transport::Grpc)] {
            run.cfg.transport = transport;
            let metadata = super::distributed_terminal_metadata(&run, 2, 7);
            assert_eq!(metadata["clock"], "real");
            assert_eq!(
                metadata["transport"],
                run.cfg
                    .transport
                    .as_ref()
                    .map_or("http", Transport::canonical_id)
            );
            assert_eq!(metadata["worker_groups"], "2");
            assert_eq!(metadata["record_count"], "7");
            assert_eq!(
                metadata["workload"],
                aiperf_engine::distributed::kind::DistributedRunKind::detect_run(&run)
                    .workload_label()
            );
        }
    }

    #[cfg(feature = "distributed")]
    #[test]
    fn controller_all_failed_terminal_preserves_wire_code_and_primary_reason() {
        let reason = "All 4 inference request(s) failed. No successful responses were collected — check the server URL, endpoint path, and response format. See prior log output for per-request error details.";
        let failure = aiperf_core::model::report::report_view::RequestOutcomeFailure::new(
            "all_requests_failed",
            reason,
        );
        let terminal = super::controller_outcome_failure_terminal(
            &aiperf_engine::kernel::event_writer::Sequencer::new(),
            None,
            &failure,
            Some(aiperf_core::model::report::aggregate_output::RunSummaryObservation::default()),
            None,
            &[],
        );
        let value = serde_json::to_value(terminal).unwrap();
        assert_eq!(value["errors"][0]["code"], "distributed_run_failed");
        assert_eq!(value["errors"][0]["message"], reason);
        assert_eq!(value["errors"][1]["code"], "all_requests_failed");
        assert_eq!(value["errors"][1]["message"], reason);
        // The committed merged summary must reach the public parent: the
        // canonical all-failed record is composed from these typed counts, not
        // from the reason prose above.
        assert!(value["summary_observation"].is_object(), "{value}");
    }

    #[cfg(feature = "distributed")]
    #[test]
    fn distributed_exportable_failure_publishes_committed_results_and_keeps_runtime_facts() {
        let directory = tempfile::tempdir().expect("artifact directory");
        let results_root =
            aiperf_core::fsio::results_root::PreparedResultsRoot::prepare(directory.path())
                .expect("prepare results root");
        let tally = aiperf_engine::distributed::controller::DistributedRequestTallyFailure {
            failure: aiperf_core::model::report::report_view::RequestOutcomeFailure::new(
                aiperf_core::model::report::report_view::INSUFFICIENT_PROFILE_METRIC_COVERAGE,
                "profile metric coverage was insufficient",
            ),
            summary_observation: Default::default(),
            report_path: directory.path().join("aiperf-v2.json"),
            run_origin_utc_ns: Some(123),
            incomplete_reason: Some("partial worker coverage".to_owned()),
            was_cancelled: false,
            readiness_published: false,
            failed_exporters: Vec::new(),
            request_checkpoint: None,
        };
        assert!(
            super::commit_distributed_tally_ready_marker(&results_root, &tally).is_none(),
            "the failed tally still owns complete committed-results readiness"
        );
        let marker: serde_json::Value = serde_json::from_slice(
            &std::fs::read(directory.path().join(".aiperf_results_ready.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(marker["terminal_phase"], "Failed");
        assert_eq!(
            marker["terminal_error"],
            "profile metric coverage was insufficient"
        );
        assert_eq!(marker["partial"], false);
        assert_eq!(tally.run_origin_utc_ns, Some(123));
        assert_eq!(
            tally.incomplete_reason.as_deref(),
            Some("partial worker coverage")
        );
    }

    #[cfg(feature = "distributed")]
    #[test]
    fn zero_success_tallies_preserve_export_failures_without_ready_markers() {
        for code in [
            "no_requests_completed",
            "all_requests_failed",
            "all_requests_failed_or_cancelled",
        ] {
            let directory = tempfile::tempdir().expect("artifact directory");
            let results_root =
                aiperf_core::fsio::results_root::PreparedResultsRoot::prepare(directory.path())
                    .expect("prepare results root");
            let tally = aiperf_engine::distributed::controller::DistributedRequestTallyFailure {
                failure: aiperf_core::model::report::report_view::RequestOutcomeFailure::new(
                    code, code,
                ),
                summary_observation: Default::default(),
                report_path: directory.path().join("aiperf-v2.json"),
                run_origin_utc_ns: Some(123),
                incomplete_reason: Some(code.to_owned()),
                was_cancelled: false,
                readiness_published: false,
                failed_exporters: vec!["distributed_phase_bundle".to_owned()],
                request_checkpoint: None,
            };
            assert!(
                super::commit_distributed_tally_ready_marker(&results_root, &tally).is_none(),
                "the oracle export guard suppresses readiness without a marker error"
            );
            assert!(
                !directory.path().join(".aiperf_results_ready.json").exists(),
                "{code} must not publish readiness"
            );
            let terminal = super::controller_outcome_failure_terminal(
                &aiperf_engine::kernel::event_writer::Sequencer::new(),
                Some("bench".to_owned()),
                &tally.failure,
                Some(Default::default()),
                Some(tally.report_path.clone()),
                &tally.failed_exporters,
            );
            let encoded = serde_json::to_string(&terminal).expect("public terminal JSONL payload");
            let value: serde_json::Value =
                serde_json::from_str(&encoded).expect("public terminal JSON");
            assert_eq!(value["errors"][0]["code"], "distributed_run_failed");
            assert_eq!(value["errors"][1]["code"], code);
            assert_eq!(value["errors"][2]["code"], "export_failed");
            assert_eq!(
                value["errors"][2]["message"],
                "primary exporter(s) also failed: distributed_phase_bundle"
            );
        }
    }

    #[cfg(feature = "distributed")]
    #[test]
    fn insufficient_coverage_complete_readiness_retires_the_live_checkpoint_alias() {
        let directory = tempfile::tempdir().expect("artifact directory");
        let results_root =
            aiperf_core::fsio::results_root::PreparedResultsRoot::prepare(directory.path())
                .expect("prepare results root");
        let mut live = results_root
            .expose_request_checkpoint(Path::new("records.jsonl"), 10, 0)
            .expect("live checkpoint");
        live.append(b"{\"row\":1}\n", 1, 0).expect("checkpoint row");
        let receipt = live.finish().expect("checkpoint receipt");
        let checkpoint = directory.path().join("checkpoints/records.jsonl");
        assert!(
            checkpoint.is_file(),
            "the nonempty live alias exists before readiness"
        );
        let tally = aiperf_engine::distributed::controller::DistributedRequestTallyFailure {
            failure: aiperf_core::model::report::report_view::RequestOutcomeFailure::new(
                aiperf_core::model::report::report_view::INSUFFICIENT_PROFILE_METRIC_COVERAGE,
                "insufficient coverage",
            ),
            summary_observation: Default::default(),
            report_path: directory.path().join("aiperf-v2.json"),
            run_origin_utc_ns: Some(123),
            incomplete_reason: Some("insufficient coverage".to_owned()),
            was_cancelled: false,
            readiness_published: false,
            failed_exporters: Vec::new(),
            request_checkpoint: Some(receipt),
        };
        assert!(super::commit_distributed_tally_ready_marker(&results_root, &tally).is_none());
        assert!(super::retire_distributed_tally_checkpoint(&tally).is_none());
        assert!(
            !checkpoint.exists(),
            "complete readiness retires the live alias"
        );
        let marker: serde_json::Value = serde_json::from_slice(
            &std::fs::read(directory.path().join(".aiperf_results_ready.json"))
                .expect("complete marker"),
        )
        .expect("marker JSON");
        assert_eq!(marker["partial"], false);
    }

    #[cfg(feature = "distributed")]
    #[tokio::test]
    async fn distributed_all_failed_results_have_no_ready_listing_or_summary_download() {
        use http_body_util::BodyExt as _;

        let directory = tempfile::tempdir().expect("artifact directory");
        let results_root =
            aiperf_core::fsio::results_root::PreparedResultsRoot::prepare(directory.path())
                .expect("prepare results root");
        let tally = aiperf_engine::distributed::controller::DistributedRequestTallyFailure {
            failure: aiperf_core::model::report::report_view::RequestOutcomeFailure::new(
                "all_requests_failed",
                "all requests failed",
            ),
            summary_observation: Default::default(),
            report_path: directory.path().join("profile_export_aiperf.json"),
            run_origin_utc_ns: Some(123),
            incomplete_reason: Some("all requests failed".to_owned()),
            was_cancelled: false,
            readiness_published: false,
            failed_exporters: Vec::new(),
            request_checkpoint: None,
        };
        assert!(super::commit_distributed_tally_ready_marker(&results_root, &tally).is_none());
        let terminal = super::controller_outcome_failure_terminal(
            &aiperf_engine::kernel::event_writer::Sequencer::new(),
            Some("bench".to_owned()),
            &tally.failure,
            Some(Default::default()),
            Some(tally.report_path.clone()),
            &tally.failed_exporters,
        );
        let service = std::sync::Arc::new(crate::local_results::ResultsService::kubernetes(
            directory.path().to_owned(),
            "profile_export_aiperf.json".to_owned(),
        ));
        service.note_no_profile_results();
        service.note_runtime_metadata(Some(123), None, terminal.errors.clone(), Vec::new());
        service.finalize(false);
        service.set_completed_at_ns_for_test(-10_000_000_001);

        let response = service
            .respond(
                &hyper::Method::GET,
                "/api/results",
                &hyper::HeaderMap::new(),
            )
            .await
            .expect("all-failed results status");
        assert_eq!(response.status(), hyper::StatusCode::OK);
        let status: serde_json::Value = serde_json::from_slice(
            &response
                .into_body()
                .collect()
                .await
                .expect("status body")
                .to_bytes(),
        )
        .expect("status JSON");
        assert_eq!(status["status"], "incomplete");
        assert!(status["results"].is_null());

        let listing = service.listing().expect("all-failed listing");
        assert_eq!(listing["ready"], false);
        assert_eq!(listing["files"], serde_json::json!([]));
        let download = service
            .respond(
                &hyper::Method::GET,
                "/api/results/files/profile_export_aiperf.json",
                &hyper::HeaderMap::new(),
            )
            .await
            .expect("all-failed summary download");
        assert_eq!(download.status(), hyper::StatusCode::NOT_FOUND);
    }

    #[cfg(feature = "distributed")]
    #[test]
    fn cancelled_failure_tally_does_not_republish_ready_marker() {
        let directory = tempfile::tempdir().expect("artifact directory");
        let results_root =
            aiperf_core::fsio::results_root::PreparedResultsRoot::prepare(directory.path())
                .expect("prepare results root");
        results_root
            .commit_cancelled_ready_marker(&[])
            .expect("cancelled readiness");
        let tally = aiperf_engine::distributed::controller::DistributedRequestTallyFailure {
            failure: aiperf_core::model::report::report_view::RequestOutcomeFailure::new(
                "all_requests_failed",
                "all requests failed",
            ),
            summary_observation: Default::default(),
            report_path: directory.path().join("aiperf-v2.json"),
            run_origin_utc_ns: Some(123),
            incomplete_reason: Some("cancelled after failed requests".to_owned()),
            was_cancelled: true,
            readiness_published: true,
            failed_exporters: Vec::new(),
            request_checkpoint: None,
        };
        assert!(
            super::commit_distributed_tally_ready_marker(&results_root, &tally).is_none(),
            "an already-cancelled tally must not publish complete readiness again"
        );
        let marker: serde_json::Value = serde_json::from_slice(
            &std::fs::read(directory.path().join(".aiperf_results_ready.json"))
                .expect("cancelled marker"),
        )
        .expect("marker JSON");
        assert_eq!(marker["was_cancelled"], true);
        assert_eq!(marker["partial"], false);
        let terminal = super::controller_outcome_failure_terminal(
            &aiperf_engine::kernel::event_writer::Sequencer::new(),
            None,
            &tally.failure,
            Some(Default::default()),
            Some(tally.report_path.clone()),
            &tally.failed_exporters,
        );
        assert_eq!(terminal.errors[1].code, "all_requests_failed");
        assert!(
            terminal
                .errors
                .iter()
                .all(|error| error.code != "results_ready_marker_failed")
        );
    }

    #[cfg(feature = "distributed")]
    #[test]
    fn server_metrics_stopped_tally_does_not_republish_readiness() {
        let directory = tempfile::tempdir().expect("artifact directory");
        let results_root =
            aiperf_core::fsio::results_root::PreparedResultsRoot::prepare(directory.path())
                .expect("prepare results root");
        results_root
            .commit_partial_ready_marker(&["server_metrics_collection_stopped".to_owned()], false)
            .expect("server-metrics partial readiness");
        let tally = aiperf_engine::distributed::controller::DistributedRequestTallyFailure {
            failure: aiperf_core::model::report::report_view::RequestOutcomeFailure::new(
                "server_metrics_collection_stopped",
                "server metrics collection stopped",
            ),
            summary_observation: Default::default(),
            report_path: directory.path().join("aiperf-v2.json"),
            run_origin_utc_ns: Some(123),
            incomplete_reason: Some("server metrics history stopped".to_owned()),
            was_cancelled: false,
            readiness_published: true,
            failed_exporters: Vec::new(),
            request_checkpoint: None,
        };
        assert!(
            super::commit_distributed_tally_ready_marker(&results_root, &tally).is_none(),
            "server-metrics partial readiness must not gain a second complete marker"
        );
        let marker: serde_json::Value = serde_json::from_slice(
            &std::fs::read(directory.path().join(".aiperf_results_ready.json"))
                .expect("partial marker"),
        )
        .expect("marker JSON");
        assert_eq!(marker["was_cancelled"], false);
        assert_eq!(marker["partial"], true);
        assert_eq!(
            marker["failed_exporters"][0],
            "server_metrics_collection_stopped"
        );
    }

    #[cfg(feature = "distributed")]
    #[tokio::test]
    async fn distributed_multi_phase_coverage_terminal_does_not_duplicate_native_phase_failures() {
        use http_body_util::BodyExt as _;

        let directory = tempfile::tempdir().expect("artifact directory");
        std::fs::write(directory.path().join(".aiperf_results_ready.json"), b"{}")
            .expect("ready marker");
        let report = br#"{"summary":{"start_time":100,"end_time":200},"profile_metric_coverage":[{"phase_name":"profiling-a","expected_duration_seconds":10.0,"required_ratio":0.9,"ttft_ratio":0.5,"inter_token_latency_ratio":0.6},{"phase_name":"profiling-b","expected_duration_seconds":20.0,"required_ratio":0.9,"ttft_ratio":0.4,"inter_token_latency_ratio":0.5}],"metrics":{"request_count":{"type":"counter","unit":"requests","series":[{"stats":{"total":2}}]}}}"#;
        let report_path = directory.path().join("profile_export_aiperf.json");
        std::fs::write(&report_path, report).expect("multi-phase report");
        let aggregate = "profiling-a coverage failed profiling-b coverage failed";
        let failure = aiperf_core::model::report::report_view::RequestOutcomeFailure::new(
            aiperf_core::model::report::report_view::INSUFFICIENT_PROFILE_METRIC_COVERAGE,
            aggregate,
        );
        let terminal = super::controller_outcome_failure_terminal(
            &aiperf_engine::kernel::event_writer::Sequencer::new(),
            Some("bench".to_owned()),
            &failure,
            Some(Default::default()),
            Some(report_path),
            &[],
        );
        let service = std::sync::Arc::new(crate::local_results::ResultsService::local(
            directory.path().to_owned(),
            "profile_export_aiperf.json".to_owned(),
        ));
        service.note_runtime_metadata(Some(0), None, terminal.errors.clone(), Vec::new());
        service.finalize(false);
        let response = service
            .respond(
                &hyper::Method::GET,
                "/api/results",
                &hyper::HeaderMap::new(),
            )
            .await
            .expect("multi-phase distributed results route");
        assert_eq!(response.status(), hyper::StatusCode::OK);
        let status: serde_json::Value = serde_json::from_slice(
            &response
                .into_body()
                .collect()
                .await
                .expect("results body")
                .to_bytes(),
        )
        .expect("results JSON");
        let fatal = status["results"]["fatal_errors"]
            .as_array()
            .expect("native per-phase fatal errors");
        assert_eq!(fatal.len(), 2, "{fatal:?}");
        assert!(fatal.iter().any(|error| {
            error["type"] == "ProfileMetricCoverageError"
                && error["message"]
                    .as_str()
                    .is_some_and(|message| message.contains("profiling-a"))
        }));
        assert!(fatal.iter().any(|error| {
            error["type"] == "ProfileMetricCoverageError"
                && error["message"]
                    .as_str()
                    .is_some_and(|message| message.contains("profiling-b"))
        }));
        assert!(!fatal.iter().any(|error| error["message"] == aggregate));
    }

    fn readiness_test_terminal(
        outcome: aiperf_core::protocol::runner_v2::RunOutcomeV2,
    ) -> aiperf_core::protocol::runner_v2::RunTerminalV2 {
        aiperf_core::protocol::runner_v2::RunTerminalV2 {
            protocol_version: aiperf_core::protocol::runner_v2::PROTOCOL_V2,
            event: aiperf_core::protocol::runner_v2::RunEventKindV2::RunTerminal,
            sequence: 0,
            benchmark_id: Some("readiness-test".to_owned()),
            outcome,
            success: outcome == aiperf_core::protocol::runner_v2::RunOutcomeV2::Succeeded,
            report_path: Some(std::path::PathBuf::from("aiperf-v2.json")),
            summary_observation: None,
            stage: None,
            errors: if outcome == aiperf_core::protocol::runner_v2::RunOutcomeV2::Failed {
                vec![super::diagnostic(
                    "invalid_control",
                    "control channel rejected".to_owned(),
                )]
            } else {
                Vec::new()
            },
            diagnostic_artifacts: Vec::new(),
            run_metadata: std::collections::BTreeMap::new(),
        }
    }

    #[test]
    fn control_failure_terminal_cutoff_is_ordered() {
        let sequencer = aiperf_engine::kernel::event_writer::Sequencer::new();
        let (mut terminal, _) = super::build_v2_terminal_failure(
            &sequencer,
            Some("test".to_owned()),
            aiperf_core::protocol::runner_v2::FailureStageV2::Execution,
            "cancelled",
            "cancelled".to_owned(),
            130,
        );
        let state = std::sync::Mutex::new(super::ControlFailureState {
            failed: true,
            terminal_started: false,
        });
        assert_eq!(super::apply_control_failure(&mut terminal, 130, &state), 2);
        assert_eq!(
            terminal.stage,
            Some(aiperf_core::protocol::runner_v2::FailureStageV2::Protocol)
        );
        assert!(state.lock().unwrap().terminal_started);
        let clean = std::sync::Mutex::new(super::ControlFailureState::default());
        assert_eq!(super::apply_control_failure(&mut terminal, 1, &clean), 1);
        assert!(clean.lock().unwrap().terminal_started);

        let mut settled =
            readiness_test_terminal(aiperf_core::protocol::runner_v2::RunOutcomeV2::Succeeded);
        let rejected = std::sync::Mutex::new(super::ControlFailureState {
            failed: true,
            terminal_started: false,
        });
        assert_eq!(super::apply_control_failure(&mut settled, 0, &rejected), 2);
        let directory = tempfile::tempdir().unwrap();
        let root = aiperf_core::fsio::results_root::PreparedResultsRoot::prepare(directory.path())
            .unwrap();
        super::commit_settled_terminal_marker(&root, &settled).unwrap();
        let marker: serde_json::Value = serde_json::from_slice(
            &std::fs::read(directory.path().join(".aiperf_results_ready.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(marker["terminal_phase"], "Failed");
        assert_eq!(
            marker["terminal_error"],
            "control channel rejected; execution cooperatively stopped"
        );

        let clean_directory = tempfile::tempdir().unwrap();
        let clean_root =
            aiperf_core::fsio::results_root::PreparedResultsRoot::prepare(clean_directory.path())
                .unwrap();
        let clean_terminal =
            readiness_test_terminal(aiperf_core::protocol::runner_v2::RunOutcomeV2::Succeeded);
        super::commit_settled_terminal_marker(&clean_root, &clean_terminal).unwrap();
        let clean_marker: serde_json::Value = serde_json::from_slice(
            &std::fs::read(clean_directory.path().join(".aiperf_results_ready.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(clean_marker["terminal_phase"], "Succeeded");
    }

    #[cfg(unix)]
    #[test]
    fn deferred_marker_publication_uses_only_the_coordinator_handoff() {
        let terminal =
            readiness_test_terminal(aiperf_core::protocol::runner_v2::RunOutcomeV2::Succeeded);

        let withheld = std::sync::OnceLock::new();
        let directory = tempfile::tempdir().unwrap();
        let root = std::sync::Arc::new(
            aiperf_core::fsio::results_root::PreparedResultsRoot::prepare(directory.path())
                .unwrap(),
        );
        assert!(
            withheld
                .set(
                    aiperf_engine::capture::execute::live_publisher::CompleteReadinessHandoff {
                        results_root: root,
                        caller_owns: false,
                    },
                )
                .is_ok()
        );
        assert!(
            super::commit_deferred_terminal_marker(&withheld, &terminal).is_none(),
            "a worker partition must not publish complete readiness"
        );
        assert!(!directory.path().join(".aiperf_results_ready.json").exists());
        assert!(
            super::commit_deferred_terminal_marker(&std::sync::OnceLock::new(), &terminal)
                .is_none(),
            "an absent coordinator handoff never authorizes re-resolution"
        );

        let deleted_parent = tempfile::tempdir().unwrap();
        let deleted = deleted_parent.path().join("artifacts");
        let deleted_root = std::sync::Arc::new(
            aiperf_core::fsio::results_root::PreparedResultsRoot::prepare(&deleted).unwrap(),
        );
        let deleted_handoff = std::sync::OnceLock::new();
        assert!(
            deleted_handoff
                .set(
                    aiperf_engine::capture::execute::live_publisher::CompleteReadinessHandoff {
                        results_root: deleted_root,
                        caller_owns: true,
                    },
                )
                .is_ok()
        );
        std::fs::remove_dir_all(&deleted).unwrap();
        assert!(
            super::commit_deferred_terminal_marker(&deleted_handoff, &terminal)
                .expect("the pinned owner permits a publication attempt")
                .is_err(),
            "a deleted pinned root must fail rather than recreate a path"
        );
        assert!(!deleted.exists(), "the artifact path must stay deleted");

        let replaced_parent = tempfile::tempdir().unwrap();
        let replaced = replaced_parent.path().join("artifacts");
        let retired = replaced_parent.path().join("retired-artifacts");
        let pinned_root = std::sync::Arc::new(
            aiperf_core::fsio::results_root::PreparedResultsRoot::prepare(&replaced).unwrap(),
        );
        let replaced_handoff = std::sync::OnceLock::new();
        assert!(
            replaced_handoff
                .set(
                    aiperf_engine::capture::execute::live_publisher::CompleteReadinessHandoff {
                        results_root: pinned_root,
                        caller_owns: true,
                    },
                )
                .is_ok()
        );
        std::fs::rename(&replaced, &retired).unwrap();
        std::fs::create_dir(&replaced).unwrap();
        let error = super::commit_deferred_terminal_marker(&replaced_handoff, &terminal)
            .expect("the pinned owner permits a publication attempt")
            .expect_err("a retargeted artifact path must fail closed");
        assert!(error.to_string().contains("results artifact root changed"));
        assert!(
            !replaced.join(".aiperf_results_ready.json").exists(),
            "a replacement artifact path must never receive the marker"
        );
    }

    struct RepeatingReader {
        remaining: usize,
        interrupt_once: bool,
    }

    impl RepeatingReader {
        fn interrupted_once(bytes: usize) -> Self {
            Self {
                remaining: bytes,
                interrupt_once: true,
            }
        }
    }

    impl Read for RepeatingReader {
        fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
            if self.interrupt_once {
                self.interrupt_once = false;
                return Err(io::Error::from(ErrorKind::Interrupted));
            }
            let read = self.remaining.min(buffer.len());
            buffer[..read].fill(0);
            self.remaining -= read;
            Ok(read)
        }
    }

    #[cfg(feature = "distributed")]
    #[test]
    fn controller_failure_redacts_tracing_and_terminal_diagnostics() {
        use std::process::{Command, Stdio};
        use std::time::Duration;
        use wait_timeout::ChildExt;

        const CHILD: &str = "AIPERF_TEST_CONTROLLER_FAILURE_REDACTION_CHILD";
        if std::env::var_os(CHILD).is_some() {
            let subscriber = tracing_subscriber::fmt()
                .with_ansi(false)
                .without_time()
                .with_writer(io::stderr)
                .finish();
            // Fresh-process registration keeps this diagnostic pin independent
            // of other tests' tracing dispatch/callsite-cache mutations.
            tracing::subscriber::with_default(subscriber, || {
                for report_path in [
                    None,
                    Some(std::path::PathBuf::from("/reports/aiperf-v2.json")),
                ] {
                    let terminal = super::controller_failure_terminal(
                        &aiperf_engine::kernel::event_writer::Sequencer::new(),
                        Some("controller-fixture".to_owned()),
                        "controller_failure",
                        "controller transport failed: connect https://fixture-user:fixture-password@controller.test/v1?token=fixture-query-secret&keep=yes\nx-api-key: fixture-header-secret".to_owned(),
                        report_path.clone(),
                    );
                    assert_eq!(terminal.report_path, report_path);
                    assert_eq!(terminal.errors[0].code, "controller_failure");
                    assert!(!terminal.success);
                    assert_eq!(
                        terminal.outcome,
                        aiperf_core::protocol::runner_v2::RunOutcomeV2::Failed
                    );
                    assert_eq!(
                        terminal.stage,
                        Some(if report_path.is_some() {
                            aiperf_core::protocol::runner_v2::FailureStageV2::Reporting
                        } else {
                            aiperf_core::protocol::runner_v2::FailureStageV2::Execution
                        })
                    );
                    println!("{}", serde_json::to_string(&terminal).unwrap());
                }
            });
            return;
        }
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args([
                "execute_mode::tests::controller_failure_redacts_tracing_and_terminal_diagnostics",
                "--exact",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let status = match child.wait_timeout(Duration::from_secs(15)).unwrap() {
            Some(status) => status,
            None => {
                child.kill().unwrap();
                child.wait().unwrap();
                panic!("controller diagnostic child exceeded its deadline");
            }
        };
        let mut stdout = String::new();
        child
            .stdout
            .take()
            .unwrap()
            .read_to_string(&mut stdout)
            .unwrap();
        let mut stderr = String::new();
        child
            .stderr
            .take()
            .unwrap()
            .read_to_string(&mut stderr)
            .unwrap();
        assert!(
            status.success(),
            "child: {status}; stdout={stdout}; stderr={stderr}"
        );
        assert_eq!(
            stderr.matches("distributed run failed").count(),
            2,
            "{stderr}"
        );
        for text in [&stdout, &stderr] {
            for secret in [
                "fixture-user",
                "fixture-password",
                "fixture-query-secret",
                "fixture-header-secret",
            ] {
                assert!(
                    !text.contains(secret),
                    "credential escaped diagnostic boundary: {text}"
                );
            }
            assert!(text.contains("<redacted>"), "{text}");
            assert!(text.contains("controller.test/v1"), "{text}");
            assert!(text.contains("keep=yes"), "{text}");
            assert!(text.contains("controller transport failed"), "{text}");
        }
        println!(
            "controller diagnostic child stdout:\n{stdout}\ncontroller diagnostic child stderr:\n{stderr}"
        );
    }

    #[cfg(feature = "distributed")]
    #[test]
    fn worker_failure_preserves_named_exporter_diagnostics_after_commit() {
        use aiperf_engine::distributed::controller::{
            DistributedExporterFailures, DistributedReportCommittedError,
        };
        let source = anyhow::anyhow!("worker group 1 finalized with unsuccessful exit code 1")
            .context(DistributedExporterFailures(vec!["json".to_owned()]));
        let direct = super::distributed_exporter_failure_diagnostic(&source).unwrap();
        assert_eq!(direct.code, "export_failed");
        assert!(direct.message.contains("json"));
        let error = anyhow::Error::new(DistributedReportCommittedError {
            report_path: std::path::PathBuf::from("/reports/aiperf-v2.json"),
            message: format!("{source:#}"),
            source,
            run_origin_utc_ns: None,
            incomplete_reason: None,
        });
        let diagnostic = super::distributed_exporter_failure_diagnostic(&error).unwrap();
        assert_eq!(diagnostic.code, "export_failed");
        assert!(diagnostic.message.contains("json"));
        assert!(error.to_string().contains("unsuccessful exit code 1"));
        assert!(
            super::distributed_exporter_failure_diagnostic(&anyhow::anyhow!("other")).is_none()
        );
    }

    #[cfg(feature = "distributed")]
    #[test]
    fn committed_distributed_report_error_preserves_terminal_authority() {
        let error = anyhow::Error::new(
            aiperf_engine::distributed::controller::DistributedReportCommittedError {
                report_path: std::path::PathBuf::from("/reports/aiperf-v2.json"),
                message: "heartbeat sidecar failed".to_owned(),
                source: anyhow::anyhow!("heartbeat sidecar failed"),
                run_origin_utc_ns: None,
                incomplete_reason: None,
            },
        );

        assert_eq!(
            super::committed_distributed_report_path(&error),
            Some(std::path::PathBuf::from("/reports/aiperf-v2.json")),
        );
    }

    #[cfg(all(feature = "distributed", unix))]
    #[test]
    fn post_publication_integrity_error_fails_closed() {
        let directory = tempfile::tempdir().unwrap();
        let target = directory.path().join("run");
        let retained = directory.path().join("retained");
        let outside = directory.path().join("outside");
        std::fs::create_dir(&outside).unwrap();
        let root = aiperf_core::fsio::results_root::PreparedResultsRoot::prepare(&target).unwrap();
        std::fs::rename(&target, &retained).unwrap();
        std::os::unix::fs::symlink(&outside, &target).unwrap();

        let terminal =
            readiness_test_terminal(aiperf_core::protocol::runner_v2::RunOutcomeV2::Succeeded);
        let error =
            super::publish_distributed_terminal_readiness(&root, None, &terminal).unwrap_err();
        assert!(
            error
                .downcast_ref::<aiperf_core::fsio::results_root::ResultsArtifactPostPublicationError>()
                .is_some()
        );
        assert!(
            error
                .downcast_ref::<aiperf_core::fsio::results_root::ResultsArtifactDurabilityError>()
                .is_none()
        );
        let marker: serde_json::Value = serde_json::from_slice(
            &std::fs::read(retained.join(".aiperf_results_ready.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(marker["terminal_phase"], "Succeeded");
        assert_eq!(std::fs::read_dir(outside).unwrap().count(), 0);
    }

    #[cfg(all(feature = "distributed", unix))]
    #[test]
    fn checkpoint_retirement_failure_degrades_after_verified_readiness() {
        let directory = tempfile::tempdir().unwrap();
        let root = aiperf_core::fsio::results_root::PreparedResultsRoot::prepare(directory.path())
            .unwrap();
        let mut live = root
            .expose_request_checkpoint(std::path::Path::new("records.jsonl"), 10, 0)
            .unwrap();
        live.append(b"{\"row\":1}\n", 1, 0).unwrap();
        let receipt = live.finish().unwrap();
        let checkpoint = directory.path().join("checkpoints/records.jsonl");
        std::fs::remove_file(&checkpoint).unwrap();
        let outside = directory.path().join("outside.jsonl");
        std::fs::write(&outside, b"outside\n").unwrap();
        std::os::unix::fs::symlink(&outside, &checkpoint).unwrap();

        let terminal =
            readiness_test_terminal(aiperf_core::protocol::runner_v2::RunOutcomeV2::Succeeded);
        let degraded =
            super::publish_distributed_terminal_readiness(&root, Some(&receipt), &terminal)
                .unwrap()
                .expect("checkpoint cleanup failure is explicit after verified readiness");
        assert_eq!(degraded.code, "request_checkpoint_retire_degraded");
        assert_eq!(std::fs::read_link(&checkpoint).unwrap(), outside);
        let marker: serde_json::Value = serde_json::from_slice(
            &std::fs::read(directory.path().join(".aiperf_results_ready.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(marker["terminal_phase"], "Succeeded");
    }

    #[cfg(all(feature = "distributed", unix))]
    #[test]
    fn marker_failure_retains_the_live_checkpoint_alias() {
        let directory = tempfile::tempdir().unwrap();
        let root = aiperf_core::fsio::results_root::PreparedResultsRoot::prepare(directory.path())
            .unwrap();
        let mut live = root
            .expose_request_checkpoint(std::path::Path::new("records.jsonl"), 10, 0)
            .unwrap();
        live.append(b"{\"row\":1}\n", 1, 0).unwrap();
        let receipt = live.finish().unwrap();
        let checkpoint = directory.path().join("checkpoints/records.jsonl");
        let marker = directory.path().join(".aiperf_results_ready.json");
        std::fs::write(&marker, br#"{"ready":true}"#).unwrap();

        let terminal =
            readiness_test_terminal(aiperf_core::protocol::runner_v2::RunOutcomeV2::Succeeded);
        assert!(
            super::publish_distributed_terminal_readiness(&root, Some(&receipt), &terminal)
                .is_err()
        );
        assert_eq!(std::fs::read(&checkpoint).unwrap(), b"{\"row\":1}\n");
        assert_eq!(std::fs::read(&marker).unwrap(), br#"{"ready":true}"#);
    }

    #[cfg(feature = "distributed")]
    #[test]
    fn any_failed_primary_exporter_fails_the_terminal_regardless_of_marker() {
        assert_eq!(
            super::distributed_export_terminal(&[], false),
            super::DistributedExportTerminal::Clean
        );
        assert_eq!(
            super::distributed_export_terminal(&["csv".to_owned()], false),
            super::DistributedExportTerminal::FailedPublishMarker
        );
        // The controller already published the partial-ready marker, which is
        // the normal failure state. The run must still terminate failed,
        // without re-publishing the marker.
        assert_eq!(
            super::distributed_export_terminal(&["csv".to_owned()], true),
            super::DistributedExportTerminal::FailedMarkerPublished
        );
    }

    #[cfg(feature = "distributed")]
    #[test]
    fn cancelled_distributed_report_is_not_an_authoritative_terminal_path() {
        let terminal = super::controller_cancellation_terminal(
            &aiperf_engine::kernel::event_writer::Sequencer::new(),
            Some("bm-1".to_owned()),
            Vec::new(),
        );
        assert_eq!(terminal.report_path, None);
        assert_eq!(
            terminal.stage,
            Some(aiperf_core::protocol::runner_v2::FailureStageV2::Execution)
        );
        assert_eq!(
            terminal.outcome,
            aiperf_core::protocol::runner_v2::RunOutcomeV2::Cancelled
        );
        // The post-dispatch arm, including a drain failure that never
        // committed a report, has no evidence of zero records and keeps the
        // forwarded signal's 130.
        assert!(
            !terminal
                .run_metadata
                .contains_key(aiperf_core::protocol::runner_v2::NO_PROFILE_RESULTS_METADATA),
            "a post-dispatch cancellation must not claim zero profiling records"
        );
    }

    /// Pin the current controller-side classification while the single-run
    /// exit-owner disposition is coordinated elsewhere. This is deliberately
    /// not an assertion of the Python oracle's clean-cancel exit status.
    #[cfg(feature = "distributed")]
    #[test]
    fn cooperative_cancelled_export_preserves_controller_exit_130() {
        let (terminal, exit_code) = super::build_v2_terminal_failure(
            &aiperf_engine::kernel::event_writer::Sequencer::new(),
            Some("bm-1".to_owned()),
            aiperf_core::protocol::runner_v2::FailureStageV2::Execution,
            "cancelled",
            "direct engine cancelled".to_owned(),
            130,
        );
        assert_eq!(exit_code, 130);
        assert_eq!(
            terminal.outcome,
            aiperf_core::protocol::runner_v2::RunOutcomeV2::Cancelled
        );
        assert!(!terminal.success);
    }

    #[cfg(feature = "distributed")]
    #[test]
    fn pre_dispatch_cancellation_marks_no_profile_results() {
        let terminal = super::controller_pre_dispatch_cancellation_terminal(
            &aiperf_engine::kernel::event_writer::Sequencer::new(),
            Some("bm-1".to_owned()),
        );
        assert_eq!(terminal.report_path, None);
        assert!(terminal.summary_observation.is_none());
        assert_eq!(
            terminal.outcome,
            aiperf_core::protocol::runner_v2::RunOutcomeV2::Cancelled
        );
        assert_eq!(
            terminal
                .run_metadata
                .get(aiperf_core::protocol::runner_v2::NO_PROFILE_RESULTS_METADATA)
                .map(String::as_str),
            Some("true"),
            "the parent needs the explicit marker to exit the reporting failure's 1"
        );
    }

    #[cfg(all(feature = "distributed", unix))]
    #[test]
    fn partial_raw_diagnostic_hashes_only_pinned_regular_files() {
        let root = tempfile::tempdir().expect("artifact root");
        let nested = root.path().join("nested");
        std::fs::create_dir(&nested).expect("nested artifact directory");
        std::fs::write(nested.join("raw.jsonl"), b"{\"completed\":true}\n").expect("raw artifact");
        let relative = std::path::Path::new("nested/raw.jsonl");
        let evidence =
            super::controller_hash_diagnostic(root.path(), relative).expect("pinned raw evidence");
        assert_eq!(evidence.kind, "partial_raw_records");
        assert_eq!(evidence.relative_path, relative);
        assert_eq!(
            evidence.content_hash,
            format!(
                "blake3:{}",
                blake3::hash(b"{\"completed\":true}\n").to_hex()
            )
        );
        std::os::unix::fs::symlink(&nested, root.path().join("link"))
            .expect("symlinked artifact directory");
        std::os::unix::fs::symlink(nested.join("raw.jsonl"), nested.join("raw-link.jsonl"))
            .expect("symlinked raw file");
        assert!(
            super::controller_hash_diagnostic(
                root.path(),
                std::path::Path::new("nested/raw-link.jsonl")
            )
            .is_none()
        );
        assert!(
            super::controller_hash_diagnostic(root.path(), std::path::Path::new("link/raw.jsonl"))
                .is_none()
        );
        assert!(
            super::controller_hash_diagnostic(
                root.path(),
                std::path::Path::new("../nested/raw.jsonl")
            )
            .is_none()
        );
    }

    /// The direct boundary admits no worker-group identity wiring without the
    /// solo-debug opt-in, admits a bare count (the SLURM controller rank's shape), and
    /// bounds the opt-in to the exact identity partition.
    #[test]
    fn solo_wiring_admission_fails_closed_on_forged_identity() {
        use super::{WorkerGroupWiringAdmission, solo_wiring_admission};
        fn verdict(
            id: Option<&str>,
            count: Option<&str>,
            bases: Option<&str>,
            opt_in: Option<&str>,
        ) -> WorkerGroupWiringAdmission {
            solo_wiring_admission(id, count, bases, None, opt_in)
        }
        // No wiring at all, and a bare count (SLURM controller rank), are admissible.
        assert!(matches!(
            verdict(None, None, None, None),
            WorkerGroupWiringAdmission::Admit
        ));
        assert!(matches!(
            verdict(None, Some("4"), None, None),
            WorkerGroupWiringAdmission::Admit
        ));
        assert!(matches!(
            verdict(None, Some("4"), None, Some("1")),
            WorkerGroupWiringAdmission::Admit
        ));
        // Any id — alone, unparseable, out of range, or partitioning — is refused.
        for (id, count) in [
            (Some("0"), None),
            (Some("0"), Some("4")),
            (Some("1"), Some("4")),
            (Some("abc"), Some("1")),
            (Some("0"), Some("0")),
            (Some(" 0"), Some("1")),
        ] {
            assert!(
                matches!(
                    verdict(id, count, None, None),
                    WorkerGroupWiringAdmission::Refuse(_)
                ),
                "id={id:?} count={count:?} without the opt-in must be refused"
            );
        }
        // Ordinal bases are never legitimate on this boundary, with or without the id.
        for (id, count, opt_in) in [
            (None, None, None),
            (None, Some("4"), None),
            (Some("0"), Some("1"), Some("1")),
        ] {
            assert!(
                matches!(
                    verdict(id, count, Some("{\"profiling\": 4}"), opt_in),
                    WorkerGroupWiringAdmission::Refuse(_)
                ),
                "id={id:?} count={count:?} opt_in={opt_in:?} with bases must be refused"
            );
        }
        // Draw bases carry the same launcher-only authority and are refused too.
        for (id, count, opt_in) in [
            (None, None, None),
            (None, Some("4"), None),
            (Some("0"), Some("1"), Some("1")),
        ] {
            assert!(
                matches!(
                    solo_wiring_admission(id, count, None, Some("{\"profiling\": 4}"), opt_in),
                    WorkerGroupWiringAdmission::Refuse(_)
                ),
                "id={id:?} count={count:?} opt_in={opt_in:?} with draw bases must be refused"
            );
        }
        // The opt-in admits exactly the identity partition, and only with the exact
        // token: a partitioning shape or a loose truthy value stays refused.
        assert!(matches!(
            verdict(Some("0"), Some("1"), None, Some("1")),
            WorkerGroupWiringAdmission::AdmitSoloDebug
        ));
        for (id, count, opt_in) in [
            (Some("0"), Some("2"), Some("1")),
            (Some("1"), Some("1"), Some("1")),
            (Some("0"), None, Some("1")),
            (Some("0"), Some("1"), Some("yes")),
            (Some("0"), Some("1"), Some("")),
        ] {
            assert!(
                matches!(
                    verdict(id, count, None, opt_in),
                    WorkerGroupWiringAdmission::Refuse(_)
                ),
                "id={id:?} count={count:?} opt_in={opt_in:?} must stay refused"
            );
        }
        // The refusal names the offending variables so the failure is actionable.
        let WorkerGroupWiringAdmission::Refuse(message) = verdict(Some("0"), Some("4"), None, None)
        else {
            panic!("forged identity must refuse");
        };
        assert!(message.contains("AIPERF_WORKER_GROUP_ID"), "{message}");
        assert!(message.contains("AIPERF_WORKER_GROUP_COUNT"), "{message}");
        assert!(
            message.contains("AIPERF_WORKER_GROUP_SOLO_DEBUG"),
            "{message}"
        );
    }

    /// Only the closed direct-request modes are internal stdin modes; authoring
    /// and bare-run flags must reach normal command parsing instead.
    #[test]
    fn execution_mode_accepts_only_bare_direct_request_flags() {
        let direct = vec![EXECUTE_V2_FLAG.to_owned()];
        let legacy_execute = vec!["--execute".to_owned()];
        let legacy_validate = vec!["--validate".to_owned()];
        let extra = vec![EXECUTE_V2_FLAG.to_owned(), "/opt/plugins".to_owned()];
        let public = vec!["profile".to_owned(), "--config".to_owned(), "a".to_owned()];
        assert!(is_execution_mode(&direct));
        assert!(!is_execution_mode(&legacy_execute));
        assert!(!is_execution_mode(&legacy_validate));
        assert!(!is_execution_mode(&extra));
        assert!(!is_execution_mode(&public));
    }

    /// The eval execution mode is a bare mode with the same strictness as the
    /// other direct modes: it stands alone, it is not the benchmark
    /// `--execute-v2`, and it takes no out-of-band option pair — its run
    /// location and every private value travel through the inherited handoff,
    /// never through argv.
    #[test]
    fn eval_execution_mode_is_a_bare_mode_distinct_from_the_benchmark_modes() {
        assert!(is_execution_mode(&argv(&[EXECUTE_EVAL_V2_FLAG])));
        assert_ne!(EXECUTE_EVAL_V2_FLAG, EXECUTE_V2_FLAG);
        assert_ne!(EXECUTE_EVAL_V2_FLAG, VALIDATE_V2_FLAG);
        // The eval mode is deliberately outside the profile operation
        // vocabulary: it must never resolve to an `OperationV2`.
        assert_eq!(operation_for_direct_mode(EXECUTE_EVAL_V2_FLAG), None);
        for rejected in [
            argv(&[EXECUTE_EVAL_V2_FLAG, "--execute-v2"]),
            argv(&[EXECUTE_EVAL_V2_FLAG, "/tmp/run"]),
            argv(&[EXECUTE_EVAL_V2_FLAG, DATASET_CACHE_ARCHIVE_FLAG, "/tmp/a"]),
            argv(&[EXECUTE_EVAL_V2_FLAG, OWNED_TREE_ANCHOR_FLAG, "1:2"]),
            argv(&[EXECUTE_EVAL_V2_FLAG, TOKENIZER_PREWARM_FLAG, "builtin"]),
            argv(&["--execute-eval"]),
            argv(&["--execute-eval-v3"]),
        ] {
            assert!(
                !is_execution_mode(&rejected),
                "{rejected:?} must not be admitted as an execution mode"
            );
        }
        // A public command that merely shares the prefix still reaches the
        // normal CLI parser.
        assert!(!is_execution_mode(&argv(&[
            "eval",
            "run",
            "--execute-eval-v2"
        ])));
    }

    fn argv(parts: &[&str]) -> Vec<String> {
        parts.iter().map(|part| (*part).to_owned()).collect()
    }

    /// The out-of-band option pairs are closed: known flags only, at most one
    /// each, only for a direct `--execute-v2` run, and never an odd trailing
    /// token. Both orders are accepted so neither option can shadow the other.
    #[test]
    fn execution_mode_accepts_only_closed_out_of_band_option_pairs() {
        let anchor = format!("{}:1", std::process::id());
        assert!(is_execution_mode(&argv(&[
            EXECUTE_V2_FLAG,
            DATASET_CACHE_ARCHIVE_FLAG,
            "/tmp/a"
        ])));
        assert!(is_execution_mode(&argv(&[
            EXECUTE_V2_FLAG,
            OWNED_TREE_ANCHOR_FLAG,
            &anchor
        ])));
        assert!(is_execution_mode(&argv(&[
            EXECUTE_V2_FLAG,
            OWNED_TREE_ANCHOR_FLAG,
            &anchor,
            DATASET_CACHE_ARCHIVE_FLAG,
            "/tmp/a"
        ])));
        assert!(is_execution_mode(&argv(&[
            EXECUTE_V2_FLAG,
            DATASET_CACHE_ARCHIVE_FLAG,
            "/tmp/a",
            OWNED_TREE_ANCHOR_FLAG,
            &anchor
        ])));
        assert!(is_execution_mode(&argv(&[
            EXECUTE_V2_FLAG,
            TOKENIZER_PREWARM_FLAG,
            "cl100k_base"
        ])));
        assert!(is_execution_mode(&argv(&[
            EXECUTE_V2_FLAG,
            TOKENIZER_PREWARM_FLAG,
            "cl100k_base",
            OWNED_TREE_ANCHOR_FLAG,
            &anchor,
            DATASET_CACHE_ARCHIVE_FLAG,
            "/tmp/a"
        ])));
        // An unknown flag, a duplicated flag, an odd trailing token, and a pair
        // offered to a mode that takes none.
        assert!(!is_execution_mode(&argv(&[
            EXECUTE_V2_FLAG,
            "--bogus",
            "v"
        ])));
        assert!(!is_execution_mode(&argv(&[
            EXECUTE_V2_FLAG,
            OWNED_TREE_ANCHOR_FLAG,
            &anchor,
            OWNED_TREE_ANCHOR_FLAG,
            &anchor
        ])));
        assert!(!is_execution_mode(&argv(&[
            EXECUTE_V2_FLAG,
            OWNED_TREE_ANCHOR_FLAG
        ])));
        assert!(!is_execution_mode(&argv(&[
            VALIDATE_V2_FLAG,
            OWNED_TREE_ANCHOR_FLAG,
            &anchor
        ])));
        assert!(!is_execution_mode(&argv(&[
            EXECUTE_V2_FLAG,
            TOKENIZER_PREWARM_FLAG,
            "cl100k_base",
            TOKENIZER_PREWARM_FLAG,
            "builtin"
        ])));
        assert!(!is_execution_mode(&argv(&[
            VALIDATE_V2_FLAG,
            TOKENIZER_PREWARM_FLAG,
            "cl100k_base"
        ])));
        assert!(!is_execution_mode(&argv(&[
            WORKER_GROUP_FLAG,
            DATASET_CACHE_ARCHIVE_FLAG,
            "/tmp/a"
        ])));
    }

    /// The prewarm name is optional and read by flag, never by position. An
    /// absent or empty value yields `None`, which is what makes the caller fall
    /// back to the `builtin` default; a present value is returned
    /// verbatim and left for the prewarm to accept or decline.
    #[test]
    fn tokenizer_prewarm_name_is_optional_and_position_independent() {
        assert_eq!(tokenizer_prewarm_name(&argv(&[EXECUTE_V2_FLAG])), None);
        assert_eq!(
            tokenizer_prewarm_name(&argv(&[EXECUTE_V2_FLAG, TOKENIZER_PREWARM_FLAG, ""])),
            None
        );
        assert_eq!(
            tokenizer_prewarm_name(&argv(&[EXECUTE_V2_FLAG, TOKENIZER_PREWARM_FLAG, "builtin"])),
            Some("builtin")
        );
        assert_eq!(
            tokenizer_prewarm_name(&argv(&[
                EXECUTE_V2_FLAG,
                OWNED_TREE_ANCHOR_FLAG,
                "1:2",
                TOKENIZER_PREWARM_FLAG,
                "cl100k_base"
            ])),
            Some("cl100k_base")
        );
        // A Hugging Face name is passed through unchanged; the prewarm is what
        // declines it, so this parser must not silently rewrite it.
        assert_eq!(
            tokenizer_prewarm_name(&argv(&[
                EXECUTE_V2_FLAG,
                TOKENIZER_PREWARM_FLAG,
                "Qwen/Qwen3-0.6B"
            ])),
            Some("Qwen/Qwen3-0.6B")
        );
    }

    /// `dispatch` must prewarm only a name the parent actually passed. A
    /// `unwrap_or("builtin")` fallback inside [`prewarm_name_for_dispatch`]
    /// would restore the unconditional guess without failing any producer or
    /// callee test — the producer test covers the emitter and the kernel test
    /// covers the callee — so this pins the decision itself.
    #[test]
    fn prewarm_name_for_dispatch_has_no_builtin_fallback() {
        assert_eq!(prewarm_name_for_dispatch(&argv(&[EXECUTE_V2_FLAG])), None);
        assert_eq!(
            prewarm_name_for_dispatch(&argv(&[EXECUTE_V2_FLAG, TOKENIZER_PREWARM_FLAG, "builtin"])),
            Some("builtin")
        );
    }

    /// A point-valid series on a phase that is not rate-controlled passes the
    /// point rule alone, so the controller rank's pre-root admission must apply
    /// the engine's full series rule. The fixture is a flat WEKA
    /// `agentic_replay` run, whose engine admission plans from its lowering.
    #[cfg(feature = "distributed")]
    #[test]
    fn centralized_rate_series_admission_refuses_an_unsupported_phase_series() {
        let run: aiperf_core::config::model::BenchmarkRun =
            serde_json::from_value(serde_json::json!({
                "benchmark_id": "weka-series",
                "artifact_dir": "/tmp/not-created",
                "cfg": {
                    "datasets": [{
                        "type": "file",
                        "format": "weka_trace",
                        "sampling": "sequential",
                        "options": {},
                        "path": "/traces.jsonl"
                    }],
                    "phases": [
                        {
                            "type": "concurrency",
                            "name": "warmup",
                            "exclude_from_results": true,
                            "seamless": false,
                            "sessions": 4,
                            "concurrency": 4,
                            "rate_series": {"points": [
                                {"time_s": 0.0, "qps": 2.0},
                                {"time_s": 5.0, "qps": 4.0}
                            ]}
                        },
                        {
                            "type": "constant",
                            "name": "profiling",
                            "exclude_from_results": false,
                            "seamless": false,
                            "sessions": 40,
                            "rate": 12.5,
                            "concurrency": 16
                        }
                    ],
                    "runtime": {
                        "workers": 8,
                        "workers_min": null,
                        "worker_groups": 3,
                        "ui": "none",
                        "dispatch": "centralized"
                    }
                },
                "cli_command": null,
                "label": "",
                "random_seed": null,
                "planned_replay_traces": [],
                "sweep_id": null,
                "trial": 0,
                "variation": null,
                "variables": {}
            }))
            .expect("the run decodes");
        assert_eq!(
            aiperf_core::config::model::workload_kind::selects_trajectory_replay_engine(&run.cfg),
            Ok(true),
            "the fixture must be an agentic_replay run"
        );
        let message = format!(
            "{:#}",
            super::admit_centralized_rate_series(&run)
                .expect_err("a series on the concurrency warmup must be refused")
        );
        for expected in [
            "admitting controller-owned routing",
            "controller-owned routing rejected phase \"warmup\"'s rate_series",
            "phase 0 rate_series requires a rate-controlled phase type",
        ] {
            assert!(
                message.contains(expected),
                "missing {expected:?}: {message}"
            );
        }
    }

    /// The smallest run that decodes, carrying only what the prewarm reads.
    fn prewarm_run(
        models: serde_json::Value,
        tokenizer: serde_json::Value,
    ) -> aiperf_core::config::model::BenchmarkRun {
        serde_json::from_value(serde_json::json!({
            "benchmark_id": "tokenizer-prewarm",
            "artifact_dir": "/tmp/not-created",
            "cfg": {"models": models, "tokenizer": tokenizer},
            "cli_command": null,
            "label": "",
            "random_seed": null,
            "planned_replay_traces": [],
            "sweep_id": null,
            "trial": 0,
            "variation": null,
            "variables": {},
        }))
        .expect("the run decodes")
    }

    /// The producer side of the CLI-to-engine boundary. Both launchers emit the
    /// pair through `tokenizer_prewarm_option`, so the resolved name reaches the
    /// child on argv, by flag, exactly once — including for a hand-authored run
    /// with no tokenizer section, which is the case a `builtin` default would
    /// get wrong.
    #[test]
    fn tokenizer_prewarm_option_emits_the_resolved_name() {
        let models = |name: &str| {
            serde_json::json!({
                "strategy": "round_robin",
                "items": [{"name": name}],
            })
        };
        let pair = |name: &str| Some([TOKENIZER_PREWARM_FLAG.to_owned(), name.to_owned()]);

        // An authored name is passed verbatim, so the child warms exactly the
        // encoding the load path will ask for.
        let authored = prewarm_run(
            models("acme/real-primary"),
            serde_json::json!({
                "name": "cl100k_base",
                "revision": "main",
                "trust_remote_code": false,
                "apply_chat_template": false,
            }),
        );
        assert_eq!(tokenizer_prewarm_option(&authored), pair("cl100k_base"));

        // A derived run with no tokenizer section is named from the primary
        // model. A placeholder resolves to `builtin`, so the child warms the
        // encoding the load path will build instead of guessing.
        let derived_placeholder = prewarm_run(models("mock-model"), serde_json::Value::Null);
        assert_eq!(
            tokenizer_prewarm_option(&derived_placeholder),
            pair("builtin")
        );

        // A real primary model derives its own name; the prewarm declines it,
        // which is the correct "no prewarm" answer for a Hub tokenizer.
        let derived_real = prewarm_run(models("Qwen/Qwen3-0.6B"), serde_json::Value::Null);
        assert_eq!(
            tokenizer_prewarm_option(&derived_real),
            pair("Qwen/Qwen3-0.6B")
        );

        // No models: there is nothing to name, so nothing is emitted and the
        // child prewarms nothing.
        let no_models = prewarm_run(serde_json::Value::Null, serde_json::Value::Null);
        assert_eq!(tokenizer_prewarm_option(&no_models), None);
    }

    /// The anchor token is untrusted input. Every malformed or unverifiable form
    /// is rejected *as an anchor* — the caller gets `None` and the run keeps
    /// going with a current-process residency fallback, never a failed
    /// benchmark and never an owned-tree claim.
    #[test]
    fn owned_tree_anchor_rejects_malformed_and_unverifiable_tokens() {
        let with_anchor = |value: &str| argv(&[EXECUTE_V2_FLAG, OWNED_TREE_ANCHOR_FLAG, value]);
        // Grammar refusals: the token is one `:` and two non-empty runs of ASCII
        // digits. `+1:2` and `1:+2` are here rather than in the round-trip
        // matrix because pid 1's real start ticks are unknown to this test; the
        // round-trip test below covers the same grammar with values that would
        // otherwise validate.
        for bad in [
            "", "1", ":", "1:", ":2", "1:2:3", "abc:2", "1:abc", "+1:2", "1:+2", "-1:2", "1:-2",
            " 1:2", "1: 2", "1:2 ", "0x1:2", "1.0:2", "1e2:3", "1:2e3", "\t1:2", "1:2\n",
            "1_000:2", "1:2_000",
        ] {
            assert!(
                parse_owned_tree_anchor(&with_anchor(bad)).is_none(),
                "{bad:?} must not be admitted as an anchor"
            );
        }
        // Range refusals: well-formed digits that do not fit the component type.
        for out_of_range in ["4294967296:1", "1:18446744073709551616"] {
            assert!(
                parse_owned_tree_anchor(&with_anchor(out_of_range)).is_none(),
                "{out_of_range:?} must not be admitted as an anchor"
            );
        }
        // Downstream refusals: syntactically valid, rejected by the constructor.
        // The scheduler is not a process.
        assert!(parse_owned_tree_anchor(&with_anchor("0:5")).is_none());
        // An absent process cannot anchor a tree.
        assert!(parse_owned_tree_anchor(&with_anchor("4294967294:1")).is_none());
        // A live process whose instance identity does not match is refused.
        assert!(parse_owned_tree_anchor(&with_anchor("1:0")).is_none());
        // No anchor flag at all is not an error, just no anchor.
        assert!(parse_owned_tree_anchor(&argv(&[EXECUTE_V2_FLAG])).is_none());
    }

    /// The seam that matters: the production renderer's token, built from this
    /// process's own kernel identity exactly as both launchers (`profile` and
    /// the `controller` role) build it, parses back and passes the child's
    /// ancestry validation. No fixture is involved, so a drift between the
    /// renderer and the parser fails here.
    #[test]
    #[cfg(target_os = "linux")]
    fn owned_tree_anchor_round_trips_this_process_own_identity() {
        let Ok(aiperf_core::host_probe::process_memory::ProcessMemoryScope::OwnedTree {
            root_pid,
            root_start_ticks,
        }) = aiperf_core::host_probe::process_memory::ProcessMemoryScope::for_current_tree()
        else {
            panic!("this platform reports no owned tree");
        };
        let accepted = |value: &str| {
            parse_owned_tree_anchor(&argv(&[EXECUTE_V2_FLAG, OWNED_TREE_ANCHOR_FLAG, value]))
        };
        let this_process = aiperf_core::host_probe::process_memory::ProcessMemoryScope::OwnedTree {
            root_pid,
            root_start_ticks,
        };
        // The production renderer, not a hand-built string: this is the exact
        // token both launchers pass and the child parses.
        let token = owned_tree_anchor_token(this_process).expect("an owned tree renders");
        assert_eq!(accepted(&token), Some(this_process));
        // A session scope names no process instance, so it never renders.
        assert!(
            owned_tree_anchor_token(
                aiperf_core::host_probe::process_memory::ProcessMemoryScope::Session(7)
            )
            .is_none()
        );
        // Leading zeros are digits, so the grammar admits them and the value
        // still names this process. This pins that the digit check is exactly
        // "non-empty ASCII digits", no stricter.
        assert_eq!(
            accepted(&format!("{root_pid}:0{root_start_ticks}")),
            Some(this_process)
        );
        // A leading `+` is what Rust's unsigned `FromStr` accepts but the token
        // grammar does not. Both of these name *this* process with its real
        // start ticks, so a lenient parser would admit them — their refusal
        // proves the check is syntactic, not a downstream identity mismatch.
        assert!(accepted(&format!("+{root_pid}:{root_start_ticks}")).is_none());
        assert!(accepted(&format!("{root_pid}:+{root_start_ticks}")).is_none());
    }

    #[test]
    fn direct_v2_modes_select_operation_only_from_argv() {
        assert_eq!(
            operation_for_direct_mode(EXECUTE_V2_FLAG),
            Some(OperationV2::Execute)
        );
        assert_eq!(
            operation_for_direct_mode(VALIDATE_V2_FLAG),
            Some(OperationV2::Validate)
        );
        assert_eq!(operation_for_direct_mode("--execute"), None);
    }

    /// Yields its bytes in fixed-size chunks, then panics instead of
    /// reporting EOF: a request read that waited for EOF (or read once more
    /// past the terminating newline) fails here instead of passing silently.
    struct ChunkedNoEofReader {
        bytes: std::vec::IntoIter<u8>,
        chunk: usize,
    }

    impl ChunkedNoEofReader {
        fn new(bytes: Vec<u8>, chunk: usize) -> Self {
            Self {
                bytes: bytes.into_iter(),
                chunk,
            }
        }
    }

    impl Read for ChunkedNoEofReader {
        fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
            let mut written = 0;
            while written < self.chunk.min(buffer.len()) {
                match self.bytes.next() {
                    Some(byte) => {
                        buffer[written] = byte;
                        written += 1;
                    }
                    None if written == 0 => {
                        panic!("request read continued past the terminating newline")
                    }
                    None => break,
                }
            }
            Ok(written)
        }
    }

    #[test]
    fn direct_request_frame_stops_at_newline_without_eof() {
        let control = br#"{"protocol_version":2,"command":"cancel"}"#.to_vec();
        let mut bytes = br#"{"run":{}}"#.to_vec();
        bytes.push(b'\n');
        bytes.extend_from_slice(&control);
        // Chunk size 3 lands the newline mid-chunk (`}`/`\n`/`{`): the
        // returned leftover holds only the one control byte read past the
        // newline, and every remaining control byte stays unread in the
        // reader. The reader panics if it is ever polled at exhaustion, so
        // completing the frame here proves no EOF wait; the chained
        // reassembly proves no control byte was lost.
        let mut reader = ChunkedNoEofReader::new(bytes, 3);
        let frame = read_direct_request_frame(&mut reader)
            .expect("frame completes at its terminating newline without EOF");
        assert_eq!(frame.request, br#"{"run":{}}"#);
        assert_eq!(frame.leftover, b"{");
        let mut chained = frame.leftover.clone();
        let unread = (control.len() - frame.leftover.len()) as u64;
        reader
            .by_ref()
            .take(unread)
            .read_to_end(&mut chained)
            .expect("unread control bytes remain readable");
        assert_eq!(chained, control);
    }

    #[test]
    fn direct_request_frame_preserves_literal_multiline_json_and_control_leftover() {
        let request = br#"{"protocol_version":2,"run":{"records":[
  {"text":"braces } ] { [ and quote \" and backslash \\","nested":[{},[]]}
]}}"#;
        serde_json::from_slice::<serde_json::Value>(request)
            .expect("the complete multiline fixture is valid JSON before framing");
        let control =
            b"{\"protocol_version\":2,\"command_id\":\"next\",\"command\":{\"type\":\"cancel\"}}\n";
        let mut bytes = request.to_vec();
        bytes.push(b'\n');
        bytes.extend_from_slice(control);
        let mut reader = ChunkedNoEofReader::new(bytes, 8 * 1024);
        let frame = read_direct_request_frame(&mut reader)
            .expect("literal record newlines do not terminate the initial JSON text");
        assert_eq!(frame.request, request);
        assert_eq!(frame.leftover, control);
    }

    #[test]
    fn direct_request_frame_preserves_multiline_json_across_8_kib_chunks() {
        let mut request = b"{\"run\":{\"records\":[\n{\"text\":\"".to_vec();
        // Split an escaped quote across reads, then split the framing LF and
        // following control inside chunk three. Braces inside the string are
        // data, including after the escaped quote and paired backslashes.
        request.resize(8 * 1024 - 1, b'x');
        request.extend_from_slice(br#"\" } ] \\ { ["#);
        request.resize(2 * 8 * 1024 + 17, b'y');
        request.extend_from_slice(b"\"}\n]}}");
        request.resize(3 * 8 * 1024 - 2, b' ');
        serde_json::from_slice::<serde_json::Value>(&request)
            .expect("the complete cross-chunk fixture is valid JSON before framing");
        assert_eq!(&request[8191..8193], br#"\""#);
        let control = b"{\"protocol_version\":2,\"command_id\":\"after-chunks\",\"command\":{\"type\":\"cancel\"}}\n";
        let mut bytes = request.clone();
        bytes.push(b'\n');
        bytes.extend_from_slice(control);
        let mut reader = ChunkedNoEofReader::new(bytes, 8 * 1024);
        let frame = read_direct_request_frame(&mut reader)
            .expect("the complete JSON text spans three bounded reads without EOF");
        assert_eq!(frame.request, request);
        assert_eq!(frame.leftover, b"{");
        let mut chained = frame.leftover;
        reader
            .by_ref()
            .take((control.len() - chained.len()) as u64)
            .read_to_end(&mut chained)
            .expect("control bytes after the overread remain untouched");
        assert_eq!(chained, control);
    }

    #[test]
    fn direct_request_frame_preserves_multiline_eof_terminated_final_json() {
        let request = br#"{"run":{"records":[
  {"text":"escaped quote \" and slash \\ and braces { } [ ]"}
]}}	 "#;
        serde_json::from_slice::<serde_json::Value>(request)
            .expect("the complete EOF fixture is valid JSON before framing");
        let frame = read_direct_request_frame(io::Cursor::new(request))
            .expect("the existing EOF-final rule also carries literal record newlines");
        assert_eq!(frame.request, request);
        assert!(frame.leftover.is_empty());
    }

    #[test]
    fn direct_request_frame_waits_for_lf_after_completed_multiline_root() {
        let request = b"{\n\"records\":[{\"text\":\"hello\"}]}\t \r";
        serde_json::from_slice::<serde_json::Value>(request).expect("complete valid JSON text");
        let control =
            b"{\"protocol_version\":2,\"command_id\":\"next\",\"command\":{\"type\":\"cancel\"}}\n";
        let mut bytes = request.to_vec();
        bytes.push(b'\n');
        bytes.extend_from_slice(control);
        // Each byte is a separate read: root completion alone must not return
        // the frame, nor may the following LF be lost to the control stream.
        let mut reader = ChunkedNoEofReader::new(bytes, 1);
        let frame = read_direct_request_frame(&mut reader).expect("required framing LF");
        assert_eq!(frame.request, request);
        assert!(frame.leftover.is_empty());
        let mut unread = Vec::new();
        reader
            .by_ref()
            .take(control.len() as u64)
            .read_to_end(&mut unread)
            .expect("control remains unread");
        assert_eq!(unread, control);
    }

    #[test]
    fn direct_request_frame_refuses_trailing_data_after_completed_root() {
        for root in ["{\n\"records\":[{}]}", "[\n{}]", "\"escaped \\\" quote\""] {
            serde_json::from_str::<serde_json::Value>(root).expect("valid complete root");
            for suffix in ["\tgarbage\n", " {}\n", "\r[]"] {
                for chunk in [1, 8 * 1024] {
                    let bytes = format!("{root}{suffix}").into_bytes();
                    let error =
                        match read_direct_request_frame(ChunkedNoEofReader::new(bytes, chunk)) {
                            Ok(_) => {
                                panic!("non-whitespace after a completed root must be refused")
                            }
                            Err(error) => error,
                        };
                    assert!(matches!(error, RequestReadError::TrailingData), "{error}");
                }
            }
        }
    }

    #[test]
    fn direct_request_frame_does_not_skip_an_empty_first_physical_line() {
        for first_line in [b"\n".as_slice(), b" \t\r\n"] {
            let later_request = b"{\"run\":{}}\n";
            let mut bytes = first_line.to_vec();
            bytes.extend_from_slice(later_request);
            let frame = read_direct_request_frame(ChunkedNoEofReader::new(bytes, 8 * 1024))
                .expect("empty frame is delivered to the strict decoder, not skipped");
            assert_eq!(frame.request, &first_line[..first_line.len() - 1]);
            assert!(serde_json::from_slice::<serde_json::Value>(&frame.request).is_err());
            assert_eq!(frame.leftover, later_request);
        }
    }

    #[test]
    fn direct_request_frame_preserves_escape_parity_across_8_kib_reads() {
        let control = b"{\"protocol_version\":2,\"command_id\":\"escapes\",\"command\":{\"type\":\"cancel\"}}\n";
        for slashes in [1, 2, 3, 4] {
            let mut request = b"{\n\"text\":\"".to_vec();
            request.resize(8 * 1024 - 1, b'x');
            request.extend_from_slice(&vec![b'\\'; slashes]);
            request.push(b'"');
            if slashes % 2 == 1 {
                request.extend_from_slice(b" still string data } ] [ {");
                request.push(b'"');
            }
            request.push(b'}');
            serde_json::from_slice::<serde_json::Value>(&request)
                .expect("odd/even escaped-quote fixture is complete valid JSON");
            let mut bytes = request.clone();
            bytes.push(b'\n');
            bytes.extend_from_slice(control);
            let frame = read_direct_request_frame(ChunkedNoEofReader::new(bytes, 8 * 1024))
                .expect("escape parity survives the read boundary");
            assert_eq!(frame.request, request);
            assert_eq!(frame.leftover, control);
        }
    }

    #[test]
    fn direct_request_frame_counts_internal_lf_and_final_delimiter_at_the_limit() {
        let mut bytes = b"{\n\"padding\":\"".to_vec();
        bytes.resize(MAX_EXECUTE_REQUEST_BYTES - 3, b'x');
        bytes.extend_from_slice(b"\"}\n");
        assert_eq!(bytes.len(), MAX_EXECUTE_REQUEST_BYTES);
        let frame = read_direct_request_frame(io::Cursor::new(&bytes))
            .expect("internal and framing LF both count toward the inclusive cap");
        assert_eq!(frame.request, bytes[..bytes.len() - 1]);
        assert!(frame.leftover.is_empty());
        drop(frame);

        // Replace the delimiter with JSON whitespace: the same completed text
        // still fits as an EOF-final frame, but adding LF now exceeds the cap.
        *bytes.last_mut().unwrap() = b' ';
        let frame = read_direct_request_frame(io::Cursor::new(&bytes))
            .expect("multiline EOF-final text exactly at the cap");
        assert_eq!(frame.request, bytes);
        assert!(frame.leftover.is_empty());
        drop(frame);
        bytes.push(b'\n');
        let error = match read_direct_request_frame(io::Cursor::new(&bytes)) {
            Ok(_) => panic!("a framing LF one byte past the cap must be refused"),
            Err(error) => error,
        };
        assert!(matches!(error, RequestReadError::OverLimit), "{error}");
    }

    #[test]
    fn direct_request_frame_does_not_normalize_invalid_multiline_json() {
        for request in [
            b"{\n\"text\":\"unescaped\nnewline\"}".as_slice(),
            b"{\n\"text\":\"invalid UTF-8 \xff\"}",
            b"{\n]",
        ] {
            let mut bytes = request.to_vec();
            bytes.push(b'\n');
            let frame = read_direct_request_frame(ChunkedNoEofReader::new(bytes, 1))
                .expect("framing is not a substitute for strict JSON decoding");
            assert_eq!(frame.request, request);
            assert!(serde_json::from_slice::<serde_json::Value>(&frame.request).is_err());
        }
    }

    #[test]
    fn direct_request_frame_decodes_eof_terminated_final_frame() {
        // Pre-duplex close-after-write contract: a final frame with no
        // trailing newline still decodes, with nothing left over.
        let frame = read_direct_request_frame(io::Cursor::new(br#"{"run":{}}"#))
            .expect("EOF-terminated frame decodes");
        assert_eq!(frame.request, br#"{"run":{}}"#);
        assert!(frame.leftover.is_empty());
    }

    #[test]
    fn direct_request_frame_retries_an_interrupted_read() {
        // Baseline `Read` helper behavior (`read_to_end` retries
        // Interrupted): one EINTR cannot fail a run.
        let frame = read_direct_request_frame(RepeatingReader::interrupted_once(1))
            .expect("interrupted reads are retried");
        assert_eq!(frame.request, vec![0]);
        assert!(frame.leftover.is_empty());
    }

    #[test]
    fn direct_request_frame_refuses_the_byte_past_the_limit() {
        let over = vec![b'x'; MAX_EXECUTE_REQUEST_BYTES + 1];
        // `expect_err` would require `DirectRequestFrame: Debug`; the frame
        // carries raw request bytes, so match instead of deriving it.
        let error = match read_direct_request_frame(io::Cursor::new(over)) {
            Ok(_) => panic!("the byte past the request limit is refused"),
            Err(error) => error,
        };
        assert!(matches!(error, RequestReadError::OverLimit), "{error}");
        assert_eq!(
            error.to_string(),
            "run request exceeds the 64 MiB limit",
            "the single-sourced refusal text is pinned byte-exactly"
        );
    }

    #[test]
    fn direct_request_frame_refuses_a_newline_past_the_limit() {
        // The 64 MiB cap covers the whole first frame including its
        // terminating newline: a MAX-byte
        // payload plus its newline is over-limit even though the same
        // payload would fit as an EOF-terminated frame.
        let mut over = vec![b'x'; MAX_EXECUTE_REQUEST_BYTES];
        over.push(b'\n');
        let error = match read_direct_request_frame(io::Cursor::new(over)) {
            Ok(_) => panic!("a frame past the limit is refused, newline included"),
            Err(error) => error,
        };
        assert!(matches!(error, RequestReadError::OverLimit), "{error}");
    }

    #[test]
    fn direct_request_frame_accepts_a_request_exactly_at_the_limit() {
        // Exact boundary: payload MAX-1 plus the terminating newline is a
        // MAX-byte frame, the largest accepted newline-terminated request.
        let mut at_limit = vec![b'x'; MAX_EXECUTE_REQUEST_BYTES - 1];
        at_limit.push(b'\n');
        let frame = read_direct_request_frame(io::Cursor::new(at_limit))
            .expect("a request exactly at the limit decodes");
        assert_eq!(frame.request.len(), MAX_EXECUTE_REQUEST_BYTES - 1);
        assert!(frame.leftover.is_empty());
    }
}

// Environment variable naming the archive the controller published for workers.
#[cfg(feature = "distributed")]
use aiperf_core::config::model::runtime::PREPARED_CORPUS_PATH_ENV;

/// Validate a same-host environment-path corpus before this worker starts work.
///
/// This path has no independently authenticated announcement. Bounded zstd
/// decoding and the AIPRI self-hash establish structural integrity, not a
/// controller-announced digest or length. HTTP delivery verifies those
/// independently before installing its runtime-only snapshot.
#[cfg(feature = "distributed")]
fn verify_published_corpus(path: &std::path::Path) -> anyhow::Result<()> {
    let file = aiperf_core::fsio::artifact_file::open_no_follow(path)
        .context("reading prepared corpus")?;
    let byte_len = file.metadata().context("stat prepared corpus")?.len();
    let bytes = aiperf_core::fsio::artifact_file::read_open_file_bounded(file, byte_len)
        .context("reading prepared corpus")?;
    let decoded = aiperf_workloads::precache::decompress_delivery_snapshot(&bytes)
        .context("refusing prepared corpus: bounded zstd decode failed")?;
    let snapshot = aiperf_engine::phase::precache::RuntimePreparedInputSnapshot::decode(&decoded)
        .context("refusing prepared corpus: snapshot integrity validation failed")?;
    snapshot
        .validate_corpus()
        .context("refusing prepared corpus: resolved corpus metadata validation failed")?;
    tracing::debug!(
        path = %path.display(),
        bytes = bytes.len(),
        "validated local prepared corpus framing, self-hash, and resolved metadata; no announcement binding"
    );
    Ok(())
}

#[cfg(all(test, feature = "distributed"))]
mod prepared_corpus_gate_tests {
    use super::*;

    /// Prepared-corpus refusals that need no live
    /// cluster: an absent archive, an empty archive, and a body that is not a
    /// prepared corpus at all. Each must fail rather than fall through to a local
    /// lowering, because a silent fallback would hide the distribution fault behind
    /// exactly the per-worker rebuild this path exists to remove.
    #[test]
    fn an_absent_archive_fails_closed() {
        let directory = std::env::temp_dir().join(format!(
            "aiperf-prepared-corpus-absent-{}",
            std::process::id()
        ));
        let error = verify_published_corpus(&directory.join("missing.tar.zst"))
            .expect_err("a missing archive must fail");
        assert!(
            error.to_string().contains("reading prepared corpus"),
            "{error}"
        );
    }

    #[test]
    fn an_empty_archive_fails_closed() {
        let path = std::env::temp_dir().join(format!(
            "aiperf-prepared-corpus-empty-{}.tar.zst",
            std::process::id()
        ));
        std::fs::write(&path, b"").expect("write empty archive");
        let error = verify_published_corpus(&path).expect_err("an empty archive must fail");
        let _ = std::fs::remove_file(&path);
        assert!(
            error.to_string().contains("refusing prepared corpus"),
            "{error}"
        );
    }

    #[test]
    fn valid_zstd_with_invalid_inner_snapshot_fails_closed() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("invalid-inner.aipri.zst");
        let mut file = std::fs::File::create(&path).unwrap();
        aiperf_workloads::precache::compress_delivery_snapshot(b"not an AIPRI snapshot", &mut file)
            .unwrap();
        let error = verify_published_corpus(&path).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("snapshot integrity validation failed")
        );
    }

    #[test]
    fn a_non_corpus_body_fails_closed() {
        let path = std::env::temp_dir().join(format!(
            "aiperf-prepared-corpus-junk-{}.tar.zst",
            std::process::id()
        ));
        std::fs::write(&path, b"not a prepared corpus").expect("write junk");
        let error = verify_published_corpus(&path).expect_err("junk must fail");
        let _ = std::fs::remove_file(&path);
        assert!(
            error.to_string().contains("refusing prepared corpus"),
            "{error}"
        );
    }
}
