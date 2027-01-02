// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf eval replay <SOURCE>`: whole-system recorded-agent replay built on
//! `aiperf profile`.
//!
//! The command resolves its source into a profile recorded-agent replay run
//! and drives profile's pipeline. An eval run directory binds through
//! `aiperf_eval::runs::replay` (integrity, journal-sealed membership, image
//! identity, environment restoration); every other `--graph-recording-source`
//! family passes through with its tools executed. Everything profile's replay
//! already has — every input family, concurrency, phases, pacing, the metrics
//! pipeline, exports, dashboard, resume — is inherited unchanged; the command
//! adds source binding, restored environments, declared dispositions, the
//! timing model, topology facts, and the backend-metadata sidecar.

use std::path::{Path, PathBuf};

use aiperf_core::config::model::dataset::{
    EvalReplayCacheIsolation, EvalRunReplayBinding, EvalRunReplayTrial,
};
use aiperf_core::fsio::compression::FrameEncoding;
use aiperf_eval::model::report::run_report::md_cell;
use aiperf_workloads::graph::replay::REPLAY_METRIC_FAMILIES;
use anyhow::Context as _;
use clap::Parser as _;
use serde::Serialize;

/// The topology document's schema tag.
pub const REPLAY_TOPOLOGY_SCHEMA: &str = "aiperf.replay-topology/1";

#[derive(Debug, clap::Parser)]
#[command(
    name = "replay",
    about = "Replay a recorded agent run against an endpoint with its tool environment restored"
)]
struct ReplayFlags {
    /// The replay source: an eval run directory, or any recorded-agent source
    /// family (recording, manifest, ATIF trajectory, imported session tree).
    source: PathBuf,
    /// Restrict replay to these trial identities
    /// (`<profile>/<task>/rep-<n>/trial-<m>`); repeatable.
    #[arg(long)]
    trial: Vec<String>,
    /// The endpoint under test (`--model-runtime`).
    #[arg(long)]
    model_runtime: String,
    /// Free-form host description stored verbatim with the run (`unknown`
    /// valid), matching the comparability contract.
    #[arg(long)]
    hardware: String,
    /// The served model id (default: the source's recorded id).
    #[arg(long)]
    model: Option<String>,
    /// Trials replayed simultaneously, each in its own Docker sandbox.
    #[arg(long, default_value_t = 1)]
    concurrency: u32,
    /// Unmeasured timing-warmup passes each replayed trace runs before its
    /// measured clock starts. The default single pass is the
    /// measurement-boundary warmup every replay runs; larger values lengthen
    /// it. Zero is rejected: the boundary warmup cannot be disabled.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..))]
    warmup_passes: u32,
    /// Retarget the tool sandbox image (`REF[@DIGEST]`); recorded and
    /// executed identities are both recorded. An eval run source requires a
    /// digest pin (`REF@sha256:<hex>`, or the bare `sha256:<hex>`
    /// configuration digest of a locally built task image): the restored
    /// environment refuses an unpinned retarget.
    #[arg(long)]
    image: Option<String>,
    /// Replay output directory (default: `<SOURCE>/replays/<timestamp>`).
    #[arg(long)]
    output: Option<PathBuf>,
    /// Inference-cache isolation policy.
    #[arg(long, default_value = "fresh")]
    cache_isolation: String,
    /// Operator attestation that the endpoint and the Docker daemon share one
    /// host; recorded as attested, never proven.
    #[arg(long)]
    attest_co_located: bool,
    /// Allow recorded tool commands to execute on the host without a Docker
    /// sandbox. Recorded commands are untrusted input; without this flag (or
    /// `--image`) a tools-on replay of an imported source refuses.
    #[arg(long)]
    allow_host_tools: bool,
    /// Resume an interrupted replay from the output directory's checkpoint:
    /// verified successful trials are skipped; a topology-facts change
    /// refuses the join rather than silently averaging segments.
    #[arg(long)]
    resume: bool,
}

/// The effective output directory for one replay invocation: `<source
/// dir>/replays/<timestamp>` for directory sources, beside the file for file
/// sources (a file path can never be a directory's parent).
fn output_dir(source: &Path, flags: &ReplayFlags) -> PathBuf {
    flags.output.clone().unwrap_or_else(|| {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let parent = if source.is_dir() {
            source.to_path_buf()
        } else {
            source
                .parent()
                .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
        };
        parent.join(format!("replays/{nanos}"))
    })
}

/// Write a file with create-new, no-follow semantics (the protected-root
/// contract for replay artifacts).
fn write_create_new(path: &Path, bytes: &[u8]) -> anyhow::Result<()> {
    use std::io::Write as _;
    #[cfg(unix)]
    let mut file = {
        use std::os::unix::fs::OpenOptionsExt as _;
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .mode(0o600)
            .open(path)
            .with_context(|| format!("creating {}", path.display()))?
    };
    #[cfg(not(unix))]
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .with_context(|| format!("creating {}", path.display()))?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

/// Atomically replace a file's contents: write a sibling temporary file with
/// no-follow semantics, fsync, then rename over the destination (the rename
/// replaces the directory entry itself, never following a link parked at the
/// destination). The one writer for replay artifacts that update in place.
fn write_atomic_replace(path: &Path, bytes: &[u8]) -> anyhow::Result<()> {
    use std::io::Write as _;
    let file_name = path
        .file_name()
        .ok_or_else(|| anyhow::anyhow!("{} has no file name", path.display()))?;
    let temporary = path.with_file_name(format!(".{}.tmp", file_name.to_string_lossy()));
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .mode(0o600);
    }
    let mut file = options
        .open(&temporary)
        .with_context(|| format!("creating {}", temporary.display()))?;
    file.write_all(bytes)?;
    file.sync_all()?;
    drop(file);
    std::fs::rename(&temporary, path)
        .with_context(|| format!("renaming {} over {}", temporary.display(), path.display()))?;
    Ok(())
}

/// Drive `aiperf eval replay`.
pub fn run(args: &[String]) -> anyhow::Result<i32> {
    let flags = match ReplayFlags::try_parse_from(crate::common::clap_output::invocation_argv(
        "aiperf eval replay",
        args,
    )) {
        Ok(flags) => flags,
        Err(error) => return Ok(crate::common::clap_output::clap_outcome(error)),
    };
    execute(&flags)
}

fn execute(flags: &ReplayFlags) -> anyhow::Result<i32> {
    let cache_isolation: EvalReplayCacheIsolation = flags
        .cache_isolation
        .parse()
        .map_err(|error| aiperf_core::terminal::output::usage_error(format!("{error}")))?;
    let source = flags
        .source
        .canonicalize()
        .with_context(|| format!("replay source {}", flags.source.display()))?;
    let output = output_dir(&source, flags);
    let is_eval_run = source.join("plan.json").is_file() && source.join("journal.jsonl").is_file();
    // The warm-policy refusal precedes binding: an eval run source has no
    // cache namespace to keep warm, and binding can be expensive.
    if cache_isolation == EvalReplayCacheIsolation::Warm && is_eval_run {
        return Err(aiperf_core::terminal::output::usage_error(
            "--cache-isolation warm is meaningless for eval run sources: they record no cache namespace",
        ));
    }
    let (dataset, binding) = if is_eval_run {
        let (repository_overrides, _retained_repository_cache) =
            match resolve_repository_overrides(&source)? {
                Some((mappings, retained)) => (Some(mappings), Some(retained)),
                None => (None, None),
            };
        let bound = aiperf_eval::runs::replay::bind_eval_run(
            &aiperf_eval::runs::replay::BindEvalRunRequest {
                run_dir: source.clone(),
                trial_filter: (!flags.trial.is_empty())
                    .then(|| flags.trial.iter().cloned().collect()),
                image_override: flags.image.clone(),
                repository_overrides,
            },
        )?;
        for exclusion in &bound.exclusions {
            aiperf_core::terminal::output::emit(&format!(
                "eval replay: excluded {}: {}\n",
                exclusion.key,
                exclusion_reason_label(&exclusion.reason)
            ))?;
        }
        if bound.trials.is_empty() {
            anyhow::bail!("eval replay: no eligible trials in {}", source.display());
        }
        let plan_bytes =
            aiperf_eval::source::read_bounded_lock(&source.join("plan.json"), 4 * 1024 * 1024)?;
        let plan_sha256 = {
            use sha2::{Digest as _, Sha256};
            format!("{:x}", Sha256::digest(&plan_bytes))
        };
        let docker = docker_topology();
        let (host_cpus, host_memory_bytes) = host_topology();
        let binding = EvalRunReplayBinding {
            schema: aiperf_core::config::model::dataset::EVAL_REPLAY_BINDING_SCHEMA.to_owned(),
            plan_digest: bound.plan_digest.clone(),
            plan_sha256,
            hardware: flags.hardware.clone(),
            topology: Some(aiperf_core::config::model::dataset::EvalRunReplayTopology {
                // The recorded authority is evidence: it persists into
                // replay-binding.json, the generated config's evalRun block,
                // every program's comparability annotations, and the
                // checkpoint's resume identity, so it never carries
                // credentials. The engine still receives the real URL through
                // the `--url` CLI overlay for the connection itself.
                endpoint_authority: Some(aiperf_core::model::exchange::redact::redact_url(
                    &flags.model_runtime,
                )),
                docker_daemon: Some(docker.daemon),
                docker_platform: docker.platform,
                host_cpus,
                host_memory_bytes,
                concurrency: Some(flags.concurrency),
            }),
            cache_isolation,
            trials: {
                let mut trials = Vec::with_capacity(bound.trials.len());
                for trial in &bound.trials {
                    trials.push(EvalRunReplayTrial {
                        trial: trial.key.to_string(),
                        trial_dir: trial.run_relative_dir.clone(),
                        trajectory_sha256: trial.trajectory_sha256.clone(),
                        recorded_image: trial.recorded_image.clone(),
                        executed_image: trial.executed_image.clone(),
                        verify_incomplete: trial.verify_incomplete,
                        environment: trial.environment_json()?,
                        workspace_source: trial
                            .environment
                            .workspace_source
                            .as_ref()
                            .map(|path| path.to_string_lossy().into_owned()),
                    });
                }
                trials
            },
        };
        (
            eval_run_dataset(&source, binding.clone(), flags)?,
            Some((bound, binding)),
        )
    } else {
        (pass_through_dataset(&source, flags)?, None)
    };
    // The replay phase declares no stop: a recorded corpus is finite, the
    // runtime bounds the phase at its program count (on --resume, at the
    // trials the checkpoint filter leaves unfinished), and the validator
    // exempts recorded-replay corpora from the declared-stop rule. A
    // synthetic duration backstop would only mask a wedged run behind a
    // believable failure a day later.
    std::fs::create_dir_all(&output).with_context(|| format!("creating {}", output.display()))?;
    let model = resolve_model(flags, binding.as_ref().map(|(bound, _)| bound))?;
    // On --resume the prior run's evidence files are not archive-owned, so a
    // refused join must never overwrite them: the generated config is staged
    // beside the real path (the engine reads the staged copy) and the
    // topology/binding writes are deferred; only an accepted, completed run
    // promotes them. A refusal deletes the staged config and leaves
    // replay-config.yaml, topology.json, and replay-binding.json untouched.
    let staged_config = flags
        .resume
        .then(|| output.join("replay-config.staged.yaml"));
    let config_path = staged_config
        .clone()
        .unwrap_or_else(|| output.join("replay-config.yaml"));
    write_replay_config(&config_path, &dataset, flags, &model, flags.resume)?;

    let argv = vec![
        "--config".to_owned(),
        config_path.to_string_lossy().into_owned(),
        "--url".to_owned(),
        flags.model_runtime.clone(),
        "--endpoint-type".to_owned(),
        "chat".to_owned(),
        "--concurrency".to_owned(),
        flags.concurrency.to_string(),
        "--artifact-dir".to_owned(),
        output.to_string_lossy().into_owned(),
    ];
    if !flags.resume {
        write_topology(
            &output,
            flags,
            binding.as_ref().map(|(_, binding)| binding),
            false,
        )?;
        if let Some((bound, binding)) = &binding {
            write_binding_evidence(&output, bound, binding, false)?;
        }
    }
    // The backend-metadata harvest brackets the measured work: start facts
    // before, the end Prometheus snapshot after. It is best-effort and never
    // fails the run (the whole-system replay record's sidecar contract).
    let harvest_runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("building the endpoint metadata harvest runtime")?;
    let mut endpoint_metadata =
        harvest_runtime.block_on(backend_metadata::harvest_start(&flags.model_runtime));
    let result = crate::profile::run(&argv);
    harvest_runtime.block_on(backend_metadata::harvest_end(
        &flags.model_runtime,
        &mut endpoint_metadata,
    ));
    if let Err(error) = backend_metadata::merge_into_artifact(&output, &endpoint_metadata) {
        tracing::warn!(error = %format!("{error:#}"), "backend metadata sidecar merge failed (never run-fatal)");
    }
    if let Some(staged) = &staged_config {
        // profile::run returns Ok(exit_code): promote only when the engine
        // accepted the join AND the run completed successfully (Ok(0)). A
        // refused resume (nonzero exit) deletes the staged config and leaves
        // the prior run's evidence untouched.
        if matches!(&result, Ok(code) if *code == 0) {
            // The engine accepted the join and the run completed: promote the
            // staged config and replace the run evidence with this segment's
            // facts (the rename replaces the directory entry itself, never
            // following a link parked at the destination).
            std::fs::rename(staged, output.join("replay-config.yaml")).with_context(|| {
                format!(
                    "promoting {} over the prior replay-config.yaml",
                    staged.display()
                )
            })?;
            write_topology(
                &output,
                flags,
                binding.as_ref().map(|(_, binding)| binding),
                true,
            )?;
            if let Some((bound, binding)) = &binding {
                write_binding_evidence(&output, bound, binding, true)?;
                merge_run_denominators(&output, bound.trials.len());
            }
        } else {
            let _ = std::fs::remove_file(staged);
        }
    } else if let Some((bound, _)) = &binding {
        merge_run_denominators(&output, bound.trials.len());
    }
    result
}

/// The served model id: `--model`, else the source's recorded id (the eval
/// run's endpoint profile, or an ATIF document's recorded agent model; a
/// multi-profile source requires `--model`).
fn resolve_model(
    flags: &ReplayFlags,
    binding: Option<&aiperf_eval::runs::replay::BoundEvalReplay>,
) -> anyhow::Result<String> {
    if let Some(model) = &flags.model {
        return Ok(model.clone());
    }
    let Some(bound) = binding else {
        if let Some(model) = recorded_atif_model(&flags.source) {
            return Ok(model);
        }
        return Err(aiperf_core::terminal::output::usage_error(
            "--model is required: the source records no model id the replay can \
             use (native trajectories carry none; mini-SWE recordings carry one \
             but replay does not read it; ATIF documents default from their \
             recorded agent model)",
        ));
    };
    let profiles = &bound.plan.config.endpoint_profiles;
    let mut values = profiles.values();
    let model = &match (values.next(), values.next()) {
        (Some(profile), None) => profile,
        _ => {
            return Err(aiperf_core::terminal::output::usage_error(format!(
                "--model is required: the source records {} endpoint profiles",
                profiles.len()
            )));
        }
    }
    .model;
    if model.trim().is_empty() {
        return Err(aiperf_core::terminal::output::usage_error(
            "--model is required: the source's endpoint profile records no model id",
        ));
    }
    Ok(model.clone())
}

/// An ATIF source's recorded agent model id, from the document's
/// `agent.model_name`; absent for every other source family or shape, and
/// absent for a document over the size cap.
fn recorded_atif_model(source: &Path) -> Option<String> {
    if sniff_source_format(source) != "harbor_atif" {
        return None;
    }
    const CAP: u64 = 64 * 1024 * 1024;
    let bytes = std::fs::read(source).ok()?;
    if bytes.len() as u64 > CAP {
        return None;
    }
    let value: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
    let model = value.get("agent")?.get("model_name")?.as_str()?.trim();
    (!model.is_empty()).then(|| model.to_owned())
}

/// The typed Config v2 dataset for a bound eval run.
fn eval_run_dataset(
    source: &Path,
    binding: EvalRunReplayBinding,
    flags: &ReplayFlags,
) -> anyhow::Result<serde_json::Value> {
    Ok(serde_json::json!({
        "name": "replay",
        "type": "file",
        "path": source,
        "format": "agent_recording",
        "sampling": "sequential",
        "graph": {
            "sourceFormat": "eval_run",
            "executeTools": true,
            "emitWarmup": true,
            "warmupPasses": flags.warmup_passes,
            "resume": flags.resume,
            "evalRun": binding,
        },
    }))
}

/// The Config v2 dataset for every other recorded-agent source family:
/// profile's own discovery drives them, with tools executed. The declared
/// cache-isolation policy travels; `warm` is refused at preparation because
/// these sources record no cache namespace.
fn pass_through_dataset(source: &Path, flags: &ReplayFlags) -> anyhow::Result<serde_json::Value> {
    let format = sniff_source_format(source);
    let mut graph = serde_json::json!({
        "sourceFormat": format,
        "executeTools": true,
        "emitWarmup": true,
        "warmupPasses": flags.warmup_passes,
        "cacheIsolation": flags.cache_isolation,
        "hardware": flags.hardware,
        "resume": flags.resume,
    });
    if flags.allow_host_tools {
        graph["allowHostTools"] = serde_json::Value::Bool(true);
    }
    // A Mini-SWE-Agent recording resolves its task assets against the
    // recording's own directory. Set it only here: ATIF and trajectory
    // sources need replay_root unset (this command names their formats
    // explicitly from its own content sniff; the engine's auto route also
    // admits detected ATIF `.json` documents).
    if format == "mini_swe_agent"
        && let Some(parent) = source.parent()
    {
        graph["replayRoot"] = serde_json::Value::String(parent.to_string_lossy().into_owned());
    }
    if let Some(image) = &flags.image {
        // The PinchBench family resolves its sandbox image from pinch_image;
        // every other tool-executing family takes tool_image (a pinch_image
        // set there is rejected).
        if format == "mini_swe_agent" {
            graph["pinchImage"] = serde_json::Value::String(image.clone());
        } else {
            graph["toolImage"] = serde_json::Value::String(image.clone());
        }
    }
    Ok(serde_json::json!({
        "name": "replay",
        "type": "file",
        "path": source,
        "format": "agent_recording",
        "sampling": "sequential",
        "graph": graph,
    }))
}

/// Whether `source` names a JSON recording document, compressed or not.
///
/// A `.json.gz` member is deliberately not matched: the sniff never accepted
/// it, so admitting it here would be a behavior change beyond the compressed
/// member this repository stores.
fn is_json_document(source: &Path) -> bool {
    let name = source
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default();
    name.ends_with(".json") || name.ends_with(".json.zst")
}

/// Bytes of a recording's decoded head the format sniff inspects.
const SNIFF_BYTES: u64 = 8192;

/// Read a bounded prefix of `source`, decompressing a zstd member.
///
/// The sniff must see the document, not the frame. A streaming decoder over
/// the file avoids materializing a whole recording just to read its first
/// marker, and bounds the output rather than the input so a truncated read
/// cannot be mistaken for a decode failure.
fn read_sniff_prefix(source: &Path) -> Option<Vec<u8>> {
    use std::io::BufRead as _;

    let mut reader = std::io::BufReader::new(std::fs::File::open(source).ok()?);
    let is_zstd = reader.fill_buf().is_ok_and(FrameEncoding::is_zstd);
    let mut prefix = Vec::new();
    if is_zstd {
        let decoder = zstd::stream::read::Decoder::new(reader).ok()?;
        read_bounded_prefix(decoder, &mut prefix)?;
    } else {
        read_bounded_prefix(reader, &mut prefix)?;
    }
    Some(prefix)
}

/// Read at most [`SNIFF_BYTES`] of `reader` into `prefix`.
fn read_bounded_prefix(reader: impl std::io::Read, prefix: &mut Vec<u8>) -> Option<()> {
    use std::io::Read as _;

    std::io::Read::take(reader, SNIFF_BYTES)
        .read_to_end(prefix)
        .ok()?;
    Some(())
}

/// The source format the discovery needs spelled out: trajectory imports are
/// explicit-only, so a trajectory trial directory (`trajectory.jsonl` plus
/// its blob store) or a trajectory-shaped `.jsonl` must be named; a
/// Mini-SWE-Agent recording is named by its `format` marker, and an ATIF
/// `.json` document by its schema marker. Everything else the content
/// detection resolves itself (Claude/Codex sessions).
fn sniff_source_format(source: &Path) -> &'static str {
    use std::io::BufRead;
    if source.is_dir() {
        return if source.join("trajectory.jsonl").is_file() && source.join("blobs").is_dir() {
            "aiperf_trajectory"
        } else {
            "auto"
        };
    }
    // A `.json` document naming the Mini-SWE-Agent recording format is
    // spelled out so replay-root and image handling keep the strict recording
    // contract. A zstd-compressed member is the same document, so it is
    // decoded before the sniff — reading
    // the frame instead would miss the marker and silently downgrade the
    // format to `auto`, which retargets `--image` from the PinchBench sandbox
    // image to `toolImage` and refuses the replay.
    if is_json_document(source)
        && let Some(prefix) = read_sniff_prefix(source)
    {
        let prefix = prefix.as_slice();
        if prefix
            .windows(b"\"mini-swe-agent-recording".len())
            .any(|window| window == b"\"mini-swe-agent-recording")
        {
            return "mini_swe_agent";
        }
        // ATIF is a single JSON document, not a record stream: the command
        // names the format its schema marker proves; shared Auto discovery
        // admits the same detected `.json` shape.
        if prefix
            .windows(b"\"schema_version\": \"ATIF-".len())
            .any(|window| window == b"\"schema_version\": \"ATIF-")
            || prefix
                .windows(b"\"schema_version\":\"ATIF-".len())
                .any(|window| window == b"\"schema_version\":\"ATIF-")
        {
            return "harbor_atif";
        }
        return "auto";
    }
    let is_jsonl = source
        .extension()
        .is_some_and(|extension| extension == "jsonl");
    if !is_jsonl {
        return "auto";
    }
    let Ok(file) = std::fs::File::open(source) else {
        return "auto";
    };
    // Bounded: the sniff reads at most 1 MiB of an untrusted document; a
    // single unterminated line can never grow a String without bound.
    let mut reader = std::io::BufReader::new(std::io::Read::take(file, 1024 * 1024));
    let mut line = String::new();
    for _ in 0..16 {
        line.clear();
        let Ok(read) = reader.read_line(&mut line) else {
            return "auto";
        };
        if read == 0 {
            return "auto";
        }
        if line.trim().is_empty() {
            continue;
        }
        let is_trajectory = serde_json::from_str::<serde_json::Value>(&line)
            .ok()
            .is_some_and(|value| {
                value.as_object().is_some_and(|object| {
                    object.get("seq").is_some_and(serde_json::Value::is_number)
                        && object.get("path").is_some_and(serde_json::Value::is_array)
                        && object
                            .get("at_ns")
                            .is_some_and(serde_json::Value::is_number)
                        && object
                            .get("event")
                            .and_then(serde_json::Value::as_object)
                            .is_some_and(|event| event.len() == 1)
                })
            });
        return if is_trajectory {
            "aiperf_trajectory"
        } else {
            "auto"
        };
    }
    "auto"
}

/// Write the resolved Config v2 the profile run consumes (its own artifact
/// contract persists it as `input_config` provenance).
fn write_replay_config(
    path: &Path,
    dataset: &serde_json::Value,
    flags: &ReplayFlags,
    model: &str,
    replace: bool,
) -> anyhow::Result<()> {
    let profiling = serde_json::json!({
        "type": "concurrency",
        "concurrency": flags.concurrency,
        // Never `sessions`/`duration`/`requests`: a count bound truncates or
        // recycles the recorded corpus, and a wall-clock backstop masks a
        // wedged run behind a late failure. The runtime bounds the phase at
        // the corpus itself; the validator exempts recorded-replay corpora
        // from the declared-stop rule.
    });
    let document = serde_json::json!({
        "schemaVersion": "2.0",
        "benchmark": {
            "model": model,
            "tokenizer": {
                "name": "builtin",
            },
            "endpoint": {
                // The persisted config is evidence: only the redacted URL is
                // recorded. The connection URL travels separately through the
                // `--url` argv overlay, which supersedes the file value.
                "url": aiperf_core::model::exchange::redact::redact_url(&flags.model_runtime),
                "type": "chat",
                "streaming": true,
            },
            "dataset": dataset,
            "profiling": profiling,
            "artifacts": {
                "records": ["jsonl"],
                "raw": true,
            },
        },
        "runtime": {
            "workers": 1,
            "ui": "none",
        },
    });
    let yaml = serde_yaml::to_string(&document)?;
    // A resume re-writes the same config path; a fresh run's create-new is
    // the protected-root contract.
    if replace {
        write_atomic_replace(path, yaml.as_bytes())
    } else {
        write_create_new(path, yaml.as_bytes())
    }
    .with_context(|| format!("writing {}", path.display()))
}

fn exclusion_reason_label(reason: &aiperf_eval::runs::replay::EvalReplayExclusionReason) -> String {
    use aiperf_eval::runs::replay::EvalReplayExclusionReason as R;
    match reason {
        R::Unsealed => "unsealed".to_owned(),
        R::TrajectoryRefused(code) => format!("trajectory_refused({code})"),
        R::MissingImageIdentity => "missing_image_identity".to_owned(),
        R::SubagentSessionsUnsupported => "subagent_sessions_unsupported".to_owned(),
        R::RestorationUnavailable(detail) => format!("restoration_unavailable({detail})"),
    }
}

/// Resolve locked-URL repository mappings through the fetch cache when the
/// stored config leaves them unmapped and allows fetching. The binding itself
/// never fetches; the composition layer resolves the cache mapping it needs.
///
/// The stored config comes from the binding's own reader, so the mappings
/// this resolves are validated and run-relative paths are already absolutized
/// against the run directory (never the process working directory).
fn resolve_repository_overrides(run_dir: &Path) -> anyhow::Result<Option<RepositoryOverrides>> {
    let config = aiperf_eval::runs::replay::read_stored_config(run_dir)?;
    let aiperf_eval::capture::run_config::DatasetConfig::Harbor {
        repositories,
        fetch,
        max_source_bytes,
        max_source_entries,
        ..
    } = &config.dataset
    else {
        return Ok(None);
    };
    let lock =
        aiperf_eval::model::wire::executable_dataset::ExecutableDatasetLock::from_json_bytes(
            &aiperf_eval::source::read_bounded_lock(&run_dir.join("dataset.lock.json"), u64::MAX)?,
        )
        .map_err(|error| {
            anyhow::anyhow!(
                "reading {}: {error}",
                run_dir.join("dataset.lock.json").display()
            )
        })?;
    let lock = match lock {
        aiperf_eval::model::wire::executable_dataset::ExecutableDatasetLock::V1(lock) => lock,
        aiperf_eval::model::wire::executable_dataset::ExecutableDatasetLock::V2(lock) => {
            #[cfg(not(unix))]
            {
                let _ = (lock, max_source_bytes, max_source_entries);
                anyhow::bail!("Hub source restoration requires Unix source custody");
            }
            #[cfg(unix)]
            {
                let mut options = aiperf_eval::source::cache::CacheOptions::from_env()?;
                options.offline = !fetch;
                options.allow_full_tree = true;
                let mappings = repositories
                    .iter()
                    .map(|(url, path)| {
                        path.to_str()
                            .map(|path| (url.clone(), path.to_owned()))
                            .ok_or_else(|| anyhow::anyhow!("dataset repository path must be UTF-8"))
                    })
                    .collect::<anyhow::Result<std::collections::HashMap<_, _>>>()?;
                let hub = super::hub::client_for(lock.release(), options.offline)?;
                aiperf_eval::source::selected::reacquire(
                    &hub,
                    &lock,
                    &options,
                    aiperf_eval::model::wire::import::HarborDatasetSourceLimits {
                        bytes: *max_source_bytes,
                        entries: *max_source_entries,
                    },
                    &mappings,
                    None,
                )
                .context("resolving locked Hub task sources for replay")?;
                return Ok(None);
            }
        }
    };
    let fully_mapped = lock
        .metadata()
        .members()
        .iter()
        .all(|member| repositories.contains_key(member.git_url()));
    if fully_mapped {
        return Ok(None);
    }
    if !fetch {
        return Ok(None);
    }
    let mappings = repositories
        .iter()
        .map(|(url, path)| {
            let path = path.to_str().ok_or_else(|| {
                anyhow::anyhow!("dataset repository path for {url} must be UTF-8")
            })?;
            Ok(format!("{url}={path}"))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let resolved = aiperf_eval::source::acquire_repositories(lock.metadata(), &mappings, *fetch)
        .context("resolving locked task repositories for replay")?;
    let mappings = resolved
        .mappings
        .iter()
        .map(|(url, path)| (url.clone(), PathBuf::from(path)))
        .collect();
    Ok(Some((mappings, resolved)))
}

/// The fetch-cache resolution retained for the replay's lifetime: cache-miss
/// clones live in private tempdirs owned here.
type RepositoryOverrides = (
    std::collections::BTreeMap<String, PathBuf>,
    aiperf_eval::source::Repositories,
);

/// Best-effort endpoint metadata harvest for the backend-metadata sidecar:
/// the portable `/v1/models` surface plus engine diagnostics and Prometheus
/// counter snapshots. Every probe is credential-stripped (no headers),
/// deadline-bounded, and failure-proof — a replay never fails because a
/// diagnostic surface is absent.
mod backend_metadata {
    use std::collections::BTreeMap;
    use std::time::Duration;

    use serde::Serialize;

    /// Per-request probe deadline.
    const PROBE_TIMEOUT: Duration = Duration::from_secs(2);
    /// Bounded body retained per JSON surface.
    const BODY_CAP: usize = 64 * 1024;
    /// Bounded body retained for the Prometheus text surface: a real vLLM
    /// `/metrics` exposition runs hundreds of KiB of families, and dropping
    /// it would silently erase the comparability snapshot.
    const METRICS_BODY_CAP: usize = 4 * 1024 * 1024;

    /// The engine diagnostic surfaces probed, in probe order: vLLM, Ollama,
    /// llama.cpp, SGLang, TGI (LM Studio answers the portable surface).
    const ENGINE_SURFACES: &[(&str, &str)] = &[
        ("vllm_version", "/version"),
        ("ollama_version", "/api/version"),
        ("ollama_processes", "/api/ps"),
        ("llamacpp_props", "/props"),
        ("sglang_server_info", "/get_server_info"),
        ("sglang_model_info", "/get_model_info"),
        ("tgi_info", "/info"),
    ];

    /// The endpoint facts one replay run harvested.
    #[derive(Serialize, Default)]
    pub struct EndpointMetadata {
        /// The portable model list, when `/v1/models` answered.
        #[serde(skip_serializing_if = "Option::is_none")]
        pub models: Option<serde_json::Value>,
        /// Engine diagnostic surfaces that answered, by surface name.
        #[serde(skip_serializing_if = "BTreeMap::is_empty")]
        pub engine: BTreeMap<String, serde_json::Value>,
        /// Prometheus counter snapshots, when the endpoint exposes them.
        #[serde(skip_serializing_if = "Option::is_none")]
        pub prometheus: Option<PrometheusSnapshot>,
    }

    /// Bounded Prometheus counter snapshots; server-wide counters, never
    /// per-trial measurements.
    #[derive(Serialize)]
    pub struct PrometheusSnapshot {
        /// The counter snapshot taken before the measured work.
        pub start: String,
        /// The counter snapshot taken after the measured work, when the
        /// endpoint still answered.
        #[serde(skip_serializing_if = "Option::is_none")]
        pub end: Option<String>,
        /// Always `server_wide`: these counters cover the whole endpoint,
        /// not this replay's trials.
        pub scope: &'static str,
    }

    /// Remove any userinfo credential from an endpoint URL for PROBING: the
    /// metadata probes connect anonymously — a replay never sends endpoint
    /// credentials to the diagnostic surfaces. This deliberately strips
    /// rather than redacts: [`aiperf_core::model::exchange::redact::redact_url`] (used for
    /// every RECORDED copy) would leave a `<redacted>@` userinfo marker that
    /// reqwest would still turn into a bogus `Authorization: Basic` header.
    pub fn strip_userinfo(url: &str) -> String {
        let Some(scheme_end) = url.find("://") else {
            return url.to_owned();
        };
        let rest = &url[scheme_end + 3..];
        let host_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
        let host = &rest[..host_end];
        let Some(at) = host.rfind('@') else {
            return url.to_owned();
        };
        format!(
            "{}{}{}",
            &url[..scheme_end + 3],
            &host[at + 1..],
            &rest[host_end..]
        )
    }

    /// The probe client: loopback probes bypass ambient proxies and never
    /// follow redirects. A client that cannot build fails the whole sidecar
    /// (best-effort: the replay itself never fails).
    ///
    /// The probes share the replayed run's TLS policy. The replay authors no
    /// endpoint TLS material, so that policy is the shared transport-SDK trust
    /// store (with `SSL_CERT_FILE`/`SSL_CERT_DIR` replacing it fail-closed) and
    /// the host-local `AIPERF_HTTP_SSL_VERIFY` opt-out the run itself honors.
    /// An unparseable opt-out skips an `https` endpoint's probes rather than
    /// guessing; the run rejects that value itself. reqwest refuses to build
    /// if it cannot use the rustls policy, so a mismatch never reverts to its
    /// WebPKI roots. A plaintext endpoint never handshakes (the probes share
    /// its scheme and refuse redirects), so it neither reads the opt-out nor
    /// loads the trust store, and its client carries no anchors.
    fn client(endpoint: &str) -> Option<reqwest::Client> {
        let builder = reqwest::Client::builder()
            .timeout(PROBE_TIMEOUT)
            .redirect(reqwest::redirect::Policy::none())
            .no_proxy();
        let is_plaintext = url::Url::parse(endpoint).is_ok_and(|url| url.scheme() == "http");
        let builder = if is_plaintext {
            builder.tls_built_in_root_certs(false)
        } else {
            let ssl_verify =
                match aiperf_workloads::resolve::options::config::env::host_ssl_verify() {
                    Ok(ssl_verify) => ssl_verify,
                    Err(error) => {
                        tracing::debug!(%error, "skipping backend metadata probes");
                        return None;
                    }
                };
            let tls = aiperf_core::transport_sdk::tls::client_config(
                ssl_verify,
                vec![b"h2".to_vec(), b"http/1.1".to_vec()],
            );
            builder.use_preconfigured_tls((*tls).clone())
        };
        builder.build().ok()
    }

    /// Read a response body within the cap; over-cap bodies are absent, never
    /// truncated into evidence.
    async fn read_body_capped(response: reqwest::Response, cap: usize) -> Option<Vec<u8>> {
        let mut body = Vec::new();
        let mut response = response;
        loop {
            match response.chunk().await {
                Ok(Some(chunk)) => {
                    if body.len() + chunk.len() > cap {
                        return None;
                    }
                    body.extend_from_slice(&chunk);
                }
                Ok(None) => return Some(body),
                Err(_) => return None,
            }
        }
    }

    /// One bounded JSON probe: a 2xx JSON body within the cap, absent otherwise.
    async fn get_json(
        client: &reqwest::Client,
        base: &str,
        path: &str,
    ) -> Option<serde_json::Value> {
        let response = client.get(format!("{base}{path}")).send().await.ok()?;
        if !response.status().is_success() {
            return None;
        }
        serde_json::from_slice(&read_body_capped(response, BODY_CAP).await?).ok()
    }

    /// One bounded text probe: a 2xx text body within the cap.
    async fn get_text(client: &reqwest::Client, base: &str, path: &str) -> Option<String> {
        get_text_capped(client, base, path, BODY_CAP).await
    }

    /// One bounded text probe with an explicit cap.
    async fn get_text_capped(
        client: &reqwest::Client,
        base: &str,
        path: &str,
        cap: usize,
    ) -> Option<String> {
        let response = client.get(format!("{base}{path}")).send().await.ok()?;
        if !response.status().is_success() {
            return None;
        }
        String::from_utf8(read_body_capped(response, cap).await?).ok()
    }

    /// One bounded probe that accepts JSON or text bodies.
    async fn get_json_or_text(
        client: &reqwest::Client,
        base: &str,
        path: &str,
    ) -> Option<serde_json::Value> {
        if let Some(json) = get_json(client, base, path).await {
            return Some(json);
        }
        get_text(client, base, path)
            .await
            .map(serde_json::Value::String)
    }

    /// The Prometheus surface is probed on the API base first, then the
    /// origin root: engines that mount it outside the API path still answer.
    async fn get_metrics_text(client: &reqwest::Client, endpoint: &str) -> Option<String> {
        let base = endpoint.trim_end_matches('/');
        if let Some(text) = get_text_capped(client, base, "/metrics", METRICS_BODY_CAP).await {
            return Some(text);
        }
        let origin = base
            .find("://")
            .map(|scheme| {
                let rest = &base[scheme + 3..];
                let host_end = rest.find('/').unwrap_or(rest.len());
                &base[..scheme + 3 + host_end]
            })
            .unwrap_or(base);
        if origin == base {
            return None;
        }
        get_text_capped(client, origin, "/metrics", METRICS_BODY_CAP).await
    }

    /// Harvest the start-of-run endpoint facts.
    pub async fn harvest_start(endpoint: &str) -> EndpointMetadata {
        let endpoint = strip_userinfo(endpoint);
        let base = endpoint.trim_end_matches('/');
        let Some(client) = client(&endpoint) else {
            return EndpointMetadata::default();
        };
        let models = get_json(&client, base, "/models").await;
        let mut engine = BTreeMap::new();
        for (name, path) in ENGINE_SURFACES {
            if let Some(body) = get_json_or_text(&client, base, path).await {
                engine.insert((*name).to_owned(), body);
            }
        }
        let prometheus =
            get_metrics_text(&client, &endpoint)
                .await
                .map(|start| PrometheusSnapshot {
                    start,
                    end: None,
                    scope: "server_wide",
                });
        EndpointMetadata {
            models,
            engine,
            prometheus,
        }
    }

    /// Attach the end-of-run Prometheus snapshot, when still exposed.
    pub async fn harvest_end(endpoint: &str, metadata: &mut EndpointMetadata) {
        if let Some(prometheus) = metadata.prometheus.as_mut()
            && let Some(client) = client(endpoint)
        {
            prometheus.end = get_metrics_text(&client, &strip_userinfo(endpoint)).await;
        }
    }

    /// Merge the harvested endpoint facts into the profile run's
    /// backend-metadata artifact (preserving its tool-backend section).
    ///
    /// A missing artifact is initialized. An existing one is read through the
    /// shared bounded no-follow reader; a file that cannot be read (including
    /// a symlink, non-regular file or oversize file), cannot be parsed, or is
    /// not a JSON object is left unchanged and returned as an error naming the
    /// path.
    pub fn merge_into_artifact(
        artifact_dir: &std::path::Path,
        metadata: &EndpointMetadata,
    ) -> anyhow::Result<()> {
        let path = artifact_dir.join("backend-metadata.json");
        let mut document = super::read_optional_compare_json(&path)?
            .unwrap_or_else(|| serde_json::json!({"schema_version": 1}));
        let Some(object) = document.as_object_mut() else {
            anyhow::bail!(
                "backend-metadata artifact {} is not a JSON object",
                path.display()
            );
        };
        object.insert("endpoint".to_owned(), serde_json::to_value(metadata)?);
        let bytes = serde_json::to_vec_pretty(&document)?;
        super::write_atomic_replace(&path, &bytes)?;
        Ok(())
    }
}

/// The run's topology facts, with observation authority and unknown
/// semantics defined.
#[derive(Serialize)]
struct ReplayTopology<'a> {
    schema: &'static str,
    hardware: &'a str,
    endpoint: TopologyEndpoint<'a>,
    client: TopologyClient,
    docker: TopologyDocker,
    host: TopologyHost,
    images: TopologyImages<'a>,
    concurrency: u32,
    cache_isolation: &'a str,
    co_location: TopologyCoLocation,
}

#[derive(Serialize)]
struct TopologyEndpoint<'a> {
    /// The endpoint authority as invoked, credential-redacted (loopback
    /// listeners are never co-location evidence).
    authority: &'a str,
    /// The served model id, when explicitly selected.
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<&'a str>,
}

#[derive(Serialize)]
struct TopologyClient {
    /// The replay client's host name.
    hostname: String,
    /// The client's operating system.
    os: &'static str,
    /// The client's CPU architecture.
    arch: &'static str,
}

#[derive(Clone, Debug, Serialize)]
struct TopologyDocker {
    /// Whether the daemon is local, remote, or unknown (a remote daemon is
    /// distinguished from a local one; daemon-host facts are unknown unless
    /// the daemon reports them).
    daemon: String,
    /// The daemon's server version, when it reported one.
    #[serde(skip_serializing_if = "Option::is_none")]
    server_version: Option<String>,
    /// The daemon's platform, when it reported one.
    #[serde(skip_serializing_if = "Option::is_none")]
    platform: Option<String>,
}

#[derive(Serialize)]
struct TopologyHost {
    /// Logical CPUs on the client host, when the host reported them.
    cpus: Option<u64>,
    /// Total memory bytes on the client host, when the host reported them.
    memory_bytes: Option<u64>,
}

#[derive(Serialize)]
struct TopologyImages<'a> {
    /// The recorded image identities, one per admitted trial.
    recorded: Vec<&'a str>,
    /// The executed image identities, one per admitted trial.
    executed: Vec<&'a str>,
}

#[derive(Serialize)]
#[serde(rename_all = "snake_case")]
enum CoLocationStatus {
    /// The operator attested co-location (`--attest-co-located`); recorded,
    /// never proven.
    Attested,
    /// Neither proof nor attestation exists; tool-inclusive metrics are
    /// annotated from the start.
    Unknown,
}

#[derive(Serialize)]
struct TopologyCoLocation {
    status: CoLocationStatus,
}

fn write_topology(
    output: &Path,
    flags: &ReplayFlags,
    binding: Option<&EvalRunReplayBinding>,
    replace: bool,
) -> anyhow::Result<()> {
    let (recorded, executed) = binding.map_or_else(
        || {
            // Pass-through sources: the recording names no executed image, but
            // the operator's retarget is a recorded fact. Unknown stays
            // absent (empty), and unknown never matches in a comparison.
            let executed = flags
                .image
                .as_ref()
                .map(|image| vec![image.as_str()])
                .unwrap_or_default();
            (Vec::new(), executed)
        },
        |binding| {
            (
                binding
                    .trials
                    .iter()
                    .map(|trial| trial.recorded_image.as_str())
                    .collect::<Vec<_>>(),
                binding
                    .trials
                    .iter()
                    .map(|trial| trial.executed_image.as_str())
                    .collect::<Vec<_>>(),
            )
        },
    );
    let docker = docker_topology();
    let (cpus, memory_bytes) = host_topology();
    // The recorded authority never carries credentials: redact_url strips
    // userinfo and credential-carrying query parameters alike.
    let redacted_endpoint = aiperf_core::model::exchange::redact::redact_url(&flags.model_runtime);
    let topology = ReplayTopology {
        schema: REPLAY_TOPOLOGY_SCHEMA,
        hardware: &flags.hardware,
        endpoint: TopologyEndpoint {
            authority: &redacted_endpoint,
            model: flags.model.as_deref(),
        },
        client: TopologyClient {
            hostname: client_hostname(),
            os: std::env::consts::OS,
            arch: std::env::consts::ARCH,
        },
        docker,
        host: TopologyHost { cpus, memory_bytes },
        images: TopologyImages { recorded, executed },
        concurrency: flags.concurrency,
        cache_isolation: &flags.cache_isolation,
        co_location: TopologyCoLocation {
            status: if flags.attest_co_located {
                CoLocationStatus::Attested
            } else {
                CoLocationStatus::Unknown
            },
        },
    };
    let bytes = serde_json::to_vec_pretty(&topology)?;
    let path = output.join("topology.json");
    if replace {
        write_atomic_replace(&path, &bytes)
    } else {
        write_create_new(&path, &bytes)
    }
    .with_context(|| format!("writing {}", path.display()))?;
    Ok(())
}

/// The source-binding evidence document: the admitted trials, their image
/// identities, and the binding contract's plan anchor.
fn write_binding_evidence(
    output: &Path,
    bound: &aiperf_eval::runs::replay::BoundEvalReplay,
    binding: &EvalRunReplayBinding,
    replace: bool,
) -> anyhow::Result<()> {
    let evidence = serde_json::json!({
        "schema": aiperf_core::config::model::dataset::EVAL_REPLAY_BINDING_SCHEMA,
        "run_dir": bound.run_dir,
        "plan_digest": bound.plan_digest,
        "binding": binding,
        "denominators": {
            "selected": bound.trials.len() + bound.exclusions.len(),
            "admitted": bound.trials.len(),
            "excluded": bound.exclusions.len(),
        },
        "exclusions": bound.exclusions.iter().map(|exclusion| {
            serde_json::json!({
                "trial": exclusion.key.to_string(),
                "reason": exclusion_reason_label(&exclusion.reason),
            })
        }).collect::<Vec<_>>(),
    });
    let path = output.join("replay-binding.json");
    if replace {
        write_atomic_replace(&path, &serde_json::to_vec_pretty(&evidence)?)
    } else {
        write_create_new(&path, &serde_json::to_vec_pretty(&evidence)?)
    }
    .with_context(|| format!("writing {}", path.display()))
}

/// Fold the run's terminal classifications into the binding evidence's
/// denominators: `completed` (verified success) and `failed` (terminal
/// failure, partial evidence, or an admitted trial that left no terminal
/// evidence at all — artifact generation filters to completed traces and
/// must not conceal failures). Best-effort: a missing or unreadable
/// checkpoint counts every admitted trial as failed (the fail-closed
/// reading), and only an evidence-document failure degrades to a warning;
/// the merge never masks the run's own result.
fn merge_run_denominators(output: &Path, admitted: usize) {
    let checkpoint_path = output.join("replay-checkpoint.json");
    let facts = match read_checkpoint_run_facts(&checkpoint_path) {
        Ok(facts) => facts,
        Err(error) => {
            tracing::warn!(
                error = %format!("{error:#}"),
                "run denominators: replay checkpoint unreadable, counting every admitted trial as failed"
            );
            CheckpointRunFacts::default()
        }
    };
    let (completed, failed) = run_denominator_counts(&facts.classifications, admitted);
    if let Err(error) = rewrite_binding_run_facts(output, completed, failed, &facts.annotations) {
        tracing::warn!(
            error = %format!("{error:#}"),
            "run facts merge failed (binding evidence keeps source-side counts)"
        );
    }
}

/// The run-side facts the checkpoint carries for the binding evidence.
#[derive(Default)]
struct CheckpointRunFacts {
    /// Per-trial terminal classifications in checkpoint order; an entry
    /// without a readable classification is retained as `None` so corrupt
    /// evidence still counts against the run.
    classifications: Vec<Option<String>>,
    /// The union of every trial's fidelity annotations (`serialized_async`,
    /// `unknown_think_time`): numerically valid measurements whose fidelity
    /// deviates from faithful replay, labelled on the run's evidence.
    annotations: std::collections::BTreeSet<String>,
}

/// Read the checkpoint's per-trial classifications and fidelity
/// annotations.
fn read_checkpoint_run_facts(path: &Path) -> anyhow::Result<CheckpointRunFacts> {
    let checkpoint: serde_json::Value = serde_json::from_slice(
        &std::fs::read(path).with_context(|| format!("reading {}", path.display()))?,
    )
    .with_context(|| format!("parsing {}", path.display()))?;
    let mut facts = CheckpointRunFacts::default();
    if let Some(entries) = checkpoint
        .get("completed")
        .and_then(serde_json::Value::as_array)
    {
        for entry in entries {
            let completed = entry.get("completed");
            facts.classifications.push(
                completed
                    .and_then(|facts| facts.get("classification"))
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_owned),
            );
            if let Some(annotations) = completed
                .and_then(|facts| facts.get("fidelity_annotations"))
                .and_then(serde_json::Value::as_array)
            {
                facts.annotations.extend(
                    annotations
                        .iter()
                        .filter_map(serde_json::Value::as_str)
                        .map(str::to_owned),
                );
            }
        }
    }
    Ok(facts)
}

/// Count the run denominators: only a verified success completes; partial
/// evidence, a terminal failure, a corrupt entry, or an admitted trial
/// with no checkpoint entry at all is a failure.
fn run_denominator_counts(classifications: &[Option<String>], admitted: usize) -> (usize, usize) {
    let completed = classifications
        .iter()
        .filter(|classification| classification.as_deref() == Some("successful"))
        .count();
    let failed = classifications.len() - completed + admitted.saturating_sub(classifications.len());
    (completed, failed)
}

/// Rewrite replay-binding.json with the run-side facts merged into the
/// evidence document: the run denominators beside its existing source-side
/// counts, and the union of every trial's fidelity annotations at the top
/// level (the one atomic no-follow replace; the initial document was written
/// create-new by this same run).
fn rewrite_binding_run_facts(
    output: &Path,
    completed: usize,
    failed: usize,
    annotations: &std::collections::BTreeSet<String>,
) -> anyhow::Result<()> {
    let path = output.join("replay-binding.json");
    let mut evidence: serde_json::Value = serde_json::from_slice(
        &std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?,
    )
    .with_context(|| format!("parsing {}", path.display()))?;
    let denominators = evidence
        .get_mut("denominators")
        .and_then(serde_json::Value::as_object_mut)
        .context("replay-binding.json carries no denominators object")?;
    denominators.insert("completed".to_owned(), completed.into());
    denominators.insert("failed".to_owned(), failed.into());
    evidence["fidelity_annotations"] = serde_json::json!(annotations);
    let bytes = serde_json::to_vec_pretty(&evidence)?;
    write_atomic_replace(&path, &bytes)
}

/// Docker daemon topology as observed through the client: locality comes
/// from the transport actually selected (DOCKER_HOST, else the active docker
/// context), never assumed. Probed once per process (the daemon identity
/// does not change mid-run).
fn docker_topology() -> TopologyDocker {
    static CACHE: std::sync::OnceLock<TopologyDocker> = std::sync::OnceLock::new();
    CACHE.get_or_init(docker_topology_uncached).clone()
}

fn docker_topology_uncached() -> TopologyDocker {
    let daemon_host = std::env::var("DOCKER_HOST").unwrap_or_default();
    let daemon = if !daemon_host.trim().is_empty() {
        if daemon_host.starts_with("unix://") || daemon_host.starts_with("npipe://") {
            "local"
        } else {
            "remote"
        }
    } else {
        // The default context selects the transport; locality is proven only
        // for the stock socket contexts — a custom context's locality is not
        // inferable from its name, and unknown never matches.
        match docker_probe(&["context", "show"], PROBE_DEADLINE).as_deref() {
            Some(context) if context.trim() == "default" || context.trim() == "desktop-linux" => {
                "local"
            }
            Some(_) | None => "unknown",
        }
    }
    .to_owned();
    let (server_version, platform) = docker_server_facts().unwrap_or((None, None));
    TopologyDocker {
        daemon,
        server_version,
        platform,
    }
}

/// One bounded docker CLI probe: exit 0's stdout, else absent. A wedged
/// daemon hits the deadline and records unknown instead of stalling the run.
fn docker_probe(args: &[&str], timeout: std::time::Duration) -> Option<String> {
    use std::io::Read as _;
    let mut child = std::process::Command::new("docker")
        .args(args)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .ok()?;
    let deadline = std::time::Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(status)) if status.success() => {
                // The exited child's pipe EOFs promptly, but a leaked
                // grandchild can hold it open: drain on a helper thread and
                // bound the wait by the same deadline instead of blocking
                // the run on an untrusted daemon's process tree.
                let mut stdout = child.stdout.take()?;
                let (tx, rx) = std::sync::mpsc::channel();
                // No drain thread means no probe answer, like any other failure.
                std::thread::Builder::new()
                    .spawn(move || {
                        let mut out = String::new();
                        let _ = tx.send(stdout.read_to_string(&mut out).map(|_| out));
                    })
                    .ok()?;
                let remaining = deadline.saturating_duration_since(std::time::Instant::now());
                return rx.recv_timeout(remaining).ok().and_then(Result::ok);
            }
            Ok(Some(_)) => return None,
            Ok(None) if std::time::Instant::now() < deadline => {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            Ok(None) => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
            Err(_) => return None,
        }
    }
}

/// The docker probe deadline.
const PROBE_DEADLINE: std::time::Duration = std::time::Duration::from_secs(3);

/// `docker version --format` facts, deadline-bounded; any failure to answer
/// (absent CLI, refused or wedged daemon) records unknown.
fn docker_server_facts() -> anyhow::Result<(Option<String>, Option<String>)> {
    let Some(text) = docker_probe(
        &[
            "version",
            "--format",
            "{{.Server.Version}} {{.Server.Os}}/{{.Server.Arch}}",
        ],
        PROBE_DEADLINE,
    ) else {
        return Ok((None, None));
    };
    let mut parts = text.split_whitespace();
    let version = parts.next().map(str::to_owned);
    let platform = parts.next().map(str::to_owned);
    Ok((version, platform))
}

/// The client host's name as the OS reports it.
fn client_hostname() -> String {
    std::fs::read_to_string("/proc/sys/kernel/hostname")
        .ok()
        .map(|name| name.trim().to_owned())
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| "unknown".to_owned())
}

/// Client host CPU and memory facts from the host's own reports.
fn host_topology() -> (Option<u64>, Option<u64>) {
    let cpus = std::thread::available_parallelism()
        .ok()
        .map(|count| count.get() as u64);
    let memory_bytes = aiperf_core::host_probe::host_memory::host_meminfo_field_bytes("MemTotal");
    (cpus, memory_bytes)
}

// ---------------------------------------------------------------------------
// `aiperf eval replay-compare`
// ---------------------------------------------------------------------------

/// The compare output contract's schema tag.
pub const REPLAY_COMPARE_SCHEMA: &str = "aiperf.replay_compare/1";

#[derive(Debug, clap::Parser)]
#[command(
    name = "replay-compare",
    about = "Compare two replay runs per metric family under the topology decision matrix"
)]
struct CompareFlags {
    /// The baseline replay run directory.
    run_a: PathBuf,
    /// The candidate replay run directory.
    run_b: PathBuf,
    /// Topology facts intentionally different between the runs (the
    /// controlled condition), repeatable: hardware, endpoint, docker,
    /// docker_platform, host, images, concurrency, cache, client.
    #[arg(long = "controlled-difference")]
    controlled_differences: Vec<String>,
    /// Restrict the report to these metric families (model_side, tool_e2e).
    #[arg(long = "family")]
    families: Vec<String>,
    /// Report format written beside the JSON on stdout: json, csv, markdown.
    #[arg(long, default_value = "json")]
    format: String,
    /// Write the report to this file instead of stdout. The write is
    /// create-new: an existing path is refused, never replaced.
    #[arg(long)]
    output: Option<PathBuf>,
}

/// The shell-completion clap tree for `eval replay`.
pub(crate) fn cli_command() -> clap::Command {
    <ReplayFlags as clap::CommandFactory>::command().name("replay")
}

/// The shell-completion clap tree for `eval replay-compare`.
pub(crate) fn compare_command() -> clap::Command {
    <CompareFlags as clap::CommandFactory>::command().name("replay-compare")
}

/// Drive `aiperf eval replay-compare`.
pub fn compare(args: &[String]) -> anyhow::Result<i32> {
    let flags = match CompareFlags::try_parse_from(crate::common::clap_output::invocation_argv(
        "aiperf eval replay-compare",
        args,
    )) {
        Ok(flags) => flags,
        Err(error) => return Ok(crate::common::clap_output::clap_outcome(error)),
    };
    for family in &flags.families {
        if !REPLAY_METRIC_FAMILIES.contains(&family.as_str()) {
            return Err(aiperf_core::terminal::output::usage_error(format!(
                "unknown replay metric family {family:?} (families: {})",
                REPLAY_METRIC_FAMILIES.join(", ")
            )));
        }
    }
    for declared in &flags.controlled_differences {
        if !TOPOLOGY_FACTS.iter().any(|(name, _)| name == declared) {
            return Err(aiperf_core::terminal::output::usage_error(format!(
                "unknown controlled difference {declared:?} (facts: {})",
                TOPOLOGY_FACTS
                    .iter()
                    .map(|(name, _)| *name)
                    .collect::<Vec<_>>()
                    .join(", ")
            )));
        }
    }
    let report = build_compare_report(&flags)?;
    let rendered = match flags.format.as_str() {
        "json" => serde_json::to_string_pretty(&report)?,
        "csv" => compare_csv(&report),
        "markdown" => compare_markdown(&report),
        other => {
            return Err(aiperf_core::terminal::output::usage_error(format!(
                "unknown replay-compare format {other:?} (json, csv, markdown)"
            )));
        }
    };
    match &flags.output {
        Some(path) => {
            write_create_new(path, rendered.as_bytes())?;
        }
        None => aiperf_core::terminal::output::emit(&format!("{rendered}\n"))?,
    }
    Ok(0)
}

/// One run's compare-relevant artifacts, read back.
struct CompareRun {
    topology: serde_json::Value,
    model_side: Vec<(String, f64)>,
    tool_e2e: Vec<(String, f64)>,
    denominators: Option<serde_json::Value>,
    /// The checkpoint's execution-segment ordinal: `Some(n)` with n > 1
    /// marks a run whose top-level artifacts cover only the latest accepted
    /// resume segment, never the checkpoint's whole completed set. An absent
    /// checkpoint reads as `None` (unknown, never flagged).
    segment_count: Option<u32>,
    /// A present but unreadable checkpoint cannot establish segment coverage.
    checkpoint_unreadable: bool,
}

fn read_bounded_json(path: &Path) -> anyhow::Result<serde_json::Value> {
    use aiperf_core::fsio::artifact_file::BoundedReadError;
    use aiperf_core::fsio::artifact_file::read_no_follow_bounded;
    const CAP: u64 = 64 * 1024 * 1024;
    let bytes = read_no_follow_bounded(path, CAP).map_err(|error| match error {
        BoundedReadError::TooLarge { .. } => {
            anyhow::anyhow!("{} exceeds the artifact read bound", path.display())
        }
        BoundedReadError::SizeChanged => {
            anyhow::anyhow!("{} changed size while being read", path.display())
        }
        BoundedReadError::Open(error)
        | BoundedReadError::Metadata(error)
        | BoundedReadError::Read(error) => {
            anyhow::Error::new(error).context(format!("reading {}", path.display()))
        }
    })?;
    // Every branch of the read names the artifact, so the decode names it
    // too: a bare serde message ("key must be a string at line 1 column 2")
    // over a directory of replay artifacts does not say which file is
    // corrupt. `parsing <path>` matches the sibling YAML loader's shape.
    serde_json::from_slice(&bytes).with_context(|| format!("parsing {}", path.display()))
}

// Optional peer artifacts remain optional, but corruption is not absence.
// Keep the original read error so checkpoint callers can downgrade verdicts;
// warnings are best-effort and redacted just like the command's fatal errors.
fn read_tolerated_compare_json(path: &Path) -> anyhow::Result<Option<serde_json::Value>> {
    match read_bounded_json(path) {
        Ok(value) => Ok(Some(value)),
        Err(error)
            if error
                .downcast_ref::<std::io::Error>()
                .is_some_and(|error| error.kind() == std::io::ErrorKind::NotFound) =>
        {
            Ok(None)
        }
        Err(error) => {
            let _ = aiperf_core::terminal::output::emit_err(&crate::error_report::redact_rendered(
                format!("aiperf: warning: optional replay artifact unavailable: {error:#}\n"),
            ));
            Err(error)
        }
    }
}

fn load_compare_run(dir: &Path) -> anyhow::Result<CompareRun> {
    let topology_path = dir.join("topology.json");
    if !topology_path.is_file() {
        anyhow::bail!(
            "{}: not a replay run directory (no topology.json)",
            dir.display()
        );
    }
    let topology = read_bounded_json(&topology_path)?;
    let model_side = model_side_metrics(dir)?;
    let tool_e2e = tool_e2e_metrics(dir)?;
    // A top level with no replay metrics at all is not comparable evidence:
    // a no-op --resume exports an empty report while the profile parent
    // archives the prior run's real exports under .aiperf-history/, and a
    // failed run never produced them. Refuse clearly instead of issuing
    // verdicts over no measurements; compare never reaches into the archive
    // layout itself, which would silently mix segment evidence.
    if model_side.is_empty() && tool_e2e.is_empty() {
        anyhow::bail!(
            "{}: no replay metrics at the top level (no model-side export metrics, no tool/e2e artifacts). \
             A failed run may not have produced measurements; a no-op --resume may have archived \
             prior exports under .aiperf-history/run-NNNN/. Those archives lack replay topology \
             evidence and cannot be compared directly. Use a complete replay run directory with \
             its matching topology.json and measured artifacts, or rerun into a new output directory",
            dir.display()
        );
    }
    let denominators = read_tolerated_compare_json(&dir.join("replay-binding.json"))
        .ok()
        .flatten()
        .and_then(|binding| binding.get("denominators").cloned());
    let checkpoint = read_tolerated_compare_json(&dir.join("replay-checkpoint.json"));
    let checkpoint_unreadable = checkpoint.is_err();
    let segment_count = checkpoint.ok().flatten().and_then(|checkpoint| {
        checkpoint
            .get("segment_count")
            .and_then(serde_json::Value::as_u64)
            .and_then(|count| u32::try_from(count).ok())
    });
    Ok(CompareRun {
        topology,
        model_side,
        tool_e2e,
        denominators,
        segment_count,
        checkpoint_unreadable,
    })
}

/// Whether a bounded JSON read failed because the artifact is absent, as
/// opposed to present but unreadable or malformed.
fn artifact_absent(error: &anyhow::Error) -> bool {
    error
        .downcast_ref::<std::io::Error>()
        .is_some_and(|error| error.kind() == std::io::ErrorKind::NotFound)
}

/// Missing JSON artifacts (compare measurements, the backend-metadata sidecar)
/// are optional; present but unreadable, oversized, non-regular or malformed
/// artifacts remain errors.
fn read_optional_compare_json(path: &Path) -> anyhow::Result<Option<serde_json::Value>> {
    match read_bounded_json(path) {
        Ok(value) => Ok(Some(value)),
        Err(error) if artifact_absent(&error) => Ok(None),
        Err(error) => Err(error),
    }
}

/// Model-side metrics always travel with endpoint identity attached.
///
/// A missing export contributes no export metrics. Other measurement artifacts
/// may still support a labelled partial comparison; only a run with neither
/// model-side nor tool/e2e metrics reaches the empty-top-level diagnostic.
fn model_side_metrics(dir: &Path) -> anyhow::Result<Vec<(String, f64)>> {
    let mut metrics = Vec::new();
    let export = read_optional_compare_json(&dir.join("profile_export_aiperf.json"))?;
    for (key, label) in [
        ("time_to_first_token", "ttft_ms"),
        ("inter_token_latency", "itl_ms"),
        ("output_token_throughput", "output_token_throughput_per_s"),
        ("request_throughput", "request_throughput_per_s"),
    ] {
        if let Some(avg) = export
            .as_ref()
            .and_then(|export| export.get(key))
            .and_then(|metric| metric.get("avg"))
            .and_then(serde_json::Value::as_f64)
        {
            metrics.push((label.to_owned(), avg));
        }
    }
    if let Some(metrics_json) = read_optional_compare_json(&dir.join("metrics.json"))? {
        for (field, label) in [
            ("normalized_generation_ms", "normalized_generation_ms"),
            ("normalized_end_to_end_ms", "normalized_end_to_end_ms"),
        ] {
            let values: Vec<f64> = metrics_json
                .as_array()
                .map(|traces| {
                    traces
                        .iter()
                        .filter_map(|trace| trace.get(field).and_then(serde_json::Value::as_f64))
                        .collect()
                })
                .unwrap_or_default();
            if !values.is_empty() {
                metrics.push((
                    label.to_owned(),
                    values.iter().sum::<f64>() / values.len() as f64,
                ));
            }
        }
    }
    Ok(metrics)
}

/// Tool/e2e metrics follow the decision matrix — never silently merged,
/// never wholesale refused.
fn tool_e2e_metrics(dir: &Path) -> anyhow::Result<Vec<(String, f64)>> {
    let mut metrics = Vec::new();
    if let Some(tool_time) =
        read_optional_compare_json(&dir.join("profile_export_graph_tool_time.json"))?
    {
        for (field, label) in [("total_s", "tool_total_s"), ("mean_s", "tool_mean_s")] {
            if let Some(value) = tool_time.get(field).and_then(serde_json::Value::as_f64) {
                metrics.push((label.to_owned(), value));
            }
        }
    }
    if let Some(summary) =
        read_optional_compare_json(&dir.join("profile_export_graph_trace_summary.json"))?
        && let Some(total) = summary
            .get("aggregate")
            .and_then(|aggregate| aggregate.get("total_s"))
            .and_then(serde_json::Value::as_f64)
    {
        metrics.push(("e2e_total_s".to_owned(), total));
    }
    Ok(metrics)
}

/// The topology facts the matrix compares, in contract order.
const TOPOLOGY_FACTS: [(&str, &str); 9] = [
    ("hardware", "hardware"),
    ("endpoint", "endpoint.authority"),
    ("docker", "docker.daemon"),
    ("docker_platform", "docker.platform"),
    ("host", "host.cpus"),
    ("images", "images"),
    ("concurrency", "concurrency"),
    ("cache", "cache_isolation"),
    ("client", "client.os"),
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum FactDecision {
    Match,
    Declared,
    Mismatch,
    Unknown,
}

impl FactDecision {
    fn label(self) -> &'static str {
        match self {
            Self::Match => "match",
            Self::Declared => "declared_intentional_difference",
            Self::Mismatch => "undeclared_mismatch",
            Self::Unknown => "unknown",
        }
    }
}

fn fact_value(topology: &serde_json::Value, key: &str) -> serde_json::Value {
    let mut current = topology.clone();
    for segment in key.split('.') {
        current = current
            .get(segment)
            .cloned()
            .unwrap_or(serde_json::Value::Null);
    }
    current
}

fn is_unknown(value: &serde_json::Value) -> bool {
    match value {
        serde_json::Value::Null => true,
        serde_json::Value::String(text) => text.is_empty() || text == "unknown",
        serde_json::Value::Array(items) => items.iter().all(is_unknown),
        // An object is unknown when every value it carries is unknown (the
        // images pair with neither side recorded); unknown never matches.
        serde_json::Value::Object(fields) => !fields.is_empty() && fields.values().all(is_unknown),
        _ => false,
    }
}

fn build_compare_report(flags: &CompareFlags) -> anyhow::Result<serde_json::Value> {
    let run_a = load_compare_run(&flags.run_a)?;
    let run_b = load_compare_run(&flags.run_b)?;
    let declared: std::collections::BTreeSet<String> =
        flags.controlled_differences.iter().cloned().collect();
    let mut facts = Vec::new();
    let mut has_mismatch = false;
    let mut has_unknown = false;
    let mut has_declared = false;
    for (name, key) in TOPOLOGY_FACTS {
        let a = fact_value(&run_a.topology, key);
        let b = fact_value(&run_b.topology, key);
        let decision = if is_unknown(&a) || is_unknown(&b) {
            has_unknown = true;
            FactDecision::Unknown
        } else if a == b {
            FactDecision::Match
        } else if declared.contains(name) {
            has_declared = true;
            FactDecision::Declared
        } else {
            has_mismatch = true;
            FactDecision::Mismatch
        };
        facts.push(serde_json::json!({
            "fact": name,
            "a": a,
            "b": b,
            "decision": decision.label(),
        }));
    }
    // The decision matrix, per metric family.
    let model_verdict = if has_unknown {
        "comparable_with_caveat"
    } else if has_declared || has_mismatch {
        "comparable_difference_annotated"
    } else {
        "comparable"
    };
    let tool_verdict = if has_unknown {
        "undetermined"
    } else if has_mismatch {
        "annotation_only"
    } else if has_declared {
        "comparable_difference_annotated"
    } else {
        "comparable"
    };
    // Co-location is an axis of its own, per the whole-system replay record:
    // a run without proof or attestation is prohibited from the co-located
    // whole-system claim, so its tool-inclusive comparison is annotation-only;
    // attested runs compare with the attestation annotated (never proven).
    let co_a = fact_value(&run_a.topology, "co_location.status");
    let co_b = fact_value(&run_b.topology, "co_location.status");
    let co_located =
        |status: &serde_json::Value| matches!(status.as_str(), Some("attested") | Some("proven"));
    let co_unproven = !co_located(&co_a) || !co_located(&co_b);
    let (tool_verdict, tool_annotations): (&str, Vec<&str>) = if co_unproven {
        ("annotation_only", vec!["co_location_unproven"])
    } else if tool_verdict == "comparable" || tool_verdict == "comparable_difference_annotated" {
        (tool_verdict, vec!["co_location_attested_not_proven"])
    } else {
        (tool_verdict, Vec::new())
    };
    // Segment coverage is an axis above the matrix: a run whose top-level
    // artifacts were written by a later resume segment covers only that
    // segment's trials while its denominators name the whole checkpoint,
    // so no metric family may present a comparison verdict. The numbers are
    // still printed, labelled resumed_segment, never silently averaged.
    let resumed_segment = [run_a.segment_count, run_b.segment_count]
        .into_iter()
        .flatten()
        .any(|count| count > 1);
    let mut segment_annotations = Vec::new();
    if resumed_segment {
        segment_annotations.push("resumed_segment");
    }
    if run_a.checkpoint_unreadable || run_b.checkpoint_unreadable {
        segment_annotations.push("checkpoint_unreadable");
    }
    let (model_verdict, mut model_annotations): (&str, Vec<&str>) =
        if segment_annotations.is_empty() {
            (model_verdict, Vec::new())
        } else {
            ("undetermined", segment_annotations.clone())
        };
    let (tool_verdict, mut tool_annotations): (&str, Vec<&str>) = if segment_annotations.is_empty()
    {
        (tool_verdict, tool_annotations)
    } else {
        let mut annotations = tool_annotations;
        annotations.extend(segment_annotations);
        ("undetermined", annotations)
    };
    // Metric coverage is an axis of its own. Two arms may legitimately record
    // different metric sets, and the union prints every row, so the comparison
    // stays useful — but a family-wide verdict describes topology eligibility,
    // not a row-by-row claim that every metric had a counterpart. Label the
    // partial coverage beside the verdict and name the metrics that had none,
    // rather than refusing the comparison or letting the verdict overstate it.
    let (model_baseline_only, model_candidate_only) =
        unpaired_metrics(&run_a.model_side, &run_b.model_side);
    let (tool_baseline_only, tool_candidate_only) =
        unpaired_metrics(&run_a.tool_e2e, &run_b.tool_e2e);
    if !model_baseline_only.is_empty() || !model_candidate_only.is_empty() {
        model_annotations.push(METRIC_COVERAGE_PARTIAL);
    }
    if !tool_baseline_only.is_empty() || !tool_candidate_only.is_empty() {
        tool_annotations.push(METRIC_COVERAGE_PARTIAL);
    }
    // An empty union has no unpaired rows, but still needs an explicit coverage
    // label: topology eligibility alone does not establish any measurements.
    if run_a.model_side.is_empty() && run_b.model_side.is_empty() {
        model_annotations.push(NO_MEASUREMENTS);
    }
    if run_a.tool_e2e.is_empty() && run_b.tool_e2e.is_empty() {
        tool_annotations.push(NO_MEASUREMENTS);
    }
    let include =
        |family: &str| flags.families.is_empty() || flags.families.iter().any(|f| f == family);
    let mut families = serde_json::Map::new();
    if include("model_side") {
        families.insert(
            "model_side".to_owned(),
            serde_json::json!({
                "verdict": model_verdict,
                "annotations": model_annotations,
                "coverage": {
                    "baseline_only": model_baseline_only,
                    "candidate_only": model_candidate_only,
                },
                "metrics": metric_deltas(&run_a.model_side, &run_b.model_side),
            }),
        );
    }
    if include("tool_e2e") {
        families.insert(
            "tool_e2e".to_owned(),
            serde_json::json!({
                "verdict": tool_verdict,
                "annotations": tool_annotations,
                "coverage": {
                    "baseline_only": tool_baseline_only,
                    "candidate_only": tool_candidate_only,
                },
                "metrics": metric_deltas(&run_a.tool_e2e, &run_b.tool_e2e),
            }),
        );
    }
    Ok(serde_json::json!({
        "schema": REPLAY_COMPARE_SCHEMA,
        "runs": { "a": flags.run_a, "b": flags.run_b },
        "facts": facts,
        "families": families,
        "denominators": { "a": run_a.denominators, "b": run_b.denominators },
        "segments": { "a": run_a.segment_count, "b": run_b.segment_count },
        "endpoint": {
            "a": fact_value(&run_a.topology, "endpoint.authority"),
            "b": fact_value(&run_b.topology, "endpoint.authority"),
        },
    }))
}

/// The label a metric family carries when at least one metric had no
/// counterpart in the other arm. The union reports those rows (`a: null` or
/// `b: null`) instead of dropping them, but the family verdict describes
/// topology eligibility, not row-by-row coverage — so the verdict carries
/// this label wherever it is read (JSON annotations, the CSV annotations
/// column, the Markdown heading block).
const METRIC_COVERAGE_PARTIAL: &str = "metric_coverage_partial";

/// Neither arm contributed any measurements this comparison could read in this
/// metric family. The label describes the comparison's inputs, not what the
/// runs recorded: a producer-shaped artifact the inherited reader does not
/// consume (for example an object-shaped `metrics.json`) leaves the family
/// empty even though the run recorded measurements.
const NO_MEASUREMENTS: &str = "no_measurements";

/// The metrics each arm recorded that the other did not, as
/// `(baseline_only, candidate_only)`.
///
/// The order matches the rows [`metric_deltas`] emits for the same metrics, so
/// a reader can zip each list against the unpaired rows: `baseline_only`
/// follows arm A's recording order (the `b: null` rows are emitted while
/// iterating A), and `candidate_only` is sorted by name (the `a: null` rows are
/// emitted from a `BTreeMap` keyed by name). Returning `candidate_only` in B's
/// recording order instead left the two lists disagreeing whenever the
/// candidate recorded more than one metric the baseline did not.
fn unpaired_metrics<'a>(
    a: &'a [(String, f64)],
    b: &'a [(String, f64)],
) -> (Vec<&'a str>, Vec<&'a str>) {
    let a_names: std::collections::BTreeSet<&str> =
        a.iter().map(|(name, _)| name.as_str()).collect();
    let b_names: std::collections::BTreeSet<&str> =
        b.iter().map(|(name, _)| name.as_str()).collect();
    let baseline_only = a
        .iter()
        .map(|(name, _)| name.as_str())
        .filter(|name| !b_names.contains(name))
        .collect();
    let mut candidate_only: Vec<&str> = b
        .iter()
        .map(|(name, _)| name.as_str())
        .filter(|name| !a_names.contains(name))
        .collect();
    candidate_only.sort_unstable();
    (baseline_only, candidate_only)
}

/// One row per metric **either** arm recorded: arm A's metrics in A's order,
/// then the metrics only arm B recorded.
///
/// A metric the baseline did not measure is still evidence about the
/// candidate, so it is reported with `a: null` — the mirror of the `b: null`
/// row an A-only metric already gets. Iterating arm A alone dropped it
/// entirely, which made the report asymmetric: a reader could not tell that
/// the candidate measured something the baseline did not, and the family
/// still carried a comparison verdict over the metrics that happened to
/// intersect.
fn metric_deltas(a: &[(String, f64)], b: &[(String, f64)]) -> Vec<serde_json::Value> {
    let a_by_name: std::collections::BTreeMap<&str, f64> = a
        .iter()
        .map(|(name, value)| (name.as_str(), *value))
        .collect();
    let b_by_name: std::collections::BTreeMap<&str, f64> = b
        .iter()
        .map(|(name, value)| (name.as_str(), *value))
        .collect();
    let mut rows = Vec::new();
    for (name, a_value) in a {
        let b_value = b_by_name.get(name.as_str()).copied();
        rows.push(match b_value {
            Some(b_value) => serde_json::json!({
                "metric": name,
                "a": a_value,
                "b": b_value,
                "delta": b_value - a_value,
                "delta_pct": (*a_value != 0.0).then(|| (b_value - a_value) / a_value * 100.0),
            }),
            None => serde_json::json!({ "metric": name, "a": a_value, "b": null }),
        });
    }
    for (name, b_value) in &b_by_name {
        if !a_by_name.contains_key(name) {
            rows.push(serde_json::json!({ "metric": name, "a": null, "b": b_value }));
        }
    }
    rows
}

fn compare_csv(report: &serde_json::Value) -> String {
    // The verdict and its labels travel with every row: a segment-scoped or
    // annotation-only family's numbers never read as a bare comparison.
    let mut out = String::from("family,metric,a,b,delta,delta_pct,verdict,annotations\n");
    for (family, body) in report["families"].as_object().into_iter().flatten() {
        let verdict = body["verdict"].as_str().unwrap_or_default();
        let annotations = body["annotations"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|annotation| annotation.as_str())
            .collect::<Vec<_>>()
            .join(";");
        if body["metrics"].as_array().is_some_and(Vec::is_empty) {
            // Preserve family-level coverage even when there are no metric rows.
            out.push_str(&format!("{family},,,,,,{verdict},{annotations}\n"));
        }
        for metric in body["metrics"].as_array().into_iter().flatten() {
            out.push_str(&format!(
                "{family},{},{},{},{},{},{verdict},{annotations}\n",
                metric["metric"].as_str().unwrap_or_default(),
                metric["a"],
                metric["b"],
                metric["delta"],
                metric["delta_pct"],
            ));
        }
    }
    out
}

/// One report value as human-readable text for the Markdown projection.
///
/// The JSON document is the contract; this is its readable form, so a value is
/// rendered as the thing it denotes rather than as its JSON encoding: a string
/// prints as its text (never `"h100"` with the quote marks), a number or
/// boolean as itself, an array as comma-separated elements, and an object as
/// `key: value` pairs (the `images` fact is `recorded: …; executed: …`, not a
/// compact JSON blob inside a table cell). `null` is `unknown` in this human
/// projection; the structured JSON value remains null.
fn report_text(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::Null => "unknown".to_owned(),
        serde_json::Value::Bool(flag) => flag.to_string(),
        serde_json::Value::Number(number) => number.to_string(),
        serde_json::Value::String(text) => text.clone(),
        serde_json::Value::Array(items) => {
            items.iter().map(report_text).collect::<Vec<_>>().join(", ")
        }
        serde_json::Value::Object(fields) => fields
            .iter()
            .map(|(key, value)| format!("{key}: {}", report_text(value)))
            .collect::<Vec<_>>()
            .join("; "),
    }
}

/// One Markdown table cell for an arbitrary report value: rendered by
/// [`report_text`] and escaped by the report crate's own cell rule, so a value
/// that carries `|` (an operator-supplied `--hardware` string, for instance)
/// keeps the row's column count instead of shifting every later cell.
fn report_cell(value: &serde_json::Value) -> String {
    md_cell(&report_text(value))
}

fn compare_markdown(report: &serde_json::Value) -> String {
    let mut out = String::from(
        "# replay-compare\n\n| fact | a | b | decision |\n| --- | --- | --- | --- |\n",
    );
    for fact in report["facts"].as_array().into_iter().flatten() {
        // The fact name and the decision are this module's own identifiers, so
        // only the two value cells can carry arbitrary text.
        out.push_str(&format!(
            "| {} | {} | {} | {} |\n",
            fact["fact"].as_str().unwrap_or_default(),
            report_cell(&fact["a"]),
            report_cell(&fact["b"]),
            fact["decision"].as_str().unwrap_or_default(),
        ));
    }
    for (family, body) in report["families"].as_object().into_iter().flatten() {
        out.push_str(&format!(
            "\n## {family} (verdict: {})\n\n",
            body["verdict"].as_str().unwrap_or_default()
        ));
        let annotations = body["annotations"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|annotation| annotation.as_str())
            .collect::<Vec<_>>();
        if !annotations.is_empty() {
            out.push_str(&format!("annotations: {}\n\n", annotations.join(", ")));
        }
        // Name the metrics that had no counterpart: the annotation qualifies
        // the verdict, this says which rows the comparison is partial for.
        let coverage = &body["coverage"];
        let names = |side: &str| {
            coverage[side]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|name| name.as_str())
                .collect::<Vec<_>>()
        };
        let (baseline_only, candidate_only) = (names("baseline_only"), names("candidate_only"));
        if !baseline_only.is_empty() || !candidate_only.is_empty() {
            // State the overlap explicitly: two long unpaired lists can hide a
            // fully disjoint family, which is the extreme of "partial" (zero
            // shared metrics) and must not read like a mostly-paired one.
            let rows: Vec<&serde_json::Value> =
                body["metrics"].as_array().into_iter().flatten().collect();
            let total = rows.len();
            let shared = rows
                .iter()
                .filter(|row| !row["a"].is_null() && !row["b"].is_null())
                .count();
            out.push_str(&format!(
                "coverage: partial — {shared} of {total} metrics shared; \
                 baseline-only: [{}], candidate-only: [{}]\n\n",
                baseline_only.join(", "),
                candidate_only.join(", "),
            ));
        }
        if body["metrics"].as_array().is_some_and(Vec::is_empty) {
            out.push_str("No measurements available to this comparison in either run.\n");
            continue;
        }
        out.push_str("| metric | a | b | delta | delta% |\n| --- | --- | --- | --- | --- |\n");
        for metric in body["metrics"].as_array().into_iter().flatten() {
            // A metric name is the metric module's identifier, so it keeps its
            // exact spelling. Value cells are numbers or null today, but they
            // go through the same cell rule as the fact table so a future
            // string value cannot end the cell and shift `delta`/`delta%`.
            out.push_str(&format!(
                "| {} | {} | {} | {} | {} |\n",
                metric["metric"].as_str().unwrap_or_default(),
                report_cell(&metric["a"]),
                report_cell(&metric["b"]),
                report_cell(&metric["delta"]),
                report_cell(&metric["delta_pct"]),
            ));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A metric only the candidate arm recorded is evidence about the
    /// candidate, so it belongs in the report with `a: null` — the mirror of
    /// the `b: null` row an A-only metric already gets. Iterating arm A alone
    /// dropped it, so a reader could not tell the candidate measured
    /// something the baseline did not, while the family still carried a
    /// comparison verdict over the metrics that happened to intersect.
    #[test]
    fn replay_compare_reports_a_candidate_only_metric_instead_of_dropping_it() {
        let a = vec![("tool_total_s".to_owned(), 5.0)];
        let b = vec![("e2e_total_s".to_owned(), 7.0)];

        let rows = metric_deltas(&a, &b);

        assert_eq!(
            rows,
            vec![
                serde_json::json!({ "metric": "tool_total_s", "a": 5.0, "b": null }),
                serde_json::json!({ "metric": "e2e_total_s", "a": null, "b": 7.0 }),
            ],
            "a candidate-only metric must be reported, not silently dropped"
        );
    }

    /// The union must not duplicate or reorder a metric both arms recorded.
    /// Overlap-plus-extension is where a union bug lives: the shared metric
    /// keeps arm A's position and its paired row shape, and only the
    /// extension is appended.
    #[test]
    fn a_shared_metric_is_neither_duplicated_nor_reordered_by_the_union() {
        let a = vec![
            ("tool_total_s".to_owned(), 5.0),
            ("tool_mean_s".to_owned(), 0.5),
        ];
        let b = vec![
            ("tool_total_s".to_owned(), 6.0),
            ("e2e_total_s".to_owned(), 7.0),
        ];

        let rows = metric_deltas(&a, &b);

        let paired_pct = (6.0f64 - 5.0) / 5.0 * 100.0;
        assert_eq!(
            rows,
            vec![
                serde_json::json!({
                    "metric": "tool_total_s",
                    "a": 5.0,
                    "b": 6.0,
                    "delta": 1.0,
                    "delta_pct": paired_pct,
                }),
                serde_json::json!({ "metric": "tool_mean_s", "a": 0.5, "b": null }),
                serde_json::json!({ "metric": "e2e_total_s", "a": null, "b": 7.0 }),
            ],
            "a shared metric must appear once, in arm A's order, and only the \
             candidate-only extension is appended"
        );
        let names: Vec<&str> = rows
            .iter()
            .map(|row| row["metric"].as_str().unwrap())
            .collect();
        assert_eq!(names, ["tool_total_s", "tool_mean_s", "e2e_total_s"]);
    }

    /// `coverage.candidate_only` must be ordered like the candidate-only rows
    /// so a reader can zip the two lists. Arm B's recording order and the
    /// `BTreeMap` (alphabetical) order the rows are emitted in disagree as soon
    /// as the candidate records two metrics the baseline did not — the single
    /// candidate-only metric in the other tests cannot catch that.
    #[test]
    fn candidate_only_coverage_order_matches_the_candidate_only_rows() {
        let a = vec![("tool_total_s".to_owned(), 5.0)];
        let b = vec![
            ("zeta_total_s".to_owned(), 9.0),
            ("tool_total_s".to_owned(), 6.0),
            ("alpha_total_s".to_owned(), 3.0),
        ];

        let (baseline_only, candidate_only) = unpaired_metrics(&a, &b);
        assert!(baseline_only.is_empty(), "{baseline_only:?}");
        assert_eq!(candidate_only, ["alpha_total_s", "zeta_total_s"]);

        let rows = metric_deltas(&a, &b);
        let row_order: Vec<&str> = rows
            .iter()
            .filter(|row| row["a"].is_null())
            .map(|row| row["metric"].as_str().unwrap())
            .collect();
        assert_eq!(
            candidate_only, row_order,
            "coverage.candidate_only must be zippable with the candidate-only rows"
        );
    }

    /// Partial metric coverage qualifies the family verdict without refusing
    /// the comparison: the rows are printed, the verdict stays the topology
    /// verdict, and the label plus the coverage lists say exactly which
    /// metrics had no counterpart.
    #[test]
    fn partial_metric_coverage_is_labelled_beside_the_verdict() {
        let root = tempfile::tempdir().unwrap();
        let a = run_dir_with_co_location(root.path(), "h100", "local", "attested");
        // The helper names its directory from a generated prefix, so every call
        // returns a fresh directory. Copy arm A's to give the candidate an
        // identical topology with a different metric set.
        let b = root.path().join("h100-attested-candidate");
        std::fs::create_dir_all(&b).unwrap();
        for entry in std::fs::read_dir(&a).unwrap() {
            let entry = entry.unwrap();
            std::fs::copy(entry.path(), b.join(entry.file_name())).unwrap();
        }
        // The baseline recorded no e2e total; the candidate did.
        std::fs::remove_file(a.join("profile_export_graph_trace_summary.json")).unwrap();

        let report = compare_dirs(&a, &b, &[]);

        let tool = &report["families"]["tool_e2e"];
        assert_eq!(tool["verdict"], "comparable");
        assert_eq!(
            tool["annotations"],
            serde_json::json!(["co_location_attested_not_proven", "metric_coverage_partial"]),
            "the verdict is qualified where it is read"
        );
        assert_eq!(
            tool["coverage"],
            serde_json::json!({
                "baseline_only": [],
                "candidate_only": ["e2e_total_s"],
            })
        );
        assert!(
            tool["metrics"]
                .as_array()
                .unwrap()
                .iter()
                .any(|row| row["metric"] == "e2e_total_s"
                    && row["a"].is_null()
                    && row["b"] == 10.0),
            "the candidate-only measurement is still printed: {}",
            tool["metrics"]
        );
        // A fully paired family carries no coverage label.
        assert_eq!(
            report["families"]["model_side"]["annotations"],
            serde_json::json!([])
        );
        assert_eq!(
            report["families"]["model_side"]["coverage"],
            serde_json::json!({ "baseline_only": [], "candidate_only": [] })
        );

        // CSV: the label travels on the unpaired row, not only in the JSON.
        let csv = compare_csv(&report);
        let row = csv
            .lines()
            .find(|line| line.starts_with("tool_e2e,e2e_total_s,"))
            .expect("the candidate-only row is in the CSV");
        assert!(row.contains(",null,10.0,null,null,comparable,"), "{row}");
        assert!(
            row.ends_with("co_location_attested_not_proven;metric_coverage_partial"),
            "{row}"
        );
        // Markdown carries both adjacent lines the family emits: the
        // annotation block that qualifies the verdict and the coverage line
        // that names the metric the comparison is partial for. Asserting only
        // one of two adjacent emitted lines lets a later refactor drop the
        // other unnoticed.
        let markdown = compare_markdown(&report);
        assert!(
            markdown
                .contains("annotations: co_location_attested_not_proven, metric_coverage_partial"),
            "{markdown}"
        );
        assert!(
            markdown.contains(
                "coverage: partial — 2 of 3 metrics shared; \
                 baseline-only: [], candidate-only: [e2e_total_s]"
            ),
            "{markdown}"
        );
    }

    /// A fully disjoint family is the extreme of "partial": nothing is shared
    /// at all. The label stays `metric_coverage_partial` (one annotation value
    /// describes the family axis, and a machine consumer switching on it would
    /// miss a second value), so the Markdown line must state the zero overlap
    /// itself rather than leaving a reader to infer it from two long lists.
    #[test]
    fn a_fully_disjoint_family_reads_as_zero_shared_metrics_in_markdown() {
        let report = serde_json::json!({
            "facts": [],
            "families": {
                "tool_e2e": {
                    "verdict": "comparable",
                    "annotations": ["metric_coverage_partial"],
                    "coverage": {
                        "baseline_only": ["tool_total_s", "tool_mean_s"],
                        "candidate_only": ["e2e_mean_s", "e2e_total_s"],
                    },
                    "metrics": [
                        {"metric": "tool_total_s", "a": 4.0, "b": null, "delta": null, "delta_pct": null},
                        {"metric": "tool_mean_s", "a": 0.5, "b": null, "delta": null, "delta_pct": null},
                        {"metric": "e2e_mean_s", "a": null, "b": 0.9, "delta": null, "delta_pct": null},
                        {"metric": "e2e_total_s", "a": null, "b": 10.0, "delta": null, "delta_pct": null},
                    ],
                }
            }
        });

        let markdown = compare_markdown(&report);

        assert!(
            markdown.contains(
                "coverage: partial — 0 of 4 metrics shared; \
                 baseline-only: [tool_total_s, tool_mean_s], \
                 candidate-only: [e2e_mean_s, e2e_total_s]"
            ),
            "{markdown}"
        );
    }

    #[test]
    fn source_sniff_reads_a_zstd_compressed_recording_document() {
        // The corpus stores recordings as `.json.zst`. A zstd-compressed
        // recording must be sniffed as its document, not its frame, or the
        // format and `--image` routing change.
        let dir = tempfile::tempdir().unwrap();
        let document = br#"{"format": "mini-swe-agent-recording-1.0", "events": []}"#;

        let plain = dir.path().join("recording.json");
        std::fs::write(&plain, document).unwrap();
        assert_eq!(sniff_source_format(&plain), "mini_swe_agent");

        let compressed = dir.path().join("recording.json.zst");
        std::fs::write(
            &compressed,
            zstd::stream::encode_all(document.as_slice(), 19).unwrap(),
        )
        .unwrap();
        assert_eq!(
            sniff_source_format(&compressed),
            "mini_swe_agent",
            "a compressed recording must be sniffed as its document, not its frame"
        );
    }

    #[test]
    fn replay_config_is_one_pass_so_every_trial_replays() {
        // `sessions` bounds the number of trace instances a phase runs; setting
        // it to the concurrency value truncated every replay with more admitted
        // trials than concurrent lanes, and any declared count can recycle a
        // smaller (resume-filtered) remainder. The replay phase declares no
        // stop at all: the runtime bounds it at the corpus, and the validator
        // exempts recorded-replay corpora from the declared-stop rule.
        let dir = std::env::temp_dir().join(format!(
            "replay-config-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let config_path = dir.join("replay-config.yaml");
        let flags = ReplayFlags {
            source: dir.clone(),
            trial: Vec::new(),
            model_runtime: "http://127.0.0.1:1".to_owned(),
            hardware: "test".to_owned(),
            model: Some("mock".to_owned()),
            concurrency: 1,
            warmup_passes: 1,
            image: None,
            output: None,
            cache_isolation: "fresh".to_owned(),
            attest_co_located: false,
            allow_host_tools: false,
            resume: false,
        };
        let dataset = serde_json::json!({"name": "replay", "type": "file", "path": dir, "format": "agent_recording"});
        // The replay phase declares no stop: a `sessions`/`requests` count
        // truncates the corpus (under-count) or recycles it (over-count on
        // resume), and a `duration` backstop masks a wedged run behind a
        // late failure. The runtime caps the phase at the corpus itself,
        // and the validator exempts recorded-replay corpora from the
        // declared-stop rule.
        write_replay_config(&config_path, &dataset, &flags, "mock", false).expect("config writes");
        let document: serde_json::Value =
            serde_yaml::from_str(&std::fs::read_to_string(&config_path).expect("read config"))
                .expect("config parses");
        let profiling = &document["benchmark"]["profiling"];
        assert_eq!(profiling["concurrency"], serde_json::json!(1));
        for key in ["sessions", "duration", "requests"] {
            assert!(
                profiling.get(key).is_none(),
                "a declared {key} bound mis-bounds the replayed corpus: {profiling}"
            );
        }
        // A fresh write into the same path refuses (create-new), and a resume
        // replaces it.
        write_replay_config(&config_path, &dataset, &flags, "mock", false)
            .expect_err("create-new refuses an existing config");
        write_replay_config(&config_path, &dataset, &flags, "mock", true)
            .expect("resume replaces the config");
        let document: serde_json::Value =
            serde_yaml::from_str(&std::fs::read_to_string(&config_path).expect("read config"))
                .expect("config parses");
        assert!(
            document["benchmark"]["profiling"].get("sessions").is_none()
                && document["benchmark"]["profiling"].get("duration").is_none(),
            "resume writes the same unbounded shape: {}",
            document["benchmark"]["profiling"]
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A flags value with the given endpoint and otherwise inert defaults for
    /// the write-path tests.
    fn test_flags(dir: &Path, model_runtime: &str) -> ReplayFlags {
        ReplayFlags {
            source: dir.to_path_buf(),
            trial: Vec::new(),
            model_runtime: model_runtime.to_owned(),
            hardware: "test".to_owned(),
            model: Some("mock".to_owned()),
            concurrency: 1,
            warmup_passes: 1,
            image: None,
            output: None,
            cache_isolation: "fresh".to_owned(),
            attest_co_located: false,
            allow_host_tools: false,
            resume: false,
        }
    }

    #[test]
    fn warmup_passes_drive_the_replay_timing_warmup_not_a_phase_limit() {
        // --warmup-passes scales the per-trace timing warmup through
        // dataset.graph (warmupPasses, with emitWarmup declaring the
        // always-on boundary pass). It must never reach profile's
        // --warmup-requests-per-lane: the config validator refuses that
        // limit outside weka reconstruction runs, and no recorded-replay
        // consumer reads it.
        let dir = fresh_temp_dir("warmup-passes");
        let flags = ReplayFlags {
            warmup_passes: 3,
            ..test_flags(&dir, "http://127.0.0.1:1")
        };
        let dataset = pass_through_dataset(&dir, &flags).expect("pass-through dataset");
        assert_eq!(dataset["graph"]["emitWarmup"], serde_json::json!(true));
        assert_eq!(dataset["graph"]["warmupPasses"], serde_json::json!(3));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn fresh_temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "replay-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// The credential canary the redaction tests plant: a URL carrying both
    /// userinfo and a credential-named query parameter.
    const CREDENTIALED_RUNTIME: &str =
        "http://replay-user:REPLAY-SECRET@127.0.0.1:8000/v1?api_key=QUERY-SECRET&keep=1";
    /// Its recorded form: userinfo and the credential query value redacted,
    /// every benign byte preserved.
    const REDACTED_RUNTIME: &str = "http://<redacted>@127.0.0.1:8000/v1?api_key=<redacted>&keep=1";

    #[test]
    fn replay_config_records_only_the_redacted_endpoint_url() {
        // The generated config is persisted evidence: the endpoint URL it
        // records never carries credentials. The engine receives the real
        // URL separately through the `--url` argv overlay, which supersedes
        // the file value.
        let dir = fresh_temp_dir("config-redact");
        let config_path = dir.join("replay-config.yaml");
        let flags = test_flags(&dir, CREDENTIALED_RUNTIME);
        let dataset = serde_json::json!({"name": "replay", "type": "file", "path": dir, "format": "agent_recording"});
        write_replay_config(&config_path, &dataset, &flags, "mock", false).expect("config writes");
        let text = std::fs::read_to_string(&config_path).expect("read config");
        assert!(
            !text.contains("REPLAY-SECRET") && !text.contains("QUERY-SECRET"),
            "the persisted config never carries credentials: {text}"
        );
        let document: serde_json::Value = serde_yaml::from_str(&text).expect("config parses");
        assert_eq!(
            document["benchmark"]["endpoint"]["url"],
            serde_json::json!(REDACTED_RUNTIME)
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn topology_records_only_the_redacted_endpoint_authority() {
        // The recorded authority strips userinfo AND credential-carrying
        // query parameters (redact_url), never the ad-hoc userinfo-only strip
        // the probes need for anonymous connections.
        let dir = fresh_temp_dir("topology-redact");
        let flags = test_flags(&dir, CREDENTIALED_RUNTIME);
        write_topology(&dir, &flags, None, false).expect("topology writes");
        let text = std::fs::read_to_string(dir.join("topology.json")).expect("read topology");
        assert!(
            !text.contains("REPLAY-SECRET") && !text.contains("QUERY-SECRET"),
            "the recorded topology never carries credentials: {text}"
        );
        let topology: serde_json::Value = serde_json::from_str(&text).expect("topology parses");
        assert_eq!(
            topology["endpoint"]["authority"],
            serde_json::json!(REDACTED_RUNTIME)
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn corrupt_backend_metadata_is_preserved_and_merge_fails() {
        let dir = fresh_temp_dir("backend-metadata-corrupt");
        let path = dir.join("backend-metadata.json");
        let corrupt = br#"{"schema_version":1,"tool_backend":"#;
        std::fs::write(&path, corrupt).expect("write corrupt metadata");

        let error = backend_metadata::merge_into_artifact(
            &dir,
            &backend_metadata::EndpointMetadata::default(),
        )
        .expect_err("corrupt existing metadata must fail the merge");
        assert!(
            error
                .to_string()
                .contains(&format!("parsing {}", path.display())),
            "unexpected error: {error:#}"
        );
        assert_eq!(
            std::fs::read(&path).expect("read preserved metadata"),
            corrupt,
            "a failed merge must not replace the original artifact"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn missing_backend_metadata_is_initialized_with_the_endpoint_section() {
        let dir = fresh_temp_dir("backend-metadata-missing");
        let path = dir.join("backend-metadata.json");
        let metadata = backend_metadata::EndpointMetadata::default();

        backend_metadata::merge_into_artifact(&dir, &metadata)
            .expect("a missing artifact is initialized");

        let document: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).expect("read merged metadata"))
                .expect("merged metadata parses");
        assert_eq!(
            document,
            serde_json::json!({
                "schema_version": 1,
                "endpoint": serde_json::to_value(&metadata).expect("endpoint serializes"),
            })
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn existing_backend_metadata_object_keeps_its_sections_on_merge() {
        let dir = fresh_temp_dir("backend-metadata-existing");
        let path = dir.join("backend-metadata.json");
        std::fs::write(
            &path,
            br#"{"schema_version":1,"tool_backend":{"name":"x"},"endpoint":"stale"}"#,
        )
        .expect("write existing metadata");
        let metadata = backend_metadata::EndpointMetadata::default();

        backend_metadata::merge_into_artifact(&dir, &metadata)
            .expect("an existing object is merged");

        let document: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).expect("read merged metadata"))
                .expect("merged metadata parses");
        assert_eq!(document["tool_backend"], serde_json::json!({"name": "x"}));
        assert_eq!(
            document["endpoint"],
            serde_json::to_value(&metadata).expect("endpoint serializes")
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn unreadable_backend_metadata_is_reported_with_context_and_left_untouched() {
        // A directory at the artifact path is present but not a readable
        // regular file on every platform: not "missing", so the merge fails
        // instead of initializing over it.
        let dir = fresh_temp_dir("backend-metadata-unreadable");
        let path = dir.join("backend-metadata.json");
        std::fs::create_dir(&path).expect("create directory at the artifact path");

        let error = backend_metadata::merge_into_artifact(
            &dir,
            &backend_metadata::EndpointMetadata::default(),
        )
        .expect_err("an unreadable existing artifact must fail the merge");
        assert!(
            format!("{error:#}").contains(&format!("reading {}", path.display())),
            "unexpected error: {error:#}"
        );
        assert!(path.is_dir(), "a failed merge must leave the original");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn non_object_backend_metadata_is_an_error_and_preserved() {
        let dir = fresh_temp_dir("backend-metadata-non-object");
        let path = dir.join("backend-metadata.json");
        for original in [
            &b"[]"[..],
            b"1",
            b"\"x\"",
            b"true",
            b"null",
            b"[{\"endpoint\":1}]",
        ] {
            std::fs::write(&path, original).expect("write non-object metadata");

            let error = backend_metadata::merge_into_artifact(
                &dir,
                &backend_metadata::EndpointMetadata::default(),
            )
            .expect_err("non-object metadata must fail the merge, not panic");
            let message = format!("{error:#}");
            assert!(
                message.contains(&format!(
                    "backend-metadata artifact {} is not a JSON object",
                    path.display()
                )),
                "unexpected error: {message}"
            );
            assert_eq!(
                std::fs::read(&path).expect("read preserved metadata"),
                original,
                "a failed merge must not replace the original artifact"
            );
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_backend_metadata_is_refused_and_its_target_untouched() {
        let dir = fresh_temp_dir("backend-metadata-symlink");
        let target = dir.join("target.json");
        let original = br#"{"schema_version":1}"#;
        std::fs::write(&target, original).expect("write symlink target");
        let path = dir.join("backend-metadata.json");
        std::os::unix::fs::symlink(&target, &path).expect("create symlink");

        let error = backend_metadata::merge_into_artifact(
            &dir,
            &backend_metadata::EndpointMetadata::default(),
        )
        .expect_err("a symlinked artifact must be refused");
        assert!(
            format!("{error:#}").contains(&format!("reading {}", path.display())),
            "unexpected error: {error:#}"
        );
        assert_eq!(
            std::fs::read(&target).expect("read symlink target"),
            original,
            "a refused merge must not write through the symlink"
        );
        assert!(
            std::fs::symlink_metadata(&path)
                .expect("symlink metadata")
                .file_type()
                .is_symlink(),
            "a refused merge must leave the symlink in place"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn probe_strip_removes_userinfo_without_a_redaction_marker() {
        // The metadata probes connect anonymously: the stripper removes
        // userinfo entirely rather than leaving a `<redacted>@` marker that
        // reqwest would turn into a bogus Authorization header.
        assert_eq!(
            backend_metadata::strip_userinfo("http://user:pass@host:1/v1?x=1"),
            "http://host:1/v1?x=1"
        );
        assert_eq!(
            backend_metadata::strip_userinfo("http://host:1/v1"),
            "http://host:1/v1"
        );
    }

    /// Harvest start-of-run metadata from a private-CA HTTPS peer whose only
    /// answering surface is `/v1/models`, in a child whose trust is
    /// `selection` plus `environment`. Returns `None` in the parent.
    fn harvest_over_private_tls(
        test: &str,
        selection: aiperf_test_support::private_tls::TrustSelection,
        environment: &[(&str, Option<&str>)],
    ) -> Option<(
        backend_metadata::EndpointMetadata,
        aiperf_test_support::private_tls::TlsPeer,
    )> {
        let pki = aiperf_test_support::private_tls::isolated(test, selection, environment)?;
        let peer = aiperf_test_support::private_tls::TlsPeer::serve(
            pki.server_config(false),
            |_, path| match path {
                "/v1/models" => (200, br#"{"data":[]}"#.to_vec()),
                _ => (404, Vec::new()),
            },
        );
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let metadata = runtime.block_on(backend_metadata::harvest_start(&format!(
            "{}/v1",
            peer.origin()
        )));
        Some((metadata, peer))
    }

    /// The probes trust an endpoint that only the private CA named by
    /// `SSL_CERT_FILE` anchors, as the replayed run's transport does.
    #[test]
    fn replay_probes_trust_the_private_ca_named_by_ssl_cert_file() {
        let Some((metadata, peer)) = harvest_over_private_tls(
            concat!(
                module_path!(),
                "::replay_probes_trust_the_private_ca_named_by_ssl_cert_file"
            ),
            aiperf_test_support::private_tls::TrustSelection::PrivateCa,
            &[("AIPERF_HTTP_SSL_VERIFY", None)],
        ) else {
            return;
        };
        assert_eq!(metadata.models, Some(serde_json::json!({"data": []})));
        assert!(!peer.requests().is_empty());
    }

    /// An emptied `SSL_CERT_FILE` narrows the probes with no fallback: every
    /// handshake fails, nothing is requested and the evidence stays absent.
    #[test]
    fn replay_probes_with_an_empty_ssl_cert_file_send_no_request() {
        let Some((metadata, peer)) = harvest_over_private_tls(
            concat!(
                module_path!(),
                "::replay_probes_with_an_empty_ssl_cert_file_send_no_request"
            ),
            aiperf_test_support::private_tls::TrustSelection::Empty,
            &[("AIPERF_HTTP_SSL_VERIFY", None)],
        ) else {
            return;
        };
        assert!(metadata.models.is_none() && metadata.engine.is_empty());
        assert!(peer.connections() > 0);
        assert!(peer.requests().is_empty());
    }

    /// A valid but unrelated CA in `SSL_CERT_FILE` does not anchor the peer.
    #[test]
    fn replay_probes_with_an_unrelated_ssl_cert_file_send_no_request() {
        let Some((metadata, peer)) = harvest_over_private_tls(
            concat!(
                module_path!(),
                "::replay_probes_with_an_unrelated_ssl_cert_file_send_no_request"
            ),
            aiperf_test_support::private_tls::TrustSelection::UnrelatedCa,
            &[("AIPERF_HTTP_SSL_VERIFY", None)],
        ) else {
            return;
        };
        assert!(metadata.models.is_none() && metadata.engine.is_empty());
        assert!(peer.connections() > 0);
        assert!(peer.requests().is_empty());
    }

    /// A plaintext endpoint never handshakes, so its probes neither read the
    /// opt-out nor need the trust store: with an unparseable opt-out and an
    /// emptied store they still collect evidence over plain HTTP.
    #[test]
    fn replay_probes_of_a_plaintext_endpoint_ignore_tls_policy() {
        const TEST: &str = concat!(
            module_path!(),
            "::replay_probes_of_a_plaintext_endpoint_ignore_tls_policy"
        );
        if aiperf_test_support::isolation::ran_in_child(
            TEST,
            &[
                ("SSL_CERT_FILE", Some("")),
                ("SSL_CERT_DIR", None),
                ("AIPERF_HTTP_SSL_VERIFY", Some("maybe")),
            ],
        ) {
            return;
        }
        use std::io::{Read as _, Write as _};
        let listener = std::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            // Answer `/v1/models` and 404 everything else until the sentinel.
            let mut targets = Vec::new();
            for socket in listener.incoming() {
                let mut socket = socket.unwrap();
                let mut head = Vec::new();
                let mut byte = [0_u8; 1];
                while !head.ends_with(b"\r\n\r\n") && socket.read(&mut byte).unwrap_or(0) == 1 {
                    head.push(byte[0]);
                }
                let head = String::from_utf8(head).unwrap();
                if head.starts_with("STOP") {
                    return targets;
                }
                let target = head.split(' ').nth(1).unwrap_or_default().to_owned();
                let (status, body): (&str, &[u8]) = if target == "/v1/models" {
                    ("200 OK", br#"{"data":[]}"#)
                } else {
                    ("404 Not Found", b"")
                };
                let response = format!(
                    "HTTP/1.1 {status}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                    body.len()
                );
                let _ = socket.write_all(response.as_bytes());
                let _ = socket.write_all(body);
                targets.push(target);
            }
            targets
        });
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let metadata = runtime.block_on(backend_metadata::harvest_start(&format!(
            "http://{address}/v1"
        )));
        std::net::TcpStream::connect(address)
            .unwrap()
            .write_all(b"STOP\r\n\r\n")
            .unwrap();
        assert!(server.join().unwrap().contains(&"/v1/models".to_owned()));
        assert_eq!(metadata.models, Some(serde_json::json!({"data": []})));
    }

    /// The host-local `AIPERF_HTTP_SSL_VERIFY=false` opt-out the replayed run
    /// honors applies to its probes too, even with an emptied store.
    #[test]
    fn replay_probes_follow_the_host_ssl_verify_opt_out() {
        let Some((metadata, _peer)) = harvest_over_private_tls(
            concat!(
                module_path!(),
                "::replay_probes_follow_the_host_ssl_verify_opt_out"
            ),
            aiperf_test_support::private_tls::TrustSelection::Empty,
            &[("AIPERF_HTTP_SSL_VERIFY", Some("false"))],
        ) else {
            return;
        };
        assert_eq!(metadata.models, Some(serde_json::json!({"data": []})));
    }

    /// An unparseable opt-out is never read as either answer: the probes are
    /// skipped and the peer is never dialed.
    #[test]
    fn replay_probes_skip_an_unparseable_host_ssl_verify() {
        let Some((metadata, peer)) = harvest_over_private_tls(
            concat!(
                module_path!(),
                "::replay_probes_skip_an_unparseable_host_ssl_verify"
            ),
            aiperf_test_support::private_tls::TrustSelection::PrivateCa,
            &[("AIPERF_HTTP_SSL_VERIFY", Some("maybe"))],
        ) else {
            return;
        };
        assert!(metadata.models.is_none() && metadata.engine.is_empty());
        assert_eq!(peer.connections(), 0);
    }

    #[test]
    fn run_denominators_count_only_verified_successes_as_completed() {
        let classifications = vec![
            Some("successful".to_owned()),
            Some("failed".to_owned()),
            Some("partial".to_owned()),
            None,
        ];
        let (completed, failed) = run_denominator_counts(&classifications, 4);
        assert_eq!(completed, 1);
        assert_eq!(failed, 3);
    }

    #[test]
    fn run_denominators_count_absent_trials_as_failed() {
        // Two admitted trials never reached a terminal record (contained
        // environment failure, or the run stopped early): the checkpoint
        // holds only the completed one, and the absence must not be hidden.
        let classifications = vec![Some("successful".to_owned())];
        let (completed, failed) = run_denominator_counts(&classifications, 3);
        assert_eq!(completed, 1);
        assert_eq!(failed, 2);
    }

    #[test]
    fn run_denominators_fail_closed_without_checkpoint_entries() {
        let (completed, failed) = run_denominator_counts(&[], 2);
        assert_eq!(completed, 0);
        assert_eq!(failed, 2);
    }

    #[test]
    fn run_denominators_merge_into_binding_evidence() {
        let dir = std::env::temp_dir().join(format!(
            "replay-denominators-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("replay-binding.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "schema": aiperf_core::config::model::dataset::EVAL_REPLAY_BINDING_SCHEMA,
                "denominators": {"selected": 3, "admitted": 2, "excluded": 1},
            }))
            .unwrap(),
        )
        .unwrap();
        rewrite_binding_run_facts(&dir, 1, 1, &std::collections::BTreeSet::new()).unwrap();
        let evidence: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("replay-binding.json")).unwrap())
                .unwrap();
        assert_eq!(
            evidence["denominators"],
            serde_json::json!({
                "selected": 3,
                "admitted": 2,
                "excluded": 1,
                "completed": 1,
                "failed": 1,
            })
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn checkpoint_fidelity_annotations_union_into_binding_evidence() {
        let dir = std::env::temp_dir().join(format!(
            "replay-annotations-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("replay-checkpoint.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "version": 3,
                "completed": [
                    {"identity": {"adapter": "a", "task_id": "t1"},
                     "completed": {"classification": "successful",
                        "fidelity_annotations": ["serialized_async"]}},
                    {"identity": {"adapter": "a", "task_id": "t2"},
                     "completed": {"classification": "failed",
                        "fidelity_annotations": ["unknown_think_time", "serialized_async"]}},
                ],
            }))
            .unwrap(),
        )
        .unwrap();
        std::fs::write(
            dir.join("replay-binding.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "schema": aiperf_core::config::model::dataset::EVAL_REPLAY_BINDING_SCHEMA,
                "denominators": {"selected": 2, "admitted": 2, "excluded": 0},
            }))
            .unwrap(),
        )
        .unwrap();
        merge_run_denominators(&dir, 2);
        let evidence: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("replay-binding.json")).unwrap())
                .unwrap();
        assert_eq!(
            evidence["denominators"],
            serde_json::json!({"selected": 2, "admitted": 2, "excluded": 0, "completed": 1, "failed": 1})
        );
        assert_eq!(
            evidence["fidelity_annotations"],
            serde_json::json!(["serialized_async", "unknown_think_time"])
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn run_dir_with_co_location(
        root: &Path,
        hardware: &str,
        daemon: &str,
        status: &str,
    ) -> PathBuf {
        // Display facts are data, not path components: hardware can contain
        // Windows-reserved characters or line breaks. The outer test owns root,
        // which callers use both as an existing directory and as a parent that
        // does not exist yet (`root/a`, `root/b`), so the parent is created
        // here rather than assumed.
        std::fs::create_dir_all(root).unwrap();
        let dir = tempfile::Builder::new()
            .prefix("comparison-run-")
            .tempdir_in(root)
            .unwrap()
            .keep();
        std::fs::write(
            dir.join("topology.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "schema": REPLAY_TOPOLOGY_SCHEMA,
                "hardware": hardware,
                "endpoint": {"authority": "http://127.0.0.1:8000"},
                "client": {"hostname": "host", "os": "linux", "arch": "x86_64"},
                "docker": {"daemon": daemon, "server_version": "27.0.0", "platform": "linux/amd64"},
                "host": {"cpus": 64, "memory_bytes": 1024_u64 << 30},
                "images": {"recorded": ["img@sha256:".to_owned() + &"a".repeat(64)], "executed": ["img@sha256:".to_owned() + &"a".repeat(64)]},
                "concurrency": 1,
                "cache_isolation": "fresh",
                "co_location": {"status": status},
            }))
            .unwrap(),
        )
        .unwrap();
        std::fs::write(
            dir.join("profile_export_aiperf.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "time_to_first_token": {"avg": 100.0},
                "inter_token_latency": {"avg": 5.0},
                "output_token_throughput": {"avg": 1000.0},
                "request_throughput": {"avg": 2.0},
            }))
            .unwrap(),
        )
        .unwrap();
        std::fs::write(
            dir.join("profile_export_graph_tool_time.json"),
            serde_json::to_vec_pretty(&serde_json::json!({"total_s": 4.0, "mean_s": 0.5})).unwrap(),
        )
        .unwrap();
        std::fs::write(
            dir.join("profile_export_graph_trace_summary.json"),
            serde_json::to_vec_pretty(&serde_json::json!({"aggregate": {"total_s": 10.0}}))
                .unwrap(),
        )
        .unwrap();
        dir
    }

    fn compare_dirs(a: &Path, b: &Path, declared: &[&str]) -> serde_json::Value {
        let flags = CompareFlags {
            run_a: a.to_path_buf(),
            run_b: b.to_path_buf(),
            controlled_differences: declared.iter().map(|s| (*s).to_owned()).collect(),
            families: Vec::new(),
            format: "json".to_owned(),
            output: None,
        };
        build_compare_report(&flags).unwrap()
    }

    #[test]
    fn markdown_metric_cells_render_numbers_and_each_null_position() {
        let report = serde_json::json!({
            "facts": [],
            "families": {
                "model_side": {
                    "verdict": "incomparable",
                    "annotations": ["metric_coverage_partial"],
                    "coverage": {
                        "baseline_only": ["baseline_only"],
                        "candidate_only": ["candidate_only"]
                    },
                    "metrics": [
                        {"metric": "paired", "a": 1, "b": 2, "delta": 1, "delta_pct": 100},
                        {"metric": "baseline_only", "a": 2, "b": null, "delta": null, "delta_pct": null},
                        {"metric": "candidate_only", "a": null, "b": 3, "delta": null, "delta_pct": null}
                    ]
                }
            }
        });
        let markdown = compare_markdown(&report);
        for expected in [
            "| paired | 1 | 2 | 1 | 100 |",
            "| baseline_only | 2 | unknown | unknown | unknown |",
            "| candidate_only | unknown | 3 | unknown | unknown |",
        ] {
            assert_eq!(
                markdown.lines().filter(|line| *line == expected).count(),
                1,
                "every metric value cell must use the text projection: {markdown}"
            );
        }
        assert!(report["families"]["model_side"]["metrics"][1]["b"].is_null());
        assert!(report["families"]["model_side"]["metrics"][2]["a"].is_null());
    }

    #[test]
    fn markdown_projection_renders_fact_values_as_text_not_json() {
        // The Markdown projection is the human-readable form of the same
        // document. Formatting a `serde_json::Value` with `{}` prints its JSON
        // *encoding*, so a string fact reached the reader quoted (`"h100"`)
        // and the `images` object reached it as a compact JSON blob inside a
        // table cell. A reader could not tell a fact's value from a JSON
        // literal, and the object form was unreadable in a table. An
        // operator-supplied `--hardware` string that carries `|` also ended
        // the cell and shifted every later column.
        let root = tempfile::tempdir().unwrap();
        let a = run_dir_with_co_location(root.path(), "h100", "local", "attested");
        let b = run_dir_with_co_location(root.path(), "h100", "local", "attested");
        assert_ne!(
            a, b,
            "equal display facts must still have independent fixture directories"
        );
        let markdown = compare_markdown(&compare_dirs(&a, &b, &[]));

        assert!(
            markdown.contains("| hardware | h100 | h100 | match |"),
            "a string fact must render as its text, not as quoted JSON:\n{markdown}"
        );
        assert!(
            !markdown.contains("\"h100\""),
            "no fact value may carry JSON quote marks:\n{markdown}"
        );
        let image = "img@sha256:".to_owned() + &"a".repeat(64);
        assert!(
            markdown.contains(&format!("recorded: {image}"))
                && markdown.contains(&format!("executed: {image}")),
            "an object fact must render as readable `key: value` pairs:\n{markdown}"
        );
        assert!(
            !markdown.contains("{\"recorded\""),
            "no fact value may render as a JSON object in a table cell:\n{markdown}"
        );

        // Delimiters and physical line breaks are data inside one fact cell.
        for (hardware, rendered) in [
            ("h100|a100", "h100\\|a100"),
            ("h100\na100", "h100\\na100"),
            ("h100\ra100", "h100\\ra100"),
            ("h100\r\na100", "h100\\r\\na100"),
        ] {
            let candidate = run_dir_with_co_location(root.path(), hardware, "local", "attested");
            let markdown = compare_markdown(&compare_dirs(&a, &candidate, &[]));
            let rows: Vec<_> = markdown
                .lines()
                .filter(|line| line.starts_with("| hardware |"))
                .collect();
            let expected = format!("| hardware | h100 | {rendered} | undeclared_mismatch |");
            assert_eq!(
                rows,
                [expected.as_str()],
                "a fact value must stay inside one complete row: {markdown}"
            );
            assert!(
                markdown.contains("| concurrency |"),
                "later rows survive: {markdown}"
            );
        }
    }

    #[test]
    fn matching_topologies_compare_every_family() {
        let root = tempfile::tempdir().unwrap();
        let a = run_dir_with_co_location(root.path(), "h100", "local", "attested");
        let b = run_dir_with_co_location(root.path(), "h100", "local", "attested");
        let report = compare_dirs(&a, &b, &[]);
        assert_eq!(report["families"]["model_side"]["verdict"], "comparable");
        assert_eq!(report["families"]["tool_e2e"]["verdict"], "comparable");
        assert_eq!(
            report["families"]["tool_e2e"]["annotations"],
            serde_json::json!(["co_location_attested_not_proven"])
        );
        assert_eq!(
            report["families"]["model_side"]["metrics"]
                .as_array()
                .unwrap()
                .len(),
            4
        );
    }

    #[test]
    fn a_metric_only_the_candidate_measured_is_reported_not_dropped() {
        // The baseline's export carries neither an output-token-throughput
        // average nor a request-throughput average; the candidate has both.
        // Iterating only the baseline's metrics silently omitted the
        // candidate's measurements, so the report read as if both runs
        // measured the same set. Every candidate-only metric must appear with
        // `a: null`, mirroring the `b: null` the baseline-only case emits.
        let root = tempfile::tempdir().unwrap();
        let a = run_dir_with_co_location(root.path(), "h100", "local", "attested");
        let b = root.path().join("candidate");
        std::fs::create_dir(&b).unwrap();
        // Copy before reducing the baseline export below: reversing those steps
        // would give both arms the reduced export and invalidate this fixture.
        for entry in std::fs::read_dir(&a).unwrap() {
            let entry = entry.unwrap();
            std::fs::copy(entry.path(), b.join(entry.file_name())).unwrap();
        }
        std::fs::write(
            a.join("profile_export_aiperf.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "time_to_first_token": {"avg": 50.0},
                "inter_token_latency": {"avg": 5.0},
            }))
            .unwrap(),
        )
        .unwrap();
        let report = compare_dirs(&a, &b, &[]);
        let metrics = report["families"]["model_side"]["metrics"]
            .as_array()
            .unwrap();
        for (metric, candidate_value) in [
            ("output_token_throughput_per_s", 1000.0),
            ("request_throughput_per_s", 2.0),
        ] {
            let row = metrics
                .iter()
                .find(|row| row["metric"] == metric)
                .unwrap_or_else(|| {
                    panic!("the candidate-only {metric} row is missing: {metrics:?}")
                });
            assert!(
                row["a"].is_null(),
                "the baseline never measured {metric}, so its side is null: {row}"
            );
            assert_eq!(row["b"], serde_json::json!(candidate_value));
            assert!(
                row.get("delta").is_none() && row.get("delta_pct").is_none(),
                "a delta needs both sides: {row}"
            );
        }
        let names: Vec<_> = metrics
            .iter()
            .map(|row| row["metric"].as_str().unwrap())
            .collect();
        // Pin the export-backed rows exactly: baseline rows retain recording
        // order, followed by the two candidate-only rows. Normalized-metric
        // ordering is outside this test's claim because the writer's
        // object-shaped `metrics.json` is not consumed by `model_side_metrics`.
        assert_eq!(
            names,
            [
                "ttft_ms",
                "itl_ms",
                "output_token_throughput_per_s",
                "request_throughput_per_s",
            ]
        );
        assert_eq!(metrics[0]["delta"], serde_json::json!(50.0));
        assert_eq!(metrics[0]["delta_pct"], serde_json::json!(100.0));
        let csv = compare_csv(&report);
        assert!(
            csv.contains("model_side,request_throughput_per_s,null,2.0,null,null,"),
            "{csv}"
        );
        let markdown = compare_markdown(&report);
        assert!(
            markdown.contains("| request_throughput_per_s | unknown | 2.0 | unknown | unknown |"),
            "{markdown}"
        );
    }

    #[test]
    fn unattested_runs_are_annotation_only_for_tool_metrics() {
        // Absent proof or attestation, a run is prohibited from the co-located
        // whole-system claim: tool-inclusive comparisons are annotation-only
        // from the start, however well the facts match.
        let root = tempfile::tempdir().unwrap();
        let a = run_dir_with_co_location(root.path(), "h100", "local", "attested");
        let b = run_dir_with_co_location(root.path(), "h100", "local", "unknown");
        let report = compare_dirs(&a, &b, &[]);
        assert_eq!(report["families"]["model_side"]["verdict"], "comparable");
        assert_eq!(report["families"]["tool_e2e"]["verdict"], "annotation_only");
        assert_eq!(
            report["families"]["tool_e2e"]["annotations"],
            serde_json::json!(["co_location_unproven"])
        );
    }

    #[test]
    fn an_intentional_difference_is_annotated_not_a_mismatch() {
        let root = tempfile::tempdir().unwrap();
        let a = run_dir_with_co_location(root.path(), "h100", "local", "attested");
        let b = run_dir_with_co_location(root.path(), "b200", "local", "attested");
        let report = compare_dirs(&a, &b, &["hardware"]);
        assert_eq!(
            report["families"]["model_side"]["verdict"],
            "comparable_difference_annotated"
        );
        assert_eq!(
            report["families"]["tool_e2e"]["verdict"],
            "comparable_difference_annotated"
        );
    }

    #[test]
    fn an_undeclared_mismatch_annotates_model_side_and_blocks_tool_verdicts() {
        let root = tempfile::tempdir().unwrap();
        let a = run_dir_with_co_location(root.path(), "h100", "local", "attested");
        let b = run_dir_with_co_location(root.path(), "b200", "local", "attested");
        let report = compare_dirs(&a, &b, &[]);
        assert_eq!(
            report["families"]["model_side"]["verdict"],
            "comparable_difference_annotated"
        );
        assert_eq!(report["families"]["tool_e2e"]["verdict"], "annotation_only");
    }

    #[test]
    fn an_absent_model_export_with_tool_metrics_is_a_labelled_partial_comparison() {
        let root = tempfile::tempdir().unwrap();
        let a = run_dir_with_co_location(&root.path().join("a"), "h100", "local", "attested");
        let b = run_dir_with_co_location(&root.path().join("b"), "h100", "local", "attested");
        std::fs::remove_file(a.join("profile_export_aiperf.json")).unwrap();
        std::fs::remove_file(a.join("profile_export_graph_trace_summary.json")).unwrap();

        let report = compare_dirs(&a, &b, &[]);
        let model = &report["families"]["model_side"];
        assert_eq!(model["verdict"], "comparable");
        assert_eq!(
            model["annotations"],
            serde_json::json!([METRIC_COVERAGE_PARTIAL])
        );
        assert_eq!(
            model["coverage"]["candidate_only"],
            serde_json::json!([
                "itl_ms",
                "output_token_throughput_per_s",
                "request_throughput_per_s",
                "ttft_ms",
            ])
        );
        let rows = model["metrics"].as_array().unwrap();
        assert_eq!(rows.len(), 4);
        assert!(
            rows.iter()
                .all(|row| row["a"].is_null() && row["b"].is_number())
        );
        assert_eq!(
            report["families"]["tool_e2e"]["metrics"][0],
            serde_json::json!({
                "metric": "tool_total_s", "a": 4.0, "b": 4.0, "delta": 0.0, "delta_pct": 0.0,
            })
        );
    }

    #[test]
    fn an_empty_model_family_labels_no_measurements_in_every_projection() {
        let root = tempfile::tempdir().unwrap();
        let a = run_dir_with_co_location(&root.path().join("a"), "h100", "local", "attested");
        let b = run_dir_with_co_location(&root.path().join("b"), "h100", "local", "attested");
        for dir in [&a, &b] {
            std::fs::remove_file(dir.join("profile_export_aiperf.json")).unwrap();
            std::fs::remove_file(dir.join("profile_export_graph_trace_summary.json")).unwrap();
        }

        let report = compare_dirs(&a, &b, &[]);
        let model = &report["families"]["model_side"];
        assert_eq!(model["verdict"], "comparable");
        assert_eq!(model["annotations"], serde_json::json!([NO_MEASUREMENTS]));
        assert_eq!(model["metrics"], serde_json::json!([]));
        let csv = compare_csv(&report);
        assert!(
            csv.contains("model_side,,,,,,comparable,no_measurements\n"),
            "{csv}"
        );
        let markdown = compare_markdown(&report);
        let model_section = markdown
            .split("## model_side")
            .nth(1)
            .unwrap()
            .split("## tool_e2e")
            .next()
            .unwrap();
        assert!(
            model_section.contains("annotations: no_measurements"),
            "{markdown}"
        );
        assert!(
            model_section.contains("No measurements available to this comparison in either run."),
            "{markdown}"
        );
        assert!(!model_section.contains("| metric |"), "{markdown}");
        assert_eq!(report["families"]["tool_e2e"]["metrics"][0]["a"], 4.0);
    }

    #[test]
    fn an_empty_tool_family_also_labels_no_measurements() {
        let root = tempfile::tempdir().unwrap();
        let a = run_dir_with_co_location(&root.path().join("a"), "h100", "local", "attested");
        let b = run_dir_with_co_location(&root.path().join("b"), "h100", "local", "attested");
        for dir in [&a, &b] {
            std::fs::remove_file(dir.join("profile_export_graph_tool_time.json")).unwrap();
            std::fs::remove_file(dir.join("profile_export_graph_trace_summary.json")).unwrap();
        }
        let report = compare_dirs(&a, &b, &[]);
        assert_eq!(
            report["families"]["tool_e2e"]["annotations"],
            serde_json::json!(["co_location_attested_not_proven", NO_MEASUREMENTS])
        );
        assert_eq!(
            report["families"]["tool_e2e"]["metrics"],
            serde_json::json!([])
        );
        assert_eq!(
            report["families"]["model_side"]["annotations"],
            serde_json::json!([])
        );
    }

    #[test]
    fn unknown_facts_never_match_and_tool_verdicts_become_undetermined() {
        let root = tempfile::tempdir().unwrap();
        let a = run_dir_with_co_location(root.path(), "h100", "local", "attested");
        let b = run_dir_with_co_location(root.path(), "h100", "unknown", "attested");
        let report = compare_dirs(&a, &b, &[]);
        assert!(
            report["facts"]
                .as_array()
                .unwrap()
                .iter()
                .any(|fact| fact["fact"] == "docker" && fact["decision"] == "unknown")
        );
        assert_eq!(
            report["families"]["model_side"]["verdict"],
            "comparable_with_caveat"
        );
        assert_eq!(report["families"]["tool_e2e"]["verdict"], "undetermined");
    }

    #[test]
    fn a_declared_controlled_difference_is_annotated_not_blocked() {
        // --controlled-difference hardware declares the mismatch intentional:
        // it is annotated on both families, never silently matched and never
        // treated as an undeclared blocker.
        let root = tempfile::tempdir().unwrap();
        let a = run_dir_with_co_location(root.path(), "h100", "local", "attested");
        let b = run_dir_with_co_location(root.path(), "gb200", "local", "attested");
        let report = compare_dirs(&a, &b, &["hardware"]);
        assert!(
            report["facts"]
                .as_array()
                .unwrap()
                .iter()
                .any(|fact| fact["fact"] == "hardware"
                    && fact["decision"] == "declared_intentional_difference")
        );
        assert_eq!(
            report["families"]["model_side"]["verdict"],
            "comparable_difference_annotated"
        );
        assert_eq!(
            report["families"]["tool_e2e"]["verdict"],
            "comparable_difference_annotated"
        );
    }

    fn write_checkpoint_segment_count(dir: &Path, segment_count: u32) {
        std::fs::write(
            dir.join("replay-checkpoint.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "version": 1,
                "segment_count": segment_count,
            }))
            .unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn a_resumed_segment_marks_every_family_undetermined() {
        // The checkpoint knows every completed trial across segments; the
        // run's top-level artifacts cover only the latest one. Comparison
        // marks both families undetermined with the resumed_segment label
        // and still prints the numbers, never averaging segments silently.
        let root = tempfile::tempdir().unwrap();
        let a = run_dir_with_co_location(root.path(), "h100", "local", "attested");
        let b = run_dir_with_co_location(root.path(), "h100-2", "local", "attested");
        write_checkpoint_segment_count(&a, 2);
        write_checkpoint_segment_count(&b, 1);
        let report = compare_dirs(&a, &b, &[]);
        assert_eq!(report["families"]["model_side"]["verdict"], "undetermined");
        assert_eq!(
            report["families"]["model_side"]["annotations"],
            serde_json::json!(["resumed_segment"])
        );
        assert_eq!(report["families"]["tool_e2e"]["verdict"], "undetermined");
        assert!(
            report["families"]["tool_e2e"]["annotations"]
                .as_array()
                .unwrap()
                .contains(&serde_json::json!("resumed_segment")),
            "tool_e2e carries the label beside any co-location annotation: {}",
            report["families"]["tool_e2e"]["annotations"]
        );
        assert_eq!(report["segments"], serde_json::json!({"a": 2, "b": 1}));
        assert!(
            !report["families"]["model_side"]["metrics"]
                .as_array()
                .unwrap()
                .is_empty(),
            "the segment's metrics are printed, labelled, never dropped"
        );
    }

    #[test]
    fn a_corrupt_checkpoint_never_establishes_segment_comparability() {
        for corrupt_candidate in [false, true] {
            let root = tempfile::tempdir().unwrap();
            let a = run_dir_with_co_location(&root.path().join("a"), "h100", "local", "attested");
            let b = run_dir_with_co_location(&root.path().join("b"), "h100", "local", "attested");
            let corrupt = if corrupt_candidate { &b } else { &a };
            std::fs::write(corrupt.join("replay-checkpoint.json"), b"{ not json").unwrap();
            let report = compare_dirs(&a, &b, &[]);
            for family in ["model_side", "tool_e2e"] {
                assert_eq!(report["families"][family]["verdict"], "undetermined");
                assert!(
                    report["families"][family]["annotations"]
                        .as_array()
                        .unwrap()
                        .contains(&serde_json::json!("checkpoint_unreadable"))
                );
                assert!(
                    !report["families"][family]["metrics"]
                        .as_array()
                        .unwrap()
                        .is_empty()
                );
            }
            assert_eq!(
                report["segments"],
                serde_json::json!({"a": null, "b": null})
            );
        }
    }

    #[test]
    fn optional_artifact_reads_distinguish_absent_from_corrupt() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("replay-binding.json");
        assert!(read_tolerated_compare_json(&path).unwrap().is_none());
        std::fs::write(&path, b"{ not json").unwrap();
        let error = read_tolerated_compare_json(&path).unwrap_err();
        let message = format!("{error:#}");
        assert!(message.contains(&path.display().to_string()), "{message}");
        assert!(message.contains("line 1"), "{message}");
    }

    #[test]
    fn a_single_segment_checkpoint_is_not_flagged() {
        let root = tempfile::tempdir().unwrap();
        let a = run_dir_with_co_location(root.path(), "h100", "local", "attested");
        let b = run_dir_with_co_location(root.path(), "h100", "local", "attested");
        write_checkpoint_segment_count(&a, 1);
        write_checkpoint_segment_count(&b, 1);
        let report = compare_dirs(&a, &b, &[]);
        assert_eq!(report["families"]["model_side"]["verdict"], "comparable");
        assert_eq!(report["families"]["tool_e2e"]["verdict"], "comparable");
        assert_eq!(report["segments"], serde_json::json!({"a": 1, "b": 1}));
    }

    #[test]
    fn a_noop_resume_top_level_refuses_comparison() {
        // A no-op --resume exports an empty report and no graph artifacts;
        // the real exports sit in the profile parent's archive. Comparison
        // refuses clearly rather than issuing verdicts over no measurements.
        let root = tempfile::tempdir().unwrap();
        let a = root.path().join("noop-resume");
        std::fs::create_dir_all(&a).unwrap();
        std::fs::write(
            a.join("topology.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "schema": REPLAY_TOPOLOGY_SCHEMA,
                "hardware": "h100",
            }))
            .unwrap(),
        )
        .unwrap();
        std::fs::write(a.join("profile_export_aiperf.json"), "{}").unwrap();
        write_checkpoint_segment_count(&a, 1);
        let b = run_dir_with_co_location(root.path(), "h100", "local", "attested");
        let flags = CompareFlags {
            run_a: a.clone(),
            run_b: b,
            controlled_differences: Vec::new(),
            families: Vec::new(),
            format: "json".to_owned(),
            output: None,
        };
        let error = build_compare_report(&flags).expect_err("an empty top level refuses");
        let message = format!("{error}");
        assert!(
            message.contains(".aiperf-history"),
            "the refusal names the archive the real exports moved to: {message}"
        );
        assert!(
            message.contains(&a.display().to_string()),
            "the refusal names the offending run directory: {message}"
        );
        assert!(
            message.contains("cannot be compared directly"),
            "the archive lacks topology evidence, so it is not a compare input: {message}"
        );
        assert!(
            !message.contains("point replay-compare at that segment directory"),
            "the refusal must not recommend an unusable archive input: {message}"
        );
    }

    /// A failed run never wrote `profile_export_aiperf.json`. That absence is
    /// "no model-side metrics", so the command's own empty-top-level
    /// diagnostic — the one written for exactly this case — must be what the
    /// operator sees, never a raw `reading …: No such file or directory` from
    /// the model-side reader propagating ahead of it.
    #[test]
    fn an_absent_model_export_reaches_the_top_level_diagnostic() {
        let root = tempfile::tempdir().unwrap();
        let a = root.path().join("failed-run");
        std::fs::create_dir_all(&a).unwrap();
        std::fs::write(
            a.join("topology.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "schema": REPLAY_TOPOLOGY_SCHEMA,
                "hardware": "h100",
            }))
            .unwrap(),
        )
        .unwrap();
        let b = run_dir_with_co_location(root.path(), "h100", "local", "attested");
        let flags = CompareFlags {
            run_a: a.clone(),
            run_b: b,
            controlled_differences: Vec::new(),
            families: Vec::new(),
            format: "json".to_owned(),
            output: None,
        };
        let error = build_compare_report(&flags).expect_err("a run with no metrics refuses");
        // `{:#}` renders the whole cause chain, which is what the CLI prints.
        let message = format!("{error:#}");
        assert!(
            message.contains("no replay metrics at the top level"),
            "the command's own diagnostic must be the one reported: {message}"
        );
        assert!(
            !message.contains("No such file or directory"),
            "a missing export is absence, not a raw read failure: {message}"
        );
        assert!(
            message.contains("A failed run may not have produced measurements"),
            "the refusal must explain the failed-run case: {message}"
        );
    }

    /// The narrower rule: absence is tolerated, corruption is not. A present
    /// but malformed export is a real defect and must never be downgraded to
    /// the "no metrics" diagnostic.
    #[test]
    fn a_corrupt_model_export_is_not_read_as_absence() {
        let root = tempfile::tempdir().unwrap();
        let a = root.path().join("corrupt-run");
        std::fs::create_dir_all(&a).unwrap();
        std::fs::write(
            a.join("topology.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "schema": REPLAY_TOPOLOGY_SCHEMA,
                "hardware": "h100",
            }))
            .unwrap(),
        )
        .unwrap();
        std::fs::write(a.join("profile_export_aiperf.json"), b"{not json").unwrap();
        let b = run_dir_with_co_location(root.path(), "h100", "local", "attested");
        let flags = CompareFlags {
            run_a: a,
            run_b: b,
            controlled_differences: Vec::new(),
            families: Vec::new(),
            format: "json".to_owned(),
            output: None,
        };
        let error = build_compare_report(&flags).expect_err("a corrupt export refuses");
        let message = format!("{error:#}");
        assert!(
            message.contains(&format!(
                "parsing {}",
                flags.run_a.join("profile_export_aiperf.json").display()
            )),
            "the parse refusal must identify the run and file: {message}"
        );
        assert!(
            !message.contains("no replay metrics at the top level"),
            "a corrupt export is not the absence diagnostic: {message}"
        );
    }

    #[test]
    fn corrupt_sibling_artifacts_are_not_read_as_absence() {
        for name in [
            "metrics.json",
            "profile_export_graph_tool_time.json",
            "profile_export_graph_trace_summary.json",
        ] {
            let root = tempfile::tempdir().unwrap();
            std::fs::write(root.path().join("topology.json"), "{}").unwrap();
            let artifact = root.path().join(name);
            std::fs::write(&artifact, b"{not json").unwrap();
            let error = load_compare_run(root.path())
                .err()
                .expect("a corrupt sibling artifact refuses even without a model export");
            let message = format!("{error:#}");
            assert!(
                message.contains(&format!("parsing {}", artifact.display())),
                "the corrupt artifact must be named: {message}"
            );
            assert!(
                !message.contains("no replay metrics at the top level"),
                "corruption must not become an empty-run diagnosis: {message}"
            );
        }
    }

    #[test]
    fn oversized_sibling_artifacts_are_not_read_as_absence() {
        for name in [
            "metrics.json",
            "profile_export_graph_tool_time.json",
            "profile_export_graph_trace_summary.json",
        ] {
            let root = tempfile::tempdir().unwrap();
            std::fs::write(root.path().join("topology.json"), "{}").unwrap();
            let artifact = root.path().join(name);
            std::fs::File::create(&artifact)
                .unwrap()
                .set_len(64 * 1024 * 1024 + 1)
                .unwrap();
            let error = load_compare_run(root.path())
                .err()
                .expect("an oversized sibling artifact refuses even without a model export");
            assert_eq!(
                error.to_string(),
                format!("{} exceeds the artifact read bound", artifact.display())
            );
        }
    }

    #[test]
    fn the_controlled_difference_help_names_every_accepted_fact() {
        // The help is the only place a user learns which facts may be
        // declared intentional, while the rejection message lists
        // TOPOLOGY_FACTS. A help that understates the accepted set hides
        // facts the binary actually accepts, so the two must agree.
        let command = <CompareFlags as clap::CommandFactory>::command();
        let arg = command
            .get_arguments()
            .find(|arg| arg.get_id() == "controlled_differences")
            .expect("--controlled-difference is declared");
        let help = arg.get_help().expect("the flag carries help").to_string();
        let advertised: Vec<_> = help
            .split_once("repeatable:")
            .expect("the help introduces its fact list")
            .1
            .trim_end_matches('.')
            .split(',')
            .map(str::trim)
            .collect();
        let accepted: Vec<_> = TOPOLOGY_FACTS.iter().map(|(name, _)| *name).collect();
        assert_eq!(
            advertised, accepted,
            "help and accepted facts must agree exactly"
        );
    }

    #[test]
    fn a_corrupt_artifact_names_the_file_that_failed_to_decode() {
        // The I/O branch of `read_bounded_json` names the path; the decode
        // branch must too, or a corrupt topology.json over a directory of
        // replay artifacts reports "key must be a string at line 1 column 2"
        // with no file name.
        let root = tempfile::tempdir().unwrap();
        let a = run_dir_with_co_location(&root.path().join("a"), "h100", "local", "attested");
        let b = run_dir_with_co_location(&root.path().join("b"), "h100", "local", "attested");
        assert_ne!(a, b);
        std::fs::write(a.join("topology.json"), b"{ not json").unwrap();
        let flags = CompareFlags {
            run_a: a.clone(),
            run_b: b,
            controlled_differences: Vec::new(),
            families: Vec::new(),
            format: "json".to_owned(),
            output: None,
        };
        let error = build_compare_report(&flags).expect_err("a corrupt topology refuses");
        let message = format!("{error}");
        assert!(
            message.contains("topology.json"),
            "the refusal names the corrupt artifact: {message}"
        );
        assert!(
            message.contains(&a.display().to_string()),
            "the refusal names the offending run directory: {message}"
        );
        let chain = format!("{error:#}");
        assert!(
            chain.contains("line 1"),
            "the decode detail survives beside the path: {chain}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn repository_overrides_accept_a_valid_lock_over_64_mib_offline() {
        use aiperf_eval::model::wire::import::{HarborDatasetLockV1, HarborDatasetMemberV1};

        let dir = tempfile::tempdir().unwrap();
        let repository = dir.path().join("repository");
        std::fs::create_dir(&repository).unwrap();
        let task_url = "https://example.invalid/replay-fixture/tasks.git";
        let config = serde_json::json!({
            "schema": "aiperf.eval/1",
            "dataset": {
                "kind": "harbor",
                "lock": "source.lock.json",
                "repositories": { (task_url): repository },
                "fetch": false,
                "max_source_bytes": 1048576,
                "max_source_entries": 100,
                "tasks": ["alpha"],
            },
            "endpoint_profiles": {
                "p": {
                    "urls": ["http://127.0.0.1:9/v1"],
                    "model": "m",
                    "streaming": true,
                }
            },
            "agent": {
                "kind": "native",
                "preset": "aiperf-shell-v1",
                "limits": { "model_calls": 8, "wall_time_seconds": 600.0 },
                "sampling": { "temperature": 0.0, "max_output_tokens": 64 },
            },
            "sandbox": { "verifier_egress": "none" },
            "run": { "seed": 7, "concurrency": { "trials": 1 } },
        });
        std::fs::write(
            dir.path().join("eval.yaml"),
            serde_yaml::to_string(&config).unwrap(),
        )
        .unwrap();

        let registry = serde_json::to_vec(&serde_json::json!([{
            "name": "replay-fixture",
            "version": "1.0",
            "description": "offline replay fixture",
            "tasks": [{
                "name": "alpha",
                "git_url": task_url,
                "git_commit_id": "b".repeat(40),
                "path": "tasks/alpha",
            }],
        }]))
        .unwrap();
        let metadata = aiperf_eval::source::import::resolve_metadata_lock(
            &registry,
            "https://example.invalid/replay-fixture/registry.git",
            &"a".repeat(40),
            "replay-fixture",
            "1.0",
        )
        .unwrap();
        let package_digest =
            aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(b"alpha");
        let lock = HarborDatasetLockV1::from_acquired_members(
            metadata,
            vec![HarborDatasetMemberV1 {
                ordinal: 0,
                name: "alpha".to_owned(),
                harbor_sha256: "3".repeat(64),
                source_digest: package_digest.clone(),
                normalized_package_digest: package_digest,
            }],
        )
        .unwrap();
        let names = vec!["alpha".to_owned()];
        let expected_lock = lock.digest_sha256().to_owned();
        let expected_selection = lock
            .select(&names, None)
            .unwrap()
            .digest_sha256()
            .to_owned();
        let mut raw = vec![b' '; 64 * 1024 * 1024 + 1];
        raw.extend_from_slice(&lock.to_json_bytes().unwrap());
        assert!(raw.len() > 64 * 1024 * 1024);
        std::fs::write(dir.path().join("dataset.lock.json"), &raw).unwrap();

        let large_lock = HarborDatasetLockV1::from_json_bytes(&raw).unwrap();
        assert_eq!(large_lock.digest_sha256(), expected_lock);
        assert_eq!(
            large_lock.select(&names, None).unwrap().digest_sha256(),
            expected_selection
        );
        // The sole member is fully mapped and fetching is disabled: success
        // proves the large lock reaches override resolution without network.
        assert!(resolve_repository_overrides(dir.path()).unwrap().is_none());
    }

    #[test]
    fn repository_overrides_consume_the_validated_stored_config() {
        // The override resolver reads eval.yaml through the binding's own
        // validated, absolutizing reader — never a raw re-parse: a document
        // that parses but fails validation refuses here, not later.
        let dir = std::env::temp_dir().join(format!(
            "replay-overrides-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let yaml = r"
schema: aiperf.eval/bogus
dataset:
  kind: harbor
  lock: source.lock.json
  repositories: {}
  max_source_bytes: 1048576
  max_source_entries: 100
  tasks: [alpha]
endpoint_profiles:
  p:
    urls: ['http://127.0.0.1:9/v1']
    model: m
    streaming: true
agent:
  kind: native
  preset: aiperf-shell-v1
  limits: { model_calls: 8, wall_time_seconds: 600.0 }
  sampling: { temperature: 0.0, max_output_tokens: 64 }
sandbox: { verifier_egress: none }
run: { seed: 7, concurrency: { trials: 1 } }
";
        std::fs::write(dir.join("eval.yaml"), yaml).unwrap();
        let error = resolve_repository_overrides(&dir).unwrap_err();
        let message = format!("{error}");
        assert!(
            message.contains("replay source config"),
            "the validated binder reader must refuse: {message}"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
