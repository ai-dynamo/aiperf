// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native public eval deployment commands. Kubernetes remains control transport;
//! the immutable result receipt, never a mutable current pointer, binds downloads.

mod inputs;
mod results;
mod transport;

#[cfg(test)]
mod tests;

use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::kube::deployment::contracts::contract_digest;
use crate::kube::deployment::contracts::deployment::AIPerfEval;
use crate::kube::deployment::contracts::receipt::{
    NoExecutionReceipt, ReceiptBinding, ReleaseReceipt, ResultReceipt,
};
use anyhow::{Context, Result, ensure};
use clap::{Args, CommandFactory, Parser, Subcommand};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use transport::Transport;

const MAX_DOCUMENT: u64 = 1 << 20;

#[derive(Parser)]
#[command(name = "aiperf kube eval", disable_help_subcommand = true)]
struct EvalCli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Explicit immutable input artifact publication; submission never uploads implicitly.
    Inputs(inputs::Inputs),
    /// Create a detached evaluation from an immutable deployment document.
    Submit(Submit),
    /// Print one identity-bound observation; no phase implies resource release.
    Status(Target),
    /// Observe the same CR until results seal, resources release, intervention is needed, or timeout.
    Observe(Observe),
    /// Request sticky cancellation without deleting control or task resources.
    Cancel(Target),
    /// Download and verify the receipt-bound immutable public report generation.
    Results(Results),
}

#[derive(Args)]
struct Selection {
    /// Explicit kubeconfig file (otherwise the standard kubeconfig is read).
    #[arg(long)]
    kubeconfig: Option<PathBuf>,
    /// Exact kubeconfig context; never the ambient current-context.
    #[arg(long = "kube-context")]
    context: String,
    /// Explicit submission namespace; never a kubeconfig default.
    #[arg(long, short = 'n')]
    namespace: String,
}

#[derive(Args)]
struct Submit {
    #[command(flatten)]
    selection: Selection,
    /// Complete strict AIPerfEval JSON or YAML document with immutable input and slot references.
    #[arg(long, short = 'f')]
    file: PathBuf,
    /// Validate and print the create-only request without contacting Kubernetes.
    #[arg(long)]
    dry_run: bool,
}

#[derive(Args)]
struct Target {
    #[command(flatten)]
    selection: Selection,
    /// AIPerfEval name, not a benchmark job or sweep.
    name: String,
    /// Refuse a replacement CR instead of observing its new incarnation.
    #[arg(long)]
    uid: Option<String>,
}

#[derive(Args)]
struct Observe {
    #[command(flatten)]
    target: Target,
    /// Maximum observation time; expiry is not cancellation or termination evidence.
    #[arg(long, default_value_t = 300, value_parser = clap::value_parser!(u64).range(1..=86400))]
    timeout: u64,
}

#[derive(Args)]
struct Results {
    #[command(flatten)]
    target: Target,
    /// New output directory; existing content is never overwritten.
    #[arg(long, short = 'o')]
    output: PathBuf,
    /// Fetch through the selected Kubernetes API's Service proxy instead of the slot origin.
    #[arg(long, requires = "results_service_namespace")]
    results_service: Option<String>,
    /// Explicit namespace for the results Service proxy.
    #[arg(long, requires = "results_service")]
    results_service_namespace: Option<String>,
    /// Results Service port for proxy reads.
    #[arg(
        long,
        requires = "results_service",
        default_value_t = 8081,
        value_parser = clap::value_parser!(u16).range(1..)
    )]
    results_service_port: u16,
}

pub(super) fn completion_command() -> clap::Command {
    EvalCli::command().name("eval")
}

pub(super) fn command_surfaces() -> Vec<(&'static str, clap::Command)> {
    let root = EvalCli::command();
    let mut surfaces = vec![("aiperf kube eval", root.clone())];
    for (name, invocation) in [
        ("submit", "aiperf kube eval submit"),
        ("status", "aiperf kube eval status"),
        ("observe", "aiperf kube eval observe"),
        ("cancel", "aiperf kube eval cancel"),
        ("results", "aiperf kube eval results"),
        ("inputs", "aiperf kube eval inputs"),
    ] {
        if let Some(command) = root.find_subcommand(name) {
            surfaces.push((invocation, command.clone().name(invocation)));
        }
    }
    if let Some(command) = root
        .find_subcommand("inputs")
        .and_then(|inputs| inputs.find_subcommand("publish"))
    {
        surfaces.push((
            "aiperf kube eval inputs publish",
            command.clone().name("aiperf kube eval inputs publish"),
        ));
    }
    surfaces
}

pub(super) fn run(argv: &[String]) -> Result<i32> {
    let full: Vec<String> = std::iter::once("aiperf kube eval".to_owned())
        .chain(argv.iter().cloned())
        .collect();
    let args = match EvalCli::try_parse_from(&full) {
        Ok(args) => args,
        Err(error) => {
            return Ok(crate::common::clap_output::clap_namespace_outcome(
                &EvalCli::command(),
                &full,
                error,
            ));
        }
    };
    // Validate user-controlled coordinates before loading any credentials.
    match &args.command {
        Command::Inputs(_) => {}
        Command::Submit(args) => validate_selection(&args.selection)?,
        Command::Status(target) | Command::Cancel(target) => validate_target(target)?,
        Command::Observe(args) => validate_target(&args.target)?,
        Command::Results(args) => validate_target(&args.target)?,
    }
    let runtime = tokio::runtime::Runtime::new().context("create native eval client runtime")?;
    runtime.block_on(async {
        match args.command {
            Command::Inputs(args) => inputs::run(args).await,
            Command::Submit(args) => submit(args).await,
            Command::Status(target) => {
                let transport = Transport::new(&target.selection).await?;
                let observed = transport.observe(&target).await?;
                emit(&observation(&transport, &observed).await?)?;
                Ok(0)
            }
            Command::Observe(args) => observe(args).await,
            Command::Cancel(target) => cancel(target).await,
            Command::Results(args) => results::download(args).await,
        }
    })
}

fn validate_selection(selection: &Selection) -> Result<()> {
    if selection.context.is_empty()
        || selection.context.len() > 1024
        || selection.context.chars().any(char::is_control)
        || !crate::kube::deployment::contracts::is_workload_namespace(&selection.namespace)
    {
        return Err(aiperf_core::terminal::output::usage_error(
            "eval requires an explicit valid --kube-context and non-system --namespace",
        ));
    }
    Ok(())
}

fn validate_target(target: &Target) -> Result<()> {
    validate_selection(&target.selection)?;
    if !crate::kube::deployment::contracts::is_dns_label(&target.name)
        || target
            .uid
            .as_ref()
            .is_some_and(|uid| !crate::kube::deployment::contracts::is_uid(uid))
    {
        return Err(aiperf_core::terminal::output::usage_error(
            "invalid eval name or UID",
        ));
    }
    Ok(())
}

fn read_document(path: &Path) -> Result<Vec<u8>> {
    read_bounded(path, MAX_DOCUMENT)
}

fn read_bounded(path: &Path, maximum: u64) -> Result<Vec<u8>> {
    use aiperf_core::fsio::artifact_file::BoundedReadError;
    use aiperf_core::fsio::artifact_file::read_no_follow_bounded;
    read_no_follow_bounded(path, maximum).map_err(|error| match error {
        BoundedReadError::Open(error) if error.kind() == std::io::ErrorKind::InvalidData => {
            anyhow::anyhow!("eval document must be a regular file")
        }
        BoundedReadError::Open(error) => {
            anyhow::Error::new(error).context("open eval deployment document")
        }
        BoundedReadError::TooLarge { .. } => anyhow::anyhow!("eval document exceeds byte limit"),
        BoundedReadError::SizeChanged => {
            anyhow::anyhow!("eval document changed size while being read")
        }
        BoundedReadError::Metadata(error) => error.into(),
        BoundedReadError::Read(error) => {
            anyhow::Error::new(error).context("read bounded eval document")
        }
    })
}

fn decode_submission(bytes: &[u8], namespace: &str) -> Result<AIPerfEval> {
    // YAML and JSON share the same strict typed boundary. Parsing diagnostics must
    // not reflect authored config or credential-like unknown fields.
    let resource: AIPerfEval = serde_yaml::from_slice(bytes)
        .map_err(|_| anyhow::anyhow!("invalid strict AIPerfEval deployment document"))?;
    resource.validate()?;
    ensure!(
        resource.metadata.namespace.as_deref() == Some(namespace),
        "eval document namespace differs from --namespace"
    );
    ensure!(
        resource.status.is_none() && resource.metadata.extra.is_empty(),
        "submission cannot supply status or server-managed metadata"
    );
    ensure!(
        !resource.spec.cancel && resource.spec.resume_epoch == 0,
        "new eval submission cannot request cancellation or recovery"
    );
    Ok(resource)
}

async fn submit(args: Submit) -> Result<i32> {
    let resource = decode_submission(&read_document(&args.file)?, &args.selection.namespace)?;
    if args.dry_run {
        emit(&resource)?;
        return Ok(0);
    }
    let transport = Transport::new(&args.selection).await?;
    transport.slot(&resource).await?;
    let value = serde_json::to_value(&resource)?;
    // POST only: a name conflict never silently applies new semantics to a run.
    let created = transport.create(&value).await?;
    let observed = Observed::decode(
        created,
        &args.selection.namespace,
        &resource.metadata.name,
        None,
    )?;
    ensure!(
        observed.resource.spec == resource.spec,
        "eval create acknowledgement changed immutable input/spec or lifecycle request"
    );
    emit(
        &json!({"name": observed.resource.metadata.name, "namespace": args.selection.namespace,
        "uid": observed.uid, "resourceVersion": observed.version,
        "specSha256": resource.spec.semantic_digest()?, "submitted": true}),
    )?;
    Ok(0)
}

struct Observed {
    resource: AIPerfEval,
    uid: String,
    version: String,
    value: Value,
}

impl Observed {
    fn decode(
        value: Value,
        namespace: &str,
        name: &str,
        expected_uid: Option<&str>,
    ) -> Result<Self> {
        let resource = AIPerfEval::decode(&serde_json::to_vec(&value)?)?;
        ensure!(
            resource.metadata.name == name
                && resource.metadata.namespace.as_deref() == Some(namespace),
            "eval API response identity differs"
        );
        let uid = text(&value, "/metadata/uid")?.to_owned();
        let version = text(&value, "/metadata/resourceVersion")?.to_owned();
        ensure!(
            crate::kube::deployment::contracts::is_uid(&uid)
                && expected_uid.is_none_or(|expected| expected == uid),
            "eval CR UID differs; refusing replacement incarnation"
        );
        Ok(Self {
            resource,
            uid,
            version,
            value,
        })
    }
}

fn text<'a>(value: &'a Value, pointer: &str) -> Result<&'a str> {
    value
        .pointer(pointer)
        .and_then(Value::as_str)
        .filter(|value| {
            !value.is_empty() && value.len() <= 1024 && !value.chars().any(char::is_control)
        })
        .ok_or_else(|| anyhow::anyhow!("eval API observation lacks a required bounded identity"))
}

async fn cancel(target: Target) -> Result<i32> {
    let transport = Transport::new(&target.selection).await?;
    let observed = transport.observe(&target).await?;
    ensure!(
        observed
            .value
            .pointer("/metadata/deletionTimestamp")
            .is_none_or(Value::is_null),
        "deleting eval cannot accept lifecycle requests"
    );
    let mut spec = observed.resource.spec.clone();
    if spec.cancel {
        emit(
            &json!({"name": target.name, "uid": observed.uid, "cancelRequested": true,
            "notice": "cancellation remains requested; no result sealing or resource release was inferred"}),
        )?;
        return Ok(0);
    }
    spec.cancel = true;
    spec.validate_update(&observed.resource.spec)?;
    let patched = transport.patch(&target.name, &json!({
        "metadata": {"uid": observed.uid, "resourceVersion": observed.version}, "spec": spec,
    })).await?;
    let acknowledged = Observed::decode(
        patched,
        &target.selection.namespace,
        &target.name,
        Some(&observed.uid),
    )?;
    ensure!(
        acknowledged.resource.spec == spec,
        "eval lifecycle update was not acknowledged exactly; reobserve before retrying"
    );
    emit(
        &json!({"name": target.name, "uid": acknowledged.uid, "resourceVersion": acknowledged.version,
        "cancelRequested": spec.cancel, "resumeEpoch": spec.resume_epoch, "requestAcknowledged": true,
        "notice": "request acknowledgement is not execution, fencing, result sealing or resource release"}),
    )?;
    Ok(0)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReceiptReference {
    namespace: String,
    name: String,
    uid: String,
}

fn validate_binding(binding: &ReceiptBinding, observed: &Observed) -> Result<()> {
    binding.validate()?;
    ensure!(
        binding.eval_uid == observed.uid
            && binding.spec_sha256 == observed.resource.spec.semantic_digest()?
            && binding.slot_sha256 == observed.resource.spec.runtime.slot.sha256,
        "eval receipt CR/spec/slot binding differs"
    );
    Ok(())
}

async fn result_receipt(
    transport: &Transport,
    observed: &Observed,
) -> Result<Option<ResultReceipt>> {
    let Some(reference) = observed.value.pointer("/status/resultReceipt") else {
        return Ok(None);
    };
    let receipt: ResultReceipt = transport.receipt(reference, observed).await?;
    receipt.validate()?;
    validate_binding(&receipt.binding, observed)?;
    ensure!(
        observed
            .value
            .pointer("/status/resultsSealed")
            .and_then(Value::as_bool)
            == Some(true),
        "result receipt is not acknowledged sealed by the operator"
    );
    Ok(Some(receipt))
}

async fn observation(transport: &Transport, observed: &Observed) -> Result<Value> {
    let result = result_receipt(transport, observed).await?;
    let release = match observed.value.pointer("/status/releaseReceipt") {
        Some(reference) => {
            let receipt: ReleaseReceipt = transport.receipt(reference, observed).await?;
            receipt.validate()?;
            validate_binding(&receipt.binding, observed)?;
            ensure!(
                observed
                    .value
                    .pointer("/status/resourcesReleased")
                    .and_then(Value::as_bool)
                    == Some(true),
                "release receipt lacks operator acknowledgement"
            );
            Some(receipt)
        }
        None => None,
    };
    let claimed_seal = observed
        .value
        .pointer("/status/resultsSealed")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let claimed_release = observed
        .value
        .pointer("/status/resourcesReleased")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let no_execution = observed
        .value
        .pointer("/status/noExecutionReceipt")
        .map(|value| {
            let receipt: NoExecutionReceipt = serde_json::from_value(value.clone())
                .map_err(|_| anyhow::anyhow!("invalid strict eval no-execution receipt"))?;
            receipt.validate()?;
            let identity_matches = match (&receipt.spec_sha256, &receipt.submitted_spec_sha256) {
                (Some(digest), None) => *digest == observed.resource.spec.semantic_digest()?,
                (None, Some(digest)) => *digest == contract_digest(&observed.value["spec"])?,
                _ => false,
            };
            ensure!(
                receipt.eval_uid == observed.uid
                    && identity_matches
                    && receipt.input_manifest_sha256
                        == observed.resource.spec.input.input_manifest_sha256
                    && claimed_release
                    && result.is_none()
                    && release.is_none(),
                "eval no-execution receipt identity or release acknowledgement differs"
            );
            Ok::<_, anyhow::Error>(receipt)
        })
        .transpose()?;
    Ok(
        json!({"name": observed.resource.metadata.name, "namespace": observed.resource.metadata.namespace,
        "uid": observed.uid, "resourceVersion": observed.version,
        "specSha256": observed.resource.spec.semantic_digest()?,
        "phase": observed.value.pointer("/status/phase").and_then(Value::as_str).unwrap_or("Pending"),
        "cancelRequested": observed.resource.spec.cancel, "resumeEpoch": observed.resource.spec.resume_epoch,
        "interventionRequired": intervention_required(observed),
        "resultsSealed": result.is_some(), "resourcesReleased": release.is_some() || no_execution.is_some(),
        "operatorResultsSealed": claimed_seal, "operatorResourcesReleased": claimed_release,
        "coverage": result.as_ref().map(|receipt| &receipt.coverage),
        "cleanupUnresolvedAtSeal": result.as_ref().map(|receipt| receipt.cleanup_unresolved),
        "report": result.as_ref().map(|receipt| &receipt.report),
        "publicResults": observed.value.pointer("/status/publicResults"),
        "resultReceipt": result, "releaseReceipt": release, "noExecutionReceipt": no_execution}),
    )
}

fn intervention_required(observed: &Observed) -> bool {
    let status = &observed.value["status"];
    if matches!(
        status["phase"].as_str(),
        Some("AdmissionBlocked" | "ResumeRequired")
    ) {
        return true;
    }
    let Some(generation) = observed
        .value
        .pointer("/metadata/generation")
        .and_then(Value::as_u64)
    else {
        return false;
    };
    status["conditions"].as_array().is_some_and(|conditions| {
        conditions.iter().any(|condition| {
            matches!(
                condition["type"].as_str(),
                Some("AdmissionBlocked" | "CleanupUncertain")
            ) && condition["status"].as_str() == Some("True")
                && condition["observedGeneration"].as_u64() == Some(generation)
        })
    })
}

async fn observe(args: Observe) -> Result<i32> {
    let transport = Transport::new(&args.target.selection).await?;
    let mut previous = transport.observe(&args.target).await?;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(args.timeout);
    loop {
        let value = observation(&transport, &previous).await?;
        aiperf_core::terminal::output::emit_stream(&format!(
            "{}\n",
            serde_json::to_string(&value)?
        ))?;
        if value["resultsSealed"] == true
            || value["resourcesReleased"] == true
            || value["interventionRequired"] == true
        {
            return Ok(0);
        }
        ensure!(
            tokio::time::Instant::now() < deadline,
            "eval observation deadline expired; no cancellation, termination or release was inferred"
        );
        tokio::time::sleep_until(
            (tokio::time::Instant::now() + Duration::from_secs(1)).min(deadline),
        )
        .await;
        let next = transport
            .observe_bound(&args.target.name, &previous.uid)
            .await?;
        ensure!(
            next.resource.spec.semantic_digest()? == previous.resource.spec.semantic_digest()?
                && (!previous.resource.spec.cancel || next.resource.spec.cancel)
                && next.resource.spec.resume_epoch >= previous.resource.spec.resume_epoch,
            "eval immutable identity or monotonic lifecycle changed while observing"
        );
        previous = next;
    }
}

fn emit(value: &impl Serialize) -> Result<()> {
    aiperf_core::terminal::output::emit(&format!("{}\n", serde_json::to_string_pretty(value)?))?;
    Ok(())
}
