// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Consuming associated terminal execution over the original shared trial custody.

use super::*;
use crate::execution::contracts::terminal_result::{
    TerminalCommandDisposition, TerminalCompletionRecord, TerminalPatchRecord,
    TerminalSandboxRecord, TerminalTrialRecord,
};
use crate::execution::task::harbor::BoundHarborTask;
#[cfg(unix)]
use crate::execution::task_custody::recording::{
    TaskResourceCustodyRecorder, TaskResourceCustodyRecovery,
};
#[cfg(unix)]
use crate::model::wire::task::runtime::TaskRole;
use crate::model::wire::trial::record::VerifyRecord;
use crate::model::wire::trial::stage::TrialStage;
use crate::runs::run_plan::{capture_trial_clock, write_terminal_trial_json_at};
use crate::runs::trial::{
    AgentPhaseOutcome, EvalRunSummary, ExternalCapture, ExternalDriverRequest,
    HarborArtifactLayout, HarborWorker, LocalProvider, TrialPlan, TrialRecord,
    write_harbor_trial_artifacts_at,
};
use aiperf_core::clock::Clock;
use aiperf_core::clock::cancellation::RunCancellation;
use sha2::{Digest as _, Sha256};
#[cfg(any(test, feature = "test-util"))]
use std::cell::Cell;
use std::{cell::RefCell, rc::Rc};

#[cfg(all(unix, any(test, feature = "test-util")))]
type PublicationAction = Box<dyn FnOnce(&std::fs::File) -> Result<()>>;

#[cfg(all(unix, any(test, feature = "test-util")))]
std::thread_local! {
    static BEFORE_CLOSED_AGENT_PUBLICATION: RefCell<Option<PublicationAction>> = const { RefCell::new(None) };
}

/// Installs a caller-owned one-shot action at the held-directory publication boundary.
/// Returns whether no action was already installed on this thread.
#[doc(hidden)]
#[cfg(all(unix, any(test, feature = "test-util")))]
pub fn before_closed_agent_publication_once(
    action: impl FnOnce(&std::fs::File) -> Result<()> + 'static,
) -> bool {
    BEFORE_CLOSED_AGENT_PUBLICATION.with(|armed| armed.replace(Some(Box::new(action))).is_none())
}

#[cfg(any(test, feature = "test-util"))]
std::thread_local! {
    static CANCEL_VERIFY_BEFORE_DRAIN: Cell<bool> = const { Cell::new(false) };
    static REPLACE_TRIAL_AFTER_INVENTORY: Cell<bool> = const { Cell::new(false) };
    static REPLACE_TRIAL_BEFORE_INVENTORY: Cell<bool> = const { Cell::new(false) };
}

/// One-shot cancellation after the verifier returns but before worker cleanup completes.
#[cfg(any(test, feature = "test-util"))]
pub fn cancel_verification_before_drain_once() {
    CANCEL_VERIFY_BEFORE_DRAIN.with(|armed| assert!(!armed.replace(true)));
}

/// One-shot trial pathname replacement after inventory, retaining the original held inode.
#[cfg(any(test, feature = "test-util"))]
pub fn replace_trial_after_inventory_once() {
    REPLACE_TRIAL_AFTER_INVENTORY.with(|armed| assert!(!armed.replace(true)));
}

/// One-shot replacement between original closure validation and pass inventory.
#[cfg(any(test, feature = "test-util"))]
pub fn replace_trial_before_inventory_once() {
    REPLACE_TRIAL_BEFORE_INVENTORY.with(|armed| assert!(!armed.replace(true)));
}

fn publish_closed_agent_at(
    directory: &std::fs::File,
    association: &TerminalAssociationV1,
    association_sha256: [u8; 32],
    closed: crate::runs::trial::ClosedAgentForFreshVerify<'_>,
    capture: &crate::model::wire::artifact_capture::ArtifactCaptureSeal,
    stage_sha256: [u8; 32],
) -> Result<()> {
    #[cfg(not(unix))]
    {
        let _ = (
            directory,
            association,
            association_sha256,
            closed,
            capture,
            stage_sha256,
        );
        bail!("descriptor-relative closed Agent-stage publication is unavailable");
    }
    #[cfg(unix)]
    {
        let record = closed.record();
        let policy = association.policy.fields();
        if closed.execution() != Some(&association.execution)
            || closed.authority() != policy.verification_authority
            || crate::model::wire::policy::DisclosedNetwork::from(closed.network())
                != policy.verifier_network
            || record.verification_authority != Some(closed.authority())
            || record.image_id.as_deref() != Some(closed.identity().image.as_str())
            || record
                .external_terminal
                .as_ref()
                .is_none_or(|terminal| terminal.identity() != closed.identity())
            || u64::try_from(record.artifacts.len()).ok() != Some(capture.artifact_count())
        {
            bail!("original closed Agent stage differs from its selected execution inputs");
        }
        let checkpoint = crate::model::wire::agent_stage::ClosedAgentStageRecord::new(
            association_sha256,
            stage_sha256,
            closed.identity().clone(),
            closed.authority(),
            closed.network().into(),
        )?;
        #[cfg(any(test, feature = "test-util"))]
        if let Some(action) =
            BEFORE_CLOSED_AGENT_PUBLICATION.with(|armed| armed.borrow_mut().take())
        {
            action(directory)?;
        }
        aiperf_core::fsio::artifact_file::write_create_new_at(
            directory,
            "agent-closed.json",
            &serde_json::to_vec_pretty(&checkpoint)?,
        )?;
        directory
            .sync_all()
            .context("syncing original closed Agent-stage directory")?;
        Ok(())
    }
}

/// Runs one new independent verifier pass over authenticated original captures.
/// No Driver, Agent capability, endpoint or `FrozenTrial` is reconstructed.
#[cfg(unix)]
#[allow(clippy::too_many_arguments)]
pub async fn regrade_retained(
    config: &EvalRunConfig,
    imported: &ImportedTask,
    source: &TaskSourceIdentity,
    owner: &DirectRunOwner,
    provider: &LocalProvider,
    clock: Rc<dyn Clock>,
    cancellation: &RunCancellation,
) -> Result<crate::model::wire::verification_pass::VerificationPassCompletion> {
    use crate::model::wire::verification_pass::VerificationPassCompletion;
    use crate::runs::trial::{VerifyOnlyInputs, run_verify_only};
    let retained = super::closure::read_retained_terminal_agent_closure(
        config,
        imported,
        source,
        owner,
        u64::MAX,
    )?
    .context("original closed Agent-stage evidence is unrecorded")?;
    let actual = provider.ordinary_runtime_facts()?;
    let original = retained.association.runtime.mechanism();
    if actual.backend != original.backend
        || actual.helper_protocol_version != original.helper_protocol_version
        || actual.startup != original.startup
    {
        bail!("verification provider differs from the original selected runtime");
    }
    let sandbox = config
        .sandbox
        .as_ref()
        .context("missing terminal sandbox")?;
    let image_id = retained
        .stage
        .image_id
        .as_deref()
        .context("original Agent image pin is unrecorded")?;
    let mut task = BoundHarborTask::bind_terminal_preparation(
        imported,
        source.clone(),
        sandbox.workdir.as_deref(),
    )?;
    task.bind_timeout_multipliers(config.run.as_ref().and_then(|run| run.timeout_multipliers))?;
    if let Some(entry) = retained.prepared_image_entry.clone() {
        select_prepared_image_entry(
            source.clone(),
            crate::execution::task::selection::separate_verifier_metadata(&imported.package)?,
            entry,
            None,
        )?
        .install(&mut task)?;
    } else {
        task.set_image_override(sandbox.image.clone());
    }
    task.configure_compose(sandbox, Vec::new())?;
    let networks = crate::execution::task::policy::attempt_networks(&task, sandbox)
        .map_err(anyhow::Error::msg)?;
    if retained.checkpoint.verifier_network != networks.verifier.into() {
        bail!("verification network differs from original closed Agent stage");
    }
    if cancellation.is_cancelled() {
        bail!("verification pass interrupted before admission");
    }
    let cleanup_timeout = crate::model::wire::budget::nonnegative_duration(
        retained.association.policy.fields().verifier_seconds,
    )
    .map_err(|_| anyhow::anyhow!("original verifier cleanup allowance is invalid"))?;
    let (directory, pass, label) =
        reserve_verification_pass(owner, &retained, provider, &clock, cleanup_timeout).await?;
    let execution = pass.execution();
    let resource_custody =
        TaskResourceCustodyRecorder::create_new(&directory, execution.clone(), TaskRole::Verifier)
            .context("creating fresh verifier task custody")?;
    let worker = HarborWorker::open_on(provider, &clock, Some(cancellation.clone()))?;
    let shutdown = aiperf_workloads::agent::api::cancel::CancelLatch::new();
    let result = {
        let verification = async {
            let environment = crate::execution::task::environment::prepare_verifier_environment(
                imported,
                0,
                config,
                |name| std::env::var(name).ok(),
            )?;
            task.install_task_environment(environment)?;
            if let Some(source) = provider.task_source() {
                source
                    .initialize_run(owner.directory()?, owner.root_label(), &clock)
                    .await
                    .map_err(|_| anyhow::anyhow!("verification provider initialization failed"))?;
            }
            let mut services = worker.services(&clock);
            let factory = services
                .factory
                .clone()
                .with_resource_custody(resource_custody.clone());
            services.factory = &factory;
            services.execution = Some(&execution);
            services.budgets = Some(retained.association.runtime.budgets());
            crate::execution::task::image::workdir::resolve(
                &mut task,
                services.image_runtime.as_deref(),
            )?;
            Ok::<_, anyhow::Error>(
                run_verify_only(
                    &task,
                    &services,
                    image_id,
                    networks.verifier,
                    Some(&shutdown),
                    VerifyOnlyInputs {
                        // The factory already records into this pass's held
                        // directory. A second root would replace that recorder
                        // with a nested journal invisible to pass reconciliation.
                        custody_root: None,
                        patch: None,
                        fresh_replay: None,
                        artifacts: retained.artifacts,
                        expected_verifier_image_id: retained
                            .stage
                            .selected_verifier_image_id
                            .clone(),
                    },
                )
                .await,
            )
        };
        tokio::pin!(verification);
        tokio::select! {
            biased;
            () = cancellation.cancelled() => {
                shutdown.fire(aiperf_core::model::agent::cancel::CancelSource::Operator);
                // Retain the same fresh-verification future through original
                // cancellation checks and cleanup; dropping it is not settlement.
                Some(verification.await)
            },
            result = &mut verification => Some(result),
        }
    };
    #[cfg(any(test, feature = "test-util"))]
    if CANCEL_VERIFY_BEFORE_DRAIN.with(|armed| armed.replace(false)) {
        cancellation.cancel();
    }
    worker.close().await;
    let interrupted = result.is_none() || cancellation.is_cancelled();
    let mut record = match result {
        Some(Ok(record)) => record,
        Some(Err(_)) => {
            TrialRecord::failed(TrialStage::Verify, "verification pass preparation failed")
        }
        None => TrialRecord::failed(TrialStage::Verify, "verification pass interrupted"),
    };
    record.teardown_errors.extend(worker.cleanup_errors());
    let has_closed_task_custody = resource_custody
        .snapshot()
        .is_ok_and(|snapshot| snapshot.history.unresolved_resources().next().is_none());
    if !has_closed_task_custody {
        record
            .teardown_errors
            .push("durable verifier task custody is unestablished".into());
    }
    if interrupted {
        record.verification = VerifyRecord::NotRun {};
        record
            .teardown_errors
            .push("operator interruption; verification pass did not complete".into());
    }
    write_harbor_trial_artifacts_at(
        &directory,
        &label,
        &record,
        HarborArtifactLayout::VerificationGeneration,
    )?;
    let completion = VerificationPassCompletion {
        pass,
        verification: record.verification,
        interrupted,
        teardown_errors: record.teardown_errors,
        leaked_environments: worker.leaked_environments(),
        has_unrecorded_capture_provenance: retained.has_unrecorded_capture_provenance,
    };
    aiperf_core::fsio::artifact_file::write_create_new_at(
        &directory,
        "verification.json",
        &serde_json::to_vec_pretty(&completion)?,
    )?;
    directory
        .sync_all()
        .context("syncing verification pass completion")?;
    Ok(completion)
}

#[cfg(unix)]
async fn reserve_verification_pass(
    owner: &DirectRunOwner,
    retained: &super::closure::TerminalClosedStageReadback,
    provider: &LocalProvider,
    clock: &Rc<dyn Clock>,
    cleanup_timeout: std::time::Duration,
) -> Result<(
    std::fs::File,
    crate::model::wire::verification_pass::VerificationPassRecord,
    std::path::PathBuf,
)> {
    use crate::model::wire::verification_pass::{
        VerificationPassCompletion, VerificationPassIncompleteReason,
        VerificationPassIncompleteState, VerificationPassReconciliation, VerificationPassRecord,
    };
    use aiperf_core::fsio::artifact_file::create_private_directory_at;
    use aiperf_core::fsio::artifact_file::open_directory_at;
    use aiperf_core::fsio::artifact_file::write_create_new_at;
    const CONTROL_MAX_BYTES: u64 = 1024 * 1024;

    #[cfg(any(test, feature = "test-util"))]
    let replace_trial = |has_foreign_generation: bool| -> Result<()> {
        let label = owner
            .root_label()
            .join(retained.association.trial_key.directory().as_str());
        std::fs::rename(&label, label.with_file_name("held-original-trial"))?;
        std::fs::create_dir(&label)?;
        if has_foreign_generation {
            std::fs::create_dir(label.join("verify-2"))?;
        }
        Ok(())
    };
    #[cfg(any(test, feature = "test-util"))]
    if REPLACE_TRIAL_BEFORE_INVENTORY.with(|armed| armed.replace(false)) {
        replace_trial(false)?;
    }
    let trial = retained.directory.try_clone()?;
    let names = aiperf_core::fsio::artifact_file::directory::names(&trial)?;
    #[cfg(any(test, feature = "test-util"))]
    if REPLACE_TRIAL_AFTER_INVENTORY.with(|armed| armed.replace(false)) {
        replace_trial(true)?;
    }
    let mut generations = std::collections::BTreeSet::new();
    for name in names {
        use std::os::unix::ffi::OsStrExt;
        if !name.as_bytes().starts_with(b"verify-") {
            continue;
        }
        let name = name
            .to_str()
            .context("invalid verification generation name")?;
        let generation: std::num::NonZeroU32 = name
            .strip_prefix("verify-")
            .context("invalid verification generation name")?
            .parse()
            .map_err(|_| anyhow::anyhow!("invalid verification generation name"))?;
        if name != format!("verify-{generation}") {
            bail!("noncanonical verification generation name");
        }
        generations.insert(generation);
    }
    let mut expected = std::num::NonZeroU32::MIN;
    for generation in generations {
        if generation != expected {
            bail!("verification generation history has a gap; reconcile retained custody");
        }
        expected = expected
            .checked_add(1)
            .context("verification generation exhausted")?;
    }
    let mut generation = std::num::NonZeroU32::MIN;
    loop {
        let pass = VerificationPassRecord::regrade(
            retained.association.trial_key.clone(),
            generation,
            retained.checkpoint.clone(),
            retained.stage.artifact_capture.clone(),
            retained.stage.selected_verifier_image_id.clone(),
        );
        let name = format!("verify-{generation}");
        match create_private_directory_at(&trial, &name) {
            Ok(directory) => {
                // A crash after directory admission remains a known, unreconciled pass.
                trial
                    .sync_all()
                    .context("syncing reserved verification generation")?;
                write_create_new_at(
                    &directory,
                    "started.json",
                    &serde_json::to_vec_pretty(&pass)?,
                )?;
                directory
                    .sync_all()
                    .context("syncing verification pass admission")?;
                let label = owner
                    .root_label()
                    .join(pass.trial.directory().as_str())
                    .join(&name);
                return Ok((directory, pass, label));
            }
            Err(error)
                if error
                    .downcast_ref::<std::io::Error>()
                    .is_some_and(|source| source.kind() == std::io::ErrorKind::AlreadyExists) =>
            {
                reconcile_prior_verification_pass(
                    &directory_for_existing_pass(&trial, &name)?,
                    &pass,
                    provider,
                    clock,
                    cleanup_timeout,
                )
                .await?;
            }
            Err(error) => return Err(error),
        }
        generation = generation
            .checked_add(1)
            .context("verification generation exhausted")?;
    }

    fn directory_for_existing_pass(trial: &std::fs::File, name: &str) -> Result<std::fs::File> {
        open_directory_at(trial, name)
    }

    async fn reconcile_prior_verification_pass(
        directory: &std::fs::File,
        pass: &VerificationPassRecord,
        provider: &LocalProvider,
        clock: &Rc<dyn Clock>,
        cleanup_timeout: std::time::Duration,
    ) -> Result<()> {
        use sha2::{Digest as _, Sha256};
        let started = super::control::read_optional_control_bytes_at(
            directory,
            "started.json",
            CONTROL_MAX_BYTES,
        )?
        .context(
            "previous verification pass admission is incomplete; reconcile original custody",
        )?;
        let started_record: VerificationPassRecord = serde_json::from_slice(&started)
            .map_err(|_| anyhow::anyhow!("invalid previous verification pass admission"))?;
        if started_record != *pass {
            bail!("previous verification pass has foreign original lineage");
        }
        let completion = super::control::read_optional_control_bytes_at(
            directory,
            "verification.json",
            CONTROL_MAX_BYTES,
        )?;
        let incomplete = match completion.as_deref() {
            None => VerificationPassIncompleteState {
                started_sha256: format!("{:x}", Sha256::digest(&started)),
                reason: VerificationPassIncompleteReason::FinalRecordAbsent,
                verification_sha256: None,
            },
            Some(bytes) => {
                let completion: VerificationPassCompletion = serde_json::from_slice(bytes)
                    .map_err(|_| {
                        anyhow::anyhow!("invalid previous verification pass completion")
                    })?;
                if completion.pass != *pass {
                    bail!("previous verification pass has foreign original lineage");
                }
                if completion.has_closed_resources() {
                    return Ok(());
                }
                VerificationPassIncompleteState {
                    started_sha256: format!("{:x}", Sha256::digest(&started)),
                    reason: VerificationPassIncompleteReason::CompletedWithUnclosedResources,
                    verification_sha256: Some(format!("{:x}", Sha256::digest(bytes))),
                }
            }
        };
        let reconciliation = super::control::read_optional_control_bytes_at(
            directory,
            "reconciliation.json",
            CONTROL_MAX_BYTES,
        )?;
        if let Some(bytes) = reconciliation {
            let reconciliation: VerificationPassReconciliation = serde_json::from_slice(&bytes)
                .map_err(|_| anyhow::anyhow!("invalid verification pass reconciliation"))?;
            validate_reconciliation(directory, pass, provider, &incomplete, &reconciliation)?;
            return Ok(());
        }
        let deadline = crate::execution::Deadline::from_timeout(clock.clone(), cleanup_timeout);
        let (provider_backend, qualified_cleanup) = provider
            .reconcile_verifier_custody(directory, &pass.execution(), clock, &deadline)
            .await
            .map_err(|error| {
                anyhow::anyhow!("verification pass custody reconciliation failed: {error}")
            })?;
        let reconciliation = VerificationPassReconciliation::new(
            pass.clone(),
            incomplete.clone(),
            provider_backend,
            qualified_cleanup,
        )
        .map_err(|_| anyhow::anyhow!("invalid verification pass reconciliation"))?;
        aiperf_core::fsio::artifact_file::write_create_new_at(
            directory,
            "reconciliation.json",
            &serde_json::to_vec_pretty(&reconciliation)?,
        )?;
        directory
            .sync_all()
            .context("syncing verification pass reconciliation")?;
        let bytes = super::control::read_optional_control_bytes_at(
            directory,
            "reconciliation.json",
            CONTROL_MAX_BYTES,
        )?
        .context("verification pass reconciliation publication is incomplete")?;
        let reread: VerificationPassReconciliation = serde_json::from_slice(&bytes)
            .map_err(|_| anyhow::anyhow!("invalid verification pass reconciliation"))?;
        reread
            .validate()
            .map_err(|_| anyhow::anyhow!("invalid verification pass reconciliation"))?;
        if reread != reconciliation {
            bail!("verification pass reconciliation differs from published cleanup evidence");
        }
        validate_reconciliation(directory, pass, provider, &incomplete, &reread)
    }

    fn validate_reconciliation(
        directory: &std::fs::File,
        pass: &VerificationPassRecord,
        provider: &LocalProvider,
        incomplete: &VerificationPassIncompleteState,
        reconciliation: &VerificationPassReconciliation,
    ) -> Result<()> {
        reconciliation
            .validate()
            .map_err(|_| anyhow::anyhow!("invalid verification pass reconciliation"))?;
        if reconciliation.pass != *pass || &reconciliation.incomplete != incomplete {
            bail!("verification pass reconciliation differs from original incomplete state");
        }
        let actual = provider.ordinary_runtime_facts()?;
        if reconciliation.provider_backend != actual.backend {
            bail!(
                "verification pass reconciliation provider differs from original qualified cleanup"
            );
        }
        let mut recovery = TaskResourceCustodyRecovery::open_existing(
            directory,
            &pass.execution(),
            TaskRole::Verifier,
        )?;
        let readback = recovery.snapshot()?;
        if readback.history.unresolved_resources().next().is_some()
            || readback.prefix != reconciliation.qualified_cleanup
        {
            bail!("verification pass reconciliation has unresolved resource custody");
        }
        Ok(())
    }
}

// The same live callback state crosses original Agent quiescence. Receipt
// digests remain observations; only the retained runtime/lower lifecycle own
// command settlement and resource authority.
#[derive(Default)]
struct AssociatedTerminalAgentState {
    runtime: Option<Rc<crate::execution::task_runtime::TaskRuntime>>,
    receipt: Option<aiperf_core::digest::artifact_digest::ArtifactDigest>,
    wall_time_ns: Option<u64>,
}
impl AssociatedTerminalAgentState {
    fn accepts_unbound_capture(&self, record: &TrialRecord) -> bool {
        self.runtime.is_none()
            && self.receipt.is_none()
            && self.wall_time_ns.is_none()
            && record.agent.is_none()
            && record.external_terminal.is_none()
    }

    fn capture_quiesced(
        &self,
        capture: crate::runs::trial::QuiescedAgentCapture<'_>,
    ) -> Result<(), crate::model::wire::trial::record::StageFailure> {
        let valid = match (&self.runtime, &self.receipt) {
            (Some(runtime), Some(receipt)) => {
                &runtime.identity() == capture.identity()
                    && !runtime.has_live_command()
                    && capture
                        .record()
                        .external_terminal
                        .as_ref()
                        .is_some_and(|terminal| {
                            terminal.identity() == &runtime.identity()
                                && terminal.receipt_digest() == receipt
                        })
            }
            (Some(runtime), None) => {
                &runtime.identity() == capture.identity()
                    && !runtime.has_live_command()
                    && capture.record().agent.is_none()
                    && capture.record().external_terminal.is_none()
            }
            (None, None) => self.accepts_unbound_capture(capture.record()),
            _ => false,
        };
        if valid {
            Ok(())
        } else {
            Err(crate::model::wire::trial::record::StageFailure {
                stage: TrialStage::Freeze,
                reason: "original terminal callback/capture binding differs".into(),
                admission: None,
            })
        }
    }
}

impl AssociatedTerminalRun<'_> {
    /// Consumes the original preparation once, using one selected provider and worker.
    /// Readback alone cannot construct this handoff or recreate its sealed Driver.
    ///
    /// `live` is the single-trial live `--web` arm's observer
    /// ([`crate::runs::external_agent::run::TerminalRunObserver`]): the driver reports its actual
    /// stage boundaries through it — provisioning at execution admission, the
    /// agent session (with the trial's configured wall budget, matching the
    /// suite's budget observation) when the Driver session opens, the freeze
    /// when the settled terminal exchange proceeds to the patch capture, and
    /// verification (inside `run_uncaptured`) when the fresh verifier pass
    /// begins. Observation is presentation-only; `None` (the route's default
    /// without `--web`) observes nothing.
    pub async fn execute(
        self,
        provider: &LocalProvider,
        clock: Rc<dyn Clock>,
        cancellation: &RunCancellation,
        live: Option<&dyn crate::runs::external_agent::run::TerminalRunObserver>,
    ) -> Result<TerminalExecutionResult> {
        if cancellation.is_cancelled() {
            bail!("terminal execution interrupted before provider initialization");
        }
        if provider.ordinary_runtime_facts()? != *self.prepared.runtime.mechanism() {
            bail!("terminal provider differs from original selected runtime");
        }
        if self
            .prepared
            .validate_terminal_association(self.association.nonce, self.owner)?
            != self.association
        {
            bail!("terminal association differs from original protected handoff");
        }
        let original_association = self.owner.read_terminal_association_bytes()?;
        if original_association
            != serde_json::to_vec(
                &self
                    .prepared
                    .association_envelope(self.association.nonce, self.owner)?,
            )?
        {
            bail!("original terminal association bytes changed before execution");
        }
        let association_sha256: [u8; 32] = Sha256::digest(&original_association).into();
        crate::runs::run_plan::terminal_inputs::read_terminal_input_archive(
            self.owner.directory()?,
            &self.owner.plan_bytes()?,
        )?;
        let Self {
            prepared,
            owner,
            association,
        } = self;
        let PreparedTerminalRun {
            config,
            policy,
            runtime,
            trial,
            prepared,
            private_environment,
            source,
            prepared_images,
        } = prepared;
        let sandbox = config
            .sandbox
            .as_ref()
            .context("missing terminal sandbox")?;
        let trial_custody = owner.create_trial_directory(&association.trial_key)?;
        let trial_label = owner
            .root_label()
            .join(association.trial_key.directory().as_str());
        if let Some(source) = provider.task_source() {
            source
                .initialize_run(owner.directory()?, owner.root_label(), &clock)
                .await
                .map_err(|error| anyhow::anyhow!("task provider run initialization: {error}"))?;
        }
        let trial_clock = capture_trial_clock(&clock);
        let worker = HarborWorker::open_on(provider, &clock, Some(cancellation.clone()))?;
        let sealed_agent = RefCell::new(None);
        let mut agent_state = AssociatedTerminalAgentState::default();
        let shutdown = aiperf_workloads::agent::api::cancel::CancelLatch::new();
        let task_id = association.trial_key.repetition.task_id.clone();
        let mut networks = None;
        let result = {
            let execution = async {
                // The trial is admitted; provisioning begins next. This is
                // the driver's own stage boundary (the suite worker emits its
                // Provision at the same point), not a journaled fact — the
                // route's committed record is the published closure.
                if let Some(live) = live {
                    live.stage(TrialStage::Provision);
                }
                let mut services = worker.services(&clock);
                services.execution = Some(&association.execution);
                services.budgets = Some(runtime.budgets());
                let mut task = BoundHarborTask::bind_terminal_package(
                    &trial,
                    &prepared,
                    services.factory,
                    source,
                    sandbox.workdir.as_deref(),
                )?;
                task.install_task_environment(private_environment)?;
                task.bind_timeout_multipliers(
                    config.run.as_ref().and_then(|run| run.timeout_multipliers),
                )?;
                if prepared_images.is_none() {
                    task.set_image_override(sandbox.image.clone());
                }
                task.configure_compose(sandbox, Vec::new())?;
                if let Some(images) = prepared_images {
                    images.install(&mut task)?;
                }
                task.validate_terminal_binding(&trial, &prepared, services.factory)?;
                let effective = crate::execution::task::policy::attempt_networks(&task, sandbox)
                    .map_err(anyhow::Error::msg)?;
                let agent_budget = crate::execution::task::timing::agent_allowance(
                    &config,
                    task.manifest.agent_timeout,
                )?;
                if policy.fields().agent_network != effective.agent.into()
                    || policy.fields().verifier_network != effective.verifier.into()
                    || agent_budget.map(|budget| budget.as_secs_f64())
                        != Some(policy.fields().outer_agent_seconds)
                {
                    bail!("terminal effective policy differs from original preparation");
                }
                networks = Some(effective);
                crate::execution::task::image::workdir::resolve(
                    &mut task,
                    services.image_runtime.as_deref(),
                )?;
                let plan = TrialPlan {
                    verify: sandbox.verify,
                    agent_budget,
                    networks: effective,
                };
                let request = ExternalDriverRequest::new(prepared, trial)?;
                crate::runs::external_agent::run::run_uncaptured(
                    &task, plan, &services, &trial_custody, &sealed_agent, Some(&shutdown), Some(request),
                    &mut agent_state,
                    async |_, _, _, _, terminal, runtime, state: &mut AssociatedTerminalAgentState| {
                            if let Some(live) = live {
                                // The Driver session is open: the runtime
                                // exists and the terminal exchange begins on
                                // it. The reported budget is the trial's
                                // configured agent wall budget (the suite's
                                // budget observation reports the same); this
                                // route has no model-call ceiling (absent,
                                // never zero).
                                live.stage(TrialStage::Agent);
                                live.agent_session_opened(plan.agent_budget);
                            }
                            if state.runtime.replace(runtime).is_some() {
                                return AgentPhaseOutcome::RuntimeFailure(crate::model::wire::task::runtime::TaskRuntimeError::Phase);
                            }
                            let Some(terminal) = terminal else {
                                return AgentPhaseOutcome::DriverFailure(crate::execution::contracts::external_driver::ExternalDriverError::PreparationRejected);
                            };
                            let started = clock.now_ns();
                            let outcome = match crate::runs::external_agent::terminal::run_prepared_terminal(terminal).await {
                            Ok(completion) => {
                                state.receipt = Some(completion.receipt.identity_digest().clone());
                                if let Some(live) = live {
                                    // The settled terminal exchange proceeds
                                    // to the patch capture (the fresh
                                    // verifier pass follows) — the suite's
                                    // needs-verification boundary.
                                    live.stage(TrialStage::Freeze);
                                }
                                AgentPhaseOutcome::Terminal(Box::new(completion))
                            }
                            Err(error) => AgentPhaseOutcome::ExecutionFailure(Box::new(error)),
                        };
                            state.wall_time_ns = u64::try_from(clock.now_ns().saturating_sub(started)).ok();
                            outcome
                        }, async |state, capture| state.capture_quiesced(capture),
                        async |closed, seal, stage_sha256| {
                            publish_closed_agent_at(&trial_custody, &association, association_sha256, closed, seal, stage_sha256)
                                .map_err(|error| {
                                    tracing::error!(error = %error, "publishing original closed Agent stage failed");
                                    crate::runs::trial::FreshVerifyPublicationError
                                })
                        }, live).await
            };
            let mut execution = Box::pin(execution);
            tokio::select! {
                biased;
                () = cancellation.cancelled() => {
                    shutdown.fire(aiperf_core::model::agent::cancel::CancelSource::Operator);
                    None
                },
                result = &mut execution => Some(result),
            }
            // Dropping the owned future fences pending terminal work and queues its
            // exact guards. It is not terminal settlement or release evidence.
        };
        worker.close().await;
        let (mut record, artifact_capture) = match result.transpose()? {
            Some((record, seal)) => (record, Some(seal)),
            None => match sealed_agent.into_inner() {
                Some((seal, record)) => (record, Some(seal)),
                None => (
                    TrialRecord::failed(
                        TrialStage::Agent,
                        "interrupted by operator; no terminal settlement established",
                    ),
                    None,
                ),
            },
        };
        record.teardown_errors.extend(worker.cleanup_errors());
        let interrupted = cancellation.is_cancelled();
        if interrupted {
            record.verification = VerifyRecord::NotRun {};
            record.teardown_errors.push(
                "operator interruption; pending cleanup is not terminal settlement evidence".into(),
            );
        }
        let networks =
            networks.context("terminal execution ended before effective task binding")?;
        let artifacts = write_harbor_trial_artifacts_at(
            &trial_custody,
            &trial_label,
            &record,
            HarborArtifactLayout::Trial,
        )?;
        if record.provider_setup.is_some() {
            bail!("terminal result unexpectedly contains installed-provider setup");
        }
        let disposition =
            TerminalCommandDisposition::from_original(interrupted, &record.verification);
        let capture = ExternalCapture::new();
        let original = TerminalTrialRecord {
            task_id,
            repetition_index: association.trial_key.repetition.repetition_index,
            trial_index: association.trial_key.trial_index,
            stop: (),
            counters: (),
            ledger: (),
            trajectory: (),
            clock: Some(trial_clock),
            external_terminal: record.external_terminal.clone(),
            artifact_transfer: record.artifact_transfer.clone(),
            sandbox: TerminalSandboxRecord::new(sandbox.verify, sandbox.verifier_egress, networks),
            image_id: record.image_id.clone(),
            selected_verifier_image_id: record.selected_verifier_image_id.clone(),
            verifier_image_id: record.verifier_image_id.clone(),
            verification_authority: record.verification_authority,
            base_commit: record.base_commit.clone(),
            base_tree: record.base_tree.clone(),
            patch: record
                .patch
                .as_ref()
                .map(|patch| {
                    Ok::<_, std::num::TryFromIntError>(TerminalPatchRecord {
                        path: "patch.diff".into(),
                        bytes: u64::try_from(patch.bytes.len())?,
                        sha256: patch.sha256.clone(),
                    })
                })
                .transpose()?,
            verification: record.verification.clone(),
            reward: record.reward(),
            teardown_errors: record.teardown_errors.clone(),
            leaked_environments: worker.leaked_environments(),
            artifact_capture,
            agent_kind: "external".into(),
            capture: capture.capture.into(),
            model_metrics: capture.model_metrics.into(),
            artifacts: artifacts
                .into_iter()
                .map(serde_json::from_value)
                .collect::<serde_json::Result<Vec<_>>>()?,
            external_wall_time_ns: agent_state.wall_time_ns,
            completion: Some(TerminalCompletionRecord::new(disposition)),
        };
        write_terminal_trial_json_at(&trial_custody, &original)?;
        Ok(TerminalExecutionResult {
            disposition,
            summary: EvalRunSummary {
                run_dir: owner.root_label().to_owned(),
                stop: None,
                counters: None,
                ledger: None,
                external_wall_time_ns: agent_state.wall_time_ns,
                records_written: 0,
                session_retire_errors: 0,
                reward: record.reward(),
                verification: Some(record.verification.clone()),
                external: None,
                external_terminal: record.external_terminal.clone(),
                external_capture: Some(capture),
                completion: Some(TerminalCompletionRecord::new(disposition)),
            },
        })
    }
}

#[cfg(test)]
mod unbound_capture_tests {
    use super::*;

    #[test]
    fn early_terminal_absence_never_manufactures_a_receipt_or_ignores_observations() {
        for reason in [
            "Agent execution cancelled before preparation",
            "terminal preparation refused",
        ] {
            let mut record = TrialRecord::failed(TrialStage::Agent, reason);
            let mut state = AssociatedTerminalAgentState::default();
            assert!(state.accepts_unbound_capture(&record));
            state.wall_time_ns = Some(0);
            assert!(!state.accepts_unbound_capture(&record));
            state.wall_time_ns = None;
            state.receipt = Some(
                aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(b"receipt-data"),
            );
            assert!(!state.accepts_unbound_capture(&record));
            state.receipt = None;
            record.agent = Some(aiperf_core::model::agent::trajectory::AgentOutcome {
                stop: aiperf_core::model::agent::stop::AgentStopReason::Submitted,
                counters: Default::default(),
                ledger: Default::default(),
                trajectory: None,
                submit_call: None,
                child_fault: None,
            });
            assert!(!state.accepts_unbound_capture(&record));
            assert!(state.runtime.is_none());
            assert!(state.receipt.is_none());
        }
    }
}
