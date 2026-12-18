// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! External drivers: the sealed session, preparation
//! capability, factory trait, and the built-in terminal-only and refusing factories.

#[cfg(any(test, feature = "test-util"))]
#[expect(
    clippy::unwrap_used,
    reason = "panic-lint ratchet: test-util module under cfg(any(test, ...)), which clippy does not treat as test code"
)]
pub mod test_support;

use std::collections::BTreeSet;
use std::fmt::{self, Display, Formatter};
use std::time::Duration;

use crate::model::wire::external_driver::TERMINAL_V1_SELECTOR;
use aiperf_core::digest::artifact_digest::ArtifactDigest;
use async_trait::async_trait;

use crate::execution::contracts::adapter_protocol::{
    AdapterProtocolConfig, ProtocolCapability, ProtocolError, ProtocolLimits,
};
use crate::execution::contracts::adapter_supervision::{
    AdapterLifecycleDeadlines, AuthorizedExternalDriverSpawn, ExternallyDrivenAdapterAuthorization,
};
use crate::execution::contracts::capture_evidence::ExternalTerminalReceipt;
use crate::execution::contracts::resolved_trial::ResolvedTrial;
use crate::model::wire::execution_error::EvalExecutionError;
use crate::model::wire::package::{
    AdapterRole, AdapterSpec, ExternalDriverFactoryId, KeylessExternalDriverEndpoint,
    NativeGraphPackagePlan, NativeGraphProfile,
};
use crate::model::wire::plan::BenchmarkExecutionPlan;
use crate::source::import::HarborTaskPackage;

/// Resolves the original terminal-only wire admission for this exact trial.
/// This is pure protocol configuration, not process or capture authority.
pub fn external_driver_protocol(
    trial: &ResolvedTrial,
) -> Result<AdapterProtocolConfig, ProtocolError> {
    AdapterProtocolConfig::new(
        AdapterRole::Driver,
        trial.trial_id().as_str(),
        BTreeSet::from([ProtocolCapability::Driver]),
        BTreeSet::new(),
        ProtocolLimits::default(),
    )
    .and_then(|protocol| {
        protocol
            .validate_external_driver_terminal()
            .map(|_| protocol)
    })
}

/// Backend-owned external Driver session with no raw process or terminal-payload access.
#[async_trait(?Send)]
pub trait ExternalTrialSession {
    /// Runs the exact prepared Driver through its sole terminal protocol exchange.
    async fn request_terminal(&mut self) -> Result<ExternalTerminalReceipt, EvalExecutionError>;

    /// On a successful terminal exchange, closes the Driver stdin and waits a
    /// bounded grace for a natural exit. Returns the exit status when the
    /// driver observes EOF and exits cleanly, or `None` when it ignores EOF;
    /// a `None` result leaves the driver running for the caller's
    /// `cancel_and_reap`. The default reports nothing.
    async fn close_stdin_and_await_exit(
        &mut self,
        grace: Duration,
    ) -> Result<Option<i32>, EvalExecutionError> {
        let _ = grace;
        Ok(None)
    }

    /// Cancels and reaps the started Driver once the trial outcome is fixed.
    async fn cancel_and_reap(&mut self) -> Result<(), EvalExecutionError>;
}

/// Capability-limited session supplied only after external preparation succeeds.
///
/// This boundary admits one Driver terminal candidate and returns only its digest-backed receipt.
/// It keeps preparation independent of processes, environments, secrets, and native execution
/// authority.
#[async_trait(?Send)]
pub trait ExternalDriverSession {
    /// Requests the sole correlated terminal candidate for this externally driven trial.
    async fn request_terminal(&mut self) -> Result<ExternalTerminalReceipt, ExternalDriverError>;
}

/// Redacted failure category for external-driver preparation and terminal exchange.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExternalDriverError {
    /// The selected external driver is not available in this product build.
    Unavailable,
    /// The selected package or trial did not satisfy external preparation requirements.
    PreparationRejected,
    /// The supervised session did not return an admissible terminal receipt.
    TerminalReceiptRejected,
}

impl Display for ExternalDriverError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable => formatter.write_str("external driver is unavailable"),
            Self::PreparationRejected => {
                formatter.write_str("external driver preparation was rejected")
            }
            Self::TerminalReceiptRejected => {
                formatter.write_str("external terminal receipt was rejected")
            }
        }
    }
}

impl std::error::Error for ExternalDriverError {}

/// Prepared externally driven work bound to one exact package and trial.
#[async_trait(?Send)]
pub trait PreparedExternalDriver {
    /// Runs one bounded external interaction through the externally authorized session.
    async fn run(
        &mut self,
        session: &mut dyn ExternalDriverSession,
    ) -> Result<ExternalTerminalReceipt, ExternalDriverError>;
}

/// Factory for external-only externally driven package support.
pub trait NativeGraphExternalDriverFactory: Send + Sync {
    /// Returns the canonical immutable selector this factory permits.
    fn id(&self) -> &str;

    /// Prepares and seals one driver from exact immutable package and trial authority.
    fn prepare(
        &self,
        package: &HarborTaskPackage,
        trial: &ResolvedTrial,
    ) -> Result<PreparedExternalDriverCapability, ExternalDriverError> {
        prepare_native_graph_external_driver(self, package, trial)
    }

    /// Constructs the provider-specific driver retained inside sealed preparation.
    fn prepare_driver(
        &self,
        package: &NativeGraphPackagePlan,
        trial: &ResolvedTrial,
    ) -> Result<Box<dyn PreparedExternalDriver>, ExternalDriverError>;
}

/// Opaque factory-prepared driver bound to one package, adapter, and resolved trial.
pub struct PreparedExternalDriverCapability {
    driver: Box<dyn PreparedExternalDriver>,
    package_source_digest: ArtifactDigest,
    package_plan: NativeGraphPackagePlan,
    driver_adapter: AdapterSpec,
    resolved_trial: ResolvedTrial,
    factory_selector: String,
    keyless_endpoint: Option<KeylessExternalDriverEndpoint>,
}

impl fmt::Debug for PreparedExternalDriverCapability {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PreparedExternalDriverCapability")
            .field("package_source_digest", &self.package_source_digest)
            .field("driver_adapter", &self.driver_adapter.id)
            .field("resolved_digest", &self.resolved_trial.resolved_digest())
            .field("factory_selector", &self.factory_selector)
            .finish_non_exhaustive()
    }
}

/// The exact externally driven plan selection shared by product admission and
/// factory preparation. Pure admission data; no preparation, process or launch
/// authority.
pub struct ExternalDriverSelection<'a> {
    /// The validated externally driven plan.
    pub plan: &'a NativeGraphPackagePlan,
    /// The plan's single Driver-role adapter.
    pub driver_adapter: &'a AdapterSpec,
    /// The exact sealed factory selector.
    pub factory_selector: &'a ExternalDriverFactoryId,
}

/// Extracts the exact externally driven plan, its Driver adapter and its sealed
/// factory selector, refusing every other package shape with the content-free
/// preparation error.
pub fn externally_driven_driver_selection(
    package: &HarborTaskPackage,
) -> Result<ExternalDriverSelection<'_>, ExternalDriverError> {
    let plan = package
        .native_graph()
        .filter(|plan| plan.profile() == NativeGraphProfile::ExternallyDriven)
        .ok_or(ExternalDriverError::PreparationRejected)?;
    let driver_adapter = plan
        .driver_adapter()
        .filter(|adapter| adapter.role == AdapterRole::Driver)
        .ok_or(ExternalDriverError::PreparationRejected)?;
    let factory_selector = plan
        .external_driver_factory_id()
        .ok_or(ExternalDriverError::PreparationRejected)?;
    Ok(ExternalDriverSelection {
        plan,
        driver_adapter,
        factory_selector,
    })
}

fn prepare_native_graph_external_driver<F: NativeGraphExternalDriverFactory + ?Sized>(
    factory: &F,
    package: &HarborTaskPackage,
    trial: &ResolvedTrial,
) -> Result<PreparedExternalDriverCapability, ExternalDriverError> {
    let ExternalDriverSelection {
        plan: package_plan,
        driver_adapter,
        factory_selector: selector,
    } = externally_driven_driver_selection(package)?;
    if trial.package().source_digest() != package.source_digest()
        || trial.package().native_graph() != Some(package_plan)
    {
        return Err(ExternalDriverError::PreparationRejected);
    }
    if selector.as_str() != factory.id() {
        return Err(ExternalDriverError::PreparationRejected);
    }
    let driver = factory.prepare_driver(package_plan, trial)?;
    Ok(PreparedExternalDriverCapability {
        driver,
        package_source_digest: package.source_digest().clone(),
        package_plan: package_plan.clone(),
        driver_adapter: driver_adapter.clone(),
        resolved_trial: trial.clone(),
        factory_selector: selector.as_str().to_owned(),
        keyless_endpoint: None,
    })
}

impl PreparedExternalDriverCapability {
    /// Binds a validated host-owned endpoint after the exact factory preparation.
    pub fn with_keyless_endpoint(mut self, endpoint: KeylessExternalDriverEndpoint) -> Self {
        self.keyless_endpoint = Some(endpoint);
        self
    }

    /// The host-owned keyless endpoint bound after preparation, if any.
    pub fn keyless_endpoint(&self) -> Option<&KeylessExternalDriverEndpoint> {
        self.keyless_endpoint.as_ref()
    }

    /// Releases the sealed driver only for the exact package and trial it was prepared for.
    pub fn into_driver_for(
        self,
        package: &HarborTaskPackage,
        trial: &ResolvedTrial,
    ) -> Result<Box<dyn PreparedExternalDriver>, ExternalDriverError> {
        self.validate_for(package, trial)?;
        Ok(self.driver)
    }

    /// Consumes exact preparation into one sealed, empty-environment command authorization.
    /// This releases no provider or capture admission and starts no process.
    pub fn into_authorized_spawn_for(
        self,
        package: &HarborTaskPackage,
        trial: &ResolvedTrial,
        container: &str,
        deadlines: AdapterLifecycleDeadlines,
    ) -> Result<
        (
            Box<dyn PreparedExternalDriver>,
            AuthorizedExternalDriverSpawn,
        ),
        ExternalDriverError,
    > {
        self.validate_for(package, trial)?;
        let authorization = ExternallyDrivenAdapterAuthorization::resolve_with_environment(
            package,
            trial,
            container,
            std::collections::BTreeMap::new(),
            deadlines,
        )
        .map_err(|_| ExternalDriverError::PreparationRejected)?;
        let request = authorization
            .spawn_request_with_deadlines(deadlines)
            .map_err(|_| ExternalDriverError::PreparationRejected)?;
        let request = authorization
            .authorize_spawn_request(container, request)
            .map_err(|_| ExternalDriverError::PreparationRejected)?;
        Ok((self.driver, request))
    }

    /// Validates immutable package and trial consistency without releasing the driver.
    pub fn validate_for(
        &self,
        package: &HarborTaskPackage,
        trial: &ResolvedTrial,
    ) -> Result<(), ExternalDriverError> {
        let package_plan = package
            .native_graph()
            .ok_or(ExternalDriverError::PreparationRejected)?;
        if package.source_digest() != self.package_source_digest
            || package_plan != &self.package_plan
            || package_plan.driver_adapter() != Some(&self.driver_adapter)
            || package_plan
                .external_driver_factory_id()
                .is_none_or(|selector| selector.as_str() != self.factory_selector)
            || trial.package().source_digest() != package.source_digest()
            || trial.package().native_graph() != Some(package_plan)
            || trial != &self.resolved_trial
        {
            return Err(ExternalDriverError::PreparationRejected);
        }
        Ok(())
    }
}

/// Built-in terminal-only external factory for one exact external package and trial.
#[derive(Clone, Copy, Debug, Default)]
pub struct TerminalV1ExternalDriverFactory;

impl NativeGraphExternalDriverFactory for TerminalV1ExternalDriverFactory {
    fn id(&self) -> &str {
        TERMINAL_V1_SELECTOR
    }

    fn prepare_driver(
        &self,
        _: &NativeGraphPackagePlan,
        _: &ResolvedTrial,
    ) -> Result<Box<dyn PreparedExternalDriver>, ExternalDriverError> {
        Ok(Box::new(TerminalV1PreparedExternalDriver))
    }
}

struct TerminalV1PreparedExternalDriver;

#[async_trait(?Send)]
impl PreparedExternalDriver for TerminalV1PreparedExternalDriver {
    async fn run(
        &mut self,
        session: &mut dyn ExternalDriverSession,
    ) -> Result<ExternalTerminalReceipt, ExternalDriverError> {
        session.request_terminal().await
    }
}

/// Derives the finite Driver budget from the exact resolved trial and authored timeout.
pub fn external_driver_timeout(
    plan: &BenchmarkExecutionPlan,
    trial: &ResolvedTrial,
) -> Result<Duration, EvalExecutionError> {
    let resolved_budget = Duration::try_from_secs_f64(trial.trial().budget.execution_seconds)
        .map_err(|_| EvalExecutionError::InvalidRecipe("external Driver execution deadline"))?;
    let timeout = trial
        .driver_allowance()
        .resolve(resolved_budget, plan.agent().timeout())
        .ok_or(EvalExecutionError::InvalidRecipe(
            "external Driver execution deadline",
        ))?;
    if timeout.is_zero() {
        return Err(EvalExecutionError::InvalidRecipe(
            "external Driver execution deadline",
        ));
    }
    Ok(timeout)
}

/// Retains all seven existing supervision bounds from the remaining Driver allowance.
pub fn external_driver_lifecycle_deadlines(
    timeout: Duration,
) -> Result<AdapterLifecycleDeadlines, EvalExecutionError> {
    // This already-minimized Agent budget is the outer Driver deadline. Each
    // inner supervision action receives no more than its remaining duration.
    AdapterLifecycleDeadlines::new(
        timeout, timeout, timeout, timeout, timeout, timeout, timeout,
    )
    .map_err(|_| EvalExecutionError::InvalidRecipe("external Driver execution deadline"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terminal_protocol_retains_original_attempt_role_capability_and_limits() {
        let (_, trial) =
            test_support::terminal_fixture(test_support::TERMINAL_TASK, b"terminal-protocol");
        let protocol = external_driver_protocol(&trial).unwrap();
        assert_eq!(protocol.role(), AdapterRole::Driver);
        assert_eq!(protocol.trial_id(), trial.trial_id().as_str());
        assert_eq!(
            protocol.capabilities(),
            &BTreeSet::from([ProtocolCapability::Driver])
        );
        assert_eq!(
            protocol.max_frame_bytes(),
            ProtocolLimits::default().max_frame_bytes
        );
        protocol.validate_external_driver_terminal().unwrap();
        let (_, foreign) = test_support::terminal_fixture(
            test_support::TERMINAL_TASK,
            b"foreign-terminal-protocol",
        );
        assert_ne!(
            external_driver_protocol(&foreign).unwrap().trial_id(),
            protocol.trial_id()
        );
    }
    #[test]
    fn terminal_v1_selector_constant_is_the_retained_factory_identity() {
        // Drift pin: the canonical const, the retained factory identity and the
        // closed wire selector must agree exactly. The literal in this test is
        // deliberate — it detects an accidental const edit.
        assert_eq!(TERMINAL_V1_SELECTOR, "terminal_v1");
        assert_eq!(TerminalV1ExternalDriverFactory.id(), TERMINAL_V1_SELECTOR);
    }

    #[test]
    fn externally_driven_driver_selection_returns_the_exact_sealed_facts() {
        let (imported, _) =
            test_support::terminal_fixture(test_support::TERMINAL_TASK, b"selection-facts");
        let selection = externally_driven_driver_selection(&imported.package).unwrap();
        assert!(selection.plan == imported.package.native_graph().unwrap());
        assert!(selection.driver_adapter.role == AdapterRole::Driver);
        assert_eq!(selection.factory_selector.as_str(), "terminal_v1");
    }

    #[test]
    fn external_driver_error_display_strings_remain_content_free_and_stable() {
        assert_eq!(
            ExternalDriverError::Unavailable.to_string(),
            "external driver is unavailable"
        );
        assert_eq!(
            ExternalDriverError::PreparationRejected.to_string(),
            "external driver preparation was rejected"
        );
        assert_eq!(
            ExternalDriverError::TerminalReceiptRejected.to_string(),
            "external terminal receipt was rejected"
        );
    }
}
