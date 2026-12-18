// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The eval presentation seam: the command hands each presenter the same
//! observers and lifecycle calls, and [`select`] picks the stderr progress
//! lines or the full-screen dashboard from `--ui`.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use aiperf_eval::runs::scheduler::live::EvalRunLive;
use aiperf_eval::runs::scheduler::progress::EvalRunProgress;
use aiperf_eval::runs::trial::images::pool::ImagesProgress;

use aiperf_core::config::model::runtime::UiType;

use super::progress::{EvalProgressPresenter, ProgressMode, ProgressPhase};

/// One eval command's live presentation. Presentation never changes what
/// runs, what is journaled, or the exit status.
pub(crate) trait EvalPresenter {
    /// The durable journal observer to attach to the suite.
    fn progress(&self) -> Option<Arc<dyn EvalRunProgress>>;

    /// The live, non-durable activity observer to attach to the suite.
    fn live(&self) -> Option<Arc<dyn EvalRunLive>> {
        None
    }

    /// The image-preparation observer.
    // Called by the Unix-only shortcut pipeline.
    #[cfg_attr(not(unix), allow(dead_code))]
    fn images(&self) -> Option<Arc<dyn ImagesProgress>> {
        None
    }

    /// The source-acquisition observer, when this presenter renders it.
    // Called only by Unix source-acquisition paths.
    #[cfg_attr(not(unix), allow(dead_code))]
    fn sources(&self) -> Option<Arc<dyn aiperf_eval::source::AcquisitionProgress>> {
        None
    }

    /// Bind recovery guidance to the run directory this command owns.
    fn run_dir(&self, run_dir: &Path);

    /// A preparation or execution step started.
    fn phase(&self, phase: ProgressPhase);

    /// Fold one `EvalRunEventV2` observation the engine child emitted.
    ///
    /// The parent drives the engine across a process boundary, so the durable
    /// journal facts reach the view as wire frames rather than as the in-process
    /// observer callbacks. `encoded` is the exact frame the child wrote, so a
    /// presenter that forwards to a wire consumer does not re-encode it.
    ///
    /// The default is a no-op: a presenter that renders nothing from the wire
    /// (the `--ui none` mode) must not be handed a fact it would have to invent
    /// a display for.
    fn observe(
        &self,
        encoded: &str,
        event: &aiperf_eval::model::wire::eval_run::event::EvalRunEventV2,
    ) {
        let _ = (encoded, event);
    }

    /// Hand the terminal back before the command writes its own output
    /// (summaries, diagnostics). Idempotent.
    fn release(&self) {}
}

impl EvalPresenter for EvalProgressPresenter {
    fn progress(&self) -> Option<Arc<dyn EvalRunProgress>> {
        self.observer()
    }

    fn sources(&self) -> Option<Arc<dyn aiperf_eval::source::AcquisitionProgress>> {
        Self::sources(self)
    }

    fn run_dir(&self, run_dir: &Path) {
        Self::run_dir(self, run_dir);
    }

    fn phase(&self, phase: ProgressPhase) {
        Self::phase(self, phase);
    }

    fn observe(
        &self,
        _encoded: &str,
        event: &aiperf_eval::model::wire::eval_run::event::EvalRunEventV2,
    ) {
        Self::observe_wire(self, event);
    }
}

/// What the dashboard needs beyond the mode. Read only by the Unix dashboard.
#[cfg_attr(not(unix), allow(dead_code))]
pub(crate) struct DashboardInputs {
    /// Who and what is evaluated, for the header.
    pub(crate) subtitle: String,
    /// Where `ctrl+s` screenshots go.
    pub(crate) screenshot_dir: PathBuf,
    /// The observed run's identity, carried by every `EvalRunEventV2` frame
    /// the dashboard's producer emits (`crate::eval::run::eval_run_id`).
    pub(crate) eval_run_id: String,
}

/// One command's resolved live presentation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Presentation {
    /// The UI mode.
    pub(crate) ui: UiType,
    /// The operator chose it (`--ui` or `-q`) rather than taking the default.
    pub(crate) is_explicit: bool,
}

impl Presentation {
    /// `ui` as chosen, or the default: the dashboard when stdout is a
    /// terminal, simple progress otherwise.
    pub(crate) fn resolve(ui: Option<UiType>) -> Self {
        match ui {
            Some(ui) => Self {
                ui,
                is_explicit: true,
            },
            None => Self {
                ui: if crate::logging::console::stdout_is_terminal() {
                    UiType::Dashboard
                } else {
                    UiType::Simple
                },
                is_explicit: false,
            },
        }
    }
}

/// The presenter `presentation` selects. The dashboard needs an interactive
/// stdout; without one it falls back to simple progress (warning when the
/// dashboard was asked for), and when the terminal cannot be taken over it
/// warns and falls back the same way.
pub(crate) fn select(
    presentation: Presentation,
    dashboard: impl FnOnce() -> DashboardInputs,
) -> std::io::Result<Box<dyn EvalPresenter>> {
    let simple = || -> std::io::Result<Box<dyn EvalPresenter>> {
        Ok(Box::new(EvalProgressPresenter::new(
            ProgressMode::Simple,
            false,
        )?))
    };
    match presentation.ui {
        UiType::None => {
            return Ok(Box::new(EvalProgressPresenter::new(
                ProgressMode::None,
                false,
            )?));
        }
        UiType::Simple => return simple(),
        UiType::Dashboard => {}
    }
    #[cfg(unix)]
    {
        if !crate::logging::console::stdout_is_terminal() {
            if presentation.is_explicit {
                tracing::warn!(
                    "--ui dashboard requires an interactive terminal; stdout is not a TTY, falling back to --ui simple"
                );
            }
        } else {
            match super::dashboard::DashboardPresenter::start(dashboard()) {
                Ok(presenter) => return Ok(Box::new(presenter)),
                Err(error) => tracing::warn!(
                    %error,
                    "the eval dashboard could not take over the terminal; falling back to --ui simple"
                ),
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = dashboard;
        if presentation.is_explicit {
            tracing::warn!(
                "--ui dashboard is available on Unix terminals only; falling back to --ui simple"
            );
        }
    }
    simple()
}
