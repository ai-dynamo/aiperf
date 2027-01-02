// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Key bindings: each page's table drives both its key dispatch and its footer.
//!
//! [`BINDINGS`] mirrors the oracle `AIPerfTextualApp.BINDINGS` order. `ctrl+c`
//! is listed but not shown: the captured oracle footer omits it. When a sweep
//! or adaptive page exists, every page gains [`page_switch`] (`tab`, naming
//! the next page); [`sweep_bindings`] and [`adaptive_bindings`] serve those pages.

use crate::tui::eval::EvalPanelId;
use crate::tui::panels::PanelId;

/// A key the dashboard reacts to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Key {
    /// A printable character.
    Char(char),
    /// Escape.
    Escape,
    /// Ctrl+C.
    CtrlC,
    /// Ctrl+S.
    CtrlS,
    /// Tab.
    Tab,
}

/// What a binding does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    /// Cancel gracefully; force on the second press.
    Quit,
    /// Restore the overview layout.
    Overview,
    /// Toggle a panel's maximized state.
    ToggleMaximize(PanelId),
    /// Maximize GPU telemetry, requesting live publication first.
    ToggleTelemetry,
    /// Restore the overview and un-hide the logs.
    Restore,
    /// Save a screenshot.
    Screenshot,
    /// Show or hide the log section.
    ToggleLogs,
    /// Copy the logs to the clipboard.
    CopyLogs,
    /// Switch between the run and sweep pages.
    SwitchPage,
    /// Cycle the sweep chart's latency axis.
    CycleLatency,
    /// Cycle the adaptive page's plotted SLA.
    CycleSla,
    /// Toggle an evaluation page panel's maximized state.
    MaximizeEval(EvalPanelId),
}

/// One key binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Binding {
    /// The key.
    pub key: Key,
    /// The action.
    pub action: Action,
    /// Footer key label.
    pub key_label: &'static str,
    /// Footer description.
    pub description: &'static str,
    /// Whether the footer lists it.
    pub is_shown: bool,
}

const fn bind(
    key: Key,
    action: Action,
    key_label: &'static str,
    description: &'static str,
    is_shown: bool,
) -> Binding {
    Binding {
        key,
        action,
        key_label,
        description,
        is_shown,
    }
}

/// All bindings in oracle order.
pub const BINDINGS: [Binding; 12] = [
    bind(Key::CtrlC, Action::Quit, "^c", "Quit", false),
    bind(Key::Char('1'), Action::Overview, "1", "Overview", true),
    bind(
        Key::Char('2'),
        Action::ToggleMaximize(PanelId::Progress),
        "2",
        "Progress",
        true,
    ),
    bind(
        Key::Char('3'),
        Action::ToggleMaximize(PanelId::Metrics),
        "3",
        "Metrics",
        true,
    ),
    bind(
        Key::Char('4'),
        Action::ToggleMaximize(PanelId::Workers),
        "4",
        "Workers",
        true,
    ),
    bind(
        Key::Char('5'),
        Action::ToggleTelemetry,
        "5",
        "GPU Telemetry",
        true,
    ),
    bind(
        Key::Char('6'),
        Action::ToggleMaximize(PanelId::Logs),
        "6",
        "Logs",
        true,
    ),
    bind(Key::Escape, Action::Restore, "esc", "Restore View", true),
    bind(
        Key::CtrlS,
        Action::Screenshot,
        "^s",
        "Save Screenshot",
        false,
    ),
    bind(
        Key::Char('l'),
        Action::ToggleLogs,
        "l",
        "Toggle Logs",
        false,
    ),
    bind(Key::Char('c'), Action::CopyLogs, "c", "Copy Logs", true),
    // Discovered by the first inventory toast; preserve the oracle footer.
    bind(
        Key::Char('7'),
        Action::ToggleMaximize(PanelId::Memory),
        "7",
        "Memory",
        false,
    ),
];

/// `tab` to the next page, named in the footer.
#[must_use]
pub const fn page_switch(next_page: &'static str) -> Binding {
    bind(Key::Tab, Action::SwitchPage, "tab", next_page, true)
}

/// Sweep page bindings; `tab` names `next_page`.
#[must_use]
pub fn sweep_bindings(next_page: &'static str) -> Vec<Binding> {
    vec![
        page_switch(next_page),
        bind(
            Key::Char('y'),
            Action::CycleLatency,
            "y",
            "Latency Axis",
            true,
        ),
        bind(
            Key::CtrlS,
            Action::Screenshot,
            "^s",
            "Save Screenshot",
            true,
        ),
        // Shown here (the oracle run page hides it) so new pages say how to stop.
        bind(Key::CtrlC, Action::Quit, "^c", "Quit", true),
    ]
}

/// Adaptive page bindings; `tab` names `next_page`.
#[must_use]
pub fn adaptive_bindings(next_page: &'static str) -> Vec<Binding> {
    vec![
        page_switch(next_page),
        bind(Key::Char('s'), Action::CycleSla, "s", "Next SLA", true),
        bind(
            Key::CtrlS,
            Action::Screenshot,
            "^s",
            "Save Screenshot",
            true,
        ),
        // Shown here (the oracle run page hides it) so new pages say how to stop.
        bind(Key::CtrlC, Action::Quit, "^c", "Quit", true),
    ]
}

/// Evaluation page bindings: `1` restores the overview, `2`..`7` maximize a
/// panel, as on the run page.
#[must_use]
pub fn eval_bindings() -> Vec<Binding> {
    let maximize = |key: char, label: &'static str, panel: EvalPanelId| {
        bind(
            Key::Char(key),
            Action::MaximizeEval(panel),
            label,
            panel.label(),
            true,
        )
    };
    vec![
        bind(Key::Char('1'), Action::Overview, "1", "Overview", true),
        maximize('2', "2", EvalPanelId::Active),
        maximize('3', "3", EvalPanelId::Trials),
        maximize('4', "4", EvalPanelId::History),
        maximize('5', "5", EvalPanelId::Outcomes),
        maximize('6', "6", EvalPanelId::Timeline),
        maximize('7', "7", EvalPanelId::Logs),
        bind(Key::Escape, Action::Restore, "esc", "Restore View", true),
        bind(
            Key::Char('l'),
            Action::ToggleLogs,
            "l",
            "Toggle Logs",
            false,
        ),
        bind(Key::Char('c'), Action::CopyLogs, "c", "Copy Logs", true),
        bind(
            Key::CtrlS,
            Action::Screenshot,
            "^s",
            "Save Screenshot",
            true,
        ),
        bind(Key::CtrlC, Action::Quit, "^c", "Quit", true),
    ]
}

/// The action `key` triggers in `bindings`, if any.
#[must_use]
pub fn action_for(bindings: &[Binding], key: Key) -> Option<Action> {
    bindings.iter().find(|b| b.key == key).map(|b| b.action)
}
