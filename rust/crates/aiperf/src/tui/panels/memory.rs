// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Component-level retained accounting and separately scoped kernel residency.

use std::collections::BTreeMap;

use ratatui::layout::Rect;

use super::{Panel, RenderContext};
use crate::tui::model::{
    MAX_MEMORY_GROUPS, MemoryAvailability, MemoryFrame, MemoryInventoryClass, OsMemorySample,
    RetainedMemoryReport,
};
use crate::tui::style::{BACKGROUND, BOOST, FOREGROUND, TextStyle};
use crate::tui::text::{Painter, Span, word_wrap};
use crate::tui::widgets::frame::center_message;
use crate::tui::widgets::scrollbar;

/// Latest whole memory inventory and its scroll position.
#[derive(Debug, Default)]
pub struct MemoryPanel {
    frames: BTreeMap<Option<u32>, MemoryFrame>,
    dropped_reports: u64,
    scroll_y: usize,
}

impl MemoryPanel {
    /// Keep this group's highest-revision frame; groups and lifecycle points are never summed.
    pub fn on_memory_inventory(&mut self, frame: MemoryFrame) {
        let key = frame.worker_group_id;
        if self
            .frames
            .get(&key)
            .is_some_and(|current| current.revision > frame.revision)
        {
            return;
        }
        if self.frames.len() >= MAX_MEMORY_GROUPS && !self.frames.contains_key(&key) {
            self.on_reports_dropped(1);
            return;
        }
        self.frames.insert(key, frame);
    }

    /// Reports rejected by a bounded group slot, never silently hidden.
    pub fn on_reports_dropped(&mut self, count: u64) {
        self.dropped_reports = self.dropped_reports.saturating_add(count);
    }

    fn draw(&mut self, p: &mut Painter<'_>, inner: Rect, now_ns: i64) {
        if self.frames.is_empty() {
            center_message(
                p,
                inner,
                "Memory diagnostics unavailable — no inventory received yet this run.",
            );
            return;
        }
        if inner.width == 0 || inner.height == 0 {
            return;
        }
        let width = inner.width.saturating_sub(4).max(1);
        let mut lines = Vec::new();
        if self.dropped_reports > 0 {
            lines.push((format!("Group display capacity {MAX_MEMORY_GROUPS} exceeded: {} reports omitted (not a distinct-group count)", self.dropped_reports), true));
        }
        for frame in self.frames.values() {
            lines.extend(inventory_lines(frame, now_ns));
            lines.push((String::new(), false));
        }
        let rows: Vec<(String, bool)> = lines
            .into_iter()
            .flat_map(|(line, heading)| {
                word_wrap(&line, usize::from(width))
                    .into_iter()
                    .map(move |line| (line, heading))
            })
            .collect();
        let window = usize::from(inner.height);
        self.scroll_y = self.scroll_y.min(rows.len().saturating_sub(window));
        for (offset, (line, heading)) in rows.iter().skip(self.scroll_y).take(window).enumerate() {
            let y = inner
                .y
                .saturating_add(u16::try_from(offset).unwrap_or(u16::MAX));
            let row = Rect::new(inner.x, y, inner.width.saturating_sub(2), 1);
            let bg = if *heading { BOOST } else { BACKGROUND };
            p.fill(row, None, bg);
            p.sub(row).spans(
                inner.x.saturating_add(1),
                y,
                &[Span::new(
                    line.clone(),
                    if *heading {
                        TextStyle::NONE.bold()
                    } else {
                        TextStyle::NONE
                    },
                )],
                Some(FOREGROUND),
                bg,
                bg,
            );
        }
        if rows.len() > window && inner.width >= 2 {
            scrollbar::vertical(
                p,
                scrollbar::DEFAULT,
                Rect::new(inner.right() - 2, inner.y, 2, inner.height),
                rows.len(),
                window,
                self.scroll_y,
            );
        }
    }
}

impl Panel for MemoryPanel {
    fn render(&mut self, cx: &mut RenderContext<'_, '_>, _outer: Rect, inner: Rect) {
        self.draw(cx.painter, inner, cx.now_ns);
    }

    fn scroll(&mut self, _dx: isize, dy: isize) {
        self.scroll_y = self.scroll_y.saturating_add_signed(dy);
    }
}

fn age(sampled_at_ns: i64, now_ns: i64) -> String {
    let delta = i128::from(now_ns) - i128::from(sampled_at_ns);
    let tenths = delta.abs() / 100_000_000;
    let seconds = format!("{}.{:01}s", tenths / 10, tenths % 10);
    if delta < 0 {
        format!("timestamp {seconds} ahead of display clock")
    } else {
        format!("{seconds} ago")
    }
}

fn classes(values: &[MemoryInventoryClass]) -> String {
    if values.is_empty() {
        "none reported".to_owned()
    } else {
        values
            .iter()
            .map(|value| value.label())
            .collect::<Vec<_>>()
            .join(", ")
    }
}

fn inventory_lines(frame: &MemoryFrame, now_ns: i64) -> Vec<(String, bool)> {
    let group = frame.worker_group_id.map_or_else(
        || "local/coordinator".to_owned(),
        |id| format!("worker group {id}"),
    );
    let mut lines = vec![
        (
            format!(
                "Group: {group} · revision {} (latest whole frame)",
                frame.revision
            ),
            true,
        ),
        (
            format!(
                "Memory inventory — {} point · observed {}",
                frame.point.label(),
                age(frame.observed_at_ns, now_ns)
            ),
            true,
        ),
        (
            "Retained accounting and OS residency are separate; scopes are never summed here."
                .to_owned(),
            false,
        ),
        (
            format!(
                "Coverage present: {}",
                classes(&frame.coverage.classes_present)
            ),
            false,
        ),
        (
            format!(
                "Coverage absent (not claimed): {}",
                classes(&frame.coverage.classes_absent)
            ),
            false,
        ),
        (
            format!(
                "Workers observed: {} of {}",
                frame.coverage.workers_observed, frame.coverage.workers_expected
            ),
            false,
        ),
    ];
    if !frame.coverage.workers_unavailable.is_empty() {
        lines.push((
            format!(
                "Workers unavailable: {}",
                frame.coverage.workers_unavailable.join(", ")
            ),
            false,
        ));
    }
    if let Some(note) = &frame.coverage.residency_note {
        lines.push((note.clone(), false));
    }
    if frame.omitted_scopes > 0 {
        lines.push((
            format!(
                "+{} subject scopes omitted by the frame budget",
                frame.omitted_scopes
            ),
            false,
        ));
    }
    let has_omissions = frame.omitted_scopes > 0 || frame.subjects.iter().any(|subject| {
        matches!(&subject.retained, MemoryAvailability::Available(report) if report.omitted_components > 0)
    });
    if has_omissions {
        lines.push((frame.detail_artifact.as_ref().map_or_else(
            || "Full inventory artifact path unavailable".to_owned(),
            |path| format!("Full inventory artifact: {path} (producer target; write availability unverified)"),
        ), false));
    }
    for subject in &frame.subjects {
        lines.push((String::new(), false));
        lines.push((subject.subject.clone(), true));
        lines.push(("Retained structures (not RSS/PSS)".to_owned(), true));
        match &subject.retained {
            MemoryAvailability::Available(report) => retained_lines(&mut lines, report, now_ns),
            MemoryAvailability::Unsupported => {
                lines.push(("Retained inventory unsupported".to_owned(), false))
            }
            MemoryAvailability::Unavailable(reason) => {
                lines.push((format!("Retained inventory unavailable: {reason}"), false))
            }
        }
        lines.push(("OS residency (not retained accounting)".to_owned(), true));
        match &subject.os {
            None => lines.push((
                "No separate OS process sample for this scope".to_owned(),
                false,
            )),
            Some(MemoryAvailability::Unsupported) => lines.push((
                "OS residency unsupported on this platform".to_owned(),
                false,
            )),
            Some(MemoryAvailability::Unavailable(reason)) => {
                lines.push((format!("OS residency unavailable: {reason}"), false))
            }
            Some(MemoryAvailability::Available(sample)) => os_lines(&mut lines, sample, now_ns),
        }
    }
    lines
}

fn retained_lines(lines: &mut Vec<(String, bool)>, report: &RetainedMemoryReport, now_ns: i64) {
    lines.push((
        format!(
            "Retained census captured {}",
            age(report.captured_at_ns, now_ns)
        ),
        false,
    ));
    if report.overflowed {
        lines.push((
            "Counters overflowed; component figures may be incomplete".to_owned(),
            false,
        ));
    }
    for row in &report.components {
        lines.push((format!("Component: {}", row.name), true));
        lines.push((format!("Basis: {}", row.basis.label()), false));
        lines.push((
            format!(
                "Element size: {} B | Elements: {} | Capacity: {}",
                row.element_bytes, row.elements, row.capacity
            ),
            false,
        ));
        lines.push((
            format!(
                "Live: {} B | Accounted: {} B",
                row.live_bytes, row.accounted_bytes
            ),
            false,
        ));
    }
    if report.omitted_components > 0 {
        lines.push((
            format!(
                "+{} component rows omitted — total still covers them",
                report.omitted_components
            ),
            false,
        ));
    }
    let total = if report.overflowed {
        "Accounted total: overflowed — no sum shown".to_owned()
    } else {
        report.accounted_bytes.map_or_else(
            || "Accounted total: unavailable".to_owned(),
            |bytes| format!("Accounted total (this scope only): {bytes} B"),
        )
    };
    lines.push((total, false));
    lines.push((
        format!("Shared objects deduplicated: {}", report.shared_objects),
        false,
    ));
    if !report.allocator_overhead_included {
        lines.push((
            "Excludes allocator overhead, slack and fragmentation".to_owned(),
            false,
        ));
    }
    if !report.diagnostic_allocations_included {
        lines.push((
            "Excludes diagnostic collector allocations".to_owned(),
            false,
        ));
    }
    if report.untracked_owners.is_empty() {
        lines.push((
            "All instrumented owners tracked (not a whole-process census)".to_owned(),
            false,
        ));
    } else {
        lines.push((
            format!("Unknown ownership: {}", report.untracked_owners.join(", ")),
            false,
        ));
    }
}

fn os_lines(lines: &mut Vec<(String, bool)>, sample: &OsMemorySample, now_ns: i64) {
    lines.push((
        format!(
            "Scoped process memory — {} · sampled {}",
            sample.scope,
            age(sample.sampled_at_ns, now_ns)
        ),
        false,
    ));
    if !sample.is_complete {
        lines.push((
            format!(
                "Partial scan — totals unavailable: {}",
                sample
                    .scan_error
                    .as_deref()
                    .unwrap_or("incomplete membership or member read")
            ),
            false,
        ));
        return;
    }
    for (label, bytes) in [
        ("RSS", sample.rss_bytes),
        ("PSS", sample.pss_bytes),
        ("PSS anon", sample.pss_anon_bytes),
        ("PSS file", sample.pss_file_bytes),
        ("PSS shmem", sample.pss_shmem_bytes),
        ("Private clean", sample.private_clean_bytes),
        ("Private dirty", sample.private_dirty_bytes),
    ] {
        lines.push((
            format!(
                "{label}: {}",
                bytes.map_or_else(|| "unavailable".to_owned(), |value| format!("{value} B"))
            ),
            false,
        ));
    }
    if let Some(peak) = sample.peak_rss_bytes {
        lines.push((format!("Kernel peak RSS (VmHWM): {peak} B"), false));
    }
    lines.push((
        "RSS includes shared pages; PSS attributes their proportional share.".to_owned(),
        false,
    ));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::model::{
        MemoryCoverage, MemoryInventoryPoint, MemoryReport, RetainedBasis, RetainedComponentRow,
    };
    use ratatui::buffer::Buffer;

    fn frame() -> MemoryFrame {
        MemoryFrame {
            worker_group_id: None,
            revision: 1,
            point: MemoryInventoryPoint::Admission,
            observed_at_ns: 1_000_000_000,
            coverage: MemoryCoverage {
                classes_present: vec![MemoryInventoryClass::PlansArenas],
                classes_absent: vec![
                    MemoryInventoryClass::Pins,
                    MemoryInventoryClass::ActiveSinks,
                ],
                workers_expected: 2,
                workers_observed: 1,
                workers_unavailable: vec!["worker_1".to_owned()],
                residency_note: Some("engine process only; parent tree not sampled".to_owned()),
            },
            subjects: vec![MemoryReport {
                key: "root".to_owned(),
                subject: "Coordinator retained census".to_owned(),
                retained: MemoryAvailability::Available(RetainedMemoryReport {
                    captured_at_ns: 1_000_000_000,
                    components: [
                        RetainedBasis::InlineLayout,
                        RetainedBasis::RequestedCapacity,
                        RetainedBasis::TableCapacityLowerBound,
                        RetainedBasis::SharedVisibleLowerBound,
                    ]
                    .into_iter()
                    .enumerate()
                    .map(|(index, basis)| RetainedComponentRow {
                        name: format!("component_{index}"),
                        element_bytes: 8,
                        elements: 2,
                        capacity: 4,
                        live_bytes: 16,
                        accounted_bytes: 32,
                        basis,
                    })
                    .collect(),
                    omitted_components: 0,
                    accounted_bytes: Some(128),
                    untracked_owners: vec!["opaque_owner".to_owned()],
                    shared_objects: 3,
                    overflowed: false,
                    allocator_overhead_included: false,
                    diagnostic_allocations_included: false,
                }),
                os: Some(MemoryAvailability::Available(OsMemorySample {
                    scope: "process 42".to_owned(),
                    sampled_at_ns: 2_000_000_000,
                    rss_bytes: Some(4096),
                    pss_bytes: None,
                    peak_rss_bytes: Some(8192),
                    is_complete: true,
                    ..OsMemorySample::default()
                })),
            }],
            omitted_scopes: 0,
            detail_artifact: Some("memory_inventory_admission.json".to_owned()),
        }
    }

    fn rendered(frame: Option<MemoryFrame>) -> String {
        let area = Rect::new(0, 0, 160, 100);
        let mut buf = Buffer::empty(area);
        let mut panel = MemoryPanel::default();
        if let Some(frame) = frame {
            panel.on_memory_inventory(frame);
        }
        panel.draw(&mut Painter::new(&mut buf, area), area, 4_000_000_000);
        (0..area.height)
            .map(|y| {
                (0..area.width)
                    .map(|x| buf[(x, y)].symbol())
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn component_rows_keep_basis_capacity_unknowns_and_residency_separate() {
        let text = rendered(Some(frame()));
        for label in [
            "inline layout",
            "requested capacity",
            "table capacity lower bound",
            "shared visible lower bound",
            "Elements: 2",
            "Capacity: 4",
            "Live: 16 B",
            "Accounted: 32 B",
            "Unknown ownership: opaque_owner",
            "Excludes allocator overhead",
            "Excludes diagnostic collector allocations",
            "Retained structures (not RSS/PSS)",
            "OS residency (not retained accounting)",
            "RSS: 4096 B",
            "PSS: unavailable",
            "Kernel peak RSS (VmHWM): 8192 B",
            "observed 3.0s ago",
            "sampled 2.0s ago",
            "Coverage absent (not claimed): pins, active sinks",
            "Workers observed: 1 of 2",
            "Workers unavailable: worker_1",
            "engine process only; parent tree not sampled",
        ] {
            assert!(text.contains(label), "missing {label}: {text}");
        }
        assert!(!text.contains("peak PSS"));
        assert!(!text.contains("Combined total"));
    }

    #[test]
    fn omissions_and_overflow_are_explicit_without_a_fake_sum() {
        let mut value = frame();
        value.omitted_scopes = 2;
        if let MemoryAvailability::Available(report) = &mut value.subjects[0].retained {
            report.omitted_components = 7;
            report.overflowed = true;
            // Even an inconsistent producer must not make an overflowed total visible.
            report.accounted_bytes = Some(999);
        }
        let text = rendered(Some(value));
        assert!(text.contains("+2 subject scopes omitted"));
        assert!(text.contains("+7 component rows omitted"));
        assert!(text.contains("Full inventory artifact: memory_inventory_admission.json"));
        assert!(text.contains("overflowed — no sum shown"));
        assert!(!text.contains("999 B"));
    }

    #[test]
    fn partial_os_scan_never_displays_totals_and_missing_is_not_zero() {
        let mut value = frame();
        if let Some(MemoryAvailability::Available(sample)) = &mut value.subjects[0].os {
            sample.is_complete = false;
            sample.scan_error = Some("pid 42 exited".to_owned());
        }
        let text = rendered(Some(value.clone()));
        assert!(text.contains("Partial scan — totals unavailable: pid 42 exited"));
        assert!(!text.contains("RSS: 4096 B"));
        value.subjects[0].retained = MemoryAvailability::Unavailable("not collected".to_owned());
        value.subjects[0].os = Some(MemoryAvailability::Unsupported);
        let text = rendered(Some(value));
        assert!(text.contains("Retained inventory unavailable: not collected"));
        assert!(text.contains("OS residency unsupported"));
        assert!(!text.contains("0 B"));
    }

    #[test]
    fn empty_unknowns_scopes_and_future_clocks_remain_honest() {
        assert!(rendered(None).contains("no inventory received yet"));
        let mut value = frame();
        if let MemoryAvailability::Available(report) = &mut value.subjects[0].retained {
            report.untracked_owners.clear();
        }
        value.subjects[0].os = None;
        let text = rendered(Some(value));
        assert!(text.contains("All instrumented owners tracked"));
        assert!(text.contains("No separate OS process sample for this scope"));
        assert!(!text.contains("Full inventory artifact:"));
        assert_eq!(
            age(5_000_000_000, 4_000_000_000),
            "timestamp 1.0s ahead of display clock"
        );
    }

    #[test]
    fn groups_replace_independently_and_excess_reports_are_named() {
        let mut panel = MemoryPanel::default();
        panel.on_memory_inventory(frame());
        panel.on_memory_inventory(MemoryFrame {
            worker_group_id: Some(0),
            revision: 1,
            ..frame()
        });
        panel.on_memory_inventory(MemoryFrame {
            worker_group_id: Some(1),
            revision: 3,
            ..frame()
        });
        panel.on_memory_inventory(MemoryFrame {
            worker_group_id: Some(0),
            revision: 2,
            ..frame()
        });
        assert_eq!(panel.frames.len(), 3);
        assert_eq!(panel.frames[&None].revision, 1);
        assert_eq!(panel.frames[&Some(0)].revision, 2);
        assert_eq!(panel.frames[&Some(1)].revision, 3);
        for group in 2..u32::try_from(MAX_MEMORY_GROUPS).expect("small limit") {
            panel.on_memory_inventory(MemoryFrame {
                worker_group_id: Some(group),
                ..frame()
            });
        }
        assert_eq!(panel.frames.len(), MAX_MEMORY_GROUPS);
        assert_eq!(panel.dropped_reports, 1);
        let area = Rect::new(0, 0, 160, 5);
        let mut buf = Buffer::empty(area);
        panel.draw(&mut Painter::new(&mut buf, area), area, 4_000_000_000);
        let first: String = (0..area.width).map(|x| buf[(x, 0)].symbol()).collect();
        assert!(first.contains("reports omitted"));
    }

    #[test]
    fn memory_panel_ignores_stale_revisions_within_each_group() {
        let mut panel = MemoryPanel::default();
        for group in [None, Some(0), Some(1)] {
            panel.on_memory_inventory(MemoryFrame {
                worker_group_id: group,
                revision: 4,
                ..frame()
            });
            panel.on_memory_inventory(MemoryFrame {
                worker_group_id: group,
                revision: 2,
                ..frame()
            });
        }
        assert_eq!(panel.frames.len(), 3);
        assert!(panel.frames.values().all(|frame| frame.revision == 4));
        assert_eq!(panel.dropped_reports, 0);
        let repeated = MemoryFrame {
            worker_group_id: Some(0),
            revision: 4,
            observed_at_ns: 2_000_000_000,
            ..frame()
        };
        panel.on_memory_inventory(repeated.clone());
        assert_eq!(panel.frames[&Some(0)], repeated);
    }

    #[test]
    fn narrow_view_wraps_and_scroll_clamps_after_replacement() {
        let area = Rect::new(0, 0, 24, 5);
        let mut buf = Buffer::empty(area);
        let mut panel = MemoryPanel::default();
        panel.on_memory_inventory(frame());
        panel.scroll(0, isize::MAX);
        panel.draw(&mut Painter::new(&mut buf, area), area, 4_000_000_000);
        assert!(panel.scroll_y > 0 && panel.scroll_y < usize::MAX);
        panel.on_memory_inventory(MemoryFrame {
            subjects: vec![],
            ..frame()
        });
        panel.draw(&mut Painter::new(&mut buf, area), area, 4_000_000_000);
        assert!(panel.scroll_y < 100);
    }
}
