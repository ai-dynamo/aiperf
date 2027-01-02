// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Terminal input translation: keys, wheel scrolling, and double-click maximize.

use crossterm::event::{
    KeyCode, KeyEvent, KeyEventKind, KeyModifiers, MouseButton, MouseEvent, MouseEventKind,
};

use crate::tui::keymap::Key;

/// Textual's double-click chain window.
const DOUBLE_CLICK_SECONDS: f64 = 0.5;
/// Lines scrolled per wheel notch.
pub const WHEEL_LINES: isize = 3;

/// Map a crossterm key press to a dashboard key.
#[must_use]
pub fn key(event: KeyEvent) -> Option<Key> {
    if event.kind == KeyEventKind::Release {
        return None;
    }
    let ctrl = event.modifiers.contains(KeyModifiers::CONTROL);
    match event.code {
        KeyCode::Char('c') if ctrl => Some(Key::CtrlC),
        KeyCode::Char('s') if ctrl => Some(Key::CtrlS),
        KeyCode::Char(c) if !ctrl && !event.modifiers.contains(KeyModifiers::ALT) => {
            Some(Key::Char(c))
        }
        KeyCode::Esc => Some(Key::Escape),
        KeyCode::Tab => Some(Key::Tab),
        _ => None,
    }
}

/// What a mouse event asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MouseIntent {
    /// Scroll at a position (negative is left/up).
    Scroll {
        /// Column.
        x: u16,
        /// Row.
        y: u16,
        /// Columns.
        dx: isize,
        /// Lines.
        dy: isize,
    },
    /// A left click at a position.
    Click {
        /// Column.
        x: u16,
        /// Row.
        y: u16,
        /// Whether it completes a double click on the same cell.
        is_chained: bool,
    },
}

/// Tracks click chains to recognize double clicks.
#[derive(Debug, Default)]
pub struct ClickTracker {
    last: Option<(u16, u16, f64)>,
}

impl ClickTracker {
    /// Translate a mouse event observed at monotonic time `mono`.
    pub fn intent(&mut self, event: MouseEvent, mono: f64) -> Option<MouseIntent> {
        let (x, y) = (event.column, event.row);
        match event.kind {
            MouseEventKind::ScrollUp
            | MouseEventKind::ScrollDown
            | MouseEventKind::ScrollLeft
            | MouseEventKind::ScrollRight => {
                let sign = match event.kind {
                    MouseEventKind::ScrollUp | MouseEventKind::ScrollLeft => -1,
                    _ => 1,
                };
                // Shift+wheel scrolls sideways, as in Textual.
                let horizontal = matches!(
                    event.kind,
                    MouseEventKind::ScrollLeft | MouseEventKind::ScrollRight
                ) || event.modifiers.contains(KeyModifiers::SHIFT);
                let lines = sign * WHEEL_LINES;
                Some(if horizontal {
                    MouseIntent::Scroll {
                        x,
                        y,
                        dx: lines,
                        dy: 0,
                    }
                } else {
                    MouseIntent::Scroll {
                        x,
                        y,
                        dx: 0,
                        dy: lines,
                    }
                })
            }
            MouseEventKind::Down(MouseButton::Left) => {
                let is_double = self.last.is_some_and(|(lx, ly, t)| {
                    lx == x && ly == y && mono - t <= DOUBLE_CLICK_SECONDS
                });
                self.last = if is_double { None } else { Some((x, y, mono)) };
                Some(MouseIntent::Click {
                    x,
                    y,
                    is_chained: is_double,
                })
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crossterm::event::KeyEventState;

    fn press(code: KeyCode, modifiers: KeyModifiers) -> KeyEvent {
        KeyEvent {
            code,
            modifiers,
            kind: KeyEventKind::Press,
            state: KeyEventState::NONE,
        }
    }

    #[test]
    fn keys_map_to_bindings() {
        assert_eq!(
            key(press(KeyCode::Char('c'), KeyModifiers::CONTROL)),
            Some(Key::CtrlC)
        );
        assert_eq!(
            key(press(KeyCode::Char('c'), KeyModifiers::NONE)),
            Some(Key::Char('c'))
        );
        assert_eq!(
            key(press(KeyCode::Esc, KeyModifiers::NONE)),
            Some(Key::Escape)
        );
        assert_eq!(key(press(KeyCode::Tab, KeyModifiers::NONE)), Some(Key::Tab));
    }

    #[test]
    fn double_click_needs_same_cell_within_window() {
        let mut tracker = ClickTracker::default();
        let click = |x, y| MouseEvent {
            kind: MouseEventKind::Down(MouseButton::Left),
            column: x,
            row: y,
            modifiers: KeyModifiers::NONE,
        };
        let single = |x, y| {
            Some(MouseIntent::Click {
                x,
                y,
                is_chained: false,
            })
        };
        assert_eq!(tracker.intent(click(3, 4), 1.0), single(3, 4));
        assert_eq!(
            tracker.intent(click(3, 4), 1.2),
            Some(MouseIntent::Click {
                x: 3,
                y: 4,
                is_chained: true
            })
        );
        assert_eq!(tracker.intent(click(3, 4), 2.0), single(3, 4));
        assert_eq!(tracker.intent(click(3, 4), 2.9), single(3, 4));
        assert_eq!(tracker.intent(click(5, 4), 3.0), single(5, 4));
    }
}
