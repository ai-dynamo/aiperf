// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Textual `ScrollBarRender`: eighth-block thumb ends over a track.

use ratatui::layout::Rect;

use crate::tui::style::{BACKGROUND, FOREGROUND, LOG_TEXT, PANEL, PRIMARY, Rgb, TextStyle};
use crate::tui::text::{Painter, Span};

/// Scrollbar colors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Palette {
    /// Thumb color.
    pub thumb: Rgb,
    /// Track background.
    pub track: Rgb,
    /// Foreground painted on track cells (`None` leaves it unset).
    pub track_fg: Option<Rgb>,
}

/// The log viewer's CSS: `$primary` thumb on `$panel`.
pub const LOG_VIEWER: Palette = Palette {
    thumb: PRIMARY,
    track: PANEL,
    // Track cells inherit the log viewer's `$text` color.
    track_fg: Some(LOG_TEXT),
};

/// Textual's default scrollbar, used by `DataTable`.
pub const DEFAULT: Palette = Palette {
    thumb: (0x32, 0x4d, 0x03),
    track: (0x06, 0x06, 0x06),
    track_fg: Some(FOREGROUND),
};

/// Vertical scrollbar: `palette`'s thumb over its track.
pub fn vertical(
    p: &mut Painter<'_>,
    palette: Palette,
    gutter: Rect,
    virtual_size: usize,
    window: usize,
    position: usize,
) {
    const BARS: [&str; 8] = ["▁", "▂", "▃", "▄", "▅", "▆", "▇", " "];
    let size = usize::from(gutter.height);
    let thickness = usize::from(gutter.width);
    // A stable gutter with nothing to scroll shows the widget background.
    if window == 0 || size == 0 || virtual_size <= window {
        return;
    }
    let back = TextStyle {
        fg: palette.track_fg,
        ..TextStyle::NONE.on(palette.track)
    };
    for y in gutter.top()..gutter.bottom() {
        p.spans(
            gutter.x,
            y,
            &[Span::new(" ".repeat(thickness), back)],
            None,
            palette.track,
            palette.track,
        );
    }
    #[allow(clippy::cast_precision_loss)]
    let (size_f, virtual_f, window_f) = (size as f64, virtual_size as f64, window as f64);
    let bar_ratio = virtual_f / size_f;
    let thumb = (window_f / bar_ratio).max(1.0);
    #[allow(clippy::cast_precision_loss)]
    let pos_ratio = position as f64 / (virtual_f - window_f);
    let pos = (size_f - thumb) * pos_ratio;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let start = (pos * 8.0) as usize;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let end = start + (thumb * 8.0).ceil() as usize;
    let (start_index, start_bar) = (start / 8, start % 8);
    let (end_index, end_bar) = (end / 8, end % 8);
    let thumb_style = TextStyle {
        fg: Some(palette.thumb),
        reverse: Some(true),
        ..TextStyle::NONE
    };
    for i in start_index..end_index.min(size) {
        let y = gutter.y + u16::try_from(i).unwrap_or(0);
        p.spans(
            gutter.x,
            y,
            &[Span::new(" ".repeat(thickness), thumb_style)],
            None,
            BACKGROUND,
            BACKGROUND,
        );
    }
    if start_index < size && BARS[7 - start_bar] != " " {
        let y = gutter.y + u16::try_from(start_index).unwrap_or(0);
        let glyph = BARS[7 - start_bar].repeat(thickness);
        p.spans(
            gutter.x,
            y,
            &[Span::new(glyph, TextStyle::fg(palette.thumb))],
            None,
            palette.track,
            palette.track,
        );
    }
    if end_index < size && BARS[7 - end_bar] != " " {
        let y = gutter.y + u16::try_from(end_index).unwrap_or(0);
        let glyph = BARS[7 - end_bar].repeat(thickness);
        let style = TextStyle {
            fg: Some(palette.thumb),
            reverse: Some(true),
            ..TextStyle::NONE
        };
        p.spans(
            gutter.x,
            y,
            &[Span::new(glyph, style)],
            None,
            palette.track,
            palette.track,
        );
    }
}

/// Horizontal scrollbar.
pub fn horizontal(
    p: &mut Painter<'_>,
    palette: Palette,
    bar: Rect,
    virtual_size: usize,
    window: usize,
    position: usize,
) {
    const BARS: [&str; 8] = ["▉", "▊", "▋", "▌", "▍", "▎", "▏", " "];
    let size = usize::from(bar.width);
    p.fill(bar, palette.track_fg, palette.track);
    if window == 0 || size == 0 || virtual_size <= window {
        return;
    }
    #[allow(clippy::cast_precision_loss)]
    let (size_f, virtual_f, window_f) = (size as f64, virtual_size as f64, window as f64);
    let thumb = (window_f / (virtual_f / size_f)).max(1.0);
    #[allow(clippy::cast_precision_loss)]
    let pos = (size_f - thumb) * (position as f64 / (virtual_f - window_f));
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let start = (pos * 8.0) as usize;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let end = start + (thumb * 8.0).ceil() as usize;
    let (start_index, start_bar) = (start / 8, start % 8);
    let (end_index, end_bar) = (end / 8, end % 8);
    let thumb_style = TextStyle {
        fg: Some(palette.thumb),
        reverse: Some(true),
        ..TextStyle::NONE
    };
    for i in start_index..end_index.min(size) {
        let x = bar.x + u16::try_from(i).unwrap_or(0);
        p.spans(
            x,
            bar.y,
            &[Span::new(" ", thumb_style)],
            None,
            BACKGROUND,
            BACKGROUND,
        );
    }
    if start_index < size && BARS[7 - start_bar] != " " {
        let x = bar.x + u16::try_from(start_index).unwrap_or(0);
        let style = TextStyle {
            fg: Some(palette.thumb),
            reverse: Some(true),
            ..TextStyle::NONE
        };
        p.spans(
            x,
            bar.y,
            &[Span::new(BARS[7 - start_bar], style)],
            None,
            palette.track,
            palette.track,
        );
    }
    if end_index < size && BARS[7 - end_bar] != " " {
        let x = bar.x + u16::try_from(end_index).unwrap_or(0);
        p.spans(
            x,
            bar.y,
            &[Span::new(BARS[7 - end_bar], TextStyle::fg(palette.thumb))],
            None,
            palette.track,
            palette.track,
        );
    }
}
