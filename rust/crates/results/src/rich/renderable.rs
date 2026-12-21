// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The console render protocol (`__rich_console__` / `__rich_measure__`).

use crate::rich::console::{Console, ConsoleOptions, RenderStrOptions};
use crate::rich::error::RichError;
use crate::rich::measure::Measurement;
use crate::rich::segment::Segment;
use crate::rich::text::Text;

/// How [`Console::print`] collects an object (`Console._collect_renderables`):
/// strings and texts are joined with `sep`; everything else renders alone.
#[derive(Debug, Clone, Copy)]
pub enum PrintKind<'a> {
    /// A markup string, rendered through `Console.render_str`.
    Str(&'a str),
    /// A [`Text`] instance.
    Text(&'a Text),
    /// Any other renderable.
    Renderable,
}

/// Something the console can render (`ConsoleRenderable`).
///
/// Implementations yield finished segments. A renderable that contains
/// other renderables renders them through [`Console::render`] (which applies
/// Rich's `max_width < 1` guard) with the options Rich would pass.
pub trait Renderable {
    /// Render to segments (`__rich_console__`).
    fn render(
        &self,
        console: &Console,
        options: &ConsoleOptions,
    ) -> Result<Vec<Segment>, RichError>;

    /// The raw width range (`__rich_measure__`), or `None` when the type has
    /// no measure method (Rich then assumes `(0, max_width)`).
    fn measure(
        &self,
        _console: &Console,
        _options: &ConsoleOptions,
    ) -> Result<Option<Measurement>, RichError> {
        Ok(None)
    }

    /// How `Console.print` collects this object.
    fn print_kind(&self) -> PrintKind<'_> {
        PrintKind::Renderable
    }
}

/// A markup string renders like Rich renders a `str`: through
/// `render_str(highlight=options.highlight, markup=options.markup)`.
impl Renderable for str {
    fn render(
        &self,
        console: &Console,
        options: &ConsoleOptions,
    ) -> Result<Vec<Segment>, RichError> {
        let text = console.render_str(
            self,
            &RenderStrOptions {
                highlight: options.highlight,
                markup: options.markup,
                ..RenderStrOptions::default()
            },
        )?;
        text.render(console, options)
    }

    fn measure(
        &self,
        console: &Console,
        options: &ConsoleOptions,
    ) -> Result<Option<Measurement>, RichError> {
        let text = console.render_str(
            self,
            &RenderStrOptions {
                highlight: Some(false),
                markup: options.markup,
                ..RenderStrOptions::default()
            },
        )?;
        Ok(Some(text.measurement()))
    }

    fn print_kind(&self) -> PrintKind<'_> {
        PrintKind::Str(self)
    }
}

impl Renderable for String {
    fn render(
        &self,
        console: &Console,
        options: &ConsoleOptions,
    ) -> Result<Vec<Segment>, RichError> {
        self.as_str().render(console, options)
    }

    fn measure(
        &self,
        console: &Console,
        options: &ConsoleOptions,
    ) -> Result<Option<Measurement>, RichError> {
        self.as_str().measure(console, options)
    }

    fn print_kind(&self) -> PrintKind<'_> {
        PrintKind::Str(self)
    }
}

impl<T: Renderable + ?Sized> Renderable for &T {
    fn render(
        &self,
        console: &Console,
        options: &ConsoleOptions,
    ) -> Result<Vec<Segment>, RichError> {
        (**self).render(console, options)
    }

    fn measure(
        &self,
        console: &Console,
        options: &ConsoleOptions,
    ) -> Result<Option<Measurement>, RichError> {
        (**self).measure(console, options)
    }

    fn print_kind(&self) -> PrintKind<'_> {
        (**self).print_kind()
    }
}

impl<T: Renderable + ?Sized> Renderable for Box<T> {
    fn render(
        &self,
        console: &Console,
        options: &ConsoleOptions,
    ) -> Result<Vec<Segment>, RichError> {
        (**self).render(console, options)
    }

    fn measure(
        &self,
        console: &Console,
        options: &ConsoleOptions,
    ) -> Result<Option<Measurement>, RichError> {
        (**self).measure(console, options)
    }

    fn print_kind(&self) -> PrintKind<'_> {
        (**self).print_kind()
    }
}

/// A renderable that emits `count` newlines (`rich.console.NewLine`).
#[derive(Debug, Clone, Copy)]
pub struct NewLine(pub usize);

impl Renderable for NewLine {
    fn render(
        &self,
        _console: &Console,
        _options: &ConsoleOptions,
    ) -> Result<Vec<Segment>, RichError> {
        Ok(vec![Segment::plain("\n".repeat(self.0))])
    }
}
