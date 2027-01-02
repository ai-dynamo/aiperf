// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A sequence of renderables rendered one after another
//! (`rich.console.Group`).

use crate::rich::console::{Console, ConsoleOptions};
use crate::rich::error::RichError;
use crate::rich::measure::{Measurement, measure_renderables};
use crate::rich::renderable::Renderable;
use crate::rich::segment::Segment;

/// Render several renderables in order (`rich.console.Group`).
#[derive(Default)]
pub struct Group {
    /// The children.
    pub renderables: Vec<Box<dyn Renderable>>,
    /// Measure as the children (true) or as the full width (false).
    pub fit: bool,
}

impl Group {
    /// A fitting group.
    #[must_use]
    pub fn new(renderables: Vec<Box<dyn Renderable>>) -> Self {
        Self {
            renderables,
            fit: true,
        }
    }
}

impl std::fmt::Debug for Group {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Group")
            .field("renderables", &self.renderables.len())
            .field("fit", &self.fit)
            .finish()
    }
}

impl Renderable for Group {
    fn render(
        &self,
        console: &Console,
        options: &ConsoleOptions,
    ) -> Result<Vec<Segment>, RichError> {
        let child_options = options.reset_height();
        let mut out = Vec::new();
        for renderable in &self.renderables {
            out.extend(console.render(renderable.as_ref(), &child_options)?);
        }
        Ok(out)
    }

    fn measure(
        &self,
        console: &Console,
        options: &ConsoleOptions,
    ) -> Result<Option<Measurement>, RichError> {
        if self.fit {
            let children: Vec<&dyn Renderable> =
                self.renderables.iter().map(AsRef::as_ref).collect();
            Ok(Some(measure_renderables(console, options, &children)?))
        } else {
            Ok(Some(Measurement::new(options.max_width, options.max_width)))
        }
    }
}
