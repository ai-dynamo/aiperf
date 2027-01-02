// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Width ranges of renderables (rich).

use crate::rich::console::{Console, ConsoleOptions};
use crate::rich::error::RichError;
use crate::rich::renderable::Renderable;

/// The minimum and maximum cells a renderable needs (`Measurement`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Measurement {
    /// Minimum width.
    pub minimum: i64,
    /// Maximum width.
    pub maximum: i64,
}

impl Measurement {
    /// Build a measurement.
    #[must_use]
    pub const fn new(minimum: i64, maximum: i64) -> Self {
        Self { minimum, maximum }
    }

    /// Clamp into `0 <= minimum <= maximum` (`Measurement.normalize`).
    #[must_use]
    pub fn normalize(self) -> Self {
        let minimum = self.minimum.max(0).min(self.maximum);
        Self::new(minimum.max(0), minimum.max(self.maximum).max(0))
    }

    /// Cap both bounds (`Measurement.with_maximum`).
    #[must_use]
    pub fn with_maximum(self, width: i64) -> Self {
        Self::new(self.minimum.min(width), self.maximum.min(width))
    }

    /// Raise both bounds (`Measurement.with_minimum`).
    #[must_use]
    pub fn with_minimum(self, width: i64) -> Self {
        let width = width.max(0);
        Self::new(self.minimum.max(width), self.maximum.max(width))
    }

    /// Apply optional bounds (`Measurement.clamp`).
    #[must_use]
    pub fn clamp(self, min_width: Option<i64>, max_width: Option<i64>) -> Self {
        let mut measurement = self;
        if let Some(min_width) = min_width {
            measurement = measurement.with_minimum(min_width);
        }
        if let Some(max_width) = max_width {
            measurement = measurement.with_maximum(max_width);
        }
        measurement
    }

    /// Measure a renderable under `options` (`Measurement.get`).
    pub fn get(
        console: &Console,
        options: &ConsoleOptions,
        renderable: &dyn Renderable,
    ) -> Result<Self, RichError> {
        let max_width = options.max_width;
        if max_width < 1 {
            return Ok(Self::new(0, 0));
        }
        match renderable.measure(console, options)? {
            Some(measurement) => {
                let render_width = measurement.normalize().with_maximum(max_width);
                if render_width.maximum < 1 {
                    return Ok(Self::new(0, 0));
                }
                Ok(render_width.normalize())
            }
            None => Ok(Self::new(0, max_width)),
        }
    }
}

/// The combined range of several renderables (`measure_renderables`): the
/// largest minimum and the largest maximum.
pub fn measure_renderables(
    console: &Console,
    options: &ConsoleOptions,
    renderables: &[&dyn Renderable],
) -> Result<Measurement, RichError> {
    if renderables.is_empty() {
        return Ok(Measurement::new(0, 0));
    }
    let mut minimum = i64::MIN;
    let mut maximum = i64::MIN;
    for renderable in renderables {
        let measurement = Measurement::get(console, options, *renderable)?;
        minimum = minimum.max(measurement.minimum);
        maximum = maximum.max(measurement.maximum);
    }
    Ok(Measurement::new(minimum, maximum))
}
