// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Terminal colors (rich): parsing, the named-color table,
//! downgrading between color systems, and SGR parameter generation.

use std::fmt;

use aiperf_core::cpython_compat::repr::{is_python_whitespace, python_repr_str};

use crate::rich::error::RichError;
use crate::rich::generated::color_names::ANSI_COLOR_NAMES;
use crate::rich::generated::palettes::{EIGHT_BIT_PALETTE, STANDARD_PALETTE};

/// The color capability of the output terminal (`rich.color.ColorSystem`
/// without the Windows legacy console variant).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ColorSystem {
    /// 16 standard ANSI colors.
    Standard,
    /// The 256-color palette.
    EightBit,
    /// 24-bit RGB.
    TrueColor,
}

/// The storage class of a [`Color`] (`rich.color.ColorType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ColorType {
    /// The terminal default color (`default`).
    Default,
    /// One of the 16 standard colors.
    Standard,
    /// A 256-color palette entry (16..=255).
    EightBit,
    /// An RGB triplet.
    TrueColor,
}

/// An RGB triplet (`rich.color_triplet.ColorTriplet`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ColorTriplet {
    /// Red component.
    pub red: u8,
    /// Green component.
    pub green: u8,
    /// Blue component.
    pub blue: u8,
}

impl ColorTriplet {
    /// Build a triplet.
    #[must_use]
    pub const fn new(red: u8, green: u8, blue: u8) -> Self {
        Self { red, green, blue }
    }

    fn from_tuple((red, green, blue): (u8, u8, u8)) -> Self {
        Self { red, green, blue }
    }
}

/// A terminal color (`rich.color.Color`). Equality includes the source
/// `name`, exactly like the Python named tuple.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Color {
    name: String,
    kind: ColorType,
    number: Option<u8>,
    triplet: Option<ColorTriplet>,
}

impl Color {
    /// Parse a color definition (`Color.parse`): `default`, a named color,
    /// `#rrggbb`, `color(N)`, or `rgb(r,g,b)`.
    pub fn parse(color: &str) -> Result<Self, RichError> {
        let original = color;
        let color = color.to_lowercase();
        let color = color.trim_matches(is_python_whitespace);
        if color == "default" {
            return Ok(Self {
                name: color.to_string(),
                kind: ColorType::Default,
                number: None,
                triplet: None,
            });
        }
        if let Ok(index) = ANSI_COLOR_NAMES.binary_search_by(|(name, _)| (*name).cmp(color)) {
            let number = ANSI_COLOR_NAMES[index].1;
            return Ok(Self {
                name: color.to_string(),
                kind: if number < 16 {
                    ColorType::Standard
                } else {
                    ColorType::EightBit
                },
                number: Some(number),
                triplet: None,
            });
        }
        let invalid = || {
            RichError::ColorParse(format!(
                "{} is not a valid color",
                python_repr_str(original)
            ))
        };
        if let Some(hex) = color.strip_prefix('#') {
            if hex.len() == 6 && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                let component = |range: std::ops::Range<usize>| {
                    u8::from_str_radix(&hex[range], 16).map_err(|_| invalid())
                };
                let triplet =
                    ColorTriplet::new(component(0..2)?, component(2..4)?, component(4..6)?);
                return Ok(Self {
                    name: color.to_string(),
                    kind: ColorType::TrueColor,
                    number: None,
                    triplet: Some(triplet),
                });
            }
            return Err(invalid());
        }
        if let Some(inner) = color
            .strip_prefix("color(")
            .and_then(|rest| rest.strip_suffix(')'))
        {
            if (1..=3).contains(&inner.len()) && inner.bytes().all(|b| b.is_ascii_digit()) {
                let number: u16 = inner.parse().map_err(|_| invalid())?;
                if number > 255 {
                    return Err(RichError::ColorParse(format!(
                        "color number must be <= 255 in {}",
                        python_repr_str(color)
                    )));
                }
                let number = number as u8;
                return Ok(Self {
                    name: color.to_string(),
                    kind: if number < 16 {
                        ColorType::Standard
                    } else {
                        ColorType::EightBit
                    },
                    number: Some(number),
                    triplet: None,
                });
            }
            return Err(invalid());
        }
        if let Some(inner) = color
            .strip_prefix("rgb(")
            .and_then(|rest| rest.strip_suffix(')'))
        {
            // `[\d\s,]+`: digits, whitespace, and commas only.
            if inner.is_empty()
                || !inner
                    .chars()
                    .all(|c| c == ',' || c.is_ascii_digit() || is_python_whitespace(c))
            {
                return Err(invalid());
            }
            let components: Vec<&str> = inner.split(',').collect();
            if components.len() != 3 {
                return Err(RichError::ColorParse(format!(
                    "expected three components in {}",
                    python_repr_str(original)
                )));
            }
            let mut values = [0u32; 3];
            for (slot, component) in values.iter_mut().zip(&components) {
                // `int(" 12 ")` tolerates surrounding whitespace but not inner gaps.
                let trimmed = component.trim_matches(is_python_whitespace);
                if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(RichError::ColorParse(format!(
                        "invalid literal for int() in {}",
                        python_repr_str(original)
                    )));
                }
                *slot = trimmed.parse::<u32>().unwrap_or(u32::MAX);
            }
            if values.iter().any(|value| *value > 255) {
                return Err(RichError::ColorParse(format!(
                    "color components must be <= 255 in {}",
                    python_repr_str(original)
                )));
            }
            let triplet = ColorTriplet::new(values[0] as u8, values[1] as u8, values[2] as u8);
            return Ok(Self {
                name: color.to_string(),
                kind: ColorType::TrueColor,
                number: None,
                triplet: Some(triplet),
            });
        }
        Err(invalid())
    }

    /// The color's source name (the lower-cased parse input).
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The storage class.
    #[must_use]
    pub fn kind(&self) -> ColorType {
        self.kind
    }

    /// The palette number for standard and 8-bit colors.
    #[must_use]
    pub fn number(&self) -> Option<u8> {
        self.number
    }

    /// The RGB triplet for truecolor colors.
    #[must_use]
    pub fn triplet(&self) -> Option<ColorTriplet> {
        self.triplet
    }

    /// The native color system (`Color.system`); default maps to standard.
    fn system(&self) -> ColorSystem {
        match self.kind {
            ColorType::Default | ColorType::Standard => ColorSystem::Standard,
            ColorType::EightBit => ColorSystem::EightBit,
            ColorType::TrueColor => ColorSystem::TrueColor,
        }
    }

    /// Downgrade to a color system with fewer colors (`Color.downgrade`).
    #[must_use]
    pub fn downgrade(&self, system: ColorSystem) -> Self {
        let same_kind = matches!(
            (self.kind, system),
            (ColorType::Standard, ColorSystem::Standard)
                | (ColorType::EightBit, ColorSystem::EightBit)
                | (ColorType::TrueColor, ColorSystem::TrueColor)
        );
        if self.kind == ColorType::Default || same_kind {
            return self.clone();
        }
        if system == ColorSystem::EightBit && self.system() == ColorSystem::TrueColor {
            let Some(triplet) = self.triplet else {
                return self.clone();
            };
            let (_h, lightness, saturation) = rgb_to_hls(
                f64::from(triplet.red) / 255.0,
                f64::from(triplet.green) / 255.0,
                f64::from(triplet.blue) / 255.0,
            );
            if saturation < 0.15 {
                let gray = (lightness * 25.0).round_ties_even() as i64;
                let number = match gray {
                    0 => 16,
                    25 => 231,
                    _ => 231 + gray,
                };
                return self.with_number(ColorType::EightBit, number as u8);
            }
            let six = |component: u8| -> f64 {
                let value = f64::from(component);
                if value < 95.0 {
                    value / 95.0
                } else {
                    1.0 + (value - 95.0) / 40.0
                }
            };
            let number = 16.0
                + 36.0 * six(triplet.red).round_ties_even()
                + 6.0 * six(triplet.green).round_ties_even()
                + six(triplet.blue).round_ties_even();
            return self.with_number(ColorType::EightBit, number as u8);
        }
        if system == ColorSystem::Standard {
            let triplet = match self.system() {
                ColorSystem::TrueColor => self.triplet,
                _ => self
                    .number
                    .map(|number| ColorTriplet::from_tuple(EIGHT_BIT_PALETTE[number as usize])),
            };
            let Some(triplet) = triplet else {
                return self.clone();
            };
            return self.with_number(ColorType::Standard, standard_palette_match(triplet));
        }
        self.clone()
    }

    fn with_number(&self, kind: ColorType, number: u8) -> Self {
        Self {
            name: self.name.clone(),
            kind,
            number: Some(number),
            triplet: None,
        }
    }

    /// SGR parameters for this color (`Color.get_ansi_codes`).
    #[must_use]
    pub fn ansi_codes(&self, foreground: bool) -> Vec<String> {
        match self.kind {
            ColorType::Default => vec![if foreground { "39" } else { "49" }.to_string()],
            ColorType::Standard => {
                let number = u32::from(self.number.unwrap_or(0));
                let (fore, back) = if number < 8 { (30, 40) } else { (82, 92) };
                vec![(if foreground { fore } else { back } + number).to_string()]
            }
            ColorType::EightBit => vec![
                if foreground { "38" } else { "48" }.to_string(),
                "5".to_string(),
                self.number.unwrap_or(0).to_string(),
            ],
            ColorType::TrueColor => {
                let triplet = self.triplet.unwrap_or(ColorTriplet::new(0, 0, 0));
                vec![
                    if foreground { "38" } else { "48" }.to_string(),
                    "2".to_string(),
                    triplet.red.to_string(),
                    triplet.green.to_string(),
                    triplet.blue.to_string(),
                ]
            }
        }
    }
}

impl fmt::Display for Color {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.name)
    }
}

/// `Palette.match` over `STANDARD_PALETTE`: the first index with the
/// smallest weighted ("redmean") distance.
fn standard_palette_match(color: ColorTriplet) -> u8 {
    let (red1, green1, blue1) = (
        i64::from(color.red),
        i64::from(color.green),
        i64::from(color.blue),
    );
    let mut best_index = 0usize;
    let mut best_distance = f64::INFINITY;
    for (index, (red2, green2, blue2)) in STANDARD_PALETTE.iter().enumerate() {
        let (red2, green2, blue2) = (i64::from(*red2), i64::from(*green2), i64::from(*blue2));
        let red_mean = (red1 + red2).div_euclid(2);
        let red = red1 - red2;
        let green = green1 - green2;
        let blue = blue1 - blue2;
        let distance = ((((512 + red_mean) * red * red) >> 8)
            + 4 * green * green
            + (((767 - red_mean) * blue * blue) >> 8)) as f64;
        let distance = distance.sqrt();
        if distance < best_distance {
            best_distance = distance;
            best_index = index;
        }
    }
    best_index as u8
}

/// CPython's `colorsys.rgb_to_hls`.
fn rgb_to_hls(r: f64, g: f64, b: f64) -> (f64, f64, f64) {
    let maxc = r.max(g).max(b);
    let minc = r.min(g).min(b);
    let sumc = maxc + minc;
    let rangec = maxc - minc;
    let l = sumc / 2.0;
    if minc == maxc {
        return (0.0, l, 0.0);
    }
    let s = if l <= 0.5 {
        rangec / sumc
    } else {
        rangec / (2.0 - maxc - minc)
    };
    let rc = (maxc - r) / rangec;
    let gc = (maxc - g) / rangec;
    let bc = (maxc - b) / rangec;
    let h = if r == maxc {
        bc - gc
    } else if g == maxc {
        2.0 + rc - bc
    } else {
        4.0 + gc - rc
    };
    let h = (h / 6.0).rem_euclid(1.0);
    (h, l, s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_named_hex_number_and_rgb() {
        assert_eq!(Color::parse("Red").unwrap().ansi_codes(true), ["31"]);
        assert_eq!(
            Color::parse("bright_red").unwrap().ansi_codes(false),
            ["101"]
        );
        assert_eq!(
            Color::parse("grey50").unwrap().ansi_codes(true),
            ["38", "5", "244"]
        );
        assert_eq!(
            Color::parse("#FF8000").unwrap().ansi_codes(true),
            ["38", "2", "255", "128", "0"]
        );
        assert_eq!(
            Color::parse("color(9)").unwrap().kind(),
            ColorType::Standard
        );
        assert!(Color::parse("color(256)").is_err());
        assert_eq!(
            Color::parse("rgb(1, 2,3)").unwrap().triplet(),
            Some(ColorTriplet::new(1, 2, 3))
        );
        assert!(Color::parse("nope").is_err());
    }

    #[test]
    fn downgrades_like_rich() {
        // Oracle: Color.parse(x).downgrade(sys).get_ansi_codes()
        let standard = |c: &str| {
            Color::parse(c)
                .unwrap()
                .downgrade(ColorSystem::Standard)
                .ansi_codes(true)
        };
        let eight = |c: &str| {
            Color::parse(c)
                .unwrap()
                .downgrade(ColorSystem::EightBit)
                .ansi_codes(true)
        };
        assert_eq!(standard("#ff8000"), ["91"]);
        assert_eq!(standard("grey50"), ["37"]);
        assert_eq!(eight("#ff8000"), ["38", "5", "208"]);
        assert_eq!(eight("#808080"), ["38", "5", "244"]);
        assert_eq!(eight("#000000"), ["38", "5", "16"]);
    }
}
