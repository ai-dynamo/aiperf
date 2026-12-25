// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Unit vocabulary and conversion rules for metric specs.

use std::fmt::{Display, Formatter, Result as FmtResult};

use serde::Serialize;

/// Shape of values emitted by a metric.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MetricValueType {
    /// A scalar floating-point value.
    Float,
    /// A scalar integer value.
    Int,
    /// A list of floating-point values per record.
    FloatList,
    /// A list of integer values per record.
    IntList,
}

/// Units used by the metrics catalog.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Unit {
    /// Unitless scalar.
    Count,
    /// Request count.
    Request,
    /// Token count.
    Token,
    /// Error count. Distinct from `Count` so a scraped `_errors`/`_error_count`
    /// series reports the same unit Python does (`GenericMetricUnit.ERRORS`).
    Error,
    /// KV-cache block count (`GenericMetricUnit.BLOCKS`).
    Block,
    /// Byte count.
    Byte,
    /// Kibibyte count.
    Kilobyte,
    /// Mebibyte count.
    Megabyte,
    /// Gibibyte count.
    Gigabyte,
    /// Tebibyte count.
    Terabyte,
    /// Nanoseconds.
    Nanosecond,
    /// Microseconds.
    Microsecond,
    /// Milliseconds.
    Millisecond,
    /// Seconds.
    Second,
    /// Percentage.
    Percent,
    /// Ratio.
    Ratio,
    /// Requests per second.
    RequestsPerSecond,
    /// Tokens per second.
    TokensPerSecond,
    /// Tokens per second per user.
    TokensPerSecondPerUser,
    /// Images per second.
    ImagesPerSecond,
    /// Images per second per user (concurrent request).
    ImagesPerSecondPerUser,
    /// Milliseconds per image.
    MillisecondsPerImage,
    /// Videos per second.
    VideosPerSecond,
    /// Milliseconds per video.
    MillisecondsPerVideo,
    /// Tokens per joule.
    TokensPerJoule,
    /// Joules per user.
    JoulesPerUser,
    /// Joule-seconds (energy-delay product).
    JouleSecond,
    /// Requests per second per watt.
    RequestsPerSecondPerWatt,
    /// Tokens per second per watt.
    TokensPerSecondPerWatt,
    /// Goodput (good requests per second) per watt.
    GoodputPerWatt,
    /// Millijoules per token.
    MillijoulesPerToken,
    /// Joules per request.
    JoulesPerRequest,
    /// Bytes per second.
    BytesPerSecond,
    /// Mebibytes per second.
    MegabytesPerSecond,
    /// Gibibytes per second.
    GigabytesPerSecond,
    /// Watts.
    Watt,
    /// Milliwatts.
    Milliwatt,
    /// Joules.
    Joule,
    /// Millijoules.
    Millijoule,
    /// Megajoules.
    Megajoule,
    /// Hertz.
    Hertz,
    /// Megahertz.
    Megahertz,
    /// Gigahertz.
    Gigahertz,
    /// Celsius.
    Celsius,
    /// Kelvin.
    Kelvin,
    /// Fahrenheit.
    Fahrenheit,
    /// Images.
    Image,
    /// Frames.
    Frame,
    /// Videos.
    Video,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Family {
    Count,
    Ratio,
    Size,
    Time,
    Composite,
    Power,
    Energy,
    Frequency,
    Temperature,
    /// Byte-throughput units, which scale against bytes per second.
    ByteRate,
}

impl Unit {
    /// Converts `value` in `self` units into `target` units.
    pub fn convert_value(self, value: f64, target: Unit) -> Result<f64, UnitConversionError> {
        if self == target {
            return Ok(value);
        }
        let source_family = self.family();
        let target_family = target.family();
        if source_family != target_family {
            return Err(UnitConversionError {
                source: self,
                target,
            });
        }
        match source_family {
            Family::Count | Family::Ratio => Err(UnitConversionError {
                source: self,
                target,
            }),
            // Composite units are rates and per-unit quantities that share no
            // common base: tokens/sec and ms/image are both composite and are
            // not inter-convertible. Grouping the byte-rate scales with them
            // would make "same family" stop meaning "convertible", so byte-rate
            // units have their own family.
            Family::Composite => Err(UnitConversionError {
                source: self,
                target,
            }),
            Family::Size
            | Family::Time
            | Family::Power
            | Family::Energy
            | Family::Frequency
            // Multiply by the factor ratio rather than scaling through the
            // base unit: `value * (from / to)` rounds identically to the
            // Python reference (`convert_to`), whereas
            // `value * from / to` rounds twice and drifts by an ULP.
            | Family::ByteRate => Ok(value * (self.scale_to_base() / target.scale_to_base())),
            Family::Temperature => {
                let (source_factor, source_offset) = self.celsius_factor_offset();
                let (target_factor, target_offset) = target.celsius_factor_offset();
                let celsius = (value + source_offset) * source_factor;
                Ok(celsius / target_factor - target_offset)
            }
        }
    }

    fn family(self) -> Family {
        match self {
            Self::Byte | Self::Kilobyte | Self::Megabyte | Self::Gigabyte | Self::Terabyte => {
                Family::Size
            }
            Self::Nanosecond | Self::Microsecond | Self::Millisecond | Self::Second => Family::Time,
            Self::RequestsPerSecond
            | Self::TokensPerSecond
            | Self::TokensPerSecondPerUser
            | Self::ImagesPerSecond
            | Self::ImagesPerSecondPerUser
            | Self::MillisecondsPerImage
            | Self::VideosPerSecond
            | Self::MillisecondsPerVideo
            | Self::TokensPerJoule
            | Self::JoulesPerUser
            | Self::JouleSecond
            | Self::RequestsPerSecondPerWatt
            | Self::TokensPerSecondPerWatt
            | Self::GoodputPerWatt
            | Self::MillijoulesPerToken
            | Self::JoulesPerRequest => Family::Composite,
            Self::BytesPerSecond | Self::MegabytesPerSecond | Self::GigabytesPerSecond => {
                Family::ByteRate
            }
            Self::Watt | Self::Milliwatt => Family::Power,
            Self::Joule | Self::Millijoule | Self::Megajoule => Family::Energy,
            Self::Hertz | Self::Megahertz | Self::Gigahertz => Family::Frequency,
            Self::Celsius | Self::Kelvin | Self::Fahrenheit => Family::Temperature,
            Self::Count
            | Self::Request
            | Self::Token
            | Self::Error
            | Self::Block
            | Self::Image
            | Self::Frame
            | Self::Video => Family::Count,
            Self::Percent | Self::Ratio => Family::Ratio,
        }
    }

    fn scale_to_base(self) -> f64 {
        match self {
            Self::Byte => 1.0,
            Self::Kilobyte => 1024.0,
            Self::Megabyte => 1024.0 * 1024.0,
            Self::Gigabyte => 1024.0 * 1024.0 * 1024.0,
            Self::Terabyte => 1024.0 * 1024.0 * 1024.0 * 1024.0,
            Self::Nanosecond => 1.0,
            Self::Microsecond => 1_000.0,
            Self::Millisecond => 1_000_000.0,
            Self::Second => 1_000_000_000.0,
            Self::Watt => 1.0,
            Self::Milliwatt => 0.001,
            Self::Joule => 1.0,
            Self::Millijoule => 0.001,
            Self::Megajoule => 1_000_000.0,
            Self::Hertz => 1.0,
            Self::Megahertz => 1_000_000.0,
            Self::Gigahertz => 1_000_000_000.0,
            Self::BytesPerSecond => 1.0,
            Self::MegabytesPerSecond => 1024.0 * 1024.0,
            Self::GigabytesPerSecond => 1024.0 * 1024.0 * 1024.0,
            // Count and Ratio families are not convertible — the match arm
            // exists only for exhaustiveness; convert_value returns Err for
            // same-family Count/Ratio conversions.
            Self::Count
            | Self::Request
            | Self::Token
            | Self::Error
            | Self::Block
            | Self::Image
            | Self::Frame
            | Self::Video
            | Self::Percent
            | Self::Ratio => 1.0,
            // Composite and Temperature families are not convertible through
            // scale_to_base; convert_value returns Err (Composite) or routes
            // through the temperature path. The arm exists for exhaustiveness.
            Self::RequestsPerSecond
            | Self::TokensPerSecond
            | Self::TokensPerSecondPerUser
            | Self::ImagesPerSecond
            | Self::ImagesPerSecondPerUser
            | Self::MillisecondsPerImage
            | Self::VideosPerSecond
            | Self::MillisecondsPerVideo
            | Self::TokensPerJoule
            | Self::JoulesPerUser
            | Self::JouleSecond
            | Self::RequestsPerSecondPerWatt
            | Self::TokensPerSecondPerWatt
            | Self::GoodputPerWatt
            | Self::MillijoulesPerToken
            | Self::JoulesPerRequest
            | Self::Celsius
            | Self::Kelvin
            | Self::Fahrenheit => 1.0,
        }
    }

    /// Returns `(celsius_factor, offset)` such that
    /// `celsius = (value + offset) * celsius_factor`, the same factoring the
    /// Python reference temperature units use so conversions round alike.
    fn celsius_factor_offset(self) -> (f64, f64) {
        match self {
            Self::Kelvin => (1.0, -273.15),
            Self::Fahrenheit => (5.0 / 9.0, -32.0),
            _ => (1.0, 0.0),
        }
    }

    /// Returns the OTLP/UCUM unit string for use in exported metric families.
    ///
    /// Follows the exact live-streaming OTLP unit mapping table.
    /// Adding a `Unit` variant requires extending this exhaustive match and
    /// the `unit_to_ucum_mapping_covers_every_unit_variant` authoritative-decoder test.
    ///
    /// The size family is binary: [`Self::Kilobyte`] through [`Self::Terabyte`] scale
    /// by 1024 (`scale_to_base`), so they carry the UCUM *binary* prefixes
    /// `Ki`/`Mi`/`Gi`/`Ti` on `By` — `KiBy`, `MiBy`, `GiBy`, `TiBy`. The decimal
    /// codes `kBy`/`MBy`/`GBy`/`TBy` mean 10³/10⁶/10⁹/10¹², so labelling a binary
    /// value with one *understates* the represented quantity by `1 - 10ⁿ/2¹⁰ⁿ`:
    /// 2.34% at `KiBy`, 4.63% at `MiBy`, 6.87% at `GiBy` and 9.05% at `TiBy`.
    /// Equivalently the binary unit is 2.4%, 4.8576%, 7.37% and 9.95% larger than
    /// its decimal counterpart.
    pub fn otel_unit(self) -> &'static str {
        match self {
            Self::Count | Self::Ratio => "1",
            Self::Request => "{request}",
            Self::Token => "{token}",
            Self::Error => "{error}",
            Self::Block => "{block}",
            Self::Image => "{image}",
            Self::Frame => "{frame}",
            Self::Video => "{video}",
            Self::Byte => "By",
            Self::Kilobyte => "KiBy",
            Self::Megabyte => "MiBy",
            Self::Gigabyte => "GiBy",
            Self::Terabyte => "TiBy",
            Self::Nanosecond => "ns",
            Self::Microsecond => "us",
            Self::Millisecond => "ms",
            Self::Second => "s",
            Self::Percent => "%",
            Self::RequestsPerSecond => "{request}/s",
            Self::TokensPerSecond => "{token}/s",
            Self::ImagesPerSecond => "{image}/s",
            Self::VideosPerSecond => "{video}/s",
            Self::TokensPerSecondPerUser => "{token}/s/{user}",
            Self::ImagesPerSecondPerUser => "{image}/s/{user}",
            Self::MillisecondsPerImage => "ms/{image}",
            Self::MillisecondsPerVideo => "ms/{video}",
            Self::TokensPerJoule => "{token}/J",
            Self::JoulesPerUser => "J/{user}",
            Self::JouleSecond => "J.s",
            Self::RequestsPerSecondPerWatt => "{request}/s/W",
            Self::TokensPerSecondPerWatt => "{token}/s/W",
            Self::GoodputPerWatt => "{request}/s/W",
            Self::MillijoulesPerToken => "mJ/{token}",
            Self::JoulesPerRequest => "J/{request}",
            Self::BytesPerSecond => "By/s",
            Self::MegabytesPerSecond => "MiBy/s",
            Self::GigabytesPerSecond => "GiBy/s",
            Self::Watt => "W",
            Self::Milliwatt => "mW",
            Self::Joule => "J",
            Self::Millijoule => "mJ",
            Self::Megajoule => "MJ",
            Self::Hertz => "Hz",
            Self::Megahertz => "MHz",
            Self::Gigahertz => "GHz",
            Self::Celsius => "Cel",
            Self::Kelvin => "K",
            Self::Fahrenheit => "[degF]",
        }
    }

    /// Stable report spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Count => "count",
            Self::Request => "requests",
            Self::Token => "tokens",
            Self::Error => "errors",
            Self::Block => "blocks",
            Self::Byte => "bytes",
            Self::Kilobyte => "KB",
            Self::Megabyte => "MB",
            Self::Gigabyte => "GB",
            Self::Terabyte => "TB",
            Self::Nanosecond => "ns",
            Self::Microsecond => "us",
            Self::Millisecond => "ms",
            Self::Second => "sec",
            Self::Percent => "%",
            Self::Ratio => "ratio",
            Self::RequestsPerSecond => "requests/sec",
            Self::TokensPerSecond => "tokens/sec",
            Self::TokensPerSecondPerUser => "tokens/sec/user",
            Self::ImagesPerSecond => "images/sec",
            Self::ImagesPerSecondPerUser => "images/sec/user",
            Self::MillisecondsPerImage => "ms/image",
            Self::VideosPerSecond => "videos/sec",
            Self::MillisecondsPerVideo => "ms/video",
            Self::TokensPerJoule => "tokens/J",
            Self::JoulesPerUser => "joules/user",
            Self::JouleSecond => "J*s",
            Self::RequestsPerSecondPerWatt => "requests/sec/W",
            Self::TokensPerSecondPerWatt => "tokens/sec/W",
            Self::GoodputPerWatt => "good-req/s/W",
            Self::MillijoulesPerToken => "mJ/token",
            Self::JoulesPerRequest => "joules/request",
            Self::BytesPerSecond => "bytes/sec",
            Self::MegabytesPerSecond => "MB/sec",
            Self::GigabytesPerSecond => "GB/sec",
            Self::Watt => "W",
            Self::Milliwatt => "mW",
            Self::Joule => "J",
            Self::Millijoule => "mJ",
            Self::Megajoule => "MJ",
            Self::Hertz => "Hz",
            Self::Megahertz => "MHz",
            Self::Gigahertz => "GHz",
            Self::Celsius => "°C",
            Self::Kelvin => "K",
            Self::Fahrenheit => "°F",
            Self::Image => "images",
            Self::Frame => "frames",
            Self::Video => "videos",
        }
    }

    /// Artifact display spelling, as Python's `BaseMetricUnit.display_name()`
    /// renders it: lowercase enum spellings with `_per_second` written `/s`.
    ///
    /// This is the spelling every server-metrics artifact column uses. The CSV
    /// and JSON sinks and the Parquet sink
    /// (`aiperf-results`) all import this `Unit` and this method
    /// directly, so there is one definition rather than a copy per artifact.
    pub fn display_name(self) -> &'static str {
        match self {
            Self::Count => "count",
            Self::Request => "requests",
            Self::Token => "tokens",
            Self::Error => "errors",
            Self::Block => "blocks",
            Self::Byte => "bytes",
            Self::Kilobyte => "kilobytes",
            Self::Megabyte => "megabytes",
            Self::Gigabyte => "gigabytes",
            Self::Terabyte => "terabytes",
            Self::Nanosecond => "nanoseconds",
            Self::Microsecond => "microseconds",
            Self::Millisecond => "milliseconds",
            Self::Second => "seconds",
            Self::Percent => "percent",
            Self::Ratio => "ratio",
            Self::RequestsPerSecond => "requests/s",
            Self::TokensPerSecond => "tokens/s",
            Self::TokensPerSecondPerUser => "tokens/s_per_user",
            Self::ImagesPerSecond => "images/s",
            Self::ImagesPerSecondPerUser => "images/s_per_user",
            Self::MillisecondsPerImage => "ms_per_image",
            Self::VideosPerSecond => "videos/s",
            Self::MillisecondsPerVideo => "ms_per_video",
            Self::TokensPerJoule => "tokens_per_joule",
            Self::JoulesPerUser => "joules_per_user",
            Self::JouleSecond => "joule_second",
            Self::RequestsPerSecondPerWatt => "requests/sec/watt",
            Self::TokensPerSecondPerWatt => "tokens/sec/watt",
            Self::GoodputPerWatt => "good_requests/sec/watt",
            Self::MillijoulesPerToken => "millijoules_per_token",
            Self::JoulesPerRequest => "joules_per_request",
            Self::BytesPerSecond => "bytes/s",
            Self::MegabytesPerSecond => "mb/s",
            Self::GigabytesPerSecond => "gb/s",
            Self::Watt => "watt",
            Self::Milliwatt => "milliwatt",
            Self::Joule => "joule",
            Self::Millijoule => "millijoule",
            Self::Megajoule => "megajoule",
            Self::Hertz => "hertz",
            Self::Megahertz => "megahertz",
            Self::Gigahertz => "gigahertz",
            Self::Celsius => "celsius",
            Self::Kelvin => "kelvin",
            Self::Fahrenheit => "fahrenheit",
            Self::Image => "image",
            Self::Frame => "frames",
            Self::Video => "video",
        }
    }
}

impl Display for Unit {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.write_str(self.as_str())
    }
}

/// Error returned when two units are not in the same conversion family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnitConversionError {
    /// Source unit.
    pub source: Unit,
    /// Target unit.
    pub target: Unit,
}

impl Display for UnitConversionError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        write!(f, "cannot convert {} to {}", self.source, self.target)
    }
}

impl std::error::Error for UnitConversionError {}

#[cfg(test)]
mod tests {
    use super::Unit;

    /// Authoritative-decoder test: every `Unit` variant must be covered by
    /// `otel_unit()`. The exhaustive match in `otel_unit` is a compile-time
    /// guarantee; this test asserts representative mapping rows at runtime
    /// and confirms none return an empty string.
    #[test]
    fn unit_to_ucum_mapping_covers_every_unit_variant() {
        let all_units = [
            Unit::Count,
            Unit::Ratio,
            Unit::Request,
            Unit::Token,
            Unit::Error,
            Unit::Block,
            Unit::Image,
            Unit::Frame,
            Unit::Video,
            Unit::Byte,
            Unit::Kilobyte,
            Unit::Megabyte,
            Unit::Gigabyte,
            Unit::Terabyte,
            Unit::Nanosecond,
            Unit::Microsecond,
            Unit::Millisecond,
            Unit::Second,
            Unit::Percent,
            Unit::RequestsPerSecond,
            Unit::TokensPerSecond,
            Unit::ImagesPerSecond,
            Unit::VideosPerSecond,
            Unit::TokensPerSecondPerUser,
            Unit::ImagesPerSecondPerUser,
            Unit::MillisecondsPerImage,
            Unit::MillisecondsPerVideo,
            Unit::TokensPerJoule,
            Unit::JoulesPerUser,
            Unit::JouleSecond,
            Unit::RequestsPerSecondPerWatt,
            Unit::TokensPerSecondPerWatt,
            Unit::GoodputPerWatt,
            Unit::MillijoulesPerToken,
            Unit::JoulesPerRequest,
            Unit::BytesPerSecond,
            Unit::MegabytesPerSecond,
            Unit::GigabytesPerSecond,
            Unit::Watt,
            Unit::Milliwatt,
            Unit::Joule,
            Unit::Millijoule,
            Unit::Megajoule,
            Unit::Hertz,
            Unit::Megahertz,
            Unit::Gigahertz,
            Unit::Celsius,
            Unit::Kelvin,
            Unit::Fahrenheit,
        ];
        for unit in all_units {
            assert!(
                !unit.otel_unit().is_empty(),
                "Unit::{unit:?} maps to an empty OTLP unit string"
            );
        }
        // Spot-check specific rows of the mapping table.
        assert_eq!(Unit::Count.otel_unit(), "1");
        assert_eq!(Unit::Ratio.otel_unit(), "1");
        assert_eq!(Unit::Token.otel_unit(), "{token}");
        assert_eq!(Unit::Millisecond.otel_unit(), "ms");
        assert_eq!(Unit::Second.otel_unit(), "s");
        assert_eq!(Unit::Byte.otel_unit(), "By");
        assert_eq!(Unit::Kilobyte.otel_unit(), "KiBy");
        assert_eq!(Unit::Megabyte.otel_unit(), "MiBy");
        assert_eq!(Unit::Gigabyte.otel_unit(), "GiBy");
        assert_eq!(Unit::Terabyte.otel_unit(), "TiBy");
        assert_eq!(Unit::Celsius.otel_unit(), "Cel");
        assert_eq!(Unit::Kelvin.otel_unit(), "K");
        assert_eq!(Unit::Fahrenheit.otel_unit(), "[degF]");
        assert_eq!(Unit::TokensPerSecond.otel_unit(), "{token}/s");
        assert_eq!(Unit::JoulesPerUser.otel_unit(), "J/{user}");
        assert_eq!(Unit::MegabytesPerSecond.otel_unit(), "MiBy/s");
        assert_eq!(Unit::GigabytesPerSecond.otel_unit(), "GiBy/s");
    }

    #[test]
    fn time_conversion_is_bit_exact_with_the_python_reference() {
        // `value * (other.per_second / self.per_second)` from the pinned
        // Python oracle, evaluated there; dividing by the
        // scale instead differs by an ULP for most inputs.
        for (ns, ms_bits, s_bits) in [
            (1.0, 0x3eb0c6f7a0b5ed8d_u64, 0x3e112e0be826d695_u64),
            (7.0, 0x3edd5c31593e5fb7, 0x3e3e1094d643f785),
            (3.0, 0x3ec92a737110e454, 0x3e29c511dc3a41e0),
            (123_456_789.0, 0x405edd3c07ee0b0b, 0x3fbf9add37396360),
            (999_999_999_999.0, 0x412e847fffffde72, 0x408f3fffffffdda4),
        ] {
            let ms = Unit::Nanosecond
                .convert_value(ns, Unit::Millisecond)
                .unwrap();
            let s = Unit::Nanosecond.convert_value(ns, Unit::Second).unwrap();
            assert_eq!(ms.to_bits(), ms_bits, "{ns} ns -> ms = {ms:?}");
            assert_eq!(s.to_bits(), s_bits, "{ns} ns -> s = {s:?}");
        }
        assert_eq!(
            Unit::Fahrenheit
                .convert_value(212.0, Unit::Celsius)
                .unwrap(),
            (212.0 - 32.0) * (5.0 / 9.0)
        );
    }

    #[test]
    fn time_and_size_units_convert_with_spec_rules() {
        assert_eq!(
            Unit::Nanosecond
                .convert_value(2_000_000.0, Unit::Millisecond)
                .unwrap(),
            2.0
        );
        assert_eq!(
            Unit::Byte.convert_value(2048.0, Unit::Kilobyte).unwrap(),
            2.0
        );
        assert_eq!(
            Unit::Celsius.convert_value(0.0, Unit::Kelvin).unwrap(),
            273.15
        );
        assert_eq!(
            Unit::MegabytesPerSecond
                .convert_value(1024.0, Unit::GigabytesPerSecond)
                .unwrap(),
            1.0
        );
        assert!(Unit::Token.convert_value(1.0, Unit::Second).is_err());
        assert!(Unit::Token.convert_value(1.0, Unit::Request).is_err());
        assert!(
            Unit::TokensPerSecond
                .convert_value(1.0, Unit::RequestsPerSecond)
                .is_err()
        );
    }
}
