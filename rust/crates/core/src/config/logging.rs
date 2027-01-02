// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Logging vocabulary shared by the option surface, the eval engine and the
//! command host's logging pipeline: the `--log-level` levels and the tracing
//! targets every side names.

/// Tracing target of the planner-time tokenizer placeholder warnings, which
/// echo before the normal run window opens.
pub const TOKENIZER_SUBSTITUTION_TARGET: &str = "aiperf_cli::tokenizer_substitution";

/// Events with this target reach only the run log file (`logs/aiperf.log`),
/// never the console: per-stage milestones would otherwise tear a live
/// progress bar, and run-end lines would trail the summary.
pub const FILE_ONLY_TARGET: &str = "aiperf::file_only";
/// Levels accepted by `--log-level`, with the oracle's eight distinct numeric
/// severities, not tracing's five thresholds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum LogLevel {
    Trace,
    Debug,
    #[default]
    Info,
    Notice,
    Warning,
    Success,
    Error,
    Critical,
}

/// Native logging configuration shared by Config v2 and the resolved run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Logging {
    /// Global logging verbosity threshold.
    #[serde(default)]
    pub level: LogLevel,
}

impl<'de> serde::Deserialize<'de> for LogLevel {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let authored = <String as serde::Deserialize>::deserialize(deserializer)?;
        authored.parse().map_err(serde::de::Error::custom)
    }
}

impl LogLevel {
    /// Every level, in help order.
    pub const ALL: [Self; 8] = [
        Self::Trace,
        Self::Debug,
        Self::Info,
        Self::Notice,
        Self::Warning,
        Self::Success,
        Self::Error,
        Self::Critical,
    ];

    /// The accepted level names, in help order.
    pub const VARIANTS: &'static [&'static str] = &[
        "trace", "debug", "info", "notice", "warning", "success", "error", "critical",
    ];

    /// The level's canonical lower-case name, as `--log-level` lists it.
    pub fn value_name(self) -> &'static str {
        match self {
            Self::Trace => "trace",
            Self::Debug => "debug",
            Self::Info => "info",
            Self::Notice => "notice",
            Self::Warning => "warning",
            Self::Success => "success",
            Self::Error => "error",
            Self::Critical => "critical",
        }
    }

    /// Authored threshold retained across the parent/child environment seam.
    pub fn directive(self) -> &'static str {
        match self {
            Self::Trace => "trace",
            Self::Debug => "debug",
            Self::Info => "info",
            Self::Notice => "notice",
            Self::Warning => "warn",
            Self::Success => "success",
            Self::Error => "error",
            Self::Critical => "critical",
        }
    }

    /// The level whose [`Self::directive`] is `text`, ignoring ASCII case.
    ///
    /// This inverts the parent/child environment seam, whose `warning`
    /// directive is spelled `warn`; it is not a `--log-level` spelling, which
    /// [`std::str::FromStr`] owns.
    pub fn from_directive(text: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|level| level.directive().eq_ignore_ascii_case(text))
    }

    /// Coarse callsite filter; the event gate makes the missing distinctions.
    pub fn tracing_directive(self) -> &'static str {
        match self {
            Self::Notice => "info",
            Self::Success => "warn",
            Self::Critical => "error",
            level => level.directive(),
        }
    }

    /// The oracle's numeric severity for this level.
    pub fn number(self) -> u8 {
        match self {
            Self::Trace => 5,
            Self::Debug => 10,
            Self::Info => 20,
            Self::Notice => 25,
            Self::Warning => 30,
            Self::Success => 35,
            Self::Error => 40,
            Self::Critical => 50,
        }
    }

    /// The oracle's upper-case level name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Trace => "TRACE",
            Self::Debug => "DEBUG",
            Self::Info => "INFO",
            Self::Notice => "NOTICE",
            Self::Warning => "WARNING",
            Self::Success => "SUCCESS",
            Self::Error => "ERROR",
            Self::Critical => "CRITICAL",
        }
    }
}

/// A `--log-level` spelling that names no level.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnknownLogLevel(pub String);

impl std::fmt::Display for UnknownLogLevel {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "unknown log level `{}` (expected one of: {})",
            self.0,
            LogLevel::VARIANTS.join(", ")
        )
    }
}

impl std::error::Error for UnknownLogLevel {}

impl std::str::FromStr for LogLevel {
    type Err = UnknownLogLevel;

    /// Match a level name ignoring ASCII case.
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|level| level.value_name().eq_ignore_ascii_case(text))
            .ok_or_else(|| UnknownLogLevel(text.to_owned()))
    }
}

impl super::authoring::cli::CliValueEnum for LogLevel {
    const POSSIBLE_VALUES: &'static [super::authoring::cli::CliPossibleValue] = &[
        super::authoring::cli::CliPossibleValue {
            name: "trace",
            aliases: &[],
            hidden: false,
        },
        super::authoring::cli::CliPossibleValue {
            name: "debug",
            aliases: &[],
            hidden: false,
        },
        super::authoring::cli::CliPossibleValue {
            name: "info",
            aliases: &[],
            hidden: false,
        },
        super::authoring::cli::CliPossibleValue {
            name: "notice",
            aliases: &[],
            hidden: false,
        },
        super::authoring::cli::CliPossibleValue {
            name: "warning",
            aliases: &[],
            hidden: false,
        },
        super::authoring::cli::CliPossibleValue {
            name: "success",
            aliases: &[],
            hidden: false,
        },
        super::authoring::cli::CliPossibleValue {
            name: "error",
            aliases: &[],
            hidden: false,
        },
        super::authoring::cli::CliPossibleValue {
            name: "critical",
            aliases: &[],
            hidden: false,
        },
    ];
}

#[cfg(test)]
mod tests {
    use super::{LogLevel, Logging};

    #[test]
    fn levels_parse_ignoring_case() {
        for level in LogLevel::ALL {
            assert_eq!(level.value_name().parse::<LogLevel>(), Ok(level));
            assert_eq!(
                level.value_name().to_ascii_uppercase().parse::<LogLevel>(),
                Ok(level)
            );
        }
        assert!("WaRn".parse::<LogLevel>().is_err());
        assert!("bogus".parse::<LogLevel>().is_err());
        for level in LogLevel::ALL {
            assert_eq!(LogLevel::from_directive(level.directive()), Some(level));
        }
        assert_eq!(LogLevel::from_directive("WARN"), Some(LogLevel::Warning));
        assert_eq!(LogLevel::from_directive("warning"), None);
        assert_eq!(LogLevel::from_directive("bogus"), None);
        assert_eq!(
            LogLevel::ALL.map(LogLevel::value_name).as_slice(),
            LogLevel::VARIANTS
        );
    }

    #[test]
    fn logging_config_round_trips_with_case_insensitive_levels() {
        let config: Logging = serde_json::from_value(serde_json::json!({"level": "debug"}))
            .expect("Python-style lowercase level decodes");
        assert_eq!(config.level, LogLevel::Debug);
        let encoded = serde_json::to_value(config).expect("logging config serializes");
        assert_eq!(encoded, serde_json::json!({"level": "DEBUG"}));
        let decoded: Logging =
            serde_json::from_value(encoded).expect("serialized logging config decodes");
        assert_eq!(decoded, config);
        assert_eq!(Logging::default().level, LogLevel::Info);
        let empty: Logging = serde_json::from_value(serde_json::json!({}))
            .expect("an empty logging section inherits the default level");
        assert_eq!(empty, Logging::default());
    }

    #[test]
    fn logging_config_rejects_null_types_and_unknown_keys() {
        for value in [
            serde_json::Value::Null,
            serde_json::json!("debug"),
            serde_json::json!(1),
            serde_json::json!({"level": null}),
            serde_json::json!({"level": 1}),
            serde_json::json!({"level": "bogus"}),
            serde_json::json!({"level": "info", "bogus": true}),
        ] {
            assert!(
                serde_json::from_value::<Logging>(value.clone()).is_err(),
                "invalid logging config must fail closed: {value}"
            );
        }
    }
}
