// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Oracle tokenizer-validation lines.

use std::fmt;

use super::oracle_level;

/// `[OK] Tokenizer {resolved} detected[ for {original}]`, one validated
/// tokenizer.
pub struct TokenizerDetected<'a> {
    /// The repository the name resolved to.
    pub resolved: &'a str,
    /// The authored name, when it differs from `resolved` (an alias).
    pub original: Option<&'a str>,
}

impl fmt::Display for TokenizerDetected<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[OK] Tokenizer {} detected", self.resolved)?;
        match self.original {
            Some(original) => write!(f, " for {original}"),
            None => Ok(()),
        }
    }
}

/// `N tokenizer(s) validated[ | R resolved][ | {s:.1f}s]`, the validation
/// summary.
pub struct TokenizersValidated {
    /// Tokenizers validated.
    pub total: usize,
    /// Of those, names resolved through an alias.
    pub resolved: usize,
    /// Seconds validation took, when measured.
    pub elapsed_s: Option<f64>,
}

impl fmt::Display for TokenizersValidated {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let plural = if self.total > 1 { "s" } else { "" };
        write!(f, "{} tokenizer{plural} validated", self.total)?;
        if self.resolved > 0 {
            write!(f, " | {} resolved", self.resolved)?;
        }
        if let Some(elapsed) = self.elapsed_s {
            write!(f, " | {elapsed:.1}s")?;
        }
        Ok(())
    }
}

/// `HF offline mode already set, skipping cache warming`.
pub struct HfOfflineCacheWarmingSkipped;

impl fmt::Display for HfOfflineCacheWarmingSkipped {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("HF offline mode already set, skipping cache warming")
    }
}

/// Actual native tokenizer loading begins.
pub struct TokenizerLoading;

impl fmt::Display for TokenizerLoading {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Configuring tokenizer(s) for native dataset preparation")
    }
}

/// Actual native tokenizer loading succeeded.
pub struct TokenizerLoaded {
    /// Setup seconds measured by the clock-owned monotonic anchor.
    pub seconds: f64,
}

impl fmt::Display for TokenizerLoaded {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Tokenizer(s) configured in {:.2} seconds", self.seconds)
    }
}

/// Native post-response tokenizer preparation begins.
pub struct ResponseTokenizerPreparing;

impl fmt::Display for ResponseTokenizerPreparing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Configuring tokenizer for native response token accounting")
    }
}

/// The native post-response tokenizer is ready without a fabricated Python class repr.
pub struct ResponseTokenizerReady;

impl fmt::Display for ResponseTokenizerReady {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Native response tokenizer ready")
    }
}

oracle_level!(Info: TokenizerLoading, TokenizerLoaded, ResponseTokenizerPreparing, ResponseTokenizerReady);

// The oracle's resolver chain logs these before its controller's logging
// handoff, through the resolvers module's logger.
oracle_level!(Info @ super::python_logger::RESOLVERS =>
    TokenizerDetected<'_>,
    TokenizersValidated,
    HfOfflineCacheWarmingSkipped,
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::report::oracle_log::{OracleLevel, OracleLogEvent};

    #[test]
    fn tokenizer_lines_match_the_oracle() {
        let direct = TokenizerDetected {
            resolved: "Qwen/Qwen3-0.6B",
            original: None,
        };
        assert_eq!(
            direct.to_string(),
            "[OK] Tokenizer Qwen/Qwen3-0.6B detected"
        );
        assert_eq!(direct.level(), OracleLevel::Info);
        assert_eq!(
            TokenizerDetected {
                resolved: "Qwen/Qwen3-0.6B",
                original: Some("qwen3"),
            }
            .to_string(),
            "[OK] Tokenizer Qwen/Qwen3-0.6B detected for qwen3"
        );
        assert_eq!(
            TokenizersValidated {
                total: 1,
                resolved: 0,
                elapsed_s: Some(0.04),
            }
            .to_string(),
            "1 tokenizer validated | 0.0s"
        );
        assert_eq!(
            TokenizersValidated {
                total: 2,
                resolved: 1,
                elapsed_s: Some(1.25),
            }
            .to_string(),
            "2 tokenizers validated | 1 resolved | 1.2s"
        );
        assert_eq!(
            HfOfflineCacheWarmingSkipped.to_string(),
            "HF offline mode already set, skipping cache warming"
        );
    }
}
