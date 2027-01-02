// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The crate's error type, mirroring the Rich exceptions a render can raise.

use std::fmt;

/// A render-time failure (`rich.errors`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RichError {
    /// `ColorParseError`: an invalid color definition.
    ColorParse(String),
    /// `StyleSyntaxError`: an invalid style definition.
    StyleSyntax(String),
    /// `MissingStyle`: a style name that is neither a theme entry nor a
    /// valid definition.
    MissingStyle(String),
    /// `MarkupError`: unbalanced or malformed console markup.
    Markup(String),
    /// An invalid console document (`aiperf.console-document/1`).
    Document(String),
}

impl fmt::Display for RichError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ColorParse(message) => write!(f, "color parse error: {message}"),
            Self::StyleSyntax(message) => write!(f, "style syntax error: {message}"),
            Self::MissingStyle(message) => write!(f, "missing style: {message}"),
            Self::Markup(message) => write!(f, "markup error: {message}"),
            Self::Document(message) => write!(f, "console document error: {message}"),
        }
    }
}

impl std::error::Error for RichError {}
