// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure validation for preserved additional request-body wire values.

use std::error::Error;
use std::fmt::{self, Display};

use serde_json::{Map, Value};

/// Failure while validating preserved additional request-body fields.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdditionalBodyError(pub String);

impl Display for AdditionalBodyError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl Error for AdditionalBodyError {}

/// Validate one preserved JSON body and return its fields without altering its wire bytes.
pub fn decode_additional_body_wire(
    wire: &[u8],
    origin: &str,
) -> Result<Map<String, Value>, AdditionalBodyError> {
    let value: Value = serde_json::from_slice(wire)
        .map_err(|error| AdditionalBodyError(format!("{origin} is not JSON: {error}")))?;
    let object = value
        .as_object()
        .ok_or_else(|| AdditionalBodyError(format!("{origin} must be a JSON object")))?;
    validate_additional_body(object, origin)?;
    Ok(object.clone())
}

/// Reject fields that remain under typed request ownership.
pub fn validate_additional_body(
    body: &Map<String, Value>,
    origin: &str,
) -> Result<(), AdditionalBodyError> {
    const PROTECTED: &[&str] = &[
        "api_base",
        "api_key",
        "custom_llm_provider",
        "max_tokens",
        "messages",
        "model",
        "stream",
        "stream_options",
        "timeout",
        "tools",
    ];
    if let Some(key) = body.keys().find(|key| PROTECTED.contains(&key.as_str())) {
        return Err(AdditionalBodyError(format!(
            "{origin} may not override protected request field {key:?}"
        )));
    }
    Ok(())
}
