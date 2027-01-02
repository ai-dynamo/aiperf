// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Pure named-tool admission and execution, independent of task environments.

use std::{collections::BTreeMap, fmt};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

const MAX_ARGUMENT_BYTES: usize = 65_536;
const MAX_TEXT_BYTES: usize = 32_768;

/// The strict supported subset of JSON Schema for named-tool arguments.
///
/// Object schemas require explicit `properties`, `required`, and
/// `additionalProperties: false`. Leaf schemas support only `type: "string"`.
/// No references, coercion, implicit additional properties, or other keywords
/// are supported. Payload bounds are separately enforced by the executor.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct NamedToolSchema {
    #[serde(rename = "type")]
    kind: String,
    #[serde(
        default,
        deserialize_with = "deserialize_present",
        skip_serializing_if = "Option::is_none"
    )]
    properties: Option<BTreeMap<String, NamedToolSchema>>,
    #[serde(
        default,
        deserialize_with = "deserialize_present",
        skip_serializing_if = "Option::is_none"
    )]
    required: Option<Vec<String>>,
    #[serde(
        rename = "additionalProperties",
        default,
        deserialize_with = "deserialize_present",
        skip_serializing_if = "Option::is_none"
    )]
    additional_properties: Option<bool>,
}

fn deserialize_present<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    // Missing keywords default to None; an authored null is not an omitted keyword.
    T::deserialize(deserializer).map(Some)
}

impl NamedToolSchema {
    /// Parses only the closed subset, rejecting contradictory or incomplete objects.
    pub fn parse(value: Value) -> Result<Self, NamedToolError> {
        let schema: Self =
            serde_json::from_value(value).map_err(|_| NamedToolError::InvalidSchema)?;
        schema.validate()?;
        Ok(schema)
    }

    fn validate(&self) -> Result<(), NamedToolError> {
        match self.kind.as_str() {
            "string"
                if self.properties.is_none()
                    && self.required.is_none()
                    && self.additional_properties.is_none() =>
            {
                Ok(())
            }
            "object" => {
                let (Some(properties), Some(required), Some(false)) =
                    (&self.properties, &self.required, self.additional_properties)
                else {
                    return Err(NamedToolError::InvalidSchema);
                };
                if properties.is_empty()
                    || properties.len() > 32
                    || required.len() > properties.len()
                {
                    return Err(NamedToolError::InvalidSchema);
                }
                let mut seen = std::collections::BTreeSet::new();
                for key in required {
                    if !properties.contains_key(key) || !seen.insert(key) {
                        return Err(NamedToolError::InvalidSchema);
                    }
                }
                for (key, property) in properties {
                    if key.is_empty() || key.len() > 256 {
                        return Err(NamedToolError::InvalidSchema);
                    }
                    property.validate()?;
                }
                Ok(())
            }
            _ => Err(NamedToolError::InvalidSchema),
        }
    }

    fn admits(&self, value: &Value) -> bool {
        match self.kind.as_str() {
            "string" => value
                .as_str()
                .is_some_and(|text| text.len() <= MAX_TEXT_BYTES),
            "object" => {
                let (Some(object), Some(properties), Some(required)) =
                    (value.as_object(), &self.properties, &self.required)
                else {
                    return false;
                };
                object.len() <= properties.len()
                    && required.iter().all(|key| object.contains_key(key))
                    && object.iter().all(|(key, value)| {
                        properties
                            .get(key)
                            .is_some_and(|schema| schema.admits(value))
                    })
            }
            _ => false,
        }
    }
}

/// Native named-tool execution seam; implementations own their effect contract.
/// Selection, schema admission, and environment permission remain host authority.
pub trait NamedToolExecutor: Send + Sync {
    /// Versioned tool identifier.
    fn name(&self) -> &'static str;
    /// Closed supported argument schema.
    fn argument_schema(&self) -> NamedToolSchema;
    /// Executes one already-admitted argument value.
    fn execute(&self, arguments: &Value) -> Result<Value, NamedToolError>;
}

/// An immutable, closed selection of supported pure tools.
#[derive(Clone, Debug)]
pub struct NamedToolRegistry {
    executor: EchoV1Executor,
}

impl NamedToolRegistry {
    /// Binds a nonempty declared selection before any provider calls.
    pub fn select(names: &[String]) -> Result<Self, NamedToolError> {
        if names.len() != 1 || names[0] != "echo_v1" {
            return Err(NamedToolError::UnsupportedTool);
        }
        Ok(Self {
            executor: EchoV1Executor,
        })
    }

    /// Returns the exact OpenAI Chat declaration for the selected tool.
    pub fn declarations(&self) -> Vec<Value> {
        vec![json!({"type":"function","function":{
            "name":self.executor.name(),
            "description":"Return the supplied text as JSON without environment effects",
            "parameters": self.executor.argument_schema()
        }})]
    }

    /// Validates one call against the selected schema before executing it.
    /// This function never interprets the name as execution authority by itself.
    pub fn validate_call(&self, name: &str, arguments: &str) -> Result<Value, NamedToolError> {
        if name != self.executor.name() {
            return Err(NamedToolError::UnsupportedTool);
        }
        if arguments.len() > MAX_ARGUMENT_BYTES {
            return Err(NamedToolError::InvalidArguments);
        }
        // Typed decoding rejects duplicate keys as well as unknown fields.
        let parsed: EchoArguments =
            serde_json::from_str(arguments).map_err(|_| NamedToolError::InvalidArguments)?;
        let value = json!({"text":parsed.text});
        if !self.executor.argument_schema().admits(&value) {
            return Err(NamedToolError::InvalidArguments);
        }
        Ok(value)
    }

    /// Dispatches an already validated echo call without process, file, or network effects.
    pub fn execute_echo(&self, arguments: &Value) -> Result<Value, NamedToolError> {
        if !self.executor.argument_schema().admits(arguments) {
            return Err(NamedToolError::InvalidArguments);
        }
        self.executor.execute(arguments)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EchoArguments {
    text: String,
}

/// Deterministic pure echo implementation.
#[derive(Clone, Copy, Debug)]
pub struct EchoV1Executor;

impl EchoV1Executor {
    /// Returns the tool's supported argument schema.
    pub fn schema() -> NamedToolSchema {
        NamedToolSchema {
            kind: "object".to_owned(),
            properties: Some(BTreeMap::from([(
                "text".to_owned(),
                NamedToolSchema {
                    kind: "string".to_owned(),
                    properties: None,
                    required: None,
                    additional_properties: None,
                },
            )])),
            required: Some(vec!["text".to_owned()]),
            additional_properties: Some(false),
        }
    }
}

impl NamedToolExecutor for EchoV1Executor {
    fn name(&self) -> &'static str {
        "echo_v1"
    }

    fn argument_schema(&self) -> NamedToolSchema {
        Self::schema()
    }

    fn execute(&self, arguments: &Value) -> Result<Value, NamedToolError> {
        if !Self::schema().admits(arguments) {
            return Err(NamedToolError::InvalidArguments);
        }
        let text = arguments
            .get("text")
            .and_then(Value::as_str)
            .ok_or(NamedToolError::InvalidArguments)?;
        Ok(json!({"text":text}))
    }
}

/// Redacted named-tool refusal; never contains user-controlled values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NamedToolError {
    /// Schema uses unsupported or incomplete keywords.
    InvalidSchema,
    /// Tool was not in the explicitly admitted selection.
    UnsupportedTool,
    /// Arguments do not satisfy the selected tool's strict bounded schema.
    InvalidArguments,
}

impl fmt::Display for NamedToolError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::InvalidSchema => "named tool schema is not supported",
            Self::UnsupportedTool => "named tool is not selected",
            Self::InvalidArguments => "named tool arguments are not admitted",
        })
    }
}

impl std::error::Error for NamedToolError {}
