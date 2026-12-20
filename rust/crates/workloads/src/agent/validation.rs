// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared tool-schema compilation and invocation validation.
//! No network schema retrieval, runner, I/O, clock, or application built-ins.

use aiperf_core::model::agent::spec::ToolCatalog;
use std::collections::HashMap;

/// Each catalog tool's JSON Schema, compiled once at session open so the
/// per-call check is a cheap `is_valid`, never a recompile.
pub struct ToolValidators(HashMap<String, jsonschema::Validator>);
impl ToolValidators {
    /// Compile every catalog entry's verbatim schema text. A catalog whose
    /// parameters do not parse as JSON or do not compile as a JSON Schema is
    /// unexecutable as authored; the caller refuses the run at session open.
    pub fn compile(catalog: &ToolCatalog) -> Result<Self, ToolSchemaError> {
        let mut validators = HashMap::with_capacity(catalog.entries().len());
        for tool in catalog.entries() {
            let schema: serde_json::Value =
                serde_json::from_slice(&tool.parameters).map_err(|_| ToolSchemaError)?;
            let validator = jsonschema::options()
                .with_retriever(DenyAllRetriever)
                .with_keyword("x-aiperf-max-utf8-bytes", utf8_byte_ceiling)
                .build(&schema)
                .map_err(|_| ToolSchemaError)?;
            validators.insert(tool.name.clone(), validator);
        }
        Ok(Self(validators))
    }

    /// Validate a catalogued invocation without dispatch or side effects.
    /// Unknown names fail closed; built-in aliases are application policy.
    pub fn validate(&self, name: &str, args: &[u8]) -> Result<(), ToolValidationError> {
        let validator = self.0.get(name).ok_or(ToolValidationError::UnknownTool)?;
        let value: serde_json::Value =
            serde_json::from_slice(args).map_err(|_| ToolValidationError::InvalidArguments)?;
        if !value.is_object() {
            return Err(ToolValidationError::InvalidArguments);
        }
        if !validator.is_valid(&value) {
            return Err(ToolValidationError::SchemaMismatch);
        }
        Ok(())
    }
}

/// A catalog entry could not be parsed or compiled as a local JSON Schema.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("tool schema could not be compiled")]
pub struct ToolSchemaError;

/// A tool invocation failed pre-dispatch validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ToolValidationError {
    /// No handler/schema authority exists for this name.
    #[error("unknown tool")]
    UnknownTool,
    /// Arguments are not a JSON object.
    #[error("tool arguments must be a JSON object")]
    InvalidArguments,
    /// The object does not satisfy its tool's compiled schema.
    #[error("tool arguments do not match the schema")]
    SchemaMismatch,
}

/// JSON Schema's character ceiling does not establish a UTF-8 byte ceiling.
/// Register this optional keyword at session open so an authored byte authority
/// is enforced by the same pre-dispatch validation as the rest of the catalog.
struct Utf8ByteCeiling(u64);

impl<'i> jsonschema::Keyword<'i> for Utf8ByteCeiling {
    fn is_valid(&self, instance: &'i serde_json::Value) -> bool {
        // Like maxLength, the keyword constrains strings. The surrounding
        // schema retains responsibility for the property's type.
        instance
            .as_str()
            .is_none_or(|text| text.len() as u64 <= self.0)
    }

    fn validate(
        &self,
        instance: &'i serde_json::Value,
    ) -> Result<(), jsonschema::ValidationError<'i>> {
        if self.is_valid(instance) {
            Ok(())
        } else {
            Err(jsonschema::ValidationError::custom(
                "string exceeds its UTF-8 byte ceiling",
            ))
        }
    }
}

fn utf8_byte_ceiling<'a>(
    _: &'a serde_json::Map<String, serde_json::Value>,
    value: &'a serde_json::Value,
    _: jsonschema::paths::Location,
) -> Result<Box<dyn for<'i> jsonschema::Keyword<'i>>, jsonschema::ValidationError<'a>> {
    let maximum = value
        .as_u64()
        .filter(|maximum| *maximum > 0)
        .ok_or_else(|| {
            jsonschema::ValidationError::schema(
                "x-aiperf-max-utf8-bytes must be a positive integer",
            )
        })?;
    Ok(Box::new(Utf8ByteCeiling(maximum)))
}

/// Refuses every external schema reference at compile time: tool schemas are
/// verbatim local text, and feature unification must never enable a network
/// fetch.
#[derive(Debug)]
struct DenyAllRetriever;
impl jsonschema::Retrieve for DenyAllRetriever {
    fn retrieve(
        &self,
        _uri: &jsonschema::Uri<String>,
    ) -> Result<serde_json::Value, Box<dyn std::error::Error + Send + Sync>> {
        Err("external schema reference retrieval is disabled".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::model::agent::spec::{ToolConcurrency, ToolSpec};
    use bytes::Bytes;

    fn catalog(schema: &'static str) -> ToolCatalog {
        ToolCatalog::new(vec![ToolSpec {
            name: "read".into(),
            description: None,
            parameters: Bytes::from_static(schema.as_bytes()),
            concurrency: ToolConcurrency::Shared,
        }])
        .unwrap()
    }

    #[test]
    fn shared_validator_is_fail_closed_and_has_no_implicit_submit() {
        let validators = ToolValidators::compile(&catalog(r#"{"type":"object","required":["path"],"properties":{"path":{"type":"string"}},"additionalProperties":false}"#)).unwrap();
        assert!(
            validators
                .validate("read", br#"{"path":"main.rs"}"#)
                .is_ok()
        );
        assert_eq!(
            validators.validate("read", b"[]"),
            Err(ToolValidationError::InvalidArguments)
        );
        assert_eq!(
            validators.validate("read", b"{}"),
            Err(ToolValidationError::SchemaMismatch)
        );
        assert_eq!(
            validators.validate("submit", b"{}"),
            Err(ToolValidationError::UnknownTool)
        );
    }

    #[test]
    fn shared_validator_preserves_native_utf8_byte_keyword() {
        let validators = ToolValidators::compile(&catalog(r#"{"type":"object","properties":{"path":{"type":"string","x-aiperf-max-utf8-bytes":2}}}"#)).unwrap();
        assert!(
            validators
                .validate("read", "{\"path\":\"π\"}".as_bytes())
                .is_ok()
        );
        assert_eq!(
            validators.validate("read", "{\"path\":\"πx\"}".as_bytes()),
            Err(ToolValidationError::SchemaMismatch)
        );
    }

    #[test]
    fn external_schema_retrieval_is_never_enabled_by_feature_unification() {
        assert!(
            ToolValidators::compile(&catalog(r#"{"$ref":"https://example.invalid/tool.json"}"#))
                .is_err()
        );
        assert!(ToolValidators::compile(&catalog("not JSON")).is_err());
    }
}
