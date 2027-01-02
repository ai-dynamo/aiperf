// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Multi-run (`multiRun`/`multi_run`) declaration contract.
//!
//! One implementation of the normalization every AIPerfJob admission surface
//! must agree on: alias canonicalization, Pydantic-lax scalar coercion, and
//! the closed set of routing/declaration refusals. It lives in this crate so
//! the in-cluster admission core (`aiperf`'s `kube_roles`) and the
//! client-side validation core (`validators`) share one resolver instead of
//! drifting independently.

use anyhow::Context;

/// Owning routing/declaration rules. Display preserves trusted local detail;
/// diagnostic() drops authored keys/range values behind a closed rule/code.
pub enum KubeRoutingRefusal {
    Mapping,
    UnknownField(String),
    NumRunsType,
    NumRunsRange(u64),
    CooldownType,
    CooldownRange(f64),
    ConfidenceType,
    ConfidenceRange(f64),
    BooleanType(&'static str),
    MinRuns,
    DuplicateAliases,
    NullDeclaration(&'static str),
    DuplicateField {
        envelope: &'static str,
        snake: &'static str,
        camel: &'static str,
    },
    ProfileSweep,
    ProfileMultiRun(&'static str),
}

impl std::fmt::Debug for KubeRoutingRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KubeRoutingRefusal").finish_non_exhaustive()
    }
}

impl std::error::Error for KubeRoutingRefusal {}

impl std::fmt::Display for KubeRoutingRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Mapping => f.write_str("the declaration must be a mapping of numRuns/convergence settings"),
            Self::UnknownField(key) => write!(f, "unknown field `{key}` (MultiRunConfig is extra=\"forbid\")"),
            Self::NumRunsType => f.write_str("numRuns must be an integer"),
            Self::NumRunsRange(value) => write!(f, "numRuns {value} is outside the allowed range 1..=10"),
            Self::CooldownType => f.write_str("cooldownSeconds must be a number"),
            Self::CooldownRange(value) => write!(f, "cooldownSeconds {value} is outside 0..=86400"),
            Self::ConfidenceType => f.write_str("confidenceLevel must be a number"),
            Self::ConfidenceRange(value) => write!(f, "confidenceLevel {value} must be in the open range (0, 1)"),
            Self::BooleanType(field) => write!(f, "{field} must be a boolean"),
            Self::MinRuns => f.write_str("multiRun.convergence.minRuns must be <= multiRun.numRuns; either lower minRuns or raise numRuns"),
            Self::DuplicateAliases => f.write_str("this config declares both 'multi_run' and 'multiRun'; remove one spelling (Python AIPerf rejects duplicate spellings of the multi-run declaration too)"),
            Self::NullDeclaration(key) => write!(f, "this config declares '{key}:' with no value; a multi-run declaration must be a mapping (numRuns, convergence, ...) or be omitted entirely"),
            Self::DuplicateField { envelope, snake, camel } => write!(f, "this '{envelope}:' declaration uses both '{snake}' and '{camel}' spellings of the same field; remove one (Python AIPerf rejects duplicate spellings too)"),
            Self::ProfileSweep => f.write_str("this config defines a parameter sweep ('sweep:'), but `aiperf kube profile` submits one AIPerfJob; use `aiperf kube sweep -f <config>` or remove the 'sweep:' settings to run once"),
            Self::ProfileMultiRun(key) => write!(f, "this config defines a multi-run workload ('{key}:'), but `aiperf kube profile` submits one AIPerfJob; use `aiperf kube sweep -f <config>` or remove the '{key}:' settings to run once"),
        }
    }
}

impl KubeRoutingRefusal {
    /// Closed field/rule diagnostic; rich authored Display is never forwarded.
    pub fn diagnostic(&self) -> aiperf_core::model::exchange::diagnostics::RejectionDiagnostic {
        use aiperf_core::model::exchange::diagnostics::{
            DiagnosticCode as Code, RejectionDiagnostic as D,
        };
        match self {
            Self::UnknownField(_) => {
                D::with_static_message("multiRun.*", Code::UnknownField, "unknown multi-run field")
            }
            Self::NumRunsRange(_) => D::with_static_message(
                "multiRun.numRuns",
                Code::OutOfRange,
                "numRuns is outside the allowed range 1..=10",
            ),
            Self::CooldownRange(_) => D::with_static_message(
                "multiRun.cooldownSeconds",
                Code::OutOfRange,
                "cooldownSeconds is outside 0..=86400",
            ),
            Self::ConfidenceRange(_) => D::with_static_message(
                "multiRun.confidenceLevel",
                Code::OutOfRange,
                "confidenceLevel must be in the open range (0, 1)",
            ),
            other @ (Self::Mapping
            | Self::NumRunsType
            | Self::CooldownType
            | Self::ConfidenceType
            | Self::BooleanType(_)
            | Self::MinRuns
            | Self::DuplicateAliases
            | Self::NullDeclaration(_)
            | Self::DuplicateField { .. }
            | Self::ProfileSweep
            | Self::ProfileMultiRun(_)) => {
                let (path, code) = match other {
                    Self::NumRunsType => ("multiRun.numRuns", Code::InvalidType),
                    Self::CooldownType => ("multiRun.cooldownSeconds", Code::InvalidType),
                    Self::ConfidenceType => ("multiRun.confidenceLevel", Code::InvalidType),
                    Self::Mapping | Self::BooleanType(_) => ("multiRun", Code::InvalidType),
                    Self::ProfileSweep => ("sweep", Code::Unsupported),
                    Self::ProfileMultiRun(_) => ("multiRun", Code::Unsupported),
                    Self::DuplicateAliases | Self::DuplicateField { .. } | Self::MinRuns => {
                        ("multiRun", Code::Conflict)
                    }
                    _ => ("multiRun", Code::InvalidValue),
                };
                // Remaining variants contain literals/closed table spellings only.
                D {
                    path: path.to_owned(),
                    code,
                    message: Some(other.to_string()),
                }
            }
        }
    }
}

/// Validate MultiRunConfig on sweep/generate surfaces before server pruning
/// could silently turn a malformed declaration into a single trial. Profile
/// instead refuses these bodies through its owning routing rule.
fn validate_multi_run_body(body: &serde_json::Value) -> anyhow::Result<()> {
    if let Some(error) = multi_run_body_error(body) {
        return Err(anyhow::Error::new(error)).context("invalid multi-run declaration");
    }
    Ok(())
}

/// The MultiRunConfig contract as an owning field/rule refusal — the
/// fail-closed twin of the routing predicate, sharing one contract
/// definition. `None` means valid; a null body is the envelope validator's
/// domain and reports valid here.
fn multi_run_body_error(body: &serde_json::Value) -> Option<KubeRoutingRefusal> {
    if body.is_null() {
        return None;
    }
    let Some(map) = body.as_object() else {
        return Some(KubeRoutingRefusal::Mapping);
    };
    if let Some(unknown) = map.keys().find(|key| {
        !MULTI_RUN_FIELDS
            .iter()
            .any(|(snake, camel)| key.as_str() == *snake || key.as_str() == *camel)
            && key.as_str() != "convergence"
    }) {
        return Some(KubeRoutingRefusal::UnknownField(unknown.clone()));
    }
    let field = |snake: &str, camel: &str| map.get(snake).or_else(|| map.get(camel));
    if let Some(num_runs) = field("num_runs", "numRuns") {
        match coerce_json_int(num_runs) {
            Some(value) if (1..=10).contains(&value) => {}
            Some(value) => return Some(KubeRoutingRefusal::NumRunsRange(value)),
            None => return Some(KubeRoutingRefusal::NumRunsType),
        }
    }
    if let Some(cooldown) = field("cooldown_seconds", "cooldownSeconds") {
        match coerce_json_float(cooldown) {
            Some(value) if (0.0..=86400.0).contains(&value) => {}
            Some(value) => return Some(KubeRoutingRefusal::CooldownRange(value)),
            None => return Some(KubeRoutingRefusal::CooldownType),
        }
    }
    if let Some(confidence) = field("confidence_level", "confidenceLevel") {
        match coerce_json_float(confidence) {
            Some(value) if value > 0.0 && value < 1.0 => {}
            Some(value) => return Some(KubeRoutingRefusal::ConfidenceRange(value)),
            None => return Some(KubeRoutingRefusal::ConfidenceType),
        }
    }
    for (snake, camel) in [
        ("set_consistent_seed", "setConsistentSeed"),
        ("vary_seed_per_trial", "varySeedPerTrial"),
        ("disable_warmup_after_first", "disableWarmupAfterFirst"),
    ] {
        if field(snake, camel).is_some_and(|flag| coerce_json_bool(flag).is_none()) {
            return Some(KubeRoutingRefusal::BooleanType(camel));
        }
    }
    // The CEL-level `minRuns <= numRuns` rule cannot exist on the CRD (the
    // fields are typeless number-or-template unions), so the check lives in
    // the materializers: here on the submit path, and in the operator's
    // sweep reconcile (`kube::roles::sweep_num_runs`).
    let num_runs = field("num_runs", "numRuns").and_then(coerce_json_int);
    let min_runs = map
        .get("convergence")
        .and_then(serde_json::Value::as_object)
        .and_then(|convergence| {
            convergence
                .get("minRuns")
                .or_else(|| convergence.get("min_runs"))
        })
        .and_then(coerce_json_int);
    if let (Some(num_runs), Some(min_runs)) = (num_runs, min_runs)
        && min_runs > num_runs
    {
        return Some(KubeRoutingRefusal::MinRuns);
    }
    None
}

/// Documented `MultiRunConfig` scalar fields as (snake, camel) spelling
/// pairs (both spellings parse via the oracle's populate_by_name aliasing).
/// `convergence` is handled separately.
pub const MULTI_RUN_FIELDS: &[(&str, &str)] = &[
    ("num_runs", "numRuns"),
    ("cooldown_seconds", "cooldownSeconds"),
    ("confidence_level", "confidenceLevel"),
    ("set_consistent_seed", "setConsistentSeed"),
    ("vary_seed_per_trial", "varySeedPerTrial"),
    ("disable_warmup_after_first", "disableWarmupAfterFirst"),
];

/// Whether numeric policy expressions still need the canonical renderer.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum MultiRunPhase {
    /// Canonicalize CRD spellings while preserving numeric expressions.
    Authored,
    /// Coerce and validate already-rendered scalar values.
    Resolved,
}

fn numeric_policy_expression(value: &serde_json::Value) -> bool {
    value
        .as_str()
        .is_some_and(|text| text.contains("{{") || text.contains("{%") || text.contains("{#"))
}

/// Normalize aliases and lax values at an explicit authoring phase. Numeric
/// expressions are data until rendering; the resolved phase never exempts them.
pub fn canonical_multi_run_body(
    body: &serde_json::Value,
    phase: MultiRunPhase,
) -> anyhow::Result<serde_json::Value> {
    let mut validation = body.clone();
    if phase == MultiRunPhase::Authored
        && let Some(fields) = validation.as_object_mut()
    {
        for key in [
            "numRuns",
            "num_runs",
            "cooldownSeconds",
            "cooldown_seconds",
            "confidenceLevel",
            "confidence_level",
        ] {
            if fields.get(key).is_some_and(numeric_policy_expression) {
                fields.remove(key);
            }
        }
    }
    validate_multi_run_body(&validation)?;
    let mut canonical = body
        .as_object()
        .context("multiRun must be a mapping")?
        .clone();
    for (snake, camel) in MULTI_RUN_FIELDS {
        // The typed refusal (not a bare message) so the admitted-sweep
        // validator's error-chain downcast keeps the located `multiRun`
        // conflict diagnostic the envelope validator emits for the same
        // body (`validate_multi_run_envelope`).
        if canonical.contains_key(*snake) && canonical.contains_key(*camel) {
            return Err(KubeRoutingRefusal::DuplicateField {
                envelope: "multiRun",
                snake,
                camel,
            }
            .into());
        }
        let Some(value) = canonical
            .remove(*camel)
            .or_else(|| canonical.remove(*snake))
        else {
            continue;
        };
        let value = if phase == MultiRunPhase::Authored
            && matches!(*camel, "numRuns" | "cooldownSeconds" | "confidenceLevel")
            && numeric_policy_expression(&value)
        {
            value
        } else {
            match *camel {
                "numRuns" => serde_json::json!(
                    coerce_json_int(&value).context("multiRun.numRuns must be an integer")?
                ),
                "cooldownSeconds" | "confidenceLevel" if value.is_number() => value,
                "cooldownSeconds" | "confidenceLevel" => serde_json::json!(
                    coerce_json_float(&value).context("multiRun numeric field must be a number")?
                ),
                _ => serde_json::json!(
                    coerce_json_bool(&value).context("multiRun flag must be a boolean")?
                ),
            }
        };
        canonical.insert((*camel).to_owned(), value);
    }
    if let Some(convergence) = canonical
        .get_mut("convergence")
        .and_then(serde_json::Value::as_object_mut)
    {
        if convergence.contains_key("min_runs") && convergence.contains_key("minRuns") {
            return Err(KubeRoutingRefusal::DuplicateField {
                envelope: "multiRun.convergence",
                snake: "min_runs",
                camel: "minRuns",
            }
            .into());
        }
        if let Some(value) = convergence
            .remove("minRuns")
            .or_else(|| convergence.remove("min_runs"))
        {
            convergence.insert(
                "minRuns".to_owned(),
                if phase == MultiRunPhase::Authored && numeric_policy_expression(&value) {
                    value
                } else {
                    serde_json::json!(
                        coerce_json_int(&value)
                            .context("multiRun.convergence.minRuns must be an integer")?
                    )
                },
            );
        }
        // Unlike minRuns, the CRD threshold is a number-only field: authored
        // templates cannot be published here even if a local render would succeed.
        if let Some(value) = convergence
            .get_mut("threshold")
            .filter(|value| !value.is_null())
        {
            *value = serde_json::json!(
                coerce_json_float(value)
                    .context("multiRun.convergence.threshold must be a number")?
            );
        }
    }
    Ok(serde_json::Value::Object(canonical))
}

/// Normalize only the rendered multi-run subtree, without projecting benchmark
/// records through the limited JSON number domain. Job routing consumes the same
/// resolved policy before the canonical decoder validates and drops it.
pub fn normalize_rendered_multi_run(
    document: &mut aiperf_workloads::resolve::options::config::yaml_value::ConfigYamlValue,
    single_run: bool,
) -> anyhow::Result<()> {
    use aiperf_workloads::resolve::options::config::yaml_value::ConfigYamlValue;
    anyhow::ensure!(
        !(document.get("multiRun").is_some() && document.get("multi_run").is_some()),
        "multiRun contains duplicate declaration spellings"
    );
    let Some(key) = ["multiRun", "multi_run"]
        .into_iter()
        .find(|key| document.get(key).is_some())
    else {
        return Ok(());
    };
    let body = document[key].to_plain_value()?;
    let canonical = canonical_multi_run_body(&body, MultiRunPhase::Resolved)?;
    if single_run {
        anyhow::ensure!(
            canonical
                .get("numRuns")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(1)
                <= 1
                && canonical
                    .get("convergence")
                    .is_none_or(serde_json::Value::is_null),
            "AIPerfJob.spec.multiRun must describe one run without convergence. \
             Use kind: AIPerfSweep for multi-run orchestration."
        );
    }
    document[key] = ConfigYamlValue::from_plain_value(canonical);
    Ok(())
}

/// Oracle `requires_multiple_trials` over the shared contract check
/// ([`multi_run_body_error`], B2): repeats or
/// convergence require the sweep controller; a malformed body fails closed
/// (routing refusal on `kube profile`, a field-named validation error on the
/// generate/sweep surfaces). Pydantic's lax coercion applies to value forms
/// (executed: `numRuns: "1"`, `cooldownSeconds: "30"`, `numRuns: 2.0` are all
/// valid inputs). A null body is the envelope validator's domain and
/// does not route.
pub fn requires_multiple_trials(multi_run: &serde_json::Value) -> bool {
    if multi_run_body_error(multi_run).is_some() {
        return true;
    }
    let Some(map) = multi_run.as_object() else {
        return false;
    };
    let num_runs = map
        .get("numRuns")
        .or_else(|| map.get("num_runs"))
        .and_then(coerce_json_int)
        .unwrap_or(1);
    num_runs > 1
        || map
            .get("convergence")
            .is_some_and(|convergence| !convergence.is_null())
}

/// Pydantic-lax integer coercion (executed on the oracle: `"1"` and `1.0`
/// are valid `num_runs`): integers, integral floats, integer strings, and
/// booleans coerce; anything else is invalid.
pub fn coerce_json_int(value: &serde_json::Value) -> Option<u64> {
    match value {
        serde_json::Value::Number(number) => number.as_u64().or_else(|| {
            number
                .as_f64()
                .and_then(|float| (float.fract() == 0.0 && float >= 0.0).then_some(float as u64))
        }),
        serde_json::Value::String(text) => {
            // Pydantic accepts exact decimal integer strings (including a
            // zero-only fraction), not exponent notation or rounded fractions.
            let text = text.trim();
            let integer = if let Some((integer, fraction)) = text.split_once('.') {
                if fraction.is_empty() || !fraction.bytes().all(|byte| byte == b'0') {
                    return None;
                }
                integer
            } else {
                text
            };
            let digits = integer.strip_prefix('+').unwrap_or(integer).as_bytes();
            if digits.is_empty() {
                return None;
            }
            let mut result = 0_u64;
            for (index, byte) in digits.iter().copied().enumerate() {
                if byte.is_ascii_digit() {
                    result = result
                        .checked_mul(10)?
                        .checked_add(u64::from(byte - b'0'))?;
                } else if byte != b'_'
                    || index == 0
                    || index + 1 == digits.len()
                    || !digits[index - 1].is_ascii_digit()
                    || !digits[index + 1].is_ascii_digit()
                {
                    return None;
                }
            }
            Some(result)
        }
        serde_json::Value::Bool(flag) => Some(u64::from(*flag)),
        _ => None,
    }
}

/// Pydantic-lax coercion for the finite, constrained multi-run float leaves.
/// Reject non-finite values before JSON conversion can turn them into null.
pub fn coerce_json_float(value: &serde_json::Value) -> Option<f64> {
    let number = match value {
        serde_json::Value::Number(number) => number.as_f64(),
        serde_json::Value::String(text) => {
            // Pydantic tries trimmed plain text first. Its underscore fallback
            // operates on the original text, including its surrounding whitespace.
            if let Ok(number) = text.trim().parse::<f64>() {
                Some(number)
            } else if text.starts_with('_') || text.ends_with('_') || text.contains("__") {
                None
            } else {
                text.replace('_', "").parse::<f64>().ok()
            }
        }
        serde_json::Value::Bool(flag) => Some(f64::from(u8::from(*flag))),
        _ => None,
    };
    number.filter(|number| number.is_finite())
}

/// Pydantic-lax boolean coercion (executed: `"yes"`, `"y"`, `"n"`, `1.0`,
/// `0.0` are all valid): booleans, 0/1 numbers (integers or integral
/// floats), and pydantic's string forms coerce.
fn coerce_json_bool(value: &serde_json::Value) -> Option<bool> {
    match value {
        serde_json::Value::Bool(flag) => Some(*flag),
        serde_json::Value::Number(number) => {
            if let Some(int) = number.as_u64() {
                match int {
                    0 => Some(false),
                    1 => Some(true),
                    _ => None,
                }
            } else {
                match number.as_f64() {
                    Some(0.0) => Some(false),
                    Some(1.0) => Some(true),
                    _ => None,
                }
            }
        }
        serde_json::Value::String(text) => match text.to_ascii_lowercase().as_str() {
            "true" | "yes" | "y" | "t" | "on" | "1" => Some(true),
            "false" | "no" | "f" | "n" | "off" | "0" => Some(false),
            _ => None,
        },
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{
        MultiRunPhase, canonical_multi_run_body, coerce_json_bool, coerce_json_float,
        coerce_json_int,
    };

    #[test]
    fn float_whitespace_underscore_order_matches_pydantic() {
        for text in [" 0.5 ", "0._5", "0_.5", "5e_-1"] {
            assert_eq!(coerce_json_float(&json!(text)), Some(0.5), "{text:?}");
        }
        for text in [
            " _0.5 ", " _0.5", "0.5_ ", " 0._5 ", "_0.5 ", " 0.5_", " __0.5 ",
        ] {
            assert_eq!(coerce_json_float(&json!(text)), None, "{text:?}");
        }
    }

    #[test]
    fn scalar_coercion_matches_pydantic_lexical_forms() {
        for text in ["1", "1.0", "+1.00", " 1.0 ", "01", "0_1"] {
            assert_eq!(coerce_json_int(&json!(text)), Some(1), "{text}");
        }
        for text in ["1e0", "1.0000000000000001", "1.0_0", "1__0", ".0", "2."] {
            assert_eq!(coerce_json_int(&json!(text)), None, "{text}");
        }
        for text in [" true ", " yes ", "1 "] {
            assert_eq!(coerce_json_bool(&json!(text)), None, "{text}");
        }
        assert_eq!(coerce_json_bool(&json!("YES")), Some(true));
        for (text, expected) in [
            ("1_0.5", 10.5),
            (" 0.5 ", 0.5),
            ("1e-1", 0.1),
            ("1_.0", 1.0),
            ("1._0", 1.0),
            ("1e_1", 10.0),
            ("0._5", 0.5),
            ("0_.5", 0.5),
            ("5e_-1", 0.5),
        ] {
            assert_eq!(coerce_json_float(&json!(text)), Some(expected), "{text}");
        }
        for text in ["_1.0", "1.0_", "1__0.5", "0.__5", "0._.5"] {
            assert_eq!(coerce_json_float(&json!(text)), None, "{text}");
        }
        for body in [
            json!({"numRuns": 1, "num_runs": 1}),
            json!({"unexpected": true}),
            json!({"setConsistentSeed": "invalid"}),
        ] {
            assert!(canonical_multi_run_body(&body, MultiRunPhase::Resolved).is_err());
        }
    }
}
