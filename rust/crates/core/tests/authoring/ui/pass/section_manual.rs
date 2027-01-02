// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! An `apply = manual` section: the endpoint owner's template shape. The
//! generated code emits the closed decoder fragment (a `required` member
//! without the `Option` wrap, so serde's own missing-field rejection fires
//! at decode), the fold-default `<member>_or_default()` accessors, and a
//! validate-only apply — hand consumption owns the store. The generated
//! `#[cfg(test)]` descriptor tests cannot compile under trybuild (fixtures
//! build as bins without `--test`); they are exercised through
//! `aiperf`'s own test build instead. The macro expansion refers to the
//! declaring crate's modules through `crate::` paths, so this fixture
//! supplies minimal stand-ins for the modules `aiperf` provides in
//! production.

use aiperf_core::canonical_options;

/// Stand-in for `aiperf`'s canonical plan module. The manual section's
/// apply validates only, so the resolved struct carries no fields.
#[allow(dead_code)]
mod canonical_plan {
    #[derive(Default)]
    pub(crate) struct Endpoint {}

    pub(crate) enum EndpointOverlay {}

    pub(crate) enum CanonicalOverlay {}
}

mod endpoint {
    use super::canonical_options;

    canonical_options! {
        owner = endpoint;

        section(key = "template", apply = manual);

        /// The response template body (required once the section is
        /// authored).
        #[option(
            yaml(canonical = "template.body"),
            absence = required,
            validate = validate_template_body,
            auto = forbidden,
            samples(
                yaml_valid = ["\"hello {{ text }}\""],
                yaml_invalid = ["\"\""],
            ),
        )]
        template_body: String;

        /// The response field the template renders (fold-default `"text"`).
        #[option(
            yaml(canonical = "template.responseField"),
            absence = default(default_template_response_field),
            validate = accept_any_authored_value,
            auto = forbidden,
            samples(
                yaml_valid = ["\"choices\""],
                yaml_invalid = ["1"],
            ),
        )]
        template_response_field: String;
    }

    /// The fold-default owner: the canonical default cannot drift from the
    /// declaration because hand consumption reads `<member>_or_default()`.
    #[allow(dead_code)]
    pub(crate) fn default_template_response_field() -> String {
        "text".to_owned()
    }

    fn accept_any_authored_value<T>(_: &T) -> anyhow::Result<()> {
        Ok(())
    }

    fn validate_template_body(value: &String) -> anyhow::Result<()> {
        anyhow::ensure!(
            !value.trim().is_empty(),
            "endpoint.template.body must not be empty"
        );
        Ok(())
    }
}

fn main() {
    // The required member decodes bare; the fold-default member stays
    // `Option` and folds through the generated accessor.
    let yaml: endpoint::CanonicalEndpointYaml =
        serde_json::from_str(r#"{"template": {"body": "hello {{ text }}"}}"#).unwrap();
    let template = yaml.template.as_ref().expect("section decodes");
    assert_eq!(template.body, "hello {{ text }}");
    assert_eq!(template.response_field_or_default(), "text");

    let authored: endpoint::CanonicalEndpointYaml =
        serde_json::from_str(r#"{"template": {"body": "hello", "responseField": "choices"}}"#)
            .unwrap();
    let template = authored.template.as_ref().expect("section decodes");
    assert_eq!(template.response_field_or_default(), "choices");

    // A section missing the required member fails at decode: serde's own
    // missing-field rejection, not a hand-written finalizer.
    let missing = serde_json::from_str::<endpoint::CanonicalEndpointYaml>(
        r#"{"template": {"responseField": "choices"}}"#,
    );
    assert!(
        missing.is_err(),
        "a required member emits no #[serde(default)]"
    );

    // The generated apply validates only: the required member
    // unconditionally, the fold-default member when authored.
    let invalid: endpoint::CanonicalEndpointYaml =
        serde_json::from_str(r#"{"template": {"body": "  "}}"#).unwrap();
    let message = format!(
        "{:#}",
        invalid
            .apply(&mut canonical_plan::Endpoint::default())
            .err()
            .expect("expected rejection")
    );
    assert!(message.contains("endpoint.template.body"));

    let valid: endpoint::CanonicalEndpointYaml =
        serde_json::from_str(r#"{"template": {"body": "hello"}}"#).unwrap();
    valid
        .apply(&mut canonical_plan::Endpoint::default())
        .unwrap();
    let absent: endpoint::CanonicalEndpointYaml = serde_json::from_str(r"{}").unwrap();
    absent
        .apply(&mut canonical_plan::Endpoint::default())
        .unwrap();

    // Inventory: two member descriptors plus the section's own entry, whose
    // absence is the documentary section-key policy record (no CLI switch).
    assert_eq!(endpoint::ENDPOINT_CANONICAL_OPTIONS.len(), 3);
    let section = &endpoint::ENDPOINT_CANONICAL_OPTIONS[2];
    assert_eq!(section.field, "template");
    assert_eq!(section.rust_type, "CanonicalEndpointTemplateYaml");
    assert!(section.cli.is_none());
    assert!(matches!(
        section.absence,
        aiperf_core::config::authoring::descriptor::CanonicalAbsencePolicy::Grouped("template")
    ));
    assert_eq!(
        endpoint::ENDPOINT_CANONICAL_SECTIONS,
        &[("template", &[][..])]
    );
}
