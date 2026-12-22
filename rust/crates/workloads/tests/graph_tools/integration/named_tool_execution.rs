// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

use aiperf_workloads::graph::tools::named::{
    EchoV1Executor, NamedToolError, NamedToolRegistry, NamedToolSchema,
};
use serde_json::{Value, json};

#[test]
fn exact_echo_selection_schema_and_pure_json_output() {
    let tools = NamedToolRegistry::select(&["echo_v1".to_owned()]).unwrap();
    assert_eq!(tools.declarations().len(), 1);
    let declaration = &tools.declarations()[0];
    assert_eq!(declaration["function"]["name"], "echo_v1");
    assert_eq!(
        declaration["function"]["parameters"],
        serde_json::to_value(EchoV1Executor::schema()).unwrap()
    );
    let checked_in: Value = serde_json::from_str(include_str!(
        "../../../../../contracts/agent-tools/v1/echo_v1.schema.json"
    ))
    .unwrap();
    assert_eq!(declaration["function"]["parameters"], checked_in);
    let arguments = tools
        .validate_call("echo_v1", r#"{"text":"hello \"quoted\" world"}"#)
        .unwrap();
    assert_eq!(
        tools.execute_echo(&arguments).unwrap(),
        json!({"text":"hello \"quoted\" world"})
    );
}

#[test]
fn rejects_unknown_names_schema_keywords_and_unbounded_arguments() {
    assert!(matches!(
        NamedToolRegistry::select(&[]),
        Err(NamedToolError::UnsupportedTool)
    ));
    assert!(matches!(
        NamedToolRegistry::select(&["general_shell_v1".into()]),
        Err(NamedToolError::UnsupportedTool)
    ));
    assert!(matches!(
        NamedToolRegistry::select(&["echo_v1".into(), "echo_v1".into()]),
        Err(NamedToolError::UnsupportedTool)
    ));
    let tools = NamedToolRegistry::select(&["echo_v1".into()]).unwrap();
    for (name, input) in [
        ("unknown", r#"{"text":"x"}"#),
        ("general_shell_v1", r#"{"command":"exit 1"}"#),
        ("echo_v1", r#"{"text":"x","extra":true}"#),
        ("echo_v1", r#"{"command":"echo x"}"#),
        ("echo_v1", r#"{"text":42}"#),
        ("echo_v1", r#"{"text":"first","text":"second"}"#),
        ("echo_v1", r#"{"text":"x""#),
    ] {
        assert!(
            tools.validate_call(name, input).is_err(),
            "{name} unexpectedly accepted"
        );
    }
    assert_eq!(
        tools.validate_call("echo_v1", &json!({"text":"a".repeat(32769)}).to_string()),
        Err(NamedToolError::InvalidArguments)
    );
    assert_eq!(
        tools.validate_call("echo_v1", &" ".repeat(65537)),
        Err(NamedToolError::InvalidArguments)
    );
    assert_eq!(
        tools.execute_echo(&json!({"text":"hi","extra":true})),
        Err(NamedToolError::InvalidArguments)
    );
}

#[test]
fn json_schema_subset_is_closed_and_requires_explicit_object_shape() {
    let good = json!({"type":"object","properties":{"text":{"type":"string"}},"required":["text"],"additionalProperties":false});
    assert!(NamedToolSchema::parse(good.clone()).is_ok());
    let mut variants: Vec<Value> = vec![
        json!({"type":"integer"}),
        json!({"type":"string","maxLength":2}),
        json!({"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}),
        json!({"type":"object","properties":{"text":{"type":"string"}},"required":["text"],"additionalProperties":true}),
        json!({"type":"object","properties":{"text":{"type":"string"}},"required":["oops"],"additionalProperties":false}),
        json!({"type":"object","properties":{"text":{"type":"string"}},"required":["text","text"],"additionalProperties":false}),
    ];
    for keyword in ["properties", "required", "additionalProperties"] {
        let mut leaf = json!({"type":"string"});
        leaf[keyword] = Value::Null;
        variants.push(leaf.clone());
        let mut nested = good.clone();
        nested["properties"]["text"] = leaf;
        variants.push(nested);
        let mut object = good.clone();
        object[keyword] = Value::Null;
        variants.push(object);
    }
    let mut unknown = good;
    unknown["$ref"] = json!("#/definitions/anything");
    variants.push(unknown);
    for variant in variants {
        assert_eq!(
            NamedToolSchema::parse(variant),
            Err(NamedToolError::InvalidSchema)
        );
    }
}
