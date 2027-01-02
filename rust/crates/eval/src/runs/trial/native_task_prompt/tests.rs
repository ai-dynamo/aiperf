// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native prompt preparation and the private PyYAML skill-metadata projection,
//! over the framed fake task runtime and pinned-interpreter fixtures.

use std::collections::BTreeMap;

use super::*;
use crate::execution::task_runtime::{
    EvalTaskFactory, OpenTaskBudget, TaskAdmissionRequest,
    test_support::{FakeCommand, FakeMechanism},
};
use crate::model::wire::task::runtime::TaskRole;
use aiperf_workloads::agent::api::environment::{
    EnvLabel, EnvironmentOpenContext, EnvironmentReaper, ResolvedEnvironmentSpec,
};

#[tokio::test(flavor = "current_thread")]
async fn native_preparation_consumes_task_stdout_without_model_output_cuts() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let clock: Rc<dyn Clock> = std::rc::Rc::new(aiperf_core::clock::SimClock::new());
            let reaper = EnvironmentReaper::new(clock.clone(), 4, 1_000_000_000);
            let label = EnvLabel::new("native-skill-prompt").unwrap();
            let spec = ResolvedEnvironmentSpec {
                image_platform: None,
                accelerators: Default::default(),
                image: "sha256:fake-image".to_owned(),
                workdir: "/only-in-task".to_owned(),
                environment: BTreeMap::new(),
                secret_environment: BTreeMap::new(),
                network_lease: "none".to_owned(),
                user: Some("0".to_owned()),
                cpus: None,
                memory_bytes: None,
                workspace: None,
            };
            let factory = EvalTaskFactory::new(Rc::new(fake.clone()));
            let admitted = factory
                .admit(TaskAdmissionRequest {
                    source_install: None,
                    topology: None,
                    spec: &spec,
                    label: &label,
                    task_id: "native-skill-prompt",
                    execution: None,
                    role: TaskRole::Agent,
                })
                .unwrap();
            let opened = factory
                .open_task(
                    &admitted,
                    EnvironmentOpenContext {
                        reaper: &reaper,
                        clock: &clock,
                        label: &label,
                        agent_deadline: None,
                    },
                    OpenTaskBudget::CurrentV1(Deadline::from_timeout(
                        clock.clone(),
                        Duration::from_secs(2),
                    )),
                )
                .await
                .unwrap();
            let authored = "keep original task";
            assert!(
                prepare(&opened.task, clock.clone(), authored, &[], None, None)
                    .await
                    .unwrap()
                    .is_none()
            );
            assert!(fake.commands().is_empty());
            let expired = Deadline::from_timeout(clock.clone(), Duration::ZERO);
            assert_eq!(
                prepare(
                    &opened.task,
                    clock.clone(),
                    authored,
                    &[],
                    Some("/only-in-task/skills"),
                    Some(&expired),
                )
                .await
                .unwrap_err(),
                PreparationError::AllowanceExpired,
            );
            assert!(fake.commands().is_empty());

            let description = "full task metadata ".repeat(8000);
            fake.push_command(FakeCommand::default());
            fake.push_command(FakeCommand {
                stdout: b"/only-in-task/skills/a/SKILL.md\n/only-in-task/skills/z/SKILL.md\n"
                    .to_vec(),
                ..Default::default()
            });
            fake.push_command(FakeCommand {
                stdout: format!("---\nname: a\ndescription: '{description}'\n---\nBody")
                    .into_bytes(),
                ..Default::default()
            });
            fake.push_command(FakeCommand {
                stdout: b"---\nname: z\ndescription: Last skill\n---\n".to_vec(),
                ..Default::default()
            });
            let instruction = prepare(
                &opened.task,
                clock.clone(),
                authored,
                &[server(McpTransport::Sse)],
                Some("/only-in-task/skills"),
                None,
            )
            .await
            .unwrap()
            .unwrap();
            assert!(instruction.contains(&description));
            assert!(
                instruction.find("MCP Servers:").unwrap()
                    < instruction.find("<available_skills>").unwrap()
            );
            assert!(
                instruction.find("<name>a</name>").unwrap()
                    < instruction.find("<name>z</name>").unwrap()
            );
            let commands = fake.commands();
            assert_eq!(commands.len(), 4);
            assert!(
                commands
                    .iter()
                    .all(|command| command.purpose == CommandPurpose::Harness)
            );
            assert_eq!(
                commands[0].argv,
                [
                    "/bin/sh",
                    "-c",
                    "test -d \"$1\"",
                    "native-skills",
                    "/only-in-task/skills"
                ]
            );
            assert_eq!(
                commands[1].argv,
                [
                    "/bin/sh",
                    "-c",
                    "find \"$1\" -mindepth 2 -maxdepth 2 -name SKILL.md -type f | sort",
                    "native-skills",
                    "/only-in-task/skills",
                ]
            );
            assert_eq!(
                commands[2].argv,
                ["cat", "--", "/only-in-task/skills/a/SKILL.md"]
            );
            assert_eq!(
                commands[3].argv,
                ["cat", "--", "/only-in-task/skills/z/SKILL.md"]
            );
            assert_eq!(authored, "keep original task");

            // Docker's errors='replace' keeps a valid skill with malformed
            // bytes in its body/description. A lossy filename fails only its
            // own cat, and must not erase the unrelated valid skill.
            fake.push_command(FakeCommand::default());
            fake.push_command(FakeCommand {
                stdout: b"/only-in-task/skills/a/SKILL.md\n/only-in-task/skills/bad\xff/SKILL.md\n"
                    .to_vec(),
                ..Default::default()
            });
            fake.push_command(FakeCommand {
                stdout: b"---\nname: replacement\ndescription: 'repair \xff now'\n---\nbody \xff"
                    .to_vec(),
                ..Default::default()
            });
            fake.push_command(FakeCommand {
                exit_code: 1,
                ..Default::default()
            });
            let instruction = prepare(
                &opened.task,
                clock,
                authored,
                &[],
                Some("/only-in-task/skills"),
                None,
            )
            .await
            .unwrap()
            .unwrap();
            assert!(instruction.contains("<description>repair \u{fffd} now</description>"));
            assert_eq!(instruction.matches("<skill>").count(), 1);
            let commands = fake.commands();
            assert_eq!(commands.len(), 8);
            assert_eq!(
                commands[7].argv,
                ["cat", "--", "/only-in-task/skills/bad\u{fffd}/SKILL.md"]
            );
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[test]
fn yaml_differential_fixture_corpus() {
    let fixtures: serde_json::Value = serde_json::from_str(include_str!("fixtures.json")).unwrap();
    let cases = fixtures["cases"].as_array().unwrap();
    assert!(!cases.is_empty(), "differential fixture corpus is empty");
    let mut ids = std::collections::BTreeSet::new();
    let mut mismatches = Vec::new();
    for case in cases {
        let id = case["id"].as_str().unwrap();
        assert!(ids.insert(id), "duplicate differential fixture id: {id}");
        let source = case["skill_md"].as_str().unwrap();
        let observed = match skill_metadata("/task/skills/fixture/SKILL.md", source) {
            Ok(Some(metadata)) => serde_json::json!({
                "kind": "listed", "name": metadata.name, "description": metadata.description,
            }),
            Ok(None) => serde_json::json!({"kind": "skipped"}),
            Err(_) => serde_json::json!({"kind": "error"}),
        };
        println!("{}", serde_json::json!({"id": id, "observed": observed}));
        if observed != case["expected"] {
            mismatches.push((id.to_owned(), observed, case["expected"].clone()));
        }
    }
    assert!(
        mismatches.is_empty(),
        "differential fixture mismatches: {mismatches:#?}"
    );
}

fn server(transport: McpTransport) -> McpServerSpec {
    McpServerSpec {
        name: "task-docs".to_owned(),
        transport,
        command: (transport == McpTransport::Stdio).then(|| "python".to_owned()),
        args: Vec::new(),
        url: (transport != McpTransport::Stdio).then(|| "http://docs/mcp".to_owned()),
        headers: BTreeMap::new(),
    }
}

#[test]
fn discovery_commands_consume_the_retained_agent_phase_deadline() {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let allowance = Deadline::from_phase_timeout(
        clock.clone(),
        crate::model::wire::execution_error::EvalExecutionPhase::Agent,
        Duration::from_secs(3),
    );
    assert_eq!(
        command_window(Some(&allowance)).unwrap(),
        (Duration::from_secs(3), true)
    );
    clock.advance_to(2_000_000_000);
    assert_eq!(
        command_window(Some(&allowance)).unwrap(),
        (Duration::from_secs(1), true)
    );
    clock.advance_to(3_000_000_000);
    assert_eq!(
        command_window(Some(&allowance)),
        Err(PreparationError::AllowanceExpired)
    );
    assert_eq!(
        command_window(None).unwrap(),
        (Duration::from_secs(10), false)
    );
}

#[test]
fn directory_observations_do_not_invent_a_ten_second_command_lifetime() {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let allowance = Deadline::from_phase_timeout(
        clock.clone(),
        crate::model::wire::execution_error::EvalExecutionPhase::Agent,
        Duration::from_secs(30),
    );
    assert_eq!(directory_window(None).unwrap(), Duration::from_secs(60));
    assert_eq!(
        directory_window(Some(&allowance)).unwrap(),
        Duration::from_secs(30)
    );
    clock.advance_to(11_000_000_000);
    assert_eq!(
        directory_window(Some(&allowance)).unwrap(),
        Duration::from_secs(19)
    );
    assert_eq!(
        command_window(Some(&allowance)).unwrap(),
        (Duration::from_secs(10), false)
    );
}

#[test]
fn no_declarations_preserve_authored_instruction_bytes() {
    let authored = "  task\r\nwith unicode λ and trailing whitespace \n";
    let original = authored.to_owned();
    let allocation = original.as_ptr();
    let instruction = instruction_with_skills(mcp_instruction(original, &[]).unwrap(), &[]);
    assert_eq!(instruction, authored);
    assert_eq!(instruction.as_ptr(), allocation);
}

#[test]
fn mcp_metadata_matches_pinned_terminus_prompt_shape() {
    let mut stdio = server(McpTransport::Stdio);
    stdio.name = "task-local".to_owned();
    stdio.args = vec!["-m".to_owned(), "task_server".to_owned()];
    let mut http = server(McpTransport::StreamableHttp);
    http.name = "task-http".to_owned();
    assert_eq!(
        mcp_instruction(
            "instruction".to_owned(),
            &[stdio, server(McpTransport::Sse), http,],
        )
        .unwrap(),
        "instruction\n\nMCP Servers:\nThe following MCP servers are available for this task.\n\
- task-local: stdio transport, command: python -m task_server\n\
- task-docs: sse transport, url: http://docs/mcp\n\
- task-http: streamable-http transport, url: http://docs/mcp\n"
    );
}

#[test]
fn last_mcp_value_wins_at_first_name_position_before_header_gate() {
    let mut replaced = server(McpTransport::Sse);
    replaced
        .headers
        .insert("Authorization".to_owned(), "${TOKEN}".to_owned());
    let mut other = server(McpTransport::Sse);
    other.name = "other".to_owned();
    let final_value = server(McpTransport::Stdio);
    let prompt = mcp_instruction("task".to_owned(), &[replaced, other, final_value]).unwrap();
    assert_eq!(prompt.matches("- task-docs:").count(), 1);
    assert!(prompt.find("- task-docs:").unwrap() < prompt.find("- other:").unwrap());
    assert!(prompt.contains("- task-docs: stdio transport"));
    assert!(!prompt.contains("Authorization"));
}

#[test]
fn mcp_material_precedes_discovered_skills_without_rewriting_authored_source() {
    let authored = "original task";
    let skill = skill_metadata(
        "/task/skills/repair/SKILL.md",
        "---\nname: repair\ndescription: Repair source\n---\n",
    )
    .unwrap()
    .unwrap();
    let instruction = instruction_with_skills(
        mcp_instruction(authored.to_owned(), &[server(McpTransport::Sse)]).unwrap(),
        &[skill],
    );
    assert!(instruction.starts_with(authored));
    assert!(
        instruction.find("MCP Servers:").unwrap() < instruction.find("<available_skills>").unwrap()
    );
    assert!(instruction.contains("<location>/task/skills/repair/SKILL.md</location>"));
    assert_eq!(authored, "original task");
}

#[test]
fn stdio_empty_arguments_retain_pinned_separator() {
    assert!(
        mcp_instruction("task".to_owned(), &[server(McpTransport::Stdio)])
            .unwrap()
            .ends_with("command: python \n")
    );
}

#[test]
fn headers_are_rejected_without_disclosing_names_or_values() {
    let mut registration = server(McpTransport::Sse);
    registration
        .headers
        .insert("X-Private-Token".to_owned(), "${SECRET_TOKEN}".to_owned());
    let error = mcp_instruction("task".to_owned(), &[registration.clone()]).unwrap_err();
    assert!(check_mcp_prompt_support(&[registration]).is_err());
    assert!(!error.contains("X-Private-Token"));
    assert!(!error.contains("SECRET_TOKEN"));
}

#[test]
fn complete_task_discovery_preserves_task_locale_order_without_an_output_cut() {
    let paths = skill_paths("/task/skills/z/SKILL.md\n/task/skills/a/SKILL.md\n");
    assert_eq!(
        paths,
        ["/task/skills/z/SKILL.md", "/task/skills/a/SKILL.md"]
    );
    assert!(skill_paths(" \n\t").is_empty());
    let complete = (0..5000)
        .rev()
        .map(|index| format!("/task/skills/{index:05}/SKILL.md\n"))
        .collect::<String>();
    let paths = skill_paths(&complete);
    assert_eq!(paths.len(), 5000);
    assert_eq!(paths.first().unwrap(), "/task/skills/04999/SKILL.md");
    assert_eq!(paths.last().unwrap(), "/task/skills/00000/SKILL.md");
}

#[test]
fn yaml_frontmatter_supports_quoted_and_folded_text() {
    let metadata = skill_metadata(
        "/task/skills/build/SKILL.md",
        "---\nname: 'build: safely'\ndescription: >-\n  Compile source\n  without losing evidence.\nextra: ignored\n---\nBody",
    )
    .unwrap()
    .unwrap();
    assert_eq!(metadata.name, "build: safely");
    assert_eq!(
        metadata.description,
        "Compile source without losing evidence."
    );
    assert_eq!(metadata.location, "/task/skills/build/SKILL.md");
}

#[test]
fn valid_yaml_frontmatter_fixtures_cover_alias_merge_and_duplicate_keys() {
    // Focused inputs from pinned yaml.safe_load resolution and merge rules;
    // source coverage is not a claim of complete SafeLoader equivalence.
    for (frontmatter, name, description) in [
        (
            "name: &label repair\ndescription: *label",
            "repair",
            "repair",
        ),
        (
            "defaults: &defaults {name: repair, description: Fix source}\n<<: *defaults",
            "repair",
            "Fix source",
        ),
        (
            "first: &first {name: first, description: First map}\nsecond: &second {name: second, description: Second map}\n<<: [*first, *second]",
            "first",
            "First map",
        ),
        (
            "name: earlier\nname: final\ndescription: text",
            "final",
            "text",
        ),
        (
            "defaults: &defaults {name: initial, description: Merged text}\n<<: *defaults\nname: earlier\nname: final",
            "final",
            "Merged text",
        ),
        ("name: 'on'\ndescription: '2026-10-20'", "on", "2026-10-20"),
        (
            "name: λ\ndescription: |\n  first\n  second",
            "λ",
            "first\nsecond",
        ),
    ] {
        let source = format!("---\n{frontmatter}\n---\nBody");
        let metadata = skill_metadata("/task/skills/fixture/SKILL.md", &source)
            .unwrap()
            .unwrap();
        assert_eq!(metadata.name, name);
        assert_eq!(metadata.description, description);
    }
}

#[test]
fn yaml11_valid_plain_strings_are_not_rejected_by_yaml12_numeric_coercion() {
    // PyYAML 6.0.3 requires a decimal point and signed
    // exponent for floats, old-style octal for integers, and ASCII digits.
    for value in [
        "1e0", "1E+2", "08", "0o12", "-.5", "+.5", ".5e0", "1.0e0", "1_000e-2", "tRuE", "nUlL",
        "0:0", "2026-1-1", "١٢",
    ] {
        let source = format!("---\nname: {value}\ndescription: {value}\n---\n");
        let metadata = skill_metadata("/task/skills/plain/SKILL.md", &source)
            .unwrap()
            .unwrap();
        assert_eq!(metadata.name, value);
        assert_eq!(metadata.description, value);
    }
}

#[test]
fn yaml11_plain_boolean_resolution_never_coerces_quoted_or_block_strings() {
    for value in [
        "yes",
        "Yes",
        "YES",
        "on",
        "On",
        "ON",
        "no",
        "off",
        "true",
        "false",
        "null",
        "012",
        "2026-10-20",
    ] {
        for scalar in [
            format!("'{value}'"),
            serde_json::to_string(value).unwrap(),
            format!("|-\n  {value}"),
            format!(">-\n  {value}"),
            format!("!!str {value}"),
        ] {
            let source = format!("---\nname: {scalar}\ndescription: text\n---\n");
            let metadata = skill_metadata("/task/skills/quoted/SKILL.md", &source)
                .unwrap()
                .unwrap();
            assert_eq!(metadata.name, value);
        }
    }
    for value in [
        "no", "No", "NO", "off", "Off", "OFF", "false", "0", "00", "0_0", "0b0", "0x0", "0.0",
        "0.0e+0", "0:0.0",
    ] {
        let source = format!("---\nname: {value}\ndescription: text\n---\n");
        assert_eq!(
            skill_metadata("/task/skills/falsey/SKILL.md", &source)
                .unwrap()
                .unwrap()
                .name,
            ""
        );
    }
    for value in [
        "yes",
        "Yes",
        "YES",
        "on",
        "On",
        "ON",
        "true",
        "123",
        "012",
        "0b1",
        "0x1",
        "1:20",
        "1.0e+0",
        ".5",
        "2026-10-20",
    ] {
        let source = format!("---\nname: {value}\ndescription: text\n---\n");
        assert!(skill_metadata("/task/skills/truthy/SKILL.md", &source).is_err());
    }
}

#[test]
fn yaml_aliases_retain_definition_style_and_merge_keys_retain_their_type() {
    for scalar in ["'on'", "\"on\"", "!!str on", "1e0", "08", "0o12"] {
        let source =
            format!("---\noriginal: &value {scalar}\nname: *value\ndescription: *value\n---\n");
        let metadata = skill_metadata("/task/skills/alias/SKILL.md", &source)
            .unwrap()
            .unwrap();
        let expected = if scalar.contains("on") { "on" } else { scalar };
        assert_eq!(metadata.name, expected);
        assert_eq!(metadata.description, expected);
    }
    let quoted_merge = "---\n'<<': {name: hidden, description: hidden}\n---\n";
    assert!(
        skill_metadata("/task/skills/quoted-merge/SKILL.md", quoted_merge)
            .unwrap()
            .is_none()
    );
    let quoted_merge = "---\n\"<<\": {name: hidden, description: hidden}\nname: visible\ndescription: shown\n---\n";
    assert_eq!(
        skill_metadata("/task/skills/quoted-merge/SKILL.md", quoted_merge)
            .unwrap()
            .unwrap()
            .name,
        "visible"
    );
    let wrong_merge = "---\n'<<': not-a-map\nname: visible\ndescription: shown\n---\n";
    assert!(
        skill_metadata("/task/skills/quoted-merge/SKILL.md", wrong_merge)
            .unwrap()
            .is_some()
    );
    let plain_merge = "---\n<<: not-a-map\nname: visible\ndescription: shown\n---\n";
    assert!(
        skill_metadata("/task/skills/merge/SKILL.md", plain_merge)
            .unwrap()
            .is_none()
    );
}

#[test]
fn yaml_explicit_scalar_tags_keep_constructor_and_string_meanings_distinct() {
    for scalar in [
        "!!int 0o0",
        "!!float 0e0",
        "! 'off'",
        "!!int '9007199254740993:-540431955284459580'",
    ] {
        let source = format!("---\nname: {scalar}\ndescription: text\n---\n");
        assert_eq!(
            skill_metadata("/task/skills/tagged/SKILL.md", &source)
                .unwrap()
                .unwrap()
                .name,
            ""
        );
    }
    for scalar in ["!!int 08", "!!float 1e0", "! 'on'"] {
        let source = format!("---\nname: {scalar}\ndescription: text\n---\n");
        assert!(skill_metadata("/task/skills/tagged/SKILL.md", &source).is_err());
    }
    let alias_key = "---\nkey: &key '<<'\n*key: not-a-map\nname: visible\ndescription: text\n---\n";
    assert_eq!(
        skill_metadata("/task/skills/tagged/SKILL.md", alias_key)
            .unwrap()
            .unwrap()
            .name,
        "visible"
    );
}

#[test]
fn yaml_document_failures_and_recursive_references_do_not_expand_aliases() {
    for body in [
        "name: *missing\ndescription: text",
        "first: &same a\nsecond: &same b\nname: a\ndescription: b",
        "name: !unknown value\ndescription: text",
        "? [unhashable, key]\n: value\nname: a\ndescription: b",
    ] {
        let source = format!("---\n{body}\n---\n");
        assert!(
            skill_metadata("/task/skills/invalid/SKILL.md", &source)
                .unwrap()
                .is_none()
        );
    }
    let recursive_value =
        "---\nextra: &recursive [*recursive]\nname: fine\ndescription: text\n---\n";
    assert!(
        skill_metadata("/task/skills/recursive/SKILL.md", recursive_value)
            .unwrap()
            .is_some()
    );
    let recursive_merge = "---\nbase: &base {<<: *base}\nname: fine\ndescription: text\n---\n";
    assert!(
        skill_metadata("/task/skills/recursive/SKILL.md", recursive_merge)
            .unwrap()
            .is_some()
    );
    let selected_list = "---\nname: &list [*list]\ndescription: text\n---\n";
    assert!(skill_metadata("/task/skills/recursive/SKILL.md", selected_list).is_err());
    let selected_map = "---\n&map {name: label, description: *map}\n---\n";
    assert!(skill_metadata("/task/skills/recursive/SKILL.md", selected_map).is_err());
}

#[test]
fn yaml_destructive_self_and_mutual_merges_preserve_source_snapshots() {
    // SafeConstructor.flatten_mapping deletes a merge pair before descending.
    // A recursive visit sees the map's remaining pairs, not a rejected cycle.
    for (body, name, description) in [
        (
            "&a {<<: *a, name: label, description: text}",
            "label",
            "text",
        ),
        (
            "&a {<<: &b {<<: *a, description: inherited}, name: outer}",
            "outer",
            "inherited",
        ),
        (
            "&a {<<: [*a, {name: fallback, description: inherited}], name: outer}",
            "outer",
            "inherited",
        ),
        (
            "&a {<<: [*a, {name: fallback, description: inherited}], <<: {description: later}, name: outer}",
            "outer",
            "later",
        ),
        (
            "&a {<<: &b {<<: *a, name: b-first, name: b-last, description: inherited}, name: a-first, name: outer}",
            "outer",
            "inherited",
        ),
    ] {
        let source = format!("---\n{body}\n---\n");
        let metadata = skill_metadata("/task/skills/cyclic-merge/SKILL.md", &source)
            .unwrap()
            .unwrap();
        assert_eq!(metadata.name, name);
        assert_eq!(metadata.description, description);
    }
    let empty = "---\n&a {<<: *a}\n---\n";
    assert!(
        skill_metadata("/task/skills/cyclic-merge/SKILL.md", empty)
            .unwrap()
            .is_none()
    );
}

#[test]
fn yaml_value_tag_distinguishes_plain_scalar_from_string_and_mapping_key() {
    // PyYAML resolves a plain scalar '=' to tag:value, for which
    // SafeConstructor has no constructor. Only mapping keys are retagged str.
    let plain = "---\nname: =\ndescription: text\n---\n";
    assert!(
        skill_metadata("/task/skills/value-tag/SKILL.md", plain)
            .unwrap()
            .is_none()
    );
    for scalar in ["'='", "\"=\"", "!!str ="] {
        let source = format!("---\nname: {scalar}\ndescription: text\n---\n");
        assert_eq!(
            skill_metadata("/task/skills/value-tag/SKILL.md", &source)
                .unwrap()
                .unwrap()
                .name,
            "="
        );
    }
    let key = "---\n=: key\nname: label\ndescription: text\n---\n";
    assert_eq!(
        skill_metadata("/task/skills/value-tag/SKILL.md", key)
            .unwrap()
            .unwrap()
            .name,
        "label"
    );
    let alias = "---\n&equal =: key\nname: *equal\ndescription: text\n---\n";
    assert_eq!(
        skill_metadata("/task/skills/value-tag/SKILL.md", alias)
            .unwrap()
            .unwrap()
            .name,
        "="
    );
}

#[test]
fn malformed_or_missing_frontmatter_is_not_a_skill() {
    for source in [
        "# no frontmatter",
        "\n---\nname: x\ndescription: y\n---",
        "---\r\nname: x\r\ndescription: y\r\n---",
        "\u{feff}---\nname: x\ndescription: y\n---",
        "---\nname: x\ndescription: y",
        "---\nname: x\n---",
        "---\ndescription: y\n---",
        "---\n[name, description]\n---",
        "---\nname: [invalid\ndescription: y\n---",
    ] {
        assert!(
            skill_metadata("/task/skills/x/SKILL.md", source)
                .unwrap()
                .is_none()
        );
    }
}

#[test]
fn skills_xml_matches_pinned_indentation_and_escapes_task_metadata() {
    let metadata = skill_metadata(
        "/task/a&b/SKILL.md",
        "---\nname: 'a < b'\ndescription: 'Use > and & safely'\n---\nBody",
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        instruction_with_skills("task".to_owned(), &[metadata]),
        "task\n<available_skills>\n  <skill>\n    <name>a &lt; b</name>\n    \
<description>Use &gt; and &amp; safely</description>\n    \
<location>/task/a&amp;b/SKILL.md</location>\n  </skill>\n</available_skills>"
    );
}

#[test]
fn present_falsey_metadata_is_listed_as_empty_text_not_missing_skill() {
    // Oracle-only ElementTree probe confirms every falsey Python value below
    // serializes as empty text; truthy non-strings fail instead.
    for value in ["null", "false", "0", "0.0", "[]", "{}"] {
        let source = format!("---\nname: {value}\ndescription: {value}\n---\n");
        let metadata = skill_metadata("/task/skills/empty/SKILL.md", &source)
            .unwrap()
            .unwrap();
        let instruction = instruction_with_skills("task".to_owned(), &[metadata]);
        assert!(instruction.contains("\n    <name />\n    <description />\n"));
        assert!(instruction.contains("<location>/task/skills/empty/SKILL.md</location>"));
    }
}

#[test]
fn nonstring_metadata_fails_like_pinned_element_tree_serialization() {
    for field in ["123", "true", "[name]", "{name: value}"] {
        let source = format!("---\nname: {field}\ndescription: text\n---\n");
        let error = skill_metadata("/task/skills/invalid/SKILL.md", &source).unwrap_err();
        assert_eq!(
            error,
            "native skill name or description is not serializable as XML text"
        );
    }
}

#[test]
fn empty_metadata_uses_element_tree_empty_element_shape() {
    let metadata = skill_metadata(
        "/task/skills/empty/SKILL.md",
        "---\nname: ''\ndescription: ''\n---\n",
    )
    .unwrap()
    .unwrap();
    let instruction = instruction_with_skills("task".to_owned(), &[metadata]);
    assert!(instruction.contains("\n    <name />\n    <description />\n"));
}
