// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Renders `docs/rust/cli-options.md` from the live command surface: the
//! dispatch command table for the top-level commands, and the decorated
//! profile clap command for the full option reference.
//!
//! It also renders `docs/rust/config-v2-options.md`, the Config v2 key reference,
//! from the canonical option declarations.
//!
//! From the repository root, regenerate with `make -C rust generate-cli-docs`
//! after changing help text; check freshness with `make -C rust check-cli-docs`.

use anyhow::Result;

/// Render the complete CLI reference as Markdown.
pub fn render_cli_options_markdown() -> Result<String> {
    let mut out = String::from(
        "---\n\
         # SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n\
         # SPDX-License-Identifier: Apache-2.0\n\
         sidebar-title: Command Line Options\n\
         ---\n\
         \n\
         # Command Line Options\n\
         \n\
         This file is generated from the native command surface by `make generate-cli-docs`.\n\
         Do not edit it by hand; update the option declarations and regenerate.\n\
         \n\
         ## `aiperf` Commands\n\
         \n\
         | Command | Description |\n\
         | --- | --- |\n",
    );
    for row in crate::dispatch::command_rows()
        .iter()
        .filter(|row| !row.hidden)
    {
        out.push_str(&format!("| `{}` | {} |\n", row.name, row.about));
    }
    out.push_str(
        "\nEvery command answers `-h`/`--help` on stdout with exit 0. Bare `aiperf` prints the \
         command list. Top-level options: `-h, --help`, `-V, --version`, and \
         `--install-completion [--shell <bash|zsh|fish>] [-o, --output <PATH>]`, which installs \
         the completion script for the shell and, for bash and zsh unless oh-my-zsh already \
         supplies the completion directory, adds its loader to the shell's rc file. `-V`/\
         `--version` are answered wherever they appear on the command line, and a help flag \
         ahead of `--` takes priority over them.\n\
         \n\
         ## `aiperf profile` Options\n",
    );

    let command = crate::profile::docs_reference_command()?;
    // Group by help heading in first-occurrence order, mirroring clap's own
    // help layout; declaration order interleaves headings across fragments.
    let mut groups: Vec<(String, Vec<&clap::Arg>)> = Vec::new();
    for arg in command.get_arguments() {
        if arg.is_hide_set() {
            continue;
        }
        let id = arg.get_id().as_str();
        if id == "help" || id == "version" {
            continue;
        }
        let heading = arg
            .get_help_heading()
            .map(str::to_owned)
            .unwrap_or_else(|| "Options".to_owned());
        match groups.iter_mut().find(|(name, _)| *name == heading) {
            Some((_, args)) => args.push(arg),
            None => groups.push((heading, vec![arg])),
        }
    }
    for (heading, mut args) in groups {
        out.push_str(&format!("\n### {heading}\n"));
        // Within a heading clap sorts by display order (insertion order
        // unless a declaration pins `display_order`).
        args.sort_by_key(|arg| arg.get_display_order());
        for arg in args {
            out.push_str(&render_arg(arg));
        }
    }
    // The Kubernetes profile surface exists only in a `kube` build.
    #[cfg(feature = "kube")]
    {
        out.push_str(
            "\n## `aiperf kube profile` and `aiperf kube generate` Options\n\
             \n\
             Both mount the `aiperf profile` option surface except `--workers-max` (Kubernetes sizes\n\
             workers with `--total-workers`) and the analytical `--dry-run` (use\n\
             `--manifest-dry-run` to preview here). The analytical `--dry-run-ttft-ms`, `--dry-run-itl-ms`,\n\
             and `--dry-run-clock` values are also refused; manifest preview does not simulate\n\
             inference. Both add the Kubernetes options below.\n",
        );
        let kube = crate::profile::kube_docs_reference_command();
        let mut kube_groups: Vec<(String, Vec<&clap::Arg>)> = Vec::new();
        for arg in kube.get_arguments() {
            if arg.is_hide_set() {
                continue;
            }
            let heading = arg
                .get_help_heading()
                .map(str::to_owned)
                .unwrap_or_else(|| "Options".to_owned());
            match kube_groups.iter_mut().find(|(name, _)| *name == heading) {
                Some((_, args)) => args.push(arg),
                None => kube_groups.push((heading, vec![arg])),
            }
        }
        for (heading, mut args) in kube_groups {
            out.push_str(&format!("\n### {heading}\n"));
            args.sort_by_key(|arg| arg.get_display_order());
            for arg in args {
                out.push_str(&render_arg(arg));
            }
        }
    }
    for (path, command) in crate::canonical_options::command_leaf_surfaces() {
        out.push_str(&format!("\n## `{path}` Options\n"));
        for arg in command.get_arguments().filter(|arg| !arg.is_hide_set()) {
            out.push_str(&render_arg(arg));
        }
    }
    // The commands whose clap structs are their single declaration render
    // from the same command trees shell completion uses. Only an `eval` build
    // has the eval tree and only the Unix distributed build the slurm tree.
    let mut trees = Vec::new();
    #[cfg(feature = "eval")]
    trees.push(("aiperf eval".to_owned(), crate::eval::cli_command()));
    trees.extend([
        ("aiperf cache".to_owned(), crate::cache::cli_command()),
        ("aiperf playback".to_owned(), crate::playback::cli_command()),
        ("aiperf graph".to_owned(), crate::graph::cli_command()),
    ]);
    #[cfg(all(feature = "distributed", unix))]
    trees.push((
        "aiperf slurm generate".to_owned(),
        crate::slurm::generate::cli_command(),
    ));
    for (path, command) in trees {
        render_command_tree(&mut out, &path, &command);
    }
    Ok(out)
}

/// Render one clap command's options under its invocation path, then each
/// visible subcommand's, depth first.
fn render_command_tree(out: &mut String, path: &str, command: &clap::Command) {
    let args: Vec<&clap::Arg> = command
        .get_arguments()
        .filter(|arg| !arg.is_hide_set() && !matches!(arg.get_id().as_str(), "help" | "version"))
        .collect();
    if !args.is_empty() {
        out.push_str(&format!("\n## `{path}` Options\n"));
        let mut groups: Vec<(Option<&str>, Vec<&clap::Arg>)> = Vec::new();
        for arg in args {
            let heading = arg.get_help_heading();
            if let Some((_, members)) = groups.iter_mut().find(|(group, _)| *group == heading) {
                members.push(arg);
            } else {
                groups.push((heading, vec![arg]));
            }
        }
        for (heading, members) in groups {
            if let Some(heading) = heading {
                out.push_str(&format!("\n### {heading}\n"));
            }
            for arg in members {
                out.push_str(&render_arg(arg));
            }
        }
    }
    for subcommand in command.get_subcommands().filter(|sub| !sub.is_hide_set()) {
        render_command_tree(
            out,
            &format!("{path} {}", subcommand.get_name()),
            subcommand,
        );
    }
}

/// Render one option: flag spellings, then description, then the metadata
/// lines (short, aliases, default) that apply.
fn render_arg(arg: &clap::Arg) -> String {
    let mut flag = String::new();
    if let Some(long) = arg.get_long() {
        flag.push_str(&format!("`--{long}`"));
    } else {
        flag.push_str(&format!("`{}`", arg.get_id()));
    }
    // clap_derive auto-populates a value name for every field, including
    // valueless `ArgAction::SetTrue` switches, so the presence of a value
    // name alone cannot decide whether a placeholder renders. Key on whether
    // the arg actually accepts a value, mirroring clap's own help: no
    // placeholder for a switch, square brackets when the value may be
    // omitted (`num_args = 0..=1`, e.g. the bool switches that also accept
    // `--flag false`), angle brackets when the value is required.
    let takes_value = arg.get_num_args().map_or_else(
        || {
            matches!(
                arg.get_action(),
                clap::ArgAction::Set | clap::ArgAction::Append
            )
        },
        |range| range.takes_values(),
    );
    if takes_value && let Some(value_name) = arg.get_value_names().and_then(|names| names.first()) {
        let optional = arg
            .get_num_args()
            .is_some_and(|range| range.min_values() == 0);
        if optional {
            flag.push_str(&format!(" `[<{value_name}>]`"));
        } else {
            flag.push_str(&format!(" `<{value_name}>`"));
        }
    }
    let help = arg
        .get_long_help()
        .or_else(|| arg.get_help())
        .map(ToString::to_string)
        .unwrap_or_default();
    let mut out = format!("\n#### {flag}\n\n{help}\n");
    if let Some(short) = arg.get_short() {
        out.push_str(&format!("\n*Short: `-{short}`*\n"));
    }
    let aliases = arg.get_visible_aliases().unwrap_or_default();
    if !aliases.is_empty() {
        let aliases = aliases
            .iter()
            .map(|alias| format!("`--{alias}`"))
            .collect::<Vec<_>>()
            .join(", ");
        out.push_str(&format!("\n*Aliases: {aliases}*\n"));
    }
    let defaults = arg.get_default_values();
    if !defaults.is_empty() {
        let defaults = defaults
            .iter()
            .map(|value| format!("`{}`", value.to_string_lossy()))
            .collect::<Vec<_>>()
            .join(", ");
        out.push_str(&format!("\n*Default: {defaults}*\n"));
    }
    out
}

/// Render the Config v2 key reference as Markdown: every declared key,
/// grouped by section, with its `OptionPath`, accepted spellings, CLI flags,
/// environment variable, and absence policy.
pub fn render_config_v2_options_markdown() -> String {
    use aiperf_core::config::authoring::descriptor::CanonicalAbsencePolicy;
    let mut rows: Vec<_> =
        aiperf_workloads::resolve::options::canonical_options::canonical_option_inventory()
            .iter()
            .filter_map(|descriptor| descriptor.yaml.map(|yaml| (descriptor, yaml)))
            .collect();
    rows.sort_by_key(|(descriptor, _)| descriptor.path);
    let mut out = String::from(
        "---\n\
         # SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n\
         # SPDX-License-Identifier: Apache-2.0\n\
         sidebar-title: Config v2 Options\n\
         ---\n\
         \n\
         # Config v2 Options\n\
         \n\
         This file is generated from the canonical option declarations by `make generate-cli-docs`.\n\
         Do not edit it by hand; update the declarations and regenerate.\n\
         \n\
         Every key also accepts its snake_case/camelCase twin. `[]` marks a list item; a CLI flag\n\
         or environment variable authors the same option. Only declared options appear below:\n\
         the hand-authored Config v2 keys outside the declaration grammar (`dataset`,\n\
         `dataset_streams`, `shadow_replay`, `agent`, `slos`, `agentx_fast`) have no rows here;\n\
         the schema (`aiperf-config.schema.json`) is their reference.\n",
    );
    let mut section = "";
    for (descriptor, yaml) in rows {
        let path = descriptor.path;
        let current = path
            .strip_prefix("benchmark.")
            .map_or(path, |rest| rest.split('.').next().unwrap_or(rest));
        let current = current.split('.').next().unwrap_or(current);
        if current != section {
            section = current;
            out.push_str(&format!(
                "\n## `{section}`\n\n| Option | Keys | CLI | Env | When omitted |\n| --- | --- | --- | --- | --- |\n"
            ));
        }
        let keys = std::iter::once(yaml.canonical)
            .chain(yaml.aliases.iter().copied())
            .map(|key| format!("`{key}`"))
            .collect::<Vec<_>>()
            .join(", ");
        let cli = descriptor
            .cli
            .iter()
            .chain(descriptor.cli_more)
            .map(|cli| format!("`--{}`", cli.long))
            .collect::<Vec<_>>()
            .join(", ");
        let env = descriptor
            .env
            .map(|env| format!("`{}`", env.var))
            .unwrap_or_default();
        let absent = match descriptor.absence {
            CanonicalAbsencePolicy::Required => "required",
            CanonicalAbsencePolicy::Default(_) => "default",
            CanonicalAbsencePolicy::Grouped(_) => "grouped default",
            CanonicalAbsencePolicy::Derived(_) => "derived",
        };
        out.push_str(&format!(
            "| `{path}` | {keys} | {cli} | {env} | {absent} |\n"
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "eval")]
    #[test]
    fn eval_reference_uses_the_same_option_groups_as_leaf_help() {
        let mut document = String::new();
        render_command_tree(&mut document, "aiperf eval", &crate::eval::cli_command());
        assert!(!document.contains("## `aiperf eval` Options"));
        assert!(!document.contains("--lifecycle-request"));
        let run = document
            .split("## `aiperf eval run` Options")
            .nth(1)
            .unwrap();
        let run = run.split("\n## ").next().unwrap();
        for heading in [
            "Input mode",
            "Task selection",
            "Agent and endpoint",
            "Evaluation policy",
            "Preparation and acquisition",
            "Output and lifecycle",
            "Presentation",
        ] {
            assert_eq!(run.matches(&format!("### {heading}\n")).count(), 1, "{run}");
        }
    }

    #[test]
    fn rendered_reference_covers_the_command_table_and_profile_groups() {
        // Building the decorated profile command overflows the stock 2 MiB
        // test-thread stack, so render on a guarded worker like the profile
        // help tests do.
        let worker = std::thread::Builder::new()
            .name("cli-docs-test".to_owned())
            .stack_size(4 * 1024 * 1024)
            .spawn(|| {
                let document = render_cli_options_markdown().expect("render CLI reference");
                assert!(document.contains("| `profile` |"));
                assert!(document.contains("### Endpoint"));
                assert!(document.contains("### Load"));
                assert!(document.contains("#### `--concurrency`"));
                assert!(document.contains("*Aliases: `--endpoint-url`*"));
                // The internal roles stay hidden from the command table.
                assert!(!document.contains("| `worker-group` |"));
                assert!(!document.contains("| `controller` |"));
            })
            .expect("spawn cli docs test worker");
        if let Err(payload) = worker.join() {
            std::panic::resume_unwind(payload);
        }
    }

    #[test]
    fn value_placeholders_match_each_flags_value_cardinality() {
        // Building the decorated profile command overflows the stock 2 MiB
        // test-thread stack, so render on a guarded worker like the profile
        // help tests do.
        let worker = std::thread::Builder::new()
            .name("cli-docs-placeholder-test".to_owned())
            .stack_size(4 * 1024 * 1024)
            .spawn(|| {
                let mut command =
                    crate::profile::docs_reference_command().expect("profile reference command");
                let document = render_cli_options_markdown().expect("render CLI reference");
                // Ground truth for the classification rule itself: clap's own
                // long help renders one representative of each cardinality,
                // so a rule bug mirrored into both render_arg and the
                // surface-wide loop below is still caught here.
                let clap_help = command.render_long_help().to_string();
                let option_line = |flag: &str| {
                    clap_help
                        .lines()
                        .filter(|line| line.trim_start().starts_with('-'))
                        .find(|line| line.contains(flag))
                        .unwrap_or_else(|| panic!("clap long help must list `{flag}`"))
                };
                let dry_run = option_line("--dry-run");
                assert!(
                    !dry_run.contains("--dry-run <") && !dry_run.contains("--dry-run [<"),
                    "clap must render the --dry-run switch with no placeholder: {dry_run}"
                );
                let streaming = option_line("--streaming");
                assert!(
                    streaming.contains("--streaming [<STREAMING>]"),
                    "clap must render --streaming with an optional-value placeholder: {streaming}"
                );
                let concurrency = option_line("--concurrency");
                assert!(
                    concurrency.contains("--concurrency <CONCURRENCY>"),
                    "clap must render --concurrency with a required-value placeholder: {concurrency}"
                );
                // Every visible flag must render its value placeholder the
                // way clap's own help does: no placeholder for a valueless
                // switch, square brackets when the value may be omitted
                // (`--streaming false` bool switches), angle brackets when
                // the value is required. clap_derive auto-populates a value
                // name even for switches, so an unguarded `get_value_names()`
                // check grows a spurious placeholder on every plain switch.
                let mut switch_flags = 0usize;
                let mut optional_value_flags = 0usize;
                let mut required_value_flags = 0usize;
                for arg in command.get_arguments() {
                    if arg.is_hide_set() {
                        continue;
                    }
                    // The option reference deliberately omits the
                    // self-describing help/version flags (they are covered in
                    // prose), matching render_cli_options_markdown; the clap
                    // ground-truth anchors above built this command, which
                    // materialized them.
                    let id = arg.get_id().as_str();
                    if id == "help" || id == "version" {
                        continue;
                    }
                    let flag = arg
                        .get_long()
                        .map(|long| format!("--{long}"))
                        .unwrap_or_else(|| arg.get_id().to_string());
                    let takes_value = arg.get_num_args().map_or_else(
                        || {
                            matches!(
                                arg.get_action(),
                                clap::ArgAction::Set | clap::ArgAction::Append
                            )
                        },
                        |range| range.takes_values(),
                    );
                    if !takes_value {
                        switch_flags += 1;
                        assert!(
                            document.contains(&format!("#### `{flag}`\n")),
                            "valueless switch `{flag}` must render with no placeholder"
                        );
                        assert!(
                            !document.contains(&format!("#### `{flag}` `<"))
                                && !document.contains(&format!("#### `{flag}` `[<")),
                            "valueless switch `{flag}` must not grow a value placeholder"
                        );
                        continue;
                    }
                    // Every value-taking flag on this surface must carry an
                    // explicit value name: the derive supplies one for every
                    // field, so a missing name means a builder-created arg
                    // reached the surface unnamed — fail loudly rather than
                    // silently skipping the flag while the vacuity guards
                    // below stay green. If clap's ID fallback is ever deemed
                    // acceptable, pin it deliberately here and in render_arg.
                    let value_name = arg
                        .get_value_names()
                        .and_then(|names| names.first())
                        .unwrap_or_else(|| {
                            panic!(
                                "value-taking flag `{flag}` has no value name; set one \
                                 explicitly or pin clap's ID fallback in render_arg and here"
                            )
                        });
                    let optional = arg
                        .get_num_args()
                        .is_some_and(|range| range.min_values() == 0);
                    if optional {
                        optional_value_flags += 1;
                        assert!(
                            document.contains(&format!("#### `{flag}` `[<{value_name}>]`")),
                            "optional-value flag `{flag}` must render a square-bracket placeholder"
                        );
                        assert!(
                            !document.contains(&format!("#### `{flag}` `<{value_name}>`")),
                            "optional-value flag `{flag}` must not render an angle-bracket placeholder"
                        );
                    } else {
                        required_value_flags += 1;
                        assert!(
                            document.contains(&format!("#### `{flag}` `<{value_name}>`")),
                            "required-value flag `{flag}` must render an angle-bracket placeholder"
                        );
                    }
                }
                // The surface's bool switches keep this test honest: without
                // at least one flag of each cardinality the loop above
                // proves nothing.
                assert!(
                    switch_flags > 0,
                    "expected at least one valueless switch on the profile surface"
                );
                assert!(
                    optional_value_flags > 0,
                    "expected at least one optional-value flag on the profile surface"
                );
                assert!(
                    required_value_flags > 0,
                    "expected at least one required-value flag on the profile surface"
                );
            })
            .expect("spawn cli docs placeholder test worker");
        if let Err(payload) = worker.join() {
            std::panic::resume_unwind(payload);
        }
    }
}
