// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native Config-v2 public commands.

pub(crate) mod templates_data;

use crate::canonical_options::config_leaves::{
    CanonicalConfigExpandArgs, CanonicalConfigInitArgs, CanonicalConfigValidateArgs,
};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

use aiperf_workloads::static_validation::RunRole;
use anyhow::{Context, Result, bail};
use templates_data::{TEMPLATES, Template};

/// Exercise production template expansion with an optional explicit resource deadline.
#[cfg(feature = "test-util")]
#[doc(hidden)]
#[expect(
    clippy::expect_used,
    reason = "test-util probe: a fixture outside the 64-bit JSON domain is a broken fixture, \
              which must not read as a template refusal"
)]
pub fn probe_expand_templates(
    document: serde_json::Value,
    budget: Option<std::time::Duration>,
) -> Result<serde_json::Value> {
    aiperf_workloads::resolve::options::config::template::with_secret_scrubbing(|| {
        let document =
            aiperf_workloads::resolve::options::config::yaml_value::ConfigYamlValue::from_plain_value(document);
        let expanded = match budget {
            Some(budget) => {
                aiperf_workloads::resolve::options::config::template::expand_config_templates_within(
                    document, budget,
                )
            }
            None => aiperf_workloads::resolve::options::config::template::expand_config_templates(
                document,
            ),
        }?;
        // A conversion failure is a fixture failure, not a template refusal.
        Ok(expanded
            .to_plain_value()
            .expect("test fixtures stay in the 64-bit JSON domain"))
    })
}

/// Exercise production user-file rendering with an optional explicit resource deadline.
#[cfg(feature = "test-util")]
#[doc(hidden)]
pub fn probe_render_user_files(
    entries: Vec<serde_json::Value>,
    context: serde_json::Map<String, serde_json::Value>,
    scope: String,
    budget: Option<std::time::Duration>,
) -> Result<()> {
    aiperf_workloads::resolve::options::user_files::render_user_file_entries_within(
        entries,
        context,
        scope,
        budget
            .unwrap_or(aiperf_workloads::resolve::options::config::template::MAX_TEMPLATE_DURATION),
    )
    .map(|_| ())
}

/// Route Config-v2 commands owned by the native executable.
pub fn run(args: &[String]) -> Result<i32> {
    match args {
        [subcommand, rest @ ..] if subcommand == "init" => init(rest),
        [subcommand, rest @ ..] if subcommand == "validate" => {
            let Some(args) = crate::command_line::parse_canonical::<CanonicalConfigValidateArgs>(
                "aiperf config validate",
                rest,
            )?
            else {
                return Ok(0);
            };
            let config_file = args.config_file.ok_or_else(|| {
                // The top-level error printer already prefixes every message
                // with `aiperf: `, so this message names the command only.
                aiperf_core::terminal::output::usage_error(
                    "config validate requires exactly one Config-v2 file",
                )
            })?;
            validate(&config_file, args.show_env)
        }
        [subcommand, rest @ ..] if subcommand == "expand" => expand(rest),
        [subcommand, ..] if subcommand == "-h" || subcommand == "--help" => print_help(),
        [subcommand, ..] => {
            let _ = aiperf_core::terminal::output::emit_err(&format!(
                "aiperf: unknown config command `{subcommand}`; expected `init`, `validate`, or `expand`\n"
            ));
            Ok(2)
        }
        [] => print_help(),
    }
}

fn print_help() -> Result<i32> {
    aiperf_core::terminal::output::emit(
        "Author, validate, and expand Config-v2 files\n\nUsage: aiperf config <COMMAND> [ARGS...]\n\nCommands:\n  init      Generate a Config-v2 file from a template\n  validate  Validate a Config-v2 file\n  expand    Expand a Config-v2 sweep into per-variation run previews\n\nOptions:\n  -h, --help  Print help\n",
    )?;
    Ok(0)
}

/// `config expand --format` grammar.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum ExpandFormat {
    #[default]
    Text,
    Yaml,
    Json,
}

/// Parse `--format`: text, yaml, or json.
pub(crate) fn parse_expand_format(value: &str) -> std::result::Result<ExpandFormat, String> {
    match value {
        "text" => Ok(ExpandFormat::Text),
        "yaml" => Ok(ExpandFormat::Yaml),
        "json" => Ok(ExpandFormat::Json),
        other => Err(format!(
            "--format must be one of text, yaml, or json (got {other:?})"
        )),
    }
}

/// Parse `config expand` against its declared surface; `None` after help.
fn parse_expand_args(args: &[String]) -> Result<Option<CanonicalConfigExpandArgs>> {
    let Some(parsed) = crate::command_line::parse_canonical::<CanonicalConfigExpandArgs>(
        "aiperf config expand",
        args,
    )?
    else {
        return Ok(None);
    };
    if parsed.config_file.is_none() {
        return Err(expand_requires_config_file());
    }
    Ok(Some(parsed))
}

fn expand_requires_config_file() -> anyhow::Error {
    aiperf_core::terminal::output::usage_error("config expand requires exactly one Config-v2 file")
}

fn expand(args: &[String]) -> Result<i32> {
    let Some(args) = parse_expand_args(args)? else {
        return Ok(0);
    };
    let path = args.config_file.ok_or_else(expand_requires_config_file)?;
    validate_process_environment()?;
    // Keep substitution's record alive through admission, and scrub before
    // printing: print_invalid returns Ok(1), not an error a wrapper can scrub.
    let secrets = aiperf_workloads::resolve::options::config::template::SecretScope::enter();
    let source = match aiperf_workloads::resolve::config::analysis::read_config_v2_bounded(&path) {
        Ok(source) => source,
        // Route the read failure through the same full-cause printer as the
        // other Config-v2 errors, scrubbing substitution secrets first.
        Err(error) => return print_invalid(&secrets.scrub(error)),
    };
    // Decode the envelope `plot:` section exactly where `config validate` does
    // (`validate_with_reporting`), and before the authoring tree is parsed, so
    // both commands report the same first error and name the file. Without it a
    // malformed `plot:` (a number, a sequence, an unknown field, or a path that
    // does not resolve) previewed a variation list while `config validate` and
    // `profile` refused the same document — the preview-accepts-what-execution-
    // refuses failure this module already closes for the direct wire. The
    // shared admission below decodes the same section again; that decode
    // re-resolves and re-reads the referenced plot file but yields the same
    // result, and this placement is what keeps the first error equal.
    if let Err(error) =
        aiperf_workloads::resolve::config::analysis::decode_config_v2_plot(&source, path.parent())
            .with_context(|| format!("parse Config-v2 YAML {}", path.display()))
    {
        return print_invalid(&secrets.scrub(error));
    }
    let document = match aiperf_workloads::resolve::config::analysis::parse_config_v2_tree(&source)
    {
        Ok(document) => document,
        Err(error) => return print_invalid(&secrets.scrub(error)),
    };
    // `sweep.type` is an ordinary Config-v2 scalar, so it can be authored through
    // `${VAR:default}` like any other. The engine substitutes the environment
    // before it materializes, so classification must read the substituted
    // document: reading the raw file text reported `Sweep type: GridSweep` for a
    // templated `zip` sweep and skipped the adaptive-search branch entirely,
    // failing with an internal sweep-validation error instead of the documented
    // exit-2 no-static-expansion notice. The substituted tree is local to this
    // classification; admission and `--show-env` both receive the original
    // source under their own secret-recording scopes.
    let classification = match expand_classification_document(&source) {
        Ok(document) => document,
        Err(error) => return print_invalid(&secrets.scrub(error)),
    };
    let adaptive = classification
        .get("sweep")
        .and_then(|sweep| sweep.get("type"))
        .and_then(aiperf_workloads::resolve::options::config::yaml_value::ConfigYamlValue::as_str)
        == Some("adaptive_search");
    if adaptive {
        // This pipeline reloads the source and owns its printing scope. Let it
        // own the record too: nested scopes deliberately defer scrubbing.
        drop(secrets);
        // Surface fatal config errors first, but suppress the `config validate`
        // success sentence and warnings: the oracle's `config expand` prints
        // only its no-static-expansion notice and exits 2.
        let (status, _) = validate_with_reporting(&path, None, false, false)?;
        if status != 0 {
            return Ok(status);
        }
        let _ = aiperf_core::terminal::output::emit_err(
            "adaptive_search sweeps choose variations dynamically at run time; no static expansion is available. Pass a grid / zip / scenarios / sobol / latin_hypercube sweep to preview.\n",
        );
        return Ok(2);
    }
    let normalized = serde_yaml::to_string(&document)
        .context("normalize Config-v2 YAML")
        .map_err(|error| secrets.scrub(error))?;
    // Keep substitutions and static admission in the same secret scope. A
    // static-only validator may quote an env-substituted credential; return
    // its error through the scope before printing anything, including show-env.
    let checked =
        aiperf_workloads::resolve::options::config::template::with_secret_scrubbing(|| {
            // Materialization runs first so a sweep variation that cannot be
            // materialized names its defect precisely — a scenario overriding a
            // multi-dataset base lists the base datasets and asks for `name:` — and
            // is reported as-is. The base analysis below would answer the same
            // document with a generic envelope refusal and bury that guidance.
            let requests =
                aiperf_workloads::resolve::config::materialize::materialize_config_v2_preview(
                    &normalized,
                )
                .with_context(|| {
                    if document.get("sweep").is_some() {
                        format!("materialize Config-v2 YAML {}", path.display())
                    } else {
                        format!("analyze Config-v2 YAML {}", path.display())
                    }
                })?;
            // Analyze the pre-override base so a base-only defect cannot be
            // repaired by a sweep override, matching `config validate`'s base
            // preparation. This call is the encode/decode round trip only —
            // substitution, base materialization, and a wire encode/decode — and
            // runs no static admission. Admission is the loop below, on every
            // materialized variation; without a sweep, materialization above
            // already prepares the sole base, so that loop admits the base itself.
            // It follows materialization so a variation-level refusal keeps its own
            // diagnostic; a base the decode refuses is still refused here.
            if document.get("sweep").is_some() {
                aiperf_workloads::resolve::config::analysis::analyze_config_v2_source(&source)
                    .with_context(|| format!("analyze Config-v2 YAML {}", path.display()))?;
            }
            // A preview must never accept a run that execution refuses. This is the
            // same shared pair `profile` applies before it spawns its `--execute-v2`
            // child, so `config expand` cannot print a variation that cannot
            // execute — one definition, shared with the wire. The pair is static
            // admission: it resolves an omitted dataset format by reading that
            // source and runs the accuracy-registry, scenario-lock,
            // endpoint-profile and workload checks (`validate_run_static`), but it
            // creates no artifact, binds no listener, loads no dataset for
            // execution and executes nothing. It runs before the `--show-env`
            // render so a refused document emits no preview at all.
            let application = crate::execute_mode::compose_stock_application();
            for (index, variation) in requests.iter().enumerate() {
                let label = variation
                    .request
                    .run
                    .variation
                    .as_ref()
                    .map_or("base", |variation| variation.label.as_str());
                tracing::subscriber::with_default(
                    tracing::subscriber::NoSubscriber::default(),
                    || crate::execute_mode::admit_run_request(&application, &variation.request),
                )
                .with_context(|| {
                    format!("validate variation {index} ({label}) in {}", path.display())
                })?;
            }
            Ok(requests)
        });
    let requests = match checked {
        Ok(requests) => requests,
        Err(error) => return print_invalid(&secrets.scrub(error)),
    };
    if let Some(request) = requests.first() {
        crate::profile::warn_api_key_ignored_with_signing_once(&request.request.run.cfg);
    }
    if args.show_env {
        // `resolved_source_for_show_env` requires an already-substituted source.
        // `analyze_config_v2_source_for_show_env` owns that composition, so this
        // command and `config validate --show-env` cannot diverge on it. The
        // returned snapshot carries the credentials recorded during that
        // substitution past the scope that closes on return, so the renderer
        // can redact the resolved values it prints.
        // The re-serialized document, not the raw file text: `--show-env` has
        // always analyzed the normalized tree here, and admission does not
        // change which text this render reads.
        //
        // The parse runs inside the secret-recording scope for the same reason
        // `expand_classification_document` does: a parse error can echo
        // substituted text, so the scope must cover the whole operation whose
        // diagnostics may carry a credential. A failure goes through
        // `print_invalid` like every other refusal in this command, so it keeps
        // the `aiperf: config invalid:` header and the cause chain instead of
        // escaping as a bare `?`.
        let normalized =
            match aiperf_workloads::resolve::options::config::template::with_secret_scrubbing(
                || {
                    let document =
                        aiperf_workloads::resolve::config::analysis::parse_config_v2_tree(&source)?;
                    serde_yaml::to_string(&document).context("normalize Config-v2 YAML")
                },
            ) {
                Ok(normalized) => normalized,
                Err(error) => return print_invalid(&error),
            };
        let analysis =
            aiperf_workloads::resolve::config::analysis::analyze_config_v2_source_for_show_env(
                &normalized,
            )
            .map_err(|error| secrets.scrub(error))?;
        let output = aiperf_workloads::resolve::options::config::env::render_show_env(
            &analysis.request,
            Some(&analysis.document),
            Some(&path.display().to_string()),
            &analysis.presence,
            &Default::default(),
            false,
            &analysis.yaml_authored_fallbacks,
            &analysis.secrets,
        );
        // The expansion payload below is this command's stdout output. Under
        // `--format json|yaml` that payload is a machine-readable document, so
        // the prose overlay must not precede it on the same stream: writing it
        // to stdout made `aiperf config expand --format json --show-env` emit
        // text that no JSON parser accepts. The overlay is a diagnostic, so it
        // goes to stderr for the machine-readable formats; the text format
        // keeps it on stdout, where it reads as the preamble it is.
        match args.format.unwrap_or_default() {
            ExpandFormat::Text => aiperf_core::terminal::output::emit(&output)?,
            ExpandFormat::Json | ExpandFormat::Yaml => {
                aiperf_core::terminal::output::emit_err(&output)?
            }
        }
    }
    let total = requests.len();
    let selected = if let Some(index) = args.index {
        let Some(selected) = usize::try_from(index)
            .ok()
            .and_then(|index| Some((index, requests.into_iter().nth(index)?)))
        else {
            let _ = aiperf_core::terminal::output::emit_err(&format!(
                "Error: --index {index} out of range; sweep has {total} variation(s).\n"
            ));
            return Ok(1);
        };
        vec![selected]
    } else {
        requests.into_iter().enumerate().collect()
    };
    let full = args.full || args.index.is_some();
    let entries = selected
        .iter()
        .map(|(index, request)| {
            let variation = request.request.run.variation.clone();
            let label = variation
                .as_ref()
                .map_or_else(|| "base".to_owned(), |v| v.label.clone());
            let values = variation.map_or_else(Default::default, |v| v.values);
            let mut entry: Vec<(
                String,
                aiperf_workloads::resolve::options::config::yaml_value::ConfigYamlValue,
            )> = vec![
                (
                    "index".into(),
                    aiperf_workloads::resolve::options::config::yaml_value::ConfigYamlValue::from_plain_value(
                        (*index).into(),
                    ),
                ),
                (
                    "dir_name".into(),
                    aiperf_workloads::resolve::options::config::yaml_value::ConfigYamlValue::from_plain_value(
                        request.dir_name.clone().into(),
                    ),
                ),
                (
                    "label".into(),
                    aiperf_workloads::resolve::options::config::yaml_value::ConfigYamlValue::from_plain_value(
                        label.into(),
                    ),
                ),
                (
                    "values".into(),
                    aiperf_workloads::resolve::options::config::yaml_value::ConfigYamlValue::from_plain_value(
                        serde_json::Value::Object(values.into_iter().collect()),
                    ),
                ),
            ];
            if full {
                // The resolved config's exact text keeps wide recorded
                // identifiers; a plain `to_value` would round them.
                let mut benchmark =
                    aiperf_workloads::resolve::options::config::yaml_value::ConfigYamlValue::parse_json_exact(
                        &serde_json::to_string(&request.request.run.cfg)?,
                    )?;
                prune_nulls(&mut benchmark);
                entry.push(("benchmark".into(), benchmark));
            }
            Ok(aiperf_workloads::resolve::options::config::yaml_value::ConfigYamlValue::Mapping(entry))
        })
        .collect::<Result<Vec<_>>>()?;
    let sweep_type = document_sweep_class(&classification);
    let payload = aiperf_workloads::resolve::options::config::yaml_value::ConfigYamlValue::Mapping(vec![
        (
            "sweep_type".into(),
            aiperf_workloads::resolve::options::config::yaml_value::ConfigYamlValue::from_plain_value(
                sweep_type.into(),
            ),
        ),
        (
            "variations".into(),
            aiperf_workloads::resolve::options::config::yaml_value::ConfigYamlValue::Sequence(entries),
        ),
    ]);
    match args.format.unwrap_or_default() {
        ExpandFormat::Json => {
            aiperf_core::terminal::output::emit(&format!("{}\n", payload.to_json_pretty()))?
        }
        ExpandFormat::Yaml => {
            aiperf_core::terminal::output::emit(&serde_yaml::to_string(&payload)?)?
        }
        ExpandFormat::Text => {
            let variations = payload["variations"].as_sequence().unwrap_or_default();
            let shown = variations.len();
            let mut out = if shown == total {
                let plural = if total == 1 { "" } else { "s" };
                format!("Sweep type: {sweep_type} ({total} variation{plural})\n\n")
            } else {
                format!("Sweep type: {sweep_type} (showing {shown} of {total})\n\n")
            };
            for entry in variations {
                // The oracle prints both as bare scalars
                // (`print(f"[{index}] dir={dir_name}  label={label}")` in
                // `_emit_text`, `src/aiperf/config/cli_runner.py` at
                // a56e9873). `ConfigYamlValue`'s `Display` is JSON text, which
                // quotes a string, so rendering the payload value printed
                // `dir="concurrency_1"` — a JSON literal where the preview is
                // where a user reads the artifact directory name to reuse.
                // Both fields are authored from `String`s above, so read the
                // string back out instead of re-rendering the value.
                let dir_name = entry["dir_name"].as_str().unwrap_or_default();
                let label = entry["label"].as_str().unwrap_or_default();
                out.push_str(&format!(
                    "[{}] dir={dir_name}  label={label}\n",
                    entry["index"]
                ));
                if full {
                    let body = serde_yaml::to_string(&entry["benchmark"])?;
                    for line in body.trim_end().lines() {
                        out.push_str(&format!("    {line}\n"));
                    }
                    out.push('\n');
                }
            }
            aiperf_core::terminal::output::emit(&out)?;
        }
    }
    Ok(0)
}

fn python_sweep_class(kind: &str) -> &'static str {
    match kind {
        "zip" => "ZipSweep",
        "scenarios" => "ScenarioSweep",
        "sobol" | "qmc" => "SobolSweep",
        "latin_hypercube" => "LatinHypercubeSweep",
        _ => "GridSweep",
    }
}

fn document_sweep_class(
    document: &aiperf_workloads::resolve::options::config::yaml_value::ConfigYamlValue,
) -> &'static str {
    document
        .get("sweep")
        .and_then(|sweep| sweep.get("type"))
        .and_then(aiperf_workloads::resolve::options::config::yaml_value::ConfigYamlValue::as_str)
        .map_or("none", python_sweep_class)
}

/// Parse the document `config expand` classifies a sweep from: the source with
/// the Config-v2 environment substituted, which is what the engine materializes.
/// `sweep.type` is an ordinary scalar, so `${VAR:default}` can author it.
///
/// The parse runs inside the secret-recording scope, not just the substitution:
/// a parse error can echo substituted text (a substituted scalar that breaks
/// the YAML grammar), so the scope must cover the whole operation whose
/// diagnostics may carry a credential. This mirrors
/// `analysis::analyze_config_v2_source_for_show_env`, which parses inside the
/// same scope.
fn expand_classification_document(
    source: &str,
) -> Result<aiperf_workloads::resolve::options::config::yaml_value::ConfigYamlValue> {
    aiperf_workloads::resolve::options::config::template::with_secret_scrubbing(|| {
        let substituted =
            aiperf_workloads::resolve::config::render::substitute_config_v2_environment(source)?;
        aiperf_workloads::resolve::config::analysis::parse_config_v2_tree(&substituted)
    })
}

fn prune_nulls(
    value: &mut aiperf_workloads::resolve::options::config::yaml_value::ConfigYamlValue,
) {
    match value {
        aiperf_workloads::resolve::options::config::yaml_value::ConfigYamlValue::Mapping(
            entries,
        ) => {
            entries.retain(|(_, value)| !value.is_null());
            for (_, value) in entries {
                prune_nulls(value);
            }
        }
        aiperf_workloads::resolve::options::config::yaml_value::ConfigYamlValue::Sequence(
            array,
        ) => {
            for value in array {
                prune_nulls(value);
            }
        }
        _ => {}
    }
}

fn init(args: &[String]) -> Result<i32> {
    let Some(args) = parse_init_args(args)? else {
        return Ok(0);
    };
    if usize::from(args.list) + usize::from(args.search.is_some()) > 1 {
        return Err(aiperf_core::terminal::output::usage_error(
            "config init accepts only one of --list or --search",
        ));
    }
    if args.list {
        let templates = TEMPLATES
            .iter()
            .filter(|template| {
                args.category.as_ref().is_none_or(|category| {
                    template
                        .category
                        .to_ascii_lowercase()
                        .contains(&category.to_ascii_lowercase())
                })
            })
            .collect::<Vec<_>>();
        if templates.is_empty() {
            aiperf_core::terminal::output::emit(&format!(
                "No templates in category '{}'.\n",
                args.category.as_deref().unwrap_or_default()
            ))?;
            return Ok(0);
        }
        aiperf_core::terminal::output::emit(&render_templates(
            ordered_templates(templates, None),
            args.verbose,
        ))?;
        aiperf_core::terminal::output::emit(
            "Use 'aiperf config init --template <name>' to generate a template.\n",
        )?;
        return Ok(0);
    }
    if let Some(authored_query) = &args.search {
        let query = authored_query.to_ascii_lowercase();
        let matches = TEMPLATES
            .iter()
            .filter(|template| template_matches(template, &query))
            .collect::<Vec<_>>();
        if matches.is_empty() {
            aiperf_core::terminal::output::emit(&format!(
                "No templates match '{authored_query}'.\nRun 'aiperf config init --list' to see all templates.\n"
            ))?;
        } else {
            aiperf_core::terminal::output::emit(&render_templates(
                ordered_templates(matches, Some(&query)),
                args.verbose,
            ))?;
        }
        return Ok(0);
    }

    let name = args.template.as_deref().ok_or_else(|| {
        aiperf_core::terminal::output::usage_error(
            "config init requires --template <name>, --list, or --search <keyword>",
        )
    })?;
    let template = TEMPLATES
        .iter()
        .find(|template| template.name == name)
        .ok_or_else(|| {
            let available = TEMPLATES
                .iter()
                .map(|template| template.name)
                .collect::<Vec<_>>()
                .join(", ");
            // An unknown template name is a registry-lookup
            // (content-level) failure, not argv syntax — exit 1, matching the
            // oracle (`load_template_content` KeyError →
            // SystemExit(1)) and the exit-code policy's content clause.
            anyhow::anyhow!("unknown template {name:?}; available templates: {available}")
        })?;
    let content = apply_template_overrides(
        &strip_spdx_header(template.content),
        args.model.as_deref(),
        args.url.as_deref(),
    )?;
    if let Some(path) = args.output {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .with_context(|| format!("create config output parent {}", parent.display()))?;
        }
        // The oracle's `config init -o` silently overwrites an
        // existing destination (`output.write_text(content)`).
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .with_context(|| format!("config output {} cannot be created", path.display()))?;
        file.write_all(content.as_bytes())
            .with_context(|| format!("write config output {}", path.display()))?;
        aiperf_core::terminal::output::emit(&format!(
            "Wrote {name} template to {}\n",
            path.display()
        ))?;
    } else {
        aiperf_core::terminal::output::emit(&content)?;
    }
    Ok(0)
}

/// Parse `config init` against its declared surface; `None` after help.
fn parse_init_args(args: &[String]) -> Result<Option<CanonicalConfigInitArgs>> {
    let Some(parsed) = crate::command_line::parse_canonical::<CanonicalConfigInitArgs>(
        "aiperf config init",
        args,
    )?
    else {
        return Ok(None);
    };
    // The oracle reads --category only inside its --list handler,
    // so template and search modes ignore it (probed: exit 0 on the oracle).
    // The --model/--url/--output guard is parity (both engines exit 2 without
    // --template) and stays.
    if parsed.template.is_none()
        && (parsed.model.is_some() || parsed.url.is_some() || parsed.output.is_some())
    {
        return Err(aiperf_core::terminal::output::usage_error(
            "--model, --url, and --output require --template",
        ));
    }
    Ok(Some(parsed))
}

/// Order templates for the grouped listing.
///
/// `--list` groups by category and sorts by name within each category, which is
/// the oracle's registry order (`list_templates` sorts by `(category_rank,
/// name)` and `print_template_table` groups by category).
///
/// `--search` keeps the category grouping but promotes name matches within each
/// category. The oracle's `search_templates` returns name matches first and the
/// remaining matches in registry order, and `print_template_table` groups that
/// list by category, so a name match precedes the other matches of its own
/// category. Sorting only by `(category_rank, name)` here would discard that
/// promotion — the relevance key must survive into the rendered order.
fn ordered_templates<'a>(
    mut templates: Vec<&'a Template>,
    query: Option<&str>,
) -> Vec<&'a Template> {
    match query {
        Some(query) => templates.sort_by_key(|template| {
            (
                template_category_rank(template.category),
                !template.name.to_ascii_lowercase().contains(query),
                template.name,
            )
        }),
        None => templates
            .sort_by_key(|template| (template_category_rank(template.category), template.name)),
    }
    templates
}

/// Render an already-ordered template list, grouping by category. The caller
/// owns the ordering (`ordered_templates`); re-sorting here would silently
/// override the search relevance order.
fn render_templates(templates: Vec<&Template>, verbose: bool) -> String {
    let mut out = String::new();
    let mut category = None;
    for template in templates {
        if category != Some(template.category) {
            if category.is_some() {
                out.push('\n');
            }
            out.push_str(&format!("{}\n", template.category));
            category = Some(template.category);
        }
        if verbose {
            let tags = template_metadata(template.content, "tags").unwrap_or_default();
            let difficulty = template_metadata(template.content, "difficulty").unwrap_or_default();
            out.push_str(&format!(
                "  {:28} {:12} {:24} {}\n",
                template.name, difficulty, tags, template.title
            ));
        } else {
            out.push_str(&format!("  {:28} {}\n", template.name, template.title));
        }
        out.push_str(&format!("    {}\n", template.description));
    }
    out
}

/// Whether `template` matches `query`.
///
/// The whole search surface shares one matching rule, so `kube init --search`
/// cannot drift from `config init --search`. `query` must already be
/// lowercased; both callers lowercase it.
pub(crate) fn template_matches(template: &Template, query: &str) -> bool {
    [
        template.name,
        template.title,
        template.description,
        template.category,
    ]
    .iter()
    .any(|field| field.to_ascii_lowercase().contains(query))
        || ["tags", "features"]
            .iter()
            .filter_map(|field| template_metadata(template.content, field))
            .flat_map(|field| field.split(','))
            .any(|item| item.trim().to_ascii_lowercase().contains(query))
}

fn template_category_rank(category: &str) -> usize {
    [
        "Getting Started",
        "Load Testing",
        "Datasets",
        "Sweep & Multi-Run",
        "Advanced",
        "Multimodal",
        "Specialized Endpoints",
    ]
    .iter()
    .position(|candidate| *candidate == category)
    .unwrap_or(usize::MAX)
}

fn template_metadata<'a>(content: &'a str, field: &str) -> Option<&'a str> {
    let prefix = format!("# {field}: ");
    content.lines().find_map(|line| line.strip_prefix(&prefix))
}

fn strip_spdx_header(content: &str) -> String {
    let mut lines = content.split_inclusive('\n').peekable();
    while lines.peek().is_some_and(|line| line.starts_with("# SPDX-")) {
        lines.next();
    }
    lines.collect()
}

pub(crate) fn apply_template_overrides(
    content: &str,
    model: Option<&str>,
    url: Option<&str>,
) -> Result<String> {
    // An EMPTY `--model`/`--url` means "not supplied", not "set this field to
    // the empty string". The oracle's `build_overrides`
    // (`_cli_runner_templates.py`) gates on
    // truthiness — `if not (model or url): return {}` and then `if model:` /
    // `if url:` — so `--model ""` leaves the template untouched. Substituting
    // `model: ''` instead produces a config that `config validate` rejects
    // while `config init` still exits 0.
    let model = model.filter(|value| !value.is_empty());
    let url = url.filter(|value| !value.is_empty());
    if model.is_none() && url.is_none() {
        return Ok(content.to_owned());
    }
    let document: serde_yaml::Value =
        serde_yaml::from_str(content).context("parse selected template YAML")?;
    let root = document
        .as_mapping()
        .context("selected template YAML must be a mapping")?;
    let benchmark_key = serde_yaml::Value::String("benchmark".to_owned());
    let has_envelope = root
        .get(&benchmark_key)
        .is_some_and(serde_yaml::Value::is_mapping);
    let mut overridden = content.to_owned();

    if let Some(model) = model {
        let model_key = serde_yaml::Value::String("model".to_owned());
        let models_key = serde_yaml::Value::String("models".to_owned());
        let (path, sequence) = if root.contains_key(&model_key) {
            (vec!["model"], false)
        } else if root.contains_key(&models_key) {
            (vec!["models"], true)
        } else if has_envelope {
            let benchmark = root
                .get(&benchmark_key)
                .and_then(serde_yaml::Value::as_mapping)
                .context("selected template benchmark must be a mapping")?;
            if benchmark.contains_key(&model_key) {
                (vec!["benchmark", "model"], false)
            } else if benchmark.contains_key(&models_key) {
                (vec!["benchmark", "models"], true)
            } else {
                (vec!["models"], true)
            }
        } else {
            (vec!["models"], true)
        };
        overridden = set_yaml_string(&overridden, &path, model, sequence)?;
    }

    if let Some(url) = url {
        let endpoint_owner = if has_envelope {
            root.get(&benchmark_key)
                .and_then(serde_yaml::Value::as_mapping)
                .context("selected template benchmark must be a mapping")?
        } else {
            root
        };
        let endpoint_key = serde_yaml::Value::String("endpoint".to_owned());
        let endpoint = endpoint_owner
            .get(&endpoint_key)
            .and_then(serde_yaml::Value::as_mapping);
        let url_key = serde_yaml::Value::String("url".to_owned());
        let mut path = if has_envelope {
            vec!["benchmark", "endpoint"]
        } else {
            vec!["endpoint"]
        };
        let sequence = !endpoint.is_some_and(|endpoint| endpoint.contains_key(&url_key));
        path.push(if sequence { "urls" } else { "url" });
        overridden = set_yaml_string(&overridden, &path, url, sequence)?;
    }

    Ok(overridden)
}

fn set_yaml_string(content: &str, path: &[&str], value: &str, sequence: bool) -> Result<String> {
    let Some(leaf) = path.last() else {
        bail!("template override path must not be empty");
    };
    let mut lines = content
        .split_inclusive('\n')
        .map(str::to_owned)
        .collect::<Vec<_>>();
    if !content.is_empty() && !content.ends_with('\n') {
        let last = content
            .rsplit_once('\n')
            .map_or(content, |(_, last)| last)
            .to_owned();
        if lines.last().is_none_or(|line| line != &last) {
            lines.push(last);
        }
    }
    let mut range = 0..lines.len();
    let mut parent_indent = None;
    for (depth, key) in path.iter().enumerate() {
        let expected_indent = parent_indent.map_or(0, |indent| indent + 2);
        let found = find_yaml_mapping_key(&lines, range.clone(), expected_indent, key);
        let is_leaf = depth + 1 == path.len();
        if let Some(index) = found {
            if is_leaf {
                replace_yaml_value(&mut lines, index, expected_indent, value, sequence)?;
                return Ok(lines.concat());
            }
            range = (index + 1)..yaml_block_end(&lines, index, expected_indent);
            parent_indent = Some(expected_indent);
            continue;
        }

        let insertion = range.end;
        let mut replacement = String::new();
        for (offset, missing_key) in path[depth..].iter().enumerate() {
            replacement.push_str(&" ".repeat(expected_indent + offset * 2));
            replacement.push_str(missing_key);
            replacement.push_str(":\n");
        }
        let leaf_indent = expected_indent + (path.len() - depth - 1) * 2;
        if sequence {
            replacement.push_str(&" ".repeat(leaf_indent + 2));
            replacement.push_str("- ");
        } else {
            replacement.push_str(&" ".repeat(leaf_indent));
            replacement.push_str(leaf);
            replacement.push_str(": ");
        }
        if sequence {
            replacement.push_str(&yaml_scalar(value)?);
            replacement.push('\n');
        } else {
            // The leaf mapping line was already emitted above; replace it with
            // its scalar form instead of adding a duplicate key.
            let leaf_prefix = format!("{}{leaf}:\n", " ".repeat(leaf_indent));
            let scalar_line = format!(
                "{}{leaf}: {}\n",
                " ".repeat(leaf_indent),
                yaml_scalar(value)?
            );
            replacement = replacement
                .strip_suffix(&leaf_prefix)
                .context("construct template scalar insertion")?
                .to_owned();
            replacement.push_str(&scalar_line);
        }
        lines.insert(insertion, replacement);
        return Ok(lines.concat());
    }
    // The leaf iteration always replaces or inserts and returns.
    bail!("template override path {path:?} was neither replaced nor inserted")
}

fn yaml_scalar(value: &str) -> Result<String> {
    serde_yaml::to_string(&serde_yaml::Value::String(value.to_owned()))
        .context("encode template override scalar")
        .map(|encoded| encoded.trim_end_matches('\n').to_owned())
}

fn find_yaml_mapping_key(
    lines: &[String],
    mut range: std::ops::Range<usize>,
    expected_indent: usize,
    key: &str,
) -> Option<usize> {
    range.find(|index| {
        let line = lines[*index].trim_end_matches(['\r', '\n']);
        let trimmed = line.trim_start_matches(' ');
        line.len() - trimmed.len() == expected_indent
            && !trimmed.starts_with(['#', '-'])
            && trimmed
                .split_once(':')
                .is_some_and(|(candidate, _)| candidate.trim() == key)
    })
}

fn yaml_block_end(lines: &[String], index: usize, indent: usize) -> usize {
    ((index + 1)..lines.len())
        .find(|candidate| {
            let line = lines[*candidate].trim_end_matches(['\r', '\n']);
            let trimmed = line.trim_start_matches(' ');
            !trimmed.is_empty() && line.len() - trimmed.len() <= indent
        })
        .unwrap_or(lines.len())
}

fn replace_yaml_value(
    lines: &mut Vec<String>,
    index: usize,
    indent: usize,
    value: &str,
    sequence: bool,
) -> Result<()> {
    let line = lines[index].trim_end_matches(['\r', '\n']);
    let newline = if lines[index].ends_with("\r\n") {
        "\r\n"
    } else if lines[index].ends_with('\n') {
        "\n"
    } else {
        ""
    };
    let (key, existing) = line
        .split_once(':')
        .context("template override target is not a YAML mapping key")?;
    let inline_comment = existing
        .find(" #")
        .map(|offset| existing[offset..].to_owned())
        .unwrap_or_default();
    let scalar = yaml_scalar(value)?;
    if sequence {
        let end = yaml_block_end(lines, index, indent);
        lines.splice(
            index..end,
            [
                format!("{key}:{inline_comment}{newline}"),
                format!("{}- {scalar}{newline}", " ".repeat(indent + 2)),
            ],
        );
    } else {
        lines[index] = format!("{key}: {scalar}{inline_comment}{newline}");
    }
    Ok(())
}

fn validate(path: &Path, show_env: bool) -> Result<i32> {
    validate_with_reporting(path, None, show_env, true).map(|(status, _)| status)
}

/// Validate process-wide environment settings shared by config authoring surfaces.
fn validate_process_environment() -> Result<()> {
    // Validated here, after argument parsing (help/version paths exit before
    // it): the oracle rejects an invalid value for `config validate` because
    // its settings model loads with the command machinery.
    aiperf_core::transport_http_wire::transport::headers::validate_correlation_header_env()?;
    aiperf_core::transport_http_wire::transport::http_transport::validate_sigv4_reresolve_interval_env()
        .map_err(|error| anyhow::anyhow!(error.to_string()))?;
    aiperf_core::transport_http_wire::config::defaults::validate_http_environment()?;
    // The oracle's settings model parses every documented timing variable at
    // `Environment` initialization regardless of consumption, so an invalid
    // timing override fails here even when no ramp, series, or drain wait
    // runs; values stay lazy.
    aiperf_workloads::timing::validate_timing_env()
        .map_err(|error| anyhow::anyhow!(error.to_string()))?;
    crate::profile::progress::min_update_percent()?;
    Ok(())
}

/// Shared admission and reporting for validate and adaptive expand. Returns
/// the status and admitted finite coordinates. An already-read source prevents
/// reopening expand's input path. `report` gates the success sentence,
/// unknown-env warning and SLO warnings; signing-pair and base proxy-routing
/// warnings remain visible on stderr.
fn validate_with_reporting(
    path: &Path,
    source: Option<&str>,
    show_env: bool,
    report: bool,
) -> Result<(i32, Vec<aiperf_core::protocol::runner_v2::RunRequestV2>)> {
    validate_process_environment()?;
    // One secret scope spans load, decode and static validation so a
    // credential substituted from the environment is redacted from whichever
    // step reports it.
    let application = crate::execute_mode::compose_stock_application();
    let checked =
        aiperf_workloads::resolve::options::config::template::with_secret_scrubbing(|| {
            let text = match source {
                Some(source) => std::borrow::Cow::Borrowed(source),
                None => std::borrow::Cow::Owned(
                    aiperf_workloads::resolve::config::analysis::read_config_v2_bounded(path)?,
                ),
            };
            aiperf_workloads::resolve::config::analysis::decode_config_v2_plot(
                &text,
                path.parent(),
            )
            .with_context(|| format!("parse Config-v2 YAML {}", path.display()))?;
            let analysis =
                aiperf_workloads::resolve::config::analysis::analyze_config_v2_source(&text)
                    .with_context(|| format!("analyze Config-v2 YAML {}", path.display()))?;
            application.validate_run_static(&analysis.request.run, RunRole::InitialPython)?;
            let coordinates = if analysis.requests_adaptive_search {
                Vec::new()
            } else if analysis.has_sweep {
                let coordinates = analysis
                    .static_coordinates()
                    .with_context(|| format!("materialize sweep in {}", path.display()))?;
                for (index, request) in coordinates.iter().enumerate() {
                    let label = request
                        .run
                        .variation
                        .as_ref()
                        .map(|variation| variation.label.as_str())
                        .unwrap_or("base")
                        .to_owned();
                    // A preview must never accept a run that execution refuses. The
                    // base run above reaches the direct-wire rejection through the
                    // encode/decode round trip in `analyze_config_v2_source`, but a
                    // sweep coordinate is materialized here and would otherwise only
                    // get structural validation — so `config validate` would bless a
                    // coordinate that `config expand` and `profile` refuse. Apply the
                    // same static-plus-direct-wire pair the other authoring surfaces
                    // apply.
                    tracing::subscriber::with_default(
                        tracing::subscriber::NoSubscriber::default(),
                        || crate::execute_mode::admit_run_request(&application, request),
                    )
                    .with_context(|| {
                        format!(
                            "validate sweep coordinate {index} ({label}) in {}",
                            path.display()
                        )
                    })?;
                }
                coordinates
            } else {
                vec![analysis.request.clone()]
            };
            Ok((analysis, coordinates))
        });
    let (analysis, coordinates) = match checked {
        Ok(checked) => checked,
        Err(error) => return print_invalid(&error).map(|status| (status, Vec::new())),
    };
    // The pairing warning follows successful validation, matching the oracle's
    // placement at the end of `_validate_sigv4_auth` (an invalid config raises
    // before warning) — and it is the parent CLI's once-per-process emission.
    crate::profile::warn_api_key_ignored_with_signing_once(&analysis.request.run.cfg);
    crate::profile::warn_inactive_allow_empty_content_once(&application, &analysis.request.run.cfg);
    let color = aiperf_core::terminal::color::stderr_color_enabled();
    // An `adaptive_search` sweep has no static coordinates to materialize, but
    // its envelope was already typed and validated during analysis
    // (`validate_and_classify_config_v2_sweep`), and the base run above passed
    // `validate_run_static`. That is exactly the oracle's `validate_config_file`
    // scope: it validates the loaded config and the sweep plan shape, and its
    // caller `run_validate` prints `Configuration valid`. Generated points are
    // chosen at run time, so there is nothing further to validate here.
    //
    // The oracle warns for TTFT and ITL SLOs alike when streaming is disabled,
    // in that order.
    let slos_without_streaming = if report
        && analysis
            .request
            .run
            .cfg
            .endpoint
            .as_ref()
            .is_some_and(|endpoint| !endpoint.streaming)
    {
        analysis
            .request
            .run
            .cfg
            .metrics
            .as_ref()
            .map(|metrics| {
                [
                    ("time_to_first_token", "TTFT"),
                    ("inter_token_latency", "ITL"),
                ]
                .into_iter()
                .filter(|(metric, _)| metrics.slos.contains_key(*metric))
                .map(|(metric, short)| (metric.to_owned(), short))
                .collect::<Vec<_>>()
            })
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    for (metric, short) in &slos_without_streaming {
        if color {
            let _ = aiperf_core::terminal::output::emit_err(&format!(
                "\x1b[1;33mWarning:\x1b[0m slos.{metric} is set but streaming is disabled. {short} measurement requires streaming=true.\n"
            ));
        } else {
            let _ = aiperf_core::terminal::output::emit_err(&format!(
                "Warning: slos.{metric} is set but streaming is disabled. {short} measurement requires streaming=true.\n"
            ));
        }
    }
    if report {
        match slos_without_streaming.len() {
            0 => aiperf_core::terminal::output::emit(&format!(
                "Configuration valid: {}\n",
                path.display()
            ))?,
            count => {
                let plural = if count == 1 { "" } else { "s" };
                aiperf_core::terminal::output::emit(&format!(
                    "Configuration valid with {count} warning{plural}: {}\n",
                    path.display()
                ))?;
            }
        }
    }
    if show_env {
        let analysis = match source {
            Some(source) => {
                aiperf_workloads::resolve::config::analysis::analyze_config_v2_source_for_show_env(
                    source,
                )?
            }
            None => {
                aiperf_workloads::resolve::config::analysis::analyze_config_v2_path_for_show_env(
                    path,
                )?
            }
        };
        let output = aiperf_workloads::resolve::options::config::env::render_show_env(
            &analysis.request,
            Some(&analysis.document),
            Some(&path.display().to_string()),
            &analysis.presence,
            &Default::default(),
            false,
            &analysis.yaml_authored_fallbacks,
            &analysis.secrets,
        );
        aiperf_core::terminal::output::emit(&output)?;
    }
    Ok((0, coordinates))
}

fn print_invalid(error: &anyhow::Error) -> Result<i32> {
    // Print the full cause chain, not just the root — the outer
    // contexts carry the config filename ("analyze Config-v2 YAML <path>",
    // "inspect Config-v2 file <path>") that the bare root cause drops.
    // Continuation lines of a multi-line cause stay indented under the
    // header, as they were under the root-only layout.
    let color = aiperf_core::terminal::color::stderr_color_enabled();
    if color {
        let _ = aiperf_core::terminal::output::emit_err(&format!(
            "\x1b[1;31maiperf: config invalid\x1b[0m: {error}\n"
        ));
    } else {
        let _ =
            aiperf_core::terminal::output::emit_err(&format!("aiperf: config invalid: {error}\n"));
    }
    for cause in error.chain().skip(1) {
        let rendered = cause.to_string();
        let mut lines = rendered.lines();
        if let Some(first) = lines.next() {
            if color {
                let _ = aiperf_core::terminal::output::emit_err(&format!(
                    "  \x1b[2mcaused by:\x1b[0m {first}\n"
                ));
            } else {
                let _ = aiperf_core::terminal::output::emit_err(&format!("  caused by: {first}\n"));
            }
        }
        for line in lines {
            let _ = aiperf_core::terminal::output::emit_err(&format!("  {line}\n"));
        }
    }
    Ok(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Minimal valid Config-v2 base shared by the grouped-seed preview tests.
    ///
    /// These live in the CLI crate, not `aiperf_workloads::resolve::config`, because
    /// materialization needs the command host this crate registers
    /// (`profile.rs`'s `MATERIALIZATION_HOSTS` entry).
    const SEED_BASE: &str = concat!(
        "schemaVersion: \"2.0\"\n",
        "benchmark:\n",
        "  model: mock-model\n",
        "  endpoint: {url: http://localhost:8000}\n",
        "  dataset: {prompts: {isl: 8, osl: 4}}\n",
        "  phases: {type: concurrency, concurrency: 1, requests: 1}\n",
    );

    /// Admission must not reopen a caller's input after its bounded read, and
    /// directory projection must retain the exact checked coordinates.
    #[test]
    fn admission_retains_the_read_snapshot_and_checked_requests() {
        let source = format!(
            "{SEED_BASE}sweep:\n  type: grid\n  parameters:\n    phases.profiling.concurrency: [1, 2]\n"
        );
        let dir = tempfile::tempdir().expect("create config directory");
        let path = dir.path().join("snapshot.yaml");
        std::fs::write(&path, &source).expect("write initial config");
        let snapshot = aiperf_workloads::resolve::config::analysis::read_config_v2_bounded(&path)
            .expect("read the preview source once");
        std::fs::write(&path, "not a valid config").expect("replace the on-disk config");
        let (status, requests) = validate_with_reporting(&path, Some(&snapshot), false, false)
            .expect("admit the snapshot, not the replacement");
        assert_eq!(status, 0);
        assert_eq!(requests.len(), 2);
        let checked = serde_json::to_value(&requests).expect("encode checked requests");
        let preview =
            aiperf_workloads::resolve::config::materialize::config_v2_preview_from_requests(
                requests,
            );
        assert_eq!(preview.len(), 2);
        assert_ne!(preview[0].dir_name, preview[1].dir_name);
        let rendered = preview
            .into_iter()
            .map(|entry| entry.request)
            .collect::<Vec<_>>();
        assert_eq!(
            serde_json::to_value(rendered).expect("encode preview requests"),
            checked
        );
    }

    /// The preview surface (`config expand --show-env`, `config validate
    /// --show-env`) must report the seed the run actually uses. A single-cell
    /// grid sweep is still a grouped run, so the grouped absence policy must
    /// fill the consistent seed here exactly as `profile` does.
    #[test]
    fn show_env_applies_the_grouped_seed_to_a_single_cell_sweep() {
        let source = format!(
            "{SEED_BASE}sweep:\n  type: grid\n  parameters:\n    phases.profiling.concurrency: [1]\n"
        );
        let (request, _presence) =
            aiperf_workloads::resolve::config::analysis::resolved_source_for_show_env(&source)
                .expect("resolve the base coordinate");
        assert_eq!(request.run.random_seed, Some(42));
    }

    /// More than one profile trial is a grouped run even without a sweep.
    #[test]
    fn show_env_applies_the_grouped_seed_to_multiple_trials() {
        let source = format!("{SEED_BASE}multiRun:\n  numRuns: 2\n");
        let (request, _presence) =
            aiperf_workloads::resolve::config::analysis::resolved_source_for_show_env(&source)
                .expect("resolve the base coordinate");
        assert_eq!(request.run.random_seed, Some(42));
    }

    /// An authored seed always wins over the grouped fallback.
    #[test]
    fn show_env_preserves_an_authored_seed() {
        let source = format!("{SEED_BASE}randomSeed: 7\n");
        let (request, _presence) =
            aiperf_workloads::resolve::config::analysis::resolved_source_for_show_env(&source)
                .expect("resolve the base coordinate");
        assert_eq!(request.run.random_seed, Some(7));
    }

    /// `setConsistentSeed: false` is an explicit opt-out: the preview must not
    /// invent a seed the run will not use.
    #[test]
    fn show_env_respects_the_consistent_seed_opt_out() {
        let source = format!(
            "{SEED_BASE}sweep:\n  type: grid\n  parameters:\n    phases.profiling.concurrency: [1]\nmultiRun:\n  setConsistentSeed: false\n"
        );
        let (request, _presence) =
            aiperf_workloads::resolve::config::analysis::resolved_source_for_show_env(&source)
                .expect("resolve the base coordinate");
        assert_eq!(request.run.random_seed, None);
    }

    /// A plain single run is not grouped, so no seed is authored.
    #[test]
    fn show_env_leaves_a_plain_single_run_unseeded() {
        let (request, _presence) =
            aiperf_workloads::resolve::config::analysis::resolved_source_for_show_env(SEED_BASE)
                .expect("resolve the base coordinate");
        assert_eq!(request.run.random_seed, None);
    }

    /// Scenario expansion removes the `sweep` envelope from each coordinate
    /// document. The grouped context must be captured from the authored
    /// document before that, so every executed coordinate still carries the
    /// consistent seed.
    #[test]
    fn scenario_coordinates_carry_the_grouped_seed() {
        let source = format!(
            "{SEED_BASE}sweep:\n  type: scenarios\n  runs:\n    - name: small\n      benchmark: {{model: small}}\n    - name: large\n      benchmark: {{model: large}}\n"
        );
        let requests =
            aiperf_workloads::resolve::config::materialize::materialize_config_v2_static_coordinates(&source)
                .expect("materialize every scenario coordinate");
        assert_eq!(requests.len(), 2);
        for request in &requests {
            assert_eq!(request.run.random_seed, Some(42));
        }
    }

    /// `multiRun` mechanics are authoring templates like every other section,
    /// so they render before the typed decode. Scenario expansion removes the
    /// `sweep` envelope, so this path must not decode `multiRun` from the
    /// *unrendered* document: a literal `numRuns: "{{ 2 }}"` would reach the
    /// numeric decoder as template text and refuse a document the run accepts.
    #[test]
    fn scenario_coordinates_render_templated_multi_run_mechanics() {
        let source = format!(
            "{SEED_BASE}sweep:\n  type: scenarios\n  runs:\n    - name: small\n      benchmark: {{model: small}}\n    - name: large\n      benchmark: {{model: large}}\nmultiRun:\n  numRuns: \"{{{{ 2 }}}}\"\n"
        );
        let requests =
            aiperf_workloads::resolve::config::materialize::materialize_config_v2_static_coordinates(&source)
                .expect("a templated multiRun.numRuns must render before it is decoded");
        assert_eq!(requests.len(), 2);
        for request in &requests {
            assert_eq!(request.run.random_seed, Some(42));
        }
    }

    /// The opt-out is authoring too: a templated `setConsistentSeed: false`
    /// must render before the grouped policy reads it, and the resulting
    /// coordinates must then stay unauthored.
    #[test]
    fn scenario_coordinates_render_a_templated_consistent_seed_opt_out() {
        let source = format!(
            "{SEED_BASE}sweep:\n  type: scenarios\n  runs:\n    - name: small\n      benchmark: {{model: small}}\n    - name: large\n      benchmark: {{model: large}}\nmultiRun:\n  setConsistentSeed: \"{{{{ false }}}}\"\n"
        );
        let requests =
            aiperf_workloads::resolve::config::materialize::materialize_config_v2_static_coordinates(&source)
                .expect("a templated multiRun.setConsistentSeed must render before it is decoded");
        assert_eq!(requests.len(), 2);
        for request in &requests {
            assert_eq!(request.run.random_seed, None);
        }
    }

    #[test]
    fn validate_usage_error_names_the_command_once() {
        // The top-level error printer prefixes every message with `aiperf: `.
        // The usage message must therefore name the command without repeating
        // the program name; it once rendered as
        // "aiperf: aiperf config validate requires exactly one Config-v2 file".
        let error = run(&["validate".to_owned()]).expect_err("a missing file is a usage error");
        assert!(aiperf_core::terminal::output::is_usage_error(&error));
        let message = error.to_string();
        assert_eq!(
            message,
            "config validate requires exactly one Config-v2 file"
        );
    }

    #[test]
    fn expand_args_match_positional_python_surface() {
        let args = vec![
            "sweep.yaml".to_owned(),
            "--full".to_owned(),
            "--index".to_owned(),
            "2".to_owned(),
            "--format".to_owned(),
            "json".to_owned(),
        ];
        let parsed = parse_expand_args(&args)
            .expect("parse expand args")
            .expect("not help");
        assert_eq!(parsed.config_file.as_deref(), Some(Path::new("sweep.yaml")));
        assert!(parsed.full);
        assert_eq!(parsed.index, Some(2));
        assert_eq!(parsed.format, Some(ExpandFormat::Json));
    }

    #[test]
    fn expand_args_allow_negative_index_for_range_diagnostic() {
        let args = vec![
            "sweep.yaml".to_owned(),
            "--index".to_owned(),
            "-1".to_owned(),
        ];
        let parsed = parse_expand_args(&args)
            .expect("parse negative index")
            .expect("not help");
        assert_eq!(parsed.index, Some(-1));
    }

    #[test]
    fn expand_uses_python_sweep_class_names() {
        let fixtures = [
            ("grid", "GridSweep"),
            ("zip", "ZipSweep"),
            ("scenarios", "ScenarioSweep"),
            ("sobol", "SobolSweep"),
            ("qmc", "SobolSweep"),
            ("latin_hypercube", "LatinHypercubeSweep"),
        ];
        for (authored, python) in fixtures {
            assert_eq!(python_sweep_class(authored), python, "fixture {authored}");
        }
        assert_eq!(
            document_sweep_class(
                &aiperf_workloads::resolve::options::config::yaml_value::ConfigYamlValue::from_plain_value(
                    serde_json::json!({})
                )
            ),
            "none",
            "no-sweep fixture"
        );
        assert_eq!(
            document_sweep_class(
                &aiperf_workloads::resolve::options::config::yaml_value::ConfigYamlValue::from_plain_value(
                    serde_json::json!({"sweep": {"type": "adaptive_search"}})
                )
            ),
            "GridSweep",
            "adaptive fixture is validated and refused before serialization"
        );
    }

    #[test]
    fn search_promotes_name_matches_within_a_category() {
        // The oracle's `search_templates` returns name matches first and the
        // remaining matches in registry order; `print_template_table` groups
        // that list by category, so a name match precedes the other matches of
        // its own category. Sorting only by `(category_rank, name)` on the way
        // out discarded that promotion, so `--search load` listed
        // `fixed_schedule` before the name match `multi_url_load_balancing`.
        let query = "load";
        let matches: Vec<&Template> = TEMPLATES
            .iter()
            .filter(|template| template_matches(template, query))
            .collect();
        let ordered = ordered_templates(matches, Some(query));
        let names: Vec<&str> = ordered.iter().map(|template| template.name).collect();
        let name_match = names
            .iter()
            .position(|name| *name == "multi_url_load_balancing")
            .expect("the name match is present");
        let other_match = names
            .iter()
            .position(|name| *name == "fixed_schedule")
            .expect("the other match is present");
        assert!(
            name_match < other_match,
            "search must promote the name match within its category: {names:?}"
        );

        // `--list` keeps plain alphabetical order within the category: the
        // name match does not jump ahead of `fixed_schedule`.
        let listed: Vec<&str> = ordered_templates(
            TEMPLATES
                .iter()
                .filter(|template| template.category == "Load Testing")
                .collect(),
            None,
        )
        .iter()
        .map(|template| template.name)
        .collect();
        let listed_name = listed
            .iter()
            .position(|name| *name == "multi_url_load_balancing")
            .expect("the name match is listed");
        let listed_other = listed
            .iter()
            .position(|name| *name == "fixed_schedule")
            .expect("the other template is listed");
        assert!(
            listed_other < listed_name,
            "--list must stay alphabetical within a category: {listed:?}"
        );
    }

    #[test]
    fn expand_classifies_the_substituted_sweep_type() {
        // `sweep.type` accepts `${VAR:default}` like every other Config-v2
        // scalar. Classification must read the substituted document the engine
        // materializes; reading the raw file text reported `Sweep type:
        // GridSweep` for a templated `zip` sweep. The unset variable keeps the
        // test free of process-environment mutation.
        let source = "schemaVersion: \"2.0\"\n\
             sweep:\n\
             \x20 type: ${AIPERF_TEST_UNSET_EXPAND_SWEEP_KIND:zip}\n\
             \x20 parameters:\n\
             \x20   rate: [10.0, 30.0]\n\
             benchmark:\n\
             \x20 model: m\n\
             \x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\"}\n\
             \x20 dataset: {type: synthetic, entries: 2, prompts: {isl: 8, osl: 4}}\n\
             \x20 phases: {type: concurrency, concurrency: 1, requests: 1}\n";
        let classification =
            expand_classification_document(source).expect("substituted sweep type must parse");
        assert_eq!(
            document_sweep_class(&classification),
            "ZipSweep",
            "a templated sweep type must classify from the substituted document"
        );
        // The raw document still carries the placeholder, which is exactly what
        // made the un-substituted read misclassify it.
        let raw = aiperf_workloads::resolve::config::analysis::parse_config_v2_tree(source)
            .expect("raw fixture must parse");
        assert_eq!(
            document_sweep_class(&raw),
            "GridSweep",
            "the raw document keeps the placeholder, so it is the wrong source to classify from"
        );
    }

    #[test]
    fn expand_takes_the_adaptive_branch_for_a_templated_adaptive_sweep() {
        // A templated `adaptive_search` type must reach the documented
        // no-static-expansion notice and exit 2. Reading the raw document
        // skipped the branch and failed inside static expansion with an
        // internal sweep-validation error (exit 1).
        let directory = tempfile::tempdir().expect("create config directory");
        let path = directory.path().join("adaptive_placeholder.yaml");
        std::fs::write(
            &path,
            "schemaVersion: \"2.0\"\n\
             benchmark:\n\
             \x20 model: m\n\
             \x20 endpoint: {url: \"http://127.0.0.1:9\", type: chat, streaming: true}\n\
             \x20 dataset: {prompts: {isl: 8, osl: 4}}\n\
             \x20 phases: {type: concurrency, concurrency: 1, requests: 1}\n\
             sweep:\n\
             \x20 type: ${AIPERF_TEST_UNSET_EXPAND_ADAPTIVE:adaptive_search}\n\
             \x20 planner: bayesian\n\
             \x20 search_space:\n\
             \x20   - {path: concurrency, lo: 1, hi: 16, kind: int}\n\
             \x20 objectives:\n\
             \x20   - {metric: output_token_throughput, stat: avg, direction: maximize}\n\
             \x20 max_iterations: 20\n",
        )
        .expect("write adaptive placeholder config");
        assert_eq!(
            expand(&[path.to_string_lossy().into_owned()])
                .expect("config expand must accept a substituted adaptive sweep type"),
            2,
            "a templated adaptive_search sweep must take the documented exit-2 notice"
        );
    }

    #[test]
    fn expand_full_benchmark_omits_absent_null_fields() {
        let mut value = aiperf_workloads::resolve::options::config::yaml_value::ConfigYamlValue::from_plain_value(
            serde_json::json!({
                "endpoint": {"url": "http://localhost"},
                "accuracy": null,
                "nested": {"unset": null, "present": true},
                "items": [null, {"unset": null, "value": 1}]
            }),
        );
        prune_nulls(&mut value);
        assert_eq!(
            value,
            aiperf_workloads::resolve::options::config::yaml_value::ConfigYamlValue::from_plain_value(
                serde_json::json!({
                    "endpoint": {"url": "http://localhost"},
                    "nested": {"present": true},
                    "items": [null, {"value": 1}]
                })
            )
        );
    }

    #[test]
    fn expand_show_env_accepts_environment_default_placeholders() {
        // `resolved_source_for_show_env` requires an already-substituted source.
        // The rendered value is asserted here as a direct check of the
        // composition; the end-to-end assertion on the real command's stdout
        // lives in `tests/integration/stats_interval_env.rs`, because
        // `aiperf_core::terminal::output::emit` writes to the process's real
        // stdout and cannot be captured in-process.
        let directory = tempfile::tempdir().expect("create config directory");
        let path = directory.path().join("placeholder.yaml");
        let source = "schemaVersion: \"2.0\"\n\
             benchmark:\n\
             \x20 model: m\n\
             \x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\", timeout: \"${AIPERF_TEST_TIMEOUT_DEFAULT:600.0}\"}\n\
             \x20 dataset: {type: synthetic, entries: 2, prompts: {isl: 8, osl: 4}}\n\
             \x20 phases: {type: concurrency, concurrency: 1, requests: 1}\n\
             \x20 runtime: {stats_interval: \"${AIPERF_TEST_INTERVAL_DEFAULT:1.5}\", ui: dashboard}\n";
        std::fs::write(&path, source).expect("write placeholder config");

        let analysis =
            aiperf_workloads::resolve::config::analysis::analyze_config_v2_source_for_show_env(
                source,
            )
            .expect("substituted source must resolve");
        let rendered = aiperf_workloads::resolve::options::config::env::render_show_env(
            &analysis.request,
            Some(&analysis.document),
            Some(&path.display().to_string()),
            &analysis.presence,
            &Default::default(),
            false,
            &analysis.yaml_authored_fallbacks,
            &analysis.secrets,
        );
        // The substituted value is what distinguishes correct substitution from a decoder
        // made lenient toward placeholder strings; the overlay's source label
        // is not asserted here because it is presence-derived and independent
        // of the substitution.
        let line = rendered
            .lines()
            .find(|line| line.starts_with("runtime.stats_interval"))
            .unwrap_or_else(|| panic!("stats_interval not rendered: {rendered}"));
        assert!(
            line.contains("= 1.5"),
            "the environment default must be substituted: {line}"
        );

        let status = expand(&[path.to_string_lossy().into_owned(), "--show-env".to_owned()])
            .expect("config expand --show-env must accept substituted placeholders");
        assert_eq!(status, 0);
    }

    #[test]
    fn expand_refuses_symlink_config_file() {
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            let directory = tempfile::tempdir().expect("create config directory");
            let target = directory.path().join("target.yaml");
            let link = directory.path().join("link.yaml");
            std::fs::write(
                &target,
                "schemaVersion: \"2.0\"\n\
                 benchmark:\n\
                 \x20 model: m\n\
                 \x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: true}\n\
                 \x20 dataset: {prompts: {isl: 8, osl: 4}}\n\
                 \x20 phases: {type: concurrency, requests: 1, concurrency: 1}\n",
            )
            .expect("write target config");
            symlink(&target, &link).expect("create config symlink");

            let error = aiperf_workloads::resolve::config::analysis::read_config_v2_bounded(&link)
                .expect_err("config expand must reject symlink paths");
            assert!(
                error.to_string().contains("must be a regular file"),
                "unexpected refusal: {error:#}"
            );
            assert_eq!(
                expand(&[link.to_string_lossy().into_owned()])
                    .expect("config expand should report invalid input"),
                1
            );
        }
    }

    #[test]
    fn expand_refuses_a_run_the_direct_wire_refuses() {
        // `runtime.workersMax` is accept-only: it decodes and materializes, and
        // direct protocol-v2 framing refuses it. `config expand` is a preview
        // of runs that execution will frame, so it must refuse the same
        // document with the same message instead of printing a variation that
        // cannot execute.
        for spelling in ["workers_max", "workersMax"] {
            let directory = tempfile::tempdir().expect("create config directory");
            let path = directory.path().join("workers-max.yaml");
            std::fs::write(
                &path,
                format!(
                    "schemaVersion: \"2.0\"\n\
                     benchmark:\n\
                     \x20 model: m\n\
                     \x20 endpoint: {{type: chat, url: \"http://127.0.0.1:8000\", streaming: true}}\n\
                     \x20 dataset: {{prompts: {{isl: 8, osl: 4}}}}\n\
                     \x20 phases: {{type: concurrency, requests: 1, concurrency: 1}}\n\
                     \x20 runtime: {{workers: 4, {spelling}: 8}}\n"
                ),
            )
            .expect("write workers_max config");

            // The document must still materialize: the rejection is the wire
            // contract's, not a decode refusal.
            let text = std::fs::read_to_string(&path).expect("read config");
            let requests =
                aiperf_workloads::resolve::config::materialize::materialize_config_v2_static_coordinates(&text)
                    .expect("workers_max is accept-only: the document materializes");
            let wire_error =
                aiperf_core::protocol::runner_v2::validate_run_request_v2(&requests[0])
                    .expect_err("workers_max is dormant on the direct wire");
            let wire_chain = format!("{wire_error:#}");
            assert!(
                wire_chain.contains("cfg.runtime.workers_max` is not supported"),
                "{spelling} must hit the field's dormant-wire rejection: {wire_chain}"
            );

            assert_eq!(
                expand(&[path.to_string_lossy().into_owned(), "--full".to_owned()])
                    .expect("config expand should report invalid input"),
                1,
                "{spelling} must be refused by config expand, not previewed"
            );
        }
    }

    /// `config expand` previews runs that execution will schedule, so it must
    /// refuse what `profile` refuses. The direct-wire check alone misses every
    /// rule that lives in `Coordinator::validate_run_static`; the accuracy
    /// registry selection is the one reproduced here. `config validate` already
    /// refuses this document and `profile` refuses it before spawning its
    /// `--execute-v2` child, so `config expand` must not print a variation
    /// for it.
    #[test]
    fn expand_refuses_a_run_static_admission_refuses() {
        let directory = tempfile::tempdir().expect("create config directory");
        let document = |accuracy: &str| {
            format!(
                "schemaVersion: \"2.0\"\n\
                 benchmark:\n\
                 \x20 model: m\n\
                 \x20 endpoint: {{type: chat, url: \"http://127.0.0.1:8000\", streaming: true}}\n\
                 \x20 dataset: {{prompts: {{isl: 8, osl: 4}}}}\n\
                 \x20 phases: {{type: concurrency, requests: 1, concurrency: 1}}\n\
                 \x20 accuracy: {accuracy}\n"
            )
        };
        let bogus = directory.path().join("accuracy-bogus.yaml");
        std::fs::write(&bogus, document("{benchmark: not-a-real-benchmark}"))
            .expect("write unregistered accuracy config");

        // Control: `config validate` already refuses this document, so the
        // preview must agree with it rather than with the wire check alone.
        assert_eq!(
            validate(&bogus, false).expect("config validate should report invalid input"),
            1,
            "config validate must refuse an unregistered accuracy benchmark"
        );
        for flag in ["--full", "--show-env"] {
            assert_eq!(
                expand(&[bogus.to_string_lossy().into_owned(), flag.to_owned()])
                    .expect("config expand should report invalid input"),
                1,
                "config expand {flag} must refuse what static admission refuses, not preview it"
            );
        }

        // Control: a registered accuracy id still expands, so the guard cannot
        // be satisfied by making every accuracy document fail.
        let registered = directory.path().join("accuracy-ok.yaml");
        std::fs::write(&registered, document("{benchmark: gsm8k}"))
            .expect("write registered accuracy config");
        assert_eq!(
            expand(&[
                registered.to_string_lossy().into_owned(),
                "--full".to_owned()
            ])
            .expect("config expand must preview a runnable document"),
            0,
            "a registered accuracy benchmark must still preview"
        );
    }

    #[test]
    fn expand_refuses_a_base_document_the_base_decode_refuses() {
        // A grid axis replaces the base `concurrency` scalar in every
        // coordinate, so every coordinate decodes while the base does not.
        // `config validate` and `profile` both decode the base run before
        // anything else; `config expand` materialized only the coordinates and
        // previewed the sweep, so the preview accepted a document both other
        // surfaces refuse (and the oracle's `load_config` refuses too).
        let directory = tempfile::tempdir().expect("create config directory");
        let path = directory.path().join("base-zero.yaml");
        std::fs::write(
            &path,
            "schemaVersion: \"2.0\"\n\
             sweep:\n\
             \x20 type: grid\n\
             \x20 parameters:\n\
             \x20   phases.profiling.concurrency: [1, 2]\n\
             benchmark:\n\
             \x20 model: m\n\
             \x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\"}\n\
             \x20 datasets:\n\
             \x20   - name: default\n\
             \x20     type: synthetic\n\
             \x20     prompts: {isl: 8, osl: 4}\n\
             \x20 phases:\n\
             \x20   - name: profiling\n\
             \x20     type: concurrency\n\
             \x20     concurrency: 0\n\
             \x20     requests: 1\n",
        )
        .expect("write base-zero config");

        // The coordinates themselves decode: the refusal belongs to the base.
        let text = std::fs::read_to_string(&path).expect("read config");
        let requests =
            aiperf_workloads::resolve::config::materialize::materialize_config_v2_static_coordinates(&text)
                .expect("the swept coordinates decode");
        assert_eq!(requests.len(), 2, "the grid axis yields two coordinates");

        assert_eq!(
            validate(&path, false).expect("config validate should report invalid input"),
            1,
            "the base decode refuses the document"
        );
        assert_eq!(
            expand(&[path.to_string_lossy().into_owned()])
                .expect("config expand should report invalid input"),
            1,
            "config expand must refuse a document the base decode refuses, not preview it"
        );
    }

    #[test]
    fn sweep_base_cross_field_failure_survives_valid_coordinate_overrides() {
        let source = "schemaVersion: '2.0'\nbenchmark:\n  model: m\n  endpoint: {type: chat, url: http://127.0.0.1:8000, streaming: true}\n  dataset: {type: synthetic, prompts: {isl: 8, osl: 4}}\n  phases: {name: profiling, type: concurrency, concurrency: 4, requests: 2, prefillConcurrency: 8}\nsweep:\n  type: grid\n  parameters: {phases.profiling.concurrency: [8, 16]}\n";
        let coordinates =
            aiperf_workloads::resolve::config::materialize::materialize_config_v2_static_coordinates(source)
                .expect("both overridden coordinates satisfy the cross-field bound");
        assert_eq!(coordinates.len(), 2);
        let error = aiperf_workloads::resolve::config::analysis::analyze_config_v2_source(source)
            .err()
            .expect("base cross-field admission must still refuse");
        let cause = format!("{error:#}");
        assert!(
            cause.contains("prefill_concurrency (8) cannot exceed concurrency (4)"),
            "{cause}"
        );
    }

    #[test]
    fn validate_refuses_a_scenario_coordinate_the_direct_wire_refuses() {
        // `config validate` reaches the wire rejection for the *base* run through
        // the encode/decode round trip in `analyze_config_v2_source`. A sweep
        // coordinate is materialized separately and only gets structural
        // validation, so a clean base plus a scenario run carrying
        // `runtime.workersMax` must not preview as valid while `config expand`
        // and `profile` refuse it. Every coordinate must carry the same wire
        // check.
        let directory = tempfile::tempdir().expect("create config directory");
        let path = directory.path().join("scenario-workers-max.yaml");
        std::fs::write(
            &path,
            "schemaVersion: \"2.0\"\n\
             benchmark:\n\
             \x20 model: m\n\
             \x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: true}\n\
             \x20 dataset: {prompts: {isl: 8, osl: 4}}\n\
             \x20 phases: {type: concurrency, requests: 1, concurrency: 1}\n\
             \x20 runtime: {workers: 4}\n\
             sweep:\n\
             \x20 type: scenarios\n\
             \x20 runs:\n\
             \x20   - name: clean\n\
             \x20   - name: bad\n\
             \x20     benchmark:\n\
             \x20       runtime: {workers: 4, workersMax: 8}\n",
        )
        .expect("write scenario workers_max config");

        // The clean base alone still validates: the refusal is the coordinate's.
        let clean = directory.path().join("clean.yaml");
        std::fs::write(
            &clean,
            "schemaVersion: \"2.0\"\n\
             benchmark:\n\
             \x20 model: m\n\
             \x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: true}\n\
             \x20 dataset: {prompts: {isl: 8, osl: 4}}\n\
             \x20 phases: {type: concurrency, requests: 1, concurrency: 1}\n\
             \x20 runtime: {workers: 4}\n",
        )
        .expect("write clean config");
        assert_eq!(
            validate(&clean, false).expect("config validate should accept a clean document"),
            0,
            "a clean base must still validate"
        );

        assert_eq!(
            validate(&path, false).expect("config validate should report invalid input"),
            1,
            "a scenario coordinate the direct wire refuses must be refused by config validate"
        );
    }

    #[test]
    fn expand_refuses_oversized_config_file() {
        let directory = tempfile::tempdir().expect("create config directory");
        let path = directory.path().join("oversized.yaml");
        let file = std::fs::File::create(&path).expect("create oversized config");
        file.set_len((aiperf_core::protocol::execute::MAX_EXECUTE_REQUEST_BYTES + 1) as u64)
            .expect("extend oversized config");

        let error = aiperf_workloads::resolve::config::analysis::read_config_v2_bounded(&path)
            .expect_err("config expand must enforce the bounded source size");
        assert!(
            error.to_string().contains("exceeds"),
            "unexpected refusal: {error:#}"
        );
        assert_eq!(
            expand(&[path.to_string_lossy().into_owned()])
                .expect("config expand should report invalid input"),
            1
        );
    }

    #[test]
    fn template_overrides_are_yaml_structural_and_scoped() {
        let content = "# retained comment\nschemaVersion: \"2.0\" # retained quote and inline comment\nmetadata:\n  model: decoy\n  url: http://decoy.invalid\nbenchmark:\n  # target model comment\n  model: original\n  endpoint:\n    extra:\n      url: http://nested-decoy.invalid\n    # target URL comment\n    urls:\n      - http://first.invalid\n      - http://second.invalid\n# retained footer\n";
        let overridden = apply_template_overrides(
            content,
            Some("org/replacement"),
            Some("http://server.example.test:9000"),
        )
        .expect("apply structural overrides");
        let document: serde_json::Value =
            serde_yaml::from_str(&overridden).expect("parse overridden YAML");

        assert_eq!(document["metadata"]["model"], "decoy");
        assert_eq!(document["metadata"]["url"], "http://decoy.invalid");
        assert_eq!(
            document["benchmark"]["endpoint"]["extra"]["url"],
            "http://nested-decoy.invalid"
        );
        assert_eq!(document["benchmark"]["model"], "org/replacement");
        assert_eq!(
            document["benchmark"]["endpoint"]["urls"],
            serde_json::json!(["http://server.example.test:9000"])
        );
        assert!(document["benchmark"]["endpoint"].get("url").is_none());
        assert_eq!(
            overridden.matches('#').count(),
            content.matches('#').count(),
            "round-trip overrides must retain template comments"
        );
        assert!(
            overridden.contains("schemaVersion: \"2.0\" # retained quote and inline comment"),
            "untouched scalar style and inline comments must remain byte-identical"
        );
        assert!(overridden.contains("  # target model comment\n"));
        assert!(overridden.contains("    # target URL comment\n"));
        assert!(overridden.ends_with("# retained footer\n"));
    }

    #[test]
    fn expand_refuses_a_plot_envelope_that_validate_refuses() {
        // `config validate` decodes the `plot:` envelope before it materializes
        // (`validate_with_reporting`), but `config expand` never did. It
        // therefore printed a variation preview for a document that `config
        // validate` and `profile` both reject — the exact "a preview must never
        // accept a run that execution refuses" invariant this module states for
        // the direct wire, left open for the envelope's `plot:` section.
        // Write the shared benchmark body with `plot` appended, so every case
        // below differs only in the `plot:` section under test.
        let write_config = |directory: &std::path::Path, plot: &str| {
            let path = directory.join("plot.yaml");
            std::fs::write(
                &path,
                format!(
                    "schemaVersion: \"2.0\"\n\
                     benchmark:\n\
                     \x20 model: m\n\
                     \x20 endpoint: {{type: chat, url: \"http://127.0.0.1:8000\"}}\n\
                     \x20 dataset: {{prompts: {{isl: 8, osl: 4}}}}\n\
                     \x20 phases: {{type: concurrency, concurrency: 1, requests: 1}}\n\
                     {plot}"
                ),
            )
            .expect("write plot config");
            path
        };
        // The same refusal must arrive from all three places, so a case cannot
        // pass by asserting only the decode while `config expand` still previews.
        let assert_refused = |path: &std::path::Path, plot: &str, expected: &str| {
            // The envelope decode itself names the offending shape.
            // `Result::err` rather than `expect_err`: `ConfigV2PlotDecision`
            // does not implement `Debug`, so `expect_err` fails to compile.
            let source = std::fs::read_to_string(path).expect("read plot config");
            let error = aiperf_workloads::resolve::config::analysis::decode_config_v2_plot(
                &source,
                path.parent(),
            )
            .err()
            .expect("the plot envelope must be refused");
            assert!(
                format!("{error:#}").contains(expected),
                "{plot:?}: {error:#}"
            );

            // `config validate` refuses it...
            assert_eq!(
                validate(path, false).expect("config validate should report invalid input"),
                1,
                "{plot:?} must be refused by config validate"
            );
            // ...so `config expand` must refuse it too, not preview variations.
            assert_eq!(
                expand(&[path.to_string_lossy().into_owned()])
                    .expect("config expand should report invalid input"),
                1,
                "{plot:?} must be refused by config expand"
            );
        };

        for (plot, expected) in [
            (
                "plot: 42\n",
                "plot: must be null, a path string, or an inline mapping; got number",
            ),
            (
                "plot: [1, 2]\n",
                "plot: must be null, a path string, or an inline mapping; got array",
            ),
            (
                "plot: {bogusKey: 1}\n",
                "bogusKey: unknown field `bogusKey`",
            ),
        ] {
            let directory = tempfile::tempdir().expect("create config directory");
            let path = write_config(directory.path(), plot);
            assert_refused(&path, plot, expected);
        }

        // A path reference that does not resolve must name the path the loader
        // actually looked for. `load_plot_envelope_from_path` reports the
        // *resolved* candidate (`aiperf_workloads::resolve::config::plot`), not
        // the raw `plot:` value, so the expectation is built the same way.
        {
            let plot = "plot: ./definitely_missing_plot.yaml\n";
            let directory = tempfile::tempdir().expect("create config directory");
            let path = write_config(directory.path(), plot);
            let resolved = directory
                .path()
                .join(std::path::PathBuf::from("./definitely_missing_plot.yaml"));
            assert_refused(
                &path,
                plot,
                &format!("plot path not found: {}", resolved.display()),
            );
        }

        // The refusal must not over-reach: a document whose `plot:` section is
        // well formed still previews, so no config that `config validate` and
        // `profile` accept is newly refused by `config expand`. Every fixture
        // here must be an envelope the typed decode actually accepts —
        // `ConfigPlotVisualization` denies unknown fields and declares only the
        // `*_defaults` / `*_plots` presets (`aiperf_workloads::resolve::config::plot`),
        // and `visualization` is required, so `visualization: {}` is the floor.
        for (plot, envelope) in [
            // Absent section.
            ("", None),
            // Inline mapping form, in the `sweep_with_plot` template's shape:
            // presets named by `multi_run_defaults` and defined in
            // `multi_run_plots`.
            (
                "plot:\n  visualization:\n    multi_run_defaults: [pareto]\n    multi_run_plots:\n      pareto: {type: pareto}\n",
                None,
            ),
            // Path form resolving against the config's directory.
            (
                "plot: ./plot_envelope.yaml\n",
                Some(
                    "visualization:\n  single_run_defaults: [ttft]\n  single_run_plots:\n    ttft: {type: scatter}\n",
                ),
            ),
        ] {
            let directory = tempfile::tempdir().expect("create config directory");
            if let Some(envelope) = envelope {
                std::fs::write(directory.path().join("plot_envelope.yaml"), envelope)
                    .expect("write plot envelope");
            }
            let path = write_config(directory.path(), plot);

            assert_eq!(
                validate(&path, false).expect("config validate should accept a valid plot"),
                0,
                "{plot:?} must still validate"
            );
            assert_eq!(
                expand(&[path.to_string_lossy().into_owned()])
                    .expect("config expand should accept a valid plot"),
                0,
                "{plot:?} must still expand"
            );
        }
    }

    /// The oracle's `build_overrides` gates every override on truthiness
    /// (`_cli_runner_templates.py`), so an empty
    /// `--model`/`--url` means "not supplied". Treating `Some("")` as a real
    /// value substituted `model: ''` / `url: ''` into the template, which
    /// `config validate` then rejects — while `config init` still exited 0.
    #[test]
    fn template_overrides_treat_empty_values_as_absent() {
        let content = crate::config::templates_data::TEMPLATES
            .iter()
            .find(|template| template.name == "minimal")
            .expect("minimal template ships")
            .content;

        for (model, url) in [(Some(""), None), (None, Some("")), (Some(""), Some(""))] {
            assert_eq!(
                apply_template_overrides(content, model, url).expect("empty overrides apply"),
                content,
                "an empty --model/--url must leave the template byte-identical ({model:?}, {url:?})"
            );
        }

        // A real value on one axis still applies while the empty one stays absent.
        let both = apply_template_overrides(content, Some(""), Some("http://sentinel:9000"))
            .expect("mixed overrides apply");
        assert!(
            both.contains("  model: meta-llama/Llama-3.1-8B-Instruct\n"),
            "{both}"
        );
        assert!(both.contains("    url: http://sentinel:9000"), "{both}");

        let both = apply_template_overrides(content, Some("org/model"), Some(""))
            .expect("mixed overrides apply");
        assert!(both.contains("  model: org/model\n"), "{both}");
        assert!(both.contains("    url: http://localhost:8000"), "{both}");
    }
}
