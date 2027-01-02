// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! `aiperf plugins` command: introspection of the compiled `AIPerfRegistry`
//! and the compiled search-recipe catalog.
//!
//! Render-time only. `plugins list` prints one row per registered plugin
//! across every category (sorted by category then id), or a single category
//! when named as an extra argument. The oracle's flat cyclopts shape is
//! accepted alongside it: `plugins <category>` lists one category,
//! `plugins <category> <name>` shows one plugin's compiled descriptor, and
//! `plugins --all`/`-a` lists everything. `plugins --validate`/`-v` reports the
//! health of the compiled registry in place of the oracle's plugins.yaml class
//! paths: the registry must compose, every compiled-in category must be
//! non-empty, and every plugin id must be non-empty and unique within its
//! category. A bare `aiperf plugins` prints help, the recorded bare-namespace
//! contract.

//! Feature-gated components
//! (`streaming`/`grpc`/`websocket`/`otel`/...) only appear when
//! compiled into this binary, so the listing reflects exactly what the
//! running binary supports rather than the product's full capability set.
//!
//! Both the category filter and the single-plugin name are case- and
//! separator-insensitive, mirroring the two lookups the oracle performs:
//!
//! - the category, because cyclopts coerces `category: PluginType` through
//!   `get_enum_member` with `default_name_transform` (PascalCase→snake_case,
//!   lowercase, `_`→`-`, strip leading/trailing `-`);
//! - the name, because `_PluginRegistry.get_entry` applies the module-level
//!   `_normalize_name` (`lower()` + `-`→`_`).
//!
//! [`normalize_ident`] is the shared registry-key seam for both, so `ENDPOINT`,
//! `Endpoint`, `_endpoint`, and `stream-sources` all reach their rows through
//! the same rule the oracle applies. The accepted sets are close but not
//! identical, and native AIPerf does not claim otherwise: the native category
//! filter also accepts plural spellings (`endpoints`) and trims surrounding
//! whitespace, so `plugins EndPoint` and `plugins " endpoint"` resolve here and
//! are rejected upstream. Plugin names do not trim, matching the oracle's
//! registry lookup, while the native `stream_*` categories have no oracle
//! counterpart to compare against.
//!
//! `search_recipe_post_process` is not an `AIPerfRegistry` category: the oracle
//! declares it in `plugins.yaml` and resolves a recipe's `PostProcessSpec`
//! through it, while native AIPerf compiles the handlers. The listing
//! therefore projects [`aiperf::sweep::recipe::POST_PROCESS_HANDLERS`], the
//! same table `postProcess.handler` validates against, so the two surfaces
//! cannot drift.

//! Categories whose implementations are not behind a registry entry are
//! projected from the catalog their owning crate publishes
//! (`aiperf_workloads::resolve::options::canonical_options::runtime::UI_MODES`,
//! `aiperf_engine::capture::accuracy::registry::AccuracyRegistry`,
//! `aiperf_workloads::resolve::config::planner_catalog`, `aiperf_core::transport_http_wire::sigv4`),
//! so a listed component and an executable component still come from one
//! implementation universe. Product categories this binary does not carry at
//! all (`NOT_CARRIED`) are refused by name with the reason, never reported as
//! unknown categories.
//!
//! `search_recipes` is not an `AIPerfRegistry` category: the oracle resolves
//! recipes through its `search_recipe` plugin category, while native AIPerf
//! compiles them. The listing therefore projects
//! [`aiperf::sweep::catalog::SEARCH_RECIPES`], the same table
//! `--search-recipe` validates against, so the listing and the accepted-name
//! set cannot drift. The expansion arms are a separate site in
//! `crate::profile`, covered by `every_catalog_recipe_has_an_expansion_arm`.

use crate::host::accuracy_native::NativeAIPerfRegistryFactory;
use crate::sweep::recipe::POST_PROCESS_HANDLERS;
use aiperf_core::registry::registry_id::normalize_ident;
use aiperf_engine::runtime::extensions::AIPerfRegistryFactory;
use anyhow::Result;

/// Stable category names, also accepted as the optional filter argument to
/// `plugins list`.
const CATEGORIES: &[&str] = &[
    "endpoints",
    "datasets",
    "samplers",
    "transports",
    "exporters",
    "actuators",
    "workloads",
    "search_recipes",
    "ui",
    "accuracy_benchmarks",
    "accuracy_graders",
    "search_recipe_post_process",
    "request_signers",
    "search_planners",
    #[cfg(feature = "streaming")]
    "stream_sources",
    #[cfg(feature = "streaming")]
    "stream_formats",
    #[cfg(feature = "streaming")]
    "stream_session_programs",
    #[cfg(feature = "streaming")]
    "stream_action_sinks",
];

/// Product plugin categories this binary does not carry as a plugin registry,
/// with the reason and where the implementation actually lives.
///
/// The oracle declares every one of these in its `plugins.yaml`. Refusing them
/// by name keeps the narrowing explicit: a category the product documents must
/// not be reported as an unknown one.
const NOT_CARRIED: &[(&str, &str)] = &[
    (
        "dataset_composers",
        "dataset composition is selected per dataset format: each registered \
         dataset format pairs its own loader and composer, and `aiperf plugins \
         datasets` lists those formats",
    ),
    (
        "analyzers",
        "metric analysis is a fixed stage of the native summary pipeline, not a \
         named plugin registry; Python AIPerf's energy-efficiency analyzer is \
         ported into the GPU telemetry accumulator's summary path",
    ),
    (
        "plot",
        "plot rendering is the delegated Python `aiperf plot` utility \
         (`python -m aiperf.plot`), whose handler manifest is Python package \
         data, so this binary has no plot-handler registry to list; the plot \
         types are enumerated in the plot configuration `aiperf plot` \
         auto-creates (default `~/.aiperf/plot_config.yaml`)",
    ),
    (
        "record_processors",
        "record processing is an internal stage of the native execution \
         pipeline, not a named plugin registry",
    ),
];

struct Row {
    category: &'static str,
    id: String,
    description: String,
}

/// Entry point for `aiperf plugins ...`.
pub fn run(args: &[String]) -> Result<i32> {
    // Options are recognized only ahead of the end-of-options delimiter, so
    // every scan below stops at the first `--`. A `--validate` after it is a
    // positional, not an option.
    let (head, trailing) = split_at_delimiter(args);
    // The oracle's `--validate` wins over every other form; native AIPerf
    // keeps that precedence but validates the compiled registry, because there
    // is no plugins.yaml to inspect.
    if head.iter().any(|arg| arg == "--validate" || arg == "-v") {
        return run_validate_arm(args);
    }
    match args.first().map(String::as_str) {
        Some("list") => run_list(&args[1..]),
        Some("-h" | "--help") => print_help(),
        // The oracle's parser answers `--help` before its match arms run
        // (cyclopts intercepts a help flag anywhere ahead of `--`), so a help
        // flag in the flat form wins over an unknown category, a stray option,
        // or an `--all` listing. `list` is a native subcommand and keeps its
        // own help, matched above.
        _ if help_requested(args) => print_help(),
        // `--all`/`-a` is the oracle's whole-registry listing: the native
        // equivalent is the unfiltered `list`. It takes no category or name.
        _ if head.iter().any(|arg| arg == "--all" || arg == "-a") => {
            let rest: Vec<String> = head
                .iter()
                .filter(|arg| arg.as_str() != "--all" && arg.as_str() != "-a")
                .cloned()
                .collect();
            // A token after `--` is a positional even when it starts with `-`.
            if let Some(positional) = trailing
                .first()
                .or_else(|| rest.iter().find(|arg| !arg.starts_with('-')))
            {
                let _ = aiperf_core::terminal::output::emit_err(&format!(
                    "aiperf plugins: `--all` lists every category; it takes no category or name \
                     (got {positional:?})\n"
                ));
                return Ok(2);
            }
            run_list(&rest)
        }
        // `--markdown` is a documented option, so a bare `plugins --markdown`
        // is not an unknown option; it applies to the listing forms only, and
        // the diagnostic must say so instead of calling it unknown.
        Some("--markdown") => {
            let _ = aiperf_core::terminal::output::emit_err(
                "aiperf plugins: --markdown applies to listings; use `aiperf plugins list \
                 --markdown` or `aiperf plugins <category> --markdown`\n",
            );
            Ok(2)
        }
        // The delimiter came first, so the first trailing token is the
        // category positional (`plugins -- endpoint`), and it is a category
        // even when it is spelled like an option (`plugins -- --help`).
        // Option territory has already ended, so the remaining tokens are
        // positionals too: `run_flat` must not rescan them for options or
        // treat a second `--` as another delimiter.
        Some("--") => match trailing.split_first() {
            Some((category, rest)) => run_flat(category, rest, true),
            None => run_default(),
        },
        Some(other) if other.starts_with('-') => {
            let _ = aiperf_core::terminal::output::emit_err(&format!(
                "aiperf plugins: unknown option {other:?}; expected `--all`, `--validate`, or a category\n"
            ));
            Ok(2)
        }
        Some(category) => run_flat(category, &args[1..], false),
        None => run_default(),
    }
}

/// Whether a help flag appears ahead of the end-of-options delimiter, matching
/// the oracle's cyclopts interception (help is recognized only before the
/// first `--`).
fn help_requested(args: &[String]) -> bool {
    args.iter()
        .take_while(|arg| arg.as_str() != "--")
        .any(|arg| arg == "-h" || arg == "--help")
}

/// Split argv at the first end-of-options `--`. Everything before it is option
/// territory; every token after it is a positional even when it begins with
/// `-`. The delimiter itself is dropped. A second `--` is an ordinary
/// positional, matching the usual end-of-options reading.
fn split_at_delimiter(args: &[String]) -> (&[String], &[String]) {
    match args.iter().position(|arg| arg == "--") {
        Some(index) => (&args[..index], &args[index + 1..]),
        None => (args, &[]),
    }
}

/// The oracle's default view (`show_packages_detailed`): the installed plugin
/// packages rather than help. Native AIPerf compiles its extension set into
/// this one binary, so exactly one package can be installed and the count is
/// the number of compiled plugin rows.
fn run_default() -> Result<i32> {
    let rows = match collect_rows(None) {
        Ok(rows) => rows,
        Err(error) => {
            let _ = aiperf_core::terminal::output::emit_err(&format!("{error:#}\n"));
            return Ok(error.exit_code());
        }
    };
    let table = render_table(
        &["package", "version", "plugins", "description"],
        &[vec![
            "aiperf".to_owned(),
            env!("CARGO_PKG_VERSION").to_owned(),
            rows.len().to_string(),
            env!("CARGO_PKG_DESCRIPTION").to_owned(),
        ]],
    );
    aiperf_core::terminal::output::emit(&format!(
        "{table}\nUsage: aiperf plugins --all to see all categories and plugins\n"
    ))?;
    Ok(0)
}

fn print_help() -> Result<i32> {
    aiperf_core::terminal::output::emit(
        "List registered plugins\n\n\
         Usage: aiperf plugins [CATEGORY [NAME]] [OPTIONS]\n       \
         aiperf plugins list [CATEGORY] [--markdown]\n\n\
         With no arguments, prints the installed package table.\n\n\
         Arguments:\n  \
         [CATEGORY]  Restrict the listing to one category (singular or plural; case- and\n              \
         dash/underscore-insensitive)\n  \
         [NAME]      Show one plugin's details within the category (case- and\n              \
         dash/underscore-insensitive)\n\n\
         Options:\n  \
         -a, --all       List every category and plugin\n  \
         -v, --validate  Validate the compiled plugin registry\n  \
         --markdown      Emit a docs-ready Markdown table (listings only)\n  \
         -h, --help      Print help\n",
    )?;
    Ok(0)
}

/// The oracle's flat form: `plugins <category>` lists one category and
/// `plugins <category> <name>` shows one plugin's compiled descriptor.
///
/// `options_ended` carries the caller's delimiter state. It is `true` only when
/// the leading `--` was already consumed by [`run`] (`plugins -- <category>
/// ...`), so every token in `rest` is a positional: a token spelled like an
/// option is the plugin name, and a second `--` is itself a positional. When it
/// is `false`, `rest` is still option territory and is split at its own first
/// `--` exactly once.
fn run_flat(category: &str, rest: &[String], options_ended: bool) -> Result<i32> {
    let Some(canonical) = canonical_category(category) else {
        let _ =
            aiperf_core::terminal::output::emit_err(&format!("{}\n", category_refusal(category)));
        return Ok(2);
    };
    // Options are recognized only ahead of the end-of-options delimiter;
    // every token after it is a positional even when it starts with `-`.
    let (head, trailing): (&[String], &[String]) = if options_ended {
        (&[], rest)
    } else {
        split_at_delimiter(rest)
    };
    let mut name: Option<&str> = None;
    let mut flags: Vec<String> = Vec::new();
    for arg in head {
        if arg.starts_with('-') {
            flags.push(arg.clone());
        } else if name.is_none() {
            name = Some(arg);
        } else {
            let _ = aiperf_core::terminal::output::emit_err(&format!(
                "aiperf plugins: unexpected argument {arg:?}\n"
            ));
            return Ok(2);
        }
    }
    for arg in trailing {
        if name.is_none() {
            name = Some(arg);
        } else {
            let _ = aiperf_core::terminal::output::emit_err(&format!(
                "aiperf plugins: unexpected argument {arg:?}\n"
            ));
            return Ok(2);
        }
    }
    match name {
        None => {
            let mut argv = vec![canonical.to_owned()];
            argv.extend(flags);
            run_list(&argv)
        }
        Some(name) => {
            if !flags.is_empty() {
                let _ = aiperf_core::terminal::output::emit_err(&format!(
                    "aiperf plugins: {} applies to listings, not single-plugin details\n",
                    flags.join(" ")
                ));
                return Ok(2);
            }
            run_details(canonical, name)
        }
    }
}

/// Print one plugin's compiled descriptor (`plugins <category> <name>`).
///
/// The requested name is normalized before matching, mirroring the oracle's
/// `_PluginRegistry.get_entry`, which normalizes the requested name against
/// keys normalized at registration. Normalizing the row id too is required
/// rather than incidental: `Row::id` is built from raw `&'static str`
/// descriptor ids, not a `RegistryId`, so nothing type-guarantees it is already
/// folded. The refusal still quotes the spelling the caller typed and lists the
/// registered ids verbatim. The separator strip is deliberately *not* applied
/// on this path, matching the oracle's asymmetry between the two lookups.
fn run_details(category: &str, name: &str) -> Result<i32> {
    let rows = match collect_rows(Some(category)) {
        Ok(rows) => rows,
        Err(error) => {
            let _ = aiperf_core::terminal::output::emit_err(&format!("{error:#}\n"));
            return Ok(error.exit_code());
        }
    };
    // The search-recipe catalog resolves the oracle's normalized spellings, so
    // `plugins search_recipe PARETO_SWEEP` must find the recipe that
    // `--search-recipe PARETO_SWEEP` accepts.
    let requested = if category == "search_recipes" {
        crate::sweep::catalog::canonical(name).unwrap_or(name)
    } else {
        name
    };
    // Categories whose ids are resolved by an owning crate accept the same
    // aliases that crate accepts, so a spelling the binary executes is never
    // reported as a missing plugin. The row id is the product plugin id, not
    // the native canonical name, so resolve to the plugin id the listing uses.
    let resolved = match category {
        "accuracy_benchmarks" | "accuracy_graders" => {
            let accuracy = aiperf_engine::capture::accuracy::registry::AccuracyRegistry::builtin();
            let plugin_id = if category == "accuracy_benchmarks" {
                accuracy.benchmark_plugin_id(name)
            } else {
                accuracy.grader_plugin_id(name)
            };
            plugin_id.unwrap_or(name)
        }
        _ => requested,
    };
    let requested = normalize_ident(resolved);
    match rows
        .iter()
        .find(|row| normalize_ident(&row.id) == requested)
    {
        Some(row) => {
            aiperf_core::terminal::output::emit(&format!(
                "category: {}\nid: {}\ndescription: {}\n",
                row.category, row.id, row.description
            ))?;
            Ok(0)
        }
        None => {
            let known = rows
                .iter()
                .map(|row| row.id.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            let _ = aiperf_core::terminal::output::emit_err(&format!(
                "aiperf plugins: category `{category}` has no plugin {name:?}; registered: {known}\n"
            ));
            Ok(2)
        }
    }
}

/// The oracle's category-token key.
///
/// cyclopts matches the token against the enum member *name* after
/// `default_name_transform`, which lowercases, folds `-`/`_` together, and
/// strips leading and trailing separators. [`normalize_ident`] supplies the
/// case fold and the `-`→`_` fold; the separator strip is the oracle's
/// `.strip("-")`, which also strips `_` because the transform has already
/// mapped `_` to `-`. So `_endpoint`, `-endpoint`, and `endpoint_` all key to
/// `endpoint`, exactly as upstream.
fn category_key(value: &str) -> String {
    // Trimming is a deliberate native over-acceptance for this read-only
    // category filter only; registry and descriptor lookups preserve it.
    normalize_ident(value.trim()).trim_matches('_').to_owned()
}

/// Singular spellings users naturally type, mapped to the
/// category they name.
///
/// An explicit table rather than a blanket `strip_suffix('s')`, which accepts
/// a misspelling of any category whose name merely ends in `s`: it would
/// resolve `search_recipe_post_proces` to `search_recipe_post_process`.
const CATEGORY_SINGULAR_ALIASES: &[(&str, &str)] = &[
    ("accuracy_benchmark", "accuracy_benchmarks"),
    ("accuracy_grader", "accuracy_graders"),
    ("actuator", "actuators"),
    ("dataset", "datasets"),
    ("endpoint", "endpoints"),
    ("exporter", "exporters"),
    ("request_signer", "request_signers"),
    ("sampler", "samplers"),
    ("search_planner", "search_planners"),
    ("search_recipe", "search_recipes"),
    ("stream_action_sink", "stream_action_sinks"),
    ("stream_format", "stream_formats"),
    ("stream_session_program", "stream_session_programs"),
    ("stream_source", "stream_sources"),
    ("transport", "transports"),
    ("workload", "workloads"),
];

/// Resolve a category filter to its canonical plural spelling.
///
/// The filter is keyed through [`category_key`], so case and `-`/`_` are
/// insensitive and surrounding separators are ignored. The singular forms
/// users naturally type are accepted through the explicit alias table,
/// which resolves only to a category this build compiles;
/// the plural canonical spellings are a native addition, because the oracle's
/// category values are singular and it does not plural-fold.
fn canonical_category(filter: &str) -> Option<&'static str> {
    let key = category_key(filter);
    if key.is_empty() {
        return None;
    }
    if let Some(category) = CATEGORIES
        .iter()
        .copied()
        .find(|category| category_key(category) == key)
    {
        return Some(category);
    }
    let (_, canonical) = CATEGORY_SINGULAR_ALIASES
        .iter()
        .find(|(singular, _)| category_key(singular) == key)?;
    CATEGORIES
        .iter()
        .copied()
        .find(|category| category == canonical)
}

/// Resolve a filter to a product category this binary does not carry,
/// accepting either spelling the way [`canonical_category`] does: the singular
/// of a plural canonical name (`record_processor`) and the plural of a
/// singular one (`plots`).
fn not_carried_category(filter: &str) -> Option<(&'static str, &'static str)> {
    NOT_CARRIED.iter().copied().find(|(category, _)| {
        *category == filter
            || category
                .strip_suffix('s')
                .is_some_and(|singular| singular == filter)
            || filter
                .strip_suffix('s')
                .is_some_and(|singular| singular == *category)
    })
}

/// The refusal for a category filter this binary cannot list: a known product
/// category it does not carry, or a name that is not a category at all.
fn category_refusal(filter: &str) -> String {
    match not_carried_category(filter) {
        Some((category, reason)) => {
            format!("aiperf plugins: category `{category}` is not carried natively: {reason}")
        }
        None => format!(
            "aiperf plugins: unknown category {filter:?}; expected one of: {}",
            CATEGORIES.join(", ")
        ),
    }
}

/// Why [`collect_rows`] could not produce rows.
///
/// The distinction is the exit code. An unknown category is decided from argv
/// alone, so it is a usage error (exit `2`); a registry-composition failure is
/// a runtime failure (exit `1`).
#[derive(Debug)]
enum CollectError {
    /// The requested category is not a known plugin category.
    UnknownCategory(String),
    /// The compiled plugin registry could not be composed.
    Registry(anyhow::Error),
}

impl std::fmt::Display for CollectError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownCategory(message) => formatter.write_str(message),
            Self::Registry(error) => write!(formatter, "{error:#}"),
        }
    }
}

impl std::error::Error for CollectError {}

impl CollectError {
    /// The exit code this failure implies: usage `2`, runtime `1`.
    fn exit_code(&self) -> i32 {
        match self {
            Self::UnknownCategory(_) => 2,
            Self::Registry(_) => 1,
        }
    }
}

/// Return every registered plugin row, optionally restricted to one category,
/// sorted by category then id.
fn collect_rows(category_filter: Option<&str>) -> Result<Vec<Row>, CollectError> {
    let category_filter = match category_filter {
        Some(filter) => match canonical_category(filter) {
            Some(canonical) => Some(canonical),
            None => return Err(CollectError::UnknownCategory(category_refusal(filter))),
        },
        None => None,
    };
    let wants = |category: &str| category_filter.is_none_or(|filter| filter == category);

    // The search-recipe catalog is compiled data, not `AIPerfRegistry` data: a
    // `search_recipes`-only query must not depend on registry composition.
    if category_filter == Some("search_recipes") {
        return Ok(search_recipe_rows());
    }

    let registry = NativeAIPerfRegistryFactory.build().map_err(|error| {
        CollectError::Registry(anyhow::anyhow!("failed to compose the registry: {error}"))
    })?;
    let mut rows = Vec::new();

    if wants("endpoints") {
        for descriptor in registry.endpoints().descriptors() {
            rows.push(Row {
                category: "endpoints",
                id: descriptor.id.to_string(),
                description: descriptor.description.to_string(),
            });
        }
    }
    if wants("datasets") {
        for name in registry.dataset_formats().names() {
            rows.push(Row {
                category: "datasets",
                id: name.to_string(),
                description: String::new(),
            });
        }
    }
    if wants("samplers") {
        for name in registry.samplers().names() {
            rows.push(Row {
                category: "samplers",
                id: name.to_string(),
                description: String::new(),
            });
        }
    }
    if wants("transports") {
        for descriptor in registry.transport_descriptors() {
            rows.push(Row {
                category: "transports",
                id: descriptor.id.to_string(),
                description: descriptor.description.to_string(),
            });
        }
    }
    if wants("exporters") {
        for name in registry.exporters().names() {
            rows.push(Row {
                category: "exporters",
                id: name.to_string(),
                description: String::new(),
            });
        }
    }
    if wants("actuators") {
        for name in registry.actuators().names() {
            rows.push(Row {
                category: "actuators",
                id: name.to_string(),
                description: String::new(),
            });
        }
    }
    if wants("workloads") {
        for descriptor in registry.workload_descriptors() {
            rows.push(Row {
                category: "workloads",
                id: descriptor.id.to_string(),
                description: descriptor.description.to_string(),
            });
        }
    }
    if wants("search_recipes") {
        rows.extend(search_recipe_rows());
    }
    if wants("ui") {
        // The `--ui` modes are not a registry category: the option owner
        // publishes the catalog its value parser accepts, so a listed mode is
        // always an executable one.
        for mode in aiperf_workloads::resolve::options::canonical_options::runtime::UI_MODES {
            rows.push(Row {
                category: "ui",
                id: mode.id.to_owned(),
                description: mode.description.to_owned(),
            });
        }
    }
    if wants("accuracy_benchmarks") || wants("accuracy_graders") {
        // Benchmark and grader names come from the same builtin registry the
        // accuracy evaluator resolves, so a listed component is always
        // resolvable.
        let accuracy = aiperf_engine::capture::accuracy::registry::AccuracyRegistry::builtin();
        if wants("accuracy_benchmarks") {
            for id in accuracy.benchmark_plugin_ids() {
                rows.push(Row {
                    category: "accuracy_benchmarks",
                    id: id.to_owned(),
                    description: String::new(),
                });
            }
        }
        if wants("accuracy_graders") {
            for id in accuracy.grader_plugin_ids() {
                rows.push(Row {
                    category: "accuracy_graders",
                    id: id.to_owned(),
                    description: String::new(),
                });
            }
        }
    }
    if wants("search_recipe_post_process") {
        for handler in POST_PROCESS_HANDLERS {
            rows.push(Row {
                category: "search_recipe_post_process",
                id: handler.name.to_owned(),
                description: handler.description.to_owned(),
            });
        }
    }

    if wants("request_signers") {
        // The signer set is not a registry category: the transport crate
        // implements `sigv4` directly and publishes its own descriptor.
        rows.push(Row {
            category: "request_signers",
            id: aiperf_core::transport_http_wire::sigv4::REQUEST_SIGNER_ID.to_owned(),
            description: aiperf_core::transport_http_wire::sigv4::REQUEST_SIGNER_DESCRIPTION
                .to_owned(),
        });
    }
    if wants("search_planners") {
        // `adaptive_search.planner` is validated against the same catalog, so
        // an accepted planner is always listed and vice versa.
        for descriptor in aiperf_workloads::resolve::config::planner_catalog::SEARCH_PLANNERS {
            rows.push(Row {
                category: "search_planners",
                id: descriptor.id.to_owned(),
                description: descriptor.description.to_owned(),
            });
        }
    }
    #[cfg(feature = "streaming")]
    if wants("stream_sources") {
        for descriptor in registry.stream_source_descriptors() {
            rows.push(Row {
                category: "stream_sources",
                id: descriptor.id.to_string(),
                description: descriptor.description.to_string(),
            });
        }
    }
    #[cfg(feature = "streaming")]
    if wants("stream_formats") {
        for descriptor in registry.stream_format_descriptors() {
            rows.push(Row {
                category: "stream_formats",
                id: descriptor.id.to_string(),
                description: descriptor.description.to_string(),
            });
        }
    }
    #[cfg(feature = "streaming")]
    if wants("stream_session_programs") {
        for descriptor in registry.stream_session_program_descriptors() {
            rows.push(Row {
                category: "stream_session_programs",
                id: descriptor.id.to_string(),
                description: descriptor.description.to_string(),
            });
        }
    }
    #[cfg(feature = "streaming")]
    if wants("stream_action_sinks") {
        for descriptor in registry.stream_action_sink_descriptors() {
            rows.push(Row {
                category: "stream_action_sinks",
                id: descriptor.id.to_string(),
                description: descriptor.description.to_string(),
            });
        }
    }

    rows.sort_by(|a, b| (a.category, &a.id).cmp(&(b.category, &b.id)));
    Ok(rows)
}

/// Project the compiled search-recipe catalog, sorted by id like every other
/// category listing.
fn search_recipe_rows() -> Vec<Row> {
    let mut rows: Vec<Row> = crate::sweep::catalog::SEARCH_RECIPES
        .iter()
        .map(|recipe| Row {
            category: "search_recipes",
            id: recipe.name.to_owned(),
            description: recipe.description.to_owned(),
        })
        .collect();
    rows.sort_by(|a, b| a.id.cmp(&b.id));
    rows
}

/// The `--validate` arm. `--validate` must not swallow an unknown option, an
/// unresolvable category, or excess positionals; help still wins.
///
/// The category positional is checked against this binary's own `CATEGORIES`,
/// not the oracle's `PluginType`. The two sets are disjoint: `PluginType` is
/// generated from the Python registry's category names
/// (e.g. `timing_strategy`,
/// `dataset_sampler`, `service`), while the native surface exposes the compiled
/// registry's plural categories. So `plugins timing_strategy --validate` is a
/// usage error here and a valid category there, and `plugins datasets
/// --validate` is the reverse. That is a deliberate divergence of the native
/// command surface, not oracle parity.
fn run_validate_arm(args: &[String]) -> Result<i32> {
    // Options are recognized only ahead of the end-of-options delimiter. A
    // help flag or an unknown option after `--` is a positional, not an
    // option, so it must not print help or trigger option validation.
    let (head, trailing) = split_at_delimiter(args);
    if head.iter().any(|arg| arg == "-h" || arg == "--help") {
        return print_help();
    }
    if let Some(unknown) = head.iter().find(|arg| {
        arg.starts_with('-') && !matches!(arg.as_str(), "--validate" | "-v" | "--all" | "-a")
    }) {
        let message = if unknown == "--markdown" {
            "aiperf plugins: --markdown applies to listings, not validation\n".to_owned()
        } else {
            format!(
                "aiperf plugins: unknown option {unknown:?}; expected `--all`, `--validate`, or a category\n"
            )
        };
        let _ = aiperf_core::terminal::output::emit_err(&message);
        return Ok(2);
    }
    // `list` is the native subcommand (`aiperf plugins list [CATEGORY]`), not a
    // category positional, so `plugins list --validate` still validates. It
    // takes one positional; the flat form takes a category and a name.
    //
    // The subcommand is identified from the original command position — the
    // first token ahead of the delimiter — not from the merged positional
    // vector, which has forgotten where each token occurred. Merging would
    // read a post-delimiter `list` as the subcommand and swallow it, so
    // `plugins --validate -- list` would validate instead of refusing `list`
    // as an unknown category positional, and `plugins --validate -- list
    // endpoint` would become the one-positional list form instead of the
    // two-positional flat form.
    let list_form = head.first().map(String::as_str) == Some("list");
    let mut positionals: Vec<&str> = head
        .iter()
        .skip(if list_form { 1 } else { 0 })
        .filter(|arg| !arg.starts_with('-'))
        .map(String::as_str)
        .collect();
    // Every token after `--` is a positional, including one spelled like an
    // option; it reaches the category/name checks below rather than the
    // option scans above.
    positionals.extend(trailing.iter().map(String::as_str));
    if let Some(category) = positionals
        .first()
        .filter(|category| canonical_category(category).is_none())
    {
        let _ = aiperf_core::terminal::output::emit_err(&format!(
            "aiperf plugins: unknown category {category:?}; expected one of: {}\n",
            CATEGORIES.join(", ")
        ));
        return Ok(2);
    }
    let max_positionals = if list_form { 1 } else { 2 };
    if let Some(excess) = positionals.get(max_positionals) {
        let _ = aiperf_core::terminal::output::emit_err(&format!(
            "aiperf plugins: unexpected argument {excess:?}\n"
        ));
        return Ok(2);
    }
    run_validate()
}

/// Validate the compiled plugin registry, mirroring the oracle's
/// `plugins --validate` report shape.
///
/// The oracle validated Python plugin-manifest class paths, which no native
/// registry entry has. The native report covers the invariants a compiled
/// registry can actually violate: composition succeeds, and every compiled-in
/// category is non-empty. The per-row id checks are defense in depth — normal
/// registration already fails closed on duplicates — and report through the
/// same surface. A failed check is a post-parse validation failure, so it
/// exits 1 rather than the usage code 2.
fn run_validate() -> Result<i32> {
    aiperf_core::terminal::output::emit("Validating plugins...\n\n")?;
    let errors = match collect_rows(None) {
        Ok(rows) => validate_rows(&rows),
        Err(error) => vec![format!("registry - {error:#}")],
    };
    let (report, code) = validation_report(&errors);
    aiperf_core::terminal::output::emit(&report)?;
    Ok(code)
}

/// Render the validation report and the process exit code it implies.
fn validation_report(errors: &[String]) -> (String, i32) {
    if errors.is_empty() {
        return ("(OK) Plugin registry\n\nAll checks passed\n".to_owned(), 0);
    }
    let mut report = String::from("(FAIL) Plugin registry\n");
    for error in errors {
        report.push_str(&format!("    {error}\n"));
    }
    report.push_str("\nValidation failed\n");
    (report, 1)
}

/// Report registry invariants that a listing alone cannot show: every
/// compiled-in category carries at least one plugin, and ids are non-empty and
/// unique within their category. Empty-category errors come first in
/// `CATEGORIES` order, then id errors in row order, so a caller that passes
/// `collect_rows` output gets deterministic category-then-id ordering.
fn validate_rows(rows: &[Row]) -> Vec<String> {
    let mut errors = Vec::new();
    for category in CATEGORIES {
        if !rows.iter().any(|row| row.category == *category) {
            errors.push(format!("{category} - category has no registered plugins"));
        }
    }
    let mut seen: Vec<(&str, &str)> = Vec::new();
    for row in rows {
        if row.id.trim().is_empty() {
            errors.push(format!(
                "{} - registered plugin has an empty id",
                row.category
            ));
            continue;
        }
        if seen.contains(&(row.category, row.id.as_str())) {
            errors.push(format!("{}:{} - duplicate plugin id", row.category, row.id));
            continue;
        }
        seen.push((row.category, row.id.as_str()));
    }
    errors
}

fn run_list(args: &[String]) -> Result<i32> {
    let Some(args) = crate::command_line::parse_canonical::<
        crate::canonical_options::commands::CanonicalPluginsListArgs,
    >("aiperf plugins list", args)?
    else {
        return Ok(0);
    };
    let markdown = args.markdown;
    let category = args.category.as_deref();

    let rows = match collect_rows(category) {
        Ok(rows) => rows,
        Err(error) => {
            let _ = aiperf_core::terminal::output::emit_err(&format!("{error:#}\n"));
            return Ok(error.exit_code());
        }
    };

    if markdown {
        let mut out = String::from("| category | id | description |\n| --- | --- | --- |\n");
        for row in &rows {
            // Descriptions are product text and may contain `|` (for example
            // `--search-style {smooth_isotonic|monotonic|bo|optuna|grid}`);
            // escape it so the promised docs-ready table keeps three cells.
            out.push_str(&format!(
                "| {} | `{}` | {} |\n",
                row.category,
                row.id,
                row.description.replace('|', "\\|")
            ));
        }
        aiperf_core::terminal::output::emit(&out)?;
        return Ok(0);
    }

    let rows = rows
        .iter()
        .map(|row| {
            vec![
                row.category.to_owned(),
                row.id.clone(),
                row.description.clone(),
            ]
        })
        .collect::<Vec<_>>();
    aiperf_core::terminal::output::emit(&render_table(&["category", "id", "description"], &rows))?;
    Ok(0)
}

/// Render a left-aligned, two-space-separated table. Every column except the
/// last is padded to its widest cell (header included); the last is ragged so
/// a long description does not widen the output.
fn render_table(headers: &[&str], rows: &[Vec<String>]) -> String {
    let widths = headers
        .iter()
        .enumerate()
        .map(|(column, header)| {
            rows.iter()
                .filter_map(|row| row.get(column))
                .map(String::len)
                .chain(std::iter::once(header.len()))
                .max()
                .unwrap_or(header.len())
        })
        .collect::<Vec<_>>();

    let mut out = String::new();
    for (column, header) in headers.iter().enumerate() {
        if column + 1 == headers.len() {
            out.push_str(header);
        } else {
            out.push_str(&format!("{header:<width$}  ", width = widths[column]));
        }
    }
    out.push('\n');
    for row in rows {
        debug_assert_eq!(
            row.len(),
            headers.len(),
            "render_table indexes every row by header column"
        );
        for (column, cell) in row.iter().enumerate() {
            if column + 1 == headers.len() {
                out.push_str(cell);
            } else {
                out.push_str(&format!("{cell:<width$}  ", width = widths[column]));
            }
        }
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row_facts(rows: &[Row]) -> Vec<(&str, &str)> {
        rows.iter()
            .map(|row| (row.id.as_str(), row.description.as_str()))
            .collect()
    }

    fn synthetic_row(category: &'static str, id: &str) -> Row {
        Row {
            category,
            id: id.to_owned(),
            description: String::new(),
        }
    }

    #[test]
    fn validation_accepts_the_compiled_registry() {
        let rows = collect_rows(None).expect("compose the native registry");

        assert_eq!(validate_rows(&rows), Vec::<String>::new());
    }

    #[test]
    fn validation_reports_empty_categories_and_duplicate_ids() {
        let mut rows = collect_rows(None).expect("compose the native registry");
        rows.retain(|row| row.category != "datasets");
        rows.push(synthetic_row("endpoints", "chat"));

        assert_eq!(
            validate_rows(&rows),
            vec![
                "datasets - category has no registered plugins".to_owned(),
                "endpoints:chat - duplicate plugin id".to_owned(),
            ]
        );
    }

    #[test]
    fn validation_report_renders_success_and_exit_zero() {
        let (report, code) = validation_report(&[]);

        assert_eq!(code, 0);
        assert_eq!(report, "(OK) Plugin registry\n\nAll checks passed\n");
    }

    #[test]
    fn validation_report_renders_every_failure_and_exit_one() {
        let errors = vec![
            "datasets - category has no registered plugins".to_owned(),
            "endpoints:chat - duplicate plugin id".to_owned(),
        ];

        let (report, code) = validation_report(&errors);

        assert_eq!(code, 1);
        assert_eq!(
            report,
            "(FAIL) Plugin registry\n    \
             datasets - category has no registered plugins\n    \
             endpoints:chat - duplicate plugin id\n\nValidation failed\n"
        );
    }

    #[test]
    fn validation_reports_empty_plugin_ids() {
        let mut rows = collect_rows(None).expect("compose the native registry");
        rows.push(synthetic_row("samplers", "  "));

        assert_eq!(
            validate_rows(&rows),
            vec!["samplers - registered plugin has an empty id".to_owned()]
        );
    }

    #[test]
    fn workload_listing_projects_every_frozen_descriptor() {
        let registry = NativeAIPerfRegistryFactory
            .build()
            .expect("compose the native registry");
        let expected = registry
            .workload_descriptors()
            .into_iter()
            .map(|descriptor| (descriptor.id, descriptor.description))
            .collect::<Vec<_>>();

        let rows = collect_rows(Some("workloads")).expect("list workload plugins");

        assert_eq!(row_facts(&rows), expected);
        assert!(rows.iter().all(|row| row.category == "workloads"));
    }

    #[test]
    fn unknown_category_filter_still_fails_closed() {
        let error = match collect_rows(Some("workloa")) {
            Ok(_) => panic!("unknown category must be rejected"),
            Err(error) => error,
        };

        assert!(
            error.to_string().contains("unknown category \"workloa\""),
            "{error:#}"
        );
    }

    /// Only the argv-decided refusal is a usage error. A registry-composition
    /// failure is a runtime failure and must not be reported as `2`, which a
    /// script reads as "fix your command line".
    #[test]
    fn collect_error_maps_usage_to_2_and_runtime_to_1() {
        assert_eq!(
            CollectError::UnknownCategory("unknown category".to_owned()).exit_code(),
            2
        );
        assert_eq!(
            CollectError::Registry(anyhow::anyhow!("failed to compose the registry")).exit_code(),
            1
        );
    }

    #[test]
    fn singular_category_filter_resolves_to_the_plural() {
        // `plugins list endpoint` (singular) lists endpoints.
        let rows = collect_rows(Some("endpoint")).expect("singular category resolves");
        assert!(!rows.is_empty());
        assert!(rows.iter().all(|row| row.category == "endpoints"));
        assert_eq!(
            canonical_category("datasets"),
            Some("datasets"),
            "plural spelling still resolves"
        );
        assert_eq!(canonical_category("workload"), Some("workloads"));
        assert_eq!(
            canonical_category("search_recipe"),
            Some("search_recipes"),
            "the oracle's singular search_recipe category resolves"
        );
    }

    #[test]
    fn search_recipe_listing_projects_the_compiled_catalog() {
        // The oracle's `aiperf plugins search_recipe` lists its `search_recipe`
        // plugin category; the native equivalent projects the compiled
        // catalog, so every accepted `--search-recipe` name is discoverable.
        let rows = collect_rows(Some("search_recipe")).expect("singular category resolves");

        let mut expected: Vec<(&str, &str)> = crate::sweep::catalog::SEARCH_RECIPES
            .iter()
            .map(|recipe| (recipe.name, recipe.description))
            .collect();
        expected.sort_unstable_by(|a, b| a.0.cmp(b.0));

        assert_eq!(row_facts(&rows), expected);
        assert!(rows.iter().all(|row| row.category == "search_recipes"));
        assert_eq!(rows.len(), crate::sweep::catalog::SEARCH_RECIPES.len());
    }

    #[test]
    fn category_filter_normalizes_case_and_separators() {
        // Oracle transcript (`ai-dynamo/aiperf` at a4627193c2, `aiperf plugins
        // <v>`): `endpoint`, `ENDPOINT`, `Endpoint`, and `_endpoint` all list
        // the endpoint types; `EndPoint`, `" endpoint"`, `"endpoint "`,
        // `endpoints`, and `ENDPOINTS` are refused by cyclopts coercion.
        for spelling in [
            "endpoint",
            "ENDPOINT",
            "Endpoint",
            "_endpoint",
            "-endpoint",
            "endpoint_",
        ] {
            assert_eq!(
                canonical_category(spelling),
                Some("endpoints"),
                "spelling {spelling:?}"
            );
        }
        // The plural spellings are the native addition; the
        // oracle's category values are singular and it does not plural-fold.
        for spelling in ["endpoints", "ENDPOINTS"] {
            assert_eq!(
                canonical_category(spelling),
                Some("endpoints"),
                "spelling {spelling:?}"
            );
        }
        #[cfg(feature = "streaming")]
        assert_eq!(
            canonical_category("stream-sources"),
            Some("stream_sources"),
            "dash spelling reaches the underscore category"
        );
        #[cfg(feature = "streaming")]
        assert_eq!(
            canonical_category("Stream-Session-Programs"),
            Some("stream_session_programs")
        );
    }

    #[test]
    fn ui_category_lists_every_implemented_mode() {
        let rows = collect_rows(Some("ui")).expect("list ui modes");

        // `collect_rows` sorts by id, so compare against the catalog sorted the
        // same way rather than in the parser's declaration order.
        let mut expected = aiperf_workloads::resolve::options::canonical_options::runtime::UI_MODES
            .iter()
            .map(|mode| (mode.id, mode.description))
            .collect::<Vec<_>>();
        expected.sort_unstable_by(|left, right| left.0.cmp(right.0));

        assert_eq!(row_facts(&rows), expected);
        assert!(rows.iter().all(|row| row.category == "ui"));
    }

    #[test]
    fn accuracy_grader_category_lists_every_native_grader() {
        let registry = aiperf_engine::capture::accuracy::registry::AccuracyRegistry::builtin();
        let expected = registry.grader_plugin_ids().collect::<Vec<_>>();

        // The oracle spells the category in the singular; the native listing
        // uses the plural, and both resolve.
        let rows = collect_rows(Some("accuracy_grader")).expect("singular category resolves");

        assert_eq!(
            rows.iter().map(|row| row.id.as_str()).collect::<Vec<_>>(),
            expected
        );
        assert!(rows.iter().all(|row| row.category == "accuracy_graders"));
        assert_eq!(rows.len(), 9, "the native registry declares nine graders");
    }

    #[test]
    fn accuracy_grader_details_resolve_the_oracle_alias() {
        // `exact_match` is the oracle's yaml key, the listing's plugin id, and
        // an alias the native evaluator resolves to the canonical
        // `exact-match`.
        let registry = aiperf_engine::capture::accuracy::registry::AccuracyRegistry::builtin();
        assert!(registry.grader_plugin_ids().any(|id| id == "exact_match"));
        assert_eq!(
            registry.grader_canonical_name("exact_match"),
            Some("exact-match")
        );
        assert_eq!(registry.grader_canonical_name("nope"), None);
    }

    #[test]
    fn accuracy_benchmark_category_lists_every_native_benchmark() {
        let registry = aiperf_engine::capture::accuracy::registry::AccuracyRegistry::builtin();
        let expected = registry.benchmark_plugin_ids().collect::<Vec<_>>();

        let rows = collect_rows(Some("accuracy_benchmark")).expect("singular category resolves");

        assert_eq!(
            rows.iter().map(|row| row.id.as_str()).collect::<Vec<_>>(),
            expected
        );
        assert!(rows.iter().all(|row| row.category == "accuracy_benchmarks"));
        assert_eq!(rows.len(), 11, "the native registry declares 11 benchmarks");
        // `mmlu_pro` is the oracle's key and the listing's plugin id; the
        // canonical name is `mmlu-pro`.
        assert!(registry.benchmark_plugin_ids().any(|id| id == "mmlu_pro"));
        assert_eq!(
            registry.benchmark_canonical_name("mmlu_pro"),
            Some("mmlu-pro")
        );
    }

    #[test]

    fn product_categories_this_binary_does_not_carry_are_named_refusals() {
        for (filter, reason) in [
            ("plot", "delegated Python `aiperf plot`"),
            ("record_processor", "internal stage"),
            ("analyzer", "fixed stage"),
            ("dataset_composer", "per dataset format"),
        ] {
            let error = match collect_rows(Some(filter)) {
                Ok(_) => panic!("{filter} must be refused"),
                Err(error) => error.to_string(),
            };

            assert!(
                error.contains("is not carried natively"),
                "{filter}: {error}"
            );
            assert!(
                !error.contains("unknown category"),
                "{filter} is a product category, not an unknown one: {error}"
            );
            assert!(error.contains(reason), "{filter}: {error}");
        }
    }

    #[test]
    fn not_carried_categories_accept_the_singular_spelling() {
        assert!(not_carried_category("record_processors").is_some());
        assert!(not_carried_category("record_processor").is_some());
        assert!(not_carried_category("dataset_composer").is_some());
        assert!(not_carried_category("plot").is_some());
        // `plot` is already singular, so the plural spelling must resolve too.
        assert!(not_carried_category("plots").is_some());
        assert!(not_carried_category("workloa").is_none());
    }

    #[test]

    fn a_category_ending_in_s_has_no_truncated_alias() {
        // `search_recipe_post_process` ends in `s`, so a blanket suffix strip
        // would resolve the misspelling below.
        assert_eq!(canonical_category("search_recipe_post_proces"), None);
        assert_eq!(
            canonical_category("search_recipe_post_process"),
            Some("search_recipe_post_process"),
            "the category itself still resolves"
        );
    }

    #[test]
    fn category_filter_trims_and_forgoes_pascal_case_split_as_native_additions() {
        // Both are deliberate over-acceptances on a read-only introspection
        // command: `category_key` trims before calling `normalize_ident`, and
        // native AIPerf does not reproduce cyclopts' PascalCase split, which is
        // what makes the oracle refuse `EndPoint` (it becomes `end-point`) and
        // `" endpoint"` (untrimmed).
        assert_eq!(canonical_category("  workloads  "), Some("workloads"));
        assert_eq!(canonical_category("EndPoint"), Some("endpoints"));
    }

    #[test]
    fn unknown_category_filter_still_fails_after_normalization() {
        // Normalization must not turn a genuine miss into a match.
        assert_eq!(canonical_category("workloa"), None);
        assert_eq!(canonical_category("ENDPOIN"), None);
        assert_eq!(canonical_category(""), None);
        assert_eq!(canonical_category("_"), None);
        assert_eq!(canonical_category("   "), None);
    }

    #[test]
    fn every_singular_alias_names_a_compiled_category() {
        for (singular, canonical) in CATEGORY_SINGULAR_ALIASES {
            if CATEGORIES.contains(canonical) {
                assert_eq!(canonical_category(singular), Some(*canonical));
            } else {
                assert_eq!(
                    canonical_category(singular),
                    None,
                    "alias {singular:?} must not resolve to an uncompiled category"
                );
            }
        }
    }

    #[test]
    fn every_plural_category_has_a_singular_alias() {
        // The alias table (rather than a blanket `strip_suffix('s')`, which would accept
        // a misspelling of any category merely ending in `s`) means a
        // new plural category does not resolve its singular spelling
        // automatically, so adding one to CATEGORIES without an alias row would
        // silently drop a spelling. This reverse
        // guard is what fails then: `every_singular_alias_names_a_compiled_category`
        // only walks the table and cannot notice the omission.
        // `search_recipe_post_process` is the one category whose trailing `s` is
        // not a plural marker.
        for category in CATEGORIES {
            let category = *category;
            if category == "search_recipe_post_process" {
                continue;
            }
            let Some(singular) = category.strip_suffix('s') else {
                continue;
            };
            assert!(
                CATEGORY_SINGULAR_ALIASES.contains(&(singular, category)),
                "category {category:?} has no singular alias {singular:?}; the alias \
                 table must list it or the singular spelling stops resolving"
            );
            assert_eq!(
                canonical_category(singular),
                Some(category),
                "singular {singular:?} must resolve to {category:?}"
            );
        }
    }

    #[test]
    fn post_process_listing_projects_the_compiled_catalog() {
        // The oracle's `aiperf plugins search_recipe_post_process` lists its
        // plugin category; the native equivalent projects the compiled
        // catalog, so every accepted `postProcess.handler` is discoverable.
        let rows = collect_rows(Some("search_recipe_post_process")).expect("category resolves");

        let mut expected = POST_PROCESS_HANDLERS
            .iter()
            .map(|handler| (handler.name, handler.description))
            .collect::<Vec<_>>();
        expected.sort_unstable_by(|a, b| a.0.cmp(b.0));

        assert_eq!(row_facts(&rows), expected);
        assert!(
            rows.iter()
                .all(|row| row.category == "search_recipe_post_process")
        );
        assert_eq!(rows.len(), POST_PROCESS_HANDLERS.len());
    }

    #[test]
    fn search_planner_listing_projects_the_validated_catalog() {
        // The oracle's `search_planner` category lists four planners; the
        // native binary validates `--search-planner` against the same table.
        // `collect_rows` sorts by id, so compare against the catalog sorted the
        // same way rather than in the oracle's declaration order.
        let rows = collect_rows(Some("search_planner")).expect("singular category resolves");

        let mut expected = aiperf_workloads::resolve::config::planner_catalog::SEARCH_PLANNERS
            .iter()
            .map(|descriptor| (descriptor.id, descriptor.description))
            .collect::<Vec<_>>();
        expected.sort_unstable_by(|left, right| left.0.cmp(right.0));
        assert_eq!(row_facts(&rows), expected);
        assert!(rows.iter().all(|row| row.category == "search_planners"));
        assert_eq!(rows.len(), 4, "the oracle declares exactly four planners");
    }

    #[test]
    fn request_signer_listing_projects_the_implemented_signer() {
        let rows = collect_rows(Some("request_signer")).expect("singular category resolves");

        assert_eq!(
            row_facts(&rows),
            [(
                aiperf_core::transport_http_wire::sigv4::REQUEST_SIGNER_ID,
                aiperf_core::transport_http_wire::sigv4::REQUEST_SIGNER_DESCRIPTION,
            )]
        );
        assert!(rows.iter().all(|row| row.category == "request_signers"));
    }

    #[test]
    fn render_table_pads_every_column_but_the_last() {
        let table = render_table(
            &["a", "bb", "c"],
            &[
                vec!["xx".to_owned(), "y".to_owned(), "z".to_owned()],
                vec!["x".to_owned(), "yyy".to_owned(), "z".to_owned()],
            ],
        );

        assert_eq!(table, "a   bb   c\nxx  y    z\nx   yyy  z\n");
    }

    #[cfg(not(feature = "streaming"))]
    #[test]
    fn streaming_category_filter_is_rejected_without_streaming() {
        let error = match collect_rows(Some("stream_sources")) {
            Ok(_) => panic!("uncompiled streaming category must be rejected"),
            Err(error) => error,
        };

        assert!(
            error
                .to_string()
                .contains("unknown category \"stream_sources\""),
            "{error:#}"
        );
    }

    #[cfg(feature = "streaming")]
    #[test]
    fn streaming_listings_project_every_frozen_descriptor() {
        let registry = NativeAIPerfRegistryFactory
            .build()
            .expect("compose the native registry");
        let cases = [
            (
                "stream_sources",
                registry
                    .stream_source_descriptors()
                    .into_iter()
                    .map(|descriptor| (descriptor.id, descriptor.description))
                    .collect::<Vec<_>>(),
            ),
            (
                "stream_formats",
                registry
                    .stream_format_descriptors()
                    .into_iter()
                    .map(|descriptor| (descriptor.id, descriptor.description))
                    .collect::<Vec<_>>(),
            ),
            (
                "stream_session_programs",
                registry
                    .stream_session_program_descriptors()
                    .into_iter()
                    .map(|descriptor| (descriptor.id, descriptor.description))
                    .collect::<Vec<_>>(),
            ),
            (
                "stream_action_sinks",
                registry
                    .stream_action_sink_descriptors()
                    .into_iter()
                    .map(|descriptor| (descriptor.id, descriptor.description))
                    .collect::<Vec<_>>(),
            ),
        ];

        for (category, expected) in cases {
            let rows = collect_rows(Some(category)).expect("list streaming plugins");

            assert_eq!(row_facts(&rows), expected, "category {category}");
            assert!(
                rows.iter().all(|row| row.category == category),
                "category {category}"
            );
        }
    }
}
