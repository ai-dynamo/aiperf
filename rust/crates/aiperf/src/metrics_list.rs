// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! `aiperf metrics` command: introspection of the metric definition registry.
//!
//! Render-time only. `metrics list` prints one row per registered definition
//! (sorted by namespaced id); `metrics describe <id>` prints a single
//! definition's fields; `--markdown` on `list` emits a docs-ready table.

use std::collections::HashMap;
use std::fmt::Write as _;

use aiperf_core::model::metrics::definition::{self, Definition};

/// Reverse index from a registered definition to the sorted key it is
/// registered under.
///
/// Metric ids are keyed as `aiperf.<bare id>` while analyzer definitions carry
/// an already-namespaced `def.id`. The registry exposes the keys through
/// [`definition::ids_sorted`], so the display id is resolved by matching a
/// definition back to a key rather than re-deriving the namespace. Building the
/// index once keeps resolution O(K) instead of scanning every key per
/// definition.
fn namespaced_ids_by_definition() -> HashMap<*const Definition, String> {
    let mut ids: HashMap<*const Definition, String> = HashMap::new();
    for key in definition::ids_sorted() {
        if let Some(def) = definition::definition(&key) {
            // `ids_sorted` is lexicographic, so the first key seen for a
            // definition is the one a per-definition scan would have picked.
            ids.entry(std::ptr::from_ref(def)).or_insert(key);
        }
    }
    ids
}

/// Namespaced id under which `def` is registered, resolved through
/// [`namespaced_ids_by_definition`].
fn namespaced_id_for(def: &Definition, ids: &HashMap<*const Definition, String>) -> String {
    ids.get(&std::ptr::from_ref(def))
        .cloned()
        // Fallback: the bare id is used as a last resort if no key matched
        // (should not happen for registered definitions).
        .unwrap_or_else(|| def.id.to_string())
}

/// Up to `limit` registered metric ids related to `query`: bare-name
/// substring matches in either direction, alphabetically (ids_sorted order).
fn nearest_metric_ids(query: &str, limit: usize) -> Vec<String> {
    let bare = query.rsplit('.').next().unwrap_or(query);
    let matches: Vec<String> = definition::ids_sorted()
        .into_iter()
        .filter(|id| {
            let id_bare = id.rsplit('.').next().unwrap_or(id);
            !bare.is_empty() && (id_bare.contains(bare) || bare.contains(id_bare))
        })
        .collect();
    matches.into_iter().take(limit).collect()
}

/// Entry point for `aiperf metrics ...`.
pub fn run(args: &[String]) -> anyhow::Result<i32> {
    match args.first().map(String::as_str) {
        Some("list") => run_list(&args[1..]),
        Some("describe") => run_describe(&args[1..]),
        Some("-h" | "--help") => print_help(),
        Some(other) => {
            let _ = aiperf_core::terminal::output::emit_err(&format!(
                "aiperf metrics: unknown subcommand {other:?}; expected `list` or `describe`\n"
            ));
            Ok(2)
        }
        None => print_help(),
    }
}

fn print_help() -> anyhow::Result<i32> {
    aiperf_core::terminal::output::emit(
        "List and describe metric definitions\n\nUsage: aiperf metrics <COMMAND> [ARGS...]\n\nCommands:\n  list      List every registered metric definition\n  describe  Print one metric definition's fields\n\nOptions:\n  -h, --help  Print help\n",
    )?;
    Ok(0)
}

/// Returns every definition paired with its display id, sorted by that id.
fn sorted_rows() -> Vec<(String, &'static Definition)> {
    let ids = namespaced_ids_by_definition();
    let mut rows: Vec<(String, &'static Definition)> = definition::all_definitions()
        .into_iter()
        .map(|def| (namespaced_id_for(def, &ids), def))
        .collect();
    rows.sort_by(|a, b| a.0.cmp(&b.0));
    rows
}

fn run_list(args: &[String]) -> anyhow::Result<i32> {
    let Some(args) = crate::command_line::parse_canonical::<
        crate::canonical_options::commands::CanonicalMetricsListArgs,
    >("aiperf metrics list", args)?
    else {
        return Ok(0);
    };
    let rows = sorted_rows();
    let out = if args.markdown {
        render_markdown(&rows)
    } else {
        render_plain(&rows)
    };
    aiperf_core::terminal::output::emit(&out)?;
    Ok(0)
}

/// The `--markdown` docs-ready table: one row per definition, sorted by id.
fn render_markdown(rows: &[(String, &'static Definition)]) -> String {
    let mut out =
        String::from("| id | header | unit | larger_is_better |\n| --- | --- | --- | --- |\n");
    for (id, def) in rows {
        let _ = writeln!(
            out,
            "| `{}` | {} | {} | {} |",
            id, def.header, def.unit, def.larger_is_better
        );
    }
    out
}

/// The fixed-width plain table: one row per definition, sorted by id.
fn render_plain(rows: &[(String, &'static Definition)]) -> String {
    let id_w = rows
        .iter()
        .map(|(id, _)| id.len())
        .chain(std::iter::once("id".len()))
        .max()
        .unwrap_or(2);
    let hdr_w = rows
        .iter()
        .map(|(_, d)| d.header.len())
        .chain(std::iter::once("header".len()))
        .max()
        .unwrap_or(6);
    let unit_w = rows
        .iter()
        .map(|(_, d)| d.unit.as_str().len())
        .chain(std::iter::once("unit".len()))
        .max()
        .unwrap_or(4);

    let mut out = format!(
        "{:<id_w$}  {:<hdr_w$}  {:<unit_w$}  larger_is_better\n",
        "id", "header", "unit"
    );
    for (id, def) in rows {
        let _ = writeln!(
            out,
            "{:<id_w$}  {:<hdr_w$}  {:<unit_w$}  {}",
            id,
            def.header,
            def.unit.as_str(),
            def.larger_is_better
        );
    }
    out
}

fn run_describe(args: &[String]) -> anyhow::Result<i32> {
    let Some(args) = crate::command_line::parse_canonical::<
        crate::canonical_options::commands::CanonicalMetricsDescribeArgs,
    >("aiperf metrics describe", args)?
    else {
        return Ok(0);
    };
    let Some(id) = args.id.as_ref() else {
        let _ = aiperf_core::terminal::output::emit_err("aiperf metrics describe: missing <id>\n");
        return Ok(2);
    };

    // Bare summary spellings (request_latency) resolve under
    // the aiperf namespace rather than failing as unknown.
    let resolved = if id.contains('.') {
        id.clone()
    } else {
        format!("aiperf.{id}")
    };
    // The dataset-analysis CSV emits concrete row names composed from the
    // analyzer base concepts (`aiperf_results::export::dataset_analysis`):
    // bare aggregates (`isl`, `total`, `queue_delay_ms`), per-turn rows
    // (`turn0_isl`, `turn3_osl`) and per-conversation rows (`conv[a]_osl`).
    // Those are names the tool itself printed, so `describe` resolves them —
    // with or without the `analyzer.` namespace — through
    // `definition::resolve`, the inverse of that writer's row composition.
    // A registered `aiperf.*` id still wins over an analyzer row of the same
    // bare spelling because it is looked up first.
    let Some(def) = definition::definition(&resolved)
        .or_else(|| definition::definition(id))
        .or_else(|| definition::resolve(id))
    else {
        let suggestion = nearest_metric_ids(id, 3);
        if suggestion.is_empty() {
            let _ = aiperf_core::terminal::output::emit_err(&format!(
                "aiperf metrics describe: unknown metric {id:?}\n"
            ));
        } else {
            let _ = aiperf_core::terminal::output::emit_err(&format!(
                "aiperf metrics describe: unknown metric {id:?}; did you mean {}?\n",
                suggestion
                    .iter()
                    .map(|s| format!("{s:?}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        // The metric registry is compiled into the binary, so an unrecognised
        // id is an invalid argument value decided from argv alone. The exit
        // code policy (the CLI exit-codes reference) assigns that the
        // usage code 2, not the runtime-failure code 1.
        return Ok(2);
    };

    let ids = namespaced_ids_by_definition();
    let mut out = format!(
        "id:               {}\nheader:           {}\n",
        namespaced_id_for(def, &ids),
        def.header
    );
    if let Some(sh) = def.short_header {
        out.push_str(&format!("short_header:     {sh}\n"));
    }
    out.push_str(&format!(
        "unit:             {}\ndisplay_unit:     {}\nlarger_is_better: {}\nvalue_type:       {:?}\n",
        def.unit,
        def.effective_display_unit(),
        def.larger_is_better,
        def.value_type
    ));
    aiperf_core::terminal::output::emit(&out)?;
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_metric_ids_matches_substrings_in_either_direction() {
        // Bare query contained in registered ids.
        let hits = nearest_metric_ids("time_to_first_token", 5);
        assert!(
            hits.iter().any(|id| id.contains("time_to_first_token")),
            "{hits:?}"
        );
        // Query that contains a registered bare id (the reverse direction).
        let reverse = nearest_metric_ids("request_latency_extra_words", 5);
        assert!(
            reverse.iter().any(|id| id.ends_with("request_latency")),
            "{reverse:?}"
        );
        // Respect the limit.
        assert!(nearest_metric_ids("token", 3).len() <= 3);
    }

    #[test]
    fn nearest_metric_ids_returns_empty_for_unrelated_and_empty_queries() {
        assert!(
            nearest_metric_ids("zz_no_such_metric_zz", 3).is_empty(),
            "an unrelated query has no neighbors"
        );
        assert!(
            nearest_metric_ids("", 3).is_empty(),
            "an empty query must not match every id"
        );
    }

    #[test]
    fn describe_resolves_bare_and_namespaced_ids() {
        // The bare summary spelling resolves under the
        // aiperf namespace, and the fully namespaced id resolves directly.
        assert_eq!(
            run_describe(&["request_latency".to_string()]).unwrap(),
            0,
            "bare id resolves"
        );
        assert_eq!(
            run_describe(&["aiperf.request_latency".to_string()]).unwrap(),
            0,
            "namespaced id resolves"
        );
    }

    #[test]
    fn describe_resolves_emitted_dataset_analysis_row_names() {
        // The dataset-analysis CSV emits concrete row names composed from the
        // analyzer base concepts (`dataset_analysis.rs`). A name the tool
        // printed must be describable, so `describe` resolves it through
        // `definition::resolve`. `turn12_think_time_ms` pins multi-digit turn
        // indices; the namespaced spelling is what the `--id` help documents.
        for name in [
            "turn0_isl",
            "turn3_osl",
            "turn12_think_time_ms",
            "analyzer.turn0_isl",
            "turns_per_conversation",
            "isl",
            "osl",
            "total",
            "isl_osl_ratio",
            "queue_delay_ms",
            "conv[a]_isl",
            "conv[session-7]_osl",
        ] {
            assert_eq!(
                run_describe(&[name.to_string()]).unwrap(),
                0,
                "describe must resolve the emitted analyzer row name {name:?}"
            );
        }
        // The fallback must not turn a genuinely unknown id into a hit.
        assert_eq!(
            run_describe(&["turn0_zz_no_such_suffix".to_string()]).unwrap(),
            2,
            "an unknown parameterized suffix must still fail"
        );
    }

    #[test]
    fn describe_unknown_ids_return_two_and_missing_id_returns_two() {
        // The registry is compiled into the binary, so an unknown id is an
        // invalid argument value decided from argv alone: usage code 2, not
        // the runtime-failure code 1.
        assert_eq!(
            run_describe(&["zz_no_such_metric_zz".to_string()]).unwrap(),
            2,
            "unknown id exits 2"
        );
        assert_eq!(run_describe(&[]).unwrap(), 2, "missing id exits 2");
    }

    /// A per-definition scan over every key, the differential oracle for the
    /// reverse-map lookup.
    fn namespaced_id_for_scan(def: &Definition, keys: &[String]) -> String {
        for key in keys {
            if let Some(found) = definition::definition(key)
                && std::ptr::eq(found, def)
            {
                return key.clone();
            }
        }
        def.id.to_string()
    }

    /// The `format!` + `push_str` rendering (`unit.to_string()`), the
    /// differential oracle for the `write!`-based renderers.
    fn render_oracle(rows: &[(String, &'static Definition)], markdown: bool) -> String {
        if markdown {
            let mut out = String::from(
                "| id | header | unit | larger_is_better |\n| --- | --- | --- | --- |\n",
            );
            for (id, def) in rows {
                out.push_str(&format!(
                    "| `{}` | {} | {} | {} |\n",
                    id, def.header, def.unit, def.larger_is_better
                ));
            }
            return out;
        }
        let id_w = rows
            .iter()
            .map(|(id, _)| id.len())
            .chain(std::iter::once("id".len()))
            .max()
            .unwrap_or(2);
        let hdr_w = rows
            .iter()
            .map(|(_, d)| d.header.len())
            .chain(std::iter::once("header".len()))
            .max()
            .unwrap_or(6);
        let unit_w = rows
            .iter()
            .map(|(_, d)| d.unit.to_string().len())
            .chain(std::iter::once("unit".len()))
            .max()
            .unwrap_or(4);
        let mut out = format!(
            "{:<id_w$}  {:<hdr_w$}  {:<unit_w$}  larger_is_better\n",
            "id", "header", "unit"
        );
        for (id, def) in rows {
            out.push_str(&format!(
                "{:<id_w$}  {:<hdr_w$}  {:<unit_w$}  {}\n",
                id,
                def.header,
                def.unit.to_string(),
                def.larger_is_better
            ));
        }
        out
    }

    #[test]
    fn rendered_tables_are_byte_identical_to_the_scan_based_implementation() {
        // The reverse-map id resolution and the `write!`/`as_str()` renderers
        // must emit byte-identical text to a scan-and-`format!` construction.
        // The oracle below is that construction, evaluated over the live
        // registry.
        let keys = definition::ids_sorted();
        let mut oracle: Vec<(String, &'static Definition)> = definition::all_definitions()
            .into_iter()
            .map(|def| (namespaced_id_for_scan(def, &keys), def))
            .collect();
        oracle.sort_by(|a, b| a.0.cmp(&b.0));

        let rows = sorted_rows();
        assert_eq!(rows, oracle, "resolved rows changed");
        assert_eq!(
            render_markdown(&rows),
            render_oracle(&oracle, true),
            "markdown table changed"
        );
        assert_eq!(
            render_plain(&rows),
            render_oracle(&oracle, false),
            "plain table changed"
        );
        // The tables must be non-trivial for the comparison to mean anything.
        assert!(rows.len() > 100, "only {} rows rendered", rows.len());
    }
}
