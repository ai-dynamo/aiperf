// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A command surface owner (`owner = compare`): the generated clap fragment
//! carries the declared description and footer, a positional, a cyclopts
//! negation pair whose last flag wins (`negation_overrides`), an
//! `optional_value` bool with `require_equals`, and `requires` /
//! `conflicts_with` relations, a pinned `display_order`, and its descriptors
//! list every spelling. A CLI-only surface option needs no `validate`,
//! `absence`, or `auto`.

use aiperf_core::canonical_options;

fn parse_bool(value: &str) -> Result<bool, String> {
    match value {
        "true" => Ok(true),
        "false" => Ok(false),
        _ => Err("expected true or false".to_owned()),
    }
}

canonical_options! {
    owner = compare;
    about = "Compare two summaries";
    after_help = "Footer text";

    /// The inputs.
    #[option(cli(long = "files", positional = true, shape = repeated, value_name = "SUMMARY", help = "Summaries to compare"))]
    files: Vec<String>;

    /// A cyclopts negation pair.
    #[option(cli(long = "strict", shape = switch, negation = "no-strict", negation_overrides = true, help = "Fail on warnings"))]
    strict: bool;

    /// An inline cyclopts bool.
    #[option(cli(long = "force", shape = optional_value, require_equals = true, value_parser = parse_bool, help = "Skip the prompt"))]
    force: bool;

    /// A value that requires another.
    #[option(cli(long = "stat", requires = "metric", help = "Stat key"))]
    stat: String;

    /// The required companion, refused beside `--all`.
    #[option(cli(long = "metric", conflicts_with = "all", help = "Metric tag"))]
    metric: String;

    /// A switch conflicting with `--metric`.
    #[option(cli(long = "all", shape = switch, display_order = 0, help = "Every metric"))]
    all: bool;
}

fn main() {
    use aiperf_core::config::authoring::cli::CanonicalCliArgs;

    struct Cli {
        args: CanonicalCompareArgs,
    }

    impl Cli {
        fn try_parse_from<T: AsRef<str>>(
            argv: impl IntoIterator<Item = T>,
        ) -> Result<Self, String> {
            let argv: Vec<T> = argv.into_iter().skip(1).collect();
            let argv: Vec<&str> = argv.iter().map(AsRef::as_ref).collect();
            aiperf_core::config::authoring::cli::test_args::parse(&argv).map(|args| Self { args })
        }

        fn parse_from<T: AsRef<str>>(argv: impl IntoIterator<Item = T>) -> Self {
            Self::try_parse_from(argv).expect("bind the fixture fragment")
        }
    }

    let parsed = Cli::parse_from(["compare", "a.json", "b.json", "--strict", "--no-strict"]);
    assert_eq!(parsed.args.files, ["a.json", "b.json"]);
    assert!(
        !parsed.args.strict && parsed.args.no_strict,
        "the last flag wins"
    );
    let parsed = Cli::parse_from(["compare", "--no-strict", "--strict", "--force=false"]);
    assert!(parsed.args.strict && !parsed.args.no_strict);
    assert_eq!(parsed.args.force, Some(false));
    // `--force false` is not an inline value: the bare flag authors `true`
    // and `false` lands in the positional.
    let parsed = Cli::parse_from(["compare", "--force", "false"]);
    assert_eq!(parsed.args.force, Some(true), "require_equals");
    assert_eq!(parsed.args.files, ["false"]);
    assert!(
        Cli::try_parse_from(["compare", "--stat", "avg"]).is_err(),
        "requires"
    );
    assert!(
        Cli::try_parse_from(["compare", "--metric", "m", "--all"]).is_err(),
        "conflicts"
    );

    // The command settings and the explicit display order the command host
    // renders (`display_order = 0` lists `--all` first although it is
    // declared last).
    let fragment = CanonicalCompareArgs::FRAGMENT;
    assert!(
        fragment
            .about
            .is_some_and(|about| about.starts_with("Compare two summaries")),
        "{fragment:?}"
    );
    assert!(
        fragment
            .after_help
            .is_some_and(|after| after.contains("Footer text")),
        "{fragment:?}"
    );
    let all = fragment.args.iter().find(|arg| arg.id == "all").unwrap();
    assert_eq!(all.display_order, Some(0));

    let spellings: Vec<&str> = COMPARE_CANONICAL_OPTIONS
        .iter()
        .flat_map(|descriptor| {
            descriptor
                .cli
                .iter()
                .flat_map(|cli| std::iter::once(cli.long).chain(cli.aliases.iter().copied()))
        })
        .collect();
    assert!(spellings.contains(&"no-strict"), "{spellings:?}");
    assert_eq!(COMPARE_CANONICAL_OPTIONS[1].path, "compare.strict");
    let strict = COMPARE_CANONICAL_OPTIONS[1].cli.unwrap();
    assert_eq!(strict.negation, Some("no-strict"));
    assert_eq!(strict.selector, None);
    assert_eq!(COMPARE_CANONICAL_OPTIONS[0].cli.unwrap().negation, None);
}
