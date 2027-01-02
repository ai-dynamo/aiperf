// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The command host's clap assembly of generated CLI fragments.
//!
//! `canonical_options!` describes each owner's CLI fragment as data
//! ([`CliFragment`]) and binds it through [`CanonicalCliArgs::from_args`];
//! the option owners compile no parser. This module builds the clap
//! arguments from that description with exactly the settings a clap derive
//! of the same fields applied — group, value names, actions, value parsers,
//! `num_args`, requiredness, then the declared settings — so help, usage,
//! diagnostics and exit codes match the derived surface byte for byte, and
//! adapts the parse result back to [`CliArgs`].

use std::ffi::OsStr;
use std::ops::{Deref, DerefMut};

use aiperf_core::config::authoring::cli::{
    CanonicalCliArgs, CliArg, CliArgs, CliFragment, CliInteger, CliNumArgs, CliValueParser,
    CliValueShape,
};
use clap::builder::{PossibleValue, PossibleValuesParser, ValueParser};
use clap::{Arg, ArgAction, ArgGroup, ArgMatches, Command};

/// Add `fragment`'s group and arguments to `command`, then its command
/// settings, in the order a derived `Args::augment_args` applies them.
pub fn build_command(command: Command, fragment: &CliFragment) -> Command {
    let mut command = command.group(
        ArgGroup::new(fragment.group)
            .multiple(true)
            .args(fragment.args.iter().map(|arg| arg.id)),
    );
    for spec in fragment.args {
        command = command.arg(build_arg(spec));
    }
    if let Some(about) = fragment.about {
        command = command.about(about);
    }
    if let Some(after_help) = fragment.after_help {
        command = command.after_help(after_help);
    }
    command
}

/// One clap argument from its description.
fn build_arg(spec: &CliArg) -> Arg {
    let mut arg = Arg::new(spec.id).value_name(spec.value_name);
    arg = match &spec.shape {
        CliValueShape::Switch => arg
            .required(false)
            .value_parser(clap::value_parser!(bool))
            .action(ArgAction::SetTrue),
        CliValueShape::Count => arg
            .required(false)
            .value_parser(clap::value_parser!(u8))
            .action(ArgAction::Count),
        CliValueShape::Value(value) => {
            if let Some(num_args) = value.num_args {
                arg = arg.num_args(num_args_range(num_args));
            }
            arg.required(spec.required)
                .value_parser(value_parser(value.parser))
                .action(if value.append {
                    ArgAction::Append
                } else {
                    ArgAction::Set
                })
        }
    };
    if let Some(long) = spec.long {
        arg = arg.long(long);
    }
    if !spec.help.is_empty() {
        arg = arg.help(spec.help);
    }
    if let Some(heading) = spec.heading {
        arg = arg.help_heading(heading);
    }
    if let Some(short) = spec.short {
        arg = arg.short(short);
    }
    if !spec.visible_aliases.is_empty() {
        arg = arg.visible_aliases(spec.visible_aliases);
    }
    for other in spec.conflicts_with {
        arg = arg.conflicts_with(other);
    }
    for other in spec.overrides_with {
        arg = arg.overrides_with(other);
    }
    for other in spec.requires {
        arg = arg.requires(other);
    }
    if spec.hidden {
        arg = arg.hide(true);
    }
    if let Some(position) = spec.display_order {
        arg = arg.display_order(position);
    }
    if let CliValueShape::Value(value) = &spec.shape {
        if value.allow_hyphen_values {
            arg = arg.allow_hyphen_values(true);
        }
        if value.require_equals {
            arg = arg.require_equals(true);
        }
        if let Some(delimiter) = value.delimiter {
            arg = arg.value_delimiter(delimiter);
        }
        if let Some(default) = value.default_value {
            arg = arg.default_value(default);
        }
        if let Some(missing) = value.default_missing_value {
            arg = arg.default_missing_value(missing);
        }
        if value.ignore_case {
            arg = arg.ignore_case(true);
        }
    }
    arg
}

fn num_args_range(num_args: CliNumArgs) -> clap::builder::ValueRange {
    match num_args.max {
        Some(max) => (num_args.min..=max).into(),
        None => (num_args.min..).into(),
    }
}

/// The clap parser a derive selects for the described value.
fn value_parser(parser: CliValueParser) -> ValueParser {
    match parser {
        CliValueParser::String => clap::value_parser!(String),
        CliValueParser::OsString => clap::value_parser!(std::ffi::OsString),
        CliValueParser::PathBuf => clap::value_parser!(std::path::PathBuf),
        CliValueParser::Bool => clap::value_parser!(bool),
        CliValueParser::Integer { kind, range } => integer_parser(kind, range),
        CliValueParser::PossibleValues(values) => {
            PossibleValuesParser::new(values.iter().map(|value| {
                PossibleValue::new(value.name)
                    .aliases(value.aliases.iter().copied())
                    .hide(value.hidden)
            }))
            .into()
        }
        CliValueParser::Parse(parse) => {
            ValueParser::new(move |raw: &str| parse(raw).map(|()| raw.to_owned()))
        }
    }
}

fn integer_parser(
    kind: CliInteger,
    range: Option<(std::ops::Bound<i64>, std::ops::Bound<i64>)>,
) -> ValueParser {
    macro_rules! ranged {
        ($ty:ty) => {
            match range {
                Some(range) => clap::value_parser!($ty).range(range).into(),
                None => clap::value_parser!($ty).into(),
            }
        };
    }
    match kind {
        CliInteger::I8 => ranged!(i8),
        CliInteger::U8 => ranged!(u8),
        CliInteger::I16 => ranged!(i16),
        CliInteger::U16 => ranged!(u16),
        CliInteger::I32 => ranged!(i32),
        CliInteger::U32 => ranged!(u32),
        CliInteger::I64 => ranged!(i64),
        CliInteger::U64 => match range {
            Some((start, end)) => {
                let unsigned = |bound: std::ops::Bound<i64>| match bound {
                    std::ops::Bound::Included(value) => {
                        std::ops::Bound::Included(u64::try_from(value).unwrap_or(0))
                    }
                    std::ops::Bound::Excluded(value) => {
                        std::ops::Bound::Excluded(u64::try_from(value).unwrap_or(0))
                    }
                    std::ops::Bound::Unbounded => std::ops::Bound::Unbounded,
                };
                clap::value_parser!(u64)
                    .range((unsigned(start), unsigned(end)))
                    .into()
            }
            None => clap::value_parser!(u64).into(),
        },
    }
}

/// Parse `args` as the whole command surface `path` declared by fragment
/// `F` (help printed and `None` returned on `--help`; usage errors exit 2),
/// with the shared clap outcome rendering of every declared leaf command.
pub fn parse_canonical<F: CanonicalCliArgs>(
    path: &str,
    args: &[String],
) -> anyhow::Result<Option<F>> {
    crate::common::clap_output::parse_surface::<CanonicalArgs<F>>(path, args)
        .map(|parsed| parsed.map(CanonicalArgs::into_inner))
}

/// A clap parse result as the generated fragments read it.
pub struct MatchedArgs<'a>(pub &'a ArgMatches);

impl CliArgs for MatchedArgs<'_> {
    fn values(&self, id: &str) -> Option<Vec<&OsStr>> {
        self.0
            .try_get_raw(id)
            .ok()
            .flatten()
            .map(|values| values.collect())
    }

    fn flag(&self, id: &str) -> bool {
        self.0
            .try_get_one::<bool>(id)
            .ok()
            .flatten()
            .copied()
            .unwrap_or(false)
    }

    fn count(&self, id: &str) -> u8 {
        self.0
            .try_get_one::<u8>(id)
            .ok()
            .flatten()
            .copied()
            .unwrap_or(0)
    }
}

/// A generated CLI fragment mounted as clap arguments: flatten it into a
/// derived command or parse it as a whole command surface.
#[derive(Clone, Default)]
pub struct CanonicalArgs<F>(pub F);

impl<F> CanonicalArgs<F> {
    /// The bound fragment.
    pub fn into_inner(self) -> F {
        self.0
    }
}

impl<F> Deref for CanonicalArgs<F> {
    type Target = F;

    fn deref(&self) -> &F {
        &self.0
    }
}

impl<F> DerefMut for CanonicalArgs<F> {
    fn deref_mut(&mut self) -> &mut F {
        &mut self.0
    }
}

impl<F: std::fmt::Debug> std::fmt::Debug for CanonicalArgs<F> {
    /// Formats as the fragment itself.
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(formatter)
    }
}

impl<F: CanonicalCliArgs> clap::FromArgMatches for CanonicalArgs<F> {
    fn from_arg_matches(matches: &ArgMatches) -> Result<Self, clap::Error> {
        F::from_args(&MatchedArgs(matches))
            .map(Self)
            .map_err(|message| clap::Error::raw(clap::error::ErrorKind::ValueValidation, message))
    }

    fn update_from_arg_matches(&mut self, matches: &ArgMatches) -> Result<(), clap::Error> {
        *self = Self::from_arg_matches(matches)?;
        Ok(())
    }
}

impl<F: CanonicalCliArgs> clap::Args for CanonicalArgs<F> {
    fn group_id() -> Option<clap::Id> {
        Some(clap::Id::from(F::FRAGMENT.group))
    }

    fn augment_args(command: Command) -> Command {
        build_command(command, &F::FRAGMENT)
    }

    fn augment_args_for_update(command: Command) -> Command {
        build_command(command, &F::FRAGMENT)
    }
}

#[cfg(test)]
mod tests {
    use crate::tools::canonical_options::CanonicalValidateArgs;

    fn validate_error(argv: &[&str]) -> String {
        let argv: Vec<String> = argv.iter().map(|arg| (*arg).to_owned()).collect();
        super::parse_canonical::<CanonicalValidateArgs>("aiperf validate", &argv)
            .expect_err("a usage error")
            .to_string()
    }

    /// `validate mooncake-trace a b` fails loudly instead of silently
    /// validating `b`.
    #[test]
    fn validate_rejects_a_third_positional_instead_of_overwriting_the_input() {
        let message = validate_error(&["mooncake-trace", "a.csv", "b.csv"]);
        assert!(message.contains("unexpected argument"), "{message}");
        assert!(message.contains("b.csv"), "{message}");
    }

    /// `--input a --input b` fails loudly instead of validating `b`.
    #[test]
    fn validate_rejects_a_repeated_input_flag_instead_of_last_wins() {
        let message = validate_error(&["mooncake-trace", "--input", "a.csv", "--input", "b.csv"]);
        assert!(
            message.contains("cannot be used multiple times"),
            "{message}"
        );
    }

    #[test]
    fn validate_rejects_an_unknown_flag() {
        let message = validate_error(&["mooncake-trace", "--bogus"]);
        assert!(
            message.contains("unexpected argument '--bogus'"),
            "{message}"
        );
    }

    /// A parsed surface binds every declared value.
    #[test]
    fn validate_binds_its_positionals_and_flags() {
        let argv: Vec<String> = ["mooncake-trace", "--input", "trace.jsonl"]
            .iter()
            .map(|arg| (*arg).to_owned())
            .collect();
        let parsed = super::parse_canonical::<CanonicalValidateArgs>("aiperf validate", &argv)
            .expect("a valid invocation")
            .expect("not a help request");
        assert_eq!(parsed.target.as_deref(), Some("mooncake-trace"));
        assert_eq!(parsed.input, Some("trace.jsonl".into()));
        assert_eq!(parsed.path, None);
    }
}
