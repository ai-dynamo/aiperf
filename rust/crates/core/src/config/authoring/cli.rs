// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The complete command-line surface of a generated CLI fragment, as data.
//!
//! `canonical_options!` describes every argument of an owner's CLI fragment
//! with a [`CliArg`] and binds a parsed fragment through
//! [`CanonicalCliArgs::from_args`] over any [`CliArgs`] source. Nothing here
//! depends on a command-line parser: the command host builds its parser from
//! these descriptions and adapts its parse result to [`CliArgs`], so the
//! option owners compile no parser at all.

use std::ffi::OsStr;
use std::ops::Bound;

/// One argument of a generated CLI fragment: every setting the command
/// host's parser needs to accept, reject, and render it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CliArg {
    /// Argument id: the fragment field name, unique within a command.
    pub id: &'static str,
    /// Long spelling without the leading `--`; `None` for a positional.
    pub long: Option<&'static str>,
    /// Short spelling.
    pub short: Option<char>,
    /// Help text.
    pub help: &'static str,
    /// Help heading grouping the argument; `None` leaves it under the
    /// command's default `Options`.
    pub heading: Option<&'static str>,
    /// Explicit position within its heading; `None` keeps insertion order.
    pub display_order: Option<usize>,
    /// Value placeholder rendered in usage and help.
    pub value_name: &'static str,
    /// Further long spellings listed in help.
    pub visible_aliases: &'static [&'static str],
    /// Whether help omits the argument.
    pub hidden: bool,
    /// Ids of arguments this one may not be combined with.
    pub conflicts_with: &'static [&'static str],
    /// Ids of arguments this one overrides (the last given wins).
    pub overrides_with: &'static [&'static str],
    /// Ids of arguments this one requires.
    pub requires: &'static [&'static str],
    /// Whether the argument must be given.
    pub required: bool,
    /// Whether and how the argument takes values.
    pub shape: CliValueShape,
}

/// Whether and how one argument takes values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CliValueShape {
    /// A valueless flag whose presence sets `true`.
    Switch,
    /// A valueless flag counted per occurrence.
    Count,
    /// An argument that takes values.
    Value(CliValue),
}

/// The value grammar of one value-taking argument.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CliValue {
    /// Whether repeated occurrences accumulate (otherwise one occurrence).
    pub append: bool,
    /// Values per occurrence; `None` keeps the parser's default (one).
    pub num_args: Option<CliNumArgs>,
    /// Whether a value may start with `-`.
    pub allow_hyphen_values: bool,
    /// Whether the value must be attached with `=`.
    pub require_equals: bool,
    /// Character one value is split on.
    pub delimiter: Option<char>,
    /// Value used when the argument is absent.
    pub default_value: Option<&'static str>,
    /// Value used when the argument is given without one.
    pub default_missing_value: Option<&'static str>,
    /// Whether possible values match ignoring ASCII case.
    pub ignore_case: bool,
    /// How one raw value is checked.
    pub parser: CliValueParser,
}

/// Values per occurrence: `min..=max`, or `min..` when `max` is `None`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CliNumArgs {
    /// Fewest values.
    pub min: usize,
    /// Most values; `None` is unbounded.
    pub max: Option<usize>,
}

/// How one raw value is checked before the fragment binds it.
#[derive(Clone, Copy, Debug)]
pub enum CliValueParser {
    /// Any UTF-8 text.
    String,
    /// Any platform string.
    OsString,
    /// A non-empty platform path.
    PathBuf,
    /// Exactly `true` or `false`.
    Bool,
    /// An integer of `kind`, within `range` when declared (otherwise the
    /// type's own bounds).
    Integer {
        /// Integer type.
        kind: CliInteger,
        /// Declared bounds, clamped to the type's.
        range: Option<(Bound<i64>, Bound<i64>)>,
    },
    /// One of a closed list of values.
    PossibleValues(&'static [CliPossibleValue]),
    /// A named conversion; the error text is reported as the reason the
    /// value is invalid.
    Parse(fn(&str) -> Result<(), String>),
}

impl PartialEq for CliValueParser {
    /// Two `Parse` checks are equal only when they are the same function.
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::String, Self::String)
            | (Self::OsString, Self::OsString)
            | (Self::PathBuf, Self::PathBuf)
            | (Self::Bool, Self::Bool) => true,
            (
                Self::Integer { kind, range },
                Self::Integer {
                    kind: other_kind,
                    range: other_range,
                },
            ) => kind == other_kind && range == other_range,
            (Self::PossibleValues(values), Self::PossibleValues(other)) => values == other,
            (Self::Parse(parse), Self::Parse(other)) => std::ptr::fn_addr_eq(*parse, *other),
            _ => false,
        }
    }
}

impl Eq for CliValueParser {}

/// Integer value types with their own bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CliInteger {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
}

/// One accepted value of a closed list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CliPossibleValue {
    /// Canonical spelling, listed in help and diagnostics.
    pub name: &'static str,
    /// Further accepted spellings, never listed.
    pub aliases: &'static [&'static str],
    /// Whether help and diagnostics omit the value.
    pub hidden: bool,
}

/// A closed value type the CLI accepts by name.
pub trait CliValueEnum: std::str::FromStr {
    /// Every accepted value, in help order.
    const POSSIBLE_VALUES: &'static [CliPossibleValue];
}

/// The arguments of one generated CLI fragment and the command settings it
/// contributes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CliFragment {
    /// Group id joining the fragment's arguments (the fragment type name).
    pub group: &'static str,
    /// Command description, when the fragment is a whole command surface.
    pub about: Option<&'static str>,
    /// Text after the command's help, when declared.
    pub after_help: Option<&'static str>,
    /// Every argument, in insertion (help) order.
    pub args: &'static [CliArg],
}

/// A parse result the generated fragments bind from.
///
/// Values are raw (after delimiter splitting) and were already accepted by
/// the argument's [`CliValueParser`].
pub trait CliArgs {
    /// Raw values of argument `id`, or `None` when no source gave it.
    fn values(&self, id: &str) -> Option<Vec<&OsStr>>;
    /// Whether switch `id` is set.
    fn flag(&self, id: &str) -> bool;
    /// Occurrences of counted flag `id`.
    fn count(&self, id: &str) -> u8;
}

/// A generated CLI fragment: its surface and its binding.
pub trait CanonicalCliArgs: Sized {
    /// The fragment's command-line surface.
    const FRAGMENT: CliFragment;

    /// Bind the fragment from a parse result of [`Self::FRAGMENT`].
    fn from_args(args: &dyn CliArgs) -> Result<Self, String>;
}

/// A minimal argv binder for tests of generated fragments.
///
/// It accepts `--long[=value]`, visible aliases, `-s [value]`, switches,
/// counted flags, `num_args` value runs, `require_equals`, delimiters,
/// missing-value and absent defaults and positionals, checks each value with
/// its [`CliValueParser`], applies overrides (the last given wins) and
/// refuses conflicts and missing requirements, then binds through
/// [`CanonicalCliArgs::from_args`]. Its refusals are plain messages: the
/// command host's parser owns the user-facing grammar and diagnostics.
#[cfg(any(test, feature = "test-util"))]
pub mod test_args {
    use std::collections::BTreeMap;
    use std::ffi::OsStr;

    use super::{CanonicalCliArgs, CliArg, CliArgs, CliValue, CliValueParser, CliValueShape};

    /// The values each argument id received, in argv order.
    #[derive(Debug, Default)]
    struct Bound {
        values: BTreeMap<&'static str, Vec<String>>,
        counts: BTreeMap<&'static str, u8>,
    }

    impl Bound {
        fn has(&self, id: &str) -> bool {
            self.values.contains_key(id) || self.counts.contains_key(id)
        }

        /// Drop every argument `arg` and an earlier one override each other.
        fn override_by(&mut self, args: &[CliArg], arg: &CliArg) {
            for other in args {
                if other.id != arg.id
                    && (arg.overrides_with.contains(&other.id)
                        || other.overrides_with.contains(&arg.id))
                {
                    self.values.remove(other.id);
                    self.counts.remove(other.id);
                }
            }
        }
    }

    impl CliArgs for Bound {
        fn values(&self, id: &str) -> Option<Vec<&OsStr>> {
            self.values
                .get(id)
                .map(|values| values.iter().map(OsStr::new).collect())
        }

        fn flag(&self, id: &str) -> bool {
            self.counts.get(id).is_some_and(|count| *count > 0)
        }

        fn count(&self, id: &str) -> u8 {
            self.counts.get(id).copied().unwrap_or(0)
        }
    }

    fn check(arg: &CliArg, value: &CliValue, raw: &str) -> Result<(), String> {
        match value.parser {
            CliValueParser::Bool if raw != "true" && raw != "false" => {
                Err(format!("invalid value '{raw}' for `{}`", arg.id))
            }
            CliValueParser::PathBuf if raw.is_empty() => {
                Err(format!("a value is required for `{}`", arg.id))
            }
            CliValueParser::PossibleValues(values)
                if !values.iter().any(|candidate| {
                    std::iter::once(candidate.name)
                        .chain(candidate.aliases.iter().copied())
                        .any(|name| {
                            if value.ignore_case {
                                name.eq_ignore_ascii_case(raw)
                            } else {
                                name == raw
                            }
                        })
                }) =>
            {
                Err(format!("invalid value '{raw}' for `{}`", arg.id))
            }
            CliValueParser::Parse(parse) => parse(raw)
                .map_err(|error| format!("invalid value '{raw}' for `{}`: {error}", arg.id)),
            _ => Ok(()),
        }
    }

    fn push(bound: &mut Bound, arg: &CliArg, value: &CliValue, raw: &str) -> Result<(), String> {
        let pieces: Vec<&str> = match value.delimiter {
            Some(delimiter) => raw.split(delimiter).collect(),
            None => vec![raw],
        };
        for piece in pieces {
            check(arg, value, piece)?;
            bound
                .values
                .entry(arg.id)
                .or_default()
                .push(piece.to_owned());
        }
        Ok(())
    }

    /// Bind fragment `F` from `argv` (without a program name).
    pub fn parse<F: CanonicalCliArgs>(argv: &[&str]) -> Result<F, String> {
        let args = F::FRAGMENT.args;
        let named = |token: &str| -> Option<&'static CliArg> {
            if let Some(long) = token.strip_prefix("--") {
                args.iter()
                    .find(|arg| arg.long == Some(long) || arg.visible_aliases.contains(&long))
            } else {
                let mut chars = token.strip_prefix('-')?.chars();
                let short = chars.next()?;
                chars
                    .next()
                    .is_none()
                    .then(|| args.iter().find(|arg| arg.short == Some(short)))
                    .flatten()
            }
        };
        let mut bound = Bound::default();
        let mut positionals = args
            .iter()
            .filter(|arg| arg.long.is_none() && arg.short.is_none())
            .peekable();
        let mut index = 0;
        while index < argv.len() {
            let token = argv[index];
            index += 1;
            let (name, attached) = match token.split_once('=') {
                Some((name, value)) if token.starts_with("--") => (name, Some(value)),
                _ => (token, None),
            };
            let Some(arg) = (token.starts_with('-') && token.len() > 1)
                .then(|| named(name))
                .flatten()
            else {
                if token.starts_with('-') && token.len() > 1 {
                    return Err(format!("unexpected argument '{token}'"));
                }
                // A positional takes values up to its `num_args` maximum
                // (one by default), then the next positional binds.
                let (arg, value) = loop {
                    let arg = *positionals
                        .peek()
                        .ok_or_else(|| format!("unexpected argument '{token}'"))?;
                    let CliValueShape::Value(value) = &arg.shape else {
                        return Err(format!("positional `{}` takes no value", arg.id));
                    };
                    let max = value.num_args.map_or(Some(1), |num_args| num_args.max);
                    let taken = bound.values.get(arg.id).map_or(0, Vec::len);
                    if max.is_none_or(|max| taken < max) {
                        break (arg, value);
                    }
                    positionals.next();
                };
                push(&mut bound, arg, value, token)?;
                continue;
            };
            bound.override_by(args, arg);
            match &arg.shape {
                CliValueShape::Switch | CliValueShape::Count => {
                    if attached.is_some() {
                        return Err(format!("`{}` takes no value", arg.id));
                    }
                    *bound.counts.entry(arg.id).or_default() += 1;
                }
                CliValueShape::Value(value) => {
                    if let Some(raw) = attached {
                        push(&mut bound, arg, value, raw)?;
                        continue;
                    }
                    let (min, max) = value
                        .num_args
                        .map_or((1, Some(1)), |num_args| (num_args.min, num_args.max));
                    let mut taken = 0;
                    while !value.require_equals
                        && max.is_none_or(|max| taken < max)
                        && index < argv.len()
                    {
                        let next = argv[index];
                        if next.starts_with('-') && next.len() > 1 && !value.allow_hyphen_values {
                            break;
                        }
                        push(&mut bound, arg, value, next)?;
                        index += 1;
                        taken += 1;
                    }
                    if taken == 0 {
                        match value.default_missing_value {
                            Some(missing) if min == 0 => push(&mut bound, arg, value, missing)?,
                            _ if min == 0 => {
                                bound.values.entry(arg.id).or_default();
                            }
                            _ => return Err(format!("a value is required for `{}`", arg.id)),
                        }
                    } else if taken < min {
                        return Err(format!("`{}` takes at least {min} values", arg.id));
                    }
                }
            }
        }
        for arg in args.iter().filter(|arg| bound.has(arg.id)) {
            if let Some(other) = arg.conflicts_with.iter().find(|other| bound.has(other)) {
                return Err(format!("`{}` cannot be used with `{other}`", arg.id));
            }
            if let Some(other) = arg.requires.iter().find(|other| !bound.has(other)) {
                return Err(format!("`{}` requires `{other}`", arg.id));
            }
        }
        for arg in args {
            if let CliValueShape::Value(value) = &arg.shape
                && let Some(default) = value.default_value
                && !bound.values.contains_key(arg.id)
            {
                push(&mut bound, arg, value, default)?;
            }
        }
        F::from_args(&bound)
    }
}
