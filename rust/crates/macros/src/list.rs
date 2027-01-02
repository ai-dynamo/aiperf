// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! List-owner expansion of `canonical_options!`.
//!
//! A list owner's options are fields of one list item (a phase, a dataset).
//! Each declaration generates, from one input:
//!
//! - one `AuthoredValue<T>` field on the generated per-field partial item
//!   (`PartialPhase`), so every field of every item is independently
//!   `Absent`, `Auto`, or `Explicit`;
//! - one variant of the generated typed field operation (`PhaseField`) and
//!   its arm in the item's `apply`, which keeps the provenance rule
//!   (`Explicit` replaces, `Auto` replaces only `Absent`);
//! - one closed field of the generated Config v2 item decoder
//!   (`CanonicalPhaseYaml`) whose `apply` validates and writes the item;
//! - zero or more CLI surfaces, each naming the item selector it targets
//!   (`--request-count` → `phases[@profiling]`, `--warmup-request-count` →
//!   `phases[@warmup]`), as fields of the generated clap fragment whose
//!   `overlays` emits one selected field operation per authored surface
//!   (or the surface's named compound constructor);
//! - one descriptor carrying the `OptionPath` pattern and every surface.
//!
//! Defaults, kind assembly, selector resolution, rules, and materialization
//! stay named hand-written functions of the owner module.

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{
    Attribute, ExprPath, Ident, LitBool, LitChar, LitStr, Result, Token, Type,
    parse::{Parse, ParseStream},
    punctuated::Punctuated,
    spanned::Spanned,
};

/// Static facts of one list owner.
struct ListOwnerSpec {
    /// `OptionPath` prefix of an item (`benchmark.phases[]`).
    path_prefix: &'static str,
    /// Generated per-field partial item.
    item: &'static str,
    /// Generated typed field-operation enum.
    field_enum: &'static str,
    /// Generated clap fragment.
    args_struct: &'static str,
    /// Generated Config v2 item decoder.
    yaml_struct: &'static str,
    /// Generated descriptor inventory.
    inventory: &'static str,
    /// `CanonicalOverlay` variant wrapping one selected field operation.
    selected_variant: &'static str,
    /// The `crate::canonical_plan` struct carrying selector + field.
    selected_struct: &'static str,
    /// The `crate::canonical_plan` selector type.
    selector_ty: &'static str,
    /// The owner's surface class: a list owner authors the run; a surface
    /// owner (frontend-only or generator options) contributes only its clap
    /// fragment and descriptors.
    surface: SurfaceClass,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SurfaceClass {
    List,
    FrontendOnly,
    Generator,
}

/// Whether `owner` names one of the list owners `canonical_options!` expands
/// through this module.
pub(crate) fn is_list_owner(owner: &Ident) -> bool {
    list_owner_spec(owner).is_some()
}

fn list_owner_spec(owner: &Ident) -> Option<ListOwnerSpec> {
    match owner.to_string().as_str() {
        "phase" => Some(ListOwnerSpec {
            path_prefix: "benchmark.phases[]",
            item: "PartialPhase",
            field_enum: "PhaseField",
            args_struct: "CanonicalPhaseArgs",
            yaml_struct: "CanonicalPhaseYaml",
            inventory: "PHASE_CANONICAL_OPTIONS",
            selected_variant: "PhaseField",
            selected_struct: "SelectedPhaseField",
            selector_ty: "PhaseSelector",
            surface: SurfaceClass::List,
        }),
        "dataset" => Some(ListOwnerSpec {
            path_prefix: "benchmark.datasets[]",
            item: "PartialDataset",
            field_enum: "DatasetField",
            args_struct: "CanonicalDatasetArgs",
            yaml_struct: "CanonicalDatasetYaml",
            inventory: "DATASET_CANONICAL_OPTIONS",
            selected_variant: "DatasetField",
            selected_struct: "SelectedDatasetField",
            selector_ty: "DatasetSelector",
            surface: SurfaceClass::List,
        }),
        "frontend" => Some(ListOwnerSpec {
            path_prefix: "cli",
            item: "FrontendSurfaceItem",
            field_enum: "FrontendSurfaceField",
            args_struct: "CanonicalFrontendArgs",
            yaml_struct: "FrontendSurfaceYaml",
            inventory: "FRONTEND_CANONICAL_OPTIONS",
            selected_variant: "FrontendSurfaceSelected",
            selected_struct: "FrontendSurfaceSelected",
            selector_ty: "FrontendSurfaceSelector",
            surface: SurfaceClass::FrontendOnly,
        }),
        "generator" => Some(ListOwnerSpec {
            path_prefix: "cli",
            item: "GeneratorSurfaceItem",
            field_enum: "GeneratorSurfaceField",
            args_struct: "CanonicalGeneratorArgs",
            yaml_struct: "GeneratorSurfaceYaml",
            inventory: "GENERATOR_CANONICAL_OPTIONS",
            selected_variant: "GeneratorSurfaceSelected",
            selected_struct: "GeneratorSurfaceSelected",
            selector_ty: "GeneratorSurfaceSelector",
            surface: SurfaceClass::Generator,
        }),
        "kube" => Some(ListOwnerSpec {
            path_prefix: "kube",
            item: "KubeSurfaceItem",
            field_enum: "KubeSurfaceField",
            args_struct: "CanonicalKubeArgs",
            yaml_struct: "KubeSurfaceYaml",
            inventory: "KUBE_CANONICAL_OPTIONS",
            selected_variant: "KubeSurfaceSelected",
            selected_struct: "KubeSurfaceSelected",
            selector_ty: "KubeSurfaceSelector",
            surface: SurfaceClass::FrontendOnly,
        }),
        name => command_surface_owner_spec(name),
    }
}

/// A command-scoped surface owner (`kube_<leaf>`, `config_<leaf>`, or a
/// whole command such as `chat`): one
/// subcommand's flags, whose generated names derive from the owner name
/// (`kube_logs` -> `CanonicalKubeLogsArgs`, `KUBE_LOGS_CANONICAL_OPTIONS`,
/// path prefix `kube.logs`).
fn command_surface_owner_spec(name: &str) -> Option<ListOwnerSpec> {
    // A whole command owns its surface directly; `kube`/`config` own one
    // surface per leaf.
    const WHOLE_COMMANDS: &[&str] = &[
        "chat",
        "synthesize",
        "speed_bench_report",
        "analyze_trace",
        "compare",
        "validate",
        "controller",
    ];
    let (command, leaf) = if WHOLE_COMMANDS.contains(&name) {
        (name, "")
    } else {
        let (command, leaf) = name.split_once('_')?;
        if !matches!(command, "kube" | "config" | "metrics" | "plugins") || leaf.is_empty() {
            return None;
        }
        (command, leaf)
    };
    let camel = crate::snake_to_pascal(name);
    // The proc-macro process is short-lived; leaking the few derived names
    // keeps `ListOwnerSpec` a table of static strings.
    let leak = |text: String| -> &'static str { Box::leak(text.into_boxed_str()) };
    Some(ListOwnerSpec {
        path_prefix: leak(if leaf.is_empty() {
            command.to_owned()
        } else {
            format!("{command}.{leaf}")
        }),
        item: leak(format!("{camel}SurfaceItem")),
        field_enum: leak(format!("{camel}SurfaceField")),
        args_struct: leak(format!("Canonical{camel}Args")),
        yaml_struct: leak(format!("{camel}SurfaceYaml")),
        inventory: leak(format!("{}_CANONICAL_OPTIONS", name.to_ascii_uppercase())),
        selected_variant: leak(format!("{camel}SurfaceSelected")),
        selected_struct: leak(format!("{camel}SurfaceSelected")),
        selector_ty: leak(format!("{camel}SurfaceSelector")),
        surface: SurfaceClass::FrontendOnly,
    })
}

/// One CLI surface's selector: its `OptionPath` spelling and the selector
/// constructor in the declaring crate.
fn selector_tokens(
    model_path: &syn::Path,
    spec: &ListOwnerSpec,
    selector: &Ident,
) -> Result<(String, TokenStream)> {
    let selector_ty = format_ident!("{}", spec.selector_ty);
    match selector.to_string().as_str() {
        "profiling" | "warmup" if spec.selector_ty == "PhaseSelector" => {
            let role = crate::variant_ident(selector);
            Ok((
                format!("@{selector}"),
                quote!(crate::canonical_plan::#selector_ty::Role(
                    #model_path::phase::PhaseRole::#role
                )),
            ))
        }
        "only" if spec.selector_ty == "DatasetSelector" => Ok((
            String::new(),
            quote!(crate::canonical_plan::#selector_ty::Only),
        )),
        _ => Err(syn::Error::new(
            selector.span(),
            "cli `selector` must name an item of this owner: `profiling`/`warmup` for phases, `only` for datasets",
        )),
    }
}

/// How a CLI surface takes its value.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Shape {
    /// `--flag <value>` into `Option<field type>`.
    Value,
    /// `--flag[=<bool>]`: bare authors `true`.
    OptionalValue,
    /// `--flag`: presence authors `true`.
    Switch,
    /// `--flag <value>` repeated into a plain `Vec<field type>`; no
    /// occurrence authors nothing.
    Repeated,
    /// A clap field of exactly the declared type (a defaulted value or a
    /// counted flag); surface owners only.
    Plain,
}

pub(super) struct CliSurface {
    pub(super) validate: Option<ExprPath>,
    pub(super) label: Option<LitBool>,
    pub(super) variant: Option<Ident>,
    pub(super) authored: Option<LitBool>,
    pub(super) long: LitStr,
    pub(super) help: LitStr,
    /// Clap help heading; absent leaves the flag under clap's `Options`.
    pub(super) heading: Option<LitStr>,
    /// Item selector (`profiling` / `warmup` for phases, `only` for
    /// datasets), resolved per owner by `selector_tokens`.
    pub(super) selector: Ident,
    pub(super) shape: Shape,
    pub(super) visible_aliases: Vec<LitStr>,
    pub(super) allow_hyphen_values: Option<LitBool>,
    pub(super) value_delimiter: Option<LitChar>,
    /// Clap field type when it differs from the option type
    /// (`Vec<u64>` for a sweepable list flag).
    pub(super) field: Option<Type>,
    /// `fn(<field type>) -> <option type>` applied before packing.
    pub(super) pack: Option<ExprPath>,
    /// `fn(&<args struct>) -> Vec<CanonicalOverlay>`: the surface's compound
    /// operation, replacing the single field operation.
    pub(super) construct: Option<ExprPath>,
    /// Clap `conflicts_with` target (another surface's field ident).
    pub(super) conflicts_with: Option<LitStr>,
    /// `negation = "no-<flag>"` on a `switch`/`optional_value` shape: a
    /// second valueless `bool` field in mutual conflict with the affirm
    /// field, authoring `false` when set.
    pub(super) negation: Option<LitStr>,
    /// Help for the negation flag; defaults to ``Disable `--<flag>` ``.
    pub(super) negation_help: Option<LitStr>,
    /// The negation pair overrides instead of conflicting: the last flag
    /// given wins (the cyclopts `--x`/`--no-x` grammar).
    pub(super) negation_overrides: bool,
    /// Clap `overrides_with` target (another surface's field ident): the
    /// last of the two flags given wins.
    pub(super) overrides_with: Option<LitStr>,
    pub(super) hidden: bool,
    /// Generated clap field name, when it differs from the long spelling
    /// (`hf_dataset_subset` for `--hf-subset`).
    pub(super) ident: Option<Ident>,
    /// Clap `short` spelling.
    pub(super) short: Option<LitChar>,
    /// Clap `num_args` range expression.
    pub(super) num_args: Option<syn::Expr>,
    /// Clap `value_parser` expression.
    pub(super) value_parser: Option<syn::Expr>,
    /// `range = 1..`: the integer field type's own parser restricted to a
    /// range.
    pub(super) range: Option<syn::Expr>,
    /// Clap `default_value`.
    pub(super) default_value: Option<LitStr>,
    /// Clap `value_name`.
    pub(super) value_name: Option<LitStr>,
    /// Clap `requires` target (another surface's field ident).
    pub(super) requires: Option<LitStr>,
    /// Clap `require_equals`: the value must be attached with `=`.
    pub(super) require_equals: bool,
    /// A positional argument: no `--long` spelling; `long` names it in the
    /// descriptor (kebab-case of the clap id).
    pub(super) positional: bool,
    /// Clap `action` (`ArgAction::<ident>`).
    pub(super) action: Option<Ident>,
    /// Clap `value_enum` with `ignore_case`.
    pub(super) value_enum: bool,
    /// Position of the generated clap field among every surface of the
    /// block (`--help` and CLI reference order); declaration order breaks
    /// ties.
    pub(super) order: u32,
    /// Clap `display_order`: the flag's position within its help heading
    /// across every fragment a command flattens (clap otherwise orders by
    /// insertion, so a fragment flattened late lists its flags last).
    pub(super) display_order: Option<syn::LitInt>,
    /// `cli_implied = ["options.block_size", ...]`: item-relative wire paths
    /// the CLI lowering authors alongside this surface's own option when the
    /// surface authored a value (the constructor's companion authorship).
    /// List owners only.
    pub(super) cli_implied: Vec<LitStr>,
}

struct YamlSurface {
    canonical: LitStr,
    aliases: Vec<LitStr>,
    deserialize_with: Option<ExprPath>,
}

struct ListOption {
    docs: Vec<Attribute>,
    field: Ident,
    ty: Type,
    cli: Vec<CliSurface>,
    yaml: Option<YamlSurface>,
    /// The YAML value validator; a surface owner's CLI-only option has none
    /// (its value is validated where the command consumes it).
    validate: Option<ExprPath>,
    /// Descriptor tokens of the absence policy (a surface owner defaults to
    /// the clap default).
    absence: Option<TokenStream>,
    /// Descriptor tokens of the `Auto` policy (a surface owner defaults to
    /// `forbidden`).
    auto: Option<TokenStream>,
    /// Generator expansion targets (`OptionPath` patterns or prefixes).
    expands_to: Vec<LitStr>,
    /// Owner-relative `OptionPath` leaf a CLI-only option authors
    /// (`prompts.isl.mean`), when it has no Config v2 key of its own.
    path: Option<LitStr>,
    /// `wire = ["prompts.isl.mean", ...]`: the item-relative wire paths the
    /// option's explicitly authored value carries for run provenance
    /// (the declaration carries the wire path, replacing the
    /// hand-maintained provenance capture maps).
    wire: Vec<LitStr>,
    /// `env(var = "...", type_hint = "...", apply = fn, host_local)`.
    env: Option<crate::EnvSurface>,
}

/// Owner-wide defaults, overridden by explicit option policies.
#[derive(Default)]
struct ListDefaults {
    validate: Option<ExprPath>,
    absence: Option<TokenStream>,
    auto: Option<TokenStream>,
}

impl Parse for ListDefaults {
    fn parse(input: ParseStream) -> Result<Self> {
        let mut defaults = Self::default();
        let mut seen = ::std::collections::BTreeSet::new();
        while !input.is_empty() {
            let key: Ident = input.parse()?;
            if !seen.insert(key.to_string()) {
                return Err(syn::Error::new(
                    key.span(),
                    format!("duplicate owner default `{key}`"),
                ));
            }
            input.parse::<Token![=]>()?;
            match key.to_string().as_str() {
                "validate" => defaults.validate = Some(input.parse()?),
                "absence" => defaults.absence = Some(parse_list_absence(input)?),
                "auto" => defaults.auto = Some(parse_list_auto(input)?),
                _ => {
                    return Err(syn::Error::new(
                        key.span(),
                        "owner defaults support validate, absence, and auto",
                    ));
                }
            }
            if !input.is_empty() {
                input.parse::<Token![,]>()?;
            }
        }
        Ok(defaults)
    }
}

fn parse_list_absence(value: ParseStream) -> Result<TokenStream> {
    let kind: Ident = value.parse()?;
    Ok(match kind.to_string().as_str() {
        "required" => quote!(Required),
        "default" | "derived" | "grouped" => {
            let content;
            syn::parenthesized!(content in value);
            let function: ExprPath = content.parse()?;
            let name = crate::path_literal(&function);
            match kind.to_string().as_str() {
                "default" => quote!(Default(#name)),
                // Derived policies may name generic collectors. Only
                // grouped section-default helpers require a value
                // reference; derived records are descriptive.
                "derived" => quote!(Derived(#name)),
                _ => quote!(Grouped({ let _ = #function; #name })),
            }
        }
        _ => {
            return Err(syn::Error::new(
                kind.span(),
                "absence must be required, default(fn), derived(fn), or grouped(fn)",
            ));
        }
    })
}

fn parse_list_auto(value: ParseStream) -> Result<TokenStream> {
    let kind: Ident = value.parse()?;
    Ok(match kind.to_string().as_str() {
        "forbidden" => quote!(Forbidden),
        "literal" => quote!(Literal),
        "detect" => {
            let content;
            syn::parenthesized!(content in value);
            let id: LitStr = content.parse()?;
            // Fail closed like the scalar grammar: an unknown detect target
            // would emit a detector the owner never generates.
            if !crate::DETECTION_TARGET_IDENTITIES.contains(&id.value().as_str()) {
                return Err(syn::Error::new(
                    id.span(),
                    format!(
                        "unknown `detect` target `{}` (expected one of: {})",
                        id.value(),
                        crate::DETECTION_TARGET_IDENTITIES.join(", ")
                    ),
                ));
            }
            quote!(Detect(#id))
        }
        _ => {
            return Err(syn::Error::new(
                kind.span(),
                "auto must be forbidden, literal, or detect(\"id\")",
            ));
        }
    })
}

pub(crate) struct ListBlock {
    owner: Ident,
    generated_tests: crate::GeneratedTestExclusions,
    /// `decode_surface;` / `decode_surface = <path>;`: the Config-v2 decode
    /// registry the item decoder joins.
    decode_surface: Option<syn::Path>,
    /// `options_root = <path>;`: the module that owns `canonical_plan`,
    /// `config_env` and `config_shapes` when the declaring crate mounts them
    /// below its root.
    pub(crate) options_root: Option<syn::Path>,
    /// `about = "...";` / `after_help = "...";`: a command surface's
    /// description and help footer.
    about: Option<LitStr>,
    after_help: Option<LitStr>,
    options: Vec<ListOption>,
}

impl Parse for ListBlock {
    fn parse(input: ParseStream) -> Result<Self> {
        let key: Ident = input.parse()?;
        if key != "owner" {
            return Err(syn::Error::new(key.span(), "expected `owner = <ident>;`"));
        }
        input.parse::<Token![=]>()?;
        let owner: Ident = input.parse()?;
        input.parse::<Token![;]>()?;
        let mut decode_surface = None;
        let mut options_root = None;
        let mut generated_tests = None;
        let mut defaults = None;
        let mut about = None;
        let mut after_help = None;
        while input.peek(Ident) && !input.peek2(Token![:]) && !input.peek2(syn::token::Bracket) {
            let keyword: Ident = input.parse()?;
            match keyword.to_string().as_str() {
                "decode_surface" => {
                    if decode_surface.is_some() {
                        return Err(syn::Error::new(
                            keyword.span(),
                            "duplicate `decode_surface`",
                        ));
                    }
                    decode_surface = Some(crate::parse_decode_surface(input)?);
                }
                "options_root" => {
                    if options_root.is_some() {
                        return Err(syn::Error::new(keyword.span(), "duplicate `options_root`"));
                    }
                    input.parse::<Token![=]>()?;
                    options_root = Some(input.parse::<syn::Path>()?);
                }
                "generated_tests" => {
                    if generated_tests.is_some() {
                        return Err(syn::Error::new(
                            keyword.span(),
                            "duplicate generated test exclusions",
                        ));
                    }
                    let content;
                    syn::parenthesized!(content in input);
                    generated_tests = Some(content.parse::<crate::GeneratedTestExclusions>()?);
                }
                "defaults" => {
                    if defaults.is_some() {
                        return Err(syn::Error::new(keyword.span(), "duplicate owner defaults"));
                    }
                    let content;
                    syn::parenthesized!(content in input);
                    defaults = Some(content.parse::<ListDefaults>()?);
                }
                "about" | "after_help" => {
                    input.parse::<Token![=]>()?;
                    let text = input.parse::<LitStr>()?;
                    if text.value().trim().is_empty() {
                        return Err(syn::Error::new(
                            text.span(),
                            format!("`{keyword}` must not be empty; omit the key instead"),
                        ));
                    }
                    let slot = if keyword == "about" {
                        &mut about
                    } else {
                        &mut after_help
                    };
                    if slot.is_some() {
                        return Err(syn::Error::new(
                            text.span(),
                            format!("duplicate `{keyword}` on one command surface"),
                        ));
                    }
                    *slot = Some(text);
                }
                other => {
                    return Err(syn::Error::new(
                        keyword.span(),
                        format!("unknown list block header `{other}`"),
                    ));
                }
            }
            input.parse::<Token![;]>()?;
        }
        let defaults = defaults.unwrap_or_default();
        let mut options = Vec::new();
        while !input.is_empty() {
            let mut option = input.parse::<ListOption>()?;
            option.validate = option.validate.or_else(|| defaults.validate.clone());
            option.absence = option.absence.or_else(|| defaults.absence.clone());
            option.auto = option.auto.or_else(|| defaults.auto.clone());
            options.push(option);
        }
        if options.is_empty() {
            return Err(syn::Error::new(
                owner.span(),
                "a list owner declares at least one option",
            ));
        }
        Ok(Self {
            owner,
            generated_tests: generated_tests.unwrap_or_default(),
            decode_surface,
            options_root,
            about,
            after_help,
            options,
        })
    }
}

impl Parse for ListOption {
    fn parse(input: ParseStream) -> Result<Self> {
        let attrs = input.call(Attribute::parse_outer)?;
        let field: Ident = input.parse()?;
        input.parse::<Token![:]>()?;
        let ty: Type = input.parse()?;
        input.parse::<Token![;]>()?;
        let mut docs = Vec::new();
        let mut declaration = None;
        for attr in attrs {
            if attr.path().is_ident("option") {
                if declaration.is_some() {
                    return Err(syn::Error::new(attr.span(), "duplicate `#[option(...)]`"));
                }
                declaration = Some(attr);
            } else {
                docs.push(attr);
            }
        }
        let declaration = declaration.ok_or_else(|| {
            syn::Error::new(
                field.span(),
                format!("option `{field}` is missing `#[option(...)]`"),
            )
        })?;
        let mut cli = Vec::new();
        let mut yaml = None;
        let mut validate = None;
        let mut absence = None;
        let mut auto = None;
        let mut path = None;
        let mut env = None;
        let mut expands_to = Vec::new();
        let mut wire = Vec::new();
        let mut seen = ::std::collections::BTreeSet::new();
        declaration.parse_nested_meta(|meta| {
            let key = meta
                .path
                .get_ident()
                .map(ToString::to_string)
                .unwrap_or_default();
            if key != "cli" && !seen.insert(key.clone()) {
                return Err(meta.error(format!("duplicate list option key `{key}`")));
            }
            match key.as_str() {
                "cli" => {
                    let content;
                    syn::parenthesized!(content in meta.input);
                    cli.push(parse_cli(&content, meta.path.span(), false)?);
                }
                "yaml" => {
                    let content;
                    syn::parenthesized!(content in meta.input);
                    yaml = Some(parse_yaml(&content, meta.path.span())?);
                }
                "expands_to" => {
                    let content;
                    let value = meta.value()?;
                    syn::bracketed!(content in value);
                    expands_to = Punctuated::<LitStr, Token![,]>::parse_terminated(&content)?
                        .into_iter()
                        .collect();
                }
                "path" => {
                    path = Some(meta.value()?.parse::<LitStr>()?);
                }
                "wire" => {
                    wire = parse_lit_str_list(&meta)?;
                }
                "env" => {
                    let content;
                    syn::parenthesized!(content in meta.input);
                    let surface = crate::parse_env_stream(&content, meta.path.span())?;
                    // `fallback` only selects the flat dialect's generated
                    // precedence tests; the list dialect generates none, so
                    // the flag would be silently meaningless here.
                    if surface.fallback {
                        return Err(meta.error(
                            "`fallback` is not supported by list options: they generate no environment precedence tests",
                        ));
                    }
                    env = Some(surface);
                }
                "validate" => {
                    validate = Some(meta.value()?.parse::<ExprPath>()?);
                }
                "absence" => absence = Some(parse_list_absence(meta.value()?)?),
                "auto" => auto = Some(parse_list_auto(meta.value()?)?),
                other => {
                    return Err(meta.error(format!(
                        "unknown list option key `{other}` (expected cli, yaml, validate, absence, auto, expands_to, path, wire, env)"
                    )));
                }
            }
            Ok(())
        })?;
        if cli.is_empty() && yaml.is_none() {
            return Err(syn::Error::new(
                field.span(),
                format!("option `{field}` declares no surface"),
            ));
        }
        if let (Some(path), Some(_)) = (&path, &yaml) {
            return Err(syn::Error::new(
                path.span(),
                "`path` is only valid without a YAML surface",
            ));
        }
        Ok(Self {
            docs,
            validate,
            absence,
            auto,
            field,
            ty,
            cli,
            yaml,
            path,
            wire,
            env,
            expands_to,
        })
    }
}

/// Parse a `key = "lit"` or `key = ["a", "b"]` value into a list of string
/// literals (one `#[option(...)]` nested meta).
fn parse_lit_str_list(meta: &syn::meta::ParseNestedMeta<'_>) -> Result<Vec<LitStr>> {
    let value = meta.value()?;
    if value.peek(syn::token::Bracket) {
        let content;
        syn::bracketed!(content in value);
        Ok(Punctuated::<LitStr, Token![,]>::parse_terminated(&content)?
            .into_iter()
            .collect())
    } else {
        Ok(vec![value.parse::<LitStr>()?])
    }
}

pub(super) fn parse_cli(
    input: ParseStream,
    span: proc_macro2::Span,
    scalar: bool,
) -> Result<CliSurface> {
    let mut long = None;
    let mut help = None;
    let mut heading = None;
    let mut selector = None;
    let mut shape = Shape::Value;
    let mut visible_aliases = Vec::new();
    let mut allow_hyphen_values = None;
    let mut validate = None;
    let mut label = None;
    let mut variant = None;
    let mut authored = None;
    let mut value_delimiter = None;
    let mut field = None;
    let mut pack = None;
    let mut construct = None;
    let mut conflicts_with = None;
    let mut negation = None;
    let mut negation_help = None;
    let mut negation_overrides = false;
    let mut overrides_with = None;
    let mut hidden = false;
    let mut order = u32::MAX;
    let mut ident = None;
    let mut short = None;
    let mut num_args = None;
    let mut value_parser = None;
    let mut range = None;
    let mut default_value = None;
    let mut value_name = None;
    let mut requires = None;
    let mut require_equals = false;
    let mut positional = false;
    let mut action = None;
    let mut value_enum = false;
    let mut display_order = None;
    let mut cli_implied = Vec::new();
    let mut seen = ::std::collections::BTreeSet::new();
    while !input.is_empty() {
        let key: Ident = input.parse()?;
        let name = key.to_string();
        if !seen.insert(name.clone()) {
            return Err(syn::Error::new(
                key.span(),
                format!("duplicate cli surface key `{name}`"),
            ));
        }
        let scalar_key = matches!(name.as_str(), "validate" | "label" | "variant" | "authored");
        let common_key = matches!(
            name.as_str(),
            "long"
                | "help"
                | "heading"
                | "shape"
                | "visible_aliases"
                | "allow_hyphen_values"
                | "num_args"
                | "value_parser"
                | "value_delimiter"
                | "negation"
                | "negation_help"
                | "short"
                | "pack"
                | "field"
                | "construct"
        );
        if (scalar && !scalar_key && !common_key) || (!scalar && scalar_key) {
            return Err(syn::Error::new(
                key.span(),
                format!("unsupported cli surface key `{name}` for this owner"),
            ));
        }
        input.parse::<Token![=]>()?;
        match key.to_string().as_str() {
            "long" => long = Some(input.parse::<LitStr>()?),
            "help" => help = Some(input.parse::<LitStr>()?),
            "heading" => heading = Some(input.parse::<LitStr>()?),
            "selector" => selector = Some(input.parse::<Ident>()?),
            "shape" => {
                let value = if scalar {
                    input.parse::<LitStr>()?.value()
                } else {
                    input.parse::<Ident>()?.to_string()
                };
                shape = match value.as_str() {
                    "value" => Shape::Value,
                    "optional_value" => Shape::OptionalValue,
                    "switch" => Shape::Switch,
                    "repeated" if !scalar => Shape::Repeated,
                    "plain" if !scalar => Shape::Plain,
                    _ => {
                        return Err(syn::Error::new(
                            key.span(),
                            if scalar {
                                "cli `shape` must be value, optional_value, or switch"
                            } else {
                                "cli `shape` must be value, optional_value, switch, repeated, or plain"
                            },
                        ));
                    }
                };
            }
            "visible_aliases" => {
                let content;
                syn::bracketed!(content in input);
                visible_aliases = Punctuated::<LitStr, Token![,]>::parse_terminated(&content)?
                    .into_iter()
                    .collect();
            }
            "allow_hyphen_values" => {
                let value = input.parse::<LitBool>()?;
                if !value.value {
                    return Err(syn::Error::new(
                        value.span(),
                        "`allow_hyphen_values` accepts only `true`; omit the key to keep the default",
                    ));
                }
                allow_hyphen_values = Some(value);
            }
            "validate" => validate = Some(input.parse::<ExprPath>()?),
            "variant" => variant = Some(input.parse::<Ident>()?),
            "label" | "authored" => {
                let value = input.parse::<LitBool>()?;
                let expected = key == "label";
                if value.value != expected {
                    return Err(syn::Error::new(
                        value.span(),
                        if expected {
                            "`label` accepts only `true`; omit the key to keep the default"
                        } else {
                            "`authored` accepts only `false`; omit the key to keep the owner's authored-overlay wrap"
                        },
                    ));
                }
                if expected {
                    label = Some(value);
                } else {
                    authored = Some(value);
                }
            }
            "hidden" => hidden = input.parse::<LitBool>()?.value,
            "value_delimiter" => value_delimiter = Some(input.parse::<LitChar>()?),
            "field" => field = Some(input.parse::<Type>()?),
            "pack" => pack = Some(input.parse::<ExprPath>()?),
            "construct" => construct = Some(input.parse::<ExprPath>()?),
            "conflicts_with" => conflicts_with = Some(input.parse::<LitStr>()?),
            "negation" => negation = Some(input.parse::<LitStr>()?),
            "negation_help" => negation_help = Some(input.parse::<LitStr>()?),
            "negation_overrides" => negation_overrides = input.parse::<LitBool>()?.value,
            "overrides_with" => overrides_with = Some(input.parse::<LitStr>()?),
            "order" => order = input.parse::<syn::LitInt>()?.base10_parse()?,
            "ident" => ident = Some(input.parse::<Ident>()?),
            "short" => short = Some(input.parse::<LitChar>()?),
            "num_args" => num_args = Some(input.parse::<syn::Expr>()?),
            "value_parser" => value_parser = Some(input.parse::<syn::Expr>()?),
            "range" => range = Some(input.parse::<syn::Expr>()?),
            "default_value" => default_value = Some(input.parse::<LitStr>()?),
            "value_name" => value_name = Some(input.parse::<LitStr>()?),
            "requires" => requires = Some(input.parse::<LitStr>()?),
            "require_equals" => require_equals = input.parse::<LitBool>()?.value,
            "positional" => positional = input.parse::<LitBool>()?.value,
            "action" => action = Some(input.parse::<Ident>()?),
            "value_enum" => value_enum = input.parse::<LitBool>()?.value,
            "display_order" => display_order = Some(input.parse::<syn::LitInt>()?),
            "cli_implied" => {
                cli_implied = if input.peek(syn::token::Bracket) {
                    let content;
                    syn::bracketed!(content in input);
                    Punctuated::<LitStr, Token![,]>::parse_terminated(&content)?
                        .into_iter()
                        .collect()
                } else {
                    vec![input.parse::<LitStr>()?]
                };
            }
            other => {
                return Err(syn::Error::new(
                    key.span(),
                    format!("unknown list cli key `{other}`"),
                ));
            }
        }
        if !input.is_empty() {
            input.parse::<Token![,]>()?;
        }
    }
    let long = long.ok_or_else(|| syn::Error::new(span, "cli surface is missing `long`"))?;
    if long.value().starts_with('-') {
        return Err(syn::Error::new(
            long.span(),
            "cli `long` omits the leading `--`",
        ));
    }
    crate::cli_field_ident_for_long(&long)?;
    for alias in &visible_aliases {
        crate::cli_field_ident_for_long(alias)?;
    }
    let help = help.ok_or_else(|| syn::Error::new(span, "cli surface is missing `help`"))?;
    if help.value().trim().is_empty() {
        return Err(syn::Error::new(
            help.span(),
            "cli `help` must not be empty; every visible flag needs user-facing help text",
        ));
    }
    if let Some(heading) = &heading
        && heading.value().trim().is_empty()
    {
        return Err(syn::Error::new(
            heading.span(),
            "cli `heading` must not be empty; every visible flag needs a help group",
        ));
    }
    if construct.is_some() && pack.is_some() {
        return Err(syn::Error::new(
            long.span(),
            "cli `construct` replaces value construction; drop `pack`",
        ));
    }
    if positional && short.is_some() {
        return Err(syn::Error::new(
            long.span(),
            "a `positional` surface has no `short` spelling",
        ));
    }
    if !scalar && shape == Shape::OptionalValue && num_args.is_some() {
        return Err(syn::Error::new(
            long.span(),
            "an `optional_value` surface fixes `num_args = 0..=1`",
        ));
    }
    if let Some(negation) = &negation {
        crate::cli_field_ident_for_long(negation)?;
        if !matches!(shape, Shape::Switch | Shape::OptionalValue) {
            return Err(syn::Error::new(
                negation.span(),
                "cli `negation` belongs to a `switch` or `optional_value` shape",
            ));
        }
        if conflicts_with.is_some() || construct.is_some() {
            return Err(syn::Error::new(
                negation.span(),
                "cli `negation` generates the mutual conflict and authors `false` itself; drop `conflicts_with`/`construct`",
            ));
        }
    } else if let Some(help) = &negation_help {
        return Err(syn::Error::new(
            help.span(),
            "cli `negation_help` requires a `negation`",
        ));
    }
    if negation_overrides && negation.is_none() {
        return Err(syn::Error::new(
            span,
            "cli `negation_overrides` requires a `negation`",
        ));
    }
    Ok(CliSurface {
        help,
        validate,
        label,
        variant,
        authored,
        heading,
        selector: selector.unwrap_or_else(|| Ident::new("none", span)),
        long,
        shape,
        visible_aliases,
        allow_hyphen_values,
        value_delimiter,
        field,
        pack,
        construct,
        conflicts_with,
        negation,
        negation_help,
        negation_overrides,
        overrides_with,
        hidden,
        order,
        ident,
        short,
        num_args,
        value_parser,
        range,
        default_value,
        value_name,
        requires,
        require_equals,
        positional,
        action,
        value_enum,
        display_order,
        cli_implied,
    })
}

fn parse_yaml(input: ParseStream, span: proc_macro2::Span) -> Result<YamlSurface> {
    let mut canonical = None;
    let mut aliases = Vec::new();
    let mut deserialize_with = None;
    let mut seen = ::std::collections::BTreeSet::new();
    while !input.is_empty() {
        let key: Ident = input.parse()?;
        if !seen.insert(key.to_string()) {
            return Err(syn::Error::new(
                key.span(),
                format!("duplicate yaml surface key `{key}`"),
            ));
        }
        input.parse::<Token![=]>()?;
        match key.to_string().as_str() {
            "canonical" => canonical = Some(input.parse::<LitStr>()?),
            "aliases" => {
                let content;
                syn::bracketed!(content in input);
                aliases = Punctuated::<LitStr, Token![,]>::parse_terminated(&content)?
                    .into_iter()
                    .collect();
            }
            "deserialize_with" => deserialize_with = Some(input.parse::<ExprPath>()?),
            other => {
                return Err(syn::Error::new(
                    key.span(),
                    format!("unknown list yaml key `{other}`"),
                ));
            }
        }
        if !input.is_empty() {
            input.parse::<Token![,]>()?;
        }
    }
    let canonical =
        canonical.ok_or_else(|| syn::Error::new(span, "yaml surface is missing `canonical`"))?;
    for key in std::iter::once(&canonical).chain(&aliases) {
        crate::validate_yaml_spelling(key)?;
    }
    if std::iter::once(&canonical)
        .chain(&aliases)
        .any(|key| key.value().contains('.'))
    {
        return Err(syn::Error::new(
            canonical.span(),
            "a list item's yaml key is flat; declare nested values as typed fields",
        ));
    }
    let aliases = crate::with_case_counterpart(&canonical, aliases);
    Ok(YamlSurface {
        canonical,
        aliases,
        deserialize_with,
    })
}

pub(crate) fn expand(
    block: ListBlock,
    owner_path: &syn::Path,
    model_path: &syn::Path,
    env_error_path: &syn::Path,
) -> Result<TokenStream> {
    let spec = list_owner_spec(&block.owner)
        .ok_or_else(|| syn::Error::new(block.owner.span(), "not a list owner"))?;
    let owner_name = LitStr::new(&block.owner.to_string(), block.owner.span());
    let item = format_ident!("{}", spec.item);
    let field_enum = format_ident!("{}", spec.field_enum);
    let args_struct = format_ident!("{}", spec.args_struct);
    let yaml_struct = format_ident!("{}", spec.yaml_struct);
    let inventory = format_ident!("{}", spec.inventory);
    let env_bindings_ident = format_ident!(
        "{}",
        spec.inventory.replace("CANONICAL_OPTIONS", "ENV_BINDINGS")
    );
    let mut env_bindings = Vec::new();
    let selected_variant = format_ident!("{}", spec.selected_variant);
    let selected_struct = format_ident!("{}", spec.selected_struct);
    let descriptor = quote!(#owner_path::descriptor);
    let authored = quote!(#owner_path::value::AuthoredValue);

    let mut seen_longs = std::collections::BTreeSet::new();
    let mut seen_keys = std::collections::BTreeSet::new();
    let mut item_fields = Vec::new();
    let mut enum_variants = Vec::new();
    let mut apply_arms = Vec::new();
    let mut yaml_fields = Vec::new();
    let mut yaml_applies = Vec::new();
    let mut cli_fields = Vec::new();
    let mut cli_overlays = Vec::new();
    let mut descriptors = Vec::new();
    let mut invertible = true;
    let mut cli_inverse = Vec::new();
    // Provenance generation: each option's declared `wire`
    // leaves, and each CLI surface's declared `cli_implied` leaves keyed by
    // the surface's selector.
    let mut wire_arms = Vec::new();
    let mut implied_arms = Vec::new();

    for option in &block.options {
        if spec.surface != SurfaceClass::List && (option.yaml.is_some() || option.env.is_some()) {
            return Err(syn::Error::new(
                option.field.span(),
                "non-list surface owners (frontend, generator, kube, and the command owners) accept CLI surfaces only; YAML/environment bindings require a list owner",
            ));
        }
        // Declarations that parse but do nothing on this owner class are
        // refused rather than silently ignored.
        if spec.surface != SurfaceClass::Generator && !option.expands_to.is_empty() {
            return Err(syn::Error::new(
                option.field.span(),
                "`expands_to` belongs to a generator owner; on a non-generator owner it is silently ignored",
            ));
        }
        if spec.surface != SurfaceClass::List && !option.wire.is_empty() {
            return Err(syn::Error::new(
                option.field.span(),
                "`wire` provenance belongs to a list owner's item leaves; on a non-list owner it is silently ignored",
            ));
        }
        if spec.surface != SurfaceClass::List {
            for cli in &option.cli {
                if !cli.cli_implied.is_empty() {
                    return Err(syn::Error::new(
                        cli.long.span(),
                        "`cli_implied` belongs to a list owner's selector surface; on a non-list owner it is silently ignored",
                    ));
                }
            }
        }
        let docs = &option.docs;
        let help_doc = docs
            .is_empty()
            .then(|| option.cli.first())
            .flatten()
            .map(|cli| {
                let help = &cli.help;
                quote!(#[doc = #help])
            });
        let field = &option.field;
        let ty = &option.ty;
        let variant = crate::variant_ident(field);
        // A list item or a YAML surface validates its authored value and
        // states its absence and `Auto` policies; a surface owner's CLI-only
        // option defaults them (the clap default, `Auto` forbidden).
        let needs_policies = spec.surface == SurfaceClass::List || option.yaml.is_some();
        for (missing, key) in [
            (option.validate.is_none(), "validate = fn"),
            (option.absence.is_none(), "absence"),
            (option.auto.is_none(), "auto"),
        ] {
            if needs_policies && missing {
                return Err(syn::Error::new(
                    field.span(),
                    format!("option `{field}` is missing `{key}`"),
                ));
            }
        }
        let validate = option.validate.as_ref();
        item_fields.push(quote! {
            #help_doc
            #(#docs)*
            pub #field: #authored<#ty>,
        });
        enum_variants.push(quote! {
            #variant(#authored<#ty>),
        });
        apply_arms.push(quote! {
            #field_enum::#variant(value) => {
                let current = ::std::mem::replace(&mut self.#field, #authored::Absent);
                self.#field = current.overlay(value);
            }
        });

        let yaml_desc = match &option.yaml {
            Some(yaml) => {
                let canonical = &yaml.canonical;
                let aliases = &yaml.aliases;
                for key in std::iter::once(canonical).chain(aliases) {
                    if !seen_keys.insert(key.value()) {
                        return Err(syn::Error::new(
                            key.span(),
                            format!("duplicate yaml key `{}`", key.value()),
                        ));
                    }
                }
                let with = yaml.deserialize_with.as_ref().map(|path| {
                    let text = crate::path_literal(path);
                    quote!(, deserialize_with = #text)
                });
                yaml_fields.push(quote! {
                    #[serde(default, rename = #canonical #(, alias = #aliases)* #with)]
                    pub #field: ::std::option::Option<#ty>,
                });
                let Some(validate) = validate else {
                    return Err(syn::Error::new(
                        field.span(),
                        "a YAML surface requires `validate = fn`",
                    ));
                };
                yaml_applies.push(quote! {
                    if let ::std::option::Option::Some(value) = &self.#field {
                        #validate(value)?;
                        item.#field = #authored::Explicit(value.clone());
                    }
                });
                quote!(::std::option::Option::Some(#descriptor::CanonicalYamlSurface {
                    canonical: #canonical,
                    aliases: &[#(#aliases),*],
                }))
            }
            None => quote!(::std::option::Option::None),
        };

        let mut cli_descs = Vec::new();
        for cli in &option.cli {
            let long = &cli.long;
            for spelling in std::iter::once(long).chain(&cli.visible_aliases) {
                if !seen_longs.insert(spelling.value()) {
                    return Err(syn::Error::new(
                        spelling.span(),
                        format!("duplicate cli long `{}`", spelling.value()),
                    ));
                }
            }
            // The validated helper turns a non-identifier spelling into a
            // spanned error instead of a `format_ident!` panic.
            let ident = match &cli.ident {
                Some(ident) => ident.clone(),
                None => crate::cli_field_ident_for_long(long)?,
            };
            if let Some(negation) = &cli.negation
                && !seen_longs.insert(negation.value())
            {
                return Err(syn::Error::new(
                    negation.span(),
                    format!("duplicate cli long `{}`", negation.value()),
                ));
            }
            let neg_ident = cli
                .negation
                .as_ref()
                .map(crate::cli_field_ident_for_long)
                .transpose()?;
            let short_attr = cli.short.as_ref().map(|short| quote!(, short = #short));
            let num_args_attr = cli
                .num_args
                .as_ref()
                .map(|range| quote!(, num_args = #range));
            let value_parser_attr = cli
                .value_parser
                .as_ref()
                .map(|parser| quote!(, value_parser = #parser));
            let range_attr = cli.range.as_ref().map(|range| quote!(, range = #range));
            let default_attr = cli
                .default_value
                .as_ref()
                .map(|value| quote!(, default_value = #value));
            let value_name_attr = cli
                .value_name
                .as_ref()
                .map(|name| quote!(, value_name = #name));
            let action_attr = cli.action.as_ref().map(|action| quote!(, action = #action));
            let value_enum_attr = cli
                .value_enum
                .then(|| quote!(, value_enum, ignore_case = true));
            let requires_attr = cli
                .requires
                .as_ref()
                .map(|other| quote!(, requires = #other));
            let require_equals_attr = cli.require_equals.then(|| quote!(, require_equals = true));
            let overrides_attr = cli
                .overrides_with
                .as_ref()
                .map(|other| quote!(, overrides_with = #other));
            let display_order_attr = cli
                .display_order
                .as_ref()
                .map(|position| quote!(, display_order = #position));
            let extra_attrs = quote!(#short_attr #num_args_attr #value_parser_attr #range_attr #default_attr #value_name_attr #action_attr #value_enum_attr #requires_attr #require_equals_attr #overrides_attr #display_order_attr);
            let help = &cli.help;
            let heading_attr = cli
                .heading
                .as_ref()
                .map(|heading| quote!(, help_heading = #heading));
            let aliases = &cli.visible_aliases;
            let aliases_attr =
                (!aliases.is_empty()).then(|| quote!(, visible_aliases = [#(#aliases),*]));
            let hyphen_attr = cli
                .allow_hyphen_values
                .as_ref()
                .map(|_| quote!(, allow_hyphen_values = true));
            let delimiter_attr = cli
                .value_delimiter
                .as_ref()
                .map(|delimiter| quote!(, value_delimiter = #delimiter));
            // A negation pair conflicts mutually by field name, or overrides
            // (last flag wins) under `negation_overrides`.
            let pair_key = if cli.negation_overrides {
                quote!(overrides_with)
            } else {
                quote!(conflicts_with)
            };
            let conflicts_attr = match (&cli.conflicts_with, &neg_ident) {
                (Some(other), _) => Some(quote!(, conflicts_with = #other)),
                (None, Some(neg)) => {
                    let neg = LitStr::new(&neg.to_string(), neg.span());
                    Some(quote!(, #pair_key = #neg))
                }
                (None, None) => None,
            };
            let hidden_attr = cli.hidden.then(|| quote!(, hide = true));
            let (selector_text, selector_tokens) = if spec.surface == SurfaceClass::List {
                selector_tokens(model_path, &spec, &cli.selector)?
            } else {
                if cli.selector != "none" {
                    return Err(syn::Error::new(
                        cli.selector.span(),
                        "a non-list (frontend, generator, kube, or command) surface selects no list item",
                    ));
                }
                (String::new(), quote!())
            };
            let field_ty = cli.field.clone().unwrap_or_else(|| ty.clone());
            if matches!(cli.shape, Shape::Switch | Shape::OptionalValue)
                && !crate::is_bool_type(&field_ty)
            {
                return Err(syn::Error::new(
                    long.span(),
                    "cli `optional_value` and `switch` shapes require a bool field",
                ));
            }
            // Clap's derive recognizes `Option<T>` only through the bare
            // prelude spelling.
            let field_decl = match cli.shape {
                // A positional takes the value-name/help attributes only.
                _ if cli.positional => {
                    let field_ty = match cli.shape {
                        Shape::Repeated | Shape::Plain => quote!(#field_ty),
                        _ => quote!(Option<#field_ty>),
                    };
                    quote! {
                        #[arg(help = #help #heading_attr #conflicts_attr #hidden_attr #extra_attrs)]
                        pub #ident: #field_ty,
                    }
                }
                Shape::Switch => quote! {
                    #[arg(long = #long, help = #help #heading_attr #aliases_attr #conflicts_attr #hidden_attr #extra_attrs)]
                    pub #ident: bool,
                },
                Shape::OptionalValue => quote! {
                    #[arg(long = #long, help = #help #heading_attr, num_args = 0..=1, default_missing_value = "true" #aliases_attr #conflicts_attr #hidden_attr #extra_attrs)]
                    pub #ident: Option<#field_ty>,
                },
                Shape::Value => quote! {
                    #[arg(long = #long, help = #help #heading_attr #aliases_attr #hyphen_attr #delimiter_attr #conflicts_attr #hidden_attr #extra_attrs)]
                    pub #ident: Option<#field_ty>,
                },
                Shape::Repeated | Shape::Plain => quote! {
                    #[arg(long = #long, help = #help #heading_attr #aliases_attr #hyphen_attr #delimiter_attr #conflicts_attr #hidden_attr #extra_attrs)]
                    pub #ident: #field_ty,
                },
            };
            cli_fields.push((cli.order, field_decl));
            if let (Some(negation), Some(neg)) = (&cli.negation, &neg_ident) {
                let neg_help = cli.negation_help.clone().unwrap_or_else(|| {
                    LitStr::new(&format!("Disable `--{}`", long.value()), negation.span())
                });
                let affirm = LitStr::new(&ident.to_string(), ident.span());
                cli_fields.push((
                    cli.order,
                    quote! {
                        #[arg(long = #negation, help = #neg_help #heading_attr, #pair_key = #affirm #hidden_attr)]
                        pub #neg: bool,
                    },
                ));
            }
            // A `field = <type>` override and a `pack` shape the CLI surface's
            // authored value; the inverse recovers it from the typed item. Two
            // shapes stay invertible:
            //   * a vector CLI field packed with `first_value` — the typed
            //     item carries the first element, so the inverse is a
            //     one-element vector (`--isl 128,512` packs 128);
            //   * a vector CLI field with no pack — the typed item carries the
            //     whole vector, so the plain clone already matches.
            // Any other pack projects the value lossily, so the owner emits no
            // `cli_args` at all rather than a wrong one.
            let cli_field_is_vector = crate::vector_element_type(&field_ty).is_some();
            let packs_first_value = cli
                .pack
                .as_ref()
                .is_some_and(|pack| pack.path.is_ident("first_value"));
            let field_invertible = match (&cli.field, &cli.pack) {
                (None, None) => true,
                (Some(_), Some(_)) => cli_field_is_vector && packs_first_value,
                (Some(_), None) => cli_field_is_vector,
                (None, Some(_)) => false,
            };
            invertible &= cli.shape != Shape::Plain
                && field_invertible
                && cli.construct.is_none()
                && option.cli.len() == 1;
            if let Some(neg) = &neg_ident {
                // An `optional_value` affirm already round-trips `false`.
                cli_inverse.push(match cli.shape {
                    Shape::Switch => {
                        quote!(#neg: self.#field.explicit() == ::std::option::Option::Some(&false),)
                    }
                    _ => quote!(#neg: false,),
                });
            }
            cli_inverse.push(match cli.shape {
                Shape::Switch => {
                    quote!(#ident: self.#field.explicit() == ::std::option::Option::Some(&true),)
                }
                Shape::Value | Shape::OptionalValue => {
                    if cli_field_is_vector && cli.pack.is_some() {
                        // `pack = first_value`: the typed item carries the
                        // first authored element, so the fragment's vector is
                        // rebuilt with that one element.
                        quote!(#ident: self.#field.explicit().cloned().map(|value| ::std::vec![value]),)
                    } else {
                        quote!(#ident: self.#field.explicit().cloned(),)
                    }
                }
                Shape::Repeated => {
                    quote!(#ident: self.#field.explicit().cloned().unwrap_or_default(),)
                }
                Shape::Plain => quote!(#ident: ::std::default::Default::default(),),
            });
            let value = match cli.shape {
                Shape::Switch => quote!(true),
                Shape::Value | Shape::OptionalValue | Shape::Repeated | Shape::Plain => {
                    quote!(value.clone())
                }
            };
            let push = |value: TokenStream, spelling: &LitStr| {
                let packed = match &cli.pack {
                    Some(pack) => quote!(#pack(#value)),
                    None => value,
                };
                let spelling = LitStr::new(&format!("--{}", spelling.value()), spelling.span());
                quote! {
                    overlays.push((
                        #spelling,
                        crate::canonical_plan::CanonicalOverlay::#selected_variant(
                            crate::canonical_plan::#selected_struct {
                                selector: #selector_tokens,
                                field: #field_enum::#variant(#authored::Explicit(#packed)),
                                spelling: #spelling,
                            },
                        ),
                    ));
                }
            };
            let emission = match &cli.construct {
                Some(construct) => {
                    let spelling = LitStr::new(&format!("--{}", long.value()), long.span());
                    quote! {
                        overlays.extend(
                            #construct(self)
                                .into_iter()
                                .map(|overlay| (#spelling, overlay)),
                        );
                    }
                }
                None => push(value, long),
            };
            if let (Some(negation), Some(neg)) = (&cli.negation, &neg_ident) {
                let negated = push(quote!(false), negation);
                cli_overlays.push(quote! {
                    if self.#neg {
                        #negated
                    }
                });
            }
            cli_overlays.push(match cli.shape {
                Shape::Switch => quote! {
                    if self.#ident {
                        #emission
                    }
                },
                Shape::Value | Shape::OptionalValue => quote! {
                    if let ::std::option::Option::Some(value) = &self.#ident {
                        let _ = value;
                        #emission
                    }
                },
                Shape::Plain => quote!(),
                Shape::Repeated => quote! {
                    if !self.#ident.is_empty() {
                        let value = &self.#ident;
                        let _ = value;
                        #emission
                    }
                },
            });
            let selector_name = LitStr::new(&selector_text, cli.selector.span());
            // The dataset owner's `only` surface selects the single CLI item:
            // it has no `@name` selector, so it records `None` like a
            // non-list owner rather than an empty selector string.
            let selector_desc = if spec.surface == SurfaceClass::List && !selector_text.is_empty() {
                quote!(::std::option::Option::Some(#selector_name))
            } else {
                quote!(::std::option::Option::None)
            };
            if spec.surface == SurfaceClass::List && !cli.cli_implied.is_empty() {
                let selector_lit = LitStr::new(&selector_text, cli.selector.span());
                let implied = &cli.cli_implied;
                implied_arms.push(quote! {
                    if self.#field.explicit().is_some() && selector == #selector_lit {
                        fields.extend([#(#implied),*]);
                    }
                });
            }
            let negation_alias = cli.negation.iter();
            let arg_constant = crate::cli_fragment::arg_constant(&ident);
            let negation = match &cli.negation {
                Some(long) => quote!(::std::option::Option::Some(#long)),
                None => quote!(::std::option::Option::None),
            };
            cli_descs.push(quote! {
                #descriptor::CanonicalCliSurface {
                    long: #long,
                    negation: #negation,
                    help: #help,
                    aliases: &[#(#aliases,)* #(#negation_alias)*],
                    selector: #selector_desc,
                    arg: #args_struct::#arg_constant,
                }
            });
        }
        let (cli_first, cli_more) = match cli_descs.split_first() {
            Some((first, more)) => (
                quote!(::std::option::Option::Some(#first)),
                quote!(&[#(#more),*]),
            ),
            None => (quote!(::std::option::Option::None), quote!(&[])),
        };
        if spec.surface == SurfaceClass::List && !option.wire.is_empty() {
            let wire = &option.wire;
            wire_arms.push(quote! {
                if self.#field.explicit().is_some() {
                    fields.extend([#(#wire),*]);
                }
            });
        }
        let leaf = match (&option.yaml, &option.path) {
            (Some(yaml), _) => crate::snake_case(&yaml.canonical.value()),
            (None, Some(path)) => path.value(),
            (None, None) => field.to_string(),
        };
        let path = LitStr::new(&format!("{}.{leaf}", spec.path_prefix), field.span());
        let field_name = LitStr::new(&field.to_string(), field.span());
        let ty_name = LitStr::new(&quote!(#ty).to_string().replace(' ', ""), field.span());
        let validate_name = match validate {
            Some(validate) => crate::path_literal(validate),
            None => LitStr::new("clap", field.span()),
        };
        let surface_desc = match spec.surface {
            SurfaceClass::List => quote!(#descriptor::CanonicalSurface::Public),
            SurfaceClass::FrontendOnly => quote!(#descriptor::CanonicalSurface::FrontendOnly),
            SurfaceClass::Generator => {
                let targets = &option.expands_to;
                quote!(#descriptor::CanonicalSurface::Generator { expands_to: &[#(#targets),*] })
            }
        };
        let absence = option
            .absence
            .clone()
            .map(|policy| quote!(#descriptor::CanonicalAbsencePolicy::#policy))
            .unwrap_or_else(|| {
                quote!(
                    #owner_path::descriptor::CanonicalAbsencePolicy::Default(
                        "clap_default"
                    )
                )
            });
        let auto = option
            .auto
            .clone()
            .map(|policy| quote!(#descriptor::CanonicalAutoPolicy::#policy))
            .unwrap_or_else(|| quote!(#owner_path::descriptor::CanonicalAutoPolicy::Forbidden));
        let env_desc = match &option.env {
            Some(env) => {
                // `fallback` is refused when the list option is parsed.
                let crate::EnvSurface {
                    var,
                    type_hint,
                    apply,
                    host_local,
                    fallback: _,
                } = env;
                let display = crate::env_display_path(&path);
                // A list-dialect option that declares a validator gets the same
                // declaration-owned typed adapter the flat dialect generates;
                // one that declares none carries `None`, matching the surfaces
                // that run no validator for it. The adapter consumes the
                // parser's normalized authored value, never a re-decode of the
                // raw string.
                let env_validate = match validate {
                    Some(validate) => quote! {
                        ::std::option::Option::Some(
                            |value: &crate::config_env::EnvAuthoredValue|
                                -> ::std::result::Result<(), #env_error_path> {
                                let authored: #ty =
                                    <#ty as crate::config_env::EnvAuthoredDecode>::decode_env(
                                        #var, value,
                                    )?;
                                #validate(&authored).map_err(|error| {
                                    #env_error_path::new(#var, error.to_string())
                                })
                            },
                        )
                    },
                    None => quote!(::std::option::Option::None),
                };
                env_bindings.push(quote! {
                    crate::config_env::ConfigEnvField {
                        path: #display,
                        option_path: ::std::option::Option::Some(#path),
                        env_var: #var,
                        type_hint: #type_hint,
                        host_local: #host_local,
                        apply: #apply,
                        validate: #env_validate,
                    },
                });
                quote!(::std::option::Option::Some(#descriptor::CanonicalEnvSurface { var: #var, type_hint: #type_hint, host_local: #host_local }))
            }
            None => quote!(::std::option::Option::None),
        };
        let provenance_exclusion =
            crate::exclusion_tokens(block.generated_tests.provenance.as_ref());
        let sweep_exclusion = crate::exclusion_tokens(block.generated_tests.sweep.as_ref());
        // The list dialect emits no generated omission harness; the
        // descriptor records that rather than claiming coverage.
        let omission_exclusion = match block.generated_tests.omission.as_ref() {
            Some(reason) => crate::exclusion_tokens(Some(reason)),
            None => quote!(::std::option::Option::Some(
                "the list dialect emits no generated omission harness"
            )),
        };
        // Likewise for the `auto`-rejection pair.
        let auto_exclusion = match block.generated_tests.auto.as_ref() {
            Some(reason) => crate::exclusion_tokens(Some(reason)),
            None => quote!(::std::option::Option::Some(
                "the list dialect emits no generated auto harness"
            )),
        };
        descriptors.push(quote! {
            #descriptor::CanonicalOptionDescriptor {
                path: #path,
                owner: #owner_name,
                field: #field_name,
                rust_type: #ty_name,
                cli: #cli_first,
                cli_more: #cli_more,
                yaml: #yaml_desc,
                absence: #absence,
                validate: #validate_name,
                auto: #auto,
                transform: ::std::option::Option::None,
                wire: ::std::option::Option::None,
                env: #env_desc,
                provenance_test_exclusion: #provenance_exclusion,
                sweep_test_exclusion: #sweep_exclusion,
                omission_test_exclusion: #omission_exclusion,
                auto_test_exclusion: #auto_exclusion,
                routing_test_exclusion: ::std::option::Option::Some(
                    "the list dialect emits no generated routing harness"
                ),
                surface: #surface_desc,
            },
        });
    }

    cli_fields.sort_by_key(|(order, _)| *order);
    let cli_fields = cli_fields.into_iter().map(|(_, field)| field);
    let decode_derive = block
        .decode_surface
        .as_ref()
        .map(|registry| quote!(#[derive(::aiperf_macros::ConfigDecodeKeys)] #[config_decode_keys(owner = #registry)]));

    let inverse = invertible.then(|| {
        quote! {
            impl #item {
                /// The CLI fragment this item's folded CLI-layer operations
                /// author: the exact inverse of every surface's operation.
                pub fn cli_args(&self) -> #args_struct {
                    #args_struct {
                        #(#cli_inverse)*
                    }
                }
            }
        }
    });
    // Provenance generation: the item-relative wire paths of
    // the item's explicitly authored fields, from the declarations. The CLI
    // phase/dataset lowerings read these to derive the run's authored
    // `input_config_fields` from the folded operation stack.
    let provenance_fragment = (spec.surface == SurfaceClass::List
        && (!wire_arms.is_empty() || !implied_arms.is_empty()))
    .then(|| {
        let authored_method = (!wire_arms.is_empty()).then(|| {
            quote! {
                /// The item-relative wire paths the item's explicitly
                /// authored fields declare (each option's `wire` leaves).
                pub fn authored_fields(&self) -> ::std::collections::BTreeSet<&'static str> {
                    let mut fields = ::std::collections::BTreeSet::new();
                    #(#wire_arms)*
                    fields
                }
            }
        });
        let implied_method = (!implied_arms.is_empty()).then(|| {
            quote! {
                /// The item-relative wire paths the CLI lowering authors
                /// alongside the item's explicitly authored fields for one
                /// CLI selector (each surface's declared `cli_implied`
                /// leaves): the constructor's companion authorship.
                pub fn cli_implied_fields(
                    &self,
                    selector: &str,
                ) -> ::std::collections::BTreeSet<&'static str> {
                    let mut fields = ::std::collections::BTreeSet::new();
                    #(#implied_arms)*
                    fields
                }
            }
        });
        quote! {
            impl #item {
                #authored_method
                #implied_method
            }
        }
    });
    // Only an owner that declares `env(...)` binds environment variables.
    let env_fragment = (!env_bindings.is_empty()).then(|| {
        quote! {
            /// Generated environment-variable bindings of the owner's options.
            pub static #env_bindings_ident: &[crate::config_env::ConfigEnvField] = &[
                #(#env_bindings)*
            ];
        }
    });
    // A command surface declares its `about`; a list owner's fragment keeps
    // the description its derived form carried (rendered nowhere: `profile`
    // declares its own).
    let list_about = LitStr::new(
        "Generated clap fragment: every CLI surface of the owner's options.",
        proc_macro2::Span::call_site(),
    );
    let fragment = crate::cli_fragment::emit(
        owner_path,
        &args_struct,
        crate::cli_fragment::CommandSettings {
            about: if spec.surface == SurfaceClass::List {
                Some(&list_about)
            } else {
                block.about.as_ref()
            },
            after_help: block.after_help.as_ref(),
        },
        cli_fields,
    )?;
    if spec.surface != SurfaceClass::List {
        return Ok(quote! {
            #fragment

            /// Generated descriptor inventory of the owner's options.
            pub static #inventory: &[#descriptor::CanonicalOptionDescriptor] = &[
                #(#descriptors)*
            ];
        });
    }
    Ok(quote! {
        /// Generated per-field partial list item: every declared option is an
        /// independently `Absent`, `Auto`, or `Explicit` authored value.
        #[derive(Clone, Debug, Default)]
        pub struct #item {
            #(#item_fields)*
        }

        /// Generated typed operation on one field of one list item.
        #[derive(Clone, Debug)]
        pub enum #field_enum {
            #(#enum_variants)*
        }

        impl #item {
            /// Apply one typed field operation with the provenance rule:
            /// `Explicit` replaces, `Auto` replaces only `Absent`, and
            /// neither weakens `Explicit`.
            pub fn apply(&mut self, field: #field_enum) {
                match field {
                    #(#apply_arms)*
                }
            }
        }

        /// Generated closed Config v2 decoder for one list item.
        #[derive(Clone, Debug, Default, ::serde::Deserialize)]
        #decode_derive
        #[serde(deny_unknown_fields)]
        pub struct #yaml_struct {
            #(#yaml_fields)*
        }

        impl #yaml_struct {
            /// Validate each authored value and write it into `item`.
            pub fn apply(&self, item: &mut #item) -> ::anyhow::Result<()> {
                #(#yaml_applies)*
                ::std::result::Result::Ok(())
            }
        }

        #fragment

        impl #args_struct {
            /// The selected field operations of every authored surface, in
            /// declaration order, each with the flag that authored it.
            pub fn overlays(
                &self,
            ) -> ::std::vec::Vec<(&'static str, crate::canonical_plan::CanonicalOverlay)> {
                let mut overlays = ::std::vec::Vec::new();
                #(#cli_overlays)*
                overlays
            }
        }

        #inverse

        #provenance_fragment

        /// Generated descriptor inventory of the owner's options.
        pub static #inventory: &[#descriptor::CanonicalOptionDescriptor] = &[
            #(#descriptors)*
        ];

        #env_fragment
    })
}
