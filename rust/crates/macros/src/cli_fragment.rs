// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Emission of an owner's CLI fragment as data.
//!
//! Both expansions (`lib.rs` for scalar owners, `list.rs` for list and
//! surface owners) assemble each fragment field as `#[arg(...)] pub
//! <ident>: <type>,` with clap-attribute spellings. This module turns those
//! fields into a plain struct, one `CliArg` constant per field and the
//! `CanonicalCliArgs` implementation that describes and binds the fragment,
//! so the declaring crate compiles no command-line parser. The argument
//! settings follow the rules a clap derive applies to the same field
//! (implicit value name, action, value parser, `num_args` and requiredness
//! by field type), so the command host's builder reproduces the derived
//! command exactly.

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{
    Attribute, Expr, ExprLit, Field, GenericArgument, Ident, Lit, LitStr, PathArguments, Result,
    Token, Type,
    parse::{Parse, ParseStream, Parser},
    punctuated::Punctuated,
    spanned::Spanned,
};

/// Command settings a fragment that is a whole command surface declares.
pub(crate) struct CommandSettings<'a> {
    pub(crate) about: Option<&'a LitStr>,
    pub(crate) after_help: Option<&'a LitStr>,
}

/// One `key [= value]` item of an `#[arg(...)]` attribute.
struct ArgItem {
    key: Ident,
    value: Option<Expr>,
}

impl Parse for ArgItem {
    fn parse(input: ParseStream) -> Result<Self> {
        let key: Ident = input.parse()?;
        let value = if input.peek(Token![=]) {
            input.parse::<Token![=]>()?;
            Some(input.parse()?)
        } else {
            None
        };
        Ok(Self { key, value })
    }
}

/// The field-type shapes a clap derive distinguishes.
enum FieldKind<'a> {
    Option(&'a Type),
    OptionOption(&'a Type),
    OptionVec(&'a Type),
    Vec(&'a Type),
    Other(&'a Type),
}

/// The generic argument of a single-segment `name<T>` type (a clap derive
/// recognizes `Option`/`Vec` only through the bare prelude spelling).
fn generic_of<'a>(ty: &'a Type, name: &str) -> Option<&'a Type> {
    let Type::Path(path) = ty else { return None };
    if path.qself.is_some() || path.path.segments.len() != 1 {
        return None;
    }
    let segment = &path.path.segments[0];
    if segment.ident != name {
        return None;
    }
    let PathArguments::AngleBracketed(arguments) = &segment.arguments else {
        return None;
    };
    match arguments.args.first() {
        Some(GenericArgument::Type(inner)) if arguments.args.len() == 1 => Some(inner),
        _ => None,
    }
}

fn field_kind(ty: &Type) -> FieldKind<'_> {
    if let Some(inner) = generic_of(ty, "Vec") {
        FieldKind::Vec(inner)
    } else if let Some(inner) = generic_of(ty, "Option") {
        if let Some(inner) = generic_of(inner, "Option") {
            FieldKind::OptionOption(inner)
        } else if let Some(inner) = generic_of(inner, "Vec") {
            FieldKind::OptionVec(inner)
        } else {
            FieldKind::Option(inner)
        }
    } else {
        FieldKind::Other(ty)
    }
}

/// The last path segment of a plain type path (`std::path::PathBuf` →
/// `PathBuf`), for selecting the parser a clap derive picks by type.
fn type_name(ty: &Type) -> Option<String> {
    match ty {
        Type::Path(path) if path.qself.is_none() => path
            .path
            .segments
            .last()
            .filter(|segment| segment.arguments.is_empty())
            .map(|segment| segment.ident.to_string()),
        _ => None,
    }
}

fn integer_kind(name: &str) -> Option<Ident> {
    let kind = match name {
        "i8" => "I8",
        "u8" => "U8",
        "i16" => "I16",
        "u16" => "U16",
        "i32" => "I32",
        "u32" => "U32",
        "i64" => "I64",
        "u64" => "U64",
        _ => return None,
    };
    Some(Ident::new(kind, proc_macro2::Span::call_site()))
}

fn lit_str(expr: &Expr) -> Result<LitStr> {
    match expr {
        Expr::Lit(ExprLit {
            lit: Lit::Str(lit), ..
        }) => Ok(lit.clone()),
        other => Err(syn::Error::new(other.span(), "expected a string literal")),
    }
}

fn lit_bool(expr: &Expr) -> Result<bool> {
    match expr {
        Expr::Lit(ExprLit {
            lit: Lit::Bool(lit),
            ..
        }) => Ok(lit.value),
        other => Err(syn::Error::new(other.span(), "expected a bool literal")),
    }
}

fn string_list(expr: &Expr) -> Result<Vec<LitStr>> {
    match expr {
        Expr::Array(array) => array.elems.iter().map(lit_str).collect(),
        other => Err(syn::Error::new(
            other.span(),
            "expected an array of string literals",
        )),
    }
}

/// `num_args` bounds of a range expression (`1..`, `0..=1`) or a literal.
fn num_args(expr: &Expr, cli: &TokenStream) -> Result<TokenStream> {
    let usize_of = |expr: &Expr| -> Result<usize> {
        match expr {
            Expr::Lit(ExprLit {
                lit: Lit::Int(int), ..
            }) => int.base10_parse(),
            other => Err(syn::Error::new(other.span(), "expected an integer literal")),
        }
    };
    let (min, max) = match expr {
        Expr::Range(range) => {
            let min = range
                .start
                .as_deref()
                .map(usize_of)
                .transpose()?
                .unwrap_or(0);
            let max = match (&range.end, &range.limits) {
                (None, _) => None,
                (Some(end), syn::RangeLimits::Closed(_)) => Some(usize_of(end)?),
                (Some(end), syn::RangeLimits::HalfOpen(_)) => {
                    Some(usize_of(end)?.saturating_sub(1))
                }
            };
            (min, max)
        }
        other => {
            let exact = usize_of(other)?;
            (exact, Some(exact))
        }
    };
    let max = match max {
        Some(max) => quote!(::std::option::Option::Some(#max)),
        None => quote!(::std::option::Option::None),
    };
    Ok(quote!(#cli::CliNumArgs { min: #min, max: #max }))
}

/// `Bound` tokens of one end of an integer range.
fn bound(end: Option<&Expr>, closed: bool) -> TokenStream {
    match end {
        None => quote!(::std::ops::Bound::Unbounded),
        Some(end) if closed => quote!(::std::ops::Bound::Included((#end) as i64)),
        Some(end) => quote!(::std::ops::Bound::Excluded((#end) as i64)),
    }
}

fn option_tokens<T: quote::ToTokens>(value: Option<T>) -> TokenStream {
    match value {
        Some(value) => quote!(::std::option::Option::Some(#value)),
        None => quote!(::std::option::Option::None),
    }
}

/// The argument and binding tokens of one fragment field.
struct EmittedField {
    /// The plain struct field (attributes other than `#[arg]` kept).
    field: TokenStream,
    /// `cfg` attributes, repeated on every generated use of the field.
    cfgs: Vec<Attribute>,
    /// `CLI_ARG_<FIELD>` constant ident.
    constant: Ident,
    /// The constant's `CliArg` value.
    arg: TokenStream,
    /// The field initializer of `from_args`.
    bind: TokenStream,
}

fn emit_field(field: &Field, cli: &TokenStream) -> Result<EmittedField> {
    let ident = field
        .ident
        .clone()
        .ok_or_else(|| syn::Error::new(field.span(), "CLI fragment fields are named"))?;
    let id = ident.to_string().trim_start_matches("r#").to_owned();
    let mut items = Vec::new();
    let mut kept = Vec::new();
    let mut cfgs = Vec::new();
    for attribute in &field.attrs {
        if attribute.path().is_ident("arg") {
            let parsed =
                attribute.parse_args_with(Punctuated::<ArgItem, Token![,]>::parse_terminated)?;
            items.extend(parsed);
        } else {
            if attribute.path().is_ident("cfg") {
                cfgs.push(attribute.clone());
            }
            kept.push(attribute.clone());
        }
    }

    let mut long = None;
    let mut short = None;
    let mut help = None;
    let mut heading = None;
    let mut display_order = None;
    let mut value_name = None;
    let mut visible_aliases = Vec::new();
    let mut hidden = false;
    let mut conflicts_with = Vec::new();
    let mut overrides_with = Vec::new();
    let mut requires = Vec::new();
    let mut allow_hyphen_values = false;
    let mut require_equals = false;
    let mut delimiter = None;
    let mut default_value = None;
    let mut default_missing_value = None;
    let mut ignore_case = false;
    let mut explicit_num_args = None;
    let mut action = None;
    let mut value_parser: Option<Expr> = None;
    let mut value_enum = false;
    let mut range: Option<Expr> = None;
    for item in &items {
        let key = item.key.to_string();
        let value = || {
            item.value
                .as_ref()
                .ok_or_else(|| syn::Error::new(item.key.span(), format!("`{key}` takes a value")))
        };
        match key.as_str() {
            "long" => long = Some(lit_str(value()?)?),
            "short" => short = Some(value()?.clone()),
            "help" => help = Some(lit_str(value()?)?),
            "help_heading" => heading = Some(lit_str(value()?)?),
            "display_order" => display_order = Some(value()?.clone()),
            "value_name" => value_name = Some(lit_str(value()?)?),
            "visible_aliases" => visible_aliases = string_list(value()?)?,
            "hide" => hidden = lit_bool(value()?)?,
            "conflicts_with" => conflicts_with.push(lit_str(value()?)?),
            "overrides_with" => overrides_with.push(lit_str(value()?)?),
            "requires" => requires.push(lit_str(value()?)?),
            "allow_hyphen_values" => allow_hyphen_values = lit_bool(value()?)?,
            "require_equals" => require_equals = lit_bool(value()?)?,
            "value_delimiter" => delimiter = Some(value()?.clone()),
            "default_value" => default_value = Some(lit_str(value()?)?),
            "default_missing_value" => default_missing_value = Some(lit_str(value()?)?),
            "ignore_case" => ignore_case = lit_bool(value()?)?,
            "num_args" => explicit_num_args = Some(value()?.clone()),
            "action" => {
                let Expr::Path(path) = value()? else {
                    return Err(syn::Error::new(item.key.span(), "`action` names an action"));
                };
                action = path
                    .path
                    .segments
                    .last()
                    .map(|segment| segment.ident.to_string());
            }
            "value_parser" => value_parser = Some(value()?.clone()),
            "value_enum" => value_enum = true,
            "range" => range = Some(value()?.clone()),
            _ => {
                return Err(syn::Error::new(
                    item.key.span(),
                    format!("unsupported CLI argument setting `{key}`"),
                ));
            }
        }
    }

    let kind = field_kind(&field.ty);
    let inner = match kind {
        FieldKind::Option(inner)
        | FieldKind::OptionOption(inner)
        | FieldKind::OptionVec(inner)
        | FieldKind::Vec(inner) => inner,
        FieldKind::Other(ty) => ty,
    };
    let inner_name = type_name(inner);
    let is_bool = matches!(&kind, FieldKind::Other(ty) if generic_of(ty, "bool").is_none() && type_name(ty).as_deref() == Some("bool") && matches!(ty, Type::Path(path) if path.path.segments.len() == 1));
    let action = action.unwrap_or_else(|| {
        match kind {
            FieldKind::Vec(_) | FieldKind::OptionVec(_) => "Append",
            FieldKind::Option(_) | FieldKind::OptionOption(_) => "Set",
            FieldKind::Other(_) if is_bool => "SetTrue",
            FieldKind::Other(_) => "Set",
        }
        .to_owned()
    });
    let positional = long.is_none() && short.is_none();
    let implicit_num_args = match kind {
        FieldKind::OptionOption(_) => {
            Some(quote!(#cli::CliNumArgs { min: 0, max: ::std::option::Option::Some(1) }))
        }
        FieldKind::Vec(_) | FieldKind::OptionVec(_) if positional => {
            Some(quote!(#cli::CliNumArgs { min: 1, max: ::std::option::Option::None }))
        }
        _ => None,
    };
    let num_args = match &explicit_num_args {
        Some(expr) => Some(num_args(expr, cli)?),
        None => implicit_num_args,
    };
    let takes_values = matches!(action.as_str(), "Set" | "Append");
    let required = matches!(kind, FieldKind::Other(_)) && default_value.is_none() && takes_values;

    // The value parser a clap derive selects: the declared one, the enum's
    // possible values, a declared integer range, or the field type's own.
    let from_str = quote! {
        |raw: &str| -> ::std::result::Result<(), ::std::string::String> {
            <#inner as ::std::str::FromStr>::from_str(raw)
                .map(|_| ())
                .map_err(|error| error.to_string())
        }
    };
    let (parser, convert) = if let Some(parser) = &value_parser {
        match parser {
            Expr::Array(_) => {
                let values = string_list(parser)?;
                (
                    quote!(#cli::CliValueParser::PossibleValues(&[#(#cli::CliPossibleValue { name: #values, aliases: &[], hidden: false }),*])),
                    quote!(::std::string::String::from(raw)),
                )
            }
            _ => (
                quote! {
                    #cli::CliValueParser::Parse(|raw: &str| -> ::std::result::Result<(), ::std::string::String> {
                        (#parser)(raw).map(|_| ()).map_err(|error| error.to_string())
                    })
                },
                quote!((#parser)(raw).map_err(|error| error.to_string())?),
            ),
        }
    } else if value_enum {
        (
            quote!(#cli::CliValueParser::PossibleValues(<#inner as #cli::CliValueEnum>::POSSIBLE_VALUES)),
            quote!(<#inner as ::std::str::FromStr>::from_str(raw).map_err(|error| error.to_string())?),
        )
    } else {
        let parse = quote!(<#inner as ::std::str::FromStr>::from_str(raw).map_err(|error| error.to_string())?);
        match inner_name.as_deref() {
            Some("String") => (
                quote!(#cli::CliValueParser::String),
                quote!(::std::string::String::from(raw)),
            ),
            Some("OsString") => (
                quote!(#cli::CliValueParser::OsString),
                quote!(raw_os.to_owned()),
            ),
            Some("PathBuf") => (
                quote!(#cli::CliValueParser::PathBuf),
                quote!(::std::path::PathBuf::from(raw_os)),
            ),
            Some("bool") => (quote!(#cli::CliValueParser::Bool), parse),
            Some(name) if integer_kind(name).is_some() => {
                let kind_ident = integer_kind(name).expect("checked above");
                let range = match &range {
                    Some(Expr::Range(range)) => {
                        let closed = matches!(range.limits, syn::RangeLimits::Closed(_));
                        let start = bound(range.start.as_deref(), true);
                        let end = bound(range.end.as_deref(), closed);
                        quote!(::std::option::Option::Some((#start, #end)))
                    }
                    Some(other) => {
                        return Err(syn::Error::new(
                            other.span(),
                            "`range` takes a range expression",
                        ));
                    }
                    None => quote!(::std::option::Option::None),
                };
                (
                    quote!(#cli::CliValueParser::Integer { kind: #cli::CliInteger::#kind_ident, range: #range }),
                    parse,
                )
            }
            _ => (quote!(#cli::CliValueParser::Parse(#from_str)), parse),
        }
    };
    if range.is_some()
        && !matches!(inner_name.as_deref(), Some(name) if integer_kind(name).is_some())
        || range.is_some() && value_parser.is_some()
    {
        return Err(syn::Error::new(
            field.span(),
            "`range` applies only to an integer field without a declared `value_parser`",
        ));
    }

    let shape = match action.as_str() {
        "SetTrue" => quote!(#cli::CliValueShape::Switch),
        "Count" => quote!(#cli::CliValueShape::Count),
        "Set" | "Append" => {
            let append = action == "Append";
            let num_args = option_tokens(num_args);
            let delimiter = option_tokens(delimiter);
            let default_value = option_tokens(default_value.as_ref());
            let default_missing_value = option_tokens(default_missing_value.as_ref());
            quote! {
                #cli::CliValueShape::Value(#cli::CliValue {
                    append: #append,
                    num_args: #num_args,
                    allow_hyphen_values: #allow_hyphen_values,
                    require_equals: #require_equals,
                    delimiter: #delimiter,
                    default_value: #default_value,
                    default_missing_value: #default_missing_value,
                    ignore_case: #ignore_case,
                    parser: #parser,
                })
            }
        }
        other => {
            return Err(syn::Error::new(
                field.span(),
                format!("unsupported CLI argument action `{other}`"),
            ));
        }
    };
    let value_name = value_name.unwrap_or_else(|| LitStr::new(&id.to_uppercase(), ident.span()));
    let help = help.unwrap_or_else(|| LitStr::new("", ident.span()));
    let long = option_tokens(long.as_ref());
    let short = option_tokens(short);
    let heading = option_tokens(heading.as_ref());
    let display_order = option_tokens(display_order);
    let arg = quote! {
        #cli::CliArg {
            id: #id,
            long: #long,
            short: #short,
            help: #help,
            heading: #heading,
            display_order: #display_order,
            value_name: #value_name,
            visible_aliases: &[#(#visible_aliases),*],
            hidden: #hidden,
            conflicts_with: &[#(#conflicts_with),*],
            overrides_with: &[#(#overrides_with),*],
            requires: &[#(#requires),*],
            required: #required,
            shape: #shape,
        }
    };

    // Binding mirrors the derive's extraction per field shape.
    // A path or platform string binds from the raw platform string (its
    // parser accepted it without a UTF-8 check); every other value is text.
    let platform_string = value_parser.is_none()
        && !value_enum
        && matches!(inner_name.as_deref(), Some("PathBuf" | "OsString"));
    let convert_one = if platform_string {
        quote! {
            |raw_os: &::std::ffi::OsStr| -> ::std::result::Result<#inner, ::std::string::String> {
                let value: #inner = #convert;
                ::std::result::Result::Ok(value)
            }
        }
    } else {
        quote! {
            |raw_os: &::std::ffi::OsStr| -> ::std::result::Result<#inner, ::std::string::String> {
                let raw = raw_os
                    .to_str()
                    .ok_or_else(|| ::std::format!("invalid UTF-8 value for `{}`", #id))?;
                let value: #inner = #convert;
                ::std::result::Result::Ok(value)
            }
        }
    };
    let bind = match (action.as_str(), &kind) {
        ("SetTrue", _) => quote!(args.flag(#id)),
        ("Count", _) => quote!(args.count(#id)),
        (_, FieldKind::Option(_)) => quote! {
            match args.values(#id).and_then(|values| values.into_iter().next()) {
                ::std::option::Option::Some(raw) => ::std::option::Option::Some((#convert_one)(raw)?),
                ::std::option::Option::None => ::std::option::Option::None,
            }
        },
        (_, FieldKind::OptionOption(_)) => quote! {
            match args.values(#id) {
                ::std::option::Option::Some(values) => ::std::option::Option::Some(
                    values.into_iter().next().map(#convert_one).transpose()?,
                ),
                ::std::option::Option::None => ::std::option::Option::None,
            }
        },
        (_, FieldKind::OptionVec(_)) => quote! {
            match args.values(#id) {
                ::std::option::Option::Some(values) => ::std::option::Option::Some(
                    values
                        .into_iter()
                        .map(#convert_one)
                        .collect::<::std::result::Result<::std::vec::Vec<_>, _>>()?,
                ),
                ::std::option::Option::None => ::std::option::Option::None,
            }
        },
        (_, FieldKind::Vec(_)) => quote! {
            args.values(#id)
                .unwrap_or_default()
                .into_iter()
                .map(#convert_one)
                .collect::<::std::result::Result<::std::vec::Vec<_>, _>>()?
        },
        (_, FieldKind::Other(_)) => quote! {
            match args.values(#id).and_then(|values| values.into_iter().next()) {
                ::std::option::Option::Some(raw) => (#convert_one)(raw)?,
                ::std::option::Option::None => {
                    return ::std::result::Result::Err(::std::format!(
                        "the required argument `{}` was not provided",
                        #id
                    ));
                }
            }
        },
    };

    let vis = &field.vis;
    let ty = &field.ty;
    let constant = format_ident!("CLI_ARG_{}", id.to_uppercase(), span = ident.span());
    Ok(EmittedField {
        field: quote! {
            #(#kept)*
            #vis #ident: #ty,
        },
        cfgs,
        constant,
        arg,
        bind: quote!(#ident: #bind,),
    })
}

/// The constant naming the `CliArg` of the fragment field `ident`.
pub(crate) fn arg_constant(ident: &Ident) -> Ident {
    let id = ident.to_string().trim_start_matches("r#").to_uppercase();
    format_ident!("CLI_ARG_{}", id, span = ident.span())
}

/// Emit the fragment struct `name` over `fields` (each `#[arg(...)] pub
/// <ident>: <type>,`, several per token stream allowed), its `CliArg`
/// constants, and its `CanonicalCliArgs` implementation.
pub(crate) fn emit(
    owner_path: &syn::Path,
    name: &Ident,
    command: CommandSettings<'_>,
    fields: impl IntoIterator<Item = TokenStream>,
) -> Result<TokenStream> {
    let cli = quote!(#owner_path::cli);
    let tokens: TokenStream = fields.into_iter().collect();
    let parsed = (|input: ParseStream| {
        Punctuated::<Field, Token![,]>::parse_terminated_with(input, Field::parse_named)
    })
    .parse2(tokens)?;
    let emitted = parsed
        .iter()
        .map(|field| emit_field(field, &cli))
        .collect::<Result<Vec<_>>>()?;
    let struct_fields = emitted.iter().map(|field| &field.field);
    let constants = emitted.iter().map(|field| {
        let cfgs = &field.cfgs;
        let constant = &field.constant;
        let arg = &field.arg;
        quote! {
            #(#cfgs)*
            #[doc(hidden)]
            pub const #constant: #cli::CliArg = #arg;
        }
    });
    let args = emitted.iter().map(|field| {
        let cfgs = &field.cfgs;
        let constant = &field.constant;
        quote!(#(#cfgs)* Self::#constant)
    });
    let binds = emitted.iter().map(|field| {
        let cfgs = &field.cfgs;
        let bind = &field.bind;
        quote!(#(#cfgs)* #bind)
    });
    let group = LitStr::new(&name.to_string(), name.span());
    let about = option_tokens(command.about);
    let after_help = option_tokens(command.after_help);
    Ok(quote! {
        #[derive(Clone, Debug, Default)]
        pub struct #name {
            #(#struct_fields)*
        }

        impl #name {
            #(#constants)*
        }

        impl #cli::CanonicalCliArgs for #name {
            const FRAGMENT: #cli::CliFragment = #cli::CliFragment {
                group: #group,
                about: #about,
                after_help: #after_help,
                args: &[#(#args),*],
            };

            fn from_args(
                #[allow(unused_variables)] args: &dyn #cli::CliArgs,
            ) -> ::std::result::Result<Self, ::std::string::String> {
                ::std::result::Result::Ok(Self {
                    #(#binds)*
                })
            }
        }
    })
}
